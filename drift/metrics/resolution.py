"""Tools for the static-occupancy (GSO) resolution test.

DRIFT predicts on a latent grid ``ratio`` times coarser than the ground truth (128x128x10 vs
512x512x40 on Cam4DOcc), and the standard protocol scores it by upsampling the latent logits
to full resolution. The question this module helps answer is how much of the low GSO score
is that comparison itself rather than the model:

- ``pool_any_occupied`` builds a latent-resolution ground truth in which a block takes an
  occupied class whenever *any* of its voxels has it, so a thin, sparse surface still counts.
  Scoring the latent prediction against it, and against the training target
  (``drift.losses.occupancy.downsample_target``), separates "the model does not find the
  surface" from "the model finds it, but a 4x4x4 block is a poor match for a few points".
- ``block_label_crosstab`` cross-tabulates every full-resolution label against the label its
  block receives, i.e. what happens to GSO voxels when the target is built.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import Tensor

__all__ = ["pool_any_occupied", "block_label_crosstab"]

_IGNORE_INDEX = 255


def _blocks(target: Tensor, ratio: int) -> Tensor:
    """``(..., X, Y, Z)`` -> ``(..., X/r, Y/r, Z/r, r**3)`` without copying the dtype."""
    if target.dim() < 3:
        raise ValueError(f"target must have at least 3 dims (...,X,Y,Z), got {tuple(target.shape)}")
    *lead, X, Y, Z = target.shape
    if X % ratio or Y % ratio or Z % ratio:
        raise ValueError(f"spatial dims {(X, Y, Z)} must all be divisible by ratio={ratio}")
    n = len(lead)
    b = target.reshape(*lead, X // ratio, ratio, Y // ratio, ratio, Z // ratio, ratio)
    b = b.permute(*range(n), n, n + 2, n + 4, n + 1, n + 3, n + 5)
    return b.reshape(*lead, X // ratio, Y // ratio, Z // ratio, ratio ** 3)


def pool_any_occupied(
    target: Tensor,
    ratio: int,
    num_classes: int,
    priority: Optional[Sequence[int]] = None,
    ignore_index: int = _IGNORE_INDEX,
) -> Tensor:
    """Downsample labels so a block is occupied if *any* of its voxels is.

    Per block: the first class in ``priority`` that appears in it wins; otherwise the block
    is free (``0``) if any voxel is free; otherwise every voxel is ignore and so is the block.

    Args:
        target: Integer labels ``(..., X, Y, Z)``; values ``>= num_classes`` are ignore.
        ratio: Block edge length (4 for 512 -> 128).
        num_classes: Number of classes including free = 0.
        priority: Occupied classes in decreasing precedence. Defaults to
            ``num_classes-1, ..., 1``, which on the GMO protocol (0 free, 1 GSO, 2 GMO) puts
            movable objects ahead of static occupancy.
        ignore_index: Value written for an all-ignore block.

    Returns:
        ``(..., X/ratio, Y/ratio, Z/ratio)`` int64 labels.
    """
    if priority is None:
        priority = list(range(num_classes - 1, 0, -1))
    if any(not 0 < c < num_classes for c in priority):
        raise ValueError(f"priority {list(priority)} must list classes in 1..{num_classes - 1}")
    blocks = _blocks(target, ratio)
    out = torch.full(blocks.shape[:-1], ignore_index, dtype=torch.long, device=target.device)
    out = torch.where((blocks == 0).any(dim=-1), torch.zeros_like(out), out)
    for c in reversed(list(priority)):  # lowest precedence first, so higher ones overwrite
        out = torch.where((blocks == c).any(dim=-1), torch.full_like(out, c), out)
    return out


def block_label_crosstab(
    target: Tensor,
    block_labels: Tensor,
    ratio: int,
    num_classes: int,
) -> Tensor:
    """Count full-resolution labels against the label their block was given.

    Args:
        target: Full-resolution labels ``(..., X, Y, Z)``.
        block_labels: Latent labels ``(..., X/ratio, Y/ratio, Z/ratio)`` for the same frames.
        ratio: Block edge length.
        num_classes: Number of classes; every value ``>= num_classes`` is folded into one
            extra "ignore" index ``num_classes``.

    Returns:
        ``(num_classes + 1, num_classes + 1)`` int64 counts, rows = full-resolution label,
        columns = block label, last row/column = ignore.
    """
    blocks = _blocks(target, ratio)
    if blocks.shape[:-1] != block_labels.shape:
        raise ValueError(
            f"block_labels {tuple(block_labels.shape)} does not match target blocks {tuple(blocks.shape[:-1])}"
        )
    K = num_classes + 1
    full = blocks.long().clamp(max=num_classes)
    lat = block_labels.long().clamp(max=num_classes).unsqueeze(-1).expand_as(full)
    counts = torch.bincount((full * K + lat).reshape(-1), minlength=K * K)
    return counts.reshape(K, K)
