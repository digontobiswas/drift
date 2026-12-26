"""One forward pass, reduced to the arrays the qualitative tools draw."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ["Forecast", "predict", "sample_iou"]


@dataclass
class Forecast:
    """A model's forecast for one sample, on the CPU.

    Attributes:
        classes: ``(T, X, Y, Z)`` uint8 full-resolution class indices.
        entropy: ``(T, x, y, z)`` float32 softmax entropy on the latent grid (nats).
        log_var: ``(T, x, y, z)`` float32 uncertainty-head output, or ``None``.
        flow: ``(T, 3, x, y, z)`` float32 predicted flow (latent-voxel units).
    """

    classes: np.ndarray
    entropy: np.ndarray
    log_var: Optional[np.ndarray]
    flow: torch.Tensor


@torch.no_grad()
def predict(model: torch.nn.Module, batch: Dict, occ_size: Sequence[int]) -> Forecast:
    """Run ``model`` on a batch of one sample (already on the model's device).

    The class grid is the argmax of the *upsampled* logits, frame by frame -- the same order
    ``OccupancyIoUMetric`` uses. Upsampling an argmaxed label grid instead would interpolate
    between class indices and invent classes the model never predicted.
    """
    out = model(batch)
    logits = out["occ_logits"][0].float()  # (T, C, x, y, z)
    T = logits.shape[0]
    classes = []
    for t in range(T):
        up = F.interpolate(logits[t:t + 1], size=tuple(occ_size), mode="trilinear",
                           align_corners=False)
        classes.append(up.argmax(dim=1)[0].to(torch.uint8).cpu())
    p = logits.softmax(dim=1)
    entropy = -(p * p.clamp_min(1e-12).log()).sum(dim=1)
    log_var = out.get("log_var")
    if log_var is not None:
        log_var = log_var[0].float()
        if log_var.dim() == 5:  # (T, 1, x, y, z) -> (T, x, y, z)
            log_var = log_var[:, 0]
    return Forecast(
        classes=torch.stack(classes).numpy(),
        entropy=entropy.cpu().numpy().astype(np.float32),
        log_var=None if log_var is None else log_var.cpu().numpy(),
        flow=out["flow_pred"][0].float().cpu(),
    )


def sample_iou(gt: np.ndarray, pred: np.ndarray, cls: int) -> np.ndarray:
    """Per-frame IoU of one class for one sample; NaN where neither has the class."""
    out = np.full(gt.shape[0], np.nan)
    for t in range(gt.shape[0]):
        g, p = gt[t] == cls, pred[t] == cls
        union = np.count_nonzero(g | p)
        if union:
            out[t] = np.count_nonzero(g & p) / union
    return out
