"""Proper scoring rules and class-wise calibration for per-voxel class probabilities.

``tools/eval.py`` reports one top-label ECE pooled over every valid voxel. On the GMO
protocol roughly 98% of valid voxels are free space, so that single number is dominated by
how confident the model is about empty air and says little about the occupied classes the
paper is about. This module adds the measures a reviewer will ask for alongside it:

- **Brier score** (multi-class): ``sum_c (p_c - 1[y = c])^2``, averaged over valid voxels.
- **NLL**: ``-log p_y``, averaged over valid voxels, and also *per ground-truth class*, so the
  log-loss on GSO and GMO voxels is visible rather than swamped by free space.
- **Class-wise ECE** (Kull et al., NeurIPS 2019): for each class ``c`` on its own, bin every
  voxel by ``p_c`` and compare the mean ``p_c`` in each bin with the observed frequency of
  ``y = c``. One value per class.

Everything is accumulated as sums and counts in float64 and combined once in ``compute()``,
so the result is a voxel-weighted average over the whole split, the same pooling the IoU and
ECE metrics use.
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch
from torch import Tensor

__all__ = ["ProperScoringAccumulator"]

_IGNORE_INDEX = 255
_LOG_EPS = 1e-12


class ProperScoringAccumulator:
    """Accumulates Brier score, NLL and class-wise ECE over a whole split.

    Args:
        num_classes: Number of classes, including class 0 (free).
        num_bins: Equal-width probability bins in ``[0, 1]`` for class-wise ECE.
        ignore_index: Labels equal to this value, or ``>= num_classes``, are skipped.
    """

    def __init__(self, num_classes: int, num_bins: int = 15, ignore_index: int = _IGNORE_INDEX) -> None:
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if num_bins < 1:
            raise ValueError(f"num_bins must be >= 1, got {num_bins}")
        self.num_classes = num_classes
        self.num_bins = num_bins
        self.ignore_index = ignore_index
        self.reset()

    def reset(self) -> None:
        """Zero every accumulator."""
        C, K = self.num_classes, self.num_bins
        self._n = 0
        self._brier_sum = 0.0
        self._nll_sum = 0.0
        self._nll_sum_by_class = torch.zeros(C, dtype=torch.float64)
        self._count_by_class = torch.zeros(C, dtype=torch.float64)
        # Class-wise reliability statistics: per (class, bin) sum of p_c, sum of 1[y=c], count.
        self._cw_conf = torch.zeros(C, K, dtype=torch.float64)
        self._cw_pos = torch.zeros(C, K, dtype=torch.float64)
        self._cw_count = torch.zeros(C, K, dtype=torch.float64)

    @torch.no_grad()
    def update(self, probs: Tensor, labels: Tensor) -> None:
        """Accumulate one batch.

        Args:
            probs: ``(N, num_classes)`` class probabilities (rows sum to 1).
            labels: ``(N,)`` integer labels; ignore values are skipped.
        """
        C = self.num_classes
        if probs.dim() != 2 or probs.shape[1] != C:
            raise ValueError(f"probs must be (N, {C}), got {tuple(probs.shape)}")
        labels = labels.reshape(-1)
        if labels.shape[0] != probs.shape[0]:
            raise ValueError(f"probs has {probs.shape[0]} rows but labels has {labels.shape[0]}")

        valid = (labels != self.ignore_index) & (labels >= 0) & (labels < C)
        probs_v = probs[valid]
        labels_v = labels[valid].long()
        # One full-resolution frame is ~10.5 M voxels; the float64 working copies below would
        # cost ~1 GB at once, so they are made a few million rows at a time.
        for start in range(0, int(labels_v.numel()), self._CHUNK):
            self._update_valid(probs_v[start:start + self._CHUNK].double(),
                               labels_v[start:start + self._CHUNK])

    _CHUNK = 2_000_000

    def _update_valid(self, p: Tensor, y: Tensor) -> None:
        """Accumulate rows already filtered to valid labels (``p`` float64, ``y`` int64)."""
        C = self.num_classes
        n = int(y.numel())
        if n == 0:
            return

        onehot = torch.zeros_like(p)
        onehot.scatter_(1, y.unsqueeze(1), 1.0)

        self._brier_sum += float(((p - onehot) ** 2).sum().item())
        nll = -torch.log(p.gather(1, y.unsqueeze(1)).squeeze(1).clamp_min(_LOG_EPS))
        self._nll_sum += float(nll.sum().item())
        self._nll_sum_by_class += torch.bincount(y, weights=nll, minlength=C).cpu()
        self._count_by_class += torch.bincount(y, minlength=C).double().cpu()
        self._n += n

        K = self.num_bins
        bins = (p * K).long().clamp_(0, K - 1)  # (n, C); p == 1.0 falls in the last bin
        for c in range(C):
            b = bins[:, c]
            self._cw_conf[c] += torch.bincount(b, weights=p[:, c], minlength=K).cpu()
            self._cw_pos[c] += torch.bincount(b, weights=onehot[:, c], minlength=K).cpu()
            self._cw_count[c] += torch.bincount(b, minlength=K).double().cpu()

    def compute(self) -> Dict[str, Any]:
        """Return the pooled scores.

        Returns:
            Dict with ``n_valid``, ``brier``, ``nll``, ``nll_per_class`` (mean ``-log p_y``
            over voxels whose label is that class; ``None`` for a class with no voxels),
            ``classwise_ece`` (one per class), ``classwise_ece_mean`` (all classes),
            ``classwise_ece_mean_occupied`` (classes ``1:``), and the per-class reliability
            bins ``classwise_bin_confidence`` / ``classwise_bin_frequency`` /
            ``classwise_bin_count`` (each ``num_classes x num_bins``).
        """
        C = self.num_classes
        if self._n == 0:
            return {
                "n_valid": 0, "brier": None, "nll": None, "nll_per_class": [None] * C,
                "classwise_ece": [None] * C, "classwise_ece_mean": None,
                "classwise_ece_mean_occupied": None, "classwise_bin_confidence": [],
                "classwise_bin_frequency": [], "classwise_bin_count": [],
            }
        n = float(self._n)
        safe = self._cw_count.clamp_min(1.0)
        bin_conf = self._cw_conf / safe
        bin_freq = self._cw_pos / safe
        # Each class's ECE is weighted over all n voxels: every voxel lands in exactly one bin
        # for every class, so each row of _cw_count sums to n.
        cw_ece = ((self._cw_count / n) * (bin_conf - bin_freq).abs()).sum(dim=1)
        nll_per_class: List[Any] = [
            float(self._nll_sum_by_class[c] / self._count_by_class[c]) if self._count_by_class[c] > 0 else None
            for c in range(C)
        ]
        return {
            "n_valid": int(self._n),
            "brier": self._brier_sum / n,
            "nll": self._nll_sum / n,
            "nll_per_class": nll_per_class,
            "count_per_class": [int(v) for v in self._count_by_class.tolist()],
            "classwise_ece": cw_ece.tolist(),
            "classwise_ece_mean": float(cw_ece.mean()),
            "classwise_ece_mean_occupied": float(cw_ece[1:].mean()),
            "classwise_bin_confidence": bin_conf.tolist(),
            "classwise_bin_frequency": bin_freq.tolist(),
            "classwise_bin_count": self._cw_count.tolist(),
        }
