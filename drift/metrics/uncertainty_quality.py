"""Does an uncertainty score point at the voxels the model gets wrong?

Calibration (ECE, Brier, NLL) measures whether the *occupancy probabilities* are honest. It
says nothing about DRIFT's separate per-voxel uncertainty head (``log_var``), which is
trained to be large where the classification loss is large. The direct test of such a head
is error detection: rank voxels by the score and ask whether the wrong predictions sit at
the top. Two standard summaries are reported:

- **AUROC** for separating wrong from correct voxels by the score (0.5 = no information).
- **Sparsification** (Ilg et al., ECCV 2018): remove the most-uncertain fraction ``f`` of
  voxels and plot the error rate of the rest. The *oracle* removes the wrong voxels first;
  **AUSE** is the area between the model's curve and the oracle's (lower is better), and
  **AURG** is the area between the random-removal line and the model's curve (higher is
  better, 0 = no better than random).

The same accumulator is run on the head's ``log_var`` and on scores read off the softmax
(entropy, ``1 - max p``), so the head can be compared with what the probabilities already
give for free. Billions of voxels are involved, so scores are binned into a fixed histogram
per class of outcome rather than stored; with the default 2000 bins the binning error in
AUROC is far below the differences that matter.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
from torch import Tensor

__all__ = ["ErrorDetectionHistogram"]


class ErrorDetectionHistogram:
    """Histogram-based AUROC and sparsification curve for an uncertainty score.

    Args:
        lo: Lower end of the score range; smaller scores are clamped into the first bin.
        hi: Upper end of the score range; larger scores are clamped into the last bin.
        num_bins: Number of equal-width score bins.
        num_fractions: Points on the sparsification curve, from removing 0% to 99%.
    """

    def __init__(self, lo: float, hi: float, num_bins: int = 2000, num_fractions: int = 100) -> None:
        if not hi > lo:
            raise ValueError(f"need hi > lo, got lo={lo}, hi={hi}")
        if num_bins < 2:
            raise ValueError(f"num_bins must be >= 2, got {num_bins}")
        self.lo, self.hi, self.num_bins = float(lo), float(hi), int(num_bins)
        self.num_fractions = int(num_fractions)
        self._err = torch.zeros(self.num_bins, dtype=torch.float64)
        self._ok = torch.zeros(self.num_bins, dtype=torch.float64)

    @torch.no_grad()
    def update(self, score: Tensor, error: Tensor) -> None:
        """Accumulate voxels.

        Args:
            score: ``(N,)`` uncertainty score; larger = more uncertain.
            error: ``(N,)`` bool, ``True`` where the prediction is wrong.
        """
        score = score.reshape(-1).float()
        error = error.reshape(-1).bool()
        if score.shape != error.shape:
            raise ValueError(f"score {tuple(score.shape)} and error {tuple(error.shape)} differ in size")
        if score.numel() == 0:
            return
        scale = self.num_bins / (self.hi - self.lo)
        idx = ((score - self.lo) * scale).floor().long().clamp_(0, self.num_bins - 1)
        # A NaN score would land at an arbitrary index after .long(); it is counted as the most
        # uncertain bin so it is visible in the curve instead of silently looking confident.
        idx = torch.where(torch.isnan(score), torch.full_like(idx, self.num_bins - 1), idx)
        self._err += torch.bincount(idx[error], minlength=self.num_bins).double().cpu()
        self._ok += torch.bincount(idx[~error], minlength=self.num_bins).double().cpu()

    def compute(self) -> Dict[str, Any]:
        """Return AUROC, the sparsification curves, AUSE and AURG.

        Returns:
            Dict with ``n``, ``n_error``, ``error_rate``, ``auroc``, ``fractions`` and the
            ``curve`` / ``oracle`` / ``random`` error rates at each fraction removed, plus
            ``ause`` and ``aurg`` (areas over the fraction axis, so in error-rate units). All
            values are ``None`` when there are no voxels, and ``auroc`` is ``None`` when one
            outcome is absent.
        """
        E = float(self._err.sum())
        O = float(self._ok.sum())
        N = E + O
        out: Dict[str, Any] = {"n": int(N), "n_error": int(E)}
        if N == 0:
            out.update({"error_rate": None, "auroc": None, "fractions": [], "curve": [],
                        "oracle": [], "random": [], "ause": None, "aurg": None})
            return out
        out["error_rate"] = E / N

        # AUROC = P(score_error > score_correct) + 0.5 * P(tie). Ties are voxels in the same bin.
        if E > 0 and O > 0:
            ok_below = torch.cumsum(self._ok, 0) - self._ok
            out["auroc"] = float(((self._err * (ok_below + 0.5 * self._ok)).sum() / (E * O)).item())
        else:
            out["auroc"] = None

        # Remove voxels from the most uncertain bin downwards. Within a bin the error share is
        # taken as uniform, i.e. the removed-error count is interpolated linearly in the count.
        err_desc = torch.flip(self._err, [0])
        tot_desc = torch.flip(self._err + self._ok, [0])
        cum_tot = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(tot_desc, 0)])
        cum_err = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(err_desc, 0)])

        fractions = torch.linspace(0.0, 0.99, self.num_fractions, dtype=torch.float64)
        removed = fractions * N
        removed_err = _interp(removed, cum_tot, cum_err)
        remaining = N - removed
        curve = (E - removed_err).clamp_min(0.0) / remaining
        oracle = (E - removed).clamp_min(0.0) / remaining
        random = torch.full_like(fractions, E / N)

        def area(y: Tensor) -> float:
            return float(torch.trapezoid(y, fractions).item())

        out.update({
            "fractions": fractions.tolist(),
            "curve": curve.tolist(),
            "oracle": oracle.tolist(),
            "random": random.tolist(),
            "ause": area(curve) - area(oracle),
            "aurg": area(random) - area(curve),
        })
        return out


def _interp(x: Tensor, xp: Tensor, fp: Tensor) -> Tensor:
    """1-D linear interpolation of ``fp`` (at increasing ``xp``) onto ``x``.

    ``xp`` may contain repeated values (empty bins); the right-most matching segment is used,
    which is exact for a cumulative count.
    """
    idx = torch.searchsorted(xp, x, right=True).clamp(1, xp.numel() - 1)
    x0, x1 = xp[idx - 1], xp[idx]
    f0, f1 = fp[idx - 1], fp[idx]
    w = torch.where(x1 > x0, (x - x0) / (x1 - x0).clamp_min(1e-30), torch.zeros_like(x))
    return f0 + w.clamp(0.0, 1.0) * (f1 - f0)
