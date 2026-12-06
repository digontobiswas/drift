"""Object-level motion metrics (ADE / FDE) derived from the dense flow head.

``FlowEPEMetric`` scores the flow field voxel by voxel. On this dataset that number mixes two
things: the ground-truth flow of a voxel is the offset from *that voxel* to its object's
centroid in the previous frame (``tools/prepare_nuscenes.py::_build_flow``), so most of its
magnitude is the voxel's position inside the object, not the object's motion. A reviewer
asking for ADE / FDE wants the motion part alone, per object.

Because the ground-truth flow is a centroid offset, the object's motion falls out exactly by
averaging over its voxels. For object ``k`` at output frame ``t``, with ``V`` its latent voxels
(the instance map max-pooled to the latent grid, as in preprocessing) and ``p_v`` their
centres::

    mean_v f_v = c_k(t-1) - mean_v p_v = c_k(t-1) - c_k(t)

so the object's step displacement is ``d_k(t) = -mean_v f_v``. Averaging the *predicted* flow
over the same voxels gives the predicted step ``d^_k(t)``. Chaining the steps from output
frame 0 (the present keyframe, where the ground truth has no previous centroid) gives a predicted and a
true trajectory, from which:

- **ADE**: mean over horizons +0.5 ... +2.5 s of ``||c^_k(t) - c_k(t)||``,
- **FDE**: the same at the last horizon (+2.5 s),
- **per-horizon displacement error**, and the **per-step error** ``||d^_k(t) - d_k(t)||`` for
  every (object, step) pair, including tracks that are not visible at every horizon.

Only objects visible at every output frame contribute to ADE / FDE. Objects are split into
*moving* and *static* by the speed of their ground-truth box at the first frame they appear
(``> moving_speed`` m/s in the ground plane), so parked cars do not hide the moving ones. A
**zero-motion baseline** (predict ``d^ = 0``) is reported alongside, as the floor any useful
motion prediction must beat.

Caveat, stated in every report: the predicted object masks are the *ground-truth* ones. These
metrics isolate the quality of the predicted motion given where the objects are; they do not
penalise missed or hallucinated objects, which the occupancy IoU already does. Each output
frame is expressed in its own LiDAR frame, so a displacement includes ego motion; this is
identical for prediction and ground truth and cancels in the error, but it is why the
moving/static split uses box velocity rather than displacement.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch
from torch import Tensor

__all__ = ["ObjectMotionMetric", "latent_instance_map"]

_IGNORE_FLOW = 255.0
_LATENT_VOXEL_METRES = 0.8
GROUPS = ("all", "moving", "static")


def latent_instance_map(gt_instance: Tensor, ratio: int) -> Tensor:
    """Max-pool a full-resolution instance map to the latent grid (as preprocessing does).

    Args:
        gt_instance: ``(..., X, Y, Z)`` integer instance ids, ``0`` = background.
        ratio: Block edge length.

    Returns:
        ``(..., X/ratio, Y/ratio, Z/ratio)`` int64 ids.
    """
    *lead, X, Y, Z = gt_instance.shape
    if X % ratio or Y % ratio or Z % ratio:
        raise ValueError(f"spatial dims {(X, Y, Z)} must all be divisible by ratio={ratio}")
    n = len(lead)
    # Pool in the stored (int16) dtype and widen only the 64x smaller result: a full-resolution
    # int64 copy of a (B, T_o, 512, 512, 40) map would cost ~500 MB on its own.
    b = gt_instance.reshape(*lead, X // ratio, ratio, Y // ratio, ratio, Z // ratio, ratio)
    return b.amax(dim=(n + 1, n + 3, n + 5)).long()


class ObjectMotionMetric:
    """Accumulates object-level ADE / FDE from dense flow over a whole split.

    Args:
        num_frames: ``T_o``.
        frame_dt: Seconds between output frames (0.5 on Cam4DOcc).
        voxel_size: Metres per latent voxel; flow is stored in latent-voxel units.
        moving_speed: Ground-plane speed (m/s) above which an object counts as moving.
        ignore_value: Flow sentinel for voxels without a ground-truth previous centroid.
    """

    def __init__(
        self,
        num_frames: int,
        frame_dt: float = 0.5,
        voxel_size: float = _LATENT_VOXEL_METRES,
        moving_speed: float = 0.5,
        ignore_value: float = _IGNORE_FLOW,
    ) -> None:
        if num_frames < 2:
            raise ValueError(f"need at least 2 output frames for motion, got {num_frames}")
        self.T = num_frames
        self.frame_dt = frame_dt
        self.voxel_size = voxel_size
        self.moving_speed = moving_speed
        self.ignore_value = ignore_value
        steps = self.T - 1
        z = lambda: {g: torch.zeros(steps, dtype=torch.float64) for g in GROUPS}  # noqa: E731
        self._disp_err = z()       # sum over full tracks of ||c^ - c|| per horizon
        self._disp_err_zero = z()  # same for the zero-motion baseline
        self._step_err = z()       # sum over all (object, step) of ||d^ - d||
        self._step_err_zero = z()
        self._step_count = z()
        self._n_full = {g: 0 for g in GROUPS}
        # Per-object records of every full track, for paired statistics between two models
        # (tools/motion_bootstrap.py). Samples are numbered in the order update() sees them.
        self._records: List[tuple] = []
        self._next_sample = 0

    # ------------------------------------------------------------------ accumulation
    @torch.no_grad()
    def update(
        self,
        flow_pred: Tensor,
        gt_flow: Tensor,
        gt_instance: Tensor,
        gt_boxes: Optional[Sequence[Sequence[Any]]] = None,
    ) -> None:
        """Accumulate one batch.

        Args:
            flow_pred: ``(B, T_o, 3, x, y, z)`` predicted flow, latent-voxel units.
            gt_flow: Same shape, ground truth, ``ignore_value`` where undefined.
            gt_instance: ``(B, T_o, X, Y, Z)`` full-resolution instance ids.
            gt_boxes: ``List[B][T_o]`` of box sets with ``track_id`` and ``velocity``, used
                only for the moving / static split; ``None`` puts every object in ``all``.
        """
        if flow_pred.shape != gt_flow.shape or flow_pred.dim() != 6 or flow_pred.shape[2] != 3:
            raise ValueError(f"flow shapes must match as (B,T,3,x,y,z): {tuple(flow_pred.shape)} vs {tuple(gt_flow.shape)}")
        B, T = flow_pred.shape[:2]
        if T != self.T:
            raise ValueError(f"got T_o={T}, metric built for {self.T}")
        ratio = gt_instance.shape[-1] // flow_pred.shape[-1]
        inst = latent_instance_map(gt_instance, ratio)  # (B,T,x,y,z)
        if inst.shape[-3:] != flow_pred.shape[-3:]:
            raise ValueError(f"instance map {tuple(inst.shape)} does not pool to flow grid {tuple(flow_pred.shape)}")

        for b in range(B):
            steps = self._object_steps(flow_pred[b].float(), gt_flow[b].float(), inst[b])
            speeds = self._object_speeds(gt_boxes[b]) if gt_boxes is not None else {}
            self._accumulate(steps, speeds, sample_index=self._next_sample)
            self._next_sample += 1

    def _object_steps(self, fp: Tensor, fg: Tensor, inst: Tensor) -> Dict[int, Dict[int, tuple]]:
        """Per object, per step ``t >= 1``: (predicted, true) displacement in metres."""
        out: Dict[int, Dict[int, tuple]] = {}
        for t in range(1, self.T):
            valid = (fg[t] != self.ignore_value).all(dim=0) & (inst[t] > 0)
            if not bool(valid.any()):
                continue
            ids = inst[t][valid]
            uniq, idx = torch.unique(ids, return_inverse=True)
            n = torch.bincount(idx, minlength=uniq.numel()).double().unsqueeze(1)
            sums_p = torch.zeros(uniq.numel(), 3, dtype=torch.float64, device=fp.device)
            sums_g = torch.zeros_like(sums_p)
            sums_p.index_add_(0, idx, fp[t][:, valid].t().double())
            sums_g.index_add_(0, idx, fg[t][:, valid].t().double())
            d_pred = (-sums_p / n * self.voxel_size).cpu()
            d_true = (-sums_g / n * self.voxel_size).cpu()
            for j, k in enumerate(uniq.tolist()):
                out.setdefault(int(k), {})[t] = (d_pred[j], d_true[j])
        return out

    def _object_speeds(self, boxes_per_frame: Sequence[Any]) -> Dict[int, float]:
        """Ground-plane speed of every track at the first frame it has a box."""
        speeds: Dict[int, float] = {}
        for boxes in boxes_per_frame:
            if boxes is None or getattr(boxes, "track_id", None) is None:
                continue
            tids = boxes.track_id.reshape(-1).tolist()
            vel = boxes.velocity.reshape(-1, 3).float().cpu()
            for i, k in enumerate(tids):
                if int(k) not in speeds:
                    speeds[int(k)] = float(vel[i, :2].norm())
        return speeds

    def _groups_for(self, k: int, speeds: Dict[int, float]) -> List[str]:
        if k not in speeds:
            return ["all"]
        return ["all", "moving" if speeds[k] > self.moving_speed else "static"]

    def _accumulate(self, steps: Dict[int, Dict[int, tuple]], speeds: Dict[int, float],
                    sample_index: int = -1) -> None:
        for k, per_t in steps.items():
            groups = self._groups_for(k, speeds)
            for t, (dp, dt_) in per_t.items():
                e = float((dp - dt_).norm())
                e0 = float(dt_.norm())
                for g in groups:
                    self._step_err[g][t - 1] += e
                    self._step_err_zero[g][t - 1] += e0
                    self._step_count[g][t - 1] += 1
            if len(per_t) != self.T - 1:  # not visible at every horizon: no full trajectory
                continue
            cum_p = torch.zeros(3, dtype=torch.float64)
            cum_g = torch.zeros(3, dtype=torch.float64)
            errs, errs0 = [], []
            for t in range(1, self.T):
                cum_p = cum_p + per_t[t][0]
                cum_g = cum_g + per_t[t][1]
                errs.append(float((cum_p - cum_g).norm()))
                errs0.append(float(cum_g.norm()))
            for g in groups:
                self._disp_err[g] += torch.tensor(errs, dtype=torch.float64)
                self._disp_err_zero[g] += torch.tensor(errs0, dtype=torch.float64)
                self._n_full[g] += 1
            moving = -1 if k not in speeds else int(speeds[k] > self.moving_speed)
            self._records.append((sample_index, int(k), moving, errs))

    def object_records(self) -> Dict[str, Any]:
        """Every full track seen so far, as numpy arrays ready for ``np.savez``.

        Returns:
            ``sample_index`` and ``track_id`` (identify the object; the same pair refers to the
            same ground-truth object in any model's run over the same split), ``moving``
            (1 moving, 0 static, -1 unknown) and ``disp_err`` ``(N, T_o-1)`` displacement error
            in metres at each horizon.
        """
        import numpy as np

        n, h = len(self._records), self.T - 1
        return {
            "sample_index": np.array([r[0] for r in self._records], dtype=np.int64).reshape(n),
            "track_id": np.array([r[1] for r in self._records], dtype=np.int64).reshape(n),
            "moving": np.array([r[2] for r in self._records], dtype=np.int8).reshape(n),
            "disp_err": np.array([r[3] for r in self._records], dtype=np.float64).reshape(n, h),
            "horizons_s": np.array([self.frame_dt * t for t in range(1, self.T)]),
        }

    # ----------------------------------------------------------------------- results
    def compute(self) -> Dict[str, Any]:
        """Return ADE / FDE, per-horizon displacement error and per-step error per group.

        Returns:
            ``{"horizons_s": [...], "groups": {group: {...}}, "moving_speed_mps": ...}`` where each
            group has ``n_objects_full_track``, ``ade``, ``fde``, ``ade_zero_motion``,
            ``fde_zero_motion``, ``displacement_error_per_horizon`` (and ``_zero_motion``),
            ``n_object_steps``, ``step_error`` (pooled over steps), ``step_error_zero_motion``
            and ``step_error_per_step``. Distances in metres; ``None`` where nothing was seen.
        """
        horizons = [self.frame_dt * t for t in range(1, self.T)]  # frame 0 is the present
        groups: Dict[str, Any] = {}
        for g in GROUPS:
            n = self._n_full[g]
            per_h = (self._disp_err[g] / n).tolist() if n else [None] * (self.T - 1)
            per_h0 = (self._disp_err_zero[g] / n).tolist() if n else [None] * (self.T - 1)
            cnt = self._step_count[g]
            n_steps = int(cnt.sum())
            groups[g] = {
                "n_objects_full_track": n,
                "ade": float(self._disp_err[g].sum() / (n * (self.T - 1))) if n else None,
                "fde": per_h[-1],
                "ade_zero_motion": float(self._disp_err_zero[g].sum() / (n * (self.T - 1))) if n else None,
                "fde_zero_motion": per_h0[-1],
                "displacement_error_per_horizon": per_h,
                "displacement_error_per_horizon_zero_motion": per_h0,
                "n_object_steps": n_steps,
                "step_error": float(self._step_err[g].sum() / n_steps) if n_steps else None,
                "step_error_zero_motion": float(self._step_err_zero[g].sum() / n_steps) if n_steps else None,
                "step_error_per_step": [
                    float(self._step_err[g][i] / cnt[i]) if cnt[i] > 0 else None for i in range(self.T - 1)
                ],
            }
        return {"horizons_s": horizons, "moving_speed_mps": self.moving_speed,
                "object_masks": "ground truth", "groups": groups}
