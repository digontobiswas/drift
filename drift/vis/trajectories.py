"""Per-object forecast trajectories from the dense flow head, and their BEV overlay.

The trajectories are built exactly the way ``drift.metrics.motion.ObjectMotionMetric`` builds
them for ADE / FDE -- the same step displacements, chained from the present keyframe -- so a
trajectory drawn in a figure and the number in the motion table describe the same thing. As in
the metric, the object masks come from the ground truth: the picture shows how well each
object's *motion* was forecast, not whether the object was detected (the occupancy panels show
that).

Positions are chained in the present frame's coordinates. Each output frame is stored in its
own LiDAR frame, so a chained position also carries the ego car's motion; that is identical for
forecast and ground truth and cancels in the error, but it means a parked car seen from a moving
ego appears to drift backwards in both tracks alike.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

import numpy as np
import torch

from drift.metrics.motion import ObjectMotionMetric, latent_instance_map
from drift.vis.bev import BevGeometry
from drift.vis.palette import TRAJ_GT_RGB, TRAJ_PRED_RGB

__all__ = ["Track", "object_tracks", "overlay_tracks"]


@dataclass
class Track:
    """One object's forecast and true trajectory over the output frames."""

    track_id: int
    moving: Optional[bool]       # None when the sample carries no box velocities
    true_xy: np.ndarray          # (T, 2) metres, frame 0 = present centroid
    pred_xy: np.ndarray          # (T, 2) metres
    ade: float
    fde: float


def object_tracks(
    flow_pred: torch.Tensor,
    gt_flow: torch.Tensor,
    gt_instance: torch.Tensor,
    point_cloud_range: Sequence[float],
    gt_boxes: Optional[Sequence[Any]] = None,
    moving_speed: float = 0.5,
) -> List[Track]:
    """Full trajectories of every object visible at every output frame.

    Args:
        flow_pred: ``(T, 3, x, y, z)`` predicted flow (latent-voxel units), one sample.
        gt_flow: Same shape, ground truth.
        gt_instance: ``(T, X, Y, Z)`` full-resolution instance ids.
        point_cloud_range: Grid extent in metres.
        gt_boxes: Per output frame, box sets with ``track_id`` / ``velocity`` (optional).
        moving_speed: Speed (m/s) above which an object counts as moving, as in the metric.
    """
    T = flow_pred.shape[0]
    voxel = (point_cloud_range[3] - point_cloud_range[0]) / flow_pred.shape[-3]
    metric = ObjectMotionMetric(num_frames=T, voxel_size=voxel, moving_speed=moving_speed)
    ratio = gt_instance.shape[-1] // flow_pred.shape[-1]
    inst_lat = latent_instance_map(gt_instance.cpu(), ratio)
    steps = metric._object_steps(flow_pred.float().cpu(), gt_flow.float().cpu(), inst_lat)
    speeds = metric._object_speeds(gt_boxes) if gt_boxes is not None else {}

    # Present-frame centroids from the full-resolution instance map (sharper than latent).
    inst0 = gt_instance[0].cpu().numpy()
    pcr = np.asarray(point_cloud_range, dtype=np.float64)
    vs = (pcr[3:] - pcr[:3]) / np.array(inst0.shape)
    occ = np.argwhere(inst0 > 0)
    ids0 = inst0[inst0 > 0]
    centres = {}
    if len(occ):
        uniq, inv = np.unique(ids0, return_inverse=True)
        sums = np.zeros((len(uniq), 2))
        np.add.at(sums, inv, (occ[:, :2] + 0.5) * vs[:2] + pcr[:2])
        cnt = np.bincount(inv, minlength=len(uniq))[:, None]
        centres = {int(k): sums[j] / cnt[j] for j, k in enumerate(uniq)}

    tracks: List[Track] = []
    for k, per_t in steps.items():
        if len(per_t) != T - 1 or k not in centres:
            continue
        true_xy = [centres[k]]
        pred_xy = [centres[k]]
        for t in range(1, T):
            dp, dt_ = per_t[t]
            pred_xy.append(pred_xy[-1] + dp.numpy()[:2])
            true_xy.append(true_xy[-1] + dt_.numpy()[:2])
        tp, pp = np.array(true_xy), np.array(pred_xy)
        # ADE / FDE as in the metric (3D displacement there; the z part is negligible here).
        err = np.linalg.norm(pp[1:] - tp[1:], axis=1)
        tracks.append(Track(
            track_id=int(k),
            moving=(speeds[k] > moving_speed) if k in speeds else None,
            true_xy=tp, pred_xy=pp, ade=float(err.mean()), fde=float(err[-1]),
        ))
    return tracks


def overlay_tracks(
    base: np.ndarray,
    geom: BevGeometry,
    tracks: Sequence[Track],
    include_static: bool = False,
    line_scale: float = 1.0,
) -> np.ndarray:
    """Draw tracks over an oriented BEV image; returns a new image of the same size.

    Ground truth: solid ink line, dots at each horizon. Forecast: dashed vermillion line ending
    in a filled triangle. The present position is a hollow ring shared by both.
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    h, w = base.shape[:2]
    fig = Figure(figsize=(w / 100, h / 100), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(base, extent=(0, w, h, 0), interpolation="nearest")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")

    gt_c = np.asarray(TRAJ_GT_RGB) / 255.0
    pr_c = np.asarray(TRAJ_PRED_RGB) / 255.0
    lw = 1.6 * line_scale
    ms = 3.2 * line_scale
    for tr in tracks:
        if tr.moving is False and not include_static:
            continue
        g = geom.to_px(tr.true_xy)
        p = geom.to_px(tr.pred_xy)
        ax.plot(g[:, 0], g[:, 1], "-", color=gt_c, lw=lw, solid_capstyle="round", zorder=3)
        ax.plot(g[1:, 0], g[1:, 1], "o", color=gt_c, ms=ms, zorder=4)
        ax.plot(p[:, 0], p[:, 1], "--", color=pr_c, lw=lw, dashes=(3, 1.6), zorder=5)
        if len(p) > 1:
            d = p[-1] - p[-2]
            ang = np.degrees(np.arctan2(-d[1], d[0])) - 90 if np.linalg.norm(d) > 1e-6 else 0.0
            ax.plot(p[-1, 0], p[-1, 1], marker=(3, 0, ang), color=pr_c, ms=ms * 2.1, zorder=6)
        ax.plot(g[0, 0], g[0, 1], "o", mfc="white", mec=gt_c, mew=1.2 * line_scale,
                ms=ms * 1.7, zorder=7)

    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
