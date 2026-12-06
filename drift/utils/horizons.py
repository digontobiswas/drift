"""What time each output frame refers to, in one place.

``tools/prepare_nuscenes.py`` builds the ground truth from
``output_tokens = chain[T_p - 1 : T_p - 1 + T_o]``: output frame ``0`` is the **present**
keyframe and frame ``t`` is ``t`` keyframes (``0.5 * t`` s at nuScenes' 2 Hz) after it. This
was checked on the val data itself: the static voxels of output frame 0 coincide exactly with
the present LiDAR sweep (overlap 1.00 on every sample checked), while output frame 1 matches
none of the input sweeps.

So with ``T_o = 6`` the outputs cover **t = 0 (now), +0.5, ..., +2.5 s**, ``IoU_c`` is
present-frame estimation exactly as Cam4DOcc defines it, and ``IoU_f`` pools +0.5 ... +2.5 s.
Earlier labels of ``(t + 1) * 0.5`` s (+0.5 ... +3.0 s) came from the synthetic dataset's
convention and were wrong for the real data; every label in the tools now comes from here.
"""

from __future__ import annotations

__all__ = ["FRAME_DT_S", "frame_time_s", "frame_label"]

FRAME_DT_S = 0.5


def frame_time_s(t: int, dt: float = FRAME_DT_S) -> float:
    """Seconds after the present for output frame ``t`` (frame 0 is the present)."""
    return dt * t


def frame_label(t: int, dt: float = FRAME_DT_S) -> str:
    """Short panel / column label: ``"now"`` for frame 0, ``"+1.5s"`` style otherwise."""
    return "now" if t == 0 else f"+{frame_time_s(t, dt):.1f}s"
