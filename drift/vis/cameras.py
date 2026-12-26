"""Camera inputs as displayable images, and the usual six-view surround layout."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from drift.vis.media import hstack, vstack

__all__ = ["CAM_NAMES", "SURROUND_LAYOUT", "to_uint8", "surround"]

# Order the dataset stores the six views in (tools/prepare_nuscenes.py::CAM_NAMES).
CAM_NAMES = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK",
             "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
# Top row looks forward (left, front, right); bottom row looks back.
SURROUND_LAYOUT = ((5, 0, 1), (4, 3, 2))

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_uint8(chw: np.ndarray) -> np.ndarray:
    """``(3, H, W)`` network input -> ``(H, W, 3)`` uint8.

    The dataset normalizes with ImageNet statistics (``drift/data/cam4docc_dataset.py``), so
    that is undone exactly. Any real photo normalized that way has negative values (every
    pixel darker than the channel mean), which is how it is recognised; a non-negative array
    is taken as 0-1 or 0-255 pixels, and anything out of range falls back to min-max scaling.
    """
    hwc = np.transpose(np.asarray(chw, dtype=np.float32), (1, 2, 0))
    lo, hi = float(hwc.min()), float(hwc.max())
    if -3.0 < lo < 0.0 and hi < 3.5:
        x = hwc * _STD + _MEAN
    elif lo >= 0.0 and hi <= 1.0 + 1e-6:
        x = hwc
    elif lo >= 0.0 and hi <= 255.0 + 1e-3:
        x = hwc / 255.0
    else:
        x = (hwc - lo) / max(hi - lo, 1e-6)
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def surround(views: Sequence[np.ndarray], gap: int = 4) -> np.ndarray:
    """Six uint8 views in the 2x3 surround layout; fewer views are laid out in one row."""
    if len(views) != 6:
        return hstack(list(views), gap=gap)
    rows: List[np.ndarray] = [hstack([views[i] for i in r], gap=gap) for r in SURROUND_LAYOUT]
    return vstack(rows, gap=gap)
