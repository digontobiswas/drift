"""The one set of colours every DRIFT figure, panel and video uses.

The values are the ones ``tools/visualize_scenes.py`` already established, as 0-255 integers.
A colour means one thing everywhere: vermillion is a movable object in an occupancy panel and
is never reused for an error category, so a reader comparing a forecast panel with an error
panel never has to ask which sense is meant.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

RGB = Tuple[int, int, int]


def _u8(rgb: Tuple[float, float, float]) -> RGB:
    return tuple(int(round(c * 255)) for c in rgb)  # type: ignore[return-value]


# Occupancy classes for the 3-class GMO protocol: 0 free, 1 static (GSO), 2 movable (GMO).
FREE_RGB: RGB = _u8((0.97, 0.97, 0.96))
STATIC_RGB: RGB = _u8((0.60, 0.72, 0.82))
MOVABLE_RGB: RGB = _u8((0.84, 0.31, 0.00))
CLASS_RGB: List[RGB] = [FREE_RGB, STATIC_RGB, MOVABLE_RGB]

# Disagreement between forecast and ground truth, in the index order of ``bev.error_bev``.
ERROR_RGB: List[RGB] = [
    _u8((0.97, 0.97, 0.96)),  # 0 correct (including correctly free)
    _u8((0.00, 0.45, 0.70)),  # 1 missed: GT occupied, predicted free
    _u8((0.48, 0.20, 0.58)),  # 2 spurious: predicted occupied, GT free
    _u8((0.90, 0.62, 0.00)),  # 3 wrong class: both occupied, classes differ
]
ERROR_NAMES: List[str] = ["correct", "missed (GT only)", "spurious (forecast only)", "wrong class"]

EGO_RGB: RGB = (26, 26, 26)
INK_RGB: RGB = (26, 26, 26)
GRID_RGB: RGB = (216, 216, 216)

# Trajectory overlays. Ground truth is ink (it is the reference, not the subject); the
# forecast takes the movable-object vermillion because it is the forecast of one.
TRAJ_GT_RGB: RGB = INK_RGB
TRAJ_PRED_RGB: RGB = MOVABLE_RGB

GMO_CLASS_NAMES: List[str] = ["free", "static (GSO)", "movable (GMO)"]


def class_names(num_classes: int) -> List[str]:
    """Legend names for a class count; generic names when it is not the 3-class preset."""
    if num_classes == len(GMO_CLASS_NAMES):
        return list(GMO_CLASS_NAMES)
    return [f"class {i}" for i in range(num_classes)]


def get_cmap(name: str):
    """A matplotlib colormap by name, on old (<3.5) and new matplotlib alike."""
    import matplotlib

    registry = getattr(matplotlib, "colormaps", None)
    if registry is not None:
        return registry[name]
    from matplotlib import cm  # pragma: no cover - old matplotlib

    return cm.get_cmap(name)


def class_colours(num_classes: int) -> List[RGB]:
    """One colour per class. Beyond the three GMO classes, a qualitative ramp is appended."""
    if num_classes <= 3:
        return CLASS_RGB[:max(num_classes, 1)]
    import numpy as np

    tab = get_cmap("tab20")
    pos = np.linspace(0, 1, num_classes - 3)
    return CLASS_RGB + [_u8(tuple(tab(float(v))[:3])) for v in pos]


def as_dict() -> Dict[str, object]:
    """The palette as plain data, written beside the panels so an editor can match it."""
    return {
        "classes": {n: c for n, c in zip(GMO_CLASS_NAMES, CLASS_RGB)},
        "errors": {n: c for n, c in zip(ERROR_NAMES, ERROR_RGB)},
        "ego": EGO_RGB,
        "trajectory_ground_truth": TRAJ_GT_RGB,
        "trajectory_forecast": TRAJ_PRED_RGB,
    }
