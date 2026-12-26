"""Rendering helpers shared by the qualitative tools (``tools/render_panels.py``,
``tools/render_drive_videos.py``).

Everything here returns plain ``uint8`` RGB arrays rather than matplotlib figures, so that
every panel of every model comes out at the same pixel size and the same pixel-to-metre
mapping. That is what lets panels from different models be laid side by side, or stacked in
an editor, without any of them being rescaled or shifted.
"""

from drift.vis.bev import (
    BevGeometry,
    class_bev,
    colorize_classes,
    colorize_errors,
    colorize_scalar,
    draw_ego,
    error_bev,
    lidar_density,
    orient,
    upscale,
)
from drift.vis.media import save_png, write_gif, write_mp4
from drift.vis.palette import CLASS_RGB, ERROR_RGB, class_names

__all__ = [
    "BevGeometry",
    "CLASS_RGB",
    "ERROR_RGB",
    "class_bev",
    "class_names",
    "colorize_classes",
    "colorize_errors",
    "colorize_scalar",
    "draw_ego",
    "error_bev",
    "lidar_density",
    "orient",
    "save_png",
    "upscale",
    "write_gif",
    "write_mp4",
]
