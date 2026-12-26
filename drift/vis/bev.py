"""Bird's-eye-view rasters as ``uint8`` RGB arrays, all on one shared pixel grid.

Orientation
-----------
Grids are indexed ``[ix, iy, iz]`` in the nuScenes LiDAR frame (x to the right of the car, y
forward, z up). :func:`orient` turns an ``(X, Y, ...)`` array into image rows and columns so
that forward is up and right is right -- the way a driver reads a map. It is the same
transform ``tools/visualize_scenes.py`` applies (``flipud(arr.T)``), so new panels line up
with the existing scene pages.

:class:`BevGeometry` is the single source of the metres-to-pixel mapping. Every overlay (ego
car, trajectories) goes through it, so an overlay can never sit half a cell off the raster it
is drawn on, whatever the upscale factor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from drift.vis.palette import EGO_RGB, ERROR_RGB, FREE_RGB, class_colours

__all__ = [
    "BevGeometry",
    "class_bev",
    "colorize_classes",
    "colorize_errors",
    "colorize_scalar",
    "draw_ego",
    "error_bev",
    "lidar_density",
    "orient",
    "upscale",
]

# nuScenes ego footprint (Renault Zoe): about 1.73 m wide and 4.08 m long. Drawn as a marker,
# not as occupancy, so a reader can tell where the car is and which way it faces.
EGO_WIDTH_M = 1.73
EGO_LENGTH_M = 4.08


@dataclass(frozen=True)
class BevGeometry:
    """Maps metres in the LiDAR frame to pixels of an oriented, upscaled BEV image.

    Attributes:
        point_cloud_range: ``[x_min, y_min, z_min, x_max, y_max, z_max]`` in metres.
        grid_xy: ``(X, Y)`` cell counts of the raster being drawn.
        scale: Integer upscale factor applied after orientation (pixels per cell).
    """

    point_cloud_range: Tuple[float, ...]
    grid_xy: Tuple[int, int]
    scale: int = 1

    @property
    def size_px(self) -> Tuple[int, int]:
        """``(height, width)`` of the oriented image in pixels."""
        X, Y = self.grid_xy
        return Y * self.scale, X * self.scale

    @property
    def metres_per_px(self) -> Tuple[float, float]:
        x0, y0, _, x1, y1, _ = self.point_cloud_range
        X, Y = self.grid_xy
        return (x1 - x0) / (X * self.scale), (y1 - y0) / (Y * self.scale)

    def to_px(self, xy_m: np.ndarray) -> np.ndarray:
        """``(..., 2)`` metres ``(x, y)`` -> ``(..., 2)`` pixel ``(col, row)``, float."""
        x0, y0, _, x1, y1, _ = self.point_cloud_range
        X, Y = self.grid_xy
        xy = np.asarray(xy_m, dtype=np.float64)
        col = (xy[..., 0] - x0) / (x1 - x0) * X * self.scale
        row = (y1 - xy[..., 1]) / (y1 - y0) * Y * self.scale
        return np.stack([col, row], axis=-1)

    def crop_box(self, half_extent_m: float) -> Tuple[int, int, int, int]:
        """Pixel box ``(left, top, right, bottom)`` of a square centred on the ego car."""
        (c0, r0), (c1, r1) = self.to_px(np.array([[-half_extent_m, half_extent_m],
                                                  [half_extent_m, -half_extent_m]]))
        h, w = self.size_px
        return (max(0, int(round(c0))), max(0, int(round(r0))),
                min(w, int(round(c1))), min(h, int(round(r1))))


def orient(arr: np.ndarray) -> np.ndarray:
    """``(X, Y, ...)`` grid -> ``(Y, X, ...)`` image rows/cols, forward up, right right."""
    if arr.ndim < 2:
        raise ValueError(f"orient expects at least 2 dims, got {arr.shape}")
    axes = (1, 0) + tuple(range(2, arr.ndim))
    return np.ascontiguousarray(np.flip(np.transpose(arr, axes), axis=0))


def upscale(img: np.ndarray, factor: int) -> np.ndarray:
    """Nearest-neighbour integer upscale, so cell edges stay sharp in print."""
    if factor <= 1:
        return img
    return np.repeat(np.repeat(img, factor, axis=0), factor, axis=1)


def class_bev(occ: np.ndarray) -> np.ndarray:
    """``(X, Y, Z)`` class grid -> ``(X, Y)`` by the highest class index in each column.

    Under the GMO class order (0 free, 1 static, 2 movable) a movable object is never hidden
    under the static structure it stands beside.
    """
    if occ.ndim != 3:
        raise ValueError(f"class_bev expects (X, Y, Z), got {occ.shape}")
    return occ.max(axis=2)


def error_bev(gt_bev: np.ndarray, pred_bev: np.ndarray) -> np.ndarray:
    """0 correct, 1 missed, 2 spurious, 3 wrong class -- per BEV cell."""
    if gt_bev.shape != pred_bev.shape:
        raise ValueError(f"shape mismatch: gt {gt_bev.shape} vs pred {pred_bev.shape}")
    g, p = gt_bev > 0, pred_bev > 0
    out = np.zeros(gt_bev.shape, dtype=np.uint8)
    out[g & ~p] = 1
    out[~g & p] = 2
    out[g & p & (gt_bev != pred_bev)] = 3
    return out


def _lut(colours: Sequence[Tuple[int, int, int]]) -> np.ndarray:
    return np.asarray(colours, dtype=np.uint8)


def colorize_classes(bev: np.ndarray, num_classes: int = 3, scale: int = 1) -> np.ndarray:
    """``(X, Y)`` class map -> oriented ``(H, W, 3)`` uint8 image."""
    lut = _lut(class_colours(max(num_classes, int(bev.max()) + 1, 3)))
    return upscale(lut[orient(bev.astype(np.intp))], scale)


def colorize_errors(err: np.ndarray, scale: int = 1) -> np.ndarray:
    """``(X, Y)`` output of :func:`error_bev` -> oriented ``(H, W, 3)`` uint8 image."""
    return upscale(_lut(ERROR_RGB)[orient(err.astype(np.intp))], scale)


def colorize_scalar(
    values: np.ndarray,
    vmin: float,
    vmax: float,
    cmap: str = "magma_r",
    mask: Optional[np.ndarray] = None,
    scale: int = 1,
) -> np.ndarray:
    """``(X, Y)`` scalar map -> oriented uint8 image on a FIXED range.

    The range is fixed by the caller, never fitted to the data: two models' uncertainty maps
    are only comparable if the same colour means the same value in both. Values outside the
    range are clipped (the colour bar written beside the panels says so).

    Args:
        values: ``(X, Y)`` floats.
        vmin, vmax: The colour range.
        cmap: Matplotlib colormap name.
        mask: Optional ``(X, Y)`` bool; ``False`` cells are drawn as the page colour.
        scale: Integer upscale factor.
    """
    from drift.vis.palette import get_cmap

    lut = (get_cmap(cmap)(np.linspace(0, 1, 256))[:, :3] * 255).round().astype(np.uint8)
    v = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=vmin)
    idx = np.clip((v - vmin) / max(vmax - vmin, 1e-12) * 255.0, 0, 255).astype(np.uint8)
    img = lut[idx]
    if mask is not None:
        img[~mask.astype(bool)] = FREE_RGB
    return upscale(orient(img), scale)


def lidar_density(
    points: np.ndarray,
    point_cloud_range: Sequence[float],
    grid_xy: Tuple[int, int],
    scale: int = 1,
    saturate_at: float = 16.0,
) -> np.ndarray:
    """LiDAR returns per BEV cell, log-scaled on a fixed range, as an oriented image.

    Points outside the range are dropped, not clamped (clamping draws a bright border that no
    sensor measured). The range saturates at ``saturate_at`` points per cell for every scene,
    so two scenes' densities can be compared by eye.
    """
    x0, y0, _, x1, y1, _ = point_cloud_range
    nx, ny = grid_xy
    counts = np.zeros((nx, ny), dtype=np.float32)
    if points is not None and len(points):
        xs, ys = points[:, 0], points[:, 1]
        ok = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
        ix = ((xs[ok] - x0) / (x1 - x0) * nx).astype(np.int64).clip(0, nx - 1)
        iy = ((ys[ok] - y0) / (y1 - y0) * ny).astype(np.int64).clip(0, ny - 1)
        np.add.at(counts, (ix, iy), 1.0)
    v = np.log1p(counts) / np.log1p(saturate_at)
    return colorize_scalar(v, 0.0, 1.0, cmap="Greys", mask=counts > 0, scale=scale)


def draw_ego(img: np.ndarray, geom: BevGeometry) -> np.ndarray:
    """Draw the ego car at the origin, nose up, in place on a copy of ``img``."""
    from PIL import Image, ImageDraw

    out = Image.fromarray(img)
    d = ImageDraw.Draw(out)
    hw, hl = EGO_WIDTH_M / 2, EGO_LENGTH_M / 2
    (c0, r0), (c1, r1) = geom.to_px(np.array([[-hw, hl], [hw, -hl]]))
    d.rectangle([c0, r0, c1, r1], fill=EGO_RGB)
    # A light bar across the front, so the heading is readable even at thumbnail size.
    (_, rf) = geom.to_px(np.array([0.0, hl - 0.25 * EGO_LENGTH_M]))
    d.rectangle([c0 + 1, r0 + 1, c1 - 1, rf], fill=(235, 235, 235))
    return np.asarray(out)
