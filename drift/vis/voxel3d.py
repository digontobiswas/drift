"""Perspective 3D renders of a semantic occupancy grid, with no 3D library.

Occupancy papers (Cam4DOcc, OccProphet) show forecasts as shaded voxel cubes seen from above
and behind the car. Mayavi / Open3D / PyVista would do that, but each needs an OpenGL context
that a headless compute node usually does not have. This draws the same picture with numpy
and matplotlib's Agg rasteriser alone:

1. optionally max-pool the grid (``downsample``; higher class wins, as in the BEV), which cuts
   the face count about ``downsample**2`` times and still reads as cubes at figure size;
2. keep only *exposed* faces -- a face whose neighbour is occupied can never be seen;
3. keep only faces turned towards the camera;
4. project the four corners of each face with a pinhole camera and paint the faces far to
   near (painter's algorithm, exact for an axis-aligned grid of equal cubes at these angles).

The framing is computed from the *grid's* bounding box, never from the occupied voxels, so the
ground truth and every model's forecast of a scene land on exactly the same pixels and can be
compared or overlaid directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

from drift.vis.bev import EGO_LENGTH_M, EGO_WIDTH_M
from drift.vis.palette import EGO_RGB, class_colours

__all__ = ["Camera3D", "CAMERAS", "downsample_classes", "render_voxels"]

# nuScenes LIDAR_TOP sits about 1.84 m above the road; the road plane is drawn there.
GROUND_Z_M = -1.84
_EGO_CLASS = 255

# Face directions: (axis, sign). Corner offsets are in voxel units around the voxel's min corner.
_DIRS = [(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)]
_SHADE = {0: 0.70, 1: 0.84, 2: 0.52}  # x-facing, y-facing sides; bottom (2,-1) uses 0.52
_TOP_SHADE = 1.0


def _face_corners(axis: int, sign: int) -> np.ndarray:
    """``(4, 3)`` unit-cube corners of one face, in drawing order."""
    a, b = [k for k in range(3) if k != axis]
    c = np.zeros((4, 3))
    c[:, axis] = 1.0 if sign > 0 else 0.0
    c[:, a] = [0, 1, 1, 0]
    c[:, b] = [0, 0, 1, 1]
    return c


_CORNERS = [_face_corners(a, s) for a, s in _DIRS]


@dataclass(frozen=True)
class Camera3D:
    """A pinhole camera in the LiDAR frame (metres): x right, y forward, z up."""

    eye: Tuple[float, float, float] = (0.0, -78.0, 52.0)
    target: Tuple[float, float, float] = (0.0, 10.0, -6.0)
    size_px: Tuple[int, int] = (1000, 1600)  # (height, width)
    margin: float = 0.03

    def basis(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        e, t = np.asarray(self.eye, float), np.asarray(self.target, float)
        f = (t - e) / np.linalg.norm(t - e)
        r = np.cross(f, [0.0, 0.0, 1.0])
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        return f, r, u

    def project(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``(..., 3)`` metres -> ``(..., 2)`` normalized screen coords and ``(...)`` depth."""
        f, r, u = self.basis()
        v = np.asarray(pts, float) - np.asarray(self.eye, float)
        z = v @ f
        zs = np.maximum(z, 1e-6)
        return np.stack([(v @ r) / zs, (v @ u) / zs], axis=-1), z


# Named viewpoints. "chase": high behind the car, the usual occupancy-paper view. "bird": a
# steep oblique that keeps the whole 102 m square readable.
CAMERAS = {
    "chase": Camera3D(),
    "bird": Camera3D(eye=(0.0, -42.0, 110.0), target=(0.0, 4.0, -4.0)),
}


def downsample_classes(occ: np.ndarray, factor: int) -> np.ndarray:
    """Max-pool a class grid by an integer factor (higher class index wins)."""
    if factor <= 1:
        return occ
    X, Y, Z = occ.shape
    if X % factor or Y % factor or Z % factor:
        raise ValueError(f"grid {occ.shape} not divisible by {factor}")
    return occ.reshape(X // factor, factor, Y // factor, factor, Z // factor, factor).max(axis=(1, 3, 5))


def _with_ego(grid: np.ndarray, pcr: Sequence[float], vs: np.ndarray) -> np.ndarray:
    """Copy of ``grid`` with the ego car's box written into free cells as ``_EGO_CLASS``."""
    g = grid.astype(np.uint8, copy=True)
    lo = np.array([-EGO_WIDTH_M / 2, -EGO_LENGTH_M / 2, GROUND_Z_M])
    hi = np.array([EGO_WIDTH_M / 2, EGO_LENGTH_M / 2, GROUND_Z_M + 1.55])
    i0 = np.floor((lo - np.asarray(pcr[:3])) / vs).astype(int)
    i1 = np.ceil((hi - np.asarray(pcr[:3])) / vs).astype(int)
    i0 = np.clip(i0, 0, np.array(g.shape) - 1)
    i1 = np.clip(i1, i0 + 1, np.array(g.shape))
    box = g[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]]
    box[box == 0] = _EGO_CLASS
    return g


def _screen_transform(cam: Camera3D, pcr: Sequence[float]) -> Tuple[float, float, float]:
    """Scale and offsets mapping normalized screen coords to pixels, fitted to the grid box."""
    x0, y0, _, x1, y1, _ = pcr
    corners = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1)
                        for z in (GROUND_Z_M, GROUND_Z_M + 3.0)])
    s, _ = cam.project(corners)
    h, w = cam.size_px
    (sx0, sy0), (sx1, sy1) = s.min(0), s.max(0)
    usable = 1.0 - 2 * cam.margin
    k = min(w * usable / (sx1 - sx0), h * usable / (sy1 - sy0))
    ox = w / 2 - k * (sx0 + sx1) / 2
    oy = h / 2 + k * (sy0 + sy1) / 2
    return k, ox, oy


def render_voxels(
    occ: np.ndarray,
    point_cloud_range: Sequence[float],
    num_classes: int = 3,
    downsample: int = 2,
    camera: Camera3D = CAMERAS["chase"],
    draw_ego: bool = True,
    draw_ground: bool = True,
    edge_lw: float = 0.25,
) -> np.ndarray:
    """Render a ``(X, Y, Z)`` class grid to an ``(H, W, 3)`` uint8 image.

    Args:
        occ: Integer class indices, 0 = free.
        point_cloud_range: ``[x_min, y_min, z_min, x_max, y_max, z_max]`` metres.
        num_classes: Class count, for colours.
        downsample: Max-pool factor before drawing (2 -> 0.4 m cubes on the 0.2 m grid).
        camera: Viewpoint; framing depends only on it and the grid extent.
        draw_ego: Draw the ego car as a dark box at the origin.
        draw_ground: Draw the road plane with a 10 m grid for depth cues.
        edge_lw: Cube edge line width in points (0 disables edges).
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure

    pcr = np.asarray(point_cloud_range, float)
    grid = downsample_classes(np.asarray(occ), downsample)
    vs = (pcr[3:] - pcr[:3]) / np.array(grid.shape)
    if draw_ego:
        grid = _with_ego(grid, pcr, vs)

    h, w = camera.size_px
    k, ox, oy = _screen_transform(camera, pcr)

    def to_px(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        s, depth = camera.project(pts)
        return np.stack([ox + k * s[..., 0], oy - k * s[..., 1]], axis=-1), depth

    fig = Figure(figsize=(w / 100, h / 100), dpi=100)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")

    if draw_ground:
        gz = GROUND_Z_M
        quad = np.array([[pcr[0], pcr[1], gz], [pcr[3], pcr[1], gz],
                         [pcr[3], pcr[4], gz], [pcr[0], pcr[4], gz]])
        q, _ = to_px(quad)
        ax.add_collection(PolyCollection([q], facecolors=[(0.95, 0.95, 0.94)],
                                         edgecolors=[(0.80, 0.80, 0.80)], linewidths=0.8, zorder=0))
        lines = []
        for v in np.arange(np.ceil(pcr[0] / 10) * 10, pcr[3] + 1e-6, 10.0):
            lines.append(np.array([[v, pcr[1], gz], [v, pcr[4], gz]]))
        for v in np.arange(np.ceil(pcr[1] / 10) * 10, pcr[4] + 1e-6, 10.0):
            lines.append(np.array([[pcr[0], v, gz], [pcr[3], v, gz]]))
        from matplotlib.collections import LineCollection

        ax.add_collection(LineCollection([to_px(l)[0] for l in lines],
                                         colors=[(0.87, 0.87, 0.86)], linewidths=0.6, zorder=1))

    occupied = grid > 0
    idx = np.argwhere(occupied)
    if len(idx):
        cls = grid[occupied]
        padded = np.pad(occupied, 1)
        eye = np.asarray(camera.eye, float)
        base = np.asarray(class_colours(max(num_classes, 3)), float) / 255.0
        zmin, zmax = pcr[2], pcr[5]

        polys, cols, depths = [], [], []
        for (axis, sign), corners in zip(_DIRS, _CORNERS):
            shift = [1, 1, 1]
            shift[axis] += sign
            nb = padded[shift[0]:shift[0] + grid.shape[0],
                        shift[1]:shift[1] + grid.shape[1],
                        shift[2]:shift[2] + grid.shape[2]]
            exposed = ~nb[occupied]
            centre = (idx + 0.5) * vs + pcr[:3]
            normal = np.zeros(3)
            normal[axis] = sign
            face_c = centre + normal * vs / 2
            facing = (eye - face_c) @ normal > 0
            keep = exposed & facing
            if not keep.any():
                continue
            mins = idx[keep] * vs + pcr[:3]
            quads3 = mins[:, None, :] + corners[None, :, :] * vs
            q, _ = to_px(quads3)
            c = cls[keep]
            rgb = np.where((c == _EGO_CLASS)[:, None], np.asarray(EGO_RGB) / 255.0,
                           base[np.minimum(c, len(base) - 1)])
            # Static structure is tinted by height (darker low, lighter high) -- the one depth
            # cue a flat-coloured cube render otherwise lacks.
            zc = face_c[keep, 2]
            tint = 0.86 + 0.24 * np.clip((zc - zmin) / (zmax - zmin), 0, 1)
            rgb = np.where((c == 1)[:, None], np.clip(rgb * tint[:, None], 0, 1), rgb)
            shade = _TOP_SHADE if (axis == 2 and sign > 0) else (0.52 if axis == 2 else _SHADE[axis])
            polys.append(q)
            cols.append(rgb * shade)
            depths.append(np.linalg.norm(face_c[keep] - eye, axis=1))

        polys_a = np.concatenate(polys)
        cols_a = np.concatenate(cols)
        order = np.argsort(-np.concatenate(depths), kind="stable")
        polys_a, cols_a = polys_a[order], cols_a[order]
        ax.add_collection(PolyCollection(
            polys_a, facecolors=cols_a,
            edgecolors=cols_a * 0.72 if edge_lw > 0 else "none",
            linewidths=edge_lw, antialiased=True, zorder=2,
        ))

    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    return img
