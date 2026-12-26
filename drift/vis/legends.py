"""Stand-alone legend and colour-bar images, written once beside the panels.

The panels themselves carry no text, so they can be cropped, tiled and stacked freely in an
editor. Everything needed to read them lives in these separate images, at 300 dpi.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

from drift.vis.palette import (
    CLASS_RGB, EGO_RGB, ERROR_NAMES, ERROR_RGB, GMO_CLASS_NAMES, TRAJ_GT_RGB, TRAJ_PRED_RGB,
)

__all__ = ["write_legends"]


def _fig(w: float, h: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(w, h))
    return fig, plt


def _c(rgb) -> Tuple[float, float, float]:
    return tuple(np.asarray(rgb) / 255.0)  # type: ignore[return-value]


def _swatches(path: Path, items: Sequence[Tuple[str, object]], ncol: int) -> Path:
    fig, plt = _fig(1.9 * ncol, 0.42 * ((len(items) + ncol - 1) // ncol) + 0.1)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="#9a9a9a", lw=0.4)
               for _, c in items]
    fig.legend(handles, [n for n, _ in items], loc="center", ncol=ncol, frameon=False, fontsize=9)
    fig.savefig(path, dpi=300, bbox_inches="tight", transparent=False)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return path


def _colourbar(path: Path, cmap: str, vmin: float, vmax: float, label: str) -> Path:
    import matplotlib as mpl

    fig, plt = _fig(3.6, 0.75)
    ax = fig.add_axes([0.05, 0.55, 0.9, 0.22])
    from drift.vis.palette import get_cmap

    mpl.colorbar.ColorbarBase(ax, cmap=get_cmap(cmap), orientation="horizontal",
                              norm=mpl.colors.Normalize(vmin, vmax), extend="both")
    ax.set_xlabel(label, fontsize=8)
    ax.tick_params(labelsize=7)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return path


def _trajectory_legend(path: Path) -> Path:
    fig, plt = _fig(4.6, 0.45)
    from matplotlib.lines import Line2D

    gt, pr = _c(TRAJ_GT_RGB), _c(TRAJ_PRED_RGB)
    handles = [
        Line2D([], [], color=gt, lw=1.6, marker="o", ms=3.2),
        Line2D([], [], color=pr, lw=1.6, ls="--", marker="^", ms=6),
        Line2D([], [], color=gt, lw=0, marker="o", mfc="white", mec=gt, ms=5.5),
    ]
    fig.legend(handles, ["ground-truth track", "forecast track", "present position"],
               loc="center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return path


def write_legends(out_dir: Path, num_classes: int, entropy_max: float,
                  logvar_range: Tuple[float, float], lidar_saturate: float) -> List[Path]:
    """Write every legend and colour bar the panels need; returns the paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = [(n, _c(c)) for n, c in zip(GMO_CLASS_NAMES[1:], CLASS_RGB[1:])]
    classes.append(("ego car", _c(EGO_RGB)))
    errors = [(n, _c(c)) for n, c in zip(ERROR_NAMES[1:], ERROR_RGB[1:])]
    return [
        _swatches(out_dir / "legend_occupancy.png", classes, ncol=3),
        _swatches(out_dir / "legend_error.png", errors, ncol=3),
        _swatches(out_dir / "legend_occupancy_and_error.png", classes + errors, ncol=3),
        _trajectory_legend(out_dir / "legend_trajectories.png"),
        _colourbar(out_dir / "colorbar_entropy.png", "magma_r", 0.0, entropy_max,
                   "predictive entropy (nats), max over height"),
        _colourbar(out_dir / "colorbar_logvar.png", "magma_r", *logvar_range,
                   "uncertainty head log-variance, max over height"),
        _colourbar(out_dir / "colorbar_lidar.png", "Greys", 0.0, 1.0,
                   f"LiDAR returns per cell, log scale (saturates at {lidar_saturate:g})"),
    ]
