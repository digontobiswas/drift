#!/usr/bin/env python
"""Every qualitative panel, one image per panel, per model, for the same set of scenes.

``tools/visualize_scenes.py`` draws one finished page per scene for one model. This tool draws
the *parts* instead -- each panel a separate, text-free PNG at a fixed pixel size and a fixed
metres-to-pixel mapping -- for several models over the SAME scenes, so that comparison figures
can be laid out by hand in any editor without rescaling anything.

    python tools/render_panels.py \\
        --configs cam4docc_gmo,no_uncertainty,camera_only,lidar_only \\
        --ann-file $DRIFT_VAL_ANN_FILE --device cuda --out-dir $DRIFT_RESULTS_DIR/panels

Scene selection (written to ``selection.json`` and reused by every later run, so a second
invocation with more models renders exactly the same scenes):

    diverse   evenly spaced over the split (different drives, places, times of day)
    best      highest movable-object IoU of the reference model     } over a pool of every
    median    closest to that model's median                         } ``--pool-stride``-th
    worst     lowest                                                 } val sample

Only samples with a reasonable amount of movable-object ground truth are eligible, so no scene
is an empty road. "best" and "worst" are reported as such: a gallery of only the best scenes
would misrepresent the model, and the worst ones are where a reviewer will look first.

Output layout (``--out-dir``)::

    selection.json, selection_pool.csv     which scenes, why, and the pool scores
    legends/                               legends and colour bars (PNG + PDF)
    common/scene_NNNNN/                    model-independent: inputs and ground truth
        cam_<NAME>.png, cameras_surround.png, lidar_bev.png
        gt_bev_t<k>.png, gt_3d_t<k>.png, gt_tracks.png, meta.json
    <config>/scene_NNNNN/                  one folder per model
        pred_bev_t<k>.png, error_bev_t<k>.png, pred_3d_t<k>.png
        entropy_t<k>.png, logvar_t<k>.png (models with an uncertainty head)
        tracks.png, tracks_zoom.png        forecast vs true object trajectories
        pred_bev_strip.png                 all horizons in one row
        rollout.gif, rollout_compare.gif   animation over the horizons
        metrics.json, arrays.npz           this scene's numbers, and the BEV arrays
    README.md, index.csv

``t<k>`` is the output frame: t0 = now (present keyframe), t1 = +0.5 s ... t5 = +2.5 s.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from drift.utils.horizons import frame_label
from drift.vis import palette
from drift.vis.bev import (
    BevGeometry, class_bev, colorize_classes, colorize_errors, colorize_scalar, draw_ego,
    error_bev, lidar_density,
)
from drift.vis.cameras import CAM_NAMES, surround, to_uint8
from drift.vis.forecast import predict, sample_iou
from drift.vis.legends import write_legends
from drift.vis.media import hstack, label_above, save_png, write_gif
from drift.vis.trajectories import object_tracks, overlay_tracks
from drift.vis.voxel3d import CAMERAS, render_voxels

DEFAULT_CONFIGS = ("cam4docc_gmo,no_uncertainty,camera_only,lidar_only,no_cmli,"
                   "no_instance_path,no_cmf,cmf_concat")
GSO, GMO = 1, 2
LIDAR_SATURATE = 16.0


# ----------------------------------------------------------------------------- setup

def _cfg_args(args: argparse.Namespace, config: str) -> SimpleNamespace:
    return SimpleNamespace(config=config, dataset=args.dataset, data_root=args.data_root,
                           ann_file=args.ann_file, batch_size=1, num_workers=0, seed=None,
                           device=args.device)


def load(config: str, args: argparse.Namespace, device: torch.device, need_model: bool = True):
    """(cfg, dataset, model-or-None, checkpoint tag) for one preset."""
    from drift.models.drift import DRIFT
    from tools.eval import build_config, build_val_dataset, load_checkpoint_into

    cfg = build_config(_cfg_args(args, config))
    dataset = build_val_dataset(cfg)
    if not need_model:
        return cfg, dataset, None, ""
    model = DRIFT(cfg.model, cfg.loss).to(device).eval()
    if args.random_init:
        return cfg, dataset, model, "random-init"
    ckpt_path = Path(args.ckpt_dir) / config / "latest.pth"
    if not ckpt_path.exists():
        return cfg, dataset, None, f"missing {ckpt_path}"
    ckpt = load_checkpoint_into(model, str(ckpt_path), device)
    return cfg, dataset, model, f"epoch {ckpt.get('epoch')}, step {ckpt.get('global_step')}"


def get_batch(dataset, idx: int, device: torch.device) -> Tuple[Dict, Dict]:
    """(cpu batch, device batch) for one sample."""
    from drift.data.collate import collate_fn
    from tools.eval import move_batch_to_device

    batch = collate_fn([dataset[idx]])
    return batch, move_batch_to_device(batch, device)


def _present(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return value[-1] if value else None
    return value[-1] if hasattr(value, "shape") and len(value.shape) >= 1 else value


# ----------------------------------------------------------------------------- selection

def select_scenes(args, device, out_dir: Path) -> Dict[str, Any]:
    """Pick the scenes, or reuse ``selection.json`` so every run renders the same ones."""
    sel_path = out_dir / "selection.json"
    if args.indices:
        idx = [int(s) for s in args.indices.split(",") if s.strip()]
        sel = {"reference": None, "scenes": [{"index": i, "why": ["given"]} for i in idx]}
        sel_path.write_text(json.dumps(sel, indent=2))
        return sel
    if sel_path.exists() and not args.reselect:
        print(f"[panels] reusing {sel_path}")
        return json.loads(sel_path.read_text())

    ref = args.reference
    cfg, dataset, model, tag = load(ref, args, device)
    if model is None:
        raise SystemExit(f"[panels] reference model {ref} unavailable: {tag}")
    occ_size = tuple(cfg.model.occ_size)
    n = len(dataset)
    pool = list(range(0, n, max(1, args.pool_stride)))
    print(f"[panels] scoring {len(pool)} of {n} val samples with {ref} ({tag})")
    rows = []
    t0 = time.time()
    for k, i in enumerate(pool):
        batch, moved = get_batch(dataset, i, device)
        fc = predict(model, moved, occ_size)
        gt = batch["gt_occ"][0].numpy()
        gmo = sample_iou(gt, fc.classes, GMO)
        gso = sample_iou(gt, fc.classes, GSO)
        rows.append({
            "index": i,
            "gmo_iou": float(np.nanmean(gmo)) if np.isfinite(gmo).any() else float("nan"),
            "gso_iou": float(np.nanmean(gso)) if np.isfinite(gso).any() else float("nan"),
            "gt_gmo_voxels_t0": int(np.count_nonzero(gt[0] == GMO)),
        })
        if (k + 1) % 50 == 0:
            print(f"[panels]   {k + 1}/{len(pool)}  ({time.time() - t0:.0f}s)")
    del model
    _free()

    with open(out_dir / "selection_pool.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    eligible = [r for r in rows if r["gt_gmo_voxels_t0"] >= args.min_gmo_voxels
                and np.isfinite(r["gmo_iou"])]
    if not eligible:
        print("[panels] no sample passes --min-gmo-voxels; using the whole pool", file=sys.stderr)
        eligible = [r for r in rows if np.isfinite(r["gmo_iou"])] or rows
    by_score = sorted(eligible, key=lambda r: r["gmo_iou"])
    why: Dict[int, List[str]] = {}

    def add(r, reason):
        why.setdefault(r["index"], []).append(reason)

    for j in range(min(args.num_diverse, len(eligible))):
        add(eligible[int(j * len(eligible) / max(args.num_diverse, 1))], "diverse")
    k = args.num_ranked
    for r in by_score[::-1][:k]:
        add(r, "best")
    mid = len(by_score) // 2
    for r in by_score[max(0, mid - k // 2): max(0, mid - k // 2) + k]:
        add(r, "median")
    for r in by_score[:k]:
        add(r, "worst")

    score = {r["index"]: r for r in rows}
    sel = {
        "reference": ref, "reference_checkpoint": tag, "pool_stride": args.pool_stride,
        "pool_size": len(rows), "eligible": len(eligible),
        "min_gmo_voxels": args.min_gmo_voxels,
        "median_gmo_iou": by_score[mid]["gmo_iou"] if by_score else None,
        "scenes": [{"index": i, "why": why[i], **{k2: score[i][k2] for k2 in
                    ("gmo_iou", "gso_iou", "gt_gmo_voxels_t0")}} for i in sorted(why)],
    }
    sel_path.write_text(json.dumps(sel, indent=2))
    print(f"[panels] selected {len(sel['scenes'])} scenes -> {sel_path}")
    return sel


# ----------------------------------------------------------------------------- drawing

class Painter:
    """Shared geometry and options for every panel of one run."""

    def __init__(self, cfg, args):
        self.pcr = tuple(float(v) for v in cfg.model.point_cloud_range)
        self.occ = tuple(cfg.model.occ_size)
        self.lat = tuple(cfg.model.latent_size)
        self.nc = int(cfg.model.num_classes)
        s = args.bev_scale
        self.geom = BevGeometry(self.pcr, self.occ[:2], s)
        # Latent rasters are drawn on the same pixels as full-resolution ones.
        self.geom_lat = BevGeometry(self.pcr, self.lat[:2], s * self.occ[0] // self.lat[0])
        self.zoom_m = args.zoom_m
        self.zoom_scale = args.zoom_scale
        self.render_3d = args.render_3d
        self.cam3d = CAMERAS[args.view_3d]
        self.ds3d = args.downsample_3d
        self.frames_3d = args.frames_3d
        self.entropy_max = float(np.log(self.nc))
        self.logvar_range = tuple(args.logvar_range)

    def classes(self, bev: np.ndarray) -> np.ndarray:
        return draw_ego(colorize_classes(bev, self.nc, self.geom.scale), self.geom)

    def errors(self, gt_bev: np.ndarray, pred_bev: np.ndarray) -> np.ndarray:
        return draw_ego(colorize_errors(error_bev(gt_bev, pred_bev), self.geom.scale), self.geom)

    def scalar(self, vol: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
        img = colorize_scalar(vol.max(axis=-1), vmin, vmax, "magma_r", scale=self.geom_lat.scale)
        return draw_ego(img, self.geom_lat)

    def voxels(self, occ: np.ndarray) -> np.ndarray:
        return render_voxels(occ, self.pcr, self.nc, self.ds3d, self.cam3d)

    def zoom_geometry(self) -> Tuple[BevGeometry, slice, slice]:
        """Geometry and cell slices of a square of ``zoom_m`` half-extent around the ego."""
        x0, y0, z0, x1, y1, z1 = self.pcr
        X, Y = self.occ[:2]
        cx = int(round(self.zoom_m / ((x1 - x0) / X)))
        cy = int(round(self.zoom_m / ((y1 - y0) / Y)))
        sx = slice(X // 2 - cx, X // 2 + cx)
        sy = slice(Y // 2 - cy, Y // 2 + cy)
        vx, vy = (x1 - x0) / X, (y1 - y0) / Y
        pcr = (x0 + sx.start * vx, y0 + sy.start * vy, z0, x0 + sx.stop * vx, y0 + sy.stop * vy, z1)
        return BevGeometry(pcr, (sx.stop - sx.start, sy.stop - sy.start), self.zoom_scale), sx, sy

    def tracks(self, base_bev: np.ndarray, tracks, zoom: bool) -> np.ndarray:
        if zoom:
            g, sx, sy = self.zoom_geometry()
            base = colorize_classes(base_bev[sx, sy], self.nc, g.scale)
        else:
            g = self.geom
            base = colorize_classes(base_bev, self.nc, g.scale)
        # The occupancy is context here; fade it so the tracks carry the figure.
        base = (base.astype(np.float32) * 0.45 + 255 * 0.55).astype(np.uint8)
        base = draw_ego(base, g)
        return overlay_tracks(base, g, tracks, line_scale=2.0 if zoom else 1.4)


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _label(t: int) -> str:
    return frame_label(t, 0.5)


def render_common(p: Painter, dataset, idx: int, device, out: Path, why: Sequence[str]) -> Dict:
    """Inputs and ground truth for one scene; identical for every model."""
    batch, _ = get_batch(dataset, idx, torch.device("cpu"))
    out.mkdir(parents=True, exist_ok=True)
    imgs = _present(batch["imgs"][0])
    views = [to_uint8(v) for v in imgs.numpy()] if torch.is_tensor(imgs) else []
    for k, v in enumerate(views):
        name = CAM_NAMES[k] if len(views) == len(CAM_NAMES) else f"cam{k}"
        save_png(v, out / f"cam_{name}.png")
    if views:
        save_png(surround(views), out / "cameras_surround.png")
    pts = _present(batch["points"][0])
    pts = pts.numpy() if torch.is_tensor(pts) else np.zeros((0, 3), np.float32)
    save_png(draw_ego(lidar_density(pts, p.pcr, p.occ[:2], p.geom.scale, LIDAR_SATURATE), p.geom),
             out / "lidar_bev.png")

    gt = batch["gt_occ"][0].numpy()
    T = gt.shape[0]
    gt_bev = np.stack([class_bev(gt[t]) for t in range(T)])
    for t in range(T):
        save_png(p.classes(gt_bev[t]), out / f"gt_bev_t{t}.png")
        if p.render_3d and t in p.frames_3d:
            save_png(p.voxels(gt[t]), out / f"gt_3d_t{t}.png")
    gt_tracks = object_tracks(batch["gt_flow"][0], batch["gt_flow"][0], batch["gt_instance"][0],
                              p.pcr, batch.get("gt_boxes", [None])[0])
    save_png(p.tracks(gt_bev[0], [_gt_only(tr) for tr in gt_tracks], zoom=False),
             out / "gt_tracks.png")
    save_png(p.tracks(gt_bev[0], [_gt_only(tr) for tr in gt_tracks], zoom=True),
             out / "gt_tracks_zoom.png")
    meta = {
        "index": idx, "why": list(why), "frames": [_label(t) for t in range(T)],
        "lidar_path": (dataset._index[idx].get("points_paths") or [None])[-1]
        if hasattr(dataset, "_index") else None,
        "gt_voxels": {"static": int((gt == GSO).sum()), "movable": int((gt == GMO).sum())},
        "moving_tracks": sum(1 for tr in gt_tracks if tr.moving),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return {"gt": gt, "gt_bev": gt_bev, "batch": batch}


def _gt_only(tr):
    """A track whose forecast equals the truth: draws as the ground-truth track alone."""
    from dataclasses import replace

    return replace(tr, pred_xy=tr.true_xy.copy())


def render_model(p: Painter, config: str, tag: str, fc, scene: Dict, out: Path) -> Dict:
    """Every per-model panel of one scene."""
    out.mkdir(parents=True, exist_ok=True)
    gt, gt_bev, batch = scene["gt"], scene["gt_bev"], scene["batch"]
    T = gt.shape[0]
    pred_bev = np.stack([class_bev(fc.classes[t]) for t in range(T)])
    roll, roll_cmp, strip = [], [], []
    for t in range(T):
        pb = p.classes(pred_bev[t])
        eb = p.errors(gt_bev[t], pred_bev[t])
        save_png(pb, out / f"pred_bev_t{t}.png")
        save_png(eb, out / f"error_bev_t{t}.png")
        save_png(p.scalar(fc.entropy[t], 0.0, p.entropy_max), out / f"entropy_t{t}.png")
        if fc.log_var is not None:
            save_png(p.scalar(fc.log_var[t], *p.logvar_range), out / f"logvar_t{t}.png")
        if p.render_3d and t in p.frames_3d:
            save_png(p.voxels(fc.classes[t]), out / f"pred_3d_t{t}.png")
        strip.append(pb)
        roll.append(label_above(pb, f"{config}   {_label(t)}"))
        gb = p.classes(gt_bev[t])
        roll_cmp.append(label_above(hstack([gb, pb, eb], gap=12),
                                    f"ground truth  |  {config}  |  disagreement      {_label(t)}"))
    save_png(hstack(strip, gap=12), out / "pred_bev_strip.png")
    write_gif(roll, out / "rollout.gif", fps=1.5, max_width=640)
    write_gif(roll_cmp, out / "rollout_compare.gif", fps=1.5, max_width=1400)

    tracks = object_tracks(fc.flow, batch["gt_flow"][0], batch["gt_instance"][0], p.pcr,
                           batch.get("gt_boxes", [None])[0])
    save_png(p.tracks(gt_bev[0], tracks, zoom=False), out / "tracks.png")
    save_png(p.tracks(gt_bev[0], tracks, zoom=True), out / "tracks_zoom.png")

    moving = [tr for tr in tracks if tr.moving]
    metrics = {
        "config": config, "checkpoint": tag, "frames": [_label(t) for t in range(T)],
        "iou_movable": _nan_list(sample_iou(gt, fc.classes, GMO)),
        "iou_static": _nan_list(sample_iou(gt, fc.classes, GSO)),
        "moving_objects": len(moving),
        "ade_moving_m": float(np.mean([tr.ade for tr in moving])) if moving else None,
        "fde_moving_m": float(np.mean([tr.fde for tr in moving])) if moving else None,
        "entropy_max_over_scene": float(fc.entropy.max()),
        "logvar_range_over_scene": None if fc.log_var is None
        else [float(fc.log_var.min()), float(fc.log_var.max())],
        "note": "IoU here is one sample's; the paper's IoU pools all val samples.",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez_compressed(
        out / "arrays.npz", pred_bev=pred_bev.astype(np.uint8), gt_bev=gt_bev.astype(np.uint8),
        entropy_bev=fc.entropy.max(axis=-1).astype(np.float16),
        **({} if fc.log_var is None else {"logvar_bev": fc.log_var.max(axis=-1).astype(np.float16)}),
    )
    return metrics


def _nan_list(a: np.ndarray) -> List[Optional[float]]:
    return [None if not np.isfinite(v) else round(float(v), 4) for v in a]


# ----------------------------------------------------------------------------- main

README = """# DRIFT qualitative panels

Every image here is a separate panel with no text, at a fixed size, so panels from different
models can be tiled or stacked in an editor without rescaling. Panels of the same kind share
exact pixel geometry: the ego car (dark box, light bar at the nose) is at the same pixel in
every BEV panel, forward is up, right is right; BEV panels cover the full {extent} m square.

- `selection.json` -- which scenes and why (diverse / best / median / worst by the reference
  model's movable-object IoU over the scored pool, `selection_pool.csv`).
- `legends/` -- legends and colour bars (PNG + PDF). Colour ranges are FIXED across models:
  entropy 0..ln(C) nats, uncertainty-head log-variance {lv0}..{lv1} (clipped outside).
- `common/scene_N/` -- inputs and ground truth (same for every model).
- `<config>/scene_N/` -- that model's forecast.

Frames: t0 = now (present keyframe), t1 = +0.5 s, ..., t5 = +2.5 s.

Panels: `*_bev_t*` top-down occupancy (highest class in each column wins, so a movable object is
never hidden by static structure); `error_bev_t*` missed / spurious / wrong class;
`*_3d_t*` perspective voxel renders ({ds3d}x max-pooled, {vox} m cubes); `entropy_t*` softmax
entropy and `logvar_t*` the uncertainty head, both max over height on the latent grid;
`tracks*` per-object trajectories chained from the flow head exactly as in the ADE/FDE metric
(object masks from ground truth, so they show motion quality, not detection) -- only objects
moving faster than 0.5 m/s are drawn; `*_zoom` is +/-{zoom} m around the ego car.
`metrics.json` gives this one scene's IoU and ADE/FDE for captions.
"""


def main(argv: Optional[List[str]] = None) -> int:
    from configs import list_configs

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default=DEFAULT_CONFIGS,
                    help="Comma-separated presets; each needs <ckpt-dir>/<config>/latest.pth.")
    ap.add_argument("--reference", default="cam4docc_gmo", help="Model that ranks the scenes.")
    ap.add_argument("--ckpt-dir", default=None, help="Default: $DRIFT_CKPT_DIR.")
    ap.add_argument("--random-init", action="store_true", help="Layout check without weights.")
    ap.add_argument("--dataset", default=None, choices=["synthetic", "cam4docc"])
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--ann-file", default=None)
    ap.add_argument("--device", default=None, choices=["cpu", "cuda"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--indices", default=None, help="Explicit sample indices (skips selection).")
    ap.add_argument("--reselect", action="store_true", help="Ignore an existing selection.json.")
    ap.add_argument("--pool-stride", type=int, default=10)
    ap.add_argument("--num-diverse", type=int, default=6)
    ap.add_argument("--num-ranked", type=int, default=2, help="Scenes each for best/median/worst.")
    ap.add_argument("--min-gmo-voxels", type=int, default=3000,
                    help="Movable-object GT voxels at t0 for a scene to be eligible.")
    ap.add_argument("--bev-scale", type=int, default=2, help="Pixels per 0.2 m cell.")
    ap.add_argument("--zoom-m", type=float, default=25.6)
    ap.add_argument("--zoom-scale", type=int, default=4)
    ap.add_argument("--no-3d", dest="render_3d", action="store_false")
    ap.add_argument("--view-3d", default="chase", choices=sorted(CAMERAS))
    ap.add_argument("--downsample-3d", type=int, default=2)
    ap.add_argument("--frames-3d", default="all", help="'all' or comma list, e.g. 0,2,5.")
    ap.add_argument("--logvar-range", type=float, nargs=2, default=(-2.0, 3.0))
    args = ap.parse_args(argv)

    import os

    args.ckpt_dir = args.ckpt_dir or os.environ.get("DRIFT_CKPT_DIR", "")
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [c for c in configs + [args.reference] if c not in list_configs()]
    if unknown:
        print(f"[panels] unknown presets: {unknown}", file=sys.stderr)
        return 1
    want = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(want if want != "cuda" or torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sel = select_scenes(args, device, out_dir)
    scenes = sel["scenes"]

    cfg0, dataset0, _, _ = load(args.reference, args, device, need_model=False)
    T = int(cfg0.model.T_o)
    args.frames_3d = (list(range(T)) if args.frames_3d == "all"
                      else [int(s) for s in args.frames_3d.split(",") if s.strip()])
    p = Painter(cfg0, args)
    write_legends(out_dir / "legends", p.nc, p.entropy_max, p.logvar_range, LIDAR_SATURATE)
    vox = (p.pcr[3] - p.pcr[0]) / p.occ[0] * p.ds3d
    (out_dir / "README.md").write_text(README.format(
        extent=f"{p.pcr[3] - p.pcr[0]:g}", lv0=p.logvar_range[0], lv1=p.logvar_range[1],
        ds3d=p.ds3d, vox=f"{vox:g}", zoom=f"{args.zoom_m:g}"))
    (out_dir / "palette.json").write_text(json.dumps(palette.as_dict(), indent=2))

    print(f"[panels] rendering ground truth and inputs for {len(scenes)} scenes")
    cache: Dict[int, Dict] = {}
    for s in scenes:
        i = s["index"]
        cache[i] = render_common(p, dataset0, i, device, out_dir / "common" / f"scene_{i:05d}",
                                 s.get("why", []))
    del dataset0
    _free()

    index_rows = []
    for config in configs:
        cfg, dataset, model, tag = load(config, args, device)
        if model is None:
            print(f"[panels] skip {config}: {tag}", file=sys.stderr)
            continue
        print(f"[panels] {config} ({tag})")
        for s in scenes:
            i = s["index"]
            t0 = time.time()
            _, moved = get_batch(dataset, i, device)
            fc = predict(model, moved, cfg.model.occ_size)
            m = render_model(p, config, tag, fc, cache[i], out_dir / config / f"scene_{i:05d}")
            index_rows.append({"config": config, "scene": i, "why": "+".join(s.get("why", [])),
                               "iou_movable_now": m["iou_movable"][0],
                               "iou_movable_last": m["iou_movable"][-1],
                               "ade_moving_m": m["ade_moving_m"], "fde_moving_m": m["fde_moving_m"]})
            print(f"[panels]   scene {i}: {time.time() - t0:.1f}s")
        del model, dataset
        _free()

    if index_rows:
        with open(out_dir / "index.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(index_rows[0]))
            w.writeheader()
            w.writerows(index_rows)
    print(f"[panels] done -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
