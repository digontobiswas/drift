#!/usr/bin/env python
"""Videos and GIFs of whole drives, one set per model, from the final checkpoints.

Each video follows one nuScenes drive keyframe by keyframe (2 Hz) and shows, at every moment,
what the model forecast for a fixed horizon (``--horizons``; default now, +1.0 s and +2.5 s).
Several drives are chosen so the set spans different logs (cities, times of day); they are
written to ``drives.json`` and reused by every later run, so each model is filmed on exactly
the same frames.

Every panel stream is written as its own video with identical size, frame count and frame
rate, so models can be tiled in any video editor; a labelled composite per model is written
too, for direct viewing.

    python tools/render_drive_videos.py --configs cam4docc_gmo,camera_only,lidar_only \\
        --ann-file $DRIFT_VAL_ANN_FILE --device cuda --out-dir $DRIFT_RESULTS_DIR/videos

Output layout::

    drives.json
    common/drive_K/   cam_front.*, cameras_surround.*, lidar_bev.*, gt_bev_h<k>.*, gt_3d_h<k>.*
    <config>/drive_K/ pred_bev_h<k>.*, error_bev_h<k>.*, entropy_h<k>.*, pred_3d_h<k>.*,
                      composite_h<k>.*        (camera views + GT + forecast + disagreement)

``.*`` is ``.mp4`` (H.264, needs ffmpeg or the imageio-ffmpeg wheel) and ``.gif``. ``h<k>`` is
the forecast horizon: h0 = now, h2 = +1.0 s, h5 = +2.5 s. A frame at horizon ``k`` shows the
forecast made at that keyframe for ``k`` keyframes ahead, beside the ground truth for that
same future moment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from drift.utils.horizons import frame_label
from drift.vis.bev import class_bev
from drift.vis.cameras import surround, to_uint8
from drift.vis.forecast import predict
from drift.vis.media import (
    hstack, label_above, resize_to_width, vstack, write_gif, write_mp4,
)
from drift.vis.voxel3d import CAMERAS
from tools.make_video import MAX_GAP_US, drive_and_timestamp
from tools.render_panels import (
    DEFAULT_CONFIGS, LIDAR_SATURATE, Painter, _free, _present, get_batch, load,
)
from drift.vis.bev import draw_ego, lidar_density


def drive_runs(entries: Sequence[Dict]) -> List[Tuple[str, List[int]]]:
    """Every stretch of consecutive keyframes in the split, as ``(drive_id, indices)``."""
    by_drive: Dict[str, List[Tuple[int, int]]] = {}
    for i, e in enumerate(entries):
        paths = e.get("points_paths") or []
        got = drive_and_timestamp(paths[-1]) if paths else None
        if got is not None:
            by_drive.setdefault(got[0], []).append((got[1], i))
    runs: List[Tuple[str, List[int]]] = []
    for drive, frames in sorted(by_drive.items()):
        frames.sort()
        cur = [frames[0][1]]
        for (pt, _), (ts, idx) in zip(frames, frames[1:]):
            if 0 < ts - pt <= MAX_GAP_US:
                cur.append(idx)
            else:
                runs.append((drive, cur))
                cur = [idx]
        runs.append((drive, cur))
    return runs


def choose_drives(dataset, n: int, min_frames: int, max_frames: int) -> List[Dict]:
    """``n`` runs spread over the split's logs, each at least ``min_frames`` long."""
    entries = getattr(dataset, "_index", None)
    if not entries:  # synthetic data: no drives, take consecutive blocks
        L = len(dataset)
        size = min(max_frames, L)
        return [{"drive": f"synthetic_{k}", "indices": list(range(s, min(L, s + size)))}
                for k, s in enumerate(range(0, max(1, L - size + 1), max(1, size)))][:n]
    runs = [(d, r) for d, r in drive_runs(entries) if len(r) >= min_frames]
    if not runs:
        raise SystemExit(f"[videos] no drive has {min_frames} consecutive keyframes")
    # One run per log first (diversity), evenly spaced over the sorted logs.
    seen, per_log = set(), []
    for d, r in runs:
        if d not in seen:
            seen.add(d)
            per_log.append((d, max((rr for dd, rr in runs if dd == d), key=len)))
    pick = [per_log[int(k * len(per_log) / n)] for k in range(min(n, len(per_log)))]
    return [{"drive": d, "indices": r[:max_frames]} for d, r in pick]


def _write(frames: List[np.ndarray], stem: Path, fps: float, gif_width: int) -> None:
    write_gif(frames, stem.with_suffix(".gif"), fps, max_width=gif_width)
    write_mp4(frames, stem.with_suffix(".mp4"), fps)


def main(argv: Optional[List[str]] = None) -> int:
    from configs import list_configs

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default=DEFAULT_CONFIGS)
    ap.add_argument("--reference", default="cam4docc_gmo",
                    help="Preset whose dataset is used to find the drives.")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--dataset", default=None, choices=["synthetic", "cam4docc"])
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--ann-file", default=None)
    ap.add_argument("--device", default=None, choices=["cpu", "cuda"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-drives", type=int, default=8)
    ap.add_argument("--min-frames", type=int, default=20)
    ap.add_argument("--max-frames", type=int, default=40)
    ap.add_argument("--reselect", action="store_true")
    ap.add_argument("--horizons", default="0,2,5")
    ap.add_argument("--fps", type=float, default=2.0, help="2 = real time (keyframes are 2 Hz).")
    ap.add_argument("--panel-width", type=int, default=512, help="Pixels per BEV panel.")
    ap.add_argument("--gif-width", type=int, default=1280)
    ap.add_argument("--with-3d", default="cam4docc_gmo",
                    help="Comma list of presets that also get a 3D voxel video ('' for none).")
    ap.add_argument("--view-3d", default="chase", choices=sorted(CAMERAS))
    ap.add_argument("--downsample-3d", type=int, default=2)
    args = ap.parse_args(argv)

    args.ckpt_dir = args.ckpt_dir or os.environ.get("DRIFT_CKPT_DIR", "")
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    with3d = {c.strip() for c in args.with_3d.split(",") if c.strip()}
    bad = [c for c in configs + [args.reference] if c not in list_configs()]
    if bad:
        print(f"[videos] unknown presets: {bad}", file=sys.stderr)
        return 1
    want = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(want if want != "cuda" or torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg0, dataset0, _, _ = load(args.reference, args, device, need_model=False)
    T = int(cfg0.model.T_o)
    horizons = [h for h in (int(s) for s in args.horizons.split(",") if s.strip()) if h < T]
    pargs = argparse.Namespace(bev_scale=2, zoom_m=25.6, zoom_scale=4, render_3d=True,
                               view_3d=args.view_3d, downsample_3d=args.downsample_3d,
                               frames_3d=horizons, logvar_range=(-2.0, 3.0))
    p = Painter(cfg0, pargs)
    pw = args.panel_width

    dpath = out_dir / "drives.json"
    if dpath.exists() and not args.reselect:
        drives = json.loads(dpath.read_text())
        print(f"[videos] reusing {dpath}")
    else:
        drives = choose_drives(dataset0, args.num_drives, args.min_frames, args.max_frames)
        dpath.write_text(json.dumps(drives, indent=2))
    print(f"[videos] {len(drives)} drives: " + ", ".join(
        f"{d['drive']} ({len(d['indices'])}f)" for d in drives))

    # ---- ground truth and inputs, once -------------------------------------------------
    gt_store: Dict[int, Dict] = {}
    for k, d in enumerate(drives):
        cdir = out_dir / "common" / f"drive_{k}"
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "drive.txt").write_text(f"{d['drive']}\nsamples {d['indices']}\n")
        front, surr, lidar = [], [], []
        gt_bev: Dict[int, List[np.ndarray]] = {h: [] for h in horizons}
        gt_vid: Dict[int, List[np.ndarray]] = {h: [] for h in horizons}
        gt_3d: Dict[int, List[np.ndarray]] = {h: [] for h in horizons}
        for idx in d["indices"]:
            batch, _ = get_batch(dataset0, idx, torch.device("cpu"))
            imgs = _present(batch["imgs"][0])
            views = [to_uint8(v) for v in imgs.numpy()] if torch.is_tensor(imgs) else []
            if views:
                front.append(views[0])
                surr.append(surround(views))
            pts = _present(batch["points"][0])
            pts = pts.numpy() if torch.is_tensor(pts) else np.zeros((0, 3), np.float32)
            lidar.append(resize_to_width(draw_ego(
                lidar_density(pts, p.pcr, p.occ[:2], p.geom.scale, LIDAR_SATURATE), p.geom), pw))
            gt = batch["gt_occ"][0].numpy()
            for h in horizons:
                b = class_bev(gt[h])
                gt_bev[h].append(b)
                gt_vid[h].append(resize_to_width(p.classes(b), pw))
                if with3d:
                    gt_3d[h].append(p.voxels(gt[h]))
        if front:
            _write(front, cdir / "cam_front", args.fps, args.gif_width)
            _write(surr, cdir / "cameras_surround", args.fps, args.gif_width)
        _write(lidar, cdir / "lidar_bev", args.fps, pw)
        for h in horizons:
            _write(gt_vid[h], cdir / f"gt_bev_h{h}", args.fps, pw)
            if with3d:
                _write(gt_3d[h], cdir / f"gt_3d_h{h}", args.fps, args.gif_width)
        gt_store[k] = {"bev": gt_bev, "vid": gt_vid, "surr": surr}
        print(f"[videos] drive {k}: inputs and ground truth written")
    del dataset0
    _free()

    # ---- one model at a time --------------------------------------------------------------
    for config in configs:
        cfg, dataset, model, tag = load(config, args, device)
        if model is None:
            print(f"[videos] skip {config}: {tag}", file=sys.stderr)
            continue
        print(f"[videos] {config} ({tag})")
        for k, d in enumerate(drives):
            t0 = time.time()
            mdir = out_dir / config / f"drive_{k}"
            pred_v = {h: [] for h in horizons}
            err_v = {h: [] for h in horizons}
            ent_v = {h: [] for h in horizons}
            vox_v = {h: [] for h in horizons}
            comp_v = {h: [] for h in horizons}
            n = len(d["indices"])
            for j, idx in enumerate(d["indices"]):
                _, moved = get_batch(dataset, idx, device)
                fc = predict(model, moved, cfg.model.occ_size)
                for h in horizons:
                    gb = gt_store[k]["bev"][h][j]
                    pb = class_bev(fc.classes[h])
                    pimg = resize_to_width(p.classes(pb), pw)
                    eimg = resize_to_width(p.errors(gb, pb), pw)
                    pred_v[h].append(pimg)
                    err_v[h].append(eimg)
                    ent_v[h].append(resize_to_width(p.scalar(fc.entropy[h], 0.0, p.entropy_max), pw))
                    if config in with3d:
                        vox_v[h].append(p.voxels(fc.classes[h]))
                    bevs = hstack([label_above(gt_store[k]["vid"][h][j], "ground truth"),
                                   label_above(pimg, f"{config} forecast"),
                                   label_above(eimg, "disagreement")], gap=10)
                    parts = []
                    if gt_store[k]["surr"]:
                        parts.append(resize_to_width(gt_store[k]["surr"][j], bevs.shape[1]))
                    parts.append(bevs)
                    frame = vstack(parts, gap=10)
                    comp_v[h].append(label_above(
                        frame, f"{config}   drive {k}   keyframe {j + 1}/{n}   "
                               f"t = {j * 0.5:.1f} s   horizon {frame_label(h, 0.5)}",
                        height=40, size=22))
            for h in horizons:
                _write(pred_v[h], mdir / f"pred_bev_h{h}", args.fps, pw)
                _write(err_v[h], mdir / f"error_bev_h{h}", args.fps, pw)
                _write(ent_v[h], mdir / f"entropy_h{h}", args.fps, pw)
                _write(comp_v[h], mdir / f"composite_h{h}", args.fps, args.gif_width)
                if vox_v[h]:
                    _write(vox_v[h], mdir / f"pred_3d_h{h}", args.fps, args.gif_width)
            print(f"[videos]   drive {k}: {n} frames in {time.time() - t0:.0f}s")
        del model, dataset
        _free()

    print(f"[videos] done -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
