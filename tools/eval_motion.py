#!/usr/bin/env python3
"""Object-level motion metrics (ADE / FDE) of a trained DRIFT checkpoint.

Runs the model over the val split and scores the dense flow head per object with
``drift.metrics.motion.ObjectMotionMetric``: per-object step displacement, chained into a
trajectory from the first output frame (+0.5 s) to +3.0 s, reported as ADE / FDE, per-horizon
displacement error and per-step error, for all objects and split into moving / static, next to
a zero-motion baseline. Object masks are the ground-truth ones (see the metric's docstring).

Every model variant has the flow head, so this compares the full model with the dense-flow
ablation (no instance path) on equal terms.

Examples::

    python tools/eval_motion.py --config tiny --random-init --device cpu

    python tools/eval_motion.py --config cam4docc_gmo \\
        --checkpoint $DRIFT_CKPT_DIR/cam4docc_gmo/latest.pth \\
        --ann-file $DRIFT_VAL_ANN_FILE --device cuda \\
        --json-out $DRIFT_RESULTS_DIR/motion_cam4docc_gmo.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from configs import list_configs
from drift.data.collate import collate_fn
from drift.metrics.motion import GROUPS, ObjectMotionMetric
from drift.models.drift import DRIFT
from drift.utils.seed import seed_everything


def _load_eval_tool():
    """Import ``tools/eval.py`` by path (``tools/`` is not a package) to share its helpers."""
    path = Path(__file__).resolve().parent / "eval.py"
    spec = importlib.util.spec_from_file_location("drift_eval_tool_motion", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_EVAL = _load_eval_tool()


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Object-level ADE / FDE of a DRIFT checkpoint.")
    p.add_argument("--config", type=str, default="tiny", choices=list_configs())
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--random-init", action="store_true", help="Smoke test with a fresh model.")
    p.add_argument("--dataset", type=str, default=None, choices=["synthetic", "cam4docc"])
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--ann-file", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--num-batches", type=int, default=None)
    p.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--moving-speed", type=float, default=0.5, help="m/s above which an object is moving.")
    p.add_argument("--frame-dt", type=float, default=0.5, help="Seconds between output frames.")
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--json-out", type=str, default=None)
    p.add_argument("--objects-out", type=str, default=None,
                   help="Optional .npz of per-object errors, for tools/motion_bootstrap.py.")
    return p.parse_args(argv)


def format_report(r: Dict[str, Any]) -> str:
    W = 78
    lines = ["=" * W, f"DRIFT motion -- config={r['config']}  samples={r['num_samples']}  "
             f"(object masks: ground truth; moving = speed > {r['motion']['moving_speed_mps']} m/s)", "=" * W]
    hdr = f"{'group':<8}{'objects':>9}{'ADE':>9}{'FDE':>9}{'ADE(0)':>9}{'FDE(0)':>9}{'step':>9}{'step(0)':>9}"
    lines += [hdr, "-" * W]

    def f(v):
        return f"{v:>9.3f}" if v is not None else f"{'n/a':>9}"

    for g in GROUPS:
        d = r["motion"]["groups"][g]
        lines.append(f"{g:<8}{d['n_objects_full_track']:>9d}{f(d['ade'])}{f(d['fde'])}"
                     f"{f(d['ade_zero_motion'])}{f(d['fde_zero_motion'])}{f(d['step_error'])}"
                     f"{f(d['step_error_zero_motion'])}")
    lines += ["", "(0) = zero-motion baseline. Metres. Displacement error per horizon, moving objects:"]
    mv = r["motion"]["groups"]["moving"]
    for h, e, e0 in zip(r["motion"]["horizons_s"], mv["displacement_error_per_horizon"],
                        mv["displacement_error_per_horizon_zero_motion"]):
        lines.append(f"  +{h:.1f}s  {'n/a' if e is None else f'{e:.3f}'}  (zero-motion "
                     f"{'n/a' if e0 is None else f'{e0:.3f}'})")
    lines.append("=" * W)
    return "\n".join(lines)


def main(argv: Optional[list] = None) -> None:
    args = parse_args(argv)
    if not args.checkpoint and not args.random_init:
        raise ValueError("tools/eval_motion.py requires --checkpoint <path> or --random-init.")
    cfg = _EVAL.build_config(args)
    seed_everything(cfg.train.seed)
    device_name = cfg.train.device
    if device_name == "cuda" and not torch.cuda.is_available():
        print("[motion] CUDA requested but not available; falling back to CPU.")
        device_name = "cpu"
    device = torch.device(device_name)

    loader = DataLoader(_EVAL.build_val_dataset(cfg), batch_size=cfg.data.batch_size, shuffle=False,
                        num_workers=cfg.data.num_workers, collate_fn=collate_fn)
    model = DRIFT(cfg.model, cfg.loss).to(device).eval()
    checkpoint_desc = "random-init (smoke test)"
    if args.checkpoint:
        ckpt = _EVAL.load_checkpoint_into(model, args.checkpoint, device)
        checkpoint_desc = (f"{args.checkpoint} (epoch={ckpt.get('epoch')}, step={ckpt.get('global_step')}, "
                           f"trained_config={ckpt.get('config_name')})")
    print(f"[motion] config={cfg.name} device={device} checkpoint={checkpoint_desc}", flush=True)

    metric = ObjectMotionMetric(num_frames=cfg.model.T_o, frame_dt=args.frame_dt, moving_speed=args.moving_speed)
    try:
        total = len(loader) if args.num_batches is None else min(args.num_batches, len(loader))
    except TypeError:
        total = None
    n_samples = n_batches = 0
    t0 = time.time()
    with torch.no_grad():
        for b_i, batch in enumerate(loader):
            if args.num_batches is not None and b_i >= args.num_batches:
                break
            batch = _EVAL.move_batch_to_device(batch, device)
            outputs = model(batch)
            metric.update(outputs["flow_pred"], batch["gt_flow"], batch["gt_instance"], batch.get("gt_boxes"))
            n_samples += batch["imgs"].shape[0]
            n_batches += 1
            if args.log_interval and n_batches % args.log_interval == 0:
                rate = (time.time() - t0) / n_batches
                left = f", ~{(total - n_batches) * rate / 60:.1f} min left" if total else ""
                print(f"[motion] {n_batches}/{total or '?'} batches, {rate:.2f}s/batch{left}", flush=True)

    results = {"config": cfg.name, "checkpoint": checkpoint_desc, "motion": metric.compute(),
               "num_samples": n_samples, "num_batches": n_batches, "elapsed_s": time.time() - t0}
    print(format_report(results))
    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[motion] wrote {path}")
    if args.objects_out:
        import numpy as np

        path = Path(args.objects_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **metric.object_records())
        print(f"[motion] wrote per-object errors to {path}")


if __name__ == "__main__":
    main()
