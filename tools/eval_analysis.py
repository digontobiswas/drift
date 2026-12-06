#!/usr/bin/env python3
"""Evaluation-only analyses of a trained DRIFT checkpoint, in one pass over the val split.

``tools/eval.py`` produces the headline Cam4DOcc numbers. This tool adds what is needed to
explain them, without any further training:

1. **Per-horizon IoU, frame by frame.** ``eval.py``'s horizon buckets are cumulative (bucket
   ``k`` pools every frame up to ``k``) and class-averaged. Here each output frame
   (now, +0.5 s ... +2.5 s; frame 0 is the present keyframe) gets its own confusion matrix, so GSO, GMO and mIoU can be read at
   every horizon separately.
2. **GSO resolution test.** The same predictions are scored three ways:
   ``full`` -- logits upsampled to 512x512x40, the official protocol (frame 0 reproduces
   ``eval.py``'s ``per_class_present`` exactly, as a check);
   ``latent_train`` -- latent argmax against the training target
   (``downsample_target``), i.e. the task the model was optimised for;
   ``latent_any`` -- latent argmax against a target where a block is occupied if any of its
   voxels is (``pool_any_occupied``);
   ``oracle_full`` -- no model at all: the training target itself (a *perfect* latent
   prediction, ignore blocks set to free) upsampled and scored like ``full``. This is the
   ceiling the full-resolution protocol allows any model that predicts on this latent grid.
   A full cross-tabulation of full-resolution labels against their block's training label is
   also recorded, to see where GSO voxels go when the target is built.
3. **Proper scoring rules.** Brier score, NLL (overall and per ground-truth class) and
   class-wise ECE, at full resolution like ``eval.py``'s ECE.
4. **Uncertainty quality.** Whether a score ranks the wrong latent voxels first: AUROC and
   sparsification (AUSE / AURG) for the uncertainty head's ``log_var`` (when the model has
   one) and for two scores read off the softmax (entropy, ``1 - max p``), over all valid
   voxels and over the occupied region (voxels that are occupied in the target or in the
   prediction), since free space otherwise dominates.

Examples::

    python tools/eval_analysis.py --config tiny --random-init --device cpu

    python tools/eval_analysis.py --config cam4docc_gmo \\
        --checkpoint $DRIFT_CKPT_DIR/cam4docc_gmo/latest.pth \\
        --ann-file $DRIFT_VAL_ANN_FILE --device cuda \\
        --json-out $DRIFT_RESULTS_DIR/analysis_cam4docc_gmo.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

from configs import list_configs
from configs.base import DriftConfig
from drift.data.collate import collate_fn
from drift.losses.occupancy import downsample_target
from drift.metrics.iou import cm_to_ious, fast_hist
from drift.metrics.resolution import block_label_crosstab, pool_any_occupied
from drift.metrics.scoring import ProperScoringAccumulator
from drift.metrics.uncertainty_quality import ErrorDetectionHistogram
from drift.models.drift import DRIFT
from drift.utils.horizons import frame_time_s
from drift.utils.seed import seed_everything


def _load_eval_tool():
    """Import ``tools/eval.py`` by path (``tools/`` is not a package) to share its helpers."""
    path = Path(__file__).resolve().parent / "eval.py"
    spec = importlib.util.spec_from_file_location("drift_eval_tool", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_EVAL = _load_eval_tool()

RESOLUTIONS = ("full", "latent_train", "latent_any", "oracle_full")
OUTCOMES = ("correct_free", "correct_occupied", "false_positive", "false_negative", "wrong_class")
SCORES = ("log_var", "entropy", "one_minus_maxprob")
REGIONS = ("all", "occupied")
_LOG_VAR_RANGE = (-10.0, 10.0)  # the clamp drift.losses.uncertainty applies in training


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    """Parse command-line arguments (a subset of ``tools/eval.py``'s, same meanings)."""
    p = argparse.ArgumentParser(description="Evaluation-only analyses of a DRIFT checkpoint.")
    p.add_argument("--config", type=str, default="tiny", choices=list_configs())
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--random-init", action="store_true", help="Smoke test with a fresh model.")
    p.add_argument("--dataset", type=str, default=None, choices=["synthetic", "cam4docc"])
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--ann-file", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--num-batches", type=int, default=None, help="Stop after N batches (smoke run).")
    p.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--ece-bins", type=int, default=15)
    p.add_argument("--score-bins", type=int, default=2000)
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--json-out", type=str, default=None)
    return p.parse_args(argv)


class AnalysisAccumulator:
    """Holds every running statistic of the analysis pass.

    Args:
        num_classes: Occupancy classes including free = 0.
        num_frames: ``T_o``, output frames per sample.
        occ_size: Full-resolution grid ``(X, Y, Z)``.
        latent_size: Latent grid; ``occ_size`` must be an integer multiple of it.
        ece_bins: Bins for class-wise ECE.
        score_bins: Histogram bins for the uncertainty scores.
    """

    def __init__(self, num_classes: int, num_frames: int, occ_size, latent_size,
                 ece_bins: int = 15, score_bins: int = 2000) -> None:
        self.C, self.T = num_classes, num_frames
        self.occ_size, self.latent_size = tuple(occ_size), tuple(latent_size)
        ratios = {o // l for o, l in zip(self.occ_size, self.latent_size)}
        if len(ratios) != 1 or any(o % l for o, l in zip(self.occ_size, self.latent_size)):
            raise ValueError(f"occ_size {occ_size} must be a uniform multiple of latent_size {latent_size}")
        self.ratio = ratios.pop()
        C = self.C
        self.hists = {r: [torch.zeros(C, C, dtype=torch.int64) for _ in range(self.T)] for r in RESOLUTIONS}
        self.crosstab = torch.zeros(C + 1, C + 1, dtype=torch.int64)
        self.scoring = ProperScoringAccumulator(C, num_bins=ece_bins)
        entropy_hi = math.log(C)
        ranges = {"log_var": _LOG_VAR_RANGE, "entropy": (0.0, entropy_hi), "one_minus_maxprob": (0.0, 1.0)}
        self.unc = {s: {g: ErrorDetectionHistogram(*ranges[s], num_bins=score_bins) for g in REGIONS}
                    for s in SCORES}
        self.has_log_var = False
        # Mean of each score per prediction outcome, to see *which* mistakes a score flags.
        self.outcome_sum = {s: torch.zeros(len(OUTCOMES), dtype=torch.float64) for s in SCORES}
        self.outcome_count = torch.zeros(len(OUTCOMES), dtype=torch.float64)

    @torch.no_grad()
    def update(self, occ_logits: Tensor, gt_occ: Tensor, log_var: Optional[Tensor]) -> None:
        """Accumulate one batch.

        Args:
            occ_logits: ``(B, T_o, C, x, y, z)`` latent logits.
            gt_occ: ``(B, T_o, X, Y, Z)`` full-resolution labels, ``255`` = ignore.
            log_var: ``(B, T_o, 1, x, y, z)`` uncertainty-head output, or ``None``.
        """
        C = self.C
        target_train = downsample_target(gt_occ, ratio=self.ratio)        # (B,T,x,y,z) int64
        target_any = pool_any_occupied(gt_occ, self.ratio, num_classes=C)
        if log_var is not None:
            self.has_log_var = True

        for t in range(self.T):
            logits_t = occ_logits[:, t].float()                              # (B,C,x,y,z)
            gt_t = gt_occ[:, t]

            # 1-3: full resolution, the official protocol.
            up = F.interpolate(logits_t, size=self.occ_size, mode="trilinear", align_corners=False)
            self._add("full", t, fast_hist(up.argmax(dim=1), gt_t, C))
            probs_full = torch.softmax(up, dim=1).permute(0, 2, 3, 4, 1).reshape(-1, C)
            del up
            self.scoring.update(probs_full, gt_t.reshape(-1))
            del probs_full

            # 2: latent resolution, against the two downsampled targets.
            pred_lat = logits_t.argmax(dim=1)
            self._add("latent_train", t, fast_hist(pred_lat, target_train[:, t], C))
            self._add("latent_any", t, fast_hist(pred_lat, target_any[:, t], C))
            oracle = target_train[:, t].clone()
            oracle[oracle >= C] = 0
            oracle_logits = F.one_hot(oracle, C).permute(0, 4, 1, 2, 3).float()
            oracle_up = F.interpolate(oracle_logits, size=self.occ_size, mode="trilinear", align_corners=False)
            self._add("oracle_full", t, fast_hist(oracle_up.argmax(dim=1), gt_t, C))
            del oracle_logits, oracle_up
            self.crosstab += block_label_crosstab(gt_t, target_train[:, t], self.ratio, C).cpu()

            # 4: error detection at latent resolution, against the training target.
            tgt = target_train[:, t]
            valid = tgt < C
            if not bool(valid.any()):
                continue
            error = pred_lat != tgt
            occupied = valid & ((tgt != 0) | (pred_lat != 0))
            probs_lat = torch.softmax(logits_t, dim=1)
            scores = {
                "entropy": -(probs_lat * torch.log(probs_lat.clamp_min(1e-12))).sum(dim=1),
                "one_minus_maxprob": 1.0 - probs_lat.max(dim=1).values,
            }
            if log_var is not None:
                scores["log_var"] = log_var[:, t, 0].float()
            for name, score in scores.items():
                self.unc[name]["all"].update(score[valid], error[valid])
                self.unc[name]["occupied"].update(score[occupied], error[occupied])

            outcome = torch.full_like(tgt, -1)
            outcome[valid & ~error & (tgt == 0)] = 0
            outcome[valid & ~error & (tgt != 0)] = 1
            outcome[valid & (tgt == 0) & (pred_lat != 0)] = 2
            outcome[valid & (tgt != 0) & (pred_lat == 0)] = 3
            outcome[valid & error & (tgt != 0) & (pred_lat != 0)] = 4
            keep = outcome >= 0
            o = outcome[keep]
            self.outcome_count += torch.bincount(o, minlength=len(OUTCOMES)).double().cpu()
            for name, score in scores.items():
                self.outcome_sum[name] += torch.bincount(o, weights=score[keep].double(),
                                                         minlength=len(OUTCOMES)).cpu()

    def _add(self, resolution: str, t: int, hist: Tensor) -> None:
        self.hists[resolution][t] += hist.cpu()

    def compute(self) -> Dict[str, Any]:
        """Assemble the JSON-ready results dict."""
        out: Dict[str, Any] = {"horizons_s": [frame_time_s(t) for t in range(self.T)], "iou": {}}
        for r in RESOLUTIONS:
            frames = [cm_to_ious(h) for h in self.hists[r]]
            future = cm_to_ious(torch.stack(self.hists[r][1:]).sum(0)) if self.T > 1 else frames[0]
            out["iou"][r] = {
                "per_frame_per_class": [f.tolist() for f in frames],
                "per_frame_miou": [float(f[1:].mean()) for f in frames],
                "present_per_class": frames[0].tolist(),
                "future_pooled_per_class": future.tolist(),
                "present_miou": float(frames[0][1:].mean()),
                "future_pooled_miou": float(future[1:].mean()),
                "per_frame_gt_voxels": [h.sum(dim=1).tolist() for h in self.hists[r]],
            }
        out["label_crosstab"] = {
            "rows": "full-resolution label (last = ignore)",
            "cols": "label of its 4x4x4 block in the training target (last = ignore)",
            "counts": self.crosstab.tolist(),
        }
        out["scoring"] = self.scoring.compute()
        cnt = self.outcome_count
        out["score_mean_by_outcome"] = {
            "outcomes": list(OUTCOMES),
            "count": [int(v) for v in cnt.tolist()],
            **{s: [float(self.outcome_sum[s][i] / cnt[i]) if cnt[i] > 0 else None for i in range(len(OUTCOMES))]
               for s in SCORES if s != "log_var" or self.has_log_var},
        }
        out["uncertainty"] = {
            s: {g: self.unc[s][g].compute() for g in REGIONS}
            for s in SCORES if s != "log_var" or self.has_log_var
        }
        return out


def main(argv: Optional[list] = None) -> None:
    """CLI entry point."""
    args = parse_args(argv)
    if not args.checkpoint and not args.random_init:
        raise ValueError("tools/eval_analysis.py requires --checkpoint <path> or --random-init.")

    cfg: DriftConfig = _EVAL.build_config(args)
    seed_everything(cfg.train.seed)
    device_name = cfg.train.device
    if device_name == "cuda" and not torch.cuda.is_available():
        print("[analysis] CUDA requested but not available; falling back to CPU.")
        device_name = "cpu"
    device = torch.device(device_name)

    dataset = _EVAL.build_val_dataset(cfg)
    loader = DataLoader(dataset, batch_size=cfg.data.batch_size, shuffle=False,
                        num_workers=cfg.data.num_workers, collate_fn=collate_fn)
    model = DRIFT(cfg.model, cfg.loss).to(device).eval()

    checkpoint_desc = "random-init (smoke test)"
    if args.checkpoint:
        ckpt = _EVAL.load_checkpoint_into(model, args.checkpoint, device)
        checkpoint_desc = (f"{args.checkpoint} (epoch={ckpt.get('epoch')}, step={ckpt.get('global_step')}, "
                           f"trained_config={ckpt.get('config_name')})")
    print(f"[analysis] config={cfg.name} device={device} checkpoint={checkpoint_desc}", flush=True)

    m = cfg.model
    acc = AnalysisAccumulator(m.num_classes, m.T_o, m.occ_size, m.latent_size,
                              ece_bins=args.ece_bins, score_bins=args.score_bins)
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
            acc.update(outputs["occ_logits"], batch["gt_occ"], outputs.get("log_var"))
            n_samples += batch["imgs"].shape[0]
            n_batches += 1
            if args.log_interval and n_batches % args.log_interval == 0:
                rate = (time.time() - t0) / n_batches
                left = f", ~{(total - n_batches) * rate / 60:.1f} min left" if total else ""
                print(f"[analysis] {n_batches}/{total or '?'} batches, {rate:.2f}s/batch{left}", flush=True)

    results = acc.compute()
    results.update({"config": cfg.name, "checkpoint": checkpoint_desc, "class_names": _EVAL._class_names(m.num_classes),
                    "num_samples": n_samples, "num_batches": n_batches, "elapsed_s": time.time() - t0})
    print(format_report(results))

    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[analysis] wrote {path}")


def format_report(r: Dict[str, Any]) -> str:
    """A short fixed-width summary of the analysis results."""
    names: List[str] = r["class_names"]
    W = 78
    lines = ["=" * W, f"DRIFT analysis -- config={r['config']}  samples={r['num_samples']}", "=" * W, ""]
    lines.append("Per-frame IoU at full resolution (each horizon on its own)")
    lines.append(f"{'horizon':<10}" + "".join(f"{n:>12}" for n in names[1:]) + f"{'mIoU':>12}")
    full = r["iou"]["full"]
    for t, h in enumerate(r["horizons_s"]):
        row = full["per_frame_per_class"][t]
        lines.append(f"{'+%.1fs' % h:<10}" + "".join(f"{v:>12.4f}" for v in row[1:]) + f"{full['per_frame_miou'][t]:>12.4f}")
    lines += ["", "Resolution test (present frame / future pooled, per occupied class)"]
    for res in RESOLUTIONS:
        if res not in r["iou"]:
            continue
        d = r["iou"][res]
        pres = " ".join(f"{n}={v:.4f}" for n, v in zip(names[1:], d["present_per_class"][1:]))
        fut = " ".join(f"{n}={v:.4f}" for n, v in zip(names[1:], d["future_pooled_per_class"][1:]))
        lines.append(f"  {res:<13} present: {pres} | future: {fut}")
    s = r["scoring"]
    if s["n_valid"]:
        lines += ["", f"Brier={s['brier']:.5f}  NLL={s['nll']:.5f}  "
                      f"class-wise ECE={', '.join(f'{v:.4f}' for v in s['classwise_ece'])}"]
        lines.append("NLL per GT class: " + ", ".join(
            f"{n}={v:.4f}" if v is not None else f"{n}=n/a" for n, v in zip(names, s["nll_per_class"])))
    lines += ["", "Uncertainty as an error detector (latent, vs training target)"]
    for score, regions in r["uncertainty"].items():
        for region, d in regions.items():
            if d["n"]:
                auroc = "n/a" if d["auroc"] is None else f"{d['auroc']:.4f}"
                lines.append(f"  {score:<18}{region:<10} AUROC={auroc}  AUSE={d['ause']:.5f}  "
                             f"AURG={d['aurg']:.5f}  err={d['error_rate']:.4f}")
    som = r.get("score_mean_by_outcome")
    if som:
        lines += ["", "Mean score by outcome (latent): " + ", ".join(
            f"{o}(n={n})" for o, n in zip(som["outcomes"], som["count"]))]
        for s in SCORES:
            if s in som:
                lines.append(f"  {s:<18}" + "  ".join("n/a" if v is None else f"{v:.4f}" for v in som[s]))
    lines.append("=" * W)
    return "\n".join(lines)


if __name__ == "__main__":
    main()
