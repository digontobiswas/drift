#!/usr/bin/env python3
"""Paired bootstrap confidence intervals for ADE / FDE differences between two models.

``tools/eval_motion.py --objects-out`` saves every fully tracked object's displacement error per
horizon. Two runs over the same split see the same ground-truth objects, identified by
``(sample_index, track_id)``, so the comparison is *paired*: each object is scored by both
models, and the question is whether model A's mean error is lower than model B's by more than
resampling noise.

Objects are not independent. Consecutive val samples are overlapping windows of the same
nuScenes scene, so one car appears in many samples, and objects in one scene share conditions.
Resampling single objects would therefore give intervals that are far too narrow. Resampling is
done over **clusters** instead:

- with ``--ann-file`` and ``--nuscenes-sample-json`` (the ``sample.json`` of the nuScenes
  metadata, read as plain JSON), a cluster is a **scene**, the unit the data is actually
  drawn in;
- otherwise, a cluster is a run of ``--block`` consecutive samples (default 40, about one
  scene's worth of keyframes), a moving-block approximation of the same idea.

Reported per object group (all / moving / static) and metric (ADE, FDE): matched objects,
clusters, both means, the difference A - B and the relative difference (A - B) / B, each with a
percentile 95% interval, and the share of objects on which A is better.

    python tools/motion_bootstrap.py --results-dir $DRIFT_RESULTS_DIR \\
        --a cam4docc_gmo --b no_instance_path \\
        --ann-file $DRIFT_VAL_ANN_FILE \\
        --nuscenes-sample-json ~/nuscenes-trainval/v1.0-trainval/sample.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

GROUPS = {"all": None, "moving": 1, "static": 0}


def load_objects(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def match(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Align two runs' objects on ``(sample_index, track_id)``; keep only objects in both."""
    def keys(d):
        return d["sample_index"].astype(np.int64) * (1 << 32) + d["track_id"].astype(np.int64)

    ka, kb = keys(a), keys(b)
    common, ia, ib = np.intersect1d(ka, kb, assume_unique=False, return_indices=True)
    if common.size == 0:
        raise ValueError("the two runs share no objects -- were they run on the same split?")
    if a["disp_err"].shape[1] != b["disp_err"].shape[1]:
        raise ValueError("the two runs have a different number of horizons")
    moving_a, moving_b = a["moving"][ia], b["moving"][ib]
    if not np.array_equal(moving_a, moving_b):
        raise ValueError("matched objects disagree on moving/static -- different ground truth?")
    return {"sample_index": a["sample_index"][ia], "moving": moving_a,
            "err_a": a["disp_err"][ia], "err_b": b["disp_err"][ib]}


def scene_clusters(sample_index: np.ndarray, ann_file: Path, sample_json: Path) -> np.ndarray:
    """Map each object's sample index to an integer scene id via the nuScenes metadata."""
    with open(ann_file) as f:
        entries = json.load(f)
    with open(sample_json) as f:
        scene_of = {s["token"]: s["scene_token"] for s in json.load(f)}
    tokens = [e["sample_token"] for e in entries]
    missing = [t for t in tokens if t not in scene_of]
    if missing:
        raise ValueError(f"{len(missing)} annotation samples are not in {sample_json} (e.g. {missing[0]})")
    scene_ids = {s: i for i, s in enumerate(dict.fromkeys(scene_of[t] for t in tokens))}
    per_sample = np.array([scene_ids[scene_of[t]] for t in tokens], dtype=np.int64)
    if sample_index.max() >= len(per_sample):
        raise ValueError("object sample indices exceed the annotation file -- wrong --ann-file?")
    return per_sample[sample_index]


def block_clusters(sample_index: np.ndarray, block: int) -> np.ndarray:
    if block < 1:
        raise ValueError(f"--block must be >= 1, got {block}")
    return sample_index // block


def paired_bootstrap(err_a: np.ndarray, err_b: np.ndarray, clusters: np.ndarray,
                     n_boot: int = 10000, seed: int = 0) -> Dict[str, Any]:
    """Cluster bootstrap of mean(err_a) - mean(err_b) and of its ratio to mean(err_b).

    Args:
        err_a, err_b: ``(N,)`` per-object errors of the two models on the same objects.
        clusters: ``(N,)`` cluster id per object; clusters are resampled with replacement.
        n_boot: Number of bootstrap resamples.
        seed: RNG seed, so a reported interval can be reproduced exactly.
    """
    _, cl = np.unique(clusters, return_inverse=True)
    C = int(cl.max()) + 1
    sum_a = np.bincount(cl, weights=err_a, minlength=C)
    sum_b = np.bincount(cl, weights=err_b, minlength=C)
    cnt = np.bincount(cl, minlength=C).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, C, size=(n_boot, C))
    n = cnt[draws].sum(axis=1)
    mean_a = sum_a[draws].sum(axis=1) / n
    mean_b = sum_b[draws].sum(axis=1) / n
    diff = mean_a - mean_b
    rel = diff / mean_b

    def ci(x):
        lo, hi = np.percentile(x, [2.5, 97.5])
        return [float(lo), float(hi)]

    ma, mb = float(err_a.mean()), float(err_b.mean())
    return {
        "n_objects": int(err_a.size), "n_clusters": C,
        "mean_a": ma, "mean_b": mb,
        "diff": ma - mb, "diff_ci95": ci(diff),
        "rel_diff": (ma - mb) / mb, "rel_diff_ci95": ci(rel),
        "share_a_better": float((err_a < err_b).mean()),
        "ci_excludes_zero": bool(ci(diff)[0] > 0 or ci(diff)[1] < 0),
    }


def run(matched: Dict[str, np.ndarray], clusters: np.ndarray, n_boot: int, seed: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for group, flag in GROUPS.items():
        sel = np.ones(matched["moving"].shape, bool) if flag is None else matched["moving"] == flag
        if not sel.any():
            continue
        ea, eb = matched["err_a"][sel], matched["err_b"][sel]
        out[group] = {
            "ADE": paired_bootstrap(ea.mean(axis=1), eb.mean(axis=1), clusters[sel], n_boot, seed),
            "FDE": paired_bootstrap(ea[:, -1], eb[:, -1], clusters[sel], n_boot, seed),
        }
    return out


def format_report(res: Dict[str, Any], a: str, b: str, cluster_desc: str) -> str:
    lines = [f"Paired cluster bootstrap: A={a}  vs  B={b}   (clusters: {cluster_desc})",
             f"{'group':<8}{'metric':<6}{'objects':>9}{'clust.':>7}{'A':>8}{'B':>8}{'A-B':>9}"
             f"{'95% CI':>20}{'rel.':>8}{'rel. 95% CI':>20}{'A better':>10}"]
    for group, metrics in res.items():
        for metric, r in metrics.items():
            lo, hi = r["diff_ci95"]
            rlo, rhi = r["rel_diff_ci95"]
            mark = " *" if r["ci_excludes_zero"] else ""
            lines.append(
                f"{group:<8}{metric:<6}{r['n_objects']:>9d}{r['n_clusters']:>7d}{r['mean_a']:>8.3f}{r['mean_b']:>8.3f}"
                f"{r['diff']:>+9.3f}{f'[{lo:+.3f}, {hi:+.3f}]':>20}{100 * r['rel_diff']:>+7.1f}%"
                f"{f'[{100 * rlo:+.1f}%, {100 * rhi:+.1f}%]':>20}{100 * r['share_a_better']:>9.1f}%{mark}")
    lines.append("Metres. * = the 95% interval of A-B excludes zero.")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Paired cluster bootstrap of ADE/FDE between two models.")
    p.add_argument("--results-dir", required=True)
    p.add_argument("--a", required=True, help="Config name of model A (e.g. cam4docc_gmo).")
    p.add_argument("--b", required=True, help="Config name of model B (e.g. no_instance_path).")
    p.add_argument("--ann-file", default=None, help="Val annotation JSON used by the eval runs.")
    p.add_argument("--nuscenes-sample-json", default=None, help="nuScenes metadata sample.json.")
    p.add_argument("--block", type=int, default=40, help="Samples per cluster without scene metadata.")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json-out", default=None)
    args = p.parse_args(argv)

    rdir = Path(args.results_dir)
    paths = [rdir / f"motion_{c}_objects.npz" for c in (args.a, args.b)]
    for path in paths:
        if not path.exists():
            print(f"[bootstrap] missing {path} -- run slurm/08_motion.slurm for that config first",
                  file=sys.stderr)
            return 1
    matched = match(load_objects(paths[0]), load_objects(paths[1]))

    if args.ann_file and args.nuscenes_sample_json:
        clusters = scene_clusters(matched["sample_index"], Path(args.ann_file), Path(args.nuscenes_sample_json))
        desc = "nuScenes scenes"
    else:
        clusters = block_clusters(matched["sample_index"], args.block)
        desc = f"blocks of {args.block} consecutive samples"

    res = run(matched, clusters, args.n_boot, args.seed)
    print(format_report(res, args.a, args.b, desc))
    out = Path(args.json_out) if args.json_out else rdir / f"bootstrap_{args.a}_vs_{args.b}.json"
    with open(out, "w") as f:
        json.dump({"a": args.a, "b": args.b, "clusters": desc, "n_boot": args.n_boot,
                   "seed": args.seed, "results": res}, f, indent=2)
    print(f"[bootstrap] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
