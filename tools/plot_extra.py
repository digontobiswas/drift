#!/usr/bin/env python
"""Quantitative figures added for the journal version, drawn from the existing CSVs/JSONs.

    python tools/results_to_csv.py  --results-dir $DRIFT_RESULTS_DIR
    python tools/analysis_to_csv.py --results-dir $DRIFT_RESULTS_DIR
    python tools/plot_extra.py      --results-dir $DRIFT_RESULTS_DIR

Figures (PNG + PDF, into ``<results-dir>/figures``):

    fig_fusion_ablation     how the two modalities are combined: gated CMF (full) vs CMF
                            without gates (concat) vs no CMF vs sum fusion vs one sensor
    fig_seed_variance       run-to-run spread over training seeds, per metric, with the
                            single-seed models drawn against it
    fig_motion_ade_fde      object-level ADE / FDE of moving objects per model, beside the
                            zero-motion floor
    fig_motion_bootstrap    every paired bootstrap found (``bootstrap_*.json``): relative ADE /
                            FDE change with its 95% CI, moving and static objects

and ``csv/seed_summary.csv`` (mean, std, min, max over seeds, per metric). Missing inputs skip
the figure that needs them with a message.

Runs trained for fewer epochs than the others (``fusion_sum``) are drawn hatched and labelled
with their epoch count: a reader must not compare a 7-epoch run with 12-epoch runs unawares.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import plot_results as pr  # noqa: E402  (style, palette, labels, _save)

plt = pr.plt

FUSION_CONFIGS = ["cam4docc_gmo", "cmf_concat", "no_cmf", "fusion_sum", "camera_only", "lidar_only"]
SEED_METRICS = [
    ("gmo_iou_present", "GMO IoU$_c$", True),
    ("gmo_iou_future", "GMO IoU$_f$", True),
    ("flow_epe_m", "flow EPE (m)", False),
    ("ece", "ECE", False),
]


def _summary(csv_dir: Path) -> Dict[str, Dict[str, str]]:
    return {r["config"]: r for r in pr._read(csv_dir / "summary.csv")}


def _epochs(rows: Dict[str, Dict[str, str]]) -> Dict[str, Optional[int]]:
    out = {}
    for c, r in rows.items():
        e = pr._f(r, "ckpt_epoch")
        out[c] = None if e is None else int(e)
    return out


def plot_fusion(csv_dir: Path, out_dir: Path) -> Optional[List[Path]]:
    rows = _summary(csv_dir)
    configs = [c for c in FUSION_CONFIGS if c in rows]
    if len(configs) < 2:
        print("[extra] fig_fusion_ablation: needs summary.csv with at least two fusion variants")
        return None
    ep = _epochs(rows)
    full_ep = max(e for e in ep.values() if e is not None)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw={"width_ratios": [1.7, 1]})
    x = list(range(len(configs)))
    w = 0.38
    for off, (key, label, alpha) in enumerate([("gmo_iou_present", "IoU$_c$ (now)", 1.0),
                                               ("gmo_iou_future", "IoU$_f$ (future)", 0.55)]):
        vals = [pr._f(rows[c], key) for c in configs]
        for i, (c, v) in enumerate(zip(configs, vals)):
            if v is None:
                continue
            short = ep.get(c) is not None and ep[c] < full_ep
            ax.bar(i + (off - 0.5) * w, 100 * v, w, color=pr._colour_for(c), alpha=alpha,
                   hatch="///" if short else None, edgecolor="white", linewidth=1.0,
                   label=label if i == 0 else None)
            ax.text(i + (off - 0.5) * w, 100 * v, f"{100 * v:.1f}", ha="center", va="bottom",
                    fontsize=6.5, color=pr.INK)
    epe = [pr._f(rows[c], "flow_epe_m") for c in configs]
    for i, (c, v) in enumerate(zip(configs, epe)):
        if v is not None:
            short = ep.get(c) is not None and ep[c] < full_ep
            ax2.bar(i, v, 0.62, color=pr._colour_for(c), hatch="///" if short else None,
                    edgecolor="white")
            ax2.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color=pr.INK)
    labels = [pr._label_for(c) + (f"\n({ep[c]} ep)" if ep.get(c) is not None and ep[c] < full_ep
                                  else "") for c in configs]
    for a in (ax, ax2):
        a.set_xticks(x)
        a.set_xticklabels(labels, rotation=40, ha="right", rotation_mode="anchor")
        a.yaxis.grid(True)
        a.set_axisbelow(True)
    ax.set_ylabel("GMO IoU (%)")
    ax.set_title("Fusion design: movable-object IoU", loc="left")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2)
    ax2.set_ylabel("flow EPE (m)")
    ax2.set_title("Flow error (lower is better)", loc="left")
    fig.tight_layout()
    paths = pr._save(fig, out_dir, "fig_fusion_ablation")
    plt.close(fig)
    return paths


def seed_summary(csv_dir: Path) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """``{base: {metric: {values, mean, std, ...}}}`` for every preset with seed re-runs."""
    rows = _summary(csv_dir)
    groups: Dict[str, List[str]] = {}
    for c in rows:
        if pr.is_seed_run(c):
            groups.setdefault(pr.seed_base(c), [])
    for base in groups:
        seeds = sorted(c for c in rows if pr.is_seed_run(c) and pr.seed_base(c) == base)
        groups[base] = ([base] if base in rows else []) + seeds
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for base, members in groups.items():
        out[base] = {}
        for key, _, _ in SEED_METRICS:
            vals = [pr._f(rows[c], key) for c in members]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            out[base][key] = {
                "runs": members, "values": vals, "n": len(vals),
                "mean": statistics.fmean(vals),
                "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                "min": min(vals), "max": max(vals),
            }
    return out


def write_seed_csv(summary: Dict, csv_dir: Path) -> Optional[Path]:
    if not summary:
        return None
    import csv

    path = csv_dir / "seed_summary.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "metric", "n_seeds", "mean", "std", "min", "max", "runs", "values"])
        for base, metrics in summary.items():
            for key, s in metrics.items():
                w.writerow([base, key, s["n"], s["mean"], s["std"], s["min"], s["max"],
                            ";".join(s["runs"]), ";".join(f"{v:.6g}" for v in s["values"])])
    return path


def plot_seeds(csv_dir: Path, out_dir: Path, summary: Dict) -> Optional[List[Path]]:
    if not summary:
        print("[extra] fig_seed_variance: no *_seed<N> rows in summary.csv")
        return None
    rows = _summary(csv_dir)
    singles = [c for c in pr.CONFIG_ORDER if c in rows and c not in summary
               and c in ("cam4docc_gmo", "no_uncertainty", "no_instance_path")]
    fig, axes = plt.subplots(1, len(SEED_METRICS), figsize=(2.3 * len(SEED_METRICS), 3.0))
    for ax, (key, title, higher) in zip(axes, SEED_METRICS):
        scale = 100.0 if "iou" in key else 1.0
        xt = []
        for i, base in enumerate(summary):
            s = summary[base].get(key)
            if s is None:
                continue
            col = pr._colour_for(base)
            ax.scatter([i] * s["n"], [scale * v for v in s["values"]], s=16, color=col,
                       alpha=0.75, zorder=3)
            ax.errorbar(i + 0.18, scale * s["mean"], yerr=scale * s["std"], fmt="s", ms=4,
                        color=pr.INK, capsize=3, lw=1.0, zorder=4)
            xt.append((i, f"{pr._label_for(base)}\n(n={s['n']})"))
        for j, c in enumerate(singles):
            v = pr._f(rows[c], key)
            if v is not None:
                ax.axhline(scale * v, color=pr._colour_for(c), ls="--", lw=1.0,
                           label=f"{pr._label_for(c)} (1 seed)")
        ax.set_xticks([t for t, _ in xt])
        ax.set_xticklabels([l for _, l in xt], fontsize=7.5)
        ax.set_xlim(-0.6, max(len(summary) - 0.4, 0.6))
        ax.set_title(title + ("  \u2191" if higher else "  \u2193"), loc="left")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=6.5, loc="lower center",
               bbox_to_anchor=(0.5, -0.08), ncol=3)
    fig.suptitle("Run-to-run spread over training seeds (dots: runs; square: mean \u00b1 std)",
                 fontsize=9, y=1.03)
    fig.tight_layout()
    paths = pr._save(fig, out_dir, "fig_seed_variance")
    plt.close(fig)
    return paths


def plot_motion_bars(csv_dir: Path, out_dir: Path) -> Optional[List[Path]]:
    rows = [r for r in pr._read(csv_dir / "analysis_motion.csv")
            if r.get("group") == "moving" and not pr.is_seed_run(r["config"])]
    if not rows:
        print("[extra] fig_motion_ade_fde: no analysis_motion.csv (run tools/analysis_to_csv.py)")
        return None
    first: Dict[str, Dict[str, str]] = {}
    for r in rows:
        first.setdefault(r["config"], r)
    configs = pr._ordered([{"config": c} for c in first])
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for ax, (key, zkey, title) in zip(axes, [("ade_m", "ade_zero_motion_m", "ADE, moving objects"),
                                             ("fde_m", "fde_zero_motion_m", "FDE (+2.5 s), moving objects")]):
        vals = [pr._f(first[c], key) for c in configs]
        ax.bar(range(len(configs)), [v or 0 for v in vals], 0.62,
               color=[pr._colour_for(c) for c in configs], edgecolor="white")
        for i, v in enumerate(vals):
            if v is not None:
                ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color=pr.INK)
        z = pr._f(first[configs[0]], zkey)
        if z is not None:
            ax.axhline(z, color=pr.INK_MUTED, ls="--", lw=1.0)
            ax.text(len(configs) - 0.5, z, f"zero motion {z:.2f}", ha="right", va="bottom",
                    fontsize=6.5, color=pr.INK_MUTED)
        ax.set_xticks(range(len(configs)))
        ax.set_xticklabels([pr._label_for(c) for c in configs], rotation=30, ha="right")
        ax.set_ylabel("error (m)")
        ax.set_title(title + " (lower is better)", loc="left")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    fig.tight_layout()
    paths = pr._save(fig, out_dir, "fig_motion_ade_fde")
    plt.close(fig)
    return paths


def plot_bootstrap(results_dir: Path, out_dir: Path) -> Optional[List[Path]]:
    files = sorted({p.name: p for p in list(results_dir.glob("bootstrap_*.json"))
                    + list((results_dir / "csv").glob("bootstrap_*.json"))}.values())
    if not files:
        print("[extra] fig_motion_bootstrap: no bootstrap_*.json (run tools/motion_bootstrap.py)")
        return None
    entries = []
    for f in files:
        d = json.loads(f.read_text())
        for group in ("moving", "static"):
            for metric in ("ADE", "FDE"):
                r = d.get("results", {}).get(group, {}).get(metric)
                if r:
                    entries.append((f"{pr._label_for(d['a'])} vs {pr._label_for(d['b'])}",
                                    group, metric, r))
    if not entries:
        return None
    from matplotlib.transforms import blended_transform_factory as blend

    fig, ax = plt.subplots(figsize=(5.0, 0.32 * len(entries) + 1.0))
    for i, (pair, group, metric, r) in enumerate(entries):
        lo, hi = (100 * v for v in r["rel_diff_ci95"])
        m = 100 * r["rel_diff"]
        col = pr.PALETTE[0] if r["ci_excludes_zero"] else pr.INK_MUTED
        ax.plot([lo, hi], [i, i], color=col, lw=1.6)
        ax.plot(m, i, "o", color=col, ms=4.5)
        ax.text(1.02, i, f"{m:+.1f}% [{lo:+.1f}, {hi:+.1f}]   n={r['n_objects']}",
                va="center", fontsize=6.5, color=pr.INK, transform=blend(ax.transAxes, ax.transData))
    ax.axvline(0, color=pr.INK, lw=0.8)
    ax.set_yticks(range(len(entries)))
    ax.set_yticklabels([f"{p} \u00b7 {g} \u00b7 {mt}" for p, g, mt, _ in entries], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("relative change of first model vs second (%), negative = first is better")
    ax.set_title("Paired cluster bootstrap over nuScenes scenes (95% CI)", loc="left")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    paths = pr._save(fig, out_dir, "fig_motion_bootstrap")
    plt.close(fig)
    return paths


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--csv-dir", default=None, help="Default <results-dir>/csv.")
    ap.add_argument("--out-dir", default=None, help="Default <results-dir>/figures.")
    args = ap.parse_args(argv)
    rdir = Path(args.results_dir)
    csv_dir = Path(args.csv_dir) if args.csv_dir else rdir / "csv"
    out_dir = Path(args.out_dir) if args.out_dir else rdir / "figures"
    pr._style()
    written: List[Path] = []
    seeds = seed_summary(csv_dir)
    p = write_seed_csv(seeds, csv_dir)
    if p:
        print(f"[extra] wrote {p}")
    for fn in (lambda: plot_fusion(csv_dir, out_dir), lambda: plot_seeds(csv_dir, out_dir, seeds),
               lambda: plot_motion_bars(csv_dir, out_dir), lambda: plot_bootstrap(rdir, out_dir)):
        got = fn()
        if got:
            written += got
            print(f"[extra] wrote {got[0].stem}")
    print(f"[extra] {len(written)} files in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
