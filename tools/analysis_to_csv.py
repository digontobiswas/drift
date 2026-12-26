#!/usr/bin/env python
"""Turn ``analysis_<config>.json`` files (from ``tools/eval_analysis.py``) into CSVs and figures.

    python tools/analysis_to_csv.py --results-dir $DRIFT_RESULTS_DIR

Writes into ``<results-dir>/csv``:

    analysis_per_frame_iou.csv    config x resolution x horizon x class (each frame on its own)
    analysis_resolution.csv       present / future-pooled IoU per class at each resolution
    analysis_label_crosstab.csv   full-resolution label vs its block's training label
    analysis_scoring.csv          Brier, NLL (overall and per GT class), class-wise ECE
    analysis_uncertainty.csv      AUROC / AUSE / AURG per uncertainty score and region
    analysis_score_by_outcome.csv mean uncertainty score per prediction outcome
    analysis_motion.csv           ADE / FDE per horizon, from motion_<config>.json (eval_motion.py)

and into ``<results-dir>/figures`` (PNG + PDF): ``fig_per_frame_iou``, ``fig_resolution_test``,
``fig_sparsification`` and ``fig_motion_displacement``. Missing configs are skipped, so a partial set still produces output.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

GMO_CLASS_NAMES = ["free", "GSO", "GMO"]


def frame_times(n: int) -> List[float]:
    """Seconds of output frames 0..n-1. Recomputed here rather than read from the JSON, so
    results written before the horizon labels were corrected (frame 0 = present keyframe, see
    drift/utils/horizons.py) are exported with the right times without re-running anything."""
    from drift.utils.horizons import frame_time_s

    return [frame_time_s(t) for t in range(n)]
RESOLUTIONS = ("full", "latent_train", "latent_any", "oracle_full")
RESOLUTION_LABEL = {
    "full": "full res. (official)",
    "latent_train": "latent vs training target",
    "latent_any": "latent vs any-occupied",
    "oracle_full": "perfect latent, full res. (ceiling)",
}


def class_names(data: Dict[str, Any]) -> List[str]:
    """Readable class names: free/GSO/GMO for the 3-class GMO preset, else as stored."""
    names = data.get("class_names") or []
    return list(GMO_CLASS_NAMES) if len(names) == 3 else list(names)


def load_all(rdir: Path, configs: Sequence[str], prefix: str = "analysis") -> Dict[str, Dict[str, Any]]:
    """Read every ``<prefix>_<config>.json`` that exists, in ``configs`` order."""
    found: Dict[str, Dict[str, Any]] = {}
    for name in configs:
        path = rdir / f"{prefix}_{name}.json"
        if path.exists():
            with open(path) as f:
                found[name] = json.load(f)
    for path in sorted(rdir.glob(f"{prefix}_*.json")):  # anything not in the known list
        name = path.stem[len(prefix) + 1:]
        if name not in found:
            with open(path) as f:
                found[name] = json.load(f)
    return found


def per_frame_rows(all_data: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for cfg, d in all_data.items():
        names = class_names(d)
        for res in (r for r in RESOLUTIONS if r in d["iou"]):  # older JSONs lack oracle_full
            block = d["iou"][res]
            for t, h in enumerate(frame_times(len(block["per_frame_miou"]))):
                for c, v in enumerate(block["per_frame_per_class"][t]):
                    rows.append({"config": cfg, "resolution": res, "horizon_s": h,
                                 "class_index": c, "class_name": names[c], "iou": v})
                rows.append({"config": cfg, "resolution": res, "horizon_s": h,
                             "class_index": "", "class_name": "mIoU (occupied)",
                             "iou": block["per_frame_miou"][t]})
    return rows


def resolution_rows(all_data: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for cfg, d in all_data.items():
        names = class_names(d)
        for res in (r for r in RESOLUTIONS if r in d["iou"]):  # older JSONs lack oracle_full
            block = d["iou"][res]
            for bucket, key, miou in (("present", "present_per_class", "present_miou"),
                                      ("future_pooled", "future_pooled_per_class", "future_pooled_miou")):
                row: Dict[str, Any] = {"config": cfg, "resolution": res, "bucket": bucket}
                for c, v in enumerate(block[key]):
                    row[f"iou_{names[c]}"] = v
                row["miou_occupied"] = block[miou]
                rows.append(row)
    return rows


def crosstab_rows(all_data: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Ground truth is the same for every config, so one config's table is enough."""
    if not all_data:
        return []
    cfg, d = next(iter(all_data.items()))
    names = class_names(d) + ["ignore"]
    counts = d["label_crosstab"]["counts"]
    rows = []
    for i, row in enumerate(counts):
        total = sum(row)
        out: Dict[str, Any] = {"source_config": cfg, "full_res_label": names[i], "n_voxels": total}
        for j, v in enumerate(row):
            out[f"block_{names[j]}"] = v
        for j, v in enumerate(row):
            out[f"frac_block_{names[j]}"] = (v / total) if total else ""
        rows.append(out)
    return rows


def scoring_rows(all_data: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for cfg, d in all_data.items():
        s, names = d["scoring"], class_names(d)
        row: Dict[str, Any] = {"config": cfg, "n_valid": s["n_valid"], "brier": s["brier"], "nll": s["nll"]}
        for c, v in enumerate(s["nll_per_class"]):
            row[f"nll_gt_{names[c]}"] = v
        for c, v in enumerate(s["classwise_ece"]):
            row[f"classwise_ece_{names[c]}"] = v
        row["classwise_ece_mean_occupied"] = s["classwise_ece_mean_occupied"]
        rows.append(row)
    return rows


def outcome_rows(all_data: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for cfg, d in all_data.items():
        som = d.get("score_mean_by_outcome")
        if not som:
            continue
        for i, outcome in enumerate(som["outcomes"]):
            row: Dict[str, Any] = {"config": cfg, "outcome": outcome, "n_voxels": som["count"][i]}
            for score in ("log_var", "entropy", "one_minus_maxprob"):
                if score in som:
                    row[f"mean_{score}"] = som[score][i]
            rows.append(row)
    return rows


def uncertainty_rows(all_data: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for cfg, d in all_data.items():
        for score, regions in d["uncertainty"].items():
            for region, u in regions.items():
                rows.append({"config": cfg, "score": score, "region": region, "n_voxels": u["n"],
                             "error_rate": u["error_rate"], "auroc": u["auroc"],
                             "ause": u["ause"], "aurg": u["aurg"]})
    return rows


def motion_rows(motion: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per config x object group x horizon, plus the pooled ADE / FDE on every row."""
    rows = []
    for cfg, d in motion.items():
        m = d["motion"]
        for group, g in m["groups"].items():
            for i, h in enumerate(frame_times(len(m["horizons_s"]) + 1)[1:]):
                rows.append({
                    "config": cfg, "group": group, "horizon_s": h,
                    "n_objects_full_track": g["n_objects_full_track"],
                    "displacement_error_m": g["displacement_error_per_horizon"][i],
                    "displacement_error_zero_motion_m": g["displacement_error_per_horizon_zero_motion"][i],
                    "step_error_m": g["step_error_per_step"][i],
                    "ade_m": g["ade"], "fde_m": g["fde"],
                    "ade_zero_motion_m": g["ade_zero_motion"], "fde_zero_motion_m": g["fde_zero_motion"],
                    "step_error_pooled_m": g["step_error"], "n_object_steps": g["n_object_steps"],
                })
    return rows


def make_motion_figure(motion: Dict[str, Dict[str, Any]], out_dir: Path) -> List[Path]:
    """Displacement error against horizon for moving objects, every config plus zero motion."""
    from tools import plot_results as pr

    pr._style()
    plt = pr.plt
    order = [c for c in pr.CONFIG_ORDER if c in motion] + [c for c in motion if c not in pr.CONFIG_ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=False)
    for ax, group in zip(axes, ("moving", "static")):
        zero_drawn = False
        for cfg in order:
            m = motion[cfg]["motion"]
            g = m["groups"][group]
            if not g["n_objects_full_track"]:
                continue
            steps_s = frame_times(len(m["horizons_s"]) + 1)[1:]
            ax.plot(steps_s, g["displacement_error_per_horizon"], marker="o", ms=3, lw=1.4,
                    color=pr._colour_for(cfg), label=pr._label_for(cfg))
            if not zero_drawn:
                ax.plot(steps_s, g["displacement_error_per_horizon_zero_motion"], ls="--",
                        color=pr.INK_MUTED, lw=1.0, label="zero motion")
                zero_drawn = True
        ax.set_title(f"{group} objects: displacement error")
        ax.set_xlabel("time after present (s)")
        ax.set_ylabel("error (m)")
        ax.grid(True, axis="y")
    axes[0].legend(fontsize=7)
    paths = pr._save(fig, out_dir, "fig_motion_displacement")
    plt.close(fig)
    return paths


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for r in rows:
        fields.extend(k for k in r if k not in fields)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


# ------------------------------------------------------------------------------- figures
def make_figures(all_data: Dict[str, Dict[str, Any]], out_dir: Path) -> List[Path]:
    """Draw the three analysis figures; returns the paths written."""
    from tools import plot_results as pr  # matplotlib, palette and style live there

    pr._style()
    plt = pr.plt
    written: List[Path] = []
    if not all_data:
        return written
    order = [c for c in pr.CONFIG_ORDER if c in all_data] + [c for c in all_data if c not in pr.CONFIG_ORDER]

    # 1. Per-frame IoU against horizon, one panel per occupied class.
    first = all_data[order[0]]
    names = class_names(first)
    occ_classes = list(range(1, len(names)))
    fig, axes = plt.subplots(1, len(occ_classes), figsize=(3.4 * len(occ_classes), 2.8), squeeze=False)
    for ax, c in zip(axes[0], occ_classes):
        for cfg in order:
            d = all_data[cfg]
            ys = [100 * f[c] for f in d["iou"]["full"]["per_frame_per_class"]]
            ax.plot(frame_times(len(ys)), ys, marker="o", ms=3, lw=1.4, color=pr._colour_for(cfg), label=pr._label_for(cfg))
        ax.set_title(f"{names[c]} IoU per horizon (each frame on its own)")
        ax.set_xlabel("time after present (s)")
        ax.set_ylabel("IoU (%)")
        ax.grid(True, axis="y")
    axes[0][-1].legend(loc="upper right", ncol=1)
    written += pr._save(fig, out_dir, "fig_per_frame_iou")
    plt.close(fig)

    # 2. Resolution test for the first config (the full model when present).
    d = all_data[order[0]]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    present_res = [r for r in RESOLUTIONS if r in d["iou"]]
    top = max(100 * d["iou"][res][key][c] for res in present_res
              for key in ("present_per_class", "future_pooled_per_class") for c in occ_classes)
    axes[0].set_ylim(0, max(top, 1e-3) * 1.2)  # room for the value labels under the title
    for ax, (bucket, key) in zip(axes, (("present frame (t=0)", "present_per_class"),
                                        ("future pooled", "future_pooled_per_class"))):
        width = 0.8 / len(present_res)
        for k, res in enumerate(present_res):
            vals = [100 * d["iou"][res][key][c] for c in occ_classes]
            xs = [i + (k - (len(present_res) - 1) / 2) * width for i in range(len(occ_classes))]
            bars = ax.bar(xs, vals, width=width, color=pr.PALETTE[k], label=RESOLUTION_LABEL[res])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=7, color=pr.INK)
        ax.set_xticks(range(len(occ_classes)), [names[c] for c in occ_classes])
        ax.set_title(f"{pr._label_for(order[0])}: {bucket}")
        ax.grid(True, axis="y")
    axes[0].set_ylabel("IoU (%)")
    axes[1].legend(loc="upper left")
    written += pr._save(fig, out_dir, "fig_resolution_test")
    plt.close(fig)

    # 3. Sparsification on the occupied region: every score of every config, plus oracle.
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    oracle_drawn = False
    styles = {"log_var": "-", "entropy": "--", "one_minus_maxprob": ":"}
    for cfg in order:
        for score, regions in all_data[cfg]["uncertainty"].items():
            u = regions.get("occupied") or {}
            if not u.get("n"):
                continue
            if score == "one_minus_maxprob":
                continue  # visually indistinguishable from entropy; kept in the CSV
            ax.plot([100 * f for f in u["fractions"]], [100 * e for e in u["curve"]],
                    ls=styles[score], lw=1.3, color=pr._colour_for(cfg),
                    label=f"{pr._label_for(cfg)}: {'uncertainty head' if score == 'log_var' else score}")
            if not oracle_drawn and cfg == order[0]:
                ax.plot([100 * f for f in u["fractions"]], [100 * e for e in u["oracle"]],
                        color=pr.INK_MUTED, lw=1.0, label="oracle")
                oracle_drawn = True
    ax.set_xlabel("most-uncertain voxels removed (%)")
    ax.set_ylabel("error rate of the rest (%)")
    ax.set_title("Sparsification, occupied region (latent)")
    ax.grid(True, axis="y")
    ax.legend(fontsize=6.5)
    written += pr._save(fig, out_dir, "fig_sparsification")
    plt.close(fig)
    return written


def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results-dir", required=True)
    p.add_argument("--out-dir", default=None, help="CSV directory (default <results-dir>/csv)")
    p.add_argument("--fig-dir", default=None, help="Figure directory (default <results-dir>/figures)")
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args(argv)

    rdir = Path(args.results_dir)
    from tools.plot_results import ALL_CONFIGS, is_seed_run

    # CSVs carry every run, seed re-runs included (tools/plot_extra.py summarises those);
    # the figures here compare components, so they leave the seed re-runs out.
    all_data = load_all(rdir, ALL_CONFIGS)
    motion = load_all(rdir, ALL_CONFIGS, prefix="motion")

    def no_seeds(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not is_seed_run(k)}

    if not all_data and not motion:
        print(f"[analysis-csv] no analysis_*.json or motion_*.json in {rdir}", file=sys.stderr)
        return 1
    out = Path(args.out_dir) if args.out_dir else rdir / "csv"
    fig_dir = Path(args.fig_dir) if args.fig_dir else rdir / "figures"
    if motion:
        write_csv(out / "analysis_motion.csv", motion_rows(motion))
        print(f"[analysis-csv] motion configs: {', '.join(motion)} -> analysis_motion.csv")
        if not args.no_figures:
            make_motion_figure(no_seeds(motion), fig_dir)
    if not all_data:
        return 0
    tables = {
        "analysis_per_frame_iou.csv": per_frame_rows(all_data),
        "analysis_resolution.csv": resolution_rows(all_data),
        "analysis_label_crosstab.csv": crosstab_rows(all_data),
        "analysis_scoring.csv": scoring_rows(all_data),
        "analysis_uncertainty.csv": uncertainty_rows(all_data),
        "analysis_score_by_outcome.csv": outcome_rows(all_data),
    }
    for name, rows in tables.items():
        write_csv(out / name, rows)
    print(f"[analysis-csv] configs: {', '.join(all_data)}")
    print(f"[analysis-csv] wrote {len(tables)} CSVs to {out}")
    if not args.no_figures:
        figs = make_figures(no_seeds(all_data), fig_dir)
        print(f"[analysis-csv] wrote {len(figs)} figure files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
