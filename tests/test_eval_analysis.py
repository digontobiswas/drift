"""tools/eval_analysis.py must agree with tools/eval.py wherever they measure the same thing."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from configs import get_config
from drift.data.collate import collate_fn
from drift.losses.occupancy import downsample_target
from drift.models.drift import DRIFT

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_t_{name}", ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tools():
    return _load("eval"), _load("eval_analysis")


def _tiny_setup(ev):
    cfg = get_config("tiny")
    cfg.train.device = "cpu"
    cfg.data.modality_dropout_p = 0.0
    torch.manual_seed(0)
    model = DRIFT(cfg.model, cfg.loss).eval()
    loader = DataLoader(ev.build_val_dataset(cfg), batch_size=1, shuffle=False, collate_fn=collate_fn)
    return cfg, model, loader


def test_full_resolution_matches_eval_py(tools):
    ev, an = tools
    cfg, model, loader = _tiny_setup(ev)
    m = cfg.model
    ref = ev.run_eval(model, loader, cfg, torch.device("cpu"), num_batches=3, log_interval=0)

    acc = an.AnalysisAccumulator(m.num_classes, m.T_o, m.occ_size, m.latent_size)
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= 3:
                break
            out = model(batch)
            acc.update(out["occ_logits"], batch["gt_occ"], out.get("log_var"))
    res = acc.compute()["iou"]["full"]
    assert res["present_per_class"] == pytest.approx(ref["iou"]["per_class_present"], abs=1e-6)
    assert res["future_pooled_per_class"] == pytest.approx(ref["iou"]["per_class_future"], abs=1e-6)


def test_perfect_latent_prediction_scores_one_on_training_target(tools):
    _, an = tools
    torch.manual_seed(0)
    C, T, occ, lat = 3, 2, (16, 16, 8), (4, 4, 2)
    gt = torch.zeros(1, T, *occ, dtype=torch.uint8)
    gt[:, :, 0:8, 0:8, 0:4] = 2                              # a solid object
    gt[:, :, 12, 12, 1] = 1                                 # one sparse static point
    gt[:, :, :, :, 6:] = 255                                # unobserved slab
    target = downsample_target(gt, ratio=4)
    safe = torch.where(target < C, target, torch.zeros_like(target))  # ignore blocks: any class
    logits = torch.nn.functional.one_hot(safe, C)
    logits = logits.permute(0, 1, 5, 2, 3, 4).float() * 20.0  # (B,T,C,x,y,z)

    acc = an.AnalysisAccumulator(C, T, occ, lat, score_bins=100)
    acc.update(logits, gt, log_var=None)
    r = acc.compute()
    assert r["iou"]["latent_train"]["present_per_class"] == pytest.approx([1.0, 1.0, 1.0], abs=1e-5)
    # The single static point fills only 1/64 of its block once upsampled, so full-resolution
    # GSO IoU collapses even for a perfect latent prediction -- the effect being tested for.
    assert r["iou"]["full"]["present_per_class"][1] < 0.1
    # A solid object survives the upsample apart from trilinear blur at its boundary.
    assert r["iou"]["full"]["present_per_class"][2] > 0.85
    assert "log_var" not in r["uncertainty"]
    # The ceiling is exactly what a perfect latent prediction scores at full resolution.
    assert r["iou"]["oracle_full"]["present_per_class"] == pytest.approx(r["iou"]["full"]["present_per_class"])
    som = r["score_mean_by_outcome"]
    assert sum(som["count"]) == int((target < C).sum())
    assert som["count"][2:] == [0, 0, 0]                     # no mistakes at all
    ct = torch.tensor(r["label_crosstab"]["counts"])
    assert int(ct.sum()) == gt.numel()
    assert int(ct[1, 1]) == T                               # the static point kept its label


def test_cli_smoke_writes_json(tools, tmp_path):
    _, an = tools
    out = tmp_path / "analysis.json"
    an.main(["--config", "tiny", "--random-init", "--device", "cpu", "--num-batches", "2",
             "--log-interval", "0", "--json-out", str(out)])
    data = json.loads(out.read_text())
    assert data["num_batches"] == 2
    assert len(data["iou"]["full"]["per_frame_miou"]) == get_config("tiny").model.T_o
    assert data["scoring"]["n_valid"] > 0
    assert "log_var" in data["uncertainty"]
    assert set(data["iou"]) >= {"full", "latent_train", "latent_any", "oracle_full"}
    assert "log_var" in data["score_mean_by_outcome"]


def test_csv_export_reads_analysis_json(tools, tmp_path):
    _, an = tools
    an.main(["--config", "tiny", "--random-init", "--device", "cpu", "--num-batches", "1",
             "--log-interval", "0", "--json-out", str(tmp_path / "analysis_cam4docc_gmo.json")])
    to_csv = _load("analysis_to_csv")
    assert to_csv.main(["--results-dir", str(tmp_path), "--no-figures"]) == 0
    for name in ("per_frame_iou", "resolution", "label_crosstab", "scoring", "uncertainty", "score_by_outcome"):
        text = (tmp_path / "csv" / f"analysis_{name}.csv").read_text().splitlines()
        assert len(text) > 1, name
    assert to_csv.main(["--results-dir", str(tmp_path / "empty")]) == 1
