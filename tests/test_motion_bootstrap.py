"""Paired cluster bootstrap for ADE/FDE (tools/motion_bootstrap.py) and the per-object records."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_b_{name}", ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bs():
    return _load("motion_bootstrap")


def _objects(n_samples=200, per_sample=5, shift=0.0, noise=0.0, seed=0, order=None):
    rng = np.random.default_rng(seed)
    sid = np.repeat(np.arange(n_samples), per_sample)
    tid = np.tile(np.arange(1, per_sample + 1), n_samples)
    base = np.linspace(1.0, 3.0, 5)[None] * (1 + (sid % 7)[:, None] * 0.1)  # shared by both models
    err = base + shift + noise * rng.standard_normal(base.shape)
    moving = (tid % 2).astype(np.int8)
    d = {"sample_index": sid, "track_id": tid, "moving": moving, "disp_err": err}
    if order is not None:
        d = {k: v[order] for k, v in d.items()}
    return d


def test_clear_improvement_has_an_interval_excluding_zero(bs):
    a = _objects(shift=-0.2, noise=0.05, seed=1)
    b = _objects(shift=0.0, noise=0.05, seed=2)
    res = bs.run(bs.match(a, b), bs.block_clusters(a["sample_index"], 10), n_boot=2000, seed=0)
    r = res["all"]["ADE"]
    assert r["diff"] == pytest.approx(-0.2, abs=0.02)
    assert r["ci_excludes_zero"] and r["diff_ci95"][1] < 0
    assert r["share_a_better"] > 0.9


def test_identical_models_give_an_interval_around_zero(bs):
    a = _objects(noise=0.3, seed=1)
    b = _objects(noise=0.3, seed=2)
    r = bs.run(bs.match(a, b), bs.block_clusters(a["sample_index"], 10), n_boot=2000, seed=0)["all"]["FDE"]
    lo, hi = r["diff_ci95"]
    assert lo < 0 < hi and not r["ci_excludes_zero"]


def test_matching_is_by_object_not_by_row_order(bs):
    a = _objects(shift=-0.1, seed=1)
    perm = np.random.default_rng(5).permutation(a["sample_index"].size)
    b = _objects(seed=1, order=perm)                      # same objects, shuffled rows
    m = bs.match(a, b)
    assert np.allclose(m["err_a"] - m["err_b"], -0.1)


def test_groups_and_cluster_bootstrap_is_wider_than_object_bootstrap(bs):
    # Errors that move together within a cluster: resampling objects understates the spread.
    rng = np.random.default_rng(0)
    a, b = _objects(), _objects()
    cluster_effect = rng.standard_normal(200)[a["sample_index"] // 10]
    a["disp_err"] = a["disp_err"] + cluster_effect[:, None]
    m = bs.match(a, b)
    wide = bs.paired_bootstrap(m["err_a"].mean(1), m["err_b"].mean(1), a["sample_index"] // 10, 2000)
    narrow = bs.paired_bootstrap(m["err_a"].mean(1), m["err_b"].mean(1), np.arange(a["sample_index"].size), 2000)
    width = lambda r: r["diff_ci95"][1] - r["diff_ci95"][0]  # noqa: E731
    assert width(wide) > 2 * width(narrow)
    res = bs.run(m, a["sample_index"] // 10, 500, 0)
    assert set(res) == {"all", "moving", "static"}
    assert res["moving"]["ADE"]["n_objects"] + res["static"]["ADE"]["n_objects"] == res["all"]["ADE"]["n_objects"]


def test_scene_clusters_from_nuscenes_metadata(bs, tmp_path):
    ann = [{"sample_token": f"s{i}"} for i in range(6)]
    meta = [{"token": f"s{i}", "scene_token": "A" if i < 4 else "B"} for i in range(6)]
    (tmp_path / "ann.json").write_text(json.dumps(ann))
    (tmp_path / "sample.json").write_text(json.dumps(meta))
    cl = bs.scene_clusters(np.array([0, 3, 4, 5, 1]), tmp_path / "ann.json", tmp_path / "sample.json")
    assert cl.tolist() == [0, 0, 1, 1, 0]


def test_metric_records_match_its_own_aggregates():
    from drift.metrics.motion import ObjectMotionMetric
    from tests.test_motion_metric import _boxes, _scene

    gt_flow, inst = _scene(partial=True)
    m = ObjectMotionMetric(num_frames=6)
    for _ in range(3):  # three "samples" -> sample indices 0, 1, 2
        m.update(torch.zeros_like(gt_flow), gt_flow, inst, gt_boxes=_boxes(6, {1: 2.0, 2: 0.0}))
    rec = m.object_records()
    g = m.compute()["groups"]["all"]
    assert rec["sample_index"].tolist() == [0, 1, 2]       # only the full track of object 1
    assert rec["moving"].tolist() == [1, 1, 1]
    assert rec["disp_err"].mean() == pytest.approx(g["ade"])
    assert rec["disp_err"][:, -1].mean() == pytest.approx(g["fde"])


def test_cli_end_to_end(bs, tmp_path):
    em = _load("eval_motion")
    for cfg, seed in (("cam4docc_gmo", "0"), ("no_instance_path", "1")):
        em.main(["--config", "tiny", "--random-init", "--device", "cpu", "--num-batches", "3", "--seed", seed,
                 "--log-interval", "0", "--json-out", str(tmp_path / f"motion_{cfg}.json"),
                 "--objects-out", str(tmp_path / f"motion_{cfg}_objects.npz")])
    assert bs.main(["--results-dir", str(tmp_path), "--a", "cam4docc_gmo", "--b", "no_instance_path",
                    "--n-boot", "200", "--block", "1"]) == 0
    out = json.loads((tmp_path / "bootstrap_cam4docc_gmo_vs_no_instance_path.json").read_text())
    assert out["results"]["all"]["ADE"]["n_objects"] > 0
    assert bs.main(["--results-dir", str(tmp_path), "--a", "missing", "--b", "no_instance_path"]) == 1
