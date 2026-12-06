"""Object-level ADE / FDE from dense flow: hand-built tracks and the synthetic dataset."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from drift.metrics.motion import ObjectMotionMetric, latent_instance_map

IGN = 255.0
VOX = 0.8


def _build_gt_flow(inst_latent: np.ndarray) -> np.ndarray:
    """Re-implementation of tools/prepare_nuscenes.py::_build_flow on a latent instance stack."""
    T = inst_latent.shape[0]
    flow = np.full((T, 3) + inst_latent.shape[1:], IGN, dtype=np.float32)
    prev = {}
    for t in range(T):
        il = inst_latent[t]
        ids = [int(k) for k in np.unique(il) if k > 0]
        cur = {k: (np.argwhere(il == k) + 0.5).mean(axis=0) for k in ids}
        for k in ids:
            if k in prev:
                own = np.argwhere(il == k)
                off = prev[k][None] - (own + 0.5)
                # scalar t + index arrays around a slice: numpy puts the voxel axis first, (n, 3)
                flow[t, :, own[:, 0], own[:, 1], own[:, 2]] = off
        prev = cur
    return flow


def _scene(T=6, size=(16, 16, 4), ratio=2, step=1, partial=False):
    """Object 1: a 2x2x1 latent block moving `step` voxels in +x per frame.
    Object 2 (optional): a static block visible only from frame 2 on."""
    lat = np.zeros((T,) + size, dtype=np.int64)
    for t in range(T):
        x = 2 + step * t
        lat[t, x:x + 2, 3:5, 1] = 1
        if partial and t >= 2:
            lat[t, 10:12, 10:12, 1] = 2
    flow = _build_gt_flow(lat)
    full = torch.from_numpy(lat).repeat_interleave(ratio, 1).repeat_interleave(ratio, 2).repeat_interleave(ratio, 3)
    return torch.from_numpy(flow)[None], full[None]


def _boxes(T, speeds):
    frame = SimpleNamespace(track_id=torch.tensor(list(speeds)),
                            velocity=torch.tensor([[v, 0.0, 0.0] for v in speeds.values()]))
    return [[frame] * T]


def test_latent_instance_map_max_pools():
    full = torch.zeros(1, 4, 4, 2, dtype=torch.int16)
    full[0, 1, 1, 0] = 7
    out = latent_instance_map(full, 2)
    assert out.shape == (1, 2, 2, 1) and out[0, 0, 0, 0] == 7 and int(out.sum()) == 7


def test_perfect_flow_gives_zero_error():
    gt_flow, inst = _scene()
    pred = torch.where(gt_flow == IGN, torch.zeros_like(gt_flow), gt_flow)
    m = ObjectMotionMetric(num_frames=6)
    m.update(pred, gt_flow, inst)
    g = m.compute()["groups"]["all"]
    assert g["n_objects_full_track"] == 1
    assert g["ade"] == pytest.approx(0.0, abs=1e-9) and g["fde"] == pytest.approx(0.0, abs=1e-9)
    assert g["step_error"] == pytest.approx(0.0, abs=1e-9)


def test_zero_prediction_equals_zero_motion_baseline_by_hand():
    gt_flow, inst = _scene(step=1)
    m = ObjectMotionMetric(num_frames=6)
    m.update(torch.zeros_like(gt_flow), gt_flow, inst)
    g = m.compute()["groups"]["all"]
    # true trajectory after t steps is t voxels = 0.8 t metres; horizons t = 1..5
    expected = [VOX * t for t in range(1, 6)]
    assert g["displacement_error_per_horizon"] == pytest.approx(expected)
    assert g["ade"] == pytest.approx(sum(expected) / 5)
    assert g["fde"] == pytest.approx(4.0)
    assert g["ade_zero_motion"] == pytest.approx(g["ade"])
    assert g["step_error"] == pytest.approx(VOX)


def test_a_constant_offset_in_the_flow_field_is_not_motion():
    # Adding the same vector to every voxel's flow shifts the object's step by that vector:
    # a 1-voxel bias in x on every step accumulates to t voxels of trajectory error.
    gt_flow, inst = _scene()
    pred = torch.where(gt_flow == IGN, torch.zeros_like(gt_flow), gt_flow).clone()
    pred[:, :, 0] += 1.0
    m = ObjectMotionMetric(num_frames=6)
    m.update(pred, gt_flow, inst)
    g = m.compute()["groups"]["all"]
    assert g["step_error"] == pytest.approx(VOX)
    assert g["fde"] == pytest.approx(5 * VOX)


def test_partial_track_counts_in_steps_but_not_in_ade_and_split_by_speed():
    gt_flow, inst = _scene(partial=True)
    m = ObjectMotionMetric(num_frames=6, moving_speed=0.5)
    m.update(torch.zeros_like(gt_flow), gt_flow, inst, gt_boxes=_boxes(6, {1: 2.0, 2: 0.0}))
    r = m.compute()["groups"]
    assert r["all"]["n_objects_full_track"] == 1
    assert r["moving"]["n_objects_full_track"] == 1 and r["static"]["n_objects_full_track"] == 0
    assert r["static"]["ade"] is None
    # object 2 appears at frame 2 and has steps at t = 3, 4, 5 with zero true motion
    assert r["static"]["n_object_steps"] == 3
    assert r["static"]["step_error"] == pytest.approx(0.0, abs=1e-9)
    assert r["all"]["n_object_steps"] == 5 + 3


def test_matches_synthetic_dataset_flow_definition():
    from configs import get_config
    from drift.data.cam4docc_dataset import SyntheticOccDataset

    cfg = get_config("tiny")
    d, mc = cfg.data, cfg.model
    ds = SyntheticOccDataset(
        num_samples=4, T_p=mc.T_p, T_f=mc.T_f, T_o=mc.T_o, N_cam=mc.N_cam, H_img=d.H_img, W_img=d.W_img,
        num_classes=mc.num_classes, latent_size=mc.latent_size, occ_size=mc.occ_size,
        point_cloud_range=mc.point_cloud_range, in_channels=d.in_channels,
        num_points_range=d.num_points_range, num_boxes_range=(2, 3), modality_dropout_p=0.0, seed=3,
    )
    m = ObjectMotionMetric(num_frames=mc.T_o)
    for i in range(4):
        s = ds[i]
        gt = s["gt_flow"][None].float()
        pred = torch.where(gt == IGN, torch.zeros_like(gt), gt)
        m.update(pred, gt, s["gt_instance"][None])
    g = m.compute()["groups"]["all"]
    assert g["n_object_steps"] > 0
    assert g["step_error"] == pytest.approx(0.0, abs=1e-5)


def test_rejects_mismatched_shapes():
    m = ObjectMotionMetric(num_frames=6)
    with pytest.raises(ValueError):
        m.update(torch.zeros(1, 6, 3, 4, 4, 2), torch.zeros(1, 6, 3, 4, 4, 1), torch.zeros(1, 6, 8, 8, 4))
    with pytest.raises(ValueError):
        ObjectMotionMetric(num_frames=1)


def test_motion_cli_and_csv_export(tmp_path):
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]

    def load(name):
        spec = importlib.util.spec_from_file_location(f"_m_{name}", root / "tools" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    out = tmp_path / "motion_cam4docc_gmo.json"
    load("eval_motion").main(["--config", "tiny", "--random-init", "--device", "cpu", "--num-batches", "2",
                              "--log-interval", "0", "--json-out", str(out)])
    import json
    data = json.loads(out.read_text())
    assert data["num_batches"] == 2 and set(data["motion"]["groups"]) == {"all", "moving", "static"}
    to_csv = load("analysis_to_csv")
    assert to_csv.main(["--results-dir", str(tmp_path)]) == 0       # motion only, no analysis JSON
    rows = (tmp_path / "csv" / "analysis_motion.csv").read_text().splitlines()
    assert len(rows) == 1 + 3 * len(data["motion"]["horizons_s"])
    assert (tmp_path / "figures" / "fig_motion_displacement.png").exists()
