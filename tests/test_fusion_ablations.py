"""The four planned training runs: without CMF, CMF without gates, and the seed study."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from configs import get_config
from drift.data.cam4docc_dataset import SyntheticOccDataset
from drift.data.collate import collate_fn
from drift.models.drift import DRIFT
from drift.models.encoders.cross_modal_fusion import CrossModalFusion

ROOT = Path(__file__).resolve().parents[1]


def test_ungated_cmf_is_plain_concat_fusion():
    torch.manual_seed(0)
    m = CrossModalFusion(channels=8, two_sided=True, aux_heads=False, gated=False).eval()
    assert not hasattr(m, "gate_l") and not hasattr(m, "gate_c")
    L, C = torch.randn(1, 2, 8, 4, 4, 2), torch.randn(1, 2, 8, 4, 4, 2)
    out, aux = m(L, C)
    f = m.fuse_conv(torch.cat([L.reshape(2, 8, 4, 4, 2), C.reshape(2, 8, 4, 4, 2)], dim=1))
    expected = (f + L.reshape(2, 8, 4, 4, 2) + C.reshape(2, 8, 4, 4, 2)).view(1, 2, 8, 4, 4, 2)
    assert torch.allclose(out, expected, atol=1e-6) and aux == {}


def _tiny(**fusion):
    cfg = get_config("tiny")
    cfg.model.cmli.lidar_drop_rate = 0.0
    cfg.model.cmli.cam_drop_rate = 0.0
    for k, v in fusion.items():
        setattr(cfg.model.fusion, k, v)
    m = cfg.model
    ds = SyntheticOccDataset(
        num_samples=1, T_p=m.T_p, T_f=m.T_f, T_o=m.T_o, N_cam=m.N_cam, H_img=cfg.data.H_img,
        W_img=cfg.data.W_img, num_classes=m.num_classes, latent_size=m.latent_size,
        occ_size=m.occ_size, point_cloud_range=m.point_cloud_range,
        num_points_range=cfg.data.num_points_range, num_boxes_range=(2, 4), modality_dropout_p=0.0, seed=0,
    )
    return DRIFT(cfg.model, cfg.loss).train(), collate_fn([ds[0]])


@pytest.mark.parametrize("fusion", [{"use_cmf": False}, {"cmf_gated": False}])
def test_variant_trains_with_no_dead_parameters(fusion):
    torch.manual_seed(0)
    model, batch = _tiny(**fusion)
    losses = model.loss(model(batch), batch)
    assert all(torch.isfinite(v) for v in losses.values())
    model.zero_grad()
    sum(losses.values()).backward()
    dead = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not dead, dead


def test_without_cmf_builds_no_cmf_or_adapters():
    full, _ = _tiny()
    no_cmf, batch = _tiny(use_cmf=False)
    assert no_cmf.cross_modal_fusion is None and no_cmf.lidar_adapter is None and no_cmf.cam_adapter is None
    n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert n(no_cmf) < n(full)
    assert "loss_aux_occ" not in no_cmf.loss(no_cmf(batch), batch)  # CMF's aux head is gone too


def test_presets(monkeypatch):
    monkeypatch.setenv("DRIFT_CKPT_DIR", "/ckpt")
    expect = {
        "no_cmf": dict(use_cmf=False, cmf_gated=True, seed=0, unc=True),
        "cmf_concat": dict(use_cmf=True, cmf_gated=False, seed=0, unc=True),
        "cam4docc_gmo_seed1": dict(use_cmf=True, cmf_gated=True, seed=1, unc=True),
        "cam4docc_gmo_seed2": dict(use_cmf=True, cmf_gated=True, seed=2, unc=True),
        "no_uncertainty_seed1": dict(use_cmf=True, cmf_gated=True, seed=1, unc=False),
        "no_uncertainty_seed2": dict(use_cmf=True, cmf_gated=True, seed=2, unc=False),
    }
    base = get_config("cam4docc_gmo")
    dirs = {base.train.ckpt_dir, get_config("no_uncertainty").train.ckpt_dir}
    for name, e in expect.items():
        cfg = get_config(name)
        assert cfg.name == name and cfg.train.ckpt_dir == f"/ckpt/{name}"
        assert (cfg.model.fusion.use_cmf, cfg.model.fusion.cmf_gated) == (e["use_cmf"], e["cmf_gated"])
        assert cfg.train.seed == e["seed"] and cfg.model.uncertainty.enabled == e["unc"]
        # identical budget to the main run: same schedule, same everything but the switch
        assert (cfg.train.epochs, cfg.train.lr, cfg.data.batch_size) == (base.train.epochs, base.train.lr, base.data.batch_size)
        assert cfg.train.ckpt_dir not in dirs  # never trains into another run's directory
        dirs.add(cfg.train.ckpt_dir)


def _configs(script: str):
    """Words of the bash array, read line by line so ')' inside a comment is ignored."""
    text = (ROOT / "slurm" / script).read_text()
    rows = []
    for line in text[text.index("CONFIGS=(") + len("CONFIGS=("):].splitlines():
        code = line.split("#")[0]
        rows.append(code.split(")")[0].split())
        if ")" in code:
            return rows
    raise AssertionError(f"unterminated CONFIGS in {script}")


def test_every_slurm_script_uses_the_same_array_indices():
    flat = lambda rows: [w for r in rows for w in r]  # noqa: E731
    ref = flat(_configs("03_ablations.slurm"))
    assert ref[7:] == ["no_cmf", "cmf_concat", "cam4docc_gmo_seed1", "cam4docc_gmo_seed2",
                       "no_uncertainty_seed1", "no_uncertainty_seed2"]
    for script in ("04_eval.slurm", "07_analysis.slurm", "08_motion.slurm"):
        assert flat(_configs(script)) == ref, script
