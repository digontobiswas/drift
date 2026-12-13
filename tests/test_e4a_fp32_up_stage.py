"""The no_cmf fix: E4A decoder up-stages in fp32 change precision only, never the function."""

from __future__ import annotations

import torch

from configs import get_config
from drift.models.drift import DRIFT
from drift.models.e4a import EfficientAggregation4D


def _e4a():
    torch.manual_seed(0)
    return EfficientAggregation4D(in_channels=8, embed_dims=8, downsample_layers=2, timesteps=2).eval()


def test_same_function_in_fp32():
    m = _e4a()
    x = torch.randn(1, 2, 8, 8, 8, 4)
    ref = m(x)
    m.fp32_up_stage = True
    assert torch.allclose(m(x), ref, atol=1e-6)


def test_reduce_runs_in_fp32_under_autocast_and_dtype_is_restored():
    m = _e4a()
    m.fp32_up_stage = True
    seen = []
    m.up_reduce[0].register_forward_hook(lambda mod, inp, out: seen.append(out.dtype))
    fuse_out = []
    m.up_fuse[0].register_forward_hook(lambda mod, inp, out: fuse_out.append(out.dtype))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        m(torch.randn(1, 2, 8, 8, 8, 4))
    assert seen == [torch.float32] and fuse_out == [torch.float32]

    m.fp32_up_stage = False
    seen.clear()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        m(torch.randn(1, 2, 8, 8, 8, 4))
    assert seen == [torch.bfloat16]  # default path unchanged


def test_only_no_cmf_turns_it_on_and_it_reaches_both_e4a_blocks():
    assert get_config("no_cmf").model.e4a_fp32_up_stage is True
    for name in ("cam4docc_gmo", "cmf_concat", "no_uncertainty", "no_uncertainty_seed1"):
        assert get_config(name).model.e4a_fp32_up_stage is False, name

    cfg = get_config("tiny")
    cfg.model.e4a_fp32_up_stage = True
    model = DRIFT(cfg.model, cfg.loss)
    flags = {n: m.fp32_up_stage for n, m in model.named_modules() if isinstance(m, EfficientAggregation4D)}
    assert len(flags) >= 2 and all(flags.values()), flags
    plain = DRIFT(get_config("tiny").model, get_config("tiny").loss)
    assert not any(m.fp32_up_stage for m in plain.modules() if isinstance(m, EfficientAggregation4D))
    # no new parameters: checkpoints of either kind load into the other
    assert model.state_dict().keys() == plain.state_dict().keys()
