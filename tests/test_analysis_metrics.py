"""Hand-checked values for the evaluation-only analysis metrics."""

from __future__ import annotations

import math

import pytest
import torch

from drift.losses.occupancy import downsample_target
from drift.metrics.resolution import block_label_crosstab, pool_any_occupied
from drift.metrics.scoring import ProperScoringAccumulator
from drift.metrics.uncertainty_quality import ErrorDetectionHistogram


# ---------------------------------------------------------------- proper scoring rules
def _three_voxels():
    probs = torch.tensor(
        [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4], [0.5, 0.25, 0.25]], dtype=torch.float64
    )
    labels = torch.tensor([0, 1, 2, 255])  # last voxel is ignore
    return probs, labels


def test_brier_and_nll_by_hand():
    probs, labels = _three_voxels()
    acc = ProperScoringAccumulator(num_classes=3, num_bins=10)
    acc.update(probs, labels)
    out = acc.compute()
    assert out["n_valid"] == 3
    assert out["brier"] == pytest.approx((0.14 + 0.06 + 0.54) / 3)
    assert out["nll"] == pytest.approx(-(math.log(0.7) + math.log(0.8) + math.log(0.4)) / 3)
    assert out["nll_per_class"] == pytest.approx([-math.log(0.7), -math.log(0.8), -math.log(0.4)])


def test_classwise_ece_by_hand():
    probs, labels = _three_voxels()
    acc = ProperScoringAccumulator(num_classes=3, num_bins=10)
    acc.update(probs, labels)
    out = acc.compute()
    # class 0: p = .7 .1 .3, y=c 1 0 0, one voxel per bin -> (.3 + .1 + .3) / 3
    # class 1: p = .2 .8 .3, y=c 0 1 0 -> (.2 + .2 + .3) / 3
    # class 2: p = .1 .1 .4, y=c 0 0 1 -> bin .1 holds two voxels (gap .1, weight 2/3), bin .4 gap .6
    assert out["classwise_ece"] == pytest.approx([0.7 / 3, 0.7 / 3, 2 / 3 * 0.1 + 1 / 3 * 0.6])
    assert out["classwise_ece_mean_occupied"] == pytest.approx((0.7 / 3 + 0.2 / 3 + 0.2) / 2)


def test_scoring_pools_batches_like_one_batch():
    torch.manual_seed(0)
    probs = torch.softmax(torch.randn(1000, 3, dtype=torch.float64), dim=1)
    labels = torch.randint(0, 3, (1000,))
    whole = ProperScoringAccumulator(3)
    whole.update(probs, labels)
    split = ProperScoringAccumulator(3)
    split.update(probs[:317], labels[:317])
    split.update(probs[317:], labels[317:])
    a, b = whole.compute(), split.compute()
    for key in ("brier", "nll", "classwise_ece_mean"):
        assert a[key] == pytest.approx(b[key])


def test_scoring_chunking_matches_unchunked(monkeypatch):
    torch.manual_seed(1)
    probs = torch.softmax(torch.randn(500, 3, dtype=torch.float64), dim=1)
    labels = torch.randint(0, 3, (500,))
    ref = ProperScoringAccumulator(3)
    ref.update(probs, labels)
    monkeypatch.setattr(ProperScoringAccumulator, "_CHUNK", 7)
    chunked = ProperScoringAccumulator(3)
    chunked.update(probs, labels)
    assert chunked.compute()["brier"] == pytest.approx(ref.compute()["brier"])
    assert chunked.compute()["classwise_ece"] == pytest.approx(ref.compute()["classwise_ece"])


def test_perfect_prediction_scores_zero():
    labels = torch.tensor([0, 1, 2, 1])
    probs = torch.nn.functional.one_hot(labels, 3).double()
    acc = ProperScoringAccumulator(3)
    acc.update(probs, labels)
    out = acc.compute()
    assert out["brier"] == pytest.approx(0.0)
    assert out["nll"] == pytest.approx(0.0, abs=1e-9)
    assert out["classwise_ece"] == pytest.approx([0.0, 0.0, 0.0])


# ------------------------------------------------------------ uncertainty error detection
def test_auroc_perfect_inverted_and_uninformative():
    error = torch.tensor([True, True, False, False])
    good = ErrorDetectionHistogram(0.0, 1.0, num_bins=100)
    good.update(torch.tensor([0.9, 0.8, 0.1, 0.2]), error)
    assert good.compute()["auroc"] == pytest.approx(1.0)

    bad = ErrorDetectionHistogram(0.0, 1.0, num_bins=100)
    bad.update(torch.tensor([0.1, 0.2, 0.9, 0.8]), error)
    assert bad.compute()["auroc"] == pytest.approx(0.0)

    flat = ErrorDetectionHistogram(0.0, 1.0, num_bins=100)
    flat.update(torch.full((4,), 0.5), error)
    assert flat.compute()["auroc"] == pytest.approx(0.5)


def test_sparsification_perfect_ranking_matches_oracle():
    torch.manual_seed(0)
    n = 10_000
    error = torch.rand(n) < 0.2
    score = torch.where(error, 0.6 + 0.4 * torch.rand(n), 0.4 * torch.rand(n))
    h = ErrorDetectionHistogram(0.0, 1.0, num_bins=2000)
    h.update(score, error)
    out = h.compute()
    assert out["error_rate"] == pytest.approx(float(error.float().mean()))
    assert out["ause"] == pytest.approx(0.0, abs=1e-3)
    assert out["aurg"] > 0.05
    assert out["curve"][0] == pytest.approx(out["error_rate"])


def test_sparsification_random_score_tracks_random_line():
    torch.manual_seed(0)
    n = 200_000
    error = torch.rand(n) < 0.3
    h = ErrorDetectionHistogram(0.0, 1.0, num_bins=2000)
    h.update(torch.rand(n), error)
    out = h.compute()
    assert out["auroc"] == pytest.approx(0.5, abs=0.01)
    assert out["aurg"] == pytest.approx(0.0, abs=0.01)


def test_scores_outside_range_are_clamped_and_nan_counted_uncertain():
    h = ErrorDetectionHistogram(0.0, 1.0, num_bins=10)
    h.update(torch.tensor([-5.0, 5.0, float("nan")]), torch.tensor([False, True, True]))
    out = h.compute()
    assert out["n"] == 3 and out["n_error"] == 2
    assert out["auroc"] == pytest.approx(1.0)


# --------------------------------------------------------------- resolution test helpers
def _grid():
    """(1, 4, 4, 4) labels, ratio 2 -> 8 blocks, each built to test one rule."""
    t = torch.zeros(1, 4, 4, 4, dtype=torch.uint8)
    t[0, 0, 0, 0] = 1                 # block (0,0,0): one GSO voxel among free
    t[0, 2, 0, 0] = 1                 # block (1,0,0): GSO and GMO voxels
    t[0, 3, 1, 1] = 2
    t[0, 0:2, 2:4, 0:2] = 255         # block (0,1,0): all ignore
    t[0, 2:4, 2:4, 0:2] = 255         # block (1,1,0): ignore plus one free voxel
    t[0, 2, 2, 0] = 0
    return t


def test_pool_any_occupied_rules():
    out = pool_any_occupied(_grid(), ratio=2, num_classes=3)
    assert out.shape == (1, 2, 2, 2) and out.dtype == torch.int64
    assert out[0, 0, 0, 0] == 1      # a single surface point keeps the block static-occupied
    assert out[0, 1, 0, 0] == 2      # GMO takes precedence over GSO by default
    assert out[0, 0, 1, 0] == 255
    assert out[0, 1, 1, 0] == 0
    assert out[0, 0, 0, 1] == 0      # untouched free blocks stay free


def test_pool_any_occupied_custom_priority():
    out = pool_any_occupied(_grid(), ratio=2, num_classes=3, priority=[1, 2])
    assert out[0, 1, 0, 0] == 1


def test_crosstab_counts_every_voxel_once():
    t = _grid()
    lat = downsample_target(t, ratio=2)
    ct = block_label_crosstab(t, lat, ratio=2, num_classes=3)
    assert ct.shape == (4, 4)
    assert int(ct.sum()) == t.numel()
    # the lone GSO voxel of block (0,0,0): downsample_target gives that block GSO
    assert lat[0, 0, 0, 0] == 1
    assert int(ct[1].sum()) == int((t == 1).sum())
    assert int(ct[3].sum()) == int((t == 255).sum())


def test_resolution_helpers_reject_bad_shapes():
    with pytest.raises(ValueError):
        pool_any_occupied(torch.zeros(1, 5, 4, 4, dtype=torch.long), ratio=2, num_classes=3)
    with pytest.raises(ValueError):
        block_label_crosstab(torch.zeros(1, 4, 4, 4, dtype=torch.long),
                             torch.zeros(1, 2, 2, 1, dtype=torch.long), ratio=2, num_classes=3)
