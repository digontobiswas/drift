"""Output frame 0 is the present keyframe on the real data (drift/utils/horizons.py)."""

from drift.utils.horizons import frame_label, frame_time_s


def test_frame_times_and_labels():
    assert [frame_time_s(t) for t in range(6)] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    assert frame_label(0) == "now" and frame_label(5) == "+2.5s"


def test_motion_and_analysis_use_the_same_clock():
    import torch
    from drift.metrics.motion import ObjectMotionMetric

    m = ObjectMotionMetric(num_frames=6)
    assert m.compute()["horizons_s"] == [0.5, 1.0, 1.5, 2.0, 2.5]
    assert list(m.object_records()["horizons_s"]) == [0.5, 1.0, 1.5, 2.0, 2.5]
    del torch
