"""The qualitative tools are only useful for comparison if every panel is drawn the same way.

These pin the properties a hand-made comparison figure relies on: a cell lands on the same
pixel in every raster, the overlay geometry agrees with the raster orientation, colour ranges
are fixed rather than fitted, the 3D framing does not depend on the content, the drawn
trajectories are the ones the ADE/FDE metric scores, and drives are never spliced together.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch

from drift.vis.bev import (
    BevGeometry, class_bev, colorize_classes, colorize_scalar, error_bev, orient, upscale,
)
from drift.vis.cameras import surround, to_uint8
from drift.vis.media import hstack, write_gif
from drift.vis.palette import CLASS_RGB, ERROR_RGB
from drift.vis.trajectories import object_tracks
from drift.vis.voxel3d import CAMERAS, Camera3D, downsample_classes, render_voxels

PCR = (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0)


class TestOrientation:
    def test_forward_is_up_and_right_is_right(self) -> None:
        g = np.zeros((8, 8), dtype=np.uint8)
        g[7, 4] = 1   # far right (x max)
        g[2, 7] = 2   # far forward (y max)
        img = orient(g)
        assert img[3, 7] == 1          # right column
        assert img[0, 2] == 2          # top row

    def test_geometry_points_at_the_cell_the_raster_draws(self) -> None:
        geom = BevGeometry(PCR, (512, 512), scale=2)
        g = np.zeros((512, 512), dtype=np.uint8)
        ix, iy = 300, 100
        g[ix, iy] = 2
        img = colorize_classes(g, 3, scale=2)
        x = PCR[0] + (ix + 0.5) * 0.2
        y = PCR[1] + (iy + 0.5) * 0.2
        col, row = geom.to_px(np.array([x, y]))
        assert tuple(img[int(row), int(col)]) == CLASS_RGB[2]

    def test_full_and_latent_rasters_share_pixels(self) -> None:
        full = BevGeometry(PCR, (512, 512), 2)
        lat = BevGeometry(PCR, (128, 128), 8)
        assert full.size_px == lat.size_px
        pt = np.array([12.3, -7.7])
        assert np.allclose(full.to_px(pt), lat.to_px(pt))


class TestRasters:
    def test_movable_wins_the_column(self) -> None:
        occ = np.zeros((2, 2, 4), dtype=np.uint8)
        occ[0, 0, 0] = 2
        occ[0, 0, 3] = 1
        assert class_bev(occ)[0, 0] == 2

    def test_error_categories(self) -> None:
        gt = np.array([[0, 1], [2, 2]])
        pr = np.array([[1, 0], [2, 1]])
        assert error_bev(gt, pr).tolist() == [[2, 1], [0, 3]]

    def test_scalar_range_is_fixed_not_fitted(self) -> None:
        """The same value must get the same colour whatever else is in the map."""
        a = colorize_scalar(np.array([[0.5, 0.0]]), 0.0, 1.0)
        b = colorize_scalar(np.array([[0.5, 0.9]]), 0.0, 1.0)
        pix_a = a[orient(np.array([[1, 0]]))[...] == 1]
        pix_b = b[orient(np.array([[1, 0]]))[...] == 1]
        assert np.array_equal(pix_a, pix_b)

    def test_upscale_is_nearest(self) -> None:
        img = np.arange(4, dtype=np.uint8).reshape(2, 2, 1).repeat(3, axis=2)
        up = upscale(img, 3)
        assert up.shape == (6, 6, 3) and set(np.unique(up)) == {0, 1, 2, 3}

    def test_error_palette_never_reuses_a_class_colour(self) -> None:
        assert not set(ERROR_RGB[1:]) & set(CLASS_RGB[1:])


class TestCameras:
    def test_imagenet_normalization_is_undone(self) -> None:
        rgb = np.linspace(0.05, 0.95, 12, dtype=np.float32).reshape(1, 3, 4).repeat(3, axis=0)
        mean = np.array([0.485, 0.456, 0.406])[:, None, None]
        std = np.array([0.229, 0.224, 0.225])[:, None, None]
        out = to_uint8(((rgb - mean) / std).astype(np.float32))
        expect = np.transpose(rgb, (1, 2, 0)) * 255
        assert np.all(np.abs(out.astype(float) - expect) <= 1.0)

    def test_surround_layout(self) -> None:
        views = [np.full((10, 20, 3), k, dtype=np.uint8) for k in range(6)]
        s = surround(views, gap=0)
        assert s.shape == (20, 60, 3)
        assert s[0, 25, 0] == 0 and s[0, 5, 0] == 5   # front centre, front-left left
        assert s[15, 25, 0] == 3                      # back centre


class TestVoxels:
    def test_framing_does_not_depend_on_content(self) -> None:
        cam = Camera3D(size_px=(120, 200))
        empty = render_voxels(np.zeros((64, 64, 8), np.uint8), PCR, downsample=1, camera=cam,
                              draw_ego=False)
        full = np.zeros((64, 64, 8), np.uint8)
        full[40:44, 40:44, 2:4] = 2
        busy = render_voxels(full, PCR, downsample=1, camera=cam, draw_ego=False)
        assert empty.shape == busy.shape == (120, 200, 3)
        diff = np.any(empty != busy, axis=2)
        assert 0 < diff.mean() < 0.2   # only the object's pixels changed

    def test_downsample_keeps_the_higher_class(self) -> None:
        g = np.zeros((2, 2, 2), np.uint8)
        g[0, 0, 0], g[1, 1, 1] = 1, 2
        assert downsample_classes(g, 2)[0, 0, 0] == 2

    def test_named_cameras_render(self) -> None:
        for cam in CAMERAS.values():
            small = Camera3D(cam.eye, cam.target, (60, 100))
            assert render_voxels(np.zeros((8, 8, 4), np.uint8), PCR, downsample=1,
                                 camera=small).shape == (60, 100, 3)


class TestTracks:
    def _scene(self):
        """One 4x4x4-voxel object (latent 1 voxel) moving +1 latent voxel in x per step."""
        T, lat, r = 4, (8, 8, 2), 4
        inst = torch.zeros(T, 32, 32, 8, dtype=torch.int16)
        flow = torch.full((T, 3, *lat), 255.0)
        for t in range(T):
            x = 2 + t
            inst[t, x * r:(x + 1) * r, 3 * r:4 * r, 0:r] = 7
            if t:
                flow[t, :, x, 3, 0] = torch.tensor([-1.0, 0.0, 0.0])  # centroid offset back
        return inst, flow

    def test_true_track_follows_the_object(self) -> None:
        inst, flow = self._scene()
        pcr = (0.0, 0.0, 0.0, 6.4, 6.4, 1.6)   # 0.8 m latent voxels
        tr = object_tracks(flow, flow, inst, pcr)
        assert len(tr) == 1
        steps = np.diff(tr[0].true_xy, axis=0)
        assert np.allclose(steps, [[0.8, 0.0]] * 3)
        assert tr[0].ade == pytest.approx(0.0) and tr[0].fde == pytest.approx(0.0)

    def test_zero_forecast_error_matches_the_metric_floor(self) -> None:
        inst, flow = self._scene()
        pcr = (0.0, 0.0, 0.0, 6.4, 6.4, 1.6)
        pred = torch.where(flow == 255.0, flow, torch.zeros_like(flow))
        tr = object_tracks(pred, flow, inst, pcr)[0]
        assert tr.fde == pytest.approx(3 * 0.8)
        assert tr.ade == pytest.approx(np.mean([0.8, 1.6, 2.4]))


class TestDrives:
    def test_runs_split_at_gaps_and_drives(self) -> None:
        from tools.render_drive_videos import drive_runs

        def e(d, ts):
            return {"points_paths": [f"/x/{d}__LIDAR_TOP__{ts}.pcd.bin"]}

        A, B = "n008-2018-08-01-15-16-36-0400", "n015-2018-07-24-11-22-45+0800"
        entries = [e(A, 0), e(B, 0), e(A, 500_000), e(A, 9_000_000), e(B, 500_000)]
        runs = dict()
        for d, r in drive_runs(entries):
            runs.setdefault(d, []).append(r)
        assert sorted(map(sorted, runs[A])) == [[0, 2], [3]]
        assert runs[B] == [[1, 4]]


class TestMedia:
    def test_gif_and_stacking(self, tmp_path: Path) -> None:
        a = np.zeros((10, 12, 3), np.uint8)
        b = np.full((6, 4, 3), 200, np.uint8)
        s = hstack([a, b], gap=2)
        assert s.shape == (10, 18, 3)
        p = write_gif([s, s], tmp_path / "x.gif", fps=2)
        assert p.exists() and p.stat().st_size > 0


class TestSeedHelpers:
    def test_seed_names(self) -> None:
        from tools.plot_results import is_seed_run, seed_base

        assert is_seed_run("no_uncertainty_seed2") and not is_seed_run("no_uncertainty")
        assert seed_base("cam4docc_gmo_seed1") == "cam4docc_gmo"
