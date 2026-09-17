import numpy as np
import pytest

from ambiguity import build_ceiling_index, ceiling_alignment, scan_ceiling_points
from verify import (VERIFY_SIGMA_M, build_map_index, ranking_key, score_pose, subsample_scan,
                    to_map_frame)


def _grid_cloud(n_side=8, spacing=2.0, z_lo=10.0, z_hi=12.0, seed=0):
    """A ceiling cloud on a lattice. Spacing is far coarser than either module's
    voxel (0.1 m / 0.2 m), so both indices keep every point and their distance
    queries are directly comparable -- which is what lets the cross-check below
    assert *equality* rather than just agreement in direction."""
    rng = np.random.default_rng(seed)
    g = (np.arange(n_side) + 0.5) * spacing
    xx, yy = np.meshgrid(g, g)
    z = rng.uniform(z_lo, z_hi, xx.size)
    return np.stack([xx.ravel(), yy.ravel(), z], axis=1).astype(np.float32)


def _with_floor(ceiling, n_floor=200, seed=1):
    """Ceiling cloud plus a floor slab well below it, so the map index has to
    return a ceiling point as nearest neighbour rather than a floor point."""
    rng = np.random.default_rng(seed)
    floor = np.stack([rng.uniform(0.0, 16.0, n_floor),
                      rng.uniform(0.0, 16.0, n_floor),
                      rng.uniform(0.0, 1.0, n_floor)], axis=1)
    return np.concatenate([ceiling, floor.astype(np.float32)], axis=0)


def test_score_is_perfect_when_scan_sits_on_the_map():
    """The property the whole metric rests on: a scan measured on the map must
    score ~1 at the pose it was measured from."""
    ceil = _grid_cloud()
    index = build_map_index(_with_floor(ceil))
    scan = ceil[:20].copy()
    scan[:, 2] -= 1.0  # the rig is 1 m below the map frame; to_map_frame lifts it back

    s = score_pose(scan, index, [(10.0, 13.0)], 0.0, 0.0, 0.0)
    assert s.band_frac[0][0.25] == 1.0
    assert s.frac_pooled[0.25] == 1.0
    # not exactly 1.0: one representative per voxel leaves up to half a voxel
    # diagonal of quantization, documented in the module docstring
    assert s.soft_band_mean > 0.85


def test_score_collapses_at_a_rack_pitch_alias():
    """5 m is the map's rack-row pitch (AGENTS.md). A pose displaced by one row
    must lose the signal, which is what separates this from the coarse score."""
    ceil = _grid_cloud()
    index = build_map_index(_with_floor(ceil))
    scan = ceil[:20].copy()
    scan[:, 2] -= 1.0

    s = score_pose(scan, index, [(10.0, 13.0)], 5.0, 5.0, 0.0)
    assert s.band_frac[0][0.25] == 0.0
    assert s.soft_band_mean < 0.1


def test_score_handles_yaw_and_rejects_a_flip():
    """A 90/180 deg flip is the other half of the alias failure class. The scan is
    rotated to yaw t, so the pose that undoes it is yaw = -t."""
    ceil = _grid_cloud()
    index = build_map_index(_with_floor(ceil))
    t = np.radians(37.0)
    c, s_ = np.cos(t), np.sin(t)
    src = ceil[:20]
    scan = src.copy()
    scan[:, 0] = c * src[:, 0] - s_ * src[:, 1]
    scan[:, 1] = s_ * src[:, 0] + c * src[:, 1]
    scan[:, 2] -= 1.0

    assert score_pose(scan, index, [(10.0, 13.0)], 0.0, 0.0, -t).band_frac[0][0.25] == 1.0
    assert score_pose(scan, index, [(10.0, 13.0)], 0.0, 0.0, -t + np.pi / 2).band_frac[0][0.25] == 0.0


def test_agrees_with_the_shipped_ceiling_alignment():
    """Cross-check against the signal measured to rank the true candidate first in
    24/26 alias cases (breakthroughs.md #9). On a single ceiling band with a hard
    tau the two must return the same number, not merely similar ones -- if they
    diverge, one of the two conventions (pose transform, rig height, band select)
    has drifted."""
    ceil = _grid_cloud()
    map_pts = _with_floor(ceil)
    index = build_map_index(map_pts)
    ceiling_tree = build_ceiling_index(map_pts, z_lo=10.0)

    scan = ceil[:20].copy()
    scan[:, 2] -= 1.0
    scan_ceil = scan_ceiling_points(scan, z_lo=10.0)

    for x, y, yaw_deg in [(0.0, 0.0, 0.0), (0.7, -0.4, 0.0), (11.0, 9.0, 0.0),
                          (0.0, 0.0, 37.0), (2.3, 1.1, -12.0)]:
        yaw = np.radians(yaw_deg)
        mine = score_pose(scan, index, [(10.0, 13.0)], x, y, yaw).band_frac[0][0.25]
        theirs = ceiling_alignment(scan_ceil, ceiling_tree, x, y, yaw, tau=0.25)
        assert mine == theirs, f"({x}, {y}, {yaw_deg}): verify={mine} ambiguity={theirs}"


def test_pose_transform_matches_the_shipped_convention():
    """to_map_frame is the shared convention; check it against the arithmetic in
    ambiguity.ceiling_alignment directly so a refactor of either is caught."""
    pts = np.array([[1.0, 2.0, 3.0], [-4.0, 0.5, 0.0]], dtype=np.float32)
    x, y, yaw = 7.0, -3.0, np.radians(20.0)
    got = to_map_frame(pts, x, y, yaw)
    c, s = np.cos(yaw), np.sin(yaw)
    assert got[0, 0] == c * 1.0 - s * 2.0 + x
    assert got[0, 1] == s * 1.0 + c * 2.0 + y
    assert got[0, 2] == 3.0 + 1.0  # rig height


def test_empty_band_scores_nan_and_is_excluded_from_the_mean():
    """A band with no scan points must not vote. Scoring it 0 would silently drag
    the band-mean aggregate down for scans that simply do not reach a height."""
    ceil = _grid_cloud()
    index = build_map_index(_with_floor(ceil))
    scan = ceil[:20].copy()
    scan[:, 2] -= 1.0
    bands = [(10.0, 13.0), (50.0, 60.0)]  # second band is empty for this scan

    s = score_pose(scan, index, bands, 0.0, 0.0, 0.0)
    assert np.isnan(s.band_soft[1]) and s.band_frac[1] is None and s.band_support[1] == 0
    assert s.soft_band_mean == s.band_soft[0]


def test_empty_map_scores_nan():
    index = build_map_index(np.zeros((0, 3), dtype=np.float32))
    s = score_pose(np.ones((5, 3), dtype=np.float32), index, [(0.0, 1.0)], 0.0, 0.0, 0.0)
    assert np.isnan(s.soft_pooled) and s.n_points == 0


def test_map_index_is_deterministic_and_dedups():
    pts = np.array([[0.01, 0.01, 0.01], [0.02, 0.02, 0.02], [5.0, 5.0, 5.0]], dtype=np.float32)
    a = build_map_index(pts, voxel=0.2)
    b = build_map_index(pts, voxel=0.2)
    assert a.points.shape[0] == 2  # first two share a voxel
    np.testing.assert_array_equal(a.points, b.points)


def test_map_index_grows_the_voxel_rather_than_the_memory():
    """The cap exists so a larger map degrades resolution instead of RSS; assert
    the fallback actually fires and lands under the cap."""
    rng = np.random.default_rng(0)
    dense = rng.uniform(0.0, 20.0, size=(20000, 3)).astype(np.float32)
    index = build_map_index(dense, voxel=0.05, max_points=500)
    assert index.points.shape[0] <= 500
    assert index.voxel >= 0.05 and abs(np.log2(index.voxel / 0.05) - round(np.log2(index.voxel / 0.05))) < 1e-9


def test_packing_rejects_a_map_too_large_for_the_key():
    """The 21-bit packing masks rather than raises, so an out-of-range map would
    collide distant voxels onto one key and quietly delete map structure -- a
    slightly-worse score instead of a crash. It has to fail loudly instead."""
    far = np.array([[1.0e9, 0.0, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="outside"):
        build_map_index(far, voxel=0.2)


def test_ranking_key_is_nan_for_a_band_the_scan_never_reaches():
    ceil = _grid_cloud()
    index = build_map_index(_with_floor(ceil))
    scan = ceil[:20].copy()
    scan[:, 2] -= 1.0
    s = score_pose(scan, index, [(10.0, 13.0), (50.0, 60.0)], 0.0, 0.0, 0.0)
    assert np.isnan(ranking_key(s, "band:1:0.5"))


def test_subsample_scan_is_deterministic_and_bounded():
    scan = np.arange(3000, dtype=np.float32).reshape(1000, 3)
    a = subsample_scan(scan, cap=100, seed=0)
    b = subsample_scan(scan, cap=100, seed=0)
    assert a.shape == (100, 3)
    np.testing.assert_array_equal(a, b)
    assert subsample_scan(scan, cap=100, seed=1).shape == (100, 3)
    assert not np.array_equal(a, subsample_scan(scan, cap=100, seed=1))
    np.testing.assert_array_equal(subsample_scan(scan, cap=0), scan)   # cap 0 = no cap
    np.testing.assert_array_equal(subsample_scan(scan, cap=5000), scan)


def test_ranking_key_addresses_every_reported_variant():
    ceil = _grid_cloud()
    index = build_map_index(_with_floor(ceil))
    scan = ceil[:20].copy()
    scan[:, 2] -= 1.0
    s = score_pose(scan, index, [(10.0, 13.0)], 0.0, 0.0, 0.0)

    assert ranking_key(s, "soft_band_mean") == s.soft_band_mean
    assert ranking_key(s, "soft_pooled") == s.soft_pooled
    assert ranking_key(s, "band:0:soft") == s.band_soft[0]
    assert ranking_key(s, "band:0:0.25") == s.band_frac[0][0.25]
    assert ranking_key(s, "frac:0.5") == s.frac_pooled[0.5]


def test_soft_score_follows_the_gaussian_in_distance():
    """The soft score has to be continuous where `d < tau` is not, or it buys
    nothing over the shipped threshold signal. Pinned to the closed form: with a
    single map point and a single scan point, the nearest-neighbour distance *is*
    the displacement, so the score must be exp(-d^2 / 2 sigma^2) exactly."""
    z = 11.0
    map_pts = np.array([[0.0, 0.0, z]], dtype=np.float32)
    index = build_map_index(map_pts)
    scan = np.array([[0.0, 0.0, z - 1.0]], dtype=np.float32)  # lifts to z

    for d in (0.0, 0.1, 0.35, 0.7, 1.4):
        got = score_pose(scan, index, [(10.0, 13.0)], d, 0.0, 0.0).soft_band_mean
        np.testing.assert_allclose(got, np.exp(-(d ** 2) / (2 * VERIFY_SIGMA_M ** 2)),
                                   rtol=1e-6)
    # ...and it must be *continuous* across tau, which is the whole reason it
    # exists. Straddling the 0.25 m threshold: the hard fraction falls off a cliff
    # (1.0 -> 0.0) while the soft score moves by a few percent.
    lo = score_pose(scan, index, [(10.0, 13.0)], 0.24, 0.0, 0.0)
    hi = score_pose(scan, index, [(10.0, 13.0)], 0.26, 0.0, 0.0)
    assert lo.band_frac[0][0.25] == 1.0 and hi.band_frac[0][0.25] == 0.0
    assert abs(lo.soft_band_mean - hi.soft_band_mean) < 0.05
