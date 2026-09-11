import numpy as np

from bev import match_scan_to_map, rotate_points_2d
from orientation import (
    MIN_CONTRAST, dominant_normal, projection_peakiness, yaw_candidates_deg,
)


def _manhattan_walls(step=0.1):
    """Two parallel walls running along x plus one perpendicular wall, each spanning z 0..3 so
    the mid-height band has something to keep. Asymmetric on purpose: a scene with four-fold
    symmetry would leave the wall families indistinguishable, which is the very ambiguity the
    mod-90 candidate set exists to resolve rather than a property an estimator could settle."""
    xs = np.arange(0.0, 20.0, step)
    zs = np.arange(0.0, 3.0, step)
    parts = []
    for y in (0.0, 10.0):
        gx, gz = np.meshgrid(xs, zs)
        parts.append(np.stack([gx.ravel(), np.full(gx.size, y), gz.ravel()], axis=1))
    gy, gz = np.meshgrid(np.arange(0.0, 11.0, step), zs)
    parts.append(np.stack([np.full(gy.size, 20.0), gy.ravel(), gz.ravel()], axis=1))
    return np.concatenate(parts, axis=0)


def _circular_error_deg(yaw_true, candidates):
    """Smallest absolute angular distance from a yaw to any of the candidates, in degrees."""
    return min(abs((yaw_true - float(c) + 180.0) % 360.0 - 180.0) for c in candidates)


def test_peakiness_peaks_at_the_wall_normal():
    """The two walls running along x put their normal at 90 deg, and they are the heavier
    family, so that is where the curve should spike -- and the perpendicular wall should still
    show up 90 deg away, which is what makes the layout Manhattan rather than single-family."""
    estimate = dominant_normal(_manhattan_walls())
    assert estimate.ok
    assert estimate.is_manhattan
    np.testing.assert_allclose(estimate.normal_deg, 90.0, atol=1.0)
    assert estimate.contrast > 5.0


def test_peak_tracks_rotation():
    """Rotating the scene by theta must move the peak by exactly theta. This is what makes the
    estimator usable as a yaw sensor at all."""
    walls = _manhattan_walls()
    for theta_deg in (13.0, 37.0, 101.0):
        rotated = rotate_points_2d(walls, np.radians(theta_deg))
        expected = (90.0 + theta_deg) % 180.0
        np.testing.assert_allclose(dominant_normal(rotated).normal_deg, expected, atol=1.0)


def test_yaw_candidates_recover_a_known_scan_rotation():
    """The property the whole pruning rests on: given a scan that IS the world rotated by a
    known yaw, one of the four candidates must BE that yaw.

    Checked at several nonzero rotations so the mod-90 wrapping is exercised rather than just
    the k=0 branch. This is the test that fails if the subtraction order in `yaw_candidates_deg`
    is reversed -- and it is checked against a rotation the search's own `rotate_points_2d`
    produced, so the sign is anchored to the convention bl_bbs actually uses."""
    world = _manhattan_walls()
    a_map = dominant_normal(world)
    assert a_map.ok
    for yaw_true_deg in (12.0, 37.0, 90.0, 143.0, 251.0, 305.0):
        scan = rotate_points_2d(world, np.radians(-yaw_true_deg))
        a_scan = dominant_normal(scan)
        assert a_scan.ok
        candidates = yaw_candidates_deg(a_map.normal_deg, a_scan.normal_deg)
        assert len(candidates) == 4
        assert _circular_error_deg(yaw_true_deg, candidates) <= 2.0


def test_yaw_candidates_sign_is_not_absorbed_by_the_90_degree_spacing():
    """Guards the one thing the test above could tolerate by luck. The four-fold spacing does
    NOT make the subtraction order irrelevant: {t == base} and {t == -base} (mod 90) coincide
    only when base is 0 or 45. For base = 37 the two sets are disjoint, so a flipped sign is a
    genuine miss rather than a relabelling."""
    correct = yaw_candidates_deg(map_normal_deg=90.0, scan_normal_deg=53.0)  # base = 37
    flipped = yaw_candidates_deg(map_normal_deg=53.0, scan_normal_deg=90.0)
    assert _circular_error_deg(37.0, correct) < 1e-9
    assert _circular_error_deg(37.0, flipped) > 5.0


def test_projection_peakiness_is_translation_robust():
    """A translation adds a constant to every projection and the minimum is subtracted before
    binning, so the curve survives it -- which is why the map's (x_min, y_min) origin shift does
    not have to be undone before estimating orientation.

    It is robust, not exactly invariant: a translation is generally not a whole number of bins
    wide, so points near a bin boundary can flip sides. Here the shift projects to 336.1 and
    -401.9 bins at alpha = 30 and 120, which is why those two angles are the ones that move.
    The property that actually matters is that the estimate does not move, so that is what is
    asserted; the curve tolerance is documented rather than tightened away."""
    walls = _manhattan_walls()
    shifted = walls.copy()
    shifted[:, 0] += 123.0
    shifted[:, 1] -= 45.0

    np.testing.assert_allclose(projection_peakiness(walls[:, :2]),
                               projection_peakiness(shifted[:, :2]), rtol=1e-2)
    before, after = dominant_normal(walls), dominant_normal(shifted)
    assert before.ok and after.ok
    np.testing.assert_allclose(before.normal_deg, after.normal_deg, atol=1e-9)


def test_isotropic_blob_fails_the_gate():
    """A uniform disc has no wall normal at all -- its curve is flat, so the estimator must
    refuse rather than name an arbitrary direction."""
    rng = np.random.default_rng(0)
    angle = rng.uniform(0.0, 2 * np.pi, 4000)
    radius = np.sqrt(rng.uniform(0.0, 1.0, 4000)) * 10.0
    disc = np.stack([radius * np.cos(angle), radius * np.sin(angle),
                     rng.uniform(0.0, 2.0, 4000)], axis=1)
    estimate = dominant_normal(disc)
    assert not estimate.ok
    assert estimate.contrast < 2.0


def test_gate_threshold_separates_degenerate_from_structured():
    """Pins the calibration the contrast gate rests on, so an edit that pushes MIN_CONTRAST up
    toward the dev split's own range has to fail here and be argued for.

    The gate is only able to distinguish 'no wall structure' from 'wall structure'. A uniform
    disc measures ~1.0; even two walls buried under 200% additive clutter still measure >5. So
    the threshold belongs in the empty band between them. Raising it toward the dev scans' own
    range (3.1..38) would not buy accuracy -- contrast barely predicts the estimator's error
    there -- while making fallbacks likely on a site that is merely a little less tidy."""
    rng = np.random.default_rng(0)
    angle = rng.uniform(0.0, 2.0 * np.pi, 4000)
    radius = np.sqrt(rng.uniform(0.0, 1.0, 4000)) * 10.0
    degenerate = dominant_normal(np.stack(
        [radius * np.cos(angle), radius * np.sin(angle), rng.uniform(0.0, 2.0, 4000)], axis=1))

    walls = _manhattan_walls()
    clutter = np.stack([rng.uniform(0.0, 20.0, 2 * walls.shape[0]),
                        rng.uniform(0.0, 11.0, 2 * walls.shape[0]),
                        rng.uniform(0.0, 3.0, 2 * walls.shape[0])], axis=1)
    structured = dominant_normal(np.concatenate([walls, clutter], axis=0))

    assert not degenerate.ok
    assert structured.ok
    assert degenerate.contrast < MIN_CONTRAST <= structured.contrast


def test_sparse_cloud_fails_the_gate():
    """Too few points to support a histogram: the estimate must be refused, and the normal it
    would have reported must not be mistaken for a usable number."""
    estimate = dominant_normal(_manhattan_walls()[:100])
    assert not estimate.ok
    assert np.isnan(estimate.normal_deg)


def test_ci_smoke_fixture_geometry_fails_the_gate():
    """ci/smoke_test.sh builds a map of two blobs, at z ~ 0.5 and z ~ 10.5 with sigma 0.3.
    Both sit outside the 0.2..0.8 mid-height band of that cloud, so the estimator finds nothing
    and the gate fires. That is deliberate: it makes the CI smoke run an end-to-end exercise of
    the fallback path as well as the pruned one. Do not widen the band to make this pass."""
    rng = np.random.default_rng(0)
    fixture_map = np.concatenate([
        rng.normal([5.0, 5.0, 0.5], 0.3, size=(300, 3)),
        rng.normal([5.0, 5.0, 10.5], 0.3, size=(100, 3)),
    ], axis=0)
    estimate = dominant_normal(fixture_map)
    assert not estimate.ok
    assert estimate.n_points == 0


def test_match_scan_to_map_rejects_a_degenerate_candidate_set():
    """An empty or non-finite candidate set would leave the search's `best` at -inf and return
    per_slice=None, which crashes in the caller's reporting loop instead of here. Pruning is an
    optimisation, so it has to fail loudly at its own boundary."""
    points = _manhattan_walls(step=0.5)
    for bad in (np.array([]), np.array([np.nan]), np.array([np.inf, 0.0])):
        try:
            match_scan_to_map(points, points, length=40.0, width=40.0, slice_bands=[(0.0, 3.0)],
                              resolution=0.25, query_half_extent_m=5.0, yaw_candidates_deg=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for candidate set {bad!r}")
