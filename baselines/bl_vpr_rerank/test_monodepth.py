import numpy as np

from monodepth import depth_match_score


def _scene():
    h, w = 60, 80
    depth = np.full((h, w), 10.0, dtype=np.float32)
    depth[:, w // 2:] = 20.0
    valid = np.ones_like(depth, dtype=bool)
    return depth, valid


def test_perfect_match_correlates_one():
    depth, valid = _scene()
    pred = 1.0 / depth  # same inverse-depth structure
    assert depth_match_score(pred, depth, valid) > 0.99


def test_inverted_match_correlates_negative():
    depth, valid = _scene()
    pred = -1.0 / depth
    assert depth_match_score(pred, depth, valid) < -0.99


def test_scale_and_shift_invariance():
    depth, valid = _scene()
    pred = 3.0 / depth + 7.0  # monocular depth is only relative
    assert depth_match_score(pred, depth, valid) > 0.99


def test_constant_prediction_scores_zero():
    depth, valid = _scene()
    assert depth_match_score(np.ones_like(depth), depth, valid) == 0.0


def test_too_few_pixels_scores_zero():
    depth, valid = _scene()
    valid[:] = False
    valid[0, 0] = True
    assert depth_match_score(1.0 / depth, depth, valid) == 0.0