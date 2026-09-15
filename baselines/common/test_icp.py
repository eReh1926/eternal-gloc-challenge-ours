import numpy as np

from icp import crop_map_local, crop_map_near


def test_crop_map_local_equals_crop_of_pre_shifted_map():
    """The whole point of crop_map_local: taking the world-frame crop and subtracting the origin
    afterwards must give exactly the float64 array the old shifted-map pipeline passed to ICP."""
    rng = np.random.default_rng(0)
    pts = (rng.random((2000, 3)).astype(np.float32) * 200 - 100)
    origin = (37.5, -21.25)
    shifted = pts.astype(np.float64) - np.array([origin[0], origin[1], 0.0])

    x, y, radius = 40.0, -18.0, 25.0
    got = crop_map_local(pts, x, y, radius, origin)
    want = crop_map_near(shifted, x, y, radius)

    assert got.dtype == np.float64
    assert got.shape == want.shape
    np.testing.assert_array_equal(got, want)


def test_crop_map_local_default_origin_matches_plain_crop_value():
    rng = np.random.default_rng(1)
    pts = rng.random((500, 3)).astype(np.float32) * 50
    a = crop_map_local(pts, 10.0, 10.0, 5.0)
    b = crop_map_near(pts.astype(np.float64), 10.0, 10.0, 5.0)
    np.testing.assert_array_equal(a, b)
