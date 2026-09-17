import numpy as np

from projection import hypothesis_pose_matrix

from depth_render import render_depth, depth_edge_map, distance_transform_score, ncc_edge_score

K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
IDENTITY = np.eye(4)


def _flat_plane(depth_x, n=40, span=3.0):
    ys, zs = np.meshgrid(np.linspace(-span, span, n), np.linspace(-span, span, n))
    return np.stack([np.full(ys.size, depth_x), ys.ravel(), zs.ravel()], axis=1)


def _scene():
    h, w = 60, 80
    depth = np.full((h, w), 10.0, dtype=np.float32)
    depth[:, w // 2:] = 20.0
    valid = np.ones_like(depth, dtype=bool)
    return depth, valid


def test_render_depth_returns_the_nearest_plane():
    depth, valid = render_depth(_flat_plane(5.0), hypothesis_pose_matrix(0, 0, 0, z=0.0),
                                IDENTITY, K, 100, 80, fill_iters=0, smooth=False)
    assert valid.any()
    assert abs(float(np.median(depth[valid])) - 5.0) < 1e-3


def test_render_depth_keeps_the_nearest_of_two_surfaces():
    pts = np.concatenate([_flat_plane(5.0), _flat_plane(9.0)], axis=0)
    depth, valid = render_depth(pts, hypothesis_pose_matrix(0, 0, 0, z=0.0),
                                IDENTITY, K, 100, 80, fill_iters=0, smooth=False)
    assert abs(float(np.median(depth[valid])) - 5.0) < 1e-3


def test_depth_edge_map_finds_a_step_not_a_ramp():
    step = np.full((80, 100), 5.0, dtype=np.float32)
    step[:, 50:] = 8.0
    valid = np.ones_like(step, dtype=bool)
    edges = depth_edge_map(step, valid, jump_window=3, jump_thresh_m=0.6, edge_dilate_px=0)
    assert edges[:, 49:52].sum() > 0
    assert edges[:, :40].sum() == 0

    ramp = np.tile(np.linspace(5.0, 6.0, 100, dtype=np.float32), (80, 1))
    ramp_edges = depth_edge_map(ramp, valid, jump_window=3, jump_thresh_m=0.6, edge_dilate_px=0)
    assert ramp_edges.sum() == 0


def test_distance_transform_score_identical_is_high_disjoint_is_low():
    edges = np.zeros((80, 100), dtype=np.float32)
    edges[40, 20:80] = 1.0
    assert distance_transform_score(edges, edges.copy(), sigma_px=2.0) > 0.9

    far = np.zeros((80, 100), dtype=np.float32)
    far[5, 20:80] = 1.0
    assert distance_transform_score(edges, far, sigma_px=2.0) < 0.2


def test_ncc_edge_score_identical_is_high():
    edges = np.zeros((80, 100), dtype=np.float32)
    edges[40, 20:80] = 1.0
    assert ncc_edge_score(edges, edges.copy(), sigma_px=2.0) > 0.9
    assert ncc_edge_score(edges, np.zeros_like(edges)) == 0.0