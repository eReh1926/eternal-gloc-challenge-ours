import numpy as np
import open3d as o3d

from pcd_io import read_points


def _write_pcd(path, pts, with_normals=False):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    if with_normals:
        rng = np.random.default_rng(1)
        n = rng.normal(size=pts.shape).astype(np.float64)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        pc.normals = o3d.utility.Vector3dVector(n)
    o3d.io.write_point_cloud(str(path), pc)


def test_read_points_binary_matches_open3d_and_drops_normals(tmp_path):
    rng = np.random.default_rng(0)
    pts = (rng.random((64, 3)).astype(np.float32) * 20 - 5)
    path = tmp_path / "map.pcd"
    _write_pcd(path, pts, with_normals=True)

    got = read_points(str(path))
    assert got.dtype == np.float32
    assert got.shape == pts.shape
    np.testing.assert_array_equal(got, pts)


def test_read_points_ascii(tmp_path):
    pts = np.array([[1.5, -2.25, 3.0], [4.0, 5.5, -6.75]], dtype=np.float32)
    path = tmp_path / "map_ascii.pcd"
    _write_pcd(path, pts)
    o3d.io.write_point_cloud(str(path), o3d.io.read_point_cloud(str(path)), write_ascii=True)

    got = read_points(str(path))
    np.testing.assert_allclose(got, pts, atol=1e-5)


def test_read_points_dtype_is_configurable(tmp_path):
    pts = np.array([[0.1, 0.2, 0.3]], dtype=np.float32)
    path = tmp_path / "m.pcd"
    _write_pcd(path, pts)
    assert read_points(str(path), dtype=np.float64).dtype == np.float64
