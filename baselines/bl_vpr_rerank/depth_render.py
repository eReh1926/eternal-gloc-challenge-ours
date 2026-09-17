"""Dense depth rendering of the prior LiDAR map, for camera-to-map disambiguation.

The shipped edge matcher (`bl_vpr_rerank.edge_score`) splats sparse points into a binary
mask and runs Canny on the dilated dots. On this map that produces a noise cloud, not
structure: ~2.5-6% of pixels are covered and Canny around isolated dots is meaningless.
The published camera-to-LiDAR-map methods (CMRNet, I2D-Loc) instead render a *dense depth
image* -- project the map, keep the nearest point per pixel (z-buffer), reject occluded
points, and fill the holes -- then match on depth structure. This module is that front-end,
classical and training-free.

Pipeline per candidate pose:
  1. project map points (pinhole, camera optical frame);
  2. z-buffer at 1 px (not 4), with explicit occlusion filtering;
  3. depth completion: grow nearest-valid depth into holes, then smooth;
  5. depth-discontinuity edges (Canny on normalized depth + relative gradient).
"""

import cv2
import numpy as np

try:  # imported as a package member (run.py) vs. a flat module (pytest in this dir)
    from projection import project_points
except ImportError:  # pragma: no cover
    from bl_vpr_rerank.projection import project_points


def voxel_downsample(points, voxel):
    """Keep one point per `voxel`-sized cell. Bounds the cost of projecting a dense map
    crop; at 0.1-0.2 m it is far finer than the depth structure we score, so it changes
    nothing."""
    if points.shape[0] == 0:
        return points
    keys = np.floor(points[:, :3] / voxel).astype(np.int64)
    _, unique = np.unique(keys, axis=0, return_index=True)
    return points[unique]


def render_depth(points, T_map_base, T_base_camera, K, width, height,
                 occlusion_k=5, occlusion_thresh_m=0.5, fill_iters=3, smooth=True):
    """Dense depth image of `points` from the candidate camera pose.

    Returns (depth, valid): depth in the camera optical frame (metres), and a bool mask of
    pixels that carry real (or completed) depth. Pixels that never filled are left at the
    far clip and marked invalid.
    """
    depth = np.full((height, width), np.inf, dtype=np.float32)
    u, v, d = project_points(points, T_map_base, T_base_camera, K, width, height)
    if len(u):
        ui = np.clip(u.astype(np.int32), 0, width - 1)
        vi = np.clip(v.astype(np.int32), 0, height - 1)
        np.minimum.at(depth, (vi, ui), d.astype(np.float32))
    valid = np.isfinite(depth)

    # Occlusion: a point that is much farther than the nearest depth in its neighbourhood
    # is behind a surface (point clouds are sparse, so it can project into a hole beside
    # the occluder). Min-filter the depth and drop anything beyond local_min + thresh.
    if occlusion_k > 1 and valid.any():
        src = np.where(valid, depth, np.inf).astype(np.float32)
        local_min = cv2.erode(src, np.ones((occlusion_k, occlusion_k), np.uint8))
        occluded = valid & (depth > local_min + occlusion_thresh_m)
        valid &= ~occluded
        depth[~valid] = np.inf

    if not valid.any():
        return np.full((height, width), 0.0, dtype=np.float32), valid

    # Completion: iteratively grow nearest-valid depth one ring at a time.
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(int(fill_iters)):
        if valid.all():
            break
        src = np.where(valid, depth, np.inf).astype(np.float32)
        nearest = cv2.erode(src, np.ones((3, 3), np.uint8))
        grown = cv2.dilate(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        new = grown & ~valid
        depth[new] = nearest[new]
        valid = grown

    # Any remaining holes (bigger than fill_iters) get the far depth so they do not create
    # fake edges; they stay marked invalid so the scorer can ignore them.
    if not valid.all():
        far = float(depth[valid].max())
        depth[~valid] = far

    if smooth:
        depth = cv2.bilateralFilter(depth, 5, 0.5, 3.0)
    return depth.astype(np.float32), valid


def depth_edge_map(depth, valid, jump_window=7, jump_thresh_m=0.6, edge_dilate_px=1):
    """Edges of the rendered depth: pixels where the local depth *range* is large.

    A smooth surface (the floor, a wall at grazing angle) has a small depth range over a
    small window; a silhouette or a rack beam has a large one. Thresholding the local
    max-min difference therefore finds discontinuities without firing on smooth ramps,
    which a plain gradient/Canny does (and did: it lit up the entire floor)."""
    if not valid.any():
        return np.zeros_like(depth, dtype=np.float32)

    k = np.ones((jump_window, jump_window), np.uint8)
    far = np.where(valid, depth, -np.inf).astype(np.float32)
    near = np.where(valid, depth, np.inf).astype(np.float32)
    dmax = cv2.dilate(far, k)
    dmin = cv2.erode(near, k)
    jump = dmax - dmin
    edges = valid & np.isfinite(jump) & (jump > jump_thresh_m)

    if edge_dilate_px > 0:
        kk = np.ones((2 * edge_dilate_px + 1,) * 2, np.uint8)
        edges = cv2.dilate(edges.astype(np.uint8), kk) > 0
    return edges.astype(np.float32)


def distance_transform_score(projected_edges, image_edges, sigma_px=3.0, symmetric=False):
    """Robust one-sided edge score: mean over projected edge pixels of exp(-dist/sigma) to
    the nearest image edge. Forgiving to clutter (image edges with no map counterpart do
    not penalise), unlike the binary hit-rate. `symmetric=True` averages in the reverse
    term."""
    if projected_edges.sum() == 0 or image_edges.sum() == 0:
        return 0.0

    proj_bin = (projected_edges > 0).astype(np.uint8)
    img_bin = (image_edges > 0).astype(np.uint8)

    dt_img = cv2.distanceTransform((1 - img_bin).astype(np.uint8), cv2.DIST_L2, 3)
    ys, xs = np.nonzero(proj_bin)
    proj_hit = float(np.mean(np.exp(-dt_img[ys, xs] / sigma_px)))
    if not symmetric:
        return proj_hit

    dt_proj = cv2.distanceTransform((1 - proj_bin).astype(np.uint8), cv2.DIST_L2, 3)
    iy, ix = np.nonzero(img_bin)
    img_hit = float(np.mean(np.exp(-dt_proj[iy, ix] / sigma_px)))
    return float(0.5 * (proj_hit + img_hit))


def ncc_edge_score(projected_edges, image_edges, sigma_px=2.0, mask_dilate_px=2):
    """Normalized cross-correlation of the blurred edge maps, masked to where projected
    edges exist. Unlike the proximity score, this rewards the *pattern* lining up, so a
    wrong pose whose edges still land near *some* image edge does not score as well."""
    if projected_edges.sum() == 0 or image_edges.sum() == 0:
        return 0.0
    a = cv2.GaussianBlur(projected_edges, (0, 0), sigma_px)
    b = cv2.GaussianBlur(image_edges, (0, 0), sigma_px)
    k = np.ones((2 * mask_dilate_px + 1,) * 2, np.uint8)
    mask = cv2.dilate((projected_edges > 0).astype(np.uint8), k) > 0
    if mask.sum() < 10:
        return 0.0
    av = a[mask] - a[mask].mean()
    bv = b[mask] - b[mask].mean()
    den = np.sqrt((av * av).sum() * (bv * bv).sum())
    return float((av * bv).sum() / den) if den > 0 else 0.0