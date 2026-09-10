#!/usr/bin/env python3
"""Optimised LiDAR-Vision global localisation pipeline.

Combines:
  1. Three-tier M3RSM correlative scan matching  (2.0 m → 0.5 m → 0.25 m)
  2. Point-to-Plane ICP metric refinement        (Open3D)
  3. CNN-enhanced Visual Place Recognition        (ONNX Runtime)

All computation is CPU-only, offline, deterministic, and runs inside the
provided Docker image with no internet access.
"""

import argparse, json, os, sys, time
import multiprocessing
import numpy as np
import open3d as o3d
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baselines"))
import common.bev as bev
from common.icp import refine_pose, crop_map_near
from common.submission_writer import SubmissionWriter, pose_matrix_from_xy_yaw, WEIGHT_DECIMALS
from bl_vpr_rerank.projection import (
    project_points, hypothesis_pose_matrix, remove_occluded,
    K_from_camera_info, T_base_camera_from_calib,
)
from bl_vpr_rerank.edge_score import projected_edge_map, score_edge_agreement

# ── constants ──────────────────────────────────────────────────────────
ICP_CROP_RADIUS_M = 10.0
SENSOR_HEIGHT_M   = 1.0
MAX_HYPOTHESES     = 3          # hard PS constraint
VISION_BOOST       = 10.0       # VPR multiplicative amplifier
CNN_MODEL_PATH     = "/workspace/models/edge_cnn.onnx"

# ── per-worker shared state ────────────────────────────────────────────
_CTX = {}

def _init_worker(map_path, x_min, y_min, length, width,
                  slice_bands, slice_weights, qhe, scenarios):
    map_points = np.asarray(o3d.io.read_point_cloud(map_path).points)
    shifted = map_points - np.array([x_min, y_min, 0.0])

    # Pre-instantiate the CNN detector once per worker
    from cnn_edge import CNNEdgeDetector
    detector = CNNEdgeDetector(CNN_MODEL_PATH)

    _CTX.update(
        scenarios=scenarios,
        map_points=shifted,
        original_map=map_points,
        length=length, width=width,
        slice_bands=slice_bands, slice_weights=slice_weights,
        query_half_extent_m=qhe,
        x_min=x_min, y_min=y_min,
        cnn_detector=detector,
    )


# ── single-scenario pipeline ──────────────────────────────────────────

def _run_one(scenario_id):
    t_start = time.time()
    scenario_dir = os.path.join(_CTX["scenarios"], scenario_id)

    # 1) Load scan
    scan = np.asarray(
        o3d.io.read_point_cloud(os.path.join(scenario_dir, "lidar.pcd")).points)

    # 2) M3RSM search
    t0 = time.time()
    from m3rsm import match_scan_to_map_m3rsm
    candidates = match_scan_to_map_m3rsm(
        scan, _CTX["map_points"], _CTX["length"], _CTX["width"],
        _CTX["slice_bands"], _CTX["slice_weights"],
        query_half_extent_m=_CTX["query_half_extent_m"],
        raw_top_k=5, max_candidates=5,
    )
    t1 = time.time()
    print(f"[{scenario_id}] M3RSM Search: {t1 - t0:.3f}s  "
          f"({len(candidates)} candidates)")

    # 3) ICP refinement
    x_min, y_min = _CTX["x_min"], _CTX["y_min"]
    refined = []
    for cand in candidates:
        x, y, yaw = cand["x"], cand["y"], cand["yaw"]
        local_map = crop_map_near(_CTX["map_points"], x, y, ICP_CROP_RADIUS_M)
        if local_map.shape[0] > 100:
            x, y, yaw, fitness = refine_pose(
                scan, local_map, x, y, yaw, init_z=SENSOR_HEIGHT_M)
        else:
            fitness = 0.0
        T = pose_matrix_from_xy_yaw(x + x_min, y + y_min, yaw, z=SENSOR_HEIGHT_M)
        refined.append({"T": T, "lidar_score": cand["score"], "fitness": fitness})
    t2 = time.time()
    print(f"[{scenario_id}] ICP Refine:   {t2 - t1:.3f}s")

    # 4) Vision re-ranking
    with open(os.path.join(scenario_dir, "camera_info.json")) as f:
        camera_info = json.load(f)
    with open(os.path.join(scenario_dir, "calib.json")) as f:
        calib = json.load(f)
    image = np.array(Image.open(os.path.join(scenario_dir, "camera.png")))

    K = K_from_camera_info(camera_info)
    T_bc = T_base_camera_from_calib(calib)
    w_img, h_img = camera_info["width"], camera_info["height"]

    # CNN or adaptive-Canny edge map
    image_edges = _CTX["cnn_detector"](image)

    scored = []
    for hyp in refined:
        v_score = _score_vision(
            _CTX["original_map"], hyp["T"], T_bc, K, w_img, h_img, image_edges)
        combined = hyp["lidar_score"] * (1.0 + VISION_BOOST * v_score)
        scored.append((combined, hyp))
    t3 = time.time()
    print(f"[{scenario_id}] VPR Rerank:   {t3 - t2:.3f}s")

    # 5) Final selection & weight normalisation
    scored.sort(key=lambda t: t[0], reverse=True)
    scored = scored[:MAX_HYPOTHESES]

    weights = np.array([s for s, _ in scored])
    total = weights.sum()
    weights = weights / total if total > 0 else np.full(len(weights), 1.0 / len(weights))
    weights = np.round(weights, WEIGHT_DECIMALS)
    excess = weights.sum() - 1.0
    if excess > 0:
        weights[np.argmax(weights)] -= excess

    hyps_out = []
    for k, ((_, hyp), w) in enumerate(zip(scored, weights)):
        hyps_out.append({"T": hyp["T"], "w": w, "k": k})

    elapsed = time.time() - t_start
    print(f"[{scenario_id}] TOTAL:        {elapsed:.3f}s")
    return scenario_id, hyps_out


def _score_vision(map_points, T_hyp, T_bc, K, width, height, image_edges):
    """Cross-modal edge agreement between projected map and camera image."""
    x, y = T_hyp[0, 3], T_hyp[1, 3]
    yaw = float(np.arctan2(T_hyp[1, 0], T_hyp[0, 0]))
    T_mb = hypothesis_pose_matrix(x, y, yaw, z=T_hyp[2, 3])

    dist2 = (map_points[:, 0] - x) ** 2 + (map_points[:, 1] - y) ** 2
    local = map_points[dist2 <= 30.0 ** 2]
    if local.shape[0] == 0:
        return 0.0

    u, v, z = project_points(local, T_mb, T_bc, K, width, height)
    if len(u) == 0:
        return 0.0
    u, v, z = remove_occluded(u, v, z, width, height)

    proj = projected_edge_map(u, v, width, height)
    return score_edge_agreement(proj, image_edges)


# ── main ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=40)
    args = parser.parse_args()

    t_global = time.time()

    map_pcd = o3d.io.read_point_cloud(args.map)
    map_pts = np.asarray(map_pcd.points)
    x_min, x_max = map_pts[:, 0].min(), map_pts[:, 0].max()
    y_min, y_max = map_pts[:, 1].min(), map_pts[:, 1].max()
    z_min, z_max = map_pts[:, 2].min(), map_pts[:, 2].max()
    length, width = x_max - x_min, y_max - y_min

    bands, weights = bev.build_slice_bands(z_min, z_max)
    qhe = min(75.0, min(length, width) / 2.5)

    scenario_ids = sorted(
        d for d in os.listdir(args.scenarios)
        if os.path.isdir(os.path.join(args.scenarios, d))
    )[args.start:args.end]

    print(f"Processing {len(scenario_ids)} scenarios "
          f"(map: {map_pts.shape[0]} pts, {length:.0f}×{width:.0f} m)")

    init_args = (args.map, x_min, y_min, length, width,
                  bands, weights, qhe, args.scenarios)

    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(4, initializer=_init_worker, initargs=init_args) as pool:
        results = pool.map(_run_one, scenario_ids)

    writer = SubmissionWriter(args.out)
    for scenario_id, hyps_out in results:
        for h in hyps_out:
            writer.add(scenario_id, h["T"], weight=float(h["w"]), k=h["k"])
    writer.write()

    print(f"\nTotal wall-clock: {time.time() - t_global:.1f}s  "
          f"({(time.time() - t_global) / max(1, len(scenario_ids)):.1f}s/scenario)")


if __name__ == "__main__":
    main()
