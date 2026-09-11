#!/usr/bin/env python3
"""Camera-assisted bl_bbs: top-K distinct bays + a *gated* camera tie-breaker + hedging.

Runs the same exhaustive correlative search as bl_bbs, but instead of submitting only the
argmax it extracts the top-K distinct bays, ICP-refines each, and only when the top-2 are
near-tied (margin < TIE_MARGIN) does it consult the camera (structural edge agreement) or
hedge. On the dev set the margin never falls below ~3.4%, so the output is identical to bl_bbs
there; the camera/hedge path is armed for genuinely ambiguous hidden-set scenarios and cannot
fire on a confident LiDAR answer.

Usage: run_camera.py --scenarios <dir_root> --map <prior_map.pcd> --out <submission.txt>
"""

import argparse
import json
import multiprocessing
import os
import sys
import time

import numpy as np
import open3d as o3d
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.bev import build_slice_bands, match_scan_to_map_topk
from common.icp import refine_pose, crop_map_near
from common.submission_writer import (
    SubmissionWriter, write_submission_meta, pose_matrix_from_xy_yaw, WEIGHT_DECIMALS,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bl_vpr_rerank"))
from projection import (
    project_points, hypothesis_pose_matrix, remove_occluded, K_from_camera_info,
    T_base_camera_from_calib,
)
from edge_score import image_edge_map, projected_edge_map, score_edge_agreement

RESOLUTION_M = 0.25
YAW_STEP_DEG = 3.0
FINE_YAW_STEP_DEG = 0.5
FINE_YAW_WIN_DEG = 4.5
# Matches the baseline's refinement change (5 m -> 10 m): a 5 m disc is mostly flat floor, so
# point-to-plane ICP is under-constrained and slides; 10 m pulls in racks/walls and pins the fit.
ICP_CROP_RADIUS_M = 10.0
SENSOR_HEIGHT_M = 1.0
TOP_K = 2
CAMERA_CROP_RADIUS_M = 30.0

# Tie gate: engage the camera/hedge only when the top-2 correlation margin is below this.
# Measured dev min margin is ~3.4% (000034), and the one known alias tie (000014, pre-fine-yaw)
# was 0.53%, so 2% is inert on dev and would catch a real ~0.5% alias tie on the hidden set.
TIE_MARGIN = 0.02
IMAGE_CONF_FLOOR = 0.001   # image edge density below which the camera is deemed blank/untrusted
CAMERA_GAP = 0.05          # min edge-agreement gap for the camera to break the tie on its own


def camera_edge_score(original_map, x_world, y_world, yaw, z, T_base_camera, K, width, height,
                      image_edges):
    T_map_base = hypothesis_pose_matrix(x_world, y_world, yaw, z=z)
    dist2 = (original_map[:, 0] - x_world) ** 2 + (original_map[:, 1] - y_world) ** 2
    local_map = original_map[dist2 <= CAMERA_CROP_RADIUS_M ** 2]
    if local_map.shape[0] == 0:
        return 0.0
    u, v, d = project_points(local_map, T_map_base, T_base_camera, K, width, height)
    if len(u) == 0:
        return 0.0
    u, v, d = remove_occluded(u, v, d, width, height)
    proj_edges = projected_edge_map(u, v, width, height)
    return score_edge_agreement(proj_edges, image_edges)


def run_scenario(scenario_dir, map_points, original_map, x_min, y_min, length, width,
                 slice_bands, slice_weights, query_half_extent_m):
    scan = np.asarray(o3d.io.read_point_cloud(os.path.join(scenario_dir, "lidar.pcd")).points)

    topk = match_scan_to_map_topk(
        scan, map_points, length, width, slice_bands, slice_weights,
        resolution=RESOLUTION_M, yaw_step_deg=YAW_STEP_DEG, query_half_extent_m=query_half_extent_m,
        fine_yaw_step_deg=FINE_YAW_STEP_DEG, fine_yaw_win_deg=FINE_YAW_WIN_DEG, top_k=TOP_K)

    refined = []
    for x, y, yaw, score in topk:
        local_map = crop_map_near(map_points, x, y, ICP_CROP_RADIUS_M)
        if local_map.shape[0] > 100:
            rx, ry, ryaw, fitness = refine_pose(scan, local_map, x, y, yaw, init_z=SENSOR_HEIGHT_M)
        else:
            rx, ry, ryaw, fitness = x, y, yaw, 0.0
        refined.append({"x": rx, "y": ry, "yaw": ryaw, "score": score, "fitness": fitness})

    s0 = topk[0][3]
    s1 = topk[1][3] if len(topk) > 1 else None
    margin = (s0 - s1) / s0 if (s1 is not None and s0) else 1.0

    def pose(r):
        return pose_matrix_from_xy_yaw(r["x"] + x_min, r["y"] + y_min, r["yaw"], z=SENSOR_HEIGHT_M)

    if s1 is None or margin >= TIE_MARGIN:
        # LiDAR confident -> single answer (identical to bl_bbs)
        return [{"T": pose(refined[0]), "w": 1.0}]

    # near-tie: consult the camera, else hedge
    with open(os.path.join(scenario_dir, "camera_info.json")) as f:
        camera_info = json.load(f)
    with open(os.path.join(scenario_dir, "calib.json")) as f:
        calib = json.load(f)
    image = np.array(Image.open(os.path.join(scenario_dir, "camera.png")))
    K = K_from_camera_info(camera_info)
    T_base_camera = T_base_camera_from_calib(calib)
    width_img, height_img = camera_info["width"], camera_info["height"]
    image_edges = image_edge_map(image)
    edge_density = float(image_edges.mean())

    v = [camera_edge_score(original_map, r["x"] + x_min, r["y"] + y_min, r["yaw"],
                           SENSOR_HEIGHT_M, T_base_camera, K, width_img, height_img, image_edges)
         for r in refined[:2]]

    if edge_density >= IMAGE_CONF_FLOOR and abs(v[0] - v[1]) >= CAMERA_GAP:
        # camera confidently breaks the tie -> commit to the camera's choice
        pick = 0 if v[0] > v[1] else 1
        return [{"T": pose(refined[pick]), "w": 1.0}]

    # hedge: split weight by correlation score (a near-tie -> ~50/50)
    w0 = round(s0 / (s0 + s1), WEIGHT_DECIMALS)
    w1 = round(1.0 - w0, WEIGHT_DECIMALS)
    return [{"T": pose(refined[0]), "w": w0}, {"T": pose(refined[1]), "w": w1}]


_CTX = {}


def _init_worker(map_path, x_min, y_min, length, width, slice_bands, slice_weights,
                 query_half_extent_m, scenarios):
    map_pcd = o3d.io.read_point_cloud(map_path)
    world = np.asarray(map_pcd.points)
    _CTX.update(scenarios=scenarios,
                 map_points=world - np.array([x_min, y_min, 0.0]),
                 original_map=world, x_min=x_min, y_min=y_min,
                 length=length, width=width, slice_bands=slice_bands,
                 slice_weights=slice_weights, query_half_extent_m=query_half_extent_m)


def _run_one(scenario_id):
    t0 = time.time()
    hyps = run_scenario(
        os.path.join(_CTX["scenarios"], scenario_id), _CTX["map_points"], _CTX["original_map"],
        _CTX["x_min"], _CTX["y_min"], _CTX["length"], _CTX["width"],
        _CTX["slice_bands"], _CTX["slice_weights"], _CTX["query_half_extent_m"])
    return scenario_id, hyps, time.time() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    map_pcd = o3d.io.read_point_cloud(args.map)
    map_points = np.asarray(map_pcd.points)
    x_min, x_max = map_points[:, 0].min(), map_points[:, 0].max()
    y_min, y_max = map_points[:, 1].min(), map_points[:, 1].max()
    z_min, z_max = map_points[:, 2].min(), map_points[:, 2].max()
    length, width = x_max - x_min, y_max - y_min
    slice_bands, slice_weights = build_slice_bands(z_min, z_max)
    query_half_extent_m = min(75.0, min(length, width) / 2.5)

    scenario_ids = sorted(d for d in os.listdir(args.scenarios)
                           if os.path.isdir(os.path.join(args.scenarios, d)))

    workers = args.workers if args.workers > 0 else (os.cpu_count() or 1)
    workers = max(1, min(workers, len(scenario_ids)))
    init_args = (args.map, x_min, y_min, length, width, slice_bands, slice_weights,
                 query_half_extent_m, args.scenarios)

    writer = SubmissionWriter(args.out)
    t_start = time.time()
    if workers == 1:
        _init_worker(*init_args)
        results = [_run_one(sid) for sid in scenario_ids]
    else:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(workers, initializer=_init_worker, initargs=init_args) as pool:
            results = pool.map(_run_one, scenario_ids)

    cpu_sec_total = sum(r[-1] for r in results)
    for scenario_id, hyps, elapsed in results:
        for k, h in enumerate(hyps):
            writer.add(scenario_id, h["T"], weight=h["w"], k=k)
        ws = ",".join(f"{h['w']:.4f}" for h in hyps)
        print(f"{scenario_id}: {len(hyps)} hypothesis(es), weights=[{ws}] ({elapsed:.1f}s)")

    writer.write()
    write_submission_meta(
        args.out + ".meta.json", method_name="bl_bbs_camera", runtime_sec_total=time.time() - t_start,
        params={"resolution_m": RESOLUTION_M, "yaw_step_deg": YAW_STEP_DEG,
                "fine_yaw_step_deg": FINE_YAW_STEP_DEG, "fine_yaw_win_deg": FINE_YAW_WIN_DEG,
                "top_k": TOP_K, "tie_margin": TIE_MARGIN,
                "image_conf_floor": IMAGE_CONF_FLOOR, "camera_gap": CAMERA_GAP,
                "workers": workers, "cpu_sec_total": cpu_sec_total},
        n_scenarios=len(scenario_ids))
    print(f"wrote {args.out} ({len(scenario_ids)} scenarios)")


if __name__ == "__main__":
    main()
