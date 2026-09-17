#!/usr/bin/env python3
"""Camera-assisted bl_bbs: top-K distinct bays + a *gated* camera tie-breaker + hedging.

Runs the same exhaustive correlative search as bl_bbs, but instead of submitting only the
argmax it extracts the top-K distinct bays, ICP-refines each, and only when the top-2 are
near-tied (margin < TIE_MARGIN) does it consult the camera or hedge. On the dev set the
margin never falls below ~3.4%, so the output is identical to bl_bbs there; the camera/hedge
path is armed for genuinely ambiguous hidden-set scenarios and cannot fire on a confident
LiDAR answer.

The camera score is monocular-depth cross-modal matching (M2): a small pretrained depth
model predicts a relative depth map from the image, which is correlated against the map's
rendered depth at each candidate pose. This replaces the old projected-edge overlap, which
was too weak to disambiguate (it broke far more correct LiDAR answers than it fixed); M2
ranks the true candidate far better, so it is a strictly better nudge inside the same gate.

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
from projection import hypothesis_pose_matrix, K_from_camera_info, T_base_camera_from_calib
from depth_render import render_depth, voxel_downsample
from monodepth import load_session, predict_depth, depth_match_score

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
RENDER_VOXEL_M = 0.15
DEFAULT_DEPTH_MODEL = os.path.join(os.path.dirname(__file__), "..", "..", "models",
                                   "depth_anything_v2_small_quantized.onnx")

# Tie gate: engage the camera/hedge only when the top-2 correlation margin is below this.
# Measured dev min margin is ~3.4% (000034), and the one known alias tie (000014, pre-fine-yaw)
# was 0.53%, so 2% is inert on dev and would catch a real ~0.5% alias tie on the hidden set.
TIE_MARGIN = 0.02
# Min depth-correlation gap for the camera to break a tie on its own; otherwise hedge. On a
# blank/unreadable image the predicted depth is constant and both scores are 0 -> hedge.
DEPTH_GAP = 0.03
# Depth render/prediction width in pixels. At 320 the map crop is ~90% dense, which is where
# the depth structure is clean; at full 1280 it is too sparse to score (see depth_render.py).
DEPTH_WIDTH = 320

# Bounded image-based local search around a candidate, so the score measures place ambiguity
# rather than the 0.25 m / 0.5 deg candidate-grid offset (a 0.2 m offset costs ~0.06
# correlation). Runs only on the rare near-tie, for two candidates, so the cost is bounded.
SEARCH_TRANS_COARSE_M = (-0.5, 0.0, 0.5)
SEARCH_TRANS_FINE_M = (-0.25, 0.0, 0.25)
SEARCH_YAW_COARSE_DEG = (-1.0, 0.0, 1.0)
SEARCH_YAW_FINE_DEG = (-0.5, 0.0, 0.5)


def camera_depth_score(render_map, x_world, y_world, yaw, T_base_camera, K, width, height,
                       pred_small, local_search=True):
    """Monocular-depth agreement (M2) at one candidate pose: correlation between the predicted
    relative inverse depth and the map's rendered metric depth. Higher = better. `local_search`
    re-scores a small window around the candidate and keeps the best, removing the candidate's
    grid offset from the comparison."""
    dist2 = (render_map[:, 0] - x_world) ** 2 + (render_map[:, 1] - y_world) ** 2
    local = render_map[dist2 <= (CAMERA_CROP_RADIUS_M + 1.0) ** 2]
    if local.shape[0] == 0:
        return 0.0

    def corr(x, y, yw):
        depth, valid = render_depth(
            local, hypothesis_pose_matrix(x, y, yw, z=SENSOR_HEIGHT_M),
            T_base_camera, K, width, height, fill_iters=2)
        return depth_match_score(pred_small, depth, valid)

    best = corr(x_world, y_world, yaw)
    if not local_search:
        return best

    bx, by, byaw = x_world, y_world, yaw
    for dx in SEARCH_TRANS_COARSE_M:
        for dy in SEARCH_TRANS_COARSE_M:
            for dyaw in SEARCH_YAW_COARSE_DEG:
                yw = yaw + np.radians(dyaw)
                s = corr(x_world + dx, y_world + dy, yw)
                if s > best:
                    best, bx, by, byaw = s, x_world + dx, y_world + dy, yw
    for dx in SEARCH_TRANS_FINE_M:
        for dy in SEARCH_TRANS_FINE_M:
            for dyaw in SEARCH_YAW_FINE_DEG:
                s = corr(bx + dx, by + dy, byaw + np.radians(dyaw))
                if s > best:
                    best = s
    return best


def run_scenario(scenario_dir, map_points, render_map, x_min, y_min, length, width,
                 slice_bands, slice_weights, query_half_extent_m, depth_session):
    scan = np.asarray(o3d.io.read_point_cloud(
        os.path.join(scenario_dir, "lidar.pcd")).points).astype(np.float32)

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
    cam_info_p = os.path.join(scenario_dir, "camera_info.json")
    calib_p = os.path.join(scenario_dir, "calib.json")
    cam_img_p = os.path.join(scenario_dir, "camera.png")
    if not (os.path.exists(cam_info_p) and os.path.exists(calib_p) and os.path.exists(cam_img_p)):
        w0 = round(s0 / (s0 + s1), WEIGHT_DECIMALS)
        w1 = round(1.0 - w0, WEIGHT_DECIMALS)
        return [{"T": pose(refined[0]), "w": w0}, {"T": pose(refined[1]), "w": w1}]

    with open(cam_info_p) as f:
        camera_info = json.load(f)
    with open(calib_p) as f:
        calib = json.load(f)
    image = np.array(Image.open(cam_img_p))
    K0 = K_from_camera_info(camera_info)
    T_base_camera = T_base_camera_from_calib(calib)
    width_img, height_img = camera_info["width"], camera_info["height"]

    dw = DEPTH_WIDTH
    dh = int(round(height_img * dw / width_img))
    s = width_img / dw
    K = K0.copy()
    K[0, 0] /= s
    K[1, 1] /= s
    K[0, 2] /= s
    K[1, 2] /= s
    pred = predict_depth(depth_session, image)
    pred_small = np.asarray(Image.fromarray(pred).resize((dw, dh), Image.BILINEAR))

    v = [camera_depth_score(render_map, r["x"] + x_min, r["y"] + y_min, r["yaw"],
                            T_base_camera, K, dw, dh, pred_small)
         for r in refined[:2]]

    if abs(v[0] - v[1]) >= DEPTH_GAP:
        # camera confidently breaks the tie -> commit to the camera's choice
        pick = 0 if v[0] > v[1] else 1
        return [{"T": pose(refined[pick]), "w": 1.0}]

    # hedge: split weight by correlation score (a near-tie -> ~50/50)
    w0 = round(s0 / (s0 + s1), WEIGHT_DECIMALS)
    w1 = round(1.0 - w0, WEIGHT_DECIMALS)
    return [{"T": pose(refined[0]), "w": w0}, {"T": pose(refined[1]), "w": w1}]


_CTX = {}


def _init_worker(map_path, x_min, y_min, length, width, slice_bands, slice_weights,
                 query_half_extent_m, scenarios, depth_model):
    world = np.asarray(o3d.io.read_point_cloud(map_path).points)
    _CTX.update(scenarios=scenarios,
                 map_points=(world - np.array([x_min, y_min, 0.0], dtype=np.float32)),
                 render_map=voxel_downsample(world, RENDER_VOXEL_M),
                 depth_session=load_session(depth_model),
                 x_min=x_min, y_min=y_min, length=length, width=width,
                 slice_bands=slice_bands, slice_weights=slice_weights,
                 query_half_extent_m=query_half_extent_m)


def _run_one(scenario_id):
    t0 = time.time()
    hyps = run_scenario(
        os.path.join(_CTX["scenarios"], scenario_id), _CTX["map_points"], _CTX["render_map"],
        _CTX["x_min"], _CTX["y_min"], _CTX["length"], _CTX["width"],
        _CTX["slice_bands"], _CTX["slice_weights"], _CTX["query_half_extent_m"],
        _CTX["depth_session"])
    return scenario_id, hyps, time.time() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--depth-model", default=DEFAULT_DEPTH_MODEL,
                        help="ONNX monocular depth model; fetch with tools/fetch_depth_model.sh")
    args = parser.parse_args()

    if not os.path.exists(args.depth_model):
        parser.error(f"depth model not found: {args.depth_model}\n"
                     f"run tools/fetch_depth_model.sh to download it")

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
                 query_half_extent_m, args.scenarios, args.depth_model)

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
        args.out + ".meta.json", method_name="bl_bbs_camera_depth",
        runtime_sec_total=time.time() - t_start,
        params={"resolution_m": RESOLUTION_M, "yaw_step_deg": YAW_STEP_DEG,
                "fine_yaw_step_deg": FINE_YAW_STEP_DEG, "fine_yaw_win_deg": FINE_YAW_WIN_DEG,
                "icp_crop_radius_m": ICP_CROP_RADIUS_M,
                "top_k": TOP_K, "tie_margin": TIE_MARGIN, "depth_gap": DEPTH_GAP,
                "camera_method": "monodepth_m2", "depth_width": DEPTH_WIDTH,
                "render_voxel_m": RENDER_VOXEL_M,
                "depth_model": os.path.basename(args.depth_model),
                "workers": workers, "cpu_sec_total": cpu_sec_total},
        n_scenarios=len(scenario_ids))
    print(f"wrote {args.out} ({len(scenario_ids)} scenarios)")


if __name__ == "__main__":
    main()