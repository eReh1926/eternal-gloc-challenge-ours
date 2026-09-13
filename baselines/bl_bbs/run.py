#!/usr/bin/env python3
"""B1 baseline: multi-slice 2D correlative matching (an exhaustive FFT-accelerated SE(2) search
standing in for branch-and-bound) plus point-to-plane ICP refinement.

Usage: run.py --scenarios <dir_root> --map <prior_map.pcd> --out <submission.txt>
"""

import argparse
import multiprocessing
from multiprocessing.shared_memory import SharedMemory
from scipy.spatial import cKDTree
import os
import sys
import time

import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.bev import build_slice_bands, match_scan_to_map, rasterize_slice, precompute_map_fft
from common.icp import refine_pose
from common.submission_writer import SubmissionWriter, write_submission_meta, pose_matrix_from_xy_yaw

RESOLUTION_M = 0.25
YAW_STEP_DEG = 3.0
# The 3-deg coarse grid never samples the true yaw more precisely than +-1.5 deg. At that
# mis-rotation a near-identical bay can beat the true one (scenario 000014), so after the
# coarse argmax we re-correlate on a fine yaw grid in a window around it (translation free
# to move) and keep whichever of the two passes scores higher. 0.0 disables the fine pass.
FINE_YAW_STEP_DEG = 0.5
FINE_YAW_WIN_DEG = 4.5
# 5 m was too small a context window for ICP to constrain the fit. Point-to-plane ICP is only
# pinned where surface normals span several orientations, and a 5 m disc around a warehouse
# pose is mostly one flat floor, so the solution slides (scenario 000036 lands 0.175 m / 2.4 deg
# off). A dev sweep over 5/7.5/10/15/20/25/30/40 m is monotone in score (99.510 -> 99.857) but
# ICP cost grows ~r^2 (124 -> 2926 ms/scenario); 10 m is the knee: +0.297 score for +2.7% runtime.
ICP_CROP_RADIUS_M = 10.0
SENSOR_HEIGHT_M = 1.0  # fixed rig height (see docs/SENSORS.md); ICP needs
                       # this as initial Z to find correspondences


def run_scenario(scenario_dir: str, map_points: np.ndarray, map_covariances: np.ndarray, kdtree, nx: int, ny: int, map_ffts: list, length: float, width: float,
                  slice_bands, slice_weights, query_half_extent_m: float):
    lidar_path = os.path.join(scenario_dir, "lidar.pcd")
    scan = np.asarray(o3d.io.read_point_cloud(lidar_path).points)

    x, y, yaw, score, per_slice = match_scan_to_map(
        scan, nx, ny, map_ffts, length, width, slice_bands, slice_weights,
        resolution=RESOLUTION_M, yaw_step_deg=YAW_STEP_DEG, query_half_extent_m=query_half_extent_m,
        fine_yaw_step_deg=FINE_YAW_STEP_DEG, fine_yaw_win_deg=FINE_YAW_WIN_DEG,
    )

    idx = kdtree.query_ball_point([x, y], r=ICP_CROP_RADIUS_M)
    local_map = map_points[idx]
    if local_map.shape[0] > 100:
        local_covariances = map_covariances[idx] if map_covariances is not None and map_covariances.shape[0] > 0 else None
        x, y, yaw, fitness = refine_pose(scan, local_map, local_covariances, x, y, yaw, init_z=SENSOR_HEIGHT_M)
    else:
        fitness = 0.0

    return x, y, yaw, score, fitness, per_slice


# Scenarios are independent and numpy's FFT is single-threaded, so a
# sequential run leaves every core but one idle.
#
# Workers start via "spawn" and load the map themselves rather than
# inheriting it through fork. Inheriting is tempting, copy-on-write would
# share the 9 M-point map for free, but the parent has already used Open3D
# by then, and forking a process with live thread pools gives the child locks
# whose owning threads do not exist in it. Confirmed here: every fork worker
# completed its scenario, then hung forever at pool teardown. Re-reading the
# map costs a few seconds per worker and cannot deadlock. Same shape as
# generate_dataset._init_worker in the datagen package.
_CTX = {}


def _init_worker(map_points_shm_name, map_points_shape, map_points_dtype,
                 map_covariances_shm_name, map_covariances_shape, map_covariances_dtype,
                 map_ffts_info, nx, ny, x_min, y_min, length, width, slice_bands, slice_weights,
                 query_half_extent_m, scenarios):
    shm_map_points = SharedMemory(name=map_points_shm_name)
    map_points = np.ndarray(map_points_shape, dtype=map_points_dtype, buffer=shm_map_points.buf)

    shm_map_covariances = SharedMemory(name=map_covariances_shm_name)
    map_covariances = np.ndarray(map_covariances_shape, dtype=map_covariances_dtype, buffer=shm_map_covariances.buf)
    
    map_ffts = []
    shms = [shm_map_points, shm_map_covariances]
    for (name, shape, dtype), map_shape, pad in map_ffts_info:
        shm = SharedMemory(name=name)
        shms.append(shm)
        arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        map_ffts.append((arr, map_shape, pad))
        
    kdtree = cKDTree(map_points[:, :2])
    
    _CTX.update(scenarios=scenarios, map_points=map_points, map_covariances=map_covariances, kdtree=kdtree,
                nx=nx, ny=ny, map_ffts=map_ffts,
                length=length, width=width, slice_bands=slice_bands,
                slice_weights=slice_weights, query_half_extent_m=query_half_extent_m,
                shms=shms) # Keep SharedMemory references alive


def _run_one(scenario_id: str):
    # ADD THIS LINE: Force Docker to print the ID the exact moment the worker starts it
    print(f"Started processing scenario: {scenario_id}...", flush=True)
    
    t0 = time.time()
    result = run_scenario(
        os.path.join(_CTX["scenarios"], scenario_id), _CTX["map_points"], _CTX["map_covariances"], _CTX["kdtree"],
        _CTX["nx"], _CTX["ny"], _CTX["map_ffts"],
        _CTX["length"], _CTX["width"], _CTX["slice_bands"], _CTX["slice_weights"],
        _CTX["query_half_extent_m"])
    return (scenario_id, *result, time.time() - t0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=0,
                         help="parallel scenario workers (0 = all cores, 1 = sequential)")
    args = parser.parse_args()

    map_pcd = o3d.io.read_point_cloud(args.map)
    if not map_pcd.has_covariances():
        map_pcd.estimate_covariances(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.5, max_nn=30))
    map_covariances = np.asarray(map_pcd.covariances)
    map_points = np.asarray(map_pcd.points)
    x_min, x_max = map_points[:, 0].min(), map_points[:, 0].max()
    y_min, y_max = map_points[:, 1].min(), map_points[:, 1].max()
    z_min, z_max = map_points[:, 2].min(), map_points[:, 2].max()
    length, width = x_max - x_min, y_max - y_min
    # match_scan_to_map assumes map origin (0, 0); shift points so the map's min corner sits there
    map_points = map_points - np.array([x_min, y_min, 0.0])

    slice_bands, slice_weights = build_slice_bands(z_min, z_max)
    # cap the 70 m lidar range so small maps still leave room for the correlation search (see match_scan_to_map)
    query_half_extent_m = min(75.0, min(length, width) / 2.5)

    qn = max(1, int(np.ceil(2 * query_half_extent_m / RESOLUTION_M)))
    map_grids = [rasterize_slice(map_points, 0.0, 0.0, length, width, RESOLUTION_M, z_lo, z_hi).grid
                 for z_lo, z_hi in slice_bands]
    nx, ny = map_grids[0].shape
    map_ffts = [precompute_map_fft(g, qn, qn) for g in map_grids]

    shms = []
    def create_shm(arr):
        shm = SharedMemory(create=True, size=arr.nbytes)
        shms.append(shm)
        shared_arr = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
        shared_arr[:] = arr[:]
        return shm.name, arr.shape, arr.dtype

    try:
        map_points_shm_name, map_points_shape, map_points_dtype = create_shm(map_points)
        map_covariances_shm_name, map_covariances_shape, map_covariances_dtype = create_shm(map_covariances)
        
        map_ffts_info = []
        for map_f, map_shape, pad in map_ffts:
            name, shape, dtype = create_shm(map_f)
            map_ffts_info.append(((name, shape, dtype), map_shape, pad))

        writer = SubmissionWriter(args.out)
        scenario_ids = sorted(d for d in os.listdir(args.scenarios)
                               if os.path.isdir(os.path.join(args.scenarios, d)))

        workers = args.workers if args.workers > 0 else (os.cpu_count() or 1)
        workers = max(1, min(workers, len(scenario_ids)))
        init_args = (map_points_shm_name, map_points_shape, map_points_dtype,
                     map_covariances_shm_name, map_covariances_shape, map_covariances_dtype,
                     map_ffts_info, nx, ny, x_min, y_min, length, width, slice_bands, slice_weights,
                     query_half_extent_m, args.scenarios)

        t_start = time.time()
        if workers == 1:
            _init_worker(*init_args)
            results = [_run_one(sid) for sid in scenario_ids]
        else:
            # map() keeps results in scenario order, so the submission is
            # identical to the sequential one regardless of worker count
            ctx = multiprocessing.get_context("spawn")
            with ctx.Pool(workers, initializer=_init_worker, initargs=init_args) as pool:
                results = pool.map(_run_one, scenario_ids)

        cpu_sec_total = sum(r[-1] for r in results)
        for scenario_id, x, y, yaw, score, fitness, per_slice, elapsed in results:
            # answers are in the ORIGINAL map frame (undo the shift above)
            T = pose_matrix_from_xy_yaw(x + x_min, y + y_min, yaw, z=SENSOR_HEIGHT_M)
            writer.add(scenario_id, T, weight=1.0, k=0)
            print(f"{scenario_id}: pose=({x + x_min:.2f}, {y + y_min:.2f}, yaw={np.degrees(yaw):.1f}deg) "
                  f"score={score:.1f} icp_fitness={fitness:.2f} slices={[f'{s:.1f}' for s in per_slice]} "
                  f"({elapsed:.1f}s)")

        writer.write()
        write_submission_meta(
            args.out + ".meta.json", method_name="bl_bbs", runtime_sec_total=time.time() - t_start,
            params={"resolution_m": RESOLUTION_M, "yaw_step_deg": YAW_STEP_DEG,
                    "fine_yaw_step_deg": FINE_YAW_STEP_DEG, "fine_yaw_win_deg": FINE_YAW_WIN_DEG,
                    "icp_crop_radius_m": ICP_CROP_RADIUS_M, "slice_weights": slice_weights,
                     "workers": workers, "cpu_sec_total": cpu_sec_total},
            n_scenarios=len(scenario_ids),
        )
        print(f"wrote {args.out} ({len(scenario_ids)} scenarios)")
    finally:
        for shm in shms:
            shm.close()
            try:
                shm.unlink()
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    main()
