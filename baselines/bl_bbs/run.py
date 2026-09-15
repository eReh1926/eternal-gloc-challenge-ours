#!/usr/bin/env python3
"""B1 baseline: multi-slice 2D correlative matching (an exhaustive FFT-accelerated SE(2) search
standing in for branch-and-bound) plus point-to-plane ICP refinement.

Usage: run.py --scenarios <dir_root> --map <prior_map.pcd> --out <submission.txt>
"""

import argparse
import multiprocessing
import os
import sys
import time

import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.bev import build_slice_bands, match_scan_to_map
from common.icp import refine_pose, crop_map_local
from common.orientation import dominant_normal, yaw_candidates_deg
from common.pcd_io import read_points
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

# In a Manhattan building the map's walls fall into two orthogonal families, so the scan's yaw
# relative to the map is pinned to within a multiple of 90 deg by matching one dominant wall
# normal (see common/orientation.py). That replaces the 120-hypothesis coarse yaw grid with 4
# candidates and drops the coarse correlation count from 600 to 20. This is a COMPUTE change,
# not an accuracy one: selection is already perfect (SR@fine 40/40) and the fine pass above
# already fixed the only miss (000014), so there is no accuracy headroom left to win.
#
# Every estimate is gated; a gate failure falls back to the full 120-yaw sweep, which is the
# shipped behaviour, so the worst case costs only the estimate itself.
ORIENT_PRUNE = True
# The map estimate is taken once, from a seeded subsample: the projection sweep costs one
# histogram per angle, so 8.8 M points would spend seconds there for a normal the dev split
# cannot distinguish from the 200 k-point one. Both values are recorded in meta.json so a
# graded run's orientation input is not an unexplainable artifact of one random seed.
ORIENT_MAP_SUBSAMPLE_CAP = 200_000
ORIENT_MAP_SUBSAMPLE_SEED = 0


def _pruned_yaws(scan: np.ndarray, map_orientation):
    """This scan's four 90-deg-spaced yaw hypotheses, or None to run the full coarse sweep.

    None whenever the estimate cannot be trusted: no map orientation (the map failed its own
    gate), or a scan whose normal does not clear the gate. A bad pair of normals puts all four
    candidates in the wrong place, which is strictly worse than paying for the sweep -- and the
    sweep is exactly the shipped behaviour -- so failing closed here bounds the downside at the
    cost of the estimate itself."""
    if map_orientation is None:
        return None
    scan_orientation = dominant_normal(scan)
    if not scan_orientation.ok:
        return None
    return yaw_candidates_deg(map_orientation.normal_deg, scan_orientation.normal_deg)


def run_scenario(scenario_dir: str, map_points: np.ndarray, length: float, width: float,
                  slice_bands, slice_weights, query_half_extent_m: float,
                  map_orientation=None, icp_crop_radius_m: float = None, map_origin=(0.0, 0.0)):
    lidar_path = os.path.join(scenario_dir, "lidar.pcd")
    scan = np.asarray(o3d.io.read_point_cloud(lidar_path).points)
    crop_radius = ICP_CROP_RADIUS_M if icp_crop_radius_m is None else icp_crop_radius_m

    yaw_candidates = _pruned_yaws(scan, map_orientation)

    x, y, yaw, score, per_slice = match_scan_to_map(
        scan, map_points, length, width, slice_bands, slice_weights,
        resolution=RESOLUTION_M, yaw_step_deg=YAW_STEP_DEG, query_half_extent_m=query_half_extent_m,
        fine_yaw_step_deg=FINE_YAW_STEP_DEG, fine_yaw_win_deg=FINE_YAW_WIN_DEG,
        yaw_candidates_deg=yaw_candidates, map_origin=map_origin,
    )

    # x, y are map-grid-local; crop_map_local takes the world-frame crop and returns it local
    local_map = crop_map_local(map_points, x, y, crop_radius, map_origin)
    if local_map.shape[0] > 100:
        x, y, yaw, fitness = refine_pose(scan, local_map, x, y, yaw, init_z=SENSOR_HEIGHT_M)
    else:
        fitness = 0.0

    return x, y, yaw, score, fitness, per_slice, yaw_candidates is not None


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


def _init_worker(map_path, x_min, y_min, length, width, slice_bands, slice_weights,
                  query_half_extent_m, scenarios, map_orientation, icp_crop_radius_m):
    # float32 xyz-only read: the map's baked-in normals and Open3D's float64 upcast both cost
    # memory the search never touches (see common/pcd_io). The map is kept UNSHIFTED and its
    # min corner passed as map_origin, so no coordinate is rewritten (bit-exact vs float64).
    map_points = read_points(map_path)
    _CTX.update(scenarios=scenarios, map_points=map_points,
                map_origin=(x_min, y_min),
                length=length, width=width, slice_bands=slice_bands,
                slice_weights=slice_weights, query_half_extent_m=query_half_extent_m,
                map_orientation=map_orientation, icp_crop_radius_m=icp_crop_radius_m)


def _run_one(scenario_id: str):
    t0 = time.time()
    result = run_scenario(
        os.path.join(_CTX["scenarios"], scenario_id), _CTX["map_points"],
        _CTX["length"], _CTX["width"], _CTX["slice_bands"], _CTX["slice_weights"],
        _CTX["query_half_extent_m"], _CTX["map_orientation"], _CTX["icp_crop_radius_m"],
        _CTX["map_origin"])
    return (scenario_id, *result, time.time() - t0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=0,
                         help="parallel scenario workers (0 = all cores, 1 = sequential)")
    parser.add_argument("--no-orient-prune", action="store_true",
                         help="disable orientation-pruned yaw search and run the full "
                              "120-hypothesis coarse sweep (the pre-pruning behaviour)")
    parser.add_argument("--icp-crop-radius", type=float, default=ICP_CROP_RADIUS_M,
                         help="map points within this radius feed point-to-plane ICP; cost grows "
                              "~r^2 (5 m is the original baseline, 10 m the accuracy knee)")
    args = parser.parse_args()

    map_points = read_points(args.map)
    # all downstream scalars stay float64/Python floats so the band edges and shift are the
    # same numbers the float64 path produced, independent of the map array's storage dtype
    x_min, x_max = float(map_points[:, 0].min()), float(map_points[:, 0].max())
    y_min, y_max = float(map_points[:, 1].min()), float(map_points[:, 1].max())
    z_min, z_max = float(map_points[:, 2].min()), float(map_points[:, 2].max())
    length, width = x_max - x_min, y_max - y_min
    # The map stays unshifted at full float32 precision; (x_min, y_min) is passed to the search
    # as the grid origin instead. Rewriting every coordinate would round it, which perturbs ICP.

    slice_bands, slice_weights = build_slice_bands(z_min, z_max)
    # cap the 70 m lidar range so small maps still leave room for the correlation search (see match_scan_to_map)
    query_half_extent_m = min(75.0, min(length, width) / 2.5)

    # Estimated ONCE here, never per scenario: a projection sweep over the full 8.8 M-point map
    # costs seconds, and paying that inside the scenario loop would swamp what the pruning saves
    # (subsampled to 200 k it is 0.23 s, once). The estimate is also translation-robust, so the
    # origin shift just applied above is irrelevant to it.
    map_orientation = dominant_normal(
        map_points, max_points=ORIENT_MAP_SUBSAMPLE_CAP,
        seed=ORIENT_MAP_SUBSAMPLE_SEED) if (ORIENT_PRUNE and not args.no_orient_prune) else None
    if map_orientation is not None:
        if map_orientation.ok and map_orientation.is_manhattan:
            print(f"map wall normal {map_orientation.normal_deg:.1f} deg (contrast "
                  f"{map_orientation.contrast:.1f}x, orthogonal {map_orientation.orthogonal_contrast:.1f}x)")
        else:
            print(f"orientation pruning off: map normal contrast {map_orientation.contrast:.1f}x "
                  f"with orthogonal family {map_orientation.orthogonal_contrast:.1f}x "
                  f"does not clear the gate (mod-90 needs a Manhattan map)")
            map_orientation = None
    # The parent only needed the map for its bounds and the one-off orientation estimate; every
    # worker re-reads it from --map. Holding a float32 copy here is ~105 MB of dead weight.
    del map_points

    writer = SubmissionWriter(args.out)
    scenario_ids = sorted(d for d in os.listdir(args.scenarios)
                           if os.path.isdir(os.path.join(args.scenarios, d)))

    workers = args.workers if args.workers > 0 else (os.cpu_count() or 1)
    workers = max(1, min(workers, len(scenario_ids)))
    init_args = (args.map, x_min, y_min, length, width, slice_bands, slice_weights,
                 query_half_extent_m, args.scenarios, map_orientation, args.icp_crop_radius)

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
    n_pruned = sum(1 for r in results if r[-2])
    for scenario_id, x, y, yaw, score, fitness, per_slice, pruned, elapsed in results:
        # answers are in the ORIGINAL map frame (undo the shift above)
        T = pose_matrix_from_xy_yaw(x + x_min, y + y_min, yaw, z=SENSOR_HEIGHT_M)
        writer.add(scenario_id, T, weight=1.0, k=0)
        print(f"{scenario_id}: pose=({x + x_min:.2f}, {y + y_min:.2f}, yaw={np.degrees(yaw):.1f}deg) "
              f"score={score:.1f} icp_fitness={fitness:.2f} slices={[f'{s:.1f}' for s in per_slice]} "
              f"{'pruned' if pruned else 'full-sweep'} ({elapsed:.1f}s)")

    writer.write()
    write_submission_meta(
        args.out + ".meta.json", method_name="bl_bbs", runtime_sec_total=time.time() - t_start,
        params={"resolution_m": RESOLUTION_M, "yaw_step_deg": YAW_STEP_DEG,
                "fine_yaw_step_deg": FINE_YAW_STEP_DEG, "fine_yaw_win_deg": FINE_YAW_WIN_DEG,
                "icp_crop_radius_m": args.icp_crop_radius, "slice_weights": slice_weights,
                "orient_prune": map_orientation is not None,
                "orient_pruned_scenarios": n_pruned,
                "orient_map_subsample_cap": ORIENT_MAP_SUBSAMPLE_CAP,
                "orient_map_subsample_seed": ORIENT_MAP_SUBSAMPLE_SEED,
                 "workers": workers, "cpu_sec_total": cpu_sec_total},
        n_scenarios=len(scenario_ids),
    )
    print(f"wrote {args.out} ({len(scenario_ids)} scenarios)")


if __name__ == "__main__":
    main()
