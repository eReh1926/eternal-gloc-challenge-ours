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
from common.ambiguity import (best_ceiling_candidate, build_ceiling_index, ceiling_alignment,
                              scan_ceiling_points, CEILING_TAU_M, OVERRIDE_DIST_M,
                              CEILING_CANDIDATE_MIN, CEILING_OVERRIDE_MARGIN)
from common.icp import refine_pose, crop_map_near
from common.orientation import dominant_normal, yaw_candidates_deg
from common.submission_writer import SubmissionWriter, write_submission_meta, pose_matrix_from_xy_yaw

RESOLUTION_M = 0.25
YAW_STEP_DEG = 3.0
# The 3-deg coarse grid never samples the true yaw more precisely than +-1.5 deg. At that
# mis-rotation a near-identical bay can beat the true one (scenario 000014), so after the
# coarse argmax we re-correlate on a fine yaw grid in a window around it (translation free
# to move) and keep whichever of the two passes scores higher. 0.0 disables the fine pass.
FINE_YAW_STEP_DEG = 0.5
FINE_YAW_WIN_DEG = 4.5
# The winning placement is a lattice point, so it can be up to half a 0.25 m cell from the true
# pose. Re-score the top two distinct peaks of the winning yaw at 0.1 m within +-0.2 m and keep
# the sharper one before ICP. This is a translation-only counterpart to the fine-yaw pass; the
# extra cost is a few rasterizations and dot products, no second FFT. None disables it.
REFINE_STEP_M = 0.1
REFINE_RADIUS_M = 0.2
REFINE_TOP_K = 2
# 3D ceiling re-rank: the binary BEV unions all heights, so adjacent rack rows and 90/180-deg
# flips score almost identically. The ceiling (trusses/lamps/HVAC) is the least repetitive
# structure in the map, so re-ranking the top distinct BEV peaks by how tightly the scan's
# ceiling points land on the map's separates them. The re-rank is expensive (a second top-K
# pass + KD-tree queries), so it only runs when the incumbent's own ceiling alignment is weak:
# at the true pose that alignment is high, at an aliased bay it is lower (the 7 residual
# failures sit at 0.69-0.89, true poses above 0.95). Recalibrated 0.98 -> 0.93 -> 0.90 on the
# 300-scenario split: 0.93 fired on a *correct* pose whose alias aligned better (000046,
# incumbent 0.903), so the gate now sits above the genuine failures' max (0.893) and below it.
CEILING_INCUMBENT_GATE = 0.90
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
                  map_orientation=None, refine_step_m: float = REFINE_STEP_M,
                  ceiling_tree=None, ceil_lo: float = None, ambiguity: bool = True,
                  info: dict = None):
    lidar_path = os.path.join(scenario_dir, "lidar.pcd")
    scan = np.asarray(o3d.io.read_point_cloud(lidar_path).points).astype(np.float32)

    yaw_candidates = _pruned_yaws(scan, map_orientation)

    # The slice bands are built from the MAP's z-extent (map frame), but lidar returns are in the
    # sensor's own frame (sensor at z=0, floor at ~-1 m). Feed the BEV match a map-frame copy so
    # each return lands in its true height band; ICP below keeps the raw scan and its
    # SENSOR_HEIGHT_M init, and the yaw estimate above is z-invariant.
    scan_map_frame = scan + np.array([0.0, 0.0, SENSOR_HEIGHT_M], dtype=np.float32)

    x, y, yaw, score, per_slice = match_scan_to_map(
        scan_map_frame, map_points, length, width, slice_bands, slice_weights,
        resolution=RESOLUTION_M, yaw_step_deg=YAW_STEP_DEG, query_half_extent_m=query_half_extent_m,
        fine_yaw_step_deg=FINE_YAW_STEP_DEG, fine_yaw_win_deg=FINE_YAW_WIN_DEG,
        yaw_candidates_deg=yaw_candidates,
        refine_step_m=refine_step_m, refine_radius_m=REFINE_RADIUS_M, refine_top_k=REFINE_TOP_K,
    )

    # 3D ceiling re-rank (see CEILING_INCUMBENT_GATE). The incumbent is already sub-cell refined;
    # an overridden candidate is a coarse 0.25 m placement and the ICP below refines it. The
    # candidate search bands the scan, so it gets the map-frame copy; the alignment signal lifts
    # raw scan z itself.
    if info is not None:
        info["ambiguity_override"] = False
        info["incumbent_ceiling_align"] = None
    if ambiguity and ceiling_tree is not None and ceil_lo is not None:
        scan_ceil = scan_ceiling_points(scan, ceil_lo)
        incumbent_align = ceiling_alignment(scan_ceil, ceiling_tree, x, y, yaw, CEILING_TAU_M)
        if info is not None:
            info["incumbent_ceiling_align"] = incumbent_align
        if incumbent_align < CEILING_INCUMBENT_GATE:
            cand = best_ceiling_candidate(
                scan_map_frame, map_points, length, width, slice_bands, slice_weights,
                query_half_extent_m, scan_ceil, ceiling_tree, tau=CEILING_TAU_M,
                yaw_candidates_deg=yaw_candidates)
            if (cand is not None and cand[3] >= CEILING_CANDIDATE_MIN
                    and np.hypot(cand[0] - x, cand[1] - y) > OVERRIDE_DIST_M
                    and cand[3] > incumbent_align + CEILING_OVERRIDE_MARGIN):
                x, y, yaw = float(cand[0]), float(cand[1]), float(cand[2])
                if info is not None:
                    info["ambiguity_override"] = True

    local_map = crop_map_near(map_points, x, y, ICP_CROP_RADIUS_M)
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
                  query_half_extent_m, scenarios, map_orientation, refine_step_m, ambiguity):
    map_points = np.asarray(o3d.io.read_point_cloud(map_path).points).astype(np.float32)
    shifted = map_points - np.array([x_min, y_min, 0.0], dtype=np.float32)
    ceil_lo = float(slice_bands[-1][0])
    ceiling_tree = build_ceiling_index(shifted, ceil_lo) if ambiguity else None
    _CTX.update(scenarios=scenarios, map_points=shifted,
                length=length, width=width, slice_bands=slice_bands,
                slice_weights=slice_weights, query_half_extent_m=query_half_extent_m,
                map_orientation=map_orientation, refine_step_m=refine_step_m,
                ceiling_tree=ceiling_tree, ceil_lo=ceil_lo, ambiguity=ambiguity)


def _run_one(scenario_id: str):
    t0 = time.time()
    info = {}
    result = run_scenario(
        os.path.join(_CTX["scenarios"], scenario_id), _CTX["map_points"],
        _CTX["length"], _CTX["width"], _CTX["slice_bands"], _CTX["slice_weights"],
        _CTX["query_half_extent_m"], _CTX["map_orientation"],
        refine_step_m=_CTX["refine_step_m"], ceiling_tree=_CTX["ceiling_tree"],
        ceil_lo=_CTX["ceil_lo"], ambiguity=_CTX["ambiguity"], info=info)
    return (scenario_id, *result, time.time() - t0, info)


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
    parser.add_argument("--no-refine", action="store_true",
                         help="disable the sub-cell (0.1 m) translation refinement of the top-2 "
                              "BEV peaks (the pre-refinement behaviour: 0.25 m lattice answer)")
    parser.add_argument("--no-ambiguity", action="store_true",
                         help="disable the 3D ceiling-alignment candidate re-rank (the "
                              "pre-ambiguity behaviour: bare BEV + ICP)")
    args = parser.parse_args()
    refine_step_m = None if args.no_refine else REFINE_STEP_M
    ambiguity = not args.no_ambiguity

    map_pcd = o3d.io.read_point_cloud(args.map)
    map_points = np.asarray(map_pcd.points).astype(np.float32)
    x_min, x_max = float(map_points[:, 0].min()), float(map_points[:, 0].max())
    y_min, y_max = float(map_points[:, 1].min()), float(map_points[:, 1].max())
    z_min, z_max = float(map_points[:, 2].min()), float(map_points[:, 2].max())
    length, width = x_max - x_min, y_max - y_min
    # match_scan_to_map assumes map origin (0, 0); shift points so the map's min corner sits there
    map_points = map_points - np.array([x_min, y_min, 0.0], dtype=np.float32)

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

    writer = SubmissionWriter(args.out)
    scenario_ids = sorted(d for d in os.listdir(args.scenarios)
                           if os.path.isdir(os.path.join(args.scenarios, d)))

    workers = args.workers if args.workers > 0 else (os.cpu_count() or 1)
    workers = max(1, min(workers, len(scenario_ids)))
    init_args = (args.map, x_min, y_min, length, width, slice_bands, slice_weights,
                 query_half_extent_m, args.scenarios, map_orientation, refine_step_m, ambiguity)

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

    cpu_sec_total = sum(r[-2] for r in results)
    n_pruned = sum(1 for r in results if r[-3])
    n_override = sum(1 for r in results if r[-1].get("ambiguity_override"))
    for scenario_id, x, y, yaw, score, fitness, per_slice, pruned, elapsed, info in results:
        # answers are in the ORIGINAL map frame (undo the shift above)
        T = pose_matrix_from_xy_yaw(x + x_min, y + y_min, yaw, z=SENSOR_HEIGHT_M)
        writer.add(scenario_id, T, weight=1.0, k=0)
        print(f"{scenario_id}: pose=({x + x_min:.2f}, {y + y_min:.2f}, yaw={np.degrees(yaw):.1f}deg) "
              f"score={score:.1f} icp_fitness={fitness:.2f} slices={[f'{s:.1f}' for s in per_slice]} "
              f"{'reranked ' if info.get('ambiguity_override') else ''}"
              f"{'pruned' if pruned else 'full-sweep'} ({elapsed:.1f}s)")

    writer.write()
    write_submission_meta(
        args.out + ".meta.json", method_name="bl_bbs", runtime_sec_total=time.time() - t_start,
        params={"resolution_m": RESOLUTION_M, "yaw_step_deg": YAW_STEP_DEG,
                "fine_yaw_step_deg": FINE_YAW_STEP_DEG, "fine_yaw_win_deg": FINE_YAW_WIN_DEG,
                "refine_step_m": refine_step_m, "refine_radius_m": REFINE_RADIUS_M,
                "refine_top_k": REFINE_TOP_K,
                "ambiguity_rerank": ambiguity,
                "ambiguity_overrides": n_override,
                "ceiling_incumbent_gate": CEILING_INCUMBENT_GATE,
                "icp_crop_radius_m": ICP_CROP_RADIUS_M, "slice_weights": slice_weights,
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
