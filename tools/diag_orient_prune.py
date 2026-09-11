#!/usr/bin/env python3
"""Measure orientation-pruned yaw search against the full 120-yaw sweep over the dev split.

The estimator in baselines/common/orientation.py pins the scan's yaw to four 90-deg-spaced
candidates in a Manhattan building, so the coarse pass has 4 hypotheses to try instead of 120.
This script is the evidence for the acceptance claim, which is SPEED WITH SCORE PARITY -- not an
accuracy change, because selection is already perfect (SR@fine 40/40) and the fine pass already
fixed the only miss (000014).

Per scenario it reports, for both configurations: the coarse yaw and score, the correlate count,
the coarse-search wall-clock, the post-ICP error against ground truth, and whether the four
candidates actually contained the truth. Aggregates at the end give the parity and compute deltas.

Two things it deliberately checks rather than assumes:

  - the estimator residual against ground truth, so the ~0.3 deg claim is re-derived here
    instead of quoted from a throwaway prototype;
  - the yaw delta between the two configurations' coarse winners. A delta near +-90 deg means the
    4-way argmax picked the wrong wall family -- the one failure the estimator's own gate cannot
    see, and the only way this change can be catastrophically worse than the baseline.

Usage:
  python3.12 tools/diag_orient_prune.py --map map/prior_map.pcd --scenarios scenarios/dev/A \
      --gt scenarios/dev/gt/A.txt [--out results/orient_prune.json]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import open3d as o3d

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "baselines", "common"))
sys.path.insert(0, os.path.join(ROOT, "eval"))

from bev import build_slice_bands, match_scan_to_map                    # noqa: E402
from icp import refine_pose, crop_map_near                              # noqa: E402
from orientation import dominant_normal, yaw_candidates_deg             # noqa: E402
from metrics import (pose_error, bounded_loss, kitti_line_to_matrix,    # noqa: E402
                     S_FINE_TRANS_M, S_FINE_ROT_DEG,
                     S_COARSE_TRANS_M, S_COARSE_ROT_DEG)
from submission_writer import pose_matrix_from_xy_yaw                   # noqa: E402

RESOLUTION_M = 0.25
YAW_STEP_DEG = 3.0
FINE_YAW_STEP_DEG = 0.5
FINE_YAW_WIN_DEG = 4.5
ICP_CROP_RADIUS_M = 10.0
SENSOR_HEIGHT_M = 1.0
ORIENT_MAP_SUBSAMPLE_CAP = 200_000
ORIENT_MAP_SUBSAMPLE_SEED = 0


def _circ_deg(delta_deg):
    """Wrap an angle difference into (-180, 180]."""
    return abs((delta_deg + 180.0) % 360.0 - 180.0)


def _circ90_deg(a_deg, b_deg):
    """Distance between two half-turn directions, in degrees (0..90).

    Wall normals are defined mod 180, and the family match is only good mod 90, so a residual
    here is a mod-90 quantity. Wrapping it with _circ_deg would report a residual of -0.3 deg as
    89.7, which looks like a failure rather than the near-perfect agreement it is."""
    d = abs((a_deg - b_deg) % 90.0)
    return min(d, 90.0 - d)


def _n_fine_yaws(centre_deg):
    """How many yaws the fine pass evaluates: the +-window at the fine step, minus the centre
    the coarse pass already scored. Mirrors the arange in bev.match_scan_to_map."""
    fine = np.arange(centre_deg - FINE_YAW_WIN_DEG, centre_deg + FINE_YAW_WIN_DEG
                     + FINE_YAW_STEP_DEG / 2, FINE_YAW_STEP_DEG)
    return int((np.abs(fine - centre_deg) > 1e-9).sum())


def _refine_and_score(scan, mp, coarse, gt_T, x_min, y_min):
    """ICP-refine a coarse pose and score it the way eval/score.py does."""
    x, y, yaw, _score, _ = coarse
    local = crop_map_near(mp, x, y, ICP_CROP_RADIUS_M)
    if local.shape[0] > 100:
        x, y, yaw, _fitness = refine_pose(scan, local, x, y, yaw, init_z=SENSOR_HEIGHT_M)
    T = pose_matrix_from_xy_yaw(x + x_min, y + y_min, yaw, z=SENSOR_HEIGHT_M)
    e_t, e_r = pose_error(gt_T, T)
    return {"x": x, "y": y, "yaw_deg": math.degrees(yaw) % 360.0,
            "e_t": e_t, "e_r": e_r, "loss": bounded_loss(e_t, e_r),
            "fine": bool(e_t <= S_FINE_TRANS_M and e_r <= S_FINE_ROT_DEG),
            "coarse": bool(e_t <= S_COARSE_TRANS_M and e_r <= S_COARSE_ROT_DEG)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    gt = {}
    for line in open(args.gt):
        f = line.split()
        if f:
            gt[f[0]] = kitti_line_to_matrix([float(v) for v in f[1:13]])

    mp = np.asarray(o3d.io.read_point_cloud(args.map).points)
    x_min, y_min = mp[:, 0].min(), mp[:, 1].min()
    length = mp[:, 0].max() - x_min
    width = mp[:, 1].max() - y_min
    bands, weights = build_slice_bands(mp[:, 2].min(), mp[:, 2].max())
    mp = mp - np.array([x_min, y_min, 0.0])
    qhalf = min(75.0, min(length, width) / 2.5)

    t_map = time.time()
    map_est = dominant_normal(mp, max_points=ORIENT_MAP_SUBSAMPLE_CAP,
                              seed=ORIENT_MAP_SUBSAMPLE_SEED)
    map_est_time = time.time() - t_map
    map_ok = bool(map_est.ok and map_est.is_manhattan)
    print(f"map normal {map_est.normal_deg:.1f} deg from {map_est.n_points} pts in "
          f"{map_est_time:.2f}s  contrast {map_est.contrast:.1f}x  "
          f"orthogonal {map_est.orthogonal_contrast:.1f}x  "
          f"gate {'pass' if map_ok else 'FAIL'}")

    ids = sorted(d for d in os.listdir(args.scenarios)
                 if os.path.isdir(os.path.join(args.scenarios, d)))
    n_coarse_full = len(np.arange(0.0, 2 * np.pi, np.radians(YAW_STEP_DEG)))

    rows = []
    t_all = time.time()
    for n, sid in enumerate(ids, 1):
        scan = np.asarray(o3d.io.read_point_cloud(
            os.path.join(args.scenarios, sid, "lidar.pcd")).points)
        T_gt = gt[sid]
        yaw_true = math.degrees(math.atan2(T_gt[1, 0], T_gt[0, 0])) % 360.0

        t_est = time.time()
        scan_est = dominant_normal(scan)
        scan_est_time = time.time() - t_est

        candidates = None
        if not map_ok:
            reason = "map gate"
        elif not scan_est.ok:
            reason = f"scan gate (contrast {scan_est.contrast:.1f}x, {scan_est.n_points} pts)"
        else:
            candidates = yaw_candidates_deg(map_est.normal_deg, scan_est.normal_deg)
            reason = "pruned"

        t = time.time()
        full = match_scan_to_map(
            scan, mp, length, width, bands, weights, resolution=RESOLUTION_M,
            yaw_step_deg=YAW_STEP_DEG, query_half_extent_m=qhalf,
            fine_yaw_step_deg=FINE_YAW_STEP_DEG, fine_yaw_win_deg=FINE_YAW_WIN_DEG)
        full_time = time.time() - t

        t = time.time()
        pruned = match_scan_to_map(
            scan, mp, length, width, bands, weights, resolution=RESOLUTION_M,
            yaw_step_deg=YAW_STEP_DEG, query_half_extent_m=qhalf,
            fine_yaw_step_deg=FINE_YAW_STEP_DEG, fine_yaw_win_deg=FINE_YAW_WIN_DEG,
            yaw_candidates_deg=candidates)
        pruned_time = time.time() - t

        full_deg = math.degrees(full[2]) % 360.0
        pruned_deg = math.degrees(pruned[2]) % 360.0
        n_coarse_pruned = n_coarse_full if candidates is None else len(candidates)
        n_fine = _n_fine_yaws(full_deg)

        row = {
            "sid": sid, "yaw_true_deg": yaw_true, "gate": reason,
            "scan_est_contrast": scan_est.contrast, "scan_est_points": scan_est.n_points,
            "scan_est_time": scan_est_time,
            "scan_normal_deg": scan_est.normal_deg,
            "basis_residual_deg": None if candidates is None else _circ90_deg(
                (scan_est.normal_deg + yaw_true) % 90.0, map_est.normal_deg % 90.0),
            "err_to_candidate_deg": None if candidates is None else min(
                _circ_deg(yaw_true - float(c)) for c in candidates),
            "full": {"yaw_deg": full_deg, "score": full[3], "t": full_time,
                     "correlates": (n_coarse_full + n_fine) * len(bands),
                     **_refine_and_score(scan, mp, full, T_gt, x_min, y_min)},
            "pruned": {"yaw_deg": pruned_deg, "score": pruned[3], "t": pruned_time,
                       "correlates": (n_coarse_pruned + n_fine) * len(bands),
                       **_refine_and_score(scan, mp, pruned, T_gt, x_min, y_min)},
        }
        row["yaw_delta_deg"] = _circ_deg(pruned_deg - full_deg)
        row["branch_diverged"] = bool(row["yaw_delta_deg"] > 45.0)
        rows.append(row)

        flag = "PRUNE" if candidates is not None else "FALL "
        warn = "  <-- BRANCH DIVERGED" if row["branch_diverged"] else ""
        print(f"  [{n:>2}/{len(ids)}] {sid} {flag} yaw_true={yaw_true:6.1f} "
              f"full={full_deg:6.1f} pruned={pruned_deg:6.1f} "
              f"dYaw={row['yaw_delta_deg']:5.1f} "
              f"L {row['full']['loss']:.4f}->{row['pruned']['loss']:.4f}{warn}")

    def agg(key):
        losses = [r[key]["loss"] for r in rows]
        return {
            "score": 100.0 * (1.0 - sum(losses) / len(losses)),
            "loss_sum": sum(losses),
            "sr_fine": sum(r[key]["fine"] for r in rows),
            "sr_coarse": sum(r[key]["coarse"] for r in rows),
            "correlates": sum(r[key]["correlates"] for r in rows),
            "search_sec": sum(r[key]["t"] for r in rows),
        }

    full_agg, pruned_agg = agg("full"), agg("pruned")
    n_pruned = sum(1 for r in rows if r["gate"] == "pruned")
    est_sec = sum(r["scan_est_time"] for r in rows)

    print(f"\n=== SUMMARY ({len(rows)} scenarios, {time.time()-t_all:.0f}s wall) ===")
    print(f"  pruned {n_pruned}/{len(rows)}   fell back {len(rows)-n_pruned}")
    for label, a in (("full  ", full_agg), ("pruned", pruned_agg)):
        print(f"  {label}: score {a['score']:.4f}  sumL {a['loss_sum']:.5f}  "
              f"SR@fine {a['sr_fine']}/{len(rows)}  SR@coarse {a['sr_coarse']}/{len(rows)}  "
              f"correlates {a['correlates']}  search {a['search_sec']:.1f}s")
    print(f"  correlate ratio {full_agg['correlates']/max(pruned_agg['correlates'],1):.2f}x   "
          f"search-time ratio {full_agg['search_sec']/max(pruned_agg['search_sec'],1e-9):.2f}x")
    print(f"  estimator cost: map {map_est_time:.2f}s once + scan {est_sec:.1f}s total "
          f"({est_sec/len(rows)*1000:.0f} ms/scenario)")
    print(f"  branch divergences (>45 deg): {sum(r['branch_diverged'] for r in rows)}")
    resid = [r["err_to_candidate_deg"] for r in rows if r["err_to_candidate_deg"] is not None]
    if resid:
        print(f"  truth-to-nearest-candidate error: median {np.median(resid):.3f} deg  "
              f"p90 {np.percentile(resid, 90):.3f}  max {max(resid):.3f}")
    worse = [r["sid"] for r in rows if r["pruned"]["loss"] > r["full"]["loss"] + 1e-9]
    better = [r["sid"] for r in rows if r["pruned"]["loss"] < r["full"]["loss"] - 1e-9]
    lost = [r["sid"] for r in rows if r["full"]["fine"] and not r["pruned"]["fine"]]
    print(f"  per-scenario loss: {len(better)} better, {len(worse)} worse, "
          f"{len(rows)-len(better)-len(worse)} equal")
    print(f"  success regressions (fine pass -> fail): {lost if lost else 'none'}")

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"map": {"normal_deg": map_est.normal_deg,
                               "contrast": map_est.contrast,
                               "orthogonal_contrast": map_est.orthogonal_contrast,
                               "gate_pass": map_ok, "time": map_est_time},
                       "full": full_agg, "pruned": pruned_agg,
                       "n_pruned": n_pruned, "scan_est_sec_total": est_sec,
                       "rows": rows}, f, indent=2)
        print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
