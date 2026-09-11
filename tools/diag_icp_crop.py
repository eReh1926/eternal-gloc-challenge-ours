#!/usr/bin/env python3
"""Sweep the ICP crop radius over the full dev split.

The refinement probe (diag_refine_variants) found the limiting factor for the highest-residual
scenarios is not the seed, the candidate set, or ICP iterations -- it is the 5 m crop radius:
with a 10 m window ICP converges onto the right pose (000036: L 0.0978 -> 0.0034), because a
5 m window does not contain enough geometry to pin the fit. Widening it could also pull in
unrelated geometry and hurt other scenarios, so this measures the whole trade on all 40.

The expensive part (the coarse+fine SE(2) search) is identical across radii, so it runs ONCE per
scenario and each radius only redoes crop+ICP on the cached seed -- exact same result as re-running
bl_bbs per radius, at a fraction of the cost.

Usage:
  python3.12 tools/diag_icp_crop.py --map map/prior_map.pcd --scenarios scenarios/dev/A \
      --gt scenarios/dev/gt/A.txt [--radii 5,7.5,10,15,20]
"""
import argparse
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
from metrics import (pose_error, bounded_loss, is_success,              # noqa: E402
                     kitti_line_to_matrix, S_FINE_TRANS_M, S_FINE_ROT_DEG)
from submission_writer import pose_matrix_from_xy_yaw                   # noqa: E402

RESOLUTION_M = 0.25
YAW_STEP_DEG = 3.0
FINE_YAW_STEP_DEG = 0.5
FINE_YAW_WIN_DEG = 4.5
SENSOR_HEIGHT_M = 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--radii", default="5,7.5,10,15,20")
    args = ap.parse_args()
    radii = [float(r) for r in args.radii.split(",")]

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

    ids = sorted(d for d in os.listdir(args.scenarios)
                 if os.path.isdir(os.path.join(args.scenarios, d)))

    t0 = time.time()
    per_radius = {r: {} for r in radii}          # radius -> {sid: (L, e_t, e_r, sr)}
    icp_time = {r: 0.0 for r in radii}           # crop+ICP seconds per radius
    for sid in ids:
        scan = np.asarray(o3d.io.read_point_cloud(
            os.path.join(args.scenarios, sid, "lidar.pcd")).points)
        x, y, yaw, score, _ = match_scan_to_map(
            scan, mp, length, width, bands, weights, resolution=RESOLUTION_M,
            yaw_step_deg=YAW_STEP_DEG, query_half_extent_m=qhalf,
            fine_yaw_step_deg=FINE_YAW_STEP_DEG, fine_yaw_win_deg=FINE_YAW_WIN_DEG)
        for r in radii:
            t_icp = time.time()
            local = crop_map_near(mp, x, y, r)
            if local.shape[0] > 100:
                rx, ry, ryaw, _ = refine_pose(scan, local, x, y, yaw, init_z=SENSOR_HEIGHT_M)
            else:
                rx, ry, ryaw = x, y, yaw
            icp_time[r] += time.time() - t_icp
            T = pose_matrix_from_xy_yaw(rx + x_min, ry + y_min, ryaw, z=SENSOR_HEIGHT_M)
            e_t, e_r = pose_error(gt[sid], T)
            per_radius[r][sid] = (bounded_loss(e_t, e_r), e_t, e_r,
                                  is_success(e_t, e_r, S_FINE_TRANS_M, S_FINE_ROT_DEG))
        print(f"  {sid} done ({time.time() - t0:.0f}s)")

    print(f"\n{'radius':>7} {'score':>8} {'meanL':>9} {'SRfine':>7} {'miss':>5} "
          f"{'icp_ms/scen':>11}  {'worst (id: L, e_t, e_r)':<40}")
    base = None
    for r in radii:
        Ls = {sid: v[0] for sid, v in per_radius[r].items()}
        mean_l = float(np.mean(list(Ls.values())))
        sc = 100.0 * (1.0 - mean_l)
        n_fine = sum(v[3] for v in per_radius[r].values())
        if base is None:
            base = sc
        worst = sorted(((v[0], sid, v[1], v[2]) for sid, v in per_radius[r].items()),
                       reverse=True)[:3]
        wdesc = "  ".join(f"{sid}:{L:.3f}/{et:.3f}m/{er:.2f}d" for L, sid, et, er in worst)
        print(f"{r:>7g} {sc:>8.3f} {mean_l:>9.5f} {n_fine:>4}/{len(ids):<2} "
              f"{len(ids) - n_fine:>5} {1000 * icp_time[r] / len(ids):>11.1f}  {wdesc:<40}")

    # per-scenario delta of the best-looking radius vs the shipped 5 m
    if 5.0 in per_radius:
        print(f"\nper-scenario L change vs radius 5 m (negative = better):")
        for r in radii:
            if r == 5.0:
                continue
            deltas = sorted(((per_radius[r][s][0] - per_radius[5.0][s][0], s)
                             for s in ids), key=lambda t: t[0])
            worse = [d for d in deltas if d[0] > 1e-6]
            better = [d for d in deltas if d[0] < -1e-6]
            print(f"  r={r:g}: {len(better)} improved, {len(worse)} worse, "
                  f"{len(ids) - len(better) - len(worse)} unchanged | "
                  f"net {sum(d[0] for d in deltas) * 100 / len(ids):+.3f} score pts")
            for d, s in deltas[:3]:
                print(f"      best  {s}: {d:+.5f}")
            for d, s in deltas[-3:]:
                if d > 0:
                    print(f"      worse {s}: {d:+.5f}")


if __name__ == "__main__":
    main()
