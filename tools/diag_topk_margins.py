#!/usr/bin/env python3
"""Measure the *final* (post fine-yaw) top-2 margin across scenarios, and confirm that the
top-K machinery's #1 answer is identical to the single-answer `match_scan_to_map`.

This is the calibration data for the camera tie-breaker's safety gate: the gate should only
engage when the top-1/top-2 margin is small, so we need to know where the correct scenarios'
margins actually sit.

Usage:
  python3.12 tools/diag_topk_margins.py --map map/prior_map.pcd \
      --scenarios scenarios/dev/A --gt scenarios/dev/gt/A.txt [--limit N]
"""
import argparse
import os
import sys

import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baselines", "common"))
from bev import build_slice_bands, match_scan_to_map, match_scan_to_map_topk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diag_aliasing import load_map_and_params, load_gt

RES = 0.25
YAW_STEP = 3.0
FINE_STEP = 0.5
FINE_WIN = 4.5
TOP_K = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    gt = load_gt(args.gt)
    mp, (x_min, y_min), (length, width), bands, weights, qhalf = load_map_and_params(args.map)

    ids = sorted(d for d in os.listdir(args.scenarios)
                 if os.path.isdir(os.path.join(args.scenarios, d)))
    if args.limit:
        ids = ids[:args.limit]

    print(f"{'scen':>6} {'score0':>8} {'score1':>8} {'margin%':>7} {'#1-#2 dist':>11} "
          f"{'#1 e_t':>8} {'#1==single?':>12}")
    n_consistent = 0
    for sid in ids:
        scan = np.asarray(o3d.io.read_point_cloud(
            os.path.join(args.scenarios, sid, "lidar.pcd")).points)

        topk = match_scan_to_map_topk(
            scan, mp, length, width, bands, weights, resolution=RES, yaw_step_deg=YAW_STEP,
            query_half_extent_m=qhalf, fine_yaw_step_deg=FINE_STEP, fine_yaw_win_deg=FINE_WIN,
            top_k=TOP_K)
        single = match_scan_to_map(
            scan, mp, length, width, bands, weights, resolution=RES, yaw_step_deg=YAW_STEP,
            query_half_extent_m=qhalf, fine_yaw_step_deg=FINE_STEP, fine_yaw_win_deg=FINE_WIN)

        x0, y0, yaw0, s0 = topk[0]
        s1 = topk[1][3] if len(topk) > 1 else float("nan")
        margin = 100.0 * (s0 - s1) / s0 if s0 and len(topk) > 1 else float("nan")

        # consistency: topk #1 vs single-answer
        consistent = (abs(x0 - single[0]) < 1e-6 and abs(y0 - single[1]) < 1e-6
                      and abs(np.degrees(yaw0) - np.degrees(single[2])) < 1e-3)
        n_consistent += consistent

        g = gt.get(sid)
        e_t = (np.hypot(x0 + x_min - g[0, 3], y0 + y_min - g[1, 3])
               if g is not None else float("nan"))
        d12 = (np.hypot(topk[0][0] - topk[1][0], topk[0][1] - topk[1][1])
               if len(topk) > 1 else float("nan"))

        print(f"{sid:>6} {s0:>8.1f} {s1:>8.1f} {margin:>7.2f} {d12:>11.1f} "
              f"{e_t:>8.3f} {'OK' if consistent else 'DIFF':>12}")

    print(f"\n#1 consistent with single-answer: {n_consistent}/{len(ids)}")


if __name__ == "__main__":
    main()
