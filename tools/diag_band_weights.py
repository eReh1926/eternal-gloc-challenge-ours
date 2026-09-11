#!/usr/bin/env python3
"""Does re-weighting the 5 height bands help? Sweep weight vectors over the dev split and
score each with the repo's own loss math.

Band weights only influence (a) which coarse peak wins and (b) the ICP seed, so with the
current pipeline at SR@fine 40/40 the only thing they can still move is the residual loss
(mostly scenario 000036's rotation) -- and any change risks breaking a selection that is
currently correct. This script measures the whole trade rather than arguing about it: for
each config it runs the FULL bl_bbs pipeline (coarse+fine search, ICP) over every dev
scenario and reports score / mean loss / SR@fine / worst scenarios.

Usage:
  python3.12 tools/diag_band_weights.py --map map/prior_map.pcd --scenarios scenarios/dev/A \
      --gt scenarios/dev/gt/A.txt [--configs "1,1,1,2,2;1,1,1,1,1;1,1,1,3,3"]
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import open3d as o3d

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "baselines", "common"))
sys.path.insert(0, os.path.join(ROOT, "eval"))

from bev import build_slice_bands                                        # noqa: E402
from metrics import (kitti_line_to_matrix, pose_error, bounded_loss,     # noqa: E402
                     is_success, S_FINE_TRANS_M, S_FINE_ROT_DEG)
from submission_writer import pose_matrix_from_xy_yaw                    # noqa: E402

# load bl_bbs/run.py as a module (its main() is __main__-guarded) so we sweep the exact
# shipped pipeline, including the fine yaw pass wired in via its module constants
_spec = importlib.util.spec_from_file_location(
    "bl_bbs_run", os.path.join(ROOT, "baselines", "bl_bbs", "run.py"))
bl_bbs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bl_bbs)

DEFAULT_CONFIGS = [
    "1,1,1,2,2",   # shipped baseline (ceiling 2x, per spec)
    "1,1,1,1,1",   # uniform
    "1,1,1,3,3",   # ceiling 3x
    "1,2,2,1,1",   # mid bands (racks) heavy, ceiling down
    "2,2,1,1,1",   # low bands heavy, ceiling down
]


def load_gt(path):
    gt = {}
    for line in open(path):
        f = line.split()
        if f:
            gt[f[0]] = kitti_line_to_matrix([float(v) for v in f[1:13]])
    return gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--configs", default=";".join(DEFAULT_CONFIGS))
    args = ap.parse_args()

    gt = load_gt(args.gt)
    configs = [[float(w) for w in c.split(",")] for c in args.configs.split(";")]

    map_pcd = o3d.io.read_point_cloud(args.map)
    mp = np.asarray(map_pcd.points)
    x_min, y_min = mp[:, 0].min(), mp[:, 1].min()
    length = mp[:, 0].max() - x_min
    width = mp[:, 1].max() - y_min
    bands, _ = build_slice_bands(mp[:, 2].min(), mp[:, 2].max())
    mp = mp - np.array([x_min, y_min, 0.0])
    qhalf = min(75.0, min(length, width) / 2.5)

    ids = sorted(d for d in os.listdir(args.scenarios)
                 if os.path.isdir(os.path.join(args.scenarios, d)))

    print(f"{'weights':>14} {'score':>8} {'meanL':>8} {'SRfine':>7} {'miss':>5} "
          f"{'worst (id: L, e_r)':<34} {'s':>5}")
    base_score = None
    for w in configs:
        t0 = time.time()
        losses, worst = {}, []
        n_fine = 0
        for sid in ids:
            x, y, yaw, score, fitness, per_slice = bl_bbs.run_scenario(
                os.path.join(args.scenarios, sid), mp, length, width, bands, w, qhalf)
            T = pose_matrix_from_xy_yaw(x + x_min, y + y_min, yaw, z=bl_bbs.SENSOR_HEIGHT_M)
            e_t, e_r = pose_error(gt[sid], T)
            L = bounded_loss(e_t, e_r)
            losses[sid] = L
            if is_success(e_t, e_r, S_FINE_TRANS_M, S_FINE_ROT_DEG):
                n_fine += 1
            worst.append((L, sid, e_r))
        mean_l = float(np.mean(list(losses.values())))
        sc = 100.0 * (1.0 - mean_l)
        if base_score is None:
            base_score = sc
        worst.sort(reverse=True)
        wtxt = ",".join(f"{v:g}" for v in w)
        wdesc = "  ".join(f"{sid}:{L:.3f}/{er:.1f}d" for L, sid, er in worst[:2])
        print(f"{wtxt:>14} {sc:>8.3f} {mean_l:>8.5f} {n_fine:>4}/{len(ids):<2} "
              f"{len(ids) - n_fine:>5} {wdesc:<34} {time.time() - t0:>5.0f}")
    print(f"\nbaseline config score for reference: {base_score:.3f}")


if __name__ == "__main__":
    main()
