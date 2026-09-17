#!/usr/bin/env python3
"""Which candidate-selection signal actually picks the right pose?

The pipeline has to choose between the distinct bays `match_scan_to_map_topk`
generates, and today that choice is made by the same weighted correlation sum
that generated them. This harness asks a narrower, cheaper question than an
end-to-end run: given one fixed candidate set per scenario, how well does each
signal rank the *correct* candidate?

Evaluating a signal takes seconds against cached candidates, so a metric variant
can be compared without paying for a full pipeline run. Same shape as
`tools/diag_ambiguity.py`, extended from "print the true candidate's rank" to a
scored comparison across signals.

Signals compared:
  bev            the candidate's own coarse score   <- what the pipeline argmaxes
  soft_pooled    every subsampled scan point votes equally      (common/verify.py)
  soft_band_mean each height band votes once, bl_ga's documented-better form
  band:<i>       the above restricted to one band, to see which band carries it
  align[tau]     pooled hard inlier fraction at tau
  ceiling[t]     the shipped ceiling alignment (common/ambiguity.py), the current
                 re-rank signal

Reported per signal: AUC over all candidates, and recall@1 -- the fraction of
scenarios whose best-ranked candidate is within the S-fine threshold. The
headline is the last column: of the scenarios the coarse score gets wrong, how
many does this signal get right.

Usage:
  python3.12 tools/diag_metric_auc.py --map map/prior_map.pcd \
      --scenarios scenarios/dev/A --gt scenarios/dev/gt/A.txt
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import open3d as o3d
from scipy.stats import rankdata

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baselines"))
from common.ambiguity import build_ceiling_index, ceiling_alignment, scan_ceiling_points
from common.bev import build_slice_bands, match_scan_to_map_topk
from common.orientation import dominant_normal, yaw_candidates_deg
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baselines", "common"))
from verify import (VERIFY_SCAN_CAP, VERIFY_SCAN_SEED, build_map_index, score_pose,
                    subsample_scan)

RES, YAW_STEP = 0.25, 3.0
ORIENT_CAP, ORIENT_SEED = 200_000, 0
S_FINE = (0.5, 5.0)
S_COARSE = (2.0, 10.0)


def load_gt(path):
    d = {}
    for line in open(path):
        f = line.split()
        if len(f) >= 13:
            d[f[0]] = np.array(list(map(float, f[1:13]))).reshape(3, 4)
    return d


def load_map_and_params(map_path):
    """Same derivation bl_bbs/run.py does, so the candidate geometry this harness
    measures is the geometry the pipeline actually searches."""
    mp = np.asarray(o3d.io.read_point_cloud(map_path).points)
    x_min, y_min = float(mp[:, 0].min()), float(mp[:, 1].min())
    x_max, y_max = float(mp[:, 0].max()), float(mp[:, 1].max())
    z_min, z_max = float(mp[:, 2].min()), float(mp[:, 2].max())
    length, width = x_max - x_min, y_max - y_min
    mp = (mp - np.array([x_min, y_min, 0.0])).astype(np.float32)
    bands, weights = build_slice_bands(z_min, z_max)
    qhalf = min(75.0, min(length, width) / 2.5)
    return mp, (x_min, y_min), length, width, bands, weights, qhalf, z_min, z_max


def pose_error(gt, x, y, yaw, x_min, y_min):
    """e_t (m) and e_r (deg) of a map-local (x, y, yaw) against GT."""
    gx, gy = gt[0, 3] - x_min, gt[1, 3] - y_min
    gt_yaw = np.arctan2(gt[1, 0], gt[0, 0])
    e_t = float(np.hypot(x - gx, y - gy))
    e_r = float(np.degrees(abs((yaw - gt_yaw + np.pi) % (2 * np.pi) - np.pi)))
    return e_t, e_r


def auc(scores, labels):
    """P(a correct candidate outranks an incorrect one). Rank-based, so it compares
    signals whose scales differ by orders of magnitude without any rescaling."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)  # average ranks within ties, which is the half-credit convention
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=80)
    ap.add_argument("--per-yaw", type=int, default=25)
    ap.add_argument("--fine-yaw-step", type=float, default=0.0,
                    help="fine-pass yaw step; 0 disables it, which is what the shipped "
                         "re-ranker does (best_ceiling_candidate passes fine_yaw_step_deg=None). "
                         "Enabling it costs ~1440 full-grid correlations per scenario -- the "
                         "fine pass prices a whole translation grid per yaw, not a local "
                         "window -- and the candidates it produces are not the ones the "
                         "pipeline decides between. Coarse candidates sit up to 1.5 deg off, "
                         "which at 70 m displaces the far field ~1.8 m; that is exactly why "
                         "ambiguity.py carries a looser decision tau, and why the tau sweep "
                         "here starts well below 0.5 m rather than relying on a fine pass.")
    ap.add_argument("--scan-cap", type=int, default=VERIFY_SCAN_CAP)
    ap.add_argument("--scan-seed", type=int, default=VERIFY_SCAN_SEED)
    ap.add_argument("--workers", type=int, default=-1,
                    help="threads for the KD queries (-1 = all cores). Does not change any "
                         "result, only the wall clock -- worth bounding when the machine is "
                         "shared, since cKDTree.query(workers=-1) otherwise pegs every core.")
    ap.add_argument("--no-orient-prune", action="store_true")
    ap.add_argument("--out", help="write per-candidate rows to this CSV")
    args = ap.parse_args()

    gt = load_gt(args.gt)
    mp, (x_min, y_min), length, width, bands, weights, qhalf, z_min, z_max = \
        load_map_and_params(args.map)
    ceil_lo = float(bands[-1][0])

    print("building verification index...", flush=True)
    index = build_map_index(mp)
    ceiling_tree = build_ceiling_index(mp, ceil_lo)
    print(f"map {mp.shape[0]:,} pts -> index {index.points.shape[0]:,} reps "
          f"@ {index.voxel:.2f} m ({index.compression:.1%}), built in {index.build_sec:.1f}s",
          flush=True)

    # `mp` is reused rather than re-reading the 202 MB map: the origin shift below is
    # a pure translation, which normals are invariant to, so the estimate is the same
    # -- the same argument bl_bbs/run.py makes for its own orientation estimate.
    map_orientation = None
    if not args.no_orient_prune:
        mo = dominant_normal(mp, max_points=ORIENT_CAP, seed=ORIENT_SEED)
        if mo is not None and mo.ok and mo.is_manhattan:
            map_orientation = mo
        else:
            print("orientation pruning off: map normal does not clear the gate")

    ids = sorted(d for d in os.listdir(args.scenarios)
                 if os.path.isdir(os.path.join(args.scenarios, d)))
    if args.limit:
        ids = ids[:args.limit]

    # `psr` (peak over surface std) is deliberately absent: it was measured on the dev
    # map to change no decision the raw score did not already make, and to make one
    # worse (scenario 000298's yaw). Not reporting a signal we know is dead weight.
    signals = (["bev", "soft_pooled", "soft_band_mean"]
               + [f"band:{i}" for i in range(len(bands))]
               + ["align:0.25", "align:0.5", "align:1.0", "ceiling:0.25", "ceiling:0.5"])

    rows, n_skipped = [], 0
    t_gen = t_score = 0.0
    for sid in ids:
        g = gt.get(sid)
        if g is None:
            n_skipped += 1
            continue
        scan = np.asarray(o3d.io.read_point_cloud(
            os.path.join(args.scenarios, sid, "lidar.pcd")).points)

        yaw_candidates = None
        if map_orientation is not None:
            so = dominant_normal(scan)
            if so.ok:
                yaw_candidates = yaw_candidates_deg(map_orientation.normal_deg, so.normal_deg)

        t0 = time.time()
        cands = match_scan_to_map_topk(
            scan, mp, length, width, bands, weights, resolution=RES, yaw_step_deg=YAW_STEP,
            query_half_extent_m=qhalf, fine_yaw_step_deg=args.fine_yaw_step,
            fine_yaw_win_deg=4.5, top_k=args.top_k, per_yaw=args.per_yaw,
            yaw_candidates_deg=yaw_candidates)
        t_gen += time.time() - t0
        if not cands:
            continue
        t0 = time.time()

        sub = subsample_scan(scan, cap=args.scan_cap, seed=args.scan_seed)
        scan_ceil = scan_ceiling_points(scan, ceil_lo)
        for x, y, yaw, bev_score in cands:
            e_t, e_r = pose_error(g, x, y, yaw, x_min, y_min)
            vs = score_pose(sub, index, bands, x, y, yaw, workers=args.workers)
            row = dict(scenario=sid, x=x, y=y, yaw_deg=np.degrees(yaw), bev=bev_score,
                       e_t=e_t, e_r=e_r,
                       fine=int(e_t <= S_FINE[0] and e_r <= S_FINE[1]),
                       coarse=int(e_t <= S_COARSE[0] and e_r <= S_COARSE[1]),
                       soft_pooled=vs.soft_pooled, soft_band_mean=vs.soft_band_mean,
                       **{f"band:{i}": s for i, s in enumerate(vs.band_soft)},
                       **{f"align:{t}": vs.frac_pooled[t] for t in vs.frac_pooled},
                       **{f"ceiling:{t}": ceiling_alignment(scan_ceil, ceiling_tree, x, y, yaw, t)
                          for t in (0.25, 0.5)})
            rows.append(row)
        t_score += time.time() - t0
        print(f"  {sid}: {len(cands)} candidates", flush=True)

    if not rows:
        print("no candidates; nothing to score")
        return
    if n_skipped:
        print(f"skipped {n_skipped} scenarios with no ground truth")

    labels = np.array([r["fine"] for r in rows], bool)
    n_scen = len({r["scenario"] for r in rows})
    print(f"\n{len(rows)} candidates over {n_scen} scenarios, "
          f"{labels.sum()} within S-fine ({labels.mean():.1%})")
    # the two halves this harness exists to keep separate: candidate generation is
    # shared by every signal, so only the scoring half is a cost a new signal adds
    print(f"candidate generation {t_gen:.1f}s ({t_gen / max(1, n_scen):.1f}s/scenario), "
          f"signal scoring {t_score:.1f}s ({t_score / max(1, n_scen):.2f}s/scenario)")

    # per-scenario: which signal's top-ranked candidate is the correct one
    by_scen = {}
    for r in rows:
        by_scen.setdefault(r["scenario"], []).append(r)
    bev_fail = {s for s, rs in by_scen.items()
                if not max(rs, key=lambda r: r["bev"])["fine"]}

    print(f"\n{'signal':>16} {'AUC':>7} {'recall@1':>9} {'recall@1 coarse':>16} "
          f"{'fixes bev-fails':>16}")
    for sig in signals:
        vals = [r[sig] for r in rows]
        if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in vals):
            print(f"{sig:>16} {'n/a':>7}")
            continue
        a = auc(vals, labels)
        r1 = r1c = 0
        fixed = 0
        for s, rs in by_scen.items():
            top = max(rs, key=lambda r: r[sig])
            r1 += bool(top["fine"])
            r1c += bool(top["coarse"])
            if s in bev_fail and top["fine"]:
                fixed += 1
        print(f"{sig:>16} {a:>7.3f} {r1 / n_scen:>9.3f} {r1c / n_scen:>16.3f} "
              f"{fixed:>10}/{len(bev_fail)}")

    print(f"\ncoarse BEV score gets {n_scen - len(bev_fail)}/{n_scen} scenarios "
          f"within S-fine at rank 1")
    # honest error bar: the 80 candidates of one scenario are not independent draws,
    # so AUC's effective n is nearer n_scen than n_rows. recall@1 is the column to
    # trust for a decision; AUC is for spotting a signal that is broadly better.
    print(f"AUC is pooled over {len(rows)} candidates but only {n_scen} scenarios are "
          f"independent, so treat it as indicative, not as a test statistic.")

    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
