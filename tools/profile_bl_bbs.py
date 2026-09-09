#!/usr/bin/env python3
"""Profile the elementary processes of bl_bbs with real, measured timings.

Wraps the actual functions in ``baselines/common/bev.py`` and
``baselines/common/icp.py`` and records per-call wall-clock time while a
scenario runs through the real matching path (``match_scan_to_map`` +
``crop_map_near`` + ``refine_pose``). Emits the markdown profiling report.

Usage:
    ./tools/profile_bl_bbs.py --scenarios scenarios/dev/A --map map/prior_map.pcd \
        --scenario-id 000000 --out bl_bbs_profiling_report.md

    # aggregate over every dev scenario (sequential, so call counts stay exact)
    ./tools/profile_bl_bbs.py --scenarios scenarios/dev/A --map map/prior_map.pcd --all \
        --out bl_bbs_profiling_report_all.md
"""

import argparse
import os
import resource
import sys
import time

import numpy as np
import open3d as o3d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from baselines.common import bev, icp

RESOLUTION_M = 0.25
YAW_STEP_DEG = 3.0
ICP_CROP_RADIUS_M = 5.0
SENSOR_HEIGHT_M = 1.0

# functions we time, keyed by the name that will appear in the report
PROFILED = [
    "build_slice_bands",
    "rasterize_slice",
    "precompute_map_fft",
    "correlate_translation_full_precomputed",
    "rotate_points_2d",
    "reference_point_scores",
    "extract_peak_candidates",
]
ICP_FUNCS = ["crop_map_near", "refine_pose"]

_stats = {}


def _install_wrappers():
    """Monkeypatch bev/icp functions and the inline peak-extraction numpy calls.

    ``match_scan_to_map`` calls ``rasterize_slice``/``precompute_map_fft``/etc.
    as module globals, so replacing them on ``bev`` instruments the real call
    path. Peak extraction is inline (``np.argmax`` + ``np.unravel_index``), so
    those numpy calls are wrapped too; together they are one "peak extraction"
    per yaw hypothesis.
    """

    def make_wrapper(name, fn):
        s = {"count": 0, "total": 0.0}
        _stats[name] = s

        def wrapped(*a, **k):
            t0 = time.perf_counter()
            r = fn(*a, **k)
            s["count"] += 1
            s["total"] += time.perf_counter() - t0
            return r

        return wrapped

    for name in PROFILED:
        if name == "extract_peak_candidates":
            continue
        setattr(bev, name, make_wrapper(name, getattr(bev, name)))
    for name in ICP_FUNCS:
        setattr(icp, name, make_wrapper(name, getattr(icp, name)))

    _stats["extract_peak_candidates"] = {"count": 0, "total": 0.0}
    _orig_argmax = np.argmax
    _orig_unravel = np.unravel_index

    def argmax_wrapped(*a, **k):
        t0 = time.perf_counter()
        r = _orig_argmax(*a, **k)
        _stats["extract_peak_candidates"]["count"] += 1
        _stats["extract_peak_candidates"]["total"] += time.perf_counter() - t0
        return r

    def unravel_wrapped(*a, **k):
        t0 = time.perf_counter()
        r = _orig_unravel(*a, **k)
        _stats["extract_peak_candidates"]["total"] += time.perf_counter() - t0
        return r

    np.argmax = argmax_wrapped
    np.unravel_index = unravel_wrapped


def _run_scenario(scenario_dir, map_points, length, width, slice_bands,
                  slice_weights, query_half_extent_m):
    """Mirror of bl_bbs.run_scenario, so we stay on the real code path."""
    lidar_path = os.path.join(scenario_dir, "lidar.pcd")
    scan = np.asarray(o3d.io.read_point_cloud(lidar_path).points)

    x, y, yaw, score, per_slice = bev.match_scan_to_map(
        scan, map_points, length, width, slice_bands, slice_weights,
        resolution=RESOLUTION_M, yaw_step_deg=YAW_STEP_DEG,
        query_half_extent_m=query_half_extent_m,
    )

    local_map = icp.crop_map_near(map_points, x, y, ICP_CROP_RADIUS_M)
    if local_map.shape[0] > 100:
        x, y, yaw, fitness = icp.refine_pose(scan, local_map, x, y, yaw,
                                             init_z=SENSOR_HEIGHT_M)
    else:
        fitness = 0.0

    return x, y, yaw, score, fitness


def _load_map(map_path):
    t0 = time.perf_counter()
    map_pcd = o3d.io.read_point_cloud(map_path)
    map_points = np.asarray(map_pcd.points)
    x_min, x_max = map_points[:, 0].min(), map_points[:, 0].max()
    y_min, y_max = map_points[:, 1].min(), map_points[:, 1].max()
    z_min, z_max = map_points[:, 2].min(), map_points[:, 2].max()
    length, width = x_max - x_min, y_max - y_min
    map_points = map_points - np.array([x_min, y_min, 0.0])
    load_s = time.perf_counter() - t0
    return map_points, length, width, z_min, z_max, x_min, y_min, load_s


def _fmt(f):
    return f"{f:.4f}s"


def _report(rows, total_compute_s, n_scenarios, load_s, peak_rss_mb, out_path,
            scenario_desc):
    """rows: list of (phase_title, [(name, count, total), ...])"""
    lines = []
    lines.append("# BL_BBS Elementary Process Profiling Report")
    lines.append("")
    lines.append(
        "Measured by instrumenting the real `bl_bbs` code path "
        "(`baselines/common/bev.py` + `baselines/common/icp.py`) and timing "
        "each elementary process while the scenario runs through "
        "`match_scan_to_map` + `crop_map_near` + `refine_pose`."
    )
    lines.append("")
    lines.append(f"**Profile scope:** {scenario_desc}")
    lines.append(f"**Peak RSS:** `{peak_rss_mb:.0f} MB`")
    lines.append(f"**Map load time (amortized):** `{_fmt(load_s)}`")
    lines.append(f"**Total per-scenario compute time:** `{_fmt(total_compute_s)}`")
    lines.append("")
    lines.append("Below is the detailed breakdown of each elementary process:")
    lines.append("")

    for phase_title, entries in rows:
        lines.append(f"## {phase_title}")
        lines.append("")
        lines.append("| Process | Call Count | Total Time (s) | Avg Time per call (s) |")
        lines.append("|---------|------------|----------------|-----------------------|")
        for name, count, total in entries:
            avg = total / count if count else 0.0
            lines.append(f"| `{name}` | {count} | `{_fmt(total)}` | `{_fmt(avg)}` |")
        lines.append("")

    lines.append("---")
    lines.append("")
    # dominant-phase note
    flat = [(name, total) for _, entries in rows for name, _, total in entries]
    flat.sort(key=lambda t: -t[1])
    top = flat[0] if flat else None
    lines.append(
        f"> [!NOTE]\n"
        f"> The vast majority of the runtime is spent in `{top[0]}` "
        f"(`{_fmt(top[1])}`), followed by the remaining FFT correlation and "
        f"yaw-hypothesis search work, with a single point-to-plane ICP "
        f"refinement (`refine_pose`) closing out the scenario."
    )
    lines.append("")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    return "\n".join(lines)


def _rows_from_stats():
    phase1 = [
        ("build_slice_bands", _stats["build_slice_bands"]["count"],
         _stats["build_slice_bands"]["total"]),
        ("rasterize_slice", _stats["rasterize_slice"]["count"],
         _stats["rasterize_slice"]["total"]),
    ]
    phase2 = [
        ("precompute_map_fft", _stats["precompute_map_fft"]["count"],
         _stats["precompute_map_fft"]["total"]),
        ("correlate_translation_full_precomputed",
         _stats["correlate_translation_full_precomputed"]["count"],
         _stats["correlate_translation_full_precomputed"]["total"]),
    ]
    phase3 = [
        ("rotate_points_2d", _stats["rotate_points_2d"]["count"],
         _stats["rotate_points_2d"]["total"]),
        ("reference_point_scores", _stats["reference_point_scores"]["count"],
         _stats["reference_point_scores"]["total"]),
        ("extract_peak_candidates", _stats["extract_peak_candidates"]["count"],
         _stats["extract_peak_candidates"]["total"]),
    ]
    phase4 = [
        ("crop_map_near", _stats["crop_map_near"]["count"],
         _stats["crop_map_near"]["total"]),
        ("refine_pose", _stats["refine_pose"]["count"],
         _stats["refine_pose"]["total"]),
    ]
    return [
        ("Phase 1: Vertical Discretization and Multi-Band BEV Rasterization", phase1),
        ("Phase 2: Frequency-Domain Cross-Correlation Mechanics", phase2),
        ("Phase 3: Sensor-Centric Re-Indexing and Full SE(2) Search", phase3),
        ("Phase 4: Local Metric Refinement (Point-to-Plane ICP)", phase4),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--scenario-id", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--out", default="bl_bbs_profiling_report.md")
    args = parser.parse_args()

    _install_wrappers()

    map_points, length, width, z_min, z_max, x_min, y_min, load_s = _load_map(args.map)
    slice_bands, slice_weights = bev.build_slice_bands(z_min, z_max)
    query_half_extent_m = min(75.0, min(length, width) / 2.5)

    if args.all:
        ids = sorted(d for d in os.listdir(args.scenarios)
                     if os.path.isdir(os.path.join(args.scenarios, d)))
    else:
        ids = [args.scenario_id or "000000"]

    t0 = time.perf_counter()
    for sid in ids:
        _run_scenario(os.path.join(args.scenarios, sid), map_points, length,
                      width, slice_bands, slice_weights, query_half_extent_m)
    total_compute_s = time.perf_counter() - t0

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    scenario_desc = f"single scenario (`dev/A/{ids[0]}`)" if len(ids) == 1 else \
        f"all {len(ids)} dev scenarios (aggregate)"

    report = _report(_rows_from_stats(), total_compute_s, len(ids), load_s,
                     peak_rss_mb, args.out, scenario_desc)
    print(report)


if __name__ == "__main__":
    main()
