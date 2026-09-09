# BL_BBS Elementary Process Profiling Report

Measured by instrumenting the real `bl_bbs` code path (`baselines/common/bev.py` + `baselines/common/icp.py`) and timing each elementary process while the scenario runs through `match_scan_to_map` + `crop_map_near` + `refine_pose`.

**Profile scope:** single scenario (`dev/A/000000`)
**Peak RSS:** `1100 MB`
**Map load time (amortized):** `4.9859s`
**Total per-scenario compute time:** `9.2868s`

Below is the detailed breakdown of each elementary process:

## Phase 1: Vertical Discretization and Multi-Band BEV Rasterization

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `build_slice_bands` | 1 | `0.0000s` | `0.0000s` |
| `rasterize_slice` | 605 | `2.8259s` | `0.0047s` |

## Phase 2: Frequency-Domain Cross-Correlation Mechanics

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `precompute_map_fft` | 5 | `0.0535s` | `0.0107s` |
| `correlate_translation_full_precomputed` | 600 | `5.7407s` | `0.0096s` |

## Phase 3: Sensor-Centric Re-Indexing and Full SE(2) Search

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `rotate_points_2d` | 120 | `0.0797s` | `0.0007s` |
| `reference_point_scores` | 600 | `0.1648s` | `0.0003s` |
| `extract_peak_candidates` | 120 | `0.0072s` | `0.0001s` |

## Phase 4: Local Metric Refinement (Point-to-Plane ICP)

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `crop_map_near` | 1 | `0.1004s` | `0.1004s` |
| `refine_pose` | 1 | `0.1532s` | `0.1532s` |

---

> [!NOTE]
> The vast majority of the runtime is spent in `correlate_translation_full_precomputed` (`5.7407s`), followed by the remaining FFT correlation and yaw-hypothesis search work, with a single point-to-plane ICP refinement (`refine_pose`) closing out the scenario.
