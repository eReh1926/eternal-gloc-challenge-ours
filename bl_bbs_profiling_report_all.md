# BL_BBS Elementary Process Profiling Report

Measured by instrumenting the real `bl_bbs` code path (`baselines/common/bev.py` + `baselines/common/icp.py`) and timing each elementary process while the scenario runs through `match_scan_to_map` + `crop_map_near` + `refine_pose`.

**Profile scope:** all 40 dev scenarios (aggregate)
**Peak RSS:** `1101 MB`
**Map load time (amortized):** `4.7810s`
**Total per-scenario compute time:** `347.5347s`

Below is the detailed breakdown of each elementary process:

## Phase 1: Vertical Discretization and Multi-Band BEV Rasterization

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `build_slice_bands` | 1 | `0.0000s` | `0.0000s` |
| `rasterize_slice` | 24200 | `90.6829s` | `0.0037s` |

## Phase 2: Frequency-Domain Cross-Correlation Mechanics

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `precompute_map_fft` | 200 | `1.8640s` | `0.0093s` |
| `correlate_translation_full_precomputed` | 24000 | `228.9606s` | `0.0095s` |

## Phase 3: Sensor-Centric Re-Indexing and Full SE(2) Search

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `rotate_points_2d` | 4800 | `2.8866s` | `0.0006s` |
| `reference_point_scores` | 24000 | `6.3765s` | `0.0003s` |
| `extract_peak_candidates` | 4800 | `0.2710s` | `0.0001s` |

## Phase 4: Local Metric Refinement (Point-to-Plane ICP)

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `crop_map_near` | 40 | `4.0152s` | `0.1004s` |
| `refine_pose` | 40 | `6.1568s` | `0.1539s` |

---

> [!NOTE]
> The vast majority of the runtime is spent in `correlate_translation_full_precomputed` (`228.9606s`), followed by the remaining FFT correlation and yaw-hypothesis search work, with a single point-to-plane ICP refinement (`refine_pose`) closing out the scenario.
