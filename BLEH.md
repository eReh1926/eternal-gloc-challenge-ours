# BLEH — changes on the `subcell-translation-refine` branch

## Headline

Four changes were made to `bl_bbs` on this branch. The decisive one is a
height-band frame fix (**92.56 → 97.34**); a gated 3D ceiling re-rank then took
it to **98.85** (SR@fine **0.9967**, one failure) on the 300-scenario split.

| run | score | SR@fine | failures | s/scenario | peak RSS |
|---|---:|---:|---:|---:|---:|
| `dev_bbs_20260917_055039` (baseline) | 92.56 | 0.9233 | 23 | 0.743 | 1193 MB |
| `dev_bbs_20260917_063129` (after band fix) | 97.34 | 0.9767 | 7 | 0.730 | 1193 MB |
| `dev_bbs_20260917_070628` (after ceiling re-rank) | **98.85** | **0.9967** | **1** | 0.650 | 1188 MB |

Branch base: `6849d25` (`yaw-decrease-by-pranay-hehe`). Commit order:

| commit | change | files |
|---|---|---|
| `75581aa` | sub-cell (0.1 m) translation refinement | `common/bev.py`, `bl_bbs/run.py` |
| `eec7fbf` | float32 cast of scan + map | `bl_bbs/run.py` |
| `804c01d` | map-frame scan z for BEV banding | `bl_bbs/run.py` |
| `74d0874` | gated 3D ceiling-alignment re-rank | `common/bev.py`, `common/ambiguity.py`, `bl_bbs/run.py` |

The 92.56 → 97.34 delta is attributable to `804c01d` (the `eec7fbf` float32 cast
is numerically near-neutral; `75581aa` was already present in the 92.56 run). The
97.34 → 98.85 delta is `74d0874`. A follow-up gate tightening to `0.90` removes
the one remaining failure (see Change 4) and is expected to take it to ~99.08.

---

## Change 1 — Height-band alignment (`804c01d`) — the fix that mattered

### Problem in depth

`match_scan_to_map` slices both clouds by z before rasterizing, so height is the
only axis that decides *which* 2D occupancy grid a return contributes to. The
five band edges come from `build_slice_bands(z_min, z_max)` in
`baselines/common/bev.py`, which derives them from the **prior map's** z-extent.
The map is gravity-aligned with the floor at z ≈ 0 and the ceiling at ≈ 12.19, so
the bands are: `[-0.06, 0.96)`, `[0.96, 3.51)`, `[3.51, 6.57)`,
`[6.57, 9.63)`, `[9.63, 12.19)`.

The scan handed to the matcher is in the **sensor's own frame**: the lidar is the
origin (z = 0) and the floor is at z ≈ −1.04. The same five map-frame edges are
used to rasterize the query (`bev.py`, in `search_yaw`), so every scan return was
placed in a band ~1 m too low:

- scan floor (z ≈ −1.04) fell **below** band 0 and was silently dropped;
- the above-rack structure (map z 6.57–9.63) was read at scan z 5.57–8.63 and
  landed in bands 2/3;
- the ceiling deck (map z 9.63–12.19) was read at scan z 8.63–11.19, only
  partially in band 4.

The point of the bands is to isolate the sparse above-rack structure (band 3,
weighted 2×) that disambiguates the repeating rack rows. With the 1 m shift, that
band was being filled with the wrong physical returns, so near-identical bays
(5 m rack pitch, 90°/180° flips) out-scored the true pose. The 3D ceiling path
already corrected for this (`common/ambiguity.py` adds `SENSOR_HEIGHT_M`); the
BEV path never did.

### The change

`baselines/bl_bbs/run.py`, inside `run_scenario`, build a map-frame copy of the
scan and hand *that* to the BEV match:

```python
# The slice bands are built from the MAP's z-extent (map frame), but lidar returns are in the
# sensor's own frame (sensor at z=0, floor at ~-1 m). Feed the BEV match a map-frame copy so
# each return lands in its true height band; ICP below keeps the raw scan and its
# SENSOR_HEIGHT_M init, and the yaw estimate above is z-invariant.
scan_map_frame = scan + np.array([0.0, 0.0, SENSOR_HEIGHT_M], dtype=np.float32)

x, y, yaw, score, per_slice = match_scan_to_map(
    scan_map_frame, map_points, length, width, slice_bands, slice_weights,
    ...
)
```

### What deliberately did not change (and why)

- **Band edges / `build_slice_bands`**: untouched. The bands are *correct* for the
  map; it was the query that was in the wrong frame. Shifting the bands instead
  would be equivalent but would desynchronize them from the map grids.
- **Map grids, map FFTs, query grid shape, FFT padding**: untouched. Grid
  dimensions depend only on `resolution` and `query_half_extent_m`, not on z.
  Same number of transforms, same sizes — **zero compute change**. Only which
  band each return falls into changes.
- **`_pruned_yaws(scan, ...)`**: raw scan. The wall-normal estimate is
  z-invariant (translating z does not change wall normals, and the mid-height
  band is relative to the cloud's own extent).
- **`refine_pose(scan, ...)`**: raw scan with `init_z = SENSOR_HEIGHT_M`. ICP's
  initial z already encodes the 1 m lift, so it must keep the sensor-frame scan.

### Evidence

A BEV-stage A/B on the 23 pre-fix failures:

- **17 / 23 recovered** — all 12 heading flips (90°/180°) and most 5 m aliases.
- **1 regression**: `000119` (6.4 m, now a real failure).
- 0 regressions across 15 sampled previously-passing scenarios.
- Coarse-BEV loss over those 23: 19.72 → 5.63 (projected ~97.3; actual 97.34).

### Correctness argument

This is a frame conversion, not a tuned constant. The rig height is fixed at
1.0 m per `docs/SENSORS.md`, and `SENSOR_HEIGHT_M = 1.0` is already the value the
rest of the pipeline uses to lift scan z into the map frame (ICP init and
`scan_ceiling_points`). The change makes the BEV path consistent with those.

---

## Change 2 — Sub-cell (0.1 m) translation refinement (`75581aa`)

### Problem

The correlative `argmax` returns a placement on the `resolution` lattice
(0.25 m), so the true pose can be up to half a cell (±0.125 m per axis) away.
The existing fine-yaw pass refines *rotation* but leaves translation quantized.

### Algorithm

Added to `match_scan_to_map` in `baselines/common/bev.py` as opt-in parameters
`refine_step_m`, `refine_radius_m=0.2`, `refine_top_k=2`:

1. `search_yaw` now also returns its `combined` score grid; the loop keeps the
   grid for whichever yaw wins the coarse+fine search.
2. Extract the top `refine_top_k` **distinct** peaks of that grid, using the same
   ±8-cell local suppression as `match_scan_to_map_topk`.
3. For each peak, re-score translations on a `refine_step_m` lattice within
   ±`refine_radius_m` (5×5 = 25 offsets), **yaw fixed**.
4. Take the highest-scoring refined placement.

The efficiency trick: the map grid is fixed, so the demeaned occupancy patch
under the query is constant across offsets. The score at an offset is just the
shifted query rasterized against that patch:

```python
patch[0, 0] aligned to map cell (pi - ref_px, pj - ref_px)   # matches reference_point_scores
for dx, dy in offsets:
    shifted = rotated + np.array([dx, dy, 0.0], dtype=np.float32)
    total = sum(w * (rasterize_slice(shifted, ...).grid * patch).sum()
                for (z_lo, z_hi), patch, w in zip(slice_bands, patches, weights))
```

No second FFT. Cost is 25 rasterizations + dot products per peak (2 peaks), on
top of the existing search.

### Wiring

`baselines/bl_bbs/run.py`: `REFINE_STEP_M = 0.1`, `REFINE_RADIUS_M = 0.2`,
`REFINE_TOP_K = 2`, threaded through the worker pool, recorded in
`submission.txt.meta.json`, and disable-able with `--no-refine` for A/B.

### Validation

- **Indexing**: with `refine_radius_m = 0` (offset 0 only) the direct-patch score
  reproduced the coarse FFT score exactly (2107.8437 vs 2107.844), proving the
  patch alignment matches `reference_point_scores`.
- **Off-grid synthetic**: true pose at (12.13, 7.07) → coarse error 0.139 m,
  refined 0.124 m.
- **10 dev scenarios (BEV stage)**: moved the winner 0.0–0.141 m, never selected
  the runner-up, no score decrease, **~+13% on the BEV stage (~0.22 s/scenario)**.

### Scope limit

Only the top-2 peaks **of the winning yaw** are refined. If the competing bay is
at a different yaw it is not considered; this is documented in the function
docstring.

---

## Change 3 — float32 cast of scan and map (`eec7fbf`)

### Problem

`o3d.io.read_point_cloud(...).points` returns **float64**. The BEV grids,
`combined` accumulator, and FFTs already run at float32 (`rasterize_slice` builds
a float32 grid, so `np.fft.rfft2` is complex64), but the incoming float64 scan
promoted intermediate arrays and the ICP inputs to float64 for no accuracy
benefit at this scale.

### The change

`baselines/bl_bbs/run.py`:

```python
scan = np.asarray(o3d.io.read_point_cloud(lidar_path).points).astype(np.float32)
...
map_points = np.asarray(o3d.io.read_point_cloud(map_path).points).astype(np.float32)
x_min, x_max = float(map_points[:, 0].min()), float(map_points[:, 0].max())
...
map_points = map_points - np.array([x_min, y_min, 0.0], dtype=np.float32)
```

This mirrors the float32 part of upstream `2c0583b`, adapted to the Open3D
loader used on this branch.

### What was not ported

Upstream `2c0583b` also replaced the loader with `common/pcd.py`'s memmap
`load_xyz_f32`, which is what drops peak RSS (~1193 MB → ~680 MB) by not
materializing the 8.8 M-point cloud through Open3D. That file is **not** on this
branch, so the cast fixes dtype correctness but **not** the memory peak. RSS is
therefore flat at ~1193 MB across the before/after runs.

---

## Change 4 — Gated 3D ceiling-alignment re-rank (`74d0874`)

### Why

After Change 1 the remaining losses were all aliases: adjacent rack rows (5 m
pitch) and 90°/180° flips. A binary 2D BEV that unions every height cannot
separate them — the rack plan-view is periodic. The ceiling (trusses, lamps,
HVAC, skylights) is the least repetitive structure in the map, but the BEV
throws its 3D detail away. This is `breakthroughs.md` #6 in code.

### The signal (`common/ambiguity.py`, new)

- `build_ceiling_index` — KD-tree over map points with `z >= ceil_lo` (the bottom
  of band 4, ≈9.63 m), voxel-downsampled to 0.1 m. Built once per worker.
- `scan_ceiling_points` — the scan returns with `(z + SENSOR_HEIGHT_M) >= ceil_lo`.
  It lifts z itself, which is why the raw scan is passed here while the candidate
  search gets the map-frame copy.
- `ceiling_alignment` — the fraction of the scan's ceiling points within
  `tau = 0.25 m` of a map ceiling point at a candidate pose. ~1.0 at the true
  pose, lower at an aliased row or a flip.

### The re-rank

`match_scan_to_map_topk` (added to `common/bev.py`, ported from upstream
`2c0583b`) keeps the top-K *distinct* BEV peaks instead of one argmax: per-yaw
peaks with ±8-cell suppression, merged across yaws by position, local fine-yaw
per peak. `best_ceiling_candidate` then scores up to 80 of them by
`ceiling_alignment` and returns the best. The incumbent is replaced only when the
candidate is a strong match (align ≥ 0.85), more than 3 m away, and beats the
incumbent's own alignment by 0.05. `CEILING_CANDIDATE_MIN` was recalibrated
0.90 → 0.85 on this split (the true pose for `000291` aligns at only 0.881).

### Gating

The top-K pass plus KD-tree queries are expensive, so the re-rank only runs when
the incumbent's own ceiling alignment is below `CEILING_INCUMBENT_GATE`. Genuine
failures sit at 0.69–0.89 and correct poses above 0.95. The gate was set to 0.98
first (fired on correct poses), then 0.93, then **0.90** after the false override
below. `--no-ambiguity` disables the whole stage.

### Result

`dev_bbs_20260917_070628`: **98.85**, SR@fine 0.9967, 0.650 s/scenario, 1188 MB,
`ambiguity_overrides: 8`. All 7 failures from Change 1 recovered at the BEV stage
(e_t 0.06–0.30 m) with no regressions on 40 sampled passing scenarios. Runtime
*improved* (0.730 → 0.650 s/scenario) because the stage is gated off on the vast
majority of scenarios.

### The one remaining failure was a false override (now fixed)

`000046` came out at e_t = 24.1 m — but it was *passing* before this change. Its
incumbent was correct (0.27 m) with ceiling alignment 0.903, while an alias 24 m
away aligned **0.958**; with the gate at 0.93 the override fired. The true bay
was not in the coarse (no fine-yaw) candidate list, so the ceiling signal only
had the alias to offer. Tightening `CEILING_INCUMBENT_GATE` 0.93 → **0.90** sits
it above the genuine failures' maximum (0.893) and below `000046`'s correct
incumbent (0.903): a BEV-stage re-check keeps all 7 fixes and returns `000046` to
0.268 m. Expected ~99.08 pending a rescore.

This is the residual risk of the stage: when a correct incumbent's *alias* aligns
better on a repetitive ceiling, the relative-margin gate alone cannot save it; the
tighter gate now declines to override once the incumbent already aligns well.

---

## Combined effect

All four changes live in the same call path, in this order inside `run_scenario`:

1. load scan → `astype(np.float32)` (Change 3);
2. `scan_map_frame = scan + (0, 0, 1.0)` (Change 1);
3. `match_scan_to_map(scan_map_frame, ..., refine_step_m=0.1, ...)` (Changes 1 + 2);
4. gated `best_ceiling_candidate(scan_map_frame, ...)` re-rank of the incumbent
   (Change 4), using the raw scan for the alignment signal;
5. `refine_pose(scan, ..., init_z=SENSOR_HEIGHT_M)` on the **raw** scan.

Changes 1 and 2 are complementary: Change 1 fixes *which* bay the BEV selects,
Change 2 sharpens *where within* the selected bay the pose sits. Change 4 then
repairs the aliases that survive both, using a signal (3D ceiling geometry) that
is independent of the BEV score. Because the sub-cell search runs on the
corrected bands, its map patches compare the right physical structure.

---

## Remaining gap

After Change 4 with the `0.90` gate, the 300-scenario split is expected clean:
the seven aliases below are all recovered at the BEV stage, and `000046`'s false
override is suppressed. The only outstanding action is the rescore that confirms
~99.08.

Recovered by Change 4 (formerly the 7 failures):

| scenario | pre-fix e_t (m) | post-re-rank e_t (m) |
|---|---:|---:|
| 000225 (180° flip) | 17.717 | 0.160 |
| 000298 | 33.631 | 0.172 |
| 000062 | 5.092 | 0.239 |
| 000119 | 6.408 | 0.074 |
| 000291 | 5.114 | 0.295 |
| 000120 | 5.089 | 0.197 |
| 000178 | 5.074 | 0.056 |
| 000046 (false override; gate 0.90) | 0.27 correct | 0.268 |

Remaining levers if the hidden set proves harder than dev: fine-yaw the
candidates before ceiling scoring so the true bay is never omitted from the
top-K; baked map normals for a normal-aware 3D residual (`breakthroughs.md` #3);
and the camera edge tie-breaker (`run_camera.py`).
