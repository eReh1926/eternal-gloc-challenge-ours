# BLEH — changes on the `subcell-translation-refine` branch

## Headline

Three changes were made to `bl_bbs` on this branch. The decisive one is a
height-band frame fix: it moved the dev score from **92.56 → 97.34** and SR@fine
from **0.9233 → 0.9767** on the 300-scenario split, at zero extra compute.

| run | score | SR@fine | failures | s/scenario | peak RSS |
|---|---:|---:|---:|---:|---:|
| `dev_bbs_20260917_055039` (before) | 92.56 | 0.9233 | 23 | 0.743 | 1193 MB |
| `dev_bbs_20260917_063129` (after) | **97.34** | **0.9767** | **7** | 0.730 | 1193 MB |

Branch base: `6849d25` (`yaw-decrease-by-pranay-hehe`). Commit order:

| commit | change | files |
|---|---|---|
| `75581aa` | sub-cell (0.1 m) translation refinement | `common/bev.py`, `bl_bbs/run.py` |
| `eec7fbf` | float32 cast of scan + map | `bl_bbs/run.py` |
| `804c01d` | map-frame scan z for BEV banding | `bl_bbs/run.py` |

The 92.56 → 97.34 delta is attributable to `804c01d`; `eec7fbf` is numerically
near-neutral. `75581aa` was already present in the 92.56 run (`refine_step_m: 0.1`
in its meta) and is orthogonal to the gap.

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

## Combined effect

All three changes live in the same call path, in this order inside
`run_scenario`:

1. load scan → `astype(np.float32)` (Change 3);
2. `scan_map_frame = scan + (0, 0, 1.0)` (Change 1);
3. `match_scan_to_map(scan_map_frame, ..., refine_step_m=0.1, ...)` (Changes 1 + 2);
4. `refine_pose(scan, ..., init_z=SENSOR_HEIGHT_M)` on the **raw** scan.

Changes 1 and 2 are complementary: Change 1 fixes *which* bay the BEV selects,
Change 2 sharpens *where within* the selected bay the pose sits. Because the
sub-cell search runs on the corrected bands, its map patches now compare the
right physical structure.

---

## Remaining gap (7 failures, 5.24 loss)

| scenario | e_t (m) | e_r (deg) | L | mode |
|---|---:|---:|---:|---|
| 000225 | 17.717 | 179.97 | 1.0000 | 180° flip |
| 000298 | 33.631 | 2.65 | 0.7398 | translation alias |
| 000062 | 5.092 | 0.05 | 0.7007 | 5 m translation alias |
| 000119 | 6.408 | 0.02 | 0.7003 | 5 m translation alias (regression) |
| 000291 | 5.114 | 0.02 | 0.7003 | 5 m translation alias |
| 000120 | 5.089 | 0.00 | 0.7000 | 5 m translation alias |
| 000178 | 5.074 | 0.00 | 0.7000 | 5 m translation alias |

Six of the seven are the same alias phenomenon the fix largely removed. The next
lever is the ceiling-alignment re-rank (`common/ambiguity.py` +
`match_scan_to_map_topk`, i.e. `breakthroughs.md` #6): take the top-K distinct
BEV peaks and re-rank them by the fraction of the scan's ceiling points landing
within 0.25 m of the map's ceiling points in 3D. That targets all seven directly,
and gating it on a low top-2 BEV margin keeps the ~93% unambiguous scenarios at
the current 0.73 s/scenario.
