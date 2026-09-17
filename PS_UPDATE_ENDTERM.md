# PS Update — End-Term Anonymous Test Map (2026-09-16)

Read this before touching anything for the end-term submission. The problem
statement changed in a way that invalidates the assumption the whole dev-set
push was built on: **the end-term evaluation will not use the dev map.**

## TL;DR

The company will substitute an anonymous map + scenarios into the code we
submit. No whole-map `.pcd` is given to us ahead of time. The test environment
is deliberately different and harder, features are split across modalities
(some camera-only, some lidar-only), and the deliverable is **runnable code**,
not a pre-computed submission CSV — the company runs it and generates the
results themselves.

## What the organisers announced

- Scores are very close across teams, so **the world file changes for the final
  end-term test**.
- The test worlds are **repeating warehouses** (all warehouses look the same),
  with **fewer features** in the test scenarios than in dev.
- **Some features are visible only to the camera, some only to the LiDAR.**
- **No PCD file will be provided** — the full-map PCD is not handed over.
- The dev map + scenarios stay as-is; an **anonymous dataset (one or more
  map + scenario sets)** may be used to evaluate.
- The anonymous set will be **released after results are announced**, so teams
  can reproduce the reported numbers over the exact code they submitted.
- Maps may range from a **small room with a small window** to a **very large
  environment where walls don't help** — e.g. kilometres-long stretches with
  only two dashed lines, "as tough as localisation can get."
- If one map produces a clear winner, a **tougher map** will be used to judge
  fairly.
- The test map **will not be given beforehand**; it is **replaced by the company
  in the submitted code** — so make this explicit in the code.
- **Do not hand in a CSV.** The company runs the code, generates the results and
  shares them with the teams after evaluation.

## Why this matters (what it invalidates)

- **Dev score is not the target.** 99.81 on dev / 94.36 on `latest_scenarios`
  says little about the anonymous set.
- **Any constant tuned to the dev map is now a liability.** Rack row pitch
  (5 m), column spacing (20 m), 52 m rack-block repeat, the 161 x 97.8 m bbox,
  ~8.8 M point count, the "ceiling is the disambiguator" prior — none of these
  are guaranteed.
- **Single-modality reliance is fatal.** Lidar-only cannot see camera-only
  features; camera-only cannot see lidar-only features. The new PS makes the
  camera a first-class signal, not a tiebreaker.
- **Scale becomes a correctness problem, not just a Task 02 nicety.** The
  exhaustive FFT SE(2) search cost scales with map area x yaw hypotheses. A
  kilometres-long map explodes both runtime and memory. See
  `md_files/map-chunking.md`.
- **No map ahead of time = no offline preprocessing** for the test map. No
  prebuilt retrieval DB, no baked-in normals, no prior_map-specific tuning.
  Everything must be derived at runtime from whatever file the company drops in.

## What our code already does right

- `--map` is a runtime CLI arg; map statistics (z range -> slice bands, bbox,
  length/width, `query_half_extent_m`) are derived from the loaded file
  (`baselines/bl_bbs/run.py:207-217`), not hardcoded.
- No ground truth is needed at inference — the submission writer only needs
  scenario ids + poses.
- Orientation pruning and ceiling re-ranking gate on measured map properties
  (normal contrast, ceiling point overlap), not on dev constants.
- Float32 map loading and map chunking already exist.

## Exposed / to fix before end-term

1. **Map path & format.** Today we assume a `.pcd` passed via `--map`. Keep it a
   single, obvious configurable path and document in-code exactly where the
   company substitutes the new map. Handle a map that is far larger or smaller
   than dev, and confirm whether the format stays `.pcd`.
2. **Scale / memory.** `--workers 0` parallelises scenarios, but each worker
   rasterises + FFTs the *whole* map. Multi-km maps blow time and RSS. Need map
   tiling/chunking plus coarse-to-fine / branch-and-bound, or at minimum a
   bounded search window.
3. **Fixed search geometry.** `RESOLUTION_M = 0.25`, `YAW_STEP_DEG = 3.0`,
   fine yaw `0.5 deg / +-4.5 deg`. Probably too fine for a huge map, too coarse
   for a small room. Consider deriving these from map extent.
4. **`query_half_extent_m = min(75.0, min(length, width) / 2.5)`**
   (`run.py:217`). The 75 m cap assumes lidar range; revisit for very
   anisotropic (long corridor) or very small (room) maps.
5. **`SENSOR_HEIGHT_M = 1.0`.** Rig height is fixed by `docs/SENSORS.md` and the
   organisers imply the same rig — but confirm it still holds for the test rig.
6. **Modality split.** The current architecture is lidar-first with the camera
   as a cuttable tiebreaker. `bl_vpr_rerank` is the only camera touchpoint and
   it "cannot localize alone". A real lidar + camera fusion is now needed to
   cover camera-only and lidar-only features.
7. **Deliverable shape.** Make the entrypoint take `--map`, `--scenarios`,
   `--out`, with no checked-in submission artifact. Document the exact command
   the company should run.
8. **Ambiguity / hedging.** With fewer features and repeated warehouses,
   aliasing gets *worse*. Keep multi-hypothesis hedging; never commit all
   weight to one guess when uncertain.

## Checklist for next sessions

- [ ] Confirm the map format, filename, and mount path the company will
      substitute, and how it is wired into the code.
- [ ] Make the map path fully parameterised and documented in the `run.py`
      header and `README.md`.
- [ ] Audit for dev-map-tuned magic constants and derive them from the map at
      runtime (or gate them behind a measured condition).
- [ ] Benchmark runtime/memory on a synthetic kilometres-long (or at least much
      larger) map and verify chunking actually bounds memory.
- [ ] Verify the pipeline runs on a completely different map (small room and
      large hall) with zero code edits.
- [ ] Decide the camera-lidar fusion approach for camera-only / lidar-only
      features.
- [ ] Keep multi-hypothesis hedging.
- [ ] Ensure the submission is produced by code at eval time; do not hand in a
      CSV.

## Open questions for the organisers

- Map format: still PCD, or another format? Mounted at a fixed path?
- Same sensor rig, calibration and `SENSOR_HEIGHT_M = 1.0` for the test set?
- Is the map complete, or partial / streamed?
- Is Track B in scope for end-term?
- Camera-only features: the map is LiDAR-derived and textureless — how are
  camera-observed features meant to be matched against it?
