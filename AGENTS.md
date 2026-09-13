# AGENTS.md — Eternal.ag GLoc Challenge

## Mission

Given **one LiDAR sweep + one forward-facing camera image** (plus camera
intrinsics, sensor calibration, and a prior 3D LiDAR map of a large,
deliberately repetitive warehouse), and **no GPS, no initial pose
estimate**, recover the robot's full **6-DoF pose** in the map's frame.
The warehouse's rack level is intentionally near-featureless to LiDAR
alone (many aisle cells look identical); the ceiling structure (trusses,
lamp grid, HVAC, skylights) and the camera (signage, posters, floor
markings) are what actually disambiguate it. A solution must be accurate
*and* efficient (runtime + memory) at scale.

Repository: https://github.com/Pana1v/eternal-gloc-challenge (branch `master`)

Whenever you discover a "breakthrough" (a non-obvious optimization, a
bottleneck, or an insight that meaningfully improves accuracy/runtime),
record it in `breakthroughs.md` at the repo root — each entry must state
the problem, why it matters (how it benefits us), and the concrete
implementation steps.

## Session handoff (state at end of first session)

- **Session-context files** (read these for full reasoning): `deepseek_sol.md`
  (the "how to solve it" prompt + final architecture), `pipeline_workflow.md`
  (nitty-gritty `bl_bbs` breakdown + runtime analysis), `useful stuff.md`
  (all commands + operational lessons).
- **Decisions locked in:** Track A only; do NOT compromise speed — maintain
  accuracy while REDUCING compute; a scalable version is wanted; nothing
  implemented yet (analysis/design phase).
- **Environment:** repo cloned, `map/prior_map.pcd` downloaded (202 MB).
  Docker daemon up but the user is NOT yet in the `docker` group (needs
  `sudo usermod -aG docker $USER` + `newgrp docker`); pip fallback needs
  `scipy` + `open3d` only.
- **Measured on this machine** (Ryzen 7 4700U, 8C/8T, 7.1 GB RAM): `bl_bbs
  --workers 1` = **19.87 s/scenario**, peak RSS **1708 MB**. The published
  2.65 s/scenario is wall-clock throughput on undocumented (likely 16-core)
  hardware with `--workers 0`.
- **The whole remaining accuracy gap is one alias miss** (`000014`, 110.2 m
  off, loss 0.70 of the total 0.904). See `breakthroughs.md` #6 for the
  reframing (alias offset > LiDAR range ⇒ information is in the map; it's a
  representation-resolution problem).
- **Current recommended architecture:** keep the exhaustive-guarantee search;
  hoist loop-invariant map rasterization+FFT; merge redundant bands; use
  baked-in normals; coarse-to-fine yaw; Cartographer-style branch-and-bound
  as the scalable core; top-K peak extraction + fine-3D/normal disambiguation
  + margin-based hedging on top. Camera is a cuttable tiebreaker only.

## Read these first, in order

1. `README.md` — 5-minute path, results table, repo layout
2. `docs/CHALLENGE.md` — full problem statement, both tracks, scoring formulas, submission format
3. `docs/RULES.md` — what's allowed / forbidden
4. `docs/SENSORS.md` — exact rig spec (lidar + camera params, `calib.json` schema)
5. `docs/BASELINES.md` — deep dive on all 4 shipped baselines, failure analysis, per-tier breakdown

## Environment setup

**Primary — Docker:**
```bash
docker build -f docker/runtime.Dockerfile -t eternal-gloc-runtime .
```
The image is `ubuntu:24.04` + `python3.12`, with `build-essential cmake
pkg-config libeigen3-dev libgl1 libgomp1` as system deps. It has **no
`COPY`** — it's a runtime only; the repo and any fixture data arrive by
bind mount (see the `dr()` helper in `run_all.sh` / `ci/smoke_test.sh` for
the exact invocation pattern, including `--user "$(id -u):$(id -g)"` so
outputs aren't root-owned).

**Fallback — pip.** No `requirements.txt` ships anywhere in the repo; the
full dependency list is only declared inside `docker/runtime.Dockerfile`:
```bash
pip install numpy scipy open3d opencv-python-headless onnxruntime pillow matplotlib
```
Time-box this whole step to **~45 minutes** — Docker first, fall back to
pip if Docker fights you, don't burn more time than that on plumbing.

## Get the data

- The 40 Track A dev scenarios **and their ground truth already ship** in
  `scenarios/dev/` (`scenarios/dev/A/000000` … `000039`,
  `scenarios/dev/gt/A.txt`). Nothing to fetch for these.
- The prior 3D map does **not** ship (202 MB, over GitHub's 100 MiB
  tracked-file limit) — fetch it explicitly:
  ```bash
  ./tools/fetch_map.sh
  ```
  Downloads `map/prior_map.pcd` from a GitHub release tag (`dev-map-v1`)
  and verifies a sha256 checksum; re-running when the file already matches
  is a no-op.
- **No Track B dev data ships in this checkout** (no `scenarios/dev/B/`),
  even though `docs/CHALLENGE.md` documents the Track B format in full —
  see Discrepancy #2 below.

## Look at the problem before building anything

```bash
python tools/viewer.py scenarios/dev/A/000000 --map map/prior_map.pcd
```
Opens the raw scan **floating disconnected** from the map — this *is* the
problem, made visible — plus the camera image in a second window. Then
snap it into place with ground truth:
```bash
python tools/viewer.py scenarios/dev/A/000000 --map map/prior_map.pcd \
    --show-gt "<pose line from scenarios/dev/gt/A.txt>"
```
`--show-gt` accepts either a bare 12-float KITTI line or one prefixed with
a `scenario_id` (how the gt file stores it) — both parse. `--dry-run`
loads/transforms and prints shapes without opening a window (useful
headless / in CI). Do this for 2–3 scenarios before writing any matching
code.

## Data format

### Track A (single-shot) — the only track with local dev data
```
000000/
├── lidar.pcd          # one 360° sweep, sensor-local frame, XYZ only
├── camera.png         # 1280x800 RGB, forward-facing
├── camera_info.json   # pinhole intrinsics K (row-major 3x3) + distortion (zeros — undistorted)
├── calib.json         # T_base_lidar (always identity), T_base_camera, gravity_in_base, rig spec
└── meta.json           # scenario_id, track, world_id
```
Every scenario is in its **own local frame** — nothing ties it to the map
or to any other scenario. Target output: `T_map_base`, the rig's pose at
the scan instant.

### Track B (motion budget) — documented, but not present as local dev data
```
000000/
├── steps/000/ {lidar.pcd, camera.png}
├── steps/001/ ...              # up to step 039, a ~20 m driven sequence
├── odometry.txt                 # KITTI 3x4 poses relative to step 0, realistically noisy
├── imu.csv                      # 200 Hz: t_rel,ax,ay,az,gx,gy,gz (m/s^2, rad/s)
├── camera_info.json / calib.json / meta.json
```
Read as much or as little of the sequence as you need before committing.
Output: the pose of **step 0** plus a declared `steps_used` — reading
further costs you on the scoring budget term. Fusing `imu.csv` with
`odometry.txt` "should beat wheel odometry alone" per `docs/SENSORS.md`.

## Sensor rig (`docs/SENSORS.md`)

| | |
|---|---|
| Lidar beams | 32 |
| Lidar horizontal samples | 1800 (0.2° resolution, full 360°) |
| Lidar vertical FOV | −15° to +45° (asymmetric upward — reaches the ceiling from any drivable pose) |
| Lidar range | 0.5 m – 70 m, Gaussian noise σ = 0.02 m |
| Camera resolution | 1280 × 800, RGB |
| Camera HFOV | 90° |
| Camera mount | +10° pitch up from horizontal, ~0.10 m forward of the lidar |
| Rig height off floor | fixed at **1.0 m** (all baselines hardcode `SENSOR_HEIGHT_M = 1.0`) |

`T_base_lidar` in `calib.json` is always identity (the lidar frame **is**
the rig's base frame). `gravity_in_base` is given — a real AMR gets this
from its own IMU/leveling, so you don't need to estimate it from a single
Track A snapshot.

## Submission format

One line per (scenario, hypothesis):
```
<scenario_id> <k> <w> [<steps_used>] r11 r12 r13 tx r21 r22 r23 ty r31 r32 r33 tz
```
- `k ∈ {0,1,2}`: up to 3 pose hypotheses per scenario, most confident first. One hypothesis is fine — you don't have to submit 3.
- `w`: confidence weight; weights for one scenario must sum to **≤ 1**.
- `steps_used`: Track B only, immediately after `w`.
- 12 trailing values: KITTI 3×4 row-major `T_map_base`, written at `%.9e`
  precision by the reference `SubmissionWriter`
  (`baselines/common/submission_writer.py`).

## Scoring — exact formulas (`eval/metrics.py`, matches `docs/CHALLENGE.md`)

```
e_t = ||trans(T_gt^-1 @ T_hat)||           # meters, full 3D
e_r = geodesic rotation angle(T_gt, T_hat)  # degrees
```

Success thresholds:
- **S-fine**: `e_t ≤ 0.5 m` and `e_r ≤ 5°` (tight enough for a local scan-matcher to converge from)
- **S-coarse**: `e_t ≤ 2.0 m` and `e_r ≤ 10°` (right aisle, wrong meters) — **the PDF problem statement never mentions this second threshold**, only the repo does

Per-scenario bounded loss:
```
L   = 0.7 * min(e_t / 2.0, 1) + 0.3 * min(e_r / 20°, 1)     # Track A, in [0, 1]
L_B = 0.75 * L + 0.25 * (steps_used / 40)                     # Track B
```
A scenario with no submitted answer scores `L = 1` (worst possible).

Multi-hypothesis, weights `w_k` summing to `≤ 1`:
```
L = Σ_k( w_k * L(T_hat_k) ) + (1 − Σ_k w_k) * 1
```
**Unallocated confidence mass is charged the maximum loss.** Only hedge
with weight you actually believe in — splitting weight across genuinely
ambiguous aliases caps your worst case, but leaving weight unallocated is
never free and gambling it all on one guess when you're unsure is worse
than hedging.

Headline score: `Score = 100 * (1 − mean(L))` over the eval set, reported
per track and per difficulty tier where available. SR@fine and SR@coarse
are also reported.

## Rules (`docs/RULES.md`)

**Allowed**
- Anything CPU-only, inside `docker/runtime.Dockerfile` (or a Dockerfile `FROM` it).
- Rendering **virtual/synthetic scans from the prior map** to build a retrieval database — encouraged; `bl_bbs` and `bl_retrieval_gicp` both use variants of this.
- Pretrained feature extractors up to **200 MB**, provided they run fully offline inside the image.
- Any classical or learned method you implement yourself, using only shipped data.
- Using the dev-set ground truth freely for experimentation and tuning.

**Forbidden**
- Runtime internet access from inside the container during scoring.
- Hand-annotating, manually inspecting, or otherwise using human judgment on individual **eval** scenarios.
- Any per-scenario human input in the scoring loop — submission must run unattended, start to finish.
- CPU-only / must-run-in-Docker / no-internet-during-scoring / no-manual-input are also restated directly in the PDF problem statement.

**Spirit-of-the-rules test**: would this still work if the eval set were
regenerated from a fresh seed tomorrow? The hidden eval set is
anonymized (shuffled scenario IDs, randomized local frames, no ground
truth) specifically so a submission has to actually solve localization
rather than memorize or game the dev scenarios — and it is **significantly
larger** than the 40 dev scenarios. Don't overfit thresholds, patterns, or
numerical observations tuned on dev.

## Deliverables / Tasks (PDF Task 01–03)

**Task 01 — Localisation method development.** Working pipeline that
estimates 6-DoF pose from sensor data + prior map. May improve the
provided baseline (`bl_bbs` is the strongest shipped one) or build your
own; LiDAR-only, camera-assisted, or fused. Deliver: working pipeline,
methodology description, experimental results, comparison against
baselines.

**Task 02 — Efficient implementation.** Optimize runtime, memory,
scalability to larger maps, search efficiency, robustness to repetitive
environments. Computational efficiency is graded directly, not just a
tie-breaker. Deliver: executable implementation, runtime/memory
measurements, trade-off discussion, explanation of how it scales to
larger maps.

**Task 03 — Validation & Analysis.** Evaluate on the dev set: accuracy,
failure cases, ambiguous locations, effectiveness of visual info, effect
of algorithmic choices, runtime/memory. Deliver: quantitative evaluation,
failure-case analysis, comparison against baselines, key
observations/conclusions.

Write-up is capped at **2 pages**.

## Grading weights — sources conflict, see Discrepancy #1

Confirm with organizers which rubric is authoritative before allocating
effort between accuracy work, the write-up, and code/compute polish.

## Baselines shipped (`docs/BASELINES.md`, `baselines/`)

All four take `--scenarios <dir> --map <prior_map.pcd> --out <submission.txt>`
(`bl_vpr_rerank` additionally requires `--hypotheses <submission.txt>` — it
cannot localize on its own).

| baseline | what it does | score | SR@fine | SR@coarse | sec/scenario | peak RSS |
|---|---|---|---|---|---|---|
| **`bl_bbs`** (B1, the workhorse) | Flattens scan+map into 5 height bands, **exhaustive** FFT-accelerated SE(2) correlative search (every east/north/heading placement — quarter-metre grid, 3° yaw step), top two ("ceiling") bands weighted 2×, demeaned grids (so a near-solid surface contributes ~nothing), point-to-plane ICP refinement | 97.74 | 0.975 | 0.975 | 2.65 | 1100 MB |
| **`bl_vpr_rerank`** (B3) | Re-ranks/re-weights another method's top-K hypotheses via camera-vs-map **edge agreement** (structural, not appearance — the map has no texture). Cannot localize alone; ties `bl_bbs` here only because it was fed a single already-good hypothesis with nothing to re-rank | 97.74 | 0.975 | 0.975 | not recorded | not recorded |
| **`bl_ga`** (B4) | Evolutionary/genetic pose search: 300 random SE(2) guesses, fitness = **per-height-band inlier fraction averaged** (band-averaging, not point-weighting, is what lets the sparse ~3%-of-points ceiling truss/lamp/HVAC band actually disambiguate instead of being drowned by the near-solid floor/roof), 40 generations, mutation-only by default; submits up to 3 surviving modes as hypotheses. Stochastic — `--seed 0` gives 27.96, spans 27.96–32.05 across 5 seeds | 27.96 (seed 0) | 0.125 | 0.125 | 10.27 | 1100 MB |
| **`bl_retrieval_gicp`** (B2) | Builds a database of virtual viewpoints sampled every 2 m from the prior map, retrieves via a rotation-invariant polar-histogram/ring descriptor, recovers heading by circular cross-correlation, refines with GICP-style ICP. Cost scales with **database size**, not map area — the scalable alternative to `bl_bbs`'s exhaustive grid, but markedly more alias-prone here | 7.63 | 0.000 | 0.000 | 23.27 | 1218 MB |
| random guess | reference floor | 1.64 | – | – | – | – |

Per-tier (T1 = no measured alias, n=9; T2 ≤3 aliases, n=8; T3 more
aliases, n=23 — descriptive, **not** a strict difficulty ranking; `bl_bbs`
actually scores perfectly on T3 and dips on T2):

| method | T1 | T2 | T3 |
|---|---|---|---|
| `bl_bbs` / `bl_vpr_rerank` | 99.76 | 90.99 | 99.30 |
| `bl_ga` | 19.78 | 44.92 | 25.26 |
| `bl_retrieval_gicp` | 6.63 | 7.44 | 8.08 |

**Why exhaustive search wins here — the central lesson of this
challenge.** The rack level is intentionally repetitive, so the
correlative/inlier scoring surface has thousands of near-equal peaks.
Sampled or summarized search (`bl_ga`, `bl_retrieval_gicp`) can converge
on a good-enough peak that isn't the true one. `bl_bbs` scores literally
every placement (28.5M placements on the dev map: a 640×372 grid ×
120 headings) and still finishes *faster* than `bl_ga`'s 12,300-sample
search, because one FFT prices an entire translation grid at once. If you
build something faster than `bl_bbs`, the goal is to **keep the
exhaustiveness guarantee while cutting per-placement cost** (branch and
bound, coarse-to-fine, etc.) — not to sample less densely, which is what
already fails for the other two baselines.

Known map structure worth exploiting or watching for: **5 m rack row
pitch, 20 m structural column spacing, ~52 m rack-block repeat**. The
above-rack band (trusses/lamps/HVAC — only ~3% of scan points, ~0.211
plan-view occupancy) is the real disambiguator; the roof deck is a
near-solid 0.993-occupancy surface that contributes almost nothing once
correlation grids are demeaned (an empty cell should score negative, not
zero — see `baselines/common/bev.py`).

## Known hard failure case: scenario `000014`

The one dev scenario `bl_bbs` (the best baseline) gets wrong. Its estimate
matches ground truth to within **3 mm northing and 0.06° heading**, but
sits **110.2 m along the aisle** on a bay that looks geometrically
identical — textbook rack-level aliasing beating an otherwise-exact
matcher. Inspect this scenario specifically (via `eval/score.py`'s HTML
report, or `tools/viewer.py`) to see exactly what LiDAR-only geometry
cannot resolve and why the camera image is the tie-breaker.

## Key commands

```bash
# Build the runtime image
docker build -f docker/runtime.Dockerfile -t eternal-gloc-runtime .

# Fetch the prior map (202 MB, GitHub release, sha256-checked)
./tools/fetch_map.sh

# View a scenario: disconnected, then snapped to ground truth
python tools/viewer.py scenarios/dev/A/000000 --map map/prior_map.pcd
python tools/viewer.py scenarios/dev/A/000000 --map map/prior_map.pcd \
    --show-gt "<line from scenarios/dev/gt/A.txt>"

# Run the strongest baseline
python baselines/bl_bbs/run.py --scenarios scenarios/dev/A \
    --map map/prior_map.pcd --out submission.txt --workers 0

# Score + build the self-contained HTML report (pass --map for the scenario-map section)
python eval/score.py --submission submission.txt --gt scenarios/dev/gt/A.txt \
    --track A --split dev --method bbs --out-dir results --map map/prior_map.pcd

# The other three baselines
python baselines/bl_ga/run.py --scenarios scenarios/dev/A --map map/prior_map.pcd \
    --out submission_ga.txt --seed 0
python baselines/bl_retrieval_gicp/run.py --scenarios scenarios/dev/A \
    --map map/prior_map.pcd --out submission_ret.txt
python baselines/bl_vpr_rerank/run.py --scenarios scenarios/dev/A --map map/prior_map.pcd \
    --hypotheses submission.txt --out submission_reranked.txt

# End-to-end sanity check against a tiny synthetic fixture — no map/scenario download needed
FIXTURE=/tmp/gloc-fixture ./run_all.sh
# or the shorter CI version:
./ci/smoke_test.sh
```

`eval/score.py` full flags: `--submission` (required), `--gt` (required),
`--track {A,B}` (required), `--out-dir` (default `results`), `--split`
(default `dev`), `--method`, `--tiers` (optional private CSV
`scenario_id,tier`), `--random-trials` (default 200), `--no-plots`,
`--map` (enables the report's scenario-map section).

## Repo layout

```
baselines/common/             shared BEV matching (bev.py), ICP refinement (icp.py), submission writer
baselines/bl_bbs/             B1 — multi-slice correlative search (current best)
baselines/bl_retrieval_gicp/  B2 — polar-histogram retrieval + GICP-style refinement
baselines/bl_vpr_rerank/      B3 — camera edge re-ranking (needs another method's hypotheses)
baselines/bl_ga/              B4 — evolutionary pose search
eval/                         official scorer (score.py), metrics.py, HTML report (report.py), plots
tools/                        fetch_map.sh, viewer.py, render_search_animation.py
docker/runtime.Dockerfile     the exact image your submission must run in
ci/smoke_test.sh              end-to-end sanity check
scenarios/dev/A/              40 Track A dev scenarios (000000–000039)
scenarios/dev/gt/A.txt        ground truth poses for the dev scenarios
```
Baseline internal numbering (B1=`bl_bbs`, B2=`bl_retrieval_gicp`,
B3=`bl_vpr_rerank`, B4=`bl_ga`) shows up in code comments and
`docs/BASELINES.md`; the directory names are what you actually invoke.

## Research directions worth investigating before building

These map directly onto the challenge's two hard parts — avoiding
exhaustive search at scale without losing `bl_bbs`'s alias-resistance, and
actually fusing the camera with a textureless LiDAR map:

- **Place recognition / global descriptors** — Scan Context, OverlapNet,
  M2DP. Could front-run or replace `bl_bbs`'s brute force with a
  retrieval step, *if* it can be made alias-aware — otherwise it risks
  `bl_retrieval_gicp`'s failure mode (retrieval alone is not exhaustive
  and is markedly more alias-prone on this map).
- **Globally-optimal / branch-and-bound registration** — Go-ICP, general
  branch-and-bound point cloud registration, FPFH global registration.
  Likely the most promising direction for Task 02: a way to get `bl_bbs`'s
  exhaustiveness *guarantee* without literally scoring every cell.
- **Hierarchical / coarse-to-fine localization** — the same principle
  `bl_retrieval_gicp` attempts (and underperforms at here); worth
  understanding exactly why, and whether a coarser *exhaustive* first
  stage (à la `bl_bbs`) is what actually fixes it.
- **Camera-to-LiDAR-map matching** — HLoc, CMRNet, 2D-3D cross-modal place
  recognition. The real published techniques for this challenge's
  genuinely hard part: matching a camera photo against a LiDAR-only,
  textureless map. `bl_vpr_rerank`'s edge-agreement approach is one simple
  version of this but explicitly "cannot localize alone" — check whether
  these can.
- **Disambiguation** — particle filters, multi-hypothesis tracking,
  symmetric-environment localization ambiguity literature. Directly
  relevant to the multi-hypothesis scoring (up to 3 weighted guesses) and
  to scenario `000014`'s exact failure mode: how do real systems decide
  two candidate poses are genuinely different answers rather than just
  noise, before committing confidence weight to both?
- **Adaptive Monte Carlo Localization** — worth knowing as prior art for
  global localization even though it's normally used with a motion
  sequence (closer to this challenge's Track B than Track A).

## Discrepancies found (PDF problem statement vs. the linked GitHub repo)

1. **Grading rubric conflicts outright.** The PDF states: Localisation
   score 60%, Understanding (write-up) 20%, Code Quality & Compute 20%.
   The repo (`docs/CHALLENGE.md`, echoed in `README.md`) states: 40% eval
   score, 30% method write-up, 20% code quality, **10% experimental
   hygiene** (ablations on the dev set, sane defaults) — a fourth
   component the PDF never mentions. These can't both be the live rubric
   — confirm with organizers which is authoritative before allocating
   effort. If the repo is right, the write-up (and a dedicated
   experimental-hygiene component) matter proportionally more than the
   PDF implies.
2. **Track B is entirely absent from the PDF.** The PDF only describes a
   single LiDAR scan + single camera image (Track A). The repo documents
   a full second track — a ~20 m / 40-step driven sequence with odometry
   + IMU, its own loss formula, its own submission-line format — that the
   PDF never mentions at all. However, **no Track B dev data ships in
   this repo checkout** (only `scenarios/dev/A/` exists), so it's unclear
   whether Track B is actually in scope for this hackathon iteration or
   is challenge infrastructure not yet turned on. Worth a direct question
   to the organizers rather than assuming either way.
3. **A 4th baseline exists in the repo that the PDF's results table
   omits.** The PDF lists only BL_BBS, BL-GA, BL-Retrieval-GICP, and
   random guess. The repo also ships `bl_vpr_rerank` (camera edge
   re-ranking), which ties `bl_bbs` at 97.74 in the published table
   (though only because it was fed a single already-good hypothesis with
   nothing left to re-rank). Since it's the one baseline that touches the
   camera at all, don't miss it just because the PDF's table doesn't list
   it.
4. **Minor, repo-internal (not a PDF conflict):**
   `.github/workflows/autograde.yml` reads ground truth from
   `data/dev/gt/{A,B}.txt`, but every other source in the repo (README,
   tools, and the files actually on disk) uses `scenarios/dev/gt/A.txt`.
   Looks like a stale path left over from a directory rename in that one
   CI script — flagging in case it causes confusion, but it's very
   unlikely to be what the real official grading pipeline uses.
5. **Omission, not a conflict:** the PDF states the 0.5 m / 5° "close"
   threshold but never mentions the repo's second, looser **S-coarse**
   threshold (2.0 m / 10°), which the baselines' results tables and the
   HTML report both report alongside S-fine.
