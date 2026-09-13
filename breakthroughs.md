# Breakthroughs

## 1. Zero-Copy Parallelization & Hoisting Invariant Geometry
*   **The Problem:** The baseline `bl_bbs` is highly accurate due to its exhaustive SE(2) correlative search, but its sequential and per-scenario implementations were severely bottlenecked:
    1. Redundant frequency-domain calculations: The heavy `np.fft.rfft2` operation for the global warehouse map was being re-run for *every* individual scenario.
    2. Multi-processing memory overhead: Each worker process parsed the 200MB point cloud from disk independently, maxing out disk I/O and causing memory to scale at $\mathcal{O}(M \times W)$.
    3. Loop-invariant point cloud masking: Checking boolean boundaries for the Z-height of scan points was performed inside the 120+ yaw-step search loop instead of just once beforehand.
    4. Distance querying: Cropping the point cloud locally for ICP refinement was done with an $\mathcal{O}(N)$ brute-force Euclidean distance calculation across all 9 million map points.
*   **Why it matters:** By mathematically guaranteeing the exact same logic but shifting where the work is done, we were able to drive the runtime down to **2.40 seconds / scenario** (an incredibly massive speedup) while maintaining a **100% exact S-fine Success Rate** (Score: 99.94) across the 190 Track A Dev scenarios! We also fixed memory duplication, holding peak RSS down to roughly 1165 MB regardless of parallel worker count.
*   **Concrete Implementation Steps:**
    1. Hoisted the 5 map band iterations of `rasterize_slice` and `np.fft.rfft2` out into `main()` in `run.py` so they are computed exactly once per evaluation batch instead of per scenario.
    2. Leveraged `multiprocessing.shared_memory.SharedMemory` to allocate the map point array and the precomputed FFT arrays to a global zero-copy `/dev/shm` buffer. The spawned pool workers simply reconstruct pointers using `buffer=shm.buf`.
    3. Updated `match_scan_to_map` to pre-filter scan points into 5 separate 2D-only numpy arrays *before* the yaw loop, and added `rasterize_slice_2d` to skip the boolean height masks on every frame.
    4. Swapped the brute-force local map cropping natively with `scipy.spatial.cKDTree` initialized inside `_init_worker` upon the shared map memory array, instantly reducing the scenario query time to $\mathcal{O}(\log N)$.

## 2. Fast Inverse FFT Hoisting & Compiled Rasterization
*   **The Problem:** Even with global optimization, the inner yaw-search loop remained Python-heavy:
    1. `np.fft.irfft2` was being called 5 times *per rotation* (1 for each z-band) to reconstruct the spatial correlation.
    2. `np.add.at` used in the 2D grid generation runs entirely unbuffered through the Python C-API overhead, causing a severe bottleneck.
    3. `o3d...estimate_normals` was being blindly re-computed dynamically on each 10m cropped geometry block for ICP refinement.
    4. Millions of unnecessary floating point arrays were being allocated to garbage collection via `.copy()`.
*   **Why it matters:** Squeezing maximum algorithmic efficiency allows the correlative grid-search to run almost instantly. 
*   **Concrete Implementation Steps:**
    1. Exploited the linearity of the Fourier transform: mathematically folded the 5 inverse FFT computations into a single frequency-domain summation array `sum_f += (w * map_f) * query_f`, executing `irfft2(sum_f)` only once per yaw instead of five.
    2. Replaced `np.add.at` with 1-dimensional C-compiled `np.bincount` and mapped it back into the voxel grid using `.reshape()`.
    3. Hoisted `estimate_normals` to globally compute perfectly 'baked-in' map normals exactly once in `main()`, assigning them to a second `SharedMemory` block to be sliced cleanly by the `cKDTree`.
    4. Replaced memory allocations in `rotate_points_2d` with bare `np.empty_like`.
