"""Multi-slice 2D correlative BEV matching, the shared core behind bl_bbs and bl_retrieval_gicp.
Slices a point cloud into height bands, rasterizes each to an occupancy grid, and correlates
two grids at every translation in one FFT shot (not a per-pixel loop), which is what makes an
exhaustive SE(2) search over a whole warehouse tractable on a CPU.

Candidates are free to use, copy, or replace this module; nothing here reads from the prior map itself.
"""

from dataclasses import dataclass
import numpy as np


def build_slice_bands(z_min: float, z_max: float):
    """5 bands rescaled to the map's z-extent; top two (ceiling layer) weighted 2x per spec."""
    height = z_max - z_min
    fracs = [(0.0, 1 / 12), (1 / 12, 3.5 / 12), (3.5 / 12, 6.5 / 12), (6.5 / 12, 9.5 / 12), (9.5 / 12, 1.0)]
    bands = [(z_min + lo * height, z_min + hi * height) for lo, hi in fracs]
    weights = [1.0, 1.0, 1.0, 2.0, 2.0]
    return bands, weights


@dataclass
class BevGrid:
    grid: np.ndarray
    origin_x: float
    origin_y: float
    resolution: float


def rasterize_slice(points: np.ndarray, origin_x: float, origin_y: float,
                     length: float, width: float, resolution: float,
                     z_lo: float, z_hi: float) -> BevGrid:
    nx = max(1, int(np.ceil(length / resolution)))
    ny = max(1, int(np.ceil(width / resolution)))
    grid = np.zeros((nx, ny), dtype=np.float32)

    if points.shape[0] == 0:
        return BevGrid(grid, origin_x, origin_y, resolution)

    mask = (points[:, 2] >= z_lo) & (points[:, 2] < z_hi)
    pts = points[mask]
    if pts.shape[0] == 0:
        return BevGrid(grid, origin_x, origin_y, resolution)

    ix = ((pts[:, 0] - origin_x) / resolution).astype(np.int64)
    iy = ((pts[:, 1] - origin_y) / resolution).astype(np.int64)
    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    np.add.at(grid, (ix[valid], iy[valid]), 1.0)
    return BevGrid(np.minimum(grid, 1.0), origin_x, origin_y, resolution)


def rotate_points_2d(points: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    out = points.copy()
    out[:, 0] = c * points[:, 0] - s * points[:, 1]
    out[:, 1] = s * points[:, 0] + c * points[:, 1]
    return out


def correlate_translation_full(query_grid: np.ndarray, map_grid: np.ndarray):
    """Uncropped 2D cross-correlation, shape (mnx+qnx-1, mny+qny-1): result[p, q] is the score
    when query_grid's (0, 0) sits at map-relative (p-(qnx-1), q-(qny-1)), including negative
    map indices a naive "valid convolution" crop would drop. The map grid is demeaned first:
    floor and roof are near-continuous surfaces occupying ~97-98% of their height band, so raw
    dot-product correlation is dominated by trivial floor-matches-floor overlap and drowns out
    the sparse features (racks, lamps, HVAC) that actually carry localization signal."""
    map_f, map_shape = precompute_map_fft(map_grid, *query_grid.shape)
    return correlate_translation_full_precomputed(query_grid, map_f, map_shape)


# Both transforms are fed real occupancy grids and produce a real correlation,
# so the correlation is computed with the real FFT (rfft2/irfft2): half the
# spectrum, half the flops, half the memory of the naive complex fft2/ifft2.
#
# The padded length per axis must be >= mnx+qnx-1 (the full cross-correlation
# extent) to avoid circular wrap, but is otherwise free. numpy's FFT is fastest
# on lengths whose prime factors are all small; a prime length such as the 709
# this padding produced on the dev map forces pocketfft onto Bluestein's
# algorithm, which is several times slower per transform. `_next_smooth` rounds
# each axis up to the nearest 5-smooth length (720 in that case), which costs
# ~nothing in cells but removes the Bluestein fallback entirely.
_SMOOTH_PRIMES = (2, 3, 5)


def _next_smooth(n: int) -> int:
    """Smallest integer >= n with no prime factor above 5."""
    cand = n
    while True:
        x = cand
        for p in _SMOOTH_PRIMES:
            while x % p == 0:
                x //= p
        if x == 1:
            return cand
        cand += 1


def _conv_pad_shape(mnx: int, mny: int, qnx: int, qny: int):
    """FFT transform shape for correlating a (mnx, mny) map with a (qnx, qny)
    query: the minimal alias-free length per axis, rounded up to a 5-smooth
    length so numpy's FFT never falls back to Bluestein's algorithm."""
    return (_next_smooth(mnx + qnx), _next_smooth(mny + qny))


def precompute_map_fft(map_grid: np.ndarray, qnx: int, qny: int):
    """The map's demeaned FFT, which is loop-invariant across yaw hypotheses:
    only the query rotates, the map never does. Computing it inside the yaw
    loop costs one of the three transforms per (yaw, slice) for nothing, at
    120 yaws x 5 slices that is 600 map FFTs where 5 suffice.

    Uses the real FFT (grids are real) at a smooth padded shape; see the
    module notes above _next_smooth.

    Returns (map_f, map_shape) for correlate_translation_full_precomputed.
    """
    mnx, mny = map_grid.shape
    pad = _conv_pad_shape(mnx, mny, qnx, qny)
    map_f = np.fft.rfft2(map_grid - map_grid.mean(), s=pad)
    return map_f, (mnx, mny)


def correlate_translation_full_precomputed(query_grid: np.ndarray, map_f: np.ndarray, map_shape):
    """correlate_translation_full against an already-transformed map. The pad
    size is a function of both shapes, so map_f must have been built with this
    query's dimensions.
    """
    mnx, mny = map_shape
    qnx, qny = query_grid.shape
    pad = _conv_pad_shape(mnx, mny, qnx, qny)
    query_f = np.fft.rfft2(query_grid[::-1, ::-1], s=pad)
    corr = np.fft.irfft2(map_f * query_f, s=pad)
    return corr[:mnx + qnx - 1, :mny + qny - 1], (qnx, qny)


def reference_point_scores(full_corr: np.ndarray, qnx: int, qny: int, ref_i: int, ref_j: int,
                            mnx: int, mny: int) -> np.ndarray:
    """Re-indexes a correlate_translation_full output by an arbitrary reference point
    (ref_i, ref_j) inside the query grid, e.g. a sensor centered in a grid that also covers
    points behind/left of it, instead of the query's own (0, 0) corner."""
    p0 = (qnx - 1) - ref_i
    q0 = (qny - 1) - ref_j
    out = np.zeros((mnx, mny), dtype=full_corr.dtype)

    src_i_lo, src_i_hi = max(0, -p0), min(mnx, full_corr.shape[0] - p0)
    src_j_lo, src_j_hi = max(0, -q0), min(mny, full_corr.shape[1] - q0)
    if src_i_hi > src_i_lo and src_j_hi > src_j_lo:
        out[src_i_lo:src_i_hi, src_j_lo:src_j_hi] = \
            full_corr[p0 + src_i_lo:p0 + src_i_hi, q0 + src_j_lo:q0 + src_j_hi]
    return out


def match_scan_to_map(scan_local: np.ndarray, map_points: np.ndarray,
                       length: float, width: float, slice_bands, slice_weights=None,
                       resolution: float = 0.25, yaw_step_deg: float = 3.0,
                       query_half_extent_m: float = 75.0,
                       fine_yaw_step_deg: float = None, fine_yaw_win_deg: float = 4.5,
                       yaw_candidates_deg: np.ndarray = None,
                       refine_step_m: float = None, refine_radius_m: float = 0.2,
                       refine_top_k: int = 2):
    """Exhaustive SE(2) correlative match. Returns (best_x, best_y, best_yaw, best_score,
    per_slice_scores_at_best); per_slice_scores lets a caller print the "ceiling saves you"
    breakdown.

    The coarse pass samples yaw on the fixed `yaw_step_deg` grid, so the true yaw can fall up
    to half a step away from any sample (1.5 deg on the default 3 deg grid). That is enough
    query mis-rotation for a near-identical bay a hundred metres away to out-score the true
    one (scenario 000014). Passing a nonzero `fine_yaw_step_deg` enables a second pass that
    re-correlates at fine yaw steps across a +-`fine_yaw_win_deg` window centred on the coarse
    winner (translation free to move), keeping the best of the two passes. Default None keeps
    the single coarse pass, so existing callers and baselines are unaffected.

    `yaw_candidates_deg` replaces that coarse grid outright with an explicit set of yaw
    hypotheses, in degrees. It exists so a caller that already knows where the yaw is -- see
    `common.orientation`, which pins it to four 90-deg-spaced candidates in a Manhattan
    building -- can skip the exhaustive sweep rather than pay for it. Default None keeps the
    `yaw_step_deg` grid, so this is opt-in and no existing caller changes behaviour. The fine
    pass, if enabled, still runs unchanged around whichever coarse yaw wins.

    `refine_step_m` enables a post-search sub-cell translation refinement. The winner sits on
    the `resolution` lattice, so its true position can be up to half a cell away in each axis;
    the refinement takes the top `refine_top_k` distinct peaks of the winning yaw's combined
    grid and re-scores each on a `refine_step_m` lattice within `+-refine_radius_m`, yaw fixed.
    The peaks share the winning yaw, so this is exactly the "true pose is within a lattice cell
    of a surviving peak" case: the extra search costs one rasterization per offset per peak and
    one dot product against the map patch, no second FFT (see the block below). The
    highest-scoring refined placement is returned, along with its per-band scores. Default None
    keeps the plain lattice answer, so existing callers are unaffected."""
    weights = slice_weights or [1.0] * len(slice_bands)
    map_grids = [rasterize_slice(map_points, 0.0, 0.0, length, width, resolution, z_lo, z_hi).grid
                 for z_lo, z_hi in slice_bands]
    nx, ny = map_grids[0].shape
    ref_px = int(round(query_half_extent_m / resolution))
    if ref_px >= min(nx, ny):
        raise ValueError(f"query_half_extent_m={query_half_extent_m} doesn't fit inside the map grid")

    if yaw_candidates_deg is None:
        yaws = np.arange(0.0, 2 * np.pi, np.radians(yaw_step_deg))
    else:
        yaws = np.radians(np.asarray(yaw_candidates_deg, dtype=np.float64))
        # An empty or non-finite candidate set would leave `best` at -inf and hand the caller
        # per_slice=None -- a crash several frames later in the reporting loop rather than
        # here. Pruning is an optimisation, so it must fail loudly and locally: a caller that
        # cannot produce candidates should pass None and take the yaw_step_deg grid instead.
        if yaws.size == 0 or not np.all(np.isfinite(yaws)):
            raise ValueError("yaw_candidates_deg must be non-empty and finite; "
                             "pass None to fall back to the yaw_step_deg grid")
    best = (0.0, 0.0, 0.0, -np.inf, None)

    # every query grid has the same shape regardless of yaw, so each slice's
    # map FFT can be built once here instead of once per yaw
    qn = max(1, int(np.ceil(2 * query_half_extent_m / resolution)))
    map_ffts = [precompute_map_fft(g, qn, qn) for g in map_grids]

    def search_yaw(yaw: float):
        """Correlate the scan rotated to one yaw over every translation; returns
        (i, j, score, per_slice_grids, combined) of the argmax cell. `combined` is returned so
        the optional sub-cell refinement below can extract the runner-up peak at this yaw."""
        rotated = rotate_points_2d(scan_local, yaw)
        per_slice = []
        combined = np.zeros((nx, ny), dtype=np.float32)
        for (z_lo, z_hi), (map_f, map_shape), w in zip(slice_bands, map_ffts, weights):
            query_grid = rasterize_slice(rotated, -query_half_extent_m, -query_half_extent_m,
                                          length=2 * query_half_extent_m, width=2 * query_half_extent_m,
                                          resolution=resolution, z_lo=z_lo, z_hi=z_hi).grid
            full_corr, (qnx, qny) = correlate_translation_full_precomputed(query_grid, map_f, map_shape)
            slice_scores = reference_point_scores(full_corr, qnx, qny, ref_px, ref_px, nx, ny)
            per_slice.append(slice_scores)
            combined += w * slice_scores
        i, j = np.unravel_index(np.argmax(combined), combined.shape)
        return i, j, float(combined[i, j]), per_slice, combined

    best_combined = None
    for yaw in yaws:
        i, j, score, per_slice, combined = search_yaw(yaw)
        if score > best[3]:
            best = (i * resolution, j * resolution, float(yaw), score,
                    [float(s[i, j]) for s in per_slice])
            best_combined = combined

    if fine_yaw_step_deg is not None and fine_yaw_step_deg > 0.0:
        # coarse winner is already evaluated; sweep the window around it and skip that centre
        c_deg = np.degrees(best[2])
        fine_yaws = np.arange(c_deg - fine_yaw_win_deg, c_deg + fine_yaw_win_deg
                              + fine_yaw_step_deg / 2, fine_yaw_step_deg)
        fine_yaws = fine_yaws[np.abs(fine_yaws - c_deg) > 1e-9]
        for yaw_deg in fine_yaws:
            yaw = np.radians(yaw_deg)
            i, j, score, per_slice, combined = search_yaw(yaw)
            if score > best[3]:
                best = (i * resolution, j * resolution, float(yaw), score,
                        [float(s[i, j]) for s in per_slice])
                best_combined = combined

    # Sub-cell translation refinement. The winning placement is a lattice point, so the true
    # pose can be up to half a cell away in each axis. Re-score the top few distinct peaks of
    # the winning yaw's combined grid on a finer translation lattice, yaw fixed. Because the
    # map grid is fixed, the demeaned occupancy patch under the query is constant across the
    # offsets, and the score at an offset is just the shifted query dotted against that patch
    # -- the same quantity the coarse pass computes, with no second FFT.
    if refine_step_m is not None and refine_step_m > 0.0 and best_combined is not None:
        work = best_combined.copy()
        peaks = []
        for _ in range(max(1, refine_top_k)):
            i, j = np.unravel_index(int(np.argmax(work)), work.shape)
            if float(work[i, j]) <= 0.0:
                break
            peaks.append((int(i), int(j)))
            i0, i1 = max(0, i - 8), min(nx, i + 9)   # same +-8-cell suppression as topk
            j0, j1 = max(0, j - 8), min(ny, j + 9)
            work[i0:i1, j0:j1] = -np.inf
        offsets = np.arange(-refine_radius_m, refine_radius_m + refine_step_m / 2, refine_step_m)
        rotated = rotate_points_2d(scan_local, best[2])
        refined = None
        for pi, pj in peaks:
            # demeaned occupancy patch aligned so patch[0, 0] is map cell (pi - ref_px, pj - ref_px):
            # matches reference_point_scores' indexing, so offset 0 reproduces the coarse score
            patches = []
            for g in map_grids:
                patch = np.zeros((qn, qn), dtype=np.float32)
                i_lo, j_lo = pi - ref_px, pj - ref_px
                si0, si1 = max(0, i_lo), min(nx, i_lo + qn)
                sj0, sj1 = max(0, j_lo), min(ny, j_lo + qn)
                if si1 > si0 and sj1 > sj0:
                    patch[si0 - i_lo:si1 - i_lo, sj0 - j_lo:sj1 - j_lo] = g[si0:si1, sj0:sj1]
                patches.append(patch - float(g.mean()))
            for dx in offsets:
                for dy in offsets:
                    shifted = rotated + np.array([dx, dy, 0.0], dtype=np.float32)
                    per = []
                    total = 0.0
                    for (z_lo, z_hi), patch, w in zip(slice_bands, patches, weights):
                        query_grid = rasterize_slice(
                            shifted, -query_half_extent_m, -query_half_extent_m,
                            length=2 * query_half_extent_m, width=2 * query_half_extent_m,
                            resolution=resolution, z_lo=z_lo, z_hi=z_hi).grid
                        s = float((query_grid * patch).sum())
                        per.append(s)
                        total += w * s
                    if refined is None or total > refined[0]:
                        refined = (total, pi * resolution + float(dx),
                                   pj * resolution + float(dy), per)
        if refined is not None:
            best = (refined[1], refined[2], best[2], refined[0], refined[3])

    return best


def match_scan_to_map_topk(scan_local: np.ndarray, map_points: np.ndarray,
                           length: float, width: float, slice_bands, slice_weights=None,
                           resolution: float = 0.25, yaw_step_deg: float = 3.0,
                           query_half_extent_m: float = 75.0,
                           fine_yaw_step_deg: float = 0.5, fine_yaw_win_deg: float = 4.5,
                           top_k: int = 3, per_yaw: int = 4, suppress_px: int = 8,
                           cluster_px: int = 8,
                           yaw_candidates_deg=None):
    """Exhaustive SE(2) match returning the top-K *distinct* bays instead of only the argmax.

    Mirrors `match_scan_to_map`'s coarse pass, but keeps a per-yaw peak list (local
    suppression), merges the same physical bay across neighbouring yaws by position, then runs
    the coarse-to-fine yaw refinement around each surviving peak (translation local).
    Returns a list of (x, y, yaw, score) sorted by score, best first.

    `yaw_candidates_deg` replaces the coarse grid with an explicit set of yaw hypotheses
    (e.g. from `common.orientation`), skipping the exhaustive 120-yaw sweep while preserving
    top-K peak extraction across the candidates."""
    weights = slice_weights or [1.0] * len(slice_bands)
    map_grids = [rasterize_slice(map_points, 0.0, 0.0, length, width, resolution, z_lo, z_hi).grid
                 for z_lo, z_hi in slice_bands]
    nx, ny = map_grids[0].shape
    ref_px = int(round(query_half_extent_m / resolution))
    if ref_px >= min(nx, ny):
        raise ValueError(f"query_half_extent_m={query_half_extent_m} doesn't fit inside the map grid")

    if yaw_candidates_deg is None:
        yaws = np.arange(0.0, 2 * np.pi, np.radians(yaw_step_deg))
    else:
        yaws = np.radians(np.asarray(yaw_candidates_deg, dtype=np.float64))
        if yaws.size == 0 or not np.all(np.isfinite(yaws)):
            raise ValueError("yaw_candidates_deg must be non-empty and finite; "
                             "pass None to fall back to the yaw_step_deg grid")

    qn = max(1, int(np.ceil(2 * query_half_extent_m / resolution)))
    map_ffts = [precompute_map_fft(g, qn, qn) for g in map_grids]

    combined_cache = {}

    def combined_at(yaw: float) -> np.ndarray:
        """Weighted per-slice correlation summed over all slices at one yaw, as an (nx, ny)
        score grid (the same quantity `match_scan_to_map` argmaxes over)."""
        key = round(float(yaw), 7)
        if key in combined_cache:
            return combined_cache[key]
        rotated = rotate_points_2d(scan_local, yaw)
        combined = np.zeros((nx, ny), dtype=np.float32)
        for (z_lo, z_hi), (map_f, map_shape), w in zip(slice_bands, map_ffts, weights):
            query_grid = rasterize_slice(rotated, -query_half_extent_m, -query_half_extent_m,
                                         length=2 * query_half_extent_m, width=2 * query_half_extent_m,
                                         resolution=resolution, z_lo=z_lo, z_hi=z_hi).grid
            full_corr, (qnx, qny) = correlate_translation_full_precomputed(query_grid, map_f, map_shape)
            slice_scores = reference_point_scores(full_corr, qnx, qny, ref_px, ref_px, nx, ny)
            combined += w * slice_scores
        combined_cache[key] = combined
        return combined

    # coarse pass: raw peaks per yaw with local suppression (mirrors tools/diag_aliasing.py)
    raw = []
    for yaw in yaws:
        work = combined_at(yaw).copy()
        for _ in range(per_yaw):
            i, j = np.unravel_index(int(np.argmax(work)), work.shape)
            sc = float(work[i, j])
            if sc <= 0.0:
                break
            raw.append((sc, i, j, float(yaw)))
            i0, i1 = max(0, i - suppress_px), min(nx, i + suppress_px + 1)
            j0, j1 = max(0, j - suppress_px), min(ny, j + suppress_px + 1)
            work[i0:i1, j0:j1] = -np.inf

    # merge the same physical bay across neighbouring yaws by grid position
    raw.sort(key=lambda p: -p[0])
    merged = []
    for sc, i, j, yaw in raw:
        if not any((m[1] - i) ** 2 + (m[2] - j) ** 2 <= cluster_px ** 2 for m in merged):
            merged.append([sc, i, j, yaw])

    if not merged:
        return [(0.0, 0.0, 0.0, 0.0)]

    # fine-yaw refinement around each surviving peak's yaw. The translation search is kept
    # LOCAL (a window around the peak's coarse cell): a translation-free fine pass would let
    # every peak converge onto the single global winner, collapsing distinct bays.
    window_px = 12  # ~3 m at 0.25 m resolution; captures sub-degree yaw shift, never a bay jump
    candidates = []
    for sc, i, j, yaw in merged[:top_k]:
        best = (i * resolution, j * resolution, float(yaw), sc)
        if fine_yaw_step_deg and fine_yaw_step_deg > 0.0:
            c_deg = np.degrees(yaw)
            fine_yaws = np.arange(c_deg - fine_yaw_win_deg, c_deg + fine_yaw_win_deg
                                  + fine_yaw_step_deg / 2, fine_yaw_step_deg)
            fine_yaws = fine_yaws[np.abs(fine_yaws - c_deg) > 1e-9]
            for yaw_deg in fine_yaws:
                combined = combined_at(np.radians(yaw_deg))
                i0, i1 = max(0, i - window_px), min(nx, i + window_px + 1)
                j0, j1 = max(0, j - window_px), min(ny, j + window_px + 1)
                local = combined[i0:i1, j0:j1]
                li, lj = np.unravel_index(int(np.argmax(local)), local.shape)
                i2, j2 = i0 + li, j0 + lj
                sc2 = float(combined[i2, j2])
                if sc2 > best[3]:
                    best = (i2 * resolution, j2 * resolution, float(np.radians(yaw_deg)), sc2)
        candidates.append(best)

    candidates.sort(key=lambda c: -c[3])
    return candidates
