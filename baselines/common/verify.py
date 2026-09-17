"""Multi-band scan-to-map consistency: the candidate *verification* metric.

`common/bev.py` produces the candidate *generation* metric -- a weighted sum of
binary occupancy cross-correlations, which is excellent at what it does (one FFT
prices an entire translation grid, so the SE(2) search stays exhaustive) and poor
at deciding between the candidates it generates. Two properties make it poor:

  * it is an unnormalized inner product, so its magnitude scales with how much
    occupancy happens to sit in the query grid -- measured over the dev map, the
    query's own occupied-cell count moves 11% across the 120-yaw grid, so
    different yaws are compared in different units;
  * it scores *cells* of a binary 0.25 m union, so two rack rows 5 m apart are
    the same picture and there is no resolution below the cell to tell them
    apart.

This module is the verification counterpart: a normalized, point-based,
threshold-free scan-to-map consistency score in [0, 1] that is comparable across
poses, across bands, and across scenarios. It is the same family of measure as
`common/ambiguity.py`'s ceiling alignment -- measured there to rank the true
candidate first in 24/26 alias cases where the coarse score manages 2/26 -- but
generalized off the single ceiling band and given a soft, no-hard-threshold form.

Deliberately independent of the BEV score and of ICP fitness (which was measured
not to separate the aliases).

Cost note. The map index is built once per worker; the per-candidate cost is one
KD query per *subsampled* scan point. Querying all 57k points of a scan against
the full map is ~150 ms, which at 80 candidates would double the pipeline's
per-scenario runtime, so `subsample_scan` caps the query set: the inlier fraction
is a mean over points, and 8000 samples estimate it to well under a percent.
"""

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

SENSOR_HEIGHT_M = 1.0  # rig height (docs/SENSORS.md); lifts scan z into the map frame

# Voxel size for the map index. This cannot be copied from `ambiguity.py`'s 0.1 m:
# that index only covers the top band (1/12 of the map) whereas this one covers
# all of it, and on the dev map 0.1 m over everything is 6.2 M points ~= 434 MB of
# KD-tree, against a whole-run budget of ~600 MB. 0.2 m is 1.79 M points.
#
# The cost of a coarser voxel is a one-sided distance error: keeping one
# representative per voxel can only push a measured nearest-neighbour distance
# *out*, by at most half a voxel diagonal (0.17 m at 0.2 m). So read the fractions
# below at taus comfortably above that bound; `VERIFY_TAUS_M` starts at 0.25 m,
# which is marginal by that rule and is included mainly because the shipped
# ceiling re-ranker uses it, so the two are directly comparable.
VERIFY_VOXEL_M = 0.20
VERIFY_TAUS_M = (0.25, 0.50, 1.00)
# Soft-score scale. exp(-d^2 / 2 sigma^2) is continuous where `d < tau` is not --
# on a 0.25 m grid a point 0.24 m out scores 1 and one 0.26 m out scores 0, which
# is why the shipped re-ranker needs a 0.05 margin to be stable. sigma = 0.35 m
# means a perfect match scores ~0.89 rather than 1.0 (the voxel quantization
# above), a constant offset that leaves the ordering untouched.
VERIFY_SIGMA_M = 0.35

# Hard cap on index size, so a larger map degrades the resolution rather than the
# memory. Mirrors ORIENT_MAP_SUBSAMPLE_CAP in bl_bbs/run.py.
VERIFY_MAX_MAP_POINTS = 2_000_000
# Scan subsample for the per-candidate query cost; see the module docstring.
VERIFY_SCAN_CAP = 8000
VERIFY_SCAN_SEED = 0

# 21 bits per axis: 2 M voxels per axis, i.e. 400 km at 0.2 m. Packing to a single
# int64 lets np.unique sort a 1-D array, which is several times faster than the
# axis=0 path `ambiguity.build_ceiling_index` uses.
_BITS = 21
_OFFSET = 1 << (_BITS - 1)
_MASK = (1 << _BITS) - 1


def _check_range(pts: np.ndarray, voxel: float) -> None:
    """Fail loudly if a voxel index would not fit the packing.

    Checked on the float bounds rather than on the integer arrays: a cast to a
    narrow integer wraps *before* any later check could see it, and an out-of-range
    axis would otherwise collide distant voxels onto one key and quietly delete map
    structure -- a slightly worse score rather than a crash. Scalar bounds also cost
    nothing, where reducing three 8.8 M-element arrays costs ~200 MB transient."""
    lo = pts.min(axis=0) / voxel
    hi = pts.max(axis=0) / voxel
    if float(lo.min()) < -_OFFSET or float(hi.max()) > _OFFSET - 1:
        raise ValueError(
            f"voxel indices span [{lo.min():.0f}, {hi.max():.0f}], outside the "
            f"+-{_OFFSET} that {_BITS}-bit packing supports; use a coarser voxel "
            f"for a map this large")


def _pack(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
    """Three integer voxel coordinates -> one sortable int64 key.

    No masking: `_check_range` has already bounded each axis to [0, 2**_BITS), so
    the three fields cannot collide. int32 inputs are widened here because the
    top field is shifted by 2*_BITS and would otherwise wrap."""
    return (ix.astype(np.int64) + _OFFSET) << (2 * _BITS) | \
           (iy.astype(np.int64) + _OFFSET) << _BITS | \
           (iz.astype(np.int64) + _OFFSET)


@dataclass
class MapIndex:
    """A voxel-downsampled map, ready to answer "how far is the nearest map point"
    for any scan point."""
    points: np.ndarray          # (N, 3) float32, one representative per occupied voxel
    voxel: float
    build_sec: float = 0.0
    n_source_points: int = 0
    tree: cKDTree = field(default=None, repr=False)

    def __post_init__(self):
        # cKDTree rejects an empty point set, and an empty map is a case the
        # callers already have to handle (score_pose returns NaNs for it), so the
        # tree is simply absent rather than an error here.
        self.tree = (cKDTree(self.points.astype(np.float64))
                     if self.points.shape[0] > 0 else None)

    @property
    def compression(self) -> float:
        return self.points.shape[0] / max(1, self.n_source_points)


def build_map_index(map_points: np.ndarray, voxel: float = VERIFY_VOXEL_M,
                     max_points: int = VERIFY_MAX_MAP_POINTS) -> MapIndex:
    """Voxel-downsample the map to one representative per occupied cell.

    Deterministic: `np.unique` keeps the first occurrence of each key, so unlike
    the orientation estimate's seeded subsample there is no seed to record. When
    the result still exceeds `max_points` the voxel size is doubled repeatedly --
    a bigger map loses resolution instead of memory, which is the trade the
    challenge's "scalable to larger maps" requirement actually asks for."""
    t0 = time.time()
    pts = np.asarray(map_points, dtype=np.float32)
    n_src = int(pts.shape[0])
    if n_src == 0:
        return MapIndex(np.zeros((0, 3), dtype=np.float32), voxel, 0.0, 0)

    while True:
        _check_range(pts, voxel)
        # int32: the map spans ~800 voxels per axis at 0.2 m, and these three arrays
        # are the build's largest transient. Measured on the dev map, the whole build
        # peaks ~5x its retained size, which matters against a ~600 MB run budget.
        ix = np.floor(pts[:, 0] / voxel).astype(np.int32)
        iy = np.floor(pts[:, 1] / voxel).astype(np.int32)
        iz = np.floor(pts[:, 2] / voxel).astype(np.int32)
        uniq = np.unique(_pack(ix, iy, iz), return_index=True)[1]
        # the 4 m stop is a backstop, not a target: past it the metric has stopped
        # meaning anything, so returning an over-cap index beats looping forever on a
        # point set that is dense at every scale
        if uniq.size <= max_points or voxel >= 4.0:
            break
        voxel *= 2.0
    return MapIndex(pts[uniq], voxel, time.time() - t0, n_src)


def subsample_scan(scan: np.ndarray, cap: int = VERIFY_SCAN_CAP,
                    seed: int = VERIFY_SCAN_SEED) -> np.ndarray:
    """A deterministic random subset of the scan, for the per-candidate query.

    Random rather than strided: the scan is ordered by beam, so a stride aliases
    onto the beam structure and samples some elevation angles far more than
    others. The seed is fixed so a graded run's metric is reproducible."""
    scan = np.asarray(scan)
    if cap <= 0 or scan.shape[0] <= cap:
        return scan
    idx = np.random.default_rng(seed).choice(scan.shape[0], size=cap, replace=False)
    return scan[np.sort(idx)]


def to_map_frame(points: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    """Scan-local points -> map frame at pose (x, y, yaw), lifted by the rig height.

    Identical convention to `ambiguity.ceiling_alignment`, so the two are directly
    comparable (and `test_verify.py` asserts they agree on the ceiling band)."""
    c, s = np.cos(yaw), np.sin(yaw)
    out = np.empty((points.shape[0], 3), dtype=np.float64)
    out[:, 0] = c * points[:, 0] - s * points[:, 1] + x
    out[:, 1] = s * points[:, 0] + c * points[:, 1] + y
    out[:, 2] = points[:, 2] + SENSOR_HEIGHT_M
    return out


@dataclass
class BandScores:
    """Per-band and aggregate consistency of one pose hypothesis."""
    band_soft: list          # mean exp(-d^2/2sigma^2) per band, NaN for empty bands
    band_frac: list          # dict {tau: fraction within tau} per band, None for empty
    band_support: list       # scan points in each band
    soft_pooled: float       # exp(-d^2/2sigma^2) averaged over ALL scan points
    soft_band_mean: float    # mean over non-empty bands, each band voting once
    frac_pooled: dict        # {tau: fraction} over all scan points
    n_points: int


def score_pose(scan: np.ndarray, index: MapIndex, slice_bands, x: float, y: float, yaw: float,
                taus=VERIFY_TAUS_M, sigma: float = VERIFY_SIGMA_M, workers: int = -1) -> BandScores:
    """Consistency of a pose: one KD query, then per-band reductions.

    Two aggregates, because they answer different questions and the baselines
    disagree on which is right. `soft_pooled` weights every scan point equally, so
    the near-solid floor dominates it. `soft_band_mean` gives each band one vote,
    which per docs/BASELINES.md is what lets the sparse above-rack band actually
    disambiguate instead of being drowned by the floor. Both are reported; which
    one predicts a correct pose is a measurement, not an assumption (see
    tools/diag_metric_auc.py)."""
    if index.points.shape[0] == 0 or scan.shape[0] == 0:
        nan = float("nan")
        return BandScores([nan] * len(slice_bands), [None] * len(slice_bands),
                          [0] * len(slice_bands), nan, nan, {t: nan for t in taus}, 0)

    world = to_map_frame(scan, x, y, yaw)
    dist, _ = index.tree.query(world, workers=workers)
    soft = np.exp(-(dist ** 2) / (2.0 * sigma ** 2))

    z = world[:, 2]
    band_soft, band_frac, band_support = [], [], []
    for z_lo, z_hi in slice_bands:
        m = (z >= z_lo) & (z < z_hi)
        n = int(m.sum())
        band_support.append(n)
        if n == 0:
            band_soft.append(float("nan"))
            band_frac.append(None)
            continue
        d = dist[m]
        band_soft.append(float(soft[m].mean()))
        band_frac.append({float(t): float((d < t).mean()) for t in taus})

    nonempty = [s for s in band_soft if not np.isnan(s)]
    return BandScores(
        band_soft=band_soft, band_frac=band_frac, band_support=band_support,
        soft_pooled=float(soft.mean()),
        soft_band_mean=float(np.mean(nonempty)) if nonempty else float("nan"),
        frac_pooled={float(t): float((dist < t).mean()) for t in taus},
        n_points=int(scan.shape[0]),
    )


def ranking_key(scores: BandScores, kind: str = "soft_band_mean"):
    """Scalar to sort candidates by, so the harness can treat any variant uniformly.
    `kind` is 'soft_pooled', 'soft_band_mean', 'band:<i>:soft', or 'frac:<tau>'."""
    if kind == "soft_pooled":
        return scores.soft_pooled
    if kind == "soft_band_mean":
        return scores.soft_band_mean
    if kind.startswith("band:"):
        _, i, which = kind.split(":")
        i = int(i)
        if which == "soft":
            return scores.band_soft[i]
        frac = scores.band_frac[i]
        # None on a band the scan never reaches; NaN keeps it out of any argmax
        # rather than raising inside a loop over candidates
        return float("nan") if frac is None else frac[float(which)]
    if kind.startswith("frac:"):
        return scores.frac_pooled[float(kind.split(":")[1])]
    raise ValueError(f"unknown ranking key {kind!r}")
