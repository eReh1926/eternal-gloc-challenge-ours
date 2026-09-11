"""Dominant wall-normal estimation from a 1-D projection peak.

bl_bbs searches 120 yaw hypotheses because the scan's yaw is unknown. In a Manhattan
warehouse that grid is mostly redundant: the map's walls fall into two orthogonal families,
so matching one dominant wall normal pins the scan's yaw to within a multiple of 90 deg. This
module estimates that normal from any point cloud, which is what lets bl_bbs replace its
120-hypothesis coarse grid with 4 candidates.

Candidates are free to use, copy, or replace this module.

Method. Project points onto u(alpha) = (cos alpha, sin alpha), histogram the projection, and
score how concentrated the histogram is: sum(h^2)/N^2. Sliding along a line does not change
the projection onto that line's normal, so when u(alpha) is perpendicular to a wall every
point on it collapses into one bin and the score spikes; when u(alpha) runs along the wall
instead the projections smear across its length and the score flattens. The argmax over alpha
is therefore a wall-normal direction. Three properties make it usable as a yaw sensor:

  - rotation-equivariant: rotating the world by theta moves the peak by exactly theta
  - translation-robust: a translation adds a constant to every projection and the minimum is
    subtracted before binning, so the histogram is unchanged except where points land on the
    other side of a bin boundary. That residual is pure quantization (measured <=0.2% on the
    test scene, and it does not move the argmax), which is why the map's (x_min, y_min) origin
    shift does not have to be undone before estimating its orientation. Exact invariance is
    not achievable with fixed-width bins -- a translation is generally not a whole number of
    bins wide -- so the useful claim is robustness, not equality
  - defined mod 180: projecting onto u(alpha) and u(alpha + 180) gives the same histogram
    mirrored, so the peak is only defined modulo a half turn
"""

from dataclasses import dataclass

import numpy as np

# 1 deg resolution over a half turn. Finer buys nothing: the estimator's residual against
# ground truth on the dev split is ~0.3 deg median / 0.6 deg worst, an order of magnitude
# above this grid.
ALPHAS_DEG = np.arange(0.0, 180.0, 1.0)

# Confidence-gate thresholds, expressed relative to the median of the peakiness curve so they
# are scale-free. These are calibrated against DEGENERATE geometry, not against the dev split:
# a uniform disc scores 1.01 and a uniform box 1.06 (no wall structure at all), a single wall
# family gives an orthogonal score of 0.73-0.97, while even a scene of two walls carrying 200%
# additive clutter scores 5.5 against its own median. The dev prior map scores 15.0 with its
# orthogonal family at 6.9. The thresholds sit in the empty band between "no structure" and
# "structure", which is the only distinction the gate can actually make.
#
# They are deliberately NOT tuned to the dev distribution. Measured across the 40 dev scans,
# contrast barely predicts the estimator's error: the lowest-contrast scan (3.10) errs 0.38 deg,
# while the worst error of all (0.60 deg) sits at contrast 4.23. A threshold placed just under
# the dev minimum would therefore buy no accuracy while risking spurious fallbacks on an unseen
# site. What the gate is for is refusing geometry that has no wall normal to find.
MIN_CONTRAST = 2.0
MIN_ORTHOGONAL_CONTRAST = 2.0

# A handful of points cannot support a histogram of the projection, so below this the estimate
# is noise and the caller should not act on it.
MIN_POINTS = 200


@dataclass
class OrientationEstimate:
    normal_deg: float           # dominant wall-normal direction, mod 180
    contrast: float             # peakiness at the peak, relative to the curve's median
    orthogonal_contrast: float  # the same at normal + 90 deg
    n_points: int               # mid-height points the estimate was built from
    ok: bool                    # clear of the contrast and point-count gates
    is_manhattan: bool          # the orthogonal family also stands out


def mid_height_band(points: np.ndarray, lo: float = 0.2, hi: float = 0.8) -> np.ndarray:
    """Points in the middle fraction of the cloud's own z-extent.

    Floor and ceiling are horizontal planes: in BEV they are orientationless blobs, and they
    are ~97% of the points, so leaving them in drowns the wall signal the estimator is looking
    for. The band is a fraction of the cloud's OWN extent rather than an absolute z range
    because the scan arrives in sensor frame while the map is in world frame, with a known
    ~1 m sensor height between them, so absolute z is not comparable across the two.
    """
    if points.shape[0] == 0:
        return points
    z = points[:, 2]
    z_min = float(z.min())
    extent = max(float(z.max()) - z_min, 1e-9)
    keep = (z > z_min + lo * extent) & (z < z_min + hi * extent)
    return points[keep]


def projection_peakiness(points_xy: np.ndarray, alphas_deg: np.ndarray = ALPHAS_DEG,
                          resolution: float = 0.25) -> np.ndarray:
    """sum(h^2)/N^2 of the 1-D projection histogram, at each candidate angle.

    1.0 means every point landed in one bin and ~1/nbins means they spread evenly, so this is
    a concentration fraction in (0, 1] that is comparable across clouds of different size. The
    bin width matches the BEV grid bl_bbs correlates at, so the estimator sees the same
    structure the search does.
    """
    x = points_xy[:, 0].astype(np.float64)
    y = points_xy[:, 1].astype(np.float64)
    n = x.size
    curve = np.zeros(alphas_deg.size, dtype=np.float64)
    if n == 0:
        return curve
    for i, alpha in enumerate(np.deg2rad(alphas_deg)):
        projection = x * np.cos(alpha) + y * np.sin(alpha)
        projection -= projection.min()  # bincount wants non-negative; also makes the histogram translation-robust
        hist = np.bincount((projection / resolution).astype(np.int64))
        curve[i] = float((hist.astype(np.float64) ** 2).sum()) / (n * n)
    return curve


def _angular_distance_180(a_deg, b_deg):
    """Smallest absolute difference between two half-turn directions, in degrees (0..90)."""
    return np.abs(((np.asarray(a_deg) - np.asarray(b_deg)) + 90.0) % 180.0 - 90.0)


def dominant_normal(points: np.ndarray, resolution: float = 0.25,
                     alphas_deg: np.ndarray = ALPHAS_DEG,
                     min_contrast: float = MIN_CONTRAST,
                     min_orthogonal_contrast: float = MIN_ORTHOGONAL_CONTRAST,
                     min_points: int = MIN_POINTS,
                     max_points: int = 200_000, seed: int = 0) -> OrientationEstimate:
    """Estimate a cloud's dominant wall-normal direction.

    `ok` is False when the cloud is too sparse or the peak does not stand out from the curve's
    median: an open floor or an isotropic blob gives a flat curve (contrast ~1) and no
    meaningful normal. `is_manhattan` is reported separately because it answers a different
    question -- whether BOTH orthogonal families stand out, which is what makes the yaw
    recoverable only modulo 90 rather than modulo 180.

    `max_points` bounds the work: the sweep costs one histogram per angle, so an 8.8 M-point
    prior map would spend seconds here for no accuracy the dev split can detect, while its
    mid-height band subsampled to 200 k reproduces the same normal. Subsampling is seeded so
    a run is reproducible -- the submission must not depend on run-to-run luck.
    """
    band = mid_height_band(points)
    if max_points is not None and band.shape[0] > max_points:
        keep = np.random.default_rng(seed).choice(band.shape[0], max_points, replace=False)
        band = band[keep]
    n = int(band.shape[0])
    if n < min_points:
        return OrientationEstimate(float("nan"), 0.0, 0.0, n, False, False)

    curve = projection_peakiness(band[:, :2], alphas_deg, resolution)
    median = float(np.median(curve))
    peak_idx = int(np.argmax(curve))
    peak = float(curve[peak_idx])
    if median <= 0.0:
        # a degenerate curve cannot be scored relatively; treat it as no estimate at all
        return OrientationEstimate(float(alphas_deg[peak_idx]), float("inf"), 0.0, n, False, False)

    normal_deg = float(alphas_deg[peak_idx])
    ortho_idx = int(np.argmin(_angular_distance_180(alphas_deg, normal_deg + 90.0)))
    orthogonal_contrast = float(curve[ortho_idx]) / median

    return OrientationEstimate(
        normal_deg=normal_deg,
        contrast=peak / median,
        orthogonal_contrast=orthogonal_contrast,
        n_points=n,
        ok=peak / median >= min_contrast,
        is_manhattan=orthogonal_contrast >= min_orthogonal_contrast,
    )


def yaw_candidates_deg(map_normal_deg: float, scan_normal_deg: float,
                        offsets_deg=(0.0,)) -> np.ndarray:
    """The yaw hypotheses implied by matching two dominant wall normals, in degrees.

    A normal u(a_scan) measured in the scan frame appears in the map frame at
    a_scan + yaw_true. Aligning the scan's dominant wall family with the map's means that
    direction is a map normal, so a_scan + yaw_true == a_map (mod 180). Normals are defined
    modulo a half turn, and the estimator may lock onto either of the map's two orthogonal
    families (or either of the scan's), so which family matched is unknown and the identity
    holds only modulo 90. Hence the base yaw plus four 90-deg-spaced candidates.

    The subtraction order matters, and the four-fold spacing does NOT absorb getting it
    backwards: {t : t == base} and {t : t == -base} (mod 90) coincide only when
    2 * base == 0 (mod 90), i.e. base in {0, 45}. Real base values sit near 0, so a flipped
    subtraction puts all four candidates in the wrong place. test_orientation pins the sign
    against a known nonzero rotation.

    `offsets_deg` widens each candidate into a small cluster, for a caller that wants slack
    around the estimate.
    """
    base = (float(map_normal_deg) - float(scan_normal_deg)) % 90.0
    return np.array(sorted((base + 90.0 * k + float(off)) % 360.0
                            for k in range(4) for off in offsets_deg))
