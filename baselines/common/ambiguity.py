"""Ceiling-alignment candidate re-ranking for repetitive-warehouse localization.

The coarse BEV in `common/bev.py` unions all heights into a binary 0.25 m grid, which makes
adjacent rack rows and 90/180-deg-rotated poses score almost identically. The ceiling
(trusses, lamps, HVAC, skylights) is the least repetitive structure in the map, but a binary
2D union throws away its 3D detail.

This module keeps that detail: it builds a KD-tree of the map's ceiling points and scores a
candidate pose by the fraction of the scan's ceiling points that land within `tau` of a map
ceiling point. At the true pose the alignment is ~1.0 (the scan was measured on the map); at an
aliased row or a flipped pose it is lower. Measured on 32 known dev-hard failures, this signal
ranks the true candidate first where the coarse score ranks it 2nd-13th.

Nothing here is scenario-specific: it is a scan-to-map consistency measure, the same kind a
localizer uses to verify a hypothesis. Kept independent of ICP fitness (which did not separate
the aliases) and of the retrieval descriptors.
"""

import numpy as np
from scipy.spatial import cKDTree

try:  # imported as a package member (run.py) vs. a flat module (pytest in this dir)
    from common.bev import match_scan_to_map_topk
except ImportError:  # pragma: no cover
    from bev import match_scan_to_map_topk

SENSOR_HEIGHT_M = 1.0

# Candidate generation: top distinct coarse peaks across the orientation-pruned yaws. Coarse
# (no per-candidate fine-yaw pass): the fine pass is only worth paying for the winning pose,
# and the alignment signal does not need sub-degree candidates to rank them.
RERANK_TOP_K = 80
RERANK_PER_YAW = 25

# Alignment tolerance. 5 m rack pitch and 90-deg flips are far apart at this scale, so 0.25 m
# cleanly separates a real match from an alias while tolerating map/scan registration error.
CEILING_TAU_M = 0.25
# The override decision uses a looser tolerance so a coarse (0.25 m-grid) candidate is not
# penalised against the fine-refined incumbent on quantization alone.
CEILING_DECISION_TAU_M = 0.5
# Only bother refining a re-ranked candidate when it is this far from the incumbent answer.
OVERRIDE_DIST_M = 3.0
# Override only when the alternative is itself a strong match AND clearly beats the incumbent.
# A correct pose aligns at ~1.0, so a small margin alone would let a symmetric alias (which can
# also align well) steal it; requiring the incumbent to be beaten by a clear margin keeps the
# re-ranker from touching an already-good answer. Recalibrated 0.90 -> 0.85 on the 300-scenario
# split: the true pose's own ceiling alignment varies (e.g. 000291 sits at 0.881), so the floor
# only needs to reject genuinely weak candidates -- the relative margin does the real work.
CEILING_CANDIDATE_MIN = 0.85
CEILING_OVERRIDE_MARGIN = 0.05
CEILING_VOXEL_M = 0.1


def build_ceiling_index(map_points: np.ndarray, z_lo: float, voxel: float = CEILING_VOXEL_M):
    """KD-tree over the map's ceiling points (z >= z_lo), voxel-downsampled to `voxel`.

    Voxel-downsampling bounds memory and query cost; at 0.1 m it is far finer than the 0.25 m
    alignment tolerance, so it does not change which points are "near" a query. Returns None
    when the map has no points in the ceiling band (the caller then falls back to the plain
    coarse answer)."""
    ceiling = np.asarray(map_points[:, 2] >= z_lo)
    ceil_pts = np.asarray(map_points)[ceiling]
    if ceil_pts.shape[0] == 0:
        return None
    keys = np.floor(ceil_pts[:, :3] / voxel).astype(np.int64)
    _, unique = np.unique(keys, axis=0, return_index=True)
    return cKDTree(ceil_pts[unique].astype(np.float64))


def ceiling_alignment(scan_ceiling: np.ndarray, tree, x: float, y: float, yaw: float,
                       tau: float) -> float:
    """Fraction of the scan's ceiling points within `tau` of a map ceiling point at (x, y, yaw)."""
    if tree is None or scan_ceiling.shape[0] == 0:
        return 0.0
    c, s = np.cos(yaw), np.sin(yaw)
    world = np.empty((scan_ceiling.shape[0], 3), dtype=np.float64)
    world[:, 0] = c * scan_ceiling[:, 0] - s * scan_ceiling[:, 1] + x
    world[:, 1] = s * scan_ceiling[:, 0] + c * scan_ceiling[:, 1] + y
    world[:, 2] = scan_ceiling[:, 2] + SENSOR_HEIGHT_M
    dist, _ = tree.query(world, workers=-1)
    return float((dist < tau).mean())


def scan_ceiling_points(scan_local: np.ndarray, z_lo: float) -> np.ndarray:
    """The scan points that fall in the map's ceiling band once lifted to the map frame.

    z is independent of (x, y, yaw), so this subset is fixed for the whole scenario and is
    computed once."""
    return scan_local[(scan_local[:, 2] + SENSOR_HEIGHT_M) >= z_lo]


def best_ceiling_candidate(scan_local: np.ndarray, map_points: np.ndarray, length: float,
                            width: float, slice_bands, slice_weights, query_half_extent_m: float,
                            scan_ceiling: np.ndarray, tree, tau: float = CEILING_TAU_M,
                            yaw_candidates_deg=None, top_k: int = RERANK_TOP_K,
                            per_yaw: int = RERANK_PER_YAW):
    """Top distinct coarse candidate by ceiling alignment. Returns (x, y, yaw, alignment)."""
    cands = match_scan_to_map_topk(
        scan_local, map_points, length, width, slice_bands, slice_weights,
        resolution=0.25, yaw_step_deg=3.0, query_half_extent_m=query_half_extent_m,
        fine_yaw_step_deg=None, fine_yaw_win_deg=0.0, top_k=top_k, per_yaw=per_yaw,
        yaw_candidates_deg=yaw_candidates_deg)
    best = None
    for x, y, yaw, _score in cands:
        align = ceiling_alignment(scan_ceiling, tree, x, y, yaw, tau)
        if best is None or align > best[3]:
            best = (x, y, yaw, align)
    return best
