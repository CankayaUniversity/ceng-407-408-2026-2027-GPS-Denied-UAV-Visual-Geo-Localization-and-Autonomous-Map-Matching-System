"""Stage 4: RoMa dense matching and 4-DoF similarity pose estimation."""

from __future__ import annotations

import importlib.util
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

from uav_geoloc.tiling import Tile


@dataclass(frozen=True)
class DenseMatchResult:
    """Dense pixel correspondences between a query frame and a reference tile.

    Coordinates are 0-indexed ``(col, row)`` pixel positions where ``(0, 0)`` is
    the centre of the top-left pixel.
    """

    query_pts: np.ndarray  # shape (N, 2), float64
    tile_pts: np.ndarray  # shape (N, 2), float64
    certainties: np.ndarray  # shape (N,), float64 in [0, 1]


class DenseMatcher(Protocol):
    """Protocol for dense image matchers (e.g., RoMa or test stubs)."""

    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> DenseMatchResult:
        """Match a query RGB frame against a reference tile RGB crop."""
        ...


@dataclass(frozen=True)
class SimilarityTransform:
    """2D similarity transform mapping query pixels to tile pixels.

    ``[u_t, v_t]^T = [[a, -b], [b, a]] [u_q, v_q]^T + [tx, ty]^T``
    where ``scale = hypot(a, b)`` and ``rotation_rad = atan2(b, a)``.
    """

    a: float
    b: float
    tx: float
    ty: float
    scale: float
    rotation_rad: float
    inlier_mask: np.ndarray  # shape (N,), bool
    inlier_count: int
    inlier_ratio: float
    mean_inlier_error_px: float

    def apply(self, pts: np.ndarray) -> np.ndarray:
        """Transform ``(N, 2)`` query ``(col, row)`` points to tile pixel coordinates."""
        pts_arr = np.asarray(pts, dtype=np.float64)
        u = self.a * pts_arr[..., 0] - self.b * pts_arr[..., 1] + self.tx
        v = self.b * pts_arr[..., 0] + self.a * pts_arr[..., 1] + self.ty
        return np.stack([u, v], axis=-1)


@dataclass(frozen=True)
class CandidateTile:
    """Candidate reference tile passed from Stage 2/3 into Stage 4 pose estimation."""

    tile: Tile
    image: np.ndarray
    retrieval_score: float = 0.0
    rerank_inliers: int | None = None


@dataclass(frozen=True)
class CandidatePoseResult:
    """Intermediate pose-fitting result for one evaluated candidate tile."""

    tile: Tile
    candidate_index: int
    match_count: int
    similarity: SimilarityTransform | None


@dataclass(frozen=True)
class PoseEstimate:
    """Final 4-DoF UAV pose estimate and Stage 5 confidence signals."""

    x: float  # UTM easting, metres
    y: float  # UTM northing, metres
    heading_deg: float  # clockwise from north, [0, 360)
    altitude_m: float  # height above ground, metres
    footprint_m: float  # estimated ground width of query frame, metres
    tile: Tile
    candidate_index: int
    match_count: int
    inlier_count: int
    inlier_ratio: float
    top2_margin: int
    mean_inlier_error_px: float
    elapsed_s: float
    similarity: SimilarityTransform
    candidates_evaluated: tuple[CandidatePoseResult, ...]


def _fit_similarity_lsq(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
) -> tuple[float, float, float, float] | None:
    """Closed-form least-squares 2D similarity (no reflection) from ``N >= 2`` pairs."""
    if len(src_pts) < 2:
        return None
    src_mean = src_pts.mean(axis=0)
    dst_mean = dst_pts.mean(axis=0)
    p = src_pts - src_mean
    q = dst_pts - dst_mean
    denom = float(np.sum(p[:, 0] ** 2 + p[:, 1] ** 2))
    if denom < 1e-12:
        return None
    a = float(np.sum(p[:, 0] * q[:, 0] + p[:, 1] * q[:, 1])) / denom
    b = float(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])) / denom
    tx = float(dst_mean[0] - (a * src_mean[0] - b * src_mean[1]))
    ty = float(dst_mean[1] - (b * src_mean[0] + a * src_mean[1]))
    return a, b, tx, ty


def _reprojection_errors(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    a: float,
    b: float,
    tx: float,
    ty: float,
) -> np.ndarray:
    pred_u = a * src_pts[:, 0] - b * src_pts[:, 1] + tx
    pred_v = b * src_pts[:, 0] + a * src_pts[:, 1] + ty
    return np.hypot(pred_u - dst_pts[:, 0], pred_v - dst_pts[:, 1])


def fit_similarity_ransac(
    query_pts: np.ndarray,
    tile_pts: np.ndarray,
    *,
    certainties: np.ndarray | None = None,
    min_certainty: float = 0.0,
    inlier_threshold_px: float = 3.0,
    max_trials: int = 500,
    min_inliers: int = 4,
    min_scale: float = 0.1,
    max_scale: float = 10.0,
    seed: int = 0,
) -> SimilarityTransform | None:
    """Estimate a 2D similarity transform from query pixels to tile pixels via RANSAC.

    Returns ``None`` when fewer than ``min_inliers`` geometrically consistent
    correspondences are found.
    """
    if inlier_threshold_px <= 0:
        raise ValueError("inlier_threshold_px must be positive")
    if max_trials < 1:
        raise ValueError("max_trials must be at least 1")
    if min_inliers < 2:
        raise ValueError("min_inliers must be at least 2")
    if not 0 < min_scale <= max_scale:
        raise ValueError("scale bounds must satisfy 0 < min_scale <= max_scale")

    src = np.asarray(query_pts, dtype=np.float64)
    dst = np.asarray(tile_pts, dtype=np.float64)
    if src.ndim != 2 or dst.ndim != 2 or src.shape != dst.shape or src.shape[1] != 2:
        raise ValueError("query_pts and tile_pts must have matching shape (N, 2)")

    n_total = len(src)
    if certainties is not None:
        cert = np.asarray(certainties, dtype=np.float64)
        if cert.shape != (n_total,):
            raise ValueError("certainties must have shape (N,)")
        valid_indices = np.flatnonzero(cert >= min_certainty)
    else:
        valid_indices = np.arange(n_total)

    if len(valid_indices) < min_inliers:
        return None

    src_valid = src[valid_indices]
    dst_valid = dst[valid_indices]
    n_valid = len(valid_indices)

    rng = np.random.default_rng(seed)
    best_mask_valid: np.ndarray | None = None
    best_count = 0
    best_mean_err = float("inf")

    for _ in range(max_trials):
        idx = rng.choice(n_valid, size=2, replace=False)
        fit = _fit_similarity_lsq(src_valid[idx], dst_valid[idx])
        if fit is None:
            continue
        a, b, tx, ty = fit
        scale = math.hypot(a, b)
        if not min_scale <= scale <= max_scale:
            continue

        errors = _reprojection_errors(src_valid, dst_valid, a, b, tx, ty)
        mask = errors <= inlier_threshold_px
        count = int(mask.sum())
        if count < min_inliers:
            continue
        mean_err = float(errors[mask].mean())
        if count > best_count or (count == best_count and mean_err < best_mean_err):
            best_count = count
            best_mean_err = mean_err
            best_mask_valid = mask
            if count == n_valid and mean_err < 1e-6:
                break

    if best_mask_valid is None:
        return None

    # Refit on all inliers of the winning consensus set.
    refit = _fit_similarity_lsq(src_valid[best_mask_valid], dst_valid[best_mask_valid])
    if refit is None:
        return None
    a, b, tx, ty = refit
    scale = math.hypot(a, b)
    if not min_scale <= scale <= max_scale:
        return None

    all_errors = _reprojection_errors(src, dst, a, b, tx, ty)
    full_mask = all_errors <= inlier_threshold_px
    if certainties is not None:
        full_mask &= np.asarray(certainties, dtype=np.float64) >= min_certainty

    inlier_count = int(full_mask.sum())
    if inlier_count < min_inliers:
        return None

    mean_inlier_err = float(all_errors[full_mask].mean())
    inlier_ratio = inlier_count / n_valid
    return SimilarityTransform(
        a=a,
        b=b,
        tx=tx,
        ty=ty,
        scale=scale,
        rotation_rad=math.atan2(b, a),
        inlier_mask=full_mask,
        inlier_count=inlier_count,
        inlier_ratio=inlier_ratio,
        mean_inlier_error_px=mean_inlier_err,
    )


def extract_4dof_pose(
    similarity: SimilarityTransform,
    tile: Tile,
    transform: tuple[float, ...],
    query_shape: tuple[int, int],
    fov_deg: float,
    *,
    prior_heading_deg: float = 0.0,
) -> tuple[float, float, float, float, float]:
    """Derive ``(x, y, heading_deg, altitude_m, footprint_m)`` from a tile similarity.

    Parameters
    ----------
    similarity:
        Fitted similarity transform mapping 0-indexed query pixels to 0-indexed tile pixels.
    tile:
        Reference tile metadata (``col, row, size, x, y``).
    transform:
        Six-element affine transform ``(a, b, c, d, e, f)`` of the reference map in UTM metres.
    query_shape:
        ``(height, width)`` of the query image in pixels.
    fov_deg:
        Horizontal camera field of view in degrees, within ``(0, 180)``.
    prior_heading_deg:
        Heading (clockwise from north, degrees) already applied to pre-align the query
        to north (``0.0`` when matching raw unrotated frames).
    """
    height, width = query_shape
    if height <= 0 or width <= 0:
        raise ValueError("query_shape must contain positive (height, width)")
    if not 0 < fov_deg < 180:
        raise ValueError("fov_deg must be within (0, 180)")
    if len(transform) != 6:
        raise ValueError("transform must be a 6-element affine tuple (a, b, c, d, e, f)")

    ta, tb, tc, td, te, tf = transform

    # Project the query image centre into tile pixels, then GDAL affine map coordinates.
    # Pixel (0, 0) has its centre at affine coordinate (0.5, 0.5).
    centre_q = np.array([(width - 1) / 2.0, (height - 1) / 2.0], dtype=np.float64)
    centre_t = similarity.apply(centre_q)
    map_col = tile.col + float(centre_t[0]) + 0.5
    map_row = tile.row + float(centre_t[1]) + 0.5
    x = ta * map_col + tb * map_row + tc
    y = td * map_col + te * map_row + tf

    # Forward unit vector in query pixels is (0, -1) (upwards in image).
    # Under [[a, -b], [b, a]], (0, -1) -> (b, -a) in tile pixels.
    tile_fwd_u = similarity.b
    tile_fwd_v = -similarity.a
    utm_fwd_x = ta * tile_fwd_u + tb * tile_fwd_v
    utm_fwd_y = td * tile_fwd_u + te * tile_fwd_v

    metres_per_query_pixel = math.hypot(utm_fwd_x, utm_fwd_y)
    if metres_per_query_pixel <= 0:
        raise ValueError("degenerate map transform or zero similarity scale")

    residual_heading_deg = math.degrees(math.atan2(utm_fwd_x, utm_fwd_y))
    heading_deg = (prior_heading_deg + residual_heading_deg) % 360.0

    footprint_m = metres_per_query_pixel * width
    altitude_m = footprint_m / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    return x, y, heading_deg, altitude_m, footprint_m


class RoMaMatcher:
    """Lazy-loading wrapper around the pre-trained RoMa dense matcher (``romatch``).

    Weights and ``romatch`` are imported only when instantiated so offline unit tests
    and CI do not require GPU or network downloads.
    """

    def __init__(
        self,
        variant: Literal["outdoor", "indoor"] = "outdoor",
        num_samples: int = 2000,
        device: str | None = None,
        *,
        model: Any | None = None,
    ) -> None:
        if variant not in ("outdoor", "indoor"):
            raise ValueError("variant must be 'outdoor' or 'indoor'")
        if num_samples < 2:
            raise ValueError("num_samples must be at least 2")
        self.variant = variant
        self.num_samples = num_samples

        if model is not None:
            self.device = device or "cpu"
            self.model = model
            return

        import torch

        try:
            from romatch import roma_indoor, roma_outdoor
        except ImportError as exc:
            raise ImportError(
                "RoMaMatcher requires the optional 'romatch' package. "
                "Install it with `uv pip install romatch` (or provide a stub DenseMatcher)."
            ) from exc

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        loader = roma_outdoor if variant == "outdoor" else roma_indoor
        # On Linux romatch expects this compiled extra by default, and fails without it.
        has_local_corr = importlib.util.find_spec("local_corr") is not None
        self.model = loader(device=self.device, use_custom_corr=has_local_corr)

    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> DenseMatchResult:
        """Compute sampled dense pixel correspondences between two ``HxWx3 uint8`` images."""
        if query_rgb.ndim != 3 or tile_rgb.ndim != 3:
            raise ValueError("query_rgb and tile_rgb must be HxWx3 RGB arrays")

        h_q, w_q = query_rgb.shape[:2]
        h_t, w_t = tile_rgb.shape[:2]

        im_q: Any = query_rgb
        im_t: Any = tile_rgb
        try:
            from PIL import Image

            im_q = Image.fromarray(np.ascontiguousarray(query_rgb))
            im_t = Image.fromarray(np.ascontiguousarray(tile_rgb))
        except ImportError:
            pass

        warp, certainty = self.model.match(im_q, im_t, device=self.device)
        matches, sampled_cert = self.model.sample(warp, certainty, num=self.num_samples)
        kpts_q, kpts_t = self.model.to_pixel_coordinates(matches, h_q, w_q, h_t, w_t)

        return DenseMatchResult(
            query_pts=_to_numpy_float64(kpts_q).reshape(-1, 2),
            tile_pts=_to_numpy_float64(kpts_t).reshape(-1, 2),
            certainties=_to_numpy_float64(sampled_cert).reshape(-1),
        )


def _to_numpy_float64(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def estimate_pose_from_candidates(
    query_rgb: np.ndarray,
    candidates: Sequence[CandidateTile],
    transform: tuple[float, ...],
    fov_deg: float,
    matcher: DenseMatcher,
    *,
    top_k: int = 3,
    prior_heading_deg: float = 0.0,
    inlier_threshold_px: float = 3.0,
    max_trials: int = 500,
    min_inliers: int = 4,
    min_certainty: float = 0.0,
    seed: int = 0,
) -> PoseEstimate | None:
    """Run dense matching on the top 1-3 candidates and estimate the 4-DoF UAV pose.

    Selects the winning candidate by RANSAC inlier count (breaking ties by inlier ratio
    and mean inlier error) and computes ``top2_margin`` for Stage 5 confidence scoring.
    Returns ``None`` if no candidate achieves ``min_inliers``.
    """
    if not 1 <= top_k <= 3:
        raise ValueError("Stage 4 evaluates top_k within [1, 3] candidates")
    if not candidates:
        raise ValueError("candidates must be non-empty")

    start = time.perf_counter()
    selected = candidates[:top_k]
    evaluated: list[CandidatePoseResult] = []

    for idx, cand in enumerate(selected):
        dense = matcher.match(query_rgb, cand.image)
        sim = fit_similarity_ransac(
            dense.query_pts,
            dense.tile_pts,
            certainties=dense.certainties,
            min_certainty=min_certainty,
            inlier_threshold_px=inlier_threshold_px,
            max_trials=max_trials,
            min_inliers=min_inliers,
            seed=seed + idx,
        )
        evaluated.append(
            CandidatePoseResult(
                tile=cand.tile,
                candidate_index=idx,
                match_count=len(dense.query_pts),
                similarity=sim,
            )
        )

    valid = [res for res in evaluated if res.similarity is not None]
    if not valid:
        return None

    def _rank_key(res: CandidatePoseResult) -> tuple[int, float, float]:
        assert res.similarity is not None
        return (
            res.similarity.inlier_count,
            res.similarity.inlier_ratio,
            -res.similarity.mean_inlier_error_px,
        )

    valid_sorted = sorted(valid, key=_rank_key, reverse=True)
    best = valid_sorted[0]
    assert best.similarity is not None

    second_inliers = (
        valid_sorted[1].similarity.inlier_count
        if len(valid_sorted) > 1 and valid_sorted[1].similarity is not None
        else 0
    )
    top2_margin = best.similarity.inlier_count - second_inliers

    x, y, heading_deg, altitude_m, footprint_m = extract_4dof_pose(
        similarity=best.similarity,
        tile=best.tile,
        transform=transform,
        query_shape=(query_rgb.shape[0], query_rgb.shape[1]),
        fov_deg=fov_deg,
        prior_heading_deg=prior_heading_deg,
    )
    elapsed_s = time.perf_counter() - start

    return PoseEstimate(
        x=x,
        y=y,
        heading_deg=heading_deg,
        altitude_m=altitude_m,
        footprint_m=footprint_m,
        tile=best.tile,
        candidate_index=best.candidate_index,
        match_count=best.match_count,
        inlier_count=best.similarity.inlier_count,
        inlier_ratio=best.similarity.inlier_ratio,
        top2_margin=top2_margin,
        mean_inlier_error_px=best.similarity.mean_inlier_error_px,
        elapsed_s=elapsed_s,
        similarity=best.similarity,
        candidates_evaluated=tuple(evaluated),
    )
