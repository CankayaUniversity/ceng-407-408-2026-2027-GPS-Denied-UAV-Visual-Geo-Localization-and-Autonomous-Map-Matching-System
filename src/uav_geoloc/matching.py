"""Stage 3: Local feature matching (SuperPoint+LightGlue) and RANSAC candidate re-ranking.

License note
------------
``cvg/LightGlue`` is licensed under Apache-2.0, while the official pretrained
SuperPoint weights (DeTone et al., 2018; Magic Leap, Inc.) are licensed for
**academic / non-profit non-commercial research use only**. This repository is
an academic CENG 407/408 senior research project; commercial deployment would
require replacing SuperPoint weights with a commercially licensed extractor
(e.g., DISK/SIFT/LoFTR or clean-room weights).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

import numpy as np

from uav_geoloc.pose import CandidateTile, SimilarityTransform, fit_similarity_ransac


@dataclass(frozen=True)
class LocalMatchResult:
    """Matched local keypoint correspondences between a query frame and a reference tile.

    Coordinates are 0-indexed ``(col, row)`` pixel positions where ``(0, 0)`` is
    the centre of the top-left pixel. Zero-match results have shape ``(0, 2)``.
    """

    query_pts: np.ndarray  # shape (N, 2), float64
    tile_pts: np.ndarray  # shape (N, 2), float64
    scores: np.ndarray | None = None  # optional shape (N,), float64

    def __post_init__(self) -> None:
        q = np.asarray(self.query_pts, dtype=np.float64)
        t = np.asarray(self.tile_pts, dtype=np.float64)
        if q.ndim != 2 or t.ndim != 2 or q.shape != t.shape or q.shape[1] != 2:
            raise ValueError(
                f"query_pts and tile_pts must have matching shape (N, 2), got {q.shape} & {t.shape}"
            )
        object.__setattr__(self, "query_pts", q)
        object.__setattr__(self, "tile_pts", t)

        if self.scores is not None:
            s = np.asarray(self.scores, dtype=np.float64)
            if s.shape != (q.shape[0],):
                raise ValueError(f"scores must have shape ({q.shape[0]},), got {s.shape}")
            object.__setattr__(self, "scores", s)

    @property
    def num_matches(self) -> int:
        """Total number of raw keypoint correspondences."""
        return int(self.query_pts.shape[0])


class LocalMatcher(Protocol):
    """Common Stage 3 interface for local matchers (SuperPoint+LightGlue, LoFTR, stubs)."""

    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> LocalMatchResult:
        """Match a query RGB frame against a reference tile RGB crop."""
        ...


@dataclass(frozen=True)
class RansacVerificationResult:
    """Output of RANSAC geometric verification on a pair of matched keypoint sets."""

    match_count: int
    inlier_count: int
    inlier_ratio: float
    inlier_mask: np.ndarray  # shape (N,), bool
    similarity: SimilarityTransform | None
    mean_inlier_error_px: float | None


@dataclass(frozen=True)
class CandidateRerankResult:
    """Stage 3 verification metrics for one candidate tile."""

    candidate: CandidateTile
    original_index: int
    match_count: int
    inlier_count: int
    inlier_ratio: float
    mean_inlier_error_px: float | None
    similarity: SimilarityTransform | None
    elapsed_s: float


@dataclass(frozen=True)
class RerankSummary:
    """Re-ranked Stage 3 candidate list, top-2 inlier margin, and per-frame runtime."""

    ranked: tuple[CandidateRerankResult, ...]
    elapsed_s: float
    top2_inlier_margin: int

    def to_stage4_candidates(self, top_k: int = 3) -> list[CandidateTile]:
        """Return the top ``top_k`` re-ranked tiles ready for Stage 4 pose estimation."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        return [res.candidate for res in self.ranked[:top_k]]


def verify_matches_ransac(
    query_pts: np.ndarray,
    tile_pts: np.ndarray,
    *,
    scores: np.ndarray | None = None,
    min_score: float = 0.0,
    inlier_threshold_px: float = 3.0,
    max_trials: int = 500,
    min_inliers: int = 4,
    min_scale: float = 0.1,
    max_scale: float = 10.0,
    seed: int = 0,
) -> RansacVerificationResult:
    """Filter keypoint correspondences via 2D similarity RANSAC.

    Degenerate inputs (zero matches, fewer than ``min_inliers`` points, or
    collinear/coincident keypoints) return zero inliers and ``similarity=None``
    rather than raising.
    """
    src = np.asarray(query_pts, dtype=np.float64)
    dst = np.asarray(tile_pts, dtype=np.float64)
    if src.ndim != 2 or dst.ndim != 2 or src.shape != dst.shape or src.shape[1] != 2:
        raise ValueError("query_pts and tile_pts must have matching shape (N, 2)")

    n_total = int(src.shape[0])
    if scores is not None:
        score_arr = np.asarray(scores, dtype=np.float64)
        if score_arr.shape != (n_total,):
            raise ValueError(f"scores must have shape ({n_total},), got {score_arr.shape}")
    else:
        score_arr = None

    if n_total < min_inliers:
        return RansacVerificationResult(
            match_count=n_total,
            inlier_count=0,
            inlier_ratio=0.0,
            inlier_mask=np.zeros(n_total, dtype=bool),
            similarity=None,
            mean_inlier_error_px=None,
        )

    sim = fit_similarity_ransac(
        src,
        dst,
        certainties=score_arr,
        min_certainty=min_score,
        inlier_threshold_px=inlier_threshold_px,
        max_trials=max_trials,
        min_inliers=min_inliers,
        min_scale=min_scale,
        max_scale=max_scale,
        seed=seed,
    )
    if sim is None:
        return RansacVerificationResult(
            match_count=n_total,
            inlier_count=0,
            inlier_ratio=0.0,
            inlier_mask=np.zeros(n_total, dtype=bool),
            similarity=None,
            mean_inlier_error_px=None,
        )

    return RansacVerificationResult(
        match_count=n_total,
        inlier_count=sim.inlier_count,
        inlier_ratio=sim.inlier_ratio,
        inlier_mask=sim.inlier_mask,
        similarity=sim,
        mean_inlier_error_px=sim.mean_inlier_error_px,
    )


def rerank_candidates(
    query_rgb: np.ndarray,
    candidates: Sequence[CandidateTile],
    matcher: LocalMatcher,
    *,
    top_k: int | None = None,
    min_score: float = 0.0,
    inlier_threshold_px: float = 3.0,
    max_trials: int = 500,
    min_inliers: int = 4,
    min_scale: float = 0.1,
    max_scale: float = 10.0,
    seed: int = 0,
) -> RerankSummary:
    """Re-rank Stage 2 candidate tiles by RANSAC-verified local correspondence count.

    Candidates are sorted descending by ``inlier_count``, breaking ties by
    ``inlier_ratio``, lower ``mean_inlier_error_px``, Stage 2 ``retrieval_score``,
    and original candidate index.
    """
    if query_rgb.ndim != 3 or query_rgb.shape[2] != 3:
        raise ValueError("query_rgb must be an HxWx3 RGB array")
    if not candidates:
        raise ValueError("candidates must be non-empty")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1 when provided")

    frame_start = time.perf_counter()
    results: list[CandidateRerankResult] = []

    for idx, cand in enumerate(candidates):
        t0 = time.perf_counter()
        matched = matcher.match(query_rgb, cand.image)
        verified = verify_matches_ransac(
            matched.query_pts,
            matched.tile_pts,
            scores=matched.scores,
            min_score=min_score,
            inlier_threshold_px=inlier_threshold_px,
            max_trials=max_trials,
            min_inliers=min_inliers,
            min_scale=min_scale,
            max_scale=max_scale,
            seed=seed + idx,
        )
        cand_elapsed = time.perf_counter() - t0
        updated_cand = replace(cand, rerank_inliers=verified.inlier_count)
        results.append(
            CandidateRerankResult(
                candidate=updated_cand,
                original_index=idx,
                match_count=verified.match_count,
                inlier_count=verified.inlier_count,
                inlier_ratio=verified.inlier_ratio,
                mean_inlier_error_px=verified.mean_inlier_error_px,
                similarity=verified.similarity,
                elapsed_s=cand_elapsed,
            )
        )

    def _sort_key(res: CandidateRerankResult) -> tuple[int, float, float, float, int]:
        neg_err = (
            -res.mean_inlier_error_px if res.mean_inlier_error_px is not None else float("-inf")
        )
        return (
            res.inlier_count,
            res.inlier_ratio,
            neg_err,
            res.candidate.retrieval_score,
            -res.original_index,
        )

    ranked_all = sorted(results, key=_sort_key, reverse=True)
    ranked_out = ranked_all[:top_k] if top_k is not None else ranked_all
    total_elapsed = time.perf_counter() - frame_start

    top1_inliers = ranked_all[0].inlier_count
    top2_inliers = ranked_all[1].inlier_count if len(ranked_all) > 1 else 0
    margin = top1_inliers - top2_inliers if len(ranked_all) > 1 else top1_inliers

    return RerankSummary(
        ranked=tuple(ranked_out),
        elapsed_s=total_elapsed,
        top2_inlier_margin=margin,
    )


def _to_numpy(value: Any, dtype: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _unbatch_first(value: Any) -> Any:
    """Remove a leading batch dimension (list of length 1 or 3D/2D batched tensor)."""
    if isinstance(value, (list, tuple)):
        return value[0]
    if hasattr(value, "ndim") and value.ndim >= 2 and value.shape[0] == 1:
        return value[0]
    return value


def _rgb_to_chw_tensor(image_rgb: np.ndarray, device: str) -> Any:
    """Convert an HxWx3 RGB array to a contiguous (3, H, W) float32 tensor in [0, 1]."""
    import torch

    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {image_rgb.shape}")
    arr = np.ascontiguousarray(image_rgb)
    if arr.dtype == np.uint8:
        tensor = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
    else:
        tensor = torch.from_numpy(arr).permute(2, 0, 1).float()
        if tensor.numel() > 0 and float(tensor.max()) > 1.0:
            tensor = tensor / 255.0
    return tensor.clamp(0.0, 1.0).to(device)


class SuperPointLightGlueMatcher:
    """Lazy-loading SuperPoint + LightGlue adapter behind ``LocalMatcher``.

    Weights and ``lightglue`` are imported lazily on first ``match()`` call so
    offline unit tests and CI require no network access or optional packages.

    License notice: ``cvg/LightGlue`` is Apache-2.0, whereas official SuperPoint
    pretrained weights (Magic Leap, Inc.) are restricted to academic/non-profit
    non-commercial research use only.
    """

    def __init__(
        self,
        *,
        max_num_keypoints: int = 2048,
        device: str | None = None,
        extractor: Any | None = None,
        matcher: Any | None = None,
    ) -> None:
        if max_num_keypoints < 1:
            raise ValueError("max_num_keypoints must be at least 1")
        if (extractor is None) != (matcher is None):
            raise ValueError("Provide both extractor and matcher when injecting stub models")
        self.max_num_keypoints = max_num_keypoints
        self._requested_device = device
        self._device: str | None = device
        self._extractor = extractor
        self._matcher = matcher

    @property
    def device(self) -> str:
        """Resolved PyTorch device string (defaults to CUDA when available, else CPU)."""
        if self._device is None:
            import torch

            self._device = self._requested_device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        return self._device

    def load(self) -> None:
        """Load the weights now instead of at the first ``match()`` call."""
        self._ensure_models()

    def _ensure_models(self) -> tuple[Any, Any]:
        if self._extractor is not None and self._matcher is not None:
            return self._extractor, self._matcher

        try:
            from lightglue import LightGlue, SuperPoint
        except ImportError as exc:
            raise ImportError(
                "SuperPointLightGlueMatcher requires the optional 'lightglue' package. "
                "Install it with `uv pip install git+https://github.com/cvg/LightGlue.git` "
                "(or inject stub extractor/matcher instances for offline tests)."
            ) from exc

        dev = self.device
        self._extractor = SuperPoint(max_num_keypoints=self.max_num_keypoints).eval().to(dev)
        self._matcher = LightGlue(features="superpoint").eval().to(dev)
        return self._extractor, self._matcher

    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> LocalMatchResult:
        """Extract SuperPoint keypoints and match them with LightGlue."""
        import torch

        extractor, matcher = self._ensure_models()
        dev = self.device
        t_query = _rgb_to_chw_tensor(query_rgb, dev)
        t_tile = _rgb_to_chw_tensor(tile_rgb, dev)

        with torch.inference_mode():
            feats0 = extractor.extract(t_query)
            feats1 = extractor.extract(t_tile)
            matches01 = matcher({"image0": feats0, "image1": feats1})

        kpts0 = _to_numpy(_unbatch_first(feats0["keypoints"]), np.float64).reshape(-1, 2)
        kpts1 = _to_numpy(_unbatch_first(feats1["keypoints"]), np.float64).reshape(-1, 2)

        raw_matches = _unbatch_first(matches01["matches"])
        pairs = _to_numpy(raw_matches, np.int64).reshape(-1, 2)

        raw_scores = matches01.get("scores")
        scores: np.ndarray | None = None
        if raw_scores is not None:
            scores = _to_numpy(_unbatch_first(raw_scores), np.float64).reshape(-1)

        if len(pairs) == 0:
            return LocalMatchResult(
                query_pts=np.empty((0, 2), dtype=np.float64),
                tile_pts=np.empty((0, 2), dtype=np.float64),
                scores=np.empty((0,), dtype=np.float64) if scores is not None else None,
            )

        return LocalMatchResult(
            query_pts=kpts0[pairs[:, 0]],
            tile_pts=kpts1[pairs[:, 1]],
            scores=scores,
        )


_VALID_LOFTR_PRETRAINED = ("outdoor", "indoor")


def _rgb_to_gray_bchw_tensor(image_rgb: np.ndarray, device: str) -> Any:
    """Convert an HxWx3 RGB array to a (1, 1, H, W) grayscale float32 tensor in [0, 1]."""
    chw = _rgb_to_chw_tensor(image_rgb, device)
    gray = 0.299 * chw[0] + 0.587 * chw[1] + 0.114 * chw[2]
    return gray.clamp(0.0, 1.0).unsqueeze(0).unsqueeze(0)


class LoFTRMatcher:
    """Lazy-loading Kornia LoFTR adapter behind ``LocalMatcher``.

    ``kornia`` and pretrained LoFTR weights are imported and loaded lazily on
    the first ``match()`` call so offline unit tests and CI require no network
    access or optional packages.

    License notice: both ``kornia`` and LoFTR (Sun et al., 2021) are licensed
    under the Apache License 2.0.
    """

    def __init__(
        self,
        pretrained: Literal["outdoor", "indoor"] = "outdoor",
        *,
        device: str | None = None,
        model: Any | None = None,
    ) -> None:
        if pretrained not in _VALID_LOFTR_PRETRAINED:
            raise ValueError(f"pretrained must be 'outdoor' or 'indoor', got {pretrained!r}")
        self.pretrained = pretrained
        self._requested_device = device
        self._device: str | None = device
        self._model = model

    @property
    def device(self) -> str:
        """Resolved PyTorch device string (defaults to CUDA when available, else CPU)."""
        if self._device is None:
            import torch

            self._device = self._requested_device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        return self._device

    def load(self) -> None:
        """Load the weights now instead of at the first ``match()`` call."""
        self._ensure_model()

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            from kornia.feature import LoFTR
        except ImportError as exc:
            raise ImportError(
                "LoFTRMatcher requires the optional 'kornia' package. "
                "Install it with `uv pip install kornia` "
                "(or inject a stub model instance for offline tests)."
            ) from exc

        dev = self.device
        self._model = LoFTR(pretrained=self.pretrained).eval().to(dev)
        return self._model

    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> LocalMatchResult:
        """Match a query RGB frame against a reference tile RGB crop using LoFTR."""
        import torch

        model = self._ensure_model()
        dev = self.device
        t_query = _rgb_to_gray_bchw_tensor(query_rgb, dev)
        t_tile = _rgb_to_gray_bchw_tensor(tile_rgb, dev)

        with torch.inference_mode():
            outputs = model({"image0": t_query, "image1": t_tile})

        kpts0 = _to_numpy(_unbatch_first(outputs["keypoints0"]), np.float64).reshape(-1, 2)
        kpts1 = _to_numpy(_unbatch_first(outputs["keypoints1"]), np.float64).reshape(-1, 2)

        raw_conf = outputs.get("confidence")
        scores: np.ndarray | None = None
        if raw_conf is not None:
            scores = _to_numpy(_unbatch_first(raw_conf), np.float64).reshape(-1)

        raw_batch_idx = outputs.get("batch_indexes")
        if raw_batch_idx is not None and len(kpts0) > 0:
            batch_idx = _to_numpy(raw_batch_idx, np.int64).reshape(-1)
            if batch_idx.shape != (len(kpts0),):
                raise ValueError(
                    f"batch_indexes must have shape ({len(kpts0)},), got {batch_idx.shape}"
                )
            mask = batch_idx == 0
            kpts0 = kpts0[mask]
            kpts1 = kpts1[mask]
            if scores is not None:
                scores = scores[mask]

        if len(kpts0) == 0:
            return LocalMatchResult(
                query_pts=np.empty((0, 2), dtype=np.float64),
                tile_pts=np.empty((0, 2), dtype=np.float64),
                scores=np.empty((0,), dtype=np.float64) if scores is not None else None,
            )

        return LocalMatchResult(
            query_pts=kpts0,
            tile_pts=kpts1,
            scores=scores,
        )
