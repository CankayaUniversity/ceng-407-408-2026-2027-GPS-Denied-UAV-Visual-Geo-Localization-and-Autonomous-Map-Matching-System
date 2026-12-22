"""End-to-end coarse-to-fine UAV visual geo-localization pipeline (Stages 1-5).

Wires together:
- Stage 2: north-alignment/scaling (``preprocess_query``), FAISS retrieval
  (``FaissTileIndex``), and expanding search radius ``R`` (``expand_radius``).
- Stage 3: fast local correspondence re-ranking (``rerank_candidates``).
- Stage 4: dense matching and RANSAC 4-DoF pose estimation (``estimate_pose_from_candidates``
  in cascaded mode, or full-candidate dense matching in ``dense_all`` mode for H1).
- Stage 5: confidence scoring, rejection (``"no reliable position found"``),
  calibrated 90% conformal error radius, and outage uncertainty expansion.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from uav_geoloc.comms_sim import LinkFrameEvent
from uav_geoloc.confidence import (
    REJECTION_MESSAGE,
    ConfidenceAssessment,
    ConfidenceEstimator,
    ConfidenceSignals,
    compute_outage_radius,
)
from uav_geoloc.matching import LocalMatcher, RerankSummary, rerank_candidates
from uav_geoloc.pose import (
    CandidatePoseResult,
    CandidateTile,
    DenseMatcher,
    PoseEstimate,
    estimate_pose_from_candidates,
    extract_4dof_pose,
    fit_similarity_ransac,
)
from uav_geoloc.retrieval import FaissTileIndex, RetrievalMatch, expand_radius, preprocess_query
from uav_geoloc.tiling import Tile

PipelineMode = Literal["cascaded", "dense_all"]
FrameStatus = Literal["accepted", "rejected", "outage", "packet_loss"]
QueryDescriptorFn = Callable[[np.ndarray], np.ndarray]

VALID_PIPELINE_MODES: tuple[str, ...] = ("cascaded", "dense_all")


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for coarse-to-fine cascaded or dense-all localization."""

    mode: PipelineMode = "cascaded"
    retrieval_top_k: int = 10
    stage4_top_k: int = 3
    base_search_radius_m: float | None = 150.0
    max_search_radius_m: float | None = None
    transmission_interval_s: float = 1.0
    max_speed_mps: float = 15.0
    query_size: int | None = None
    scale_by_altitude: bool = True
    fallback_to_full_map: bool = True
    rerank_min_score: float = 0.0
    rerank_inlier_threshold_px: float = 3.0
    rerank_max_trials: int = 500
    rerank_min_inliers: int = 4
    pose_inlier_threshold_px: float = 3.0
    pose_max_trials: int = 500
    pose_min_inliers: int = 4
    pose_min_certainty: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.mode not in VALID_PIPELINE_MODES:
            raise ValueError(f"mode must be one of {VALID_PIPELINE_MODES}, got {self.mode!r}")
        if self.retrieval_top_k < 1:
            raise ValueError(f"retrieval_top_k must be >= 1, got {self.retrieval_top_k!r}")
        if not 1 <= self.stage4_top_k <= 3:
            raise ValueError(f"stage4_top_k must be within [1, 3], got {self.stage4_top_k!r}")
        if self.base_search_radius_m is not None and not (
            math.isfinite(self.base_search_radius_m) and self.base_search_radius_m >= 0.0
        ):
            raise ValueError(
                f"base_search_radius_m must be finite and >= 0, got {self.base_search_radius_m!r}"
            )
        if self.max_search_radius_m is not None and not (
            math.isfinite(self.max_search_radius_m) and self.max_search_radius_m >= 0.0
        ):
            raise ValueError(
                f"max_search_radius_m must be finite and >= 0, got {self.max_search_radius_m!r}"
            )
        if not (
            math.isfinite(self.transmission_interval_s) and self.transmission_interval_s >= 0.0
        ):
            raise ValueError("transmission_interval_s must be finite and >= 0")
        if not (math.isfinite(self.max_speed_mps) and self.max_speed_mps >= 0.0):
            raise ValueError("max_speed_mps must be finite and >= 0")
        if self.query_size is not None and self.query_size <= 0:
            raise ValueError(f"query_size must be positive, got {self.query_size!r}")
        if self.rerank_min_inliers < 2 or self.pose_min_inliers < 2:
            raise ValueError("rerank_min_inliers and pose_min_inliers must be >= 2")


@dataclass(frozen=True)
class PipelineQuery:
    """Single incoming UAV frame (or missed RF transmission slot) with telemetry."""

    image: np.ndarray | None
    heading_deg: float
    fov_deg: float
    altitude_m: float | None = None
    timestamp_s: float | None = None
    frame_id: str = ""
    link_event: LinkFrameEvent | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.heading_deg):
            raise ValueError(f"heading_deg must be finite, got {self.heading_deg!r}")
        if not (math.isfinite(self.fov_deg) and 0.0 < self.fov_deg < 180.0):
            raise ValueError(f"fov_deg must be within (0, 180), got {self.fov_deg!r}")
        if self.altitude_m is not None and not (
            math.isfinite(self.altitude_m) and self.altitude_m > 0.0
        ):
            raise ValueError(f"altitude_m must be positive, got {self.altitude_m!r}")
        if self.image is not None and (self.image.ndim != 3 or self.image.shape[2] != 3):
            raise ValueError(f"image must have shape (H, W, 3), got {self.image.shape}")


@dataclass(frozen=True)
class StageTimings:
    """Per-stage wall-clock latency breakdown for one frame (seconds)."""

    stage2_s: float
    stage3_s: float
    stage4_s: float
    stage5_s: float
    total_s: float


@dataclass(frozen=True)
class TrackerState:
    """Stateful prior tracking the last reliable fix and missed-frame counter."""

    last_reliable_xy: tuple[float, float] | None = None
    last_error_radius_m: float | None = None
    last_reliable_timestamp_s: float | None = None
    frames_since_fix: int = 0

    def __post_init__(self) -> None:
        if self.frames_since_fix < 0:
            raise ValueError(f"frames_since_fix must be >= 0, got {self.frames_since_fix!r}")
        if self.last_error_radius_m is not None and self.last_error_radius_m < 0.0:
            raise ValueError(f"last_error_radius_m must be >= 0, got {self.last_error_radius_m!r}")

    def search_radius_m(self, config: PipelineConfig) -> float | None:
        """Compute current Stage 2 search radius ``R`` (``None`` means full-map search)."""
        if self.last_reliable_xy is None or config.base_search_radius_m is None:
            return None
        return expand_radius(
            config.base_search_radius_m,
            self.frames_since_fix,
            config.transmission_interval_s,
            config.max_speed_mps,
            max_radius_m=config.max_search_radius_m,
        )


@dataclass(frozen=True)
class FrameLocalizationResult:
    """Complete Stage 1-5 localization output for one frame or missed RF slot."""

    frame_id: str
    mode: PipelineMode
    status: FrameStatus
    accepted: bool
    message: str
    x: float | None
    y: float | None
    heading_deg: float | None
    altitude_m: float | None
    footprint_m: float | None
    confidence_score: float | None
    error_radius_m: float | None
    search_radius_m: float | None
    prior_xy: tuple[float, float] | None
    retrieval_matches: tuple[RetrievalMatch, ...]
    rerank_summary: RerankSummary | None
    pose: PoseEstimate | None
    assessment: ConfidenceAssessment | None
    num_dense_candidates: int
    timings: StageTimings
    state_after: TrackerState


def _estimate_pose_dense_all(
    query_rgb: np.ndarray,
    candidates: Sequence[CandidateTile],
    transform: tuple[float, ...],
    fov_deg: float,
    matcher: DenseMatcher,
    *,
    prior_heading_deg: float = 0.0,
    inlier_threshold_px: float = 3.0,
    max_trials: int = 500,
    min_inliers: int = 4,
    min_certainty: float = 0.0,
    seed: int = 0,
) -> PoseEstimate | None:
    """Evaluate ``DenseMatcher`` across ALL provided candidates (for H1 dense-all benchmark)."""
    if not candidates:
        raise ValueError("candidates must be non-empty")

    start = time.perf_counter()
    evaluated: list[CandidatePoseResult] = []
    for idx, cand in enumerate(candidates):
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


class LocalizationPipeline:
    """Stateful coarse-to-fine GCS localization pipeline (Stages 2-5)."""

    def __init__(
        self,
        map_image: np.ndarray,
        transform: tuple[float, ...],
        tile_index: FaissTileIndex,
        describe_query: QueryDescriptorFn,
        dense_matcher: DenseMatcher,
        confidence_estimator: ConfidenceEstimator,
        *,
        local_matcher: LocalMatcher | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        if map_image.ndim != 3 or map_image.shape[2] != 3:
            raise ValueError(f"map_image must have shape (H, W, 3), got {map_image.shape}")
        if len(transform) != 6:
            raise ValueError("transform must be a 6-element affine tuple (a, b, c, d, e, f)")

        cfg = config if config is not None else PipelineConfig()
        if cfg.mode == "cascaded" and local_matcher is None:
            raise ValueError("local_matcher is required when PipelineConfig.mode == 'cascaded'")

        self._map_image = map_image
        self._transform = transform
        self._tile_resolution_m = abs(float(transform[0]))
        self._tile_index = tile_index
        self._describe_query = describe_query
        self._local_matcher = local_matcher
        self._dense_matcher = dense_matcher
        self._confidence_estimator = confidence_estimator
        self._config = cfg
        self._state = TrackerState()

    @property
    def config(self) -> PipelineConfig:
        return self._config

    @property
    def state(self) -> TrackerState:
        return self._state

    def reset(self, state: TrackerState | None = None) -> None:
        """Reset stateful tracker to ``state`` (or an empty initial state)."""
        self._state = state if state is not None else TrackerState()

    def _crop_tile(self, tile: Tile) -> np.ndarray:
        return self._map_image[tile.row : tile.row + tile.size, tile.col : tile.col + tile.size]

    @staticmethod
    def _query_timestamp_s(query: PipelineQuery) -> float | None:
        """Return the frame time, falling back to the RF link event's slot time."""
        if query.timestamp_s is not None:
            return float(query.timestamp_s)
        if query.link_event is not None:
            return float(query.link_event.timestamp_s)
        return None

    def _elapsed_since_fix(
        self,
        query: PipelineQuery,
        prior_state: TrackerState,
        next_frames_since_fix: int,
    ) -> float:
        """Seconds since the last *accepted* fix.

        ``LinkFrameEvent.elapsed_s`` counts from the last *received* frame, which resets on
        every received-but-rejected frame, so it must not drive the outage radius.
        """
        now_s = self._query_timestamp_s(query)
        if now_s is not None and prior_state.last_reliable_timestamp_s is not None:
            return max(0.0, now_s - prior_state.last_reliable_timestamp_s)
        return float(next_frames_since_fix * self._config.transmission_interval_s)

    def _propagated_outage_radius(
        self,
        prior_state: TrackerState,
        elapsed_s: float,
    ) -> float | None:
        k_speed = self._confidence_estimator.artifact.k_speed_mps
        if prior_state.last_error_radius_m is None or k_speed is None:
            return None
        return compute_outage_radius(prior_state.last_error_radius_m, elapsed_s, k_speed)

    def _handle_missed_frame(
        self,
        query: PipelineQuery,
        prior_state: TrackerState,
        total_start: float,
    ) -> FrameLocalizationResult:
        t5_start = time.perf_counter()
        if query.link_event is not None and (
            query.link_event.in_outage or query.link_event.status == "outage"
        ):
            status: FrameStatus = "outage"
            message = "communication outage"
        else:
            status = "packet_loss"
            message = "packet loss"

        next_missed = (
            prior_state.frames_since_fix + 1 if prior_state.last_reliable_xy is not None else 0
        )
        elapsed_s = self._elapsed_since_fix(query, prior_state, next_missed)
        outage_r = self._propagated_outage_radius(prior_state, elapsed_s)
        next_state = TrackerState(
            last_reliable_xy=prior_state.last_reliable_xy,
            last_error_radius_m=prior_state.last_error_radius_m,
            last_reliable_timestamp_s=prior_state.last_reliable_timestamp_s,
            frames_since_fix=next_missed,
        )
        now = time.perf_counter()
        timings = StageTimings(
            stage2_s=0.0,
            stage3_s=0.0,
            stage4_s=0.0,
            stage5_s=now - t5_start,
            total_s=now - total_start,
        )
        last_xy = prior_state.last_reliable_xy
        return FrameLocalizationResult(
            frame_id=query.frame_id,
            mode=self._config.mode,
            status=status,
            accepted=False,
            message=message,
            x=last_xy[0] if last_xy is not None else None,
            y=last_xy[1] if last_xy is not None else None,
            heading_deg=None,
            altitude_m=None,
            footprint_m=None,
            confidence_score=None,
            error_radius_m=outage_r,
            search_radius_m=prior_state.search_radius_m(self._config),
            prior_xy=last_xy,
            retrieval_matches=(),
            rerank_summary=None,
            pose=None,
            assessment=None,
            num_dense_candidates=0,
            timings=timings,
            state_after=next_state,
        )

    def localize_frame(
        self,
        query: PipelineQuery,
        *,
        state: TrackerState | None = None,
    ) -> FrameLocalizationResult:
        """Run Stages 2-5 on one incoming frame (or missed RF slot) and update tracker state."""
        total_start = time.perf_counter()
        prior_state = state if state is not None else self._state

        link_lost = query.link_event is not None and not query.link_event.received
        if link_lost or query.image is None:
            result = self._handle_missed_frame(query, prior_state, total_start)
            if state is None:
                self._state = result.state_after
            return result

        cfg = self._config
        prior_xy = prior_state.last_reliable_xy
        search_r = prior_state.search_radius_m(cfg)

        # ---------- Stage 2: Preprocess & FAISS Retrieval ----------
        t2_start = time.perf_counter()
        use_alt_scale = cfg.scale_by_altitude and query.altitude_m is not None
        retrieval_img = preprocess_query(
            query.image,
            query.heading_deg,
            altitude_m=query.altitude_m if use_alt_scale else None,
            fov_deg=query.fov_deg if use_alt_scale else None,
            tile_resolution_m=self._tile_resolution_m if use_alt_scale else None,
            output_size=cfg.query_size,
        )
        # Keep native FOV pixel scale for Stage 3/4 so Stage 4 derives true altitude cleanly.
        match_img = (
            preprocess_query(query.image, query.heading_deg) if use_alt_scale else retrieval_img
        )
        descriptor = self._describe_query(retrieval_img)
        matches = self._tile_index.search(
            descriptor,
            k=cfg.retrieval_top_k,
            prior_xy=prior_xy,
            search_radius_m=search_r,
        )
        effective_search_r = search_r
        if not matches and search_r is not None and cfg.fallback_to_full_map:
            matches = self._tile_index.search(descriptor, k=cfg.retrieval_top_k)
            effective_search_r = None

        stage2_candidates = [
            CandidateTile(
                tile=m.tile,
                image=self._crop_tile(m.tile),
                retrieval_score=m.score,
            )
            for m in matches
        ]
        stage2_s = time.perf_counter() - t2_start

        # ---------- Stage 3: Fast Local Re-ranking (cascaded mode only) ----------
        rerank_summary: RerankSummary | None = None
        stage3_s = 0.0
        if cfg.mode == "cascaded" and stage2_candidates:
            assert self._local_matcher is not None
            t3_start = time.perf_counter()
            rerank_summary = rerank_candidates(
                match_img,
                stage2_candidates,
                self._local_matcher,
                min_score=cfg.rerank_min_score,
                inlier_threshold_px=cfg.rerank_inlier_threshold_px,
                max_trials=cfg.rerank_max_trials,
                min_inliers=cfg.rerank_min_inliers,
                seed=cfg.seed,
            )
            stage4_candidates = rerank_summary.to_stage4_candidates(
                top_k=min(cfg.stage4_top_k, len(rerank_summary.ranked))
            )
            stage3_s = time.perf_counter() - t3_start
        else:
            stage4_candidates = stage2_candidates

        # ---------- Stage 4: Dense Matching & 4-DoF Pose ----------
        t4_start = time.perf_counter()
        pose: PoseEstimate | None = None
        num_dense_candidates = len(stage4_candidates)
        if stage4_candidates:
            if cfg.mode == "cascaded":
                pose = estimate_pose_from_candidates(
                    match_img,
                    stage4_candidates,
                    self._transform,
                    query.fov_deg,
                    self._dense_matcher,
                    top_k=min(cfg.stage4_top_k, len(stage4_candidates)),
                    prior_heading_deg=query.heading_deg,
                    inlier_threshold_px=cfg.pose_inlier_threshold_px,
                    max_trials=cfg.pose_max_trials,
                    min_inliers=cfg.pose_min_inliers,
                    min_certainty=cfg.pose_min_certainty,
                    seed=cfg.seed,
                )
            else:
                pose = _estimate_pose_dense_all(
                    match_img,
                    stage4_candidates,
                    self._transform,
                    query.fov_deg,
                    self._dense_matcher,
                    prior_heading_deg=query.heading_deg,
                    inlier_threshold_px=cfg.pose_inlier_threshold_px,
                    max_trials=cfg.pose_max_trials,
                    min_inliers=cfg.pose_min_inliers,
                    min_certainty=cfg.pose_min_certainty,
                    seed=cfg.seed,
                )
        stage4_s = time.perf_counter() - t4_start

        # ---------- Stage 5: Confidence, Rejection & Uncertainty ----------
        t5_start = time.perf_counter()
        if pose is None:
            assessment = self._confidence_estimator.assess(
                ConfidenceSignals(match_count=0, inlier_ratio=0.0, top2_margin=0.0)
            )
        else:
            assessment = self._confidence_estimator.assess_pose(pose)

        if assessment.accepted and pose is not None:
            next_state = TrackerState(
                last_reliable_xy=(pose.x, pose.y),
                last_error_radius_m=assessment.error_radius_m,
                last_reliable_timestamp_s=self._query_timestamp_s(query),
                frames_since_fix=0,
            )
            status: FrameStatus = "accepted"
            message = "ok"
            out_x: float | None = pose.x
            out_y: float | None = pose.y
            out_heading: float | None = pose.heading_deg
            out_alt: float | None = pose.altitude_m
            out_fp: float | None = pose.footprint_m
            out_radius: float | None = assessment.error_radius_m
        else:
            next_missed = (
                prior_state.frames_since_fix + 1 if prior_state.last_reliable_xy is not None else 0
            )
            elapsed_s = self._elapsed_since_fix(query, prior_state, next_missed)
            next_state = TrackerState(
                last_reliable_xy=prior_state.last_reliable_xy,
                last_error_radius_m=prior_state.last_error_radius_m,
                last_reliable_timestamp_s=prior_state.last_reliable_timestamp_s,
                frames_since_fix=next_missed,
            )
            status = "rejected"
            message = REJECTION_MESSAGE
            out_x = None
            out_y = None
            out_heading = None
            out_alt = None
            out_fp = None
            out_radius = self._propagated_outage_radius(prior_state, elapsed_s)

        now = time.perf_counter()
        timings = StageTimings(
            stage2_s=stage2_s,
            stage3_s=stage3_s,
            stage4_s=stage4_s,
            stage5_s=now - t5_start,
            total_s=now - total_start,
        )
        result = FrameLocalizationResult(
            frame_id=query.frame_id,
            mode=cfg.mode,
            status=status,
            accepted=assessment.accepted and pose is not None,
            message=message,
            x=out_x,
            y=out_y,
            heading_deg=out_heading,
            altitude_m=out_alt,
            footprint_m=out_fp,
            confidence_score=assessment.confidence_score,
            error_radius_m=out_radius,
            search_radius_m=effective_search_r,
            prior_xy=prior_xy,
            retrieval_matches=tuple(matches),
            rerank_summary=rerank_summary,
            pose=pose,
            assessment=assessment,
            num_dense_candidates=num_dense_candidates,
            timings=timings,
            state_after=next_state,
        )
        if state is None:
            self._state = next_state
        return result

    def run_sequence(
        self,
        queries: Sequence[PipelineQuery],
        *,
        initial_state: TrackerState | None = None,
    ) -> list[FrameLocalizationResult]:
        """Process a sequential flight stream, propagating prior state and uncertainty."""
        current = initial_state if initial_state is not None else self._state
        results: list[FrameLocalizationResult] = []
        for query in queries:
            res = self.localize_frame(query, state=current)
            results.append(res)
            current = res.state_after
        self._state = current
        return results


__all__ = [
    "VALID_PIPELINE_MODES",
    "FrameLocalizationResult",
    "FrameStatus",
    "LocalizationPipeline",
    "PipelineConfig",
    "PipelineMode",
    "PipelineQuery",
    "QueryDescriptorFn",
    "StageTimings",
    "TrackerState",
]
