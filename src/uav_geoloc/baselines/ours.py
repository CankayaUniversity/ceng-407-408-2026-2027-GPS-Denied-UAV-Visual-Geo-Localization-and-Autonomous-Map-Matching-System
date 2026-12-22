"""Our cascaded pipeline as a baseline adapter."""

from __future__ import annotations

from collections.abc import Callable

from uav_geoloc.baselines.base import (
    BaselineMap,
    BaselinePrediction,
    BaselineQuery,
    BaselineSpec,
)
from uav_geoloc.pipeline import LocalizationPipeline, PipelineQuery, TrackerState

OURS_SPEC = BaselineSpec(
    id="ours_cascaded",
    name="Ours (cascaded)",
    citation="This project",
    family="coarse_to_fine",
    execution_tier="local",
    estimates_error_radius=True,
)

# (map, search radius or None for the full map) -> pipeline using that base search radius
PipelineFactory = Callable[[BaselineMap, float | None], LocalizationPipeline]


class OursCascadedBaseline:
    """Runs a ``LocalizationPipeline`` on single frames.

    ``pipeline_factory`` is required, so the caller always states which extractor, matchers and
    calibration are compared, and offline stubs are never reported as our method by accident.
    """

    spec = OURS_SPEC

    def __init__(self, pipeline_factory: PipelineFactory) -> None:
        self._factory = pipeline_factory
        self._cached: tuple[BaselineMap, float | None, LocalizationPipeline] | None = None

    def _pipeline(self, reference: BaselineMap, radius_m: float | None) -> LocalizationPipeline:
        if self._cached is not None:
            cached_map, cached_radius, pipeline = self._cached
            if cached_map is reference and cached_radius == radius_m:
                return pipeline
        pipeline = self._factory(reference, radius_m)
        if pipeline.config.mode != "cascaded":
            raise ValueError("ours_cascaded needs a pipeline in 'cascaded' mode")
        if pipeline.config.base_search_radius_m != radius_m:
            raise ValueError(
                "pipeline_factory must set base_search_radius_m to the requested radius "
                f"({radius_m!r}), got {pipeline.config.base_search_radius_m!r}"
            )
        self._cached = (reference, radius_m, pipeline)
        return pipeline

    def localize(self, query: BaselineQuery) -> BaselinePrediction:
        pipeline = self._pipeline(query.map, query.search_radius_m)
        # An explicit state keeps the call independent of earlier frames.
        result = pipeline.localize_frame(
            PipelineQuery(
                image=query.image,
                heading_deg=query.heading_deg,
                fov_deg=query.fov_deg,
                altitude_m=query.altitude_m,
            ),
            state=TrackerState(last_reliable_xy=query.prior_xy),
        )
        pose = result.pose
        return BaselinePrediction(
            baseline_id=self.spec.id,
            status="accepted" if result.accepted else "rejected",
            elapsed_s=result.timings.total_s,
            x=result.x if result.accepted else None,
            y=result.y if result.accepted else None,
            heading_deg=result.heading_deg if result.accepted else None,
            altitude_m=result.altitude_m if result.accepted else None,
            confidence=result.confidence_score,
            error_radius_m=result.error_radius_m if result.accepted else None,
            match_count=pose.match_count if pose is not None else None,
            inlier_count=pose.inlier_count if pose is not None else None,
            message=result.message,
        )
