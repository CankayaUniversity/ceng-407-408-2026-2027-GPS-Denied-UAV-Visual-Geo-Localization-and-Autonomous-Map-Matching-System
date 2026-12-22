"""Our cascaded pipeline as a baseline adapter."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import fields, replace
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np

from uav_geoloc.baselines.base import (
    BaselineMap,
    BaselinePrediction,
    BaselineQuery,
    BaselineSpec,
    tile_images,
)
from uav_geoloc.confidence import ConfidenceCalibrationArtifact, ConfidenceEstimator
from uav_geoloc.features import DinoV2Extractor
from uav_geoloc.matching import LocalMatcher, LoFTRMatcher, SuperPointLightGlueMatcher
from uav_geoloc.pipeline import (
    LocalizationPipeline,
    PipelineConfig,
    PipelineMode,
    PipelineQuery,
    TrackerState,
)
from uav_geoloc.pose import DenseMatcher, RoMaMatcher
from uav_geoloc.retrieval import FaissTileIndex

OURS_SPEC = BaselineSpec(
    id="ours_cascaded",
    name="Ours (cascaded)",
    citation="This project",
    family="coarse_to_fine",
    execution_tier="local",
    estimates_error_radius=True,
)

# The comparison for hypothesis H1: no re-ranking, dense matching on all retrieved tiles.
DENSE_ALL_SPEC = replace(
    OURS_SPEC, id="ours_dense_all", name="Ours (dense matching on all candidates)"
)

# (map, search radius or None for the full map) -> pipeline using that base search radius
PipelineFactory = Callable[[BaselineMap, float | None], LocalizationPipeline]
Extractor = Callable[[list[np.ndarray]], dict[str, np.ndarray]]

LOCAL_MATCHERS: dict[str, Callable[..., LocalMatcher]] = {
    "superpoint_lightglue": SuperPointLightGlueMatcher,
    "loftr": LoFTRMatcher,
}
DENSE_MATCHERS: dict[str, Callable[..., DenseMatcher]] = {"roma": RoMaMatcher}
MATCHER_PACKAGES = {"superpoint_lightglue": "lightglue", "loftr": "kornia", "roma": "romatch"}
DESCRIPTORS = ("cls", "gem", "vlad")
# Set per query by the runner's condition, or fixed for this baseline.
_RESERVED_SETTINGS = frozenset({"mode", "base_search_radius_m"})


def missing_matcher_packages(*matchers: str) -> tuple[str, ...]:
    """Return packages that are not installed for the given matcher names."""
    needed = (MATCHER_PACKAGES[name] for name in matchers if name in MATCHER_PACKAGES)
    return tuple(package for package in needed if find_spec(package) is None)


def runnable_matchers() -> tuple[str, ...]:
    """Return the installed matchers, or nothing if a stage would be left without one."""
    local = [name for name in LOCAL_MATCHERS if not missing_matcher_packages(name)]
    dense = [name for name in DENSE_MATCHERS if not missing_matcher_packages(name)]
    return tuple(local + dense) if local and dense else ()


class OursCascadedBaseline:
    """Runs a ``LocalizationPipeline`` on single frames.

    ``pipeline_factory`` is required, so the caller always states which extractor, matchers and
    calibration are compared, and offline stubs are never reported as our method by accident.
    """

    def __init__(
        self,
        pipeline_factory: PipelineFactory,
        *,
        calibrated: bool = True,
        mode: PipelineMode = "cascaded",
    ) -> None:
        self.spec = OURS_SPEC if mode == "cascaded" else DENSE_ALL_SPEC
        self._mode = mode
        self._factory = pipeline_factory
        self._calibrated = calibrated  # without calibration, no error radius is reported
        self._cached: tuple[BaselineMap, float | None, LocalizationPipeline] | None = None

    def _pipeline(self, reference: BaselineMap, radius_m: float | None) -> LocalizationPipeline:
        if self._cached is not None:
            cached_map, cached_radius, pipeline = self._cached
            if cached_map is reference and cached_radius == radius_m:
                return pipeline
        pipeline = self._factory(reference, radius_m)
        if pipeline.config.mode != self._mode:
            raise ValueError(f"{self.spec.id} needs a pipeline in {self._mode!r} mode")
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
            error_radius_m=(
                result.error_radius_m if result.accepted and self._calibrated else None
            ),
            match_count=pose.match_count if pose is not None else None,
            inlier_count=pose.inlier_count if pose is not None else None,
            message=result.message,
        )


class ConfiguredPipelineFactory:
    """Builds pipelines from plain settings, sharing models and tile features between them.

    Models are loaded on first use, so a wrong setting fails before anything is downloaded.
    """

    def __init__(
        self,
        *,
        descriptor: str,
        local_matcher: str | None,
        dense_matcher: str,
        calibration: ConfidenceCalibrationArtifact | None,
        extractor: Mapping[str, Any],
        local_matcher_options: Mapping[str, Any],
        dense_matcher_options: Mapping[str, Any],
        pipeline: Mapping[str, Any],
        batch_size: int = 16,
        mode: PipelineMode = "cascaded",
    ) -> None:
        if mode == "dense_all" and local_matcher is not None:
            raise ValueError("mode 'dense_all' has no re-ranking, so local_matcher must be null")
        for value, known, name in (
            (descriptor, DESCRIPTORS, "descriptor"),
            (local_matcher, LOCAL_MATCHERS, "local_matcher"),
            (dense_matcher, DENSE_MATCHERS, "dense_matcher"),
        ):
            if value not in known and not (name == "local_matcher" and mode == "dense_all"):
                raise ValueError(f"{name} must be one of {tuple(known)}, got {value!r}")
        if descriptor == "vlad" and not extractor.get("vlad"):
            raise ValueError("descriptor 'vlad' needs extractor.vlad, a vocabulary fitted on dev")
        allowed = {f.name for f in fields(PipelineConfig)} - _RESERVED_SETTINGS
        unknown = set(pipeline) - allowed
        if unknown:
            raise ValueError(f"Unknown pipeline settings: {sorted(unknown)}")
        PipelineConfig(**pipeline)  # validate values early
        if calibration is None:
            # Accept every pose. The radius is meaningless, so the adapter leaves it out.
            calibration = ConfidenceCalibrationArtifact(
                conformal_quantile=0.0, confidence_threshold=0.0
            )
        self._descriptor = descriptor
        self._estimator = ConfidenceEstimator(calibration)
        self._settings = dict(pipeline)
        self._mode = mode
        self._batch_size = batch_size
        self._make_local = lambda: (
            LOCAL_MATCHERS[local_matcher](**local_matcher_options) if local_matcher else None
        )
        self._make_dense = lambda: DENSE_MATCHERS[dense_matcher](**dense_matcher_options)
        self._make_extractor = lambda: DinoV2Extractor(**extractor)
        self._models: tuple[Extractor, LocalMatcher | None, DenseMatcher] | None = None
        self._index: tuple[BaselineMap, FaissTileIndex] | None = None

    def __call__(self, reference: BaselineMap, radius_m: float | None) -> LocalizationPipeline:
        if self._models is None:
            self._models = (self._make_extractor(), self._make_local(), self._make_dense())
        extract, local, dense = self._models
        if self._index is None or self._index[0] is not reference:
            crops = tile_images(reference, reference.tiles)
            parts = [
                extract(crops[i : i + self._batch_size])[self._descriptor]
                for i in range(0, len(crops), self._batch_size)
            ]
            index = FaissTileIndex.build(
                np.concatenate(parts), reference.tiles, descriptor_name=self._descriptor
            )
            self._index = (reference, index)
        return LocalizationPipeline(
            reference.image,
            reference.transform,
            self._index[1],
            lambda image: extract([image])[self._descriptor][0],
            dense,
            self._estimator,
            local_matcher=local,
            config=PipelineConfig(mode=self._mode, base_search_radius_m=radius_m, **self._settings),
        )


def create_ours(
    *, pipeline_factory: PipelineFactory | None = None, **options: Any
) -> OursCascadedBaseline:
    """Create our pipeline from a factory, or from the ``baseline.options`` of a YAML config.

    ``descriptor``, ``local_matcher``, ``dense_matcher`` and ``calibration_path`` must be given,
    so a config always states what was compared. ``calibration_path: null`` means uncalibrated:
    every pose is accepted and no error radius is reported. ``extractor``,
    ``local_matcher_options``, ``dense_matcher_options`` and ``pipeline`` are optional mappings of
    constructor arguments. ``mode: dense_all`` skips re-ranking (``local_matcher: null``) and
    matches all retrieved tiles densely; its results are named ``ours_dense_all``.
    """
    if pipeline_factory is not None:
        if options:
            raise ValueError("Give either pipeline_factory or options, not both")
        return OursCascadedBaseline(pipeline_factory)
    required = {"descriptor", "local_matcher", "dense_matcher", "calibration_path"}
    mappings = {"extractor", "local_matcher_options", "dense_matcher_options", "pipeline"}
    if missing := required - set(options):
        raise ValueError(f"ours_cascaded needs options: {sorted(missing)}")
    if unknown := set(options) - required - mappings - {"batch_size", "mode"}:
        raise ValueError(f"Unknown ours_cascaded options: {sorted(unknown)}")
    mode = options.setdefault("mode", "cascaded")
    if mode not in ("cascaded", "dense_all"):
        raise ValueError(f"mode must be 'cascaded' or 'dense_all', got {mode!r}")
    path = options.pop("calibration_path")
    calibration = ConfidenceCalibrationArtifact.load(Path(path)) if path is not None else None
    for name in mappings:
        options[name] = options.get(name) or {}
    factory = ConfiguredPipelineFactory(calibration=calibration, **options)
    return OursCascadedBaseline(factory, calibrated=calibration is not None, mode=mode)
