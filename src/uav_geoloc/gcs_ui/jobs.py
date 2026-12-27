"""Async sweep jobs, statistical run comparison, and YAML config export for the GCS API."""

from __future__ import annotations

import json
import math
import re
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from uav_geoloc.config import (
    VALID_SPLITS,
    ConditionConfig,
    DatasetConfig,
    ExperimentConfig,
    RetrievalConfig,
    config_to_dict,
    parse_area,
)
from uav_geoloc.datasets.swissimage import render_georeferenced_frame
from uav_geoloc.evaluation import (
    DEFAULT_THRESHOLDS_M,
    CoverageAccuracyPoint,
    FrameEvaluationRecord,
    LocalizationMetrics,
    compute_coverage_accuracy_curve,
    evaluate_records,
    holm_bonferroni,
    mcnemar_test,
    tost_paired_proportions,
    wilcoxon_signed_rank_test,
)
from uav_geoloc.gcs_ui.engine import GCSSceneEngine, QuerySample
from uav_geoloc.gcs_ui.steps import listen_to_steps
from uav_geoloc.perturbations import (
    apply_gaussian_blur,
    apply_motion_blur,
    apply_tilt_perturbation,
    motion_blur_length_px,
)
from uav_geoloc.retrieval import TileRetriever, compute_retrieval_recall, preprocess_query
from uav_geoloc.synthetic import align_north

_DEFAULT_SWEEP_CONDITIONS: tuple[dict[str, Any], ...] = (
    {"name": "ideal", "heading_error_deg": 0.0},
    {"name": "heading_10", "heading_error_deg": 10.0},
    {"name": "heading_30", "heading_error_deg": 30.0},
)

_PRESET_CONDITIONS: dict[str, dict[str, Any]] = {
    "ideal": {"name": "ideal"},
    "heading_10": {"name": "heading_10", "heading_error_deg": 10.0},
    "heading_30": {"name": "heading_30", "heading_error_deg": 30.0},
    "tilt_15": {"name": "tilt_15", "pitch_deg": 15.0},
    "noise_10": {"name": "noise_10", "noise_sigma": 10.0},
    "low_light": {"name": "low_light", "brightness_gain": 0.6},
    "defocus_1": {"name": "defocus_1", "defocus_blur_sigma": 1.0},
    "motion_3px": {"name": "motion_3px", "motion_blur_px": 3.0},
}

ProgressCallback = Callable[[float], None]
SweepRunner = Callable[[ProgressCallback], dict[str, Any]]


def _json_safe(value: Any) -> Any:
    """Recursively convert dataclasses, NumPy scalars, and non-finite floats for JSON."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.floating):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _parse_condition(item: Any, index: int) -> ConditionConfig:
    """Parse a condition dict or preset name into a validated ``ConditionConfig``."""
    if isinstance(item, ConditionConfig):
        return item
    if isinstance(item, str):
        preset = _PRESET_CONDITIONS.get(item)
        if preset is None:
            available = ", ".join(sorted(_PRESET_CONDITIONS))
            raise ValueError(f"Unknown condition preset {item!r}; available: {available}")
        return ConditionConfig(**preset)
    if not isinstance(item, dict):
        raise ValueError(f"Condition entry at index {index} must be an object or preset string")

    raw_radius = item.get("search_radius_m")
    search_radius_m = float(raw_radius) if raw_radius is not None and raw_radius != "" else None
    name = str(item.get("name") or f"cond_{index}")
    return ConditionConfig(
        name=name,
        heading_error_deg=float(item.get("heading_error_deg", 0.0)),
        search_radius_m=search_radius_m,
        noise_sigma=float(item.get("noise_sigma", 0.0)),
        brightness_gain=float(item.get("brightness_gain", 1.0)),
        pitch_deg=float(item.get("pitch_deg", 0.0)),
        roll_deg=float(item.get("roll_deg", 0.0)),
        defocus_blur_sigma=float(item.get("defocus_blur_sigma", 0.0)),
        motion_blur_px=float(item.get("motion_blur_px", 0.0)),
        motion_blur_angle_deg=float(item.get("motion_blur_angle_deg", 0.0)),
        speed_mps=float(item.get("speed_mps", 0.0)),
        exposure_s=float(item.get("exposure_s", 0.0)),
    )


def _format_threshold_key(thr_m: float) -> str:
    return str(int(thr_m)) if thr_m.is_integer() else f"{thr_m:g}"


def _serialize_metrics(metrics: LocalizationMetrics) -> dict[str, Any]:
    success_rates = {_format_threshold_key(k): float(v) for k, v in metrics.success_rates.items()}
    wilson_cis = {
        _format_threshold_key(k): _json_safe(asdict(v))
        for k, v in metrics.success_wilson_cis.items()
    }
    return {
        "total_frames": metrics.total_frames,
        "localized_frames": metrics.localized_frames,
        "coverage_rate": float(metrics.coverage_rate),
        "success_rates": success_rates,
        "conditional_success_rates": {
            _format_threshold_key(k): float(v) for k, v in metrics.conditional_success_rates.items()
        },
        "wilson_95": wilson_cis,
        "median_position_error_m": _json_safe(metrics.median_position_error_m),
        "mean_position_error_m": _json_safe(metrics.mean_position_error_m),
        "median_heading_error_deg": _json_safe(metrics.median_heading_error_deg),
        "mean_heading_error_deg": _json_safe(metrics.mean_heading_error_deg),
        "mean_runtime_s": float(metrics.mean_runtime_s),
        "median_runtime_s": float(metrics.median_runtime_s),
        "error_radius_coverage_90": _json_safe(metrics.error_radius_coverage_90),
    }


def _serialize_curve(curve: Sequence[CoverageAccuracyPoint]) -> list[dict[str, Any]]:
    return [_json_safe(asdict(pt)) for pt in curve]


def _sweep_samples(
    engine: GCSSceneEngine, num_frames: int, rng: np.random.Generator, size: int = 224
) -> list[QuerySample]:
    """Draw seeded query frames: real UAV photos if the scene has them, else map crops."""
    if engine.frames:
        count = min(num_frames, len(engine.frames))
        chosen = sorted(rng.choice(len(engine.frames), size=count, replace=False))
        return [engine.load_frame(engine.frames[i]) for i in chosen]
    min_col, max_col, min_row, max_row = engine._safe_bounds_px()
    a, _b, c, _d, e, f = engine.transform
    samples: list[QuerySample] = []
    for _ in range(num_frames):
        east = a * float(rng.uniform(min_col, max_col)) + c
        north = e * float(rng.uniform(min_row, max_row)) + f
        heading = float(rng.uniform(0.0, 360.0))
        image = render_georeferenced_frame(
            engine.query_image,
            engine.transform,
            east,
            north,
            heading,
            engine.footprint_m,
            size=size,
        )
        samples.append(
            QuerySample(image, east, north, heading, engine.altitude_m, engine.footprint_m)
        )
    return samples


# Distances for which a sweep result has a coverage-accuracy curve, besides the tile limit.
_CURVE_LIMITS_M: tuple[float, ...] = (10.0, 25.0, 50.0, 100.0)


def _run_sweep_evaluation(
    engine: GCSSceneEngine,
    *,
    num_frames: int,
    conditions: tuple[ConditionConfig, ...],
    descriptors: tuple[str, ...],
    seed: int,
    top_k: int,
    confidence_threshold: float,
    success_thresholds_m: tuple[float, ...],
    curve_threshold_m: float,
    on_progress: ProgressCallback,
) -> dict[str, Any]:
    """Execute a seeded multi-condition retrieval sweep and compute evaluation metrics."""
    base_rng = np.random.default_rng(seed)
    samples = _sweep_samples(engine, num_frames, base_rng)
    num_frames = len(samples)

    truth_xy = np.array([(s.x, s.y) for s in samples], dtype=np.float64)
    hit_radius_m = engine.footprint_m / 2.0
    retriever = TileRetriever.from_descriptors(
        {k: engine.tile_descriptors[k] for k in descriptors},
        engine.tiles,
    )

    total_steps = max(1, len(conditions) * (num_frames + len(descriptors)))
    completed_steps = 0

    rows: list[dict[str, Any]] = []
    all_records: list[FrameEvaluationRecord] = []
    agg_r1: list[float] = []
    agg_r5: list[float] = []
    agg_r10: list[float] = []

    search_k = min(max(top_k, 10), len(engine.tiles))

    for cond in conditions:
        local = np.random.default_rng(seed + 1)
        aligned_frames: list[np.ndarray] = []
        telemetry_headings: list[float] = []
        priors: list[tuple[float, float] | None] = []
        frame_runtimes: list[float] = []

        for sample in samples:
            t0 = time.perf_counter()
            east, north, true_heading = sample.x, sample.y, sample.heading_deg
            base_img = sample.image
            if cond.pitch_deg != 0.0 or cond.roll_deg != 0.0:
                base_img = apply_tilt_perturbation(
                    base_img,
                    pitch_deg=cond.pitch_deg,
                    roll_deg=cond.roll_deg,
                    fov_deg=engine.fov_deg,
                )
            if cond.motion_blur_px > 0.0:
                motion_px = cond.motion_blur_px
            elif cond.speed_mps > 0.0:
                query_mpp = sample.footprint_m / base_img.shape[1]
                motion_px = motion_blur_length_px(cond.speed_mps, cond.exposure_s, query_mpp)
            else:
                motion_px = 0.0
            if motion_px > 0.0:
                base_img = apply_motion_blur(
                    base_img, motion_px, angle_deg=cond.motion_blur_angle_deg
                )
            if cond.defocus_blur_sigma > 0.0:
                base_img = apply_gaussian_blur(base_img, cond.defocus_blur_sigma)

            degraded = base_img.astype(np.float64) * cond.brightness_gain
            if cond.noise_sigma > 0.0:
                degraded = degraded + local.normal(0.0, cond.noise_sigma, size=base_img.shape)
            query_u8 = np.clip(np.rint(degraded), 0, 255).astype(np.uint8)

            sign = float(local.choice([-1.0, 1.0])) if cond.heading_error_deg != 0.0 else 1.0
            telemetry_heading = (true_heading + sign * abs(cond.heading_error_deg)) % 360.0
            if sample.frame_id is None:
                aligned = align_north(query_u8, telemetry_heading)
            else:  # real photos need not be square
                aligned = preprocess_query(query_u8, telemetry_heading)

            if cond.search_radius_m is not None and cond.search_radius_m > 0.0:
                angle = float(local.uniform(0.0, 2.0 * math.pi))
                offset = (cond.search_radius_m / 2.0) * math.sqrt(float(local.random()))
                priors.append((east + offset * math.cos(angle), north + offset * math.sin(angle)))
            else:
                priors.append(None)

            aligned_frames.append(aligned)
            telemetry_headings.append(telemetry_heading)
            frame_runtimes.append(time.perf_counter() - t0)
            completed_steps += 1
            on_progress(min(0.99, completed_steps / total_steps))

        extract_t0 = time.perf_counter()
        feats = engine.extractor(aligned_frames)
        extract_per_frame = (time.perf_counter() - extract_t0) / max(1, num_frames)

        for desc in descriptors:
            query_mat = np.asarray(feats[desc], dtype=np.float64)
            matches_batch = retriever.search_batch(
                desc,
                query_mat,
                k=search_k,
                priors_xy=priors,
                search_radii_m=cond.search_radius_m,
            )
            recall = compute_retrieval_recall(
                matches_batch, truth_xy, hit_radius_m=hit_radius_m, ks=(1, 5, 10)
            )
            records: list[FrameEvaluationRecord] = []
            per_frame_errors_m: list[float | None] = []
            per_frame_success_25m: list[int] = []

            for i, matches in enumerate(matches_batch):
                sample = samples[i]
                east, north, true_heading = sample.x, sample.y, sample.heading_deg
                name = sample.frame_id if sample.frame_id is not None else str(i)
                tel_heading = telemetry_headings[i]
                runtime_s = frame_runtimes[i] + extract_per_frame
                if not matches:
                    rec = FrameEvaluationRecord(
                        frame_id=f"{cond.name}:{desc}:{name}",
                        flight_id=engine.name,
                        truth_x=east,
                        truth_y=north,
                        truth_heading_deg=true_heading,
                        truth_altitude_m=sample.altitude_m,
                        confidence=0.0,
                        runtime_s=runtime_s,
                        condition=cond.name,
                        search_radius_m=cond.search_radius_m,
                        retrieved_hit=False,
                    )
                    records.append(rec)
                    per_frame_errors_m.append(None)
                    per_frame_success_25m.append(0)
                    continue

                top1 = matches[0]
                margin = (top1.score - matches[1].score) if len(matches) > 1 else top1.score
                confidence = float(
                    np.clip(0.75 * max(top1.score, 0.0) + 0.25 * max(margin, 0.0), 0.0, 1.0)
                )
                top1_dist = math.hypot(top1.tile.x - east, top1.tile.y - north)
                hit_top1 = top1_dist <= hit_radius_m
                if confidence < confidence_threshold:
                    rec = FrameEvaluationRecord(
                        frame_id=f"{cond.name}:{desc}:{name}",
                        flight_id=engine.name,
                        truth_x=east,
                        truth_y=north,
                        truth_heading_deg=true_heading,
                        truth_altitude_m=sample.altitude_m,
                        confidence=confidence,
                        runtime_s=runtime_s,
                        condition=cond.name,
                        search_radius_m=cond.search_radius_m,
                        retrieved_hit=hit_top1,
                    )
                    per_frame_errors_m.append(None)
                    per_frame_success_25m.append(0)
                else:
                    error_radius_m = float(engine.footprint_m * (0.35 + 0.65 * (1.0 - confidence)))
                    rec = FrameEvaluationRecord(
                        frame_id=f"{cond.name}:{desc}:{name}",
                        flight_id=engine.name,
                        truth_x=east,
                        truth_y=north,
                        truth_heading_deg=true_heading,
                        truth_altitude_m=sample.altitude_m,
                        pred_x=top1.tile.x,
                        pred_y=top1.tile.y,
                        pred_heading_deg=tel_heading,
                        pred_altitude_m=sample.altitude_m,
                        confidence=confidence,
                        error_radius_m=error_radius_m,
                        runtime_s=runtime_s,
                        condition=cond.name,
                        search_radius_m=cond.search_radius_m,
                        retrieved_hit=hit_top1,
                    )
                    per_frame_errors_m.append(float(top1_dist))
                    per_frame_success_25m.append(int(top1_dist <= 25.0))
                records.append(rec)

            metrics = evaluate_records(records, thresholds_m=success_thresholds_m)
            curve = compute_coverage_accuracy_curve(records, success_threshold_m=curve_threshold_m)
            serialized = _serialize_metrics(metrics)
            r1 = float(recall[1])
            r5 = float(recall[5])
            r10 = float(recall[10])
            agg_r1.append(r1)
            agg_r5.append(r5)
            agg_r10.append(r10)
            all_records.extend(records)

            rows.append(
                {
                    "condition": cond.name,
                    "descriptor": desc,
                    "num_queries": num_frames,
                    "num_tiles": len(engine.tiles),
                    "r_at_1": r1,
                    "r_at_5": r5,
                    "r_at_10": r10,
                    "recall": {"R@1": r1, "R@5": r5, "R@10": r10},
                    **serialized,
                    "coverage_accuracy_curve": _serialize_curve(curve),
                    "per_frame_errors_m": per_frame_errors_m,
                    "per_frame_success_25m": per_frame_success_25m,
                }
            )
            completed_steps += 1
            on_progress(min(0.99, completed_steps / total_steps))

    overall_metrics = evaluate_records(all_records, thresholds_m=success_thresholds_m)
    overall_curve = compute_coverage_accuracy_curve(
        all_records, success_threshold_m=curve_threshold_m
    )
    # The sweep answers with tile centres, so the nearest centre bounds what it can reach.
    centres = np.array([(t.x, t.y) for t in engine.tiles], dtype=np.float64)
    nearest_m = np.array([np.hypot(*(centres - xy).T).min() for xy in truth_xy])
    tile_limit = float(hit_radius_m)
    limits = {t for t in (*_CURVE_LIMITS_M, curve_threshold_m) if not math.isclose(t, tile_limit)}
    accuracy_curves = [
        {
            "limit_m": limit,
            "is_tile_limit": limit == tile_limit,
            "best_possible": float(np.mean(nearest_m <= limit)),
            "curve": _serialize_curve(
                compute_coverage_accuracy_curve(all_records, success_threshold_m=limit)
            ),
        }
        for limit in sorted({*limits, tile_limit})
    ]
    overall_serialized = _serialize_metrics(overall_metrics)
    mean_r1 = float(np.mean(agg_r1))
    mean_r5 = float(np.mean(agg_r5))
    mean_r10 = float(np.mean(agg_r10))

    return {
        "scene": engine.name,
        "num_frames": num_frames,
        "seed": seed,
        "hit_radius_m": float(hit_radius_m),
        "descriptors": list(descriptors),
        "conditions": [asdict(cond) for cond in conditions],
        "r_at_1": mean_r1,
        "r_at_5": mean_r5,
        "r_at_10": mean_r10,
        "recall": {"R@1": mean_r1, "R@5": mean_r5, "R@10": mean_r10},
        "success_rates": overall_serialized["success_rates"],
        "wilson_95": overall_serialized["wilson_95"],
        "coverage_rate": overall_serialized["coverage_rate"],
        "median_position_error_m": overall_serialized["median_position_error_m"],
        "mean_position_error_m": overall_serialized["mean_position_error_m"],
        "coverage_accuracy_curve": _serialize_curve(overall_curve),
        "accuracy_curves": accuracy_curves,
        "metrics": rows,
    }


class SweepJobManager:
    """Thread-safe background job runner for asynchronous GCS retrieval sweeps."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._threads: dict[str, threading.Thread] = {}

    def submit_custom(self, runner: SweepRunner) -> dict[str, Any]:
        """Queue an arbitrary sweep callable (used internally and for deterministic tests)."""
        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "progress": 0.0,
                "step": "",
                "result": None,
                "error": None,
            }

        def _update_progress(progress: float) -> None:
            clamped = float(np.clip(progress, 0.0, 1.0))
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None and job["status"] == "running":
                    job["progress"] = clamped

        def _update_step(step: str) -> None:
            with self._lock:
                self._jobs[job_id]["step"] = step

        def _worker() -> None:
            with self._lock:
                job = self._jobs[job_id]
                job["status"] = "running"
            try:
                with listen_to_steps(_update_step):
                    result = runner(_update_progress)
            except Exception as exc:  # pragma: no cover - verified by failure-mode test
                with self._lock:
                    job = self._jobs[job_id]
                    job["status"] = "failed"
                    job["error"] = str(exc)
            else:
                with self._lock:
                    job = self._jobs[job_id]
                    job["status"] = "completed"
                    job["progress"] = 1.0
                    job["result"] = _json_safe(result)

        thread = threading.Thread(target=_worker, name=f"gcs-sweep-{job_id}", daemon=True)
        with self._lock:
            self._threads[job_id] = thread
        thread.start()
        return {"job_id": job_id, "status": "queued"}

    def submit_sweep(
        self,
        engine: GCSSceneEngine,
        *,
        num_frames: int = 12,
        conditions: Sequence[Any] | None = None,
        descriptors: Sequence[str] | None = None,
        seed: int = 0,
        top_k: int = 10,
        confidence_threshold: float = 0.0,
        success_thresholds_m: Sequence[float] = DEFAULT_THRESHOLDS_M,
        curve_threshold_m: float = 25.0,
    ) -> dict[str, Any]:
        """Validate parameters and launch a background retrieval evaluation sweep."""
        if isinstance(num_frames, bool) or int(num_frames) < 1:
            raise ValueError(f"num_frames must be a positive integer, got {num_frames}")
        n_frames = int(num_frames)

        if isinstance(top_k, bool) or int(top_k) < 1:
            raise ValueError(f"top_k must be a positive integer, got {top_k}")
        k_val = int(top_k)

        if conditions is None:
            cond_tuple = tuple(
                _parse_condition(c, i) for i, c in enumerate(_DEFAULT_SWEEP_CONDITIONS)
            )
        else:
            if len(conditions) == 0:
                raise ValueError("conditions must be non-empty")
            cond_tuple = tuple(_parse_condition(c, i) for i, c in enumerate(conditions))

        if descriptors is None:
            desc_tuple = tuple(engine.map_metadata.descriptors)
        else:
            if len(descriptors) == 0:
                raise ValueError("descriptors must be non-empty")
            desc_tuple = tuple(str(d) for d in descriptors)
            unknown = [d for d in desc_tuple if d not in engine.tile_descriptors]
            if unknown:
                available = ", ".join(engine.tile_descriptors)
                raise ValueError(f"Unknown descriptor(s) {unknown}; available: {available}")

        thr_tuple = tuple(float(t) for t in success_thresholds_m)
        if not thr_tuple or any(t < 0.0 for t in thr_tuple):
            raise ValueError("success_thresholds_m must be non-empty and non-negative")

        def _runner(on_progress: ProgressCallback) -> dict[str, Any]:
            return _run_sweep_evaluation(
                engine,
                num_frames=n_frames,
                conditions=cond_tuple,
                descriptors=desc_tuple,
                seed=int(seed),
                top_k=k_val,
                confidence_threshold=float(confidence_threshold),
                success_thresholds_m=thr_tuple,
                curve_threshold_m=float(curve_threshold_m),
                on_progress=on_progress,
            )

        return self.submit_custom(_runner)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Return a snapshot of a job's status/progress/result, or ``None`` if unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return dict(job)

    def wait(self, job_id: str, timeout: float | None = None) -> dict[str, Any] | None:
        """Block until the background thread for ``job_id`` finishes and return its snapshot."""
        with self._lock:
            thread = self._threads.get(job_id)
        if thread is not None:
            thread.join(timeout=timeout)
        return self.get_job(job_id)


# ---------------------------------------------------------------------------
# Run comparison (paired McNemar, Wilcoxon, Holm-Bonferroni, TOST)
# ---------------------------------------------------------------------------


def _resolve_results_path(artifacts_dir: Path | None, run_ref: str) -> Path:
    """Safely resolve a saved ``results.json`` path inside ``artifacts_dir``."""
    if artifacts_dir is None:
        raise FileNotFoundError("No artifacts_dir configured to load saved experiment runs")
    if not run_ref or not isinstance(run_ref, str):
        raise ValueError("Run identifier must be a non-empty string")
    if Path(run_ref).is_absolute() or ".." in Path(run_ref).parts:
        raise ValueError(f"Invalid run reference (path traversal rejected): {run_ref!r}")

    base = artifacts_dir.resolve()
    candidate = (base / run_ref).resolve()
    if candidate != base and base not in candidate.parents:
        raise ValueError(f"Run reference escapes artifacts_dir: {run_ref!r}")

    results_file = candidate if candidate.suffix == ".json" else candidate / "results.json"
    if not results_file.is_file():
        raise FileNotFoundError(f"Saved run results not found: {run_ref!r}")
    return results_file


def _parse_threshold_from_metric(metric: str, default: float = 25.0) -> float:
    match = re.search(r"(\d+(?:\.\d+)?)\s*m\b", metric.lower())
    return float(match.group(1)) if match else default


def _pair_frame_errors(
    raw_a: Sequence[float | None],
    raw_b: Sequence[float | None],
    labels: list[str],
    threshold_m: float,
) -> tuple[list[int], list[float] | None, list[int], list[float] | None, list[str]]:
    """Return successes of all frames, and errors and labels of those that both runs localized."""
    success_a, success_b = (
        [int(v is not None and float(v) <= threshold_m) for v in raw] for raw in (raw_a, raw_b)
    )
    both = [
        (float(a), float(b), label)
        for a, b, label in zip(raw_a, raw_b, labels, strict=True)
        if a is not None and b is not None
    ]
    if not both:
        return success_a, None, success_b, None, labels
    errors_a, errors_b, both_labels = (list(column) for column in zip(*both, strict=True))
    return success_a, errors_a, success_b, errors_b, both_labels


def _extract_paired_from_payloads(
    payload_a: dict[str, Any],
    payload_b: dict[str, Any],
    metric: str,
) -> tuple[list[int] | None, list[float] | None, list[int] | None, list[float] | None, list[str]]:
    """Extract paired binary success and/or continuous arrays from two ``results.json`` dicts.

    A frame without a position (``None``) is a failure in the success arrays. The error arrays
    only hold frames that both runs localized, so they can be shorter.
    """
    # Recall is no function of the position errors, so it only uses the aggregate rows.
    uses_errors = not metric.startswith("r_at_")
    thr = _parse_threshold_from_metric(metric)
    # Prefer frame-level arrays when both artifacts expose them.
    if (
        uses_errors
        and isinstance(payload_a.get("per_frame_errors_m"), list)
        and isinstance(payload_b.get("per_frame_errors_m"), list)
        and len(payload_a["per_frame_errors_m"]) == len(payload_b["per_frame_errors_m"])
    ):
        raw_a, raw_b = payload_a["per_frame_errors_m"], payload_b["per_frame_errors_m"]
        if raw_a:
            labels = [f"frame_{i}" for i in range(len(raw_a))]
            return _pair_frame_errors(raw_a, raw_b, labels, thr)

    if (
        isinstance(payload_a.get("per_frame_success"), list)
        and isinstance(payload_b.get("per_frame_success"), list)
        and len(payload_a["per_frame_success"]) == len(payload_b["per_frame_success"])
    ):
        succ_a = [int(bool(x)) for x in payload_a["per_frame_success"]]
        succ_b = [int(bool(x)) for x in payload_b["per_frame_success"]]
        labels = [f"frame_{i}" for i in range(len(succ_a))]
        return succ_a, None, succ_b, None, labels

    # Otherwise align aggregate condition/descriptor rows from scripts/run_experiment.py.
    metrics_a = payload_a.get("metrics")
    metrics_b = payload_b.get("metrics")
    if not isinstance(metrics_a, list) or not isinstance(metrics_b, list):
        raise ValueError("Both saved runs must contain a 'metrics' list")

    map_a = {
        (str(row.get("condition", "")), str(row.get("descriptor", ""))): row
        for row in metrics_a
        if isinstance(row, dict)
    }
    map_b = {
        (str(row.get("condition", "")), str(row.get("descriptor", ""))): row
        for row in metrics_b
        if isinstance(row, dict)
    }
    shared_keys = sorted(set(map_a) & set(map_b))
    if not shared_keys:
        raise ValueError("Runs share no matching (condition, descriptor) metric rows")

    # If rows contain frame-level arrays (e.g., exported sweep JSON), pair those directly.
    all_have_frame_errors = uses_errors and all(
        isinstance(map_a[k].get("per_frame_errors_m"), list)
        and isinstance(map_b[k].get("per_frame_errors_m"), list)
        and len(map_a[k]["per_frame_errors_m"]) == len(map_b[k]["per_frame_errors_m"])
        for k in shared_keys
    )
    if all_have_frame_errors:
        all_a = [v for key in shared_keys for v in map_a[key]["per_frame_errors_m"]]
        all_b = [v for key in shared_keys for v in map_b[key]["per_frame_errors_m"]]
        if all_a:
            labels = [
                f"{key[0]}|{key[1]}|{i}"
                for key in shared_keys
                for i in range(len(map_a[key]["per_frame_errors_m"]))
            ]
            return _pair_frame_errors(all_a, all_b, labels, thr)

    # Fall back to paired aggregate metric values across shared (condition, descriptor) rows.
    vals_a: list[float] = []
    vals_b: list[float] = []
    aligned_labels: list[str] = []
    for key in shared_keys:
        ra, rb = map_a[key], map_b[key]
        if metric not in ra or metric not in rb:
            continue
        va, vb = ra[metric], rb[metric]
        if va is None or vb is None:
            continue
        vals_a.append(float(va))
        vals_b.append(float(vb))
        aligned_labels.append(f"{key[0]}|{key[1]}")

    if not vals_a:
        raise ValueError(f"Metric {metric!r} not found across shared rows of both runs")
    return None, vals_a, None, vals_b, aligned_labels


def compare_runs(
    *,
    run_a: str | None = None,
    run_b: str | None = None,
    metric: str = "r_at_1",
    artifacts_dir: Path | None = None,
    success_a: Sequence[bool | int] | None = None,
    success_b: Sequence[bool | int] | None = None,
    errors_a: Sequence[float] | None = None,
    errors_b: Sequence[float] | None = None,
    success_threshold_m: float | None = None,
    alpha: float = 0.05,
    tost_margin: float = 0.05,
) -> dict[str, Any]:
    """Compare two runs using paired McNemar, Wilcoxon, Holm-Bonferroni, and TOST tests."""
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must lie strictly in (0, 0.5), got {alpha}")
    if not (0.0 < tost_margin < 1.0):
        raise ValueError(f"tost_margin must lie strictly in (0, 1), got {tost_margin}")

    has_inline_success = success_a is not None or success_b is not None
    has_inline_errors = errors_a is not None or errors_b is not None
    note: str | None = None

    if has_inline_success or has_inline_errors:
        mode = "inline"
        if (success_a is None) != (success_b is None):
            raise ValueError("Both success_a and success_b must be provided together")
        if (errors_a is None) != (errors_b is None):
            raise ValueError("Both errors_a and errors_b must be provided together")

        err_a_list = [float(v) for v in errors_a] if errors_a is not None else None
        err_b_list = [float(v) for v in errors_b] if errors_b is not None else None
        succ_a_list = [int(bool(v)) for v in success_a] if success_a is not None else None
        succ_b_list = [int(bool(v)) for v in success_b] if success_b is not None else None

        if succ_a_list is None and err_a_list is not None and err_b_list is not None:
            thr = (
                float(success_threshold_m)
                if success_threshold_m is not None
                else _parse_threshold_from_metric(metric)
            )
            succ_a_list = [int(v <= thr) for v in err_a_list]
            succ_b_list = [int(v <= thr) for v in err_b_list]
        aligned_labels: list[str] = []
        label_a = run_a or "inline_a"
        label_b = run_b or "inline_b"
    else:
        mode = "artifacts"
        if not run_a or not run_b:
            raise ValueError(
                "Provide either run_a/run_b artifact names or inline success_a/errors_a arrays"
            )
        path_a = _resolve_results_path(artifacts_dir, run_a)
        path_b = _resolve_results_path(artifacts_dir, run_b)
        payload_a = json.loads(path_a.read_text(encoding="utf-8"))
        payload_b = json.loads(path_b.read_text(encoding="utf-8"))
        if not isinstance(payload_a, dict) or not isinstance(payload_b, dict):
            raise ValueError("Saved results.json files must contain JSON objects")

        succ_a_list, err_a_list, succ_b_list, err_b_list, aligned_labels = (
            _extract_paired_from_payloads(payload_a, payload_b, metric)
        )
        if succ_a_list is None:
            note = (
                "Aggregate results.json lacks frame-level binary outcomes; "
                "computed Wilcoxon signed-rank test across paired (condition, descriptor) rows."
            )
        label_a = run_a
        label_b = run_b

    mcnemar_res = None
    tost_res = None
    wilcoxon_res = None
    holm_labels: list[str] = []
    holm_pvals: list[float] = []

    if succ_a_list is not None and succ_b_list is not None:
        mcnemar_res = mcnemar_test(succ_a_list, succ_b_list, alpha=alpha)
        tost_res = tost_paired_proportions(
            succ_a_list, succ_b_list, margin=tost_margin, alpha=alpha
        )
        holm_labels.append("mcnemar_exact")
        holm_pvals.append(mcnemar_res.p_value_exact)
        holm_labels.append("tost")
        holm_pvals.append(tost_res.p_value)

    if err_a_list is not None and err_b_list is not None:
        wilcoxon_res = wilcoxon_signed_rank_test(err_a_list, err_b_list, alpha=alpha)
        holm_labels.append("wilcoxon")
        holm_pvals.append(wilcoxon_res.p_value)

    holm_res = holm_bonferroni(holm_pvals, alpha=alpha, labels=holm_labels) if holm_pvals else None

    if err_a_list is not None and err_b_list is not None:
        arr_a = np.asarray(err_a_list, dtype=np.float64)
        arr_b = np.asarray(err_b_list, dtype=np.float64)
        n_pairs = int(arr_a.size)
        summary: dict[str, Any] = {
            "n_pairs": n_pairs,
            "mean_a": float(np.mean(arr_a)),
            "mean_b": float(np.mean(arr_b)),
            "mean_diff": float(np.mean(arr_a - arr_b)),
            "aligned_keys": aligned_labels,
        }
    else:
        assert succ_a_list is not None
        assert succ_b_list is not None
        arr_a = np.asarray(succ_a_list, dtype=np.float64)
        arr_b = np.asarray(succ_b_list, dtype=np.float64)
        n_pairs = int(arr_a.size)
        summary = {
            "n_pairs": n_pairs,
            "mean_a": float(np.mean(arr_a)),
            "mean_b": float(np.mean(arr_b)),
            "mean_diff": float(np.mean(arr_a - arr_b)),
            "aligned_keys": aligned_labels,
        }

    return _json_safe(
        {
            "run_a": label_a,
            "run_b": label_b,
            "metric": metric,
            "mode": mode,
            "alpha": float(alpha),
            "tost_margin": float(tost_margin),
            "n_pairs": n_pairs,
            "n_frames": len(succ_a_list) if succ_a_list is not None else None,
            "mcnemar": asdict(mcnemar_res) if mcnemar_res is not None else None,
            "wilcoxon": asdict(wilcoxon_res) if wilcoxon_res is not None else None,
            "tost": asdict(tost_res) if tost_res is not None else None,
            "holm": asdict(holm_res) if holm_res is not None else None,
            "summary": summary,
            "note": note,
        }
    )


# ---------------------------------------------------------------------------
# YAML experiment config & CLI command export
# ---------------------------------------------------------------------------


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return slug or "gcs_export"


# Inspector settings with their value of "off", for the note on what an export leaves out.
_CONDITION_SETTINGS: tuple[tuple[str, str, float], ...] = (
    ("heading_error_deg", "heading error", 0.0),
    ("search_radius_m", "search radius", 0.0),
    ("noise_sigma", "image noise", 0.0),
    ("brightness_gain", "brightness", 1.0),
    ("pitch_deg", "pitch", 0.0),
    ("roll_deg", "roll", 0.0),
    ("defocus_blur_sigma", "defocus blur", 0.0),
    ("motion_blur_px", "motion blur", 0.0),
    ("speed_mps", "speed blur", 0.0),
)
_INSPECTOR_ONLY_SETTINGS: tuple[tuple[str, str, float | str], ...] = (
    ("altitude_error_m", "altitude error", 0.0),
    ("snr_db", "SNR", ""),
    ("packet_loss_prob", "packet loss", 0.0),
    ("frames_since_fix", "frames since fix", 0.0),
    ("confidence_threshold", "confidence threshold", 0.0),
    ("stage3_matcher", "Stage 3 matcher", "none"),
    ("stage4_pose", "Stage 4 pose", "none"),
)


def _export_notes(
    params: Mapping[str, Any], dataset: DatasetConfig, retrieval: RetrievalConfig
) -> list[str]:
    """Say what the exported experiment does differently from the page."""
    notes: list[str] = []
    if dataset.name == "custom_geotiff":
        notes.append("Experiments cannot load a custom GeoTIFF, so this config will not run.")
    if (
        "vlad" in retrieval.descriptors
        and dataset.split != "dev"
        and retrieval.vlad_model_path is None
    ):
        notes.append(
            "VLAD can only be fitted on the dev split, so this config will not run. "
            "Untick VLAD, or set retrieval.vlad_model_path to a VLAD model fitted on dev."
        )
    if dataset.name == "uav_visloc":
        if dataset.region_id is None:
            notes.append(
                "No region is chosen, so the experiment uses the first region of the split."
            )
        if params.get("query_frames") == "map_crops":
            notes.append("The experiment uses real UAV photos, not map crops.")
    settings: list[tuple[str, str, float | str]] = [*_INSPECTOR_ONLY_SETTINGS]
    if params.get("conditions") is not None:
        settings = [*_CONDITION_SETTINGS, *settings]
    unused = [label for name, label, off in settings if params.get(name) not in (None, "", off)]
    if unused:
        notes.append(
            "An experiment only runs the tile search with the conditions in the config. "
            f"These Inspector settings are left out: {', '.join(unused)}."
        )
    return notes


def export_experiment_config(params: dict[str, Any]) -> dict[str, Any]:
    """Convert UI parameters into a validated YAML config and local/Colab CLI commands."""
    if not isinstance(params, dict):
        raise ValueError("params must be a JSON object")

    raw_name = str(params.get("name") or "gcs_experiment").strip()
    slug = _slugify(raw_name)
    seed = int(params.get("seed", 0))

    # Dataset section (supports either nested dict or flat UI fields).
    ds_raw = params.get("dataset")
    if isinstance(ds_raw, dict):
        ds_name = str(ds_raw.get("name", "synthetic"))
        split = str(ds_raw.get("split", params.get("split", "dev")))
        map_path = ds_raw.get("map_path")
        map_size = int(ds_raw.get("map_size", 2000))
        resolution_m = float(ds_raw.get("resolution_m", 0.5))
        altitude_m = float(ds_raw.get("altitude_m", 80.0))
        fov_deg = float(ds_raw.get("fov_deg", 70.0))
        num_frames = int(ds_raw.get("num_frames", 40))
        frame_size = int(ds_raw.get("frame_size", 224))
        tile_overlap = float(ds_raw.get("tile_overlap", 0.5))
        area = parse_area(ds_raw.get("area"))
        region_id = ds_raw.get("region_id")
    else:
        ds_name = str(ds_raw or params.get("source") or "synthetic")
        split = str(params.get("split", "dev"))
        map_path = params.get("map_path")
        map_size = int(params.get("map_size", 2000))
        resolution_m = float(params.get("resolution_m", 0.5))
        altitude_m = float(params.get("altitude_m", 80.0))
        fov_deg = float(params.get("fov_deg", 70.0))
        num_frames = int(params.get("num_frames", 40))
        frame_size = int(params.get("frame_size", 224))
        tile_overlap = float(params.get("tile_overlap", 0.5))
        area = parse_area(params.get("area"))
        region_id = params.get("region_id")

    if split not in VALID_SPLITS:
        raise ValueError(f"dataset.split must be one of {VALID_SPLITS}, got {split!r}")

    dataset = DatasetConfig(
        name=ds_name,
        split=split,
        map_path=str(map_path) if map_path is not None and map_path != "" else None,
        map_size=map_size,
        resolution_m=resolution_m,
        altitude_m=altitude_m,
        fov_deg=fov_deg,
        num_frames=num_frames,
        frame_size=frame_size,
        tile_overlap=tile_overlap,
        area=area,
        region_id=str(region_id) if region_id not in (None, "") else None,
    )

    # Retrieval section.
    ret_raw = params.get("retrieval")
    if isinstance(ret_raw, dict):
        raw_descs = ret_raw.get("descriptors", params.get("descriptors", ["cls", "gem"]))
        model_name = str(ret_raw.get("model_name") or params.get("model_name") or "dinov2_vits14")
        image_size = int(ret_raw.get("image_size") or params.get("image_size") or 224)
        batch_size = int(ret_raw.get("batch_size") or params.get("batch_size") or 16)
        vlad_clusters = int(ret_raw.get("vlad_clusters") or 32)
        vlad_dim = int(ret_raw.get("vlad_dim") or 256)
        vlad_model_path = ret_raw.get("vlad_model_path")
    else:
        raw_descs = params.get("descriptors")
        if raw_descs is None:
            single_desc = params.get("descriptor")
            raw_descs = [str(single_desc)] if single_desc else ["cls", "gem"]
        model_name = str(params.get("model_name", "dinov2_vits14"))
        image_size = int(params.get("image_size", 224))
        batch_size = int(params.get("batch_size", 16))
        vlad_clusters = int(params.get("vlad_clusters", 32))
        vlad_dim = int(params.get("vlad_dim", 256))
        vlad_model_path = params.get("vlad_model_path")

    descriptors: tuple[str, ...]
    if isinstance(raw_descs, str):
        descriptors = (raw_descs,)
    elif isinstance(raw_descs, (list, tuple)) and len(raw_descs) > 0:
        descriptors = tuple(str(d) for d in raw_descs)
    else:
        raise ValueError("descriptors must be a non-empty list of descriptor names")

    retrieval = RetrievalConfig(
        model_name=model_name,
        image_size=image_size,
        batch_size=batch_size,
        descriptors=descriptors,
        vlad_clusters=vlad_clusters,
        vlad_dim=vlad_dim,
        vlad_model_path=(
            str(vlad_model_path) if vlad_model_path is not None and vlad_model_path != "" else None
        ),
    )

    # Conditions section (either explicit list or synthesized from active UI sliders).
    conds_raw = params.get("conditions")
    if conds_raw is not None:
        if not isinstance(conds_raw, list) or not conds_raw:
            raise ValueError("conditions must be a non-empty list")
        conditions = tuple(_parse_condition(c, i) for i, c in enumerate(conds_raw))
    else:
        single_cond = _parse_condition(
            {
                "name": str(params.get("condition_name") or "ui_condition"),
                "heading_error_deg": params.get("heading_error_deg", 0.0),
                "search_radius_m": params.get("search_radius_m"),
                "noise_sigma": params.get("noise_sigma", 0.0),
                "brightness_gain": params.get("brightness_gain", 1.0),
                "pitch_deg": params.get("pitch_deg", 0.0),
                "roll_deg": params.get("roll_deg", 0.0),
                "defocus_blur_sigma": params.get("defocus_blur_sigma", 0.0),
                "motion_blur_px": params.get("motion_blur_px", 0.0),
                "motion_blur_angle_deg": params.get("motion_blur_angle_deg", 0.0),
                "speed_mps": params.get("speed_mps", 0.0),
                "exposure_s": params.get("exposure_s", 0.0),
            },
            0,
        )
        conditions = (single_cond,)

    cfg = ExperimentConfig(
        name=raw_name,
        seed=seed,
        dataset=dataset,
        retrieval=retrieval,
        conditions=conditions,
    )
    yaml_text = yaml.safe_dump(config_to_dict(cfg), sort_keys=False)
    config_path = f"configs/{slug}.yaml"
    run_name = params.get("run_name")
    run_name_flag = f" --run-name {_slugify(str(run_name))}" if run_name else ""
    local_command = f"uv run python scripts/run_experiment.py --config {config_path}{run_name_flag}"
    colab_command = f"python scripts/colab_run.py --config {config_path}{run_name_flag}"
    return {
        "name": cfg.name,
        "config_path": config_path,
        "yaml": yaml_text,
        "colab_command": colab_command,
        "local_command": local_command,
        "notes": _export_notes(params, dataset, retrieval),
    }
