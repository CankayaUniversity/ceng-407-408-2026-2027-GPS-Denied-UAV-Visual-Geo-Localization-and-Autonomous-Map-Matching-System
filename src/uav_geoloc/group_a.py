"""Group A experiment: several method variants on the same frames, and their paired statistics.

Every variant differs from one reference variant. The metrics, tests and success threshold follow
issue #55 and are fixed in the config before any result is looked at.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from uav_geoloc.baselines.runner import run_baseline_experiment
from uav_geoloc.config import load_experiment_config
from uav_geoloc.data import DEFAULT_SPLITS
from uav_geoloc.evaluation import (
    DEFAULT_THRESHOLDS_M,
    FrameEvaluationRecord,
    LocalizationMetrics,
    evaluate_records,
    evaluate_stratified,
    fit_mixed_effects_logistic,
    flight_bootstrap_ci,
    holm_bonferroni,
    mcnemar_test,
    tost_paired_proportions,
    wilcoxon_signed_rank_test,
)

ANALYSIS_SCHEMA = "group_a_analysis/2"
_ANALYSIS_KEYS = {
    "success_threshold_m",
    "alpha",
    "tost_margin",
    "altitude_bins_m",
    "n_boot",
    "dense_variant",
}
_REGION_KEYS = {"frame_stride", "num_frames"}


@dataclass(frozen=True)
class GroupARun:
    """One variant on one region. ``region`` is ``None`` for datasets without regions."""

    variant: str
    region: str | None

    @property
    def folder(self) -> str:
        return self.variant if self.region is None else f"{self.variant}_{self.region}"


@dataclass(frozen=True)
class GroupAConfig:
    """Parsed experiment file. ``raw`` is kept to write the config of every single run."""

    name: str
    raw: dict[str, Any]
    reference: str
    variants: dict[str, dict[str, Any]]
    regions: dict[str | None, dict[str, Any]]  # region -> dataset settings that differ
    analysis: dict[str, Any]

    def runs(self) -> list[GroupARun]:
        return [GroupARun(v, r) for v in self.variants for r in self.regions]


def load_group_a_config(path: Path) -> GroupAConfig:
    """Load and check an experiment file. The ``test`` split is always refused."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    split = raw.get("dataset", {}).get("split")
    if split not in DEFAULT_SPLITS:
        raise ValueError(f"Group A runs on {' or '.join(DEFAULT_SPLITS)} only, got {split!r}")
    variants = raw.get("variants")
    if not isinstance(variants, dict) or not all(
        isinstance(v, dict) and "id" in v for v in variants.values()
    ):
        raise ValueError("'variants' must map names to baselines with an 'id'")
    if raw.get("reference") not in variants:
        raise ValueError(f"'reference' must be one of the variants: {', '.join(variants)}")
    analysis = raw.get("analysis") or {}
    if set(analysis) != _ANALYSIS_KEYS:
        raise ValueError(f"'analysis' needs exactly these settings: {sorted(_ANALYSIS_KEYS)}")
    if analysis["dense_variant"] is not None and analysis["dense_variant"] not in variants:
        raise ValueError(f"Unknown analysis.dense_variant {analysis['dense_variant']!r}")
    if analysis["success_threshold_m"] not in DEFAULT_THRESHOLDS_M:
        raise ValueError(f"analysis.success_threshold_m must be one of {DEFAULT_THRESHOLDS_M}")
    regions: dict[str | None, dict[str, Any]] = {}
    for region, changes in (raw.get("regions") or {}).items():
        if unknown := set(changes or {}) - _REGION_KEYS:
            raise ValueError(f"Region {region!r} cannot change {sorted(unknown)}")
        regions[str(region)] = dict(changes or {})
    return GroupAConfig(
        name=str(raw["name"]),
        raw=raw,
        reference=str(raw["reference"]),
        variants=variants,
        regions=regions or {None: {}},
        analysis=analysis,
    )


def _expand(value: Any, artifacts_dir: Path) -> Any:
    """Replace ``${artifacts}`` in option values, e.g. for a fitted VLAD vocabulary."""
    if isinstance(value, str):
        return value.replace("${artifacts}", artifacts_dir.as_posix())
    if isinstance(value, dict):
        return {k: _expand(v, artifacts_dir) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, artifacts_dir) for v in value]
    return value


def write_run_config(cfg: GroupAConfig, run: GroupARun, artifacts_dir: Path, folder: Path) -> Path:
    """Write the config of a single run, in the format of ``scripts/run_baseline.py``."""
    dataset = dict(cfg.raw["dataset"])
    if run.region is not None:
        dataset.update(cfg.regions[run.region], region_id=run.region)
    document = {
        "name": f"{cfg.name}-{run.folder}",
        "seed": cfg.raw.get("seed", 0),
        "dataset": dataset,
        "baseline": _expand(cfg.variants[run.variant], artifacts_dir),
        "conditions": cfg.raw["conditions"],
    }
    path = folder / "configs" / f"{run.folder}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    load_experiment_config(path)  # fail before any run if the file is wrong
    return path


def run_group_a(
    cfg: GroupAConfig,
    *,
    data_dir: Path,
    artifacts_dir: Path,
    run_name: str | None = None,
    variants: Sequence[str] = (),
    on_start: Callable[[GroupARun], None] | None = None,
) -> Path:
    """Run the variants (default: all) on every region. Finished frames are never repeated."""
    if unknown := set(variants) - set(cfg.variants):
        raise ValueError(f"Unknown variants: {', '.join(sorted(unknown))}")
    folder = artifacts_dir / (run_name or cfg.name)
    chosen = [r for r in cfg.runs() if not variants or r.variant in variants]
    paths = [write_run_config(cfg, run, artifacts_dir, folder) for run in chosen]
    for run, path in zip(chosen, paths, strict=True):
        if on_start is not None:
            on_start(run)
        run_baseline_experiment(path, data_dir=data_dir, artifacts_dir=folder, run_name=run.folder)
    return folder


# ---------- analysis ----------


def _load_records(
    cfg: GroupAConfig, folder: Path
) -> tuple[dict[str, list[FrameEvaluationRecord]], list[dict[str, Any]]]:
    missing = [r.folder for r in cfg.runs() if not (folder / r.folder / "results.json").is_file()]
    if missing:
        raise FileNotFoundError(f"These runs are not finished: {', '.join(missing)}")
    known = set(FrameEvaluationRecord.__dataclass_fields__)
    records: dict[str, list[FrameEvaluationRecord]] = {v: [] for v in cfg.variants}
    sources = []
    for run in cfg.runs():
        doc = json.loads((folder / run.folder / "results.json").read_text(encoding="utf-8"))
        for raw in doc["records"]:
            record = FrameEvaluationRecord(**{k: v for k, v in raw.items() if k in known})
            # Frame ids count from zero in every region.
            records[run.variant].append(
                replace(record, frame_id=f"{record.flight_id}/{record.frame_id}")
            )
        sources.append(
            {
                "run": run.folder,
                "commit_hash": doc["commit_hash"],
                "scene": doc["scene"],
                "environments": doc["environments"],
            }
        )
    return records, sources


def _success(record: FrameEvaluationRecord, threshold_m: float) -> bool:
    return record.position_error_m is not None and record.position_error_m <= threshold_m


def _pairs(
    first: Sequence[FrameEvaluationRecord], second: Sequence[FrameEvaluationRecord]
) -> list[tuple[FrameEvaluationRecord, FrameEvaluationRecord]]:
    by_key = {(r.condition, r.frame_id): r for r in second}
    if len(by_key) != len(first) or any((r.condition, r.frame_id) not in by_key for r in first):
        raise ValueError("The variants were not run on the same frames")
    pairs = [(r, by_key[r.condition, r.frame_id]) for r in first]
    if any((a.truth_x, a.truth_y) != (b.truth_x, b.truth_y) for a, b in pairs):
        raise ValueError("The variants have different ground truth for the same frame")
    return pairs


def _metrics(metrics: LocalizationMetrics) -> dict[str, Any]:
    return {
        "frames": metrics.total_frames,
        "coverage": metrics.coverage_rate,
        "success": {f"{k:g}": v for k, v in metrics.success_rates.items()},
        "wilson_95": {f"{k:g}": [v.lower, v.upper] for k, v in metrics.success_wilson_cis.items()},
        "median_error_m": metrics.median_position_error_m,
        "mean_error_m": metrics.mean_position_error_m,
        "median_heading_error_deg": metrics.median_heading_error_deg,
        "median_relative_altitude_error_pct": metrics.median_relative_altitude_error_pct,
        "error_radius_coverage_90": metrics.error_radius_coverage_90,
        "mean_runtime_s": metrics.mean_runtime_s,
    }


def equivalence_p_value(
    hits_a: Sequence[bool], hits_b: Sequence[bool], p_tost: float, margin: float
) -> float:
    """Return the TOST p-value, or an exact one if the outcomes are identical in all pairs.

    Without a differing pair the standard error is zero, and TOST gives p = 0 however few frames
    there are. If the success rates differed by ``margin``, at least that share of pairs would
    differ, so ``n`` pairs without a difference have probability ``(1 - margin) ** n`` at most.
    """
    if list(hits_a) == list(hits_b):
        return float((1.0 - margin) ** len(hits_a))
    return p_tost


def sensitivity_design(
    records: Sequence[FrameEvaluationRecord], conditions: Mapping[str, Mapping[str, Any]]
) -> tuple[np.ndarray, list[str], list[str]]:
    """Return the predictors of hypothesis H2, their names and notes on what was left out.

    Predictors: heading error per 10 degrees, log2 of the search radius relative to 250 m, whether
    the full map was searched, altitude per 100 m, and the terrain. Constant ones are left out.
    Terrain is a property of the flight, so it needs more flights than terrain types.
    """
    settings = [conditions[str(r.condition)] for r in records]
    radii = [s.get("search_radius_m") for s in settings]
    columns: dict[str, list[float]] = {
        "heading_error_per_10deg": [abs(s.get("heading_error_deg", 0.0)) / 10.0 for s in settings],
        "log2_radius_over_250m": [math.log2(r / 250.0) if r is not None else 0.0 for r in radii],
        "full_map": [float(r is None) for r in radii],
        "altitude_per_100m": [r.truth_altitude_m / 100.0 for r in records],
    }
    notes = []
    terrains = sorted({str(r.terrain) for r in records})
    flights = {r.flight_id for r in records}
    if len(terrains) > 1:
        if len(flights) > len(terrains):
            for terrain in terrains[1:]:
                columns[f"terrain_{terrain}_vs_{terrains[0]}"] = [
                    float(r.terrain == terrain) for r in records
                ]
        else:
            notes.append(
                f"terrain left out: {len(flights)} flights with {len(terrains)} terrain types "
                "cannot separate terrain from the flight"
            )
    names = [name for name, values in columns.items() if len(set(values)) > 1]
    notes += [f"{name} left out: constant" for name in columns if name not in names]
    return np.array([columns[n] for n in names]).T.reshape(len(records), -1), names, notes


def _sensitivity(
    records: Sequence[FrameEvaluationRecord],
    conditions: Mapping[str, Mapping[str, Any]],
    threshold_m: float,
) -> dict[str, Any]:
    x, names, notes = sensitivity_design(records, conditions)
    y = [_success(r, threshold_m) for r in records]
    groups = [r.flight_id for r in records]
    if len(set(groups)) < 2:
        return {"skipped": "needs at least two flights", "notes": notes}
    if len(set(y)) < 2:
        return {"skipped": "every frame has the same outcome", "notes": notes}
    if not names:
        return {"skipped": "no predictor varies", "notes": notes}
    return {**asdict(fit_mixed_effects_logistic(y, x, groups, feature_names=names)), "notes": notes}


def analyse_group_a(cfg: GroupAConfig, folder: Path) -> dict[str, Any]:
    """Compute all metrics and tests of the experiment and write ``analysis.json``.

    Holm correction covers every test of the experiment. A frame without a position counts as a
    failure. The error test uses the frames that both variants localized.
    """
    records, sources = _load_records(cfg, folder)
    settings = cfg.analysis
    threshold, alpha = float(settings["success_threshold_m"]), float(settings["alpha"])
    seed = int(cfg.raw.get("seed", 0))
    conditions = {str(c["name"]): c for c in cfg.raw["conditions"]}

    def success_rate(chosen: list[FrameEvaluationRecord]) -> float:
        return sum(_success(r, threshold) for r in chosen) / len(chosen)

    summary: dict[str, Any] = {}
    for variant, all_records in records.items():
        per_condition = {}
        for name in conditions:
            chosen = [r for r in all_records if r.condition == name]
            entry = _metrics(evaluate_records(chosen))
            boot = flight_bootstrap_ci(
                chosen, success_rate, n_boot=int(settings["n_boot"]), seed=seed
            )
            entry["flight_bootstrap_95"] = [boot.lower, boot.upper]
            entry["flights"] = len({r.flight_id for r in chosen})
            # Per condition, so that a stratum counts each frame once.
            entry["terrain"] = {k: _metrics(v) for k, v in evaluate_stratified(chosen).items()}
            entry["altitude"] = {
                k: _metrics(v)
                for k, v in evaluate_stratified(
                    chosen, group_by="altitude", altitude_bins=settings["altitude_bins_m"]
                ).items()
            }
            per_condition[name] = entry
        summary[variant] = {"conditions": per_condition}

    tests: list[dict[str, Any]] = []

    def add(kind: str, variant: str, condition: str, p_value: float, detail: Any) -> None:
        tests.append(
            {
                "test": kind,
                "variant": variant,
                "condition": condition,
                "p_value": p_value,
                "detail": asdict(detail),
            }
        )

    for variant in cfg.variants:
        if variant == cfg.reference:
            continue
        pairs = _pairs(records[cfg.reference], records[variant])
        for name in conditions:
            chosen_pairs = [(a, b) for a, b in pairs if a.condition == name]
            hits_a = [_success(a, threshold) for a, _ in chosen_pairs]
            hits_b = [_success(b, threshold) for _, b in chosen_pairs]
            mcnemar = mcnemar_test(hits_a, hits_b, alpha=alpha)
            add("mcnemar", variant, name, mcnemar.p_value_exact, mcnemar)
            errors = [
                (a.position_error_m, b.position_error_m)
                for a, b in chosen_pairs
                if a.position_error_m is not None and b.position_error_m is not None
            ]
            if errors:
                error_test = wilcoxon_signed_rank_test(
                    [e[0] for e in errors], [e[1] for e in errors], alpha=alpha
                )
                add("wilcoxon_error", variant, name, error_test.p_value, error_test)
            if variant == settings["dense_variant"]:  # H1: as accurate, but faster
                tost = tost_paired_proportions(
                    hits_a, hits_b, margin=float(settings["tost_margin"]), alpha=alpha
                )
                p_tost = equivalence_p_value(hits_a, hits_b, tost.p_value, tost.margin)
                add("tost_success", variant, name, p_tost, tost)
                runtime = wilcoxon_signed_rank_test(
                    [a.runtime_s for a, _ in chosen_pairs],
                    [b.runtime_s for _, b in chosen_pairs],
                    alpha=alpha,
                )
                add("wilcoxon_runtime", variant, name, runtime.p_value, runtime)
    if tests:
        holm = holm_bonferroni([t["p_value"] for t in tests], alpha=alpha)
        for test, adjusted, rejected in zip(
            tests, holm.adjusted_p_values, holm.rejected, strict=True
        ):
            test["p_holm"], test["significant"] = float(adjusted), bool(rejected)

    commits = sorted({s["commit_hash"] for s in sources})
    environments = {
        json.dumps({k: v for k, v in e.items() if k != "num_frames"}, sort_keys=True)
        for s in sources
        for e in s["environments"]
    }
    warnings = []
    if len(commits) > 1:
        warnings.append(f"The runs used {len(commits)} different code versions.")
    if len(environments) > 1:
        warnings.append("The runs used different hardware or software; do not compare runtimes.")
    for source in sources:
        if source["scene"].get("frames_missing"):
            warnings.append(
                f"{source['run']}: {source['scene']['frames_missing']} frames are missing."
            )
    num_flights = len({r.flight_id for r in records[cfg.reference]})
    if num_flights < 5:
        warnings.append(
            f"Only {num_flights} flight(s): intervals and tests that rely on differences between "
            "flights are not reliable."
        )

    result = _finite(
        {
            "schema": ANALYSIS_SCHEMA,
            "experiment": cfg.name,
            "split": cfg.raw["dataset"]["split"],
            "seed": seed,
            "reference": cfg.reference,
            "settings": settings,
            "commit_hashes": commits,
            "warnings": warnings,
            "variants": summary,
            "tests": tests,
            "sensitivity": _sensitivity(records[cfg.reference], conditions, threshold),
            "sources": sources,
        }
    )
    (folder / "analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (folder / "analysis.md").write_text(format_report(result), encoding="utf-8")
    assert isinstance(result, dict)
    return result


def _finite(value: Any) -> Any:
    """Replace NaN and infinity, which JSON does not have, and NumPy scalars."""
    if isinstance(value, dict):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def format_report(result: Mapping[str, Any]) -> str:
    """Return the result tables as Markdown, for a pull request."""

    def num(value: float | None, digits: int = 2) -> str:
        return "-" if value is None else f"{value:.{digits}f}"

    threshold = f"{result['settings']['success_threshold_m']:g}"
    lines = [
        f"# {result['experiment']}",
        "",
        f"Split `{result['split']}`, seed {result['seed']}, reference `{result['reference']}`, "
        f"commit {', '.join(c[:14] for c in result['commit_hashes'])}.",
        "",
        *(f"- **Warning:** {w}" for w in result["warnings"]),
        "",
        f"| Variant | Condition | Frames | Localized | <=5 m | <={threshold} m | 95% CI (Wilson) "
        "| 95% CI (flights) | Median error m | s/frame |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for variant, entry in result["variants"].items():
        for condition, m in entry["conditions"].items():
            wilson, flights = m["wilson_95"][threshold], m["flight_bootstrap_95"]
            lines.append(
                f"| {variant} | {condition} | {m['frames']} | {m['coverage']:.0%} "
                f"| {m['success']['5']:.0%} | {m['success'][threshold]:.0%} "
                f"| {wilson[0]:.0%} to {wilson[1]:.0%} | {flights[0]:.0%} to {flights[1]:.0%} "
                f"| {num(m['median_error_m'])} | {num(m['mean_runtime_s'])} |"
            )
    lines += [
        "",
        f"Tests against `{result['reference']}`, Holm-corrected over all {len(result['tests'])}:",
        "",
        "| Variant | Condition | Test | p | p (Holm) | Significant |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {t['variant']} | {t['condition']} | {t['test']} | {num(t['p_value'], 4)} "
        f"| {num(t['p_holm'], 4)} | {'yes' if t['significant'] else 'no'} |"
        for t in result["tests"]
    ]
    model = result["sensitivity"]
    lines += ["", "Sensitivity of the reference (H2), mixed-effects logistic regression:", ""]
    if "skipped" in model:
        lines.append(f"Not fitted: {model['skipped']}.")
    else:
        lines += ["| Predictor | Coefficient | Std. error | p |", "|---|---|---|---|"]
        lines += [
            f"| {name} | {num(b, 3)} | {num(se, 3)} | {num(p, 4)} |"
            for name, b, se, p in zip(
                model["feature_names"],
                model["coefficients"],
                model["std_errors"],
                model["p_values"],
                strict=True,
            )
        ]
        if not model["converged"]:
            lines += ["", "**Warning:** the model did not converge."]
    lines += [f"- {note}" for note in model["notes"]]
    return "\n".join(lines) + "\n"
