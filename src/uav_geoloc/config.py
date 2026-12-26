"""Experiment configuration loading and .env runtime path resolution."""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from uav_geoloc.perturbations import validate_tilt_angle

VALID_SPLITS = ("dev", "val", "test")
VALID_PRECISIONS = ("fp32", "bf16", "fp16")


@dataclass(frozen=True)
class RuntimePaths:
    """Resolved local or Colab paths, plus optional private Drive and Colab settings."""

    data_dir: Path
    artifacts_dir: Path
    cache_dir: Path | None = None
    map_cache_dir: Path | None = None
    drive_folder_id: str | None = None
    colab_backend_url: str | None = None
    colab_token: str | None = field(default=None, repr=False)  # secret: keep out of logs


def resolve_paths(env_file: Path | None = None) -> RuntimePaths:
    """Resolve runtime paths and private Drive/Colab settings from env vars or a .env file.

    Existing environment variables always take precedence over values in ``env_file``.
    """
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(override=False)

    data_dir = Path(os.environ.get("UAV_GEOLOC_DATA_DIR", "data"))
    artifacts_dir = Path(os.environ.get("UAV_GEOLOC_ARTIFACTS_DIR", "artifacts"))
    cache_raw = os.environ.get("UAV_GEOLOC_CACHE_DIR")
    cache_dir = Path(cache_raw) if cache_raw else None
    map_cache_raw = os.environ.get("UAV_GEOLOC_MAP_CACHE_DIR")
    return RuntimePaths(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        cache_dir=cache_dir,
        map_cache_dir=Path(map_cache_raw) if map_cache_raw else None,
        drive_folder_id=os.environ.get("UAV_GEOLOC_DRIVE_FOLDER_ID") or None,
        colab_backend_url=os.environ.get("UAV_GEOLOC_COLAB_BACKEND_URL") or None,
        colab_token=os.environ.get("UAV_GEOLOC_COLAB_TOKEN") or None,
    )


@dataclass(frozen=True)
class ConditionConfig:
    """Query perturbation and search-radius condition for retrieval evaluation."""

    name: str
    heading_error_deg: float = 0.0
    search_radius_m: float | None = None
    noise_sigma: float = 0.0
    brightness_gain: float = 1.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    defocus_blur_sigma: float = 0.0
    motion_blur_px: float = 0.0
    motion_blur_angle_deg: float = 0.0
    speed_mps: float = 0.0
    exposure_s: float = 0.0

    def __post_init__(self) -> None:
        validate_tilt_angle(self.pitch_deg, "pitch_deg")
        validate_tilt_angle(self.roll_deg, "roll_deg")
        for field_name in (
            "defocus_blur_sigma",
            "motion_blur_px",
            "speed_mps",
            "exposure_s",
        ):
            val = float(getattr(self, field_name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"{field_name} must be finite and non-negative, got {getattr(self, field_name)}"
                )
        angle = float(self.motion_blur_angle_deg)
        if not math.isfinite(angle):
            raise ValueError(
                f"motion_blur_angle_deg must be finite, got {self.motion_blur_angle_deg}"
            )
        has_px = self.motion_blur_px > 0.0
        has_speed = self.speed_mps > 0.0
        has_exposure = self.exposure_s > 0.0
        if has_px and (has_speed or has_exposure):
            raise ValueError("Specify either motion_blur_px or (speed_mps, exposure_s), not both")
        if has_speed != has_exposure:
            raise ValueError(
                "Both speed_mps and exposure_s must be positive for physical motion blur"
            )


@dataclass(frozen=True)
class AreaConfig:
    """A SWISSIMAGE area to pull: an ``id`` from the area manifest, or a position."""

    id: str | None = None
    lat: float | None = None
    lon: float | None = None
    size_m: float | None = None
    map_year: int | None = None
    query_year: int | None = None


def parse_area(raw: Any) -> AreaConfig | None:
    """Parse an optional ``area`` mapping; empty values count as not given."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("'area' must be a mapping")
    given = {str(k): v for k, v in raw.items() if v is not None and v != ""}
    unknown = set(given) - {f.name for f in fields(AreaConfig)}
    if unknown:
        raise ValueError(f"Unknown area fields: {sorted(unknown)}")
    if not given:
        return None

    def number(key: str) -> float | None:
        return float(given[key]) if key in given else None

    def year(key: str) -> int | None:
        return int(given[key]) if key in given else None

    return AreaConfig(
        id=str(given["id"]) if "id" in given else None,
        lat=number("lat"),
        lon=number("lon"),
        size_m=number("size_m"),
        map_year=year("map_year"),
        query_year=year("query_year"),
    )


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset selection and camera/tiling parameters."""

    name: str
    split: str = "dev"
    map_path: str | None = None
    map_size: int = 2000
    resolution_m: float = 0.5
    altitude_m: float = 80.0
    fov_deg: float = 70.0
    num_frames: int = 40
    frame_size: int = 224
    tile_overlap: float = 0.5
    area: AreaConfig | None = None
    allow_missing_frames: bool = False  # use flights whose images are not all present
    region_id: str | None = None  # default: first region of the split
    frame_stride: int = 1  # take every n-th frame of a flight


@dataclass(frozen=True)
class RetrievalConfig:
    """Feature extractor and descriptor settings."""

    model_name: str = "dinov2_vits14"
    image_size: int = 224
    batch_size: int = 16
    descriptors: tuple[str, ...] = ("cls", "gem")
    precision: str = "fp32"
    vlad_clusters: int = 32
    vlad_dim: int = 256
    vlad_model_path: str | None = None

    def __post_init__(self) -> None:
        if self.precision not in VALID_PRECISIONS:
            raise ValueError(
                f"retrieval.precision must be one of {VALID_PRECISIONS}, got {self.precision!r}"
            )


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level reproducible experiment configuration."""

    name: str
    seed: int
    dataset: DatasetConfig
    retrieval: RetrievalConfig
    conditions: tuple[ConditionConfig, ...]


def load_experiment_config(path: Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file."""
    if not path.is_file():
        raise FileNotFoundError(f"Experiment config not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Experiment config must be a YAML mapping: {path}")

    ds_raw = raw.get("dataset")
    if not isinstance(ds_raw, dict) or "name" not in ds_raw:
        raise ValueError("Config must include a 'dataset' mapping with a 'name' field")

    split = str(ds_raw.get("split", "dev"))
    if split not in VALID_SPLITS:
        raise ValueError(f"dataset.split must be one of {VALID_SPLITS}, got {split!r}")

    allow_missing = ds_raw.get("allow_missing_frames", False)
    if not isinstance(allow_missing, bool):
        raise ValueError(f"dataset.allow_missing_frames must be true or false: {allow_missing!r}")

    frame_stride = int(ds_raw.get("frame_stride", 1))
    if frame_stride < 1:
        raise ValueError(f"dataset.frame_stride must be at least 1, got {frame_stride}")

    dataset = DatasetConfig(
        name=str(ds_raw["name"]),
        split=split,
        map_path=str(ds_raw["map_path"]) if ds_raw.get("map_path") is not None else None,
        map_size=int(ds_raw.get("map_size", 2000)),
        resolution_m=float(ds_raw.get("resolution_m", 0.5)),
        altitude_m=float(ds_raw.get("altitude_m", 80.0)),
        fov_deg=float(ds_raw.get("fov_deg", 70.0)),
        num_frames=int(ds_raw.get("num_frames", 40)),
        frame_size=int(ds_raw.get("frame_size", 224)),
        tile_overlap=float(ds_raw.get("tile_overlap", 0.5)),
        area=parse_area(ds_raw.get("area")),
        allow_missing_frames=allow_missing,
        region_id=str(ds_raw["region_id"]) if ds_raw.get("region_id") is not None else None,
        frame_stride=frame_stride,
    )

    ret_raw = raw.get("retrieval", {})
    if not isinstance(ret_raw, dict):
        raise ValueError("Config 'retrieval' section must be a mapping")
    descriptors = tuple(str(d) for d in ret_raw.get("descriptors", ("cls", "gem")))
    vlad_model_raw = ret_raw.get("vlad_model_path")
    retrieval = RetrievalConfig(
        model_name=str(ret_raw.get("model_name", "dinov2_vits14")),
        image_size=int(ret_raw.get("image_size", 224)),
        batch_size=int(ret_raw.get("batch_size", 16)),
        descriptors=descriptors,
        precision=str(ret_raw.get("precision", "fp32")),
        vlad_clusters=int(ret_raw.get("vlad_clusters", 32)),
        vlad_dim=int(ret_raw.get("vlad_dim", 256)),
        vlad_model_path=str(vlad_model_raw) if vlad_model_raw is not None else None,
    )

    conds_raw = raw.get("conditions", [{"name": "ideal"}])
    if not isinstance(conds_raw, list) or not conds_raw:
        raise ValueError("Config 'conditions' must be a non-empty list")
    conditions = tuple(
        ConditionConfig(
            name=str(c["name"]),
            heading_error_deg=float(c.get("heading_error_deg", 0.0)),
            search_radius_m=(
                float(c["search_radius_m"]) if c.get("search_radius_m") is not None else None
            ),
            noise_sigma=float(c.get("noise_sigma", 0.0)),
            brightness_gain=float(c.get("brightness_gain", 1.0)),
            pitch_deg=float(c.get("pitch_deg", 0.0)),
            roll_deg=float(c.get("roll_deg", 0.0)),
            defocus_blur_sigma=float(c.get("defocus_blur_sigma", 0.0)),
            motion_blur_px=float(c.get("motion_blur_px", 0.0)),
            motion_blur_angle_deg=float(c.get("motion_blur_angle_deg", 0.0)),
            speed_mps=float(c.get("speed_mps", 0.0)),
            exposure_s=float(c.get("exposure_s", 0.0)),
        )
        for c in conds_raw
    )

    return ExperimentConfig(
        name=str(raw.get("name", path.stem)),
        seed=int(raw.get("seed", 0)),
        dataset=dataset,
        retrieval=retrieval,
        conditions=conditions,
    )


def config_to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    """Convert an ExperimentConfig into a JSON/YAML-serializable dictionary."""
    return asdict(cfg)
