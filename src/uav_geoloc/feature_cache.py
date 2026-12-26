"""Deterministic .npz tile-feature cache with provenance metadata and split guards."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

_DESC_PREFIX = "desc__"
_OPTIONAL_KEY_FIELDS = (
    "map_size",
    "resolution_m",
    "seed",
    "vlad_model_path",
    "region_id",
    "tile_size_px",
)


def _sanitize_slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip()).strip("_")
    return slug or "item"


def guard_experiment_split(split: str, *, allow_test_split: bool = False) -> None:
    """Prevent accidental use of the held-out ``test`` split during development/tuning."""
    if split == "test" and not allow_test_split:
        raise ValueError(
            "Refusing to run on dataset split='test' without explicit opt-in. "
            "Use 'dev' or 'val' during development, or pass --allow-test-split "
            "for final evaluation."
        )


@dataclass(frozen=True)
class FeatureCacheKey:
    """Deterministic key identifying a cached reference-map tile descriptor bundle."""

    dataset: str
    split: str
    model_name: str
    image_size: int
    tile_overlap: float
    altitude_m: float
    fov_deg: float
    num_tiles: int
    descriptors: tuple[str, ...]
    map_path: str | None = None
    precision: str = "fp32"
    vlad_clusters: int | None = None
    vlad_dim: int | None = None
    # Inputs that change the tiles' pixels or descriptors without changing anything above:
    # the synthetic world (size, resolution, seed), a VLAD vocabulary fitted with ``seed``,
    # a pre-fitted VLAD model file, or the region of a flight dataset and its tile size, which
    # follows from the recorded altitudes. Leave ``None`` when they do not apply.
    map_size: int | None = None
    resolution_m: float | None = None
    seed: int | None = None
    vlad_model_path: str | None = None
    region_id: str | None = None
    tile_size_px: int | None = None

    def canonical_payload(self) -> dict[str, Any]:
        """Return a deterministic JSON-serializable representation of the cache key.

        Optional fields left at ``None`` are omitted, so keys that do not use them keep
        the same digest as before those fields existed.
        """
        payload = asdict(self)
        payload["descriptors"] = sorted(set(self.descriptors))
        for name in _OPTIONAL_KEY_FIELDS:
            if payload[name] is None:
                del payload[name]
        return payload

    def digest(self) -> str:
        """Return a 16-hex-character SHA-256 digest of the canonical key payload."""
        encoded = json.dumps(
            self.canonical_payload(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]

    def filename(self) -> str:
        """Return a human-readable, deterministic ``.npz`` filename for this cache key."""
        ds = _sanitize_slug(self.dataset)
        split = _sanitize_slug(self.split)
        model = _sanitize_slug(self.model_name)
        return f"{ds}_{split}_{model}_{self.digest()}.npz"


@dataclass(frozen=True)
class CachedTileFeatures:
    """Loaded tile descriptor arrays paired with their provenance metadata."""

    descriptors: dict[str, np.ndarray]
    metadata: dict[str, Any]
    path: Path


def save_tile_features(
    cache_path: Path,
    descriptors: Mapping[str, np.ndarray],
    *,
    metadata: Mapping[str, Any],
) -> Path:
    """Save tile descriptor arrays and JSON provenance metadata to a compressed ``.npz``."""
    if not descriptors:
        raise ValueError("descriptors must be non-empty")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        f"{_DESC_PREFIX}{name}": np.asarray(arr) for name, arr in descriptors.items()
    }
    arrays["metadata_json"] = np.array(json.dumps(dict(metadata), sort_keys=True))
    np.savez_compressed(cache_path, **cast("dict[str, Any]", arrays))
    return cache_path


def load_tile_features(
    cache_path: Path,
    *,
    expected_descriptors: Sequence[str] | None = None,
    expected_num_tiles: int | None = None,
) -> CachedTileFeatures:
    """Load and validate a cached ``.npz`` tile-feature bundle without pickle."""
    if not cache_path.is_file():
        raise FileNotFoundError(f"Feature cache file not found: {cache_path}")

    with np.load(cache_path, allow_pickle=False) as archive:
        if "metadata_json" not in archive:
            raise ValueError(f"Feature cache is missing 'metadata_json': {cache_path}")
        metadata = json.loads(str(archive["metadata_json"].item()))
        if not isinstance(metadata, dict):
            raise ValueError(f"Feature cache metadata must be a JSON object: {cache_path}")

        descriptors: dict[str, np.ndarray] = {}
        for key in archive.files:
            if key.startswith(_DESC_PREFIX):
                name = key[len(_DESC_PREFIX) :]
                descriptors[name] = np.asarray(archive[key])

    if not descriptors:
        raise ValueError(f"Feature cache contains no descriptor arrays: {cache_path}")

    if expected_descriptors is not None:
        missing = [d for d in expected_descriptors if d not in descriptors]
        if missing:
            raise ValueError(f"Feature cache {cache_path} is missing descriptors: {missing}")

    if expected_num_tiles is not None:
        for name, arr in descriptors.items():
            if arr.ndim < 1 or arr.shape[0] != expected_num_tiles:
                raise ValueError(
                    f"Feature cache descriptor {name!r} has {arr.shape[0]} rows, "
                    f"expected {expected_num_tiles}"
                )

    return CachedTileFeatures(descriptors=descriptors, metadata=metadata, path=cache_path)


def get_or_compute_tile_features(
    cache_dir: Path | None,
    key: FeatureCacheKey,
    compute_fn: Callable[[], dict[str, np.ndarray]],
    *,
    metadata: Mapping[str, Any],
) -> tuple[dict[str, np.ndarray], bool, Path | None]:
    """Return cached reference-map tile features on hit, or compute and persist on miss."""
    if cache_dir is None:
        return compute_fn(), False, None

    cache_path = cache_dir / key.filename()
    if cache_path.is_file():
        cached = load_tile_features(
            cache_path,
            expected_descriptors=key.descriptors,
            expected_num_tiles=key.num_tiles,
        )
        return cached.descriptors, True, cache_path

    computed = compute_fn()
    full_metadata = {
        **dict(metadata),
        "cache_key": key.canonical_payload(),
        "cache_digest": key.digest(),
    }
    save_tile_features(cache_path, computed, metadata=full_metadata)
    return computed, False, cache_path
