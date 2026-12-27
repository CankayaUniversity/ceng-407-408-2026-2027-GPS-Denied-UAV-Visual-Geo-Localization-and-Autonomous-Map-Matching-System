"""JSON serialization schema and image encoding for the GCS web viewer."""

from __future__ import annotations

import base64
import json
import struct
import warnings
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

LocalizationStatus = Literal["ok", "no reliable position found"]

_JPEG_QUALITY = 85


def encode_png_bytes(image: np.ndarray) -> bytes:
    """Encode an ``HxWx3`` uint8 RGB NumPy array as PNG bytes without Pillow/OpenCV."""
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("image must have shape (H, W, 3)")
    height, width = arr.shape[:2]

    def _chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    raw_rows = b"".join(b"\x00" + row.tobytes() for row in arr)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )


def encode_png_data_url(image: np.ndarray, *, max_side: int | None = None) -> str:
    """Encode an ``HxWx3`` uint8 image as a ``data:image/png;base64,...`` URI."""
    b64 = base64.b64encode(encode_png_bytes(_limit_side(image, max_side))).decode("ascii")
    return f"data:image/png;base64,{b64}"


def encode_jpeg_data_url(image: np.ndarray, *, max_side: int | None = None) -> str:
    """Encode an ``HxWx3`` uint8 image as a ``data:image/jpeg;base64,...`` URI.

    For pictures that are only displayed. They are several times smaller than PNG, which matters
    because the tunnel to a Colab backend is slow. Uses GDAL, so no imaging package is needed.
    """
    from rasterio.errors import NotGeoreferencedWarning
    from rasterio.io import MemoryFile

    arr = _limit_side(image, max_side)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("image must have shape (H, W, 3)")
    height, width = arr.shape[:2]
    with warnings.catch_warnings(), MemoryFile() as memory:
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with memory.open(
            driver="JPEG",
            height=height,
            width=width,
            count=3,
            dtype="uint8",
            photometric="YCBCR",
            QUALITY=_JPEG_QUALITY,
        ) as dst:
            dst.write(np.moveaxis(arr, -1, 0))
        b64 = base64.b64encode(memory.read()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _limit_side(image: np.ndarray, max_side: int | None) -> np.ndarray:
    """Shrink an image whose longer side is above ``max_side``, by picking pixels."""
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    if max_side is None or max(arr.shape[:2]) <= max_side:
        return arr
    h, w = arr.shape[:2]
    scale = max_side / max(h, w)
    row_idx = np.linspace(0, h - 1, max(1, round(h * scale))).astype(int)
    col_idx = np.linspace(0, w - 1, max(1, round(w * scale))).astype(int)
    return arr[np.ix_(row_idx, col_idx)]


def shrink_map(image: np.ndarray, *, max_width: int = 1000, max_height: int = 4000) -> np.ndarray:
    """Return a small copy of a map. The page always shows it at the full width of the panel.

    Up to 3x3 evenly spread pixels are averaged per output pixel, so huge maps stay fast.
    """
    height, width = image.shape[:2]
    scale = min(1.0, max_width / width, max_height / height)
    if scale == 1.0:
        return image
    new_h, new_w = max(1, round(height * scale)), max(1, round(width * scale))
    n = min(3, max(1, int(1 / scale)))
    rows = ((np.arange(new_h * n) + 0.5) * height / (new_h * n)).astype(int)
    cols = ((np.arange(new_w * n) + 0.5) * width / (new_w * n)).astype(int)
    samples = image[np.ix_(rows, cols)].reshape(new_h, n, new_w, n, 3)
    return (samples.sum(axis=(1, 3), dtype=np.uint16) // (n * n)).astype(np.uint8)


@dataclass(frozen=True)
class TileCandidatePayload:
    """Single retrieved/re-ranked candidate tile shown in the GCS side panel."""

    tile_index: int
    rank: int
    col: int
    row: int
    size: int
    x: float
    y: float
    similarity: float
    inlier_count: int | None = None
    image_data_url: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tile_index": self.tile_index,
            "rank": self.rank,
            "col": self.col,
            "row": self.row,
            "size": self.size,
            "x": self.x,
            "y": self.y,
            "similarity": self.similarity,
            "inlier_count": self.inlier_count,
            "image_data_url": self.image_data_url,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TileCandidatePayload:
        return cls(
            tile_index=int(data["tile_index"]),
            rank=int(data["rank"]),
            col=int(data["col"]),
            row=int(data["row"]),
            size=int(data["size"]),
            x=float(data["x"]),
            y=float(data["y"]),
            similarity=float(data["similarity"]),
            inlier_count=(
                int(data["inlier_count"]) if data.get("inlier_count") is not None else None
            ),
            image_data_url=str(data.get("image_data_url", "")),
        )


@dataclass(frozen=True)
class PerturbationStepPayload:
    """Single step in the 5-stage visual perturbation diagnostic strip."""

    label: str
    image_data_url: str

    def to_dict(self) -> dict[str, str]:
        return {
            "label": self.label,
            "image_data_url": self.image_data_url,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PerturbationStepPayload:
        return cls(
            label=str(data["label"]),
            image_data_url=str(data.get("image_data_url", "")),
        )


@dataclass(frozen=True)
class LocalizationPayload:
    """Extensible GCS localization payload covering Stages 1-5 outputs."""

    query: str
    north_aligned: str
    top_k_tiles: tuple[TileCandidatePayload, ...]
    predicted_xy: tuple[float, float] | None
    ground_truth_xy: tuple[float, float] | None = None
    prior_xy: tuple[float, float] | None = None
    search_radius_m: float | None = None
    effective_search_radius_m: float | None = None
    heading_deg: float | None = None
    ground_truth_heading_deg: float | None = None
    altitude_m: float | None = None
    confidence: float | None = None
    error_radius_m: float | None = None
    error_radius_calibrated: bool = False  # only a calibrated radius has 90% coverage
    horizontal_error_m: float | None = None
    elapsed_ms: float = 0.0
    descriptor: str = "gem"
    status: LocalizationStatus = "ok"
    packet_dropped: bool = False
    perturbation_strip: tuple[PerturbationStepPayload, ...] | None = None
    stage3: dict[str, Any] | None = None
    stage4: dict[str, Any] | None = None
    stage5: dict[str, Any] | None = None
    frame_id: str | None = None  # set only for real UAV frames
    requested_xy: tuple[float, float] | None = None  # the clicked point; None for random frames
    moved_m: float | None = None  # distance from the clicked point to the frame that was used
    map_coverage: float | None = None  # share of a rendered frame that lies on the map

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": self.query,
            "north_aligned": self.north_aligned,
            "top_k_tiles": [t.to_dict() for t in self.top_k_tiles],
            "predicted_xy": list(self.predicted_xy) if self.predicted_xy is not None else None,
            "ground_truth_xy": (
                list(self.ground_truth_xy) if self.ground_truth_xy is not None else None
            ),
            "prior_xy": list(self.prior_xy) if self.prior_xy is not None else None,
            "search_radius_m": self.search_radius_m,
            "effective_search_radius_m": self.effective_search_radius_m,
            "heading_deg": self.heading_deg,
            "ground_truth_heading_deg": self.ground_truth_heading_deg,
            "altitude_m": self.altitude_m,
            "confidence": self.confidence,
            "error_radius_m": self.error_radius_m,
            "error_radius_calibrated": self.error_radius_calibrated,
            "horizontal_error_m": self.horizontal_error_m,
            "elapsed_ms": self.elapsed_ms,
            "descriptor": self.descriptor,
            "status": self.status,
            "packet_dropped": self.packet_dropped,
            "perturbation_strip": (
                [step.to_dict() for step in self.perturbation_strip]
                if self.perturbation_strip is not None
                else None
            ),
            "stage3": self.stage3,
            "stage4": self.stage4,
            "stage5": self.stage5,
            "requested_xy": list(self.requested_xy) if self.requested_xy is not None else None,
            "moved_m": self.moved_m,
            "map_coverage": self.map_coverage,
        }
        if self.frame_id is not None:
            payload["frame_id"] = self.frame_id
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LocalizationPayload:
        status_raw = str(data.get("status", "ok"))
        if status_raw not in ("ok", "no reliable position found"):
            raise ValueError(f"Unsupported localization status: {status_raw!r}")
        status: LocalizationStatus = "ok" if status_raw == "ok" else "no reliable position found"

        def _xy(key: str) -> tuple[float, float] | None:
            raw = data.get(key)
            if raw is None:
                return None
            return (float(raw[0]), float(raw[1]))

        def _opt_float(key: str) -> float | None:
            raw = data.get(key)
            return float(raw) if raw is not None else None

        raw_strip = data.get("perturbation_strip")
        strip: tuple[PerturbationStepPayload, ...] | None = None
        if raw_strip is not None:
            strip = tuple(PerturbationStepPayload.from_dict(item) for item in raw_strip)

        raw_stage3 = data.get("stage3")
        raw_stage4 = data.get("stage4")
        raw_stage5 = data.get("stage5")

        return cls(
            query=str(data["query"]),
            north_aligned=str(data["north_aligned"]),
            top_k_tiles=tuple(
                TileCandidatePayload.from_dict(item) for item in data.get("top_k_tiles", [])
            ),
            predicted_xy=_xy("predicted_xy"),
            ground_truth_xy=_xy("ground_truth_xy"),
            prior_xy=_xy("prior_xy"),
            search_radius_m=_opt_float("search_radius_m"),
            effective_search_radius_m=_opt_float("effective_search_radius_m"),
            heading_deg=_opt_float("heading_deg"),
            ground_truth_heading_deg=_opt_float("ground_truth_heading_deg"),
            altitude_m=_opt_float("altitude_m"),
            confidence=_opt_float("confidence"),
            error_radius_m=_opt_float("error_radius_m"),
            error_radius_calibrated=bool(data.get("error_radius_calibrated", False)),
            horizontal_error_m=_opt_float("horizontal_error_m"),
            elapsed_ms=float(data.get("elapsed_ms", 0.0)),
            descriptor=str(data.get("descriptor", "gem")),
            status=status,
            packet_dropped=bool(data.get("packet_dropped", False)),
            perturbation_strip=strip,
            stage3=dict(raw_stage3) if isinstance(raw_stage3, dict) else None,
            stage4=dict(raw_stage4) if isinstance(raw_stage4, dict) else None,
            stage5=dict(raw_stage5) if isinstance(raw_stage5, dict) else None,
            frame_id=str(data["frame_id"]) if data.get("frame_id") is not None else None,
            requested_xy=_xy("requested_xy"),
            moved_m=_opt_float("moved_m"),
            map_coverage=_opt_float("map_coverage"),
        )


@dataclass(frozen=True)
class MapMetadataPayload:
    """Reference map metadata and display image for the web GCS canvas."""

    name: str
    width: int
    height: int
    transform: tuple[float, float, float, float, float, float]
    epsg: int | None
    footprint_m: float
    altitude_m: float
    fov_deg: float
    num_tiles: int
    descriptors: tuple[str, ...]
    model_name: str
    image_data_url: str
    real_photos: bool = False  # queries are recorded UAV photos, not crops of the map

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "transform": list(self.transform),
            "epsg": self.epsg,
            "footprint_m": self.footprint_m,
            "altitude_m": self.altitude_m,
            "fov_deg": self.fov_deg,
            "num_tiles": self.num_tiles,
            "descriptors": list(self.descriptors),
            "model_name": self.model_name,
            "image_data_url": self.image_data_url,
            "real_photos": self.real_photos,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MapMetadataPayload:
        t = data["transform"]
        if len(t) != 6:
            raise ValueError("transform must have 6 affine elements")
        return cls(
            name=str(data["name"]),
            width=int(data["width"]),
            height=int(data["height"]),
            transform=(
                float(t[0]),
                float(t[1]),
                float(t[2]),
                float(t[3]),
                float(t[4]),
                float(t[5]),
            ),
            epsg=int(data["epsg"]) if data.get("epsg") is not None else None,
            footprint_m=float(data["footprint_m"]),
            altitude_m=float(data["altitude_m"]),
            fov_deg=float(data["fov_deg"]),
            num_tiles=int(data["num_tiles"]),
            descriptors=tuple(str(d) for d in data.get("descriptors", [])),
            model_name=str(data.get("model_name", "dinov2_vits14")),
            image_data_url=str(data.get("image_data_url", "")),
            real_photos=bool(data.get("real_photos", False)),
        )


@dataclass(frozen=True)
class GCSArtifactPayload:
    """Serialized snapshot of a map scene and its localization results."""

    map_metadata: MapMetadataPayload
    localizations: tuple[LocalizationPayload, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_metadata": self.map_metadata.to_dict(),
            "localizations": [loc.to_dict() for loc in self.localizations],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GCSArtifactPayload:
        return cls(
            map_metadata=MapMetadataPayload.from_dict(data["map_metadata"]),
            localizations=tuple(
                LocalizationPayload.from_dict(item) for item in data.get("localizations", [])
            ),
        )


def save_gcs_payload(payload: GCSArtifactPayload, path: Path) -> Path:
    """Write a ``GCSArtifactPayload`` to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload.to_dict(), indent=2), encoding="utf-8")
    return path


def load_gcs_payload(path: Path) -> GCSArtifactPayload:
    """Read a ``GCSArtifactPayload`` from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return GCSArtifactPayload.from_dict(raw)
