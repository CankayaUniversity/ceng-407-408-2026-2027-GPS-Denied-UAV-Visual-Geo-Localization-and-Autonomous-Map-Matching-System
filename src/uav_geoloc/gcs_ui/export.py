"""Static bundle exporter for hosting the GCS web viewer on Vercel / static CDNs."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from uav_geoloc.gcs_ui.engine import GCSSceneEngine
from uav_geoloc.gcs_ui.schema import encode_jpeg_data_url
from uav_geoloc.gcs_ui.server import load_index_html

DEFAULT_HEADING_ERRORS_DEG: tuple[float, ...] = (0.0, 10.0, 30.0)
DEFAULT_SEARCH_RADII_M: tuple[float | None, ...] = (None, 250.0, 100.0)


def _sample_grid_points(
    engine: GCSSceneEngine,
    num_points: int,
    seed: int,
) -> list[tuple[float, float, float]]:
    """Sample well-spaced interior ``(col, row, heading_deg)`` points on the map."""
    if num_points < 1:
        raise ValueError("num_points must be at least 1")

    rng = np.random.default_rng(seed)
    min_col, max_col, min_row, max_row = engine._safe_bounds_px()
    cols_n = max(1, round(math.sqrt(num_points)))
    rows_n = max(1, math.ceil(num_points / cols_n))

    col_edges = np.linspace(min_col, max_col, cols_n + 1)
    row_edges = np.linspace(min_row, max_row, rows_n + 1)
    points: list[tuple[float, float, float]] = []
    for r in range(rows_n):
        for c in range(cols_n):
            if len(points) >= num_points:
                break
            col = float(rng.uniform(col_edges[c], col_edges[c + 1]))
            row = float(rng.uniform(row_edges[r], row_edges[r + 1]))
            heading = float(rng.uniform(0.0, 360.0))
            points.append((col, row, heading))
    return points


def export_static_bundle(
    engine: GCSSceneEngine,
    output_dir: Path,
    *,
    num_points: int = 8,
    descriptors: Sequence[str] | None = None,
    heading_errors_deg: Sequence[float] = DEFAULT_HEADING_ERRORS_DEG,
    search_radii_m: Sequence[float | None] = DEFAULT_SEARCH_RADII_M,
    top_k: int = 3,
    seed: int = 0,
    map_max_side: int = 720,
    thumb_max_side: int = 128,
) -> Path:
    """Export ``index.html`` and deduplicated ``demo_data.json`` to ``output_dir``.

    PyTorch feature extraction runs offline during export so the resulting bundle is
    100% static and deployable directly on Vercel without exceeding serverless limits.
    """
    desc_list = (
        tuple(descriptors) if descriptors is not None else tuple(engine.map_metadata.descriptors)
    )
    if not desc_list:
        raise ValueError("At least one descriptor must be selected for static export")

    points = _sample_grid_points(engine, num_points=num_points, seed=seed)

    # Deduplicated image pools keep the static JSON compact for fast CDN loads.
    tile_images: dict[str, str] = {}
    query_images: dict[str, dict[str, str]] = {}
    sample_points: list[dict[str, Any]] = []
    scenarios: dict[str, dict[str, Any]] = {}

    a, _b, c, _d, e, f = engine.transform
    for pt_idx, (col, row, heading_deg) in enumerate(points):
        sample_points.append(
            {
                "id": pt_idx,
                "col": round(col, 2),
                "row": round(row, 2),
                "x": round(a * col + c, 2),
                "y": round(e * row + f, 2),
                "heading_deg": round(heading_deg, 1),
            }
        )

        for herr in heading_errors_deg:
            herr_key = str(round(herr))
            q_img_key = f"{pt_idx}:{herr_key}"

            for desc in desc_list:
                for rad in search_radii_m:
                    rad_key = "full" if rad is None else str(round(rad))
                    scen_seed = seed * 10000 + pt_idx * 100 + round(herr)
                    loc = engine.localize_at(
                        map_col=col,
                        map_row=row,
                        heading_deg=heading_deg,
                        heading_error_deg=float(herr),
                        descriptor=desc,
                        search_radius_m=rad,
                        top_k=top_k,
                        confidence_threshold=0.0,
                        seed=scen_seed,
                    )

                    if q_img_key not in query_images:
                        query_images[q_img_key] = {
                            "query": loc.query,
                            "north_aligned": loc.north_aligned,
                        }

                    compact_tiles: list[dict[str, Any]] = []
                    for tile in loc.top_k_tiles:
                        t_key = str(tile.tile_index)
                        if t_key not in tile_images:
                            raw_t = engine.tiles[tile.tile_index]
                            crop = engine.map_image[
                                raw_t.row : raw_t.row + raw_t.size,
                                raw_t.col : raw_t.col + raw_t.size,
                            ]
                            tile_images[t_key] = encode_jpeg_data_url(crop, max_side=thumb_max_side)
                        t_dict = tile.to_dict()
                        t_dict.pop("image_data_url", None)
                        compact_tiles.append(t_dict)

                    loc_dict = loc.to_dict()
                    loc_dict["query_key"] = q_img_key
                    loc_dict.pop("query", None)
                    loc_dict.pop("north_aligned", None)
                    loc_dict["top_k_tiles"] = compact_tiles

                    scen_key = f"{pt_idx}|{desc}|{herr_key}|{rad_key}"
                    scenarios[scen_key] = loc_dict

    map_dict = engine.map_metadata.to_dict()
    map_dict["image_data_url"] = encode_jpeg_data_url(engine.map_image, max_side=map_max_side)
    map_dict["descriptors"] = list(desc_list)

    bundle = {
        "mode": "static",
        "map": map_dict,
        "artifacts": engine.list_artifacts(),
        "options": {
            "descriptors": list(desc_list),
            "heading_errors_deg": [round(h) for h in heading_errors_deg],
            "search_radii_m": [None if r is None else round(r) for r in search_radii_m],
        },
        "sample_points": sample_points,
        "query_images": query_images,
        "tile_images": tile_images,
        "scenarios": scenarios,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "index.html").write_bytes(load_index_html())
    data_path = output_dir / "demo_data.json"
    data_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    return output_dir
