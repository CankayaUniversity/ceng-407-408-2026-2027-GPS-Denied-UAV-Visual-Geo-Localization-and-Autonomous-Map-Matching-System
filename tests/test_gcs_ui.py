"""Offline smoke and serialization tests for the web-based GCS visualization interface."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from uav_geoloc.gcs_ui import (
    GCSArtifactPayload,
    GCSSceneEngine,
    LocalizationPayload,
    TileCandidatePayload,
    dispatch_request,
    encode_png_bytes,
    encode_png_data_url,
    load_gcs_payload,
    load_index_html,
    make_offline_stub_extractor,
    save_gcs_payload,
)


def test_png_encoding_produces_valid_signature() -> None:
    img = np.zeros((16, 20, 3), dtype=np.uint8)
    img[:, :, 1] = 180
    raw = encode_png_bytes(img)
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    url = encode_png_data_url(img, max_side=10)
    assert url.startswith("data:image/png;base64,")

    with pytest.raises(ValueError, match="shape"):
        encode_png_bytes(np.zeros((16, 20), dtype=np.uint8))


def test_gcs_payload_json_roundtrip(tmp_path: Path) -> None:
    engine = GCSSceneEngine.from_synthetic(
        map_size=300,
        altitude_m=40.0,
        fov_deg=70.0,
        seed=0,
        extractor=make_offline_stub_extractor(),
    )
    loc = engine.localize_at(
        map_col=150.0,
        map_row=150.0,
        heading_deg=35.0,
        descriptor="gem",
        search_radius_m=80.0,
        top_k=3,
        seed=1,
    )
    assert loc.status == "ok"
    assert loc.predicted_xy is not None
    assert loc.ground_truth_xy is not None
    assert len(loc.top_k_tiles) == 3

    artifact = GCSArtifactPayload(map_metadata=engine.map_metadata, localizations=(loc,))
    out_file = save_gcs_payload(artifact, tmp_path / "gcs_snapshot.json")
    loaded = load_gcs_payload(out_file)

    assert loaded.map_metadata.name == engine.map_metadata.name
    assert loaded.map_metadata.num_tiles == engine.map_metadata.num_tiles
    assert len(loaded.localizations) == 1
    assert loaded.localizations[0].status == "ok"
    assert loaded.localizations[0].predicted_xy == pytest.approx(loc.predicted_xy)
    assert loaded.localizations[0].top_k_tiles[0].rank == 1


def test_localization_rejection_returns_no_reliable_position() -> None:
    engine = GCSSceneEngine.from_synthetic(
        map_size=300,
        altitude_m=40.0,
        fov_deg=70.0,
        seed=2,
        extractor=make_offline_stub_extractor(),
    )
    rejected = engine.localize_at(
        map_col=150.0,
        map_row=150.0,
        heading_deg=0.0,
        descriptor="cls",
        confidence_threshold=0.9999,
        seed=4,
    )
    assert rejected.status == "no reliable position found"
    assert rejected.predicted_xy is None
    assert rejected.horizontal_error_m is None
    assert rejected.error_radius_m is None

    # Invalid status is rejected during deserialization.
    bad = rejected.to_dict()
    bad["status"] = "invalid"
    with pytest.raises(ValueError, match="Unsupported localization status"):
        LocalizationPayload.from_dict(bad)

    # TileCandidatePayload roundtrip with optional inlier count.
    cand = TileCandidatePayload(
        tile_index=0,
        rank=1,
        col=0,
        row=0,
        size=64,
        x=16.0,
        y=-16.0,
        similarity=0.9,
        inlier_count=42,
    )
    assert TileCandidatePayload.from_dict(cand.to_dict()).inlier_count == 42


def test_gcs_http_dispatch_endpoints_and_artifacts(tmp_path: Path) -> None:
    run_dir = tmp_path / "artifacts" / "synthetic_dev_test"
    run_dir.mkdir(parents=True)
    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "experiment": "synthetic_dev",
                "dataset": "synthetic",
                "split": "dev",
                "commit_hash": "abcdef123456",
                "metrics": [
                    {
                        "condition": "ideal",
                        "descriptor": "gem",
                        "r_at_1": 0.9,
                        "r_at_5": 1.0,
                        "num_queries": 10,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    engine = GCSSceneEngine.from_synthetic(
        map_size=300,
        altitude_m=40.0,
        fov_deg=70.0,
        seed=0,
        extractor=make_offline_stub_extractor(),
        artifacts_dir=tmp_path / "artifacts",
    )
    assert b"UAV Visual Geo-Localization" in load_index_html()

    status, ctype, html_bytes = dispatch_request(engine, "GET", "/")
    assert status == 200
    assert "text/html" in ctype
    assert "Visualization Only" in html_bytes.decode("utf-8")

    status, _, state_bytes = dispatch_request(engine, "GET", "/api/state")
    assert status == 200
    state = json.loads(state_bytes.decode("utf-8"))
    assert state["map"]["num_tiles"] == len(engine.tiles)
    assert state["map"]["image_data_url"].startswith("data:image/png;base64,")
    assert len(state["artifacts"]) == 1
    assert state["artifacts"][0]["experiment"] == "synthetic_dev"

    req_body = json.dumps(
        {
            "map_col": 150,
            "map_row": 150,
            "heading_deg": 45,
            "heading_error_deg": 10,
            "descriptor": "gem",
            "search_radius_m": 100,
            "top_k": 3,
            "seed": 7,
        }
    ).encode("utf-8")
    status, _, loc_bytes = dispatch_request(engine, "POST", "/api/localize", body=req_body)
    assert status == 200
    loc = json.loads(loc_bytes.decode("utf-8"))
    assert loc["status"] == "ok"
    assert loc["query"].startswith("data:image/png;base64,")
    assert loc["north_aligned"].startswith("data:image/png;base64,")
    assert len(loc["top_k_tiles"]) == 3
    assert loc["predicted_xy"] is not None
    assert loc["horizontal_error_m"] is not None

    # Error routes
    assert dispatch_request(engine, "GET", "/unknown")[0] == 404
    assert dispatch_request(engine, "POST", "/api/localize", body=b"not-json")[0] == 400
    assert dispatch_request(engine, "DELETE", "/api/state")[0] == 405
