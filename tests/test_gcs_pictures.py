"""Pictures sent to the page are small, and the page shows how long the user waited."""

import base64
from pathlib import Path

import numpy as np
import pytest
from gcs_page import run_page_functions
from rasterio.io import MemoryFile

from uav_geoloc.gcs_ui import GCSSceneEngine, encode_png_data_url, make_offline_stub_extractor
from uav_geoloc.gcs_ui.schema import encode_jpeg_data_url
from uav_geoloc.synthetic import make_world


def _decode(url: str) -> np.ndarray:
    head, data = url.split(",")
    assert head == "data:image/jpeg;base64"
    with MemoryFile(base64.b64decode(data)) as memory, memory.open() as src:
        return np.moveaxis(src.read(), 0, -1)


@pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")
def test_jpeg_shows_the_same_picture_in_far_fewer_bytes() -> None:
    noise = np.random.default_rng(0).normal(0, 6, (300, 200, 3))
    image = np.clip(make_world(300, seed=1)[:, :200] + noise, 0, 255).astype(np.uint8)
    url = encode_jpeg_data_url(image)
    decoded = _decode(url)
    assert decoded.shape == image.shape
    assert np.abs(decoded.astype(int) - image).mean() < 8
    assert len(url) < len(encode_png_data_url(image)) / 3
    assert _decode(encode_jpeg_data_url(image, max_side=150)).shape == (150, 100, 3)
    with pytest.raises(ValueError, match="shape"):
        encode_jpeg_data_url(image[..., 0])


def test_answers_contain_only_small_pictures() -> None:
    engine = GCSSceneEngine.from_synthetic(
        map_size=300, altitude_m=40.0, fov_deg=70.0, extractor=make_offline_stub_extractor()
    )
    result = engine.localize_at(map_col=150, map_row=150, include_perturbation_strip=True)
    text = str(result.to_dict()) + str(engine.map_metadata.to_dict())
    assert "data:image/jpeg" in text
    assert "data:image/png" not in text


@pytest.mark.parametrize(
    ("waited", "expected"),
    [("undefined", "43.5 ms"), ("6304", "43.5 ms (6.3 s with transfer)")],
)
def test_page_shows_the_total_wait(tmp_path: Path, waited: str, expected: str) -> None:
    body = f"console.log(JSON.stringify(latencyText(43.51, {waited})));"
    assert run_page_functions(tmp_path, ("latencyText",), body) == expected
