"""The map preview, and marker sizes that only depend on the width the map is shown at."""

import re

import numpy as np
import pytest

from uav_geoloc.gcs_ui import load_index_html
from uav_geoloc.gcs_ui.schema import shrink_map


@pytest.mark.parametrize(
    ("height", "width", "expected"),
    [(300, 100, (150, 50)), (100, 300, (17, 50)), (900, 100, (200, 22)), (40, 30, (40, 30))],
)
def test_preview_size_follows_the_width(height: int, width: int, expected: tuple[int, int]) -> None:
    preview = shrink_map(np.zeros((height, width, 3), np.uint8), max_width=50, max_height=200)
    assert preview.shape == (*expected, 3)
    assert preview.dtype == np.uint8


def test_shrinking_averages_pixels() -> None:
    stripes = np.zeros((90, 90, 3), np.uint8)
    stripes[:, 1::3] = 90
    assert np.unique(shrink_map(stripes, max_width=30, max_height=30)).tolist() == [30]


def test_markers_do_not_depend_on_the_longer_side() -> None:
    html = load_index_html().decode("utf-8")
    assert not re.search(r"Math\.max\((w, h|width, height)\)", html)
