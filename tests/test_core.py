import numpy as np
import pytest

from uav_geoloc.features import gem_pool, l2_normalize
from uav_geoloc.tiling import ground_footprint_m, make_tiles

NORTH_UP = (0.5, 0, 500000, 0, -0.5, 4400000)


def test_footprint() -> None:
    assert ground_footprint_m(100, 90) == pytest.approx(200)


def test_half_overlap_and_coordinates() -> None:
    tiles = make_tiles(400, 200, 200, NORTH_UP)
    assert [t.col for t in tiles] == [0, 100, 200]
    assert (tiles[0].x, tiles[0].y) == (500050, 4399950)


def test_far_edges_are_covered() -> None:
    tiles = make_tiles(450, 330, 200, NORTH_UP)
    assert max(t.col + t.size for t in tiles) == 450
    assert max(t.row + t.size for t in tiles) == 330


def test_tile_larger_than_map() -> None:
    with pytest.raises(ValueError, match="tile size"):
        make_tiles(100, 100, 200, NORTH_UP)


def test_gem_keeps_sign() -> None:
    np.testing.assert_allclose(gem_pool(np.full((1, 4, 3), -2.0)), -2.0)


def test_normalize() -> None:
    np.testing.assert_allclose(l2_normalize(np.array([[3.0, 4.0]])), [[0.6, 0.8]])
