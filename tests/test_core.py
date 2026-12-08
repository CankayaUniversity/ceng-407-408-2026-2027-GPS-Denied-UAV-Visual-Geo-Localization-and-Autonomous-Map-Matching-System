import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from geoloc.features import gem_pool, l2_normalize
from geoloc.tiling import ground_footprint_m, make_tiles

NORTH_UP = (0.5, 0, 500000, 0, -0.5, 4400000)


class TilingTest(unittest.TestCase):
    def test_footprint(self):
        self.assertAlmostEqual(ground_footprint_m(100, 90), 200)

    def test_half_overlap_and_coordinates(self):
        tiles = make_tiles(400, 200, 200, NORTH_UP)
        self.assertEqual([t.col for t in tiles], [0, 100, 200])
        self.assertEqual((tiles[0].x, tiles[0].y), (500050, 4399950))

    def test_far_edges_are_covered(self):
        tiles = make_tiles(450, 330, 200, NORTH_UP)
        self.assertEqual(max(t.col + t.size for t in tiles), 450)
        self.assertEqual(max(t.row + t.size for t in tiles), 330)

    def test_tile_larger_than_map(self):
        with self.assertRaises(ValueError):
            make_tiles(100, 100, 200, NORTH_UP)


class PoolingTest(unittest.TestCase):
    def test_gem_keeps_sign(self):
        np.testing.assert_allclose(gem_pool(np.full((1, 4, 3), -2.0)), -2.0)

    def test_normalize(self):
        np.testing.assert_allclose(l2_normalize(np.array([[3.0, 4.0]])), [[0.6, 0.8]])


if __name__ == "__main__":
    unittest.main()
