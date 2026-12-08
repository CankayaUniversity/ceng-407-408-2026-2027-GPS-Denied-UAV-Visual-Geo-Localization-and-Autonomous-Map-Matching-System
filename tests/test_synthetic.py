import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from geoloc.synthetic import align_north, make_world, render_frame


class SyntheticTest(unittest.TestCase):
    def setUp(self):
        self.world = make_world(400)

    def test_north_up_frame_equals_map_crop(self):
        frame = render_frame(self.world, 1.0, 200, -150, 0, 100, size=100)
        np.testing.assert_array_equal(frame, self.world[100:200, 150:250])

    def test_heading_east_puts_east_at_the_top(self):
        frame = render_frame(self.world, 1.0, 200, -150, 90, 100, size=100)
        np.testing.assert_array_equal(frame, np.rot90(self.world[100:200, 150:250]))

    def test_align_undoes_heading(self):
        crop = self.world[100:200, 150:250].astype(float)
        frame = render_frame(self.world, 1.0, 200, -150, 37, 100, size=100)
        centre = slice(25, 75)
        error = np.abs(align_north(frame, 37)[centre, centre] - crop[centre, centre])
        self.assertLess(error.mean(), 12)


if __name__ == "__main__":
    unittest.main()
