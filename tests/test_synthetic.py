import numpy as np
import pytest

from uav_geoloc.synthetic import align_north, make_world, render_frame


@pytest.fixture
def world() -> np.ndarray:
    return make_world(400)


def test_north_up_frame_equals_map_crop(world: np.ndarray) -> None:
    frame = render_frame(world, 1.0, 200, -150, 0, 100, size=100)
    np.testing.assert_array_equal(frame, world[100:200, 150:250])


def test_heading_east_puts_east_at_the_top(world: np.ndarray) -> None:
    frame = render_frame(world, 1.0, 200, -150, 90, 100, size=100)
    np.testing.assert_array_equal(frame, np.rot90(world[100:200, 150:250]))


def test_align_undoes_heading(world: np.ndarray) -> None:
    crop = world[100:200, 150:250].astype(float)
    frame = render_frame(world, 1.0, 200, -150, 37, 100, size=100)
    centre = slice(25, 75)
    error = np.abs(align_north(frame, 37)[centre, centre] - crop[centre, centre])
    assert error.mean() < 12
