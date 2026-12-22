"""Exact-value tests for maps that come as several GeoTIFF parts (synthetic tiles only)."""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from uav_geoloc.data import load_split_manifest
from uav_geoloc.datasets.uav_visloc import DEFAULT_MANIFEST_PATH
from uav_geoloc.maps import load_utm_map

EAST, NORTH, RES = 500_000.0, 3_500_000.0, 0.5


def _world(height: int = 40, width: int = 60) -> np.ndarray:
    """Every pixel is unique, so a shift by one pixel is always noticed."""
    rows, cols = np.mgrid[0:height, 0:width]
    return np.stack([rows, cols, (rows * 7 + cols * 3) % 251], axis=-1).astype(np.uint8)


def _write(
    path: Path,
    image: np.ndarray,
    col: float = 0.0,
    row: float = 0.0,
    *,
    res: float = RES,
    epsg: int | None = 32650,
) -> Path:
    height, width, bands = image.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=bands,
        dtype=image.dtype,
        crs=f"EPSG:{epsg}" if epsg else None,
        transform=Affine(res, 0.0, EAST + col * RES, 0.0, -res, NORTH - row * RES),
    ) as dst:
        dst.write(np.moveaxis(image, -1, 0))
    return path


def _quarters(tmp_path: Path) -> tuple[np.ndarray, list[Path]]:
    world = _world()
    corners = [(0, 0, 25, 35), (0, 35, 25, 60), (25, 0, 40, 35), (25, 35, 40, 60)]
    paths = [
        _write(tmp_path / f"part & {i}.tif", world[r0:r1, c0:c1], col=c0, row=r0)
        for i, (r0, c0, r1, c1) in enumerate(corners)
    ]
    return world, paths


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 1, 0, 2)])
def test_parts_give_exactly_the_whole_map(tmp_path: Path, order: tuple[int, ...]) -> None:
    world, paths = _quarters(tmp_path)
    image, transform, epsg = load_utm_map([paths[i] for i in order])
    assert np.array_equal(image, world)
    assert transform == (RES, 0.0, EAST, 0.0, -RES, NORTH)
    assert epsg == 32650
    # The same as from one file.
    single = load_utm_map(_write(tmp_path / "whole.tif", world))
    assert np.array_equal(single[0], image)
    assert single[1:] == (transform, epsg)


def test_later_part_wins_where_parts_overlap(tmp_path: Path) -> None:
    left = np.full((10, 20, 3), 10, np.uint8)
    right = np.full((10, 20, 3), 200, np.uint8)
    paths = [_write(tmp_path / "a.tif", left), _write(tmp_path / "b.tif", right, col=15)]
    image, _, _ = load_utm_map(paths)
    assert image.shape == (10, 35, 3)
    assert image[0, :, 0].tolist() == [10] * 15 + [200] * 20
    assert load_utm_map(paths[::-1])[0][0, :, 0].tolist() == [10] * 20 + [200] * 15


def test_parts_in_degrees_are_reprojected_as_one_map(tmp_path: Path) -> None:
    world, step = _world(), 5e-6

    def write(name: str, c0: int, c1: int) -> Path:
        path = tmp_path / name
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=40,
            width=c1 - c0,
            count=3,
            dtype="uint8",
            crs="EPSG:4326",
            transform=Affine(step, 0.0, 117.25 + c0 * step, 0.0, -step, 31.85),
        ) as dst:
            dst.write(np.moveaxis(world[:, c0:c1], -1, 0))
        return path

    whole = load_utm_map(write("whole.tif", 0, 60))
    joined = load_utm_map([write("a.tif", 0, 30), write("b.tif", 30, 60)])
    assert joined[2] == whole[2] == 32650
    assert joined[1] == pytest.approx(whole[1], rel=1e-12)
    assert np.array_equal(joined[0], whole[0])


def test_wrong_parts_are_refused(tmp_path: Path) -> None:
    tile = _world(10, 10)
    first = _write(tmp_path / "first.tif", tile)
    cases = {
        "different CRS": _write(tmp_path / "crs.tif", tile, col=10, epsg=32649),
        "different resolutions": _write(tmp_path / "res.tif", tile, col=10, res=0.51),
        "same pixel grid": _write(tmp_path / "grid.tif", tile, col=10.4),
        "leave gaps": _write(tmp_path / "gap.tif", tile, col=11),
        "no coordinate reference": _write(tmp_path / "none.tif", tile, col=10, epsg=None),
        ">=3 bands": _write(tmp_path / "gray.tif", tile[:, :, :1], col=10),
        "must be uint8": _write(tmp_path / "deep.tif", tile.astype(np.uint16), col=10),
    }
    for message, second in cases.items():
        with pytest.raises(ValueError, match=message):
            load_utm_map([first, second])
    # Two parts that only touch at a corner leave two gaps.
    with pytest.raises(ValueError, match="leave gaps"):
        load_utm_map([first, _write(tmp_path / "corner.tif", tile, col=10, row=10)])
    with pytest.raises(ValueError, match="at least one file"):
        load_utm_map([])


def test_manifest_lists_the_parts_of_region_09() -> None:
    manifest = load_split_manifest(DEFAULT_MANIFEST_PATH)
    maps = {r.region_id: r.satellite_maps for r in manifest.regions}
    assert maps.pop("09") == tuple(
        f"uav_visloc/09/satellite09_{part}.tif" for part in ("01-01", "01-02", "02-01", "02-02")
    )
    assert maps == {k: (f"uav_visloc/{k}/satellite{k}.tif",) for k in maps}
