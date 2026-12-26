"""GeoTIFF reading, reprojected to UTM so that errors are measured in metres."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape

if TYPE_CHECKING:
    import numpy as np

_GRID_TOLERANCE_PX = 0.01


def load_utm_map(
    path: str | Path | Sequence[str | Path],
    *,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, tuple[float, ...], int]:
    """Return (rgb array HxWx3, affine tuple, EPSG code).

    Several paths are the parts of one map and are joined by their geotransforms.
    The whole map is read into memory; very large maps need windowed reads.
    With ``cache_dir``, an uncompressed copy of the result is kept there for the next time. Use a
    fast local folder: copies are as large as the maps in memory.
    """
    paths = [path] if isinstance(path, str | Path) else list(path)
    if cache_dir is None or not paths:
        return _read_utm_map(paths)
    entry = cache_dir / _map_digest(paths)
    try:
        return _load_copy(entry)
    except (OSError, ValueError, KeyError):
        pass  # no copy yet, or a damaged one
    result = _read_utm_map(paths)
    _save_copy(entry, *result)
    return result


def _map_digest(paths: Sequence[str | Path]) -> str:
    """Identify map files by path, size and time of change, and by what reprojects them."""
    import rasterio

    files = [(str(Path(p).resolve()), os.stat(p).st_size, os.stat(p).st_mtime_ns) for p in paths]
    key = json.dumps([files, rasterio.__version__, rasterio.__gdal_version__])
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _load_copy(entry: Path) -> tuple[np.ndarray, tuple[float, ...], int]:
    import numpy as np

    info = json.loads((entry / "info.json").read_text(encoding="utf-8"))
    image = np.load(entry / "map.npy", allow_pickle=False)
    return image, tuple(info["transform"]), int(info["epsg"])


def _save_copy(entry: Path, image: np.ndarray, transform: tuple[float, ...], epsg: int) -> None:
    """Save a map for ``_load_copy``. The map is usable without it, so a full disk is no error."""
    import numpy as np

    temporary: str | None = None
    try:
        entry.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(entry.parent).free < 2 * image.nbytes:
            return
        temporary = tempfile.mkdtemp(dir=entry.parent)
        np.save(Path(temporary) / "map.npy", image)
        info = json.dumps({"transform": transform, "epsg": epsg})
        (Path(temporary) / "info.json").write_text(info, encoding="utf-8")
        shutil.rmtree(entry, ignore_errors=True)
        os.replace(temporary, entry)  # a copy is either complete or missing
    except OSError:
        pass
    finally:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)


def _read_utm_map(paths: Sequence[str | Path]) -> tuple[np.ndarray, tuple[float, ...], int]:
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds

    source = str(paths[0]) if len(paths) == 1 else _mosaic_vrt(paths)
    with rasterio.open(source) as src:
        if src.crs is None:
            raise ValueError(f"{paths[0]} has no coordinate reference system")
        west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        zone = int(((west + east) / 2 + 180) // 6) + 1
        epsg = (32600 if (south + north) / 2 >= 0 else 32700) + zone
        with WarpedVRT(src, crs=f"EPSG:{epsg}", resampling=Resampling.bilinear) as vrt:
            image = np.moveaxis(vrt.read([1, 2, 3]), 0, -1)
            return image, tuple(vrt.transform)[:6], epsg


def _mosaic_vrt(paths: Sequence[str | Path]) -> str:
    """Return a GDAL virtual raster (XML) that joins map parts lying on one pixel grid.

    Where parts overlap, the later one is used.
    """
    import numpy as np
    import rasterio

    if not paths:
        raise ValueError("A map needs at least one file")
    parts: list[dict[str, Any]] = []
    for path in paths:
        with rasterio.open(path) as src:
            if src.crs is None:
                raise ValueError(f"{path} has no coordinate reference system")
            if src.count < 3:
                raise ValueError(f"Expected an RGB map with >=3 bands, got {src.count}: {path}")
            if src.transform.b != 0.0 or src.transform.d != 0.0:
                raise ValueError(f"Map part is rotated: {path}")
            if src.dtypes[0] != "uint8":
                raise ValueError(f"Map parts must be uint8, got {src.dtypes[0]}: {path}")
            parts.append({"path": path, "crs": src.crs, "t": src.transform, "size": src.shape})

    first = parts[0]
    res_x, res_y = first["t"].a, first["t"].e
    for part in parts:
        t = part["t"]
        height, width = part["size"]
        if part["crs"] != first["crs"]:
            raise ValueError(f"Map parts have different CRS: {part['path']}")
        # The difference must stay far below a pixel over the whole part.
        if (
            abs(t.a / res_x - 1.0) * width > _GRID_TOLERANCE_PX
            or abs(t.e / res_y - 1.0) * height > _GRID_TOLERANCE_PX
        ):
            raise ValueError(f"Map parts have different resolutions: {part['path']}")
        col, row = (t.c - first["t"].c) / res_x, (t.f - first["t"].f) / res_y
        if max(abs(col - round(col)), abs(row - round(row))) > _GRID_TOLERANCE_PX:
            raise ValueError(f"Map parts are not on the same pixel grid: {part['path']}")
        part.update(col=round(col), row=round(row), width=width, height=height)

    left, top = min(p["col"] for p in parts), min(p["row"] for p in parts)
    for part in parts:
        part["col"] -= left
        part["row"] -= top
    total_w = max(p["col"] + p["width"] for p in parts)
    total_h = max(p["row"] + p["height"] for p in parts)

    # Between neighbouring part edges, every cell is either fully covered or not at all.
    cols = sorted({c for p in parts for c in (p["col"], p["col"] + p["width"])})
    rows = sorted({r for p in parts for r in (p["row"], p["row"] + p["height"])})
    covered = np.zeros((len(rows) - 1, len(cols) - 1), dtype=bool)
    for p in parts:
        r0, r1 = rows.index(p["row"]), rows.index(p["row"] + p["height"])
        c0, c1 = cols.index(p["col"]), cols.index(p["col"] + p["width"])
        covered[r0:r1, c0:c1] = True
    if not covered.all():
        raise ValueError(f"Map parts leave gaps: {', '.join(str(p['path']) for p in parts)}")

    origin_x, origin_y = first["t"].c + left * res_x, first["t"].f + top * res_y
    bands = []
    for band, color in enumerate(("Red", "Green", "Blue"), start=1):
        sources = "".join(
            f'<SimpleSource><SourceFilename relativeToVRT="0">'
            f"{escape(str(Path(p['path']).resolve()))}</SourceFilename>"
            f"<SourceBand>{band}</SourceBand>"
            f'<SrcRect xOff="0" yOff="0" xSize="{p["width"]}" ySize="{p["height"]}"/>'
            f'<DstRect xOff="{p["col"]}" yOff="{p["row"]}" xSize="{p["width"]}" '
            f'ySize="{p["height"]}"/></SimpleSource>'
            for p in parts
        )
        bands.append(
            f'<VRTRasterBand dataType="Byte" band="{band}">'
            f"<ColorInterp>{color}</ColorInterp>{sources}</VRTRasterBand>"
        )
    return (
        f'<VRTDataset rasterXSize="{total_w}" rasterYSize="{total_h}">'
        f"<SRS>{escape(first['crs'].to_wkt())}</SRS>"
        f"<GeoTransform>{origin_x!r}, {res_x!r}, 0.0, {origin_y!r}, 0.0, {res_y!r}</GeoTransform>"
        f"{''.join(bands)}</VRTDataset>"
    )
