"""GeoTIFF reading, reprojected to UTM so that errors are measured in metres."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def load_utm_map(path: str) -> tuple[np.ndarray, tuple[float, ...], int]:
    """Return (rgb array HxWx3, affine tuple, EPSG code).

    The whole map is read into memory; very large maps need windowed reads.
    """
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds

    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"{path} has no coordinate reference system")
        west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        zone = int(((west + east) / 2 + 180) // 6) + 1
        epsg = (32600 if (south + north) / 2 >= 0 else 32700) + zone
        with WarpedVRT(src, crs=f"EPSG:{epsg}", resampling=Resampling.bilinear) as vrt:
            image = np.moveaxis(vrt.read([1, 2, 3]), 0, -1)
            return image, tuple(vrt.transform)[:6], epsg
