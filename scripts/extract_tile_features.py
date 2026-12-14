"""Tile a GeoTIFF map and save DINOv2 descriptors of every tile to an .npz file."""

import argparse
import sys
from pathlib import Path

import numpy as np

# Run from a checkout without relying on the editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uav_geoloc.features import DinoV2Extractor
from uav_geoloc.maps import load_utm_map
from uav_geoloc.tiling import ground_footprint_m, make_tiles


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("map")
    p.add_argument("output")
    p.add_argument(
        "--altitude",
        type=float,
        nargs="+",
        required=True,
        help="height above ground in metres; several values = multi-scale",
    )
    p.add_argument("--fov", type=float, required=True, help="horizontal FOV, degrees")
    p.add_argument("--model", default="dinov2_vits14")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    if not Path(args.map).is_file():
        p.error(f"map file not found: {args.map}")

    image, transform, epsg = load_utm_map(args.map)
    metres_per_pixel = abs(transform[0])
    tiles = []
    for altitude in args.altitude:
        size = round(ground_footprint_m(altitude, args.fov) / metres_per_pixel)
        tiles += make_tiles(image.shape[1], image.shape[0], size, transform)

    extractor = DinoV2Extractor(args.model)
    results: dict[str, list[np.ndarray]] = {"cls": [], "gem": []}
    for start in range(0, len(tiles), args.batch_size):
        crops = [
            image[t.row : t.row + t.size, t.col : t.col + t.size]
            for t in tiles[start : start + args.batch_size]
        ]
        for name, value in extractor(crops).items():
            results[name].append(value)
        print(f"{min(start + args.batch_size, len(tiles))}/{len(tiles)} tiles")

    np.savez_compressed(
        args.output,
        cls=np.concatenate(results["cls"]),
        gem=np.concatenate(results["gem"]),
        xy=np.array([(t.x, t.y) for t in tiles]),
        pixel_window=np.array([(t.col, t.row, t.size) for t in tiles]),
        epsg=epsg,
        model=args.model,
    )


if __name__ == "__main__":
    main()
