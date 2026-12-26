"""Tile a GeoTIFF map and save DINOv2 descriptors of every tile to an .npz file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Run from a checkout without relying on the editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uav_geoloc.features import DinoV2Extractor, VladPCA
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
    p.add_argument(
        "--vlad-model",
        type=Path,
        default=None,
        help="Path to a pre-fitted VLAD+PCA .npz model to extract 'vlad' descriptors",
    )
    p.add_argument(
        "--fit-vlad",
        type=Path,
        default=None,
        help="Fit a new VLAD+PCA model on these dev tiles and save it to this .npz path",
    )
    p.add_argument("--vlad-clusters", type=int, default=32)
    p.add_argument("--vlad-dim", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if not Path(args.map).is_file():
        p.error(f"map file not found: {args.map}")
    if args.vlad_model is not None and args.fit_vlad is not None:
        p.error("Pass either --vlad-model or --fit-vlad, not both")

    image, transform, epsg = load_utm_map(args.map)
    metres_per_pixel = abs(transform[0])
    tiles = []
    for altitude in args.altitude:
        size = round(ground_footprint_m(altitude, args.fov) / metres_per_pixel)
        tiles += make_tiles(image.shape[1], image.shape[0], size, transform)

    vlad_model = VladPCA.load(args.vlad_model) if args.vlad_model is not None else None
    extractor = DinoV2Extractor(args.model, vlad=vlad_model)

    all_crops = [image[t.row : t.row + t.size, t.col : t.col + t.size] for t in tiles]
    if args.fit_vlad is not None:
        fitted = extractor.fit_vlad(
            all_crops,
            num_clusters=args.vlad_clusters,
            out_dim=args.vlad_dim,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        fitted.save(args.fit_vlad)

    results: dict[str, list[np.ndarray]] = {"cls": [], "gem": []}
    if extractor.vlad is not None:
        results["vlad"] = []

    for start in range(0, len(tiles), args.batch_size):
        crops = all_crops[start : start + args.batch_size]
        for name, value in extractor(crops).items():
            results[name].append(value)
        print(f"{min(start + args.batch_size, len(tiles))}/{len(tiles)} tiles")

    payload: dict[str, object] = {
        "cls": np.concatenate(results["cls"]),
        "gem": np.concatenate(results["gem"]),
        "xy": np.array([(t.x, t.y) for t in tiles]),
        "pixel_window": np.array([(t.col, t.row, t.size) for t in tiles]),
        "tile_side_m": np.array([t.side_m for t in tiles]),
        "epsg": epsg,
        "model": args.model,
    }
    if "vlad" in results:
        payload["vlad"] = np.concatenate(results["vlad"])
    np.savez_compressed(args.output, **payload)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
