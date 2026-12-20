"""UAV-VisLoc dataset adapter bridging UAVVisLocDataset to DatasetScene."""

from __future__ import annotations

from pathlib import Path

from uav_geoloc.config import DatasetConfig
from uav_geoloc.data import UAVVisLocDataset
from uav_geoloc.datasets.base import DatasetScene, QueryFrame
from uav_geoloc.maps import load_utm_map
from uav_geoloc.tiling import make_tiles

DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parents[3] / "configs" / "uav_visloc_splits.yaml"


class UAVVisLocDatasetAdapter:
    """Loads a UAV-VisLoc split region as a ``DatasetScene`` with test-split protection."""

    def load(
        self,
        cfg: DatasetConfig,
        data_dir: Path,
        seed: int,
        *,
        allow_test: bool = False,
    ) -> DatasetScene:
        del seed  # UAV-VisLoc frames are deterministic sequential flights
        if cfg.map_path is None:
            manifest_path = DEFAULT_MANIFEST_PATH
        else:
            raw_path = Path(cfg.map_path)
            manifest_path = raw_path if raw_path.is_absolute() else data_dir / raw_path
        dataset = UAVVisLocDataset.from_manifest_path(
            data_dir=data_dir,
            manifest_path=manifest_path,
            verify_files=True,
        )
        regions = dataset.list_regions(cfg.split, allow_test=allow_test)
        if not regions:
            raise ValueError(f"No UAV-VisLoc regions found for split {cfg.split!r}")

        flight = dataset.load_flight(regions[0], allow_test=allow_test)
        if not flight.satellite_map_path.is_file():
            raise FileNotFoundError(
                f"UAV-VisLoc satellite map not found: {flight.satellite_map_path}. "
                "Set UAV_GEOLOC_DATA_DIR in your environment or .env file."
            )

        map_image, transform, epsg = load_utm_map(str(flight.satellite_map_path))
        metres_per_pixel = abs(transform[0])
        selected_frames = flight.frames[: cfg.num_frames] if cfg.num_frames > 0 else flight.frames
        footprint_m = float(sum(f.footprint_m for f in selected_frames) / len(selected_frames))
        tile_size = round(footprint_m / metres_per_pixel)
        height, width = map_image.shape[:2]
        tiles = make_tiles(width, height, tile_size, transform, overlap=cfg.tile_overlap)

        queries = [
            QueryFrame(
                image=frame.load_image(),
                x=frame.x,
                y=frame.y,
                heading_deg=frame.heading_deg,
                altitude_m=frame.altitude_m,
                footprint_m=frame.footprint_m,
            )
            for frame in selected_frames
        ]

        return DatasetScene(
            name=cfg.name,
            split=cfg.split,
            map_image=map_image,
            transform=transform,
            epsg=epsg,
            tiles=tiles,
            queries=queries,
            footprint_m=footprint_m,
        )
