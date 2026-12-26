"""Build a ``DatasetScene`` from a loaded flight and its satellite map."""

from __future__ import annotations

from uav_geoloc.config import DatasetConfig
from uav_geoloc.data import FlightSequence
from uav_geoloc.datasets.base import DatasetScene, QueryFrame
from uav_geoloc.maps import load_utm_map
from uav_geoloc.tiling import make_tiles


def scene_from_flight(flight: FlightSequence, cfg: DatasetConfig) -> DatasetScene:
    """Load the map and the frames, with tiles sized to the mean query footprint.

    Photos are reduced so that their longer side is at most ``cfg.frame_size``.
    """
    absent = [path for path in flight.satellite_map_paths if not path.is_file()]
    if absent:
        raise FileNotFoundError(
            f"{cfg.name} satellite map not found: {absent[0]}. "
            "Set UAV_GEOLOC_DATA_DIR in your environment or .env file."
        )

    map_image, transform, epsg = load_utm_map(flight.satellite_map_paths)
    flight = flight.in_epsg(epsg)
    metres_per_pixel = abs(transform[0])
    selected_frames = flight.frames[:: cfg.frame_stride]
    if cfg.num_frames > 0:
        selected_frames = selected_frames[: cfg.num_frames]
    footprint_m = float(sum(f.footprint_m for f in selected_frames) / len(selected_frames))
    tile_size = round(footprint_m / metres_per_pixel)
    height, width = map_image.shape[:2]
    tiles = make_tiles(width, height, tile_size, transform, overlap=cfg.tile_overlap)

    queries = [
        QueryFrame(
            image=frame.load_image(max_side=cfg.frame_size),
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
        metadata={
            "region_id": flight.region_id,
            "terrain": flight.terrain,
            "frames_missing": flight.frames_missing,
            "frames_on_ground": flight.frames_on_ground,
        },
    )
