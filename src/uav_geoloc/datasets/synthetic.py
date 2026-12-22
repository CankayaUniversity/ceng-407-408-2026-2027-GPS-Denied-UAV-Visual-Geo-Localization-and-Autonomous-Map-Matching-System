"""Synthetic dataset adapter wrapping uav_geoloc.synthetic."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from uav_geoloc.config import DatasetConfig
from uav_geoloc.datasets.base import DatasetScene, QueryFrame
from uav_geoloc.synthetic import make_world, render_frame
from uav_geoloc.tiling import ground_footprint_m, make_tiles


class SyntheticDatasetAdapter:
    """Generates a deterministic textured world and nadir query frames in memory."""

    def load(
        self, cfg: DatasetConfig, data_dir: Path, seed: int, *, allow_test: bool = False
    ) -> DatasetScene:
        del data_dir, allow_test  # synthetic data is generated in memory
        rng = np.random.default_rng(seed)
        world = make_world(cfg.map_size, seed)
        footprint = ground_footprint_m(cfg.altitude_m, cfg.fov_deg)
        transform = (cfg.resolution_m, 0.0, 0.0, 0.0, -cfg.resolution_m, 0.0)
        tile_size = round(footprint / cfg.resolution_m)
        tiles = make_tiles(
            cfg.map_size,
            cfg.map_size,
            tile_size,
            transform,
            overlap=cfg.tile_overlap,
        )

        extent = cfg.map_size * cfg.resolution_m
        truth = rng.uniform(footprint, extent - footprint, (cfg.num_frames, 2)) * (1.0, -1.0)
        headings = rng.uniform(0.0, 360.0, cfg.num_frames)
        queries = [
            QueryFrame(
                image=render_frame(
                    world,
                    cfg.resolution_m,
                    float(e),
                    float(n),
                    float(h),
                    footprint,
                    size=cfg.frame_size,
                ),
                x=float(e),
                y=float(n),
                heading_deg=float(h),
                altitude_m=cfg.altitude_m,
                footprint_m=footprint,
            )
            for (e, n), h in zip(truth, headings, strict=True)
        ]

        return DatasetScene(
            name=cfg.name,
            split=cfg.split,
            map_image=world,
            transform=transform,
            epsg=None,
            tiles=tiles,
            queries=queries,
            footprint_m=footprint,
        )
