"""Build a synthetic world and flight, then measure DINOv2 tile retrieval."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uav_geoloc.features import DinoV2Extractor
from uav_geoloc.synthetic import align_north, make_world, render_frame
from uav_geoloc.tiling import ground_footprint_m, make_tiles

RESOLUTION = 0.5  # metres per map pixel
ALTITUDE, FOV = 80.0, 70.0

# name, heading error (deg), search radius (m, None = whole map), noise sigma, brightness
CONDITIONS = [
    ("ideal", 0, None, 0, 1.0),
    ("heading 10", 10, None, 0, 1.0),
    ("heading 30", 30, None, 0, 1.0),
    ("brightness +20%", 0, None, 0, 1.2),
    ("noise 5", 0, None, 5, 1.0),
    ("noise 15", 0, None, 15, 1.0),
    ("ideal, R=250 m", 0, 250, 0, 1.0),
    ("ideal, R=100 m", 0, 100, 0, 1.0),
]


def describe(
    extractor: DinoV2Extractor, images: list[np.ndarray], batch: int = 16
) -> dict[str, np.ndarray]:
    parts = [extractor(images[i : i + batch]) for i in range(0, len(images), batch)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map-size", type=int, default=2000, help="pixels")
    p.add_argument("--frames", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    world = make_world(args.map_size, args.seed)
    footprint = ground_footprint_m(ALTITUDE, FOV)
    tiles = make_tiles(
        args.map_size,
        args.map_size,
        round(footprint / RESOLUTION),
        (RESOLUTION, 0, 0, 0, -RESOLUTION, 0),
    )
    xy = np.array([(t.x, t.y) for t in tiles])

    extent = args.map_size * RESOLUTION
    truth = rng.uniform(footprint, extent - footprint, (args.frames, 2)) * (1, -1)
    headings = rng.uniform(0, 360, args.frames)
    frames = [
        render_frame(world, RESOLUTION, e, n, h, footprint)
        for (e, n), h in zip(truth, headings, strict=True)
    ]

    print(f"{len(tiles)} tiles, {args.frames} frames, footprint {footprint:.0f} m")
    extractor = DinoV2Extractor()
    index = describe(
        extractor, [world[t.row : t.row + t.size, t.col : t.col + t.size] for t in tiles]
    )

    print(f"{'condition':18s}{'desc':5s}{'R@1':>6s}{'R@5':>6s}")
    for name, heading_error, radius, sigma, gain in CONDITIONS:
        local = np.random.default_rng(args.seed + 1)  # paired across conditions
        queries, priors = [], []
        for frame, position, heading in zip(frames, truth, headings, strict=True):
            noisy = frame * gain + local.normal(0, 1, frame.shape) * sigma
            noisy = np.clip(noisy, 0, 255).astype(np.uint8)
            error = heading_error * local.choice([-1, 1])
            queries.append(align_north(noisy, heading + error))
            if radius:  # last reliable position, up to R/2 away from the truth
                angle = local.uniform(0, 2 * np.pi)
                offset = radius / 2 * np.sqrt(local.random())
                priors.append(position + offset * np.array([np.cos(angle), np.sin(angle)]))
        found = describe(extractor, queries)
        for key in ("cls", "gem"):
            similarity = found[key] @ index[key].T
            if radius:
                distance = np.linalg.norm(xy[None] - np.array(priors)[:, None], axis=2)
                similarity[distance > radius] = -np.inf
            top = np.argsort(-similarity, axis=1)[:, :5]
            hit = np.linalg.norm(xy[top] - truth[:, None], axis=2) <= footprint / 2
            print(f"{name:18s}{key:5s}{hit[:, 0].mean():6.0%}{hit.any(1).mean():6.0%}")


if __name__ == "__main__":
    main()
