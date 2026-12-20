"""Build a synthetic world and flight, then measure DINOv2 tile retrieval (CLS, GeM, VLAD+PCA)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uav_geoloc.features import DinoV2Extractor, VladPCA, gem_pool, l2_normalize
from uav_geoloc.perturbations import apply_tilt_perturbation
from uav_geoloc.retrieval import TileRetriever, compute_retrieval_recall, preprocess_query
from uav_geoloc.synthetic import make_world, render_frame
from uav_geoloc.tiling import ground_footprint_m, make_tiles

RESOLUTION = 0.5  # metres per map pixel
ALTITUDE, FOV = 80.0, 70.0

# name, heading error (deg), search radius (m, None = whole map), noise sigma, brightness,
# pitch (deg), roll (deg)
CONDITIONS: list[tuple[str, float, float | None, float, float, float, float]] = [
    ("ideal", 0.0, None, 0.0, 1.0, 0.0, 0.0),
    ("heading 10", 10.0, None, 0.0, 1.0, 0.0, 0.0),
    ("heading 30", 30.0, None, 0.0, 1.0, 0.0, 0.0),
    ("brightness +20%", 0.0, None, 0.0, 1.2, 0.0, 0.0),
    ("noise 5", 0.0, None, 5.0, 1.0, 0.0, 0.0),
    ("noise 15", 0.0, None, 15.0, 1.0, 0.0, 0.0),
    ("ideal, R=500 m", 0.0, 500.0, 0.0, 1.0, 0.0, 0.0),
    ("ideal, R=250 m", 0.0, 250.0, 0.0, 1.0, 0.0, 0.0),
    ("ideal, R=100 m", 0.0, 100.0, 0.0, 1.0, 0.0, 0.0),
    ("pitch 5", 0.0, None, 0.0, 1.0, 5.0, 0.0),
    ("pitch 10", 0.0, None, 0.0, 1.0, 10.0, 0.0),
    ("roll 10", 0.0, None, 0.0, 1.0, 0.0, 10.0),
]


def extract_tokens_batched(
    extractor: DinoV2Extractor,
    images: list[np.ndarray],
    batch: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Run DINOv2 once over ``images`` and return stacked (cls_tokens, patch_tokens)."""
    cls_parts: list[np.ndarray] = []
    patch_parts: list[np.ndarray] = []
    for i in range(0, len(images), batch):
        cls_b, patch_b = extractor.forward_tokens(images[i : i + batch])
        cls_parts.append(cls_b)
        patch_parts.append(patch_b)
    return np.concatenate(cls_parts, axis=0), np.concatenate(patch_parts, axis=0)


def build_descriptors(
    cls_tokens: np.ndarray,
    patch_tokens: np.ndarray,
    vlad_models: dict[str, VladPCA],
) -> dict[str, np.ndarray]:
    """Compute L2-normalized CLS, GeM, and configured VLAD+PCA descriptors from tokens."""
    out: dict[str, np.ndarray] = {
        "cls": l2_normalize(cls_tokens),
        "gem": l2_normalize(gem_pool(patch_tokens)),
    }
    for key, model in vlad_models.items():
        out[key] = model(patch_tokens)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map-size", type=int, default=2000, help="pixels")
    p.add_argument("--frames", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--vlad-clusters", type=int, default=32, help="k-means clusters for VLAD")
    p.add_argument(
        "--vlad-dims",
        type=int,
        nargs="+",
        default=[256],
        help="PCA output dimension(s) D for VLAD (e.g. --vlad-dims 256 512)",
    )
    p.add_argument(
        "--save-vlad",
        type=Path,
        default=None,
        help="Optional .npz path to save the fitted VLAD+PCA model",
    )
    p.add_argument(
        "--load-vlad",
        type=Path,
        default=None,
        help="Optional .npz path to reload a pre-fitted VLAD+PCA model",
    )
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

    extent = args.map_size * RESOLUTION
    truth = rng.uniform(footprint, extent - footprint, (args.frames, 2)) * (1, -1)
    headings = rng.uniform(0, 360, args.frames)
    frames = [
        render_frame(world, RESOLUTION, e, n, h, footprint)
        for (e, n), h in zip(truth, headings, strict=True)
    ]

    print(f"{len(tiles)} tiles, {args.frames} frames, footprint {footprint:.0f} m")
    extractor = DinoV2Extractor()
    tile_crops = [world[t.row : t.row + t.size, t.col : t.col + t.size] for t in tiles]
    tile_cls, tile_patches = extract_tokens_batched(extractor, tile_crops)

    max_dim = max(args.vlad_dims)
    if args.load_vlad is not None:
        base_vlad = VladPCA.load(args.load_vlad)
        if base_vlad.out_dim < max_dim:
            p.error(
                f"Loaded VLAD model has out_dim={base_vlad.out_dim}, "
                f"smaller than requested {max_dim}"
            )
    else:
        base_vlad = VladPCA.fit(
            tile_patches,
            num_clusters=args.vlad_clusters,
            out_dim=max_dim,
            seed=args.seed,
        )
        if args.save_vlad is not None:
            base_vlad.save(args.save_vlad)

    vlad_models: dict[str, VladPCA] = {}
    for dim in args.vlad_dims:
        label = "vlad" if len(args.vlad_dims) == 1 else f"vlad{dim}"
        vlad_models[label] = base_vlad if dim == base_vlad.out_dim else base_vlad.with_out_dim(dim)

    index = build_descriptors(tile_cls, tile_patches, vlad_models)
    retriever = TileRetriever.from_descriptors(index, tiles)
    descriptor_keys = ("cls", "gem", *vlad_models.keys())

    print(f"{'condition':18s}{'desc':9s}{'R@1':>6s}{'R@5':>6s}{'R@10':>6s}")
    for name, heading_error, radius, sigma, gain, pitch_deg, roll_deg in CONDITIONS:
        local = np.random.default_rng(args.seed + 1)  # paired across conditions
        queries: list[np.ndarray] = []
        priors: list[tuple[float, float] | None] = []
        for frame, position, heading in zip(frames, truth, headings, strict=True):
            base_frame = (
                apply_tilt_perturbation(frame, pitch_deg=pitch_deg, roll_deg=roll_deg, fov_deg=FOV)
                if (pitch_deg != 0.0 or roll_deg != 0.0)
                else frame
            )
            noisy = base_frame * gain + local.normal(0, 1, base_frame.shape) * sigma
            noisy = np.clip(noisy, 0, 255).astype(np.uint8)
            error = heading_error * local.choice([-1, 1])
            queries.append(preprocess_query(noisy, heading + error))
            if radius is not None:  # last reliable position, up to R/2 away from the truth
                angle = float(local.uniform(0, 2 * np.pi))
                offset = radius / 2 * float(np.sqrt(local.random()))
                priors.append(
                    (
                        float(position[0] + offset * np.cos(angle)),
                        float(position[1] + offset * np.sin(angle)),
                    )
                )
            else:
                priors.append(None)
        q_cls, q_patches = extract_tokens_batched(extractor, queries)
        found = build_descriptors(q_cls, q_patches, vlad_models)
        for key in descriptor_keys:
            matches = retriever.search_batch(
                key,
                found[key],
                k=10,
                priors_xy=priors,
                search_radii_m=radius,
            )
            recall = compute_retrieval_recall(
                matches, truth, hit_radius_m=footprint / 2, ks=(1, 5, 10)
            )
            print(f"{name:18s}{key:9s}{recall[1]:6.0%}{recall[5]:6.0%}{recall[10]:6.0%}")


if __name__ == "__main__":
    main()
