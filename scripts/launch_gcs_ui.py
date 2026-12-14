"""Launch the web-based GCS visualization interface backed by PyTorch DINOv2."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

from uav_geoloc.config import resolve_paths
from uav_geoloc.gcs_ui import GCSSceneEngine, create_gcs_server, make_offline_stub_extractor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--map",
        type=Path,
        default=None,
        help="GeoTIFF map path (default: <data_dir>/ornek_harita.tif if present)",
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=None,
        help="Path to precomputed tile features .npz (default: <data_dir>/karolar.npz if present)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force synthetic map mode even if a local GeoTIFF + .npz pair exists",
    )
    parser.add_argument("--map-size", type=int, default=1200, help="Synthetic map size in pixels")
    parser.add_argument("--fov", type=float, default=70.0, help="Horizontal camera FOV in degrees")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for synthetic map")
    parser.add_argument(
        "--stub",
        action="store_true",
        help="Use offline stub descriptor extractor instead of loading PyTorch DINOv2 weights",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional path to .env file")
    args = parser.parse_args()

    paths = resolve_paths(env_file=args.env_file)
    default_map = paths.data_dir / "ornek_harita.tif"
    default_features = paths.data_dir / "karolar.npz"

    map_path = (
        args.map if args.map is not None else (default_map if default_map.is_file() else None)
    )
    features_path = (
        args.features
        if args.features is not None
        else (default_features if default_features.is_file() else None)
    )

    extractor = make_offline_stub_extractor() if args.stub else None

    if not args.synthetic and map_path is not None and features_path is not None:
        print(f"Loading GeoTIFF map {map_path} + precomputed features {features_path} ...")
        engine = GCSSceneEngine.from_geotiff_and_npz(
            map_path,
            features_path,
            fov_deg=args.fov,
            extractor=extractor,
            artifacts_dir=paths.artifacts_dir,
        )
    else:
        print(f"Building synthetic map ({args.map_size}x{args.map_size} px, seed={args.seed}) ...")
        engine = GCSSceneEngine.from_synthetic(
            map_size=args.map_size,
            fov_deg=args.fov,
            seed=args.seed,
            extractor=extractor,
            artifacts_dir=paths.artifacts_dir,
        )

    server = create_gcs_server(engine, host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    print(
        f"GCS Viewer running at {url} "
        f"({engine.map_metadata.num_tiles} tiles, model={engine.model_name})"
    )
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down GCS Viewer.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
