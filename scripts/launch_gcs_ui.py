"""Launch the web-based GCS visualization interface (local or Colab HTTP proxy)."""

from __future__ import annotations

import argparse
import os
import webbrowser
from pathlib import Path

from uav_geoloc.config import resolve_paths
from uav_geoloc.gcs_ui import (
    DataSourceRegistry,
    ExecutionBackend,
    GCSSceneEngine,
    LocalBackend,
    RemoteHTTPBackend,
    create_gcs_server,
    make_offline_stub_extractor,
)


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
    parser.add_argument(
        "--colab-url",
        type=str,
        default=None,
        help=(
            "Optional URL of a live uav_geoloc.gcs_ui.server running on Google Colab "
            "(defaults to UAV_GEOLOC_COLAB_BACKEND_URL env var if set)"
        ),
    )
    parser.add_argument(
        "--colab-timeout",
        type=float,
        default=60.0,
        help="HTTP timeout in seconds when proxying requests to --colab-url",
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Explicitly unlock held-out test split loading (off by default)",
    )
    parser.add_argument(
        "--require-token",
        action="store_true",
        help="Refuse requests without the bearer token from UAV_GEOLOC_COLAB_TOKEN",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional path to .env file")
    args = parser.parse_args()

    paths = resolve_paths(env_file=args.env_file)
    colab_url = args.colab_url or os.environ.get("UAV_GEOLOC_COLAB_BACKEND_URL")
    colab_token = os.environ.get("UAV_GEOLOC_COLAB_TOKEN")
    auth_token = (colab_token or "") if args.require_token else None

    backend: ExecutionBackend
    if colab_url:
        print(f"Proxying GCS API requests to remote Colab backend: {colab_url}")
        backend = RemoteHTTPBackend(
            colab_url,
            token=colab_token,
            timeout_s=args.colab_timeout,
        )
        server = create_gcs_server(
            None, host=args.host, port=args.port, backend=backend, auth_token=auth_token
        )
        summary = f"mode=remote_colab, remote={colab_url}"
    else:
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
            print(
                f"Building synthetic map ({args.map_size}x{args.map_size} px, seed={args.seed}) ..."
            )
            engine = GCSSceneEngine.from_synthetic(
                map_size=args.map_size,
                fov_deg=args.fov,
                seed=args.seed,
                extractor=extractor,
                artifacts_dir=paths.artifacts_dir,
            )

        registry = DataSourceRegistry(
            data_dir=paths.data_dir,
            artifacts_dir=paths.artifacts_dir,
            cache_dir=paths.cache_dir,
            map_cache_dir=paths.map_cache_dir,
        )
        backend = LocalBackend(engine, registry=registry, allow_test=args.allow_test)
        server = create_gcs_server(
            engine, host=args.host, port=args.port, backend=backend, auth_token=auth_token
        )
        summary = f"{engine.map_metadata.num_tiles} tiles, model={engine.model_name}"

    url = f"http://{args.host}:{args.port}"
    print(f"GCS Viewer running at {url} ({summary})")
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
