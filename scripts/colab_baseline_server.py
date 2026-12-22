"""Serve baselines to Tab 3 of the GCS interface from a GPU machine, normally Google Colab.

The bearer token is read from ``UAV_GEOLOC_COLAB_TOKEN`` (environment or ``.env``), never from the
command line. Models are loaded when a baseline is first used.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from uav_geoloc.baselines.worker import BaselineWorker, BaselineWorkerServer
from uav_geoloc.config import resolve_paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Keep the default behind a tunnel")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--env-file", type=Path, default=None, help="Optional path to .env file")
    parser.add_argument("--list", action="store_true", help="Show what is ready and exit")
    args = parser.parse_args(argv)

    paths = resolve_paths(env_file=args.env_file)
    worker = BaselineWorker()
    health = worker.health()
    print(f"GPU: {health['environment']['gpu'] or 'none'}")
    for item in health["baselines"]:
        print(f"  {'ready  ' if item['ready'] else 'missing'} {item['id']:20s} {item['hint']}")
    if args.list:
        return 0

    try:
        server = BaselineWorkerServer((args.host, args.port), worker, paths.colab_token or "")
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Baseline worker running on http://{args.host}:{server.server_address[1]}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
