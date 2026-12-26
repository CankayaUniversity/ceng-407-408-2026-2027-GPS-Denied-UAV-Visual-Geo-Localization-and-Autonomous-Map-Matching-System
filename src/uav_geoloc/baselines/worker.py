"""HTTP worker that runs baselines on another machine, normally a Colab GPU.

A reference map is uploaded once and addressed by its checksum. Frames are sent without loss, so
a method gets exactly the same input as in a local run. Ground truth is never sent.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np

from uav_geoloc.baselines.base import (
    BaselineAdapter,
    BaselineMap,
    BaselineQuery,
    BaselineSpec,
)
from uav_geoloc.baselines.catalog import default_registry
from uav_geoloc.baselines.ours import OURS_SPEC, missing_matcher_packages, runnable_matchers
from uav_geoloc.baselines.registry import BaselineRegistry
from uav_geoloc.baselines.runner import runtime_environment, seed_torch
from uav_geoloc.http_auth import is_authorized, validate_token
from uav_geoloc.tiling import Tile

MAX_BODY_BYTES = 95_000_000  # Cloudflare tunnels refuse requests over 100 MB
_PIP_HINTS = {
    "cv2": "opencv-python-headless (--with-baselines)",
    "lightglue": "lightglue (--with-lightglue)",
    "kornia": "kornia (--with-loftr)",
    "romatch": "romatch (--with-roma)",
}


class WorkerRequestError(Exception):
    """A request the worker cannot serve, with the HTTP status to answer."""

    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


# ---------- wire format ----------


def pack_arrays(meta: Mapping[str, Any], **arrays: np.ndarray) -> bytes:
    """Pack JSON metadata and arrays into compressed ``.npz`` bytes."""
    buffer = io.BytesIO()
    fields: dict[str, Any] = {"meta": np.array(json.dumps(meta)), **arrays}
    np.savez_compressed(buffer, **fields)
    return buffer.getvalue()


def unpack_arrays(body: bytes) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Reverse :func:`pack_arrays`, without unpickling anything."""
    try:
        with np.load(io.BytesIO(body), allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        meta = json.loads(str(arrays.pop("meta").item()))
    except Exception as exc:
        raise WorkerRequestError(HTTPStatus.BAD_REQUEST, f"Malformed request: {exc}") from exc
    return meta, arrays


def map_checksum(reference: BaselineMap) -> str:
    """Identify a map by its pixels, georeferencing and tiles."""
    digest = hashlib.sha256(np.ascontiguousarray(reference.image).tobytes())
    digest.update(json.dumps(_map_meta(reference)).encode())
    digest.update(_tile_array(reference).tobytes())
    return digest.hexdigest()


def _map_meta(reference: BaselineMap) -> dict[str, Any]:
    return {
        "transform": [float(v) for v in reference.transform],
        "epsg": reference.epsg,
        "shape": list(reference.image.shape),
    }


def _tile_array(reference: BaselineMap) -> np.ndarray:
    return np.array(
        [(t.col, t.row, t.size, t.x, t.y, t.side_m) for t in reference.tiles], dtype=np.float64
    )


def pack_map(reference: BaselineMap) -> bytes:
    """Serialize a reference map."""
    return pack_arrays(_map_meta(reference), image=reference.image, tiles=_tile_array(reference))


def unpack_map(body: bytes) -> BaselineMap:
    """Deserialize a reference map."""
    meta, arrays = unpack_arrays(body)
    tiles = tuple(
        Tile(int(c), int(r), int(s), *(float(v) for v in metres))
        for c, r, s, *metres in arrays["tiles"]
    )
    return BaselineMap(arrays["image"], tuple(meta["transform"]), tiles, meta["epsg"])


def pack_query(
    baseline_id: str, options: Mapping[str, Any], query: BaselineQuery, map_id: str
) -> bytes:
    """Serialize one localization request."""
    meta = {
        "baseline_id": baseline_id,
        "options": dict(options),
        "map_id": map_id,
        "heading_deg": query.heading_deg,
        "altitude_m": query.altitude_m,
        "fov_deg": query.fov_deg,
        "prior_xy": query.prior_xy,
        "search_radius_m": query.search_radius_m,
        "seed": query.seed,
    }
    return pack_arrays(meta, image=query.image)


# ---------- worker ----------


def install_hint(registry: BaselineRegistry, spec: BaselineSpec) -> str:
    """Explain what is needed to run a baseline on this machine."""
    if not registry.has_adapter(spec.id):
        return (
            f"{spec.name} is a catalog entry without an adapter. Implement a BaselineAdapter "
            "around the authors' code and register it with BaselineRegistry.attach_factory."
        )
    needs = [_PIP_HINTS.get(name, name) for name in spec.missing_packages()]
    if spec.id == OURS_SPEC.id and not runnable_matchers():
        needs += [_PIP_HINTS[p] for p in missing_matcher_packages("superpoint_lightglue", "roma")]
    if not spec.has_required_dir():
        needs.append(f"the environment variable {spec.required_dir_env} set to the official code")
    return f"{spec.name} needs {' and '.join(needs)}" if needs else f"{spec.name} is ready"


class BaselineWorker:
    """Creates baselines on first use and localizes one frame at a time."""

    def __init__(self, registry: BaselineRegistry | None = None, *, max_maps: int = 2) -> None:
        self.registry = registry if registry is not None else default_registry()
        self._max_maps = max_maps
        self._maps: OrderedDict[str, BaselineMap] = OrderedDict()
        self._adapters: dict[tuple[str, str], BaselineAdapter] = {}
        self._lock = threading.Lock()  # one GPU, and PyTorch's random generator is shared

    def _is_ready(self, spec: BaselineSpec) -> bool:
        if self.registry.readiness(spec.id) != "local_ready":
            return False
        return spec.id != OURS_SPEC.id or bool(runnable_matchers())

    def health(self) -> dict[str, Any]:
        """List the baselines with their readiness, and describe the hardware."""
        baselines = [
            {
                "id": spec.id,
                "ready": self._is_ready(spec),
                "hint": install_hint(self.registry, spec),
            }
            for spec in self.registry.specs()
        ]
        return {
            "service": "uav-geoloc-baseline-worker",
            "environment": runtime_environment(),
            "matchers": sorted(runnable_matchers()),
            "baselines": baselines,
        }

    def store_map(self, map_id: str, body: bytes) -> None:
        """Keep an uploaded map, dropping the one used longest ago."""
        reference = unpack_map(body)
        if map_checksum(reference) != map_id:
            raise WorkerRequestError(HTTPStatus.BAD_REQUEST, "Map upload is damaged")
        with self._lock:
            self._maps[map_id] = reference
            while len(self._maps) > self._max_maps:
                self._maps.popitem(last=False)

    def localize(self, body: bytes) -> dict[str, Any]:
        """Run one baseline on one frame."""
        meta, arrays = unpack_arrays(body)
        try:
            spec = self.registry.get(str(meta["baseline_id"]))
        except KeyError as exc:
            raise WorkerRequestError(HTTPStatus.NOT_FOUND, str(exc.args[0])) from exc
        if not self._is_ready(spec):
            raise WorkerRequestError(HTTPStatus.CONFLICT, install_hint(self.registry, spec))
        with self._lock:
            reference = self._maps.get(meta["map_id"])
            if reference is None:
                raise WorkerRequestError(HTTPStatus.PRECONDITION_FAILED, "Unknown map")
            self._maps.move_to_end(meta["map_id"])
            key = (spec.id, json.dumps(meta["options"], sort_keys=True))
            if key not in self._adapters:
                self._adapters[key] = self.registry.create(spec.id, **meta["options"])
            prior = meta["prior_xy"]
            query = BaselineQuery(
                image=arrays["image"],
                heading_deg=meta["heading_deg"],
                altitude_m=meta["altitude_m"],
                fov_deg=meta["fov_deg"],
                map=reference,
                prior_xy=tuple(prior) if prior is not None else None,
                search_radius_m=meta["search_radius_m"],
                seed=meta["seed"],
            )
            seed_torch(query.seed, 0)
            return asdict(self._adapters[key].localize(query))

    def handle(self, method: str, path: str, body: bytes) -> tuple[HTTPStatus, dict[str, Any]]:
        """Answer one request."""
        try:
            if (method, path) == ("GET", "/worker/health"):
                return HTTPStatus.OK, self.health()
            if (method, path) == ("POST", "/worker/localize"):
                return HTTPStatus.OK, self.localize(body)
            if method == "POST" and path.startswith("/worker/maps/"):
                self.store_map(path.removeprefix("/worker/maps/"), body)
                return HTTPStatus.OK, {"stored": True}
            return HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"}
        except WorkerRequestError as exc:
            return exc.status, {"error": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        except Exception as exc:  # report e.g. CUDA out of memory instead of dropping the request
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"}


class BaselineWorkerServer(ThreadingHTTPServer):
    """Serves a ``BaselineWorker``; every request needs the bearer token."""

    def __init__(self, address: tuple[str, int], worker: BaselineWorker, token: str) -> None:
        self.worker = worker
        self.token = validate_token(token)
        super().__init__(address, _WorkerRequestHandler)


class _WorkerRequestHandler(BaseHTTPRequestHandler):
    server: BaselineWorkerServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _reply(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve(self, method: str) -> None:
        # Both refusals come before the body is read, so nobody can make the worker load it.
        self.close_connection = True
        if not is_authorized(self.headers.get("Authorization"), self.server.token):
            self._reply(HTTPStatus.UNAUTHORIZED, {"error": "Missing or wrong bearer token"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 <= length <= MAX_BODY_BYTES:
            self._reply(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Request is too large"})
            return
        body = self.rfile.read(length)
        self._reply(*self.server.worker.handle(method, self.path.split("?", 1)[0], body))

    def do_GET(self) -> None:
        self._serve("GET")

    def do_POST(self) -> None:
        self._serve("POST")
