"""Zero-dependency HTTP server backing the web-based GCS visualization interface."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from uav_geoloc.data import TestSplitAccessError
from uav_geoloc.gcs_ui.backends import BackendError, ExecutionBackend, LocalBackend
from uav_geoloc.gcs_ui.engine import GCSSceneEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"


def load_index_html() -> bytes:
    """Read the self-contained GCS viewer HTML page."""
    return (STATIC_DIR / "index.html").read_bytes()


def _json_response(payload: Any, status: int = HTTPStatus.OK) -> tuple[int, str, bytes]:
    return int(status), "application/json; charset=utf-8", json.dumps(payload).encode("utf-8")


def _parse_json_object(body: bytes) -> dict[str, Any]:
    raw = body if body else b"{}"
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("JSON body must be an object")
    return parsed


def dispatch_request(
    engine: GCSSceneEngine | None,
    method: str,
    raw_path: str,
    body: bytes = b"",
    *,
    index_html: bytes | None = None,
    backend: ExecutionBackend | None = None,
) -> tuple[int, str, bytes]:
    """Route a GCS HTTP request to ``(status_code, content_type, body_bytes)``."""
    path = raw_path.split("?", 1)[0]
    verb = method.upper()

    if verb == "GET" and path in ("/", "/index.html"):
        html = index_html if index_html is not None else load_index_html()
        return int(HTTPStatus.OK), "text/html; charset=utf-8", html

    if backend is not None:
        active_backend: ExecutionBackend = backend
    elif engine is not None:
        active_backend = LocalBackend(engine)
    else:
        return _json_response(
            {"error": "Server has no active engine or backend"},
            status=HTTPStatus.INTERNAL_SERVER_ERROR,
        )

    try:
        if verb == "GET":
            if path == "/api/state":
                return _json_response(active_backend.state())
            if path == "/api/artifacts":
                return _json_response({"artifacts": active_backend.list_artifacts()})
            if path == "/api/backend":
                return _json_response(active_backend.backend_info())
            if path == "/api/sources":
                return _json_response({"sources": active_backend.list_sources()})
            return _json_response({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

        if verb == "POST":
            if path not in ("/api/localize", "/api/scene/load"):
                return _json_response({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
            try:
                parsed = _parse_json_object(body)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                return _json_response(
                    {"error": f"Invalid JSON payload: {exc}"}, status=HTTPStatus.BAD_REQUEST
                )
            if path == "/api/scene/load":
                return _json_response(active_backend.load_scene(parsed))
            return _json_response(active_backend.localize(parsed))

        return _json_response(
            {"error": f"Method not allowed: {verb}"}, status=HTTPStatus.METHOD_NOT_ALLOWED
        )
    except TestSplitAccessError as exc:
        return _json_response({"error": str(exc)}, status=HTTPStatus.FORBIDDEN)
    except FileNotFoundError as exc:
        return _json_response({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
    except BackendError as exc:
        status_code = (
            exc.status_code if exc.status_code is not None else int(HTTPStatus.BAD_GATEWAY)
        )
        return _json_response({"error": str(exc)}, status=status_code)
    except (ValueError, KeyError, TypeError) as exc:
        return _json_response({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


class GCSHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server holding a reference to the active ``ExecutionBackend``."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: GCSSceneEngine | None = None,
        *,
        backend: ExecutionBackend | None = None,
    ) -> None:
        if engine is None and backend is None:
            raise ValueError("Provide either engine or backend")
        self.backend: ExecutionBackend = (
            backend if backend is not None else LocalBackend(engine)  # type: ignore[arg-type]
        )
        self.engine: GCSSceneEngine | None = (
            self.backend.engine if isinstance(self.backend, LocalBackend) else engine
        )
        self.index_html = load_index_html()
        super().__init__(server_address, _GCSRequestHandler)


class _GCSRequestHandler(BaseHTTPRequestHandler):
    server: GCSHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _write(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _sync_engine(self) -> None:
        if isinstance(self.server.backend, LocalBackend):
            self.server.engine = self.server.backend.engine

    def do_GET(self) -> None:
        status, ctype, body = dispatch_request(
            self.server.engine,
            "GET",
            self.path,
            index_html=self.server.index_html,
            backend=self.server.backend,
        )
        self._write(status, ctype, body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        status, ctype, body = dispatch_request(
            self.server.engine,
            "POST",
            self.path,
            body=raw,
            index_html=self.server.index_html,
            backend=self.server.backend,
        )
        self._sync_engine()
        self._write(status, ctype, body)


def create_gcs_server(
    engine: GCSSceneEngine | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    backend: ExecutionBackend | None = None,
) -> GCSHTTPServer:
    """Create a bound ``GCSHTTPServer`` ready to ``serve_forever()``."""
    return GCSHTTPServer((host, port), engine=engine, backend=backend)
