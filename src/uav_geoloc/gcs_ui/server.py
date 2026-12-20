"""Zero-dependency HTTP server backing the web-based GCS visualization interface."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from uav_geoloc.gcs_ui.engine import GCSSceneEngine
from uav_geoloc.gcs_ui.jobs import (
    SweepJobManager,
    compare_runs,
    export_experiment_config,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_DEFAULT_JOB_MANAGER = SweepJobManager()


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
    engine: GCSSceneEngine,
    method: str,
    raw_path: str,
    body: bytes = b"",
    *,
    index_html: bytes | None = None,
    job_manager: SweepJobManager | None = None,
) -> tuple[int, str, bytes]:
    """Route a GCS HTTP request to ``(status_code, content_type, body_bytes)``."""
    path = raw_path.split("?", 1)[0]
    verb = method.upper()
    manager = job_manager if job_manager is not None else _DEFAULT_JOB_MANAGER

    if verb == "GET":
        if path in ("/", "/index.html"):
            html = index_html if index_html is not None else load_index_html()
            return int(HTTPStatus.OK), "text/html; charset=utf-8", html
        if path == "/api/state":
            return _json_response(
                {
                    "map": engine.map_metadata.to_dict(),
                    "artifacts": engine.list_artifacts(),
                }
            )
        if path == "/api/artifacts":
            return _json_response({"artifacts": engine.list_artifacts()})
        if path.startswith("/api/jobs/"):
            job_id = path[len("/api/jobs/") :].strip("/")
            job = manager.get_job(job_id) if job_id else None
            if job is None:
                return _json_response(
                    {"error": f"Job not found: {job_id}"}, status=HTTPStatus.NOT_FOUND
                )
            return _json_response(job)
        return _json_response({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

    if verb == "POST":
        if path not in ("/api/localize", "/api/sweep", "/api/compare", "/api/export-config"):
            return _json_response({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

        try:
            parsed = _parse_json_object(body)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            return _json_response(
                {"error": f"Invalid JSON payload: {exc}"}, status=HTTPStatus.BAD_REQUEST
            )

        if path == "/api/sweep":
            try:
                queued = manager.submit_sweep(
                    engine,
                    num_frames=int(parsed.get("num_frames", 12)),
                    conditions=parsed.get("conditions"),
                    descriptors=parsed.get("descriptors"),
                    seed=int(parsed.get("seed", 0)),
                    top_k=int(parsed.get("top_k", 10)),
                    confidence_threshold=float(parsed.get("confidence_threshold", 0.0)),
                )
            except (ValueError, KeyError, TypeError) as exc:
                return _json_response({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return _json_response(queued, status=HTTPStatus.ACCEPTED)

        if path == "/api/compare":
            try:
                comparison = compare_runs(
                    run_a=parsed.get("run_a"),
                    run_b=parsed.get("run_b"),
                    metric=str(parsed.get("metric", "r_at_1")),
                    artifacts_dir=engine.artifacts_dir,
                    success_a=parsed.get("success_a"),
                    success_b=parsed.get("success_b"),
                    errors_a=parsed.get("errors_a"),
                    errors_b=parsed.get("errors_b"),
                    success_threshold_m=(
                        float(parsed["success_threshold_m"])
                        if parsed.get("success_threshold_m") is not None
                        else None
                    ),
                    alpha=float(parsed.get("alpha", 0.05)),
                    tost_margin=float(parsed.get("tost_margin", 0.05)),
                )
            except FileNotFoundError as exc:
                return _json_response({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError, TypeError) as exc:
                return _json_response({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return _json_response(comparison)

        if path == "/api/export-config":
            try:
                exported = export_experiment_config(parsed)
            except (ValueError, KeyError, TypeError) as exc:
                return _json_response({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return _json_response(exported)

        def _opt_float(key: str) -> float | None:
            val = parsed.get(key)
            return float(val) if val is not None and val != "" else None

        try:
            result = engine.localize_at(
                map_col=_opt_float("map_col"),
                map_row=_opt_float("map_row"),
                heading_deg=_opt_float("heading_deg"),
                heading_error_deg=float(parsed.get("heading_error_deg", 0.0)),
                descriptor=str(parsed.get("descriptor", engine.map_metadata.descriptors[0])),
                search_radius_m=_opt_float("search_radius_m"),
                noise_sigma=float(parsed.get("noise_sigma", 0.0)),
                brightness_gain=float(parsed.get("brightness_gain", 1.0)),
                top_k=int(parsed.get("top_k", 3)),
                confidence_threshold=float(parsed.get("confidence_threshold", 0.0)),
                seed=int(parsed["seed"]) if parsed.get("seed") is not None else None,
            )
        except (ValueError, KeyError, TypeError) as exc:
            return _json_response({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

        return _json_response(result.to_dict())

    return _json_response(
        {"error": f"Method not allowed: {verb}"}, status=HTTPStatus.METHOD_NOT_ALLOWED
    )


class GCSHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server holding a reference to the active ``GCSSceneEngine``."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: GCSSceneEngine,
        *,
        job_manager: SweepJobManager | None = None,
    ) -> None:
        self.engine = engine
        self.job_manager = job_manager if job_manager is not None else SweepJobManager()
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

    def do_GET(self) -> None:
        status, ctype, body = dispatch_request(
            self.server.engine,
            "GET",
            self.path,
            index_html=self.server.index_html,
            job_manager=self.server.job_manager,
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
            job_manager=self.server.job_manager,
        )
        self._write(status, ctype, body)


def create_gcs_server(
    engine: GCSSceneEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    job_manager: SweepJobManager | None = None,
) -> GCSHTTPServer:
    """Create a bound ``GCSHTTPServer`` ready to ``serve_forever()``."""
    return GCSHTTPServer((host, port), engine, job_manager=job_manager)
