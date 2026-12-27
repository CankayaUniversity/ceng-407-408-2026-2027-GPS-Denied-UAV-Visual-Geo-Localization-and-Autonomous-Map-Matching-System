"""Zero-dependency HTTP server backing the web-based GCS visualization interface."""

from __future__ import annotations

import json
import os
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from uav_geoloc.data import TestSplitAccessError
from uav_geoloc.gcs_ui.backends import (
    BackendError,
    ExecutionBackend,
    LocalBackend,
    RemoteHTTPBackend,
)
from uav_geoloc.gcs_ui.colab_runtime import ColabRuntime
from uav_geoloc.gcs_ui.connection import BackendSwitch
from uav_geoloc.gcs_ui.engine import GCSSceneEngine, load_all_matchers
from uav_geoloc.gcs_ui.head2head import Head2HeadService
from uav_geoloc.gcs_ui.jobs import (
    SweepJobManager,
    compare_runs,
    export_experiment_config,
)
from uav_geoloc.http_auth import is_authorized, validate_token

STATIC_DIR = Path(__file__).resolve().parent / "static"
_DEFAULT_JOB_MANAGER = SweepJobManager()
_DEFAULT_HEAD2HEAD = Head2HeadService()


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
    job_manager: SweepJobManager | None = None,
    head2head: Head2HeadService | None = None,
    switch: BackendSwitch | None = None,
    colab: ColabRuntime | None = None,
) -> tuple[int, str, bytes]:
    """Route a GCS HTTP request to ``(status_code, content_type, body_bytes)``."""
    path = raw_path.split("?", 1)[0]
    verb = method.upper()
    manager = job_manager if job_manager is not None else _DEFAULT_JOB_MANAGER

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

    active_engine: GCSSceneEngine | None = (
        active_backend.engine if isinstance(active_backend, LocalBackend) else engine
    )

    try:
        # Always answered here, so a lost remote backend can still be left.
        control = {"/api/connection": switch, "/api/colab": colab}.get(path)
        if control is not None:
            if verb == "GET":
                return _json_response(control.describe())
            if verb == "POST":
                return _json_response(control.update(_parse_json_object(body)))
        if path.startswith("/api/tab3/"):
            return _dispatch_tab3(
                verb,
                path,
                body,
                active_backend,
                active_engine,
                manager,
                head2head if head2head is not None else _DEFAULT_HEAD2HEAD,
            )
        if verb == "GET":
            if path == "/api/state":
                return _json_response(active_backend.state())
            if path == "/api/artifacts":
                return _json_response({"artifacts": active_backend.list_artifacts()})
            if path == "/api/backend":
                return _json_response(active_backend.backend_info())
            if path == "/api/sources":
                return _json_response({"sources": active_backend.list_sources()})
            if path.startswith("/api/jobs/"):
                job_id = path[len("/api/jobs/") :].strip("/")
                job = manager.get_job(job_id) if job_id else None
                if job is None and job_id and isinstance(active_backend, RemoteHTTPBackend):
                    job = active_backend.forward("GET", f"/api/jobs/{job_id}", None)
                if job is None:
                    return _json_response(
                        {"error": f"Job not found: {job_id}"}, status=HTTPStatus.NOT_FOUND
                    )
                return _json_response(job)
            return _json_response({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

        if verb == "POST":
            if path not in (
                "/api/localize",
                "/api/scene/load",
                "/api/models/load",
                "/api/sweep",
                "/api/compare",
                "/api/export-config",
            ):
                return _json_response({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
            try:
                parsed = _parse_json_object(body)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                return _json_response(
                    {"error": f"Invalid JSON payload: {exc}"}, status=HTTPStatus.BAD_REQUEST
                )
            if path == "/api/scene/load":
                if parsed.get("async") is True and isinstance(active_backend, LocalBackend):
                    return _json_response(
                        _submit_scene_load(active_backend, parsed, manager),
                        status=HTTPStatus.ACCEPTED,
                    )
                # A remote backend gets "async" too, and answers with a job of its own.
                loaded = active_backend.load_scene(parsed)
                return _json_response(
                    loaded, status=HTTPStatus.ACCEPTED if "job_id" in loaded else HTTPStatus.OK
                )
            if path == "/api/models/load":
                if isinstance(active_backend, RemoteHTTPBackend):
                    queued = active_backend.forward(verb, path, parsed)
                else:
                    queued = manager.submit_custom(lambda _: {"models": load_all_matchers()})
                return _json_response(queued, status=HTTPStatus.ACCEPTED)
            if path == "/api/export-config":
                return _json_response(export_experiment_config(parsed))
            if path in ("/api/sweep", "/api/compare") and isinstance(
                active_backend, RemoteHTTPBackend
            ):
                accepted = HTTPStatus.ACCEPTED if path == "/api/sweep" else HTTPStatus.OK
                return _json_response(active_backend.forward(verb, path, parsed), status=accepted)
            if path == "/api/sweep":
                if active_engine is None:
                    raise ValueError("Batch sweep requires a local scene engine")
                queued = manager.submit_sweep(
                    active_engine,
                    num_frames=int(parsed.get("num_frames", 12)),
                    conditions=parsed.get("conditions"),
                    descriptors=parsed.get("descriptors"),
                    seed=int(parsed.get("seed", 0)),
                    top_k=int(parsed.get("top_k", 10)),
                    confidence_threshold=float(parsed.get("confidence_threshold", 0.0)),
                )
                return _json_response(queued, status=HTTPStatus.ACCEPTED)
            if path == "/api/compare":
                artifacts_dir = active_engine.artifacts_dir if active_engine is not None else None
                comparison = compare_runs(
                    run_a=parsed.get("run_a"),
                    run_b=parsed.get("run_b"),
                    metric=str(parsed.get("metric", "r_at_1")),
                    artifacts_dir=artifacts_dir,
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
                return _json_response(comparison)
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
    except ImportError as exc:
        # An optional matcher package is missing. The message says how to install it.
        return _json_response({"error": str(exc)}, status=HTTPStatus.NOT_IMPLEMENTED)
    except Exception as exc:  # e.g. CUDA out of memory, which would only close the connection
        traceback.print_exc()
        return _json_response(
            {"error": f"{type(exc).__name__}: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR
        )


def _submit_scene_load(
    backend: LocalBackend, params: dict[str, Any], manager: SweepJobManager
) -> dict[str, Any]:
    """Load a scene in the background. The finished scene is read from ``/api/state``."""

    def run(_: Any) -> dict[str, Any]:
        loaded = backend.load_scene(params)
        # Leave out the map image: finished jobs stay in memory.
        return {"map_name": loaded["map"]["name"], "source": loaded["source"]}

    return manager.submit_custom(run)


def _dispatch_tab3(
    verb: str,
    path: str,
    body: bytes,
    backend: ExecutionBackend,
    engine: GCSSceneEngine | None,
    manager: SweepJobManager,
    service: Head2HeadService,
) -> tuple[int, str, bytes]:
    """Serve the comparison tab, or pass it on when the whole scene runs on a remote backend."""
    route = path.removeprefix("/api/tab3/")
    expected = Head2HeadService.ROUTES.get(route)
    if expected is None:
        return _json_response({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
    if verb != expected:
        return _json_response(
            {"error": f"Method not allowed: {verb}"}, status=HTTPStatus.METHOD_NOT_ALLOWED
        )
    try:
        parsed = _parse_json_object(body) if verb == "POST" else {}
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return _json_response(
            {"error": f"Invalid JSON payload: {exc}"}, status=HTTPStatus.BAD_REQUEST
        )
    if isinstance(backend, RemoteHTTPBackend):
        payload = backend.forward(verb, path, parsed if verb == "POST" else None)
    elif engine is None:
        raise ValueError("The comparison tab needs a loaded scene")
    else:
        payload = service.handle(route, parsed, engine, manager)
    queued = verb == "POST" and "job_id" in payload
    return _json_response(payload, status=HTTPStatus.ACCEPTED if queued else HTTPStatus.OK)


_MAX_DISCARDED_BYTES = 1_000_000


class GCSHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server holding a reference to the active ``ExecutionBackend``."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: GCSSceneEngine | None = None,
        *,
        backend: ExecutionBackend | None = None,
        job_manager: SweepJobManager | None = None,
        auth_token: str | None = None,
    ) -> None:
        self.auth_token = validate_token(auth_token) if auth_token is not None else None
        if engine is None and backend is None:
            raise ValueError("Provide either engine or backend")
        # A server that is itself reached with a token must not forward to an address it is given.
        self.switch = BackendSwitch(
            backend if backend is not None else LocalBackend(engine),  # type: ignore[arg-type]
            locked=auth_token is not None,
        )
        self.colab = ColabRuntime(self.switch)
        # On Colab, the time of the last request decides when the runtime ends.
        activity_file = os.environ.get("UAV_GEOLOC_ACTIVITY_FILE")
        self.activity_file = Path(activity_file) if activity_file else None
        self.engine: GCSSceneEngine | None = (
            self.backend.engine if isinstance(self.backend, LocalBackend) else engine
        )
        self.job_manager = job_manager if job_manager is not None else SweepJobManager()
        self.head2head = Head2HeadService()
        self.index_html = load_index_html()
        super().__init__(server_address, _GCSRequestHandler)
        self.switch.own_port = int(self.server_address[1])

    def server_close(self) -> None:
        super().server_close()
        self.colab.close()

    @property
    def backend(self) -> ExecutionBackend:
        return self.switch.active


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

    def _refuse_unauthorized(self) -> bool:
        """Answer 401 if a token is required and not given."""
        token = self.server.auth_token
        if token is None or is_authorized(self.headers.get("Authorization"), token):
            if self.server.activity_file is not None:
                self.server.activity_file.touch()
            return False
        self._discard_body()
        self._write(*_json_response({"error": "Missing or wrong bearer token"}, status=401))
        return True

    def do_GET(self) -> None:
        if self._refuse_unauthorized():
            return
        status, ctype, body = dispatch_request(
            self.server.engine,
            "GET",
            self.path,
            index_html=self.server.index_html,
            backend=self.server.backend,
            job_manager=self.server.job_manager,
            head2head=self.server.head2head,
            switch=self.server.switch,
            colab=self.server.colab,
        )
        self._write(status, ctype, body)

    def _discard_body(self) -> None:
        """Read a refused request to the end, or closing the connection can drop the answer."""
        self.close_connection = True
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(max(0, min(length, _MAX_DISCARDED_BYTES)))

    def do_POST(self) -> None:
        if self._refuse_unauthorized():
            return
        if (
            self.path.split("?", 1)[0] in ("/api/connection", "/api/colab")
            and self.headers.get_content_type() != "application/json"
        ):
            # Other websites can only send this type after a CORS check, which never succeeds here.
            self._discard_body()
            self._write(*_json_response({"error": "Send application/json"}, status=415))
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        status, ctype, body = dispatch_request(
            self.server.engine,
            "POST",
            self.path,
            body=raw,
            index_html=self.server.index_html,
            backend=self.server.backend,
            job_manager=self.server.job_manager,
            head2head=self.server.head2head,
            switch=self.server.switch,
            colab=self.server.colab,
        )
        self._sync_engine()
        self._write(status, ctype, body)


def create_gcs_server(
    engine: GCSSceneEngine | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    backend: ExecutionBackend | None = None,
    job_manager: SweepJobManager | None = None,
    auth_token: str | None = None,
) -> GCSHTTPServer:
    """Create a bound ``GCSHTTPServer`` ready to ``serve_forever()``.

    With ``auth_token``, every request needs it as a bearer token.
    """
    return GCSHTTPServer(
        (host, port),
        engine=engine,
        backend=backend,
        job_manager=job_manager,
        auth_token=auth_token,
    )
