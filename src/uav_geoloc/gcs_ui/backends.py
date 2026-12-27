"""Pluggable execution backends (local CPU/CUDA and remote Colab HTTP proxy)."""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Protocol, runtime_checkable

from uav_geoloc.baselines.ours import MATCHER_PACKAGES, missing_matcher_packages
from uav_geoloc.gcs_ui.engine import (
    VALID_STAGE3_MATCHERS,
    VALID_STAGE4_POSES,
    GCSSceneEngine,
)
from uav_geoloc.gcs_ui.saved_files import lost_file_errors, lost_files
from uav_geoloc.gcs_ui.sources import DataSourceRegistry


class BackendError(RuntimeError):
    """Raised when a remote or local execution backend call fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def clean_base_url(base_url: str) -> str:
    """Validate a remote server's address and drop a trailing slash."""
    cleaned = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"Remote backend URL must use http:// or https:// with a host, got {base_url!r}"
        )
    return cleaned


def request_json(
    base_url: str,
    method: str,
    path: str,
    data: bytes | None,
    *,
    headers: dict[str, str],
    timeout_s: float,
    name: str,
) -> dict[str, Any]:
    """Send a request and return its JSON object, or raise ``BackendError`` with a status code."""
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        # Cloudflare tunnels may refuse urllib's default user agent.
        headers={"User-Agent": "uav-geoloc", **headers},
        method=method.upper(),
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.reason
        try:
            err_body = exc.read()
            parsed_err = json.loads(err_body.decode("utf-8"))
            if isinstance(parsed_err, dict) and "error" in parsed_err:
                detail = str(parsed_err["error"])
        except Exception:
            pass
        raise BackendError(
            f"{name} {method} {path} failed with HTTP {exc.code}: {detail}",
            status_code=int(exc.code),
        ) from exc
    except (TimeoutError, urllib.error.URLError) as exc:
        is_timeout = isinstance(exc, TimeoutError) or (
            isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError)
        )
        status = 504 if is_timeout else 502
        reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        raise BackendError(
            f"{name} {method} {path} unreachable: {reason}",
            status_code=status,
        ) from exc

    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BackendError(
            f"{name} {method} {path} returned invalid JSON: {exc}",
            status_code=502,
        ) from exc
    if not isinstance(decoded, dict):
        raise BackendError(
            f"{name} {method} {path} returned non-object JSON payload",
            status_code=502,
        )
    return decoded


def _detect_local_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _opt_float(payload: dict[str, Any], key: str) -> float | None:
    val = payload.get(key)
    return float(val) if val is not None and val != "" else None


def _opt_int(payload: dict[str, Any], key: str) -> int | None:
    val = payload.get(key)
    return int(val) if val is not None and val != "" else None


def _opt_bool(payload: dict[str, Any], key: str, default: bool = False) -> bool:
    val = payload.get(key)
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        lowered = val.strip().lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
    return bool(val)


@runtime_checkable
class ExecutionBackend(Protocol):
    """Common interface implemented by local execution and remote Colab HTTP proxy backends."""

    @property
    def mode(self) -> str: ...

    def backend_info(self) -> dict[str, Any]: ...

    def list_sources(self) -> list[dict[str, Any]]: ...

    def load_scene(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def localize(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def state(self) -> dict[str, Any]: ...

    def list_artifacts(self) -> list[dict[str, Any]]: ...


class LocalBackend:
    """Executes map loading, FAISS retrieval, and Stages 1-5 localization in-process."""

    def __init__(
        self,
        engine: GCSSceneEngine,
        *,
        registry: DataSourceRegistry | None = None,
        allow_test: bool = False,
        device: str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.engine = engine
        self.registry = (
            registry
            if registry is not None
            else DataSourceRegistry(artifacts_dir=engine.artifacts_dir)
        )
        self.allow_test = allow_test
        self._device = device if device is not None else _detect_local_device()

    @property
    def mode(self) -> str:
        return "local"

    @property
    def device(self) -> str:
        return self._device

    def backend_info(self) -> dict[str, Any]:
        """Return active backend mode, compute device, and pipeline capabilities."""
        return {
            "mode": "local",
            "device": self._device,
            "remote_url": None,
            "lost_files": lost_files(),
            "lost_file_errors": lost_file_errors(),
            "capabilities": {
                "faiss": True,
                "vlad": True,
                "tilt_blur": True,
                "rf_sim": True,
                "stage3_matchers": list(VALID_STAGE3_MATCHERS),
                "stage4_pose": list(VALID_STAGE4_POSES),
                "missing_packages": {
                    name: package
                    for name, package in MATCHER_PACKAGES.items()
                    if missing_matcher_packages(name)
                },
                "perturbation_strip": True,
                "scene_load": True,
                "allow_test": self.allow_test,
            },
        }

    def list_sources(self) -> list[dict[str, Any]]:
        """List registered local data sources and their readiness status."""
        return self.registry.list_sources()

    def load_scene(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Load a new ``GCSSceneEngine`` and swap it in atomically."""
        source = str(payload.get("source", "synthetic"))
        raw_params = payload.get("params")
        if raw_params is None:
            params: dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = dict(raw_params)
        else:
            raise ValueError("'params' must be a JSON object")

        raw_desc = payload.get("descriptors")
        descriptors: list[str] | None
        if raw_desc is None:
            descriptors = None
        elif isinstance(raw_desc, list):
            descriptors = [str(d) for d in raw_desc]
        else:
            raise ValueError("'descriptors' must be a list of descriptor names")

        use_stub = _opt_bool(payload, "use_stub", default=True)
        new_engine = self.registry.load_scene(
            source,
            params=params,
            descriptors=descriptors,
            use_stub=use_stub,
            allow_test=self.allow_test,
        )
        with self._lock:
            self.engine = new_engine
        return {
            "map": new_engine.map_metadata.to_dict(),
            "source": self.registry.get_source_info(source),
            "backend": self.backend_info(),
        }

    def localize(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run a single live localization query against the active ``GCSSceneEngine``."""
        with self._lock:
            engine = self.engine
        default_desc = engine.map_metadata.descriptors[0]
        result = engine.localize_at(
            map_col=_opt_float(payload, "map_col"),
            map_row=_opt_float(payload, "map_row"),
            heading_deg=_opt_float(payload, "heading_deg"),
            heading_error_deg=float(payload.get("heading_error_deg", 0.0)),
            descriptor=str(payload.get("descriptor", default_desc)),
            search_radius_m=_opt_float(payload, "search_radius_m"),
            noise_sigma=float(payload.get("noise_sigma", 0.0)),
            brightness_gain=float(payload.get("brightness_gain", 1.0)),
            top_k=int(payload.get("top_k", 3)),
            confidence_threshold=float(payload.get("confidence_threshold", 0.0)),
            seed=_opt_int(payload, "seed"),
            pitch_deg=float(payload.get("pitch_deg", 0.0)),
            roll_deg=float(payload.get("roll_deg", 0.0)),
            defocus_blur_sigma=float(payload.get("defocus_blur_sigma", 0.0)),
            motion_blur_px=float(payload.get("motion_blur_px", 0.0)),
            motion_blur_angle_deg=float(payload.get("motion_blur_angle_deg", 0.0)),
            speed_mps=float(payload.get("speed_mps", 0.0)),
            exposure_s=float(payload.get("exposure_s", 0.0)),
            snr_db=_opt_float(payload, "snr_db"),
            packet_loss_prob=float(payload.get("packet_loss_prob", 0.0)),
            frames_since_fix=int(payload.get("frames_since_fix", 0)),
            transmission_interval_s=float(payload.get("transmission_interval_s", 0.0)),
            max_speed_mps=float(payload.get("max_speed_mps", 0.0)),
            altitude_error_m=float(payload.get("altitude_error_m", 0.0)),
            stage3_matcher=str(payload.get("stage3_matcher", "none")),
            stage4_pose=str(payload.get("stage4_pose", "none")),
            include_perturbation_strip=_opt_bool(payload, "include_perturbation_strip", False),
        )
        return result.to_dict()

    def state(self) -> dict[str, Any]:
        """Return active map metadata, discovered experiment artifacts, and backend info."""
        with self._lock:
            engine = self.engine
        return {
            "map": engine.map_metadata.to_dict(),
            "artifacts": engine.list_artifacts(),
            "backend": self.backend_info(),
        }

    def list_artifacts(self) -> list[dict[str, Any]]:
        """Return saved experiment runs discovered under ``artifacts_dir``."""
        with self._lock:
            engine = self.engine
        return engine.list_artifacts()


class RemoteHTTPBackend:
    """Stdlib ``urllib.request`` proxy to a live ``uav_geoloc.gcs_ui.server`` on Google Colab."""

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        cleaned = clean_base_url(base_url)
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s!r}")

        self.base_url = cleaned
        env_token = os.environ.get("UAV_GEOLOC_COLAB_TOKEN")
        self._token = token if token is not None else (env_token if env_token else None)
        self.timeout_s = float(timeout_s)

    @property
    def mode(self) -> str:
        return "remote_colab"

    def _headers(self, *, has_body: bool) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if has_body:
            headers["Content-Type"] = "application/json"
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        data = request_json(
            self.base_url,
            method,
            path,
            json.dumps(payload).encode("utf-8") if payload is not None else None,
            headers=self._headers(has_body=payload is not None),
            timeout_s=self.timeout_s,
            name="Remote backend",
        )
        if isinstance(data.get("backend"), dict):
            data = {**data, "backend": self._seen_from_here(data["backend"])}
        return data

    def backend_info(self) -> dict[str, Any]:
        """Fetch remote backend metadata and report ``remote_colab`` proxy mode."""
        return self._seen_from_here(self._request_json("GET", "/api/backend"))

    def _seen_from_here(self, remote: dict[str, Any]) -> dict[str, Any]:
        """Turn the remote server's description of itself, which says "local", into ours."""
        return {
            "mode": "remote_colab",
            "device": str(remote.get("device", "cpu")),
            "remote_url": self.base_url,
            "lost_files": list(remote.get("lost_files", [])),
            "lost_file_errors": dict(remote.get("lost_file_errors", {})),
            "capabilities": dict(remote.get("capabilities", {})),
        }

    def list_sources(self) -> list[dict[str, Any]]:
        """Fetch data sources reported by the remote Colab backend."""
        data = self._request_json("GET", "/api/sources")
        raw_sources = data.get("sources", [])
        if not isinstance(raw_sources, list):
            raise BackendError(
                "Remote /api/sources returned malformed 'sources' list", status_code=502
            )
        return [dict(item) for item in raw_sources if isinstance(item, dict)]

    def load_scene(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Proxy ``POST /api/scene/load`` to the remote Colab backend."""
        return self._request_json("POST", "/api/scene/load", payload=payload)

    def localize(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Proxy ``POST /api/localize`` to the remote Colab backend."""
        return self._request_json("POST", "/api/localize", payload=payload)

    def state(self) -> dict[str, Any]:
        """Proxy ``GET /api/state`` to the remote Colab backend."""
        return self._request_json("GET", "/api/state")

    def forward(self, method: str, path: str, payload: dict[str, Any] | None) -> dict[str, Any]:
        """Send any other API request to the remote Colab backend."""
        return self._request_json(method, path, payload=payload)

    def list_artifacts(self) -> list[dict[str, Any]]:
        """Proxy ``GET /api/artifacts`` to the remote Colab backend."""
        data = self._request_json("GET", "/api/artifacts")
        raw_artifacts = data.get("artifacts", [])
        if not isinstance(raw_artifacts, list):
            raise BackendError(
                "Remote /api/artifacts returned malformed 'artifacts' list",
                status_code=502,
            )
        return [dict(item) for item in raw_artifacts if isinstance(item, dict)]
