"""Switches a running GCS server between its local backend and a remote one on Colab."""

from __future__ import annotations

import ipaddress
import urllib.parse
from collections.abc import Mapping
from typing import Any

from uav_geoloc.gcs_ui.backends import (
    BackendError,
    ExecutionBackend,
    LocalBackend,
    RemoteHTTPBackend,
    clean_base_url,
)
from uav_geoloc.http_auth import validate_token

CHECK_TIMEOUT_S = 20.0
REQUEST_TIMEOUT_S = 110.0  # just above the limit of a Cloudflare tunnel, about 100 s


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class BackendSwitch:
    """Holds the active backend, and the local one to return to."""

    def __init__(self, backend: ExecutionBackend, *, locked: bool = False) -> None:
        self.active = backend
        self.locked = locked
        self.own_port: int | None = None
        self._local = backend if isinstance(backend, LocalBackend) else None

    def describe(self) -> dict[str, Any]:
        """Describe the connection without contacting it, and never include the token."""
        remote = self.active if isinstance(self.active, RemoteHTTPBackend) else None
        return {
            "connected": remote is not None,
            "url": remote.base_url if remote is not None else None,
            "switchable": not self.locked,
            "can_disconnect": remote is not None and self._local is not None and not self.locked,
        }

    def update(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Connect to ``url`` with ``token``, or disconnect if ``url`` is empty."""
        if self.locked:
            raise BackendError("This server cannot be connected to another one", status_code=403)
        url = str(params.get("url") or "").strip()
        if url:
            self._connect(url, str(params.get("token") or ""))
        else:
            self._disconnect()
        return self.describe()

    def _connect(self, url: str, token: str) -> None:
        cleaned = clean_base_url(url)
        parsed = urllib.parse.urlparse(cleaned)
        loopback = _is_loopback(parsed.hostname or "")
        if parsed.scheme != "https" and not loopback:
            raise ValueError("The address must use https://, or the token could be read on the way")
        if loopback and parsed.port == self.own_port:
            raise ValueError("This is the address of this server itself")
        try:
            checked = validate_token(token)
        except ValueError as exc:
            raise ValueError("Enter the access token printed by the Colab notebook") from exc

        # Only switch once the new backend has accepted the token.
        info = RemoteHTTPBackend(cleaned, token=checked, timeout_s=CHECK_TIMEOUT_S).backend_info()
        if not info["capabilities"]:
            raise BackendError("This address is not a GCS backend", status_code=502)
        self.active = RemoteHTTPBackend(cleaned, token=checked, timeout_s=REQUEST_TIMEOUT_S)

    def _disconnect(self) -> None:
        if self._local is None:
            raise BackendError(
                "This GUI was started with a remote backend and has no local scene. Restart it "
                "without UAV_GEOLOC_COLAB_BACKEND_URL to run locally.",
                status_code=409,
            )
        self.active = self._local
