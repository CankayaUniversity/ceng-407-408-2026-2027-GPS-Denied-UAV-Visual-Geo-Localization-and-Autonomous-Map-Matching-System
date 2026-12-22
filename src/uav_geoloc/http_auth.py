"""Bearer-token check shared by the servers that are reachable through a public tunnel."""

from __future__ import annotations

import hmac

MIN_TOKEN_LENGTH = 16


def validate_token(token: str | None) -> str:
    """Return a usable token, or raise if it is missing, short or not sendable in a header."""
    cleaned = (token or "").strip()
    if len(cleaned) < MIN_TOKEN_LENGTH:
        raise ValueError(f"UAV_GEOLOC_COLAB_TOKEN must have at least {MIN_TOKEN_LENGTH} characters")
    if not cleaned.isascii() or not cleaned.isprintable() or " " in cleaned:
        raise ValueError("UAV_GEOLOC_COLAB_TOKEN must be printable ASCII without spaces")
    return cleaned


def is_authorized(header: str | None, token: str) -> bool:
    """Check an ``Authorization`` header in constant time."""
    scheme, _, given = (header or "").partition(" ")
    return scheme.lower() == "bearer" and hmac.compare_digest(
        given.strip().encode("utf-8", "replace"), token.encode("utf-8")
    )
