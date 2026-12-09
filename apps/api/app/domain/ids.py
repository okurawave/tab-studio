from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4


def new_id(prefix: str = "") -> str:
    """Generate a compact URL-safe unique identifier with an optional prefix."""
    token = uuid4().hex[:12]
    return f"{prefix}_{token}" if prefix else token


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()
