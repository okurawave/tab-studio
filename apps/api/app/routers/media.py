"""HTTP Range-capable media streaming router (`GET /api/projects/{project_id}/media/{asset}`)."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from app.storage.repository import MEDIA_ASSETS, ProjectRepository

router = APIRouter(tags=["media"])

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_CHUNK_SIZE = 64 * 1024


def _parse_range_header(range_header: str, file_size: int) -> tuple[int, int]:
    """Parse a single HTTP byte range header into inclusive `(start, end)` bounds."""
    match = _RANGE_RE.match(range_header.strip())
    if not match:
        raise ValueError("Unsupported Range header syntax")
    start_str, end_str = match.group(1), match.group(2)
    if not start_str and not end_str:
        raise ValueError("Empty Range header")

    if not start_str:
        # Suffix range: bytes=-500 (last 500 bytes)
        suffix_len = int(end_str)
        if suffix_len <= 0:
            raise ValueError("Invalid suffix range")
        start = max(0, file_size - suffix_len)
        end = file_size - 1
    else:
        start = int(start_str)
        end = int(end_str) if end_str else file_size - 1
        if start >= file_size or start < 0:
            raise ValueError("Range start out of bounds")
        if end < start:
            raise ValueError("Range end before start")
        end = min(end, file_size - 1)

    return start, end


def _iter_file_range(path: Path, start: int, end: int) -> Iterator[bytes]:
    remaining = end - start + 1
    with path.open("rb") as handle:
        handle.seek(start)
        while remaining > 0:
            chunk = handle.read(min(_CHUNK_SIZE, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


@router.get("/projects/{project_id}/media/{asset}")
def stream_media(project_id: str, asset: str, request: Request) -> Response:
    if asset not in MEDIA_ASSETS:
        raise HTTPException(status_code=404, detail=f"Unknown media asset: {asset}")

    repo: ProjectRepository = request.app.state.repository
    try:
        path, content_type = repo.resolve_media_path(project_id, asset)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (FileNotFoundError, KeyError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    file_size = path.stat().st_size
    range_header = request.headers.get("range")

    if range_header and file_size > 0:
        try:
            start, end = _parse_range_header(range_header, file_size)
        except ValueError:
            return Response(
                status_code=416,
                headers={
                    "Content-Range": f"bytes */{file_size}",
                    "Accept-Ranges": "bytes",
                },
            )
        content_length = end - start + 1
        headers = {
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(content_length),
            "Cache-Control": "no-cache",
        }
        return StreamingResponse(
            _iter_file_range(path, start, end),
            status_code=206,
            media_type=content_type,
            headers=headers,
        )

    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(file_size),
        "Cache-Control": "no-cache",
    }
    if file_size == 0:
        return Response(content=b"", status_code=200, media_type=content_type, headers=headers)

    return StreamingResponse(
        _iter_file_range(path, 0, file_size - 1),
        status_code=200,
        media_type=content_type,
        headers=headers,
    )
