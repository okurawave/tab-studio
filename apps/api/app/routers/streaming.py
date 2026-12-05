from __future__ import annotations

import re
from pathlib import Path

from fastapi import Request
from fastapi.responses import FileResponse, Response, StreamingResponse

_RANGE = re.compile(r"bytes=(\d*)-(\d*)$")


def media_type_for(path: Path) -> str:
    suffix = path.suffix.lower()
    return {
        ".wav": "audio/wav",
        ".wave": "audio/wav",
        ".mp3": "audio/mpeg",
        ".flac": "audio/flac",
        ".ogg": "audio/ogg",
        ".m4a": "audio/mp4",
        ".aac": "audio/aac",
        ".mp4": "video/mp4",
        ".m4v": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
        ".mkv": "video/x-matroska",
        ".avi": "video/x-msvideo",
    }.get(suffix, "application/octet-stream")


def ranged_file(path: Path, request: Request, media_type: str | None = None) -> Response:
    """Serve a file, honoring a single HTTP Range request."""
    resolved_type = media_type or media_type_for(path)
    size = path.stat().st_size
    base_headers = {"Accept-Ranges": "bytes"}
    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(path, media_type=resolved_type, headers=base_headers)
    match = _RANGE.match(range_header.strip())
    if match is None or (match.group(1) == "" and match.group(2) == ""):
        return Response(status_code=416, headers={**base_headers, "Content-Range": f"bytes */{size}"})
    if match.group(1) == "":
        suffix_length = int(match.group(2))
        if suffix_length <= 0:
            return Response(status_code=416, headers={**base_headers, "Content-Range": f"bytes */{size}"})
        start = max(0, size - suffix_length)
        end = size - 1
    else:
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else size - 1
    if start >= size or start > end:
        return Response(status_code=416, headers={**base_headers, "Content-Range": f"bytes */{size}"})
    end = min(end, size - 1)
    length = end - start + 1

    def chunks():
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining > 0:
                block = handle.read(min(65536, remaining))
                if not block:
                    break
                remaining -= len(block)
                yield block

    return StreamingResponse(
        chunks(),
        status_code=206,
        media_type=resolved_type,
        headers={
            **base_headers,
            "Content-Range": f"bytes {start}-{end}/{size}",
            "Content-Length": str(length),
        },
    )
