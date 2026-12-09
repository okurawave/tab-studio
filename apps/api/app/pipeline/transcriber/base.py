from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from app.domain.models import RawNoteEvent


@dataclass(frozen=True)
class TranscriberMeta:
    id: str
    name: str
    kind: str  # "oss" | "dsp" | "custom"
    available: bool
    device: str
    description: str

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "available": self.available,
            "device": self.device,
            "description": self.description,
        }


@runtime_checkable
class TranscriberBackend(Protocol):
    id: str
    name: str
    kind: str
    description: str

    def is_available(self) -> bool: ...

    def preferred_device(self) -> str: ...

    def transcribe(
        self,
        guitar_wav_path: Path | str,
        prefer_gpu: bool = True,
    ) -> tuple[list[RawNoteEvent], str]: ...
