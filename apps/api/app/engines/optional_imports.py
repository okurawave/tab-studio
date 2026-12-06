"""Load optional ML/media packages without making them import-time requirements."""

from __future__ import annotations

import importlib
import importlib.util
import shutil
from types import ModuleType


def optional_module(name: str) -> ModuleType | None:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def command_available(name: str) -> bool:
    return shutil.which(name) is not None


def capability_flags() -> dict[str, bool]:
    from app.engines.ml_health import collect_ml_runtime_health

    return collect_ml_runtime_health().capabilities
