"""Stable path resolution for commands launched from any working directory."""
from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path) -> Path:
    """Resolve a project-relative path, with an optional root override."""
    value = Path(path).expanduser()
    if value.is_absolute():
        return value
    root = Path(os.environ.get("MOBILEPOSER_ROOT", PROJECT_ROOT)).expanduser()
    return (root / value).resolve()
