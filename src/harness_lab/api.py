"""Convenience bridge exporting the P2 ``api`` package."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType


def load_api() -> ModuleType:
    """Import and return the ``api`` package from the repository root."""
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import api

    return api
