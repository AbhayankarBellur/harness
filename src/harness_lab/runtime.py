"""Convenience bridge to import ``runtime.deep_agents`` from the installed package."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType


def load_deep_agents_runtime() -> ModuleType:
    """Import and return the ``runtime/deep-agents`` adapter package."""
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from runtime import deep_agents

    return deep_agents
