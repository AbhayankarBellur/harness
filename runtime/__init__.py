"""Runtime namespace exposing ``runtime.deep_agents`` from ``runtime/deep-agents``."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_deep_agents() -> ModuleType:
    module_name = "runtime.deep_agents"
    if module_name in sys.modules:
        return sys.modules[module_name]

    package_dir = Path(__file__).resolve().parent / "deep-agents"
    init_path = package_dir / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        module_name,
        init_path,
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load Deep Agents runtime from {init_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


deep_agents = _load_deep_agents()

__all__ = ["deep_agents"]
