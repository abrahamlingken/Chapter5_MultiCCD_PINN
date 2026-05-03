# New file for: Chapter5_MultiCCD_PINN scaffold
"""Project-local path helpers for the independent Chapter 5 workspace."""

from __future__ import annotations

from pathlib import Path


def get_project_root() -> Path:
    """Return the Chapter 5 project root without any parent-workspace fallback."""
    return Path(__file__).resolve().parents[2]


def get_artifacts_dir() -> Path:
    """Return the project-local artifacts directory."""
    return get_project_root() / "Artifacts"


def get_results_dir() -> Path:
    """Return the project-local results directory."""
    return get_project_root() / "Results"


def ensure_dir(path) -> Path:
    """Create a directory when needed and return it as ``Path``."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
