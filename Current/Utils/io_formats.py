# New file for: Chapter5_MultiCCD_PINN Stage 1C.A
"""Shared I/O formats for Chapter 5 observation and metadata artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


REQUIRED_RAY_FIELDS = (
    "camera_id",
    "pixel_id",
    "rb_x",
    "rb_y",
    "rb_z",
    "theta",
    "phi",
    "dir_x",
    "dir_y",
    "dir_z",
)

STAGE1C_OBSERVATION_FIELDS = (
    "camera_id",
    "pixel_id",
    "ray_id",
    "rb_x",
    "rb_y",
    "rb_z",
    "theta",
    "phi",
    "dir_x",
    "dir_y",
    "dir_z",
    "wavelength_nm",
    "preset_name",
    "case_name",
)


def validate_ray_table_fields(ray_table: dict[str, object], required_fields) -> None:
    """Validate that a ray table carries the required field set."""
    missing = [field for field in required_fields if field not in ray_table]
    if missing:
        raise KeyError(f"Missing required ray-table fields: {', '.join(missing)}")


def save_ray_table_npz(out_path, required_fields=None, **ray_table) -> Path:
    """Save a ray table with a configurable required-field set."""
    if required_fields is None:
        required_fields = REQUIRED_RAY_FIELDS
    validate_ray_table_fields(ray_table, required_fields)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: np.asarray(value) for name, value in ray_table.items()}
    np.savez_compressed(out_path, **arrays)
    return out_path


def save_json(data, out_path) -> Path:
    """Save JSON metadata with UTF-8 encoding."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    return out_path


def load_ray_table_npz(path) -> dict[str, np.ndarray]:
    """Load a compressed ray table and return a plain dict of arrays."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as payload:
        return {name: np.asarray(payload[name]) for name in payload.files}


def load_json(path):
    """Load JSON metadata from disk."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
