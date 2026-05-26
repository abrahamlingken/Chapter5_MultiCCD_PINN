from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from Current.Evaluation.build_joint_inverse_temperature_comparison import _rebuild_volume


def test_rebuild_volume_roundtrip_shape() -> None:
    xs = np.array([0.25, 0.75], dtype=np.float64)
    ys = np.array([0.2, 0.8], dtype=np.float64)
    zs = np.array([0.1, 0.5, 0.9], dtype=np.float64)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="xy")
    grid = np.column_stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)])
    values = np.arange(grid.shape[0], dtype=np.float64)

    x_vals, y_vals, z_vals, volume = _rebuild_volume(grid, values)

    assert x_vals.shape == (2,)
    assert y_vals.shape == (2,)
    assert z_vals.shape == (3,)
    assert volume.shape == (2, 2, 3)
    assert np.isfinite(volume).all()
