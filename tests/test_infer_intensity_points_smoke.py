# New file for: Chapter5_MultiCCD_PINN scaffold
"""Explicit intensity-point inference smoke test."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Utils.infer_intensity_points import infer_intensity_points


class SumModel(torch.nn.Module):
    def forward(self, inputs):
        return torch.sum(inputs, dim=1, keepdim=True)


def test_infer_intensity_points_returns_flat_array() -> None:
    model = SumModel()
    coords = np.array(
        [
            [0.1, 0.2, 0.3, 0.4, 0.5],
            [0.5, 0.4, 0.3, 0.2, 0.1],
        ],
        dtype=np.float32,
    )
    prediction = infer_intensity_points(
        model,
        coords,
        device=torch.device("cpu"),
        batch_size=1,
    )
    assert prediction.shape == (2,)
    assert np.allclose(prediction, np.sum(coords, axis=1))
