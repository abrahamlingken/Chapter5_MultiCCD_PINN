from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Current.Training.train_3d_thermal_forward import _boundedness_penalty_terms


class _DummyModel(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = torch.tensor(values, dtype=torch.float32)

    def forward(self, x):
        return self.values[: x.shape[0]].unsqueeze(-1)


class _DummyPhysics:
    def apply_bc(self, x_boundary, u_boundary, model):
        del u_boundary
        return model(x_boundary).reshape(-1), torch.zeros(x_boundary.shape[0], dtype=torch.float32)


def test_boundedness_penalty_terms_penalize_negative_and_above_one_outputs():
    model = _DummyModel([-0.5, 0.2, 1.2, 0.8])
    physics = _DummyPhysics()
    x_coll = torch.zeros((2, 5), dtype=torch.float32)
    x_b = torch.zeros((2, 5), dtype=torch.float32)
    y_b = torch.zeros((2, 1), dtype=torch.float32)
    losses = _boundedness_penalty_terms(
        model=model,
        physics=physics,
        x_coll=x_coll,
        x_b=x_b,
        y_b=y_b,
        device=torch.device("cpu"),
    )
    assert float(losses["loss_negative_total"]) > 0.0
    assert float(losses["loss_above_one_total"]) > 0.0
    assert float(losses["loss_total"]) == float(
        losses["loss_negative_total"] + losses["loss_above_one_total"]
    )
    assert abs(float(losses["loss_negative_global"]) - 0.25) < 1.0e-6
    assert abs(float(losses["loss_negative_inflow"]) - 0.25) < 1.0e-6
    assert abs(float(losses["loss_negative_total"]) - 1.0) < 1.0e-6
    assert abs(float(losses["loss_above_one_global"]) - 0.04) < 1.0e-6
    assert abs(float(losses["loss_above_one_boundary"]) - 0.0) < 1.0e-6
    assert abs(float(losses["loss_above_one_total"]) - 0.054) < 1.0e-6


def test_boundedness_penalty_terms_allow_backward_when_no_violation_exists():
    class _LinearSafeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(5, 1, bias=False)
            with torch.no_grad():
                self.linear.weight.zero_()
                self.linear.weight[0, 0] = 0.1

        def forward(self, x):
            return self.linear(x)

    model = _LinearSafeModel()
    physics = _DummyPhysics()
    x_coll = torch.full((2, 5), 0.5, dtype=torch.float32)
    x_b = torch.full((2, 5), 0.5, dtype=torch.float32)
    y_b = torch.zeros((2, 1), dtype=torch.float32)
    losses = _boundedness_penalty_terms(
        model=model,
        physics=physics,
        x_coll=x_coll,
        x_b=x_b,
        y_b=y_b,
        device=torch.device("cpu"),
    )
    weighted = 0.22 * losses["loss_total"]
    weighted.backward()
    assert float(losses["loss_total"]) == 0.0
    assert model.linear.weight.grad is not None
