"""Dual-network field definitions for Chapter 5 joint inverse PINN experiments."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from Current.Models.ModelClassTorch2 import Pinns, init_xavier


def _network_properties(hidden_layers: int, neurons: int, activation: str) -> dict[str, object]:
    return {
        "hidden_layers": int(hidden_layers),
        "neurons": int(neurons),
        "residual_parameter": 0.1,
        "kernel_regularizer": 2,
        "regularization_parameter": 0.0,
        "batch_size": 1,
        "epochs": 1,
        "activation": str(activation),
    }


class NonnegativePinnScalarField(nn.Module):
    """A scalar field MLP with a softplus output to enforce nonnegativity."""

    def __init__(
        self,
        *,
        input_dimension: int,
        hidden_layers: int,
        neurons: int,
        activation: str,
        softplus_beta: float = 4.0,
        output_offset: float = 1.0e-8,
    ) -> None:
        super().__init__()
        self.base = Pinns(
            input_dimension=int(input_dimension),
            output_dimension=1,
            network_properties=_network_properties(hidden_layers, neurons, activation),
        )
        self.softplus = nn.Softplus(beta=float(softplus_beta))
        self.output_offset = float(output_offset)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        raw = self.base(coords)
        return self.softplus(raw) + self.output_offset


class NonnegativeStructuredGridField(nn.Module):
    """A nonnegative trilinearly-interpolated 3D scalar field."""

    def __init__(
        self,
        *,
        grid_shape: tuple[int, int, int],
        softplus_beta: float = 4.0,
        output_offset: float = 1.0e-8,
        initial_value: float = 0.25,
    ) -> None:
        super().__init__()
        nx, ny, nz = (int(v) for v in grid_shape)
        if min(nx, ny, nz) < 2:
            raise ValueError("grid_shape must have all dimensions >= 2.")
        self.grid_shape = (nx, ny, nz)
        self.softplus = nn.Softplus(beta=float(softplus_beta))
        self.output_offset = float(output_offset)
        self.initial_value = float(initial_value)
        raw_init = self._inverse_softplus(
            torch.tensor(self.initial_value, dtype=torch.float32),
            beta=float(softplus_beta),
        )
        raw_grid = torch.full((1, 1, nz, ny, nx), raw_init.item(), dtype=torch.float32)
        self.raw_grid = nn.Parameter(raw_grid)

    @staticmethod
    def _inverse_softplus(values: torch.Tensor, *, beta: float) -> torch.Tensor:
        scaled = torch.clamp(beta * values, max=50.0)
        return torch.log(torch.expm1(scaled)) / beta

    def positive_grid(self) -> torch.Tensor:
        return self.softplus(self.raw_grid) + self.output_offset

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        coords = torch.clamp(coords, 0.0, 1.0)
        query = coords.reshape(1, -1, 1, 1, 3).clone()
        query[..., 0] = query[..., 0] * 2.0 - 1.0
        query[..., 1] = query[..., 1] * 2.0 - 1.0
        query[..., 2] = query[..., 2] * 2.0 - 1.0
        sampled = F.grid_sample(
            self.positive_grid(),
            query,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return sampled.reshape(-1, 1)


class JointInverseFields(nn.Module):
    """Container that owns the intensity and blackbody-radiance networks."""

    def __init__(
        self,
        *,
        intensity_hidden_layers: int,
        intensity_neurons: int,
        ib_hidden_layers: int,
        ib_neurons: int,
        activation: str,
        ib_representation: str = "mlp",
        ib_grid_shape: tuple[int, int, int] | None = None,
    ) -> None:
        super().__init__()
        self.intensity_model = Pinns(
            input_dimension=5,
            output_dimension=1,
            network_properties=_network_properties(
                intensity_hidden_layers,
                intensity_neurons,
                activation,
            )
        )
        self.ib_representation = str(ib_representation)
        if self.ib_representation == "mlp":
            self.ib_model = NonnegativePinnScalarField(
                input_dimension=3,
                hidden_layers=ib_hidden_layers,
                neurons=ib_neurons,
                activation=activation,
            )
        elif self.ib_representation == "grid":
            if ib_grid_shape is None:
                raise ValueError("ib_grid_shape is required when ib_representation='grid'.")
            self.ib_model = NonnegativeStructuredGridField(grid_shape=tuple(int(v) for v in ib_grid_shape))
        else:
            raise ValueError("ib_representation must be 'mlp' or 'grid'.")

    def intensity(self, coords_5d: torch.Tensor) -> torch.Tensor:
        return self.intensity_model(coords_5d)

    def ib(self, coords_3d: torch.Tensor) -> torch.Tensor:
        return self.ib_model(coords_3d)

    def initialize(self) -> None:
        init_xavier(self.intensity_model)
        if isinstance(self.ib_model, NonnegativePinnScalarField):
            init_xavier(self.ib_model.base)
