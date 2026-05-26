"""Joint inverse thermal radiative-transfer physics helpers for Chapter 5."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from Current.EquationModels.RadTrans3D_ThermalSingleBand import (
    RadTrans3D_ThermalSingleBandPhysics,
)


@dataclass(frozen=True)
class JointResidualStats:
    mean_abs: float
    rmse: float
    max_abs: float


class RadTrans3D_ThermalInverseJointPhysics:
    """PDE helpers for joint inversion of ``I`` and ``I_b``.

    The pure-absorption path is kept as the default zero-scattering limit.  When
    ``sigma_s`` is nonzero, the residual adds the same angular scattering
    integral used by the forward thermal model.
    """

    def __init__(self, base_physics: RadTrans3D_ThermalSingleBandPhysics) -> None:
        self.base = base_physics
        self.dev = base_physics.dev

    @property
    def has_scattering_term(self) -> bool:
        return bool(self.base.has_scattering_term)

    @property
    def residual_mode(self) -> str:
        return "absorption_scattering" if self.has_scattering_term else "pure_absorption"

    def compute_pure_absorption_residual(
        self,
        intensity_model,
        ib_model,
        coords_5d: torch.Tensor,
        *,
        scaled_residual: bool = True,
    ) -> torch.Tensor:
        coords_5d = coords_5d.detach().requires_grad_(True)
        x = coords_5d[:, 0]
        y = coords_5d[:, 1]
        z = coords_5d[:, 2]
        theta = coords_5d[:, 3]
        phi = coords_5d[:, 4]

        sin_theta = torch.sin(theta)
        cos_theta = torch.cos(theta)
        cos_phi = torch.cos(phi)
        sin_phi = torch.sin(phi)
        xi = sin_theta * cos_phi
        eta = sin_theta * sin_phi
        mu = cos_theta

        intensity = intensity_model(coords_5d).reshape(-1)
        grad_outputs = torch.ones_like(intensity)
        grad_intensity = torch.autograd.grad(
            intensity,
            coords_5d,
            grad_outputs=grad_outputs,
            create_graph=True,
            retain_graph=True,
        )[0]
        s_dot_grad = (
            xi * grad_intensity[:, 0]
            + eta * grad_intensity[:, 1]
            + mu * grad_intensity[:, 2]
        )
        kappa_val = self.base.kappa_lambda(x, y, z)
        ib_val = ib_model(coords_5d[:, :3]).reshape(-1)
        residual = s_dot_grad + kappa_val * intensity - kappa_val * ib_val
        if not scaled_residual:
            return residual
        scale = max(self.base.characteristic_residual_scale(), 1.0e-12)
        return residual / scale

    def compute_absorption_scattering_residual(
        self,
        intensity_model,
        ib_model,
        coords_5d: torch.Tensor,
        *,
        scaled_residual: bool = True,
        scattering_eval_chunk_size: int | None = None,
    ) -> torch.Tensor:
        coords_5d = coords_5d.detach().requires_grad_(True)
        x = coords_5d[:, 0]
        y = coords_5d[:, 1]
        z = coords_5d[:, 2]
        theta = coords_5d[:, 3]
        phi = coords_5d[:, 4]

        sin_theta = torch.sin(theta)
        cos_theta = torch.cos(theta)
        cos_phi = torch.cos(phi)
        sin_phi = torch.sin(phi)
        xi = sin_theta * cos_phi
        eta = sin_theta * sin_phi
        mu = cos_theta

        intensity = intensity_model(coords_5d).reshape(-1)
        grad_outputs = torch.ones_like(intensity)
        grad_intensity = torch.autograd.grad(
            intensity,
            coords_5d,
            grad_outputs=grad_outputs,
            create_graph=True,
            retain_graph=True,
        )[0]
        s_dot_grad = (
            xi * grad_intensity[:, 0]
            + eta * grad_intensity[:, 1]
            + mu * grad_intensity[:, 2]
        )

        x_const = x.detach()
        y_const = y.detach()
        z_const = z.detach()
        kappa_val = self.base.kappa_lambda(x_const, y_const, z_const)
        sigma_val = self.base.sigma_s_lambda(x_const, y_const, z_const)
        ib_val = ib_model(coords_5d[:, :3]).reshape(-1)
        scatter_val = self.base.compute_scattering_3d(
            x_const,
            y_const,
            z_const,
            theta.detach(),
            phi.detach(),
            intensity_model,
            eval_chunk_size=scattering_eval_chunk_size,
        )
        residual = (
            s_dot_grad
            + (kappa_val + sigma_val) * intensity
            - kappa_val * ib_val
            - (sigma_val / (4.0 * torch.pi)) * scatter_val
        )
        if not scaled_residual:
            return residual
        scale = max(self.base.characteristic_residual_scale(), 1.0e-12)
        return residual / scale

    def compute_residual(
        self,
        intensity_model,
        ib_model,
        coords_5d: torch.Tensor,
        *,
        scaled_residual: bool = True,
        scattering_eval_chunk_size: int | None = None,
    ) -> torch.Tensor:
        if self.has_scattering_term:
            return self.compute_absorption_scattering_residual(
                intensity_model,
                ib_model,
                coords_5d,
                scaled_residual=scaled_residual,
                scattering_eval_chunk_size=scattering_eval_chunk_size,
            )
        return self.compute_pure_absorption_residual(
            intensity_model,
            ib_model,
            coords_5d,
            scaled_residual=scaled_residual,
        )

    @staticmethod
    def residual_stats(residual: torch.Tensor) -> JointResidualStats:
        values = residual.detach().cpu().numpy().reshape(-1)
        abs_values = np.abs(values)
        return JointResidualStats(
            mean_abs=float(np.mean(abs_values)),
            rmse=float(np.sqrt(np.mean(np.square(values)))),
            max_abs=float(np.max(abs_values)),
        )

    def evaluate_true_ib(self, points_xyz: np.ndarray) -> np.ndarray:
        points = np.asarray(points_xyz, dtype=np.float64)
        with torch.no_grad():
            x = torch.tensor(points[:, 0], dtype=torch.float32, device=self.dev)
            y = torch.tensor(points[:, 1], dtype=torch.float32, device=self.dev)
            z = torch.tensor(points[:, 2], dtype=torch.float32, device=self.dev)
            values = self.base.I_b_lambda(x, y, z)
        return values.detach().cpu().numpy().astype(np.float64, copy=False)

    def evaluate_true_temperature(self, points_xyz: np.ndarray) -> np.ndarray:
        points = np.asarray(points_xyz, dtype=np.float64)
        with torch.no_grad():
            x = torch.tensor(points[:, 0], dtype=torch.float32, device=self.dev)
            y = torch.tensor(points[:, 1], dtype=torch.float32, device=self.dev)
            z = torch.tensor(points[:, 2], dtype=torch.float32, device=self.dev)
            values = self.base.T_field(x, y, z)
        return values.detach().cpu().numpy().astype(np.float64, copy=False)
