# Derived from: Chapter5_MultiCCD_PINN/Current/EquationModels/_baseline_RadTrans3D_Complex.py
"""Stage 1B.2 single-band thermal radiative-transfer physics for Chapter 5.

This module keeps the reusable Chapter 4 engineering skeleton:
- discrete-ordinates quadrature setup
- HG phase-function support
- vectorized scattering integration scaffolding
- collocation and boundary sampling
- boundary helper logic

Stage 1B.2 keeps the Chapter 5 single-band thermal form

    s . grad I_lambda + (kappa_lambda + sigma_s,lambda) I_lambda
        = kappa_lambda * I_b,lambda(T)
        + (sigma_s,lambda / 4 pi) * int Phi I_lambda dOmega'

while making the numerical training scale control explicit. Any residual scaling
applied here divides the full residual by a positive characteristic scale. That
changes the optimization magnitude but not the zero set of the PDE.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.special import roots_legendre
from scipy.stats import qmc

pi = math.pi


class RadTrans3D_ThermalSingleBandPhysics:
    """Single-band thermal forward physics for the Chapter 5 scaffold.

    The primary state is always the directional intensity/radiance field
    ``I(x, y, z, theta, phi)``. ``compute_incident_radiation`` remains an
    auxiliary angular-integral helper and is not the final Chapter 5 observation
    operator.
    """

    PLANCK_C1 = 2.0 * 6.62607015e-34 * (2.99792458e8**2)
    PLANCK_C2 = (6.62607015e-34 * 2.99792458e8) / 1.380649e-23

    def __init__(
        self,
        kappa_lambda_default: float = 0.5,
        sigma_s_lambda_default: float = 0.0,
        g_default: float = 0.0,
        wavelength_nm: float = 560.0,
        temperature_default_k: float = 1800.0,
        n_theta: int = 8,
        n_phi: int = 16,
        dev: torch.device | None = None,
        t_field_fn=None,
        kappa_fn=None,
        sigma_s_fn=None,
        radiance_mode: str = "scientific",
        normalized_reference_temperature_k: float | None = None,
        radiance_scale_mode: str = "none",
        source_scale_mode: str = "none",
        residual_scale_mode: str = "none",
        reference_radiance_temperature_k: float | None = None,
        explicit_radiance_scale: float | None = None,
        explicit_source_scale: float | None = None,
        explicit_residual_scale: float | None = None,
        boundary_mode: str = "cold_vacuum_inflow",
    ) -> None:
        if wavelength_nm <= 0.0:
            raise ValueError("wavelength_nm must be positive.")
        if temperature_default_k <= 0.0:
            raise ValueError("temperature_default_k must be positive.")
        if radiance_mode not in {"scientific", "normalized"}:
            raise ValueError("radiance_mode must be 'scientific' or 'normalized'.")
        valid_scale_modes = {
            "none",
            "reference_blackbody",
            "reference_source",
            "reference_radiance",
            "implicit_normalized",
            "explicit",
        }
        for mode_name, mode_value in (
            ("radiance_scale_mode", radiance_scale_mode),
            ("source_scale_mode", source_scale_mode),
            ("residual_scale_mode", residual_scale_mode),
        ):
            if mode_value not in valid_scale_modes:
                raise ValueError(
                    f"{mode_name} must be one of {sorted(valid_scale_modes)}."
                )
        if boundary_mode != "cold_vacuum_inflow":
            raise ValueError(
                "Stage 1B.2 only supports boundary_mode='cold_vacuum_inflow'."
            )

        self.dev = dev if dev is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.kappa_lambda_default = float(kappa_lambda_default)
        self.sigma_s_lambda_default = float(sigma_s_lambda_default)
        self.g_default = float(g_default)
        self.wavelength_nm = float(wavelength_nm)
        self.wavelength_m = self.wavelength_nm * 1.0e-9
        self.temperature_default_k = float(temperature_default_k)
        self.n_theta = int(n_theta)
        self.n_phi = int(n_phi)
        self.n_dir = self.n_theta * self.n_phi
        self.radiance_mode = radiance_mode
        self.normalized_reference_temperature_k = float(
            normalized_reference_temperature_k
            if normalized_reference_temperature_k is not None
            else temperature_default_k
        )
        self.radiance_scale_mode = radiance_scale_mode
        self.source_scale_mode = source_scale_mode
        self.residual_scale_mode = residual_scale_mode
        self.reference_radiance_temperature_k = float(
            reference_radiance_temperature_k
            if reference_radiance_temperature_k is not None
            else self.normalized_reference_temperature_k
        )
        self.explicit_radiance_scale = explicit_radiance_scale
        self.explicit_source_scale = explicit_source_scale
        self.explicit_residual_scale = explicit_residual_scale
        self.boundary_mode = boundary_mode
        self._t_field_fn = t_field_fn
        self._kappa_fn = kappa_fn
        self._sigma_s_fn = sigma_s_fn
        self._setup_quadrature()

    @property
    def has_scattering_term(self) -> bool:
        """Return whether the RTE residual needs the angular scattering integral."""
        return callable(self._sigma_s_fn) or abs(self.sigma_s_lambda_default) > 1.0e-12

    def _setup_quadrature(self) -> None:
        """Precompute discrete-ordinates quadrature points and weights."""
        xi, w_xi = roots_legendre(self.n_theta)
        theta_q = torch.tensor(np.arccos(-xi), dtype=torch.float32, device=self.dev)
        w_theta = torch.tensor(w_xi, dtype=torch.float32, device=self.dev)

        phi_q = torch.linspace(0.0, 2.0 * pi, self.n_phi + 1, device=self.dev)[:-1]
        phi_q = phi_q + pi / self.n_phi
        w_phi = torch.ones(self.n_phi, dtype=torch.float32, device=self.dev)
        w_phi *= 2.0 * pi / self.n_phi

        theta_grid, phi_grid = torch.meshgrid(theta_q, phi_q, indexing="ij")
        self.theta_flat = theta_grid.reshape(-1)
        self.phi_flat = phi_grid.reshape(-1)

        sin_theta = torch.sin(theta_grid)
        cos_theta = torch.cos(theta_grid)
        cos_phi = torch.cos(phi_grid)
        sin_phi = torch.sin(phi_grid)
        self.dir_vectors = torch.stack(
            [sin_theta * cos_phi, sin_theta * sin_phi, cos_theta], dim=-1
        ).reshape(-1, 3)

        theta_weights = w_theta.reshape(-1, 1)
        phi_weights = w_phi.reshape(1, -1)
        self.solid_angle_weights = (theta_weights * phi_weights).reshape(-1)

    def describe(self) -> dict[str, object]:
        """Return a JSON-friendly summary for metadata and downstream tooling."""
        return {
            "physics_model": "single_band_thermal_rte_stage1b2",
            "equation": (
                "s·∇I_lambda + (kappa_lambda + sigma_s_lambda) I_lambda = "
                "kappa_lambda I_b_lambda(T) + (sigma_s_lambda / 4pi) * scattering"
            ),
            "wavelength_nm": self.wavelength_nm,
            "wavelength_m": self.wavelength_m,
            "radiance_mode": self.radiance_mode,
            "radiance_units": self.radiance_units(self.radiance_mode),
            "temperature_default_k": self.temperature_default_k,
            "normalized_reference_temperature_k": self.normalized_reference_temperature_k,
            "reference_radiance_temperature_k": self.reference_radiance_temperature_k,
            "kappa_lambda_default": self.kappa_lambda_default,
            "sigma_s_lambda_default": self.sigma_s_lambda_default,
            "g_default": self.g_default,
            "n_theta": self.n_theta,
            "n_phi": self.n_phi,
            "boundary_mode": self.boundary_mode,
            "radiance_scale_mode": self.radiance_scale_mode,
            "source_scale_mode": self.source_scale_mode,
            "residual_scale_mode": self.residual_scale_mode,
            "characteristic_radiance_scale": self.characteristic_radiance_scale(),
            "characteristic_source_scale": self.characteristic_source_scale(),
            "characteristic_residual_scale": self.characteristic_residual_scale(),
            "notes": [
                "Primary state is the directional intensity/radiance I(x,y,z,theta,phi).",
                "compute_incident_radiation is retained only as an auxiliary angular-integral helper.",
                "Boundary treatment is Stage 1B.2 cold/vacuum inflow, not the final Chapter 5 measurement boundary model.",
                "normalized radiance mode is an engineering/debug mode and must not be interpreted as a physical radiance unit.",
                "Residual scaling divides the full PDE residual by a characteristic positive scale and therefore changes optimization magnitude, not the physical zero set.",
            ],
        }

    @staticmethod
    def radiance_units(unit_mode: str) -> str:
        """Return a human-readable description of the radiance units."""
        if unit_mode == "scientific":
            return "W sr^-1 m^-3"
        if unit_mode == "normalized":
            return "dimensionless normalized radiance"
        raise ValueError(f"Unsupported unit_mode: {unit_mode}")

    def _to_device_tensor(self, value) -> torch.Tensor:
        """Convert a scalar or tensor to a float32 tensor on the active device."""
        if torch.is_tensor(value):
            return value.to(dtype=torch.float32, device=self.dev)
        return torch.tensor(value, dtype=torch.float32, device=self.dev)

    def T_field(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Return the temperature field ``T(x, y, z)`` in kelvin."""
        if callable(self._t_field_fn):
            return self._t_field_fn(x, y, z)
        r_sq = (x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2
        return self.temperature_default_k - 600.0 * r_sq

    def kappa_lambda(
        self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
    ) -> torch.Tensor:
        """Return the single-band absorption coefficient field."""
        if callable(self._kappa_fn):
            return self._kappa_fn(x, y, z)
        return torch.ones_like(x) * self.kappa_lambda_default

    def sigma_s_lambda(
        self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
    ) -> torch.Tensor:
        """Return the single-band scattering coefficient field."""
        if callable(self._sigma_s_fn):
            return self._sigma_s_fn(x, y, z)
        return torch.ones_like(x) * self.sigma_s_lambda_default

    def _planck_spectral_radiance_lambda_si(
        self, temperature_k: torch.Tensor, wavelength_m: float
    ) -> torch.Tensor:
        """Return physical spectral radiance ``B_lambda(T)`` in SI units.

        Formula:
            B_lambda(T) = c1 / lambda^5 / (exp(c2 / (lambda T)) - 1)

        Constants:
            c1 = 2 h c^2 = 1.191042972e-16 W m^2
            c2 = h c / k_B = 1.438776877e-2 m K

        With ``lambda`` expressed in meters, the resulting single-wavelength
        spectral radiance has SI units ``W sr^-1 m^-3``.
        """
        temperature_safe = torch.clamp(temperature_k, min=1.0e-6)
        exponent = self.PLANCK_C2 / (wavelength_m * temperature_safe)
        exponent = torch.clamp(exponent, max=80.0)
        numerator = self.PLANCK_C1 / (wavelength_m**5)
        radiance = numerator / torch.expm1(exponent)
        return torch.where(
            temperature_k > 0.0,
            radiance,
            torch.zeros_like(radiance),
        )

    def blackbody_radiance_lambda(
        self,
        temperature_k: torch.Tensor,
        wavelength_nm: float | None = None,
        unit_mode: str | None = None,
    ) -> torch.Tensor:
        """Return single-band blackbody radiance for the requested wavelength.

        ``scientific`` mode returns SI spectral radiance in ``W sr^-1 m^-3``.
        ``normalized`` mode divides that physical radiance by the radiance at
        ``normalized_reference_temperature_k`` so it can serve as a numerically
        friendlier training/debug output. Normalized mode is not a final physical
        measurement quantity.
        """
        if unit_mode is None:
            unit_mode = self.radiance_mode
        if unit_mode not in {"scientific", "normalized"}:
            raise ValueError("unit_mode must be 'scientific' or 'normalized'.")

        wavelength_m = (
            self.wavelength_m if wavelength_nm is None else wavelength_nm * 1.0e-9
        )
        temperature_k = self._to_device_tensor(temperature_k)
        physical = self._planck_spectral_radiance_lambda_si(temperature_k, wavelength_m)
        if unit_mode == "scientific":
            return physical

        reference_temperature = self._to_device_tensor(
            self.normalized_reference_temperature_k
        )
        reference_radiance = self._planck_spectral_radiance_lambda_si(
            reference_temperature,
            wavelength_m,
        )
        reference_radiance = torch.clamp(reference_radiance, min=1.0e-12)
        return physical / reference_radiance

    def characteristic_radiance_scale(self) -> float:
        """Return the characteristic radiance scale used for training control."""
        if self.explicit_radiance_scale is not None:
            return float(self.explicit_radiance_scale)
        if self.radiance_scale_mode in {"none", "implicit_normalized"}:
            return 1.0
        if self.radiance_scale_mode in {"reference_blackbody", "reference_radiance"}:
            scale = self.blackbody_radiance_lambda(
                self.reference_radiance_temperature_k,
                wavelength_nm=self.wavelength_nm,
                unit_mode="scientific",
            )
            return float(torch.clamp(scale, min=1.0e-12).item())
        if self.radiance_scale_mode == "reference_source":
            scale = self.blackbody_radiance_lambda(
                self.reference_radiance_temperature_k,
                wavelength_nm=self.wavelength_nm,
                unit_mode="scientific",
            )
            return float(torch.clamp(scale, min=1.0e-12).item())
        raise ValueError(f"Unsupported radiance_scale_mode: {self.radiance_scale_mode}")

    def characteristic_source_scale(self) -> float:
        """Return a characteristic source scale for training-time normalization."""
        if self.explicit_source_scale is not None:
            return float(self.explicit_source_scale)
        if self.source_scale_mode in {"none", "implicit_normalized"}:
            return 1.0
        if self.source_scale_mode == "reference_source":
            return max(self.kappa_lambda_default, 1.0e-8) * self.characteristic_radiance_scale()
        if self.source_scale_mode == "reference_radiance":
            return self.characteristic_radiance_scale()
        if self.source_scale_mode == "reference_blackbody":
            return self.characteristic_radiance_scale()
        raise ValueError(f"Unsupported source_scale_mode: {self.source_scale_mode}")

    def characteristic_residual_scale(self) -> float:
        """Return the characteristic residual scale used by ``compute_res_thermal``."""
        if self.explicit_residual_scale is not None:
            return float(self.explicit_residual_scale)
        if self.residual_scale_mode in {"none", "implicit_normalized"}:
            return 1.0
        if self.residual_scale_mode == "reference_source":
            return self.characteristic_source_scale()
        if self.residual_scale_mode in {"reference_radiance", "reference_blackbody"}:
            return self.characteristic_radiance_scale()
        raise ValueError(f"Unsupported residual_scale_mode: {self.residual_scale_mode}")

    def I_b_lambda(
        self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
    ) -> torch.Tensor:
        """Return ``I_b,lambda(T(x,y,z))`` in the configured radiance mode."""
        temperature = self.T_field(x, y, z)
        return self.blackbody_radiance_lambda(temperature)

    def source_term_lambda(
        self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
    ) -> torch.Tensor:
        """Return the Stage 1B.2 thermal emission source ``kappa_lambda * I_b_lambda``."""
        return self.kappa_lambda(x, y, z) * self.I_b_lambda(x, y, z)

    def kernel_HG_3d(self, s: torch.Tensor, s_prime: torch.Tensor) -> torch.Tensor:
        """Three-dimensional Henyey-Greenstein phase function scaffold."""
        cos_angle = torch.sum(s * s_prime, dim=-1)
        g_sq = self.g_default**2
        numerator = 1.0 - g_sq
        denominator = torch.pow(1.0 + g_sq - 2.0 * self.g_default * cos_angle, 1.5)
        return numerator / torch.clamp(denominator, min=1.0e-12)

    def compute_scattering_3d(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        theta: torch.Tensor,
        phi: torch.Tensor,
        model,
        eval_chunk_size: int | None = None,
    ) -> torch.Tensor:
        """Compute the scattering integral with the retained Chapter 4 scaffold."""
        n_points = x.shape[0]
        sin_theta = torch.sin(theta)
        cos_theta = torch.cos(theta)
        cos_phi = torch.cos(phi)
        sin_phi = torch.sin(phi)
        s_curr = torch.stack(
            [sin_theta * cos_phi, sin_theta * sin_phi, cos_theta], dim=-1
        )

        xyz = torch.stack([x, y, z], dim=-1)
        xyz_repeated = torch.repeat_interleave(xyz, self.n_dir, dim=0)
        theta_expanded = self.theta_flat.repeat(n_points)
        phi_expanded = self.phi_flat.repeat(n_points)
        inputs = torch.cat(
            [
                xyz_repeated,
                theta_expanded.unsqueeze(1),
                phi_expanded.unsqueeze(1),
            ],
            dim=-1,
        )

        max_batch = int(
            eval_chunk_size
            if eval_chunk_size is not None
            else getattr(self, "scattering_eval_chunk_size", 50000)
        )
        max_batch = max(1, max_batch)
        if inputs.shape[0] > max_batch:
            predictions = []
            for start in range(0, inputs.shape[0], max_batch):
                end = start + max_batch
                predictions.append(model(inputs[start:end]).reshape(-1))
            intensity_pred = torch.cat(predictions, dim=0)
        else:
            intensity_pred = model(inputs).reshape(-1)

        intensity_matrix = intensity_pred.reshape(n_points, self.n_dir)
        s_expanded = s_curr.unsqueeze(1)
        dir_expanded = self.dir_vectors.unsqueeze(0)
        phase_matrix = self.kernel_HG_3d(s_expanded, dir_expanded)
        weights = self.solid_angle_weights.unsqueeze(0)
        return torch.sum(phase_matrix * intensity_matrix * weights, dim=1)

    def compute_res_thermal(
        self,
        network,
        x_f_train: torch.Tensor,
        computing_error: bool = False,
        scaled_residual: bool = True,
    ) -> torch.Tensor:
        """Compute the Stage 1B.2 thermal residual for ``I(x,y,z,theta,phi)``.

        When ``scaled_residual`` is true, the function divides the full residual
        by ``characteristic_residual_scale()``. That keeps the physical zero set
        unchanged while making optimization magnitudes more manageable.
        """
        del computing_error

        base_inputs = x_f_train.detach()
        xyz_inputs = base_inputs[:, :3].clone().requires_grad_(True)
        angle_inputs = base_inputs[:, 3:5]
        network_inputs = torch.cat([xyz_inputs, angle_inputs], dim=-1)

        x = xyz_inputs[:, 0]
        y = xyz_inputs[:, 1]
        z = xyz_inputs[:, 2]
        theta = angle_inputs[:, 0]
        phi = angle_inputs[:, 1]

        sin_theta = torch.sin(theta)
        cos_theta = torch.cos(theta)
        cos_phi = torch.cos(phi)
        sin_phi = torch.sin(phi)
        xi = sin_theta * cos_phi
        eta = sin_theta * sin_phi
        mu = cos_theta

        intensity = network(network_inputs).reshape(-1)
        grad_outputs = torch.ones_like(intensity)
        grad_intensity = torch.autograd.grad(
            intensity,
            xyz_inputs,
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
        kappa_val = self.kappa_lambda(x_const, y_const, z_const)
        source_val = self.source_term_lambda(x_const, y_const, z_const)

        if self.has_scattering_term:
            sigma_val = self.sigma_s_lambda(x_const, y_const, z_const)
            scatter_val = self.compute_scattering_3d(
                x_const,
                y_const,
                z_const,
                theta.detach(),
                phi.detach(),
                network,
            )
            lhs = s_dot_grad + (kappa_val + sigma_val) * intensity
            rhs = source_val + (sigma_val / (4.0 * pi)) * scatter_val
        else:
            lhs = s_dot_grad + kappa_val * intensity
            rhs = source_val
        residual = lhs - rhs
        if not scaled_residual:
            return residual
        scale = max(self.characteristic_residual_scale(), 1.0e-12)
        return residual / scale

    def compute_incident_radiation(
        self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, model
    ) -> torch.Tensor:
        """Integrate predicted intensity over directions to obtain ``G``."""
        n_points = x.shape[0]
        xyz = torch.stack([x, y, z], dim=-1)
        xyz_repeated = torch.repeat_interleave(xyz, self.n_dir, dim=0)
        theta_expanded = self.theta_flat.repeat(n_points)
        phi_expanded = self.phi_flat.repeat(n_points)
        inputs = torch.cat(
            [
                xyz_repeated,
                theta_expanded.unsqueeze(1),
                phi_expanded.unsqueeze(1),
            ],
            dim=-1,
        )
        max_batch = 50000
        if inputs.shape[0] > max_batch:
            predictions = []
            for start in range(0, inputs.shape[0], max_batch):
                end = start + max_batch
                predictions.append(model(inputs[start:end]).reshape(-1))
            intensity_pred = torch.cat(predictions, dim=0)
        else:
            intensity_pred = model(inputs).reshape(-1)
        intensity_matrix = intensity_pred.reshape(n_points, self.n_dir)
        return torch.sum(intensity_matrix * self.solid_angle_weights.unsqueeze(0), dim=1)

    def apply_bc(
        self, x_boundary: torch.Tensor, u_boundary: torch.Tensor, model
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the Stage 1B.2 cold / vacuum incoming-boundary helper."""
        s_dot_n, inflow_mask = self.boundary_inflow_mask_and_sdotn(x_boundary)
        del s_dot_n
        if inflow_mask.sum() == 0:
            empty = torch.tensor([], dtype=torch.float32, device=self.dev)
            return empty, empty

        x_inflow = x_boundary[inflow_mask]
        u_inflow = u_boundary[inflow_mask]
        return model(x_inflow).reshape(-1), u_inflow.reshape(-1)

    def boundary_inflow_mask_and_sdotn(
        self,
        x_boundary: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``s·n`` values and the cold-inflow mask for boundary samples."""
        x = x_boundary[:, 0]
        y = x_boundary[:, 1]
        z = x_boundary[:, 2]
        theta = x_boundary[:, 3]
        phi = x_boundary[:, 4]

        normals = torch.zeros_like(x_boundary[:, :3])
        normals[:, 0] = torch.where(x < 0.01, -1.0, torch.where(x > 0.99, 1.0, 0.0))
        normals[:, 1] = torch.where(y < 0.01, -1.0, torch.where(y > 0.99, 1.0, 0.0))
        normals[:, 2] = torch.where(z < 0.01, -1.0, torch.where(z > 0.99, 1.0, 0.0))

        directions = torch.stack(
            [
                torch.sin(theta) * torch.cos(phi),
                torch.sin(theta) * torch.sin(phi),
                torch.cos(theta),
            ],
            dim=-1,
        )
        s_dot_n = torch.sum(normals * directions, dim=1)
        inflow_mask = s_dot_n < 0.0
        return s_dot_n, inflow_mask

    def generate_collocation_points(
        self, n_collocation: int, sampling_seed: int = 0, sobol_skip: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate 50/50 uniform-plus-center collocation points."""
        n_uniform = n_collocation // 2
        n_center = n_collocation - n_uniform
        sobol_skip = int(max(0, sobol_skip))

        # Unscrambled Sobol sequences ignore ``seed``; use fast_forward when
        # dynamic resampling needs a genuinely different deterministic block.
        sampler_uniform = qmc.Sobol(d=5, scramble=False)
        sampler_center = qmc.Sobol(d=5, scramble=False)
        if sobol_skip > 0:
            sampler_uniform.fast_forward(sobol_skip)
            sampler_center.fast_forward(sobol_skip)
        points_uniform = sampler_uniform.random(n_uniform)
        points_center = sampler_center.random(n_center)

        xyz_uniform = points_uniform[:, :3]
        xyz_center = 0.3 + 0.4 * points_center[:, :3]
        theta_uniform = np.pi * points_uniform[:, 3]
        theta_center = np.pi * points_center[:, 3]
        phi_uniform = 2.0 * np.pi * points_uniform[:, 4]
        phi_center = 2.0 * np.pi * points_center[:, 4]

        coords_uniform = np.stack(
            [
                xyz_uniform[:, 0],
                xyz_uniform[:, 1],
                xyz_uniform[:, 2],
                theta_uniform,
                phi_uniform,
            ],
            axis=1,
        )
        coords_center = np.stack(
            [
                xyz_center[:, 0],
                xyz_center[:, 1],
                xyz_center[:, 2],
                theta_center,
                phi_center,
            ],
            axis=1,
        )
        coords_combined = np.vstack([coords_uniform, coords_center])
        inputs = torch.tensor(coords_combined, dtype=torch.float32, device=self.dev)
        targets = torch.full(
            (n_collocation, 1), float("nan"), dtype=torch.float32, device=self.dev
        )
        return inputs, targets

    def generate_boundary_points(
        self, n_boundary: int, sampling_seed: int = 16
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate boundary samples on the faces of the unit cube."""
        sampler = qmc.Sobol(d=5, scramble=False)
        if sampling_seed > 0:
            sampler.fast_forward(sampling_seed)
        points = torch.from_numpy(sampler.random(n=n_boundary)).float().to(self.dev)

        x = points[:, 0].clone()
        y = points[:, 1].clone()
        z = points[:, 2].clone()
        theta = points[:, 3] * pi
        phi = points[:, 4] * 2.0 * pi

        base_count = n_boundary // 6
        remainder = n_boundary % 6
        face_counts = torch.full((6,), int(base_count), dtype=torch.long, device=self.dev)
        if remainder > 0:
            face_counts[:remainder] += 1
        face_ids = torch.repeat_interleave(
            torch.arange(6, device=self.dev, dtype=torch.long),
            face_counts,
        )
        for face in range(6):
            mask = face_ids == face
            if face == 0:
                x[mask] = 0.0
            elif face == 1:
                x[mask] = 1.0
            elif face == 2:
                y[mask] = 0.0
            elif face == 3:
                y[mask] = 1.0
            elif face == 4:
                z[mask] = 0.0
            else:
                z[mask] = 1.0

        inputs = torch.stack([x, y, z, theta, phi], dim=-1)
        u_boundary = torch.zeros(n_boundary, 1, dtype=torch.float32, device=self.dev)
        return inputs, u_boundary


RadTrans3D_ThermalSingleBand = RadTrans3D_ThermalSingleBandPhysics
