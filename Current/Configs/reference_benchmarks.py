"""Reference benchmark presets for independent forward checks in Chapter 5."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ReferenceBenchmarkConfig:
    """Configuration for an independent forward-reference benchmark."""

    reference_name: str
    case_name: str
    geometry_name: str
    kappa: float
    sigma_s: float
    boundary_type: str
    reference_type: str
    wavelength_handling: str
    notes: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


REFERENCE_BENCHMARKS: dict[str, ReferenceBenchmarkConfig] = {
    "REF_PURE_ABS_UNIT_CUBE_CONSTANT": ReferenceBenchmarkConfig(
        reference_name="REF_PURE_ABS_UNIT_CUBE_CONSTANT",
        case_name="TH_A_PureAbsorption",
        geometry_name="unit_cube",
        kappa=5.0,
        sigma_s=0.0,
        boundary_type="cold_vacuum_inflow",
        reference_type="analytic",
        wavelength_handling="single_band_case_default",
        notes=(
            "Independent pure-absorption benchmark for a constant-kappa, "
            "constant-temperature unit cube. Uses the closed-form "
            "characteristic solution on the same observation rays."
        ),
    ),
    "REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL": ReferenceBenchmarkConfig(
        reference_name="REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL",
        case_name="TH_A_PureAbsorption",
        geometry_name="unit_cube",
        kappa=5.0,
        sigma_s=0.0,
        boundary_type="cold_vacuum_inflow",
        reference_type="ray_integral",
        wavelength_handling="single_band_case_default",
        notes=(
            "Independent pure-absorption benchmark on the same rays using a "
            "numerical line integral along characteristics rather than the "
            "PINN inference path."
        ),
    ),
    "REF_SCATTERING_PLACEHOLDER": ReferenceBenchmarkConfig(
        reference_name="REF_SCATTERING_PLACEHOLDER",
        case_name="TH_B_IsotropicScattering",
        geometry_name="unit_cube",
        kappa=0.5,
        sigma_s=4.5,
        boundary_type="placeholder_only",
        reference_type="placeholder",
        wavelength_handling="single_band_case_default",
        notes=(
            "Placeholder only for future scattering-reference structure. "
            "No independent scattering benchmark is implemented in Stage 2A."
        ),
    ),
}


def get_reference_benchmark(reference_name: str) -> ReferenceBenchmarkConfig:
    """Fetch a reference benchmark by canonical name."""
    try:
        return REFERENCE_BENCHMARKS[reference_name]
    except KeyError as exc:
        valid = ", ".join(sorted(REFERENCE_BENCHMARKS))
        raise KeyError(
            f"Unknown reference benchmark '{reference_name}'. Valid benchmarks: {valid}"
        ) from exc
