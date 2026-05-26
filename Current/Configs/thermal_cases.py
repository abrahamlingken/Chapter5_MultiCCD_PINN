# New file for: Chapter5_MultiCCD_PINN scaffold
"""Structured thermal case scaffolds for the Chapter 5 project."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ThermalCaseConfig:
    """Lightweight case descriptor for Chapter 5 forward/inverse scaffolding."""

    case_id: str
    name: str
    description: str
    wavelength_nm: float
    temperature_default_k: float
    kappa_default: float
    sigma_s_default: float
    g_default: float
    notes: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly representation."""
        return asdict(self)


THERMAL_CASES: dict[str, ThermalCaseConfig] = {
    "TH_A_PureAbsorption": ThermalCaseConfig(
        case_id="TH_A",
        name="TH_A_PureAbsorption",
        description="Single-band thermal scaffold with dominant absorption and no scattering.",
        wavelength_nm=560.0,
        temperature_default_k=1800.0,
        kappa_default=5.0,
        sigma_s_default=0.0,
        g_default=0.0,
        notes=(
            "Stage 1B engineering case with a single-peak parabolic temperature field "
            "T(x,y,z) = -600 * ((x-0.5)^2 + (y-0.5)^2 + (z-0.5)^2) + 1800 K. "
            "Absorption-dominated structure is retained from the Chapter 4 benchmark, "
            "but the source is now kappa_lambda * I_b_lambda(T) rather than a decoupled SE(x). "
            "It also serves as the default Stage 1B.1 directional pure-absorption validation anchor."
        ),
    ),
    "TH_B_IsotropicScattering": ThermalCaseConfig(
        case_id="TH_B",
        name="TH_B_IsotropicScattering",
        description="Single-band thermal scaffold with isotropic scattering.",
        wavelength_nm=560.0,
        temperature_default_k=1800.0,
        kappa_default=0.5,
        sigma_s_default=4.5,
        g_default=0.0,
        notes=(
            "Stage 1B engineering case that keeps the Chapter 4 isotropic scattering coefficients as a scaffold. "
            "The default temperature scaffold is the same single-peak parabolic field used in TH_A and "
            "is not yet a thesis-verified ground-truth field."
        ),
    ),
    "TH_C_ForwardScattering": ThermalCaseConfig(
        case_id="TH_C",
        name="TH_C_ForwardScattering",
        description="Single-band thermal scaffold with forward-peaked scattering.",
        wavelength_nm=560.0,
        temperature_default_k=1800.0,
        kappa_default=0.5,
        sigma_s_default=4.5,
        g_default=0.8,
        notes=(
            "Forward-scattering engineering case retained for continuity. "
            "The Stage 1B thermal source uses the same single-peak parabolic temperature scaffold as TH_A, "
            "but inverse-ready temperature calibration remains TODO."
        ),
    ),
}


def get_thermal_case(case_name: str) -> ThermalCaseConfig:
    """Fetch a thermal case by its canonical name."""
    try:
        return THERMAL_CASES[case_name]
    except KeyError as exc:
        valid = ", ".join(sorted(THERMAL_CASES))
        raise KeyError(f"Unknown thermal case '{case_name}'. Valid cases: {valid}") from exc
