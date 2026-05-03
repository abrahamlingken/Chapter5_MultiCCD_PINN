"""Camera preset scaffolds for restricted Stage 1 observation work.

These presets follow a measurement-major observation contract:
each camera pixel contributes one candidate measurement ray, and each accepted
boundary hit becomes one row-like observation record rather than an explicit
full RDF/A matrix row in the doctoral sense.

Important boundary:
    The presets below are inspired by the MATLAB package's
    "number of positions x number of directions" information-ladder idea.
    They are not claimed to be one-to-one reproductions of the doctoral
    thesis's final multi-CCD configuration or unpublished effective-direction
    filtering logic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import cos, radians, sin


@dataclass(frozen=True)
class CameraPreset:
    """Structured description of a restricted Stage 1C camera layout."""

    preset_name: str
    wavelength_nm: float
    resolution_nx: int
    resolution_ny: int
    fov_deg: float
    n_cameras: int
    camera_positions: list[tuple[float, float, float]]
    camera_look_dirs: list[tuple[float, float, float]]
    stage_scope: str
    information_tier: str
    geometry_family: str
    surface_coverage_policy: str
    measurement_major_note: str
    notes: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly preset description."""
        return asdict(self)


def _look_to_center(position: tuple[float, float, float]) -> tuple[float, float, float]:
    """Return an unnormalized look vector toward the unit-cube center."""
    center = (0.5, 0.5, 0.5)
    return (
        center[0] - position[0],
        center[1] - position[1],
        center[2] - position[2],
    )


def _ring_positions(
    count: int, radius: float, z_value: float
) -> list[tuple[float, float, float]]:
    """Create a simple circular camera ring around the unit-cube center."""
    positions: list[tuple[float, float, float]] = []
    for index in range(count):
        angle = radians((360.0 / count) * index)
        positions.append(
            (
                0.5 + radius * cos(angle),
                0.5 + radius * sin(angle),
                z_value,
            )
        )
    return positions


_MEASUREMENT_MAJOR_NOTE = (
    "Matrix-inspired, row-major observation organization: one accepted camera "
    "pixel hit becomes one observation row carrying (r_b, s)."
)
_FIRSTPASS_NOTE = (
    "Restricted Stage 1C first-pass pinhole preset for I_exa generation only."
)
_MATLAB_INFO_NOTE = (
    "Information-density ladder inspired by the MATLAB package's "
    "positions/directions sweep logic."
)
_THESIS_PLACEHOLDER_NOTE = (
    "Thesis-facing placeholder metadata only. It preserves wavelength/FOV/"
    "resolution intent but is not the default restricted Stage 1C execution "
    "target and does not claim unpublished effective-direction filtering."
)
_GEOMETRY_ISOLATED_NOTE = (
    "Geometry-isolated family added in Stage 1C.C so information density can "
    "change without mixing in top/bottom-view coverage changes."
)
_FP_SURFACE_POLICY_LOW = "equatorial_ring_side_coverage"
_FP_SURFACE_POLICY_HIGH = "mixed_equatorial_plus_top_bottom_coverage"
_GI_SURFACE_POLICY = "fixed_equatorial_ring_side_coverage"

_FP_LOW_POSITIONS = _ring_positions(count=4, radius=1.15, z_value=0.5)
_FP_MID_POSITIONS = _ring_positions(count=8, radius=1.2, z_value=0.5)
_FP_HIGH_POSITIONS = (
    _ring_positions(count=6, radius=1.2, z_value=0.5)
    + _ring_positions(count=3, radius=1.0, z_value=1.35)
    + _ring_positions(count=3, radius=1.0, z_value=-0.35)
)
_GI_LOW_POSITIONS = _ring_positions(count=4, radius=1.15, z_value=0.5)
_GI_MID_POSITIONS = _ring_positions(count=8, radius=1.15, z_value=0.5)
_GI_HIGH_POSITIONS = _ring_positions(count=12, radius=1.15, z_value=0.5)
_GI_BRIDGE_POSITIONS = _ring_positions(count=2, radius=1.15, z_value=0.5)


CAMERA_PRESETS: dict[str, CameraPreset] = {
    "FP_LOW_INFO_4CAM_16x16": CameraPreset(
        preset_name="FP_LOW_INFO_4CAM_16x16",
        wavelength_nm=560.0,
        resolution_nx=16,
        resolution_ny=16,
        fov_deg=90.0,
        n_cameras=4,
        camera_positions=_FP_LOW_POSITIONS,
        camera_look_dirs=[_look_to_center(position) for position in _FP_LOW_POSITIONS],
        stage_scope="stage1c_b_restricted_default",
        information_tier="low",
        geometry_family="fp_varying_coverage",
        surface_coverage_policy=_FP_SURFACE_POLICY_LOW,
        measurement_major_note=_MEASUREMENT_MAJOR_NOTE,
        notes=f"{_FIRSTPASS_NOTE} {_MATLAB_INFO_NOTE}",
    ),
    "FP_MID_INFO_8CAM_24x24": CameraPreset(
        preset_name="FP_MID_INFO_8CAM_24x24",
        wavelength_nm=560.0,
        resolution_nx=24,
        resolution_ny=24,
        fov_deg=100.0,
        n_cameras=8,
        camera_positions=_FP_MID_POSITIONS,
        camera_look_dirs=[_look_to_center(position) for position in _FP_MID_POSITIONS],
        stage_scope="stage1c_b_restricted",
        information_tier="mid",
        geometry_family="fp_varying_coverage",
        surface_coverage_policy=_FP_SURFACE_POLICY_LOW,
        measurement_major_note=_MEASUREMENT_MAJOR_NOTE,
        notes=f"{_FIRSTPASS_NOTE} {_MATLAB_INFO_NOTE}",
    ),
    "FP_HIGH_INFO_12CAM_32x32": CameraPreset(
        preset_name="FP_HIGH_INFO_12CAM_32x32",
        wavelength_nm=560.0,
        resolution_nx=32,
        resolution_ny=32,
        fov_deg=110.0,
        n_cameras=12,
        camera_positions=_FP_HIGH_POSITIONS,
        camera_look_dirs=[_look_to_center(position) for position in _FP_HIGH_POSITIONS],
        stage_scope="stage1c_b_restricted",
        information_tier="high",
        geometry_family="fp_varying_coverage",
        surface_coverage_policy=_FP_SURFACE_POLICY_HIGH,
        measurement_major_note=_MEASUREMENT_MAJOR_NOTE,
        notes=(
            f"{_FIRSTPASS_NOTE} {_MATLAB_INFO_NOTE} "
            "This tier adds top/bottom coverage, so geometry and information "
            "density both change."
        ),
    ),
    "GI_LOW_INFO_4CAM_16x16": CameraPreset(
        preset_name="GI_LOW_INFO_4CAM_16x16",
        wavelength_nm=560.0,
        resolution_nx=16,
        resolution_ny=16,
        fov_deg=100.0,
        n_cameras=4,
        camera_positions=_GI_LOW_POSITIONS,
        camera_look_dirs=[_look_to_center(position) for position in _GI_LOW_POSITIONS],
        stage_scope="stage1c_c_geometry_isolated_default",
        information_tier="low",
        geometry_family="gi_fixed_equatorial_ring",
        surface_coverage_policy=_GI_SURFACE_POLICY,
        measurement_major_note=_MEASUREMENT_MAJOR_NOTE,
        notes=(
            f"{_FIRSTPASS_NOTE} {_MATLAB_INFO_NOTE} {_GEOMETRY_ISOLATED_NOTE} "
            "The surface coverage policy, radius, z-level, and FOV are fixed; "
            "only camera count and resolution define the information tier."
        ),
    ),
    "GI_MID_INFO_8CAM_24x24": CameraPreset(
        preset_name="GI_MID_INFO_8CAM_24x24",
        wavelength_nm=560.0,
        resolution_nx=24,
        resolution_ny=24,
        fov_deg=100.0,
        n_cameras=8,
        camera_positions=_GI_MID_POSITIONS,
        camera_look_dirs=[_look_to_center(position) for position in _GI_MID_POSITIONS],
        stage_scope="stage1c_c_geometry_isolated",
        information_tier="mid",
        geometry_family="gi_fixed_equatorial_ring",
        surface_coverage_policy=_GI_SURFACE_POLICY,
        measurement_major_note=_MEASUREMENT_MAJOR_NOTE,
        notes=(
            f"{_FIRSTPASS_NOTE} {_MATLAB_INFO_NOTE} {_GEOMETRY_ISOLATED_NOTE} "
            "The geometry family stays on the same equatorial ring."
        ),
    ),
    "GI_HIGH_INFO_12CAM_32x32": CameraPreset(
        preset_name="GI_HIGH_INFO_12CAM_32x32",
        wavelength_nm=560.0,
        resolution_nx=32,
        resolution_ny=32,
        fov_deg=100.0,
        n_cameras=12,
        camera_positions=_GI_HIGH_POSITIONS,
        camera_look_dirs=[_look_to_center(position) for position in _GI_HIGH_POSITIONS],
        stage_scope="stage1c_c_geometry_isolated",
        information_tier="high",
        geometry_family="gi_fixed_equatorial_ring",
        surface_coverage_policy=_GI_SURFACE_POLICY,
        measurement_major_note=_MEASUREMENT_MAJOR_NOTE,
        notes=(
            f"{_FIRSTPASS_NOTE} {_MATLAB_INFO_NOTE} {_GEOMETRY_ISOLATED_NOTE} "
            "The geometry family stays on the same equatorial ring."
        ),
    ),
    "GI_BRIDGE_PILOT_2CAM_8x8": CameraPreset(
        preset_name="GI_BRIDGE_PILOT_2CAM_8x8",
        wavelength_nm=560.0,
        resolution_nx=8,
        resolution_ny=8,
        fov_deg=100.0,
        n_cameras=2,
        camera_positions=_GI_BRIDGE_POSITIONS,
        camera_look_dirs=[_look_to_center(position) for position in _GI_BRIDGE_POSITIONS],
        stage_scope="stage1d_a_scientific_bridge_pilot",
        information_tier="bridge_pilot",
        geometry_family="gi_scientific_bridge_pilot",
        surface_coverage_policy=_GI_SURFACE_POLICY,
        measurement_major_note=_MEASUREMENT_MAJOR_NOTE,
        notes=(
            f"{_FIRSTPASS_NOTE} {_GEOMETRY_ISOLATED_NOTE} "
            "Very small scientific-bridge pilot only. "
            "It is used to test scale-bridging logistics, not scientific-mode production."
        ),
    ),
    "CCD560_8CAM_40x40_FOV120": CameraPreset(
        preset_name="CCD560_8CAM_40x40_FOV120",
        wavelength_nm=560.0,
        resolution_nx=40,
        resolution_ny=40,
        fov_deg=120.0,
        n_cameras=8,
        camera_positions=_FP_MID_POSITIONS,
        camera_look_dirs=[_look_to_center(position) for position in _FP_MID_POSITIONS],
        stage_scope="thesis_placeholder",
        information_tier="placeholder",
        geometry_family="thesis_placeholder",
        surface_coverage_policy="placeholder_only",
        measurement_major_note=(
            "Thesis-facing placeholder metadata only; not the restricted Stage 1C "
            "default execution target."
        ),
        notes=_THESIS_PLACEHOLDER_NOTE,
    ),
    "CCD560_12CAM_40x40_FOV120": CameraPreset(
        preset_name="CCD560_12CAM_40x40_FOV120",
        wavelength_nm=560.0,
        resolution_nx=40,
        resolution_ny=40,
        fov_deg=120.0,
        n_cameras=12,
        camera_positions=_FP_HIGH_POSITIONS,
        camera_look_dirs=[_look_to_center(position) for position in _FP_HIGH_POSITIONS],
        stage_scope="thesis_placeholder",
        information_tier="placeholder",
        geometry_family="thesis_placeholder",
        surface_coverage_policy="placeholder_only",
        measurement_major_note=(
            "Thesis-facing placeholder metadata only; not the restricted Stage 1C "
            "default execution target."
        ),
        notes=_THESIS_PLACEHOLDER_NOTE,
    ),
}


def get_camera_preset(preset_name: str) -> CameraPreset:
    """Fetch a named camera preset."""
    try:
        return CAMERA_PRESETS[preset_name]
    except KeyError as exc:
        valid = ", ".join(sorted(CAMERA_PRESETS))
        raise KeyError(
            f"Unknown camera preset '{preset_name}'. Valid presets: {valid}"
        ) from exc
