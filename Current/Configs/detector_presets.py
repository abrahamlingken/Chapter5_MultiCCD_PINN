# New file for: Chapter5_MultiCCD_PINN boundary-detector scaffold
"""Boundary detector presets inspired by the MATLAB response-matrix package.

These presets intentionally move away from the current pinhole-camera geometry
and toward a detector-centric organization:

- one detector point lies on the boundary
- one detector point carries a multi-direction sampling grid
- one accepted detector-direction pair becomes one measurement row

The presets below are a first 3D adaptation only. They borrow the MATLAB
package's detector-point plus direction-family logic while using the doctoral
CCD parameter intent where possible (560 nm, 120 degree FOV, and a 12-detector
high-information setting).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class BoundaryDetectorPreset:
    """Structured description of a detector-point observation preset."""

    preset_name: str
    wavelength_nm: float
    directions_nx: int
    directions_ny: int
    fov_deg: float
    n_detectors: int
    detector_points: list[tuple[float, float, float]]
    outward_normals: list[tuple[float, float, float]]
    stage_scope: str
    information_tier: str
    geometry_family: str
    detector_layout_note: str
    notes: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _repeat_normal(normal: tuple[float, float, float], count: int) -> list[tuple[float, float, float]]:
    return [normal for _ in range(count)]


def _side_face_points_x(
    x_value: float,
    lateral_values: tuple[float, ...],
    *,
    z_value: float = 0.5,
) -> list[tuple[float, float, float]]:
    return [(x_value, y_value, z_value) for y_value in lateral_values]


def _side_face_points_y(
    y_value: float,
    lateral_values: tuple[float, ...],
    *,
    z_value: float = 0.5,
) -> list[tuple[float, float, float]]:
    return [(x_value, y_value, z_value) for x_value in lateral_values]


def _side_face_points_x_paired(
    x_value: float,
    lateral_values: tuple[float, ...],
    z_values: tuple[float, ...],
) -> list[tuple[float, float, float]]:
    if len(lateral_values) != len(z_values):
        raise ValueError("lateral_values and z_values must have the same length.")
    return [(x_value, y_value, z_value) for y_value, z_value in zip(lateral_values, z_values)]


def _side_face_points_y_paired(
    y_value: float,
    lateral_values: tuple[float, ...],
    z_values: tuple[float, ...],
) -> list[tuple[float, float, float]]:
    if len(lateral_values) != len(z_values):
        raise ValueError("lateral_values and z_values must have the same length.")
    return [(x_value, y_value, z_value) for x_value, z_value in zip(lateral_values, z_values)]


_LOW_POINTS = (
    [(0.0, 0.5, 0.5)]
    + [(1.0, 0.5, 0.5)]
    + [(0.5, 0.0, 0.5)]
    + [(0.5, 1.0, 0.5)]
)
_LOW_NORMALS = (
    [(-1.0, 0.0, 0.0)]
    + [(1.0, 0.0, 0.0)]
    + [(0.0, -1.0, 0.0)]
    + [(0.0, 1.0, 0.0)]
)

_MID_LATERAL = (0.25, 0.75)
_MID_POINTS = (
    _side_face_points_x(0.0, _MID_LATERAL)
    + _side_face_points_x(1.0, _MID_LATERAL)
    + _side_face_points_y(0.0, _MID_LATERAL)
    + _side_face_points_y(1.0, _MID_LATERAL)
)
_MID_NORMALS = (
    _repeat_normal((-1.0, 0.0, 0.0), 2)
    + _repeat_normal((1.0, 0.0, 0.0), 2)
    + _repeat_normal((0.0, -1.0, 0.0), 2)
    + _repeat_normal((0.0, 1.0, 0.0), 2)
)

_HIGH_LATERAL = (0.2, 0.5, 0.8)
_HIGH_Z_VALUES = (0.2, 0.5, 0.8)
_HIGH_POINTS = (
    _side_face_points_x_paired(0.0, _HIGH_LATERAL, _HIGH_Z_VALUES)
    + _side_face_points_x_paired(1.0, _HIGH_LATERAL, _HIGH_Z_VALUES)
    + _side_face_points_y_paired(0.0, _HIGH_LATERAL, _HIGH_Z_VALUES)
    + _side_face_points_y_paired(1.0, _HIGH_LATERAL, _HIGH_Z_VALUES)
)
_HIGH_NORMALS = (
    _repeat_normal((-1.0, 0.0, 0.0), 3)
    + _repeat_normal((1.0, 0.0, 0.0), 3)
    + _repeat_normal((0.0, -1.0, 0.0), 3)
    + _repeat_normal((0.0, 1.0, 0.0), 3)
)


def _z_face_diagonal_points(
    z_value: float,
    diagonal_values: tuple[float, ...],
) -> list[tuple[float, float, float]]:
    return [(value, value, z_value) for value in diagonal_values]


def _high_with_z_face_diagonal_preset(
    *,
    preset_name: str,
    z_diagonal_values: tuple[float, ...],
    directions_n: int = 30,
) -> BoundaryDetectorPreset:
    z_points = (
        _z_face_diagonal_points(0.0, z_diagonal_values)
        + _z_face_diagonal_points(1.0, z_diagonal_values)
    )
    z_normals = (
        _repeat_normal((0.0, 0.0, -1.0), len(z_diagonal_values))
        + _repeat_normal((0.0, 0.0, 1.0), len(z_diagonal_values))
    )
    added_label = ",".join(f"{value:g}" for value in z_diagonal_values)
    return BoundaryDetectorPreset(
        preset_name=preset_name,
        wavelength_nm=560.0,
        directions_nx=int(directions_n),
        directions_ny=int(directions_n),
        fov_deg=120.0,
        n_detectors=len(_HIGH_POINTS) + len(z_points),
        detector_points=list(_HIGH_POINTS) + z_points,
        outward_normals=list(_HIGH_NORMALS) + z_normals,
        stage_scope="joint_inverse_z_face_observability_sweep",
        information_tier=(
            f"high_12det_plus_zdiag_{added_label}_{int(directions_n)}x{int(directions_n)}"
        ),
        geometry_family="boundary_detector_side_faces_plus_z_faces",
        detector_layout_note=(
            "Starts from the selected 12 side-face detector layout and adds "
            "top/bottom z-face detector points on the x=y diagonal. Added "
            f"diagonal coordinates are {added_label} on both z=0 and z=1."
        ),
        notes=(
            "Single-factor z-face observability preset for joint inverse tests. "
            "The original side-face detectors, wavelength, FOV, and direction "
            "resolution are retained; only top/bottom detector points are added."
        ),
    )


def _current_18_numbered_points() -> list[tuple[float, float, float]]:
    return (
        list(_HIGH_POINTS)
        + _z_face_diagonal_points(0.0, (0.2, 0.5, 0.8))
        + _z_face_diagonal_points(1.0, (0.2, 0.5, 0.8))
    )


def _current_18_numbered_normals() -> list[tuple[float, float, float]]:
    return (
        list(_HIGH_NORMALS)
        + _repeat_normal((0.0, 0.0, -1.0), 3)
        + _repeat_normal((0.0, 0.0, 1.0), 3)
    )


def _current_18_subset_preset(
    *,
    preset_name: str,
    ccd_ids: tuple[int, ...],
    directions_n: int = 30,
) -> BoundaryDetectorPreset:
    points = _current_18_numbered_points()
    normals = _current_18_numbered_normals()
    selected_points = [points[index - 1] for index in ccd_ids]
    selected_normals = [normals[index - 1] for index in ccd_ids]
    ccd_label = ",".join(str(ccd_id) for ccd_id in ccd_ids)
    return BoundaryDetectorPreset(
        preset_name=preset_name,
        wavelength_nm=560.0,
        directions_nx=int(directions_n),
        directions_ny=int(directions_n),
        fov_deg=120.0,
        n_detectors=len(ccd_ids),
        detector_points=selected_points,
        outward_normals=selected_normals,
        stage_scope="joint_inverse_current18_detector_config_sweep",
        information_tier=f"current18_subset_{ccd_label}_{int(directions_n)}x{int(directions_n)}",
        geometry_family="boundary_detector_current18_side_plus_z_faces",
        detector_layout_note=(
            "Subset of the current 18CCD candidate pool: 12 side-face detector "
            "points plus six z-face diagonal detector points. Retained CCD IDs "
            f"are {ccd_label} under the current project numbering."
        ),
        notes=(
            "Use this preset for strict detector-position sweeps after selecting "
            "the 18CCD z-face candidate geometry. Direction resolution, FOV, "
            "wavelength, training preset, and inverse loss settings should be "
            "kept fixed when comparing these subsets."
        ),
    )


def _engineering_15_no_z0_numbered_points() -> list[tuple[float, float, float]]:
    """Current engineering detector pool after removing z=0 face points.

    New numbering keeps current18 IDs 1-12 unchanged and maps new IDs
    13-15 to old current18 IDs 16-18 on the z=1 face.
    """

    return list(_HIGH_POINTS) + _z_face_diagonal_points(1.0, (0.2, 0.5, 0.8))


def _engineering_15_no_z0_numbered_normals() -> list[tuple[float, float, float]]:
    return list(_HIGH_NORMALS) + _repeat_normal((0.0, 0.0, 1.0), 3)


def _engineering_15_no_z0_subset_preset(
    *,
    preset_name: str,
    ccd_ids: tuple[int, ...],
    directions_n: int = 30,
) -> BoundaryDetectorPreset:
    points = _engineering_15_no_z0_numbered_points()
    normals = _engineering_15_no_z0_numbered_normals()
    selected_points = [points[index - 1] for index in ccd_ids]
    selected_normals = [normals[index - 1] for index in ccd_ids]
    ccd_label = ",".join(str(ccd_id) for ccd_id in ccd_ids)
    return BoundaryDetectorPreset(
        preset_name=preset_name,
        wavelength_nm=560.0,
        directions_nx=int(directions_n),
        directions_ny=int(directions_n),
        fov_deg=120.0,
        n_detectors=len(ccd_ids),
        detector_points=selected_points,
        outward_normals=selected_normals,
        stage_scope="joint_inverse_engineering15_no_z0_sweep",
        information_tier=f"engineering15_no_z0_subset_{ccd_label}_{int(directions_n)}x{int(directions_n)}",
        geometry_family="boundary_detector_engineering15_no_z0",
        detector_layout_note=(
            "Engineering 15CCD pool after removing the three z=0 detector "
            "points from the previous current18 pool. New IDs 1-12 match old "
            "current18 IDs 1-12; new IDs 13-15 match old current18 IDs 16-18 "
            "on z=1. Retained new CCD IDs are "
            f"{ccd_label}."
        ),
        notes=(
            "Use this preset for engineering-feasible detector sweeps where "
            "the flame-source z=0 face cannot host CCD detectors. Direction "
            "resolution, FOV, wavelength, training preset, and inverse losses "
            "should be kept fixed when comparing detector subsets."
        ),
    )


_GAO_FACE_TRIPLET = (
    (0.2, 0.8),
    (0.5, 0.5),
    (0.8, 0.2),
)
_GAO_NUMBERED_CCD_POINTS: dict[int, tuple[float, float, float]] = {
    # CCD(1)(2)(3): first side face in Fig. 6-2 order.
    1: (0.0, _GAO_FACE_TRIPLET[0][0], _GAO_FACE_TRIPLET[0][1]),
    2: (0.0, _GAO_FACE_TRIPLET[1][0], _GAO_FACE_TRIPLET[1][1]),
    3: (0.0, _GAO_FACE_TRIPLET[2][0], _GAO_FACE_TRIPLET[2][1]),
    # CCD(4)(5)(6): adjacent side face.
    4: (_GAO_FACE_TRIPLET[0][0], 0.0, _GAO_FACE_TRIPLET[0][1]),
    5: (_GAO_FACE_TRIPLET[1][0], 0.0, _GAO_FACE_TRIPLET[1][1]),
    6: (_GAO_FACE_TRIPLET[2][0], 0.0, _GAO_FACE_TRIPLET[2][1]),
    # CCD(7)(8)(9): opposite side face.
    7: (1.0, _GAO_FACE_TRIPLET[0][0], _GAO_FACE_TRIPLET[0][1]),
    8: (1.0, _GAO_FACE_TRIPLET[1][0], _GAO_FACE_TRIPLET[1][1]),
    9: (1.0, _GAO_FACE_TRIPLET[2][0], _GAO_FACE_TRIPLET[2][1]),
    # CCD(10)(11)(12): fourth side face.
    10: (_GAO_FACE_TRIPLET[0][0], 1.0, _GAO_FACE_TRIPLET[0][1]),
    11: (_GAO_FACE_TRIPLET[1][0], 1.0, _GAO_FACE_TRIPLET[1][1]),
    12: (_GAO_FACE_TRIPLET[2][0], 1.0, _GAO_FACE_TRIPLET[2][1]),
}
_GAO_NUMBERED_CCD_NORMALS: dict[int, tuple[float, float, float]] = {
    1: (-1.0, 0.0, 0.0),
    2: (-1.0, 0.0, 0.0),
    3: (-1.0, 0.0, 0.0),
    4: (0.0, -1.0, 0.0),
    5: (0.0, -1.0, 0.0),
    6: (0.0, -1.0, 0.0),
    7: (1.0, 0.0, 0.0),
    8: (1.0, 0.0, 0.0),
    9: (1.0, 0.0, 0.0),
    10: (0.0, 1.0, 0.0),
    11: (0.0, 1.0, 0.0),
    12: (0.0, 1.0, 0.0),
}

GAO_FIG65_COMBINATIONS: dict[str, tuple[int, ...]] = {
    "CCD123": (1, 2, 3),
    "CCD25": (2, 5),
    "CCD1346": (1, 3, 4, 6),
    "CCD25811": (2, 5, 8, 11),
    "CCD1346791012": (1, 3, 4, 6, 7, 9, 10, 12),
    "CCDALL12": tuple(range(1, 13)),
}

DEFAULT_LOW_DETECTOR_PRESET = "GI_LOW_INFO_4DET_20x20_FOV120"
DEFAULT_MID_DETECTOR_PRESET = "GI_MID_INFO_8DET_30x30_FOV120"
DEFAULT_HIGH_DETECTOR_PRESET = "GI_HIGH_INFO_12DET_40x40_FOV120_BOUNDARY"
DEFAULT_DETECTOR_PRESETS = (
    DEFAULT_LOW_DETECTOR_PRESET,
    DEFAULT_MID_DETECTOR_PRESET,
    DEFAULT_HIGH_DETECTOR_PRESET,
)


def _clone_preset(base: BoundaryDetectorPreset, *, preset_name: str) -> BoundaryDetectorPreset:
    return BoundaryDetectorPreset(
        preset_name=preset_name,
        wavelength_nm=base.wavelength_nm,
        directions_nx=base.directions_nx,
        directions_ny=base.directions_ny,
        fov_deg=base.fov_deg,
        n_detectors=base.n_detectors,
        detector_points=list(base.detector_points),
        outward_normals=list(base.outward_normals),
        stage_scope=base.stage_scope,
        information_tier=base.information_tier,
        geometry_family=base.geometry_family,
        detector_layout_note=base.detector_layout_note,
        notes=base.notes,
    )


def _high_direction_sweep_preset(
    *,
    preset_name: str,
    directions_n: int,
) -> BoundaryDetectorPreset:
    return BoundaryDetectorPreset(
        preset_name=preset_name,
        wavelength_nm=560.0,
        directions_nx=int(directions_n),
        directions_ny=int(directions_n),
        fov_deg=120.0,
        n_detectors=12,
        detector_points=_HIGH_POINTS,
        outward_normals=_HIGH_NORMALS,
        stage_scope="joint_inverse_detector_direction_sweep",
        information_tier=f"high_12det_{int(directions_n)}x{int(directions_n)}",
        geometry_family="boundary_detector_side_faces_direction_resolution_sweep",
        detector_layout_note=(
            "Same 12 side-face detector points as the default HIGH preset "
            "(three z layers at 0.2, 0.5, and 0.8); only the per-detector "
            f"direction grid is changed to {int(directions_n)}x{int(directions_n)}."
        ),
        notes=(
            "Single-factor detector-ray-count sweep preset for joint inverse tests. "
            "The detector positions, outward normals, wavelength, FOV, and detector "
            "count are fixed; only directions_nx/directions_ny change."
        ),
    )


def _select_high_detector_layers(
    layer_indices: tuple[int, ...],
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Select balanced side-face detector subsets from the 12-point HIGH layout."""
    selected_points: list[tuple[float, float, float]] = []
    selected_normals: list[tuple[float, float, float]] = []
    for face_start in (0, 3, 6, 9):
        for layer_index in layer_indices:
            if layer_index not in (0, 1, 2):
                raise ValueError("HIGH detector layer indices must be 0, 1, or 2.")
            selected_points.append(_HIGH_POINTS[face_start + layer_index])
            selected_normals.append(_HIGH_NORMALS[face_start + layer_index])
    return selected_points, selected_normals


def _high_detector_count_sweep_preset(
    *,
    preset_name: str,
    layer_indices: tuple[int, ...],
    directions_n: int = 20,
) -> BoundaryDetectorPreset:
    detector_points, outward_normals = _select_high_detector_layers(layer_indices)
    detector_count = len(detector_points)
    layer_label = "".join(str(index) for index in layer_indices)
    return BoundaryDetectorPreset(
        preset_name=preset_name,
        wavelength_nm=560.0,
        directions_nx=int(directions_n),
        directions_ny=int(directions_n),
        fov_deg=120.0,
        n_detectors=detector_count,
        detector_points=detector_points,
        outward_normals=outward_normals,
        stage_scope="joint_inverse_detector_count_sweep",
        information_tier=f"high_subset_{detector_count}det_20x20",
        geometry_family="boundary_detector_side_faces_detector_count_sweep",
        detector_layout_note=(
            "Balanced subset of the default 12-point HIGH side-face detector "
            "layout. The retained HIGH layer indices are "
            f"{layer_label}; the per-detector direction grid is fixed at "
            f"{int(directions_n)}x{int(directions_n)}."
        ),
        notes=(
            "Single-factor detector-count sweep preset for joint inverse tests. "
            "The wavelength, FOV, direction resolution, and side-face family are "
            "fixed; only the number of retained HIGH-layout detector points changes."
        ),
    )


def _gao_fig65_preset(
    *,
    preset_name: str,
    combination_key: str,
    directions_n: int = 40,
) -> BoundaryDetectorPreset:
    ccd_ids = GAO_FIG65_COMBINATIONS[str(combination_key)]
    detector_points = [_GAO_NUMBERED_CCD_POINTS[int(ccd_id)] for ccd_id in ccd_ids]
    outward_normals = [_GAO_NUMBERED_CCD_NORMALS[int(ccd_id)] for ccd_id in ccd_ids]
    ccd_label = ",".join(str(ccd_id) for ccd_id in ccd_ids)
    return BoundaryDetectorPreset(
        preset_name=preset_name,
        wavelength_nm=560.0,
        directions_nx=int(directions_n),
        directions_ny=int(directions_n),
        fov_deg=120.0,
        n_detectors=len(ccd_ids),
        detector_points=detector_points,
        outward_normals=outward_normals,
        stage_scope="gao_fig65_detector_combination_sweep",
        information_tier=f"gao_fig65_{combination_key}_{int(directions_n)}x{int(directions_n)}",
        geometry_family="gao_fig62_numbered_boundary_detector_side_faces",
        detector_layout_note=(
            "Gao thesis Fig. 6-2 numbered CCD layout mapped to boundary detector "
            "points on the unit cube. CCD IDs retained for this preset: "
            f"{ccd_label}. The center-side CCD combination is CCD(2)(5)(8)(11), "
            "and the thesis-selected 8-CCD combination is CCD(1)(3)(4)(6)(7)(9)(10)(12)."
        ),
        notes=(
            "Use this preset for Gao Fig. 6-5 style full inverse PINN sweeps. "
            "The mapping preserves the thesis CCD numbering and side-face "
            "combination logic while replacing external pinhole cameras by the "
            "project's boundary detector point plus direction-grid observation model."
        ),
    )


DETECTOR_PRESETS: dict[str, BoundaryDetectorPreset] = {
    "BD_LOW_INFO_4DET_20x20_FOV120": BoundaryDetectorPreset(
        preset_name="BD_LOW_INFO_4DET_20x20_FOV120",
        wavelength_nm=560.0,
        directions_nx=20,
        directions_ny=20,
        fov_deg=120.0,
        n_detectors=4,
        detector_points=_LOW_POINTS,
        outward_normals=_LOW_NORMALS,
        stage_scope="boundary_detector_initial",
        information_tier="low",
        geometry_family="boundary_detector_side_faces",
        detector_layout_note="One detector point on each of the four side faces.",
        notes=(
            "Low-information boundary-detector scaffold inspired by the MATLAB "
            "response-matrix package. Uses four side-face detector points and "
            "a 20x20 multi-direction sampling grid at each point."
        ),
    ),
    "BD_MID_INFO_8DET_30x30_FOV120": BoundaryDetectorPreset(
        preset_name="BD_MID_INFO_8DET_30x30_FOV120",
        wavelength_nm=560.0,
        directions_nx=30,
        directions_ny=30,
        fov_deg=120.0,
        n_detectors=8,
        detector_points=_MID_POINTS,
        outward_normals=_MID_NORMALS,
        stage_scope="boundary_detector_initial",
        information_tier="mid",
        geometry_family="boundary_detector_side_faces",
        detector_layout_note="Two detector points on each of the four side faces.",
        notes=(
            "Mid-information boundary-detector scaffold. The detector count "
            "and direction count both increase relative to the low preset."
        ),
    ),
    "CCD560_12DET_40x40_FOV120_BOUNDARY_MATRIX": BoundaryDetectorPreset(
        preset_name="CCD560_12DET_40x40_FOV120_BOUNDARY_MATRIX",
        wavelength_nm=560.0,
        directions_nx=40,
        directions_ny=40,
        fov_deg=120.0,
        n_detectors=12,
        detector_points=_HIGH_POINTS,
        outward_normals=_HIGH_NORMALS,
        stage_scope="boundary_detector_formal_candidate_initial",
        information_tier="thesis_facing_initial",
        geometry_family="boundary_detector_side_faces",
        detector_layout_note=(
            "Three detector points on each of the four side faces, with z levels "
            "at 0.2, 0.5, and 0.8, adapted from the thesis-facing 12-CCD intent "
            "while using detector points on the cube boundary rather than external "
            "pinhole cameras."
        ),
        notes=(
            "Initial 3D boundary-detector adaptation of the doctoral CCD intent: "
            "560 nm, 12 detectors, 40x40 direction sampling, 120 degree FOV, and "
            "three z layers (0.2, 0.5, 0.8) across the side-face detector points. "
            "This is a detector-point plus multi-direction scaffold, not a claim of "
            "exact doctoral effective-direction filtering."
        ),
    ),
    "GI_HIGH_INFO_12DET_20x20_FOV120_BOUNDARY": _high_direction_sweep_preset(
        preset_name="GI_HIGH_INFO_12DET_20x20_FOV120_BOUNDARY",
        directions_n=20,
    ),
    "GI_HIGH_INFO_12DET_30x30_FOV120_BOUNDARY": _high_direction_sweep_preset(
        preset_name="GI_HIGH_INFO_12DET_30x30_FOV120_BOUNDARY",
        directions_n=30,
    ),
    "GI_CURRENT18_CCD28_30x30_FOV120_BOUNDARY": _current_18_subset_preset(
        preset_name="GI_CURRENT18_CCD28_30x30_FOV120_BOUNDARY",
        ccd_ids=(2, 8),
        directions_n=30,
    ),
    "GI_CURRENT18_CCD123789_30x30_FOV120_BOUNDARY": _current_18_subset_preset(
        preset_name="GI_CURRENT18_CCD123789_30x30_FOV120_BOUNDARY",
        ccd_ids=(1, 2, 3, 7, 8, 9),
        directions_n=30,
    ),
    "GI_CURRENT18_CCD25811_30x30_FOV120_BOUNDARY": _current_18_subset_preset(
        preset_name="GI_CURRENT18_CCD25811_30x30_FOV120_BOUNDARY",
        ccd_ids=(2, 5, 8, 11),
        directions_n=30,
    ),
    "GI_CURRENT18_CCD258111417_30x30_FOV120_BOUNDARY": _current_18_subset_preset(
        preset_name="GI_CURRENT18_CCD258111417_30x30_FOV120_BOUNDARY",
        ccd_ids=(2, 5, 8, 11, 14, 17),
        directions_n=30,
    ),
    "GI_ENGINEERING15_CCD2581114_30x30_FOV120_BOUNDARY": _engineering_15_no_z0_subset_preset(
        preset_name="GI_ENGINEERING15_CCD2581114_30x30_FOV120_BOUNDARY",
        ccd_ids=(2, 5, 8, 11, 14),
        directions_n=30,
    ),
    "GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY": _engineering_15_no_z0_subset_preset(
        preset_name="GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY",
        ccd_ids=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        directions_n=30,
    ),
    "GI_HIGH_INFO_14DET_30x30_FOV120_ZCENTER_BOUNDARY": _high_with_z_face_diagonal_preset(
        preset_name="GI_HIGH_INFO_14DET_30x30_FOV120_ZCENTER_BOUNDARY",
        z_diagonal_values=(0.5,),
        directions_n=30,
    ),
    "GI_HIGH_INFO_16DET_30x30_FOV120_ZDIAG0208_BOUNDARY": _high_with_z_face_diagonal_preset(
        preset_name="GI_HIGH_INFO_16DET_30x30_FOV120_ZDIAG0208_BOUNDARY",
        z_diagonal_values=(0.2, 0.8),
        directions_n=30,
    ),
    "GI_HIGH_INFO_18DET_30x30_FOV120_ZDIAG020508_BOUNDARY": _high_with_z_face_diagonal_preset(
        preset_name="GI_HIGH_INFO_18DET_30x30_FOV120_ZDIAG020508_BOUNDARY",
        z_diagonal_values=(0.2, 0.5, 0.8),
        directions_n=30,
    ),
    "GI_HIGH_INFO_12DET_50x50_FOV120_BOUNDARY": _high_direction_sweep_preset(
        preset_name="GI_HIGH_INFO_12DET_50x50_FOV120_BOUNDARY",
        directions_n=50,
    ),
    "GI_HIGH_INFO_8DET_20x20_FOV120_BOUNDARY": _high_detector_count_sweep_preset(
        preset_name="GI_HIGH_INFO_8DET_20x20_FOV120_BOUNDARY",
        layer_indices=(0, 2),
    ),
    "GI_HIGH_INFO_4DET_20x20_FOV120_BOUNDARY": _high_detector_count_sweep_preset(
        preset_name="GI_HIGH_INFO_4DET_20x20_FOV120_BOUNDARY",
        layer_indices=(1,),
    ),
    "GAO_FIG65_CCD123_40x40_FOV120_BOUNDARY": _gao_fig65_preset(
        preset_name="GAO_FIG65_CCD123_40x40_FOV120_BOUNDARY",
        combination_key="CCD123",
        directions_n=40,
    ),
    "GAO_FIG65_CCD25_40x40_FOV120_BOUNDARY": _gao_fig65_preset(
        preset_name="GAO_FIG65_CCD25_40x40_FOV120_BOUNDARY",
        combination_key="CCD25",
        directions_n=40,
    ),
    "GAO_FIG65_CCD1346_40x40_FOV120_BOUNDARY": _gao_fig65_preset(
        preset_name="GAO_FIG65_CCD1346_40x40_FOV120_BOUNDARY",
        combination_key="CCD1346",
        directions_n=40,
    ),
    "GAO_FIG65_CCD25811_40x40_FOV120_BOUNDARY": _gao_fig65_preset(
        preset_name="GAO_FIG65_CCD25811_40x40_FOV120_BOUNDARY",
        combination_key="CCD25811",
        directions_n=40,
    ),
    "GAO_FIG65_CCD1346791012_40x40_FOV120_BOUNDARY": _gao_fig65_preset(
        preset_name="GAO_FIG65_CCD1346791012_40x40_FOV120_BOUNDARY",
        combination_key="CCD1346791012",
        directions_n=40,
    ),
    "GAO_FIG65_CCDALL12_40x40_FOV120_BOUNDARY": _gao_fig65_preset(
        preset_name="GAO_FIG65_CCDALL12_40x40_FOV120_BOUNDARY",
        combination_key="CCDALL12",
        directions_n=40,
    ),
}

_HIGH_LAYER_ALIASES: dict[str, tuple[int, ...]] = {
    "LOWER": (0,),
    "CENTER": (1,),
    "UPPER": (2,),
    "LC": (0, 1),
    "LU": (0, 2),
    "CU": (1, 2),
    "LCU": (0, 1, 2),
}


def _try_dynamic_high_subset_preset(preset_name: str) -> BoundaryDetectorPreset | None:
    """Parse Gao-style detector subset names without hand-registering every combo.

    Supported pattern:
    ``GI_HIGH_INFO_<N>DET_<LAYER>_<D>x<D>_FOV120_BOUNDARY``

    Examples:
    ``GI_HIGH_INFO_8DET_LU_40x40_FOV120_BOUNDARY`` keeps the lower and upper
    HIGH-layout detector layers on every side face, while
    ``GI_HIGH_INFO_4DET_CENTER_30x30_FOV120_BOUNDARY`` keeps only the center
    layer. This keeps parameter sweeps reproducible without bloating the static
    preset table.
    """

    prefix = "GI_HIGH_INFO_"
    suffix = "_FOV120_BOUNDARY"
    if not (preset_name.startswith(prefix) and preset_name.endswith(suffix)):
        return None
    body = preset_name[len(prefix) : -len(suffix)]
    parts = body.split("_")
    if len(parts) != 3:
        return None
    det_token, layer_token, direction_token = parts
    if not det_token.endswith("DET"):
        return None
    try:
        n_detectors = int(det_token[:-3])
        nx_text, ny_text = direction_token.lower().split("x", maxsplit=1)
        directions_nx = int(nx_text)
        directions_ny = int(ny_text)
    except (TypeError, ValueError):
        return None
    if directions_nx != directions_ny:
        return None
    layer_indices = _HIGH_LAYER_ALIASES.get(layer_token.upper())
    if layer_indices is None:
        return None
    if n_detectors != 4 * len(layer_indices):
        return None
    return _high_detector_count_sweep_preset(
        preset_name=preset_name,
        layer_indices=layer_indices,
        directions_n=directions_nx,
    )


def _try_dynamic_high_zdiag_preset(preset_name: str) -> BoundaryDetectorPreset | None:
    """Parse current 18CCD z-face diagonal presets with arbitrary resolution.

    Supported pattern:
    ``GI_HIGH_INFO_<N>DET_<D>x<D>_FOV120_ZDIAG<coords>_BOUNDARY``

    Examples:
    ``GI_HIGH_INFO_18DET_70x70_FOV120_ZDIAG020508_BOUNDARY`` keeps the
    selected 18CCD geometry and changes only the per-detector direction grid.
    The ``coords`` token is encoded as pairs of decimal digits, so ``020508``
    maps to ``(0.2, 0.5, 0.8)``.
    """

    prefix = "GI_HIGH_INFO_"
    suffix = "_BOUNDARY"
    if not (preset_name.startswith(prefix) and preset_name.endswith(suffix)):
        return None
    body = preset_name[len(prefix) : -len(suffix)]
    parts = body.split("_")
    if len(parts) != 4:
        return None
    det_token, direction_token, fov_token, zdiag_token = parts
    if not det_token.endswith("DET") or fov_token != "FOV120":
        return None
    if not zdiag_token.startswith("ZDIAG"):
        return None
    try:
        n_detectors = int(det_token[:-3])
        nx_text, ny_text = direction_token.lower().split("x", maxsplit=1)
        directions_nx = int(nx_text)
        directions_ny = int(ny_text)
    except (TypeError, ValueError):
        return None
    if directions_nx != directions_ny:
        return None
    coord_token = zdiag_token.removeprefix("ZDIAG")
    if len(coord_token) % 2 != 0 or not coord_token:
        return None
    try:
        z_values = tuple(int(coord_token[index : index + 2]) / 10.0 for index in range(0, len(coord_token), 2))
    except ValueError:
        return None
    if n_detectors != len(_HIGH_POINTS) + 2 * len(z_values):
        return None
    return _high_with_z_face_diagonal_preset(
        preset_name=preset_name,
        z_diagonal_values=z_values,
        directions_n=directions_nx,
    )


def _try_dynamic_gao_fig65_preset(preset_name: str) -> BoundaryDetectorPreset | None:
    prefix = "GAO_FIG65_"
    suffix = "_FOV120_BOUNDARY"
    if not (preset_name.startswith(prefix) and preset_name.endswith(suffix)):
        return None
    body = preset_name[len(prefix) : -len(suffix)]
    parts = body.split("_")
    if len(parts) != 2:
        return None
    combination_key, direction_token = parts
    if combination_key not in GAO_FIG65_COMBINATIONS:
        return None
    try:
        nx_text, ny_text = direction_token.lower().split("x", maxsplit=1)
        directions_nx = int(nx_text)
        directions_ny = int(ny_text)
    except (TypeError, ValueError):
        return None
    if directions_nx != directions_ny:
        return None
    return _gao_fig65_preset(
        preset_name=preset_name,
        combination_key=combination_key,
        directions_n=directions_nx,
    )


_ENGINEERING15_DYNAMIC_COMBINATIONS: dict[str, tuple[int, ...]] = {
    "CCD2581114": (2, 5, 8, 11, 14),
    "ALL15": tuple(range(1, 16)),
}


def _try_dynamic_engineering15_preset(preset_name: str) -> BoundaryDetectorPreset | None:
    prefix = "GI_ENGINEERING15_"
    suffix = "_FOV120_BOUNDARY"
    if not (preset_name.startswith(prefix) and preset_name.endswith(suffix)):
        return None
    body = preset_name[len(prefix) : -len(suffix)]
    parts = body.split("_")
    if len(parts) != 2:
        return None
    combination_key, direction_token = parts
    ccd_ids = _ENGINEERING15_DYNAMIC_COMBINATIONS.get(combination_key)
    if ccd_ids is None:
        return None
    try:
        nx_text, ny_text = direction_token.lower().split("x", maxsplit=1)
        directions_nx = int(nx_text)
        directions_ny = int(ny_text)
    except (TypeError, ValueError):
        return None
    if directions_nx != directions_ny:
        return None
    return _engineering_15_no_z0_subset_preset(
        preset_name=preset_name,
        ccd_ids=ccd_ids,
        directions_n=directions_nx,
    )


DETECTOR_PRESETS[DEFAULT_LOW_DETECTOR_PRESET] = _clone_preset(
    DETECTOR_PRESETS["BD_LOW_INFO_4DET_20x20_FOV120"],
    preset_name=DEFAULT_LOW_DETECTOR_PRESET,
)
DETECTOR_PRESETS[DEFAULT_MID_DETECTOR_PRESET] = _clone_preset(
    DETECTOR_PRESETS["BD_MID_INFO_8DET_30x30_FOV120"],
    preset_name=DEFAULT_MID_DETECTOR_PRESET,
)
DETECTOR_PRESETS[DEFAULT_HIGH_DETECTOR_PRESET] = _clone_preset(
    DETECTOR_PRESETS["CCD560_12DET_40x40_FOV120_BOUNDARY_MATRIX"],
    preset_name=DEFAULT_HIGH_DETECTOR_PRESET,
)


def get_detector_preset(preset_name: str) -> BoundaryDetectorPreset:
    try:
        return DETECTOR_PRESETS[preset_name]
    except KeyError as exc:
        dynamic = _try_dynamic_high_subset_preset(preset_name)
        if dynamic is not None:
            return dynamic
        dynamic_zdiag = _try_dynamic_high_zdiag_preset(preset_name)
        if dynamic_zdiag is not None:
            return dynamic_zdiag
        dynamic_gao = _try_dynamic_gao_fig65_preset(preset_name)
        if dynamic_gao is not None:
            return dynamic_gao
        dynamic_engineering15 = _try_dynamic_engineering15_preset(preset_name)
        if dynamic_engineering15 is not None:
            return dynamic_engineering15
        valid = ", ".join(sorted(DETECTOR_PRESETS))
        raise KeyError(
            f"Unknown detector preset '{preset_name}'. Valid presets: {valid}"
        ) from exc
