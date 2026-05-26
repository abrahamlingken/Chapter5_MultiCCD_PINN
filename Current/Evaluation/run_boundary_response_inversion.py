"""Run a first-pass boundary-detector response-matrix inversion demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Configs.detector_presets import get_detector_preset  # noqa: E402
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.Observation.boundary_detector_geometry import (  # noqa: E402
        BoundaryDetectorConfig,
        build_boundary_detector_observation_set,
    )
    from Current.Solvers.Inverse.response_matrix_pure_absorption import (  # noqa: E402
        build_dense_response_matrix,
        reconstruct_ib_field_pseudoinverse,
        reconstruction_error_summary,
        simulate_measurements,
    )
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Configs.detector_presets import get_detector_preset  # noqa: E402
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.Observation.boundary_detector_geometry import (  # noqa: E402
        BoundaryDetectorConfig,
        build_boundary_detector_observation_set,
    )
    from Current.Solvers.Inverse.response_matrix_pure_absorption import (  # noqa: E402
        build_dense_response_matrix,
        reconstruct_ib_field_pseudoinverse,
        reconstruction_error_summary,
        simulate_measurements,
    )
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402


def _path_relative_to_project(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _detector_configs_from_preset(preset) -> list[BoundaryDetectorConfig]:
    detectors: list[BoundaryDetectorConfig] = []
    for detector_id, (point, outward_normal) in enumerate(
        zip(preset.detector_points, preset.outward_normals)
    ):
        detectors.append(
            BoundaryDetectorConfig(
                detector_id=detector_id,
                point=tuple(point),
                outward_normal=tuple(outward_normal),
                directions_nx=int(preset.directions_nx),
                directions_ny=int(preset.directions_ny),
                fov_deg=float(preset.fov_deg),
                notes=preset.notes,
            )
        )
    return detectors


def _build_synthetic_ib_field(
    grid,
    *,
    field_kind: str,
) -> np.ndarray:
    xyz = np.asarray(grid.centers_xyz, dtype=np.float64)
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    if field_kind == "double_hotspot":
        field = (
            0.20
            + 0.45 * np.exp(-45.0 * ((x - 0.30) ** 2 + (y - 0.68) ** 2 + (z - 0.50) ** 2))
            + 0.32 * np.exp(-55.0 * ((x - 0.72) ** 2 + (y - 0.35) ** 2 + (z - 0.50) ** 2))
        )
    elif field_kind == "center_hotspot":
        field = 0.20 + 0.60 * np.exp(
            -50.0 * ((x - 0.50) ** 2 + (y - 0.50) ** 2 + (z - 0.50) ** 2)
        )
    else:
        raise ValueError(f"Unsupported synthetic field kind: {field_kind}")
    return np.clip(field, 0.0, 1.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build a boundary-detector response matrix and run a first-pass "
            "pseudo-inverse reconstruction on a synthetic voxelwise source field."
        )
    )
    parser.add_argument(
        "--detector-preset",
        default="CCD560_12DET_40x40_FOV120_BOUNDARY_MATRIX",
    )
    parser.add_argument("--case", default="TH_A_PureAbsorption")
    parser.add_argument("--nx", type=int, default=10)
    parser.add_argument("--ny", type=int, default=10)
    parser.add_argument("--nz", type=int, default=10)
    parser.add_argument(
        "--synthetic-field",
        choices=("double_hotspot", "center_hotspot"),
        default="double_hotspot",
    )
    parser.add_argument("--noise-level", type=float, default=0.0)
    parser.add_argument("--noise-seed", type=int, default=123)
    parser.add_argument("--rcond", type=float, default=1.0e-8)
    parser.add_argument("--save-response-matrix", action="store_true")
    parser.add_argument("--outdir", default=None)
    return parser


def run_inversion(args: argparse.Namespace) -> dict[str, object]:
    preset = get_detector_preset(str(args.detector_preset))
    case = get_thermal_case(str(args.case))
    if case.name != "TH_A_PureAbsorption":
        raise NotImplementedError("Initial response-matrix route currently supports TH_A_PureAbsorption only.")
    if abs(case.sigma_s_default) > 1.0e-12:
        raise NotImplementedError("Initial response-matrix route currently supports sigma_s = 0 only.")

    outdir = (
        Path(args.outdir)
        if args.outdir is not None
        else get_artifacts_dir()
        / "BoundaryDetector_ResponseMatrix"
        / case.name
        / preset.preset_name
    )
    outdir = ensure_dir(outdir)

    observation = build_boundary_detector_observation_set(
        _detector_configs_from_preset(preset),
        wavelength_nm=preset.wavelength_nm,
        preset_name=preset.preset_name,
        case_name=case.name,
    )
    response_matrix, grid = build_dense_response_matrix(
        observation,
        nx=int(args.nx),
        ny=int(args.ny),
        nz=int(args.nz),
        kappa=float(case.kappa_default),
    )
    ib_true = _build_synthetic_ib_field(grid, field_kind=str(args.synthetic_field))
    b_clean = simulate_measurements(response_matrix, ib_true)

    if float(args.noise_level) > 0.0:
        rng = np.random.default_rng(int(args.noise_seed))
        noise = rng.normal(loc=0.0, scale=float(args.noise_level), size=b_clean.shape)
        b_used = b_clean * (1.0 + noise)
    else:
        b_used = np.asarray(b_clean, dtype=np.float64)

    ib_recon = reconstruct_ib_field_pseudoinverse(
        response_matrix,
        b_used,
        rcond=float(args.rcond),
    )
    summary = reconstruction_error_summary(ib_recon, ib_true)

    np.save(outdir / "ib_field_true.npy", ib_true)
    np.save(outdir / "ib_field_reconstructed.npy", ib_recon)
    np.save(outdir / "measurements_clean.npy", b_clean)
    np.save(outdir / "measurements_used.npy", b_used)
    np.save(outdir / "voxel_centers_xyz.npy", grid.centers_xyz)
    if bool(args.save_response_matrix):
        np.save(outdir / "response_matrix.npy", response_matrix)

    metadata = {
        "dataset_kind": "boundary_detector_response_matrix_initial",
        "case_name": case.name,
        "case_config": case.to_dict(),
        "preset_name": preset.preset_name,
        "detector_preset": preset.to_dict(),
        "observation_backend": "boundary_detector",
        "number_of_measurement_rows": int(response_matrix.shape[0]),
        "number_of_detectors": int(preset.n_detectors),
        "directions_per_detector": int(preset.directions_nx * preset.directions_ny),
        "voxel_grid": {
            "nx": int(grid.nx),
            "ny": int(grid.ny),
            "nz": int(grid.nz),
            "n_cells": int(grid.n_cells),
        },
        "synthetic_field_kind": str(args.synthetic_field),
        "noise_level": float(args.noise_level),
        "rcond": float(args.rcond),
        "response_matrix_shape": [int(value) for value in response_matrix.shape],
        "ib_field_true_path": _path_relative_to_project(outdir / "ib_field_true.npy"),
        "ib_field_reconstructed_path": _path_relative_to_project(outdir / "ib_field_reconstructed.npy"),
        "measurements_clean_path": _path_relative_to_project(outdir / "measurements_clean.npy"),
        "measurements_used_path": _path_relative_to_project(outdir / "measurements_used.npy"),
        "response_matrix_path": (
            _path_relative_to_project(outdir / "response_matrix.npy")
            if bool(args.save_response_matrix)
            else None
        ),
        "reconstruction_summary": summary,
        "notes": [
            "This route follows the MATLAB package's boundary detector point plus direction-family logic.",
            "The current 3D implementation uses a deterministic pure-absorption response matrix rather than reverse Monte Carlo.",
            "The reconstructed unknown is a voxelwise normalized blackbody-radiance proxy field, not a thesis-grade temperature inversion product.",
        ],
    }
    save_json(metadata, outdir / "response_matrix_inversion_summary.json")
    return metadata


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    result = run_inversion(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
