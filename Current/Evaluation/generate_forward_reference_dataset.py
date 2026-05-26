"""Generate an independent forward-reference dataset on an existing ray table."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Configs.camera_presets import get_camera_preset  # noqa: E402
    from Current.Configs.detector_presets import (  # noqa: E402
        DEFAULT_LOW_DETECTOR_PRESET,
        get_detector_preset,
    )
    from Current.Configs.reference_benchmarks import get_reference_benchmark  # noqa: E402
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.Observation.value_contracts import compute_array_stats  # noqa: E402
    from Current.Solvers.Reference.pure_absorption_reference import (  # noqa: E402
        build_reference_from_ray_table,
    )
    from Current.Utils.io_formats import (  # noqa: E402
        STAGE1C_OBSERVATION_FIELDS,
        load_json,
        load_ray_table_npz,
        save_json,
        save_ray_table_npz,
    )
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Configs.camera_presets import get_camera_preset  # noqa: E402
    from Current.Configs.detector_presets import (  # noqa: E402
        DEFAULT_LOW_DETECTOR_PRESET,
        get_detector_preset,
    )
    from Current.Configs.reference_benchmarks import get_reference_benchmark  # noqa: E402
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.Observation.value_contracts import compute_array_stats  # noqa: E402
    from Current.Solvers.Reference.pure_absorption_reference import (  # noqa: E402
        build_reference_from_ray_table,
    )
    from Current.Utils.io_formats import (  # noqa: E402
        STAGE1C_OBSERVATION_FIELDS,
        load_json,
        load_ray_table_npz,
        save_json,
        save_ray_table_npz,
    )
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402


def _path_relative_to_project(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _path_length_stats(path_length: np.ndarray) -> dict[str, float]:
    path_length = np.asarray(path_length, dtype=np.float64).reshape(-1)
    return {
        "path_length_min": float(np.min(path_length)),
        "path_length_max": float(np.max(path_length)),
        "path_length_mean": float(np.mean(path_length)),
        "path_length_std": float(np.std(path_length)),
        "path_length_q05": float(np.quantile(path_length, 0.05)),
        "path_length_q50": float(np.quantile(path_length, 0.50)),
        "path_length_q95": float(np.quantile(path_length, 0.95)),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate an independent pure-absorption forward reference on the "
            "same measurement-major observation rays as an existing Chapter 5 dataset."
        )
    )
    parser.add_argument("--reference-name", default="REF_PURE_ABS_UNIT_CUBE_CONSTANT")
    parser.add_argument("--case", default="TH_A_PureAbsorption")
    parser.add_argument(
        "--observation-backend",
        choices=("auto", "camera_pinhole", "boundary_detector"),
        default="boundary_detector",
    )
    parser.add_argument("--camera-preset", default="GI_LOW_INFO_4CAM_16x16")
    parser.add_argument("--detector-preset", default=DEFAULT_LOW_DETECTOR_PRESET)
    parser.add_argument("--source-dataset-dir", default=None)
    parser.add_argument("--ray-table-path", default=None)
    parser.add_argument("--radiance-mode", choices=("normalized", "scientific"), default="normalized")
    parser.add_argument("--num-steps", type=int, default=256)
    parser.add_argument("--allow-direction-mismatch", action="store_true")
    parser.add_argument("--direction-mismatch-atol", type=float, default=1.0e-8)
    parser.add_argument("--outdir", default=None)
    return parser


def _load_observation_preset(
    *,
    observation_backend: str,
    preset_name: str,
):
    if observation_backend == "camera_pinhole":
        return get_camera_preset(preset_name)
    if observation_backend == "boundary_detector":
        return get_detector_preset(preset_name)
    raise ValueError(f"Unsupported observation backend: {observation_backend}")


def _resolve_observation_backend_and_preset(
    args: argparse.Namespace,
    source_metadata: dict[str, object] | None,
):
    requested_backend = str(getattr(args, "observation_backend", "boundary_detector"))
    metadata_backend = (
        str(source_metadata.get("observation_backend"))
        if source_metadata is not None and source_metadata.get("observation_backend") is not None
        else None
    )
    if requested_backend == "auto":
        observation_backend = metadata_backend or "boundary_detector"
    else:
        observation_backend = requested_backend
        if metadata_backend is not None and observation_backend != metadata_backend:
            raise ValueError(
                "Requested observation backend "
                f"'{observation_backend}' does not match source dataset backend '{metadata_backend}'."
            )

    if source_metadata is not None and source_metadata.get("preset_name") is not None:
        preset_name = str(source_metadata["preset_name"])
    elif observation_backend == "boundary_detector":
        preset_name = str(getattr(args, "detector_preset", DEFAULT_LOW_DETECTOR_PRESET))
    else:
        preset_name = str(getattr(args, "camera_preset", "GI_LOW_INFO_4CAM_16x16"))

    preset = _load_observation_preset(
        observation_backend=observation_backend,
        preset_name=preset_name,
    )
    return observation_backend, preset


def generate_reference_dataset(args: argparse.Namespace) -> dict[str, object]:
    reference_config = get_reference_benchmark(str(args.reference_name))
    case_config = get_thermal_case(str(args.case))

    source_dataset_dir = Path(args.source_dataset_dir) if args.source_dataset_dir else None
    source_metadata = None
    if source_dataset_dir is not None:
        metadata_path = source_dataset_dir / "metadata.json"
        if metadata_path.exists():
            source_metadata = load_json(metadata_path)
    source_case_name = (
        str(source_metadata.get("case_name", case_config.name))
        if source_metadata is not None
        else case_config.name
    )
    if source_case_name != case_config.name:
        raise ValueError(
            f"Source dataset case '{source_case_name}' does not match requested case '{case_config.name}'."
        )
    observation_backend, preset = _resolve_observation_backend_and_preset(
        args,
        source_metadata,
    )

    if args.ray_table_path:
        source_ray_table_path = Path(args.ray_table_path)
    elif source_dataset_dir is not None:
        source_ray_table_path = source_dataset_dir / "ray_table.npz"
    else:
        source_ray_table_path = (
            get_artifacts_dir()
            / "CCD_Synthetic"
            / case_config.name
            / preset.preset_name
            / "ray_table.npz"
        )
    if not source_ray_table_path.exists():
        raise FileNotFoundError(f"Ray table not found: {source_ray_table_path}")

    ray_table = load_ray_table_npz(source_ray_table_path)
    for field in STAGE1C_OBSERVATION_FIELDS:
        if field not in ray_table:
            raise KeyError(f"Ray table is missing required field '{field}'.")

    default_outdir = (
        get_artifacts_dir()
        / "Forward_Reference"
        / case_config.name
        / preset.preset_name
        / reference_config.reference_name
    )
    outdir = ensure_dir(Path(args.outdir) if args.outdir is not None else default_outdir)

    reference_result = build_reference_from_ray_table(
        ray_table,
        benchmark_config=reference_config,
        case_config=case_config,
        wavelength_nm=float(preset.wavelength_nm),
        radiance_mode=str(args.radiance_mode),
        num_steps=int(args.num_steps),
        allow_direction_mismatch=bool(getattr(args, "allow_direction_mismatch", False)),
        direction_mismatch_atol=float(getattr(args, "direction_mismatch_atol", 1.0e-8)),
    )

    i_ref_path = outdir / "I_ref.npy"
    path_length_path = outdir / "path_length.npy"
    np.save(i_ref_path, reference_result.values)
    np.save(path_length_path, reference_result.path_length)

    copied_ray_table_path = save_ray_table_npz(
        outdir / "ray_table.npz",
        required_fields=STAGE1C_OBSERVATION_FIELDS,
        **ray_table,
    )

    reference_stats = compute_array_stats(reference_result.values)
    path_length_stats = _path_length_stats(reference_result.path_length)

    metadata = {
        "reference_kind": "stage2a_forward_reference_dataset",
        "stage_label": "Stage 2A.R",
        "reference_dir": _path_relative_to_project(outdir),
        "source_ray_table": _path_relative_to_project(source_ray_table_path),
        "copied_ray_table_path": _path_relative_to_project(copied_ray_table_path),
        "reference_name": reference_config.reference_name,
        "reference_type": reference_result.reference_type,
        "case_name": case_config.name,
        "observation_backend": observation_backend,
        "preset_name": preset.preset_name,
        "number_of_rays": int(reference_result.values.size),
        "wavelength_nm": float(preset.wavelength_nm),
        "radiance_mode": str(args.radiance_mode),
        "num_steps": int(args.num_steps),
        "kappa": float(reference_config.kappa),
        "sigma_s": float(reference_config.sigma_s),
        "boundary_type": reference_config.boundary_type,
        "geometry_name": reference_config.geometry_name,
        "ib_value": float(reference_result.ib_value),
        "source_term_value": float(reference_result.source_term_value),
        "temperature_min_k": float(reference_result.temperature_min_k),
        "temperature_max_k": float(reference_result.temperature_max_k),
        "temperature_mean_k": float(reference_result.temperature_mean_k),
        "reference_radiance_min": float(reference_result.reference_radiance_min),
        "reference_radiance_max": float(reference_result.reference_radiance_max),
        "reference_radiance_mean": float(reference_result.reference_radiance_mean),
        "source_term_min": float(reference_result.source_term_min),
        "source_term_max": float(reference_result.source_term_max),
        "source_term_mean": float(reference_result.source_term_mean),
        "direction_source": reference_result.direction_source,
        "direction_consistency": reference_result.direction_consistency,
        "path_length_path": _path_relative_to_project(path_length_path),
        "path_length_stats": path_length_stats,
        "reference_stats": reference_stats,
        "i_ref_path": _path_relative_to_project(i_ref_path),
        "source_dataset_dir": (
            _path_relative_to_project(source_dataset_dir) if source_dataset_dir is not None else None
        ),
        "source_dataset_metadata_path": (
            _path_relative_to_project(source_dataset_dir / "metadata.json")
            if source_dataset_dir is not None
            else None
        ),
        "source_dataset_active_array_role": (
            source_metadata.get("active_array_role") if source_metadata is not None else None
        ),
        "notes": [
            reference_config.notes,
            "Stage 2A.R reference uses the same ray set as the dataset but does not use the PINN inference path.",
            "Scope is restricted to pure absorption, known constant kappa, sigma_s = 0, and cold/vacuum inflow.",
            "ib_value and source_term_value are retained as compatibility aliases for the sampled means under the updated spatially varying temperature field.",
        ],
    }
    summary = {
        "reference_kind": metadata["reference_kind"],
        "stage_label": metadata["stage_label"],
        "reference_dir": metadata["reference_dir"],
        "source_ray_table": metadata["source_ray_table"],
        "reference_name": metadata["reference_name"],
        "reference_type": metadata["reference_type"],
        "case_name": metadata["case_name"],
        "preset_name": metadata["preset_name"],
        "number_of_rays": metadata["number_of_rays"],
        "wavelength_nm": metadata["wavelength_nm"],
        "radiance_mode": metadata["radiance_mode"],
        "num_steps": metadata["num_steps"],
        "kappa": metadata["kappa"],
        "sigma_s": metadata["sigma_s"],
        "boundary_type": metadata["boundary_type"],
        "geometry_name": metadata["geometry_name"],
        "ib_value": metadata["ib_value"],
        "source_term_value": metadata["source_term_value"],
        "temperature_min_k": metadata["temperature_min_k"],
        "temperature_max_k": metadata["temperature_max_k"],
        "temperature_mean_k": metadata["temperature_mean_k"],
        "reference_radiance_min": metadata["reference_radiance_min"],
        "reference_radiance_max": metadata["reference_radiance_max"],
        "reference_radiance_mean": metadata["reference_radiance_mean"],
        "source_term_min": metadata["source_term_min"],
        "source_term_max": metadata["source_term_max"],
        "source_term_mean": metadata["source_term_mean"],
        "direction_source": metadata["direction_source"],
        "direction_consistency": metadata["direction_consistency"],
        **path_length_stats,
        "I_ref_min": reference_stats["min"],
        "I_ref_max": reference_stats["max"],
        "I_ref_mean": reference_stats["mean"],
        "negative_prediction_count": reference_stats["negative_prediction_count"],
        "negative_prediction_fraction": reference_stats["negative_prediction_fraction"],
        "count_above_1": reference_stats["count_above_1"],
        "fraction_above_1": reference_stats["fraction_above_1"],
        "notes": metadata["notes"],
    }

    save_json(metadata, outdir / "reference_metadata.json")
    save_json(summary, outdir / "reference_summary.json")
    return summary


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    generate_reference_dataset(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
