"""Generate restricted Stage 1 first-pass observation datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Configs.camera_presets import get_camera_preset  # noqa: E402
    from Current.Configs.detector_presets import (  # noqa: E402
        DEFAULT_LOW_DETECTOR_PRESET,
        DETECTOR_PRESETS,
        get_detector_preset,
    )
    from Current.Configs.output_stability_presets import (  # noqa: E402
        OUTPUT_STABILITY_STRATEGY_NAMES,
        get_output_stability_preset,
    )
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.EquationModels.RadTrans3D_ThermalSingleBand import (  # noqa: E402
        RadTrans3D_ThermalSingleBandPhysics,
    )
    from Current.Models.ModelClassTorch2 import Pinns  # noqa: E402
    from Current.Observation.ccd_geometry import (  # noqa: E402
        CameraConfig,
        build_ccd_observation_set,
    )
    from Current.Observation.boundary_detector_geometry import (  # noqa: E402
        BoundaryDetectorConfig,
        build_boundary_detector_observation_set,
    )
    from Current.Observation.noise_models import add_multiplicative_gaussian_noise  # noqa: E402
    from Current.Observation.value_contracts import (  # noqa: E402
        SUPPORTED_CONTRACT_MODES,
        apply_value_contract,
        compute_array_stats,
        compute_pairwise_change_stats,
        compute_scale_ratio_summary,
        compute_sigmoid_bounded_candidate,
        ensure_contracted_companion,
    )
    from Current.Utils.infer_intensity_points import infer_intensity_points  # noqa: E402
    from Current.Utils.io_formats import (  # noqa: E402
        STAGE1C_OBSERVATION_FIELDS,
        load_ray_table_npz,
        load_json,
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
        DETECTOR_PRESETS,
        get_detector_preset,
    )
    from Current.Configs.output_stability_presets import (  # noqa: E402
        OUTPUT_STABILITY_STRATEGY_NAMES,
        get_output_stability_preset,
    )
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.EquationModels.RadTrans3D_ThermalSingleBand import (  # noqa: E402
        RadTrans3D_ThermalSingleBandPhysics,
    )
    from Current.Models.ModelClassTorch2 import Pinns  # noqa: E402
    from Current.Observation.ccd_geometry import (  # noqa: E402
        CameraConfig,
        build_ccd_observation_set,
    )
    from Current.Observation.boundary_detector_geometry import (  # noqa: E402
        BoundaryDetectorConfig,
        build_boundary_detector_observation_set,
    )
    from Current.Observation.noise_models import add_multiplicative_gaussian_noise  # noqa: E402
    from Current.Observation.value_contracts import (  # noqa: E402
        SUPPORTED_CONTRACT_MODES,
        apply_value_contract,
        compute_array_stats,
        compute_pairwise_change_stats,
        compute_scale_ratio_summary,
        compute_sigmoid_bounded_candidate,
        ensure_contracted_companion,
    )
    from Current.Utils.infer_intensity_points import infer_intensity_points  # noqa: E402
    from Current.Utils.io_formats import (  # noqa: E402
        STAGE1C_OBSERVATION_FIELDS,
        load_ray_table_npz,
        load_json,
        save_json,
        save_ray_table_npz,
    )
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402


DEFAULT_MODEL_RUN = (
    PROJECT_ROOT / "Results" / "Chapter5_Forward_SlightlyStronger" / "TH_A" / "smoke"
)
SUPPORTED_OBSERVATION_BACKENDS = ("camera_pinhole", "boundary_detector")
SUPPORTED_PRESETS = (
    "FP_LOW_INFO_4CAM_16x16",
    "FP_MID_INFO_8CAM_24x24",
    "FP_HIGH_INFO_12CAM_32x32",
    "GI_LOW_INFO_4CAM_16x16",
    "GI_MID_INFO_8CAM_24x24",
    "GI_HIGH_INFO_12CAM_32x32",
    "GI_BRIDGE_PILOT_2CAM_8x8",
)
SUPPORTED_DETECTOR_PRESETS = tuple(sorted(DETECTOR_PRESETS))
NOISE_KIND_NAME = "multiplicative_gaussian_scaled_by_2.576"
OUTPUT_MODES = ("normalized_firstpass", "scientific_bridge_firstpass")
SOURCE_ARRAY_CHOICES = ("auto", "raw", "contracted")
DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE = "contracted"


def _camera_configs_from_preset(preset) -> list[CameraConfig]:
    cameras: list[CameraConfig] = []
    for camera_id, (position, look_dir) in enumerate(
        zip(preset.camera_positions, preset.camera_look_dirs)
    ):
        cameras.append(
            CameraConfig(
                camera_id=camera_id,
                position=tuple(position),
                look_dir=tuple(look_dir),
                resolution_nx=preset.resolution_nx,
                resolution_ny=preset.resolution_ny,
                fov_deg=preset.fov_deg,
                notes=preset.notes,
            )
        )
    return cameras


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


def _network_properties(
    hidden_layers: int,
    neurons: int,
    activation: str,
    batch_size: int,
    output_transform: str = "identity",
    output_softplus_beta: float = 4.0,
    output_offset: float = 0.0,
) -> dict[str, object]:
    return {
        "hidden_layers": hidden_layers,
        "neurons": neurons,
        "residual_parameter": 0.1,
        "kernel_regularizer": 2,
        "regularization_parameter": 0.0,
        "batch_size": batch_size,
        "epochs": 1,
        "activation": activation,
        "output_transform": output_transform,
        "output_softplus_beta": float(output_softplus_beta),
        "output_offset": float(output_offset),
    }


def _path_relative_to_project(path_like) -> str:
    path = Path(path_like).resolve()
    project_root = PROJECT_ROOT.resolve()
    try:
        return path.relative_to(project_root).as_posix()
    except ValueError:
        return path.as_posix()


def _load_run_sidecars(run_dir: Path) -> dict[str, object]:
    metadata: dict[str, object] = {}
    for sidecar_name in (
        "artifact_manifest.json",
        "quality_summary.json",
        "physics_config.json",
        "training_info.json",
        "case_config.json",
    ):
        sidecar_path = run_dir / sidecar_name
        if sidecar_path.exists():
            metadata[sidecar_name.removesuffix(".json")] = load_json(sidecar_path)
    return metadata


def _build_model_from_state_dict(
    model_path: Path,
    device: torch.device,
    loaded_state_dict: dict[str, torch.Tensor] | None = None,
):
    run_dir = model_path.parent
    quality_summary_path = run_dir / "quality_summary.json"
    if not quality_summary_path.exists():
        raise FileNotFoundError(
            f"quality_summary.json is required to rebuild a state_dict model: {quality_summary_path}"
        )
    quality_summary = load_json(quality_summary_path)
    resolved_runtime = quality_summary.get("resolved_runtime", {})
    hidden_layers = int(resolved_runtime.get("hidden_layers", quality_summary["hidden_layers"]))
    neurons = int(resolved_runtime.get("neurons", quality_summary["neurons"]))
    activation = str(resolved_runtime.get("activation", quality_summary["activation"]))
    batch_size = int(resolved_runtime.get("n_coll", 1)) + int(
        resolved_runtime.get("n_boundary", 0)
    )
    model = Pinns(
        5,
        1,
        _network_properties(
            hidden_layers=hidden_layers,
            neurons=neurons,
            activation=activation,
            batch_size=max(1, batch_size),
            output_transform=str(resolved_runtime.get("output_transform", "identity")),
            output_softplus_beta=float(
                resolved_runtime.get("output_softplus_beta", 4.0)
            ),
            output_offset=float(resolved_runtime.get("output_offset", 0.0)),
        ),
    )
    state_dict = (
        loaded_state_dict
        if loaded_state_dict is not None
        else torch.load(model_path, map_location=device, weights_only=False)
    )
    if not isinstance(state_dict, dict):
        raise TypeError(f"State-dict artifact did not load as a dict: {model_path}")
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def _load_model(model_path: Path, device: torch.device):
    loaded = torch.load(model_path, map_location=device, weights_only=False)
    if hasattr(loaded, "eval"):
        model = loaded.to(device)
        model.eval()
        return model, "full_module"
    if isinstance(loaded, dict):
        model = _build_model_from_state_dict(
            model_path, device=device, loaded_state_dict=loaded
        )
        return model, "state_dict"
    raise TypeError(f"Unsupported model artifact type for {model_path}")


def _resolve_model_artifact(
    model_path_arg: str | Path, *, load_preference: str = "state_dict"
) -> tuple[Path, str]:
    model_path = Path(model_path_arg)
    if model_path.is_file():
        return model_path, model_path.stem
    if not model_path.is_dir():
        return model_path, model_path.stem

    candidates: list[tuple[Path, str]] = []
    if load_preference == "state_dict":
        candidates.append((model_path / "model_state_dict.pt", "model_state_dict"))
    manifest_path = model_path / "artifact_manifest.json"
    if manifest_path.exists():
        manifest = load_json(manifest_path)
        latest_name = manifest.get("model_latest")
        if latest_name:
            candidates.append((model_path / latest_name, Path(latest_name).stem))
    candidates.extend(
        [
            (model_path / "model_final.pt", "model_final"),
            (model_path / "model_state_dict.pt", "model_state_dict"),
            (model_path / "model_init.pt", "model_init"),
        ]
    )
    seen: set[Path] = set()
    for candidate, role in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.exists():
            return candidate, role
    return model_path, model_path.stem


def _physics_for_bridge(case_config, wavelength_nm: float) -> RadTrans3D_ThermalSingleBandPhysics:
    return RadTrans3D_ThermalSingleBandPhysics(
        kappa_lambda_default=case_config.kappa_default,
        sigma_s_lambda_default=case_config.sigma_s_default,
        g_default=case_config.g_default,
        wavelength_nm=float(wavelength_nm),
        temperature_default_k=case_config.temperature_default_k,
        n_theta=8,
        n_phi=16,
        radiance_mode="scientific",
    )


def _scientific_bridge_scale(case_config, wavelength_nm: float) -> float:
    physics = _physics_for_bridge(case_config, wavelength_nm)
    scale = physics.blackbody_radiance_lambda(
        case_config.temperature_default_k,
        wavelength_nm=wavelength_nm,
        unit_mode="scientific",
    )
    return float(torch.clamp(scale, min=1.0e-12).item())


def _select_source_array(
    *,
    selection_mode: str,
    contract_result: dict[str, object],
) -> tuple[np.ndarray, str]:
    if selection_mode not in SOURCE_ARRAY_CHOICES:
        valid = ", ".join(SOURCE_ARRAY_CHOICES)
        raise ValueError(f"Unsupported source array mode '{selection_mode}'. Valid values: {valid}")
    contracted_available = bool(contract_result["whether_contracted_array_was_generated"])
    if selection_mode == "raw":
        return np.asarray(contract_result["raw_values"], dtype=np.float64), "raw"
    if selection_mode == "contracted":
        if not contracted_available:
            raise ValueError("source_intensity_array='contracted' requires a generated contracted array.")
        return np.asarray(contract_result["contracted_values"], dtype=np.float64), "contracted"
    if contracted_available:
        return np.asarray(contract_result["contracted_values"], dtype=np.float64), "contracted"
    return np.asarray(contract_result["raw_values"], dtype=np.float64), "raw"


def _resolve_output_stability_strategy(strategy_name: str | None):
    if not strategy_name:
        return None
    return get_output_stability_preset(str(strategy_name))


def _stats_to_summary_fields(prefix: str, stats: dict[str, float | int] | None) -> dict[str, object]:
    if stats is None:
        return {}
    return {
        f"{prefix}_min": stats["min"],
        f"{prefix}_max": stats["max"],
        f"{prefix}_mean": stats["mean"],
        f"{prefix}_negative_prediction_count": stats["negative_prediction_count"],
        f"{prefix}_negative_prediction_fraction": stats["negative_prediction_fraction"],
        f"{prefix}_count_above_1": stats["count_above_1"],
        f"{prefix}_fraction_above_1": stats["fraction_above_1"],
    }


def _flatten_comparison_fields(prefix: str, stats: dict[str, object] | None) -> dict[str, object]:
    if stats is None:
        return {}
    return {
        f"{prefix}_mean_abs_diff": stats["mean_abs_diff"],
        f"{prefix}_max_abs_diff": stats["max_abs_diff"],
        f"{prefix}_relative_l2": stats["relative_l2"],
        f"{prefix}_fraction_changed": stats["fraction_changed"],
        f"{prefix}_number_of_changed_points": stats["number_of_changed_points"],
    }


def _flatten_scale_ratio_fields(prefix: str, stats: dict[str, object] | None) -> dict[str, object]:
    if stats is None:
        return {}
    return {
        f"{prefix}_scale_ratio_min": stats["scale_ratio_min"],
        f"{prefix}_scale_ratio_max": stats["scale_ratio_max"],
        f"{prefix}_scale_ratio_mean": stats["scale_ratio_mean"],
        f"{prefix}_scale_ratio_median": stats["scale_ratio_median"],
        f"{prefix}_scale_ratio_finite_fraction": stats["scale_ratio_finite_fraction"],
        f"{prefix}_scale_ratio_finite_count": stats["scale_ratio_finite_count"],
        f"{prefix}_extreme_amplification_threshold": stats["extreme_amplification_threshold"],
        f"{prefix}_extreme_amplification_present": stats["extreme_amplification_present"],
    }


def _build_observation_from_loaded_ray_table(ray_table: dict[str, np.ndarray]) -> dict[str, object]:
    """Rebuild query-ready observation fields from a saved measurement-major ray table."""
    query_coords = np.column_stack(
        [
            np.asarray(ray_table["rb_x"], dtype=np.float64),
            np.asarray(ray_table["rb_y"], dtype=np.float64),
            np.asarray(ray_table["rb_z"], dtype=np.float64),
            np.asarray(ray_table["theta"], dtype=np.float64),
            np.asarray(ray_table["phi"], dtype=np.float64),
        ]
    )
    observation = dict(ray_table)
    observation["query_coords"] = np.asarray(query_coords, dtype=np.float64)
    return observation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a restricted Stage 1 first-pass observation dataset using a "
            "measurement-major ray table and the stronger trained Chapter 5 forward model."
        )
    )
    parser.add_argument(
        "--observation-backend",
        choices=SUPPORTED_OBSERVATION_BACKENDS,
        default="boundary_detector",
        help=(
            "Observation organization backend. The default mainline now uses "
            "'boundary_detector' (MATLAB-inspired boundary detector points plus "
            "multi-direction grids). 'camera_pinhole' remains available for "
            "legacy external camera pixel-ray experiments."
        ),
    )
    parser.add_argument("--camera-preset", default="GI_LOW_INFO_4CAM_16x16")
    parser.add_argument(
        "--detector-preset",
        default=DEFAULT_LOW_DETECTOR_PRESET,
    )
    parser.add_argument("--case", default="TH_A_PureAbsorption")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_RUN))
    parser.add_argument(
        "--model-load-preference",
        choices=("state_dict", "full_module"),
        default="state_dict",
    )
    parser.add_argument(
        "--output-mode",
        choices=OUTPUT_MODES,
        default="normalized_firstpass",
    )
    parser.add_argument(
        "--contract-mode",
        choices=SUPPORTED_CONTRACT_MODES,
        default="report_only",
    )
    parser.add_argument(
        "--source-intensity-array",
        choices=SOURCE_ARRAY_CHOICES,
        default="auto",
    )
    parser.add_argument(
        "--output-stability-strategy",
        choices=OUTPUT_STABILITY_STRATEGY_NAMES,
        default=None,
        help=(
            "Optional Stage 1E protocol-level export strategy. When provided, "
            "it overrides contract/source-array selection for the active "
            "dataset array while keeping raw output archived."
        ),
    )
    parser.add_argument(
        "--noise-source-array",
        choices=SOURCE_ARRAY_CHOICES,
        default=DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE,
        help=(
            "Optional explicit source-array selection for I_mea_firstpass generation. "
            f"The default is '{DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE}'. "
            "'auto' reuses the active dataset array semantics; 'raw' and "
            "'contracted' decouple the noise source from I_exa.npy for "
            "review-facing sensitivity studies."
        ),
    )
    parser.add_argument("--outdir", default=None)
    parser.add_argument(
        "--reuse-ray-table",
        default=None,
        help=(
            "Optional existing ray_table.npz path. When provided, the dataset "
            "generator reuses that exact observation-ray set instead of "
            "rebuilding rays from the camera preset."
        ),
    )
    parser.add_argument(
        "--ray-table-only",
        action="store_true",
        help=(
            "Generate only the observation ray_table and minimal metadata. "
            "This is useful before independent exact-reference generation, "
            "where no trained forward PINN checkpoint is needed."
        ),
    )
    parser.add_argument("--allow-firstpass-noise", action="store_true")
    parser.add_argument("--noise-level", type=float, default=0.01)
    parser.add_argument("--sigma-percent", type=float, default=None)
    parser.add_argument("--noise-seed", type=int, default=123)
    return parser


def generate_dataset(args: argparse.Namespace) -> dict[str, object]:
    output_mode = str(getattr(args, "output_mode", "normalized_firstpass"))
    contract_mode = str(getattr(args, "contract_mode", "report_only"))
    source_intensity_array = str(getattr(args, "source_intensity_array", "auto"))
    output_stability_strategy_name = getattr(args, "output_stability_strategy", None)
    output_stability_strategy = _resolve_output_stability_strategy(
        None if output_stability_strategy_name in (None, "", "none") else output_stability_strategy_name
    )
    noise_source_array_mode = str(
        getattr(args, "noise_source_array", DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE)
    )
    allow_firstpass_noise = bool(getattr(args, "allow_firstpass_noise", False))
    noise_seed = int(getattr(args, "noise_seed", 123))
    sigma_percent = getattr(args, "sigma_percent", None)
    noise_level_arg = float(getattr(args, "noise_level", 0.01))

    if output_stability_strategy is not None:
        if output_mode != "normalized_firstpass":
            raise NotImplementedError(
                "Output stability strategies are restricted to normalized_firstpass datasets."
            )
        contract_mode = str(output_stability_strategy.contract_mode)
        source_intensity_array = str(output_stability_strategy.source_intensity_array)

    observation_backend = str(
        getattr(args, "observation_backend", "camera_pinhole")
    )
    if observation_backend == "camera_pinhole":
        preset = get_camera_preset(args.camera_preset)
        if preset.preset_name not in SUPPORTED_PRESETS:
            supported = ", ".join(SUPPORTED_PRESETS)
            raise NotImplementedError(
                f"Restricted Stage 1 currently supports only these camera presets: {supported}"
            )
        preset_name = preset.preset_name
        preset_dict = preset.to_dict()
        stage_scope = preset.stage_scope
        information_tier = preset.information_tier
        geometry_family = preset.geometry_family
        surface_coverage_policy = preset.surface_coverage_policy
        wavelength_nm = float(preset.wavelength_nm)
        resolution = [int(preset.resolution_nx), int(preset.resolution_ny)]
        number_of_sensors = int(preset.n_cameras)
        sensor_kind = "camera"
        default_outdir = (
            get_artifacts_dir() / "CCD_Synthetic" / args.case / preset_name
            if output_mode == "normalized_firstpass"
            else get_artifacts_dir()
            / "CCD_Synthetic"
            / args.case
            / f"{preset_name}_scientific"
        )
    elif observation_backend == "boundary_detector":
        preset = get_detector_preset(args.detector_preset)
        if output_mode == "scientific_bridge_firstpass":
            raise NotImplementedError(
                "The scientific bridge pilot is not wired into boundary-detector mode."
            )
        preset_name = preset.preset_name
        preset_dict = preset.to_dict()
        stage_scope = preset.stage_scope
        information_tier = preset.information_tier
        geometry_family = preset.geometry_family
        surface_coverage_policy = preset.detector_layout_note
        wavelength_nm = float(preset.wavelength_nm)
        resolution = [int(preset.directions_nx), int(preset.directions_ny)]
        number_of_sensors = int(preset.n_detectors)
        sensor_kind = "boundary_detector"
        default_outdir = get_artifacts_dir() / "CCD_Synthetic" / args.case / preset_name
    else:
        raise ValueError(f"Unsupported observation backend: {observation_backend}")
    case = get_thermal_case(args.case)
    is_scattering_case = abs(float(case.sigma_s_default)) > 1.0e-12
    if is_scattering_case and output_mode == "scientific_bridge_firstpass":
        raise NotImplementedError(
            "The scientific bridge first-pass export is pure-absorption-only; "
            "use normalized_firstpass for scattering forward-PINN measurements."
        )
    if (
        is_scattering_case
        and not bool(getattr(args, "ray_table_only", False))
        and str(getattr(args, "model_path", "")) == str(DEFAULT_MODEL_RUN)
    ):
        raise ValueError(
            "Scattering dataset generation requires an explicit --model-path "
            "pointing to a trained scattering forward PINN run or checkpoint."
        )
    if (
        observation_backend == "camera_pinhole"
        and output_mode == "scientific_bridge_firstpass"
        and preset_name != "GI_BRIDGE_PILOT_2CAM_8x8"
    ):
        raise NotImplementedError(
            "The scientific bridge pilot is restricted to GI_BRIDGE_PILOT_2CAM_8x8."
        )
    if output_mode == "scientific_bridge_firstpass" and allow_firstpass_noise:
        raise NotImplementedError(
            "The scientific bridge pilot stays noise-free in Stage 1D.A."
        )
    outdir = Path(args.outdir) if args.outdir is not None else default_outdir
    outdir = ensure_dir(outdir)

    reuse_ray_table_path = getattr(args, "reuse_ray_table", None)
    reused_existing_ray_table = reuse_ray_table_path not in (None, "", "none")
    source_ray_table_for_reuse = None
    if reused_existing_ray_table:
        source_ray_table_for_reuse = Path(str(reuse_ray_table_path))
        if not source_ray_table_for_reuse.exists():
            raise FileNotFoundError(
                f"Requested reuse ray table does not exist: {source_ray_table_for_reuse}"
            )
        loaded_ray_table = load_ray_table_npz(source_ray_table_for_reuse)
        for required_field in STAGE1C_OBSERVATION_FIELDS:
            if required_field not in loaded_ray_table:
                raise KeyError(
                    f"Reused ray table is missing required field '{required_field}'."
                )
        loaded_preset_names = loaded_ray_table.get("preset_name")
        if loaded_preset_names is not None and loaded_preset_names.size > 0:
            loaded_preset_name = str(loaded_preset_names.reshape(-1)[0])
            if loaded_preset_name and loaded_preset_name != preset_name:
                raise ValueError(
                    f"Reused ray table preset '{loaded_preset_name}' does not match "
                    f"requested preset '{preset_name}'."
                )
        loaded_case_names = loaded_ray_table.get("case_name")
        if loaded_case_names is not None and loaded_case_names.size > 0:
            loaded_case_name = str(loaded_case_names.reshape(-1)[0])
            if loaded_case_name and loaded_case_name != case.name:
                raise ValueError(
                    f"Reused ray table case '{loaded_case_name}' does not match "
                    f"requested case '{case.name}'."
                )
        observation = _build_observation_from_loaded_ray_table(loaded_ray_table)
    else:
        if observation_backend == "camera_pinhole":
            observation = build_ccd_observation_set(
                _camera_configs_from_preset(preset),
                wavelength_nm=wavelength_nm,
                preset_name=preset_name,
                case_name=case.name,
            )
        else:
            observation = build_boundary_detector_observation_set(
                _detector_configs_from_preset(preset),
                wavelength_nm=wavelength_nm,
                preset_name=preset_name,
                case_name=case.name,
            )
    ray_table_path = save_ray_table_npz(
        outdir / "ray_table.npz",
        required_fields=STAGE1C_OBSERVATION_FIELDS,
        camera_id=observation["camera_id"],
        pixel_id=observation["pixel_id"],
        ray_id=observation["ray_id"],
        rb_x=observation["rb_x"],
        rb_y=observation["rb_y"],
        rb_z=observation["rb_z"],
        theta=observation["theta"],
        phi=observation["phi"],
        dir_x=observation["dir_x"],
        dir_y=observation["dir_y"],
        dir_z=observation["dir_z"],
        wavelength_nm=observation["wavelength_nm"],
        preset_name=observation["preset_name"],
        case_name=observation["case_name"],
        normal_x=observation["normal_x"],
        normal_y=observation["normal_y"],
        normal_z=observation["normal_z"],
        surface_id=observation["surface_id"],
        detector_id=observation.get("detector_id", observation["camera_id"]),
        direction_id=observation.get("direction_id", observation["pixel_id"]),
        direction_u=observation.get(
            "direction_u",
            np.full(observation["ray_id"].shape, np.nan, dtype=np.float64),
        ),
        direction_v=observation.get(
            "direction_v",
            np.full(observation["ray_id"].shape, np.nan, dtype=np.float64),
        ),
        observation_mode=observation.get(
            "observation_mode",
            np.full(observation["ray_id"].shape, observation_backend, dtype="<U32"),
        ),
    )

    if bool(getattr(args, "ray_table_only", False)):
        metadata = {
            "dataset_kind": "boundary_detector_ray_table_only"
            if observation_backend == "boundary_detector"
            else "camera_pinhole_ray_table_only",
            "observation_backend": observation_backend,
            "observation_contract": (
                "matrix-inspired organization, row-major observation contract"
                if observation_backend == "camera_pinhole"
                else "boundary detector points plus multi-direction sampling; one detector-direction pair per row"
            ),
            "dataset_dir": _path_relative_to_project(outdir),
            "case_name": case.name,
            "case_config": case.to_dict(),
            "preset_name": preset_name,
            "camera_preset": (preset_dict if observation_backend == "camera_pinhole" else None),
            "detector_preset": (preset_dict if observation_backend == "boundary_detector" else None),
            "stage_scope": stage_scope,
            "information_tier": information_tier,
            "geometry_family": geometry_family,
            "surface_coverage_policy": surface_coverage_policy,
            "wavelength_nm": wavelength_nm,
            "number_of_rays": int(observation["query_coords"].shape[0]),
            "number_of_cameras": (number_of_sensors if sensor_kind == "camera" else None),
            "number_of_detectors": (number_of_sensors if sensor_kind == "boundary_detector" else None),
            "sensor_kind": sensor_kind,
            "resolution": resolution,
            "ray_table_path": _path_relative_to_project(ray_table_path),
            "notes": [
                "Ray-table-only export: no forward PINN model was loaded and no intensity array was generated.",
                (
                    "For pure absorption, use Current.Evaluation.generate_forward_reference_dataset "
                    "to build exact I_ref on this ray table."
                    if not is_scattering_case
                    else "For scattering, train/load a scattering forward PINN and rerun this script without --ray-table-only to export I_exa.npy synthetic measurements."
                ),
            ],
        }
        dataset_summary = {
            "dataset_kind": metadata["dataset_kind"],
            "observation_backend": metadata["observation_backend"],
            "case_name": metadata["case_name"],
            "preset_name": metadata["preset_name"],
            "number_of_rays": metadata["number_of_rays"],
            "number_of_cameras": metadata["number_of_cameras"],
            "number_of_detectors": metadata["number_of_detectors"],
            "sensor_kind": metadata["sensor_kind"],
            "resolution": metadata["resolution"],
            "ray_table_path": metadata["ray_table_path"],
            "notes": metadata["notes"],
        }
        save_json(metadata, outdir / "metadata.json")
        save_json(dataset_summary, outdir / "dataset_summary.json")
        return {
            "metadata": metadata,
            "dataset_summary": dataset_summary,
            "outdir": str(outdir),
        }

    model_path_arg = Path(args.model_path)
    model_artifact_path, artifact_role = _resolve_model_artifact(
        model_path_arg,
        load_preference=str(args.model_load_preference),
    )
    if not model_artifact_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_artifact_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_artifact_type = _load_model(model_artifact_path, device)
    normalized_raw = infer_intensity_points(
        model,
        observation["query_coords"],
        device=device,
        batch_size=4096,
    )

    contract_result = apply_value_contract(
        normalized_raw,
        contract_mode=contract_mode,
        contract_min=0.0,
        contract_max=1.0,
    )
    contracted_companion_required = source_intensity_array == "contracted" or (
        allow_firstpass_noise and noise_source_array_mode == "contracted"
    )
    if contracted_companion_required and not bool(
        contract_result["whether_contracted_array_was_generated"]
    ):
        contract_result = ensure_contracted_companion(
            contract_result,
            reason="default_firstpass_noise_source_role_contracted",
        )
    raw_values = np.asarray(contract_result["raw_values"], dtype=np.float64)
    raw_stats = contract_result["raw_stats"]
    contracted_stats = contract_result["contracted_stats"]
    contracted_values = (
        np.asarray(contract_result["contracted_values"], dtype=np.float64)
        if contract_result["whether_contracted_array_was_generated"]
        else None
    )
    contracted_vs_raw_comparison = (
        compute_pairwise_change_stats(contracted_values, raw_values)
        if contracted_values is not None
        else None
    )

    i_exa_raw_path = outdir / "I_exa_raw.npy"
    np.save(i_exa_raw_path, raw_values)

    i_exa_contracted_path = outdir / "I_exa_contracted.npy"
    if contract_result["whether_contracted_array_was_generated"]:
        np.save(i_exa_contracted_path, contracted_values)
    elif i_exa_contracted_path.exists():
        i_exa_contracted_path.unlink()

    extra_candidate_array = None
    extra_candidate_array_role = None
    extra_candidate_array_stats = None
    extra_candidate_vs_raw_comparison = None
    extra_candidate_temperature = None
    extra_candidate_path = None
    if (
        output_stability_strategy is not None
        and output_stability_strategy.extra_candidate_array_role is not None
        and output_stability_strategy.extra_candidate_filename is not None
    ):
        extra_candidate_array_role = str(output_stability_strategy.extra_candidate_array_role)
        extra_candidate_temperature = float(
            output_stability_strategy.extra_candidate_temperature or 0.20
        )
        extra_candidate_path = outdir / str(output_stability_strategy.extra_candidate_filename)
        if extra_candidate_array_role == "sigmoid_bounded":
            extra_candidate_array = compute_sigmoid_bounded_candidate(
                raw_values,
                temperature=extra_candidate_temperature,
                contract_min=0.0,
                contract_max=1.0,
            )
        else:
            raise ValueError(
                f"Unsupported extra candidate array role: {extra_candidate_array_role}"
            )
        extra_candidate_array = np.asarray(extra_candidate_array, dtype=np.float64)
        extra_candidate_array_stats = compute_array_stats(extra_candidate_array)
        extra_candidate_vs_raw_comparison = compute_pairwise_change_stats(
            extra_candidate_array,
            raw_values,
        )
        np.save(extra_candidate_path, extra_candidate_array)
    else:
        default_extra_candidate_path = outdir / "I_exa_sigmoid_bounded.npy"
        if default_extra_candidate_path.exists():
            default_extra_candidate_path.unlink()

    normalized_source_array, normalized_source_name = _select_source_array(
        selection_mode=source_intensity_array,
        contract_result=contract_result,
    )
    normalized_source_stats = compute_array_stats(normalized_source_array)
    if normalized_source_name == "raw":
        normalized_source_path = i_exa_raw_path
    elif normalized_source_name == "contracted":
        normalized_source_path = i_exa_contracted_path
    else:
        raise ValueError(f"Unexpected normalized source array name: {normalized_source_name}")

    noise_applied = allow_firstpass_noise
    noise_level = float(sigma_percent) if sigma_percent is not None else noise_level_arg
    noise_kind = NOISE_KIND_NAME if noise_applied else None
    i_mea_firstpass_path = outdir / "I_mea_firstpass.npy"
    i_mea_firstpass_stats = None
    noise_vs_source_comparison = None
    noise_source_array_stats = None

    bridge_scale = None
    scientific_bridge_stats = None
    bridge_vs_normalized_source_comparison = None
    bridge_scale_ratio_summary = None
    scientific_bridge_source_path = outdir / "I_exa_normalized_source.npy"
    active_array = np.asarray(normalized_source_array, dtype=np.float64)
    active_array_name = normalized_source_name
    if output_stability_strategy is not None and output_mode == "normalized_firstpass":
        if output_stability_strategy.active_array_role == "sigmoid_bounded":
            if extra_candidate_array is None:
                raise ValueError(
                    "The selected output stability strategy requires an extra candidate array."
                )
            active_array = np.asarray(extra_candidate_array, dtype=np.float64)
            active_array_name = str(extra_candidate_array_role)
        elif output_stability_strategy.active_array_role in {"raw", "contracted"}:
            active_array = np.asarray(normalized_source_array, dtype=np.float64)
            active_array_name = normalized_source_name
        else:
            raise ValueError(
                f"Unsupported output stability active array role: {output_stability_strategy.active_array_role}"
            )
    if output_mode == "scientific_bridge_firstpass":
        bridge_scale = _scientific_bridge_scale(case, wavelength_nm)
        np.save(scientific_bridge_source_path, normalized_source_array)
        active_array = np.asarray(normalized_source_array, dtype=np.float64) * float(bridge_scale)
        active_array_name = "scientific_bridge"
        scientific_bridge_stats = compute_array_stats(active_array)
    elif scientific_bridge_source_path.exists():
        scientific_bridge_source_path.unlink()

    i_exa_path = outdir / "I_exa.npy"
    np.save(i_exa_path, np.asarray(active_array, dtype=np.float64))
    active_stats = compute_array_stats(active_array)
    active_vs_raw_comparison = compute_pairwise_change_stats(active_array, raw_values)

    noise_source_array = np.asarray(active_array, dtype=np.float64)
    noise_source_array_name = active_array_name
    if active_array_name == "raw":
        noise_source_path = i_exa_raw_path
    elif active_array_name == "contracted":
        noise_source_path = i_exa_contracted_path
    elif active_array_name == "sigmoid_bounded":
        if extra_candidate_path is None:
            raise ValueError("sigmoid_bounded active array requires a saved extra candidate path.")
        noise_source_path = extra_candidate_path
    elif active_array_name == "scientific_bridge":
        noise_source_path = i_exa_path
    else:
        raise ValueError(f"Unexpected active array role for noise path resolution: {active_array_name}")
    if noise_applied:
        if noise_source_array_mode != "auto":
            noise_source_array, noise_source_array_name = _select_source_array(
                selection_mode=noise_source_array_mode,
                contract_result=contract_result,
            )
            if noise_source_array_name == "raw":
                noise_source_path = i_exa_raw_path
            elif noise_source_array_name == "contracted":
                noise_source_path = i_exa_contracted_path
            else:
                raise ValueError(
                    f"Unexpected explicit noise source array role: {noise_source_array_name}"
                )
        noise_source_array = np.asarray(noise_source_array, dtype=np.float64)
        noise_source_array_stats = compute_array_stats(noise_source_array)
        rng = np.random.default_rng(noise_seed)
        i_mea_firstpass = add_multiplicative_gaussian_noise(
            noise_source_array,
            sigma_percent=noise_level,
            rng=rng,
        )
        np.save(i_mea_firstpass_path, i_mea_firstpass)
        i_mea_firstpass_stats = compute_array_stats(i_mea_firstpass)
        noise_vs_source_comparison = compute_pairwise_change_stats(
            i_mea_firstpass,
            noise_source_array,
        )
    elif i_mea_firstpass_path.exists():
        i_mea_firstpass_path.unlink()

    if output_mode == "scientific_bridge_firstpass":
        bridge_vs_normalized_source_comparison = compute_pairwise_change_stats(
            active_array,
            normalized_source_array,
        )
        bridge_scale_ratio_summary = compute_scale_ratio_summary(
            active_array,
            normalized_source_array,
        )

    model_run_dir = model_path_arg if model_path_arg.is_dir() else model_artifact_path.parent
    run_sidecars = _load_run_sidecars(model_run_dir) if model_run_dir.is_dir() else {}

    notes = [
        "Restricted Stage 1D.A dataset generated from the stronger-than-smoke forward artifact.",
        "Raw normalized outputs are preserved explicitly; bounded processing never silently overwrites them.",
        (
            "The observation set is row-major and matrix-inspired."
            if observation_backend == "camera_pinhole"
            else "The observation set follows a detector-point plus multi-direction grid organization and is intended for a doctoral-style response-matrix route."
        ),
    ]
    if output_stability_strategy is not None:
        notes.append(
            f"Stage 1E output stability strategy: {output_stability_strategy.strategy_name}."
        )
    if geometry_family.startswith("gi_"):
        notes.append("This preset belongs to a geometry-isolated family or bridge pilot.")
    elif observation_backend == "boundary_detector":
        notes.append(
            "This preset adapts the MATLAB detector-point logic and the thesis-facing 12-CCD parameter intent into a first 3D boundary-detector scaffold."
        )
    else:
        notes.append("This preset belongs to the original Stage 1C.B mixed-geometry family.")
    if noise_applied:
        notes.append(
            "I_mea_firstpass is a first-pass observation perturbation only, not thesis-grade measurement emulation."
        )
        if noise_source_array_name != active_array_name:
            notes.append(
                "This noise branch explicitly decouples the perturbation source array from the active I_exa array for review-facing sensitivity comparison."
            )
    if output_mode == "scientific_bridge_firstpass":
        notes.append(
            "Scientific bridge values are produced by multiplying the selected normalized source array by the reference blackbody radiance at the case default temperature. This is bridge preparation only."
        )

    metadata = {
        "dataset_kind": (
            "stage1d_a_scientific_bridge_pilot"
            if output_mode == "scientific_bridge_firstpass"
            else (
                "stage1e_output_stability_dataset"
                if output_stability_strategy is not None
                else "stage1d_a_restricted_firstpass_i_exa"
            )
        ),
        "output_mode": output_mode,
        "output_stability_strategy": (
            output_stability_strategy.strategy_name
            if output_stability_strategy is not None
            else None
        ),
        "output_stability_strategy_config": (
            output_stability_strategy.to_dict()
            if output_stability_strategy is not None
            else None
        ),
        "observation_backend": observation_backend,
        "observation_contract": (
            "matrix-inspired organization, row-major observation contract"
            if observation_backend == "camera_pinhole"
            else "boundary detector points plus multi-direction sampling; one detector-direction pair per row"
        ),
        "dataset_dir": _path_relative_to_project(outdir),
        "source_model_artifact": _path_relative_to_project(model_artifact_path),
        "source_model_artifact_type": model_artifact_type,
        "source_model_artifact_role": artifact_role,
        "source_model_run_dir": _path_relative_to_project(model_run_dir),
        "source_model_artifact_local_abs": str(model_artifact_path.resolve()),
        "case_name": case.name,
        "case_config": case.to_dict(),
        "preset_name": preset_name,
        "camera_preset": (preset_dict if observation_backend == "camera_pinhole" else None),
        "detector_preset": (preset_dict if observation_backend == "boundary_detector" else None),
        "stage_scope": stage_scope,
        "information_tier": information_tier,
        "geometry_family": geometry_family,
        "surface_coverage_policy": surface_coverage_policy,
        "wavelength_nm": wavelength_nm,
        "radiance_mode": (
            "scientific_bridge_firstpass"
            if output_mode == "scientific_bridge_firstpass"
            else "normalized"
        ),
        "number_of_rays": int(observation["query_coords"].shape[0]),
        "number_of_cameras": (number_of_sensors if sensor_kind == "camera" else None),
        "number_of_detectors": (number_of_sensors if sensor_kind == "boundary_detector" else None),
        "sensor_kind": sensor_kind,
        "resolution": resolution,
        "reused_existing_ray_table": bool(reused_existing_ray_table),
        "source_ray_table_for_reuse": (
            _path_relative_to_project(source_ray_table_for_reuse)
            if source_ray_table_for_reuse is not None
            else None
        ),
        "reference_ready_export_note": (
            "ray_table can be reused directly for Stage 2A independent forward-reference comparison"
        ),
        "ray_table_path": _path_relative_to_project(ray_table_path),
        "i_exa_path": _path_relative_to_project(i_exa_path),
        "I_exa_path": _path_relative_to_project(i_exa_path),
        "active_array_path": _path_relative_to_project(i_exa_path),
        "i_exa_raw_path": _path_relative_to_project(i_exa_raw_path),
        "contract_mode": contract_mode,
        "contract_min": 0.0,
        "contract_max": 1.0,
        "whether_contracted_array_was_generated": bool(
            contract_result["whether_contracted_array_was_generated"]
        ),
        "i_exa_contracted_path": (
            _path_relative_to_project(i_exa_contracted_path)
            if contract_result["whether_contracted_array_was_generated"]
            else None
        ),
        "source_intensity_array": active_array_name,
        "active_array_role": active_array_name,
        "selected_normalized_source_array": normalized_source_name,
        "selected_normalized_source_path": _path_relative_to_project(normalized_source_path),
        "active_array_stats": active_stats,
        "active_vs_raw_comparison": active_vs_raw_comparison,
        "whether_active_array_differs_from_raw": bool(
            active_vs_raw_comparison["number_of_changed_points"] > 0
        ),
        "number_of_modified_points": int(active_vs_raw_comparison["number_of_changed_points"]),
        "raw_array_stats": raw_stats,
        "contracted_array_stats": contracted_stats,
        "normalized_source_stats": normalized_source_stats,
        "extra_candidate_array_role": extra_candidate_array_role,
        "extra_candidate_array_path": (
            _path_relative_to_project(extra_candidate_path)
            if extra_candidate_path is not None
            else None
        ),
        "extra_candidate_array_stats": extra_candidate_array_stats,
        "extra_candidate_vs_raw_comparison": extra_candidate_vs_raw_comparison,
        "extra_candidate_temperature": extra_candidate_temperature,
        "whether_noise_was_applied": noise_applied,
        "noise_kind": noise_kind,
        "noise_level": (float(noise_level) if noise_applied else None),
        "default_firstpass_noise_source_role": DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE,
        "noise_source_array_requested": (
            noise_source_array_mode if noise_applied else None
        ),
        "i_mea_firstpass_path": (
            _path_relative_to_project(i_mea_firstpass_path) if noise_applied else None
        ),
        "source_intensity_array_for_noise": (
            noise_source_array_name if noise_applied else None
        ),
        "source_array_role_for_noise": (
            noise_source_array_name if noise_applied else None
        ),
        "source_intensity_array_for_noise_path": (
            _path_relative_to_project(noise_source_path) if noise_applied else None
        ),
        "noise_source_array_stats": noise_source_array_stats,
        "raw_stats": raw_stats,
        "contracted_stats": contracted_stats,
        "contracted_array_generation_reason": contract_result[
            "contracted_array_generation_reason"
        ],
        "raw_count_below_contract": contract_result["raw_count_below_contract"],
        "raw_count_above_contract": contract_result["raw_count_above_contract"],
        "raw_count_outside_contract": contract_result["raw_count_outside_contract"],
        "raw_fraction_outside_contract": contract_result["raw_fraction_outside_contract"],
        "count_outside_contract_after_processing": contract_result[
            "count_outside_contract_after_processing"
        ],
        "fraction_outside_contract_after_processing": contract_result[
            "fraction_outside_contract_after_processing"
        ],
        "contract_delta_linf": contract_result["contract_delta_linf"],
        "contract_delta_mean_abs": contract_result["contract_delta_mean_abs"],
        "contracted_vs_raw_comparison": contracted_vs_raw_comparison,
        "I_mea_firstpass_stats": i_mea_firstpass_stats,
        "noise_vs_source_comparison": noise_vs_source_comparison,
        "scientific_bridge_scale": bridge_scale,
        "scientific_bridge_source_path": (
            _path_relative_to_project(scientific_bridge_source_path)
            if output_mode == "scientific_bridge_firstpass"
            else None
        ),
        "i_exa_normalized_source_path": (
            _path_relative_to_project(scientific_bridge_source_path)
            if output_mode == "scientific_bridge_firstpass"
            else None
        ),
        "scientific_bridge_source_array": (
            normalized_source_name if output_mode == "scientific_bridge_firstpass" else None
        ),
        "scientific_bridge_stats": scientific_bridge_stats,
        "bridge_vs_normalized_source_comparison": bridge_vs_normalized_source_comparison,
        "bridge_scale_ratio_summary": bridge_scale_ratio_summary,
        "model_run_metadata": run_sidecars,
        "notes": notes,
    }
    if noise_applied:
        metadata["firstpass_noise_seed"] = noise_seed

    dataset_summary = {
        "dataset_kind": metadata["dataset_kind"],
        "dataset_dir": metadata["dataset_dir"],
        "observation_contract": metadata["observation_contract"],
        "source_model_artifact": metadata["source_model_artifact"],
        "source_model_artifact_type": metadata["source_model_artifact_type"],
        "source_model_artifact_role": metadata["source_model_artifact_role"],
        "output_stability_strategy": metadata["output_stability_strategy"],
        "observation_backend": metadata["observation_backend"],
        "case_name": metadata["case_name"],
        "preset_name": metadata["preset_name"],
        "stage_scope": metadata["stage_scope"],
        "information_tier": metadata["information_tier"],
        "geometry_family": metadata["geometry_family"],
        "surface_coverage_policy": metadata["surface_coverage_policy"],
        "wavelength_nm": metadata["wavelength_nm"],
        "radiance_mode": metadata["radiance_mode"],
        "number_of_rays": metadata["number_of_rays"],
        "number_of_cameras": metadata["number_of_cameras"],
        "number_of_detectors": metadata["number_of_detectors"],
        "sensor_kind": metadata["sensor_kind"],
        "resolution": metadata["resolution"],
        "reused_existing_ray_table": metadata["reused_existing_ray_table"],
        "source_ray_table_for_reuse": metadata["source_ray_table_for_reuse"],
        "contract_mode": metadata["contract_mode"],
        "whether_contracted_array_was_generated": metadata["whether_contracted_array_was_generated"],
        "source_intensity_array": metadata["source_intensity_array"],
        "active_array_role": metadata["active_array_role"],
        "selected_normalized_source_array": metadata["selected_normalized_source_array"],
        "whether_active_array_differs_from_raw": metadata["whether_active_array_differs_from_raw"],
        "number_of_modified_points": metadata["number_of_modified_points"],
        "whether_noise_was_applied": metadata["whether_noise_was_applied"],
        "noise_kind": metadata["noise_kind"],
        "noise_level": metadata["noise_level"],
        "default_firstpass_noise_source_role": metadata["default_firstpass_noise_source_role"],
        "contracted_array_generation_reason": metadata["contracted_array_generation_reason"],
        "negative_prediction_count": active_stats["negative_prediction_count"],
        "negative_prediction_fraction": active_stats["negative_prediction_fraction"],
        "count_above_1": active_stats["count_above_1"],
        "fraction_above_1": active_stats["fraction_above_1"],
        "count_outside_contract_after_processing": metadata["count_outside_contract_after_processing"],
        "fraction_outside_contract_after_processing": metadata["fraction_outside_contract_after_processing"],
        "I_exa_min": active_stats["min"],
        "I_exa_max": active_stats["max"],
        "I_exa_mean": active_stats["mean"],
        "active_array_min": active_stats["min"],
        "active_array_max": active_stats["max"],
        "active_array_mean": active_stats["mean"],
        "active_negative_prediction_count": active_stats["negative_prediction_count"],
        "active_negative_prediction_fraction": active_stats["negative_prediction_fraction"],
        "active_count_above_1": active_stats["count_above_1"],
        "active_fraction_above_1": active_stats["fraction_above_1"],
        "I_exa_raw_min": raw_stats["min"],
        "I_exa_raw_max": raw_stats["max"],
        "I_exa_raw_mean": raw_stats["mean"],
        "I_exa_raw_negative_prediction_count": raw_stats["negative_prediction_count"],
        "I_exa_raw_negative_prediction_fraction": raw_stats["negative_prediction_fraction"],
        "I_exa_raw_count_above_1": raw_stats["count_above_1"],
        "I_exa_raw_fraction_above_1": raw_stats["fraction_above_1"],
        "raw_negative_prediction_count": raw_stats["negative_prediction_count"],
        "raw_negative_prediction_fraction": raw_stats["negative_prediction_fraction"],
        "raw_count_above_1": raw_stats["count_above_1"],
        "raw_fraction_above_1": raw_stats["fraction_above_1"],
        "raw_count_below_contract": metadata["raw_count_below_contract"],
        "raw_count_above_contract": metadata["raw_count_above_contract"],
        "raw_count_outside_contract": metadata["raw_count_outside_contract"],
        "raw_fraction_outside_contract": metadata["raw_fraction_outside_contract"],
        "active_array_stats": active_stats,
        "raw_array_stats": raw_stats,
        "notes": notes,
    }
    dataset_summary.update(_flatten_comparison_fields("active_vs_raw", active_vs_raw_comparison))
    if contracted_stats is not None:
        dataset_summary["I_exa_contracted_min"] = contracted_stats["min"]
        dataset_summary["I_exa_contracted_max"] = contracted_stats["max"]
        dataset_summary["I_exa_contracted_mean"] = contracted_stats["mean"]
        dataset_summary["I_exa_contracted_negative_prediction_count"] = contracted_stats[
            "negative_prediction_count"
        ]
        dataset_summary["I_exa_contracted_negative_prediction_fraction"] = contracted_stats[
            "negative_prediction_fraction"
        ]
        dataset_summary["I_exa_contracted_count_above_1"] = contracted_stats["count_above_1"]
        dataset_summary["I_exa_contracted_fraction_above_1"] = contracted_stats[
            "fraction_above_1"
        ]
        dataset_summary["contracted_negative_prediction_count"] = contracted_stats[
            "negative_prediction_count"
        ]
        dataset_summary["contracted_negative_prediction_fraction"] = contracted_stats[
            "negative_prediction_fraction"
        ]
        dataset_summary["contracted_count_above_1"] = contracted_stats["count_above_1"]
        dataset_summary["contracted_fraction_above_1"] = contracted_stats[
            "fraction_above_1"
        ]
        dataset_summary["contract_delta_linf"] = metadata["contract_delta_linf"]
        dataset_summary["contract_delta_mean_abs"] = metadata["contract_delta_mean_abs"]
        dataset_summary["contracted_array_stats"] = contracted_stats
        dataset_summary.update(
            _flatten_comparison_fields(
                "contracted_vs_raw",
                contracted_vs_raw_comparison,
            )
        )
        dataset_summary["number_of_clipped_points"] = (
            contracted_vs_raw_comparison["number_of_changed_points"]
            if contracted_vs_raw_comparison is not None
            else None
        )
    if extra_candidate_array_stats is not None:
        dataset_summary["extra_candidate_array_role"] = extra_candidate_array_role
        dataset_summary["extra_candidate_array_path"] = metadata["extra_candidate_array_path"]
        dataset_summary["extra_candidate_temperature"] = extra_candidate_temperature
        dataset_summary["extra_candidate_min"] = extra_candidate_array_stats["min"]
        dataset_summary["extra_candidate_max"] = extra_candidate_array_stats["max"]
        dataset_summary["extra_candidate_mean"] = extra_candidate_array_stats["mean"]
        dataset_summary["extra_candidate_negative_prediction_count"] = extra_candidate_array_stats[
            "negative_prediction_count"
        ]
        dataset_summary["extra_candidate_negative_prediction_fraction"] = extra_candidate_array_stats[
            "negative_prediction_fraction"
        ]
        dataset_summary["extra_candidate_count_above_1"] = extra_candidate_array_stats[
            "count_above_1"
        ]
        dataset_summary["extra_candidate_fraction_above_1"] = extra_candidate_array_stats[
            "fraction_above_1"
        ]
        dataset_summary["extra_candidate_array_stats"] = extra_candidate_array_stats
        dataset_summary.update(
            _flatten_comparison_fields(
                "extra_candidate_vs_raw",
                extra_candidate_vs_raw_comparison,
            )
        )
    if noise_applied and i_mea_firstpass_stats is not None:
        dataset_summary["source_intensity_array_for_noise"] = metadata[
            "source_intensity_array_for_noise"
        ]
        dataset_summary["source_array_role_for_noise"] = metadata[
            "source_array_role_for_noise"
        ]
        dataset_summary["noise_source_array_role"] = metadata[
            "source_intensity_array_for_noise"
        ]
        dataset_summary["I_mea_firstpass_min"] = i_mea_firstpass_stats["min"]
        dataset_summary["I_mea_firstpass_max"] = i_mea_firstpass_stats["max"]
        dataset_summary["I_mea_firstpass_mean"] = i_mea_firstpass_stats["mean"]
        dataset_summary["I_mea_firstpass_negative_count"] = i_mea_firstpass_stats[
            "negative_prediction_count"
        ]
        dataset_summary["I_mea_firstpass_negative_fraction"] = i_mea_firstpass_stats[
            "negative_prediction_fraction"
        ]
        dataset_summary["I_mea_firstpass_count_above_1"] = i_mea_firstpass_stats[
            "count_above_1"
        ]
        dataset_summary["I_mea_firstpass_fraction_above_1"] = i_mea_firstpass_stats[
            "fraction_above_1"
        ]
        dataset_summary["mean_abs_diff_vs_source"] = noise_vs_source_comparison[
            "mean_abs_diff"
        ]
        dataset_summary["max_abs_diff_vs_source"] = noise_vs_source_comparison[
            "max_abs_diff"
        ]
        dataset_summary["relative_l2_vs_source"] = noise_vs_source_comparison[
            "relative_l2"
        ]
        dataset_summary["noise_vs_source_fraction_changed"] = noise_vs_source_comparison[
            "fraction_changed"
        ]
        dataset_summary["noise_vs_source_number_of_changed_points"] = (
            noise_vs_source_comparison["number_of_changed_points"]
        )
    if scientific_bridge_stats is not None:
        dataset_summary["source_intensity_array"] = "scientific_bridge"
        dataset_summary["scientific_bridge_source_array"] = normalized_source_name
        dataset_summary["I_exa_normalized_source_min"] = normalized_source_stats["min"]
        dataset_summary["I_exa_normalized_source_max"] = normalized_source_stats["max"]
        dataset_summary["I_exa_normalized_source_mean"] = normalized_source_stats["mean"]
        dataset_summary["bridge_scale"] = bridge_scale
        dataset_summary["scientific_bridge_min"] = scientific_bridge_stats["min"]
        dataset_summary["scientific_bridge_max"] = scientific_bridge_stats["max"]
        dataset_summary["scientific_bridge_mean"] = scientific_bridge_stats["mean"]
        dataset_summary["scientific_bridge_negative_count"] = scientific_bridge_stats[
            "negative_prediction_count"
        ]
        dataset_summary["scientific_bridge_negative_fraction"] = scientific_bridge_stats[
            "negative_prediction_fraction"
        ]
        dataset_summary.update(
            _flatten_comparison_fields(
                "bridge_vs_normalized_source",
                bridge_vs_normalized_source_comparison,
            )
        )
        dataset_summary.update(
            _flatten_scale_ratio_fields(
                "bridge_active",
                bridge_scale_ratio_summary,
            )
        )

    save_json(metadata, outdir / "metadata.json")
    save_json(dataset_summary, outdir / "dataset_summary.json")
    return {
        "metadata": metadata,
        "dataset_summary": dataset_summary,
        "outdir": str(outdir),
    }


def main() -> int:
    args = build_parser().parse_args()
    result = generate_dataset(args)
    print(json.dumps(result["dataset_summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
