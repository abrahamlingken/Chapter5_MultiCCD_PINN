"""Re-evaluate a trained joint inverse run on the full detector measurement set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Configs.inverse_quality import get_joint_inverse_quality_preset  # noqa: E402
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.EquationModels.RadTrans3D_ThermalInverseJoint import (  # noqa: E402
        RadTrans3D_ThermalInverseJointPhysics,
    )
    from Current.Models.joint_inverse_fields import JointInverseFields  # noqa: E402
    from Current.Training.inverse_joint_helpers import (  # noqa: E402
        build_forward_physics_for_inverse,
        evaluate_joint_inverse_reconstruction,
        json_ready_reconstruction_summary,
    )
    from Current.Utils.inverse_measurement_io import load_inverse_measurement_bundle  # noqa: E402
    from Current.Utils.io_formats import save_json  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Configs.inverse_quality import get_joint_inverse_quality_preset  # noqa: E402
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.EquationModels.RadTrans3D_ThermalInverseJoint import (  # noqa: E402
        RadTrans3D_ThermalInverseJointPhysics,
    )
    from Current.Models.joint_inverse_fields import JointInverseFields  # noqa: E402
    from Current.Training.inverse_joint_helpers import (  # noqa: E402
        build_forward_physics_for_inverse,
        evaluate_joint_inverse_reconstruction,
        json_ready_reconstruction_summary,
    )
    from Current.Utils.inverse_measurement_io import load_inverse_measurement_bundle  # noqa: E402
    from Current.Utils.io_formats import save_json  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Re-evaluate a saved joint inverse run and rebuild its reconstruction summary."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--case", default="TH_A_PureAbsorption")
    parser.add_argument("--quality", default="joint_baseline")
    parser.add_argument("--detector-preset", default=None)
    parser.add_argument("--reference-name", default=None)
    parser.add_argument("--noise-level", type=float, default=0.0)
    parser.add_argument("--noise-seed", type=int, default=123)
    return parser


def _load_saved_quality_context(run_dir: Path) -> dict[str, object]:
    summary_path = run_dir / "joint_inverse_summary.json"
    if not summary_path.exists():
        return {}
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    quality_context = payload.get("quality_preset")
    return quality_context if isinstance(quality_context, dict) else {}


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    preset = get_joint_inverse_quality_preset(str(args.quality))
    case_config = get_thermal_case(str(args.case))
    saved_quality = _load_saved_quality_context(run_dir)
    detector_preset = str(args.detector_preset or preset.detector_preset)
    reference_name = str(args.reference_name or preset.reference_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    measurement_bundle = load_inverse_measurement_bundle(
        case_name=case_config.name,
        preset_name=detector_preset,
        reference_name=reference_name,
        noise_level=float(args.noise_level),
        noise_seed=int(args.noise_seed),
    )
    forward_physics = build_forward_physics_for_inverse(
        case_config=case_config,
        wavelength_nm=float(case_config.wavelength_nm),
        n_theta=int(preset.n_theta),
        n_phi=int(preset.n_phi),
        radiance_mode=str(preset.radiance_mode),
        reference_temperature_k=float(preset.reference_temperature_k),
        device=device,
    )
    inverse_physics = RadTrans3D_ThermalInverseJointPhysics(forward_physics)
    intensity_hidden_layers = int(
        saved_quality.get("intensity_hidden_layers", preset.intensity_hidden_layers)
    )
    intensity_neurons = int(saved_quality.get("intensity_neurons", preset.intensity_neurons))
    ib_hidden_layers = int(saved_quality.get("ib_hidden_layers", preset.ib_hidden_layers))
    ib_neurons = int(saved_quality.get("ib_neurons", preset.ib_neurons))
    activation = str(saved_quality.get("activation", preset.activation))
    if "ib_representation" in saved_quality:
        ib_representation = str(saved_quality["ib_representation"])
    elif saved_quality:
        ib_representation = "mlp"
    else:
        ib_representation = str(preset.ib_representation)
    ib_grid_shape_raw = (
        saved_quality.get("ib_grid_shape", None)
        if saved_quality
        else preset.ib_grid_shape
    )
    ib_grid_shape = (
        tuple(int(v) for v in ib_grid_shape_raw)
        if isinstance(ib_grid_shape_raw, (list, tuple))
        else None
    )
    models = JointInverseFields(
        intensity_hidden_layers=intensity_hidden_layers,
        intensity_neurons=intensity_neurons,
        ib_hidden_layers=ib_hidden_layers,
        ib_neurons=ib_neurons,
        ib_representation=ib_representation,
        ib_grid_shape=ib_grid_shape,
        activation=activation,
    ).to(device)
    models.intensity_model.load_state_dict(
        torch.load(
            run_dir / "intensity_model_state_dict.pt",
            map_location=device,
            weights_only=True,
        )
    )
    models.ib_model.load_state_dict(
        torch.load(
            run_dir / "ib_model_state_dict.pt",
            map_location=device,
            weights_only=True,
        )
    )
    evaluation = evaluate_joint_inverse_reconstruction(
        inverse_physics=inverse_physics,
        intensity_model=models.intensity_model,
        ib_model=models.ib_model,
        measurement_coords_5d=measurement_bundle.query_coords,
        measurement_reference=measurement_bundle.measurements_used,
        grid_shape=tuple(int(v) for v in preset.reconstruction_grid_shape),
        radiance_mode=str(preset.radiance_mode),
        wavelength_nm=float(case_config.wavelength_nm),
        reference_temperature_k=float(preset.reference_temperature_k),
        device=device,
    )
    summary = {
        "run_dir": str(run_dir),
        "case_name": case_config.name,
        "quality_name": preset.name,
        "detector_preset": detector_preset,
        "reference_name": reference_name,
        "evaluation": json_ready_reconstruction_summary(evaluation),
    }
    save_json(summary, run_dir / "joint_inverse_reconstruction_eval.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
