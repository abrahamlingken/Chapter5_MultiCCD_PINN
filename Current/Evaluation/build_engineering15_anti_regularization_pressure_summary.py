"""Summarise Engineering-15 anti-regularization pressure diagnostics.

The primary diagnostic is the projection of the model's clean-data deviation onto
the injected Gao noise:

    alpha = <Ipred - Iclean, Imea - Iclean> / <Imea - Iclean, Imea - Iclean>

If the inverse starts learning the random measurement noise, alpha should move
toward one and RMSE(Ipred, noisy) should drop below the noise floor.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from Current.Models.joint_inverse_fields import JointInverseFields
from Current.Utils.infer_intensity_points import infer_intensity_points
from Current.Utils.inverse_measurement_io import load_inverse_measurement_bundle


DEFAULT_FULL_PHYSICS_RUN = Path(
    "Results/Chapter5_Inverse_Engineering15_All15_GaoNoiseMeasurementAblation/"
    "TH_A_PureAbsorption/"
    "joint_v67_i4x64_grid12_forwardpinn_engineering15_eng15_all15_lmea20_noise80_gao/"
    "seed_000"
)
DEFAULT_IB_MLP_RUN = Path(
    "Results/Chapter5_Inverse_Engineering15_All15_IbMlpPressure/"
    "TH_A_PureAbsorption/"
    "joint_v67_i4x64_grid12_forwardpinn_engineering15_eng15_all15_lmea20_noise80_ibmlp5x64_gao/"
    "seed_000"
)
DEFAULT_PRESSURE_ROOT = Path(
    "Results/Chapter5_Inverse_Engineering15_All15_AntiRegularizationPressure/"
    "TH_A_PureAbsorption"
)
DEFAULT_OUTPUT_DIR = Path("Reports/Chapter5_Inverse")


@dataclass(frozen=True)
class RunSpec:
    label: str
    run_dir: Path
    family: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-physics-run", type=Path, default=DEFAULT_FULL_PHYSICS_RUN)
    parser.add_argument("--ib-mlp-run", type=Path, default=DEFAULT_IB_MLP_RUN)
    parser.add_argument("--pressure-root", type=Path, default=DEFAULT_PRESSURE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, object] | list[dict[str, object]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _scan_specs(args: argparse.Namespace) -> list[RunSpec]:
    seed_dir = f"seed_{int(args.seed_index):03d}"
    specs = [
        RunSpec("full_physics_grid_i4x64", Path(args.full_physics_run), "baseline"),
        RunSpec("full_physics_ib_mlp_i4x64", Path(args.ib_mlp_run), "baseline"),
    ]
    root = Path(args.pressure_root)
    if root.exists():
        for run_dir in sorted(root.glob(f"*/{seed_dir}")):
            label = run_dir.parent.name
            prefix = "joint_v67_anti_eng15_all15_"
            if label.startswith(prefix):
                label = label[len(prefix) :]
            specs.append(RunSpec(label, run_dir, "pressure"))
    return specs


def _quality(summary: dict[str, object]) -> dict[str, object]:
    quality = summary.get("quality_preset", {})
    return quality if isinstance(quality, dict) else {}


def _build_models(runtime: dict[str, object], summary: dict[str, object]) -> JointInverseFields:
    quality = _quality(summary)
    ib_grid_shape_value = runtime.get("ib_grid_shape")
    ib_grid_shape = (
        None
        if ib_grid_shape_value is None
        else tuple(int(v) for v in ib_grid_shape_value)  # type: ignore[arg-type]
    )
    return JointInverseFields(
        intensity_hidden_layers=int(quality.get("intensity_hidden_layers", 4)),
        intensity_neurons=int(quality.get("intensity_neurons", 64)),
        ib_hidden_layers=int(runtime.get("ib_hidden_layers", 5)),
        ib_neurons=int(runtime.get("ib_neurons", 64)),
        ib_representation=str(runtime.get("ib_representation", "grid")),
        ib_grid_shape=ib_grid_shape,
        activation=str(quality.get("activation", "swish")),
    )


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or float(np.std(a)) <= 0.0 or float(np.std(b)) <= 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _last_history(history: object) -> dict[str, object]:
    if isinstance(history, list) and history and isinstance(history[-1], dict):
        return history[-1]
    return {}


def analyse_run(spec: RunSpec, device: torch.device) -> dict[str, object]:
    run_dir = Path(spec.run_dir)
    runtime_path = run_dir / "inverse_runtime_config.json"
    summary_path = run_dir / "joint_inverse_summary.json"
    history_path = run_dir / "joint_inverse_training_history.json"
    if not runtime_path.exists() or not summary_path.exists():
        return {
            "label": spec.label,
            "family": spec.family,
            "run_dir": str(run_dir),
            "completed": False,
        }

    runtime = _load_json(runtime_path)
    summary = _load_json(summary_path)
    history = _load_json(history_path) if history_path.exists() else []
    assert isinstance(runtime, dict)
    assert isinstance(summary, dict)
    final = _last_history(history)

    bundle = load_inverse_measurement_bundle(
        case_name=str(runtime["case_name"]),
        preset_name=str(runtime["detector_preset"]),
        reference_name=str(runtime["reference_name"]),
        noise_level=float(runtime["noise_level"]),
        noise_seed=int(runtime["noise_seed"]),
        noise_model=str(runtime["noise_model"]),
        single_camera_gain_camera_index=int(runtime.get("single_camera_gain_camera_index", 0)),
    )

    models = _build_models(runtime, summary).to(device)
    models.intensity_model.load_state_dict(
        torch.load(run_dir / "intensity_model_state_dict.pt", map_location=device, weights_only=False)
    )
    models.intensity_model.eval()
    pred = infer_intensity_points(
        models.intensity_model,
        bundle.query_coords,
        device=device,
        batch_size=4096,
    ).reshape(-1)

    clean = np.asarray(bundle.measurements_clean, dtype=np.float64).reshape(-1)
    noisy = np.asarray(bundle.measurements_used, dtype=np.float64).reshape(-1)
    noise_delta = noisy - clean
    pred_clean_delta = pred - clean
    pred_noisy_delta = pred - noisy
    noise_energy = float(np.dot(noise_delta, noise_delta))
    noise_norm = float(np.linalg.norm(noise_delta))
    fit_norm = float(np.linalg.norm(pred_clean_delta))
    alpha = (
        float(np.dot(pred_clean_delta, noise_delta) / noise_energy)
        if noise_energy > 1.0e-30
        else float("nan")
    )

    quality = _quality(summary)
    losses = runtime.get("loss_weights", {})
    if not isinstance(losses, dict):
        losses = {}
    evaluation = summary.get("evaluation", {})
    if not isinstance(evaluation, dict):
        evaluation = {}
    temperature = evaluation.get("temperature_reconstruction", {})
    if not isinstance(temperature, dict):
        temperature = {}
    ib = evaluation.get("ib_reconstruction", {})
    if not isinstance(ib, dict):
        ib = {}
    return {
        "label": spec.label,
        "family": spec.family,
        "completed": True,
        "run_dir": str(run_dir),
        "quality_name": str(runtime.get("quality_name")),
        "intensity_hidden_layers": int(quality.get("intensity_hidden_layers", -1)),
        "intensity_neurons": int(quality.get("intensity_neurons", -1)),
        "ib_representation": str(runtime.get("ib_representation", "")),
        "ib_grid_shape": json.dumps(runtime.get("ib_grid_shape"), ensure_ascii=False),
        "n_coll": int(runtime.get("n_coll", -1)),
        "n_boundary": int(runtime.get("n_boundary", -1)),
        "lambda_measurement": float(losses.get("lambda_measurement", float("nan"))),
        "lambda_pde": float(losses.get("lambda_pde", float("nan"))),
        "lambda_bc": float(losses.get("lambda_bc", float("nan"))),
        "lambda_i_negative": float(losses.get("lambda_i_negative", float("nan"))),
        "history_length": int(len(history) if isinstance(history, list) else 0),
        "adam_steps_completed": int(summary.get("adam_steps_completed", 0)),
        "lbfgs_logged_steps": int(summary.get("lbfgs_logged_steps", 0)),
        "training_seconds": float(summary.get("training_seconds", float("nan"))),
        "noise_floor_mse": float(np.mean(np.square(noise_delta))),
        "noise_floor_rmse": float(np.sqrt(np.mean(np.square(noise_delta)))),
        "mse_pred_noisy": float(np.mean(np.square(pred_noisy_delta))),
        "rmse_pred_noisy": float(np.sqrt(np.mean(np.square(pred_noisy_delta)))),
        "mse_pred_clean": float(np.mean(np.square(pred_clean_delta))),
        "rmse_pred_clean": float(np.sqrt(np.mean(np.square(pred_clean_delta)))),
        "alpha_noise_projection": alpha,
        "fitnoise_norm_over_noise_norm": fit_norm / noise_norm if noise_norm > 1.0e-30 else float("nan"),
        "corr_fitnoise_noise": _safe_corr(pred_clean_delta, noise_delta),
        "temperature_rmse_k": float(temperature.get("rmse_k", float("nan"))),
        "temperature_relative_l2": float(temperature.get("relative_l2", float("nan"))),
        "ib_rmse": float(ib.get("rmse", float("nan"))),
        "ib_relative_l2": float(ib.get("relative_l2", float("nan"))),
        "final_loss_total": float(final.get("loss_total", float("nan"))),
        "final_loss_measurement": float(final.get("loss_measurement", float("nan"))),
        "final_loss_pde": float(final.get("loss_pde", float("nan"))),
        "final_loss_bc": float(final.get("loss_bc", float("nan"))),
        "final_loss_i_negative": float(final.get("loss_i_negative", float("nan"))),
    }


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = [
        "label",
        "family",
        "completed",
        "quality_name",
        "intensity_hidden_layers",
        "intensity_neurons",
        "ib_representation",
        "ib_grid_shape",
        "n_coll",
        "n_boundary",
        "lambda_measurement",
        "lambda_pde",
        "lambda_bc",
        "lambda_i_negative",
        "history_length",
        "adam_steps_completed",
        "lbfgs_logged_steps",
        "training_seconds",
        "noise_floor_mse",
        "noise_floor_rmse",
        "mse_pred_noisy",
        "rmse_pred_noisy",
        "mse_pred_clean",
        "rmse_pred_clean",
        "alpha_noise_projection",
        "fitnoise_norm_over_noise_norm",
        "corr_fitnoise_noise",
        "temperature_rmse_k",
        "temperature_relative_l2",
        "ib_rmse",
        "ib_relative_l2",
        "final_loss_total",
        "final_loss_measurement",
        "final_loss_pde",
        "final_loss_bc",
        "final_loss_i_negative",
        "run_dir",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: object, digits: int = 6) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "nan"
    return f"{number:.{digits}g}"


def write_markdown(rows: list[dict[str, object]], path: Path, csv_path: Path) -> None:
    lines = [
        "# Engineering 15CCD Anti-Regularization Pressure Summary",
        "",
        "- Detector preset: `GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY`",
        "- Noise model: Gao multiplicative, 80%, `noise_seed=123`",
        "- Diagnostic target: whether `Ipred` learns `Imea - Iclean`.",
        f"- CSV: `{csv_path}`",
        "",
        "| label | I net | weights (mea/pde/bc/neg) | samples (coll/bc) | alpha | norm_ratio | corr | RMSE clean | RMSE noisy | noise floor | T RMSE K |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        inet = f"{row.get('intensity_hidden_layers')}x{row.get('intensity_neurons')}"
        weights = (
            f"{_fmt(row.get('lambda_measurement'))}/"
            f"{_fmt(row.get('lambda_pde'))}/"
            f"{_fmt(row.get('lambda_bc'))}/"
            f"{_fmt(row.get('lambda_i_negative'))}"
        )
        samples = f"{row.get('n_coll')}/{row.get('n_boundary')}"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["label"]),
                    inet,
                    weights,
                    samples,
                    _fmt(row.get("alpha_noise_projection")),
                    _fmt(row.get("fitnoise_norm_over_noise_norm")),
                    _fmt(row.get("corr_fitnoise_noise")),
                    _fmt(row.get("rmse_pred_clean")),
                    _fmt(row.get("rmse_pred_noisy")),
                    _fmt(row.get("noise_floor_rmse")),
                    _fmt(row.get("temperature_rmse_k")),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = _resolve_device(str(args.device))
    rows = [analyse_run(spec, device) for spec in _scan_specs(args)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "engineering15_all15_anti_regularization_pressure_seed000_rows.csv"
    md_path = args.output_dir / "engineering15_all15_anti_regularization_pressure_seed000_summary.md"
    write_csv(rows, csv_path)
    write_markdown(rows, md_path, csv_path)
    print(f"[rows] {len(rows)}")
    print(f"[csv] {csv_path}")
    print(f"[markdown] {md_path}")
    for row in rows:
        print(
            "[row] "
            f"{row['label']} completed={row.get('completed')} "
            f"I={row.get('intensity_hidden_layers')}x{row.get('intensity_neurons')} "
            f"weights={_fmt(row.get('lambda_measurement'))}/{_fmt(row.get('lambda_pde'))}/{_fmt(row.get('lambda_bc'))} "
            f"alpha={_fmt(row.get('alpha_noise_projection'))} "
            f"rmse_noisy={_fmt(row.get('rmse_pred_noisy'))} "
            f"floor={_fmt(row.get('noise_floor_rmse'))} "
            f"T_rmse={_fmt(row.get('temperature_rmse_k'))}"
        )


if __name__ == "__main__":
    main()
