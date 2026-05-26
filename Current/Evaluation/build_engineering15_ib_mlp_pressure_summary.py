"""Summarise Engineering-15 Ib-MLP anti-regularisation pressure experiment."""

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


DEFAULT_GRID_BASELINE = Path(
    "Results/Chapter5_Inverse_Engineering15_All15_GaoNoiseMeasurementAblation/"
    "TH_A_PureAbsorption/"
    "joint_v67_i4x64_grid12_forwardpinn_engineering15_eng15_all15_lmea20_noise80_gao/"
    "seed_000"
)
DEFAULT_MLP_RUN = Path(
    "Results/Chapter5_Inverse_Engineering15_All15_IbMlpPressure/"
    "TH_A_PureAbsorption/"
    "joint_v67_i4x64_grid12_forwardpinn_engineering15_eng15_all15_lmea20_noise80_ibmlp5x64_gao/"
    "seed_000"
)
DEFAULT_OUTPUT_DIR = Path("Reports/Chapter5_Inverse")


@dataclass(frozen=True)
class RunSpec:
    label: str
    run_dir: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-baseline", type=Path, default=DEFAULT_GRID_BASELINE)
    parser.add_argument("--mlp-run", type=Path, default=DEFAULT_MLP_RUN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _quality(summary: dict[str, object]) -> dict[str, object]:
    value = summary.get("quality_preset", {})
    return value if isinstance(value, dict) else {}


def _build_models(runtime: dict[str, object], summary: dict[str, object]) -> JointInverseFields:
    quality = _quality(summary)
    ib_grid_shape = runtime.get("ib_grid_shape")
    return JointInverseFields(
        intensity_hidden_layers=int(quality.get("intensity_hidden_layers", 4)),
        intensity_neurons=int(quality.get("intensity_neurons", 64)),
        ib_hidden_layers=int(runtime.get("ib_hidden_layers", quality.get("ib_hidden_layers", 5))),
        ib_neurons=int(runtime.get("ib_neurons", quality.get("ib_neurons", 64))),
        ib_representation=str(runtime.get("ib_representation", "grid")),
        ib_grid_shape=tuple(int(v) for v in ib_grid_shape) if ib_grid_shape is not None else None,
        activation=str(quality.get("activation", "swish")),
    )


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or float(np.std(a)) <= 0.0 or float(np.std(b)) <= 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def analyse_run(spec: RunSpec, device: torch.device) -> dict[str, object]:
    run_dir = Path(spec.run_dir)
    runtime_path = run_dir / "inverse_runtime_config.json"
    summary_path = run_dir / "joint_inverse_summary.json"
    history_path = run_dir / "joint_inverse_training_history.json"
    if not runtime_path.exists() or not summary_path.exists():
        return {"label": spec.label, "run_dir": str(run_dir), "completed": False}

    runtime = _load_json(runtime_path)
    summary = _load_json(summary_path)
    history = _load_json(history_path) if history_path.exists() else []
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
    models.ib_model.load_state_dict(
        torch.load(run_dir / "ib_model_state_dict.pt", map_location=device, weights_only=False)
    )
    models.eval()

    pred = infer_intensity_points(
        models.intensity_model,
        bundle.query_coords,
        device=device,
        batch_size=4096,
    ).reshape(-1)
    clean = np.asarray(bundle.measurements_clean, dtype=np.float64).reshape(-1)
    noisy = np.asarray(bundle.measurements_used, dtype=np.float64).reshape(-1)
    noise_delta = noisy - clean
    fit_delta = pred - clean
    noisy_delta = pred - noisy
    noise_energy = float(np.dot(noise_delta, noise_delta))
    alpha = (
        float(np.dot(fit_delta, noise_delta) / noise_energy)
        if noise_energy > 1.0e-30
        else float("nan")
    )
    noise_norm = float(np.linalg.norm(noise_delta))
    fit_norm = float(np.linalg.norm(fit_delta))

    evaluation = summary.get("evaluation", {})
    evaluation = evaluation if isinstance(evaluation, dict) else {}
    temperature = evaluation.get("temperature_reconstruction", {})
    temperature = temperature if isinstance(temperature, dict) else {}
    ib = evaluation.get("ib_reconstruction", {})
    ib = ib if isinstance(ib, dict) else {}
    final = history[-1] if history else {}
    return {
        "label": spec.label,
        "run_dir": str(run_dir),
        "completed": True,
        "ib_representation": str(runtime.get("ib_representation")),
        "ib_grid_shape": json.dumps(runtime.get("ib_grid_shape")),
        "ib_hidden_layers": runtime.get("ib_hidden_layers"),
        "ib_neurons": runtime.get("ib_neurons"),
        "history_length": int(len(history)),
        "adam_steps_completed": int(summary.get("adam_steps_completed", 0)),
        "lbfgs_logged_steps": int(summary.get("lbfgs_logged_steps", 0)),
        "training_seconds": float(summary.get("training_seconds", float("nan"))),
        "temperature_rmse_k": float(temperature.get("rmse_k", float("nan"))),
        "temperature_relative_l2": float(temperature.get("relative_l2", float("nan"))),
        "ib_rmse": float(ib.get("rmse", float("nan"))),
        "ib_relative_l2": float(ib.get("relative_l2", float("nan"))),
        "noise_floor_mse": float(np.mean(np.square(noise_delta))),
        "noise_floor_rmse": float(np.sqrt(np.mean(np.square(noise_delta)))),
        "mse_pred_noisy": float(np.mean(np.square(noisy_delta))),
        "rmse_pred_noisy": float(np.sqrt(np.mean(np.square(noisy_delta)))),
        "mse_pred_clean": float(np.mean(np.square(fit_delta))),
        "rmse_pred_clean": float(np.sqrt(np.mean(np.square(fit_delta)))),
        "alpha_noise_projection": alpha,
        "fitnoise_norm_over_noise_norm": fit_norm / noise_norm if noise_norm > 1.0e-30 else float("nan"),
        "corr_fitnoise_noise": _safe_corr(fit_delta, noise_delta),
        "final_loss_total": float(final.get("loss_total", float("nan"))) if final else float("nan"),
        "final_loss_measurement": float(final.get("loss_measurement", float("nan")))
        if final
        else float("nan"),
        "final_loss_pde": float(final.get("loss_pde", float("nan"))) if final else float("nan"),
        "final_loss_bc": float(final.get("loss_bc", float("nan"))) if final else float("nan"),
    }


def _fmt(value: object, digits: int = 6) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "nan"
    return f"{number:.{digits}g}"


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "label",
        "completed",
        "ib_representation",
        "ib_grid_shape",
        "ib_hidden_layers",
        "ib_neurons",
        "history_length",
        "adam_steps_completed",
        "lbfgs_logged_steps",
        "training_seconds",
        "temperature_rmse_k",
        "temperature_relative_l2",
        "ib_rmse",
        "ib_relative_l2",
        "noise_floor_mse",
        "noise_floor_rmse",
        "mse_pred_noisy",
        "rmse_pred_noisy",
        "mse_pred_clean",
        "rmse_pred_clean",
        "alpha_noise_projection",
        "fitnoise_norm_over_noise_norm",
        "corr_fitnoise_noise",
        "final_loss_total",
        "final_loss_measurement",
        "final_loss_pde",
        "final_loss_bc",
        "run_dir",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict[str, object]], path: Path, csv_path: Path) -> None:
    lines = [
        "# Engineering 15CCD Ib-MLP Pressure Experiment",
        "",
        "- Fixed detector preset: `GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY`",
        "- Fixed noise model: Gao multiplicative, 80%, `noise_seed=123`",
        "- Fixed measurement weight: `lambda_measurement=20`",
        "- Fixed I-network: `4x64`; only `Ib` representation changes.",
        f"- CSV: `{csv_path}`",
        "",
        "| label | Ib | alpha | norm_ratio | corr | RMSE(Ipred-clean) | RMSE(Ipred-noisy) | T RMSE K |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        ib_label = (
            f"grid {row.get('ib_grid_shape')}"
            if row.get("ib_representation") == "grid"
            else f"MLP {row.get('ib_hidden_layers')}x{row.get('ib_neurons')}"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["label"]),
                    ib_label,
                    _fmt(row.get("alpha_noise_projection")),
                    _fmt(row.get("fitnoise_norm_over_noise_norm")),
                    _fmt(row.get("corr_fitnoise_noise")),
                    _fmt(row.get("rmse_pred_clean")),
                    _fmt(row.get("rmse_pred_noisy")),
                    _fmt(row.get("temperature_rmse_k")),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = _resolve_device(str(args.device))
    rows = [
        analyse_run(RunSpec("grid_baseline", Path(args.grid_baseline)), device),
        analyse_run(RunSpec("ib_mlp_5x64", Path(args.mlp_run)), device),
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "engineering15_all15_ib_mlp_pressure_seed000_rows.csv"
    md_path = args.output_dir / "engineering15_all15_ib_mlp_pressure_seed000_summary.md"
    write_csv(rows, csv_path)
    write_markdown(rows, md_path, csv_path)
    print(f"[rows] {len(rows)}")
    print(f"[csv] {csv_path}")
    print(f"[markdown] {md_path}")
    for row in rows:
        print(
            "[row] "
            f"{row['label']} completed={row.get('completed')} "
            f"ib={row.get('ib_representation')} "
            f"alpha={_fmt(row.get('alpha_noise_projection'))} "
            f"T_rmse={_fmt(row.get('temperature_rmse_k'))}"
        )


if __name__ == "__main__":
    main()
