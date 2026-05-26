"""Summarise Engineering-15 physics-sampling ablation runs.

The diagnostic focus is the noise-absorption coefficient

    alpha = <Ipred - Iclean, Imea - Iclean> / <Imea - Iclean, Imea - Iclean>

for the fixed lambda_measurement=20 and Gao 80% noise experiment.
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


DEFAULT_BASELINE_RUN = Path(
    "Results/Chapter5_Inverse_Engineering15_All15_GaoNoiseMeasurementAblation/"
    "TH_A_PureAbsorption/"
    "joint_v67_i4x64_grid12_forwardpinn_engineering15_eng15_all15_lmea20_noise80_gao/"
    "seed_000"
)
DEFAULT_ABLATION_ROOT = Path(
    "Results/Chapter5_Inverse_Engineering15_All15_PhysicsSamplingAblation/"
    "TH_A_PureAbsorption"
)
DEFAULT_OUTPUT_DIR = Path("Reports/Chapter5_Inverse")


@dataclass(frozen=True)
class RunSpec:
    label: str
    fraction: float
    n_coll: int
    n_boundary: int
    run_dir: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", type=Path, default=DEFAULT_BASELINE_RUN)
    parser.add_argument("--ablation-root", type=Path, default=DEFAULT_ABLATION_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_specs(args: argparse.Namespace) -> list[RunSpec]:
    seed_dir = f"seed_{int(args.seed_index):03d}"
    root = Path(args.ablation_root)
    phys067 = (
        root
        / "joint_v67_i4x64_grid12_forwardpinn_engineering15_eng15_all15_lmea20_noise80_phys067_gao"
        / seed_dir
    )
    phys033 = (
        root
        / "joint_v67_i4x64_grid12_forwardpinn_engineering15_eng15_all15_lmea20_noise80_phys033_gao"
        / seed_dir
    )
    phys017 = (
        root
        / "joint_v67_i4x64_grid12_forwardpinn_engineering15_eng15_all15_lmea20_noise80_phys017_gao"
        / seed_dir
    )
    return [
        RunSpec("current", 1.0, 14336, 26624, Path(args.baseline_run)),
        RunSpec("two_thirds", 2.0 / 3.0, 9557, 17749, phys067),
        RunSpec("one_third", 1.0 / 3.0, 4779, 8875, phys033),
        RunSpec("one_sixth", 1.0 / 6.0, 2389, 4437, phys017),
    ]


def _resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_models(runtime: dict[str, object], summary: dict[str, object]) -> JointInverseFields:
    quality = summary.get("quality_preset", {})
    if not isinstance(quality, dict):
        quality = {}
    return JointInverseFields(
        intensity_hidden_layers=int(quality.get("intensity_hidden_layers", 4)),
        intensity_neurons=int(quality.get("intensity_neurons", 64)),
        ib_hidden_layers=int(runtime.get("ib_hidden_layers", 5)),
        ib_neurons=int(runtime.get("ib_neurons", 64)),
        ib_representation=str(runtime.get("ib_representation", "grid")),
        ib_grid_shape=tuple(int(v) for v in runtime.get("ib_grid_shape", [12, 12, 12])),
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
        return {
            "label": spec.label,
            "sampling_fraction": spec.fraction,
            "n_coll": spec.n_coll,
            "n_boundary": spec.n_boundary,
            "run_dir": str(run_dir),
            "completed": False,
        }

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
    state_path = run_dir / "intensity_model_state_dict.pt"
    models.intensity_model.load_state_dict(
        torch.load(state_path, map_location=device, weights_only=False)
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
    alpha = (
        float(np.dot(pred_clean_delta, noise_delta) / noise_energy)
        if noise_energy > 1.0e-30
        else float("nan")
    )
    noise_norm = float(np.linalg.norm(noise_delta))
    fit_norm = float(np.linalg.norm(pred_clean_delta))
    evaluation = summary.get("evaluation", {})
    if not isinstance(evaluation, dict):
        evaluation = {}
    temperature = evaluation.get("temperature_reconstruction", {})
    if not isinstance(temperature, dict):
        temperature = {}
    final = history[-1] if history else {}
    return {
        "label": spec.label,
        "sampling_fraction": spec.fraction,
        "n_coll": int(runtime.get("n_coll", spec.n_coll)),
        "n_boundary": int(runtime.get("n_boundary", spec.n_boundary)),
        "run_dir": str(run_dir),
        "completed": True,
        "history_length": int(len(history)),
        "adam_steps_completed": int(summary.get("adam_steps_completed", 0)),
        "lbfgs_logged_steps": int(summary.get("lbfgs_logged_steps", 0)),
        "training_seconds": float(summary.get("training_seconds", float("nan"))),
        "temperature_rmse_k": float(temperature.get("rmse_k", float("nan"))),
        "temperature_relative_l2": float(temperature.get("relative_l2", float("nan"))),
        "noise_floor_mse": float(np.mean(np.square(noise_delta))),
        "noise_floor_rmse": float(np.sqrt(np.mean(np.square(noise_delta)))),
        "mse_pred_noisy": float(np.mean(np.square(pred_noisy_delta))),
        "rmse_pred_noisy": float(np.sqrt(np.mean(np.square(pred_noisy_delta)))),
        "mse_pred_clean": float(np.mean(np.square(pred_clean_delta))),
        "rmse_pred_clean": float(np.sqrt(np.mean(np.square(pred_clean_delta)))),
        "alpha_noise_projection": alpha,
        "fitnoise_norm_over_noise_norm": fit_norm / noise_norm if noise_norm > 1.0e-30 else float("nan"),
        "corr_fitnoise_noise": _safe_corr(pred_clean_delta, noise_delta),
        "final_loss_total": float(final.get("loss_total", float("nan"))) if final else float("nan"),
        "final_loss_measurement": float(final.get("loss_measurement", float("nan")))
        if final
        else float("nan"),
        "final_loss_pde": float(final.get("loss_pde", float("nan"))) if final else float("nan"),
        "final_loss_bc": float(final.get("loss_bc", float("nan"))) if final else float("nan"),
    }


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "label",
        "sampling_fraction",
        "n_coll",
        "n_boundary",
        "completed",
        "history_length",
        "adam_steps_completed",
        "lbfgs_logged_steps",
        "training_seconds",
        "temperature_rmse_k",
        "temperature_relative_l2",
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
        "# Engineering 15CCD Physics-Sampling Ablation",
        "",
        "- Fixed detector preset: `GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY`",
        "- Fixed noise model: Gao multiplicative, 80%, `noise_seed=123`",
        "- Fixed measurement weight: `lambda_measurement=20`",
        f"- CSV: `{csv_path}`",
        "",
        "## Noise Absorption",
        "",
        "| label | n_coll | n_boundary | alpha | norm_ratio | corr | RMSE(Ipred-clean) | RMSE(Ipred-noisy) | T RMSE K |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["label"]),
                    str(row["n_coll"]),
                    str(row["n_boundary"]),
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
    rows = [analyse_run(spec, device) for spec in _run_specs(args)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "engineering15_all15_physics_sampling_ablation_seed000_rows.csv"
    md_path = args.output_dir / "engineering15_all15_physics_sampling_ablation_seed000_summary.md"
    write_csv(rows, csv_path)
    write_markdown(rows, md_path, csv_path)
    print(f"[rows] {len(rows)}")
    print(f"[csv] {csv_path}")
    print(f"[markdown] {md_path}")
    for row in rows:
        print(
            "[row] "
            f"{row['label']} completed={row.get('completed')} "
            f"n_coll={row.get('n_coll')} n_boundary={row.get('n_boundary')} "
            f"alpha={_fmt(row.get('alpha_noise_projection'))} "
            f"T_rmse={_fmt(row.get('temperature_rmse_k'))}"
        )


if __name__ == "__main__":
    main()
