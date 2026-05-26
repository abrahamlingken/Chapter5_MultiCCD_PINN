"""Plot loss curves for Engineering-15 measurement-loss ablation runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Current.Utils.inverse_measurement_io import load_inverse_measurement_bundle


DEFAULT_CASE_DIR = Path(
    "Results/Chapter5_Inverse_Engineering15_All15_GaoNoiseMeasurementAblation/"
    "TH_A_PureAbsorption"
)
DEFAULT_OUTPUT_DIR = Path("docs/figures/engineering15_measurement_ablation_loss_curves")


LOSS_SERIES = (
    ("loss_total", "Total", "#111111", "-", 2.3),
    ("weighted_measurement", "Measurement", "#1f77b4", "-", 1.8),
    ("weighted_pde", "PDE residual", "#d62728", "-", 1.8),
    ("weighted_bc", "Boundary", "#2ca02c", "-", 1.8),
    ("weighted_i_negative", "I negative", "#9467bd", "-", 1.5),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, default=DEFAULT_CASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--lambdas", type=float, nargs="+", default=[100.0])
    parser.add_argument("--noises", type=int, nargs="+", default=[0, 20, 50, 80])
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--dpi", type=int, default=240)
    return parser.parse_args()


def lambda_label(value: float) -> str:
    if abs(float(value)) < 1.0e-12:
        return "lmea0"
    text = f"{float(value):g}".replace("-", "m").replace(".", "p")
    return f"lmea{text}"


def noise_label(value: int) -> str:
    return f"noise{int(value):02d}"


def find_run_dir(case_dir: Path, lambda_value: float, noise: int, seed_index: int) -> Path:
    pattern = f"*_{lambda_label(lambda_value)}_{noise_label(noise)}_gao/seed_{seed_index:03d}"
    matches = sorted(path for path in case_dir.glob(pattern) if path.is_dir())
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one run directory for lambda={lambda_value:g}, noise={noise}, "
            f"seed={seed_index}; found {len(matches)} under {case_dir}."
        )
    return matches[0]


def setup_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "axes.linewidth": 0.9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "savefig.bbox": "tight",
        }
    )


def load_rows(run_dir: Path) -> tuple[list[dict[str, float | int | str]], dict[str, object]]:
    runtime_path = run_dir / "inverse_runtime_config.json"
    history_path = run_dir / "joint_inverse_training_history.json"
    if not runtime_path.exists() or not history_path.exists():
        raise FileNotFoundError(f"Missing runtime/history files under {run_dir}")
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    history = json.loads(history_path.read_text(encoding="utf-8"))
    loss_weights = runtime.get("loss_weights", {})
    weights = {
        "lambda_measurement": float(loss_weights.get("lambda_measurement", 1.0)),
        "lambda_pde": float(loss_weights.get("lambda_pde", 1.0)),
        "lambda_bc": float(loss_weights.get("lambda_bc", 1.0)),
        "lambda_i_negative": float(loss_weights.get("lambda_i_negative", 0.0)),
    }
    rows: list[dict[str, float | int | str]] = []
    for index, entry in enumerate(history, start=1):
        loss_measurement = float(entry.get("loss_measurement", 0.0))
        loss_pde = float(entry.get("loss_pde", 0.0))
        loss_bc = float(entry.get("loss_bc", 0.0))
        loss_i_negative = float(entry.get("loss_i_negative", 0.0))
        rows.append(
            {
                "global_iter": int(index),
                "stage": str(entry.get("stage", "")),
                "stage_step": int(entry.get("step", index)),
                "loss_total": float(entry.get("loss_total", 0.0)),
                "loss_measurement": loss_measurement,
                "measurement_rmse": float(entry.get("measurement_rmse", np.sqrt(loss_measurement))),
                "weighted_measurement": weights["lambda_measurement"] * loss_measurement,
                "weighted_pde": weights["lambda_pde"] * loss_pde,
                "weighted_bc": weights["lambda_bc"] * loss_bc,
                "weighted_i_negative": weights["lambda_i_negative"] * loss_i_negative,
            }
        )
    return rows, runtime


def compute_noise_floor(runtime: dict[str, object]) -> dict[str, float]:
    bundle = load_inverse_measurement_bundle(
        case_name=str(runtime["case_name"]),
        preset_name=str(runtime["detector_preset"]),
        reference_name=str(runtime["reference_name"]),
        noise_level=float(runtime["noise_level"]),
        noise_seed=int(runtime["noise_seed"]),
        noise_model=str(runtime["noise_model"]),
        single_camera_gain_camera_index=int(runtime.get("single_camera_gain_camera_index", 0)),
    )
    delta = bundle.measurements_used - bundle.measurements_clean
    clean_norm = float(np.linalg.norm(bundle.measurements_clean))
    return {
        "noise_mse_floor": float(np.mean(np.square(delta))),
        "noise_rmse_floor": float(np.sqrt(np.mean(np.square(delta)))),
        "noise_relative_l2": float(np.linalg.norm(delta) / clean_norm) if clean_norm > 1.0e-12 else float("nan"),
    }


def adam_switch_iteration(rows: list[dict[str, float | int | str]]) -> int | None:
    adam_iters = [int(row["global_iter"]) for row in rows if row["stage"] == "adam"]
    return max(adam_iters) if adam_iters else None


def plot_run(
    *,
    rows: list[dict[str, float | int | str]],
    runtime: dict[str, object],
    noise_floor: dict[str, float],
    output_dir: Path,
    dpi: int,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    lambda_value = float(runtime.get("loss_weights", {}).get("lambda_measurement", 1.0))
    noise_value = int(round(float(runtime.get("noise_level", 0.0))))
    run_name = str(runtime.get("run_name", f"{lambda_label(lambda_value)}_{noise_label(noise_value)}"))
    x = np.asarray([row["global_iter"] for row in rows], dtype=float)
    switch_iter = adam_switch_iteration(rows)

    fig, (ax_loss, ax_meas) = plt.subplots(2, 1, figsize=(8.4, 7.2), sharex=True)
    for key, label, color, linestyle, linewidth in LOSS_SERIES:
        y = np.asarray([row[key] for row in rows], dtype=float)
        ax_loss.plot(x, y, label=label, color=color, linestyle=linestyle, linewidth=linewidth)
    ax_loss.set_yscale("symlog", linthresh=1.0e-8)
    ax_loss.set_ylabel("Weighted loss")
    ax_loss.set_title(
        f"Measurement-loss ablation: lambda={lambda_value:g}, Gao noise={noise_value}%"
    )
    ax_loss.grid(True, which="both", alpha=0.28, linewidth=0.6)
    ax_loss.legend(loc="best", fontsize=8)

    measurement_mse = np.asarray([row["loss_measurement"] for row in rows], dtype=float)
    measurement_rmse = np.asarray([row["measurement_rmse"] for row in rows], dtype=float)
    ax_meas.plot(x, measurement_mse, color="#1f77b4", linewidth=1.8, label="Measurement MSE")
    ax_meas.axhline(
        noise_floor["noise_mse_floor"],
        color="#7f7f7f",
        linestyle="--",
        linewidth=1.5,
        label="Clean-noisy MSE floor",
    )
    ax_meas.set_yscale("symlog", linthresh=1.0e-8)
    ax_meas.set_xlabel("Training iteration")
    ax_meas.set_ylabel("Unweighted MSE")
    ax_meas.grid(True, which="both", alpha=0.28, linewidth=0.6)
    ax_meas.legend(loc="best", fontsize=8)
    ax_meas.text(
        0.01,
        0.04,
        (
            f"final measurement RMSE={measurement_rmse[-1]:.5g}\n"
            f"noise RMSE floor={noise_floor['noise_rmse_floor']:.5g}"
        ),
        transform=ax_meas.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.85},
    )

    for ax in (ax_loss, ax_meas):
        if switch_iter is not None:
            ax.axvline(switch_iter, color="#555555", linestyle=":", linewidth=1.0)

    fig.tight_layout()
    stem = f"engineering15_all15_{lambda_label(lambda_value)}_{noise_label(noise_value)}_loss_curves"
    paths = {
        "png": output_dir / f"{stem}.png",
        "pdf": output_dir / f"{stem}.pdf",
        "svg": output_dir / f"{stem}.svg",
    }
    for suffix, path in paths.items():
        fig.savefig(path, dpi=dpi if suffix == "png" else None)
    plt.close(fig)

    return {
        "run_name": run_name,
        "lambda_measurement": lambda_value,
        "noise_level": noise_value,
        "iterations": int(len(rows)),
        "adam_switch_iteration": switch_iter,
        "final_loss_total": float(rows[-1]["loss_total"]),
        "final_loss_measurement": float(rows[-1]["loss_measurement"]),
        "final_measurement_rmse": float(rows[-1]["measurement_rmse"]),
        **noise_floor,
        **{key: str(value) for key, value in paths.items()},
    }


def main() -> None:
    args = parse_args()
    setup_matplotlib()
    manifest: list[dict[str, object]] = []
    for lambda_value in args.lambdas:
        for noise in args.noises:
            run_dir = find_run_dir(args.case_dir, float(lambda_value), int(noise), int(args.seed_index))
            rows, runtime = load_rows(run_dir)
            noise_floor = compute_noise_floor(runtime)
            item = plot_run(
                rows=rows,
                runtime=runtime,
                noise_floor=noise_floor,
                output_dir=args.output_dir,
                dpi=int(args.dpi),
            )
            manifest.append(item)
            print(
                f"[done] lambda={float(lambda_value):g} noise={int(noise)} "
                f"png={item['png']} final_mse={item['final_loss_measurement']:.6g} "
                f"noise_floor={item['noise_mse_floor']:.6g}"
            )
    manifest_path = args.output_dir / "engineering15_measurement_ablation_loss_curves_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[manifest] {manifest_path}")


if __name__ == "__main__":
    main()
