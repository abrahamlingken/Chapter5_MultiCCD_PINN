"""Summarize Engineering-15 six-configuration Gao-noise robustness runs."""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Current.Utils.io_formats import load_json


DEFAULT_RESULTS_ROOT = Path("Results/Chapter5_Inverse_Engineering15_SixConfig_GaoNoise0to10_Lmea20")
DEFAULT_CASE_NAME = "TH_A_PureAbsorption"
DEFAULT_OUTPUT_DIR = Path("Reports/Chapter5_Inverse")
DEFAULT_RUN_PREFIX = "joint_v67_i4x64_grid12_forwardpinn_engineering15_"


CONFIGS = (
    {
        "label": "ccd28",
        "display": "CCD(2)(8)",
        "preset": "GI_CURRENT18_CCD28_30x30_FOV120_BOUNDARY",
        "n_ccd": 2,
    },
    {
        "label": "ccd123789",
        "display": "CCD(1)(2)(3)(7)(8)(9)",
        "preset": "GI_CURRENT18_CCD123789_30x30_FOV120_BOUNDARY",
        "n_ccd": 6,
    },
    {
        "label": "ccd25811",
        "display": "CCD(2)(5)(8)(11)",
        "preset": "GI_CURRENT18_CCD25811_30x30_FOV120_BOUNDARY",
        "n_ccd": 4,
    },
    {
        "label": "ccdall12",
        "display": "12 side CCDs",
        "preset": "GI_HIGH_INFO_12DET_30x30_FOV120_BOUNDARY",
        "n_ccd": 12,
    },
    {
        "label": "eng15_ccd2581114",
        "display": "CCD(2)(5)(8)(11)(14)",
        "preset": "GI_ENGINEERING15_CCD2581114_30x30_FOV120_BOUNDARY",
        "n_ccd": 5,
    },
    {
        "label": "eng15_all15",
        "display": "15 CCDs",
        "preset": "GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY",
        "n_ccd": 15,
    },
)

CONFIG_BY_LABEL = {str(item["label"]): item for item in CONFIGS}
CONFIG_BY_PRESET = {str(item["preset"]): item for item in CONFIGS}
CONFIG_ORDER = {str(item["display"]): index for index, item in enumerate(CONFIGS)}

METRIC_FIELDS = (
    "training_seconds",
    "measurement_count",
    "measurement_relative_l2",
    "measurement_rmse",
    "ib_relative_l2",
    "ib_rmse",
    "temperature_relative_l2",
    "temperature_relative_rmse",
    "temperature_mean_relative_error",
    "temperature_max_relative_error",
    "temperature_rmse_k",
    "temperature_mean_abs_diff_k",
    "temperature_max_abs_diff_k",
    "z_boundary_temperature_mae_k",
    "z_interior_temperature_mae_k",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--case", default=DEFAULT_CASE_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-name-prefix", default=DEFAULT_RUN_PREFIX)
    parser.add_argument("--noise-min", type=int, default=0)
    parser.add_argument("--noise-max", type=int, default=10)
    parser.add_argument("--seed-count", type=int, default=3)
    parser.add_argument(
        "--basename",
        default="engineering15_six_config_gao_noise0to10_lmea20",
    )
    return parser.parse_args()


def _expected_tasks(args: argparse.Namespace) -> list[dict[str, object]]:
    tasks: list[dict[str, object]] = []
    for config in CONFIGS:
        for noise in range(int(args.noise_min), int(args.noise_max) + 1):
            for seed in range(int(args.seed_count)):
                noise_label = f"noise{noise:02d}"
                run_name = (
                    f"{args.run_name_prefix}{config['label']}_lmea20_"
                    f"{noise_label}_gao"
                )
                summary_path = (
                    Path(args.results_root)
                    / str(args.case)
                    / run_name
                    / f"seed_{seed:03d}"
                    / "joint_inverse_summary.json"
                )
                tasks.append(
                    {
                        "config_label": config["label"],
                        "ccd_config": config["display"],
                        "n_ccd": config["n_ccd"],
                        "noise_level": noise,
                        "noise_label": f"{noise:02d}%",
                        "seed_index": seed,
                        "run_name": run_name,
                        "summary_path": str(summary_path),
                        "completed": summary_path.exists(),
                    }
                )
    return tasks


def _as_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def _std(values: list[float]) -> float | None:
    if len(values) >= 2:
        return statistics.stdev(values)
    if len(values) == 1:
        return 0.0
    return None


def _noise_label(summary: dict[str, object], run_name: str) -> str:
    value = _as_float(summary.get("noise_level"))
    if value is not None:
        return f"{int(round(value)):02d}%"
    match = re.search(r"noise(\d+)", run_name)
    return f"{int(match.group(1)):02d}%" if match else "unknown"


def _noise_order(noise_label: str) -> int:
    match = re.search(r"\d+", noise_label)
    return int(match.group(0)) if match else 999


def _load_array(summary_path: Path, filename: str) -> np.ndarray:
    return np.load(summary_path.parent / filename)


def _layer_metrics(summary_path: Path) -> dict[str, float | None]:
    grid_xyz = _load_array(summary_path, "grid_xyz.npy").reshape(-1, 3)
    temp_true = _load_array(summary_path, "temperature_true_k.npy").reshape(-1)
    temp_recon = _load_array(summary_path, "temperature_reconstructed_k.npy").reshape(-1)
    ib_true = _load_array(summary_path, "ib_true.npy").reshape(-1)
    ib_recon = _load_array(summary_path, "ib_reconstructed.npy").reshape(-1)

    z = grid_xyz[:, 2]
    z_boundary = np.isclose(z, float(np.min(z))) | np.isclose(z, float(np.max(z)))
    z_interior = ~z_boundary
    temp_diff = temp_recon - temp_true
    ib_abs = np.abs(ib_recon - ib_true)

    def mean_abs(mask: np.ndarray, values: np.ndarray) -> float | None:
        return float(np.mean(np.abs(values[mask]))) if np.any(mask) else None

    return {
        "z_boundary_temperature_mae_k": mean_abs(z_boundary, temp_diff),
        "z_interior_temperature_mae_k": mean_abs(z_interior, temp_diff),
        "z_boundary_ib_mae": float(np.mean(ib_abs[z_boundary])) if np.any(z_boundary) else None,
        "z_interior_ib_mae": float(np.mean(ib_abs[z_interior])) if np.any(z_interior) else None,
    }


def _seed_index(summary_path: Path, summary: dict[str, object]) -> int | None:
    name = summary_path.parent.name
    if name.startswith("seed_") and name.split("_")[-1].isdigit():
        return int(name.split("_")[-1])
    value = summary.get("seed_index")
    return int(value) if isinstance(value, int) else None


def _seed_row(summary_path: Path) -> dict[str, object]:
    summary = load_json(summary_path)
    evaluation = summary["evaluation"]
    measurement = evaluation["measurement_fit"]
    ib = evaluation["ib_reconstruction"]
    temperature = evaluation["temperature_reconstruction"]
    run_name = str(summary.get("run_name", summary_path.parents[1].name))
    preset = str(summary.get("detector_preset", "unknown"))
    config = CONFIG_BY_PRESET.get(preset)
    if config is None:
        label_match = re.search(r"engineering15_(.+?)_lmea20_noise", run_name)
        config = CONFIG_BY_LABEL.get(label_match.group(1)) if label_match else None
    config_label = str(config["label"]) if config is not None else "unknown"
    display = str(config["display"]) if config is not None else preset
    n_ccd = int(config["n_ccd"]) if config is not None else None
    loss_weights = summary.get("loss_weights", {})
    if not isinstance(loss_weights, dict):
        loss_weights = {}

    measurement_count = summary.get("measurement_count", measurement.get("count"))
    noise_metadata = summary.get("measurement_metadata", {})
    if not isinstance(noise_metadata, dict):
        noise_metadata = {}
    return {
        "ccd_config": display,
        "config_label": config_label,
        "n_ccd": n_ccd,
        "noise_label": _noise_label(summary, run_name),
        "noise_level": summary.get("noise_level"),
        "noise_model": summary.get("noise_model"),
        "noise_seed": summary.get("noise_seed"),
        "measurement_noise_relative_l2": noise_metadata.get("inverse_noise_relative_l2"),
        "seed_index": _seed_index(summary_path, summary),
        "run_name": run_name,
        "quality_name": summary.get("quality_name"),
        "detector_preset": preset,
        "lambda_measurement": loss_weights.get("lambda_measurement"),
        "lambda_pde": loss_weights.get("lambda_pde"),
        "lambda_bc": loss_weights.get("lambda_bc"),
        "lambda_i_negative": loss_weights.get("lambda_i_negative"),
        "measurement_count": measurement_count,
        "training_seconds": summary.get("training_seconds"),
        "adam_steps_completed": summary.get("adam_steps_completed"),
        "lbfgs_logged_steps": summary.get("lbfgs_logged_steps"),
        "measurement_relative_l2": measurement.get("relative_l2"),
        "measurement_rmse": measurement.get("rmse"),
        "ib_relative_l2": ib.get("relative_l2"),
        "ib_rmse": ib.get("rmse"),
        "temperature_relative_l2": temperature.get("relative_l2"),
        "temperature_relative_rmse": temperature.get("relative_rmse"),
        "temperature_mean_relative_error": temperature.get("mean_relative_error"),
        "temperature_max_relative_error": temperature.get("max_relative_error"),
        "temperature_rmse_k": temperature.get("rmse_k"),
        "temperature_mean_abs_diff_k": temperature.get("mean_abs_diff_k"),
        "temperature_max_abs_diff_k": temperature.get("max_abs_diff_k"),
        **_layer_metrics(summary_path),
        "summary_path": str(summary_path),
    }


def _summary_paths(args: argparse.Namespace) -> Iterable[Path]:
    case_root = Path(args.results_root) / str(args.case)
    if not case_root.exists():
        return []
    return sorted(case_root.glob(f"{args.run_name_prefix}*/seed_*/joint_inverse_summary.json"))


def _aggregate_rows(seed_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in seed_rows:
        grouped[(str(row["noise_label"]), str(row["ccd_config"]))].append(row)

    out: list[dict[str, object]] = []
    for (noise_label, ccd_config), rows in sorted(
        grouped.items(),
        key=lambda item: (_noise_order(item[0][0]), CONFIG_ORDER.get(item[0][1], 99)),
    ):
        first = rows[0]
        row_out: dict[str, object] = {
            "noise_label": noise_label,
            "noise_level": first.get("noise_level"),
            "ccd_config": ccd_config,
            "config_label": first.get("config_label"),
            "n_ccd": first.get("n_ccd"),
            "seeds_completed": len(rows),
            "seed_indices": ",".join(str(row.get("seed_index")) for row in rows),
            "noise_model": first.get("noise_model"),
            "detector_preset": first.get("detector_preset"),
            "lambda_measurement": first.get("lambda_measurement"),
            "lambda_pde": first.get("lambda_pde"),
            "lambda_bc": first.get("lambda_bc"),
            "lambda_i_negative": first.get("lambda_i_negative"),
        }
        for field in ("measurement_noise_relative_l2", *METRIC_FIELDS):
            values = [
                number
                for number in (_as_float(row.get(field)) for row in rows)
                if number is not None
            ]
            row_out[f"{field}_mean"] = _mean(values)
            row_out[f"{field}_std"] = _std(values)
        out.append(row_out)
    return out


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: object, digits: int = 5) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _write_markdown(
    path: Path,
    aggregate_rows: list[dict[str, object]],
    missing_rows: list[dict[str, object]],
    *,
    expected_count: int,
    seed_count: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    completed = expected_count - len(missing_rows)
    headers = [
        "noise_label",
        "ccd_config",
        "n_ccd",
        "seeds_completed",
        "measurement_noise_relative_l2_mean",
        "temperature_rmse_k_mean",
        "temperature_rmse_k_std",
        "temperature_relative_l2_mean",
        "temperature_mean_abs_diff_k_mean",
        "ib_relative_l2_mean",
        "measurement_relative_l2_mean",
    ]
    lines = [
        "# Engineering-15 Six-Configuration Gao Noise 0-10 Summary",
        "",
        "Fixed factors: TH_A pure absorption, forward-PINN detector measurements, 30x30 directions, I-network 4x64 swish, Ib grid 12x12x12, Gao multiplicative measurement noise.",
        "",
        f"- Expected runs: `{expected_count}`",
        f"- Completed runs: `{completed}`",
        f"- Missing runs: `{len(missing_rows)}`",
        f"- Expected seeds per point: `{seed_count}`",
        f"- Loss weights: `lambda_measurement=20`, `lambda_pde=0.25`, `lambda_bc=0.5`, `lambda_i_negative=0.05`",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in aggregate_rows:
        lines.append("| " + " | ".join(_fmt(row.get(header)) for header in headers) + " |")

    if missing_rows:
        lines.extend(["", "## Missing Runs", ""])
        lines.append("| noise_label | ccd_config | seed_index | run_name | summary_path |")
        lines.append("| --- | --- | ---: | --- | --- |")
        for row in missing_rows:
            lines.append(
                "| "
                + " | ".join(
                    str(row.get(key, ""))
                    for key in ("noise_label", "ccd_config", "seed_index", "run_name", "summary_path")
                )
                + " |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    expected = _expected_tasks(args)
    missing = [row for row in expected if not row["completed"]]
    paths = list(_summary_paths(args))
    if not paths:
        raise FileNotFoundError(f"No joint_inverse_summary.json files found under {args.results_root}.")
    seed_rows = [_seed_row(path) for path in paths]
    aggregate_rows = _aggregate_rows(seed_rows)
    output_dir = Path(args.output_dir)
    basename = str(args.basename)
    seed_csv = output_dir / f"{basename}_seed_rows.csv"
    summary_csv = output_dir / f"{basename}_summary.csv"
    missing_csv = output_dir / f"{basename}_missing_runs.csv"
    markdown = output_dir / f"{basename}_summary.md"
    _write_csv(seed_csv, seed_rows)
    _write_csv(summary_csv, aggregate_rows)
    if missing:
        _write_csv(missing_csv, missing)
    else:
        missing_csv.parent.mkdir(parents=True, exist_ok=True)
        missing_csv.write_text("status\ncomplete\n", encoding="utf-8")
    _write_markdown(
        markdown,
        aggregate_rows,
        missing,
        expected_count=len(expected),
        seed_count=int(args.seed_count),
    )
    print(f"seed_csv: {seed_csv}")
    print(f"summary_csv: {summary_csv}")
    print(f"missing_csv: {missing_csv}")
    print(f"markdown: {markdown}")
    print(f"seed_rows={len(seed_rows)} aggregate_rows={len(aggregate_rows)} missing={len(missing)}")


if __name__ == "__main__":
    main()
