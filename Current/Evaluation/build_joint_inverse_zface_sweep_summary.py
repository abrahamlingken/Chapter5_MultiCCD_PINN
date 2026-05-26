"""Summarize z-face detector additions for pure-absorption joint inverse runs."""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

from Current.Utils.io_formats import load_json


METRIC_FIELDS = (
    "training_seconds",
    "adam_steps_completed",
    "lbfgs_logged_steps",
    "measurement_count",
    "measurement_relative_l2",
    "measurement_mean_relative_error",
    "measurement_rmse",
    "ib_relative_l2",
    "ib_mean_relative_error",
    "ib_rmse",
    "temperature_relative_l2",
    "temperature_mean_relative_error",
    "temperature_max_relative_error",
    "temperature_rmse_k",
    "temperature_mean_abs_diff_k",
    "z_boundary_temperature_mae_k",
    "z_boundary_temperature_rmse_k",
    "z_boundary_temperature_max_abs_k",
    "z_boundary_temperature_mean_signed_k",
    "z_boundary_ib_mae",
    "z_interior_temperature_mae_k",
    "z_interior_temperature_rmse_k",
    "z_interior_ib_mae",
    "center_xy_z_boundary_temperature_mae_k",
    "center_xy_z_boundary_ib_mae",
)


def _summary_paths(results_root: Path, case_name: str, run_name_prefix: str) -> Iterable[Path]:
    case_root = results_root / case_name
    if not case_root.exists():
        return []
    return sorted(case_root.glob(f"{run_name_prefix}*/seed_*/joint_inverse_summary.json"))


def _as_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def _std(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) >= 2 else 0.0 if len(values) == 1 else None


def _parse_seed_index(summary_path: Path, summary: dict[str, object]) -> int | None:
    seed_dir_name = summary_path.parent.name
    if seed_dir_name.startswith("seed_") and seed_dir_name.split("_")[-1].isdigit():
        return int(seed_dir_name.split("_")[-1])
    seed_value = summary.get("seed_index")
    return int(seed_value) if isinstance(seed_value, int) else None


def _strategy_from_preset(preset_name: str) -> str:
    if "ZCENTER" in preset_name:
        return "Z_CENTER_0.5"
    if "ZDIAG0208" in preset_name:
        return "Z_DIAG_0.2_0.8"
    if "ZDIAG020508" in preset_name:
        return "Z_DIAG_0.2_0.5_0.8"
    return preset_name


def _detector_count_from_preset(preset_name: str, measurement_count: object) -> int | None:
    match = re.search(r"_(\d+)DET_", preset_name)
    if match:
        return int(match.group(1))
    count = _as_float(measurement_count)
    if count is not None:
        return int(round(count / 900.0))
    return None


def _load_array(summary_path: Path, filename: str) -> np.ndarray:
    return np.load(summary_path.parent / filename)


def _layer_metrics(summary_path: Path) -> dict[str, float | None]:
    grid_xyz = _load_array(summary_path, "grid_xyz.npy").reshape(-1, 3)
    temp_true = _load_array(summary_path, "temperature_true_k.npy").reshape(-1)
    temp_recon = _load_array(summary_path, "temperature_reconstructed_k.npy").reshape(-1)
    ib_true = _load_array(summary_path, "ib_true.npy").reshape(-1)
    ib_recon = _load_array(summary_path, "ib_reconstructed.npy").reshape(-1)

    if not (
        len(grid_xyz)
        == len(temp_true)
        == len(temp_recon)
        == len(ib_true)
        == len(ib_recon)
    ):
        raise ValueError(f"Array length mismatch in {summary_path.parent}")

    z_values = grid_xyz[:, 2]
    x_values = grid_xyz[:, 0]
    y_values = grid_xyz[:, 1]
    z_min = float(np.min(z_values))
    z_max = float(np.max(z_values))
    x_unique = np.unique(np.round(x_values, 12))
    y_unique = np.unique(np.round(y_values, 12))
    x_mid_low = x_unique[len(x_unique) // 3]
    x_mid_high = x_unique[(2 * len(x_unique)) // 3]
    y_mid_low = y_unique[len(y_unique) // 3]
    y_mid_high = y_unique[(2 * len(y_unique)) // 3]

    z_boundary_mask = np.isclose(z_values, z_min) | np.isclose(z_values, z_max)
    z_interior_mask = ~z_boundary_mask
    center_xy_mask = (
        (x_values >= x_mid_low)
        & (x_values <= x_mid_high)
        & (y_values >= y_mid_low)
        & (y_values <= y_mid_high)
    )
    center_xy_z_boundary_mask = z_boundary_mask & center_xy_mask

    temp_diff = temp_recon - temp_true
    temp_abs = np.abs(temp_diff)
    ib_abs = np.abs(ib_recon - ib_true)

    def mean_abs(mask: np.ndarray, values: np.ndarray) -> float | None:
        return float(np.mean(np.abs(values[mask]))) if np.any(mask) else None

    def rmse(mask: np.ndarray, values: np.ndarray) -> float | None:
        return float(np.sqrt(np.mean(np.square(values[mask])))) if np.any(mask) else None

    def max_abs(mask: np.ndarray, values: np.ndarray) -> float | None:
        return float(np.max(np.abs(values[mask]))) if np.any(mask) else None

    def mean_signed(mask: np.ndarray, values: np.ndarray) -> float | None:
        return float(np.mean(values[mask])) if np.any(mask) else None

    return {
        "z_boundary_temperature_mae_k": mean_abs(z_boundary_mask, temp_diff),
        "z_boundary_temperature_rmse_k": rmse(z_boundary_mask, temp_diff),
        "z_boundary_temperature_max_abs_k": max_abs(z_boundary_mask, temp_diff),
        "z_boundary_temperature_mean_signed_k": mean_signed(z_boundary_mask, temp_diff),
        "z_boundary_ib_mae": float(np.mean(ib_abs[z_boundary_mask])) if np.any(z_boundary_mask) else None,
        "z_interior_temperature_mae_k": mean_abs(z_interior_mask, temp_diff),
        "z_interior_temperature_rmse_k": rmse(z_interior_mask, temp_diff),
        "z_interior_ib_mae": float(np.mean(ib_abs[z_interior_mask])) if np.any(z_interior_mask) else None,
        "center_xy_z_boundary_temperature_mae_k": mean_abs(center_xy_z_boundary_mask, temp_diff),
        "center_xy_z_boundary_ib_mae": (
            float(np.mean(ib_abs[center_xy_z_boundary_mask]))
            if np.any(center_xy_z_boundary_mask)
            else None
        ),
    }


def _seed_row(summary_path: Path) -> dict[str, object]:
    summary = load_json(summary_path)
    evaluation = summary["evaluation"]
    measurement_fit = evaluation["measurement_fit"]
    ib_reconstruction = evaluation["ib_reconstruction"]
    temperature_reconstruction = evaluation["temperature_reconstruction"]
    preset_name = str(summary.get("detector_preset", "unknown"))
    measurement_count = summary.get("measurement_count", measurement_fit.get("count"))
    layer_metrics = _layer_metrics(summary_path)

    return {
        "strategy": _strategy_from_preset(preset_name),
        "detector_preset": preset_name,
        "n_detectors": _detector_count_from_preset(preset_name, measurement_count),
        "directions_per_detector": "30x30",
        "measurement_count": measurement_count,
        "run_name": summary.get("run_name", summary_path.parents[1].name),
        "quality_name": summary.get("quality_name", "unknown"),
        "seed_index": _parse_seed_index(summary_path, summary),
        "seed": summary.get("seed"),
        "device": summary.get("device"),
        "training_seconds": summary.get("training_seconds"),
        "adam_steps_completed": summary.get("adam_steps_completed"),
        "lbfgs_logged_steps": summary.get("lbfgs_logged_steps"),
        "n_coll": summary.get("n_coll"),
        "n_boundary": summary.get("n_boundary"),
        "measurement_batch_size": summary.get("measurement_batch_size"),
        "measurement_relative_l2": measurement_fit.get("relative_l2"),
        "measurement_mean_relative_error": measurement_fit.get("mean_relative_error"),
        "measurement_rmse": measurement_fit.get("rmse"),
        "ib_relative_l2": ib_reconstruction.get("relative_l2"),
        "ib_mean_relative_error": ib_reconstruction.get("mean_relative_error"),
        "ib_rmse": ib_reconstruction.get("rmse"),
        "temperature_relative_l2": temperature_reconstruction.get("relative_l2"),
        "temperature_mean_relative_error": temperature_reconstruction.get("mean_relative_error"),
        "temperature_max_relative_error": temperature_reconstruction.get("max_relative_error"),
        "temperature_rmse_k": temperature_reconstruction.get("rmse_k"),
        "temperature_mean_abs_diff_k": temperature_reconstruction.get("mean_abs_diff_k"),
        **layer_metrics,
        "summary_path": str(summary_path),
    }


def _aggregate_rows(seed_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in seed_rows:
        grouped[str(row["strategy"])].append(row)

    order = {
        "Z_CENTER_0.5": 0,
        "Z_DIAG_0.2_0.8": 1,
        "Z_DIAG_0.2_0.5_0.8": 2,
    }
    aggregate_rows: list[dict[str, object]] = []
    for strategy, rows in sorted(grouped.items(), key=lambda item: order.get(item[0], 99)):
        first = rows[0]
        aggregate: dict[str, object] = {
            "strategy": strategy,
            "detector_preset": first["detector_preset"],
            "seeds_completed": len(rows),
            "seed_indices": ",".join(str(row.get("seed_index")) for row in rows),
            "n_detectors": first["n_detectors"],
            "directions_per_detector": first["directions_per_detector"],
            "measurement_count": first["measurement_count"],
            "n_coll": first["n_coll"],
            "n_boundary": first["n_boundary"],
            "measurement_batch_size": first["measurement_batch_size"],
        }
        for field in METRIC_FIELDS:
            values = [
                number
                for number in (_as_float(row.get(field)) for row in rows)
                if number is not None
            ]
            aggregate[f"{field}_mean"] = _mean(values)
            aggregate[f"{field}_std"] = _std(values)
        aggregate_rows.append(aggregate)
    return aggregate_rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: object, digits: int = 6) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _write_markdown(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "strategy",
        "n_detectors",
        "measurement_count",
        "seeds_completed",
        "temperature_rmse_k_mean",
        "temperature_rmse_k_std",
        "z_boundary_temperature_mae_k_mean",
        "z_interior_temperature_mae_k_mean",
        "ib_relative_l2_mean",
        "measurement_relative_l2_mean",
        "training_seconds_mean",
    ]
    lines = [
        "# Joint Inverse Z-Face Detector Sweep",
        "",
        "Fixed factors: pure absorption, 30x30 directions per detector, independent ray-integral reference data, v67 inverse settings, I-network 4x64, Ib grid 12x12x12.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(header)) for header in headers) + " |")
    lines.extend(
        [
            "",
            "Interpretation guide:",
            "- Primary metric: temperature_rmse_k_mean; lower is better.",
            "- z_boundary_temperature_mae_k_mean isolates the previous top/bottom z-boundary error bottleneck.",
            "- If measurement_relative_l2_mean worsens slightly while temperature and Ib metrics improve, the added z-face rays are improving identifiability rather than merely overfitting detector data.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate three-seed joint inverse runs for z-face detector additions."
    )
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--case", default="TH_A_PureAbsorption")
    parser.add_argument("--run-name-prefix", default="joint_v67_i4x64_grid12_ccd30_z")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-seed-csv", required=True)
    parser.add_argument("--output-md", required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    summary_paths = list(_summary_paths(Path(args.results_root), str(args.case), str(args.run_name_prefix)))
    if not summary_paths:
        raise FileNotFoundError(
            f"No joint_inverse_summary.json files found under {args.results_root}/{args.case} "
            f"with run-name prefix {args.run_name_prefix!r}."
        )
    seed_rows = [_seed_row(path) for path in summary_paths]
    aggregate_rows = _aggregate_rows(seed_rows)
    _write_csv(Path(args.output_seed_csv), seed_rows)
    _write_csv(Path(args.output_csv), aggregate_rows)
    _write_markdown(Path(args.output_md), aggregate_rows)
    print(args.output_seed_csv)
    print(args.output_csv)
    print(args.output_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
