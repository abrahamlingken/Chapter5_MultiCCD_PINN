"""Summarize CCD-configuration inverse runs across measurement-noise levels."""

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


CCD_LABELS = {
    "GI_CURRENT18_CCD28_30x30_FOV120_BOUNDARY": "CCD(2)(8)",
    "GI_CURRENT18_CCD123789_30x30_FOV120_BOUNDARY": "CCD(1)(2)(3)(7)(8)(9)",
    "GI_CURRENT18_CCD25811_30x30_FOV120_BOUNDARY": "CCD(2)(5)(8)(11)",
    "GI_HIGH_INFO_12DET_30x30_FOV120_BOUNDARY": "12 side CCDs",
    "GI_CURRENT18_CCD258111417_30x30_FOV120_BOUNDARY": "CCD(2)(5)(8)(11)(14)(17)",
    "GI_HIGH_INFO_18DET_30x30_FOV120_ZDIAG020508_BOUNDARY": "18 CCDs",
}

CCD_ORDER = {
    "CCD(2)(8)": 0,
    "CCD(1)(2)(3)(7)(8)(9)": 1,
    "CCD(2)(5)(8)(11)": 2,
    "12 side CCDs": 3,
    "CCD(2)(5)(8)(11)(14)(17)": 4,
    "18 CCDs": 5,
}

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
    "temperature_relative_rmse",
    "temperature_mean_relative_error",
    "temperature_max_relative_error",
    "temperature_rmse_k",
    "temperature_mean_abs_diff_k",
    "temperature_max_abs_diff_k",
    "z_boundary_temperature_mae_k",
    "z_boundary_temperature_rmse_k",
    "z_boundary_temperature_max_abs_k",
    "z_interior_temperature_mae_k",
    "z_interior_temperature_rmse_k",
    "z_boundary_ib_mae",
    "z_interior_ib_mae",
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


def _noise_label(summary: dict[str, object], run_name: str) -> str:
    noise_level = _as_float(summary.get("noise_level"))
    if noise_level is not None:
        if noise_level >= 1.0:
            return f"{int(round(noise_level)):02d}%"
        return f"{int(round(noise_level * 100)):02d}%"
    match = re.search(r"noise(\d+)", run_name)
    return f"{int(match.group(1)):02d}%" if match else "unknown"


def _noise_order(noise_label: str) -> int:
    match = re.search(r"\d+", noise_label)
    return int(match.group(0)) if match else 999


def _seed_index(summary_path: Path, summary: dict[str, object]) -> int | None:
    name = summary_path.parent.name
    if name.startswith("seed_") and name.split("_")[-1].isdigit():
        return int(name.split("_")[-1])
    value = summary.get("seed_index")
    return int(value) if isinstance(value, int) else None


def _detector_count(preset_name: str, measurement_count: object) -> int | None:
    match = re.search(r"_(\d+)DET_", preset_name)
    if match:
        return int(match.group(1))
    count = _as_float(measurement_count)
    return int(round(count / 900.0)) if count is not None else None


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

    def rmse(mask: np.ndarray, values: np.ndarray) -> float | None:
        return float(np.sqrt(np.mean(np.square(values[mask])))) if np.any(mask) else None

    def max_abs(mask: np.ndarray, values: np.ndarray) -> float | None:
        return float(np.max(np.abs(values[mask]))) if np.any(mask) else None

    return {
        "z_boundary_temperature_mae_k": mean_abs(z_boundary, temp_diff),
        "z_boundary_temperature_rmse_k": rmse(z_boundary, temp_diff),
        "z_boundary_temperature_max_abs_k": max_abs(z_boundary, temp_diff),
        "z_interior_temperature_mae_k": mean_abs(z_interior, temp_diff),
        "z_interior_temperature_rmse_k": rmse(z_interior, temp_diff),
        "z_boundary_ib_mae": float(np.mean(ib_abs[z_boundary])) if np.any(z_boundary) else None,
        "z_interior_ib_mae": float(np.mean(ib_abs[z_interior])) if np.any(z_interior) else None,
    }


def _seed_row(summary_path: Path) -> dict[str, object]:
    summary = load_json(summary_path)
    evaluation = summary["evaluation"]
    measurement_fit = evaluation["measurement_fit"]
    ib_reconstruction = evaluation["ib_reconstruction"]
    temperature_reconstruction = evaluation["temperature_reconstruction"]
    preset_name = str(summary.get("detector_preset", "unknown"))
    run_name = str(summary.get("run_name", summary_path.parents[1].name))
    measurement_count = summary.get("measurement_count", measurement_fit.get("count"))

    return {
        "ccd_config": CCD_LABELS.get(preset_name, preset_name),
        "noise_label": _noise_label(summary, run_name),
        "noise_level": summary.get("noise_level"),
        "noise_model": summary.get("noise_model"),
        "noise_seed": summary.get("noise_seed"),
        "run_name": run_name,
        "n_ccd": _detector_count(preset_name, measurement_count),
        "seed_index": _seed_index(summary_path, summary),
        "device": summary.get("device"),
        "quality_name": summary.get("quality_name", "unknown"),
        "detector_preset": preset_name,
        "activation": summary.get("activation"),
        "measurement_count": measurement_count,
        "training_seconds": summary.get("training_seconds"),
        "adam_steps_completed": summary.get("adam_steps_completed"),
        "lbfgs_logged_steps": summary.get("lbfgs_logged_steps"),
        "measurement_relative_l2": measurement_fit.get("relative_l2"),
        "measurement_mean_relative_error": measurement_fit.get("mean_relative_error"),
        "measurement_rmse": measurement_fit.get("rmse"),
        "ib_relative_l2": ib_reconstruction.get("relative_l2"),
        "ib_mean_relative_error": ib_reconstruction.get("mean_relative_error"),
        "ib_rmse": ib_reconstruction.get("rmse"),
        "temperature_relative_l2": temperature_reconstruction.get("relative_l2"),
        "temperature_relative_rmse": temperature_reconstruction.get("relative_rmse"),
        "temperature_mean_relative_error": temperature_reconstruction.get("mean_relative_error"),
        "temperature_max_relative_error": temperature_reconstruction.get("max_relative_error"),
        "temperature_rmse_k": temperature_reconstruction.get("rmse_k"),
        "temperature_mean_abs_diff_k": temperature_reconstruction.get("mean_abs_diff_k"),
        "temperature_max_abs_diff_k": temperature_reconstruction.get("max_abs_diff_k"),
        **_layer_metrics(summary_path),
        "summary_path": str(summary_path),
    }


def _aggregate_rows(seed_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in seed_rows:
        grouped[(str(row["noise_label"]), str(row["ccd_config"]))].append(row)

    rows_out: list[dict[str, object]] = []
    for (noise_label, ccd_config), rows in sorted(
        grouped.items(), key=lambda item: (_noise_order(item[0][0]), CCD_ORDER.get(item[0][1], 99))
    ):
        first = rows[0]
        aggregate: dict[str, object] = {
            "noise_label": noise_label,
            "ccd_config": ccd_config,
            "n_ccd": first["n_ccd"],
            "seeds_completed": len(rows),
            "seed_indices": ",".join(str(row.get("seed_index")) for row in rows),
            "noise_level": first["noise_level"],
            "noise_model": first["noise_model"],
            "noise_seed": first["noise_seed"],
            "detector_preset": first["detector_preset"],
            "measurement_count_mean": _mean([float(row["measurement_count"]) for row in rows]),
        }
        for field in METRIC_FIELDS:
            values = [
                number for number in (_as_float(row.get(field)) for row in rows)
                if number is not None
            ]
            aggregate[f"{field}_mean"] = _mean(values)
            aggregate[f"{field}_std"] = _std(values)
        rows_out.append(aggregate)
    return rows_out


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: object, digits: int = 5) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _write_markdown(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "noise_label",
        "ccd_config",
        "n_ccd",
        "seeds_completed",
        "temperature_rmse_k_mean",
        "temperature_rmse_k_std",
        "temperature_relative_l2_mean",
        "ib_relative_l2_mean",
        "measurement_relative_l2_mean",
        "z_boundary_temperature_mae_k_mean",
    ]
    lines = [
        "# CCD Configuration Noise Sweep",
        "",
        "Fixed factors: TH_A pure absorption, forward-PINN-predicted detector measurements, 30x30 directions, I-network 4x64 swish, Ib grid 12x12x12, Gao multiplicative measurement noise.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(header)) for header in headers) + " |")
    path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        default="Results/Chapter5_Inverse_CCDConfigSweep_ForwardPINNNoise",
    )
    parser.add_argument("--case", default="TH_A_PureAbsorption")
    parser.add_argument(
        "--run-name-prefix",
        default="joint_v67_i4x64_grid12_forwardpinn_current18_",
    )
    parser.add_argument(
        "--output-seed-csv",
        default="Reports/Chapter5_Inverse/ccd_config_forwardpinn_noise_sweep_18pool_grid12_i4x64_ibsmooth0_seed_rows.csv",
    )
    parser.add_argument(
        "--output-csv",
        default="Reports/Chapter5_Inverse/ccd_config_forwardpinn_noise_sweep_18pool_grid12_i4x64_ibsmooth0_summary.csv",
    )
    parser.add_argument(
        "--output-md",
        default="Reports/Chapter5_Inverse/ccd_config_forwardpinn_noise_sweep_18pool_grid12_i4x64_ibsmooth0_summary.md",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    paths = list(_summary_paths(Path(args.results_root), args.case, args.run_name_prefix))
    if not paths:
        raise FileNotFoundError("No joint_inverse_summary.json files found for CCD config sweep.")
    seed_rows = [_seed_row(path) for path in paths]
    aggregate_rows = _aggregate_rows(seed_rows)
    _write_csv(Path(args.output_seed_csv), seed_rows)
    _write_csv(Path(args.output_csv), aggregate_rows)
    _write_markdown(Path(args.output_md), aggregate_rows)
    print(args.output_seed_csv)
    print(args.output_csv)
    print(args.output_md)
    print(f"seed_rows={len(seed_rows)} aggregate_rows={len(aggregate_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
