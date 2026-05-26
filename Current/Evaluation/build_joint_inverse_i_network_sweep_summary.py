"""Summarize the pure-absorption joint-inverse I-network capacity sweep."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from Current.Utils.io_formats import load_json


METRIC_FIELDS = (
    "training_seconds",
    "adam_steps_completed",
    "lbfgs_logged_steps",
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
)


def _mlp_parameter_count(input_dim: int, output_dim: int, hidden_layers: int, neurons: int) -> int:
    return (
        (input_dim + 1) * neurons
        + max(hidden_layers - 1, 0) * (neurons + 1) * neurons
        + (neurons + 1) * output_dim
    )


def _summary_paths(results_root: Path, case_name: str, run_name_prefix: str) -> Iterable[Path]:
    case_root = results_root / case_name
    if not case_root.exists():
        return []
    return sorted(case_root.glob(f"{run_name_prefix}*/seed_*/joint_inverse_summary.json"))


def _get_nested(mapping: dict[str, object], *keys: str) -> object:
    current: object = mapping
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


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


def _seed_row(summary_path: Path) -> dict[str, object]:
    summary = load_json(summary_path)
    evaluation = summary["evaluation"]
    quality = summary.get("quality_preset", {})
    seed_dir_name = summary_path.parent.name
    seed_index = (
        int(seed_dir_name.split("_")[-1])
        if seed_dir_name.startswith("seed_") and seed_dir_name.split("_")[-1].isdigit()
        else summary.get("seed_index")
    )
    hidden_layers = int(quality.get("intensity_hidden_layers", summary.get("intensity_hidden_layers", 0)))
    neurons = int(quality.get("intensity_neurons", summary.get("intensity_neurons", 0)))
    ib_grid_shape = quality.get("ib_grid_shape", summary.get("ib_grid_shape"))
    ib_grid_points = (
        int(ib_grid_shape[0]) * int(ib_grid_shape[1]) * int(ib_grid_shape[2])
        if isinstance(ib_grid_shape, (list, tuple)) and len(ib_grid_shape) == 3
        else None
    )
    measurement_fit = evaluation["measurement_fit"]
    ib_reconstruction = evaluation["ib_reconstruction"]
    temperature_reconstruction = evaluation["temperature_reconstruction"]
    return {
        "architecture": f"{hidden_layers}x{neurons}",
        "intensity_hidden_layers": hidden_layers,
        "intensity_neurons": neurons,
        "intensity_parameter_count": _mlp_parameter_count(5, 1, hidden_layers, neurons),
        "ib_grid_shape": "x".join(str(v) for v in ib_grid_shape) if ib_grid_shape else "NA",
        "ib_grid_points": ib_grid_points,
        "run_name": summary.get("run_name", summary_path.parents[1].name),
        "quality_name": summary.get("quality_name", "unknown"),
        "seed_index": seed_index,
        "seed": summary.get("seed"),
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
        "summary_path": str(summary_path),
    }


def _mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def _std(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) >= 2 else 0.0 if len(values) == 1 else None


def _aggregate_rows(seed_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in seed_rows:
        grouped[str(row["architecture"])].append(row)

    aggregate_rows: list[dict[str, object]] = []
    for architecture, rows in sorted(
        grouped.items(),
        key=lambda item: (
            int(item[0].split("x")[0]),
            int(item[0].split("x")[1]),
        ),
    ):
        first = rows[0]
        aggregate: dict[str, object] = {
            "architecture": architecture,
            "seeds_completed": len(rows),
            "seed_indices": ",".join(str(row.get("seed_index")) for row in rows),
            "intensity_hidden_layers": first["intensity_hidden_layers"],
            "intensity_neurons": first["intensity_neurons"],
            "intensity_parameter_count": first["intensity_parameter_count"],
            "ib_grid_shape": first["ib_grid_shape"],
            "ib_grid_points": first["ib_grid_points"],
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
        "architecture",
        "seeds_completed",
        "intensity_parameter_count",
        "temperature_rmse_k_mean",
        "temperature_rmse_k_std",
        "temperature_relative_l2_mean",
        "ib_relative_l2_mean",
        "measurement_relative_l2_mean",
        "training_seconds_mean",
    ]
    lines = [
        "# Joint Inverse I-Network Capacity Sweep",
        "",
        "Fixed factors: pure absorption, CCD 12DET 30x30, independent ray-integral reference data, Ib grid 12x12x12, v67 inverse sampling/loss/optimizer settings.",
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
            "- Use temperature_relative_l2_mean and ib_relative_l2_mean to check whether lower RMSE is physically consistent.",
            "- If measurement_relative_l2_mean improves while temperature metrics worsen, the I-network is likely absorbing data/PDE constraints without improving Ib identifiability.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate three-seed joint inverse runs for the I-network capacity sweep."
    )
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--case", default="TH_A_PureAbsorption")
    parser.add_argument("--run-name-prefix", default="joint_v67_i")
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
