"""Summarize forward-PINN-measurement CCD resolution sweep results."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_ROOT = REPO_ROOT / "Results" / "Chapter5_Inverse_ForwardPINNResolutionSweep"
DEFAULT_REPORT_DIR = REPO_ROOT / "Reports" / "Chapter5_Inverse"


def _extract_resolution(run_name: str, detector_preset: str) -> int | None:
    for text in (run_name, detector_preset):
        match = re.search(r"_(\d+)x\1_", str(text))
        if match:
            return int(match.group(1))
    return None


def _load_rows(results_root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for summary_path in sorted(results_root.rglob("joint_inverse_summary.json")):
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        evaluation = data.get("evaluation", {})
        measurement = evaluation.get("measurement_fit", {})
        ib = evaluation.get("ib_reconstruction", {})
        temperature = evaluation.get("temperature_reconstruction", {})
        detector_preset = str(data.get("detector_preset", ""))
        run_name = str(data.get("run_name", ""))
        resolution = _extract_resolution(run_name, detector_preset)
        if resolution is None:
            continue
        rows.append(
            {
                "resolution": resolution,
                "run_name": run_name,
                "seed": int(data.get("seed", -1)),
                "seed_dir": summary_path.parent.name,
                "detector_preset": detector_preset,
                "reference_name": data.get("reference_name"),
                "measurement_source": data.get("measurement_metadata", {}).get("inverse_measurement_source"),
                "measurement_count": int(data.get("measurement_count", 0)),
                "ib_representation": data.get("ib_representation"),
                "ib_grid_shape": "x".join(str(v) for v in data.get("ib_grid_shape", []) or []),
                "training_seconds": float(data.get("training_seconds", np.nan)),
                "adam_steps": int(data.get("adam_steps_completed", 0)),
                "lbfgs_steps": int(data.get("lbfgs_logged_steps", 0)),
                "measurement_relative_l2": float(measurement.get("relative_l2", np.nan)),
                "measurement_rmse": float(measurement.get("rmse", np.nan)),
                "ib_relative_l2": float(ib.get("relative_l2", np.nan)),
                "ib_rmse": float(ib.get("rmse", np.nan)),
                "temperature_relative_l2": float(temperature.get("relative_l2", np.nan)),
                "temperature_rmse_k": float(temperature.get("rmse_k", np.nan)),
                "temperature_mean_abs_diff_k": float(temperature.get("mean_abs_diff_k", np.nan)),
                "temperature_max_abs_diff_k": float(temperature.get("max_abs_diff_k", np.nan)),
                "summary_path": str(summary_path),
            }
        )
    return rows


def _mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _std(values: list[float]) -> float:
    values_array = np.asarray(values, dtype=np.float64)
    if values_array.size <= 1:
        return 0.0
    return float(np.std(values_array, ddof=1))


def _aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[int, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(int(row["resolution"]), []).append(row)
    aggregate_rows: list[dict[str, object]] = []
    metric_names = (
        "measurement_relative_l2",
        "measurement_rmse",
        "ib_relative_l2",
        "ib_rmse",
        "temperature_relative_l2",
        "temperature_rmse_k",
        "temperature_mean_abs_diff_k",
        "temperature_max_abs_diff_k",
        "training_seconds",
    )
    for resolution, group in sorted(grouped.items()):
        aggregate: dict[str, object] = {
            "resolution": resolution,
            "completed_seeds": len(group),
            "measurement_count": int(group[0]["measurement_count"]),
            "ib_representation": group[0]["ib_representation"],
            "ib_grid_shape": group[0]["ib_grid_shape"],
        }
        for metric_name in metric_names:
            values = [float(row[metric_name]) for row in group]
            aggregate[f"{metric_name}_mean"] = _mean(values)
            aggregate[f"{metric_name}_std"] = _std(values)
        aggregate_rows.append(aggregate)
    return aggregate_rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _trend_note(aggregate_rows: list[dict[str, object]]) -> str:
    if not aggregate_rows:
        return "No completed runs were found."
    best = min(aggregate_rows, key=lambda row: float(row["temperature_rmse_k_mean"]))
    sorted_rows = sorted(aggregate_rows, key=lambda row: int(row["resolution"]))
    lowest = sorted_rows[0]
    highest = sorted_rows[-1]
    if int(best["resolution"]) == int(lowest["resolution"]):
        return (
            "The best completed resolution is at the lower sweep boundary. "
            "This suggests a possible optimum below 20x20 or, more conservatively, "
            "that larger direction grids are not beneficial under the current model."
        )
    if int(best["resolution"]) == int(highest["resolution"]):
        return (
            "The best completed resolution is at the upper sweep boundary. "
            "This suggests a possible optimum above 70x70 and justifies extending "
            "the sweep upward if runtime is acceptable."
        )
    return "The best completed resolution is inside the 20x20-70x70 sweep range."


def summarize(*, results_root: Path, report_dir: Path, output_stem: str) -> dict[str, object]:
    rows = _load_rows(results_root)
    aggregate_rows = _aggregate(rows)
    report_dir.mkdir(parents=True, exist_ok=True)
    per_seed_csv = report_dir / f"{output_stem}_per_seed.csv"
    aggregate_csv = report_dir / f"{output_stem}_aggregate.csv"
    json_path = report_dir / f"{output_stem}.json"
    md_path = report_dir / f"{output_stem}.md"
    _write_csv(per_seed_csv, rows)
    _write_csv(aggregate_csv, aggregate_rows)

    best = (
        min(aggregate_rows, key=lambda row: float(row["temperature_rmse_k_mean"]))
        if aggregate_rows
        else None
    )
    payload = {
        "results_root": str(results_root),
        "completed_runs": len(rows),
        "completed_resolution_count": len(aggregate_rows),
        "aggregate_rows": aggregate_rows,
        "best_by_temperature_rmse_k": best,
        "trend_note": _trend_note(aggregate_rows),
        "per_seed_csv": str(per_seed_csv),
        "aggregate_csv": str(aggregate_csv),
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Forward-PINN Measurement Resolution Sweep",
        "",
        f"- Results root: `{results_root}`",
        f"- Completed runs: `{len(rows)}`",
        f"- Trend note: {payload['trend_note']}",
        "",
        "| Resolution | Seeds | Rays | T RMSE mean K | T RMSE std K | T relL2 mean | Ib relL2 mean | Meas relL2 mean | Time mean s |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate_rows:
        lines.append(
            "| "
            f"{int(row['resolution'])}x{int(row['resolution'])} | "
            f"{int(row['completed_seeds'])} | "
            f"{int(row['measurement_count'])} | "
            f"{float(row['temperature_rmse_k_mean']):.3f} | "
            f"{float(row['temperature_rmse_k_std']):.3f} | "
            f"{float(row['temperature_relative_l2_mean']):.6f} | "
            f"{float(row['ib_relative_l2_mean']):.6f} | "
            f"{float(row['measurement_relative_l2_mean']):.6f} | "
            f"{float(row['training_seconds_mean']):.1f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload["summary_json"] = str(json_path)
    payload["summary_md"] = str(md_path)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--output-stem",
        default="forwardpinn_18ccd_resolution_sweep_noise00_grid12_i4x64_summary",
    )
    args = parser.parse_args()
    payload = summarize(
        results_root=args.results_root.resolve(),
        report_dir=args.report_dir.resolve(),
        output_stem=str(args.output_stem),
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
