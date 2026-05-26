"""Build a compact scale-vs-accuracy comparison table for joint inverse runs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from Current.Utils.io_formats import load_json


def _load_summary(run_dir: Path) -> dict[str, object]:
    summary_path = run_dir / "joint_inverse_summary.json"
    if not summary_path.exists():
        summary_path = run_dir / "joint_inverse_reconstruction_eval.json"
    return load_json(summary_path)


def _row_from_summary(run_dir: Path, summary: dict[str, object]) -> dict[str, object]:
    evaluation = summary["evaluation"]
    measurement_fit = evaluation["measurement_fit"]
    ib_reconstruction = evaluation["ib_reconstruction"]
    temperature_reconstruction = evaluation["temperature_reconstruction"]
    return {
        "run_name": summary.get("run_name", run_dir.parent.name),
        "quality_name": summary.get("quality_name", "unknown"),
        "training_seconds": summary.get("training_seconds"),
        "adam_steps_completed": summary.get("adam_steps_completed"),
        "lbfgs_logged_steps": summary.get("lbfgs_logged_steps"),
        "n_coll": summary.get("n_coll"),
        "n_boundary": summary.get("n_boundary"),
        "measurement_batch_size": summary.get("measurement_batch_size"),
        "measurement_relative_l2": measurement_fit.get("relative_l2"),
        "measurement_mean_relative_error": measurement_fit.get("mean_relative_error"),
        "ib_relative_l2": ib_reconstruction.get("relative_l2"),
        "ib_mean_relative_error": ib_reconstruction.get("mean_relative_error"),
        "temperature_relative_l2": temperature_reconstruction.get("relative_l2"),
        "temperature_mean_relative_error": temperature_reconstruction.get("mean_relative_error"),
        "temperature_max_relative_error": temperature_reconstruction.get("max_relative_error"),
        "temperature_rmse_k": temperature_reconstruction.get("rmse_k"),
        "temperature_mean_abs_diff_k": temperature_reconstruction.get("mean_abs_diff_k"),
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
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
    headers = [
        "run_name",
        "quality_name",
        "training_seconds",
        "n_coll",
        "n_boundary",
        "measurement_batch_size",
        "measurement_relative_l2",
        "ib_relative_l2",
        "temperature_relative_l2",
        "temperature_mean_relative_error",
        "temperature_rmse_k",
    ]
    lines = [
        "# Joint Inverse Scale Comparison",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(header)) for header in headers) + " |")
    lines.append("")
    lines.append("Interpretation guide:")
    lines.append("- Hold architecture, detector preset, and loss weights fixed; only compute budget should change across rows.")
    lines.append("- If temperature metrics plateau while training time rises, the inverse solution is becoming compute-insensitive for that setup.")
    path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare multiple joint inverse runs under different compute scales."
    )
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--output-md", default=None)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    run_dirs = [Path(item) for item in args.run_dirs]
    rows = [_row_from_summary(run_dir, _load_summary(run_dir)) for run_dir in run_dirs]
    output_csv = (
        Path(args.output_csv)
        if args.output_csv is not None
        else run_dirs[0].parent / "joint_inverse_scale_comparison.csv"
    )
    output_md = (
        Path(args.output_md)
        if args.output_md is not None
        else run_dirs[0].parent / "joint_inverse_scale_comparison.md"
    )
    _write_csv(output_csv, rows)
    _write_markdown(output_md, rows)
    print(str(output_csv))
    print(str(output_md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
