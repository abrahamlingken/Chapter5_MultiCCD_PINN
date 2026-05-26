"""Summarize Engineering-15 All15 measurement-loss ablation runs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean


DEFAULT_CASE_DIR = Path(
    "Results/Chapter5_Inverse_Engineering15_All15_GaoNoiseMeasurementAblation/"
    "TH_A_PureAbsorption"
)
DEFAULT_REPORT_DIR = Path("Reports/Chapter5_Inverse")


RUN_RE = re.compile(r"_lmea(?P<lambda>[^_]+)_noise(?P<noise>\d+)_gao$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, default=DEFAULT_CASE_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--seed-index", type=int, default=0)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _lambda_from_run_name(run_name: str, fallback: object) -> float:
    if fallback is not None:
        return float(fallback)
    match = RUN_RE.search(run_name)
    if match is None:
        return float("nan")
    text = match.group("lambda").replace("p", ".").replace("m", "-")
    return float(text)


def _noise_from_run_name(run_name: str, fallback: object) -> float:
    if fallback is not None:
        return float(fallback)
    match = RUN_RE.search(run_name)
    if match is None:
        return float("nan")
    return float(int(match.group("noise")))


def _history_final_loss(summary_path: Path) -> dict[str, float | int | str | None]:
    history_path = summary_path.with_name("joint_inverse_training_history.json")
    if not history_path.exists():
        return {
            "history_length": None,
            "final_stage": None,
            "final_step": None,
            "final_loss_total": None,
            "final_loss_measurement": None,
            "final_measurement_rmse": None,
        }
    history = _load_json(history_path)
    final = history[-1] if history else {}
    return {
        "history_length": len(history),
        "final_stage": final.get("stage"),
        "final_step": final.get("step"),
        "final_loss_total": final.get("loss_total"),
        "final_loss_measurement": final.get("loss_measurement"),
        "final_measurement_rmse": final.get("measurement_rmse"),
    }


def collect_rows(case_dir: Path, seed_index: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seed_dir_name = f"seed_{int(seed_index):03d}"
    for summary_path in sorted(case_dir.glob(f"*/{seed_dir_name}/joint_inverse_summary.json")):
        summary = _load_json(summary_path)
        run_name = str(summary.get("run_name", summary_path.parents[1].name))
        loss_weights = summary.get("loss_weights", {})
        if not isinstance(loss_weights, dict):
            loss_weights = {}
        measurement = summary["evaluation"]["measurement_fit"]
        ib = summary["evaluation"]["ib_reconstruction"]
        temp = summary["evaluation"]["temperature_reconstruction"]
        metadata = summary.get("measurement_metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        history = _history_final_loss(summary_path)
        lambda_measurement = _lambda_from_run_name(
            run_name,
            loss_weights.get("lambda_measurement"),
        )
        noise_level = _noise_from_run_name(run_name, summary.get("noise_level"))
        rows.append(
            {
                "lambda_measurement": lambda_measurement,
                "noise_level": noise_level,
                "seed_index": int(seed_index),
                "run_name": run_name,
                "completed": True,
                "training_seconds": summary.get("training_seconds"),
                "adam_steps_completed": summary.get("adam_steps_completed"),
                "lbfgs_logged_steps": summary.get("lbfgs_logged_steps"),
                "measurement_rmse": measurement.get("rmse"),
                "measurement_relative_l2": measurement.get("relative_l2"),
                "measurement_mean_abs_diff": measurement.get("mean_abs_diff"),
                "noise_relative_l2": metadata.get("inverse_noise_relative_l2"),
                "noise_mean_abs_diff": metadata.get("inverse_noise_mean_abs_diff"),
                "ib_rmse": ib.get("rmse"),
                "ib_relative_l2": ib.get("relative_l2"),
                "temperature_rmse_k": temp.get("rmse_k"),
                "temperature_mean_abs_diff_k": temp.get("mean_abs_diff_k"),
                "temperature_relative_l2": temp.get("relative_l2"),
                "summary_path": str(summary_path),
                **history,
            }
        )
    rows.sort(key=lambda row: (float(row["lambda_measurement"]), float(row["noise_level"])))
    return rows


def _fmt(value: object, digits: int = 5) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, object]], case_dir: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "lambda_measurement",
        "noise_level",
        "temperature_rmse_k",
        "temperature_relative_l2",
        "ib_relative_l2",
        "measurement_rmse",
        "measurement_relative_l2",
        "noise_relative_l2",
        "final_loss_measurement",
        "training_seconds",
    ]
    lines = [
        "# Engineering 15CCD All15 Measurement-Loss Ablation",
        "",
        f"- Results root: `{case_dir.parent}`",
        "- Case: `TH_A_PureAbsorption`",
        "- Detector preset: `GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY`",
        "- Noise model: `gao_multiplicative`",
        "- Seed policy: single seed only (`seed_000`, `noise_seed=123` by default)",
        "",
        "## Rows",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(header)) for header in headers) + " |")

    if rows:
        lines.extend(["", "## Temperature RMSE By Lambda", ""])
        grouped: dict[float, list[dict[str, object]]] = {}
        for row in rows:
            grouped.setdefault(float(row["lambda_measurement"]), []).append(row)
        lines.append("| lambda_measurement | completed_noises | mean_temperature_rmse_k | max_temperature_rmse_k |")
        lines.append("| --- | ---: | ---: | ---: |")
        for lambda_value in sorted(grouped):
            values = [
                float(row["temperature_rmse_k"])
                for row in grouped[lambda_value]
                if row.get("temperature_rmse_k") is not None
            ]
            noises = ",".join(str(int(float(row["noise_level"]))) for row in grouped[lambda_value])
            lines.append(
                "| "
                + " | ".join(
                    [
                        _fmt(lambda_value),
                        noises,
                        _fmt(mean(values) if values else None),
                        _fmt(max(values) if values else None),
                    ]
                )
                + " |"
            )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = collect_rows(args.case_dir, args.seed_index)
    csv_path = args.report_dir / "engineering15_all15_measurement_ablation_seed000_rows.csv"
    md_path = args.report_dir / "engineering15_all15_measurement_ablation_seed000_summary.md"
    write_csv(csv_path, rows)
    write_markdown(md_path, rows, args.case_dir)
    print(f"[rows] {len(rows)}")
    print(f"[csv] {csv_path}")
    print(f"[markdown] {md_path}")


if __name__ == "__main__":
    main()
