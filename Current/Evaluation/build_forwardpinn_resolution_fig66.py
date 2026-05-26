"""Build a Gao Fig. 6-6 style direction-resolution figure from Forward-PINN runs.

The original Gao Fig. 6-6 studies how the detector angular resolution affects
inverse temperature reconstruction.  This project version reads completed
``joint_inverse_summary.json`` files from the Forward-PINN measurement
resolution sweep and plots seed-averaged temperature relative RMSE versus the
per-camera direction resolution.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Iterable

import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]

NOISE_STYLES = {
    0.0: ("#0072BD", "o"),
    1.0: ("#D95319", "*"),
    2.0: ("#EDB120", "^"),
    5.0: ("#7E2F8E", "d"),
    10.0: ("#77AC30", "s"),
    15.0: ("#4DBEEE", "v"),
    20.0: ("#A2142F", "p"),
}


@dataclass(frozen=True)
class SeedRow:
    run_name: str
    seed: int
    resolution: int
    noise_percent: float
    ray_count: int
    temperature_rmse_percent: float
    temperature_rmse_k: float
    measurement_relative_l2_percent: float
    source: str


@dataclass(frozen=True)
class AggregateRow:
    resolution: int
    noise_percent: float
    seeds_completed: int
    ray_count: int
    temperature_rmse_percent_mean: float
    temperature_rmse_percent_std: float
    temperature_rmse_k_mean: float
    temperature_rmse_k_std: float
    measurement_relative_l2_percent_mean: float


def _setup_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "SimSun", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "figure.dpi": 160,
            "savefig.dpi": 300,
        }
    )


def _parse_resolution(run_name: str) -> int | None:
    match = re.search(r"_(\d+)x\1_noise", run_name)
    return int(match.group(1)) if match else None


def _parse_noise(run_name: str) -> float | None:
    match = re.search(r"noise(\d+)", run_name)
    if not match:
        return None
    raw = match.group(1)
    return 0.0 if raw == "00" else float(int(raw))


def _parse_seed(seed_name: str) -> int:
    match = re.search(r"seed_(\d+)", seed_name)
    return int(match.group(1)) if match else -1


def _relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def collect_seed_rows(results_root: Path) -> list[SeedRow]:
    rows: list[SeedRow] = []
    for summary_path in sorted(results_root.rglob("joint_inverse_summary.json")):
        run_name = summary_path.parents[1].name
        resolution = _parse_resolution(run_name)
        noise_percent = _parse_noise(run_name)
        if resolution is None or noise_percent is None:
            continue
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        temp = data["evaluation"]["temperature_reconstruction"]
        meas = data["evaluation"]["measurement_fit"]
        rows.append(
            SeedRow(
                run_name=run_name,
                seed=_parse_seed(summary_path.parent.name),
                resolution=resolution,
                noise_percent=noise_percent,
                ray_count=int(meas["count"]),
                temperature_rmse_percent=float(temp["relative_rmse"]) * 100.0,
                temperature_rmse_k=float(temp["rmse_k"]),
                measurement_relative_l2_percent=float(meas["relative_l2"]) * 100.0,
                source=_relative_path(summary_path),
            )
        )
    return rows


def aggregate_rows(seed_rows: list[SeedRow]) -> list[AggregateRow]:
    grouped: dict[tuple[int, float], list[SeedRow]] = defaultdict(list)
    for row in seed_rows:
        grouped[(row.resolution, row.noise_percent)].append(row)

    aggregate: list[AggregateRow] = []
    for (resolution, noise_percent), rows in sorted(grouped.items()):
        rmse_percent = [row.temperature_rmse_percent for row in rows]
        rmse_k = [row.temperature_rmse_k for row in rows]
        meas_l2 = [row.measurement_relative_l2_percent for row in rows]
        aggregate.append(
            AggregateRow(
                resolution=resolution,
                noise_percent=noise_percent,
                seeds_completed=len(rows),
                ray_count=int(round(mean(row.ray_count for row in rows))),
                temperature_rmse_percent_mean=float(mean(rmse_percent)),
                temperature_rmse_percent_std=float(stdev(rmse_percent)) if len(rmse_percent) > 1 else 0.0,
                temperature_rmse_k_mean=float(mean(rmse_k)),
                temperature_rmse_k_std=float(stdev(rmse_k)) if len(rmse_k) > 1 else 0.0,
                measurement_relative_l2_percent_mean=float(mean(meas_l2)),
            )
        )
    return aggregate


def _write_csv(path: Path, rows: Iterable[object]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        if not rows:
            handle.write("")
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].__dict__.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def _linear_limits(values: Iterable[float]) -> tuple[float, float]:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return 0.0, 1.0
    lo = min(finite)
    hi = max(finite)
    pad = max((hi - lo) * 0.22, 0.03)
    return max(0.0, lo - pad), hi + pad


def build_figure(rows: list[AggregateRow], outdir: Path, suffix: str) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    y_limit_values: list[float] = []
    for row in rows:
        y_limit_values.append(row.temperature_rmse_percent_mean - row.temperature_rmse_percent_std)
        y_limit_values.append(row.temperature_rmse_percent_mean + row.temperature_rmse_percent_std)
    y_min, y_max = _linear_limits(y_limit_values)

    fig, ax = plt.subplots(figsize=(5.7, 4.25))
    for noise in sorted({row.noise_percent for row in rows}):
        current = sorted([row for row in rows if row.noise_percent == noise], key=lambda row: row.resolution)
        if not current:
            continue
        color, marker = NOISE_STYLES.get(noise, ("#444444", "o"))
        label = rf"$\sigma={noise:g}\%$"
        ax.errorbar(
            [row.resolution for row in current],
            [row.temperature_rmse_percent_mean for row in current],
            yerr=[row.temperature_rmse_percent_std for row in current],
            label=label,
            color=color,
            linewidth=1.55,
            marker=marker,
            markersize=5.8,
            markerfacecolor="none",
            markeredgewidth=1.0,
            capsize=3.0,
            elinewidth=0.9,
        )

    ax.set_xlabel(r"$n_x \times n_y$", fontsize=12)
    ax.set_ylabel("RMSE (%)", fontsize=12)
    resolutions = sorted({row.resolution for row in rows})
    ax.set_xticks(resolutions)
    ax.set_xticklabels([f"{value}x{value}" for value in resolutions], rotation=0)
    ax.set_xlim(min(resolutions) - 3, max(resolutions) + 3)
    ax.set_ylim(y_min, y_max)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
    ax.legend(loc="best", frameon=False, fontsize=9.5, handlelength=2.2)
    fig.tight_layout(pad=0.8)

    out = outdir / f"project_fig6_6_forwardpinn_direction_resolution_{suffix}.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=REPO_ROOT / "Results" / "Chapter5_Inverse_ForwardPINNResolutionSweep",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=REPO_ROOT / "docs" / "figures" / "gao_style_inverse_forwardpinn_noise",
    )
    parser.add_argument("--suffix", default="noise00_seedmean")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    _setup_matplotlib()
    outdir = args.outdir.resolve()
    seed_rows = collect_seed_rows(args.results_root.resolve())
    aggregate = aggregate_rows(seed_rows)
    if not aggregate:
        raise RuntimeError(f"No resolution sweep summaries found under {args.results_root}")

    seed_csv = outdir / "project_fig6_6_forwardpinn_direction_resolution_seed_rows.csv"
    aggregate_csv = outdir / "project_fig6_6_forwardpinn_direction_resolution_aggregate_rows.csv"
    _write_csv(seed_csv, seed_rows)
    _write_csv(aggregate_csv, aggregate)
    figure = build_figure(aggregate, outdir, str(args.suffix))

    manifest = {
        "metric": "temperature_reconstruction.relative_rmse * 100, averaged over completed seeds",
        "input_results_root": str(args.results_root),
        "seed_rows_csv": str(seed_csv),
        "aggregate_rows_csv": str(aggregate_csv),
        "generated": [
            str(figure),
            str(figure.with_suffix(".pdf")),
            str(figure.with_suffix(".svg")),
        ],
        "available_noise_percent": sorted({row.noise_percent for row in aggregate}),
    }
    manifest_path = outdir / "project_fig6_6_forwardpinn_direction_resolution_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
