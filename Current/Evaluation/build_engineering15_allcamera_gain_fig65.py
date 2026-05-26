"""Build a Gao Fig. 6-5 style comparison for the Engineering15 gain sweep."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]

GROUP_ORDER = [
    "ccd28",
    "ccd123789",
    "ccd25811",
    "ccdall12",
    "eng15_ccd2581114",
    "eng15_all15",
]

GROUP_LABELS = {
    "ccd28": "CCD(2,8)",
    "ccd123789": "CCD(1,2,3,7,8,9)",
    "ccd25811": "CCD(2,5,8,11)",
    "ccdall12": "12 CCDs",
    "eng15_ccd2581114": "CCD(2,5,8,11,14)",
    "eng15_all15": "15 CCDs",
}

GROUP_STYLES = {
    "ccd28": ("#0072BD", "o"),
    "ccd123789": ("#D95319", "*"),
    "ccd25811": ("#EDB120", "d"),
    "ccdall12": ("#7E2F8E", "s"),
    "eng15_ccd2581114": ("#77AC30", "^"),
    "eng15_all15": ("#4DBEEE", "v"),
}


@dataclass(frozen=True)
class SeedRow:
    group: str
    gain_percent: float
    seed: int
    temperature_rmse_percent: float
    temperature_relative_l2_percent: float
    temperature_rmse_k: float
    ib_relative_l2_percent: float
    measurement_relative_l2_percent: float
    source: str


@dataclass(frozen=True)
class AggregateRow:
    group: str
    label: str
    gain_percent: float
    seeds_completed: int
    temperature_rmse_percent_mean: float
    temperature_rmse_percent_std: float
    temperature_relative_l2_percent_mean: float
    temperature_rmse_k_mean: float
    ib_relative_l2_percent_mean: float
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


def _parse_run_name(run_name: str) -> tuple[str, float] | None:
    match = re.match(
        r"joint_v67_i4x64_grid12_forwardpinn_engineering15_(.+)_gain(\d+)$",
        run_name,
    )
    if not match:
        return None
    return match.group(1), float(int(match.group(2)))


def collect_seed_rows(results_root: Path) -> list[SeedRow]:
    rows: list[SeedRow] = []
    for path in sorted(results_root.glob("TH_A_PureAbsorption/*/seed_*/joint_inverse_summary.json")):
        parsed = _parse_run_name(path.parents[1].name)
        if parsed is None:
            continue
        group, gain_percent = parsed
        if group not in GROUP_ORDER:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        evaluation = data["evaluation"]
        temp = evaluation["temperature_reconstruction"]
        ib = evaluation["ib_reconstruction"]
        meas = evaluation["measurement_fit"]
        seed_match = re.search(r"seed_(\d+)", path.parent.name)
        seed = int(seed_match.group(1)) if seed_match else -1
        rows.append(
            SeedRow(
                group=group,
                gain_percent=gain_percent,
                seed=seed,
                temperature_rmse_percent=float(temp["relative_rmse"]) * 100.0,
                temperature_relative_l2_percent=float(temp["relative_l2"]) * 100.0,
                temperature_rmse_k=float(temp["rmse_k"]),
                ib_relative_l2_percent=float(ib["relative_l2"]) * 100.0,
                measurement_relative_l2_percent=float(meas["relative_l2"]) * 100.0,
                source=str(path.relative_to(REPO_ROOT)),
            )
        )
    return rows


def aggregate_rows(seed_rows: list[SeedRow]) -> list[AggregateRow]:
    rows: list[AggregateRow] = []
    for group in GROUP_ORDER:
        group_rows = [row for row in seed_rows if row.group == group]
        for gain in sorted({row.gain_percent for row in group_rows}):
            current = [row for row in group_rows if row.gain_percent == gain]
            if not current:
                continue
            rmse_percent = [row.temperature_rmse_percent for row in current]
            rows.append(
                AggregateRow(
                    group=group,
                    label=GROUP_LABELS[group],
                    gain_percent=gain,
                    seeds_completed=len(current),
                    temperature_rmse_percent_mean=statistics.mean(rmse_percent),
                    temperature_rmse_percent_std=statistics.stdev(rmse_percent)
                    if len(rmse_percent) > 1
                    else 0.0,
                    temperature_relative_l2_percent_mean=statistics.mean(
                        row.temperature_relative_l2_percent for row in current
                    ),
                    temperature_rmse_k_mean=statistics.mean(row.temperature_rmse_k for row in current),
                    ib_relative_l2_percent_mean=statistics.mean(
                        row.ib_relative_l2_percent for row in current
                    ),
                    measurement_relative_l2_percent_mean=statistics.mean(
                        row.measurement_relative_l2_percent for row in current
                    ),
                )
            )
    return rows


def _linear_limits(values: Iterable[float]) -> tuple[float, float]:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return 0.0, 1.0
    lo = min(finite)
    hi = max(finite)
    pad = max((hi - lo) * 0.18, 0.05)
    return max(0.0, lo - pad), hi + pad


def _format_ticks(values: list[float]) -> list[str]:
    return [str(int(value)) if float(value).is_integer() else f"{value:g}" for value in values]


def write_csv(rows: Iterable[object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].__dict__.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def build_figure(rows: list[AggregateRow], outdir: Path, basename: str) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    gains = sorted({row.gain_percent for row in rows})
    y_values = [row.temperature_rmse_percent_mean for row in rows]
    y_min, y_max = _linear_limits(y_values)

    fig, ax = plt.subplots(figsize=(5.7, 4.25))
    for group in GROUP_ORDER:
        current = sorted([row for row in rows if row.group == group], key=lambda row: row.gain_percent)
        if len(current) != len(gains):
            continue
        color, marker = GROUP_STYLES[group]
        ax.plot(
            [row.gain_percent for row in current],
            [row.temperature_rmse_percent_mean for row in current],
            label=GROUP_LABELS[group],
            color=color,
            linewidth=1.5,
            marker=marker,
            markersize=5.8,
            markerfacecolor="none",
            markeredgewidth=1.0,
        )

    ax.set_xlabel("Gain error (%)", fontsize=12)
    ax.set_ylabel("RMSE (%)", fontsize=12)
    ax.set_xticks(gains)
    ax.set_xticklabels(_format_ticks(gains))
    span = max(gains) - min(gains) if gains else 1.0
    ax.set_xlim(min(gains) - 0.04 * (span or 1.0), max(gains) + 0.04 * (span or 1.0))
    ax.set_ylim(y_min, y_max)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=2,
        frameon=False,
        fontsize=8.2,
        handlelength=2.0,
        columnspacing=1.5,
    )
    fig.tight_layout(pad=0.8, rect=(0, 0, 1, 0.88))

    out = outdir / f"{basename}.png"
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
        default=REPO_ROOT / "Results" / "Chapter5_Inverse_Engineering15_AllCameraGainSweep",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=REPO_ROOT / "docs" / "figures" / "gao_style_inverse_engineering15_gain",
    )
    parser.add_argument(
        "--basename",
        default="project_fig6_5_engineering15_allcamera_gain_seedmean",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    _setup_matplotlib()
    seed_rows = collect_seed_rows(args.results_root)
    aggregate = aggregate_rows(seed_rows)
    seed_csv = args.outdir / f"{args.basename}_seed_rows.csv"
    aggregate_csv = args.outdir / f"{args.basename}_aggregate.csv"
    write_csv(seed_rows, seed_csv)
    write_csv(aggregate, aggregate_csv)
    figure = build_figure(aggregate, args.outdir, args.basename)
    manifest = {
        "figure_style": "Gao thesis Fig. 6-5 style line comparison",
        "metric": "temperature_reconstruction.relative_rmse * 100, averaged over three seeds",
        "results_root": str(args.results_root),
        "seed_rows": str(seed_csv),
        "aggregate_rows": str(aggregate_csv),
        "outputs": [str(figure), str(figure.with_suffix(".pdf")), str(figure.with_suffix(".svg"))],
        "n_seed_rows": len(seed_rows),
        "n_aggregate_rows": len(aggregate),
    }
    manifest_path = args.outdir / f"{args.basename}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
