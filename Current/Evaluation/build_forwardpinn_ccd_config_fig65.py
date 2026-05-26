"""Build a Gao Fig. 6-5 style CCD-combination figure from Forward-PINN noise runs.

This script is intentionally separate from ``build_gao_style_inverse_figures.py``:
the earlier Gao-style figure uses Gao's original six CCD combinations, while the
current experiment uses the project's 18-CCD pool configurations and three seed
repeats at each noise level.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]

CCD_ORDER = [
    "CCD(2)(8)",
    "CCD(1)(2)(3)(7)(8)(9)",
    "CCD(2)(5)(8)(11)",
    "12 side CCDs",
    "CCD(2)(5)(8)(11)(14)(17)",
    "18 CCDs",
]

CCD_LABELS = {
    "CCD(2)(8)": "CCD(2,8)",
    "CCD(1)(2)(3)(7)(8)(9)": "CCD(1,2,3,7,8,9)",
    "CCD(2)(5)(8)(11)": "CCD(2,5,8,11)",
    "12 side CCDs": "12 CCDs",
    "CCD(2)(5)(8)(11)(14)(17)": "CCD(2,5,8,11,14,17)",
    "18 CCDs": "18 CCDs",
}

CCD_STYLES = {
    "CCD(2)(8)": ("#0072BD", "o"),
    "CCD(1)(2)(3)(7)(8)(9)": ("#D95319", "*"),
    "CCD(2)(5)(8)(11)": ("#EDB120", "d"),
    "12 side CCDs": ("#7E2F8E", "s"),
    "CCD(2)(5)(8)(11)(14)(17)": ("#77AC30", "^"),
    "18 CCDs": ("#4DBEEE", "v"),
}


@dataclass(frozen=True)
class PlotRow:
    noise_percent: float
    ccd_config: str
    n_ccd: int
    seeds_completed: int
    temperature_rmse_percent_mean: float
    temperature_rmse_percent_std: float
    temperature_rmse_k_mean: float
    temperature_rmse_k_std: float
    measurement_relative_l2_percent_mean: float


def _read_rows(path: Path) -> list[PlotRow]:
    rows: list[PlotRow] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for item in reader:
            label = item["noise_label"]
            noise_percent = float(label.rstrip("%"))
            relative_rmse = float(item["temperature_relative_rmse_mean"]) * 100.0
            relative_rmse_std = float(item["temperature_relative_rmse_std"]) * 100.0
            rows.append(
                PlotRow(
                    noise_percent=noise_percent,
                    ccd_config=item["ccd_config"],
                    n_ccd=int(float(item["n_ccd"])),
                    seeds_completed=int(item["seeds_completed"]),
                    temperature_rmse_percent_mean=relative_rmse,
                    temperature_rmse_percent_std=relative_rmse_std,
                    temperature_rmse_k_mean=float(item["temperature_rmse_k_mean"]),
                    temperature_rmse_k_std=float(item["temperature_rmse_k_std"]),
                    measurement_relative_l2_percent_mean=(
                        float(item["measurement_relative_l2_mean"]) * 100.0
                    ),
                )
            )
    return rows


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


def _format_noise_ticks(values: list[float]) -> list[str]:
    return [str(int(value)) if float(value).is_integer() else f"{value:g}" for value in values]


def _linear_limits(values: Iterable[float]) -> tuple[float, float]:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return 0.0, 1.0
    lo = min(finite)
    hi = max(finite)
    pad = max((hi - lo) * 0.18, 0.05)
    return max(0.0, lo - pad), hi + pad


def _write_plot_csv(rows: list[PlotRow], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "noise_percent",
                "ccd_config",
                "n_ccd",
                "seeds_completed",
                "temperature_rmse_percent_mean",
                "temperature_rmse_percent_std",
                "temperature_rmse_k_mean",
                "temperature_rmse_k_std",
                "measurement_relative_l2_percent_mean",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def build_figure(rows: list[PlotRow], outdir: Path, suffix: str) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    noises = sorted({row.noise_percent for row in rows})
    y_values = [row.temperature_rmse_percent_mean for row in rows]
    y_min, y_max = _linear_limits(y_values)

    fig, ax = plt.subplots(figsize=(5.7, 4.25))
    for ccd_config in CCD_ORDER:
        current = sorted(
            [row for row in rows if row.ccd_config == ccd_config],
            key=lambda row: row.noise_percent,
        )
        if len(current) != len(noises):
            continue
        color, marker = CCD_STYLES[ccd_config]
        ax.plot(
            [row.noise_percent for row in current],
            [row.temperature_rmse_percent_mean for row in current],
            label=CCD_LABELS[ccd_config],
            color=color,
            linewidth=1.5,
            marker=marker,
            markersize=5.8,
            markerfacecolor="none",
            markeredgewidth=1.0,
        )

    ax.set_xlabel(r"$\sigma$ (%)", fontsize=12)
    ax.set_ylabel("RMSE (%)", fontsize=12)
    ax.set_xticks(noises)
    ax.set_xticklabels(_format_noise_ticks(noises))
    ax.set_xlim(min(noises) - 0.04 * (max(noises) - min(noises) or 1), max(noises) + 0.04 * (max(noises) - min(noises) or 1))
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

    out = outdir / f"project_fig6_5_forwardpinn_ccd_config_{suffix}.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=REPO_ROOT
        / "Reports"
        / "Chapter5_Inverse"
        / "ccd_config_forwardpinn_noise_sweep_18pool_grid12_i4x64_ibsmooth0_summary.csv",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=REPO_ROOT / "docs" / "figures" / "gao_style_inverse_forwardpinn_noise",
    )
    parser.add_argument("--suffix", default="noise0_5_10_15_20_seedmean")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    _setup_matplotlib()
    rows = _read_rows(args.summary_csv)
    plot_csv = args.outdir / "project_fig6_5_forwardpinn_ccd_config_source_rows.csv"
    _write_plot_csv(rows, plot_csv)
    figure = build_figure(rows, args.outdir, args.suffix)
    manifest = {
        "metric": "temperature_reconstruction.relative_rmse * 100, averaged over three seeds",
        "input_summary_csv": str(args.summary_csv),
        "source_rows_csv": str(plot_csv),
        "generated": [
            str(figure),
            str(figure.with_suffix(".pdf")),
            str(figure.with_suffix(".svg")),
        ],
    }
    manifest_path = args.outdir / "project_fig6_5_forwardpinn_ccd_config_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
