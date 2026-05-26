"""Draw a Gao Fig. 6-5 style T-RMSE line plot for Engineering-15 Gao noise."""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt


DEFAULT_SUMMARY = Path("Reports/Chapter5_Inverse/engineering15_all15_gao_noise0to50_summary.md")
DEFAULT_OUTDIR = Path("docs/figures/gao_style_inverse")


@dataclass(frozen=True)
class NoiseRow:
    noise_percent: float
    n: int
    measurement_noise_rel_l2_mean: float
    temperature_rmse_k_mean: float
    temperature_rmse_k_std: float
    temperature_relative_l2_mean: float
    temperature_mae_k_mean: float
    temperature_max_ae_k_mean: float
    ib_relative_l2_mean: float
    measurement_fit_relative_l2_mean: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--max-noise", type=float, default=50.0)
    parser.add_argument(
        "--basename",
        default="engineering15_all15_gao_noise0to50_t_rmse_fig65_style",
    )
    return parser.parse_args()


def _parse_markdown_table(path: Path) -> list[NoiseRow]:
    rows: list[NoiseRow] = []
    line_pattern = re.compile(r"^\|\s*([0-9.]+)\s*\|")
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line_pattern.match(line):
            continue
        parts = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(parts) != 10:
            continue
        try:
            values = [float(part) for part in parts]
        except ValueError:
            continue
        rows.append(
            NoiseRow(
                noise_percent=values[0],
                n=int(values[1]),
                measurement_noise_rel_l2_mean=values[2],
                temperature_rmse_k_mean=values[3],
                temperature_rmse_k_std=values[4],
                temperature_relative_l2_mean=values[5],
                temperature_mae_k_mean=values[6],
                temperature_max_ae_k_mean=values[7],
                ib_relative_l2_mean=values[8],
                measurement_fit_relative_l2_mean=values[9],
            )
        )
    if not rows:
        raise ValueError(f"No aggregate metric rows were parsed from {path}.")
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


def _write_source_csv(rows: list[NoiseRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(NoiseRow.__dataclass_fields__.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def build_figure(rows: list[NoiseRow], outdir: Path, basename: str) -> dict[str, str]:
    _setup_matplotlib()
    outdir.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda row: row.noise_percent)
    xs = [row.noise_percent for row in rows]
    ys = [row.temperature_rmse_k_mean for row in rows]
    yerr = [row.temperature_rmse_k_std for row in rows]

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.errorbar(
        xs,
        ys,
        yerr=yerr,
        color="#d62728",
        ecolor="#7f7f7f",
        elinewidth=0.85,
        capsize=3.0,
        capthick=0.85,
        linewidth=1.45,
        marker="o",
        markersize=5.6,
        markerfacecolor="none",
        markeredgewidth=1.0,
    )

    ax.set_xlabel(r"$\sigma$ (%)", fontsize=12)
    ax.set_ylabel(r"$T$ RMSE (K)", fontsize=12)
    ax.set_xlim(min(xs) - 2.0, max(xs) + 2.0)
    ymin = min(y - e for y, e in zip(ys, yerr))
    ymax = max(y + e for y, e in zip(ys, yerr))
    pad = max((ymax - ymin) * 0.18, 0.5)
    ax.set_ylim(max(0.0, ymin - pad), ymax + pad)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(int(x)) for x in xs])
    ax.tick_params(direction="in", which="both", top=True, right=True)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    fig.tight_layout(pad=0.8)
    png_path = outdir / f"{basename}.png"
    pdf_path = outdir / f"{basename}.pdf"
    svg_path = outdir / f"{basename}.svg"
    csv_path = outdir / f"{basename}_source.csv"
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    fig.savefig(svg_path)
    plt.close(fig)
    _write_source_csv(rows, csv_path)
    return {
        "png": str(png_path),
        "pdf": str(pdf_path),
        "svg": str(svg_path),
        "csv": str(csv_path),
    }


def main() -> None:
    args = parse_args()
    rows = [
        row
        for row in _parse_markdown_table(Path(args.summary))
        if 0.0 <= row.noise_percent <= float(args.max_noise)
    ]
    outputs = build_figure(rows, Path(args.outdir), str(args.basename))
    for key, value in outputs.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
