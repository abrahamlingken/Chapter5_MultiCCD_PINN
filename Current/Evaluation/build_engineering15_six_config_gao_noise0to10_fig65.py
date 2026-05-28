"""Draw Gao Fig. 6-5 style robustness curves for six CCD configurations."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


DEFAULT_SUMMARY_CSV = Path(
    "Reports/Chapter5_Inverse/"
    "engineering15_six_config_gao_noise0to10_lmea20_summary.csv"
)
DEFAULT_OUTDIR = Path("docs/figures/gao_style_inverse")

CONFIG_ORDER = (
    "CCD(2)(8)",
    "CCD(1)(2)(3)(7)(8)(9)",
    "CCD(2)(5)(8)(11)",
    "12 side CCDs",
    "CCD(2)(5)(8)(11)(14)",
    "15 CCDs",
)

STYLE = {
    "CCD(2)(8)": {"color": "#1f77b4", "marker": "o", "linestyle": "-"},
    "CCD(1)(2)(3)(7)(8)(9)": {"color": "#ff7f0e", "marker": "s", "linestyle": "-"},
    "CCD(2)(5)(8)(11)": {"color": "#2ca02c", "marker": "^", "linestyle": "-"},
    "12 side CCDs": {"color": "#9467bd", "marker": "D", "linestyle": "--"},
    "CCD(2)(5)(8)(11)(14)": {"color": "#d62728", "marker": "v", "linestyle": "-"},
    "15 CCDs": {"color": "#111111", "marker": "p", "linestyle": "-"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY_CSV)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument(
        "--basename",
        default="engineering15_six_config_gao_noise0to10_t_rmse_fig65_style",
    )
    parser.add_argument("--metric-mean", default="temperature_rmse_k_mean")
    parser.add_argument("--metric-std", default="temperature_rmse_k_std")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--no-errorbar", action="store_true")
    parser.add_argument("--ylabel", default=r"$T$ RMSE (K)")
    return parser.parse_args()


def _as_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _load_rows(
    path: Path,
    metric_mean: str,
    metric_std: str,
    scale: float,
) -> dict[str, list[dict[str, float]]]:
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            config = str(raw.get("ccd_config", ""))
            x = _as_float(raw.get("noise_level"))
            y = _as_float(raw.get(metric_mean))
            yerr = _as_float(raw.get(metric_std))
            if not config or x is None or y is None:
                continue
            y *= scale
            if yerr is not None:
                yerr *= scale
            grouped[config].append(
                {
                    "noise_level": x,
                    "metric_mean": y,
                    "metric_std": 0.0 if yerr is None else yerr,
                }
            )
    if not grouped:
        raise ValueError(f"No plottable rows found in {path}.")
    for rows in grouped.values():
        rows.sort(key=lambda row: row["noise_level"])
    return dict(grouped)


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


def _write_source_csv(grouped: dict[str, list[dict[str, float]]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("ccd_config", "noise_level", "metric_mean", "metric_std"),
        )
        writer.writeheader()
        for config in CONFIG_ORDER:
            for row in grouped.get(config, []):
                writer.writerow({"ccd_config": config, **row})


def build_figure(
    grouped: dict[str, list[dict[str, float]]],
    *,
    outdir: Path,
    basename: str,
    ylabel: str,
    show_errorbar: bool,
) -> dict[str, str]:
    _setup_matplotlib()
    outdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))

    all_x: list[float] = []
    all_y: list[float] = []
    for config in CONFIG_ORDER:
        rows = grouped.get(config)
        if not rows:
            continue
        style = STYLE.get(config, {})
        xs = [row["noise_level"] for row in rows]
        ys = [row["metric_mean"] for row in rows]
        yerr = [row["metric_std"] for row in rows]
        all_x.extend(xs)
        all_y.extend(ys)
        common_style = {
            "label": config,
            "color": str(style.get("color", "#333333")),
            "linestyle": str(style.get("linestyle", "-")),
            "linewidth": 1.35,
            "marker": str(style.get("marker", "o")),
            "markersize": 4.8,
            "markerfacecolor": "white",
            "markeredgewidth": 0.95,
        }
        if show_errorbar:
            ax.errorbar(
                xs,
                ys,
                yerr=yerr,
                ecolor="#7f7f7f",
                elinewidth=0.75,
                capsize=2.5,
                capthick=0.75,
                **common_style,
            )
        else:
            ax.plot(xs, ys, **common_style)

    if not all_x or not all_y:
        raise ValueError("No plotted points were available.")
    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)
    pad_y = max((ymax - ymin) * 0.18, 0.8)
    ax.set_xlim(xmin - 0.4, xmax + 0.4)
    ax.set_ylim(max(0.0, ymin - pad_y), ymax + pad_y)
    ax.set_xticks(sorted(set(all_x)))
    ax.set_xticklabels([str(int(x)) for x in sorted(set(all_x))])
    ax.set_xlabel(r"$\sigma$ (%)", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
    ax.legend(
        frameon=True,
        fancybox=False,
        edgecolor="#333333",
        fontsize=8,
        loc="best",
        borderpad=0.45,
        handlelength=2.2,
    )

    fig.tight_layout(pad=0.8)
    png_path = outdir / f"{basename}.png"
    pdf_path = outdir / f"{basename}.pdf"
    svg_path = outdir / f"{basename}.svg"
    csv_path = outdir / f"{basename}_source.csv"
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    fig.savefig(svg_path)
    plt.close(fig)
    _write_source_csv(grouped, csv_path)
    return {
        "png": str(png_path),
        "pdf": str(pdf_path),
        "svg": str(svg_path),
        "csv": str(csv_path),
    }


def main() -> None:
    args = parse_args()
    grouped = _load_rows(
        Path(args.summary_csv),
        str(args.metric_mean),
        str(args.metric_std),
        float(args.scale),
    )
    outputs = build_figure(
        grouped,
        outdir=Path(args.outdir),
        basename=str(args.basename),
        ylabel=str(args.ylabel),
        show_errorbar=not bool(args.no_errorbar),
    )
    for key, value in outputs.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
