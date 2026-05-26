"""Build a Gao Fig. 6-7 style temperature relative-error distribution plot.

The figure mirrors Gao Baohai thesis Fig. 6-7: voxel index on the x-axis,
pointwise relative temperature error on a logarithmic y-axis, blue open-circle
markers, and a red horizontal mean-error line.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]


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


def _load_temperature_arrays(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    true_path = run_dir / "temperature_true_k.npy"
    recon_path = run_dir / "temperature_reconstructed_k.npy"
    if not true_path.exists():
        raise FileNotFoundError(f"Missing true temperature array: {true_path}")
    if not recon_path.exists():
        raise FileNotFoundError(f"Missing reconstructed temperature array: {recon_path}")
    true = np.load(true_path).reshape(-1).astype(np.float64)
    recon = np.load(recon_path).reshape(-1).astype(np.float64)
    if true.shape != recon.shape:
        raise ValueError(f"Temperature arrays have different shapes: {true.shape} vs {recon.shape}")
    return true, recon


def _relative_error_percent(true: np.ndarray, recon: np.ndarray) -> np.ndarray:
    denominator = np.maximum(np.abs(true), 1.0e-12)
    return np.abs(recon - true) / denominator * 100.0


def _write_source_csv(path: Path, true: np.ndarray, recon: np.ndarray, re_percent: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["p", "temperature_true_k", "temperature_reconstructed_k", "relative_error_percent"])
        for idx, (t_true, t_recon, err) in enumerate(zip(true, recon, re_percent), start=1):
            writer.writerow([idx, f"{t_true:.12g}", f"{t_recon:.12g}", f"{err:.12g}"])


def _summary(true: np.ndarray, recon: np.ndarray, re_percent: np.ndarray) -> dict[str, float | int]:
    return {
        "count": int(re_percent.size),
        "mean_relative_error_percent": float(np.mean(re_percent)),
        "median_relative_error_percent": float(np.median(re_percent)),
        "q95_relative_error_percent": float(np.quantile(re_percent, 0.95)),
        "q99_relative_error_percent": float(np.quantile(re_percent, 0.99)),
        "max_relative_error_percent": float(np.max(re_percent)),
        "count_above_1_percent": int(np.sum(re_percent > 1.0)),
        "count_above_2_percent": int(np.sum(re_percent > 2.0)),
        "count_above_3_percent": int(np.sum(re_percent > 3.0)),
        "temperature_rmse_k": float(np.sqrt(np.mean(np.square(recon - true)))),
        "temperature_mean_abs_diff_k": float(np.mean(np.abs(recon - true))),
    }


def build_figure(
    *,
    run_dir: Path,
    output: Path,
    source_csv: Path,
    summary_json: Path,
    noise_percent: float,
    label: str,
    title: str,
) -> dict[str, float | int]:
    _setup_matplotlib()
    true, recon = _load_temperature_arrays(run_dir)
    re_percent = _relative_error_percent(true, recon)
    stats = _summary(true, recon, re_percent)
    _write_source_csv(source_csv, true, recon, re_percent)
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    p_index = np.arange(1, re_percent.size + 1)
    plot_re = np.clip(re_percent, 1.0e-8, None)
    mean_re = float(stats["mean_relative_error_percent"])
    positive = plot_re[np.isfinite(plot_re) & (plot_re > 0.0)]
    y_min = 10.0 ** math.floor(math.log10(float(np.min(positive)) * 0.75))
    y_max = 10.0 ** math.ceil(math.log10(float(np.max(positive)) * 1.25))
    y_min = min(y_min, 1.0e-3)
    y_max = max(y_max, 10.0)

    fig, ax = plt.subplots(figsize=(6.15, 4.55))
    ax.semilogy(
        p_index,
        plot_re,
        linestyle="none",
        marker="o",
        markersize=4.0,
        markerfacecolor="none",
        markeredgecolor="#0072BD",
        markeredgewidth=0.65,
    )
    ax.axhline(mean_re, color="#D95319", linewidth=1.35)
    ax.set_xlim(0, re_percent.size + 1)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel(r"$p$", fontsize=12)
    ax.set_ylabel("RE (%)", fontsize=12)
    if title:
        ax.set_title(title, fontsize=11, pad=8)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    text_x = re_percent.size * 0.42
    text_y = max(y_min * 5.0, 2.0e-3)
    ax.annotate(
        f"mean(RE) = {mean_re:.4f}%",
        xy=(re_percent.size * 0.52, mean_re),
        xytext=(text_x, text_y),
        fontsize=11,
        bbox={
            "boxstyle": "square,pad=0.28",
            "facecolor": "white",
            "edgecolor": "0.45",
            "linestyle": (0, (4, 3)),
            "linewidth": 1.0,
        },
        arrowprops={"arrowstyle": "-", "color": "0.45", "linewidth": 1.0},
    )
    if label:
        ax.text(
            0.985,
            0.965,
            label,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9.5,
        )
    fig.tight_layout(pad=0.8)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Directory containing temperature_true_k.npy and temperature_reconstructed_k.npy.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output PNG path.")
    parser.add_argument("--source-csv", type=Path, required=True, help="Output source CSV path.")
    parser.add_argument("--summary-json", type=Path, required=True, help="Output summary JSON path.")
    parser.add_argument("--noise-percent", type=float, default=0.0)
    parser.add_argument("--label", default="")
    parser.add_argument("--title", default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    stats = build_figure(
        run_dir=args.run_dir,
        output=args.output,
        source_csv=args.source_csv,
        summary_json=args.summary_json,
        noise_percent=float(args.noise_percent),
        label=str(args.label),
        title=str(args.title),
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
