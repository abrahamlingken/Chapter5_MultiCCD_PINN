"""Plot Gao-style noisy measurements for a constant clean value."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Current.Utils.inverse_measurement_io import _apply_inverse_noise
from Current.Utils.paths import ensure_dir


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTDIR = REPO_ROOT / "docs" / "figures" / "gao_style_noise_model"


def _write_csv(path: Path, exact: np.ndarray, measurement: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "sample_index",
                "I_exa",
                "I_mea",
                "relative_error",
                "relative_error_percent",
            ],
        )
        writer.writeheader()
        for index, (clean, noisy) in enumerate(zip(exact, measurement)):
            relative_error = float((noisy - clean) / clean)
            writer.writerow(
                {
                    "sample_index": index,
                    "I_exa": float(clean),
                    "I_mea": float(noisy),
                    "relative_error": relative_error,
                    "relative_error_percent": 100.0 * relative_error,
                }
            )


def build_plot(args: argparse.Namespace) -> dict[str, object]:
    outdir = ensure_dir(Path(args.outdir))
    exact = np.full(int(args.sample_count), float(args.true_value), dtype=np.float64)
    measurement, _ = _apply_inverse_noise(
        exact,
        ray_table={},
        noise_level=float(args.noise_level),
        noise_seed=int(args.noise_seed),
        noise_model="gao_multiplicative",
    )
    relative_error = (measurement - exact) / exact
    x = np.arange(exact.size)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    )
    fig, ax = plt.subplots(figsize=(6.6, 4.9), dpi=220)
    ax.plot(x, exact, color="red", linewidth=1.0, label="Exact")
    ax.plot(
        x,
        measurement,
        color="blue",
        linewidth=0.8,
        marker="o",
        markersize=4.8,
        markerfacecolor="none",
        markeredgewidth=0.8,
        label="Measurement",
    )
    y_min = float(np.floor((np.min(measurement) - 1.0) / 2.0) * 2.0)
    y_max = float(np.ceil((np.max(measurement) + 1.0) / 2.0) * 2.0)
    ax.set_xlim(0, exact.size - 1)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Sample index")
    ax.set_ylabel(r"$I_{\mathrm{mea}}$")
    ax.legend(loc="upper right", frameon=True, fancybox=False, framealpha=1.0, edgecolor="black")
    ax.grid(False)
    fig.tight_layout()

    stem = str(args.output_stem)
    png_path = outdir / f"{stem}.png"
    pdf_path = outdir / f"{stem}.pdf"
    svg_path = outdir / f"{stem}.svg"
    csv_path = outdir / f"{stem}.csv"
    manifest_path = outdir / f"{stem}_manifest.json"
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    fig.savefig(svg_path)
    plt.close(fig)
    _write_csv(csv_path, exact, measurement)

    sigma_fraction = float(args.noise_level)
    if sigma_fraction >= 1.0:
        sigma_fraction /= 100.0
    expected_relative_std = sigma_fraction / 2.576
    manifest: dict[str, object] = {
        "true_value": float(args.true_value),
        "sample_count": int(args.sample_count),
        "noise_model": "gao_multiplicative",
        "formula": "I_mea = I_exa * (1 + mu * sigma / 2.576), mu ~ N(0, 1)",
        "noise_level_percent": float(args.noise_level),
        "noise_seed": int(args.noise_seed),
        "expected_relative_error_mean": 0.0,
        "expected_relative_error_std": float(expected_relative_std),
        "expected_measurement_std": float(float(args.true_value) * expected_relative_std),
        "sample_relative_error_mean": float(np.mean(relative_error)),
        "sample_relative_error_std": float(np.std(relative_error)),
        "sample_measurement_mean": float(np.mean(measurement)),
        "sample_measurement_std": float(np.std(measurement)),
        "sample_measurement_min": float(np.min(measurement)),
        "sample_measurement_max": float(np.max(measurement)),
        "outputs": {
            "png": str(png_path),
            "pdf": str(pdf_path),
            "svg": str(svg_path),
            "csv": str(csv_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--true-value", type=float, default=100.0)
    parser.add_argument("--sample-count", type=int, default=100)
    parser.add_argument("--noise-level", type=float, default=10.0)
    parser.add_argument("--noise-seed", type=int, default=123)
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    parser.add_argument("--output-stem", default="gao_noise_constant100_sigma10_seed123")
    return parser


def main() -> None:
    manifest = build_plot(build_parser().parse_args())
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
