"""Plot Gao-style noisy measurements against clean detector intensities."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Current.Utils.inverse_measurement_io import load_inverse_measurement_bundle
from Current.Utils.paths import ensure_dir


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTDIR = REPO_ROOT / "docs" / "figures" / "gao_style_noise_model"


def _write_csv(
    path: Path,
    *,
    sample_index: np.ndarray,
    clean: np.ndarray,
    noisy: np.ndarray,
    ratio_percent: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "plot_index",
                "measurement_index",
                "I_exa",
                "I_mea",
                "I_mea_over_I_exa_percent",
                "relative_error_percent",
            ],
        )
        writer.writeheader()
        for plot_index, measurement_index in enumerate(sample_index):
            writer.writerow(
                {
                    "plot_index": plot_index,
                    "measurement_index": int(measurement_index),
                    "I_exa": float(clean[plot_index]),
                    "I_mea": float(noisy[plot_index]),
                    "I_mea_over_I_exa_percent": float(ratio_percent[plot_index]),
                    "relative_error_percent": float(ratio_percent[plot_index] - 100.0),
                }
            )


def build_plot(args: argparse.Namespace) -> dict[str, object]:
    outdir = ensure_dir(Path(args.outdir))
    bundle = load_inverse_measurement_bundle(
        case_name=str(args.case),
        preset_name=str(args.detector_preset),
        reference_name=str(args.reference_name),
        noise_level=float(args.noise_level),
        noise_seed=int(args.noise_seed),
        noise_model="gao_multiplicative",
    )
    clean_all = np.asarray(bundle.measurements_clean, dtype=np.float64).reshape(-1)
    noisy_all = np.asarray(bundle.measurements_used, dtype=np.float64).reshape(-1)
    valid = np.flatnonzero(np.abs(clean_all) > float(args.min_abs_clean))
    if valid.size < int(args.sample_count):
        raise ValueError(
            f"Only {valid.size} valid clean measurements exceed {args.min_abs_clean}; "
            f"cannot plot {args.sample_count} samples."
        )

    start = int(args.sample_start)
    if start < 0 or start + int(args.sample_count) > valid.size:
        raise ValueError(
            f"sample_start={start} with sample_count={args.sample_count} is outside "
            f"the valid measurement range [0, {valid.size})."
        )
    sample_index = valid[start : start + int(args.sample_count)]
    clean = clean_all[sample_index]
    noisy = noisy_all[sample_index]
    ratio_percent = 100.0 * noisy / clean
    exact_percent = np.full_like(ratio_percent, 100.0)
    x = np.arange(ratio_percent.size)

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
    ax.plot(x, exact_percent, color="red", linewidth=1.0, label="Exact")
    ax.plot(
        x,
        ratio_percent,
        color="blue",
        linewidth=0.8,
        marker="o",
        markersize=4.8,
        markerfacecolor="none",
        markeredgewidth=0.8,
        label="Measurement",
    )
    y_min = float(np.floor((np.min(ratio_percent) - 1.0) / 2.0) * 2.0)
    y_max = float(np.ceil((np.max(ratio_percent) + 1.0) / 2.0) * 2.0)
    ax.set_xlim(0, ratio_percent.size - 1)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Sample index")
    ax.set_ylabel(r"$100\times I_{\mathrm{mea}}/I_{\mathrm{exa}}$ (%)")
    if bool(args.show_title):
        ax.set_title(
            rf"Gao-style noise: $I_{{mea}}=I_{{exa}}(1+\mu\sigma/2.576)$, "
            rf"$\sigma={float(args.noise_level):g}\%$",
            fontsize=10,
        )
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
    _write_csv(csv_path, sample_index=sample_index, clean=clean, noisy=noisy, ratio_percent=ratio_percent)

    relative_error = ratio_percent - 100.0
    manifest: dict[str, object] = {
        "case": str(args.case),
        "detector_preset": str(args.detector_preset),
        "reference_name": str(args.reference_name),
        "noise_model": "gao_multiplicative",
        "noise_level_percent": float(args.noise_level),
        "noise_seed": int(args.noise_seed),
        "sample_start": int(args.sample_start),
        "sample_count": int(args.sample_count),
        "measurement_dir": str(bundle.measurement_dir),
        "formula": "I_mea = I_exa * (1 + mu * sigma / 2.576), mu ~ N(0, 1)",
        "relative_error_percent_mean": float(np.mean(relative_error)),
        "relative_error_percent_std": float(np.std(relative_error)),
        "relative_error_percent_min": float(np.min(relative_error)),
        "relative_error_percent_max": float(np.max(relative_error)),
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
    parser.add_argument("--case", default="TH_A_PureAbsorption")
    parser.add_argument(
        "--detector-preset",
        default="GI_HIGH_INFO_18DET_30x30_FOV120_ZDIAG020508_BOUNDARY",
    )
    parser.add_argument("--reference-name", default="REF_FORWARD_PINN_DATASET")
    parser.add_argument("--noise-level", type=float, default=10.0)
    parser.add_argument("--noise-seed", type=int, default=123)
    parser.add_argument("--sample-start", type=int, default=0)
    parser.add_argument("--sample-count", type=int, default=100)
    parser.add_argument("--min-abs-clean", type=float, default=1.0e-12)
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    parser.add_argument("--output-stem", default="gao_noise_imea_iexact_ratio_line_sigma10_seed123")
    parser.add_argument("--show-title", action="store_true")
    return parser


def main() -> None:
    manifest = build_plot(build_parser().parse_args())
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
