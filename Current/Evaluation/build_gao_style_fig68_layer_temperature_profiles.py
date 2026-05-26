"""Build a Gao Fig. 6-8 style layer-wise temperature profile comparison.

Gao Fig. 6-8 compares exact and reconstructed temperatures on four selected
medium layers.  This project version reads an inverse run directory containing
``temperature_true_k.npy`` and ``temperature_reconstructed_k.npy`` and plots the
same style of layer-wise 1D profiles using the flattened voxel index ``p``.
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
DEFAULT_RUN_DIR = (
    REPO_ROOT
    / "Results"
    / "Chapter5_Inverse_Joint_IbGridSweep"
    / "TH_A_PureAbsorption"
    / "joint_v67_ib_grid12_ccd30_selected_noise00_localtest"
    / "seed_000"
)
DEFAULT_OUTDIR = REPO_ROOT / "docs" / "figures" / "gao_style_inverse"
DEFAULT_LAYERS = (2, 8, 4, 6)
PANEL_LABELS = ("a", "b", "c", "d")


def _infer_grid_shape(count: int, requested: tuple[int, int, int] | None) -> tuple[int, int, int]:
    if requested is not None:
        nx, ny, nz = requested
        if nx * ny * nz != count:
            raise ValueError(
                f"Requested grid shape {requested} has {nx * ny * nz} points, "
                f"but temperature arrays contain {count} values."
            )
        return requested
    n = round(count ** (1.0 / 3.0))
    if n**3 != count:
        raise ValueError(
            f"Cannot infer a cubic grid shape from {count} values; pass --grid-shape explicitly."
        )
    return (n, n, n)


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
    if not true_path.exists() or not recon_path.exists():
        raise FileNotFoundError(
            "Run directory must contain temperature_true_k.npy and "
            f"temperature_reconstructed_k.npy: {run_dir}"
        )
    true = np.load(true_path).astype(float).reshape(-1)
    recon = np.load(recon_path).astype(float).reshape(-1)
    if true.shape != recon.shape:
        raise ValueError(f"Temperature arrays have different shapes: {true.shape} vs {recon.shape}")
    return true, recon


def _extract_layer_rows(
    true: np.ndarray,
    recon: np.ndarray,
    grid_shape: tuple[int, int, int],
    layers: tuple[int, ...],
) -> list[dict[str, float | int]]:
    nx, ny, nz = grid_shape
    layer_size = nx * ny
    rows: list[dict[str, float | int]] = []
    for layer in layers:
        if layer < 1 or layer > nz:
            raise ValueError(f"Layer k={layer} is outside the 1-based range [1, {nz}].")
        start = (layer - 1) * layer_size
        end = layer * layer_size
        for local_index, global_index in enumerate(range(start, end), start=1):
            t_true = float(true[global_index])
            t_recon = float(recon[global_index])
            rows.append(
                {
                    "layer_k": layer,
                    "local_index": local_index,
                    "p": global_index + 1,
                    "temperature_true_k": t_true,
                    "temperature_reconstructed_k": t_recon,
                    "abs_diff_k": abs(t_recon - t_true),
                    "relative_error_percent": abs(t_recon - t_true) / max(abs(t_true), 1e-12) * 100.0,
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, float | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _layer_limits(values: np.ndarray) -> tuple[float, float]:
    ymin = float(np.nanmin(values))
    ymax = float(np.nanmax(values))
    pad = max((ymax - ymin) * 0.12, 10.0)
    lo = math.floor((ymin - pad) / 25.0) * 25.0
    hi = math.ceil((ymax + pad) / 25.0) * 25.0
    return lo, hi


def build_figure(
    *,
    run_dir: Path,
    outdir: Path,
    output_stem: str,
    grid_shape: tuple[int, int, int] | None,
    layers: tuple[int, ...],
) -> dict[str, object]:
    if len(layers) != 4:
        raise ValueError("Gao Fig. 6-8 style output expects exactly four layers.")
    _setup_matplotlib()
    outdir.mkdir(parents=True, exist_ok=True)

    true, recon = _load_temperature_arrays(run_dir)
    inferred_grid_shape = _infer_grid_shape(true.size, grid_shape)
    rows = _extract_layer_rows(true, recon, inferred_grid_shape, layers)
    csv_path = outdir / f"{output_stem}_source.csv"
    _write_csv(csv_path, rows)

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.5), sharey=False)
    for axis, panel, layer in zip(axes.ravel(), PANEL_LABELS, layers, strict=True):
        layer_rows = [row for row in rows if int(row["layer_k"]) == layer]
        p_values = np.asarray([row["p"] for row in layer_rows], dtype=float)
        true_values = np.asarray([row["temperature_true_k"] for row in layer_rows], dtype=float)
        recon_values = np.asarray(
            [row["temperature_reconstructed_k"] for row in layer_rows],
            dtype=float,
        )

        axis.plot(
            p_values,
            true_values,
            color="#0057ff",
            marker="o",
            markersize=3.4,
            markerfacecolor="none",
            markeredgewidth=0.8,
            linewidth=1.0,
            label=r"$T^{\mathrm{exa}}$",
        )
        axis.plot(
            p_values,
            recon_values,
            color="#ff3b1f",
            marker="^",
            markersize=3.4,
            markerfacecolor="none",
            markeredgewidth=0.8,
            linestyle="--",
            linewidth=0.95,
            label=r"$T^{\mathrm{rec}}$",
        )
        axis.text(
            0.03,
            0.92,
            rf"({panel}) $k={layer}$",
            transform=axis.transAxes,
            fontsize=11,
        )
        y_min, y_max = _layer_limits(np.concatenate([true_values, recon_values]))
        axis.set_ylim(y_min, y_max)
        axis.set_xlim(float(p_values[0]), float(p_values[-1]))
        axis.set_xlabel(r"$p$", fontsize=11)
        axis.set_ylabel(r"$T$ (K)", fontsize=11)
        axis.tick_params(direction="in", which="both", top=True, right=True)
        axis.legend(loc="lower center", frameon=False, fontsize=9, handlelength=2.0)
        for spine in axis.spines.values():
            spine.set_linewidth(1.0)

    # Keep the exported image itself caption-free so it can be inserted into a
    # thesis with the formal caption handled by the document template.
    fig.subplots_adjust(left=0.10, right=0.98, top=0.96, bottom=0.095, wspace=0.22, hspace=0.30)

    png_path = outdir / f"{output_stem}.png"
    fig.savefig(png_path)
    fig.savefig(png_path.with_suffix(".pdf"))
    fig.savefig(png_path.with_suffix(".svg"))
    plt.close(fig)

    abs_diff = np.asarray([row["abs_diff_k"] for row in rows], dtype=float)
    rel_error = np.asarray([row["relative_error_percent"] for row in rows], dtype=float)
    metadata = {
        "run_dir": str(run_dir.relative_to(REPO_ROOT) if run_dir.is_relative_to(REPO_ROOT) else run_dir),
        "grid_shape": list(inferred_grid_shape),
        "layers": list(layers),
        "figure_png": str(png_path.relative_to(REPO_ROOT)),
        "figure_pdf": str(png_path.with_suffix(".pdf").relative_to(REPO_ROOT)),
        "figure_svg": str(png_path.with_suffix(".svg").relative_to(REPO_ROOT)),
        "source_csv": str(csv_path.relative_to(REPO_ROOT)),
        "selected_layer_point_count": int(len(rows)),
        "selected_layer_mean_abs_diff_k": float(abs_diff.mean()),
        "selected_layer_rmse_k": float(np.sqrt(np.mean(abs_diff**2))),
        "selected_layer_mean_relative_error_percent": float(rel_error.mean()),
        "selected_layer_max_relative_error_percent": float(rel_error.max()),
    }
    metadata_path = outdir / f"{output_stem}_summary.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    metadata["summary_json"] = str(metadata_path.relative_to(REPO_ROOT))
    return metadata


def _parse_layers(values: list[int] | None) -> tuple[int, ...]:
    return tuple(values) if values is not None else DEFAULT_LAYERS


def _parse_grid_shape(values: list[int] | None) -> tuple[int, int, int] | None:
    if values is None:
        return None
    if len(values) != 3:
        raise ValueError("--grid-shape expects exactly three integers.")
    return tuple(int(v) for v in values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument(
        "--output-stem",
        default="project_fig6_8_layer_temperature_profiles_noise00_grid12_seed000_gaostyle",
    )
    parser.add_argument("--grid-shape", type=int, nargs=3, default=None)
    parser.add_argument("--layers", type=int, nargs=4, default=None)
    args = parser.parse_args()

    metadata = build_figure(
        run_dir=args.run_dir.resolve(),
        outdir=args.outdir.resolve(),
        output_stem=str(args.output_stem),
        grid_shape=_parse_grid_shape(args.grid_shape),
        layers=_parse_layers(args.layers),
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
