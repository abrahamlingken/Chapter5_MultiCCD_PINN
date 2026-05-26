"""Build a presentation-style temperature reconstruction figure.

The figure is intended for reporting joint inverse PINN results: it compares
truth, reconstruction, and absolute error across multiple z slices, then adds
global diagnostic panels for value consistency and error distribution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _load_summary(run_dir: Path) -> dict[str, object]:
    summary_path = run_dir / "joint_inverse_summary.json"
    if not summary_path.exists():
        summary_path = run_dir / "joint_inverse_reconstruction_eval.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Cannot find summary JSON in {run_dir}")
    return _load_json(summary_path)


def _volume_from_points(
    grid_xyz: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grid_xyz = np.asarray(grid_xyz, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if grid_xyz.shape[0] != values.size:
        raise ValueError(f"grid/value size mismatch: {grid_xyz.shape[0]} vs {values.size}")

    x_vals = np.unique(grid_xyz[:, 0])
    y_vals = np.unique(grid_xyz[:, 1])
    z_vals = np.unique(grid_xyz[:, 2])
    volume = np.full((y_vals.size, x_vals.size, z_vals.size), np.nan, dtype=np.float64)

    xi = np.searchsorted(x_vals, grid_xyz[:, 0])
    yi = np.searchsorted(y_vals, grid_xyz[:, 1])
    zi = np.searchsorted(z_vals, grid_xyz[:, 2])
    volume[yi, xi, zi] = values
    if np.isnan(volume).any():
        raise ValueError("The reconstruction grid is incomplete and cannot be reshaped.")
    return x_vals, y_vals, z_vals, volume


def _nearest_index(values: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(np.asarray(values, dtype=np.float64) - float(target))))


def _nearest_indices(values: np.ndarray, targets: Iterable[float]) -> list[int]:
    used: list[int] = []
    for target in targets:
        idx = _nearest_index(values, float(target))
        if idx not in used:
            used.append(idx)
    return used


def _metric(summary: dict[str, object], group: str, name: str, fallback: float = np.nan) -> float:
    try:
        evaluation = summary["evaluation"]
        if not isinstance(evaluation, dict):
            return fallback
        metrics = evaluation[group]
        if not isinstance(metrics, dict):
            return fallback
        return float(metrics[name])
    except (KeyError, TypeError, ValueError):
        return fallback


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a presentation-style true/reconstructed temperature comparison figure."
    )
    parser.add_argument("--run-dir", required=True, help="Run directory containing temperature .npy files.")
    parser.add_argument(
        "--z-slices",
        type=float,
        nargs="+",
        default=[0.2, 0.5, 0.8],
        help="Requested z slices. The nearest reconstruction-grid planes are used.",
    )
    parser.add_argument("--output", default=None, help="Output image path. Defaults inside run-dir.")
    parser.add_argument("--dpi", type=int, default=240)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    run_dir = Path(args.run_dir)
    summary = _load_summary(run_dir)

    grid_xyz = np.load(run_dir / "grid_xyz.npy")
    t_true = np.load(run_dir / "temperature_true_k.npy")
    t_recon = np.load(run_dir / "temperature_reconstructed_k.npy")

    x_vals, y_vals, z_vals, true_vol = _volume_from_points(grid_xyz, t_true)
    _, _, _, recon_vol = _volume_from_points(grid_xyz, t_recon)
    err_vol = recon_vol - true_vol
    abs_err_vol = np.abs(err_vol)

    slice_indices = _nearest_indices(z_vals, args.z_slices)
    if not slice_indices:
        raise ValueError("No z slices selected.")

    ix_mid = _nearest_index(x_vals, 0.5)
    iy_mid = _nearest_index(y_vals, 0.5)
    iz_mid = _nearest_index(z_vals, 0.5)

    t_min = float(min(np.min(true_vol), np.min(recon_vol)))
    t_max = float(max(np.max(true_vol), np.max(recon_vol)))
    err_max = float(max(np.max(abs_err_vol), 1.0e-8))
    extent = [float(x_vals.min()), float(x_vals.max()), float(y_vals.min()), float(y_vals.max())]

    rel_l2 = _metric(summary, "temperature_reconstruction", "relative_l2")
    mean_rel = _metric(summary, "temperature_reconstruction", "mean_relative_error")
    max_rel = _metric(summary, "temperature_reconstruction", "max_relative_error")
    rmse_k = _metric(summary, "temperature_reconstruction", "rmse_k")
    max_abs_k = _metric(summary, "temperature_reconstruction", "max_abs_diff_k")
    meas_rel_l2 = _metric(summary, "measurement_fit", "relative_l2")

    fig = plt.figure(figsize=(18.5, 5.0 + 3.65 * len(slice_indices)), constrained_layout=True)
    gs = fig.add_gridspec(len(slice_indices) + 1, 3, height_ratios=[1.0] * len(slice_indices) + [0.9])

    temp_axes = []
    err_axes = []
    for row, iz in enumerate(slice_indices):
        z_value = z_vals[iz]
        ax_true = fig.add_subplot(gs[row, 0])
        ax_recon = fig.add_subplot(gs[row, 1])
        ax_err = fig.add_subplot(gs[row, 2])
        temp_axes.extend([ax_true, ax_recon])
        err_axes.append(ax_err)

        im_true = ax_true.imshow(
            true_vol[:, :, iz],
            origin="lower",
            extent=extent,
            cmap="inferno",
            vmin=t_min,
            vmax=t_max,
            aspect="equal",
        )
        ax_true.set_title(f"True T, z={z_value:.3f}", fontsize=12, weight="bold")

        im_recon = ax_recon.imshow(
            recon_vol[:, :, iz],
            origin="lower",
            extent=extent,
            cmap="inferno",
            vmin=t_min,
            vmax=t_max,
            aspect="equal",
        )
        ax_recon.set_title(f"Reconstructed T, z={z_value:.3f}", fontsize=12, weight="bold")

        im_err = ax_err.imshow(
            abs_err_vol[:, :, iz],
            origin="lower",
            extent=extent,
            cmap="magma",
            vmin=0.0,
            vmax=err_max,
            aspect="equal",
        )
        ax_err.set_title(f"Absolute error, z={z_value:.3f}", fontsize=12, weight="bold")

        for ax in (ax_true, ax_recon, ax_err):
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.tick_params(labelsize=9)

    cbar_temp = fig.colorbar(im_recon, ax=temp_axes, fraction=0.020, pad=0.012)
    cbar_temp.set_label("Temperature [K]")
    cbar_err = fig.colorbar(im_err, ax=err_axes, fraction=0.028, pad=0.012)
    cbar_err.set_label("Absolute error [K]")

    ax_scatter = fig.add_subplot(gs[len(slice_indices), 0])
    ax_hist = fig.add_subplot(gs[len(slice_indices), 1])
    ax_line = fig.add_subplot(gs[len(slice_indices), 2])

    flat_true = np.asarray(t_true, dtype=np.float64).reshape(-1)
    flat_recon = np.asarray(t_recon, dtype=np.float64).reshape(-1)
    flat_abs_err = np.abs(flat_recon - flat_true)

    ax_scatter.scatter(flat_true, flat_recon, s=14, c=flat_abs_err, cmap="magma", alpha=0.78, edgecolors="none")
    lim_min = float(min(flat_true.min(), flat_recon.min()))
    lim_max = float(max(flat_true.max(), flat_recon.max()))
    ax_scatter.plot([lim_min, lim_max], [lim_min, lim_max], color="black", linewidth=1.3, linestyle="--")
    ax_scatter.set_xlim(lim_min, lim_max)
    ax_scatter.set_ylim(lim_min, lim_max)
    ax_scatter.set_title("Pointwise consistency", fontsize=12, weight="bold")
    ax_scatter.set_xlabel("True T [K]")
    ax_scatter.set_ylabel("Reconstructed T [K]")
    ax_scatter.grid(alpha=0.22)

    ax_hist.hist(flat_abs_err, bins=34, color="#315f72", alpha=0.88)
    ax_hist.axvline(float(np.mean(flat_abs_err)), color="#e8b44b", linewidth=2.0, label=f"MAE={np.mean(flat_abs_err):.2f} K")
    ax_hist.axvline(float(rmse_k), color="#bf4b4b", linewidth=2.0, linestyle="--", label=f"RMSE={rmse_k:.2f} K")
    ax_hist.set_title("Absolute error distribution", fontsize=12, weight="bold")
    ax_hist.set_xlabel("|T_recon - T_true| [K]")
    ax_hist.set_ylabel("Grid-point count")
    ax_hist.grid(axis="y", alpha=0.22)
    ax_hist.legend(frameon=False, fontsize=9)

    true_line = true_vol[iy_mid, :, iz_mid]
    recon_line = recon_vol[iy_mid, :, iz_mid]
    ax_line.plot(x_vals, true_line, color="#1f1f1f", linewidth=2.4, label="True")
    ax_line.plot(x_vals, recon_line, color="#ce5a35", linewidth=2.4, linestyle="--", label="Recon")
    ax_line.fill_between(x_vals, true_line, recon_line, color="#ce5a35", alpha=0.16, linewidth=0)
    ax_line.set_title(f"Centerline at y={y_vals[iy_mid]:.3f}, z={z_vals[iz_mid]:.3f}", fontsize=12, weight="bold")
    ax_line.set_xlabel("x")
    ax_line.set_ylabel("Temperature [K]")
    ax_line.grid(alpha=0.22)
    ax_line.legend(frameon=False, fontsize=9)

    run_name = str(summary.get("run_name", run_dir.name))
    quality_name = str(summary.get("quality_name", "unknown"))
    metric_text = (
        f"RMSE={rmse_k:.2f} K   MAE={np.mean(flat_abs_err):.2f} K   "
        f"Rel-L2={rel_l2:.3%}   Mean rel. err={mean_rel:.3%}   "
        f"Max abs. err={max_abs_k:.2f} K   Max rel. err={max_rel:.3%}   "
        f"Measurement Rel-L2={meas_rel_l2:.3%}"
    )
    fig.suptitle(
        f"Grid10 Points-Large Joint Inverse Temperature Reconstruction\n"
        f"{run_name} / {quality_name}\n{metric_text}",
        fontsize=15,
        weight="bold",
    )

    output_path = (
        Path(args.output)
        if args.output is not None
        else run_dir / "joint_inverse_temperature_showcase_grid10_points_large.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
