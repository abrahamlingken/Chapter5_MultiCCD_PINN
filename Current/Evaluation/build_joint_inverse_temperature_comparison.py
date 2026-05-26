"""Build a visual temperature-field comparison for a joint inverse run."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Current.Utils.io_formats import load_json


def _load_summary(run_dir: Path) -> dict[str, object]:
    summary_path = run_dir / "joint_inverse_summary.json"
    if not summary_path.exists():
        summary_path = run_dir / "joint_inverse_reconstruction_eval.json"
    return load_json(summary_path)


def _rebuild_volume(grid_xyz: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grid_xyz = np.asarray(grid_xyz, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    x_unique = np.unique(grid_xyz[:, 0])
    y_unique = np.unique(grid_xyz[:, 1])
    z_unique = np.unique(grid_xyz[:, 2])

    volume = np.empty((y_unique.size, x_unique.size, z_unique.size), dtype=np.float64)
    xi = np.searchsorted(x_unique, grid_xyz[:, 0])
    yi = np.searchsorted(y_unique, grid_xyz[:, 1])
    zi = np.searchsorted(z_unique, grid_xyz[:, 2])
    volume[yi, xi, zi] = values
    return x_unique, y_unique, z_unique, volume


def _nearest_index(values: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(np.asarray(values, dtype=np.float64) - float(target))))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a truth-vs-reconstruction temperature comparison figure for a joint inverse run."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--z-slice", type=float, default=0.5)
    parser.add_argument("--output", default=None)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    run_dir = Path(args.run_dir)

    summary = _load_summary(run_dir)
    evaluation = summary["evaluation"]

    grid_xyz = np.load(run_dir / "grid_xyz.npy")
    t_true = np.load(run_dir / "temperature_true_k.npy")
    t_recon = np.load(run_dir / "temperature_reconstructed_k.npy")

    x_vals, y_vals, z_vals, true_vol = _rebuild_volume(grid_xyz, t_true)
    _, _, _, recon_vol = _rebuild_volume(grid_xyz, t_recon)
    abs_err_vol = np.abs(recon_vol - true_vol)

    ix_mid = _nearest_index(x_vals, 0.5)
    iy_mid = _nearest_index(y_vals, 0.5)
    iz_slice = _nearest_index(z_vals, float(args.z_slice))

    true_slice = true_vol[:, :, iz_slice]
    recon_slice = recon_vol[:, :, iz_slice]
    err_slice = abs_err_vol[:, :, iz_slice]

    true_line_x = true_vol[iy_mid, :, iz_slice]
    recon_line_x = recon_vol[iy_mid, :, iz_slice]
    true_line_y = true_vol[:, ix_mid, iz_slice]
    recon_line_y = recon_vol[:, ix_mid, iz_slice]
    true_line_z = true_vol[iy_mid, ix_mid, :]
    recon_line_z = recon_vol[iy_mid, ix_mid, :]

    vmin = float(min(np.min(true_slice), np.min(recon_slice)))
    vmax = float(max(np.max(true_slice), np.max(recon_slice)))
    err_vmax = float(np.max(err_slice))

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    extent = [float(x_vals.min()), float(x_vals.max()), float(y_vals.min()), float(y_vals.max())]

    im_true = axes[0, 0].imshow(
        true_slice,
        origin="lower",
        extent=extent,
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
    )
    axes[0, 0].set_title(f"True T at z={z_vals[iz_slice]:.3f}")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("y")

    im_recon = axes[0, 1].imshow(
        recon_slice,
        origin="lower",
        extent=extent,
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
    )
    axes[0, 1].set_title("Reconstructed T")
    axes[0, 1].set_xlabel("x")
    axes[0, 1].set_ylabel("y")

    im_err = axes[0, 2].imshow(
        err_slice,
        origin="lower",
        extent=extent,
        cmap="viridis",
        vmin=0.0,
        vmax=max(err_vmax, 1.0e-8),
        aspect="equal",
    )
    axes[0, 2].set_title("|T_recon - T_true|")
    axes[0, 2].set_xlabel("x")
    axes[0, 2].set_ylabel("y")

    axes[1, 0].plot(x_vals, true_line_x, label="True", linewidth=2.0)
    axes[1, 0].plot(x_vals, recon_line_x, label="Recon", linewidth=2.0, linestyle="--")
    axes[1, 0].set_title(f"Center line along x (y={y_vals[iy_mid]:.3f}, z={z_vals[iz_slice]:.3f})")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].set_ylabel("Temperature [K]")
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(y_vals, true_line_y, label="True", linewidth=2.0)
    axes[1, 1].plot(y_vals, recon_line_y, label="Recon", linewidth=2.0, linestyle="--")
    axes[1, 1].set_title(f"Center line along y (x={x_vals[ix_mid]:.3f}, z={z_vals[iz_slice]:.3f})")
    axes[1, 1].set_xlabel("y")
    axes[1, 1].set_ylabel("Temperature [K]")
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].legend()

    axes[1, 2].plot(z_vals, true_line_z, label="True", linewidth=2.0)
    axes[1, 2].plot(z_vals, recon_line_z, label="Recon", linewidth=2.0, linestyle="--")
    axes[1, 2].set_title(f"Center line along z (x={x_vals[ix_mid]:.3f}, y={y_vals[iy_mid]:.3f})")
    axes[1, 2].set_xlabel("z")
    axes[1, 2].set_ylabel("Temperature [K]")
    axes[1, 2].grid(alpha=0.3)
    axes[1, 2].legend()

    fig.colorbar(im_true, ax=axes[0, 0], fraction=0.046, pad=0.04, label="Temperature [K]")
    fig.colorbar(im_recon, ax=axes[0, 1], fraction=0.046, pad=0.04, label="Temperature [K]")
    fig.colorbar(im_err, ax=axes[0, 2], fraction=0.046, pad=0.04, label="Absolute error [K]")

    title = (
        f"Joint Inverse Temperature Reconstruction\n"
        f"run={summary.get('run_name', run_dir.name)} | "
        f"mean_rel_err={evaluation['temperature_reconstruction']['mean_relative_error']:.3%} | "
        f"max_rel_err={evaluation['temperature_reconstruction']['max_relative_error']:.3%} | "
        f"rmse={evaluation['temperature_reconstruction']['rmse_k']:.2f} K"
    )
    fig.suptitle(title, fontsize=14)

    output_path = (
        Path(args.output)
        if args.output is not None
        else run_dir / "joint_inverse_temperature_comparison.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(str(output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
