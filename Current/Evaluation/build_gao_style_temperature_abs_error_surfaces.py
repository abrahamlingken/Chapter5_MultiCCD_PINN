"""Build a Gao Fig. 6-9 style layer-wise absolute temperature-error surface figure.

This companion figure uses the same 2x2 layer layout as the project Fig. 6-9
relative-error plot, but visualizes the physical absolute temperature error
|T_recon - T_true| in Kelvin.  It is useful for checking where the reconstructed
temperature field is really biased in physical units.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FormatStrFormatter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  # Registers the 3D projection.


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
DEFAULT_LAYERS = (2, 5, 7, 10)
PANEL_LABELS = ("a", "b", "c", "d")


GAO_LIKE_CMAP = LinearSegmentedColormap.from_list(
    "gao_like_blue_cyan_green_yellow",
    [
        (0.08, 0.12, 0.70),
        (0.10, 0.42, 0.95),
        (0.00, 0.75, 0.95),
        (0.15, 0.85, 0.45),
        (0.78, 0.95, 0.12),
        (1.00, 0.88, 0.06),
    ],
    N=256,
)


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


def _load_grid_xyz(run_dir: Path, count: int) -> np.ndarray | None:
    grid_path = run_dir / "grid_xyz.npy"
    if not grid_path.exists():
        return None
    grid_xyz = np.load(grid_path).astype(float)
    if grid_xyz.shape != (count, 3):
        raise ValueError(f"grid_xyz.npy has shape {grid_xyz.shape}, expected ({count}, 3).")
    return grid_xyz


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


def _extract_abs_error_layers(
    true: np.ndarray,
    recon: np.ndarray,
    grid_shape: tuple[int, int, int],
    layers: tuple[int, ...],
    grid_xyz: np.ndarray | None = None,
) -> dict[int, np.ndarray]:
    nx, ny, nz = grid_shape
    layers_data: dict[int, np.ndarray] = {}
    abs_error = np.abs(recon - true)
    if grid_xyz is not None:
        x_values = np.unique(np.round(grid_xyz[:, 0], 12))
        y_values = np.unique(np.round(grid_xyz[:, 1], 12))
        z_values = np.unique(np.round(grid_xyz[:, 2], 12))
        if (x_values.size, y_values.size, z_values.size) != (nx, ny, nz):
            raise ValueError(
                "grid_xyz unique coordinate counts do not match grid_shape: "
                f"{(x_values.size, y_values.size, z_values.size)} vs {grid_shape}."
            )
        for layer in layers:
            if layer < 1 or layer > nz:
                raise ValueError(f"Layer k={layer} is outside the 1-based range [1, {nz}].")
            z_value = z_values[layer - 1]
            mask = np.isclose(grid_xyz[:, 2], z_value)
            order = np.lexsort((grid_xyz[mask, 0], grid_xyz[mask, 1]))
            layers_data[layer] = abs_error[mask][order].reshape(ny, nx)
        return layers_data

    layer_size = nx * ny
    for layer in layers:
        if layer < 1 or layer > nz:
            raise ValueError(f"Layer k={layer} is outside the 1-based range [1, {nz}].")
        start = (layer - 1) * layer_size
        end = layer * layer_size
        true_layer = true[start:end].reshape(ny, nx)
        recon_layer = recon[start:end].reshape(ny, nx)
        layers_data[layer] = np.abs(recon_layer - true_layer)
    return layers_data


def _write_csv(path: Path, layers_data: dict[int, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["layer_k", "ix", "iy", "x", "y", "abs_error_k"],
        )
        writer.writeheader()
        for layer, data in layers_data.items():
            ny, nx = data.shape
            for iy in range(ny):
                for ix in range(nx):
                    writer.writerow(
                        {
                            "layer_k": layer,
                            "ix": ix + 1,
                            "iy": iy + 1,
                            "x": ix / max(nx - 1, 1),
                            "y": iy / max(ny - 1, 1),
                            "abs_error_k": float(data[iy, ix]),
                        }
                    )


def _rounded_vmax_k(values: np.ndarray) -> float:
    vmax = float(np.nanmax(values))
    if vmax <= 0.0:
        return 1.0
    if vmax <= 10.0:
        return math.ceil(vmax)
    if vmax <= 50.0:
        return math.ceil(vmax / 5.0) * 5.0
    return math.ceil(vmax / 10.0) * 10.0


def _relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _top_error_points(
    abs_error: np.ndarray,
    grid_xyz: np.ndarray,
    count: int = 10,
) -> list[dict[str, float | int]]:
    x_values = np.unique(np.round(grid_xyz[:, 0], 12))
    y_values = np.unique(np.round(grid_xyz[:, 1], 12))
    z_values = np.unique(np.round(grid_xyz[:, 2], 12))
    flat_indices = np.argsort(abs_error.reshape(-1))[-count:][::-1]
    rows: list[dict[str, float | int]] = []
    for flat_index in flat_indices:
        x, y, z = grid_xyz[int(flat_index)]
        ix = int(np.argmin(np.abs(x_values - x))) + 1
        iy = int(np.argmin(np.abs(y_values - y))) + 1
        layer = int(np.argmin(np.abs(z_values - z))) + 1
        rows.append(
            {
                "layer_k": layer,
                "ix": ix,
                "iy": iy,
                "x": float(x),
                "y": float(y),
                "z": float(z),
                "abs_error_k": float(abs_error[int(flat_index)]),
            }
        )
    return rows


def build_figure(
    *,
    run_dir: Path,
    outdir: Path,
    output_stem: str,
    grid_shape: tuple[int, int, int] | None,
    layers: tuple[int, ...],
) -> dict[str, object]:
    if len(layers) != 4:
        raise ValueError("Gao Fig. 6-9 style output expects exactly four layers.")
    _setup_matplotlib()
    outdir.mkdir(parents=True, exist_ok=True)

    true, recon = _load_temperature_arrays(run_dir)
    inferred_grid_shape = _infer_grid_shape(true.size, grid_shape)
    nx, ny, nz = inferred_grid_shape
    abs_error = np.abs(recon - true)
    grid_xyz = _load_grid_xyz(run_dir, true.size)
    if grid_xyz is None:
        xs = (np.arange(nx, dtype=np.float64) + 0.5) / float(nx)
        ys = (np.arange(ny, dtype=np.float64) + 0.5) / float(ny)
        zs = (np.arange(nz, dtype=np.float64) + 0.5) / float(nz)
        xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="xy")
        grid_xyz = np.column_stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)])
    layers_data = _extract_abs_error_layers(true, recon, inferred_grid_shape, layers, grid_xyz)
    all_values = np.concatenate([data.reshape(-1) for data in layers_data.values()])
    row_values = [
        np.concatenate([layers_data[layer].reshape(-1) for layer in layers[:2]]),
        np.concatenate([layers_data[layer].reshape(-1) for layer in layers[2:]]),
    ]
    row_vmax = [_rounded_vmax_k(values) for values in row_values]
    row_norms = [mpl.colors.Normalize(vmin=0.0, vmax=value) for value in row_vmax]
    cmap = GAO_LIKE_CMAP

    csv_path = outdir / f"{output_stem}_source.csv"
    _write_csv(csv_path, layers_data)

    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    x_grid, y_grid = np.meshgrid(x, y)

    fig = plt.figure(figsize=(6.9, 5.05))
    axes = [
        fig.add_subplot(2, 2, 1, projection="3d"),
        fig.add_subplot(2, 2, 2, projection="3d"),
        fig.add_subplot(2, 2, 3, projection="3d"),
        fig.add_subplot(2, 2, 4, projection="3d"),
    ]

    for index, (axis, panel, layer) in enumerate(zip(axes, PANEL_LABELS, layers, strict=True)):
        row_index = index // 2
        norm = row_norms[row_index]
        zmax = row_vmax[row_index]
        z = layers_data[layer]
        axis.plot_surface(
            x_grid,
            y_grid,
            z,
            rstride=1,
            cstride=1,
            linewidth=0.15,
            edgecolor=(0.35, 0.35, 0.35, 0.30),
            antialiased=True,
            cmap=cmap,
            norm=norm,
            shade=True,
        )
        axis.text2D(0.05, 0.88, rf"({panel}) $k={layer}$", transform=axis.transAxes, fontsize=10.5)
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.set_zlim(0.0, zmax)
        axis.set_xlabel(r"$x$", labelpad=-4, fontsize=9.5)
        axis.set_ylabel(r"$y$", labelpad=-4, fontsize=9.5)
        axis.set_zlabel("")
        if index % 2 == 0:
            axis.text2D(-0.19, 0.48, r"$|\Delta T|$ (K)", transform=axis.transAxes, rotation=90, fontsize=9.5)
        axis.view_init(elev=25, azim=-135)
        axis.tick_params(labelsize=8, pad=0)
        axis.xaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        axis.yaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        axis.zaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        axis.grid(True)

    for bounds, norm in (
        ([0.905, 0.585, 0.017, 0.285], row_norms[0]),
        ([0.905, 0.135, 0.017, 0.285], row_norms[1]),
    ):
        scalar_mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        scalar_mappable.set_array([])
        cbar_ax = fig.add_axes(bounds)
        cbar = fig.colorbar(scalar_mappable, cax=cbar_ax)
        cbar.set_ticks(np.linspace(0.0, float(norm.vmax), 8))
        cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        cbar.ax.set_title("K", fontsize=10, pad=5)
        cbar.ax.tick_params(labelsize=8)

    fig.subplots_adjust(left=0.075, right=0.865, top=0.97, bottom=0.055, wspace=-0.02, hspace=0.02)

    png_path = outdir / f"{output_stem}.png"
    fig.savefig(png_path)
    fig.savefig(png_path.with_suffix(".pdf"))
    fig.savefig(png_path.with_suffix(".svg"))
    plt.close(fig)

    metadata = {
        "run_dir": _relative_path(run_dir),
        "grid_shape": list(inferred_grid_shape),
        "grid_axis_source": "grid_xyz.npy" if (run_dir / "grid_xyz.npy").exists() else "flat_legacy_order",
        "layers": list(layers),
        "layer_mapping_note": "Gao used k=2,4,6,8 on a 10x10x10 grid; this project uses k=2,5,7,10 to preserve similar relative depth positions on a 12x12x12 grid.",
        "figure_png": _relative_path(png_path),
        "figure_pdf": _relative_path(png_path.with_suffix(".pdf")),
        "figure_svg": _relative_path(png_path.with_suffix(".svg")),
        "source_csv": _relative_path(csv_path),
        "selected_layer_point_count": int(all_values.size),
        "selected_layer_mean_abs_error_k": float(np.mean(all_values)),
        "selected_layer_max_abs_error_k": float(np.max(all_values)),
        "selected_layer_rmse_abs_error_k": float(np.sqrt(np.mean(all_values**2))),
        "full_field_mean_abs_error_k": float(np.mean(abs_error)),
        "full_field_max_abs_error_k": float(np.max(abs_error)),
        "full_field_rmse_abs_error_k": float(np.sqrt(np.mean(abs_error**2))),
        "row_colorbar_vmax_k": [float(value) for value in row_vmax],
        "top_abs_error_points": _top_error_points(abs_error, grid_xyz, count=10),
    }
    summary_path = outdir / f"{output_stem}_summary.json"
    summary_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    metadata["summary_json"] = _relative_path(summary_path)
    return metadata


def _parse_grid_shape(values: list[int] | None) -> tuple[int, int, int] | None:
    if values is None:
        return None
    if len(values) != 3:
        raise ValueError("--grid-shape expects exactly three integers.")
    return tuple(int(v) for v in values)


def _parse_layers(values: list[int] | None) -> tuple[int, ...]:
    return tuple(values) if values is not None else DEFAULT_LAYERS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument(
        "--output-stem",
        default="project_abs_temperature_error_surfaces_noise00_grid12_seed000_scaledlayers_gaostyle",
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
