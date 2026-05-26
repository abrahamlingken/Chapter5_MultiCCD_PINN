"""Build figures for the z-face CCD joint-inverse detector sweep."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Current.Evaluation.build_joint_inverse_zface_sweep_summary import _layer_metrics


REPO_ROOT = Path(__file__).resolve().parents[2]

STRATEGY_ORDER = [
    "BASELINE_12CCD",
    "Z_CENTER_0.5",
    "Z_DIAG_0.2_0.8",
    "Z_DIAG_0.2_0.5_0.8",
]
STRATEGY_LABELS = {
    "BASELINE_12CCD": "12CCD",
    "Z_CENTER_0.5": "Z-center",
    "Z_DIAG_0.2_0.8": "Z-diag 0.2/0.8",
    "Z_DIAG_0.2_0.5_0.8": "Z-diag 0.2/0.5/0.8",
}
STRATEGY_COLORS = {
    "BASELINE_12CCD": "#4C566A",
    "Z_CENTER_0.5": "#2A9D8F",
    "Z_DIAG_0.2_0.8": "#E9A23B",
    "Z_DIAG_0.2_0.5_0.8": "#C05746",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _as_float(value: object) -> float | None:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    candidate = base_dir / path
    if candidate.exists():
        return candidate
    return REPO_ROOT / path


def _metric_values(rows: list[dict[str, object]], field: str) -> list[float]:
    return [number for number in (_as_float(row.get(field)) for row in rows) if number is not None]


def _mean_std(rows: list[dict[str, object]], field: str) -> tuple[float | None, float | None]:
    values = _metric_values(rows, field)
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], 0.0
    return float(np.mean(values)), float(np.std(values, ddof=1))


def _baseline_seed_rows(path: Path, base_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in _read_csv(path):
        if row.get("architecture") != "4x64":
            continue
        summary_text = row.get("summary_path", "")
        if not summary_text:
            continue
        summary_path = _resolve_path(summary_text, base_dir)
        if not summary_path.exists():
            continue
        enriched: dict[str, object] = dict(row)
        enriched["strategy"] = "BASELINE_12CCD"
        enriched["n_detectors"] = 12
        enriched["measurement_count"] = 10800
        enriched.update(_layer_metrics(summary_path))
        rows.append(enriched)
    return rows


def _zface_seed_rows(path: Path, base_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in _read_csv(path):
        summary_text = row.get("summary_path", "")
        if summary_text:
            summary_path = _resolve_path(summary_text, base_dir)
            row["summary_path"] = str(summary_path if summary_path.exists() else summary_text)
        rows.append(dict(row))
    return rows


def _group_by_strategy(rows: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        strategy = str(row.get("strategy", "unknown"))
        grouped[strategy].append(row)
    return grouped


def _ordered_strategies(grouped: dict[str, list[dict[str, object]]]) -> list[str]:
    known = [strategy for strategy in STRATEGY_ORDER if strategy in grouped]
    extras = sorted(strategy for strategy in grouped if strategy not in STRATEGY_ORDER)
    return known + extras


def _setup_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "SimSun", "DejaVu Serif"],
            "axes.unicode_minus": False,
            "figure.dpi": 160,
            "savefig.dpi": 300,
        }
    )


def _plot_metric_overview(rows: list[dict[str, object]], output: Path) -> Path:
    grouped = _group_by_strategy(rows)
    strategies = _ordered_strategies(grouped)
    metrics = [
        ("temperature_rmse_k", "Temperature RMSE [K]"),
        ("z_boundary_temperature_mae_k", "z=0/1 boundary MAE [K]"),
        ("ib_relative_l2", "Ib Rel-L2"),
        ("measurement_relative_l2", "Measurement Rel-L2"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.2), constrained_layout=True)
    for ax, (field, ylabel) in zip(axes.reshape(-1), metrics):
        means: list[float] = []
        stds: list[float] = []
        colors: list[str] = []
        labels: list[str] = []
        for strategy in strategies:
            mean, std = _mean_std(grouped[strategy], field)
            if mean is None:
                continue
            labels.append(STRATEGY_LABELS.get(strategy, strategy))
            means.append(mean)
            stds.append(std or 0.0)
            colors.append(STRATEGY_COLORS.get(strategy, "#607D8B"))
        xs = np.arange(len(labels))
        ax.bar(xs, means, yerr=stds, capsize=4, color=colors, edgecolor="#1f2933", linewidth=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.22)
        for index, value in enumerate(means):
            ax.text(index, value, f"{value:.3g}", ha="center", va="bottom", fontsize=8.5)
    fig.suptitle("Z-face CCD observability sweep", fontsize=14, weight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def _plot_seed_scatter(rows: list[dict[str, object]], output: Path) -> Path:
    grouped = _group_by_strategy(rows)
    strategies = _ordered_strategies(grouped)
    metrics = [
        ("temperature_rmse_k", "Temperature RMSE [K]"),
        ("z_boundary_temperature_mae_k", "z=0/1 boundary MAE [K]"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)
    for ax, (field, ylabel) in zip(axes, metrics):
        for x_index, strategy in enumerate(strategies):
            current = sorted(grouped[strategy], key=lambda row: str(row.get("seed_index", "")))
            ys = _metric_values(current, field)
            if not ys:
                continue
            jitter = np.linspace(-0.08, 0.08, len(ys)) if len(ys) > 1 else np.array([0.0])
            color = STRATEGY_COLORS.get(strategy, "#607D8B")
            ax.scatter(np.full(len(ys), x_index) + jitter, ys, s=54, color=color, edgecolor="white", linewidth=0.8, zorder=3)
            mean = float(np.mean(ys))
            ax.hlines(mean, x_index - 0.22, x_index + 0.22, color="#1f2933", linewidth=1.8)
        ax.set_xticks(np.arange(len(strategies)))
        ax.set_xticklabels([STRATEGY_LABELS.get(s, s) for s in strategies], rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.22)
    fig.suptitle("Seed-level reconstruction variability", fontsize=14, weight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def _load_layer_profile(summary_path: Path) -> tuple[np.ndarray, np.ndarray]:
    grid_xyz = np.load(summary_path.parent / "grid_xyz.npy").reshape(-1, 3)
    temp_true = np.load(summary_path.parent / "temperature_true_k.npy").reshape(-1)
    temp_recon = np.load(summary_path.parent / "temperature_reconstructed_k.npy").reshape(-1)
    z_values = grid_xyz[:, 2]
    z_unique = np.unique(np.round(z_values, 12))
    layer_mae = []
    abs_err = np.abs(temp_recon - temp_true)
    for z_value in z_unique:
        mask = np.isclose(z_values, z_value)
        layer_mae.append(float(np.mean(abs_err[mask])))
    return z_unique, np.asarray(layer_mae, dtype=np.float64)


def _summary_path_from_row(row: dict[str, object]) -> Path | None:
    value = row.get("summary_path")
    if not value:
        return None
    path = Path(str(value))
    return path if path.exists() else None


def _plot_layer_profile(rows: list[dict[str, object]], output: Path) -> Path | None:
    zface_rows = [
        row
        for row in rows
        if row.get("strategy") != "BASELINE_12CCD" and _as_float(row.get("temperature_rmse_k")) is not None
    ]
    if not zface_rows:
        return None
    best = min(zface_rows, key=lambda row: float(_as_float(row.get("temperature_rmse_k")) or np.inf))
    best_seed = str(best.get("seed_index", ""))
    baseline = next(
        (
            row
            for row in rows
            if row.get("strategy") == "BASELINE_12CCD" and str(row.get("seed_index", "")) == best_seed
        ),
        None,
    )

    best_path = _summary_path_from_row(best)
    if best_path is None:
        return None
    profiles: list[tuple[str, np.ndarray, np.ndarray, str]] = []
    z_values, layer_mae = _load_layer_profile(best_path)
    profiles.append((STRATEGY_LABELS.get(str(best.get("strategy")), str(best.get("strategy"))), z_values, layer_mae, STRATEGY_COLORS.get(str(best.get("strategy")), "#2A9D8F")))
    if baseline is not None:
        baseline_path = _summary_path_from_row(baseline)
        if baseline_path is not None:
            z_base, mae_base = _load_layer_profile(baseline_path)
            profiles.insert(0, ("12CCD baseline", z_base, mae_base, STRATEGY_COLORS["BASELINE_12CCD"]))

    fig, ax = plt.subplots(figsize=(7.4, 4.6), constrained_layout=True)
    for label, z_values, layer_mae, color in profiles:
        ax.plot(z_values, layer_mae, marker="o", linewidth=2.0, color=color, label=label)
    ax.set_xlabel("z")
    ax.set_ylabel("Mean absolute temperature error [K]")
    ax.set_title(f"z-layer error profile, seed {best_seed}", fontsize=13, weight="bold")
    ax.grid(alpha=0.24)
    ax.legend(frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def _write_source_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "strategy",
        "seed_index",
        "n_detectors",
        "measurement_count",
        "temperature_rmse_k",
        "temperature_relative_l2",
        "temperature_mean_abs_diff_k",
        "z_boundary_temperature_mae_k",
        "z_interior_temperature_mae_k",
        "ib_relative_l2",
        "measurement_relative_l2",
        "summary_path",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zface-seed-csv",
        type=Path,
        default=REPO_ROOT / "Reports" / "Chapter5_Inverse" / "zface_sweep_pure_absorption_grid12_i4x64_seed_rows.csv",
    )
    parser.add_argument(
        "--baseline-seed-csv",
        type=Path,
        default=REPO_ROOT / "Reports" / "Chapter5_Inverse" / "i_network_sweep_pure_absorption_grid12_ccd30_seed_rows.csv",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=REPO_ROOT / "docs" / "figures" / "chapter5_inverse_zface",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    _setup_matplotlib()
    zface_csv = args.zface_seed_csv.resolve()
    baseline_csv = args.baseline_seed_csv.resolve()
    outdir = args.outdir.resolve()

    zface_rows = _zface_seed_rows(zface_csv, REPO_ROOT)
    baseline_rows = _baseline_seed_rows(baseline_csv, REPO_ROOT)
    rows = baseline_rows + zface_rows
    if not rows:
        raise FileNotFoundError("No z-face or baseline seed rows were available for plotting.")

    generated: list[Path] = [
        _plot_metric_overview(rows, outdir / "zface_sweep_metric_overview.png"),
        _plot_seed_scatter(rows, outdir / "zface_sweep_seed_scatter.png"),
    ]
    layer_profile = _plot_layer_profile(rows, outdir / "zface_sweep_z_layer_error_profile.png")
    if layer_profile is not None:
        generated.append(layer_profile)

    source_csv = outdir / "zface_sweep_figure_source_rows.csv"
    _write_source_csv(rows, source_csv)
    expected_zface_seed_count = 9
    manifest = {
        "zface_seed_csv": str(zface_csv),
        "baseline_seed_csv": str(baseline_csv),
        "zface_seed_rows": len(zface_rows),
        "baseline_seed_rows": len(baseline_rows),
        "expected_zface_seed_rows": expected_zface_seed_count,
        "zface_complete": len(zface_rows) >= expected_zface_seed_count,
        "generated": [str(path) for path in generated],
        "source_csv": str(source_csv),
    }
    manifest_path = outdir / "zface_sweep_figures_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
