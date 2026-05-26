"""Build Gao Fig. 6-5/6-6 style inverse-reconstruction figures from project data.

The generated figures intentionally mirror the plotting structure in Gao
Baohai's doctoral thesis:

* Fig. 6-5: CCD-camera combination and measurement-noise effects.
* Fig. 6-6: CCD per-camera direction-resolution and measurement-noise effects.

The script does not train or recompute any model. It only reads existing
``joint_inverse_summary.json`` files and uses the pointwise relative temperature
RMSE percentage used by Gao's inverse-reconstruction section.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.axes import Axes


REPO_ROOT = Path(__file__).resolve().parents[2]

COMBO_ORDER = ["123", "25", "1346", "25811", "1346791012", "all12"]
COMBO_LABELS = {
    "123": "CCD (1)(2)(3)",
    "25": "CCD (2)(5)",
    "1346": "CCD (1)(3)(4)(6)",
    "25811": "CCD (2)(5)(8)(11)",
    "1346791012": "CCD (1)(3)(4)(6)(7)(9)(10)(12)",
    "all12": "Twelve CCDs",
}
COMBO_STYLES = {
    "123": ("#0072BD", "o"),
    "25": ("#D95319", "*"),
    "1346": ("#EDB120", "*"),
    "25811": ("#7E2F8E", "d"),
    "1346791012": ("#77AC30", "^"),
    "all12": ("#4DBEEE", "s"),
}

RES_ORDER = [20, 30, 40, 50, 60, 70]
RES_STYLES = {
    20: ("#FF0000", "*"),
    30: ("#EDB120", "^"),
    40: ("#D95319", "*"),
    50: ("#0072BD", "o"),
    60: ("#7E2F8E", "d"),
    70: ("#77AC30", "s"),
}


@dataclass(frozen=True)
class SummaryRow:
    source: str
    run_name: str
    combo: str | None
    resolution: int | None
    noise_percent: float
    ray_count: int
    temperature_rmse_percent: float
    temperature_relative_l2_percent: float
    temperature_rmse_k: float
    measurement_relative_l2_percent: float


def _parse_noise_percent(run_name: str) -> float | None:
    match = re.search(r"noise(\d+)", run_name)
    if not match:
        return None
    raw = match.group(1)
    if raw == "00":
        return 0.0
    return float(int(raw))


def _parse_combo(run_name: str) -> str | None:
    match = re.search(r"gao_fig65_(?:res_sweep_)?ccd([a-z0-9]+)", run_name)
    return match.group(1) if match else None


def _parse_resolution(run_name: str) -> int | None:
    match = re.search(r"_(\d+)x\1_noise", run_name)
    return int(match.group(1)) if match else None


def _row_from_summary(path: Path) -> SummaryRow | None:
    run_name = path.parents[1].name
    if "gao_fig65" not in run_name:
        return None
    noise_percent = _parse_noise_percent(run_name)
    combo = _parse_combo(run_name)
    if noise_percent is None or combo is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    evaluation = data["evaluation"]
    temp = evaluation["temperature_reconstruction"]
    meas = evaluation["measurement_fit"]
    return SummaryRow(
        source=str(path.relative_to(REPO_ROOT)),
        run_name=run_name,
        combo=combo,
        resolution=_parse_resolution(run_name),
        noise_percent=noise_percent,
        ray_count=int(meas["count"]),
        temperature_rmse_percent=float(temp["relative_rmse"]) * 100.0,
        temperature_relative_l2_percent=float(temp["relative_l2"]) * 100.0,
        temperature_rmse_k=float(temp["rmse_k"]),
        measurement_relative_l2_percent=float(meas["relative_l2"]) * 100.0,
    )


def collect_rows(results_root: Path) -> list[SummaryRow]:
    rows: list[SummaryRow] = []
    for path in results_root.glob("Results/**/joint_inverse_summary.json"):
        row = _row_from_summary(path)
        if row is not None:
            rows.append(row)
    return rows


def write_csv(rows: Iterable[SummaryRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "run_name",
                "combo",
                "resolution",
                "noise_percent",
                "ray_count",
                "temperature_rmse_percent",
                "temperature_relative_l2_percent",
                "temperature_rmse_k",
                "measurement_relative_l2_percent",
                "source",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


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


def _plot_line(
    ax: Axes,
    xs: list[float],
    ys: list[float],
    label: str,
    color: str,
    marker: str,
    *,
    log_y: bool = True,
) -> None:
    plotter = ax.semilogy if log_y else ax.plot
    plotter(
        xs,
        ys,
        label=label,
        color=color,
        linewidth=1.45,
        marker=marker,
        markersize=5.6,
        markerfacecolor="none",
        markeredgewidth=1.0,
    )


def _format_noise_ticks(noises: list[float]) -> list[str]:
    labels = []
    for value in noises:
        labels.append(str(int(value)) if float(value).is_integer() else f"{value:g}")
    return labels


def _finish_gao_axes(ax: Axes, noises: list[float], y_min: float, y_max: float) -> None:
    ax.set_xlabel(r"$\sigma$ (%)", fontsize=12)
    ax.set_ylabel("RMSE (%)", fontsize=12)
    ax.set_xticks(noises)
    ax.set_xticklabels(_format_noise_ticks(noises))
    ax.set_xlim(min(noises) - 0.04 * (max(noises) - min(noises) or 1), max(noises) + 0.04 * (max(noises) - min(noises) or 1))
    ax.set_ylim(y_min, y_max)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)


def _compute_log_limits(values: Iterable[float]) -> tuple[float, float]:
    positive = [v for v in values if v > 0 and math.isfinite(v)]
    if not positive:
        return 1e-3, 1.0
    y_min = 10 ** math.floor(math.log10(min(positive) * 0.7))
    y_max = 10 ** math.ceil(math.log10(max(positive) * 1.25))
    if y_min == y_max:
        y_min /= 10.0
        y_max *= 10.0
    return y_min, y_max


def _compute_linear_limits(values: Iterable[float]) -> tuple[float, float]:
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return 0.0, 1.0
    y0 = min(finite)
    y1 = max(finite)
    pad = max((y1 - y0) * 0.18, 0.02)
    return max(0.0, y0 - pad), y1 + pad


def build_fig65(rows: list[SummaryRow], outdir: Path, noises: list[float], suffix: str) -> Path:
    combo_rows = [
        row
        for row in rows
        if row.resolution is None and row.combo in COMBO_ORDER and row.noise_percent in noises
    ]
    values = [row.temperature_rmse_percent for row in combo_rows]
    y_min, y_max = _compute_log_limits(values)

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for combo in COMBO_ORDER:
        current = sorted([row for row in combo_rows if row.combo == combo], key=lambda r: r.noise_percent)
        if len(current) != len(noises):
            continue
        xs = [row.noise_percent for row in current]
        ys = [row.temperature_rmse_percent for row in current]
        color, marker = COMBO_STYLES[combo]
        label = COMBO_LABELS[combo]
        _plot_line(ax, xs, ys, label, color, marker)

    _finish_gao_axes(ax, noises, y_min, y_max)
    ax.legend(loc="lower left", frameon=False, fontsize=9.5, handlelength=2.2)
    fig.tight_layout(pad=0.8)

    out = outdir / f"project_fig6_5_ccd_combination_{suffix}.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    return out


def build_fig66(rows: list[SummaryRow], outdir: Path, noises: list[float], suffix: str) -> Path:
    res_rows = [
        row
        for row in rows
        if row.combo == "all12" and row.resolution in RES_ORDER and row.noise_percent in noises
    ]
    values = [row.temperature_rmse_percent for row in res_rows]
    y_min, y_max = _compute_linear_limits(values)

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for res in RES_ORDER:
        current = sorted([row for row in res_rows if row.resolution == res], key=lambda r: r.noise_percent)
        if len(current) != len(noises):
            continue
        xs = [row.noise_percent for row in current]
        ys = [row.temperature_rmse_percent for row in current]
        color, marker = RES_STYLES[res]
        label = rf"$n_x \times n_y = {res}\times {res}$"
        _plot_line(ax, xs, ys, label, color, marker, log_y=False)

    _finish_gao_axes(ax, noises, y_min, y_max)
    ax.legend(loc="lower left", frameon=False, fontsize=9.5, handlelength=2.2)
    fig.tight_layout(pad=0.8)

    out = outdir / f"project_fig6_6_direction_resolution_{suffix}.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=REPO_ROOT / "docs" / "figures" / "gao_style_inverse",
    )
    args = parser.parse_args()

    _setup_matplotlib()
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    rows = collect_rows(args.results_root.resolve())
    write_csv(rows, outdir / "gao_style_inverse_figure_source_rows.csv")

    generated = [
        build_fig65(rows, outdir, [0.0, 1.0, 2.0], "noise0_1_2"),
        build_fig65(rows, outdir, [0.0, 1.0, 2.0, 5.0, 10.0], "noise0_1_2_5_10"),
        build_fig66(rows, outdir, [0.0, 5.0, 10.0], "noise0_5_10"),
    ]
    manifest = {
        "metric": "temperature_reconstruction.relative_rmse * 100",
        "note": "Gao-style pointwise relative temperature RMSE percentage.",
        "generated": [str(path.relative_to(REPO_ROOT)) for path in generated],
        "csv": str((outdir / "gao_style_inverse_figure_source_rows.csv").relative_to(REPO_ROOT)),
    }
    (outdir / "gao_style_inverse_figures_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
