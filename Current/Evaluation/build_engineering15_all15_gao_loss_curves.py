"""Plot loss curves for Engineering-15 All15 Gao-noise inverse runs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_CASE_DIR = Path(
    "Results/Chapter5_Inverse_Engineering15_All15_GaoNoise0to50/"
    "TH_A_PureAbsorption"
)
DEFAULT_OUTPUT_DIR = Path("docs/figures/engineering15_all15_gao_loss_curves")


LOSS_SERIES = (
    ("loss_total", "Total loss", "#111111", "-", 2.4),
    ("weighted_measurement", "Measurement", "#1f77b4", "-", 1.8),
    ("weighted_pde", "PDE residual", "#d62728", "-", 1.8),
    ("weighted_bc", "Boundary", "#2ca02c", "-", 1.8),
    ("weighted_i_negative", "I negative", "#9467bd", "-", 1.6),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, default=DEFAULT_CASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--noises", type=int, nargs="+", default=[0, 20, 50, 100])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--dpi", type=int, default=240)
    return parser.parse_args()


def setup_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "axes.linewidth": 0.9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "savefig.bbox": "tight",
        }
    )


def noise_label(noise: int) -> str:
    return f"noise{noise:02d}"


def find_history_path(case_dir: Path, noise: int, seed: int) -> Path:
    label = noise_label(noise)
    matches = sorted(case_dir.glob(f"*_{label}_gao/seed_{seed:03d}/joint_inverse_training_history.json"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one history for noise={noise}, seed={seed}, found {len(matches)} under {case_dir}."
        )
    return matches[0]


def read_runtime_weights(history_path: Path) -> dict[str, float]:
    runtime_path = history_path.with_name("inverse_runtime_config.json")
    with runtime_path.open("r", encoding="utf-8") as handle:
        runtime = json.load(handle)
    loss_weights = runtime.get("loss_weights", {})
    return {
        "lambda_measurement": float(loss_weights.get("lambda_measurement", 1.0)),
        "lambda_pde": float(loss_weights.get("lambda_pde", 1.0)),
        "lambda_bc": float(loss_weights.get("lambda_bc", 1.0)),
        "lambda_i_negative": float(loss_weights.get("lambda_i_negative", 0.0)),
    }


def read_history_rows(history_path: Path, seed: int) -> list[dict[str, float | int | str]]:
    weights = read_runtime_weights(history_path)
    with history_path.open("r", encoding="utf-8") as handle:
        history = json.load(handle)

    rows: list[dict[str, float | int | str]] = []
    for idx, entry in enumerate(history, start=1):
        loss_measurement = float(entry.get("loss_measurement", 0.0))
        loss_pde = float(entry.get("loss_pde", 0.0))
        loss_bc = float(entry.get("loss_bc", 0.0))
        loss_i_negative = float(entry.get("loss_i_negative", 0.0))
        rows.append(
            {
                "global_iter": idx,
                "seed": int(seed),
                "stage": str(entry.get("stage", "")),
                "stage_step": int(entry.get("step", idx)),
                "loss_total": float(entry.get("loss_total", 0.0)),
                "weighted_measurement": weights["lambda_measurement"] * loss_measurement,
                "weighted_pde": weights["lambda_pde"] * loss_pde,
                "weighted_bc": weights["lambda_bc"] * loss_bc,
                "weighted_i_negative": weights["lambda_i_negative"] * loss_i_negative,
            }
        )
    return rows


def mean_by_iteration(rows: Iterable[dict[str, float | int | str]]) -> list[dict[str, float]]:
    grouped: dict[int, list[dict[str, float | int | str]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["global_iter"])].append(row)

    mean_rows: list[dict[str, float]] = []
    for global_iter in sorted(grouped):
        items = grouped[global_iter]
        mean_row: dict[str, float] = {"global_iter": float(global_iter), "n_seeds": float(len(items))}
        for key, *_ in LOSS_SERIES:
            mean_row[key] = float(np.mean([float(item[key]) for item in items]))
        mean_rows.append(mean_row)
    return mean_rows


def adam_switch_iteration(rows: Iterable[dict[str, float | int | str]]) -> int | None:
    adam_iters = [int(row["global_iter"]) for row in rows if row.get("stage") == "adam"]
    if not adam_iters:
        return None
    return max(adam_iters)


def write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    fieldnames = ["global_iter", "n_seeds", *[key for key, *_ in LOSS_SERIES]]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_noise_curve(
    *,
    noise: int,
    rows: list[dict[str, float]],
    switch_iter: int | None,
    output_dir: Path,
    dpi: int,
) -> tuple[Path, Path, Path]:
    x = np.array([row["global_iter"] for row in rows], dtype=float)
    fig, (ax_full, ax_late) = plt.subplots(
        2,
        1,
        figsize=(9.2, 7.4),
        sharex=False,
        gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.18},
    )

    for key, label, color, linestyle, linewidth in LOSS_SERIES:
        y = np.array([row[key] for row in rows], dtype=float)
        ax_full.plot(x, y, label=label, color=color, linestyle=linestyle, linewidth=linewidth)
        ax_late.plot(x, y, label=label, color=color, linestyle=linestyle, linewidth=linewidth)

    for ax in (ax_full, ax_late):
        ax.set_yscale("symlog", linthresh=1.0e-8)
        ax.grid(True, which="major", color="#d7d7d7", linewidth=0.7, alpha=0.85)
        ax.grid(True, which="minor", color="#ececec", linewidth=0.45, alpha=0.7)
        if switch_iter is not None:
            ax.axvline(
                switch_iter,
                color="#666666",
                linestyle=":",
                linewidth=1.1,
                alpha=0.9,
            )

    if switch_iter is not None:
        ymax = ax_full.get_ylim()[1]
        ax_full.text(
            switch_iter + 45,
            ymax / 3.0,
            "Adam -> L-BFGS",
            color="#555555",
            fontsize=9,
            va="top",
        )

    late_start = max(1.0, float(x[-1] - 1500))
    ax_late.set_xlim(late_start, float(x[-1]))
    ax_full.set_xlim(1.0, float(x[-1]))

    fig.suptitle(
        f"Engineering 15CCD All15, Gao noise {noise}%: training loss curves\n"
        "Weighted loss contributions, mean over seeds 0-2",
        fontsize=12,
        y=0.985,
    )
    ax_full.set_ylabel("Weighted loss contribution")
    ax_late.set_ylabel("Late-stage zoom")
    ax_late.set_xlabel("Training iteration")
    ax_full.legend(ncol=2, fontsize=8.5, loc="upper right")

    base = output_dir / f"engineering15_all15_gao_noise{noise:02d}_loss_curves"
    png_path = base.with_suffix(".png")
    pdf_path = base.with_suffix(".pdf")
    svg_path = base.with_suffix(".svg")
    fig.savefig(png_path, dpi=dpi)
    fig.savefig(pdf_path)
    fig.savefig(svg_path)
    plt.close(fig)
    return png_path, pdf_path, svg_path


def main() -> None:
    args = parse_args()
    setup_matplotlib()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    generated: list[dict[str, str | int]] = []
    for noise in args.noises:
        all_rows: list[dict[str, float | int | str]] = []
        for seed in args.seeds:
            history_path = find_history_path(args.case_dir, int(noise), int(seed))
            all_rows.extend(read_history_rows(history_path, int(seed)))

        mean_rows = mean_by_iteration(all_rows)
        switch_iter = adam_switch_iteration(all_rows)
        csv_path = args.output_dir / f"engineering15_all15_gao_noise{noise:02d}_loss_curves_mean.csv"
        write_csv(csv_path, mean_rows)
        png_path, pdf_path, svg_path = plot_noise_curve(
            noise=int(noise),
            rows=mean_rows,
            switch_iter=switch_iter,
            output_dir=args.output_dir,
            dpi=int(args.dpi),
        )
        generated.append(
            {
                "noise": int(noise),
                "csv": str(csv_path),
                "png": str(png_path),
                "pdf": str(pdf_path),
                "svg": str(svg_path),
                "iterations": len(mean_rows),
                "adam_switch_iter": -1 if switch_iter is None else int(switch_iter),
            }
        )

    manifest_path = args.output_dir / "engineering15_all15_gao_loss_curves_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(generated, handle, indent=2, ensure_ascii=False)

    for item in generated:
        print(
            f"[done] noise={item['noise']} png={item['png']} "
            f"iterations={item['iterations']} adam_switch={item['adam_switch_iter']}"
        )
    print(f"[manifest] {manifest_path}")


if __name__ == "__main__":
    main()
