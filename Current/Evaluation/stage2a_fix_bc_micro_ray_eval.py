"""Micro-ray evaluator for Stage 2A.Fix-BC."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Configs.reference_benchmarks import get_reference_benchmark  # noqa: E402
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.Evaluation.generate_ccd_synthetic_dataset import _load_model  # noqa: E402
    from Current.Solvers.Reference.pure_absorption_reference import (  # noqa: E402
        build_reference_from_ray_table,
    )
    from Current.Utils.infer_intensity_points import infer_intensity_points  # noqa: E402
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Configs.reference_benchmarks import get_reference_benchmark  # noqa: E402
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.Evaluation.generate_ccd_synthetic_dataset import _load_model  # noqa: E402
    from Current.Solvers.Reference.pure_absorption_reference import (  # noqa: E402
        build_reference_from_ray_table,
    )
    from Current.Utils.infer_intensity_points import infer_intensity_points  # noqa: E402
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir  # noqa: E402


DEFAULT_CASE = "TH_A_PureAbsorption"
DEFAULT_REFERENCE = "REF_PURE_ABS_UNIT_CUBE_CONSTANT"
DEFAULT_MODEL_RUN = (
    PROJECT_ROOT / "Results" / "Chapter5_Forward_SlightlyStronger" / "TH_A" / "smoke"
)


def _path_relative_to_project(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "rmse": float(np.sqrt(np.mean(np.square(values)))),
        "q50": float(np.quantile(values, 0.50)),
        "q90": float(np.quantile(values, 0.90)),
        "q95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
        "min": float(np.min(values)),
    }


def _angles_from_direction(directions_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    directions = np.asarray(directions_xyz, dtype=np.float64)
    theta = np.arccos(np.clip(directions[:, 2], -1.0, 1.0))
    phi = np.mod(np.arctan2(directions[:, 1], directions[:, 0]), 2.0 * math.pi)
    return theta, phi


def _micro_ray_definitions() -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    points = np.array(
        [
            [0.0, 0.50, 0.50],
            [1.0, 0.50, 0.50],
            [0.50, 0.0, 0.50],
            [0.50, 1.0, 0.50],
            [0.50, 0.50, 0.0],
            [0.50, 0.50, 1.0],
            [0.0, 0.50, 0.50],
            [1.0, 0.50, 0.50],
            [0.50, 0.0, 0.50],
            [0.50, 1.0, 0.50],
            [0.50, 0.50, 0.0],
            [0.50, 0.50, 1.0],
            [0.0, 0.02, 0.50],
            [1.0, 0.02, 0.50],
            [0.50, 0.0, 0.02],
            [0.50, 1.0, 0.02],
            [0.02, 0.50, 0.0],
            [0.02, 0.50, 1.0],
            [0.0, 0.50, 0.50],
            [1.0, 0.50, 0.50],
            [0.50, 0.0, 0.50],
            [0.50, 1.0, 0.50],
            [0.50, 0.50, 0.0],
            [0.50, 0.50, 1.0],
        ],
        dtype=np.float64,
    )
    directions = np.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            [-0.05000001087497855, 0.9987492172274791, 0.0],
            [0.05000001087497855, 0.9987492172274791, 0.0],
            [0.9987492172274791, -0.05000001087497855, 0.0],
            [0.9987492172274791, 0.05000001087497855, 0.0],
            [0.9987492172274791, 0.0, -0.05000001087497855],
            [0.9987492172274791, 0.0, 0.05000001087497855],
            [-0.6, 0.8, 0.0],
            [0.6, 0.8, 0.0],
            [0.0, -0.6, 0.8],
            [0.0, 0.6, 0.8],
            [0.8, 0.0, -0.6],
            [0.8, 0.0, 0.6],
            [-0.7, 0.5, 0.5099019513592785],
            [0.7, 0.5, 0.5099019513592785],
            [0.5, -0.7, 0.5099019513592785],
            [0.5, 0.7, 0.5099019513592785],
            [0.5, 0.5099019513592785, -0.7],
            [0.5, 0.5099019513592785, 0.7],
        ],
        dtype=np.float64,
    )
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = directions / norms
    faces = [
        "x_minus",
        "x_plus",
        "y_minus",
        "y_plus",
        "z_minus",
        "z_plus",
    ] * 4
    categories = (
        ["long_axial_path"] * 6
        + ["near_tangent_path"] * 6
        + ["short_path"] * 6
        + ["oblique_path"] * 6
    )
    return points, directions, faces, categories


def build_micro_ray_table() -> dict[str, np.ndarray]:
    points, directions, faces, categories = _micro_ray_definitions()
    theta, phi = _angles_from_direction(directions)
    surface_map = {
        "x_minus": 0,
        "x_plus": 1,
        "y_minus": 2,
        "y_plus": 3,
        "z_minus": 4,
        "z_plus": 5,
    }
    return {
        "rb_x": points[:, 0],
        "rb_y": points[:, 1],
        "rb_z": points[:, 2],
        "dir_x": directions[:, 0],
        "dir_y": directions[:, 1],
        "dir_z": directions[:, 2],
        "theta": theta,
        "phi": phi,
        "camera_id": np.zeros(points.shape[0], dtype=np.int64),
        "pixel_id": np.zeros(points.shape[0], dtype=np.int64),
        "ray_id": np.arange(points.shape[0], dtype=np.int64),
        "surface_id": np.array([surface_map[item] for item in faces], dtype=np.int64),
        "preset_name": np.full(points.shape[0], "FIX_BC_MICRO_RAYS", dtype=object),
        "case_name": np.full(points.shape[0], DEFAULT_CASE, dtype=object),
        "face_name": np.asarray(faces, dtype=object),
        "category": np.asarray(categories, dtype=object),
    }


def evaluate_micro_rays(
    *,
    checkpoint_path: Path,
    case_name: str,
    reference_name: str,
    outdir: Path,
) -> dict[str, object]:
    outdir = ensure_dir(outdir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_artifact_type = _load_model(checkpoint_path, device)
    case_config = get_thermal_case(case_name)
    benchmark_config = get_reference_benchmark(reference_name)
    ray_table = build_micro_ray_table()
    reference_result = build_reference_from_ray_table(
        ray_table,
        benchmark_config=benchmark_config,
        case_config=case_config,
        wavelength_nm=float(case_config.wavelength_nm),
        radiance_mode="normalized",
    )
    coords = np.column_stack(
        [
            np.asarray(ray_table["rb_x"], dtype=np.float64),
            np.asarray(ray_table["rb_y"], dtype=np.float64),
            np.asarray(ray_table["rb_z"], dtype=np.float64),
            np.asarray(ray_table["theta"], dtype=np.float64),
            np.asarray(ray_table["phi"], dtype=np.float64),
        ]
    )
    i_raw = infer_intensity_points(model, coords, device=device, batch_size=1024)
    i_ref = np.asarray(reference_result.values, dtype=np.float64).reshape(-1)
    path_length = np.asarray(reference_result.path_length, dtype=np.float64).reshape(-1)
    face_names = np.asarray(ray_table["face_name"], dtype=object)
    categories = np.asarray(ray_table["category"], dtype=object)
    signed_diff = i_raw - i_ref
    abs_diff = np.abs(signed_diff)

    rows: list[dict[str, object]] = []
    for idx in range(i_ref.size):
        rows.append(
            {
                "index": int(idx),
                "face": str(face_names[idx]),
                "category": str(categories[idx]),
                "point_x": float(ray_table["rb_x"][idx]),
                "point_y": float(ray_table["rb_y"][idx]),
                "point_z": float(ray_table["rb_z"][idx]),
                "dir_x": float(ray_table["dir_x"][idx]),
                "dir_y": float(ray_table["dir_y"][idx]),
                "dir_z": float(ray_table["dir_z"][idx]),
                "theta": float(ray_table["theta"][idx]),
                "phi": float(ray_table["phi"][idx]),
                "path_length": float(path_length[idx]),
                "I_raw": float(i_raw[idx]),
                "I_ref": float(i_ref[idx]),
                "signed_diff": float(signed_diff[idx]),
                "abs_diff": float(abs_diff[idx]),
                "raw_above_ref": bool(i_raw[idx] > i_ref[idx]),
                "raw_above_1": bool(i_raw[idx] > 1.0),
            }
        )

    by_category: list[dict[str, object]] = []
    for category in ["short_path", "near_tangent_path", "long_axial_path", "oblique_path"]:
        mask = categories == category
        by_category.append(
            {
                "category": category,
                "count": int(np.count_nonzero(mask)),
                "mean_path_length": float(np.mean(path_length[mask])),
                "mean_signed_diff": float(np.mean(signed_diff[mask])),
                "mean_abs_diff": float(np.mean(abs_diff[mask])),
                "mean_raw": float(np.mean(i_raw[mask])),
                "mean_ref": float(np.mean(i_ref[mask])),
                "fraction_raw_above_ref": float(np.mean(i_raw[mask] > i_ref[mask])),
            }
        )

    by_face: list[dict[str, object]] = []
    for face_name in ["x_minus", "x_plus", "y_minus", "y_plus", "z_minus", "z_plus"]:
        mask = face_names == face_name
        by_face.append(
            {
                "face": face_name,
                "count": int(np.count_nonzero(mask)),
                "mean_signed_diff": float(np.mean(signed_diff[mask])),
                "mean_abs_diff": float(np.mean(abs_diff[mask])),
                "mean_raw": float(np.mean(i_raw[mask])),
                "mean_ref": float(np.mean(i_ref[mask])),
            }
        )

    figure_dir = ensure_dir(outdir / "figures")
    raw_vs_ref_png = figure_dir / "micro_ray_raw_vs_ref.png"
    short_path_png = figure_dir / "micro_ray_short_path_focus.png"

    plt.figure(figsize=(10, 5))
    x = np.arange(i_ref.size)
    plt.plot(x, i_ref, marker="o", linewidth=1.2, label="I_ref")
    plt.plot(x, i_raw, marker="s", linewidth=1.2, label="I_raw_fixbc")
    plt.xticks(x, [f"{face_names[idx]}\n{categories[idx]}" for idx in range(i_ref.size)], rotation=75)
    plt.ylabel("Intensity")
    plt.title("Stage 2A.Fix-BC micro rays: raw vs reference")
    plt.legend()
    plt.tight_layout()
    plt.savefig(raw_vs_ref_png, dpi=180)
    plt.close()

    short_mask = categories == "short_path"
    plt.figure(figsize=(7, 4))
    short_x = np.arange(int(np.count_nonzero(short_mask)))
    plt.bar(short_x - 0.18, i_ref[short_mask], width=0.36, label="I_ref")
    plt.bar(short_x + 0.18, i_raw[short_mask], width=0.36, label="I_raw_fixbc")
    plt.xticks(short_x, face_names[short_mask])
    plt.ylabel("Intensity")
    plt.title("Stage 2A.Fix-BC short-path focus")
    plt.legend()
    plt.tight_layout()
    plt.savefig(short_path_png, dpi=180)
    plt.close()

    overall = _stats(abs_diff)
    negative_count = int(np.count_nonzero(i_raw < 0.0))
    above_one_count = int(np.count_nonzero(i_raw > 1.0))
    overall.update(
        {
            "number_of_rays": int(i_ref.size),
            "model_artifact": _path_relative_to_project(checkpoint_path),
            "model_artifact_type": model_artifact_type,
            "mean_signed_diff": float(np.mean(signed_diff)),
            "negative_count": negative_count,
            "negative_fraction": float(negative_count / max(1, i_ref.size)),
            "count_above_1": above_one_count,
            "fraction_above_1": float(above_one_count / max(1, i_ref.size)),
            "short_path_mean_signed_diff": next(
                row["mean_signed_diff"] for row in by_category if row["category"] == "short_path"
            ),
            "short_path_mean_abs_diff": next(
                row["mean_abs_diff"] for row in by_category if row["category"] == "short_path"
            ),
            "short_path_mean_raw": next(
                row["mean_raw"] for row in by_category if row["category"] == "short_path"
            ),
            "short_path_mean_ref": next(
                row["mean_ref"] for row in by_category if row["category"] == "short_path"
            ),
            "short_path_bias_high": bool(
                next(row["mean_signed_diff"] for row in by_category if row["category"] == "short_path") > 0.0
            ),
            "long_axial_path_mean_signed_diff": next(
                row["mean_signed_diff"] for row in by_category if row["category"] == "long_axial_path"
            ),
            "near_tangent_path_mean_signed_diff": next(
                row["mean_signed_diff"] for row in by_category if row["category"] == "near_tangent_path"
            ),
            "oblique_path_mean_signed_diff": next(
                row["mean_signed_diff"] for row in by_category if row["category"] == "oblique_path"
            ),
        }
    )

    summary = {
        "audit_name": "stage2a_fix_bc_micro_ray_comparison",
        "model_artifact": _path_relative_to_project(checkpoint_path),
        "model_artifact_type": model_artifact_type,
        "overall": overall,
        "by_category": by_category,
        "by_face": by_face,
        "figure_paths": {
            "raw_vs_ref": _path_relative_to_project(raw_vs_ref_png),
            "short_path_focus": _path_relative_to_project(short_path_png),
        },
        "notes": [
            "Micro rays are analytic pure-absorption boundary rays on all six faces.",
            "short_path is the strongest probe for nonzero inflow baseline because I_ref should remain small there.",
            "contracted arrays are intentionally excluded from this raw-only Fix-BC audit.",
        ],
    }
    _write_csv(outdir / "micro_ray_comparison.csv", rows)
    save_json(summary, outdir / "micro_ray_comparison.json")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Stage 2A.Fix-BC raw-only micro-ray evaluation."
    )
    parser.add_argument(
        "--checkpoint-path",
        default=str(DEFAULT_MODEL_RUN / "model_state_dict.pt"),
    )
    parser.add_argument("--case", default=DEFAULT_CASE)
    parser.add_argument("--reference-name", default=DEFAULT_REFERENCE)
    parser.add_argument("--outdir", required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    summary = evaluate_micro_rays(
        checkpoint_path=Path(args.checkpoint_path),
        case_name=str(args.case),
        reference_name=str(args.reference_name),
        outdir=Path(args.outdir),
    )
    print(
        "micro_ray_comparison="
        + _path_relative_to_project(Path(args.outdir) / "micro_ray_comparison.json")
    )
    print(f"short_path_mean_abs_diff={summary['overall']['short_path_mean_abs_diff']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
