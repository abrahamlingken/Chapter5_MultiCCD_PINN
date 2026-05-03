"""Cross-validate analytic and ray-integral forward references on the same rays."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402


def _path_relative_to_project(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _load_array(path_like) -> np.ndarray:
    return np.asarray(np.load(Path(path_like)), dtype=np.float64).reshape(-1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cross-check analytic vs ray-integral pure-absorption references."
    )
    parser.add_argument("--analytic-dir", required=True)
    parser.add_argument("--ray-integral-dir", required=True)
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--tolerance-mean-abs-diff", type=float, default=1.0e-5)
    parser.add_argument("--tolerance-max-abs-diff", type=float, default=1.0e-4)
    return parser


def cross_validate_forward_references(args: argparse.Namespace) -> dict[str, object]:
    analytic_dir = Path(args.analytic_dir)
    ray_integral_dir = Path(args.ray_integral_dir)
    outdir = Path(args.outdir) if args.outdir is not None else analytic_dir.parent
    outdir.mkdir(parents=True, exist_ok=True)

    analytic_meta = load_json(analytic_dir / "reference_metadata.json")
    ray_integral_meta = load_json(ray_integral_dir / "reference_metadata.json")

    i_ref_analytic = _load_array(analytic_dir / "I_ref.npy")
    i_ref_ray = _load_array(ray_integral_dir / "I_ref.npy")
    path_length_analytic = _load_array(analytic_dir / "path_length.npy")
    path_length_ray = _load_array(ray_integral_dir / "path_length.npy")
    if not (
        i_ref_analytic.size
        == i_ref_ray.size
        == path_length_analytic.size
        == path_length_ray.size
    ):
        raise ValueError("Reference arrays and path-length arrays must have matching lengths.")

    diff = i_ref_ray - i_ref_analytic
    path_diff = path_length_ray - path_length_analytic
    mean_abs_diff = float(np.mean(np.abs(diff)))
    max_abs_diff = float(np.max(np.abs(diff)))
    path_length_mean_abs_diff = float(np.mean(np.abs(path_diff)))
    path_length_max_abs_diff = float(np.max(np.abs(path_diff)))
    analytic_norm = float(np.linalg.norm(i_ref_analytic))
    relative_l2 = (
        float(np.linalg.norm(diff) / analytic_norm) if analytic_norm > 1.0e-12 else 0.0
    )
    pass_tolerance = bool(
        mean_abs_diff <= float(args.tolerance_mean_abs_diff)
        and max_abs_diff <= float(args.tolerance_max_abs_diff)
    )

    summary = {
        "crosscheck_kind": "analytic_vs_ray_integral",
        "case_name": analytic_meta["case_name"],
        "preset_name": analytic_meta["preset_name"],
        "analytic_reference_name": analytic_meta["reference_name"],
        "ray_integral_reference_name": ray_integral_meta["reference_name"],
        "analytic_reference_dir": _path_relative_to_project(analytic_dir),
        "ray_integral_reference_dir": _path_relative_to_project(ray_integral_dir),
        "number_of_rays": int(i_ref_analytic.size),
        "mean_abs_diff": mean_abs_diff,
        "max_abs_diff": max_abs_diff,
        "relative_l2": relative_l2,
        "path_length_mean_abs_diff": path_length_mean_abs_diff,
        "path_length_max_abs_diff": path_length_max_abs_diff,
        "num_steps": ray_integral_meta.get("num_steps"),
        "pass_tolerance": pass_tolerance,
        "tolerance_mean_abs_diff": float(args.tolerance_mean_abs_diff),
        "tolerance_max_abs_diff": float(args.tolerance_max_abs_diff),
        "notes": [
            "Crosscheck compares independent analytic and ray-integral references on the same ray table.",
            "This is a reference-self-consistency audit, not a PINN accuracy claim.",
        ],
    }

    json_path = outdir / "reference_crosscheck_analytic_vs_ray_integral.json"
    csv_path = outdir / "reference_crosscheck_analytic_vs_ray_integral.csv"
    save_json(summary, json_path)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    return summary


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    cross_validate_forward_references(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
