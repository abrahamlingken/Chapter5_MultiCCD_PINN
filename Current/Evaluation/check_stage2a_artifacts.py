"""Consistency checks for Stage 2A / 2A.R forward-reference artifacts."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Utils.io_formats import load_json  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Utils.io_formats import load_json  # noqa: E402


DEFAULT_PRESETS = [
    "GI_LOW_INFO_4CAM_16x16",
    "GI_MID_INFO_8CAM_24x24",
    "GI_HIGH_INFO_12CAM_32x32",
]
DEFAULT_REFERENCE_NAMES = [
    "REF_PURE_ABS_UNIT_CUBE_CONSTANT",
    "REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL",
]


def _load_array(path_like) -> np.ndarray:
    return np.asarray(np.load(Path(path_like)), dtype=np.float64).reshape(-1)


def _project_relative(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _compare_close(name: str, left: float | None, right: float | None, *, atol: float = 1.0e-10) -> None:
    if left is None or right is None:
        if left != right:
            raise AssertionError(f"{name} mismatch: {left!r} vs {right!r}")
        return
    if abs(float(left) - float(right)) > atol:
        raise AssertionError(f"{name} mismatch: {left} vs {right}")


def _check_relative_paths(payload: dict[str, object], keys: list[str], *, scope_name: str) -> None:
    for key in keys:
        value = payload.get(key)
        if value is None:
            continue
        if Path(str(value)).is_absolute():
            raise AssertionError(f"{scope_name} path must stay relative: {key}={value}")


def _load_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _check_reference_dir(reference_dir: Path) -> None:
    metadata = load_json(reference_dir / "reference_metadata.json")
    summary = load_json(reference_dir / "reference_summary.json")
    i_ref = _load_array(reference_dir / "I_ref.npy")
    path_length = _load_array(reference_dir / "path_length.npy")
    if int(metadata["number_of_rays"]) != i_ref.size:
        raise AssertionError("reference_metadata number_of_rays mismatch.")
    if int(summary["number_of_rays"]) != i_ref.size:
        raise AssertionError("reference_summary number_of_rays mismatch.")
    if path_length.size != i_ref.size:
        raise AssertionError("path_length length mismatch.")
    _compare_close("reference I_ref_min", summary["I_ref_min"], float(np.min(i_ref)))
    _compare_close("reference I_ref_max", summary["I_ref_max"], float(np.max(i_ref)))
    _compare_close("reference I_ref_mean", summary["I_ref_mean"], float(np.mean(i_ref)))
    _compare_close("path_length_min", summary["path_length_min"], float(np.min(path_length)))
    _compare_close("path_length_max", summary["path_length_max"], float(np.max(path_length)))
    _compare_close("path_length_mean", summary["path_length_mean"], float(np.mean(path_length)))
    _compare_close("path_length_std", summary["path_length_std"], float(np.std(path_length)))
    _compare_close("path_length_q05", summary["path_length_q05"], float(np.quantile(path_length, 0.05)))
    _compare_close("path_length_q50", summary["path_length_q50"], float(np.quantile(path_length, 0.50)))
    _compare_close("path_length_q95", summary["path_length_q95"], float(np.quantile(path_length, 0.95)))
    if np.any(i_ref < -1.0e-12):
        raise AssertionError("I_ref must remain non-negative.")
    if metadata.get("radiance_mode") == "normalized" and np.any(i_ref > 1.0 + 1.0e-12):
        raise AssertionError("Normalized I_ref must stay <= 1.")
    direction_consistency = metadata.get("direction_consistency", {})
    if not direction_consistency:
        raise AssertionError("Missing direction_consistency metadata.")
    _check_relative_paths(
        metadata,
        [
            "reference_dir",
            "source_ray_table",
            "copied_ray_table_path",
            "i_ref_path",
            "path_length_path",
            "source_dataset_dir",
            "source_dataset_metadata_path",
        ],
        scope_name="reference metadata",
    )


def _check_comparison(reference_dir: Path) -> None:
    raw_summary = load_json(reference_dir / "comparison_summary_raw_vs_ref.json")
    active_summary = load_json(reference_dir / "comparison_summary_active_vs_ref.json")
    dataset_dir = PROJECT_ROOT / raw_summary["dataset_dir"]
    i_ref = _load_array(reference_dir / "I_ref.npy")
    path_length = _load_array(reference_dir / "path_length.npy")
    i_raw = _load_array(dataset_dir / "I_exa_raw.npy")
    i_active = _load_array(dataset_dir / "I_exa.npy")

    if not (i_ref.size == i_raw.size == i_active.size == path_length.size):
        raise AssertionError("comparison array lengths must match.")

    for comparison_kind, summary, predicted in (
        ("raw_vs_ref", raw_summary, i_raw),
        ("active_vs_ref", active_summary, i_active),
    ):
        diff = predicted - i_ref
        abs_diff = np.abs(diff)
        _compare_close(f"{comparison_kind} mean_abs_diff", summary["mean_abs_diff"], float(np.mean(abs_diff)))
        _compare_close(f"{comparison_kind} max_abs_diff", summary["max_abs_diff"], float(np.max(abs_diff)))
        _compare_close(f"{comparison_kind} rmse", summary["rmse"], float(np.sqrt(np.mean(np.square(diff)))))
        _compare_close(f"{comparison_kind} mean_signed_diff", summary["mean_signed_diff"], float(np.mean(diff)))
        csv_path = PROJECT_ROOT / summary["per_ray_csv_path"]
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing per-ray CSV: {csv_path}")
        rows = _load_csv_rows(csv_path)
        if len(rows) != int(summary["number_of_rays"]):
            raise AssertionError(f"{comparison_kind} per-ray CSV length mismatch.")
        _check_relative_paths(
            summary,
            ["dataset_dir", "reference_dir", "path_length_path", "per_ray_csv_path"],
            scope_name=f"{comparison_kind} summary",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check Stage 2A / 2A.R forward-reference artifacts.")
    parser.add_argument("--case", default="TH_A_PureAbsorption")
    parser.add_argument("--presets", nargs="*", default=DEFAULT_PRESETS)
    parser.add_argument("--reference-names", nargs="*", default=DEFAULT_REFERENCE_NAMES)
    parser.add_argument("--require-comparisons", action="store_true")
    parser.add_argument("--require-crosschecks", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    case_root = PROJECT_ROOT / "Artifacts" / "Forward_Reference" / str(args.case)
    for preset_name in args.presets:
        preset_dir = case_root / str(preset_name)
        for reference_name in args.reference_names:
            reference_dir = preset_dir / str(reference_name)
            if not reference_dir.exists():
                raise FileNotFoundError(f"Missing reference directory: {reference_dir}")
            _check_reference_dir(reference_dir)
            if args.require_comparisons:
                _check_comparison(reference_dir)
            print(f"checked_reference_dir={_project_relative(reference_dir)}")
        if args.require_crosschecks:
            crosscheck_json = preset_dir / "reference_crosscheck_analytic_vs_ray_integral.json"
            crosscheck_csv = preset_dir / "reference_crosscheck_analytic_vs_ray_integral.csv"
            if not crosscheck_json.exists() or not crosscheck_csv.exists():
                raise FileNotFoundError(f"Missing crosscheck artifact(s) for preset: {preset_name}")
            crosscheck_summary = load_json(crosscheck_json)
            if not bool(crosscheck_summary.get("pass_tolerance")):
                raise AssertionError(f"Crosscheck tolerance did not pass for preset {preset_name}.")
            _check_relative_paths(
                crosscheck_summary,
                ["analytic_reference_dir", "ray_integral_reference_dir"],
                scope_name="crosscheck summary",
            )
            print(f"checked_crosscheck={_project_relative(crosscheck_json)}")
    print("stage2a_consistency_check = PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
