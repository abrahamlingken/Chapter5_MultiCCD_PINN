"""Consistency checks for Stage 2A.F forward mismatch diagnosis artifacts."""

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


DEFAULT_CASE_NAME = "TH_A_PureAbsorption"
DEFAULT_PRESETS = [
    "GI_LOW_INFO_4CAM_16x16",
    "GI_MID_INFO_8CAM_24x24",
    "GI_HIGH_INFO_12CAM_32x32",
]


def _project_relative(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _assert_relative(value: str | None, *, label: str) -> None:
    if value is None:
        return
    if Path(str(value)).is_absolute():
        raise AssertionError(f"{label} must remain relative: {value}")


def _compare_close(name: str, left: float | None, right: float | None, *, atol: float = 1.0e-10) -> None:
    if left is None or right is None:
        if left != right:
            raise AssertionError(f"{name} mismatch: {left!r} vs {right!r}")
        return
    if abs(float(left) - float(right)) > atol:
        raise AssertionError(f"{name} mismatch: {left} vs {right}")


def _check_preset_dir(case_root: Path, preset_name: str) -> None:
    preset_dir = case_root / preset_name
    geometry = load_json(preset_dir / "geometry_audit_summary.json")
    scale = load_json(preset_dir / "scale_audit_summary.json")
    clustering = load_json(preset_dir / "clustering_summary.json")
    rows = _load_csv_rows(preset_dir / "per_ray_augmented_diagnostics.csv")
    if len(rows) != int(geometry["number_of_rays"]):
        raise AssertionError(f"{preset_name} augmented CSV row count mismatch.")

    outgoing_fraction = sum(1 for row in rows if row["outgoing_ok"] == "True") / max(1, len(rows))
    near_fraction = sum(1 for row in rows if row["near_tangent"] == "True") / max(1, len(rows))
    max_path_diff = max(float(row["path_length_abs_diff"]) for row in rows)
    _compare_close(f"{preset_name} outgoing_pass_fraction", geometry["outgoing_pass_fraction"], outgoing_fraction)
    _compare_close(f"{preset_name} near_tangent_fraction", geometry["near_tangent_fraction"], near_fraction)
    _compare_close(f"{preset_name} path_length_max_abs_diff", geometry["path_length_max_abs_diff"], max_path_diff)

    raw_abs_diff = np.array([float(row["raw_abs_diff_vs_ref"]) for row in rows], dtype=np.float64)
    i_ref = np.array([float(row["I_ref"]) for row in rows], dtype=np.float64)
    i_raw = np.array([float(row["I_raw"]) for row in rows], dtype=np.float64)
    diff = i_raw - i_ref
    _compare_close(
        f"{preset_name} baseline_mean_abs_diff",
        scale["baseline_identity"]["mean_abs_diff"],
        float(np.mean(raw_abs_diff)),
    )
    _compare_close(
        f"{preset_name} baseline_rmse",
        scale["baseline_identity"]["rmse"],
        float(np.sqrt(np.mean(np.square(diff)))),
    )

    if "by_surface" not in clustering or "highlights" not in clustering:
        raise AssertionError(f"{preset_name} clustering summary missing required sections.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Stage 2A.F forward mismatch diagnosis artifacts.")
    parser.add_argument("--case", default=DEFAULT_CASE_NAME)
    parser.add_argument("--presets", nargs="*", default=DEFAULT_PRESETS)
    args = parser.parse_args()

    case_root = PROJECT_ROOT / "Artifacts" / "Forward_Mismatch_Diagnosis" / str(args.case)
    review_summary = load_json(case_root / "stage2a_f_review_summary.json")
    structured = load_json(case_root / "stage2a_f_structured_diagnosis.json")
    geometry = load_json(case_root / "stage2a_f_geometry_audit_summary.json")
    scale = load_json(case_root / "stage2a_f_scale_audit_summary.json")
    clustering = load_json(case_root / "stage2a_f_clustering_summary.json")
    microbenchmark = load_json(case_root / "stage2a_f_microbenchmark_summary.json")
    checkpoint = load_json(case_root / "stage2a_f_checkpoint_comparison_summary.json")

    for key in (
        "geometry_audit_summary_path",
        "scale_audit_summary_path",
        "clustering_summary_path",
        "microbenchmark_summary_path",
        "checkpoint_comparison_summary_path",
        "structured_diagnosis_path",
        "figure_manifest_path",
    ):
        _assert_relative(review_summary.get(key), label=key)

    if len(geometry["preset_rows"]) != len(args.presets):
        raise AssertionError("geometry summary preset count mismatch.")
    if len(scale["preset_rows"]) != len(args.presets):
        raise AssertionError("scale summary preset count mismatch.")
    if len(clustering["preset_rows"]) != len(args.presets):
        raise AssertionError("clustering summary preset count mismatch.")

    for preset_name in args.presets:
        _check_preset_dir(case_root, str(preset_name))
        print(f"checked_stage2a_f_preset={_project_relative(case_root / str(preset_name))}")

    if microbenchmark.get("number_of_rays", 0) <= 0:
        raise AssertionError("microbenchmark must contain at least one ray.")
    if not checkpoint.get("comparisons"):
        raise AssertionError("checkpoint comparison summary must contain comparisons.")
    if not structured.get("likely_mismatch_sources"):
        raise AssertionError("structured diagnosis must contain likely mismatch sources.")

    manifest_path = case_root / "stage2a_f_figure_manifest.json"
    if manifest_path.exists():
        manifest = load_json(manifest_path)
        for entry in manifest.get("figure_entries", []):
            _assert_relative(entry.get("figure_path"), label="figure_path")
            figure_path = PROJECT_ROOT / str(entry["figure_path"])
            if not figure_path.exists():
                raise FileNotFoundError(f"Missing figure path from manifest: {figure_path}")

    print("stage2a_f_consistency_check = PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
