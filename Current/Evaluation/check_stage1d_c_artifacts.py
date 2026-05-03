"""Check Stage 1D.C noise-source and bridge-guardrail artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Observation.value_contracts import (  # noqa: E402
        compute_array_stats,
        compute_pairwise_change_stats,
        compute_scale_ratio_summary,
    )
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Observation.value_contracts import (  # noqa: E402
        compute_array_stats,
        compute_pairwise_change_stats,
        compute_scale_ratio_summary,
    )


DEFAULT_CONTRACTED_DIR = (
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01_from_contracted"
)
DEFAULT_RAW_DIR = (
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01_from_raw"
)
DEFAULT_BRIDGE_DIR = (
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_BRIDGE_PILOT_2CAM_8x8_scientific"
)
DEFAULT_NOISE_SUMMARY = (
    "Artifacts/CCD_Synthetic/stage1d_c_noise_source_sensitivity/noise_source_sensitivity_summary.json"
)
DEFAULT_BRIDGE_SUMMARY = (
    "Artifacts/CCD_Synthetic/stage1d_c_bridge_guardrail/bridge_guardrail_summary.json"
)
DEFAULT_REVIEW_SUMMARY = (
    "Artifacts/CCD_Synthetic/stage1d_c_review/stage1d_c_review_summary.json"
)


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_project_path(path_str: str | None) -> Path | None:
    if path_str is None:
        return None
    path = Path(path_str)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _is_relative_project_path(value: object) -> bool:
    if not isinstance(value, str):
        return False
    return not (len(value) >= 2 and value[1] == ":")


def _close(a: object, b: object) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    return bool(np.isclose(float(a), float(b), atol=1.0e-9, rtol=0.0))


def _compare_ray_tables(a: Path, b: Path) -> bool:
    left = np.load(a)
    right = np.load(b)
    if set(left.files) != set(right.files):
        return False
    for key in left.files:
        if not np.array_equal(left[key], right[key]):
            return False
    return True


def _check_noise_dir(dataset_dir: Path, expected_source_role: str) -> tuple[bool, list[str]]:
    metadata = _load_json(dataset_dir / "metadata.json")
    summary = _load_json(dataset_dir / "dataset_summary.json")
    messages: list[str] = []
    ok = True
    for name in (
        "ray_table.npz",
        "I_exa.npy",
        "I_exa_raw.npy",
        "I_exa_contracted.npy",
        "I_mea_firstpass.npy",
        "metadata.json",
        "dataset_summary.json",
    ):
        exists = (dataset_dir / name).exists()
        messages.append(f"required_file:{name} exists={exists}")
        ok &= exists

    metadata_role = metadata.get("source_intensity_array_for_noise")
    summary_role = summary.get("source_intensity_array_for_noise")
    role_match = metadata_role == expected_source_role and summary_role == expected_source_role
    messages.append(f"noise_source_role_match={role_match}")
    ok &= role_match

    for field_name in (
        "dataset_dir",
        "source_model_artifact",
        "ray_table_path",
        "i_exa_path",
        "i_exa_raw_path",
        "i_exa_contracted_path",
        "i_mea_firstpass_path",
        "source_intensity_array_for_noise_path",
    ):
        relative = _is_relative_project_path(metadata.get(field_name))
        messages.append(f"{field_name}_relative={relative}")
        ok &= relative

    source_path = _resolve_project_path(str(metadata["source_intensity_array_for_noise_path"]))
    if source_path is None:
        ok = False
        messages.append("noise_source_path_missing")
        source_array = None
    else:
        source_array = np.load(source_path)
    noise_array = np.load(dataset_dir / "I_mea_firstpass.npy")
    noise_stats = compute_array_stats(noise_array)
    comparison = compute_pairwise_change_stats(noise_array, source_array) if source_array is not None else None
    if comparison is not None:
        stats_match = all(
            _close(summary[key], value)
            for key, value in {
                "I_mea_firstpass_min": noise_stats["min"],
                "I_mea_firstpass_max": noise_stats["max"],
                "I_mea_firstpass_mean": noise_stats["mean"],
                "I_mea_firstpass_negative_count": noise_stats["negative_prediction_count"],
                "I_mea_firstpass_negative_fraction": noise_stats["negative_prediction_fraction"],
                "I_mea_firstpass_count_above_1": noise_stats["count_above_1"],
                "I_mea_firstpass_fraction_above_1": noise_stats["fraction_above_1"],
                "mean_abs_diff_vs_source": comparison["mean_abs_diff"],
                "max_abs_diff_vs_source": comparison["max_abs_diff"],
                "relative_l2_vs_source": comparison["relative_l2"],
                "noise_vs_source_fraction_changed": comparison["fraction_changed"],
                "noise_vs_source_number_of_changed_points": comparison["number_of_changed_points"],
            }.items()
        )
        messages.append(f"noise_summary_match={stats_match}")
        ok &= stats_match

    return ok, messages


def _check_bridge_dir(dataset_dir: Path) -> tuple[bool, list[str]]:
    metadata = _load_json(dataset_dir / "metadata.json")
    summary = _load_json(dataset_dir / "dataset_summary.json")
    messages: list[str] = []
    ok = True
    for name in (
        "ray_table.npz",
        "I_exa.npy",
        "I_exa_raw.npy",
        "I_exa_normalized_source.npy",
        "metadata.json",
        "dataset_summary.json",
    ):
        exists = (dataset_dir / name).exists()
        messages.append(f"required_file:{name} exists={exists}")
        ok &= exists

    raw = np.load(dataset_dir / "I_exa_raw.npy")
    normalized_source = np.load(dataset_dir / "I_exa_normalized_source.npy")
    active = np.load(dataset_dir / "I_exa.npy")
    scale_summary = compute_scale_ratio_summary(active, normalized_source)
    active_stats = compute_array_stats(active)
    checks = {
        "source_array_semantics_match": metadata.get("source_intensity_array") == "scientific_bridge",
        "selected_normalized_source_present": metadata.get("selected_normalized_source_array") is not None,
        "bridge_active_scale_ratio_mean_match": _close(
            summary.get("bridge_active_scale_ratio_mean"),
            scale_summary["scale_ratio_mean"],
        ),
        "bridge_active_scale_ratio_max_match": _close(
            summary.get("bridge_active_scale_ratio_max"),
            scale_summary["scale_ratio_max"],
        ),
        "bridge_active_extreme_amplification_match": _close(
            summary.get("bridge_active_extreme_amplification_present"),
            scale_summary["extreme_amplification_present"],
        ),
        "bridge_active_count_above_1_match": _close(
            summary.get("count_above_1"),
            active_stats["count_above_1"],
        ),
        "bridge_raw_matches_normalized_source": np.allclose(raw, normalized_source, atol=1.0e-9, rtol=0.0),
    }
    for key, value in checks.items():
        messages.append(f"{key}={value}")
        ok &= bool(value)
    return ok, messages


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check Stage 1D.C noise-source and bridge-guardrail artifacts."
    )
    parser.add_argument("--contracted-noise-dir", default=DEFAULT_CONTRACTED_DIR)
    parser.add_argument("--raw-noise-dir", default=DEFAULT_RAW_DIR)
    parser.add_argument("--bridge-dir", default=DEFAULT_BRIDGE_DIR)
    parser.add_argument("--noise-summary", default=DEFAULT_NOISE_SUMMARY)
    parser.add_argument("--bridge-summary", default=DEFAULT_BRIDGE_SUMMARY)
    parser.add_argument("--review-summary", default=DEFAULT_REVIEW_SUMMARY)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    contracted_dir = PROJECT_ROOT / args.contracted_noise_dir
    raw_dir = PROJECT_ROOT / args.raw_noise_dir
    bridge_dir = PROJECT_ROOT / args.bridge_dir

    all_ok = True
    print("Stage 1D.C artifact check")
    print()

    print(f"[{args.contracted_noise_dir}]")
    ok, messages = _check_noise_dir(contracted_dir, "contracted")
    for message in messages:
        print(message)
    all_ok &= ok
    print(f"dataset_check={'PASS' if ok else 'FAIL'}")
    print()

    print(f"[{args.raw_noise_dir}]")
    ok, messages = _check_noise_dir(raw_dir, "raw")
    for message in messages:
        print(message)
    all_ok &= ok
    print(f"dataset_check={'PASS' if ok else 'FAIL'}")
    print()

    ray_table_match = _compare_ray_tables(
        contracted_dir / "ray_table.npz",
        raw_dir / "ray_table.npz",
    )
    print(f"noise_branch_shared_ray_table={ray_table_match}")
    all_ok &= ray_table_match
    print()

    print(f"[{args.bridge_dir}]")
    ok, messages = _check_bridge_dir(bridge_dir)
    for message in messages:
        print(message)
    all_ok &= ok
    print(f"dataset_check={'PASS' if ok else 'FAIL'}")
    print()

    noise_summary = _load_json(PROJECT_ROOT / args.noise_summary)
    bridge_summary = _load_json(PROJECT_ROOT / args.bridge_summary)
    review_summary = _load_json(PROJECT_ROOT / args.review_summary)
    noise_summary_has_roles = {
        row["source_array_role"] for row in noise_summary["rows"] if row["value_role"].startswith("noise_")
    } == {"raw", "contracted"}
    bridge_summary_has_rows = {row["value_role"] for row in bridge_summary["rows"]} == {
        "bridge_raw",
        "bridge_normalized_source",
        "bridge_active",
    }
    review_summary_has_objects = {
        row["object_name"] for row in review_summary["rows"]
    }
    required_review_objects = {
        "GI_LOW noise01 from raw",
        "GI_LOW noise01 from contracted",
        "GI_BRIDGE_PILOT_2CAM_8x8 bridge_active",
    }
    review_summary_complete = required_review_objects.issubset(review_summary_has_objects)
    print(f"noise_summary_has_expected_source_roles={noise_summary_has_roles}")
    print(f"bridge_summary_has_expected_rows={bridge_summary_has_rows}")
    print(f"review_summary_has_required_objects={review_summary_complete}")
    all_ok &= noise_summary_has_roles and bridge_summary_has_rows and review_summary_complete
    print()

    print(f"stage1d_c_consistency_check = {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
