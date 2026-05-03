"""Check Stage 1D.B artifact completeness and bounded-output consistency."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Observation.noise_models import add_multiplicative_gaussian_noise  # noqa: E402
    from Current.Observation.value_contracts import (  # noqa: E402
        compute_array_stats,
        compute_pairwise_change_stats,
        compute_scale_ratio_summary,
    )
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Observation.noise_models import add_multiplicative_gaussian_noise  # noqa: E402
    from Current.Observation.value_contracts import (  # noqa: E402
        compute_array_stats,
        compute_pairwise_change_stats,
        compute_scale_ratio_summary,
    )


DEFAULT_DATASET_DIRS = (
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16",
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_MID_INFO_8CAM_24x24",
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_HIGH_INFO_12CAM_32x32",
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01",
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_BRIDGE_PILOT_2CAM_8x8_scientific",
)
DEFAULT_EVALUATION_SUMMARY = (
    "Artifacts/CCD_Synthetic/stage1d_b_evaluation/bounded_output_summary.json"
)


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _is_relative_project_path(value: object) -> bool:
    if not isinstance(value, str):
        return False
    return not (len(value) >= 2 and value[1] == ":")


def _resolve_relative_path(value: object) -> Path | None:
    if value is None:
        return None
    path = Path(str(value))
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _close(a: object, b: object) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        return int(a) == int(b)
    return bool(np.isclose(float(a), float(b), atol=1.0e-9, rtol=0.0))


def _check_summary_fields(
    summary: dict[str, object],
    prefix: str,
    stats: dict[str, float | int],
) -> list[str]:
    mismatches: list[str] = []
    expected = {
        f"{prefix}_min": stats["min"],
        f"{prefix}_max": stats["max"],
        f"{prefix}_mean": stats["mean"],
        f"{prefix}_negative_prediction_count": stats["negative_prediction_count"],
        f"{prefix}_negative_prediction_fraction": stats["negative_prediction_fraction"],
        f"{prefix}_count_above_1": stats["count_above_1"],
        f"{prefix}_fraction_above_1": stats["fraction_above_1"],
    }
    for key, value in expected.items():
        if key not in summary:
            mismatches.append(f"missing {key}")
            continue
        if not _close(summary[key], value):
            mismatches.append(f"{key}: got {summary[key]}, expected {value}")
    return mismatches


def _check_comparison_fields(
    summary: dict[str, object],
    prefix: str,
    stats: dict[str, object],
) -> list[str]:
    mismatches: list[str] = []
    expected = {
        f"{prefix}_mean_abs_diff": stats["mean_abs_diff"],
        f"{prefix}_max_abs_diff": stats["max_abs_diff"],
        f"{prefix}_relative_l2": stats["relative_l2"],
        f"{prefix}_fraction_changed": stats["fraction_changed"],
        f"{prefix}_number_of_changed_points": stats["number_of_changed_points"],
    }
    for key, value in expected.items():
        if key not in summary:
            mismatches.append(f"missing {key}")
            continue
        if not _close(summary[key], value):
            mismatches.append(f"{key}: got {summary[key]}, expected {value}")
    return mismatches


def _check_scale_ratio_fields(
    summary: dict[str, object],
    prefix: str,
    stats: dict[str, object],
) -> list[str]:
    mismatches: list[str] = []
    expected = {
        f"{prefix}_scale_ratio_min": stats["scale_ratio_min"],
        f"{prefix}_scale_ratio_max": stats["scale_ratio_max"],
        f"{prefix}_scale_ratio_mean": stats["scale_ratio_mean"],
        f"{prefix}_scale_ratio_median": stats["scale_ratio_median"],
        f"{prefix}_scale_ratio_finite_fraction": stats["scale_ratio_finite_fraction"],
        f"{prefix}_scale_ratio_finite_count": stats["scale_ratio_finite_count"],
        f"{prefix}_extreme_amplification_threshold": stats["extreme_amplification_threshold"],
        f"{prefix}_extreme_amplification_present": stats["extreme_amplification_present"],
    }
    for key, value in expected.items():
        if key not in summary:
            mismatches.append(f"missing {key}")
            continue
        if isinstance(value, bool):
            if bool(summary[key]) != value:
                mismatches.append(f"{key}: got {summary[key]}, expected {value}")
            continue
        if not _close(summary[key], value):
            mismatches.append(f"{key}: got {summary[key]}, expected {value}")
    return mismatches


def _required_files_for_dataset(metadata: dict[str, object]) -> list[str]:
    required = [
        "ray_table.npz",
        "I_exa.npy",
        "I_exa_raw.npy",
        "metadata.json",
        "dataset_summary.json",
    ]
    if bool(metadata.get("whether_contracted_array_was_generated")):
        required.append("I_exa_contracted.npy")
    if bool(metadata.get("whether_noise_was_applied")):
        required.append("I_mea_firstpass.npy")
    if metadata.get("source_intensity_array") == "scientific_bridge":
        required.append("I_exa_normalized_source.npy")
    return required


def _check_dataset(dataset_dir: Path) -> tuple[bool, list[str], dict[str, object] | None]:
    metadata_path = dataset_dir / "metadata.json"
    summary_path = dataset_dir / "dataset_summary.json"
    if not metadata_path.exists() or not summary_path.exists():
        return False, [f"missing metadata or summary in {dataset_dir}"], None

    metadata = _load_json(metadata_path)
    summary = _load_json(summary_path)
    ok = True
    messages: list[str] = []

    for required_name in _required_files_for_dataset(metadata):
        exists = (dataset_dir / required_name).exists()
        messages.append(f"required_file:{required_name} exists={exists}")
        ok &= exists

    active = np.load(dataset_dir / "I_exa.npy")
    raw = np.load(dataset_dir / "I_exa_raw.npy")
    active_kind = str(metadata["source_intensity_array"])
    selected_normalized_source_name = metadata.get("selected_normalized_source_array")
    selected_normalized_source_path = _resolve_relative_path(
        metadata.get("selected_normalized_source_path")
    )
    if active_kind == "raw":
        expected_active = raw
        expected_selected_source_path = dataset_dir / "I_exa_raw.npy"
    elif active_kind == "contracted":
        expected_active = np.load(dataset_dir / "I_exa_contracted.npy")
        expected_selected_source_path = dataset_dir / "I_exa_contracted.npy"
    elif active_kind == "scientific_bridge":
        normalized_source = np.load(dataset_dir / "I_exa_normalized_source.npy")
        expected_active = normalized_source * float(metadata["scientific_bridge_scale"])
        if selected_normalized_source_name == "raw":
            expected_selected_source_path = dataset_dir / "I_exa_raw.npy"
        elif selected_normalized_source_name == "contracted":
            expected_selected_source_path = dataset_dir / "I_exa_contracted.npy"
        else:
            expected_selected_source_path = None
    else:
        return False, [f"unsupported active kind {active_kind}"], summary

    semantic_match = np.allclose(active, expected_active, atol=1.0e-9, rtol=0.0)
    messages.append(f"active_semantic_match={semantic_match}")
    ok &= semantic_match
    selected_path_ok = (
        selected_normalized_source_path == expected_selected_source_path
        if expected_selected_source_path is not None
        else selected_normalized_source_path is None
    )
    messages.append(f"selected_normalized_source_path_match={selected_path_ok}")
    ok &= selected_path_ok

    raw_stats = compute_array_stats(raw)
    active_stats = compute_array_stats(active)
    if metadata.get("raw_array_stats") != raw_stats:
        ok = False
        messages.append("metadata_raw_array_stats_mismatch")
    if metadata.get("active_array_stats") != active_stats:
        ok = False
        messages.append("metadata_active_array_stats_mismatch")

    raw_mismatches = _check_summary_fields(summary, "I_exa_raw", raw_stats)
    active_mismatches = []
    for key, expected in {
        "I_exa_min": active_stats["min"],
        "I_exa_max": active_stats["max"],
        "I_exa_mean": active_stats["mean"],
        "negative_prediction_count": active_stats["negative_prediction_count"],
        "negative_prediction_fraction": active_stats["negative_prediction_fraction"],
        "count_above_1": active_stats["count_above_1"],
        "fraction_above_1": active_stats["fraction_above_1"],
        "active_array_min": active_stats["min"],
        "active_array_max": active_stats["max"],
        "active_array_mean": active_stats["mean"],
        "active_negative_prediction_count": active_stats["negative_prediction_count"],
        "active_negative_prediction_fraction": active_stats["negative_prediction_fraction"],
        "active_count_above_1": active_stats["count_above_1"],
        "active_fraction_above_1": active_stats["fraction_above_1"],
    }.items():
        if key not in summary or not _close(summary[key], expected):
            active_mismatches.append(f"{key}: got {summary.get(key)}, expected {expected}")
    if raw_mismatches:
        ok = False
        messages.extend(f"raw_summary_mismatch {item}" for item in raw_mismatches)
    if active_mismatches:
        ok = False
        messages.extend(f"active_summary_mismatch {item}" for item in active_mismatches)

    contracted = None
    if bool(metadata.get("whether_contracted_array_was_generated")):
        contracted = np.load(dataset_dir / "I_exa_contracted.npy")
        contracted_stats = compute_array_stats(contracted)
        if metadata.get("contracted_array_stats") != contracted_stats:
            ok = False
            messages.append("metadata_contracted_array_stats_mismatch")
        contracted_mismatches = _check_summary_fields(summary, "I_exa_contracted", contracted_stats)
        for key, expected in {
            "contracted_negative_prediction_count": contracted_stats["negative_prediction_count"],
            "contracted_negative_prediction_fraction": contracted_stats["negative_prediction_fraction"],
            "contracted_count_above_1": contracted_stats["count_above_1"],
            "contracted_fraction_above_1": contracted_stats["fraction_above_1"],
        }.items():
            if key not in summary or not _close(summary[key], expected):
                contracted_mismatches.append(f"{key}: got {summary.get(key)}, expected {expected}")
        comparison = compute_pairwise_change_stats(contracted, raw)
        comparison_mismatches = _check_comparison_fields(
            summary,
            "contracted_vs_raw",
            comparison,
        )
        if "number_of_clipped_points" not in summary or not _close(
            summary["number_of_clipped_points"], comparison["number_of_changed_points"]
        ):
            comparison_mismatches.append(
                "number_of_clipped_points mismatch with contracted_vs_raw_number_of_changed_points"
            )
        if contracted_mismatches:
            ok = False
            messages.extend(f"contracted_summary_mismatch {item}" for item in contracted_mismatches)
        if comparison_mismatches:
            ok = False
            messages.extend(f"contracted_comparison_mismatch {item}" for item in comparison_mismatches)

    if bool(metadata.get("whether_noise_was_applied")):
        noise = np.load(dataset_dir / "I_mea_firstpass.npy")
        noise_stats = compute_array_stats(noise)
        if metadata.get("I_mea_firstpass_stats") != noise_stats:
            ok = False
            messages.append("metadata_noise_stats_mismatch")

        source_role = str(metadata["source_intensity_array_for_noise"])
        if source_role == "contracted":
            noise_source = contracted
        elif source_role == "raw":
            noise_source = raw
        elif source_role == "scientific_bridge":
            noise_source = active
        else:
            ok = False
            noise_source = None
            messages.append(f"unsupported noise source role {source_role}")
        if noise_source is not None:
            declared_noise_source_path = _resolve_relative_path(
                metadata.get("source_intensity_array_for_noise_path")
            )
            if source_role == "contracted":
                expected_noise_source_path = dataset_dir / "I_exa_contracted.npy"
            elif source_role == "raw":
                expected_noise_source_path = dataset_dir / "I_exa_raw.npy"
            else:
                expected_noise_source_path = dataset_dir / "I_exa.npy"
            noise_source_path_ok = declared_noise_source_path == expected_noise_source_path
            messages.append(f"noise_source_path_match={noise_source_path_ok}")
            ok &= noise_source_path_ok
            comparison = compute_pairwise_change_stats(noise, noise_source)
            for key, expected in {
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
            }.items():
                if key not in summary or not _close(summary[key], expected):
                    ok = False
                    messages.append(f"noise_summary_mismatch {key}: got {summary.get(key)}, expected {expected}")
            rng = np.random.default_rng(int(metadata["firstpass_noise_seed"]))
            rebuilt = add_multiplicative_gaussian_noise(
                noise_source,
                sigma_percent=float(metadata["noise_level"]),
                rng=rng,
            )
            rebuild_ok = np.allclose(noise, rebuilt, atol=1.0e-9, rtol=0.0)
            messages.append(f"noise_rebuild_match={rebuild_ok}")
            ok &= rebuild_ok

    if metadata.get("source_intensity_array") == "scientific_bridge":
        normalized_source = np.load(dataset_dir / "I_exa_normalized_source.npy")
        comparison = compute_pairwise_change_stats(active, normalized_source)
        scale_summary = compute_scale_ratio_summary(active, normalized_source)
        for key, expected in {
            "I_exa_normalized_source_min": float(np.min(normalized_source)),
            "I_exa_normalized_source_max": float(np.max(normalized_source)),
            "I_exa_normalized_source_mean": float(np.mean(normalized_source)),
            "bridge_scale": float(metadata["scientific_bridge_scale"]),
            "scientific_bridge_min": active_stats["min"],
            "scientific_bridge_max": active_stats["max"],
            "scientific_bridge_mean": active_stats["mean"],
            "scientific_bridge_negative_count": active_stats["negative_prediction_count"],
            "scientific_bridge_negative_fraction": active_stats["negative_prediction_fraction"],
        }.items():
            if key not in summary or not _close(summary[key], expected):
                ok = False
                messages.append(f"bridge_summary_mismatch {key}: got {summary.get(key)}, expected {expected}")
        comp_mismatches = _check_comparison_fields(
            summary,
            "bridge_vs_normalized_source",
            comparison,
        )
        scale_mismatches = _check_scale_ratio_fields(
            summary,
            "bridge_active",
            scale_summary,
        )
        if comp_mismatches:
            ok = False
            messages.extend(f"bridge_comparison_mismatch {item}" for item in comp_mismatches)
        if scale_mismatches:
            ok = False
            messages.extend(f"bridge_scale_mismatch {item}" for item in scale_mismatches)

    for path_key in (
        "source_model_artifact",
        "ray_table_path",
        "i_exa_path",
        "active_array_path",
        "i_exa_raw_path",
        "i_exa_contracted_path",
        "i_mea_firstpass_path",
        "selected_normalized_source_path",
        "source_intensity_array_for_noise_path",
        "i_exa_normalized_source_path",
    ):
        value = metadata.get(path_key)
        if value is None:
            continue
        rel_ok = _is_relative_project_path(value)
        messages.append(f"{path_key}_relative={rel_ok}")
        ok &= rel_ok

    return ok, messages, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check Stage 1D.B artifact completeness and summary consistency.")
    parser.add_argument("--dataset-dirs", nargs="*", default=list(DEFAULT_DATASET_DIRS))
    parser.add_argument("--evaluation-summary", default=DEFAULT_EVALUATION_SUMMARY)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    overall_ok = True
    summaries_by_dataset_dir: dict[str, dict[str, object]] = {}

    print("Stage 1D.B bounded-output artifact check")
    for rel in args.dataset_dirs:
        dataset_dir = PROJECT_ROOT / rel
        ok, messages, summary = _check_dataset(dataset_dir)
        print(f"\n[{rel}]")
        for message in messages:
            print(message)
        print(f"dataset_check={'PASS' if ok else 'FAIL'}")
        overall_ok &= ok
        if summary is not None:
            summaries_by_dataset_dir[str(summary["dataset_dir"])] = summary

    evaluation_path = PROJECT_ROOT / args.evaluation_summary
    if evaluation_path.exists():
        evaluation = _load_json(evaluation_path)
        rows = evaluation.get("rows", [])
        print("\n[bounded_output_summary]")
        required_roles = {
            "GI_LOW_INFO_4CAM_16x16": {"raw", "contracted"},
            "GI_MID_INFO_8CAM_24x24": {"raw", "contracted"},
            "GI_HIGH_INFO_12CAM_32x32": {"raw", "contracted"},
            "GI_LOW_INFO_4CAM_16x16_noise01": {"noise"},
            "GI_BRIDGE_PILOT_2CAM_8x8_scientific": {"bridge_raw", "bridge_active"},
        }
        seen_roles: dict[str, set[str]] = {}
        for row in rows:
            dataset_dir = str(row["dataset_dir"])
            preset_key = Path(dataset_dir).name
            seen_roles.setdefault(preset_key, set()).add(str(row["value_role"]))
            ds_summary = summaries_by_dataset_dir.get(dataset_dir)
            if ds_summary is None:
                overall_ok = False
                print(f"missing dataset_summary for evaluation row {dataset_dir}")
                continue
            if row["value_role"] == "raw":
                row_ok = _close(row["mean"], ds_summary["I_exa_raw_mean"]) and _close(
                    row["count_above_1"], ds_summary["I_exa_raw_count_above_1"]
                )
            elif row["value_role"] == "contracted":
                row_ok = _close(row["mean"], ds_summary["I_exa_contracted_mean"]) and _close(
                    row["number_of_changed_points"], ds_summary["contracted_vs_raw_number_of_changed_points"]
                )
            elif row["value_role"] == "noise":
                row_ok = _close(row["mean"], ds_summary["I_mea_firstpass_mean"]) and _close(
                    row["mean_abs_diff"], ds_summary["mean_abs_diff_vs_source"]
                )
            elif row["value_role"] == "bridge_raw":
                row_ok = _close(row["mean"], ds_summary["I_exa_raw_mean"])
            elif row["value_role"] == "bridge_active":
                row_ok = _close(row["mean"], ds_summary["scientific_bridge_mean"]) and _close(
                    row["scale_ratio_mean"], ds_summary["bridge_active_scale_ratio_mean"]
                )
            else:
                row_ok = False
            print(f"{dataset_dir}:{row['value_role']} match={row_ok}")
            overall_ok &= row_ok

        for preset_key, roles in required_roles.items():
            has_roles = seen_roles.get(preset_key, set())
            role_ok = roles.issubset(has_roles)
            print(f"{preset_key}:required_roles_match={role_ok}")
            overall_ok &= role_ok
    else:
        overall_ok = False
        print(f"\n[bounded_output_summary]\nmissing {evaluation_path}")

    print(f"\nstage1d_b_consistency_check = {'PASS' if overall_ok else 'FAIL'}")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
