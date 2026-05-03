"""Check Stage 1D.D noise-policy and bridge-criteria artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Evaluation.generate_ccd_synthetic_dataset import build_parser  # noqa: E402
    from Current.Observation.value_contracts import (  # noqa: E402
        compute_array_stats,
        compute_pairwise_change_stats,
    )
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Evaluation.generate_ccd_synthetic_dataset import build_parser  # noqa: E402
    from Current.Observation.value_contracts import (  # noqa: E402
        compute_array_stats,
        compute_pairwise_change_stats,
    )


DEFAULT_NOISE_DIRS = (
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01_from_raw",
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01_from_contracted",
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_MID_INFO_8CAM_24x24_noise01_from_raw",
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_MID_INFO_8CAM_24x24_noise01_from_contracted",
)
DEFAULT_NOISE_POLICY_SUMMARY = (
    "Artifacts/CCD_Synthetic/stage1d_d_noise_policy_sweep/noise_policy_summary.json"
)
DEFAULT_BRIDGE_CRITERIA_SUMMARY = (
    "Artifacts/CCD_Synthetic/stage1d_d_bridge_criteria/bridge_criteria_summary.json"
)
DEFAULT_REVIEW_SUMMARY = (
    "Artifacts/CCD_Synthetic/stage1d_d_review/stage1d_d_review_summary.json"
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


def _check_noise_dir(dataset_dir: Path) -> tuple[bool, list[str]]:
    metadata = _load_json(dataset_dir / "metadata.json")
    summary = _load_json(dataset_dir / "dataset_summary.json")
    ok = True
    messages: list[str] = []

    required = (
        "ray_table.npz",
        "I_exa.npy",
        "I_exa_raw.npy",
        "I_exa_contracted.npy",
        "I_mea_firstpass.npy",
        "metadata.json",
        "dataset_summary.json",
    )
    for name in required:
        exists = (dataset_dir / name).exists()
        messages.append(f"required_file:{name} exists={exists}")
        ok &= exists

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
    source_array = np.load(source_path)
    noise_array = np.load(dataset_dir / "I_mea_firstpass.npy")
    noise_stats = compute_array_stats(noise_array)
    comparison = compute_pairwise_change_stats(noise_array, source_array)

    checks = {
        "default_firstpass_noise_source_role_frozen": metadata.get("default_firstpass_noise_source_role")
        == "contracted",
        "noise_source_role_match_summary": metadata.get("source_intensity_array_for_noise")
        == summary.get("source_intensity_array_for_noise"),
        "noise_summary_count_above_1_match": _close(
            summary.get("I_mea_firstpass_count_above_1"),
            noise_stats["count_above_1"],
        ),
        "noise_summary_mean_abs_diff_match": _close(
            summary.get("mean_abs_diff_vs_source"),
            comparison["mean_abs_diff"],
        ),
    }
    for key, value in checks.items():
        messages.append(f"{key}={value}")
        ok &= bool(value)

    return ok, messages


def build_parser_stage1d_d() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check Stage 1D.D artifacts."
    )
    parser.add_argument("--noise-dirs", nargs="+", default=list(DEFAULT_NOISE_DIRS))
    parser.add_argument("--noise-policy-summary", default=DEFAULT_NOISE_POLICY_SUMMARY)
    parser.add_argument("--bridge-criteria-summary", default=DEFAULT_BRIDGE_CRITERIA_SUMMARY)
    parser.add_argument("--review-summary", default=DEFAULT_REVIEW_SUMMARY)
    return parser


def main() -> int:
    args = build_parser_stage1d_d().parse_args()
    all_ok = True

    parser = build_parser()
    defaults = parser.parse_args([])
    default_frozen = getattr(defaults, "noise_source_array", None) == "contracted"
    print(f"default_noise_source_role_is_contracted={default_frozen}")
    all_ok &= default_frozen
    print()

    for rel_dir in args.noise_dirs:
        dataset_dir = PROJECT_ROOT / rel_dir
        print(f"[{rel_dir}]")
        ok, messages = _check_noise_dir(dataset_dir)
        for message in messages:
            print(message)
        print(f"dataset_check={'PASS' if ok else 'FAIL'}")
        print()
        all_ok &= ok

    noise_summary = _load_json(PROJECT_ROOT / args.noise_policy_summary)
    bridge_summary = _load_json(PROJECT_ROOT / args.bridge_criteria_summary)
    review_summary = _load_json(PROJECT_ROOT / args.review_summary)

    noise_summary_ok = (
        noise_summary.get("default_recommended_noise_source_role") == "contracted"
        and noise_summary.get("default_noise_source_role_frozen") is True
        and len(noise_summary.get("per_preset", [])) >= 2
    )
    print(f"noise_policy_summary_ok={noise_summary_ok}")
    all_ok &= noise_summary_ok

    bridge_summary_ok = (
        bridge_summary.get("recommended_status") in {
            "continue_restricted_bridge_hardening",
            "stop_higher_fidelity_bridge_pilot",
        }
        and "criteria" in bridge_summary
    )
    print(f"bridge_criteria_summary_ok={bridge_summary_ok}")
    all_ok &= bridge_summary_ok

    review_summary_ok = (
        review_summary.get("default_recommended_noise_source_role") == "contracted"
        and review_summary.get("stage_boundary") == "stage1d_d_only"
        and len(review_summary.get("rows", [])) >= 3
    )
    print(f"stage1d_d_review_summary_ok={review_summary_ok}")
    all_ok &= review_summary_ok
    print()

    print(f"stage1d_d_consistency_check = {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
