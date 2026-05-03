"""Artifact consistency checks for Stage 1E summaries and datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Evaluation.generate_ccd_synthetic_dataset import (  # noqa: E402
        DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE,
        build_parser as build_dataset_parser,
    )
    from Current.Utils.io_formats import load_json  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Evaluation.generate_ccd_synthetic_dataset import (  # noqa: E402
        DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE,
        build_parser as build_dataset_parser,
    )
    from Current.Utils.io_formats import load_json  # noqa: E402


def _is_relative(path_value: str | None) -> bool:
    if path_value in (None, ""):
        return True
    return not Path(str(path_value)).is_absolute()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check Stage 1E artifacts.")
    parser.add_argument(
        "--output-stability-summary",
        default="Artifacts/CCD_Synthetic/stage1e_output_stability/output_stability_summary.json",
    )
    parser.add_argument(
        "--noise-strategy-summary",
        default="Artifacts/CCD_Synthetic/stage1e_noise_strategy_review/noise_strategy_summary.json",
    )
    parser.add_argument(
        "--bridge-policy-summary",
        default="Artifacts/CCD_Synthetic/stage1e_bridge_policy/bridge_policy_summary.json",
    )
    parser.add_argument(
        "--review-summary",
        default="Artifacts/CCD_Synthetic/stage1e_review/stage1e_review_summary.json",
    )
    return parser


def _check_output_rows(path: Path) -> bool:
    payload = load_json(path)
    ok = True
    for row in payload["rows"]:
        dataset_dir = PROJECT_ROOT / row["dataset_dir"]
        metadata = load_json(dataset_dir / "metadata.json")
        active = np.load(dataset_dir / "I_exa.npy")
        raw = np.load(dataset_dir / "I_exa_raw.npy")
        print(f"\n[{row['dataset_dir']}]")
        print(f"dataset_dir_relative={_is_relative(row['dataset_dir'])}")
        print(
            "output_stability_strategy_match="
            f"{metadata.get('output_stability_strategy') == row['strategy_name']}"
        )
        active_matches = active.shape == raw.shape
        print(f"shape_match_raw_active={active_matches}")
        ok &= _is_relative(row["dataset_dir"])
        ok &= metadata.get("output_stability_strategy") == row["strategy_name"]
        ok &= active_matches
    return ok


def _check_noise_rows(path: Path) -> bool:
    payload = load_json(path)
    ok = True
    for row in payload["rows"]:
        dataset_dir = PROJECT_ROOT / row["dataset_dir"]
        metadata = load_json(dataset_dir / "metadata.json")
        print(f"\n[{row['dataset_dir']}]")
        print(f"dataset_dir_relative={_is_relative(row['dataset_dir'])}")
        print(
            "noise_source_role_match="
            f"{metadata.get('source_array_role_for_noise') == row['source_array_role_for_noise']}"
        )
        ok &= _is_relative(row["dataset_dir"])
        ok &= metadata.get("source_array_role_for_noise") == row["source_array_role_for_noise"]
    return ok


def _check_bridge(path: Path) -> bool:
    payload = load_json(path)
    dataset_dir = PROJECT_ROOT / payload["bridge_dataset_dir"]
    metadata = load_json(dataset_dir / "metadata.json")
    ok = True
    print(f"\n[{payload['bridge_dataset_dir']}]")
    print(f"bridge_dataset_dir_relative={_is_relative(payload['bridge_dataset_dir'])}")
    print(
        "bridge_source_role_match="
        f"{metadata.get('source_intensity_array') == 'scientific_bridge'}"
    )
    ok &= _is_relative(payload["bridge_dataset_dir"])
    ok &= metadata.get("source_intensity_array") == "scientific_bridge"
    return ok


def run_checks(args: argparse.Namespace) -> bool:
    parser = build_dataset_parser()
    defaults = parser.parse_args([])
    default_noise_ok = (
        DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE == "contracted"
        and defaults.noise_source_array == "contracted"
    )
    print(f"default_noise_source_role_is_contracted={default_noise_ok}")

    output_ok = _check_output_rows(PROJECT_ROOT / args.output_stability_summary)
    noise_ok = _check_noise_rows(PROJECT_ROOT / args.noise_strategy_summary)
    bridge_ok = _check_bridge(PROJECT_ROOT / args.bridge_policy_summary)
    review_payload = load_json(PROJECT_ROOT / args.review_summary)
    review_ok = _is_relative(review_payload["next_stage_name_if_any"]) if review_payload["next_stage_name_if_any"] is not None else True
    print(f"\nreview_summary_present={bool(review_payload)}")
    print(f"review_summary_ok={review_ok}")

    all_ok = default_noise_ok and output_ok and noise_ok and bridge_ok and review_ok
    print(f"\nstage1e_consistency_check = {'PASS' if all_ok else 'FAIL'}")
    return all_ok


def main() -> int:
    args = build_parser().parse_args()
    return 0 if run_checks(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
