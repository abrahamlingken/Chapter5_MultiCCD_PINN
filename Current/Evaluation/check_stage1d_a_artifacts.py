"""Check Stage 1D.A artifact semantic consistency."""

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
    from Current.Observation.value_contracts import compute_array_stats  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Observation.noise_models import add_multiplicative_gaussian_noise  # noqa: E402
    from Current.Observation.value_contracts import compute_array_stats  # noqa: E402


DEFAULT_DATASET_DIRS = (
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16",
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_MID_INFO_8CAM_24x24",
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_HIGH_INFO_12CAM_32x32",
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01",
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_BRIDGE_PILOT_2CAM_8x8_scientific",
)
DEFAULT_SWEEP_SUMMARY = "Artifacts/CCD_Synthetic/stage1d_a_sweep/sweep_summary.json"


def _is_relative_project_path(value: object) -> bool:
    if not isinstance(value, str):
        return False
    return not (len(value) >= 2 and value[1] == ":")


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _stats_match(prefix: str, summary: dict[str, object], stats: dict[str, float | int]) -> list[str]:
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
        got = summary[key]
        if isinstance(value, int):
            if got != value:
                mismatches.append(f"{key}: got {got}, expected {value}")
        else:
            if not np.isclose(float(got), float(value), atol=1.0e-9, rtol=0.0):
                mismatches.append(f"{key}: got {got}, expected {value}")
    return mismatches


def _resolve_relative_path(base: Path, value: object) -> Path | None:
    if value is None:
        return None
    path = Path(str(value))
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _check_dataset(dataset_dir: Path) -> tuple[bool, list[str], dict[str, object] | None]:
    messages: list[str] = []
    ok = True

    metadata_path = dataset_dir / "metadata.json"
    summary_path = dataset_dir / "dataset_summary.json"
    if not metadata_path.exists() or not summary_path.exists():
        return False, [f"missing metadata or summary in {dataset_dir}"], None

    metadata = _load_json(metadata_path)
    summary = _load_json(summary_path)
    active = np.load(dataset_dir / "I_exa.npy")
    raw = np.load(dataset_dir / "I_exa_raw.npy")

    source_kind = metadata["source_intensity_array"]
    expected_active: np.ndarray
    if source_kind == "raw":
        expected_active = raw
    elif source_kind == "contracted":
        contracted_path = dataset_dir / "I_exa_contracted.npy"
        if not contracted_path.exists():
            return False, ["contracted source declared but I_exa_contracted.npy missing"], summary
        expected_active = np.load(contracted_path)
    elif source_kind == "scientific_bridge":
        bridge_source_path = _resolve_relative_path(dataset_dir, metadata.get("i_exa_normalized_source_path"))
        if bridge_source_path is None or not bridge_source_path.exists():
            return False, ["scientific bridge declared but I_exa_normalized_source path missing"], summary
        normalized_source = np.load(bridge_source_path)
        if metadata.get("normalized_source_stats") != compute_array_stats(normalized_source):
            ok = False
            messages.append("metadata_normalized_source_stats_mismatch")
        bridge_scale = float(metadata["scientific_bridge_scale"])
        expected_active = normalized_source * bridge_scale
    else:
        return False, [f"unsupported source_intensity_array: {source_kind}"], summary

    semantic_ok = np.allclose(active, expected_active, atol=1.0e-9, rtol=0.0)
    messages.append(f"active_array_kind={source_kind} semantic_match={semantic_ok}")
    ok &= semantic_ok

    raw_stats = compute_array_stats(raw)
    active_stats = compute_array_stats(active)
    metadata_raw_stats = metadata.get("raw_array_stats")
    metadata_active_stats = metadata.get("active_array_stats")
    if metadata_raw_stats != raw_stats:
        ok = False
        messages.append("metadata_raw_array_stats_mismatch")
    if metadata_active_stats != active_stats:
        ok = False
        messages.append("metadata_active_array_stats_mismatch")
    raw_mismatches = _stats_match("I_exa_raw", summary, raw_stats)
    active_mismatches = []
    if not np.isclose(float(summary["I_exa_min"]), float(active_stats["min"]), atol=1.0e-9, rtol=0.0):
        active_mismatches.append("I_exa_min")
    if not np.isclose(float(summary["I_exa_max"]), float(active_stats["max"]), atol=1.0e-9, rtol=0.0):
        active_mismatches.append("I_exa_max")
    if not np.isclose(float(summary["I_exa_mean"]), float(active_stats["mean"]), atol=1.0e-9, rtol=0.0):
        active_mismatches.append("I_exa_mean")
    for key, expected in (
        ("negative_prediction_count", active_stats["negative_prediction_count"]),
        ("negative_prediction_fraction", active_stats["negative_prediction_fraction"]),
        ("count_above_1", active_stats["count_above_1"]),
        ("fraction_above_1", active_stats["fraction_above_1"]),
        ("active_negative_prediction_count", active_stats["negative_prediction_count"]),
        ("active_negative_prediction_fraction", active_stats["negative_prediction_fraction"]),
        ("active_count_above_1", active_stats["count_above_1"]),
        ("active_fraction_above_1", active_stats["fraction_above_1"]),
    ):
        got = summary.get(key)
        if isinstance(expected, int):
            if got != expected:
                active_mismatches.append(f"{key}: got {got}, expected {expected}")
        else:
            if not np.isclose(float(got), float(expected), atol=1.0e-9, rtol=0.0):
                active_mismatches.append(f"{key}: got {got}, expected {expected}")
    if raw_mismatches:
        ok = False
        messages.extend(f"raw_stats_mismatch {item}" for item in raw_mismatches)
    if active_mismatches:
        ok = False
        messages.extend(f"active_stats_mismatch {item}" for item in active_mismatches)

    contracted_path_value = metadata.get("i_exa_contracted_path")
    if contracted_path_value is not None:
        contracted_path = _resolve_relative_path(dataset_dir, contracted_path_value)
        if contracted_path is None or not contracted_path.exists():
            ok = False
            messages.append("contracted_path_missing")
        else:
            contracted = np.load(contracted_path)
            contracted_stats = compute_array_stats(contracted)
            if metadata.get("contracted_array_stats") != contracted_stats:
                ok = False
                messages.append("metadata_contracted_array_stats_mismatch")
            contracted_mismatches = _stats_match("I_exa_contracted", summary, contracted_stats)
            for key, expected in (
                ("contracted_negative_prediction_count", contracted_stats["negative_prediction_count"]),
                ("contracted_negative_prediction_fraction", contracted_stats["negative_prediction_fraction"]),
                ("contracted_count_above_1", contracted_stats["count_above_1"]),
                ("contracted_fraction_above_1", contracted_stats["fraction_above_1"]),
            ):
                got = summary.get(key)
                if isinstance(expected, int):
                    if got != expected:
                        contracted_mismatches.append(f"{key}: got {got}, expected {expected}")
                else:
                    if not np.isclose(float(got), float(expected), atol=1.0e-9, rtol=0.0):
                        contracted_mismatches.append(f"{key}: got {got}, expected {expected}")
            if contracted_mismatches:
                ok = False
                messages.extend(f"contracted_stats_mismatch {item}" for item in contracted_mismatches)

    if bool(metadata.get("whether_noise_was_applied")):
        noise_path = _resolve_relative_path(dataset_dir, metadata.get("i_mea_firstpass_path"))
        noise_source_kind = metadata.get("source_intensity_array_for_noise")
        if noise_path is None or not noise_path.exists():
            ok = False
            messages.append("noise_path_missing")
        else:
            saved_noise = np.load(noise_path)
            if noise_source_kind == "raw":
                noise_source = raw
            elif noise_source_kind == "contracted":
                noise_source = np.load(_resolve_relative_path(dataset_dir, metadata.get("i_exa_contracted_path")))
            elif noise_source_kind == "scientific_bridge":
                noise_source = active
            else:
                ok = False
                messages.append(f"unsupported source_intensity_array_for_noise={noise_source_kind}")
                noise_source = None
            if noise_source is not None:
                rng = np.random.default_rng(int(metadata["firstpass_noise_seed"]))
                rebuilt_noise = add_multiplicative_gaussian_noise(
                    noise_source,
                    sigma_percent=float(metadata["noise_level"]),
                    rng=rng,
                )
                noise_ok = np.allclose(saved_noise, rebuilt_noise, atol=1.0e-9, rtol=0.0)
                ok &= noise_ok
                messages.append(f"noise_rebuild_match={noise_ok}")

    for path_key in (
        "source_model_artifact",
        "ray_table_path",
        "i_exa_path",
        "active_array_path",
        "i_exa_raw_path",
        "i_exa_contracted_path",
        "i_mea_firstpass_path",
        "i_exa_normalized_source_path",
    ):
        value = metadata.get(path_key)
        if value is None:
            continue
        rel_ok = _is_relative_project_path(value)
        ok &= rel_ok
        messages.append(f"{path_key}_relative={rel_ok}")

    return ok, messages, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check Stage 1D.A artifact semantic consistency.")
    parser.add_argument("--dataset-dirs", nargs="*", default=list(DEFAULT_DATASET_DIRS))
    parser.add_argument("--sweep-summary", default=DEFAULT_SWEEP_SUMMARY)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    overall_ok = True
    dataset_summaries: dict[str, dict[str, object]] = {}

    print("Stage 1D.A semantic artifact check")
    for rel in args.dataset_dirs:
        dataset_dir = PROJECT_ROOT / rel
        ok, messages, summary = _check_dataset(dataset_dir)
        print(f"\n[{rel}]")
        for message in messages:
            print(message)
        print(f"dataset_check={'PASS' if ok else 'FAIL'}")
        overall_ok &= ok
        if summary is not None:
            dataset_summaries[str(summary["dataset_dir"])] = summary

    sweep_path = PROJECT_ROOT / args.sweep_summary
    if sweep_path.exists():
        sweep = _load_json(sweep_path)
        print("\n[sweep_summary]")
        for collection_name in ("rows", "noise_rows"):
            for row in sweep.get(collection_name, []):
                dataset_dir = row["dataset_dir"]
                ds = dataset_summaries.get(str(dataset_dir))
                if ds is None:
                    overall_ok = False
                    print(f"missing dataset_summary for sweep row {dataset_dir}")
                    continue
                row_ok = (
                    row["source_intensity_array"] == ds["source_intensity_array"]
                    and np.isclose(float(row["I_exa_mean"]), float(ds["I_exa_mean"]), atol=1.0e-9, rtol=0.0)
                    and row["count_above_1"] == ds["count_above_1"]
                )
                print(f"{collection_name}:{dataset_dir} match={row_ok}")
                overall_ok &= row_ok
    else:
        overall_ok = False
        print(f"\n[sweep_summary]\nmissing {sweep_path}")

    print(f"\nsemantic_consistency_check = {'PASS' if overall_ok else 'FAIL'}")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
