"""Evaluate restricted Stage 1D.B raw/contracted/noise/bridge artifacts."""

from __future__ import annotations

import argparse
import csv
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
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Observation.value_contracts import (  # noqa: E402
        compute_array_stats,
        compute_pairwise_change_stats,
        compute_scale_ratio_summary,
    )
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402


DEFAULT_GI_DIRS = (
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16",
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_MID_INFO_8CAM_24x24",
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_HIGH_INFO_12CAM_32x32",
)
DEFAULT_NOISE_DIR = (
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01"
)
DEFAULT_BRIDGE_DIR = (
    "Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_BRIDGE_PILOT_2CAM_8x8_scientific"
)


def _path_relative_to_project(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _stats_fields(stats: dict[str, float | int]) -> dict[str, object]:
    return {
        "min": stats["min"],
        "max": stats["max"],
        "mean": stats["mean"],
        "negative_prediction_count": stats["negative_prediction_count"],
        "negative_prediction_fraction": stats["negative_prediction_fraction"],
        "count_above_1": stats["count_above_1"],
        "fraction_above_1": stats["fraction_above_1"],
    }


def _comparison_fields(stats: dict[str, object] | None) -> dict[str, object]:
    if stats is None:
        return {
            "mean_abs_diff": None,
            "max_abs_diff": None,
            "relative_l2": None,
            "fraction_changed": None,
            "number_of_changed_points": None,
        }
    return {
        "mean_abs_diff": stats["mean_abs_diff"],
        "max_abs_diff": stats["max_abs_diff"],
        "relative_l2": stats["relative_l2"],
        "fraction_changed": stats["fraction_changed"],
        "number_of_changed_points": stats["number_of_changed_points"],
    }


def _scale_ratio_fields(stats: dict[str, object] | None) -> dict[str, object]:
    if stats is None:
        return {
            "scale_ratio_min": None,
            "scale_ratio_max": None,
            "scale_ratio_mean": None,
            "scale_ratio_median": None,
            "scale_ratio_finite_fraction": None,
            "scale_ratio_finite_count": None,
            "extreme_amplification_threshold": None,
            "extreme_amplification_present": None,
        }
    return {
        "scale_ratio_min": stats["scale_ratio_min"],
        "scale_ratio_max": stats["scale_ratio_max"],
        "scale_ratio_mean": stats["scale_ratio_mean"],
        "scale_ratio_median": stats["scale_ratio_median"],
        "scale_ratio_finite_fraction": stats["scale_ratio_finite_fraction"],
        "scale_ratio_finite_count": stats["scale_ratio_finite_count"],
        "extreme_amplification_threshold": stats["extreme_amplification_threshold"],
        "extreme_amplification_present": stats["extreme_amplification_present"],
    }


def _base_row(
    *,
    dataset_dir: Path,
    metadata: dict[str, object],
    value_role: str,
    values,
) -> dict[str, object]:
    stats = compute_array_stats(values)
    row = {
        "dataset_dir": _path_relative_to_project(dataset_dir),
        "preset_name": metadata["preset_name"],
        "dataset_kind": metadata["dataset_kind"],
        "value_role": value_role,
        "contract_mode": metadata["contract_mode"],
        "source_intensity_array": metadata["source_intensity_array"],
        "number_of_rays": metadata["number_of_rays"],
        "number_of_cameras": metadata["number_of_cameras"],
        "resolution": metadata["resolution"],
        "geometry_family": metadata["geometry_family"],
        "information_tier": metadata["information_tier"],
        "surface_coverage_policy": metadata["surface_coverage_policy"],
        "whether_noise_was_applied": metadata["whether_noise_was_applied"],
    }
    row.update(_stats_fields(stats))
    return row


def _load_dataset_arrays(dataset_dir: Path) -> dict[str, np.ndarray]:
    arrays = {
        "active": np.load(dataset_dir / "I_exa.npy"),
        "raw": np.load(dataset_dir / "I_exa_raw.npy"),
    }
    contracted_path = dataset_dir / "I_exa_contracted.npy"
    if contracted_path.exists():
        arrays["contracted"] = np.load(contracted_path)
    noise_path = dataset_dir / "I_mea_firstpass.npy"
    if noise_path.exists():
        arrays["noise"] = np.load(noise_path)
    normalized_source_path = dataset_dir / "I_exa_normalized_source.npy"
    if normalized_source_path.exists():
        arrays["bridge_source"] = np.load(normalized_source_path)
    return arrays


def _rows_for_gi_dataset(dataset_dir: Path) -> tuple[list[dict[str, object]], dict[str, object]]:
    metadata = _load_json(dataset_dir / "metadata.json")
    arrays = _load_dataset_arrays(dataset_dir)
    raw = arrays["raw"]
    contracted = arrays.get("contracted")

    rows: list[dict[str, object]] = []
    raw_row = _base_row(dataset_dir=dataset_dir, metadata=metadata, value_role="raw", values=raw)
    raw_row["comparison_base_role"] = None
    raw_row.update(_comparison_fields(None))
    rows.append(raw_row)

    contracted_comparison = None
    if contracted is not None:
        contracted_comparison = compute_pairwise_change_stats(contracted, raw)
        contracted_row = _base_row(
            dataset_dir=dataset_dir,
            metadata=metadata,
            value_role="contracted",
            values=contracted,
        )
        contracted_row["comparison_base_role"] = "raw"
        contracted_row.update(_comparison_fields(contracted_comparison))
        contracted_row["number_of_clipped_points"] = contracted_comparison["number_of_changed_points"]
        rows.append(contracted_row)

    return rows, {
        "dataset_dir": _path_relative_to_project(dataset_dir),
        "preset_name": metadata["preset_name"],
        "contracted_vs_raw": contracted_comparison,
    }


def _row_for_noise_dataset(dataset_dir: Path) -> tuple[dict[str, object], dict[str, object]]:
    metadata = _load_json(dataset_dir / "metadata.json")
    arrays = _load_dataset_arrays(dataset_dir)
    noise = arrays["noise"]
    source_role = str(metadata["source_intensity_array_for_noise"])
    if source_role == "contracted":
        source_array = arrays["contracted"]
    elif source_role == "raw":
        source_array = arrays["raw"]
    elif source_role == "scientific_bridge":
        source_array = arrays["active"]
    else:
        raise ValueError(f"Unsupported source_intensity_array_for_noise: {source_role}")

    comparison = compute_pairwise_change_stats(noise, source_array)
    row = _base_row(dataset_dir=dataset_dir, metadata=metadata, value_role="noise", values=noise)
    row["comparison_base_role"] = source_role
    row["source_array_role"] = source_role
    row.update(_comparison_fields(comparison))
    return row, {
        "dataset_dir": _path_relative_to_project(dataset_dir),
        "preset_name": metadata["preset_name"],
        "noise_vs_source": comparison,
        "source_array_role": source_role,
    }


def _rows_for_bridge_dataset(dataset_dir: Path) -> tuple[list[dict[str, object]], dict[str, object]]:
    metadata = _load_json(dataset_dir / "metadata.json")
    arrays = _load_dataset_arrays(dataset_dir)
    raw = arrays["raw"]
    bridge_source = arrays["bridge_source"]
    active = arrays["active"]

    raw_row = _base_row(dataset_dir=dataset_dir, metadata=metadata, value_role="bridge_raw", values=raw)
    raw_row["comparison_base_role"] = None
    raw_row.update(_comparison_fields(None))

    bridge_comparison = compute_pairwise_change_stats(active, bridge_source)
    bridge_scale_summary = compute_scale_ratio_summary(active, bridge_source)
    active_row = _base_row(
        dataset_dir=dataset_dir,
        metadata=metadata,
        value_role="bridge_active",
        values=active,
    )
    active_row["comparison_base_role"] = "bridge_raw"
    active_row["source_array_role"] = metadata["scientific_bridge_source_array"]
    active_row.update(_comparison_fields(bridge_comparison))
    active_row.update(_scale_ratio_fields(bridge_scale_summary))
    return [raw_row, active_row], {
        "dataset_dir": _path_relative_to_project(dataset_dir),
        "preset_name": metadata["preset_name"],
        "bridge_vs_normalized_source": bridge_comparison,
        "bridge_scale_ratio_summary": bridge_scale_summary,
    }


def _write_csv(rows: list[dict[str, object]], out_path: Path) -> Path:
    fieldnames = [
        "dataset_dir",
        "preset_name",
        "dataset_kind",
        "value_role",
        "comparison_base_role",
        "source_array_role",
        "contract_mode",
        "source_intensity_array",
        "number_of_rays",
        "number_of_cameras",
        "resolution",
        "geometry_family",
        "information_tier",
        "surface_coverage_policy",
        "whether_noise_was_applied",
        "min",
        "max",
        "mean",
        "negative_prediction_count",
        "negative_prediction_fraction",
        "count_above_1",
        "fraction_above_1",
        "mean_abs_diff",
        "max_abs_diff",
        "relative_l2",
        "fraction_changed",
        "number_of_changed_points",
        "number_of_clipped_points",
        "scale_ratio_min",
        "scale_ratio_max",
        "scale_ratio_mean",
        "scale_ratio_median",
        "scale_ratio_finite_fraction",
        "scale_ratio_finite_count",
        "extreme_amplification_threshold",
        "extreme_amplification_present",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            if isinstance(csv_row.get("resolution"), list):
                csv_row["resolution"] = "x".join(str(v) for v in csv_row["resolution"])
            writer.writerow(csv_row)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Stage 1D.B bounded-output, noise, and bridge artifacts."
    )
    parser.add_argument("--gi-dirs", nargs="*", default=list(DEFAULT_GI_DIRS))
    parser.add_argument("--noise-dir", default=DEFAULT_NOISE_DIR)
    parser.add_argument("--bridge-dir", default=DEFAULT_BRIDGE_DIR)
    parser.add_argument(
        "--outdir",
        default=str(get_artifacts_dir() / "CCD_Synthetic" / "stage1d_b_evaluation"),
    )
    return parser


def run_evaluation(args: argparse.Namespace) -> dict[str, object]:
    outdir = ensure_dir(Path(args.outdir))
    rows: list[dict[str, object]] = []
    comparisons: dict[str, object] = {
        "contracted_vs_raw": [],
        "noise_vs_source": [],
        "bridge_vs_normalized_source": [],
    }

    for rel in args.gi_dirs:
        gi_dir = PROJECT_ROOT / rel
        gi_rows, gi_comparison = _rows_for_gi_dataset(gi_dir)
        rows.extend(gi_rows)
        comparisons["contracted_vs_raw"].append(gi_comparison)

    noise_row, noise_comparison = _row_for_noise_dataset(PROJECT_ROOT / args.noise_dir)
    rows.append(noise_row)
    comparisons["noise_vs_source"].append(noise_comparison)

    bridge_rows, bridge_comparison = _rows_for_bridge_dataset(PROJECT_ROOT / args.bridge_dir)
    rows.extend(bridge_rows)
    comparisons["bridge_vs_normalized_source"].append(bridge_comparison)

    payload = {
        "evaluation_kind": "stage1d_b_bounded_output_evaluation",
        "rows": rows,
        "comparisons": comparisons,
        "notes": [
            "Rows are organized by value role so raw, contracted, noise, and bridge-active arrays can be compared under one audit contract.",
            "Contracted arrays are protocol-hardened companions, not thesis-grade physical proof.",
            "Bridge rows quantify amplification risk; they do not license scientific-mode production claims.",
        ],
    }
    json_path = save_json(payload, outdir / "bounded_output_summary.json")
    csv_path = _write_csv(rows, outdir / "bounded_output_summary.csv")
    return {
        "payload": payload,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


def main() -> int:
    args = build_parser().parse_args()
    result = run_evaluation(args)
    print(json.dumps(result["payload"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
