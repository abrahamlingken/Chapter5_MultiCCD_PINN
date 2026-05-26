"""Compare Chapter 5 PINN dataset arrays against an independent reference."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Observation.value_contracts import compute_pairwise_change_stats  # noqa: E402
    from Current.Utils.error_metrics import (  # noqa: E402
        relative_error_statistics,
        safe_relative_l2,
    )
    from Current.Utils.io_formats import (  # noqa: E402
        STAGE1C_OBSERVATION_FIELDS,
        load_json,
        load_ray_table_npz,
        save_json,
    )
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Observation.value_contracts import compute_pairwise_change_stats  # noqa: E402
    from Current.Utils.error_metrics import (  # noqa: E402
        relative_error_statistics,
        safe_relative_l2,
    )
    from Current.Utils.io_formats import (  # noqa: E402
        STAGE1C_OBSERVATION_FIELDS,
        load_json,
        load_ray_table_npz,
        save_json,
    )


def _path_relative_to_project(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _load_array(path_like) -> np.ndarray:
    return np.asarray(np.load(Path(path_like)), dtype=np.float64).reshape(-1)


def _ray_field_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.dtype.kind in {"U", "S", "O"} or b.dtype.kind in {"U", "S", "O"}:
        return np.array_equal(a, b)
    return np.allclose(a, b, atol=1.0e-12, rtol=0.0)


def _assert_same_ray_table(dataset_ray_table: dict[str, np.ndarray], reference_ray_table: dict[str, np.ndarray]) -> None:
    for field in STAGE1C_OBSERVATION_FIELDS:
        if field not in dataset_ray_table or field not in reference_ray_table:
            raise KeyError(f"Missing required field '{field}' in one of the ray tables.")
        left = np.asarray(dataset_ray_table[field])
        right = np.asarray(reference_ray_table[field])
        if left.shape != right.shape:
            raise ValueError(f"Ray-table shape mismatch for field '{field}': {left.shape} vs {right.shape}")
        if not _ray_field_equal(left, right):
            raise ValueError(f"Ray-table value mismatch for field '{field}'.")
def _pearson_corr(left: np.ndarray, right: np.ndarray, *, atol: float = 1.0e-12) -> float | None:
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    if left.size != right.size:
        raise ValueError("pearson_corr inputs must have the same length.")
    left_centered = left - np.mean(left)
    right_centered = right - np.mean(right)
    left_norm = float(np.linalg.norm(left_centered))
    right_norm = float(np.linalg.norm(right_centered))
    if left_norm <= float(atol) or right_norm <= float(atol):
        return None
    return float(np.dot(left_centered, right_centered) / (left_norm * right_norm))


def _subset_summary(
    predicted: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
) -> dict[str, object]:
    pred = predicted[mask]
    ref = reference[mask]
    signed_diff = pred - ref
    abs_diff = np.abs(signed_diff)
    number_of_rays = int(pred.size)
    negative_count = int(np.count_nonzero(pred < 0.0))
    above_one_count = int(np.count_nonzero(pred > 1.0))
    summary = {
        "number_of_rays": number_of_rays,
        "mean_abs_diff": float(np.mean(abs_diff)),
        "max_abs_diff": float(np.max(abs_diff)),
        "rmse": float(np.sqrt(np.mean(np.square(signed_diff)))),
        "mean_signed_diff": float(np.mean(signed_diff)),
        "negative_prediction_count": negative_count,
        "negative_prediction_fraction": float(negative_count / max(1, number_of_rays)),
        "count_above_1": above_one_count,
        "fraction_above_1": float(above_one_count / max(1, number_of_rays)),
    }
    summary.update(relative_error_statistics(pred, ref))
    return summary


def _group_summary(
    *,
    predicted: np.ndarray,
    reference: np.ndarray,
    labels: np.ndarray | None,
    label_name: str,
) -> list[dict[str, object]] | None:
    if labels is None:
        return None
    labels = np.asarray(labels).reshape(-1)
    if labels.size != predicted.size:
        raise ValueError(f"{label_name} length must match array length.")
    rows: list[dict[str, object]] = []
    for label in np.unique(labels):
        mask = labels == label
        row = _subset_summary(predicted, reference, mask)
        row[label_name] = int(label) if np.asarray(label).dtype.kind in {"i", "u"} else str(label)
        rows.append(row)
    return rows


def _path_length_binned_summary(
    predicted: np.ndarray,
    reference: np.ndarray,
    path_length: np.ndarray,
    *,
    num_bins: int = 5,
) -> list[dict[str, object]]:
    path_length = np.asarray(path_length, dtype=np.float64).reshape(-1)
    quantiles = np.linspace(0.0, 1.0, num_bins + 1)
    edges = np.quantile(path_length, quantiles)
    rows: list[dict[str, object]] = []
    for idx in range(num_bins):
        lower = float(edges[idx])
        upper = float(edges[idx + 1])
        if idx == num_bins - 1:
            mask = (path_length >= lower) & (path_length <= upper)
        else:
            mask = (path_length >= lower) & (path_length < upper)
        if not np.any(mask):
            continue
        row = _subset_summary(predicted, reference, mask)
        row.update(
            {
                "bin_index": idx,
                "bin_lower": lower,
                "bin_upper": upper,
                "binning_method": "path_length_quantile",
                "path_length_mean": float(np.mean(path_length[mask])),
            }
        )
        rows.append(row)
    return rows


def _comparison_summary(
    *,
    comparison_kind: str,
    predicted: np.ndarray,
    reference: np.ndarray,
    dataset_metadata: dict[str, object],
    reference_metadata: dict[str, object],
    active_array: np.ndarray,
    raw_array: np.ndarray,
    path_length: np.ndarray,
    camera_id: np.ndarray | None,
    surface_id: np.ndarray | None,
    per_ray_csv_path: Path,
) -> dict[str, object]:
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    active_array = np.asarray(active_array, dtype=np.float64).reshape(-1)
    raw_array = np.asarray(raw_array, dtype=np.float64).reshape(-1)
    path_length = np.asarray(path_length, dtype=np.float64).reshape(-1)
    if not (predicted.shape == reference.shape == active_array.shape == raw_array.shape == path_length.shape):
        raise ValueError("Predicted, reference, active, raw, and path_length arrays must match.")

    diff = predicted - reference
    abs_diff = np.abs(diff)
    negative_count = int(np.count_nonzero(predicted < 0.0))
    above_one_count = int(np.count_nonzero(predicted > 1.0))
    size = max(1, int(predicted.size))
    active_vs_raw = compute_pairwise_change_stats(active_array, raw_array)
    active_array_role = dataset_metadata.get(
        "active_array_role",
        dataset_metadata.get(
            "source_intensity_array",
            dataset_metadata.get("selected_normalized_source_array", "unknown"),
        ),
    )

    summary = {
        "comparison_kind": comparison_kind,
        "dataset_dir": dataset_metadata["dataset_dir"],
        "reference_dir": reference_metadata["reference_dir"],
        "case_name": dataset_metadata["case_name"],
        "preset_name": dataset_metadata["preset_name"],
        "number_of_rays": int(predicted.size),
        "active_array_role": active_array_role,
        "source_intensity_array": dataset_metadata["source_intensity_array"],
        "reference_name": reference_metadata["reference_name"],
        "reference_type": reference_metadata["reference_type"],
        "radiance_mode": dataset_metadata["radiance_mode"],
        "max_abs_diff": float(np.max(abs_diff)),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "rmse": float(np.sqrt(np.mean(np.square(diff)))),
        "mean_signed_diff": float(np.mean(diff)),
        "std_signed_diff": float(np.std(diff)),
        "median_abs_diff": float(np.median(abs_diff)),
        "q90_abs_diff": float(np.quantile(abs_diff, 0.90)),
        "q95_abs_diff": float(np.quantile(abs_diff, 0.95)),
        "q99_abs_diff": float(np.quantile(abs_diff, 0.99)),
        "relative_l2": safe_relative_l2(diff, reference),
        "pearson_corr": _pearson_corr(predicted, reference),
        "reference_norm_l2": float(np.linalg.norm(reference)),
        "prediction_norm_l2": float(np.linalg.norm(predicted)),
        "negative_prediction_count": negative_count,
        "negative_prediction_fraction": float(negative_count / size),
        "count_above_1": above_one_count,
        "fraction_above_1": float(above_one_count / size),
        "mean_abs_diff_between_active_and_raw": active_vs_raw["mean_abs_diff"],
        "max_abs_diff_between_active_and_raw": active_vs_raw["max_abs_diff"],
        "relative_l2_between_active_and_raw": active_vs_raw["relative_l2"],
        "fraction_changed_between_active_and_raw": active_vs_raw["fraction_changed"],
        "number_of_modified_points_between_active_and_raw": active_vs_raw["number_of_changed_points"],
        "by_surface_summary": _group_summary(
            predicted=predicted,
            reference=reference,
            labels=surface_id,
            label_name="surface_id",
        ),
        "by_camera_summary": _group_summary(
            predicted=predicted,
            reference=reference,
            labels=camera_id,
            label_name="camera_id",
        ),
        "path_length_binned_summary": _path_length_binned_summary(
            predicted,
            reference,
            path_length,
        ),
        "path_length_path": reference_metadata.get("path_length_path"),
        "per_ray_csv_path": _path_relative_to_project(per_ray_csv_path),
        "notes": [
            (
                "This summary is about forward-model raw accuracy against the independent reference."
                if comparison_kind == "raw_vs_ref"
                else "This summary is about current working-dataset behavior against the independent reference."
            ),
            "Raw-vs-ref and active-vs-ref are intentionally kept separate in Stage 2A / 2A.R.",
        ],
    }
    summary.update(relative_error_statistics(predicted, reference))
    return summary


def _write_per_ray_csv(
    *,
    csv_path: Path,
    comparison_kind: str,
    ray_table: dict[str, np.ndarray],
    path_length: np.ndarray,
    i_ref: np.ndarray,
    i_pred: np.ndarray,
    i_raw: np.ndarray,
    i_active: np.ndarray,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "index",
                "camera_id",
                "pixel_id",
                "ray_id",
                "surface_id",
                "rb_x",
                "rb_y",
                "rb_z",
                "dir_x",
                "dir_y",
                "dir_z",
                "theta",
                "phi",
                "path_length",
                "I_ref",
                "I_pred",
                "I_raw",
                "I_active",
                "signed_diff",
                "abs_diff",
                "comparison_kind",
            ],
        )
        writer.writeheader()
        surface_id = ray_table.get("surface_id")
        for idx in range(int(i_ref.size)):
            signed_diff = float(i_pred[idx] - i_ref[idx])
            writer.writerow(
                {
                    "index": idx,
                    "camera_id": int(ray_table["camera_id"][idx]),
                    "pixel_id": int(ray_table["pixel_id"][idx]),
                    "ray_id": int(ray_table["ray_id"][idx]),
                    "surface_id": (
                        int(surface_id[idx]) if surface_id is not None else ""
                    ),
                    "rb_x": float(ray_table["rb_x"][idx]),
                    "rb_y": float(ray_table["rb_y"][idx]),
                    "rb_z": float(ray_table["rb_z"][idx]),
                    "dir_x": float(ray_table["dir_x"][idx]),
                    "dir_y": float(ray_table["dir_y"][idx]),
                    "dir_z": float(ray_table["dir_z"][idx]),
                    "theta": float(ray_table["theta"][idx]),
                    "phi": float(ray_table["phi"][idx]),
                    "path_length": float(path_length[idx]),
                    "I_ref": float(i_ref[idx]),
                    "I_pred": float(i_pred[idx]),
                    "I_raw": float(i_raw[idx]),
                    "I_active": float(i_active[idx]),
                    "signed_diff": signed_diff,
                    "abs_diff": abs(signed_diff),
                    "comparison_kind": comparison_kind,
                }
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Chapter 5 dataset arrays against an independent forward reference "
            "while keeping raw-vs-ref and active-vs-ref explicitly separate."
        )
    )
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--outdir", default=None)
    return parser


def compare_dataset_vs_reference(args: argparse.Namespace) -> dict[str, object]:
    dataset_dir = Path(args.dataset_dir)
    reference_dir = Path(args.reference_dir)
    outdir = Path(args.outdir) if args.outdir is not None else reference_dir
    outdir.mkdir(parents=True, exist_ok=True)

    dataset_metadata = load_json(dataset_dir / "metadata.json")
    reference_metadata = load_json(reference_dir / "reference_metadata.json")
    dataset_ray_table = load_ray_table_npz(dataset_dir / "ray_table.npz")
    reference_ray_table = load_ray_table_npz(reference_dir / "ray_table.npz")
    _assert_same_ray_table(dataset_ray_table, reference_ray_table)

    i_ref = _load_array(reference_dir / "I_ref.npy")
    i_exa_raw = _load_array(dataset_dir / "I_exa_raw.npy")
    i_exa_active = _load_array(dataset_dir / "I_exa.npy")
    path_length_path = reference_dir / "path_length.npy"
    path_length = _load_array(path_length_path)
    if not (i_ref.size == i_exa_raw.size == i_exa_active.size == path_length.size):
        raise ValueError("I_ref, I_exa_raw, I_exa, and path_length must have matching lengths.")

    raw_csv_path = outdir / "per_ray_comparison_raw_vs_ref.csv"
    active_csv_path = outdir / "per_ray_comparison_active_vs_ref.csv"
    _write_per_ray_csv(
        csv_path=raw_csv_path,
        comparison_kind="raw_vs_ref",
        ray_table=dataset_ray_table,
        path_length=path_length,
        i_ref=i_ref,
        i_pred=i_exa_raw,
        i_raw=i_exa_raw,
        i_active=i_exa_active,
    )
    _write_per_ray_csv(
        csv_path=active_csv_path,
        comparison_kind="active_vs_ref",
        ray_table=dataset_ray_table,
        path_length=path_length,
        i_ref=i_ref,
        i_pred=i_exa_active,
        i_raw=i_exa_raw,
        i_active=i_exa_active,
    )

    raw_summary = _comparison_summary(
        comparison_kind="raw_vs_ref",
        predicted=i_exa_raw,
        reference=i_ref,
        dataset_metadata=dataset_metadata,
        reference_metadata=reference_metadata,
        active_array=i_exa_active,
        raw_array=i_exa_raw,
        path_length=path_length,
        camera_id=dataset_ray_table.get("camera_id"),
        surface_id=dataset_ray_table.get("surface_id"),
        per_ray_csv_path=raw_csv_path,
    )
    active_summary = _comparison_summary(
        comparison_kind="active_vs_ref",
        predicted=i_exa_active,
        reference=i_ref,
        dataset_metadata=dataset_metadata,
        reference_metadata=reference_metadata,
        active_array=i_exa_active,
        raw_array=i_exa_raw,
        path_length=path_length,
        camera_id=dataset_ray_table.get("camera_id"),
        surface_id=dataset_ray_table.get("surface_id"),
        per_ray_csv_path=active_csv_path,
    )

    save_json(raw_summary, outdir / "comparison_summary_raw_vs_ref.json")
    save_json(active_summary, outdir / "comparison_summary_active_vs_ref.json")
    return {
        "raw_vs_ref": raw_summary,
        "active_vs_ref": active_summary,
    }


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    compare_dataset_vs_reference(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
