"""Stage 2A.F forward mismatch diagnosis for Chapter 5 observation datasets.

This stage stays diagnosis-only. It reuses the existing Stage 2A / 2A.R
forward-reference artifacts and audits why ``I_exa_raw`` still differs
materially from the independent pure-absorption reference ``I_ref``.
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Configs.reference_benchmarks import get_reference_benchmark  # noqa: E402
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.Evaluation.generate_ccd_synthetic_dataset import _load_model  # noqa: E402
    from Current.Observation.value_contracts import (  # noqa: E402
        compute_array_stats,
        compute_pairwise_change_stats,
    )
    from Current.Solvers.Reference.pure_absorption_reference import (  # noqa: E402
        build_reference_from_ray_table,
    )
    from Current.Utils.infer_intensity_points import infer_intensity_points  # noqa: E402
    from Current.Utils.io_formats import load_json, load_ray_table_npz, save_json  # noqa: E402
    from Current.Utils.path_length_geometry import backward_path_length_unit_cube  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Configs.reference_benchmarks import get_reference_benchmark  # noqa: E402
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.Evaluation.generate_ccd_synthetic_dataset import _load_model  # noqa: E402
    from Current.Observation.value_contracts import (  # noqa: E402
        compute_array_stats,
        compute_pairwise_change_stats,
    )
    from Current.Solvers.Reference.pure_absorption_reference import (  # noqa: E402
        build_reference_from_ray_table,
    )
    from Current.Utils.infer_intensity_points import infer_intensity_points  # noqa: E402
    from Current.Utils.io_formats import load_json, load_ray_table_npz, save_json  # noqa: E402
    from Current.Utils.path_length_geometry import backward_path_length_unit_cube  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402


DEFAULT_CASE_NAME = "TH_A_PureAbsorption"
DEFAULT_PRESETS = [
    "GI_LOW_INFO_4CAM_16x16",
    "GI_MID_INFO_8CAM_24x24",
    "GI_HIGH_INFO_12CAM_32x32",
]
DEFAULT_REFERENCE_NAME = "REF_PURE_ABS_UNIT_CUBE_CONSTANT"
NEAR_TANGENT_THRESHOLD = 0.10
SDOTN_BINS = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.001], dtype=np.float64)
THETA_BINS = np.linspace(0.0, math.pi, 7)
PHI_BINS = np.linspace(0.0, 2.0 * math.pi, 9)


def _path_relative_to_project(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _load_array(path_like) -> np.ndarray:
    return np.asarray(np.load(Path(path_like)), dtype=np.float64).reshape(-1)


def _normalize_vectors(vectors_xyz: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors_xyz, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError("vectors_xyz must have shape [N, 3].")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 1.0e-14):
        raise ValueError("Encountered a near-zero vector while normalizing.")
    return vectors / norms


def direction_from_theta_phi(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    theta = np.asarray(theta, dtype=np.float64).reshape(-1)
    phi = np.asarray(phi, dtype=np.float64).reshape(-1)
    if theta.shape != phi.shape:
        raise ValueError("theta and phi must have the same shape.")
    sin_theta = np.sin(theta)
    return np.column_stack(
        [
            sin_theta * np.cos(phi),
            sin_theta * np.sin(phi),
            np.cos(theta),
        ]
    )


def theta_phi_from_direction(directions_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    directions = _normalize_vectors(directions_xyz)
    theta = np.arccos(np.clip(directions[:, 2], -1.0, 1.0))
    phi = np.mod(np.arctan2(directions[:, 1], directions[:, 0]), 2.0 * math.pi)
    return theta, phi


def describe_surface_from_normal(normal_xyz: np.ndarray) -> list[str]:
    normals = _normalize_vectors(normal_xyz)
    names: list[str] = []
    for nx, ny, nz in normals:
        if np.allclose([nx, ny, nz], [1.0, 0.0, 0.0], atol=1.0e-8):
            names.append("x_plus")
        elif np.allclose([nx, ny, nz], [-1.0, 0.0, 0.0], atol=1.0e-8):
            names.append("x_minus")
        elif np.allclose([nx, ny, nz], [0.0, 1.0, 0.0], atol=1.0e-8):
            names.append("y_plus")
        elif np.allclose([nx, ny, nz], [0.0, -1.0, 0.0], atol=1.0e-8):
            names.append("y_minus")
        elif np.allclose([nx, ny, nz], [0.0, 0.0, 1.0], atol=1.0e-8):
            names.append("z_plus")
        elif np.allclose([nx, ny, nz], [0.0, 0.0, -1.0], atol=1.0e-8):
            names.append("z_minus")
        else:
            names.append("unknown")
    return names


def _safe_relative_l2(delta: np.ndarray, reference: np.ndarray, *, atol: float = 1.0e-12) -> float | None:
    reference_norm = float(np.linalg.norm(reference))
    delta_norm = float(np.linalg.norm(delta))
    if reference_norm > float(atol):
        return float(delta_norm / reference_norm)
    if delta_norm <= float(atol):
        return 0.0
    return None


def fit_zero_intercept_model(reference: np.ndarray, raw: np.ndarray) -> dict[str, float | None]:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    target = np.asarray(raw, dtype=np.float64).reshape(-1)
    denom = float(np.dot(ref, ref))
    if denom <= 1.0e-14:
        raise ValueError("reference norm is too small for zero-intercept fit.")
    a0 = float(np.dot(ref, target) / denom)
    predicted = a0 * ref
    diff = predicted - target
    return {
        "a0": a0,
        "rmse": float(np.sqrt(np.mean(np.square(diff)))),
        "mean_abs_diff": float(np.mean(np.abs(diff))),
        "relative_l2": _safe_relative_l2(diff, target),
    }


def fit_affine_model(reference: np.ndarray, raw: np.ndarray) -> dict[str, float | None]:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    target = np.asarray(raw, dtype=np.float64).reshape(-1)
    design = np.column_stack([ref, np.ones_like(ref)])
    slope, intercept = np.linalg.lstsq(design, target, rcond=None)[0]
    predicted = slope * ref + intercept
    diff = predicted - target
    return {
        "a": float(slope),
        "b": float(intercept),
        "rmse": float(np.sqrt(np.mean(np.square(diff)))),
        "mean_abs_diff": float(np.mean(np.abs(diff))),
        "relative_l2": _safe_relative_l2(diff, target),
    }


def fit_path_response_model(
    path_length: np.ndarray,
    raw: np.ndarray,
    *,
    kappa_grid: np.ndarray | None = None,
) -> dict[str, float | None]:
    path = np.asarray(path_length, dtype=np.float64).reshape(-1)
    target = np.asarray(raw, dtype=np.float64).reshape(-1)
    if kappa_grid is None:
        kappa_grid = np.linspace(0.25, 15.0, 600, dtype=np.float64)
    best: dict[str, float | None] | None = None
    for kappa_eff in kappa_grid:
        response = 1.0 - np.exp(-float(kappa_eff) * path)
        design = np.column_stack([response, np.ones_like(response)])
        amplitude, offset = np.linalg.lstsq(design, target, rcond=None)[0]
        predicted = amplitude * response + offset
        diff = predicted - target
        candidate = {
            "A": float(amplitude),
            "B": float(offset),
            "kappa_eff": float(kappa_eff),
            "rmse": float(np.sqrt(np.mean(np.square(diff)))),
            "mean_abs_diff": float(np.mean(np.abs(diff))),
            "relative_l2": _safe_relative_l2(diff, target),
        }
        if best is None or float(candidate["rmse"]) < float(best["rmse"]):
            best = candidate
    assert best is not None
    return best


def _quantile_edges(values: np.ndarray, num_bins: int) -> np.ndarray:
    quantiles = np.linspace(0.0, 1.0, num_bins + 1)
    edges = np.quantile(values, quantiles)
    edges[0] = min(edges[0], float(np.min(values)))
    edges[-1] = max(edges[-1], float(np.max(values)))
    for idx in range(1, edges.size):
        if edges[idx] <= edges[idx - 1]:
            edges[idx] = edges[idx - 1] + 1.0e-12
    return edges


def _bucket_indices(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    raw_idx = np.digitize(values, edges[1:-1], right=False)
    return np.asarray(raw_idx, dtype=np.int64)


def _group_error_summary(
    labels: np.ndarray,
    raw_values: np.ndarray,
    reference_values: np.ndarray,
    *,
    label_name: str,
) -> list[dict[str, object]]:
    labels = np.asarray(labels)
    raw = np.asarray(raw_values, dtype=np.float64).reshape(-1)
    ref = np.asarray(reference_values, dtype=np.float64).reshape(-1)
    diff = raw - ref
    abs_diff = np.abs(diff)
    rows: list[dict[str, object]] = []
    for label in np.unique(labels):
        mask = labels == label
        count = int(np.count_nonzero(mask))
        group_raw = raw[mask]
        group_diff = diff[mask]
        group_abs_diff = abs_diff[mask]
        row = {
            label_name: int(label) if np.asarray(label).dtype.kind in {"i", "u"} else str(label),
            "number_of_rays": count,
            "mean_abs_diff": float(np.mean(group_abs_diff)),
            "max_abs_diff": float(np.max(group_abs_diff)),
            "rmse": float(np.sqrt(np.mean(np.square(group_diff)))),
            "mean_signed_diff": float(np.mean(group_diff)),
            "negative_prediction_count": int(np.count_nonzero(group_raw < 0.0)),
            "count_above_1": int(np.count_nonzero(group_raw > 1.0)),
            "fraction_above_1": float(np.count_nonzero(group_raw > 1.0) / max(1, count)),
        }
        rows.append(row)
    return rows


def _save_rows_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_reference_comparison_inputs(
    *,
    case_name: str,
    preset_name: str,
    reference_name: str,
) -> dict[str, object]:
    reference_dir = (
        get_artifacts_dir()
        / "Forward_Reference"
        / case_name
        / preset_name
        / reference_name
    )
    if not reference_dir.exists():
        raise FileNotFoundError(f"Missing reference directory: {reference_dir}")

    raw_summary = load_json(reference_dir / "comparison_summary_raw_vs_ref.json")
    active_summary = load_json(reference_dir / "comparison_summary_active_vs_ref.json")
    dataset_dir = PROJECT_ROOT / raw_summary["dataset_dir"]
    dataset_metadata = load_json(dataset_dir / "metadata.json")
    reference_metadata = load_json(reference_dir / "reference_metadata.json")
    ray_table = load_ray_table_npz(reference_dir / "ray_table.npz")

    return {
        "preset_name": preset_name,
        "case_name": case_name,
        "reference_dir": reference_dir,
        "dataset_dir": dataset_dir,
        "dataset_metadata": dataset_metadata,
        "reference_metadata": reference_metadata,
        "comparison_raw": raw_summary,
        "comparison_active": active_summary,
        "ray_table": ray_table,
        "i_ref": _load_array(reference_dir / "I_ref.npy"),
        "path_length": _load_array(reference_dir / "path_length.npy"),
        "i_raw": _load_array(dataset_dir / "I_exa_raw.npy"),
        "i_active": _load_array(dataset_dir / "I_exa.npy"),
    }


def build_augmented_diagnostics(inputs: dict[str, object]) -> tuple[list[dict[str, object]], dict[str, object], dict[str, np.ndarray]]:
    ray_table = inputs["ray_table"]
    i_ref = np.asarray(inputs["i_ref"], dtype=np.float64).reshape(-1)
    i_raw = np.asarray(inputs["i_raw"], dtype=np.float64).reshape(-1)
    i_active = np.asarray(inputs["i_active"], dtype=np.float64).reshape(-1)
    saved_path_length = np.asarray(inputs["path_length"], dtype=np.float64).reshape(-1)

    points_xyz = np.column_stack([ray_table["rb_x"], ray_table["rb_y"], ray_table["rb_z"]]).astype(np.float64)
    directions_xyz = np.column_stack([ray_table["dir_x"], ray_table["dir_y"], ray_table["dir_z"]]).astype(np.float64)
    normals_xyz = np.column_stack([ray_table["normal_x"], ray_table["normal_y"], ray_table["normal_z"]]).astype(np.float64)
    directions_unit = _normalize_vectors(directions_xyz)
    normals_unit = _normalize_vectors(normals_xyz)
    direction_norm = np.linalg.norm(directions_xyz, axis=1)
    normal_norm = np.linalg.norm(normals_xyz, axis=1)
    s_dot_n = np.sum(directions_unit * normals_unit, axis=1)
    outgoing_ok = s_dot_n > 1.0e-12
    near_tangent = s_dot_n <= NEAR_TANGENT_THRESHOLD
    recomputed_path_length = backward_path_length_unit_cube(points_xyz, directions_unit)
    path_length_abs_diff = np.abs(saved_path_length - recomputed_path_length)

    theta = np.asarray(ray_table["theta"], dtype=np.float64).reshape(-1)
    phi = np.asarray(ray_table["phi"], dtype=np.float64).reshape(-1)
    direction_from_angles = _normalize_vectors(direction_from_theta_phi(theta, phi))
    theta_phi_direction_l2_diff = np.linalg.norm(direction_from_angles - directions_unit, axis=1)
    theta_reconstructed, phi_reconstructed = theta_phi_from_direction(directions_unit)
    theta_abs_diff = np.abs(theta - theta_reconstructed)
    phi_abs_diff = np.abs(phi - phi_reconstructed)
    surface_names = describe_surface_from_normal(normals_unit)

    raw_signed_diff = i_raw - i_ref
    raw_abs_diff = np.abs(raw_signed_diff)
    active_signed_diff = i_active - i_ref
    active_abs_diff = np.abs(active_signed_diff)

    rows: list[dict[str, object]] = []
    for idx in range(i_ref.size):
        rows.append(
            {
                "index": idx,
                "camera_id": int(ray_table["camera_id"][idx]),
                "pixel_id": int(ray_table["pixel_id"][idx]),
                "ray_id": int(ray_table["ray_id"][idx]),
                "surface_id": int(ray_table["surface_id"][idx]),
                "surface_name": surface_names[idx],
                "rb_x": float(points_xyz[idx, 0]),
                "rb_y": float(points_xyz[idx, 1]),
                "rb_z": float(points_xyz[idx, 2]),
                "dir_x": float(directions_unit[idx, 0]),
                "dir_y": float(directions_unit[idx, 1]),
                "dir_z": float(directions_unit[idx, 2]),
                "normal_x": float(normals_unit[idx, 0]),
                "normal_y": float(normals_unit[idx, 1]),
                "normal_z": float(normals_unit[idx, 2]),
                "dir_norm": float(direction_norm[idx]),
                "normal_norm": float(normal_norm[idx]),
                "theta": float(theta[idx]),
                "phi": float(phi[idx]),
                "theta_reconstructed": float(theta_reconstructed[idx]),
                "phi_reconstructed": float(phi_reconstructed[idx]),
                "theta_abs_diff": float(theta_abs_diff[idx]),
                "phi_abs_diff": float(phi_abs_diff[idx]),
                "theta_phi_direction_l2_diff": float(theta_phi_direction_l2_diff[idx]),
                "s_dot_n": float(s_dot_n[idx]),
                "outgoing_ok": bool(outgoing_ok[idx]),
                "near_tangent": bool(near_tangent[idx]),
                "path_length": float(saved_path_length[idx]),
                "path_length_recomputed": float(recomputed_path_length[idx]),
                "path_length_abs_diff": float(path_length_abs_diff[idx]),
                "I_ref": float(i_ref[idx]),
                "I_raw": float(i_raw[idx]),
                "I_active": float(i_active[idx]),
                "raw_signed_diff_vs_ref": float(raw_signed_diff[idx]),
                "raw_abs_diff_vs_ref": float(raw_abs_diff[idx]),
                "active_signed_diff_vs_ref": float(active_signed_diff[idx]),
                "active_abs_diff_vs_ref": float(active_abs_diff[idx]),
                "raw_above_1": bool(i_raw[idx] > 1.0),
                "active_above_1": bool(i_active[idx] > 1.0),
            }
        )

    geometry_summary = {
        "preset_name": inputs["preset_name"],
        "case_name": inputs["case_name"],
        "number_of_rays": int(i_ref.size),
        "surface_counts": {
            surface_name: int(sum(1 for item in surface_names if item == surface_name))
            for surface_name in sorted(set(surface_names))
        },
        "s_dot_n_min": float(np.min(s_dot_n)),
        "s_dot_n_max": float(np.max(s_dot_n)),
        "s_dot_n_mean": float(np.mean(s_dot_n)),
        "outgoing_pass_count": int(np.count_nonzero(outgoing_ok)),
        "outgoing_pass_fraction": float(np.mean(outgoing_ok)),
        "near_tangent_threshold": float(NEAR_TANGENT_THRESHOLD),
        "near_tangent_count": int(np.count_nonzero(near_tangent)),
        "near_tangent_fraction": float(np.mean(near_tangent)),
        "direction_norm_min": float(np.min(direction_norm)),
        "direction_norm_max": float(np.max(direction_norm)),
        "normal_norm_min": float(np.min(normal_norm)),
        "normal_norm_max": float(np.max(normal_norm)),
        "path_length_max_abs_diff": float(np.max(path_length_abs_diff)),
        "path_length_mean_abs_diff": float(np.mean(path_length_abs_diff)),
        "theta_phi_direction_mismatch_count": int(np.count_nonzero(theta_phi_direction_l2_diff > 1.0e-8)),
        "theta_phi_direction_mismatch_fraction": float(np.mean(theta_phi_direction_l2_diff > 1.0e-8)),
        "theta_phi_direction_max_l2_diff": float(np.max(theta_phi_direction_l2_diff)),
        "theta_abs_diff_max": float(np.max(theta_abs_diff)),
        "phi_abs_diff_max": float(np.max(phi_abs_diff)),
        "notes": [
            "Geometry audit uses the existing ray_table plus saved path_length.npy.",
            "This audit remains diagnosis-only and does not alter I_exa semantics.",
        ],
    }

    aux_arrays = {
        "surface_name": np.asarray(surface_names, dtype=object),
        "surface_id": np.asarray(ray_table["surface_id"]),
        "camera_id": np.asarray(ray_table["camera_id"]),
        "s_dot_n": s_dot_n,
        "near_tangent": near_tangent,
        "path_length": saved_path_length,
        "theta": theta,
        "phi": phi,
        "raw_abs_diff_vs_ref": raw_abs_diff,
        "raw_signed_diff_vs_ref": raw_signed_diff,
        "i_raw": i_raw,
        "i_ref": i_ref,
    }
    return rows, geometry_summary, aux_arrays


def build_scale_audit_summary(
    *,
    preset_name: str,
    path_length: np.ndarray,
    i_ref: np.ndarray,
    i_raw: np.ndarray,
    nominal_kappa: float,
) -> dict[str, object]:
    baseline_diff = i_raw - i_ref
    baseline = {
        "mean_abs_diff": float(np.mean(np.abs(baseline_diff))),
        "rmse": float(np.sqrt(np.mean(np.square(baseline_diff)))),
        "relative_l2": _safe_relative_l2(baseline_diff, i_ref),
    }
    affine = fit_affine_model(i_ref, i_raw)
    scale_only = fit_zero_intercept_model(i_ref, i_raw)
    path_model = fit_path_response_model(path_length, i_raw)
    path_model["kappa_eff_over_nominal"] = (
        None if nominal_kappa == 0.0 else float(path_model["kappa_eff"]) / float(nominal_kappa)
    )
    return {
        "preset_name": preset_name,
        "nominal_kappa": float(nominal_kappa),
        "baseline_identity": baseline,
        "affine_fit": affine,
        "scale_only_fit": scale_only,
        "path_response_fit": path_model,
        "notes": [
            "Scale audit is fit against I_raw, not the contracted active array.",
            "A strong affine improvement over the identity line indicates possible offset-like normalization or source-scale mismatch.",
        ],
    }


def build_clustering_summary(
    *,
    preset_name: str,
    aux_arrays: dict[str, np.ndarray],
) -> dict[str, object]:
    i_raw = aux_arrays["i_raw"]
    i_ref = aux_arrays["i_ref"]
    path_length = aux_arrays["path_length"]
    s_dot_n = aux_arrays["s_dot_n"]
    theta = aux_arrays["theta"]
    phi = aux_arrays["phi"]

    path_edges = _quantile_edges(path_length, num_bins=5)
    path_idx = _bucket_indices(path_length, path_edges)
    sdotn_idx = _bucket_indices(s_dot_n, SDOTN_BINS)
    theta_idx = _bucket_indices(theta, THETA_BINS)
    phi_idx = _bucket_indices(phi, PHI_BINS)

    path_rows = _group_error_summary(path_idx, i_raw, i_ref, label_name="path_length_bin")
    for row in path_rows:
        idx = int(row["path_length_bin"])
        row["bin_lower"] = float(path_edges[idx])
        row["bin_upper"] = float(path_edges[idx + 1])

    sdotn_rows = _group_error_summary(sdotn_idx, i_raw, i_ref, label_name="s_dot_n_bin")
    for row in sdotn_rows:
        idx = int(row["s_dot_n_bin"])
        row["bin_lower"] = float(SDOTN_BINS[idx])
        row["bin_upper"] = float(SDOTN_BINS[idx + 1])

    theta_rows = _group_error_summary(theta_idx, i_raw, i_ref, label_name="theta_bin")
    for row in theta_rows:
        idx = int(row["theta_bin"])
        row["bin_lower"] = float(THETA_BINS[idx])
        row["bin_upper"] = float(THETA_BINS[idx + 1])

    phi_rows = _group_error_summary(phi_idx, i_raw, i_ref, label_name="phi_bin")
    for row in phi_rows:
        idx = int(row["phi_bin"])
        row["bin_lower"] = float(PHI_BINS[idx])
        row["bin_upper"] = float(PHI_BINS[idx + 1])

    near_tangent_labels = np.where(aux_arrays["near_tangent"], "near_tangent", "non_near_tangent")
    near_tangent_rows = _group_error_summary(
        near_tangent_labels,
        i_raw,
        i_ref,
        label_name="near_tangent_group",
    )
    by_surface = _group_error_summary(aux_arrays["surface_name"], i_raw, i_ref, label_name="surface_name")
    by_camera = _group_error_summary(aux_arrays["camera_id"], i_raw, i_ref, label_name="camera_id")

    def _worst_row(rows: list[dict[str, object]], key: str) -> dict[str, object] | None:
        return max(rows, key=lambda row: float(row[key])) if rows else None

    near_lookup = {row["near_tangent_group"]: row for row in near_tangent_rows}
    return {
        "preset_name": preset_name,
        "by_surface": by_surface,
        "by_camera": by_camera,
        "by_path_length_bin": path_rows,
        "by_s_dot_n_bin": sdotn_rows,
        "by_theta_bin": theta_rows,
        "by_phi_bin": phi_rows,
        "by_near_tangent": near_tangent_rows,
        "highlights": {
            "worst_surface_by_mean_abs_diff": _worst_row(by_surface, "mean_abs_diff"),
            "worst_camera_by_mean_abs_diff": _worst_row(by_camera, "mean_abs_diff"),
            "worst_path_length_bin_by_mean_abs_diff": _worst_row(path_rows, "mean_abs_diff"),
            "worst_s_dot_n_bin_by_mean_abs_diff": _worst_row(sdotn_rows, "mean_abs_diff"),
            "near_tangent_mean_abs_diff": near_lookup.get("near_tangent", {}).get("mean_abs_diff"),
            "non_near_tangent_mean_abs_diff": near_lookup.get("non_near_tangent", {}).get("mean_abs_diff"),
        },
        "notes": [
            "Clustering is computed on raw-vs-reference mismatch only.",
            "Active(contracted) behavior remains separated for interpretation elsewhere.",
        ],
    }


def _microbenchmark_ray_table() -> dict[str, np.ndarray]:
    points = np.array(
        [
            [1.0, 0.5, 0.5],
            [1.0, 0.5, 0.5],
            [0.0, 0.5, 0.5],
            [0.0, 0.5, 0.5],
            [0.5, 1.0, 0.5],
            [0.5, 1.0, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 1.0],
            [0.5, 0.5, 1.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    directions = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.7, 0.2, -0.68],
            [-1.0, 0.0, 0.0],
            [-0.7, -0.2, 0.68],
            [0.0, 1.0, 0.0],
            [0.18, 0.78, -0.60],
            [0.0, -1.0, 0.0],
            [0.18, -0.78, 0.60],
            [0.0, 0.0, 1.0],
            [0.60, -0.10, 0.79],
            [0.0, 0.0, -1.0],
            [-0.60, 0.10, -0.79],
        ],
        dtype=np.float64,
    )
    directions = _normalize_vectors(directions)
    theta, phi = theta_phi_from_direction(directions)
    normals = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    surface_id = np.array([1, 1, 0, 0, 3, 3, 2, 2, 5, 5, 4, 4], dtype=np.int64)
    camera_id = np.repeat(np.arange(6, dtype=np.int64), 2)
    pixel_id = np.arange(points.shape[0], dtype=np.int64)
    ray_id = np.arange(points.shape[0], dtype=np.int64)

    return {
        "camera_id": camera_id,
        "pixel_id": pixel_id,
        "ray_id": ray_id,
        "rb_x": points[:, 0],
        "rb_y": points[:, 1],
        "rb_z": points[:, 2],
        "theta": theta,
        "phi": phi,
        "dir_x": directions[:, 0],
        "dir_y": directions[:, 1],
        "dir_z": directions[:, 2],
        "normal_x": normals[:, 0],
        "normal_y": normals[:, 1],
        "normal_z": normals[:, 2],
        "surface_id": surface_id,
        "wavelength_nm": np.full(points.shape[0], 560.0, dtype=np.float64),
        "preset_name": np.full(points.shape[0], "MICROBENCH_UNIT_CUBE", dtype=object),
        "case_name": np.full(points.shape[0], DEFAULT_CASE_NAME, dtype=object),
    }


def run_microbenchmark(
    *,
    case_name: str,
    reference_name: str,
    source_model_artifact: str | Path,
    source_model_artifact_type: str | None,
    out_root: Path,
) -> dict[str, object]:
    micro_dir = ensure_dir(out_root / "microbenchmark")
    case_config = get_thermal_case(case_name)
    benchmark_config = get_reference_benchmark(reference_name)
    ray_table = _microbenchmark_ray_table()
    reference_result = build_reference_from_ray_table(
        ray_table,
        benchmark_config=benchmark_config,
        case_config=case_config,
        wavelength_nm=float(case_config.wavelength_nm),
        radiance_mode="normalized",
        num_steps=256,
        allow_direction_mismatch=False,
        direction_mismatch_atol=1.0e-8,
    )
    i_ref = np.asarray(reference_result.values, dtype=np.float64).reshape(-1)
    path_length = np.asarray(reference_result.path_length, dtype=np.float64).reshape(-1)

    rows: list[dict[str, object]] = []
    summary = {
        "case_name": case_name,
        "reference_name": reference_name,
        "reference_type": reference_result.reference_type,
        "number_of_rays": int(i_ref.size),
        "source_model_artifact": _path_relative_to_project(PROJECT_ROOT / source_model_artifact),
        "source_model_artifact_type": source_model_artifact_type,
        "pinn_inference_available": False,
        "status": "reference_only",
        "notes": [
            "Microbenchmark uses hand-constructed unit-cube boundary rays.",
            "If PINN inference fails, the output remains reference-only and the reason is recorded.",
        ],
    }
    try:
        model_path = PROJECT_ROOT / source_model_artifact
        device = torch.device("cpu")
        model, model_kind = _load_model(model_path, device)
        coords = np.column_stack(
            [
                ray_table["rb_x"],
                ray_table["rb_y"],
                ray_table["rb_z"],
                ray_table["theta"],
                ray_table["phi"],
            ]
        )
        i_raw = infer_intensity_points(model, coords, device, batch_size=64)
        diff = i_raw - i_ref
        summary.update(
            {
                "pinn_inference_available": True,
                "status": "reference_and_pinn",
                "loaded_model_kind": model_kind,
                "mean_abs_diff": float(np.mean(np.abs(diff))),
                "max_abs_diff": float(np.max(np.abs(diff))),
                "relative_l2": _safe_relative_l2(diff, i_ref),
                "negative_prediction_count": int(np.count_nonzero(i_raw < 0.0)),
                "count_above_1": int(np.count_nonzero(i_raw > 1.0)),
                "I_raw_min": float(np.min(i_raw)),
                "I_raw_max": float(np.max(i_raw)),
                "I_ref_min": float(np.min(i_ref)),
                "I_ref_max": float(np.max(i_ref)),
            }
        )
        for idx in range(i_ref.size):
            rows.append(
                {
                    "ray_id": int(ray_table["ray_id"][idx]),
                    "camera_id": int(ray_table["camera_id"][idx]),
                    "surface_id": int(ray_table["surface_id"][idx]),
                    "path_length": float(path_length[idx]),
                    "theta": float(ray_table["theta"][idx]),
                    "phi": float(ray_table["phi"][idx]),
                    "I_ref": float(i_ref[idx]),
                    "I_raw": float(i_raw[idx]),
                    "signed_diff": float(diff[idx]),
                    "abs_diff": float(abs(diff[idx])),
                }
            )
    except Exception as exc:  # pragma: no cover - handled in real execution
        summary["notes"].append(f"PINN microbenchmark inference unavailable: {type(exc).__name__}: {exc}")

    if not rows:
        for idx in range(i_ref.size):
            rows.append(
                {
                    "ray_id": int(ray_table["ray_id"][idx]),
                    "camera_id": int(ray_table["camera_id"][idx]),
                    "surface_id": int(ray_table["surface_id"][idx]),
                    "path_length": float(path_length[idx]),
                    "theta": float(ray_table["theta"][idx]),
                    "phi": float(ray_table["phi"][idx]),
                    "I_ref": float(i_ref[idx]),
                }
            )

    _save_rows_csv(micro_dir / "microbenchmark_rows.csv", rows)
    save_json(summary, micro_dir / "microbenchmark_summary.json")
    return summary


def run_checkpoint_comparison(
    *,
    case_name: str,
    preset_name: str,
    source_model_artifact: str | Path,
    out_root: Path,
) -> dict[str, object]:
    dataset_dir = get_artifacts_dir() / "CCD_Synthetic" / case_name / preset_name
    ray_table = load_ray_table_npz(dataset_dir / "ray_table.npz")
    coords = np.column_stack(
        [
            np.asarray(ray_table["rb_x"], dtype=np.float64),
            np.asarray(ray_table["rb_y"], dtype=np.float64),
            np.asarray(ray_table["rb_z"], dtype=np.float64),
            np.asarray(ray_table["theta"], dtype=np.float64),
            np.asarray(ray_table["phi"], dtype=np.float64),
        ]
    )
    saved_raw = _load_array(dataset_dir / "I_exa_raw.npy")
    device = torch.device("cpu")
    summary: dict[str, object] = {
        "case_name": case_name,
        "preset_name": preset_name,
        "source_model_artifact": str(source_model_artifact),
        "comparisons": [],
        "notes": [
            "Checkpoint comparison is an audit of reproducibility on the same ray set.",
            "It does not make the reference comparison itself more or less physical.",
        ],
    }

    model_state_path = PROJECT_ROOT / str(source_model_artifact)
    state_model, state_kind = _load_model(model_state_path, device)
    state_pred = infer_intensity_points(state_model, coords, device, batch_size=4096)
    saved_vs_state = compute_pairwise_change_stats(state_pred, saved_raw)
    summary["comparisons"].append(
        {
            "comparison_name": "saved_raw_vs_recomputed_model_state_dict",
            "left_role": "recomputed_state_dict_prediction",
            "right_role": "saved_I_exa_raw",
            "loaded_model_kind": state_kind,
            **saved_vs_state,
        }
    )

    model_final_path = model_state_path.parent / "model_final.pt"
    if model_final_path.exists():
        try:
            final_model, final_kind = _load_model(model_final_path, device)
            final_pred = infer_intensity_points(final_model, coords, device, batch_size=4096)
            final_vs_state = compute_pairwise_change_stats(final_pred, state_pred)
            summary["comparisons"].append(
                {
                    "comparison_name": "model_final_vs_model_state_dict",
                    "left_role": "model_final_prediction",
                    "right_role": "model_state_dict_prediction",
                    "loaded_model_kind": final_kind,
                    **final_vs_state,
                }
            )
        except Exception as exc:  # pragma: no cover - runtime guard
            summary["comparisons"].append(
                {
                    "comparison_name": "model_final_vs_model_state_dict",
                    "status": "unavailable",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
    else:
        summary["comparisons"].append(
            {
                "comparison_name": "model_final_vs_model_state_dict",
                "status": "unavailable",
                "reason": "model_final.pt not found",
            }
        )

    checkpoint_dir = ensure_dir(out_root / "checkpoint_comparison")
    _save_rows_csv(checkpoint_dir / "checkpoint_comparison_summary.csv", [dict(item) for item in summary["comparisons"]])
    save_json(summary, checkpoint_dir / "checkpoint_comparison_summary.json")
    return summary


def build_structured_diagnosis(
    *,
    geometry_summaries: list[dict[str, object]],
    scale_summaries: list[dict[str, object]],
    clustering_summaries: list[dict[str, object]],
    comparison_rows: list[dict[str, object]],
    microbenchmark_summary: dict[str, object],
    checkpoint_summary: dict[str, object],
) -> dict[str, object]:
    max_path_diff = max(float(item["path_length_max_abs_diff"]) for item in geometry_summaries)
    max_direction_diff = max(float(item["theta_phi_direction_max_l2_diff"]) for item in geometry_summaries)
    worst_affine_gain = max(
        float(item["baseline_identity"]["rmse"]) - float(item["affine_fit"]["rmse"])
        for item in scale_summaries
    )
    keff_ratios = [
        float(item["path_response_fit"]["kappa_eff_over_nominal"])
        for item in scale_summaries
        if item["path_response_fit"]["kappa_eff_over_nominal"] is not None
    ]
    near_tangent_delta = []
    for item in clustering_summaries:
        highlights = item["highlights"]
        near = highlights.get("near_tangent_mean_abs_diff")
        far = highlights.get("non_near_tangent_mean_abs_diff")
        if near is not None and far is not None:
            near_tangent_delta.append(float(near) - float(far))

    raw_rows = [row for row in comparison_rows if row["comparison_kind"] == "raw_vs_ref"]
    active_rows = [row for row in comparison_rows if row["comparison_kind"] == "active_vs_ref"]
    mean_raw_mad = float(np.mean([row["mean_abs_diff"] for row in raw_rows]))
    mean_active_mad = float(np.mean([row["mean_abs_diff"] for row in active_rows]))

    likely_sources: list[str] = []
    if max_path_diff <= 1.0e-10 and max_direction_diff <= 1.0e-8:
        likely_sources.append("geometry_semantics_not_primary_driver")
    else:
        likely_sources.append("geometry_semantics_need_further_audit")
    if worst_affine_gain > 0.03:
        likely_sources.append("scale_or_offset_mismatch_signal_present")
    if keff_ratios and max(abs(ratio - 1.0) for ratio in keff_ratios) > 0.5:
        likely_sources.append("effective_kappa_mismatch_signal_present")
    if near_tangent_delta and max(near_tangent_delta) > 0.05:
        likely_sources.append("near_tangent_error_cluster_present")
    if checkpoint_summary["comparisons"]:
        first = checkpoint_summary["comparisons"][0]
        if float(first.get("max_abs_diff", 0.0) or 0.0) <= 1.0e-10:
            likely_sources.append("saved_raw_reproducible_from_checkpoint")

    return {
        "stage_label": "Stage 2A.F",
        "mean_raw_mean_abs_diff_vs_ref": mean_raw_mad,
        "mean_active_mean_abs_diff_vs_ref": mean_active_mad,
        "active_improves_dataset_behavior_but_not_raw_forward_accuracy": bool(mean_active_mad < mean_raw_mad),
        "likely_mismatch_sources": likely_sources,
        "geometry_diagnosis": {
            "max_path_length_abs_diff": max_path_diff,
            "max_theta_phi_direction_l2_diff": max_direction_diff,
        },
        "scale_diagnosis": {
            "max_affine_rmse_gain_over_identity": worst_affine_gain,
            "effective_kappa_ratio_range": [
                float(min(keff_ratios)) if keff_ratios else None,
                float(max(keff_ratios)) if keff_ratios else None,
            ],
        },
        "clustering_diagnosis": {
            "near_tangent_mean_abs_diff_delta_range": [
                float(min(near_tangent_delta)) if near_tangent_delta else None,
                float(max(near_tangent_delta)) if near_tangent_delta else None,
            ],
        },
        "microbenchmark_status": microbenchmark_summary.get("status"),
        "checkpoint_comparison_status": checkpoint_summary.get("comparisons"),
        "notes": [
            "Structured diagnosis is restricted to pure absorption and same-ray-set forward mismatch audit.",
            "This remains first-pass / restricted forward diagnosis rather than thesis-grade measurement validation.",
        ],
    }


def _save_fig(fig, path_png: Path, *, path_pdf: Path | None = None) -> None:
    path_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_png, dpi=200, bbox_inches="tight")
    if path_pdf is not None:
        fig.savefig(path_pdf, bbox_inches="tight")
    plt.close(fig)


def _copy_to_docs(paths: list[Path], docs_dir: Path) -> list[str]:
    ensure_dir(docs_dir)
    copied: list[str] = []
    for path in paths:
        target = docs_dir / path.name
        shutil.copy2(path, target)
        copied.append(_path_relative_to_project(target))
    return copied


def generate_figures(
    *,
    out_root: Path,
    geometry_summaries: list[dict[str, object]],
    scale_summaries: list[dict[str, object]],
    clustering_summaries: list[dict[str, object]],
    comparison_rows: list[dict[str, object]],
    microbenchmark_summary: dict[str, object],
    checkpoint_summary: dict[str, object],
) -> dict[str, object]:
    figure_dir = ensure_dir(out_root / "figures")
    docs_figure_dir = ensure_dir(PROJECT_ROOT / "docs" / "figures" / "stage2a_f")
    manifest_entries: list[dict[str, object]] = []

    raw_rows = [row for row in comparison_rows if row["comparison_kind"] == "raw_vs_ref"]
    active_lookup = {
        row["preset_name"]: row for row in comparison_rows if row["comparison_kind"] == "active_vs_ref"
    }
    preset_labels = [row["preset_name"] for row in raw_rows]
    x = np.arange(len(raw_rows))
    width = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    raw_mad = [row["mean_abs_diff"] for row in raw_rows]
    active_mad = [active_lookup[row["preset_name"]]["mean_abs_diff"] for row in raw_rows]
    raw_l2 = [row["relative_l2"] for row in raw_rows]
    active_l2 = [active_lookup[row["preset_name"]]["relative_l2"] for row in raw_rows]
    raw_above = [row["count_above_1"] for row in raw_rows]
    active_above = [active_lookup[row["preset_name"]]["count_above_1"] for row in raw_rows]
    axes[0].bar(x - width / 2, raw_mad, width, label="raw vs ref")
    axes[0].bar(x + width / 2, active_mad, width, label="active vs ref")
    axes[0].set_title("Mean abs diff")
    axes[0].set_xticks(x, preset_labels, rotation=0)
    axes[0].legend()
    axes[1].bar(x - width / 2, raw_l2, width)
    axes[1].bar(x + width / 2, active_l2, width)
    axes[1].set_title("Relative L2")
    axes[1].set_xticks(x, preset_labels, rotation=0)
    axes[2].bar(x - width / 2, raw_above, width)
    axes[2].bar(x + width / 2, active_above, width)
    axes[2].set_title("Count above 1")
    axes[2].set_xticks(x, preset_labels, rotation=0)
    fig.suptitle("Stage 2A.F raw-vs-ref and active-vs-ref overview")
    overview_png = figure_dir / "stage2a_f_metric_overview.png"
    overview_pdf = figure_dir / "stage2a_f_metric_overview.pdf"
    _save_fig(fig, overview_png, path_pdf=overview_pdf)
    copied_overview = _copy_to_docs([overview_png, overview_pdf], docs_figure_dir)
    manifest_entries.append(
        {
            "figure_name": "stage2a_f_metric_overview",
            "figure_path": _path_relative_to_project(overview_png),
            "copied_doc_paths": copied_overview,
            "recommended_caption": "LOW/MID/HIGH raw-vs-ref and active-vs-ref mismatch overview under the analytic reference.",
            "restricted_phase": True,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].bar(preset_labels, [item["outgoing_pass_fraction"] for item in geometry_summaries])
    axes[0].set_title("Outgoing pass fraction")
    axes[1].bar(preset_labels, [item["near_tangent_fraction"] for item in geometry_summaries], color="tab:orange")
    axes[1].set_title("Near-tangent fraction")
    axes[2].bar(preset_labels, [item["path_length_max_abs_diff"] for item in geometry_summaries], color="tab:green")
    axes[2].set_title("Max path-length abs diff")
    fig.suptitle("Stage 2A.F geometry audit overview")
    geometry_png = figure_dir / "stage2a_f_geometry_audit_overview.png"
    _save_fig(fig, geometry_png)
    copied_geometry = _copy_to_docs([geometry_png], docs_figure_dir)
    manifest_entries.append(
        {
            "figure_name": "stage2a_f_geometry_audit_overview",
            "figure_path": _path_relative_to_project(geometry_png),
            "copied_doc_paths": copied_geometry,
            "recommended_caption": "Outgoing condition, near-tangent fraction, and path-length consistency audit across presets.",
            "restricted_phase": True,
        }
    )

    fig, axes = plt.subplots(len(scale_summaries), 2, figsize=(11, 4.0 * len(scale_summaries)))
    if len(scale_summaries) == 1:
        axes = np.asarray([axes])
    for row_idx, scale_summary in enumerate(scale_summaries):
        preset_name = scale_summary["preset_name"]
        raw_summary = next(item for item in raw_rows if item["preset_name"] == preset_name)
        reference_dir = PROJECT_ROOT / raw_summary["reference_dir"]
        dataset_dir = PROJECT_ROOT / raw_summary["dataset_dir"]
        i_ref = _load_array(reference_dir / "I_ref.npy")
        i_raw = _load_array(dataset_dir / "I_exa_raw.npy")
        path_length = _load_array(reference_dir / "path_length.npy")
        affine = scale_summary["affine_fit"]
        path_fit = scale_summary["path_response_fit"]
        axes[row_idx, 0].scatter(i_ref, i_raw, s=8, alpha=0.5)
        ref_line = np.linspace(float(np.min(i_ref)), float(np.max(i_ref)), 200)
        axes[row_idx, 0].plot(ref_line, ref_line, "k--", linewidth=1.0, label="identity")
        axes[row_idx, 0].plot(
            ref_line,
            float(affine["a"]) * ref_line + float(affine["b"]),
            color="tab:red",
            linewidth=1.5,
            label="affine fit",
        )
        axes[row_idx, 0].set_title(f"{preset_name}: I_raw vs I_ref")
        axes[row_idx, 0].set_xlabel("I_ref")
        axes[row_idx, 0].set_ylabel("I_raw")
        axes[row_idx, 0].legend()
        sort_idx = np.argsort(path_length)
        sorted_path = path_length[sort_idx]
        sorted_raw = i_raw[sort_idx]
        response = 1.0 - np.exp(-float(path_fit["kappa_eff"]) * sorted_path)
        sorted_fit = float(path_fit["A"]) * response + float(path_fit["B"])
        axes[row_idx, 1].scatter(sorted_path, sorted_raw, s=8, alpha=0.5)
        axes[row_idx, 1].plot(sorted_path, sorted_fit, color="tab:purple", linewidth=1.5)
        axes[row_idx, 1].set_title(f"{preset_name}: path-response fit")
        axes[row_idx, 1].set_xlabel("path length")
        axes[row_idx, 1].set_ylabel("I_raw")
    fig.suptitle("Stage 2A.F scale diagnostics")
    scale_png = figure_dir / "stage2a_f_scale_diagnostics.png"
    scale_pdf = figure_dir / "stage2a_f_scale_diagnostics.pdf"
    _save_fig(fig, scale_png, path_pdf=scale_pdf)
    copied_scale = _copy_to_docs([scale_png, scale_pdf], docs_figure_dir)
    manifest_entries.append(
        {
            "figure_name": "stage2a_f_scale_diagnostics",
            "figure_path": _path_relative_to_project(scale_png),
            "copied_doc_paths": copied_scale,
            "recommended_caption": "I_raw vs I_ref affine fit and I_raw vs path-length effective attenuation fit.",
            "restricted_phase": True,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    surface_positions: list[str] = []
    surface_values: list[float] = []
    for summary in clustering_summaries:
        for row in summary["by_surface"]:
            surface_positions.append(f"{summary['preset_name']}\n{row['surface_name']}")
            surface_values.append(float(row["mean_abs_diff"]))
    axes[0].bar(np.arange(len(surface_positions)), surface_values)
    axes[0].set_xticks(np.arange(len(surface_positions)), surface_positions, rotation=0)
    axes[0].set_title("By-surface mean abs diff")
    near_positions = [summary["preset_name"] for summary in clustering_summaries]
    near_values = [
        summary["highlights"].get("near_tangent_mean_abs_diff") or 0.0
        for summary in clustering_summaries
    ]
    far_values = [
        summary["highlights"].get("non_near_tangent_mean_abs_diff") or 0.0
        for summary in clustering_summaries
    ]
    axes[1].bar(x - width / 2, far_values, width, label="non-near-tangent")
    axes[1].bar(x + width / 2, near_values, width, label="near-tangent")
    axes[1].set_xticks(x, near_positions, rotation=0)
    axes[1].set_title("Near-tangent vs non-near-tangent")
    axes[1].legend()
    fig.suptitle("Stage 2A.F clustering highlights")
    clustering_png = figure_dir / "stage2a_f_clustering_highlights.png"
    _save_fig(fig, clustering_png)
    copied_clustering = _copy_to_docs([clustering_png], docs_figure_dir)
    manifest_entries.append(
        {
            "figure_name": "stage2a_f_clustering_highlights",
            "figure_path": _path_relative_to_project(clustering_png),
            "copied_doc_paths": copied_clustering,
            "recommended_caption": "Surface-wise raw mismatch and near-tangent clustering comparison.",
            "restricted_phase": True,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    micro_rows_path = out_root / "microbenchmark" / "microbenchmark_rows.csv"
    if micro_rows_path.exists():
        with micro_rows_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        ray_ids = [int(row["ray_id"]) for row in rows]
        ref_values = [float(row["I_ref"]) for row in rows]
        axes[0].plot(ray_ids, ref_values, marker="o", label="I_ref")
        if microbenchmark_summary.get("pinn_inference_available"):
            raw_values = [float(row["I_raw"]) for row in rows]
            axes[0].plot(ray_ids, raw_values, marker="s", label="I_raw")
        axes[0].set_title("Microbenchmark rays")
        axes[0].set_xlabel("ray_id")
        axes[0].set_ylabel("intensity")
        axes[0].legend()
    checkpoint_rows = checkpoint_summary.get("comparisons", [])
    names = [row["comparison_name"] for row in checkpoint_rows]
    values = [
        float(row.get("mean_abs_diff", 0.0) or 0.0)
        for row in checkpoint_rows
    ]
    axes[1].bar(np.arange(len(names)), values)
    axes[1].set_xticks(np.arange(len(names)), names, rotation=0)
    axes[1].set_title("Checkpoint mean abs diff")
    fig.suptitle("Stage 2A.F microbenchmark and checkpoint audit")
    micro_png = figure_dir / "stage2a_f_microbenchmark_and_checkpoint.png"
    _save_fig(fig, micro_png)
    copied_micro = _copy_to_docs([micro_png], docs_figure_dir)
    manifest_entries.append(
        {
            "figure_name": "stage2a_f_microbenchmark_and_checkpoint",
            "figure_path": _path_relative_to_project(micro_png),
            "copied_doc_paths": copied_micro,
            "recommended_caption": "Microbenchmark reference-vs-PINN curves and checkpoint reproducibility audit.",
            "restricted_phase": True,
        }
    )

    manifest = {
        "stage_label": "Stage 2A.F",
        "figure_dir": _path_relative_to_project(figure_dir),
        "docs_figure_dir": _path_relative_to_project(docs_figure_dir),
        "figure_entries": manifest_entries,
        "notes": [
            "Figures are review-facing diagnostics, not thesis-grade production plates.",
        ],
    }
    save_json(manifest, out_root / "stage2a_f_figure_manifest.json")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Stage 2A.F forward mismatch diagnosis.")
    parser.add_argument("--case", default=DEFAULT_CASE_NAME)
    parser.add_argument("--presets", nargs="*", default=DEFAULT_PRESETS)
    parser.add_argument("--reference-name", default=DEFAULT_REFERENCE_NAME)
    parser.add_argument("--make-figures", action="store_true")
    return parser


def run_stage2a_f_diagnosis(args: argparse.Namespace) -> dict[str, object]:
    case_name = str(args.case)
    presets = [str(item) for item in args.presets]
    reference_name = str(args.reference_name)
    out_root = ensure_dir(get_artifacts_dir() / "Forward_Mismatch_Diagnosis" / case_name)
    case_config = get_thermal_case(case_name)

    geometry_summaries: list[dict[str, object]] = []
    scale_summaries: list[dict[str, object]] = []
    clustering_summaries: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []

    source_model_artifact: str | None = None
    source_model_artifact_type: str | None = None

    for preset_name in presets:
        inputs = load_reference_comparison_inputs(
            case_name=case_name,
            preset_name=preset_name,
            reference_name=reference_name,
        )
        preset_dir = ensure_dir(out_root / preset_name)
        rows, geometry_summary, aux_arrays = build_augmented_diagnostics(inputs)
        geometry_summaries.append(geometry_summary)
        _save_rows_csv(preset_dir / "per_ray_augmented_diagnostics.csv", rows)
        save_json(geometry_summary, preset_dir / "geometry_audit_summary.json")

        scale_summary = build_scale_audit_summary(
            preset_name=preset_name,
            path_length=np.asarray(inputs["path_length"], dtype=np.float64),
            i_ref=np.asarray(inputs["i_ref"], dtype=np.float64),
            i_raw=np.asarray(inputs["i_raw"], dtype=np.float64),
            nominal_kappa=float(case_config.kappa_default),
        )
        scale_summaries.append(scale_summary)
        save_json(scale_summary, preset_dir / "scale_audit_summary.json")

        clustering_summary = build_clustering_summary(
            preset_name=preset_name,
            aux_arrays=aux_arrays,
        )
        clustering_summaries.append(clustering_summary)
        save_json(clustering_summary, preset_dir / "clustering_summary.json")

        comparison_rows.extend(
            [
                {
                    "preset_name": preset_name,
                    "comparison_kind": "raw_vs_ref",
                    "dataset_dir": _path_relative_to_project(inputs["dataset_dir"]),
                    "reference_dir": _path_relative_to_project(inputs["reference_dir"]),
                    "mean_abs_diff": float(inputs["comparison_raw"]["mean_abs_diff"]),
                    "max_abs_diff": float(inputs["comparison_raw"]["max_abs_diff"]),
                    "relative_l2": inputs["comparison_raw"]["relative_l2"],
                    "count_above_1": int(inputs["comparison_raw"]["count_above_1"]),
                    "negative_prediction_count": int(inputs["comparison_raw"]["negative_prediction_count"]),
                },
                {
                    "preset_name": preset_name,
                    "comparison_kind": "active_vs_ref",
                    "dataset_dir": _path_relative_to_project(inputs["dataset_dir"]),
                    "reference_dir": _path_relative_to_project(inputs["reference_dir"]),
                    "mean_abs_diff": float(inputs["comparison_active"]["mean_abs_diff"]),
                    "max_abs_diff": float(inputs["comparison_active"]["max_abs_diff"]),
                    "relative_l2": inputs["comparison_active"]["relative_l2"],
                    "count_above_1": int(inputs["comparison_active"]["count_above_1"]),
                    "negative_prediction_count": int(inputs["comparison_active"]["negative_prediction_count"]),
                },
            ]
        )
        if source_model_artifact is None:
            metadata = inputs["dataset_metadata"]
            source_model_artifact = str(metadata["source_model_artifact"])
            source_model_artifact_type = str(metadata.get("source_model_artifact_type"))

    if source_model_artifact is None:
        raise RuntimeError("Unable to determine source_model_artifact from dataset metadata.")

    geometry_summary_json = {
        "stage_label": "Stage 2A.F",
        "case_name": case_name,
        "preset_rows": geometry_summaries,
        "notes": [
            "Geometry audit reuses Stage 2A / 2A.R ray tables and path-length arrays.",
        ],
    }
    scale_summary_json = {
        "stage_label": "Stage 2A.F",
        "case_name": case_name,
        "preset_rows": scale_summaries,
        "notes": [
            "Scale audit is restricted to raw-vs-reference diagnosis.",
        ],
    }
    clustering_summary_json = {
        "stage_label": "Stage 2A.F",
        "case_name": case_name,
        "preset_rows": clustering_summaries,
        "notes": [
            "Clustering focuses on mismatch localization rather than remedy selection.",
        ],
    }
    _save_rows_csv(out_root / "stage2a_f_geometry_audit_summary.csv", geometry_summaries)
    _save_rows_csv(out_root / "stage2a_f_scale_audit_summary.csv", [
        {
            "preset_name": row["preset_name"],
            "identity_rmse": row["baseline_identity"]["rmse"],
            "identity_mean_abs_diff": row["baseline_identity"]["mean_abs_diff"],
            "identity_relative_l2": row["baseline_identity"]["relative_l2"],
            "affine_a": row["affine_fit"]["a"],
            "affine_b": row["affine_fit"]["b"],
            "affine_rmse": row["affine_fit"]["rmse"],
            "scale_only_a0": row["scale_only_fit"]["a0"],
            "scale_only_rmse": row["scale_only_fit"]["rmse"],
            "path_A": row["path_response_fit"]["A"],
            "path_B": row["path_response_fit"]["B"],
            "path_kappa_eff": row["path_response_fit"]["kappa_eff"],
            "path_kappa_eff_over_nominal": row["path_response_fit"]["kappa_eff_over_nominal"],
            "path_rmse": row["path_response_fit"]["rmse"],
        }
        for row in scale_summaries
    ])
    _save_rows_csv(out_root / "stage2a_f_clustering_summary.csv", [
        {
            "preset_name": row["preset_name"],
            "worst_surface": row["highlights"]["worst_surface_by_mean_abs_diff"]["surface_name"]
            if row["highlights"]["worst_surface_by_mean_abs_diff"]
            else None,
            "worst_surface_mean_abs_diff": row["highlights"]["worst_surface_by_mean_abs_diff"]["mean_abs_diff"]
            if row["highlights"]["worst_surface_by_mean_abs_diff"]
            else None,
            "worst_camera": row["highlights"]["worst_camera_by_mean_abs_diff"]["camera_id"]
            if row["highlights"]["worst_camera_by_mean_abs_diff"]
            else None,
            "worst_camera_mean_abs_diff": row["highlights"]["worst_camera_by_mean_abs_diff"]["mean_abs_diff"]
            if row["highlights"]["worst_camera_by_mean_abs_diff"]
            else None,
            "near_tangent_mean_abs_diff": row["highlights"]["near_tangent_mean_abs_diff"],
            "non_near_tangent_mean_abs_diff": row["highlights"]["non_near_tangent_mean_abs_diff"],
        }
        for row in clustering_summaries
    ])
    save_json(geometry_summary_json, out_root / "stage2a_f_geometry_audit_summary.json")
    save_json(scale_summary_json, out_root / "stage2a_f_scale_audit_summary.json")
    save_json(clustering_summary_json, out_root / "stage2a_f_clustering_summary.json")

    microbenchmark_summary = run_microbenchmark(
        case_name=case_name,
        reference_name=reference_name,
        source_model_artifact=source_model_artifact,
        source_model_artifact_type=source_model_artifact_type,
        out_root=out_root,
    )
    checkpoint_summary = run_checkpoint_comparison(
        case_name=case_name,
        preset_name=presets[0],
        source_model_artifact=source_model_artifact,
        out_root=out_root,
    )
    structured_diagnosis = build_structured_diagnosis(
        geometry_summaries=geometry_summaries,
        scale_summaries=scale_summaries,
        clustering_summaries=clustering_summaries,
        comparison_rows=comparison_rows,
        microbenchmark_summary=microbenchmark_summary,
        checkpoint_summary=checkpoint_summary,
    )
    save_json(microbenchmark_summary, out_root / "stage2a_f_microbenchmark_summary.json")
    save_json(checkpoint_summary, out_root / "stage2a_f_checkpoint_comparison_summary.json")
    save_json(structured_diagnosis, out_root / "stage2a_f_structured_diagnosis.json")
    _save_rows_csv(out_root / "stage2a_f_comparison_overview.csv", comparison_rows)

    figure_manifest = None
    if bool(getattr(args, "make_figures", False)):
        figure_manifest = generate_figures(
            out_root=out_root,
            geometry_summaries=geometry_summaries,
            scale_summaries=scale_summaries,
            clustering_summaries=clustering_summaries,
            comparison_rows=comparison_rows,
            microbenchmark_summary=microbenchmark_summary,
            checkpoint_summary=checkpoint_summary,
        )

    review_summary = {
        "stage_label": "Stage 2A.F",
        "case_name": case_name,
        "reference_name": reference_name,
        "preset_names": presets,
        "geometry_audit_summary_path": _path_relative_to_project(out_root / "stage2a_f_geometry_audit_summary.json"),
        "scale_audit_summary_path": _path_relative_to_project(out_root / "stage2a_f_scale_audit_summary.json"),
        "clustering_summary_path": _path_relative_to_project(out_root / "stage2a_f_clustering_summary.json"),
        "microbenchmark_summary_path": _path_relative_to_project(out_root / "stage2a_f_microbenchmark_summary.json"),
        "checkpoint_comparison_summary_path": _path_relative_to_project(out_root / "stage2a_f_checkpoint_comparison_summary.json"),
        "structured_diagnosis_path": _path_relative_to_project(out_root / "stage2a_f_structured_diagnosis.json"),
        "figure_manifest_path": (
            _path_relative_to_project(out_root / "stage2a_f_figure_manifest.json")
            if figure_manifest is not None
            else None
        ),
        "restricted_phase": True,
        "notes": [
            "Stage 2A.F remains first-pass / restricted forward mismatch diagnosis.",
            "It does not promote the current dataset to thesis-grade exact measurement.",
        ],
    }
    save_json(review_summary, out_root / "stage2a_f_review_summary.json")
    return review_summary


def main() -> int:
    args = build_parser().parse_args()
    review_summary = run_stage2a_f_diagnosis(args)
    print(f"stage2a_f_review_summary={review_summary['structured_diagnosis_path']}")
    print("stage2a_f_diagnosis = PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
