"""Shared helpers for Stage 2A formal forward training and validation."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

try:
    from Current.Configs.detector_presets import DEFAULT_DETECTOR_PRESETS  # noqa: E402
    from Current.Configs.reference_benchmarks import get_reference_benchmark  # noqa: E402
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.Solvers.Reference.pure_absorption_reference import (  # noqa: E402
        build_reference_from_ray_table,
    )
    from Current.Utils.error_metrics import relative_error_statistics  # noqa: E402
    from Current.Utils.infer_intensity_points import infer_intensity_points  # noqa: E402
    from Current.Utils.io_formats import load_ray_table_npz  # noqa: E402
    from Current.Utils.paths import get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:  # pragma: no cover - import fallback for direct execution
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Configs.detector_presets import DEFAULT_DETECTOR_PRESETS  # noqa: E402
    from Current.Configs.reference_benchmarks import get_reference_benchmark  # noqa: E402
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.Solvers.Reference.pure_absorption_reference import (  # noqa: E402
        build_reference_from_ray_table,
    )
    from Current.Utils.error_metrics import relative_error_statistics  # noqa: E402
    from Current.Utils.infer_intensity_points import infer_intensity_points  # noqa: E402
    from Current.Utils.io_formats import load_ray_table_npz  # noqa: E402
    from Current.Utils.paths import get_artifacts_dir  # noqa: E402


REFERENCE_NAME = "REF_PURE_ABS_UNIT_CUBE_CONSTANT"
DEFAULT_PRESETS = DEFAULT_DETECTOR_PRESETS
SURFACE_ORDER = (
    "x_minus",
    "x_plus",
    "y_minus",
    "y_plus",
    "z_minus",
    "z_plus",
)


def coords_to_directions(coords_or_theta: np.ndarray, phi: np.ndarray | None = None) -> np.ndarray:
    """Convert ``(theta, phi)`` or full ``[N,5]`` coords into direction vectors."""
    if phi is None:
        coords = np.asarray(coords_or_theta, dtype=np.float64)
        theta_values = coords[:, 3]
        phi_values = coords[:, 4]
    else:
        theta_values = np.asarray(coords_or_theta, dtype=np.float64).reshape(-1)
        phi_values = np.asarray(phi, dtype=np.float64).reshape(-1)
    return np.column_stack(
        [
            np.sin(theta_values) * np.cos(phi_values),
            np.sin(theta_values) * np.sin(phi_values),
            np.cos(theta_values),
        ]
    )


def compute_boundary_normals_and_names(points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unit-cube face normals and canonical face names."""
    points = np.asarray(points_xyz, dtype=np.float64)
    normals = np.zeros_like(points)
    names: list[str] = []
    for idx, (x, y, z) in enumerate(points):
        if x < 0.01:
            normals[idx] = (-1.0, 0.0, 0.0)
            names.append("x_minus")
        elif x > 0.99:
            normals[idx] = (1.0, 0.0, 0.0)
            names.append("x_plus")
        elif y < 0.01:
            normals[idx] = (0.0, -1.0, 0.0)
            names.append("y_minus")
        elif y > 0.99:
            normals[idx] = (0.0, 1.0, 0.0)
            names.append("y_plus")
        elif z < 0.01:
            normals[idx] = (0.0, 0.0, -1.0)
            names.append("z_minus")
        elif z > 0.99:
            normals[idx] = (0.0, 0.0, 1.0)
            names.append("z_plus")
        else:
            raise ValueError("Point is not on a recognized unit-cube boundary face.")
    return normals, np.asarray(names, dtype=object)


def boundedness_stats(values: np.ndarray) -> dict[str, float | int]:
    """Compute raw boundedness diagnostics for normalized radiance values."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    size = max(1, int(values.size))
    negative_count = int(np.count_nonzero(values < 0.0))
    above_one_count = int(np.count_nonzero(values > 1.0))
    return {
        "count": int(values.size),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "q01": float(np.quantile(values, 0.01)),
        "q99": float(np.quantile(values, 0.99)),
        "negative_count": negative_count,
        "negative_fraction": float(negative_count / size),
        "count_above_1": above_one_count,
        "fraction_above_1": float(above_one_count / size),
    }


def _sdotn_bin_label(left: float, right: float) -> str:
    return f"[{left:.1f}, {right:.1f}{']' if right == 0.0 else ')'}"


def build_boundary_sampling_summary(
    coords: np.ndarray,
    *,
    sdotn_bin_edges: tuple[float, ...] | list[float] | np.ndarray,
    sampling_mode: str,
    seed: int,
    oversample_factor: int,
    pool_size: int,
) -> dict[str, object]:
    """Summarize boundary sampling geometry for audit and training logs."""
    coords = np.asarray(coords, dtype=np.float64)
    normals, surface_names = compute_boundary_normals_and_names(coords[:, :3])
    directions = coords_to_directions(coords)
    s_dot_n = np.sum(normals * directions, axis=1)
    inflow_mask = s_dot_n < 0.0
    inflow_surface_names = surface_names[inflow_mask]
    inflow_sdotn = s_dot_n[inflow_mask]
    edges = np.asarray(sdotn_bin_edges, dtype=np.float64).reshape(-1)

    surface_counts = {
        name: int(np.count_nonzero(surface_names == name)) for name in SURFACE_ORDER
    }
    inflow_counts = {
        name: int(np.count_nonzero(inflow_surface_names == name)) for name in SURFACE_ORDER
    }
    sdotn_rows: list[dict[str, object]] = []
    for left, right in zip(edges[:-1], edges[1:]):
        if right == 0.0:
            mask = (inflow_sdotn >= left) & (inflow_sdotn <= right)
        else:
            mask = (inflow_sdotn >= left) & (inflow_sdotn < right)
        sdotn_rows.append(
            {
                "label": _sdotn_bin_label(float(left), float(right)),
                "left": float(left),
                "right": float(right),
                "count": int(np.count_nonzero(mask)),
            }
        )
    near_tangent_mask = inflow_sdotn >= -0.1
    return {
        "sampling_mode": sampling_mode,
        "seed": int(seed),
        "oversample_factor": int(oversample_factor),
        "pool_size": int(pool_size),
        "selected_count": int(coords.shape[0]),
        "surface_counts": surface_counts,
        "inflow_counts_by_surface": inflow_counts,
        "s_dot_n_bin_counts": sdotn_rows,
        "near_tangent_count": int(np.count_nonzero(near_tangent_mask)),
        "near_tangent_fraction": float(
            np.count_nonzero(near_tangent_mask) / max(1, inflow_sdotn.size)
        ),
    }


def sample_surface_sdotn_balanced_boundary_batch(
    *,
    physics,
    n_boundary: int,
    sampling_seed: int,
    sdotn_bin_edges: tuple[float, ...] | list[float] | np.ndarray,
    oversample_factor: int = 12,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Sample an inflow-focused boundary batch balanced by face and ``s·n`` bin."""
    edges = np.asarray(sdotn_bin_edges, dtype=np.float64).reshape(-1)
    if edges.size < 2:
        raise ValueError("sdotn_bin_edges must contain at least two edges.")

    attempt_pool_sizes = [
        max(int(n_boundary * oversample_factor), int(n_boundary * 4)),
        max(int(n_boundary * oversample_factor * 2), int(n_boundary * 8)),
        max(int(n_boundary * oversample_factor * 4), int(n_boundary * 16)),
    ]

    selected_coords: np.ndarray | None = None
    selected_summary: dict[str, object] | None = None
    for attempt_pool in attempt_pool_sizes:
        x_pool, _ = physics.generate_boundary_points(
            int(attempt_pool),
            sampling_seed=int(sampling_seed),
        )
        coords = x_pool.detach().cpu().numpy().astype(np.float64)
        normals, surface_names = compute_boundary_normals_and_names(coords[:, :3])
        directions = coords_to_directions(coords)
        s_dot_n = np.sum(normals * directions, axis=1)
        inflow_mask = s_dot_n < 0.0
        inflow_coords = coords[inflow_mask]
        inflow_surface_names = surface_names[inflow_mask]
        inflow_sdotn = s_dot_n[inflow_mask]
        if inflow_coords.shape[0] < n_boundary:
            continue

        grouped: dict[tuple[str, int], list[int]] = defaultdict(list)
        bin_indices = np.digitize(inflow_sdotn, edges[1:-1], right=False)
        for idx, (surface_name, bin_index) in enumerate(
            zip(inflow_surface_names.tolist(), bin_indices.tolist())
        ):
            grouped[(str(surface_name), int(bin_index))].append(idx)

        selected_local_indices: list[int] = []
        used_indices: set[int] = set()
        per_surface_target = {name: n_boundary // len(SURFACE_ORDER) for name in SURFACE_ORDER}
        for idx in range(n_boundary % len(SURFACE_ORDER)):
            per_surface_target[SURFACE_ORDER[idx]] += 1

        for surface_name in SURFACE_ORDER:
            remaining = per_surface_target[surface_name]
            available_bins = [
                bin_id for bin_id in range(edges.size - 1) if grouped[(surface_name, bin_id)]
            ]
            while remaining > 0 and available_bins:
                next_available_bins: list[int] = []
                for bin_id in available_bins:
                    bucket = grouped[(surface_name, bin_id)]
                    while bucket and bucket[0] in used_indices:
                        bucket.pop(0)
                    if not bucket:
                        continue
                    chosen = bucket.pop(0)
                    used_indices.add(chosen)
                    selected_local_indices.append(chosen)
                    remaining -= 1
                    if remaining <= 0:
                        break
                    if bucket:
                        next_available_bins.append(bin_id)
                available_bins = next_available_bins
                if not next_available_bins:
                    break

        if len(selected_local_indices) < n_boundary:
            for idx in range(inflow_coords.shape[0]):
                if idx in used_indices:
                    continue
                used_indices.add(idx)
                selected_local_indices.append(idx)
                if len(selected_local_indices) >= n_boundary:
                    break

        selected_local_indices = selected_local_indices[:n_boundary]
        if len(selected_local_indices) < n_boundary:
            continue

        selected_coords = inflow_coords[np.asarray(selected_local_indices, dtype=np.int64)]
        selected_summary = build_boundary_sampling_summary(
            selected_coords,
            sdotn_bin_edges=edges,
            sampling_mode="surface_sdotn_balanced",
            seed=int(sampling_seed),
            oversample_factor=int(oversample_factor),
            pool_size=int(attempt_pool),
        )
        break

    if selected_coords is None or selected_summary is None:
        raise RuntimeError("Unable to build a balanced inflow boundary batch from the current pool sizes.")

    x_selected = torch.tensor(selected_coords, dtype=torch.float32, device=physics.dev)
    y_selected = torch.zeros((selected_coords.shape[0], 1), dtype=torch.float32, device=physics.dev)
    return x_selected, y_selected, selected_summary


def build_formal_micro_ray_table(case_name: str = "TH_A_PureAbsorption") -> dict[str, np.ndarray]:
    """Build a denser formal micro-ray suite for boundary-sensitive diagnostics."""
    rows: list[tuple[list[float], list[float], str, str]] = []
    face_specs = {
        "x_minus": ([0.0, 0.50, 0.50], [-1.0, 0.0, 0.0]),
        "x_plus": ([1.0, 0.50, 0.50], [1.0, 0.0, 0.0]),
        "y_minus": ([0.50, 0.0, 0.50], [0.0, -1.0, 0.0]),
        "y_plus": ([0.50, 1.0, 0.50], [0.0, 1.0, 0.0]),
        "z_minus": ([0.50, 0.50, 0.0], [0.0, 0.0, -1.0]),
        "z_plus": ([0.50, 0.50, 1.0], [0.0, 0.0, 1.0]),
    }
    surface_map = {name: idx for idx, name in enumerate(SURFACE_ORDER)}

    for face_name, (point, direction) in face_specs.items():
        rows.append((point, direction, face_name, "long_axial_path"))

    near_tangent_dirs = [
        [-0.05, 0.9987, 0.0],
        [-0.10, 0.9949, 0.0],
        [-0.15, 0.9887, 0.0],
    ]
    short_path_points = {
        "x_minus": [0.0, 0.02, 0.50],
        "x_plus": [1.0, 0.02, 0.50],
        "y_minus": [0.50, 0.0, 0.02],
        "y_plus": [0.50, 1.0, 0.02],
        "z_minus": [0.02, 0.50, 0.0],
        "z_plus": [0.02, 0.50, 1.0],
    }
    short_path_dirs = {
        "x_minus": [[-0.6, 0.8, 0.0], [-0.8, 0.6, 0.0]],
        "x_plus": [[0.6, 0.8, 0.0], [0.8, 0.6, 0.0]],
        "y_minus": [[0.0, -0.6, 0.8], [0.0, -0.8, 0.6]],
        "y_plus": [[0.0, 0.6, 0.8], [0.0, 0.8, 0.6]],
        "z_minus": [[0.8, 0.0, -0.6], [0.6, 0.0, -0.8]],
        "z_plus": [[0.8, 0.0, 0.6], [0.6, 0.0, 0.8]],
    }
    oblique_dirs = {
        "x_minus": [[-0.7, 0.5, 0.5099], [-0.65, 0.35, 0.6749]],
        "x_plus": [[0.7, 0.5, 0.5099], [0.65, 0.35, 0.6749]],
        "y_minus": [[0.5, -0.7, 0.5099], [0.35, -0.65, 0.6749]],
        "y_plus": [[0.5, 0.7, 0.5099], [0.35, 0.65, 0.6749]],
        "z_minus": [[0.5, 0.5099, -0.7], [0.35, 0.6749, -0.65]],
        "z_plus": [[0.5, 0.5099, 0.7], [0.35, 0.6749, 0.65]],
    }

    for face_name, point in face_specs.items():
        anchor_point = point[0]
        normal_sign = -1.0 if face_name.endswith("minus") else 1.0
        axis = face_name[0]
        tangent_dirs = near_tangent_dirs
        for direction in tangent_dirs:
            if axis == "x":
                vec = [normal_sign * abs(direction[0]), direction[1], direction[2]]
            elif axis == "y":
                vec = [direction[1], normal_sign * abs(direction[0]), direction[2]]
            else:
                vec = [direction[1], direction[2], normal_sign * abs(direction[0])]
            rows.append((anchor_point, vec, face_name, "near_tangent_path"))

    for face_name, point in short_path_points.items():
        for direction in short_path_dirs[face_name]:
            rows.append((point, direction, face_name, "short_path"))

    for face_name, (point, _) in face_specs.items():
        for direction in oblique_dirs[face_name]:
            rows.append((point, direction, face_name, "oblique_path"))

    points = np.asarray([row[0] for row in rows], dtype=np.float64)
    directions = np.asarray([row[1] for row in rows], dtype=np.float64)
    directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    theta = np.arccos(np.clip(directions[:, 2], -1.0, 1.0))
    phi = np.mod(np.arctan2(directions[:, 1], directions[:, 0]), 2.0 * math.pi)
    faces = np.asarray([row[2] for row in rows], dtype=object)
    categories = np.asarray([row[3] for row in rows], dtype=object)
    return {
        "rb_x": points[:, 0],
        "rb_y": points[:, 1],
        "rb_z": points[:, 2],
        "dir_x": directions[:, 0],
        "dir_y": directions[:, 1],
        "dir_z": directions[:, 2],
        "theta": theta,
        "phi": phi,
        "camera_id": np.zeros(points.shape[0], dtype=np.int64),
        "pixel_id": np.zeros(points.shape[0], dtype=np.int64),
        "ray_id": np.arange(points.shape[0], dtype=np.int64),
        "surface_id": np.asarray([surface_map[str(item)] for item in faces], dtype=np.int64),
        "preset_name": np.full(points.shape[0], "FORMAL_MICRO_RAYS", dtype=object),
        "case_name": np.full(points.shape[0], case_name, dtype=object),
        "face_name": faces,
        "category": categories,
    }


def evaluate_micro_ray_monitor(
    *,
    model,
    device: torch.device,
    case_name: str,
    wavelength_nm: float,
    radiance_mode: str,
) -> dict[str, object]:
    """Evaluate the formal micro-ray suite and return category summaries."""
    case_config = get_thermal_case(case_name)
    benchmark_config = get_reference_benchmark(REFERENCE_NAME)
    ray_table = build_formal_micro_ray_table(case_name=case_name)
    reference_result = build_reference_from_ray_table(
        ray_table,
        benchmark_config=benchmark_config,
        case_config=case_config,
        wavelength_nm=float(wavelength_nm),
        radiance_mode=str(radiance_mode),
    )
    coords = np.column_stack(
        [
            np.asarray(ray_table["rb_x"], dtype=np.float64),
            np.asarray(ray_table["rb_y"], dtype=np.float64),
            np.asarray(ray_table["rb_z"], dtype=np.float64),
            np.asarray(ray_table["theta"], dtype=np.float64),
            np.asarray(ray_table["phi"], dtype=np.float64),
        ]
    )
    i_raw = infer_intensity_points(model, coords, device=device, batch_size=2048)
    i_ref = np.asarray(reference_result.values, dtype=np.float64).reshape(-1)
    categories = np.asarray(ray_table["category"], dtype=object)
    diff = i_raw - i_ref
    abs_diff = np.abs(diff)
    per_category: dict[str, dict[str, float | int]] = {}
    for category in np.unique(categories).tolist():
        mask = categories == category
        per_category[str(category)] = {
            "count": int(np.count_nonzero(mask)),
            "mean_raw": float(np.mean(i_raw[mask])),
            "mean_ref": float(np.mean(i_ref[mask])),
            "mean_signed_diff": float(np.mean(diff[mask])),
            "mean_abs_diff": float(np.mean(abs_diff[mask])),
            "max_abs_diff": float(np.max(abs_diff[mask])),
            "q95_abs_diff": float(np.quantile(abs_diff[mask], 0.95)),
            "count_above_1": int(np.count_nonzero(i_raw[mask] > 1.0)),
            "negative_count": int(np.count_nonzero(i_raw[mask] < 0.0)),
        }
    return {
        "number_of_rays": int(i_ref.size),
        "overall_mean_abs_diff": float(np.mean(abs_diff)),
        "overall_rmse": float(np.sqrt(np.mean(np.square(diff)))),
        "overall_mean_signed_diff": float(np.mean(diff)),
        "boundedness": boundedness_stats(i_raw),
        "per_category": per_category,
    }


def load_reference_validation_suite(
    *,
    case_name: str,
    preset_names: tuple[str, ...] | list[str] = DEFAULT_PRESETS,
) -> dict[str, dict[str, np.ndarray]]:
    """Load same-ray-set reference validation assets for LOW / MID / HIGH."""
    artifacts_dir = get_artifacts_dir()
    suite: dict[str, dict[str, np.ndarray]] = {}
    for preset_name in preset_names:
        ray_table_path = artifacts_dir / "CCD_Synthetic" / case_name / preset_name / "ray_table.npz"
        reference_dir = (
            artifacts_dir
            / "Forward_Reference"
            / case_name
            / preset_name
            / REFERENCE_NAME
        )
        ray_table = load_ray_table_npz(ray_table_path)
        coords = np.column_stack(
            [
                np.asarray(ray_table["rb_x"], dtype=np.float64),
                np.asarray(ray_table["rb_y"], dtype=np.float64),
                np.asarray(ray_table["rb_z"], dtype=np.float64),
                np.asarray(ray_table["theta"], dtype=np.float64),
                np.asarray(ray_table["phi"], dtype=np.float64),
            ]
        )
        suite[str(preset_name)] = {
            "coords": coords,
            "i_ref": np.asarray(np.load(reference_dir / "I_ref.npy"), dtype=np.float64).reshape(-1),
            "path_length": np.asarray(np.load(reference_dir / "path_length.npy"), dtype=np.float64).reshape(-1),
            "camera_id": np.asarray(ray_table["camera_id"], dtype=np.int64).reshape(-1),
            "surface_id": np.asarray(ray_table["surface_id"], dtype=np.int64).reshape(-1),
        }
    return suite


def evaluate_reference_suite_from_model(
    *,
    model,
    device: torch.device,
    suite: dict[str, dict[str, np.ndarray]],
) -> dict[str, object]:
    """Evaluate a model on the loaded same-ray-set reference suite."""
    per_preset: dict[str, dict[str, float | int | None]] = {}
    rel_l2_values: list[float] = []
    mean_abs_values: list[float] = []
    mean_relative_error_values: list[float] = []
    max_relative_error_values: list[float] = []
    relative_rmse_values: list[float] = []
    negative_fraction_values: list[float] = []
    above_one_fraction_values: list[float] = []
    for preset_name, payload in suite.items():
        coords = payload["coords"]
        i_ref = payload["i_ref"]
        i_raw = infer_intensity_points(model, coords, device=device, batch_size=4096)
        diff = i_raw - i_ref
        abs_diff = np.abs(diff)
        ref_norm = float(np.linalg.norm(i_ref))
        delta_norm = float(np.linalg.norm(diff))
        relative_l2 = float(delta_norm / ref_norm) if ref_norm > 1.0e-12 else None
        negative_count = int(np.count_nonzero(i_raw < 0.0))
        above_one_count = int(np.count_nonzero(i_raw > 1.0))
        size = max(1, int(i_raw.size))
        summary = {
            "number_of_rays": int(i_raw.size),
            "mean_abs_diff": float(np.mean(abs_diff)),
            "max_abs_diff": float(np.max(abs_diff)),
            "relative_l2": relative_l2,
            "rmse": float(np.sqrt(np.mean(np.square(diff)))),
            "mean_signed_diff": float(np.mean(diff)),
            "q95_abs_diff": float(np.quantile(abs_diff, 0.95)),
            "negative_count": negative_count,
            "negative_fraction": float(negative_count / size),
            "count_above_1": above_one_count,
            "fraction_above_1": float(above_one_count / size),
        }
        summary.update(relative_error_statistics(i_raw, i_ref))
        per_preset[preset_name] = summary
        if relative_l2 is not None:
            rel_l2_values.append(float(relative_l2))
        mean_abs_values.append(float(np.mean(abs_diff)))
        if summary["mean_relative_error"] is not None:
            mean_relative_error_values.append(float(summary["mean_relative_error"]))
        if summary["max_relative_error"] is not None:
            max_relative_error_values.append(float(summary["max_relative_error"]))
        if summary["relative_rmse"] is not None:
            relative_rmse_values.append(float(summary["relative_rmse"]))
        negative_fraction_values.append(float(negative_count / size))
        above_one_fraction_values.append(float(above_one_count / size))
    return {
        "per_preset": per_preset,
        "aggregate": {
            "mean_relative_l2": (
                None if not rel_l2_values else float(np.mean(rel_l2_values))
            ),
            "mean_mean_abs_diff": float(np.mean(mean_abs_values)),
            "mean_mean_relative_error": (
                None
                if not mean_relative_error_values
                else float(np.mean(mean_relative_error_values))
            ),
            "max_max_relative_error": (
                None
                if not max_relative_error_values
                else float(np.max(max_relative_error_values))
            ),
            "mean_relative_rmse": (
                None
                if not relative_rmse_values
                else float(np.mean(relative_rmse_values))
            ),
            "mean_negative_fraction": float(np.mean(negative_fraction_values)),
            "mean_above_1_fraction": float(np.mean(above_one_fraction_values)),
        },
    }


def _surface_local_basis(face_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    normal_map = {
        "x_minus": np.array([-1.0, 0.0, 0.0]),
        "x_plus": np.array([1.0, 0.0, 0.0]),
        "y_minus": np.array([0.0, -1.0, 0.0]),
        "y_plus": np.array([0.0, 1.0, 0.0]),
        "z_minus": np.array([0.0, 0.0, -1.0]),
        "z_plus": np.array([0.0, 0.0, 1.0]),
    }
    tangent_a_map = {
        "x_minus": np.array([0.0, 1.0, 0.0]),
        "x_plus": np.array([0.0, 1.0, 0.0]),
        "y_minus": np.array([1.0, 0.0, 0.0]),
        "y_plus": np.array([1.0, 0.0, 0.0]),
        "z_minus": np.array([1.0, 0.0, 0.0]),
        "z_plus": np.array([1.0, 0.0, 0.0]),
    }
    normal = normal_map[face_name]
    tangent_a = tangent_a_map[face_name]
    tangent_b = np.cross(normal, tangent_a)
    return normal, tangent_a, tangent_b


def build_random_validation_ray_table(
    *,
    n_rays: int,
    seed: int,
    case_name: str = "TH_A_PureAbsorption",
) -> dict[str, np.ndarray]:
    """Construct random boundary validation rays with outgoing ``s·n > 0``."""
    rng = np.random.default_rng(int(seed))
    face_sequence = [SURFACE_ORDER[idx % len(SURFACE_ORDER)] for idx in range(n_rays)]
    points = np.zeros((n_rays, 3), dtype=np.float64)
    directions = np.zeros((n_rays, 3), dtype=np.float64)
    surface_ids = np.zeros(n_rays, dtype=np.int64)
    for idx, face_name in enumerate(face_sequence):
        u = float(rng.random())
        v = float(rng.random())
        if face_name == "x_minus":
            points[idx] = [0.0, u, v]
        elif face_name == "x_plus":
            points[idx] = [1.0, u, v]
        elif face_name == "y_minus":
            points[idx] = [u, 0.0, v]
        elif face_name == "y_plus":
            points[idx] = [u, 1.0, v]
        elif face_name == "z_minus":
            points[idx] = [u, v, 0.0]
        else:
            points[idx] = [u, v, 1.0]
        normal, tangent_a, tangent_b = _surface_local_basis(face_name)
        mu = float(rng.uniform(0.05, 0.999))
        psi = float(rng.uniform(0.0, 2.0 * math.pi))
        tangent_scale = math.sqrt(max(0.0, 1.0 - mu * mu))
        directions[idx] = (
            mu * normal
            + tangent_scale * math.cos(psi) * tangent_a
            + tangent_scale * math.sin(psi) * tangent_b
        )
        directions[idx] = directions[idx] / np.linalg.norm(directions[idx])
        surface_ids[idx] = SURFACE_ORDER.index(face_name)
    theta = np.arccos(np.clip(directions[:, 2], -1.0, 1.0))
    phi = np.mod(np.arctan2(directions[:, 1], directions[:, 0]), 2.0 * math.pi)
    return {
        "rb_x": points[:, 0],
        "rb_y": points[:, 1],
        "rb_z": points[:, 2],
        "dir_x": directions[:, 0],
        "dir_y": directions[:, 1],
        "dir_z": directions[:, 2],
        "theta": theta,
        "phi": phi,
        "camera_id": np.zeros(n_rays, dtype=np.int64),
        "pixel_id": np.arange(n_rays, dtype=np.int64),
        "ray_id": np.arange(n_rays, dtype=np.int64),
        "surface_id": surface_ids,
        "preset_name": np.full(n_rays, "FORMAL_RANDOM_VALIDATION", dtype=object),
        "case_name": np.full(n_rays, case_name, dtype=object),
    }
