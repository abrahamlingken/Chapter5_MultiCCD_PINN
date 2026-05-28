# New file for: Chapter5_MultiCCD_PINN boundary-detector scaffold
"""Boundary detector geometry for detector-point plus multi-direction sampling.

This module is the Chapter 5 companion to the MATLAB package's
"boundary detector point + direction family" observation logic. Unlike the
current pinhole camera scaffold, detector positions lie directly on the
unit-cube boundary. Each detector point carries a dense direction grid and each
detector-direction pair becomes one observation row.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 1.0e-12):
        raise ValueError("Encountered a zero-length vector during normalization.")
    return vectors / norms


def _string_column(value: str, size: int) -> np.ndarray:
    return np.full(size, value, dtype=f"<U{max(1, len(value))}")


@dataclass(frozen=True)
class BoundaryDetectorConfig:
    """One boundary detector point plus its local direction grid settings."""

    detector_id: int
    point: tuple[float, float, float]
    outward_normal: tuple[float, float, float]
    directions_nx: int
    directions_ny: int
    fov_deg: float
    up_dir: tuple[float, float, float] = (0.0, 0.0, 1.0)
    notes: str = "Boundary detector scaffold point."


def _surface_id_from_point_and_normal(
    point: np.ndarray,
    outward_normal: np.ndarray,
    *,
    tol: float = 1.0e-10,
) -> int:
    x, y, z = point.tolist()
    nx, ny, nz = outward_normal.tolist()
    if abs(x - 0.0) <= tol and np.allclose([nx, ny, nz], [-1.0, 0.0, 0.0], atol=tol):
        return 0
    if abs(x - 1.0) <= tol and np.allclose([nx, ny, nz], [1.0, 0.0, 0.0], atol=tol):
        return 1
    if abs(y - 0.0) <= tol and np.allclose([nx, ny, nz], [0.0, -1.0, 0.0], atol=tol):
        return 2
    if abs(y - 1.0) <= tol and np.allclose([nx, ny, nz], [0.0, 1.0, 0.0], atol=tol):
        return 3
    if abs(z - 0.0) <= tol and np.allclose([nx, ny, nz], [0.0, 0.0, -1.0], atol=tol):
        return 4
    if abs(z - 1.0) <= tol and np.allclose([nx, ny, nz], [0.0, 0.0, 1.0], atol=tol):
        return 5
    raise ValueError("Point/normal pair is not on a recognized unit-cube boundary face.")


def generate_direction_centers(directions_nx: int, directions_ny: int) -> np.ndarray:
    if directions_nx <= 0 or directions_ny <= 0:
        raise ValueError("Direction-grid resolution must be positive.")
    u = ((np.arange(directions_nx, dtype=np.float64) + 0.5) / directions_nx) * 2.0 - 1.0
    v = 1.0 - ((np.arange(directions_ny, dtype=np.float64) + 0.5) / directions_ny) * 2.0
    uu, vv = np.meshgrid(u, v, indexing="xy")
    return np.column_stack([uu.reshape(-1), vv.reshape(-1)])


def direction_grid_to_local_rays(
    direction_centers: np.ndarray, fov_deg: float, aspect_ratio: float = 1.0
) -> np.ndarray:
    direction_centers = np.asarray(direction_centers, dtype=np.float64)
    if direction_centers.ndim != 2 or direction_centers.shape[1] != 2:
        raise ValueError("direction_centers must have shape [N, 2].")
    if fov_deg <= 0.0 or fov_deg >= 180.0:
        raise ValueError("fov_deg must lie between 0 and 180 degrees.")
    tan_half_fov = np.tan(np.deg2rad(fov_deg) * 0.5)
    x = direction_centers[:, 0] * tan_half_fov * aspect_ratio
    y = direction_centers[:, 1] * tan_half_fov
    z = np.ones_like(x)
    rays = np.column_stack([x, y, z])
    return _normalize_vectors(rays)


def local_rays_to_world(
    outward_normal: np.ndarray,
    up_dir: np.ndarray,
    local_rays: np.ndarray,
) -> np.ndarray:
    forward = _normalize_vectors(np.asarray(outward_normal, dtype=np.float64))[0]
    up_guess = _normalize_vectors(np.asarray(up_dir, dtype=np.float64))[0]
    right = np.cross(forward, up_guess)
    if np.linalg.norm(right) <= 1.0e-12:
        fallback_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(np.dot(forward, fallback_up)) > 0.99:
            fallback_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        right = np.cross(forward, fallback_up)
    right = _normalize_vectors(right)[0]
    true_up = _normalize_vectors(np.cross(right, forward))[0]
    rotation = np.stack([right, true_up, forward], axis=1)
    world_dirs = np.asarray(local_rays, dtype=np.float64) @ rotation.T
    return _normalize_vectors(world_dirs)


def cartesian_to_theta_phi(directions_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    directions_xyz = _normalize_vectors(directions_xyz)
    theta = np.arccos(np.clip(directions_xyz[:, 2], -1.0, 1.0))
    phi = np.mod(np.arctan2(directions_xyz[:, 1], directions_xyz[:, 0]), 2.0 * np.pi)
    return theta, phi


def build_boundary_detector_observation_set(
    detectors: list[BoundaryDetectorConfig],
    *,
    wavelength_nm: float | None = None,
    preset_name: str = "",
    case_name: str = "",
) -> dict[str, object]:
    """Build a measurement-major observation set from boundary detector points."""

    detector_ids: list[np.ndarray] = []
    direction_ids: list[np.ndarray] = []
    ray_ids: list[np.ndarray] = []
    rb_x: list[np.ndarray] = []
    rb_y: list[np.ndarray] = []
    rb_z: list[np.ndarray] = []
    theta_list: list[np.ndarray] = []
    phi_list: list[np.ndarray] = []
    dir_x: list[np.ndarray] = []
    dir_y: list[np.ndarray] = []
    dir_z: list[np.ndarray] = []
    normal_x: list[np.ndarray] = []
    normal_y: list[np.ndarray] = []
    normal_z: list[np.ndarray] = []
    surface_ids: list[np.ndarray] = []
    wavelength_list: list[np.ndarray] = []
    preset_names: list[np.ndarray] = []
    case_names: list[np.ndarray] = []
    observation_modes: list[np.ndarray] = []
    direction_u: list[np.ndarray] = []
    direction_v: list[np.ndarray] = []
    ray_offset = 0

    for detector in detectors:
        point = np.asarray(detector.point, dtype=np.float64).reshape(1, 3)
        outward_normal = _normalize_vectors(np.asarray(detector.outward_normal, dtype=np.float64))[0]
        surface_id = _surface_id_from_point_and_normal(point[0], outward_normal)
        direction_centers = generate_direction_centers(
            detector.directions_nx,
            detector.directions_ny,
        )
        local_rays = direction_grid_to_local_rays(
            direction_centers,
            detector.fov_deg,
            aspect_ratio=float(detector.directions_nx) / float(detector.directions_ny),
        )
        world_dirs = local_rays_to_world(outward_normal, np.asarray(detector.up_dir, dtype=np.float64), local_rays)
        valid_mask = np.einsum("ij,j->i", world_dirs, outward_normal) > 1.0e-10
        if not np.any(valid_mask):
            continue

        world_dirs = world_dirs[valid_mask]
        valid_centers = direction_centers[valid_mask]
        theta, phi = cartesian_to_theta_phi(world_dirs)
        direction_index = np.arange(direction_centers.shape[0], dtype=np.int64)[valid_mask]
        local_ray_id = np.arange(ray_offset, ray_offset + direction_index.shape[0], dtype=np.int64)
        ray_offset += direction_index.shape[0]
        repeated_points = np.repeat(point, direction_index.shape[0], axis=0)
        repeated_normals = np.repeat(outward_normal.reshape(1, 3), direction_index.shape[0], axis=0)

        detector_ids.append(np.full(direction_index.shape, detector.detector_id, dtype=np.int64))
        direction_ids.append(direction_index)
        ray_ids.append(local_ray_id)
        rb_x.append(repeated_points[:, 0])
        rb_y.append(repeated_points[:, 1])
        rb_z.append(repeated_points[:, 2])
        theta_list.append(theta)
        phi_list.append(phi)
        dir_x.append(world_dirs[:, 0])
        dir_y.append(world_dirs[:, 1])
        dir_z.append(world_dirs[:, 2])
        normal_x.append(repeated_normals[:, 0])
        normal_y.append(repeated_normals[:, 1])
        normal_z.append(repeated_normals[:, 2])
        surface_ids.append(np.full(direction_index.shape, surface_id, dtype=np.int64))
        direction_u.append(valid_centers[:, 0])
        direction_v.append(valid_centers[:, 1])
        if wavelength_nm is not None:
            wavelength_list.append(np.full(direction_index.shape, float(wavelength_nm), dtype=np.float64))
        preset_names.append(_string_column(preset_name, direction_index.shape[0]))
        case_names.append(_string_column(case_name, direction_index.shape[0]))
        observation_modes.append(_string_column("boundary_detector", direction_index.shape[0]))

    if not detector_ids:
        empty_f = np.empty((0,), dtype=np.float64)
        empty_i = np.empty((0,), dtype=np.int64)
        empty_s = np.empty((0,), dtype="<U1")
        return {
            "camera_id": empty_i,
            "pixel_id": empty_i,
            "detector_id": empty_i,
            "direction_id": empty_i,
            "ray_id": empty_i,
            "rb_x": empty_f,
            "rb_y": empty_f,
            "rb_z": empty_f,
            "theta": empty_f,
            "phi": empty_f,
            "dir_x": empty_f,
            "dir_y": empty_f,
            "dir_z": empty_f,
            "normal_x": empty_f,
            "normal_y": empty_f,
            "normal_z": empty_f,
            "surface_id": empty_i,
            "direction_u": empty_f,
            "direction_v": empty_f,
            "wavelength_nm": empty_f,
            "preset_name": empty_s,
            "case_name": empty_s,
            "observation_mode": empty_s,
            "query_coords": np.empty((0, 5), dtype=np.float64),
        }

    ray_table = {
        "camera_id": np.concatenate(detector_ids),
        "pixel_id": np.concatenate(direction_ids),
        "detector_id": np.concatenate(detector_ids),
        "direction_id": np.concatenate(direction_ids),
        "ray_id": np.concatenate(ray_ids),
        "rb_x": np.concatenate(rb_x),
        "rb_y": np.concatenate(rb_y),
        "rb_z": np.concatenate(rb_z),
        "theta": np.concatenate(theta_list),
        "phi": np.concatenate(phi_list),
        "dir_x": np.concatenate(dir_x),
        "dir_y": np.concatenate(dir_y),
        "dir_z": np.concatenate(dir_z),
        "normal_x": np.concatenate(normal_x),
        "normal_y": np.concatenate(normal_y),
        "normal_z": np.concatenate(normal_z),
        "surface_id": np.concatenate(surface_ids),
        "direction_u": np.concatenate(direction_u),
        "direction_v": np.concatenate(direction_v),
        "wavelength_nm": (
            np.concatenate(wavelength_list)
            if wavelength_list
            else np.full(np.concatenate(detector_ids).shape[0], np.nan, dtype=np.float64)
        ),
        "preset_name": np.concatenate(preset_names),
        "case_name": np.concatenate(case_names),
        "observation_mode": np.concatenate(observation_modes),
    }
    ray_table["query_coords"] = np.column_stack(
        [
            ray_table["rb_x"],
            ray_table["rb_y"],
            ray_table["rb_z"],
            ray_table["theta"],
            ray_table["phi"],
        ]
    )
    return ray_table
