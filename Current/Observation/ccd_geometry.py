# New file for: Chapter5_MultiCCD_PINN Stage 1C.A
"""Restricted Stage 1C first-pass CCD observation geometry.

This module assumes the computational domain is the unit cube ``[0, 1]^3`` and
uses a simple pinhole-style camera model. Its purpose is not to reconstruct the
doctoral workflow's unpublished effective-direction filtering, but to produce a
clear observation contract:

- one pixel center -> one candidate measurement ray
- one accepted boundary hit -> one observation row
- one observation row -> one ``(r_b, s)`` query for the forward model

The stored direction ``s`` is the outgoing boundary-to-camera direction so that
the resulting row aligns with the Chapter 5 observable ``I_obs(r_b, s)`` with
``s · n > 0``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """Normalize one or more vectors and raise on zero norm."""
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 1.0e-12):
        raise ValueError("Encountered a zero-length vector during normalization.")
    return vectors / norms


def _string_column(value: str, size: int) -> np.ndarray:
    """Return a fixed-width unicode array filled with one string value."""
    return np.full(size, value, dtype=f"<U{max(1, len(value))}")


@dataclass(frozen=True)
class CameraConfig:
    """Simple pinhole camera configuration for Chapter 5 scaffold work."""

    camera_id: int
    position: tuple[float, float, float]
    look_dir: tuple[float, float, float]
    resolution_nx: int
    resolution_ny: int
    fov_deg: float
    up_dir: tuple[float, float, float] = (0.0, 0.0, 1.0)
    notes: str = "Chapter 5 scaffold camera."


@dataclass(frozen=True)
class RaySample:
    """One accepted observation row expressed in query-ready form."""

    camera_id: int
    pixel_id: int
    ray_id: int
    rb_x: float
    rb_y: float
    rb_z: float
    theta: float
    phi: float
    dir_x: float
    dir_y: float
    dir_z: float
    wavelength_nm: float
    preset_name: str
    case_name: str


def generate_pixel_centers(resolution_nx: int, resolution_ny: int) -> np.ndarray:
    """Generate pixel-center coordinates on a normalized image plane."""
    if resolution_nx <= 0 or resolution_ny <= 0:
        raise ValueError("Camera resolution must be positive in both dimensions.")
    x = ((np.arange(resolution_nx, dtype=np.float64) + 0.5) / resolution_nx) * 2.0 - 1.0
    y = 1.0 - ((np.arange(resolution_ny, dtype=np.float64) + 0.5) / resolution_ny) * 2.0
    xx, yy = np.meshgrid(x, y, indexing="xy")
    return np.column_stack([xx.reshape(-1), yy.reshape(-1)])


def pixel_grid_to_camera_rays(
    pixel_centers: np.ndarray, fov_deg: float, aspect_ratio: float = 1.0
) -> np.ndarray:
    """Map image-plane pixel centers into unit camera-frame ray directions."""
    pixel_centers = np.asarray(pixel_centers, dtype=np.float64)
    if pixel_centers.ndim != 2 or pixel_centers.shape[1] != 2:
        raise ValueError("pixel_centers must have shape [N, 2].")
    if fov_deg <= 0.0 or fov_deg >= 180.0:
        raise ValueError("fov_deg must lie between 0 and 180 degrees.")

    tan_half_fov = np.tan(np.deg2rad(fov_deg) * 0.5)
    x = pixel_centers[:, 0] * tan_half_fov * aspect_ratio
    y = pixel_centers[:, 1] * tan_half_fov
    z = np.ones_like(x)
    rays = np.column_stack([x, y, z])
    return _normalize_vectors(rays)


def camera_rays_to_world(camera: CameraConfig, ray_dirs_camera: np.ndarray) -> np.ndarray:
    """Rotate camera-frame rays into world coordinates."""
    ray_dirs_camera = np.asarray(ray_dirs_camera, dtype=np.float64)
    if ray_dirs_camera.ndim != 2 or ray_dirs_camera.shape[1] != 3:
        raise ValueError("ray_dirs_camera must have shape [N, 3].")

    forward = _normalize_vectors(np.asarray(camera.look_dir, dtype=np.float64))[0]
    up_guess = _normalize_vectors(np.asarray(camera.up_dir, dtype=np.float64))[0]
    right = np.cross(forward, up_guess)
    if np.linalg.norm(right) <= 1.0e-12:
        fallback_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(np.dot(forward, fallback_up)) > 0.99:
            fallback_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        right = np.cross(forward, fallback_up)
    right = _normalize_vectors(right)[0]
    true_up = _normalize_vectors(np.cross(right, forward))[0]

    rotation = np.stack([right, true_up, forward], axis=1)
    world_dirs = ray_dirs_camera @ rotation.T
    return _normalize_vectors(world_dirs)


def ray_box_intersection_unit_cube(
    ray_origins: np.ndarray, ray_directions: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Intersect rays with the unit cube and return hit flags plus entry/exit data."""
    ray_origins = np.asarray(ray_origins, dtype=np.float64)
    ray_directions = np.asarray(ray_directions, dtype=np.float64)
    if ray_origins.shape != ray_directions.shape or ray_origins.shape[1] != 3:
        raise ValueError("ray_origins and ray_directions must both have shape [N, 3].")

    directions = _normalize_vectors(ray_directions)
    origins = ray_origins
    near_zero = np.abs(directions) <= 1.0e-12

    inv_dir = np.empty_like(directions)
    inv_dir[~near_zero] = 1.0 / directions[~near_zero]
    inv_dir[near_zero] = np.inf

    t1 = (0.0 - origins) * inv_dir
    t2 = (1.0 - origins) * inv_dir
    t_min = np.minimum(t1, t2)
    t_max = np.maximum(t1, t2)

    outside_parallel = near_zero & ((origins < 0.0) | (origins > 1.0))
    hit_mask = ~np.any(outside_parallel, axis=1)

    t_enter = np.max(np.where(near_zero, -np.inf, t_min), axis=1)
    t_exit = np.min(np.where(near_zero, np.inf, t_max), axis=1)
    hit_mask &= t_exit >= np.maximum(t_enter, 0.0)

    entry_points = np.full_like(origins, np.nan, dtype=np.float64)
    safe_entry = np.where(t_enter < 0.0, 0.0, t_enter)
    entry_points[hit_mask] = origins[hit_mask] + safe_entry[hit_mask, None] * directions[hit_mask]
    return hit_mask, entry_points, t_enter, t_exit


def boundary_normals_unit_cube(
    entry_points: np.ndarray, camera_to_scene_dirs: np.ndarray, tol: float = 1.0e-8
) -> tuple[np.ndarray, np.ndarray]:
    """Determine outward normals and surface ids for unit-cube boundary hits."""
    entry_points = np.asarray(entry_points, dtype=np.float64)
    camera_to_scene_dirs = _normalize_vectors(camera_to_scene_dirs)
    if entry_points.shape != camera_to_scene_dirs.shape or entry_points.shape[1] != 3:
        raise ValueError(
            "entry_points and camera_to_scene_dirs must both have shape [N, 3]."
        )

    normals = np.zeros_like(entry_points)
    surface_id = np.full(entry_points.shape[0], -1, dtype=np.int64)
    candidate_normals = (
        (0, 0.0, np.array([-1.0, 0.0, 0.0], dtype=np.float64)),
        (1, 1.0, np.array([1.0, 0.0, 0.0], dtype=np.float64)),
        (2, 0.0, np.array([0.0, -1.0, 0.0], dtype=np.float64)),
        (3, 1.0, np.array([0.0, 1.0, 0.0], dtype=np.float64)),
        (4, 0.0, np.array([0.0, 0.0, -1.0], dtype=np.float64)),
        (5, 1.0, np.array([0.0, 0.0, 1.0], dtype=np.float64)),
    )

    for idx, (point, inward_dir) in enumerate(zip(entry_points, camera_to_scene_dirs)):
        candidates: list[tuple[int, np.ndarray]] = []
        if abs(point[0] - 0.0) <= tol:
            candidates.append((0, candidate_normals[0][2]))
        if abs(point[0] - 1.0) <= tol:
            candidates.append((1, candidate_normals[1][2]))
        if abs(point[1] - 0.0) <= tol:
            candidates.append((2, candidate_normals[2][2]))
        if abs(point[1] - 1.0) <= tol:
            candidates.append((3, candidate_normals[3][2]))
        if abs(point[2] - 0.0) <= tol:
            candidates.append((4, candidate_normals[4][2]))
        if abs(point[2] - 1.0) <= tol:
            candidates.append((5, candidate_normals[5][2]))

        if not candidates:
            raise ValueError(f"Boundary point is not on the unit-cube surface: {point}")

        best_surface_id = None
        best_normal = None
        best_score = np.inf
        for candidate_surface_id, candidate_normal in candidates:
            score = float(np.dot(inward_dir, candidate_normal))
            if score < best_score:
                best_surface_id = candidate_surface_id
                best_normal = candidate_normal
                best_score = score

        surface_id[idx] = int(best_surface_id)
        normals[idx] = np.asarray(best_normal, dtype=np.float64)

    return normals, surface_id


def cartesian_to_theta_phi(directions_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert unit vectors to spherical ``theta`` and ``phi``."""
    directions_xyz = _normalize_vectors(directions_xyz)
    theta = np.arccos(np.clip(directions_xyz[:, 2], -1.0, 1.0))
    phi = np.mod(np.arctan2(directions_xyz[:, 1], directions_xyz[:, 0]), 2.0 * np.pi)
    return theta, phi


def build_ccd_observation_set(
    cameras: list[CameraConfig],
    *,
    wavelength_nm: float | None = None,
    preset_name: str = "",
    case_name: str = "",
) -> dict[str, object]:
    """Build a measurement-major observation set for one or more CCD cameras.

    The returned direction fields correspond to the outgoing boundary-to-camera
    direction ``s``. This is the quantity that should be queried against the
    forward model for restricted Stage 1C first-pass observation synthesis.
    """
    camera_ids: list[np.ndarray] = []
    pixel_ids: list[np.ndarray] = []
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
    samples: list[RaySample] = []
    ray_offset = 0

    for camera in cameras:
        pixel_centers = generate_pixel_centers(camera.resolution_nx, camera.resolution_ny)
        camera_dirs = pixel_grid_to_camera_rays(
            pixel_centers,
            fov_deg=camera.fov_deg,
            aspect_ratio=float(camera.resolution_nx) / float(camera.resolution_ny),
        )
        world_dirs_inward = camera_rays_to_world(camera, camera_dirs)
        origins = np.repeat(
            np.asarray(camera.position, dtype=np.float64).reshape(1, 3),
            world_dirs_inward.shape[0],
            axis=0,
        )
        hit_mask, entry_points, _, _ = ray_box_intersection_unit_cube(origins, world_dirs_inward)
        if not np.any(hit_mask):
            continue

        pixel_index = np.arange(world_dirs_inward.shape[0], dtype=np.int64)[hit_mask]
        dirs_inward = world_dirs_inward[hit_mask]
        points_hit = entry_points[hit_mask]
        normals, surface_id = boundary_normals_unit_cube(points_hit, dirs_inward)
        dirs_outward = -dirs_inward
        valid_mask = np.einsum("ij,ij->i", dirs_outward, normals) > 1.0e-10
        if not np.any(valid_mask):
            continue

        pixel_index = pixel_index[valid_mask]
        dirs_outward = dirs_outward[valid_mask]
        points_hit = points_hit[valid_mask]
        normals = normals[valid_mask]
        surface_id = surface_id[valid_mask]
        theta, phi = cartesian_to_theta_phi(dirs_outward)
        local_ray_id = np.arange(ray_offset, ray_offset + pixel_index.shape[0], dtype=np.int64)
        ray_offset += pixel_index.shape[0]

        camera_ids.append(np.full(pixel_index.shape, camera.camera_id, dtype=np.int64))
        pixel_ids.append(pixel_index)
        ray_ids.append(local_ray_id)
        rb_x.append(points_hit[:, 0])
        rb_y.append(points_hit[:, 1])
        rb_z.append(points_hit[:, 2])
        theta_list.append(theta)
        phi_list.append(phi)
        dir_x.append(dirs_outward[:, 0])
        dir_y.append(dirs_outward[:, 1])
        dir_z.append(dirs_outward[:, 2])
        normal_x.append(normals[:, 0])
        normal_y.append(normals[:, 1])
        normal_z.append(normals[:, 2])
        surface_ids.append(surface_id)
        if wavelength_nm is not None:
            wavelength_list.append(
                np.full(pixel_index.shape, float(wavelength_nm), dtype=np.float64)
            )
        preset_names.append(_string_column(preset_name, pixel_index.shape[0]))
        case_names.append(_string_column(case_name, pixel_index.shape[0]))

        for local_idx, (row_idx, point, direction, angle_theta, angle_phi) in enumerate(
            zip(local_ray_id, points_hit, dirs_outward, theta, phi)
        ):
            samples.append(
                RaySample(
                    camera_id=int(camera.camera_id),
                    pixel_id=int(pixel_index[local_idx]),
                    ray_id=int(row_idx),
                    rb_x=float(point[0]),
                    rb_y=float(point[1]),
                    rb_z=float(point[2]),
                    theta=float(angle_theta),
                    phi=float(angle_phi),
                    dir_x=float(direction[0]),
                    dir_y=float(direction[1]),
                    dir_z=float(direction[2]),
                    wavelength_nm=float(wavelength_nm) if wavelength_nm is not None else np.nan,
                    preset_name=preset_name,
                    case_name=case_name,
                )
            )

    if not samples:
        empty_f = np.empty((0,), dtype=np.float64)
        empty_i = np.empty((0,), dtype=np.int64)
        empty_s = np.empty((0,), dtype="<U1")
        return {
            "camera_id": empty_i,
            "pixel_id": empty_i,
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
            "wavelength_nm": empty_f,
            "preset_name": empty_s,
            "case_name": empty_s,
            "query_coords": np.empty((0, 5), dtype=np.float64),
            "samples": [],
        }

    ray_table = {
        "camera_id": np.concatenate(camera_ids),
        "pixel_id": np.concatenate(pixel_ids),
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
        "wavelength_nm": (
            np.concatenate(wavelength_list)
            if wavelength_list
            else np.full(len(samples), np.nan, dtype=np.float64)
        ),
        "preset_name": np.concatenate(preset_names),
        "case_name": np.concatenate(case_names),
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
    ray_table["samples"] = samples
    return ray_table
