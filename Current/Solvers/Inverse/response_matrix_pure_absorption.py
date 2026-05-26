# New file for: Chapter5_MultiCCD_PINN boundary-detector inverse scaffold
"""Pure-absorption response-matrix helpers for detector-point inversion.

This module provides a first 3D Chapter 5 response-matrix scaffold:

- observations live on boundary detector points plus sampled outgoing directions
- the medium is discretized into uniform voxels on the unit cube
- for each observation row, the reverse ray is traced through the voxel grid
- a dense matrix ``A`` is assembled so that ``b = A @ x`` where ``x`` is a
  voxelwise blackbody-radiance field (or any compatible source proxy)

The implementation is intentionally restricted to the no-scattering,
known-constant-kappa case. It is a deterministic 3D analogue of the MATLAB
package's response-matrix idea, not a Monte-Carlo reproduction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from Current.Utils.path_length_geometry import backward_path_length_unit_cube


@dataclass(frozen=True)
class UniformVoxelGrid:
    nx: int
    ny: int
    nz: int
    dx: float
    dy: float
    dz: float
    centers_xyz: np.ndarray

    @property
    def n_cells(self) -> int:
        return int(self.nx * self.ny * self.nz)


def build_uniform_voxel_grid(nx: int, ny: int, nz: int) -> UniformVoxelGrid:
    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError("Uniform voxel grid sizes must be positive.")
    dx = 1.0 / float(nx)
    dy = 1.0 / float(ny)
    dz = 1.0 / float(nz)
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * dy
    zs = (np.arange(nz, dtype=np.float64) + 0.5) * dz
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="xy")
    centers = np.column_stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)])
    return UniformVoxelGrid(nx=nx, ny=ny, nz=nz, dx=dx, dy=dy, dz=dz, centers_xyz=centers)


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-14:
        raise ValueError("Encountered a zero-length direction vector.")
    return vector / norm


def _linear_index(ix: int, iy: int, iz: int, grid: UniformVoxelGrid) -> int:
    return int(ix + grid.nx * (iy + grid.ny * iz))


def _trace_segments_for_row(
    boundary_point: np.ndarray,
    outgoing_direction: np.ndarray,
    grid: UniformVoxelGrid,
    *,
    eps: float = 1.0e-10,
    tol: float = 1.0e-12,
) -> list[tuple[int, float, float]]:
    point = np.asarray(boundary_point, dtype=np.float64).reshape(1, 3)
    direction = _normalize(np.asarray(outgoing_direction, dtype=np.float64))
    total_length = float(backward_path_length_unit_cube(point, direction.reshape(1, 3))[0])
    if total_length <= eps:
        return []

    inward = -direction
    start = point.reshape(3) + inward * eps
    start = np.clip(start, 0.0, 1.0 - eps)
    remaining = max(total_length - eps, 0.0)
    if remaining <= tol:
        return []

    hx, hy, hz = grid.dx, grid.dy, grid.dz
    ix = min(grid.nx - 1, max(0, int(np.floor(start[0] / hx))))
    iy = min(grid.ny - 1, max(0, int(np.floor(start[1] / hy))))
    iz = min(grid.nz - 1, max(0, int(np.floor(start[2] / hz))))

    step_x = 1 if inward[0] > tol else (-1 if inward[0] < -tol else 0)
    step_y = 1 if inward[1] > tol else (-1 if inward[1] < -tol else 0)
    step_z = 1 if inward[2] > tol else (-1 if inward[2] < -tol else 0)

    def _axis_params(start_coord: float, index: int, step: int, spacing: float, direction_component: float):
        if step == 0:
            return np.inf, np.inf
        boundary = (index + 1) * spacing if step > 0 else index * spacing
        t_max = (boundary - start_coord) / direction_component
        t_delta = spacing / abs(direction_component)
        return float(max(t_max, 0.0)), float(t_delta)

    t_max_x, t_delta_x = _axis_params(start[0], ix, step_x, hx, inward[0])
    t_max_y, t_delta_y = _axis_params(start[1], iy, step_y, hy, inward[1])
    t_max_z, t_delta_z = _axis_params(start[2], iz, step_z, hz, inward[2])

    traveled = 0.0
    segments: list[tuple[int, float, float]] = []
    while traveled < remaining - tol:
        next_t = min(t_max_x, t_max_y, t_max_z, remaining)
        if next_t <= traveled + tol:
            next_t = min(traveled + min(t_delta_x, t_delta_y, t_delta_z, 1.0), remaining)
        if next_t <= traveled + tol:
            break

        l_in = traveled + eps
        l_out = next_t + eps
        segments.append((_linear_index(ix, iy, iz, grid), l_in, l_out))
        traveled = next_t
        if traveled >= remaining - tol:
            break

        if abs(t_max_x - next_t) <= tol:
            ix += step_x
            t_max_x += t_delta_x
        if abs(t_max_y - next_t) <= tol:
            iy += step_y
            t_max_y += t_delta_y
        if abs(t_max_z - next_t) <= tol:
            iz += step_z
            t_max_z += t_delta_z

        if not (0 <= ix < grid.nx and 0 <= iy < grid.ny and 0 <= iz < grid.nz):
            break

    return segments


def build_dense_response_matrix(
    observation: dict[str, np.ndarray],
    *,
    nx: int,
    ny: int,
    nz: int,
    kappa: float,
) -> tuple[np.ndarray, UniformVoxelGrid]:
    if float(kappa) <= 0.0:
        raise ValueError("kappa must be positive for the pure-absorption response matrix.")
    grid = build_uniform_voxel_grid(nx, ny, nz)
    rb = np.column_stack(
        [
            np.asarray(observation["rb_x"], dtype=np.float64),
            np.asarray(observation["rb_y"], dtype=np.float64),
            np.asarray(observation["rb_z"], dtype=np.float64),
        ]
    )
    directions = np.column_stack(
        [
            np.asarray(observation["dir_x"], dtype=np.float64),
            np.asarray(observation["dir_y"], dtype=np.float64),
            np.asarray(observation["dir_z"], dtype=np.float64),
        ]
    )
    matrix = np.zeros((rb.shape[0], grid.n_cells), dtype=np.float64)
    kappa_value = float(kappa)
    for row_idx in range(rb.shape[0]):
        segments = _trace_segments_for_row(rb[row_idx], directions[row_idx], grid)
        for cell_idx, l_in, l_out in segments:
            weight = np.exp(-kappa_value * l_in) - np.exp(-kappa_value * l_out)
            matrix[row_idx, cell_idx] += float(weight)
    return matrix, grid


def simulate_measurements(
    response_matrix: np.ndarray,
    ib_field_flat: np.ndarray,
) -> np.ndarray:
    matrix = np.asarray(response_matrix, dtype=np.float64)
    ib_field = np.asarray(ib_field_flat, dtype=np.float64).reshape(-1)
    if matrix.shape[1] != ib_field.shape[0]:
        raise ValueError("Response matrix column count must match ib_field_flat length.")
    return np.asarray(matrix @ ib_field, dtype=np.float64).reshape(-1)


def reconstruct_ib_field_pseudoinverse(
    response_matrix: np.ndarray,
    measurements: np.ndarray,
    *,
    rcond: float = 1.0e-8,
) -> np.ndarray:
    matrix = np.asarray(response_matrix, dtype=np.float64)
    vector = np.asarray(measurements, dtype=np.float64).reshape(-1)
    if matrix.shape[0] != vector.shape[0]:
        raise ValueError("Measurement length must match response-matrix row count.")
    pseudo_inverse = np.linalg.pinv(matrix, rcond=float(rcond))
    return np.asarray(pseudo_inverse @ vector, dtype=np.float64).reshape(-1)


def reconstruction_error_summary(
    reconstructed: np.ndarray,
    reference: np.ndarray,
) -> dict[str, float]:
    pred = np.asarray(reconstructed, dtype=np.float64).reshape(-1)
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    if pred.shape != ref.shape:
        raise ValueError("reconstructed and reference must share the same shape.")
    delta = pred - ref
    ref_norm = float(np.linalg.norm(ref))
    return {
        "mean_abs_diff": float(np.mean(np.abs(delta))),
        "max_abs_diff": float(np.max(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(np.square(delta)))),
        "relative_l2": float(np.linalg.norm(delta) / ref_norm) if ref_norm > 1.0e-12 else 0.0,
    }
