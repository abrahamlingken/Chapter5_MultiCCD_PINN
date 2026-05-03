# New file for: Chapter5_MultiCCD_PINN scaffold
"""Observation-layer helpers for Chapter 5."""

from .ccd_geometry import (
    CameraConfig,
    RaySample,
    build_ccd_observation_set,
    camera_rays_to_world,
    generate_pixel_centers,
    pixel_grid_to_camera_rays,
    ray_box_intersection_unit_cube,
)
from .noise_models import add_multiplicative_gaussian_noise, save_measurement_pair

__all__ = [
    "CameraConfig",
    "RaySample",
    "add_multiplicative_gaussian_noise",
    "build_ccd_observation_set",
    "camera_rays_to_world",
    "generate_pixel_centers",
    "pixel_grid_to_camera_rays",
    "ray_box_intersection_unit_cube",
    "save_measurement_pair",
]
