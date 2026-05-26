"""Measurement loading helpers for Chapter 5 joint inverse experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from Current.Utils.io_formats import load_json, load_ray_table_npz
from Current.Utils.paths import get_artifacts_dir

FORWARD_PINN_REFERENCE_NAMES = {
    "REF_FORWARD_PINN_DATASET",
    "REF_SCATTERING_FORWARD_PINN",
}
SUPPORTED_INVERSE_NOISE_MODELS = (
    "relative_gaussian",
    "gao_multiplicative",
    "iid_multiplicative_gaussian",
    "single_camera_gain",
    "multi_camera_gain",
    "all_camera_gain",
)


@dataclass(frozen=True)
class InverseMeasurementBundle:
    """Container for detector measurements used by the joint inverse trainer."""

    case_name: str
    preset_name: str
    reference_name: str
    ray_table: dict[str, np.ndarray]
    query_coords: np.ndarray
    measurements_clean: np.ndarray
    measurements_used: np.ndarray
    noise_level: float
    noise_seed: int
    noise_model: str
    metadata: dict[str, object]
    measurement_dir: Path


def resolve_reference_measurement_dir(
    *,
    case_name: str,
    preset_name: str,
    reference_name: str,
    artifacts_dir: Path | None = None,
) -> Path:
    root = Path(artifacts_dir) if artifacts_dir is not None else get_artifacts_dir()
    return root / "Forward_Reference" / case_name / preset_name / reference_name


def resolve_forward_pinn_measurement_dir(
    *,
    case_name: str,
    preset_name: str,
    artifacts_dir: Path | None = None,
) -> Path:
    root = Path(artifacts_dir) if artifacts_dir is not None else get_artifacts_dir()
    return root / "CCD_Synthetic" / case_name / preset_name


def _relative_noise(
    values: np.ndarray,
    *,
    noise_level: float,
    noise_seed: int,
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if noise_level <= 0.0:
        return array.copy()
    rng = np.random.default_rng(int(noise_seed))
    perturbation = rng.normal(loc=0.0, scale=float(noise_level), size=array.shape)
    return array * (1.0 + perturbation)


def _gao_multiplicative_noise(
    values: np.ndarray,
    *,
    noise_level: float,
    noise_seed: int,
) -> np.ndarray:
    """Apply the Gao-style multiplicative measurement noise convention.

    This follows the project-side MATLAB/Gao reconstruction convention used in
    ``Current.Observation.noise_models.add_multiplicative_gaussian_noise``:

        I_mea = I_exa * (1 + mu * sigma / 2.576),  mu ~ N(0, 1)

    If ``noise_level >= 1``, it is interpreted as a percentage value.  Thus
    ``noise_level=1`` means 1%, while ``noise_level=0.01`` is also accepted as
    a 1% fractional value.
    """

    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if noise_level <= 0.0:
        return array.copy()
    sigma_fraction = float(noise_level)
    if sigma_fraction >= 1.0:
        sigma_fraction /= 100.0
    rng = np.random.default_rng(int(noise_seed))
    perturbation = rng.standard_normal(size=array.shape)
    return array * (1.0 + perturbation * sigma_fraction / 2.576)


def _percent_or_fraction(value: float) -> float:
    fraction = float(value)
    if abs(fraction) >= 1.0:
        fraction /= 100.0
    return fraction


def _iid_multiplicative_gaussian_noise(
    values: np.ndarray,
    *,
    noise_level: float,
    noise_seed: int,
    clip_sigma: float = 3.0,
) -> tuple[np.ndarray, dict[str, object]]:
    """Apply independent zero-mean multiplicative Gaussian noise per ray.

    ``noise_level=20`` and ``noise_level=0.20`` both mean sigma=20%.  The
    Gaussian draw is clipped symmetrically to keep very rare outliers from
    dominating a finite inverse run while preserving zero mean in expectation.
    """

    array = np.asarray(values, dtype=np.float64).reshape(-1)
    sigma_fraction = _percent_or_fraction(float(noise_level))
    if sigma_fraction < 0.0:
        raise ValueError("iid_multiplicative_gaussian requires noise_level >= 0.")
    if sigma_fraction <= 0.0:
        return array.copy(), {
            "iid_multiplicative_gaussian_sigma_fraction": float(sigma_fraction),
            "iid_multiplicative_gaussian_clip_sigma": float(clip_sigma),
            "iid_multiplicative_gaussian_sample_mean_fraction": 0.0,
            "iid_multiplicative_gaussian_sample_std_fraction": 0.0,
            "iid_multiplicative_gaussian_sample_min_fraction": 0.0,
            "iid_multiplicative_gaussian_sample_max_fraction": 0.0,
            "iid_multiplicative_gaussian_clipped_count": 0,
            "iid_multiplicative_gaussian_nonpositive_factor_count": 0,
        }
    rng = np.random.default_rng(int(noise_seed))
    raw_fraction = rng.normal(loc=0.0, scale=float(sigma_fraction), size=array.shape)
    limit = float(abs(clip_sigma) * sigma_fraction)
    perturbation = np.clip(raw_fraction, -limit, limit)
    factor = 1.0 + perturbation
    nonpositive_count = int(np.count_nonzero(factor <= 0.0))
    if nonpositive_count:
        factor = np.maximum(factor, 0.0)
    metadata = {
        "iid_multiplicative_gaussian_sigma_fraction": float(sigma_fraction),
        "iid_multiplicative_gaussian_clip_sigma": float(clip_sigma),
        "iid_multiplicative_gaussian_sample_mean_fraction": float(np.mean(perturbation)),
        "iid_multiplicative_gaussian_sample_std_fraction": float(np.std(perturbation)),
        "iid_multiplicative_gaussian_sample_min_fraction": float(np.min(perturbation)),
        "iid_multiplicative_gaussian_sample_max_fraction": float(np.max(perturbation)),
        "iid_multiplicative_gaussian_clipped_count": int(
            np.count_nonzero(raw_fraction != perturbation)
        ),
        "iid_multiplicative_gaussian_nonpositive_factor_count": nonpositive_count,
    }
    return array * factor, metadata


def _single_camera_gain_noise(
    values: np.ndarray,
    *,
    ray_table: dict[str, np.ndarray],
    noise_level: float,
    camera_index: int,
) -> np.ndarray:
    """Apply a deterministic gain error to one detector/camera only.

    ``noise_level=20`` and ``noise_level=0.20`` both mean +20% gain for the
    selected zero-based ``camera_id`` rows. Negative values model under-gain.
    """

    array = np.asarray(values, dtype=np.float64).reshape(-1).copy()
    if noise_level == 0.0:
        return array
    if "camera_id" not in ray_table:
        raise KeyError("single_camera_gain noise requires 'camera_id' in the ray table.")
    camera_ids = np.asarray(ray_table["camera_id"]).reshape(-1)
    if camera_ids.shape[0] != array.shape[0]:
        raise ValueError(
            "single_camera_gain noise expected camera_id count to match measurement count: "
            f"{camera_ids.shape[0]} != {array.shape[0]}"
        )
    gain_fraction = _percent_or_fraction(float(noise_level))
    if gain_fraction <= -1.0:
        raise ValueError("single_camera_gain requires noise_level > -100%.")
    mask = camera_ids == int(camera_index)
    if not np.any(mask):
        available = sorted(int(v) for v in np.unique(camera_ids))
        raise ValueError(
            f"single_camera_gain camera_index={int(camera_index)} did not match any rays. "
            f"Available zero-based camera_id values: {available}"
        )
    array[mask] *= 1.0 + gain_fraction
    return array


def _multi_camera_gain_noise(
    values: np.ndarray,
    *,
    ray_table: dict[str, np.ndarray],
    noise_level: float,
    noise_seed: int,
) -> tuple[np.ndarray, dict[int, float]]:
    """Apply one independent deterministic gain draw per camera/detector.

    The per-camera gain convention mirrors the Gao noise scaling but samples
    once per ``camera_id`` instead of once per ray:

        I_mea(camera c) = I_clean(camera c) * (1 + mu_c * sigma / 2.576)

    This isolates camera-calibration errors from pixel/ray white noise.
    """

    array = np.asarray(values, dtype=np.float64).reshape(-1).copy()
    if noise_level == 0.0:
        return array, {}
    if "camera_id" not in ray_table:
        raise KeyError("multi_camera_gain noise requires 'camera_id' in the ray table.")
    camera_ids = np.asarray(ray_table["camera_id"]).reshape(-1)
    if camera_ids.shape[0] != array.shape[0]:
        raise ValueError(
            "multi_camera_gain noise expected camera_id count to match measurement count: "
            f"{camera_ids.shape[0]} != {array.shape[0]}"
        )
    sigma_fraction = _percent_or_fraction(float(noise_level))
    rng = np.random.default_rng(int(noise_seed))
    gains: dict[int, float] = {}
    for camera_id in sorted(int(v) for v in np.unique(camera_ids)):
        gain_fraction = float(rng.standard_normal() * sigma_fraction / 2.576)
        if gain_fraction <= -1.0:
            gain_fraction = -0.999
        gains[camera_id] = gain_fraction
        array[camera_ids == camera_id] *= 1.0 + gain_fraction
    return array, gains


def _all_camera_gain_noise(
    values: np.ndarray,
    *,
    noise_level: float,
) -> np.ndarray:
    """Apply one global deterministic gain to every detector ray."""

    array = np.asarray(values, dtype=np.float64).reshape(-1).copy()
    if noise_level == 0.0:
        return array
    gain_fraction = _percent_or_fraction(float(noise_level))
    if gain_fraction <= -1.0:
        raise ValueError("all_camera_gain requires noise_level > -100%.")
    return array * (1.0 + gain_fraction)


def _apply_inverse_noise(
    values: np.ndarray,
    *,
    ray_table: dict[str, np.ndarray],
    noise_level: float,
    noise_seed: int,
    noise_model: str,
    single_camera_gain_camera_index: int = 0,
) -> tuple[np.ndarray, dict[str, object]]:
    if noise_model not in SUPPORTED_INVERSE_NOISE_MODELS:
        valid = ", ".join(SUPPORTED_INVERSE_NOISE_MODELS)
        raise ValueError(f"Unsupported inverse noise model '{noise_model}'. Valid values: {valid}")
    if noise_model == "gao_multiplicative":
        return (
            _gao_multiplicative_noise(
                values,
                noise_level=float(noise_level),
                noise_seed=int(noise_seed),
            ),
            {},
        )
    if noise_model == "iid_multiplicative_gaussian":
        return _iid_multiplicative_gaussian_noise(
            values,
            noise_level=float(noise_level),
            noise_seed=int(noise_seed),
        )
    if noise_model == "single_camera_gain":
        return (
            _single_camera_gain_noise(
                values,
                ray_table=ray_table,
                noise_level=float(noise_level),
                camera_index=int(single_camera_gain_camera_index),
            ),
            {},
        )
    if noise_model == "multi_camera_gain":
        measurements, gains = _multi_camera_gain_noise(
            values,
            ray_table=ray_table,
            noise_level=float(noise_level),
            noise_seed=int(noise_seed),
        )
        return measurements, {"multi_camera_gain_fractions_by_camera": gains}
    if noise_model == "all_camera_gain":
        return (
            _all_camera_gain_noise(
                values,
                noise_level=float(noise_level),
            ),
            {},
        )
    return (
        _relative_noise(
            values,
            noise_level=float(noise_level),
            noise_seed=int(noise_seed),
        ),
        {},
    )


def load_inverse_measurement_bundle(
    *,
    case_name: str,
    preset_name: str,
    reference_name: str,
    noise_level: float = 0.0,
    noise_seed: int = 123,
    noise_model: str = "relative_gaussian",
    single_camera_gain_camera_index: int = 0,
    artifacts_dir: Path | None = None,
) -> InverseMeasurementBundle:
    use_forward_pinn_dataset = False
    measurement_dir = resolve_reference_measurement_dir(
        case_name=case_name,
        preset_name=preset_name,
        reference_name=reference_name,
        artifacts_dir=artifacts_dir,
    )
    ray_table_path = measurement_dir / "ray_table.npz"
    i_ref_path = measurement_dir / "I_ref.npy"
    metadata_path = measurement_dir / "reference_summary.json"
    if (
        (not ray_table_path.exists() or not i_ref_path.exists())
        and str(reference_name) in FORWARD_PINN_REFERENCE_NAMES
    ):
        measurement_dir = resolve_forward_pinn_measurement_dir(
            case_name=case_name,
            preset_name=preset_name,
            artifacts_dir=artifacts_dir,
        )
        ray_table_path = measurement_dir / "ray_table.npz"
        i_ref_path = measurement_dir / "I_exa.npy"
        metadata_path = measurement_dir / "dataset_summary.json"
        use_forward_pinn_dataset = True
        if not metadata_path.exists() and (measurement_dir / "metadata.json").exists():
            metadata_path = measurement_dir / "metadata.json"
    if not ray_table_path.exists():
        raise FileNotFoundError(f"Missing ray table: {ray_table_path}")
    if not i_ref_path.exists():
        expected = (
            "forward-PINN measurement file"
            if use_forward_pinn_dataset
            else "independent reference radiance file"
        )
        raise FileNotFoundError(f"Missing {expected}: {i_ref_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing measurement metadata: {metadata_path}")

    ray_table = load_ray_table_npz(ray_table_path)
    if "query_coords" in ray_table:
        query_coords = np.asarray(ray_table["query_coords"], dtype=np.float64)
    else:
        query_coords = np.column_stack(
            [
                np.asarray(ray_table["rb_x"], dtype=np.float64),
                np.asarray(ray_table["rb_y"], dtype=np.float64),
                np.asarray(ray_table["rb_z"], dtype=np.float64),
                np.asarray(ray_table["theta"], dtype=np.float64),
                np.asarray(ray_table["phi"], dtype=np.float64),
            ]
        )

    measurements_clean = np.asarray(np.load(i_ref_path), dtype=np.float64).reshape(-1)
    measurements_used, noise_extra_metadata = _apply_inverse_noise(
        measurements_clean,
        ray_table=ray_table,
        noise_level=float(noise_level),
        noise_seed=int(noise_seed),
        noise_model=str(noise_model),
        single_camera_gain_camera_index=int(single_camera_gain_camera_index),
    )
    metadata = dict(load_json(metadata_path))
    noise_delta = measurements_used - measurements_clean
    clean_norm = float(np.linalg.norm(measurements_clean))
    delta_norm = float(np.linalg.norm(noise_delta))
    metadata["inverse_noise_level"] = float(noise_level)
    metadata["inverse_noise_seed"] = int(noise_seed)
    metadata["inverse_noise_model"] = str(noise_model)
    if noise_extra_metadata:
        metadata.update(noise_extra_metadata)
    if str(noise_model) == "single_camera_gain":
        camera_ids = np.asarray(ray_table["camera_id"]).reshape(-1)
        mask = camera_ids == int(single_camera_gain_camera_index)
        metadata["inverse_single_camera_gain_camera_index"] = int(single_camera_gain_camera_index)
        metadata["inverse_single_camera_gain_gain_fraction"] = _percent_or_fraction(float(noise_level))
        metadata["inverse_single_camera_gain_ray_count"] = int(np.count_nonzero(mask))
        metadata["inverse_single_camera_gain_ray_fraction"] = float(np.mean(mask))
    if str(noise_model) == "multi_camera_gain":
        gain_values = np.asarray(
            list(noise_extra_metadata.get("multi_camera_gain_fractions_by_camera", {}).values()),
            dtype=np.float64,
        )
        metadata["inverse_multi_camera_gain_camera_count"] = int(gain_values.size)
        metadata["inverse_multi_camera_gain_mean_fraction"] = (
            float(np.mean(gain_values)) if gain_values.size else 0.0
        )
        metadata["inverse_multi_camera_gain_std_fraction"] = (
            float(np.std(gain_values)) if gain_values.size else 0.0
        )
        metadata["inverse_multi_camera_gain_min_fraction"] = (
            float(np.min(gain_values)) if gain_values.size else 0.0
        )
        metadata["inverse_multi_camera_gain_max_fraction"] = (
            float(np.max(gain_values)) if gain_values.size else 0.0
        )
    if str(noise_model) == "all_camera_gain":
        metadata["inverse_all_camera_gain_fraction"] = _percent_or_fraction(float(noise_level))
    metadata["inverse_noise_mean_abs_diff"] = float(np.mean(np.abs(noise_delta)))
    metadata["inverse_noise_max_abs_diff"] = float(np.max(np.abs(noise_delta)))
    metadata["inverse_noise_relative_l2"] = (
        float(delta_norm / clean_norm) if clean_norm > 1.0e-12 else None
    )
    metadata["inverse_measurement_source"] = (
        "forward_pinn_dataset" if use_forward_pinn_dataset else "forward_reference"
    )
    metadata["inverse_measurement_array_path"] = str(i_ref_path)

    return InverseMeasurementBundle(
        case_name=case_name,
        preset_name=preset_name,
        reference_name=reference_name,
        ray_table=ray_table,
        query_coords=query_coords,
        measurements_clean=measurements_clean,
        measurements_used=measurements_used,
        noise_level=float(noise_level),
        noise_seed=int(noise_seed),
        noise_model=str(noise_model),
        metadata=metadata,
        measurement_dir=measurement_dir,
    )
