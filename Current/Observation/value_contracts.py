"""Value-contract helpers for restricted Stage 1D observation datasets.

The current use case is normalized first-pass radiance where the project wants
an explicit, auditable output protocol rather than a silent clip.
"""

from __future__ import annotations

import numpy as np


SUPPORTED_CONTRACT_MODES = (
    "raw",
    "report_only",
    "clip_01_firstpass",
)


def compute_array_stats(values) -> dict[str, float | int]:
    """Return common scalar summary statistics for a 1D-like array."""
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    size = max(1, int(array.size))
    negative_count = int(np.count_nonzero(array < 0.0))
    above_one_count = int(np.count_nonzero(array > 1.0))
    return {
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
        "negative_prediction_count": negative_count,
        "negative_prediction_fraction": float(negative_count / size),
        "count_above_1": above_one_count,
        "fraction_above_1": float(above_one_count / size),
    }


def compute_pairwise_change_stats(
    candidate,
    reference,
    *,
    atol: float = 1.0e-12,
) -> dict[str, float | int | None]:
    """Return audit-friendly change statistics for two like-shaped arrays."""
    candidate_array = np.asarray(candidate, dtype=np.float64).reshape(-1)
    reference_array = np.asarray(reference, dtype=np.float64).reshape(-1)
    if candidate_array.shape != reference_array.shape:
        raise ValueError("candidate and reference must share the same flattened shape.")

    delta = candidate_array - reference_array
    abs_delta = np.abs(delta)
    changed_mask = abs_delta > float(atol)
    changed_count = int(np.count_nonzero(changed_mask))
    size = max(1, int(candidate_array.size))

    reference_norm = float(np.linalg.norm(reference_array))
    delta_norm = float(np.linalg.norm(delta))
    if reference_norm > float(atol):
        relative_l2: float | None = float(delta_norm / reference_norm)
    elif delta_norm <= float(atol):
        relative_l2 = 0.0
    else:
        relative_l2 = None

    return {
        "mean_abs_diff": float(np.mean(abs_delta)),
        "max_abs_diff": float(np.max(abs_delta)),
        "relative_l2": relative_l2,
        "fraction_changed": float(changed_count / size),
        "number_of_changed_points": changed_count,
    }


def compute_scale_ratio_summary(
    scaled_values,
    source_values,
    *,
    eps: float = 1.0e-12,
    extreme_threshold: float = 1.0e3,
) -> dict[str, float | int | bool | None]:
    """Summarize multiplicative amplification between a scaled array and its source."""
    scaled_array = np.asarray(scaled_values, dtype=np.float64).reshape(-1)
    source_array = np.asarray(source_values, dtype=np.float64).reshape(-1)
    if scaled_array.shape != source_array.shape:
        raise ValueError("scaled_values and source_values must share the same flattened shape.")

    finite_mask = np.abs(source_array) > float(eps)
    finite_count = int(np.count_nonzero(finite_mask))
    size = max(1, int(source_array.size))
    if finite_count == 0:
        return {
            "scale_ratio_min": None,
            "scale_ratio_max": None,
            "scale_ratio_mean": None,
            "scale_ratio_median": None,
            "scale_ratio_finite_fraction": 0.0,
            "scale_ratio_finite_count": 0,
            "extreme_amplification_threshold": float(extreme_threshold),
            "extreme_amplification_present": None,
        }

    ratios = np.abs(scaled_array[finite_mask] / source_array[finite_mask])
    ratio_max = float(np.max(ratios))
    return {
        "scale_ratio_min": float(np.min(ratios)),
        "scale_ratio_max": ratio_max,
        "scale_ratio_mean": float(np.mean(ratios)),
        "scale_ratio_median": float(np.median(ratios)),
        "scale_ratio_finite_fraction": float(finite_count / size),
        "scale_ratio_finite_count": finite_count,
        "extreme_amplification_threshold": float(extreme_threshold),
        "extreme_amplification_present": bool(ratio_max > float(extreme_threshold)),
    }


def compute_sigmoid_bounded_candidate(
    values,
    *,
    midpoint: float = 0.5,
    temperature: float = 0.20,
    contract_min: float = 0.0,
    contract_max: float = 1.0,
) -> np.ndarray:
    """Return a bounded monotone export candidate for normalized arrays.

    Unlike hard clipping, this candidate changes every point. It is therefore a
    strategy-comparison tool rather than a claim about preferred physics.
    """
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive.")
    if contract_min >= contract_max:
        raise ValueError("contract_min must be strictly smaller than contract_max.")

    raw = np.asarray(values, dtype=np.float64).reshape(-1)
    z = np.clip((raw - float(midpoint)) / float(temperature), -60.0, 60.0)
    sigmoid = 1.0 / (1.0 + np.exp(-z))
    span = float(contract_max - contract_min)
    return float(contract_min) + span * sigmoid


def apply_value_contract(
    values,
    *,
    contract_mode: str,
    contract_min: float = 0.0,
    contract_max: float = 1.0,
) -> dict[str, object]:
    """Apply a restricted Stage 1D value contract to an array.

    Modes:
    - ``raw``:
      no contract semantics are enforced beyond basic raw statistics
    - ``report_only``:
      the contract range is audited but no contracted array is generated
    - ``clip_01_firstpass``:
      raw values are preserved and a clipped array is generated for first-pass
      bounded-output handling

    The returned mapping always carries the raw array plus raw stats, and when
    contraction is enabled it also carries the contracted companion array plus
    its own stats.
    """
    if contract_mode not in SUPPORTED_CONTRACT_MODES:
        valid = ", ".join(SUPPORTED_CONTRACT_MODES)
        raise ValueError(f"Unsupported contract_mode '{contract_mode}'. Valid modes: {valid}")
    if contract_min >= contract_max:
        raise ValueError("contract_min must be strictly smaller than contract_max.")

    raw = np.asarray(values, dtype=np.float64).reshape(-1)
    raw_stats = compute_array_stats(raw)
    raw_below = int(np.count_nonzero(raw < contract_min))
    raw_above = int(np.count_nonzero(raw > contract_max))
    raw_outside = raw_below + raw_above
    raw_outside_fraction = float(raw_outside / max(1, int(raw.size)))

    result: dict[str, object] = {
        "contract_mode": contract_mode,
        "contract_min": float(contract_min),
        "contract_max": float(contract_max),
        "raw_values": raw,
        "raw_stats": raw_stats,
        "raw_count_below_contract": raw_below,
        "raw_count_above_contract": raw_above,
        "raw_count_outside_contract": raw_outside,
        "raw_fraction_outside_contract": raw_outside_fraction,
        "whether_contracted_array_was_generated": False,
        "contracted_values": None,
        "contracted_stats": None,
        "count_outside_contract_after_processing": None,
        "fraction_outside_contract_after_processing": None,
        "contract_delta_linf": None,
        "contract_delta_mean_abs": None,
        "contracted_array_generation_reason": None,
    }

    if contract_mode != "clip_01_firstpass":
        return result

    contracted = np.clip(raw, contract_min, contract_max)
    contracted_stats = compute_array_stats(contracted)
    contracted_below = int(np.count_nonzero(contracted < contract_min))
    contracted_above = int(np.count_nonzero(contracted > contract_max))
    contracted_outside = contracted_below + contracted_above
    deltas = np.abs(contracted - raw)

    result.update(
        {
            "whether_contracted_array_was_generated": True,
            "contracted_values": contracted,
            "contracted_stats": contracted_stats,
            "count_outside_contract_after_processing": contracted_outside,
            "fraction_outside_contract_after_processing": float(
                contracted_outside / max(1, int(contracted.size))
            ),
            "contract_delta_linf": float(np.max(deltas)),
            "contract_delta_mean_abs": float(np.mean(deltas)),
            "contracted_array_generation_reason": "contract_mode_clip_01_firstpass",
        }
    )
    return result


def ensure_contracted_companion(
    contract_result: dict[str, object],
    *,
    reason: str = "explicit_contracted_source_request",
) -> dict[str, object]:
    """Materialize a contracted companion array when audit paths need one.

    This keeps the raw array authoritative while allowing review-facing
    workflows, such as contracted-source noise studies, to remain explicit and
    self-contained even when ``contract_mode`` itself is only ``report_only``.
    """
    if bool(contract_result["whether_contracted_array_was_generated"]):
        return contract_result

    contract_min = float(contract_result["contract_min"])
    contract_max = float(contract_result["contract_max"])
    raw = np.asarray(contract_result["raw_values"], dtype=np.float64).reshape(-1)
    contracted = np.clip(raw, contract_min, contract_max)
    contracted_stats = compute_array_stats(contracted)
    contracted_below = int(np.count_nonzero(contracted < contract_min))
    contracted_above = int(np.count_nonzero(contracted > contract_max))
    contracted_outside = contracted_below + contracted_above
    deltas = np.abs(contracted - raw)

    updated = dict(contract_result)
    updated.update(
        {
            "whether_contracted_array_was_generated": True,
            "contracted_values": contracted,
            "contracted_stats": contracted_stats,
            "count_outside_contract_after_processing": contracted_outside,
            "fraction_outside_contract_after_processing": float(
                contracted_outside / max(1, int(contracted.size))
            ),
            "contract_delta_linf": float(np.max(deltas)),
            "contract_delta_mean_abs": float(np.mean(deltas)),
            "contracted_array_generation_reason": reason,
        }
    )
    return updated
