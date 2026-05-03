"""Output-stability presets for restricted Stage 1E experiments.

These presets are protocol-level strategies for choosing which exported array
should be treated as the active first-pass dataset array. They do not claim
thesis-grade physical validity; they only organize auditable comparisons
between raw output, the current contracted policy, and one explicit bounded
candidate transform.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class OutputStabilityPreset:
    strategy_name: str
    active_array_role: str
    contract_mode: str
    source_intensity_array: str
    whether_raw_is_saved: bool
    whether_contracted_is_saved: bool
    whether_extra_candidate_array_is_saved: bool
    extra_candidate_array_role: str | None
    extra_candidate_filename: str | None
    extra_candidate_temperature: float | None
    intended_use: str
    notes: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


OUTPUT_STABILITY_PRESETS: dict[str, OutputStabilityPreset] = {
    "raw_only_baseline": OutputStabilityPreset(
        strategy_name="raw_only_baseline",
        active_array_role="raw",
        contract_mode="report_only",
        source_intensity_array="raw",
        whether_raw_is_saved=True,
        whether_contracted_is_saved=False,
        whether_extra_candidate_array_is_saved=False,
        extra_candidate_array_role=None,
        extra_candidate_filename=None,
        extra_candidate_temperature=None,
        intended_use=(
            "Audit-first baseline that keeps raw normalized output as the active "
            "dataset array so overshoot remains visible."
        ),
        notes=(
            "No bounded contract is made active. Use this to quantify overshoot "
            "and the cost of later protocol hardening."
        ),
    ),
    "current_contracted_policy": OutputStabilityPreset(
        strategy_name="current_contracted_policy",
        active_array_role="contracted",
        contract_mode="clip_01_firstpass",
        source_intensity_array="contracted",
        whether_raw_is_saved=True,
        whether_contracted_is_saved=True,
        whether_extra_candidate_array_is_saved=False,
        extra_candidate_array_role=None,
        extra_candidate_filename=None,
        extra_candidate_temperature=None,
        intended_use=(
            "Current best working policy: preserve raw output but export the "
            "contracted companion as the active dataset array."
        ),
        notes=(
            "This is protocol hardening, not a thesis-grade physical proof. It "
            "is currently the preferred first-pass policy when bounded output is "
            "required."
        ),
    ),
    "sigmoid_export_candidate": OutputStabilityPreset(
        strategy_name="sigmoid_export_candidate",
        active_array_role="sigmoid_bounded",
        contract_mode="report_only",
        source_intensity_array="raw",
        whether_raw_is_saved=True,
        whether_contracted_is_saved=False,
        whether_extra_candidate_array_is_saved=True,
        extra_candidate_array_role="sigmoid_bounded",
        extra_candidate_filename="I_exa_sigmoid_bounded.npy",
        extra_candidate_temperature=0.20,
        intended_use=(
            "Protocol-level bounded monotone export candidate that keeps the "
            "raw array archived but uses a bounded sigmoid remap as the active "
            "dataset array."
        ),
        notes=(
            "This candidate tests whether a smoother bounded export can control "
            "overshoot without relying on hard clipping, at the cost of "
            "modifying all points."
        ),
    ),
}

OUTPUT_STABILITY_STRATEGY_NAMES = tuple(OUTPUT_STABILITY_PRESETS.keys())


def get_output_stability_preset(strategy_name: str) -> OutputStabilityPreset:
    try:
        return OUTPUT_STABILITY_PRESETS[strategy_name]
    except KeyError as exc:
        known = ", ".join(OUTPUT_STABILITY_STRATEGY_NAMES)
        raise KeyError(
            f"Unknown output stability strategy '{strategy_name}'. Known strategies: {known}"
        ) from exc
