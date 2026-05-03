# New file for: Chapter5_MultiCCD_PINN Stage 1B.2
"""Explicit forward-quality presets for Chapter 5 Stage 1B.2."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class OptimizerSettings:
    """Optimization-stage settings for a forward-quality preset."""

    adam_iters: int
    adam_lr: float
    lbfgs_max_iter: int
    lbfgs_lr: float
    lbfgs_history_size: int
    lbfgs_tolerance_grad: float
    lbfgs_tolerance_change: float
    residual_chunk_size: int
    gradient_accumulation: bool
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly representation."""
        return asdict(self)


@dataclass(frozen=True)
class ResidualWeightingPolicy:
    """Loss-scaling and residual-weighting policy for forward training."""

    lambda_bc: float
    lambda_rte_adam: float
    lambda_rte_lbfgs: float
    lambda_bound: float
    lambda_bc_adam: float | None
    lambda_bc_lbfgs: float | None
    lambda_bound_adam: float | None
    lambda_bound_lbfgs: float | None
    radiance_scale_mode: str
    source_scale_mode: str
    residual_scale_mode: str
    reference_temperature_k: float
    explicit_radiance_scale: float | None
    explicit_source_scale: float | None
    explicit_residual_scale: float | None
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly representation."""
        return asdict(self)


@dataclass(frozen=True)
class ForwardQualityPreset:
    """Structured runtime-quality preset for the thermal forward scaffold."""

    name: str
    tier: str
    description: str
    hidden_layers: int
    neurons: int
    activation: str
    n_theta: int
    n_phi: int
    n_coll: int
    n_boundary: int
    seed: int
    wavelength_nm: float
    radiance_mode: str
    optimizer: OptimizerSettings
    residual_weighting: ResidualWeightingPolicy
    sampling_strategy: str
    boundary_sampling_mode: str
    boundary_sampling_oversample_factor: int
    boundary_sdotn_bin_edges: tuple[float, ...]
    validation_presets: tuple[str, ...]
    validation_random_rays: int
    checkpoint_selection_mode: str
    output_layout: str
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly representation."""
        return asdict(self)


FORWARD_QUALITY_PRESETS: dict[str, ForwardQualityPreset] = {
    "smoke": ForwardQualityPreset(
        name="smoke",
        tier="smoke",
        description=(
            "Fast local/CI validation preset focused on import, residual, CLI, "
            "and directional-reference smoke checks."
        ),
        hidden_layers=4,
        neurons=64,
        activation="swish",
        n_theta=4,
        n_phi=8,
        n_coll=256,
        n_boundary=192,
        seed=7,
        wavelength_nm=560.0,
        radiance_mode="normalized",
        optimizer=OptimizerSettings(
            adam_iters=0,
            adam_lr=1.0e-3,
            lbfgs_max_iter=0,
            lbfgs_lr=0.5,
            lbfgs_history_size=50,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            residual_chunk_size=256,
            gradient_accumulation=True,
            notes=(
                "No training by default; intended for dry-run and CLI validation.",
                "If execute-training is enabled manually, the same weighting logic still applies in a lightweight regime.",
            ),
        ),
        residual_weighting=ResidualWeightingPolicy(
            lambda_bc=1.0,
            lambda_rte_adam=0.05,
            lambda_rte_lbfgs=0.25,
            lambda_bound=0.0,
            lambda_bc_adam=None,
            lambda_bc_lbfgs=None,
            lambda_bound_adam=None,
            lambda_bound_lbfgs=None,
            radiance_scale_mode="implicit_normalized",
            source_scale_mode="implicit_normalized",
            residual_scale_mode="implicit_normalized",
            reference_temperature_k=1200.0,
            explicit_radiance_scale=None,
            explicit_source_scale=None,
            explicit_residual_scale=None,
            notes=(
                "Smoke uses normalized radiance so the PDE is already dimensionless up to the transport coefficients.",
                "The warm-up keeps lambda_RTE below lambda_BC on purpose to avoid residual dominance in tiny validation runs.",
            ),
        ),
        sampling_strategy=(
            "50/50 Sobol uniform-plus-center interior sampling with lightweight boundary sampling."
        ),
        boundary_sampling_mode="legacy",
        boundary_sampling_oversample_factor=1,
        boundary_sdotn_bin_edges=(),
        validation_presets=(),
        validation_random_rays=0,
        checkpoint_selection_mode="final_only",
        output_layout="legacy",
        notes=(
            "Smoke maps to normalized radiance mode.",
            "This preset is engineering-only and is intentionally lighter than both the thesis target and the public Chapter 4 defaults.",
        ),
    ),
    "main": ForwardQualityPreset(
        name="main",
        tier="main",
        description=(
            "Primary Chapter 5 forward preset for practical Stage 1B.2 experimentation."
        ),
        hidden_layers=10,
        neurons=256,
        activation="swish",
        n_theta=16,
        n_phi=32,
        n_coll=8192,
        n_boundary=6144,
        seed=42,
        wavelength_nm=560.0,
        radiance_mode="scientific",
        optimizer=OptimizerSettings(
            adam_iters=200,
            adam_lr=1.0e-3,
            lbfgs_max_iter=2000,
            lbfgs_lr=0.5,
            lbfgs_history_size=100,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            residual_chunk_size=2048,
            gradient_accumulation=True,
            notes=(
                "Adam warm-up followed by capped L-BFGS fine-tuning.",
                "Residual chunking is enabled to recover the Chapter 4-style gradient accumulation path without running a heavy job.",
            ),
        ),
        residual_weighting=ResidualWeightingPolicy(
            lambda_bc=1.0,
            lambda_rte_adam=0.1,
            lambda_rte_lbfgs=1.0,
            lambda_bound=0.0,
            lambda_bc_adam=None,
            lambda_bc_lbfgs=None,
            lambda_bound_adam=None,
            lambda_bound_lbfgs=None,
            radiance_scale_mode="reference_blackbody",
            source_scale_mode="reference_source",
            residual_scale_mode="reference_source",
            reference_temperature_k=1200.0,
            explicit_radiance_scale=None,
            explicit_source_scale=None,
            explicit_residual_scale=None,
            notes=(
                "Main uses scientific radiance mode, but divides the residual by a characteristic source scale so training is numerically manageable.",
                "The lambda_RTE warm-up reproduces the Chapter 4 idea of boundary-first stabilization before PDE tightening.",
            ),
        ),
        sampling_strategy=(
            "50/50 Sobol uniform-plus-center interior sampling retained from the Chapter 4 engineering scaffold."
        ),
        boundary_sampling_mode="legacy",
        boundary_sampling_oversample_factor=1,
        boundary_sdotn_bin_edges=(),
        validation_presets=(),
        validation_random_rays=0,
        checkpoint_selection_mode="final_only",
        output_layout="legacy",
        notes=(
            "Main maps to scientific radiance mode plus reference-source residual scaling.",
            "This preset keeps the deep Swish network explicit instead of silently inheriting public Chapter 4 defaults.",
        ),
    ),
    "teacher": ForwardQualityPreset(
        name="teacher",
        tier="teacher",
        description=(
            "Closest Stage 1B.2 preset to the thesis-style Chapter 4 forward benchmark configuration."
        ),
        hidden_layers=10,
        neurons=256,
        activation="swish",
        n_theta=32,
        n_phi=64,
        n_coll=16384,
        n_boundary=12288,
        seed=42,
        wavelength_nm=560.0,
        radiance_mode="scientific",
        optimizer=OptimizerSettings(
            adam_iters=2000,
            adam_lr=1.0e-3,
            lbfgs_max_iter=100000,
            lbfgs_lr=0.5,
            lbfgs_history_size=150,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            residual_chunk_size=4096,
            gradient_accumulation=True,
            notes=(
                "Adam warm-up followed by long-budget L-BFGS, mirroring the public Chapter 4 structure as closely as Stage 1B.2 allows.",
                "Chunked residual backprop is retained for the high-collocation setting.",
            ),
        ),
        residual_weighting=ResidualWeightingPolicy(
            lambda_bc=1.0,
            lambda_rte_adam=0.1,
            lambda_rte_lbfgs=1.0,
            lambda_bound=0.0,
            lambda_bc_adam=None,
            lambda_bc_lbfgs=None,
            lambda_bound_adam=None,
            lambda_bound_lbfgs=None,
            radiance_scale_mode="reference_blackbody",
            source_scale_mode="reference_source",
            residual_scale_mode="reference_source",
            reference_temperature_k=1200.0,
            explicit_radiance_scale=None,
            explicit_source_scale=None,
            explicit_residual_scale=None,
            notes=(
                "Teacher keeps scientific radiance mode because it is the thesis-facing preset.",
                "Scale control is still explicit so the solver does not have to optimize on raw visible-band radiance magnitudes directly.",
            ),
        ),
        sampling_strategy=(
            "50/50 Sobol uniform-plus-center interior sampling plus dense boundary coverage."
        ),
        boundary_sampling_mode="legacy",
        boundary_sampling_oversample_factor=1,
        boundary_sdotn_bin_edges=(),
        validation_presets=(),
        validation_random_rays=0,
        checkpoint_selection_mode="final_only",
        output_layout="legacy",
        notes=(
            "Teacher maps to scientific radiance mode plus reference-source residual scaling.",
            "The deep network, Swish activation, and 32x64 angular grid are explicit here so they are not silently conflated with the public Chapter 4 defaults.",
        ),
    ),
    "formal_fixbc2": ForwardQualityPreset(
        name="formal_fixbc2",
        tier="formal_candidate",
        description=(
            "Stage 2A.Forward-Formalization formal-candidate preset that "
            "extends Fix-BC v2 with balanced boundary/PDE weighting, "
            "stage-specific boundedness regularization, and validation-driven "
            "checkpoint selection for a single RTX 4090 24GB class training run."
        ),
        hidden_layers=10,
        neurons=256,
        activation="swish",
        n_theta=16,
        n_phi=32,
        n_coll=4096,
        n_boundary=4096,
        seed=42,
        wavelength_nm=560.0,
        radiance_mode="normalized",
        optimizer=OptimizerSettings(
            adam_iters=300,
            adam_lr=1.0e-3,
            lbfgs_max_iter=300,
            lbfgs_lr=0.5,
            lbfgs_history_size=100,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            residual_chunk_size=512,
            gradient_accumulation=True,
            notes=(
                "Single-seed formal-candidate budget tuned to fit reliably on a single RTX 4090 24GB while still exceeding smoke/Fix-BC.",
                "Use this preset as the default cloud run unless you explicitly want a smaller smoke override or a larger manual sweep.",
                "This preset is validation-driven and is not automatically thesis-grade unless the external gate passes.",
            ),
        ),
        residual_weighting=ResidualWeightingPolicy(
            lambda_bc=6.0,
            lambda_rte_adam=0.30,
            lambda_rte_lbfgs=0.85,
            lambda_bound=0.20,
            lambda_bc_adam=6.0,
            lambda_bc_lbfgs=8.5,
            lambda_bound_adam=0.04,
            lambda_bound_lbfgs=0.38,
            radiance_scale_mode="implicit_normalized",
            source_scale_mode="implicit_normalized",
            residual_scale_mode="implicit_normalized",
            reference_temperature_k=1200.0,
            explicit_radiance_scale=None,
            explicit_source_scale=None,
            explicit_residual_scale=None,
            notes=(
                "Balanced BC-PDE schedule continues the Fix-BC v2 direction instead of the strong-BC hammer used in v1.",
                "Adam keeps boundedness present but still light so early training does not collapse to a dim solution.",
                "LBFGS keeps strong BC pressure, trims PDE weight a bit further, and increases boundedness to reduce boundary negative and same-ray/random >1 violations without giving back same-ray accuracy.",
                "Soft boundedness is active as a training regularizer only and is never used as post-hoc clipping proof.",
            ),
        ),
        sampling_strategy=(
            "Surface-balanced and s·n-balanced inflow boundary sampling plus Chapter 4-style interior collocation."
        ),
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=32,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        validation_presets=(
            "GI_LOW_INFO_4CAM_16x16",
            "GI_MID_INFO_8CAM_24x24",
            "GI_HIGH_INFO_12CAM_32x32",
        ),
        validation_random_rays=2048,
        checkpoint_selection_mode="validation_score",
        output_layout="formal_candidate",
        notes=(
            "Formal_fixbc2 is still a candidate preset, not an automatic thesis-grade declaration.",
            "The default budget is sized for a single RTX 4090 24GB class GPU; scale upward manually only after a clean validation pass.",
            "Use the external Stage 2A formal validation gate before promoting any checkpoint beyond restricted candidate status.",
        ),
    ),
}


def get_forward_quality_preset(name: str) -> ForwardQualityPreset:
    """Return the named forward-quality preset."""
    try:
        return FORWARD_QUALITY_PRESETS[name]
    except KeyError as exc:
        valid = ", ".join(sorted(FORWARD_QUALITY_PRESETS))
        raise KeyError(
            f"Unknown forward quality preset '{name}'. Valid presets: {valid}"
        ) from exc


def list_forward_quality_preset_names() -> tuple[str, ...]:
    """Return the available quality-preset names in stable sorted order."""
    return tuple(sorted(FORWARD_QUALITY_PRESETS.keys()))
