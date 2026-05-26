# New file for: Chapter5_MultiCCD_PINN Stage 1B.2
"""Explicit forward-quality presets for Chapter 5 Stage 1B.2."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from Current.Configs.detector_presets import DEFAULT_DETECTOR_PRESETS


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
    adam_early_stop_patience: int = 0
    adam_early_stop_warmup: int = 0
    adam_early_stop_min_delta: float = 0.0
    lbfgs_boundary_relax_monitor_interval: int = 0
    lbfgs_boundary_relax_min_iter: int = 0
    lbfgs_boundary_relax_rmse_threshold: float | None = None
    lbfgs_boundary_relax_q95_threshold: float | None = None
    lbfgs_boundary_relax_lambda_bc: float | None = None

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
    bc_weight_mode: str
    bc_near_tangent_threshold: float | None
    bc_near_tangent_factor: float | None
    radiance_scale_mode: str
    source_scale_mode: str
    residual_scale_mode: str
    reference_temperature_k: float
    explicit_radiance_scale: float | None
    explicit_source_scale: float | None
    explicit_residual_scale: float | None
    notes: tuple[str, ...]
    quadrature_weight_mode: str = "sample_mean"
    quadrature_use_solid_angle_measure: bool = False
    quadrature_center_density_correction: bool = False
    boundedness_penalty_mode: str = "negative_and_above_one"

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
    collocation_sampling_mode: str = "uniform_center"
    collocation_center_fraction: float = 0.5
    collocation_boundary_shell_fraction: float = 0.0
    collocation_boundary_shell_thickness: float = 0.10
    monitor_interval_adam: int = 0
    adaptive_sampling_enabled: bool = False
    adaptive_warmup_steps: int = 0
    adaptive_refresh_interval: int = 0
    adaptive_candidate_count: int = 0
    adaptive_fraction: float = 0.0
    adaptive_topk_fraction: float = 0.5
    adaptive_score_chunk_size: int = 256
    output_transform: str = "identity"
    output_softplus_beta: float = 4.0
    output_offset: float = 0.0
    second_stage_enabled: bool = False
    second_stage_output_transform: str = "softplus"
    second_stage_output_softplus_beta: float = 4.0
    second_stage_output_offset: float = 0.0
    second_stage_adam_iters: int = 0
    second_stage_adam_lr: float | None = None
    second_stage_lbfgs_max_iter: int = 0
    second_stage_lbfgs_lr: float | None = None
    second_stage_boundedness_penalty_mode: str | None = None
    second_stage_notes: tuple[str, ...] = ()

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
            bc_weight_mode="uniform",
            bc_near_tangent_threshold=None,
            bc_near_tangent_factor=None,
            radiance_scale_mode="implicit_normalized",
            source_scale_mode="implicit_normalized",
            residual_scale_mode="implicit_normalized",
            reference_temperature_k=1800.0,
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
            bc_weight_mode="uniform",
            bc_near_tangent_threshold=None,
            bc_near_tangent_factor=None,
            radiance_scale_mode="reference_blackbody",
            source_scale_mode="reference_source",
            residual_scale_mode="reference_source",
            reference_temperature_k=1800.0,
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
            bc_weight_mode="uniform",
            bc_near_tangent_threshold=None,
            bc_near_tangent_factor=None,
            radiance_scale_mode="reference_blackbody",
            source_scale_mode="reference_source",
            residual_scale_mode="reference_source",
            reference_temperature_k=1800.0,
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
            bc_weight_mode="inflow_sdotn",
            bc_near_tangent_threshold=-0.25,
            bc_near_tangent_factor=2.0,
            radiance_scale_mode="implicit_normalized",
            source_scale_mode="implicit_normalized",
            residual_scale_mode="implicit_normalized",
            reference_temperature_k=1800.0,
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
        validation_presets=DEFAULT_DETECTOR_PRESETS,
        validation_random_rays=2048,
        checkpoint_selection_mode="validation_score",
        output_layout="formal_candidate",
        notes=(
            "Formal_fixbc2 is still a candidate preset, not an automatic thesis-grade declaration.",
            "The default budget is sized for a single RTX 4090 24GB class GPU; scale upward manually only after a clean validation pass.",
            "Use the external Stage 2A formal validation gate before promoting any checkpoint beyond restricted candidate status.",
        ),
    ),
    "formal_fixbc2_hardregion": ForwardQualityPreset(
        name="formal_fixbc2_hardregion",
        tier="formal_candidate",
        description=(
            "Single-factor hard-region follow-up to the v6 formal candidate: "
            "keep the balanced BC/PDE direction close to the best-known run "
            "while adding boundary-adjacent interior collocation coverage."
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
                "Matches the single-RTX-4090 formal-candidate budget used for the v6 reference run.",
                "Intended for one-factor attribution: improve hard-region interior coverage without changing training scale.",
            ),
        ),
        residual_weighting=ResidualWeightingPolicy(
            lambda_bc=6.0,
            lambda_rte_adam=0.30,
            lambda_rte_lbfgs=0.90,
            lambda_bound=0.18,
            lambda_bc_adam=6.0,
            lambda_bc_lbfgs=8.0,
            lambda_bound_adam=0.04,
            lambda_bound_lbfgs=0.30,
            bc_weight_mode="uniform",
            bc_near_tangent_threshold=None,
            bc_near_tangent_factor=None,
            radiance_scale_mode="implicit_normalized",
            source_scale_mode="implicit_normalized",
            residual_scale_mode="implicit_normalized",
            reference_temperature_k=1800.0,
            explicit_radiance_scale=None,
            explicit_source_scale=None,
            explicit_residual_scale=None,
            notes=(
                "Anchored to the current best-known v6-style balanced schedule instead of the stronger near-tangent BC weighting tested in v9.",
                "The only intended new factor is boundary-adjacent interior collocation coverage.",
                "Soft boundedness remains active as a training regularizer only and is never used as post-hoc clipping proof.",
            ),
        ),
        sampling_strategy=(
            "Surface-balanced and s·n-balanced inflow boundary sampling plus hard-region collocation with an interior boundary shell."
        ),
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=24,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        validation_presets=DEFAULT_DETECTOR_PRESETS,
        validation_random_rays=2048,
        checkpoint_selection_mode="validation_score",
        output_layout="formal_candidate",
        notes=(
            "This preset is a single-factor hard-region sampling experiment, not a production default.",
            "Use it to test whether boundary-adjacent interior collocation is the next main accuracy bottleneck after the v6 formal candidate.",
        ),
        collocation_sampling_mode="uniform_center_boundary_shell",
        collocation_center_fraction=0.30,
        collocation_boundary_shell_fraction=0.20,
        collocation_boundary_shell_thickness=0.10,
    ),
    "formal_fixbc2_periodicval": ForwardQualityPreset(
        name="formal_fixbc2_periodicval",
        tier="formal_candidate",
        description=(
            "Single-factor checkpoint-selection follow-up to the v6 formal "
            "candidate: keep the balanced BC/PDE schedule close to the best-known "
            "run while enabling periodic Adam-stage validation snapshots so "
            "intermediate checkpoints can compete with the final model."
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
                "Matches the single-RTX-4090 formal-candidate budget used for the v6 reference run.",
                "Intended for one-factor attribution: denser validation/checkpoint selection without changing the training objective.",
            ),
        ),
        residual_weighting=ResidualWeightingPolicy(
            lambda_bc=6.0,
            lambda_rte_adam=0.30,
            lambda_rte_lbfgs=0.90,
            lambda_bound=0.18,
            lambda_bc_adam=6.0,
            lambda_bc_lbfgs=8.0,
            lambda_bound_adam=0.04,
            lambda_bound_lbfgs=0.30,
            bc_weight_mode="uniform",
            bc_near_tangent_threshold=None,
            bc_near_tangent_factor=None,
            radiance_scale_mode="implicit_normalized",
            source_scale_mode="implicit_normalized",
            residual_scale_mode="implicit_normalized",
            reference_temperature_k=1800.0,
            explicit_radiance_scale=None,
            explicit_source_scale=None,
            explicit_residual_scale=None,
            notes=(
                "Anchored to the current best-known v6-style balanced schedule instead of the stronger near-tangent BC weighting tested in v9.",
                "The only intended new factor is periodic Adam-stage validation snapshots for finer checkpoint selection.",
                "Soft boundedness remains active as a training regularizer only and is never used as post-hoc clipping proof.",
            ),
        ),
        sampling_strategy=(
            "Surface-balanced and s路n-balanced inflow boundary sampling plus Chapter 4-style interior collocation."
        ),
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=24,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        validation_presets=DEFAULT_DETECTOR_PRESETS,
        validation_random_rays=2048,
        checkpoint_selection_mode="validation_score",
        output_layout="formal_candidate",
        notes=(
            "This preset is a single-factor periodic-validation experiment, not a production default.",
            "Use it to test whether coarse checkpoint selection is a meaningful source of residual error after the v6 formal candidate.",
        ),
        monitor_interval_adam=50,
    ),
    "formal_fixbc2_scaled": ForwardQualityPreset(
        name="formal_fixbc2_scaled",
        tier="formal_candidate",
        description=(
            "Scale-up follow-up to the v6 formal candidate: keep the balanced "
            "training objective close to the current best run while increasing "
            "training budget and enabling Adam plateau early-stop to avoid wasting "
            "cloud time after clear convergence."
        ),
        hidden_layers=10,
        neurons=256,
        activation="swish",
        n_theta=16,
        n_phi=32,
        n_coll=6144,
        n_boundary=6144,
        seed=42,
        wavelength_nm=560.0,
        radiance_mode="normalized",
        optimizer=OptimizerSettings(
            adam_iters=1200,
            adam_lr=1.0e-3,
            lbfgs_max_iter=2000,
            lbfgs_lr=0.5,
            lbfgs_history_size=100,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            residual_chunk_size=512,
            gradient_accumulation=True,
            adam_early_stop_patience=120,
            adam_early_stop_warmup=200,
            adam_early_stop_min_delta=1.0e-4,
            notes=(
                "Moderately larger single-RTX-4090 budget: increase both collocation and boundary coverage plus longer Adam/L-BFGS stages without jumping straight to the teacher-scale Chapter 4 budget.",
                "Adam iterations are raised again and the L-BFGS cap is extended to 2000 so the scale-up experiment can test whether Chapter 5 is still materially budget-limited after the 1000-step run.",
                "Adam early-stop remains enabled, and the relative improvement tolerance is tightened again so even smaller late-stage improvements can keep Adam alive.",
                "L-BFGS still keeps its native tolerance-based stopping behavior.",
            ),
        ),
        residual_weighting=ResidualWeightingPolicy(
            lambda_bc=6.0,
            lambda_rte_adam=0.30,
            lambda_rte_lbfgs=0.90,
            lambda_bound=0.18,
            lambda_bc_adam=6.0,
            lambda_bc_lbfgs=8.0,
            lambda_bound_adam=0.04,
            lambda_bound_lbfgs=0.30,
            bc_weight_mode="uniform",
            bc_near_tangent_threshold=None,
            bc_near_tangent_factor=None,
            radiance_scale_mode="implicit_normalized",
            source_scale_mode="implicit_normalized",
            residual_scale_mode="implicit_normalized",
            reference_temperature_k=1800.0,
            explicit_radiance_scale=None,
            explicit_source_scale=None,
            explicit_residual_scale=None,
            notes=(
                "Anchored to the current best-known v6-style balanced schedule instead of the stronger BC-weighting experiments.",
                "The intended new factors are larger training budget and Adam plateau early-stop, not a different loss balance.",
                "Soft boundedness remains active as a training regularizer only and is never used as post-hoc clipping proof.",
            ),
        ),
        sampling_strategy=(
            "Surface-balanced and s路n-balanced inflow boundary sampling plus Chapter 4-style interior collocation."
        ),
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=24,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        validation_presets=DEFAULT_DETECTOR_PRESETS,
        validation_random_rays=2048,
        checkpoint_selection_mode="validation_score",
        output_layout="formal_candidate",
        notes=(
            "This preset is the first scale-up experiment after the single-factor BC and hard-region studies.",
            "Use it to test whether Chapter 5 forward error is still meaningfully budget-limited once the loss balance is held near v6.",
        ),
    ),
    "formal_fixbc2_scaled_bc_relax": ForwardQualityPreset(
        name="formal_fixbc2_scaled_bc_relax",
        tier="formal_candidate",
        description=(
            "Single-factor follow-up to the scaled budget runs: preserve the "
            "v14-scale training budget, but once boundary inflow metrics are "
            "clearly inside target, reduce LBFGS BC dominance so later steps "
            "can focus more on MID/HIGH and random-generalization behavior."
        ),
        hidden_layers=10,
        neurons=256,
        activation="swish",
        n_theta=16,
        n_phi=32,
        n_coll=6144,
        n_boundary=6144,
        seed=42,
        wavelength_nm=560.0,
        radiance_mode="normalized",
        optimizer=OptimizerSettings(
            adam_iters=1200,
            adam_lr=1.0e-3,
            lbfgs_max_iter=2000,
            lbfgs_lr=0.5,
            lbfgs_history_size=100,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            residual_chunk_size=512,
            gradient_accumulation=True,
            adam_early_stop_patience=120,
            adam_early_stop_warmup=200,
            adam_early_stop_min_delta=1.0e-4,
            lbfgs_boundary_relax_monitor_interval=250,
            lbfgs_boundary_relax_min_iter=1000,
            lbfgs_boundary_relax_rmse_threshold=0.08,
            lbfgs_boundary_relax_q95_threshold=0.15,
            lbfgs_boundary_relax_lambda_bc=6.0,
            notes=(
                "Keeps the v14-scale budget so this remains a single-factor continuation rather than a new scale jump.",
                "LBFGS periodically checks a lightweight boundary-only monitor; once boundary inflow RMSE and q95 are comfortably inside target, the BC weight is reduced for the rest of LBFGS.",
                "The goal is to preserve the stronger boundary state while giving later iterations more room to stabilize MID/HIGH relative L2 and random validation.",
            ),
        ),
        residual_weighting=ResidualWeightingPolicy(
            lambda_bc=6.0,
            lambda_rte_adam=0.30,
            lambda_rte_lbfgs=0.90,
            lambda_bound=0.18,
            lambda_bc_adam=6.0,
            lambda_bc_lbfgs=8.0,
            lambda_bound_adam=0.04,
            lambda_bound_lbfgs=0.30,
            bc_weight_mode="uniform",
            bc_near_tangent_threshold=None,
            bc_near_tangent_factor=None,
            radiance_scale_mode="implicit_normalized",
            source_scale_mode="implicit_normalized",
            residual_scale_mode="implicit_normalized",
            reference_temperature_k=1800.0,
            explicit_radiance_scale=None,
            explicit_source_scale=None,
            explicit_residual_scale=None,
            notes=(
                "Anchored to the current scaled-budget schedule instead of changing the global loss balance up front.",
                "The only intended new factor is late-LBFGS BC relaxation after boundary quality has clearly entered the target regime.",
                "Soft boundedness remains active as a training regularizer only and is never used as post-hoc clipping proof.",
            ),
        ),
        sampling_strategy=(
            "Surface-balanced and s路n-balanced inflow boundary sampling plus Chapter 4-style interior collocation."
        ),
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=24,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        validation_presets=DEFAULT_DETECTOR_PRESETS,
        validation_random_rays=2048,
        checkpoint_selection_mode="validation_score",
        output_layout="formal_candidate",
        notes=(
            "This preset keeps the v14-scale budget but adds boundary-triggered LBFGS BC relaxation as a single-factor schedule experiment.",
            "Use it to test whether late-stage BC dominance is what currently prevents MID/HIGH relative L2 and random validation from improving together with boundary metrics.",
        ),
    ),
    "formal_fixbc2_scaled_bc_relax_adamwider": ForwardQualityPreset(
        name="formal_fixbc2_scaled_bc_relax_adamwider",
        tier="formal_candidate",
        description=(
            "Small-batch-width follow-up to the detector-mainline scaled_bc_relax run: "
            "keep the loss balance and BC-relax schedule fixed, but slightly increase "
            "Adam-stage interior coverage and the per-step sample count."
        ),
        hidden_layers=10,
        neurons=256,
        activation="swish",
        n_theta=16,
        n_phi=32,
        n_coll=7168,
        n_boundary=6656,
        seed=42,
        wavelength_nm=560.0,
        radiance_mode="normalized",
        optimizer=OptimizerSettings(
            adam_iters=1200,
            adam_lr=1.0e-3,
            lbfgs_max_iter=2000,
            lbfgs_lr=0.5,
            lbfgs_history_size=100,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            residual_chunk_size=512,
            gradient_accumulation=True,
            adam_early_stop_patience=120,
            adam_early_stop_warmup=200,
            adam_early_stop_min_delta=1.0e-4,
            lbfgs_boundary_relax_monitor_interval=250,
            lbfgs_boundary_relax_min_iter=1000,
            lbfgs_boundary_relax_rmse_threshold=0.08,
            lbfgs_boundary_relax_q95_threshold=0.15,
            lbfgs_boundary_relax_lambda_bc=6.0,
            notes=(
                "This preset keeps the scaled_bc_relax optimizer schedule unchanged so the intended new factor remains batch/sample density rather than a different stopping rule.",
                "Residual chunk size is intentionally left at 512 in this first step so GPU-memory pressure from the wider sample batch can be evaluated separately from chunk-size tuning.",
            ),
        ),
        residual_weighting=ResidualWeightingPolicy(
            lambda_bc=6.0,
            lambda_rte_adam=0.30,
            lambda_rte_lbfgs=0.90,
            lambda_bound=0.18,
            lambda_bc_adam=6.0,
            lambda_bc_lbfgs=8.0,
            lambda_bound_adam=0.04,
            lambda_bound_lbfgs=0.30,
            bc_weight_mode="uniform",
            bc_near_tangent_threshold=None,
            bc_near_tangent_factor=None,
            radiance_scale_mode="implicit_normalized",
            source_scale_mode="implicit_normalized",
            residual_scale_mode="implicit_normalized",
            reference_temperature_k=1800.0,
            explicit_radiance_scale=None,
            explicit_source_scale=None,
            explicit_residual_scale=None,
            notes=(
                "Loss weights match formal_fixbc2_scaled_bc_relax exactly.",
                "The only intended change is a modest increase in collocation-heavy Adam/LBFGS sample density.",
            ),
        ),
        sampling_strategy=(
            "Surface-balanced and s-dot-n-balanced inflow boundary sampling plus slightly denser Chapter 4-style interior collocation."
        ),
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=24,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        validation_presets=DEFAULT_DETECTOR_PRESETS,
        validation_random_rays=2048,
        checkpoint_selection_mode="validation_score",
        output_layout="formal_candidate",
        notes=(
            "Use this preset when the next experiment should test whether slightly denser interior coverage and a modestly larger per-step batch improve detector-mainline forward accuracy without immediately changing chunk size.",
        ),
    ),
    "formal_fixbc2_scaled_bc_relax_adamwider_adaptive_rar_v1": ForwardQualityPreset(
        name="formal_fixbc2_scaled_bc_relax_adamwider_adaptive_rar_v1",
        tier="formal_candidate",
        description=(
            "Single-factor residual-adaptive collocation follow-up to the v17 "
            "adamwider formal candidate: keep network, loss weights, optimizer "
            "budget, and boundary sampling fixed while replacing a conservative "
            "slice of Adam-stage interior points with high-RTE-residual candidates."
        ),
        hidden_layers=10,
        neurons=256,
        activation="swish",
        n_theta=16,
        n_phi=32,
        n_coll=7168,
        n_boundary=6656,
        seed=42,
        wavelength_nm=560.0,
        radiance_mode="normalized",
        optimizer=OptimizerSettings(
            adam_iters=1200,
            adam_lr=1.0e-3,
            lbfgs_max_iter=2000,
            lbfgs_lr=0.5,
            lbfgs_history_size=100,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            residual_chunk_size=512,
            gradient_accumulation=True,
            adam_early_stop_patience=120,
            adam_early_stop_warmup=200,
            adam_early_stop_min_delta=1.0e-4,
            lbfgs_boundary_relax_monitor_interval=250,
            lbfgs_boundary_relax_min_iter=1000,
            lbfgs_boundary_relax_rmse_threshold=0.08,
            lbfgs_boundary_relax_q95_threshold=0.15,
            lbfgs_boundary_relax_lambda_bc=6.0,
            notes=(
                "Optimizer settings intentionally match v17 adamwider for one-factor attribution.",
                "Use the same residual-chunk CLI override as v17 when comparing on the cloud.",
            ),
        ),
        residual_weighting=ResidualWeightingPolicy(
            lambda_bc=6.0,
            lambda_rte_adam=0.30,
            lambda_rte_lbfgs=0.90,
            lambda_bound=0.18,
            lambda_bc_adam=6.0,
            lambda_bc_lbfgs=8.0,
            lambda_bound_adam=0.04,
            lambda_bound_lbfgs=0.30,
            bc_weight_mode="uniform",
            bc_near_tangent_threshold=None,
            bc_near_tangent_factor=None,
            radiance_scale_mode="implicit_normalized",
            source_scale_mode="implicit_normalized",
            residual_scale_mode="implicit_normalized",
            reference_temperature_k=1800.0,
            explicit_radiance_scale=None,
            explicit_source_scale=None,
            explicit_residual_scale=None,
            notes=(
                "Loss weights match formal_fixbc2_scaled_bc_relax_adamwider exactly.",
                "The intended new factor is residual-adaptive interior collocation only.",
            ),
        ),
        sampling_strategy=(
            "Surface-balanced inflow boundary sampling plus Adam-stage residual-adaptive interior collocation; LBFGS freezes the final refreshed collocation batch."
        ),
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=24,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        validation_presets=DEFAULT_DETECTOR_PRESETS,
        validation_random_rays=2048,
        checkpoint_selection_mode="validation_score",
        output_layout="formal_candidate",
        notes=(
            "This preset is a reversible RAR experiment. If validation does not improve, switch back to formal_fixbc2_scaled_bc_relax_adamwider without touching baseline code.",
            "Adaptive refresh is intentionally limited to Adam so L-BFGS sees a fixed objective.",
        ),
        adaptive_sampling_enabled=True,
        adaptive_warmup_steps=200,
        adaptive_refresh_interval=100,
        adaptive_candidate_count=32768,
        adaptive_fraction=0.25,
        adaptive_topk_fraction=0.50,
        adaptive_score_chunk_size=512,
    ),
    "formal_fixbc2_scaled_bc_relax_adamwider_adaptive_rar_v1_nonnegative": ForwardQualityPreset(
        name="formal_fixbc2_scaled_bc_relax_adamwider_adaptive_rar_v1_nonnegative",
        tier="formal_candidate",
        description=(
            "Single-factor nonnegative-output follow-up to v18 adaptive RAR: "
            "keep v18 network, loss weights, optimizer budget, boundary sampling, "
            "and residual-adaptive collocation fixed while replacing the free "
            "scalar radiance output with a softplus-constrained nonnegative output."
        ),
        hidden_layers=10,
        neurons=256,
        activation="swish",
        n_theta=16,
        n_phi=32,
        n_coll=7168,
        n_boundary=6656,
        seed=42,
        wavelength_nm=560.0,
        radiance_mode="normalized",
        optimizer=OptimizerSettings(
            adam_iters=1200,
            adam_lr=1.0e-3,
            lbfgs_max_iter=2000,
            lbfgs_lr=0.5,
            lbfgs_history_size=100,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            residual_chunk_size=512,
            gradient_accumulation=True,
            adam_early_stop_patience=120,
            adam_early_stop_warmup=200,
            adam_early_stop_min_delta=1.0e-4,
            lbfgs_boundary_relax_monitor_interval=250,
            lbfgs_boundary_relax_min_iter=1000,
            lbfgs_boundary_relax_rmse_threshold=0.08,
            lbfgs_boundary_relax_q95_threshold=0.15,
            lbfgs_boundary_relax_lambda_bc=6.0,
            notes=(
                "Optimizer settings intentionally match v18 adaptive RAR for one-factor attribution.",
                "Use the same residual-chunk CLI override as v18 when comparing on the cloud.",
            ),
        ),
        residual_weighting=ResidualWeightingPolicy(
            lambda_bc=6.0,
            lambda_rte_adam=0.30,
            lambda_rte_lbfgs=0.90,
            lambda_bound=0.18,
            lambda_bc_adam=6.0,
            lambda_bc_lbfgs=8.0,
            lambda_bound_adam=0.04,
            lambda_bound_lbfgs=0.30,
            bc_weight_mode="uniform",
            bc_near_tangent_threshold=None,
            bc_near_tangent_factor=None,
            radiance_scale_mode="implicit_normalized",
            source_scale_mode="implicit_normalized",
            residual_scale_mode="implicit_normalized",
            reference_temperature_k=1800.0,
            explicit_radiance_scale=None,
            explicit_source_scale=None,
            explicit_residual_scale=None,
            notes=(
                "Loss weights match v18 adaptive RAR exactly.",
                "The intended new factor is hard nonnegativity through the model output transform only.",
            ),
        ),
        sampling_strategy=(
            "Surface-balanced inflow boundary sampling plus Adam-stage residual-adaptive interior collocation; LBFGS freezes the final refreshed collocation batch."
        ),
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=24,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        validation_presets=DEFAULT_DETECTOR_PRESETS,
        validation_random_rays=2048,
        checkpoint_selection_mode="validation_score",
        output_layout="formal_candidate",
        notes=(
            "This preset is a reversible nonnegative-output experiment. If validation does not improve, switch back to formal_fixbc2_scaled_bc_relax_adamwider_adaptive_rar_v1 without touching baseline code.",
            "Adaptive sampling remains the v18 configuration; only the radiance-output parameterization changes.",
        ),
        adaptive_sampling_enabled=True,
        adaptive_warmup_steps=200,
        adaptive_refresh_interval=100,
        adaptive_candidate_count=32768,
        adaptive_fraction=0.25,
        adaptive_topk_fraction=0.50,
        adaptive_score_chunk_size=512,
        output_transform="softplus",
        output_softplus_beta=4.0,
        output_offset=0.0,
    ),
    "formal_fixbc2_v26_integral_residual": ForwardQualityPreset(
        name="formal_fixbc2_v26_integral_residual",
        tier="formal_candidate",
        description=(
            "v26 rollback plus paper-inspired standard PINN integral residual "
            "weighting: keep the v26 nonnegative adaptive-RAR training setup, "
            "but make the BC and RTE losses behave like quadrature estimates "
            "over the physical phase space instead of plain sample averages."
        ),
        hidden_layers=10,
        neurons=256,
        activation="swish",
        n_theta=16,
        n_phi=32,
        n_coll=7168,
        n_boundary=6656,
        seed=42,
        wavelength_nm=560.0,
        radiance_mode="normalized",
        optimizer=OptimizerSettings(
            adam_iters=1200,
            adam_lr=1.0e-3,
            lbfgs_max_iter=2000,
            lbfgs_lr=0.5,
            lbfgs_history_size=100,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            residual_chunk_size=1024,
            gradient_accumulation=True,
            adam_early_stop_patience=120,
            adam_early_stop_warmup=200,
            adam_early_stop_min_delta=1.0e-4,
            lbfgs_boundary_relax_monitor_interval=250,
            lbfgs_boundary_relax_min_iter=1000,
            lbfgs_boundary_relax_rmse_threshold=0.08,
            lbfgs_boundary_relax_q95_threshold=0.15,
            lbfgs_boundary_relax_lambda_bc=6.0,
            notes=(
                "Matches the effective v26 budget, including the 1024 residual chunk used in the cloud run.",
                "The only intended modeling change is quadrature-style integral weighting of BC/RTE losses.",
            ),
        ),
        residual_weighting=ResidualWeightingPolicy(
            lambda_bc=6.0,
            lambda_rte_adam=0.30,
            lambda_rte_lbfgs=0.90,
            lambda_bound=0.18,
            lambda_bc_adam=6.0,
            lambda_bc_lbfgs=8.0,
            lambda_bound_adam=0.04,
            lambda_bound_lbfgs=0.30,
            bc_weight_mode="uniform",
            bc_near_tangent_threshold=None,
            bc_near_tangent_factor=None,
            radiance_scale_mode="implicit_normalized",
            source_scale_mode="implicit_normalized",
            residual_scale_mode="implicit_normalized",
            reference_temperature_k=1800.0,
            explicit_radiance_scale=None,
            explicit_source_scale=None,
            explicit_residual_scale=None,
            notes=(
                "Base loss weights match the v26 nonnegative adaptive-RAR run.",
                "standard_pinn_integral adds quadrature weights so the objective better approximates domain integrals.",
                "Center-enriched collocation points are density-corrected instead of being allowed to dominate the integral.",
                "Solid-angle weighting uses sin(theta) so the angular part better follows dOmega rather than a flat theta average.",
            ),
            quadrature_weight_mode="standard_pinn_integral",
            quadrature_use_solid_angle_measure=True,
            quadrature_center_density_correction=True,
        ),
        sampling_strategy=(
            "v26 rollback: surface-balanced inflow boundary sampling plus Adam-stage residual-adaptive interior collocation, "
            "with paper-inspired quadrature weights applied inside the training loss."
        ),
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=24,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        validation_presets=DEFAULT_DETECTOR_PRESETS,
        validation_random_rays=2048,
        checkpoint_selection_mode="validation_score",
        output_layout="formal_candidate",
        notes=(
            "This preset is intentionally additive: use it to test the standard-integral residual idea against v26 without deleting later experiments.",
            "If it regresses, switch the quality name back to formal_fixbc2_scaled_bc_relax_adamwider_adaptive_rar_v1_nonnegative.",
        ),
        adaptive_sampling_enabled=True,
        adaptive_warmup_steps=200,
        adaptive_refresh_interval=100,
        adaptive_candidate_count=32768,
        adaptive_fraction=0.25,
        adaptive_topk_fraction=0.50,
        adaptive_score_chunk_size=128,
        output_transform="softplus",
        output_softplus_beta=4.0,
        output_offset=0.0,
    ),
    "formal_fixbc2_v26_integral_residual_fixedsobol": ForwardQualityPreset(
        name="formal_fixbc2_v26_integral_residual_fixedsobol",
        tier="formal_candidate",
        description=(
            "One-factor control for the paper-inspired integral residual: "
            "keep the v26 nonnegative training setup and the quadrature-weighted "
            "BC/RTE loss, but disable residual-adaptive collocation so the effect "
            "of integral weighting itself can be isolated."
        ),
        hidden_layers=10,
        neurons=256,
        activation="swish",
        n_theta=16,
        n_phi=32,
        n_coll=7168,
        n_boundary=6656,
        seed=42,
        wavelength_nm=560.0,
        radiance_mode="normalized",
        optimizer=OptimizerSettings(
            adam_iters=1200,
            adam_lr=1.0e-3,
            lbfgs_max_iter=2000,
            lbfgs_lr=0.5,
            lbfgs_history_size=100,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            residual_chunk_size=1024,
            gradient_accumulation=True,
            adam_early_stop_patience=120,
            adam_early_stop_warmup=200,
            adam_early_stop_min_delta=1.0e-4,
            lbfgs_boundary_relax_monitor_interval=250,
            lbfgs_boundary_relax_min_iter=1000,
            lbfgs_boundary_relax_rmse_threshold=0.08,
            lbfgs_boundary_relax_q95_threshold=0.15,
            lbfgs_boundary_relax_lambda_bc=6.0,
            notes=(
                "Matches v38 integral-residual budget but keeps the collocation set fixed.",
                "Use as the clean control for whether quadrature weighting alone improves detector metrics.",
            ),
        ),
        residual_weighting=ResidualWeightingPolicy(
            lambda_bc=6.0,
            lambda_rte_adam=0.30,
            lambda_rte_lbfgs=0.90,
            lambda_bound=0.18,
            lambda_bc_adam=6.0,
            lambda_bc_lbfgs=8.0,
            lambda_bound_adam=0.04,
            lambda_bound_lbfgs=0.30,
            bc_weight_mode="uniform",
            bc_near_tangent_threshold=None,
            bc_near_tangent_factor=None,
            radiance_scale_mode="implicit_normalized",
            source_scale_mode="implicit_normalized",
            residual_scale_mode="implicit_normalized",
            reference_temperature_k=1800.0,
            explicit_radiance_scale=None,
            explicit_source_scale=None,
            explicit_residual_scale=None,
            notes=(
                "Base loss weights match the v26 nonnegative adaptive-RAR run.",
                "standard_pinn_integral adds quadrature weights so the objective better approximates domain integrals.",
                "Adaptive sampling is intentionally disabled in this preset to isolate the integral-weighting factor.",
            ),
            quadrature_weight_mode="standard_pinn_integral",
            quadrature_use_solid_angle_measure=True,
            quadrature_center_density_correction=True,
        ),
        sampling_strategy=(
            "Fixed Sobol 50/50 uniform-plus-center collocation with paper-inspired quadrature weights; "
            "adaptive collocation is disabled for one-factor attribution."
        ),
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=24,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        validation_presets=DEFAULT_DETECTOR_PRESETS,
        validation_random_rays=2048,
        checkpoint_selection_mode="validation_score",
        output_layout="formal_candidate",
        notes=(
            "This is the fixed-Sobol control for v38.",
            "Compare primarily against v29/no-adaptive and v38/adaptive-integral.",
        ),
        adaptive_sampling_enabled=False,
        output_transform="softplus",
        output_softplus_beta=4.0,
        output_offset=0.0,
    ),
    "formal_fixbc2_scaled_bc_relax_adamwider_adaptive_rar_v2_guarded": ForwardQualityPreset(
        name="formal_fixbc2_scaled_bc_relax_adamwider_adaptive_rar_v2_guarded",
        tier="formal_candidate",
        description=(
            "Boundary-guarded residual-adaptive follow-up to v18: keep the "
            "same v17/v18 network, optimizer budget, candidate pool, and loss "
            "family, but reduce the adaptive replacement fraction and keep late "
            "LBFGS boundary pressure slightly stronger."
        ),
        hidden_layers=10,
        neurons=256,
        activation="swish",
        n_theta=16,
        n_phi=32,
        n_coll=7168,
        n_boundary=6656,
        seed=42,
        wavelength_nm=560.0,
        radiance_mode="normalized",
        optimizer=OptimizerSettings(
            adam_iters=1200,
            adam_lr=1.0e-3,
            lbfgs_max_iter=2000,
            lbfgs_lr=0.5,
            lbfgs_history_size=100,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            residual_chunk_size=512,
            gradient_accumulation=True,
            adam_early_stop_patience=120,
            adam_early_stop_warmup=200,
            adam_early_stop_min_delta=1.0e-4,
            lbfgs_boundary_relax_monitor_interval=250,
            lbfgs_boundary_relax_min_iter=1000,
            lbfgs_boundary_relax_rmse_threshold=0.08,
            lbfgs_boundary_relax_q95_threshold=0.15,
            lbfgs_boundary_relax_lambda_bc=7.0,
            notes=(
                "Optimizer budget matches v18 adaptive RAR.",
                "Late LBFGS boundary relaxation now lands at 7.0 instead of 6.0 to recover part of the boundary-inflow RMSE regression observed in v18.",
            ),
        ),
        residual_weighting=ResidualWeightingPolicy(
            lambda_bc=6.0,
            lambda_rte_adam=0.30,
            lambda_rte_lbfgs=0.90,
            lambda_bound=0.18,
            lambda_bc_adam=6.0,
            lambda_bc_lbfgs=8.0,
            lambda_bound_adam=0.04,
            lambda_bound_lbfgs=0.30,
            bc_weight_mode="uniform",
            bc_near_tangent_threshold=None,
            bc_near_tangent_factor=None,
            radiance_scale_mode="implicit_normalized",
            source_scale_mode="implicit_normalized",
            residual_scale_mode="implicit_normalized",
            reference_temperature_k=1800.0,
            explicit_radiance_scale=None,
            explicit_source_scale=None,
            explicit_residual_scale=None,
            notes=(
                "Loss weights otherwise match v18 adaptive RAR.",
                "The intended changes are a smaller adaptive replacement fraction and a stronger late-stage boundary guard.",
            ),
        ),
        sampling_strategy=(
            "Boundary-guarded residual-adaptive interior collocation: Adam refresh replaces 20% of interior points, and LBFGS freezes the last refreshed batch."
        ),
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=24,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        validation_presets=DEFAULT_DETECTOR_PRESETS,
        validation_random_rays=2048,
        checkpoint_selection_mode="validation_score",
        output_layout="formal_candidate",
        notes=(
            "Use this preset after v18 when the goal is to preserve the adaptive full-field/random-validation gain while pulling boundary RMSE back toward v17.",
            "Adaptive scoring chunk size is restored to the original 512 default; only lower it by CLI override if the cloud run OOMs during refresh.",
        ),
        adaptive_sampling_enabled=True,
        adaptive_warmup_steps=200,
        adaptive_refresh_interval=100,
        adaptive_candidate_count=32768,
        adaptive_fraction=0.20,
        adaptive_topk_fraction=0.50,
        adaptive_score_chunk_size=512,
    ),
}

_FIXEDSOBOL_INTEGRAL_BASE = FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v26_integral_residual_fixedsobol"
]

FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v26_integral_residual_fixedsobol_uniform"
] = replace(
    _FIXEDSOBOL_INTEGRAL_BASE,
    name="formal_fixbc2_v26_integral_residual_fixedsobol_uniform",
    description=(
        "v43 one-factor sampling control: keep the fixed-Sobol integral-residual "
        "budget and LBFGS=2000 setup, but replace the legacy 50/50 center-enriched "
        "interior batch with a fully uniform Sobol collocation batch."
    ),
    sampling_strategy=(
        "Fixed Sobol 100% full-domain interior collocation with the same "
        "paper-inspired quadrature-weighted BC/RTE loss; adaptive collocation "
        "is disabled for one-factor attribution."
    ),
    notes=(
        "v43 isolates whether the Chapter4-era center enrichment is hurting the Chapter5 parabolic-temperature forward fit.",
        "Compare directly against v39 fixed-Sobol integral residual; optimizer, loss weights, boundary sampling, and validation suite are unchanged.",
    ),
    collocation_sampling_mode="uniform_sobol",
    collocation_center_fraction=0.0,
    collocation_boundary_shell_fraction=0.0,
)

FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v26_integral_residual_fixedsobol_mildcenter15"
] = replace(
    _FIXEDSOBOL_INTEGRAL_BASE,
    name="formal_fixbc2_v26_integral_residual_fixedsobol_mildcenter15",
    description=(
        "v44 one-factor sampling control: keep the fixed-Sobol integral-residual "
        "budget and LBFGS=2000 setup, but reduce the center-enriched interior "
        "batch from 50% to 15%."
    ),
    sampling_strategy=(
        "Fixed Sobol 85/15 full-domain-plus-center collocation with the same "
        "paper-inspired quadrature-weighted BC/RTE loss; adaptive collocation "
        "is disabled for one-factor attribution."
    ),
    notes=(
        "v44 keeps a mild center emphasis because the parabolic temperature field still has a stronger center source, but avoids the legacy 50% center overweighting.",
        "Compare directly against v39 and v43; optimizer, loss weights, boundary sampling, and validation suite are unchanged.",
    ),
    collocation_sampling_mode="uniform_center_mixed",
    collocation_center_fraction=0.15,
    collocation_boundary_shell_fraction=0.0,
)

_IDENTITY_NEGATIVE_ONLY_WEIGHTING = replace(
    _FIXEDSOBOL_INTEGRAL_BASE.residual_weighting,
    notes=(
        "Base loss weights match the v26 fixed-Sobol integral-residual run.",
        "identity output keeps PDE/source gradients from saturating at the near-zero softplus plateau.",
        "boundedness_penalty_mode=negative_only softly discourages negative radiance without hard-clipping the network output.",
    ),
    boundedness_penalty_mode="negative_only",
)

FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v26_integral_residual_fixedsobol_uniform_identity_negative"
] = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v26_integral_residual_fixedsobol_uniform"
    ],
    name="formal_fixbc2_v26_integral_residual_fixedsobol_uniform_identity_negative",
    description=(
        "v46 one-factor output-constraint follow-up to v43: keep the 100% "
        "full-domain fixed Sobol collocation policy and all optimizer/loss "
        "weights, but replace softplus output with identity plus a negative-only "
        "soft boundedness penalty."
    ),
    residual_weighting=_IDENTITY_NEGATIVE_ONLY_WEIGHTING,
    notes=(
        "v46 tests whether the v43 near-zero collapse is caused by softplus saturation rather than full-domain Sobol sampling alone.",
        "Compare directly against v43; collocation, boundary sampling, optimizer budget, and PDE/BC weights are unchanged.",
    ),
    output_transform="identity",
    output_offset=0.0,
)

FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v26_integral_residual_fixedsobol_mildcenter15_identity_negative"
] = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v26_integral_residual_fixedsobol_mildcenter15"
    ],
    name="formal_fixbc2_v26_integral_residual_fixedsobol_mildcenter15_identity_negative",
    description=(
        "v47 one-factor output-constraint follow-up to v44: keep the 85/15 "
        "full-domain-plus-center fixed Sobol collocation policy and all "
        "optimizer/loss weights, but replace softplus output with identity plus "
        "a negative-only soft boundedness penalty."
    ),
    residual_weighting=_IDENTITY_NEGATIVE_ONLY_WEIGHTING,
    notes=(
        "v47 tests whether the v44 near-zero collapse is caused by softplus saturation rather than a 15% center-enrichment policy alone.",
        "Compare directly against v44; collocation, boundary sampling, optimizer budget, and PDE/BC weights are unchanged.",
    ),
    output_transform="identity",
    output_offset=0.0,
)

_SOFTPLUS_STAGE2_NOTES = (
    "Stage 1 trains with identity output plus a negative-only penalty to avoid the softplus near-zero plateau.",
    "Stage 2 switches the same network to softplus output and runs a short L-BFGS physical-correction pass on the unchanged collocation and boundary batches.",
    "Monitor labels before_stage2_softplus and after_stage2_softplus quantify whether the hard nonnegative correction damages the target validation metrics.",
)

FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v48_uniform_identity_softplus_stage2"
] = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v26_integral_residual_fixedsobol_uniform_identity_negative"
    ],
    name="formal_fixbc2_v48_uniform_identity_softplus_stage2",
    description=(
        "v48 two-stage physical-correction test: first reproduce the v46 "
        "100% uniform fixed-Sobol identity+negative-only training, then switch "
        "the trained model to softplus output and run a short L-BFGS correction."
    ),
    notes=(
        "v48 is compared directly against v46 to decide whether returning to hard nonnegative softplus output improves boundedness without hurting detector/reference precision.",
        "Only the second-stage output transform and correction pass are new relative to v46.",
    ),
    second_stage_enabled=True,
    second_stage_output_transform="softplus",
    second_stage_output_softplus_beta=4.0,
    second_stage_output_offset=0.0,
    second_stage_adam_iters=0,
    second_stage_lbfgs_max_iter=500,
    second_stage_boundedness_penalty_mode="negative_and_above_one",
    second_stage_notes=_SOFTPLUS_STAGE2_NOTES,
)

FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v49_mildcenter15_identity_softplus_stage2"
] = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v26_integral_residual_fixedsobol_mildcenter15_identity_negative"
    ],
    name="formal_fixbc2_v49_mildcenter15_identity_softplus_stage2",
    description=(
        "v49 two-stage physical-correction test: first reproduce the v47 "
        "85/15 mild-center fixed-Sobol identity+negative-only training, then "
        "switch the trained model to softplus output and run a short L-BFGS correction."
    ),
    notes=(
        "v49 is compared directly against v47 to decide whether softplus correction is viable under the mild-center sampling policy.",
        "Only the second-stage output transform and correction pass are new relative to v47.",
    ),
    second_stage_enabled=True,
    second_stage_output_transform="softplus",
    second_stage_output_softplus_beta=4.0,
    second_stage_output_offset=0.0,
    second_stage_adam_iters=0,
    second_stage_lbfgs_max_iter=500,
    second_stage_boundedness_penalty_mode="negative_and_above_one",
    second_stage_notes=_SOFTPLUS_STAGE2_NOTES,
)

_IDENTITY_NEGATIVE_ONLY_STRONG_WEIGHTING = replace(
    _IDENTITY_NEGATIVE_ONLY_WEIGHTING,
    lambda_bound=0.36,
    lambda_bound_adam=0.08,
    lambda_bound_lbfgs=0.60,
    notes=(
        "Base PDE/BC loss weights match the v46/v47 identity-negative runs.",
        "Only the negative boundedness penalty is strengthened by 2x: lambda_bound_adam 0.04->0.08 and lambda_bound_lbfgs 0.30->0.60.",
        "The output remains identity so the learned radiance scale is not reinterpreted through a hard softplus transform.",
    ),
    boundedness_penalty_mode="negative_only",
)

FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v50_uniform_identity_negative_strong2x"
] = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v26_integral_residual_fixedsobol_uniform_identity_negative"
    ],
    name="formal_fixbc2_v50_uniform_identity_negative_strong2x",
    description=(
        "v50 one-factor boundedness follow-up to v46: keep identity output, "
        "100% uniform fixed-Sobol collocation, optimizer budget, PDE weights, "
        "and BC weights unchanged, but double the negative-only boundedness penalty."
    ),
    residual_weighting=_IDENTITY_NEGATIVE_ONLY_STRONG_WEIGHTING,
    notes=(
        "v50 tests whether stronger soft negative control can reduce unphysical negative radiance without the softplus transform shock observed in v48.",
        "Compare directly against v46; the only intended changed factor is lambda_bound_adam/lbfgs.",
    ),
    second_stage_enabled=False,
)

FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v51_mildcenter15_identity_negative_strong2x"
] = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v26_integral_residual_fixedsobol_mildcenter15_identity_negative"
    ],
    name="formal_fixbc2_v51_mildcenter15_identity_negative_strong2x",
    description=(
        "v51 one-factor boundedness follow-up to v47: keep identity output, "
        "85/15 mild-center fixed-Sobol collocation, optimizer budget, PDE "
        "weights, and BC weights unchanged, but double the negative-only boundedness penalty."
    ),
    residual_weighting=_IDENTITY_NEGATIVE_ONLY_STRONG_WEIGHTING,
    notes=(
        "v51 tests the same 2x negative-penalty change as v50 under the mild-center sampling policy.",
        "Compare directly against v47; the only intended changed factor is lambda_bound_adam/lbfgs.",
    ),
    second_stage_enabled=False,
)

FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v52_uniform_identity_negative_strong2x_points15x"
] = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v50_uniform_identity_negative_strong2x"
    ],
    name="formal_fixbc2_v52_uniform_identity_negative_strong2x_points15x",
    description=(
        "v52 one-factor point-count scaling test from v50: keep identity output, "
        "2x negative-only boundedness penalty, optimizer budget, loss weights, "
        "and uniform fixed-Sobol sampling unchanged, but increase interior and "
        "boundary training point counts by 1.5x."
    ),
    n_coll=10752,
    n_boundary=9984,
    notes=(
        "v52 tests whether more collocation and boundary points improve the current v50 mainline without changing the model, loss weights, or training iterations.",
        "Compare directly against v50; the only intended changed factors are n_coll and n_boundary.",
    ),
)

FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v53_uniform_identity_negative_strong2x_points2x"
] = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v50_uniform_identity_negative_strong2x"
    ],
    name="formal_fixbc2_v53_uniform_identity_negative_strong2x_points2x",
    description=(
        "v53 one-factor point-count scaling test from v50: keep identity output, "
        "2x negative-only boundedness penalty, optimizer budget, loss weights, "
        "and uniform fixed-Sobol sampling unchanged, but increase interior and "
        "boundary training point counts by 2x."
    ),
    n_coll=14336,
    n_boundary=13312,
    notes=(
        "v53 tests whether the point-count trend remains positive after doubling the current v50 interior and boundary batches.",
        "Compare directly against v50 and v52; the only intended changed factors are n_coll and n_boundary.",
    ),
)

_IDENTITY_NEGATIVE_ONLY_BOUND3X_WEIGHTING = replace(
    _IDENTITY_NEGATIVE_ONLY_WEIGHTING,
    lambda_bound=0.54,
    lambda_bound_adam=0.12,
    lambda_bound_lbfgs=0.90,
    notes=(
        "Base PDE/BC loss weights match the v53 point-scaled identity-negative run.",
        "Only the negative boundedness penalty is strengthened to 3x the original identity-negative setting: lambda_bound_adam 0.04->0.12 and lambda_bound_lbfgs 0.30->0.90.",
        "This sweep point tests whether stronger negative suppression can further reduce unphysical radiance without damaging detector/reference accuracy.",
    ),
    boundedness_penalty_mode="negative_only",
)

_IDENTITY_NEGATIVE_ONLY_BOUND4X_WEIGHTING = replace(
    _IDENTITY_NEGATIVE_ONLY_WEIGHTING,
    lambda_bound=0.72,
    lambda_bound_adam=0.16,
    lambda_bound_lbfgs=1.20,
    notes=(
        "Base PDE/BC loss weights match the v53 point-scaled identity-negative run.",
        "Only the negative boundedness penalty is strengthened to 4x the original identity-negative setting: lambda_bound_adam 0.04->0.16 and lambda_bound_lbfgs 0.30->1.20.",
        "This is the aggressive point in the first boundedness-weight sweep.",
    ),
    boundedness_penalty_mode="negative_only",
)

FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v54_uniform_identity_negative_strong3x_points2x"
] = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v53_uniform_identity_negative_strong2x_points2x"
    ],
    name="formal_fixbc2_v54_uniform_identity_negative_strong3x_points2x",
    description=(
        "v54 boundedness-weight sweep from v53: keep the 2x point-count "
        "mainline, identity output, optimizer budget, PDE weights, BC weights, "
        "and fixed-Sobol uniform sampling unchanged, but increase the negative-only "
        "boundedness penalty to 3x the original identity-negative value."
    ),
    residual_weighting=_IDENTITY_NEGATIVE_ONLY_BOUND3X_WEIGHTING,
    notes=(
        "v54 is the first loss-weight sweep point after v53.",
        "Compare directly against v53; the only intended changed factor is lambda_bound_adam/lbfgs.",
    ),
)

FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v55_uniform_identity_negative_strong4x_points2x"
] = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v53_uniform_identity_negative_strong2x_points2x"
    ],
    name="formal_fixbc2_v55_uniform_identity_negative_strong4x_points2x",
    description=(
        "v55 boundedness-weight sweep from v53: keep the 2x point-count "
        "mainline, identity output, optimizer budget, PDE weights, BC weights, "
        "and fixed-Sobol uniform sampling unchanged, but increase the negative-only "
        "boundedness penalty to 4x the original identity-negative value."
    ),
    residual_weighting=_IDENTITY_NEGATIVE_ONLY_BOUND4X_WEIGHTING,
    notes=(
        "v55 is the aggressive point in the first loss-weight sweep after v53.",
        "Compare directly against v53 and v54; the only intended changed factor is lambda_bound_adam/lbfgs.",
    ),
)

_IDENTITY_NEGATIVE_ONLY_BOUND4X_RTE075_WEIGHTING = replace(
    _IDENTITY_NEGATIVE_ONLY_BOUND4X_WEIGHTING,
    lambda_rte_lbfgs=0.675,
    notes=(
        "Baseline matches v55 except for the LBFGS-stage RTE loss weight.",
        "Only lambda_rte_lbfgs is reduced from 0.90 to 0.675 to test whether a softer PDE residual improves detector/reference validation.",
        "Adam-stage weights, BC weights, boundedness weights, sampling, and point counts are intentionally unchanged.",
    ),
)

_IDENTITY_NEGATIVE_ONLY_BOUND4X_RTE125_WEIGHTING = replace(
    _IDENTITY_NEGATIVE_ONLY_BOUND4X_WEIGHTING,
    lambda_rte_lbfgs=1.125,
    notes=(
        "Baseline matches v55 except for the LBFGS-stage RTE loss weight.",
        "Only lambda_rte_lbfgs is increased from 0.90 to 1.125 to test whether a tighter PDE residual improves detector/reference validation.",
        "Adam-stage weights, BC weights, boundedness weights, sampling, and point counts are intentionally unchanged.",
    ),
)

_IDENTITY_NEGATIVE_ONLY_BOUND4X_BC075_WEIGHTING = replace(
    _IDENTITY_NEGATIVE_ONLY_BOUND4X_WEIGHTING,
    lambda_bc_lbfgs=6.0,
    notes=(
        "Baseline matches v55 except for the LBFGS-stage boundary-condition loss weight.",
        "Only lambda_bc_lbfgs is reduced from 8.0 to 6.0 to test whether relaxing boundary fitting improves interior and detector validation.",
        "Adam-stage weights, RTE weights, boundedness weights, sampling, and point counts are intentionally unchanged.",
    ),
)

_IDENTITY_NEGATIVE_ONLY_BOUND4X_BC125_WEIGHTING = replace(
    _IDENTITY_NEGATIVE_ONLY_BOUND4X_WEIGHTING,
    lambda_bc_lbfgs=10.0,
    notes=(
        "Baseline matches v55 except for the LBFGS-stage boundary-condition loss weight.",
        "Only lambda_bc_lbfgs is increased from 8.0 to 10.0 to test whether stronger boundary fitting improves detector/reference validation.",
        "Adam-stage weights, RTE weights, boundedness weights, sampling, and point counts are intentionally unchanged.",
    ),
)

FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v56_uniform_identity_negative_strong4x_points2x_rte075"
] = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v55_uniform_identity_negative_strong4x_points2x"
    ],
    name="formal_fixbc2_v56_uniform_identity_negative_strong4x_points2x_rte075",
    description=(
        "v56 one-factor RTE-loss sweep from v55: keep the current 2x point-count "
        "mainline, identity output, 4x negative-only boundedness penalty, BC weights, "
        "and fixed-Sobol uniform sampling unchanged, but reduce lambda_rte_lbfgs to 0.675."
    ),
    residual_weighting=_IDENTITY_NEGATIVE_ONLY_BOUND4X_RTE075_WEIGHTING,
    notes=(
        "Compare directly against v55; the only intended changed factor is lambda_rte_lbfgs.",
        "This is the conservative lower-PDE side of the fixed-weight single-factor sweep.",
    ),
)

FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v57_uniform_identity_negative_strong4x_points2x_rte125"
] = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v55_uniform_identity_negative_strong4x_points2x"
    ],
    name="formal_fixbc2_v57_uniform_identity_negative_strong4x_points2x_rte125",
    description=(
        "v57 one-factor RTE-loss sweep from v55: keep the current 2x point-count "
        "mainline, identity output, 4x negative-only boundedness penalty, BC weights, "
        "and fixed-Sobol uniform sampling unchanged, but increase lambda_rte_lbfgs to 1.125."
    ),
    residual_weighting=_IDENTITY_NEGATIVE_ONLY_BOUND4X_RTE125_WEIGHTING,
    notes=(
        "Compare directly against v55; the only intended changed factor is lambda_rte_lbfgs.",
        "This is the tighter-PDE side of the fixed-weight single-factor sweep.",
    ),
)

FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v58_uniform_identity_negative_strong4x_points2x_bc075"
] = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v55_uniform_identity_negative_strong4x_points2x"
    ],
    name="formal_fixbc2_v58_uniform_identity_negative_strong4x_points2x_bc075",
    description=(
        "v58 one-factor BC-loss sweep from v55: keep the current 2x point-count "
        "mainline, identity output, 4x negative-only boundedness penalty, RTE weights, "
        "and fixed-Sobol uniform sampling unchanged, but reduce lambda_bc_lbfgs to 6.0."
    ),
    residual_weighting=_IDENTITY_NEGATIVE_ONLY_BOUND4X_BC075_WEIGHTING,
    notes=(
        "Compare directly against v55; the only intended changed factor is lambda_bc_lbfgs.",
        "This tests whether the current LBFGS boundary weight is over-constraining the validation directions.",
    ),
)

FORWARD_QUALITY_PRESETS[
    "formal_fixbc2_v59_uniform_identity_negative_strong4x_points2x_bc125"
] = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v55_uniform_identity_negative_strong4x_points2x"
    ],
    name="formal_fixbc2_v59_uniform_identity_negative_strong4x_points2x_bc125",
    description=(
        "v59 one-factor BC-loss sweep from v55: keep the current 2x point-count "
        "mainline, identity output, 4x negative-only boundedness penalty, RTE weights, "
        "and fixed-Sobol uniform sampling unchanged, but increase lambda_bc_lbfgs to 10.0."
    ),
    residual_weighting=_IDENTITY_NEGATIVE_ONLY_BOUND4X_BC125_WEIGHTING,
    notes=(
        "Compare directly against v55; the only intended changed factor is lambda_bc_lbfgs.",
        "This tests whether stronger LBFGS boundary fitting further improves detector-facing validation.",
    ),
)

_V67_PURE_ABSORPTION_FORWARD_OPTIMIZER = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v55_uniform_identity_negative_strong4x_points2x"
    ].optimizer,
    lbfgs_max_iter=4000,
)

FORWARD_QUALITY_PRESETS["formal_fixbc2_v67_pure_absorption_forward"] = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v55_uniform_identity_negative_strong4x_points2x"
    ],
    name="formal_fixbc2_v67_pure_absorption_forward",
    description=(
        "v67 formal pure-absorption forward candidate: start from the v55 "
        "identity-output, fixed-Sobol, 4x negative-only boundedness mainline, "
        "keep n_coll fixed, double the boundary sample count, and allow a "
        "4000-step L-BFGS cap with native PyTorch early stopping."
    ),
    optimizer=_V67_PURE_ABSORPTION_FORWARD_OPTIMIZER,
    n_boundary=26624,
    notes=(
        "This preset codifies the v67 run as the temporary formal forward model for the pure-absorption Chapter 5 case.",
        "Relative to v55/v63, the intended changes are n_boundary 13312->26624 and lbfgs_max_iter 2000->4000.",
        "Use this as the default pure-absorption forward training preset before moving to scattering or inverse-model follow-up work.",
    ),
)

_SCATTER_ISO_FORWARD_OPTIMIZER = replace(
    FORWARD_QUALITY_PRESETS["formal_fixbc2_v67_pure_absorption_forward"].optimizer,
    residual_chunk_size=512,
)

_SCATTER_ISO_FORWARD_WEIGHTING = replace(
    FORWARD_QUALITY_PRESETS[
        "formal_fixbc2_v67_pure_absorption_forward"
    ].residual_weighting,
    lambda_bc=6.0,
    lambda_rte_adam=0.30,
    lambda_rte_lbfgs=0.90,
    lambda_bound=0.18,
    lambda_bc_adam=6.0,
    lambda_bc_lbfgs=8.0,
    lambda_bound_adam=0.04,
    lambda_bound_lbfgs=0.30,
    notes=(
        "Scattering preset keeps the v67 normalized scaling and integral-style weighting.",
        "The same loss weights are used initially so the first scattering comparison isolates the physics change.",
    ),
)

FORWARD_QUALITY_PRESETS["formal_scatter_iso_v1"] = replace(
    FORWARD_QUALITY_PRESETS["formal_fixbc2_v67_pure_absorption_forward"],
    name="formal_scatter_iso_v1",
    tier="scattering_formal",
    description=(
        "Initial absorption-scattering forward preset for TH_B_IsotropicScattering. "
        "It preserves the v67 pure-absorption network family and normalized "
        "training contract while disabling pure-absorption exact-reference "
        "monitors that are not valid for sigma_s > 0."
    ),
    n_theta=16,
    n_phi=32,
    n_coll=8192,
    n_boundary=16384,
    optimizer=_SCATTER_ISO_FORWARD_OPTIMIZER,
    residual_weighting=_SCATTER_ISO_FORWARD_WEIGHTING,
    validation_presets=(),
    validation_random_rays=0,
    checkpoint_selection_mode="final_only",
    notes=(
        "Use with --case TH_B_IsotropicScattering first. TH_C_ForwardScattering should wait until TH_B is stable.",
        "Scattering residual cost scales with n_coll*n_theta*n_phi; cloud runs can still override n_coll, n_boundary, and residual_chunk_size from the CLI.",
        "Detector synthetic data for the inverse stage should be exported from the trained forward PINN rather than from the pure-absorption ray-integral reference.",
    ),
)

FORWARD_QUALITY_PRESETS["formal_scatter_forward3dc_v1"] = replace(
    FORWARD_QUALITY_PRESETS["formal_scatter_iso_v1"],
    name="formal_scatter_forward3dc_v1",
    tier="scattering_formal",
    description=(
        "Initial absorption-scattering forward preset for TH_C_ForwardScattering. "
        "It keeps the TH_B scattering training contract unchanged while switching "
        "the physical case to the Chapter 4 Case 3D_C coefficients through "
        "--case TH_C_ForwardScattering: kappa=0.5, sigma_s=4.5, g=0.8."
    ),
    notes=(
        "Use with --case TH_C_ForwardScattering for the Chapter 4 Case 3D_C forward-peaked scattering counterpart.",
        "All training-scale and loss settings intentionally match formal_scatter_iso_v1; the intended changed factor is the HG anisotropy g=0.8 from the case configuration.",
        "Detector synthetic data for the inverse stage should be exported from this trained TH_C forward PINN, not reused from TH_B.",
    ),
)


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
