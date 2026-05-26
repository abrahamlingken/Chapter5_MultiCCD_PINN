"""Quality presets for Chapter 5 joint inverse PINN experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from Current.Configs.detector_presets import (
    DEFAULT_HIGH_DETECTOR_PRESET,
    DEFAULT_LOW_DETECTOR_PRESET,
)


@dataclass(frozen=True)
class JointInverseOptimizerSettings:
    """Optimization schedule for a joint inverse experiment."""

    adam_iters: int
    adam_lr: float
    adam_early_stop_patience: int
    adam_early_stop_warmup: int
    adam_early_stop_min_delta: float
    lbfgs_max_iter: int
    lbfgs_lr: float
    lbfgs_history_size: int
    lbfgs_tolerance_grad: float
    lbfgs_tolerance_change: float
    lbfgs_early_stop_patience: int
    lbfgs_early_stop_warmup: int
    lbfgs_early_stop_min_delta: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class JointInverseLossWeights:
    """Loss weights for measurement, PDE, boundary, and intensity sign penalty."""

    lambda_measurement: float
    lambda_pde: float
    lambda_bc: float
    lambda_i_negative: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class JointInverseQualityPreset:
    """Structured quality preset for the inverse PINN scaffold."""

    name: str
    tier: str
    description: str
    detector_preset: str
    reference_name: str
    radiance_mode: str
    reference_temperature_k: float
    intensity_hidden_layers: int
    intensity_neurons: int
    ib_hidden_layers: int
    ib_neurons: int
    ib_representation: str
    ib_grid_shape: tuple[int, int, int] | None
    activation: str
    n_theta: int
    n_phi: int
    n_coll: int
    n_boundary: int
    measurement_batch_size: int
    measurement_seed: int
    boundary_sampling_mode: str
    boundary_sampling_oversample_factor: int
    boundary_sdotn_bin_edges: tuple[float, ...]
    reconstruction_grid_shape: tuple[int, int, int]
    optimizer: JointInverseOptimizerSettings
    loss_weights: JointInverseLossWeights
    notes: tuple[str, ...]
    collocation_sampling_mode: str = "uniform_center"
    collocation_center_fraction: float = 0.5
    collocation_boundary_shell_fraction: float = 0.0
    collocation_boundary_shell_thickness: float = 0.10
    collocation_sobol_skip: int = 0
    collocation_resample_interval: int = 0
    boundary_resample_interval: int = 1
    quadrature_weight_mode: str = "sample_mean"
    quadrature_use_solid_angle_measure: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


JOINT_INVERSE_QUALITY_PRESETS: dict[str, JointInverseQualityPreset] = {
    "smoke": JointInverseQualityPreset(
        name="smoke",
        tier="smoke",
        description="Fast local/CI smoke preset for the joint inverse scaffold.",
        detector_preset=DEFAULT_LOW_DETECTOR_PRESET,
        reference_name="REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL",
        radiance_mode="normalized",
        reference_temperature_k=1800.0,
        intensity_hidden_layers=3,
        intensity_neurons=48,
        ib_hidden_layers=3,
        ib_neurons=32,
        ib_representation="grid",
        ib_grid_shape=(10, 10, 10),
        activation="swish",
        n_theta=4,
        n_phi=8,
        n_coll=128,
        n_boundary=96,
        measurement_batch_size=128,
        measurement_seed=17,
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=6,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.5, -0.2, 0.0),
        reconstruction_grid_shape=(6, 6, 6),
        optimizer=JointInverseOptimizerSettings(
            adam_iters=2,
            adam_lr=1.0e-3,
            adam_early_stop_patience=0,
            adam_early_stop_warmup=0,
            adam_early_stop_min_delta=0.0,
            lbfgs_max_iter=0,
            lbfgs_lr=0.5,
            lbfgs_history_size=50,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            lbfgs_early_stop_patience=0,
            lbfgs_early_stop_warmup=0,
            lbfgs_early_stop_min_delta=0.0,
        ),
        loss_weights=JointInverseLossWeights(
            lambda_measurement=1.0,
            lambda_pde=0.1,
            lambda_bc=0.5,
        ),
        notes=(
            "Smoke keeps the inverse very small and does not run L-BFGS.",
            "The goal is CLI, import, and loss-shape validation rather than reconstruction quality.",
            "The unknown source field uses the same 10x10x10 structured grid representation as the full inverse presets.",
        ),
    ),
    "joint_baseline": JointInverseQualityPreset(
        name="joint_baseline",
        tier="baseline",
        description=(
            "Primary pure-absorption joint inverse baseline using detector-HIGH "
            "same-ray measurements and a dual-network PINN."
        ),
        detector_preset=DEFAULT_HIGH_DETECTOR_PRESET,
        reference_name="REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL",
        radiance_mode="normalized",
        reference_temperature_k=1800.0,
        intensity_hidden_layers=8,
        intensity_neurons=128,
        ib_hidden_layers=5,
        ib_neurons=64,
        ib_representation="grid",
        ib_grid_shape=(10, 10, 10),
        activation="swish",
        n_theta=8,
        n_phi=16,
        n_coll=2048,
        n_boundary=1536,
        measurement_batch_size=4096,
        measurement_seed=42,
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=12,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        reconstruction_grid_shape=(12, 12, 12),
        optimizer=JointInverseOptimizerSettings(
            adam_iters=1000,
            adam_lr=1.0e-3,
            adam_early_stop_patience=150,
            adam_early_stop_warmup=250,
            adam_early_stop_min_delta=1.0e-4,
            lbfgs_max_iter=2000,
            lbfgs_lr=0.5,
            lbfgs_history_size=100,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            lbfgs_early_stop_patience=250,
            lbfgs_early_stop_warmup=300,
            lbfgs_early_stop_min_delta=5.0e-5,
        ),
        loss_weights=JointInverseLossWeights(
            lambda_measurement=1.0,
            lambda_pde=0.25,
            lambda_bc=0.5,
        ),
        notes=(
            "Baseline keeps the unknown source field low-dimensional through a 10x10x10 structured Ib grid.",
            "The measurement loss is dominant early, while PDE and boundary losses act as stabilizers rather than hard eliminators of data mismatch.",
            "This preset is restricted to TH_A_PureAbsorption and is designed as the stepping stone toward a later scattering-capable joint inverse workflow.",
        ),
    ),
    "joint_scaleup_medium": JointInverseQualityPreset(
        name="joint_scaleup_medium",
        tier="scaleup",
        description=(
            "Medium compute-scale lift for the pure-absorption joint inverse baseline. "
            "Model structure and detector geometry stay fixed while per-step samples and "
            "optimization budget are increased."
        ),
        detector_preset=DEFAULT_HIGH_DETECTOR_PRESET,
        reference_name="REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL",
        radiance_mode="normalized",
        reference_temperature_k=1800.0,
        intensity_hidden_layers=8,
        intensity_neurons=128,
        ib_hidden_layers=5,
        ib_neurons=64,
        ib_representation="grid",
        ib_grid_shape=(10, 10, 10),
        activation="swish",
        n_theta=8,
        n_phi=16,
        n_coll=3072,
        n_boundary=2048,
        measurement_batch_size=6144,
        measurement_seed=42,
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=12,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        reconstruction_grid_shape=(12, 12, 12),
        optimizer=JointInverseOptimizerSettings(
            adam_iters=900,
            adam_lr=1.0e-3,
            adam_early_stop_patience=150,
            adam_early_stop_warmup=250,
            adam_early_stop_min_delta=1.0e-4,
            lbfgs_max_iter=1500,
            lbfgs_lr=0.5,
            lbfgs_history_size=100,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            lbfgs_early_stop_patience=250,
            lbfgs_early_stop_warmup=300,
            lbfgs_early_stop_min_delta=5.0e-5,
        ),
        loss_weights=JointInverseLossWeights(
            lambda_measurement=1.0,
            lambda_pde=0.25,
            lambda_bc=0.5,
        ),
        notes=(
            "This preset is intended for compute-scale sensitivity checks rather than architecture changes.",
            "Compared with joint_baseline it increases collocation, boundary, and measurement batch sizes while extending both Adam and L-BFGS budgets.",
            "Any accuracy gain relative to joint_baseline can therefore be interpreted primarily as a compute-budget effect.",
        ),
    ),
    "joint_scaleup_large": JointInverseQualityPreset(
        name="joint_scaleup_large",
        tier="scaleup",
        description=(
            "Large compute-scale lift for the pure-absorption joint inverse baseline. "
            "Use this preset when studying whether inverse accuracy plateaus under a "
            "substantially larger optimization budget."
        ),
        detector_preset=DEFAULT_HIGH_DETECTOR_PRESET,
        reference_name="REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL",
        radiance_mode="normalized",
        reference_temperature_k=1800.0,
        intensity_hidden_layers=8,
        intensity_neurons=128,
        ib_hidden_layers=5,
        ib_neurons=64,
        ib_representation="grid",
        ib_grid_shape=(10, 10, 10),
        activation="swish",
        n_theta=8,
        n_phi=16,
        n_coll=4096,
        n_boundary=3072,
        measurement_batch_size=8192,
        measurement_seed=42,
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=12,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        reconstruction_grid_shape=(12, 12, 12),
        optimizer=JointInverseOptimizerSettings(
            adam_iters=1200,
            adam_lr=1.0e-3,
            adam_early_stop_patience=150,
            adam_early_stop_warmup=250,
            adam_early_stop_min_delta=1.0e-4,
            lbfgs_max_iter=2000,
            lbfgs_lr=0.5,
            lbfgs_history_size=100,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            lbfgs_early_stop_patience=250,
            lbfgs_early_stop_warmup=300,
            lbfgs_early_stop_min_delta=5.0e-5,
        ),
        loss_weights=JointInverseLossWeights(
            lambda_measurement=1.0,
            lambda_pde=0.25,
            lambda_bc=0.5,
        ),
        notes=(
            "Large preset keeps the same detector, networks, and losses as joint_baseline.",
            "Only the optimization budget and batch/sample counts are increased so scale-vs-accuracy conclusions remain interpretable.",
            "This is the first preset to try after joint_scaleup_medium if inverse accuracy still appears budget-limited.",
        ),
    ),
    "joint_points_medium": JointInverseQualityPreset(
        name="joint_points_medium",
        tier="points_only",
        description=(
            "Point-count sensitivity preset with moderately increased interior and boundary samples "
            "while keeping optimizer budget, detector geometry, measurement batch size, and model size fixed."
        ),
        detector_preset=DEFAULT_HIGH_DETECTOR_PRESET,
        reference_name="REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL",
        radiance_mode="normalized",
        reference_temperature_k=1800.0,
        intensity_hidden_layers=8,
        intensity_neurons=128,
        ib_hidden_layers=5,
        ib_neurons=64,
        ib_representation="grid",
        ib_grid_shape=(10, 10, 10),
        activation="swish",
        n_theta=8,
        n_phi=16,
        n_coll=3072,
        n_boundary=2048,
        measurement_batch_size=4096,
        measurement_seed=42,
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=12,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        reconstruction_grid_shape=(12, 12, 12),
        optimizer=JointInverseOptimizerSettings(
            adam_iters=1000,
            adam_lr=1.0e-3,
            adam_early_stop_patience=150,
            adam_early_stop_warmup=250,
            adam_early_stop_min_delta=1.0e-4,
            lbfgs_max_iter=2000,
            lbfgs_lr=0.5,
            lbfgs_history_size=100,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            lbfgs_early_stop_patience=250,
            lbfgs_early_stop_warmup=300,
            lbfgs_early_stop_min_delta=5.0e-5,
        ),
        loss_weights=JointInverseLossWeights(
            lambda_measurement=1.0,
            lambda_pde=0.25,
            lambda_bc=0.5,
        ),
        notes=(
            "Use this preset to isolate how inverse accuracy responds to more collocation and boundary samples alone.",
            "Compared with joint_baseline, only n_coll and n_boundary are increased.",
            "Measurement batch size and optimization schedule are intentionally unchanged.",
        ),
    ),
    "joint_points_large": JointInverseQualityPreset(
        name="joint_points_large",
        tier="points_only",
        description=(
            "Larger point-count sensitivity preset with higher interior and boundary sampling density "
            "while keeping all non-sampling hyperparameters unchanged."
        ),
        detector_preset=DEFAULT_HIGH_DETECTOR_PRESET,
        reference_name="REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL",
        radiance_mode="normalized",
        reference_temperature_k=1800.0,
        intensity_hidden_layers=8,
        intensity_neurons=128,
        ib_hidden_layers=5,
        ib_neurons=64,
        ib_representation="grid",
        ib_grid_shape=(10, 10, 10),
        activation="swish",
        n_theta=8,
        n_phi=16,
        n_coll=4096,
        n_boundary=3072,
        measurement_batch_size=4096,
        measurement_seed=42,
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=12,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        reconstruction_grid_shape=(12, 12, 12),
        optimizer=JointInverseOptimizerSettings(
            adam_iters=1000,
            adam_lr=1.0e-3,
            adam_early_stop_patience=150,
            adam_early_stop_warmup=250,
            adam_early_stop_min_delta=1.0e-4,
            lbfgs_max_iter=2000,
            lbfgs_lr=0.5,
            lbfgs_history_size=100,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            lbfgs_early_stop_patience=250,
            lbfgs_early_stop_warmup=300,
            lbfgs_early_stop_min_delta=5.0e-5,
        ),
        loss_weights=JointInverseLossWeights(
            lambda_measurement=1.0,
            lambda_pde=0.25,
            lambda_bc=0.5,
        ),
        notes=(
            "This preset extends the points-only sweep further upward without changing training budget or measurement batch size.",
            "It is intended to test whether inverse accuracy still correlates with denser PDE and boundary sampling alone.",
            "Keep this preset in the same comparison table as joint_baseline and joint_points_medium for a clean sampling-density study.",
        ),
    ),
    "joint_points_xlarge": JointInverseQualityPreset(
        name="joint_points_xlarge",
        tier="points_only",
        description=(
            "Aggressive point-count sensitivity preset for testing whether inverse accuracy plateaus "
            "under substantially denser interior and boundary sampling with fixed optimizer settings."
        ),
        detector_preset=DEFAULT_HIGH_DETECTOR_PRESET,
        reference_name="REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL",
        radiance_mode="normalized",
        reference_temperature_k=1800.0,
        intensity_hidden_layers=8,
        intensity_neurons=128,
        ib_hidden_layers=5,
        ib_neurons=64,
        ib_representation="grid",
        ib_grid_shape=(10, 10, 10),
        activation="swish",
        n_theta=8,
        n_phi=16,
        n_coll=6144,
        n_boundary=4096,
        measurement_batch_size=4096,
        measurement_seed=42,
        boundary_sampling_mode="surface_sdotn_balanced",
        boundary_sampling_oversample_factor=12,
        boundary_sdotn_bin_edges=(-1.001, -0.8, -0.6, -0.4, -0.2, 0.0),
        reconstruction_grid_shape=(12, 12, 12),
        optimizer=JointInverseOptimizerSettings(
            adam_iters=1000,
            adam_lr=1.0e-3,
            adam_early_stop_patience=150,
            adam_early_stop_warmup=250,
            adam_early_stop_min_delta=1.0e-4,
            lbfgs_max_iter=2000,
            lbfgs_lr=0.5,
            lbfgs_history_size=100,
            lbfgs_tolerance_grad=1.0e-7,
            lbfgs_tolerance_change=1.0e-9,
            lbfgs_early_stop_patience=250,
            lbfgs_early_stop_warmup=300,
            lbfgs_early_stop_min_delta=5.0e-5,
        ),
        loss_weights=JointInverseLossWeights(
            lambda_measurement=1.0,
            lambda_pde=0.25,
            lambda_bc=0.5,
        ),
        notes=(
            "Only n_coll and n_boundary are changed relative to joint_baseline.",
            "Use this preset only if GPU memory remains comfortable under joint_points_large.",
            "It is designed for the final step in a point-density-vs-accuracy sweep.",
        ),
    ),
}

_V67_FORMAL_INVERSE_OPTIMIZER = replace(
    JOINT_INVERSE_QUALITY_PRESETS["joint_scaleup_large"].optimizer,
    adam_iters=1200,
    lbfgs_max_iter=4000,
)

_V67_FORMAL_INVERSE_LOSS_WEIGHTS = replace(
    JOINT_INVERSE_QUALITY_PRESETS["joint_scaleup_large"].loss_weights,
    lambda_i_negative=5.0e-2,
)

JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid10_reference"] = replace(
    JOINT_INVERSE_QUALITY_PRESETS["joint_scaleup_large"],
    name="joint_v67_formal_grid10_reference",
    tier="formal_v67",
    description=(
        "Formal pure-absorption joint inverse preset aligned with the v67 forward "
        "candidate: 10x10x10 structured Ib grid, detector-HIGH reference "
        "measurements, full-domain fixed Sobol collocation, doubled boundary "
        "constraint count, quadrature-weighted PDE/BC losses, and a soft "
        "negative-radiance penalty on the I-network."
    ),
    n_coll=14336,
    n_boundary=26624,
    n_theta=16,
    n_phi=32,
    measurement_batch_size=8192,
    boundary_sampling_oversample_factor=24,
    optimizer=_V67_FORMAL_INVERSE_OPTIMIZER,
    loss_weights=_V67_FORMAL_INVERSE_LOSS_WEIGHTS,
    collocation_sampling_mode="uniform_sobol",
    collocation_center_fraction=0.0,
    collocation_boundary_shell_fraction=0.0,
    collocation_boundary_shell_thickness=0.10,
    collocation_sobol_skip=0,
    collocation_resample_interval=0,
    boundary_resample_interval=0,
    quadrature_weight_mode="standard_pinn_integral",
    quadrature_use_solid_angle_measure=True,
    notes=(
        "This is the first inverse preset to use the v67 forward model lessons directly.",
        "The CCD measurement set remains the HIGH 12-detector 40x40 boundary preset; n_boundary is the zero-inflow BC training count, not the detector ray count.",
        "Use this with REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL first to benchmark inverse quality without adding forward-PINN measurement error.",
    ),
)

JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid10_ccd30_selected"] = replace(
    JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid10_reference"],
    name="joint_v67_formal_grid10_ccd30_selected",
    description=(
        "Formal pure-absorption joint inverse preset after the Gao-style CCD "
        "parameter sweep. It keeps the v67 inverse physics/training settings "
        "but switches the detector measurement preset to the current best "
        "full-PINN cross-checked choice: 12 side-face detector points with a "
        "30x30 direction grid."
    ),
    detector_preset="GI_HIGH_INFO_12DET_30x30_FOV120_BOUNDARY",
    notes=(
        "Selected after comparing Gao-style response-matrix pre-screening with full joint PINN inverse sweeps.",
        "The response-matrix pre-screen favored 12DET_LCU_50x50 under 2% measurement noise, but existing full PINN runs favored 12DET_30x30 on temperature relL2, RMSE, mean relative error, and max relative error.",
        "Use this preset as the current formal pure-absorption inverse setting; keep 40x40/50x50 as robustness candidates for future noisy or scattering cases.",
    ),
)

for _grid_size in (12, 14, 16):
    _grid_shape = (_grid_size, _grid_size, _grid_size)
    JOINT_INVERSE_QUALITY_PRESETS[
        f"joint_v67_formal_grid{_grid_size}_reference"
    ] = replace(
        JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid10_reference"],
        name=f"joint_v67_formal_grid{_grid_size}_reference",
        description=(
            f"Single-factor Ib-grid resolution sweep from the v67 formal "
            f"pure-absorption inverse reference preset: enlarge the structured "
            f"Ib grid from 10x10x10 to {_grid_size}x{_grid_size}x{_grid_size} "
            f"while keeping detector data, I-network, sampling, losses, and "
            f"optimizer settings unchanged."
        ),
        ib_grid_shape=_grid_shape,
        notes=(
            f"Use this preset to test whether the 10x10x10 structured Ib field is the active accuracy bottleneck.",
            "This is a strict single-factor grid-resolution sweep; do not change detector geometry or loss weights in the same run.",
            "The reconstruction grid remains 12x12x12 so reported metrics stay directly comparable with existing grid10 results.",
        ),
    )
    JOINT_INVERSE_QUALITY_PRESETS[
        f"joint_v67_formal_grid{_grid_size}_ccd30_selected"
    ] = replace(
        JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid10_ccd30_selected"],
        name=f"joint_v67_formal_grid{_grid_size}_ccd30_selected",
        description=(
            f"Single-factor Ib-grid resolution sweep from the current CCD30 "
            f"selected pure-absorption inverse preset: enlarge the structured "
            f"Ib grid from 10x10x10 to {_grid_size}x{_grid_size}x{_grid_size}."
        ),
        ib_grid_shape=_grid_shape,
        notes=(
            f"Matches joint_v67_formal_grid10_ccd30_selected except for ib_grid_shape={_grid_shape}.",
            "Use this as the main pure-absorption Ib-grid saturation check after the CCD geometry selection step.",
            "Keep measurement noise, detector preset, and optimizer schedule fixed across grid10/grid12/grid14/grid16.",
        ),
    )

for _layers, _neurons in ((4, 64), (6, 64), (8, 64), (6, 96)):
    _arch_name = f"i{_layers}x{_neurons}"
    JOINT_INVERSE_QUALITY_PRESETS[
        f"joint_v67_formal_grid12_ccd30_{_arch_name}"
    ] = replace(
        JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid12_ccd30_selected"],
        name=f"joint_v67_formal_grid12_ccd30_{_arch_name}",
        tier="i_network_sweep",
        description=(
            "Single-factor I-network capacity sweep from the current formal "
            "pure-absorption inverse setting. It keeps the 12x12x12 structured "
            "Ib grid, CCD30 detector data, collocation/boundary samples, loss "
            "weights, and optimizer schedule fixed, changing only the "
            f"radiative-intensity MLP to {_layers} hidden layers with "
            f"{_neurons} neurons per layer."
        ),
        intensity_hidden_layers=_layers,
        intensity_neurons=_neurons,
        notes=(
            "Use this preset only for the controlled I-network-capacity sweep.",
            "The target comparison is the existing 8x128 baseline under the same grid12 CCD30 selected setup.",
            "Run at least three random seeds before drawing conclusions because inverse PINNs can be seed-sensitive.",
        ),
    )

JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid12_ccd30_i4x64_tanh"] = replace(
    JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid12_ccd30_i4x64"],
    name="joint_v67_formal_grid12_ccd30_i4x64_tanh",
    tier="activation_sweep",
    description=(
        "Single-factor activation-function sweep from the selected pure-"
        "absorption inverse setting. It keeps the 18CCD-capable grid12/i4x64 "
        "training configuration and changes "
        "only the radiative-intensity MLP activation from swish to tanh."
    ),
    activation="tanh",
    notes=(
        "Use this preset only for the swish-vs-tanh activation comparison.",
        "Keep detector geometry, Ib grid, sample counts, loss weights, and optimizer schedule unchanged.",
        "The selected formal pure-absorption setting omits the obsolete Ib-smoothness prior.",
    ),
)

JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid12_ccd30_i4x64_forwardpinn"] = replace(
    JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid12_ccd30_i4x64"],
    name="joint_v67_formal_grid12_ccd30_i4x64_forwardpinn",
    tier="forward_pinn_measurement",
    description=(
        "Same pure-absorption inverse configuration as the selected grid12/i4x64 "
        "setting, but the detector measurements are read from the trained "
        "forward-PINN synthetic dataset under Artifacts/CCD_Synthetic instead "
        "of the independent ray-integral reference."
    ),
    reference_name="REF_FORWARD_PINN_DATASET",
    notes=(
        "Use this preset after exporting I_exa.npy with Current.Evaluation.generate_ccd_synthetic_dataset.",
        "The detector-preset geometry can still be overridden from the command line; reference_name stays on the forward-PINN dataset route.",
        "This isolates the effect of replacing exact detector rays with forward-PINN-predicted detector rays.",
    ),
)

JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid12_ccd30_i4x64_ibmlp4x64"] = replace(
    JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid12_ccd30_i4x64"],
    name="joint_v67_formal_grid12_ccd30_i4x64_ibmlp4x64",
    tier="ib_representation_sweep",
    description=(
        "Single-factor Ib representation comparison from the selected pure-"
        "absorption inverse setting. It keeps the I-network at 4x64 with "
        "swish and the 18CCD-capable training configuration, changing only "
        "Ib from the 12x12x12 structured "
        "grid to a nonnegative MLP with 4 hidden layers and 64 neurons."
    ),
    ib_representation="mlp",
    ib_grid_shape=None,
    ib_hidden_layers=4,
    ib_neurons=64,
    notes=(
        "Use this preset only for the structured-grid-vs-MLP Ib representation comparison.",
        "Keep detector geometry, I-network, sample counts, activation, loss weights, and optimizer schedule unchanged.",
        "The Ib MLP is intentionally set to 4x64 as the first low-complexity neural source-field baseline.",
    ),
)

JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid12_ccd30_i4x64_ibmlp4x64_forwardpinn"] = replace(
    JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid12_ccd30_i4x64_ibmlp4x64"],
    name="joint_v67_formal_grid12_ccd30_i4x64_ibmlp4x64_forwardpinn",
    tier="forward_pinn_measurement",
    description=(
        "Ib-MLP representation comparison variant that replaces the independent "
        "ray-integral detector data with detector-ray values predicted by the "
        "trained forward PINN."
    ),
    reference_name="REF_FORWARD_PINN_DATASET",
    notes=(
        "Use this preset only after a matching forward-PINN CCD_Synthetic dataset exists for the chosen detector preset.",
        "It keeps the Ib-MLP architecture at 4x64 and changes only the measurement source route.",
        "This is the paired comparison for the grid-based forward-PINN-measurement preset.",
    ),
)

_SCATTERING_INVERSE_OPTIMIZER = replace(
    JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid10_reference"].optimizer,
    adam_iters=1200,
    lbfgs_max_iter=4000,
)

_SCATTERING_INVERSE_LOSS_WEIGHTS = replace(
    JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid10_reference"].loss_weights,
    lambda_measurement=1.0,
    lambda_pde=0.25,
    lambda_bc=0.5,
    lambda_i_negative=5.0e-2,
)

_CURRENT_18CCD_30X30_DETECTOR_PRESET = (
    "GI_HIGH_INFO_18DET_30x30_FOV120_ZDIAG020508_BOUNDARY"
)

_CURRENT_STABLE_SCATTERING_INVERSE_LOSS_WEIGHTS = _SCATTERING_INVERSE_LOSS_WEIGHTS

JOINT_INVERSE_QUALITY_PRESETS["joint_scatter_iso_grid10_forwardpinn"] = replace(
    JOINT_INVERSE_QUALITY_PRESETS["joint_v67_formal_grid10_reference"],
    name="joint_scatter_iso_grid10_forwardpinn",
    tier="scattering_formal",
    description=(
        "Initial absorption-scattering joint inverse preset for TH_B_IsotropicScattering. "
        "Measurements are expected to come from CCD_Synthetic/<case>/<preset>/I_exa.npy "
        "generated by a trained scattering forward PINN."
    ),
    detector_preset="GI_HIGH_INFO_12DET_40x40_FOV120_BOUNDARY",
    reference_name="REF_SCATTERING_FORWARD_PINN",
    n_theta=16,
    n_phi=32,
    n_coll=8192,
    n_boundary=16384,
    measurement_batch_size=8192,
    optimizer=_SCATTERING_INVERSE_OPTIMIZER,
    loss_weights=_SCATTERING_INVERSE_LOSS_WEIGHTS,
    notes=(
        "Use this preset with --case TH_B_IsotropicScattering after exporting a matching forward-PINN detector dataset.",
        "The Ib field remains the 10x10x10 structured grid used in the stable pure-absorption inverse model.",
        "The PDE residual now includes the sigma_s angular scattering integral; pure-absorption presets remain unchanged.",
        "If cloud memory is tight, reduce --n-coll first or lower --measurement-batch-size; detector geometry and case name should remain fixed for clean comparisons.",
    ),
)

JOINT_INVERSE_QUALITY_PRESETS["joint_scatter_iso_grid12_ccd30_i4x64_forwardpinn"] = replace(
    JOINT_INVERSE_QUALITY_PRESETS["joint_scatter_iso_grid10_forwardpinn"],
    name="joint_scatter_iso_grid12_ccd30_i4x64_forwardpinn",
    tier="scattering_current_stable",
    description=(
        "Current stable inverse configuration transferred from the pure-"
        "absorption study to TH_B isotropic scattering. It keeps the scattering "
        "physics residual, but uses the selected 18CCD 30x30 detector layout, "
        "a 4x64 I-network, a 12x12x12 structured Ib grid, swish activation, "
        "and the v67 formal sample budget."
    ),
    detector_preset=_CURRENT_18CCD_30X30_DETECTOR_PRESET,
    intensity_hidden_layers=4,
    intensity_neurons=64,
    ib_grid_shape=(12, 12, 12),
    activation="swish",
    n_coll=14336,
    n_boundary=26624,
    measurement_batch_size=8192,
    loss_weights=_CURRENT_STABLE_SCATTERING_INVERSE_LOSS_WEIGHTS,
    notes=(
        "Use this preset with --case TH_B_IsotropicScattering after exporting a matching 18CCD 30x30 forward-PINN detector dataset.",
        "The intended transferred factors are detector layout, detector resolution, I-network size, Ib-grid size, and activation.",
        "The scattering residual and TH_B medium parameters remain controlled by the case configuration and are not replaced by pure-absorption physics.",
        "If cloud memory is tight, lower --inverse-residual-chunk-size first; keep detector_preset and model architecture fixed for clean comparisons.",
    ),
)

JOINT_INVERSE_QUALITY_PRESETS["joint_scatter_forward3dc_grid10_forwardpinn"] = replace(
    JOINT_INVERSE_QUALITY_PRESETS["joint_scatter_iso_grid10_forwardpinn"],
    name="joint_scatter_forward3dc_grid10_forwardpinn",
    tier="scattering_formal",
    description=(
        "Absorption-scattering joint inverse preset for TH_C_ForwardScattering, "
        "matching the Chapter 4 Case 3D_C medium parameters "
        "kappa=0.5, sigma_s=4.5, and HG anisotropy g=0.8. "
        "Measurements are expected from CCD_Synthetic/<case>/<preset>/I_exa.npy "
        "generated by the matching TH_C forward PINN."
    ),
    reference_name="REF_FORWARD_PINN_DATASET",
    notes=(
        "Use this preset with --case TH_C_ForwardScattering after exporting a matching forward-PINN detector dataset.",
        "It intentionally keeps the TH_B scattering inverse scale, grid10 Ib representation, and loss weights unchanged so the physical anisotropy change can be attributed cleanly.",
        "For cloud memory, prefer --inverse-residual-chunk-size and --scattering-eval-chunk-size over reducing detector measurements.",
    ),
)

JOINT_INVERSE_QUALITY_PRESETS[
    "joint_scatter_forward3dc_grid12_ccd30_i4x64_forwardpinn"
] = replace(
    JOINT_INVERSE_QUALITY_PRESETS["joint_scatter_forward3dc_grid10_forwardpinn"],
    name="joint_scatter_forward3dc_grid12_ccd30_i4x64_forwardpinn",
    tier="scattering_current_stable",
    description=(
        "Current stable inverse configuration transferred from the pure-"
        "absorption study to TH_C forward-scattering / Chapter 4 3D_C medium. "
        "It preserves the TH_C kappa, sigma_s, and HG anisotropy from the case "
        "configuration while using the selected 18CCD 30x30 detector layout, "
        "4x64 I-network, 12x12x12 structured Ib grid, and swish activation."
    ),
    detector_preset=_CURRENT_18CCD_30X30_DETECTOR_PRESET,
    reference_name="REF_FORWARD_PINN_DATASET",
    intensity_hidden_layers=4,
    intensity_neurons=64,
    ib_grid_shape=(12, 12, 12),
    activation="swish",
    n_coll=14336,
    n_boundary=26624,
    measurement_batch_size=8192,
    loss_weights=_CURRENT_STABLE_SCATTERING_INVERSE_LOSS_WEIGHTS,
    notes=(
        "Use this preset with --case TH_C_ForwardScattering after exporting a matching 18CCD 30x30 forward-PINN detector dataset.",
        "It intentionally matches the selected pure-absorption inverse model parameters while keeping the TH_C forward-scattering medium parameters unchanged.",
        "For cloud memory, tune --inverse-residual-chunk-size and --scattering-eval-chunk-size before changing the model or detector layout.",
    ),
)

for _grid_size in (12, 14, 16):
    _grid_shape = (_grid_size, _grid_size, _grid_size)
    JOINT_INVERSE_QUALITY_PRESETS[
        f"joint_scatter_iso_grid{_grid_size}_forwardpinn"
    ] = replace(
        JOINT_INVERSE_QUALITY_PRESETS["joint_scatter_iso_grid10_forwardpinn"],
        name=f"joint_scatter_iso_grid{_grid_size}_forwardpinn",
        description=(
            f"Single-factor Ib-grid resolution sweep for TH_B isotropic "
            f"scattering inverse reconstruction: enlarge the structured Ib "
            f"grid to {_grid_size}x{_grid_size}x{_grid_size} while preserving "
            f"the grid10 scattering inverse training contract."
        ),
        ib_grid_shape=_grid_shape,
        notes=(
            f"Matches joint_scatter_iso_grid10_forwardpinn except for ib_grid_shape={_grid_shape}.",
            "Use after the pure-absorption grid sweep if the structured-grid cap still appears plausible in scattering cases.",
        ),
    )
    JOINT_INVERSE_QUALITY_PRESETS[
        f"joint_scatter_forward3dc_grid{_grid_size}_forwardpinn"
    ] = replace(
        JOINT_INVERSE_QUALITY_PRESETS["joint_scatter_forward3dc_grid10_forwardpinn"],
        name=f"joint_scatter_forward3dc_grid{_grid_size}_forwardpinn",
        description=(
            f"Single-factor Ib-grid resolution sweep for TH_C forward-scattering "
            f"inverse reconstruction with the structured Ib grid enlarged to "
            f"{_grid_size}x{_grid_size}x{_grid_size}."
        ),
        ib_grid_shape=_grid_shape,
        notes=(
            f"Matches joint_scatter_forward3dc_grid10_forwardpinn except for ib_grid_shape={_grid_shape}.",
            "Keep the forward-PINN measurement dataset fixed when comparing grid sizes.",
        ),
    )


def get_joint_inverse_quality_preset(name: str) -> JointInverseQualityPreset:
    try:
        return JOINT_INVERSE_QUALITY_PRESETS[name]
    except KeyError as exc:
        valid = ", ".join(sorted(JOINT_INVERSE_QUALITY_PRESETS))
        raise KeyError(
            f"Unknown joint inverse quality preset '{name}'. Valid presets: {valid}"
        ) from exc


def list_joint_inverse_quality_preset_names() -> list[str]:
    return list(JOINT_INVERSE_QUALITY_PRESETS.keys())
