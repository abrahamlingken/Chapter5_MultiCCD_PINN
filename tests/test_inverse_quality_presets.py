from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Configs.inverse_quality import get_joint_inverse_quality_preset


def test_joint_inverse_scaleup_presets_are_monotone() -> None:
    baseline = get_joint_inverse_quality_preset("joint_baseline")
    medium = get_joint_inverse_quality_preset("joint_scaleup_medium")
    large = get_joint_inverse_quality_preset("joint_scaleup_large")

    assert baseline.detector_preset == medium.detector_preset == large.detector_preset
    assert baseline.reference_name == medium.reference_name == large.reference_name
    assert baseline.intensity_hidden_layers == medium.intensity_hidden_layers == large.intensity_hidden_layers
    assert baseline.intensity_neurons == medium.intensity_neurons == large.intensity_neurons
    assert baseline.ib_hidden_layers == medium.ib_hidden_layers == large.ib_hidden_layers
    assert baseline.ib_neurons == medium.ib_neurons == large.ib_neurons
    assert baseline.ib_representation == medium.ib_representation == large.ib_representation == "grid"
    assert baseline.ib_grid_shape == medium.ib_grid_shape == large.ib_grid_shape == (10, 10, 10)
    assert baseline.loss_weights.to_dict() == medium.loss_weights.to_dict() == large.loss_weights.to_dict()

    assert baseline.n_coll < medium.n_coll < large.n_coll
    assert baseline.n_boundary < medium.n_boundary < large.n_boundary
    assert baseline.measurement_batch_size < medium.measurement_batch_size < large.measurement_batch_size
    assert baseline.optimizer.adam_early_stop_patience > 0
    assert baseline.optimizer.lbfgs_early_stop_patience > 0
    assert medium.optimizer.adam_early_stop_patience == large.optimizer.adam_early_stop_patience
    assert medium.optimizer.lbfgs_early_stop_patience == large.optimizer.lbfgs_early_stop_patience
    assert medium.optimizer.adam_iters < large.optimizer.adam_iters
    assert medium.optimizer.lbfgs_max_iter < large.optimizer.lbfgs_max_iter


def test_joint_inverse_points_only_presets_change_sampling_only() -> None:
    baseline = get_joint_inverse_quality_preset("joint_baseline")
    medium = get_joint_inverse_quality_preset("joint_points_medium")
    large = get_joint_inverse_quality_preset("joint_points_large")
    xlarge = get_joint_inverse_quality_preset("joint_points_xlarge")

    presets = [baseline, medium, large, xlarge]
    assert len({preset.detector_preset for preset in presets}) == 1
    assert len({preset.reference_name for preset in presets}) == 1
    assert len({preset.measurement_batch_size for preset in presets}) == 1
    assert len({preset.intensity_hidden_layers for preset in presets}) == 1
    assert len({preset.intensity_neurons for preset in presets}) == 1
    assert len({preset.ib_hidden_layers for preset in presets}) == 1
    assert len({preset.ib_neurons for preset in presets}) == 1
    assert len({preset.ib_representation for preset in presets}) == 1
    assert len({tuple(preset.ib_grid_shape) for preset in presets}) == 1
    assert len({preset.activation for preset in presets}) == 1
    assert len({tuple(preset.reconstruction_grid_shape) for preset in presets}) == 1
    assert len({tuple(preset.boundary_sdotn_bin_edges) for preset in presets}) == 1
    assert len({preset.optimizer.to_dict().__repr__() for preset in presets}) == 1
    assert len({preset.loss_weights.to_dict().__repr__() for preset in presets}) == 1

    assert baseline.n_coll < medium.n_coll < large.n_coll < xlarge.n_coll
    assert baseline.n_boundary < medium.n_boundary < large.n_boundary < xlarge.n_boundary


def test_joint_inverse_smoke_preset_disables_early_stop() -> None:
    smoke = get_joint_inverse_quality_preset("smoke")
    assert smoke.ib_representation == "grid"
    assert smoke.ib_grid_shape == (10, 10, 10)
    assert smoke.optimizer.adam_early_stop_patience == 0
    assert smoke.optimizer.adam_early_stop_warmup == 0
    assert smoke.optimizer.adam_early_stop_min_delta == 0.0
    assert smoke.optimizer.lbfgs_early_stop_patience == 0
    assert smoke.optimizer.lbfgs_early_stop_warmup == 0
    assert smoke.optimizer.lbfgs_early_stop_min_delta == 0.0


def test_joint_v67_formal_grid10_reference_matches_forward_v67_lessons() -> None:
    preset = get_joint_inverse_quality_preset("joint_v67_formal_grid10_reference")

    assert preset.detector_preset == "GI_HIGH_INFO_12DET_40x40_FOV120_BOUNDARY"
    assert preset.ib_representation == "grid"
    assert preset.ib_grid_shape == (10, 10, 10)
    assert preset.n_coll == 14336
    assert preset.n_boundary == 26624
    assert preset.n_theta == 16
    assert preset.n_phi == 32
    assert preset.measurement_batch_size == 8192
    assert preset.boundary_sampling_oversample_factor == 24
    assert preset.optimizer.adam_iters == 1200
    assert preset.optimizer.lbfgs_max_iter == 4000
    assert preset.collocation_sampling_mode == "uniform_sobol"
    assert preset.collocation_center_fraction == 0.0
    assert preset.collocation_resample_interval == 0
    assert preset.boundary_resample_interval == 0
    assert preset.quadrature_weight_mode == "standard_pinn_integral"
    assert preset.quadrature_use_solid_angle_measure is True
    assert preset.loss_weights.lambda_i_negative > 0.0


def test_joint_v67_ib_grid_sweep_changes_only_grid_shape() -> None:
    reference_base = get_joint_inverse_quality_preset("joint_v67_formal_grid10_reference")
    selected_base = get_joint_inverse_quality_preset("joint_v67_formal_grid10_ccd30_selected")

    for grid_size in (12, 14, 16):
        for base, suffix in (
            (reference_base, "reference"),
            (selected_base, "ccd30_selected"),
        ):
            preset = get_joint_inverse_quality_preset(
                f"joint_v67_formal_grid{grid_size}_{suffix}"
            )
            assert preset.detector_preset == base.detector_preset
            assert preset.reference_name == base.reference_name
            assert preset.intensity_hidden_layers == base.intensity_hidden_layers
            assert preset.intensity_neurons == base.intensity_neurons
            assert preset.ib_representation == "grid"
            assert preset.ib_grid_shape == (grid_size, grid_size, grid_size)
            assert preset.activation == base.activation
            assert preset.n_theta == base.n_theta
            assert preset.n_phi == base.n_phi
            assert preset.n_coll == base.n_coll
            assert preset.n_boundary == base.n_boundary
            assert preset.measurement_batch_size == base.measurement_batch_size
            assert preset.optimizer.to_dict() == base.optimizer.to_dict()
            assert preset.loss_weights.to_dict() == base.loss_weights.to_dict()
            assert preset.collocation_sampling_mode == base.collocation_sampling_mode
            assert preset.boundary_resample_interval == base.boundary_resample_interval
            assert preset.quadrature_weight_mode == base.quadrature_weight_mode
            assert preset.quadrature_use_solid_angle_measure == (
                base.quadrature_use_solid_angle_measure
            )


def test_scattering_ib_grid_sweep_changes_only_grid_shape() -> None:
    bases = (
        (
            get_joint_inverse_quality_preset("joint_scatter_iso_grid10_forwardpinn"),
            "joint_scatter_iso_grid",
        ),
        (
            get_joint_inverse_quality_preset("joint_scatter_forward3dc_grid10_forwardpinn"),
            "joint_scatter_forward3dc_grid",
        ),
    )

    for base, prefix in bases:
        for grid_size in (12, 14, 16):
            preset = get_joint_inverse_quality_preset(
                f"{prefix}{grid_size}_forwardpinn"
            )
            assert preset.detector_preset == base.detector_preset
            assert preset.reference_name == base.reference_name
            assert preset.ib_representation == "grid"
            assert preset.ib_grid_shape == (grid_size, grid_size, grid_size)
            assert preset.intensity_hidden_layers == base.intensity_hidden_layers
            assert preset.intensity_neurons == base.intensity_neurons
            assert preset.n_theta == base.n_theta
            assert preset.n_phi == base.n_phi
            assert preset.n_coll == base.n_coll
            assert preset.n_boundary == base.n_boundary
            assert preset.measurement_batch_size == base.measurement_batch_size
            assert preset.optimizer.to_dict() == base.optimizer.to_dict()
            assert preset.loss_weights.to_dict() == base.loss_weights.to_dict()
