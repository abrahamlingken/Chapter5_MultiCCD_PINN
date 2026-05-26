from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Current.Configs.forward_quality import get_forward_quality_preset


def test_formal_fixbc2_preset_loads_with_expected_fields():
    preset = get_forward_quality_preset("formal_fixbc2")
    assert preset.tier == "formal_candidate"
    assert preset.boundary_sampling_mode == "surface_sdotn_balanced"
    assert preset.output_layout == "formal_candidate"
    assert preset.residual_weighting.lambda_bc > 1.0
    assert preset.residual_weighting.lambda_bound > 0.0
    assert preset.residual_weighting.lambda_bc_lbfgs is not None
    assert preset.residual_weighting.lambda_bound_lbfgs is not None
    assert preset.residual_weighting.lambda_bound_lbfgs > preset.residual_weighting.lambda_bound_adam
    assert preset.residual_weighting.bc_weight_mode == "inflow_sdotn"
    assert preset.residual_weighting.bc_near_tangent_threshold is not None
    assert preset.residual_weighting.bc_near_tangent_factor is not None
    assert preset.residual_weighting.bc_near_tangent_factor > 1.0
    assert preset.n_coll >= 4096
    assert preset.n_boundary >= 4096
    assert preset.optimizer.residual_chunk_size <= 512
    assert preset.optimizer.adam_iters >= 300
    assert preset.optimizer.lbfgs_max_iter >= 300
    assert len(preset.validation_presets) == 3
    assert preset.validation_presets[0] == "GI_LOW_INFO_4DET_20x20_FOV120"
    assert preset.validation_presets[-1] == "GI_HIGH_INFO_12DET_40x40_FOV120_BOUNDARY"


def test_formal_fixbc2_hardregion_preset_enables_shell_collocation():
    preset = get_forward_quality_preset("formal_fixbc2_hardregion")
    assert preset.tier == "formal_candidate"
    assert preset.boundary_sampling_mode == "surface_sdotn_balanced"
    assert preset.output_layout == "formal_candidate"
    assert preset.residual_weighting.bc_weight_mode == "uniform"
    assert preset.collocation_sampling_mode == "uniform_center_boundary_shell"
    assert preset.collocation_center_fraction > 0.0
    assert preset.collocation_boundary_shell_fraction > 0.0
    assert (
        preset.collocation_center_fraction + preset.collocation_boundary_shell_fraction
        < 1.0
    )
    assert 0.0 < preset.collocation_boundary_shell_thickness < 0.5
    assert preset.boundary_sampling_oversample_factor <= 24


def test_formal_fixbc2_periodicval_preset_uses_v6_like_weights_and_dense_monitoring():
    preset = get_forward_quality_preset("formal_fixbc2_periodicval")
    assert preset.tier == "formal_candidate"
    assert preset.boundary_sampling_mode == "surface_sdotn_balanced"
    assert preset.output_layout == "formal_candidate"
    assert preset.residual_weighting.bc_weight_mode == "uniform"
    assert preset.residual_weighting.lambda_rte_lbfgs == 0.90
    assert preset.residual_weighting.lambda_bc_lbfgs == 8.0
    assert preset.residual_weighting.lambda_bound_lbfgs == 0.30
    assert preset.boundary_sampling_oversample_factor <= 24
    assert preset.collocation_sampling_mode == "uniform_center"
    assert preset.monitor_interval_adam == 50


def test_formal_fixbc2_scaled_preset_expands_budget_and_enables_adam_early_stop():
    preset = get_forward_quality_preset("formal_fixbc2_scaled")
    assert preset.tier == "formal_candidate"
    assert preset.boundary_sampling_mode == "surface_sdotn_balanced"
    assert preset.output_layout == "formal_candidate"
    assert preset.residual_weighting.bc_weight_mode == "uniform"
    assert preset.n_coll >= 6144
    assert preset.n_boundary >= 6144
    assert preset.optimizer.adam_iters >= 1200
    assert preset.optimizer.lbfgs_max_iter >= 2000
    assert preset.optimizer.residual_chunk_size <= 512
    assert preset.optimizer.adam_early_stop_patience > 0
    assert preset.optimizer.adam_early_stop_warmup > 0
    assert 0.0 < preset.optimizer.adam_early_stop_min_delta <= 1.0e-4


def test_formal_fixbc2_scaled_bc_relax_preset_keeps_budget_but_enables_late_bc_relaxation():
    preset = get_forward_quality_preset("formal_fixbc2_scaled_bc_relax")
    assert preset.tier == "formal_candidate"
    assert preset.boundary_sampling_mode == "surface_sdotn_balanced"
    assert preset.output_layout == "formal_candidate"
    assert preset.residual_weighting.bc_weight_mode == "uniform"
    assert preset.n_coll >= 6144
    assert preset.n_boundary >= 6144
    assert preset.optimizer.adam_iters >= 1200
    assert preset.optimizer.lbfgs_max_iter >= 2000
    assert preset.optimizer.lbfgs_boundary_relax_monitor_interval > 0
    assert preset.optimizer.lbfgs_boundary_relax_min_iter >= 1000
    assert preset.optimizer.lbfgs_boundary_relax_rmse_threshold is not None
    assert preset.optimizer.lbfgs_boundary_relax_q95_threshold is not None
    assert preset.optimizer.lbfgs_boundary_relax_lambda_bc is not None
    assert (
        preset.optimizer.lbfgs_boundary_relax_lambda_bc
        < preset.residual_weighting.lambda_bc_lbfgs
    )


def test_formal_fixbc2_scaled_bc_relax_adamwider_preset_widens_adam_sample_density():
    preset = get_forward_quality_preset("formal_fixbc2_scaled_bc_relax_adamwider")
    baseline = get_forward_quality_preset("formal_fixbc2_scaled_bc_relax")
    assert preset.tier == "formal_candidate"
    assert preset.boundary_sampling_mode == "surface_sdotn_balanced"
    assert preset.output_layout == "formal_candidate"
    assert preset.residual_weighting.bc_weight_mode == "uniform"
    assert preset.n_coll > baseline.n_coll
    assert preset.n_boundary > baseline.n_boundary
    assert preset.optimizer.adam_iters == baseline.optimizer.adam_iters
    assert preset.optimizer.lbfgs_max_iter == baseline.optimizer.lbfgs_max_iter
    assert (
        preset.optimizer.residual_chunk_size
        == baseline.optimizer.residual_chunk_size
    )
    assert preset.optimizer.lbfgs_boundary_relax_lambda_bc == (
        baseline.optimizer.lbfgs_boundary_relax_lambda_bc
    )
    assert preset.adaptive_sampling_enabled is False


def test_formal_fixbc2_adaptive_rar_preset_changes_only_sampling_switch():
    preset = get_forward_quality_preset(
        "formal_fixbc2_scaled_bc_relax_adamwider_adaptive_rar_v1"
    )
    baseline = get_forward_quality_preset("formal_fixbc2_scaled_bc_relax_adamwider")
    assert preset.tier == "formal_candidate"
    assert preset.hidden_layers == baseline.hidden_layers
    assert preset.neurons == baseline.neurons
    assert preset.n_coll == baseline.n_coll
    assert preset.n_boundary == baseline.n_boundary
    assert preset.optimizer.adam_iters == baseline.optimizer.adam_iters
    assert preset.optimizer.lbfgs_max_iter == baseline.optimizer.lbfgs_max_iter
    preset_weighting = preset.residual_weighting.to_dict()
    baseline_weighting = baseline.residual_weighting.to_dict()
    preset_weighting.pop("notes")
    baseline_weighting.pop("notes")
    assert preset_weighting == baseline_weighting
    assert preset.boundary_sampling_mode == baseline.boundary_sampling_mode
    assert preset.adaptive_sampling_enabled is True
    assert preset.adaptive_warmup_steps >= 200
    assert preset.adaptive_refresh_interval > 0
    assert preset.adaptive_candidate_count >= preset.n_coll
    assert 0.0 < preset.adaptive_fraction < 0.5
    assert 0.0 <= preset.adaptive_topk_fraction <= 1.0


def test_formal_fixbc2_adaptive_rar_nonnegative_keeps_v18_except_output_transform():
    preset = get_forward_quality_preset(
        "formal_fixbc2_scaled_bc_relax_adamwider_adaptive_rar_v1_nonnegative"
    )
    v18 = get_forward_quality_preset(
        "formal_fixbc2_scaled_bc_relax_adamwider_adaptive_rar_v1"
    )
    assert preset.tier == "formal_candidate"
    assert preset.hidden_layers == v18.hidden_layers
    assert preset.neurons == v18.neurons
    assert preset.n_coll == v18.n_coll
    assert preset.n_boundary == v18.n_boundary
    assert preset.optimizer.adam_iters == v18.optimizer.adam_iters
    assert preset.optimizer.lbfgs_max_iter == v18.optimizer.lbfgs_max_iter
    assert preset.optimizer.residual_chunk_size == v18.optimizer.residual_chunk_size
    assert preset.optimizer.lbfgs_boundary_relax_lambda_bc == (
        v18.optimizer.lbfgs_boundary_relax_lambda_bc
    )
    preset_weighting = preset.residual_weighting.to_dict()
    v18_weighting = v18.residual_weighting.to_dict()
    preset_weighting.pop("notes")
    v18_weighting.pop("notes")
    assert preset_weighting == v18_weighting
    assert preset.boundary_sampling_mode == v18.boundary_sampling_mode
    assert preset.adaptive_sampling_enabled is True
    assert preset.adaptive_warmup_steps == v18.adaptive_warmup_steps
    assert preset.adaptive_refresh_interval == v18.adaptive_refresh_interval
    assert preset.adaptive_candidate_count == v18.adaptive_candidate_count
    assert preset.adaptive_fraction == v18.adaptive_fraction
    assert preset.adaptive_topk_fraction == v18.adaptive_topk_fraction
    assert preset.adaptive_score_chunk_size == v18.adaptive_score_chunk_size
    assert v18.output_transform == "identity"
    assert preset.output_transform == "softplus"
    assert preset.output_softplus_beta == 4.0
    assert preset.output_offset == 0.0


def test_formal_fixbc2_v26_integral_residual_clones_v26_and_enables_quadrature():
    preset = get_forward_quality_preset("formal_fixbc2_v26_integral_residual")
    v26_base = get_forward_quality_preset(
        "formal_fixbc2_scaled_bc_relax_adamwider_adaptive_rar_v1_nonnegative"
    )
    assert preset.tier == "formal_candidate"
    assert preset.hidden_layers == v26_base.hidden_layers
    assert preset.neurons == v26_base.neurons
    assert preset.n_coll == v26_base.n_coll
    assert preset.n_boundary == v26_base.n_boundary
    assert preset.adaptive_sampling_enabled is True
    assert preset.adaptive_fraction == v26_base.adaptive_fraction
    assert preset.output_transform == "softplus"
    assert preset.optimizer.adam_iters == v26_base.optimizer.adam_iters
    assert preset.optimizer.lbfgs_max_iter == v26_base.optimizer.lbfgs_max_iter
    assert preset.optimizer.residual_chunk_size == 1024
    assert preset.adaptive_score_chunk_size == 128
    assert preset.residual_weighting.quadrature_weight_mode == "standard_pinn_integral"
    assert preset.residual_weighting.quadrature_use_solid_angle_measure is True
    assert preset.residual_weighting.quadrature_center_density_correction is True


def test_formal_fixbc2_v26_integral_residual_fixedsobol_disables_adaptive_only():
    preset = get_forward_quality_preset(
        "formal_fixbc2_v26_integral_residual_fixedsobol"
    )
    integral = get_forward_quality_preset("formal_fixbc2_v26_integral_residual")
    assert preset.hidden_layers == integral.hidden_layers
    assert preset.neurons == integral.neurons
    assert preset.n_coll == integral.n_coll
    assert preset.n_boundary == integral.n_boundary
    preset_optimizer = preset.optimizer.to_dict()
    integral_optimizer = integral.optimizer.to_dict()
    preset_optimizer.pop("notes")
    integral_optimizer.pop("notes")
    assert preset_optimizer == integral_optimizer
    assert preset.output_transform == integral.output_transform
    assert preset.adaptive_sampling_enabled is False
    assert integral.adaptive_sampling_enabled is True
    assert preset.residual_weighting.quadrature_weight_mode == "standard_pinn_integral"
    assert preset.residual_weighting.quadrature_use_solid_angle_measure is True
    assert preset.residual_weighting.quadrature_center_density_correction is True


def test_v43_v44_sampling_sweep_changes_only_collocation_policy():
    baseline = get_forward_quality_preset(
        "formal_fixbc2_v26_integral_residual_fixedsobol"
    )
    v43 = get_forward_quality_preset(
        "formal_fixbc2_v26_integral_residual_fixedsobol_uniform"
    )
    v44 = get_forward_quality_preset(
        "formal_fixbc2_v26_integral_residual_fixedsobol_mildcenter15"
    )
    for preset in (v43, v44):
        assert preset.hidden_layers == baseline.hidden_layers
        assert preset.neurons == baseline.neurons
        assert preset.n_coll == baseline.n_coll
        assert preset.n_boundary == baseline.n_boundary
        assert preset.optimizer.to_dict() == baseline.optimizer.to_dict()
        assert preset.residual_weighting.to_dict() == baseline.residual_weighting.to_dict()
        assert preset.boundary_sampling_mode == baseline.boundary_sampling_mode
        assert preset.boundary_sampling_oversample_factor == (
            baseline.boundary_sampling_oversample_factor
        )
        assert preset.validation_presets == baseline.validation_presets
        assert preset.validation_random_rays == baseline.validation_random_rays
        assert preset.adaptive_sampling_enabled is False
        assert preset.optimizer.lbfgs_max_iter == 2000

    assert baseline.collocation_sampling_mode == "uniform_center"
    assert v43.collocation_sampling_mode == "uniform_sobol"
    assert v43.collocation_center_fraction == 0.0
    assert v44.collocation_sampling_mode == "uniform_center_mixed"
    assert v44.collocation_center_fraction == 0.15


def test_v46_v47_identity_negative_changes_only_output_constraint():
    v43 = get_forward_quality_preset(
        "formal_fixbc2_v26_integral_residual_fixedsobol_uniform"
    )
    v44 = get_forward_quality_preset(
        "formal_fixbc2_v26_integral_residual_fixedsobol_mildcenter15"
    )
    v46 = get_forward_quality_preset(
        "formal_fixbc2_v26_integral_residual_fixedsobol_uniform_identity_negative"
    )
    v47 = get_forward_quality_preset(
        "formal_fixbc2_v26_integral_residual_fixedsobol_mildcenter15_identity_negative"
    )
    for base, preset in ((v43, v46), (v44, v47)):
        assert preset.hidden_layers == base.hidden_layers
        assert preset.neurons == base.neurons
        assert preset.n_coll == base.n_coll
        assert preset.n_boundary == base.n_boundary
        assert preset.optimizer.to_dict() == base.optimizer.to_dict()
        assert preset.collocation_sampling_mode == base.collocation_sampling_mode
        assert preset.collocation_center_fraction == base.collocation_center_fraction
        assert preset.boundary_sampling_mode == base.boundary_sampling_mode
        assert preset.adaptive_sampling_enabled is False
        assert base.output_transform == "softplus"
        assert preset.output_transform == "identity"
        assert preset.output_offset == 0.0
        base_weighting = base.residual_weighting.to_dict()
        preset_weighting = preset.residual_weighting.to_dict()
        base_weighting.pop("notes")
        preset_weighting.pop("notes")
        base_weighting["boundedness_penalty_mode"] = "negative_only"
        assert preset_weighting == base_weighting


def test_v48_v49_enable_softplus_second_stage_without_changing_stage1():
    v46 = get_forward_quality_preset(
        "formal_fixbc2_v26_integral_residual_fixedsobol_uniform_identity_negative"
    )
    v47 = get_forward_quality_preset(
        "formal_fixbc2_v26_integral_residual_fixedsobol_mildcenter15_identity_negative"
    )
    v48 = get_forward_quality_preset(
        "formal_fixbc2_v48_uniform_identity_softplus_stage2"
    )
    v49 = get_forward_quality_preset(
        "formal_fixbc2_v49_mildcenter15_identity_softplus_stage2"
    )
    for base, preset in ((v46, v48), (v47, v49)):
        assert preset.hidden_layers == base.hidden_layers
        assert preset.neurons == base.neurons
        assert preset.n_coll == base.n_coll
        assert preset.n_boundary == base.n_boundary
        assert preset.optimizer.to_dict() == base.optimizer.to_dict()
        assert preset.residual_weighting.to_dict() == base.residual_weighting.to_dict()
        assert preset.collocation_sampling_mode == base.collocation_sampling_mode
        assert preset.collocation_center_fraction == base.collocation_center_fraction
        assert preset.output_transform == "identity"
        assert preset.second_stage_enabled is True
        assert preset.second_stage_output_transform == "softplus"
        assert preset.second_stage_adam_iters == 0
        assert preset.second_stage_lbfgs_max_iter == 500
        assert (
            preset.second_stage_boundedness_penalty_mode
            == "negative_and_above_one"
        )


def test_v50_v51_strengthen_only_negative_penalty():
    v46 = get_forward_quality_preset(
        "formal_fixbc2_v26_integral_residual_fixedsobol_uniform_identity_negative"
    )
    v47 = get_forward_quality_preset(
        "formal_fixbc2_v26_integral_residual_fixedsobol_mildcenter15_identity_negative"
    )
    v50 = get_forward_quality_preset(
        "formal_fixbc2_v50_uniform_identity_negative_strong2x"
    )
    v51 = get_forward_quality_preset(
        "formal_fixbc2_v51_mildcenter15_identity_negative_strong2x"
    )
    for base, preset in ((v46, v50), (v47, v51)):
        assert preset.hidden_layers == base.hidden_layers
        assert preset.neurons == base.neurons
        assert preset.n_coll == base.n_coll
        assert preset.n_boundary == base.n_boundary
        assert preset.optimizer.to_dict() == base.optimizer.to_dict()
        assert preset.collocation_sampling_mode == base.collocation_sampling_mode
        assert preset.collocation_center_fraction == base.collocation_center_fraction
        assert preset.output_transform == "identity"
        assert preset.second_stage_enabled is False
        base_weighting = base.residual_weighting.to_dict()
        preset_weighting = preset.residual_weighting.to_dict()
        base_weighting.pop("notes")
        preset_weighting.pop("notes")
        base_weighting["lambda_bound"] = 0.36
        base_weighting["lambda_bound_adam"] = 0.08
        base_weighting["lambda_bound_lbfgs"] = 0.60
        assert preset_weighting == base_weighting


def test_v52_v53_only_increase_v50_point_counts():
    base = get_forward_quality_preset(
        "formal_fixbc2_v50_uniform_identity_negative_strong2x"
    )
    v52 = get_forward_quality_preset(
        "formal_fixbc2_v52_uniform_identity_negative_strong2x_points15x"
    )
    v53 = get_forward_quality_preset(
        "formal_fixbc2_v53_uniform_identity_negative_strong2x_points2x"
    )
    for preset, scale in ((v52, 1.5), (v53, 2.0)):
        assert preset.hidden_layers == base.hidden_layers
        assert preset.neurons == base.neurons
        assert preset.optimizer.to_dict() == base.optimizer.to_dict()
        assert preset.residual_weighting.to_dict() == base.residual_weighting.to_dict()
        assert preset.collocation_sampling_mode == base.collocation_sampling_mode
        assert preset.collocation_center_fraction == base.collocation_center_fraction
        assert preset.boundary_sampling_mode == base.boundary_sampling_mode
        assert preset.output_transform == base.output_transform
        assert preset.second_stage_enabled is False
        assert preset.n_coll == int(base.n_coll * scale)
        assert preset.n_boundary == int(base.n_boundary * scale)


def test_v54_v55_only_sweep_v53_negative_penalty_weight():
    base = get_forward_quality_preset(
        "formal_fixbc2_v53_uniform_identity_negative_strong2x_points2x"
    )
    v54 = get_forward_quality_preset(
        "formal_fixbc2_v54_uniform_identity_negative_strong3x_points2x"
    )
    v55 = get_forward_quality_preset(
        "formal_fixbc2_v55_uniform_identity_negative_strong4x_points2x"
    )
    for preset, lambda_bound, lambda_bound_adam, lambda_bound_lbfgs in (
        (v54, 0.54, 0.12, 0.90),
        (v55, 0.72, 0.16, 1.20),
    ):
        assert preset.hidden_layers == base.hidden_layers
        assert preset.neurons == base.neurons
        assert preset.n_coll == base.n_coll
        assert preset.n_boundary == base.n_boundary
        assert preset.optimizer.to_dict() == base.optimizer.to_dict()
        assert preset.collocation_sampling_mode == base.collocation_sampling_mode
        assert preset.collocation_center_fraction == base.collocation_center_fraction
        assert preset.boundary_sampling_mode == base.boundary_sampling_mode
        assert preset.output_transform == base.output_transform
        assert preset.second_stage_enabled is False
        base_weighting = base.residual_weighting.to_dict()
        preset_weighting = preset.residual_weighting.to_dict()
        base_weighting.pop("notes")
        preset_weighting.pop("notes")
        base_weighting["lambda_bound"] = lambda_bound
        base_weighting["lambda_bound_adam"] = lambda_bound_adam
        base_weighting["lambda_bound_lbfgs"] = lambda_bound_lbfgs
        assert preset_weighting == base_weighting


def test_v56_v59_only_sweep_one_lbfgs_loss_weight_from_v55():
    base = get_forward_quality_preset(
        "formal_fixbc2_v55_uniform_identity_negative_strong4x_points2x"
    )
    cases = (
        (
            "formal_fixbc2_v56_uniform_identity_negative_strong4x_points2x_rte075",
            "lambda_rte_lbfgs",
            0.675,
        ),
        (
            "formal_fixbc2_v57_uniform_identity_negative_strong4x_points2x_rte125",
            "lambda_rte_lbfgs",
            1.125,
        ),
        (
            "formal_fixbc2_v58_uniform_identity_negative_strong4x_points2x_bc075",
            "lambda_bc_lbfgs",
            6.0,
        ),
        (
            "formal_fixbc2_v59_uniform_identity_negative_strong4x_points2x_bc125",
            "lambda_bc_lbfgs",
            10.0,
        ),
    )
    for preset_name, changed_key, changed_value in cases:
        preset = get_forward_quality_preset(preset_name)
        assert preset.hidden_layers == base.hidden_layers
        assert preset.neurons == base.neurons
        assert preset.n_coll == base.n_coll
        assert preset.n_boundary == base.n_boundary
        assert preset.optimizer.to_dict() == base.optimizer.to_dict()
        assert preset.collocation_sampling_mode == base.collocation_sampling_mode
        assert preset.collocation_center_fraction == base.collocation_center_fraction
        assert preset.boundary_sampling_mode == base.boundary_sampling_mode
        assert preset.output_transform == base.output_transform
        assert preset.second_stage_enabled is False
        base_weighting = base.residual_weighting.to_dict()
        preset_weighting = preset.residual_weighting.to_dict()
        base_weighting.pop("notes")
        preset_weighting.pop("notes")
        base_weighting[changed_key] = changed_value
        assert preset_weighting == base_weighting


def test_v67_formal_pure_absorption_forward_codifies_boundary_2x_and_lbfgs_4000():
    base = get_forward_quality_preset(
        "formal_fixbc2_v55_uniform_identity_negative_strong4x_points2x"
    )
    preset = get_forward_quality_preset("formal_fixbc2_v67_pure_absorption_forward")
    assert preset.hidden_layers == base.hidden_layers
    assert preset.neurons == base.neurons
    assert preset.n_coll == base.n_coll
    assert preset.n_boundary == 26624
    assert preset.optimizer.adam_iters == base.optimizer.adam_iters
    assert preset.optimizer.lbfgs_max_iter == 4000
    assert preset.optimizer.lbfgs_lr == base.optimizer.lbfgs_lr
    assert preset.optimizer.lbfgs_history_size == base.optimizer.lbfgs_history_size
    assert preset.optimizer.lbfgs_tolerance_grad == base.optimizer.lbfgs_tolerance_grad
    assert preset.optimizer.lbfgs_tolerance_change == base.optimizer.lbfgs_tolerance_change
    assert preset.residual_weighting.to_dict() == base.residual_weighting.to_dict()
    assert preset.collocation_sampling_mode == base.collocation_sampling_mode
    assert preset.collocation_center_fraction == base.collocation_center_fraction
    assert preset.boundary_sampling_mode == base.boundary_sampling_mode
    assert preset.output_transform == base.output_transform
    assert preset.second_stage_enabled is False


def test_formal_fixbc2_adaptive_rar_v2_guarded_reduces_adaptive_fraction_and_restores_score_chunk():
    preset = get_forward_quality_preset(
        "formal_fixbc2_scaled_bc_relax_adamwider_adaptive_rar_v2_guarded"
    )
    v18 = get_forward_quality_preset(
        "formal_fixbc2_scaled_bc_relax_adamwider_adaptive_rar_v1"
    )
    assert preset.tier == "formal_candidate"
    assert preset.hidden_layers == v18.hidden_layers
    assert preset.neurons == v18.neurons
    assert preset.n_coll == v18.n_coll
    assert preset.n_boundary == v18.n_boundary
    assert preset.optimizer.adam_iters == v18.optimizer.adam_iters
    assert preset.optimizer.lbfgs_max_iter == v18.optimizer.lbfgs_max_iter
    assert preset.adaptive_sampling_enabled is True
    assert preset.adaptive_candidate_count == v18.adaptive_candidate_count
    assert preset.adaptive_refresh_interval == v18.adaptive_refresh_interval
    assert preset.adaptive_fraction == 0.20
    assert preset.adaptive_fraction < v18.adaptive_fraction
    assert preset.adaptive_score_chunk_size == 512
    assert preset.optimizer.lbfgs_boundary_relax_lambda_bc == 7.0
    assert (
        preset.optimizer.lbfgs_boundary_relax_lambda_bc
        > v18.optimizer.lbfgs_boundary_relax_lambda_bc
    )
