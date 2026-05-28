from __future__ import annotations

import json
import sys
from pathlib import Path
import shutil

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Configs.thermal_cases import get_thermal_case
from Current.Training.inverse_joint_helpers import (
    build_forward_physics_for_inverse,
    build_inverse_quadrature_weights,
    sample_inverse_collocation_batch,
)
from Current.Training.train_3d_thermal_inverse_joint import train_joint_inverse


class _Args:
    case = "TH_A_PureAbsorption"
    quality = "smoke"
    detector_preset = "GI_LOW_INFO_4DET_20x20_FOV120"
    reference_name = "REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL"
    noise_level = 0.0
    noise_seed = 123
    noise_model = "relative_gaussian"
    single_camera_gain_camera_index = 0
    results_root = None
    run_name = "smoke_joint_inverse_pytest"
    seed_index = 0
    n_coll = None
    n_boundary = None
    measurement_batch_size = None
    adam_iters = None
    lbfgs_max_iter = None
    execute_training = True


def test_joint_inverse_smoke_run() -> None:
    args = _Args()
    tmp_root = ROOT / ".pytest_tmp_inverse_joint"
    shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    try:
        args.results_root = str(tmp_root / "Results")
        train_joint_inverse(args)
        run_dir = Path(args.results_root) / args.case / args.run_name / "seed_000"
        assert (run_dir / "joint_inverse_summary.json").exists()
        assert (run_dir / "intensity_model_state_dict.pt").exists()
        assert (run_dir / "ib_model_state_dict.pt").exists()
        summary = json.loads((run_dir / "joint_inverse_summary.json").read_text(encoding="utf-8"))
        assert summary["evaluation"]["measurement_fit"]["count"] > 0
        assert summary["evaluation"]["temperature_reconstruction"]["count"] > 0
        assert summary["quality_preset"]["ib_representation"] == "grid"
        assert summary["quality_preset"]["ib_grid_shape"] == [10, 10, 10]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def test_inverse_uniform_sobol_sampler_and_quadrature_weights() -> None:
    case_config = get_thermal_case("TH_A_PureAbsorption")
    physics = build_forward_physics_for_inverse(
        case_config=case_config,
        wavelength_nm=float(case_config.wavelength_nm),
        n_theta=4,
        n_phi=8,
        radiance_mode="normalized",
        reference_temperature_k=1800.0,
        device=torch.device("cpu"),
    )
    coords, _, summary = sample_inverse_collocation_batch(
        physics=physics,
        n_collocation=64,
        sampling_seed=42,
        sampling_mode="uniform_sobol",
        center_fraction=0.0,
        boundary_shell_fraction=0.0,
    )
    assert coords.shape == (64, 5)
    assert summary["sampling_mode"] == "uniform_sobol"
    assert summary["uniform_count"] == 64
    assert summary["center_count"] == 0

    weights, stats = build_inverse_quadrature_weights(
        coords_5d=coords,
        quadrature_weight_mode="standard_pinn_integral",
        use_solid_angle_measure=True,
        stats_prefix="pde",
    )
    assert weights is not None
    assert stats["pde_quadrature_standard_pinn_integral"] == 1.0
    assert stats["pde_solid_angle_weighting"] == 1.0
    assert abs(float(torch.mean(weights)) - 1.0) < 1.0e-6
