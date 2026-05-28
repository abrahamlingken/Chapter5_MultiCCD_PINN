# Current Code Index

This directory contains the active code needed for the rebuilt Chapter 5
multi-CCD inverse PINN workflow.

## Main Runtime Path

- `Configs/detector_presets.py`: boundary detector layouts, including the
  current selected `GI_ENGINEERING15_CCD2581114_30x30_FOV120_BOUNDARY` preset.
- `Configs/inverse_quality.py`: inverse PINN model, sampling, optimizer, and
  loss-weight presets.
- `Configs/thermal_cases.py`: TH_A pure absorption, TH_B isotropic scattering,
  and TH_C forward scattering medium parameters.
- `EquationModels/RadTrans3D_ThermalSingleBand.py`: forward single-band
  thermal RTE physics.
- `EquationModels/RadTrans3D_ThermalInverseJoint.py`: joint inverse residual,
  including the scattering extension when `sigma_s > 0`.
- `Observation/boundary_detector_geometry.py`: boundary detector ray geometry.
- `Observation/noise_models.py`: measurement-noise helpers.
- `Evaluation/generate_ccd_synthetic_dataset.py`: forward-PINN detector
  measurement export.
- `Evaluation/build_engineering15_six_config_gao_noise0to10_summary.py`:
  compact summary builder for the current six-configuration robustness sweep.
- `Evaluation/build_engineering15_six_config_gao_noise0to10_fig65.py`:
  Gao-style line-figure builder for the current robustness sweep.
- `Models/joint_inverse_fields.py`: \(I_\lambda\) MLP and \(I_{b,\lambda}\)
  field models.
- `Training/train_3d_thermal_inverse_joint.py`: main inverse training CLI.
- `Training/inverse_joint_helpers.py`: sampling, quadrature weighting, and
  loss helper functions.
- `Training/formal_forward_helpers.py`: historical name, current shared helper
  module for sampling and forward/inverse training utilities.
- `Utils/inverse_measurement_io.py`: measurement loading and perturbation.
- `Solvers/Inverse/temperature_recovery_single_band.py`: temperature recovery
  from reconstructed blackbody radiance.

## Current Thesis Mapping

- Chapter 5.2 uses `Observation/`, `EquationModels/`, `Models/`, `Training/`,
  `Utils/`, and `Solvers/Inverse/`.
- Chapter 5.3 uses `Configs/detector_presets.py`,
  `Evaluation/build_engineering15_six_config_gao_noise0to10_*`, and the
  compact reports under `Reports/Chapter5_Inverse/`.
- Chapter 5.4 should use the selected pure-absorption
  `CCD(2,5,8,11,14)` result; detailed layer/error figures are still pending
  regeneration from the latest selected run.
- Chapter 5.5 should use
  `docs/commands/run_scattering_engineering15_ccd2581114_seed000_noise00_cloud.sh`
  after the cloud run completes and compact summaries/figures are copied back.

Do not use removed Stage1/Stage2A scripts or old local untracked files as
current Chapter 5 evidence.
