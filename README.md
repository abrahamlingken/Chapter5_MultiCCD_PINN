# Chapter 5 Multi-CCD PINN Thesis Context

This repository is the curated GitHub context for the rebuilt Chapter 5
temperature-field inverse reconstruction work. It is intended to help ChatGPT
or another assistant understand the current code state without reading local
training outputs, old stage logs, or discarded experimental branches.

Current date of this context: 2026-05-28.

## Current Thesis Position

The current Chapter 5 method reconstructs a three-dimensional temperature field
from boundary directional radiance observations. The inverse model learns the
directional radiance field \(I_\lambda(\mathbf r,\mathbf s)\) and the blackbody
radiance/source-related field \(I_{b,\lambda}(\mathbf r)\), then recovers the
temperature field from \(I_{b,\lambda}\).

The current thesis-facing detector selection is:

- Selected detector combination: `CCD(2,5,8,11,14)`
- Current preset: `GI_ENGINEERING15_CCD2581114_30x30_FOV120_BOUNDARY`
- Detector count: `5`
- Direction grid per detector: `30 x 30`
- Measurement count: `4500`
- Wavelength: `560 nm`
- FOV: `120 deg`
- Engineering constraint: the previous z=0 detector points are removed; the
  z=0 face is not used for CCD placement.

The selected detector points are generated in
`Current/Configs/detector_presets.py`. In the current engineering-15 numbering,
`CCD(2,5,8,11,14)` corresponds to:

| CCD id | Position | Outward normal |
| --- | --- | --- |
| 2 | `(0.0, 0.5, 0.5)` | `(-1, 0, 0)` |
| 5 | `(1.0, 0.5, 0.5)` | `(1, 0, 0)` |
| 8 | `(0.5, 0.0, 0.5)` | `(0, -1, 0)` |
| 11 | `(0.5, 1.0, 0.5)` | `(0, 1, 0)` |
| 14 | `(0.5, 0.5, 1.0)` | `(0, 0, 1)` |

`15CCDs` is no longer the selected scheme. It remains only as a comparison row
in the completed CCD-combination sweep and should not be extended to the new
scattering calculations unless explicitly requested.

## Current PINN Parameters

The current pure-absorption inverse preset is:

- Preset: `joint_v67_formal_grid12_ccd30_i4x64_forwardpinn`
- Measurement source: `REF_FORWARD_PINN_DATASET`
- Direction quadrature: `n_theta=16`, `n_phi=32`
- Radiance mode: normalized
- \(I_\lambda\) network: MLP, `4 x 64`, `swish`
- \(I_{b,\lambda}\) representation: structured grid, `12 x 12 x 12`
- Collocation samples: `14336`
- Boundary samples: `26624`
- Measurement batch size: `8192`
- Loss weights used in the latest engineering-15 noise sweep:
  - `lambda_measurement=20`
  - `lambda_pde=0.25`
  - `lambda_bc=0.5`
  - `lambda_i_negative=0.05`
  - `lambda_ib_smooth=0`, not used in the selected model

The scattering seed-000 cloud script also overrides `lambda_measurement=20` so
that the scattering check follows the current pure-absorption measurement
weight convention rather than the older scattering preset default.

## Current Noise Model

The current CCD-combination robustness sweep uses the Gao-style multiplicative
measurement perturbation:

\[
I_{\mathrm{mea}} = I_{\mathrm{exa}}\left(1+\mu \frac{\sigma}{2.576}\right),
\qquad \mu\sim\mathcal N(0,1).
\]

In command-line experiments, noise labels `0` to `10` are interpreted as
percentage levels. The implementation route is:

- `Current/Utils/inverse_measurement_io.py`
- `Current/Observation/noise_models.py`
- `Current/Training/train_3d_thermal_inverse_joint.py`

## Chapter 5 Outline Mapping

### 5.2 Temperature-Field Inverse Problem Model

Use these files:

- Boundary directional radiance measurement model:
  `Current/Observation/boundary_detector_geometry.py`
- CCD/detector presets and current engineering-15 layout:
  `Current/Configs/detector_presets.py`
- Synthetic measurement construction:
  `Current/Evaluation/generate_ccd_synthetic_dataset.py`
- Measurement loading and perturbation:
  `Current/Utils/inverse_measurement_io.py`
- Joint inverse RTE residual:
  `Current/EquationModels/RadTrans3D_ThermalInverseJoint.py`
- Joint inverse field parameterization:
  `Current/Models/joint_inverse_fields.py`
- Training entry point:
  `Current/Training/train_3d_thermal_inverse_joint.py`
- Loss and sampling helpers:
  `Current/Training/inverse_joint_helpers.py`
- Shared forward/inverse sampling helpers:
  `Current/Training/formal_forward_helpers.py`
- \(I_b\) to temperature recovery:
  `Current/Solvers/Inverse/temperature_recovery_single_band.py`

This maps to:

- 5.2.1 Boundary directional radiance measurement model
- 5.2.2 Multi-CCD imaging system and measurement-data construction
- 5.2.3 Joint inverse PINN model and loss function
- 5.2.4 Recovery from blackbody radiance to temperature field

### 5.3 CCD Combination And Measurement Perturbation

Completed GitHub-visible evidence:

- Cloud run script:
  `docs/commands/run_joint_inverse_engineering15_six_config_gao_noise0to10_cloud.sh`
- Summary:
  `Reports/Chapter5_Inverse/engineering15_six_config_gao_noise0to10_lmea20_summary.md`
- Aggregate CSV:
  `Reports/Chapter5_Inverse/engineering15_six_config_gao_noise0to10_lmea20_summary.csv`
- Per-seed CSV:
  `Reports/Chapter5_Inverse/engineering15_six_config_gao_noise0to10_lmea20_seed_rows.csv`
- Missing-run check:
  `Reports/Chapter5_Inverse/engineering15_six_config_gao_noise0to10_lmea20_missing_runs.csv`
- Main figures:
  `docs/figures/gao_style_inverse/engineering15_six_config_gao_noise0to10_t_rmse_percent_mean_fig65_style.png`
  and `.pdf`

The completed sweep contains:

- Six detector combinations, including the now-discarded `15CCDs` option as a
  comparison baseline.
- Gao noise levels `0,1,2,...,10`.
- Three random seeds per noise/combination point.
- Expected runs: `198`.
- Completed runs: `198`.
- Missing runs: `0`.

This maps to:

- 5.3.1 Boundary observation coverage of different CCD combinations
- 5.3.2 Multiplicative random measurement perturbation setting
- 5.3.3 Influence of CCD combination and perturbation intensity on
  reconstruction error

### 5.4 Pure-Absorption Temperature Reconstruction

Current GitHub status:

- Quantitative pure-absorption evidence for the latest detector selection is
  available in the 5.3 engineering-15 sweep summary.
- Detailed thesis figures for voxel relative-error distribution, layer
  temperature profiles, and layer relative-error surfaces should be generated
  from the selected `CCD(2,5,8,11,14)` run before final thesis writing.
- Older local figures named like `project_fig6_7`, `project_fig6_8`, and
  `project_fig6_9` were generated from earlier detector settings and are not
  included in this curated GitHub context as final Chapter 5 evidence.

This maps to:

- 5.4.1 Temperature reconstruction result and error statistics
- 5.4.2 Voxel-point relative-error distribution
- 5.4.3 Temperature distribution and error analysis in different medium layers

### 5.5 Scattering-Medium Temperature Reconstruction

Current GitHub status:

- The cloud script for the latest selected detector combination has been added:
  `docs/commands/run_scattering_engineering15_ccd2581114_seed000_noise00_cloud.sh`
- It runs only `CCD(2,5,8,11,14)` for:
  - `TH_B_IsotropicScattering`, `kappa=0.5`, `sigma_s=4.5`, `g=0.0`
  - `TH_C_ForwardScattering`, `kappa=0.5`, `sigma_s=4.5`, `g=0.8`
- It runs `seed_000`, `noise=0`, and `lambda_measurement=20`.
- It intentionally does not run the discarded `15CCDs` option.

The final scattering result summaries and figures are not yet present in this
curated GitHub branch until the cloud run completes and its compact outputs are
copied back.

This maps to:

- 5.5.1 Temperature reconstruction result and error statistics
- 5.5.2 Voxel-point relative-error distribution
- 5.5.3 Temperature distribution and error analysis in different medium layers

## What To Ignore

Do not infer the current thesis method from old local or historical artifacts
whose names contain `Stage1`, `Stage2A`, `bridge`, `current18`, `all15`,
`zface`, `Fourier`, or `ib_mlp` unless the user explicitly asks for historical
comparison. One exception is `Current/Training/formal_forward_helpers.py`: the
name is historical, but the helper functions are still used by the current
forward and inverse PINN training paths.

Large raw outputs are intentionally not part of the curated GitHub context:

- `Results/`
- `Artifacts/`
- `docs/logs/`
- model checkpoints: `.pt`, `.pth`
- raw arrays: `.npy`, `.npz`

## Recommended First Files For ChatGPT

Read in this order:

1. `README.md`
2. `docs/THESIS_GITHUB_CONTEXT_MANIFEST.md`
3. `Current/Configs/detector_presets.py`
4. `Current/Configs/inverse_quality.py`
5. `Current/Training/train_3d_thermal_inverse_joint.py`
6. `Reports/Chapter5_Inverse/engineering15_six_config_gao_noise0to10_lmea20_summary.md`

Then inspect the figure PNG/PDF files under
`docs/figures/gao_style_inverse/` only if the task is about Chapter 5 plots.
