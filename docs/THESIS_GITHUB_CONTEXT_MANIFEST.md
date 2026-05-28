# Thesis GitHub Context Manifest

This repository branch is a curated context package for the current Chapter 5
temperature-field inverse reconstruction work. It intentionally keeps only the
active code paths, selected run scripts, compact result summaries, and selected
figures needed to explain the rebuilt multi-CCD inverse PINN workflow.

## Read First

- `README.md`: current Chapter 5 thesis outline mapping and status.
- `Current/README.md`: current code namespace and implementation notes.
- `docs/THESIS_REWRITE_HANDOFF_CH4_CH5_CURRENT_VS_DRAFT.md`: differences
  between the early thesis draft and the rebuilt project.

## Core Code Included

- Forward/inverse thermal RTE model:
  - `Current/EquationModels/RadTrans3D_ThermalSingleBand.py`
  - `Current/EquationModels/RadTrans3D_ThermalInverseJoint.py`
  - `Current/Training/train_3d_thermal_forward.py`
  - `Current/Training/formal_forward_helpers.py`
    (historical filename, still used by the active training helpers)
- Boundary CCD observation model and measurement generation:
  - `Current/Observation/boundary_detector_geometry.py`
  - `Current/Evaluation/generate_ccd_synthetic_dataset.py`
  - `Current/Utils/inverse_measurement_io.py`
- Joint inverse PINN model:
  - `Current/Models/joint_inverse_fields.py`
  - `Current/Training/train_3d_thermal_inverse_joint.py`
  - `Current/Training/inverse_joint_helpers.py`
- Temperature recovery:
  - `Current/Solvers/Inverse/temperature_recovery_single_band.py`
- Current detector presets and quality presets:
  - `Current/Configs/detector_presets.py`
  - `Current/Configs/inverse_quality.py`
  - `Current/Configs/forward_quality.py`

## Current Thesis-Facing Parameter Choice

- Selected detector combination: `CCD(2,5,8,11,14)`.
- Selected detector preset:
  `GI_ENGINEERING15_CCD2581114_30x30_FOV120_BOUNDARY`.
- Detector count: `5`; direction grid per detector: `30 x 30`.
- Pure-absorption inverse preset:
  `joint_v67_formal_grid12_ccd30_i4x64_forwardpinn`.
- Main model: `I` network `4x64` swish, structured `Ib` grid `12x12x12`.
- Current measurement loss weight: `lambda_measurement=20`.
- Current noise model for the 0--10 sweep: Gao-style multiplicative noise.
- `15CCDs` is kept only as a comparison in the completed sweep and is not the
  selected scheme for new scattering runs.

## Selected Results Included

Only compact `.md`, `.csv`, and `.json` summaries are included by default. Raw
model checkpoints, `.npy` arrays, generated detector datasets, training logs,
and obsolete or bulky figures are intentionally excluded.

The main result summaries live under:

- `Reports/Chapter4_Rebuild/`
- `Reports/Chapter5_Inverse/`
- `docs/tables/`

The current thesis-facing CCD-combination robustness result is:

- `Reports/Chapter5_Inverse/engineering15_six_config_gao_noise0to10_lmea20_summary.md`
- `Reports/Chapter5_Inverse/engineering15_six_config_gao_noise0to10_lmea20_summary.csv`
- `Reports/Chapter5_Inverse/engineering15_six_config_gao_noise0to10_lmea20_seed_rows.csv`
- `docs/figures/gao_style_inverse/engineering15_six_config_gao_noise0to10_t_rmse_percent_mean_fig65_style.png`
- `docs/figures/gao_style_inverse/engineering15_six_config_gao_noise0to10_t_rmse_percent_mean_fig65_style.pdf`

This selected figure set is an explicit exception to the general figure
exclusion rule because it is the latest six-camera-combination, Gao-noise
0--10% robustness plot used for Chapter 5 discussion. The PNG/PDF outputs and
source CSV are included; generated SVG copies are omitted to keep the context
package compact.

The current scattering follow-up is represented by the run script:

- `docs/commands/run_scattering_engineering15_ccd2581114_seed000_noise00_cloud.sh`

The corresponding compact result summaries and thesis figures should be added
only after the cloud run completes.

## Important Exclusions

The following are intentionally not uploaded in this curated branch:

- `Artifacts/`
- `Results/`
- `docs/logs/`
- `Archive_Compat_Code/`
- `__pycache__/`, `.pytest_cache/`, local temporary folders
- large binaries such as `.pt`, `.pth`, `.npy`, `.npz`, and non-selected PDFs
- discarded Fourier-feature experiments and other abandoned variants
- old Stage1/Stage2A reports, logs, and diagnostic figures

These exclusions are deliberate: they keep the GitHub repository readable for
ChatGPT and prevent obsolete experiments from being mistaken for the current
thesis implementation.
