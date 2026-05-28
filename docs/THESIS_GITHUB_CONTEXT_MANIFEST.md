# Thesis Ch4-Ch5 GitHub Context Manifest

This repository branch is a curated context package for rewriting the current
Chapter 4 and Chapter 5 thesis content. It intentionally keeps only the active
code paths, selected run scripts, and compact result summaries needed to explain
the rebuilt forward and inverse radiative-transfer PINN workflow.

## Read First

- `README.md`: project-level orientation.
- `Current/README.md`: current code namespace and implementation notes.
- `docs/THESIS_REWRITE_HANDOFF_CH4_CH5_CURRENT_VS_DRAFT.md`: differences
  between the early thesis draft and the rebuilt project.

## Core Code Included

- Forward thermal RTE model and reference comparison:
  - `Current/EquationModels/RadTrans3D_ThermalSingleBand.py`
  - `Current/Training/train_3d_thermal_forward.py`
  - `Current/Training/formal_forward_helpers.py`
  - `Current/Solvers/Reference/pure_absorption_reference.py`
- Boundary CCD observation model and measurement generation:
  - `Current/Observation/boundary_detector_geometry.py`
  - `Current/Observation/ccd_geometry.py`
  - `Current/Evaluation/generate_ccd_synthetic_dataset.py`
  - `Current/Utils/inverse_measurement_io.py`
- Joint inverse PINN model:
  - `Current/EquationModels/RadTrans3D_ThermalInverseJoint.py`
  - `Current/Models/joint_inverse_fields.py`
  - `Current/Training/train_3d_thermal_inverse_joint.py`
  - `Current/Training/inverse_joint_helpers.py`
- Current detector presets and quality presets:
  - `Current/Configs/detector_presets.py`
  - `Current/Configs/inverse_quality.py`
  - `Current/Configs/forward_quality.py`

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

## Important Exclusions

The following are intentionally not uploaded in this curated branch:

- `Artifacts/`
- `Results/`
- `docs/logs/`
- `Archive_Compat_Code/`
- `__pycache__/`, `.pytest_cache/`, local temporary folders
- large binaries such as `.pt`, `.pth`, `.npy`, `.npz`, and non-selected PDFs
- discarded Fourier-feature experiments and other abandoned variants

These exclusions are deliberate: they keep the GitHub repository readable for
ChatGPT and prevent obsolete experiments from being mistaken for the current
thesis implementation.
