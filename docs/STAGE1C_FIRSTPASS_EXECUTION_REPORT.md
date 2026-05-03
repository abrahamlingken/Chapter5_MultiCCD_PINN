# Stage 1C.A First-Pass Execution Report

## Summary

This round converts the Chapter 5 workspace from "forward-only with directional
validation" into a first-pass observation-layer project that can produce a
reviewable `I_exa` synthetic dataset.

The key design choice is to borrow the MATLAB package's measurement
organization logic without borrowing its inverse solver as the Chapter 5 main
route.

## What The MATLAB Package Helped With

The local MATLAB package was most helpful in four ways:

1. it showed how to organize many measurements as one reusable observation
   object
2. it treated synthetic measurements as first-class artifacts
3. it used multiple information-density settings rather than a single fixed
   detector layout
4. it stored compact summary artifacts for later sensitivity analysis

Most useful files:

- `RD.m`
  one observation setting -> many measurement rows
- `RDFs.m`
  batch assembly of a larger measurement object
- `reconstruction.m`
  explicit forward synthetic measurement generation before inverse work
- `mean_max.m`
  information/noise sensitivity study pattern
- `result_*.mat`
  compact summary-artifact pattern

## What Was Borrowed

Borrowed into Stage 1C.A:

- measurement-major observation organization
- information-density ladder idea
- explicit synthetic-measurement artifact generation
- future sensitivity-sweep scaffold

Concrete Python targets:

- `Current/Configs/camera_presets.py`
- `Current/Observation/ccd_geometry.py`
- `Current/Utils/io_formats.py`
- `Current/Evaluation/generate_ccd_synthetic_dataset.py`
- `Current/Evaluation/stage1c_firstpass_information_sweep.py`

## What Was Not Borrowed

Not borrowed on purpose:

- the 2D graybody pseudo-inverse route in `reconstruction.m`
- inverse cleanup logic from `regular.m` and `regularization.m`
- any claim that the package is the doctoral thesis Chapter 6 final 3D
  production code
- any unpublished CCD effective-direction screening logic

Reason:

Stage 1C.A is still a forward observation-layer task. Reusing the MATLAB
package as a direct inverse engine would blur the boundary between
prototype-informed design and unsupported thesis-grade claims.

## Observation Contract Implemented

Current observation contract:

- one camera pixel -> one candidate ray
- one accepted boundary hit -> one observation row
- one observation row -> one forward query `(r_b, s)`

The stored direction is the outgoing boundary-to-camera direction, so the row
is aligned with the Chapter 5 observable `I_obs(r_b, s)` and not with an
angle-integrated quantity.

## Information Ladder Added

New first-pass presets:

- `FP_LOW_INFO_4CAM_16x16`
- `FP_MID_INFO_8CAM_24x24`
- `FP_HIGH_INFO_12CAM_32x32`

Retained thesis-facing placeholders:

- `CCD560_8CAM_40x40_FOV120`
- `CCD560_12CAM_40x40_FOV120`

Interpretation boundary:

These are MATLAB-inspired information tiers, not exact reproductions of the
doctoral workflow's final experiment setup.

## Actual Stage 1C.A Run

The dataset run used:

- case: `TH_A_PureAbsorption`
- preset: `FP_LOW_INFO_4CAM_16x16`
- source model artifact:
  `Results/Chapter5_Forward_SlightlyStronger/TH_A/smoke/model_state_dict.pt`
- artifact type: `state_dict`
- radiance mode: `normalized`
- noise: not applied

Generated dataset directory:

- `Artifacts/CCD_Synthetic/Stage1C_A/TH_A/FP_LOW_INFO_4CAM_16x16/`

Generated files:

- `ray_table.npz`
- `I_exa.npy`
- `metadata.json`
- `dataset_summary.json`

Run summary:

- `number_of_rays = 576`
- `number_of_cameras = 4`
- `resolution = [16, 16]`
- `I_exa_min = 0.18841028213500977`
- `I_exa_max = 1.1586568355560303`
- `I_exa_mean = 0.8002355462974973`
- `negative_prediction_count = 0`

Artifact check result:

- required row fields present
- row counts match across summary, metadata, ray table, and `I_exa`
- `s·n > 0` check passed with positive minimum margin

## First-Pass Sensitivity Scaffold

This round also added:

- `Current/Evaluation/stage1c_firstpass_information_sweep.py`

Current role:

- emit a stable sweep schema
- vary presets / information density
- optionally vary noise levels
- save a compact sweep-plan artifact

This is explicitly a future Stage 1C.B / 1D scaffold, not a completed
sensitivity study.

## What This Round Does Claim

- a first-pass observation contract now exists
- the project can now emit a self-contained first-pass `I_exa` dataset
- the dataset is generated from the stronger forward artifact, not from a dummy
  placeholder model
- the MATLAB package has been mapped into a documented design reference, rather
  than being used opaquely

## What This Round Does Not Claim

- not thesis-grade CCD synthetic measurement generation
- not final `I_mea`
- not unpublished effective-direction filtering
- not scattering-production observation synthesis
- not inverse or reconstruction
- not the doctoral workflow's final 3D multi-CCD implementation

## Checks Run

Executed logs:

- `docs/logs/stage1c_a_pycompile.log`
- `docs/logs/stage1c_a_import_smoke.log`
- `docs/logs/stage1c_a_pytest.log`
- `docs/logs/stage1c_a_dataset_generation.log`
- `docs/logs/stage1c_a_artifact_check.log`

Observed results:

- modified-file `py_compile`: passed
- import smoke: passed
- `pytest -q tests --basetemp .pytest_tmp_stage1c_a`: `18 passed`
- first-pass dataset generation: passed
- artifact consistency check: passed

## What Is Still Missing Before Stage 1C.B

The main remaining gaps are:

1. richer first-pass datasets across the full information ladder
2. optional but clearly bounded first-pass noise studies
3. stronger observation-side validation beyond one low-information preset
4. later, a documented bridge from observation rows to inverse-ready data
   structures without over-claiming thesis fidelity
