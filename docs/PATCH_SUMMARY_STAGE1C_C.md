# Patch Summary Stage 1C.C

## Scope

This patch implements:

- protocol hardening for restricted Stage 1C datasets
- geometry-isolated preset family
- executable GI sweep scaffold
- explicit first-pass noise hook
- metadata/path portability refinement

## Code Changes

### `Current/Configs/camera_presets.py`

- added `geometry_family`
- added `surface_coverage_policy`
- kept the Stage 1C.B `FP_*` family
- added the Stage 1C.C `GI_*` family:
  - `GI_LOW_INFO_4CAM_16x16`
  - `GI_MID_INFO_8CAM_24x24`
  - `GI_HIGH_INFO_12CAM_32x32`

### `Current/Evaluation/generate_ccd_synthetic_dataset.py`

- extended support from Stage 1C.B `FP_*` presets to both `FP_*` and `GI_*`
- hardened metadata to prefer project-relative paths
- added `geometry_family` and `surface_coverage_policy` to metadata/summary
- made `I_mea_firstpass.npy` explicit opt-in only
- added `noise_kind` and `noise_level`
- removes stale `I_mea_firstpass.npy` when noise is disabled in an existing
  output directory

### `Current/Evaluation/stage1c_geometry_isolated_sweep.py`

- new sweep runner for the `GI_*` family
- writes:
  - `Artifacts/CCD_Synthetic/stage1c_c_sweep/sweep_summary.json`
  - `Artifacts/CCD_Synthetic/stage1c_c_sweep/sweep_summary.csv`

## Test Changes

### Updated

- `tests/test_stage1c_observation_contract.py`
  - now checks the `GI_*` family loads and keeps the same coverage policy
- `tests/test_stage1c_dataset_smoke.py`
  - updated for the generalized Stage 1C dataset schema
  - now checks GI low-info generation too

### Added

- `tests/test_stage1c_noise_hook_smoke.py`
- `tests/test_stage1c_geometry_isolated_sweep_smoke.py`

## Dataset And Artifact Changes

Generated geometry-isolated no-noise datasets:

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_MID_INFO_8CAM_24x24/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_HIGH_INFO_12CAM_32x32/`

Generated optional noise-trial dataset:

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01/`

Generated geometry-isolated sweep:

- `Artifacts/CCD_Synthetic/stage1c_c_sweep/sweep_summary.json`
- `Artifacts/CCD_Synthetic/stage1c_c_sweep/sweep_summary.csv`

## Documentation Changes

- updated `README.md`
- updated `docs/IMPLEMENTATION_NOTES.md`
- updated `docs/FILE_LINEAGE.md`
- updated `Current/CODE_LINEAGE.md`
- updated MATLAB mapping docs
- added `docs/STAGE1C_C_PROTOCOL_HARDENING_REPORT.md`

## Why These Changes Were Needed

- Stage 1C.B still mixed information-density changes with geometry-coverage
  changes.
- The noise hook existed conceptually but still needed a cleaner protocol and
  proof of execution.
- Metadata had to be hardened so reviewers can load moved/copied artifacts
  without depending on local absolute paths.
