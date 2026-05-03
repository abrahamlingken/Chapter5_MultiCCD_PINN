# Patch Summary: Stage 1C.B

## Code Changes

### `Current/Configs/camera_presets.py`

- kept the low / mid / high information ladder
- clarified the restricted Stage 1C execution scope
- retained thesis-facing placeholders as metadata-only presets

### `Current/Observation/ccd_geometry.py`

- kept the measurement-major observation-row contract
- clarified that the stored direction is the outgoing boundary-to-camera
  direction used for forward querying

### `Current/Evaluation/generate_ccd_synthetic_dataset.py`

- expanded the first-pass generator into a restricted Stage 1C.B dataset tool
- now supports low / mid / high presets directly
- now defaults to project-relative metadata paths
- now records overshoot and nonnegativity statistics:
  - min
  - max
  - mean
  - negative counts and fractions
  - above-1 counts and fractions
- keeps the first-pass noise hook as explicit opt-in only

### `Current/Evaluation/stage1c_firstpass_information_sweep.py`

- promoted from a plan-only scaffold into a real restricted sweep tool
- now generates low / mid / high datasets and writes:
  - `sweep_summary.json`
  - `sweep_summary.csv`

### Tests

- updated observation-contract tests for low / mid / high preset loading
- updated dataset smoke tests for Stage 1C.B metadata and summary fields
- added `tests/test_stage1c_information_sweep_smoke.py`

## Documents Added Or Updated

- `docs/MATLAB_PACKAGE_FILE_INVENTORY.md`
- `docs/MATLAB_TO_STAGE1C_MAPPING.md`
- `docs/STAGE1C_OBSERVATION_CONTRACT.md`
- `docs/STAGE1C_B_RESTRICTED_EXECUTION_REPORT.md`
- `docs/PATCH_SUMMARY_STAGE1C_B.md`
- `docs/IMPLEMENTATION_NOTES.md`
- `docs/FILE_LINEAGE.md`
- `Current/CODE_LINEAGE.md`
- `README.md`

## New Restricted Outputs

### Datasets

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/FP_LOW_INFO_4CAM_16x16/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/FP_MID_INFO_8CAM_24x24/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/FP_HIGH_INFO_12CAM_32x32/`

### Sweep

- `Artifacts/CCD_Synthetic/stage1c_b_sweep/sweep_summary.json`
- `Artifacts/CCD_Synthetic/stage1c_b_sweep/sweep_summary.csv`

### Logs

- `docs/logs/stage1c_b_pycompile.log`
- `docs/logs/stage1c_b_import_smoke.log`
- `docs/logs/stage1c_b_pytest.log`
- `docs/logs/stage1c_b_dataset_generation.log`
- `docs/logs/stage1c_b_sweep.log`
- `docs/logs/stage1c_b_artifact_check.log`

## Why These Changes Were Made

Stage 1C.B is the step where the project stops proving that one low-info
first-pass dataset can be emitted and starts proving that the same observation
contract can survive a restricted information ladder.

So this patch deliberately focuses on:

- low / mid / high dataset generation
- portable metadata
- overshoot / nonnegativity reporting
- restricted sweep outputs
- MATLAB-informed measurement organization

and deliberately avoids:

- inverse reconstruction
- thesis-grade measurement emulation
- scattering-production dataset runs
- unpublished effective-direction filtering logic
