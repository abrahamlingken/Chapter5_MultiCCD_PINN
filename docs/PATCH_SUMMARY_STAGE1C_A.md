# Patch Summary: Stage 1C.A

## Code Changes

### `Current/Configs/camera_presets.py`

- Added a MATLAB-inspired information ladder for first-pass observation work:
  `FP_LOW_INFO_4CAM_16x16`, `FP_MID_INFO_8CAM_24x24`,
  `FP_HIGH_INFO_12CAM_32x32`
- Retained thesis-facing placeholders without claiming exact doctoral
  reproduction
- Added explicit preset metadata describing stage scope and information tier

### `Current/Observation/ccd_geometry.py`

- Reworked the observation builder to emit measurement-major rows
- Stored the outgoing boundary-to-camera direction so rows align with the
  Chapter 5 observable `I_obs(r_b, s)`
- Added boundary normals, surface ids, and row-level metadata support

### `Current/Utils/io_formats.py`

- Added `STAGE1C_OBSERVATION_FIELDS`
- Added configurable ray-table validation for Stage 1C.A observation records

### `Current/Evaluation/generate_ccd_synthetic_dataset.py`

- Promoted the script from a scaffold to a working Stage 1C.A first-pass
  dataset generator
- Added stronger-artifact loading with `state_dict` preference
- Enforced Stage 1C.A scope:
  - TH_A only
  - pure absorption only
  - normalized mode only
- Added output generation for:
  - `ray_table.npz`
  - `I_exa.npy`
  - `metadata.json`
  - `dataset_summary.json`
- Kept a clearly labeled opt-in `I_mea_firstpass.npy` path

### `Current/Evaluation/stage1c_firstpass_information_sweep.py`

- Added a future sensitivity-study scaffold inspired by the MATLAB package's
  information ladder and summary-artifact pattern

### Tests

- Added `tests/test_stage1c_observation_contract.py`
- Added `tests/test_stage1c_dataset_smoke.py`
- Extended import smoke to include the new Stage 1C.A sweep scaffold

## Documentation Changes

- Added `docs/MATLAB_PACKAGE_FILE_INVENTORY.md`
- Added `docs/MATLAB_TO_STAGE1C_MAPPING.md`
- Added `docs/STAGE1C_OBSERVATION_CONTRACT.md`
- Added `docs/STAGE1C_FIRSTPASS_EXECUTION_REPORT.md`
- Updated `README.md`
- Updated `docs/IMPLEMENTATION_NOTES.md`
- Updated `docs/FILE_LINEAGE.md`
- Updated `Current/CODE_LINEAGE.md`

## Generated Artifacts

### First-pass dataset

- `Artifacts/CCD_Synthetic/Stage1C_A/TH_A/FP_LOW_INFO_4CAM_16x16/ray_table.npz`
- `Artifacts/CCD_Synthetic/Stage1C_A/TH_A/FP_LOW_INFO_4CAM_16x16/I_exa.npy`
- `Artifacts/CCD_Synthetic/Stage1C_A/TH_A/FP_LOW_INFO_4CAM_16x16/metadata.json`
- `Artifacts/CCD_Synthetic/Stage1C_A/TH_A/FP_LOW_INFO_4CAM_16x16/dataset_summary.json`

### Sweep scaffold

- `Artifacts/CCD_Synthetic/Stage1C_A/sweep_scaffold/sweep_plan.json`

### Logs

- `docs/logs/stage1c_a_pycompile.log`
- `docs/logs/stage1c_a_import_smoke.log`
- `docs/logs/stage1c_a_pytest.log`
- `docs/logs/stage1c_a_dataset_generation.log`
- `docs/logs/stage1c_a_artifact_check.log`

## Why These Changes Were Made

The goal of Stage 1C.A is to move from "validated forward operator" to
"first-pass observation-layer execution" without over-claiming thesis-grade
fidelity.

So this patch deliberately focuses on:

- observation-row organization
- first-pass dataset generation
- MATLAB-informed measurement design
- explicit scope boundaries

and deliberately avoids:

- inverse reconstruction
- final CCD observation physics
- unpublished direction-filtering logic
- scattering-production data runs
