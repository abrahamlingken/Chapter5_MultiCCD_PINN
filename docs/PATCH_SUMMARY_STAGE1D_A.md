# Patch Summary Stage 1D.A

Date: 2026-04-25

## Scope

This patch set implements Stage 1D.A:

- bounded-output hardening for normalized first-pass datasets
- self-contained first-pass noise branch generation
- a very small scientific-bridge preparation pilot
- Stage 1D.A sweep and artifact auditing

## Code Changes

### `Current/Observation/value_contracts.py`

- Added a new explicit value-contract helper.
- Implemented:
  - `raw`
  - `report_only`
  - `clip_01_firstpass`
- Added raw-stat and contracted-stat helpers so bounded handling is auditable.

### `Current/Configs/camera_presets.py`

- Added `GI_BRIDGE_PILOT_2CAM_8x8`.
- Kept the bridge preset clearly marked as Stage 1D.A bridge preparation only.

### `Current/Evaluation/generate_ccd_synthetic_dataset.py`

- Added explicit `output_mode`, `contract_mode`, and `source_intensity_array`.
- Preserved raw normalized outputs in `I_exa_raw.npy`.
- Added optional contracted output `I_exa_contracted.npy`.
- Kept `I_exa.npy` as the active dataset array while preventing silent raw
  overwrite.
- Expanded the noise branch so it becomes self-contained and records:
  - noise kind
  - noise level
  - source intensity array
- Added a tiny `scientific_bridge_firstpass` mode for
  `GI_BRIDGE_PILOT_2CAM_8x8`.
- Added backward-compatible defaults so older Stage 1C callers that construct
  `Namespace` objects without the new fields still work.

### `Current/Evaluation/stage1c_geometry_isolated_sweep.py`

- Promoted the GI sweep into a Stage 1D.A hardening sweep.
- Added sweep-level recording of:
  - contract mode
  - source intensity array
  - optional noise row
- Output now goes to `Artifacts/CCD_Synthetic/stage1d_a_sweep/`.

## Test Changes

### New tests

- `tests/test_stage1d_bounded_output_smoke.py`
- `tests/test_stage1d_noise_branch_smoke.py`
- `tests/test_stage1d_scientific_bridge_smoke.py`

### Updated tests

- `tests/test_stage1c_dataset_smoke.py`
- `tests/test_stage1c_geometry_isolated_sweep_smoke.py`

## Generated Artifacts

### Restricted normalized bounded-output path

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_MID_INFO_8CAM_24x24/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_HIGH_INFO_12CAM_32x32/`

### Self-contained noise branch

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01/`

### Scientific bridge pilot

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_BRIDGE_PILOT_2CAM_8x8_scientific/`

### Sweep and verification

- `Artifacts/CCD_Synthetic/stage1d_a_sweep/sweep_summary.json`
- `Artifacts/CCD_Synthetic/stage1d_a_sweep/sweep_summary.csv`
- `docs/logs/stage1d_a_pycompile.log`
- `docs/logs/stage1d_a_import_smoke.log`
- `docs/logs/stage1d_a_pytest.log`
- `docs/logs/stage1d_a_dataset_generation.log`
- `docs/logs/stage1d_a_bridge.log`
- `docs/logs/stage1d_a_artifact_check.log`

## Why These Changes Were Needed

- Stage 1C.C had already shown that nonnegativity was controlled but overshoot
  above `1` still remained in normalized mode.
- The project needed an explicit bounded-output protocol instead of implicit or
  undocumented clipping.
- The first-pass noise path needed to become a self-contained branch rather
  than a single extra file.
- The project also needed a small scientific-bridge preparation run to test
  whether the current observation pipeline can carry bridge-scaled outputs
  without crossing into scientific production claims.
