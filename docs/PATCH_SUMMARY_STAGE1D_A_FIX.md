# Patch Summary Stage 1D.A Fix

Date: 2026-04-25

## Purpose

This patch set fixes a Stage 1D.A artifact-semantics bug:

- `I_exa.npy` could remain raw while metadata and summary declared the active
  source array as `contracted`

The repair scope is limited to semantic consistency, artifact regeneration, and
review-readiness.

## Code Changes

### `Current/Evaluation/generate_ccd_synthetic_dataset.py`

- Moved active-array selection before the final `I_exa.npy` write.
- Enforced:
  - `I_exa.npy` = active dataset array
  - `I_exa_raw.npy` = raw forward output
  - `I_exa_contracted.npy` = contracted companion when present
- Added explicit fields for:
  - `source_intensity_array`
  - `selected_normalized_source_array`
  - `source_intensity_array_for_noise`
  - `active_array_stats`
  - `raw_array_stats`
  - `contracted_array_stats`
- For bridge mode:
  - `source_intensity_array = scientific_bridge`
  - `I_exa_normalized_source.npy` is preserved
  - `I_exa.npy` is the bridge-scaled active array
- Updated summary semantics so `I_exa_*` statistics now refer to the active
  array rather than always to the raw array.

### `Current/Observation/value_contracts.py`

- Added a clearer return-contract note so raw and contracted outputs are
  documented explicitly.

### `Current/Evaluation/stage1c_geometry_isolated_sweep.py`

- Updated the CSV export to make active/raw/contracted distinctions more
  explicit in reviewer-facing flat outputs.

### `Current/Evaluation/check_stage1d_a_artifacts.py`

- Added a dedicated semantic-consistency audit script.
- It checks:
  - active array equality against declared source semantics
  - raw stats
  - contracted stats
  - bridge reconstruction
  - noise-branch regeneration from declared source and seed
  - relative-path portability

## Test Changes

### Updated

- `tests/test_stage1c_dataset_smoke.py`
- `tests/test_stage1c_geometry_isolated_sweep_smoke.py`
- `tests/test_stage1d_noise_branch_smoke.py`
- `tests/test_stage1d_scientific_bridge_smoke.py`

### Added

- `tests/test_stage1d_semantic_consistency_smoke.py`

## Regenerated Artifacts

- `GI_LOW_INFO_4CAM_16x16`
- `GI_MID_INFO_8CAM_24x24`
- `GI_HIGH_INFO_12CAM_32x32`
- `GI_LOW_INFO_4CAM_16x16_noise01`
- `GI_BRIDGE_PILOT_2CAM_8x8_scientific`
- `stage1d_a_sweep/sweep_summary.json`
- `stage1d_a_sweep/sweep_summary.csv`

## Verification

Generated fix-round logs:

- `docs/logs/stage1d_a_fix_pycompile.log`
- `docs/logs/stage1d_a_fix_import_smoke.log`
- `docs/logs/stage1d_a_fix_pytest.log`
- `docs/logs/stage1d_a_fix_dataset_generation.log`
- `docs/logs/stage1d_a_fix_sweep.log`
- `docs/logs/stage1d_a_fix_artifact_check.log`

Observed result:

- `py_compile`: passed
- import smoke: passed
- `pytest -q tests`: passed
- regenerated GI datasets: passed
- regenerated sweep: passed
- semantic artifact check: passed
