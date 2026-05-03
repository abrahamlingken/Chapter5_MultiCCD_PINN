# Patch Summary: Stage 1D.B

## Code Changes

### `Current/Evaluation/generate_ccd_synthetic_dataset.py`

- kept the Stage 1D.A semantic fix intact
- added explicit raw-vs-contracted comparison metrics
- added explicit noise-vs-source comparison metrics
- added explicit bridge-vs-normalized-source comparison metrics
- added bridge scale-ratio summary fields
- clarified `source_intensity_array_for_noise_path` so the noise source points
  back to the declared normalized source layer rather than relying on an
  implicit assumption

### `Current/Observation/value_contracts.py`

- added reusable pairwise change statistics
- added reusable scale-ratio summary statistics
- kept the original `raw / report_only / clip_01_firstpass` contract modes
  unchanged

### `Current/Evaluation/stage1d_bounded_output_evaluation.py`

- new unified evaluator for:
  - GI low raw
  - GI low contracted
  - GI low noise
  - GI mid raw
  - GI mid contracted
  - GI high raw
  - GI high contracted
  - bridge raw
  - bridge active

### `Current/Evaluation/check_stage1d_b_artifacts.py`

- new Stage 1D.B artifact-check helper
- verifies:
  - directory completeness
  - active/raw/contracted semantic consistency
  - noise replay against the declared source array
  - bridge reconstruction and amplification summary
  - relative-path portability
  - bounded-output summary consistency

## Test Changes

New tests:

- `tests/test_stage1d_noise_branch_selfcontained.py`
- `tests/test_stage1d_bounded_output_evaluation_smoke.py`
- `tests/test_stage1d_bridge_summary_smoke.py`

Updated tests:

- `tests/test_stage1d_bridge_summary_smoke.py` was corrected once during the
  Stage 1D.B run so it matches the shipped `bridge_active_*` field names.

## Artifact Regeneration

Regenerated:

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_MID_INFO_8CAM_24x24/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_HIGH_INFO_12CAM_32x32/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_BRIDGE_PILOT_2CAM_8x8_scientific/`
- `Artifacts/CCD_Synthetic/stage1d_b_evaluation/`

## Verification

Generated logs:

- `docs/logs/stage1d_b_pycompile.log`
- `docs/logs/stage1d_b_import_smoke.log`
- `docs/logs/stage1d_b_pytest.log`
- `docs/logs/stage1d_b_dataset_generation.log`
- `docs/logs/stage1d_b_evaluation.log`
- `docs/logs/stage1d_b_artifact_check.log`

Observed result:

- `py_compile`: passed
- import smoke: passed
- `pytest -q tests`: passed
- bounded-output evaluation generation: passed
- Stage 1D.B artifact check: passed
