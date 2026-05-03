# Patch Summary: Stage 1D.D

## Code Changes

- `Current/Evaluation/generate_ccd_synthetic_dataset.py`
  - freezes the default first-pass noise source role to `contracted`
  - records that default role in metadata and dataset summaries
- `Current/Evaluation/stage1d_d_noise_policy_sweep.py`
  - expands raw-source vs contracted-source noise comparison across GI low and
    GI mid
- `Current/Evaluation/stage1d_d_bridge_criteria.py`
  - converts the Stage 1D.C bridge-risk probe into explicit continue/stop
    criteria
- `Current/Evaluation/stage1d_d_review_summary.py`
  - merges default-noise policy and bridge criteria into one reviewer-facing
    Stage 1D.D summary
- `Current/Evaluation/check_stage1d_d_artifacts.py`
  - audits default-noise-role consistency, cross-preset noise directory
    completeness, and Stage 1D.D summary presence

## Test Coverage

- `tests/test_stage1d_d_noise_policy_default_smoke.py`
- `tests/test_stage1d_d_cross_preset_noise_summary_smoke.py`
- `tests/test_stage1d_d_bridge_criteria_smoke.py`

## Regenerated Artifacts

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01_from_raw/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01_from_contracted/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_MID_INFO_8CAM_24x24_noise01_from_raw/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_MID_INFO_8CAM_24x24_noise01_from_contracted/`
- `Artifacts/CCD_Synthetic/stage1d_d_noise_policy_sweep/`
- `Artifacts/CCD_Synthetic/stage1d_d_bridge_criteria/`
- `Artifacts/CCD_Synthetic/stage1d_d_review/`

## Review Outcome

- default first-pass noise source role: `contracted`
- cross-preset result: `contracted` remains preferred on both GI low and GI mid
- bridge decision: `stop_higher_fidelity_bridge_pilot`
- stage boundary remains: `Stage 1D.D only`
