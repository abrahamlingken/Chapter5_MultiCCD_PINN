# Patch Summary: Stage 1D.C

## Code Changes

- `Current/Evaluation/generate_ccd_synthetic_dataset.py`
  - added explicit `--noise-source-array` support
  - records the perturbation source independently from the active dataset array
  - writes richer metadata for reviewer-facing noise-source audits
- `Current/Evaluation/stage1d_c_noise_source_sensitivity.py`
  - generates paired GI low noise branches from `raw` and `contracted`
  - emits JSON and CSV summary artifacts
- `Current/Evaluation/stage1d_c_bridge_guardrail.py`
  - quantifies bridge amplification and guardrail status
  - emits JSON and CSV summary artifacts
- `Current/Evaluation/stage1d_c_review_summary.py`
  - merges Stage 1D.B bounded-output baselines with Stage 1D.C noise-source
    and bridge results
- `Current/Evaluation/check_stage1d_c_artifacts.py`
  - verifies directory completeness, relative-path portability, bridge
    semantics, and summary presence

## Test Coverage

- `tests/test_stage1d_c_noise_source_sensitivity_smoke.py`
- `tests/test_stage1d_c_bridge_guardrail_smoke.py`
- `tests/test_stage1d_c_review_summary_smoke.py`

## Regenerated Artifacts

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01_from_raw/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01_from_contracted/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_BRIDGE_PILOT_2CAM_8x8_scientific/`
- `Artifacts/CCD_Synthetic/stage1d_c_noise_source_sensitivity/`
- `Artifacts/CCD_Synthetic/stage1d_c_bridge_guardrail/`
- `Artifacts/CCD_Synthetic/stage1d_c_review/`

## Review Outcome

- recommended default first-pass noise source role: `contracted`
- bridge status: `risk_probe_only`
- stage boundary remains: `Stage 1D.C only`
- allowed next move: further restricted protocol hardening
- blocked next move: thesis-grade scientific production, scattering production,
  inverse
