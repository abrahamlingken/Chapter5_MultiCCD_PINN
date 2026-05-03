# Patch Summary: Stage 2A.F

Date: 2026-04-28

## Scope

Stage 2A.F adds a diagnosis-only forward mismatch audit on top of the existing
Stage 2A / 2A.R independent pure-absorption reference branch.

This round does **not**:

- enter inverse reconstruction
- enter thesis-grade `I_mea`
- enter scattering production
- promote contracted outputs to physical truth
- change `I_exa` semantics

## Main additions

- Added `Current/Evaluation/stage2a_f_forward_mismatch_diagnosis.py`
  - geometry / direction audit
  - scale audit
  - clustering
  - microbenchmark
  - checkpoint reproducibility audit
  - figure manifest and reviewer-facing plots
- Added `Current/Evaluation/check_stage2a_f_artifacts.py`
  - checks per-preset augmented CSVs and Stage 2A.F summaries
- Added tests:
  - `tests/test_stage2a_f_geometry_audit_smoke.py`
  - `tests/test_stage2a_f_scale_audit_smoke.py`
  - `tests/test_stage2a_f_forward_mismatch_diagnosis_smoke.py`
- Updated:
  - `README.md`
  - `docs/IMPLEMENTATION_NOTES.md`
  - `docs/FILE_LINEAGE.md`
  - `Current/CODE_LINEAGE.md`

## Main diagnosis result

- Geometry semantics are **not** the primary mismatch driver on the reviewed
  GI presets.
- The raw PINN mismatch shows a strong affine / offset-like component and a
  fitted effective-attenuation drift relative to nominal `kappa = 5.0`.
- The active contracted export remains better-behaved as a working dataset
  than raw, but that does not remove the underlying forward-reference gap.
- Saved `I_exa_raw` is exactly reproducible from `model_state_dict.pt`, and
  `model_final.pt` matches `model_state_dict.pt` on the audited GI low ray set.

## Key artifacts

- `Artifacts/Forward_Mismatch_Diagnosis/TH_A_PureAbsorption/stage2a_f_geometry_audit_summary.json`
- `Artifacts/Forward_Mismatch_Diagnosis/TH_A_PureAbsorption/stage2a_f_scale_audit_summary.json`
- `Artifacts/Forward_Mismatch_Diagnosis/TH_A_PureAbsorption/stage2a_f_clustering_summary.json`
- `Artifacts/Forward_Mismatch_Diagnosis/TH_A_PureAbsorption/stage2a_f_microbenchmark_summary.json`
- `Artifacts/Forward_Mismatch_Diagnosis/TH_A_PureAbsorption/stage2a_f_checkpoint_comparison_summary.json`
- `Artifacts/Forward_Mismatch_Diagnosis/TH_A_PureAbsorption/stage2a_f_structured_diagnosis.json`
- `Artifacts/Forward_Mismatch_Diagnosis/TH_A_PureAbsorption/stage2a_f_figure_manifest.json`

## Verification

- `py_compile`
- `pytest -q tests`
- `python Current/Evaluation/stage2a_f_forward_mismatch_diagnosis.py --make-figures`
- `python Current/Evaluation/check_stage2a_f_artifacts.py`

All passed in this round.
