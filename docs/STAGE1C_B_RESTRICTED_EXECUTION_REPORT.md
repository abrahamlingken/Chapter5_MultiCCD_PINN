# Stage 1C.B Restricted Execution Report

## Summary

This round expands the first-pass observation layer from one low-information
dataset into a restricted low / mid / high information ladder.

The design stays faithful to the Chapter 5 forward target:

- query directional radiance `I(x, y, z, theta, phi)`
- build observation rows around boundary states `(r_b, s)`
- keep the organization measurement-major and matrix-inspired

It does not claim thesis-grade CCD measurement fidelity.

## How The MATLAB Package Helped

The MATLAB package was most helpful in four ways:

1. `RD.m`
   reinforced the idea that one measurement setting can generate many
   observation rows
2. `RDFs.m`
   motivated the idea of an information ladder built from multiple
   position/direction configurations
3. `reconstruction.m`
   reinforced that synthetic measurement generation should be a first-class
   forward artifact
4. `mean_max.m` plus `result_*.mat`
   motivated a compact sensitivity-summary scaffold rather than one-off outputs

## What Was Borrowed

Borrowed into Stage 1C.B:

- row-like observation records
- measurement-major batch organization
- information-density tiers
- synthetic-measurement artifacts
- compact sweep summaries

Direct Python mapping:

- `Current/Configs/camera_presets.py`
- `Current/Observation/ccd_geometry.py`
- `Current/Utils/io_formats.py`
- `Current/Evaluation/generate_ccd_synthetic_dataset.py`
- `Current/Evaluation/stage1c_firstpass_information_sweep.py`

## What Was Not Borrowed

Still not borrowed:

- the 2D graybody pseudo-inverse route
- inverse cleanup logic from `regular.m` / `regularization.m`
- any unpublished effective-direction filtering
- any claim that the MATLAB package is the doctoral thesis Chapter 6 final
  3D multi-CCD production implementation

Reason:

Stage 1C.B remains a restricted forward observation-layer expansion, not an
inverse implementation.

## Datasets Actually Generated

This round generated three restricted first-pass datasets:

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/FP_LOW_INFO_4CAM_16x16/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/FP_MID_INFO_8CAM_24x24/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/FP_HIGH_INFO_12CAM_32x32/`

Each contains:

- `ray_table.npz`
- `I_exa.npy`
- `metadata.json`
- `dataset_summary.json`

All three use:

- case: `TH_A_PureAbsorption`
- medium: pure absorption only
- radiance mode: normalized
- source model:
  `Results/Chapter5_Forward_SlightlyStronger/TH_A/smoke/model_state_dict.pt`

## Overshoot And Nonnegativity Results

### Low

- rays: `576`
- min: `0.1884`
- max: `1.1587`
- mean: `0.8002`
- negative count: `0`
- negative fraction: `0.0`
- above-1 count: `88`
- above-1 fraction: `0.1528`

### Mid

- rays: `1504`
- min: `0.1622`
- max: `1.3039`
- mean: `0.8195`
- negative count: `0`
- negative fraction: `0.0`
- above-1 count: `260`
- above-1 fraction: `0.1729`

### High

- rays: `2240`
- min: `0.0955`
- max: `1.2844`
- mean: `0.8141`
- negative count: `0`
- negative fraction: `0.0`
- above-1 count: `438`
- above-1 fraction: `0.1955`

Interpretation:

- nonnegativity is currently controlled in these restricted runs
- overshoot above `1` is real in all three tiers and becomes more visible as
  information density increases
- this should be treated as an explicit limitation, not hidden

## First-Pass Noise Hook

The first-pass noise hook is implemented and remains explicit opt-in through:

- `--allow-firstpass-noise`
- `--noise-level`

Output name:

- `I_mea_firstpass.npy`

Official Stage 1C.B run status:

- noise hook available
- noise hook not enabled in the recorded low / mid / high sweep

That choice was deliberate so the baseline sweep stays focused on `I_exa`.

## Restricted Sweep Output

This round also generated:

- `Artifacts/CCD_Synthetic/stage1c_b_sweep/sweep_summary.json`
- `Artifacts/CCD_Synthetic/stage1c_b_sweep/sweep_summary.csv`

This sweep is still:

- restricted
- first-pass
- forward-only
- non-thesis-grade

## Metadata Portability

Primary metadata fields now prefer project-relative paths:

- `source_model_artifact`
- `source_model_run_dir`
- `ray_table_path`
- `I_exa_path`

An absolute local path is retained only as an optional reviewer-facing field:

- `source_model_artifact_local_abs`

## Why This Is Still Not Thesis-Grade CCD Measurement

- no unpublished effective-direction filtering
- no final camera-response model
- no scattering-production observation datasets
- no final doctoral multi-CCD observation logic
- no thesis-grade `I_mea`
- normalized mode remains the active restricted execution mode

## Stage Judgment

Current judgment:

- Stage 1C.B restricted observation-layer expansion is complete enough to
  support the next restricted validation-oriented step
- but it is still not a thesis-grade CCD synthetic-measurement pipeline

Most important remaining gaps:

1. overshoot control in normalized-mode observation outputs
2. optional first-pass noise evaluation with the same low / mid / high ladder
3. stronger observation-side validation beyond current first-pass exact-output
   summaries
4. later, a documented transition into a more realistic observation contract
   without claiming unpublished doctoral internals
