# Stage 1D.A Bounded Output And Bridge Report

Date: 2026-04-25

## Scope

This round stays inside a restricted Chapter 5 boundary:

- pure absorption only
- known constant `kappa`
- `sigma_s = 0`
- stronger trained forward model as the source operator
- normalized mode as the main dataset path
- scientific mode only as a very small bridge pilot
- `I_exa` as the main product
- `I_mea_firstpass` only as an explicit perturbation branch

It does **not** claim:

- doctoral-thesis Chapter 6 final 3D multi-CCD code reproduction
- unpublished effective-direction filtering
- thesis-grade `I_mea`
- inverse readiness
- scientific-mode production dataset generation

## 1. What Was Hardened

Stage 1C.C already gave the project:

- geometry-isolated `GI_*` preset families
- a working first-pass noise hook
- GI-family information sweeps
- relative-path metadata

Stage 1D.A hardens that protocol in three ways.

### 1.1 Explicit bounded-output contract

`Current/Observation/value_contracts.py` now defines three explicit modes:

- `raw`
- `report_only`
- `clip_01_firstpass`

The key rule is:

- raw arrays are always preserved
- bounded arrays are optional companions
- contraction is never allowed to silently overwrite the raw forward output

For normalized first-pass datasets this means:

- `I_exa_raw.npy` preserves the direct model output
- `I_exa_contracted.npy` is created only when the bounded contract is enabled
- `I_exa.npy` remains the active dataset array for the selected mode, but the
  raw companion is always retained for auditability

### 1.2 Self-contained noise branch

The Stage 1C.C noise hook existed and was executable. Stage 1D.A turns it into
an auditable branch dataset:

- `ray_table.npz`
- `I_exa.npy`
- `I_exa_raw.npy`
- `I_exa_contracted.npy`
- `I_mea_firstpass.npy`
- `metadata.json`
- `dataset_summary.json`

The branch explicitly records:

- `whether_noise_was_applied`
- `noise_kind`
- `noise_level`
- `source_intensity_array`
- that this is first-pass perturbation only, not thesis-grade measurement
  emulation

### 1.3 Scientific-bridge preparation

Stage 1D.A adds a very small bridge-only preset:

- `GI_BRIDGE_PILOT_2CAM_8x8`

and a bridge-only execution mode:

- `scientific_bridge_firstpass`

This mode does **not** start scientific production. It only checks whether the
current observation pipeline can carry:

- a small ray table
- a raw normalized source array
- a bridge-scaled output array
- metadata that clearly marks the result as bridge preparation only

## 2. Raw vs Contracted

The relationship is now explicit and auditable.

### Raw

`I_exa_raw.npy` is the direct normalized prediction from the stronger trained
forward model at the generated observation rows.

Raw statistics are written into:

- `metadata.json`
- `dataset_summary.json`
- `stage1d_a_sweep/sweep_summary.json`

### Contracted

`I_exa_contracted.npy` exists only when `contract_mode = clip_01_firstpass`.

Its intended role is:

- bounded-output handling for restricted first-pass normalized datasets
- not a claim of physical correctness
- not a replacement for the raw audit trail

Stage 1D.A records:

- whether a contracted array was generated
- contracted statistics
- `count_outside_contract_after_processing`
- `contract_delta_linf`
- `contract_delta_mean_abs`

This makes the difference between “what the model predicted” and “what the
protocol bounded for first-pass handling” externally reviewable.

## 3. Generated Stage 1D.A Artifacts

### GI low raw + contracted

`Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16/`

Contains:

- `ray_table.npz`
- `I_exa.npy`
- `I_exa_raw.npy`
- `I_exa_contracted.npy`
- `metadata.json`
- `dataset_summary.json`

### Self-contained noise branch

`Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01/`

Contains:

- `ray_table.npz`
- `I_exa.npy`
- `I_exa_raw.npy`
- `I_exa_contracted.npy`
- `I_mea_firstpass.npy`
- `metadata.json`
- `dataset_summary.json`

### Scientific bridge pilot

`Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_BRIDGE_PILOT_2CAM_8x8_scientific/`

Contains:

- `ray_table.npz`
- `I_exa.npy`
- `I_exa_raw.npy`
- `I_exa_normalized_source.npy`
- `metadata.json`
- `dataset_summary.json`

### Stage 1D.A sweep

`Artifacts/CCD_Synthetic/stage1d_a_sweep/`

Contains:

- `sweep_summary.json`
- `sweep_summary.csv`

It summarizes:

- GI low / mid / high raw statistics
- contracted statistics
- one explicit GI low noise row

## 4. Overshoot And Nonnegativity

### GI raw outputs

- GI low:
  - rays `400`
  - min `0.2129`
  - max `1.1580`
  - mean `0.8032`
  - negative count `0`
  - above-1 count `60`
  - above-1 fraction `0.1500`
- GI mid:
  - rays `1792`
  - min `0.1060`
  - max `1.3071`
  - mean `0.8072`
  - negative count `0`
  - above-1 count `302`
  - above-1 fraction `0.1685`
- GI high:
  - rays `4272`
  - min `0.1596`
  - max `1.3996`
  - mean `0.8327`
  - negative count `0`
  - above-1 count `811`
  - above-1 fraction `0.1898`

Interpretation:

- nonnegativity remains controlled
- overshoot above `1` remains materially present in the raw normalized outputs

### GI contracted outputs

- GI low:
  - max `1.0000`
  - contracted above-1 count `0`
  - `contract_delta_linf = 0.1580`
  - `contract_delta_mean_abs = 0.0112`
- GI mid:
  - max `1.0000`
  - contracted above-1 count `0`
  - `contract_delta_linf = 0.3071`
  - `contract_delta_mean_abs = 0.0182`
- GI high:
  - max `1.0000`
  - contracted above-1 count `0`
  - `contract_delta_linf = 0.3996`
  - `contract_delta_mean_abs = 0.0217`

Interpretation:

- the contract removes out-of-range values by construction
- it does not prove the raw forward model is already bounded
- the raw arrays remain the source of truth for overshoot auditing

### Noise branch

For `GI_LOW_INFO_4CAM_16x16_noise01`:

- source array used for perturbation: `contracted`
- `I_mea_firstpass_min = 0.2124`
- `I_mea_firstpass_max = 1.0073`
- `I_mea_firstpass_mean = 0.7917`
- negative count `0`
- above-1 count `36 / 400`

Interpretation:

- the branch is self-contained
- the input to the perturbation path is bounded
- the perturbation itself can still nudge some values slightly above `1`
- this is acceptable for a first-pass perturbation branch, but it is not yet a
  final measurement model

### Scientific bridge pilot

For `GI_BRIDGE_PILOT_2CAM_8x8_scientific`:

- normalized source rays `72`
- raw normalized source min `0.1060`
- raw normalized source max `1.0811`
- raw normalized source above-1 count `5`
- bridge-scaled min `115316.8848`
- bridge-scaled max `1176137.8766`
- bridge-scaled mean `742288.1032`
- bridge-scaled negative count `0`

Interpretation:

- the bridge pilot is numerically runnable
- the normalized source still shows small overshoot
- after bridge scaling, the `> 1` check is no longer the right diagnostic
  because the array is no longer in normalized units

## 5. Artifact Check Result

`docs/logs/stage1d_a_artifact_check.log` independently checked:

- file existence
- ray-count consistency
- summary-vs-array statistic consistency
- relative-path portability in metadata
- sweep-row consistency against the per-dataset summaries

Result:

- `ALL_OK = True`

This means the Stage 1D.A raw / contracted / noise / bridge branches are now
internally self-consistent as stored artifacts.

## 6. MATLAB-Informed Continuity

The MATLAB package continues to inform the project at the protocol level:

- `RD.m` reinforces the “one measurement row per accepted ray” idea
- `RDFs.m` reinforces multi-setting batch measurement organization
- `reconstruction.m` reinforces the workflow split between synthetic
  measurement generation and later inverse steps
- `mean_max.m` reinforces separating information and noise effects in summary
  studies

Stage 1D.A follows those ideas without importing the MATLAB package as a
solver or claiming doctoral-thesis equivalence.

## 7. Why This Is Still Not Thesis-Grade CCD Measurement

- no unpublished effective-direction filtering has been implemented
- no thesis-grade `I_mea` model has been implemented
- no scattering-production dataset exists
- no inverse route is active
- the scientific bridge is only a tiny pilot, not a production path
- raw normalized overshoot is still present and remains an active limitation

## 8. Stage Conclusion

### Readiness judgement

- **GO** for a next higher bounded preparation layer focused on:
  - tighter bounded-output policy experiments
  - richer first-pass noise studies
  - additional scientific-bridge preparation
- **NO-GO** for thesis-grade scientific dataset production or inverse work

### Remaining blockers before a higher-fidelity layer

The most important remaining blockers are:

1. Raw normalized overshoot is still materially present across the GI ladder.
2. The scientific bridge has only been exercised on a tiny bridge pilot.
3. The first-pass noise branch is protocol-correct but still deliberately weak
   and not a thesis-grade measurement model.
4. No effective-direction filtering or higher-fidelity observation physics has
   been introduced.
