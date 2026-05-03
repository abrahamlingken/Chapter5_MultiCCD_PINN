# Stage 1D.A Semantic Fix Report

Date: 2026-04-25

## Scope

This round does **not** advance the research stage. It is a repair-closure pass
for Stage 1D.A.

Its sole purpose is to fix a semantic artifact bug in the Stage 1D.A dataset
contract, regenerate the affected artifacts, and provide a review-ready set of
logs and summaries.

## 1. Root Cause

The bug was:

- the generator first saved `I_exa.npy` as the raw forward output
- only afterwards did it decide which array was the active dataset source
  (`raw` or `contracted`)

That created an inconsistency:

- metadata and summary could say `source_intensity_array = contracted`
- but `I_exa.npy` on disk still matched `I_exa_raw.npy`

This was a true artifact-semantics bug because it corrupted:

- downstream noise interpretation
- review of the Stage 1D.A bounded-output protocol
- later stage readiness judgement

## 2. Unified `I_exa.npy` Semantics After The Fix

The project now enforces a single rule:

- `I_exa.npy` always stores the **active dataset array**

The companion arrays are:

- `I_exa_raw.npy`
  - always the raw forward output when raw is defined
- `I_exa_contracted.npy`
  - the bounded companion array when the contract generates one
- `I_exa_normalized_source.npy`
  - only for the scientific bridge pilot, to preserve the normalized array used
    to build the bridge-scaled active dataset

This means:

- if `source_intensity_array = raw`, then `I_exa.npy == I_exa_raw.npy`
- if `source_intensity_array = contracted`, then
  `I_exa.npy == I_exa_contracted.npy`
- if `source_intensity_array = scientific_bridge`, then
  `I_exa.npy` is the bridge-scaled active array and
  `I_exa_normalized_source.npy` preserves the normalized source used to create
  it

## 3. Raw / Contracted / Active Relationship

### Normalized restricted datasets

For the repaired Stage 1D.A GI family:

- raw array:
  `I_exa_raw.npy`
- contracted array:
  `I_exa_contracted.npy`
- active array:
  `I_exa.npy`

Because the official Stage 1D.A GI runs use:

- `contract_mode = clip_01_firstpass`
- `source_intensity_array = auto`

the active array now resolves to:

- `source_intensity_array = contracted`

So the repaired semantics are:

- `I_exa.npy == I_exa_contracted.npy`
- `I_exa.npy != I_exa_raw.npy`

### Scientific bridge pilot

For the repaired bridge pilot:

- `I_exa_raw.npy` is still the raw normalized forward output
- `I_exa_normalized_source.npy` preserves the normalized source array selected
  for bridge scaling
- `I_exa.npy` is the bridge-scaled active array

The repaired bridge metadata now declares:

- `source_intensity_array = scientific_bridge`
- `selected_normalized_source_array = raw`
- `scientific_bridge_source_array = raw`

## 4. Noise Branch Semantics

The repaired self-contained noise branch is:

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01/`

Its current rules are:

- active dataset array:
  `I_exa.npy`
- raw companion:
  `I_exa_raw.npy`
- contracted companion:
  `I_exa_contracted.npy`
- perturbed output:
  `I_mea_firstpass.npy`

The branch metadata now explicitly records:

- `source_intensity_array = contracted`
- `source_intensity_array_for_noise = contracted`

So the current noise branch consumes:

- the contracted active array

This is now auditable both from metadata and from the regenerated arrays.

## 5. What Was Regenerated

The following directories were regenerated with the repaired semantics:

### Main GI datasets

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_MID_INFO_8CAM_24x24/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_HIGH_INFO_12CAM_32x32/`

### Self-contained noise branch

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01/`

### Scientific bridge pilot

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_BRIDGE_PILOT_2CAM_8x8_scientific/`

### Regenerated sweep

- `Artifacts/CCD_Synthetic/stage1d_a_sweep/sweep_summary.json`
- `Artifacts/CCD_Synthetic/stage1d_a_sweep/sweep_summary.csv`

## 6. Artifact Check Hardening

Stage 1D.A now has an explicit artifact-audit script:

- `Current/Evaluation/check_stage1d_a_artifacts.py`

It enforces:

1. if `source_intensity_array = raw`:
   - `I_exa.npy == I_exa_raw.npy`
2. if `source_intensity_array = contracted`:
   - `I_exa.npy == I_exa_contracted.npy`
3. if `source_intensity_array = scientific_bridge`:
   - `I_exa.npy == I_exa_normalized_source.npy * bridge_scale`
4. active-array statistics in `dataset_summary.json` match the actual
   `I_exa.npy`
5. raw-array statistics match `I_exa_raw.npy`
6. contracted-array statistics match `I_exa_contracted.npy` when present
7. noise-branch reconstruction matches the stored `I_mea_firstpass.npy` when
   noise metadata and seed are present
8. metadata path fields remain project-relative

The regenerated audit result is:

- `semantic_consistency_check = PASS`

in:

- `docs/logs/stage1d_a_fix_artifact_check.log`

## 7. Current Repaired Semantics Snapshot

### GI low repaired dataset

- `source_intensity_array = contracted`
- `I_exa_mean = 0.791993312984705`
- `I_exa_raw_mean = 0.8031718148291112`
- `count_above_1 = 0` on the active array
- `raw_count_above_1 = 60` on the raw array

This is the intended repaired behavior:

- active array is bounded companion
- raw overshoot is still preserved and reported separately

### GI low noise branch

- `source_intensity_array = contracted`
- `source_intensity_array_for_noise = contracted`
- `I_mea_firstpass_count_above_1 = 35`

The branch is now self-contained and semantically traceable.

### Bridge pilot

- `source_intensity_array = scientific_bridge`
- `selected_normalized_source_array = raw`
- `I_exa_mean = 742288.1031521292`
- `I_exa_raw_mean = 0.6823240968709191`

So `I_exa.npy` is no longer ambiguous in the bridge directory.

## 8. Re-review Readiness

Yes. After this repair:

- the core artifact-semantics bug has been fixed
- the affected Stage 1D.A datasets have been regenerated
- the sweep has been regenerated
- the artifact check now explicitly tests semantic consistency

So Stage 1D.A is now ready for external re-review as a repaired, review-ready
artifact set.

This still does **not** imply:

- thesis-grade measurement readiness
- inverse readiness
- transition into a new scientific stage

It only means the current Stage 1D.A contract is now semantically coherent and
externally auditable.
