# Stage 1D.B Bounded Output Evaluation Report

## Scope

This round does not introduce a new solver, a new observation model, or a new
scientific claim. It evaluates the already repaired Stage 1D.A artifact
protocol under one review-facing audit lens:

- raw normalized outputs
- contracted normalized outputs
- the self-contained first-pass noise branch
- the scientific bridge pilot

The forward source model remains the stronger-than-smoke Chapter 5 artifact:

- `Results/Chapter5_Forward_SlightlyStronger/TH_A/smoke/model_state_dict.pt`

The MATLAB package continues to inform the organization pattern:

- one measurement ray = one observation record
- synthetic measurement first, perturbation second
- information/noise sensitivity summarized as compact result tables

It is still not used as the Chapter 5 solver.

## What The Four Artifact Classes Mean

### Raw

`raw` means the untouched normalized forward output from the Chapter 5 forward
model at the Stage 1 observation rows.

### Contracted

`contracted` means the bounded-output companion array produced by the explicit
Stage 1D value contract. It is a protocol-hardening output, not a thesis-grade
physical proof.

### Noise

`noise` means the first-pass perturbed array `I_mea_firstpass.npy`, generated
from a declared source array and recorded as a first-pass perturbation only.

### Bridge

`bridge` means the very small scientific-bridge pilot where a normalized source
array is scaled by a reference blackbody radiance. It is a risk probe, not a
scientific production dataset.

## GI_LOW Noise Branch Closure

`Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01/`
is now directory-level self-contained.

It contains:

- `ray_table.npz`
- `I_exa.npy`
- `I_exa_raw.npy`
- `I_exa_contracted.npy`
- `I_mea_firstpass.npy`
- `metadata.json`
- `dataset_summary.json`

The directory itself now tells an external reviewer:

- which preset it came from
- which source array is active
- which source array the noise branch consumed
- whether bounded contraction was enabled
- whether noise was applied
- what the noise level was

Current declared source semantics:

- `source_intensity_array = contracted`
- `source_intensity_array_for_noise = contracted`

So the official Stage 1D.B noise branch is explicitly a perturbation of the
bounded companion array, not of the raw normalized output.

## Contracted Relative To Raw

The goal here is not just to say that contraction removes `> 1` values, but to
quantify the size of that intervention.

| preset | mean_abs_diff | max_abs_diff | relative_l2 | fraction_changed | number_of_clipped_points |
| --- | ---: | ---: | ---: | ---: | ---: |
| `GI_LOW_INFO_4CAM_16x16` | `0.01118` | `0.15797` | `0.04147` | `0.1500` | `60` |
| `GI_MID_INFO_8CAM_24x24` | `0.01817` | `0.30712` | `0.06813` | `0.16853` | `302` |
| `GI_HIGH_INFO_12CAM_32x32` | `0.02172` | `0.39963` | `0.07586` | `0.18984` | `811` |

Interpretation:

- the bounded contract is not a tiny no-op
- its intervention grows with the current information-density ladder
- Stage 1D.B therefore keeps the raw arrays visible rather than hiding them

## Noise Relative To Source

The official Stage 1D.B noise trial is:

- `GI_LOW_INFO_4CAM_16x16_noise01`
- `noise_level = 0.01`
- source array role = `contracted`

Current quantitative change against that source:

- `mean_abs_diff_vs_source = 0.00240283`
- `max_abs_diff_vs_source = 0.01129827`
- `relative_l2_vs_source = 0.00383725`
- `noise_vs_source_fraction_changed = 1.0`
- `noise_vs_source_number_of_changed_points = 400`

Noise summary statistics:

- `I_mea_firstpass_negative_count = 0`
- `I_mea_firstpass_count_above_1 = 35`
- `I_mea_firstpass_fraction_above_1 = 0.0875`

Interpretation:

- the noise branch is now auditable relative to its declared source
- the perturbation is small in norm, but it can still push some entries above
  `1` even when the source array was bounded

## Bridge Pilot Risk

The bridge pilot remains:

- `GI_BRIDGE_PILOT_2CAM_8x8_scientific`

This is still only a bridge-risk probe.

Current bridge source semantics:

- `source_intensity_array = scientific_bridge`
- `scientific_bridge_source_array = raw`

Raw normalized source statistics:

- `raw min = 0.10600`
- `raw max = 1.08113`
- `raw mean = 0.68232`
- `raw count_above_1 = 5 / 72`

Bridge-active statistics:

- `bridge active min = 115316.8848`
- `bridge active max = 1176137.8766`
- `bridge active mean = 742288.1032`
- `bridge active negative count = 0`
- `bridge active count_above_1 = 72 / 72`

Amplification summary:

- `bridge_active_scale_ratio_min = 1087882.0`
- `bridge_active_scale_ratio_max = 1087882.0`
- `bridge_active_scale_ratio_mean = 1087882.0`
- `bridge_active_extreme_amplification_present = true`

Interpretation:

- the bridge path is numerically runnable
- it is not numerically gentle
- the amplification is deliberate but large enough that the bridge should still
  be treated as a risk probe, not as a production-ready scientific data path

## Unified Bounded-Output Summary

The cross-role evaluation artifact is:

- `Artifacts/CCD_Synthetic/stage1d_b_evaluation/bounded_output_summary.json`
- `Artifacts/CCD_Synthetic/stage1d_b_evaluation/bounded_output_summary.csv`

The paired artifact check additionally verifies that the metadata path fields
point to the declared source layer rather than merely being present.

It puts the following roles into one table:

- GI low raw
- GI low contracted
- GI low noise
- GI mid raw
- GI mid contracted
- GI high raw
- GI high contracted
- bridge raw
- bridge active

This lets an external reviewer compare:

- out-of-range behavior
- contraction cost
- noise perturbation magnitude
- bridge amplification magnitude

without switching between multiple artifact-specific reports.

## What Stage 1D.B Says About Readiness

Stage 1D.B strengthens the protocol and makes review easier, but it does not by
itself authorize a thesis-grade claim.

Current judgement:

- **GO** for continued restricted protocol hardening and more explicit
  downstream observation-layer consumption tests
- **NO-GO** for thesis-grade CCD measurement claims
- **NO-GO** for formal scientific-mode production sweeps
- **NO-GO** for inverse activation

The main remaining reasons are:

1. raw normalized overshoot still exists and is only handled by explicit
   protocol contraction, not resolved at the forward-model level
2. the noise branch is still first-pass perturbation only
3. the bridge pilot shows very large amplification and remains a risk study,
   not a stable scientific production path
4. unpublished effective-direction filtering is still absent

## Why This Is Still Not Thesis-Grade CCD Measurement

- contracted arrays are protocol hardening, not physical proof
- `I_mea_firstpass` is only a lightweight perturbation branch
- bridge scaling is only a very small preparation path
- the doctoral Chapter 6 final 3D multi-CCD code path is still not reproduced
- no unpublished effective-direction filtering logic has been implemented

## Verification

This round generated:

- `docs/logs/stage1d_b_pycompile.log`
- `docs/logs/stage1d_b_import_smoke.log`
- `docs/logs/stage1d_b_pytest.log`
- `docs/logs/stage1d_b_dataset_generation.log`
- `docs/logs/stage1d_b_evaluation.log`
- `docs/logs/stage1d_b_artifact_check.log`

Observed outcome:

- modified-file `py_compile`: passed
- import smoke: passed
- `pytest -q tests`: passed
- dataset regeneration: passed
- bounded-output evaluation summary: passed
- artifact check: passed
