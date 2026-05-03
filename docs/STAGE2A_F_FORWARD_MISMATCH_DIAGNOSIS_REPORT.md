# Stage 2A.F Forward Mismatch Diagnosis Report

## Purpose

Stage 2A.F is a **first-pass / restricted forward diagnosis** round for the
Chapter 5 observation-layer pipeline.

It asks:

> Why does the current raw PINN export `I_exa_raw` still differ materially from
> the independent pure-absorption reference `I_ref`, even after Stage 2A / 2A.R
> established same-ray-set reference comparison?

This report keeps two questions separate:

1. forward-model accuracy:
   `I_exa_raw vs I_ref`
2. working dataset behavior:
   `I_exa(active) vs I_ref`

Those are not the same conclusion.

## Scope and restrictions

This round remains restricted to:

- `TH_A_PureAbsorption`
- known constant `kappa = 5.0`
- `sigma_s = 0`
- the existing LOW / MID / HIGH GI ray tables
- the existing stronger-trained source model
- diagnosis only

This round does **not**:

- enter inverse reconstruction
- enter thesis-grade `I_mea`
- enter scattering production
- turn contracted arrays into physical truth
- claim final Chapter 6 multi-CCD reproduction

## Implemented diagnosis layers

- geometry / direction audit
- scale audit
- error clustering
- unit-cube microbenchmark
- checkpoint reproducibility comparison
- reviewer-facing figures and figure manifest

Artifact root:

- [Artifacts/Forward_Mismatch_Diagnosis/TH_A_PureAbsorption](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Mismatch_Diagnosis\TH_A_PureAbsorption>)

## Geometry / direction audit

The geometry audit checks:

- surface / normal consistency
- `s·n`
- outgoing condition
- near-tangent flag
- saved vs recomputed backward path length
- `theta / phi` vs explicit `dir_x / dir_y / dir_z`

### Geometry audit table

| preset | outgoing pass fraction | near-tangent fraction | max path-length abs diff | max theta/phi direction l2 diff |
| --- | ---: | ---: | ---: | ---: |
| GI_LOW_INFO_4CAM_16x16 | 1.0000 | 0.0000 | 0.0 | 8.12e-16 |
| GI_MID_INFO_8CAM_24x24 | 1.0000 | 0.0000 | 0.0 | 7.99e-16 |
| GI_HIGH_INFO_12CAM_32x32 | 1.0000 | 0.0262 | 0.0 | 8.53e-16 |

### Geometry reading

- The outgoing condition passes on all reviewed rays.
- Saved `path_length.npy` agrees with recomputed unit-cube backward path length.
- `theta / phi` and explicit direction vectors agree to machine precision.
- Therefore the current raw-vs-reference gap is **not primarily explained by
  geometry semantic mistakes** in the audited observation rows.

## Scale audit

Raw mismatch was fitted three ways:

1. `I_raw ≈ a I_ref + b`
2. `I_raw ≈ a0 I_ref`
3. `I_raw ≈ A(1-exp(-kappa_eff*l))+B`

### Scale audit table

| preset | identity MAD | affine `a` | affine `b` | affine RMSE | scale-only `a0` | scale-only RMSE | path `kappa_eff` | path `A` | path `B` | path RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GI_LOW_INFO_4CAM_16x16 | 0.1598 | 0.4250 | 0.4836 | 0.1574 | 1.0127 | 0.2121 | 1.0134 | 0.5145 | 0.6294 | 0.1534 |
| GI_MID_INFO_8CAM_24x24 | 0.1972 | 0.3744 | 0.5414 | 0.1754 | 1.0149 | 0.2788 | 1.4073 | 0.4792 | 0.6101 | 0.1690 |
| GI_HIGH_INFO_12CAM_32x32 | 0.1642 | 0.4358 | 0.4944 | 0.1714 | 1.0136 | 0.2282 | 1.3335 | 0.4862 | 0.6177 | 0.1656 |

### Scale reading

- A pure multiplicative explanation is weak:
  `a0 ≈ 1.01`, but the zero-intercept RMSE stays close to the raw baseline.
- An affine model improves much more than a zero-intercept model, which points
  to a strong **offset-like / normalization-like distortion** in raw outputs.
- The effective attenuation fit prefers `kappa_eff ≈ 1.0 ~ 1.4`, far below the
  nominal `kappa = 5.0`.
- So the mismatch is not well described as “same physics, only a scalar
  amplitude error”.

## Error clustering

Clustering was computed on `I_exa_raw vs I_ref` by:

- surface
- camera
- path-length bin
- `s·n` bin
- theta bin
- phi bin
- near-tangent vs non-near-tangent

### Main clustering findings

- **Worst surface** across LOW / MID / HIGH is consistently `y_plus`.
- **Worst camera** across LOW / MID / HIGH is consistently `camera 1`.
- **Worst path-length bin** is consistently the shortest-path bin:
  - LOW: `0.1156 ~ 0.1208`
  - MID: `0.0042 ~ 0.1403`
  - HIGH: `0.0254 ~ 0.1655`
- **Worst `s·n` bin** is typically `0.6 ~ 0.8`, not the most normal-emission
  bin.
- Near-tangent rays are not a major driver in LOW / MID because their fraction
  is zero there.
- In HIGH, near-tangent rays exist (`2.62%`) and are somewhat worse than
  non-near-tangent rays, but the delta is small relative to the overall raw
  mismatch.

### Clustering conclusion

The mismatch clusters more strongly with **specific surfaces / cameras and very
short path lengths** than with a general geometry failure.

## Microbenchmark

The microbenchmark uses 12 hand-constructed unit-cube boundary rays with the
same pure-absorption analytic reference.

Results:

- PINN inference was available
- `mean_abs_diff = 0.05172`
- `max_abs_diff = 0.17017`
- `relative_l2 = 0.06696`
- `negative_prediction_count = 0`
- `count_above_1 = 7`
- `I_raw_min = 0.9228`
- `I_raw_max = 1.1545`
- `I_ref_min = 0.9743`
- `I_ref_max = 0.9933`

### Microbenchmark reading

- On this tiny synthetic set, raw PINN outputs remain tightly clustered near a
  high baseline and still overshoot above `1` on several rays.
- That is qualitatively consistent with the larger same-ray-set diagnosis:
  the issue is not merely a file or export accident.

## Checkpoint comparison

Checkpoint audit was performed on the GI low ray set.

Results:

| comparison | mean abs diff | max abs diff | relative l2 | fraction changed |
| --- | ---: | ---: | ---: | ---: |
| saved raw vs recomputed `model_state_dict.pt` | 0.0 | 0.0 | 0.0 | 0.0 |
| `model_final.pt` vs `model_state_dict.pt` | 0.0 | 0.0 | 0.0 | 0.0 |

### Checkpoint reading

- The stored `I_exa_raw.npy` is exactly reproducible from the saved
  `model_state_dict.pt`.
- `model_final.pt` and `model_state_dict.pt` are identical on the audited GI
  low ray set.
- So the mismatch is **not** explained by checkpoint serialization drift or by
  “the saved raw array came from a different model artifact”.

## Raw-vs-ref vs active-vs-ref

The active contracted export still behaves better than raw as a working
dataset.

Across LOW / MID / HIGH:

- mean raw `mean_abs_diff` = `0.1737`
- mean active `mean_abs_diff` = `0.1567`

That means contracted active export is still the better **working** dataset
policy, but Stage 2A.F does **not** reinterpret that as raw forward accuracy.

## Structured diagnosis

Current structured diagnosis:

- geometry semantics are **not** the primary driver
- strong affine / offset-like mismatch signal is present
- effective-attenuation mismatch signal is present
- saved raw arrays are reproducible from the checkpoint
- active(contracted) export improves working-dataset behavior but does not
  resolve the underlying raw forward-reference gap

Most likely current explanation, in restricted first-pass language:

1. there is a stable raw forward mismatch relative to the independent
   pure-absorption reference;
2. that mismatch looks more like a bounded / offset / source-normalization
   distortion than a pure geometry-row bug;
3. the mismatch is strongest on specific surfaces/cameras and on the shortest
   path-length rays;
4. contracted export is still useful as a working dataset policy, but it is
   not a substitute for fixing the raw forward mismatch.

## What this still does not justify

Stage 2A.F still does **not** justify:

- thesis-grade exact measurement language
- formal inverse reconstruction
- scattering production
- thesis-grade `I_mea`
- treating contracted as physical truth

## Recommended next step

The next constrained step should still stay on the **forward** side:

1. audit raw PINN output scaling / offset behavior at the model-input / output
   interface, especially around the normalized source and boundary terms;
2. do a targeted short-path / `y_plus` / `camera 1` diagnosis rather than a
   broad new feature expansion;
3. only consider a later constrained scientific pilot after the raw-vs-ref gap
   is materially reduced, not merely after contracted export behaves better.

## Key files

- [stage2a_f_geometry_audit_summary.json](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Mismatch_Diagnosis\TH_A_PureAbsorption\stage2a_f_geometry_audit_summary.json>)
- [stage2a_f_scale_audit_summary.json](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Mismatch_Diagnosis\TH_A_PureAbsorption\stage2a_f_scale_audit_summary.json>)
- [stage2a_f_clustering_summary.json](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Mismatch_Diagnosis\TH_A_PureAbsorption\stage2a_f_clustering_summary.json>)
- [stage2a_f_microbenchmark_summary.json](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Mismatch_Diagnosis\TH_A_PureAbsorption\stage2a_f_microbenchmark_summary.json>)
- [stage2a_f_checkpoint_comparison_summary.json](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Mismatch_Diagnosis\TH_A_PureAbsorption\stage2a_f_checkpoint_comparison_summary.json>)
- [stage2a_f_structured_diagnosis.json](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Mismatch_Diagnosis\TH_A_PureAbsorption\stage2a_f_structured_diagnosis.json>)
