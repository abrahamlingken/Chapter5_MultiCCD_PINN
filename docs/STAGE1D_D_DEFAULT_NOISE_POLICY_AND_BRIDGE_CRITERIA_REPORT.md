# Stage 1D.D Default Noise Policy And Bridge Criteria Report

## Scope

Stage 1D.D does not move the project into thesis-grade CCD measurement,
scientific production, scattering production, or inverse solving. It only
freezes a first-pass default noise policy, extends the noise-source comparison
to a higher-information preset, and turns bridge-risk findings into explicit
stop/continue criteria.

## Why The Default Noise Source Role Can Now Be Frozen

Stage 1D.C showed that `contracted` was the better first-pass noise source role
for `GI_LOW_INFO_4CAM_16x16`, but that was still only one preset.

Stage 1D.D extends the same comparison to:

- `GI_LOW_INFO_4CAM_16x16`
- `GI_MID_INFO_8CAM_24x24`

In both cases the compared branches keep the same:

- preset
- ray table
- source model
- contract mode
- noise level
- noise seed

and only change:

- `source_intensity_array_for_noise`

That is enough to make the default choice auditable rather than informal.

## GI_LOW And GI_MID Noise-Source Comparison

### GI_LOW

- raw-source noise:
  - `count_above_1 = 61`
  - `fraction_above_1 = 0.1525`
  - `mean_abs_diff_vs_source = 0.0025138766591004456`
- contracted-source noise:
  - `count_above_1 = 36`
  - `fraction_above_1 = 0.09`
  - `mean_abs_diff_vs_source = 0.002480943605007117`

### GI_MID

- raw-source noise:
  - `count_above_1 = 305`
  - `fraction_above_1 = 0.17020089285714285`
  - `mean_abs_diff_vs_source = 0.002485819612094537`
- contracted-source noise:
  - `count_above_1 = 146`
  - `fraction_above_1 = 0.08147321428571429`
  - `mean_abs_diff_vs_source = 0.0024253869029325576`

## Default Recommendation

The default recommended first-pass noise source role remains:

- `contracted`

Evidence:

- `contracted_source_reduces_above_1_after_noise = true` on both GI low and GI mid
- `contracted_source_increases_mean_abs_diff_vs_source = false` on both GI low and GI mid
- the code-visible default now matches the reviewer-facing recommendation

This is a frozen first-pass engineering default, not a thesis-grade physical
claim.

## Bridge Criteria

Stage 1D.D converts the Stage 1D.C bridge-risk probe into explicit stop rules.

Current continue criteria for any higher-fidelity restricted bridge pilot:

- `bridge_active_scale_ratio_mean <= 1000`
- no extreme amplification flag
- not all bridge-active values above `1`
- no negative bridge-active values

Current bridge result:

- `bridge_active_scale_ratio_mean = 1087882.0`
- `bridge_active_scale_ratio_max = 1087882.0`
- `bridge_active_extreme_amplification_present = true`
- `all_bridge_active_values_above_1 = true`

Current bridge decision:

- `stop_higher_fidelity_bridge_pilot`

Primary blockers:

- `extreme_scale_amplification`
- `all_bridge_active_values_exceed_normalized_contract`

## Stage-Level Reading

What Stage 1D.D supports:

- freezing the first-pass default noise source role to `contracted`
- keeping raw-source noise branches as explicit reviewer-facing controls
- making the bridge stop condition explicit rather than narrative

What Stage 1D.D does not support:

- thesis-grade CCD measurement claims
- scientific-mode production
- scattering production
- inverse activation

## Conclusion

Stage 1D.D closes two reviewer-facing questions:

1. the first-pass default noise source role can now be frozen as `contracted`
   on the evidence currently available
2. the bridge pilot still fails explicit stop/continue guardrails and should
   remain blocked from any higher-fidelity restricted bridge pilot until those
   blockers are reduced

This remains a restricted protocol-hardening result, not a thesis-grade
scientific measurement result.
