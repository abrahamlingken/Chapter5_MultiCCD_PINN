# Stage 1E Output Stability And Bridge Policy Report

## Scope

Stage 1E is a controlled design-and-validation round. It does not enter
thesis-grade CCD measurement, scientific-mode production, scattering cases, or
inverse solving.

The goal is to decide:

- which output-stability strategy is the best current working policy,
- whether the frozen first-pass noise-source default still holds under a
  strategy-aware review,
- and whether the bridge is ready for anything beyond a restricted risk probe.

## Compared Strategies

Stage 1E compares the following export strategies on the same:

- case: `TH_A_PureAbsorption`
- source model: stronger trained forward artifact
- observation contract: measurement-major row organization
- presets: `GI_LOW_INFO_4CAM_16x16` and `GI_MID_INFO_8CAM_24x24`

Strategies:

1. `raw_only_baseline`
2. `current_contracted_policy`
3. `sigmoid_export_candidate`

## Output-Stability Result

### GI_LOW

- raw:
  - `count_above_1 = 60`
  - `fraction_above_1 = 0.15`
  - `mean_abs_diff_vs_raw = 0.0`
- contracted:
  - `count_above_1 = 0`
  - `fraction_above_1 = 0.0`
  - `mean_abs_diff_vs_raw = 0.011178501844406129`
  - `number_of_modified_points = 60`
- sigmoid candidate:
  - `count_above_1 = 0`
  - `fraction_above_1 = 0.0`
  - `mean_abs_diff_vs_raw = 0.04018785285251121`
  - `number_of_modified_points = 400`

### GI_MID

- raw:
  - `count_above_1 = 302`
  - `fraction_above_1 = 0.16852678571428573`
  - `mean_abs_diff_vs_raw = 0.0`
- contracted:
  - `count_above_1 = 0`
  - `fraction_above_1 = 0.0`
  - `mean_abs_diff_vs_raw = 0.01816646508606417`
  - `number_of_modified_points = 302`
- sigmoid candidate:
  - `count_above_1 = 0`
  - `fraction_above_1 = 0.0`
  - `mean_abs_diff_vs_raw = 0.04719225996751635`
  - `number_of_modified_points = 1792`

## Best Current Working Policy

The current best working policy is:

- `current_contracted_policy`

Reason:

- it removes normalized overshoot in both GI low and GI mid
- it changes fewer points than the sigmoid export candidate
- it has the smallest mean deviation from raw among the bounded strategies

This does not turn contraction into a thesis-grade physical validation result.
It remains protocol hardening, but it is now also the best current practical
working policy for first-pass normalized exports.

## Raw Overshoot Status

Raw overshoot remains an active blocker for `raw_only_baseline`.

So the current reading is:

- raw output is still essential as an audit artifact
- raw output is not the best current active export policy

## Noise Strategy Reading

Stage 1E re-checks noise under explicit working strategies:

- raw strategy + raw-source noise
- contracted strategy + contracted-source noise

### GI_LOW

- raw-source noise:
  - `count_above_1 = 61`
  - `mean_abs_diff_vs_source = 0.0025138766591004456`
- contracted-source noise:
  - `count_above_1 = 36`
  - `mean_abs_diff_vs_source = 0.002480943605007117`

### GI_MID

- raw-source noise:
  - `count_above_1 = 305`
  - `mean_abs_diff_vs_source = 0.002485819612094537`
- contracted-source noise:
  - `count_above_1 = 146`
  - `mean_abs_diff_vs_source = 0.0024253869029325576`

Current default recommendation remains:

- `contracted`

Because on both presets it reduces noise-after-export overshoot without a worse
mean perturbation cost.

## Bridge Policy Gate

The bridge remains a policy gate, not a production path.

Current guardrail reading:

- `bridge_active_scale_ratio_mean = 1087882.0`
- `bridge_active_scale_ratio_max = 1087882.0`
- `extreme_amplification_present = true`
- `all_bridge_active_values_above_1 = true`

Current status:

- `risk_probe_only_stop`

Current blockers:

- `extreme_scale_amplification`
- `extreme_amplification_flag`
- `all_bridge_active_values_above_1`

## Stage-Level Decision

What Stage 1E supports:

- naming `current_contracted_policy` as the best current working export policy
- keeping `contracted` as the default first-pass noise source role
- treating the bridge as an explicit stop/continue policy gate

What Stage 1E does not support:

- a later constrained scientific pilot right now
- thesis-grade CCD measurement claims
- scientific-mode production
- scattering production
- inverse activation

Current stage-level answer:

- `continue_to_next_stage = false`

## Why This Is Still Not Thesis-Grade CCD Measurement

- the observation protocol remains first-pass and measurement-major
- contracted output is still protocol hardening, not a final physical proof
- raw overshoot is still present in the forward output
- the bridge is still blocked by explicit guardrails
- no unpublished effective-direction filtering has been implemented
- no thesis-grade `I_mea` production exists
