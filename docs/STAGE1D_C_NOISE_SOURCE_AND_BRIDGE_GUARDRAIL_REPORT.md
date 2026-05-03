# Stage 1D.C Noise-Source And Bridge Guardrail Report

## Scope

Stage 1D.C does not move the project into thesis-grade CCD measurement,
scientific production, scattering production, or inverse solving. It stays
inside the restricted Chapter 5 observation-layer protocol and asks two tighter
questions:

1. How sensitive is the first-pass noise branch to the chosen source array?
2. Is the scientific bridge pilot only runnable, or does it already show signs
   of stable forward-bridge behavior?

## Why The Noise-Source Comparison Was Needed

Stage 1D.B already made the GI low noise directory self-contained, but it used
`contracted` as the perturbation source by engineering choice. That is a
reasonable default, but not yet a justified default until we compare it against
`raw` under the same preset, ray table, source model, contract mode, noise
level, and noise seed.

This mirrors the MATLAB package mindset: keep the measurement-major protocol
fixed, change one sensitivity variable at a time, and summarize the result in a
reviewable table.

## Noise-Source Sensitivity Result

Compared directories:

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01_from_raw/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01_from_contracted/`

What stayed fixed:

- preset: `GI_LOW_INFO_4CAM_16x16`
- number of rays: `400`
- number of cameras: `4`
- source model: `Results/Chapter5_Forward_SlightlyStronger/TH_A/smoke/model_state_dict.pt`
- contract mode: `clip_01_firstpass`
- noise level: `0.01`
- noise seed: `321`

What changed:

- `source_intensity_array_for_noise`

Key result:

- raw-source noise:
  - `count_above_1 = 61`
  - `fraction_above_1 = 0.1525`
  - `mean_abs_diff_vs_source = 0.0025138766591004456`
  - `relative_l2_vs_source = 0.003891936505083926`
- contracted-source noise:
  - `count_above_1 = 36`
  - `fraction_above_1 = 0.09`
  - `mean_abs_diff_vs_source = 0.002480943605007117`
  - `relative_l2_vs_source = 0.0039057255526198354`

Interpretation:

- `contracted` materially reduces post-noise `> 1` excursions.
- In this GI low trial, `contracted` does not pay a larger mean perturbation
  cost than `raw`.
- The difference between the two noisy arrays is itself not negligible:
  - `mean_abs_diff = 0.011182646094692777`
  - `max_abs_diff = 0.15882286519070887`
  - `fraction_changed = 0.15`

Reviewer-facing default:

- default recommended first-pass noise source role: `contracted`

This is still an engineering default for the restricted first-pass branch, not
a thesis-grade physical claim.

## Bridge Guardrail Result

Bridge pilot directory:

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_BRIDGE_PILOT_2CAM_8x8_scientific/`

The directory is now review-ready and self-contained. It keeps:

- `I_exa_raw.npy`
- `I_exa_normalized_source.npy`
- `I_exa.npy` as the active bridge array
- `metadata.json`
- `dataset_summary.json`

Guardrail summary:

- `bridge_active_scale_ratio_mean = 1087882.0`
- `bridge_active_scale_ratio_max = 1087882.0`
- `bridge_active_extreme_amplification_present = true`
- `bridge_active_negative_prediction_count = 0`
- `bridge_active_count_above_1 = 72`
- `all_bridge_active_values_above_1 = true`

Interpretation:

- the bridge chain is runnable
- the bridge chain is not yet stable in a way that would justify moving to a
  higher-fidelity scientific pilot
- current bridge status remains:
  - `risk_probe_only`

Primary blockers:

- `extreme_scale_amplification`
- `all_bridge_active_values_exceed_normalized_contract`

## Stage-Level Readiness Reading

Stage 1D.C now provides:

- bounded-output baseline from Stage 1D.B
- paired raw-source vs contracted-source noise sensitivity
- self-contained bridge pilot with explicit guardrail metrics
- one merged review summary:
  - `Artifacts/CCD_Synthetic/stage1d_c_review/stage1d_c_review_summary.json`

What this supports:

- further restricted protocol hardening
- better default-policy decisions for first-pass noise
- tighter review of when the bridge chain should remain blocked

What this does not support:

- thesis-grade CCD measurement claims
- scientific-mode production
- scattering production
- inverse activation

## Conclusion

Stage 1D.C closes the reviewer-facing question it set out to answer.

- `contracted` is the better default first-pass noise source role in the
  current GI low setting.
- the bridge pilot is still only a quantified risk probe.
- the project may continue only into further restricted hardening, not into
  thesis-grade scientific production.
