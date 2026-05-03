# Project Status Visual Summary (2026-04-26)

## What Has Been Achieved

The project has already moved beyond scaffold and import-lineage work. The
current Chapter 5 codebase now has:

- a working 3D PINN forward operator for radiative intensity,
- a first-pass observation-layer dataset pipeline with measurement-major
  organization,
- explicit raw / contracted / noise / bridge artifact separation,
- a frozen default first-pass noise source policy (`contracted`),
- and a bridge path that is explicitly treated as `risk_probe_only`.

## Current Best Working Policy

Based on the controlled Stage 1E comparison:

- recommended output-stability strategy:
  `current_contracted_policy`
- recommended default first-pass noise source:
  `contracted`
- bridge status:
  `risk_probe_only_stop`
- continue to next higher-fidelity stage right now:
  `false`

## Evidence Snapshot

### Output Stability

For `GI_LOW_INFO_4CAM_16x16`:

- raw baseline:
  `count_above_1 = 60`
- contracted policy:
  `count_above_1 = 0`
  `mean_abs_diff_vs_raw = 0.011178501844406129`
- sigmoid candidate:
  `count_above_1 = 0`
  `mean_abs_diff_vs_raw = 0.04018785285251121`

For `GI_MID_INFO_8CAM_24x24`:

- raw baseline:
  `count_above_1 = 302`
- contracted policy:
  `count_above_1 = 0`
  `mean_abs_diff_vs_raw = 0.01816646508606417`
- sigmoid candidate:
  `count_above_1 = 0`
  `mean_abs_diff_vs_raw = 0.04719225996751635`

Reading:

- raw still exposes overshoot,
- contracted is still protocol hardening,
- but contracted is also the best current practical working policy among the
  tested strategies.

### Noise Strategy

For `GI_LOW_INFO_4CAM_16x16`:

- raw-source noise:
  `fraction_above_1 = 0.1525`
- contracted-source noise:
  `fraction_above_1 = 0.09`

For `GI_MID_INFO_8CAM_24x24`:

- raw-source noise:
  `fraction_above_1 = 0.17020089285714285`
- contracted-source noise:
  `fraction_above_1 = 0.08147321428571429`

Reading:

- contracted-source noise performs better on both low and mid presets,
- and it does so without a worse mean perturbation magnitude.

### Bridge

Current bridge guardrail metrics:

- `bridge_active_scale_ratio_mean = 1087882.0`
- `bridge_active_scale_ratio_max = 1087882.0`
- `extreme_amplification_present = true`
- `all_bridge_active_values_above_1 = true`

Reading:

- the bridge path is still useful as a risk probe,
- but it is not yet stable enough to justify a higher-fidelity scientific
  pilot.

## Visuals

### Output Stability Comparison

![Stage 1E Output Stability Comparison](C:/Users/abrahamlingken/Desktop/硕士论文/热辐射/RadiativeTransportPinns/Chapter5_MultiCCD_PINN/docs/figures/project_status_20260426/stage1e_output_stability_comparison.png)

### Noise Source Comparison

![Stage 1E Noise Source Comparison](C:/Users/abrahamlingken/Desktop/硕士论文/热辐射/RadiativeTransportPinns/Chapter5_MultiCCD_PINN/docs/figures/project_status_20260426/stage1e_noise_source_comparison.png)

### Bridge Policy Gate

![Stage 1E Bridge Policy Gate](C:/Users/abrahamlingken/Desktop/硕士论文/热辐射/RadiativeTransportPinns/Chapter5_MultiCCD_PINN/docs/figures/project_status_20260426/stage1e_bridge_policy_gate.png)

### Status Snapshot

![Stage 1E Status Snapshot](C:/Users/abrahamlingken/Desktop/硕士论文/热辐射/RadiativeTransportPinns/Chapter5_MultiCCD_PINN/docs/figures/project_status_20260426/stage1e_status_snapshot.png)

## Reviewer Entry Points

- `Artifacts/CCD_Synthetic/stage1e_output_stability/output_stability_summary.json`
- `Artifacts/CCD_Synthetic/stage1e_noise_strategy_review/noise_strategy_summary.json`
- `Artifacts/CCD_Synthetic/stage1e_bridge_policy/bridge_policy_summary.json`
- `Artifacts/CCD_Synthetic/stage1e_review/stage1e_review_summary.json`
- `docs/STAGE1E_OUTPUT_STABILITY_AND_BRIDGE_POLICY_REPORT.md`
- `docs/logs/stage1e_artifact_check.log`
