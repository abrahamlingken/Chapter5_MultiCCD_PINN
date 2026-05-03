# Stage 2A.G Figure Guide

## Figure directory

- `Artifacts/Forward_Mismatch_Diagnosis/TH_A_PureAbsorption/stage2a_g_loss_weight_sweep/figures/`

## Manifest

- `stage2a_g_figure_manifest.json`

## Figures

### `stage2a_g_training_curves.png`

Use this figure to see whether lower training loss translates into lower
forward-reference mismatch. In this round it does not: `default_400x400`
reaches a low optimizer loss but still performs poorly against `I_ref`.

### `stage2a_g_raw_metric_overview.png`

This is the fastest reviewer-facing summary. It shows, per preset and strategy:

- raw-vs-reference mean abs diff
- raw-vs-reference relative L2
- raw negative count
- raw count above 1

### `stage2a_g_path_profile_GI_LOW_INFO_4CAM_16x16.png`
### `stage2a_g_path_profile_GI_MID_INFO_8CAM_24x24.png`

These show how each strategy behaves as a function of path length:

- left: raw prediction against the reference along the same path-length axis
- right: absolute error versus path length

They are useful for checking whether the strategy only changes the global scale
or also changes short-path / long-path behavior.

### `stage2a_g_scatter_GI_LOW_INFO_4CAM_16x16.png`
### `stage2a_g_scatter_GI_MID_INFO_8CAM_24x24.png`

These scatter plots compare `I_raw` and `I_ref` directly. The diagonal is the
ideal exact-match line. Systematic departure from the diagonal indicates
forward mismatch that remains even after changing loss weights.

## Interpretation boundary

These figures are diagnosis-only.

They help answer:

- whether loss weighting matters
- whether more epochs alone are enough
- whether the current smoke setup drifts toward better or worse raw behavior

They do **not** justify:

- thesis-grade measurement language
- inverse readiness
- scattering readiness
- treating contracted output as physical truth
