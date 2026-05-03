# Stage 2A.R Figure Guide

## Scope

These figures summarize the restricted Stage 2A.R forward-reference review.
They are reviewer-facing diagnostics only. They do not promote the project to
thesis-grade CCD measurement.

## Figure Set

- `stage2a_r_metric_overview`
  - compares raw-vs-ref and active-vs-ref mean abs diff and relative L2 across
    LOW / MID / HIGH using the analytic reference
- `stage2a_r_scatter_ref_vs_pred_GI_LOW_INFO_4CAM_16x16`
  - shows reference-vs-prediction scatter for GI low
- `stage2a_r_scatter_ref_vs_pred_GI_MID_INFO_8CAM_24x24`
  - shows reference-vs-prediction scatter for GI mid
- `stage2a_r_scatter_ref_vs_pred_GI_HIGH_INFO_12CAM_32x32`
  - shows reference-vs-prediction scatter for GI high
- `stage2a_r_abs_error_vs_path_length`
  - visualizes how absolute error varies with backward path length
- `stage2a_r_reference_crosscheck`
  - visualizes analytic-vs-ray-integral reference self-consistency
- `stage2a_r_by_camera_mean_abs_error`
  - compares per-camera mean abs error under the analytic reference

## Locations

Primary figure directory:

- `Artifacts/Forward_Reference/Stage2A_R_Figures/`

Documentation copy:

- `docs/figures/stage2a_r/`

Manifest:

- `Artifacts/Forward_Reference/Stage2A_R_Figures/stage2a_r_figure_manifest.json`

## Interpretation Boundary

- The metric overview and scatter plots compare current Chapter 5 first-pass
  PINN outputs against an independent pure-absorption reference.
- The crosscheck plot compares analytic and ray-integral references against each
  other, not against the PINN.
- All figures remain restricted-phase validation figures.
- None of them should be interpreted as proof of thesis-grade exact
  measurement fidelity.
