# Patch Summary: Stage 2A.R

## Scope

Stage 2A.R is a restricted review-and-refinement pass on top of Stage 2A.
It does not enter inverse reconstruction, thesis-grade `I_mea`, scattering
production, or final doctoral Chapter 6 reproduction claims.

## Main Code Changes

- `Current/Solvers/Reference/pure_absorption_reference.py`
  - switched reference-direction priority to explicit `dir_x / dir_y / dir_z`
  - retained `theta / phi` only as a direction-consistency audit
  - added direction-consistency metadata to the reference build result
- `Current/Evaluation/generate_forward_reference_dataset.py`
  - now saves `path_length.npy`
  - now records richer path-length statistics and direction-audit metadata
  - now labels the output as `Stage 2A.R`
- `Current/Evaluation/compare_pinn_vs_reference.py`
  - added richer scalar error metrics
  - added `by_camera_summary`
  - extended `by_surface_summary`
  - added `path_length_binned_summary`
  - added per-ray CSV outputs for both raw-vs-ref and active-vs-ref
- `Current/Evaluation/cross_validate_forward_references.py`
  - new analytic-vs-ray-integral reference self-consistency crosscheck
- `Current/Evaluation/run_stage2a_r_reference_review.py`
  - new batch runner for LOW / MID / HIGH and both reference types
- `Current/Evaluation/plot_stage2a_r_forward_reference.py`
  - new Stage 2A.R figure generator and manifest export
- `Current/Evaluation/check_stage2a_artifacts.py`
  - expanded to cover LOW / MID / HIGH, both references, `path_length.npy`,
    per-ray CSVs, and crosschecks

## New Review Artifacts

- `Artifacts/Forward_Reference/TH_A_PureAbsorption/GI_HIGH_INFO_12CAM_32x32/`
  - completed with both analytic and ray-integral reference branches
- `Artifacts/Forward_Reference/TH_A_PureAbsorption/*/reference_crosscheck_analytic_vs_ray_integral.json`
- `Artifacts/Forward_Reference/TH_A_PureAbsorption/stage2a_r_review_summary.json`
- `Artifacts/Forward_Reference/TH_A_PureAbsorption/stage2a_r_review_summary.csv`
- `Artifacts/Forward_Reference/Stage2A_R_Figures/*`
- `docs/figures/stage2a_r/*`

## Validation Outcome

- LOW / MID / HIGH all completed under the same measurement-major ray tables
- both `I_exa_raw vs I_ref` and `I_exa(active) vs I_ref` were generated
- analytic-vs-ray-integral crosschecks passed the current tolerance gate on
  LOW / MID / HIGH
- the current dataset remains first-pass only even after Stage 2A.R, because
  the forward-reference mismatch is still nontrivial
