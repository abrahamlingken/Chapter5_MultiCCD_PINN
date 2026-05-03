# Stage 2A.Fix-BC Patch Summary

## Scope

This patch adds a controlled forward-only correction study for the Chapter 5
raw PINN baseline. The goal is to test whether stronger cold-inflow boundary
enforcement can reduce the positive raw baseline without relying on contracted
exports, clipping, bridge artifacts, or any inverse logic.

## Code changes

- `Current/Training/train_3d_thermal_forward.py`
  - added `run_tag`/separate run-directory support for independent Fix-BC checkpoints
  - added `n_boundary` override support
  - added optional Adam-stage checkpoint export
  - added stage-level training monitors:
    - inflow boundary mean / RMSE / q95 / max
    - by-surface inflow means
    - short-path micro-ray mean signed / abs diff
  - added `--boundary-monitor-samples`
- `Current/Evaluation/stage2a_fix_bc_boundary_audit.py`
  - boundary-only audit for raw inflow predictions
- `Current/Evaluation/stage2a_fix_bc_micro_ray_eval.py`
  - raw-only micro-ray reference comparison on six faces
- `Current/Evaluation/stage2a_fix_bc_summary.py`
  - reuses LOW / MID / HIGH ray tables and references
  - regenerates raw-only Fix-BC datasets
  - compares `I_raw_fixbc` vs `I_ref`
  - writes stage-level summary / CSV / decision report / improvement plot
- tests
  - `tests/test_stage2a_fix_bc_boundary_audit_smoke.py`
  - `tests/test_stage2a_fix_bc_micro_ray_eval_smoke.py`
  - `tests/test_stage2a_fix_bc_summary_smoke.py`

## Experiment variants

- `fix_bc_v1_weighted`
  - stronger BC weight
  - preserved baseline PDE weights
  - improved inflow baseline strongly, but degraded LOW / MID / HIGH raw-vs-ref
- `fix_bc_v2_weighted_balanced`
  - still stronger BC than baseline
  - stronger PDE weights than baseline
  - larger boundary sample count
  - selected as the current best Fix-BC run because it improves boundary audit,
    short-path bias, and all three `relative_l2` preset scores

## Outcome

Stage 2A.Fix-BC produced a useful restricted correction result:

- cold inflow baseline was reduced materially
- short-path raw positive bias was reduced materially
- LOW / MID / HIGH `raw-vs-reference relative_l2` all improved for the selected
  `fix_bc_v2_weighted_balanced` run

This still does **not** upgrade the project to thesis-grade measurement or
formal inverse readiness.
