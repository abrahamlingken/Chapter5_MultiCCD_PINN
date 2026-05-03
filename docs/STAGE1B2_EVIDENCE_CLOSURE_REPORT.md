<!-- New file for: Chapter5_MultiCCD_PINN Stage 1B.2 -->
# Stage 1B.2 Evidence Closure Report

## Scope

This round was limited to **Stage 1B.2**:

- clean up dead / pseudo-config fields
- close the directional-validation evidence chain with auditable artifacts
- add a minimal `I_pred-vs-I_ref` comparison when a safe model artifact exists
- tighten preset / mode / artifact semantics for external review

This round did **not** attempt:

- thesis-grade CCD synthetic dataset generation
- unpublished CCD effective-direction filtering
- inverse
- heavy training
- heavy FMC
- any thesis-grade accuracy claim

## Files Changed

Substantive code changes:

- `Current/Configs/forward_quality.py`
- `Current/EquationModels/RadTrans3D_ThermalSingleBand.py`
- `Current/Training/train_3d_thermal_forward.py`
- `Current/Evaluation/validate_directional_pure_absorption_reference.py`
- `Current/Evaluation/generate_ccd_synthetic_dataset.py`
- `tests/test_thermal_physics_smoke.py`
- `tests/test_directional_reference.py`
- `tests/test_training_cli_smoke.py`

Documentation changes:

- `README.md`
- `docs/IMPLEMENTATION_NOTES.md`
- `docs/FILE_LINEAGE.md`
- `Current/CODE_LINEAGE.md`
- `docs/PATCH_SUMMARY_STAGE1B2.md`
- this report

## training_scale_mode Audit Result

`training_scale_mode` was globally searched across the active project.

Observed result:

- it existed in `Current/Configs/forward_quality.py`
- it appeared in older Stage 1B.1 logs
- it did **not** participate in the active training code path
- it was not consumed in `Current/Training/train_3d_thermal_forward.py`
- it did not reach `Current/EquationModels/RadTrans3D_ThermalSingleBand.py`

Decision:

- `training_scale_mode` has been **removed**

Reason:

- leaving it in place would preserve a pseudo-configuration surface that looked
  meaningful to reviewers but had no runtime effect

## Live Loss-Scaling Controls

After Stage 1B.2, loss scaling is actually controlled by:

- `lambda_bc`
- `lambda_rte_adam`
- `lambda_rte_lbfgs`
- `radiance_scale_mode`
- `source_scale_mode`
- `residual_scale_mode`
- optional explicit scale overrides
- the selected preset itself (`smoke/main/teacher`)

In the active training path:

- `lambda_rte_adam` is consumed during the Adam warm-up stage
- `lambda_rte_lbfgs` is consumed during the L-BFGS stage
- `radiance/source/residual` scale modes are passed into
  `RadTrans3D_ThermalSingleBandPhysics`
- `compute_res_thermal(..., scaled_residual=True)` applies the residual scaling
  as a positive divisor, which changes optimization magnitude but not the PDE
  zero set

## Final Preset -> Mode Mapping

| preset | radiance_mode | effective scaling intent |
| --- | --- | --- |
| `smoke` | `normalized` | implicit normalized residual scale + reduced `lambda_rte` |
| `main` | `scientific` | `reference_source` residual scaling |
| `teacher` | `scientific` | `reference_source` residual scaling with thesis-facing angular/sampling budget |

## Directional Validation Artifacts

The following artifacts now exist under
`Artifacts/Chapter5_Forward/validation_smoke/`:

- `validation_summary.json`
- `query_points.npy`
- `reference_I.npy`
- `model_I.npy`
- `comparison_summary.json`
- `model_comparison_status.json`

`validation_summary.json` now records:

- `case_name`
- `wavelength_nm`
- `kappa`
- `sigma_s`
- `temperature`
- `number_of_query_points`
- `whether_model_comparison_was_run`
- `generated_files`
- `notes`

## Minimal I_pred-vs-I_ref Comparison

A minimal comparison was executed because a safe local model artifact existed:

- artifact used:
  `Results/Chapter5_Forward/TH_A/smoke/model_init.pt`
- artifact role:
  `model_init`
- radiance mode:
  `normalized`

Result classification:

- this is a **wiring/smoke comparison only**
- it is **not** a trained-accuracy claim
- it is **not** a thesis-grade forward-validation result

Saved metrics in `comparison_summary.json`:

- `max_abs_diff`
- `mean_abs_diff`
- `relative_l2`

## What Ran In This Round

Executed and logged:

- `py_compile`
- import smoke
- `pytest -q tests --basetemp .pytest_tmp_stage1b2`
- `python Current/Training/train_3d_thermal_forward.py --help`
- reference-only directional validation
- minimal model comparison using the refreshed `TH_A/smoke` dry-run artifact

Observed results:

- `py_compile`: passed
- import smoke: passed
- pytest: `14 passed`
- training CLI help: passed
- validation artifact generation: passed
- model comparison: passed

## Why This Still Does Not Mean “Ready For Stage 1C”

Stage 1B.2 closes evidence and semantics, but the project still should **not**
be treated as ready for full Stage 1C execution because:

- the current model comparison uses `model_init.pt`, not a meaningfully trained
  model
- the comparison is a pipeline/wiring check, not a physical-accuracy result
- the boundary model remains first-pass cold/vacuum inflow
- no thesis-grade CCD observation operator has been claimed or implemented
- no unpublished directional screening logic has been reconstructed

## Remaining Gaps Before Stage 1C

- move from init-level wiring comparison to a small but meaningful trained-model
  directional comparison
- define the Stage 1C observation-operator contract cleanly around CCD query
  points and metadata
- keep debug/normalized outputs clearly separated from future scientific
  `I_exa` / `I_mea` outputs
- preserve the explicit non-claim boundary around unpublished CCD filtering
