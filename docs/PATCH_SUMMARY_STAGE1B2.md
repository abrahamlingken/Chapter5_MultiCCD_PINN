<!-- New file for: Chapter5_MultiCCD_PINN Stage 1B.2 -->
# Patch Summary Stage 1B.2

## Main Code Changes

- `Current/Configs/forward_quality.py`
  Removed the dead field `training_scale_mode` and kept only live
  loss-scaling controls.

- `Current/Training/train_3d_thermal_forward.py`
  Added explicit `loss_scaling_controls` metadata so reviewers can see which
  fields really affect runtime behavior.

- `Current/EquationModels/RadTrans3D_ThermalSingleBand.py`
  Updated Stage 1B.2 labeling and kept the active scaling interface unchanged.

- `Current/Evaluation/validate_directional_pure_absorption_reference.py`
  Upgraded from a code-level validation helper to an evidence-producing CLI:
  it now writes query/reference/model arrays plus summary/status/comparison
  JSON files.

- `Current/Evaluation/generate_ccd_synthetic_dataset.py`
  Kept Stage 1B compatibility semantics explicit and retained Stage 1B/1B.2
  run-directory sidecar support.

## Test Changes

- `tests/test_thermal_physics_smoke.py`
  Added the dead-field cleanup assertion.

- `tests/test_directional_reference.py`
  Added artifact-generation coverage for reference-only validation.

- `tests/test_training_cli_smoke.py`
  Added assertions for live loss-scaling metadata in `training_info.json`.

## Documentation Changes

- `README.md`
  Moved project status from Stage 1B.1 to Stage 1B.2.

- `docs/IMPLEMENTATION_NOTES.md`
  Added the dead-field cleanup and evidence-closure summary.

- `docs/FILE_LINEAGE.md`
  Added Stage 1B.2 reports, logs, validation artifacts, and updated runtime
  notes for the modified files.

- `Current/CODE_LINEAGE.md`
  Updated runtime-role notes for Stage 1B.2.

- `docs/STAGE1B2_EVIDENCE_CLOSURE_REPORT.md`
  New Stage 1B.2 audit report.

## Evidence Produced

- `docs/logs/stage1b2_pycompile.log`
- `docs/logs/stage1b2_import_smoke.log`
- `docs/logs/stage1b2_pytest.log`
- `docs/logs/stage1b2_train_help.log`
- `docs/logs/stage1b2_validation.log`
- `docs/logs/stage1b2_model_compare.log`
- `Artifacts/Chapter5_Forward/validation_smoke/validation_summary.json`
- `Artifacts/Chapter5_Forward/validation_smoke/query_points.npy`
- `Artifacts/Chapter5_Forward/validation_smoke/reference_I.npy`
- `Artifacts/Chapter5_Forward/validation_smoke/model_I.npy`
- `Artifacts/Chapter5_Forward/validation_smoke/comparison_summary.json`
- `Artifacts/Chapter5_Forward/validation_smoke/model_comparison_status.json`
