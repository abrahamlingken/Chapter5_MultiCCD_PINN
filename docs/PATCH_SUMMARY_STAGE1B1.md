<!-- New file for: Chapter5_MultiCCD_PINN Stage 1B.1 -->
# Patch Summary Stage 1B.1

## Substantive Code Changes

- `Current/Configs/forward_quality.py`
  Reworked the preset structure so `smoke/main/teacher` explicitly carry
  optimizer settings, radiance mode, and residual-weighting policy.

- `Current/Configs/thermal_cases.py`
  Clarified that `TH_A_PureAbsorption` is the default directional reference
  anchor for Stage 1B.1.

- `Current/EquationModels/RadTrans3D_ThermalSingleBand.py`
  Kept the single-band Planck-law thermal physics, but made radiance/source/
  residual scale control explicit and metadata-friendly.

- `Current/Training/train_3d_thermal_forward.py`
  Rebuilt the training entry so it now supports:
  - explicit preset loading
  - early seeding
  - staged `lambda_rte`
  - residual chunking / gradient accumulation
  - dry-run vs execute-training semantics
  - clean artifact sidecars and manifests

- `Current/Utils/infer_intensity_points.py`
  Tightened the public-query documentation and kept the shape/order contract
  explicit for future Stage 1C CCD queries.

- `Current/Evaluation/generate_ccd_synthetic_dataset.py`
  Added Stage 1B/1B.1 run-directory sidecar compatibility so future CCD work can
  consume the new metadata/checkpoint layout without a naming mismatch.

- `Current/Evaluation/validate_directional_pure_absorption_reference.py`
  New Stage 1B.1 directional validation entry for the unit-cube pure-absorption
  closed-form target.

## Test Changes

- `tests/test_thermal_physics_smoke.py`
  Added scientific/normalized mode callability and explicit preset-weighting
  checks.

- `tests/test_directional_reference.py`
  Added backward path-length and closed-form directional reference tests.

- `tests/test_training_cli_smoke.py`
  Tightened dry-run artifact assertions and run-mode checks.

- `tests/test_imports.py`
  Added the new directional validation module to import smoke coverage.

## Documentation Changes

- `README.md`
  Updated project status from Stage 1B to Stage 1B.1.

- `docs/IMPLEMENTATION_NOTES.md`
  Added Stage 1B.1 notes for residual weighting, preset mapping, and directional
  validation.

- `docs/FILE_LINEAGE.md`
  Added Stage 1B.1 reports, logs, validation artifacts, and the new validation
  script/tests.

- `Current/CODE_LINEAGE.md`
  Updated runtime-role and lineage notes for Stage 1B.1.

- `docs/STAGE1B1_LOSS_SCALING_AND_FORWARD_VALIDATION_REPORT.md`
  New round report.

## Evidence Generated

- `docs/logs/stage1b1_pycompile.log`
- `docs/logs/stage1b1_import_smoke.log`
- `docs/logs/stage1b1_pytest.log`
- `docs/logs/stage1b1_train_help.log`
- `docs/logs/stage1b1_dry_run.log`
- `Artifacts/Chapter5_Forward/validation_smoke/validation_summary.json`
- `Artifacts/Chapter5_Forward/validation_smoke/query_points.npy`
- `Artifacts/Chapter5_Forward/validation_smoke/reference_I.npy`
