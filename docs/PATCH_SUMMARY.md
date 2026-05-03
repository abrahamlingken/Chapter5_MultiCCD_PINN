# Patch Summary

Audit date: 2026-04-23

## Code Changes

- `Current/Training/train_3d_thermal_forward.py`
  - Replaced short-form sibling imports with `Current.*` package imports.
  - Kept only a project-root fallback for direct script execution.
  - Reason: remove duplicate-module risk and make active runtime authority explicit.

- `Current/Evaluation/generate_ccd_synthetic_dataset.py`
  - Replaced short-form sibling imports with `Current.*` package imports.
  - Kept only a project-root fallback for direct script execution.
  - Reason: same active import-chain cleanup as above.

- `Current/Evaluation/validate_thermal_forward_smoke.py`
  - Replaced short-form sibling imports with `Current.*` package imports.
  - Kept only a project-root fallback for direct script execution.
  - Reason: same active import-chain cleanup as above.

- `Current/EquationModels/RadTrans3D_Complex.py`
  - Added a new local compatibility shim that re-exports
    `_baseline_RadTrans3D_Complex.py`.
  - Reason: retained Chapter 4-style imports expected the old module name
    `EquationModels.RadTrans3D_Complex`.

- `Current/EquationModels/__init__.py`
  - Exported both `RadTrans3D_Physics` and
    `RadTrans3D_ThermalSingleBandPhysics`.
  - Reason: keep package exports aligned with the new compatibility shim and the
    active Chapter 5 physics module.

- `tests/test_imports.py`
  - Expanded import smoke coverage to include:
    - `Current.EquationModels.RadTrans3D_Complex`
    - `Current.EquationModels._baseline_RadTrans3D_Complex`
    - `Current.Training._baseline_train_3d_multicase`
    - `Current.Evaluation.reference_generate_chapter4_thesis_figures`
    - `Current.Evaluation.reference_validate_3d_pure_absorption`
    - `Current.Evaluation.reference_validate_pinn_vs_fmc_fixed`
  - Reason: verify both the active Chapter 5 import chain and retained
    baseline/reference compatibility paths.

## Documentation Changes

- `README.md`
  - Added audit-status summary, runtime-authority statement, and compatibility-layer boundaries.

- `Current/README.md`
  - Clarified that active Chapter 5 code should import through `Current.*`.
  - Explicitly separated public runtime authority from compatibility-only layers.

- `Current/CODE_LINEAGE.md`
  - Documented runtime roles for active files, baseline/reference files, and compatibility-only files.

- `docs/FILE_LINEAGE.md`
  - Reconciled the file inventory with the actual filesystem.
  - Added `project tree.txt`, the new compatibility shim, audit reports, and audit logs.
  - Added verification labels to reduce ambiguity.

- `docs/IMPLEMENTATION_NOTES.md`
  - Appended a dedicated import and lineage audit summary block.

- `docs/IMPORT_AUDIT_REPORT.md`
  - Added structured import-audit findings and repair notes.

- `docs/LINEAGE_AUDIT_REPORT.md`
  - Added structured lineage-audit table with verification status and actions.

## Audit Artifacts

- `docs/logs/file_existence_check.log`
  - Saved file-existence checks for required Chapter 5 files and claimed Chapter 4 source files.

- `docs/logs/import_smoke.log`
  - Saved module import smoke results.

- `docs/logs/py_compile.log`
  - Saved `py_compile` results for all Python files under Chapter 5.

- `docs/logs/pytest_smoke.log`
  - Saved lightweight `pytest` results.
