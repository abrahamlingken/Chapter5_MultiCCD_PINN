# Import Audit Report

Audit date: 2026-04-23  
Scope: `Chapter5_MultiCCD_PINN/` only. `Chapter4_Implementation_Archive/` was
read-only throughout this round.

## Check Summary

- Required package init files present:
  - `Current/__init__.py`
  - `Current/Configs/__init__.py`
  - `Current/Models/__init__.py`
  - `Current/EquationModels/__init__.py`
  - `Current/Training/__init__.py`
  - `Current/Observation/__init__.py`
  - `Current/Utils/__init__.py`
  - `Current/Evaluation/__init__.py`
  - `Current/Solvers/__init__.py`
  - `Current/Solvers/MC/__init__.py`
- File existence check log: `docs/logs/file_existence_check.log`
- Python syntax smoke log: `docs/logs/py_compile.log`
- Import smoke log: `docs/logs/import_smoke.log`
- Pytest smoke log: `docs/logs/pytest_smoke.log`

## Confirmed Issues

1. Active Chapter 5 modules used short-form sibling imports plus runtime
   `sys.path` edits.
   - Files:
     - `Current/Training/train_3d_thermal_forward.py`
     - `Current/Evaluation/generate_ccd_synthetic_dataset.py`
     - `Current/Evaluation/validate_thermal_forward_smoke.py`
   - Risk:
     - Imports succeeded, but the code could load duplicate module namespaces
       such as `Models.ModelClassTorch2` and `Current.Models.ModelClassTorch2`,
       which weakened runtime authority and made the import chain less explicit.

2. Retained reference scripts expected the legacy module name
   `EquationModels.RadTrans3D_Complex`, but Chapter 5 only stored the verified
   baseline copy as `_baseline_RadTrans3D_Complex.py`.
   - Files:
     - `Current/Evaluation/reference_generate_chapter4_thesis_figures.py`
     - `Current/Evaluation/reference_validate_3d_pure_absorption.py`
     - `Current/Training/_baseline_train_3d_multicase.py` at function-level import
   - Before repair:
     - Package import smoke failed for the first two files with
       `ModuleNotFoundError: No module named 'EquationModels.RadTrans3D_Complex'`.

3. Runtime authority was not documented sharply enough.
   - `Current/Models/ModelClassTorch2.py` and
     `Archive_Compat_Code/ModelClassTorch2.py` were both present, but the docs
     did not clearly state which one active Chapter 5 code should import.

4. Lineage inventory and filesystem were not fully aligned.
   - `project tree.txt` existed in the workspace but was missing from
     `docs/FILE_LINEAGE.md`.

## Auto-Fixed Issues

1. Active Chapter 5 code now prefers `Current.*` imports.
   - Updated:
     - `Current/Training/train_3d_thermal_forward.py`
     - `Current/Evaluation/generate_ccd_synthetic_dataset.py`
     - `Current/Evaluation/validate_thermal_forward_smoke.py`
   - Repair strategy:
     - Prefer `Current.*` package imports.
     - Retain only a project-root fallback when a file is executed directly as a
       script.

2. Added a local compatibility shim for the legacy baseline module name.
   - Added:
     - `Current/EquationModels/RadTrans3D_Complex.py`
   - Purpose:
     - Re-export the verified baseline copy in
       `Current/EquationModels/_baseline_RadTrans3D_Complex.py`.
     - Keep retained Chapter 4-style imports self-contained inside Chapter 5.

3. Strengthened import-smoke coverage.
   - Updated:
     - `tests/test_imports.py`
   - Added smoke coverage for:
     - baseline equation-model import
     - local compatibility shim import
     - retained reference scripts
     - retained baseline training module import

4. Clarified runtime authority and compatibility boundaries in project docs.
   - Updated:
     - `README.md`
     - `Current/README.md`
     - `Current/CODE_LINEAGE.md`
     - `docs/FILE_LINEAGE.md`
     - `docs/IMPLEMENTATION_NOTES.md`

## Marked But Not Fixed

1. `_baseline_train_3d_multicase.py` and `Current/Evaluation/reference_*` still
   retain source-style `sys.path` manipulation and short-form imports by design.
   - Reason:
     - They are retained baseline/reference files kept close to the Chapter 4
       archive behavior.
   - Status:
     - Marked as baseline/reference, not preferred active runtime authority.

2. `Archive_Compat_Code/` remains necessary.
   - Reason:
     - It is required for legacy `model.pkl` compatibility and for retained
       baseline/reference scripts.
   - Status:
     - Verified copied compatibility support layer, not a preferred direct
       import target for active Chapter 5 code.

3. Physics completeness remains out of scope.
   - `RadTrans3D_ThermalSingleBand.py` is still a Chapter 5 working scaffold.
   - Exact CCD effective-direction filtering logic remains unpublished and was
     not reconstructed in this round.

## Key Conclusions

- Active runtime authority file for `ModelClassTorch2`:
  - `Current/Models/ModelClassTorch2.py`
- Status of `Archive_Compat_Code`:
  - verified copied compatibility layer from the current public Chapter 4 archive
  - support layer only, not the preferred direct active-runtime import target
- Old `Current/Core` dependency remains?
  - No active `Current/Core` dependency remains.
  - Legacy-compatible short-form imports remain only inside retained
    baseline/reference files and now resolve internally via local shims.

## Smoke Results

- `py_compile`: passed
- Target import smoke: passed
- Reference/baseline compatibility import smoke: passed
- `pytest -q tests --basetemp .pytest_tmp`: passed with `4 passed`
