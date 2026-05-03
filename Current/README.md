<!-- New file for: Chapter5_MultiCCD_PINN scaffold -->
# Current Directory Guide

`Current/` contains the code that should remain self-contained inside the
Chapter 5 workspace.

## Import Authority

- Active Chapter 5 code should import through `Current.*`.
- `Current/Models/ModelClassTorch2.py` is the public runtime authority for model
  imports inside Chapter 5.
- `Archive_Compat_Code/ModelClassTorch2.py` is the verified compatibility
  implementation behind that shim. Keep it for legacy pickle loading and
  baseline/reference support, not as the preferred direct import target for
  active code.
- `Current/EquationModels/RadTrans3D_Complex.py` is a local compatibility shim.
  It re-exports `_baseline_RadTrans3D_Complex.py` so retained Chapter 4-style
  imports continue to work inside the Chapter 5 project.

## Directory Roles

- `Configs/`
  - Chapter 5 thermal-case and camera-preset definitions.
- `Models/`
  - Public model shim plus package exports.
- `EquationModels/`
  - Verified Chapter 4 baseline physics copy, Chapter 5 thermal working file,
    and the local compatibility shim for the legacy baseline module name.
- `Training/`
  - Retained baseline training entry plus the active Chapter 5 thermal-forward
    training scaffold.
- `Observation/`
  - CCD geometry, ray generation, and measurement-noise helpers.
- `Utils/`
  - Project-local path helpers, shared I/O helpers, and explicit intensity-point
    inference utilities.
- `Evaluation/`
  - Retained Chapter 4 reference scripts plus Chapter 5 synthetic-dataset and
    smoke-validation entry points.
- `Solvers/MC/`
  - Verified copied Monte Carlo reference solvers retained from Chapter 4.
