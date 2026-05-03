<!-- New file for: Chapter5_MultiCCD_PINN Stage 1B.1 -->
# Stage 1B.1 Loss Scaling And Forward Validation Report

## Scope

This round was limited to **Stage 1B.1**:

- tighten the numerical training semantics of the single-band thermal forward model
- restore explicit residual weighting / scale control inspired by Chapter 4
- make `smoke/main/teacher` and `scientific/normalized` relationships explicit
- establish a lightweight directional-intensity validation target for
  `I(x,y,z,theta,phi)`
- keep the training entry, intensity query helper, and future CCD dataset entry
  semantically compatible

This round did **not** attempt:

- unpublished CCD effective-direction filtering
- RDFIEM / LSQR / light-field modeling
- inverse
- heavy training or heavy FMC
- any claim of thesis-final `I_exa` / `I_mea`

## Files Changed In This Round

Code changes:

- `Current/Configs/forward_quality.py`
- `Current/Configs/thermal_cases.py`
- `Current/EquationModels/RadTrans3D_ThermalSingleBand.py`
- `Current/Training/train_3d_thermal_forward.py`
- `Current/Utils/infer_intensity_points.py`
- `Current/Evaluation/generate_ccd_synthetic_dataset.py`
- `Current/Evaluation/validate_directional_pure_absorption_reference.py`
- `tests/test_imports.py`
- `tests/test_thermal_physics_smoke.py`
- `tests/test_directional_reference.py`
- `tests/test_training_cli_smoke.py`

Documentation changes:

- `README.md`
- `docs/FILE_LINEAGE.md`
- `docs/IMPLEMENTATION_NOTES.md`
- `Current/CODE_LINEAGE.md`
- `docs/PATCH_SUMMARY_STAGE1B1.md`
- this report

## Why Residual Weighting / Scale Control Had To Return

Chapter 4 training stability did not come from a bare
`L_total = L_bc + L_rte`. It relied on a combination of:

- boundary-first stabilization
- staged optimization (`Adam -> L-BFGS`)
- explicit residual weighting
- residual chunking / gradient accumulation
- deep Swish networks and structured sampling

Stage 1B had already closed the thermal physics form, but Stage 1B.1 still
needed to recover that numerical discipline. Without it, the thermal residual in
scientific radiance units is easy to make technically “correct” yet awkward to
optimize.

## Final Scientific vs Normalized Relationship

`scientific`

- keeps the Planck-law single-band radiance in physical SI spectral-radiance
  units `W sr^-1 m^-3`
- is the thesis-facing mode for `main` and `teacher`
- still uses explicit reference-source residual scaling in training so the
  optimizer does not work on raw visible-band magnitudes directly

`normalized`

- divides radiance by a reference blackbody radiance
- is explicitly a debug/engineering mode, not a final measurement unit
- is the default mode for `smoke` because it makes local/CI checks numerically
  lighter and clearer

The PDE zero set is not changed by the residual scaling used here. Scaling is
applied as a positive divisor to the full residual and changes optimization
magnitude, not the physical solution definition.

## Final Preset Mapping

| preset | radiance_mode | scale-control intent | status |
| --- | --- | --- | --- |
| `smoke` | `normalized` | implicit dimensionless residual scale + reduced `lambda_rte` | local/CI engineering check |
| `main` | `scientific` | `reference_source` residual scaling + staged `lambda_rte` | practical Chapter 5 working preset |
| `teacher` | `scientific` | `reference_source` residual scaling + thesis-facing angular/sampling budget | closest Stage 1B.1 preset to thesis-style Chapter 4 forward settings |

The thesis-facing network/angle targets are no longer hidden inside code:

- deep `Swish`
- `10 x 256` for `main/teacher`
- `32 x 64` only for `teacher`

The public Chapter 4 script still exposes `n_theta=8`, `n_phi=16` defaults, and
this round does **not** pretend that those public defaults were identical to the
thesis-final settings.

## Directional Validation Target

New validation problem:

- domain: unit cube `[0,1]^3`
- medium: constant `kappa_lambda`
- scattering: `sigma_s = 0`
- temperature: constant `T`
- incoming boundary: zero (`cold/vacuum` first pass)

For a query point `r` and direction `s`, let `ell(r,s)` be the backward path
length to the upstream boundary along `-s`. The Stage 1B.1 reference is:

`I_lambda(r,s) = I_b,lambda(T) * (1 - exp(-kappa_lambda * ell(r,s)))`

This target is important because it validates the Chapter 5 observable directly
in terms of `I(x,y,z,theta,phi)`, not `G`.

## What Ran In This Round

Executed and logged:

- `py_compile` on the modified Stage 1B.1 Python files
- import smoke for the target Stage 1B.1 modules
- `pytest -q tests`
- `python Current/Training/train_3d_thermal_forward.py --help`
- `python Current/Training/train_3d_thermal_forward.py --case TH_A_PureAbsorption --quality smoke --dry-run`
- `python Current/Evaluation/validate_directional_pure_absorption_reference.py`

Observed results:

- `py_compile`: passed
- import smoke: passed
- `pytest -q tests`: `13 passed`
- training CLI help: passed
- smoke dry-run: passed
- directional reference generation: passed

Not run in this round:

- heavy training
- heavy FMC
- thesis-grade CCD synthetic dataset generation
- model-vs-reference directional error study on a meaningfully trained model

## Why This Still Does Not Mean “Chapter 5 I_exa / I_mea Is Done”

- The current temperature field is still an engineering placeholder, not a
  thesis-final temperature-field parameterization.
- The boundary model is still first-pass `cold/vacuum inflow`, not the final
  Chapter 5 observation/wall coupling.
- The new validation target is a constant-medium pure-absorption reference, not
  the full multi-CCD measurement operator.
- `generate_ccd_synthetic_dataset.py` is only being kept interface-compatible.
  It is not yet a claim of thesis-grade CCD synthetic data fidelity.
- No unpublished doctoral effective-direction screening details were invented or
  reverse-engineered here.

## Remaining Gaps Before Stage 1C

- define the Stage 1C observation-operator contract around CCD query points and
  metadata without inventing unpublished screening logic
- connect a better Chapter 5 temperature-field parameterization to the thermal
  forward core
- add post-training directional query-vs-reference evaluation once a small but
  meaningful trained model is available
- formalize the difference between debug/normalized outputs and future
  scientific `I_exa` / noisy `I_mea` artifacts
