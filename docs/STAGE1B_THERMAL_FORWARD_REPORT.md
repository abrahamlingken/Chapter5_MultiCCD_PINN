<!-- New file for: Chapter5_MultiCCD_PINN Stage 1B -->
# Stage 1B Thermal Forward Report

## Scope

This round treats `Chapter5_MultiCCD_PINN/` as **Chapter 5 Stage 1B: single-band
thermal forward physics closure and engineering hardening**.

Out of scope in this round:

- unpublished CCD effective-direction filtering
- RDFIEM / LSQR / optical-field reconstruction inside Chapter 5
- inverse training
- heavy PINN training
- heavy FMC production runs

## Materials Read

### Chapter 5 workspace

- `README.md`
- `docs/FILE_LINEAGE.md`
- `docs/IMPLEMENTATION_NOTES.md`
- `Current/CODE_LINEAGE.md`
- `Current/EquationModels/RadTrans3D_ThermalSingleBand.py`
- `Current/Training/train_3d_thermal_forward.py`
- `Current/Utils/infer_intensity_points.py`
- `Current/Observation/noise_models.py`
- `Current/Observation/ccd_geometry.py`
- `Current/Evaluation/generate_ccd_synthetic_dataset.py`
- `tests/`

### Public Chapter 4 archive

- `Chapter4_Implementation_Archive/README.md`
- `Chapter4_Implementation_Archive/ARCHITECTURE.md`
- `Chapter4_Implementation_Archive/Current/Training/train_3d_multicase.py`
- `Chapter4_Implementation_Archive/Current/EquationModels/RadTrans3D_Complex.py`
- `Chapter4_Implementation_Archive/Current/Evaluation/generate_chapter4_thesis_figures.py`
- `Chapter4_Implementation_Archive/Current/Evaluation/validate_3d_pure_absorption.py`
- `Chapter4_Implementation_Archive/Current/Evaluation/validate_pinn_vs_fmc_fixed.py`

### Thesis materials

- Master thesis: the local `凌肯毕业论文v1.0.pdf` discovered in the parent thesis
  workspace.
- Doctoral thesis: the local `高包海博士论文.pdf` discovered in the parent thesis
  workspace.

Extracted working text copies:

- `docs/logs/stage1b_master_thesis.txt`
- `docs/logs/stage1b_doctoral_thesis.txt`
- Exact discovered source-PDF paths are recorded in
  `docs/logs/stage1b_source_material_check.log`.

## Thesis Constraints Applied In This Round

### 1. Final Chapter 5 query target is directional intensity

From the master thesis observation taxonomy, the finite-view Chapter 5 target is
boundary directional intensity rather than only `G` or `Gb`. The implementation
response in Stage 1B is:

- the active network state remains `I(x, y, z, theta, phi)`
- `Current/Utils/infer_intensity_points.py` is preserved as the unified query
  entry for explicit `(x, y, z, theta, phi)` points
- `compute_incident_radiation(...)` remains only an auxiliary helper and is no
  longer the conceptual end target

### 2. Chapter 4 benchmark source decoupling is not carried forward as Chapter 5 physics

The public Chapter 4 `RadTrans3D_Complex.py` changes the physical source into a
benchmark-style decoupled term. Stage 1B reverses that for Chapter 5 active
runtime by assembling the residual around:

`kappa_lambda * I_b_lambda(T) + scattering`

instead of a benchmark-style `SE(x)` placeholder.

### 3. Thesis-style forward settings are made explicit instead of implicit

From the master thesis text:

- deep Swish network: `10 x 256`
- `50/50` stratified sampling
- `32 x 64` angular discretization

The public Chapter 4 script still instantiates `n_theta=8`, `n_phi=16` by
default. Stage 1B does **not** silently rewrite history. Instead:

- `smoke` is introduced as an engineering validation tier
- `main` is a practical Chapter 5 working tier
- `teacher` is the explicit thesis-leaning tier

## Physics Closure Implemented

### What changed in `RadTrans3D_ThermalSingleBand.py`

Stage 1B keeps the reusable Chapter 4 engineering skeleton:

- discrete-ordinates quadrature
- HG phase function
- vectorized scattering integral scaffolding
- collocation sampling
- boundary sampling
- boundary helper logic

But the thermal source path is now refactored into explicit layers:

- `T_field(x, y, z)`
- `kappa_lambda(x, y, z)`
- `sigma_s_lambda(x, y, z)`
- `blackbody_radiance_lambda(T, wavelength, unit_mode=...)`
- `I_b_lambda(x, y, z) = blackbody_radiance_lambda(T_field(...))`
- `source_term_lambda(x, y, z) = kappa_lambda(...) * I_b_lambda(...)`

### Final `blackbody_radiance_lambda` strategy

- Default mode: `scientific`
- Formula: single-wavelength Planck spectral radiance
- Wavelength input at runtime/config level: nanometers
- Internal physical conversion: meters
- Output units in scientific mode: `W sr^-1 m^-3`

Constants documented in code:

- `c1 = 2 h c^2`
- `c2 = h c / k_B`

Numerical handling:

- temperatures are clamped only for safe denominator evaluation
- non-positive temperatures return zero radiance
- exponential arguments are capped to avoid overflow in the very-low-radiance regime

### Physical mode vs normalized mode

- `scientific` mode returns physical spectral radiance and is the default
- `normalized` mode divides the physical radiance by the radiance at a reference
  temperature and is explicitly labeled as a non-physical engineering/debug mode
- No Stage 1B preset switches active runtime away from the physical mode

### Boundary condition used in Stage 1B

Boundary treatment remains:

- cold / vacuum incoming boundary
- zero inflow target on incoming directions

This is documented as a **Stage 1B first-pass boundary model** only. It is not
claimed to be the final Chapter 5 observation/wall coupling model.

## Training / Config Hardening Implemented

### `smoke/main/teacher` quality layering

`Current/Configs/forward_quality.py` now holds explicit forward-quality presets.

#### smoke

- `4 x 64`, Swish
- `4 x 8` angular grid
- `256` collocation, `192` boundary
- no training by default

#### main

- `10 x 256`, Swish
- `16 x 32` angular grid
- `8192` collocation, `6144` boundary
- capped Adam + L-BFGS budget

#### teacher

- `10 x 256`, Swish
- `32 x 64` angular grid
- `16384` collocation, `12288` boundary
- long-budget Adam + L-BFGS structure

### Seed and artifact fixes

`Current/Training/train_3d_thermal_forward.py` now:

- sets Python / NumPy / Torch seeds before physics sampling and model init
- saves `model_init.pt` for the initial scaffold state
- saves `model_final.pt` only when training actually runs
- always saves `model_state_dict.pt`
- writes `artifact_manifest.json`
- writes `case_config.json`, `physics_config.json`, `quality_summary.json`,
  `training_history.json`, and `training_info.json`

### Downstream compatibility

`Current/Evaluation/generate_ccd_synthetic_dataset.py` now accepts either:

- a direct model file path, or
- a Stage 1B run directory containing `artifact_manifest.json`,
  `model_final.pt`, or `model_init.pt`

This is only a compatibility hardening step. It does not upgrade the script into
full Stage 1C capability.

## Thesis-Style Settings vs Public Code Defaults

| item | thesis-facing constraint used in this round | current public Chapter 4 default / evidence | Stage 1B handling |
| --- | --- | --- | --- |
| network depth/width | `10 x 256`, Swish | public Chapter 4 script exposes deep-network args but still instantiates `n_theta=8`, `n_phi=16` by default | encoded explicitly in `main/teacher` presets |
| sampling | `50/50` stratified sampling | present in thesis text and already reflected in the retained Chapter 4-style sampling scaffold | retained in Stage 1B physics sampler |
| angular quadrature | `32 x 64` | public Chapter 4 training script default is `8 x 16` | exposed explicitly as `teacher`; `main` uses an intermediate engineering tier |
| camera wavelength | `560 nm` | doctoral CCD workflow uses `560 nm` | kept as Chapter 5 preset metadata |
| CCD FOV | `120 deg` | doctoral workflow uses `120 deg` | kept as Chapter 5 preset metadata |
| CCD effective sampling | `40 x 40` | doctoral workflow reports `40 x 40` as the best effective resolution among tested cases | kept as preset metadata only |

## Why Stage 1B Still Cannot Claim Scientifically Final `I_exa`

Stage 1B is **not** the same as a thesis-final forward CCD simulator. The main
missing pieces are:

1. The temperature field is still an engineering placeholder, not a calibrated
   final Chapter 5 field parameterization.
2. The doctoral CCD effective-direction screening geometry has not been
   reconstructed and is not publicly reverse-engineered here.
3. The current Chapter 5 workspace still does not contain the doctoral
   RDFIEM / LSQR reconstruction stack that turns directional-intensity metadata
   into that full workflow.
4. No scientific radiometric calibration chain has been closed from physical
   radiance to camera-system measurement semantics.

## Verification Performed

Logs are recorded under `docs/logs/`.

- Source/material presence:
  `stage1b_source_material_check.log`
- Python syntax:
  `stage1b_py_compile.log`
- Import smoke:
  `stage1b_import_smoke.log`
- Pytest:
  `stage1b_pytest.log`
- CLI help:
  `stage1b_train_help.log`
- Dry-run:
  `stage1b_dry_run.log`
- Tiny execute-training smoke:
  `stage1b_execute_training_smoke.log`

Observed results in this round:

- `py_compile`: passed on `42` Python files
- import smoke: passed
- `pytest -q tests`: `8 passed`
- `python Current/Training/train_3d_thermal_forward.py --help`: passed
- dry-run command:
  `python Current/Training/train_3d_thermal_forward.py --case TH_A_PureAbsorption --quality smoke`
  passed when routed to a local results root
- tiny execute-training smoke:
  `--execute-training --adam-iters 1 --lbfgs-max-iter 1`
  passed safely on the smoke preset

## Can This Enter Stage 1C?

**Partially yes.** Stage 1B now provides a physically clearer forward residual,
explicit quality tiers, stable artifact naming, and a direct intensity-query
entry, which are the right prerequisites for Stage 1C.

But it is **not yet enough** to claim full Stage 1C completion. The next
critical items are:

1. Finalize a Chapter 5 temperature-field parameterization and radiometric scale
   convention for scientifically meaningful forward outputs.
2. Define the Stage 1C CCD observation operator without inventing unpublished
   effective-direction filtering details.
3. Decide how the future dataset generator will distinguish physical `I_exa`
   from engineering/debug outputs in metadata and filenames.
4. Add a dedicated forward validation target that checks directional intensities
   at boundary query points rather than only import/CLI/residual finiteness.
