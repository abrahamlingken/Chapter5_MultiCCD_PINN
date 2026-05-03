# Stage 1C.C Protocol Hardening Report

## Scope

This round continues from the completed Stage 1C.B restricted observation-layer
expansion and focuses on:

- protocol hardening
- first-pass noise hook activation
- geometry-isolated information study
- artifact and metadata portability checks

It is not a thesis-grade CCD measurement reproduction.

## What Was Hardened

This round added or tightened five protocol elements:

1. `GI_*` preset family
   A new geometry-isolated family was added so information density can change
   without mixing in top/bottom-view coverage changes.
2. explicit `surface_coverage_policy` and `geometry_family`
   These now travel through presets, metadata, summaries, and sweep outputs.
3. first-pass noise hook
   `generate_ccd_synthetic_dataset.py` now writes `I_mea_firstpass.npy` only
   when explicitly enabled.
4. portable metadata paths
   `source_model_artifact`, `ray_table_path`, `i_exa_path`, and
   `i_mea_firstpass_path` now prefer project-relative paths.
5. unified artifact checking
   Stage 1C.B and Stage 1C.C datasets were checked together against their raw
   arrays and summaries.

## How The GI Family Removes The Coverage Confound

Stage 1C.B ladder:

- `FP_LOW_INFO_4CAM_16x16`
- `FP_MID_INFO_8CAM_24x24`
- `FP_HIGH_INFO_12CAM_32x32`

Problem:

- `FP_HIGH_INFO_12CAM_32x32` changes both information density and geometry
  coverage by adding top/bottom views.

Stage 1C.C geometry-isolated ladder:

- `GI_LOW_INFO_4CAM_16x16`
- `GI_MID_INFO_8CAM_24x24`
- `GI_HIGH_INFO_12CAM_32x32`

Protocol rule:

- same equatorial ring family
- same `z = 0.5`
- same radius
- same `FOV = 100 deg`
- only camera count and resolution vary

This does not make the observation sets identical, but it removes the
Stage 1C.B top/bottom-coverage confound and makes the information-density
comparison cleaner.

## First-Pass Noise Hook

Definition:

- `I_exa` = exact first-pass synthetic intensity from the trained forward model
- `I_mea_firstpass` = opt-in perturbed intensity using the lightweight local
  noise model

Enable flags:

- `--allow-firstpass-noise`
- `--noise-level`
- `--noise-seed`

Stored file:

- `I_mea_firstpass.npy`

Metadata fields:

- `whether_noise_was_applied`
- `noise_kind`
- `noise_level`

Boundary statement:

- This is first-pass perturbation only.
- It is not thesis-grade measurement emulation.

## New Artifacts Generated

Geometry-isolated no-noise datasets:

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_MID_INFO_8CAM_24x24/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_HIGH_INFO_12CAM_32x32/`

Each contains:

- `ray_table.npz`
- `I_exa.npy`
- `metadata.json`
- `dataset_summary.json`

Noise trial:

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01/`

Additional file in the noise trial:

- `I_mea_firstpass.npy`

Geometry-isolated sweep:

- `Artifacts/CCD_Synthetic/stage1c_c_sweep/sweep_summary.json`
- `Artifacts/CCD_Synthetic/stage1c_c_sweep/sweep_summary.csv`

## Overshoot And Nonnegativity Audit

### Stage 1C.B mixed-geometry family

- FP low:
  - min `0.1884`
  - max `1.1587`
  - negative count `0`
  - above-1 count `88 / 576`
- FP mid:
  - min `0.1622`
  - max `1.3039`
  - negative count `0`
  - above-1 count `260 / 1504`
- FP high:
  - min `0.0955`
  - max `1.2844`
  - negative count `0`
  - above-1 count `438 / 2240`

### Stage 1C.C geometry-isolated family

- GI low:
  - min `0.2129`
  - max `1.1580`
  - negative count `0`
  - above-1 count `60 / 400`
- GI mid:
  - min `0.1060`
  - max `1.3071`
  - negative count `0`
  - above-1 count `302 / 1792`
- GI high:
  - min `0.1596`
  - max `1.3996`
  - negative count `0`
  - above-1 count `811 / 4272`

Interpretation:

- nonnegativity is controlled in all audited FP and GI datasets
- overshoot above `1` remains real in both families
- the GI family shows that overshoot growth is not only a by-product of adding
  top/bottom views

### Noise Trial Snapshot

Executed trial:

- `GI_LOW_INFO_4CAM_16x16_noise01`
- `noise_kind = multiplicative_gaussian_scaled_by_2.576`
- `noise_level = 0.01`

Observed `I_mea_firstpass` stats:

- min `0.2121`
- max `1.1583`
- mean `0.8033`
- negative count `0`
- above-1 count `60 / 400`

## Unified Artifact Check

The unified artifact check verified:

- Stage 1C.B FP summaries match their saved `I_exa.npy`
- Stage 1C.C GI summaries match their saved `I_exa.npy`
- GI sweep rows match the underlying dataset summaries
- the executed noise trial contains `I_mea_firstpass.npy`
- primary metadata path fields are project-relative

One real protocol note surfaced during checking:

- legacy Stage 1C.B summaries do not carry `geometry_family`
  or `surface_coverage_policy`
- Stage 1C.C now records both explicitly

That difference is documented rather than hidden.

## Why This Is Still Not Thesis-Grade CCD Measurement

- no unpublished effective-direction filtering
- no final camera response model
- no scientifically calibrated measurement chain
- no scattering-production observation datasets
- no inverse route
- normalized mode is still the active restricted execution mode

## Stage Judgment

Judgment:

- **GO for the next restricted higher layer**, meaning a higher-fidelity
  first-pass observation stage or Stage 1D preparation
- **NO-GO for thesis-grade CCD measurement claims**

Why the restricted GO is justified:

- stronger trained forward model is already in use
- Stage 1C.B low/mid/high first-pass datasets are closed
- Stage 1C.C now adds a cleaner GI family
- the first-pass noise hook is no longer only conceptual
- metadata and artifact portability are hardened

Most important remaining gaps before any thesis-grade claim:

1. overshoot above `1` is still unresolved
2. the noise model is still a first-pass perturbation, not a validated
   measurement model
3. no unpublished effective-direction filtering has been reconstructed
4. no inverse or final observation-operator validation has been completed
