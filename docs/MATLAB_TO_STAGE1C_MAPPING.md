# MATLAB To Stage 1C Mapping

## What Gets Borrowed

The MATLAB package contributes mainly four ideas:

1. organize measurements as a large collection of row-like observation records
2. treat synthetic measurements as explicit forward artifacts
3. study information density through saved summary outputs
4. treat noise sensitivity as a separate protocol layer rather than mixing it
   silently into the exact forward dataset

## What Does Not Get Borrowed

- the 2D graybody pseudo-inverse solver as the Chapter 5 main route
- the regularization routines as the Chapter 5 forward/observation core
- any claim that the MATLAB package is the doctoral thesis Chapter 6 final 3D
  multi-CCD production implementation

## File Mapping

| MATLAB item | Stage 1C concept borrowed | Stage 1C.C emphasis | Python target in Chapter 5 | why this mapping is valid | what is explicitly not borrowed |
| --- | --- | --- | --- | --- | --- |
| `RD.m` | one observation setting produces many response rows | one measurement ray = one row-like observation record | `Current/Observation/ccd_geometry.py` | Restricted Stage 1C.C likewise treats one camera/pixel hit as one observation row carrying `(r_b, s)` metadata | reverse Monte Carlo response evaluation |
| `RDFs.m` | batch assembly of many positions and many directions into one global measurement object | separate mixed-geometry and geometry-isolated ladder studies | `Current/Configs/camera_presets.py`, `Current/Observation/ccd_geometry.py`, `Current/Utils/io_formats.py` | We now keep both the original FP ladder and the new GI ladder as row-major dataset families | explicit doctoral-style full RDF matrix construction |
| `reconstruction.m` | synthetic forward measurements are generated before inverse work | emit `I_exa` first and only opt-in `I_mea_firstpass` second | `Current/Evaluation/generate_ccd_synthetic_dataset.py` | The script explicitly generates `I_exa.npy` and only writes `I_mea_firstpass.npy` when noise is enabled | `pinv(a)*b` inverse reconstruction |
| `mean_max.m` | observation richness / noise level should be summarized as reusable artifacts | geometry-isolated sweep plus optional first-pass noise trial | `Current/Evaluation/stage1c_geometry_isolated_sweep.py` | Stage 1C.C now writes dedicated sweep summaries and keeps noise as an explicit protocol variable | immediate thesis-grade sensitivity conclusions |
| `regular.m` | abnormal inverse outputs may need post-processing in an inverse workflow | kept outside the active route | `docs/MATLAB_PACKAGE_FILE_INVENTORY.md` | Useful to understand the MATLAB package's inverse cleanup step | any use as the current forward or observation-layer method |
| `regularization.m` | 3D inverse cleanup was also considered in the MATLAB lineage | kept outside the active route | `docs/MATLAB_PACKAGE_FILE_INVENTORY.md` | Useful context that the package explored volumetric regularization ideas | promoting it into the current forward/observation path |
| `figures.m` | compare information-density settings via summary curves | future protocol-hardening plots for FP vs GI vs noise | `docs/STAGE1C_C_PROTOCOL_HARDENING_REPORT.md` and future Stage 1D figure code | Chapter 5 can adopt the same reporting logic with different artifacts | copying the exact MATLAB plot set as if it were the Chapter 5 figure pipeline |
| `RDFs_*.mat` | saved matrix-like observation artifacts for multiple information levels | motivation for both FP_* and GI_* families | `FP_*` presets and `GI_*` presets | The preset families are explicitly information-density ladders | pretending the preset names are exact doctoral parameter replicas |
| `result_*.mat` | compact summary artifacts for noise / information studies | compact FP/GI summary outputs plus sweep summaries | `dataset_summary.json`, `Artifacts/CCD_Synthetic/stage1c_b_sweep/*`, `Artifacts/CCD_Synthetic/stage1c_c_sweep/*` | Stage 1C.B and 1C.C both save small summary artifacts alongside raw synthetic data | treating MATLAB error values as Chapter 5 validation targets |

## Key File Notes

### `RD.m`

- MATLAB role:
  one detector position and one direction family produce a response block
- Stage 1C.C mapping:
  one camera plus many pixels produce a batch of observation rows
- direct Python target:
  `Current/Observation/ccd_geometry.py`

### `RDFs.m`

- MATLAB role:
  loop over many detector positions and detector directions to assemble one big
  response object `rd`
- Stage 1C.C mapping:
  keep one Stage 1C.B ladder where geometry and information can co-vary, and
  add a second GI family where the surface-coverage policy is fixed
- direct Python targets:
  `Current/Configs/camera_presets.py`
  `Current/Observation/ccd_geometry.py`
  `Current/Utils/io_formats.py`

### `reconstruction.m`

- MATLAB role:
  synthesize measurements `b`, add noise, solve inverse problem, summarize error
- Stage 1C.C mapping:
  keep only the synthetic-measurement side plus an explicit first-pass noise
  hook
- direct Python target:
  `Current/Evaluation/generate_ccd_synthetic_dataset.py`

### `mean_max.m` And `result_*.mat`

- MATLAB role:
  evaluate error trends versus observation richness and noise
- Stage 1C.C mapping:
  define a geometry-isolated sweep and keep the noise trial separate from the
  baseline `I_exa` datasets
- direct Python target:
  `Current/Evaluation/stage1c_geometry_isolated_sweep.py`

### `regular.m` And `regularization.m`

- MATLAB role:
  repair inverse results with neighborhood-weighted regularization
- Stage 1C.C mapping:
  none in the active forward/observation path
- reason:
  restricted Stage 1C.C remains forward-only and should not quietly import an
  inverse regularization method as if it were observation logic

### `figures.m`

- MATLAB role:
  plot how error changes with measurement density
- Stage 1C.C mapping:
  future reporting pattern, not current physics logic

## Bottom Line

The MATLAB package is still most useful here as a design reference for how to
organize measurements, separate exact from perturbed synthetic data, and study
information density under controlled protocols. That is exactly how restricted
Stage 1C.C uses it.
