# Implementation Notes

## Working Principles

- `Chapter4_Implementation_Archive/` remains read-only and is used only as a
  verifiable public baseline archive.
- The Chapter 4 baseline is preserved under explicit baseline/reference names
  before any Chapter 5 derivation work.
- Active Chapter 5 code resolves inside the Chapter 5 workspace and does not
  depend on the parent workspace layout.
- The Chapter 5 target observable is directional boundary intensity at finite
  positions and finite directions, not only angle-integrated radiation.
- Stage 1C.C hardens the observation protocol on top of the validated forward
  operator. It does not claim final CCD measurement fidelity or inverse
  completeness.

## Active Runtime Layer

- `Current/EquationModels/RadTrans3D_ThermalSingleBand.py`
  single-band thermal forward physics
- `Current/Training/train_3d_thermal_forward.py`
  active forward training scaffold
- `Current/Configs/forward_quality.py`
  preset / scaling authority
- `Current/Utils/infer_intensity_points.py`
  single public directional query entry
- `Current/Observation/ccd_geometry.py`
  first-pass observation-row builder
- `Current/Evaluation/generate_ccd_synthetic_dataset.py`
  restricted first-pass `I_exa` / `I_mea_firstpass` dataset authority
- `Current/Evaluation/stage1c_firstpass_information_sweep.py`
  Stage 1C.B mixed-geometry sweep scaffold
- `Current/Evaluation/stage1c_geometry_isolated_sweep.py`
  Stage 1C.C geometry-isolated sweep scaffold

## Stage 1B And Stage 1B.x Baseline

- The Chapter 4 benchmark source-term scaffold was redirected to the Chapter 5
  single-band thermal form `kappa_lambda * I_b_lambda(T)`.
- `blackbody_radiance_lambda(...)` uses Planck-law single-wavelength radiance.
- `source_term_lambda(...)` and `compute_res_thermal(...)` are active.
- Explicit `smoke/main/teacher` presets and scientific vs normalized behavior
  were introduced.
- Live loss scaling is controlled only by:
  - `lambda_bc`
  - `lambda_rte_adam`
  - `lambda_rte_lbfgs`
  - `radiance_scale_mode`
  - `source_scale_mode`
  - `residual_scale_mode`
- Directional pure-absorption reference validation and stronger-than-smoke
  trained comparison were completed before Stage 1C started.

## Stage 1C Observation Design

- The MATLAB package is used as a design reference for measurement-major
  organization, not as a drop-in solver.
- The active observation unit is:
  one accepted measurement ray = one row in the observation set.
- The stored direction is the outgoing boundary-to-camera direction so rows
  align with `I_obs(r_b, s)` and positive outward alignment.
- The current observation contract is matrix-inspired:
  future inverse tooling can consume row-wise observation records without
  forcing the project to build a full explicit RDF / A matrix now.

## Preset Families

Stage 1C.B mixed-geometry family:

- `FP_LOW_INFO_4CAM_16x16`
- `FP_MID_INFO_8CAM_24x24`
- `FP_HIGH_INFO_12CAM_32x32`

Interpretation:

- information density and geometry coverage can both change across tiers
- `FP_HIGH_INFO_12CAM_32x32` adds top/bottom coverage beyond the equatorial
  ring

Stage 1C.C geometry-isolated family:

- `GI_LOW_INFO_4CAM_16x16`
- `GI_MID_INFO_8CAM_24x24`
- `GI_HIGH_INFO_12CAM_32x32`

Interpretation:

- surface coverage policy is fixed to an equatorial ring side-coverage family
- FOV stays fixed at `100 deg`
- information density changes only through camera count and pixel resolution

## Stage 1C.C Dataset Status

The restricted Stage 1C path supports:

- case: `TH_A_PureAbsorption`
- medium: pure absorption only
- radiance mode: normalized
- outputs:
  - `ray_table.npz`
  - `I_exa.npy`
  - `metadata.json`
  - `dataset_summary.json`
- optional explicit noise hook:
  - `I_mea_firstpass.npy`

The official Stage 1C.C no-noise run generated:

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_MID_INFO_8CAM_24x24/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_HIGH_INFO_12CAM_32x32/`

Optional executed noise trial:

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01/`

All Stage 1C.B and Stage 1C.C datasets used:

- `Results/Chapter5_Forward_SlightlyStronger/TH_A/smoke/model_state_dict.pt`

Primary metadata fields now prefer project-relative paths:

- `source_model_artifact`
- `source_model_run_dir`
- `ray_table_path`
- `i_exa_path`
- `i_mea_firstpass_path` when present

An absolute local path is retained only as an optional reviewer-facing field:

- `source_model_artifact_local_abs`

## Stage 1C.C Overshoot And Nonnegativity Snapshot

Stage 1C.B mixed-geometry snapshot:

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

Stage 1C.C geometry-isolated snapshot:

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

- nonnegativity is currently good in the restricted Stage 1C.B and 1C.C runs
- normalized-mode overshoot above `1` is still present
- the GI family now shows that overshoot growth is not just a top/bottom-view
  artifact; it remains visible even under fixed equatorial coverage

## First-Pass Noise Hook

The first-pass noise hook is implemented and explicit opt-in through:

- `--allow-firstpass-noise`
- `--noise-level`
- `--noise-seed`

Output name:

- `I_mea_firstpass.npy`

Protocol boundary:

- `I_exa` remains the exact first-pass forward synthetic intensity
- `I_mea_firstpass` is only a first-pass perturbation
- it is not thesis-grade measurement emulation

Executed Stage 1C.C trial:

- `GI_LOW_INFO_4CAM_16x16_noise01`
- `noise_level = 0.01`

## Stage 1D.C Noise-Source Sensitivity

Stage 1D.C keeps the same measurement-major observation contract but asks a
more specific review question:

- what changes if `I_mea_firstpass` is generated from the raw normalized source
  instead of the contracted source?

The official Stage 1D.C comparison directories are:

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01_from_contracted/`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01_from_raw/`

Protocol details:

- both directories reuse the same preset, ray table, source model, contract
  mode, noise level, and noise seed
- the intended changing factor is
  `source_intensity_array_for_noise`
- the active dataset array may remain `contracted` while the perturbation
  source is switched to `raw` for review-facing sensitivity checks

The current reviewer-facing default recommendation is:

- prefer `contracted` as the first-pass noise source role

Reason:

- it materially lowers post-noise `> 1` excursions
- it does so without a larger norm-level perturbation cost than the raw-source
  branch in the current GI low setting

## Stage 1D.C Bridge Guardrails

The bridge pilot remains:

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_BRIDGE_PILOT_2CAM_8x8_scientific/`

Stage 1D.C does not promote it to scientific production. Instead it adds a
guardrail summary with:

- `bridge_active_scale_ratio_mean`
- `bridge_active_scale_ratio_max`
- `bridge_active_extreme_amplification_present`
- explicit raw / normalized-source / active bridge rows

Current interpretation:

- the bridge chain is runnable
- the amplification remains extreme
- the pilot is still a risk probe rather than a stable scientific-mode data
  path

## Stage 1D.C Verification Snapshot

- `docs/logs/stage1d_c_pycompile.log`
- `docs/logs/stage1d_c_import_smoke.log`
- `docs/logs/stage1d_c_pytest.log`
- `docs/logs/stage1d_c_noise_source.log`
- `docs/logs/stage1d_c_bridge_guardrail.log`

## Stage 2A Independent Forward Reference

Stage 2A adds an independent forward-reference branch whose job is not to
replace the Chapter 5 PINN, but to benchmark it on the exact same observation
rows.

Current Stage 2A scope:

- pure absorption only
- known constant `kappa`
- `sigma_s = 0`
- same measurement-major `ray_table`
- same GI preset geometry
- same stronger-trained source model on the PINN side
- independent reference that does not call the PINN inference path

Implemented components:

- `Current/Configs/reference_benchmarks.py`
- `Current/Utils/path_length_geometry.py`
- `Current/Solvers/Reference/pure_absorption_reference.py`
- `Current/Evaluation/generate_forward_reference_dataset.py`
- `Current/Evaluation/compare_pinn_vs_reference.py`

## Stage 2A Reference Assumptions

The current independent reference uses the constant-medium pure-absorption
characteristic solution in the unit cube:

- domain: `[0, 1]^3`
- medium: constant `kappa`
- scattering: none
- temperature: uniform case default
- inflow boundary: cold / vacuum

So for Stage 2A the reference is a forward benchmark for the restricted
`TH_A_PureAbsorption` regime only. It is not a general replacement for future
scattering or thesis-grade measurement modeling.

## Stage 2A Comparison Boundary

Stage 2A separates two questions on purpose:

- forward-model accuracy:
  `I_exa_raw vs I_ref`
- current working-dataset behavior:
  `I_exa(active) vs I_ref`

This distinction matters because bounded protocol handling can improve the
working export behavior without proving that the underlying raw PINN forward
prediction is already exact.

## Stage 2A Snapshot

For `GI_LOW_INFO_4CAM_16x16`:

- raw vs ref:
  - `mean_abs_diff = 0.1598016573293691`
  - `relative_l2 = 0.2698705946452684`
  - `count_above_1 = 60`
- active vs ref:
  - `mean_abs_diff = 0.14862315548496297`
  - `relative_l2 = 0.2536837964052065`
  - `count_above_1 = 0`

For `GI_MID_INFO_8CAM_24x24`:

- raw vs ref:
  - `mean_abs_diff = 0.19722811877365615`
  - `relative_l2 = 0.3602268261017712`
  - `count_above_1 = 302`
- active vs ref:
  - `mean_abs_diff = 0.17906165368759197`
  - `relative_l2 = 0.33734933017507485`
  - `count_above_1 = 0`

Reading:

- the contracted active export improves bounded behavior and is slightly closer
  to the independent reference than the raw export in both tested GI presets
- but the raw forward mismatch is still material, so the current datasets
  should remain first-pass only
- `docs/logs/stage1d_c_review_summary.log`
- `docs/logs/stage1d_c_artifact_check.log`

Observed outcome:

- modified-file `py_compile`: passed
- import smoke: passed
- `pytest -q tests`: passed
- raw-source vs contracted-source noise sensitivity summary: generated
- bridge guardrail summary: generated
- stage-level Stage 1D.C review summary: generated
- artifact consistency check: passed

Current reviewer-facing conclusion:

- default recommended first-pass noise source role: `contracted`
- bridge status: `risk_probe_only`
- allowed next move: further restricted protocol hardening only
- not allowed: thesis-grade scientific production, scattering production, or
  inverse activation

## Stage 1D.D Default Noise Policy

Stage 1D.D takes the Stage 1D.C recommendation and freezes it into an explicit
code-level default:

- default first-pass noise source role: `contracted`

This is now visible in:

- `Current/Evaluation/generate_ccd_synthetic_dataset.py`
- noise-branch metadata
- noise-branch dataset summaries
- Stage 1D.D review artifacts

Important boundary:

- `raw` remains a supported review and research control path
- freezing the default does not delete or hide the raw-source branch

## Stage 1D.D Cross-Preset Noise Policy Result

Stage 1D.D extends the Stage 1D.C GI low comparison to:

- `GI_LOW_INFO_4CAM_16x16`
- `GI_MID_INFO_8CAM_24x24`

Result:

- on both presets, `contracted` reduces post-noise `> 1` excursions
- on both presets, `contracted` does not increase the mean perturbation size
  relative to its own source array

Current reviewer-facing default remains:

- `contracted`

## Stage 1D.D Bridge Criteria

Stage 1D.D turns the Stage 1D.C bridge-risk probe into explicit stop/continue
guardrails.

Current criteria require all of the following before a higher-fidelity
restricted bridge pilot could be considered:

- `bridge_active_scale_ratio_mean <= 1000`
- no extreme amplification flag
- not all bridge-active values above `1`
- no negative bridge-active values

Current result:

- the bridge pilot does not satisfy these criteria
- the current status is:
  `stop_higher_fidelity_bridge_pilot`

## Stage 1D.D Verification Snapshot

- `docs/logs/stage1d_d_pycompile.log`
- `docs/logs/stage1d_d_import_smoke.log`
- `docs/logs/stage1d_d_pytest.log`
- `docs/logs/stage1d_d_noise_policy.log`
- `docs/logs/stage1d_d_bridge_criteria.log`
- `docs/logs/stage1d_d_review_summary.log`
- `docs/logs/stage1d_d_artifact_check.log`

Observed outcome:

- modified-file `py_compile`: passed
- import smoke: passed
- `pytest -q tests`: passed
- GI low / GI mid cross-preset noise policy summary: generated
- bridge criteria summary: generated
- Stage 1D.D review summary: generated
- artifact consistency check: passed

## Stage 1E Output-Stability Strategies

Stage 1E treats output stability as an explicit protocol-level strategy rather
than an implicit byproduct of `contract_mode`.

The current compared strategies are:

- `raw_only_baseline`
- `current_contracted_policy`
- `sigmoid_export_candidate`

These are defined in:

- `Current/Configs/output_stability_presets.py`

The generator now accepts:

- `--output-stability-strategy`

and preserves the artifact contract:

- `I_exa.npy` = active dataset array
- `I_exa_raw.npy` = raw forward output
- `I_exa_contracted.npy` = contracted companion when generated
- `I_exa_sigmoid_bounded.npy` = bounded sigmoid export candidate when generated

## Stage 1E Controlled Output-Stability Result

Stage 1E compares strategies on fixed:

- preset
- case
- source model
- observation geometry

Official presets used:

- `GI_LOW_INFO_4CAM_16x16`
- `GI_MID_INFO_8CAM_24x24`

Current result:

- `raw_only_baseline` keeps overshoot visible
- `current_contracted_policy` removes `>1` excursions with smaller change than
  the sigmoid candidate
- `sigmoid_export_candidate` also bounds the output but modifies all points and
  has a larger deviation from raw than the contracted policy

Current recommended working policy:

- `current_contracted_policy`

## Stage 1E Noise Strategy Reading

Stage 1E re-checks first-pass noise not just as `raw-source vs contracted-source`,
but in the context of the associated working strategies:

- `raw_only_baseline` + raw-source noise
- `current_contracted_policy` + contracted-source noise

Current result on both GI low and GI mid:

- contracted-source noise keeps post-noise `>1` counts materially lower
- contracted-source noise does not increase mean perturbation size relative to
  source in these runs

So the Stage 1D.D default still stands:

- default first-pass noise source role = `contracted`

## Stage 1E Bridge Policy Gate

Stage 1E does not try to fix the bridge numerically. It turns the bridge into a
clear policy gate.

Current bridge result:

- `bridge_active_scale_ratio_mean = 1087882.0`
- `bridge_active_scale_ratio_max = 1087882.0`
- `extreme_amplification_present = true`
- all bridge-active values remain above `1`

Current decision:

- `risk_probe_only_stop`

Interpretation:

- the bridge is still useful as a risk probe
- it does not justify a later constrained scientific pilot yet

## Stage 1E Verification Snapshot

- `docs/logs/stage1e_pycompile.log`
- `docs/logs/stage1e_import_smoke.log`
- `docs/logs/stage1e_pytest.log`
- `docs/logs/stage1e_output_stability.log`
- `docs/logs/stage1e_noise_strategy.log`
- `docs/logs/stage1e_bridge_policy.log`
- `docs/logs/stage1e_artifact_check.log`

Observed outcome:

- modified-file `py_compile`: passed
- import smoke: passed
- `pytest -q tests`: passed
- output stability summary: generated
- noise strategy summary: generated
- bridge policy summary: generated
- Stage 1E review summary: generated
- artifact consistency check: passed

## Sweep Scaffolds

Stage 1C.B mixed-geometry sweep:

- `Artifacts/CCD_Synthetic/stage1c_b_sweep/sweep_summary.json`
- `Artifacts/CCD_Synthetic/stage1c_b_sweep/sweep_summary.csv`

Stage 1C.C geometry-isolated sweep:

- `Artifacts/CCD_Synthetic/stage1c_c_sweep/sweep_summary.json`
- `Artifacts/CCD_Synthetic/stage1c_c_sweep/sweep_summary.csv`

This remains a restricted first-pass summary scaffold, not a thesis-grade
sensitivity study.

## Verification Snapshot

- `docs/logs/stage1c_c_pycompile.log`
- `docs/logs/stage1c_c_import_smoke.log`
- `docs/logs/stage1c_c_pytest.log`
- `docs/logs/stage1c_c_dataset_generation.log`
- `docs/logs/stage1c_c_sweep.log`
- `docs/logs/stage1c_c_artifact_check.log`

Observed outcome:

- modified-file `py_compile`: passed
- import smoke: passed
- `pytest -q tests`: passed
- GI low / mid / high dataset generation: passed
- GI geometry-isolated sweep summary generation: passed
- artifact consistency check: passed

## Known Limits

- The current Stage 1C.C datasets are restricted first-pass only, not
  thesis-grade CCD synthetic measurement.
- No unpublished effective-direction filtering logic has been implemented.
- No inverse route has been activated.
- No scattering-production observation dataset has been generated.
- Overshoot above `1` remains present in all FP and GI tiers and should be
  treated as an active limitation.
- The noise hook is intentionally weak and protocol-focused; it should not be
  mistaken for a final measurement model.

## Stage 1D.A Bounded Output And Bridge

Stage 1D.A keeps the Stage 1C observation contract unchanged at the row level:
one accepted measurement ray remains one observation row storing `(r_b, s)` and
querying the forward operator through `I_obs(r_b, s)`. The new work is
protocol hardening around how those queried values are stored and audited.

### Value Contract

- `Current/Observation/value_contracts.py` is now the explicit bounded-output
  helper for normalized first-pass datasets.
- Supported modes:
  - `raw`: preserve raw values only
  - `report_only`: preserve raw values and audit contract violations without
    generating a bounded array
  - `clip_01_firstpass`: preserve raw values and additionally emit a contracted
    array clipped to `[0, 1]`
- The generator never silently overwrites raw values with contracted ones.
- If contraction is enabled, Stage 1D.A datasets keep:
  - `I_exa_raw.npy`
  - `I_exa_contracted.npy`
  - `I_exa.npy` as the backward-compatible active array for the selected output
    mode

### Stage 1D.A Datasets

The official Stage 1D.A outputs now include:

- `GI_LOW_INFO_4CAM_16x16` with explicit raw plus contracted arrays
- `GI_LOW_INFO_4CAM_16x16_noise01` as a self-contained first-pass noise branch
- `GI_BRIDGE_PILOT_2CAM_8x8_scientific` as a very small scientific-bridge
  preparation pilot
- `stage1d_a_sweep/` as the aggregated GI-family hardening summary

### Stage 1D.A Observations

- GI-family raw outputs still show overshoot above `1.0`.
- Contracted GI outputs eliminate out-of-range values by protocol construction,
  but this is a handling rule rather than a proof of physical correctness.
- The noise branch now records whether the perturbation was applied to the raw
  or contracted source array. The official Stage 1D.A run used the contracted
  source array to keep the perturbation branch bounded at input time.
- The scientific bridge pilot is numerically runnable, but its scaled outputs
  are bridge artifacts only and must not be treated as scientific-mode
  production data.

### Verification Snapshot

Stage 1D.A introduces the following new verification logs:

- `docs/logs/stage1d_a_pycompile.log`
- `docs/logs/stage1d_a_import_smoke.log`
- `docs/logs/stage1d_a_pytest.log`
- `docs/logs/stage1d_a_dataset_generation.log`
- `docs/logs/stage1d_a_bridge.log`
- `docs/logs/stage1d_a_artifact_check.log`

The expected interpretation is:

- modified-file `py_compile`: syntax and import path health
- `pytest -q tests`: Stage 1D.A bounded-output, noise-branch, and bridge smoke
  coverage
- dataset-generation log: explicit GI raw/contracted plus GI noise-branch runs
- bridge log: very small scientific-bridge pilot only
- artifact-check log: raw/contracted/noise/bridge summary consistency and
  relative-path portability

## Stage 1D.A Repair Closure

The original Stage 1D.A implementation had a semantic bug in the generated
artifacts:

- `I_exa.npy` could still be the raw array even when the metadata declared the
  active source array to be `contracted`

This repair-closure pass fixes that contract.

### Repaired `I_exa` Contract

- `I_exa.npy` is now always the active dataset array
- `I_exa_raw.npy` is always the raw forward output
- `I_exa_contracted.npy` is emitted when the bounded contract produces a
  contracted companion array
- `I_exa_normalized_source.npy` is emitted only for the scientific bridge pilot

### Repaired Metadata Contract

The generator now records:

- `source_intensity_array`
- `selected_normalized_source_array`
- `active_array_stats`
- `raw_array_stats`
- `contracted_array_stats` when available
- `source_intensity_array_for_noise` when the noise branch is enabled

For the bridge pilot, the metadata explicitly distinguishes:

- the raw normalized forward output
- the normalized source selected for bridge scaling
- the bridge-scaled active `I_exa.npy`

### Repaired Audit Path

`Current/Evaluation/check_stage1d_a_artifacts.py` now checks:

- semantic equality between `I_exa.npy` and the declared active source array
- raw, active, and contracted statistics
- bridge reconstruction from normalized source plus bridge scale
- noise reconstruction from the declared source array plus saved seed

The repaired logs are:

- `docs/logs/stage1d_a_fix_pycompile.log`
- `docs/logs/stage1d_a_fix_import_smoke.log`
- `docs/logs/stage1d_a_fix_pytest.log`
- `docs/logs/stage1d_a_fix_dataset_generation.log`
- `docs/logs/stage1d_a_fix_sweep.log`
- `docs/logs/stage1d_a_fix_artifact_check.log`

## Stage 1D.B Bounded-Output Evaluation

Stage 1D.B does not change the row-major observation contract. It adds a
review-facing evaluation layer around the already repaired Stage 1D.A artifacts.

### Unified Evaluation Scope

The new bounded-output evaluation compares four value roles under one audit
contract:

- GI low / mid / high raw arrays
- GI low / mid / high contracted arrays
- the self-contained GI low noise branch
- the GI bridge pilot raw-vs-bridge-active pair

The unified summary lives in:

- `Artifacts/CCD_Synthetic/stage1d_b_evaluation/bounded_output_summary.json`
- `Artifacts/CCD_Synthetic/stage1d_b_evaluation/bounded_output_summary.csv`

### Contracted-Vs-Raw Audit

Each GI dataset summary now records explicit raw-vs-contracted change metrics:

- `contracted_vs_raw_mean_abs_diff`
- `contracted_vs_raw_max_abs_diff`
- `contracted_vs_raw_relative_l2`
- `contracted_vs_raw_fraction_changed`
- `contracted_vs_raw_number_of_changed_points`
- `number_of_clipped_points`

This makes the bounded contract auditable as a protocol intervention rather
than presenting it as a free or physically neutral correction.

### Noise-Branch Closure

`GI_LOW_INFO_4CAM_16x16_noise01/` is now treated as a directory-level review
unit rather than a sidecar perturbation file. The directory keeps:

- `ray_table.npz`
- `I_exa.npy`
- `I_exa_raw.npy`
- `I_exa_contracted.npy`
- `I_mea_firstpass.npy`
- `metadata.json`
- `dataset_summary.json`

Its summary now records:

- `source_intensity_array_for_noise`
- `noise_source_array_role`
- `mean_abs_diff_vs_source`
- `max_abs_diff_vs_source`
- `relative_l2_vs_source`
- `noise_vs_source_fraction_changed`
- `noise_vs_source_number_of_changed_points`

### Bridge-Risk Quantification

The bridge pilot summary now records not just that the pilot runs, but also how
aggressively it amplifies the normalized source:

- `bridge_vs_normalized_source_mean_abs_diff`
- `bridge_vs_normalized_source_max_abs_diff`
- `bridge_vs_normalized_source_relative_l2`
- `bridge_active_scale_ratio_min`
- `bridge_active_scale_ratio_max`
- `bridge_active_scale_ratio_mean`
- `bridge_active_scale_ratio_median`
- `bridge_active_extreme_amplification_present`

This keeps the bridge pilot in its proper role: an engineering bridge-risk
probe, not a scientific production result.

### Stage 1D.B Verification

The Stage 1D.B round produced:

- `docs/logs/stage1d_b_pycompile.log`
- `docs/logs/stage1d_b_import_smoke.log`
- `docs/logs/stage1d_b_pytest.log`
- `docs/logs/stage1d_b_dataset_generation.log`
- `docs/logs/stage1d_b_evaluation.log`
- `docs/logs/stage1d_b_artifact_check.log`

Observed outcome:

- modified-file `py_compile`: passed
- import smoke: passed
- `pytest -q tests`: passed
- GI low / mid / high regeneration: passed
- GI low self-contained noise branch regeneration: passed
- bridge pilot regeneration: passed
- bounded-output summary generation: passed
- Stage 1D.B artifact consistency check: passed

## Import and Lineage Summary

- The earlier import/lineage audit remains valid.
- The source repository stayed read-only.
- Active Chapter 5 code continues to prefer `Current.*` imports.
- `Archive_Compat_Code/` remains compatibility-only.
- No active `Current/Core` dependency remains.

## Stage 2A.R Review and Completion

### Direction Audit Hardening

Stage 2A.R upgrades the pure-absorption reference path so reference
construction now prefers explicit `dir_x / dir_y / dir_z` vectors from the
saved measurement-major ray table. `theta / phi` are retained as an audit path
only.

Each reference artifact now records:

- `direction_source`
- `direction_consistency`
- `path_length.npy`
- `path_length_min / max / mean / std / q05 / q50 / q95`

This keeps the independent reference branch aligned with the actual saved
observation rows rather than silently rebuilding directions through a different
semantic path.

### Comparison Enrichment

Stage 2A.R keeps the Stage 2A distinction between:

- `I_exa_raw vs I_ref`
- `I_exa(active) vs I_ref`

and extends both with:

- `rmse`
- `mean_signed_diff`
- `std_signed_diff`
- `median_abs_diff`
- `q90 / q95 / q99 abs diff`
- `pearson_corr`
- `reference_norm_l2`
- `prediction_norm_l2`
- `by_camera_summary`
- `path_length_binned_summary`
- per-ray CSV exports

This means the forward-accuracy question and the working-dataset-behavior
question are now not only separate, but also diagnosable at the surface,
camera, and path-length level.

### Reference Crosscheck

Stage 2A.R adds a reference-self-consistency branch that compares the analytic
and ray-integral pure-absorption references on the same ray tables. This
crosscheck is separate from the PINN-vs-reference comparison and is used only
to audit the independent reference path itself.

The current configured tolerances are:

- `tolerance_mean_abs_diff = 1e-5`
- `tolerance_max_abs_diff = 1e-4`

The executed LOW / MID / HIGH runs pass those tolerances.

### Stage 2A.R Scope Boundary

Stage 2A.R is still a restricted validation round:

- pure absorption only
- known constant `kappa`
- `sigma_s = 0`
- same Chapter 5 observation rays
- no inverse
- no thesis-grade `I_mea`
- no scattering production
- no claim of final doctoral Chapter 6 multi-camera measurement fidelity

## Stage 2A.F Forward Mismatch Diagnosis

Stage 2A.F is diagnosis-only. It does not try to convert the current Chapter 5
dataset into thesis-grade exact measurement. Instead it asks why the current
`I_exa_raw` still differs materially from the independent pure-absorption
reference `I_ref`.

The Stage 2A.F diagnostic scope is:

- same `TH_A_PureAbsorption` case
- same stronger-trained forward source model
- same LOW / MID / HIGH measurement-major ray tables already reviewed in
  Stage 2A.R
- same independent pure-absorption reference branch
- explicit separation between:
  - raw forward mismatch: `I_exa_raw vs I_ref`
  - active dataset behavior: `I_exa(active) vs I_ref`

Implemented Stage 2A.F diagnosis layers:

- geometry / direction audit:
  - `surface`
  - `normal`
  - `s·n`
  - outgoing condition
  - near-tangent flag
  - saved vs recomputed path length
  - `theta / phi` vs `dir_x / dir_y / dir_z`
- scale audit:
  - `I_raw ≈ a I_ref + b`
  - `I_raw ≈ a0 I_ref`
  - `I_raw ≈ A(1-exp(-kappa_eff*l)) + B`
- clustering:
  - by surface
  - by camera
  - by path-length bin
  - by `s·n` bin
  - by theta bin
  - by phi bin
  - by near-tangent group
- microbenchmark:
  - tiny unit-cube boundary-ray set with analytic reference and, when
    available, the existing PINN inference path
- checkpoint audit:
  - saved `I_exa_raw` vs recomputed `model_state_dict.pt`
  - `model_final.pt` vs `model_state_dict.pt` when both are available

Current Stage 2A.F reading:

- geometry semantics are not the primary driver of the raw mismatch on the
  reviewed GI presets:
  - outgoing pass fraction is `1.0`
  - saved vs recomputed path-length mismatch stays numerically zero
  - `theta / phi` vs explicit direction mismatch stays near machine precision
- the raw mismatch shows a stronger affine / offset-like signal than a pure
  multiplicative scaling signal
- the fitted `kappa_eff` terms also drift far below the nominal `kappa = 5.0`,
  which suggests that the mismatch is not explained by overshoot alone
- contracted active export still behaves better as a working dataset than raw,
  but that does not remove the underlying forward-reference gap

Stage 2A.F remains restricted:

- no inverse
- no thesis-grade `I_mea`
- no scattering production
- no promotion of contracted arrays to physical truth
- no claim of final Chapter 6 multi-CCD reproduction

## Stage 2A.G Restricted Forward Loss-Weight Sweep

Stage 2A.G asks a narrower follow-up question on top of Stage 2A / 2A.F:

- if the physics, ray tables, and smoke architecture stay fixed,
- and we only change BC/PDE loss weights,
- does `I_exa_raw vs I_ref` improve materially?

Implementation notes:

- `Current/Training/train_3d_thermal_forward.py` now exposes
  `--lambda-bc`, `--lambda-rte-adam`, and `--lambda-rte-lbfgs` as explicit
  CLI overrides
- the controlled runner
  `Current/Evaluation/stage2a_g_loss_weight_sweep.py` keeps:
  - the same case
  - the same reused GI low / GI mid ray tables
  - the same smoke architecture
  - the same normalized regime
  - the same independent pure-absorption reference
- only the loss weights change between the trained sweep strategies

Current Stage 2A.G reading:

- simply increasing epoch count with the original smoke weights worsens the
  raw-vs-reference mismatch
- increasing PDE weight improves the long-budget runs
- among the newly trained `400/400` runs, `pde_heavy_400x400` is best
- but the longer-budget sweep does not cleanly dominate the existing shorter
  contextual smoke baseline

Stage 2A.G therefore supports:

- mismatch is not mainly explained by “too few epochs”
- objective weighting is a real driver of the forward mismatch

Stage 2A.G still does not support:

- thesis-grade exact measurement language
- inverse readiness
- scattering production
