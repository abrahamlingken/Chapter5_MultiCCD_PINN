# Chapter 5 Multi-CCD PINN Workspace

This workspace is the independent Chapter 5 engineering branch built on top of
the public `Chapter4_Implementation_Archive/`. Its current state is:

**Stage 2A.R: independent forward-reference review and refinement for observation-layer validation.**

## Current Runtime Focus

The active Chapter 5 target observable remains directional radiance:

`I(x, y, z, theta, phi)`

and, at the observation boundary:

`I_obs(r_b, s), (r_b, s) in Gamma_obs, s dot n > 0`

So the observation layer is built around finite-position, finite-direction
radiance queries, not around angle-integrated quantities such as `G` or `Gb`.

## What Is Already In Place

- Chapter 5 has its own independent `Configs / EquationModels / Training /
  Observation / Utils / Evaluation / tests` layout.
- Stage 1B closed the single-band thermal residual around
  `kappa_lambda * I_b_lambda(T)`.
- Stage 1B.1 restored explicit preset and loss-scaling control.
- Stage 1B.2 closed the directional reference-validation evidence chain and
  produced stronger-than-smoke trained comparison artifacts.
- Stage 1C.A added a first-pass observation contract and one low-information
  `I_exa` dataset path.
- Stage 1C.B expanded that path into a restricted low / mid / high information
  ladder plus a compact sweep summary.
- Stage 1C.C now hardens the protocol with:
  - geometry-isolated `GI_*` presets
  - explicit first-pass noise hook
  - relative-path metadata hardening
  - fixed-geometry information sweep outputs
- Stage 1D.A adds:
  - explicit normalized-output value contracts (`raw`, `report_only`,
    `clip_01_firstpass`)
  - self-contained noise-branch datasets that preserve raw arrays
  - a very small scientific-bridge pilot using a bridge-only preset
  - Stage 1D.A sweep summaries that separate raw, contracted, and noise paths
  - a repair-closure pass that fixes the semantic contract of `I_exa.npy`
    so the active dataset array always matches metadata and summary
- Stage 1D.B adds:
  - unified raw / contracted / noise / bridge bounded-output evaluation
  - directory-level closure for the GI low noise branch
  - explicit raw-vs-contracted change metrics in dataset summaries
  - explicit noise-vs-source change metrics in noise-branch summaries
  - explicit bridge amplification metrics in the bridge pilot summary
- Stage 1D.C adds:
  - a raw-source vs contracted-source noise sensitivity comparison for the
    same GI low preset and the same noise level
  - reviewer-facing summary artifacts that compare the two noise-source
    choices under one audit contract
  - a bridge-guardrail summary that elevates the bridge pilot from a mere
    "runnable path" to a quantified amplification-risk probe
  - a Stage 1D.C review summary that merges bounded-output, noise-source, and
    bridge risk into one stage-level readiness snapshot
- Stage 1D.D adds:
  - an explicit code-level default first-pass noise source role of
    `contracted`
  - cross-preset noise-source sensitivity for `GI_LOW` and `GI_MID`
  - explicit bridge continue/stop criteria derived from the existing
    bridge-risk probe
  - a Stage 1D.D review summary that freezes the default noise-source policy
    while keeping raw-source control paths available for audit
- Stage 1E adds:
  - an explicit output-stability strategy layer with
    `raw_only_baseline`, `current_contracted_policy`, and
    `sigmoid_export_candidate`
  - controlled same-preset comparisons of those strategies on `GI_LOW` and
    `GI_MID`
  - a Stage 1E noise-strategy review that re-checks raw-source vs
    contracted-source noise under explicit working strategies
  - a Stage 1E bridge policy gate that keeps the bridge blocked as
    `risk_probe_only_stop`
  - a Stage 1E review summary that names the best current working policy while
    keeping the project in a restricted phase
- Stage 2A adds:
  - an independent pure-absorption forward reference on the same measurement
    rays as the Chapter 5 datasets
  - explicit separation between
    `I_exa_raw vs I_ref` and `I_exa(active) vs I_ref`
  - self-contained forward-reference artifact directories
  - reviewer-facing comparison summaries for GI low and GI mid presets
- Stage 2A.R adds:
  - completion of the independent forward-reference branch for
    `GI_LOW`, `GI_MID`, and `GI_HIGH`
  - direction-audit metadata with explicit `dir_x/dir_y/dir_z` priority and
    `theta/phi` consistency checks
  - exported `path_length.npy` plus richer path-length statistics
  - per-ray comparison CSVs, by-camera summaries, and path-length-binned
    error summaries
  - analytic-vs-ray-integral reference crosschecks on the same ray tables
  - reviewer-facing figures and a Stage 2A.R review summary
- Stage 2A.F adds:
  - diagnosis-only forward mismatch audit on top of the existing LOW / MID /
    HIGH independent references
  - geometry / direction audit for `surface`, `normal`, `s·n`, outgoing
    condition, near-tangent rays, path-length consistency, and
    `theta / phi` vs `dir_x / dir_y / dir_z`
  - scale audit fits that separate possible offset / source-scale behavior
    from path-length-dependent effective-attenuation behavior
  - raw-vs-reference error clustering by surface, camera, path-length bin,
    `s·n` bin, angular bin, and near-tangent group
  - a tiny unit-cube microbenchmark plus checkpoint reproducibility audit
  - reviewer-facing diagnosis figures, manifest, and a structured
    mismatch-diagnosis summary

## Stage 1D Runtime Authority

- active thermal forward physics:
  `Current/EquationModels/RadTrans3D_ThermalSingleBand.py`
- active thermal training:
  `Current/Training/train_3d_thermal_forward.py`
- active directional query entry:
  `Current/Utils/infer_intensity_points.py`
- active observation geometry:
  `Current/Observation/ccd_geometry.py`
- active bounded-output handling:
  `Current/Observation/value_contracts.py`
- active first-pass dataset generation:
  `Current/Evaluation/generate_ccd_synthetic_dataset.py`
- active bounded-output evaluation:
  `Current/Evaluation/stage1d_bounded_output_evaluation.py`
- active Stage 1D.C noise-source sensitivity evaluation:
  `Current/Evaluation/stage1d_c_noise_source_sensitivity.py`
- active Stage 1D.C bridge guardrail evaluation:
  `Current/Evaluation/stage1d_c_bridge_guardrail.py`
- active Stage 1D.C review summary assembly:
  `Current/Evaluation/stage1d_c_review_summary.py`
- active Stage 1D.D noise-policy sweep:
  `Current/Evaluation/stage1d_d_noise_policy_sweep.py`
- active Stage 1D.D bridge criteria:
  `Current/Evaluation/stage1d_d_bridge_criteria.py`
- active Stage 1D.D review summary assembly:
  `Current/Evaluation/stage1d_d_review_summary.py`
- active output-stability preset authority:
  `Current/Configs/output_stability_presets.py`
- active Stage 1E output-stability experiments:
  `Current/Evaluation/stage1e_output_stability_experiments.py`
- active Stage 1E noise-strategy review:
  `Current/Evaluation/stage1e_noise_strategy_review.py`
- active Stage 1E bridge policy gate:
  `Current/Evaluation/stage1e_bridge_policy_gate.py`
- active Stage 1E review summary assembly:
  `Current/Evaluation/stage1e_review_summary.py`
- active reference benchmark config authority:
  `Current/Configs/reference_benchmarks.py`
- active path-length geometry helper:
  `Current/Utils/path_length_geometry.py`
- active independent pure-absorption reference solver:
  `Current/Solvers/Reference/pure_absorption_reference.py`
- active Stage 2A reference dataset generation:
  `Current/Evaluation/generate_forward_reference_dataset.py`
- active Stage 2A PINN-vs-reference comparison:
  `Current/Evaluation/compare_pinn_vs_reference.py`
- active Stage 2A.R crosscheck:
  `Current/Evaluation/cross_validate_forward_references.py`
- active Stage 2A.R review runner:
  `Current/Evaluation/run_stage2a_r_reference_review.py`
- active Stage 2A.R plotting:
  `Current/Evaluation/plot_stage2a_r_forward_reference.py`
- active Stage 2A.F forward mismatch diagnosis:
  `Current/Evaluation/stage2a_f_forward_mismatch_diagnosis.py`
- active Stage 2A.F artifact audit helper:
  `Current/Evaluation/check_stage2a_f_artifacts.py`
- active Stage 1C.B sweep scaffold:
  `Current/Evaluation/stage1c_firstpass_information_sweep.py`
- active Stage 1C.C geometry-isolated sweep scaffold:
  `Current/Evaluation/stage1c_geometry_isolated_sweep.py`

## Preset Families

Stage 1C.B mixed-geometry ladder:

- `FP_LOW_INFO_4CAM_16x16`
- `FP_MID_INFO_8CAM_24x24`
- `FP_HIGH_INFO_12CAM_32x32`

Stage 1C.C geometry-isolated ladder:

- `GI_LOW_INFO_4CAM_16x16`
- `GI_MID_INFO_8CAM_24x24`
- `GI_HIGH_INFO_12CAM_32x32`

Stage 1D.A scientific-bridge pilot:

- `GI_BRIDGE_PILOT_2CAM_8x8`

Thesis-facing placeholders are still kept as metadata targets only:

- `CCD560_8CAM_40x40_FOV120`
- `CCD560_12CAM_40x40_FOV120`

These first-pass presets are inspired by the MATLAB package's
"positions x directions" information ladder. They are not claimed as exact
doctoral-thesis parameter matches.

## Stage 1D.A Dataset Status

The restricted Stage 1D pipeline now supports self-contained first-pass
datasets under:

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/FP_*`
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_*`

Each dataset contains:

- `ray_table.npz`
- `I_exa.npy`
- `I_exa_raw.npy`
- `metadata.json`
- `dataset_summary.json`

If a bounded normalized-output contract is enabled, the dataset may also
contain:

- `I_exa_contracted.npy`

If first-pass noise is explicitly enabled, the dataset may also contain:

- `I_mea_firstpass.npy`

If the scientific bridge pilot is run, the pilot directory may also contain:

- `I_exa_normalized_source.npy`

All Stage 1C.B and Stage 1C.C runs use the stronger-than-smoke forward
artifact:

- `Results/Chapter5_Forward_SlightlyStronger/TH_A/smoke/model_state_dict.pt`

The official Stage 1D.A additions are:

- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16/`
  with raw plus contracted outputs
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_LOW_INFO_4CAM_16x16_noise01/`
  as a self-contained first-pass noise branch
- `Artifacts/CCD_Synthetic/TH_A_PureAbsorption/GI_BRIDGE_PILOT_2CAM_8x8_scientific/`
  as a very small scientific-bridge preparation pilot
- `Artifacts/CCD_Synthetic/stage1d_a_sweep/`
  as the Stage 1D.A hardening sweep summary directory

The official Stage 1D.B additions are:

- `Artifacts/CCD_Synthetic/stage1d_b_evaluation/`
  as the unified raw / contracted / noise / bridge comparison summary
- refreshed GI low / mid / high dataset summaries that quantify how much the
  contracted arrays differ from raw arrays
- a refreshed GI low noise branch summary that quantifies how much
  `I_mea_firstpass` differs from its declared source array
- a refreshed bridge pilot summary that quantifies scale amplification risk

## Stage 1D.A Protocol Boundary

- Raw normalized predictions are now preserved explicitly.
- Contracted arrays are opt-in and audited; they do not silently replace raw
  arrays.
- `I_mea_firstpass` is an explicit perturbation branch, not a thesis-grade
  measurement product.
- The scientific bridge pilot is a tiny bridge-only preparation run, not a
  scientific-mode production dataset.

## Stage 1D.A Repair Closure

The review-triggered semantic bug was:

- `I_exa.npy` could be saved as the raw array even when
  `source_intensity_array = contracted` was declared in metadata.

The repaired contract is now:

- `I_exa.npy` = active dataset array
- `I_exa_raw.npy` = raw forward output
- `I_exa_contracted.npy` = contracted companion array when present
- `I_exa_normalized_source.npy` = bridge-only normalized source companion

The review-ready semantic audit is recorded in:

- `docs/STAGE1D_A_SEMANTIC_FIX_REPORT.md`
- `docs/PATCH_SUMMARY_STAGE1D_A_FIX.md`
- `docs/logs/stage1d_a_fix_artifact_check.log`

## Stage 1D.B Evaluation Boundary

Stage 1D.B does not introduce a new solver or a new scientific claim. It
evaluates the Stage 1D.A protocol in a more audit-friendly way.

- `raw` arrays remain the untouched normalized forward output
- `contracted` arrays remain a protocol-hardening companion only
- `I_mea_firstpass` remains a first-pass perturbation branch only
- the bridge pilot remains a very small preparation path only

The new review-facing outputs are:

- `docs/STAGE1D_B_BOUNDED_OUTPUT_EVALUATION_REPORT.md`
- `docs/PATCH_SUMMARY_STAGE1D_B.md`
- `Artifacts/CCD_Synthetic/stage1d_b_evaluation/bounded_output_summary.json`
- `Artifacts/CCD_Synthetic/stage1d_b_evaluation/bounded_output_summary.csv`
- `docs/logs/stage1d_b_artifact_check.log`

## MATLAB-Informed Design Boundary

The local MATLAB package under `反问题_透射黑体/` is used as a design reference
for:

- measurement-major organization
- synthetic measurement workflow
- information-density ladders
- noise and sensitivity scaffolding

It is not treated as:

- the doctoral thesis Chapter 6 final 3D multi-CCD code
- the Chapter 5 main solver
- the current inverse route

## What Stage 1D.A Still Does Not Claim

- no unpublished CCD effective-direction filtering
- no thesis-grade `I_mea`
- no scientific-mode production sweep
- no inverse implementation
- no scattering-production observation synthesis
- no claim of final doctoral multi-CCD measurement fidelity

## Key Documents

- `docs/MATLAB_PACKAGE_FILE_INVENTORY.md`
- `docs/MATLAB_TO_STAGE1C_MAPPING.md`
- `docs/STAGE1C_OBSERVATION_CONTRACT.md`
- `docs/STAGE1C_C_PROTOCOL_HARDENING_REPORT.md`
- `docs/PATCH_SUMMARY_STAGE1C_C.md`
- `docs/STAGE1D_A_BOUNDED_OUTPUT_AND_BRIDGE_REPORT.md`
- `docs/PATCH_SUMMARY_STAGE1D_A.md`
- `docs/STAGE1D_A_SEMANTIC_FIX_REPORT.md`
- `docs/PATCH_SUMMARY_STAGE1D_A_FIX.md`
- `docs/STAGE1D_B_BOUNDED_OUTPUT_EVALUATION_REPORT.md`
- `docs/PATCH_SUMMARY_STAGE1D_B.md`
- `docs/STAGE1D_D_DEFAULT_NOISE_POLICY_AND_BRIDGE_CRITERIA_REPORT.md`
- `docs/PATCH_SUMMARY_STAGE1D_D.md`
- `docs/STAGE1E_OUTPUT_STABILITY_AND_BRIDGE_POLICY_REPORT.md`
- `docs/PATCH_SUMMARY_STAGE1E.md`
- `docs/STAGE2A_G_LOSS_WEIGHT_SWEEP_REPORT.md`
- `docs/PATCH_SUMMARY_STAGE2A_G.md`
- `docs/IMPLEMENTATION_NOTES.md`
- `docs/FILE_LINEAGE.md`
- `Current/CODE_LINEAGE.md`
