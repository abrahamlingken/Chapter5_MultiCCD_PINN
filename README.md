# Chapter 4-5 Radiative-Transfer PINN Thesis Context

This branch is a curated GitHub context package for rewriting the current
Chapter 4 and Chapter 5 thesis material. It is intentionally smaller than the
working folder: only active code paths, selected run scripts, and compact
result summaries are kept so that another ChatGPT session can read the project
without being distracted by obsolete experiments, raw logs, or large binaries.

## Start Here

- `docs/THESIS_GITHUB_CONTEXT_MANIFEST.md` explains what was included and what
  was deliberately excluded.
- `docs/THESIS_REWRITE_HANDOFF_CH4_CH5_CURRENT_VS_DRAFT.md` summarizes how the
  rebuilt current project differs from the early thesis draft.
- `docs/CODEX_HANDOFF.md` records the current experiment handoff state.
- `docs/THESIS_GITHUB_FILELIST.txt` lists every file in this curated branch.

## Active Code Areas

- `Current/EquationModels/`: forward and inverse thermal radiative-transfer
  PINN residuals.
- `Current/Training/`: forward model training and joint inverse PINN training.
- `Current/Models/`: learnable inverse-field representations.
- `Current/Observation/`: CCD boundary geometry and observation construction.
- `Current/Utils/`: measurement I/O and error metrics.
- `Current/Evaluation/`: summary builders, thesis-style plotting scripts, and
  diagnostic experiment drivers.
- `Current/Configs/`: detector presets, loss/quality presets, and thermal case
  definitions.

## Selected Result Summaries

Compact result summaries needed for thesis rewriting are kept in:

- `Reports/Chapter4_Rebuild/`
- `Reports/Chapter5_Inverse/`
- `docs/tables/`

Raw `Results/`, `Artifacts/`, training logs, checkpoints, generated arrays,
PDFs, and abandoned Fourier-feature variants are intentionally not included.

## Current Focus

The current Chapter 4 material is based on the rebuilt 3D single-band thermal
radiative-transfer forward PINN and reference comparisons. The current Chapter
5 material is based on the stable joint inverse PINN workflow with multi-CCD
boundary measurements, including the recent 15-CCD and six-configuration
Gao-style noise robustness experiments.
