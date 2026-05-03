# Stage 2A.G Patch Summary

## Scope

Stage 2A.G adds a controlled loss-weight sweep on top of the existing Stage 2A
forward-reference benchmark. The physics, case, observation rays, smoke
network architecture, and source-model family stay fixed. Only the BC/PDE loss
weights change between the new training runs.

## Code changes

- Updated:
  - `Current/Training/train_3d_thermal_forward.py`
    - adds CLI overrides for:
      - `--lambda-bc`
      - `--lambda-rte-adam`
      - `--lambda-rte-lbfgs`
- New:
  - `Current/Evaluation/stage2a_g_loss_weight_sweep.py`
  - `Current/Evaluation/check_stage2a_g_artifacts.py`
  - `tests/test_stage2a_g_loss_weight_sweep_smoke.py`

## Experiment design

The sweep compares:

- `existing_smoke_40x40`
  - contextual baseline from the already-saved slightly-stronger smoke model
- `default_400x400`
  - same smoke weights, only longer budget
- `balanced_400x400`
  - stronger PDE weighting
- `pde_heavy_400x400`
  - even stronger PDE weighting

All trained sweep strategies keep:

- `TH_A_PureAbsorption`
- `quality = smoke`
- `radiance_mode = normalized`
- same seed
- same architecture
- same reused GI low / GI mid ray tables
- same independent analytic pure-absorption reference

## Key result

Longer training with the original smoke weights does **not** reduce the
raw-vs-reference mismatch. It makes it worse.

Increasing PDE residual weight improves the extended-budget runs:

- among the new `400/400` runs, `pde_heavy_400x400` is best
- but it still does **not** cleanly beat the existing shorter
  `existing_smoke_40x40` baseline on both GI low and GI mid at once

That means the current error is not explained by “too few epochs” alone.

## Main artifacts

- `Artifacts/Forward_Mismatch_Diagnosis/TH_A_PureAbsorption/stage2a_g_loss_weight_sweep/stage2a_g_loss_weight_sweep_summary.json`
- `Artifacts/Forward_Mismatch_Diagnosis/TH_A_PureAbsorption/stage2a_g_loss_weight_sweep/stage2a_g_loss_weight_sweep_summary.csv`
- `Artifacts/Forward_Mismatch_Diagnosis/TH_A_PureAbsorption/stage2a_g_loss_weight_sweep/figures/stage2a_g_figure_manifest.json`

## Validation

- `docs/logs/stage2a_g_pycompile.log`
- `docs/logs/stage2a_g_pytest.log`
- `docs/logs/stage2a_g_loss_weight_sweep.log`
- `docs/logs/stage2a_g_artifact_check.log`
