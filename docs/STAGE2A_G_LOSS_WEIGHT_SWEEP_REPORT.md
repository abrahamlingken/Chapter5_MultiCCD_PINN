# Stage 2A.G Forward Loss-Weight Sweep Report

## Purpose

This round asks a narrow question:

> If the physics and observation rays stay fixed, can the current
> `I_exa_raw vs I_ref` mismatch be materially reduced just by changing the
> BC/PDE loss weights?

This is still a restricted forward-diagnosis step. It is not inverse, not
thesis-grade `I_mea`, and not a scattering-production step.

## Fixed conditions

The following stay fixed across the trained sweep runs:

- case: `TH_A_PureAbsorption`
- geometry: unit cube / Chapter 5 GI observation geometry
- source-model family: smoke architecture
- radiance mode: `normalized`
- ray tables: reused from the existing GI low / GI mid datasets
- reference: same independent pure-absorption analytic benchmark

Only the loss weights change.

## Strategies

### Context baseline

- `existing_smoke_40x40`
  - existing slightly-stronger smoke artifact
  - `lambda_bc = 1.0`
  - `lambda_rte_adam = 0.05`
  - `lambda_rte_lbfgs = 0.25`
  - `40 / 40` Adam/L-BFGS budget

### Controlled sweep

- `default_400x400`
  - same weights as the smoke baseline
  - `400 / 400` budget
- `balanced_400x400`
  - `lambda_bc = 1.0`
  - `lambda_rte_adam = 0.25`
  - `lambda_rte_lbfgs = 1.0`
- `pde_heavy_400x400`
  - `lambda_bc = 1.0`
  - `lambda_rte_adam = 0.5`
  - `lambda_rte_lbfgs = 2.0`

## Main result

The data do **not** support the idea that the current mismatch is mainly caused
by “too few epochs.”

Instead:

- longer training with the original smoke weights makes the raw-vs-reference
  mismatch worse
- raising PDE weight improves the extended-budget runs
- even the best extended-budget run does not cleanly dominate the existing
  shorter contextual baseline

## Raw-vs-reference comparison

### GI low

| strategy | mean abs diff | relative L2 | negative count | count above 1 |
| --- | ---: | ---: | ---: | ---: |
| existing_smoke_40x40 | 0.1598 | 0.2699 | 0 | 60 |
| default_400x400 | 0.2919 | 0.5273 | 24 | 136 |
| balanced_400x400 | 0.1951 | 0.3591 | 12 | 123 |
| pde_heavy_400x400 | 0.1640 | 0.3014 | 10 | 107 |

### GI mid

| strategy | mean abs diff | relative L2 | negative count | count above 1 |
| --- | ---: | ---: | ---: | ---: |
| existing_smoke_40x40 | 0.1972 | 0.3602 | 0 | 302 |
| default_400x400 | 0.2958 | 0.5357 | 138 | 568 |
| balanced_400x400 | 0.2339 | 0.4226 | 85 | 543 |
| pde_heavy_400x400 | 0.1933 | 0.3619 | 57 | 452 |

## Interpretation

### What the sweep shows clearly

1. More epochs with the current smoke weighting are not enough.
2. PDE weight matters materially.
3. The raw mismatch is at least partly objective-design driven, not just
   training-budget driven.

### What the sweep does **not** show

It does not show that the current smoke architecture has reached a trustworthy
physical solution simply by tuning weights.

The best `400/400` run is better than the other long-budget runs, but it still:

- keeps many more overshoot points than the existing shorter baseline
- introduces negative raw values
- stays in a first-pass restricted regime

## Visual reading guide

Recommended viewing order:

1. `stage2a_g_raw_metric_overview.png`
2. `stage2a_g_training_curves.png`
3. `stage2a_g_path_profile_GI_LOW_INFO_4CAM_16x16.png`
4. `stage2a_g_path_profile_GI_MID_INFO_8CAM_24x24.png`
5. `stage2a_g_scatter_GI_LOW_INFO_4CAM_16x16.png`
6. `stage2a_g_scatter_GI_MID_INFO_8CAM_24x24.png`

These figures live under:

- `Artifacts/Forward_Mismatch_Diagnosis/TH_A_PureAbsorption/stage2a_g_loss_weight_sweep/figures/`

## Working conclusion

Among the new fixed-budget trained runs, the current best choice is:

- `pde_heavy_400x400`

But the stronger conclusion is more important:

> The current mismatch is not mainly a “just train longer” problem.

The evidence points more toward:

- the normalized smoke setup
- unbounded output behavior
- the current BC/PDE objective balance

being jointly responsible for the forward mismatch.

## What this still does not justify

- no thesis-grade measurement claim
- no inverse claim
- no scattering-production claim
- no promotion of contracted output to physical truth

## Suggested next step

The next useful step is a more targeted forward-side experiment, for example:

- keep the stronger PDE weighting
- move beyond smoke if budget allows
- or test a constrained output parameterization in a strictly controlled way

But it is **not** justified to conclude that simple epoch extension alone can
remove the raw-vs-reference gap.
