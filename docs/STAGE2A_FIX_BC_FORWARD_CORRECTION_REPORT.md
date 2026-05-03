# Stage 2A.Fix-BC Forward Correction Report

## Stage position

Stage 2A.Fix-BC is a **first-pass / restricted forward correction study**.
It does not enter inverse reconstruction, thesis-grade `I_mea`, bridge
production, or scattering production. Its only purpose is to test whether raw
PINN baseline error can be reduced by stronger cold-inflow boundary
enforcement.

## Baseline evidence

The pre-existing raw checkpoint showed a strong positive inflow baseline:

- inflow mean: `0.493794`
- inflow RMSE: `0.563972`
- inflow q95: `0.945326`
- short-path mean signed diff: `+0.537538`
- short-path mean abs diff: `0.537538`

This was consistent with the Stage 2A.F diagnosis that short-path rays were
being lifted well above the pure-absorption reference.

## Fix-BC strategy

Two controlled variants were tested without touching the independent reference:

1. `fix_bc_v1_weighted`
   - `lambda_bc = 10.0`
   - baseline PDE weights retained
   - `n_boundary = 768`
2. `fix_bc_v2_weighted_balanced`
   - `lambda_bc = 5.0`
   - `lambda_rte_adam = 0.1`
   - `lambda_rte_lbfgs = 1.0`
   - `n_boundary = 1536`

Both variants preserved:

- same case: `TH_A_PureAbsorption`
- same smoke architecture
- same normalized working regime
- same independent reference formula
- same LOW / MID / HIGH ray tables

## New checkpoint boundary audit

### Baseline vs `fix_bc_v1_weighted`

- inflow mean: `0.493794 -> 0.079406`
- inflow RMSE: `0.563972 -> 0.210982`
- inflow q95: `0.945326 -> 0.418835`

This confirmed that boundary-only correction is possible, but it also
over-corrected the global solution and degraded raw-vs-reference on LOW / MID /
HIGH.

### Baseline vs `fix_bc_v2_weighted_balanced`

- inflow mean: `0.493794 -> 0.220260`
- inflow RMSE: `0.563972 -> 0.352811`
- inflow q95: `0.945326 -> 0.659680`

This is a weaker boundary suppression than `v1`, but it is still a large
improvement over baseline and keeps the interior solution substantially more
usable.

## Micro-ray baseline vs Fix-BC

### Baseline vs `fix_bc_v1_weighted`

- short-path mean abs diff: `0.537538 -> 0.097020`
- short-path mean signed diff: `+0.537538 -> +0.049635`

### Baseline vs `fix_bc_v2_weighted_balanced`

- short-path mean abs diff: `0.537538 -> 0.206856`
- short-path mean signed diff: `+0.537538 -> +0.152026`

Interpretation:

- `v1` suppresses short-path bias most aggressively
- `v2` still reduces short-path bias strongly, but avoids the severe global
  degradation seen in `v1`

## LOW / MID / HIGH raw-vs-reference baseline vs selected Fix-BC

Selected run: `fix_bc_v2_weighted_balanced`

| preset | baseline relative_l2 | fixbc relative_l2 | improvement | baseline mean_abs_diff | fixbc mean_abs_diff | improvement | baseline >1 | fixbc >1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GI_LOW_INFO_4CAM_16x16 | 0.269871 | 0.248058 | +0.021813 | 0.159802 | 0.153130 | +0.006671 | 60 | 24 |
| GI_MID_INFO_8CAM_24x24 | 0.360227 | 0.283358 | +0.076869 | 0.197228 | 0.178390 | +0.018838 | 302 | 168 |
| GI_HIGH_INFO_12CAM_32x32 | 0.280249 | 0.266085 | +0.014164 | 0.164204 | 0.171733 | -0.007529 | 811 | 490 |

Interpretation:

- all three presets improve in `relative_l2`
- LOW and MID also improve in `mean_abs_diff`
- HIGH improves in `relative_l2` and `count_above_1`, but still worsens
  slightly in `mean_abs_diff`
- new negative raw values appear (`LOW: 3`, `MID: 42`, `HIGH: 44`), so the
  residual mismatch is still nontrivial

## Minimum-effective standard

For the selected run `fix_bc_v2_weighted_balanced`:

- `fixbc inflow_boundary_rmse < baseline inflow_boundary_rmse`: **yes**
- `fixbc inflow_boundary_mean < baseline inflow_boundary_mean`: **yes**
- `fixbc short_path mean_abs_diff < baseline short_path mean_abs_diff`: **yes**
- at least one preset raw `relative_l2` decreases: **yes**

Result: **minimum effective standard satisfied**

## Ideal standard

The ideal target was not reached:

- inflow RMSE is still `0.352811`, not below `0.10`
- inflow q95 is still `0.659680`, not below `0.20`
- residual mismatch remains on near-tangent / long-path subsets
- raw negative values remain present

Result: **ideal standard not satisfied**

## Current limitations

- raw PINN still cannot be called thesis-grade exact measurement
- cold inflow mismatch is reduced but not eliminated
- HIGH preset still carries visible residual mismatch
- boundary strengthening alone is not sufficient; `v1` showed that over-strong
  BC without sufficient PDE balance can make the global solution worse

## Next-step recommendation

The next reasonable step is still forward-only and restricted:

1. keep the stronger BC monitoring introduced here
2. continue from the more balanced `v2` style weighting rather than the pure BC
   hammer used in `v1`
3. test a slightly richer boundary-aware training design without touching the
   independent reference:
   - more explicit inflow-balanced directional sampling
   - moderate PDE strengthening
   - possibly a bounded-but-audited model-side output design only if still
     clearly marked as pilot-only

## What still cannot be claimed

Even with the selected Fix-BC checkpoint:

- this is **not** thesis-grade measurement
- this is **not** formal inverse readiness
- this does **not** justify upgrading bridge to production
- this does **not** justify scattering production

Stage 2A.Fix-BC only shows that targeted cold-inflow enforcement can materially
reduce the raw positive baseline and improve raw-vs-reference metrics under a
restricted forward-only correction study.
