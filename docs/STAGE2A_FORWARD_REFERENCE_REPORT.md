# Stage 2A Forward Reference Report

## Scope

Stage 2A is a controlled validation round. It does not enter inverse
reconstruction, thesis-grade `I_mea`, scattering production, or doctoral
Chapter 6 final multi-camera reproduction.

Its purpose is narrower:

- add an independent forward-reference path,
- evaluate the current Chapter 5 directional intensity on the exact same
  observation rays,
- and separate forward-model accuracy from working-dataset export behavior.

## Implemented Independent Reference

Stage 2A implements a pure-absorption independent reference for:

- case: `TH_A_PureAbsorption`
- geometry: unit cube `[0, 1]^3`
- medium: constant `kappa = 5.0`
- scattering: `sigma_s = 0`
- temperature: uniform case default
- boundary: cold / vacuum inflow

Implemented reference types:

- `REF_PURE_ABS_UNIT_CUBE_CONSTANT`
  - `reference_type = analytic`
- `REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL`
  - `reference_type = ray_integral`

The Stage 2A executed comparisons use the analytic reference.

## Core Assumption

For a point `r` and outgoing direction `s`, the backward path length to the
upstream boundary is `ell(r, s)`. Under constant pure absorption and vacuum
inflow:

`I_ref(r, s) = I_b(T) * (1 - exp(-kappa * ell(r, s)))`

This reference is independent of the PINN inference path. It uses geometry
helpers plus a closed-form characteristic solution, not `infer_intensity_points`
or model evaluation.

## What Was Compared

The comparisons are intentionally split into two distinct questions:

1. forward-model accuracy:
   `I_exa_raw vs I_ref`
2. current working-dataset behavior:
   `I_exa(active) vs I_ref`

This distinction is required because bounded export handling can improve the
active dataset behavior without proving that the raw forward prediction is
already exact.

## Executed Comparisons

Primary:

- `TH_A_PureAbsorption`
- `GI_LOW_INFO_4CAM_16x16`
- same `ray_table`
- `I_exa_raw vs I_ref`
- `I_exa(active) vs I_ref`

Secondary:

- `TH_A_PureAbsorption`
- `GI_MID_INFO_8CAM_24x24`
- same comparison split

## Results

### GI_LOW_INFO_4CAM_16x16

Reference:

- `number_of_rays = 400`
- `I_ref_mean = 0.7519093991558689`
- `path_length_mean = 0.46005875547254527`

Raw vs ref:

- `mean_abs_diff = 0.1598016573293691`
- `max_abs_diff = 0.7098536945213123`
- `relative_l2 = 0.2698705946452684`
- `count_above_1 = 60`

Active vs ref:

- `mean_abs_diff = 0.14862315548496297`
- `max_abs_diff = 0.5609224296439932`
- `relative_l2 = 0.2536837964052065`
- `count_above_1 = 0`

Interpretation:

- the contracted active export is slightly closer to the independent reference
  than the raw export,
- and it removes normalized overshoot from the active dataset array,
- but the raw forward mismatch is still material.

### GI_MID_INFO_8CAM_24x24

Raw vs ref:

- `mean_abs_diff = 0.19722811877365615`
- `max_abs_diff = 1.2077522874670927`
- `relative_l2 = 0.3602268261017712`
- `count_above_1 = 302`

Active vs ref:

- `mean_abs_diff = 0.17906165368759197`
- `max_abs_diff = 0.9793637395697539`
- `relative_l2 = 0.33734933017507485`
- `count_above_1 = 0`

Interpretation:

- the same pattern holds at the higher information density:
  the active contracted export behaves better as a working dataset,
  but it does not erase the underlying forward-accuracy gap.

## What This Says About Dataset Realism

Stage 2A supports two conclusions at once:

1. The current active contracted dataset is the better working export policy
   for bounded normalized observations.
2. The current Chapter 5 dataset should still be treated as first-pass only,
   because the independent forward-reference comparison shows a nontrivial raw
   forward mismatch.

So Stage 2A does not invalidate the current dataset pipeline, but it does make
its limitations clearer and more auditable.

## Why This Is Still Not Thesis-Grade Exact Measurement

- the benchmark is restricted to pure absorption
- the medium is constant and uniform
- the reference is not a scattering reference
- the observation protocol remains first-pass and measurement-major
- no unpublished effective-direction filtering is implemented
- `I_mea` remains out of scope
- the bridge path remains separately guarded and is not promoted by this round

## Next Step

The next justified step is not inverse or scattering production.

The next justified step is:

- keep the current first-pass dataset as a restricted working dataset,
- use the new independent reference branch to guide targeted forward-accuracy
  improvement on the same observation rays,
- and only revisit a later constrained scientific pilot after the forward
  mismatch is reduced or better bounded.

## Stage 2A.R Review and Completion

### What Stage 2A.R Added

Stage 2A.R does not change the basic Stage 2A question. It makes the answer
more reviewable and more complete by adding:

- explicit direction audit with `dir_x / dir_y / dir_z` priority
- `path_length.npy` export
- richer path-length statistics
- richer PINN-vs-reference error diagnostics
- per-ray CSV outputs
- GI high completion
- analytic-vs-ray-integral reference crosschecks
- reviewer-facing figures and figure manifest

### Implemented Independent Reference

The implemented independent reference remains restricted to:

- pure absorption
- constant known `kappa`
- `sigma_s = 0`
- same Chapter 5 observation rays
- cold / vacuum inflow

Two pure-absorption reference paths are now carried in parallel:

- `REF_PURE_ABS_UNIT_CUBE_CONSTANT`
  - analytic
- `REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL`
  - numerical line integral on the same rays

The ray-integral branch is used as a self-consistency crosscheck, not as a
replacement for the analytic reference.

### Direction Semantics

Stage 2A.R now treats the saved ray-table directions as the primary source of
truth:

- reference evaluation uses explicit `dir_x / dir_y / dir_z` when available
- `theta / phi` are recomputed only for consistency audit
- mismatches are checked explicitly rather than silently ignored

This reduces the chance that the reference branch and the dataset branch are
nominally on the same rays while actually differing in direction semantics.

### Completed LOW / MID / HIGH Comparisons

Using the analytic reference:

`GI_LOW_INFO_4CAM_16x16`

- raw vs ref:
  - `mean_abs_diff = 0.1598016573293691`
  - `max_abs_diff = 0.7098536945213123`
  - `relative_l2 = 0.26987059464526836`
  - `count_above_1 = 60`
- active vs ref:
  - `mean_abs_diff = 0.14862315548496294`
  - `max_abs_diff = 0.5609224296439931`
  - `relative_l2 = 0.25368379640520644`
  - `count_above_1 = 0`

`GI_MID_INFO_8CAM_24x24`

- raw vs ref:
  - `mean_abs_diff = 0.19722811877365615`
  - `max_abs_diff = 1.2077522874670927`
  - `relative_l2 = 0.3602268261017713`
  - `count_above_1 = 302`
- active vs ref:
  - `mean_abs_diff = 0.17906165368759197`
  - `max_abs_diff = 0.9793637395697539`
  - `relative_l2 = 0.33734933017507496`
  - `count_above_1 = 0`

`GI_HIGH_INFO_12CAM_32x32`

- raw vs ref:
  - `mean_abs_diff = 0.16420367494871593`
  - `max_abs_diff = 1.2222685838198595`
  - `relative_l2 = 0.2802486503059394`
  - `count_above_1 = 811`
- active vs ref:
  - `mean_abs_diff = 0.14248521342180234`
  - `max_abs_diff = 0.8806483769869737`
  - `relative_l2 = 0.251041457466655`
  - `count_above_1 = 0`

### Analytic vs Ray-Integral Crosscheck

The analytic and ray-integral references were cross-validated on the same
LOW / MID / HIGH ray tables.

Observed crosscheck results:

- GI low:
  - `mean_abs_diff = 4.9626846469519316e-06`
  - `max_abs_diff = 1.7389327518935183e-05`
  - `relative_l2 = 9.936803944689008e-06`
  - `pass_tolerance = true`
- GI mid:
  - `mean_abs_diff = 5.449818479571333e-06`
  - `max_abs_diff = 2.869040942732326e-05`
  - `relative_l2 = 1.1544443403774917e-05`
  - `pass_tolerance = true`
- GI high:
  - `mean_abs_diff = 6.236365704164365e-06`
  - `max_abs_diff = 2.4238234866080788e-05`
  - `relative_l2 = 1.1646166599262873e-05`
  - `pass_tolerance = true`

This means the two reference paths are mutually consistent enough for the
restricted Stage 2A.R pure-absorption benchmark.

### Main Conclusion

Stage 2A.R strengthens two conclusions:

1. `I_exa(active)` remains the better current working dataset export than
   `I_exa_raw`, because it removes normalized overshoot and is modestly closer
   to the independent reference on LOW / MID / HIGH.
2. The overall dataset should still be treated as first-pass only, because the
   raw-vs-reference mismatch remains too large to support thesis-grade exact
   measurement language.

### What Still Prevents Thesis-Grade Exact Measurement Claims

- the benchmark is still pure absorption only
- the medium is still constant and uniform
- no scattering reference exists here
- the reference branch remains a restricted unit-cube benchmark
- no unpublished effective-direction filtering is implemented
- `I_mea` remains out of scope
- the bridge remains separately blocked as `risk_probe_only_stop`

### Next Practical Step

The next justified step is still not inverse or production scientific
measurement synthesis.

The next practical step is:

- use the Stage 2A.R reference branch as a stable forward-accuracy benchmark
- target the raw PINN forward mismatch on the same observation rays
- only revisit a later constrained scientific pilot after that forward mismatch
  is reduced or better bounded
