# Stage 1C Observation Contract

## Scope

This document defines the restricted Stage 1C observation contract for the
Chapter 5 workspace.

Current boundary:

- pure absorption only
- `TH_A_PureAbsorption` only
- normalized radiance mode only
- simple pinhole camera geometry only
- no unpublished effective-direction filtering
- no explicit full RDF / A matrix construction

## One-Sentence Contract

Each accepted camera pixel hit is stored as one measurement-major observation
row carrying the boundary state `(r_b, s)` needed to query the forward operator
for `I_obs(r_b, s)`.

## Why The Output Is `(r_b, s)` Rather Than `G`

Chapter 5 ultimately needs finite-position, finite-direction boundary radiance:

`I_obs(r_b, s), (r_b, s) in Gamma_obs, s dot n > 0`

So the observation layer must preserve:

- where the ray meets the boundary
- which outgoing direction is observed there

It must not collapse the signal into an angle-integrated quantity such as `G`
or `Gb`, because that would throw away the directional structure that the
multi-camera setup is supposed to observe.

## Geometry Pipeline

The current restricted Stage 1C camera pipeline is:

1. choose a camera preset from `Current/Configs/camera_presets.py`
2. generate pixel centers on the image plane
3. convert pixel centers into camera-frame ray directions
4. rotate those directions into world coordinates
5. intersect each camera-to-scene ray with the unit cube `[0,1]^3`
6. keep accepted boundary hits
7. convert the stored direction into the outgoing boundary-to-camera direction
   `s = -d_inward`
8. compute spherical angles `(theta, phi)` for that outgoing direction
9. emit one row per accepted observation ray

## Boundary Intersection Convention

The current domain is the unit cube `[0,1]^3`.

For each candidate ray, the observation module computes:

- boundary hit point `r_b = (rb_x, rb_y, rb_z)`
- outward unit normal `n(r_b)`
- outgoing observed direction `s`

Rows are kept only when:

- the camera ray actually intersects the cube
- the resulting outgoing direction has positive outward alignment

This keeps the stored observation aligned with the Chapter 5 boundary-radiance
observable.

## Row Schema

Stage 1C currently treats one observation as one measurement ray and one row in
the ray table.

Required row fields:

- `camera_id`
- `pixel_id`
- `ray_id`
- `rb_x`, `rb_y`, `rb_z`
- `theta`, `phi`
- `dir_x`, `dir_y`, `dir_z`
- `wavelength_nm`
- `preset_name`
- `case_name`

Additional stored helpers in `ray_table.npz`:

- `normal_x`, `normal_y`, `normal_z`
- `surface_id`

## Matrix-Inspired But Not Matrix-Explicit

The MATLAB package organizes measurements in a response-matrix style: many
measurement settings are assembled into a large operator.

Stage 1C adopts the organizational idea but not the final implementation:

- current Python output is a row-major `ray_table.npz`
- each row is one observation record
- future inverse work can consume those rows and later decide whether to build
  an explicit matrix

So the current design is best described as:

matrix-inspired, measurement-major organization

not:

full doctoral RDF / A matrix reconstruction

## Restricted Information Ladder

The current first-pass presets deliberately encode an information ladder:

- `FP_LOW_INFO_4CAM_16x16`
- `FP_MID_INFO_8CAM_24x24`
- `FP_HIGH_INFO_12CAM_32x32`

This ladder is inspired by the MATLAB package's "more positions x more
directions" logic. It is not claimed to be a one-to-one recreation of the
doctoral thesis's final CCD experiments.

Two thesis-facing placeholders are also retained:

- `CCD560_8CAM_40x40_FOV120`
- `CCD560_12CAM_40x40_FOV120`

These preserve metadata targets but are not the default restricted execution
goal.

## Dataset Contract

`Current/Evaluation/generate_ccd_synthetic_dataset.py` currently generates:

- `ray_table.npz`
- `I_exa.npy`
- `metadata.json`
- `dataset_summary.json`

Optional, explicit opt-in:

- `I_mea_firstpass.npy`

If that optional perturbation path is used, it must be labeled as first-pass
observation perturbation only, not thesis-grade `I_mea`.

## Current Limits

This observation contract does not yet include:

- unpublished effective-direction filtering
- thesis-grade camera response modeling
- scattering-production observation datasets
- final doctoral multi-CCD observation logic
- inverse or reconstruction logic

That boundary is intentional. Restricted Stage 1C remains only the first-pass
observation layer and `I_exa` dataset contract.
