# Stage 2B Gao-Style CCD Parameter Sweep

This report records the Gao-thesis-inspired detector parameter sweep implemented
for the Chapter 5 pure-absorption inverse problem.

## Sweep Logic

The sweep follows the same ordering used in Gao Baohai's doctoral-thesis
multi-CCD inverse study:

1. Fix the physical model and reconstruction grid.
2. Sweep CCD detector count and placement under measurement-error perturbations.
3. Fix the selected detector placement and sweep per-detector direction resolution.
4. Compare temperature reconstruction metrics, not just measurement fitting.
5. Choose the smallest configuration near the accuracy/stability saturation point.

For this project, the local fast pre-screen uses a pure-absorption response
matrix on the same 10x10x10 blackbody-radiance grid used by the structured
`I_b` inverse model. Measurement noise is multiplicative relative Gaussian
noise, matching the thesis-style measurement-error parameterization.

## Code Changes

- `Current/Configs/detector_presets.py`
  - Added dynamic Gao-style HIGH detector subset parsing.
  - Supported names follow:
    `GI_HIGH_INFO_<N>DET_<LAYER>_<D>x<D>_FOV120_BOUNDARY`.
  - Examples:
    `GI_HIGH_INFO_8DET_LU_40x40_FOV120_BOUNDARY`,
    `GI_HIGH_INFO_4DET_CENTER_30x30_FOV120_BOUNDARY`,
    `GI_HIGH_INFO_12DET_LCU_70x70_FOV120_BOUNDARY`.

- `Current/Evaluation/generate_ccd_synthetic_dataset.py`
  - Removed the static detector whitelist so dynamically generated detector
    presets can be used by the dataset pipeline.

- `Current/Evaluation/run_gao_style_detector_parameter_sweep.py`
  - New sweep driver.
  - Exports raw rows, aggregated metrics, and a Markdown report.
  - Uses ridge-regularized normal-equation solves for stable local response
    matrix pre-screening.

- `Current/Configs/inverse_quality.py`
  - Added `joint_v67_formal_grid10_ccd30_selected`.
  - This preset keeps the v67 inverse training configuration but switches the
    detector preset to `GI_HIGH_INFO_12DET_30x30_FOV120_BOUNDARY`.

## Local Pre-Screen Command

```powershell
python -m Current.Evaluation.run_gao_style_detector_parameter_sweep `
  --grid-shape 10,10,10 `
  --reference-resolution 40 `
  --resolution-candidates 20,30,40,50,60,70 `
  --noise-levels 0,0.005,0.01,0.015,0.02,0.03 `
  --target-noise-level 0.02 `
  --final-validation-noise-level 0.03 `
  --repeats 3 `
  --outdir Artifacts\Gao_Style_Detector_Sweep\TH_A_PureAbsorption_v4_ridge
```

Output files:

- `Artifacts/Gao_Style_Detector_Sweep/TH_A_PureAbsorption_v4_ridge/gao_style_sweep_report.md`
- `Artifacts/Gao_Style_Detector_Sweep/TH_A_PureAbsorption_v4_ridge/gao_style_sweep_aggregate.csv`
- `Artifacts/Gao_Style_Detector_Sweep/TH_A_PureAbsorption_v4_ridge/gao_style_sweep_rows.csv`
- `Artifacts/Gao_Style_Detector_Sweep/TH_A_PureAbsorption_v4_ridge/gao_style_sweep_summary.json`

## Gao-Style Response-Matrix Pre-Screen

Target selection noise: 2%.

### Detector Count And Placement

| Detector preset | Rows | Rank | Condition proxy | T relL2 | T RMSE K | Mean RE | Max RE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `4DET_CENTER_40x40` | 6400 | 1000 | 1.24e4 | 45.213% | 747.479 | 30.098% | 80.889% |
| `4DET_LOWER_40x40` | 6400 | 998 | 7.25e4 | 46.912% | 775.554 | 31.118% | 81.232% |
| `4DET_UPPER_40x40` | 6400 | 998 | 7.25e4 | 46.675% | 771.641 | 30.975% | 81.316% |
| `8DET_CU_40x40` | 12800 | 1000 | 6.31e3 | 27.159% | 449.005 | 12.454% | 80.256% |
| `8DET_LC_40x40` | 12800 | 1000 | 6.31e3 | 29.072% | 480.622 | 13.822% | 80.533% |
| `8DET_LU_40x40` | 12800 | 1000 | 7.44e3 | 30.545% | 504.980 | 15.759% | 81.061% |
| `12DET_LCU_40x40` | 19200 | 1000 | 3.38e3 | 14.998% | 247.954 | 4.557% | 79.125% |

Pre-screen result: the current boundary-detector geometry is not saturated at
8 detectors. The 12-detector LCU layout gives the best conditioning and the
lowest temperature reconstruction errors among the tested placement candidates.

### Direction Resolution

Detector placement fixed to 12DET_LCU. Target selection noise: 2%.

| Direction preset | Rows | Rank | Condition proxy | T relL2 | T RMSE K | Mean RE | Max RE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `12DET_LCU_20x20` | 4800 | 998 | 5.46e3 | 19.720% | 326.012 | 7.251% | 79.683% |
| `12DET_LCU_30x30` | 10800 | 1000 | 5.39e3 | 15.081% | 249.329 | 4.630% | 79.278% |
| `12DET_LCU_40x40` | 19200 | 1000 | 3.38e3 | 14.998% | 247.954 | 4.557% | 79.125% |
| `12DET_LCU_50x50` | 30000 | 1000 | 3.13e3 | 12.311% | 203.534 | 3.308% | 79.020% |
| `12DET_LCU_60x60` | 43200 | 1000 | 3.15e3 | 13.769% | 227.637 | 3.848% | 79.125% |
| `12DET_LCU_70x70` | 58800 | 1000 | 3.39e3 | 13.085% | 216.326 | 3.599% | 79.072% |

Pre-screen result: the response-matrix proxy favors 50x50 at 2% measurement
noise, with 60x60 and 70x70 showing no monotonic improvement. This agrees with
the thesis principle that higher resolution can become redundant rather than
strictly better.

## Full PINN Inverse Cross-Check

The response-matrix pre-screen is a geometry/conditioning tool. The final
choice for this project should use the full joint inverse PINN reconstruction
metrics because the training loss, PDE regularization, `I_b` grid prior, and
measurement fitting alter the effective inverse problem.

Existing local full PINN inverse runs give:

| PINN run | Detector rays | T relL2 | T RMSE K | Mean RE | Max RE | Measurement relL2 |
|---|---:|---:|---:|---:|---:|---:|
| `12DET_20x20` | 4800 | 1.162% | 19.211 | 0.858% | 3.697% | 2.578% |
| `12DET_30x30` | 10800 | 1.122% | 18.540 | 0.835% | 3.444% | 2.740% |
| `12DET_40x40` | 19200 | 1.166% | 19.276 | 0.864% | 3.559% | 2.711% |
| `12DET_50x50` | 30000 | 1.139% | 18.830 | 0.855% | 3.470% | 2.882% |
| `8DET_20x20` | 3200 | 1.660% | 27.438 | 1.209% | 6.467% | 2.666% |
| `4DET_20x20` | 1600 | 1.422% | 23.497 | 1.037% | 4.355% | 1.367% |

Full PINN result: 12 detectors are preferred. Among tested resolutions,
30x30 gives the best current temperature relL2, RMSE, mean relative error, and
maximum relative error. 50x50 is close but more expensive and does not beat
30x30 in the full PINN objective.

## Recommended Configuration

Current pure-absorption PINN inverse recommendation:

- CCD count: 12 boundary detector points.
- CCD placement: LCU, all three HIGH detector layers on each side face.
- Detector points: four side faces with three layer levels at 0.2, 0.5, and 0.8.
- Direction resolution: 30x30 for the current pure-absorption formal PINN inverse.
- Code preset: `joint_v67_formal_grid10_ccd30_selected`.
- Robustness candidate: 40x40 or 50x50 if future noisy/scattering cases require
  extra measurement redundancy and the added ray count is acceptable.

The response-matrix proxy recommends 50x50 under 2% noise, but the full PINN
cross-check recommends 30x30 for the current model. Since the target solver is
the joint inverse PINN, the formal project setting should currently be
12DET_LCU_30x30, with 40x40/50x50 reserved for robustness tests.

## Verification

- `python -m py_compile Current/Configs/detector_presets.py Current/Evaluation/generate_ccd_synthetic_dataset.py Current/Evaluation/run_gao_style_detector_parameter_sweep.py`
- `python -m py_compile Current/Configs/inverse_quality.py Current/Configs/detector_presets.py Current/Evaluation/run_gao_style_detector_parameter_sweep.py`
- `pytest -q tests/test_inverse_quality_presets.py tests/test_boundary_detector_geometry_smoke.py`
- Smoke sweep passed:
  `python -m Current.Evaluation.run_gao_style_detector_parameter_sweep --grid-shape 4,4,4 --reference-resolution 4 --resolution-candidates 4,6 --noise-levels 0,0.02,0.03 --repeats 1`
- Formal local pre-screen completed in about 25 seconds.
- Selected tests: 8 passed, 1 failed because the old smoke forward checkpoint
  `Results/Chapter5_Forward_SlightlyStronger/TH_A/smoke` has been cleaned from
  the workspace; this failure is unrelated to the new detector sweep code.
