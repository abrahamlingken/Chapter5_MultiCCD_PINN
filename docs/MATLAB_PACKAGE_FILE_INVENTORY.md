# MATLAB Package File Inventory

Local package scanned: `反问题_透射黑体/`

Interpretation boundary:

- This package is directly relevant to the doctoral workflow's measurement and
  inverse-thinking style.
- It is not treated here as the doctoral thesis Chapter 6 final 3D multi-CCD
  production code.
- It is a 2D / graybody / response-matrix / pseudo-inverse prototype package.

## `.m` Files

| file_name | file_type | role_in_matlab_package | key_variables_or_outputs | relevance_to_chapter5 | relevance_to_stage1c_c | transferable_to_python_project? | notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `RD.m` | `.m` | For one detector position plus one direction family, estimate row blocks of a response matrix by reverse Monte Carlo. | `rd`, `p0`, `fip`, `nray`, `ke`, `albedo` | high | high | partial | Most useful as a measurement-organization idea: one observation setting generates many measurement rows. |
| `RDFs.m` | `.m` | Build a larger global response matrix by looping over detector positions and detector directions, then save `rd`. | `rd`, `pdet`, `fipdet`, `RDFs_*.mat` | high | high | yes | Strongest direct inspiration for the Python-side information ladders, including the Stage 1C.C geometry-isolated family. |
| `reconstruction.m` | `.m` | Generate synthetic measurements from a known temperature field, add noise, solve a linear inverse problem, and save error summaries. | `b`, `x=pinv(a)*b`, `re_max`, `re_mean` | high | high | partial | We borrow the synthetic-measurement protocol and explicit noise concept, but not the pseudo-inverse solver. |
| `mean_max.m` | `.m` | Repeat reconstructions across noise levels and summarize mean/max relative error trends. | `re_max`, `re_mean`, `T_inverse`, `re_inverse` | high | high | partial | Directly motivates the geometry-isolated sweep plus the first-pass noise hook. |
| `regular.m` | `.m` | Repair abnormal 2D inverse results by local distance-weighted neighbor regularization. | corrected `x` on a 2D grid | medium | low | no | Inverse-specific cleanup for the MATLAB prototype; not adopted as the Chapter 5 forward/observation route. |
| `regularization.m` | `.m` | 3D distance-weighted regularization prototype for inverse volume cleanup. | corrected 3D `x` | medium | low | partial | Useful as context that the MATLAB codebase also explored 3D inverse cleanup, but Stage 1C.C remains forward-only. |
| `figures.m` | `.m` | Plot error curves for different position/direction configurations. | plotted `re_max` trends | medium | medium | yes | Inspires future Stage 1C/1D reporting plots comparing information density and noise. |
| `test.m` | `.m` | Serial/manual variant of `RD.m` for one response block calculation. | `rd` | low | low | no | Mostly a debugging variant of `RD.m`; no direct need in the current Python route. |

## `.mat` Files

| file_name | file_type | role_in_matlab_package | key_variables_or_outputs | relevance_to_chapter5 | relevance_to_stage1c_c | transferable_to_python_project? | notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `RDFs_4_161.mat` | `.mat` | Saved response matrix for a low-information measurement setting. | `rd` with shape `(2576, 400)` | high | high | yes | Useful as evidence that the MATLAB workflow varies observation density and stores matrix blocks as reusable artifacts. |
| `RDFs_9_161.mat` | `.mat` | Saved response matrix for a medium-low observation setting. | `rd` with shape `(5796, 400)` | high | high | yes | Supports the information-ladder idea transferred to restricted Stage 1C presets. |
| `RDFs_10_81.mat` | `.mat` | Saved response matrix for 10 positions and fewer directions. | `rd` with shape `(3240, 400)` | high | medium | yes | Reinforces that position count and direction count both matter. |
| `RDFs_10_161.mat` | `.mat` | Saved response matrix for 10 positions and more directions. | `rd` with shape `(6440, 400)` | high | medium | yes | Shows a denser direction sampling than `RDFs_10_81.mat`. |
| `RDFs_20_81.mat` | `.mat` | Saved response matrix for more positions and fewer directions. | `rd` with shape `(6480, 400)` | high | medium | yes | Another information-density point in the measurement ladder. |
| `RDFs_20_161.mat` | `.mat` | Saved response matrix for more positions and more directions. | `rd` with shape `(12880, 400)` | high | medium | yes | Supports the idea that more measurement rows generally improve reconstruction behavior. |
| `RDFs_39_161.mat` | `.mat` | Saved response matrix for many positions and moderate direction count. | `rd` with shape `(25116, 400)` | high | high | yes | Useful for understanding how matrix size grows with observation richness. |
| `RDFs_39_321.mat` | `.mat` | Saved response matrix for the densest listed observation setting. | `rd` with shape `(50076, 400)` | high | high | yes | Strongest direct inspiration for a higher-information preset tier. |
| `rdtm50.mat` | `.mat` | Larger saved response matrix artifact. | `rd` with shape `(65044, 2500)` | medium | medium | partial | Suggests a larger-grid / larger-matrix experiment, but the exact context is not documented in the local package. |
| `result_4_161.mat` | `.mat` | Saved error summary for one low-information setting. | `re_max`, `re_mean` shape `(1, 6)` | high | high | yes | Useful as a compact summary-artifact pattern for future Stage 1C sensitivity studies. |
| `result_9_161.mat` | `.mat` | Saved error summary for one observation setting. | `re_max`, `re_mean` shape `(1, 6)` | high | high | yes | Same role as above. |
| `result_10_81.mat` | `.mat` | Saved error summary for one observation setting. | `re_max`, `re_mean` shape `(1, 6)` | high | medium | yes | Same role as above. |
| `result_10_161.mat` | `.mat` | Saved error summary for one observation setting. | `re_max`, `re_mean` shape `(1, 6)` | high | medium | yes | Same role as above. |
| `result_20_81.mat` | `.mat` | Saved error summary for one observation setting. | `re_max`, `re_mean` shape `(1, 6)` | high | medium | yes | Same role as above. |
| `result_20_161.mat` | `.mat` | Saved error summary for one observation setting. | `re_max`, `re_mean` shape `(1, 6)` | high | medium | yes | Same role as above. |
| `result_39_161.mat` | `.mat` | Saved error summary for one observation setting. | `re_max`, `re_mean` shape `(1, 6)` | high | high | yes | Same role as above. |
| `result_39_321.mat` | `.mat` | Saved error summary for the densest observation setting. | `re_max`, `re_mean` shape `(1, 6)` | high | high | yes | Particularly useful for motivating higher-information and noise-aware restricted sweeps in Python. |

## Most Actionable Takeaways For Stage 1C.C

1. The package is organized around measurement richness:
   more positions and/or more directions produce larger response operators and
   better inversion behavior.
2. Synthetic measurement generation is a first-class concept:
   `reconstruction.m` explicitly forms a forward measurement vector before doing
   any inverse work.
3. Noise sensitivity is also first-class:
   `mean_max.m` varies perturbation levels and stores compact summaries.
4. This makes the package especially helpful for Stage 1C.C protocol
   hardening, even though its inverse solver itself is not being ported.
