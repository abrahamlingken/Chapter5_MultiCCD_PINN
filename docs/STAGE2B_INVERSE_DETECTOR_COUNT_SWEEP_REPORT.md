# Stage 2B Joint Inverse Detector-Count Sweep

Single-factor intent: keep the current inverse preset `joint_v67_formal_grid10_reference`, keep direction resolution at `20x20`, keep FOV120 and 560 nm fixed, and reduce the number of boundary detector points from 12 to 8 and 4.

The newly added presets are balanced subsets of the 12-point HIGH side-face layout:

| Preset | Detector points | Directions per point | Rays |
|---|---:|---:|---:|
| `GI_HIGH_INFO_12DET_20x20_FOV120_BOUNDARY` | 12 | 20x20 | 4800 |
| `GI_HIGH_INFO_8DET_20x20_FOV120_BOUNDARY` | 8 | 20x20 | 3200 |
| `GI_HIGH_INFO_4DET_20x20_FOV120_BOUNDARY` | 4 | 20x20 | 1600 |

## Main Metrics

| Detectors | Rays | Time s | Adam | LBFGS closures | T relL2 % | T RMSE K | T MAE K | T max K | Ib relL2 % | Measurement relL2 % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 4800 | 260.77 | 1200 | 4050 | 1.162 | 19.211 | 13.896 | 61.805 | 9.661 | 2.578 |
| 8 | 3200 | 328.40 | 1200 | 4046 | 1.660 | 27.438 | 19.476 | 94.650 | 11.970 | 2.666 |
| 4 | 1600 | 313.53 | 1200 | 4076 | 1.422 | 23.497 | 16.648 | 67.368 | 10.194 | 1.367 |

## Temperature Error Distribution

| Detectors | T q50 K | T q90 K | T q95 K | Signed mean K | Recon min K | Recon max K |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 9.198 | 38.457 | 46.208 | -8.122 | 1419.794 | 1803.063 |
| 8 | 12.694 | 49.342 | 63.081 | -18.131 | 1346.783 | 1798.287 |
| 4 | 9.325 | 46.816 | 53.378 | -12.729 | 1384.019 | 1800.282 |

## Interpretation

Reducing detector rays from `12*20*20` to `8*20*20` clearly degrades internal reconstruction: temperature relative L2 rises from `1.162%` to `1.660%`, RMSE rises from `19.211 K` to `27.438 K`, and Ib relative L2 rises from `9.661%` to `11.970%`.

The `4*20*20` case is still worse than the 12-detector baseline, but it is better than the 8-detector case in this specific subset design. This should not be interpreted as "4 detectors are generally better than 8 detectors." The reason is geometric: the 4-detector subset keeps the center-layer side-face points, while the 8-detector subset keeps the lower/upper layer points. For the current single-peak parabolic temperature field, the center-layer detector points carry especially strong information about the dominant hot region.

Therefore, the detector count does affect inverse accuracy, but detector placement is coupled to detector count. For formal conclusions, the next more rigorous step would be to repeat several 8-detector and 4-detector balanced subsets, then compare the mean and variance rather than relying on one subset choice.

