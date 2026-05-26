# Stage 2B Joint Inverse Detector Ray-Count Sweep
Single-factor sweep: fixed 12 HIGH boundary detector points, fixed FOV120, fixed inverse preset `joint_v67_formal_grid10_reference`; only per-detector direction grid changes.
## Main Metrics
| Direction grid | Rays | Time s | Adam | LBFGS | T relL2 % | T RMSE K | T MAE K | T max K | Ib relL2 % | Measurement relL2 % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20x20 | 4800 | 260.77 | 1200 | 4050 | 1.162 | 19.211 | 13.896 | 61.805 | 9.661 | 2.578 |
| 30x30 | 10800 | 260.71 | 1200 | 4089 | 1.122 | 18.540 | 13.514 | 57.574 | 9.527 | 2.740 |
| 40x40 | 19200 | 261.69 | 1200 | 4077 | 1.166 | 19.276 | 13.993 | 59.499 | 9.851 | 2.711 |
| 50x50 | 30000 | 380.02 | 1200 | 4092 | 1.139 | 18.830 | 13.855 | 58.017 | 9.963 | 2.882 |

## Temperature Error Distribution
| Direction grid | q50 K | q90 K | q95 K | Signed mean K | Recon min K | Recon max K |
|---:|---:|---:|---:|---:|---:|---:|
| 20x20 | 9.198 | 38.457 | 46.208 | -8.122 | 1419.794 | 1803.063 |
| 30x30 | 9.342 | 36.956 | 43.865 | -8.084 | 1419.124 | 1804.929 |
| 40x40 | 9.368 | 38.740 | 45.562 | -8.130 | 1421.258 | 1804.789 |
| 50x50 | 9.814 | 37.007 | 44.342 | -8.101 | 1421.224 | 1806.755 |

## Conclusion
The trend is not monotonic. Increasing detector directions from 20x20 to 40x40 improves the inverse reconstruction, but 50x50 slightly degrades the temperature and Ib metrics under the same optimizer and loss weights. Therefore, more detector rays do not automatically improve the current joint inverse model; after about 40x40, the limiting factor appears to shift from measurement quantity to optimization/loss balancing/regularization.
