# Joint Inverse Z-Face Detector Sweep

Fixed factors: pure absorption, 30x30 directions per detector, independent ray-integral reference data, v67 inverse settings, I-network 4x64, Ib grid 12x12x12.

| strategy | n_detectors | measurement_count | seeds_completed | temperature_rmse_k_mean | temperature_rmse_k_std | z_boundary_temperature_mae_k_mean | z_interior_temperature_mae_k_mean | ib_relative_l2_mean | measurement_relative_l2_mean | training_seconds_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Z_CENTER_0.5 | 14 | 12600 | 3 | 9.86909 | 0.806697 | 12.3699 | 6.94181 | 0.0592129 | 0.0286272 | 216.664 |
| Z_DIAG_0.2_0.8 | 16 | 14400 | 3 | 13.139 | 1.24267 | 25.733 | 5.60386 | 0.0642223 | 0.0326516 | 239.862 |
| Z_DIAG_0.2_0.5_0.8 | 18 | 16200 | 3 | 9.45292 | 1.42235 | 14.1713 | 5.96649 | 0.0499712 | 0.0315509 | 234.959 |

Interpretation guide:
- Primary metric: temperature_rmse_k_mean; lower is better.
- z_boundary_temperature_mae_k_mean isolates the previous top/bottom z-boundary error bottleneck.
- If measurement_relative_l2_mean worsens slightly while temperature and Ib metrics improve, the added z-face rays are improving identifiability rather than merely overfitting detector data.