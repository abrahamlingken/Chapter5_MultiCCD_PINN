# Joint Inverse Z-Face Detector Sweep

Fixed factors: pure absorption, 30x30 directions per detector, independent ray-integral reference data, v67 inverse settings, I-network 4x64, Ib grid 12x12x12.

| strategy | n_detectors | measurement_count | seeds_completed | temperature_rmse_k_mean | temperature_rmse_k_std | z_boundary_temperature_mae_k_mean | z_interior_temperature_mae_k_mean | ib_relative_l2_mean | measurement_relative_l2_mean | training_seconds_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Z_CENTER_0.5 | 14 | 12600 | 1 | 8.58483 | 0 | 11.1923 | 4.83904 | 0.0399303 | 0.0312098 | 1143.04 |

Interpretation guide:
- Primary metric: temperature_rmse_k_mean; lower is better.
- z_boundary_temperature_mae_k_mean isolates the previous top/bottom z-boundary error bottleneck.
- If measurement_relative_l2_mean worsens slightly while temperature and Ib metrics improve, the added z-face rays are improving identifiability rather than merely overfitting detector data.