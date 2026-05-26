# Joint Inverse I-Network Capacity Sweep

Fixed factors: pure absorption, CCD 12DET 30x30, independent ray-integral reference data, Ib grid 12x12x12, v67 inverse sampling/loss/optimizer settings.

| architecture | seeds_completed | intensity_parameter_count | temperature_rmse_k_mean | temperature_rmse_k_std | temperature_relative_l2_mean | ib_relative_l2_mean | measurement_relative_l2_mean | training_seconds_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4x64 | 3 | 12929 | 17.7594 | 1.44527 | 0.0107451 | 0.0876197 | 0.0267116 | 205.724 |
| 6x64 | 3 | 21249 | 20.386 | 1.34568 | 0.0123343 | 0.105079 | 0.0287174 | 241.014 |
| 6x96 | 3 | 47233 | 19.2849 | 0.480027 | 0.0116681 | 0.106419 | 0.0265295 | 240.354 |
| 8x64 | 3 | 29569 | 20.3225 | 2.70927 | 0.0122959 | 0.106974 | 0.0290821 | 259.712 |

Interpretation guide:
- Primary metric: temperature_rmse_k_mean; lower is better.
- Use temperature_relative_l2_mean and ib_relative_l2_mean to check whether lower RMSE is physically consistent.
- If measurement_relative_l2_mean improves while temperature metrics worsen, the I-network is likely absorbing data/PDE constraints without improving Ib identifiability.