# Activation Sweep: 18CCD Grid12 I4x64 IbSmooth0

Fixed factors: TH_A pure absorption, 18CCD ZDIAG020508 30x30, independent ray-integral reference, I-network 4x64, Ib grid 12x12x12, lambda_ib_smooth=0, 3 seeds.

| activation | seeds_completed | temperature_rmse_k_mean | temperature_rmse_k_std | temperature_mean_abs_diff_k_mean | temperature_relative_l2_mean | ib_relative_l2_mean | measurement_relative_l2_mean | z_boundary_temperature_mae_k_mean | z_interior_temperature_mae_k_mean | training_seconds_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| swish | 3.0000 | 8.2040 | 1.1877 | 6.2538 | 0.004964 | 0.043723 | 0.033406 | 11.615 | 5.1816 | 193.30 |
| tanh | 3.0000 | 9.9587 | 0.992419 | 8.5761 | 0.006025 | 0.081701 | 0.034515 | 12.925 | 7.7063 | 172.12 |

## Seed Rows

| activation | seed | T RMSE (K) | T MAE (K) | T Rel-L2 | Ib Rel-L2 | Measurement Rel-L2 | z-boundary T MAE (K) | LBFGS steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| swish | 0.000000 | 8.8652 | 6.3195 | 0.005364 | 0.038303 | 0.031868 | 13.134 | 4099.00 |
| swish | 1.0000 | 8.9139 | 7.1961 | 0.005393 | 0.054419 | 0.034036 | 13.206 | 4108.00 |
| swish | 2.0000 | 6.8328 | 5.2459 | 0.004134 | 0.038448 | 0.034314 | 8.5043 | 4129.00 |
| tanh | 0.000000 | 11.062 | 9.5255 | 0.006693 | 0.092022 | 0.035101 | 15.615 | 4088.00 |
| tanh | 1.0000 | 9.1398 | 7.8823 | 0.005530 | 0.073680 | 0.035362 | 11.377 | 4096.00 |
| tanh | 2.0000 | 9.6738 | 8.3204 | 0.005853 | 0.079400 | 0.033082 | 11.783 | 4080.00 |

## Interpretation

- Best activation by mean temperature RMSE: `swish`.
- Use temperature RMSE and z-boundary temperature MAE as primary metrics because the current bottleneck is temperature reconstruction near z=0/1 boundaries.
- Measurement Rel-L2 is a diagnostic, not the final selection criterion.