# Ib Representation Sweep: 18CCD Grid vs MLP 4x64

Fixed factors: TH_A pure absorption, 18CCD ZDIAG020508 30x30, independent ray-integral reference, I-network 4x64 with swish, lambda_ib_smooth=0, Adam 1200 + LBFGS max 4000, three random seeds.

| ib_model | seeds_completed | temperature_rmse_k_mean | temperature_rmse_k_std | temperature_mean_abs_diff_k_mean | temperature_relative_l2_mean | ib_relative_l2_mean | measurement_relative_l2_mean | z_boundary_temperature_mae_k_mean | z_interior_temperature_mae_k_mean | training_seconds_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ib grid 12x12x12 | 3.0000 | 9.0812 | 0.962140 | 7.0167 | 0.005494 | 0.047600 | 0.031473 | 13.009 | 5.8182 | 204.78 |
| Ib MLP 4x64 | 3.0000 | 12.820 | 0.243209 | 8.6007 | 0.007756 | 0.080096 | 0.039676 | 18.075 | 6.7058 | 203.20 |

## Seed Rows

| Ib model | seed | T RMSE (K) | T MAE (K) | T Rel-L2 | Ib Rel-L2 | Measurement Rel-L2 | z-boundary T MAE (K) | LBFGS steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ib grid 12x12x12 | 0.000000 | 10.186 | 7.7026 | 0.006163 | 0.050334 | 0.031481 | 15.251 | 4116.00 |
| Ib grid 12x12x12 | 1.0000 | 8.6295 | 6.8531 | 0.005221 | 0.048963 | 0.032073 | 12.582 | 4125.00 |
| Ib grid 12x12x12 | 2.0000 | 8.4280 | 6.4946 | 0.005099 | 0.043502 | 0.030864 | 11.196 | 4118.00 |
| Ib MLP 4x64 | 0.000000 | 12.663 | 8.6482 | 0.007662 | 0.090501 | 0.043008 | 16.832 | 4112.00 |
| Ib MLP 4x64 | 1.0000 | 13.100 | 8.6823 | 0.007926 | 0.086878 | 0.041200 | 17.948 | 4114.00 |
| Ib MLP 4x64 | 2.0000 | 12.697 | 8.4715 | 0.007682 | 0.062907 | 0.034821 | 19.445 | 4097.00 |

## Interpretation

- Best by mean temperature RMSE: `Ib grid 12x12x12`.
- The MLP source field has many more flexible degrees of freedom than the 12x12x12 grid and is expected to be more vulnerable to inverse-problem non-identifiability.
- Use temperature RMSE, Ib Rel-L2, and z-boundary temperature MAE together when deciding whether the extra flexibility helps or hurts.