# Inverse I Field: Ib Boundary Prior Comparison

Reference: pure_absorption_exact. Evaluation grid: 12x12x12, quadrature_order=64, query_count=884736 per seed.

| group | seeds | I relL2 % | weighted I relL2 % | I RMSE | I MAE | T RMSE K |
|---|---:|---:|---:|---:|---:|---:|
| baseline_no_Ib_boundary_prior | 3 | 4.647 +/- 0.185 | 4.277 +/- 0.291 | 0.01625 | 0.01276 | 8.138 |
| all_faces_1536_lambda1 | 3 | 4.400 +/- 0.276 | 4.154 +/- 0.305 | 0.01539 | 0.01194 | 5.622 |

I relL2 drops by 0.247 percentage points (5.3% relative).
