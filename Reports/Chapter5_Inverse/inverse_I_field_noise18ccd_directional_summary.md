# 18CCD Forward-PINN Noise Sweep: Inverse I(x,omega) Field Evaluation

Reference: pure_absorption_exact. Grid: 12x12x12, quadrature_order=64, query_count=884736 per seed. Values are mean +/- sample std over 3 training seeds.

| Noise | I relL2 % | I weighted relL2 % | I RMSE | I MAE | neg frac | T RMSE K |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5.237 +/- 0.606 | 4.993 +/- 0.652 | 0.01832 +/- 0.00212 | 0.01479 | 1.56% | 9.832 |
| 5 | 5.262 +/- 0.505 | 4.985 +/- 0.570 | 0.01841 +/- 0.00177 | 0.01478 | 1.71% | 9.489 |
| 10 | 4.715 +/- 0.257 | 4.446 +/- 0.225 | 0.01649 +/- 0.00090 | 0.01328 | 1.73% | 9.040 |
| 15 | 5.008 +/- 0.672 | 4.713 +/- 0.746 | 0.01752 +/- 0.00235 | 0.01405 | 1.65% | 9.072 |
| 20 | 5.414 +/- 1.278 | 5.128 +/- 1.387 | 0.01894 +/- 0.00447 | 0.01494 | 1.72% | 9.573 |
