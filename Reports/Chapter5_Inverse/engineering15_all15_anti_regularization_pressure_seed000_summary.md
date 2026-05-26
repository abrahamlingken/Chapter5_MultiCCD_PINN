# Engineering 15CCD Anti-Regularization Pressure Summary

- Detector preset: `GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY`
- Noise model: Gao multiplicative, 80%, `noise_seed=123`
- Diagnostic target: whether `Ipred` learns `Imea - Iclean`.
- CSV: `Reports\Chapter5_Inverse\engineering15_all15_anti_regularization_pressure_seed000_rows.csv`

| label | I net | weights (mea/pde/bc/neg) | samples (coll/bc) | alpha | norm_ratio | corr | RMSE clean | RMSE noisy | noise floor | T RMSE K |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_physics_grid_i4x64 | 4x64 | 20/0.25/0.5/0.05 | 14336/26624 | 0.0144092 | 0.111152 | 0.129025 | 0.00917885 | 0.0818964 | 0.082579 | 11.4375 |
| full_physics_ib_mlp_i4x64 | 4x64 | 20/0.25/0.5/0.05 | 14336/26624 | 0.0121158 | 0.101882 | 0.118273 | 0.00841335 | 0.0820051 | 0.082579 | 13.5662 |
| bc_only_i4x64_lmea20_noise80_gao | 4x64 | 20/0/0.5/0 | 128/26624 | 0.022 | 0.14897 | 0.147148 | 0.0123018 | 0.0816736 | 0.082579 | 76.8161 |
| lmea1e4_fullphys_i4x64_lmea10000_noise80_gao | 4x64 | 10000/0.25/0.5/0.05 | 14336/26624 | 0.0186834 | 0.138262 | 0.134544 | 0.0114175 | 0.081822 | 0.082579 | 43.2795 |
| no_phys_i4x64_lmea20_noise80_gao | 4x64 | 20/0/0/0 | 128/96 | 0.0266048 | 0.163377 | 0.162361 | 0.0134915 | 0.0814768 | 0.082579 | 76.8161 |
| no_phys_i8x128_lmea20_noise80_gao | 8x128 | 20/0/0/0 | 128/96 | 0.060119 | 0.245051 | 0.245024 | 0.020236 | 0.0800553 | 0.082579 | 76.8161 |
| pde_only_i4x64_lmea20_noise80_gao | 4x64 | 20/0.25/0/0 | 14336/96 | 0.0135158 | 0.106571 | 0.126214 | 0.00880055 | 0.0819293 | 0.082579 | 11.1248 |
