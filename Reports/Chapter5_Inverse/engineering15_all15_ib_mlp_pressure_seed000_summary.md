# Engineering 15CCD Ib-MLP Pressure Experiment

- Fixed detector preset: `GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY`
- Fixed noise model: Gao multiplicative, 80%, `noise_seed=123`
- Fixed measurement weight: `lambda_measurement=20`
- Fixed I-network: `4x64`; only `Ib` representation changes.
- CSV: `Reports\Chapter5_Inverse\engineering15_all15_ib_mlp_pressure_seed000_rows.csv`

| label | Ib | alpha | norm_ratio | corr | RMSE(Ipred-clean) | RMSE(Ipred-noisy) | T RMSE K |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| grid_baseline | grid [12, 12, 12] | 0.0144092 | 0.111152 | 0.129025 | 0.00917885 | 0.0818964 | 11.4375 |
| ib_mlp_5x64 | MLP 5x64 | 0.0121158 | 0.101882 | 0.118273 | 0.00841335 | 0.0820051 | 13.5662 |
