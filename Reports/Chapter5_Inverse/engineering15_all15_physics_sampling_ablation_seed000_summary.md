# Engineering 15CCD Physics-Sampling Ablation

- Fixed detector preset: `GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY`
- Fixed noise model: Gao multiplicative, 80%, `noise_seed=123`
- Fixed measurement weight: `lambda_measurement=20`
- CSV: `Reports\Chapter5_Inverse\engineering15_all15_physics_sampling_ablation_seed000_rows.csv`

## Noise Absorption

| label | n_coll | n_boundary | alpha | norm_ratio | corr | RMSE(Ipred-clean) | RMSE(Ipred-noisy) | T RMSE K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| current | 14336 | 26624 | 0.0144092 | 0.111152 | 0.129025 | 0.00917885 | 0.0818964 | 11.4375 |
| two_thirds | 9557 | 17749 | 0.0136744 | 0.109802 | 0.123908 | 0.00906732 | 0.0819452 | 12.0405 |
| one_third | 4779 | 8875 | 0.016018 | 0.117514 | 0.13573 | 0.00970417 | 0.081823 | 12.977 |
| one_sixth | 2389 | 4437 | 0.0162797 | 0.122892 | 0.131878 | 0.0101483 | 0.0818551 | 16.5888 |
