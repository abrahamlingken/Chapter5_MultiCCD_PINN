# Lmea Ablation: lambda_measurement=0

Single-seed controlled ablation. Same TH_A, forward-PINN 18CCD 30x30 measurements, grid12 Ib, I-network 4x64. Only lambda_measurement changes from 1.0 to 0.0. No Ib boundary prior is used.

| Metric | lambda_mea=1 | lambda_mea=0 | Change |
|---|---:|---:|---:|
| Measurement relL2 % | 3.23144 | 96.7697 | x29.95 |
| Ib relL2 % | 4.86581 | 97.0869 | x19.95 |
| Temperature relL2 % | 0.618197 | 18.2272 | x29.48 |
| Temperature RMSE K | 10.2175 | 301.258 | x29.48 |
| Temperature MAE K | 7.59799 | 299.239 | x39.38 |
| Full I relL2 % | 4.71077 | 97.1048 | x20.61 |
| Full I RMSE | 0.0164768 | 0.339642 | x20.61 |

Temperature reconstruction range with lambda_mea=0: 981.69 K to 1429.22 K.
