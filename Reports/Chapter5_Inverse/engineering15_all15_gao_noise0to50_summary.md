# Engineering 15CCD All15 Gao-Style Noise Sweep 0-50 Plus 80/100 Summary

Generated: 2026-05-25

## Completion

- Results root: `Results/Chapter5_Inverse_Engineering15_All15_GaoNoise0to50`
- Main master log: `docs/logs/run_joint_inverse_engineering15_all15_gao_noise0to50_20260525_180140.master.log`
- Append master log: `docs/logs/run_joint_inverse_engineering15_all15_gao_noise80_100_append_20260525_195320.master.log`
- Detector preset: `GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY`
- Reference: `REF_FORWARD_PINN_DATASET`
- Noise model: `gao_multiplicative`
- Noise levels: 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, plus appended 80 and 100
- Seeds per level: 3
- Expected runs: 39
- Completed summaries: 39
- Main sweep completion time: 2026-05-25 19:18:21
- Main sweep elapsed time: 01:16:41
- Append completion time: 2026-05-25 20:07:14
- Append elapsed time: 00:13:53

Note: some `joint_inverse_summary.json` files contain a mojibake Windows path string that is not accepted by PowerShell `ConvertFrom-Json`. The numerical aggregation below was extracted from the summary text fields directly.

## Aggregate Metrics

| Gao noise label (%) | N | measurement noise rel-L2 mean | T RMSE mean (K) | T RMSE std (K) | T rel-L2 mean | T MAE mean (K) | T max AE mean (K) | Ib rel-L2 mean | measurement fit rel-L2 mean |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3 | 0.000000 | 13.8696 | 0.8294 | 0.008392 | 9.8351 | 55.1495 | 0.078750 | 0.031233 |
| 5 | 3 | 0.019278 | 14.5292 | 0.8627 | 0.008791 | 10.3334 | 56.5635 | 0.081064 | 0.036932 |
| 10 | 3 | 0.038556 | 14.5071 | 1.1943 | 0.008777 | 10.3834 | 56.8589 | 0.082507 | 0.050247 |
| 15 | 3 | 0.057835 | 14.7465 | 0.3357 | 0.008922 | 10.6007 | 56.4708 | 0.083821 | 0.065523 |
| 20 | 3 | 0.077113 | 14.7444 | 1.0929 | 0.008921 | 10.7245 | 57.4108 | 0.086385 | 0.082975 |
| 25 | 3 | 0.096391 | 14.5846 | 0.5159 | 0.008824 | 10.4775 | 56.7462 | 0.081964 | 0.100490 |
| 30 | 3 | 0.115669 | 14.8274 | 1.6904 | 0.008971 | 10.6886 | 58.8154 | 0.084480 | 0.118631 |
| 35 | 3 | 0.134947 | 15.0550 | 1.6953 | 0.009109 | 10.8125 | 57.2754 | 0.084735 | 0.136738 |
| 40 | 3 | 0.154225 | 14.7112 | 1.4255 | 0.008901 | 10.6034 | 57.1554 | 0.083940 | 0.154857 |
| 45 | 3 | 0.173504 | 15.1756 | 0.5506 | 0.009182 | 10.9700 | 55.8812 | 0.085553 | 0.172686 |
| 50 | 3 | 0.192782 | 14.4318 | 1.8103 | 0.008732 | 10.3250 | 57.4872 | 0.085232 | 0.190796 |
| 80 | 3 | 0.308451 | 14.6429 | 1.1534 | 0.008859 | 10.4999 | 58.3605 | 0.085339 | 0.294304 |
| 100 | 3 | 0.385564 | 15.2152 | 1.9155 | 0.009206 | 11.1921 | 57.3039 | 0.090358 | 0.358228 |

## Interpretation

1. The injected measurement perturbation scales correctly. The measured relative L2 between noisy and clean measurements grows from 0 to 0.3856 as the Gao noise label increases from 0% to 100%. This is consistent with the Gao convention `I_mea = I_exa * (1 + mu * sigma / 2.576)`, where the 50%, 80%, and 100% labels correspond to actual standard deviations of about 19.4%, 31.1%, and 38.8%, respectively.

2. Temperature reconstruction is still only moderately affected even after appending 80% and 100%. The zero-noise mean T RMSE is 13.87 K. The 80% and 100% labels give 14.64 K and 15.22 K, respectively. Thus even the 100% Gao label raises mean T RMSE by about 1.35 K, or roughly 9.7%, relative to the zero-noise case.

3. The error is not strictly monotonic in the noise label. The 80% label has lower mean T RMSE than 45%, while the 100% label is close to the 45% level and becomes the largest mean value in the expanded table. With only three seeds per level and seed-level standard deviations up to about 1.9 K, these reversals should be interpreted as stochastic variability rather than a physical improvement caused by stronger noise.

4. The `Ib` reconstruction metric changes mildly up to 80%, then shows a small rise at 100%. Mean `Ib` relative L2 stays near 0.079-0.086 from 0% to 80%, and reaches 0.0904 at 100%. This indicates that the recovered blackbody radiance field is not strongly destabilized, although the highest tested noise level starts to show a measurable degradation.

5. Measurement fit relative L2 increases almost linearly with the injected noise level, from 0.031 at zero noise to 0.191, 0.294, and 0.358 at the 50%, 80%, and 100% labels. The nonzero baseline at 0% reflects inverse model/data-fit approximation error against the forward-PINN measurement dataset, not measurement noise.

6. For thesis writing, the result should be described as noise-robust under the current Engineering 15CCD all-camera observation setting, not as noise improving the reconstruction. The all-15CCD geometry supplies 13,500 rays, the true temperature field is smooth and low-dimensional, and the inverse PINN is constrained by the RTE residual and cold-boundary physics; these factors make random independent measurement perturbations partly average out.
