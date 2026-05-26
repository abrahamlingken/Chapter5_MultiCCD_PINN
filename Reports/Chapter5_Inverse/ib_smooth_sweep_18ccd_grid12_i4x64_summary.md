# Ib Smoothness Sweep: 18CCD Grid12 I4x64

Fixed factors:

- Case: `TH_A_PureAbsorption`
- Detector preset: `GI_HIGH_INFO_18DET_30x30_FOV120_ZDIAG020508_BOUNDARY`
- Measurement reference: `REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL`
- Noise level: `0.0`
- Inverse quality preset: `joint_v67_formal_grid12_ccd30_i4x64`
- I-network: `4x64`, `swish`
- Ib representation: structured grid, `12x12x12`
- Collocation points: `14336`
- Boundary points: `26624`
- Measurement batch size: `8192`
- Optimizer: Adam `1200` + LBFGS max `4000`
- Seeds per setting: `2`
- Local device: CUDA, `NVIDIA GeForce RTX 4060 Ti`

Only `lambda_ib_smooth` was changed.

## Aggregate Results

| lambda_ib_smooth | seeds | T RMSE mean (K) | T RMSE std (K) | T MAE mean (K) | T Rel-L2 mean | Ib Rel-L2 mean | Measurement Rel-L2 mean | z-boundary T MAE mean (K) | z-boundary T RMSE mean (K) | z-interior T MAE mean (K) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | 2 | **8.3902** | 0.9489 | **6.4650** | **0.005076** | 0.044240 | 0.031471 | **12.000** | **13.836** | 5.3581 |
| `1e-4` | 2 | 8.6875 | 0.8425 | 6.5940 | 0.005256 | **0.043556** | 0.031118 | 13.228 | 14.911 | **5.2672** |
| `2.5e-4` | 2 | 9.5030 | 1.9632 | 7.3181 | 0.005750 | 0.048961 | **0.030872** | 14.307 | 16.204 | 5.9203 |
| `5e-4` | 2 | 9.7972 | 0.5500 | 7.6542 | 0.005928 | 0.053630 | 0.032149 | 14.808 | 16.591 | 6.2235 |

## Seed-Level Results

| lambda_ib_smooth | seed | T RMSE (K) | T MAE (K) | T Rel-L2 | Ib Rel-L2 | Measurement Rel-L2 | z-boundary T MAE (K) | z-interior T MAE (K) | LBFGS logged steps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | 0 | 9.0612 | 6.6529 | 0.005482 | 0.041884 | 0.030881 | 13.148 | 5.3539 | 4098 |
| `0` | 1 | 7.7193 | 6.2772 | 0.004670 | 0.046596 | 0.032060 | 10.851 | 5.3623 | 4101 |
| `1e-4` | 0 | 9.2832 | 6.7933 | 0.005617 | 0.042600 | 0.031678 | 14.390 | 5.2741 | 4137 |
| `1e-4` | 1 | 8.0917 | 6.3946 | 0.004896 | 0.044512 | 0.030558 | 12.066 | 5.2602 | 4113 |
| `2.5e-4` | 0 | 10.891 | 8.1155 | 0.006590 | 0.051135 | 0.030962 | 16.917 | 6.3553 | 4093 |
| `2.5e-4` | 1 | 8.1148 | 6.5206 | 0.004910 | 0.046787 | 0.030781 | 11.698 | 5.4852 | 4099 |
| `5e-4` | 0 | 9.4083 | 6.9664 | 0.005692 | 0.045747 | 0.030989 | 14.233 | 5.5131 | 4108 |
| `5e-4` | 1 | 10.186 | 8.3420 | 0.006163 | 0.061512 | 0.033309 | 15.383 | 6.9338 | 4089 |

## Interpretation

- `lambda_ib_smooth=0` is the best setting for the main target, temperature reconstruction.
- `lambda_ib_smooth=1e-4` gives the lowest Ib Rel-L2, but the gain over `0` is small and does not translate into lower temperature error.
- The previous default `2.5e-4` is still stable, but in this 18CCD configuration it appears slightly over-regularized.
- `5e-4` is too strong for the current 18CCD setup and degrades both temperature and Ib metrics.

Recommended next formal setting for pure-absorption 18CCD inverse reconstruction:

```text
lambda_ib_smooth = 0
```

If the thesis discussion wants a conservative nonzero regularizer, `1e-4` is the only defensible alternative, but current evidence favors removing the Ib smoothness term for the 18CCD case.
