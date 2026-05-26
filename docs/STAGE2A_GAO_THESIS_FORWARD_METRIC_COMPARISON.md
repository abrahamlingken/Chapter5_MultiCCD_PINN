# Gao Thesis vs Chapter5 Forward Metric Comparison

- case: `TH_A_PureAbsorption`
- run_dir: `Results/Chapter5_Forward_Formal/TH_A_PureAbsorption/formal_fixbc2_v16_detector_mainline_parabolicT/seed_000`
- checkpoint: `Results/Chapter5_Forward_Formal/TH_A_PureAbsorption/formal_fixbc2_v16_detector_mainline_parabolicT/seed_000/model_best_by_validation_state_dict.pt`
- model_artifact_type: `state_dict`

## 1. Gao forward-model baseline

| source | metric | value | note |
| --- | --- | ---: | --- |
| Gao thesis Chapter 3 | mean relative error | `0.031% ~ 0.039%` | directional radiance forward baseline |
| Gao thesis Chapter 3 | max relative error | `0.110% ~ 0.130%` | directional radiance forward baseline |

## 2. Chapter5 current same-ray forward metrics

| preset | rays | mean relative error | max relative error | relative RMSE | relative L2 | mean abs diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GI_LOW_INFO_4DET_20x20_FOV120 | 1600 | `2.063%` | `13.140%` | `2.834%` | `2.544%` | `0.007255` |
| GI_MID_INFO_8DET_30x30_FOV120 | 7200 | `3.009%` | `22.600%` | `4.140%` | `3.291%` | `0.007325` |
| GI_HIGH_INFO_12DET_40x40_FOV120_BOUNDARY | 19200 | `3.178%` | `31.050%` | `4.503%` | `3.205%` | `0.007467` |

## 3. Chapter5 aggregate detector-mainline summary

- aggregate mean relative error: `2.750%`
- aggregate max relative error (worst preset): `31.050%`
- aggregate mean relative RMSE: `3.826%`
- aggregate mean relative L2: `3.013%`
- aggregate mean absolute diff: `0.007349`

## 4. Context metrics from the current run

- boundary rmse: `0.017533`
- boundary q95: `0.035321`
- short_path mean_abs_diff: `0.006954`
- random relative_l2: `0.106959`

## 5. Gao inverse-stage reference values

| source | metric | value |
| --- | --- | ---: |
| MATLAB 2D best (39 positions / 321 directions, 3% noise) | mean temperature relative error | `0.1922%` |
| MATLAB 2D best (39 positions / 321 directions, 3% noise) | max temperature relative error | `0.8873%` |
| Thesis 3D multi-CCD (3% noise) | mean temperature relative error | `0.200%` |
| Thesis 3D multi-CCD (3% noise) | max temperature relative error | `5.360%` |

## 6. Assessment

- 当前 Chapter5 same-ray 平均相对误差约为 `2.750%`，约为高包海前向基线均值上限 `0.039%` 的 `70.5` 倍。
- 当前 Chapter5 最坏 preset 的最大相对误差约为 `31.050%`，约为高包海前向基线最大值上限 `0.130%` 的 `238.8` 倍。
- 结论：当前项目已经具备较强的 detector-mainline 前向能力，但若以高包海论文中“前向误差远低于反问题噪声水平”的标准衡量，仍未完全匹配。
