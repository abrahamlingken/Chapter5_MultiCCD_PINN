# Chapter4 与 Chapter5 前向精度指标对照说明

## 1. 目的

本文档用于回答两个问题：

1. Chapter4 当时是如何判断前向 PINN “训练得好不好”的？
2. 这些指标如何与当前 Chapter5 的精度指标体系对应？

这里的结论基于以下真实文件：

- Chapter4 训练脚本：
  - `../Chapter4_3D_SteadyState/Training/train_3d_multicase.py`
- Chapter4 评估脚本：
  - `../Chapter4_3D_SteadyState/Evaluation/validate_3d_pure_absorption.py`
  - `../Chapter4_3D_SteadyState/Evaluation/validate_pinn_vs_fmc_fixed.py`
  - `../Chapter4_3D_SteadyState/Evaluation/plot_3d_paper_figures.py`
- Chapter4 结果文件：
  - `../Results_3D_CaseA/training_info.json`
  - `../Results_3D_CaseB/training_info.json`
  - `../Results_3D_CaseC/training_info.json`
  - `../Results_3D_Section33/InfoModel.txt`
  - `../Figures_3D_Validation/G_CaseA_Centerline_Data.npz`
  - `../Figures_3D_Validation/G_CaseA_2D_Data.npz`
  - `../Figures_3D/G_centerline_data.npz`

## 2. Chapter4 的指标分成两层

### 2.1 训练阶段指标

Chapter4 在训练阶段主要保存：

- `final_loss`
- `iterations`
- `training_time`
- `n_collocation`
- `n_boundary`

对应结果：

| Case | final_loss | iterations | training_time (s) | n_collocation | n_boundary |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3D_A | 2.0254e-05 | 10643 | 7877.37 | 16384 | 12288 |
| 3D_B | 1.0880e-05 | 8832 | 6612.49 | 16384 | 12288 |
| 3D_C | 4.4993e-05 | 11035 | 8263.56 | 16384 | 12288 |

另一个更旧的汇总文件 `../Results_3D_Section33/InfoModel.txt` 记录的是：

- `L2_norm_test`
- `rel_L2_norm`
- `error_train`
- `error_val`
- `error_test`

但当前该文件里的数值是：

- `L2_norm_test = 0.0`
- `rel_L2_norm = 0.0`
- `error_train = 6.723e-04`

因此它更像早期训练导出格式，不适合拿来作为当前最可信的 Chapter4 精度结论。

### 2.2 后验物理精度指标

Chapter4 真正用于判断“前向结果准不准”的，是 **后验场量对比**，而不是单看训练 loss。

当前可确认的主要口径有两类：

1. **Case A (纯吸收)**：与高精度解析/数值积分参考的 `G` 场对比
2. **Case B / C (散射)**：与 FMC 基准的 `G(x,0.5,0.5)` 中心线对比

也就是说，Chapter4 的主评估对象不是边界方向辐射强度 `I(r_b, s)`，而是：

\[
G(x,y,z)=\int_{4\pi} I(x,y,z,s)\,d\Omega
\]

这是一个角积分后的场量，明显比 Chapter5 当前主验证的 `I(r_b,s)` 更“平滑”。

## 3. Chapter4 真实后验精度结果

### 3.1 Case A：纯吸收，中心线与中心截面 `G`

基于 `../Figures_3D_Validation/G_CaseA_Centerline_Data.npz` 与 `G_CaseA_2D_Data.npz` 计算得到：

#### 中心线 `G(x,0.5,0.5)`

| 指标 | 数值 |
| --- | ---: |
| Relative L2 (%) | 0.9390 |
| RMSE | 3.8414e-03 |
| Mean Abs Diff | 1.9084e-03 |
| Max Abs Diff | 1.7338e-02 |
| Mean Signed Diff | -3.8322e-04 |
| Q95 Abs Diff | 6.7665e-03 |

#### 中心截面 `G(x,y,0.5)`

| 指标 | 数值 |
| --- | ---: |
| Relative L2 (%) | 0.5972 |
| RMSE | 1.0949e-03 |
| Mean Abs Diff | 6.5664e-04 |
| Max Abs Diff | 1.5545e-02 |
| Mean Signed Diff | -1.8740e-05 |
| Q95 Abs Diff | 1.5843e-03 |

这说明 Chapter4 在 **纯吸收角积分场量 `G`** 上的精度非常高，已经到亚百分比到 1% 量级。

### 3.2 Case B / Case C：PINN vs FMC 中心线 `G`

基于 `../Figures_3D/G_centerline_data.npz` 与 `../Solvers/MC/MC3D_Results/FMC_G_3D_Case{B,C}_FIXED_HighStats.npy`，按照 `validate_pinn_vs_fmc_fixed.py` 的修正口径计算：

#### Case B (各向同性散射)

| 指标 | 数值 |
| --- | ---: |
| Relative L2 (%) | 6.3824 |
| RMSE | 4.6700e-02 |
| Mean Abs Diff | 3.8698e-02 |
| Max Abs Diff | 1.0745e-01 |
| Mean Signed Diff | 1.4951e-02 |
| Q95 Abs Diff | 7.9125e-02 |
| FMC Center Value | 1.54028 |
| PINN Center Value | 1.64678 |

#### Case C (前向散射)

| 指标 | 数值 |
| --- | ---: |
| Relative L2 (%) | 11.0348 |
| RMSE | 6.4230e-02 |
| Mean Abs Diff | 5.0020e-02 |
| Max Abs Diff | 1.6441e-01 |
| Mean Signed Diff | -5.0020e-02 |
| Q95 Abs Diff | 1.5500e-01 |
| FMC Center Value | 1.25452 |
| PINN Center Value | 1.22538 |

这说明 Chapter4 在散射案例上的口径更像：

- 中心线 1D `G`
- PINN 与 Monte Carlo benchmark 对比
- 指标以 `Relative L2 (%)` 和 `Max Absolute Error` 为主

## 4. Chapter4 与 Chapter5 当前指标体系的关键区别

### 4.1 评估对象不同

**Chapter4**

- 主看 `G(x,y,z)` 或 `G(x,0.5,0.5)`
- 是角积分量
- 更平滑、更容易“看起来很准”

**Chapter5**

- 当前主看 `I(r_b, s)`
- 是边界方向观测量
- 对边界条件、short-path、near-tangent、boundedness 都更敏感

### 4.2 参考基准不同

**Chapter4**

- Case A：高精度解析/数值积分 `G`
- Case B/C：FMC benchmark 的 `G`

**Chapter5**

- 直接使用 same-ray independent reference
- 当前主 benchmark 是 `TH_A_PureAbsorption`
- 直接对比 raw `I(r_b,s)`，不是先角积分成 `G`

### 4.3 指标层级不同

**Chapter4 典型指标**

- `final_loss`
- `Relative L2 (%)`
- `Max Absolute Error`
- 中心值对比
- 中心线 / 中心截面误差图

**Chapter5 当前典型指标**

- `inflow_boundary_mean/rmse/q95`
- `short_path mean_abs_diff`
- `LOW/MID/HIGH relative_l2`
- `LOW/MID/HIGH mean_abs_diff`
- `negative_fraction`
- `fraction_above_1`
- `random_validation relative_l2`
- `micro-ray` 分类型误差

## 5. 如何建立 Chapter4 与 Chapter5 的可比关系

最重要的对应关系如下：

| Chapter4 指标 | Chapter5 当前最接近的对应项 | 备注 |
| --- | --- | --- |
| `G(x,0.5,0.5)` Relative L2 (%) | `G centerline relative_l2` | 最接近的 Chapter4 可比口径 |
| `G(x,y,0.5)` Relative L2 (%) | `G midplane relative_l2` | 都是内部角积分量 |
| PINN vs FMC `G` centerline Relative L2 (%) | `LOW/MID/HIGH relative_l2` 仅“趋势可比” | 但 Chapter5 是 raw `I(r_b,s)`，更严格 |
| `Max Absolute Error` | `max_abs_diff` / `q95_abs_diff` | 只可作误差幅度参考 |
| 中心值对比 | short-path / centerline / representative ray diagnostics | Chapter5 没有同一个单点中心值口径 |

## 6. 最重要的结论

### 结论 1

**Chapter4 看起来更“准”，一个重要原因是它常用的主验证对象是角积分量 `G`，而不是 Chapter5 现在直接验证的边界方向强度 `I(r_b,s)`。**

### 结论 2

**Chapter4 的纯吸收 Case A 在 `G` 的中心线和中心截面上精度确实非常高，Relative L2 已经在 1% 左右甚至更低。**

### 结论 3

**Chapter4 的散射案例 B/C 不是都像纯吸收 Case A 那么“接近精确”，它们对 FMC benchmark 的中心线 Relative L2 大约是 6.38% 和 11.03%。**

### 结论 4

如果要和 Chapter5 做公平对比，最合适的策略不是直接拿：

- Chapter4 的 `G` Relative L2
- 去和 Chapter5 的 same-ray raw `I(r_b,s)` relative L2

硬比大小。

更公平的做法是：

1. Chapter4 对 Chapter5：
   - 先用 `G` 口径对比 `G`
2. Chapter5 自身：
   - 继续保留更严格的 `I(r_b,s)` same-ray、boundary、micro-ray、random validation 体系

也就是说：

**Chapter4 的指标体系更像“角积分场量精度验证”，Chapter5 的指标体系更像“观测层方向辐射精度验证”。**

## 7. 建议后续比较方式

建议今后固定采用两层对比：

### 层 1：宽口径可比

- Chapter4 `G centerline / G midplane`
- Chapter5 `G centerline / G midplane`

这层用于说明：
**Chapter5 在 Chapter4 熟悉的场量口径下，当前能做到什么精度。**

### 层 2：严格观测口径

- Chapter5 `boundary inflow`
- `short_path`
- `LOW/MID/HIGH same-ray`
- `micro-ray`
- `random validation`

这层用于说明：
**为什么 Chapter5 看起来更难，以及为什么它现在还不能简单用 Chapter4 那种“一个 Relative L2”来概括。**

