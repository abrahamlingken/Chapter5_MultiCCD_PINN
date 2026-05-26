# 论文第四章与第五章重写交接说明：旧论文草稿 vs 当前重建项目

生成日期：2026-05-25  
项目目录：`C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN`

## 0. 给后续 Chat 的使用说明

本文件用于帮助后续 Chat 快速理解：当前 `Chapter5_MultiCCD_PINN` 项目并不是早期毕业论文草稿中第四章、第五章内容的简单延续，而是围绕热辐射温度场、CCD 边界方向观测和 PINN 反演重新构建的一套新工作。

请后续协助撰写论文时务必遵守以下原则：

1. 不要先入为主地认为当前项目等于旧论文草稿中的第四章和第五章。
2. 旧论文草稿只能作为“原始写作框架”和“对比对象”，不能直接复用其中的物理模型、实验结果和结论。
3. 当前论文第四章和第五章需要围绕当前代码、当前结果和当前实验设计重新组织。
4. 若需要引用数值结果，应优先从当前 `Current/`、`Reports/`、`Results/`、`docs/figures/` 和 `docs/logs/` 中核对，不应直接沿用旧 PDF 中的数值。
5. 当前工作区可能存在大量未提交改动和实验输出，除非用户明确要求，不要回退、覆盖或清理已有文件。

## 1. 主要资料来源

### 1.1 旧论文草稿

- `凌肯毕业论文v1.0.pdf`
- `Artifacts/ThesisDraft_Text/lingken_thesis_v1_text.txt`

旧论文标题为“基于 PINN 的辐射传输方程求解与红外辐射特性反演”。其中第四章和第五章的旧结构大致为：

- 第四章：基于 PINN 的三维空间辐射传输问题求解。
- 第五章：辐射反问题恢复能力与精度分析。

### 1.2 当前项目核心代码

- `Current/EquationModels/RadTrans3D_ThermalSingleBand.py`
- `Current/EquationModels/RadTrans3D_ThermalInverseJoint.py`
- `Current/Models/joint_inverse_fields.py`
- `Current/Training/train_3d_thermal_forward.py`
- `Current/Training/train_3d_thermal_inverse_joint.py`
- `Current/Training/inverse_joint_helpers.py`
- `Current/Configs/detector_presets.py`
- `Current/Configs/inverse_quality.py`
- `Current/Utils/inverse_measurement_io.py`
- `Current/Observation/noise_models.py`

### 1.3 当前项目已有报告

- `Reports/Chapter4_Rebuild/current_forward_vs_thesis_chapter4_model_comparison.md`
- `Reports/Chapter5_Inverse/ccd_config_sweep_0noise_18pool_grid12_i4x64_ibsmooth0_summary.md`
- `Reports/Chapter5_Inverse/ccd_config_forwardpinn_noise_sweep_18pool_grid12_i4x64_ibsmooth0_summary.md`
- `Reports/Chapter5_Inverse/zface_sweep_pure_absorption_grid12_i4x64_summary.md`
- `docs/STAGE2A_CHAPTER4_FORWARD_METRIC_COMPARISON_REPORT.md`
- `docs/STAGE2A_CHAPTER4_CASEA_VS_CHAPTER5_BOUNDARY_DIRECTIONAL_COMPARISON.md`
- `docs/STAGE2B_GAO_STYLE_CCD_PARAMETER_SWEEP_REPORT.md`

## 2. 总体判断

当前项目不是旧论文第四章、第五章的“补充实验版”，而是研究对象、物理源项、观测系统、反演未知量、训练流程和结果图表都明显重构过的新版本。

最核心的变化是：

- 旧第四章研究的是人工局部等效体源 `SE(r)` 驱动的三维 RTE 正问题。
- 当前第四章应重写为温度场 `T(x,y,z)` 通过黑体辐射 `Ib(T)` 产生热发射源项的单波段热辐射正问题。
- 旧第五章研究的是观测信息逐步退化条件下，PINN 对等效源项 `q`、温度场 `T` 和吸收系数场 `κ` 的恢复能力。
- 当前第五章应重写为多 CCD 边界方向辐射观测驱动下，PINN 联合恢复方向辐射强度 `I(x,s)` 与黑体辐射场 `Ib(x)`，并由 `Ib` 反推温度场 `T` 的问题。

因此，论文中第四章和第五章不能只替换图表，应整体重写论证链条。

## 3. 旧论文草稿第四章内容概括

旧第四章题为“基于 PINN 的三维空间辐射传输问题求解”。其主要任务是在第 2 章统一 PINN-RTE 框架和第 3 章一维验证基础上，把 PINN 推广到三维稳态辐射传输问题。

### 3.1 旧第四章物理模型

计算域为单位立方体或边长为 `L` 的三维立方体：

```text
Omega = [0,L]^3
```

控制方程为三维稳态 RTE：

```text
s · grad I(r,s) + beta I(r,s)
  = sigma_s/(4*pi) * integral Phi(s,s') I(r,s') dOmega' + SE(r)
```

其中：

- `I(r,s)` 为方向辐射强度。
- `beta = kappa + sigma_s` 为消光系数。
- `SE(r)` 是旧第四章人为设定的等效体源项。
- 边界条件为真空冷入射边界：入射方向 `s·n < 0` 上 `I=0`。

### 3.2 旧第四章源项设定

旧第四章的核心源项是局部球形支撑源：

```text
SE(r) = max(0, 1 - 5R),    R = ||r - rc||
rc = (0.5, 0.5, 0.5)
```

该源项仅在 `R < 0.2` 的局部球形区域内非零，从中心向外线性衰减。

旧论文明确强调“源项解耦”：即不采用 `kappa * Ib(T)` 作为发射项，而是人为固定 `SE(r)`，使改变 `kappa`、`sigma_s` 或 `g` 时，热源位置、形状和强度保持不变，从而单独考察吸收和散射机制对辐射传输的影响。

### 3.3 旧第四章工况

旧第四章包含三类三维工况：

| 工况 | 参数 | 目的 |
|---|---|---|
| Case 3D_A | `kappa=5.0, sigma_s=0.0` | 纯吸收，检验局部热源、输运和真空边界 |
| Case 3D_B | `kappa=0.5, sigma_s=4.5, g=0.0` | 各向同性散射，考察漫射化 |
| Case 3D_C | `kappa=0.5, sigma_s=4.5, g=0.8` | 强前向散射，考察穿透增强和拖尾结构 |

### 3.4 旧第四章训练与验证

旧第四章网络通常描述为：

- 输入：`(x,y,z,theta,phi)`。
- 输出：`I(r,s)`。
- 网络：10 层，每层 256 神经元。
- 激活函数：Swish。
- 训练：Adam + L-BFGS。
- 采样：50/50 分层重要性采样，一半全域覆盖，一半集中于中心热源附近。
- 方向积分：旧论文文字中写到 `32 x 64 = 2048` 个方向，但当前工作区中旧代码与后处理存在不同口径，需要重新核实后再写入最终论文。

旧第四章的主要验证对象是角积分入射辐射：

```text
G(r) = integral_4pi I(r,s) dOmega
```

纯吸收 Case 3D_A 使用特征线/光线积分参考解；散射 Case 3D_B 和 Case 3D_C 使用 MC/RMC 或 FMC 统计基准。

旧第四章图表主要包括：

- 纯吸收中心线 `G(x,0.5,0.5)` 对比。
- 纯吸收中截面 `G(x,y,0.5)` 对比。
- 各向同性散射中心线和截面 `G` 对比。
- 强前向散射中心线和截面 `G` 对比。
- 三维入射辐射 `G(x,y,z)` 可视化。

## 4. 当前项目第四章应写成什么

当前项目的前向模型位于：

```text
Current/EquationModels/RadTrans3D_ThermalSingleBand.py
```

当前前向模型不是旧的人工源项模型，而是单波段热辐射 RTE：

```text
s · grad I_lambda + (kappa_lambda + sigma_s_lambda) I_lambda
  = kappa_lambda * I_b,lambda(T)
    + sigma_s_lambda/(4*pi) * integral Phi(s,s') I_lambda(s') dOmega'
```

其中：

- `T(x,y,z)` 是给定温度场。
- `I_b,lambda(T)` 是单波段黑体辐射强度。
- 发射源项为 `kappa_lambda * I_b,lambda(T)`。
- 当前模型把热辐射源项与温度场、吸收系数联系起来，更适合作为第五章温度反演的正问题基础。

当前默认温度场为抛物型单峰分布：

```text
T(x,y,z) = 1800 - 600 * ((x-0.5)^2 + (y-0.5)^2 + (z-0.5)^2)
```

因此，当前第四章应围绕“温度场驱动的热辐射正问题”组织，而不是“局部球形等效源项”。

### 4.1 当前第四章与旧第四章的关键差异

| 维度 | 旧第四章 | 当前项目 |
|---|---|---|
| 源项 | 人工局部体源 `SE(r)` | 热辐射源项 `kappa * Ib(T)` |
| 温度场作用 | 不是第四章核心变量 | 是发射源项的物理来源 |
| 源项与 `kappa` | 刻意解耦 | 物理上绑定 |
| 主要物理解释 | 局部热源可见性、热源边界高梯度 | 温度场分布、黑体发射、吸收/散射传输 |
| 采样策略 | 中心热源区域加密 | Sobol 全域采样 + 平衡入射边界采样 |
| 验证对象 | 主要是 `G(x,y,z)` | `I(x,s)`、`G(x,y,z)`、CCD 射线 |
| 与第五章衔接 | 提供一般三维 forward solver | 直接生成第五章 CCD 反演观测 |

### 4.2 当前第四章可保留的旧内容

以下内容可以保留或改写使用：

- 三维 RTE 基本形式。
- 真空冷入射边界条件。
- HG 散射相函数。
- Case A/B/C 或 TH_A/TH_B/TH_C 的介质参数思想。
- 纯吸收、各向同性散射、强前向散射由简到繁的验证逻辑。
- PINN 连续场表达与后处理优势的总体讨论。

### 4.3 当前第四章必须重写的内容

以下内容不能直接沿用：

- `SE(r)=max(0,1-5R)` 作为当前物理源项。
- “源项与吸收系数解耦”的论述。
- “局部热源边界导致高梯度误差”的全部解释。
- 旧第四章中围绕局部球形热源可见性的结果分析。
- 旧第四章中未经当前结果核实的训练参数、方向离散数和误差数值。
- 只用 `G` 场验证 forward 准确性的评价体系。

### 4.4 当前第四章建议结构

建议新第四章结构如下：

```text
第 4 章 面向温度场重建的三维热辐射正问题 PINN 建模与验证

4.1 三维单波段热辐射传输模型
    4.1.1 控制方程与边界条件
    4.1.2 温度场与黑体辐射源项
    4.1.3 纯吸收与散射工况设置

4.2 PINN 正问题求解方法
    4.2.1 网络输入输出与方向参数化
    4.2.2 残差损失、边界损失与非负约束
    4.2.3 空间-方向采样与边界平衡采样

4.3 纯吸收工况验证
    4.3.1 特征线积分参考解
    4.3.2 全域方向辐射强度 I(x,s) 对比
    4.3.3 入射辐射 G 与典型截面对比
    4.3.4 CCD 观测射线精度验证

4.4 散射工况扩展验证
    4.4.1 各向同性散射
    4.4.2 强前向散射
    4.4.3 散射模型对反演观测生成的意义

4.5 本章小结：从热辐射正问题到 CCD 反演观测
```

## 5. 旧论文草稿第五章内容概括

旧第五章题为“辐射反问题恢复能力与精度分析”。其基本逻辑是按照观测信息从充分到受限、问题从简单到复杂逐步递进。

### 5.1 旧第五章三级验证体系

旧第五章包含三层反问题：

1. 基于体内角积分观测的 `interior-G` 受控简化基准。
2. 基于边界角积分观测的 `boundary-G` 过渡基准。
3. 基于有限视角边界方向辐射强度观测的复杂工程案例。

### 5.2 旧第五章第一层：体内角积分观测恢复等效源项

旧第五章首先研究：

```text
观测量：体内 G(x,y,z)
未知量：单峰等效源项 q(x,y,z)
吸收系数：已知
```

目标是证明在高信息量体内观测条件下，PINN 可以恢复平滑单峰等效源项。

旧图包括：

- `q` 场中截面参考解、预测解、误差。
- `G` 场中截面参考解、预测解、误差。
- `q` 与 `G` 的中心线对比。

### 5.3 旧第五章第二层：边界角积分观测恢复等效源项

第二层把观测从体内 `G` 退化为边界 `G_b`：

```text
观测量：六个边界面上的边界角积分量 Gb
未知量：单峰等效源项 q(x,y,z)
```

旧论文的核心观点是：

- 边界观测可以拟合得较好。
- 但内部等效源项不一定能唯一、高精度恢复。
- 这体现了边界反问题的病态性和信息压缩。

### 5.4 旧第五章第三层：有限视角方向辐射强度下的复杂联合反演

旧第五章最后转向复杂工程案例：

```text
观测量：有限视角边界方向辐射强度
未知量：温度场 T(x,y,z) 和吸收系数场 kappa(x,y,z)
```

旧论文重点讨论：

- 温度场三中面重建。
- 吸收系数场三中面重建。
- 温度场和吸收系数场中心线对比。
- 局部热点和双峰结构被压平。
- `T` 与 `kappa` 存在补偿耦合。
- PINN 对局部高频结构有平滑偏置。

## 6. 当前项目第五章应写成什么

当前项目第五章的核心不再是旧的 `interior-G -> boundary-G -> finite-view T/kappa` 递进结构，而是围绕多 CCD 边界方向辐射强度观测进行温度场重建。

当前反演入口为：

```text
Current/Training/train_3d_thermal_inverse_joint.py
```

该脚本说明当前反演模型是：

```text
Train a dual-network joint inverse PINN that reconstructs detector-fitting
directional intensity I(x,s) and a continuous blackbody-radiance field I_b(x).
```

也就是说，当前反演同时学习：

- 方向辐射强度场 `I(x,s)`。
- 黑体辐射场 `Ib(x)`。

之后通过单波段黑体辐射关系将 `Ib(x)` 转换为温度场 `T(x)`。

### 6.1 当前第五章的反演未知量

当前主要未知量是：

```text
I(x,s)
Ib(x)
```

其中 `Ib(x)` 由非负结构网格或 MLP 表示。当前较稳定设置采用：

```text
Ib grid = 12 x 12 x 12
I-network = 4 x 64
activation = Swish
lambda_ib_smooth = 0
```

温度场不是网络直接输出，而是由 `Ib` 反推：

```text
Ib -> T
```

这和旧第五章中直接或联合反演 `T` 与 `kappa` 的表述不同。

### 6.2 当前第五章的已知/未知关系

当前主实验中：

- 介质参数 `kappa` 通常作为已知参数固定。
- 纯吸收工况为主要稳定基准。
- 散射工况有探索性扩展，但论文主线若要求严谨，应优先以纯吸收温度场重建为主。

因此，旧第五章里“温度场与吸收系数场联合反演”的结果和结论不能直接套用到当前项目。

### 6.3 当前第五章损失函数

当前反演损失由以下部分组成：

- CCD 测量拟合损失。
- RTE PDE 残差损失。
- 冷入射边界条件损失。
- 可选 `Ib` 平滑损失。
- 可选 `Ib` 边界先验损失。
- 方向辐射强度负值惩罚。

代码位置：

```text
Current/Training/inverse_joint_helpers.py
```

核心形式可以写为：

```text
L = lambda_mea L_mea
  + lambda_pde L_pde
  + lambda_bc L_bc
  + lambda_smooth L_Ib_smooth
  + lambda_prior L_Ib_boundary
  + lambda_neg L_I_negative
```

### 6.4 当前第五章观测系统

当前项目已经把“有限视角边界观测”具体化为 CCD 几何：

- 早期/当前 18CCD 观测池。
- 工程 15CCD 观测方案。
- z 面新增 CCD 观测。
- 不同 CCD 组合的单因素扫参。
- 每个 CCD 使用多方向采样，例如 `30 x 30` 方向。
- 典型视场角为 `FOV120`。

相关代码：

```text
Current/Configs/detector_presets.py
Current/Observation/boundary_detector_geometry.py
Current/Evaluation/build_ccd_observation_scheme_fig62.py
```

当前 CCD 编号体系需要在论文中单独说明，尤其是：

- 1-12 号通常为四个侧面上的 CCD。
- 13-18 号为 z 面或 z 面相关新增 CCD。
- 工程 15CCD 模型排除了某些 z=0 面 CCD 或重新选择工程可布置方案。

具体编号应以当前 `detector_presets.py` 和最终绘图脚本为准。

## 7. 当前第五章已有主要实验线索

### 7.1 18CCD 池零噪声组合扫参

报告：

```text
Reports/Chapter5_Inverse/ccd_config_sweep_0noise_18pool_grid12_i4x64_ibsmooth0_summary.md
```

已比较组合包括：

- `CCD(2)(8)`
- `CCD(1)(2)(3)(7)(8)(9)`
- `CCD(2)(5)(8)(11)`
- `12 side CCDs`
- `CCD(2)(5)(8)(11)(14)(17)`
- `18 CCDs`

固定因素包括：

- TH_A 纯吸收。
- independent ray-integral reference。
- 每 CCD `30 x 30` 方向。
- `I-network = 4 x 64`。
- `Ib grid = 12 x 12 x 12`。
- `lambda_ib_smooth = 0`。
- Adam 1200 + LBFGS max 4000。
- 每组 3 个随机 seed。

主要结论：

- CCD 数量和布置显著影响温度场重建精度。
- 增加 z 面或与 z 方向相关的观测可以缓解顶部/底部边界附近误差。
- 单纯增加测量数量不一定比改善空间可辨识性更重要。

### 7.2 z 面新增 CCD 实验

报告：

```text
Reports/Chapter5_Inverse/zface_sweep_pure_absorption_grid12_i4x64_summary.md
```

比较策略包括：

- `Z_CENTER_0.5`
- `Z_DIAG_0.2_0.8`
- `Z_DIAG_0.2_0.5_0.8`

核心解释：

- z 面射线补充的意义不是简单降低测量拟合误差，而是改善温度场特别是 z 边界附近的可辨识性。
- 若测量相对误差略有变化，但温度 RMSE 和 z-boundary MAE 改善，应解释为观测几何增强了反演约束，而不是单纯的数据拟合改善。

### 7.3 Gao 式 CCD 组合与噪声扫参

相关报告和脚本：

```text
Reports/Chapter5_Inverse/ccd_config_forwardpinn_noise_sweep_18pool_grid12_i4x64_ibsmooth0_summary.md
Current/Evaluation/build_forwardpinn_ccd_config_fig65.py
Current/Evaluation/build_engineering15_allcamera_gain_fig65.py
Current/Evaluation/build_gao_noise_measurement_lineplot.py
Current/Evaluation/build_gao_noise_constant_true_lineplot.py
```

当前项目曾仿照高包海博士论文中的图 6-5 形式绘制 CCD 组合或噪声对比图。需要注意：

- Gao 式噪声模型与通常的 IID 乘性高斯噪声并不完全相同。
- 系统性相机增益误差不应被称为随机噪声。
- 若论文讨论“噪声鲁棒性”，必须明确噪声模型定义。

### 7.4 工程 15CCD 模型

当前项目正在/已经开展工程 15CCD 模型相关实验：

- `GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY`
- `GI_ENGINEERING15_CCD2581114_30x30_FOV120_BOUNDARY`

相关输出目录包括：

```text
Results/Chapter5_Inverse_Engineering15_AllCameraGainSweep
Results/Chapter5_Inverse_Engineering15_GaoNoiseSupplement
Results/Chapter5_Inverse_Engineering15_All15_GaoNoise0to50
```

其中 `All15_GaoNoise0to50` 是使用 Gao 式噪声从 0 到 50、间隔 5、每组 3 个 seed 的新 15CCD 反演仿真任务。写论文前应再次检查该实验是否已全部完成，并重新汇总结果。

## 8. 噪声模型与论文表述注意事项

当前项目至少涉及四类扰动模型。

### 8.1 Gao 式乘性随机噪声

代码位置：

```text
Current/Utils/inverse_measurement_io.py
Current/Observation/noise_models.py
```

形式：

```text
I_mea = I_exa * (1 + mu * sigma / 2.576)
mu ~ N(0,1)
```

如果 `sigma` 写作百分数，则 `sigma=10%` 表示约 99% 区间半宽为 10%，实际标准差约为：

```text
10% / 2.576 = 3.88%
```

因此，Gao 式噪声标签为 10% 时，其随机标准差并不是 10%。

### 8.2 通常 IID 乘性高斯噪声

形式：

```text
I_mea = I_clean * (1 + epsilon)
epsilon ~ N(0, sigma^2)
```

这里 `sigma` 就是相对标准差。例如 `sigma=10%` 表示逐点乘性扰动标准差为 10%。

### 8.3 多相机随机增益误差

形式类似：

```text
I_mea(camera c) = I_clean(camera c) * (1 + gain_c)
```

其中每个相机有一个独立增益因子，而不是每条射线独立扰动。

### 8.4 全相机系统性增益偏差

形式：

```text
I_mea = I_clean * (1 + gain)
```

这是系统偏差，不应写成随机噪声。之前发现某些“噪声增加后误差反而降低”的情况，很多来自这类正向增益偏差改变了反演尺度匹配，而不是随机噪声真的提升了精度。

### 8.5 论文写作建议

论文中应严格区分：

- 随机测量噪声。
- 无偏 IID 噪声。
- Gao 式噪声。
- 相机间标定增益误差。
- 全局系统增益偏差。

不要把所有扰动都笼统称为“噪声”。

## 9. 当前版本与旧论文相比，章节结论应如何变化

### 9.1 第四章结论应从“局部热源 benchmark”改为“热辐射 forward 基础”

旧结论：

- PINN 能处理三维局部热源在纯吸收和散射介质中的传播。
- 局部热源可见性、漫射化、前向散射拖尾是主要物理现象。

当前应改为：

- PINN 能求解温度场驱动的单波段三维热辐射 RTE。
- 黑体辐射源项将温度场与方向辐射强度连接起来。
- 当前 forward 模型不仅输出角积分量 `G`，还能输出边界方向强度 `I(rb,s)`，因此可直接生成第五章 CCD 反演观测。
- 第四章的意义是为第五章温度场反演提供经过验证的正问题和观测生成基础。

### 9.2 第五章结论应从“恢复能力边界分析”改为“CCD 观测设计与温度重建”

旧结论：

- 体内观测下等效源项恢复较好。
- 边界角积分观测下内部恢复退化。
- 有限视角方向辐射强度下，`T` 与 `kappa` 联合反演存在补偿耦合和局部高频平滑偏置。

当前应改为：

- 多 CCD 边界方向辐射观测能够驱动 PINN 重建温度场主体分布。
- CCD 布置比单纯 CCD 数量更关键，尤其 z 面观测对 z 边界附近误差有明显影响。
- 当前方法通过联合学习 `I(x,s)` 与 `Ib(x)` 来反演温度场，而不是直接联合反演 `T` 和 `kappa`。
- 噪声影响需要结合噪声定义、观测冗余、PINN 物理正则化和温度场低维平滑性解释。

## 10. 哪些旧图表不能沿用

旧论文中的以下图表不应直接沿用到当前版本：

- 旧第四章基于 `SE(r)` 的中心线和截面图。
- 旧第四章局部热源的三维 `G` 可视化图。
- 旧第五章 `interior-G` 下 `q` 场恢复图。
- 旧第五章 `boundary-G` 六壁面角积分观测图。
- 旧第五章复杂工程案例中 `T` 与 `kappa` 联合反演图。

这些图的写作逻辑、物理模型和当前项目不一致。

## 11. 当前论文可考虑的新图表体系

### 11.1 第四章建议图表

1. 当前温度场 `T(x,y,z)` 或 `Ib(T)` 的三维/截面分布。
2. 纯吸收工况下 `I(x,s)` 的参考解与 PINN 对比。
3. 纯吸收工况下 `G(x,y,z)` 的截面或中心线对比。
4. CCD 射线层面的 PINN forward 与参考解对比。
5. 散射工况下 `G` 或方向辐射强度的典型对比。
6. forward 模型误差统计表。

### 11.2 第五章建议图表

1. 18CCD 或工程 15CCD 观测方案示意图。
2. 不同 CCD 组合的温度 RMSE / 相对 L2 对比图。
3. z 面新增 CCD 对温度误差，尤其 z-boundary MAE 的影响图。
4. 典型 CCD 组合下的温度场三中面重建图。
5. 典型组合下的中心线温度对比图。
6. Gao 式噪声下 `Imea` 与 `Iexa` 对比线图。
7. 噪声等级对温度 RMSE / `Ib` 相对误差 / 测量拟合误差的影响图。
8. 15CCD 工程方案噪声鲁棒性汇总图。

## 12. 后续重写时的高风险点

### 12.1 不要混淆 `G` 与 `I`

旧第四章主要看：

```text
G(x,y,z) = integral I(x,y,z,s) dOmega
```

当前第五章观测主要是：

```text
I(rb,s)
```

`G` 是角积分量，更平滑；`I(rb,s)` 是方向边界量，对边界条件、短路径、近切向方向和观测几何更敏感。两者误差不能简单横向比较。

### 12.2 不要混淆 `Ib` 与 `T`

当前反演网络主要恢复 `Ib(x)`，再由黑体辐射关系转换成温度 `T(x)`。论文应写清楚：

```text
PINN reconstructs Ib, then temperature is inferred from Ib.
```

不要写成网络直接输出温度场，除非当前代码确实改成了直接输出 `T`。

### 12.3 不要继续写 `T-kappa` 联合反演，除非有当前结果支撑

旧第五章中 `T` 与 `kappa` 联合反演是重要内容。但当前主线是已知介质参数下的温度场重建。若论文继续写 `T-kappa` 联合反演，需要当前代码和结果明确支持，否则应删除或作为未来工作讨论。

### 12.4 不要把系统增益称作随机噪声

全相机增益、单相机增益和多相机增益属于标定误差或系统性偏差，不是通常意义上的无偏随机噪声。

### 12.5 不要直接复用旧第四章方向离散数

旧论文文字写过 `32 x 64 = 2048` 方向，但当前稳定模型常见设置是 `16 x 32 = 512`。最终论文必须以当前实际训练配置为准。

## 13. 建议给后续 Chat 的任务拆分

若后续让 Chat 协助正式重写，可以按以下顺序推进：

1. 先根据当前代码和结果，写新版第四章大纲。
2. 再写第四章物理模型与 PINN 方法，不急于填数值结果。
3. 汇总当前 forward 结果，确定第四章最终图表和表格。
4. 写新版第五章大纲，以 CCD 观测设计和温度重建为主线。
5. 汇总 18CCD、15CCD、z 面新增 CCD 和噪声实验结果。
6. 生成第五章所有结果图表。
7. 最后再写第四章、第五章小结和全文摘要中的对应贡献。

## 14. 可直接用于论文重写的中心表述

可以把当前项目的核心贡献表述为：

```text
本文在三维单波段热辐射传输方程框架下，将温度场产生的黑体辐射源项引入 PINN 正问题模型，并在此基础上构建面向边界多 CCD 方向辐射观测的联合反演框架。该框架不再以人工等效体源为恢复对象，而是通过同时学习方向辐射强度场和黑体辐射场，实现由有限视角 CCD 测量数据到内部温度场的重建。与早期基于角积分观测的反问题验证相比，当前模型更接近红外辐射诊断中可实际获得的边界方向强度数据，并进一步考察了 CCD 布置、z 面补充观测以及测量噪声对温度场重建精度的影响。
```

## 15. 最简总结

一句话概括：

```text
旧第四、五章是“人工等效源项 + 角积分观测/有限视角反演能力分析”；当前项目是“温度黑体源项 + 多 CCD 边界方向辐射观测 + Ib-to-T 温度重建”。因此应按当前物理模型和实验体系重写，而不是在旧章节上小修小补。
```
