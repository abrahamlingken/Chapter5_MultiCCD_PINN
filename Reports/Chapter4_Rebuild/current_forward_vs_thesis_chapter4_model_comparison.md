# 当前前向模型与论文初稿第四章模型对比总结

生成日期：2026-05-18

## 1. 资料来源

本文件用于支持“用当前改进后的前向 PINN 模型重做论文第四章”的方案判断。对比依据来自以下本地文件与结果：

- 论文初稿：`C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\凌肯毕业论文v1.0.pdf`
- 论文初稿抽取文本：`C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\ThesisDraft_Text\lingken_thesis_v1_text.txt`
- 旧第四章代码：`C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter4_3D_SteadyState`
- 旧第四章归档代码与结果：`C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter4_Implementation_Archive`
- 当前第五章前向模型代码：`C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Current`
- 当前纯吸收前向结果：`C:\Chapter5\Results\Chapter5_Forward_Formal\TH_A_PureAbsorption\formal_fixbc2_v67_v63_nboundary2x_local\seed_000`
- 当前散射前向结果：`C:\Chapter5\Results\Chapter5_Forward_Scattering`
- 当前纯吸收全域全角度验证结果：`C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Directional_Field_Comparison\TH_A_PureAbsorption\formal_fixbc2_v67_v63_nboundary2x_local\seed_000_grid12_final\forward_directional_field_error_summary.json`

需要特别说明：论文初稿第四章的主要评价对象是角积分后的入射辐射场 `G(x,y,z)`，当前模型已经额外给出了方向辐射强度场 `I(x,omega)` 的全域全角度验证。因此两者精度指标不能简单视为完全同口径，只能分为“可直接比较”和“工程意义比较”两类。

## 2. 总体结论

当前前向模型并不是对旧第四章模型的简单调参版本，而是对物理源项、损失函数、采样方式、边界采样、误差监控和反问题衔接能力都做过系统升级的新版本。若后续要重做论文第四章，建议把第四章的物理模型从旧的“人为指定局部体源”改为“温度场产生的黑体辐射源”，并把求解框架统一到当前第五章前向模型。

核心区别可以概括为三点：

1. 旧第四章模型的源项是人工给定的局部体源 `SE(r)=max(0,1-5R)`，目的在于构造一个受控局部热源 benchmark；当前模型的源项是 `kappa_lambda * I_b,lambda(T)`，其中 `T(x,y,z)=1800-600*((x-0.5)^2+(y-0.5)^2+(z-0.5)^2)`，更接近第五章反问题中“由辐射强度反推温度场”的物理链路。
2. 旧第四章训练采用 50/50 中心加密采样，适配局部球形热源；当前稳定前向模型采用固定 Sobol 全域均匀采样、标准 PINN 积分残差权重和入射边界平衡采样，更适配当前单峰抛物型温度场。
3. 旧第四章的验证主要围绕 `G(x,y,z)` 的中心线、截面和 FMC/光线积分对照；当前模型除了可以继续输出 `G`，还可以直接对 `I(x,omega)`、CCD 探测射线和后续反问题输入数据进行统一评价，更适合作为第四章到第五章的桥梁。

## 3. 物理模型对比

| 对比维度 | 论文初稿第四章模型 | 当前前向模型 | 对重做第四章的影响 |
|---|---|---|---|
| 控制方程形式 | 三维稳态 RTE，旧章强调人工体源驱动 | 单波段热辐射 RTE | 当前模型更适合与温度反演衔接 |
| 源项 | `SE(r)=max(0,1-5R)`，`R=||r-rc||`，仅在 `R<0.2` 内非零 | `kappa_lambda * I_b,lambda(T)` | 源项从“人为构造”变为“温度场物理产生” |
| 源项与吸收系数关系 | 旧章刻意让源项与 `kappa` 解耦，便于单独考察吸收/散射影响 | 发射项与 `kappa` 绑定，符合参与性介质热发射形式 | 物理解释要重写，不能沿用“源项解耦”论述 |
| 温度场 | 旧章第四章本身不以温度场为源项核心；局部热源是无量纲人工源 | 单峰抛物型温度场：`T=1800-600*r^2` K | 第四章可自然服务第五章温度反演 |
| 边界条件 | 真空/冷入射边界，入射方向 `I=0` | 真空/冷入射边界，入射方向 `I=0` | 边界物理一致，可保留基本描述 |
| 散射相函数 | HG 相函数，含 `g=0` 与 `g=0.8` | HG 相函数，含 `TH_B: g=0` 与 `TH_C: g=0.8` | 介质参数组可以保持连续 |
| 输出场量 | 主要展示角积分入射辐射 `G(x,y,z)` | 可输出 `I(x,omega)`、`G(x,y,z)`、CCD 探测射线 | 当前输出链路更完整 |

旧第四章纯吸收退化式为：

```text
s · grad I(r,s) + kappa I(r,s) = SE(r)
```

当前热辐射前向模型为：

```text
s · grad I_lambda + (kappa_lambda + sigma_s_lambda) I_lambda
  = kappa_lambda * I_b,lambda(T)
    + sigma_s_lambda/(4*pi) * integral(Phi(s,s') I_lambda(s') dOmega')
```

这意味着第四章重写时，原本关于“源项解耦”的段落需要改成“温度黑体源驱动的单波段热辐射模型”。如果继续使用当前模型，旧章中“改变 `kappa` 时发射源不随 `kappa` 变化”的解释不再成立。

## 4. 介质试验方案对比

| 工况 | 旧第四章模型参数 | 当前模型对应工况 | 参数是否保持一致 | 主要变化 |
|---|---:|---|---|---|
| 3D_A / TH_A | `kappa=5.0, sigma_s=0.0, g=0.0` | `TH_A_PureAbsorption` | 是 | 源项由局部人工源改为温度黑体源 |
| 3D_B / TH_B | `kappa=0.5, sigma_s=4.5, g=0.0` | `TH_B_IsotropicScattering` | 是 | 仍为各向同性散射，但热源模型改变 |
| 3D_C / TH_C | `kappa=0.5, sigma_s=4.5, g=0.8` | `TH_C_ForwardScattering` | 是 | 仍为强前向散射，但热源模型改变 |

因此，当前模型可以保留旧第四章的三类介质物性参数方案，但不能直接保留旧第四章的场分布解释。旧模型解释的是“局部球形热源在吸收/散射介质中的传播”；当前模型解释的是“单峰抛物温度场经黑体辐射源项驱动后的方向辐射强度分布”。

## 5. PINN 网络结构与训练配置对比

| 对比维度 | 论文初稿第四章模型 | 旧第四章代码归档中的实际线索 | 当前前向模型稳定配置 |
|---|---|---|---|
| 网络输入 | `(x,y,z,theta,phi)` | 一致 | `(x,y,z,theta,phi)` |
| 网络输出 | 方向辐射强度 `I(r,s)` | 一致 | 方向辐射强度 `I_lambda(x,omega)` |
| 网络深度 | 10 层 | 10 层 | 10 层 |
| 每层神经元 | 256 | 256 | 256 |
| 激活函数 | Swish | Swish | Swish |
| 输出变换 | 初稿未强调非负输出变换 | 旧代码直接输出 `I` | identity 输出 + negative-only 非负惩罚 |
| 方向求积 | 初稿文字写作 `32 x 64 = 2048` 个方向 | 归档训练脚本中 `n_theta=8, n_phi=16`；部分后处理/精确积分用 `16 x 32` | 当前稳定模型 `n_theta=16, n_phi=32`，共 512 方向 |
| 内部点采样 | 50/50 分层重要性采样：一半全域、一半中心热源区 | `uniform_center` 风格 | 固定 Sobol 全域均匀采样，`center_fraction=0` |
| 采样目的 | 适配局部球形热源边界的高梯度 | 同左 | 适配抛物温度场，不再强行中心加密 |
| 边界点采样 | 一般边界采样，入射边界约束 | `generate_boundary_points` | `surface_sdotn_balanced`，按表面和 `s·n` 分箱平衡 |
| 损失项 | 边界损失 + RTE 残差，残差权重 Adam/LBFGS 阶段切换 | Adam 阶段 `lambda_residual=0.1`，LBFGS 阶段 `lambda_residual=1.0` | BC + RTE + negative-only boundedness，带标准积分残差权重 |
| 残差积分权重 | 普通采样均值近似 | 普通采样均值近似 | `standard_pinn_integral`，考虑空间/方向积分测度 |
| 优化器 | Adam + L-BFGS | Adam 2000 + LBFGS，高上限 | Adam 1200 + LBFGS cap 4000，含早停/检查点选择 |
| 分块计算 | 梯度累积，降低显存压力 | `chunk_size=4096` | 纯吸收 residual chunk 1024，散射 residual chunk 512，可云端覆盖 |
| 自适应采样 | 初稿强调 50/50 重要性采样，不是当前 RAR 自适应 | 固定采样 | 当前稳定版本禁用 adaptive sampling |

这里有一个需要论文修订时特别注意的地方：论文初稿文字写“方向空间采用 `32 x 64 = 2048` 个方向”，但当前工作区中的旧第四章训练脚本显示 `n_theta=8, n_phi=16`，部分后处理参考解使用 `16 x 32`。如果要重做第四章，应以当前模型配置重新写清楚方向离散数量，不建议沿用旧文本中的 `32 x 64` 表述，除非后续确实按该规模重新训练。

## 6. 当前前向模型具体稳定参数

### 6.1 当前纯吸收 TH_A 稳定前向模型

结果目录：

```text
C:\Chapter5\Results\Chapter5_Forward_Formal\TH_A_PureAbsorption\formal_fixbc2_v67_v63_nboundary2x_local\seed_000
```

关键配置如下：

| 参数 | 数值 |
|---|---:|
| 介质 | `kappa=5.0, sigma_s=0.0, g=0.0` |
| 网络 | 10 hidden layers × 256 neurons |
| 激活函数 | Swish |
| 输出形式 | identity |
| 非负约束 | negative-only boundedness penalty |
| 方向求积 | `n_theta=16, n_phi=32`，共 512 方向 |
| 内部点 | `n_coll=14336` |
| 边界点 | 实际训练 `n_boundary=26624` |
| 内部点采样 | `uniform_sobol` |
| 中心加密比例 | `0.0` |
| 边界采样 | `surface_sdotn_balanced` |
| 边界 oversample | 24 |
| Adam | 1200 steps |
| L-BFGS | cap 4000，结果中最后 LBFGS step 约 4009 |
| residual chunk | 1024 |
| RTE 权重 | Adam `0.3`，LBFGS `0.9` |
| BC 权重 | Adam `6.0`，LBFGS `8.0` |
| negative penalty | Adam `0.16`，LBFGS `1.2` |
| 训练时间 | 约 `877.98 s` |

### 6.2 当前散射 TH_B / TH_C 前向模型

结果目录：

```text
C:\Chapter5\Results\Chapter5_Forward_Scattering
```

两类散射前向模型的训练合同基本一致，只改变 `g`：

| 参数 | TH_B 各向同性散射 | TH_C 前向散射 |
|---|---:|---:|
| `kappa` | 0.5 | 0.5 |
| `sigma_s` | 4.5 | 4.5 |
| `g` | 0.0 | 0.8 |
| 网络 | 10 × 256 Swish | 10 × 256 Swish |
| 方向求积 | 16 × 32 | 16 × 32 |
| 内部点 | 8192 | 8192 |
| 边界点 | 16384 | 16384 |
| 采样方式 | fixed Sobol + balanced boundary | fixed Sobol + balanced boundary |
| residual chunk | 512 | 512 |
| Adam 完成步数 | 早停于约 1084 | 早停于约 1004 |
| 训练时间 | 约 4825.52 s | 约 4147.99 s |

散射前向模型目前没有像纯吸收一样的全域全角度精确解析/特征线积分参考解。因此，若第四章要把散射部分写成严格精度验证，仍建议补充 MC/RMC 或高精度数值参考，以保持旧第四章的验证逻辑。

## 7. 预测精度对比

### 7.1 旧第四章模型的主要精度指标

旧第四章图表验证主要比较 `G(x,y,z)`，数据来自：

```text
C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter4_Implementation_Archive\figures\chapter4_verify_check\figure_manifest.json
```

| 工况 | 图号/对象 | 指标 |
|---|---|---:|
| 3D_A 纯吸收 | Fig4-1 中心线 `G` | mean abs error `0.001908`，max abs error `0.017338`，max relative error `19.45%` |
| 3D_A 纯吸收 | Fig4-2 中截面 `G` | max abs error `0.015545` |
| 3D_B 各向同性散射 | Fig4-3 中心线 `G` | relative L2 `3.684%`，max abs error `0.062152` |
| 3D_B 各向同性散射 | Fig4-4 中截面 `G` | relative L2 `2.496%`，max abs error `0.038677` |
| 3D_C 前向散射 | Fig4-5 中心线 `G` | relative L2 `1.592%` |
| 3D_C 前向散射 | Fig4-6 中截面 `G` | relative L2 `5.959%` |

论文初稿摘要和小结中还概括性表述：一维和三维典型算例中 PINN 相对 L2 误差总体控制在 `2%~5%` 范围内。这个表述与上述图表清单基本一致，但需要注意 3D_C 截面相对 L2 已接近 `6%`。

### 7.2 当前纯吸收前向模型的全域全角度 `I(x,omega)` 精度

当前纯吸收模型已完成全域全角度方向辐射强度验证。参考解是纯吸收特征线积分，验证网格为 `12^3` 个空间点，每点 `512` 个方向，总查询数 `884736`。

| 指标 | 数值 |
|---|---:|
| full-volume all-direction relative L2 | `1.350%` |
| full-volume RMSE | `0.004723` |
| full-volume mean abs diff | `0.002863` |
| full-volume q95 abs diff | `0.008917` |
| center-slice all-direction relative L2 | `1.134%` |
| center-slice RMSE | `0.005105` |
| negative prediction fraction | `0.0047%` |

从这个口径看，当前纯吸收前向模型在更严格的 `I(x,omega)` 层面已经达到约 `1%` 量级相对 L2，明显优于论文初稿中“总体 2%~5%”的旧章概括精度。

### 7.3 当前纯吸收前向模型的 CCD 探测射线精度

当前模型还对 LOW/MID/HIGH 三档边界探测射线做了同射线参考验证：

| 探测档位 | 射线数 | relative L2 | mean abs diff | mean relative error | max relative error |
|---|---:|---:|---:|---:|---:|
| LOW 4DET 20×20 | 1600 | `0.910%` | `0.002255` | `0.654%` | `6.096%` |
| MID 8DET 30×30 | 7200 | `0.924%` | `0.001992` | `0.828%` | `6.878%` |
| HIGH 12DET 40×40 | 19200 | `1.146%` | `0.002194` | `1.493%` | `11.449%` |
| 三档均值 | - | `0.994%` | `0.002147` | `0.992%` | - |

该结果对重做第四章尤其有用，因为它不仅说明当前模型能预测空间场，也能直接生成第五章反问题所需的边界 CCD 模拟测量数据。

## 8. 计算效率与训练稳定性对比

| 对比项 | 旧第四章模型 | 当前前向模型 |
|---|---:|---:|
| 旧 3D_A 训练时间 | 约 `7875.88 s` | 当前 TH_A 约 `877.98 s` |
| 旧 3D_B 训练时间 | 约 `6611.74 s` | 当前 TH_B 约 `4825.52 s` |
| 旧 3D_C 训练时间 | 约 `8260.59 s` | 当前 TH_C 约 `4147.99 s` |
| 训练稳定化 | Adam + L-BFGS + 梯度累积 + 阶段残差权重 | Adam + L-BFGS + 梯度累积 + 积分残差权重 + 平衡边界采样 + 非负惩罚 |
| 后处理能力 | 主要生成 `G` 中心线、截面、三维可视化 | 可生成 `I`、`G`、CCD 射线、反问题数据集、全域验证图 |

训练时间不是严格公平对比，因为硬件环境、方向求积数量、实际代码版本和停止条件不完全相同。但从工程角度看，当前纯吸收模型不仅精度更高，而且训练时间显著更短；散射模型虽然仍较耗时，但已经具备和第五章反问题直接衔接的结果格式。

## 9. 当前模型用于重做第四章时应修改的论文内容

如果决定使用当前前向模型重做第四章，建议第四章至少做如下替换：

1. 将“局部热源设计与源项解耦设定”改写为“单峰抛物温度场与黑体辐射源项设定”。
2. 将旧源项 `SE(r)=max(0,1-5R)` 替换为 `kappa_lambda I_b,lambda(T)`。
3. 将第四章对物理意义的解释从“局部球形热源可见性”调整为“温度场黑体辐射源与吸收/散射耦合”。
4. 将采样策略从“50/50 中心加密采样”改为“固定 Sobol 全域均匀采样 + 入射边界 `s·n` 平衡采样”。
5. 将损失函数说明加入“标准 PINN 积分残差权重”和“negative-only 非负惩罚”。
6. 将方向离散数量统一改写为当前使用的 `16 x 32 = 512`，除非后续确实按 `32 x 64` 重新训练。
7. 将旧图表中只展示 `G(x,y,z)` 的结果扩展为至少两类结果：`G(x,y,z)` 截面/中心线，以及 `I(x,omega)` 的方向辐射强度云图或全域相对 L2。
8. 对纯吸收工况，可以直接采用当前特征线积分参考解进行全域全角度验证。
9. 对散射工况，如果仍要严谨对标旧第四章，应补充 MC/RMC 或高精度数值参考；如果只用于第五章反问题前置，则可说明其主要功能是生成边界 CCD 模拟观测。
10. 将第四章与第五章之间的衔接重新表述为：第四章建立温度黑体源驱动的前向 PINN，验证其正问题预测能力；第五章在该 forward solver 生成的边界测量数据上开展温度场反演。

## 10. 建议采用的重做方案

建议采用“保持旧介质参数、替换物理源项和训练框架”的方案：

| 项目 | 建议 |
|---|---|
| 介质工况 | 保留 3D_A / 3D_B / 3D_C 三组参数 |
| 源项 | 全部改为温度黑体源 `kappa I_b(T)` |
| 温度场 | 使用当前 Chapter5 单峰抛物型温度场 |
| 前向 PINN | 使用当前 `Current.Training.train_3d_thermal_forward` |
| 纯吸收验证 | 使用特征线积分精确/高精度参考 |
| 散射验证 | 建议补充 MC/RMC 参考，否则只作为 forward-generated measurement 数据来源 |
| 论文图 | 保留中心线、截面、三维云图结构，但更新物理解释和指标口径 |
| 精度表 | 同时列出 `G` 指标、`I(x,omega)` 指标和 CCD 射线指标 |

最终判断：当前前向模型更适合作为新版第四章模型。它的优势不只是纯吸收精度更低，而是物理链路与第五章反问题完全一致，能够把“正问题求解、CCD 模拟测量、反问题温度重建”串成一个统一研究框架。

