# Chapter4 Case A vs Chapter5 formal_fixbc2_v6 边界方向指标对照

## 对照范围

本页只比较“边界方向量”层面的指标，但需要先强调两点：

1. **Chapter4 Case A**
   - 物理场景是中心局部球状热源 `S=max(0,1-5r)` 的纯吸收问题。
   - 本次新增脚本在六个面上随机采样边界点，并对每个点采样一组 **outgoing** 方向。
   - 不是相机像素表，而是通用边界 same-ray 审计。

2. **Chapter5 formal_fixbc2_v6**
   - 主对照对象是 `TH_A_PureAbsorption`。
   - `LOW/MID/HIGH` 是经过观测几何筛选后的 **active outgoing rays**。
   - 另有一套 `boundary_audit` 专门审计 **inflow boundary condition**，这一项和 Chapter4 的 outgoing observation 不是同一口径。

因此，下表分成两部分：

- 第一部分：**outgoing boundary directional observation** 的最可比指标
- 第二部分：**Chapter5 独有的 inflow boundary condition** 指标

## 一、Outgoing 边界方向观测量：最可比指标表

| 指标 | Chapter4 Case A 全体边界射线 | Chapter4 Case A active-only | Chapter5 LOW | Chapter5 MID | Chapter5 HIGH |
| --- | ---: | ---: | ---: | ---: | ---: |
| 射线数 | 7680 | 402 | 400 | 1792 | 4272 |
| active 射线占比 | 5.234% | 100% | 100% | 100% | 100% |
| relative L2 | 30.991% | 24.449% | 8.266% | 12.734% | 13.433% |
| mean abs diff | 2.051e-4 | 9.500e-4 | 4.781e-2 | 7.125e-2 | 7.085e-2 |
| q95 abs diff | 6.102e-4 | 6.102e-4 | 1.417e-1 | 2.231e-1 | 2.507e-1 |
| max abs diff | 5.112e-3 | 5.112e-3 | 2.706e-1 | 3.389e-1 | 5.253e-1 |
| mean signed diff | 9.559e-6 | 9.559e-6 | -4.930e-3 | -3.106e-2 | -3.330e-2 |
| negative fraction | 45.495% | 45.495% | 0.000% | 1.507% | 0.047% |
| count above 1 | 0 | 0 | 60 | 196 | 590 |
| fraction above 1 | 0.000% | 0.000% | 15.000% | 10.938% | 13.811% |

### 这张表怎么读

1. **Chapter4 Case A 的全体边界射线 relative L2 看起来很大，但不能直接误解为“模型很差”**
   - 因为只有 `402 / 7680 = 5.234%` 的 same-ray 真正能“看到”中心热源。
   - 其余多数射线的精确参考值本来就是 `0`。
   - 所以 Chapter4 更合理的看法是同时看：
     - `active-only relative L2 = 24.449%`
     - `mean abs diff = 2.051e-4`
     - `max abs diff = 5.112e-3`

2. **Chapter5 的 LOW/MID/HIGH 是“active outgoing observation”**
   - 它们本来就是筛选后的有效观测射线。
   - 所以其 `relative_l2` 数值可以直接拿来解释 same-ray observation accuracy。

3. **两章不能只盯一个 relative L2 数字**
   - Chapter4 Case A：大多数边界射线 reference 为 0，属于“稀疏有源可见性”问题。
   - Chapter5 TH_A：整个介质均匀发射，active ray 覆盖广，same-ray reference 不稀疏。
   - 所以更公平的对比是：
     - Chapter4 看“active 射线是否抓住了热源方向响应”
     - Chapter5 看“active 观测射线是否逐条贴近独立 reference”

## 二、Chapter5 独有：Inflow 边界条件满足性指标

这一组指标 **没有 Chapter4 对等表**，因为 Chapter4 当前并没有单独建立一套像 Chapter5 这样的大样本 inflow 边界审计工件。

| 指标 | Chapter5 formal_fixbc2_v6 inflow boundary audit |
| --- | ---: |
| sampled inflow rays | 59995 |
| inflow mean | 0.06535 |
| inflow rmse | 0.16054 |
| inflow q95 | 0.35232 |
| inflow min | -0.66990 |
| inflow max | 0.82507 |
| positive fraction | 65.725% |
| negative fraction | 34.275% |
| count above 1 | 0 |

### 这张表的意义

Chapter5 之所以比 Chapter4 多出这一整组 inflow 指标，是因为第五章当前重点是：

- 不只是看内部场量 `G`
- 也不只是看边界 outgoing observation
- 还要确认 PINN 在 **cold/vacuum inflow boundary** 上是否真的满足了理论边界条件

这是 Chapter4 旧验证体系里没有被显式量化成大样本 summary 的部分。

## 三、最准确的结论

1. **如果只看“内部角积分场量 `G`”**
   - Chapter4 更强，之前的中心线 / 中心截面 `G` 相对误差明显更低。

2. **如果看“边界方向观测量 `I(r_b,s)`”**
   - Chapter4 Case A 现在已经能拿到 same-ray 指标，但必须区分“全体边界射线”和“active 射线子集”。
   - Chapter5 的 same-ray 指标更接近真正观测层验证口径，因为它直接对 active observation rays 做逐条 reference 对比。

3. **如果看“边界条件满足性”**
   - Chapter5 现在的指标体系明显更严格，因为它额外审计了 inflow boundary。

## 四、对应工件路径

- Chapter4 Case A 边界方向审计 summary：
  - [chapter4_casea_boundary_directional_summary.json](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Chapter4_Boundary_Directional_Eval\CaseA_PureAbsorption\chapter4_casea_boundary_directional_summary.json>)
- Chapter4 Case A 指标表：
  - [chapter4_casea_boundary_directional_metric_table.csv](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Chapter4_Boundary_Directional_Eval\CaseA_PureAbsorption\chapter4_casea_boundary_directional_metric_table.csv>)
- Chapter5 formal_fixbc2_v6 summary：
  - [formal_forward_validation_summary.json](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Formal_Validation\TH_A_PureAbsorption\formal_fixbc2_v6\formal_forward_validation_summary.json>)
