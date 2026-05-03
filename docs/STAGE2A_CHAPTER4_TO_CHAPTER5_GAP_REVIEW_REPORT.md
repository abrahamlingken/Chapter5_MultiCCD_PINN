# Chapter4 到 Chapter5 迁移差距审阅报告

## 1. 任务定位

本报告是一次**只读代码审阅**。

目标不是修改训练主干，也不是进入反演修复，而是回答一个更基础的问题：

> 为什么原本第四章相关代码框架里，PINN 反演效果看起来很好；迁移到当前 Chapter 5 重构项目后，效果却明显变差？

本轮结论只用于解释**原因**，不把当前 Chapter 5 结果升级为 thesis-grade measurement，也不据此宣称 formal inverse ready。

## 2. 审阅范围

本轮重点审阅了以下几类代码。

### 2.1 Chapter 4 / 原始框架相关

- [train_3d_multicase.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Training\train_3d_multicase.py>)
- [RadTrans3D_Complex.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\EquationModels\RadTrans3D_Complex.py>)
- [README.md](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter4_3D_SteadyState\README.md>)

### 2.2 Chapter 4 反演 / 旧逆问题链路

- [train_inverse_case54_temperature.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Inverse_3D_Plume\train_inverse_case54_temperature.py>)
- [generate_case54_windowed_flame_data.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Inverse_3D_Plume\generate_case54_windowed_flame_data.py>)
- [run_forward_mc.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Inverse_3D_Plume\run_forward_mc.py>)
- [optimization_report.md](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Inverse_3D_Plume\precision_optimization_20260416\optimization_report.md>)

### 2.3 当前 Chapter 5 链路

- [RadTrans3D_ThermalSingleBand.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Current\EquationModels\RadTrans3D_ThermalSingleBand.py>)
- [train_3d_thermal_forward.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Current\Training\train_3d_thermal_forward.py>)
- [infer_intensity_points.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Current\Utils\infer_intensity_points.py>)
- [generate_ccd_synthetic_dataset.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Current\Evaluation\generate_ccd_synthetic_dataset.py>)
- [STAGE2A_FORWARD_REFERENCE_REPORT.md](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\docs\STAGE2A_FORWARD_REFERENCE_REPORT.md>)
- [STAGE2A_F_FORWARD_MISMATCH_DIAGNOSIS_REPORT.md](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\docs\STAGE2A_F_FORWARD_MISMATCH_DIAGNOSIS_REPORT.md>)
- [STAGE2A_FIX_BC_FORWARD_CORRECTION_REPORT.md](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\docs\STAGE2A_FIX_BC_FORWARD_CORRECTION_REPORT.md>)

## 3. 先给结论

当前判断很明确：

**Chapter 5 当前效果差，并不主要是因为“迁移时把物理公式或边界方向写反了”。**

更主要的原因是下面四件事叠加：

1. **Chapter 4 反演所用的观测数据源，比 Chapter 5 当前 raw PINN forward 数据更可信。**
2. **Chapter 4 forward / inverse 的训练预算和工程成熟度，远高于当前 Chapter 5 正在使用的 working checkpoint。**
3. **Chapter 5 要拟合的是更难、更脆弱的观测目标：边界上的方向强度 `I(r_b, s)`，而不是更宽松的 forward 验证量。**
4. **Chapter 4 成功的逆问题体系包含大量成熟的表示、采样、损失平衡和数据策略，这些目前还没有完整迁入当前 Chapter 5 restricted pipeline。**

换句话说：

**这更像“Chapter 5 现在还处在 forward / observation 验证阶段，尚未长成 Chapter 4 inverse 那种成熟系统”，而不是“一次简单迁移把代码写坏了”。**

## 4. 关键证据一：边界条件逻辑并没有明显迁移性错误

旧版 forward 物理引擎和当前 Chapter 5 物理引擎，在 inflow boundary 的核心逻辑上是同构的。

### 4.1 旧版 Chapter 4 / 通用 3D forward

旧文件：
[RadTrans3D_Complex.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\EquationModels\RadTrans3D_Complex.py>)

可以看到它：

- 在六个面上生成 boundary samples
- 构造单位立方体法向
- 用 `n·s < 0` 识别 inflow
- 对 inflow 样本施加 `u_boundary = 0`

### 4.2 当前 Chapter 5 single-band thermal

当前文件：
[RadTrans3D_ThermalSingleBand.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Current\EquationModels\RadTrans3D_ThermalSingleBand.py>)

它同样：

- 在六个面生成 boundary points
- 用同样的法向构造逻辑
- 用 `torch.sum(normals * directions, dim=1) < 0.0` 判定 inflow
- 对 inflow 目标赋零

### 4.3 这意味着什么

这说明：

- 当前 Chapter 5 的差结果**不是首先由“inflow / outflow 判定写反”造成的**
- 也不是首先由“边界目标不是 0”这种显式 bug 造成的

当前 Stage 2A.F 和 Fix-BC 已经证明：

- **问题更像是训练后模型并没有真正把这个冷入射边界学住**
- 而不是这条边界条件在代码里根本没写

## 5. 关键证据二：Chapter 4 forward 训练预算远大于当前 Chapter 5 常用 forward checkpoint

### 5.1 Chapter 4 原始 forward 预算

在：
[train_3d_multicase.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Training\train_3d_multicase.py>)

默认配置是：

- `adam_iters = 2000`
- `lbfgs_max_iter = 100000`
- `n_coll = 16384`
- `n_boundary = 12288`
- `10` 层、每层 `256` 神经元
- Adam 阶段先 boundary-first，随后 LBFGS 强化 PDE

这是一种明显偏“高质量 forward 求解器”的训练设定。

### 5.2 当前 Chapter 5 常用 working artifact 预算

在：
[forward_quality.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Current\Configs\forward_quality.py>)

可以看到：

- `smoke` 预设：
  - `n_coll = 256`
  - `n_boundary = 192`
  - `adam_iters = 0`
  - `lbfgs_max_iter = 0`
  - `lambda_rte_adam = 0.05`
  - `lambda_rte_lbfgs = 0.25`

- `teacher` 预设才接近旧 Chapter 4 预算：
  - `n_coll = 16384`
  - `n_boundary = 12288`
  - `adam_iters = 2000`
  - `lbfgs_max_iter = 100000`

### 5.3 但当前被反复评估的并不是 teacher 级 forward

当前 Stage 2A / 2A.F / Fix-BC 一直在审阅和修补的主要 raw forward 来源，是：

- `Results/Chapter5_Forward_SlightlyStronger/TH_A/smoke/...`

也就是说，**用户现在看到的 Chapter 5 raw PINN，不是一个 Chapter 4 级 fully matured forward solver，而是一个 smoke 路径上的工程阶段 forward checkpoint。**

### 5.4 这意味着什么

这直接解释了一个很大的落差：

- Chapter 4 成功经验，建立在一个训练很重、forward 质量很高的基础上
- Chapter 5 当前被拿来比较和外推的 raw PINN，仍然是一个被明确标记为 restricted / first-pass 的 forward 工作模型

因此，**“Chapter 4 看起来很好、Chapter 5 看起来很差”里，有很大一部分只是 forward solver 成熟度不在同一层级。**

## 6. 关键证据三：Chapter 4 反演并不是拿当前这种 raw PINN observation export 在做

这点非常关键。

### 6.1 旧 inverse 数据来源

在：
[generate_case54_windowed_flame_data.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Inverse_3D_Plume\generate_case54_windowed_flame_data.py>)

脚本头部已经写得很清楚：

1. 构造 3D flame truth field
2. 构造常数 `kappa_eff`
3. 转成 volumetric emission source
4. 选 view directions
5. **运行现有 forward Monte Carlo solver**
6. 保留可见壁面
7. 加 aperture / noise
8. 输出 boundary intensity dataset

并且它调用的是：

- [run_forward_mc.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Inverse_3D_Plume\run_forward_mc.py>)

### 6.2 旧 inverse 实际读入的数据

在：
[train_inverse_case54_temperature.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Inverse_3D_Plume\train_inverse_case54_temperature.py>)

默认输入就是：

- `INTENSITY_PATH = .../I_boundary_case54.npy`
- `INTENSITY_METADATA_PATH = .../I_boundary_case54_metadata.json`

而这些文件来自前面那个 MC forward 数据生成器。

### 6.3 这意味着什么

这说明：

**Chapter 4 / Inverse_3D_Plume 里“反演效果很好”，并不是在用当前 Chapter 5 这种尚有明显 raw baseline 问题的 PINN-generated directional observation。**

它反而是在用：

- 更成熟的 case-specific truth generation
- 更可信的 forward MC intensity
- 更稳定的 boundary observation assembly

所以它的“输入数据质量”先天就更高。

这是 Chapter 4 旧 inverse 看起来更成功的主因之一。

## 7. 关键证据四：Chapter 4 inverse 体系本身就比当前 Chapter 5 更成熟

在：
[train_inverse_case54_temperature.py](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Inverse_3D_Plume\train_inverse_case54_temperature.py>)

可以看到 inverse 训练不是一个轻量 demo，而是一个已经做过大量工程打磨的系统。典型特征包括：

- `N_EPOCHS_ADAM = 5000`
- `N_EPOCHS_LBFGS = 250`
- `LAMBDA_DATA = 50.0`
- `LAMBDA_DATA_AUX = 0.20`
- 温度专用参数化
- local head / structured head
- PDE / BC / data / regularization 的联合平衡
- 视角策略、可见壁面选择、外加数据辅助项

再结合：
[optimization_report.md](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Inverse_3D_Plume\precision_optimization_20260416\optimization_report.md>)

可以看出旧 inverse 成果来自：

- 多轮表示方法试验
- 多轮损失权重与数据策略优化
- 多轮 checkpoint 和 quality 策略选择

因此它的成功不是“Chapter 4 代码天生神奇”，而是：

**它已经是一个相对成熟的 inverse engineering stack。**

而当前 Chapter 5 项目，到目前为止的主线仍然是：

- forward operator
- observation-layer
- raw / contracted / noise / bridge 语义分离
- independent reference validation
- forward mismatch diagnosis
- Fix-BC forward correction

也就是说，**Chapter 5 现在还在把“前向观测链本身”做扎实，而不是已经站到 Chapter 4 inverse 的成熟阶段。**

## 8. 关键证据五：Chapter 5 的观测目标本来就更难

Chapter 4 中被大量验证和使用的 forward 目标，更偏向：

- 稳态 3D RTE benchmark
- forward field `u / I`
- incident radiation `G`
- 与 FMC 的体内或整体量验证

而 Chapter 5 当前真正要服务的是：

- 边界位置 `r_b`
- 出射方向 `s`
- 对应的一条条 measurement-major observation record
- 也就是更加脆弱的 `I(r_b, s)`

这类目标有两个特点：

1. **更细粒度**
2. **对 inflow boundary baseline 极其敏感**

Stage 2A.F 已经直接证明了这一点：

- inflow target 本应为 `0`
- baseline raw inflow mean 却在 `0.49` 左右
- short-path mean signed diff 约 `+0.54`

所以当前 Chapter 5 的差结果，并不只是“从 Chapter 4 复制代码后变坏”，而是因为：

**Chapter 5 在挑战一个更难、对边界偏差更敏感的观测问题。**

## 9. 为什么当前最不像“简单迁移 bug”

结合上述审阅，当前最不支持的解释是：

> “一定是从 Chapter 4 迁移到 Chapter 5 时，某一行代码写错了，所以一切都变差。”

当前证据更支持：

- 边界条件代码结构没有根本写反
- six-face boundary sampling 仍在
- inflow 判定仍然是 `n·s < 0`
- reference 逻辑独立存在，并且 analytic 与 ray-integral 互相 cross-check 过
- raw mismatch 可以从 checkpoint 完整重现，不是导出偶然坏掉

因此，更可靠的判断是：

**Chapter 5 当前问题主要是“前向 raw PINN 还没训练到足够好”，以及“当前观测任务比 Chapter 4 旧 forward/ inverse 数据链更难、更敏感”，而不是迁移性代码灾难。**

## 10. 最可信的原因排序

按我目前对代码和报告的综合判断，原因的重要性排序大致如下：

### 10.1 第一主因：输入观测数据源的可信度差异

Chapter 4 inverse 使用的是更可信的 MC / curated forward boundary intensity。  
Chapter 5 当前常用的是仍在被审计和修补的 raw PINN directional observation export。

这是最关键的落差。

### 10.2 第二主因：当前 Chapter 5 raw forward 仍未达到 Chapter 4 级训练成熟度

Chapter 4 老 forward 有 teacher 级预算。  
Chapter 5 当前被拿来对照的 raw checkpoint，大多还在 smoke / slightly stronger 路径。

### 10.3 第三主因：Chapter 5 观测任务更敏感

从 `I(r_b, s)` 的 measurement-major boundary ray 角度看，任何 inflow baseline 漂移都会被短路径迅速放大。

### 10.4 第四主因：Chapter 4 inverse 的成熟工程机制尚未完整迁移

旧 inverse 里成熟的：

- 数据项权重设计
- local parameterization
- quality sweep
- observation policy
- adaptive sampling
- case-specific tuning

目前没有以同等成熟度出现在当前 Chapter 5 raw observation 逆问题链路里。

## 11. 不应得出的错误结论

基于本轮审阅，下面这些说法都不严谨：

- “Chapter 4 代码没有问题，Chapter 5 代码一定写错了”
- “只要把 Chapter 4 inverse 脚本搬过来，Chapter 5 就会立刻变好”
- “contracted 结果看起来更稳，所以 raw forward 已经物理正确”
- “Chapter 5 现在已经具备 formal inverse 条件”

这些都超出了当前证据能支持的范围。

## 12. 最终判断

最浓缩的判断是：

**原本第四章相关代码里，PINN 反演效果好，并不是因为那套代码天然更神；而是因为它背后依赖了更可信的 forward 观测数据、更高的 forward / inverse 训练成熟度、更多工程优化，以及一个比当前 Chapter 5 raw directional observation 更容易控制的任务环境。**

**迁移到 Chapter 5 后效果变差，当前更像是“任务更难 + 前向 raw PINN 还不够好 + 旧 inverse 成熟机制尚未完整迁入”，而不是一个简单的迁移性代码 bug。**

## 13. 对后续工作的建议

如果继续往前推进，最合理的路线不是立刻进入正式 inverse，而是：

1. 继续把 Chapter 5 的 raw forward baseline 压低；
2. 持续用 independent reference 做同 ray-set 审计；
3. 等 raw-vs-reference gap 再收窄后，再考虑迁移更成熟的 inverse machinery；
4. 到那时再讨论 Chapter 4 inverse 里的数据权重、表示方法、观测策略如何有选择地移植。

在此之前，当前项目更适合被描述为：

**Chapter 5 restricted forward / observation validation platform**，  
而不是已经达到论文级正式反演输入的数据生产系统。
