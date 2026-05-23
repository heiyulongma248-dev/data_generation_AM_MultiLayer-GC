# 物理化 316L 2D DED 热模型 Implementation Plan

> **面向新对话窗口（无上下文）。** 下面「背景」「现状」「参考论文」「最终模型规格」「设计决策」五节包含执行所需全部信息，先读完再动手。
> 本计划把现有**无量纲、线性、恒物性**的 2D 热求解器，改造成**有量纲、温变物性、含离面散热+辐射**的物理化 316L DED 模型，对标论文 Liao et al., *Computational Mechanics* 2023, 72:499–512 的公式(18)。

**Goal:** 让仿真在物理上可靠（标定级），用真实 mm/s/W/K 与 316L 温变热物性，复现一个 2D 薄壁 DED 热过程；保留已实现的「变功率 / 多模式混合 / 功率曲线绘图」能力（功率单位改为瓦特）。

**Tech Stack:** Python3 / numpy / scipy（稀疏隐式求解）；测试用 pytest；绘图 matplotlib。

---

## 背景：这个文件夹 & 这次要改什么

本文件夹是离线物理仿真数据生成器：隐式有限差分解 2D 多层 DED 热传导，产出 `.npz`（初值场、时序解、工艺参数、掩码、frame_power 等）。

**关键文件：** `main.py`(配置/驱动)、`heat_equation.py`(HeatSolver 求解器 + generate_sample)、`utils.py`(几何/调度/热源)、`power_profile.py`(变功率曲线+混合)、`plot_power.py`(功率曲线图)、`visualize.py`(温度场动画)、`config.txt`。

**研究语境（重要）：** 代码里初始存在的那块**不是基板，是"已经打印过的部分"**；仿真**从打印中途开始**，核心研究目标是「随意改变已打印部分的温度场 → 看对后续热演变的影响」。所以 `utils.sample_initial_temperature` 里的随机热点/热带**是研究自变量**（已打印件的温度状态），必须保留。整域是 **316L 同一种材料**。

---

## 现状代码的物理简化（要被替换的）

1. **无量纲**：`grid_cfg["dx"]=1/(size-1)`（域[0,1]）、`α=0.01`、`dt=0.01`、功率 `peak 100~7000` 均为任意单位。
2. **线性常物性**：求解器用常数 α 的恒系数拉普拉斯（`heat_equation._assemble_operator`）。
3. **边界**：线性化 Robin/对流（`_beta_for_side` 的 gamma），**无辐射**。
4. **热源**：体积高斯，幅度=peak（任意单位），无吸收率/物理功率。
5. **加料**：新层强制 `u[new_birth]=max(u,T_birth=1200)`（钉死，与功率解耦）。
6. **无离面散热、无潜热、无温变物性**。

---

## 参考论文（照搬其物理与参数）

**控制方程（论文公式18，2D 薄壁，离面对流+辐射作体积汇项）：**

$$\rho(T) C_p(T)\frac{\partial T}{\partial t}=\nabla\!\cdot\!\big(k(T)\nabla T\big)-\frac{2h}{w}(T-T_0)-\frac{2\varepsilon\sigma}{w}(T^4-T_0^4)+Q_{\text{laser}}$$

- w = 壁厚（离面厚度）。
- $Q_{\text{laser}}$ 高斯激光：论文为面热流 $q=\frac{2\eta P}{\pi r_{beam}^2}\exp(-2d^2/r_{beam}^2)$；本计划在固定网格里**作用于沉积面顶部一两排网格的体积源**（等价处理）。
- 对流 $h(T-T_0)$、辐射 $\varepsilon\sigma(T^4-T_0^4)$；$\sigma=5.670\times10^{-8}\,\text{W/m}^2\text{K}^4$。

**边界：** 顶/侧自由面：激光+对流+辐射；底部：软 Robin $k\,\partial T/\partial y=h_c(T-T_0)$（代表窗口下方温热已打印件/基板的缓慢导热，$h_c$ 可调、取小值）。

**论文 2D 薄壁实验参数（我们采纳/改材料）：** 40层、双向往复、扫描 7 mm/s、功率 500 W、光斑半径 1.12 mm、层间停留 0.5 s、壁厚 w=2.5 mm、$T_0$=298 K、h=20 W/m²K。论文材料 IN718 → **我们换 316L**。

---

## 最终模型规格（已与用户锁定）

**几何（40×40 mm 方域）：**
- `dx = 0.25 mm`，网格 **160×160**（`size` 取使 dx=0.25mm；见 Task 1 的取整说明）。
- 初始「已打印件」高 **20 mm = 80 格**（域底部）。
- 沉积 **20 层，每层 0.5 mm = 2 格**（共 +10 mm，填到 30 mm；顶部 10 mm 留空=空气，T=$T_0$）。

**316L 物性（文献代表值，T 用 K）：**
| 物性 | 取值 |
|---|---|
| 密度 ρ | 7950 kg/m³（一期取常数）|
| 比热 Cp(T) | ≈ 0.15·T + 425 J/(kg·K)（≈室温470、1673K≈676）|
| 导热 k(T) | ≈ 0.0125·T + 9.8 W/(m·K)（≈室温13.5、1673K≈31）|
| 固/液相线 | Ts≈1658K, Tl≈1723K（潜热一期不用，预留）|
| 潜热 L | 260 kJ/kg（**一期不加**）|
| 发射率 ε | 0.40（可标定）|
| 吸收率 η | 0.34（316L，可标定）|
| 对流 h | 20 W/(m²·K)（可标定）|
| 底部 h_c | 软 Robin，默认 300 W/(m²·K)（可调）|
| 环境 T0 | 298 K |
| 壁厚 w | 2.5 mm |

**工艺：** 激光 P(t) **100–700 W**（变功率曲线，单位瓦特）、扫描 7 mm/s、光斑半径 1.12 mm、20 层双向、层间停留 0.5 s。

**数值：** 后向欧拉 + **半隐式（物性按上一步温度冻结，1次求解/步；辐射 T⁴ 线性化）**；变系数拉普拉斯用界面 k 平均；变功率/混合/绘图全部保留。**一期不加潜热**（跑通收敛后再补）。

---

## 设计决策（请审阅，可改）

- **半隐式 vs 全非线性迭代：** 默认**半隐式**——每步用 $T^n$ 求 $k,C_p,\rho$ 与辐射线性化系数，组装一次线性系统解出 $T^{n+1}$（1 次稀疏分解/步）。dt 小（≤0.05s）时精度足够，且比"每步 Picard 多次重分解"快数倍。预留 `nonlinear_iters` 配置（>1 时做 Picard 迭代提精度）。
- **变系数拉普拉斯：** $\nabla\!\cdot(k\nabla T)$ 用有限体积式**界面调和/算术平均** $k_{i+1/2}$ 组装（替换现恒系数拉普拉斯）。
- **辐射线性化：** $T^4-T_0^4\approx 4T_n^3(T-T_n)+(T_n^4-T_0^4)$，并入对应边界/汇项的对角与右端。
- **离面散热汇 (2/w)：** 对**全部活性单元**加体积汇 $-(2h/w)(T-T_0)-(2\varepsilon\sigma/w)(T^4-T_0^4)$（这是 2D 薄壁的物理本质，非边界项）。
- **加料（T_birth 正解，方案a）：** 删除 `u[new_birth]=max(u,T_birth)` 钉死；新层**按环境温度 T0 激活**，由 η·P 熔化。`T_birth` 配置废弃或仅作记录。
- **热源物理化：** 幅度 = η·P(t)，高斯（物理半径 r_beam）作用于当前沉积面顶部。`power_profile.py` 的 P(t) 改为瓦特、范围 100–700W。
- **底部边界：** 软 Robin，h_c 小值（默认300），代表下方温热材料缓慢导热（不是冷沉）。
- **量纲化：** 全程 SI（m, s, K, W）。dx、dt、α=k/(ρCp) 全部物理；CFL/源驻留检查改用物理量。
- **配置化（能配的全配）：** 材料物性、打印尺寸、工艺、边界、数值、采样、输出全部进配置文件，代码内不写死数值。配置按主题**拆成多文件、统一放 `configs/<名字>/` 文件夹**，`--config` 传目录则合并加载（详见「配置架构」节）。换材料/换尺寸只改配置、零改代码。
- **保留不动：** `sample_initial_temperature` 的随机已打印件温度场（研究自变量）；变功率 `power_profile.py`、多模式混合、`plot_power.py`、`visualize.py` 动画（仅功率单位/标注更新）。
- **暂不做：** 潜热、3D、熔池流动、GPU（GPU 留作后续：按样本并行铺 4×3090 / 或迭代求解器上卡）。

---

## File Structure（改动地图）

| 文件 | 动作 | 职责 |
|------|------|------|
| `materials.py` | **新建** | 316L 温变物性：`k(T)`,`cp(T)`,`rho(T)`,常数(ε,η,h,σ,Ts,Tl,L)。纯函数、可单测；**数值全部来自 config，不在代码里写死**。 |
| `configs/ded_316L/*.ini` | **新建（取代 config.txt）** | 拆分式多文件配置（见下「配置架构」）：材料/几何/工艺/边界/数值/采样/输出各一文件，归到一个文件夹。**能配置的全进配置**。 |
| `config.txt` | 保留兼容 | 旧单文件仍可被 `--config 某文件` 加载（回退路径），但默认改用 configs/ 文件夹。 |
| `main.py` | 改 | `load_config` 支持「目录=合并多文件」；解析物理字段；摘要打印物理量；保留变功率/混合/绘图接线。 |
| `utils.py` | 改 | `build_layer_schedule`/`resolve_scan_path`/`build_volumetric_source` 物理化（mm、η·P）；加料不再钉 T_birth。 |
| `heat_equation.py` | **大改/重写求解器** | 变系数拉普拉斯 + ρCp(T) + 离面汇 + 辐射 + 软Robin底 + 物理激光源 + 半隐式后向欧拉；环境激活。 |
| `power_profile.py` | 小改 | 功率单位瓦特、范围 100–700W（逻辑不变）。 |
| `plot_power.py` / `visualize.py` | 小改 | 轴标注单位（W、s、K、mm）。 |
| `tests/` | 增 | materials 单测、物理求解器验证（能量守恒、网格/步长无关性、解析极限）。 |

---

## 配置架构（多文件，统一文件夹）

**原则：能写进配置的都写进配置**——材料物性、打印尺寸、工艺、边界、数值、采样、输出，全部参数化，代码里不写死数值。为避免单文件臃肿，**按主题拆成多个 `.ini`，统一放进一个文件夹**，一一对应、便于查改。

**布局（`configs/ded_316L/`）：**
```
configs/ded_316L/
  00_dataset.ini    [dataset] 名称/样本数/保存路径/dtype  + [seed] 全局种子
  10_geometry.ini   [geometry] 域宽/域高/dx (mm)、初始已打印件高、层高、层数、壁厚 w
  20_material.ini   [material] 316L: density, k_a/k_b, cp_a/cp_b, solidus/liquidus, latent_heat, emissivity
  30_process.ini    [process] 扫描速度/方向/往复/层间停留  + [heat_source] 额定功率/光斑半径/吸收率η/变功率(mode,base_range,amp_range,mix...)
  40_boundary.ini   [boundary] 环境温度 T0、对流 h、底部软 Robin h_c、辐射开关
  50_numerics.ini   [numerics] dt、时间格式(backward_euler)、nonlinear_iters
  60_sampling.ini   [sampling] 已打印件随机初温场（研究自变量）各分布参数
  70_output.ini     [output] 存哪些数组、save_power_plots 等
```
- 数字前缀仅为排序可读；段名（section）跨文件唯一，互不冲突。
- **加载**：`python main.py --config configs/ded_316L`（传**目录**）→ `load_config` 用 `configparser` 读入该目录下所有 `*.ini`（排序后合并）。传**单文件**则走旧逻辑（向后兼容）。
- 换材料/换尺寸 = 复制一份文件夹改对应文件（如 `configs/ded_IN718/20_material.ini`），代码零改动。
- 单位写进键名后缀便于自检：如 `dx_mm`、`scan_speed_mm_s`、`laser_power_W`、`T_env_K`、`dt_s`。

**material.ini 示例：**
```ini
[material]
name = 316L
density = 7950              ; kg/m^3 (一期常数)
k_a = 0.0125               ; k(T)=k_a*T+k_b  [W/mK], T in K
k_b = 9.8
cp_a = 0.15               ; cp(T)=cp_a*T+cp_b [J/kgK]
cp_b = 425
solidus = 1658            ; K
liquidus = 1723           ; K
latent_heat = 260000      ; J/kg (一期不用，预留)
emissivity = 0.40
absorptivity = 0.34       ; eta (也可放 heat_source)
```

---

## Tasks

### Task 1: 多文件配置架构 + 量纲化骨架 + 几何/网格映射
- **建配置文件夹 `configs/ded_316L/`**，按上「配置架构」拆成 7 个 `.ini`，物理单位、键名带单位后缀。
- 改 `load_config`：参数为**目录**时，用 `configparser.read(sorted(该目录下 *.ini))` 合并加载；为**单文件**时走旧逻辑（兼容）。`main.py` 的 `--config` 默认指向 `configs/ded_316L`。
- 新增 `[material]`/`[numerics]` 段解析；几何/工艺/边界全部读物理值。**代码内不出现写死的物性/尺寸数值**（全部来自 config）。
- 几何由 mm 推格数：dx=0.25mm（`size` 取 161→160间隔×0.25=40mm，或 160 用 dx=40/159；落地时定死，保证**层高0.5mm=整数格、初始20mm=整数格**）；初始 80 格、层 2 格、20 层。
- `dt` 物理（s）；α=k/(ρCp)；源驻留/CFL 检查改物理量（`scan_speed[mm/s]·dt < r_beam`）。
- **验收：** 目录式配置可解析（合并无段冲突）；几何格数自洽（20mm+10mm 落在 40mm 内）；冒烟跑 1 步不报错。

### Task 2: 新建 `materials.py`（316L 温变物性）+ 单测（TDD）
- `k(T)`,`cp(T)`,`rho(T)` 按上表；常数 ε,η,h,σ,Ts,Tl,L,T0。
- 单测：单调/范围（k(300K)≈13.5、k(1673K)≈31；cp 类似）、向量化、数值正定。

### Task 3: 重写求解器核心（变系数 + 离面汇 + 辐射 + 软Robin + 半隐式）
- `_assemble_operator` 改为**变系数拉普拉斯**（界面 k 平均）+ ρCp(T^n)/dt 时间项 + 离面汇 (2h/w)、辐射线性化项进对角/右端 + 自由面对流+辐射边界 + 底部软 Robin。
- 后向欧拉半隐式：每步用 T^n 求系数，解一次。预留 `nonlinear_iters`。
- **验收：** 冒烟 import + 单步；纯导热极限（关源、关辐射、常物性）与解析/旧版一致性抽查。

### Task 4: 物理激光源 η·P + 环境激活
- `build_volumetric_source` 幅度改 η·P(t)，高斯物理半径，作用于沉积面顶部网格。
- 删除 `u[new_birth]=max(u,T_birth)`；新层按 T0 激活。
- **验收：** 单步沉积帧温升随 P 线性变化（自检）。

### Task 5: 串接 generate_sample / main / 变功率(瓦特) / 混合 / 绘图
- `generate_sample` 用物理 cfg；`power_profile` 范围 100–700W；frame_power 记录瓦特；meta 记录物理参数。
- `plot_power.py`/`visualize.py` 轴单位更新（W/s/K/mm）。
- **验收：** 端到端小规模跑通，输出 npz + 图。

### Task 6: 物理验证（关键，非可选）
- **能量守恒**：累计输入 η·∫P dt 对比内能增量+边界散热，误差 < 几 %。
- **网格无关性**：0.25mm vs 0.125mm 峰值温度差 < ~5–10%。
- **步长无关性**：dt=0.05 vs 0.025。
- **量级合理性**：500W/7mm/s 下熔池峰值温度落在 316L 合理范围（达到/略超 Tl≈1723K）。
- **回归**：constant 模式仍平直；变功率/混合仍正确。

### Task 7: 生成演示数据 + 动图
- 用最终物理 config 跑几个样本（含不同 P(t) 模式 + 不同已打印件初温），出温度场+功率曲线 GIF，肉眼确认物理合理（熔池随 P 实时响应、冷却合理、已打印件初温扰动的影响可见）。

---

## 已知风险 / 待落地细节
- **算力**：物理过程长（壁长40mm/7mm/s≈5.7s/层 × 20层 + 停留 ≈ 124s；dt=0.05 → ~2500步/样本），160² 半隐式每样本约分钟级。大批量生成需后续 GPU（按样本并行 4×3090 / 迭代求解器上卡）——本计划不含，跑通收敛优先。
- **网格取整**：dx=0.25mm 下 size=160/161 的端点处理与层格数取整在 Task 1 精确定死。
- **稳定性**：辐射+变物性线性化在极陡梯度下可能需要更小 dt 或开 `nonlinear_iters>1`；Task 6 会暴露。
- **潜热**：一期不加；后续用等效比热法在 Cp 上叠峰即可，不改网格。

---

## 给执行者的建议
- 按 Task 顺序；Task 2/3/6 是核心。
- 用 anaconda base：`D:\anaconda\python.exe`（含 pytest+numpy/scipy/matplotlib）。
- 全程 SI 单位；任何"任意单位"残留都要清掉。
- 物理对、收敛验证（Task 6）通过后，再谈 GPU 与潜热与实验标定。
