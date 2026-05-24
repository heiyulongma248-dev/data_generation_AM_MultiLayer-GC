# 仿真输出契约 (Sim → PINN 接口规范)

> 目的:物理化 PINN 项目 `PINTO_AM_GlobalCond_physical` 消费本仿真生成的 `.npz`。
> 本文档规定**仿真侧必须输出 / 可丢弃**的内容、单位与语义约定。当前仿真代码
> (`heat_equation.py` / `main.py`,温变物性 + 辐射 + 316L)**基本已满足**,本契约
> 主要是把"取舍"和"必须保证正确"的点钉清楚,供仿真侧核对。

---

## 1. 总原则:向"实验可测"对标

训练目标**不是**和仿真对齐,仿真只是实验数据的先验代理,后续会换成真实实验数据。因此:

- **模型输入** = 实验中你"**已知**"的量:工艺指令(功率 P(t)、扫描路径/速度、光斑)、材料牌号与物性、几何/沉积计划、初始热态。
- **监督目标** = 实验中你"**测得到**"的量:**薄壁宽面的红外温度场**(本项目采用薄壁宽面读法 —— 2D 平面≈红外相机看到的薄壁宽面,故"已沉积且暴露"的活性胞温度视为可测)。
- **不要**把实验测不到的内部量当作监督信号输出。内部全场可以输出,但**仅供 PINN 离线验证**,不进训练损失。

---

## 2. 必需输出键(PINN 依赖)

| 键 | 形状 | dtype | 单位 | 用途 |
|----|------|-------|------|------|
| `inputs` | [N, S, S] | float32 | K | 初始宽面温度场(可测 IC) |
| `solutions` | [N, F, S, S] | float32 | K | 宽面温度场;PINN **data loss 只取活性胞**,全场仅作离线验证 |
| `active_masks` | [N, F, S, S] | float32 {0,1} | — | **关键**:定义可观测宽面 + PDE 域 + 重建 activation;每帧必须准确 |
| `frame_times` | [N, F] | float32 | s | 每帧物理时间 |
| `frame_power` | [N, F] | float32 | W | 每帧实际施加功率 P(t)(沉积帧=P,非沉积帧=0) |
| `frame_layer_indices` | [N, F] | int32 | — | **关键**:每帧所属层号(非沉积=-1);PINN **按"层"选训练窗口**要用 |
| `frame_phase_codes` | [N, F] | int32 | — | 相位(沉积/层间停留/冷却) |
| `source_centers` | [N, F, 2] | float32 | cell | 指令光斑中心(row,col),已知输入 |
| `birth_centers` | [N, F, 2] | float32 | cell | 出生前沿(query 特征用) |
| `substrate_mask` | [S, S] | float32 {0,1} | — | 基底掩码 |
| `process_params` | [N, P] | float32 | 混合 | 工艺参数向量(代表性标量,如 source_peak=P0) |
| `process_param_names` | [P] | str | — | 上者列名 |
| `power_mode_code` | [N] | int32 | — | 功率曲线类型(constant/gp/fourier/spline) |
| `metas` | [N] | json-str | — | 每样本元信息(见 §6) |
| `config_*` | 标量 str | — | — | 各段配置快照(尤其 material/boundary/geometry/numerics) |

> `S` = 网格边长(域 40mm / dx 0.25mm → **161**);`F` = 帧数(见 §5);`N` = 样本数(train 150 / val 50)。
>
> **`process_params` 列定义 (P=10)**(长度量已统一 mm)：
> `[scan_speed_mm_s, source_peak_W, source_radius_mm, layer_height_mm, absorptivity,`
> ` delta_mm, h_conv(W/m²K), h_bottom(W/m²K), source_row(格), substrate_rows(格)]`
> —— `source_row/substrate_rows` 为网格行号/行数(定位用，保持"格")，其余长度量为 mm。
>
> **config 位置补充**:`config_numerics` 已输出(`dt_s/num_frames/time_scheme/nonlinear_iters`);
> `domain_width_mm/domain_height_mm` 在 `config_grid`;`wall_thickness_mm` 在 `config_geometry`(同时保留 `wall_thickness_m`)。

---

## 3. 应丢弃 / 关闭

- **`activation_times`** —— 设 `[output] save_activation_times = false`。PINN 端从 `active_masks` + `frame_times` 确定性重建(它本来就这么做,npz 里这个字段只当冗余校验),所以**不需要输出**,省存储。

---

## 4. 单位约定(全部有量纲)

- 温度 **K**,长度 **m**(`grid.dx` 为米),时间 **s**,功率 **W**,源项 **W/m³**。
- PINN 端自己负责**非量纲化**;仿真侧只要保证输出是上述物理单位即可,**不要**在仿真侧做任何归一化。

---

## 5. 帧预算

- `[numerics] num_frames = 700`。总时长按 `Σ各层 travel_time + dwell×(层数-1) + final_cooldown` 换算
  (当前 40 层、dwell=0、cooldown=2s → **≈219.1s**),帧间隔 ≈0.31s(激光每帧移动 ~0.88 光斑直径，熔池相邻帧有重叠)。
- 求解器内部步数由 `total_time/dt` 决定,与 num_frames 无关;num_frames 只控制**保存哪些帧**,代价仅是存储(磁盘充足)。

---

## 6. `meta` / `config_*` 必须包含(PINN 烘常数 + 非量纲化要用)

以下常量 PINN 会解析出来烘进物理残差,请确保出现在 `config_material` / `config_boundary` / `config_geometry` / `config_numerics` 快照中(当前代码已输出,核对即可):

- **材料(316L)**:`density, k_a, k_b, cp_a, cp_b, solidus, liquidus, latent_heat, latent_heat_enabled, emissivity, absorptivity`
- **边界**:`T_env(K), h_conv, h_bottom, radiation_enabled`
- **热源**(`config_heat_source`):`beam_radius_mm, laser_power_W, peak_range`(功率上下界元组 (min,max) W) —— PINN 重建 `η·P(t)·gauss(beam r)/w` 用(逐帧实际功率取 `frame_power`)
- **几何/数值**:`dx_mm`(→ dx[m]),`domain_width_mm/height_mm`(`config_grid`),`wall_thickness_mm`(`config_geometry`),`substrate_rows, num_layers, layer_height`,`dt_s, time_scheme, nonlinear_iters`(`config_numerics`)

---

## 7. 关键正确性要求(务必保证)

1. **`active_masks` 每帧准确**:它同时定义"可观测宽面掩码"、"PDE 计算域"和"层窗口边界"。错了 PINN 全错。
2. **`frame_layer_indices` 准确**:PINN 按层(如前 20 层)切训练窗口直接依赖它。
3. **源场不必单独输出**:PINN 从已知 `η · P(t) · gauss(beam(t), r) / w` **解析重建**热源,符合"实验只知工艺指令"的设定。仿真侧无需为 PINN 额外导出 source 场。
4. **物理单位一致**:见 §4,不要混入无量纲量。

---

## 8. 一句话总结给仿真侧

> 现有输出几乎够用。**只需:① 关掉 `save_activation_times`;② `num_frames=600`;③ 确认 `active_masks` 和 `frame_layer_indices` 每帧准确、单位是物理量纲。** 其余键保持不变。
