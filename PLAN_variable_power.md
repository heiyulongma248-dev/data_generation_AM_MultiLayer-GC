# 变功率数据生成（第一版）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **本计划面向一个全新对话窗口（无任何先前上下文）**。下面的「背景」「现状代码」「设计决策」三节包含执行所需的全部信息，请先读完再动手。

**Goal:** 在现有 2D 多层 DED 热过程数据生成代码上，新增「时变功率」能力：源峰值功率从恒定标量改为一条平滑随机曲线 P(t)，并把逐帧实际功率作为新输出键 `frame_power` 存进 `.npz`。**并支持在同一数据集内按权重混合多种功率模式**（如 100 个样本里 constant/gp/fourier/spline 各占指定比例）。**生成时还自动把每个样本的功率-时间曲线画成图保存，方便肉眼检查。**

**Architecture:** 新增一个纯函数模块 `power_profile.py` 负责采样平滑随机功率曲线（3 种生成方法 + constant 兼容）+ 多模式分配工具；求解器 `heat_equation.py` 接收一个 `power_fn` 回调，在每个时间步用瞬时功率 `P(t)` 缩放热源；生成驱动 `main.py` 增加配置解析、逐样本模式分配与 `frame_power` / `power_mode_code` 输出；新增绘图模块 `plot_power.py`（无头 Agg 后端）在每个 split 生成后画功率曲线。**默认 `power_profile_mode=constant` 且不混合时（求解/解）行为与现状逐位一致**。多模式混合放在 Task 8、功率曲线绘图放在 Task 9，都 layered 在单一模式（Task 1–7）跑通之上。

**Tech Stack:** Python 3 / numpy / scipy（已是本项目依赖）；测试用 pytest。

---

## 背景 / 这个文件夹是干什么的

本文件夹（`fourier-neural-operator-main/.../data_generation_AM_MultiLayer-GC`）是一个**离线物理仿真数据生成器**：用隐式 Crank–Nicolson 有限差分求解 2D 多层增材制造（DED）的热传导方程，产出训练用 `.npz` 数据集（初值场、时序温度场解、工艺参数、各类掩码等）。产物随后被另一个项目（PINTO PINN 训练，路径 `E:\PycharmProjects\PythonProject\PINTO\PINTO-main\2d_heat_diffusion\PINTO_AM_GlobalCond_multilayers`）消费。

**入口：** `python main.py --config config.txt`（生成 train+val 两个 `.npz`）。

**关键文件：**
- `main.py` — 配置解析 + 生成驱动（循环每个样本、组装数组、存盘）。
- `heat_equation.py` — `HeatSolver`（求解器）与 `generate_sample`（单样本生成）。
- `utils.py` — 几何/工艺调度、热源构造、采样、工艺参数向量等工具函数。
- `config.txt` — 全部配置。
- `power_profile.py` — **本计划新建**。
- `tests/` — **本计划新建**（当前没有测试目录）。

> **Git 提示：** 如果本目录在某个 git 仓库内（很可能是 fourier-neural-operator-main 仓库），按各 Task 的 commit 步骤提交即可。如果不是 git 仓库或你不确定，可跳过 commit 步骤，最后统一交给用户提交。

---

## 现状代码：功率当前是怎么处理的（必须理解）

1. **抽取（每样本一个标量）**：`main.py:_generate_split`（约 227-234 行）对每个样本调用 `utils.sample_process_parameters(...)`，后者从 `peak_range`（默认 `100.0, 7000.0`）抽一个标量 `peak_value`，放进 `sample_source_cfg["peak_value"]`。

2. **施加（整条轨迹恒定）**：`heat_equation.py:HeatSolver.solve()`（约 123-274 行）的时间步循环里，沉积阶段每步调用 `utils.build_volumetric_source(...)`（`utils.py:573-579`），其中 `peak = float(heat_source_cfg["peak_value"])` —— **峰值幅度整条轨迹不变**，只有热源的空间位置随扫描移动。

3. **保存**：标量功率经 `utils.process_param_vector(...)`（`utils.py:596-614`）写进 `process_params[:, 1]`（名字见 `PROCESS_PARAM_NAMES`，index 1 = `"source_peak"`）。

4. **下游消费（本计划不动）**：PINN 端把这个标量广播成「每帧相同」喂给 control token。新输出 `frame_power` 会让下游将来能读到真实逐帧功率，但**那是后续工作，本计划不修改任何 PINN/训练代码**。

`utils.build_volumetric_source` 当前签名与实现（`utils.py:573-579`）：
```python
def build_volumetric_source(grid_cfg, source_row, center_col, heat_source_cfg, active_mask):
    n = grid_cfg["size"]
    peak = float(heat_source_cfg["peak_value"])
    radius = float(heat_source_cfg["radius"])
    ii, jj = np.meshgrid(np.arange(n, dtype=np.float64), np.arange(n, dtype=np.float64), indexing="ij")
    source = peak * np.exp(-((ii - float(source_row)) ** 2 + (jj - center_col) ** 2) / (2.0 * radius ** 2))
    return source * active_mask.astype(np.float64)
```

`HeatSolver.solve` 当前签名（`heat_equation.py:123`）：
```python
def solve(self, u0, grid_cfg, geometry_cfg, process_cfg, heat_source_cfg, deposition_cfg):
```
循环里相关片段（`heat_equation.py` 约 166-208）：
```python
            source_field = np.zeros((self.n, self.n), dtype=np.float64)

            if phase_code == PHASE_DEPOSITION and active_layer is not None:
                progressed = min(max(t_mid - active_layer["scan_start"], 0.0), active_layer["travel_time"])
                center_col = active_layer["center_start"] + active_layer["direction_sign"] * scan_speed * progressed
                # ... birth_mask 等若干行 ...
                source_center_row = float(active_layer["source_row"])
                source_center_col = float(center_col)
                source_field = build_volumetric_source(
                    {"size": self.n},
                    active_layer["source_row"],
                    center_col,
                    heat_source_cfg,
                    next_active_mask,
                )

            heat_zone_mask = source_field > (0.05 * float(heat_source_cfg["peak_value"]))
```
保存帧的片段（`heat_equation.py` 约 222-232）：
```python
            if (step + 1) in save_steps and len(trajectory) < self.num_frames:
                trajectory.append(u.copy())
                if record_masks:
                    active_mask_history.append(active_mask.astype(np.float32).copy())
                source_centers.append(np.array([source_center_row, source_center_col], dtype=np.float32))
                birth_centers.append(np.array([birth_center_row, birth_center_col], dtype=np.float32))
                saved_phase_codes.append(int(phase_code))
                if phase_code == PHASE_DEPOSITION and active_layer is not None:
                    saved_layer_indices.append(int(active_layer["layer_index"]))
                else:
                    saved_layer_indices.append(-1)
```

---

## 设计决策（已与用户确认，照此实现）

- **曲线类型：** 平滑连续随机。
- **生成方法：** 3 种全部实现、config 切换 —— `gp`（RBF 核高斯过程）、`fourier`（随机傅里叶低频级数）、`spline`（随机控制点三次样条）；外加 `constant`（恒功率，= 现状行为）。
- **幅度模型：** 每样本先抽基准 `P0 ~ U[base_range]`，再抽波动幅度 `A ~ U[amp_range]`，曲线 `P(t) = clip(P0 + A·g(t), p_min, p_max)`，其中 `g(t)` 是零均值、单位幅度的归一化平滑波动。`p_min/p_max` 取 `peak_range`。极端样本会在界处出现短暂「饱和平台」，已确认可接受。
- **时间域：** 一条连续曲线贯穿整个构建期 `[0, total_time]`（跨全部层连续漂移）。非沉积阶段（层间停留 / 最终冷却）本就没有热源。
- **`frame_power` 语义：** 存「每帧**实际施加**的源峰值」= 沉积帧记 `P(t_frame)`，非沉积帧记 `0.0`。
- **`source_peak` 标量（process_params[:,1]）：** 变功率模式下存 `P0`（代表值），保证旧消费端不崩。
- **向后兼容：** `power_profile_mode=constant`（默认）时 `power_fn=None`，求解器走原路径，轨迹/解逐位一致；旧 config 无新字段时靠 fallback 默认 constant；旧 `.npz` 不受影响。新 `.npz` 即便在 constant 模式下也会多出 `frame_power` / `power_mode_code` 键和几个 meta 字段（数组内容逐位一致，只是 key 集合变大）——下游按 key 取值不受影响。
- **多模式混合（同一数据集内，Task 8）：** config 新增 `power_profile_mix`（权重比例，如 `constant:1, gp:1, fourier:1, spline:2`）。用**最大余数法**把权重凑成精确整数个数（100 样本 → 20/20/20/40），再用从 `global_seed` 派生的**独立 RNG 确定性打散**到各样本（不动每样本的生成 RNG，单样本仍逐位可复现）。`power_profile_mix` 留空 = 退回单一 `power_profile_mode`。命令行 `--power_profile_mode` 若给出则**强制全体单一模式并清空 mix**（方便快速试跑某一种）。新增逐样本输出 `power_mode_code`（int 码：constant=0/gp=1/fourier=2/spline=3）便于下游不解析 JSON 即可按模式筛样本；每样本 mode 字符串仍照常存进 meta。
- **功率曲线绘图（Task 9）：** 生成每个 split 后，用已保存的 `frame_power`（逐帧实际施加峰值）vs `frame_times` 自动画图，存到 `datasets/<name>/power_plots/`。两类产物：(1) **小多图网格**——每样本一格、标题含序号/模式，超过 `max_per_page`（默认 100）自动分页；(2) 一张**按模式着色的叠加总览**。所有子图 y 轴统一到 `peak_range` 便于横向比较。绘图用独立模块 `plot_power.py`（强制 `Agg` 无头后端，不引入新依赖——matplotlib 已被 `visualize.py` 使用），并带 `python plot_power.py --npz ...` 命令行可对已有 `.npz` 重新画图。开关：`[output] save_power_plots`（默认 true）+ 命令行 `--no_power_plots`。绘图失败（如缺 matplotlib）只告警跳过，绝不影响数据生成。
- **不在本计划范围：** 任何 PINN/训练端（`gc_data.py` 等）的改动；变扫描速度等其他工艺量的时变化；按模式分别给不同 `amp_range`/平滑参数（各模式当前共享同一组幅度/平滑参数）。

### 默认数值（写进 config）
- `power_base_range = 100.0, 7000.0`（= peak_range）
- `power_amp_range = 0.0, 2000.0`（绝对功率单位）
- `power_gp_lengthscale = 0.25`（占总时长比例）
- `power_fourier_modes = 3`
- `power_spline_knots = 5`
- `power_profile_mix =`（空 = 不混合，全部用 `power_profile_mode`；Task 8）
- `save_power_plots = true`（生成时自动画功率曲线；Task 9，写在 `[output]` 段）

---

## File Structure（改动地图）

| 文件 | 动作 | 职责 |
|------|------|------|
| `power_profile.py` | **新建** | 纯函数：采样平滑随机功率曲线，返回 `power_fn` 回调 + 标量元信息。 |
| `tests/conftest.py` | **新建** | 把父目录加入 `sys.path`，使测试能 `import power_profile / utils / main`。 |
| `tests/test_power_profile.py` | **新建** | `power_profile.py` 单元测试（边界、变化、平滑度、可复现、非法 mode）。 |
| `tests/test_variable_power_integration.py` | **新建** | 端到端：跑小型生成，校验 `frame_power` 形状/变化/边界；constant 模式平直。 |
| `utils.py` | 修改 `build_volumetric_source`（573-579） | 增加可选 `peak_value` 覆盖参数。 |
| `heat_equation.py` | 修改 `solve`（123-274）、`generate_sample`（277-355） | 接收并施加 `power_fn`；记录 `frame_power`；构造功率曲线、写 meta。 |
| `main.py` | 修改 `load_config`（73-79）、`_init_arrays`（148-171）、`_generate_split`（227-264）、`generate_heat_2d` 摘要打印（302-309） | 解析新配置；新增 `frame_power` 输出数组与存储。 |
| `config.txt` | 修改 `[heat_source]`（42-47 后追加） | 新增 6 个变功率字段，默认 constant。 |

> **Task 8（多模式混合）** 额外触及：`power_profile.py`（+ `MODE_CODES` / `parse_power_profile_mix` / `assign_sample_modes`）、`main.py`（`load_config` 解析 `power_profile_mix`、argparse 加 `--power_profile_mode`、`apply_overrides` 扩展、`_init_arrays` 加 `power_mode_code` 数组、`_generate_split` 逐样本分配模式并存码）、`config.txt`（加 `power_profile_mix`）、两个测试文件各追加用例。
>
> **Task 9（功率曲线绘图）** 新建 `plot_power.py`；触及 `main.py`（`load_config` 解析 `save_power_plots`、argparse 加 `--power_plots/--no_power_plots`、`apply_overrides` 再加 `output_cfg`、`generate_heat_2d` 存盘后调用绘图）、`config.txt`（`[output]` 加 `save_power_plots`）；新建 `tests/test_plot_power.py`。

---

## Task 1: 新建 `power_profile.py` 与单元测试（TDD）

**Files:**
- Create: `power_profile.py`
- Create: `tests/conftest.py`
- Create: `tests/test_power_profile.py`

- [ ] **Step 1: 写 conftest 让测试能导入顶层模块**

Create `tests/conftest.py`:
```python
import os
import sys

# 把 data_generation 文件夹（tests/ 的父目录）加入 sys.path，
# 使 `import power_profile / utils / main / heat_equation` 可用。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```

- [ ] **Step 2: 写失败测试 `tests/test_power_profile.py`**

```python
import numpy as np
import pytest
from power_profile import sample_power_profile


def _bounds(base=(100.0, 7000.0), amp=(1000.0, 2000.0), pmin=100.0, pmax=7000.0):
    return {"base_range": base, "amp_range": amp, "p_min": pmin, "p_max": pmax}


def _params():
    return {"gp_lengthscale": 0.25, "fourier_modes": 3, "spline_knots": 5}


def test_invalid_mode_raises():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        sample_power_profile("bogus", rng, 1.0, _bounds(), _params())


def test_constant_mode_is_flat():
    rng = np.random.default_rng(0)
    prof = sample_power_profile("constant", rng, 5.0, _bounds(amp=(0.0, 0.0)), _params())
    t = np.linspace(0.0, 5.0, 50)
    P = prof["power_fn"](t)
    assert np.allclose(P, P[0])
    assert abs(P[0] - prof["P0"]) < 1e-6


@pytest.mark.parametrize("mode", ["gp", "fourier", "spline"])
def test_bounds_respected(mode):
    rng = np.random.default_rng(1)
    prof = sample_power_profile(mode, rng, 5.0, _bounds(), _params())
    t = np.linspace(0.0, 5.0, 500)
    P = prof["power_fn"](t)
    assert P.min() >= 100.0 - 1e-6
    assert P.max() <= 7000.0 + 1e-6


@pytest.mark.parametrize("mode", ["gp", "fourier", "spline"])
def test_varies_in_time(mode):
    rng = np.random.default_rng(2)
    prof = sample_power_profile(mode, rng, 5.0, _bounds(amp=(1500.0, 2000.0)), _params())
    t = np.linspace(0.0, 5.0, 500)
    P = prof["power_fn"](t)
    assert float(np.std(P)) > 1.0


@pytest.mark.parametrize("mode", ["gp", "fourier", "spline"])
def test_reproducible_with_seed(mode):
    p1 = sample_power_profile(mode, np.random.default_rng(7), 5.0, _bounds(), _params())
    p2 = sample_power_profile(mode, np.random.default_rng(7), 5.0, _bounds(), _params())
    t = np.linspace(0.0, 5.0, 100)
    assert np.allclose(p1["power_fn"](t), p2["power_fn"](t))


def test_gp_larger_lengthscale_is_smoother():
    t = np.linspace(0.0, 5.0, 500)
    rough = sample_power_profile("gp", np.random.default_rng(3), 5.0,
                                 _bounds(amp=(1500.0, 2000.0)), {"gp_lengthscale": 0.05})
    smooth = sample_power_profile("gp", np.random.default_rng(3), 5.0,
                                  _bounds(amp=(1500.0, 2000.0)), {"gp_lengthscale": 0.5})

    def total_variation(P):
        return float(np.sum(np.abs(np.diff(P))))

    assert total_variation(smooth["power_fn"](t)) < total_variation(rough["power_fn"](t))
```

- [ ] **Step 3: 运行测试确认失败**

Run: `python -m pytest tests/test_power_profile.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'power_profile'`（模块还没建）。

- [ ] **Step 4: 实现 `power_profile.py`**

Create `power_profile.py`:
```python
# power_profile.py
"""时变功率曲线生成器（第一版变功率）。

每个样本的源峰值功率不再恒定，而是一条平滑随机曲线：
    P(t) = clip(P0 + A * g(t), p_min, p_max)
其中 P0 是随机基准、A 是随机波动幅度、g(t) 是零均值单位幅度的平滑波动。
g(t) 的形状由 mode 决定：constant / gp / fourier / spline。

本模块是纯函数（numpy + 可选 scipy），不依赖求解器，便于单测。
"""
import numpy as np

_VALID_MODES = ("constant", "gp", "fourier", "spline")

# 生成 g(t) 的稠密归一化网格点数；越大越精细，512 对 300 帧足够且 GP Cholesky 仍很快。
_N_DENSE = 512


def _normalize_unit_amplitude(g):
    """把 g 平移成零均值，再缩放成 max|g|≈1（全零则原样返回）。"""
    g = np.asarray(g, dtype=np.float64)
    g = g - float(np.mean(g))
    peak = float(np.max(np.abs(g)))
    if peak < 1e-12:
        return np.zeros_like(g)
    return g / peak


def _g_constant(rng, t_norm, params):
    return np.zeros_like(t_norm)


def _g_fourier(rng, t_norm, params):
    """∑_{k=1..modes} a_k sin(2π k t_norm + φ_k)，低频整数频率。"""
    modes = int(params.get("fourier_modes", 3))
    g = np.zeros_like(t_norm)
    for k in range(1, max(modes, 1) + 1):
        a = rng.uniform(0.3, 1.0)
        phi = rng.uniform(0.0, 2.0 * np.pi)
        g = g + a * np.sin(2.0 * np.pi * k * t_norm + phi)
    return _normalize_unit_amplitude(g)


def _g_gp(rng, t_norm, params):
    """RBF 核高斯过程在归一化时间网格上的一次采样。"""
    lengthscale = float(params.get("gp_lengthscale", 0.25))
    n = t_norm.shape[0]
    d = t_norm.reshape(-1, 1) - t_norm.reshape(1, -1)
    K = np.exp(-0.5 * (d / max(lengthscale, 1e-6)) ** 2)
    K = K + 1e-8 * np.eye(n)  # 抖动保证数值正定
    L = np.linalg.cholesky(K)
    z = rng.standard_normal(n)
    g = L @ z
    return _normalize_unit_amplitude(g)


def _g_spline(rng, t_norm, params):
    """knots 个随机控制点的三次样条插值（含端点）。"""
    from scipy.interpolate import CubicSpline
    knots = max(int(params.get("spline_knots", 5)), 2)
    tk = np.linspace(0.0, 1.0, knots)
    vk = rng.uniform(-1.0, 1.0, size=knots)
    cs = CubicSpline(tk, vk, bc_type="natural")
    return _normalize_unit_amplitude(cs(t_norm))


_G_FUNCS = {
    "constant": _g_constant,
    "fourier": _g_fourier,
    "gp": _g_gp,
    "spline": _g_spline,
}


def sample_power_profile(mode, rng, t_end, bounds, params):
    """采样一条 P(t) 功率曲线。

    参数
    ----
    mode : str  —— constant|gp|fourier|spline
    rng  : numpy.random.Generator
    t_end : float —— 曲线时间域 [0, t_end]（物理时间，单位与 frame_times 一致）
    bounds : dict —— {"base_range":(lo,hi), "amp_range":(lo,hi), "p_min":float, "p_max":float}
    params : dict —— {"gp_lengthscale":float, "fourier_modes":int, "spline_knots":int}

    返回
    ----
    dict {"P0":float, "A":float, "mode":str, "power_fn":callable(t_phys)->P}
    其中 power_fn 接受物理时间标量或数组，返回同形状 clip 后的功率。
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"unknown power_profile_mode={mode!r}; expected one of {_VALID_MODES}")

    t_end = max(float(t_end), 1e-8)
    base_lo, base_hi = bounds["base_range"]
    amp_lo, amp_hi = bounds["amp_range"]
    p_min = float(bounds["p_min"])
    p_max = float(bounds["p_max"])

    P0 = float(rng.uniform(base_lo, base_hi))
    A = float(rng.uniform(amp_lo, amp_hi))

    t_norm_dense = np.linspace(0.0, 1.0, _N_DENSE)
    g_dense = _G_FUNCS[mode](rng, t_norm_dense, params)

    def power_fn(t_phys):
        tp = np.asarray(t_phys, dtype=np.float64)
        tn = np.clip(tp / t_end, 0.0, 1.0)
        g = np.interp(tn, t_norm_dense, g_dense)
        return np.clip(P0 + A * g, p_min, p_max)

    return {"P0": P0, "A": A, "mode": mode, "power_fn": power_fn}
```

- [ ] **Step 5: 运行测试确认通过**

Run: `python -m pytest tests/test_power_profile.py -v`
Expected: PASS（全部用例通过）。

- [ ] **Step 6: 提交**

```bash
git add power_profile.py tests/conftest.py tests/test_power_profile.py
git commit -m "feat(datagen): add power_profile module for smooth time-varying power"
```

---

## Task 2: `utils.build_volumetric_source` 增加 `peak_value` 覆盖参数

**Files:**
- Modify: `utils.py:573-579`
- Test: `tests/test_power_profile.py`（追加一个测试）

- [ ] **Step 1: 追加失败测试到 `tests/test_power_profile.py` 末尾**

```python
def test_build_volumetric_source_peak_override():
    import numpy as np
    from utils import build_volumetric_source
    grid_cfg = {"size": 16}
    active = np.ones((16, 16), dtype=bool)
    hs = {"peak_value": 1000.0, "radius": 3.0}
    base = build_volumetric_source(grid_cfg, 8.0, 8.0, hs, active)          # 用 cfg 里的 1000
    override = build_volumetric_source(grid_cfg, 8.0, 8.0, hs, active, peak_value=2000.0)
    assert abs(float(base.max()) - 1000.0) < 1e-6
    assert abs(float(override.max()) - 2000.0) < 1e-6
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_power_profile.py::test_build_volumetric_source_peak_override -v`
Expected: FAIL —— `TypeError: build_volumetric_source() got an unexpected keyword argument 'peak_value'`。

- [ ] **Step 3: 修改 `utils.py:573-579`**

把：
```python
def build_volumetric_source(grid_cfg, source_row, center_col, heat_source_cfg, active_mask):
    n = grid_cfg["size"]
    peak = float(heat_source_cfg["peak_value"])
```
改成：
```python
def build_volumetric_source(grid_cfg, source_row, center_col, heat_source_cfg, active_mask, peak_value=None):
    n = grid_cfg["size"]
    peak = float(heat_source_cfg["peak_value"]) if peak_value is None else float(peak_value)
```
（函数其余行不变。）

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_power_profile.py -v`
Expected: PASS（含新用例）。

- [ ] **Step 5: 提交**

```bash
git add utils.py tests/test_power_profile.py
git commit -m "feat(datagen): build_volumetric_source accepts optional peak_value override"
```

---

## Task 3: `HeatSolver.solve` 接收 `power_fn` 并记录 `frame_power`

**Files:**
- Modify: `heat_equation.py:123`（签名）、循环内热源片段、保存帧片段、返回 dict

- [ ] **Step 1: 改 `solve` 签名（`heat_equation.py:123`）**

把：
```python
    def solve(self, u0, grid_cfg, geometry_cfg, process_cfg, heat_source_cfg, deposition_cfg):
```
改成：
```python
    def solve(self, u0, grid_cfg, geometry_cfg, process_cfg, heat_source_cfg, deposition_cfg, power_fn=None):
```

- [ ] **Step 2: 新增 `frame_power` 累积列表**

在 `trajectory = []`（约 149 行）下一行追加：
```python
        frame_power = []
```

- [ ] **Step 3: 在循环里计算并施加瞬时功率**

把循环内这段（约 166-208）：
```python
            source_field = np.zeros((self.n, self.n), dtype=np.float64)

            if phase_code == PHASE_DEPOSITION and active_layer is not None:
                progressed = min(max(t_mid - active_layer["scan_start"], 0.0), active_layer["travel_time"])
                center_col = active_layer["center_start"] + active_layer["direction_sign"] * scan_speed * progressed
```
改成（新增 `applied_peak = 0.0`）：
```python
            source_field = np.zeros((self.n, self.n), dtype=np.float64)
            applied_peak = 0.0

            if phase_code == PHASE_DEPOSITION and active_layer is not None:
                progressed = min(max(t_mid - active_layer["scan_start"], 0.0), active_layer["travel_time"])
                center_col = active_layer["center_start"] + active_layer["direction_sign"] * scan_speed * progressed
```
然后把同一 `if` 块内构造 source_field 的调用（约 200-206）：
```python
                source_field = build_volumetric_source(
                    {"size": self.n},
                    active_layer["source_row"],
                    center_col,
                    heat_source_cfg,
                    next_active_mask,
                )
```
改成（先算 `applied_peak`，再用它缩放热源）：
```python
                applied_peak = (float(power_fn(t_mid)) if power_fn is not None
                                else float(heat_source_cfg["peak_value"]))
                source_field = build_volumetric_source(
                    {"size": self.n},
                    active_layer["source_row"],
                    center_col,
                    heat_source_cfg,
                    next_active_mask,
                    peak_value=applied_peak,
                )
```

- [ ] **Step 4: 用瞬时功率算热影响区阈值**

把（约 208 行）：
```python
            heat_zone_mask = source_field > (0.05 * float(heat_source_cfg["peak_value"]))
```
改成：
```python
            if applied_peak > 0.0:
                heat_zone_mask = source_field > (0.05 * applied_peak)
            else:
                heat_zone_mask = np.zeros_like(source_field, dtype=bool)
```
> 说明：constant 模式下 `applied_peak == heat_source_cfg["peak_value"]`，阈值与原逻辑逐位相同；非沉积阶段 `source_field` 全 0、`applied_peak==0`，掩码全 False，与原行为一致。

- [ ] **Step 5: 保存帧时记录 `frame_power`**

在保存帧片段里（约 228 行 `saved_phase_codes.append(...)` 之后、`if phase_code == ...` 之前）追加一行：
```python
                frame_power.append(float(applied_peak))
```

- [ ] **Step 6: 返回 dict 增加 `frame_power`**

在 `solve` 末尾 `return {` 字典里（约 245-274），在 `"frame_times": frame_times.astype(np.float32),` 这一行下面追加：
```python
            "frame_power": np.array(frame_power, dtype=np.float32),
```

- [ ] **Step 7: 冒烟自检（无独立测试，靠 Task 7 集成测试覆盖）**

Run: `python -c "import heat_equation; print('import ok')"`
Expected: 打印 `import ok`，无语法错误。

- [ ] **Step 8: 提交**

```bash
git add heat_equation.py
git commit -m "feat(datagen): HeatSolver.solve applies time-varying power_fn and records frame_power"
```

---

## Task 4: `generate_sample` 构造功率曲线、串接 `power_fn`、输出 `frame_power` 与 meta

**Files:**
- Modify: `heat_equation.py:277-355`（`generate_sample`）

- [ ] **Step 1: 改导入（`generate_sample` 函数体顶部，约 288 行）**

把：
```python
    from utils import sample_initial_temperature
```
改成：
```python
    from utils import sample_initial_temperature, build_layer_schedule
    from power_profile import sample_power_profile
```

- [ ] **Step 2: 在采样初值之后、调用 `solver.solve` 之前插入功率曲线构造**

在这两行（约 290-291）之后：
```python
    u0, meta = sample_initial_temperature(grid_cfg, boundary_cfg, geometry_cfg, sampling_cfg, solver.substrate_mask, rng)
    u0[solver.substrate_mask] = np.maximum(u0[solver.substrate_mask], boundary_cfg["T_env"])
```
插入：
```python
    # ---- 时变功率曲线（第一版变功率）----
    # mode=constant 时 power_fn=None，求解器走原恒功率路径（行为与现状逐位一致）。
    heat_source_cfg = dict(heat_source_cfg)  # 局部拷贝，避免改到调用方的 dict
    mode = str(heat_source_cfg.get("power_profile_mode", "constant")).strip().lower()
    power_fn = None
    if mode == "constant":
        profile_meta = {
            "power_profile_mode": "constant",
            "power_P0": float(heat_source_cfg["peak_value"]),
            "power_A": 0.0,
        }
    else:
        sched_preview = build_layer_schedule(grid_cfg, geometry_cfg, process_cfg, heat_source_cfg, deposition_cfg)
        t_end_curve = float(sched_preview["total_time"])
        peak_range = heat_source_cfg["peak_range"]
        bounds = {
            "base_range": tuple(heat_source_cfg.get("power_base_range", peak_range)),
            "amp_range": tuple(heat_source_cfg.get("power_amp_range", (0.0, 2000.0))),
            "p_min": float(peak_range[0]),
            "p_max": float(peak_range[1]),
        }
        params = {
            "gp_lengthscale": float(heat_source_cfg.get("power_gp_lengthscale", 0.25)),
            "fourier_modes": int(heat_source_cfg.get("power_fourier_modes", 3)),
            "spline_knots": int(heat_source_cfg.get("power_spline_knots", 5)),
        }
        profile = sample_power_profile(mode, rng, t_end_curve, bounds, params)
        power_fn = profile["power_fn"]
        # 代表性标量进 process_params 的 source_peak 槽（旧消费端兼容）。
        heat_source_cfg["peak_value"] = profile["P0"]
        profile_meta = {
            "power_profile_mode": mode,
            "power_P0": float(profile["P0"]),
            "power_A": float(profile["A"]),
            "power_gp_lengthscale": params["gp_lengthscale"],
            "power_fourier_modes": params["fourier_modes"],
            "power_spline_knots": params["spline_knots"],
        }
```

- [ ] **Step 3: 给 `solver.solve` 传 `power_fn`**

把（约 293-300）：
```python
    solve_out = solver.solve(
        u0,
        grid_cfg=grid_cfg,
        geometry_cfg=geometry_cfg,
        process_cfg=process_cfg,
        heat_source_cfg=heat_source_cfg,
        deposition_cfg=deposition_cfg,
    )
```
改成：
```python
    solve_out = solver.solve(
        u0,
        grid_cfg=grid_cfg,
        geometry_cfg=geometry_cfg,
        process_cfg=process_cfg,
        heat_source_cfg=heat_source_cfg,
        deposition_cfg=deposition_cfg,
        power_fn=power_fn,
    )
```

- [ ] **Step 4: meta 写入功率曲线信息**

在 `meta.update({ ... })` 调用里（约 310-339），在末尾 `"process_param_names": param_names,` 这一行之后追加：
```python
            **profile_meta,
```
（即把 `profile_meta` 的键并进 meta。）

- [ ] **Step 5: 返回 dict 增加 `frame_power`**

把 `generate_sample` 末尾的 `return {`（约 341-355）里，在 `"frame_times": solve_out["frame_times"],` 之后追加：
```python
        "frame_power": solve_out["frame_power"],
```

- [ ] **Step 6: 冒烟自检**

Run: `python -c "import heat_equation; print('import ok')"`
Expected: 打印 `import ok`。

- [ ] **Step 7: 提交**

```bash
git add heat_equation.py
git commit -m "feat(datagen): generate_sample builds power profile, emits frame_power and meta"
```

---

## Task 5: `main.py` 解析新配置 + 输出 `frame_power`

**Files:**
- Modify: `main.py:73-79`（`heat_source_cfg`）、`148-171`（`_init_arrays`）、`227-264`（`_generate_split`）、`302-309`（摘要打印）

- [ ] **Step 1: `load_config` 的 `heat_source_cfg` 增加新字段（`main.py:73-79`）**

把：
```python
    heat_source_cfg = {
        "enabled": cfg.getboolean("heat_source", "enabled"),
        "peak_mode": cfg.get("heat_source", "peak_mode", fallback="fixed").strip().lower(),
        "peak_value": cfg.getfloat("heat_source", "peak_value"),
        "peak_range": _parse_range(cfg.get("heat_source", "peak_range", fallback="1.0, 2.0")),
        "radius": cfg.getfloat("heat_source", "radius"),
    }
```
改成：
```python
    heat_source_cfg = {
        "enabled": cfg.getboolean("heat_source", "enabled"),
        "peak_mode": cfg.get("heat_source", "peak_mode", fallback="fixed").strip().lower(),
        "peak_value": cfg.getfloat("heat_source", "peak_value"),
        "peak_range": _parse_range(cfg.get("heat_source", "peak_range", fallback="1.0, 2.0")),
        "radius": cfg.getfloat("heat_source", "radius"),
        # ---- 时变功率（第一版变功率）----
        "power_profile_mode": cfg.get("heat_source", "power_profile_mode", fallback="constant").strip().lower(),
        "power_base_range": _parse_range(
            cfg.get("heat_source", "power_base_range",
                    fallback=cfg.get("heat_source", "peak_range", fallback="1.0, 2.0"))),
        "power_amp_range": _parse_range(
            cfg.get("heat_source", "power_amp_range", fallback="0.0, 2000.0"), allow_equal=True),
        "power_gp_lengthscale": cfg.getfloat("heat_source", "power_gp_lengthscale", fallback=0.25),
        "power_fourier_modes": cfg.getint("heat_source", "power_fourier_modes", fallback=3),
        "power_spline_knots": cfg.getint("heat_source", "power_spline_knots", fallback=5),
    }
```
> `allow_equal=True` 允许 `power_amp_range` 写成 `0.0, 0.0`（退化为无波动）。

- [ ] **Step 2: `_init_arrays` 增加 `frame_power` 数组（`main.py:151-160`）**

在 `arrays = {` 字典里，`"frame_times": np.zeros((num_samples, num_frames), dtype=dtype),` 之后追加：
```python
        "frame_power": np.zeros((num_samples, num_frames), dtype=dtype),
```

- [ ] **Step 3: `_generate_split` 存储 `frame_power`（`main.py:248` 附近）**

在 `arrays["frame_times"][i] = sample["frame_times"].astype(dtype, copy=False)` 这一行之后追加：
```python
        arrays["frame_power"][i] = sample["frame_power"].astype(dtype, copy=False)
```

- [ ] **Step 4: 摘要打印加上功率模式（`main.py:302-309`，可选但建议）**

把 `print(` 的 process summary 里 `f"source_radius={heat_source_cfg['radius']} | ...` 那一段，追加一个字段。具体：在该 `print(...)` 的某个 f-string 行末尾插入：
```python
        f"power_profile_mode={heat_source_cfg['power_profile_mode']} | "
```
（放在 `f"source_radius=..."` 行之后、`f"inter_layer_dwell=..."` 行之前即可。）

- [ ] **Step 5: 冒烟自检**

Run: `python -c "import main; main.load_config('config.txt'); print('config ok')"`
Expected: 打印 `config ok`（注意此时 config.txt 还没加新字段，靠 fallback 也应成功）。

- [ ] **Step 6: 提交**

```bash
git add main.py
git commit -m "feat(datagen): parse power-profile config and save frame_power output"
```

---

## Task 6: `config.txt` 增加变功率字段

**Files:**
- Modify: `config.txt`（`[heat_source]` 段，当前 42-47 行）

- [ ] **Step 1: 在 `[heat_source]` 段末尾（`radius = 4.0` 之后）追加**

```ini
# ---- 时变功率（第一版变功率）----
# power_profile_mode: constant=旧行为(恒功率) | gp | fourier | spline
power_profile_mode = constant
# P0 基准功率范围(默认=peak_range)；A 波动幅度范围(绝对功率单位)
power_base_range = 100.0, 7000.0
power_amp_range  = 0.0, 2000.0
# 平滑度: GP 相关长度(占总时长比例) / Fourier 低频模数 / Spline 控制点数
power_gp_lengthscale = 0.25
power_fourier_modes  = 3
power_spline_knots   = 5
```

- [ ] **Step 2: 自检配置可解析**

Run: `python -c "import main; c=main.load_config('config.txt'); print(c[6]['power_profile_mode'])"`
Expected: 打印 `constant`。（`c[6]` 是 `heat_source_cfg`，按 `load_config` 返回顺序：dataset, grid, physics, boundary, geometry, process, **heat_source**=index 6。）

- [ ] **Step 3: 提交**

```bash
git add config.txt
git commit -m "feat(datagen): add time-varying power fields to config.txt (default constant)"
```

---

## Task 7: 端到端集成测试（变功率 + constant 回归）

**Files:**
- Create: `tests/test_variable_power_integration.py`

> 思路：从真实 `config.txt` 派生一份**缩小**配置（小网格、少帧、少样本），分别用 `fourier` 与 `constant` 模式跑一次完整生成，加载产出的 `.npz` 校验 `frame_power`。复用真实 config schema，避免手搓易错的 cfg dict。

- [ ] **Step 1: 写测试 `tests/test_variable_power_integration.py`**

```python
import os
import configparser
import numpy as np


def _write_small_config(src_dir, tmp_path, mode):
    """从真实 config.txt 派生一份小型配置并写入 tmp_path，返回路径。"""
    cfg = configparser.ConfigParser()
    cfg.read(os.path.join(src_dir, "config.txt"), encoding="utf-8-sig")
    cfg["grid"]["size"] = "48"
    cfg["grid"]["num_frames"] = "16"
    cfg["geometry"]["substrate_rows"] = "24"
    cfg["geometry"]["num_layers"] = "2"
    cfg["geometry"]["part_height_max"] = "12"
    # ---- 缩小网格后必须同步收紧的依赖字段，否则在校验/调度阶段就报错 ----
    cfg["process"]["end_col"] = "47"                            # 原 127 >= size 48，resolve_scan_path 会拒绝
    cfg["sampling"]["deep_hotspot_depth_range"] = "13.0, 20.0"  # 原 20,40 超过 substrate_rows-1=23，validate 会拒绝
    cfg["dataset"]["num_samples_train"] = "1"
    cfg["dataset"]["num_samples_val"] = "1"
    cfg["dataset"]["save_path"] = str(tmp_path)
    cfg["dataset"]["name"] = f"vp_{mode}"
    cfg["heat_source"]["power_profile_mode"] = mode
    cfg["heat_source"]["power_amp_range"] = "1500.0, 2500.0"
    out = tmp_path / f"vp_config_{mode}.txt"
    with open(out, "w", encoding="utf-8") as f:
        cfg.write(f)
    return str(out)


def _run_and_load(src_dir, tmp_path, mode):
    import main
    cfg_path = _write_small_config(src_dir, tmp_path, mode)
    configs = main.load_config(cfg_path)
    main.generate_heat_2d(*configs)
    npz_path = os.path.join(str(tmp_path), f"vp_{mode}", f"vp_{mode}_train.npz")
    return np.load(npz_path, allow_pickle=True)


def test_variable_power_end_to_end(tmp_path):
    src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    npz = _run_and_load(src_dir, tmp_path, "fourier")
    assert "frame_power" in npz.files
    fp = npz["frame_power"]
    assert fp.shape == (1, 16)
    dep = fp[0][fp[0] > 0.0]               # 沉积帧（非沉积帧记 0）
    assert dep.size > 0
    assert dep.min() >= 100.0 - 1e-3
    assert dep.max() <= 7000.0 + 1e-3
    assert float(np.std(dep)) > 1.0        # fourier 模式下应随时间变化


def test_constant_mode_frame_power_is_flat(tmp_path):
    src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    npz = _run_and_load(src_dir, tmp_path, "constant")
    fp = npz["frame_power"]
    assert fp.shape == (1, 16)
    dep = fp[0][fp[0] > 0.0]
    assert dep.size > 0
    assert np.allclose(dep, dep[0])        # constant 模式沉积帧应恒定
```

- [ ] **Step 2: 运行集成测试**

Run: `python -m pytest tests/test_variable_power_integration.py -v`
Expected: PASS（两个用例都过）。
> **注意**：缩小网格后必须同步改 `end_col`（原 127 ≥ size 48 会被 `resolve_scan_path` 拒绝）和 `deep_hotspot_depth_range`（原 20,40 超过 `substrate_rows-1=23` 会被 `validate_deposition_and_sampling` 拒绝）——上面的 `_write_small_config` 已包含这两处修正。若仍报几何/时序校验错误（如 total_steps < num_frames），说明派生配置过小，把 `num_frames` 调小即可；当前参数（size=48, 2 层, 16 帧, end_col=47, scan_speed=40, cooldown=2.0）经估算 total_steps≈400，安全。

- [ ] **Step 3: 跑全部测试做总回归**

Run: `python -m pytest tests/ -v`
Expected: PASS（power_profile 单测 + build_volumetric_source + 两个集成用例全过）。

- [ ] **Step 4: 提交**

```bash
git add tests/test_variable_power_integration.py
git commit -m "test(datagen): end-to-end variable-power + constant-regression integration tests"
```

---

## Task 8: 多模式混合（同一数据集内按权重分配功率模式）

> **先把 Task 1–7（单一全局模式）跑通再做本任务。** 本任务让一个数据集里不同样本使用不同功率模式：
> config 写权重 `power_profile_mix`，用最大余数法凑成精确整数个数，再用从 `global_seed` 派生的
> **独立 RNG 确定性打散**到各样本（不动每样本的生成 RNG，单样本仍逐位可复现）。
> `power_profile_mix` 留空 = 退回单一 `power_profile_mode`（与 Task 1–7 行为一致）。
> 命令行 `--power_profile_mode` 若给出则**强制全体单一模式并清空 mix**。
> 另新增逐样本输出 `power_mode_code`（int 码）便于下游不解析 JSON 即可按模式筛样本。

**Files:**
- Modify: `power_profile.py`（+ `MODE_CODES` / `parse_power_profile_mix` / `assign_sample_modes`）
- Modify: `main.py`（`load_config` / argparse / `apply_overrides` / `_init_arrays` / `_generate_split`）
- Modify: `config.txt`（`[heat_source]` 加 `power_profile_mix`）
- Modify: `tests/test_power_profile.py`（追加混合分配单测）
- Modify: `tests/test_variable_power_integration.py`（追加混合端到端用例）

- [ ] **Step 1: 追加失败测试到 `tests/test_power_profile.py` 末尾**

```python
def test_parse_power_profile_mix_basic():
    from power_profile import parse_power_profile_mix
    assert parse_power_profile_mix("") == []
    assert parse_power_profile_mix(None) == []
    mix = parse_power_profile_mix("constant:1, gp:1, fourier:1, spline:2")
    assert mix == [("constant", 1.0), ("gp", 1.0), ("fourier", 1.0), ("spline", 2.0)]


def test_parse_power_profile_mix_invalid():
    from power_profile import parse_power_profile_mix
    with pytest.raises(ValueError):
        parse_power_profile_mix("bogus:1")     # 非法模式
    with pytest.raises(ValueError):
        parse_power_profile_mix("gp:0")        # 权重必须 > 0
    with pytest.raises(ValueError):
        parse_power_profile_mix("gp")          # 缺少 ':weight'


def test_assign_sample_modes_exact_counts():
    from collections import Counter
    from power_profile import parse_power_profile_mix, assign_sample_modes
    mix = parse_power_profile_mix("constant:1, gp:1, fourier:1, spline:2")
    modes = assign_sample_modes(mix, "constant", 100, np.random.default_rng(0))
    assert len(modes) == 100
    c = Counter(modes)
    assert c["constant"] == 20 and c["gp"] == 20 and c["fourier"] == 20 and c["spline"] == 40


def test_assign_sample_modes_reproducible():
    from power_profile import parse_power_profile_mix, assign_sample_modes
    mix = parse_power_profile_mix("gp:1, fourier:1")
    a = assign_sample_modes(mix, "constant", 17, np.random.default_rng(5))
    b = assign_sample_modes(mix, "constant", 17, np.random.default_rng(5))
    assert a == b
    assert len(a) == 17


def test_assign_sample_modes_empty_uses_default():
    from power_profile import assign_sample_modes
    modes = assign_sample_modes([], "fourier", 10, np.random.default_rng(0))
    assert modes == ["fourier"] * 10
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_power_profile.py -k "mix or assign_sample" -v`
Expected: FAIL —— `ImportError: cannot import name 'parse_power_profile_mix'`（函数还没建）。

- [ ] **Step 3: 在 `power_profile.py` 末尾追加实现**

```python
MODE_CODES = {"constant": 0, "gp": 1, "fourier": 2, "spline": 3}


def parse_power_profile_mix(raw):
    """解析 'constant:1, gp:1, fourier:1, spline:2' -> [("constant",1.0), ...]。

    空串 / None -> []（表示不混合，按单一 power_profile_mode 走）。
    每个条目必须是 'mode:weight'，mode 属于合法模式、weight > 0。
    """
    if raw is None:
        return []
    text = str(raw).strip()
    if not text:
        return []
    pairs = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise ValueError(f"power_profile_mix entry {chunk!r} must look like 'mode:weight'")
        mode, weight = chunk.split(":", 1)
        mode = mode.strip().lower()
        if mode not in _VALID_MODES:
            raise ValueError(f"power_profile_mix has unknown mode {mode!r}; expected one of {_VALID_MODES}")
        w = float(weight)
        if w <= 0.0:
            raise ValueError(f"power_profile_mix weight for {mode!r} must be > 0, got {w}")
        pairs.append((mode, w))
    return pairs


def assign_sample_modes(mix, default_mode, num_samples, rng):
    """把 num_samples 个样本分配到各模式，返回长度 num_samples 的模式字符串列表。

    mix 为空 -> 全部 default_mode。否则按权重用最大余数法凑成精确整数个数，
    再用 rng 确定性打散。rng 应是专用于模式分配的独立 Generator（不要复用每样本生成 RNG）。
    """
    if num_samples <= 0:
        return []
    if not mix:
        return [str(default_mode)] * num_samples
    modes = [m for m, _ in mix]
    weights = np.array([w for _, w in mix], dtype=np.float64)
    ideal = weights / float(weights.sum()) * num_samples
    counts = np.floor(ideal).astype(int)
    remainder = int(num_samples - counts.sum())
    # 剩余名额按小数余数从大到小补给（remainder < 模式数，必然够分）
    frac_order = np.argsort(-(ideal - counts))
    for k in range(remainder):
        counts[frac_order[k]] += 1
    assignment = []
    for mode, c in zip(modes, counts):
        assignment.extend([mode] * int(c))
    perm = rng.permutation(len(assignment))
    return [assignment[k] for k in perm]
```

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_power_profile.py -v`
Expected: PASS（含全部新混合用例）。

- [ ] **Step 5: `config.txt` 的 `[heat_source]` 末尾追加（Task 6 字段之后）**

```ini
# ---- 多模式混合(可选, Task 8) ----
# 留空 = 全部用上面的 power_profile_mode；否则按权重分配每种"精确个数"。
# 例: power_profile_mix = constant:1, gp:1, fourier:1, spline:2  (100 样本 -> 20/20/20/40)
power_profile_mix =
```

- [ ] **Step 6: `main.py:load_config` 的 `heat_source_cfg` 追加 `power_profile_mix`（Task 5 改后的字典里）**

在 `"power_spline_knots": ...` 这一行之后追加：
```python
        "power_profile_mix": cfg.get("heat_source", "power_profile_mix", fallback="").strip(),
```
> 这里只存原始字符串；解析与校验在 `_generate_split`（Step 9）调用 `parse_power_profile_mix` 时进行，保证保存进 `.npz` 的 config 记录是人类可读的原文。

- [ ] **Step 7: `main.py` 增加 `--power_profile_mode` 命令行 + 扩展 `apply_overrides`**

(a) 在 `parser.add_argument("--global_seed", ...)` 之后追加：
```python
    parser.add_argument(
        "--power_profile_mode", type=str, default=None,
        choices=["constant", "gp", "fourier", "spline"],
        help="若给出则强制全体样本用此单一功率模式，覆盖 config 的 power_profile_mix",
    )
```

(b) 把 `apply_overrides` 签名与函数体改成（增加 `heat_source_cfg` 形参与一段覆盖逻辑）：
```python
def apply_overrides(dataset_cfg, physics_cfg, seed_cfg, heat_source_cfg, args):
    if args.num_samples_train is not None:
        dataset_cfg["num_samples_train"] = args.num_samples_train
    if args.num_samples_val is not None:
        dataset_cfg["num_samples_val"] = args.num_samples_val
    if args.save_path is not None:
        dataset_cfg["save_path"] = args.save_path
    if args.alpha is not None:
        physics_cfg["alpha"] = args.alpha
    if args.global_seed is not None:
        seed_cfg["global_seed"] = args.global_seed
    if args.power_profile_mode is not None:
        heat_source_cfg["power_profile_mode"] = args.power_profile_mode
        heat_source_cfg["power_profile_mix"] = ""   # 命令行单一模式覆盖 mix
```

(c) 把 `main()` 里的调用点：
```python
        apply_overrides(dataset_cfg, physics_cfg, seed_cfg, args)
```
改成：
```python
        apply_overrides(dataset_cfg, physics_cfg, seed_cfg, heat_source_cfg, args)
```

- [ ] **Step 8: `main.py:_init_arrays` 增加 `power_mode_code` 数组（Task 5 改后）**

在 `arrays = {` 字典里，`"frame_power": np.zeros((num_samples, num_frames), dtype=dtype),`（Task 5 加的）之后追加：
```python
        "power_mode_code": np.full((num_samples,), -1, dtype=np.int32),
```
> 单一模式时该数组是常量（全 0 = constant 等），始终输出，保证 schema 统一。

- [ ] **Step 9: `main.py:_generate_split` 逐样本分配模式 + 存 `power_mode_code`**

(a) 在函数顶部 import 处（Task 5/原有）追加：
```python
    from power_profile import parse_power_profile_mix, assign_sample_modes, MODE_CODES
```

(b) 在 `arrays = _init_arrays(...)` 之后、`for i in tqdm(...)` 之前插入：
```python
    mix = parse_power_profile_mix(heat_source_cfg.get("power_profile_mix", ""))
    default_mode = str(heat_source_cfg.get("power_profile_mode", "constant")).strip().lower()
    mode_rng = make_child_rng(global_seed, f"{split}__power_mode", 0)  # 专用流(split 标签区分)，不影响每样本生成 RNG
    # 注意：sample_idx 必须 >= 0（np.random.SeedSequence 不接受负数），靠 split 标签 __power_mode 与每样本流区分
    sample_modes = assign_sample_modes(mix, default_mode, num_samples, mode_rng)
```

(c) 在循环里、`sample_process_parameters(...)` 返回 `sample_source_cfg` 之后，覆盖该样本的模式：
```python
        sample_source_cfg["power_profile_mode"] = sample_modes[i]
```

(d) 在循环里存储数组的那一段，追加（与 Task 5 的 `arrays["frame_power"][i] = ...` 相邻即可）：
```python
        arrays["power_mode_code"][i] = int(MODE_CODES.get(sample_modes[i], -1))
```

(e)（可选）`generate_heat_2d` 摘要打印里把 `power_profile_mode` 那段补上 mix：
```python
        f"power_profile_mode={heat_source_cfg['power_profile_mode']} | "
        f"power_profile_mix={heat_source_cfg.get('power_profile_mix','') or '(single)'} | "
```

- [ ] **Step 10: 追加混合端到端测试 `tests/test_variable_power_integration.py` 末尾**

```python
def test_mixed_modes_end_to_end(tmp_path):
    import main
    src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = configparser.ConfigParser()
    cfg.read(os.path.join(src_dir, "config.txt"), encoding="utf-8-sig")
    # 同 _write_small_config 的缩小 + 依赖字段修正
    cfg["grid"]["size"] = "48"
    cfg["grid"]["num_frames"] = "16"
    cfg["geometry"]["substrate_rows"] = "24"
    cfg["geometry"]["num_layers"] = "2"
    cfg["geometry"]["part_height_max"] = "12"
    cfg["process"]["end_col"] = "47"
    cfg["sampling"]["deep_hotspot_depth_range"] = "13.0, 20.0"
    cfg["dataset"]["num_samples_train"] = "4"
    cfg["dataset"]["num_samples_val"] = "1"
    cfg["dataset"]["save_path"] = str(tmp_path)
    cfg["dataset"]["name"] = "vp_mix"
    cfg["heat_source"]["power_profile_mix"] = "constant:1, fourier:1"   # 4 样本 -> 各 2 个
    cfg["heat_source"]["power_amp_range"] = "1500.0, 2500.0"
    out = tmp_path / "vp_mix.txt"
    with open(out, "w", encoding="utf-8") as f:
        cfg.write(f)

    configs = main.load_config(str(out))
    main.generate_heat_2d(*configs)
    npz = np.load(os.path.join(str(tmp_path), "vp_mix", "vp_mix_train.npz"), allow_pickle=True)

    codes = npz["power_mode_code"]
    assert codes.shape == (4,)
    assert (codes == 0).sum() == 2 and (codes == 2).sum() == 2   # constant=0, fourier=2

    fp = npz["frame_power"]
    for i in range(4):
        dep = fp[i][fp[i] > 0.0]
        assert dep.size > 0
        if codes[i] == 0:
            assert np.allclose(dep, dep[0])          # constant 样本沉积帧平直
        else:
            assert float(np.std(dep)) > 1.0          # fourier 样本随时间变化
```

- [ ] **Step 11: 全量回归**

Run: `python -m pytest tests/ -v`
Expected: PASS（power_profile 单测含 mix/assign、build_volumetric_source、三个集成用例全过）。

- [ ] **Step 12: 提交**

```bash
git add power_profile.py main.py config.txt tests/test_power_profile.py tests/test_variable_power_integration.py
git commit -m "feat(datagen): per-sample mixed power modes via weighted power_profile_mix + power_mode_code"
```

---

## Task 9: 生成时自动画功率-时间曲线

> **Task 1–8 跑通后再做。** 每个 split 生成并存盘后，用已保存的 `frame_power`（逐帧实际施加峰值）
> vs `frame_times` 画图，存到 `datasets/<name>/power_plots/`。两类产物：小多图网格（每样本一格、
> 超 `max_per_page` 自动分页）+ 一张按模式着色的叠加总览。y 轴统一到 `peak_range` 便于横向比较。
> 用独立模块 `plot_power.py`（强制 `Agg` 无头后端）；matplotlib 已是 `visualize.py` 依赖，不新增依赖。
> 绘图失败只告警跳过，绝不影响数据生成。

**Files:**
- Create: `plot_power.py`
- Create: `tests/test_plot_power.py`
- Modify: `main.py`（`load_config` / argparse / `apply_overrides` / `generate_heat_2d`）
- Modify: `config.txt`（`[output]` 加 `save_power_plots`）

- [ ] **Step 1: 写冒烟测试 `tests/test_plot_power.py`**

```python
import os
import numpy as np
from plot_power import plot_power_curves


def test_plot_power_curves_writes_files(tmp_path):
    S, F = 6, 20
    t = np.tile(np.linspace(0.0, 4.0, F), (S, 1))
    rng = np.random.default_rng(0)
    fp = np.clip(3000.0 + 1500.0 * np.sin(t + rng.uniform(0.0, 1.0, (S, 1))), 100.0, 7000.0)
    fp[:, -3:] = 0.0                                    # 模拟末尾冷却段(源关闭)
    codes = np.array([0, 1, 2, 3, 1, 2])
    out = plot_power_curves(t, fp, str(tmp_path), "train",
                            power_mode_code=codes, peak_range=(100.0, 7000.0))
    assert len(out) >= 2                                # 至少 1 张网格 + 1 张叠加
    for p in out:
        assert os.path.exists(p)


def test_plot_power_curves_paginates(tmp_path):
    S, F = 5, 10
    t = np.tile(np.linspace(0.0, 1.0, F), (S, 1))
    fp = np.ones((S, F)) * 1000.0
    out = plot_power_curves(t, fp, str(tmp_path), "val", max_per_page=2)
    grids = [p for p in out if "grid" in os.path.basename(p)]
    assert len(grids) == 3                              # 5 样本 / 每页 2 -> 3 页网格
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_plot_power.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'plot_power'`。

- [ ] **Step 3: 实现 `plot_power.py`**

```python
# plot_power.py
"""把每个样本的功率随时间曲线画出来，便于肉眼检查变功率数据。

输入用生成时已保存的 frame_power(逐帧实际施加峰值，非沉积帧为 0) 与 frame_times。
强制 Agg 后端，保证无显示环境(批量生成)下也能出图。
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

_CODE_TO_MODE = {0: "constant", 1: "gp", 2: "fourier", 3: "spline", -1: "?"}
_MODE_COLORS = {
    "constant": "tab:gray", "gp": "tab:blue",
    "fourier": "tab:orange", "spline": "tab:green", "?": "k",
}


def _mode_label(code, meta):
    if isinstance(meta, dict) and meta.get("power_profile_mode"):
        return str(meta["power_profile_mode"])
    return _CODE_TO_MODE.get(int(code), "?")


def plot_power_curves(frame_times, frame_power, save_dir, split,
                      power_mode_code=None, peak_range=None, metas=None,
                      max_per_page=100, dpi=150):
    """画功率-时间曲线，返回写出的 PNG 路径列表。

    frame_times : (S, F) 逐样本逐帧时间
    frame_power : (S, F) 逐样本逐帧实际施加峰值
    """
    frame_times = np.asarray(frame_times, dtype=np.float64)
    frame_power = np.asarray(frame_power, dtype=np.float64)
    num_samples = frame_power.shape[0]
    if num_samples == 0:
        return []
    if power_mode_code is None:
        power_mode_code = np.full(num_samples, -1, dtype=int)
    power_mode_code = np.asarray(power_mode_code).reshape(-1)

    os.makedirs(save_dir, exist_ok=True)
    ylim = None
    if peak_range is not None:
        ylo, yhi = float(peak_range[0]), float(peak_range[1])
        pad = 0.05 * (yhi - ylo)
        ylim = (ylo - pad, yhi + pad)

    written = []

    # ---- 1) 小多图网格(每样本一格)，超过 max_per_page 自动分页 ----
    num_pages = int(math.ceil(num_samples / max_per_page))
    for page in range(num_pages):
        lo = page * max_per_page
        hi = min(lo + max_per_page, num_samples)
        count = hi - lo
        ncols = min(10, max(1, int(math.ceil(math.sqrt(count)))))
        nrows = int(math.ceil(count / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 1.8 * nrows), squeeze=False)
        for k in range(nrows * ncols):
            ax = axes[k // ncols][k % ncols]
            idx = lo + k
            if idx >= hi:
                ax.axis("off")
                continue
            meta = metas[idx] if (metas is not None and idx < len(metas)) else None
            mode = _mode_label(power_mode_code[idx], meta)
            ax.plot(frame_times[idx], frame_power[idx], lw=0.9, color=_MODE_COLORS.get(mode, "k"))
            ax.set_title(f"#{idx} {mode}", fontsize=7)
            if ylim is not None:
                ax.set_ylim(*ylim)
            ax.tick_params(labelsize=5)
        fig.suptitle(f"power curves | split={split} | samples {lo}-{hi - 1}", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        suffix = f"_p{page + 1:02d}" if num_pages > 1 else ""
        out = os.path.join(save_dir, f"power_curves_{split}_grid{suffix}.png")
        fig.savefig(out, dpi=dpi)
        plt.close(fig)
        written.append(out)

    # ---- 2) 按模式着色的叠加总览 ----
    fig, ax = plt.subplots(figsize=(8, 5))
    seen = set()
    for idx in range(num_samples):
        meta = metas[idx] if (metas is not None and idx < len(metas)) else None
        mode = _mode_label(power_mode_code[idx], meta)
        label = mode if mode not in seen else None
        seen.add(mode)
        ax.plot(frame_times[idx], frame_power[idx], lw=0.6, alpha=0.5,
                color=_MODE_COLORS.get(mode, "k"), label=label)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("time")
    ax.set_ylabel("applied source peak power")
    ax.set_title(f"power curves overlay | split={split} | n={num_samples}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(save_dir, f"power_curves_{split}_overlay.png")
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    written.append(out)
    return written


def _main():
    import argparse
    import ast
    import json

    parser = argparse.ArgumentParser(description="plot power-vs-time curves from a generated .npz")
    parser.add_argument("--npz", required=True)
    parser.add_argument("--save_dir", default=None)
    parser.add_argument("--max_per_page", type=int, default=100)
    args = parser.parse_args()

    with np.load(args.npz, allow_pickle=True) as d:
        frame_times = d["frame_times"]
        frame_power = d["frame_power"]
        power_mode_code = d["power_mode_code"] if "power_mode_code" in d.files else None
        peak_range = None
        if "config_heat_source" in d.files:
            raw = d["config_heat_source"]
            raw = raw.item() if hasattr(raw, "item") else raw
            try:
                peak_range = ast.literal_eval(str(raw)).get("peak_range")
            except (ValueError, SyntaxError, AttributeError):
                peak_range = None
        metas = None
        if "metas" in d.files:
            metas = []
            for m in d["metas"]:
                mm = m.item() if hasattr(m, "item") else m
                try:
                    metas.append(json.loads(str(mm)))
                except json.JSONDecodeError:
                    metas.append(None)

    split = os.path.splitext(os.path.basename(args.npz))[0]
    save_dir = args.save_dir or os.path.join(os.path.dirname(os.path.abspath(args.npz)), "power_plots")
    out = plot_power_curves(frame_times, frame_power, save_dir, split,
                            power_mode_code=power_mode_code, peak_range=peak_range,
                            metas=metas, max_per_page=args.max_per_page)
    print("wrote:")
    for p in out:
        print("  " + p)


if __name__ == "__main__":
    _main()
```

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_plot_power.py -v`
Expected: PASS（两个冒烟用例通过，PNG 落地）。

- [ ] **Step 5: `config.txt` 的 `[output]` 段追加**

```ini
save_power_plots = true
```

- [ ] **Step 6: `main.py:load_config` 的 `output_cfg` 追加（约 111-117）**

在 `output_cfg = {` 字典里追加：
```python
        "save_power_plots": cfg.getboolean("output", "save_power_plots", fallback=True),
```

- [ ] **Step 7: `main.py` 加命令行开关 + 再扩展 `apply_overrides`（Task 8 改后）**

(a) argparse（`--power_profile_mode` 之后）追加：
```python
    parser.add_argument("--power_plots", dest="power_plots", action="store_true", default=None,
                        help="生成时画功率-时间曲线(覆盖 config 的 save_power_plots)")
    parser.add_argument("--no_power_plots", dest="power_plots", action="store_false",
                        help="生成时不画功率曲线")
```

(b) `apply_overrides` 签名再加 `output_cfg`，并在末尾追加：
```python
def apply_overrides(dataset_cfg, physics_cfg, seed_cfg, heat_source_cfg, output_cfg, args):
    ...  # Task 8 已有的若干分支保持不变
    if args.power_plots is not None:
        output_cfg["save_power_plots"] = args.power_plots
```

(c) `main()` 里调用点（Task 8 改成 5 参后）再加 `output_cfg`：
```python
        apply_overrides(dataset_cfg, physics_cfg, seed_cfg, heat_source_cfg, output_cfg, args)
```

- [ ] **Step 8: `main.py:generate_heat_2d` 存盘后画图**

在 split 循环里、`_save_dataset(...)` 调用之后追加：
```python
        if output_cfg.get("save_power_plots", True):
            try:
                from plot_power import plot_power_curves
                plot_dir = os.path.join(save_root, "power_plots")
                written = plot_power_curves(
                    arrays["frame_times"],
                    arrays["frame_power"],
                    plot_dir,
                    split,
                    power_mode_code=arrays.get("power_mode_code"),
                    peak_range=heat_source_cfg["peak_range"],
                    metas=arrays["metas"],
                )
                print(f"power plots: wrote {len(written)} file(s) to {plot_dir}")
            except ImportError as exc:
                print(f"[warn] skip power plots (matplotlib unavailable?): {exc}")
```
> 此处用内存中的 `arrays`（`metas` 还是 dict，含 `power_profile_mode`；`frame_power`/`frame_times` 已填好），无需重读 npz。

- [ ] **Step 9: 在集成测试里加一行断言绘图产物已生成（`tests/test_variable_power_integration.py`）**

在 `test_constant_mode_frame_power_is_flat` 末尾追加：
```python
    plot_dir = os.path.join(str(tmp_path), "vp_constant", "power_plots")
    assert os.path.exists(os.path.join(plot_dir, "power_curves_train_grid.png"))
    assert os.path.exists(os.path.join(plot_dir, "power_curves_train_overlay.png"))
```

- [ ] **Step 10: 全量回归**

Run: `python -m pytest tests/ -v`
Expected: PASS（含 plot 冒烟、绘图产物断言、前面所有用例）。

- [ ] **Step 11: 提交**

```bash
git add plot_power.py main.py config.txt tests/test_plot_power.py tests/test_variable_power_integration.py
git commit -m "feat(datagen): auto-plot per-sample power-vs-time curves on generation"
```

---

## 验证生成真实数据（手动，非自动测试）

实现完成后，生成一份小规模变功率数据集肉眼检查（用命令行开关切模式，**不必改 config.txt**）：
```bash
# 单一模式（fourier / gp / spline / constant）：
python main.py --config config.txt --power_profile_mode fourier --num_samples_train 4 --num_samples_val 2
```
检查产出的 `datasets/ded_heat_2d/ded_heat_2d_train.npz`：
```python
import numpy as np
d = np.load("datasets/ded_heat_2d/ded_heat_2d_train.npz", allow_pickle=True)
fp = d["frame_power"]
print("frame_power shape:", fp.shape)         # (4, num_frames)
print("sample0 沉积帧 P 范围:", fp[0][fp[0]>0].min(), fp[0][fp[0]>0].max())
print("逐样本是否各异:", [round(float(fp[i][fp[i]>0].std()),1) for i in range(4)])
print("power_mode_code:", d["power_mode_code"])
```
确认每个样本的功率随时间平滑波动、在 [100,7000] 内、样本间各异。

**功率曲线图**（Task 9）会在生成时自动写到 `datasets/ded_heat_2d/power_plots/`：`power_curves_train_grid*.png`（小多图网格，每样本一格）和 `power_curves_train_overlay.png`（按模式着色叠加）。直接打开看即可。若想对某个已有 `.npz` 重新画：
```bash
python plot_power.py --npz datasets/ded_heat_2d/ded_heat_2d_train.npz
```

**多模式混合**（Task 8）：把 `config.txt` 的 `power_profile_mix` 设为 `constant:1, gp:1, fourier:1, spline:2`，再生成（注意：命令行别带 `--power_profile_mode`，否则会覆盖 mix）：
```bash
python main.py --config config.txt --num_samples_train 20 --num_samples_val 4
```
```python
import numpy as np
from collections import Counter
d = np.load("datasets/ded_heat_2d/ded_heat_2d_train.npz", allow_pickle=True)
print("各模式个数:", Counter(d["power_mode_code"].tolist()))   # 期望 {0:4,1:4,2:4,3:8}
```
确认个数与权重一致、constant 样本（code 0）沉积帧平直、其余样本随时间波动。检查无误后把 `config.txt` 改回你要的最终设置。

---

## Self-Review（计划作者自查记录）

- **Spec coverage：** 3 种方法 + constant（Task 1）；幅度 P0+A 裁剪（Task 1 `sample_power_profile`）；连续单曲线贯穿 total_time（Task 4 用 `build_layer_schedule.total_time`）；frame_power 沉积帧记 P、非沉积记 0（Task 3）；source_peak 存 P0（Task 4 覆写 `heat_source_cfg["peak_value"]`）；向后兼容 constant=None 路径（Task 3/4）；config 字段（Task 5/6）；新输出键 frame_power（Task 5）；**多模式混合：权重→精确个数、确定性打散、CLI 覆盖、power_mode_code 输出（Task 8）**；**生成时自动画功率-时间曲线：小多图网格+叠加总览、独立 Agg 模块、可对已有 npz 重画、绘图失败只告警（Task 9）**。全部有对应任务。
- **Placeholder scan：** 无 TBD/TODO；每个代码步给出完整代码。
- **Type/名称一致性：** `power_fn`、`frame_power`、`power_profile_mode`、`sample_power_profile(mode,rng,t_end,bounds,params)→{"P0","A","mode","power_fn"}`、`build_volumetric_source(...,peak_value=None)` 在各 Task 间一致；`bounds` 键 `base_range/amp_range/p_min/p_max` 与 `params` 键 `gp_lengthscale/fourier_modes/spline_knots` 在 Task 1/4/测试中一致。
- **已知风险：** 集成测试的缩小配置是按时序估算的（见 Task 7 Step 2 备注）；若失败按提示微调 num_frames。Task 7 的派生配置已修正缩网格后 `end_col`/`deep_hotspot_depth_range` 越界两处 bug。
- **Task 8 兼容性：** `power_profile_mix` 留空时 `assign_sample_modes` 返回全 `default_mode`，逐样本行为与 Task 1–7 完全一致；模式分配用独立 `mode_rng`（split 标签 `__power_mode`、idx=0；idx 须非负，`SeedSequence` 不接受负数），不消耗也不偏移每样本生成 RNG，故单样本结果逐位可复现。CLI `--power_profile_mode` 同时清空 mix，避免二者冲突。

---

## 给新窗口的执行建议

- 用 **superpowers:subagent-driven-development**（推荐）或 **superpowers:executing-plans** 按 Task 顺序执行。
- **先把 Task 1–7（单一全局模式）完整跑通并回归**，再做 Task 8（多模式混合），最后做 Task 9（功率曲线绘图）。Task 8/9 都是在前面之上的独立增量，可分阶段验证。
- 运行环境：用本项目（fourier-neural-operator）的 Python 环境（已含 numpy/scipy）；测试需要 `pytest`（没有就 `pip install pytest`）。
- **严格遵守向后兼容**：任何改动后，`power_profile_mode=constant` 必须让生成结果与改动前一致（Task 7 的 constant 用例 + 可选地对改动前后各跑一份 constant 数据对比 `solutions` 数组）。
- **不要触碰** PINN/训练端代码（`PINTO/.../PINTO_AM_GlobalCond_multilayers` 等）—— 下游消费 `frame_power` 是后续独立工作。
