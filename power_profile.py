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


def assign_sample_modes(mix, default_mode, num_samples, rng, order="shuffle"):
    """把 num_samples 个样本分配到各模式，返回长度 num_samples 的模式字符串列表。

    mix 为空 -> 全部 default_mode。

    order 控制排放方式：
      - "round_robin": 按 mix 顺序循环交错(mode[i] = modes[i % len(modes)])，忽略权重、不打乱。
                       每 len(modes) 个含每种类型各一次；取任意前缀类型都均衡，
                       适合"只用前 N 个样本"的场景。shuffle 交给训练端。
      - "blocked":     按权重(最大余数法)分配数量，同类型连续排列，不打乱。
      - "shuffle"(默认): 按权重分配数量后用 rng 随机打散。
    rng 应是专用于模式分配的独立 Generator（不要复用每样本生成 RNG）。
    """
    if num_samples <= 0:
        return []
    if not mix:
        return [str(default_mode)] * num_samples
    modes = [m for m, _ in mix]
    if order == "round_robin":
        return [modes[i % len(modes)] for i in range(num_samples)]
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
    if order == "blocked":
        return assignment
    perm = rng.permutation(len(assignment))
    return [assignment[k] for k in perm]
