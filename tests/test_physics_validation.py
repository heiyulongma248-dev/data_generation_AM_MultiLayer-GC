"""物理求解器的能量正确性验证（确定性、快速）。

用固定活性区直接驱动 solver._assemble + 后向欧拉单步，隔离验证：
  A) 绝热纯导热守恒内能(ΣT)
  B) 无散热时 内能增量 = 激光输入(能量守恒)
  C) 有对流+辐射、无源时 能量单调下降且不低于环境
"""
import numpy as np
import scipy.sparse.linalg as spla

from heat_equation import HeatSolver


def _solver(n=40, dx_mm=0.5, dt=0.05, const_props=True, h=0.0, rad=False, latent=False, nli=1):
    dx = dx_mm / 1000.0
    grid = {"size": n, "dx": dx, "dt": dt, "num_frames": 1, "dx_mm": dx_mm}
    mat = {
        "name": "316L", "density": 7950.0,
        "k_a": 0.0 if const_props else 0.0125, "k_b": 15.0,
        "cp_a": 0.0 if const_props else 0.15, "cp_b": 500.0,
        "solidus": 1658.0, "liquidus": 1723.0, "latent_heat": 260000.0,
        "latent_heat_enabled": latent,
        "emissivity": 0.40, "absorptivity": 0.34,
    }
    bnd = {"T_env": 298.0, "h_conv": h, "h_bottom": h, "radiation_enabled": rad}
    geo = {"substrate_rows": n // 2, "num_layers": 1, "part_height_max": 1, "wall_thickness_m": 0.0025}
    nm = {"dt": dt, "num_frames": 1, "nonlinear_iters": nli}
    out = {"save_active_masks": False, "save_activation_times": False}
    return HeatSolver(grid, mat, bnd, geo, nm, out)


def _step(solver, active, T, source, n_steps):
    T = T.copy()
    for _ in range(n_steps):
        a_mat, b, pos = solver._assemble(active, T, T, source)
        x = spla.spsolve(a_mat.tocsc(), b)
        new_t = np.full((solver.n, solver.n), solver.t_env, dtype=np.float64)
        new_t[pos[:, 0], pos[:, 1]] = x
        T = new_t
    return T


def test_adiabatic_conduction_conserves_energy():
    s = _solver(h=0.0, rad=False, const_props=True)
    active = s.substrate_mask.copy()
    rng = np.random.default_rng(0)
    T = np.full((s.n, s.n), s.t_env)
    T[active] = rng.uniform(400.0, 1500.0, int(active.sum()))
    sum0 = float(T[active].sum())
    T2 = _step(s, active, T, np.zeros((s.n, s.n)), 50)
    sum1 = float(T2[active].sum())
    assert abs(sum1 - sum0) / sum0 < 1e-6        # 绝热纯导热：ΣT 守恒


def test_source_energy_balance_no_losses():
    s = _solver(h=0.0, rad=False, const_props=True)
    active = s.substrate_mask.copy()
    T = np.full((s.n, s.n), s.t_env)
    ii, jj = np.meshgrid(np.arange(s.n), np.arange(s.n), indexing="ij")
    cr, cc = s.substrate_rows // 2, s.n // 2
    g = np.exp(-((ii - cr) ** 2 + (jj - cc) ** 2) / (2 * 3.0 ** 2)) * active
    p_per_depth = 1000.0  # W/m（任意）
    source = g * p_per_depth / (g.sum() * s.dx * s.dx)   # Σ source*dx^2 = p_per_depth
    n_steps = 40
    T2 = _step(s, active, T, source, n_steps)
    rho_cp = float(s.material.rho_cp(300.0))             # const
    d_u = rho_cp * s.dx * s.dx * float(T2[active].sum() - T[active].sum())
    e_in = n_steps * s.dt * p_per_depth
    assert abs(d_u - e_in) / e_in < 1e-3                 # 无散热：内能增 = 输入


def test_lossy_cooling_decreases_and_bounded():
    s = _solver(h=20.0, rad=True, const_props=True)
    active = s.substrate_mask.copy()
    T = np.full((s.n, s.n), s.t_env)
    T[active] = 1500.0
    mean0 = float(T[active].mean())
    T2 = _step(s, active, T, np.zeros((s.n, s.n)), 50)
    assert float(T2[active].mean()) < mean0             # 散热使平均温下降
    assert float(T2[active].min()) >= s.t_env - 1.0      # 不会低于环境


def test_latent_heat_enthalpy_balance_across_mushy():
    """潜热能量守恒：均匀块、均匀源、无散热，加热穿过整个熔程；
    输入能量 == 显热焓增 + 潜热(L*Δf_l)，验证等效比热法的能量自洽。"""
    s = _solver(const_props=False, h=0.0, rad=False, latent=True, nli=3, dt=0.02)
    active = s.substrate_mask.copy()
    T0 = 1600.0  # 略低于 solidus 1658
    T = np.full((s.n, s.n), s.t_env)
    T[active] = T0
    q = 2.4e9  # 均匀体积源 [W/m^3]
    source = np.zeros((s.n, s.n))
    source[active] = q
    n_steps = 60
    T2 = _step(s, active, T, source, n_steps)
    Tf = float(T2[active].mean())
    assert Tf > 1723.0          # 应越过整个熔程到液相

    rho = float(s.material.density)
    cp_a, cp_b, L = s.material.cp_a, s.material.cp_b, s.material.latent_heat
    # 显热比焓 H_sens(T)=cp_a/2 T^2 + cp_b T  [J/kg]
    def h_sens(t):
        return 0.5 * cp_a * t * t + cp_b * t
    fl0 = float(np.asarray(s.material.liquid_fraction(T0)))
    flf = float(np.asarray(s.material.liquid_fraction(Tf)))
    dU_pv = rho * ((h_sens(Tf) - h_sens(T0)) + L * (flf - fl0))   # 单位体积焓增 [J/m^3]
    e_in_pv = n_steps * s.dt * q                                  # 单位体积输入 [J/m^3]
    assert abs(e_in_pv - dU_pv) / e_in_pv < 0.02                  # 焓平衡 <2%


def test_latent_lowers_peak_vs_no_latent():
    """同样输入下，开潜热的峰值温度应低于关潜热（能量被潜热吸收）。"""
    q = 2.4e9
    n_steps = 60
    res = {}
    for latent in (False, True):
        s = _solver(const_props=False, h=0.0, rad=False, latent=latent, nli=3, dt=0.02)
        active = s.substrate_mask.copy()
        T = np.full((s.n, s.n), s.t_env)
        T[active] = 1600.0
        source = np.zeros((s.n, s.n))
        source[active] = q
        T2 = _step(s, active, T, source, n_steps)
        res[latent] = float(T2[active].mean())
    assert res[True] < res[False] - 50.0     # 潜热明显降低峰值
