import numpy as np
import pytest

from materials import Material


def _cfg():
    return {
        "name": "316L",
        "density": 7950.0,
        "k_a": 0.0125,
        "k_b": 9.8,
        "cp_a": 0.15,
        "cp_b": 425.0,
        "solidus": 1658.0,
        "liquidus": 1723.0,
        "latent_heat": 260000.0,
        "emissivity": 0.40,
        "absorptivity": 0.34,
    }


def test_k_linear_values():
    m = Material(_cfg())
    assert abs(m.k(298.0) - (0.0125 * 298 + 9.8)) < 1e-9
    assert abs(m.k(1673.0) - (0.0125 * 1673 + 9.8)) < 1e-9
    assert 13.0 < m.k(298.0) < 14.0          # 室温 ~13.5
    assert 29.0 < m.k(1673.0) < 32.0         # 近熔点 ~31


def test_cp_values_and_increase():
    m = Material(_cfg())
    assert 450.0 < m.cp(298.0) < 490.0       # 室温 ~470
    assert m.cp(1673.0) > m.cp(298.0)


def test_rho_constant_scalar_and_array():
    m = Material(_cfg())
    assert m.rho(298.0) == 7950.0
    assert m.rho(1500.0) == 7950.0
    r = m.rho(np.array([300.0, 1000.0, 1700.0]))
    assert np.all(np.asarray(r) == 7950.0)


def test_vectorized_monotonic_positive():
    m = Material(_cfg())
    T = np.linspace(300.0, 1700.0, 50)
    k = m.k(T)
    cp = m.cp(T)
    assert k.shape == T.shape and cp.shape == T.shape
    assert np.all(np.diff(k) > 0)            # 单调增
    assert np.all(np.diff(cp) > 0)
    assert np.all(k > 0) and np.all(cp > 0)


def test_scalar_returns_float():
    m = Material(_cfg())
    assert isinstance(m.k(500.0), float)
    assert isinstance(m.cp(500.0), float)
    assert isinstance(m.rho(500.0), float)


def test_constants_exposed():
    m = Material(_cfg())
    assert m.density == 7950.0
    assert m.solidus == 1658.0 and m.liquidus == 1723.0
    assert m.latent_heat == 260000.0
    assert m.emissivity == 0.40 and m.absorptivity == 0.34
    assert m.name == "316L"


def test_alpha_helper():
    m = Material(_cfg())
    # 热扩散率 alpha = k/(rho*cp)，室温应在 ~3-4e-6 m^2/s 量级
    a = m.alpha(298.0)
    assert 2.5e-6 < a < 5.0e-6


# ---- 潜热（等效比热法）----

def _cfg_latent(enabled=True):
    c = _cfg()
    c["latent_heat_enabled"] = enabled
    return c


def test_latent_disabled_by_default():
    m = Material(_cfg())                 # 无 latent_heat_enabled -> 默认关
    assert m.latent_enabled is False
    T = np.linspace(1600, 1750, 30)
    assert np.allclose(m.cp(T), m.cp_sensible(T))   # 关闭时 cp==显热


def test_latent_bump_inside_mushy_only():
    m = Material(_cfg_latent(True))
    # 熔程外(固/液)无鼓包；熔程内 cp 显著抬高
    assert abs(m.cp(1000.0) - m.cp_sensible(1000.0)) < 1e-6     # 固相
    assert abs(m.cp(2000.0) - m.cp_sensible(2000.0)) < 1e-6     # 液相
    mid = 0.5 * (1658.0 + 1723.0)
    assert m.cp(mid) > 3.0 * m.cp_sensible(mid)                 # 熔程内大鼓包


def test_latent_integral_equals_L():
    m = Material(_cfg_latent(True))
    Ts, Tl, L = 1658.0, 1723.0, 260000.0
    T = np.linspace(Ts - 50, Tl + 50, 200001)
    extra = m.cp(T) - m.cp_sensible(T)       # 等效比热鼓包
    _trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy>=2 用 trapezoid，1.x 回退 trapz
    area = _trapz(extra, T)                  # ∫ (cp_eff - cp_sens) dT 应 = L
    assert abs(area - L) / L < 1e-3


def test_liquid_fraction_monotone_endpoints():
    m = Material(_cfg_latent(True))
    assert m.liquid_fraction(1600.0) == 0.0
    assert m.liquid_fraction(1800.0) == 1.0
    T = np.linspace(1658.0, 1723.0, 50)
    fl = m.liquid_fraction(T)
    assert np.all(np.diff(fl) >= -1e-12)     # 单调不减
    assert abs(fl[0] - 0.0) < 1e-9 and abs(fl[-1] - 1.0) < 1e-9
