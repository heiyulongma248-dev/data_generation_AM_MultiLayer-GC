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
