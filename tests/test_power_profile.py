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


def test_build_volumetric_source_peak_override():
    from utils import build_volumetric_source
    grid_cfg = {"size": 16}
    active = np.ones((16, 16), dtype=bool)
    hs = {"peak_value": 1000.0, "radius": 3.0}
    base = build_volumetric_source(grid_cfg, 8.0, 8.0, hs, active)          # 用 cfg 里的 1000
    override = build_volumetric_source(grid_cfg, 8.0, 8.0, hs, active, peak_value=2000.0)
    assert abs(float(base.max()) - 1000.0) < 1e-6
    assert abs(float(override.max()) - 2000.0) < 1e-6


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


def test_assign_sample_modes_round_robin():
    from collections import Counter
    from power_profile import parse_power_profile_mix, assign_sample_modes
    mix = parse_power_profile_mix("constant:1, gp:1, fourier:1, spline:1")
    modes = assign_sample_modes(mix, "constant", 10, np.random.default_rng(0), order="round_robin")
    # 循环交错：按 mix 顺序，每 4 个含各类型一次
    assert modes[:8] == ["constant", "gp", "fourier", "spline", "constant", "gp", "fourier", "spline"]
    assert modes[8:] == ["constant", "gp"]              # 末尾不满一组按循环继续
    c = Counter(modes[:8])                              # 任意完整前缀类型均衡
    assert all(c[m] == 2 for m in ["constant", "gp", "fourier", "spline"])


def test_assign_sample_modes_blocked():
    from power_profile import parse_power_profile_mix, assign_sample_modes
    mix = parse_power_profile_mix("constant:1, gp:1")
    modes = assign_sample_modes(mix, "constant", 6, np.random.default_rng(0), order="blocked")
    assert modes == ["constant", "constant", "constant", "gp", "gp", "gp"]   # 同类连续、不打乱
