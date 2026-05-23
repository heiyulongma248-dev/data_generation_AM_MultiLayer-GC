# materials.py
"""温变热物性（配置驱动）。

数值全部来自 config 的 [material] 段，代码里不写死。一期物性形式：
    k(T)  = k_a * T + k_b      [W/(m K)]   (T in K)
    cp(T) = cp_a * T + cp_b    [J/(kg K)]
    rho   = density            [kg/m^3]    (常数)
潜热(latent_heat)、固/液相线(solidus/liquidus) 仅作属性暴露，一期不并入 cp
(后续可用等效比热法在 cp 上叠峰，不改本模块接口)。
"""
import numpy as np

_MIN_POS = 1e-6  # 防止极端温度下物性非物理地 <= 0


def _scalarize(arr):
    arr = np.asarray(arr, dtype=np.float64)
    return float(arr) if arr.ndim == 0 else arr


class Material:
    """从 material_cfg(dict) 构造的温变物性。k/cp/rho 接受标量或数组。"""

    def __init__(self, material_cfg):
        c = dict(material_cfg)
        self.name = str(c.get("name", "material"))
        self.density = float(c["density"])
        self.k_a = float(c["k_a"])
        self.k_b = float(c["k_b"])
        self.cp_a = float(c["cp_a"])
        self.cp_b = float(c["cp_b"])
        self.solidus = float(c["solidus"])
        self.liquidus = float(c["liquidus"])
        self.latent_heat = float(c.get("latent_heat", 0.0))
        self.latent_enabled = bool(c.get("latent_heat_enabled", False))
        self.emissivity = float(c["emissivity"])
        self.absorptivity = float(c["absorptivity"])

    def k(self, T):
        T = np.asarray(T, dtype=np.float64)
        return _scalarize(np.maximum(self.k_a * T + self.k_b, _MIN_POS))

    def cp_sensible(self, T):
        """显热比热(不含潜热) cp_a*T+cp_b。"""
        T = np.asarray(T, dtype=np.float64)
        return _scalarize(np.maximum(self.cp_a * T + self.cp_b, _MIN_POS))

    def liquid_fraction(self, T):
        """液相分数 f_l(T)：固相线下=0，液相线上=1，熔程内用 smoothstep(3x^2-2x^3) 平滑过渡。"""
        T = np.asarray(T, dtype=np.float64)
        if self.liquidus <= self.solidus:
            fl = (T >= self.liquidus).astype(np.float64)
        else:
            x = np.clip((T - self.solidus) / (self.liquidus - self.solidus), 0.0, 1.0)
            fl = x * x * (3.0 - 2.0 * x)  # smoothstep, C1, 端点导数为 0
        return _scalarize(fl)

    def _dfl_dT(self, T):
        """d f_l / dT。smoothstep 导数 = 6x(1-x)/(Tl-Ts)，熔程外为 0。∫_Ts^Tl dfl dT = 1。"""
        T = np.asarray(T, dtype=np.float64)
        if self.liquidus <= self.solidus:
            return np.zeros_like(T)
        width = self.liquidus - self.solidus
        x = np.clip((T - self.solidus) / width, 0.0, 1.0)
        return (6.0 * x * (1.0 - x)) / width

    def cp(self, T):
        """有效比热：显热 + (开启潜热时)熔程内的等效比热鼓包 L*df_l/dT。

        鼓包面积 ∫_Ts^Tl L*(df_l/dT) dT = L，能量自洽。求解器经 rho_cp 自动用到。
        """
        T = np.asarray(T, dtype=np.float64)
        base = self.cp_a * T + self.cp_b
        if self.latent_enabled and self.latent_heat > 0.0:
            base = base + self.latent_heat * self._dfl_dT(T)
        return _scalarize(np.maximum(base, _MIN_POS))

    def rho(self, T):
        T = np.asarray(T, dtype=np.float64)
        return _scalarize(np.full(T.shape, self.density, dtype=np.float64))

    def rho_cp(self, T):
        """体积热容 rho*cp(T) [J/(m^3 K)]，组装时间项常用。"""
        return _scalarize(np.asarray(self.rho(T)) * np.asarray(self.cp(T)))

    def alpha(self, T):
        """热扩散率 k/(rho*cp) [m^2/s]。"""
        return _scalarize(np.asarray(self.k(T)) / (np.asarray(self.rho(T)) * np.asarray(self.cp(T))))
