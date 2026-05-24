import copy

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from materials import Material
from utils import (
    PHASE_DEPOSITION,
    PHASE_FINAL_COOLING,
    PHASE_INTER_LAYER_DWELL,
    build_layer_schedule,
    build_substrate_mask,
    build_swept_deposition_mask,
    process_param_vector,
)

_STEFAN_BOLTZMANN = 5.670374419e-8  # W/(m^2 K^4)


class HeatSolver:
    """物理化 2D DED 热求解器（公式18，量纲化、温变物性、半隐式后向欧拉）。

    控制方程（每活性单元，[W/m^3]）：
        rho*cp ∂T/∂t = ∇·(k∇T) - (2h/w)(T-T0) - (2εσ/w)(T^4-T0^4) + q_laser
    自由面(顶/侧)对流+辐射散热；底部软Robin(h_bottom)代表下方温热已打印件缓慢导热；
    离面(薄壁两大面)对流+辐射作体积汇(2/w)。半隐式：物性/辐射在迭代温度处线性化，
    时间项用上一步 T^n。新层按环境温度激活，由 η·P 激光熔化。
    """

    def __init__(self, grid_cfg, material_cfg, boundary_cfg, geometry_cfg, numerics_cfg, output_cfg):
        self.n = int(grid_cfg["size"])
        self.dx = float(grid_cfg["dx"])  # 物理 [m]
        self.dt = float(numerics_cfg.get("dt", grid_cfg.get("dt")))
        self.material = Material(material_cfg)
        self.t_env = float(boundary_cfg["T_env"])
        self.h_conv = float(boundary_cfg["h_conv"])
        self.h_bottom = float(boundary_cfg["h_bottom"])
        self.radiation_enabled = bool(boundary_cfg.get("radiation_enabled", True))
        self.eps = float(self.material.emissivity)
        self.eta = float(self.material.absorptivity)
        self.sigma = _STEFAN_BOLTZMANN
        self.w = float(geometry_cfg.get("wall_thickness_m", 0.0025))
        self.substrate_rows = int(geometry_cfg["substrate_rows"])
        self.substrate_mask = build_substrate_mask(grid_cfg, geometry_cfg)
        self.output_cfg = dict(output_cfg)
        self.nonlinear_iters = max(1, int(numerics_cfg.get("nonlinear_iters", 1)))
        num_frames = int(numerics_cfg.get("num_frames", grid_cfg.get("num_frames", 1)))
        if num_frames < 1:
            raise ValueError(f"num_frames={num_frames} must be >= 1")
        self.num_frames = num_frames
        ii, jj = np.meshgrid(np.arange(self.n), np.arange(self.n), indexing="ij")
        self._ii = ii.astype(np.float64)
        self._jj = jj.astype(np.float64)

    # ---- 物理热源：能量归一化高斯，返回 [W/m^3] 场 ----
    def _laser_source(self, center_row, center_col, radius_cells, power_W, active_mask):
        field = np.zeros((self.n, self.n), dtype=np.float64)
        if power_W <= 0.0:
            return field
        r2 = max(float(radius_cells) ** 2, 1e-12)
        g = np.exp(-2.0 * ((self._ii - center_row) ** 2 + (self._jj - center_col) ** 2) / r2)
        g = g * active_mask.astype(np.float64)
        denom = float(g.sum()) * self.dx * self.dx
        if denom <= 1e-30:
            return field
        # 单位深度吸收功率 = eta*P/w；归一化使 Σ field*dx^2 = eta*P/w  -> 沿深度 w 积分得 eta*P
        field = g * (self.eta * float(power_W) / self.w) / denom
        return field

    # ---- 组装隐式线性系统 A T^{n+1} = b（变系数 + 汇 + 辐射线性化 + BC）----
    def _assemble(self, active_mask, T_coef, T_old, source_field):
        pos = np.argwhere(active_mask)
        m = pos.shape[0]
        if m == 0:
            raise ValueError("active_mask contains no material cells")
        idx = -np.ones((self.n, self.n), dtype=np.int64)
        idx[pos[:, 0], pos[:, 1]] = np.arange(m)
        i = pos[:, 0]
        j = pos[:, 1]
        Tc = T_coef[i, j].astype(np.float64)
        Told = T_old[i, j].astype(np.float64)
        kP = np.asarray(self.material.k(Tc), dtype=np.float64)
        rho_cp = np.asarray(self.material.rho_cp(Tc), dtype=np.float64)
        dx2 = self.dx * self.dx
        es = self.eps * self.sigma

        a_time = rho_cp / self.dt
        diag = a_time.copy()
        b = a_time * Told + source_field[i, j]

        # 离面汇 (2/w)：对流 + 辐射(线性化)
        diag += 2.0 * self.h_conv / self.w
        b += (2.0 * self.h_conv / self.w) * self.t_env
        if self.radiation_enabled:
            diag += (8.0 * es / self.w) * Tc ** 3
            b += (2.0 * es / self.w) * (3.0 * Tc ** 4 + self.t_env ** 4)

        rows, cols, vals = [], [], []
        n = self.n
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni = i + di
            nj = j + dj
            in_dom = (ni >= 0) & (ni < n) & (nj >= 0) & (nj < n)
            ni_c = np.clip(ni, 0, n - 1)
            nj_c = np.clip(nj, 0, n - 1)
            nbr_act = in_dom & active_mask[ni_c, nj_c]

            # 1) 活性邻居：变系数导热
            if nbr_act.any():
                kQ = np.asarray(self.material.k(T_coef[ni_c[nbr_act], nj_c[nbr_act]]), dtype=np.float64)
                kf = 0.5 * (kP[nbr_act] + kQ)
                coef = kf / dx2
                diag[nbr_act] += coef
                rows.append(np.nonzero(nbr_act)[0])
                cols.append(idx[ni_c[nbr_act], nj_c[nbr_act]])
                vals.append(-coef)

            # 2) 底部域边界(向下且 i==0)：软 Robin h_bottom（无辐射，下方是温热材料）
            bottom = (di == -1) & (i == 0) & (~nbr_act)
            if np.any(bottom):
                diag[bottom] += self.h_bottom / self.dx
                b[bottom] += (self.h_bottom / self.dx) * self.t_env

            # 3) 其余非活性面=自由面：对流 + 辐射(线性化)
            free = (~nbr_act) & (~bottom)
            if np.any(free):
                diag[free] += self.h_conv / self.dx
                b[free] += (self.h_conv / self.dx) * self.t_env
                if self.radiation_enabled:
                    Tf = Tc[free]
                    diag[free] += (4.0 * es / self.dx) * Tf ** 3
                    b[free] += (es / self.dx) * (3.0 * Tf ** 4 + self.t_env ** 4)

        data = [diag]
        ar = [np.arange(m)]
        ac = [np.arange(m)]
        if rows:
            ar.append(np.concatenate(rows))
            ac.append(np.concatenate(cols))
            data.append(np.concatenate(vals))
        a_mat = sp.csc_matrix(
            (np.concatenate(data), (np.concatenate(ar), np.concatenate(ac))), shape=(m, m)
        )
        return a_mat, b, pos

    def _resolve_runtime(self, grid_cfg, geometry_cfg, process_cfg, heat_source_cfg, deposition_cfg):
        schedule = build_layer_schedule(grid_cfg, geometry_cfg, process_cfg, heat_source_cfg, deposition_cfg)
        total_steps = int(round(schedule["total_time"] / self.dt))
        if total_steps < 1:
            raise ValueError(
                f"invalid total_steps={total_steps}; check total_time={schedule['total_time']:.6f} and dt={self.dt}"
            )
        if total_steps < self.num_frames:
            raise ValueError(
                f"total_steps ({total_steps}) must be >= num_frames ({self.num_frames}) to save distinct frames"
            )
        save_steps_arr = np.round(np.linspace(1, total_steps, self.num_frames)).astype(int)
        frame_times = save_steps_arr.astype(np.float64) * self.dt
        return schedule, total_steps, set(save_steps_arr.tolist()), frame_times

    @staticmethod
    def _phase_at_time(schedule, t_mid):
        eps = 1e-12
        for layer_cfg in schedule["layers"]:
            if layer_cfg["scan_start"] - eps <= t_mid <= layer_cfg["scan_end"] + eps:
                return PHASE_DEPOSITION, layer_cfg
            if layer_cfg["scan_end"] < t_mid <= layer_cfg["dwell_end"] + eps:
                return PHASE_INTER_LAYER_DWELL, None
        return PHASE_FINAL_COOLING, None

    def solve(self, u0, grid_cfg, geometry_cfg, process_cfg, heat_source_cfg, deposition_cfg, power_fn=None):
        scan_speed = float(process_cfg["scan_speed"])  # cells/s
        radius_cells = float(heat_source_cfg["radius"])
        layer_height = int(round(float(deposition_cfg["height"])))
        schedule, total_steps, save_steps, frame_times = self._resolve_runtime(
            grid_cfg, geometry_cfg, process_cfg, heat_source_cfg, deposition_cfg
        )
        first_layer = schedule["layers"][0]
        width_cells = int(schedule["width_cells"])

        max_step_shift = scan_speed * self.dt
        if max_step_shift > 2.0 * radius_cells + 1e-8:
            raise ValueError(
                f"heat source step shift {max_step_shift:.4f} cells exceeds diameter {2.0 * radius_cells:.4f}; "
                "reduce scan_speed or dt"
            )

        u = np.asarray(u0, dtype=np.float64).copy()
        active_mask = self.substrate_mask.copy()
        # 非活性区域统一为环境温度
        u[~active_mask] = self.t_env
        record_masks = self.output_cfg["save_active_masks"] or self.output_cfg["save_activation_times"]
        active_mask_history = []
        source_centers = []
        birth_centers = []
        trajectory = []
        frame_power = []
        saved_layer_indices = []
        saved_phase_codes = []
        layer_width_cells = width_cells

        nominal_power = float(heat_source_cfg.get("peak_value", heat_source_cfg.get("laser_power_W", 0.0)))

        for step in range(total_steps):
            t_mid = (step + 0.5) * self.dt
            phase_code, active_layer = self._phase_at_time(schedule, t_mid)

            birth_center_row = np.nan
            birth_center_col = np.nan
            source_center_row = np.nan
            source_center_col = np.nan
            next_active_mask = active_mask
            source_field = np.zeros((self.n, self.n), dtype=np.float64)
            applied_power = 0.0

            if phase_code == PHASE_DEPOSITION and active_layer is not None:
                progressed = min(max(t_mid - active_layer["scan_start"], 0.0), active_layer["travel_time"])
                center_col = active_layer["center_start"] + active_layer["direction_sign"] * scan_speed * progressed
                birth_start_time = min(
                    max(step * self.dt - active_layer["scan_start"], 0.0), active_layer["travel_time"]
                )
                birth_start_center_col = (
                    active_layer["center_start"] + active_layer["direction_sign"] * scan_speed * birth_start_time
                )
                birth_time = min(
                    max((step + 1.0) * self.dt - active_layer["scan_start"], 0.0), active_layer["travel_time"]
                )
                birth_center_col = (
                    active_layer["center_start"] + active_layer["direction_sign"] * scan_speed * birth_time
                )
                birth_mask, birth_center_row, birth_center_col, layer_width_cells = build_swept_deposition_mask(
                    {"size": self.n},
                    active_layer,
                    birth_start_center_col,
                    birth_center_col,
                    deposition_cfg,
                    process_cfg,
                    heat_source_cfg,
                )
                new_birth = birth_mask & (~active_mask)
                next_active_mask = active_mask | birth_mask
                if np.any(new_birth):
                    # 环境温度激活：新材料初始为 T0，由激光熔化（不再钉死 T_birth）
                    u[new_birth] = self.t_env
                source_center_row = float(active_layer["source_row"])
                source_center_col = float(center_col)
                applied_power = float(power_fn(t_mid)) if power_fn is not None else nominal_power
                source_field = self._laser_source(
                    active_layer["source_row"], center_col, radius_cells, applied_power, next_active_mask
                )

            # 半隐式后向欧拉（nonlinear_iters>1 时做 Picard 迭代）
            t_old = u
            t_coef = u
            new_u = None
            for _ in range(self.nonlinear_iters):
                a_mat, b_vec, pos = self._assemble(next_active_mask, t_coef, t_old, source_field)
                x = spla.spsolve(a_mat.tocsc(), b_vec)
                new_u = np.full((self.n, self.n), self.t_env, dtype=np.float64)
                new_u[pos[:, 0], pos[:, 1]] = x
                t_coef = new_u
            u = new_u
            active_mask = next_active_mask

            if (step + 1) in save_steps and len(trajectory) < self.num_frames:
                trajectory.append(u.copy())
                if record_masks:
                    active_mask_history.append(active_mask.astype(np.float32).copy())
                source_centers.append(np.array([source_center_row, source_center_col], dtype=np.float32))
                birth_centers.append(np.array([birth_center_row, birth_center_col], dtype=np.float32))
                saved_phase_codes.append(int(phase_code))
                frame_power.append(float(applied_power))
                if phase_code == PHASE_DEPOSITION and active_layer is not None:
                    saved_layer_indices.append(int(active_layer["layer_index"]))
                else:
                    saved_layer_indices.append(-1)

        if len(trajectory) != self.num_frames:
            raise RuntimeError(f"saved {len(trajectory)} frames but expected {self.num_frames}")

        activation_times = None
        if self.output_cfg["save_activation_times"]:
            activation_times = np.full((self.n, self.n), np.nan, dtype=np.float32)
            stacked_masks = np.array(active_mask_history, dtype=np.float32)
            ever_active = stacked_masks.max(axis=0) > 0.5
            first_idx = np.argmax(stacked_masks > 0.5, axis=0)
            activation_times[ever_active] = frame_times[first_idx[ever_active]].astype(np.float32)

        return {
            "trajectory": np.array(trajectory, dtype=np.float64),
            "active_masks": np.array(active_mask_history, dtype=np.float32) if self.output_cfg["save_active_masks"] else None,
            "activation_times": activation_times,
            "source_centers": np.array(source_centers, dtype=np.float32),
            "birth_centers": np.array(birth_centers, dtype=np.float32),
            "frame_times": frame_times.astype(np.float32),
            "frame_power": np.array(frame_power, dtype=np.float32),
            "frame_layer_indices": np.array(saved_layer_indices, dtype=np.int32),
            "frame_phase_codes": np.array(saved_phase_codes, dtype=np.int32),
            "final_active_mask": active_mask.astype(np.float32),
            "travel_time": schedule["build_end_time"],
            "layer_scan_time": schedule["travel_time"],
            "build_end_time": schedule["build_end_time"],
            "total_time": schedule["total_time"],
            "center_start": first_layer["center_start"],
            "center_end": first_layer["center_end"],
            "source_row": first_layer["source_row"],
            "layer_height": layer_height,
            "layer_width_cells": layer_width_cells,
            "width_cells": width_cells,
            "num_layers": len(schedule["layers"]),
            "inter_layer_dwell": schedule["inter_layer_dwell"],
            "final_cooldown": schedule["final_cooldown"],
            "alternate_direction": schedule["alternate_direction"],
            "layer_row_ranges": [
                [int(layer_cfg["row_start"]), int(layer_cfg["row_end"])] for layer_cfg in schedule["layers"]
            ],
            "layer_source_rows": [float(layer_cfg["source_row"]) for layer_cfg in schedule["layers"]],
            "layer_scan_directions": [str(layer_cfg["scan_direction"]) for layer_cfg in schedule["layers"]],
        }


def generate_sample(
    solver,
    grid_cfg,
    boundary_cfg,
    geometry_cfg,
    sampling_cfg,
    process_cfg,
    heat_source_cfg,
    deposition_cfg,
    rng,
):
    from utils import sample_initial_temperature, build_layer_schedule
    from power_profile import sample_power_profile

    u0, meta = sample_initial_temperature(grid_cfg, boundary_cfg, geometry_cfg, sampling_cfg, solver.substrate_mask, rng)
    u0[solver.substrate_mask] = np.maximum(u0[solver.substrate_mask], boundary_cfg["T_env"])

    # ---- 时变功率曲线（单位：瓦特）。mode=constant 时 power_fn=None，用额定 laser_power_W ----
    heat_source_cfg = dict(heat_source_cfg)  # 局部拷贝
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
            "amp_range": tuple(heat_source_cfg.get("power_amp_range", (0.0, 0.0))),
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
        heat_source_cfg["peak_value"] = profile["P0"]  # 代表性标量进 process_params
        profile_meta = {
            "power_profile_mode": mode,
            "power_P0": float(profile["P0"]),
            "power_A": float(profile["A"]),
            "power_gp_lengthscale": params["gp_lengthscale"],
            "power_fourier_modes": params["fourier_modes"],
            "power_spline_knots": params["spline_knots"],
        }

    solve_out = solver.solve(
        u0,
        grid_cfg=grid_cfg,
        geometry_cfg=geometry_cfg,
        process_cfg=process_cfg,
        heat_source_cfg=heat_source_cfg,
        deposition_cfg=deposition_cfg,
        power_fn=power_fn,
    )
    param_names, param_values = process_param_vector(
        boundary_cfg, geometry_cfg, process_cfg, heat_source_cfg, deposition_cfg, grid_cfg["dx_mm"]
    )

    meta = copy.deepcopy(meta)
    meta.update(
        {
            "scan_direction": process_cfg["scan_direction"],
            "scan_speed": process_cfg["scan_speed"],
            "scan_speed_mm_s": process_cfg.get("scan_speed_mm_s", None),
            "source_peak_W": heat_source_cfg["peak_value"],
            "beam_radius_mm": heat_source_cfg.get("beam_radius_mm", None),
            "absorptivity": heat_source_cfg.get("absorptivity", None),
            "substrate_rows": geometry_cfg["substrate_rows"],
            "layer_height": solve_out["layer_height"],
            "source_row": solve_out["source_row"],
            "layer_width_from_source_radius": solve_out["layer_width_cells"],
            "travel_time": solve_out["travel_time"],
            "layer_scan_time": solve_out["layer_scan_time"],
            "build_end_time": solve_out["build_end_time"],
            "total_time": solve_out["total_time"],
            "source_center_start": solve_out["center_start"],
            "source_center_end": solve_out["center_end"],
            "num_layers": solve_out["num_layers"],
            "inter_layer_dwell": solve_out["inter_layer_dwell"],
            "final_cooldown": solve_out["final_cooldown"],
            "alternate_direction": solve_out["alternate_direction"],
            "layer_row_ranges": solve_out["layer_row_ranges"],
            "layer_source_rows": solve_out["layer_source_rows"],
            "layer_scan_directions": solve_out["layer_scan_directions"],
            "activation_times_unit": "physical_time",
            "solution_max_temp": float(solve_out["trajectory"].max()),
            "process_param_names": param_names,
            **profile_meta,
        }
    )

    return {
        "input": u0,
        "solution": solve_out["trajectory"],
        "active_masks": solve_out["active_masks"],
        "activation_times": solve_out["activation_times"],
        "source_centers": solve_out["source_centers"],
        "birth_centers": solve_out["birth_centers"],
        "frame_times": solve_out["frame_times"],
        "frame_power": solve_out["frame_power"],
        "frame_layer_indices": solve_out["frame_layer_indices"],
        "frame_phase_codes": solve_out["frame_phase_codes"],
        "substrate_mask": solver.substrate_mask.astype(np.float32),
        "process_params": param_values,
        "process_param_names": np.array(param_names),
        "meta": meta,
    }
