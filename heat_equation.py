import copy

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from utils import (
    PHASE_DEPOSITION,
    PHASE_FINAL_COOLING,
    PHASE_INTER_LAYER_DWELL,
    build_layer_schedule,
    build_substrate_mask,
    build_swept_deposition_mask,
    build_volumetric_source,
    process_param_vector,
)


class HeatSolver:
    def __init__(self, grid_cfg, physics_cfg, boundary_cfg, geometry_cfg, output_cfg):
        self.n = int(grid_cfg["size"])
        self.dx = float(grid_cfg["dx"])
        self.dt = float(grid_cfg["dt_internal"])
        self.alpha = float(physics_cfg["alpha"])
        self.t_env = float(boundary_cfg["T_env"])
        self.beta_exposed = float(boundary_cfg["beta_exposed"])
        self.beta_bottom = float(boundary_cfg["beta_bottom"])
        self.beta_heat_affected_scale = float(boundary_cfg.get("beta_heat_affected_scale", 1.0))
        self.substrate_rows = int(geometry_cfg["substrate_rows"])
        self.substrate_mask = build_substrate_mask(grid_cfg, geometry_cfg)
        self.output_cfg = dict(output_cfg)
        num_frames = int(grid_cfg["num_frames"])
        if num_frames < 1:
            raise ValueError(f"num_frames={num_frames} must be >= 1")
        self.num_frames = num_frames

    def _beta_for_side(self, i, j, di, dj, source_mask):
        if di == -1 and i == 0:
            return self.beta_bottom
        beta = self.beta_exposed
        if source_mask[i, j]:
            beta = beta * self.beta_heat_affected_scale
        return beta

    def _assemble_operator(self, active_mask, source_mask):
        active_positions = np.argwhere(active_mask)
        count = active_positions.shape[0]
        if count == 0:
            raise ValueError("active_mask contains no material cells")

        index_map = -np.ones((self.n, self.n), dtype=np.int32)
        for flat_idx, (i, j) in enumerate(active_positions):
            index_map[i, j] = flat_idx

        rows = []
        cols = []
        vals = []
        const = np.zeros(count, dtype=np.float64)
        inv_dx2 = 1.0 / (self.dx * self.dx)

        for flat_idx, (i, j) in enumerate(active_positions):
            diag = -4.0
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ni = i + di
                nj = j + dj
                if 0 <= ni < self.n and 0 <= nj < self.n and active_mask[ni, nj]:
                    rows.append(flat_idx)
                    cols.append(index_map[ni, nj])
                    vals.append(1.0)
                    continue

                beta = self._beta_for_side(i, j, di, dj, source_mask)
                gamma = 1.0 / (1.0 + self.dx * beta)
                diag += gamma
                const[flat_idx] += (1.0 - gamma) * self.t_env

            rows.append(flat_idx)
            cols.append(flat_idx)
            vals.append(diag)

        lap = sp.csr_matrix((vals, (rows, cols)), shape=(count, count), dtype=np.float64) * inv_dx2
        const *= inv_dx2

        identity = sp.eye(count, format="csr")
        r = 0.5 * self.alpha * self.dt
        a_mat = (identity - r * lap).tocsr()
        b_mat = (identity + r * lap).tocsr()
        rhs_const = self.alpha * self.dt * const
        lu = spla.splu(a_mat.tocsc())
        return {
            "positions": active_positions,
            "index_map": index_map,
            "b_mat": b_mat,
            "rhs_const": rhs_const,
            "lu": lu,
        }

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
        scan_speed = float(process_cfg["scan_speed"])
        layer_height = int(round(float(deposition_cfg["height"])))
        schedule, total_steps, save_steps, frame_times = self._resolve_runtime(
            grid_cfg,
            geometry_cfg,
            process_cfg,
            heat_source_cfg,
            deposition_cfg,
        )
        first_layer = schedule["layers"][0]
        width_cells = int(schedule["width_cells"])

        max_step_shift = scan_speed * self.dt
        if max_step_shift > 2.0 * float(heat_source_cfg["radius"]) + 1e-8:
            raise ValueError(
                f"heat source step shift {max_step_shift:.4f} exceeds diameter {2.0 * heat_source_cfg['radius']:.4f}; "
                "reduce scan_speed or dt_internal"
            )

        u = np.asarray(u0, dtype=np.float64).copy()
        active_mask = self.substrate_mask.copy()
        record_masks = self.output_cfg["save_active_masks"] or self.output_cfg["save_activation_times"]
        active_mask_history = []
        source_centers = []
        birth_centers = []
        trajectory = []
        frame_power = []
        saved_layer_indices = []
        saved_phase_codes = []

        t_birth = float(process_cfg["T_birth"])
        layer_width_cells = width_cells

        for step in range(total_steps):
            t_mid = (step + 0.5) * self.dt
            phase_code, active_layer = self._phase_at_time(schedule, t_mid)

            birth_center_row = np.nan
            birth_center_col = np.nan
            source_center_row = np.nan
            source_center_col = np.nan
            birth_mask = np.zeros((self.n, self.n), dtype=bool)
            next_active_mask = active_mask
            source_field = np.zeros((self.n, self.n), dtype=np.float64)
            applied_peak = 0.0

            if phase_code == PHASE_DEPOSITION and active_layer is not None:
                progressed = min(max(t_mid - active_layer["scan_start"], 0.0), active_layer["travel_time"])
                center_col = active_layer["center_start"] + active_layer["direction_sign"] * scan_speed * progressed
                birth_start_time = min(
                    max(step * self.dt - active_layer["scan_start"], 0.0),
                    active_layer["travel_time"],
                )
                birth_start_center_col = (
                    active_layer["center_start"] + active_layer["direction_sign"] * scan_speed * birth_start_time
                )
                birth_time = min(
                    max((step + 1.0) * self.dt - active_layer["scan_start"], 0.0),
                    active_layer["travel_time"],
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
                    u[new_birth] = np.maximum(u[new_birth], t_birth)
                source_center_row = float(active_layer["source_row"])
                source_center_col = float(center_col)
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

            if applied_peak > 0.0:
                heat_zone_mask = source_field > (0.05 * applied_peak)
            else:
                heat_zone_mask = np.zeros_like(source_field, dtype=bool)
            operator = self._assemble_operator(next_active_mask, heat_zone_mask)

            u_vec = u[next_active_mask]
            rhs_source = self.dt * source_field[next_active_mask]
            rhs = operator["b_mat"] @ u_vec + operator["rhs_const"] + rhs_source
            u_new_vec = operator["lu"].solve(rhs)

            new_u = np.full_like(u, self.t_env)
            positions = operator["positions"]
            new_u[positions[:, 0], positions[:, 1]] = u_new_vec
            u = new_u
            active_mask = next_active_mask

            if (step + 1) in save_steps and len(trajectory) < self.num_frames:
                trajectory.append(u.copy())
                if record_masks:
                    active_mask_history.append(active_mask.astype(np.float32).copy())
                source_centers.append(np.array([source_center_row, source_center_col], dtype=np.float32))
                birth_centers.append(np.array([birth_center_row, birth_center_col], dtype=np.float32))
                saved_phase_codes.append(int(phase_code))
                frame_power.append(float(applied_peak))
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
        boundary_cfg,
        geometry_cfg,
        process_cfg,
        heat_source_cfg,
        deposition_cfg,
    )

    meta = copy.deepcopy(meta)
    meta.update(
        {
            "scan_direction": process_cfg["scan_direction"],
            "scan_speed": process_cfg["scan_speed"],
            "source_peak": heat_source_cfg["peak_value"],
            "source_radius": heat_source_cfg["radius"],
            "delta": process_cfg["delta"],
            "T_birth": process_cfg["T_birth"],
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
