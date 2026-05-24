import argparse
import configparser
import json
import os

import numpy as np
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):
        return iterable


def _parse_range(raw_value, cast=float, allow_equal=False):
    parts = [x.strip() for x in str(raw_value).split(",")]
    if len(parts) != 2:
        raise ValueError(f"range should contain exactly two comma-separated values, got {raw_value!r}")
    low = cast(parts[0])
    high = cast(parts[1])
    if allow_equal:
        if low > high:
            raise ValueError(f"invalid range {raw_value!r}; expected low <= high")
    elif low >= high:
        raise ValueError(f"invalid range {raw_value!r}; expected low < high")
    return low, high


def _read_config(config_path):
    """支持 config_path 为目录(合并读取其中所有 *.ini, 按文件名排序) 或单个文件。"""
    cfg = configparser.ConfigParser()
    if os.path.isdir(config_path):
        import glob

        files = sorted(glob.glob(os.path.join(config_path, "*.ini")))
        if not files:
            raise FileNotFoundError(f"no .ini files found in config dir {config_path!r}")
        cfg.read(files, encoding="utf-8-sig")
    else:
        cfg.read(config_path, encoding="utf-8-sig")
    return cfg


def load_config(config_path):
    """读取物理化多文件配置（目录）或单文件，返回 12 元组配置字典。

    物理单位(mm/s/W/K) 在此处统一换算：几何 mm->整数格、工艺 mm/s->cells/s。
    返回顺序: dataset, grid, material, boundary, geometry, process,
              heat_source, deposition, sampling, numerics, output, seed
    """
    cfg = _read_config(config_path)

    dataset_cfg = {
        "name": cfg.get("dataset", "name"),
        "num_samples_train": cfg.getint("dataset", "num_samples_train"),
        "num_samples_val": cfg.getint("dataset", "num_samples_val"),
        "save_path": cfg.get("dataset", "save_path"),
        "dtype": cfg.get("dataset", "dtype"),
    }

    # ---- 几何：物理 mm -> 整数格（正方形网格）----
    dx_mm = cfg.getfloat("geometry", "dx_mm")
    domain_w = cfg.getfloat("geometry", "domain_width_mm")
    domain_h = cfg.getfloat("geometry", "domain_height_mm")
    size = int(round(max(domain_w, domain_h) / dx_mm)) + 1  # 点数；间隔数 = size-1
    dx_m = dx_mm / 1000.0
    substrate_rows = int(round(cfg.getfloat("geometry", "initial_printed_height_mm") / dx_mm))
    layer_height_cells = max(1, int(round(cfg.getfloat("geometry", "layer_height_mm") / dx_mm)))
    num_layers = cfg.getint("geometry", "num_layers")
    wall_thickness_m = cfg.getfloat("geometry", "wall_thickness_mm") / 1000.0

    numerics_cfg = {
        "dt": cfg.getfloat("numerics", "dt_s"),
        "num_frames": cfg.getint("numerics", "num_frames"),
        "time_scheme": cfg.get("numerics", "time_scheme", fallback="backward_euler").strip().lower(),
        "nonlinear_iters": cfg.getint("numerics", "nonlinear_iters", fallback=1),
    }

    grid_cfg = {
        "size": size,
        "dx": dx_m,                       # 物理 [m]，给求解器拉普拉斯
        "dx_mm": dx_mm,
        "domain_width_mm": domain_w,      # 物理域宽 [mm]（PINN 烘常数用）
        "domain_height_mm": domain_h,     # 物理域高 [mm]
        "dt": numerics_cfg["dt"],
        "dt_internal": numerics_cfg["dt"],  # 兼容别名
        "num_frames": numerics_cfg["num_frames"],
        "t_end": 0.0,                     # legacy：不用旧 t_end 推断冷却
    }

    material_cfg = {
        "name": cfg.get("material", "name", fallback="316L"),
        "density": cfg.getfloat("material", "density"),
        "k_a": cfg.getfloat("material", "k_a"),
        "k_b": cfg.getfloat("material", "k_b"),
        "cp_a": cfg.getfloat("material", "cp_a"),
        "cp_b": cfg.getfloat("material", "cp_b"),
        "solidus": cfg.getfloat("material", "solidus"),
        "liquidus": cfg.getfloat("material", "liquidus"),
        "latent_heat": cfg.getfloat("material", "latent_heat", fallback=0.0),
        "latent_heat_enabled": cfg.getboolean("material", "latent_heat_enabled", fallback=False),
        "emissivity": cfg.getfloat("material", "emissivity"),
        "absorptivity": cfg.getfloat("material", "absorptivity"),
    }

    boundary_cfg = {
        "T_env": cfg.getfloat("boundary", "T_env_K"),
        "h_conv": cfg.getfloat("boundary", "h_conv"),
        "h_bottom": cfg.getfloat("boundary", "h_bottom"),
        "radiation_enabled": cfg.getboolean("boundary", "radiation_enabled", fallback=True),
    }

    geometry_cfg = {
        "substrate_rows": substrate_rows,
        "num_layers": num_layers,
        "part_height_max": num_layers * layer_height_cells,
        "wall_thickness_m": wall_thickness_m,                  # [m] 求解器内部用
        "wall_thickness_mm": cfg.getfloat("geometry", "wall_thickness_mm"),  # [mm] PINN 烘常数用
    }

    # ---- 工艺：mm/s, mm -> cells ----
    scan_speed_cells = cfg.getfloat("process", "scan_speed_mm_s") / dx_mm
    start_col = int(round(cfg.getfloat("process", "start_col_mm") / dx_mm))
    end_col = min(int(round(cfg.getfloat("process", "end_col_mm") / dx_mm)), size - 1)
    process_cfg = {
        "scan_direction": cfg.get("process", "scan_direction").strip(),
        "scan_speed_mode": "fixed",
        "scan_speed": scan_speed_cells,
        "scan_speed_range": (scan_speed_cells, scan_speed_cells),
        "start_col": start_col,
        "end_col": end_col,
        "delta": cfg.getfloat("process", "delta_mm", fallback=0.0) / dx_mm,
        "inter_layer_dwell": cfg.getfloat("process", "inter_layer_dwell_s", fallback=0.0),
        "final_cooldown": cfg.getfloat("process", "final_cooldown_s", fallback=0.0),
        "alternate_direction": cfg.getboolean("process", "alternate_direction", fallback=True),
        "scan_speed_mm_s": cfg.getfloat("process", "scan_speed_mm_s"),
    }

    # ---- 热源：W, mm -> cells；吸收率取自 material ----
    radius_cells = cfg.getfloat("heat_source", "beam_radius_mm") / dx_mm
    power_min = cfg.getfloat("heat_source", "power_min_W", fallback=0.0)
    power_max = cfg.getfloat("heat_source", "power_max_W")
    heat_source_cfg = {
        "enabled": True,
        "peak_mode": cfg.get("heat_source", "peak_mode", fallback="fixed").strip().lower(),
        "peak_value": cfg.getfloat("heat_source", "laser_power_W"),  # 额定 P [W]
        "peak_range": (power_min, power_max),                        # 裁剪界 [W]
        "radius": radius_cells,
        "beam_radius_mm": cfg.getfloat("heat_source", "beam_radius_mm"),
        "laser_power_W": cfg.getfloat("heat_source", "laser_power_W"),
        "absorptivity": material_cfg["absorptivity"],
        "power_profile_mode": cfg.get("heat_source", "power_profile_mode", fallback="constant").strip().lower(),
        "power_base_range": _parse_range(
            cfg.get("heat_source", "power_base_range", fallback=f"{power_min}, {power_max}")),
        "power_amp_range": _parse_range(
            cfg.get("heat_source", "power_amp_range", fallback="0.0, 0.0"), allow_equal=True),
        "power_gp_lengthscale": cfg.getfloat("heat_source", "power_gp_lengthscale", fallback=0.25),
        "power_fourier_modes": cfg.getint("heat_source", "power_fourier_modes", fallback=3),
        "power_spline_knots": cfg.getint("heat_source", "power_spline_knots", fallback=5),
        "power_profile_mix": cfg.get("heat_source", "power_profile_mix", fallback="").strip(),
        "power_profile_order": cfg.get("heat_source", "power_profile_order", fallback="shuffle").strip().lower(),
    }
    deposition_cfg = {
        "height": float(layer_height_cells),
        "width": 0.0,
    }
    sampling_cfg = {
        "init_mode": cfg.get("sampling", "init_mode", fallback="layered_measured_like").strip().lower(),
        "background_temp_range": _parse_range(cfg.get("sampling", "background_temp_range")),
        "top_band_count_range": tuple(
            int(x) for x in _parse_range(cfg.get("sampling", "top_band_count_range"), cast=int, allow_equal=True)
        ),
        "top_band_peak_range": _parse_range(cfg.get("sampling", "top_band_peak_range")),
        "top_band_depth_range": _parse_range(cfg.get("sampling", "top_band_depth_range")),
        "top_band_thickness_range": _parse_range(cfg.get("sampling", "top_band_thickness_range")),
        "top_band_width_range": _parse_range(cfg.get("sampling", "top_band_width_range")),
        "shallow_hotspot_count_range": tuple(
            int(
                x
            )
            for x in _parse_range(cfg.get("sampling", "shallow_hotspot_count_range"), cast=int, allow_equal=True)
        ),
        "shallow_hotspot_peak_range": _parse_range(cfg.get("sampling", "shallow_hotspot_peak_range")),
        "shallow_hotspot_radius_range": _parse_range(cfg.get("sampling", "shallow_hotspot_radius_range")),
        "shallow_hotspot_depth_range": _parse_range(cfg.get("sampling", "shallow_hotspot_depth_range")),
        "deep_hotspot_count_range": tuple(
            int(x) for x in _parse_range(cfg.get("sampling", "deep_hotspot_count_range"), cast=int, allow_equal=True)
        ),
        "deep_hotspot_peak_range": _parse_range(cfg.get("sampling", "deep_hotspot_peak_range")),
        "deep_hotspot_radius_range": _parse_range(cfg.get("sampling", "deep_hotspot_radius_range")),
        "deep_hotspot_depth_range": _parse_range(cfg.get("sampling", "deep_hotspot_depth_range")),
        "T_max": cfg.getfloat("sampling", "T_max", fallback=None),
    }
    output_cfg = {
        "save_active_masks": cfg.getboolean("output", "save_active_masks", fallback=True),
        "save_activation_times": cfg.getboolean("output", "save_activation_times", fallback=False),
        "save_source_centers": cfg.getboolean("output", "save_source_centers", fallback=True),
        "save_birth_centers": cfg.getboolean("output", "save_birth_centers", fallback=True),
        "save_substrate_mask": cfg.getboolean("output", "save_substrate_mask", fallback=True),
        "save_power_plots": cfg.getboolean("output", "save_power_plots", fallback=True),
    }
    seed_cfg = {"global_seed": cfg.getint("seed", "global_seed")}

    return (
        dataset_cfg,
        grid_cfg,
        material_cfg,
        boundary_cfg,
        geometry_cfg,
        process_cfg,
        heat_source_cfg,
        deposition_cfg,
        sampling_cfg,
        numerics_cfg,
        output_cfg,
        seed_cfg,
    )


def apply_overrides(dataset_cfg, seed_cfg, heat_source_cfg, output_cfg, args):
    if args.num_samples_train is not None:
        dataset_cfg["num_samples_train"] = args.num_samples_train
    if args.num_samples_val is not None:
        dataset_cfg["num_samples_val"] = args.num_samples_val
    if args.save_path is not None:
        dataset_cfg["save_path"] = args.save_path
    if args.global_seed is not None:
        seed_cfg["global_seed"] = args.global_seed
    if args.power_profile_mode is not None:
        heat_source_cfg["power_profile_mode"] = args.power_profile_mode
        heat_source_cfg["power_profile_mix"] = ""   # 命令行单一模式覆盖 mix
    if args.power_plots is not None:
        output_cfg["save_power_plots"] = args.power_plots


def _init_arrays(num_samples, grid_cfg, output_cfg, process_param_names, dtype):
    n = grid_cfg["size"]
    num_frames = grid_cfg["num_frames"]
    arrays = {
        "inputs": np.zeros((num_samples, n, n), dtype=dtype),
        "solutions": np.zeros((num_samples, num_frames, n, n), dtype=dtype),
        "frame_times": np.zeros((num_samples, num_frames), dtype=dtype),
        "frame_power": np.zeros((num_samples, num_frames), dtype=dtype),
        "power_mode_code": np.full((num_samples,), -1, dtype=np.int32),
        "frame_layer_indices": np.full((num_samples, num_frames), -1, dtype=np.int32),
        "frame_phase_codes": np.full((num_samples, num_frames), -1, dtype=np.int32),
        "process_params": np.zeros((num_samples, len(process_param_names)), dtype=dtype),
        "process_param_names": np.array(process_param_names),
        "metas": [],
    }
    if output_cfg["save_active_masks"]:
        arrays["active_masks"] = np.zeros((num_samples, num_frames, n, n), dtype=dtype)
    if output_cfg["save_activation_times"]:
        arrays["activation_times"] = np.full((num_samples, n, n), np.nan, dtype=np.float32)
    if output_cfg["save_source_centers"]:
        arrays["source_centers"] = np.zeros((num_samples, num_frames, 2), dtype=dtype)
    if output_cfg["save_birth_centers"]:
        arrays["birth_centers"] = np.zeros((num_samples, num_frames, 2), dtype=dtype)
    if output_cfg["save_substrate_mask"]:
        arrays["substrate_mask"] = None
    return arrays


def _save_dataset(
    out_file,
    arrays,
    dataset_cfg,
    grid_cfg,
    material_cfg,
    boundary_cfg,
    geometry_cfg,
    process_cfg,
    heat_source_cfg,
    deposition_cfg,
    sampling_cfg,
    output_cfg,
    seed_cfg,
    numerics_cfg,
):
    payload = dict(arrays)
    payload["metas"] = np.array([json.dumps(meta) for meta in arrays["metas"]])
    payload["config_dataset"] = str(dataset_cfg)
    payload["config_grid"] = str(grid_cfg)
    payload["config_material"] = str(material_cfg)
    payload["config_boundary"] = str(boundary_cfg)
    payload["config_geometry"] = str(geometry_cfg)
    payload["config_process"] = str(process_cfg)
    payload["config_heat_source"] = str(heat_source_cfg)
    payload["config_deposition"] = str(deposition_cfg)
    payload["config_sampling"] = str(sampling_cfg)
    payload["config_output"] = str(output_cfg)
    payload["config_seed"] = str(seed_cfg)
    payload["config_numerics"] = str(numerics_cfg)   # dt_s/num_frames/time_scheme/nonlinear_iters
    np.savez_compressed(out_file, **payload)
    print(f"saved: {out_file} | inputs={arrays['inputs'].shape} | solutions={arrays['solutions'].shape}")


def _generate_split(
    split,
    num_samples,
    dtype,
    solver,
    grid_cfg,
    boundary_cfg,
    geometry_cfg,
    process_cfg,
    heat_source_cfg,
    deposition_cfg,
    sampling_cfg,
    output_cfg,
    global_seed,
):
    from heat_equation import generate_sample
    from utils import PROCESS_PARAM_NAMES, make_child_rng, sample_process_parameters
    from power_profile import parse_power_profile_mix, assign_sample_modes, MODE_CODES

    process_param_names = list(PROCESS_PARAM_NAMES)
    arrays = _init_arrays(num_samples, grid_cfg, output_cfg, process_param_names, dtype)

    mix = parse_power_profile_mix(heat_source_cfg.get("power_profile_mix", ""))
    default_mode = str(heat_source_cfg.get("power_profile_mode", "constant")).strip().lower()
    order = str(heat_source_cfg.get("power_profile_order", "shuffle")).strip().lower()
    mode_rng = make_child_rng(global_seed, f"{split}__power_mode", 0)  # 专用流(split 标签区分)，不影响每样本生成 RNG
    sample_modes = assign_sample_modes(mix, default_mode, num_samples, mode_rng, order=order)

    for i in tqdm(range(num_samples), desc=f"generate_{split}"):
        rng = make_child_rng(global_seed, split, i)
        sample_process_cfg, sample_source_cfg, sample_deposition_cfg = sample_process_parameters(
            process_cfg,
            heat_source_cfg,
            deposition_cfg,
            rng,
        )
        sample_source_cfg["power_profile_mode"] = sample_modes[i]
        sample = generate_sample(
            solver,
            grid_cfg,
            boundary_cfg,
            geometry_cfg,
            sampling_cfg,
            sample_process_cfg,
            sample_source_cfg,
            sample_deposition_cfg,
            rng,
        )
        arrays["inputs"][i] = sample["input"].astype(dtype, copy=False)
        arrays["solutions"][i] = sample["solution"].astype(dtype, copy=False)
        arrays["frame_times"][i] = sample["frame_times"].astype(dtype, copy=False)
        arrays["frame_power"][i] = sample["frame_power"].astype(dtype, copy=False)
        arrays["power_mode_code"][i] = int(MODE_CODES.get(sample_modes[i], -1))
        arrays["frame_layer_indices"][i] = sample["frame_layer_indices"]
        arrays["frame_phase_codes"][i] = sample["frame_phase_codes"]
        arrays["process_params"][i] = sample["process_params"].astype(dtype, copy=False)
        if output_cfg["save_active_masks"]:
            arrays["active_masks"][i] = sample["active_masks"].astype(dtype, copy=False)
        if output_cfg["save_activation_times"]:
            arrays["activation_times"][i] = sample["activation_times"]
        if output_cfg["save_source_centers"]:
            arrays["source_centers"][i] = sample["source_centers"].astype(dtype, copy=False)
        if output_cfg["save_birth_centers"]:
            arrays["birth_centers"][i] = sample["birth_centers"].astype(dtype, copy=False)
        if output_cfg["save_substrate_mask"] and arrays["substrate_mask"] is None:
            arrays["substrate_mask"] = sample["substrate_mask"].astype(dtype, copy=False)
        arrays["metas"].append(sample["meta"])

    return arrays


def generate_heat_2d(
    dataset_cfg,
    grid_cfg,
    material_cfg,
    boundary_cfg,
    geometry_cfg,
    process_cfg,
    heat_source_cfg,
    deposition_cfg,
    sampling_cfg,
    numerics_cfg,
    output_cfg,
    seed_cfg,
):
    from heat_equation import HeatSolver
    from utils import validate_deposition_and_sampling, validate_geometry, validate_process

    dtype_str = dataset_cfg["dtype"]
    if dtype_str not in ("float32", "float64"):
        raise ValueError(f"unsupported dtype {dtype_str!r}; expected 'float32' or 'float64'")
    dtype = np.dtype(dtype_str)

    if not heat_source_cfg["enabled"]:
        raise ValueError("heat_source.enabled must be true for the additive-manufacturing generator")

    validate_geometry(grid_cfg, geometry_cfg)
    validate_process(process_cfg)
    validate_deposition_and_sampling(grid_cfg, geometry_cfg, deposition_cfg, sampling_cfg)

    save_root = os.path.join(dataset_cfg["save_path"], dataset_cfg["name"])
    os.makedirs(save_root, exist_ok=True)

    print("building additive heat solver...")
    solver = HeatSolver(grid_cfg, material_cfg, boundary_cfg, geometry_cfg, numerics_cfg, output_cfg)
    global_seed = seed_cfg["global_seed"]

    print(
        "process summary | "
        f"material={material_cfg['name']} | size={grid_cfg['size']}^2 @ dx={grid_cfg['dx_mm']}mm | "
        f"substrate_rows={geometry_cfg['substrate_rows']} | num_layers={geometry_cfg['num_layers']} | "
        f"layer_height={deposition_cfg['height']}cell | "
        f"P_nominal={heat_source_cfg['laser_power_W']}W | eta={heat_source_cfg['absorptivity']} | "
        f"scan={process_cfg['scan_speed_mm_s']}mm/s | beam_r={heat_source_cfg['beam_radius_mm']}mm | "
        f"power_profile_mode={heat_source_cfg['power_profile_mode']} | "
        f"power_profile_mix={heat_source_cfg.get('power_profile_mix','') or '(single)'} | "
        f"dt={numerics_cfg['dt']}s | inter_layer_dwell={process_cfg['inter_layer_dwell']}s | "
        f"final_cooldown={process_cfg['final_cooldown']}s"
    )

    for split in ("train", "val"):
        num_samples = dataset_cfg[f"num_samples_{split}"]
        arrays = _generate_split(
            split,
            num_samples,
            dtype,
            solver,
            grid_cfg,
            boundary_cfg,
            geometry_cfg,
            process_cfg,
            heat_source_cfg,
            deposition_cfg,
            sampling_cfg,
            output_cfg,
            global_seed,
        )
        out_file = os.path.join(save_root, f"{dataset_cfg['name']}_{split}.npz")
        _save_dataset(
            out_file,
            arrays,
            dataset_cfg,
            grid_cfg,
            material_cfg,
            boundary_cfg,
            geometry_cfg,
            process_cfg,
            heat_source_cfg,
            deposition_cfg,
            sampling_cfg,
            output_cfg,
            seed_cfg,
            numerics_cfg,
        )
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


def generate_navier_stokes(args):
    from navier_stokes import navier_stokes_2d

    save_path = args.path
    os.makedirs(os.path.join(save_path, "navier_stocks"), exist_ok=True)
    num_samples = args.num_samples
    width = len(str(num_samples))
    params = {"s": args.s, "T": args.T, "t": args.t}

    for i in tqdm(range(num_samples)):
        inp, sol = navier_stokes_2d(i, **params)
        np.save(os.path.join(save_path, "navier_stocks", f"input_{str(i).rjust(width, '0')}"), inp.astype(np.float32))
        np.save(
            os.path.join(save_path, "navier_stocks", f"solution_{str(i).rjust(width, '0')}"),
            sol.astype(np.float32),
        )


def main():
    parser = argparse.ArgumentParser(description="dataset generation entrypoint")
    parser.add_argument("--dataset", choices=["heat_2d", "navier_stocks"], default="heat_2d")
    parser.add_argument("--config", type=str, default="configs/ded_316L",
                        help="配置文件夹(合并其中所有 *.ini)或单个配置文件")
    parser.add_argument("--num_samples_train", type=int, default=None)
    parser.add_argument("--num_samples_val", type=int, default=None)
    parser.add_argument("--save_path", type=str, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--global_seed", type=int, default=None)
    parser.add_argument(
        "--power_profile_mode", type=str, default=None,
        choices=["constant", "gp", "fourier", "spline"],
        help="若给出则强制全体样本用此单一功率模式，覆盖 config 的 power_profile_mix",
    )
    parser.add_argument("--power_plots", dest="power_plots", action="store_true", default=None,
                        help="生成时画功率-时间曲线(覆盖 config 的 save_power_plots)")
    parser.add_argument("--no_power_plots", dest="power_plots", action="store_false",
                        help="生成时不画功率曲线")
    parser.add_argument("--num_samples", type=int, default=1200)
    parser.add_argument("--path", type=str, default="../datasets")
    parser.add_argument("--s", type=int, default=256)
    parser.add_argument("--T", type=float, default=50.0)
    parser.add_argument("--t", type=int, default=50)
    args = parser.parse_args()

    if args.dataset == "heat_2d":
        configs = load_config(args.config)
        (
            dataset_cfg,
            grid_cfg,
            material_cfg,
            boundary_cfg,
            geometry_cfg,
            process_cfg,
            heat_source_cfg,
            deposition_cfg,
            sampling_cfg,
            numerics_cfg,
            output_cfg,
            seed_cfg,
        ) = configs
        apply_overrides(dataset_cfg, seed_cfg, heat_source_cfg, output_cfg, args)
        generate_heat_2d(
            dataset_cfg,
            grid_cfg,
            material_cfg,
            boundary_cfg,
            geometry_cfg,
            process_cfg,
            heat_source_cfg,
            deposition_cfg,
            sampling_cfg,
            numerics_cfg,
            output_cfg,
            seed_cfg,
        )
    else:
        generate_navier_stokes(args)


if __name__ == "__main__":
    main()
