import os
import glob
import configparser

import numpy as np


def _src_cfg_dir():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "ded_316L")


def _write_small_config(tmp_path, name, overrides):
    """从真实 configs/ded_316L 派生一份小型(快速)物理配置写入 tmp_path/cfg/all.ini。"""
    cfg = configparser.ConfigParser()
    cfg.read(sorted(glob.glob(os.path.join(_src_cfg_dir(), "*.ini"))), encoding="utf-8-sig")
    # ---- 缩小以加速（保持物理量纲）----
    cfg["geometry"]["dx_mm"] = "0.5"            # 80x80 网格
    cfg["geometry"]["domain_width_mm"] = "40"
    cfg["geometry"]["domain_height_mm"] = "40"
    cfg["geometry"]["initial_printed_height_mm"] = "20"   # substrate_rows=40
    cfg["geometry"]["layer_height_mm"] = "0.5"            # 1 格/层
    cfg["geometry"]["num_layers"] = "2"
    cfg["numerics"]["dt_s"] = "0.1"
    cfg["numerics"]["num_frames"] = "10"
    cfg["dataset"]["num_samples_train"] = "1"
    cfg["dataset"]["num_samples_val"] = "0"
    cfg["dataset"]["save_path"] = str(tmp_path)
    cfg["dataset"]["name"] = name
    # 采样深度收进 substrate_rows-1=39
    cfg["sampling"]["shallow_hotspot_depth_range"] = "0.0, 20.0"
    cfg["sampling"]["deep_hotspot_depth_range"] = "25.0, 38.0"
    for sec, key, val in overrides:
        cfg[sec][key] = val
    out_dir = tmp_path / "cfg"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "all.ini", "w", encoding="utf-8") as f:
        cfg.write(f)
    return str(out_dir)


def _run(tmp_path, name, overrides):
    import main

    cfg_dir = _write_small_config(tmp_path, name, overrides)
    configs = main.load_config(cfg_dir)
    main.generate_heat_2d(*configs)
    npz_path = os.path.join(str(tmp_path), name, f"{name}_train.npz")
    return np.load(npz_path, allow_pickle=True)


def test_constant_physical_melts_and_flat(tmp_path):
    npz = _run(tmp_path, "vp_const", [("heat_source", "power_profile_mode", "constant"),
                                      ("heat_source", "power_profile_mix", "")])
    fp = npz["frame_power"]
    assert fp.shape == (1, 10)
    dep = fp[0][fp[0] > 0.0]
    assert dep.size > 0
    assert np.allclose(dep, dep[0])              # 恒功率沉积帧平直
    assert abs(float(dep[0]) - 500.0) < 1e-3     # = 额定 500 W
    sol = npz["solutions"]
    assert np.all(np.isfinite(sol))
    assert float(sol.max()) > 1723.0             # 熔池峰值越过液相线
    plot_dir = os.path.join(str(tmp_path), "vp_const", "power_plots")
    assert os.path.exists(os.path.join(plot_dir, "power_curves_train_grid.png"))
    assert os.path.exists(os.path.join(plot_dir, "power_curves_train_overlay.png"))


def test_fourier_physical_varies_within_range(tmp_path):
    npz = _run(
        tmp_path,
        "vp_four",
        [("heat_source", "power_profile_mode", "fourier"),
         ("heat_source", "power_profile_mix", ""),
         ("heat_source", "power_amp_range", "150.0, 250.0")],
    )
    fp = npz["frame_power"]
    dep = fp[0][fp[0] > 0.0]
    assert dep.size > 0
    assert dep.min() >= 100.0 - 1.0 and dep.max() <= 700.0 + 1.0   # 在 W 范围内
    assert float(np.std(dep)) > 1.0                                 # 随时间变化


def test_mixed_modes_counts(tmp_path):
    npz = _run(
        tmp_path,
        "vp_mix",
        [("dataset", "num_samples_train", "4"),
         ("heat_source", "power_profile_mix", "constant:1, fourier:1")],
    )
    codes = npz["power_mode_code"]
    assert codes.shape == (4,)
    assert (codes == 0).sum() == 2 and (codes == 2).sum() == 2     # constant=0, fourier=2 各2
