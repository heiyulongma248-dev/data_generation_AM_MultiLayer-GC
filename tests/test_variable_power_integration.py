import os
import configparser
import numpy as np


def _write_small_config(src_dir, tmp_path, mode):
    """从真实 config.txt 派生一份小型配置并写入 tmp_path，返回路径。"""
    cfg = configparser.ConfigParser()
    cfg.read(os.path.join(src_dir, "config.txt"), encoding="utf-8-sig")
    cfg["grid"]["size"] = "48"
    cfg["grid"]["num_frames"] = "16"
    cfg["geometry"]["substrate_rows"] = "24"
    cfg["geometry"]["num_layers"] = "2"
    cfg["geometry"]["part_height_max"] = "12"
    # ---- 缩小网格后必须同步收紧的依赖字段，否则在校验/调度阶段就报错 ----
    cfg["process"]["end_col"] = "47"                            # 原 127 >= size 48，resolve_scan_path 会拒绝
    cfg["sampling"]["deep_hotspot_depth_range"] = "13.0, 20.0"  # 原 20,40 超过 substrate_rows-1=23，validate 会拒绝
    cfg["dataset"]["num_samples_train"] = "1"
    cfg["dataset"]["num_samples_val"] = "1"
    cfg["dataset"]["save_path"] = str(tmp_path)
    cfg["dataset"]["name"] = f"vp_{mode}"
    cfg["heat_source"]["power_profile_mode"] = mode
    cfg["heat_source"]["power_amp_range"] = "1500.0, 2500.0"
    out = tmp_path / f"vp_config_{mode}.txt"
    with open(out, "w", encoding="utf-8") as f:
        cfg.write(f)
    return str(out)


def _run_and_load(src_dir, tmp_path, mode):
    import main
    cfg_path = _write_small_config(src_dir, tmp_path, mode)
    configs = main.load_config(cfg_path)
    main.generate_heat_2d(*configs)
    npz_path = os.path.join(str(tmp_path), f"vp_{mode}", f"vp_{mode}_train.npz")
    return np.load(npz_path, allow_pickle=True)


def test_variable_power_end_to_end(tmp_path):
    src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    npz = _run_and_load(src_dir, tmp_path, "fourier")
    assert "frame_power" in npz.files
    fp = npz["frame_power"]
    assert fp.shape == (1, 16)
    dep = fp[0][fp[0] > 0.0]               # 沉积帧（非沉积帧记 0）
    assert dep.size > 0
    assert dep.min() >= 100.0 - 1e-3
    assert dep.max() <= 7000.0 + 1e-3
    assert float(np.std(dep)) > 1.0        # fourier 模式下应随时间变化


def test_constant_mode_frame_power_is_flat(tmp_path):
    src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    npz = _run_and_load(src_dir, tmp_path, "constant")
    fp = npz["frame_power"]
    assert fp.shape == (1, 16)
    dep = fp[0][fp[0] > 0.0]
    assert dep.size > 0
    assert np.allclose(dep, dep[0])        # constant 模式沉积帧应恒定

    # Task 9: 生成时应自动写出功率曲线图
    plot_dir = os.path.join(str(tmp_path), "vp_constant", "power_plots")
    assert os.path.exists(os.path.join(plot_dir, "power_curves_train_grid.png"))
    assert os.path.exists(os.path.join(plot_dir, "power_curves_train_overlay.png"))


def test_mixed_modes_end_to_end(tmp_path):
    import main
    src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = configparser.ConfigParser()
    cfg.read(os.path.join(src_dir, "config.txt"), encoding="utf-8-sig")
    # 同 _write_small_config 的缩小 + 依赖字段修正
    cfg["grid"]["size"] = "48"
    cfg["grid"]["num_frames"] = "16"
    cfg["geometry"]["substrate_rows"] = "24"
    cfg["geometry"]["num_layers"] = "2"
    cfg["geometry"]["part_height_max"] = "12"
    cfg["process"]["end_col"] = "47"
    cfg["sampling"]["deep_hotspot_depth_range"] = "13.0, 20.0"
    cfg["dataset"]["num_samples_train"] = "4"
    cfg["dataset"]["num_samples_val"] = "1"
    cfg["dataset"]["save_path"] = str(tmp_path)
    cfg["dataset"]["name"] = "vp_mix"
    cfg["heat_source"]["power_profile_mix"] = "constant:1, fourier:1"   # 4 样本 -> 各 2 个
    cfg["heat_source"]["power_amp_range"] = "1500.0, 2500.0"
    out = tmp_path / "vp_mix.txt"
    with open(out, "w", encoding="utf-8") as f:
        cfg.write(f)

    configs = main.load_config(str(out))
    main.generate_heat_2d(*configs)
    npz = np.load(os.path.join(str(tmp_path), "vp_mix", "vp_mix_train.npz"), allow_pickle=True)

    codes = npz["power_mode_code"]
    assert codes.shape == (4,)
    assert (codes == 0).sum() == 2 and (codes == 2).sum() == 2   # constant=0, fourier=2

    fp = npz["frame_power"]
    for i in range(4):
        dep = fp[i][fp[i] > 0.0]
        assert dep.size > 0
        if codes[i] == 0:
            assert np.allclose(dep, dep[0])          # constant 样本沉积帧平直
        else:
            assert float(np.std(dep)) > 1.0          # fourier 样本随时间变化
