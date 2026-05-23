import os
import numpy as np
from plot_power import plot_power_curves


def test_plot_power_curves_writes_files(tmp_path):
    S, F = 6, 20
    t = np.tile(np.linspace(0.0, 4.0, F), (S, 1))
    rng = np.random.default_rng(0)
    fp = np.clip(3000.0 + 1500.0 * np.sin(t + rng.uniform(0.0, 1.0, (S, 1))), 100.0, 7000.0)
    fp[:, -3:] = 0.0                                    # 模拟末尾冷却段(源关闭)
    codes = np.array([0, 1, 2, 3, 1, 2])
    out = plot_power_curves(t, fp, str(tmp_path), "train",
                            power_mode_code=codes, peak_range=(100.0, 7000.0))
    assert len(out) >= 2                                # 至少 1 张网格 + 1 张叠加
    for p in out:
        assert os.path.exists(p)


def test_plot_power_curves_paginates(tmp_path):
    S, F = 5, 10
    t = np.tile(np.linspace(0.0, 1.0, F), (S, 1))
    fp = np.ones((S, F)) * 1000.0
    out = plot_power_curves(t, fp, str(tmp_path), "val", max_per_page=2)
    grids = [p for p in out if "grid" in os.path.basename(p)]
    assert len(grids) == 3                              # 5 样本 / 每页 2 -> 3 页网格
