# plot_power.py
"""把每个样本的功率随时间曲线画出来，便于肉眼检查变功率数据。

输入用生成时已保存的 frame_power(逐帧实际施加峰值，非沉积帧为 0) 与 frame_times。
强制 Agg 后端，保证无显示环境(批量生成)下也能出图。
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

_CODE_TO_MODE = {0: "constant", 1: "gp", 2: "fourier", 3: "spline", -1: "?"}
_MODE_COLORS = {
    "constant": "tab:gray", "gp": "tab:blue",
    "fourier": "tab:orange", "spline": "tab:green", "?": "k",
}


def _mode_label(code, meta):
    if isinstance(meta, dict) and meta.get("power_profile_mode"):
        return str(meta["power_profile_mode"])
    return _CODE_TO_MODE.get(int(code), "?")


def plot_power_curves(frame_times, frame_power, save_dir, split,
                      power_mode_code=None, peak_range=None, metas=None,
                      max_per_page=100, dpi=150):
    """画功率-时间曲线，返回写出的 PNG 路径列表。

    frame_times : (S, F) 逐样本逐帧时间
    frame_power : (S, F) 逐样本逐帧实际施加峰值
    """
    frame_times = np.asarray(frame_times, dtype=np.float64)
    frame_power = np.asarray(frame_power, dtype=np.float64)
    num_samples = frame_power.shape[0]
    if num_samples == 0:
        return []
    if power_mode_code is None:
        power_mode_code = np.full(num_samples, -1, dtype=int)
    power_mode_code = np.asarray(power_mode_code).reshape(-1)

    os.makedirs(save_dir, exist_ok=True)
    ylim = None
    if peak_range is not None:
        ylo, yhi = float(peak_range[0]), float(peak_range[1])
        pad = 0.05 * (yhi - ylo)
        ylim = (ylo - pad, yhi + pad)

    written = []

    # ---- 1) 小多图网格(每样本一格)，超过 max_per_page 自动分页 ----
    num_pages = int(math.ceil(num_samples / max_per_page))
    for page in range(num_pages):
        lo = page * max_per_page
        hi = min(lo + max_per_page, num_samples)
        count = hi - lo
        ncols = min(10, max(1, int(math.ceil(math.sqrt(count)))))
        nrows = int(math.ceil(count / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 1.8 * nrows), squeeze=False)
        for k in range(nrows * ncols):
            ax = axes[k // ncols][k % ncols]
            idx = lo + k
            if idx >= hi:
                ax.axis("off")
                continue
            meta = metas[idx] if (metas is not None and idx < len(metas)) else None
            mode = _mode_label(power_mode_code[idx], meta)
            ax.plot(frame_times[idx], frame_power[idx], lw=0.9, color=_MODE_COLORS.get(mode, "k"))
            ax.set_title(f"#{idx} {mode}", fontsize=7)
            if ylim is not None:
                ax.set_ylim(*ylim)
            ax.tick_params(labelsize=5)
        fig.suptitle(f"power curves | split={split} | samples {lo}-{hi - 1}", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        suffix = f"_p{page + 1:02d}" if num_pages > 1 else ""
        out = os.path.join(save_dir, f"power_curves_{split}_grid{suffix}.png")
        fig.savefig(out, dpi=dpi)
        plt.close(fig)
        written.append(out)

    # ---- 2) 按模式着色的叠加总览 ----
    fig, ax = plt.subplots(figsize=(8, 5))
    seen = set()
    for idx in range(num_samples):
        meta = metas[idx] if (metas is not None and idx < len(metas)) else None
        mode = _mode_label(power_mode_code[idx], meta)
        label = mode if mode not in seen else None
        seen.add(mode)
        ax.plot(frame_times[idx], frame_power[idx], lw=0.6, alpha=0.5,
                color=_MODE_COLORS.get(mode, "k"), label=label)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("time")
    ax.set_ylabel("applied source peak power")
    ax.set_title(f"power curves overlay | split={split} | n={num_samples}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(save_dir, f"power_curves_{split}_overlay.png")
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    written.append(out)
    return written


def _main():
    import argparse
    import ast
    import json

    parser = argparse.ArgumentParser(description="plot power-vs-time curves from a generated .npz")
    parser.add_argument("--npz", required=True)
    parser.add_argument("--save_dir", default=None)
    parser.add_argument("--max_per_page", type=int, default=100)
    args = parser.parse_args()

    with np.load(args.npz, allow_pickle=True) as d:
        frame_times = d["frame_times"]
        frame_power = d["frame_power"]
        power_mode_code = d["power_mode_code"] if "power_mode_code" in d.files else None
        peak_range = None
        if "config_heat_source" in d.files:
            raw = d["config_heat_source"]
            raw = raw.item() if hasattr(raw, "item") else raw
            try:
                peak_range = ast.literal_eval(str(raw)).get("peak_range")
            except (ValueError, SyntaxError, AttributeError):
                peak_range = None
        metas = None
        if "metas" in d.files:
            metas = []
            for m in d["metas"]:
                mm = m.item() if hasattr(m, "item") else m
                try:
                    metas.append(json.loads(str(mm)))
                except json.JSONDecodeError:
                    metas.append(None)

    split = os.path.splitext(os.path.basename(args.npz))[0]
    save_dir = args.save_dir or os.path.join(os.path.dirname(os.path.abspath(args.npz)), "power_plots")
    out = plot_power_curves(frame_times, frame_power, save_dir, split,
                            power_mode_code=power_mode_code, peak_range=peak_range,
                            metas=metas, max_per_page=args.max_per_page)
    print("wrote:")
    for p in out:
        print("  " + p)


if __name__ == "__main__":
    _main()
