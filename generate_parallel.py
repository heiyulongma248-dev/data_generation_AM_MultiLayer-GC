"""并行 + 分片数据生成（路线 A）。

把 main.py 的串行样本循环并行化：multiprocessing 起 W 个 worker，每个 worker 独立
构造 HeatSolver、生成分配到的样本子集、存成一个分片 npz。物理逻辑完全复用
heat_equation.generate_sample，与 main.py 串行结果**逐位一致**（每样本仍用
make_child_rng(seed, split, global_idx)，power mode 由主进程统一分配后按片下发）。

输出：{save_path}/{name}/{name}_{split}_shardNNN.npz，每片同构 [K, ...]（K=shard_size）。
训练侧按多片加载（glob shard*）。shard_size=1 即 per-sample。

用法：
  # 生产（服务器 72 核，完整 40 层 700 帧，config 里 num_samples_train/val）
  python generate_parallel.py --workers 72 --shard_size 25
  # 快速验证（小规模，override 层数/帧数）
  python generate_parallel.py --workers 4 --shard_size 2 \
      --num_samples_train 4 --num_samples_val 2 --num_layers 2 --num_frames 12 \
      --save_path ./__verify_out
"""
import os

# 并行关键：每进程限制 BLAS/OpenMP 为单线程，避免 W 个进程 × 多线程 BLAS 超额订阅 CPU
# （72 进程时尤其致命，会让吞吐不升反降）。必须在 import numpy 之前设置。
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import math
import multiprocessing as mp
import time

import numpy as np

from main import _init_arrays, _save_dataset, apply_overrides, load_config
from power_profile import MODE_CODES, assign_sample_modes, parse_power_profile_mix
from utils import PROCESS_PARAM_NAMES, make_child_rng, sample_process_parameters


def _apply_size_overrides(grid_cfg, geometry_cfg, deposition_cfg, numerics_cfg, num_layers, num_frames):
    """仅用于快速验证：缩小层数/帧数（不改物理）。"""
    if num_layers:
        layer_h = max(1, int(round(float(deposition_cfg["height"]))))
        geometry_cfg["num_layers"] = int(num_layers)
        geometry_cfg["part_height_max"] = int(num_layers) * layer_h
    if num_frames:
        numerics_cfg["num_frames"] = int(num_frames)
        grid_cfg["num_frames"] = int(num_frames)


def _store_sample(arrays, li, sample, mode, output_cfg, dtype):
    """把单个 sample 写入 arrays 的第 li 行。与 main._generate_split 的填充逻辑保持一致。"""
    arrays["inputs"][li] = sample["input"].astype(dtype, copy=False)
    arrays["solutions"][li] = sample["solution"].astype(dtype, copy=False)
    arrays["frame_times"][li] = sample["frame_times"].astype(dtype, copy=False)
    arrays["frame_power"][li] = sample["frame_power"].astype(dtype, copy=False)
    arrays["power_mode_code"][li] = int(MODE_CODES.get(mode, -1))
    arrays["frame_layer_indices"][li] = sample["frame_layer_indices"]
    arrays["frame_phase_codes"][li] = sample["frame_phase_codes"]
    arrays["process_params"][li] = sample["process_params"].astype(dtype, copy=False)
    if output_cfg["save_active_masks"]:
        arrays["active_masks"][li] = sample["active_masks"].astype(dtype, copy=False)
    if output_cfg["save_activation_times"]:
        arrays["activation_times"][li] = sample["activation_times"]
    if output_cfg["save_source_centers"]:
        arrays["source_centers"][li] = sample["source_centers"].astype(dtype, copy=False)
    if output_cfg["save_birth_centers"]:
        arrays["birth_centers"][li] = sample["birth_centers"].astype(dtype, copy=False)
    if output_cfg["save_substrate_mask"] and arrays["substrate_mask"] is None:
        arrays["substrate_mask"] = sample["substrate_mask"].astype(dtype, copy=False)
    arrays["metas"].append(sample["meta"])


def _generate_shard(task):
    """worker：生成一个分片。task 全部为可 pickle 的基本类型。"""
    from heat_equation import HeatSolver, generate_sample

    (config_path, split, shard_id, sample_indices, modes_sub,
     save_root, num_layers_ov, num_frames_ov, num_train_ov, num_val_ov,
     seed_ov, mode_ov) = task

    cfgs = load_config(config_path)
    (dataset_cfg, grid_cfg, material_cfg, boundary_cfg, geometry_cfg, process_cfg,
     heat_source_cfg, deposition_cfg, sampling_cfg, numerics_cfg, output_cfg, seed_cfg) = cfgs

    # 复现主进程对 config 的覆盖（power mode / seed），保证 worker 内 sampling 与主进程一致
    if seed_ov is not None:
        seed_cfg["global_seed"] = seed_ov
    if mode_ov is not None:
        heat_source_cfg["power_profile_mode"] = mode_ov
        heat_source_cfg["power_profile_mix"] = ""
    _apply_size_overrides(grid_cfg, geometry_cfg, deposition_cfg, numerics_cfg, num_layers_ov, num_frames_ov)

    dtype = np.dtype(dataset_cfg["dtype"])
    solver = HeatSolver(grid_cfg, material_cfg, boundary_cfg, geometry_cfg, numerics_cfg, output_cfg)
    global_seed = seed_cfg["global_seed"]

    arrays = _init_arrays(len(sample_indices), grid_cfg, output_cfg, list(PROCESS_PARAM_NAMES), dtype)

    for li, gi in enumerate(sample_indices):
        rng = make_child_rng(global_seed, split, gi)
        sp_cfg, ss_cfg, sd_cfg = sample_process_parameters(process_cfg, heat_source_cfg, deposition_cfg, rng)
        ss_cfg["power_profile_mode"] = modes_sub[li]
        sample = generate_sample(
            solver, grid_cfg, boundary_cfg, geometry_cfg, sampling_cfg, sp_cfg, ss_cfg, sd_cfg, rng
        )
        _store_sample(arrays, li, sample, modes_sub[li], output_cfg, dtype)

    out_file = os.path.join(save_root, f"{dataset_cfg['name']}_{split}_shard{shard_id:03d}.npz")
    _save_dataset(
        out_file, arrays, dataset_cfg, grid_cfg, material_cfg, boundary_cfg, geometry_cfg,
        process_cfg, heat_source_cfg, deposition_cfg, sampling_cfg, output_cfg, seed_cfg, numerics_cfg,
    )
    return shard_id, split, len(sample_indices), out_file


def _build_tasks(config_path, args, save_root, shard_size):
    """主进程：按 split 分配 power mode，再切分片，构造 worker 任务列表。"""
    cfgs = load_config(config_path)
    (dataset_cfg, grid_cfg, material_cfg, boundary_cfg, geometry_cfg, process_cfg,
     heat_source_cfg, deposition_cfg, sampling_cfg, numerics_cfg, output_cfg, seed_cfg) = cfgs
    apply_overrides(dataset_cfg, seed_cfg, heat_source_cfg, output_cfg, args)  # num_samples/seed/power_mode

    global_seed = seed_cfg["global_seed"]
    default_mode = str(heat_source_cfg.get("power_profile_mode", "constant")).strip().lower()
    mix = parse_power_profile_mix(heat_source_cfg.get("power_profile_mix", ""))

    tasks = []
    counts = {}
    for split in ("train", "val"):
        n = int(dataset_cfg[f"num_samples_{split}"])
        counts[split] = n
        if n <= 0:
            continue
        mode_rng = make_child_rng(global_seed, f"{split}__power_mode", 0)
        sample_modes = assign_sample_modes(mix, default_mode, n, mode_rng)
        shard_id = 0
        for start in range(0, n, shard_size):
            idx = list(range(start, min(start + shard_size, n)))
            tasks.append((
                config_path, split, shard_id, idx, [sample_modes[i] for i in idx],
                save_root, args.num_layers, args.num_frames,
                args.num_samples_train, args.num_samples_val,
                seed_cfg["global_seed"],
                args.power_profile_mode,
            ))
            shard_id += 1
    return tasks, dataset_cfg, counts


def main():
    parser = argparse.ArgumentParser(description="并行+分片 DED 数据生成")
    parser.add_argument("--config", type=str, default="configs/ded_316L")
    parser.add_argument("--num_samples_train", type=int, default=None)
    parser.add_argument("--num_samples_val", type=int, default=None)
    parser.add_argument("--save_path", type=str, default=None)
    parser.add_argument("--global_seed", type=int, default=None)
    parser.add_argument("--power_profile_mode", type=str, default=None,
                        choices=["constant", "gp", "fourier", "spline"])
    parser.add_argument("--power_plots", dest="power_plots", action="store_true", default=None)
    parser.add_argument("--no_power_plots", dest="power_plots", action="store_false")
    parser.add_argument("--shard_size", type=int, default=None,
                        help="每片样本数；默认自动=ceil(总样本/workers)，使分片数≈workers、并行度最大。"
                             "注意：并行单位是分片，分片越大并行度越低。")
    parser.add_argument("--workers", type=int, default=None, help="进程数（默认 os.cpu_count()）")
    parser.add_argument("--num_layers", type=int, default=None, help="仅测试用：覆盖层数")
    parser.add_argument("--num_frames", type=int, default=None, help="仅测试用：覆盖帧数")
    args = parser.parse_args()

    config_path = os.path.abspath(args.config)
    # 仅为取 save_path/name
    cfgs = load_config(config_path)
    dataset_cfg, seed_cfg, heat_source_cfg, output_cfg = cfgs[0], cfgs[11], cfgs[6], cfgs[10]
    apply_overrides(dataset_cfg, seed_cfg, heat_source_cfg, output_cfg, args)
    save_root = os.path.join(args.save_path or dataset_cfg["save_path"], dataset_cfg["name"])
    os.makedirs(save_root, exist_ok=True)

    # 并行单位是分片。自动 shard_size 使 分片数≈workers，吃满核（除非用户显式指定）。
    workers = args.workers or os.cpu_count()
    total_n = int(dataset_cfg["num_samples_train"]) + int(dataset_cfg["num_samples_val"])
    shard_size = args.shard_size if args.shard_size else max(1, math.ceil(total_n / max(workers, 1)))

    tasks, dataset_cfg, counts = _build_tasks(config_path, args, save_root, shard_size)
    workers = max(1, min(workers, len(tasks)))

    print(f"[parallel] save_root={save_root}")
    print(f"[parallel] samples train={counts.get('train',0)} val={counts.get('val',0)} | "
          f"shard_size={shard_size} | shards={len(tasks)} | workers={workers} | "
          f"override(layers={args.num_layers}, frames={args.num_frames})", flush=True)

    t0 = time.time()
    ctx = mp.get_context("spawn")
    done = 0
    with ctx.Pool(workers) as pool:
        for shard_id, split, k, path in pool.imap_unordered(_generate_shard, tasks):
            done += 1
            print(f"  [{done}/{len(tasks)}] {split} shard{shard_id:03d} ({k} samples) -> {os.path.basename(path)}",
                  flush=True)
    print(f"[parallel] all shards done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
