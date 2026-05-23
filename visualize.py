import argparse
import ast
import json
import os

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PHASE_CODE_TO_NAME = {
    0: "deposition",
    1: "inter_layer_dwell",
    2: "final_cooling",
}


def _safe_load(value):
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return value
    return value


def load_payload(npz_file):
    with np.load(npz_file, allow_pickle=True) as data:
        payload = {key: data[key] for key in data.files}
    if "metas" in payload:
        payload["metas"] = [_safe_load(item) for item in payload["metas"]]
    for key in (
        "config_grid",
        "config_boundary",
        "config_process",
        "config_heat_source",
        "config_geometry",
        "config_output",
    ):
        if key in payload:
            payload[key] = _safe_load(payload[key])
    return payload


def summarize(payload):
    print("=== Dataset Summary ===")
    for key in (
        "inputs",
        "solutions",
        "active_masks",
        "activation_times",
        "source_centers",
        "birth_centers",
        "process_params",
        "substrate_mask",
        "frame_times",
        "frame_layer_indices",
        "frame_phase_codes",
    ):
        if key in payload:
            print(f"{key}: shape={payload[key].shape}")
    if "process_param_names" in payload:
        print(f"process_param_names: {list(payload['process_param_names'])}")
    if payload.get("metas"):
        print(f"meta[0]: {payload['metas'][0]}")


def build_sample_context(payload, sample_idx, cmap="hot", show_overlay=True, show_guides=True, fixed_colorbar=True,
                         temp_min=None, temp_max=None, temp_step=None):
    inputs = payload["inputs"]
    solutions = payload["solutions"]
    frame_times = payload.get("frame_times")
    frame_power = payload.get("frame_power")
    active_masks = payload.get("active_masks")
    source_centers = payload.get("source_centers")
    frame_layer_indices = payload.get("frame_layer_indices")
    frame_phase_codes = payload.get("frame_phase_codes")
    process_params = payload.get("process_params")
    process_param_names = list(payload.get("process_param_names", []))
    metas = payload.get("metas", [])
    substrate_mask = payload.get("substrate_mask")

    meta = metas[sample_idx] if metas else {}
    init_frame = inputs[sample_idx]
    traj = solutions[sample_idx]
    masks = active_masks[sample_idx] if active_masks is not None else None
    centers = source_centers[sample_idx] if source_centers is not None else None
    layer_indices = frame_layer_indices[sample_idx] if frame_layer_indices is not None else None
    phase_codes = frame_phase_codes[sample_idx] if frame_phase_codes is not None else None
    params = {}
    if process_params is not None and process_param_names:
        params = {
            str(name): float(value)
            for name, value in zip(process_param_names, process_params[sample_idx])
        }

    source_peak = float(meta.get("source_peak", params.get("source_peak", 0.0)))
    scan_speed = float(meta.get("scan_speed", params.get("scan_speed", 0.0)))
    source_radius = float(meta.get("source_radius", params.get("source_radius", 0.0)))
    layer_height = int(round(float(meta.get("layer_height", params.get("layer_height", 0.0) or 0.0))))
    substrate_rows = int(round(float(meta.get("substrate_rows", params.get("substrate_rows", 0.0) or 0.0))))
    source_row = float(meta.get("source_row", params.get("source_row", 0.0)))
    travel_time = float(meta.get("travel_time", 0.0))
    substrate_top_row = substrate_rows - 1 if substrate_rows > 0 else None
    layer_row_ranges = [
        tuple(map(int, layer_range))
        for layer_range in meta.get("layer_row_ranges", [])
        if isinstance(layer_range, (list, tuple)) and len(layer_range) == 2
    ]
    num_layers = int(meta.get("num_layers", len(layer_row_ranges) or 1))

    if frame_times is None:
        frame_times = np.arange(traj.shape[0], dtype=np.float32)
    else:
        frame_times = np.asarray(frame_times, dtype=np.float32)
        if frame_times.ndim == 2:
            frame_times = frame_times[sample_idx]

    if frame_power is not None:
        frame_power = np.asarray(frame_power, dtype=np.float32)
        if frame_power.ndim == 2:
            frame_power = frame_power[sample_idx]

    norm = None
    cmap_obj = cmap
    boundaries = None
    if temp_step is not None and temp_min is not None and temp_max is not None:
        import matplotlib as mpl

        boundaries = list(np.arange(float(temp_min), float(temp_max), float(temp_step)))
        if not boundaries or boundaries[-1] < float(temp_max):
            boundaries.append(float(temp_max))
        ncolors = max(len(boundaries) - 1, 1)
        try:
            cmap_obj = mpl.colormaps[cmap].resampled(ncolors)
        except Exception:
            cmap_obj = mpl.cm.get_cmap(cmap, ncolors)
        norm = mpl.colors.BoundaryNorm(boundaries, ncolors, clip=True)   # 超界裁到端点色
        vmin, vmax = float(temp_min), float(temp_max)
        fixed_colorbar = True
    elif fixed_colorbar:
        vmin = float(min(init_frame.min(), traj.min()))
        vmax = float(max(init_frame.max(), traj.max()))
    else:
        vmin = None
        vmax = None

    sample_tag = f"sample_{sample_idx:03d}_peak{int(round(source_peak))}_v{int(round(scan_speed))}"
    return {
        "sample_idx": sample_idx,
        "meta": meta,
        "params": params,
        "init_frame": init_frame,
        "traj": traj,
        "masks": masks,
        "centers": centers,
        "frame_times": frame_times,
        "frame_power": frame_power,
        "source_peak": source_peak,
        "scan_speed": scan_speed,
        "source_radius": source_radius,
        "layer_height": layer_height,
        "num_layers": num_layers,
        "substrate_rows": substrate_rows,
        "substrate_top_row": substrate_top_row,
        "source_row": source_row,
        "travel_time": travel_time,
        "layer_row_ranges": layer_row_ranges,
        "frame_layer_indices": np.asarray(layer_indices) if layer_indices is not None else None,
        "frame_phase_codes": np.asarray(phase_codes) if phase_codes is not None else None,
        "phase_code_to_name": dict(PHASE_CODE_TO_NAME),
        "substrate_mask": substrate_mask,
        "cmap": cmap_obj,
        "norm": norm,
        "boundaries": boundaries,
        "show_overlay": show_overlay,
        "show_guides": show_guides,
        "fixed_colorbar": fixed_colorbar,
        "vmin": vmin,
        "vmax": vmax,
        "sample_tag": sample_tag,
    }


def _phase_label(ctx, frame_idx):
    phase_codes = ctx.get("frame_phase_codes")
    if phase_codes is not None and frame_idx < len(phase_codes):
        return ctx["phase_code_to_name"].get(int(phase_codes[frame_idx]), "unknown")
    frame_time = float(ctx["frame_times"][frame_idx])
    if ctx["travel_time"] <= 0.0:
        return "steady"
    return "deposition" if frame_time <= ctx["travel_time"] + 1e-8 else "cooling"


def _format_frame_title(ctx, frame_idx):
    frame_time = float(ctx["frame_times"][frame_idx])
    phase = _phase_label(ctx, frame_idx)
    layer_indices = ctx.get("frame_layer_indices")
    layer_text = "layer=-"
    if layer_indices is not None and frame_idx < len(layer_indices) and int(layer_indices[frame_idx]) >= 0:
        layer_text = f"layer={int(layer_indices[frame_idx]) + 1}"
    power_text = ""
    fp = ctx.get("frame_power")
    if fp is not None and frame_idx < len(fp):
        power_text = f" | P(t)={float(fp[frame_idx]):.0f}"
    return (
        f"frame={frame_idx} | t={frame_time:.3f}s | phase={phase} | {layer_text} | "
        f"P0={ctx['source_peak']:.1f}{power_text} | v={ctx['scan_speed']:.1f}"
    )


def _frame_top_surface(ctx, frame_idx):
    layer_indices = ctx.get("frame_layer_indices")
    if layer_indices is None or frame_idx >= len(layer_indices):
        return None
    layer_idx = int(layer_indices[frame_idx])
    if layer_idx < 0:
        return None
    layer_ranges = ctx.get("layer_row_ranges", [])
    if 0 <= layer_idx < len(layer_ranges):
        return layer_ranges[layer_idx][1]
    if ctx["layer_height"] > 0:
        return ctx["substrate_rows"] + (layer_idx + 1) * ctx["layer_height"] - 1
    return None


def _add_static_guides(ax, ctx):
    if not ctx["show_guides"]:
        return
    if ctx["substrate_top_row"] is not None:
        ax.axhline(ctx["substrate_top_row"], color="lime", linestyle="--", linewidth=1.0, alpha=0.8)
    for row_start, row_end in ctx.get("layer_row_ranges", []):
        ax.axhline(row_end, color="white", linestyle=":", linewidth=0.6, alpha=0.2)


def _add_dynamic_guide(ax, ctx, frame_idx):
    top_surface_row = _frame_top_surface(ctx, frame_idx)
    line = ax.axhline(0, color="cyan", linestyle=":", linewidth=1.0, alpha=0.9, visible=False)
    if top_surface_row is not None:
        line.set_ydata([top_surface_row, top_surface_row])
        line.set_visible(True)
    return line


def _update_dynamic_guide(line_obj, ctx, frame_idx):
    top_surface_row = _frame_top_surface(ctx, frame_idx)
    if top_surface_row is not None:
        line_obj.set_ydata([top_surface_row, top_surface_row])
        line_obj.set_visible(True)
    else:
        line_obj.set_visible(False)


def _overlay_mask(ax, mask):
    if mask is None:
        return None
    return ax.contour(mask.astype(np.float32), levels=[0.5], colors="white", linewidths=0.9, alpha=0.9)


def _draw_center(ax, center):
    if center is None:
        return None
    row, col = center
    if not (np.isfinite(row) and np.isfinite(col)):
        return None
    return ax.plot(col, row, marker="x", color="cyan", markersize=7, markeredgewidth=2)[0]


def plot_sample_grid(ctx, save_dir=None):
    traj = ctx["traj"]
    sample_indices = np.linspace(0, traj.shape[0] - 1, 5, dtype=int)
    n_rows = 3 if ctx["show_overlay"] else 2
    fig, axes = plt.subplots(
        n_rows,
        5,
        figsize=(18, 9 if ctx["show_overlay"] else 7),
        constrained_layout=True,
    )
    axes = np.atleast_2d(axes)

    temp_mappable = None
    for col, frame_idx in enumerate(sample_indices):
        temp_ax = axes[0, col]
        frame = ctx["init_frame"] if col == 0 else traj[frame_idx]
        if ctx["fixed_colorbar"]:
            temp_mappable = temp_ax.imshow(
                frame, origin="lower", cmap=ctx["cmap"], vmin=ctx["vmin"], vmax=ctx["vmax"]
            )
        else:
            temp_mappable = temp_ax.imshow(frame, origin="lower", cmap=ctx["cmap"])
        if col > 0 and ctx["centers"] is not None:
            _draw_center(temp_ax, ctx["centers"][frame_idx])
        _add_static_guides(temp_ax, ctx)
        _add_dynamic_guide(temp_ax, ctx, frame_idx)
        temp_ax.set_title("init" if col == 0 else _format_frame_title(ctx, frame_idx), fontsize=9)
        temp_ax.axis("off")

        if ctx["masks"] is not None:
            mask_ax = axes[1, col]
            mask = ctx["masks"][frame_idx]
            mask_ax.imshow(mask, origin="lower", cmap="gray", vmin=0.0, vmax=1.0)
            if ctx["centers"] is not None:
                _draw_center(mask_ax, ctx["centers"][frame_idx])
            _add_static_guides(mask_ax, ctx)
            _add_dynamic_guide(mask_ax, ctx, frame_idx)
            mask_ax.set_title(f"mask {frame_idx}", fontsize=9)
            mask_ax.axis("off")

        if ctx["show_overlay"]:
            overlay_ax = axes[2, col]
            if ctx["fixed_colorbar"]:
                overlay_ax.imshow(
                    frame, origin="lower", cmap=ctx["cmap"], vmin=ctx["vmin"], vmax=ctx["vmax"]
                )
            else:
                overlay_ax.imshow(frame, origin="lower", cmap=ctx["cmap"])
            if ctx["masks"] is not None:
                _overlay_mask(overlay_ax, ctx["masks"][frame_idx])
            if col > 0 and ctx["centers"] is not None:
                _draw_center(overlay_ax, ctx["centers"][frame_idx])
            _add_static_guides(overlay_ax, ctx)
            _add_dynamic_guide(overlay_ax, ctx, frame_idx)
            overlay_ax.set_title(f"overlay {frame_idx}", fontsize=9)
            overlay_ax.axis("off")

    fig.suptitle(
        f"Sample #{ctx['sample_idx']} | peak={ctx['source_peak']:.1f} | "
        f"v={ctx['scan_speed']:.1f} | h={ctx['layer_height']} | layers={ctx['num_layers']}",
        fontsize=14,
    )
    fig.colorbar(temp_mappable, ax=axes.ravel().tolist(), shrink=0.85, label="Temperature (K)")
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        out_path = os.path.join(save_dir, f"{ctx['sample_tag']}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"saved figure -> {out_path}")
    else:
        plt.show()


def save_animation(ani, out_path, fps):
    ani.save(out_path, writer="pillow", fps=fps)
    print(f"saved gif -> {out_path}")


def animate_sample(ctx, save_dir=None, fps=8, interval_ms=120):
    traj = ctx["traj"]
    masks = ctx["masks"]
    centers = ctx["centers"]
    has_mask = masks is not None
    n_panels = 1 + (1 if has_mask else 0) + (1 if ctx["show_overlay"] else 0)
    frame_power_series = ctx.get("frame_power")
    has_power = frame_power_series is not None
    fig_w = max(6.5, 4.8 * n_panels + 1.5)
    if has_power:
        fig = plt.figure(figsize=(fig_w, 6))
        gs = fig.add_gridspec(2, n_panels, height_ratios=[3.0, 1.2])
        axes = np.array([fig.add_subplot(gs[0, c]) for c in range(n_panels)])
        power_ax = fig.add_subplot(gs[1, :])
    else:
        fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, 4))
        axes = np.atleast_1d(axes)
        power_ax = None

    initial_temp = traj[0]
    _norm = ctx.get("norm")
    if _norm is not None:
        im_temp = axes[0].imshow(initial_temp, origin="lower", cmap=ctx["cmap"], norm=_norm, animated=True)
    elif ctx["fixed_colorbar"]:
        im_temp = axes[0].imshow(
            initial_temp, origin="lower", cmap=ctx["cmap"], vmin=ctx["vmin"], vmax=ctx["vmax"], animated=True
        )
    else:
        im_temp = axes[0].imshow(initial_temp, origin="lower", cmap=ctx["cmap"], animated=True)
    axes[0].set_title("temperature")
    axes[0].axis("off")
    _add_static_guides(axes[0], ctx)
    temp_guide = axes[0].axhline(0, color="cyan", linestyle=":", linewidth=1.0, alpha=0.9, visible=False)
    _update_dynamic_guide(temp_guide, ctx, 0)
    temp_center = _draw_center(axes[0], centers[0] if centers is not None else None)

    im_mask = None
    mask_center = None
    mask_guide = None
    if masks is not None:
        im_mask = axes[1].imshow(masks[0], origin="lower", cmap="gray", vmin=0.0, vmax=1.0, animated=True)
        axes[1].set_title("active mask")
        axes[1].axis("off")
        _add_static_guides(axes[1], ctx)
        mask_guide = axes[1].axhline(0, color="cyan", linestyle=":", linewidth=1.0, alpha=0.9, visible=False)
        _update_dynamic_guide(mask_guide, ctx, 0)
        mask_center = _draw_center(axes[1], centers[0] if centers is not None else None)

    im_overlay = None
    overlay_center = None
    overlay_guide = None
    overlay_contour_state = {"artists": []}
    if ctx["show_overlay"]:
        overlay_ax = axes[-1]
        if _norm is not None:
            im_overlay = overlay_ax.imshow(initial_temp, origin="lower", cmap=ctx["cmap"], norm=_norm, animated=True)
        elif ctx["fixed_colorbar"]:
            im_overlay = overlay_ax.imshow(
                initial_temp, origin="lower", cmap=ctx["cmap"], vmin=ctx["vmin"], vmax=ctx["vmax"], animated=True
            )
        else:
            im_overlay = overlay_ax.imshow(initial_temp, origin="lower", cmap=ctx["cmap"], animated=True)
        overlay_ax.set_title("temp + mask")
        overlay_ax.axis("off")
        _add_static_guides(overlay_ax, ctx)
        overlay_guide = overlay_ax.axhline(0, color="cyan", linestyle=":", linewidth=1.0, alpha=0.9, visible=False)
        _update_dynamic_guide(overlay_guide, ctx, 0)
        if masks is not None:
            contour = _overlay_mask(overlay_ax, masks[0])
            overlay_contour_state["artists"] = [contour] if contour is not None else []
        overlay_center = _draw_center(overlay_ax, centers[0] if centers is not None else None)

    _cbar = fig.colorbar(im_temp, ax=axes.ravel().tolist(), shrink=0.85, label="Temperature (K)")
    if ctx.get("boundaries") is not None:
        _cbar.set_ticks(ctx["boundaries"])
    suptitle = fig.suptitle(_format_frame_title(ctx, 0), fontsize=13)

    power_dot = None
    power_vline = None
    if has_power:
        ft = np.asarray(ctx["frame_times"], dtype=np.float64)
        power_ax.plot(ft, frame_power_series, color="tab:red", lw=1.3)
        power_ax.set_xlabel("time (s)")
        power_ax.set_ylabel("laser power P(t) [W]")
        power_ax.set_xlim(float(ft[0]), float(ft[-1]))
        pmin = float(np.min(frame_power_series))
        pmax = float(np.max(frame_power_series))
        ppad = 0.08 * (pmax - pmin + 1e-9)
        power_ax.set_ylim(pmin - ppad, pmax + ppad)
        power_ax.grid(True, alpha=0.3)
        power_vline = power_ax.axvline(float(ft[0]), color="gray", lw=0.8, ls="--", alpha=0.7, animated=True)
        power_dot, = power_ax.plot(
            [float(ft[0])], [float(frame_power_series[0])],
            "o", color="black", markersize=7, animated=True,
        )

    def _update(frame_idx):
        artists = []
        frame = traj[frame_idx]
        im_temp.set_data(frame)
        artists.append(im_temp)
        if not ctx["fixed_colorbar"]:
            im_temp.set_clim(float(frame.min()), float(frame.max()))
        _update_dynamic_guide(temp_guide, ctx, frame_idx)
        artists.append(temp_guide)
        if temp_center is not None:
            row, col = centers[frame_idx]
            if np.isfinite(row) and np.isfinite(col):
                temp_center.set_data([col], [row])
                artists.append(temp_center)
            else:
                temp_center.set_data([], [])

        if im_mask is not None:
            im_mask.set_data(masks[frame_idx])
            artists.append(im_mask)
            _update_dynamic_guide(mask_guide, ctx, frame_idx)
            artists.append(mask_guide)
            if mask_center is not None:
                row, col = centers[frame_idx]
                if np.isfinite(row) and np.isfinite(col):
                    mask_center.set_data([col], [row])
                    artists.append(mask_center)
                else:
                    mask_center.set_data([], [])

        if im_overlay is not None:
            im_overlay.set_data(frame)
            artists.append(im_overlay)
            if not ctx["fixed_colorbar"]:
                im_overlay.set_clim(float(frame.min()), float(frame.max()))
            _update_dynamic_guide(overlay_guide, ctx, frame_idx)
            artists.append(overlay_guide)
            for artist in overlay_contour_state["artists"]:
                artist.remove()
            overlay_contour_state["artists"] = []
            contour = _overlay_mask(axes[-1], masks[frame_idx] if masks is not None else None)
            if contour is not None:
                overlay_contour_state["artists"] = [contour]
                artists.extend(overlay_contour_state["artists"])
            if overlay_center is not None:
                row, col = centers[frame_idx]
                if np.isfinite(row) and np.isfinite(col):
                    overlay_center.set_data([col], [row])
                    artists.append(overlay_center)
                else:
                    overlay_center.set_data([], [])

        if power_dot is not None:
            t_now = float(ctx["frame_times"][frame_idx])
            p_now = float(frame_power_series[frame_idx])
            power_dot.set_data([t_now], [p_now])
            artists.append(power_dot)
            power_vline.set_xdata([t_now, t_now])
            artists.append(power_vline)

        suptitle.set_text(_format_frame_title(ctx, frame_idx))
        artists.append(suptitle)
        return artists

    ani = animation.FuncAnimation(fig, _update, frames=traj.shape[0], interval=interval_ms, blit=True)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        out_path = os.path.join(save_dir, f"{ctx['sample_tag']}.gif")
        save_animation(ani, out_path, fps=fps)
        plt.close(fig)
    else:
        plt.show()


def animate_sample_smooth(ctx, save_dir=None, fps=15, interval_ms=70):
    """温度场(平滑等值线 contourf) + 功率曲线移动点。

    用 contourf 画离散色块、平滑相邻单元间的折线锯齿(贴近 FE 云图风格)。
    需 ctx 提供 boundaries/cmap/vmin/vmax(即 build_sample_context 传 temp_min/max/step)。
    blit=False(contourf 每帧重画)。
    """
    traj = ctx["traj"]
    centers = ctx["centers"]
    boundaries = ctx.get("boundaries")
    cmap = ctx["cmap"]
    vmin, vmax = ctx["vmin"], ctx["vmax"]
    if boundaries is None:
        raise ValueError("animate_sample_smooth 需要离散分档：请在 build_sample_context 传 temp_min/temp_max/temp_step")
    fp = np.asarray(ctx["frame_power"], dtype=np.float64) if ctx.get("frame_power") is not None else None
    ft = np.asarray(ctx["frame_times"], dtype=np.float64)

    fig = plt.figure(figsize=(6.8, 6))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.2])
    ax = fig.add_subplot(gs[0, 0])
    pax = fig.add_subplot(gs[1, 0])

    def _draw(frame_idx):
        z = np.clip(traj[frame_idx], vmin, vmax)   # 超界并到端点档色
        return ax.contourf(z, levels=boundaries, cmap=cmap, extend="neither")

    cf = [_draw(0)]
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("temperature")
    _add_static_guides(ax, ctx)
    center_marker, = ax.plot([], [], marker="x", color="cyan", markersize=10, markeredgewidth=2.0)
    cbar = fig.colorbar(cf[0], ax=ax, shrink=0.9, label="Temperature (K)")
    cbar.set_ticks(boundaries)
    suptitle = fig.suptitle(_format_frame_title(ctx, 0), fontsize=12)

    if fp is not None:
        pax.plot(ft, fp, color="tab:red", lw=1.4)
        pax.set_xlim(float(ft[0]), float(ft[-1]))
        pmin, pmax = float(np.min(fp)), float(np.max(fp))
        pad = 0.08 * (pmax - pmin + 1e-9)
        pax.set_ylim(pmin - pad, pmax + pad)
        pax.set_xlabel("time (s)")
        pax.set_ylabel("laser power P(t) [W]")
        pax.grid(True, alpha=0.3)
        power_vline = pax.axvline(float(ft[0]), color="gray", lw=0.8, ls="--", alpha=0.7)
        power_dot, = pax.plot([float(ft[0])], [float(fp[0])], "o", color="black", markersize=7)
    else:
        power_vline = power_dot = None

    def _update(frame_idx):
        try:
            cf[0].remove()
        except Exception:
            for coll in getattr(cf[0], "collections", []):
                coll.remove()
        cf[0] = _draw(frame_idx)
        if centers is not None:
            row, col = centers[frame_idx]
            if np.isfinite(row) and np.isfinite(col):
                center_marker.set_data([col], [row])
            else:
                center_marker.set_data([], [])
        if power_dot is not None:
            power_dot.set_data([float(ft[frame_idx])], [float(fp[frame_idx])])
            power_vline.set_xdata([float(ft[frame_idx]), float(ft[frame_idx])])
        suptitle.set_text(_format_frame_title(ctx, frame_idx))

    ani = animation.FuncAnimation(fig, _update, frames=traj.shape[0], interval=interval_ms, blit=False)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        out_path = os.path.join(save_dir, f"{ctx['sample_tag']}.gif")
        save_animation(ani, out_path, fps=fps)
        plt.close(fig)
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Visualize additive heat datasets")
    parser.add_argument("--npz", type=str, required=True)
    parser.add_argument("--sample_idx", type=int, default=0)
    parser.add_argument("--save_dir", type=str, default="vis_output")
    parser.add_argument("--save_gif", action="store_true")
    parser.add_argument("--mode", choices=["static", "gif", "both"], default="both")
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--interval_ms", type=int, default=120)
    parser.add_argument("--cmap", type=str, default="hot")
    parser.add_argument("--show_overlay", action="store_true")
    parser.add_argument("--show_guides", action="store_true")
    parser.add_argument("--fixed_colorbar", dest="fixed_colorbar", action="store_true")
    parser.add_argument("--dynamic_colorbar", dest="fixed_colorbar", action="store_false")
    parser.set_defaults(show_overlay=True, show_guides=True, fixed_colorbar=True)
    args = parser.parse_args()

    payload = load_payload(args.npz)
    summarize(payload)
    ctx = build_sample_context(
        payload,
        args.sample_idx,
        cmap=args.cmap,
        show_overlay=args.show_overlay,
        show_guides=args.show_guides,
        fixed_colorbar=args.fixed_colorbar,
    )

    mode = args.mode
    if args.save_gif and mode == "static":
        mode = "both"
    if mode in {"static", "both"}:
        plot_sample_grid(ctx, save_dir=args.save_dir)
    if mode in {"gif", "both"}:
        animate_sample(ctx, save_dir=args.save_dir, fps=args.fps, interval_ms=args.interval_ms)


if __name__ == "__main__":
    main()
