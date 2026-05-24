import math

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


# 工艺参数向量列名与单位。长度相关量统一为 mm(带 _mm 后缀)；
# source_row / substrate_rows 是网格行号/行数(定位用)，按契约保持"格"不转 mm。
PROCESS_PARAM_NAMES = [
    "scan_speed_mm_s",   # mm/s   (= cells/s × dx_mm)
    "source_peak_W",     # W
    "source_radius_mm",  # mm     (= cells × dx_mm)
    "layer_height_mm",   # mm     (= cells × dx_mm)
    "absorptivity",      # 无量纲
    "delta_mm",          # mm     (= cells × dx_mm)
    "h_conv",            # W/(m^2·K)
    "h_bottom",          # W/(m^2·K)
    "source_row",        # 格(行号)，网格定位用，不转 mm
    "substrate_rows",    # 格(行数)，网格定位用，不转 mm
]

PHASE_DEPOSITION = 0
PHASE_INTER_LAYER_DWELL = 1
PHASE_FINAL_COOLING = 2

PHASE_CODE_TO_NAME = {
    PHASE_DEPOSITION: "deposition",
    PHASE_INTER_LAYER_DWELL: "inter_layer_dwell",
    PHASE_FINAL_COOLING: "final_cooling",
}


def squeeze_result(func):
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        result = list(map(np.squeeze, result))
        return result

    return wrapper


def expand_result_dims(func):
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        result = list(map(lambda x: np.expand_dims(x, 0), result))
        return result

    return wrapper


class GaussianRF(object):
    def __init__(self, dim, size, alpha=2, tau=3, sigma=None, boundary="periodic", device=None):
        if torch is None:
            raise ImportError("torch is required to use GaussianRF")
        self.dim = dim
        self.device = device

        if sigma is None:
            sigma = tau ** (0.5 * (2 * alpha - self.dim))

        k_max = size // 2

        if dim == 1:
            k = torch.cat(
                (
                    torch.arange(start=0, end=k_max, step=1, device=device),
                    torch.arange(start=-k_max, end=0, step=1, device=device),
                ),
                0,
            )

            self.sqrt_eig = size * math.sqrt(2.0) * sigma * (
                (4 * (math.pi ** 2) * (k ** 2) + tau ** 2) ** (-alpha / 2.0)
            )
            self.sqrt_eig[0] = 0.0

        elif dim == 2:
            wavenumers = torch.cat(
                (
                    torch.arange(start=0, end=k_max, step=1, device=device),
                    torch.arange(start=-k_max, end=0, step=1, device=device),
                ),
                0,
            ).repeat(size, 1)

            k_x = wavenumers.transpose(0, 1)
            k_y = wavenumers

            self.sqrt_eig = (size ** 2) * math.sqrt(2.0) * sigma * (
                (4 * (math.pi ** 2) * (k_x ** 2 + k_y ** 2) + tau ** 2) ** (-alpha / 2.0)
            )
            self.sqrt_eig[0, 0] = 0.0

        elif dim == 3:
            wavenumers = torch.cat(
                (
                    torch.arange(start=0, end=k_max, step=1, device=device),
                    torch.arange(start=-k_max, end=0, step=1, device=device),
                ),
                0,
            ).repeat(size, size, 1)

            k_x = wavenumers.transpose(1, 2)
            k_y = wavenumers
            k_z = wavenumers.transpose(0, 2)

            self.sqrt_eig = (size ** 3) * math.sqrt(2.0) * sigma * (
                (4 * (math.pi ** 2) * (k_x ** 2 + k_y ** 2 + k_z ** 2) + tau ** 2) ** (-alpha / 2.0)
            )
            self.sqrt_eig[0, 0, 0] = 0.0

        self.size = tuple(size for _ in range(self.dim))

    def sample(self, N):
        coeff = torch.randn(N, *self.size, 2, device=self.device)
        coeff[..., 0] = self.sqrt_eig * coeff[..., 0]
        coeff[..., 1] = self.sqrt_eig * coeff[..., 1]
        u = torch.ifft(coeff, self.dim, normalized=False)
        u = u[..., 0]
        return u


def make_child_rng(global_seed, split, sample_idx):
    split_bytes = str(split).encode("utf-8")
    entropy = [int(global_seed), int(sample_idx), len(split_bytes)]
    entropy.extend(split_bytes)
    seed_sequence = np.random.SeedSequence(entropy)
    return np.random.default_rng(seed_sequence)


def sample_scalar_from_mode(cfg, fixed_key, range_key, mode_key, rng):
    mode = str(cfg[mode_key]).strip().lower()
    if mode == "fixed":
        return float(cfg[fixed_key])
    if mode != "range":
        raise ValueError(f"unsupported mode {mode!r} for {mode_key}")
    low, high = cfg[range_key]
    return float(rng.uniform(low, high))


def _effective_radius_bounds(substrate_rows, radius_range):
    hs_r_low, hs_r_high = radius_range
    max_radius = max(0.5, 0.5 * (substrate_rows - 1))
    effective_high = min(float(hs_r_high), float(max_radius))
    if float(hs_r_low) > effective_high:
        raise ValueError(
            "radius range is incompatible with substrate_rows; "
            f"expected lower bound <= {effective_high:.3f} for substrate_rows={substrate_rows}"
        )
    return float(hs_r_low), effective_high


def _uniform_float_pair(value_range, rng):
    low, high = value_range
    return float(rng.uniform(low, high))


def _sample_count(count_range, rng):
    low, high = count_range
    return int(rng.integers(low, high + 1))


def _sample_center_row(substrate_rows, depth_range, rng):
    top_row = float(substrate_rows - 1)
    depth = _uniform_float_pair(depth_range, rng)
    return top_row - depth, depth


def _sample_center_col(n, sigma_x, rng):
    margin = min(max(int(np.ceil(sigma_x)), 0), max(n // 2 - 1, 0))
    if margin <= 0 or 2 * margin >= n:
        return 0.5 * (n - 1)
    return float(rng.uniform(margin, n - 1 - margin))


def _add_gaussian_component(field, substrate_mask, ii, jj, center_row, center_col, sigma_y, sigma_x, peak):
    exponent = ((ii - center_row) ** 2) / (2.0 * sigma_y ** 2) + ((jj - center_col) ** 2) / (2.0 * sigma_x ** 2)
    component = float(peak) * np.exp(-exponent)
    field[substrate_mask] += component[substrate_mask]


def _sample_band_specs(substrate_rows, n, sampling_cfg, rng):
    count = _sample_count(sampling_cfg["top_band_count_range"], rng)
    bands = []
    for _ in range(count):
        sigma_y = _uniform_float_pair(sampling_cfg["top_band_thickness_range"], rng)
        sigma_x = _uniform_float_pair(sampling_cfg["top_band_width_range"], rng)
        peak = _uniform_float_pair(sampling_cfg["top_band_peak_range"], rng)
        center_row, depth = _sample_center_row(substrate_rows, sampling_cfg["top_band_depth_range"], rng)
        center_col = _sample_center_col(n, sigma_x, rng)
        bands.append(
            {
                "center_row": float(center_row),
                "center_col": float(center_col),
                "depth": float(depth),
                "peak": float(peak),
                "sigma_y": float(sigma_y),
                "sigma_x": float(sigma_x),
            }
        )
    return bands


def _sample_hotspot_specs(substrate_rows, n, sampling_cfg, rng, prefix):
    count = _sample_count(sampling_cfg[f"{prefix}_hotspot_count_range"], rng)
    radius_range = _effective_radius_bounds(substrate_rows, sampling_cfg[f"{prefix}_hotspot_radius_range"])
    depth_range = sampling_cfg[f"{prefix}_hotspot_depth_range"]
    peak_range = sampling_cfg[f"{prefix}_hotspot_peak_range"]
    hotspots = []
    for _ in range(count):
        radius = _uniform_float_pair(radius_range, rng)
        peak = _uniform_float_pair(peak_range, rng)
        center_row, depth = _sample_center_row(substrate_rows, depth_range, rng)
        center_col = _sample_center_col(n, radius, rng)
        hotspots.append(
            {
                "center_row": float(center_row),
                "center_col": float(center_col),
                "depth": float(depth),
                "peak": float(peak),
                "radius": float(radius),
            }
        )
    return hotspots


def sample_initial_temperature(grid_cfg, boundary_cfg, geometry_cfg, sampling_cfg, substrate_mask, rng):
    n = grid_cfg["size"]
    substrate_rows = int(geometry_cfg["substrate_rows"])
    t_env = float(boundary_cfg["T_env"])
    bg_low, bg_high = sampling_cfg["background_temp_range"]
    background_temp = float(rng.uniform(bg_low, bg_high))
    u0 = np.full((n, n), t_env, dtype=np.float64)
    u0[substrate_mask] = background_temp
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    init_mode = str(sampling_cfg.get("init_mode", "layered_measured_like")).strip().lower()

    if init_mode != "layered_measured_like":
        raise ValueError(f"unsupported init_mode={init_mode!r}; expected 'layered_measured_like'")

    top_bands = _sample_band_specs(substrate_rows, n, sampling_cfg, rng)
    for band in top_bands:
        _add_gaussian_component(
            u0,
            substrate_mask,
            ii,
            jj,
            band["center_row"],
            band["center_col"],
            band["sigma_y"],
            band["sigma_x"],
            band["peak"],
        )

    shallow_hotspots = _sample_hotspot_specs(substrate_rows, n, sampling_cfg, rng, "shallow")
    for hotspot in shallow_hotspots:
        _add_gaussian_component(
            u0,
            substrate_mask,
            ii,
            jj,
            hotspot["center_row"],
            hotspot["center_col"],
            hotspot["radius"],
            hotspot["radius"],
            hotspot["peak"],
        )

    deep_hotspots = _sample_hotspot_specs(substrate_rows, n, sampling_cfg, rng, "deep")
    for hotspot in deep_hotspots:
        _add_gaussian_component(
            u0,
            substrate_mask,
            ii,
            jj,
            hotspot["center_row"],
            hotspot["center_col"],
            hotspot["radius"],
            hotspot["radius"],
            hotspot["peak"],
        )

    t_max = sampling_cfg.get("T_max")
    if t_max is not None:
        u0[substrate_mask] = np.clip(u0[substrate_mask], t_env, t_max)

    return u0, {
        "init_mode": init_mode,
        "background_temp": background_temp,
        "num_top_bands": len(top_bands),
        "top_bands": top_bands,
        "num_shallow_hotspots": len(shallow_hotspots),
        "shallow_hotspots": shallow_hotspots,
        "num_deep_hotspots": len(deep_hotspots),
        "deep_hotspots": deep_hotspots,
    }


def build_substrate_mask(grid_cfg, geometry_cfg):
    n = grid_cfg["size"]
    substrate_rows = int(geometry_cfg["substrate_rows"])
    mask = np.zeros((n, n), dtype=bool)
    mask[:substrate_rows, :] = True
    return mask


def validate_geometry(grid_cfg, geometry_cfg):
    n = grid_cfg["size"]
    substrate_rows = int(geometry_cfg["substrate_rows"])
    part_height_max = int(geometry_cfg.get("part_height_max", 0))
    num_layers = int(geometry_cfg.get("num_layers", 1))
    if not (1 <= substrate_rows < n):
        raise ValueError(f"substrate_rows={substrate_rows} must be in [1, {n - 1}]")
    if num_layers < 1:
        raise ValueError(f"num_layers={num_layers} must be >= 1")
    if part_height_max > 0 and substrate_rows + part_height_max >= n:
        raise ValueError(
            f"substrate_rows + part_height_max = {substrate_rows + part_height_max} must be < grid size {n}"
        )


def validate_process(process_cfg):
    inter_layer_dwell = float(process_cfg.get("inter_layer_dwell", 0.0))
    final_cooldown = float(process_cfg.get("final_cooldown", 0.0))
    if inter_layer_dwell < 0.0:
        raise ValueError(f"inter_layer_dwell={inter_layer_dwell} must be >= 0")
    if final_cooldown < 0.0:
        raise ValueError(f"final_cooldown={final_cooldown} must be >= 0")


def validate_deposition_and_sampling(grid_cfg, geometry_cfg, deposition_cfg, sampling_cfg):
    n = grid_cfg["size"]
    substrate_rows = int(geometry_cfg["substrate_rows"])
    part_height_max = int(geometry_cfg.get("part_height_max", 0))
    num_layers = int(geometry_cfg.get("num_layers", 1))
    layer_height = int(round(float(deposition_cfg["height"])))
    total_part_height = num_layers * layer_height
    if layer_height <= 0:
        raise ValueError(f"deposition.height must be positive, got {deposition_cfg['height']}")
    if substrate_rows + total_part_height >= n:
        raise ValueError(
            f"substrate_rows + num_layers * deposition.height = {substrate_rows + total_part_height} "
            f"must be < grid size {n}"
        )
    if part_height_max > 0 and total_part_height > part_height_max:
        raise ValueError(
            f"num_layers * deposition.height = {total_part_height} must be <= part_height_max={part_height_max}"
        )
    init_mode = str(sampling_cfg.get("init_mode", "layered_measured_like")).strip().lower()
    if init_mode != "layered_measured_like":
        raise ValueError(f"unsupported init_mode={init_mode!r}; expected 'layered_measured_like'")

    top_low, top_high = sampling_cfg["top_band_depth_range"]
    shallow_low, shallow_high = sampling_cfg["shallow_hotspot_depth_range"]
    deep_low, deep_high = sampling_cfg["deep_hotspot_depth_range"]
    max_depth = substrate_rows - 1

    for name, (low, high) in (
        ("top_band_depth_range", (top_low, top_high)),
        ("shallow_hotspot_depth_range", (shallow_low, shallow_high)),
        ("deep_hotspot_depth_range", (deep_low, deep_high)),
    ):
        if low < 0 or high > max_depth:
            raise ValueError(
                f"{name}={sampling_cfg[name]} must lie within [0, {max_depth}] for substrate_rows={substrate_rows}"
            )

    if shallow_high >= deep_low:
        raise ValueError(
            "shallow_hotspot_depth_range and deep_hotspot_depth_range must not overlap; "
            f"got shallow={sampling_cfg['shallow_hotspot_depth_range']} deep={sampling_cfg['deep_hotspot_depth_range']}"
        )

    for name in (
        "top_band_count_range",
        "shallow_hotspot_count_range",
        "deep_hotspot_count_range",
    ):
        low, high = sampling_cfg[name]
        if low < 0 or high < low:
            raise ValueError(f"invalid {name}={sampling_cfg[name]}")

    _effective_radius_bounds(substrate_rows, sampling_cfg["shallow_hotspot_radius_range"])
    _effective_radius_bounds(substrate_rows, sampling_cfg["deep_hotspot_radius_range"])


def _flip_scan_direction(scan_direction):
    direction = str(scan_direction).strip().lower()
    if direction == "left_to_right":
        return "right_to_left"
    if direction == "right_to_left":
        return "left_to_right"
    raise ValueError(f"unsupported scan_direction={scan_direction!r}")


def resolve_scan_path(grid_cfg, process_cfg, heat_source_cfg, scan_direction=None):
    n = grid_cfg["size"]
    width_cells = max(1, int(round(2.0 * float(heat_source_cfg["radius"]))))
    direction = str(scan_direction or process_cfg["scan_direction"]).strip().lower()
    if direction not in {"left_to_right", "right_to_left"}:
        raise ValueError(f"unsupported scan_direction={direction!r}")

    start_col = int(process_cfg["start_col"])
    end_col = int(process_cfg["end_col"])
    if not (0 <= start_col < n and 0 <= end_col < n):
        raise ValueError(f"start_col={start_col}, end_col={end_col} must lie in [0, {n - 1}]")
    if start_col >= end_col:
        raise ValueError("start_col must be smaller than end_col")

    half_span = 0.5 * (width_cells - 1)
    center_start = max(float(start_col) + half_span, 0.0)
    center_end = min(float(end_col) - half_span, float(n - 1))
    if center_end <= center_start:
        raise ValueError(
            "source radius is too large for the configured start/end columns; no admissible source path remains"
        )

    if direction == "left_to_right":
        return {"center_start": center_start, "center_end": center_end, "sign": 1.0, "width_cells": width_cells}
    return {"center_start": center_end, "center_end": center_start, "sign": -1.0, "width_cells": width_cells}


def build_layer_schedule(grid_cfg, geometry_cfg, process_cfg, heat_source_cfg, deposition_cfg):
    num_layers = int(geometry_cfg.get("num_layers", 1))
    substrate_rows = int(geometry_cfg["substrate_rows"])
    layer_height = int(round(float(deposition_cfg["height"])))
    scan_speed = float(process_cfg["scan_speed"])
    inter_layer_dwell = float(process_cfg.get("inter_layer_dwell", 0.0))
    explicit_final_cooldown = float(process_cfg.get("final_cooldown", 0.0))
    alternate_direction = bool(process_cfg.get("alternate_direction", True))

    base_path = resolve_scan_path(grid_cfg, process_cfg, heat_source_cfg)
    travel_distance = abs(float(base_path["center_end"]) - float(base_path["center_start"]))
    travel_time = travel_distance / max(scan_speed, 1e-12)
    legacy_t_end = float(grid_cfg.get("t_end", 0.0))
    legacy_extra_cooldown = max(0.0, legacy_t_end - travel_time)
    final_cooldown = max(explicit_final_cooldown, legacy_extra_cooldown)

    layers = []
    time_cursor = 0.0
    base_direction = str(process_cfg["scan_direction"]).strip().lower()
    for layer_idx in range(num_layers):
        direction = base_direction
        if alternate_direction and layer_idx % 2 == 1:
            direction = _flip_scan_direction(base_direction)
        path_cfg = resolve_scan_path(grid_cfg, process_cfg, heat_source_cfg, scan_direction=direction)
        row_start = substrate_rows + layer_idx * layer_height
        row_end = row_start + layer_height - 1
        scan_start = time_cursor
        scan_end = scan_start + travel_time
        dwell_end = scan_end + (inter_layer_dwell if layer_idx < num_layers - 1 else 0.0)
        layers.append(
            {
                "layer_index": layer_idx,
                "row_start": row_start,
                "row_end": row_end,
                "source_row": float(row_end),
                "scan_direction": direction,
                "scan_start": float(scan_start),
                "scan_end": float(scan_end),
                "dwell_end": float(dwell_end),
                "travel_time": float(travel_time),
                "center_start": float(path_cfg["center_start"]),
                "center_end": float(path_cfg["center_end"]),
                "direction_sign": float(path_cfg["sign"]),
                "width_cells": int(path_cfg["width_cells"]),
            }
        )
        time_cursor = dwell_end

    build_end_time = layers[-1]["scan_end"] if layers else 0.0
    total_time = max(time_cursor + final_cooldown, 0.0)
    return {
        "layers": layers,
        "travel_time": float(travel_time),
        "build_end_time": float(build_end_time),
        "total_time": float(total_time),
        "inter_layer_dwell": float(inter_layer_dwell),
        "final_cooldown": float(final_cooldown),
        "alternate_direction": alternate_direction,
        "width_cells": int(base_path["width_cells"]),
    }


def _footprint_col_bounds(n, center_col, width_cells):
    left = int(round(float(center_col) - 0.5 * (width_cells - 1)))
    right = left + width_cells - 1
    if left < 0:
        right += -left
        left = 0
    if right >= n:
        left -= right - (n - 1)
        right = n - 1
    left = max(0, left)
    right = min(n - 1, right)
    return left, right


def build_deposition_mask(grid_cfg, layer_cfg, center_col, deposition_cfg, process_cfg, heat_source_cfg):
    n = grid_cfg["size"]
    delta = float(process_cfg.get("delta", 0.0))
    birth_center_col = float(center_col) - float(delta)
    layer_height = int(round(float(deposition_cfg["height"])))
    if layer_height <= 0:
        raise ValueError(f"deposition.height must be positive, got {deposition_cfg['height']}")

    width_cells = max(1, int(round(2.0 * float(heat_source_cfg["radius"]))))
    left, right = _footprint_col_bounds(n, birth_center_col, width_cells)

    row_start = int(layer_cfg["row_start"])
    row_end = int(layer_cfg.get("row_end", row_start + layer_height - 1))
    expected_row_end = row_start + layer_height - 1
    if row_end != expected_row_end:
        raise ValueError(
            f"layer_cfg row_end={row_end} is incompatible with deposition.height={layer_height}; "
            f"expected {expected_row_end}"
        )
    if row_end >= n:
        raise ValueError(
            f"layer row_end={row_end} exceeds grid size {n}; reduce num_layers, deposition.height, or substrate_rows"
        )

    base_mask = np.zeros((n, n), dtype=bool)
    base_mask[row_start:row_end + 1, left:right + 1] = True
    center_row = row_start + 0.5 * (layer_height - 1)
    return base_mask, float(center_row), float(birth_center_col), int(right - left + 1)


def build_swept_deposition_mask(
    grid_cfg,
    layer_cfg,
    center_col_start,
    center_col_end,
    deposition_cfg,
    process_cfg,
    heat_source_cfg,
):
    n = grid_cfg["size"]
    delta = float(process_cfg.get("delta", 0.0))
    birth_center_col_start = float(center_col_start) - float(delta)
    birth_center_col_end = float(center_col_end) - float(delta)
    layer_height = int(round(float(deposition_cfg["height"])))
    if layer_height <= 0:
        raise ValueError(f"deposition.height must be positive, got {deposition_cfg['height']}")

    width_cells = max(1, int(round(2.0 * float(heat_source_cfg["radius"]))))
    left_start, right_start = _footprint_col_bounds(n, birth_center_col_start, width_cells)
    left_end, right_end = _footprint_col_bounds(n, birth_center_col_end, width_cells)
    left = min(left_start, left_end)
    right = max(right_start, right_end)

    row_start = int(layer_cfg["row_start"])
    row_end = int(layer_cfg.get("row_end", row_start + layer_height - 1))
    expected_row_end = row_start + layer_height - 1
    if row_end != expected_row_end:
        raise ValueError(
            f"layer_cfg row_end={row_end} is incompatible with deposition.height={layer_height}; "
            f"expected {expected_row_end}"
        )
    if row_end >= n:
        raise ValueError(
            f"layer row_end={row_end} exceeds grid size {n}; reduce num_layers, deposition.height, or substrate_rows"
        )

    base_mask = np.zeros((n, n), dtype=bool)
    base_mask[row_start:row_end + 1, left:right + 1] = True
    center_row = row_start + 0.5 * (layer_height - 1)
    return base_mask, float(center_row), float(birth_center_col_end), int(right - left + 1)


def build_volumetric_source(grid_cfg, source_row, center_col, heat_source_cfg, active_mask, peak_value=None):
    n = grid_cfg["size"]
    peak = float(heat_source_cfg["peak_value"]) if peak_value is None else float(peak_value)
    radius = float(heat_source_cfg["radius"])
    ii, jj = np.meshgrid(np.arange(n, dtype=np.float64), np.arange(n, dtype=np.float64), indexing="ij")
    source = peak * np.exp(-((ii - float(source_row)) ** 2 + (jj - center_col) ** 2) / (2.0 * radius ** 2))
    return source * active_mask.astype(np.float64)


def sample_process_parameters(process_cfg, heat_source_cfg, deposition_cfg, rng):
    sampled_process = dict(process_cfg)
    sampled_source = dict(heat_source_cfg)
    sampled_deposition = dict(deposition_cfg)

    sampled_process["scan_speed"] = sample_scalar_from_mode(
        process_cfg, "scan_speed", "scan_speed_range", "scan_speed_mode", rng
    )
    sampled_source["peak_value"] = sample_scalar_from_mode(
        heat_source_cfg, "peak_value", "peak_range", "peak_mode", rng
    )
    return sampled_process, sampled_source, sampled_deposition


def process_param_vector(boundary_cfg, geometry_cfg, process_cfg, heat_source_cfg, deposition_cfg, dx_mm):
    """工艺参数代表性标量向量。长度相关量由"格"换算成 mm(×dx_mm)：
    scan_speed[mm/s]、source_radius[mm]、layer_height[mm]、delta[mm]。
    source_row/substrate_rows 是网格行号/行数(定位用)，按契约保持"格"，不转 mm。
    列名与单位见 PROCESS_PARAM_NAMES。
    """
    dx_mm = float(dx_mm)
    layer_height_cells = float(deposition_cfg["height"])
    source_row = float(geometry_cfg["substrate_rows"] + int(round(layer_height_cells)) - 1)  # 行号(格)
    values = np.array(
        [
            float(process_cfg["scan_speed"]) * dx_mm,          # cells/s -> mm/s
            float(heat_source_cfg["peak_value"]),              # W
            float(heat_source_cfg["radius"]) * dx_mm,          # cells -> mm
            layer_height_cells * dx_mm,                        # cells -> mm
            float(heat_source_cfg.get("absorptivity", 0.0)),   # 无量纲
            float(process_cfg.get("delta", 0.0)) * dx_mm,      # cells -> mm
            float(boundary_cfg.get("h_conv", 0.0)),            # W/(m^2·K)
            float(boundary_cfg.get("h_bottom", 0.0)),          # W/(m^2·K)
            source_row,                                        # 格(行号)
            float(geometry_cfg["substrate_rows"]),             # 格(行数)
        ],
        dtype=np.float64,
    )
    return list(PROCESS_PARAM_NAMES), values
