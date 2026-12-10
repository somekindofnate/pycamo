import cv2
import numpy as np


# --- TOROIDAL & QUANTIZATION PRIMITIVES ---

def resize_periodic(arr, target_w, target_h, interpolation=cv2.INTER_CUBIC):
    """Exact 1x-memory periodic resize using cv2.remap with BORDER_WRAP."""
    h, w = arr.shape[:2]
    mx = np.arange(target_w, dtype=np.float32) * (w / float(target_w))
    my = np.arange(target_h, dtype=np.float32) * (h / float(target_h))
    gx, gy = np.meshgrid(mx, my)
    return cv2.remap(arr, gx, gy, interpolation=interpolation, borderMode=cv2.BORDER_WRAP)


def gaussian_blur_periodic(arr, ksize=(0, 0), sigma=1.0):
    """Seam-free periodic Gaussian blur via minimal BORDER_WRAP padding."""
    pad = max(ksize[0] // 2, int(np.ceil(sigma * 3.5))) + 2
    padded = cv2.copyMakeBorder(arr, pad, pad, pad, pad, cv2.BORDER_WRAP)
    blurred = cv2.GaussianBlur(padded, ksize, sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    return blurred[pad:-pad, pad:-pad]


def generate_1_over_f_field(size, beta, rng, periodic=True, horiz_stretch=1.0, min_freq=1.0):
    """Isotropic or horizontally stretched 2D fractal field with A(f_s) ~ f_s^(-beta)."""
    white = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    fft_white = np.fft.rfft2(white)

    f_scale = size if periodic else 1.0
    ky = np.fft.fftfreq(size)[:, None] * f_scale
    kx = np.fft.rfftfreq(size)[None, :] * f_scale * horiz_stretch
    freq = np.sqrt(kx**2 + ky**2).astype(np.float32)
    freq[0, 0] = 1.0

    amp_filter = np.power(freq, -beta)
    amp_filter[0, 0] = 0.0
    if min_freq > 1.0:
        amp_filter[freq < min_freq] = 0.0

    field = np.fft.irfft2(fft_white * amp_filter, s=(size, size)).astype(np.float32)
    f_min, f_max = float(field.min()), float(field.max())
    return (field - f_min) / (f_max - f_min) if f_max > f_min else np.zeros_like(field)


def quantize_field(field, num_colors, proportions=None):
    """Maps a [0, 1] scalar field into discrete uint8 labels [0..num_colors-1]."""
    if proportions is None or len(proportions) != num_colors:
        defaults = {4: [0.47, 0.30, 0.18, 0.05], 3: [0.50, 0.32, 0.18], 2: [0.65, 0.35]}
        proportions = defaults.get(num_colors, [1.0 / num_colors] * num_colors)

    cum_pcts = np.cumsum(proportions)[:-1] * 100.0
    thresholds = np.percentile(field, cum_pcts)
    return np.digitize(field, thresholds).astype(np.uint8)


def toroidal_voronoi_indices(width, height, seeds_xy, tileable=True, row_chunk=64):
    """Exact nearest-seed Voronoi cell IDs in bounded memory via row chunking."""
    sx = seeds_xy[:, 0].astype(np.float32)[:, None, None]
    sy = seeds_xy[:, 1].astype(np.float32)[:, None, None]
    xs = np.linspace(0.0, 1.0, width, endpoint=False, dtype=np.float32)[None, None, :]
    ys_all = np.linspace(0.0, 1.0, height, endpoint=False, dtype=np.float32)

    cell_ids = np.empty((height, width), dtype=np.int32)
    dx = np.abs(xs - sx)
    if tileable:
        dx = np.minimum(dx, 1.0 - dx)
    dx2 = dx * dx

    for y0 in range(0, height, row_chunk):
        y1 = min(height, y0 + row_chunk)
        ys = ys_all[y0:y1][None, :, None]
        dy = np.abs(ys - sy)
        if tileable:
            dy = np.minimum(dy, 1.0 - dy)
        cell_ids[y0:y1] = np.argmin(dx2 + (dy * dy), axis=0)

    return cell_ids


def _tile_offsets(width, height, tileable):
    return [(dx * width, dy * height) for dx in (-1, 0, 1) for dy in (-1, 0, 1)] if tileable else [(0, 0)]


def _normalize_proportions(num_colors, proportions, fallback_map=None):
    if proportions is not None and len(proportions) == num_colors:
        p = np.array(proportions, dtype=np.float64)
        return (p / p.sum()).tolist()
    if fallback_map and num_colors in fallback_map:
        return fallback_map[num_colors]
    return [1.0 / num_colors] * num_colors


def _clamp_scale(scale):
    return float(np.clip(scale, 0.25, 4.0))


# =============================================================================
# ENGINE 1: SINGLE-FIELD FOURIER (fractal, dualtex)
# =============================================================================

def engine_single_field_fft(width, height, num_colors, rng, beta=1.1, tileable=True,
                            proportions=None, scale=1.0, dual_scale=False, max_work=1024):
    s = _clamp_scale(scale)
    min_freq = max(1.0, 1.0 / s) if s < 1.0 else 1.0

    if dual_scale:
        base_grid = max(64, min(320, width // 16))
        grid = max(32, min(512, int(round(base_grid / s))))
        macro = generate_1_over_f_field(grid, beta=beta + 0.65, rng=rng, periodic=tileable, min_freq=min_freq)
        micro = generate_1_over_f_field(grid, beta=max(0.4, beta - 0.35), rng=rng, periodic=tileable, min_freq=min_freq)
        labels = quantize_field((0.68 * macro) + (0.32 * micro), num_colors, proportions=proportions)
    else:
        work = min(width, max_work)
        field = generate_1_over_f_field(work, beta=beta, rng=rng, periodic=tileable, min_freq=min_freq)
        labels = quantize_field(field, num_colors, proportions=proportions)

    return cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)


# =============================================================================
# ENGINE 2: MULTI-FIELD ANISOTROPIC ARGMAX (digital, type21, dpm)
# =============================================================================

def engine_multifield_argmax(width, height, num_colors, rng, beta=1.1, tileable=True,
                             proportions=None, scale=1.0, grid=72, horiz_stretch=1.5,
                             beta_boost=0.55, dither_std=0.28, dither_subgrid=None, star_rate=0.0):
    s = _clamp_scale(scale)
    work = max(24, min(width, int(round(grid / s))))
    props = _normalize_proportions(
        num_colors, proportions,
        fallback_map={5: [0.30, 0.26, 0.20, 0.14, 0.10], 4: [0.34, 0.28, 0.22, 0.16], 3: [0.42, 0.34, 0.24], 2: [0.60, 0.40]},
    )

    f_scale = work if tileable else 1.0
    ky = np.fft.fftfreq(work)[:, None] * f_scale
    kx = np.fft.rfftfreq(work)[None, :] * f_scale * horiz_stretch
    freq = np.sqrt(kx**2 + ky**2).astype(np.float32)
    freq[0, 0] = 1.0

    amp = np.power(freq, -(beta + beta_boost))
    amp[0, 0] = 0.0

    fields = np.empty((num_colors, work, work), dtype=np.float32)
    for c in range(num_colors):
        white = rng.normal(0.0, 1.0, (work, work)).astype(np.float32)
        f = np.fft.irfft2(np.fft.rfft2(white) * amp, s=(work, work)).astype(np.float32)
        f = (f - f.mean()) / (f.std() + 1e-6)

        if dither_std > 0.0:
            if dither_subgrid:
                sub = max(24, work // dither_subgrid)
                noise = rng.normal(0.0, dither_std, (sub, sub)).astype(np.float32)
                f += cv2.resize(noise, (work, work), interpolation=cv2.INTER_NEAREST)
            else:
                f += rng.normal(0.0, dither_std, (work, work)).astype(np.float32)

        fields[c] = f + (props[c] * 2.15)

    labels_grid = np.argmax(fields, axis=0).astype(np.uint8)

    if star_rate > 0.0:
        star_mask = rng.random((work, work)) < star_rate
        star_choices = np.array([num_colors - 1, max(0, num_colors - 2)], dtype=np.uint8)
        star_vals = rng.choice(star_choices, size=(work, work))
        labels_grid[star_mask] = star_vals[star_mask]

    return cv2.resize(labels_grid, (width, height), interpolation=cv2.INTER_NEAREST)


# =============================================================================
# ENGINE 3: LAYERED WARPED ORGANIC / BANDS (organic, erdl, jigsaw, tiger, klmk)
# =============================================================================

def engine_layered_organic(width, height, num_colors, rng, beta=1.1, tileable=True,
                           proportions=None, scale=1.0, nx=5, ny=8, warp_n=4,
                           warp_amp=0.075, branch_top=True, klmk_block_div=None):
    s = _clamp_scale(scale)
    props = _normalize_proportions(
        num_colors, proportions,
        fallback_map={4: [0.35, 0.30, 0.20, 0.15], 3: [0.45, 0.33, 0.22], 2: [0.62, 0.38]},
    )

    if klmk_block_div is not None:
        div = max(8, int(round(klmk_block_div / s)))
        block = max(4, width // div)
        lw, lh = max(4, width // block), max(4, height // block)
        noise = rng.random((lh, lw), dtype=np.float32)
        blurred = gaussian_blur_periodic(noise, ksize=(9, 9), sigma=2.0) if tileable else cv2.GaussianBlur(noise, (9, 9), 2.0)
        labels_low = quantize_field(blurred, num_colors, proportions=props)
        return cv2.resize(labels_low, (width, height), interpolation=cv2.INTER_NEAREST)

    p = np.array(props, dtype=np.float64)
    work = min(width, 1024)
    labels = np.zeros((work, work), dtype=np.uint8)
    gx, gy = np.meshgrid(np.arange(work, dtype=np.float32), np.arange(work, dtype=np.float32))
    border = cv2.BORDER_WRAP if tileable else cv2.BORDER_REFLECT
    smooth_sigma = max(1.5, work / 256.0)

    for i in range(1, num_colors):
        above_cov = float(p[i + 1 :].sum())
        raw_cov = float(np.clip(p[i] / max(1e-6, 1.0 - above_cov), 0.03, 0.92))

        is_top_branch = branch_top and (num_colors >= 4 and i == num_colors - 1)
        cur_nx = max(2, int(round((nx / s) * (1.4 if is_top_branch else 1.0))))
        cur_ny = max(2, int(round((ny / s) * (1.4 if is_top_branch else 1.0))))
        cur_wn = max(2, int(round(warp_n / np.sqrt(s))) + (1 if is_top_branch else 0))
        amp_px = work * (warp_amp * s * (1.25 if is_top_branch else 1.0))

        base_low = rng.random((cur_ny, cur_nx), dtype=np.float32)
        wx_low = rng.random((cur_wn, cur_wn), dtype=np.float32) * 2.0 - 1.0
        wy_low = rng.random((cur_wn, cur_wn), dtype=np.float32) * 2.0 - 1.0

        if tileable:
            field = resize_periodic(base_low, work, work, cv2.INTER_CUBIC)
            wx = resize_periodic(wx_low, work, work, cv2.INTER_CUBIC) * amp_px
            wy = resize_periodic(wy_low, work, work, cv2.INTER_CUBIC) * amp_px
        else:
            field = cv2.resize(base_low, (work, work), interpolation=cv2.INTER_CUBIC)
            wx = cv2.resize(wx_low, (work, work), interpolation=cv2.INTER_CUBIC) * amp_px
            wy = cv2.resize(wy_low, (work, work), interpolation=cv2.INTER_CUBIC) * amp_px

        warped = cv2.remap(field, gx + wx, gy + wy, interpolation=cv2.INTER_LINEAR, borderMode=border)
        warped = (
            gaussian_blur_periodic(warped, sigma=smooth_sigma)
            if tileable
            else cv2.GaussianBlur(warped, (0, 0), sigmaX=smooth_sigma, borderType=cv2.BORDER_REPLICATE)
        )

        thresh = float(np.percentile(warped, (1.0 - raw_cov) * 100.0))
        labels[warped >= thresh] = np.uint8(i)

    return labels if work == width else cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)


# =============================================================================
# ENGINE 4: TOROIDAL VORONOI TESSELLATION (chunk, lozenge, dazzle)
# =============================================================================

def engine_toroidal_voronoi(width, height, num_colors, rng, beta=1.1, tileable=True,
                            proportions=None, scale=1.0, mode="chunk", n_cells=140):
    s = _clamp_scale(scale)

    if mode == "dazzle":
        work = min(width, 512)
        num_regions = max(3, int(round(int(rng.integers(4, 8)) / np.sqrt(s))))
        seeds = rng.random((num_regions, 2), dtype=np.float32)
        regions = toroidal_voronoi_indices(work, work, seeds, tileable=tileable)

        u = np.linspace(0.0, 1.0, work, endpoint=False, dtype=np.float32)
        v = np.linspace(0.0, 1.0, work, endpoint=False, dtype=np.float32)
        U, V = np.meshgrid(u, v)

        base_freqs = np.array([-6, -5, -4, -3, -2, 2, 3, 4, 5, 6])
        freqs = np.unique(np.clip(np.round(base_freqs / s).astype(int), -16, 16))
        freqs = freqs[freqs != 0]
        if len(freqs) == 0:
            freqs = np.array([-2, 2])

        labels = np.zeros((work, work), dtype=np.uint8)
        for r_idx in range(num_regions):
            kx, ky = int(rng.choice(freqs)), int(rng.choice(freqs))
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            wave = (np.sin(2.0 * np.pi * (kx * U + ky * V) + phase) + 1.0) * 0.5
            reg_lbl = np.clip(np.floor(wave * num_colors).astype(np.uint8), 0, num_colors - 1)
            mask = regions == r_idx
            labels[mask] = reg_lbl[mask]
        return cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)

    if mode == "lozenge":
        work = min(width, 768)
        nx = ny = max(4, min(22, int(round(10 / s))))
        xs, ys = [], []
        for row in range(ny):
            for col in range(nx):
                x = (col + (0.5 if row % 2 else 0.0) + float(rng.uniform(-0.28, 0.28))) / nx
                y = (row + float(rng.uniform(-0.28, 0.28))) / ny
                xs.append(x % 1.0)
                ys.append(y % 1.0)
        seeds = np.stack([xs, ys], axis=1).astype(np.float32)
        cell_ids = toroidal_voronoi_indices(work, work, seeds, tileable=tileable)

        n_total = len(seeds)
        adj = [set() for _ in range(n_total)]
        for shift_axis in (0, 1):
            shifted = np.roll(cell_ids, 1, axis=shift_axis)
            diff = cell_ids != shifted
            pairs = np.unique(np.stack([cell_ids[diff], shifted[diff]], axis=1), axis=0)
            for a, b in pairs:
                adj[int(a)].add(int(b))
                adj[int(b)].add(int(a))

        cell_colors = np.full(n_total, -1, dtype=np.int32)
        color_counts = np.zeros(num_colors, dtype=np.int32)
        for cid in rng.permutation(n_total):
            used = {cell_colors[nb] for nb in adj[cid] if cell_colors[nb] >= 0}
            candidates = [c for c in range(num_colors) if c not in used] or list(range(num_colors))
            best = min(candidates, key=lambda c: (color_counts[c], rng.random()))
            cell_colors[cid] = best
            color_counts[best] += 1

        labels = cell_colors[cell_ids].astype(np.uint8)
        return labels if work == width else cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)

    work = min(width, 1024)
    cells = max(16, min(600, int(round(n_cells / (s * s)))))
    seeds = rng.random((cells, 2), dtype=np.float32)
    cell_ids = toroidal_voronoi_indices(work, work, seeds, tileable=tileable)

    g_size = max(3, int(round((work / 128.0) / s)))
    guide_low = rng.random((g_size, g_size), dtype=np.float32)
    guide = (
        resize_periodic(guide_low, work, work, cv2.INTER_CUBIC)
        if tileable
        else cv2.resize(guide_low, (work, work), interpolation=cv2.INTER_CUBIC)
    )
    sx_px = np.clip((seeds[:, 0] * work).astype(np.int32), 0, work - 1)
    sy_px = np.clip((seeds[:, 1] * work).astype(np.int32), 0, work - 1)
    seed_labels = quantize_field(guide[sy_px, sx_px], num_colors, proportions=proportions)

    labels = seed_labels[cell_ids]
    return labels if work == width else cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)


# =============================================================================
# ENGINE 5: CLUSTERED STIPPLE & SPOTS (flecktarn, frogskin)
# =============================================================================

def engine_clustered_stipple(width, height, num_colors, rng, beta=1.1, tileable=True,
                             proportions=None, scale=1.0, style="flecktarn"):
    s = _clamp_scale(scale)
    count_mult = float(np.clip(1.0 / (s * s), 0.2, 3.5))
    labels = np.zeros((height, width), dtype=np.uint8)
    offsets = _tile_offsets(width, height, tileable)
    work = min(width, 256)

    for i in range(1, num_colors):
        cluster = generate_1_over_f_field(work, beta=1.85, rng=rng, periodic=tileable)
        cluster_hi = cv2.resize(cluster, (width, height), interpolation=cv2.INTER_LINEAR)

        if style == "frogskin":
            thresh = float(np.percentile(cluster_hi, 44 + (i * 5) % 20))
            spot_specs = [
                (int(140 * count_mult / max(1, num_colors - 1)), width * 0.022 * s, width * 0.052 * s),
                (int(180 * count_mult / max(1, num_colors - 1)), width * 0.010 * s, width * 0.024 * s),
            ]
        else:
            thresh = float(np.percentile(cluster_hi, 52 + (i * 6) % 24))
            spot_specs = [
                (int(420 * count_mult / max(1, num_colors - 1)), width * 0.010 * s, width * 0.026 * s),
                (int(900 * count_mult / max(1, num_colors - 1)), width * 0.004 * s, width * 0.011 * s),
            ]

        for count, r_min, r_max in spot_specs:
            count = max(12, count)
            cand_x = rng.integers(0, width, size=count * 3)
            cand_y = rng.integers(0, height, size=count * 3)
            keep = cluster_hi[cand_y, cand_x] >= thresh
            xs, ys = cand_x[keep][:count], cand_y[keep][:count]

            for cx, cy in zip(xs, ys):
                rx = max(2, int(rng.uniform(r_min, r_max)))
                ry = max(2, int(rx * rng.uniform(0.60, 1.40)))
                ang = float(rng.uniform(0, 180))
                for ox, oy in offsets:
                    cv2.ellipse(labels, (int(cx) + ox, int(cy) + oy), (rx, ry), ang, 0, 360, int(i), -1)
                    if style == "frogskin" and rng.random() < 0.45:
                        dx2 = int(rx * rng.uniform(-0.7, 0.7))
                        dy2 = int(ry * rng.uniform(-0.7, 0.7))
                        cv2.ellipse(
                            labels, (int(cx) + dx2 + ox, int(cy) + dy2 + oy),
                            (max(2, int(rx * 0.7)), max(2, int(ry * 0.7))), ang, 0, 360, int(i), -1,
                        )

    return labels


# =============================================================================
# ENGINE 6: VECTOR STAMPING (brush, lizard, jagged, splinter, leaf, dbdu, multicam)
# =============================================================================

def _stamp_bezier_strokes(labels, width, height, rng, offsets, layer_val, count,
                          ang_range, l_min, l_max, w_frac_range=(0.07, 0.16),
                          overprint_on=None, overprint_val=None):
    t_vals = np.linspace(0.0, 1.0, 18)
    for _ in range(max(4, count)):
        cx, cy = float(rng.integers(0, width)), float(rng.integers(0, height))
        ang = np.deg2rad(float(rng.uniform(ang_range[0], ang_range[1])))
        length = float(rng.uniform(l_min, l_max))
        max_w = float(rng.uniform(length * w_frac_range[0], length * w_frac_range[1]))

        dx, dy = np.cos(ang) * (length * 0.5), np.sin(ang) * (length * 0.5)
        p0, p2 = np.array([cx - dx, cy - dy]), np.array([cx + dx, cy + dy])
        bend = float(rng.uniform(length * 0.10, length * 0.26)) * (1.0 if rng.random() > 0.5 else -1.0)
        p1 = ((p0 + p2) * 0.5) + np.array([-np.sin(ang), np.cos(ang)]) * bend

        spine = [((1 - t) ** 2 * p0) + (2 * (1 - t) * t * p1) + (t**2 * p2) for t in t_vals]
        left_pts, right_pts = [], []
        for idx in range(len(spine) - 1):
            seg = spine[idx + 1] - spine[idx]
            seg_len = float(np.hypot(seg[0], seg[1]))
            if seg_len < 1e-5:
                continue
            nx_v, ny_v = -seg[1] / seg_len, seg[0] / seg_len
            t_prog = idx / float(len(spine) - 1)
            base_w = max_w * max(0.15, 1.0 - (2.0 * t_prog - 1.0) ** 2)
            jit = max(1.0, base_w * 0.24)
            wl = max(2.0, base_w + float(rng.uniform(-jit, jit)))
            wr = max(2.0, base_w + float(rng.uniform(-jit, jit)))
            left_pts.append([int(spine[idx][0] + nx_v * wl), int(spine[idx][1] + ny_v * wl)])
            right_pts.append([int(spine[idx][0] - nx_v * wr), int(spine[idx][1] - ny_v * wr)])

        if len(left_pts) < 2:
            continue
        poly = np.array(left_pts + right_pts[::-1], dtype=np.int32).reshape((-1, 1, 2))

        if overprint_on is not None and overprint_val is not None:
            tmp = np.zeros((height, width), dtype=np.uint8)
            for ox, oy in offsets:
                cv2.fillPoly(tmp, [poly + [ox, oy]], 1)
            stroke_mask = tmp > 0
            overlap = stroke_mask & (labels == overprint_on)
            labels[stroke_mask & ~overlap] = np.uint8(layer_val)
            labels[overlap] = np.uint8(overprint_val)
        else:
            for ox, oy in offsets:
                cv2.fillPoly(labels, [poly + [ox, oy]], int(layer_val))


def engine_vector_stamp(width, height, num_colors, rng, beta=1.1, tileable=True,
                        proportions=None, scale=1.0, style="brush"):
    s = _clamp_scale(scale)
    c_mult = float(np.clip(1.0 / s, 0.3, 3.0))
    offsets = _tile_offsets(width, height, tileable)
    labels = np.zeros((height, width), dtype=np.uint8)
    layers = max(1, num_colors - 1)

    if style == "brush":
        for i in range(1, num_colors):
            prog = i / float(layers)
            count = max(10, int((55 - prog * 28) * c_mult))
            l_min = max(20.0, width * (0.20 - prog * 0.06) * s)
            l_max = max(l_min + 16.0, width * (0.50 - prog * 0.14) * s)
            _stamp_bezier_strokes(labels, width, height, rng, offsets, i, count, (20, 70), l_min, l_max)
        return labels

    if style == "lizard":
        l_min, l_max = width * 0.16 * s, width * 0.42 * s
        _stamp_bezier_strokes(labels, width, height, rng, offsets, 1, int(52 * c_mult), (-18, 18), l_min, l_max, (0.06, 0.13))
        if num_colors >= 3:
            overprint_idx = 3 if num_colors >= 4 else 2
            _stamp_bezier_strokes(
                labels, width, height, rng, offsets, 2, int(44 * c_mult), (-16, 16), l_min * 0.9, l_max * 0.9, (0.05, 0.11),
                overprint_on=1, overprint_val=overprint_idx,
            )
        for extra in range(4, num_colors):
            _stamp_bezier_strokes(labels, width, height, rng, offsets, extra, int(20 * c_mult), (-14, 14), l_min * 0.7, l_max * 0.7, (0.04, 0.09))
        return labels

    if style == "jagged":
        for i in range(1, num_colors):
            prog = i / float(layers)
            count = max(16, int((110 - prog * 50) * c_mult))
            s_min = max(10.0, width * (0.04 - prog * 0.015) * s)
            s_max = max(s_min + 8.0, width * (0.12 - prog * 0.04) * s)
            for _ in range(count):
                cx, cy = int(rng.integers(0, width)), int(rng.integers(0, height))
                n_pts = int(rng.integers(3, 5))
                angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, n_pts))
                radii = rng.uniform(s_min, s_max, n_pts)
                pts = np.stack([
                    cx + radii * np.cos(angles) * rng.uniform(0.65, 1.35, n_pts),
                    cy + radii * np.sin(angles) * rng.uniform(0.65, 1.35, n_pts),
                ], axis=1).astype(np.int32).reshape((-1, 1, 2))
                for ox, oy in offsets:
                    cv2.fillPoly(labels, [pts + [ox, oy]], int(i))
        return labels

    if style == "splinter":
        for i in range(1, num_colors):
            count = max(10, int((36 / max(1, num_colors - 1)) * c_mult))
            for _ in range(count):
                cx, cy = int(rng.integers(0, width)), int(rng.integers(0, height))
                n_pts = int(rng.integers(4, 7))
                angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, n_pts))
                radii = rng.uniform(width * 0.055 * s, width * 0.145 * s, n_pts)
                pts = np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], axis=1).astype(np.int32)
                for ox, oy in offsets:
                    cv2.fillPoly(labels, [pts + [ox, oy]], int(i))

        rain_idx = num_colors - 1
        cols = max(14, int(round((width / 18.0) / s)))
        spacing = width / float(cols)
        thick = max(1, int(round((width / 512.0) * s)))
        for c in range(cols):
            bx = int(c * spacing + rng.uniform(-spacing * 0.25, spacing * 0.25))
            y = int(rng.integers(0, max(2, height // 10)))
            while y < height:
                d_len = max(6, int(rng.uniform(height * 0.025 * s, height * 0.065 * s)))
                gap = max(8, int(rng.uniform(height * 0.035 * s, height * 0.095 * s)))
                x0 = (bx + int(rng.integers(-2, 3))) % width
                for ox, oy in offsets:
                    cv2.line(labels, (x0 + ox, y + oy), (x0 + ox, y + d_len + oy), int(rain_idx), thick)
                y += d_len + gap
        return labels

    if style == "leaf":
        shadow_idx = num_colors - 1 if num_colors >= 3 else 0
        leaf_colors = list(range(num_colors))
        t = np.linspace(-1.0, 1.0, 14)
        unit_leaf = np.vstack([
            np.stack([t, 0.42 * (1.0 - t * t)], axis=1),
            np.stack([t[::-1], -0.42 * (1.0 - t[::-1] * t[::-1])], axis=1),
        ]).astype(np.float32)

        sh_dx, sh_dy = max(2, int(width * 0.008 * s)), max(2, int(height * 0.008 * s))
        for _ in range(max(80, int(420 * c_mult))):
            cx, cy = float(rng.integers(0, width)), float(rng.integers(0, height))
            length = float(rng.uniform(width * 0.032 * s, width * 0.085 * s))
            wid = length * float(rng.uniform(0.75, 1.25))
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            ca, sa = np.cos(ang), np.sin(ang)

            pts = np.empty_like(unit_leaf)
            pts[:, 0] = (unit_leaf[:, 0] * length) * ca - (unit_leaf[:, 1] * wid) * sa + cx
            pts[:, 1] = (unit_leaf[:, 0] * length) * sa + (unit_leaf[:, 1] * wid) * ca + cy
            poly = pts.astype(np.int32)
            col = int(rng.choice(leaf_colors))
            for ox, oy in offsets:
                if num_colors >= 3 and col != shadow_idx:
                    cv2.fillPoly(labels, [poly + [ox + sh_dx, oy + sh_dy]], int(shadow_idx))
                cv2.fillPoly(labels, [poly + [ox, oy]], col)
        return labels

    if style == "dbdu":
        has_chip_pair = num_colors >= 4
        base_n = (num_colors - 2) if has_chip_pair else max(1, num_colors - 1)
        work = min(width, 512)
        noise = rng.random((max(3, int(round((work / 64.0) / s))), max(3, int(round((work / 128.0) / s)))), dtype=np.float32)
        field = resize_periodic(noise, width, height, cv2.INTER_CUBIC) if tileable else cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
        labels = quantize_field(field, base_n)

        dark_idx = num_colors - 2 if has_chip_pair else num_colors - 1
        light_idx = num_colors - 1 if has_chip_pair else 0
        for _ in range(max(40, int(180 * c_mult))):
            cx, cy = int(rng.integers(0, width)), int(rng.integers(0, height))
            r = max(3, int(rng.uniform(width * 0.006 * s, width * 0.016 * s)))
            n_v = int(rng.integers(5, 8))
            angs = np.sort(rng.uniform(0.0, 2.0 * np.pi, n_v))
            rad = r * rng.uniform(0.65, 1.25, n_v)
            pts_dark = np.stack([cx + rad * np.cos(angs), cy + rad * np.sin(angs)], axis=1).astype(np.int32)
            sh_x, sh_y = int(r * 0.75), int(-r * 0.55)
            pts_light = np.stack([cx + sh_x + (rad * 0.65) * np.cos(angs), cy + sh_y + (rad * 0.65) * np.sin(angs)], axis=1).astype(np.int32)
            for ox, oy in offsets:
                cv2.fillPoly(labels, [pts_dark + [ox, oy]], int(dark_idx))
                if has_chip_pair:
                    cv2.fillPoly(labels, [pts_light + [ox, oy]], int(light_idx))
        return labels

    # Default "multicam"
    work = min(width, 512)
    min_freq = max(1.0, 1.0 / s) if s < 1.0 else 1.0
    macro = generate_1_over_f_field(work, beta=beta + 0.75, rng=rng, periodic=tileable, horiz_stretch=1.45, min_freq=min_freq)
    base_colors = max(2, num_colors - (2 if num_colors >= 5 else 1 if num_colors >= 4 else 0))
    labels = cv2.resize(quantize_field(macro, base_colors), (width, height), interpolation=cv2.INTER_NEAREST)

    for accent_idx in range(base_colors, num_colors):
        for _ in range(max(35, int(140 * c_mult))):
            cx, cy = int(rng.integers(0, width)), int(rng.integers(0, height))
            rx = max(3, int(rng.uniform(width * 0.012 * s, width * 0.038 * s)))
            ry = max(2, int(rx * rng.uniform(0.28, 0.55)))
            ang = float(rng.uniform(-22, 22))
            for ox, oy in offsets:
                cv2.ellipse(labels, (cx + ox, cy + oy), (rx, ry), ang, 0, 360, int(accent_idx), -1)
    return labels


# =============================================================================
# ENGINE 7: GEOMETRIC & ARCHITECTURAL GRIDS (strichtarn, dnc, tblock, kryptek)
# =============================================================================

def engine_geometric_grid(width, height, num_colors, rng, beta=1.1, tileable=True,
                          proportions=None, scale=1.0, style="tblock"):
    s = _clamp_scale(scale)
    offsets = _tile_offsets(width, height, tileable)

    if style == "strichtarn":
        labels = (
            engine_layered_organic(width, height, num_colors - 1, rng, beta=beta, tileable=tileable, scale=s, nx=4, ny=6)
            if num_colors >= 3
            else np.zeros((height, width), dtype=np.uint8)
        )
        rain_idx = num_colors - 1
        cols = max(12, int(round((width / 14.0) / s)))
        spacing = width / float(cols)
        thick = max(2, int(round((width / 380.0) * s)))
        for c in range(cols):
            bx = int(c * spacing + rng.uniform(-spacing * 0.25, spacing * 0.25))
            y = int(rng.integers(0, max(2, height // 12)))
            while y < height:
                d_len = max(6, int(rng.uniform(height * 0.018 * s, height * 0.055 * s)))
                gap = max(6, int(rng.uniform(height * 0.012 * s, height * 0.045 * s)))
                x0 = (bx + int(rng.integers(-2, 3))) % width
                for ox, oy in offsets:
                    cv2.line(labels, (x0 + ox, y + oy), (x0 + ox, y + d_len + oy), int(rain_idx), thick)
                y += d_len + gap
        return labels

    if style == "dnc":
        labels = np.zeros((height, width), dtype=np.uint8)
        grid_idx = 1 if num_colors >= 2 else 0
        blotch_idx = 2 if num_colors >= 3 else grid_idx
        cells = max(8, min(64, int(round(32 / s))))
        sx, sy = width / float(cells), height / float(cells)
        thick = max(2, int(round((width / 320.0) * s)))

        for i in range(cells):
            x, y = int(round(i * sx)), int(round(i * sy))
            cv2.line(labels, (x, 0), (x, height - 1), int(grid_idx), thick)
            cv2.line(labels, (0, y), (width - 1, y), int(grid_idx), thick)

        tick = max(3, int(sx * 0.22))
        for i in range(cells):
            for j in range(cells):
                if rng.random() < 0.35:
                    ix, iy = int(round(i * sx)), int(round(j * sy))
                    cv2.rectangle(labels, (ix - tick, iy - tick), (ix + tick, iy + tick), int(grid_idx), -1)

        for _ in range(max(12, int(round(38 / s)))):
            cx, cy = int(rng.integers(0, width)), int(rng.integers(0, height))
            r = max(6, int(rng.uniform(width * 0.018 * s, width * 0.045 * s)))
            n_v = int(rng.integers(5, 9))
            angs = np.sort(rng.uniform(0.0, 2.0 * np.pi, n_v))
            rad = r * rng.uniform(0.55, 1.35, n_v)
            pts = np.stack([cx + rad * np.cos(angs), cy + rad * np.sin(angs)], axis=1).astype(np.int32)
            for ox, oy in offsets:
                cv2.fillPoly(labels, [pts + [ox, oy]], int(blotch_idx))
        return labels

    if style == "kryptek":
        bg_n = max(2, num_colors - 1) if num_colors >= 3 else num_colors
        labels = engine_layered_organic(width, height, bg_n, rng, beta=beta, tileable=tileable, scale=s, nx=4, ny=6)

        nx = float(max(4, int(round(14.0 / s))))
        ny = float(max(2, int(round(8.0 / s))))
        aspect = nx / ny
        u = np.linspace(0.0, nx, width, endpoint=False, dtype=np.float32)[None, :]
        v = np.linspace(0.0, ny, height, endpoint=False, dtype=np.float32)[:, None]

        rx_a, ry_a = ((u + 0.5) % 1.0) - 0.5, (((v + 0.5) % 1.0) - 0.5) * aspect
        rx_b, ry_b = (u % 1.0) - 0.5, ((v % 1.0) - 0.5) * aspect
        use_a = (rx_a * rx_a + ry_a * ry_a) <= (rx_b * rx_b + ry_b * ry_b)
        rx, ry = np.where(use_a, rx_a, rx_b), np.where(use_a, ry_a, ry_b)
        hex_r = np.maximum(np.abs(rx), 0.5 * np.abs(rx) + 0.8660254 * np.abs(ry))

        mod = cv2.resize(generate_1_over_f_field(min(width, 256), beta=1.9, rng=rng, periodic=tileable), (width, height))
        border_w = np.clip((mod - 0.32) * 0.24, 0.0, 0.14)
        labels[(border_w > 0.015) & (hex_r >= (0.5 - border_w))] = np.uint8(num_colors - 1)
        return labels

    # Default "tblock"
    grid = max(6, min(40, int(round(16 / s))))
    cell_w, cell_h = width / float(grid), height / float(grid)
    labels = np.zeros((height, width), dtype=np.uint8)

    for i in range(1, num_colors):
        n_shapes = max(10, int((36 / max(1, num_colors - 1)) / np.sqrt(s)))
        for _ in range(n_shapes):
            gx = int(rng.integers(0, grid))
            gy = int(rng.integers(0, grid))
            if rng.random() < 0.55:
                bw = int(rng.integers(2, 6))
                bh = int(rng.integers(1, 4))
                x0, y0 = int(round(gx * cell_w)), int(round(gy * cell_h))
                x1, y1 = int(round((gx + bw) * cell_w)), int(round((gy + bh) * cell_h))
                for ox, oy in offsets:
                    cv2.rectangle(labels, (x0 + ox, y0 + oy), (x1 + ox, y1 + oy), int(i), -1)
            else:
                bar_w = int(rng.integers(3, 6))
                stem_h = int(rng.integers(2, 5))
                x0, y0 = int(round(gx * cell_w)), int(round(gy * cell_h))
                x1, y1 = int(round((gx + bar_w) * cell_w)), int(round((gy + 1) * cell_h))
                sx0 = int(round((gx + bar_w // 2) * cell_w))
                sx1 = int(round((gx + bar_w // 2 + 1) * cell_w))
                sy1 = int(round((gy + stem_h) * cell_h))
                for ox, oy in offsets:
                    cv2.rectangle(labels, (x0 + ox, y0 + oy), (x1 + ox, y1 + oy), int(i), -1)
                    cv2.rectangle(labels, (sx0 + ox, y0 + oy), (sx1 + ox, sy1 + oy), int(i), -1)

    return labels