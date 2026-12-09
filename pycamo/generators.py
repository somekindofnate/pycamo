import cv2
import numpy as np

GENERATOR_REGISTRY = {}


def register_generator(name):
    def decorator(fn):
        GENERATOR_REGISTRY[name] = fn
        return fn
    return decorator


# --- TOROIDAL & QUANTIZATION HELPERS ---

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


def generate_1_over_f_field(size, beta, rng, periodic=True):
    """Isotropic random-phase 2D fractal field with A(f_s) ~ f_s^(-beta)."""
    white = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    fft_white = np.fft.rfft2(white)

    scale = size if periodic else 1.0
    ky = np.fft.fftfreq(size)[:, None] * scale
    kx = np.fft.rfftfreq(size)[None, :] * scale
    freq = np.sqrt(kx**2 + ky**2).astype(np.float32)
    freq[0, 0] = 1.0

    amp_filter = np.power(freq, -beta)
    amp_filter[0, 0] = 0.0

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
    """
    Computes exact nearest-seed Voronoi cell IDs in bounded memory via row chunking.
    Zero Subdiv2D edge-clipping artifacts.
    """
    n_seeds = len(seeds_xy)
    sx = seeds_xy[:, 0].astype(np.float32)[:, None, None]  # (N, 1, 1)
    sy = seeds_xy[:, 1].astype(np.float32)[:, None, None]
    xs = np.linspace(0.0, 1.0, width, endpoint=False, dtype=np.float32)[None, None, :]
    ys_all = np.linspace(0.0, 1.0, height, endpoint=False, dtype=np.float32)

    cell_ids = np.empty((height, width), dtype=np.int32)
    dx = np.abs(xs - sx)
    if tileable:
        dx = np.minimum(dx, 1.0 - dx)
    dx2 = dx * dx  # (N, 1, W)

    for y0 in range(0, height, row_chunk):
        y1 = min(height, y0 + row_chunk)
        ys = ys_all[y0:y1][None, :, None]  # (1, chunk, 1)
        dy = np.abs(ys - sy)
        if tileable:
            dy = np.minimum(dy, 1.0 - dy)
        dist2 = dx2 + (dy * dy)
        cell_ids[y0:y1] = np.argmin(dist2, axis=0)

    return cell_ids


# --- REGISTERED GENERATORS (All return uint8 label_map of shape (H, W)) ---

@register_generator("fractal")
def gen_fractal(width, height, num_colors, rng, beta=1.1, tileable=True, proportions=None):
    work = min(width, 1024)
    field = generate_1_over_f_field(work, beta=beta, rng=rng, periodic=tileable)
    labels = quantize_field(field, num_colors, proportions=proportions)
    return cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)


@register_generator("dualtex")
def gen_dualtex(width, height, num_colors, rng, beta=1.1, tileable=True, proportions=None):
    optel_grid = max(64, min(320, width // 16))
    macro = generate_1_over_f_field(optel_grid, beta=beta + 0.65, rng=rng, periodic=tileable)
    micro = generate_1_over_f_field(optel_grid, beta=max(0.4, beta - 0.35), rng=rng, periodic=tileable)
    labels = quantize_field((0.68 * macro) + (0.32 * micro), num_colors, proportions=proportions)
    return cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)


@register_generator("dazzle")
def gen_dazzle(width, height, num_colors, rng, beta=1.1, tileable=True, proportions=None):
    work = min(width, 512)
    num_regions = int(rng.integers(4, 8))
    seeds = rng.random((num_regions, 2), dtype=np.float32)
    regions = toroidal_voronoi_indices(work, work, seeds, tileable=tileable)

    u = np.linspace(0.0, 1.0, work, endpoint=False, dtype=np.float32)
    v = np.linspace(0.0, 1.0, work, endpoint=False, dtype=np.float32)
    U, V = np.meshgrid(u, v)

    freqs = np.array([-6, -5, -4, -3, -2, 2, 3, 4, 5, 6])
    labels = np.zeros((work, work), dtype=np.uint8)
    for r_idx in range(num_regions):
        kx = int(rng.choice(freqs))
        ky = int(rng.choice(freqs))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        wave = (np.sin(2.0 * np.pi * (kx * U + ky * V) + phase) + 1.0) * 0.5
        reg_lbl = np.clip(np.floor(wave * num_colors).astype(np.uint8), 0, num_colors - 1)
        mask = regions == r_idx
        labels[mask] = reg_lbl[mask]

    return cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)

@register_generator("digital")
def gen_digital(width, height, num_colors, rng, beta=1.1, tileable=True, proportions=None):
    """
    Classic MARPAT/CADPAT-style multi-field digital camouflage.
    Uses independent anisotropic 1/f fields per color + argmax competition
    so every color can border every other color without concentric rings.
    """
    grid = 72  # Coarse square pixel resolution (try 64-96)
    horiz_stretch = 1.5

    if proportions is None or len(proportions) != num_colors:
        defaults = {4: [0.32, 0.28, 0.24, 0.16], 3: [0.42, 0.34, 0.24], 2: [0.60, 0.40]}
        proportions = defaults.get(num_colors, [1.0 / num_colors] * num_colors)

    scale = grid if tileable else 1.0
    ky = np.fft.fftfreq(grid)[:, None] * scale
    kx = np.fft.rfftfreq(grid)[None, :] * scale * horiz_stretch
    freq = np.sqrt(kx**2 + ky**2).astype(np.float32)
    freq[0, 0] = 1.0

    # Steeper slope for cohesive macro-blotches
    amp_filter = np.power(freq, -(beta + 0.55))
    amp_filter[0, 0] = 0.0

    # Generate one independent field per color
    fields = np.empty((num_colors, grid, grid), dtype=np.float32)
    for c in range(num_colors):
        white = rng.normal(0.0, 1.0, (grid, grid)).astype(np.float32)
        f = np.fft.irfft2(np.fft.rfft2(white) * amp_filter, s=(grid, grid)).astype(np.float32)
        f = (f - f.mean()) / (f.std() + 1e-6)
        # Add subtle high-frequency pixel-level dither for stray 1x1 / 2x1 pixels
        f += rng.normal(0.0, 0.28, (grid, grid)).astype(np.float32)
        # Bias each layer by its target proportion
        fields[c] = f + (proportions[c] * 2.2)

    labels_grid = np.argmax(fields, axis=0).astype(np.uint8)
    return cv2.resize(labels_grid, (width, height), interpolation=cv2.INTER_NEAREST)

@register_generator("organic")
def gen_organic(width, height, num_colors, rng, beta=1.1, tileable=True, proportions=None):
    """Smooth woodland blotches with exact proportions and zero crowding."""
    low_w = max(4, width // 140)
    low_h = max(4, height // 140)
    coarse = rng.random((low_h, low_w), dtype=np.float32)
    detail = rng.random((low_h * 2, low_w * 2), dtype=np.float32)

    if tileable:
        f_coarse = resize_periodic(coarse, width, height, cv2.INTER_CUBIC)
        f_detail = resize_periodic(detail, width, height, cv2.INTER_CUBIC)
    else:
        f_coarse = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
        f_detail = cv2.resize(detail, (width, height), interpolation=cv2.INTER_CUBIC)

    field = (0.72 * f_coarse) + (0.28 * f_detail)
    return quantize_field(field, num_colors, proportions=proportions)


@register_generator("chunk")
def gen_chunk(width, height, num_colors, rng, beta=1.1, tileable=True, proportions=None):
    """M90-style splinter polygons using exact periodic Voronoi tessellation."""
    work = min(width, 1024)
    n_cells = 140
    seeds = rng.random((n_cells, 2), dtype=np.float32)
    cell_ids = toroidal_voronoi_indices(work, work, seeds, tileable=tileable)

    # Smooth guide field clusters neighboring Voronoi polygons into macro-splinters
    g_size = max(4, work // 128)
    guide_low = rng.random((g_size, g_size), dtype=np.float32)
    guide = resize_periodic(guide_low, work, work, cv2.INTER_CUBIC) if tileable else cv2.resize(guide_low, (work, work), interpolation=cv2.INTER_CUBIC)

    sx_px = np.clip((seeds[:, 0] * work).astype(np.int32), 0, work - 1)
    sy_px = np.clip((seeds[:, 1] * work).astype(np.int32), 0, work - 1)
    seed_vals = guide[sy_px, sx_px]
    seed_labels = quantize_field(seed_vals, num_colors, proportions=proportions)

    labels = seed_labels[cell_ids]
    return labels if work == width else cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)


@register_generator("tiger")
def gen_tiger(width, height, num_colors, rng, beta=1.1, tileable=True, proportions=None):
    """Anisotropic horizontal bands warped by a smooth periodic flow field."""
    small_w = max(2, width // 180)
    small_h = max(4, height // 40)
    base = rng.random((small_h, small_w), dtype=np.float32)

    flow_w = max(4, width // 96)
    fx_low = (rng.random((flow_w, flow_w), dtype=np.float32) * 2.0 - 1.0)
    fy_low = (rng.random((flow_w, flow_w), dtype=np.float32) * 2.0 - 1.0)
    amp = width * 0.045

    if tileable:
        up = resize_periodic(base, width, height, cv2.INTER_CUBIC)
        fx = resize_periodic(fx_low, width, height, cv2.INTER_CUBIC) * amp
        fy = resize_periodic(fy_low, width, height, cv2.INTER_CUBIC) * amp
        border = cv2.BORDER_WRAP
    else:
        up = cv2.resize(base, (width, height), interpolation=cv2.INTER_CUBIC)
        fx = cv2.resize(fx_low, (width, height), interpolation=cv2.INTER_CUBIC) * amp
        fy = cv2.resize(fy_low, (width, height), interpolation=cv2.INTER_CUBIC) * amp
        border = cv2.BORDER_REFLECT

    gx, gy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    warped = cv2.remap(up, gx + fx, gy + fy, interpolation=cv2.INTER_LINEAR, borderMode=border)
    return quantize_field(warped, num_colors, proportions=proportions)


@register_generator("klmk")
def gen_klmk(width, height, num_colors, rng, beta=1.1, tileable=True, proportions=None):
    """Soviet Berezka stair-step pattern via coarse periodic blur + nearest upscale."""
    block = max(4, width // 72)
    low_w, low_h = max(4, width // block), max(4, height // block)
    noise = rng.random((low_h, low_w), dtype=np.float32)

    if tileable:
        blurred = gaussian_blur_periodic(noise, ksize=(9, 9), sigma=2.0)
    else:
        blurred = cv2.GaussianBlur(noise, (9, 9), 2.0)

    labels_low = quantize_field(blurred, num_colors, proportions=proportions)
    return cv2.resize(labels_low, (width, height), interpolation=cv2.INTER_NEAREST)


@register_generator("jagged")
def gen_jagged(width, height, num_colors, rng, beta=1.1, tileable=True, proportions=None):
    """Angular splinter polygons stamped toroidally across layers."""
    labels = np.zeros((height, width), dtype=np.uint8)
    offsets = [(dx * width, dy * height) for dx in (-1, 0, 1) for dy in (-1, 0, 1)] if tileable else [(0, 0)]
    layers = max(1, num_colors - 1)

    for i in range(1, num_colors):
        prog = i / float(layers)
        count = max(30, int(110 - prog * 50))
        s_min = max(12.0, width * (0.04 - prog * 0.015))
        s_max = max(s_min + 10.0, width * (0.12 - prog * 0.04))

        for _ in range(count):
            cx = int(rng.integers(0, width))
            cy = int(rng.integers(0, height))
            n_pts = int(rng.integers(3, 5))
            angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, n_pts))
            radii = rng.uniform(s_min, s_max, n_pts)
            xs = cx + radii * np.cos(angles) * rng.uniform(0.65, 1.35, n_pts)
            ys = cy + radii * np.sin(angles) * rng.uniform(0.65, 1.35, n_pts)
            pts = np.stack([xs, ys], axis=1).astype(np.int32).reshape((-1, 1, 2))
            for ox, oy in offsets:
                cv2.fillPoly(labels, [pts + [ox, oy]], int(i))

    return labels


@register_generator("brush")
def gen_brush(width, height, num_colors, rng, beta=1.1, tileable=True, proportions=None):
    """Rhodesian-inspired sweeping quadratic Bezier brushstrokes."""
    labels = np.zeros((height, width), dtype=np.uint8)
    offsets = [(dx * width, dy * height) for dx in (-1, 0, 1) for dy in (-1, 0, 1)] if tileable else [(0, 0)]
    layers = max(1, num_colors - 1)
    t_vals = np.linspace(0.0, 1.0, 20)

    for i in range(1, num_colors):
        prog = i / float(layers)
        count = max(16, int(55 - prog * 28))
        l_min = max(25.0, width * (0.20 - prog * 0.06))
        l_max = max(l_min + 20.0, width * (0.50 - prog * 0.14))

        for _ in range(count):
            cx, cy = float(rng.integers(0, width)), float(rng.integers(0, height))
            ang = np.deg2rad(float(rng.integers(20, 70)))
            length = float(rng.uniform(l_min, l_max))
            max_w = float(rng.uniform(length * 0.07, length * 0.16))

            dx, dy = np.cos(ang) * (length * 0.5), np.sin(ang) * (length * 0.5)
            p0, p2 = np.array([cx - dx, cy - dy]), np.array([cx + dx, cy + dy])
            bend = float(rng.uniform(length * 0.12, length * 0.28)) * (1.0 if rng.random() > 0.5 else -1.0)
            p1 = ((p0 + p2) * 0.5) + np.array([-np.sin(ang), np.cos(ang)]) * bend

            spine = [((1 - t) ** 2 * p0) + (2 * (1 - t) * t * p1) + (t**2 * p2) for t in t_vals]
            left_pts, right_pts = [], []
            for idx in range(len(spine) - 1):
                seg = spine[idx + 1] - spine[idx]
                seg_len = float(np.hypot(seg[0], seg[1]))
                if seg_len < 1e-5:
                    continue
                nx, ny = -seg[1] / seg_len, seg[0] / seg_len
                t_prog = idx / float(len(spine) - 1)
                base_w = max_w * max(0.15, 1.0 - (2.0 * t_prog - 1.0) ** 2)
                jit = max(1.0, base_w * 0.25)
                wl = max(2.0, base_w + float(rng.uniform(-jit, jit)))
                wr = max(2.0, base_w + float(rng.uniform(-jit, jit)))
                left_pts.append([int(spine[idx][0] + nx * wl), int(spine[idx][1] + ny * wl)])
                right_pts.append([int(spine[idx][0] - nx * wr), int(spine[idx][1] - ny * wr)])

            if len(left_pts) < 2:
                continue
            poly = np.array(left_pts + right_pts[::-1], dtype=np.int32).reshape((-1, 1, 2))
            for ox, oy in offsets:
                cv2.fillPoly(labels, [poly + [ox, oy]], int(i))

    return labels
