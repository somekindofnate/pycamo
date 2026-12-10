import cv2
import numpy as np

from .engines import gaussian_blur_periodic


def apply_fabric_grain_lab(lab_img, rng, strength=7.0, tileable=True):
    """Adds subtle micro-grain and fine twill-weave luminance texture in CIE Lab L* space."""
    h, w = lab_img.shape[:2]
    fine = rng.normal(0.0, strength * 0.55, (h, w)).astype(np.float32)

    # Subtle periodic twill diagonal weave
    y = np.arange(h, dtype=np.int32)[:, None]
    x = np.arange(w, dtype=np.int32)[None, :]
    weave = np.where(((x + y) % 4) < 2, strength * 0.25, -strength * 0.25).astype(np.float32)

    out = lab_img.copy()
    out[:, :, 0] = np.clip(out[:, :, 0] + fine + weave, 0.0, 255.0)
    return out


def apply_wet_fabric_lab(lab_img, darkening=0.22):
    """
    Simulates wet-fabric CIE L* darkening (~17-28% drop, US Patent 6,805,957 B1)
    directly in perceptual Lab lightness space.
    """
    out = lab_img.copy()
    out[:, :, 0] = np.clip(out[:, :, 0] * (1.0 - float(darkening)), 0.0, 255.0)
    return out


def apply_edge_enhancement_lab(lab_img, label_map, edge_width=30, edge_offset=38.0, tileable=True):
    """
    Sharman & Lovell (2019) Edge-Enhanced Disruptive Colouration in native CIE Lab L* space.
    Uses minimal BORDER_WRAP padding instead of full 3x3 tiling.
    """
    edge_px = max(2, int(round(edge_width)))
    pad = max(edge_px + 4, 8)
    border_mode = cv2.BORDER_WRAP if tileable else cv2.BORDER_REPLICATE
    lbl_pad = cv2.copyMakeBorder(label_map, pad, pad, pad, pad, border_mode)

    is_edge = (
        (lbl_pad != np.roll(lbl_pad, 1, axis=0))
        | (lbl_pad != np.roll(lbl_pad, -1, axis=0))
        | (lbl_pad != np.roll(lbl_pad, 1, axis=1))
        | (lbl_pad != np.roll(lbl_pad, -1, axis=1))
    )
    dist = cv2.distanceTransform((~is_edge).astype(np.uint8), cv2.DIST_L2, 5)[pad:-pad, pad:-pad]
    ramp = np.clip(1.0 - (dist / float(edge_px)), 0.0, 1.0)

    L = lab_img[:, :, 0]
    sigma = max(1.0, edge_px * 1.25)
    L_local = (
        gaussian_blur_periodic(L, sigma=sigma)
        if tileable
        else cv2.GaussianBlur(L, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    )
    direction = np.sign(L - L_local)

    out = lab_img.copy()
    out[:, :, 0] = np.clip(L + (direction * edge_offset * ramp), 0.0, 255.0)
    return out


def apply_outline_lab(lab_img, label_map, thickness=6, tileable=True):
    """Draws clean, seam-free dark outlines around label boundaries in Lab space."""
    if thickness <= 0:
        return lab_img
    pad = thickness + 2
    border_mode = cv2.BORDER_WRAP if tileable else cv2.BORDER_REPLICATE
    lbl_pad = cv2.copyMakeBorder(label_map, pad, pad, pad, pad, border_mode)

    edges = (
        (lbl_pad != np.roll(lbl_pad, 1, axis=0))
        | (lbl_pad != np.roll(lbl_pad, -1, axis=0))
        | (lbl_pad != np.roll(lbl_pad, 1, axis=1))
        | (lbl_pad != np.roll(lbl_pad, -1, axis=1))
    ).astype(np.uint8) * 255

    k_size = 2 * thickness + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    thick_edges = cv2.dilate(edges, kernel, iterations=1)[pad:-pad, pad:-pad]

    out = lab_img.copy()
    out[thick_edges > 0] = (0.0, 128.0, 128.0)  # Pure black in OpenCV Lab
    return out


def apply_countershading_lab(lab_img, mode="none", strength=34.0):
    """Cuthill et al. (2016) illumination-dependent dorsoventral countershading."""
    if mode == "none":
        return lab_img
    h = lab_img.shape[0]
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    profile = np.tanh((y_norm - 0.5) * 10.0) if mode == "sunny" else -np.cos(y_norm * np.pi)

    out = lab_img.copy()
    out[:, :, 0] = np.clip(out[:, :, 0] + (profile * strength), 0.0, 255.0)
    return out


def add_rain_streaks_bgr(img_bgr, color_bgr, rng, tileable=True):
    """Seam-free tile-space diagonal rain streaks."""
    h, w = img_bgr.shape[:2]
    offsets = [(dx * w, dy * h) for dx in (-1, 0, 1) for dy in (-1, 0, 1)] if tileable else [(0, 0)]
    count = int(rng.integers(80, 180))
    len_min, len_max = max(12, int(w * 0.02)), max(32, int(w * 0.14))
    thick_max = max(2, int(w / 140))

    for _ in range(count):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        length = int(rng.integers(len_min, len_max))
        thickness = int(rng.integers(1, thick_max + 1))
        for ox, oy in offsets:
            cv2.line(img_bgr, (x + ox, y + oy), (x + length + ox, y + length + oy), color_bgr, thickness=thickness)
    return img_bgr


def apply_occlusion_grid_bgr(img_bgr, color_bgr, cells=16):
    """Seam-free tile-space occlusion grid dividing the tile evenly."""
    h, w = img_bgr.shape[:2]
    thickness = max(2, w // 480)
    step_x = w / float(cells)
    step_y = h / float(cells)
    for i in range(cells):
        x = int(round(i * step_x))
        y = int(round(i * step_y))
        cv2.line(img_bgr, (x, 0), (x, h - 1), color_bgr, thickness)
        cv2.line(img_bgr, (0, y), (w - 1, y), color_bgr, thickness)
    return img_bgr