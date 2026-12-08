import cv2
import numpy as np

from .generators import gaussian_blur_periodic, resize_periodic


def apply_digital_modulation_lab(lab_img, rng, density=12.0, scale=32, tileable=True):
    """Applies luminance texture noise directly in CIE Lab L* space."""
    h, w = lab_img.shape[:2]
    sh, sw = max(2, h // max(1, scale)), max(2, w // max(1, scale))
    noise = rng.uniform(-density, density, (sh, sw)).astype(np.float32)
    noise_up = resize_periodic(noise, w, h, cv2.INTER_NEAREST) if tileable else cv2.resize(noise, (w, h), interpolation=cv2.INTER_NEAREST)
    out = lab_img.copy()
    out[:, :, 0] = np.clip(out[:, :, 0] + noise_up, 0.0, 255.0)
    return out


def apply_edge_enhancement_lab(lab_img, label_map, edge_width=30, edge_offset=38.0, tileable=True):
    """
    Sharman & Lovell (2019) Edge-Enhanced Disruptive Colouration in native CIE Lab L* space.
    Uses minimal BORDER_WRAP padding instead of full 3x3 tiling.
    """
    pad = max(edge_width + 4, 8)
    border_mode = cv2.BORDER_WRAP if tileable else cv2.BORDER_REPLICATE
    lbl_pad = cv2.copyMakeBorder(label_map, pad, pad, pad, pad, border_mode)

    is_edge = (
        (lbl_pad != np.roll(lbl_pad, 1, axis=0))
        | (lbl_pad != np.roll(lbl_pad, -1, axis=0))
        | (lbl_pad != np.roll(lbl_pad, 1, axis=1))
        | (lbl_pad != np.roll(lbl_pad, -1, axis=1))
    )
    dist = cv2.distanceTransform((~is_edge).astype(np.uint8), cv2.DIST_L2, 5)[pad:-pad, pad:-pad]
    ramp = np.clip(1.0 - (dist / float(max(1, edge_width))), 0.0, 1.0)

    L = lab_img[:, :, 0]
    sigma = max(1.0, edge_width * 1.25)
    L_local = gaussian_blur_periodic(L, sigma=sigma) if tileable else cv2.GaussianBlur(L, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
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


def add_rain_streaks_bgr(img_bgr, color_bgr, rng, length_min=20, length_max=300):
    h, w = img_bgr.shape[:2]
    count = int(rng.integers(100, 400))
    for _ in range(count):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        length = int(rng.integers(length_min, length_max))
        thickness = int(rng.integers(3, 24))
        cv2.line(img_bgr, (x, y), (x + length, y + length), color_bgr, thickness=thickness)
    return img_bgr


def apply_occlusion_grid_bgr(img_bgr, color_bgr, grid_size):
    h, w = img_bgr.shape[:2]
    thickness = max(2, w // 720)
    for x in range(0, w + 1, grid_size):
        cv2.line(img_bgr, (x, 0), (x, h), color_bgr, thickness)
    for y in range(0, h + 1, grid_size):
        cv2.line(img_bgr, (0, y), (w, y), color_bgr, thickness)
    return img_bgr
