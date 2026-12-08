import cv2
import numpy as np


def box_count_fractal_and_lacunarity(binary_mask):
    """Computes Box-Counting Fractal Dimension (D_B) and mean Lacunarity (Ramli et al., 2012)."""
    h, w = binary_mask.shape
    scales = [4, 8, 16, 32, 64, 128]
    log_inv_eps, log_n, lacunarities = [], [], []

    for eps in scales:
        gh, gw = h // eps, w // eps
        if gh < 2 or gw < 2:
            continue
        cropped = binary_mask[: gh * eps, : gw * eps]
        counts = cropped.reshape(gh, eps, gw, eps).sum(axis=(1, 3))

        n_boxes = np.count_nonzero(counts)
        if n_boxes > 0:
            log_inv_eps.append(np.log(1.0 / eps))
            log_n.append(np.log(n_boxes))

        mu = counts.mean()
        if mu > 0:
            lacunarities.append((counts.std() / mu) ** 2)

    d_b = float(np.polyfit(log_inv_eps, log_n, 1)[0]) if len(log_n) >= 2 else 0.0
    mean_lac = float(np.mean(lacunarities)) if lacunarities else 0.0
    return d_b, mean_lac


def measure_spectral_slope(gray_img):
    """Estimates 1/f^beta spatial amplitude slope via radially averaged 2D FFT (Billock et al., 2008)."""
    h, w = gray_img.shape
    img = gray_img.astype(np.float32) - float(gray_img.mean())
    window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    amp = np.abs(np.fft.fftshift(np.fft.fft2(img * window)))

    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.hypot(x - cx, y - cy).astype(np.int32)

    max_r = min(cx, cy) // 2
    if max_r <= 8:
        return 1.1
    radial_sum = np.bincount(r.ravel(), weights=amp.ravel())
    radial_cnt = np.bincount(r.ravel())
    radial_amp = radial_sum[:max_r] / np.maximum(1, radial_cnt[:max_r])

    freqs = np.arange(4, max_r)
    vals = radial_amp[4:max_r]
    valid = vals > 0
    if np.count_nonzero(valid) < 5:
        return 1.1
    slope = np.polyfit(np.log(freqs[valid]), np.log(vals[valid]), 1)[0]
    return float(-slope)


def compute_fts_saliency(img_bgr):
    """Achanta Frequency-Tuned Saliency (FTS) in CIE Lab space (Toet & Hogervorst, 2013)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] *= 100.0 / 255.0
    lab[:, :, 1] -= 128.0
    lab[:, :, 2] -= 128.0

    mean_vec = lab.mean(axis=(0, 1), keepdims=True)
    blurred = cv2.GaussianBlur(lab, (5, 5), 0)
    saliency = np.linalg.norm(mean_vec - blurred, axis=2)
    return float(saliency.mean()), float(saliency.max()), float(lab[:, :, 0].mean())


def evaluate_pattern(img_bgr, label_map, color_list):
    """Returns a structured dictionary of quantitative camouflage metrics."""
    eval_size = 512
    img_small = cv2.resize(img_bgr, (eval_size, eval_size), interpolation=cv2.INTER_AREA)
    lbl_small = cv2.resize(label_map, (eval_size, eval_size), interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)

    beta_est = measure_spectral_slope(gray)
    fts_mean, fts_max, mean_l = compute_fts_saliency(img_small)

    total_px = float(eval_size * eval_size)
    per_color = []
    for idx, hex_col in enumerate(color_list):
        mask = lbl_small == idx
        pct = (np.count_nonzero(mask) / total_px) * 100.0
        d_b, lac = box_count_fractal_and_lacunarity(mask)
        per_color.append({
            "color": hex_col,
            "coverage_pct": round(pct, 1),
            "D_B": round(d_b, 2),
            "lacunarity": round(lac, 2),
        })

    return {
        "beta": round(beta_est, 2),
        "fts_mean": round(fts_mean, 2),
        "fts_max": round(fts_max, 2),
        "mean_L": round(mean_l, 1),
        "per_color": per_color,
    }


def format_report(metrics):
    lines = [
        "--- Quantitative Camouflage Report ---",
        f"  Spectral Slope (beta):  {metrics['beta']:.2f}  (Natural avg ~1.08-1.10; |d_beta| < 0.2 avoids pop-out)",
        f"  FTS Saliency (CIE Lab): Mean={metrics['fts_mean']:.2f}, Max={metrics['fts_max']:.2f}  (Lower = less conspicuous)",
        f"  Mean CIE Lightness L*:  {metrics['mean_L']:.1f} / 100",
        "  Per-Color Spatial Stats (Ramli et al., 2012):",
    ]
    for i, c in enumerate(metrics["per_color"]):
        lines.append(
            f"    [{i}] {c['color']:<8} | Coverage: {c['coverage_pct']:5.1f}% | "
            f"D_B: {c['D_B']:.2f} | Lacunarity: {c['lacunarity']:.2f}"
        )
    lines.append("--------------------------------------")
    return "\n".join(lines)
