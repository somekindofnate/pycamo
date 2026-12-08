import cv2
import json
import numpy as np
import os

from .metrics import measure_spectral_slope

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# 4-color MARPAT/Dual-Tex palettes are ordered:
# [Primary Mid (47%), Secondary Dark-Mid (30%), Accent/Dark (18%), Highlight/Base (5%)]
PALETTES = {
    "piedmont":        ["#1C1C1C", "#263E31", "#8D9967"],
    "clay":            ["#1C1C1C", "#6A3B28", "#4A5D44", "#8C7B65"],
    "concrete":        ["#59595B", "#353932", "#8E918F"],
    "winterlock":      ["#bbbfc0", "#6d7961", "#871c26", "#4a512f"],
    "bergen":          ["#8e6c35", "#55442b", "#655832", "#848d4a", "#71743f"],
    "klmk":            ["#47503a", "#b2b8b5"],
    "alpenflage":      ["#C8C3B2", "#A27753", "#4C5F3E", "#883428", "#23201D"],
    "maritime":        ["#BACDD8", "#6A8BA4", "#374C60", "#18232E"],
    "savanna":         ["#80775A", "#485C2C", "#383020"],
    "martian":         ["#2A1412", "#752E21", "#BD5635", "#D98D63"],
    "nightshade":      ["#4F573E", "#1F2416"],
    "vice":            ["#1D1135", "#0C92A5", "#FF007F", "#FFD500"],
    "marpat_woodland": ["#5B4E3C", "#393E34", "#262628", "#756C55"],
    "marpat_desert":   ["#9A8E7A", "#8C7C6B", "#726553", "#5C4C38"],
    "marpat_urban":    ["#96918B", "#6C6966", "#5B4E3C", "#262628"],
    "blm_corona":      ["#5C5E42", "#1C1C1C", "#A1907E"],
}


def hex_to_bgr(hex_code):
    h = hex_code.strip().lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (4, 2, 0))


def bgr_to_hex(bgr):
    return f"#{int(bgr[2]):02X}{int(bgr[1]):02X}{int(bgr[0]):02X}"


def hex_list_to_lab_array(hex_colors):
    """Converts a list of hex colors into an (N, 3) float32 OpenCV CIE Lab array."""
    bgr = np.array([hex_to_bgr(c) for c in hex_colors], dtype=np.uint8).reshape(1, -1, 3)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0].astype(np.float32)


def extract_palette_from_image(img_path, k=4):
    """Extracts k CIE Lab dominant colors, area proportions, and empirical 1/f^beta slope."""
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None

    h, w = img_bgr.shape[:2]
    max_dim = 256
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        small = cv2.resize(img_bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = img_bgr

    sq = min(small.shape[0], small.shape[1])
    y0, x0 = (small.shape[0] - sq) // 2, (small.shape[1] - sq) // 2
    gray_sq = cv2.cvtColor(small[y0 : y0 + sq, x0 : x0 + sq], cv2.COLOR_BGR2GRAY)
    beta_est = measure_spectral_slope(gray_sq)

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    pixels = lab.reshape(-1, 3).astype(np.float32)

    k = max(2, min(k, len(pixels)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 6, cv2.KMEANS_PP_CENTERS)

    counts = np.bincount(labels.ravel(), minlength=k).astype(np.float64)
    order = np.argsort(counts)[::-1]

    centers_u8 = np.clip(np.round(centers[order]), 0, 255).astype(np.uint8).reshape(1, -1, 3)
    bgr_centers = cv2.cvtColor(centers_u8, cv2.COLOR_LAB2BGR)[0]

    return {
        "colors": [bgr_to_hex(bgr) for bgr in bgr_centers],
        "proportions": (counts[order] / counts.sum()).tolist(),
        "beta": round(float(np.clip(beta_est, 0.6, 1.8)), 2),
        "source": os.path.basename(img_path),
    }


def load_example_palettes(examples_dir, k=4, output_dir="output"):
    """Scans examples_dir and saves extracted CIE Lab palettes to output/extracted_palettes.json."""
    if not os.path.isdir(examples_dir):
        os.makedirs(examples_dir, exist_ok=True)
        print(f"Created '{examples_dir}/'. Add reference photos (.jpg/.png) and re-run.")
        return {}

    files = sorted(
        f for f in os.listdir(examples_dir)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS and not f.startswith(".")
    )
    if not files:
        print(f"No supported images found in '{examples_dir}/'.")
        return {}

    extracted = {}
    print(f"\nExtracting {k}-color CIE Lab palettes from '{examples_dir}/':")
    for fname in files:
        info = extract_palette_from_image(os.path.join(examples_dir, fname), k=k)
        if info is None:
            continue
        key = f"ex_{os.path.splitext(fname)[0].replace(' ', '_')}"
        extracted[key] = info
        pct_str = ", ".join(f"{c} ({p * 100:.0f}%)" for c, p in zip(info["colors"], info["proportions"]))
        print(f"  {key:<24} | beta={info['beta']:.2f} | {pct_str}")

    os.makedirs(output_dir, exist_ok=True)
    out_json = os.path.join(output_dir, "extracted_palettes.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(extracted, f, indent=2)
    print(f"Saved extracted palettes to {out_json}\n")
    return extracted
