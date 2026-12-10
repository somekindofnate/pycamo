from dataclasses import dataclass
import json
import os
from typing import Dict, List, Optional

import cv2
import numpy as np

from .metrics import measure_spectral_slope

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class PaletteSpec:
    colors: List[str]
    era: str                                  # ww1 | ww2 | cold_war | modern | custom
    country: str
    years: str
    status: str = "fielded"                   # fielded | prototype | custom
    default_type: str = "fractal"
    proportions: Optional[List[float]] = None


PALETTE_CATALOG: Dict[str, PaletteSpec] = {
    # =========================================================================
    # WWI & INTERWAR (1914–1938)
    # =========================================================================
    "dazzle_ww1": PaletteSpec(
        colors=["#E8E6DF", "#1C1E21", "#4A647A", "#8B9AA4"],
        era="ww1", country="UK / USA", years="1917-1918",
        default_type="dazzle",
    ),
    "lozenge_5col": PaletteSpec(
        colors=["#6E7F6B", "#7A6A7C", "#9C8F59", "#4C5E6B", "#5C4D46"],
        era="ww1", country="German Empire", years="1916-1918",
        default_type="chunk",  # upgrade to "lozenge" if added
    ),
    "buntfarben_1918": PaletteSpec(
        colors=["#5B6947", "#8A6F43", "#7A4C36", "#1D1E1B"],
        era="ww1", country="German Empire", years="1918-1930s",
        default_type="chunk",
    ),
    "telo_mimetico": PaletteSpec(
        colors=["#7B7F5C", "#5E4332", "#A49E7B"],
        era="ww1", country="Italy", years="1929-1990s",
        default_type="organic",
    ),
    "splittertarn_31": PaletteSpec(
        colors=["#9A9579", "#5C4834", "#4A593E"],
        era="ww1", country="Germany", years="1931-1945",
        default_type="chunk",  # upgrade to "splinter" if added
    ),
    "amoeba_m38": PaletteSpec(
        colors=["#7E8458", "#5A3E2B"],
        era="ww1", country="Soviet Union", years="1938-1940s",
        default_type="organic",
    ),

    # =========================================================================
    # WORLD WAR II (1939–1945)
    # =========================================================================
    "caunter_desert": PaletteSpec(
        colors=["#C8B794", "#8E9285", "#4D5756"],
        era="ww2", country="United Kingdom", years="1940-1941",
        default_type="dazzle",
    ),
    "denison": PaletteSpec(
        colors=["#A29674", "#4B5D3E", "#5C3D28"],
        era="ww2", country="United Kingdom", years="1941-1980",
        default_type="brush",
    ),
    "frogskin_jungle": PaletteSpec(
        colors=["#7B8258", "#4D5E3C", "#6B4E34", "#9E946C", "#2C2E24"],
        era="ww2", country="United States", years="1942-1960s",
        default_type="flecktarn",
    ),
    "frogskin_beach": PaletteSpec(
        colors=["#C6B28B", "#8F6A48", "#5E422C"],
        era="ww2", country="United States", years="1942-1960s",
        default_type="flecktarn",
    ),
    "sumpftarn_43": PaletteSpec(
        colors=["#8E8B6C", "#4B593E", "#6B4B35"],
        era="ww2", country="Germany", years="1943-1945",
        default_type="multicam",
    ),
    "erbsenmuster_44": PaletteSpec(
        colors=["#7E6C52", "#4B593B", "#9A9C72", "#5C3F2D", "#24221E"],
        era="ww2", country="Germany", years="1944-1945",
        default_type="flecktarn",
    ),
    "leibermuster_45": PaletteSpec(
        colors=["#8E8B66", "#4D6440", "#7D4834", "#C2B88F", "#1B1B19"],
        era="ww2", country="Germany", years="1945",
        default_type="organic",
    ),

    # =========================================================================
    # COLD WAR (1946–1990)
    # =========================================================================
    "french_lizard": PaletteSpec(
        colors=["#8F8C68", "#4C5C3B", "#5B3E2B"],
        era="cold_war", country="France", years="1951-1970s",
        default_type="brush",  # upgrade to "lizard" if added
    ),
    "belgian_jigsaw": PaletteSpec(
        colors=["#8C8966", "#485E3B", "#6B3E2A", "#22211E"],
        era="cold_war", country="Belgium", years="1956-2022",
        default_type="organic",  # upgrade to "jigsaw" if added
    ),
    "alpenflage": PaletteSpec(
        colors=["#A27753", "#4C5F3E", "#883428", "#23201D", "#C8C3B2"],
        era="cold_war", country="Switzerland", years="1957-1990s",
        default_type="flecktarn",
    ),
    "strichtarn": PaletteSpec(
        colors=["#6E6548", "#4A3C28"],
        era="cold_war", country="East Germany", years="1965-1990",
        default_type="strichtarn",
    ),
    "dpm": PaletteSpec(
        colors=["#7E7551", "#485A3B", "#5C402B", "#1B1B19"],
        era="cold_war", country="United Kingdom", years="1966-2010s",
        default_type="dpm",
    ),
    "erdl_lowland": PaletteSpec(
        colors=["#6E7E52", "#47593A", "#5E432D", "#232320"],
        era="cold_war", country="United States", years="1967-1988",
        default_type="leaf",
    ),
    "erdl_highland": PaletteSpec(
        colors=["#8E7F5E", "#5E432D", "#47593A", "#232320"],
        era="cold_war", country="United States", years="1968-1988",
        default_type="leaf",
    ),
    "klmk": PaletteSpec(
        colors=["#47503A", "#B2B8B5"],
        era="cold_war", country="Soviet Union", years="1968-present",
        default_type="klmk",
    ),
    "rhodesian_brush": PaletteSpec(
        colors=["#A89B75", "#4D5F3D", "#5E422C"],
        era="cold_war", country="Rhodesia", years="1965-1980",
        default_type="brush",
    ),
    "merdc_winter": PaletteSpec(
        colors=["#4A543E", "#5E4D3B", "#8D8468", "#242422"],
        era="cold_war", country="United States", years="1974-1980s",
        default_type="organic",
        proportions=[0.45, 0.45, 0.05, 0.05],
    ),
    "nato_3col": PaletteSpec(
        colors=["#4B553E", "#5C4332", "#1F201E"],
        era="cold_war", country="NATO", years="1980s-present",
        default_type="organic",
    ),
    "berlin_urban": PaletteSpec(
        colors=["#9A9D9E", "#6B6D6E", "#4A433E", "#C8C6BF"],
        era="cold_war", country="United Kingdom", years="1980s",
        default_type="dazzle",  # upgrade to "tblock" if added
    ),
    "m81_woodland": PaletteSpec(
        colors=["#5E7147", "#6B4E31", "#C4B59B", "#2B2A29"],
        era="cold_war", country="United States", years="1981-2000s",
        default_type="organic",
        proportions=[0.35, 0.30, 0.20, 0.15],
    ),
    "dbdu": PaletteSpec(
        colors=["#C9B796", "#A88D68", "#7B5D41", "#646347", "#1E1D1B", "#E6DFCE"],
        era="cold_war", country="United States", years="1981-1991",
        default_type="dbdu",
    ),
    "ttsko_butan": PaletteSpec(
        colors=["#7B8256", "#4A593C", "#5E4430"],
        era="cold_war", country="Soviet Union", years="1984-1990s",
        default_type="organic",
    ),
    "danish_m84": PaletteSpec(
        colors=["#6E7A50", "#3E4A30", "#1E1F1C"],
        era="cold_war", country="Denmark", years="1984-2018",
        default_type="flecktarn",
    ),
    "auscam_dpcu": PaletteSpec(
        colors=["#9E9876", "#4D5E3C", "#6E4D36", "#7E825E", "#2C2824"],
        era="cold_war", country="Australia", years="1986-2017",
        default_type="flecktarn",
    ),
    "flecktarn": PaletteSpec(
        colors=["#4A5335", "#2D3526", "#6E583B", "#8A8D63", "#1B1C19"],
        era="cold_war", country="Germany", years="1990-present",
        default_type="flecktarn",
    ),
    "m90_sweden": PaletteSpec(
        colors=["#4E5D40", "#737E54", "#333D2E", "#8A7B5C"],
        era="cold_war", country="Sweden", years="1990-present",
        default_type="chunk",
    ),
    "daguet_desert": PaletteSpec(
        colors=["#C8B594", "#8D6A4E", "#6B5D4A"],
        era="cold_war", country="France", years="1990-present",
        default_type="organic",
    ),
    "cce_france": PaletteSpec(
        colors=["#8E8464", "#4A5A3E", "#5E402C", "#1E1F1D"],
        era="cold_war", country="France", years="1994-present",
        default_type="organic",
    ),

    # =========================================================================
    # MODERN DIGITAL, FRACTAL & MULTI-TERRAIN (1991–2026)
    # =========================================================================
    "dnc": PaletteSpec(
        colors=["#495E45", "#253324"],
        era="modern", country="United States", years="1991",
        default_type="dnc",
    ),
    "jietai_dots": PaletteSpec(
        colors=["#7B7D59", "#465238", "#634B36", "#22231F"],
        era="modern", country="Japan", years="1991-present",
        default_type="flecktarn",
    ),
    "wz93_pantera": PaletteSpec(
        colors=["#7B7C5E", "#4A563C", "#5E4332", "#1F201D"],
        era="modern", country="Poland", years="1993-present",
        default_type="organic",
    ),
    "cadpat_tw": PaletteSpec(
        colors=["#525D3A", "#819359", "#847B5B", "#35392C"],
        era="modern", country="Canada", years="1997-present",
        default_type="digital",
    ),
    "cadpat_mt": PaletteSpec(
        colors=["#8B8064", "#5C6142", "#6E5840", "#B5A88A", "#3A372E"],
        era="modern", country="Canada", years="2024-present",
        default_type="digital",
    ),
    "marpat_woodland": PaletteSpec(
        colors=["#5B4E3C", "#393E34", "#262628", "#756C55"],
        era="modern", country="United States", years="2001-present",
        default_type="dualtex",
        proportions=[0.47, 0.30, 0.18, 0.05],
    ),
    "marpat_desert": PaletteSpec(
        colors=["#9A8E7A", "#8C7C6B", "#726553", "#5C4C38"],
        era="modern", country="United States", years="2001-present",
        default_type="dualtex",
        proportions=[0.47, 0.30, 0.18, 0.05],
    ),
    "marpat_urban": PaletteSpec(
        colors=["#96918B", "#6C6966", "#5B4E3C", "#262628"],
        era="modern", country="United States", years="2000-2002",
        status="prototype",
        default_type="dualtex",
        proportions=[0.47, 0.30, 0.18, 0.05],
    ),
    "ucp_2005": PaletteSpec(
        colors=["#848584", "#686B69", "#A8A08E"],
        era="modern", country="United States", years="2005-2019",
        default_type="digital",
    ),
    "m05_finland": PaletteSpec(
        colors=["#4D5E3C", "#7A8956", "#5E4A36", "#1C1D1A"],
        era="modern", country="Finland", years="2007-present",
        default_type="flecktarn",
    ),
    "multicam": PaletteSpec(
        colors=["#8C7D50", "#85755C", "#967860", "#5A613F", "#6F573F", "#B8A78B", "#48352F"],
        era="modern", country="United States", years="2008-present",
        default_type="multicam",
    ),
    "mtp_uk": PaletteSpec(
        colors=["#968B6B", "#6B704D", "#7A6348", "#4A5238", "#C2B696", "#42362C"],
        era="modern", country="United Kingdom", years="2010-present",
        default_type="multicam",
    ),
    "emr_ratnik": PaletteSpec(
        colors=["#4A583E", "#697754", "#5A4E3C", "#242A22"],
        era="modern", country="Russia", years="2011-present",
        default_type="type21",
    ),
    "kryptek_highlander": PaletteSpec(
        colors=["#8F8367", "#5E5440", "#3A3428", "#B5AA8E"],
        era="modern", country="United States", years="2011-present",
        default_type="kryptek",
    ),
    "mm14_ukraine": PaletteSpec(
        colors=["#9E9982", "#7C7D68", "#5E5E4E", "#48443A", "#C4BFA8"],
        era="modern", country="Ukraine", years="2014-present",
        default_type="digital",
    ),
    "blm_corona": PaletteSpec(
        colors=["#5C5E42", "#1C1C1C", "#A1907E"],
        era="modern", country="United States (BLM)", years="2015-present",
        default_type="fractal",
    ),
    "ocp_scorpion": PaletteSpec(
        colors=["#8E8464", "#666C4B", "#786248", "#4E543B", "#B8AC8E", "#44382C"],
        era="modern", country="United States", years="2015-present",
        default_type="multicam",
    ),
    "multitarn_de": PaletteSpec(
        colors=["#8A8468", "#5B6144", "#6E5A42", "#3E4232", "#B5AE92", "#2C2A24"],
        era="modern", country="Germany", years="2015-present",
        default_type="flecktarn",
    ),
    "type21_woodland": PaletteSpec(
        colors=["#545C42", "#3B4230", "#6B5B45", "#232620", "#9E977C"],
        era="modern", country="China", years="2021-present",
        default_type="type21",
    ),
    "type21_desert": PaletteSpec(
        colors=["#B8A88A", "#968366", "#736148", "#4A3F32", "#D9CEB4"],
        era="modern", country="China", years="2021-present",
        default_type="type21",
    ),
    "nfp_green": PaletteSpec(
        colors=["#556242", "#3E4A32", "#7D765A", "#252922"],
        era="modern", country="Netherlands", years="2021-present",
        default_type="fractal",
    ),
    "bme_france": PaletteSpec(
        colors=["#7A6852", "#586244", "#9E9276", "#4B4236", "#B8AE94", "#2E2C27"],
        era="modern", country="France", years="2022-present",
        default_type="multicam",
    ),

    # =========================================================================
    # UNADOPTED PROTOTYPES & TRIAL CONTENDERS
    # =========================================================================
    "afrikakorps_splinter": PaletteSpec(
        colors=["#B8A074", "#8A6F46", "#5E432C"],
        era="ww2", country="Germany", years="1941-1943",
        status="prototype", default_type="chunk",
    ),
    "soviet_pustinoi": PaletteSpec(
        colors=["#C2AE84", "#8F6A4A", "#646E4A", "#5A4030"],
        era="cold_war", country="Soviet Union", years="1970s",
        status="prototype", default_type="klmk",
    ),
    "dpm_desert_4col": PaletteSpec(
        colors=["#C8B592", "#9A7A58", "#6E523C", "#7E7858"],
        era="cold_war", country="United Kingdom", years="1981",
        status="prototype", default_type="dpm",
    ),
    "tblock_mout": PaletteSpec(
        colors=["#8C8E8E", "#5A5C5C", "#242525", "#B8B9B6"],
        era="modern", country="United States (USMC)", years="1998-1999",
        status="prototype", default_type="dazzle",  # upgrade to "tblock" if added
    ),
    "ucp_delta": PaletteSpec(
        colors=["#848584", "#686B69", "#A8A08E", "#6E5840"],
        era="modern", country="United States", years="2008-2009",
        status="prototype", default_type="digital",
    ),
    "tno_urban_sci157": PaletteSpec(
        colors=["#B8A88C", "#85847A", "#5C5042", "#2C2926"],
        era="modern", country="NATO / Netherlands (TNO)", years="2010-2012",
        status="prototype", default_type="fractal",
    ),

    # =========================================================================
    # CUSTOM & ORIGINAL PYCAMO PRESETS
    # =========================================================================
    "piedmont": PaletteSpec(
        colors=["#1C1C1C", "#263E31", "#8D9967"],
        era="custom", country="Custom", years="N/A", status="custom", default_type="organic",
    ),
    "clay": PaletteSpec(
        colors=["#1C1C1C", "#6A3B28", "#4A5D44", "#8C7B65"],
        era="custom", country="Custom", years="N/A", status="custom", default_type="organic",
    ),
    "concrete": PaletteSpec(
        colors=["#59595B", "#353932", "#8E918F"],
        era="custom", country="Custom", years="N/A", status="custom", default_type="chunk",
    ),
    "winterlock": PaletteSpec(
        colors=["#BBBFC0", "#6D7961", "#871C26", "#4A512F"],
        era="custom", country="Custom", years="N/A", status="custom", default_type="organic",
    ),
    "bergen": PaletteSpec(
        colors=["#8E6C35", "#55442B", "#655832", "#848D4A", "#71743F"],
        era="custom", country="Custom", years="N/A", status="custom", default_type="tiger",
    ),
    "maritime": PaletteSpec(
        colors=["#BACDD8", "#6A8BA4", "#374C60", "#18232E"],
        era="custom", country="Custom", years="N/A", status="custom", default_type="dazzle",
    ),
    "savanna": PaletteSpec(
        colors=["#80775A", "#485C2C", "#383020"],
        era="custom", country="Custom", years="N/A", status="custom", default_type="brush",
    ),
    "martian": PaletteSpec(
        colors=["#2A1412", "#752E21", "#BD5635", "#D98D63"],
        era="custom", country="Custom", years="N/A", status="custom", default_type="fractal",
    ),
    "nightshade": PaletteSpec(
        colors=["#4F573E", "#1F2416"],
        era="custom", country="Custom", years="N/A", status="custom", default_type="klmk",
    ),
    "vice": PaletteSpec(
        colors=["#1D1135", "#0C92A5", "#FF007F", "#FFD500"],
        era="custom", country="Custom", years="N/A", status="custom", default_type="dazzle",
    ),
    "digital_woodland": PaletteSpec(
        colors=["#0B0B0A", "#6D4A29", "#7E8162", "#3E2918"],
        era="custom", country="Custom", years="N/A", status="custom", default_type="digital",
    ),
}

# Backward-compatible flat dict for existing CLI, interactive wizard, and scripts
PALETTES: Dict[str, List[str]] = {k: v.colors for k, v in PALETTE_CATALOG.items()}


def get_palette_spec(name: str) -> Optional[PaletteSpec]:
    return PALETTE_CATALOG.get(name)


def filter_palettes(era: Optional[str] = None, status: Optional[str] = None) -> Dict[str, PaletteSpec]:
    """Filter catalog by era (ww1, ww2, cold_war, modern, custom) or status (fielded, prototype, custom)."""
    return {
        k: v for k, v in PALETTE_CATALOG.items()
        if (era is None or v.era == era) and (status is None or v.status == status)
    }


def hex_to_bgr(hex_code: str):
    h = hex_code.strip().lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (4, 2, 0))


def bgr_to_hex(bgr) -> str:
    return f"#{int(bgr[2]):02X}{int(bgr[1]):02X}{int(bgr[0]):02X}"


def hex_list_to_lab_array(hex_colors: List[str]) -> np.ndarray:
    """Converts a list of hex colors into an (N, 3) float32 OpenCV CIE Lab array."""
    bgr = np.array([hex_to_bgr(c) for c in hex_colors], dtype=np.uint8).reshape(1, -1, 3)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0].astype(np.float32)


def extract_palette_from_image(img_path: str, k: int = 4):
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


def load_example_palettes(examples_dir: str, k: int = 4, output_dir: str = "output"):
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