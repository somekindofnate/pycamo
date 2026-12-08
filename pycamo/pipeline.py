from dataclasses import asdict, dataclass
import hashlib
import json
import os
from typing import List, Optional

import cv2
import numpy as np

from .generators import GENERATOR_REGISTRY
from .metrics import evaluate_pattern
from .modifiers import (
    add_rain_streaks_bgr,
    apply_countershading_lab,
    apply_digital_modulation_lab,
    apply_edge_enhancement_lab,
    apply_occlusion_grid_bgr,
    apply_outline_lab,
)
from .palettes import hex_list_to_lab_array, hex_to_bgr


@dataclass
class CamoConfig:
    pattern_type: str
    preset_name: str
    palette_colors: List[str]
    proportions: Optional[List[float]] = None
    size: int = 1024
    repeat_3x3: bool = True
    beta: float = 1.1
    edge_enhance: bool = False
    edge_width: int = 30
    edge_offset: float = 38.0
    countershade: str = "none"
    no_outline: bool = False
    modulation: bool = False
    grid: bool = False
    grid_color: Optional[str] = None
    rain: bool = False
    evaluate: bool = False
    seed: int = 0
    output_dir: str = "output"

    def mod_tag(self):
        tags = ["3x3" if self.repeat_3x3 else "1x1"]
        if self.edge_enhance:
            tags.append("ee")
        if self.countershade != "none":
            tags.append(f"cs-{self.countershade}")
        if self.modulation:
            tags.append("mod")
        if self.grid:
            tags.append("grid")
        if self.rain:
            tags.append("rain")
        if self.no_outline:
            tags.append("noout")
        return "_" + "-".join(tags)


def render_camo(cfg: CamoConfig):
    """Deterministic end-to-end pipeline: LabelMap -> CIE Lab -> Modifiers -> BGR."""
    rng = np.random.default_rng(cfg.seed)
    gen_fn = GENERATOR_REGISTRY[cfg.pattern_type]

    # 1. Synthesize discrete LabelMap
    label_map = gen_fn(
        width=cfg.size,
        height=cfg.size,
        num_colors=len(cfg.palette_colors),
        rng=rng,
        beta=cfg.beta,
        tileable=cfg.repeat_3x3,
        proportions=cfg.proportions,
    )

    # 2. Colorize natively in CIE Lab
    lab_palette = hex_list_to_lab_array(cfg.palette_colors)
    lab_img = lab_palette[label_map]

    # 3. Tile-level perceptual modifiers (in Lab space)
    if cfg.modulation:
        lab_img = apply_digital_modulation_lab(lab_img, rng=rng, density=12.0, scale=max(16, cfg.size // 32), tileable=cfg.repeat_3x3)

    if cfg.edge_enhance:
        lab_img = apply_edge_enhancement_lab(lab_img, label_map, edge_width=cfg.edge_width, edge_offset=cfg.edge_offset, tileable=cfg.repeat_3x3)
    elif not cfg.no_outline and cfg.pattern_type not in ("fractal", "dualtex", "dazzle"):
        thickness = 2 if cfg.pattern_type == "klmk" else max(3, int(6 * (cfg.size / 1024.0)))
        lab_img = apply_outline_lab(lab_img, label_map, thickness=thickness, tileable=cfg.repeat_3x3)

    # 4. Repeat 3x3 if enabled
    if cfg.repeat_3x3:
        lab_img = np.tile(lab_img, (3, 3, 1))
        label_map = np.tile(label_map, (3, 3))

    # 5. Full-canvas countershading (vertical dorsal -> ventral gradient)
    if cfg.countershade != "none":
        lab_img = apply_countershading_lab(lab_img, mode=cfg.countershade)

    # 6. Export to BGR + optional CV/streaking overlays
    img_bgr = cv2.cvtColor(np.clip(lab_img, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    color_grid = hex_to_bgr(cfg.grid_color) if cfg.grid_color else (20, 20, 20)

    if cfg.rain:
        img_bgr = add_rain_streaks_bgr(img_bgr, color_grid, rng=rng)
    if cfg.grid:
        grid_px = max(50, cfg.size // 12)
        img_bgr = apply_occlusion_grid_bgr(img_bgr, color_grid, grid_size=grid_px)

    metrics = evaluate_pattern(img_bgr, label_map, cfg.palette_colors) if cfg.evaluate else None
    return img_bgr, metrics


def render_and_save(cfg: CamoConfig):
    """Worker-safe function for serial or ProcessPoolExecutor execution."""
    os.makedirs(cfg.output_dir, exist_ok=True)
    img_bgr, metrics = render_camo(cfg)
    file_hash = hashlib.md5(img_bgr.tobytes()).hexdigest()[:8]
    filename = os.path.join(
        cfg.output_dir,
        f"camo_{cfg.pattern_type}_{cfg.preset_name}{cfg.mod_tag()}_{file_hash}.png",
    )
    cv2.imwrite(filename, img_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 4])

    record = {
        "filename": filename,
        "seed": cfg.seed,
        "config": asdict(cfg),
        "metrics": metrics,
    }
    return record


def append_manifest(records, output_dir="output"):
    manifest_path = os.path.join(output_dir, "manifest.jsonl")
    with open(manifest_path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
