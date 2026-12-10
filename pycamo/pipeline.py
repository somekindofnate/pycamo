from dataclasses import asdict, dataclass
import hashlib
import json
import os
from typing import List, Optional

import cv2
import numpy as np

from .generators import GENERATOR_REGISTRY, PATTERN_RECIPES, gaussian_blur_periodic
from .metrics import evaluate_pattern
from .modifiers import (
    add_rain_streaks_bgr,
    apply_countershading_lab,
    apply_edge_enhancement_lab,
    apply_fabric_grain_lab,
    apply_occlusion_grid_bgr,
    apply_outline_lab,
    apply_wet_fabric_lab,
)
from .palettes import hex_list_to_lab_array, hex_to_bgr


@dataclass
class CamoConfig:
    pattern_type: str
    preset_name: str
    palette_colors: List[str]
    proportions: Optional[List[float]] = None
    size: int = 1024
    tile: int = 1
    scale: float = 1.0
    beta: float = 1.1
    edge_enhance: bool = False
    edge_width: int = 30
    edge_offset: float = 38.0
    countershade: str = "none"
    outline: int = 0
    grain: bool = False
    wet: bool = False
    overlay: str = "none"
    overlay_color: Optional[str] = None
    evaluate: bool = False
    seed: int = 0
    output_dir: str = "output"

    def mod_tag(self) -> str:
        tags = [f"{self.tile}x{self.tile}"]
        if abs(self.scale - 1.0) > 1e-3:
            tags.append(f"sc{self.scale:g}")
        if self.edge_enhance:
            tags.append("ee")
        if self.outline > 0:
            tags.append(f"out{self.outline}")
        if self.grain:
            tags.append("grain")
        if self.wet:
            tags.append("wet")
        if self.overlay != "none":
            tags.append(self.overlay)
        if self.countershade != "none":
            tags.append(f"cs-{self.countershade}")
        return "_" + "-".join(tags)


def render_camo(cfg: CamoConfig):
    """Deterministic end-to-end pipeline: Seamless LabelMap -> CIE Lab -> Tile Modifiers -> Tile -> Countershade -> BGR."""
    rng = np.random.default_rng(cfg.seed)
    gen_fn = GENERATOR_REGISTRY[cfg.pattern_type]
    recipe = PATTERN_RECIPES[cfg.pattern_type]
    res_factor = cfg.size / 1024.0

    # 1. Always synthesize a seamless 1x1 LabelMap
    label_map = gen_fn(
        width=cfg.size,
        height=cfg.size,
        num_colors=len(cfg.palette_colors),
        rng=rng,
        beta=cfg.beta,
        tileable=True,
        proportions=cfg.proportions,
        scale=cfg.scale,
    )

    # 2. Colorize natively in CIE Lab
    lab_palette = hex_list_to_lab_array(cfg.palette_colors)
    lab_img = lab_palette[label_map]

    # Soft-edge airbrushed transitions when declared by the recipe (e.g., multicam)
    if recipe.soft_sigma_div:
        sigma = max(2.5, (cfg.size / float(recipe.soft_sigma_div)) * cfg.scale)
        lab_img = gaussian_blur_periodic(lab_img, sigma=sigma)

    # 3. Seamless tile-level perceptual modifiers (in Lab space)
    if cfg.grain:
        lab_img = apply_fabric_grain_lab(lab_img, rng=rng, strength=7.0, tileable=True)

    if cfg.wet:
        lab_img = apply_wet_fabric_lab(lab_img, darkening=0.22)

    if cfg.edge_enhance:
        scaled_edge_w = max(2, int(round(cfg.edge_width * res_factor)))
        lab_img = apply_edge_enhancement_lab(
            lab_img,
            label_map,
            edge_width=scaled_edge_w,
            edge_offset=cfg.edge_offset,
            tileable=True,
        )

    if cfg.outline > 0:
        scaled_thick = max(1, int(round(cfg.outline * res_factor)))
        lab_img = apply_outline_lab(lab_img, label_map, thickness=scaled_thick, tileable=True)

    # 4. Seamless tile-space geometric overlay (applied before tiling)
    if cfg.overlay != "none":
        tile_bgr = cv2.cvtColor(np.clip(lab_img, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        ov_color = hex_to_bgr(cfg.overlay_color) if cfg.overlay_color else (20, 20, 20)
        if cfg.overlay == "rain":
            tile_bgr = add_rain_streaks_bgr(tile_bgr, ov_color, rng=rng, tileable=True)
        elif cfg.overlay == "grid":
            tile_bgr = apply_occlusion_grid_bgr(tile_bgr, ov_color, cells=16)
        lab_img = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # 5. Tile NxN if requested
    if cfg.tile > 1:
        lab_img = np.tile(lab_img, (cfg.tile, cfg.tile, 1))
        label_map = np.tile(label_map, (cfg.tile, cfg.tile))

    # 6. Full-canvas countershading (vertical dorsal -> ventral gradient)
    if cfg.countershade != "none":
        lab_img = apply_countershading_lab(lab_img, mode=cfg.countershade)

    # 7. Export to BGR
    img_bgr = cv2.cvtColor(np.clip(lab_img, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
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

    return {
        "filename": filename,
        "seed": cfg.seed,
        "config": asdict(cfg),
        "metrics": metrics,
    }


def append_manifest(records, output_dir="output"):
    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, "manifest.jsonl")
    with open(manifest_path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")