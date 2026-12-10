from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from .engines import (
    engine_clustered_stipple,
    engine_geometric_grid,
    engine_layered_organic,
    engine_multifield_argmax,
    engine_single_field_fft,
    engine_toroidal_voronoi,
    engine_vector_stamp,
    gaussian_blur_periodic,
    generate_1_over_f_field,
    quantize_field,
    resize_periodic,
    toroidal_voronoi_indices,
)

__all__ = [
    "GENERATOR_REGISTRY",
    "PATTERN_RECIPES",
    "PatternRecipe",
    "gaussian_blur_periodic",
    "generate_1_over_f_field",
    "quantize_field",
    "resize_periodic",
    "toroidal_voronoi_indices",
]


@dataclass(frozen=True)
class PatternRecipe:
    engine: Callable
    params: Dict[str, Any] = field(default_factory=dict)
    soft_sigma_div: Optional[float] = None  # e.g. 180.0 -> sigma = size / 180.0 in Lab space


PATTERN_RECIPES: Dict[str, PatternRecipe] = {
    # Single-field Fourier
    "fractal":    PatternRecipe(engine_single_field_fft,  {"dual_scale": False}),
    "dualtex":    PatternRecipe(engine_single_field_fft,  {"dual_scale": True}),

    # Multi-field anisotropic argmax
    "digital":    PatternRecipe(engine_multifield_argmax, {"grid": 72,  "horiz_stretch": 1.5,  "beta_boost": 0.55, "dither_std": 0.28}),
    "type21":     PatternRecipe(engine_multifield_argmax, {"grid": 192, "horiz_stretch": 1.35, "beta_boost": 0.75, "dither_std": 0.34, "star_rate": 0.045}),
    "dpm":        PatternRecipe(engine_multifield_argmax, {"grid": 512, "horiz_stretch": 1.80, "beta_boost": 0.85, "dither_std": 0.24, "dither_subgrid": 3}),

    # Layered warped organic & bands
    "organic":    PatternRecipe(engine_layered_organic,   {"nx": 5, "ny": 8,  "warp_n": 4, "warp_amp": 0.075, "branch_top": True}),
    "erdl":       PatternRecipe(engine_layered_organic,   {"nx": 8, "ny": 13, "warp_n": 5, "warp_amp": 0.065, "branch_top": True}),
    "jigsaw":     PatternRecipe(engine_layered_organic,   {"nx": 7, "ny": 7,  "warp_n": 6, "warp_amp": 0.115, "branch_top": False}),
    "tiger":      PatternRecipe(engine_layered_organic,   {"nx": 2, "ny": 16, "warp_n": 5, "warp_amp": 0.055, "branch_top": False}),
    "klmk":       PatternRecipe(engine_layered_organic,   {"klmk_block_div": 72}),

    # Toroidal Voronoi tessellations
    "chunk":      PatternRecipe(engine_toroidal_voronoi,  {"mode": "chunk",   "n_cells": 140}),
    "lozenge":    PatternRecipe(engine_toroidal_voronoi,  {"mode": "lozenge"}),
    "dazzle":     PatternRecipe(engine_toroidal_voronoi,  {"mode": "dazzle"}),

    # Clustered stipple & spots
    "flecktarn":  PatternRecipe(engine_clustered_stipple, {"style": "flecktarn"}),
    "frogskin":   PatternRecipe(engine_clustered_stipple, {"style": "frogskin"}),

    # Vector stamping
    "brush":      PatternRecipe(engine_vector_stamp,      {"style": "brush"}),
    "lizard":     PatternRecipe(engine_vector_stamp,      {"style": "lizard"}),
    "jagged":     PatternRecipe(engine_vector_stamp,      {"style": "jagged"}),
    "splinter":   PatternRecipe(engine_vector_stamp,      {"style": "splinter"}),
    "leaf":       PatternRecipe(engine_vector_stamp,      {"style": "leaf"}),
    "dbdu":       PatternRecipe(engine_vector_stamp,      {"style": "dbdu"}),
    "multicam":   PatternRecipe(engine_vector_stamp,      {"style": "multicam"}, soft_sigma_div=180.0),

    # Geometric & architectural grids
    "strichtarn": PatternRecipe(engine_geometric_grid,    {"style": "strichtarn"}),
    "dnc":        PatternRecipe(engine_geometric_grid,    {"style": "dnc"}),
    "tblock":     PatternRecipe(engine_geometric_grid,    {"style": "tblock"}),
    "kryptek":    PatternRecipe(engine_geometric_grid,    {"style": "kryptek"}),
}


def _make_callable(recipe: PatternRecipe) -> Callable:
    def _gen(width, height, num_colors, rng, beta=1.1, tileable=True, proportions=None, scale=1.0):
        return recipe.engine(
            width=width,
            height=height,
            num_colors=num_colors,
            rng=rng,
            beta=beta,
            tileable=tileable,
            proportions=proportions,
            scale=scale,
            **recipe.params,
        )
    return _gen


GENERATOR_REGISTRY: Dict[str, Callable] = {
    name: _make_callable(recipe) for name, recipe in PATTERN_RECIPES.items()
}