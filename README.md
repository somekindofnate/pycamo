# I'm an AI dipshit
This project was built using Google Gemini Neon. The previous iteration of this project was cobbled together with help from AI, but I let it go hog wild based on a handful of documentation I provided (included in the `docs` folder if you're so inclined). I'm not trying to take credit for being some sort of Python genius here...

---

# pycamo
A modular, deterministic camouflage generator and benchmarking suite in Python, grounded in psychophysical and military camouflage research.

## Prerequisites
- Python 3
- `numpy` and `opencv-python`
- Enough free disk space for generated PNGs (default 3×3 outputs are 3072×3072px)

## Project Structure
```text
pycamo/
├── camo.py                # CLI entrypoint
├── docs/                  # Reference military & psychophysical camouflage papers
├── examples/              # Reference environment photos for palette extraction & benchmarking
├── output/                # Generated PNGs, extracted_palettes.json, manifest.jsonl
│   └── benchmark/         # Leaderboard JSON, diagnostic sheets, and visual_search.html
└── pycamo/
    ├── __init__.py
    ├── palettes.py        # Built-in presets + CIE Lab k-means photo extractor
    ├── metrics.py         # 1/f^beta slope, Achanta FTS saliency, D_B & lacunarity
    ├── generators.py      # Registry + 10 deterministic, seam-free LabelMap generators
    ├── modifiers.py       # Native Lab edge enhancement, countershading, outlines, overlays
    ├── pipeline.py        # CamoConfig dataclass, compositor, manifest logger
    ├── interactive.py     # Guided interactive CLI wizard (-i / --interactive)
    ├── benchmark.py       # In-scene compositing, GabRat/FTS scoring, HTML visual search
    └── cli.py             # Argparse, full matrix builder, parallel ProcessPoolExecutor runner
```

## Installation
Navigate to the directory, create and activate a virtual environment, install dependencies, and run the program:

```bash
cd ~/pycamo
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python camo.py
```

By default, running `python camo.py` outputs 3 seamlessly tileable **3×3** images (`1024px` base tile → `3072×3072px` output) using the `fractal` pattern and the `marpat_woodland` palette, and logs each render's seed and parameters to `output/manifest.jsonl`.

## Interactive Mode
Prefer a guided prompt over remembering flags? Launch the interactive builder:

```bash
python camo.py -i
```

The wizard walks through pattern selection, palette source, tiling, modifiers, and evaluation, then prints the equivalent CLI command so you can reuse or script it later. All standard CLI flags continue to work unchanged.

## Patterns
All 10 generators output a unified discrete `LabelMap` and support seamless toroidal tiling.

### Fractal (default)
An isotropic $1/f^\beta$ Fourier-filtered fractal pattern tuned to match the spatial amplitude spectrum of natural scenes ($\beta \approx 1.08\text{–}1.10$) to minimize preattentive "pop-out" (Billock et al., 2008; Toet & Hogervorst, 2013).

![Fractal](output/camo_fractal_blm_corona_3x3_9dd096a3.png)
`python camo.py`
`python camo.py --type fractal --preset blm_corona --beta 1.1`

### Dual-Tex
A two-scale macro/micro pattern modeled after USMC MARPAT (US 6,805,957 B1) and BLM TN 446. Combines a low-frequency macropattern to disrupt symmetry axes with high-frequency rectilinear pixel "optels" and enforces 4-color coverage ratios (47% / 30% / 18% / 5%).

![Dualtex](output/camo_dualtex_marpat_woodland_3x3_32c402e1.png)
`python camo.py --type dualtex --preset marpat_woodland`

### Digital
A classic MARPAT/CADPAT-style multi-field digital pattern. Uses independent horizontally stretched $1/f$ fields per color with `argmax` competition so every color can freely border every other color without concentric rings, paired with a coarse pixel grid and micro-pixel scatter.

`python camo.py --type digital --preset digital_woodland --no_outline`

### Dazzle
Inspired by WWI naval and Vorticist dazzle camouflage. Generates seamless, high-contrast intersecting angular stripe regions designed to break up form and distort perceived speed and trajectory.

![Dazzle](output/camo_dazzle_maritime_3x3_4e434997.png)
`python camo.py --type dazzle --preset maritime`

### Organic
A woodland-type camouflage using smooth, rounded shapes with balanced color proportions.
![Organic in "clay" preset palette](output/camo_organic_clay_3x3_07f54dfc.png)

`python camo.py --type organic --preset clay`

### Chunk
Inspired by Swedish M90 and other splinter-type patterns. Uses exact periodic Voronoi tessellation clustered by a smooth guide field for seam-free angular polygons.
![Chunk in "concrete" preset palette](output/camo_chunk_concrete_3x3_e03ca836.png)

`python camo.py --type chunk --preset concrete`

### Brush
A Rhodesian-inspired (fuck Rhodesia) brushstroke pattern built from sweeping quadratic Bezier strokes with tapered, jittered edges.
![Brush in "piedmont" preset palette](output/camo_brush_piedmont_3x3_c9cebae6.png)

`python camo.py --type brush --preset piedmont`

### Jagged
An avant-garde, harsh splinter pattern suited for dense foliage or, with a pale palette, winter environments.
![Jagged in a custom palette](output/camo_jagged_custom_3x3_12c145dd.png)

`python camo.py --type jagged --colors #f2f2f2,#ebebeb,#e0e0e0,#dedede,#d9d9d9`

### Tiger
Inspired by Vietnam-era Tigerstripe. Generates horizontal interlocking bands distorted by a periodic flow field.
![Tiger-inspired with the bergen palette](output/camo_tiger_bergen_3x3-noout_4de33683.png)

`python camo.py --type tiger --preset bergen --no_outline`

### KLMK (Digital)
Inspired by the Soviet "Berezka" (Birch Leaf) pattern. Uses coarse periodic Gaussian blur and nearest-neighbor upscaling to create a stair-step "digital" edge effect.
![KLMK with a custom 2-color palette](output/camo_klmk_custom_3x3_6fccd790.png)

`python camo.py --type klmk --colors #1C1C1C,#47503a`

## Colors
The application supports 17 built-in presets, custom hex lists, and automatic palette extraction from reference photos.

### Preset
Set any built-in palette with `--preset`:
- **Research-derived:** `marpat_woodland` (default), `marpat_desert`, `marpat_urban`, `blm_corona`, `digital_woodland`
- **Historical & regional:** `piedmont`, `clay`, `concrete`, `winterlock`, `bergen`, `klmk`, `alpenflage`, `maritime`, `savanna`, `nightshade`
- **Stylized:** `martian`, `vice`

```bash
python camo.py --preset concrete
python camo.py --preset alpenflage
python camo.py --preset blm_corona
```

### Custom
Pass `--colors` with a comma-delimited list of hex codes to override the preset:

```bash
python camo.py --colors #6A3B28,#4A5D44,#8C7B65
python camo.py --colors "#896E60,#95837A,#4E5B51"
python camo.py --type jagged --colors #f2f2f2,#ebebeb,#e0e0e0,#dedede,#d9d9d9
```

### Extracting Palettes from Reference Photos
Drop environment photos (`.jpg`, `.png`, `.webp`, `.bmp`, `.tif`) into the `examples/` directory and run with `--from_examples`. The script performs $k$-means clustering in perceptually uniform CIE $L^*a^*b^*$ space to extract dominant colors, their exact area proportions, and each photo's empirical $1/f^\beta$ slope, saving the results to `output/extracted_palettes.json`.

- `--from_examples` Extract palettes from `--examples_dir` (default `examples/`) and generate patterns for each image.
- `--extract_colors` Number of dominant colors to extract per image (default `4`).
- `--match_beta` Automatically tune `fractal` and `dualtex` generation to match each reference photo's measured $1/f^\beta$ slope.

![My garden](output/camo_dualtex_ex_garden_3x3-ee_f4b656b5.png)

```bash
python camo.py --from_examples --match_beta --type dualtex --edge_enhance --evaluate --limit 1
```

## Modifiers & Layout
All modifiers can be stacked in a single run:

- `--size` Base tile width and height in pixels (default `1024`).
- `--single` Output a single 1×1 tile instead of repeating across a seamless 3×3 grid.
- `--beta` Spatial amplitude slope exponent for `fractal`, `dualtex`, and `digital` modes (default `1.1`).
- `--edge_enhance` Apply Sharman & Lovell (2019) bipolar CIE Lab edge enhancement (light patches get lighter edges, dark patches get darker edges) to impair shape discrimination. Tunable via `--edge_width` (default `30`) and `--edge_offset` (default `38.0`).
- `--countershade {none,cloudy,sunny}` Apply Cuthill et al. (2016) illumination-dependent dorsoventral countershading in CIE Lab $L^*$ space (`cloudy` for a smooth diffuse gradient, `sunny` for a sharp direct-sun transition).
- `--no_outline` Remove dark shape outlines on classic pattern types.
- `--modulation` Add digital luminance noise texture in CIE Lab space.
- `--grid` Overlay an occlusion grid designed to disrupt computer-vision shape detection.
- `--grid_color` Set a custom hex color for `--grid` and `--rain` (default dark grey).
- `--rain` Add diagonal rain streaks imitating Splittertarnmuster.
- `--limit` Number of images to generate per configuration (default `3`).

A complex pattern might look like this:
`python camo.py --preset concrete --type jagged --grid --rain --modulation --no_outline`
![Generated jagged pattern, using a variety of modifiers](output/camo_jagged_concrete_3x3-mod-grid-rain-noout_b97cb835.png)

## Quantitative Evaluation & Reproducibility
- `--evaluate` Measures and prints each pattern's **Spectral Slope ($\beta$)**, **Achanta Frequency-Tuned Saliency (FTS)** in CIE Lab space, mean CIE lightness ($L^*$), and per-color **Box-Counting Fractal Dimension ($D_B$)** and **Lacunarity ($\Lambda$)** (Ramli et al., 2012).
- `--seed` Pass an integer seed to reproduce any pattern deterministically. Every render's seed, full configuration, and optional metrics are appended to `output/manifest.jsonl`.

```bash
python camo.py --type chunk --preset piedmont --seed 42 --evaluate --limit 1
```

## In-Scene Benchmarking & Visual Search
Compare generated patterns directly against real environment photos in `examples/` using both computational vision metrics and a human-in-the-loop visual search test:

- `--benchmark` Score all candidate images in `--candidates` (default `output/`) against every background photo in `--examples_dir` (default `examples/`).
- `--silhouette {panel,torso,polygon}` Target shape composited into each scene (default `torso`).
- `--trials` Randomized placements per (pattern, background) pair (default `5`). Background orientation alternates (horizontal flip-flop) across drops and empty decoys to prevent spatial memorization.
- `--top` Number of top-ranked patterns to export diagnostic contact sheets for (default `5`).
- `--distance_blur` Optional Gaussian blur sigma to simulate viewing distance (default `0.0`).

```bash
# Score all patterns in output/ against examples/
python camo.py --benchmark --silhouette torso --trials 8 --top 5

# Open the offline click-to-find visual search test in your browser
open output/benchmark/visual_search.html
```

Each benchmark run produces:
1. **Ranked Leaderboard** (`output/benchmark/benchmark_results.json`): Scores each pattern (0–100) by combining **in-scene Achanta FTS saliency ratio**, **GabRat edge disruption**, **Canny contour leak**, and **local $\Delta\beta$ spectral mismatch**.
2. **Diagnostic Contact Sheets** (`output/benchmark/sheets/`): 3-panel PNGs for the top patterns showing the clean composite, the CIE Lab FTS saliency heatmap, and the Canny edge map with the true target outline overlaid in green.
3. **Offline Visual Search Harness** (`output/benchmark/visual_search.html`): A self-contained HTML/JS click-to-find test with randomized target scenes and alternating-orientation empty decoys, logging detection probability ($P_d$), mean search time, false-alarm rate, and CSV export.

## Matrix & Parallel Batch Rendering
Sweep the full Cartesian product of pattern types, palettes, and modifier toggles across multiple CPU cores:

- `--matrix` Iterate through every pattern type × palette × modifier combination.
- `--dry_run` Preview total render counts and planned configurations without writing images.
- `--workers` Number of parallel worker processes (default: CPU count minus 1).
- `--max_matrix` Safety cap on total matrix renders (default `100000`).

```bash
# Preview the matrix before rendering
python camo.py --matrix --limit 1 --dry_run

# Run the matrix across extracted example palettes using 4 workers
python camo.py --from_examples --matrix --limit 1 --workers 4
```