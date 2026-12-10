# I'm an AI dipshit
This project was built using Google Gemini Neon. The previous iteration of this project was cobbled together with help from AI, but I let it go hog wild based on a handful of documentation I provided (included in the `docs` folder if you're so inclined). I'm not trying to take credit for being some sort of Python genius here...

---

# pycamo
A modular, deterministic camouflage generator and benchmarking suite in Python, grounded in psychophysical and military camouflage research.

## Prerequisites
- Python 3
- `numpy` and `opencv-python`
- Free disk space for generated PNGs (default 1×1 seamless tiles are 1024×1024px; `--tile 3` outputs 3072×3072px)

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
    ├── palettes.py        # 73-preset historical catalog (1914–2026) + CIE Lab photo extractor
    ├── metrics.py         # 1/f^beta slope, Achanta FTS saliency, D_B & lacunarity
    ├── engines.py         # 7 core toroidal & Fourier math engines (universal --scale support)
    ├── generators.py      # 26 declarative PatternRecipes mapped to core engines
    ├── modifiers.py       # Native Lab edge enhancement, grain, wet darkening, countershading, overlays
    ├── pipeline.py        # CamoConfig dataclass, compositor, manifest logger
    ├── interactive.py     # Guided interactive CLI wizard (-i / --interactive)
    ├── benchmark.py       # In-scene compositing, GabRat/FTS scoring, HTML visual search
    └── cli.py             # Argparse, era/status filtering, parallel ProcessPoolExecutor runner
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

By default, running `python camo.py` outputs 3 seamlessly tileable **1×1** images (`1024×1024px`, print-ready) using `marpat_woodland` auto-paired with its historical `dualtex` engine, and logs each render's seed and parameters to `output/manifest.jsonl`. Pass `--tile 3` whenever you want a 3×3 seamless repeat preview.

## Interactive Mode
Prefer a guided prompt over remembering flags? Launch the interactive builder:

```bash
python camo.py -i
```

The wizard lets you browse presets by historical era (WWI, WWII, Cold War, Modern, Prototypes, or Custom), pre-selects each palette's historically matched pattern type, configures tiling/scale/modifiers, and prints the equivalent CLI command so you can reuse or script it later. All standard CLI flags continue to work unchanged.

## Patterns
All 26 pattern recipes are built on 7 orthogonal math engines, output a unified discrete `LabelMap`, and support seamless toroidal tiling and `--scale` adjustment. Omitting `--type` automatically uses the chosen `--preset`'s historically matched `default_type`.

### Single-Field Fourier
* **`fractal`** — Isotropic $1/f^\beta$ Fourier-filtered fractal tuned to natural-scene spatial statistics ($\beta \approx 1.08\text{–}1.10$) to minimize preattentive "pop-out" (Billock et al., 2008; Toet & Hogervorst, 2013).
  
  ![Fractal](output/camo_fractal_blm_corona_1x1_189a8df0.png)
  
  `python camo.py --type fractal --preset blm_corona --beta 1.1`
* **`dualtex`** — Two-scale macro/micro pattern modeled after USMC MARPAT (US 6,805,957 B1) and BLM TN 446, enforcing 4-color coverage ratios (47% / 30% / 18% / 5%).
  
  ![Dualtex](output/camo_dualtex_marpat_woodland_1x1_57359f09.png)
  
  `python camo.py --type dualtex --preset marpat_woodland`

### Multi-Field Digital & Stippled
* **`digital`** — Classic MARPAT/CADPAT-style multi-field digital pattern using independent horizontally stretched $1/f$ fields with `argmax` competition so every color borders every other color without concentric rings.
  
  ![Digital](output/camo_digital_digital_woodland_1x1_3ddca293.png)

  `python camo.py --type digital --preset digital_woodland`
* **`type21`** — Chinese PLA Type 21 ("Xingkong" / Starry Sky) pattern combining horizontally flowing macro-patches with an ultra-fine micro-dot speckle matrix and scattered pinprick stars.
  
  ![Type 21](output/camo_type21_type21_woodland_1x1_9edf6535.png)
  
  `python camo.py --type type21 --preset type21_woodland`
* **`dpm`** — British Disruptive Pattern Material with strong horizontal sweep and fine stippled/feathered border transitions.
  
  ![DPM](output/camo_dpm_dpm_1x1_615ada83.png)
  
  `python camo.py --type dpm --preset dpm`

### Layered Organic & Bands
* **`organic`** — Revamped M81 Woodland-style interlocking amoeba pattern using independent, horizontally stretched, domain-warped periodic layers with compensated coverage thresholds (no concentric rings).
  ![Organic in "clay" preset palette](output/camo_organic_m81_woodland_1x1_2b2046d7.png)
  `python camo.py --type organic --preset m81_woodland`
* **`erdl`** — Finer Vietnam-era ERDL leaf/woodland scale (~0.62× M81) with snaking dark branches.
  ![ERDL](output/camo_erdl_erdl_lowland_1x1_7b68f42c.png)
  `python camo.py --type erdl --preset erdl_lowland`
* **`jigsaw`** — Belgian Jigsaw and *Leibermuster*-style interlocking curved puzzle lobes with high-warp channels.
  ![Jigsaw](output/camo_jigsaw_belgian_jigsaw_1x1_c8b52a60.png)
  `python camo.py --type jigsaw --preset belgian_jigsaw`
* **`tiger`** — Vietnam-era Tigerstripe generating horizontal interlocking bands warped by a periodic flow field.
  ![Tiger-inspired with the bergen palette](output/camo_tiger_bergen_1x1_b3792ff9.png)
  `python camo.py --type tiger --preset bergen`
* **`klmk`** — Soviet "Berezka" (Birch Leaf) stair-step digital pattern via coarse periodic blur and nearest-neighbor upscaling.
  ![KLMK with a custom 2-color palette](output/camo_klmk_custom_1x1_a68aa721.png)
  `python camo.py --type klmk --colors #1C1C1C,#47503a`

### Toroidal Voronoi Tessellations
* **`chunk`** — Swedish M90-inspired angular splinter polygons using exact periodic Voronoi tessellation clustered by a smooth guide field.
  ![Chunk in "concrete" preset palette](output/camo_chunk_m90_sweden_1x1_479525d1.png)
  `python camo.py --type chunk --preset m90_sweden`
* **`lozenge`** — WWI German *Flugzeugstoff* 4- and 5-color interlocking irregular polygons with balanced graph coloring so adjacent facets avoid sharing colors.
  ![Lozenge](output/camo_lozenge_lozenge_5col_1x1_3bd568bf.png)
  `python camo.py --type lozenge --preset lozenge_5col`
* **`dazzle`** — WWI naval and Vorticist dazzle camouflage generating seamless intersecting angular stripe regions.
  ![Dazzle](output/camo_dazzle_dazzle_ww1_1x1_aa9e136b.png)
  `python camo.py --type dazzle --preset dazzle_ww1`

### Clustered Stipple & Spots
* **`flecktarn`** — German *Flecktarn*, Waffen-SS *Erbsenmuster*, and Swiss *Alpenflage* multi-scale clustered dots grouped by periodic macro-density fields.
  ![Flecktarn](output/camo_flecktarn_flecktarn_1x1_9f1e4231.png)
  `python camo.py --type flecktarn --preset flecktarn`
* **`frogskin`** — WWII USMC M1942 Frogskin and Australian DPCU ("jellybean") larger overlapping organic spots.
  ![Frogskin](output/camo_frogskin_frogskin_jungle_1x1_708b95db.png)
  `python camo.py --type frogskin --preset frogskin_jungle`

### Vector Stamping
* **`brush`** — Rhodesian-inspired (fuck Rhodesia) sweeping quadratic Bezier brushstrokes with tapered, jittered edges.
  ![Brush in "piedmont" preset palette](output/camo_brush_piedmont_1x1_defd4e17.png)
  `python camo.py --type brush --preset piedmont`
* **`lizard`** — French *Tenue de Léopard* horizontal overlapping brushstrokes with overprint tone mixing where strokes intersect.
  ![Lizard](output/camo_lizard_french_lizard_1x1_28586e1c.png)
  `python camo.py --type lizard --preset french_lizard`
* **`splinter`** — German *Splittermuster 31/41* floating hard-edged polygonal shards overlaid with fine vertical rain dashes.
  ![Splinter](output/camo_splinter_splittertarn_31_1x1_513b189d.png)
  `python camo.py --type splinter --preset splittertarn_31`
* **`jagged`** — Harsh angular splinter pattern suited for dense foliage or winter environments.
  ![Jagged in a custom palette](output/camo_jagged_custom_1x1_949c64dc.png)
  `python camo.py --type jagged --colors #f2f2f2,#ebebeb,#e0e0e0,#dedede,#d9d9d9`
* **`leaf`** — Overlapping botanical leaf silhouettes with directional drop shadows.
  ![Leaf](output/camo_leaf_erdl_highland_1x1_a9601f9c.png)
  `python camo.py --type leaf --preset erdl_highland`
* **`dbdu`** — U.S. 6-Color Desert ("Chocolate Chip") horizontal desert bands overlaid with paired dark pebble shadows and offset light highlights.
  ![DBDU](output/camo_dbdu_dbdu_1x1_27ef5673.png)
  `python camo.py --type dbdu --preset dbdu`
* **`multicam`** — Transitional multi-terrain pattern combining horizontally stretched macro-fields, accent flecks, and periodic CIE Lab soft-edge feathering.
  ![Multicam](output/camo_multicam_multicam_1x1_3cf31ef5.png)
  `python camo.py --type multicam --preset multicam`

### Geometric & Architectural Grids
* **`strichtarn`** — East German raindrop pattern with dense, broken vertical dashes over a uniform or mottled base.
  ![Strichtarn](output/camo_strichtarn_strichtarn_1x1_23c3e86e.png)
  `python camo.py --type strichtarn --preset strichtarn`
* **`dnc`** — Gulf War Desert Night Camouflage tight crosshatch grid with intersection ticks and irregular dark blotches.
  ![DNC](output/camo_dnc_dnc_1x1_0a45cba2.png)
  `python camo.py --type dnc --preset dnc`
* **`tblock`** — USMC 1998 MOUT T-Block and Cold War British Berlin Urban rectilinear architectural blocks and T-beams.
  ![T-Block](output/camo_tblock_tblock_mout_1x1_9350ab3c.png)
  `python camo.py --type tblock --preset tblock_mout`
* **`kryptek`** — Soft organic macro-underlayer overlaid with a seamlessly fading hexagonal foreground mesh.
  ![Kryptek](output/camo_kryptek_kryptek_highlander_1x1_280da773.png)
  `python camo.py --type kryptek --preset kryptek_highlander`

## Colors
The catalog includes **73 structured presets** tagged with historical era, country of origin, service years, adoption status (`fielded`, `prototype`, `custom`), `default_type`, and authentic area proportions, alongside custom hex lists and photo extraction.

### Historical & Custom Presets
Set any palette with `--preset` (auto-selects its historical `default_type` unless `--type` is explicitly passed), or batch-filter with `--era` and `--status`:

* **WWI & Interwar (`--era ww1`):** `dazzle_ww1`, `lozenge_5col`, `buntfarben_1918`, `telo_mimetico`, `splittertarn_31`, `amoeba_m38`
* **World War II (`--era ww2`):** `caunter_desert`, `denison`, `frogskin_jungle`, `frogskin_beach`, `sumpftarn_43`, `erbsenmuster_44`, `leibermuster_45`
* **Cold War (`--era cold_war`):** `french_lizard`, `belgian_jigsaw`, `alpenflage`, `strichtarn`, `dpm`, `erdl_lowland`, `erdl_highland`, `klmk`, `rhodesian_brush`, `merdc_winter`, `nato_3col`, `berlin_urban`, `m81_woodland`, `dbdu`, `ttsko_butan`, `danish_m84`, `auscam_dpcu`, `flecktarn`, `m90_sweden`, `daguet_desert`, `cce_france`
* **Modern 1991–2026 (`--era modern`):** `dnc`, `jietai_dots`, `wz93_pantera`, `cadpat_tw`, `cadpat_mt`, `marpat_woodland` (default), `marpat_desert`, `marpat_urban`, `ucp_2005`, `m05_finland`, `multicam`, `mtp_uk`, `emr_ratnik`, `kryptek_highlander`, `mm14_ukraine`, `blm_corona`, `ocp_scorpion`, `multitarn_de`, `type21_woodland`, `type21_desert`, `nfp_green`, `bme_france`
* **Unadopted Prototypes (`--status prototype`):** `afrikakorps_splinter`, `soviet_pustinoi`, `dpm_desert_4col`, `tblock_mout`, `marpat_urban`, `ucp_delta`, `tno_urban_sci157`
* **Custom Originals (`--era custom`):** `piedmont`, `clay`, `concrete`, `winterlock`, `bergen`, `maritime`, `savanna`, `martian`, `nightshade`, `vice`, `digital_woodland`

```bash
# Auto-pairs erbsenmuster_44 -> flecktarn
python camo.py --preset erbsenmuster_44 --seed 42

# Render every unadopted prototype with its historically matched pattern type
python camo.py --status prototype --evaluate
```

### Custom Hex Colors
Pass `--colors` with a comma-delimited list of hex codes to override the preset:

```bash
python camo.py --colors #6A3B28,#4A5D44,#8C7B65
python camo.py --type jagged --colors "#f2f2f2,#ebebeb,#e0e0e0,#dedede,#d9d9d9"
```

### Extracting Palettes from Reference Photos
Drop environment photos (`.jpg`, `.png`, `.webp`, `.bmp`, `.tif`) into `examples/` and run with `--from_examples`. The script performs $k$-means clustering in perceptually uniform CIE $L^*a^*b^*$ space to extract dominant colors, their exact area proportions, and each photo's empirical $1/f^\beta$ slope, saving the results to `output/extracted_palettes.json`.

- `--from_examples` Extract palettes from `--examples_dir` (default `examples/`) and generate patterns for each image.
- `--extract_colors` Number of dominant colors to extract per image (default `4`).
- `--match_beta` Automatically tune Fourier-based generators to match each reference photo's measured $1/f^\beta$ slope.

![My garden](output/camo_dualtex_ex_IMG_1750_1x1-ee_5a9ef302.png)

```bash
python camo.py --from_examples --match_beta --type dualtex --edge_enhance --evaluate --limit 1
```

## Modifiers & Layout
All modifiers can be stacked in a single run and operate seamlessly in tile space before tiling:

- `--size` Base tile width and height in pixels (default `1024`).
- `--tile N` Repeat the seamless base tile `N×N` times (default `1`; use `--tile 3` for a 3×3 contact preview).
- `--scale` Universal feature scale multiplier across all engines (default `1.0`; e.g., `0.62` for finer features, `1.5` for larger macro-shapes).
- `--beta` Spatial amplitude slope exponent for Fourier/multi-field modes (default `1.1`).
- `--edge_enhance` Apply Sharman & Lovell (2019) bipolar CIE Lab edge enhancement (light patches get lighter edges, dark patches get darker edges). Tunable via `--edge_width` (default `30` at 1024px, scales with `--size`) and `--edge_offset` (default `38.0`).
- `--outline [PX]` Opt-in dark outlines around shapes (off by default; bare flag uses `6px` scaled to `--size`, or pass a custom integer width).
- `--grain` Add subtle micro-grain and twill-weave luminance texture in CIE Lab $L^*$ space.
- `--wet` Simulate wet-fabric darkening (~22% CIE Lab $L^*$ drop per US Patent 6,805,957 B1).
- `--countershade {none,cloudy,sunny}` Apply Cuthill et al. (2016) illumination-dependent dorsoventral countershading across the full canvas (`cloudy` for diffuse gradient, `sunny` for sharp overhead transition).
- `--overlay {none,grid,rain}` Apply a seamless tile-space CV occlusion `grid` or diagonal `rain` streaks.
- `--overlay_color` Set a custom hex color for `--overlay` (default `#141414`).
- `--limit` Number of variations per configuration (defaults to `1` when `--seed`, `--paired`, `--matrix`, `--era`, or `--status` is set; otherwise `3`).

A complex pattern might look like this:
```bash
python camo.py --preset concrete --type jagged --overlay rain --grain --wet --tile 3
```
![Generated jagged pattern, using a variety of modifiers](output/camo_jagged_concrete_3x3-grain-wet-rain_f8d12b94.png)

## Quantitative Evaluation & Reproducibility
- `--evaluate` Measures and prints each pattern's **Spectral Slope ($\beta$)**, **Achanta Frequency-Tuned Saliency (FTS)** in CIE Lab space, mean CIE lightness ($L^*$), and per-color **Box-Counting Fractal Dimension ($D_B$)** and **Lacunarity ($\Lambda$)** (Ramli et al., 2012).
- `--seed` Pass an integer seed to reproduce any pattern deterministically (automatically sets `--limit 1` unless overridden). Every render's seed, full configuration, and optional metrics are appended to `output/manifest.jsonl`.

```bash
python camo.py --preset m81_woodland --scale 0.62 --wet --seed 42 --evaluate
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
Run focused historical batches or sweep full pattern × palette combinations across multiple CPU cores:

- `--paired` Render every selected palette paired only with its historically matched `default_type`.
- `--era {ww1,ww2,cold_war,modern,custom}` / `--status {fielded,prototype,custom}` Filter the palette pool before rendering.
- `--matrix` Sweep `pattern types × palettes` (defaults to your current modifier flags rather than exploding every toggle).
- `--sweep_modifiers` Add to `--matrix` to also sweep `edge_enhance`, `grain`, `wet`, `overlay`, and `countershade`.
- `--dry_run` Preview total render counts and planned configurations without writing images.
- `--workers` Number of parallel worker processes (default: CPU count minus 1).
- `--max_matrix` Safety cap on total batch renders (default `100000`).

```bash
# Render all 73 presets paired with their historical pattern types
python camo.py --paired --workers 4

# Preview a focused WW2 matrix (all 26 types x WW2 palettes)
python camo.py --matrix --era ww2 --dry_run

# Run a matrix across extracted example palettes with modifier sweep
python camo.py --from_examples --matrix --sweep_modifiers --workers 4
```