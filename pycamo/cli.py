import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import os
import secrets
import sys

from .generators import GENERATOR_REGISTRY
from .metrics import format_report
from .palettes import PALETTE_CATALOG, filter_palettes, load_example_palettes
from .pipeline import CamoConfig, append_manifest, render_and_save

COUNTERSHADE_MODES = ["none", "cloudy", "sunny"]
OVERLAY_MODES = ["none", "grid", "rain"]
ERA_CHOICES = ["ww1", "ww2", "cold_war", "modern", "custom"]
STATUS_CHOICES = ["fielded", "prototype", "custom"]


def build_parser():
    parser = argparse.ArgumentParser(description="pycamo v2 — Modular, deterministic camouflage generator.")
    parser.add_argument("-i", "--interactive", action="store_true",
                        help="Launch interactive guided prompt instead of passing flags.")
    parser.add_argument("--type", default=None, choices=sorted(GENERATOR_REGISTRY.keys()),
                        help="Camouflage algorithm (defaults to the chosen preset's historical default_type).")
    parser.add_argument("--preset", default=None,
                        help="Preset palette name (or extracted example name). Default: marpat_woodland.")
    parser.add_argument("--era", choices=ERA_CHOICES, default=None,
                        help="Filter built-in palettes by historical era.")
    parser.add_argument("--status", choices=STATUS_CHOICES, default=None,
                        help="Filter built-in palettes by adoption status (fielded, prototype, custom).")
    parser.add_argument("--colors", help="Comma-separated hex colors (overwrites preset).")
    parser.add_argument("--examples_dir", default="examples",
                        help="Directory of reference photos for CIE Lab palette extraction & benchmarking.")
    parser.add_argument("--from_examples", action="store_true",
                        help="Extract palettes from --examples_dir and generate patterns for them.")
    parser.add_argument("--extract_colors", type=int, default=4,
                        help="Number of dominant colors to extract per example image.")
    parser.add_argument("--match_beta", action="store_true",
                        help="With --from_examples, match fractal/dualtex beta to each photo's 1/f slope.")

    # Layout & geometry
    parser.add_argument("--size", type=int, default=1024,
                        help="Base tile size in pixels (default: 1024).")
    parser.add_argument("--tile", type=int, default=1,
                        help="Repeat seamless tile NxN times (default: 1; use 3 for 3x3 preview).")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="Feature scale multiplier across all engines (default: 1.0; >1 larger, <1 finer).")
    parser.add_argument("--beta", type=float, default=1.1,
                        help="1/f^beta spectral slope (natural scenes ~1.08-1.10).")

    # Perceptual & visual modifiers
    parser.add_argument("--edge_enhance", action="store_true",
                        help="Apply CIE Lab edge enhancement (Sharman & Lovell, 2019).")
    parser.add_argument("--edge_width", type=int, default=30,
                        help="Edge ramp width at 1024px base resolution (scales with --size).")
    parser.add_argument("--edge_offset", type=float, default=38.0)
    parser.add_argument("--outline", nargs="?", const=6, default=0, type=int,
                        help="Opt-in dark outline around shapes in px at 1024px base (default: off; bare flag = 6px).")
    parser.add_argument("--grain", action="store_true",
                        help="Add subtle micro-grain and twill-weave luminance texture in Lab space.")
    parser.add_argument("--wet", action="store_true",
                        help="Simulate wet-fabric darkening (~22%% CIE L* drop).")
    parser.add_argument("--countershade", choices=COUNTERSHADE_MODES, default="none",
                        help="Apply illumination-dependent countershading (Cuthill et al., 2016).")
    parser.add_argument("--overlay", choices=OVERLAY_MODES, default="none",
                        help="Apply seamless tile-space geometric overlay (grid or rain).")
    parser.add_argument("--overlay_color", help="Hex color for --overlay (default: #141414).")

    # Evaluation, reproducibility & batching
    parser.add_argument("--evaluate", action="store_true",
                        help="Compute and print spectral slope, FTS saliency, D_B, and lacunarity.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Fixed integer seed for deterministic output (defaults --limit to 1).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Number of variations per configuration (default: 1 with --seed/--paired/--matrix, else 3).")
    parser.add_argument("--paired", action="store_true",
                        help="Render each selected palette paired with its historically matched default_type.")
    parser.add_argument("--matrix", action="store_true",
                        help="Sweep pattern types x palettes (add --sweep_modifiers to also sweep modifiers).")
    parser.add_argument("--sweep_modifiers", action="store_true",
                        help="With --matrix, also sweep edge_enhance, grain, wet, overlay, and countershade.")
    parser.add_argument("--max_matrix", type=int, default=100000,
                        help="Safety cap on total batch renders.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="Parallel worker processes for batch rendering.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print planned combinations without rendering.")

    # In-scene benchmark
    parser.add_argument("--benchmark", action="store_true",
                        help="Score candidate patterns in --candidates against photos in --examples_dir and build visual_search.html.")
    parser.add_argument("--candidates", default="output",
                        help="Directory of generated camo PNGs to benchmark.")
    parser.add_argument("--silhouette", choices=["panel", "torso", "polygon"], default="torso",
                        help="Target silhouette used for in-scene compositing.")
    parser.add_argument("--trials", type=int, default=5,
                        help="Random placements per (pattern, background) pair.")
    parser.add_argument("--top", type=int, default=5,
                        help="Number of top-ranked patterns to save diagnostic contact sheets for.")
    parser.add_argument("--distance_blur", type=float, default=0.0,
                        help="Optional Gaussian blur sigma to simulate viewing distance.")
    return parser


def _resolve_limit(args):
    if args.limit is not None:
        return max(1, args.limit)
    if args.seed is not None or args.matrix or args.paired or args.era or args.status:
        return 1
    return 3


def build_jobs(args, extracted_palettes):
    palette_pool = {}
    if args.colors:
        palette_pool["custom"] = {
            "colors": [c.strip() for c in args.colors.split(",")],
            "proportions": None,
            "beta": args.beta,
            "default_type": "fractal",
        }
    elif args.from_examples:
        for k, v in extracted_palettes.items():
            palette_pool[k] = {
                "colors": v["colors"],
                "proportions": v["proportions"],
                "beta": v["beta"] if args.match_beta else args.beta,
                "default_type": "dualtex",
            }
    else:
        filtered = filter_palettes(era=args.era, status=args.status)
        for k, spec in filtered.items():
            palette_pool[k] = {
                "colors": spec.colors,
                "proportions": spec.proportions,
                "beta": args.beta,
                "default_type": spec.default_type,
            }
        for k, v in extracted_palettes.items():
            palette_pool[k] = {
                "colors": v["colors"],
                "proportions": v["proportions"],
                "beta": v["beta"] if args.match_beta else args.beta,
                "default_type": "dualtex",
            }

    if not palette_pool:
        print("Error: No palettes matched the requested filters.")
        sys.exit(1)

    limit = _resolve_limit(args)
    base_seed = args.seed if args.seed is not None else secrets.randbits(31)
    jobs = []
    seed_offset = 0

    def _make_cfg(ptype, key, p_entry, ee, gr, wt, ov, cs):
        nonlocal seed_offset
        cfg = CamoConfig(
            pattern_type=ptype,
            preset_name=key,
            palette_colors=p_entry["colors"],
            proportions=p_entry["proportions"],
            size=args.size,
            tile=max(1, args.tile),
            scale=args.scale,
            beta=p_entry["beta"],
            edge_enhance=ee,
            edge_width=args.edge_width,
            edge_offset=args.edge_offset,
            countershade=cs,
            outline=max(0, args.outline),
            grain=gr,
            wet=wt,
            overlay=ov,
            overlay_color=args.overlay_color,
            evaluate=args.evaluate,
            seed=base_seed + seed_offset,
        )
        seed_offset += 1
        return cfg

    # Mode 1: Paired historical batch (--paired, or --era/--status without --preset/--matrix)
    if args.paired or ((args.era or args.status) and not args.preset and not args.matrix):
        for key, p_entry in palette_pool.items():
            ptype = args.type or p_entry["default_type"]
            for _ in range(limit):
                jobs.append(_make_cfg(ptype, key, p_entry, args.edge_enhance, args.grain, args.wet, args.overlay, args.countershade))
        return jobs

    # Mode 2: Standard single-preset (or --from_examples / --colors)
    if not args.matrix:
        if args.colors:
            keys = ["custom"]
        elif args.from_examples:
            keys = list(palette_pool.keys())
        else:
            chosen = args.preset or "marpat_woodland"
            if chosen not in palette_pool:
                print(f"Error: Preset '{chosen}' not found in active catalog.")
                sys.exit(1)
            keys = [chosen]

        for key in keys:
            p_entry = palette_pool[key]
            ptype = args.type or p_entry["default_type"]
            for _ in range(limit):
                jobs.append(_make_cfg(ptype, key, p_entry, args.edge_enhance, args.grain, args.wet, args.overlay, args.countershade))
        return jobs

    # Mode 3: Matrix sweep (types x palettes; optional --sweep_modifiers)
    types = [args.type] if args.type else sorted(GENERATOR_REGISTRY.keys())
    if args.preset:
        if args.preset not in palette_pool:
            print(f"Error: Preset '{args.preset}' not found.")
            sys.exit(1)
        keys = [args.preset]
    else:
        keys = list(palette_pool.keys())

    if args.sweep_modifiers:
        mod_combos = list(itertools.product(
            [False, True],       # edge_enhance
            [False, True],       # grain
            [False, True],       # wet
            OVERLAY_MODES,       # overlay
            COUNTERSHADE_MODES,  # countershade
        ))
    else:
        mod_combos = [(args.edge_enhance, args.grain, args.wet, args.overlay, args.countershade)]

    for ptype, key, (ee, gr, wt, ov, cs) in itertools.product(types, keys, mod_combos):
        p_entry = palette_pool[key]
        for _ in range(limit):
            jobs.append(_make_cfg(ptype, key, p_entry, ee, gr, wt, ov, cs))
    return jobs


def main():
    args = build_parser().parse_args()

    if args.benchmark:
        from .benchmark import run_benchmark
        run_benchmark(
            examples_dir=args.examples_dir,
            candidates_dir=args.candidates,
            silhouette=args.silhouette,
            trials_per_pair=args.trials,
            top_k=args.top,
            blur_sigma=args.distance_blur,
            seed=args.seed if args.seed is not None else 42,
        )
        return

    if args.interactive:
        from .interactive import run_interactive_wizard
        args = run_interactive_wizard()

    os.makedirs("output", exist_ok=True)

    extracted = {}
    if args.from_examples or (args.preset and args.preset.startswith("ex_")):
        extracted = load_example_palettes(args.examples_dir, k=args.extract_colors)
        if args.from_examples and not extracted:
            sys.exit(0)

    jobs = build_jobs(args, extracted)
    if len(jobs) > args.max_matrix and not args.dry_run:
        print(f"Planned renders ({len(jobs)}) exceeds --max_matrix ({args.max_matrix}). "
              f"Narrow with --era/--status/--type or pass --max_matrix {len(jobs)}.")
        sys.exit(1)

    if args.dry_run:
        print(f"Dry run: {len(jobs)} total renders planned.")
        for i, job in enumerate(jobs[:40], 1):
            print(f"  [{i}/{len(jobs)}] type={job.pattern_type} preset={job.preset_name} tag={job.mod_tag()} seed={job.seed}")
        if len(jobs) > 40:
            print(f"  ... ({len(jobs) - 40} more)")
        sys.exit(0)

    records = []
    if len(jobs) == 1 or args.workers <= 1:
        for i, job in enumerate(jobs, 1):
            rec = render_and_save(job)
            records.append(rec)
            print(f"[{i}/{len(jobs)}] Generated {rec['filename']} (seed={rec['seed']})")
            if rec["metrics"]:
                print(format_report(rec["metrics"]))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(render_and_save, job): job for job in jobs}
            for i, fut in enumerate(as_completed(futures), 1):
                rec = fut.result()
                records.append(rec)
                print(f"[{i}/{len(jobs)}] Generated {rec['filename']} (seed={rec['seed']})")
                if rec["metrics"]:
                    print(format_report(rec["metrics"]))

    append_manifest(records)
    print(f"Logged {len(records)} render(s) to output/manifest.jsonl")
