import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import os
import secrets
import sys

from .generators import GENERATOR_REGISTRY
from .metrics import format_report
from .palettes import PALETTES, load_example_palettes
from .pipeline import CamoConfig, append_manifest, render_and_save

COUNTERSHADE_MODES = ["none", "cloudy", "sunny"]


def build_parser():
    parser = argparse.ArgumentParser(description="pycamo v2 — Modular, deterministic camouflage generator.")
    parser.add_argument("-i", "--interactive", action="store_true",
                        help="Launch interactive guided prompt instead of passing flags.")
    parser.add_argument("--type", default="fractal", choices=sorted(GENERATOR_REGISTRY.keys()),
                        help="Camouflage algorithm.")
    parser.add_argument("--preset", default="marpat_woodland",
                        help="Preset palette name (or extracted example name).")
    parser.add_argument("--colors", help="Comma-separated hex colors (overwrites preset).")
    parser.add_argument("--examples_dir", default="examples",
                        help="Directory of reference photos for CIE Lab palette extraction.")
    parser.add_argument("--from_examples", action="store_true",
                        help="Extract palettes from --examples_dir and generate patterns for them.")
    parser.add_argument("--extract_colors", type=int, default=4,
                        help="Number of dominant colors to extract per example image.")
    parser.add_argument("--match_beta", action="store_true",
                        help="With --from_examples, match fractal/dualtex beta to each photo's 1/f slope.")
    parser.add_argument("--size", type=int, default=1024,
                        help="Base tile size in pixels (3x3 output by default).")
    parser.add_argument("--single", action="store_true",
                        help="Output a single 1x1 tile instead of repeating 3x3.")
    parser.add_argument("--beta", type=float, default=1.1,
                        help="1/f^beta spectral slope (natural scenes ~1.08-1.10).")
    parser.add_argument("--edge_enhance", action="store_true",
                        help="Apply CIE Lab edge enhancement (Sharman & Lovell, 2019).")
    parser.add_argument("--edge_width", type=int, default=30)
    parser.add_argument("--edge_offset", type=float, default=38.0)
    parser.add_argument("--countershade", choices=COUNTERSHADE_MODES, default="none",
                        help="Apply illumination-dependent countershading (Cuthill et al., 2016).")
    parser.add_argument("--no_outline", action="store_true")
    parser.add_argument("--modulation", action="store_true")
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--grid_color", help="Grid color (Hex).")
    parser.add_argument("--rain", action="store_true")
    parser.add_argument("--evaluate", action="store_true",
                        help="Compute and print spectral slope, FTS saliency, D_B, and lacunarity.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Base integer seed for deterministic output (auto-generated if omitted).")
    parser.add_argument("--limit", type=int, default=3,
                        help="Number of images per configuration.")
    parser.add_argument("--matrix", action="store_true",
                        help="Sweep every pattern type x palette x modifier combination.")
    parser.add_argument("--max_matrix", type=int, default=100000,
                        help="Safety cap on total matrix renders.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="Parallel worker processes for batch/matrix rendering.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print planned combinations without rendering.")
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


def build_jobs(args, extracted_palettes):
    palette_pool = {}
    if args.colors:
        palette_pool["custom"] = {"colors": [c.strip() for c in args.colors.split(",")], "proportions": None, "beta": args.beta}
    elif args.from_examples:
        for k, v in extracted_palettes.items():
            palette_pool[k] = {"colors": v["colors"], "proportions": v["proportions"], "beta": v["beta"] if args.match_beta else args.beta}
    else:
        for k, v in PALETTES.items():
            palette_pool[k] = {"colors": v, "proportions": None, "beta": args.beta}
        for k, v in extracted_palettes.items():
            palette_pool[k] = {"colors": v["colors"], "proportions": v["proportions"], "beta": v["beta"] if args.match_beta else args.beta}

    base_seed = args.seed if args.seed is not None else secrets.randbits(31)
    jobs = []
    seed_offset = 0

    if not args.matrix:
        if args.colors:
            keys = ["custom"]
        elif args.from_examples:
            keys = list(palette_pool.keys())
        else:
            if args.preset not in palette_pool:
                print(f"Error: Preset '{args.preset}' not found. Available: {', '.join(palette_pool.keys())}")
                sys.exit(1)
            keys = [args.preset]

        for key in keys:
            p = palette_pool[key]
            for _ in range(args.limit):
                jobs.append(CamoConfig(
                    pattern_type=args.type,
                    preset_name=key,
                    palette_colors=p["colors"],
                    proportions=p["proportions"],
                    size=args.size,
                    repeat_3x3=not args.single,
                    beta=p["beta"],
                    edge_enhance=args.edge_enhance,
                    edge_width=args.edge_width,
                    edge_offset=args.edge_offset,
                    countershade=args.countershade,
                    no_outline=args.no_outline,
                    modulation=args.modulation,
                    grid=args.grid,
                    grid_color=args.grid_color,
                    rain=args.rain,
                    evaluate=args.evaluate,
                    seed=base_seed + seed_offset,
                ))
                seed_offset += 1
        return jobs

    # Full Cartesian matrix
    types = sorted(GENERATOR_REGISTRY.keys()) if "--type" not in sys.argv else [args.type]
    mod_domains = [
        [False, True],       # edge_enhance
        [False, True],       # no_outline
        [False, True],       # modulation
        [False, True],       # grid
        [False],       # rain
        [True],       # repeat_3x3
        ["none"],  # countershade
    ]

    for ptype, key, (ee, no_out, mod, grd, rn, rep, cs) in itertools.product(
        types, palette_pool.keys(), itertools.product(*mod_domains)
    ):
        p = palette_pool[key]
        for _ in range(args.limit):
            jobs.append(CamoConfig(
                pattern_type=ptype,
                preset_name=key,
                palette_colors=p["colors"],
                proportions=p["proportions"],
                size=args.size,
                repeat_3x3=rep,
                beta=p["beta"],
                edge_enhance=ee,
                edge_width=args.edge_width,
                edge_offset=args.edge_offset,
                countershade=cs,
                no_outline=no_out,
                modulation=mod,
                grid=grd,
                grid_color=args.grid_color,
                rain=rn,
                evaluate=args.evaluate,
                seed=base_seed + seed_offset,
            ))
            seed_offset += 1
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
    if args.from_examples or args.preset.startswith("ex_"):
        extracted = load_example_palettes(args.examples_dir, k=args.extract_colors)
        if args.from_examples and not extracted:
            sys.exit(0)

    jobs = build_jobs(args, extracted)
    if len(jobs) > args.max_matrix and not args.dry_run:
        print(f"Planned renders ({len(jobs)}) exceeds --max_matrix ({args.max_matrix}). "
              f"Pass --max_matrix {len(jobs)} or --dry_run.")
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
