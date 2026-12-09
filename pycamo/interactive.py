import argparse
import os
import re
import sys

from .generators import GENERATOR_REGISTRY
from .palettes import PALETTES

COUNTERSHADE_MODES = ["none", "cloudy", "sunny"]
HEX_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")


def _prompt_choice(title, options, default_idx=0, labels=None):
    """Displays a numbered menu and accepts either an index or option name."""
    print(f"\n{title}")
    for idx, opt in enumerate(options, 1):
        display = labels[idx - 1] if labels else opt
        marker = " (default)" if (idx - 1) == default_idx else ""
        print(f"  [{idx:>2}] {display}{marker}")

    while True:
        raw = input(f"Choose [1-{len(options)}] (Enter for {default_idx + 1}): ").strip()
        if not raw:
            return options[default_idx]
        if raw.isdigit():
            pos = int(raw) - 1
            if 0 <= pos < len(options):
                return options[pos]
        if raw in options:
            return raw
        print(f"  Invalid selection. Enter a number 1-{len(options)} or an exact name.")


def _prompt_yes_no(question, default=False):
    hint = "Y/n" if default else "y/N"
    while True:
        raw = input(f"{question} [{hint}]: ").strip().lower()
        if not raw:
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print("  Please enter y or n.")


def _prompt_int(question, default, min_val=1):
    while True:
        raw = input(f"{question} [{default}]: ").strip()
        if not raw:
            return default
        try:
            val = int(raw)
            if val >= min_val:
                return val
            print(f"  Value must be at least {min_val}.")
        except ValueError:
            print("  Please enter a valid integer.")


def _prompt_float(question, default, min_val=0.1):
    while True:
        raw = input(f"{question} [{default}]: ").strip()
        if not raw:
            return default
        try:
            val = float(raw)
            if val >= min_val:
                return val
            print(f"  Value must be at least {min_val}.")
        except ValueError:
            print("  Please enter a valid number.")


def _prompt_hex_list():
    while True:
        raw = input("Enter comma-separated hex colors (e.g. #1C1C1C,#263E31,#8D9967): ").strip()
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if len(parts) >= 2 and all(HEX_RE.match(p) for p in parts):
            return ",".join(p if p.startswith("#") else f"#{p}" for p in parts)
        print("  Provide at least 2 valid 6-digit hex colors separated by commas.")


def _prompt_optional_hex(question):
    while True:
        raw = input(f"{question} (Enter for default #141414): ").strip()
        if not raw:
            return None
        if HEX_RE.match(raw):
            return raw if raw.startswith("#") else f"#{raw}"
        print("  Enter a valid 6-digit hex color (e.g. #202020) or press Enter.")


def _build_equivalent_command(ns):
    cmd = ["python", "camo.py", "--type", ns.type]
    if ns.colors:
        cmd += ["--colors", f'"{ns.colors}"']
    elif ns.from_examples:
        cmd += ["--from_examples", "--examples_dir", ns.examples_dir, "--extract_colors", str(ns.extract_colors)]
        if ns.match_beta:
            cmd.append("--match_beta")
    else:
        cmd += ["--preset", ns.preset]

    if ns.size != 1024:
        cmd += ["--size", str(ns.size)]
    if ns.single:
        cmd.append("--single")
    if ns.type in ("fractal", "dualtex") and not ns.match_beta and ns.beta != 1.1:
        cmd += ["--beta", str(ns.beta)]
    if ns.edge_enhance:
        cmd += ["--edge_enhance", "--edge_width", str(ns.edge_width), "--edge_offset", str(ns.edge_offset)]
    if ns.countershade != "none":
        cmd += ["--countershade", ns.countershade]
    if ns.no_outline:
        cmd.append("--no_outline")
    if ns.modulation:
        cmd.append("--modulation")
    if ns.grid:
        cmd.append("--grid")
    if ns.rain:
        cmd.append("--rain")
    if ns.grid_color:
        cmd += ["--grid_color", f'"{ns.grid_color}"']
    if ns.evaluate:
        cmd.append("--evaluate")
    if ns.seed is not None:
        cmd += ["--seed", str(ns.seed)]
    cmd += ["--limit", str(ns.limit)]
    return " ".join(cmd)


def run_interactive_wizard():
    """Walks the user through configuring a render and returns an argparse.Namespace."""
    print("\n=== pycamo Interactive Builder ===")
    print("Press Enter at any prompt to accept the default. Ctrl+C to cancel.")

    try:
        # 1. Pattern type
        patterns = sorted(GENERATOR_REGISTRY.keys())
        default_pat = patterns.index("fractal") if "fractal" in patterns else 0
        pattern_type = _prompt_choice("1. Pattern Algorithm:", patterns, default_idx=default_pat)

        # 2. Color source
        color_source = _prompt_choice(
            "2. Color Palette Source:",
            ["preset", "examples", "custom"],
            default_idx=0,
            labels=[
                "Built-in preset palette",
                "Extract palettes from reference photos (examples/)",
                "Enter custom hex colors",
            ],
        )

        preset = "marpat_woodland"
        colors = None
        from_examples = False
        examples_dir = "examples"
        extract_colors = 4
        match_beta = False

        if color_source == "preset":
            preset_names = list(PALETTES.keys())
            preset_labels = [f"{name:<16} ({len(cols)} colors: {', '.join(cols)})" for name, cols in PALETTES.items()]
            default_pre = preset_names.index("marpat_woodland") if "marpat_woodland" in preset_names else 0
            preset = _prompt_choice("   Select Preset Palette:", preset_names, default_idx=default_pre, labels=preset_labels)
        elif color_source == "examples":
            from_examples = True
            raw_dir = input("   Examples directory [examples]: ").strip()
            examples_dir = raw_dir or "examples"
            extract_colors = _prompt_int("   Colors to extract per image", default=4, min_val=2)
            if pattern_type in ("fractal", "dualtex"):
                match_beta = _prompt_yes_no("   Match fractal 1/f slope (beta) to each photo?", default=True)
        else:
            colors = _prompt_hex_list()

        # 3. Spectral slope (only when relevant)
        beta = 1.1
        if pattern_type in ("fractal", "dualtex") and not match_beta:
            beta = _prompt_float("\n3. Spectral slope beta (natural scenes ~1.1)", default=1.1, min_val=0.3)

        # 4. Layout & Output
        print("\n4. Layout & Output:")
        size = _prompt_int("   Base tile size in pixels", default=1024, min_val=64)
        repeat_3x3 = _prompt_yes_no("   Tile seamlessly across a 3x3 grid?", default=True)
        limit = _prompt_int("   Number of variations to generate", default=1, min_val=1)
        raw_seed = input("   Fixed random seed (Enter for random): ").strip()
        seed = int(raw_seed) if raw_seed.isdigit() else None

        # 5. Perceptual Modifiers
        print("\n5. Modifiers:")
        edge_enhance = _prompt_yes_no("   Apply CIE Lab edge enhancement (Sharman & Lovell)?", default=False)
        edge_width = 30
        edge_offset = 38.0
        if edge_enhance:
            edge_width = _prompt_int("     Edge ramp width (px)", default=30, min_val=2)
            edge_offset = _prompt_float("     Luminance offset (Lab L* units)", default=38.0, min_val=1.0)

        no_outline = False
        if not edge_enhance and pattern_type not in ("fractal", "dualtex", "dazzle", "digital"):
            use_outline = _prompt_yes_no("   Draw dark outlines around shapes?", default=True)
            no_outline = not use_outline

        countershade = _prompt_choice(
            "   Countershading (Cuthill et al.):",
            COUNTERSHADE_MODES,
            default_idx=0,
            labels=["none", "cloudy (smooth diffuse gradient)", "sunny (sharp overhead transition)"],
        )
        modulation = _prompt_yes_no("   Add digital luminance noise modulation?", default=False)
        grid = _prompt_yes_no("   Overlay CV occlusion grid?", default=False)
        rain = _prompt_yes_no("   Overlay Splittertarn rain streaks?", default=False)
        grid_color = _prompt_optional_hex("   Grid/rain overlay color") if (grid or rain) else None

        # 6. Evaluation
        evaluate = _prompt_yes_no("\n6. Print quantitative evaluation metrics (beta, FTS saliency, D_B, lacunarity)?", default=True)

        ns = argparse.Namespace(
            interactive=True,
            type=pattern_type,
            preset=preset,
            colors=colors,
            examples_dir=examples_dir,
            from_examples=from_examples,
            extract_colors=extract_colors,
            match_beta=match_beta,
            size=size,
            single=not repeat_3x3,
            beta=beta,
            edge_enhance=edge_enhance,
            edge_width=edge_width,
            edge_offset=edge_offset,
            countershade=countershade,
            no_outline=no_outline,
            modulation=modulation,
            grid=grid,
            grid_color=grid_color,
            rain=rain,
            evaluate=evaluate,
            seed=seed,
            limit=limit,
            matrix=False,
            max_matrix=100000,
            workers=max(1, (os.cpu_count() or 2) - 1),
            dry_run=False,
        )

        equiv_cmd = _build_equivalent_command(ns)
        print("\nEquivalent CLI command:")
        print(f"  {equiv_cmd}\n")

        if not _prompt_yes_no("Generate now?", default=True):
            print("Cancelled.")
            sys.exit(0)

        return ns

    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        sys.exit(0)
