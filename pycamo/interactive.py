import argparse
import os
import re
import sys

from .generators import GENERATOR_REGISTRY
from .palettes import PALETTE_CATALOG, filter_palettes

COUNTERSHADE_MODES = ["none", "cloudy", "sunny"]
OVERLAY_MODES = ["none", "grid", "rain"]
HEX_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")

USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None

# ANSI helpers
RESET = "\033[0m" if USE_COLOR else ""
BOLD = "\033[1m" if USE_COLOR else ""
DIM = "\033[2m" if USE_COLOR else ""


def _fg(hex_code: str) -> str:
    if not USE_COLOR:
        return ""
    h = hex_code.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"\033[38;2;{r};{g};{b}m"


def _bg(hex_code: str) -> str:
    if not USE_COLOR:
        return ""
    h = hex_code.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"\033[48;2;{r};{g};{b}m"


# Tactical UI theme colors
C_ACCENT = _fg("#8D9967")   # Sage green
C_OLIVE = _fg("#5E7147")    # Woodland olive
C_SAND = _fg("#C4B59B")     # Desert sand
C_MUTED = _fg("#7A7E78")    # Slate grey
C_WARN = _fg("#D98D63")     # Ochre warning
C_OK = _fg("#819359")       # Confirm green


def _swatch_bar(hex_colors, block_width=3) -> str:
    """Renders live 24-bit TrueColor swatch blocks for a list of hex colors."""
    if not USE_COLOR:
        return "[" + ", ".join(hex_colors) + "]"
    blocks = "".join(f"{_bg(c)}{' ' * block_width}{RESET}" for c in hex_colors)
    return f"{C_MUTED}│{RESET}{blocks}{C_MUTED}│{RESET}"


def _print_banner():
    art = [
        r" ██████╗ ██╗   ██╗ ██████╗ █████╗ ███╗   ███╗ ██████╗ ",
        r" ██╔══██╗╚██╗ ██╔╝██╔════╝██╔══██╗████╗ ████║██╔═══██╗",
        r" ██████╔╝ ╚████╔╝ ██║     ███████║██╔████╔██║██║   ██║",
        r" ██╔═══╝   ╚██╔╝  ██║     ██╔══██║██║╚██╔╝██║██║   ██║",
        r" ██║        ██║   ╚██████╗██║  ██║██║ ╚═╝ ██║╚██████╔╝",
        r" ╚═╝        ╚═╝    ╚═════╝╚═╝  ╚═╝╚═╝     ╚═╝ ╚═════╝ ",
    ]
    # M81-inspired shades mapped deterministically across the banner characters
    camo_shades = ["#5E7147", "#8D9967", "#6B4E31", "#C4B59B", "#4A5D44"]

    print()
    for row_idx, line in enumerate(art):
        if not USE_COLOR:
            print(line)
            continue
        out = []
        for col_idx, ch in enumerate(line):
            if ch == " ":
                out.append(" ")
            elif ch in ("╔", "╗", "╚", "╝", "═", "║"):
                out.append(f"{C_MUTED}{ch}{RESET}")
            else:
                # Deterministic blotch hash so the logo itself looks camouflaged
                shade = camo_shades[((col_idx // 5) + (row_idx * 2) + (col_idx // 13)) % len(camo_shades)]
                out.append(f"{_fg(shade)}{ch}{RESET}")
        print("".join(out))

    print(f" {C_MUTED}──────────────────────────────────────────────────────{RESET}")
    print(f" {BOLD}{C_SAND}INTERACTIVE CAMOUFLAGE BUILDER{RESET}  {C_MUTED}│  26 Engines · 73 Presets{RESET}")
    print(f" {C_MUTED}Press Enter to accept defaults · Ctrl+C to abort{RESET}")


def _section(num: int, title: str):
    bar_len = max(4, 46 - len(title))
    print(f"\n{C_OLIVE}┌─[{RESET}{BOLD}{C_SAND}{num}{RESET}{C_OLIVE}]─ {BOLD}{C_ACCENT}{title.upper()}{RESET} {C_OLIVE}{'─' * bar_len}{RESET}")


def _prompt_choice(title, options, default_idx=0, labels=None):
    print(f" {BOLD}{title}{RESET}")
    for idx, opt in enumerate(options, 1):
        display = labels[idx - 1] if labels else opt
        if (idx - 1) == default_idx:
            badge = f"{BOLD}{C_ACCENT}[{idx:>2}]{RESET}"
            suffix = f" {C_SAND}◀ default{RESET}"
        else:
            badge = f"{C_MUTED}[{idx:>2}]{RESET}"
            suffix = ""
        print(f"  {badge} {display}{suffix}")

    while True:
        raw = input(f" {C_ACCENT}▸{RESET} Choose [1-{len(options)}] {C_MUTED}(Enter = {default_idx + 1}){RESET}: ").strip()
        if not raw:
            return options[default_idx]
        if raw.isdigit():
            pos = int(raw) - 1
            if 0 <= pos < len(options):
                return options[pos]
        if raw in options:
            return raw
        print(f"  {C_WARN}✗ Invalid selection. Enter 1-{len(options)} or an exact name.{RESET}")


def _prompt_yes_no(question, default=False):
    hint = f"{BOLD}{C_OK}Y{RESET}{C_MUTED}/n{RESET}" if default else f"{C_MUTED}y/{RESET}{BOLD}{C_SAND}N{RESET}"
    while True:
        raw = input(f" {C_ACCENT}▸{RESET} {question} [{hint}]: ").strip().lower()
        if not raw:
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print(f"  {C_WARN}✗ Please enter y or n.{RESET}")


def _prompt_int(question, default, min_val=0):
    while True:
        raw = input(f" {C_ACCENT}▸{RESET} {question} {C_MUTED}[{default}]{RESET}: ").strip()
        if not raw:
            return default
        try:
            val = int(raw)
            if val >= min_val:
                return val
            print(f"  {C_WARN}✗ Value must be at least {min_val}.{RESET}")
        except ValueError:
            print(f"  {C_WARN}✗ Please enter a valid integer.{RESET}")


def _prompt_float(question, default, min_val=0.1):
    while True:
        raw = input(f" {C_ACCENT}▸{RESET} {question} {C_MUTED}[{default}]{RESET}: ").strip()
        if not raw:
            return default
        try:
            val = float(raw)
            if val >= min_val:
                return val
            print(f"  {C_WARN}✗ Value must be at least {min_val}.{RESET}")
        except ValueError:
            print(f"  {C_WARN}✗ Please enter a valid number.{RESET}")


def _prompt_hex_list():
    while True:
        raw = input(f" {C_ACCENT}▸{RESET} Hex colors {C_MUTED}(e.g. #1C1C1C,#263E31,#8D9967){RESET}: ").strip()
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if len(parts) >= 2 and all(HEX_RE.match(p) for p in parts):
            cleaned = [p if p.startswith("#") else f"#{p}" for p in parts]
            print(f"   {C_OK}✓ Palette preview:{RESET} {_swatch_bar(cleaned, block_width=4)}")
            return ",".join(cleaned)
        print(f"  {C_WARN}✗ Provide at least 2 valid 6-digit hex colors separated by commas.{RESET}")


def _prompt_optional_hex(question):
    while True:
        raw = input(f" {C_ACCENT}▸{RESET} {question} {C_MUTED}(Enter = #141414){RESET}: ").strip()
        if not raw:
            return None
        if HEX_RE.match(raw):
            hx = raw if raw.startswith("#") else f"#{raw}"
            print(f"   {C_OK}✓ Overlay color:{RESET} {_swatch_bar([hx], block_width=4)} {hx}")
            return hx
        print(f"  {C_WARN}✗ Enter a valid 6-digit hex color (e.g. #202020) or press Enter.{RESET}")


def _build_equivalent_command(ns):
    cmd = ["python", "camo.py"]
    if ns.colors:
        cmd += ["--type", ns.type, "--colors", f'"{ns.colors}"']
    elif ns.from_examples:
        cmd += ["--type", ns.type, "--from_examples", "--examples_dir", ns.examples_dir, "--extract_colors", str(ns.extract_colors)]
        if ns.match_beta:
            cmd.append("--match_beta")
    else:
        cmd += ["--preset", ns.preset]
        spec = PALETTE_CATALOG.get(ns.preset)
        if not spec or ns.type != spec.default_type:
            cmd += ["--type", ns.type]

    if ns.size != 1024:
        cmd += ["--size", str(ns.size)]
    if ns.tile != 1:
        cmd += ["--tile", str(ns.tile)]
    if abs(ns.scale - 1.0) > 1e-3:
        cmd += ["--scale", str(ns.scale)]
    if ns.type in ("fractal", "dualtex", "digital", "type21") and not ns.match_beta and ns.beta != 1.1:
        cmd += ["--beta", str(ns.beta)]
    if ns.edge_enhance:
        cmd += ["--edge_enhance", "--edge_width", str(ns.edge_width), "--edge_offset", str(ns.edge_offset)]
    if ns.outline > 0:
        cmd += ["--outline", str(ns.outline)]
    if ns.grain:
        cmd.append("--grain")
    if ns.wet:
        cmd.append("--wet")
    if ns.countershade != "none":
        cmd += ["--countershade", ns.countershade]
    if ns.overlay != "none":
        cmd += ["--overlay", ns.overlay]
        if ns.overlay_color:
            cmd += ["--overlay_color", f'"{ns.overlay_color}"']
    if ns.evaluate:
        cmd.append("--evaluate")
    if ns.seed is not None:
        cmd += ["--seed", str(ns.seed)]
    if ns.limit != 1 or ns.seed is None:
        cmd += ["--limit", str(ns.limit)]
    return " ".join(cmd)


def _print_summary_card(ns, equiv_cmd):
    print(f"\n{C_OLIVE}── {BOLD}{C_SAND}SUMMARY{RESET} {C_OLIVE}{'─' * 45}{RESET}")

    if ns.colors:
        swatch = _swatch_bar([c.strip() for c in ns.colors.split(",")], block_width=3)
        palette_desc = f"custom {swatch}"
    elif ns.from_examples:
        palette_desc = f"extracted from {ns.examples_dir}/ ({ns.extract_colors} colors)"
    else:
        spec = PALETTE_CATALOG[ns.preset]
        palette_desc = f"{ns.preset} {_swatch_bar(spec.colors, block_width=3)}"

    print(f"  {C_MUTED}Pattern:{RESET}  {BOLD}{ns.type}{RESET}  {C_MUTED}│  Scale:{RESET} {ns.scale}x  {C_MUTED}│  Tile:{RESET} {ns.tile}x{ns.tile} ({ns.size}px)")
    print(f"  {C_MUTED}Palette:{RESET}  {palette_desc}")
    print(f"  {C_MUTED}Command:{RESET}  {C_ACCENT}{equiv_cmd}{RESET}\n")

def run_interactive_wizard():
    """Walks the user through configuring a render and returns an argparse.Namespace."""
    _print_banner()

    try:
        # 1. Color Source
        _section(1, "Color Palette Source")
        color_source = _prompt_choice(
            "Select palette source:",
            ["preset", "examples", "custom"],
            default_idx=0,
            labels=[
                "Built-in historical / custom preset (browse by era)",
                "Extract palettes from reference photos (examples/)",
                "Enter custom hex colors",
            ],
        )

        preset = None
        colors = None
        from_examples = False
        examples_dir = "examples"
        extract_colors = 4
        match_beta = False
        suggested_type = "fractal"

        if color_source == "preset":
            era_choice = _prompt_choice(
                "Filter by historical era:",
                ["all", "ww1", "ww2", "cold_war", "modern", "prototype", "custom"],
                default_idx=0,
                labels=[
                    "All palettes (73)",
                    "WWI & Interwar (1914-1938)",
                    "World War II (1939-1945)",
                    "Cold War (1946-1990)",
                    "Modern (1991-2026)",
                    "Unadopted Prototypes & Trials",
                    "Custom pycamo Originals",
                ],
            )
            if era_choice == "all":
                subset = PALETTE_CATALOG
            elif era_choice == "prototype":
                subset = filter_palettes(status="prototype")
            else:
                subset = filter_palettes(era=era_choice)

            preset_names = list(subset.keys())
            preset_labels = [
                f"{_swatch_bar(spec.colors, block_width=2)} {BOLD}{name:<21}{RESET} "
                f"{C_MUTED}[{spec.country}, {spec.years}]{RESET} {C_OLIVE}→ {spec.default_type}{RESET}"
                for name, spec in subset.items()
            ]
            default_pre = preset_names.index("marpat_woodland") if "marpat_woodland" in preset_names else 0
            preset = _prompt_choice("Select preset palette:", preset_names, default_idx=default_pre, labels=preset_labels)
            suggested_type = subset[preset].default_type
        elif color_source == "examples":
            from_examples = True
            raw_dir = input(f" {C_ACCENT}▸{RESET} Examples directory {C_MUTED}[examples]{RESET}: ").strip()
            examples_dir = raw_dir or "examples"
            extract_colors = _prompt_int("Colors to extract per image", default=4, min_val=2)
            suggested_type = "dualtex"
        else:
            colors = _prompt_hex_list()

        # 2. Pattern Algorithm
        _section(2, "Pattern Algorithm")
        patterns = sorted(GENERATOR_REGISTRY.keys())
        default_pat = patterns.index(suggested_type) if suggested_type in patterns else 0
        pattern_type = _prompt_choice("Select generator:", patterns, default_idx=default_pat)

        if from_examples and pattern_type in ("fractal", "dualtex", "digital", "type21"):
            match_beta = _prompt_yes_no("Match spectral slope (beta) to each photo?", default=True)

        beta = 1.1
        if pattern_type in ("fractal", "dualtex", "digital", "type21") and not match_beta:
            beta = _prompt_float("Spectral slope beta (natural scenes ~1.1)", default=1.1, min_val=0.3)

        # 3. Layout & Scale
        _section(3, "Layout & Scale")
        size = _prompt_int("Base tile size in pixels", default=1024, min_val=64)
        tile = _prompt_int("Tile repeat grid NxN (1 = 1x1 print-ready, 3 = 3x3 preview)", default=1, min_val=1)
        scale = _prompt_float("Feature scale multiplier (0.6 = finer, 1.0 = normal, 1.5 = larger)", default=1.0, min_val=0.25)
        limit = _prompt_int("Number of variations to generate", default=1, min_val=1)
        raw_seed = input(f" {C_ACCENT}▸{RESET} Fixed random seed {C_MUTED}(Enter = random){RESET}: ").strip()
        seed = int(raw_seed) if raw_seed.isdigit() else None

        # 4. Modifiers
        _section(4, "Perceptual Modifiers")
        edge_enhance = _prompt_yes_no("Apply CIE Lab edge enhancement (Sharman & Lovell)?", default=False)
        edge_width = 30
        edge_offset = 38.0
        if edge_enhance:
            edge_width = _prompt_int("  Edge ramp width (px at 1024px)", default=30, min_val=2)
            edge_offset = _prompt_float("  Luminance offset (Lab L* units)", default=38.0, min_val=1.0)

        outline = 0
        if _prompt_yes_no("Draw dark outlines around shapes?", default=False):
            outline = _prompt_int("  Outline thickness (px at 1024px)", default=6, min_val=1)

        grain = _prompt_yes_no("Add subtle fabric micro-grain & twill weave?", default=False)
        wet = _prompt_yes_no("Simulate wet-fabric darkening (~22% Lab L* drop)?", default=False)
        countershade = _prompt_choice(
            "Countershading (Cuthill et al.):",
            COUNTERSHADE_MODES,
            default_idx=0,
            labels=["none", "cloudy (smooth diffuse gradient)", "sunny (sharp overhead transition)"],
        )
        overlay = _prompt_choice("Seamless geometric overlay:", OVERLAY_MODES, default_idx=0)
        overlay_color = _prompt_optional_hex("Overlay hex color") if overlay != "none" else None

        # 5. Evaluation
        _section(5, "Quantitative Evaluation")
        evaluate = _prompt_yes_no("Print metrics (beta, FTS saliency, D_B, lacunarity)?", default=True)

        ns = argparse.Namespace(
            interactive=True,
            type=pattern_type,
            preset=preset,
            era=None,
            status=None,
            colors=colors,
            examples_dir=examples_dir,
            from_examples=from_examples,
            extract_colors=extract_colors,
            match_beta=match_beta,
            size=size,
            tile=tile,
            scale=scale,
            beta=beta,
            edge_enhance=edge_enhance,
            edge_width=edge_width,
            edge_offset=edge_offset,
            outline=outline,
            grain=grain,
            wet=wet,
            countershade=countershade,
            overlay=overlay,
            overlay_color=overlay_color,
            evaluate=evaluate,
            seed=seed,
            limit=limit,
            paired=False,
            matrix=False,
            sweep_modifiers=False,
            max_matrix=100000,
            workers=max(1, (os.cpu_count() or 2) - 1),
            dry_run=False,
            benchmark=False,
        )

        equiv_cmd = _build_equivalent_command(ns)
        _print_summary_card(ns, equiv_cmd)

        if not _prompt_yes_no("Generate now?", default=True):
            print(f"{C_WARN}Cancelled.{RESET}")
            sys.exit(0)

        return ns

    except (KeyboardInterrupt, EOFError):
        print(f"\n{C_WARN}Cancelled.{RESET}")
        sys.exit(0)