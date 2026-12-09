import cv2
import json
import os
import numpy as np

from .metrics import measure_spectral_slope
from .palettes import IMAGE_EXTS


# --- TARGET SILHOUETTES ---

def make_silhouette_mask(h, w, kind="torso"):
    """Returns a binary uint8 mask (0 or 255) for the target silhouette."""
    mask = np.zeros((h, w), dtype=np.uint8)
    if kind == "panel":
        mask[:, :] = 255
        return mask

    if kind == "polygon":
        pts = np.array([
            [int(w * 0.15), int(h * 0.05)],
            [int(w * 0.88), int(h * 0.12)],
            [int(w * 0.96), int(h * 0.62)],
            [int(w * 0.72), int(h * 0.96)],
            [int(w * 0.12), int(h * 0.88)],
            [int(w * 0.04), int(h * 0.42)],
        ], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
        return mask

    # Default: "torso" (head + shoulders + upper body)
    cx = w // 2
    head_r = max(4, int(min(w, h) * 0.13))
    head_cy = int(h * 0.17)
    cv2.circle(mask, (cx, head_cy), head_r, 255, -1)

    body = np.array([
        [int(w * 0.36), int(h * 0.28)],
        [int(w * 0.64), int(h * 0.28)],
        [int(w * 0.92), int(h * 0.40)],
        [int(w * 0.96), int(h * 0.78)],
        [int(w * 0.80), int(h * 0.80)],
        [int(w * 0.76), int(h * 0.54)],
        [int(w * 0.74), int(h * 0.98)],
        [int(w * 0.26), int(h * 0.98)],
        [int(w * 0.24), int(h * 0.54)],
        [int(w * 0.20), int(h * 0.80)],
        [int(w * 0.04), int(h * 0.78)],
        [int(w * 0.08), int(h * 0.40)],
    ], dtype=np.int32)
    cv2.fillPoly(mask, [body], 255)
    return mask


# --- IN-SCENE COMPOSITING ---

def composite_target(bg_bgr, camo_bgr, rng, silhouette="torso", scale_frac=0.18,
                     match_lighting=True, blur_sigma=0.0):
    """
    Embeds a cropped sample of camo_bgr into bg_bgr using the requested silhouette.
    Returns (composite_bgr, full_mask_bool, bbox_xywh).
    """
    bg_h, bg_w = bg_bgr.shape[:2]
    target_h = max(48, int(min(bg_h, bg_w) * scale_frac))
    target_w = max(36, int(target_h * (0.72 if silhouette == "torso" else 0.85)))

    margin_x = max(24, int(target_w * 0.4))
    margin_y = max(24, int(target_h * 0.4))
    max_x = max(margin_x + 1, bg_w - target_w - margin_x)
    max_y = max(margin_y + 1, bg_h - target_h - margin_y)

    x0 = int(rng.integers(margin_x, max_x))
    y0 = int(rng.integers(margin_y, max_y))

    # Sample a random region of the candidate camo pattern at target resolution
    ch, cw = camo_bgr.shape[:2]
    if ch >= target_h * 2 and cw >= target_w * 2:
        # Take a random crop sized proportionally so pattern scale stays realistic
        crop_h = min(ch, max(target_h, int(ch * 0.35)))
        crop_w = min(cw, max(target_w, int(cw * 0.35)))
        cy = int(rng.integers(0, ch - crop_h + 1))
        cx = int(rng.integers(0, cw - crop_w + 1))
        patch = cv2.resize(camo_bgr[cy : cy + crop_h, cx : cx + crop_w], (target_w, target_h), interpolation=cv2.INTER_AREA)
    else:
        patch = cv2.resize(camo_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)

    sil_u8 = make_silhouette_mask(target_h, target_w, kind=silhouette)
    sil_bool = sil_u8 > 0

    # Gentle local ambient luminance adaptation (50% blend of mean CIE L* difference)
    if match_lighting:
        bg_roi = bg_bgr[y0 : y0 + target_h, x0 : x0 + target_w]
        bg_lab = cv2.cvtColor(bg_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        pt_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
        l_shift = (float(bg_lab[:, :, 0].mean()) - float(pt_lab[:, :, 0].mean())) * 0.5
        pt_lab[:, :, 0] = np.clip(pt_lab[:, :, 0] + l_shift, 0.0, 255.0)
        patch = cv2.cvtColor(pt_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    # Anti-aliased 1px edge blend into scene
    alpha = cv2.GaussianBlur(sil_u8.astype(np.float32) / 255.0, (3, 3), 0.6)[:, :, None]
    comp = bg_bgr.copy()
    roi = comp[y0 : y0 + target_h, x0 : x0 + target_w].astype(np.float32)
    blended = (patch.astype(np.float32) * alpha) + (roi * (1.0 - alpha))
    comp[y0 : y0 + target_h, x0 : x0 + target_w] = np.clip(blended, 0, 255).astype(np.uint8)

    if blur_sigma > 0.0:
        comp = cv2.GaussianBlur(comp, (0, 0), sigmaX=blur_sigma)

    full_mask = np.zeros((bg_h, bg_w), dtype=bool)
    full_mask[y0 : y0 + target_h, x0 : x0 + target_w] = sil_bool
    return comp, full_mask, (x0, y0, target_w, target_h)


# --- IN-SCENE COMPUTATIONAL METRICS ---

def compute_fts_map(img_bgr):
    """Returns full-resolution Achanta Frequency-Tuned Saliency map (CIE Lab)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] *= 100.0 / 255.0
    lab[:, :, 1] -= 128.0
    lab[:, :, 2] -= 128.0
    mean_vec = lab.mean(axis=(0, 1), keepdims=True)
    blurred = cv2.GaussianBlur(lab, (5, 5), 0)
    return np.linalg.norm(mean_vec - blurred, axis=2)


def compute_gabrat_disruption(gray_img, full_mask, n_angles=8):
    """
    GabRat-inspired edge disruption ratio along the target silhouette:
    Compares Gabor energy perpendicular to the true outline (false edges)
    against energy parallel to the true outline (true boundary).
    Higher values (closer to 1.0) indicate stronger outline disruption.
    """
    mask_u8 = full_mask.astype(np.uint8) * 255
    mask_f = mask_u8.astype(np.float32)
    gx = cv2.Sobel(mask_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(mask_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    boundary = grad_mag > 10.0

    if np.count_nonzero(boundary) < 10:
        return 0.5

    # Build oriented Gabor filter bank
    gray_f = gray_img.astype(np.float32) / 255.0
    thetas = np.linspace(0.0, np.pi, n_angles, endpoint=False)
    energies = np.empty((n_angles, gray_img.shape[0], gray_img.shape[1]), dtype=np.float32)
    for idx, th in enumerate(thetas):
        kern = cv2.getGaborKernel((15, 15), sigma=3.0, theta=float(th), lambd=8.0, gamma=0.5, psi=0.0)
        kern -= kern.mean()
        resp = cv2.filter2D(gray_f, cv2.CV_32F, kern)
        energies[idx] = np.abs(resp)

    # Map each boundary pixel's normal angle (gradient direction) to nearest Gabor bin
    angles = np.mod(np.arctan2(gy[boundary], gx[boundary]), np.pi)
    para_bins = np.floor((angles / np.pi) * n_angles).astype(np.int32) % n_angles
    perp_bins = (para_bins + (n_angles // 2)) % n_angles

    ys, xs = np.nonzero(boundary)
    e_para = energies[para_bins, ys, xs]
    e_perp = energies[perp_bins, ys, xs]
    ratio = e_perp / (e_perp + e_para + 1e-6)
    return float(np.mean(ratio))


def score_composite(comp_bgr, full_mask, bbox):
    """Scores a single composited scene and returns metrics + diagnostic maps."""
    x0, y0, tw, th = bbox
    h, w = comp_bgr.shape[:2]

    # 1. In-scene Achanta FTS Saliency
    fts_map = compute_fts_map(comp_bgr)
    fts_target_max = float(fts_map[full_mask].max())
    fts_target_mean = float(fts_map[full_mask].mean())
    fts_scene_p95 = float(np.percentile(fts_map, 95)) + 1e-6
    fts_ratio = fts_target_max / fts_scene_p95

    # 2. GabRat Edge Disruption
    gray = cv2.cvtColor(comp_bgr, cv2.COLOR_BGR2GRAY)
    gabrat = compute_gabrat_disruption(gray, full_mask)

    # 3. Canny Contour Leak along true silhouette
    edges = cv2.Canny(gray, 60, 150) > 0
    mask_u8 = full_mask.astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    outline_band = (cv2.dilate(mask_u8, k3) - cv2.erode(mask_u8, k3)) > 0
    contour_leak = float(np.count_nonzero(edges & outline_band)) / max(1, np.count_nonzero(outline_band))

    # 4. Local Spectral Slope Mismatch (|delta_beta|)
    pad = max(16, int(min(tw, th) * 0.4))
    sx0, sy0 = max(0, x0 - pad), max(0, y0 - pad)
    sx1, sy1 = min(w, x0 + tw + pad), min(h, y0 + th + pad)
    target_sq = min(tw, th)
    beta_target = measure_spectral_slope(gray[y0 : y0 + target_sq, x0 : x0 + target_sq])
    surr_sq = min(sx1 - sx0, sy1 - sy0)
    beta_surr = measure_spectral_slope(gray[sy0 : sy0 + surr_sq, sx0 : sx0 + surr_sq])
    delta_beta = abs(beta_target - beta_surr)

    # 5. Composite Concealment Score (0-100, higher = harder to detect)
    s_fts = float(np.clip(1.0 - (fts_ratio - 0.5) / 1.5, 0.0, 1.0))
    s_gab = float(np.clip(gabrat / 0.65, 0.0, 1.0))
    s_leak = float(np.clip(1.0 - contour_leak, 0.0, 1.0))
    s_beta = float(np.clip(1.0 - (delta_beta / 0.6), 0.0, 1.0))
    overall = round((0.38 * s_fts + 0.27 * s_gab + 0.20 * s_leak + 0.15 * s_beta) * 100.0, 1)

    metrics = {
        "score": overall,
        "fts_max": round(fts_target_max, 2),
        "fts_mean": round(fts_target_mean, 2),
        "fts_ratio": round(fts_ratio, 3),
        "gabrat": round(gabrat, 3),
        "contour_leak": round(contour_leak, 3),
        "delta_beta": round(delta_beta, 3),
    }
    return metrics, fts_map, edges


# --- DIAGNOSTIC CONTACT SHEET ---

def save_diagnostic_sheet(out_path, comp_bgr, full_mask, fts_map, edges, title, metrics):
    """Saves a 3-panel visual sheet: Composite | FTS Saliency Heatmap | Canny Edge Map."""
    h, w = comp_bgr.shape[:2]
    panel_w = min(560, w)
    panel_h = int(h * (panel_w / float(w)))

    p1 = cv2.resize(comp_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    fts_norm = np.clip((fts_map / (np.percentile(fts_map, 99) + 1e-6)) * 255.0, 0, 255).astype(np.uint8)
    p2 = cv2.applyColorMap(cv2.resize(fts_norm, (panel_w, panel_h), interpolation=cv2.INTER_AREA), cv2.COLORMAP_INFERNO)

    p3 = cv2.cvtColor(cv2.resize((edges.astype(np.uint8) * 255), (panel_w, panel_h), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)

    # Draw true target contour on panels 2 & 3 so panel 1 stays unobstructed
    mask_sm = cv2.resize(full_mask.astype(np.uint8) * 255, (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(mask_sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(p2, contours, -1, (0, 255, 0), 1)
    cv2.drawContours(p3, contours, -1, (0, 255, 0), 1)

    header_h = 46
    canvas = np.full((panel_h + header_h, panel_w * 3, 3), (24, 24, 24), dtype=np.uint8)
    canvas[header_h:, 0:panel_w] = p1
    canvas[header_h:, panel_w : panel_w * 2] = p2
    canvas[header_h:, panel_w * 2 : panel_w * 3] = p3

    summary = (
        f"{title}  |  Score: {metrics['score']:.1f}/100  |  "
        f"FTS Ratio: {metrics['fts_ratio']:.2f}  |  GabRat: {metrics['gabrat']:.2f}  |  "
        f"Contour Leak: {metrics['contour_leak']:.2f}  |  dBeta: {metrics['delta_beta']:.2f}"
    )
    cv2.putText(canvas, summary, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Composite", (10, header_h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Achanta FTS Saliency", (panel_w + 10, header_h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Canny Edges (Green = True Outline)", (panel_w * 2 + 10, header_h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, canvas, [cv2.IMWRITE_PNG_COMPRESSION, 4])


# --- STATIC HTML VISUAL-SEARCH HARNESS ---

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>pycamo — Visual Search Harness</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #111; color: #e6e6e6; display: flex; flex-direction: column; align-items: center; min-height: 100vh; padding: 20px; }
  h1 { font-size: 1.2rem; margin: 0 0 8px; letter-spacing: 0.04em; }
  p { color: #999; font-size: 0.88rem; max-width: 760px; text-align: center; line-height: 1.5; }
  .bar { display: flex; gap: 14px; align-items: center; margin: 12px 0; font-size: 0.9rem; }
  button { background: #263E31; color: #eee; border: 1px solid #4a6b58; padding: 8px 16px; font: inherit; cursor: pointer; }
  button:hover { background: #335442; }
  button.secondary { background: #222; border-color: #444; }
  button.secondary:hover { background: #333; }
  #stage { position: relative; max-width: 92vw; max-height: 76vh; display: none; border: 1px solid #333; cursor: crosshair; }
  #scene { display: block; max-width: 92vw; max-height: 76vh; user-select: none; }
  #feedback { height: 22px; margin-top: 8px; font-size: 0.85rem; color: #8D9967; }
  table { border-collapse: collapse; margin-top: 16px; width: 100%; max-width: 820px; font-size: 0.85rem; }
  th, td { border: 1px solid #333; padding: 8px 10px; text-align: left; }
  th { background: #1c1c1c; }
  #results { display: none; width: 100%; max-width: 820px; }
</style>
</head>
<body>
  <h1>pycamo // Visual Search Benchmark</h1>
  <p id="intro">Click the hidden camouflaged target as fast as you can. Some scenes contain no target—click <b>No Target Present</b> (or press <b>Space</b>) if the scene is empty. Lower detection rate (Pd) and longer search time indicate stronger camouflage.</p>
  <div class="bar">
    <button id="startBtn">Start Visual Search (__COUNT__ Trials)</button>
    <button id="absentBtn" class="secondary" style="display:none;">No Target Present [Space]</button>
    <span id="status"></span>
  </div>
  <div id="stage"><img id="scene" alt="trial scene" draggable="false"></div>
  <div id="feedback"></div>
  <div id="results">
    <h2>Session Results (Ranked by Concealment)</h2>
    <div class="bar">
      <button id="downloadCsv">Download CSV</button>
      <button id="restartBtn" class="secondary">Run Again</button>
    </div>
    <table>
      <thead><tr><th>Pattern</th><th>Trials</th><th>Detected (Pd)</th><th>Mean Search Time (s)</th><th>Misses</th></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
    <p id="faSummary"></p>
  </div>
<script>
const RAW_TRIALS = __TRIALS_JSON__;
let trials = [], idx = 0, t0 = 0, log = [], running = false;

const startBtn = document.getElementById("startBtn");
const absentBtn = document.getElementById("absentBtn");
const stage = document.getElementById("stage");
const scene = document.getElementById("scene");
const statusEl = document.getElementById("status");
const feedback = document.getElementById("feedback");
const resultsEl = document.getElementById("results");

function shuffle(arr) {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function showTrial() {
  if (idx >= trials.length) { finish(); return; }
  const tr = trials[idx];
  statusEl.textContent = `Trial ${idx + 1} / ${trials.length}`;
  scene.onload = () => { t0 = performance.now(); };
  scene.src = tr.img;
}

function record(outcome, rtMs) {
  const tr = trials[idx];
  log.push({ pattern: tr.pattern, bg: tr.bg, hasTarget: tr.hasTarget, outcome, rtSec: +(rtMs / 1000).toFixed(3) });
  feedback.textContent = outcome === "hit" ? `Hit (${(rtMs/1000).toFixed(2)}s)` :
                         outcome === "correct_reject" ? "Correctly rejected empty scene" :
                         outcome === "miss" ? "Target was present (missed)" : "False alarm";
  idx++;
  setTimeout(showTrial, 320);
}

scene.addEventListener("click", (ev) => {
  if (!running) return;
  const rt = performance.now() - t0;
  const tr = trials[idx];
  const r = scene.getBoundingClientRect();
  const nx = (ev.clientX - r.left) / r.width;
  const ny = (ev.clientY - r.top) / r.height;
  if (!tr.hasTarget) { record("false_alarm", rt); return; }
  const [bx, by, bw, bh] = tr.bbox;
  const pad = 0.025;
  const hit = nx >= bx - pad && nx <= bx + bw + pad && ny >= by - pad && ny <= by + bh + pad;
  record(hit ? "hit" : "false_alarm", rt);
});

absentBtn.addEventListener("click", () => {
  if (!running) return;
  const rt = performance.now() - t0;
  record(trials[idx].hasTarget ? "miss" : "correct_reject", rt);
});

window.addEventListener("keydown", (ev) => {
  if (running && ev.code === "Space") { ev.preventDefault(); absentBtn.click(); }
});

function start() {
  trials = shuffle(RAW_TRIALS);
  idx = 0; log = []; running = true;
  resultsEl.style.display = "none";
  startBtn.style.display = "none";
  absentBtn.style.display = "inline-block";
  stage.style.display = "block";
  feedback.textContent = "";
  showTrial();
}

function finish() {
  running = false;
  stage.style.display = "none";
  absentBtn.style.display = "none";
  statusEl.textContent = "Complete";
  resultsEl.style.display = "block";

  const stats = {};
  let emptyTotal = 0, falseAlarms = 0;
  for (const row of log) {
    if (!row.hasTarget) { emptyTotal++; if (row.outcome === "false_alarm") falseAlarms++; continue; }
    if (!stats[row.pattern]) stats[row.pattern] = { n: 0, hits: 0, rts: [] };
    stats[row.pattern].n++;
    if (row.outcome === "hit") { stats[row.pattern].hits++; stats[row.pattern].rts.push(row.rtSec); }
  }

  const rows = Object.entries(stats).map(([pat, s]) => {
    const pd = s.hits / Math.max(1, s.n);
    const meanRt = s.rts.length ? s.rts.reduce((a, b) => a + b, 0) / s.rts.length : null;
    return { pat, n: s.n, pd, meanRt, misses: s.n - s.hits };
  }).sort((a, b) => (a.pd - b.pd) || ((b.meanRt || 99) - (a.meanRt || 99)));

  const tbody = document.getElementById("tbody");
  tbody.innerHTML = rows.map(r =>
    `<tr><td>${r.pat}</td><td>${r.n}</td><td>${(r.pd * 100).toFixed(1)}%</td><td>${r.meanRt !== null ? r.meanRt.toFixed(2) : "—"}</td><td>${r.misses}</td></tr>`
  ).join("");
  document.getElementById("faSummary").textContent =
    `Empty-scene false alarm rate: ${falseAlarms}/${emptyTotal} (${emptyTotal ? ((falseAlarms/emptyTotal)*100).toFixed(1) : "0.0"}%)`;
}

document.getElementById("downloadCsv").addEventListener("click", () => {
  const header = "pattern,background,has_target,outcome,rt_sec\\n";
  const body = log.map(r => `${r.pattern},${r.bg},${r.hasTarget},${r.outcome},${r.rtSec}`).join("\\n");
  const blob = new Blob([header + body], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "pycamo_visual_search.csv";
  a.click();
});

startBtn.addEventListener("click", start);
document.getElementById("restartBtn").addEventListener("click", start);
</script>
</body>
</html>
"""


def write_visual_search_html(bench_dir, html_trials):
    html = HTML_TEMPLATE.replace("__COUNT__", str(len(html_trials))).replace(
        "__TRIALS_JSON__", json.dumps(html_trials)
    )
    html_path = os.path.join(bench_dir, "visual_search.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    return html_path


# --- BENCHMARK RUNNER ---

def _list_images(directory):
    if not os.path.isdir(directory):
        return []
    return sorted(
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, f))
        and os.path.splitext(f)[1].lower() in IMAGE_EXTS
        and not f.startswith(".")
    )


def run_benchmark(examples_dir="examples", candidates_dir="output", silhouette="torso",
                  trials_per_pair=5, top_k=5, blur_sigma=0.0, seed=42):
    bg_paths = _list_images(examples_dir)
    cand_paths = _list_images(candidates_dir)

    if not bg_paths:
        print(f"No background photos found in '{examples_dir}/'. Add environment photos first.")
        return
    if not cand_paths:
        print(f"No candidate camo images found in '{candidates_dir}/'. Generate patterns first.")
        return

    bench_dir = os.path.join(candidates_dir, "benchmark")
    trials_dir = os.path.join(bench_dir, "trials")
    sheets_dir = os.path.join(bench_dir, "sheets")
    os.makedirs(trials_dir, exist_ok=True)
    os.makedirs(sheets_dir, exist_ok=True)

    # Preload backgrounds (cap width at 1280px for fast scoring & crisp browser display)
    backgrounds = []
    for p in bg_paths:
        img = cv2.imread(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        if w > 1280:
            scale = 1280.0 / w
            img = cv2.resize(img, (1280, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        backgrounds.append((os.path.basename(p), img))

    rng = np.random.default_rng(seed)
    leaderboard = []
    html_trials = []
    trial_counter = 0

    # Track alternating horizontal flip state per background
    bg_flip_state = {bg_name: False for bg_name, _ in backgrounds}

    # Add empty decoy scenes using the alternating flip state
    for idx, (bg_name, bg_img) in enumerate(backgrounds):
        trial_counter += 1
        do_flip = (idx % 2 == 1)
        bg_flip_state[bg_name] = not do_flip  # Next use of this background will be the opposite orientation
        decoy_img = cv2.flip(bg_img, 1) if do_flip else bg_img
        decoy_file = f"trial_{trial_counter:04d}_empty.jpg"
        cv2.imwrite(os.path.join(trials_dir, decoy_file), decoy_img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        html_trials.append({"img": f"trials/{decoy_file}", "hasTarget": False, "pattern": "none", "bg": bg_name, "bbox": None})

    print(f"\nBenchmarking {len(cand_paths)} pattern(s) against {len(backgrounds)} background(s) "
          f"({trials_per_pair} drops/pair, silhouette={silhouette})...")

    for cand_path in cand_paths:
        pat_name = os.path.splitext(os.path.basename(cand_path))[0]
        camo_img = cv2.imread(cand_path)
        if camo_img is None:
            continue

        all_metrics = []
        best_sample = None

        for bg_name, bg_img in backgrounds:
            bg_h, bg_w = bg_img.shape[:2]
            base_flip = bg_flip_state[bg_name]
            bg_flip_state[bg_name] = not base_flip  # Flip-flop orientation for the next pattern on this background

            for t_idx in range(trials_per_pair):
                # Alternate orientation on every drop, starting from base_flip
                use_flip = base_flip if (t_idx % 2 == 0) else (not base_flip)
                active_bg = cv2.flip(bg_img, 1) if use_flip else bg_img

                comp, mask, bbox = composite_target(
                    active_bg, camo_img, rng, silhouette=silhouette, blur_sigma=blur_sigma
                )
                m, fts_map, edges = score_composite(comp, mask, bbox)
                all_metrics.append(m)

                if best_sample is None or m["score"] > best_sample[0]["score"]:
                    best_sample = (m, comp, mask, fts_map, edges, bg_name)

                # Save 1 composited trial per (pattern, background) for the HTML visual-search test
                if t_idx == 0:
                    trial_counter += 1
                    t_file = f"trial_{trial_counter:04d}.jpg"
                    cv2.imwrite(os.path.join(trials_dir, t_file), comp, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    x0, y0, tw, th = bbox
                    html_trials.append({
                        "img": f"trials/{t_file}",
                        "hasTarget": True,
                        "pattern": pat_name,
                        "bg": bg_name,
                        "bbox": [round(x0 / bg_w, 4), round(y0 / bg_h, 4), round(tw / bg_w, 4), round(th / bg_h, 4)],
                    })

        avg = {
            "pattern": pat_name,
            "score": round(float(np.mean([m["score"] for m in all_metrics])), 1),
            "fts_ratio": round(float(np.mean([m["fts_ratio"] for m in all_metrics])), 3),
            "gabrat": round(float(np.mean([m["gabrat"] for m in all_metrics])), 3),
            "contour_leak": round(float(np.mean([m["contour_leak"] for m in all_metrics])), 3),
            "delta_beta": round(float(np.mean([m["delta_beta"] for m in all_metrics])), 3),
            "best_sample": best_sample,
        }
        leaderboard.append(avg)

    leaderboard.sort(key=lambda r: r["score"], reverse=True)

    # Print ranked leaderboard & save diagnostic sheets for top K
    print("\n=== In-Scene Camouflage Leaderboard ===")
    print(f"{'Rank':<5} {'Score':<7} {'FTS_Rat':<8} {'GabRat':<8} {'Leak':<7} {'dBeta':<7} Pattern")
    print("-" * 82)
    json_rows = []
    for rank, row in enumerate(leaderboard, 1):
        print(
            f"{rank:<5} {row['score']:<7.1f} {row['fts_ratio']:<8.3f} {row['gabrat']:<8.3f} "
            f"{row['contour_leak']:<7.3f} {row['delta_beta']:<7.3f} {row['pattern']}"
        )
        json_rows.append({k: v for k, v in row.items() if k != "best_sample"})

        if rank <= top_k and row["best_sample"] is not None:
            m, comp, mask, fts_map, edges, bg_name = row["best_sample"]
            sheet_path = os.path.join(sheets_dir, f"rank{rank:02d}_{row['pattern']}.png")
            save_diagnostic_sheet(sheet_path, comp, mask, fts_map, edges, f"#{rank} {row['pattern']} ({bg_name})", m)

    results_json = os.path.join(bench_dir, "benchmark_results.json")
    with open(results_json, "w", encoding="utf-8") as f:
        json.dump(json_rows, f, indent=2)

    html_path = write_visual_search_html(bench_dir, html_trials)
    print("-" * 82)
    print(f"Saved JSON leaderboard:  {results_json}")
    print(f"Saved diagnostic sheets: {sheets_dir}/ (top {min(top_k, len(leaderboard))})")
    print(f"Saved visual search app: {html_path}  (open directly in your browser)")
