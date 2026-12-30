#!/usr/bin/env python3
"""
Avatar Vectorizer v2 — Multi-Library Precision Semantic XML/SVG Decomposition Pipeline.
"""

import inspect
import json
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.color import rgb2lab
from skimage.metrics import structural_similarity as ssim
from skimage.morphology import disk, remove_small_objects
from skimage.segmentation import slic
from sklearn.cluster import KMeans

try:
    from lxml import etree as ET
    HAS_LXML = True
except ImportError:
    from xml.etree import ElementTree as ET
    HAS_LXML = False

WORK_SIZE = int(os.environ.get("WORK_SIZE", "2048"))
VIEW_SIZE = 1024
INPUT_DIR = Path(os.environ.get("INPUT_DIR", "input"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "output"))
LAYERS_DIR = OUTPUT_DIR / "layers"
ELEMENTS_DIR = OUTPUT_DIR / "elements"
DEBUG_DIR = Path(os.environ.get("DEBUG_DIR", "debug_masks"))
EXPORT_ELEMENTS = os.environ.get("EXPORT_ELEMENT_FILES", "1") == "1"
CLEAN_CORNER_MARK = os.environ.get("CLEAN_CORNER_MARK", "0") == "1"
MAX_PIECES_PER_LAYER = int(os.environ.get("MAX_PIECES_PER_LAYER", "140"))
SUPPORTED_EXTS = (".png", ".webp", ".jpg", ".jpeg")

TOKEN_RE = re.compile(r"[MmLlHhVvCcSsZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
TRANS_T_RE = re.compile(r"translate\(\s*([-+eE.\d]+)(?:[\s,]+([-+eE.\d]+))?\s*\)")
TRANS_S_RE = re.compile(r"scale\(\s*([-+eE.\d]+)(?:[\s,]+([-+eE.\d]+))?\s*\)")

# Portfolio's 13 Material You Monet themes
PORTFOLIO_THEMES = [
    ("Purple",        "#78527c", "#f5c5f7", "#f4dbf2", "#5c495c", "#ffd9df", "#e0bbe1", "#644667", "#463647", "#d3bdd2", "#693843"),
    ("Calm Lavender", "#5b5a84", "#dad8ff", "#e2e1f4", "#474759", "#ffd7f2", "#c8c6f6", "#48476e", "#39394a", "#c9c8dc", "#5b3b54"),
    ("Ocean Blue",    "#3f5c96", "#cedbff", "#dbe2fa", "#434b5f", "#fad8f9", "#aec6ff", "#354c7b", "#353c4e", "#c3cae1", "#583c5b"),
    ("Pixel Sky",     "#0d6680", "#afe3fa", "#cde7f2", "#334e5a", "#e1e0ff", "#98d3ed", "#00526a", "#263f4a", "#b6d0dc", "#414267"),
    ("Deep Teal",     "#126b65", "#9ce9e1", "#cbe8e4", "#35504d", "#cfe5ff", "#88d6ce", "#005651", "#28413e", "#b5d0cc", "#2b4863"),
    ("Forest Green",  "#2f6a43", "#abeab9", "#d1e8d3", "#3c5040", "#c2e9f4", "#9ad4a8", "#205734", "#2e4132", "#bad0bc", "#184c57"),
    ("Matcha Sage",   "#57642a", "#d6e69e", "#e0e6c7", "#484f33", "#bdece0", "#c3d28c", "#46531c", "#3a4026", "#c8cfb0", "#194e45"),
    ("Honey Amber",   "#7e5705", "#ffd99c", "#f4e1c4", "#574931", "#d4eabb", "#f1c37c", "#694700", "#473b26", "#dccab0", "#384b26"),
    ("Soft Coral",    "#944741", "#ffd0cb", "#ffdad5", "#634440", "#ffddb1", "#ffb9b2", "#7b3732", "#523632", "#e9c2bd", "#5c4114"),
    ("Terracotta",    "#904d2c", "#ffd2bf", "#ffdbcc", "#634437", "#ede3ae", "#ffb595", "#763d21", "#51362a", "#ebc2b1", "#4d4616"),
    ("Rose Pink",     "#8c455c", "#ffcfdb", "#ffd9e1", "#61434b", "#ffdcc5", "#ffb1c5", "#753a4d", "#50353c", "#e7c1ca", "#633c1e"),
    ("Warm Mocha",    "#7a5644", "#f8d8c8", "#f1e0d8", "#584942", "#e9e4b9", "#f0c1aa", "#654534", "#483b35", "#dbcac2", "#494724"),
    ("Monochrome",    "#1a1a1a", "#d8d8d8", "#e4e4e4", "#242424", "#cfcfcf", "#f2f2f2", "#3d3d3d", "#2c2c2c", "#e0e0e0", "#474747"),
]

LAYER_META = [
    ("bg",             "--av-bg",           True),
    ("bg-pattern",     "--av-pattern",      True),
    ("shirt-base",     "--av-shirt",        True),
    ("shirt-shadow",   "--av-shirt-shadow", True),
    ("shirt-buttons",  "--av-shirt-btn",    True),
    ("skin-base",      "--av-skin",         False),
    ("skin-shadow",    "--av-skin-shadow",  False),
    ("lips",           "--av-lips",         False),
    ("eye-white",      "--av-eye",          False),
    ("eye-iris",       "--av-eye-iris",     False),
    ("eye-glint",      "--av-eye-glint",    False),
    ("hair-base",      "--av-hair",         False),
    ("hair-highlight", "--av-hair-hi",      False),
    ("ink-outline",    "--av-ink",          False),
]


def find_source_image() -> Path:
    explicit = os.environ.get("AVATAR_SRC", "").strip()
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise FileNotFoundError(f"AVATAR_SRC not found: {p}")
    for preferred in ("avatar.png", "avatar.webp", "avatar.jpg", "avatar.jpeg"):
        p = INPUT_DIR / preferred
        if p.exists():
            return p
    for ext in SUPPORTED_EXTS:
        matches = sorted(INPUT_DIR.glob(f"*{ext}"))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No avatar image found in '{INPUT_DIR}/'.")


def mix_hex(h1: str, h2: str, w1: float) -> str:
    c1 = [int(h1.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)]
    c2 = [int(h2.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)]
    w2 = 1.0 - w1
    r, g, b = (max(0, min(255, int(round(a * w1 + b * w2)))) for a, b in zip(c1, c2))
    return f"#{r:02x}{g:02x}{b:02x}"


def median_hex(rgb_u8: np.ndarray, mask: np.ndarray, fallback: str) -> str:
    if not mask.any():
        return fallback
    med = np.median(rgb_u8[mask], axis=0).astype(int)
    return f"#{med[0]:02x}{med[1]:02x}{med[2]:02x}"


def clean_bool(mask: np.ndarray, min_obj: int = 16, close_r: int = 0, open_r: int = 0) -> np.ndarray:
    m = mask.astype(bool)
    if open_r > 0:
        m = ndimage.binary_opening(m, iterations=open_r)
    if close_r > 0:
        m = ndimage.binary_closing(m, iterations=close_r)
    if min_obj > 0 and m.any():
        try:
            m = remove_small_objects(m, min_size=min_obj)
        except TypeError:
            m = remove_small_objects(m, max_size=min_obj - 1)
    return m


def xml_to_str(root) -> str:
    if HAS_LXML:
        return ET.tostring(root, encoding="unicode", pretty_print=True)
    if hasattr(ET, "indent"):
        ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


def split_lstar_2(lab_vals: np.ndarray, min_minor_frac: float = 0.04, min_delta_l: float = 3.5):
    n = lab_vals.shape[0]
    if n < 120:
        return None
    L = lab_vals[:, 0:1]
    fit_L = L[np.random.default_rng(42).choice(n, size=28000, replace=False)] if n > 28000 else L
    km = KMeans(n_clusters=2, n_init=8, random_state=42).fit(fit_L)
    c0, c1 = float(km.cluster_centers_[0, 0]), float(km.cluster_centers_[1, 0])
    if abs(c1 - c0) < min_delta_l:
        return None
    is_bright = L[:, 0] >= (c0 + c1) * 0.5
    minor_frac = min(float(is_bright.mean()), float((~is_bright).mean()))
    if minor_frac < min_minor_frac:
        return None
    return is_bright


def prep_flat_upscale(rgb_u8: np.ndarray) -> np.ndarray:
    """Edge-preserving flatten + crisp ink preservation + optional corner sparkle cleanup."""
    if CLEAN_CORNER_MARK:
        H, W, _ = rgb_u8.shape
        x_lo, y_lo = int(W * 0.80), int(H * 0.80)
        roi = rgb_u8[y_lo:H, x_lo:W]
        roi_lab = rgb2lab(roi.astype(np.float32) / 255.0)
        med_L = float(np.median(roi_lab[..., 0]))
        bright = (roi_lab[..., 0] > med_L + 10.0) & (roi_lab[..., 0] > 45.0)
        lbl, n = ndimage.label(bright)
        wm_mask = np.zeros((H, W), dtype=np.uint8)
        for i in range(1, n + 1):
            comp = lbl == i
            area = int(comp.sum())
            if int(H * W * 0.00018) <= area <= int(H * W * 0.005):
                ys, xs = np.where(comp)
                bh = max(1, int(ys.max() - ys.min() + 1))
                bw = max(1, int(xs.max() - xs.min() + 1))
                aspect = bw / float(bh)
                fill = area / float(bw * bh)
                if 0.68 <= aspect <= 1.45 and 0.25 <= fill <= 0.62:
                    wm_mask[y_lo:H, x_lo:W][comp] = 255
        if wm_mask.any():
            wm_mask = cv2.dilate(wm_mask, np.ones((7, 7), np.uint8), iterations=1)
            rgb_u8 = cv2.inpaint(rgb_u8, wm_mask, 5, cv2.INPAINT_TELEA)
            print(f"[Cleanup] Inpainted isolated corner watermark ({int((wm_mask > 0).sum())} px)")

    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    smooth = cv2.bilateralFilter(bgr, d=7, sigmaColor=24, sigmaSpace=24)
    smooth = cv2.edgePreservingFilter(smooth, flags=1, sigma_s=36, sigma_r=0.14)
    orig_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ink_keep = orig_gray < 28
    smooth[ink_keep] = bgr[ink_keep]
    return cv2.cvtColor(smooth, cv2.COLOR_BGR2RGB)


def smooth_boundary_with_slic(rgb_u8: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Use SLIC superpixels in a narrow rim around hair/body edges for crisp flat contours."""
    try:
        H, W = mask.shape
        band = ndimage.binary_dilation(mask, iterations=10) & (~ndimage.binary_erosion(mask, iterations=10))
        if not band.any():
            return mask
        s_rgb = cv2.resize(rgb_u8, (512, 512), interpolation=cv2.INTER_AREA)
        s_mask = cv2.resize(mask.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
        s_band = ndimage.binary_dilation(s_mask, iterations=3) & (~ndimage.binary_erosion(s_mask, iterations=3))
        segs = slic(s_rgb, n_segments=1400, compactness=16.0, start_label=1, channel_axis=-1)
        refined_s = s_mask.copy()
        for sid in np.unique(segs[s_band]):
            sp = segs == sid
            frac = float(s_mask[sp].mean())
            if frac >= 0.52:
                refined_s[sp] = True
            elif frac <= 0.30:
                refined_s[sp] = False
        refined = cv2.resize(refined_s.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        out = mask.copy()
        out[band] = refined[band]
        return out
    except Exception as exc:
        print(f"[SLIC] Skipped boundary polish: {exc}")
        return mask


def segment_person_ensemble(rgb_u8: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Dual-model rembg ensemble + exterior-only border flood fill (prevents hair holes)."""
    from rembg import new_session, remove

    infer_size = 1024
    small = cv2.resize(rgb_u8, (infer_size, infer_size), interpolation=cv2.INTER_AREA)
    pil_in = Image.fromarray(small, mode="RGB")

    probs, weights = [], []
    for model_name, w in (("isnet-anime", 0.55), ("birefnet-portrait", 0.45), ("u2net_human_seg", 0.35)):
        if len(probs) >= 2:
            break
        try:
            print(f"[AI Matte] Running rembg model: {model_name}")
            session = new_session(model_name)
            a = np.asarray(remove(pil_in, session=session, only_mask=True), dtype=np.float32) / 255.0
            probs.append(a)
            weights.append(w)
        except Exception as exc:
            print(f"[AI Matte] Model '{model_name}' unavailable ({exc})")

    if not probs:
        session = new_session("u2net")
        probs.append(np.asarray(remove(pil_in, session=session, only_mask=True), dtype=np.float32) / 255.0)
        weights.append(1.0)

    w_sum = sum(weights)
    ens = sum(p * (w / w_sum) for p, w in zip(probs, weights))
    ens_hi = cv2.resize(ens, (rgb_u8.shape[1], rgb_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
    raw = (ens_hi > 0.42) & valid

    lbl, num = ndimage.label(raw)
    if num > 1:
        sizes = ndimage.sum(raw, lbl, range(1, num + 1))
        best_area = float(np.max(sizes))
        raw = np.isin(lbl, [i + 1 for i, sz in enumerate(sizes) if sz >= best_area * 0.10])

    # Rescue dark hair/ink pixels adjacent to the AI mask edge
    lab = rgb2lab(rgb_u8.astype(np.float32) / 255.0)
    L = lab[..., 0]
    C = np.hypot(lab[..., 1], lab[..., 2])
    near = ndimage.binary_dilation(raw, iterations=int(max(6, rgb_u8.shape[0] * 0.005))) & (~raw) & valid
    raw = raw | (near & ((L < 12.0) | ((L < 22.0) & (C < 12.0))))

    # Fill interior holes & keep ONLY border-touching background regions
    filled = ndimage.binary_fill_holes(raw) & valid
    H, W = filled.shape
    blbl, bn = ndimage.label(valid & (~filled))
    if bn > 0:
        border_ids = set(blbl[0, :]) | set(blbl[H - 1, :]) | set(blbl[:, 0]) | set(blbl[:, W - 1])
        border_ids.discard(0)
        filled = valid & (~np.isin(blbl, list(border_ids)))

    return smooth_boundary_with_slic(rgb_u8, filled) & valid


def parse_potrace_transform(tr_str: str):
    tx = ty = 0.0
    sx = sy = 1.0
    mt = TRANS_T_RE.search(tr_str or "")
    if mt:
        tx = float(mt.group(1))
        ty = float(mt.group(2)) if mt.group(2) is not None else 0.0
    ms = TRANS_S_RE.search(tr_str or "")
    if ms:
        sx = float(ms.group(1))
        sy = float(ms.group(2)) if ms.group(2) is not None else sx
    return tx, ty, sx, sy


def bake_potrace_path(d_str: str, tx: float, ty: float, sx: float, sy: float, precision: int = 1) -> str:
    tokens = TOKEN_RE.findall(d_str)
    out = []
    i, n = 0, len(tokens)
    cmd = None
    cx = cy = sx0 = sy0 = 0.0

    def fmt(v: float) -> str:
        s = f"{v:.{precision}f}"
        if s.endswith(".0"):
            s = s[:-2]
        return "0" if s == "-0" else s

    def tr(x: float, y: float):
        return tx + x * sx, ty + y * sy

    def is_num(tok: str) -> bool:
        return not (len(tok) == 1 and tok.isalpha())

    while i < n:
        if not is_num(tokens[i]):
            cmd = tokens[i]; i += 1
            if cmd in ("Z", "z"):
                out.append("Z"); cx, cy = sx0, sy0
                continue
        if cmd in ("M", "m"):
            x, y = float(tokens[i]), float(tokens[i + 1]); i += 2
            cx, cy = (cx + x, cy + y) if cmd == "m" else (x, y)
            sx0, sy0 = cx, cy
            px, py = tr(cx, cy)
            out.append(f"M{fmt(px)} {fmt(py)}")
            cmd = "l" if cmd == "m" else "L"
        elif cmd in ("L", "l"):
            x, y = float(tokens[i]), float(tokens[i + 1]); i += 2
            cx, cy = (cx + x, cy + y) if cmd == "l" else (x, y)
            px, py = tr(cx, cy)
            out.append(f"L{fmt(px)} {fmt(py)}")
        elif cmd in ("H", "h"):
            x = float(tokens[i]); i += 1
            cx = cx + x if cmd == "h" else x
            px, py = tr(cx, cy)
            out.append(f"L{fmt(px)} {fmt(py)}")
        elif cmd in ("V", "v"):
            y = float(tokens[i]); i += 1
            cy = cy + y if cmd == "v" else y
            px, py = tr(cx, cy)
            out.append(f"L{fmt(px)} {fmt(py)}")
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x, y = map(float, tokens[i : i + 6]); i += 6
            if cmd == "c":
                x1 += cx; y1 += cy; x2 += cx; y2 += cy; x += cx; y += cy
            cx, cy = x, y
            p1x, p1y = tr(x1, y1); p2x, p2y = tr(x2, y2); px, py = tr(x, y)
            out.append(f"C{fmt(p1x)} {fmt(p1y)} {fmt(p2x)} {fmt(p2y)} {fmt(px)} {fmt(py)}")
        elif cmd in ("S", "s"):
            x2, y2, x, y = map(float, tokens[i : i + 4]); i += 4
            if cmd == "s":
                x2 += cx; y2 += cy; x += cx; y += cy
            cx, cy = x, y
            p2x, p2y = tr(x2, y2); px, py = tr(x, y)
            out.append(f"S{fmt(p2x)} {fmt(p2y)} {fmt(px)} {fmt(py)}")
        else:
            raise ValueError(f"Unsupported SVG command from potrace: {cmd}")
    return "".join(out)


def trace_cropped_mask(sub_mask: np.ndarray, x0: int, y0: int, scale_out: float, turdsize: int, alphamax: float, opttol: float = 0.18) -> str:
    with tempfile.TemporaryDirectory() as td:
        bmp_path = Path(td) / "c.bmp"
        svg_path = Path(td) / "c.svg"
        Image.fromarray(np.where(sub_mask, 0, 255).astype(np.uint8), mode="L").save(bmp_path)
        subprocess.run(
            ["potrace", str(bmp_path), "-s", "-t", str(turdsize), "-a", f"{alphamax:.2f}", "-O", f"{opttol:.2f}", "-o", str(svg_path)],
            check=True,
        )
        root = ET.fromstring(svg_path.read_text(encoding="utf-8").encode("utf-8"))

    g = next((el for el in root.iter() if el.tag.endswith("g")), None)
    if g is None:
        return ""
    tx_p, ty_p, sx_p, sy_p = parse_potrace_transform(g.attrib.get("transform", ""))
    tx_eff = (tx_p + x0) * scale_out
    ty_eff = (ty_p + y0) * scale_out
    sx_eff = sx_p * scale_out
    sy_eff = sy_p * scale_out

    chunks = [bake_potrace_path(p.attrib["d"], tx_eff, ty_eff, sx_eff, sy_eff, precision=1)
              for p in g.iter() if p.tag.endswith("path") and p.attrib.get("d")]
    return " ".join(chunks)


def decompose_layer_pieces(mask: np.ndarray, layer_name: str, rgb_u8: np.ndarray, min_area: int, turdsize: int, alphamax: float, opttol: float = 0.18):
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), mode="L").save(DEBUG_DIR / f"{layer_name}.png")
    if int(mask.sum()) < min_area:
        return []

    H, W = mask.shape
    scale_out = VIEW_SIZE / float(W)
    lbl, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))

    comps = []
    for idx, sl in enumerate(ndimage.find_objects(lbl), start=1):
        if sl is None:
            continue
        ys, xs = sl
        sub_full = lbl[ys, xs] == idx
        area = int(sub_full.sum())
        if area >= min_area:
            comps.append((area, ys.start, ys.stop, xs.start, xs.stop, sub_full))
    if not comps:
        return []

    overflow_mask = None
    if len(comps) > MAX_PIECES_PER_LAYER:
        comps.sort(key=lambda c: c[0], reverse=True)
        keep_comps = comps[: MAX_PIECES_PER_LAYER - 1]
        overflow = comps[MAX_PIECES_PER_LAYER - 1 :]
        overflow_mask = np.zeros((H, W), dtype=bool)
        for _, y0, y1, x0, x1, sub_full in overflow:
            overflow_mask[y0:y1, x0:x1] |= sub_full
        comps = keep_comps

    comps.sort(key=lambda c: (c[1] // max(1, H // 16), c[3]))

    pad = 8
    jobs = []
    for piece_idx, (area, y0, y1, x0, x1, sub_full) in enumerate(comps, start=1):
        px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
        px1, py1 = min(W, x1 + pad), min(H, y1 + pad)
        padded = np.zeros((py1 - py0, px1 - px0), dtype=bool)
        padded[(y0 - py0) : (y1 - py0), (x0 - px0) : (x1 - px0)] = sub_full
        med_rgb = np.median(rgb_u8[y0:y1, x0:x1][sub_full], axis=0).astype(int)
        piece_hex = f"#{med_rgb[0]:02x}{med_rgb[1]:02x}{med_rgb[2]:02x}"
        jobs.append((f"{layer_name}-{piece_idx:03d}", padded, px0, py0, area, piece_hex, [
            round(x0 * scale_out, 1), round(y0 * scale_out, 1),
            round((x1 - x0) * scale_out, 1), round((y1 - y0) * scale_out, 1),
        ]))

    if overflow_mask is not None and overflow_mask.any():
        ys_o, xs_o = np.where(overflow_mask)
        py0, py1 = max(0, int(ys_o.min()) - pad), min(H, int(ys_o.max()) + 1 + pad)
        px0, px1 = max(0, int(xs_o.min()) - pad), min(W, int(xs_o.max()) + 1 + pad)
        med_rgb = np.median(rgb_u8[overflow_mask], axis=0).astype(int)
        piece_hex = f"#{med_rgb[0]:02x}{med_rgb[1]:02x}{med_rgb[2]:02x}"
        jobs.append((f"{layer_name}-rest", overflow_mask[py0:py1, px0:px1], px0, py0, int(overflow_mask.sum()), piece_hex, [
            round(px0 * scale_out, 1), round(py0 * scale_out, 1),
            round((px1 - px0) * scale_out, 1), round((py1 - py0) * scale_out, 1),
        ]))

    def _run(job):
        pid, sub_m, px0, py0, area, phex, bbox = job
        d = trace_cropped_mask(sub_m, px0, py0, scale_out, turdsize=turdsize, alphamax=alphamax, opttol=opttol)
        return {"id": pid, "d": d, "area_px": area, "hex": phex, "bbox": bbox} if d else None

    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as ex:
        return [r for r in ex.map(_run, jobs) if r is not None]


def build_master_svg(layers_data: dict, colors: dict) -> str:
    root = ET.Element("svg", {
        "xmlns": "http://www.w3.org/2000/svg",
        "viewBox": f"0 0 {VIEW_SIZE} {VIEW_SIZE}",
        "width": "100%",
        "height": "100%",
        "role": "img",
        "aria-label": "Dynamic Layered Themeable Avatar",
    })
    style = ET.SubElement(root, "style")
    style.text = "\n" + "\n".join(f"    .av-{name} {{ fill: var({var}, {colors[name]}); }}" for name, var, _ in LAYER_META) + "\n  "
    for name, _, _ in LAYER_META:
        g = ET.SubElement(root, "g", {"id": f"layer-{name}", "class": f"av-{name}"})
        if name == "bg":
            ET.SubElement(g, "rect", {"id": "bg-canvas", "x": "0", "y": "0", "width": str(VIEW_SIZE), "height": str(VIEW_SIZE)})
        else:
            for p in layers_data.get(name, []):
                ET.SubElement(g, "path", {"id": p["id"], "data-color": p["hex"], "d": p["d"]})
    xml_s = xml_to_str(root)
    ET.fromstring(xml_s.encode("utf-8"))
    return xml_s


def build_master_android_xml(layers_data: dict, colors: dict) -> str:
    android_ns = "http://schemas.android.com/apk/res/android"
    attrs = {
        f"{{{android_ns}}}width": "512dp",
        f"{{{android_ns}}}height": "512dp",
        f"{{{android_ns}}}viewportWidth": str(VIEW_SIZE),
        f"{{{android_ns}}}viewportHeight": str(VIEW_SIZE),
    }
    if HAS_LXML:
        root = ET.Element("vector", attrs, nsmap={"android": android_ns})
    else:
        ET.register_namespace("android", android_ns)
        root = ET.Element("vector", attrs)
    for name, _, _ in LAYER_META:
        g = ET.SubElement(root, "group", {f"{{{android_ns}}}name": f"layer_{name.replace('-', '_')}"})
        if name == "bg":
            ET.SubElement(g, "path", {
                f"{{{android_ns}}}name": "bg_canvas",
                f"{{{android_ns}}}fillColor": colors["bg"],
                f"{{{android_ns}}}pathData": f"M0 0H{VIEW_SIZE}V{VIEW_SIZE}H0Z",
            })
        else:
            for p in layers_data.get(name, []):
                ET.SubElement(g, "path", {
                    f"{{{android_ns}}}name": p["id"].replace("-", "_"),
                    f"{{{android_ns}}}fillColor": colors[name],
                    f"{{{android_ns}}}pathData": p["d"],
                })
    out = '<?xml version="1.0" encoding="utf-8"?>\n' + xml_to_str(root)
    ET.fromstring(out.encode("utf-8"))
    return out


def export_standalone_layers(layers_data: dict, colors: dict):
    LAYERS_DIR.mkdir(parents=True, exist_ok=True)
    android_ns = "http://schemas.android.com/apk/res/android"
    manifest = {"viewBox": [VIEW_SIZE, VIEW_SIZE], "workSize": WORK_SIZE, "layers": []}

    for idx, (name, css_var, dynamic) in enumerate(LAYER_META, start=1):
        pieces = layers_data.get(name, [])
        fname = f"{idx:02d}_{name.replace('-', '_')}"

        svg_root = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "viewBox": f"0 0 {VIEW_SIZE} {VIEW_SIZE}", "width": "100%", "height": "100%"})
        g = ET.SubElement(svg_root, "g", {"id": f"layer-{name}", "fill": colors[name]})
        if name == "bg":
            ET.SubElement(g, "rect", {"id": "bg-canvas", "x": "0", "y": "0", "width": str(VIEW_SIZE), "height": str(VIEW_SIZE)})
        else:
            for p in pieces:
                ET.SubElement(g, "path", {"id": p["id"], "data-color": p["hex"], "d": p["d"]})
        (LAYERS_DIR / f"{fname}.svg").write_text(xml_to_str(svg_root), encoding="utf-8")

        attrs = {
            f"{{{android_ns}}}width": "512dp", f"{{{android_ns}}}height": "512dp",
            f"{{{android_ns}}}viewportWidth": str(VIEW_SIZE), f"{{{android_ns}}}viewportHeight": str(VIEW_SIZE),
        }
        if HAS_LXML:
            x_root = ET.Element("vector", attrs, nsmap={"android": android_ns})
        else:
            ET.register_namespace("android", android_ns)
            x_root = ET.Element("vector", attrs)
        xg = ET.SubElement(x_root, "group", {f"{{{android_ns}}}name": f"layer_{name.replace('-', '_')}"})
        if name == "bg":
            ET.SubElement(xg, "path", {
                f"{{{android_ns}}}name": "bg_canvas",
                f"{{{android_ns}}}fillColor": colors["bg"],
                f"{{{android_ns}}}pathData": f"M0 0H{VIEW_SIZE}V{VIEW_SIZE}H0Z",
            })
        else:
            for p in pieces:
                ET.SubElement(xg, "path", {
                    f"{{{android_ns}}}name": p["id"].replace("-", "_"),
                    f"{{{android_ns}}}fillColor": colors[name],
                    f"{{{android_ns}}}pathData": p["d"],
                })
        (LAYERS_DIR / f"{fname}.xml").write_text('<?xml version="1.0" encoding="utf-8"?>\n' + xml_to_str(x_root), encoding="utf-8")

        if EXPORT_ELEMENTS and name != "bg" and pieces:
            el_dir = ELEMENTS_DIR / name
            el_dir.mkdir(parents=True, exist_ok=True)
            for p in pieces:
                er = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "viewBox": f"0 0 {VIEW_SIZE} {VIEW_SIZE}"})
                ET.SubElement(er, "path", {"id": p["id"], "fill": p["hex"], "d": p["d"]})
                (el_dir / f"{p['id']}.svg").write_text(xml_to_str(er), encoding="utf-8")

        manifest["layers"].append({
            "index": idx, "name": name, "cssVar": css_var, "themeable": dynamic,
            "defaultColor": colors[name], "svgFile": f"layers/{fname}.svg", "xmlFile": f"layers/{fname}.xml",
            "pieceCount": 1 if name == "bg" else len(pieces),
            "pieces": [{"id": p["id"], "hex": p["hex"], "areaPx": p["area_px"], "bbox": p["bbox"]} for p in pieces],
        })

    (LAYERS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_svgo_if_available(svg_path: Path):
    cfg_path = Path("svgo.config.mjs")
    if not cfg_path.exists():
        return False
    try:
        res = subprocess.run(["svgo", str(svg_path), "--config", str(cfg_path), "-o", str(svg_path)], capture_output=True, text=True, timeout=60)
        if res.returncode == 0:
            print(f"[SVGO] Optimized {svg_path} ({svg_path.stat().st_size:,} bytes)")
            return True
        print(f"[SVGO] Skipped ({res.stderr.strip()})")
    except FileNotFoundError:
        print("[SVGO] Not installed — keeping clean lxml SVG.")
    except Exception as exc:
        print(f"[SVGO] Skipped: {exc}")
    return False


def run_vtracer_reference(src_rgb_u8: np.ndarray, out_path: Path) -> bool:
    try:
        import vtracer
    except ImportError as exc:
        print(f"[VTracer] Import failed: {exc}")
        return False

    try:
        with tempfile.TemporaryDirectory() as td:
            in_png = Path(td) / "in.png"
            raw_svg = Path(td) / "raw.svg"
            Image.fromarray(
                cv2.resize(src_rgb_u8, (1024, 1024), interpolation=cv2.INTER_AREA),
                mode="RGB",
            ).save(in_png)
            fn = vtracer.convert_image_to_svg_py
            desired = {
                "colormode": "color",
                "hierarchical": "stacked",
                "mode": "spline",
                "filter_speckle": 4,
                "color_precision": 7,
                "layer_difference": 10,
                "corner_threshold": 55,
                "length_threshold": 3.5,
                "max_iterations": 12,
                "splice_threshold": 45,
                "path_precision": 2,
            }

            called = False
            try:
                sig = inspect.signature(fn)
                kwargs = {k: v for k, v in desired.items() if k in sig.parameters}
                if kwargs:
                    fn(str(in_png), str(raw_svg), **kwargs)
                    called = True
            except Exception as exc:
                print(f"[VTracer] signature/kwargs failed ({type(exc).__name__}: {exc})")

            if not called:
                try:
                    fn(str(in_png), str(raw_svg), **desired)
                    called = True
                except Exception as exc:
                    print(f"[VTracer] direct kwargs failed ({type(exc).__name__}: {exc})")

            if not called:
                try:
                    fn(str(in_png), str(raw_svg), colormode="color", mode="spline")
                    called = True
                except Exception as exc:
                    print(f"[VTracer] minimal kwargs failed ({type(exc).__name__}: {exc})")

            if not called:
                fn(str(in_png), str(raw_svg))

            if not raw_svg.exists() or raw_svg.stat().st_size == 0:
                print("[VTracer] Output SVG was not created.")
                return False

            try:
                from scour import scour
                opts = scour.sanitizeOptions()
                opts.strip_comments = True
                opts.digits = 2
                opts.indent_type = "none"
                out_path.write_text(
                    scour.scourString(raw_svg.read_text(encoding="utf-8"), opts),
                    encoding="utf-8",
                )
            except Exception:
                out_path.write_text(raw_svg.read_text(encoding="utf-8"), encoding="utf-8")

        print(f"[VTracer] Saved {out_path} ({out_path.stat().st_size:,} bytes)")
        return True
    except Exception as exc:
        print(f"[VTracer] Skipped ({type(exc).__name__}): {exc}")
        return False


def render_concrete_svg(svg_text: str, pal: dict, size: int = 512) -> np.ndarray:
    import cairosvg
    style_txt = "<style>" + "".join(f".av-{name}{{fill:{pal[name]}}}" for name, _, _ in LAYER_META) + "</style>"
    themed = re.sub(r"<style>[\s\S]*?</style>", lambda _: style_txt, svg_text, count=1)
    png_bytes = cairosvg.svg2png(bytestring=themed.encode("utf-8"), output_width=size, output_height=size)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tf.write(png_bytes); tmp = tf.name
    try:
        return np.asarray(Image.open(tmp).convert("RGB"), dtype=np.uint8)
    finally:
        os.remove(tmp)


def build_qa_and_previews(orig_rgb_u8: np.ndarray, svg_text: str, vtracer_path: Path, colors: dict, manifest: dict):
    report = {"ssim_vs_original": None, "total_layers": len(manifest["layers"]), "total_pieces": sum(l["pieceCount"] for l in manifest["layers"])}
    try:
        import cairosvg
        orig_512 = cv2.resize(orig_rgb_u8, (512, 512), interpolation=cv2.INTER_AREA)
        vec_512 = render_concrete_svg(svg_text, colors, size=512)
        score = float(ssim(orig_512, vec_512, channel_axis=-1, data_range=255))
        report["ssim_vs_original"] = round(score, 4)
        print(f"[QA] SSIM similarity vs original: {score:.4f}")

        tile, pad = 280, 16
        mask = Image.new("L", (tile, tile), 0)
        ImageDraw.Draw(mask).ellipse((4, 4, tile - 4, tile - 4), fill=255)

        def circle_tile(rgb_arr):
            im = Image.fromarray(rgb_arr).resize((tile, tile), Image.Resampling.LANCZOS).convert("RGBA")
            out = Image.new("RGBA", (tile, tile), (18, 16, 22, 255))
            out.paste(im, (0, 0), mask)
            return out

        tiles = [("Original Input", circle_tile(orig_rgb_u8)), (f"Dynamic v2 (SSIM {score:.3f})", circle_tile(vec_512))]
        if vtracer_path.exists():
            try:
                vb = cairosvg.svg2png(url=str(vtracer_path), output_width=tile, output_height=tile)
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                    tf.write(vb); vt = tf.name
                try:
                    tiles.append(("VTracer Full", circle_tile(np.asarray(Image.open(vt).convert("RGB")))))
                finally:
                    os.remove(vt)
            except Exception:
                pass

        for lbl, bg, pat, sh in [
            ("Purple (Dark)", "#644667", "#e0bbe1", "#2b3248"),
            ("Blue (Dark)",   "#354c7b", "#aec6ff", "#1e3050"),
            ("Green (Light)", "#abeab9", "#2f6a43", "#255237"),
            ("Amber (Dark)",  "#694700", "#f1c37c", "#47300d"),
            ("Mono (Dark)",   "#3d3d3d", "#b5b5b5", "#1c1c1c"),
        ]:
            p = dict(colors)
            p["bg"] = bg; p["bg-pattern"] = pat
            p["shirt-base"] = sh; p["shirt-shadow"] = mix_hex(sh, "#000000", 0.72)
            p["shirt-buttons"] = mix_hex(sh, "#ffffff", 0.62)
            tiles.append((lbl, circle_tile(render_concrete_svg(svg_text, p, size=tile))))

        cols = 4
        rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tile + (cols + 1) * pad, rows * (tile + 28) + (rows + 1) * pad), (18, 16, 22))
        draw = ImageDraw.Draw(sheet)
        for idx, (lbl, im) in enumerate(tiles):
            r, c = divmod(idx, cols)
            x, y = pad + c * (tile + pad), pad + r * (tile + 28 + pad)
            sheet.paste(im.convert("RGB"), (x, y))
            draw.text((x + 10, y + tile + 6), lbl, fill=(240, 232, 244))
        sheet.save(OUTPUT_DIR / "preview-compare.png")
    except Exception as exc:
        print(f"[QA] Preview/SSIM skipped: {exc}")

    (OUTPUT_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "")
    if summary_path:
        lines = [
            "## Avatar Vectorizer v2 Summary",
            f"- **SSIM vs Original:** `{report['ssim_vs_original']}`",
            f"- **Total Layers:** `{report['total_layers']}` | **Total Individual XML Paths:** `{report['total_pieces']}`",
            "",
            "| # | Layer | Pieces | Default Hex | CSS Variable |",
            "| ---: | :--- | ---: | :--- | :--- |",
        ]
        for l in manifest["layers"]:
            lines.append(f"| {l['index']} | `{l['name']}` | {l['pieceCount']} | `{l['defaultColor']}` | `{l['cssVar']}` |")
        with open(summary_path, "a", encoding="utf-8") as sf:
            sf.write("\n".join(lines) + "\n")


def build_interactive_html(svg_text: str, colors: dict, manifest: dict):
    t_rows = []
    for name, l_pri, l_pc, l_sc, l_osc, l_tc, d_pri, d_pc, d_sc, d_osc, d_tc in PORTFOLIO_THEMES:
        t_rows.append(
            f'{{name:{name!r},'
            f'l:{{bg:{l_pc!r},pat:{mix_hex(l_pri, l_pc, 0.40)!r},sh:{mix_hex(l_pri, "#1a2030", 0.55)!r},shs:{mix_hex(l_pri, "#0a0e18", 0.45)!r},btn:{mix_hex(l_pri, "#ffffff", 0.45)!r}}},'
            f'd:{{bg:{d_pc!r},pat:{mix_hex(d_pri, d_pc, 0.45)!r},sh:{mix_hex(d_sc, "#101622", 0.72)!r},shs:{mix_hex(d_sc, "#05070c", 0.65)!r},btn:{mix_hex(d_pri, d_sc, 0.55)!r}}}}}'
        )
    css_defaults = " ".join(f"{var}:{colors[name]};" for name, var, _ in LAYER_META)
    layer_checks = "\n    ".join(
        f'<label class="chk"><input type="checkbox" checked data-layer="layer-{l["name"]}">'
        f'<span>{l["name"]} <small>({l["pieceCount"]})</small></span></label>'
        for l in manifest["layers"]
    )
    html_page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Avatar Vectorizer v2 — Layer &amp; 13-Theme Inspector</title>
<style>
  :root {{ {css_defaults} }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,sans-serif; background:#141118; color:#f2e8f6; padding:20px 16px; display:flex; flex-direction:column; align-items:center; gap:16px; }}
  .stage {{ width:min(320px,82vw); aspect-ratio:1; border-radius:50%; overflow:hidden; box-shadow:0 16px 40px rgba(0,0,0,.45); }}
  .stage svg {{ width:100%; height:100%; display:block; }}
  .stage svg * {{ transition:fill .26s ease, opacity .2s ease; }}
  .box {{ width:min(760px,100%); background:#1e1824; border-radius:20px; padding:14px 16px; }}
  .row {{ display:flex; flex-wrap:wrap; gap:8px; justify-content:center; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(165px,1fr)); gap:8px; }}
  .chk {{ display:flex; align-items:center; gap:6px; font-size:13px; background:#2b2333; padding:6px 10px; border-radius:10px; cursor:pointer; }}
  .chk small {{ opacity:.7; }}
  button {{ border:0; border-radius:999px; padding:8px 14px; font-weight:650; background:#2b2333; color:#f2e8f6; cursor:pointer; }}
  button.act {{ background:#e0bbe1; color:#361c3a; }}
  label.cp {{ display:flex; align-items:center; gap:6px; font-size:13px; }}
</style>
</head>
<body>
  <h2 style="margin:0">Avatar Vectorizer v2 — Inspector</h2>
  <div class="stage" id="av">{svg_text}</div>
  <div class="row"><button id="mode-btn" class="act">Dark Mode</button></div>
  <div class="row" id="themes"></div>
  <div class="box row">
    <label class="cp">BG <input type="color" id="p-bg" value="{colors['bg']}"></label>
    <label class="cp">Pattern <input type="color" id="p-pat" value="{colors['bg-pattern']}"></label>
    <label class="cp">Shirt <input type="color" id="p-sh" value="{colors['shirt-base']}"></label>
    <label class="cp">Shadow <input type="color" id="p-shs" value="{colors['shirt-shadow']}"></label>
    <label class="cp">Buttons <input type="color" id="p-btn" value="{colors['shirt-buttons']}"></label>
    <label class="cp">Hair <input type="color" id="p-hr" value="{colors['hair-base']}"></label>
  </div>
  <div class="box">
    <div style="font-size:13px;font-weight:700;margin-bottom:8px">Toggle Individual XML Layers (piece counts)</div>
    <div class="grid">{layer_checks}</div>
  </div>
<script>
  const THEMES = [{", ".join(t_rows)}];
  let dark = true, cur = 0;
  const r = document.documentElement.style;
  const tb = document.getElementById('themes'), mb = document.getElementById('mode-btn');
  function apply() {{
    const p = THEMES[cur][dark ? 'd' : 'l'];
    r.setProperty('--av-bg', p.bg); r.setProperty('--av-pattern', p.pat);
    r.setProperty('--av-shirt', p.sh); r.setProperty('--av-shirt-shadow', p.shs);
    r.setProperty('--av-shirt-btn', p.btn);
    document.getElementById('p-bg').value = p.bg;
    document.getElementById('p-pat').value = p.pat;
    document.getElementById('p-sh').value = p.sh;
    document.getElementById('p-shs').value = p.shs;
    document.getElementById('p-btn').value = p.btn;
    document.body.style.background = dark ? '#141118' : '#faf5fc';
    document.body.style.color = dark ? '#f2e8f6' : '#261e29';
    [...tb.children].forEach((b, i) => b.classList.toggle('act', i === cur));
    mb.textContent = dark ? 'Dark Mode' : 'Light Mode';
  }}
  THEMES.forEach((t, i) => {{
    const b = document.createElement('button'); b.textContent = t.name;
    b.onclick = () => {{ cur = i; apply(); }}; tb.appendChild(b);
  }});
  mb.onclick = () => {{ dark = !dark; apply(); }};
  [['p-bg','--av-bg'],['p-pat','--av-pattern'],['p-sh','--av-shirt'],['p-shs','--av-shirt-shadow'],['p-btn','--av-shirt-btn'],['p-hr','--av-hair']].forEach(([id, v]) => {{
    document.getElementById(id).oninput = (e) => r.setProperty(v, e.target.value);
  }});
  document.querySelectorAll('input[data-layer]').forEach((cb) => {{
    cb.onchange = () => {{
      const g = document.getElementById(cb.dataset.layer);
      if (g) g.style.opacity = cb.checked ? '1' : '0';
    }};
  }});
  apply();
</script>
</body>
</html>
"""
    (OUTPUT_DIR / "preview.html").write_text(html_page, encoding="utf-8")


def main():
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LAYERS_DIR.mkdir(parents=True, exist_ok=True)
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    src_path = find_source_image()
    print(f"[Input] {src_path} | WORK_SIZE={WORK_SIZE}px | lxml={HAS_LXML}")
    rgba = Image.open(src_path).convert("RGBA")
    raw_hi = np.asarray(rgba.resize((WORK_SIZE, WORK_SIZE), Image.Resampling.LANCZOS), dtype=np.uint8)
    valid = raw_hi[..., 3] > 128
    rgb = prep_flat_upscale(raw_hi[..., :3])

    lab = rgb2lab(rgb.astype(np.float32) / 255.0)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(A, B)

    # 1. Dual-model AI cutout + border-only background check
    person = segment_person_ensemble(rgb, valid)
    bg_region = valid & (~person)
    Image.fromarray(np.where(person, 255, 0).astype(np.uint8), mode="L").save(DEBUG_DIR / "00_person_matte.png")

    # 2. Background base vs individual wavy contour lines/loops
    bg_idx = np.flatnonzero(bg_region)
    bg_pattern = np.zeros((WORK_SIZE, WORK_SIZE), dtype=bool)
    bg_hex, pat_hex = "#e4c8ff", "#c49eee"
    if bg_idx.size > 300:
        res = split_lstar_2(lab.reshape(-1, 3)[bg_idx], min_minor_frac=0.04, min_delta_l=3.0)
        if res is not None:
            pat_local = res if float(res.mean()) <= 0.48 else (~res)
            pf = np.zeros(WORK_SIZE * WORK_SIZE, dtype=bool)
            pf[bg_idx[pat_local]] = True
            bg_pattern = clean_bool(pf.reshape(WORK_SIZE, WORK_SIZE), min_obj=max(28, WORK_SIZE // 32))
            bg_hex = median_hex(rgb, bg_region & (~bg_pattern), bg_hex)
            pat_hex = median_hex(rgb, bg_pattern, pat_hex)
        else:
            bg_hex = median_hex(rgb, bg_region, bg_hex)

    # 3. Spatial zones inside character bounding box
    ys, xs = np.where(person)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    ph, pw = max(1, y1 - y0), max(1, x1 - x0)
    yy, xx = np.mgrid[0:WORK_SIZE, 0:WORK_SIZE]
    upper_hair_zone = person & (yy < y0 + ph * 0.52)
    eye_zone = person & (yy > y0 + ph * 0.25) & (yy < y0 + ph * 0.48) & (xx > x0 + pw * 0.22) & (xx < x0 + pw * 0.78)
    mouth_zone = person & (yy > y0 + ph * 0.48) & (yy < y0 + ph * 0.61) & (xx > x0 + pw * 0.34) & (xx < x0 + pw * 0.66)
    torso_zone = person & (yy > y0 + ph * 0.62)

    # 4. Separate thick solid hair-base vs thin facial/collar/shirt ink-outline
    all_dark = clean_bool(person & ((L < 8.0) | ((L < 14.5) & (C < 9.5))), min_obj=24)
    open_r = max(6, int(round(WORK_SIZE * 0.008)))
    thick_seed = ndimage.binary_opening(all_dark, structure=disk(open_r)) & upper_hair_zone
    hair_base = thick_seed.copy()
    hair_allow = ndimage.binary_dilation(thick_seed, iterations=int(max(12, WORK_SIZE * 0.017))) & upper_hair_zone
    for _ in range(int(max(12, WORK_SIZE * 0.017))):
        nxt = ndimage.binary_dilation(hair_base, iterations=1) & all_dark & hair_allow
        if np.array_equal(nxt, hair_base):
            break
        hair_base = nxt
    ink_outline = all_dark & (~ndimage.binary_erosion(hair_base, iterations=1))

    near_hair = ndimage.binary_dilation(hair_base, iterations=int(max(10, WORK_SIZE * 0.012)))
    hair_hi = clean_bool(
        upper_hair_zone & (~hair_base) & (~ink_outline) & near_hair & (L >= 8.0) & (L <= 46.0) & (C < 15.0),
        min_obj=max(24, WORK_SIZE // 28),
    )

    # 5. Eyes: dark brown iris, white sclera, tiny specular catchlight glints
    eye_iris = clean_bool(eye_zone & (~ink_outline) & (~hair_base) & (L < 36.0) & (A > 2.5), min_obj=max(20, WORK_SIZE // 32))
    bright_eye = eye_zone & (~ink_outline) & (~hair_base) & (~eye_iris) & (L > 84.0) & (C < 14.0)
    elbl, en = ndimage.label(bright_eye)
    eye_white = np.zeros_like(bright_eye)
    eye_glint = np.zeros_like(bright_eye)
    glint_max = int(WORK_SIZE * WORK_SIZE * 0.00018)
    for eid in range(1, en + 1):
        comp = elbl == eid
        cnt = int(comp.sum())
        if cnt >= glint_max:
            eye_white |= comp
        elif cnt >= max(10, int(WORK_SIZE * WORK_SIZE * 0.000006)):
            eye_glint |= comp

    # 6. Skin base, shadows & subtle lips
    skin_all = clean_bool(
        person & (~hair_base) & (~ink_outline) & (~hair_hi) & (~eye_white) & (~eye_glint) & (~eye_iris)
        & (A > 2.5) & (B > 4.0) & (L > 40.0) & (yy < y0 + ph * 0.80),
        min_obj=max(80, WORK_SIZE // 10), close_r=1,
    )
    lips = clean_bool(mouth_zone & skin_all & (A > 13.0), min_obj=max(30, WORK_SIZE // 24))
    skin_no_lips = skin_all & (~lips)
    skin_shadow = np.zeros((WORK_SIZE, WORK_SIZE), dtype=bool)
    sk_idx = np.flatnonzero(skin_no_lips)
    if sk_idx.size > 350:
        res = split_lstar_2(lab.reshape(-1, 3)[sk_idx], min_minor_frac=0.04, min_delta_l=5.0)
        if res is not None:
            sf = np.zeros(WORK_SIZE * WORK_SIZE, dtype=bool)
            sf[sk_idx[~res]] = True
            skin_shadow = clean_bool(sf.reshape(WORK_SIZE, WORK_SIZE), min_obj=max(60, WORK_SIZE // 14))

    # 7. Shirt/Kurta base, collar/fold shadows & placket buttons
    shirt_all = clean_bool(
        torso_zone & (~hair_base) & (~ink_outline) & (~hair_hi) & (~skin_all) & (~eye_white),
        min_obj=max(140, WORK_SIZE // 8), close_r=1,
    )
    shirt_shadow = np.zeros((WORK_SIZE, WORK_SIZE), dtype=bool)
    shirt_buttons = np.zeros((WORK_SIZE, WORK_SIZE), dtype=bool)
    if shirt_all.any():
        placket = shirt_all & (np.abs(xx - (x0 + x1) * 0.5) < pw * 0.085)
        sh_med_L = float(np.median(L[shirt_all]))
        shirt_buttons = clean_bool(placket & (L > sh_med_L + 5.5), min_obj=max(20, WORK_SIZE // 32))
        shirt_body = shirt_all & (~shirt_buttons)
        b_idx = np.flatnonzero(shirt_body)
        if b_idx.size > 400:
            res = split_lstar_2(lab.reshape(-1, 3)[b_idx], min_minor_frac=0.05, min_delta_l=4.0)
            if res is not None:
                sf = np.zeros(WORK_SIZE * WORK_SIZE, dtype=bool)
                sf[b_idx[~res]] = True
                shirt_shadow = clean_bool(sf.reshape(WORK_SIZE, WORK_SIZE), min_obj=max(90, WORK_SIZE // 10))

    colors = {
        "bg": bg_hex,
        "bg-pattern": pat_hex,
        "shirt-base": median_hex(rgb, shirt_all & (~shirt_shadow) & (~shirt_buttons), "#a2bef2"),
        "shirt-shadow": median_hex(rgb, shirt_shadow, "#7896cf"),
        "shirt-buttons": median_hex(rgb, shirt_buttons, "#c4d8f8"),
        "skin-base": median_hex(rgb, skin_no_lips & (~skin_shadow), "#fee0c6"),
        "skin-shadow": median_hex(rgb, skin_shadow, "#e4b294"),
        "lips": median_hex(rgb, lips, "#eebaa6"),
        "eye-white": median_hex(rgb, eye_white, "#fcfafb"),
        "eye-iris": median_hex(rgb, eye_iris, "#2c1612"),
        "eye-glint": median_hex(rgb, eye_glint, "#ffffff"),
        "hair-base": median_hex(rgb, hair_base, "#08080a"),
        "hair-highlight": median_hex(rgb, hair_hi, "#2e2c34"),
        "ink-outline": median_hex(rgb, ink_outline, "#060608"),
    }

    tr_r = max(2, WORK_SIZE // 680)
    shirt_fill = ndimage.binary_dilation(shirt_all, iterations=tr_r) & person
    skin_fill = ndimage.binary_dilation(skin_all, iterations=tr_r) & person

    layer_jobs = [
        ("bg-pattern",     bg_pattern,    max(35, WORK_SIZE // 32), 14, 1.05, 0.18),
        ("shirt-base",     shirt_fill,    max(120, WORK_SIZE // 8), 16, 1.00, 0.18),
        ("shirt-shadow",   shirt_shadow,  max(70, WORK_SIZE // 12), 10, 1.02, 0.18),
        ("shirt-buttons",  shirt_buttons, max(18, WORK_SIZE // 36),  4, 1.15, 0.15),
        ("skin-base",      skin_fill,     max(90, WORK_SIZE // 10), 14, 1.00, 0.18),
        ("skin-shadow",    skin_shadow,   max(45, WORK_SIZE // 16), 10, 1.05, 0.18),
        ("lips",           lips,          max(28, WORK_SIZE // 24),  6, 1.10, 0.16),
        ("eye-white",      eye_white,     max(28, WORK_SIZE // 24),  4, 1.10, 0.15),
        ("eye-iris",       eye_iris,      max(20, WORK_SIZE // 30),  4, 1.15, 0.14),
        ("eye-glint",      eye_glint,     max(8,  WORK_SIZE // 80),  2, 1.20, 0.12),
        ("hair-base",      hair_base,     max(100, WORK_SIZE // 10), 8, 0.88, 0.15),
        ("hair-highlight", hair_hi,       max(26, WORK_SIZE // 26),  6, 1.05, 0.16),
        ("ink-outline",    ink_outline,   max(18, WORK_SIZE // 36),  4, 0.85, 0.14),
    ]

    layers_data = {}
    for name, m, min_a, turd, amax, opt in layer_jobs:
        pieces = decompose_layer_pieces(m, name, rgb, min_area=min_a, turdsize=turd, alphamax=amax, opttol=opt)
        layers_data[name] = pieces
        print(f"[Layer] {name:15s}: {len(pieces):3d} piece(s) | default={colors[name]}")

    svg_out = OUTPUT_DIR / "avatar-dynamic.svg"
    svg_text = build_master_svg(layers_data, colors)
    svg_out.write_text(svg_text, encoding="utf-8")
    run_svgo_if_available(svg_out)
    svg_text = svg_out.read_text(encoding="utf-8")

    (OUTPUT_DIR / "avatar-android.xml").write_text(build_master_android_xml(layers_data, colors), encoding="utf-8")
    manifest = export_standalone_layers(layers_data, colors)

    vtracer_out = OUTPUT_DIR / "avatar-vtracer-full.svg"
    run_vtracer_reference(rgb, vtracer_out)
    build_qa_and_previews(raw_hi[..., :3], svg_text, vtracer_out, colors, manifest)
    build_interactive_html(svg_text, colors, manifest)

    print(f"[Done] {time.time() - t0:.1f}s | {len(manifest['layers'])} layers | {sum(l['pieceCount'] for l in manifest['layers'])} individual XML paths")


if __name__ == "__main__":
    main()
