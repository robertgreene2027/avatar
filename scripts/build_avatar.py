#!/usr/bin/env python3
"""
High-precision multi-library avatar vectorization pipeline.
Separates a portrait/cartoon avatar into semantic, CSS-themeable XML/SVG layers.
"""

import inspect
import os
import re
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.color import rgb2lab
from skimage.morphology import remove_small_objects
from sklearn.cluster import KMeans

WORK_SIZE = int(os.environ.get("WORK_SIZE", "2048"))
VIEW_SIZE = 1024
INPUT_DIR = Path(os.environ.get("INPUT_DIR", "input"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "output"))
DEBUG_DIR = Path(os.environ.get("DEBUG_DIR", "debug_masks"))
SUPPORTED_EXTS = (".png", ".webp", ".jpg", ".jpeg")

TOKEN_RE = re.compile(r"[MmLlHhVvCcSsZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
TRANS_T_RE = re.compile(r"translate\(\s*([-+eE.\d]+)(?:[\s,]+([-+eE.\d]+))?\s*\)")
TRANS_S_RE = re.compile(r"scale\(\s*([-+eE.\d]+)(?:[\s,]+([-+eE.\d]+))?\s*\)")

# Portfolio's 13 Material You Monet themes (name, l_pri, l_pri_c, l_sec_c, l_on_sec_c, l_ter_c, d_pri, d_pri_c, d_sec_c, d_on_sec_c, d_ter_c)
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

    raise FileNotFoundError(
        f"No avatar image found in '{INPUT_DIR}/'. Upload avatar.png / .webp / .jpg inside '{INPUT_DIR}/'."
    )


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


def split_lstar_2(lab_vals: np.ndarray, min_minor_frac: float = 0.05, min_delta_l: float = 4.5):
    n = lab_vals.shape[0]
    if n < 120:
        return None
    L = lab_vals[:, 0:1]
    fit_L = L[np.random.default_rng(42).choice(n, size=25000, replace=False)] if n > 25000 else L
    km = KMeans(n_clusters=2, n_init=8, random_state=42).fit(fit_L)
    c0, c1 = float(km.cluster_centers_[0, 0]), float(km.cluster_centers_[1, 0])
    if abs(c1 - c0) < min_delta_l:
        return None
    is_bright = L[:, 0] >= (c0 + c1) * 0.5
    minor_frac = min(float(is_bright.mean()), float((~is_bright).mean()))
    if minor_frac < min_minor_frac:
        return None
    return is_bright


def segment_person_ai(rgb_u8: np.ndarray) -> np.ndarray:
    """Use rembg (isnet-anime with human/general fallback) to separate character from background."""
    from rembg import new_session, remove

    infer_size = 1024
    small = cv2.resize(rgb_u8, (infer_size, infer_size), interpolation=cv2.INTER_AREA)
    pil_in = Image.fromarray(small, mode="RGB")

    session = None
    last_err = None
    for model_name in ("isnet-anime", "u2net_human_seg", "u2net"):
        try:
            print(f"[AI Matte] Running rembg model: {model_name}")
            session = new_session(model_name)
            break
        except Exception as exc:
            last_err = exc
            print(f"[AI Matte] Model '{model_name}' unavailable, trying fallback ({exc})")

    if session is None:
        raise RuntimeError(f"Could not initialize any rembg model: {last_err}")

    alpha = np.asarray(remove(pil_in, session=session, only_mask=True), dtype=np.uint8)
    alpha_hi = cv2.resize(alpha, (rgb_u8.shape[1], rgb_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
    mask = alpha_hi > 110

    lbl, num = ndimage.label(mask)
    if num > 1:
        sizes = ndimage.sum(mask, lbl, range(1, num + 1))
        best_area = float(np.max(sizes))
        keep = [i + 1 for i, sz in enumerate(sizes) if sz >= best_area * 0.08]
        mask = np.isin(lbl, keep)
    return ndimage.binary_fill_holes(mask)


def parse_potrace_transform(tr_str: str):
    tx, ty, sx, sy = 0.0, 0.0, 1.0, 1.0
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
            cmd = tokens[i]
            i += 1
            if cmd in ("Z", "z"):
                out.append("Z")
                cx, cy = sx0, sy0
                continue
        if cmd in ("M", "m"):
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            cx, cy = (cx + x, cy + y) if cmd == "m" else (x, y)
            sx0, sy0 = cx, cy
            px, py = tr(cx, cy)
            out.append(f"M{fmt(px)} {fmt(py)}")
            cmd = "l" if cmd == "m" else "L"
        elif cmd in ("L", "l"):
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            cx, cy = (cx + x, cy + y) if cmd == "l" else (x, y)
            px, py = tr(cx, cy)
            out.append(f"L{fmt(px)} {fmt(py)}")
        elif cmd in ("H", "h"):
            x = float(tokens[i])
            i += 1
            cx = cx + x if cmd == "h" else x
            px, py = tr(cx, cy)
            out.append(f"L{fmt(px)} {fmt(py)}")
        elif cmd in ("V", "v"):
            y = float(tokens[i])
            i += 1
            cy = cy + y if cmd == "v" else y
            px, py = tr(cx, cy)
            out.append(f"L{fmt(px)} {fmt(py)}")
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x, y = map(float, tokens[i : i + 6])
            i += 6
            if cmd == "c":
                x1 += cx; y1 += cy; x2 += cx; y2 += cy; x += cx; y += cy
            cx, cy = x, y
            p1x, p1y = tr(x1, y1)
            p2x, p2y = tr(x2, y2)
            px, py = tr(x, y)
            out.append(f"C{fmt(p1x)} {fmt(p1y)} {fmt(p2x)} {fmt(p2y)} {fmt(px)} {fmt(py)}")
        elif cmd in ("S", "s"):
            x2, y2, x, y = map(float, tokens[i : i + 4])
            i += 4
            if cmd == "s":
                x2 += cx; y2 += cy; x += cx; y += cy
            cx, cy = x, y
            p2x, p2y = tr(x2, y2)
            px, py = tr(x, y)
            out.append(f"S{fmt(p2x)} {fmt(p2y)} {fmt(px)} {fmt(py)}")
        else:
            raise ValueError(f"Unsupported SVG path command from potrace: {cmd}")
    return "".join(out)


def trace_mask_potrace(mask: np.ndarray, name: str, turdsize: int = 12, alphamax: float = 1.0) -> str:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), mode="L").save(DEBUG_DIR / f"{name}.png")
    if int(mask.sum()) < 40:
        return ""

    scale_out = VIEW_SIZE / float(mask.shape[1])
    with tempfile.TemporaryDirectory() as td:
        bmp_path = Path(td) / "mask.bmp"
        svg_path = Path(td) / "mask.svg"
        Image.fromarray(np.where(mask, 0, 255).astype(np.uint8), mode="L").save(bmp_path)
        subprocess.run(
            [
                "potrace", str(bmp_path),
                "-s",
                "-t", str(turdsize),
                "-a", f"{alphamax:.2f}",
                "-O", "0.20",
                "-o", str(svg_path),
            ],
            check=True,
        )
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))

    ns = "{http://www.w3.org/2000/svg}"
    g = root.find(f"{ns}g")
    if g is None:
        return ""
    tx, ty, sx, sy = parse_potrace_transform(g.attrib.get("transform", ""))
    tx *= scale_out; ty *= scale_out
    sx *= scale_out; sy *= scale_out

    chunks = []
    for p in g.findall(f"{ns}path"):
        d_raw = p.attrib.get("d", "")
        if d_raw:
            chunks.append(bake_potrace_path(d_raw, tx, ty, sx, sy, precision=1))
    return " ".join(chunks)


def run_vtracer_reference(src_rgb_u8: np.ndarray, out_path: Path) -> bool:
    try:
        import vtracer
    except ImportError:
        print("[VTracer] Not installed — skipping reference full-color vector.")
        return False

    try:
        with tempfile.TemporaryDirectory() as td:
            in_png = Path(td) / "upscaled.png"
            raw_svg = Path(td) / "raw.svg"
            small = cv2.resize(src_rgb_u8, (1024, 1024), interpolation=cv2.INTER_AREA)
            Image.fromarray(small, mode="RGB").save(in_png)

            fn = vtracer.convert_image_to_svg_py
            sig = inspect.signature(fn)
            desired = {
                "colormode": "color",
                "hierarchical": "stacked",
                "mode": "spline",
                "filter_speckle": 4,
                "color_precision": 6,
                "layer_difference": 14,
                "corner_threshold": 60,
                "length_threshold": 4.0,
                "max_iterations": 10,
                "splice_threshold": 45,
                "path_precision": 2,
            }
            kwargs = {k: v for k, v in desired.items() if k in sig.parameters}
            fn(str(in_png), str(raw_svg), **kwargs)

            # Optimize verbose VTracer output via scour if available
            try:
                from scour import scour
                opts = scour.sanitizeOptions()
                opts.strip_comments = True
                opts.digits = 2
                opts.indent_type = "none"
                cleaned = scour.scourString(raw_svg.read_text(encoding="utf-8"), opts)
                out_path.write_text(cleaned, encoding="utf-8")
            except Exception:
                out_path.write_text(raw_svg.read_text(encoding="utf-8"), encoding="utf-8")

        print(f"[VTracer] Saved full-color reference: {out_path} ({out_path.stat().st_size:,} bytes)")
        return True
    except Exception as exc:
        print(f"[VTracer] Skipped due to error: {exc}")
        return False


def build_svg_xml(layers_d: list, colors: dict) -> str:
    style_lines = [
        f"    .av-bg           {{ fill: var(--av-bg, {colors['bg']}); }}",
        f"    .av-pattern      {{ fill: var(--av-pattern, {colors['pattern']}); }}",
        f"    .av-shirt-base   {{ fill: var(--av-shirt, {colors['shirt-base']}); }}",
        f"    .av-shirt-shadow {{ fill: var(--av-shirt-shadow, {colors['shirt-shadow']}); }}",
        f"    .av-shirt-btn    {{ fill: var(--av-shirt-btn, {colors['shirt-buttons']}); }}",
        f"    .av-skin-base    {{ fill: var(--av-skin, {colors['skin-base']}); }}",
        f"    .av-skin-shadow  {{ fill: var(--av-skin-shadow, {colors['skin-shadow']}); }}",
        f"    .av-eye-white    {{ fill: var(--av-eye, {colors['eye-white']}); }}",
        f"    .av-hair-hi      {{ fill: var(--av-hair-hi, {colors['hair-highlight']}); }}",
        f"    .av-ink          {{ fill: var(--av-ink, {colors['ink']}); }}",
    ]
    cls_map = {
        "pattern": "av-pattern",
        "shirt-base": "av-shirt-base",
        "shirt-shadow": "av-shirt-shadow",
        "shirt-buttons": "av-shirt-btn",
        "skin-base": "av-skin-base",
        "skin-shadow": "av-skin-shadow",
        "eye-white": "av-eye-white",
        "hair-highlight": "av-hair-hi",
        "ink": "av-ink",
    }
    body = [f'  <rect id="layer-bg" class="av-bg" width="{VIEW_SIZE}" height="{VIEW_SIZE}"/>']
    for name, d in layers_d:
        if d:
            body.append(f'  <path id="layer-{name}" class="{cls_map[name]}" d="{d}"/>')

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {VIEW_SIZE} {VIEW_SIZE}" '
        f'width="100%" height="100%" role="img" aria-label="Dynamic Themeable Avatar">\n'
        f"  <style>\n" + "\n".join(style_lines) + "\n  </style>\n"
        + "\n".join(body) + "\n</svg>\n"
    )
    ET.fromstring(svg)
    return svg


def build_android_xml(layers_d: list, colors: dict) -> str:
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<vector xmlns:android="http://schemas.android.com/apk/res/android"',
        '    android:width="512dp"',
        '    android:height="512dp"',
        f'    android:viewportWidth="{VIEW_SIZE}"',
        f'    android:viewportHeight="{VIEW_SIZE}">',
        f'    <path android:name="bg" android:fillColor="{colors["bg"]}" '
        f'android:pathData="M0 0H{VIEW_SIZE}V{VIEW_SIZE}H0Z"/>',
    ]
    for name, d in layers_d:
        if d:
            aname = name.replace("-", "_")
            lines.append(
                f'    <path android:name="{aname}" android:fillColor="{colors[name]}" '
                f'android:pathData="{d}"/>'
            )
    lines.append("</vector>\n")
    xml_text = "\n".join(lines)
    ET.fromstring(xml_text)
    return xml_text


def render_theme_png(svg_text: str, pal: dict, size: int = 280):
    import cairosvg

    concrete = (
        f"<style>"
        f".av-bg{{fill:{pal['bg']}}}"
        f".av-pattern{{fill:{pal['pattern']}}}"
        f".av-shirt-base{{fill:{pal['shirt']}}}"
        f".av-shirt-shadow{{fill:{pal['shirt_sh']}}}"
        f".av-shirt-btn{{fill:{pal['btn']}}}"
        f".av-skin-base{{fill:{pal['skin']}}}"
        f".av-skin-shadow{{fill:{pal['skin_sh']}}}"
        f".av-eye-white{{fill:{pal['eye']}}}"
        f".av-hair-hi{{fill:{pal['hair_hi']}}}"
        f".av-ink{{fill:{pal['ink']}}}"
        f"</style>"
    )
    themed_svg = re.sub(r"<style>[\s\S]*?</style>", lambda _: concrete, svg_text, count=1)
    png_bytes = cairosvg.svg2png(bytestring=themed_svg.encode("utf-8"), output_width=size, output_height=size)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tf.write(png_bytes)
        tmp = tf.name
    try:
        im = Image.open(tmp).convert("RGBA")
        mask = Image.new("L", (size, size), 0)
        ImageDraw.Draw(mask).ellipse((4, 4, size - 4, size - 4), fill=255)
        out = Image.new("RGBA", (size, size), (18, 16, 22, 255))
        out.paste(im, (0, 0), mask)
        return out
    finally:
        os.remove(tmp)


def build_compare_sheet(orig_rgb_u8: np.ndarray, svg_text: str, vtracer_path: Path, colors: dict, out_png: Path):
    try:
        import cairosvg
    except ImportError:
        print("[Preview] cairosvg unavailable — skipping preview-compare.png.")
        return

    tile, pad = 280, 16
    orig_tile = Image.fromarray(orig_rgb_u8).resize((tile, tile), Image.Resampling.LANCZOS).convert("RGBA")
    mask = Image.new("L", (tile, tile), 0)
    ImageDraw.Draw(mask).ellipse((4, 4, tile - 4, tile - 4), fill=255)
    c_orig = Image.new("RGBA", (tile, tile), (18, 16, 22, 255))
    c_orig.paste(orig_tile, (0, 0), mask)

    def make_pal(bg, pat, sh):
        return {
            "bg": bg, "pattern": pat, "shirt": sh,
            "shirt_sh": mix_hex(sh, "#000000", 0.72),
            "btn": mix_hex(sh, "#ffffff", 0.65),
            "skin": colors["skin-base"], "skin_sh": colors["skin-shadow"],
            "eye": colors["eye-white"], "hair_hi": colors["hair-highlight"], "ink": colors["ink"],
        }

    items = [("Original PNG", c_orig)]
    if vtracer_path.exists():
        try:
            vb = cairosvg.svg2png(url=str(vtracer_path), output_width=tile, output_height=tile)
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                tf.write(vb); vt = tf.name
            try:
                vi = Image.open(vt).convert("RGBA")
                cv_tile = Image.new("RGBA", (tile, tile), (18, 16, 22, 255))
                cv_tile.paste(vi, (0, 0), mask)
                items.append(("VTracer Full", cv_tile))
            finally:
                os.remove(vt)
        except Exception as exc:
            print(f"[Preview] Could not rasterize VTracer SVG: {exc}")

    theme_samples = [
        ("Dynamic (Purple D)", "#644667", "#e0bbe1", "#2b3248"),
        ("Dynamic (Blue D)",   "#354c7b", "#aec6ff", "#1e3050"),
        ("Dynamic (Green L)",  "#abeab9", "#2f6a43", "#255237"),
        ("Dynamic (Amber D)",  "#694700", "#f1c37c", "#47300d"),
        ("Dynamic (Mono D)",   "#3d3d3d", "#b5b5b5", "#1c1c1c"),
    ]
    for lbl, bg, pat, sh in theme_samples:
        items.append((lbl, render_theme_png(svg_text, make_pal(bg, pat, sh), size=tile)))

    cols = 4
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile + (cols + 1) * pad, rows * (tile + 28) + (rows + 1) * pad), (18, 16, 22))
    draw = ImageDraw.Draw(sheet)
    for idx, (lbl, im) in enumerate(items):
        r, c = divmod(idx, cols)
        x = pad + c * (tile + pad)
        y = pad + r * (tile + 28 + pad)
        sheet.paste(im.convert("RGB"), (x, y))
        draw.text((x + 12, y + tile + 6), lbl, fill=(240, 232, 244))
    sheet.save(out_png)
    print(f"[Preview] Saved side-by-side contact sheet: {out_png}")


def build_interactive_html(svg_text: str, colors: dict, out_html: Path):
    theme_rows = []
    for name, l_pri, l_pc, l_sc, l_osc, l_tc, d_pri, d_pc, d_sc, d_osc, d_tc in PORTFOLIO_THEMES:
        theme_rows.append(
            f'{{name:{name!r},'
            f'l:{{bg:{l_pc!r},pat:{mix_hex(l_pri, l_pc, 0.40)!r},sh:{mix_hex(l_pri, "#1a2030", 0.55)!r},shs:{mix_hex(l_pri, "#0a0e18", 0.45)!r},btn:{mix_hex(l_pri, "#ffffff", 0.45)!r}}},'
            f'd:{{bg:{d_pc!r},pat:{mix_hex(d_pri, d_pc, 0.45)!r},sh:{mix_hex(d_sc, "#101622", 0.72)!r},shs:{mix_hex(d_sc, "#05070c", 0.65)!r},btn:{mix_hex(d_pri, d_sc, 0.55)!r}}}}}'
        )
    js_themes = ",\n      ".join(theme_rows)
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dynamic SVG Avatar — 13 Material You Themes Preview</title>
<style>
  :root {{ --av-bg:{colors['bg']}; --av-pattern:{colors['pattern']}; --av-shirt:{colors['shirt-base']}; --av-shirt-shadow:{colors['shirt-shadow']}; --av-shirt-btn:{colors['shirt-buttons']}; --av-skin:{colors['skin-base']}; --av-skin-shadow:{colors['skin-shadow']}; --av-eye:{colors['eye-white']}; --av-hair-hi:{colors['hair-highlight']}; --av-ink:{colors['ink']}; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,sans-serif; background:#141118; color:#f2e8f6; display:flex; flex-direction:column; align-items:center; gap:18px; padding:24px 16px; }}
  .stage {{ width:min(320px,80vw); aspect-ratio:1; border-radius:50%; overflow:hidden; box-shadow:0 16px 40px rgba(0,0,0,.45); }}
  .stage svg {{ width:100%; height:100%; display:block; }}
  .stage svg * {{ transition:fill .28s ease; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:8px; justify-content:center; max-width:680px; }}
  button {{ border:0; border-radius:999px; padding:9px 15px; font-weight:650; background:#2b2333; color:#f2e8f6; cursor:pointer; }}
  button.act {{ background:#e0bbe1; color:#361c3a; }}
  .pickers {{ display:flex; flex-wrap:wrap; gap:12px; justify-content:center; background:#1e1824; padding:12px 16px; border-radius:18px; }}
  label {{ display:flex; align-items:center; gap:6px; font-size:13px; }}
</style>
</head>
<body>
  <h2 style="margin:0">Dynamic SVG Avatar Preview</h2>
  <div class="stage" id="av">{svg_text}</div>
  <div class="controls"><button id="mode-btn" class="act">Dark Mode</button></div>
  <div class="controls" id="themes"></div>
  <div class="pickers">
    <label>BG <input type="color" id="p-bg" value="{colors['bg']}"></label>
    <label>Pattern <input type="color" id="p-pat" value="{colors['pattern']}"></label>
    <label>Shirt <input type="color" id="p-sh" value="{colors['shirt-base']}"></label>
    <label>Shadow <input type="color" id="p-shs" value="{colors['shirt-shadow']}"></label>
    <label>Skin <input type="color" id="p-sk" value="{colors['skin-base']}"></label>
  </div>
<script>
  const THEMES = [
      {js_themes}
  ];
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
  [['p-bg','--av-bg'],['p-pat','--av-pattern'],['p-sh','--av-shirt'],['p-shs','--av-shirt-shadow'],['p-sk','--av-skin']].forEach(([id, v]) => {{
    document.getElementById(id).oninput = (e) => r.setProperty(v, e.target.value);
  }});
  apply();
</script>
</body>
</html>
"""
    out_html.write_text(page, encoding="utf-8")
    print(f"[Preview] Saved interactive HTML tester: {out_html}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    src_path = find_source_image()
    print(f"[Input] Using {src_path}")
    rgba = Image.open(src_path).convert("RGBA")
    arr = np.asarray(rgba.resize((WORK_SIZE, WORK_SIZE), Image.Resampling.LANCZOS), dtype=np.uint8)
    rgb, alpha = arr[..., :3], arr[..., 3]
    valid = alpha > 128

    # 1. Edge-preserving denoise
    den = cv2.fastNlMeansDenoisingColored(rgb, None, 3, 3, 7, 15)
    lab = rgb2lab(den.astype(np.float32) / 255.0)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(A, B)

    # 2. AI cutout separating person vs wavy background + boundary ink recovery
    person_raw = segment_person_ai(den) & valid
    near_edge = ndimage.binary_dilation(person_raw, iterations=6) & (~person_raw) & valid
    recovered_ink = near_edge & ((L < 6.0) | ((L < 14.0) & (C < 10.0)))
    person = ndimage.binary_fill_holes(person_raw | recovered_ink) & valid
    bg_region = valid & (~person)
    Image.fromarray(np.where(person, 255, 0).astype(np.uint8), mode="L").save(DEBUG_DIR / "00_person_matte.png")

    # 3. Background base vs wavy topographic pattern (works for both dark & light source images)
    bg_idx = np.flatnonzero(bg_region)
    bg_pattern = np.zeros((WORK_SIZE, WORK_SIZE), dtype=bool)
    bg_hex, pat_hex = "#5a3e6e", "#8862a2"
    if bg_idx.size > 200:
        res = split_lstar_2(lab.reshape(-1, 3)[bg_idx], min_minor_frac=0.04, min_delta_l=3.5)
        if res is not None:
            pat_local = res if float(res.mean()) <= 0.48 else (~res)
            pf = np.zeros(WORK_SIZE * WORK_SIZE, dtype=bool)
            pf[bg_idx[pat_local]] = True
            bg_pattern = clean_bool(pf.reshape(WORK_SIZE, WORK_SIZE), min_obj=40)
            bg_hex = median_hex(den, bg_region & (~bg_pattern), bg_hex)
            pat_hex = median_hex(den, bg_pattern, pat_hex)
        else:
            bg_hex = median_hex(den, bg_region, bg_hex)

    # 4. Spatial zones inside person bounding box
    ys, xs = np.where(person)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    ph, pw = max(1, y1 - y0), max(1, x1 - x0)
    yy, xx = np.mgrid[0:WORK_SIZE, 0:WORK_SIZE]
    upper_hair_zone = person & (yy < y0 + ph * 0.50)
    face_zone = person & (yy > y0 + ph * 0.22) & (yy < y0 + ph * 0.68) & (xx > x0 + pw * 0.22) & (xx < x0 + pw * 0.78)
    torso_zone = person & (yy > y0 + ph * 0.58)

    # Strict true-ink rule (low L* AND low chroma) preserves dark navy shirt shadows
    ink = clean_bool(person & ((L < 6.0) | ((L < 14.0) & (C < 10.0))), min_obj=20)
    eye_white = clean_bool(face_zone & (~ink) & (L > 84.0) & (C < 14.0), min_obj=18)

    skin_all = clean_bool(
        person & (~ink) & (~eye_white) & (A > 3.5) & (B > 5.0) & (L > 40.0) & (yy < y0 + ph * 0.80),
        min_obj=120, close_r=1,
    )
    skin_shadow = np.zeros((WORK_SIZE, WORK_SIZE), dtype=bool)
    skin_idx = np.flatnonzero(skin_all)
    if skin_idx.size > 300:
        res = split_lstar_2(lab.reshape(-1, 3)[skin_idx], min_minor_frac=0.05, min_delta_l=5.5)
        if res is not None:
            sf = np.zeros(WORK_SIZE * WORK_SIZE, dtype=bool)
            sf[skin_idx[~res]] = True
            skin_shadow = clean_bool(sf.reshape(WORK_SIZE, WORK_SIZE), min_obj=90)

    near_ink = ndimage.binary_dilation(ink, iterations=18)
    hair_hi = clean_bool(
        upper_hair_zone & (~ink) & (~skin_all) & (~eye_white) & near_ink & (L >= 14.0) & (L <= 46.0) & (C < 14.0),
        min_obj=45,
    )

    shirt_all = clean_bool(torso_zone & (~ink) & (~skin_all) & (~eye_white), min_obj=160, close_r=1)
    shirt_shadow = np.zeros((WORK_SIZE, WORK_SIZE), dtype=bool)
    shirt_buttons = np.zeros((WORK_SIZE, WORK_SIZE), dtype=bool)
    if shirt_all.any():
        placket = shirt_all & (np.abs(xx - (x0 + x1) * 0.5) < pw * 0.08)
        sh_med_L = float(np.median(L[shirt_all]))
        shirt_buttons = clean_bool(placket & (L > sh_med_L + 15.0), min_obj=24)
        shirt_body = shirt_all & (~shirt_buttons)
        body_idx = np.flatnonzero(shirt_body)
        if body_idx.size > 400:
            res = split_lstar_2(lab.reshape(-1, 3)[body_idx], min_minor_frac=0.06, min_delta_l=4.5)
            if res is not None:
                sf = np.zeros(WORK_SIZE * WORK_SIZE, dtype=bool)
                sf[body_idx[~res]] = True
                shirt_shadow = clean_bool(sf.reshape(WORK_SIZE, WORK_SIZE), min_obj=120)

    colors = {
        "bg": bg_hex,
        "pattern": pat_hex,
        "shirt-base": median_hex(den, shirt_all & (~shirt_shadow) & (~shirt_buttons), "#1a2c4a"),
        "shirt-shadow": median_hex(den, shirt_shadow, "#111e34"),
        "shirt-buttons": median_hex(den, shirt_buttons, "#506c92"),
        "skin-base": median_hex(den, skin_all & (~skin_shadow), "#f8d4ba"),
        "skin-shadow": median_hex(den, skin_shadow, "#d4a688"),
        "eye-white": median_hex(den, eye_white, "#f8f6f5"),
        "hair-highlight": median_hex(den, hair_hi, "#36343e"),
        "ink": median_hex(den, ink, "#0c0c10"),
    }

    # 3px trapping bleed under outlines to prevent hairline gaps between Bezier curves
    shirt_fill = ndimage.binary_dilation(shirt_all, iterations=3) & person
    skin_fill = ndimage.binary_dilation(skin_all, iterations=3) & person

    layer_specs = [
        ("pattern", bg_pattern, 24, 1.05),
        ("shirt-base", shirt_fill, 24, 1.00),
        ("shirt-shadow", shirt_shadow, 20, 1.00),
        ("shirt-buttons", shirt_buttons, 8, 1.15),
        ("skin-base", skin_fill, 20, 1.00),
        ("skin-shadow", skin_shadow, 16, 1.05),
        ("eye-white", eye_white, 8, 1.10),
        ("hair-highlight", hair_hi, 12, 1.05),
        ("ink", ink, 8, 0.90),
    ]

    layers_d = []
    for name, mask, turd, amax in layer_specs:
        print(f"[Potrace] Tracing layer '{name}' ({int(mask.sum()):,} px)...")
        layers_d.append((name, trace_mask_potrace(mask, name, turdsize=turd, alphamax=amax)))

    # Write web XML/SVG, Android XML, full-color VTracer SVG & visual previews
    svg_out = OUTPUT_DIR / "avatar-dynamic.svg"
    svg_text = build_svg_xml(layers_d, colors)
    svg_out.write_text(svg_text, encoding="utf-8")
    print(f"[Output] Saved {svg_out} ({svg_out.stat().st_size:,} bytes)")

    xml_out = OUTPUT_DIR / "avatar-android.xml"
    xml_out.write_text(build_android_xml(layers_d, colors), encoding="utf-8")
    print(f"[Output] Saved {xml_out} ({xml_out.stat().st_size:,} bytes)")

    vtracer_out = OUTPUT_DIR / "avatar-vtracer-full.svg"
    run_vtracer_reference(den, vtracer_out)
    build_compare_sheet(den, svg_text, vtracer_out, colors, OUTPUT_DIR / "preview-compare.png")
    build_interactive_html(svg_text, colors, OUTPUT_DIR / "preview.html")
    print("[Done] Detected palette:", colors)


if __name__ == "__main__":
    main()
