#!/usr/bin/env python3
import inspect, json, os, re, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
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
INPUT_DIR, OUTPUT_DIR = Path("input"), Path("output")
LAYERS_DIR, ELEMENTS_DIR, DEBUG_DIR = OUTPUT_DIR / "layers", OUTPUT_DIR / "elements", Path("debug_masks")
EXPORT_EL = os.environ.get("EXPORT_ELEMENT_FILES", "1") == "1"
CLEAN_MARK = os.environ.get("CLEAN_CORNER_MARK", "0") == "1"
MAX_PIECES = int(os.environ.get("MAX_PIECES_PER_LAYER", "180"))
EXTS = (".png", ".webp", ".jpg", ".jpeg")
TOK_RE = re.compile(r"[MmLlHhVvCcSsZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
TR_T = re.compile(r"translate\(\s*([-+eE.\d]+)(?:[\s,]+([-+eE.\d]+))?\s*\)")
TR_S = re.compile(r"scale\(\s*([-+eE.\d]+)(?:[\s,]+([-+eE.\d]+))?\s*\)")
NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
THEMES = [
    ("Purple","#78527c","#f5c5f7","#e0bbe1","#644667","#463647"),
    ("Lavender","#5b5a84","#dad8ff","#c8c6f6","#48476e","#39394a"),
    ("Blue","#3f5c96","#cedbff","#aec6ff","#354c7b","#353c4e"),
    ("Sky","#0d6680","#afe3fa","#98d3ed","#00526a","#263f4a"),
    ("Teal","#126b65","#9ce9e1","#88d6ce","#005651","#28413e"),
    ("Green","#2f6a43","#abeab9","#9ad4a8","#205734","#2e4132"),
    ("Matcha","#57642a","#d6e69e","#c3d28c","#46531c","#3a4026"),
    ("Amber","#7e5705","#ffd99c","#f1c37c","#694700","#473b26"),
    ("Coral","#944741","#ffd0cb","#ffb9b2","#7b3732","#523632"),
    ("Orange","#904d2c","#ffd2bf","#ffb595","#763d21","#51362a"),
    ("Pink","#8c455c","#ffcfdb","#ffb1c5","#753a4d","#50353c"),
    ("Mocha","#7a5644","#f8d8c8","#f0c1aa","#654534","#483b35"),
    ("Mono","#1a1a1a","#d8d8d8","#f2f2f2","#3d3d3d","#2c2c2c"),
]

ltag = lambda t: t.rsplit("}", 1)[-1] if isinstance(t, str) else ""
def mix(h1, h2, w):
    a = [int(h1[i:i+2], 16) for i in (1, 3, 5)]
    b = [int(h2[i:i+2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{max(0,min(255,round(x*w+y*(1-w)))):02x}" for x, y in zip(a, b))
def med_hex(rgb, m, fb="#808080"):
    if not m.any(): return fb
    c = np.median(rgb[m], axis=0).astype(int)
    return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"
def clean(m, min_obj=16, close_r=0):
    m = ndimage.binary_closing(m.astype(bool), iterations=close_r) if close_r else m.astype(bool)
    if min_obj > 0 and m.any():
        try: m = remove_small_objects(m, min_size=min_obj)
        except TypeError: m = remove_small_objects(m, max_size=min_obj - 1)
    return m
def to_xml(root):
    if HAS_LXML: return ET.tostring(root, encoding="unicode", pretty_print=True)
    if hasattr(ET, "indent"): ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")
def vec_root():
    ns = "http://schemas.android.com/apk/res/android"
    at = {f"{{{ns}}}width":"512dp",f"{{{ns}}}height":"512dp",f"{{{ns}}}viewportWidth":str(VIEW_SIZE),f"{{{ns}}}viewportHeight":str(VIEW_SIZE)}
    if HAS_LXML: return ET.Element("vector", at, nsmap={"android": ns}), ns
    ET.register_namespace("android", ns); return ET.Element("vector", at), ns
def find_src():
    for nm in ("avatar.png","avatar.webp","avatar.jpg","avatar.jpeg"):
        if (INPUT_DIR / nm).exists(): return INPUT_DIR / nm
    for e in EXTS:
        ms = sorted(INPUT_DIR.glob(f"*{e}"))
        if ms: return ms[0]
    raise FileNotFoundError(f"No image in {INPUT_DIR}/")

def split_shades(mask, rgb, lab, max_k=3, min_frac=0.015, min_de=4.0, min_obj=40):
    """Perceptual CIELAB KMeans multi-shade splitter (sorted bright -> dark)."""
    idx = np.flatnonzero(mask); tot = idx.size
    if tot < max(80, min_obj): return []
    H, W = mask.shape; pts = lab.reshape(-1, 3)[idx]
    feat = np.column_stack([pts[:, 0] * 1.15, pts[:, 1], pts[:, 2]])
    fit = feat[np.random.default_rng(42).choice(tot, 24000, replace=False)] if tot > 24000 else feat
    bk, bl = 1, np.zeros(tot, dtype=np.int32)
    for k in range(max_k, 1, -1):
        km = KMeans(n_clusters=k, n_init=8, random_state=42).fit(fit)
        cs = km.cluster_centers_.copy(); cs[:, 0] /= 1.15
        if min(float(np.linalg.norm(cs[a]-cs[b])) for a in range(k) for b in range(a+1, k)) < min_de: continue
        lb = km.predict(feat)
        if float(np.bincount(lb, minlength=k).min()) / tot < min_frac: continue
        bk, bl = k, lb; break
    out = []
    if bk == 1:
        m = clean(mask, min_obj)
        return [(m, med_hex(rgb, m), float(pts[:, 0].mean()))] if m.any() else []
    for cid in range(bk):
        sel = bl == cid; f = np.zeros(H*W, bool); f[idx[sel]] = True
        m = clean(f.reshape(H, W), min_obj)
        if m.any(): out.append((m, med_hex(rgb, m), float(pts[sel, 0].mean())))
    return sorted(out, key=lambda x: x[2], reverse=True)

def prep_flat(rgb):
    if CLEAN_MARK:
        H, W, _ = rgb.shape; x0, y0 = int(W*0.8), int(H*0.8)
        rl = rgb2lab(rgb[y0:H, x0:W].astype(np.float32) / 255.0)
        lbl, n = ndimage.label((rl[...,0] > float(np.median(rl[...,0])) + 10) & (rl[...,0] > 45))
        wm = np.zeros((H, W), np.uint8)
        for i in range(1, n+1):
            c = lbl == i; a = int(c.sum())
            if H*W*0.00018 <= a <= H*W*0.005:
                ys, xs = np.where(c); bh, bw = max(1,int(ys.max()-ys.min()+1)), max(1,int(xs.max()-xs.min()+1))
                if 0.68 <= bw/bh <= 1.45 and 0.25 <= a/(bw*bh) <= 0.62: wm[y0:H,x0:W][c] = 255
        if wm.any(): rgb = cv2.inpaint(rgb, cv2.dilate(wm, np.ones((7,7),np.uint8)), 5, cv2.INPAINT_TELEA)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    sm = cv2.bilateralFilter(bgr, 5, 16, 16)
    ink_k = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) < 30
    sm[ink_k] = bgr[ink_k]
    return cv2.cvtColor(sm, cv2.COLOR_BGR2RGB)

def seg_person(rgb, valid):
    from rembg import new_session, remove
    pil = Image.fromarray(cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_AREA))
    ps, ws = [], []
    for mn, w in (("isnet-anime", 0.58), ("u2net_human_seg", 0.42)):
        try:
            ps.append(np.asarray(remove(pil, session=new_session(mn), only_mask=True), np.float32)/255.0)
            ws.append(w); print(f"[AI] {mn} ok")
        except Exception as e: print(f"[AI] {mn} skip: {e}")
    if not ps:
        ps.append(np.asarray(remove(pil, session=new_session("u2net"), only_mask=True), np.float32)/255.0); ws.append(1.0)
    ens = sum(p*(w/sum(ws)) for p, w in zip(ps, ws))
    raw = (cv2.resize(ens, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR) > 0.42) & valid
    lbl, num = ndimage.label(raw)
    if num > 1:
        sz = ndimage.sum(raw, lbl, range(1, num+1))
        raw = np.isin(lbl, [i+1 for i, v in enumerate(sz) if v >= float(np.max(sz))*0.1])
    lab = rgb2lab(rgb.astype(np.float32)/255.0); L, C = lab[...,0], np.hypot(lab[...,1], lab[...,2])
    near = ndimage.binary_dilation(raw, iterations=max(6, rgb.shape[0]//200)) & (~raw) & valid
    filled = ndimage.binary_fill_holes(raw | (near & ((L<12)|((L<22)&(C<12))))) & valid
    H, W = filled.shape; bl, bn = ndimage.label(valid & (~filled))
    if bn > 0:
        bids = (set(bl[0,:])|set(bl[H-1,:])|set(bl[:,0])|set(bl[:,W-1])) - {0}
        filled = valid & (~np.isin(bl, list(bids)))
    try:
        band = ndimage.binary_dilation(filled, iterations=6) & (~ndimage.binary_erosion(filled, iterations=6))
        sr = cv2.resize(rgb, (512,512), interpolation=cv2.INTER_AREA)
        sm = cv2.resize(filled.astype(np.uint8), (512,512), interpolation=cv2.INTER_NEAREST) > 0
        sb = ndimage.binary_dilation(sm, iterations=2) & (~ndimage.binary_erosion(sm, iterations=2))
        sg = slic(sr, n_segments=1600, compactness=18.0, start_label=1, channel_axis=-1)
        rf = sm.copy()
        for sid in np.unique(sg[sb]):
            sp = sg == sid; f = float(sm[sp].mean())
            if f >= 0.54: rf[sp] = True
            elif f <= 0.28: rf[sp] = False
        filled[band] = (cv2.resize(rf.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0)[band]
    except Exception: pass
    return filled & valid

def bake_path(d_str, tx, ty, sx, sy):
    toks = TOK_RE.findall(d_str); out, i, n, cmd = [], 0, len(toks), None
    cx = cy = sx0 = sy0 = 0.0
    fmt = lambda v: ("0" if (s := f"{v:.1f}") == "-0.0" else (s[:-2] if s.endswith(".0") else s))
    tr = lambda x, y: (tx + x*sx, ty + y*sy)
    while i < n:
        if len(toks[i]) == 1 and toks[i].isalpha():
            cmd = toks[i]; i += 1
            if cmd in "Zz": out.append("Z"); cx, cy = sx0, sy0; continue
        if cmd in "Mm":
            x, y = float(toks[i]), float(toks[i+1]); i += 2
            cx, cy = (cx+x, cy+y) if cmd=="m" else (x, y); sx0, sy0 = cx, cy
            px, py = tr(cx, cy); out.append(f"M{fmt(px)} {fmt(py)}"); cmd = "l" if cmd=="m" else "L"
        elif cmd in "Ll":
            x, y = float(toks[i]), float(toks[i+1]); i += 2
            cx, cy = (cx+x, cy+y) if cmd=="l" else (x, y)
            px, py = tr(cx, cy); out.append(f"L{fmt(px)} {fmt(py)}")
        elif cmd in "Hh":
            x = float(toks[i]); i += 1; cx = cx+x if cmd=="h" else x
            px, py = tr(cx, cy); out.append(f"L{fmt(px)} {fmt(py)}")
        elif cmd in "Vv":
            y = float(toks[i]); i += 1; cy = cy+y if cmd=="v" else y
            px, py = tr(cx, cy); out.append(f"L{fmt(px)} {fmt(py)}")
        elif cmd in "Cc":
            x1,y1,x2,y2,x,y = map(float, toks[i:i+6]); i += 6
            if cmd=="c": x1+=cx; y1+=cy; x2+=cx; y2+=cy; x+=cx; y+=cy
            cx, cy = x, y; p1,p2,p3 = tr(x1,y1), tr(x2,y2), tr(x,y)
            out.append(f"C{fmt(p1[0])} {fmt(p1[1])} {fmt(p2[0])} {fmt(p2[1])} {fmt(p3[0])} {fmt(p3[1])}")
        elif cmd in "Ss":
            x2,y2,x,y = map(float, toks[i:i+4]); i += 4
            if cmd=="s": x2+=cx; y2+=cy; x+=cx; y+=cy
            cx, cy = x, y; p2,p3 = tr(x2,y2), tr(x,y)
            out.append(f"S{fmt(p2[0])} {fmt(p2[1])} {fmt(p3[0])} {fmt(p3[1])}")
        else: raise ValueError(f"Bad SVG cmd: {cmd}")
    return "".join(out)

def trace_crop(sub_m, x0, y0, sc_out, turd, amax, opt=0.16):
    with tempfile.TemporaryDirectory() as td:
        bmp, svg = Path(td)/"c.bmp", Path(td)/"c.svg"
        Image.fromarray(np.where(sub_m, 0, 255).astype(np.uint8), "L").save(bmp)
        subprocess.run(["potrace", str(bmp), "-s", "-t", str(turd), "-a", f"{amax:.2f}", "-O", f"{opt:.2f}", "-o", str(svg)], check=True)
        root = ET.fromstring(svg.read_bytes())
    # Exact local tag match (fixes v2 bug where "<svg>".endswith("g") matched root!)
    g = next((el for el in root.iter() if ltag(el.tag) == "g"), None)
    if g is None: raise RuntimeError("Missing <g> in potrace SVG")
    ts = g.attrib.get("transform", "")
    if "translate(" not in ts or "scale(" not in ts: raise RuntimeError(f"Bad <g> transform: {ts!r}")
    mt, ms = TR_T.search(ts), TR_S.search(ts)
    txp, typ = float(mt.group(1)), float(mt.group(2) or 0)
    sxp, syp = float(ms.group(1)), float(ms.group(2) or ms.group(1))
    d = " ".join(bake_path(p.attrib["d"], (txp+x0)*sc_out, (typ+y0)*sc_out, sxp*sc_out, syp*sc_out)
                 for p in g.iter() if ltag(p.tag) == "path" and p.attrib.get("d"))
    if d:
        vs = [float(v) for v in NUM_RE.findall(d)]
        if vs and (min(vs) < -40 or max(vs) > VIEW_SIZE + 40):
            raise RuntimeError(f"Baked coords out of bounds: {min(vs):.1f}..{max(vs):.1f} ({ts!r})")
    return d

def trace_pieces(mask, name, rgb, min_a, turd, amax, opt=0.16):
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), "L").save(DEBUG_DIR / f"{name}.png")
    if int(mask.sum()) < min_a: return []
    H, W = mask.shape; sc = VIEW_SIZE / float(W)
    lbl, _ = ndimage.label(mask, structure=np.ones((3,3), np.uint8))
    comps = []
    for i, sl in enumerate(ndimage.find_objects(lbl), 1):
        if sl is None: continue
        ys, xs = sl; sf = lbl[ys, xs] == i; a = int(sf.sum())
        if a >= min_a: comps.append((a, ys.start, ys.stop, xs.start, xs.stop, sf))
    if not comps: return []
    over = None
    if len(comps) > MAX_PIECES:
        comps.sort(key=lambda c: c[0], reverse=True)
        over = np.zeros((H, W), bool)
        for _, y0, y1, x0, x1, sf in comps[MAX_PIECES-1:]: over[y0:y1, x0:x1] |= sf
        comps = comps[:MAX_PIECES-1]
    comps.sort(key=lambda c: (c[1]//max(1, H//16), c[3]))
    pad, jobs = 8, []
    for pi, (a, y0, y1, x0, x1, sf) in enumerate(comps, 1):
        px0, py0, px1, py1 = max(0,x0-pad), max(0,y0-pad), min(W,x1+pad), min(H,y1+pad)
        pd = np.zeros((py1-py0, px1-px0), bool); pd[y0-py0:y1-py0, x0-px0:x1-px0] = sf
        jobs.append((f"{name}-{pi:03d}", pd, px0, py0, a, med_hex(rgb[y0:y1,x0:x1], sf),
                     [round(x0*sc,1), round(y0*sc,1), round((x1-x0)*sc,1), round((y1-y0)*sc,1)]))
    if over is not None and over.any():
        yo, xo = np.where(over); py0, py1, px0, px1 = max(0,int(yo.min())-pad), min(H,int(yo.max())+1+pad), max(0,int(xo.min())-pad), min(W,int(xo.max())+1+pad)
        jobs.append((f"{name}-rest", over[py0:py1,px0:px1], px0, py0, int(over.sum()), med_hex(rgb, over),
                     [round(px0*sc,1), round(py0*sc,1), round((px1-px0)*sc,1), round((py1-py0)*sc,1)]))
    def run(j):
        d = trace_crop(j[1], j[2], j[3], sc, turd, amax, opt)
        return {"id": j[0], "d": d, "area_px": j[4], "hex": j[5], "bbox": j[6]} if d else None
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as ex:
        return [r for r in ex.map(run, jobs) if r]

def decompose_all(rgb, valid, person):
    lab = rgb2lab(rgb.astype(np.float32)/255.0); L, A, B = lab[...,0], lab[...,1], lab[...,2]; C = np.hypot(A, B)
    bg_reg = valid & (~person); W = rgb.shape[1]
    ys, xs = np.where(person); y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    ph, pw = max(1, y1-y0), max(1, x1-x0); yy, xx = np.mgrid[0:rgb.shape[0], 0:W]
    upper = person & (yy < y0 + ph*0.50)
    eye_z = person & (yy > y0+ph*0.25) & (yy < y0+ph*0.48) & (xx > x0+pw*0.22) & (xx < x0+pw*0.78)
    mouth_z = person & (yy > y0+ph*0.48) & (yy < y0+ph*0.58) & (xx > x0+pw*0.36) & (xx < x0+pw*0.64)
    torso = person & (yy > y0 + ph*0.62)

    bg_sh = split_shades(bg_reg, rgb, lab, 3, 0.005, 3.8, max(24, W//32))
    bg_hex, pat_sh = "#e4c8ff", []
    if bg_sh:
        be = max(bg_sh, key=lambda x: int(x[0].sum())); bg_hex = be[1]
        pat_sh = [x for x in bg_sh if x is not be]

    dark = clean(person & ((L<8.5)|((L<14.5)&(C<9.5))), 20)
    seed = ndimage.binary_opening(dark, structure=disk(max(5, round(W*0.007)))) & upper
    hair = seed.copy(); allow = ndimage.binary_dilation(seed, iterations=max(12, int(W*0.017))) & upper
    for _ in range(max(12, int(W*0.017))):
        nx = ndimage.binary_dilation(hair, iterations=1) & dark & allow
        if np.array_equal(nx, hair): break
        hair = nx
    ink = dark & (~ndimage.binary_erosion(hair, iterations=1))

    near_h = ndimage.binary_dilation(hair, iterations=max(10, int(W*0.012)))
    hi_all = clean(upper & (~hair) & (~ink) & near_h & (L>=8.5) & (L<=48) & (C<16), max(22, W//32))
    hi_sh = split_shades(hi_all, rgb, lab, 2, 0.04, 5.0, max(20, W//36))

    iris = clean(eye_z & (~ink) & (~hair) & (L<36) & (A>2.5), max(18, W//36))
    be_m = eye_z & (~ink) & (~hair) & (~iris) & (L>84) & (C<14)
    el, en = ndimage.label(be_m); ew, eg = np.zeros_like(be_m), np.zeros_like(be_m)
    for eid in range(1, en+1):
        c = el == eid; n = int(c.sum())
        if n >= int(W*W*0.00018): ew |= c
        elif n >= max(8, int(W*W*0.000005)): eg |= c

    skin_all = clean(person & (~hair) & (~ink) & (~hi_all) & (~ew) & (~eg) & (~iris) & (A>2.5) & (B>4) & (L>38) & (yy < y0+ph*0.80), max(70, W//12), 1)
    lips = clean(mouth_z & skin_all & (A>13.0), max(24, W//28))
    skin_sh = split_shades(skin_all & (~lips), rgb, lab, 3, 0.015, 4.2, max(40, W//18))

    shirt_all = clean(torso & (~hair) & (~ink) & (~hi_all) & (~skin_all) & (~ew), max(120, W//10), 1)
    btn = np.zeros_like(shirt_all)
    if shirt_all.any():
        pl = shirt_all & (np.abs(xx - (x0+x1)*0.5) < pw*0.085)
        btn = clean(pl & (L > float(np.median(L[shirt_all])) + 5.5), max(18, W//36))
    shirt_sh = split_shades(shirt_all & (~btn), rgb, lab, 3, 0.015, 3.8, max(55, W//14))

    tr_r = max(2, W//680)
    plan = [("bg", "bg", bg_hex, 0, 1, None, 0, 0, 0, 0)]
    for i, (m, c, _) in enumerate(pat_sh):
        plan.append((f"bg-pattern-{i+1}" if len(pat_sh)>1 else "bg-pattern", "pattern", c, i, len(pat_sh), m, max(28,W//36), 12, 1.05, 0.16))
    for i, (m, c, _) in enumerate(shirt_sh):
        plan.append((f"shirt-s{i+1}", "shirt", c, i, len(shirt_sh), (ndimage.binary_dilation(shirt_all&(~btn),iterations=tr_r)&person) if i==0 else m, max(55,W//14), 10, 1.0, 0.16))
    if btn.any(): plan.append(("shirt-btn", "shirt_btn", med_hex(rgb,btn,"#c4d8f8"), 0, 1, btn, max(16,W//40), 4, 1.15, 0.14))
    for i, (m, c, _) in enumerate(skin_sh):
        plan.append((f"skin-s{i+1}", "skin", c, i, len(skin_sh), (ndimage.binary_dilation(skin_all,iterations=tr_r)&person) if i==0 else m, max(40,W//18), 10, 1.02, 0.16))
    if lips.any(): plan.append(("lips", "lips", med_hex(rgb,lips,"#eebaa6"), 0, 1, lips, max(24,W//28), 5, 1.1, 0.15))
    if ew.any(): plan.append(("eye-white", "eye", med_hex(rgb,ew,"#fcfafb"), 0, 1, ew, max(24,W//28), 4, 1.1, 0.14))
    if iris.any(): plan.append(("eye-iris", "eye", med_hex(rgb,iris,"#2c1612"), 0, 1, iris, max(18,W//32), 4, 1.15, 0.13))
    if eg.any(): plan.append(("eye-glint", "eye", med_hex(rgb,eg,"#ffffff"), 0, 1, eg, max(8,W//80), 2, 1.2, 0.12))
    if hair.any(): plan.append(("hair-base", "hair", med_hex(rgb,hair,"#08080a"), 0, 1, hair, max(80,W//12), 8, 0.88, 0.14))
    for i, (m, c, _) in enumerate(hi_sh):
        plan.append((f"hair-hi-{i+1}" if len(hi_sh)>1 else "hair-hi", "hair_hi", c, i, len(hi_sh), m, max(20,W//32), 5, 1.05, 0.15))
    if ink.any(): plan.append(("ink-outline", "ink", med_hex(rgb,ink,"#060608"), 0, 1, ink, max(16,W//40), 4, 0.85, 0.13))
    return plan

def css_fill(li):
    nm, c, f, si = li["name"], li["color"], li["family"], li["shade_idx"]
    if nm == "bg": return f"var(--av-bg, {c})"
    if f == "pattern": return f"var(--av-pattern-{si+1}, color-mix(in srgb, var(--av-pattern, {c}) {max(45,100-si*24)}%, var(--av-bg, #000)))"
    if f == "shirt": return f"var(--av-shirt, {c})" if si==0 else f"var(--av-shirt-s{si+1}, color-mix(in srgb, var(--av-shirt, {c}) {max(42,100-si*22)}%, #0b0e16))"
    if f == "shirt_btn": return f"var(--av-shirt-btn, {c})"
    return f"var(--av-{nm}, {c})"

def write_outputs(ll):
    sr = ET.Element("svg", {"xmlns":"http://www.w3.org/2000/svg","viewBox":f"0 0 {VIEW_SIZE} {VIEW_SIZE}","width":"100%","height":"100%"})
    ET.SubElement(sr, "style").text = "\n" + "\n".join(f"  .av-{li['name']}{{fill:{css_fill(li)}}}" for li in ll) + "\n"
    xr, ns = vec_root()
    for li in ll:
        nm, pcs = li["name"], li["pieces"]
        sg = ET.SubElement(sr, "g", {"id":f"layer-{nm}","class":f"av-{nm}","data-family":li["family"]})
        xg = ET.SubElement(xr, "group", {f"{{{ns}}}name":f"layer_{nm.replace('-','_')}"})
        if nm == "bg":
            ET.SubElement(sg, "rect", {"id":"bg-canvas","width":str(VIEW_SIZE),"height":str(VIEW_SIZE)})
            ET.SubElement(xg, "path", {f"{{{ns}}}name":"bg_canvas",f"{{{ns}}}fillColor":li["color"],f"{{{ns}}}pathData":f"M0 0H{VIEW_SIZE}V{VIEW_SIZE}H0Z"})
        else:
            for p in pcs:
                ET.SubElement(sg, "path", {"id":p["id"],"data-color":p["hex"],"d":p["d"]})
                ET.SubElement(xg, "path", {f"{{{ns}}}name":p["id"].replace("-","_"),f"{{{ns}}}fillColor":li["color"],f"{{{ns}}}pathData":p["d"]})
    svg_txt = to_xml(sr); xml_txt = '<?xml version="1.0" encoding="utf-8"?>\n' + to_xml(xr)
    ET.fromstring(svg_txt.encode()); ET.fromstring(xml_txt.encode())
    (OUTPUT_DIR/"avatar-dynamic.svg").write_text(svg_txt, encoding="utf-8")
    if Path("svgo.config.mjs").exists():
        try: subprocess.run(["svgo", str(OUTPUT_DIR/"avatar-dynamic.svg"), "--config", "svgo.config.mjs", "-o", str(OUTPUT_DIR/"avatar-dynamic.svg")], check=False, timeout=60)
        except Exception: pass
    svg_txt = (OUTPUT_DIR/"avatar-dynamic.svg").read_text(encoding="utf-8")
    (OUTPUT_DIR/"avatar-android.xml").write_text(xml_txt, encoding="utf-8")

    LAYERS_DIR.mkdir(parents=True, exist_ok=True)
    for old in list(LAYERS_DIR.glob("*.svg")) + list(LAYERS_DIR.glob("*.xml")): old.unlink()
    manifest = {"viewBox":[VIEW_SIZE,VIEW_SIZE],"workSize":WORK_SIZE,"version":"3","layers":[]}
    for idx, li in enumerate(ll, 1):
        nm, pcs = li["name"], li["pieces"]; fn = f"{idx:02d}_{nm.replace('-','_')}"
        ls = ET.Element("svg", {"xmlns":"http://www.w3.org/2000/svg","viewBox":f"0 0 {VIEW_SIZE} {VIEW_SIZE}","width":"100%","height":"100%"})
        lg = ET.SubElement(ls, "g", {"id":f"layer-{nm}","fill":li["color"]})
        lx, lns = vec_root(); lxg = ET.SubElement(lx, "group", {f"{{{lns}}}name":f"layer_{nm.replace('-','_')}"})
        if nm == "bg":
            ET.SubElement(lg, "rect", {"width":str(VIEW_SIZE),"height":str(VIEW_SIZE)})
            ET.SubElement(lxg, "path", {f"{{{lns}}}name":"bg_canvas",f"{{{lns}}}fillColor":li["color"],f"{{{lns}}}pathData":f"M0 0H{VIEW_SIZE}V{VIEW_SIZE}H0Z"})
        else:
            for p in pcs:
                ET.SubElement(lg, "path", {"id":p["id"],"data-color":p["hex"],"d":p["d"]})
                ET.SubElement(lxg, "path", {f"{{{lns}}}name":p["id"].replace("-","_"),f"{{{lns}}}fillColor":li["color"],f"{{{lns}}}pathData":p["d"]})
        (LAYERS_DIR/f"{fn}.svg").write_text(to_xml(ls), encoding="utf-8")
        (LAYERS_DIR/f"{fn}.xml").write_text('<?xml version="1.0" encoding="utf-8"?>\n'+to_xml(lx), encoding="utf-8")
        if EXPORT_EL and nm != "bg" and pcs:
            ed = ELEMENTS_DIR/nm; ed.mkdir(parents=True, exist_ok=True)
            for p in pcs:
                er = ET.Element("svg", {"xmlns":"http://www.w3.org/2000/svg","viewBox":f"0 0 {VIEW_SIZE} {VIEW_SIZE}"})
                ET.SubElement(er, "path", {"id":p["id"],"fill":p["hex"],"d":p["d"]})
                (ed/f"{p['id']}.svg").write_text(to_xml(er), encoding="utf-8")
        manifest["layers"].append({"index":idx,"name":nm,"family":li["family"],"defaultColor":li["color"],"cssFill":css_fill(li),
                                   "svgFile":f"layers/{fn}.svg","xmlFile":f"layers/{fn}.xml","pieceCount":1 if nm=="bg" else len(pcs),
                                   "pieces":[{"id":p["id"],"hex":p["hex"],"areaPx":p["area_px"],"bbox":p["bbox"]} for p in pcs]})
    (LAYERS_DIR/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return svg_txt, manifest

def run_vtracer(rgb, out_p):
    try: import vtracer
    except ImportError: return
    try:
        with tempfile.TemporaryDirectory() as td:
            ip, rs = Path(td)/"in.png", Path(td)/"raw.svg"
            Image.fromarray(cv2.resize(rgb,(1024,1024),interpolation=cv2.INTER_AREA)).save(ip)
            fn = vtracer.convert_image_to_svg_py
            kw0 = {"colormode":"color","hierarchical":"stacked","mode":"spline","filter_speckle":4,"color_precision":7,"layer_difference":10,"corner_threshold":55,"length_threshold":3.5,"max_iterations":12,"splice_threshold":45,"path_precision":2}
            for call in (lambda: fn(str(ip),str(rs),**{k:v for k,v in kw0.items() if k in inspect.signature(fn).parameters}),
                         lambda: fn(str(ip),str(rs),**kw0),
                         lambda: fn(str(ip),str(rs),colormode="color",mode="spline"),
                         lambda: fn(str(ip),str(rs))):
                try: call(); break
                except Exception as e: print(f"[VTracer] retry: {e}")
            if not rs.exists() or rs.stat().st_size == 0: return
            try:
                from scour import scour
                op = scour.sanitizeOptions(); op.strip_comments=True; op.digits=2; op.indent_type="none"
                out_p.write_text(scour.scourString(rs.read_text(encoding="utf-8"), op), encoding="utf-8")
            except Exception: out_p.write_text(rs.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"[VTracer] saved {out_p.stat().st_size:,} bytes")
    except Exception as e: print(f"[VTracer] skip: {e}")

def render_svg(svg_txt, ll, ov=None, sz=512):
    import cairosvg
    st = "<style>" + "".join(f".av-{li['name']}{{fill:{ov(li) if ov else li['color']}}}" for li in ll) + "</style>"
    pb = cairosvg.svg2png(bytestring=re.sub(r"<style>[\s\S]*?</style>", lambda _: st, svg_txt, count=1).encode(), output_width=sz, output_height=sz)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf: tf.write(pb); tmp = tf.name
    try: return np.asarray(Image.open(tmp).convert("RGB"), np.uint8)
    finally: os.remove(tmp)

def write_qa_html(orig, svg_txt, ll, vt_p, man):
    rep = {"version":"3","ssim":None,"layers":len(man["layers"]),"paths":sum(l["pieceCount"] for l in man["layers"])}
    try:
        import cairosvg
        v5 = render_svg(svg_txt, ll, None, 512)
        sc = float(ssim(cv2.resize(orig,(512,512),interpolation=cv2.INTER_AREA), v5, channel_axis=-1, data_range=255))
        rep["ssim"] = round(sc, 4); print(f"[QA] SSIM={sc:.4f}")
        t, pd = 280, 16; cm = Image.new("L",(t,t),0); ImageDraw.Draw(cm).ellipse((4,4,t-4,t-4),fill=255)
        def ct(a):
            o = Image.new("RGBA", (t, t), (18, 16, 22, 255))
            o.paste(Image.fromarray(a).resize((t, t), Image.Resampling.LANCZOS).convert("RGBA"), (0, 0), cm)
            return o
        tiles = [("Original", ct(orig)), (f"v3 (SSIM {sc:.3f})", ct(v5))]
        if vt_p.exists():
            try:
                vb = cairosvg.svg2png(url=str(vt_p), output_width=t, output_height=t)
                with tempfile.NamedTemporaryFile(suffix=".png",delete=False) as tf: tf.write(vb); vp=tf.name
                try: tiles.append(("VTracer Full", ct(np.asarray(Image.open(vp).convert("RGB")))))
                finally: os.remove(vp)
            except Exception: pass
        for lbl, bg, pat, sh in [("Purple D","#644667","#e0bbe1","#2b3248"),("Blue D","#354c7b","#aec6ff","#1e3050"),("Green L","#abeab9","#2f6a43","#255237"),("Amber D","#694700","#f1c37c","#47300d"),("Mono D","#3d3d3d","#b5b5b5","#1c1c1c")]:
            ov = lambda li,b=bg,p=pat,s=sh: b if li["family"]=="bg" else (mix(p,b,max(.45,1-li["shade_idx"]*.24)) if li["family"]=="pattern" else (mix(s,"#0b0e16",max(.42,1-li["shade_idx"]*.22)) if li["family"]=="shirt" else (mix(s,"#ffffff",.62) if li["family"]=="shirt_btn" else li["color"])))
            tiles.append((lbl, ct(render_svg(svg_txt, ll, ov, t))))
        cols, rows = 4, (len(tiles)+3)//4
        im = Image.new("RGB",(cols*t+(cols+1)*pd, rows*(t+28)+(rows+1)*pd),(18,16,22)); dr = ImageDraw.Draw(im)
        for i,(lbl,ti) in enumerate(tiles): r,c=divmod(i,cols); x,y=pd+c*(t+pd),pd+r*(t+28+pd); im.paste(ti.convert("RGB"),(x,y)); dr.text((x+10,y+t+6),lbl,fill=(240,232,244))
        im.save(OUTPUT_DIR/"preview-compare.png")
    except Exception as e: print(f"[QA] skip: {e}")
    (OUTPUT_DIR/"report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if sp := os.environ.get("GITHUB_STEP_SUMMARY",""):
        with open(sp,"a",encoding="utf-8") as sf:
            sf.write(f"## Avatar v3 Summary\n- SSIM: `{rep['ssim']}` | Layers: `{rep['layers']}` | Paths: `{rep['paths']}`\n\n|#|Layer|Family|Paths|Hex|\n|---:|:---|:---|---:|:---|\n")
            sf.writelines(f"|{l['index']}|`{l['name']}`|{l['family']}|{l['pieceCount']}|`{l['defaultColor']}`|\n" for l in man["layers"])
    gc = lambda f, fb: next((x["color"] for x in ll if f(x)), fb)
    bg_h, pt_h, sh_h, bt_h, hr_h = gc(lambda x:x["name"]=="bg","#e4c8ff"), gc(lambda x:x["family"]=="pattern","#c49eee"), gc(lambda x:x["family"]=="shirt","#a2bef2"), gc(lambda x:x["family"]=="shirt_btn","#c4d8f8"), gc(lambda x:x["name"]=="hair-base","#08080a")
    trs = ",".join(f'{{n:{n!r},l:{{b:{lpc!r},p:{mix(lp,lpc,.42)!r},s:{mix(lp,"#1a2030",.58)!r},t:{mix(lp,"#ffffff",.48)!r}}},d:{{b:{dpc!r},p:{mix(dp,dpc,.48)!r},s:{mix(dsc,"#101622",.72)!r},t:{mix(dp,dsc,.55)!r}}}}}' for n,lp,lpc,dp,dpc,dsc in THEMES)
    cks = "".join(f'<label class="c"><input type="checkbox" checked data-l="layer-{l["name"]}"><i style="background:{l["defaultColor"]}"></i>{l["name"]} ({l["pieceCount"]})</label>' for l in man["layers"])
    (OUTPUT_DIR/"preview.html").write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Avatar v3 Inspector</title>
<style>:root{{--av-bg:{bg_h};--av-pattern:{pt_h};--av-shirt:{sh_h};--av-shirt-btn:{bt_h};--av-hair-base:{hr_h}}}body{{margin:0;padding:18px;font-family:system-ui,sans-serif;background:#141118;color:#f2e8f6;display:flex;flex-direction:column;align-items:center;gap:12px}}.st{{width:min(320px,82vw);aspect-ratio:1;border-radius:50%;overflow:hidden}}.st svg{{width:100%;height:100%;display:block}}.st svg *{{transition:fill .25s,opacity .2s}}.r{{display:flex;flex-wrap:wrap;gap:6px;justify-content:center;max-width:740px}}button{{border:0;border-radius:99px;padding:7px 13px;background:#2b2333;color:#f2e8f6;font-weight:600;cursor:pointer}}button.a{{background:#e0bbe1;color:#361c3a}}.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:6px;width:min(740px,100%);background:#1e1824;padding:12px;border-radius:16px}}.c{{display:flex;align-items:center;gap:6px;font-size:12px;background:#2b2333;padding:5px 8px;border-radius:8px}}.c i{{width:12px;height:12px;border-radius:3px;border:1px solid #fff3}}</style></head>
<body><div class="st">{svg_txt}</div><div class="r"><button id="m" class="a">Dark</button></div><div class="r" id="th"></div>
<div class="r"><label>BG <input type="color" id="pb" value="{bg_h}"></label><label>Pat <input type="color" id="pp" value="{pt_h}"></label><label>Shirt <input type="color" id="ps" value="{sh_h}"></label><label>Btn <input type="color" id="pt" value="{bt_h}"></label></div>
<div class="g">{cks}</div><script>const T=[{trs}];let d=1,i=0,R=document.documentElement.style,tb=document.getElementById("th"),mb=document.getElementById("m");
function ap(){{let p=T[i][d?"d":"l"];R.setProperty("--av-bg",p.b);R.setProperty("--av-pattern",p.p);R.setProperty("--av-shirt",p.s);R.setProperty("--av-shirt-btn",p.t);document.getElementById("pb").value=p.b;document.getElementById("pp").value=p.p;document.getElementById("ps").value=p.s;document.getElementById("pt").value=p.t;document.body.style.background=d?"#141118":"#faf5fc";document.body.style.color=d?"#f2e8f6":"#261e29";[...tb.children].forEach((b,k)=>b.classList.toggle("a",k===i));mb.textContent=d?"Dark":"Light"}}
T.forEach((t,k)=>{{let b=document.createElement("button");b.textContent=t.n;b.onclick=()=>{{i=k;ap()}};tb.appendChild(b)}});mb.onclick=()=>{{d^=1;ap()}};
[["pb","--av-bg"],["pp","--av-pattern"],["ps","--av-shirt"],["pt","--av-shirt-btn"]].forEach(([id,v])=>document.getElementById(id).oninput=e=>R.setProperty(v,e.target.value));
document.querySelectorAll("input[data-l]").forEach(c=>c.onchange=()=>{{let g=document.getElementById(c.dataset.l);if(g)g.style.opacity=c.checked?1:0}});ap()</script></body></html>""", encoding="utf-8")

def main():
    t0 = time.time(); OUTPUT_DIR.mkdir(parents=True, exist_ok=True); LAYERS_DIR.mkdir(parents=True, exist_ok=True); DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    src = find_src(); print(f"[Input] {src} | WORK={WORK_SIZE} | lxml={HAS_LXML}")
    raw = np.asarray(Image.open(src).convert("RGBA").resize((WORK_SIZE, WORK_SIZE), Image.Resampling.LANCZOS), np.uint8)
    valid, rgb = raw[...,3] > 128, prep_flat(raw[...,:3])
    person = seg_person(rgb, valid)
    Image.fromarray(np.where(person,255,0).astype(np.uint8),"L").save(DEBUG_DIR/"00_person_matte.png")
    ll = []
    for nm, fam, col, si, sc, m, ma, turd, amax, opt in decompose_all(rgb, valid, person):
        pcs = [] if m is None else trace_pieces(m, nm, rgb, ma, turd, amax, opt)
        if nm == "bg" or pcs:
            ll.append({"name":nm,"family":fam,"color":col,"shade_idx":si,"shade_cnt":sc,"pieces":pcs})
            print(f"[Shade] {nm:14s}: {1 if nm=='bg' else len(pcs):3d} path(s) | {col}")
    svg_txt, man = write_outputs(ll)
    vt_p = OUTPUT_DIR/"avatar-vtracer-full.svg"; run_vtracer(rgb, vt_p)
    write_qa_html(raw[...,:3], svg_txt, ll, vt_p, man)
    print(f"[Done] {time.time()-t0:.1f}s | {len(man['layers'])} shade layers | {sum(l['pieceCount'] for l in man['layers'])} paths")

if __name__ == "__main__":
    main()
