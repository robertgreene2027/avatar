#!/usr/bin/env python3
"""Hybrid Avatar: Lossless Head/Hair/Lips/Neck + Black Shirt-Ink PNG over Dynamic XML/SVG BG, Pattern & Shirt."""
import base64, json, os, re, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.color import rgb2lab
from skimage.morphology import disk, remove_small_objects
from sklearn.cluster import KMeans
try:
    from lxml import etree as ET
    LXML = True
except ImportError:
    from xml.etree import ElementTree as ET
    LXML = False

WORK_SIZE = int(os.environ.get("WORK_SIZE", "2048"))
PNG_SIZE = int(os.environ.get("PNG_SIZE", "1024"))
CLEAN_MARK = os.environ.get("CLEAN_CORNER_MARK", "0") == "1"
VIEW, MAX_PCS = 1024, 160
IN_DIR, OUT_DIR, LAY_DIR, DBG_DIR = Path("input"), Path("output"), Path("output/layers"), Path("debug_masks")
TOK_RE = re.compile(r"[MmLlHhVvCcSsZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
TR_T = re.compile(r"translate\(\s*([-+eE.\d]+)(?:[\s,]+([-+eE.\d]+))?\s*\)")
TR_S = re.compile(r"scale\(\s*([-+eE.\d]+)(?:[\s,]+([-+eE.\d]+))?\s*\)")
NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
ANS = "http://schemas.android.com/apk/res/android"
SNS = "http://www.w3.org/2000/svg"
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
    a, b = [int(h1[i:i+2],16) for i in (1,3,5)], [int(h2[i:i+2],16) for i in (1,3,5)]
    return "#" + "".join(f"{max(0,min(255,round(x*w+y*(1-w)))):02x}" for x, y in zip(a, b))
def med_hex(rgb, m, fb="#808080"):
    if not m.any(): return fb
    c = np.median(rgb[m], axis=0).astype(int)
    return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"
def rm_small(m, n=16):
    m = m.astype(bool)
    if n > 0 and m.any():
        try: m = remove_small_objects(m, min_size=n)
        except TypeError: m = remove_small_objects(m, max_size=n - 1)
    return m
def to_xml(r):
    if LXML: return ET.tostring(r, encoding="unicode", pretty_print=True)
    if hasattr(ET, "indent"): ET.indent(r, space="  ")
    return ET.tostring(r, encoding="unicode")
def vec_root():
    at = {f"{{{ANS}}}width":"512dp",f"{{{ANS}}}height":"512dp",f"{{{ANS}}}viewportWidth":str(VIEW),f"{{{ANS}}}viewportHeight":str(VIEW)}
    if LXML: return ET.Element("vector", at, nsmap={"android": ANS})
    ET.register_namespace("android", ANS); return ET.Element("vector", at)
def find_src():
    for nm in ("avatar.png","avatar.webp","avatar.jpg","avatar.jpeg"):
        if (IN_DIR/nm).exists(): return IN_DIR/nm
    for e in (".png",".webp",".jpg",".jpeg"):
        ms = sorted(IN_DIR.glob(f"*{e}"))
        if ms: return ms[0]
    raise FileNotFoundError(f"No avatar image in {IN_DIR}/")

def clean_corner(rgb):
    if not CLEAN_MARK: return rgb
    H, W, _ = rgb.shape; x0, y0 = int(W*0.8), int(H*0.8)
    rl = rgb2lab(rgb[y0:H, x0:W].astype(np.float32)/255.0)
    lbl, n = ndimage.label((rl[...,0] > float(np.median(rl[...,0]))+10) & (rl[...,0] > 45))
    wm = np.zeros((H, W), np.uint8)
    for i in range(1, n+1):
        c = lbl==i; a = int(c.sum())
        if H*W*0.00018 <= a <= H*W*0.005:
            ys, xs = np.where(c); bh, bw = max(1,int(ys.max()-ys.min()+1)), max(1,int(xs.max()-xs.min()+1))
            if 0.68 <= bw/bh <= 1.45 and 0.25 <= a/(bw*bh) <= 0.62: wm[y0:H,x0:W][c] = 255
    return cv2.inpaint(rgb, cv2.dilate(wm, np.ones((7,7),np.uint8)), 5, cv2.INPAINT_TELEA) if wm.any() else rgb

def seg_person(rgb, valid):
    from rembg import new_session, remove
    pil = Image.fromarray(cv2.resize(rgb, (1024,1024), interpolation=cv2.INTER_AREA))
    ps, ws = [], []
    for mn, w in (("isnet-anime", 0.58), ("u2net_human_seg", 0.42)):
        try: ps.append(np.asarray(remove(pil, session=new_session(mn), only_mask=True), np.float32)/255.0); ws.append(w); print(f"[AI] {mn} ok")
        except Exception as e: print(f"[AI] {mn} skip: {e}")
    if not ps: ps.append(np.asarray(remove(pil, session=new_session("u2net"), only_mask=True), np.float32)/255.0); ws.append(1.0)
    ens = sum(p*(w/sum(ws)) for p, w in zip(ps, ws))
    raw = (cv2.resize(ens, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR) > 0.42) & valid
    lbl, num = ndimage.label(raw)
    if num > 1:
        sz = ndimage.sum(raw, lbl, range(1, num+1))
        raw = np.isin(lbl, [i+1 for i, v in enumerate(sz) if v >= float(np.max(sz))*0.10])
    return raw

def split_shades(mask, rgb, lab, max_k=3, min_f=0.01, min_de=3.8, min_o=40):
    idx = np.flatnonzero(mask); tot = idx.size
    if tot < max(80, min_o): return []
    H, W = mask.shape; pts = lab.reshape(-1, 3)[idx]
    ft = np.column_stack([pts[:,0]*1.15, pts[:,1], pts[:,2]])
    fit = ft[np.random.default_rng(42).choice(tot, 24000, replace=False)] if tot > 24000 else ft
    bk, bl = 1, np.zeros(tot, np.int32)
    for k in range(max_k, 1, -1):
        km = KMeans(n_clusters=k, n_init=8, random_state=42).fit(fit)
        cs = km.cluster_centers_.copy(); cs[:,0] /= 1.15
        if min(float(np.linalg.norm(cs[a]-cs[b])) for a in range(k) for b in range(a+1, k)) < min_de: continue
        lb = km.predict(ft)
        if float(np.bincount(lb, minlength=k).min()) / tot < min_f: continue
        bk, bl = k, lb; break
    if bk == 1:
        m = rm_small(mask, min_o)
        return [(m, med_hex(rgb, m), float(pts[:,0].mean()))] if m.any() else []
    out = []
    for cid in range(bk):
        sel = bl==cid; f = np.zeros(H*W, bool); f[idx[sel]] = True; m = rm_small(f.reshape(H, W), min_o)
        if m.any(): out.append((m, med_hex(rgb, m), float(pts[sel,0].mean())))
    return sorted(out, key=lambda x: x[2], reverse=True)

def build_hybrid(rgb, raw_p, valid):
    H, W, _ = rgb.shape
    lab = rgb2lab(rgb.astype(np.float32)/255.0); L, A, B = lab[...,0], lab[...,1], lab[...,2]; C = np.hypot(A, B)
    # 1. Rescue spiky black hair tips + fill interior holes + border-only bg
    near = ndimage.binary_dilation(raw_p, iterations=max(6, W//180)) & (~raw_p) & valid
    filled = ndimage.binary_fill_holes(raw_p | (near & ((L<14)|((L<24)&(C<12))))) & valid
    bl, bn = ndimage.label(valid & (~filled))
    person = valid & (~np.isin(bl, list((set(bl[0,:])|set(bl[H-1,:])|set(bl[:,0])|set(bl[:,W-1]))-{0}))) if bn > 0 else filled
    bg_reg = valid & (~person)
    bg_rgb = np.median(rgb[bg_reg], axis=0).astype(np.float32) if bg_reg.any() else np.array([226.,198.,255.])
    bg_L = float(rgb2lab(np.array([[bg_rgb/255.0]], np.float32))[0,0,0])
    ink_c = np.array([6.,6.,8.], np.float32); vec = ink_c - bg_rgb; vn2 = max(1.0, float(np.dot(vec, vec)))

    ys, xs = np.where(person); y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    ph, pw = max(1, y1-y0), max(1, x1-x0); yy, xx = np.mgrid[0:H, 0:W]
    # 2. Sample central face skin (keeps face, ears, lips & V-neck skin in lossless PNG)
    fs = person & (yy>y0+ph*.30)&(yy<y0+ph*.56)&(xx>x0+pw*.36)&(xx<x0+pw*.64)&(L>42)&(A>2.5)&(B>4)
    if fs.sum() > 200:
        sm = np.median(lab[fs], axis=0)
        is_skin = (np.hypot(A-sm[1], B-sm[2]) < 24.0) & (L>38) & (A>1.5) & (B>3)
    else: is_skin = (A>2.5) & (B>4) & (L>38)

    # 3. Shirt cloth domain (excludes skin; includes inner collar notch & button fills)
    is_dark = (L<8.5) | ((L<14.5)&(C<10.5))
    sh_cloth = rm_small(person & (yy>y0+ph*.62) & (~is_skin) & (~is_dark), max(120, W//6))
    sh_close = ndimage.binary_closing(sh_cloth, structure=disk(max(10, W//72))) & person & (~is_skin)
    sh_h = ndimage.binary_fill_holes(sh_close) & (~sh_close) & person & (~is_skin)
    hl, hn = ndimage.label(sh_h)
    sh_dom = sh_close | (np.isin(hl, [i+1 for i,s in enumerate(ndimage.sum(sh_h,hl,range(1,hn+1))) if s<=int(H*W*.015)]) if hn>0 else False)
    sl, sn = ndimage.label(sh_dom)
    if sn > 1:
        ssz = ndimage.sum(sh_dom, sl, range(1, sn+1))
        sh_dom = np.isin(sl, [i+1 for i, s in enumerate(ssz) if s >= float(np.max(ssz))*0.04])

    # 4. Head/Hair/Face/Ears/Eyes/Lips/Neck PNG (never fill over shirt)
    hmask = person & (~sh_dom)
    up_h = hmask & (yy < y0 + ph*0.68)
    hm_h = ndimage.binary_fill_holes(up_h) & (~up_h) & person & (~sh_dom)
    if hm_h.any():
        hhl, hhn = ndimage.label(hm_h)
        hmask |= np.isin(hhl, [i+1 for i,s in enumerate(ndimage.sum(hm_h,hhl,range(1,hhn+1))) if s<=int(H*W*.004)])
    near_sh = ndimage.binary_dilation(sh_dom, iterations=max(4, W//220))
    h_solid = hmask & (~(near_sh & is_dark & (~is_skin) & (yy > y0+ph*0.65)))
    hd_rgba = np.zeros((H, W, 4), np.uint8); hd_rgba[...,:3] = rgb; ha = np.where(h_solid, 255.0, 0.0)
    # Color decontamination strictly on exterior hair/head border touching true background
    rim = ndimage.binary_dilation(bg_reg, iterations=max(4,W//300)) & ndimage.binary_dilation(h_solid, iterations=max(4,W//300)) & (~near_sh) & (yy < y0+ph*.78)
    if rim.any():
        proj = np.sum((rgb[rim].astype(np.float32) - bg_rgb)*vec, axis=-1) / vn2
        pc = np.clip((proj - 0.16) / 0.68, 0.0, 1.0)
        edge = (~is_skin[rim]) & ((L[rim] < min(58.0, bg_L - 6.0)) if bg_L > 40 else (proj > 0.16))
        ha[rim] = np.where(edge, pc*255.0, ha[rim])
        hd_rgba[rim,:3] = np.clip(np.where(edge[...,None], ink_c, hd_rgba[rim,:3].astype(np.float32)), 0, 255).astype(np.uint8)
    hd_rgba[...,3] = np.clip(ha, 0, 255).astype(np.uint8)

    # 5. Pure-black anti-aliased shirt-ink.png (collar, notch, placket, creases & buttons)
    sh_L = float(np.median(L[sh_cloth])) if sh_cloth.any() else 75.0
    ia = np.clip((max(28.0, min(52.0, sh_L-14.0)) - L) / max(18.0, min(42.0, sh_L-24.0)), 0, 1) if sh_L >= 42 else np.clip((14-L)/9,0,1)*np.clip((14-C)/10,0,1)
    sia = np.where(ndimage.binary_dilation(sh_dom, iterations=max(5,W//200)) & person & (~is_skin), ia*255.0, 0.0)
    sia[sia < 20] = 0
    sh_ink = np.zeros((H, W, 4), np.uint8); sh_ink[...,:3] = (6,6,8); sh_ink[...,3] = np.clip(sia,0,255).astype(np.uint8)

    # 6. Combined character-fg.png = shirt-ink OVER head-only
    hf, sf = hd_rgba[...,3:4].astype(np.float32)/255.0, sh_ink[...,3:4].astype(np.float32)/255.0
    oa = sf + hf*(1.0 - sf)
    char_fg = np.zeros((H, W, 4), np.uint8)
    char_fg[...,:3] = np.clip(np.where(oa>1e-4, (sh_ink[...,:3]*sf + hd_rgba[...,:3]*hf*(1-sf))/np.maximum(oa,1e-4), 0), 0, 255).astype(np.uint8)
    char_fg[...,3] = np.clip(oa[...,0]*255.0, 0, 255).astype(np.uint8)

    # 7. Dynamic SVG plan: ONLY bg, bg-pattern & shirt folds (bleed 3px inside person)
    bg_sh = split_shades(bg_reg, rgb, lab, 3, 0.005, 3.8, max(24, W//32))
    bg_hex, pat_sh = "#e4c8ff", []
    if bg_sh:
        be = max(bg_sh, key=lambda x: int(x[0].sum())); bg_hex = be[1]; pat_sh = [x for x in bg_sh if x is not be]
    sh_rgb = cv2.cvtColor(cv2.bilateralFilter(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 7, 20, 20), cv2.COLOR_BGR2RGB)
    sh_sh = split_shades(sh_cloth, sh_rgb, rgb2lab(sh_rgb.astype(np.float32)/255.0), 3, 0.02, 4.2, max(60, W//12))
    sh_bleed = ndimage.binary_dilation(sh_dom, iterations=max(3, W//300)) & person
    plan = [("bg", "bg", bg_hex, 0, None, 0, 0, 0)]
    for i, (m, c, _) in enumerate(pat_sh):
        plan.append((f"bg-pattern-{i+1}" if len(pat_sh)>1 else "bg-pattern", "pattern", c, i, m, max(28,W//36), 12, 1.05))
    if sh_sh:
        for i, (m, c, _) in enumerate(sh_sh):
            plan.append((f"shirt-s{i+1}", "shirt", c, i, sh_bleed if i==0 else m, max(60,W//12), 10, 1.02))
    else:
        plan.append(("shirt-s1", "shirt", med_hex(rgb, sh_cloth, "#a2bef2"), 0, sh_bleed, max(60,W//12), 10, 1.02))
    return person, hd_rgba, sh_ink, char_fg, plan

def bake_path(d_str, tx, ty, sx, sy):
    toks = TOK_RE.findall(d_str); out, i, n, cmd = [], 0, len(toks), None; cx = cy = sx0 = sy0 = 0.0
    fmt = lambda v: ("0" if (s := f"{v:.1f}") == "-0.0" else (s[:-2] if s.endswith(".0") else s))
    tr = lambda x, y: (tx + x*sx, ty + y*sy)
    while i < n:
        if len(toks[i]) == 1 and toks[i].isalpha():
            cmd = toks[i]; i += 1
            if cmd in "Zz": out.append("Z"); cx, cy = sx0, sy0; continue
        if cmd in "Mm":
            x,y=float(toks[i]),float(toks[i+1]); i+=2; cx,cy=(cx+x,cy+y) if cmd=="m" else (x,y); sx0,sy0=cx,cy
            px,py=tr(cx,cy); out.append(f"M{fmt(px)} {fmt(py)}"); cmd="l" if cmd=="m" else "L"
        elif cmd in "Ll":
            x,y=float(toks[i]),float(toks[i+1]); i+=2; cx,cy=(cx+x,cy+y) if cmd=="l" else (x,y)
            px,py=tr(cx,cy); out.append(f"L{fmt(px)} {fmt(py)}")
        elif cmd in "Hh": x=float(toks[i]); i+=1; cx=cx+x if cmd=="h" else x; px,py=tr(cx,cy); out.append(f"L{fmt(px)} {fmt(py)}")
        elif cmd in "Vv": y=float(toks[i]); i+=1; cy=cy+y if cmd=="v" else y; px,py=tr(cx,cy); out.append(f"L{fmt(px)} {fmt(py)}")
        elif cmd in "Cc":
            x1,y1,x2,y2,x,y=map(float,toks[i:i+6]); i+=6
            if cmd=="c": x1+=cx; y1+=cy; x2+=cx; y2+=cy; x+=cx; y+=cy
            cx,cy=x,y; p1,p2,p3=tr(x1,y1),tr(x2,y2),tr(x,y)
            out.append(f"C{fmt(p1[0])} {fmt(p1[1])} {fmt(p2[0])} {fmt(p2[1])} {fmt(p3[0])} {fmt(p3[1])}")
        elif cmd in "Ss":
            x2,y2,x,y=map(float,toks[i:i+4]); i+=4
            if cmd=="s": x2+=cx; y2+=cy; x+=cx; y+=cy
            cx,cy=x,y; p2,p3=tr(x2,y2),tr(x,y); out.append(f"S{fmt(p2[0])} {fmt(p2[1])} {fmt(p3[0])} {fmt(p3[1])}")
        else: raise ValueError(f"Bad SVG cmd: {cmd}")
    return "".join(out)

def trace_pieces(mask, name, min_a, turd, amax):
    DBG_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.where(mask,255,0).astype(np.uint8), "L").save(DBG_DIR/f"{name}.png")
    if int(mask.sum()) < min_a: return []
    H, W = mask.shape; sc = VIEW/float(W)
    lbl, _ = ndimage.label(mask, structure=np.ones((3,3), np.uint8))
    comps = []
    for i, sl in enumerate(ndimage.find_objects(lbl), 1):
        if sl is None: continue
        ys, xs = sl; sf = lbl[ys, xs] == i; a = int(sf.sum())
        if a >= min_a: comps.append((a, ys.start, ys.stop, xs.start, xs.stop, sf))
    if not comps: return []
    over = None
    if len(comps) > MAX_PCS:
        comps.sort(key=lambda c: c[0], reverse=True); over = np.zeros((H, W), bool)
        for _, y0, y1, x0, x1, sf in comps[MAX_PCS-1:]: over[y0:y1, x0:x1] |= sf
        comps = comps[:MAX_PCS-1]
    comps.sort(key=lambda c: (c[1]//max(1, H//16), c[3]))
    pad, jobs = 8, []
    for pi, (a, y0, y1, x0, x1, sf) in enumerate(comps, 1):
        px0, py0, px1, py1 = max(0,x0-pad), max(0,y0-pad), min(W,x1+pad), min(H,y1+pad)
        pd = np.zeros((py1-py0, px1-px0), bool); pd[y0-py0:y1-py0, x0-px0:x1-px0] = sf
        jobs.append((f"{name}-{pi:03d}", pd, px0, py0, a))
    if over is not None and over.any():
        yo, xo = np.where(over); py0, py1, px0, px1 = max(0,int(yo.min())-pad), min(H,int(yo.max())+1+pad), max(0,int(xo.min())-pad), min(W,int(xo.max())+1+pad)
        jobs.append((f"{name}-rest", over[py0:py1, px0:px1], px0, py0, int(over.sum())))
    def run(j):
        with tempfile.TemporaryDirectory() as td:
            bmp, svg = Path(td)/"c.bmp", Path(td)/"c.svg"
            Image.fromarray(np.where(j[1],0,255).astype(np.uint8), "L").save(bmp)
            subprocess.run(["potrace", str(bmp), "-s", "-t", str(turd), "-a", f"{amax:.2f}", "-O", "0.18", "-o", str(svg)], check=True)
            root = ET.fromstring(svg.read_bytes())
        g = next((el for el in root.iter() if ltag(el.tag) == "g"), None)
        if g is None: raise RuntimeError("Missing <g> in potrace SVG")
        ts = g.attrib.get("transform", "")
        if "translate(" not in ts or "scale(" not in ts: raise RuntimeError(f"Bad <g> transform: {ts!r}")
        mt, ms = TR_T.search(ts), TR_S.search(ts)
        tx, ty = (float(mt.group(1))+j[2])*sc, (float(mt.group(2) or 0)+j[3])*sc
        sx, sy = float(ms.group(1))*sc, float(ms.group(2) or ms.group(1))*sc
        d = " ".join(bake_path(p.attrib["d"], tx, ty, sx, sy) for p in g.iter() if ltag(p.tag)=="path" and p.attrib.get("d"))
        if d:
            vs = [float(v) for v in NUM_RE.findall(d)]
            if vs and (min(vs) < -40 or max(vs) > VIEW + 40): raise RuntimeError(f"Bounds error: {min(vs):.1f}..{max(vs):.1f}")
        return {"id": j[0], "d": d, "area_px": j[4]} if d else None
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as ex:
        return [r for r in ex.map(run, jobs) if r]

def css_fill(li):
    c, f, si = li["color"], li["family"], li["shade_idx"]
    if f == "bg": return f"var(--av-bg, {c})"
    if f == "pattern": return f"var(--av-pattern-{si+1}, color-mix(in srgb, var(--av-pattern, {c}) {max(45,100-si*24)}%, var(--av-bg, #000)))"
    return f"var(--av-shirt, {c})" if si==0 else f"var(--av-shirt-s{si+1}, color-mix(in srgb, var(--av-shirt, {c}) {max(42,100-si*22)}%, #0b0e16))"

def write_svg_xml(ll, target_svg, target_xml):
    sr = ET.Element("svg", {"xmlns":SNS,"viewBox":f"0 0 {VIEW} {VIEW}","width":"100%","height":"100%"})
    if target_xml is not None: ET.SubElement(sr, "style").text = "\n" + "\n".join(f"  .av-{li['name']}{{fill:{css_fill(li)}}}" for li in ll) + "\n"
    xr = vec_root()
    for li in ll:
        nm, pcs = li["name"], li["pieces"]
        sg = ET.SubElement(sr, "g", {"id":f"layer-{nm}","class":f"av-{nm}"} if target_xml else {"id":f"layer-{nm}","fill":li["color"]})
        xg = ET.SubElement(xr, "group", {f"{{{ANS}}}name":f"layer_{nm.replace('-','_')}"})
        if nm == "bg":
            ET.SubElement(sg, "rect", {"id":"bg-canvas","width":str(VIEW),"height":str(VIEW)})
            ET.SubElement(xg, "path", {f"{{{ANS}}}name":"bg_canvas",f"{{{ANS}}}fillColor":li["color"],f"{{{ANS}}}pathData":f"M0 0H{VIEW}V{VIEW}H0Z"})
        else:
            for p in pcs:
                ET.SubElement(sg, "path", {"id":p["id"],"d":p["d"]})
                ET.SubElement(xg, "path", {f"{{{ANS}}}name":p["id"].replace("-","_"),f"{{{ANS}}}fillColor":li["color"],f"{{{ANS}}}pathData":p["d"]})
    sv, xm = to_xml(sr), '<?xml version="1.0" encoding="utf-8"?>\n' + to_xml(xr)
    ET.fromstring(sv.encode()); ET.fromstring(xm.encode())
    target_svg.write_text(sv, encoding="utf-8")
    if target_xml: target_xml.write_text(xm, encoding="utf-8")
    return sv

def write_all(orig_rgb, ll, hd_rgba, sh_ink, char_fg):
    for arr, nm in ((hd_rgba,"head-only.png"), (sh_ink,"shirt-ink.png"), (char_fg,"character-fg.png")):
        Image.fromarray(arr, "RGBA").resize((PNG_SIZE, PNG_SIZE), Image.Resampling.LANCZOS).save(OUT_DIR/nm, optimize=True)
    bg_svg = write_svg_xml(ll, OUT_DIR/"avatar-bg-shirt.svg", OUT_DIR/"avatar-bg-shirt.xml")
    fg_b64 = base64.b64encode((OUT_DIR/"character-fg.png").read_bytes()).decode("ascii")
    hyb = ET.fromstring(bg_svg.encode("utf-8"))
    ET.SubElement(ET.SubElement(hyb, "g", {"id":"layer-character-fg-png"}), "image", {
        "x":"0","y":"0","width":str(VIEW),"height":str(VIEW),"href":f"data:image/png;base64,{fg_b64}","preserveAspectRatio":"xMidYMid meet"})
    (OUT_DIR/"avatar-hybrid.svg").write_text(to_xml(hyb), encoding="utf-8")

    LAY_DIR.mkdir(parents=True, exist_ok=True)
    for old in list(LAY_DIR.glob("*.svg")) + list(LAY_DIR.glob("*.xml")): old.unlink()
    man = {"mode":"hybrid-png-svg","viewBox":[VIEW,VIEW],"pngSize":PNG_SIZE,"pngLayers":["head-only.png","shirt-ink.png","character-fg.png"],"svgLayers":[]}
    for i, li in enumerate(ll, 1):
        fn = f"{i:02d}_{li['name'].replace('-','_')}"
        write_svg_xml([li], LAY_DIR/f"{fn}.svg", None)
        xr = vec_root(); xg = ET.SubElement(xr, "group", {f"{{{ANS}}}name":f"layer_{li['name'].replace('-','_')}"})
        if li["name"] == "bg": ET.SubElement(xg, "path", {f"{{{ANS}}}name":"bg_canvas",f"{{{ANS}}}fillColor":li["color"],f"{{{ANS}}}pathData":f"M0 0H{VIEW}V{VIEW}H0Z"})
        else:
            for p in li["pieces"]: ET.SubElement(xg, "path", {f"{{{ANS}}}name":p["id"].replace("-","_"),f"{{{ANS}}}fillColor":li["color"],f"{{{ANS}}}pathData":p["d"]})
        (LAY_DIR/f"{fn}.xml").write_text('<?xml version="1.0" encoding="utf-8"?>\n'+to_xml(xr), encoding="utf-8")
        man["svgLayers"].append({"index":i,"name":li["name"],"family":li["family"],"defaultColor":li["color"],"cssFill":css_fill(li),"pieceCount":1 if li["name"]=="bg" else len(li["pieces"])})
    (LAY_DIR/"manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")

    try:
        import cairosvg
        t, pd = 280, 16; cm = Image.new("L",(t,t),0); ImageDraw.Draw(cm).ellipse((4,4,t-4,t-4),fill=255)
        fg_t = Image.fromarray(char_fg,"RGBA").resize((t,t),Image.Resampling.LANCZOS)
        hd_t = Image.fromarray(hd_rgba,"RGBA").resize((t,t),Image.Resampling.LANCZOS)
        ct = lambda im: (o:=Image.new("RGBA",(t,t),(18,16,22,255)), o.paste(im,(0,0),cm))[0]
        def comp(bg, pat, sh):
            st = "<style>" + "".join(f".av-{li['name']}{{fill:{bg if li['family']=='bg' else (mix(pat,bg,max(.45,1-li['shade_idx']*.24)) if li['family']=='pattern' else mix(sh,'#0b0e16',max(.42,1-li['shade_idx']*.22)))}}}" for li in ll) + "</style>"
            pb = cairosvg.svg2png(bytestring=re.sub(r"<style>[\s\S]*?</style>", lambda _: st, bg_svg, count=1).encode(), output_width=t, output_height=t)
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf: tf.write(pb); tmp = tf.name
            try: base = Image.open(tmp).convert("RGBA")
            finally: os.remove(tmp)
            return ct(Image.alpha_composite(base, fg_t))
        chk = Image.new("RGBA",(t,t),(210,210,216,255)); dc = ImageDraw.Draw(chk)
        for yy in range(0,t,20):
            for xx in range(0,t,20):
                if ((xx//20)+(yy//20))%2: dc.rectangle((xx,yy,xx+19,yy+19),fill=(165,165,175,255))
        tiles = [("Original",ct(Image.fromarray(orig_rgb).resize((t,t),Image.Resampling.LANCZOS).convert("RGBA"))),("Head PNG",ct(Image.alpha_composite(chk,hd_t))),
                 ("Purple D",comp("#644667","#e0bbe1","#2b3248")),("Blue D",comp("#354c7b","#aec6ff","#1e3050")),
                 ("Green L",comp("#abeab9","#2f6a43","#255237")),("Amber D",comp("#694700","#f1c37c","#47300d")),
                 ("Coral L",comp("#ffd0cb","#944741","#5a2b28")),("Mono D",comp("#3d3d3d","#b5b5b5","#1c1c1c"))]
        sh_im = Image.new("RGB",(4*t+5*pd, 2*(t+28)+3*pd),(18,16,22)); dr = ImageDraw.Draw(sh_im)
        for i,(lbl,ti) in enumerate(tiles): r,c=divmod(i,4); x,y=pd+c*(t+pd),pd+r*(t+28+pd); sh_im.paste(ti.convert("RGB"),(x,y)); dr.text((x+10,y+t+6),lbl,fill=(240,232,244))
        sh_im.save(OUT_DIR/"preview-compare.png")
    except Exception as e: print(f"[Preview] skip: {e}")

    hd_b64 = base64.b64encode((OUT_DIR/"head-only.png").read_bytes()).decode("ascii")
    si_b64 = base64.b64encode((OUT_DIR/"shirt-ink.png").read_bytes()).decode("ascii")
    gc = lambda f, fb: next((x["color"] for x in ll if f(x)), fb)
    bg_h, pt_h, sh_h = gc(lambda x:x["family"]=="bg","#e4c8ff"), gc(lambda x:x["family"]=="pattern","#c49eee"), gc(lambda x:x["family"]=="shirt","#a2bef2")
    trs = ",".join(f'{{n:{n!r},l:{{b:{lpc!r},p:{mix(lp,lpc,.42)!r},s:{mix(lp,"#1a2030",.58)!r}}},d:{{b:{dpc!r},p:{mix(dp,dpc,.48)!r},s:{mix(dsc,"#101622",.72)!r}}}}}' for n,lp,lpc,dp,dpc,dsc in THEMES)
    (OUT_DIR/"preview.html").write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Hybrid Avatar Inspector</title>
<style>:root{{--av-bg:{bg_h};--av-pattern:{pt_h};--av-shirt:{sh_h}}}body{{margin:0;padding:18px;font-family:system-ui,sans-serif;background:#141118;color:#f2e8f6;display:flex;flex-direction:column;align-items:center;gap:12px}}.st{{position:relative;width:min(330px,84vw);aspect-ratio:1;border-radius:50%;overflow:hidden;box-shadow:0 16px 40px #0007;background:repeating-conic-gradient(#555 0% 25%,#333 0% 50%) 0/20px 20px}}.st>*{{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;display:block;transition:opacity .2s}}.st svg *{{transition:fill .25s ease}}.r{{display:flex;flex-wrap:wrap;gap:6px;justify-content:center;max-width:740px}}button{{border:0;border-radius:99px;padding:7px 13px;background:#2b2333;color:#f2e8f6;font-weight:600;cursor:pointer}}button.a{{background:#e0bbe1;color:#361c3a}}label.c{{display:flex;align-items:center;gap:5px;font-size:12.5px;background:#2b2333;padding:6px 10px;border-radius:10px;cursor:pointer}}</style></head>
<body><h3 style="margin:0">Hybrid Avatar Inspector</h3><div class="st"><div id="l-svg">{bg_svg}</div><img id="l-hd" src="data:image/png;base64,{hd_b64}" alt="head"><img id="l-si" src="data:image/png;base64,{si_b64}" alt="ink"></div>
<div class="r"><button id="m" class="a">Dark</button></div><div class="r" id="th"></div><div class="r"><label>BG <input type="color" id="pb" value="{bg_h}"></label><label>Pat <input type="color" id="pp" value="{pt_h}"></label><label>Shirt <input type="color" id="ps" value="{sh_h}"></label></div>
<div class="r"><label class="c"><input type="checkbox" checked data-t="l-svg">SVG (BG/Pat/Shirt)</label><label class="c"><input type="checkbox" checked data-t="l-hd">head-only.png</label><label class="c"><input type="checkbox" checked data-t="l-si">shirt-ink.png</label></div>
<script>const T=[{trs}];let d=1,i=0,R=document.documentElement.style,tb=document.getElementById("th"),mb=document.getElementById("m");
function ap(){{let p=T[i][d?"d":"l"];R.setProperty("--av-bg",p.b);R.setProperty("--av-pattern",p.p);R.setProperty("--av-shirt",p.s);document.getElementById("pb").value=p.b;document.getElementById("pp").value=p.p;document.getElementById("ps").value=p.s;document.body.style.background=d?"#141118":"#faf5fc";document.body.style.color=d?"#f2e8f6":"#261e29";[...tb.children].forEach((b,k)=>b.classList.toggle("a",k===i));mb.textContent=d?"Dark":"Light"}}
T.forEach((t,k)=>{{let b=document.createElement("button");b.textContent=t.n;b.onclick=()=>{{i=k;ap()}};tb.appendChild(b)}});mb.onclick=()=>{{d^=1;ap()}};
[["pb","--av-bg"],["pp","--av-pattern"],["ps","--av-shirt"]].forEach(([id,v])=>document.getElementById(id).oninput=e=>R.setProperty(v,e.target.value));
document.querySelectorAll("input[data-t]").forEach(c=>c.onchange=()=>{{let e=document.getElementById(c.dataset.t);if(e)e.style.opacity=c.checked?1:0}});ap()</script></body></html>""", encoding="utf-8")
    if sp := os.environ.get("GITHUB_STEP_SUMMARY", ""):
        with open(sp, "a", encoding="utf-8") as sf:
            sf.write("## Hybrid Avatar Summary\n- PNGs: `head-only.png`, `shirt-ink.png`, `character-fg.png`\n- XML/SVG: `avatar-bg-shirt.svg`, `avatar-bg-shirt.xml`, `avatar-hybrid.svg`\n\n|#|Layer|Family|Paths|Hex|\n|---:|:---|:---|---:|:---|\n")
            sf.writelines(f"|{l['index']}|`{l['name']}`|{l['family']}|{l['pieceCount']}|`{l['defaultColor']}`|\n" for l in man["svgLayers"])
    return man

def main():
    t0 = time.time(); OUT_DIR.mkdir(parents=True, exist_ok=True); DBG_DIR.mkdir(parents=True, exist_ok=True)
    src = find_src(); print(f"[Input] {src} | WORK={WORK_SIZE} | PNG={PNG_SIZE}")
    raw = np.asarray(Image.open(src).convert("RGBA").resize((WORK_SIZE, WORK_SIZE), Image.Resampling.LANCZOS), np.uint8)
    valid, rgb = raw[...,3] > 128, clean_corner(raw[...,:3])
    person, hd, sh_ink, fg, plan = build_hybrid(rgb, seg_person(rgb, valid), valid)
    Image.fromarray(np.where(person,255,0).astype(np.uint8),"L").save(DBG_DIR/"00_person_matte.png")
    ll = []
    for nm, fam, col, si, m, ma, turd, amax in plan:
        pcs = [] if m is None else trace_pieces(m, nm, ma, turd, amax)
        if nm == "bg" or pcs:
            ll.append({"name":nm,"family":fam,"color":col,"shade_idx":si,"pieces":pcs})
            print(f"[SVG] {nm:14s}: {1 if nm=='bg' else len(pcs):3d} path(s) | {col}")
    man = write_all(raw[...,:3], ll, hd, sh_ink, fg)
    print(f"[Done] {time.time()-t0:.1f}s | {len(man['svgLayers'])} SVG layers + 3 RGBA PNGs")

if __name__ == "__main__":
    main()
