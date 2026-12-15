#!/usr/bin/env python3
"""Build Figure 1b: two-panel compartment map of the 1AHG homodimer.

Panel a  closed homodimer, molecular surface, both subunits visible
Panel b  open-book view: the two chains rotated 65 deg apart about the
         vertical axis and translated 20 A in opposite directions

The PyMOL scene is written to code/fig1b_scene_config.json and rendered
headlessly by code/fig1b_scene.py. This script then calibrates the 20-A
scale bar from a calibration render and draws the panel letters, legend, and
scale bar with Pillow.

Compartment codes in assets/1AHG_compartments.pdb (matching
results/interface_classification.tsv):
    B=1 monomer core, B=2 surface, B=3 interface rim, B=4 interface core.

Usage:
    python code/render_fig1_compartments.py
Optional preview:
    python code/render_fig1_compartments.py --width 1600 --height 700 \
        --out-png figures_preview/fig1b_dev.png --out-pdf figures_preview/fig1b_dev.pdf"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
FIG = ROOT / "figures"
SRC = ROOT / "assets" / "1AHG_compartments.pdb"
BACKUP = ROOT / "assets" / "fig1b_compartments.png"

PYMOL = os.environ.get("PYMOL_BIN", "pymol")
SCENE = CODE / "fig1b_scene.py"
SCENE_CFG = CODE / "fig1b_scene_config.json"
STAGE_CLOSED = CODE / "fig1b_stage_closed.pdb"
STAGE_OPEN = CODE / "fig1b_stage_open.pdb"
CAL_PNG = CODE / "fig1b_calibration.png"
RAW_PNG = CODE / "fig1b_render_raw.png"

FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# --- geometry / scene parameters -------------------------------------------
OPEN_ROT_DEG = 65.0       # each subunit swings 65 deg about the vertical axis
OPEN_TRANSLATE = 20.0     # opposite translations, angstrom
OPEN_YAW_DEG = -20.0      # camera yaw that balances both interface faces
CLOSED_YAW_DEG = 0.0
GAP_A = 22.0              # white gap between the two panels, angstrom
FOV_DEG = 20.0
MARGIN_FRAC = 0.92        # horizontal fraction of canvas used by protein
OKABE = {
    "interface core": "#D55E00",
    "interface rim": "#E69F00",
    "surface": "#BBBBBB",
}


def load_atoms(path: Path):
    lines = []
    coords = []
    chain = []
    bfac = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("ATOM"):
                lines.append(line.rstrip("\n"))
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                chain.append(line[21])
                bfac.append(float(line[60:66]))
    return lines, np.asarray(coords, float), np.asarray(chain), np.asarray(bfac, float)


def rot_y(x, deg, center):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    r = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return (x - center) @ r.T + center


def canonical(x):
    """Screen x = original y (interface normal), screen y = original z,
    depth = original x.  Determinant +1, so the molecule is not mirrored."""
    return np.column_stack([x[:, 1], x[:, 2], x[:, 0]])


def write_pdb(path: Path, lines, xyz, bfac):
    with open(path, "w") as fh:
        for line, p, b in zip(lines, xyz, bfac):
            fh.write(
                line[:30]
                + f"{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}"
                + line[54:60]
                + f"{b:6.2f}"
                + line[66:]
                + "\n"
            )
        fh.write("END\n")


def build_stage(width: int, height: int, quality: int, ray: int,
                rot_deg: float = OPEN_ROT_DEG,
                translate_a: float = OPEN_TRANSLATE,
                yaw_deg: float = OPEN_YAW_DEG):
    lines, coords, chain, bfac = load_atoms(SRC)
    c = canonical(coords)
    closed = c - c.mean(0)

    # Open book: rigid-body rotation of each chain about a vertical axis on
    # its outer edge, then equal and opposite translations.
    opened = c.copy()
    for ch, sign in (("A", +1.0), ("B", -1.0)):
        mask = chain == ch
        pts = opened[mask]
        px = pts[:, 0].max() if sign > 0 else pts[:, 0].min()
        center = np.array([px, pts[:, 1].mean(), 0.0])
        opened[mask] = rot_y(pts, sign * rot_deg, center)
        opened[mask, 0] += sign * translate_a
    opened -= opened.mean(0)

    closed = rot_y(closed, CLOSED_YAW_DEG, np.zeros(3))
    opened = rot_y(opened, yaw_deg, np.zeros(3))
    # Mirror the open book so chain A is on the left; the separation is built
    # in the unmirrored frame above and is preserved by the reflection.
    opened[:, 0] = -opened[:, 0]

    # Put each panel's projected bounding-box centre at x=0 before placing
    # them; a yaw rotation need not preserve the bbox centre.
    for arr in (closed, opened):
        arr[:, 0] -= 0.5 * (arr[:, 0].min() + arr[:, 0].max())

    wc = closed[:, 0].max() - closed[:, 0].min()
    wo = opened[:, 0].max() - opened[:, 0].min()
    d = GAP_A + 0.5 * (wc + wo)
    xc = 0.5 * ((0.5 * (wc - wo)) - d)
    xo = 0.5 * ((0.5 * (wc - wo)) + d)
    closed[:, 0] += xc
    opened[:, 0] += xo

    allp = np.vstack([closed, opened])
    center = 0.5 * (allp.min(0) + allp.max(0))
    closed -= center
    opened -= center
    allp = np.vstack([closed, opened])
    content_w = allp[:, 0].max() - allp[:, 0].min()
    content_h = allp[:, 1].max() - allp[:, 1].min()

    write_pdb(STAGE_CLOSED, lines, closed, bfac)
    write_pdb(STAGE_OPEN, lines, opened, bfac)

    px_per_a = min(width * MARGIN_FRAC / content_w, height * 0.90 / content_h)
    d_cam = (height / px_per_a) / (2.0 * math.tan(math.radians(FOV_DEG / 2.0)))
    view = [
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        0.0, 0.0, -d_cam,
        0.0, 0.0, 0.0,
        0.1, 2.0 * d_cam + 100.0, 20.0,
    ]
    cal_pos = [[-10.0, -42.0, 0.0], [10.0, -42.0, 0.0]]
    cfg = {
        "closed_pdb": str(STAGE_CLOSED),
        "open_pdb": str(STAGE_OPEN),
        "calib_png": str(CAL_PNG),
        "raw_png": str(RAW_PNG),
        "width": width,
        "height": height,
        "quality": quality,
        "ray": ray,
        "view": view,
        "cal_pos": cal_pos,
    }
    SCENE_CFG.write_text(json.dumps(cfg, indent=2))
    print(
        f"[fig1b] content {content_w:.1f} x {content_h:.1f} A, "
        f"{px_per_a:.3f} px/A, camera {d_cam:.1f} A, canvas {width}x{height}"
    )
    return px_per_a, d_cam


def run_pymol():
    env = dict(os.environ)
    env["FIG1B_CONFIG"] = str(SCENE_CFG)
    subprocess.run([PYMOL, "-cq", str(SCENE)], check=True, env=env)


def measure_scale(calib_path: Path):
    im = np.asarray(Image.open(calib_path).convert("RGB"))
    r = (im[:, :, 0] > 150) & (im[:, :, 1] < 100) & (im[:, :, 2] < 100)
    b = (im[:, :, 2] > 150) & (im[:, :, 0] < 100) & (im[:, :, 1] < 100)
    if r.sum() == 0 or b.sum() == 0:
        return None
    xr = float(np.where(r)[1].mean())
    xb = float(np.where(b)[1].mean())
    return abs(xb - xr) / 20.0


def fit_font(path, size):
    return ImageFont.truetype(path, max(8, int(round(size))))


def text_size(draw, text, font):
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1], box


def open_chain_label_xy(px_per_a: float, width: int, height: int):
    """Projected label anchors just below the two chains of the open book."""
    coords = []
    chain = []
    with open(STAGE_OPEN) as fh:
        for line in fh:
            if line.startswith("ATOM"):
                coords.append([float(line[30:38]), float(line[38:46])])
                chain.append(line[21])
    coords = np.asarray(coords, float)
    chain = np.asarray(chain)
    out = {}
    for ch in ("A", "B"):
        m = chain == ch
        xmid = 0.5 * (coords[m, 0].min() + coords[m, 0].max())
        ymin = coords[m, 1].min()
        # 3 A allowance for the molecular-surface envelope, then a small gap.
        out[ch] = (
            width * 0.5 + xmid * px_per_a,
            height * 0.5 - (ymin - 3.0) * px_per_a + 0.008 * height,
        )
    return out


def composite(raw_path: Path, out_png: Path, out_pdf: Path, px_per_a: float,
              width: int, height: int):
    im = Image.open(raw_path).convert("RGB")
    if im.size != (width, height):
        width, height = im.size
    draw = ImageDraw.Draw(im)

    panel_font = fit_font(FONT_BOLD, 0.050 * height)
    label_font = fit_font(FONT_REG, 0.040 * height)
    scale_font = fit_font(FONT_REG, 0.042 * height)
    swatch = int(round(0.032 * height))
    text_gap = int(round(0.008 * width))
    item_space = int(round(0.020 * width))

    # Panel letters, bold, top-left of each panel.
    draw.text((int(0.012 * width), int(0.006 * height)), "(a)",
              font=panel_font, fill=(0, 0, 0))
    draw.text((int(0.505 * width), int(0.006 * height)), "(b)",
              font=panel_font, fill=(0, 0, 0))

    # Compartment rule, kept next to panel a where the colours are introduced.
    rule_font = fit_font(FONT_REG, 0.026 * height)
    draw.text((int(0.014 * width), int(0.835 * height)),
              "rSASA < 0.25 buried;  ≥ 0.25 exposed", font=rule_font, fill=(90, 90, 90))

    # Small in-image annotations: chain identities in panel b, PDB accession.
    chain_font = fit_font(FONT_REG, 0.030 * height)
    for ch, (x, y) in open_chain_label_xy(px_per_a, width, height).items():
        draw.text((x, y), f"Chain {ch}", font=chain_font,
                  fill=(80, 80, 80), anchor="ma")
    pdb_font = fit_font(FONT_REG, 0.030 * height)
    draw.text((width - int(0.020 * width), int(0.010 * height)), "PDB 1AHG",
              font=pdb_font, fill=(80, 80, 80), anchor="ra")

    # Legend, four swatches.
    items = list(OKABE.items())
    widths = []
    for text, _ in items:
        tw, _, _ = text_size(draw, text, label_font)
        widths.append(swatch + text_gap + tw)
    total_w = sum(widths) + item_space * (len(items) - 1)

    # Scale bar, right aligned; reserve its space before centring the legend.
    bar_len = int(round(20.0 * px_per_a))
    slab = "20 Å"
    slw, slh, slbox = text_size(draw, slab, scale_font)
    right_margin = int(0.030 * width)
    label_gap = int(round(0.012 * width))
    label_x = width - right_margin - slw
    bar_end = label_x - label_gap
    bar_start = bar_end - bar_len

    legend_region = max(width * 0.74, total_w + 80)
    left = (legend_region - total_w) / 2.0
    y_mid = int(round(0.925 * height))
    y0 = y_mid - swatch // 2
    for (text, color), w_item in zip(items, widths):
        draw.rectangle(
            [left, y0, left + swatch, y0 + swatch],
            fill=color, outline=(70, 70, 70), width=max(2, int(0.0015 * height)),
        )
        _, th, tbox = text_size(draw, text, label_font)
        ty = y_mid - th / 2.0 - tbox[1]
        draw.text((left + swatch + text_gap, ty), text,
                  font=label_font, fill=(0, 0, 0))
        left += w_item + item_space

    # 20-A scale bar with end ticks.
    bar_w = max(4, int(round(0.006 * height)))
    tick = max(10, int(round(0.020 * height)))
    draw.line([(bar_start, y_mid), (bar_end, y_mid)], fill=(0, 0, 0), width=bar_w)
    for x in (bar_start, bar_end):
        draw.line([(x, y_mid - tick // 2), (x, y_mid + tick // 2)],
                  fill=(0, 0, 0), width=bar_w)
    ty = y_mid - slh / 2.0 - slbox[1]
    draw.text((label_x, ty), slab, font=scale_font, fill=(0, 0, 0))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_png, "PNG", optimize=True, compress_level=9, dpi=(300, 300))
    im.save(out_pdf, "PDF", resolution=300.0)
    print(f"[fig1b] wrote {out_png} ({im.size[0]}x{im.size[1]}, "
          f"{out_png.stat().st_size/1e6:.2f} MB)")
    print(f"[fig1b] wrote {out_pdf} ({out_pdf.stat().st_size/1e6:.2f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=3200)
    ap.add_argument("--height", type=int, default=1400)
    ap.add_argument("--quality", type=int, default=2)
    ap.add_argument("--ray", type=int, default=1)
    ap.add_argument("--open-rot", type=float, default=OPEN_ROT_DEG)
    ap.add_argument("--open-translate", type=float, default=OPEN_TRANSLATE)
    ap.add_argument("--open-yaw", type=float, default=OPEN_YAW_DEG)
    ap.add_argument("--out-png", type=Path, default=FIG / "fig1b_compartments.png")
    ap.add_argument("--out-pdf", type=Path, default=FIG / "fig1b_compartments.pdf")
    ap.add_argument("--measure-only", action="store_true")
    args = ap.parse_args()

    if not BACKUP.exists():
        shutil.copy2(FIG / "fig1b_compartments.png", BACKUP)
        print(f"[fig1b] backed up old figure to {BACKUP}")

    px_expected, _ = build_stage(args.width, args.height, args.quality, args.ray,
                                 args.open_rot, args.open_translate, args.open_yaw)
    if args.measure_only:
        run_pymol()
        px = measure_scale(CAL_PNG)
        print(f"[fig1b] px/A expected {px_expected:.3f}, measured {px}")
        return

    run_pymol()
    px = measure_scale(CAL_PNG)
    if px is None or not (0.7 * px_expected < px < 1.3 * px_expected):
        print(f"[fig1b] calibration failed (measured {px}); "
              f"falling back to geometric {px_expected:.3f} px/A")
        px = px_expected
    else:
        print(f"[fig1b] scale: {px:.3f} px/A (geometric {px_expected:.3f})")

    composite(RAW_PNG, args.out_png, args.out_pdf, px, args.width, args.height)


if __name__ == "__main__":
    main()
