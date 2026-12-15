#!/usr/bin/env python3
"""Build the TOC graphic and Figure 1 (hero mechanism figure).

Outputs (vector PDF with pdf.fonttype=42 and 600-DPI PNG):
  - toc_graphic.pdf/.png (ACS 3.25 x 1.75 in)
  - fig1_hero_mechanism.pdf/.png (7.01 x 5.95 in)"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Ensure local code/ directory is importable regardless of cwd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import (  # noqa: E402
    FIG_WIDTH,
    PALETTE,
    add_panel_label,
    apply_journal_style,
    draw_badge,
    resolve_paths,
    save_figure,
)


def _energy_values(paths: dict[str, Path]) -> tuple[float, float, float]:
    """Paired penalty and shape complementarity from the analysis tables."""
    pen, sc_asm, sc_sng = 15.46, 0.6628, 0.6035
    try:
        d = json.loads((paths["results_dir"] / "energy_summary.json").read_text())
        pen = float(d.get("paired_diff_median", pen))
    except (OSError, ValueError):
        pass
    try:
        e = json.loads((paths["results_dir"] / "extra_stats.json").read_text())
        sc_asm = float(e["absolute"]["sc_value"]["assembly"])
        sc_sng = float(e["absolute"]["sc_value"]["single"])
    except (OSError, KeyError, ValueError):
        pass
    return pen, sc_asm, sc_sng


def _card_values(paths: dict[str, Path]) -> dict:
    """All five Figure-1 benefit cards, read from the analysis tables."""
    pen, sc_asm, sc_sng = _energy_values(paths)
    out = {"pen": pen, "sc_asm": sc_asm, "sc_sng": sc_sng,
           "pol_lo": -0.83, "pol_hi": -0.63, "cf_s": 41.8, "cf_a": 56.8,
           "rec_s": 0.333, "rec_lo": 0.444, "rec_hi": 0.448}
    rd = paths["results_dir"]
    try:
        st = json.loads((rd / "stats_cluster_level.json").read_text())
        pols = [st["models"][m]["interface_core"]["median"] for m in ("proteinmpnn", "solublempnn")]
        try:
            es = json.loads((rd / "esmif_cluster_level.json").read_text())
            pols.append(es["by_compartment"]["interface_core"]["median_cluster"])
        except (OSError, KeyError, ValueError):
            pass
        out["pol_lo"], out["pol_hi"] = min(pols), max(pols)
    except (OSError, KeyError, ValueError):
        pass
    try:
        per = {}
        with (rd / "topk_cluster_stats.tsv").open() as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r.get("K") != "20":
                    continue
                d = per.setdefault(r.get("cluster") or r["pdb"], {"s": [], "a": []})
                d["s"].append(float(r["single_core_sub"]) == 0.0)
                d["a"].append(float(r["assembly_core_sub"]) == 0.0)
        if per:
            out["cf_s"] = sum(100*sum(v["s"])/len(v["s"]) for v in per.values())/len(per)
            out["cf_a"] = sum(100*sum(v["a"])/len(v["a"]) for v in per.values())/len(per)
    except (OSError, KeyError, ValueError):
        pass
    try:
        sr = json.loads((rd / "seq_recovery.json").read_text())["sampled_seqs_tied"]
        out["rec_s"] = min(v["single_median"] for v in sr.values())
        out["rec_lo"] = min(v["assembly_median"] for v in sr.values())
        out["rec_hi"] = max(v["assembly_median"] for v in sr.values())
    except (OSError, KeyError, ValueError):
        pass
    return out


def _downsample_for_print(arr, phys_w_in, phys_h_in, target_dpi=300):
    h, w, _ = arr.shape
    tw, th = max(1, int(round(phys_w_in*target_dpi))), max(1, int(round(phys_h_in*target_dpi)))
    if w <= tw and h <= th:
        return arr
    return np.array(Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS))


def _trim_white_border(
    arr: np.ndarray,
    thresh: int = 248,
    pad_x: int = 16,
    pad_y: int = 16,
) -> np.ndarray:
    """Trim uniform near-white margins around an RGB image array."""
    mask = (arr < thresh).any(axis=2)
    ys, xs = np.where(mask)
    if len(ys) == 0 or len(xs) == 0:
        return arr
    h, w, _ = arr.shape
    y0 = max(0, int(ys.min()) - pad_y)
    y1 = min(h, int(ys.max()) + 1 + pad_y)
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(w, int(xs.max()) + 1 + pad_x)
    return arr[y0:y1, x0:x1]


def _extract_fig1b_molecules(img_path: Path) -> np.ndarray:
    """Auto-crop the 3D molecular surfaces from fig1b_compartments(_hq).png.

    Strips legacy raster panel labels ('(a)', '(b)') at the top and legacy
    raster legend/text bands at the bottom so Figure 1b uses crisp unified
    vector typography and a 4-compartment legend bar.
    """
    arr = np.array(Image.open(img_path).convert("RGB"))
    h, w, _ = arr.shape

    # Identify contiguous vertical bands containing non-white pixels
    row_nw = (arr < 245).any(axis=2).mean(axis=1)
    bands: list[tuple[int, int]] = []
    in_band = False
    start = 0
    for y in range(h):
        if row_nw[y] > 0.002 and not in_band:
            start = y
            in_band = True
        elif row_nw[y] <= 0.002 and in_band:
            bands.append((start, y - 1))
            in_band = False
    if in_band:
        bands.append((start, h - 1))

    # The molecular surface band is the tallest contiguous band
    if bands:
        y0, y1 = max(bands, key=lambda b: b[1] - b[0])
        pad_y = max(12, int(0.015 * h))
        y0 = max(0, y0 - pad_y)
        y1 = min(h, y1 + pad_y)
        sub = arr[y0:y1, :, :]
    else:
        sub = arr

    return _trim_white_border(sub, thresh=246, pad_x=24, pad_y=12)


def _fit_fill_aspect(arr: np.ndarray, target_aspect: float) -> np.ndarray:
    """Center-crop RGB array to match target_aspect (w/h) without distortion."""
    h, w, _ = arr.shape
    cur_aspect = w / h
    if abs(cur_aspect - target_aspect) < 1e-3:
        return arr
    if cur_aspect > target_aspect:
        new_w = max(1, int(round(h * target_aspect)))
        x0 = max(0, (w - new_w) // 2)
        return arr[:, x0 : x0 + new_w, :]
    new_h = max(1, int(round(w / target_aspect)))
    y0 = max(0, (h - new_h) // 2)
    return arr[y0 : y0 + new_h, :, :]


def build_toc_graphic(paths: dict[str, Path]) -> None:
    """Build exact ACS 3.25 x 1.75 in TOC graphic (collision-free, Type3 == 0)."""
    pen_toc, sc_asm, sc_sng = _energy_values(paths)
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42

    toc_pymol = paths["assets_dir"] / "toc_pymol_raw.png"
    if toc_pymol.is_file():
        toc_raw_path = toc_pymol
    else:
        toc_raw_path = paths["assets_dir"] / "toc_bg_raw.jpg"

    toc_arr = np.array(Image.open(toc_raw_path).convert("RGB"))
    toc_arr[(toc_arr >= 246).all(axis=2)] = 255
    # Despeckle: the PyMOL surface render contains a few isolated near-black
    # pixels (render artefacts) that print as a visible dot on the surface.
    # Fill only small, fully dark components with the local median colour.
    try:
        from scipy import ndimage
        dark = toc_arr.max(axis=2) < 50
        lab, n_lab = ndimage.label(dark)
        fixed = 0
        if n_lab:
            sizes = ndimage.sum(dark, lab, range(1, n_lab + 1))
            pad = 18
            for i, sz in enumerate(sizes, start=1):
                # Only isolated, compact specks: outlines are large, elongated,
                # and surrounded by other dark pixels, so they fail this test.
                if not (120 <= sz <= 700):
                    continue
                ys, xs = np.where(lab == i)
                y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, toc_arr.shape[0])
                x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, toc_arr.shape[1])
                window = dark[y0:y1, x0:x1]
                if window.mean() > 0.15:
                    continue
                patch = toc_arr[y0:y1, x0:x1]
                ring = patch[~window]
                if len(ring):
                    toc_arr[ys, xs] = np.median(ring, axis=0).astype(np.uint8)
                    fixed += 1
        print(f"[info] despeckled {fixed} isolated dark blobs")
    except Exception as exc:  # pragma: no cover - cosmetic only
        print(f"[WARN] despeckle skipped: {exc}")
    h_img, w_img, _ = toc_arr.shape
    img_aspect = w_img / h_img

    fig_w, fig_h = FIG_WIDTH["toc_w"], FIG_WIDTH["toc_h"]  # exact 3.25 x 1.75 in
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=PALETTE["white"])
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    h_frac = 0.70
    img_phys_h = h_frac * fig_h
    img_phys_w = img_phys_h * img_aspect
    w_frac = min(0.87, img_phys_w / fig_w)
    img_phys_w = w_frac * fig_w
    img_phys_h = img_phys_w / img_aspect
    h_frac = img_phys_h / fig_h

    x0 = 0.50 - w_frac / 2.0
    x1 = 0.50 + w_frac / 2.0
    y0 = 0.495 - h_frac / 2.0
    y1 = 0.495 + h_frac / 2.0

    toc_arr = _downsample_for_print(toc_arr, img_phys_w, img_phys_h, target_dpi=300)
    ax.imshow(
        toc_arr,
        extent=[x0, x1, y0, y1],
        aspect="auto",
        interpolation="lanczos",
        zorder=1,
    )

    ax.add_patch(
        mpatches.FancyArrowPatch(
            (0.478, 0.500),
            (0.522, 0.500),
            arrowstyle="-|>,head_length=3.6,head_width=2.6",
            color=PALETTE["assembly"],
            linewidth=1.5,
            zorder=7,
        )
    )
    ax.text(
        0.500,
        0.735,
        "+ Partner",
        ha="center",
        va="center",
        fontsize=5.6,
        fontweight="bold",
        color=PALETTE["assembly_dark"],
        bbox=dict(
            boxstyle="round,pad=0.10",
            facecolor=PALETTE["white"],
            edgecolor="none",
            alpha=0.88,
        ),
        zorder=8,
    )

    ax.text(
        0.23,
        0.91,
        "Single-Chain Input",
        ha="center",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color=PALETTE["single_dark"],
        zorder=6,
    )
    ax.text(
        0.77,
        0.91,
        "Biological Assembly",
        ha="center",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color=PALETTE["assembly_dark"],
        zorder=6,
    )

    ax.text(
        0.24,
        0.075,
        f"Exposed interface (+{pen_toc:.1f} REU)",
        ha="center",
        va="center",
        fontsize=5.8,
        fontweight="bold",
        color=PALETTE["ink"],
        zorder=6,
    )
    ax.text(
        0.722,
        0.075,
        rf"Packing preserved ($S_c$ {sc_sng:.3f}$\rightarrow${sc_asm:.3f})",
        ha="center",
        va="center",
        fontsize=5.65,
        fontweight="bold",
        color=PALETTE["assembly_dark"],
        zorder=6,
    )

    save_figure(fig, paths["out_dir"] / "toc_graphic", exact_bbox=True)


def build_fig1(paths: dict[str, Path]) -> None:
    """Build 2-column full-width (7.00 in) Hero Figure 1 (Panel a + Panel b)."""
    cv = _card_values(paths)
    pen_fig, sc_asm, sc_sng = cv["pen"], cv["sc_asm"], cv["sc_sng"]
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42

    fig_w, fig_h = FIG_WIDTH["double"], 6.20  # exact 7.00 in ACS 2-column width
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=PALETTE["white"])

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # PANEL A: Full-width seamless 3D Hero artwork (0.025..0.975)
    fig1a_path = None
    for cand in [
        paths["assets_dir"] / "fig1a_hero_v10.jpg",
        paths["assets_dir"] / "fig1a_hero_v10.png",
        paths["assets_dir"] / "fig1a_mechanism_raw.jpg",
    ]:
        if cand.is_file():
            fig1a_path = cand
            break
    if fig1a_path is None:
        raise FileNotFoundError(
            "Could not locate assets/fig1a_hero_v10.jpg (or fallback fig1a_mechanism_raw.jpg)"
        )

    raw_1a = np.array(Image.open(fig1a_path).convert("RGB"))
    arr_1a = _trim_white_border(raw_1a, thresh=252, pad_x=6, pad_y=6)
    arr_1a[(arr_1a >= 252).all(axis=2)] = 255

    a_x0, a_x1 = 0.025, 0.975
    a_y0, a_y1 = 0.525, 0.948
    a_phys_w = (a_x1 - a_x0) * fig_w
    a_phys_h = (a_y1 - a_y0) * fig_h
    target_aspect = a_phys_w / a_phys_h

    arr_1a = _fit_fill_aspect(arr_1a, target_aspect)
    arr_1a = _downsample_for_print(arr_1a, a_phys_w, a_phys_h, target_dpi=300)

    ax_a = fig.add_axes([a_x0, a_y0, a_x1 - a_x0, a_y1 - a_y0])
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 1.0)
    ax_a.axis("off")
    ax_a.imshow(
        arr_1a,
        extent=[0.0, 1.0, 0.0, 1.0],
        aspect="auto",
        interpolation="lanczos",
        zorder=1,
    )

    ax_a.add_patch(
        mpatches.Rectangle(
            (0.0, 0.0),
            1.0,
            1.0,
            transform=ax_a.transAxes,
            facecolor="none",
            edgecolor=PALETTE["grid"],
            linewidth=0.85,
            zorder=9,
        )
    )

    add_panel_label(ax, "a", x=0.012, y=0.958, fontsize=10.5)

    # Top translucent colored ribbon title bars
    ribbon_y0, ribbon_h = 0.902, 0.098
    ax_a.add_patch(
        mpatches.Rectangle(
            (0.0, ribbon_y0),
            0.486,
            ribbon_h,
            transform=ax_a.transAxes,
            facecolor=PALETTE["single"],
            edgecolor=PALETTE["single_dark"],
            linewidth=0.55,
            alpha=0.90,
            zorder=8,
        )
    )
    ax_a.text(
        0.243,
        ribbon_y0 + ribbon_h / 2.0,
        "Isolated single-chain input",
        transform=ax_a.transAxes,
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["white"],
        zorder=10,
    )

    ax_a.add_patch(
        mpatches.Rectangle(
            (0.514, ribbon_y0),
            0.486,
            ribbon_h,
            transform=ax_a.transAxes,
            facecolor=PALETTE["soluble"],
            edgecolor=PALETTE["soluble_dark"],
            linewidth=0.55,
            alpha=0.90,
            zorder=8,
        )
    )
    ax_a.text(
        0.757,
        ribbon_y0 + ribbon_h / 2.0,
        "Biological assembly input",
        transform=ax_a.transAxes,
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["white"],
        zorder=10,
    )

    # Center vertical fine dashed comparison anchor + 'vs.' badge
    ax_a.plot(
        [0.500, 0.500],
        [0.0, ribbon_y0],
        transform=ax_a.transAxes,
        color=PALETTE["muted"],
        linestyle=(0, (3.2, 2.4)),
        linewidth=0.95,
        alpha=0.80,
        zorder=9,
    )
    ax_a.text(
        0.500,
        ribbon_y0 + ribbon_h / 2.0,
        "vs.",
        transform=ax_a.transAxes,
        ha="center",
        va="center",
        fontsize=6.6,
        fontweight="bold",
        fontstyle="italic",
        color=PALETTE["ink"],
        bbox=dict(
            boxstyle="circle,pad=0.22",
            facecolor=PALETTE["white"],
            edgecolor=PALETTE["muted"],
            linewidth=0.80,
        ),
        zorder=12,
    )

    # Frosted-glass mechanistic callouts
    ax_a.text(
        0.250,
        0.088,
        "Unshielded core  \u2192  K, R, E, D",
        transform=ax_a.transAxes,
        ha="center",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=PALETTE["single_dark"],
        bbox=dict(
            boxstyle="round,pad=0.22",
            facecolor="#FFF7F6",
            edgecolor=PALETTE["single"],
            linewidth=0.60,
            alpha=0.93,
        ),
        zorder=11,
    )
    ax_a.text(
        0.750,
        0.088,
        "Backbone shields core  \u2192  L, I, V, F, W",
        transform=ax_a.transAxes,
        ha="center",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=PALETTE["af3_dark"],
        bbox=dict(
            boxstyle="round,pad=0.22",
            facecolor="#FFFDF5",
            edgecolor=PALETTE["af3"],
            linewidth=0.60,
            alpha=0.93,
        ),
        zorder=11,
    )
    ax_a.text(
        0.635,
        0.822,
        "Soluble exterior preserved",
        transform=ax_a.transAxes,
        ha="center",
        va="center",
        fontsize=5.9,
        fontweight="bold",
        color=PALETTE["soluble_dark"],
        bbox=dict(
            boxstyle="round,pad=0.18",
            facecolor="#F0FAF8",
            edgecolor=PALETTE["soluble"],
            linewidth=0.55,
            alpha=0.92,
        ),
        zorder=11,
    )

    # Flush 2x2 Quantitative Gain Comparison Strip
    strip_y_bot = 0.416
    row_h = 0.046
    row_gap = 0.004
    strip_y_top = strip_y_bot + row_h + row_gap
    col_gap = 0.003

    left_w = (0.494 - a_x0 - col_gap) / 2.0
    right_x0 = 0.506
    right_w = (a_x1 - right_x0 - col_gap) / 2.0

    metric_cells = [
        (a_x0, strip_y_top, left_w, row_h,
         f"+{pen_fig:.2f} REU destabilization",
         PALETTE["single_light"], PALETTE["single"], PALETTE["single_dark"]),
        (a_x0 + left_w + col_gap, strip_y_top, left_w, row_h,
         f"$S_c$ = {sc_sng:.3f} (low)",
         PALETTE["single_light"], PALETTE["single"], PALETTE["single_dark"]),
        (a_x0, strip_y_bot, left_w, row_h,
         f"{cv['cf_s']:.0f}% top-20: 0 interface-core",
         "#FDF3F2", PALETTE["single"], PALETTE["single_dark"]),
        (a_x0 + left_w + col_gap, strip_y_bot, left_w, row_h,
         f"{cv['rec_s']:.2f} native recovery",
         "#FDF3F2", PALETTE["single"], PALETTE["single_dark"]),
        (right_x0, strip_y_top, right_w, row_h,
         f"Core $\\Delta\\ln$: {cv['pol_hi']:.2f} to {cv['pol_lo']:.2f}".replace("-", "−"),
         PALETTE["soluble_light"], PALETTE["soluble"], PALETTE["soluble_dark"]),
        (right_x0 + right_w + col_gap, strip_y_top, right_w, row_h,
         rf"$S_c$ = {sc_asm:.3f} (tight)",
         PALETTE["soluble_light"], PALETTE["soluble"], PALETTE["soluble_dark"]),
        (right_x0, strip_y_bot, right_w, row_h,
         f"{cv['cf_a']:.0f}% top-20: 0 interface-core",
         PALETTE["assembly_light"], PALETTE["assembly"], PALETTE["assembly_dark"]),
        (right_x0 + right_w + col_gap, strip_y_bot, right_w, row_h,
         f"{cv['rec_lo']:.2f}\u2013{cv['rec_hi']:.2f} recovery",
         PALETTE["assembly_light"], PALETTE["assembly"], PALETTE["assembly_dark"]),
    ]

    for cx0, cy0, cw, ch, txt, fc, ec, tc in metric_cells:
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (cx0, cy0),
                cw,
                ch,
                boxstyle="round,pad=0.0,rounding_size=0.005",
                facecolor=fc,
                edgecolor=ec,
                linewidth=0.70,
                zorder=4,
            )
        )
        ax.text(
            cx0 + cw / 2.0,
            cy0 + ch / 2.0,
            txt,
            ha="center",
            va="center",
            fontsize=5.95,
            fontweight="bold",
            color=tc,
            zorder=5,
        )

    ax.plot(
        [0.500, 0.500],
        [strip_y_bot, strip_y_top + row_h],
        color=PALETTE["muted"],
        linestyle=(0, (3.2, 2.4)),
        linewidth=0.85,
        alpha=0.70,
        zorder=5,
    )

    # PANEL B: Structural compartment definitions on PDB 1AHG (PyMOL render)
    fig1b_path = None
    for cand in [
        paths["assets_dir"] / "fig1b_compartments_hq.png",
        paths["figures_in_dir"] / "fig1b_compartments_hq.png",
        paths["figures_in_dir"] / "fig1b_compartments.png",
        paths["assets_dir"] / "fig1b_compartments.png",
    ]:
        if cand.is_file():
            fig1b_path = cand
            break
    if fig1b_path is None:
        raise FileNotFoundError("Could not locate fig1b_compartments(_hq).png")

    mol_arr = _extract_fig1b_molecules(fig1b_path)
    hb, wb, _ = mol_arr.shape
    aspect_b = wb / hb

    ax.plot(
        [0.025, 0.975],
        [0.398, 0.398],
        color=PALETTE["grid"],
        linewidth=0.75,
        zorder=2,
    )

    add_panel_label(ax, "b", x=0.012, y=0.358, fontsize=10.5)
    ax.text(
        0.042,
        0.362,
        "Structural compartment definitions (PDB 1AHG homodimer)",
        ha="left",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["ink"],
        zorder=5,
    )

    b_max_w = 0.93
    b_max_h = 0.215
    b_phys_w = b_max_w * fig_w
    b_phys_h = b_phys_w / aspect_b
    if b_phys_h > b_max_h * fig_h:
        b_phys_h = b_max_h * fig_h
        b_phys_w = b_phys_h * aspect_b
    b_w_frac = b_phys_w / fig_w
    b_h_frac = b_phys_h / fig_h
    b_x0 = 0.50 - b_w_frac / 2.0
    b_x1 = 0.50 + b_w_frac / 2.0
    b_y0 = 0.126
    b_y1 = b_y0 + b_h_frac

    mol_arr = _downsample_for_print(mol_arr, b_phys_w, b_phys_h, target_dpi=300)
    ax.imshow(
        mol_arr,
        extent=[b_x0, b_x1, b_y0, b_y1],
        aspect="auto",
        interpolation="lanczos",
        zorder=2,
    )

    # Vector curved open-book arrow between Closed assembly and Open-book: Chain A/B
    ob_x_start = b_x0 + b_w_frac * 0.300
    ob_x_end = b_x0 + b_w_frac * 0.378
    ob_y = b_y0 + b_h_frac * 0.54
    ax.add_patch(
        mpatches.FancyArrowPatch(
            (ob_x_start, ob_y),
            (ob_x_end, ob_y),
            connectionstyle="arc3,rad=-0.38",
            arrowstyle="-|>,head_length=4.5,head_width=2.8",
            color=PALETTE["assembly_dark"],
            linewidth=1.15,
            zorder=8,
        )
    )
    ax.text(
        (ob_x_start + ob_x_end) / 2.0,
        b_y0 + b_h_frac * 0.74,
        "Open-book\n(\u00b190\u00b0)",
        ha="center",
        va="center",
        fontsize=5.8,
        fontweight="bold",
        color=PALETTE["assembly_dark"],
        linespacing=1.12,
        bbox=dict(
            boxstyle="round,pad=0.10",
            facecolor=PALETTE["white"],
            edgecolor="none",
            alpha=0.88,
        ),
        zorder=9,
    )

    sub_labels = [
        (b_x0 + b_w_frac * 0.162, "Closed assembly"),
        (b_x0 + b_w_frac * 0.505, "Open-book: Chain A"),
        (b_x0 + b_w_frac * 0.858, "Open-book: Chain B"),
    ]
    for lx, ltxt in sub_labels:
        ax.text(
            lx,
            b_y0 - 0.013,
            ltxt,
            ha="center",
            va="top",
            fontsize=7.2,
            fontweight="bold",
            color=PALETTE["muted"],
            zorder=5,
        )

    sb_x1 = 0.968
    sb_len = 0.070
    sb_x0 = sb_x1 - sb_len
    sb_y = 0.369
    ax.plot([sb_x0, sb_x1], [sb_y, sb_y], color=PALETTE["ink"], lw=1.1, zorder=5)
    ax.plot([sb_x0, sb_x0], [sb_y - 0.006, sb_y + 0.006], color=PALETTE["ink"], lw=1.0, zorder=5)
    ax.plot([sb_x1, sb_x1], [sb_y - 0.006, sb_y + 0.006], color=PALETTE["ink"], lw=1.0, zorder=5)
    ax.text(
        sb_x0 - 0.010,
        sb_y,
        "20 \u00c5",
        ha="right",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=PALETTE["muted"],
        zorder=5,
    )

    bar_x0, bar_y0, bar_w, bar_h = 0.025, 0.014, 0.950, 0.078
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (bar_x0, bar_y0),
            bar_w,
            bar_h,
            boxstyle="round,pad=0.004,rounding_size=0.010",
            facecolor=PALETTE["neutral_light"],
            edgecolor=PALETTE["grid"],
            linewidth=0.8,
            zorder=3,
        )
    )

    compartments = [
        ("Interface core", r"$\mathrm{rSASA}_{\mathrm{mono}}\geq 0.25,\;\mathrm{rSASA}_{\mathrm{asm}}<0.25$", "#D55E00"),
        ("Interface rim", r"$\mathrm{rSASA}_{\mathrm{asm}}\geq 0.25,\;\Delta>0.05$", PALETTE["af3"]),
        ("Surface", r"$\mathrm{rSASA}_{\mathrm{asm}}\geq 0.25,\;\Delta\leq 0.05$", "#BBBBBB"),
        ("Monomer core", r"$\mathrm{rSASA}_{\mathrm{mono}}<0.25$ (buried)", PALETTE["muted"]),
    ]

    col_offsets = [0.014, 0.292, 0.530, 0.752]
    swatch_w, swatch_h = 0.018, 0.026
    for idx, (title, rule, color) in enumerate(compartments):
        cx = bar_x0 + col_offsets[idx] * bar_w
        cy = bar_y0 + bar_h * 0.50
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (cx, cy - swatch_h / 2.0),
                swatch_w,
                swatch_h,
                boxstyle="round,pad=0.001,rounding_size=0.004",
                facecolor=color,
                edgecolor=PALETTE["ink"],
                linewidth=0.55,
                zorder=5,
            )
        )
        tx = cx + swatch_w + 0.010
        ax.text(tx, cy + 0.014, title, ha="left", va="center", fontsize=5.75, fontweight="bold", color=PALETTE["ink"], zorder=5)
        ax.text(tx, cy - 0.014, rule, ha="left", va="center", fontsize=5.75, color=PALETTE["muted"], zorder=5)

    save_figure(fig, paths["out_dir"] / "fig1_hero_mechanism", exact_bbox=True)


build_fig1_overview = build_fig1


def main() -> None:
    apply_journal_style()
    paths = resolve_paths(__file__)
    build_toc_graphic(paths)
    build_fig1_overview(paths)


if __name__ == "__main__":
    main()
