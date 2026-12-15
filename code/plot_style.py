#!/usr/bin/env python3
"""Shared Matplotlib style for the figures in this repository.

Provides a consistent colorblind-safe palette, panel labels, typography,
vector PDF export settings (pdf.fonttype=42), and path resolution helpers."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# 1. Semantic palette (colorblind-safe)
# ---------------------------------------------------------------------------
PALETTE = {
    "single":         "#D95F59",  # Coral red: single-chain / exposed / penalty
    "single_dark":    "#A6342E",  # Deep coral for high-contrast text
    "single_light":   "#FCEAE8",  # Very pale coral tint
    "assembly":       "#2B6CB0",  # Scientific deep blue: biological / crystal assembly
    "assembly_dark":  "#1A4971",  # Deep blue for text
    "assembly_light": "#EBF4FC",  # Very pale blue tint
    "soluble":        "#2A9D8F",  # Teal: SolubleMPNN / exterior solubilization / protection
    "soluble_dark":   "#1B6B61",  # Deep teal for text
    "soluble_light":  "#E6F6F4",  # Very pale teal tint
    "af3":            "#E69F00",  # Amber gold: AF3 predicted assembly / interface rim / hydrophobic core
    "af3_dark":       "#A67200",  # Deep amber for text
    "af3_light":      "#FEF5E1",  # Very pale amber tint
    "esmif":          "#6B5B95",  # Muted purple: ESM-IF1 cross-architecture
    "esmif_light":    "#EFEBF7",  # Very pale purple tint
    "homo":           "#56B4E9",  # Sky blue: homo-only control
    "rep":            "#4A90B8",  # Ice blue: steric repulsion relief (fa_rep < 0)
    "neutral":        "#9AA5B1",  # Warm gray: negative controls / random expectation / connectors
    "neutral_light":  "#F1F5F9",  # Soft gray background band
    "ink":            "#1F2933",  # Charcoal: primary text & axes (softer than #000)
    "muted":          "#4A5568",  # Slate: secondary labels & footnotes
    "grid":           "#E2E8F0",  # Subtle hairline grid
    "white":          "#FFFFFF",
}

# ---------------------------------------------------------------------------
# 2. Canvas widths (inches)
# ---------------------------------------------------------------------------
MM_TO_IN = 1.0 / 25.4
FIG_WIDTH = {
    "single": 85.0 * MM_TO_IN,    # 3.35 in (1-column)
    "mid":    130.0 * MM_TO_IN,   # 5.12 in (1.5-column)
    "double": 7.00,               # 7.00 in (ACS exact 2-column width)
    "toc_w":  3.25,               # ACS TOC exact width (in)
    "toc_h":  1.75,               # ACS TOC exact height (in)
}


def apply_journal_style() -> None:
    """Configure global Matplotlib rcParams for JCTC/Nature vector output."""
    mpl.rcParams.update({
        # Typography (TrueType embedded, zero Type-3)
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",

        # Font-size hierarchy
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlepad": 6.0,
        "axes.labelsize": 8.2,
        "axes.labelcolor": PALETTE["ink"],
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 7.0,

        # Spines, ticks & lines
        "axes.edgecolor": PALETTE["ink"],
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "lines.linewidth": 1.3,
        "patch.linewidth": 0.75,

        # Grid & legend
        "axes.grid": False,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "legend.handlelength": 1.3,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.0,

        # Export
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.04,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def add_panel_label(
    ax: plt.Axes,
    label: str,
    x: float = -0.12,
    y: float = 1.05,
    fontsize: float = 10.5,
) -> None:
    """Place bold lowercase panel label ('a', 'b', 'c') outside top-left."""
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        color=PALETTE["ink"],
        ha="left",
        va="bottom",
        clip_on=False,
    )


def despine(ax: plt.Axes, left: bool = False, bottom: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(not left)
    ax.spines["bottom"].set_visible(not bottom)


def draw_badge(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    fc: str = "#F1F5F9",
    ec: str = "#CBD5E1",
    tc: str = "#1F2933",
    fontsize: float = 6.8,
    ha: str = "center",
    va: str = "center",
    weight: str = "bold",
    pad: float = 0.28,
    use_axes_coords: bool = True,
    zorder: int = 10,
) -> None:
    """Draw a clean rounded pill badge for callouts and summary metrics."""
    kwargs = {"transform": ax.transAxes} if use_axes_coords else {}
    ax.text(
        x, y, text,
        ha=ha, va=va,
        fontsize=fontsize,
        fontweight=weight,
        color=tc,
        bbox=dict(boxstyle=f"round,pad={pad}", facecolor=fc, edgecolor=ec, linewidth=0.75),
        zorder=zorder,
        **kwargs,
    )


def format_p(p: Optional[float], include_p: bool = True) -> str:
    """Format p-values cleanly with publication scientific notation."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n.s."
    prefix = "p = " if include_p else ""
    if p >= 0.05:
        return f"{prefix}{p:.2f} (n.s.)"
    if p >= 0.001:
        return f"{prefix}{p:.4f}".rstrip("0").rstrip(".")
    exp = int(np.floor(np.log10(p)))
    mant = p / (10.0 ** exp)
    return rf"${prefix}{mant:.1f}\times 10^{{{exp}}}$"


def resolve_paths(script_file: str) -> dict[str, Path]:
    """Auto-locate kit assets, results/, and output directory regardless of cwd."""
    code_dir = Path(script_file).resolve().parent
    kit_root = code_dir.parent

    # Optional path overrides via environment variables
    env_results = os.environ.get("QUATPACK_RESULTS_DIR", "").strip()
    results_dir = Path(env_results) if env_results else None
    if results_dir is None or not results_dir.is_dir():
        for cand in [
            kit_root / "results",
            Path.cwd() / "results",
        ]:
            if cand.is_dir():
                results_dir = cand
                break

    env_figs = os.environ.get("QUATPACK_FIGURES_IN_DIR", "").strip()
    figures_in_dir = Path(env_figs) if env_figs else None
    if figures_in_dir is None or not figures_in_dir.is_dir():
        for cand in [
            kit_root / "figures",
            Path.cwd() / "figures",
        ]:
            if cand.is_dir():
                figures_in_dir = cand
                break

    out_dir = Path(os.environ.get("QUATPACK_OUT_DIR", str(kit_root / "figures_preview")))
    out_dir.mkdir(parents=True, exist_ok=True)

    return {
        "kit_root": kit_root,
        "assets_dir": kit_root / "assets",
        "results_dir": results_dir,
        "plot_tables_dir": results_dir / "plot_tables",
        "figures_in_dir": figures_in_dir,
        "out_dir": out_dir,
    }


def find_ghostscript():
    env_gs = os.environ.get("GS_BIN", "").strip()
    if env_gs and Path(env_gs).is_file() and os.access(env_gs, os.X_OK):
        return env_gs
    w = shutil.which("gs")
    if w:
        return w
    for base in ("miniconda3", "anaconda3", "miniforge3", "mambaforge"):
        cand = Path.home()/base/"envs"/"pdftools"/"bin"/"gs"
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _read_pdf_size_in(pdf_path):
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    box = PdfReader(str(pdf_path)).pages[0].mediabox
    return float(box.width)/72.0, float(box.height)/72.0


def compress_pdf_images(pdf_path, dpi=300, min_bytes=500*1024, force=False):
    target = Path(pdf_path)
    if not target.is_file():
        return False
    orig_size = target.stat().st_size
    if not force and orig_size <= min_bytes:
        return False
    gs_bin = find_ghostscript()
    if gs_bin is None:
        print(f"[WARN] Ghostscript not found; skipped {target.name}")
        return False
    orig_dim = _read_pdf_size_in(target)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.stem}_", suffix=".pdf", dir=str(target.parent))
    os.close(fd); tmp_path = Path(tmp_name)
    try:
        cmd = [gs_bin, "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.5", "-dNOPAUSE", "-dQUIET",
               "-dBATCH", "-dEmbedAllFonts=true", "-dSubsetFonts=true", "-dAutoRotatePages=/None",
               "-dDownsampleColorImages=true", f"-dColorImageResolution={dpi}",
               "-dColorImageDownsampleType=/Bicubic", "-dAutoFilterColorImages=false",
               "-dEncodeColorImages=true", "-dColorImageFilter=/DCTEncode",
               "-dDownsampleGrayImages=true", f"-dGrayImageResolution={dpi}",
               "-dGrayImageDownsampleType=/Bicubic", "-dAutoFilterGrayImages=false",
               "-dGrayImageFilter=/DCTEncode", f"-sOutputFile={tmp_path}",
               "-c", "<< /ColorImageDict << /QFactor 0.15 /Blend 1 /HSamples [1 1 1 1] /VSamples [1 1 1 1] >> >> setdistillerparams",
               "-f", str(target)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            return False
        if shutil.which("pdffonts") is not None:
            pf = subprocess.run(["pdffonts", str(tmp_path)], capture_output=True, text=True)
            if pf.returncode != 0 or re.search(r"\bType\s*3\b", pf.stdout, flags=re.IGNORECASE):
                return False
        new_dim = _read_pdf_size_in(tmp_path)
        if orig_dim and new_dim and (abs(orig_dim[0]-new_dim[0]) > 0.02 or abs(orig_dim[1]-new_dim[1]) > 0.02):
            return False
        if tmp_path.stat().st_size < orig_size:
            os.replace(tmp_path, target)
            print(f"[COMP] {target.name}: {orig_size/1024:.1f} KB -> {target.stat().st_size/1024:.1f} KB")
            return True
        return False
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def save_figure(fig, out_stem, exact_bbox=True, compress_pdf=True, strict_acs=True):
    stem = Path(out_stem); stem.parent.mkdir(parents=True, exist_ok=True)
    bbox_mode = "standard" if exact_bbox else "tight"
    pad = 0.0 if exact_bbox else 0.04
    pdf_path = Path(f"{stem}.pdf"); png_path = Path(f"{stem}.png")
    with mpl.rc_context({"savefig.bbox": bbox_mode, "savefig.pad_inches": pad}):
        fig.savefig(pdf_path, dpi=300)
        fig.savefig(png_path, dpi=600)
    plt.close(fig)
    if compress_pdf:
        compress_pdf_images(pdf_path, dpi=300)
    dims = _read_pdf_size_in(pdf_path)
    if dims is not None:
        w_in, h_in = dims
        is_toc = "toc" in stem.name.lower()
        ok = (abs(w_in-3.25) <= 0.02 and abs(h_in-1.75) <= 0.02) if is_toc else (w_in <= 7.01 and h_in <= 9.16)
        if not ok:
            msg = f"[ACS-DIM-FAIL] {pdf_path.name}: {w_in:.2f} x {h_in:.2f} in"
            if strict_acs: raise ValueError(msg)
            print(msg)
        else:
            print(f"[OK] Saved {pdf_path.name} ({w_in:.2f} x {h_in:.2f} in, {pdf_path.stat().st_size/1024:.1f} KB)")
