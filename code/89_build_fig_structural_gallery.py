#!/usr/bin/env python3
"""Build Figure 6: cross-oligomer structural gallery and atomic interface comparison.

Composes 600-dpi PyMOL renders from code/render_structural_gallery.py with
quantitative interface metrics from results/ (pyrosetta_decomp.tsv,
sc_value.tsv, polarity_per_compartment.tsv, energy_binding_decomposition.tsv,
interface_entry_summary.tsv). Output is a 7.00-in-wide vector PDF plus 600-dpi
PNG.

Layout:
  - Panels a-c: C2 homodimer (5VR6), C3 homotrimer (3U1K), D2 homotetramer
    (4D1N); interface-core residues colored by ProteinMPNN polarity shift.
  - Panel d: atomic close-up (5VR6 or 139L) with paired energy decomposition.

Usage:
  pymol -cq code/render_structural_gallery.py
  python3 code/89_build_fig_structural_gallery.py --out-stem figures/fig5_structural_gallery"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Ensure local plot_style is importable whether run from v11_review/code/ or standalone
_SCRIPT_DIR = Path(__file__).resolve().parent
for _cand in [
    _SCRIPT_DIR,
    _SCRIPT_DIR.parent / "code",
]:
    if (_cand / "plot_style.py").is_file():
        sys.path.insert(0, str(_cand))
        break

from plot_style import (  # noqa: E402
    FIG_WIDTH,
    PALETTE,
    add_panel_label,
    apply_journal_style,
    despine,
    draw_badge,
    resolve_paths,
    save_figure,
)

# ---------------------------------------------------------------------------
# Gallery cases (matching render_structural_gallery.py)
# ---------------------------------------------------------------------------
GALLERY_CASES = [
    {
        "panel": "a",
        "pdb": "5VR6",
        "assembly_id": 1,
        "oligomer": "$C_2$ Homodimer",
        "ec": "EC 3.1.3.48",
        "png_name": "_gallery_5vr6_dimer.png",
        "hotspots": "Met436 (−5.09), Phe433 (−4.55)",
    },
    {
        "panel": "b",
        "pdb": "3U1K",
        "assembly_id": 1,
        "oligomer": "$C_3$ Homotrimer",
        "ec": "EC 2.7.7.8",
        "png_name": "_gallery_3u1k_trimer.png",
        "hotspots": "Phe377 (−5.53), Ala633 (−4.69)",
    },
    {
        "panel": "c",
        "pdb": "4D1N",
        "assembly_id": 1,
        "oligomer": "$D_2$ Homotetramer",
        "ec": "EC 1.14.13.39",
        "png_name": "_gallery_4d1n_tetramer.png",
        "hotspots": "Trp681 (−6.60), Met337 (−4.91)",
    },
]

ATOMIC_META = {
    "139L": {
        "assembly_id": 2,
        "title": "139L ($C_2$ homodimer, EC 3.2.1.17)",
        "hotspots": "Phe4, Cys68, Leu79",
        "asm_png": "_atomic_139l_assembly.png",
        "sng_png": "_atomic_139l_single.png",
    },
    "5VR6": {
        "assembly_id": 1,
        "title": "5VR6 ($C_2$ homodimer, EC 3.1.3.48)",
        "hotspots": "Met436, Phe433, Leu408",
        "asm_png": "_atomic_5vr6_assembly.png",
        "sng_png": "_atomic_5vr6_single.png",
    },
}


# ---------------------------------------------------------------------------
# Path & Data Loaders
# ---------------------------------------------------------------------------
def locate_results_dir(paths: dict[str, Path], cli_dir: str | None = None) -> Path:
    candidates: list[Path] = []
    if cli_dir:
        candidates.append(Path(cli_dir))
    env_dir = os.environ.get("QUATPACK_RESULTS_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    if paths.get("results_dir") is not None:
        candidates.append(paths["results_dir"])
    kit_root = paths["kit_root"]
    candidates.extend([
        kit_root / "results",
    ])
    for cand in candidates:
        if cand and (cand / "pyrosetta_decomp.tsv").is_file():
            return cand
    raise FileNotFoundError(
        f"Could not locate pyrosetta_decomp.tsv in any candidate directory: {candidates}"
    )


def locate_assets_dir(paths: dict[str, Path], cli_dir: str | None = None) -> Path:
    if cli_dir:
        return Path(cli_dir)
    env_dir = os.environ.get("QUATPACK_ASSETS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return paths["assets_dir"]


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def load_case_metrics(results_dir: Path, model: str = "proteinmpnn") -> dict[str, dict[str, Any]]:
    """Load per-case energetics, Sc, polarity, and energy decomposition from results/."""
    target_pdbs = {"5VR6", "3U1K", "4D1N", "139L"}
    data: dict[str, dict[str, Any]] = {
        pdb: {"single": {}, "assembly": {}, "meta": {}, "polarity": {}, "decomp": {"single": {}, "assembly": {}}}
        for pdb in target_pdbs
    }

    for row in read_tsv(results_dir / "pyrosetta_decomp.tsv"):
        pdb = row["pdb"]
        if pdb in target_pdbs and row["model"] == model and row["context"] in ("single", "assembly"):
            ctx = row["context"]
            data[pdb][ctx].update({
                "dg_wt": float(row["dg_wt"]),
                "dg_design": float(row["dg_design"]),
                "ddg": float(row["ddg"]),
                "dSASA_int": float(row["dSASA_int"]),
                "unsat_hbonds": int(float(row["unsat_hbonds"])),
                "n_mutations": int(float(row["n_mutations"])),
                "n_mut_core": int(float(row["n_mut_core"])),
                "dN_charged_core": int(float(row["dN_charged_core"])),
            })

    sc_path = results_dir / "sc_value.tsv"
    if sc_path.is_file():
        for row in read_tsv(sc_path):
            pdb = row["pdb"]
            if pdb in target_pdbs and row["model"] == model and row["context"] in ("single", "assembly"):
                ctx = row["context"]
                data[pdb][ctx].update({
                    "sc_value": float(row["sc_value"]),
                    "packstat": float(row["packstat"]),
                })

    pol_path = results_dir / "polarity_per_compartment.tsv"
    if pol_path.is_file():
        for row in read_tsv(pol_path):
            pdb = row["pdb"]
            if pdb in target_pdbs and row["model"] == model and row["compartment"] == "interface_core":
                data[pdb]["polarity"] = {
                    "n_positions": int(row["n_positions"]),
                    "single_median": float(row["polarity_single_median"]),
                    "assembly_median": float(row["polarity_assembly_median"]),
                    "delta_median": float(row["delta_median"]),
                    "delta_mean": float(row["delta_mean"]),
                }

    ebd_path = results_dir / "energy_binding_decomposition.tsv"
    if ebd_path.is_file():
        for row in read_tsv(ebd_path):
            pdb = row["pdb"]
            if pdb in target_pdbs and row["model"] == model and row["context"] in ("single", "assembly"):
                ctx = row["context"]
                data[pdb]["decomp"][ctx] = {
                    "dg_iam": float(row["dg_iam"]),
                    "fa_atr": float(row["fa_atr"]),
                    "fa_sol_lk": float(row["fa_sol_lk"]),
                    "fa_rep": float(row["fa_rep"]),
                    "fa_elec": float(row["fa_elec"]),
                    "hbond": float(row["hbond"]),
                    "repack_residual": float(row["repack_residual"]),
                }

    ies_path = results_dir / "interface_entry_summary.tsv"
    if ies_path.is_file():
        for row in read_tsv(ies_path):
            pdb = row["pdb"]
            if pdb in target_pdbs:
                data[pdb]["meta"] = {
                    "n_copies": int(row["n_copies"]),
                    "n_interface_core": int(row["n_interface_core"]),
                    "interface_area_per_copy_A2": float(row["interface_area_per_copy_A2"]),
                }

    return data


# ---------------------------------------------------------------------------
# Image Helpers (identical alpha-preserving trim logic to code/85_build_fig5_*.py)
# ---------------------------------------------------------------------------
def _crop_white(arr: np.ndarray, thresh: int = 248, pad: int = 12) -> np.ndarray:
    """Trim transparent or white borders so each PyMOL render fills its frame cleanly."""
    if arr.ndim == 3 and arr.shape[2] == 4 and (arr[:, :, 3] == 0).any():
        mask = arr[:, :, 3] > 8
    else:
        mask = (arr[:, :, :3] < thresh).any(axis=2)
    ys, xs = np.where(mask)
    if ys.size == 0:
        return arr
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(arr.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(arr.shape[1], int(xs.max()) + pad + 1)
    return arr[y0:y1, x0:x1]


def _white_to_alpha(arr: np.ndarray) -> np.ndarray:
    """Preserve PyMOL native RGBA alpha channel or convert white background to alpha."""
    if arr.ndim == 3 and arr.shape[2] == 4 and (arr[:, :, 3] == 0).any():
        return arr.astype(np.float32) / 255.0
    rgb = arr[:, :, :3].astype(np.float32)
    alpha = 1.0 - rgb.min(axis=2) / 255.0
    alpha[alpha < 0.04] = 0.0
    out = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.float32)
    out[:, :, :3] = rgb / 255.0
    out[:, :, 3] = alpha
    return out


def _render_image_or_placeholder(
    ax: plt.Axes,
    png_path: Path,
    placeholder_title: str,
    placeholder_sub: str,
    border_color: str,
    bg_tint: str,
) -> bool:
    """Draw cropped PyMOL PNG into `ax` or a clean structured placeholder if not yet rendered."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    card = mpatches.FancyBboxPatch(
        (0.015, 0.015), 0.970, 0.970,
        boxstyle="round,pad=0.004,rounding_size=0.032",
        fc=bg_tint, ec=border_color, lw=0.80, alpha=0.55, zorder=0,
    )
    ax.add_patch(card)

    if png_path.is_file():
        arr = _white_to_alpha(_crop_white(np.array(Image.open(png_path))))
        iax = ax.inset_axes([0.04, 0.09, 0.92, 0.82])
        iax.imshow(arr, aspect="equal", interpolation="lanczos")
        iax.axis("off")
        return True

    inner = mpatches.FancyBboxPatch(
        (0.07, 0.14), 0.86, 0.72,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        fc=PALETTE["white"], ec=PALETTE["neutral"], lw=0.85, linestyle="--", alpha=0.85, zorder=1,
    )
    ax.add_patch(inner)
    ax.text(
        0.50, 0.57, placeholder_title,
        ha="center", va="center", fontsize=6.9, fontweight="bold",
        color=PALETTE["ink"], zorder=2,
    )
    ax.text(
        0.50, 0.41, f"Awaiting PyMOL render:\n{png_path.name}\n({placeholder_sub})",
        ha="center", va="center", fontsize=5.6, color=PALETTE["muted"],
        linespacing=1.35, zorder=2,
    )
    return False


# ---------------------------------------------------------------------------
# Panel Builders
# ---------------------------------------------------------------------------
def build_gallery_column_top(
    ax: plt.Axes,
    case: dict[str, Any],
    metrics: dict[str, Any],
    assets_dir: Path,
) -> bool:
    """Top row card: PyMOL surface render + stacked header + hotspot annotation."""
    png_path = assets_dir / case["png_name"]
    n_core = metrics["polarity"].get("n_positions", metrics["meta"].get("n_interface_core", 0))
    area = metrics["meta"].get("interface_area_per_copy_A2", 0.0)

    loaded = _render_image_or_placeholder(
        ax,
        png_path=png_path,
        placeholder_title=f"{case['pdb']} — {case['oligomer']}",
        placeholder_sub="run pymol -cq code/render_structural_gallery.py",
        border_color=PALETTE["grid"],
        bg_tint=PALETTE["neutral_light"],
    )

    # Clean two-line header above card (zero horizontal collision)
    add_panel_label(ax, case["panel"], x=-0.02, y=1.08, fontsize=10.0)
    ax.text(
        0.08, 1.095,
        f"{case['oligomer']} — {case['pdb']}",
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=7.8, fontweight="bold", color=PALETTE["ink"], clip_on=False,
    )
    ax.text(
        0.08, 1.020,
        f"{case['ec']}  ·  {n_core} interface-core res.",
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=5.9, color=PALETTE["muted"], clip_on=False,
    )

    draw_badge(
        ax, 0.50, 0.065,
        f"Largest shifts: {case['hotspots']}",
        fc=PALETTE["white"], ec=PALETTE["grid"], tc=PALETTE["ink"],
        fontsize=5.20, weight="normal", pad=0.20,
    )

    if area > 0:
        draw_badge(
            ax, 0.955, 0.935,
            f"{area:,.0f} $\\mathrm{{\\AA}}^2$/copy",
            fc=PALETTE["white"], ec=PALETTE["grid"], tc=PALETTE["muted"],
            fontsize=5.35, weight="bold", ha="right", va="top", pad=0.20,
        )
    return loaded


def build_colorbar_strip(ax: plt.Axes) -> None:
    """Shared colorbar matching render_structural_gallery.py spectrum (-4.5 to 0.0)."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "quatpack_polarity",
        [(0.0, "#A6342E"), (0.5, "#D95F59"), (1.0, "#E2E8F0")],
    )
    cax = ax.inset_axes([0.39, 0.30, 0.25, 0.34])
    norm = mcolors.Normalize(vmin=-4.5, vmax=0.0)
    cb = plt.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cax, orientation="horizontal",
    )
    cb.set_ticks([-4.5, -3.0, -1.5, 0.0])
    cb.ax.tick_params(labelsize=5.9, length=2.2, pad=1.5, color=PALETTE["ink"])
    cb.outline.set_edgecolor(PALETTE["ink"])
    cb.outline.set_linewidth(0.55)

    # label above the bar: at the bar's left the string runs off the canvas
    ax.text(
        0.485, 0.795,
        r"Interface-core $\Delta\ln(\mathrm{Chg/Hyd})$ ($\ln(\mathrm{Chg/Hyd})_{\mathrm{asm}} - \ln(\mathrm{Chg/Hyd})_{\mathrm{single}}$)",
        ha="center", va="center", fontsize=6.0, fontweight="bold", color=PALETTE["ink"],
    )
    ax.text(
        0.72, 0.54,
        "Coral = hydrophobic shift\nTranslucent = partners",
        ha="left", va="center", fontsize=5.6, color=PALETTE["muted"], linespacing=1.2,
    )


def build_metric_strip(
    gs_cell: gridspec.SubplotSpec,
    fig: plt.Figure,
    case: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
    """Column-aligned 3-metric quantitative bar strip (ddG_bind, Sc, Core Polarity)."""
    sub = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=gs_cell, width_ratios=[1.12, 1.0, 1.08], wspace=0.45
    )
    sng = metrics["single"]
    asm = metrics["assembly"]
    pol = metrics["polarity"]

    x = np.array([0.0, 1.0])
    bar_w = 0.56
    colors = [PALETTE["single"], PALETTE["assembly"]]
    edges = [PALETTE["single_dark"], PALETTE["assembly_dark"]]

    # --- Mini-panel 1: ddG_bind (REU) ---
    ax1 = fig.add_subplot(sub[0])
    vals1 = [sng["ddg"], asm["ddg"]]
    bars1 = ax1.bar(x, vals1, width=bar_w, color=colors, edgecolor=edges, linewidth=0.65, zorder=3)
    ax1.set_xlim(-0.58, 1.52)
    ax1.set_ylim(0.0, 195.0)
    ax1.set_yticks([0, 50, 100, 150])
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Sng", "Asm"], fontsize=6.0)
    ax1.tick_params(axis="y", labelsize=5.7, pad=1.5)
    ax1.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.45, zorder=0)
    despine(ax1)
    ax1.set_title(r"$\Delta\Delta G$ (REU)", fontsize=5.5, fontweight="bold", pad=3.0)
    for b, v in zip(bars1, vals1):
        ax1.text(
            b.get_x() + b.get_width() / 2.0, v + 3.5,
            f"+{v:.1f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold",
            color=PALETTE["ink"],
        )
    diff_ddg = asm["ddg"] - sng["ddg"]
    ax1.text(
        0.50, 0.96, f"{diff_ddg:+.1f} REU".replace("-", "\u2212"),
        transform=ax1.transAxes, ha="center", va="top",
        fontsize=5.35, fontweight="bold", color=PALETTE["assembly_dark"],
        bbox=dict(boxstyle="round,pad=0.16", fc=PALETTE["assembly_light"], ec=PALETTE["assembly"], lw=0.55),
    )

    # --- Mini-panel 2: Shape Complementarity (Sc) ---
    ax2 = fig.add_subplot(sub[1])
    vals2 = [sng["sc_value"], asm["sc_value"]]
    bars2 = ax2.bar(x, vals2, width=bar_w, color=colors, edgecolor=edges, linewidth=0.65, zorder=3)
    ax2.axhline(0.60, color=PALETTE["muted"], linestyle="--", linewidth=0.75, zorder=2)
    ax2.set_ylim(0.45, 0.86)
    ax2.set_yticks([0.50, 0.60, 0.70, 0.80])
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Sng", "Asm"], fontsize=6.0)
    ax2.tick_params(axis="y", labelsize=5.7, pad=1.5)
    ax2.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.45, zorder=0)
    despine(ax2)
    ax2.set_title(r"$S_c$", fontsize=5.5, fontweight="bold", pad=3.0)
    for b, v in zip(bars2, vals2):
        ax2.text(
            b.get_x() + b.get_width() / 2.0, v + 0.011,
            f"{v:.2f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold",
            color=PALETTE["ink"], zorder=5,
            bbox=dict(facecolor=PALETTE["white"], edgecolor="none", pad=0.35, alpha=0.88),
        )

    # --- Mini-panel 3: Median Interface-Core Polarity log(P/H) ---
    ax3 = fig.add_subplot(sub[2])
    vals3 = [pol["single_median"], pol["assembly_median"]]
    bars3 = ax3.bar(x, vals3, width=bar_w, color=colors, edgecolor=edges, linewidth=0.65, zorder=3)
    ax3.axhline(0.0, color=PALETTE["ink"], linewidth=0.65, zorder=2)
    ax3.set_ylim(-2.45, 2.25)
    ax3.set_xlim(-0.58, 1.52)
    ax3.set_yticks([-2.0, -1.0, 0.0, 1.0])
    ax3.set_xticks(x)
    ax3.set_xticklabels(["Sng", "Asm"], fontsize=6.0)
    ax3.tick_params(axis="y", labelsize=5.7, pad=1.5)
    ax3.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.45, zorder=0)
    despine(ax3)
    ax3.set_title(r"ln(Chg/Hyd)", fontsize=5.5, fontweight="bold", pad=3.0)
    for b, v in zip(bars3, vals3):
        va = "bottom" if v >= 0 else "top"
        dy = 0.09 if v >= 0 else -0.10
        ax3.text(
            b.get_x() + b.get_width() / 2.0, v + dy,
            f"{v:+.2f}".replace("-", "\u2212"), ha="center", va=va, fontsize=5.4, fontweight="bold",
            color=PALETTE["ink"],
        )
    dn_s = sng["dN_charged_core"]
    dn_a = asm["dN_charged_core"]
    ax3.text(
        0.50, 0.96, rf"$\Delta N_{{\mathrm{{chg}}}}$: {dn_s}$\to${dn_a}",
        transform=ax3.transAxes, ha="center", va="top",
        fontsize=5.15, fontweight="bold", color=PALETTE["single_dark"],
        bbox=dict(boxstyle="round,pad=0.14", fc=PALETTE["single_light"], ec=PALETTE["single"], lw=0.50),
    )


def build_panel_d_atomic(
    gs_row: gridspec.SubplotSpec,
    fig: plt.Figure,
    atomic_pdb: str,
    metrics: dict[str, Any],
    assets_dir: Path,
) -> tuple[bool, bool]:
    """Bottom row (Panel d): Assembly vs Single-Chain atomic PyMOL close-up + Ref2015 delta."""
    # Outer 2-column split with generous gap so Ref2015 y-labels never collide with image cards
    split = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_row, width_ratios=[2.12, 1.00], wspace=0.28
    )
    img_pair = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=split[0], wspace=0.07
    )
    meta = ATOMIC_META[atomic_pdb]
    sng = metrics["single"]
    asm = metrics["assembly"]

    # --- Left: Assembly-conditioned atomic render ---
    ax_asm = fig.add_subplot(img_pair[0])
    ok_asm = _render_image_or_placeholder(
        ax_asm,
        png_path=assets_dir / meta["asm_png"],
        placeholder_title=f"{atomic_pdb} Assembly Design",
        placeholder_sub="intact hydrophobic core packing",
        border_color=PALETTE["assembly"],
        bg_tint=PALETTE["assembly_light"],
    )
    add_panel_label(ax_asm, "d", x=-0.04, y=1.05, fontsize=10.0)
    draw_badge(
        ax_asm, 0.045, 0.94,
        f"{atomic_pdb}: Assembly-conditioned",
        fc=PALETTE["white"], ec=PALETTE["assembly"], tc=PALETTE["assembly_dark"],
        fontsize=5.8, ha="left", va="top", pad=0.22,
    )
    draw_badge(
        ax_asm, 0.50, 0.065,
        rf"$\Delta\Delta G = +{asm['ddg']:.1f}$ REU | $S_c = {asm['sc_value']:.2f}$ | {asm['dSASA_int']:,.0f} $\mathrm{{\AA}}^2$",
        fc=PALETTE["white"], ec=PALETTE["assembly"], tc=PALETTE["assembly_dark"],
        fontsize=5.35, pad=0.20,
    )

    # --- Middle: Single-chain atomic render ---
    ax_sng = fig.add_subplot(img_pair[1])
    ok_sng = _render_image_or_placeholder(
        ax_sng,
        png_path=assets_dir / meta["sng_png"],
        placeholder_title=f"{atomic_pdb} Single-Chain Design",
        placeholder_sub="polar/charged intrusion & loosening",
        border_color=PALETTE["single"],
        bg_tint=PALETTE["single_light"],
    )
    draw_badge(
        ax_sng, 0.50, 0.94,
        f"{atomic_pdb}: Single-chain input (partner omitted)",
        fc=PALETTE["white"], ec=PALETTE["single"], tc=PALETTE["single_dark"],
        fontsize=4.9, ha="center", va="top", pad=0.18,
    )
    draw_badge(
        ax_sng, 0.50, 0.065,
        rf"$\Delta\Delta G = +{sng['ddg']:.1f}$ REU | $S_c = {sng['sc_value']:.2f}$ | {sng['dSASA_int']:,.0f} $\mathrm{{\AA}}^2$",
        fc=PALETTE["white"], ec=PALETTE["single"], tc=PALETTE["single_dark"],
        fontsize=5.35, pad=0.20,
    )

    # --- Right: Ref2015 binding-energy decomposition (Single - Assembly) ---
    ax_dec = fig.add_subplot(split[1])
    d_sng = metrics["decomp"]["single"]
    d_asm = metrics["decomp"]["assembly"]
    terms = [
        ("vdW attr.",    d_sng["fa_atr"] - d_asm["fa_atr"]),
        ("Unbound repacking",  d_sng["repack_residual"] - d_asm["repack_residual"]),
        ("Electrostat.", d_sng["fa_elec"] - d_asm["fa_elec"]),
        ("H-bond",       d_sng["hbond"] - d_asm["hbond"]),
        ("Solvation",    d_sng["fa_sol_lk"] - d_asm["fa_sol_lk"]),
        ("vdW rep.",     d_sng["fa_rep"] - d_asm["fa_rep"]),
    ]
    labels = [t[0] for t in terms]
    deltas = [t[1] for t in terms]
    y_pos = np.arange(len(terms))[::-1]
    bar_cols = [PALETTE["single"] if v > 0 else PALETTE["rep"] for v in deltas]
    bar_eds = [PALETTE["single_dark"] if v > 0 else PALETTE["assembly_dark"] for v in deltas]

    ax_dec.barh(y_pos, deltas, height=0.58, color=bar_cols, edgecolor=bar_eds, linewidth=0.65, zorder=3)
    ax_dec.axvline(0.0, color=PALETTE["ink"], linewidth=0.75, zorder=2)
    ax_dec.set_yticks(y_pos)
    ax_dec.set_yticklabels(labels, fontsize=6.0)
    ax_dec.tick_params(axis="x", labelsize=5.9)
    ax_dec.xaxis.grid(True, color=PALETTE["grid"], linewidth=0.45, zorder=0)
    despine(ax_dec)

    lim_lo = min(-18.0, min(deltas) * 3.2)
    lim_hi = max(13.5, max(deltas) * 1.42)
    ax_dec.set_xlim(lim_lo, lim_hi)
    ax_dec.set_xlabel(r"$\Delta E_{\mathrm{single - asm}}$ (REU)", fontsize=6.4, labelpad=2.5)
    ax_dec.set_title(f"{atomic_pdb} Ref2015 energy decomposition", fontsize=6.8, fontweight="bold", pad=6.0)

    span = lim_hi - lim_lo
    for yp, v in zip(y_pos, deltas):
        ha = "left" if v >= 0 else "right"
        dx = 0.025 * span if v >= 0 else -0.025 * span
        ax_dec.text(
            v + dx, yp, f"{v:+.1f}".replace("-", "\u2212"),
            ha=ha, va="center", fontsize=5.65, fontweight="bold",
            color=PALETTE["single_dark"] if v > 0 else PALETTE["assembly_dark"],
        )

    return ok_asm, ok_sng


# ---------------------------------------------------------------------------
# Main Composer
# ---------------------------------------------------------------------------
def build_figure(
    results_dir: Path,
    assets_dir: Path,
    out_stem: Path,
    model: str = "proteinmpnn",
    atomic_pdb: str = "auto",
) -> None:
    apply_journal_style()
    all_metrics = load_case_metrics(results_dir, model=model)

    if atomic_pdb == "auto":
        if (assets_dir / ATOMIC_META["5VR6"]["asm_png"]).is_file() and (
            assets_dir / ATOMIC_META["5VR6"]["sng_png"]
        ).is_file():
            selected_atomic = "5VR6"
        else:
            selected_atomic = "139L"
    else:
        selected_atomic = atomic_pdb.upper()
        if selected_atomic not in ATOMIC_META:
            raise ValueError(f"Unsupported --atomic-pdb={atomic_pdb}; choose auto, 139L, or 5VR6.")

    fig = plt.figure(figsize=(FIG_WIDTH["double"], 6.80))

    # Explicit vertical bands for crisp breathing room and zero row collisions
    gs_top = gridspec.GridSpec(1, 3, figure=fig, left=0.045, right=0.985, top=0.900, bottom=0.610, wspace=0.09)
    gs_cb  = gridspec.GridSpec(1, 1, figure=fig, left=0.045, right=0.985, top=0.598, bottom=0.556)
    gs_mid = gridspec.GridSpec(1, 3, figure=fig, left=0.055, right=0.985, top=0.528, bottom=0.408, wspace=0.19)
    gs_bot = gridspec.GridSpec(1, 1, figure=fig, left=0.045, right=0.985, top=0.330, bottom=0.070)

    # Shared figure-level legend at very top
    legend_handles = [
        mpatches.Patch(facecolor=PALETTE["single"], edgecolor=PALETTE["single_dark"], lw=0.65, label="Single-chain input (Sng)"),
        mpatches.Patch(facecolor=PALETTE["assembly"], edgecolor=PALETTE["assembly_dark"], lw=0.65, label="Biological assembly input (Asm)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.992),
        ncol=2,
        fontsize=6.9,
        frameon=False,
        handlelength=1.25,
        columnspacing=1.8,
    )

    loaded_gallery = []
    for idx, case in enumerate(GALLERY_CASES):
        ax_img = fig.add_subplot(gs_top[0, idx])
        ok = build_gallery_column_top(ax_img, case, all_metrics[case["pdb"]], assets_dir)
        loaded_gallery.append((case["pdb"], ok))

    ax_cb = fig.add_subplot(gs_cb[0, 0])
    build_colorbar_strip(ax_cb)

    for idx, case in enumerate(GALLERY_CASES):
        build_metric_strip(gs_mid[0, idx], fig, case, all_metrics[case["pdb"]])

    ok_asm, ok_sng = build_panel_d_atomic(
        gs_bot[0, 0], fig, selected_atomic, all_metrics[selected_atomic], assets_dir
    )

    save_figure(fig, out_stem, exact_bbox=True, compress_pdf=True, strict_acs=True)

    missing = [pdb for pdb, ok in loaded_gallery if not ok]
    if not (ok_asm and ok_sng):
        missing.append(f"{selected_atomic}_atomic")
    if missing:
        print(
            f"[INFO] Composed layout with placeholder frames for unrendered PyMOL assets: {', '.join(missing)}.\n"
            f"       Run `pymol -cq code/render_structural_gallery.py` and re-run this script to embed 600-dpi renders."
        )
    else:
        print(f"[DONE] Structural renders embedded (atomic pair: {selected_atomic}).")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compose the cross-oligomer structural gallery figure (7.00 in)."
    )
    parser.add_argument(
        "--results-dir", default=None,
        help="Path to results/ directory (overrides QUATPACK_RESULTS_DIR).",
    )
    parser.add_argument(
        "--assets-dir", default=None,
        help="Path to assets/ directory containing PyMOL PNGs (overrides QUATPACK_ASSETS_DIR).",
    )
    parser.add_argument(
        "--out-stem", default=None,
        help="Output path stem without extension (default: <out_dir>/fig5_structural_gallery).",
    )
    parser.add_argument(
        "--model", default="proteinmpnn", choices=["proteinmpnn", "solublempnn"],
        help="Inverse-folding model for quantitative bars (default: proteinmpnn).",
    )
    parser.add_argument(
        "--atomic-pdb", default="auto", choices=["auto", "139L", "5VR6"],
        help="Atomic closeup PDB pair for Panel d (default: auto -> 5VR6 if rendered, else 139L).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.results_dir:
        os.environ["QUATPACK_RESULTS_DIR"] = args.results_dir
    try:
        paths = resolve_paths(__file__)
    except TypeError:
        kit_root = Path(__file__).resolve().parent.parent
        out_dir = Path(os.environ.get("QUATPACK_OUT_DIR", str(kit_root / "figures_preview")))
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = {"kit_root": kit_root, "assets_dir": kit_root / "assets", "results_dir": None, "out_dir": out_dir}
    results_dir = locate_results_dir(paths, args.results_dir)
    assets_dir = locate_assets_dir(paths, args.assets_dir)
    out_stem = Path(args.out_stem) if args.out_stem else (paths["out_dir"] / "fig5_structural_gallery")
    build_figure(
        results_dir=results_dir,
        assets_dir=assets_dir,
        out_stem=out_stem,
        model=args.model,
        atomic_pdb=args.atomic_pdb,
    )


if __name__ == "__main__":
    main()