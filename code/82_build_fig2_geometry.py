#!/usr/bin/env python3
"""Build Figure 4: cross-architecture polarity shift, backbone-only control,
and native sequence recovery.

Reads ``results/plot_tables/plot_compartment_shift.tsv`` when present and
otherwise uses the reference cluster medians stored in the script (matching
results/stats_cluster_level.json and results/esmif_cluster_level.json).

Outputs: figures/fig4_cross_arch_geometry.pdf (vector) and .png (600 DPI)"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
from matplotlib.legend_handler import HandlerTuple
import matplotlib.pyplot as plt
import numpy as np

# Ensure local plot_style is importable regardless of cwd
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from plot_style import (
    FIG_WIDTH,
    PALETTE,
    add_panel_label,
    apply_journal_style,
    despine,
    draw_badge,
    format_p,
    resolve_paths,
    save_figure,
)


# ---------------------------------------------------------------------------
# 1. Reference cluster medians (fallback)
# ---------------------------------------------------------------------------
FALLBACK_PANEL_A: list[dict[str, Any]] = [
    # Upper zone: Interface core
    {
        "zone": "interface_core",
        "compartment": "Interface core",
        "model": "ProteinMPNN",
        "label": "ProteinMPNN",
        "sublabel": "79 clusters",
        "median": -0.629,
        "p": 1.1e-11,
        "n": 79,
        "color": PALETTE["assembly"],
        "text_color": PALETTE["assembly_dark"],
        "y": 5.85,
    },
    {
        "zone": "interface_core",
        "compartment": "Interface core",
        "model": "SolubleMPNN",
        "label": "SolubleMPNN",
        "sublabel": "79 clusters",
        "median": -0.771,
        "p": 1.9e-12,
        "n": 79,
        "color": PALETTE["soluble"],
        "text_color": PALETTE["soluble_dark"],
        "y": 4.80,
    },
    {
        "zone": "interface_core",
        "compartment": "Interface core",
        "model": "ESM-IF1",
        "label": "ESM-IF1",
        "sublabel": "78 cl., monomer-trained",
        "median": -0.826,
        "p": 2.7e-12,
        "n": 78,
        "color": PALETTE["esmif"],
        "text_color": "#4C3E73",
        "y": 3.75,
    },
    # Lower zone: Negative controls (Monomer core & Surface)
    {
        "zone": "neg_control",
        "compartment": "Monomer core",
        "model": "ProteinMPNN",
        "label": "Monomer core (MPNN)",
        "sublabel": None,
        "median": -0.002,
        "p": 1.2699933679793064e-07,
        "n": 80,
        "color": PALETTE["assembly"],
        "text_color": PALETTE["assembly_dark"],
        "y": 2.38,
    },
    {
        "zone": "neg_control",
        "compartment": "Monomer core",
        "model": "ESM-IF1",
        "label": "Monomer core (ESM-IF1)",
        "sublabel": None,
        "median": 0.124,
        "p": 9.4e-9,
        "n": 78,
        "color": PALETTE["esmif"],
        "text_color": "#4C3E73",
        "y": 1.76,
    },
    {
        "zone": "neg_control",
        "compartment": "Surface",
        "model": "ProteinMPNN",
        "label": "Surface (MPNN)",
        "sublabel": None,
        "median": 0.011,
        "p": 1.9132577027726523e-11,
        "n": 80,
        "color": PALETTE["assembly"],
        "text_color": PALETTE["assembly_dark"],
        "y": 1.04,
    },
    {
        "zone": "neg_control",
        "compartment": "Surface",
        "model": "ESM-IF1",
        "label": "Surface (ESM-IF1)",
        "sublabel": None,
        "median": 0.056,
        "p": 4.0e-6,
        "n": 78,
        "color": PALETTE["esmif"],
        "text_color": "#4C3E73",
        "y": 0.42,
    },
]

FALLBACK_PANEL_B: list[dict[str, Any]] = [
    {
        "model": "Protein-\nMPNN",
        "full": -0.742,
        "backbone": -0.606,
        "retained_struct": "82% retained",
        "n": 92,
        "color": PALETTE["assembly"],
        "text_color": PALETTE["assembly_dark"],
        "light": PALETTE["assembly_light"],
    },
    {
        "model": "Soluble-\nMPNN",
        "full": -0.833,
        "backbone": -0.781,
        "retained_struct": "94% retained",
        "n": 92,
        "color": PALETTE["soluble"],
        "text_color": PALETTE["soluble_dark"],
        "light": PALETTE["soluble_light"],
    },
]

FALLBACK_PANEL_C: list[dict[str, Any]] = [
    {
        "model": "Protein-\nMPNN",
        "single": 0.333,
        "assembly": 0.444,
        "delta": "+0.111",
        "improved": "68/98",
        "p": 1.3e-5,
        "color": PALETTE["assembly"],
        "text_color": PALETTE["assembly_dark"],
        "light": PALETTE["assembly_light"],
    },
    {
        "model": "Soluble-\nMPNN",
        "single": 0.333,
        "assembly": 0.448,
        "delta": "+0.114",
        "improved": "65/98",
        "p": 1.7e-4,
        "color": PALETTE["soluble"],
        "text_color": PALETTE["soluble_dark"],
        "light": PALETTE["soluble_light"],
    },
]


# ---------------------------------------------------------------------------
# 2. Optional Per-Cluster TSV Loader (Graceful Upgrade Hook)
# ---------------------------------------------------------------------------
def _bootstrap_median_ci(vals: np.ndarray, n_boot: int = 4000, seed: int = 37) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    meds = np.median(vals[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return float(lo), float(hi)


def load_compartment_clusters(tsv_path: Path) -> dict[tuple[str, str], np.ndarray]:
    """Read optional `plot_compartment_shift.tsv` if present."""
    if not tsv_path.is_file():
        return {}
    import csv

    grouped: dict[tuple[str, str], list[float]] = {}
    with tsv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if not reader.fieldnames:
            return {}
        val_col = next(
            (c for c in ("shift", "delta", "delta_ln_ratio", "value") if c in reader.fieldnames),
            None,
        )
        if val_col is None or "compartment" not in reader.fieldnames or "model" not in reader.fieldnames:
            return {}
        for row in reader:
            try:
                v = float(row[val_col])
            except (TypeError, ValueError):
                continue
            if np.isnan(v):
                continue
            comp = row["compartment"].strip().lower().replace("_", " ")
            mod = row["model"].strip().lower()
            grouped.setdefault((comp, mod), []).append(v)

    return {k: np.asarray(v, dtype=float) for k, v in grouped.items() if len(v) >= 5}


# ---------------------------------------------------------------------------
# 3. Panel Builders
# ---------------------------------------------------------------------------
def draw_panel_a(ax: plt.Axes, cluster_map: dict[tuple[str, str], np.ndarray]) -> None:
    """Panel a: Cross-architecture compartment horizontal diverging dumbbell plot."""
    xlim = (-1.26, 0.30)
    ylim = (-0.05, 7.25)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    despine(ax, left=True)

    # Shaded zone bands
    # Upper band: Interface core (warm pale coral/peach tint)
    ax.axhspan(3.22, 6.62, facecolor="#FEF3EE", edgecolor="none", zorder=0)
    ax.plot(
        [xlim[0], xlim[0]], [3.22, 6.62],
        color=PALETTE["single"], lw=2.4, solid_capstyle="butt", zorder=2, clip_on=False,
    )

    # Lower band: Negative controls (soft cool gray)
    ax.axhspan(0.05, 2.92, facecolor=PALETTE["neutral_light"], edgecolor="none", zorder=0)
    ax.plot(
        [xlim[0], xlim[0]], [0.05, 2.92],
        color=PALETTE["neutral"], lw=2.4, solid_capstyle="butt", zorder=2, clip_on=False,
    )

    # Zone headers cleanly inside top-left of each band
    ax.text(
        xlim[0] + 0.035, 6.86, "Interface core",
        fontsize=7.2, fontweight="bold", color=PALETTE["single_dark"],
        ha="left", va="top", zorder=5,
    )
    ax.text(
        xlim[0] + 0.035, 2.82, "Negative controls",
        fontsize=7.2, fontweight="bold", color=PALETTE["muted"],
        ha="left", va="top", zorder=5,
    )

    # Subtle vertical gridlines & zero reference line
    for gx in (-1.0, -0.5, 0.25):
        ax.axvline(gx, color=PALETTE["grid"], lw=0.5, ls=":", zorder=1)
    ax.axvline(0.0, color=PALETTE["ink"], lw=0.95, ls="--", zorder=2)

    rng = np.random.default_rng(42)
    y_ticks: list[float] = []
    y_labels: list[str] = []

    for row in FALLBACK_PANEL_A:
        y = row["y"]
        color = row["color"]
        tc = row["text_color"]
        comp_key = row["compartment"].lower()
        mod_key = row["model"].lower()
        vals = cluster_map.get((comp_key, mod_key))

        if vals is not None:
            med = float(np.median(vals))
            q25, q75 = np.percentile(vals, [25, 75])
            ci_lo, ci_hi = _bootstrap_median_ci(vals)
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(
                vals, y + jitter,
                s=7.0, facecolor=color, edgecolor="none", alpha=0.22, zorder=3,
            )
            ax.plot([q25, q75], [y, y], color=color, lw=3.8, alpha=0.35, solid_capstyle="round", zorder=4)
            ax.plot([ci_lo, ci_hi], [y, y], color=PALETTE["ink"], lw=1.1, zorder=5)
        else:
            med = row["median"]

        # Diverging lollipop stem from 0 -> median
        stem_lw = 2.4 if row["zone"] == "interface_core" else 1.8
        ax.plot([0.0, med], [y, y], color=color, lw=stem_lw, solid_capstyle="round", zorder=5)

        # Anchor dot at 0 and primary marker at median
        ax.scatter([0.0], [y], s=10, color=PALETTE["white"], edgecolor=PALETTE["neutral"], lw=0.8, zorder=5)
        ms = 54 if row["zone"] == "interface_core" else 34
        marker = "o" if row["model"] != "ESM-IF1" else "D"
        ax.scatter(
            [med], [y],
            s=ms, marker=marker, facecolor=color, edgecolor=PALETTE["white"], lw=1.05, zorder=6,
        )

        # Value & p-value labels
        val_txt = f"{med:+.3f}".replace("-", "−")
        left_anchor = min(med, ci_lo) if vals is not None else med
        if row["zone"] == "interface_core":
            ax.text(
                left_anchor - 0.045, y, val_txt,
                fontsize=7.2, fontweight="bold", color=tc,
                ha="right", va="center", zorder=7,
            )
            p_str = format_p(row["p"])
            ax.text(
                med * 0.48, y + 0.19, p_str,
                fontsize=6.2, color=PALETTE["muted"],
                ha="center", va="bottom", zorder=7,
            )
        else:
            # Align all 4 negative-control numbers cleanly to the left of x=0
            # so they never collide with the right-side bracket
            ax.text(
                -0.055, y, val_txt,
                fontsize=6.6,
                fontweight="bold" if row["model"] == "ProteinMPNN" else "normal",
                color=tc, ha="right", va="center", zorder=7,
            )

        y_ticks.append(y)
        if row["sublabel"]:
            y_labels.append(f"{row['label']}\n({row['sublabel']})")
        else:
            y_labels.append(row["label"])

    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=6.7)
    ax.tick_params(axis="y", length=0, pad=4)

    for idx, tick_lbl in enumerate(ax.get_yticklabels()):
        if idx < 3:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(PALETTE["ink"])
        else:
            tick_lbl.set_color(PALETTE["muted"])
            tick_lbl.set_fontsize(6.3)

    # Right-side vertical bracket + annotation in Negative controls: "~60× smaller in MPNN"
    bx = 0.175
    by_lo, by_hi = 0.34, 2.48
    ax.plot(
        [bx - 0.025, bx, bx, bx - 0.025],
        [by_lo, by_lo, by_hi, by_hi],
        color=PALETTE["muted"], lw=0.85, zorder=6,
    )
    ax.text(
        bx + 0.038, 0.5 * (by_lo + by_hi), "7–300× smaller",
        fontsize=6.0, fontweight="bold", color=PALETTE["muted"],
        ha="center", va="center", rotation=90, linespacing=1.08, zorder=7,
    )

    # Top bidirectional semantic arrows aligned to x=0
    zero_ax_x = (0.0 - xlim[0]) / (xlim[1] - xlim[0])
    ax.text(
        zero_ax_x - 0.018, 1.028, "← More hydrophobic (Assembly favored)",
        transform=ax.transAxes, fontsize=6.4, fontweight="bold",
        color=PALETTE["soluble_dark"], ha="right", va="bottom", clip_on=False,
    )
    ax.text(
        zero_ax_x + 0.015, 1.028, "More charged →",
        transform=ax.transAxes, fontsize=6.4, fontweight="bold",
        color=PALETTE["single_dark"], ha="left", va="bottom", clip_on=False,
    )

    ax.set_xticks([-1.0, -0.5, 0.0, 0.25])
    ax.set_xticklabels(["−1.0", "−0.5", "0", "+0.25"])
    ax.set_xlabel("Assembly − Single chain\n(Δ ln[P(charged) / P(hydrophobic)])", fontsize=7.5, labelpad=4)

    add_panel_label(ax, "a", x=-0.34, y=1.10)


def draw_panel_b(ax: plt.Axes) -> None:
    """Panel b: Sequence-masked backbone-only causal control paired dumbbell (n = 92)."""
    ax.set_xlim(-0.74, 1.62)
    ax.set_ylim(-1.02, 0.08)
    despine(ax)

    ax.axhline(0.0, color=PALETTE["ink"], lw=0.95, ls="--", zorder=2)
    for gy in (-0.25, -0.50, -0.75, -1.0):
        ax.axhline(gy, color=PALETTE["grid"], lw=0.5, ls=":", zorder=1)

    xs = [0.0, 1.0]
    for x, row in zip(xs, FALLBACK_PANEL_B):
        c = row["color"]
        tc = row["text_color"]
        y_full = row["full"]
        y_bb = row["backbone"]

        # Vertical dumbbell connector
        ax.plot([x, x], [y_full, y_bb], color=c, lw=2.2, zorder=4)

        # Full assembly (solid filled dot) & Backbone-only (hollow thick-edge dot)
        ax.scatter([x], [y_full], s=48, facecolor=c, edgecolor=PALETTE["white"], lw=1.0, zorder=6)
        ax.scatter([x], [y_bb], s=48, facecolor=PALETTE["white"], edgecolor=c, lw=1.9, zorder=7)

        # Value annotations
        ax.text(
            x, y_full - 0.048, f"{y_full:+.3f}".replace("-", "−"),
            fontsize=7.0, fontweight="bold", color=tc, ha="center", va="top", zorder=8,
        )
        ax.text(
            x, y_bb + 0.048, f"{y_bb:+.3f}".replace("-", "−"),
            fontsize=7.0, fontweight="bold", color=tc, ha="center", va="bottom", zorder=8,
        )

        # Enzyme-level change badge cleanly above the upper label
        badge_y = y_bb + 0.165
        draw_badge(
            ax, x, badge_y, row["retained_struct"],
            fc=row["light"], ec=c, tc=tc, fontsize=5.9, pad=0.18,
            use_axes_coords=False, zorder=8,
        )

    # Compact legend in the open upper space
    h_full = mlines.Line2D(
        [], [], marker="o", linestyle="none", markersize=5.4,
        markerfacecolor=PALETTE["ink"], markeredgecolor=PALETTE["white"], markeredgewidth=0.8,
        label="Full assembly",
    )
    h_bb = mlines.Line2D(
        [], [], marker="o", linestyle="none", markersize=5.4,
        markerfacecolor=PALETTE["white"], markeredgecolor=PALETTE["ink"], markeredgewidth=1.6,
        label="Backbone-only\n(seq masked)",
    )
    ax.legend(
        handles=[h_full, h_bb],
        loc="upper left", bbox_to_anchor=(0.01, 0.91),
        fontsize=6.4, handletextpad=0.35, labelspacing=0.45,
        frameon=False,
    )

    ax.set_xticks(xs)
    ax.set_xticklabels([r["model"] for r in FALLBACK_PANEL_B], fontsize=7.1, fontweight="bold", linespacing=1.05)
    ax.set_yticks([-1.0, -0.75, -0.5, -0.25, 0.0])
    ax.set_yticklabels(["−1.0", "−0.75", "−0.5", "−0.25", "0"])
    ax.set_ylabel("Interface-core shift\n(Δ ln[P(charged) / P(hydrophobic)])", fontsize=6.9, labelpad=3)
    ax.set_title("Backbone-only control\n(n = 92 structures)", fontsize=7.7, fontweight="bold", pad=6)

    add_panel_label(ax, "b", x=-0.28, y=1.10)


def draw_panel_c(ax: plt.Axes) -> None:
    """Panel c: Symmetry-tied native sequence recovery jump (n = 98 enzymes)."""
    ax.set_xlim(-0.70, 1.70)
    ax.set_ylim(0.240, 0.578)
    despine(ax)

    for gy in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
        ax.axhline(gy, color=PALETTE["grid"], lw=0.5, ls=":", zorder=1)

    xs = [0.0, 1.0]
    for x, row in zip(xs, FALLBACK_PANEL_C):
        c = row["color"]
        tc = row["text_color"]
        y0 = row["single"]
        y1 = row["assembly"]

        # Upward arrow from Single chain -> Assembly (symmetry-tied)
        ax.annotate(
            "",
            xy=(x, y1 - 0.011),
            xytext=(x, y0 + 0.011),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.22,head_length=0.30",
                color=c, lw=2.0, shrinkA=0, shrinkB=0,
            ),
            zorder=4,
        )

        # Single-chain marker (coral red) & Assembly symmetry-tied marker (model color)
        ax.scatter(
            [x], [y0], s=54, facecolor=PALETTE["single"],
            edgecolor=PALETTE["white"], lw=1.0, zorder=6,
        )
        ax.scatter(
            [x], [y1], s=60, facecolor=c,
            edgecolor=PALETTE["white"], lw=1.0, zorder=6,
        )

        # Exact value labels
        ax.text(
            x, y0 - 0.015, f"{y0:.3f}",
            fontsize=6.9, fontweight="bold", color=PALETTE["single_dark"],
            ha="center", va="top", zorder=7,
        )
        ax.text(
            x, y1 + 0.014, f"{y1:.3f}",
            fontsize=7.1, fontweight="bold", color=tc,
            ha="center", va="bottom", zorder=7,
        )

        # Delta pill badge centered right on the midpoint of the arrow (symmetric, zero overflow)
        ax.text(
            x, 0.5 * (y0 + y1) - 0.002, row["delta"],
            fontsize=6.6, fontweight="bold", color=tc,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=row["light"], edgecolor=c, lw=0.7),
            zorder=8,
        )

        # Improved count + p-value cleanly stacked above top value with gentle horizontal offset
        p_str = format_p(row["p"])
        x_txt = x - 0.06 if x == 0.0 else x + 0.14
        ax.text(
            x_txt, y1 + 0.044, f"{row['improved']} impr.\n{p_str}",
            fontsize=5.6, color=PALETTE["muted"],
            ha="center", va="bottom", linespacing=1.18, zorder=7,
        )

    # Compact legend cleanly in the bottom band below 0.333
    h_sc = mlines.Line2D(
        [], [], marker="o", linestyle="none", markersize=5.2,
        markerfacecolor=PALETTE["single"], markeredgecolor=PALETTE["white"], markeredgewidth=0.8,
        label="Single chain",
    )
    h_as_mpnn = mlines.Line2D(
        [], [], marker="o", linestyle="none", markersize=5.0,
        markerfacecolor=PALETTE["assembly"], markeredgecolor=PALETTE["white"], markeredgewidth=0.7,
    )
    h_as_sol = mlines.Line2D(
        [], [], marker="o", linestyle="none", markersize=5.0,
        markerfacecolor=PALETTE["soluble"], markeredgecolor=PALETTE["white"], markeredgewidth=0.7,
    )
    ax.legend(
        handles=[h_sc, (h_as_mpnn, h_as_sol)],
        labels=["Single chain", "Assembly (sym.-tied)"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.10)},
        loc="lower center", bbox_to_anchor=(0.50, 0.005),
        ncol=1, fontsize=6.1, handletextpad=0.35, labelspacing=0.22,
        frameon=True, facecolor=PALETTE["white"], edgecolor="none", framealpha=0.88,
    )

    ax.set_xticks(xs)
    ax.set_xticklabels([r["model"] for r in FALLBACK_PANEL_C], fontsize=7.1, fontweight="bold", linespacing=1.05)
    ax.set_yticks([0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55])
    ax.set_yticklabels(["0.25", "0.30", "0.35", "0.40", "0.45", "0.50", "0.55"])
    ax.set_ylabel("Native sequence recovery", fontsize=7.4, labelpad=3)
    ax.set_title("Native recovery\n(n = 98 enzymes)", fontsize=7.7, fontweight="bold", pad=6)

    add_panel_label(ax, "c", x=-0.28, y=1.10)


# ---------------------------------------------------------------------------
# 4. Main Assembly
# ---------------------------------------------------------------------------
def build_figure() -> Path:
    apply_journal_style()
    paths = resolve_paths(__file__)

    tsv_path = paths["plot_tables_dir"] / "plot_compartment_shift.tsv"
    cluster_map = load_compartment_clusters(tsv_path)
    if cluster_map:
        print(f"[INFO] Loaded per-cluster distributions from {tsv_path} ({len(cluster_map)} groups)")
    else:
        print("[INFO] plot_compartment_shift.tsv not found; using reference cluster medians.")

    fig = plt.figure(figsize=(FIG_WIDTH["double"], 3.45))
    gs = gridspec.GridSpec(
        1, 3,
        figure=fig,
        width_ratios=[1.46, 0.94, 1.00],
        left=0.205, right=0.985, top=0.840, bottom=0.180,
        wspace=0.48,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    draw_panel_a(ax_a, cluster_map)
    draw_panel_b(ax_b)
    draw_panel_c(ax_c)

    out_stem = paths["out_dir"] / "fig4_cross_arch_geometry"
    save_figure(fig, out_stem)
    return Path(f"{out_stem}.png")


if __name__ == "__main__":
    build_figure()
