#!/usr/bin/env python3
"""Build Figure 5: physical mechanism of quaternary interface preservation.

Panels (double-column 178 mm x 5.85 in, 2 x 2 layout):
  a. Total binding energy summary strip + Rosetta Ref2015 energy decomposition
     diverging bar chart.
  b. Geometric packing loss on the same relaxed poses: shape complementarity
     crossing the 0.60 threshold, buried area, and packstat.
  c. SolubleMPNN spatial decoupling: interface core versus exterior surface
     polarity shifts and SKEMPI 2.0 binding-affinity correlation.
  d. Atomic mechanism schematic (assets/fig3d_decoupling_atomic_raw.jpg)
     with vector labels and quantitative callouts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from decimal import Decimal, ROUND_HALF_UP


def _f2(v):
    """Two-decimal label with conventional half-up rounding (0.695 -> 0.70)."""
    return str(Decimal(str(v)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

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


def _sig_stars(p: float | None) -> str:
    if p is None or np.isnan(p):
        return ""
    if p < 1e-4:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def _fmt_signed(val: float, decimals: int = 2) -> str:
    s = f"{abs(val):.{decimals}f}"
    return f"+{s}" if val >= 0 else f"−{s}"


def _fmt_p_sci(p: float) -> str:
    """Format a p-value as LaTeX-free matplotlib mathtext in scientific notation."""
    if p <= 0.0:
        return "0"
    exp = int(np.floor(np.log10(p)))
    mant = p / 10.0 ** exp
    return rf"{mant:.1f}\times10^{{{exp}}}"


def _load_optional_tsv(path: Path) -> list[dict[str, str]] | None:
    if not path.is_file():
        return None
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            rows.append(dict(zip(header, parts)))
    return rows if rows else None


def _load_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _draw_panel_a(
    fig: plt.Figure,
    gs_cell: gridspec.SubplotSpec,
    extra_stats: dict[str, Any],
    plot_tables_dir: Path,
    decomp: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
) -> None:
    """Panel a: Total dG summary strip + Ref2015 diverging energy decomposition."""
    sub = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_cell, height_ratios=[0.28, 0.72], hspace=0.14
    )
    ax_top = fig.add_subplot(sub[0])
    ax_bar = fig.add_subplot(sub[1])

    # Align Panel 'a' label & title vertically with Panel 'b' (since ax_top is 28% height)
    add_panel_label(ax_top, "a", x=-0.16, y=1.18)
    ax_top.text(
        0.0, 1.20,
        "Ref2015 binding energy & decomposition",
        transform=ax_top.transAxes,
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["ink"],
        ha="left",
        va="bottom",
    )

    # --- Top compact summary strip ---
    ax_top.set_xlim(0, 1)
    ax_top.set_ylim(0, 1)
    ax_top.axis("off")

    sc_block = (extra_stats.get("state_cluster") or {})
    def _med(key: str, default: float) -> str:
        try:
            return _f2(float(sc_block[key]["median"])).replace("-", "−")
        except (KeyError, TypeError, ValueError):
            return _f2(default).replace("-", "−")

    cards = [
        (0.005, 0.305, "Wild-type", _med("wt", -50.71), PALETTE["neutral_light"], PALETTE["neutral"], PALETTE["ink"]),
        (0.348, 0.305, "Assembly", _med("assembly", -45.49), PALETTE["assembly_light"], PALETTE["assembly"], PALETTE["assembly_dark"]),
        (0.690, 0.305, "Single-chain", _med("single", -31.94), PALETTE["single_light"], PALETTE["single"], PALETTE["single_dark"]),
    ]
    for x0, w, label, val, fc, ec, tc in cards:
        box = mpatches.FancyBboxPatch(
            (x0, 0.46), w, 0.49,
            boxstyle="round,pad=0.008,rounding_size=0.04",
            facecolor=fc, edgecolor=ec, linewidth=0.8,
            transform=ax_top.transAxes, clip_on=False,
        )
        ax_top.add_patch(box)
        ax_top.text(
            x0 + w / 2, 0.79, label,
            transform=ax_top.transAxes,
            fontsize=6.2, color=PALETTE["muted"], ha="center", va="center",
        )
        ax_top.text(
            x0 + w / 2, 0.58, f"{val} REU",
            transform=ax_top.transAxes,
            fontsize=7.2, fontweight="bold", color=tc, ha="center", va="center",
        )

    # Highlighted paired ΔΔG pill badge
    pill = mpatches.FancyBboxPatch(
        (0.005, 0.02), 0.990, 0.33,
        boxstyle="round,pad=0.008,rounding_size=0.045",
        facecolor=PALETTE["single_light"],
        edgecolor=PALETTE["single"],
        linewidth=0.85,
        transform=ax_top.transAxes, clip_on=False,
    )
    ax_top.add_patch(pill)
    summary = summary or {}
    cl_dg = (extra_stats.get("energy_cluster") or {}).get("ddg", {})
    pair_med = float(cl_dg.get("median", summary.get("paired_diff_median", 15.46)))
    pair_ncl = int(cl_dg.get("n_clusters", 75))
    pair_p = float(cl_dg.get("p", summary.get("wilcoxon_p", 1.3e-26)))
    ax_top.text(
        0.50, 0.185,
        rf"Cluster $\Delta\Delta G$ = +{pair_med:.2f} REU   ({pair_ncl} clusters, {format_p(pair_p)})",
        transform=ax_top.transAxes,
        fontsize=5.9, fontweight="bold", color=PALETTE["single_dark"],
        ha="center", va="center",
    )

    # --- Lower diverging bar chart ---
    ec = extra_stats.get("energy_cluster", {})
    terms_json = (decomp or {}).get("terms", {})

    def term_val(key: str, default: float) -> float:
        # Bar lengths are CLUSTER-level medians, matching the cluster-level
        # Wilcoxon p values printed beside them (point estimate and test must
        # share the sampling unit). Fall back to the pair-level table only if
        # the cluster block is missing.
        try:
            return float(ec[key]["median"])
        except (KeyError, TypeError, ValueError):
            try:
                return float(terms_json[key]["median_paired_diff"])
            except (KeyError, TypeError, ValueError):
                return default

    terms = [
        ("fa_atr", "fa_atr\n(vdW attract.)", term_val("fa_atr", 10.40), ec.get("fa_atr", {}).get("p", 1.2e-11), PALETTE["single"]),
        ("fa_sol_lk", "fa_sol + lk_ball_wtd\n(solvation)", term_val("fa_sol_lk", 2.73), ec.get("fa_sol_lk", {}).get("p", 0.011), "#E07D77"),
        ("hbond", "hbond\n(H-bonds)", term_val("hbond", 0.78), ec.get("hbond", {}).get("p", 1.0e-3), "#EBABA6"),
        ("repack_residual", "Unbound\nrepacking", term_val("repack_residual", 0.51), ec.get("repack_residual", {}).get("p", 0.081), PALETTE["neutral"]),
        ("fa_elec", "fa_elec\n(electrostat.)", term_val("fa_elec", 0.70), ec.get("fa_elec", {}).get("p", 0.086), PALETTE["neutral"]),
        ("fa_rep", "fa_rep\n(steric rep.)", term_val("fa_rep", -2.10), ec.get("fa_rep", {}).get("p", 2.2e-11), PALETTE["rep"]),
    ]

    # Optional cluster IQR overlay if plot_energy_decomp_cluster.tsv exists
    iqr_map: dict[str, tuple[float, float]] = {}
    tsv_rows = _load_optional_tsv(plot_tables_dir / "plot_energy_decomp_cluster.tsv")
    if tsv_rows:
        for r in tsv_rows:
            key = r.get("term", r.get("metric", ""))
            if key and "q25" in r and "q75" in r:
                try:
                    iqr_map[key] = (float(r["q25"]), float(r["q75"]))
                except ValueError:
                    pass

    y_pos = np.arange(len(terms))[::-1]
    vals = [t[2] for t in terms]
    colors = [t[4] for t in terms]
    labels = [t[1] for t in terms]

    ax_bar.axvline(0.0, color=PALETTE["ink"], linewidth=0.85, zorder=2)
    ax_bar.xaxis.grid(True, linestyle=":", linewidth=0.55, color=PALETTE["grid"], zorder=0)
    ax_bar.set_axisbelow(True)

    ax_bar.barh(
        y_pos, vals, height=0.64, color=colors,
        edgecolor=PALETTE["ink"], linewidth=0.55, zorder=3,
    )

    for idx, (key, _lbl, val, pval, _col) in enumerate(terms):
        y = y_pos[idx]
        if key in iqr_map:
            q25, q75 = iqr_map[key]
            y_err = y - 0.14 if val >= 0 else y
            x_lo, x_hi = -6.8, 14.8
            c25 = max(q25, x_lo + 0.18)
            c75 = min(q75, x_hi - 0.18)
            ax_bar.plot([c25, c75], [y_err, y_err], color="#334155", lw=0.95, zorder=4)
            ax_bar.plot([c25, c75], [y_err, y_err], "|", color="#334155", ms=3.6, mew=0.9, zorder=4)
            if q25 < x_lo + 0.18:
                ax_bar.annotate("", xy=(c25 - 0.10, y_err), xytext=(c25 + 0.28, y_err),
                                arrowprops=dict(arrowstyle="->", color="#334155", lw=0.8), zorder=4)
            if q75 > x_hi - 0.18:
                ax_bar.annotate("", xy=(c75 + 0.10, y_err), xytext=(c75 - 0.28, y_err),
                                arrowprops=dict(arrowstyle="->", color="#334155", lw=0.8), zorder=4)

        stars = _sig_stars(pval)
        if val >= 0:
            txt = f"+{_f2(val)} {stars}".strip()
            tcol = PALETTE["muted"] if stars == "n.s." else PALETTE["single_dark"]
            ax_bar.text(
                val + 0.28, y + 0.14, txt,
                ha="left", va="center", fontsize=6.6,
                fontweight="bold" if key == "fa_atr" else "normal",
                color=tcol, zorder=5,
                bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.85),
            )
        else:
            txt = f"−{_f2(abs(val))} {stars}".strip()
            ax_bar.text(
                0.26, y, txt,
                ha="left", va="center", fontsize=6.6,
                fontweight="bold", color=PALETTE["assembly_dark"],
            )

    # Callout badge emphasizing "Loosening, not clashes"
    draw_badge(
        ax_bar, 0.76, 0.08,
        "Underpacking,\nnot clashes",
        fc=PALETTE["assembly_light"],
        ec=PALETTE["rep"],
        tc=PALETTE["assembly_dark"],
        fontsize=6.4,
        pad=0.28,
        use_axes_coords=True,
    )

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, fontsize=6.0, linespacing=1.12)
    ax_bar.set_xlim(-6.8, 14.8)
    ax_bar.set_ylim(-0.62, len(terms) - 0.38)
    ax_bar.set_xticks([-4, -2, 0, 2, 4, 6, 8, 10, 12, 14])
    ax_bar.tick_params(axis="x", labelsize=6.8)
    ax_bar.tick_params(axis="y", length=0)
    despine(ax_bar)

    # Non-overlapping x-axis label and directional annotations
    ax_bar.set_xlabel(r"Cluster median $\Delta E$ (Single $-$ Assembly, REU)", fontsize=7.2, labelpad=2)
    ax_bar.text(
        0.00, -0.31, "← Fewer clashes",
        transform=ax_bar.transAxes, fontsize=6.2, fontweight="bold",
        color=PALETTE["rep"], ha="left", va="top",
    )
    ax_bar.text(
        1.00, -0.31, "Assembly packing gain →",
        transform=ax_bar.transAxes, fontsize=6.2, fontweight="bold",
        color=PALETTE["single_dark"], ha="right", va="top",
    )


def _draw_panel_b(
    fig: plt.Figure,
    gs_cell: gridspec.SubplotSpec,
    extra_stats: dict[str, Any],
    plot_tables_dir: Path,
    summary: dict[str, Any] | None = None,
) -> None:
    """Panel b: Geometric loosening (sc crossing 0.60 + dSASA_int & packstat)."""
    sub = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_cell, width_ratios=[1.00, 1.25], wspace=0.10
    )
    ax_sc = fig.add_subplot(sub[0])
    ax_cards = fig.add_subplot(sub[1])

    add_panel_label(ax_sc, "b", x=-0.22, y=1.045)
    ax_sc.text(
        0.0, 1.052,
        "Geometric packing preservation",
        transform=ax_sc.transAxes,
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["ink"],
        ha="left",
        va="bottom",
    )

    abs_stats = extra_stats.get("absolute", {})
    geom_cl = extra_stats.get("geometry_cluster", {})
    ener_cl = extra_stats.get("energy_cluster", {})

    sc_asm = float(abs_stats.get("sc_value", {}).get("assembly", 0.6628))
    sc_sng = float(abs_stats.get("sc_value", {}).get("single", 0.6035))
    sc_delta = float(geom_cl.get("sc_value", {}).get("median", -0.0539))
    sc_p = float(geom_cl.get("sc_value", {}).get("p", 2.72e-10))

    # Optional paired raw data from plot_geometry_paired.tsv
    paired_rows = _load_optional_tsv(plot_tables_dir / "plot_geometry_paired.tsv")
    sc_pairs: list[tuple[float, float]] = []
    if paired_rows:
        for r in paired_rows:
            if "sc_assembly" in r and "sc_single" in r:
                try:
                    sc_pairs.append((float(r["sc_assembly"]), float(r["sc_single"])))
                except ValueError:
                    pass

    # Reference bands & threshold
    ax_sc.axhspan(0.65, 0.75, color=PALETTE["soluble_light"], alpha=0.85, zorder=0)
    ax_sc.axhline(0.65, color=PALETTE["soluble"], linewidth=0.5, linestyle=":", alpha=0.65, zorder=1)
    ax_sc.axhline(0.75, color=PALETTE["soluble"], linewidth=0.5, linestyle=":", alpha=0.65, zorder=1)
    ax_sc.text(
        0.50, 0.734, "Natural interfaces\n(0.65–0.75)",
        fontsize=6.1, fontweight="bold", color=PALETTE["soluble_dark"],
        ha="center", va="top", zorder=2,
    )

    ax_sc.axhline(0.60, color=PALETTE["single"], linewidth=1.1, linestyle="--", zorder=2)
    # Place threshold label cleanly below the dashed line on the left (zero collision with slope)
    ax_sc.text(
        0.02, 0.594, r"Low $S_c$ (0.60)",
        fontsize=5.8, fontweight="bold", color=PALETTE["single_dark"],
        ha="left", va="top", zorder=3,
    )

    if sc_pairs:
        asm_arr = np.array([p[0] for p in sc_pairs])
        sng_arr = np.array([p[1] for p in sc_pairs])
        for a_v, s_v in sc_pairs[:120]:
            ax_sc.plot([0.16, 0.84], [a_v, s_v], color=PALETTE["neutral"], alpha=0.14, lw=0.45, zorder=2)
        for arr, x0, side, col in [(asm_arr, 0.16, -1, PALETTE["assembly"]), (sng_arr, 0.84, 1, PALETTE["single"])]:
            parts = ax_sc.violinplot([arr], positions=[x0], widths=0.22, showextrema=False)
            for body in parts["bodies"]:
                verts = body.get_paths()[0].vertices
                if side < 0:
                    verts[:, 0] = np.minimum(verts[:, 0], x0)
                else:
                    verts[:, 0] = np.maximum(verts[:, 0], x0)
                body.set_facecolor(col)
                body.set_edgecolor(col)
                body.set_alpha(0.28)
                body.set_zorder(2)
        x_a, x_s = 0.22, 0.78
    else:
        x_a, x_s = 0.24, 0.76

    # Paired slope line & markers
    ax_sc.plot(
        [x_a, x_s], [sc_asm, sc_sng],
        color=PALETTE["ink"], linewidth=1.6, zorder=4,
    )
    ax_sc.scatter(
        [x_a], [sc_asm], s=58, color=PALETTE["assembly"],
        edgecolor=PALETTE["white"], linewidth=1.1, zorder=5,
    )
    ax_sc.scatter(
        [x_s], [sc_sng], s=58, color=PALETTE["single"],
        edgecolor=PALETTE["white"], linewidth=1.1, zorder=5,
    )

    # Value callouts
    ax_sc.text(
        x_a, sc_asm + 0.011, f"{sc_asm:.3f}",
        ha="center", va="bottom", fontsize=7.3, fontweight="bold",
        color=PALETTE["assembly_dark"], zorder=6,
    )
    ax_sc.text(
        x_s, sc_sng - 0.012, f"{sc_sng:.3f}",
        ha="center", va="top", fontsize=7.3, fontweight="bold",
        color=PALETTE["single_dark"], zorder=6,
    )

    # Paired delta pill cleanly centered at bottom
    draw_badge(
        ax_sc, 0.50, 0.075,
        f"$\\Delta S_c$ = {_fmt_signed(sc_delta, 3)} (cl. med.)\n{format_p(sc_p)}",
        fc=PALETTE["white"], ec=PALETTE["neutral"], tc=PALETTE["ink"],
        fontsize=5.9, pad=0.25, use_axes_coords=True,
    )

    ax_sc.set_xlim(-0.02, 1.02)
    ax_sc.set_ylim(0.520, 0.765)
    ax_sc.set_xticks([x_a, x_s])
    ax_sc.set_xticklabels(["Assembly", "Single"], fontsize=7.2, fontweight="bold")
    ax_sc.set_yticks([0.55, 0.60, 0.65, 0.70, 0.75])
    ax_sc.set_ylabel(r"Shape complementarity ($S_c$)", fontsize=7.4, labelpad=3)
    despine(ax_sc)

    # --- Right side: Two compact geometric metric cards ---
    ax_cards.set_xlim(0, 1)
    ax_cards.set_ylim(0, 1)
    ax_cards.axis("off")

    dsasa_asm = float(abs_stats.get("dSASA", {}).get("assembly", 1947.85))
    dsasa_sng = float(abs_stats.get("dSASA", {}).get("single", 1703.9))
    dsasa_p = float(ener_cl.get("dSASA_int", {}).get("p", 4.46e-7))
    dsasa_cl = float(ener_cl.get("dSASA_int", {}).get("median", -123.75))
    dsasa_pair = float((summary or {}).get("decomposition", {}).get("dSASA_int", {}).get("median_paired_diff", -133.0))
    dsasa_ncl = int(ener_cl.get("dSASA_int", {}).get("n_clusters", 75))

    pack_asm = float(abs_stats.get("packstat", {}).get("assembly", 0.5949))
    pack_sng = float(abs_stats.get("packstat", {}).get("single", 0.5826))
    pack_delta = float(geom_cl.get("packstat", {}).get("median", -0.0126))
    pack_p = float(geom_cl.get("packstat", {}).get("p", 4.49e-3))

    card_specs = [
        {
            "y0": 0.53, "h": 0.45,
            "title": "Buried area",
            "delta": f"{dsasa_pair:+.1f} Å²".replace("-", "−"),
            "asm_lbl": f"Assembly  {dsasa_asm:,.0f} Å²",
            "sng_lbl": f"Single  {dsasa_sng:,.0f} Å²",
            "asm_frac": 0.88,
            "sng_frac": 0.88 * (dsasa_sng / dsasa_asm),
            "delta_sub": "(pair med.)",
            "p_str": (
                rf"$\Delta\mathrm{{dSASA}}_{{\mathrm{{int}}}}$; cl. med. {dsasa_cl:+.1f} Å²".replace("-", "−")
                + "\n"
                + f"{format_p(dsasa_p)} ({dsasa_ncl} cl.)"
            ),
        },
        {
            "y0": 0.02, "h": 0.45,
            "title": r"Packing ($\Delta\mathrm{packstat}$)",
            "delta": _fmt_signed(pack_delta, 3),
            "asm_lbl": f"Assembly  {pack_asm:.3f}",
            "sng_lbl": f"Single  {pack_sng:.3f}",
            "asm_frac": 0.84,
            "sng_frac": 0.84 * (pack_sng / pack_asm),
            "p_str": f"{format_p(pack_p, include_p=True)} ({int(geom_cl.get('packstat', {}).get('n_clusters', 75))} cl.)",
        },
    ]

    for spec in card_specs:
        y0, h = spec["y0"], spec["h"]
        card = mpatches.FancyBboxPatch(
            (0.01, y0), 0.98, h,
            boxstyle="round,pad=0.012,rounding_size=0.04",
            facecolor=PALETTE["neutral_light"],
            edgecolor=PALETTE["grid"],
            linewidth=0.9,
            transform=ax_cards.transAxes,
        )
        ax_cards.add_patch(card)

        ax_cards.text(
            0.07, y0 + h - 0.072, spec["title"],
            transform=ax_cards.transAxes,
            fontsize=5.9, fontweight="bold", color=PALETTE["ink"],
            ha="left", va="center",
        )
        ax_cards.text(
            0.065, y0 + h - 0.168, spec["delta"],
            transform=ax_cards.transAxes,
            fontsize=8.0, fontweight="bold", color=PALETTE["single_dark"],
            ha="left", va="center",
        )
        if spec.get("delta_sub"):
            ax_cards.text(
                0.94, y0 + h - 0.168, spec["delta_sub"],
                transform=ax_cards.transAxes,
                fontsize=5.2, color=PALETTE["muted"], ha="right", va="center",
            )

        # Mini horizontal bars
        bar_x0 = 0.07
        bar_wmax = 0.78
        y_bar1 = y0 + 0.192
        ax_cards.add_patch(
            mpatches.FancyBboxPatch(
                (bar_x0, y_bar1), bar_wmax * spec["asm_frac"], 0.054,
                boxstyle="round,pad=0.0,rounding_size=0.012",
                facecolor=PALETTE["assembly"], edgecolor="none",
                transform=ax_cards.transAxes,
            )
        )
        ax_cards.text(
            bar_x0 + 0.025, y_bar1 + 0.027, spec["asm_lbl"],
            transform=ax_cards.transAxes,
            fontsize=5.1, fontweight="bold", color=PALETTE["white"],
            ha="left", va="center",
        )

        y_bar2 = y0 + 0.122
        ax_cards.add_patch(
            mpatches.FancyBboxPatch(
                (bar_x0, y_bar2), bar_wmax * spec["sng_frac"], 0.054,
                boxstyle="round,pad=0.0,rounding_size=0.012",
                facecolor=PALETTE["single"], edgecolor="none",
                transform=ax_cards.transAxes,
            )
        )
        ax_cards.text(
            bar_x0 + 0.025, y_bar2 + 0.027, spec["sng_lbl"],
            transform=ax_cards.transAxes,
            fontsize=5.1, fontweight="bold", color=PALETTE["white"],
            ha="left", va="center",
        )

        ax_cards.text(
            0.07, y0 + 0.052, spec["p_str"],
            transform=ax_cards.transAxes,
            fontsize=5.0, color=PALETTE["muted"],
            ha="left", va="center", linespacing=1.10,
        )


def _draw_panel_c(
    fig: plt.Figure,
    gs_cell: gridspec.SubplotSpec,
    stats: dict[str, Any],
) -> None:
    """Panel c: polarity shift across four compartments with cluster bootstrap CIs."""
    ax = fig.add_subplot(gs_cell)
    add_panel_label(ax, "c", x=-0.16, y=1.055)
    ax.text(
        0.0, 1.065,
        "Charged-to-hydrophobic shift by compartment",
        transform=ax.transAxes,
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["ink"],
        ha="left",
        va="bottom",
    )

    comps = [
        ("interface_core", "Interface\ncore"),
        ("interface_rim", "Interface\nrim"),
        ("interior", "Monomer\ncore"),
        ("surface", "Exterior\nsurface"),
    ]
    xs = np.arange(len(comps), dtype=float)
    bar_w, gap = 0.34, 0.05

    # Quaternary interface on the left, non-interface controls on the right
    ax.axvspan(1.5, 3.55, color=PALETTE["neutral_light"], zorder=0)
    ax.axvline(1.5, color=PALETTE["muted"], linestyle="--", linewidth=0.8, zorder=1)
    ax.axhline(0.0, color=PALETTE["ink"], linewidth=0.8, zorder=2)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.55, color=PALETTE["grid"], zorder=0)
    ax.set_axisbelow(True)

    model_specs = [
        ("proteinmpnn", PALETTE["assembly"], "ProteinMPNN", PALETTE["assembly_dark"]),
        ("solublempnn", PALETTE["soluble"], "SolubleMPNN", PALETTE["soluble_dark"]),
    ]
    for i, (key, _lab) in enumerate(comps):
        for j, (mkey, col, mlabel, dcol) in enumerate(model_specs):
            rec = stats["models"][mkey][key]
            med = float(rec["median"])
            lo, hi = (float(v) for v in rec["bootstrap_ci95"])
            x = xs[i] + (j - 0.5) * (bar_w + gap)
            ax.bar(
                x, med, width=bar_w, color=col,
                edgecolor=PALETTE["ink"], linewidth=0.55, zorder=3,
                label=mlabel if i == 0 else None,
            )
            ax.errorbar(
                x, med,
                yerr=[[max(med - lo, 0.0)], [max(hi - med, 0.0)]],
                fmt="none", ecolor=PALETTE["ink"], elinewidth=0.8,
                capsize=2.2, capthick=0.8, zorder=4,
            )

    # Median labels sit inside the two interface-core bars (clear of whiskers)
    for j, (mkey, _col, _mlabel, _dcol) in enumerate(model_specs):
        med = float(stats["models"][mkey]["interface_core"]["median"])
        x = xs[0] + (j - 0.5) * (bar_w + gap)
        ax.text(
            x, med * 0.5, _fmt_signed(med, 2),
            ha="center", va="center", fontsize=4.8, fontweight="bold",
            color=PALETTE["white"], zorder=5,
        )

    # Bracket: SolubleMPNN minus ProteinMPNN at the interface core
    bx1 = xs[0] - (bar_w + gap) / 2 - bar_w / 2
    bx2 = xs[0] + (bar_w + gap) / 2 + bar_w / 2
    by = -1.06
    ax.plot([bx1, bx1, bx2, bx2], [by + 0.03, by, by, by + 0.03],
            color=PALETTE["ink"], lw=0.8, clip_on=False, zorder=3)
    core = stats["dd_polarity"]["interface_core"]
    ax.text(
        xs[0], by - 0.035,
        r"$\Delta\Delta r = " + _fmt_signed(core["median"], 3) + "$" + "\n"
        + r"($p = " + _fmt_p_sci(core["wilcoxon_p"]) + ")$",
        ha="center", va="top", fontsize=5.7, fontweight="bold",
        color=PALETTE["soluble_dark"], linespacing=1.05,
    )

    rim = stats["dd_polarity"]["interface_rim"]
    ax.text(
        xs[1] - 0.04, -0.155,
        r"$\Delta\Delta r = " + _fmt_signed(rim["median"], 3) + "$" + "\n"
        + r"($p = " + _fmt_p_sci(rim["wilcoxon_p"]) + ")$",
        ha="center", va="top", fontsize=5.2,
        color=PALETTE["soluble_dark"], linespacing=1.05,
    )

    draw_badge(
        ax, 2.52, -0.58,
        "Non-interface controls:\n"
        r"$\Delta\Delta r \approx 0$ ($p = 0.13, 0.16$, n.s.)" "\n"
        "Exterior solubilization preserved",
        fc=PALETTE["soluble_light"], ec=PALETTE["soluble"], tc=PALETTE["soluble_dark"],
        fontsize=5.4, pad=0.22, use_axes_coords=False,
    )

    ax.set_xticks(xs)
    ax.set_xticklabels([lab for _k, lab in comps], fontsize=6.7, fontweight="bold")
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(-1.30, 0.33)
    ax.set_yticks([-1.2, -1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2])
    ax.set_ylabel(r"$\Delta\ln[P(\mathrm{charged})/P(\mathrm{hydrophobic})]$", fontsize=6.1, labelpad=2)
    ax.legend(
        loc="lower right", bbox_to_anchor=(0.99, 0.03),
        ncol=1, fontsize=5.9, handlelength=0.95, handletextpad=0.32,
    )
    despine(ax)


def _draw_panel_d(
    fig: plt.Figure,
    gs_cell: gridspec.SubplotSpec,
    assets_dir: Path,
    decomp: dict[str, Any] | None = None,
    sc_asm: float = 0.6628,
    core_shift: float = -0.77,
    fa_rep_val: float = -2.10,
    fa_atr_val: float = 10.40,
) -> None:
    """Panel d: Atomic mechanism illustration with precision vector labels."""
    ax = fig.add_subplot(gs_cell)
    add_panel_label(ax, "d", x=-0.05, y=1.055)
    ax.text(
        0.025, 1.065,
        "Atomic mechanism: packing & selectivity",
        transform=ax.transAxes,
        fontsize=7.5,
        fontweight="bold",
        color=PALETTE["ink"],
        ha="left",
        va="bottom",
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    img_path = assets_dir / "fig3d_decoupling_atomic_raw.jpg"
    im = Image.open(img_path).convert("RGB")
    arr = np.asarray(im)
    H, _W, _ = arr.shape
    arr_crop = arr[int(H * 0.04):int(H * 0.97), :, :]

    ax.imshow(
        arr_crop,
        extent=[0.00, 1.00, 0.165, 0.855],
        aspect="auto",
        interpolation="lanczos",
        zorder=1,
    )

    ax.plot(
        [0.50, 0.50], [0.18, 0.85],
        color=PALETTE["grid"], linestyle="--", linewidth=0.85, zorder=2,
    )

    # Shifted outward slightly from central divider (x=0.50) to guarantee clear margin
    x_left, x_right = 0.242, 0.758

    draw_badge(
        ax, x_left, 0.935,
        "Single-chain (SolubleMPNN)\nMonomer-only input\n(partner omitted)",
        fc=PALETTE["single_light"],
        ec=PALETTE["single"],
        tc=PALETTE["single_dark"],
        fontsize=5.25,
        pad=0.20,
        use_axes_coords=True,
        zorder=5,
    )
    draw_badge(
        ax, x_right, 0.935,
        "Assembly (SolubleMPNN)\nCompartment-selective",
        fc=PALETTE["soluble_light"],
        ec=PALETTE["soluble"],
        tc=PALETTE["soluble_dark"],
        fontsize=5.25,
        pad=0.20,
        use_axes_coords=True,
        zorder=5,
    )

    draw_badge(
        ax, x_left, 0.068,
        "Polar/charged core →\nInterface underpacking\n"
        f"(fa_rep {fa_rep_val:+.2f}, fa_atr {fa_atr_val:+.2f})".replace("-", "−"),
        fc=PALETTE["single_light"],
        ec=PALETTE["single"],
        tc=PALETTE["single_dark"],
        fontsize=5.15,
        pad=0.20,
        use_axes_coords=True,
        zorder=5,
    )
    draw_badge(
        ax, x_right, 0.068,
        f"Tight vdW packing\n($S_c$ = {sc_asm:.3f}, core {core_shift:+.2f})".replace("-", "−"),
        fc=PALETTE["soluble_light"],
        ec=PALETTE["soluble"],
        tc=PALETTE["soluble_dark"],
        fontsize=5.15,
        pad=0.20,
        use_axes_coords=True,
        zorder=5,
    )


def main() -> None:
    apply_journal_style()
    paths = resolve_paths(__file__)

    results_dir = paths["results_dir"]
    if not (results_dir / "extra_stats.json").is_file():
        for cand in [
            paths["kit_root"] / "results",
            Path.cwd() / "results",
        ]:
            if (cand / "extra_stats.json").is_file():
                results_dir = cand
                break
    plot_tables_dir = results_dir / "plot_tables"
    extra_stats_path = results_dir / "extra_stats.json"
    skempi_ci_path = results_dir / "skempi_ci.json"

    with extra_stats_path.open("r", encoding="utf-8") as fh:
        extra_stats = json.load(fh)
    with skempi_ci_path.open("r", encoding="utf-8") as fh:
        skempi_ci = json.load(fh)
    stats_path = results_dir / "stats_cluster_level.json"
    with stats_path.open("r", encoding="utf-8") as fh:
        cluster_stats = json.load(fh)

    fig = plt.figure(figsize=(FIG_WIDTH["double"], 5.85))
    outer = gridspec.GridSpec(
        2, 2,
        figure=fig,
        left=0.125, right=0.955,
        top=0.938, bottom=0.072,
        wspace=0.24, hspace=0.45,
        width_ratios=[1.02, 1.00],
        height_ratios=[1.02, 0.98],
    )

    _draw_panel_a(fig, outer[0, 0], extra_stats, plot_tables_dir,
                  decomp=_load_json(results_dir / "energy_binding_decomposition.json"),
                  summary=_load_json(results_dir / "energy_summary.json"))
    _draw_panel_b(fig, outer[0, 1], extra_stats, plot_tables_dir,
                  summary=_load_json(results_dir / "energy_summary.json"))
    _draw_panel_c(fig, outer[1, 0], cluster_stats)
    _draw_panel_d(
        fig, outer[1, 1], paths["assets_dir"],
        decomp=_load_json(results_dir / "energy_binding_decomposition.json"),
        sc_asm=float(extra_stats.get("absolute", {}).get("sc_value", {}).get("assembly", 0.6628)),
        core_shift=float(cluster_stats.get("models", {}).get("solublempnn", {})
                         .get("interface_core", {}).get("median", -0.77)),
        fa_rep_val=float(extra_stats.get("energy_cluster", {}).get("fa_rep", {}).get("median", -2.10)),
        fa_atr_val=float(extra_stats.get("energy_cluster", {}).get("fa_atr", {}).get("median", 10.40)),
    )

    save_figure(fig, paths["out_dir"] / "fig6_physical_mechanism")


if __name__ == "__main__":
    main()
