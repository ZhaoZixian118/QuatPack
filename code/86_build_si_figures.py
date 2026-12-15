#!/usr/bin/env python3
"""Build Supporting Information Figures S1-S3.

Generates double-column vector PDF + 600-DPI PNG previews in ``figures/``:
  - figS1_robustness_jsd.pdf/.png
  - figS2_thermodynamics_regression.pdf/.png
  - figS3_proteingym_stratified.pdf/.png (reads results/pg_bench_correlations.tsv)"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from plot_style import (
    FIG_WIDTH,
    PALETTE,
    add_panel_label,
    apply_journal_style,
    despine,
    draw_badge,
    resolve_paths,
    save_figure,
)


def find_results_dir(paths: dict[str, Path]) -> Path:
    """Resolve results/ directory containing pg_bench_correlations.tsv robustly."""
    env_dir = os.environ.get("QUATPACK_RESULTS_DIR", "").strip()
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir))
    kit_root = paths["kit_root"]
    candidates.extend([
        paths["results_dir"],
        kit_root / "results",
        Path.cwd() / "results",
    ])
    for cand in candidates:
        if (cand / "pg_bench_correlations.tsv").is_file():
            return cand.resolve()
    return paths["results_dir"].resolve()


# ---------------------------------------------------------------------------
# Figure S1: Sample construction funnel, 20-AA JSD, and sensitivity forest
# ---------------------------------------------------------------------------
def build_figS1(out_dir: Path) -> None:
    fig = plt.figure(figsize=(FIG_WIDTH["double"], 5.15))
    gs_top = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.08, 1.0], wspace=0.34,
        left=0.175, right=0.975, top=0.925, bottom=0.585,
    )
    gs_bot = gridspec.GridSpec(
        1, 1, figure=fig,
        left=0.320, right=0.975, top=0.455, bottom=0.105,
    )

    # --- Panel a: Sample construction funnel (Note S1) ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    stages = [
        "FireProtDB 2.0\n(with EC number)",
        "Homo-oligomeric\n(82 clusters)",
        "Rep. ≤4,000 aa\n(80 clusters)",
        "Interface core\n(79 clusters)",
    ]
    counts = [614, 103, 100, 98]
    bar_colors = [
        PALETTE["neutral"],
        PALETTE["homo"],
        PALETTE["assembly"],
        PALETTE["soluble"],
    ]
    y_pos = np.arange(len(stages))[::-1]

    bars = ax_a.barh(
        y_pos, counts, height=0.56,
        color=bar_colors, edgecolor=PALETTE["ink"], linewidth=0.6, zorder=3,
    )
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(stages, fontsize=6.9)
    ax_a.set_xlim(0, 790)
    ax_a.set_xlabel(r"Enzymes retained ($n$)", fontsize=7.6)
    ax_a.set_title("Sample construction funnel", loc="left", fontsize=8.3, pad=7)
    ax_a.xaxis.grid(True, linestyle="--", alpha=0.55, zorder=0)
    despine(ax_a)

    right_labels = [
        "614",
        "103  (≥10 mut → 258 → SIFTS 213)",
        "100  (765 assemblies)",
        "98 / 79 cl.",
    ]
    for rect, val, lbl in zip(bars, counts, right_labels):
        y_mid = rect.get_y() + rect.get_height() / 2.0
        ax_a.text(
            val + 14, y_mid, lbl,
            va="center", ha="left",
            fontsize=6.4 if val == 103 else 7.0,
            fontweight="bold" if val in (614, 98) else "normal",
            color=PALETTE["ink"],
        )

    fig.text(0.032, 0.948, "a", fontsize=10.5, fontweight="bold",
             ha="left", va="top", color=PALETTE["ink"])

    # --- Panel b: 20-AA Jensen-Shannon divergence (log scale, Note S2) ---
    ax_b = fig.add_subplot(gs_top[0, 1])
    compartments = [
        "Interface\ncore",
        "Interface\nrim",
        "Surface",
        "Monomer\ncore",
    ]
    jsd_vals = [0.228, 0.095, 0.00022, 0.00008]
    jsd_colors = [
        PALETTE["single"],
        PALETTE["af3"],
        PALETTE["neutral"],
        "#B8C2CC",
    ]
    x_pos = np.arange(len(compartments))

    ax_b.bar(
        x_pos, jsd_vals, width=0.56,
        color=jsd_colors, edgecolor=PALETTE["ink"], linewidth=0.6, zorder=3,
    )
    ax_b.set_yscale("log")
    ax_b.set_ylim(2.5e-5, 2.5)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(compartments, fontsize=6.9)
    ax_b.set_ylabel("Median 20-AA JSD (bits)", fontsize=7.6)
    ax_b.set_title("Full-distribution divergence\n(ProteinMPNN scoring)", loc="center", fontsize=7.5, pad=5)
    ax_b.yaxis.grid(True, which="major", linestyle="--", alpha=0.55, zorder=0)
    despine(ax_b)

    val_strs = ["0.228", "0.095", "0.00022", "0.00008"]
    for xi, v, s in zip(x_pos, jsd_vals, val_strs):
        ax_b.text(
            xi, v * 1.42, s,
            ha="center", va="bottom",
            fontsize=6.6,
            fontweight="bold" if xi == 0 else "normal",
            color=PALETTE["single_dark"] if xi == 0 else PALETTE["ink"],
        )

    # Curved arrow & "~1,000x drop" callout between Interface core (x=0) and Surface (x=2)
    ax_b.annotate(
        "",
        xy=(2.00, 0.00115),
        xytext=(0.36, 0.78),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.22",
            connectionstyle="arc3,rad=-0.42",
            color=PALETTE["single_dark"],
            lw=1.0,
        ),
        zorder=5,
    )
    draw_badge(
        ax_b, 2.02, 0.96, "~1,000× drop",
        fc=PALETTE["single_light"], ec=PALETTE["single"], tc=PALETTE["single_dark"],
        fontsize=6.8, pad=0.24, use_axes_coords=False,
    )
    # Place sample-size note in upper-right open whitespace (zero bar collision)
    ax_b.text(
        0.98, 0.64, "715–735 structures\n79–80 clusters",
        transform=ax_b.transAxes, ha="right", va="top",
        fontsize=6.1, color=PALETTE["muted"],
    )
    add_panel_label(ax_b, "b", x=-0.22, y=1.06)

    # --- Panel c: Sensitivity forest plot (Note S3, ProteinMPNN vs SolubleMPNN) ---
    ax_c = fig.add_subplot(gs_bot[0, 0])

    rows = [
        ("Full panel (79 clusters)",                  -0.629, -0.771, "cluster"),
        ("Excl. kinases, EC 2.7.* (66 clusters)",     -0.641, -0.797, "cluster"),
        ("Excl. phosphatases, EC 3.1.3.* (75 cl.)",   -0.629, -0.755, "cluster"),
        ("Excl. kinases & phosphatases (62 cl.)",     -0.641, -0.763, "cluster"),
        ("All assemblies (98 enzymes)",               -0.641, -0.753, "enzyme"),
        ("Residue coverage ≥95% (enzyme level)",      -0.660, -0.753, "enzyme"),
        ("Author-defined assemblies (enzyme level)",  -0.641, -0.763, "enzyme"),
    ]
    y_coords = [6.4, 5.4, 4.4, 3.4, 2.0, 1.0, 0.0]

    ax_c.axhspan(2.9, 6.95, color=PALETTE["assembly_light"], alpha=0.45, zorder=0)
    ax_c.axhspan(-0.55, 2.5, color=PALETTE["neutral_light"], alpha=0.65, zorder=0)
    ax_c.axhline(2.70, color=PALETTE["neutral"], linestyle=":", linewidth=0.8, zorder=1)

    ax_c.axvline(0.0, color=PALETTE["ink"], linestyle="--", linewidth=0.8, alpha=0.65, zorder=1)
    ax_c.axvline(-0.629, color=PALETTE["assembly"], linestyle=":", linewidth=0.9, alpha=0.65, zorder=1)
    ax_c.axvline(-0.771, color=PALETTE["soluble"], linestyle=":", linewidth=0.9, alpha=0.65, zorder=1)

    for y, (lbl, p_val, s_val, _) in zip(y_coords, rows):
        ax_c.plot([s_val, p_val], [y, y], color=PALETTE["neutral"], linewidth=1.6, zorder=2)
        ax_c.scatter(
            p_val, y, s=36, marker="o",
            color=PALETTE["assembly"], edgecolor=PALETTE["white"], linewidth=0.6, zorder=4,
        )
        ax_c.scatter(
            s_val, y, s=36, marker="s",
            color=PALETTE["soluble"], edgecolor=PALETTE["white"], linewidth=0.6, zorder=4,
        )
        ax_c.text(
            s_val - 0.018, y, f"{s_val:+.3f}".replace("-", "\u2212"),
            ha="right", va="center", fontsize=6.4, color=PALETTE["soluble_dark"],
            bbox=dict(boxstyle="square,pad=0.08", facecolor=PALETTE["white"], edgecolor="none", alpha=0.9),
        )
        ax_c.text(
            p_val + 0.018, y, f"{p_val:+.3f}".replace("-", "\u2212"),
            ha="left", va="center", fontsize=6.4, color=PALETTE["assembly_dark"],
            bbox=dict(boxstyle="square,pad=0.08", facecolor=PALETTE["white"], edgecolor="none", alpha=0.9),
        )

    ax_c.set_yticks(y_coords)
    ax_c.set_yticklabels([r[0] for r in rows], fontsize=6.7)
    ax_c.set_xlim(-0.96, 0.06)
    ax_c.set_ylim(-0.65, 7.15)
    ax_c.set_xlabel(r"Interface-core $\Delta\ln(\mathrm{Chg/Hyd})$ (assembly $-$ single)", fontsize=7.4)
    ax_c.set_title("Sensitivity analysis across filtering & enzyme-family exclusions", loc="left", fontsize=8.3, pad=7)
    ax_c.xaxis.grid(True, linestyle="--", alpha=0.45, zorder=0)
    despine(ax_c)

    ax_c.text(
        -0.02, 6.72, "Cluster level",
        ha="right", va="top", fontsize=6.5, fontweight="bold", color=PALETTE["assembly_dark"],
    )
    ax_c.text(
        -0.02, 2.30, "Enzyme level",
        ha="right", va="top", fontsize=6.5, fontweight="bold", color=PALETTE["muted"],
    )

    draw_badge(
        ax_c, -0.25, 4.45,
        "ProteinMPNN LOO max shift:\n≤0.008 (1.3%, cluster)\n≤0.006 (0.9%, enzyme)",
        fc=PALETTE["white"], ec=PALETTE["assembly"], tc=PALETTE["ink"],
        fontsize=6.4, weight="normal", pad=0.32, use_axes_coords=False,
    )

    h_p = mlines.Line2D([], [], color=PALETTE["assembly"], marker="o", linestyle="None", markersize=5.5, label="ProteinMPNN")
    h_s = mlines.Line2D([], [], color=PALETTE["soluble"], marker="s", linestyle="None", markersize=5.5, label="SolubleMPNN")
    ax_c.legend(handles=[h_s, h_p], loc="lower right", bbox_to_anchor=(0.98, 0.04), ncol=2, fontsize=7.0)

    fig.text(0.032, 0.478, "c", fontsize=10.5, fontweight="bold",
             ha="left", va="top", color=PALETTE["ink"])

    save_figure(fig, out_dir / "figS1_robustness_jsd", exact_bbox=True)


# ---------------------------------------------------------------------------
# Figure S2: Mutation-matched subsets & joint linear regression (Note S5)
# ---------------------------------------------------------------------------
def build_figS2(results_dir: Path, out_dir: Path) -> None:
    fig = plt.figure(figsize=(FIG_WIDTH["double"], 3.35))
    gs = gridspec.GridSpec(
        1, 2, width_ratios=[1.02, 1.08], wspace=0.52,
        left=0.145, right=0.980, top=0.880, bottom=0.175,
    )
    reg = json.loads((results_dir / "energy_summary.json").read_text())
    se = reg["regression"]["se_cluster_robust"]      # const, core charge, n_mut, dSASA (per A^2)

    # --- Panel a: Mutation-count matched subsets (Note S5) ---
    ax_a = fig.add_subplot(gs[0, 0])
    # Values read from energy_summary.json (all QC pairs plus matched subsets)
    from plot_style import format_p as _fp
    mt = reg["matched"]
    _sub = [("0.2", "±20%"), ("0.1", "±10%"), ("0.05", "±5%")]
    subsets = [f"All QC pairs\n(n = {reg['pairs']})"] + [
        f"Matched {lbl}\n(n = {mt[k]['n']})" for k, lbl in _sub]
    medians = [reg["paired_diff_median"]] + [mt[k]["median"] for k, _ in _sub]
    worse_str = [f"{reg['single_worse']}/{reg['pairs']} worse"] + [
        f"{mt[k]['worse']}/{mt[k]['n']} worse" for k, _ in _sub]
    p_strs = [_fp(reg["wilcoxon_p"], include_p=False)] + [
        _fp(mt[k]["p"], include_p=False) for k, _ in _sub]
    bar_cols = [PALETTE["single_dark"], PALETTE["single"], "#E27D78", "#EA9B97"]
    y_pos = np.arange(len(subsets))[::-1]

    bars = ax_a.barh(
        y_pos, medians, height=0.54,
        color=bar_cols, edgecolor=PALETTE["ink"], linewidth=0.6, zorder=3,
    )
    ax_a.axvline(medians[0], color=PALETTE["single_dark"], linestyle=":", linewidth=0.9, alpha=0.75, zorder=2)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(subsets, fontsize=6.9)
    ax_a.set_xlim(0, 29.0)
    ax_a.set_ylim(-0.65, 3.85)
    ax_a.set_xlabel("Median paired ΔΔG (single − assembly, REU)", fontsize=7.5)
    ax_a.set_title("Mutation-count matched subsets", loc="left", fontsize=8.3, pad=7)
    ax_a.xaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    despine(ax_a)

    for i, (rect, val, ws, ps) in enumerate(zip(bars, medians, worse_str, p_strs)):
        ym = rect.get_y() + rect.get_height() / 2.0
        val_txt = f"+{val:.2f}" if i == 0 else f"+{val:.1f}"
        ax_a.text(
            val + 0.55, ym + 0.11, f"{val_txt} REU",
            va="center", ha="left", fontsize=6.9, fontweight="bold", color=PALETTE["ink"],
        )
        ax_a.text(
            val + 0.55, ym - 0.16, rf"{ws}; $p$ = {ps}",
            va="center", ha="left", fontsize=5.7, color=PALETTE["muted"],
        )

    # Place badge cleanly in top header space above the top bar (zero collision)
    draw_badge(
        ax_a, 0.99, 0.98, "Effect survives mutation matching",
        fc=PALETTE["single_light"], ec=PALETTE["single"], tc=PALETTE["single_dark"],
        fontsize=6.0, ha="right", va="top", pad=0.22, use_axes_coords=True,
    )
    add_panel_label(ax_a, "a", x=-0.30, y=1.06)

    # --- Panel b: Joint linear regression effect forest plot (Note S5) ---
    ax_b = fig.add_subplot(gs[0, 1])

    terms = [
        "Intercept",
        "Core charge\n(+1 res.)",
        "Mutations\n(+1)",
        r"$\Delta\mathrm{dSASA}_{\mathrm{int}}$" + "\n(+100 Å²)",
    ]
    _coef = reg["regression"]["coef"]
    _p = reg["regression"]["p_cluster_robust"]
    effects = [_coef[0], _coef[1], _coef[2], _coef[3] * 100.0]
    def _sig_p(x):
        return _fp(x, include_p=True)
    annots = [
        f"{_coef[0]:+.2f} REU\n" + f"({_sig_p(_p[0])})",
        f"{_coef[1]:+.2f} REU/res\n" + f"({_sig_p(_p[1])})",
        f"{_coef[2]:+.2f} REU/mut\n" + f"({_sig_p(_p[2])})",
        f"{effects[3]:+.2f} REU / 100 Å²\n" + f"({_coef[3]:+.4f}/Å²; {_sig_p(_p[3])})",
    ]
    is_sig = [bool(x < 0.05) for x in _p]
    colors = [
        PALETTE["neutral"],
        PALETTE["single_dark"],
        PALETTE["single"],
        PALETTE["assembly"],
    ]
    # The intercept is a baseline offset, not a covariate; give it a diamond
    # so it is distinguishable without implying that its p value is ignored.
    markers = ["D", "o", "o", "o"]
    yb = np.arange(len(terms))[::-1]

    ax_b.axvline(0.0, color=PALETTE["ink"], linestyle="--", linewidth=0.85, zorder=2)

    for y, eff, col, sig, ann, mk in zip(yb, effects, colors, is_sig, annots, markers):
        term_i = list(yb).index(y)
        scale = 100.0 if term_i == 3 else 1.0        # dSASA plotted per 100 A^2
        half_ci = 1.96 * se[term_i] * scale
        ax_b.errorbar(
            eff, y, xerr=half_ci, fmt="none", ecolor=col,
            elinewidth=0.9, capsize=2.8, capthick=0.9, zorder=4,
        )
        ax_b.scatter(
            eff, y, s=50, marker=mk,
            facecolor=col if sig else PALETTE["white"],
            edgecolor=col if not sig else PALETTE["ink"],
            linewidth=1.2 if not sig else 0.7,
            zorder=4,
        )
        # Place positive-term labels to the right of the point; for ΔdSASA_int (-3.30),
        # place its label cleanly to the right of zero so it never collides with the left y-axis
        x_txt = max(eff + half_ci, 0.0) + 0.45
        ha = "left"
        ax_b.text(
            x_txt, y, ann,
            ha=ha, va="center", fontsize=6.2,
            fontweight="bold" if sig else "normal",
            color=PALETTE["ink"] if sig else PALETTE["muted"],
        )

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(terms, fontsize=6.8)
    ax_b.set_xlim(-5.2, 17.8)
    ax_b.set_ylim(-0.65, 3.85)
    ax_b.set_xlabel("Cluster-robust OLS effect on ΔΔG (REU)", fontsize=7.5)
    ax_b.set_title(f"Joint linear regression\n({reg['regression']['n']} pairs, {reg['regression']['n_clusters']} clusters)", loc="center", fontsize=7.6, pad=5)
    ax_b.xaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    despine(ax_b)

    draw_badge(
        ax_b, 0.02, 0.98, rf"Joint OLS: $R^2 = {reg['regression']['r2']:.2f}$",
        fc=PALETTE["assembly_light"], ec=PALETTE["assembly"], tc=PALETTE["assembly_dark"],
        fontsize=6.4, ha="left", va="top", pad=0.25, use_axes_coords=True,
    )
    add_panel_label(ax_b, "b", x=-0.30, y=1.06)

    save_figure(fig, out_dir / "figS2_thermodynamics_regression", exact_bbox=True)


# ---------------------------------------------------------------------------
# Figure S3: ProteinGym stratified benchmark (directly reads TSV)
# ---------------------------------------------------------------------------
def load_proteingym_tsv(tsv_path: Path) -> dict[str, dict[str, float]]:
    """Read results/pg_bench_correlations.tsv directly."""
    if not tsv_path.is_file():
        raise FileNotFoundError(
            f"Required ProteinGym table not found: {tsv_path}. "
            "Set QUATPACK_RESULTS_DIR if running outside the default tree."
        )
    data: dict[str, dict[str, float]] = {}
    with tsv_path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            dms_id = r["DMS_id"].strip()
            data[dms_id] = {
                "n_core": int(r["n_core"]),
                "sol_a": float(r["solublempnn_assembly_core_rho"]),
                "sol_s": float(r["solublempnn_single_core_rho"]),
                "pmp_a": float(r["proteinmpnn_assembly_core_rho"]),
                "pmp_s": float(r["proteinmpnn_single_core_rho"]),
                "esm_a": float(r["esmif_assembly_core_rho"]),
                "esm_s": float(r["esmif_single_core_rho"]),
            }
    return data


def build_figS3(results_dir: Path, out_dir: Path) -> None:
    pg = load_proteingym_tsv(results_dir / "pg_bench_correlations.tsv")

    top_group = [
        ("CCDB_ECOLI_Tripathi_2016",      "CCDB (Tripathi)",  "Obligate dimer"),
        ("CCDB_ECOLI_Adkar_2012",         "CCDB (Adkar)",     "Obligate dimer"),
        ("CASP3_HUMAN_Roychowdhury_2020", "CASP3",            "Obligate dimer"),
        ("AMIE_PSEAE_Wrenbeck_2017",      "AMIE",             "Homo-oligomer"),
        ("CASP7_HUMAN_Roychowdhury_2020", "CASP7",            "Obligate dimer"),
    ]
    bot_group = [
        ("GFP_AEQVI_Sarkisyan_2016",      "GFP",              "Monomeric"),
        ("MTHR_HUMAN_Weile_2021",         "MTHR",             "Allosteric mut."),
        ("I6TAH8_I68A0_Doud_2015",        "I6TAH8",           "R416A, interface-disrupting"),
        ("CBS_HUMAN_Sun_2020",            "CBS",              "Self-inhib. fil."),
        ("DYR_ECOLI_Thompson_2019",       "DYR (Thompson)",   "Monomeric DHFR"),
        ("DYR_ECOLI_Nguyen_2023",         "DYR (Nguyen)",     "Monomeric DHFR"),
        ("MET_HUMAN_Estevam_2023",        "MET",              "Crystal dimer"),
    ]

    y_bot = [6.0 - i for i in range(len(bot_group))]
    y_top = [12.4 - i for i in range(len(top_group))]
    all_entries = [(y, dms, lbl, ctx, "top") for y, (dms, lbl, ctx) in zip(y_top, top_group)] + [
        (y, dms, lbl, ctx, "bot") for y, (dms, lbl, ctx) in zip(y_bot, bot_group)
    ]

    fig = plt.figure(figsize=(FIG_WIDTH["double"], 5.05))
    gs = gridspec.GridSpec(
        1, 2, width_ratios=[1.22, 1.0], wspace=0.14,
        left=0.295, right=0.980, top=0.885, bottom=0.155,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)

    for ax in (ax_a, ax_b):
        ax.axhspan(7.85, 13.05, color=PALETTE["soluble_light"], alpha=0.55, zorder=0)
        ax.axhspan(-0.65, 6.65, color=PALETTE["single_light"], alpha=0.45, zorder=0)
        ax.axhline(7.25, color=PALETTE["muted"], linestyle="--", linewidth=0.8, alpha=0.75, zorder=1)
        ax.axvline(0.0, color=PALETTE["ink"], linestyle="--", linewidth=0.8, alpha=0.75, zorder=1)
        ax.xaxis.grid(True, linestyle=":", alpha=0.55, zorder=0)

    ax_a.text(
        -0.31, 13.18, "Physiological homo-oligomers (5 assays, 4 prot.)",
        ha="left", va="bottom", fontsize=6.0, fontweight="bold", color=PALETTE["soluble_dark"],
        bbox=dict(boxstyle="square,pad=0.06", facecolor=PALETTE["white"], edgecolor="none", alpha=0.88),
        zorder=5,
    )
    ax_a.text(
        -0.31, 6.76, "Monomeric / crystal / mismatched (7 assays, 6 prot.)",
        ha="left", va="bottom", fontsize=5.65, fontweight="bold", color=PALETTE["single_dark"],
        bbox=dict(boxstyle="square,pad=0.06", facecolor=PALETTE["white"], edgecolor="none", alpha=0.88),
        zorder=5,
    )

    for y, dms_id, short_lbl, ctx, grp in all_entries:
        rec = pg[dms_id]
        d_sol = rec["sol_a"] - rec["sol_s"]
        d_pmp = rec["pmp_a"] - rec["pmp_s"]
        d_esm = rec["esm_a"] - rec["esm_s"]
        d_mean = float(np.mean([d_sol, d_pmp, d_esm]))

        ax_a.barh(
            y, d_mean, height=0.54,
            color="#CBD5E1", edgecolor=PALETTE["neutral"], linewidth=0.5, alpha=0.75, zorder=2,
        )
        ax_a.scatter(
            d_sol, y + 0.10, s=34, marker="s",
            color=PALETTE["soluble"], edgecolor=PALETTE["white"], linewidth=0.5, zorder=5,
        )
        ax_a.scatter(
            d_pmp, y, s=34, marker="o",
            color=PALETTE["assembly"], edgecolor=PALETTE["white"], linewidth=0.5, zorder=4,
        )
        ax_a.scatter(
            d_esm, y - 0.10, s=36, marker="^",
            color=PALETTE["esmif"], edgecolor=PALETTE["white"], linewidth=0.5, zorder=4,
        )

        s_rho, a_rho = rec["sol_s"], rec["sol_a"]
        gain = a_rho >= s_rho
        seg_col = PALETTE["soluble"] if gain else PALETTE["single"]
        ax_b.plot([s_rho, a_rho], [y, y], color=seg_col, linewidth=1.7, zorder=3)
        if abs(a_rho - s_rho) >= 0.04:
            ax_b.annotate(
                "",
                xy=(a_rho, y),
                xytext=(s_rho, y),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.35,head_width=0.18",
                    color=seg_col, lw=1.2, shrinkA=3.5, shrinkB=4.2,
                ),
                zorder=4,
            )
        ax_b.scatter(
            s_rho, y, s=30, marker="o",
            facecolor=PALETTE["white"], edgecolor=PALETTE["single_dark"], linewidth=1.1, zorder=5,
        )
        ax_b.scatter(
            a_rho, y, s=34, marker="s",
            facecolor=PALETTE["soluble"], edgecolor=PALETTE["ink"], linewidth=0.55, zorder=6,
        )

    yticks = [e[0] for e in all_entries]
    ylabels = [f"{e[2]}  ({e[3]})" for e in all_entries]
    ax_a.set_yticks(yticks)
    ax_a.set_yticklabels(ylabels, fontsize=6.6)
    plt.setp(ax_b.get_yticklabels(), visible=False)
    ax_b.tick_params(axis="y", length=0)

    ax_a.set_xlim(-0.32, 0.44)
    ax_a.set_ylim(-0.85, 13.75)
    ax_a.set_xlabel(r"Interface-core $\Delta\rho$ ($\rho_{\mathrm{assembly}} - \rho_{\mathrm{single}}$)", fontsize=7.3)
    ax_a.set_title("Assembly context effect (3 models)", loc="left", fontsize=8.2, pad=14)
    despine(ax_a)

    ax_a.text(-0.02, 13.85, "← Single better", ha="right", va="bottom", fontsize=6.2, color=PALETTE["single_dark"])
    ax_a.text(0.02, 13.85, "Assembly better →", ha="left", va="bottom", fontsize=6.2, color=PALETTE["soluble_dark"])

    ax_b.set_xlim(-0.22, 0.64)
    ax_b.set_xlabel("SolubleMPNN interface-core Spearman ρ", fontsize=7.6)
    ax_b.set_title("SolubleMPNN $\\rho$: single $\\rightarrow$ assembly", loc="center", fontsize=7.6, pad=14)
    despine(ax_b, left=True)

    h_mean = mpatches.Patch(facecolor="#CBD5E1", edgecolor=PALETTE["neutral"], label="3-model mean")
    h_sol = mlines.Line2D([], [], color=PALETTE["soluble"], marker="s", linestyle="None", markersize=5.2, label="SolubleMPNN")
    h_pmp = mlines.Line2D([], [], color=PALETTE["assembly"], marker="o", linestyle="None", markersize=5.2, label="ProteinMPNN")
    h_esm = mlines.Line2D([], [], color=PALETTE["esmif"], marker="^", linestyle="None", markersize=5.4, label="ESM-IF1")
    ax_a.legend(
        handles=[h_mean, h_sol, h_pmp, h_esm],
        loc="lower right", bbox_to_anchor=(0.99, 0.01),
        ncol=1, fontsize=6.2, frameon=True, facecolor=PALETTE["white"], edgecolor=PALETTE["grid"],
        framealpha=0.92,
    )

    h_single = mlines.Line2D(
        [], [], marker="o", linestyle="None", markersize=5.2,
        markerfacecolor=PALETTE["white"], markeredgecolor=PALETTE["single_dark"], markeredgewidth=1.1,
        label="Single-chain",
    )
    h_assem = mlines.Line2D(
        [], [], marker="s", linestyle="None", markersize=5.2,
        markerfacecolor=PALETTE["soluble"], markeredgecolor=PALETTE["ink"], markeredgewidth=0.55,
        label="Assembly",
    )
    ax_b.legend(
        handles=[h_single, h_assem], loc="upper left",
        bbox_to_anchor=(0.0, 1.005), ncol=2,
        frameon=True, facecolor=PALETTE["white"], edgecolor="none", framealpha=0.90,
        fontsize=6.0, handletextpad=0.25, columnspacing=0.6,
    )

    add_panel_label(ax_a, "a", x=-0.42, y=1.06)
    add_panel_label(ax_b, "b", x=-0.12, y=1.06)

    fig.text(
        0.50, 0.022,
        "Overall unstratified Wilcoxon p = 0.79–0.91 "
        "(12 assays, 10 proteins, 3,545 interface-core mutations).",
        ha="center", va="bottom", fontsize=6.3, style="italic", color=PALETTE["muted"],
    )

    save_figure(fig, out_dir / "figS3_proteingym_stratified", exact_bbox=True)


def main() -> None:
    apply_journal_style()
    paths = resolve_paths(__file__)
    out_dir = paths["out_dir"]
    results_dir = find_results_dir(paths)

    print(f"[86_build_si_figures] results_dir = {results_dir}")
    print(f"[86_build_si_figures] out_dir     = {out_dir}")

    build_figS1(out_dir)
    build_figS2(results_dir, out_dir)
    build_figS3(results_dir, out_dir)


if __name__ == "__main__":
    main()
