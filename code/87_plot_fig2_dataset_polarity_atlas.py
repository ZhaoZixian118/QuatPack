#!/usr/bin/env python3
"""Build Figure 3: dataset and compartment polarity atlas.

Three panels (width 7.00 in, height 4.95 in):
  a) Dataset composition: 765 biological assemblies (103 homo-oligomeric
     enzymes, 82 clusters) across EC classes and oligomeric states.
  b) Solvent-accessibility burial phase diagram across 505,652 scored
     ProteinMPNN residues, colored by median polarity shift.
  c) Burial-depth dose-response for ProteinMPNN and SolubleMPNN with
     enzyme-level 95% bootstrap CIs.

Reads results/enzyme_homo_link.tsv and the per-residue tables
(interface_classification.tsv[.gz], polarity_per_residue.tsv[.gz])."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Path resolution
# ---------------------------------------------------------------------------
def locate_dirs() -> dict[str, Path]:
    """Resolve code, result tables, and output directories."""
    code_dir = Path(__file__).resolve().parent
    repo_root = code_dir.parent
    env_res = os.environ.get("QUATPACK_RESULTS_DIR", "").strip()
    env_residue = os.environ.get("QUATPACK_RESIDUE_DIR", "").strip()
    env_out = os.environ.get("QUATPACK_OUT_DIR", "").strip()

    results_dir = Path(env_res) if env_res else repo_root / "results"
    if not (results_dir / "enzyme_homo_link.tsv").is_file():
        raise FileNotFoundError("Could not locate results/. Set QUATPACK_RESULTS_DIR.")
    residue_dir = Path(env_residue) if env_residue else results_dir
    if not ((residue_dir / "polarity_per_residue.tsv").is_file() or (residue_dir / "polarity_per_residue.tsv.gz").is_file()):
        raise FileNotFoundError("Could not locate per-residue tables. Set QUATPACK_RESIDUE_DIR.")
    out_dir = Path(env_out) if env_out else repo_root / "figures_preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "code_dir": code_dir,
        "results_dir": results_dir,
        "residue_dir": residue_dir,
        "out_dir": out_dir,
    }


DIRS = locate_dirs()
if str(DIRS["code_dir"]) not in sys.path:
    sys.path.insert(0, str(DIRS["code_dir"]))

from plot_style import (  # noqa: E402
    FIG_WIDTH,
    PALETTE,
    add_panel_label,
    apply_journal_style,
    despine,
    draw_badge,
    save_figure,
)


# ---------------------------------------------------------------------------
# 2. Data loading and compartment medians
# ---------------------------------------------------------------------------
EC_NAMES = {
    "1": "EC 1 Oxidoreductases",
    "2": "EC 2 Transferases",
    "3": "EC 3 Hydrolases",
    "4": "EC 4 Lyases",
    "5": "EC 5 Isomerases",
    "6": "EC 6 Ligases",
}

OLIG_ORDER = ["Dimer (2)", "Tetramer (4)", "Higher (≥5)", "Trimer (3)"]


def classify_oligomer(n: int) -> str:
    if n == 2:
        return "Dimer (2)"
    if n == 3:
        return "Trimer (3)"
    if n == 4:
        return "Tetramer (4)"
    return "Higher (≥5)"


def load_all_data(results_dir: Path, residue_dir: Path) -> dict:
    """Load and join all tables needed for Panels a, b, and c."""
    ehl = pd.read_csv(results_dir / "enzyme_homo_link.tsv", sep="\t")
    excl = pd.read_csv(results_dir / "mpnn_excluded_assemblies.tsv", sep="\t")
    pps = pd.read_csv(results_dir / "protein_primary_structure.tsv", sep="\t")
    cluster_stats = json.loads((results_dir / "stats_cluster_level.json").read_text())

    excl_keys = set(zip(excl["pdb"], excl["assembly_id"]))
    ehl765 = ehl[
        ~ehl.apply(lambda r: (r["pdb"], r["assembly_id"]) in excl_keys, axis=1)
    ].copy()
    ehl765["ec1"] = ehl765["ec"].astype(str).str.split(".").str[0]
    ehl765["olig"] = ehl765["instance_count"].astype(int).apply(classify_oligomer)

    ec_map = ehl.groupby("protein_id")["ec"].first()
    pps = pps.copy()
    pps["ec1"] = pps["protein_id"].map(ec_map).astype(str).str.split(".").str[0]
    pps["olig"] = pps["n_copies"].astype(int).apply(classify_oligomer)

    ic_path = residue_dir / "interface_classification.tsv"
    if not ic_path.is_file():
        ic_path = residue_dir / "interface_classification.tsv.gz"
    ic = pd.read_csv(
        ic_path,
        sep="\t",
        usecols=[
            "pdb", "assembly_id", "uniprot", "auth_chain", "auth_seq", "icode",
            "rasa_alone", "rasa_assembly", "dasa_rel",
            "rasa_alone_med", "rasa_assembly_med", "dasa_rel_med",
            "compartment", "n_copies",
        ],
        low_memory=False,
    )
    pr_path = residue_dir / "polarity_per_residue.tsv"
    if not pr_path.is_file():
        pr_path = residue_dir / "polarity_per_residue.tsv.gz"
    pr = pd.read_csv(pr_path, sep="\t")

    ic_comp_counts = ic["compartment"].value_counts().to_dict()
    ic_total = int(len(ic))

    # Exact-chain-first merge, then symmetry-mate position-median fallback
    ic_no = ic[ic["icode"].isna()]
    ic_exact = ic_no.drop_duplicates(subset=["pdb", "assembly_id", "auth_chain", "auth_seq"])
    ic_pos = ic_no.groupby(["pdb", "assembly_id", "auth_seq"], as_index=False).agg(
        {
            "rasa_alone_med": "first",
            "rasa_assembly_med": "first",
            "dasa_rel_med": "first",
            "uniprot": "first",
            "n_copies": "first",
        }
    )

    merged = pr.merge(
        ic_exact[
            [
                "pdb", "assembly_id", "auth_chain", "auth_seq",
                "rasa_alone", "rasa_assembly", "dasa_rel", "uniprot", "n_copies",
            ]
        ],
        left_on=["pdb", "assembly_id", "chain", "resnum"],
        right_on=["pdb", "assembly_id", "auth_chain", "auth_seq"],
        how="left",
    )
    miss = merged["rasa_assembly"].isna()
    if miss.any():
        fb = merged.loc[miss, ["pdb", "assembly_id", "resnum"]].merge(
            ic_pos,
            left_on=["pdb", "assembly_id", "resnum"],
            right_on=["pdb", "assembly_id", "auth_seq"],
            how="left",
        )
        merged.loc[miss, "rasa_alone"] = fb["rasa_alone_med"].values
        merged.loc[miss, "rasa_assembly"] = fb["rasa_assembly_med"].values
        merged.loc[miss, "dasa_rel"] = fb["dasa_rel_med"].values
        merged.loc[miss, "uniprot"] = fb["uniprot"].values
        merged.loc[miss, "n_copies"] = fb["n_copies"].values

    merged = merged.dropna(subset=["delta", "rasa_assembly", "dasa_rel"]).copy()

    # Enzyme-level burial-depth dose-response with 95% bootstrap CI (2,000 resamples)
    bins = [-0.01, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 2.0]
    bin_labels = ["0–.05", ".05–.15", ".15–.25", ".25–.35", ".35–.45", ".45–.55", ".55–.65", "≥.65"]
    bin_centers = np.array([0.025, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.72])
    merged["drasa_bin"] = pd.cut(merged["dasa_rel"], bins=bins, labels=bin_labels)

    rng = np.random.default_rng(42)
    dose_stats = {}
    for mod in ["proteinmpnn", "solublempnn"]:
        sub = merged[merged["model"] == mod]
        enz_med = sub.groupby(["uniprot", "drasa_bin"], observed=True)["delta"].median().reset_index()
        rows = []
        for idx, b in enumerate(bin_labels):
            vals = enz_med.loc[enz_med["drasa_bin"] == b, "delta"].dropna().values
            n_res = int((sub["drasa_bin"] == b).sum())
            boots = rng.choice(vals, size=(2000, len(vals)), replace=True).mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append(
                {
                    "bin": b,
                    "x": float(bin_centers[idx]),
                    "n_enz": int(len(vals)),
                    "n_res": n_res,
                    "mean": float(vals.mean()),
                    "ci_lo": float(lo),
                    "ci_hi": float(hi),
                }
            )
        dose_stats[mod] = pd.DataFrame(rows)

    return {
        "ehl765": ehl765,
        "pps": pps,
        "n_clusters": int(cluster_stats["n_clusters_total"]),
        "ic_comp_counts": ic_comp_counts,
        "ic_total": ic_total,
        "pr_total": int(len(pr)),
        "merged": merged,
        "dose_stats": dose_stats,
    }


# ---------------------------------------------------------------------------
# 3. Plotting routine (7.00 x 4.95 in)
# ---------------------------------------------------------------------------
def build_figure(data: dict, out_stem: Path) -> dict:
    apply_journal_style()

    fig = plt.figure(figsize=(FIG_WIDTH["double"], 4.95))

    # Outer 2-column layout: Left = stacked Panels a & c; Right = Hero Panel b
    outer = gridspec.GridSpec(
        1, 2,
        figure=fig,
        width_ratios=[1.00, 1.15],
        left=0.168, right=0.978, top=0.920, bottom=0.115,
        wspace=0.33,
    )

    left_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1,
        subplot_spec=outer[0],
        height_ratios=[1.02, 1.00],
        hspace=0.44,
    )

    # Right hero block: top marginal + main 2D phase diagram + right marginal + bottom colorbar
    right_gs = gridspec.GridSpecFromSubplotSpec(
        3, 2,
        subplot_spec=outer[1],
        width_ratios=[1.0, 0.15],
        height_ratios=[0.16, 1.0, 0.14],
        wspace=0.04,
        hspace=0.055,
    )

    ax_a = fig.add_subplot(left_gs[0])
    ax_c = fig.add_subplot(left_gs[1])

    ax_b_top = fig.add_subplot(right_gs[0, 0])
    ax_b = fig.add_subplot(right_gs[1, 0])
    ax_b_right = fig.add_subplot(right_gs[1, 1])
    ax_cbar = fig.add_subplot(right_gs[2, 0])

    # =========================================================================
    # PANEL a: Dataset Landscape (765 Assemblies / 103 Enzymes across EC 1–6)
    # =========================================================================
    ehl765 = data["ehl765"]
    pps = data["pps"]

    ct_asm = pd.crosstab(ehl765["ec1"], ehl765["olig"]).reindex(columns=OLIG_ORDER, fill_value=0)
    ct_asm["total"] = ct_asm.sum(axis=1)
    ct_asm = ct_asm.sort_values("total", ascending=True)  # largest at top

    enz_by_ec = pps["ec1"].value_counts().to_dict()

    olig_colors = {
        "Dimer (2)": PALETTE["assembly"],
        "Tetramer (4)": PALETTE["soluble"],
        "Higher (≥5)": PALETTE["af3"],
        "Trimer (3)": PALETTE["esmif"],
    }

    y_pos = np.arange(len(ct_asm))
    left_acc = np.zeros(len(ct_asm), dtype=float)
    for olig in OLIG_ORDER:
        vals = ct_asm[olig].values.astype(float)
        ax_a.barh(
            y_pos, vals, left=left_acc, height=0.64,
            color=olig_colors[olig], edgecolor="white", linewidth=0.55,
            label=olig, zorder=3,
        )
        left_acc += vals

    # Direct right-hand value labels: assemblies (enzymes)
    for i, ec1 in enumerate(ct_asm.index):
        tot_a = int(ct_asm.loc[ec1, "total"])
        n_e = int(enz_by_ec.get(ec1, 0))
        ax_a.text(
            tot_a + 7, i, f"{tot_a} ({n_e})",
            va="center", ha="left", fontsize=6.6, color=PALETTE["ink"], fontweight="bold",
        )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([EC_NAMES[e] for e in ct_asm.index], fontsize=6.7)
    ax_a.set_xlim(0, 505)
    ax_a.set_xlabel("Biological assemblies (enzymes in parentheses)", fontsize=7.4)
    ax_a.set_title(
        f"Dataset: {len(ehl765)} assemblies, {len(pps)} enzymes",
        loc="left", fontsize=7.8, pad=7,
    )
    ax_a.grid(axis="x", linestyle=":", alpha=0.65, zorder=0)
    despine(ax_a)

    # Embedded 103-enzyme oligomeric donut cleanly separated from legend & x-axis
    ax_donut = ax_a.inset_axes([0.27, 0.05, 0.34, 0.56])
    enz_olig_counts = [int((pps["olig"] == o).sum()) for o in OLIG_ORDER]
    ax_donut.pie(
        enz_olig_counts,
        colors=[olig_colors[o] for o in OLIG_ORDER],
        startangle=135,
        counterclock=False,
        wedgeprops=dict(width=0.38, edgecolor="white", linewidth=0.7),
    )
    ax_donut.text(
        0, 0.0, f"{len(pps)} enz.\n{data['n_clusters']} clust.",
        ha="center", va="center", fontsize=5.3, fontweight="bold",
        color=PALETTE["ink"], linespacing=1.05,
    )

    short_labels = [
        f"Dimer ({enz_olig_counts[0]})",
        f"Tetramer ({enz_olig_counts[1]})",
        f"≥5-mer ({enz_olig_counts[2]})",
        f"Trimer ({enz_olig_counts[3]})",
    ]
    handles = [
        mpatches.Patch(facecolor=olig_colors[o], edgecolor="white", linewidth=0.4, label=lbl)
        for o, lbl in zip(OLIG_ORDER, short_labels)
    ]
    leg_a = ax_a.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1.03, 0.03),
        fontsize=6.1,
        handlelength=0.90,
        handletextpad=0.35,
        labelspacing=0.26,
        title="Oligomer (enz.)",
        title_fontsize=6.2,
        frameon=False,
    )
    leg_a._legend_box.align = "left"

    add_panel_label(ax_a, "a", x=-0.47, y=1.05)

    # =========================================================================
    # PANEL b: 2D Burial Phase Diagram (RASA_assembly vs ΔRASA)
    # =========================================================================
    pm = data["merged"][data["merged"]["model"] == "proteinmpnn"].copy()

    # Exact centered diverging colormap: 0.50 == vcenter (delta = 0.0 -> crisp off-white!)
    cmap_div = mcolors.LinearSegmentedColormap.from_list(
        "quatpack_div",
        [
            (0.00, "#7F1D1D"),          # deep crimson (delta = -2.2)
            (0.22, PALETTE["single"]),  # coral red (delta ~ -1.2)
            (0.40, "#F5B7B1"),          # soft coral tint (delta ~ -0.45)
            (0.50, "#F8FAFC"),          # exact zero -> neutral off-white!
            (0.72, "#93C5FD"),          # soft sky blue (delta ~ +0.45)
            (1.00, PALETTE["assembly_dark"]),  # deep navy (delta = +1.0)
        ],
    )
    norm_div = mcolors.TwoSlopeNorm(vmin=-2.2, vcenter=0.0, vmax=1.0)

    xlim_b = (-0.02, 0.92)
    ylim_b = (-0.02, 0.76)
    vis = pm[
        (pm["rasa_assembly"] >= xlim_b[0]) & (pm["rasa_assembly"] <= xlim_b[1])
        & (pm["dasa_rel"] >= ylim_b[0]) & (pm["dasa_rel"] <= ylim_b[1])
    ]

    # Subtle tint in Interface Core wedge
    core_poly = mpatches.Polygon(
        [(0.0, 0.25), (0.25, 0.0), (0.25, ylim_b[1]), (0.0, ylim_b[1])],
        closed=True, facecolor=PALETTE["single_light"], alpha=0.40, edgecolor="none", zorder=0,
    )
    ax_b.add_patch(core_poly)

    hb = ax_b.hexbin(
        vis["rasa_assembly"].values,
        vis["dasa_rel"].values,
        C=vis["delta"].values,
        reduce_C_function=np.median,
        gridsize=34,
        extent=[0.0, 0.90, 0.0, 0.75],
        mincnt=8,
        cmap=cmap_div,
        norm=norm_div,
        linewidths=0.18,
        edgecolors="#E2E8F0",
        zorder=2,
    )

    # Exact 4-compartment analytical decision boundaries
    bound_kw = dict(color=PALETTE["ink"], linestyle="--", linewidth=0.95, zorder=5)
    ax_b.plot([0.25, 0.25], [0.0, ylim_b[1]], **bound_kw)          # RASA_assembly = 0.25
    ax_b.plot([0.0, 0.25], [0.25, 0.0], **bound_kw)               # RASA_alone = 0.25
    ax_b.plot([0.25, xlim_b[1]], [0.05, 0.05], **bound_kw)        # ΔRASA = 0.05

    ic_cnt = data["ic_comp_counts"]
    ic_tot = data["ic_total"]
    pm_meds = pm.groupby("compartment")["delta"].median().to_dict()

    # 1. Interface Core callout badge + crisp arrow pointing into deep-buried hotspot
    draw_badge(
        ax_b, 0.34, 0.90,
        f"Interface core\n"
        f"n = {ic_cnt['interface_core']:,} ({ic_cnt['interface_core']/ic_tot*100:.1f}%)\n"
        f"med. Δ = {pm_meds['interface_core']:+.2f}".replace("-", "\u2212"),
        fc="#FFF5F5", ec=PALETTE["single"], tc=PALETTE["single_dark"],
        fontsize=6.3, ha="left", va="top", pad=0.30, use_axes_coords=True, zorder=9,
    )
    arr = ax_b.annotate(
        "", xy=(0.11, 0.56), xytext=(0.295, 0.625),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.22,head_length=0.32",
            color=PALETTE["single_dark"], lw=1.05, connectionstyle="arc3,rad=0.14",
        ),
        zorder=10,
    )
    arr.arrow_patch.set_path_effects([pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()])

    # 2. Interface Rim label
    ax_b.text(
        0.66, 0.36,
        f"Interface rim\nn = {ic_cnt['interface_rim']:,} ({ic_cnt['interface_rim']/ic_tot*100:.1f}%)\n"
        f"med. Δ = {pm_meds['interface_rim']:+.2f}".replace("-", "\u2212"),
        ha="center", va="center", fontsize=6.2, color=PALETTE["ink"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CBD5E1", alpha=0.94, lw=0.6),
        zorder=8,
    )

    # 3. Interior label pointing cleanly into lower-left triangle
    ax_b.annotate(
        f"Monomer core\n{ic_cnt['interior']:,} ({ic_cnt['interior']/ic_tot*100:.1f}%)\n"
        f"med. Δ = {pm_meds['interior']:+.3f}".replace("-", "\u2212"),
        xy=(0.08, 0.055), xytext=(0.35, 0.165),
        ha="left", va="center", fontsize=6.0, color=PALETTE["muted"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CBD5E1", alpha=0.94, lw=0.55),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.16,head_length=0.26",
            color=PALETTE["muted"], lw=0.80, connectionstyle="arc3,rad=-0.12",
        ),
        zorder=8,
    )

    # 4. Surface label in bottom-right strip
    ax_b.text(
        0.90, 0.008,
        f"Surface: {ic_cnt['surface']:,} ({ic_cnt['surface']/ic_tot*100:.1f}%), Δ = {pm_meds['surface']:+.2f}",
        ha="right", va="bottom", fontsize=5.8, color=PALETTE["ink"],
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#CBD5E1", alpha=0.94, lw=0.5),
        zorder=8,
    )

    # Boundary threshold label for ΔRASA = 0.05
    ax_b.text(
        0.90, 0.062, "ΔrSASA = 0.05", fontsize=5.7, color=PALETTE["muted"], va="bottom", ha="right",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=7,
    )

    ax_b.set_xlim(xlim_b)
    ax_b.set_ylim(ylim_b)
    ax_b.set_xlabel(r"Assembly solvent accessibility, $\mathrm{rSASA}_{\mathrm{asm}}$", fontsize=7.5)
    ax_b.set_ylabel(r"Interface burial, $\Delta\mathrm{rSASA} = \mathrm{rSASA}_{\mathrm{mono}} - \mathrm{rSASA}_{\mathrm{asm}}$", fontsize=7.3)
    despine(ax_b)

    # --- Top marginal density (RASA_assembly) ---
    bins_x = np.linspace(0.0, 0.90, 46)
    ax_b_top.hist(
        vis["rasa_assembly"].values, bins=bins_x,
        color="#CBD5E1", edgecolor="white", linewidth=0.25, zorder=2,
    )
    ax_b_top.hist(
        vis.loc[vis["compartment"] == "interface_core", "rasa_assembly"].values,
        bins=bins_x, color=PALETTE["single"], alpha=0.85, edgecolor="none", zorder=3,
    )
    ax_b_top.axvline(0.25, color=PALETTE["ink"], linestyle="--", linewidth=0.85, zorder=4)
    ax_b_top.text(
        0.268, 0.72, "rSASA = 0.25",
        transform=ax_b_top.get_xaxis_transform(),
        fontsize=5.8, color=PALETTE["muted"], ha="left", va="center",
    )
    ax_b_top.set_xlim(xlim_b)
    ax_b_top.set_xticks([])
    ax_b_top.set_yticks([])
    despine(ax_b_top, left=True, bottom=False)
    ax_b_top.set_title(
        "Four-compartment solvent-accessibility map\n"
        f"({data['ic_total']:,} classified; {len(pm):,} scored)",
        loc="left", fontsize=7.4, pad=5, linespacing=1.15,
    )

    # --- Right marginal density (ΔRASA, log10 counts) ---
    bins_y = np.linspace(0.0, 0.75, 38)
    counts_all, edges_y = np.histogram(vis["dasa_rel"].values, bins=bins_y)
    counts_core, _ = np.histogram(
        vis.loc[vis["compartment"] == "interface_core", "dasa_rel"].values, bins=bins_y
    )
    centers_y = 0.5 * (edges_y[:-1] + edges_y[1:])
    h_y = edges_y[1] - edges_y[0]
    ax_b_right.barh(
        centers_y, np.log10(counts_all + 1), height=h_y * 0.9,
        color="#CBD5E1", edgecolor="none", zorder=2,
    )
    ax_b_right.barh(
        centers_y, np.log10(counts_core + 1), height=h_y * 0.9,
        color=PALETTE["single"], alpha=0.85, edgecolor="none", zorder=3,
    )
    ax_b_right.axhline(0.05, color=PALETTE["ink"], linestyle="--", linewidth=0.85, zorder=4)
    ax_b_right.set_ylim(ylim_b)
    ax_b_right.set_xticks([])
    ax_b_right.set_yticks([])
    despine(ax_b_right, left=False, bottom=True)
    ax_b_right.text(
        0.5, 1.02, r"$\log_{10} n$", transform=ax_b_right.transAxes,
        ha="center", va="bottom", fontsize=5.8, color=PALETTE["muted"],
    )

    # --- Clean Horizontal Colorbar below Panel b ---
    pos_cb = ax_cbar.get_position()
    ax_cbar.set_position([pos_cb.x0, pos_cb.y0 - 0.025, pos_cb.width, pos_cb.height * 0.42])
    cb = fig.colorbar(hb, cax=ax_cbar, orientation="horizontal", extend="both")
    cb.set_ticks([-2.0, -1.0, 0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=6.5, length=2.5, pad=1.5)
    cb.set_label(
        r"Median $\Delta\ln(\mathrm{charged/hydrophobic})$ [ProteinMPNN, assembly $-$ single]",
        fontsize=6.9, labelpad=2.5,
    )
    cb.outline.set_linewidth(0.6)

    add_panel_label(ax_b_top, "b", x=-0.16, y=1.08)

    # =========================================================================
    # PANEL c: Burial-Depth Dose–Response Curve (ProteinMPNN vs SolubleMPNN)
    # =========================================================================
    ds_pm = data["dose_stats"]["proteinmpnn"]
    ds_sm = data["dose_stats"]["solublempnn"]

    ax_c.axvspan(0.25, 0.78, color=PALETTE["single_light"], alpha=0.48, zorder=0)
    ax_c.axvline(0.25, color=PALETTE["single"], linestyle=":", linewidth=0.9, zorder=1)
    ax_c.axhline(0.0, color=PALETTE["neutral"], linestyle="--", linewidth=0.85, zorder=1)

    ax_c.fill_between(
        ds_pm["x"], ds_pm["ci_lo"], ds_pm["ci_hi"],
        color=PALETTE["assembly"], alpha=0.18, edgecolor="none", zorder=2,
    )
    ax_c.plot(
        ds_pm["x"], ds_pm["mean"],
        color=PALETTE["assembly"], marker="o", markersize=3.8,
        markeredgecolor="white", markeredgewidth=0.5, linewidth=1.45,
        label="ProteinMPNN", zorder=4,
    )

    ax_c.fill_between(
        ds_sm["x"], ds_sm["ci_lo"], ds_sm["ci_hi"],
        color=PALETTE["soluble"], alpha=0.18, edgecolor="none", zorder=2,
    )
    ax_c.plot(
        ds_sm["x"], ds_sm["mean"],
        color=PALETTE["soluble"], marker="s", markersize=3.5,
        markeredgecolor="white", markeredgewidth=0.5, linewidth=1.45,
        label="SolubleMPNN", zorder=4,
    )

    ax_c.text(
        0.268, 0.14, "Deep interface burial\n(ΔrSASA ≥ 0.25)",
        fontsize=5.9, color=PALETTE["single_dark"], fontweight="bold", ha="left", va="bottom",
        linespacing=1.12,
    )

    pm_deep = ds_pm.iloc[-1]["mean"]
    sm_deep = ds_sm.iloc[-1]["mean"]
    draw_badge(
        ax_c, 0.025, 0.035,
        (
            f"ΔrSASA ≥ 0.65 (n = {int(ds_pm.iloc[-1]['n_enz'])} enz.):\n"
            + f"ProteinMPNN {pm_deep:+.2f}  |  SolubleMPNN {sm_deep:+.2f}".replace("-", "\u2212")
            + f"\n({np.exp(-pm_deep):.1f}× to {np.exp(-sm_deep):.1f}× lower charged-to-hydrophobic ratio)"
        ),
        fc="white", ec="#CBD5E1", tc=PALETTE["ink"],
        fontsize=5.8, ha="left", va="bottom", weight="normal", pad=0.25, use_axes_coords=True, zorder=7,
    )

    ax_c.set_xlim(-0.01, 0.77)
    ax_c.set_ylim(-2.85, 0.34)
    ax_c.set_xticks(ds_pm["x"].values)
    ax_c.set_xticklabels(ds_pm["bin"].values, fontsize=6.3, rotation=26, ha="right")
    ax_c.set_xlabel(r"Interface burial bin, $\Delta\mathrm{rSASA}$", fontsize=7.5)
    ax_c.set_ylabel(r"$\Delta\ln(\mathrm{charged/hydrophobic})$", fontsize=7.5)
    ax_c.set_title("Interface-burial dependence\n(95% enzyme CI)", loc="left", fontsize=7.4, pad=6, linespacing=1.15)
    ax_c.grid(axis="y", linestyle=":", alpha=0.65, zorder=0)
    despine(ax_c)

    ax_c.legend(
        loc="upper right", bbox_to_anchor=(1.0, 0.87),
        fontsize=6.5, frameon=False, handlelength=1.4,
    )

    add_panel_label(ax_c, "c", x=-0.47, y=1.05)

    # Save exact 7.00 x 4.95 in vector PDF + 600 DPI PNG
    save_figure(fig, out_stem, exact_bbox=True, compress_pdf=False, strict_acs=True)

    return {
        "n_assemblies_765": int(len(ehl765)),
        "n_enzymes_103": int(len(pps)),
        "n_clusters": data["n_clusters"],
        "ec_counts_assemblies": ct_asm["total"].to_dict(),
        "ec_counts_enzymes": enz_by_ec,
        "olig_counts_enzymes": dict(zip(OLIG_ORDER, enz_olig_counts)),
        "ic_total_residues": data["ic_total"],
        "ic_comp_counts": data["ic_comp_counts"],
        "pr_total_rows": data["pr_total"],
        "pm_scored_residues": int(len(pm)),
        "pm_compartment_medians": {k: round(float(v), 4) for k, v in pm_meds.items()},
        "dose_proteinmpnn": ds_pm.to_dict(orient="records"),
        "dose_solublempnn": ds_sm.to_dict(orient="records"),
    }


def main() -> None:
    data = load_all_data(DIRS["results_dir"], DIRS["residue_dir"])
    out_stem = DIRS["out_dir"] / "fig2_dataset_compartments"
    summary = build_figure(data, out_stem)
    print("\n=== Figure 3 summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
