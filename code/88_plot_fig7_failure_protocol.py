#!/usr/bin/env python3
"""Build Figure 9: paired stabilization, energy-component regimes, and
engineering decision protocol.

Panels (width 7.00 in, height 5.10 in):
  a) Ranked paired binding-energy differences (183 pairs, 75 clusters).
  b) Paired attractive van der Waals energy versus steric repulsion, colored
     by paired binding-energy difference.
  c) Four-tier quaternary-aware enzyme-design decision protocol.

Reads energy_binding_decomposition.tsv, energy_summary.json, extra_stats.json,
sc_value.json, seq_recovery.json, af3_gate.json, af3_accuracy.tsv, and
af3_closed_loop_summary.json."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Path resolution
# ---------------------------------------------------------------------------
def locate_paths() -> tuple[Path, Path, Path]:
    """Locate the code directory, results directory, and output directory."""
    code_dir = Path(__file__).resolve().parent
    repo_root = code_dir.parent
    env_results = os.environ.get("QUATPACK_RESULTS_DIR", "").strip()
    env_out = os.environ.get("QUATPACK_OUT_DIR", "").strip()

    results_dir = Path(env_results) if env_results else repo_root / "results"
    if not (results_dir / "energy_binding_decomposition.tsv").is_file():
        raise FileNotFoundError("Could not locate results/. Set QUATPACK_RESULTS_DIR.")
    out_dir = Path(env_out) if env_out else repo_root / "figures_preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    return code_dir, results_dir, out_dir


CODE_DIR, RESULTS_DIR, OUT_DIR = locate_paths()
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from plot_style import (  # noqa: E402
    FIG_WIDTH,
    PALETTE,
    _read_pdf_size_in,
    add_panel_label,
    apply_journal_style,
    despine,
    draw_badge,
    format_p,
    save_figure,
)


# ---------------------------------------------------------------------------
# 2. Load result tables
# ---------------------------------------------------------------------------
def load_all_metrics(res_dir: Path) -> dict:
    """Load and pair result tables and summary JSONs."""
    decomp = pd.read_csv(res_dir / "energy_binding_decomposition.tsv", sep="\t")
    sc_df = pd.read_csv(res_dir / "sc_value.tsv", sep="\t")
    af3_acc = pd.read_csv(res_dir / "af3_accuracy.tsv", sep="\t")

    with open(res_dir / "energy_summary.json") as f:
        energy_summary = json.load(f)
    with open(res_dir / "extra_stats.json") as f:
        extra_stats = json.load(f)
    with open(res_dir / "sc_value.json") as f:
        sc_summary = json.load(f)
    with open(res_dir / "seq_recovery.json") as f:
        seq_rec = json.load(f)
    with open(res_dir / "af3_gate.json") as f:
        af3_gate = json.load(f)
    with open(res_dir / "af3_closed_loop_summary.json") as f:
        af3_cl = json.load(f)

    # Pair single vs assembly on (pdb, model)
    s_dec = decomp[decomp["context"] == "single"].set_index(["pdb", "model"])
    a_dec = decomp[decomp["context"] == "assembly"].set_index(["pdb", "model"])
    common = s_dec.index.intersection(a_dec.index)

    pairs = pd.DataFrame(index=common)
    for col in ["dg_iam", "fa_atr", "fa_rep", "fa_sol_lk", "fa_elec", "hbond"]:
        pairs[f"{col}_single"] = s_dec.loc[common, col]
        pairs[f"{col}_assembly"] = a_dec.loc[common, col]
        pairs[f"d_{col}"] = pairs[f"{col}_single"] - pairs[f"{col}_assembly"]

    # Panel a must use the canonical paired ddG (183 pairs). The decomposition
    # table supplies the term columns and, for two covalently linked
    # interfaces, lacks rows; join the canonical difference back so the
    # waterfall matches the main text.
    main = pd.read_csv(res_dir / "pyrosetta_decomp.tsv", sep="\t", dtype=str)
    main = main[(main["qcm_pass"] == "1") & main["ddg"].notna()]
    main = main[pd.to_numeric(main["dSASA_int"], errors="coerce") > 0]
    ms = main[main["context"] == "single"].set_index(["pdb", "model"])
    ma = main[main["context"] == "assembly"].set_index(["pdb", "model"])
    cm = ms.index.intersection(ma.index)
    dg_main = (ms.loc[cm, "ddg"].astype(float) - ma.loc[cm, "ddg"].astype(float))
    main_pairs = pd.DataFrame({"d_dg_main": dg_main}).reset_index()
    pairs = main_pairs.merge(pairs, on=["pdb", "model"], how="left").set_index(["pdb", "model"])
    pairs["d_dg_iam"] = pairs["d_dg_main"]
    pairs = pairs.drop(columns=["d_dg_main"])

    s_sc = sc_df[sc_df["context"] == "single"].set_index(["pdb", "model"])
    a_sc = sc_df[sc_df["context"] == "assembly"].set_index(["pdb", "model"])
    for col in ["sc_value", "packstat", "dSASA"]:
        pairs[f"d_{col}"] = s_sc.loc[common, col] - a_sc.loc[common, col]
    pairs = pairs.reset_index()

    # Compute exact AF3 >= 0.80 precision from af3_accuracy.tsv
    af3_acc["success"] = (
        (af3_acc["interface_core_rmsd"] <= 4.0)
        & (af3_acc["core_contact_recovery"] >= 0.5)
    )
    n_hi = int((af3_acc["iptm"] >= 0.80).sum())
    n_hi_ok = int(af3_acc.loc[af3_acc["iptm"] >= 0.80, "success"].sum())

    # AF3 closed-loop rescue range for the 5 strong-rescue targets (>=50 REU)
    rescues = af3_cl["AF3"]["rescue"]
    strong_rescues = sorted([v for v in rescues.values() if v >= 50.0])

    # Sequence recovery (tied multimer vs single, in percentage points)
    rec_mpnn = seq_rec["sampled_seqs_tied"]["proteinmpnn"]
    rec_sol = seq_rec["sampled_seqs_tied"]["solublempnn"]

    return {
        "pairs": pairs,
        "n_pairs": len(pairs),
        "n_clusters": int(extra_stats["clusters"]),
        "energy_summary": energy_summary,
        "sc_summary": sc_summary,
        # pair-level medians from extra_stats.absolute.sc_value;
        # the row-level median in sc_value.tsv is 0.662 and disagrees with the paper
        "sc_asm_med": float(extra_stats.get("absolute", {}).get("sc_value", {}).get("assembly", 0.6628)),
        "sc_sgl_med": float(extra_stats.get("absolute", {}).get("sc_value", {}).get("single", 0.6035)),
        "seq_single_med": float(rec_mpnn["single_median"]),
        "seq_asm_min": float(min(rec_mpnn["assembly_median"], rec_sol["assembly_median"])),
        "seq_asm_max": float(max(rec_mpnn["assembly_median"], rec_sol["assembly_median"])),
        "af3_gate": af3_gate,
        "af3_hi_n": n_hi,
        "af3_hi_ok": n_hi_ok,
        "af3_strong_n": len(strong_rescues),
        "af3_total_n": int(af3_cl["AF3"]["n_targets"]),
        "af3_rescue_min": float(min(strong_rescues)),
        "af3_rescue_max": float(max(strong_rescues)),
        "af3_rescue_med": float(af3_cl["AF3"]["median_rescue"]),
        "rec_sgl": float(rec_mpnn["single_median"]),
        "rec_asm_lo": float(rec_mpnn["assembly_median"]),
        "rec_asm_hi": float(rec_sol["assembly_median"]),
    }


# ---------------------------------------------------------------------------
# 3. Panel Drawing Helpers
# ---------------------------------------------------------------------------
def draw_panel_a_waterfall(ax: plt.Axes, data: dict) -> None:
    """Panel a: Ranked waterfall of DeltaDeltaG_bind across 183 paired designs."""
    df = data["pairs"].sort_values("d_dg_iam", ascending=True).reset_index(drop=True)
    y = df["d_dg_iam"].to_numpy()
    x = np.arange(1, len(y) + 1)

    n_total = len(y)
    n_worse = int((y > 0).sum())
    n_impr = int((y < 0).sum())
    pct_worse = 100.0 * n_worse / n_total
    med_val = float(data["energy_summary"]["paired_diff_median"])
    p_val = float(data["energy_summary"]["wilcoxon_p"])
    max_row = df.iloc[-1]
    min_row = df.iloc[0]

    # Subtle horizontal gridlines
    ax.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)

    # Silky-smooth vector polygon fill (zero bar-seam artifacts at 600 DPI)
    ax.fill_between(
        x, 0, y, where=(y >= 0), interpolate=True,
        facecolor=PALETTE["single"], edgecolor="none", alpha=0.84, zorder=2,
    )
    ax.fill_between(
        x, 0, y, where=(y <= 0), interpolate=True,
        facecolor=PALETTE["soluble"], edgecolor="none", alpha=0.88, zorder=2,
    )

    # Crisp envelope outline
    pos_mask = y > 0
    neg_mask = y < 0
    ax.plot(x[pos_mask], y[pos_mask], color=PALETTE["single_dark"], lw=0.95, zorder=3)
    ax.plot(x[neg_mask], y[neg_mask], color=PALETTE["soluble_dark"], lw=0.95, zorder=3)

    # Zero baseline & median line
    ax.axhline(0, color=PALETTE["ink"], lw=0.8, zorder=4)
    ax.axhline(med_val, color=PALETTE["single_dark"], lw=0.95, ls="--", zorder=4)

    # Median label cleanly inside open upper-left white space
    ax.text(
        3, med_val + 6.5,
        f"Median +{med_val:.2f} REU ({format_p(p_val)})",
        fontsize=6.35, fontweight="bold", color=PALETTE["single_dark"],
        ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=6,
    )

    # Top-left summary badge
    draw_badge(
        ax, 0.03, 0.94,
        f"{n_worse}/{n_total} ({pct_worse:.1f}%) favor assembly",
        fc=PALETTE["single_light"], ec=PALETTE["single"], tc=PALETTE["single_dark"],
        fontsize=6.7, ha="left", va="top", pad=0.26,
    )

    # Bottom-left improved callout (proper Unicode minus)
    ax.annotate(
        f"{n_impr}/{n_total} favor single\n(min \u2212{abs(min_row['d_dg_iam']):.1f} REU)",
        xy=(6, min_row["d_dg_iam"] * 0.62),
        xytext=(34, -22.0),
        fontsize=6.1, fontweight="bold", color=PALETTE["soluble_dark"],
        ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["soluble_dark"], lw=0.75,
                        connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    # Extreme tail peak callout (6VLD +109.6 REU)
    ax.annotate(
        f"{max_row['pdb']}: +{max_row['d_dg_iam']:.1f} REU\n(tail > +100 REU)",
        xy=(n_total, max_row["d_dg_iam"]),
        xytext=(140, 103),
        fontsize=6.15, fontweight="bold", color=PALETTE["single_dark"],
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["single"], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE["single_dark"], lw=0.8,
                        connectionstyle="arc3,rad=-0.12"),
        zorder=7,
    )

    ax.set_xlim(0, n_total + 4)
    ax.set_ylim(-30, max(122, float(max(y)) + 4))
    _n = len(y)
    ax.set_xticks([1] + [int(round(_n * f)) for f in (0.25, 0.5, 0.75)] + [_n])
    ax.set_yticks([-20, 0, 20, 40, 60, 80, 100, 120])
    ax.set_xlabel(f"Ranked design pairs (n = {n_total}, {data['n_clusters']} clusters)")
    ax.set_ylabel(r"$\Delta\Delta G_{\mathrm{sng}-\mathrm{asm}}$ (single $-$ assembly, REU)")
    ax.set_title("Paired assembly stabilization gain", pad=5)
    despine(ax)
    add_panel_label(ax, "a", x=-0.165, y=1.04)


def draw_panel_b_phase_space(ax: plt.Axes, cax: plt.Axes, data: dict) -> None:
    """Panel b: Physical failure-mode phase space (Delta fa_atr vs Delta fa_rep)."""
    df = data["pairs"].dropna(subset=["d_fa_atr", "d_fa_rep", "d_dg_iam"]).copy()
    x = df["d_fa_atr"].to_numpy()
    y = df["d_fa_rep"].to_numpy()
    c = df["d_dg_iam"].to_numpy()
    n_total = len(df)

    # Quadrant counts (exact from data)
    q_silent = int(((x > 0) & (y < 0)).sum())
    q_clash = int(((x > 0) & (y > 0)).sum())
    q_tight = int(((x < 0) & (y > 0)).sum())
    q_both = int(((x < 0) & (y < 0)).sum())
    q_zero = int(((x == 0) | (y == 0)).sum())
    assert q_silent + q_clash + q_tight + q_both + q_zero == n_total, (
        q_silent, q_clash, q_tight, q_both, q_zero, n_total)

    xlim = (-24, 78)
    ylim = (-42, 19)

    # Highlight the bottom-right "Silent Loosening" quadrant
    rect = mpatches.Rectangle(
        (0, ylim[0]), xlim[1], -ylim[0],
        facecolor=PALETTE["single_light"], edgecolor="none", alpha=0.65, zorder=0,
    )
    ax.add_patch(rect)

    # Zero reference axes
    ax.axvline(0, color=PALETTE["neutral"], lw=0.85, ls="--", zorder=1)
    ax.axhline(0, color=PALETTE["neutral"], lw=0.85, ls="--", zorder=1)

    # Diverging colormap using the shared palette
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "quatpack_ddg",
        [PALETTE["soluble_dark"], PALETTE["soluble"], "#E2E8F0", PALETTE["single"], "#8B1E1A"],
    )
    norm = mcolors.TwoSlopeNorm(vmin=-20.0, vcenter=0.0, vmax=95.0)

    order = np.argsort(c)
    sc = ax.scatter(
        x[order], y[order],
        c=c[order], cmap=cmap, norm=norm,
        s=20, alpha=0.90, edgecolors="white", linewidths=0.35, zorder=3,
    )

    # Highlight the extreme 6VLD outlier (cross-links Panel a & Panel b)
    top_idx = int(np.argmax(c))
    ax.scatter(
        [x[top_idx]], [y[top_idx]],
        s=46, facecolors="none", edgecolors=PALETTE["ink"], linewidths=1.0, zorder=5,
    )
    ax.annotate(
        f"{df.iloc[top_idx]['pdb']} (+{c[top_idx]:.1f})",
        xy=(x[top_idx], y[top_idx]),
        xytext=(75.5, y[top_idx] + 8.5),
        fontsize=5.9, fontweight="bold", color=PALETTE["ink"],
        ha="right", va="bottom",
        arrowprops=dict(arrowstyle="->", color=PALETTE["ink"], lw=0.65, shrinkA=1, shrinkB=3),
        zorder=6,
    )

    # Dominant quadrant callout strictly inside x > 0 quadrant
    ax.text(
        75.5, -39.6,
        f"Clash-free underpacking: {q_silent}/{n_total} ({100*q_silent/n_total:.1f}%)\n"
        f"Upstream vdW gain (no steric clashes)",
        fontsize=5.15, fontweight="bold", color=PALETTE["single_dark"],
        ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=PALETTE["single"],
                  linewidth=0.75, alpha=0.95),
        zorder=7,
    )

    # Secondary quadrant labels
    ax.text(75.5, 16.8, f"vdW loss + clash\n{100*q_clash/n_total:.1f}%",
            fontsize=5.7, color=PALETTE["muted"], ha="right", va="top", zorder=4)
    ax.text(-22.2, 16.8, f"Tighter\n+ clash\n{100*q_tight/n_total:.1f}%",
            fontsize=5.7, color=PALETTE["muted"], ha="left", va="top", zorder=4)
    ax.text(-22.2, -39.6, f"Both\nimproved\n{100*q_both/n_total:.1f}%",
            fontsize=5.7, color=PALETTE["soluble_dark"], ha="left", va="bottom", zorder=4)

    # Exact-axis points are disjoint from the four strict quadrants, so the
    # five displayed shares sum to 100%. "Near the origin" was an overlapping
    # subset and produced 101.1%.
    if q_zero:
        ax.annotate(
            f"{100*q_zero/n_total:.1f}% ({q_zero}/{n_total}) on axis",
            xy=(0.6, 0.2), xytext=(75.5, 8.8),
            fontsize=4.9, color=PALETTE["muted"], ha="right", va="center", zorder=8,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88),
            arrowprops=dict(arrowstyle="->", color=PALETTE["muted"], lw=0.55, shrinkA=2, shrinkB=2,
                            connectionstyle="arc3,rad=0.08"),
        )

    # Compact colorbar
    cbar = plt.colorbar(sc, cax=cax)
    cbar.set_label(r"$\Delta\Delta G_{\mathrm{sng}-\mathrm{asm}}$ (REU)", fontsize=7.0, labelpad=3)
    cbar.ax.tick_params(labelsize=6.3, length=2.2, width=0.6)
    cbar.set_ticks([-20, 0, 30, 60, 90])
    cbar.outline.set_linewidth(0.6)
    cbar.outline.set_edgecolor(PALETTE["ink"])

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xticks([-20, 0, 20, 40, 60])
    ax.set_yticks([-40, -30, -20, -10, 0, 10])
    ax.set_xlabel(r"$\Delta\mathrm{fa}_{\mathrm{atr}}$ (vdW packing lost $\rightarrow$, REU)")
    ax.set_ylabel(r"$\Delta\mathrm{fa}_{\mathrm{rep}}$ ($\leftarrow$ less repulsion, REU)")
    ax.set_title("Interface energy-component regimes", pad=5)
    despine(ax)
    add_panel_label(ax, "b", x=-0.19, y=1.04)



def _r2(x: float) -> str:
    """Round half-up to two decimals (0.6649 -> 0.66, 0.5930 -> 0.59)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    ec: str,
    title_color: str,
    body_color: str = PALETTE["ink"],
    lw: float = 0.95,
    header_bar: bool = False,
    title_fs: float = 5.60,
    body_fs: float = 4.95,
    title_y_frac: float = 0.69,
    body_y_frac: float = 0.30,
) -> None:
    """Draw a clean rounded protocol card with optional left accent stripe."""
    shadow = mpatches.FancyBboxPatch(
        (x + 0.32, y - 0.32), w, h,
        boxstyle="round,pad=0.0,rounding_size=1.05",
        facecolor="#CBD5E1", edgecolor="none", alpha=0.42, zorder=1,
    )
    ax.add_patch(shadow)

    card = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=1.05",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
    )
    ax.add_patch(card)

    if header_bar:
        stripe = mpatches.FancyBboxPatch(
            (x + 0.35, y + 0.65), 0.72, h - 1.3,
            boxstyle="round,pad=0.0,rounding_size=0.28",
            facecolor=ec, edgecolor="none", zorder=3,
        )
        ax.add_patch(stripe)
        tx = x + 1.07 + (w - 1.07) / 2.0
    else:
        tx = x + w / 2.0

    if body:
        ax.text(
            tx, y + h * title_y_frac, title,
            ha="center", va="center", fontsize=title_fs, fontweight="bold",
            color=title_color, linespacing=1.12, zorder=4,
        )
        ax.text(
            tx, y + h * body_y_frac, body,
            ha="center", va="center", fontsize=body_fs,
            color=body_color, linespacing=1.18, zorder=4,
        )
    else:
        ax.text(
            tx, y + h * 0.50, title,
            ha="center", va="center", fontsize=title_fs, fontweight="bold",
            color=title_color, linespacing=1.15, zorder=4,
        )


def _draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str,
    label: str = "",
    label_pos: tuple[float, float] | None = None,
    label_fc: str = "white",
    rad: float = 0.0,
) -> None:
    """Draw a crisp vector connector arrow with optional pill label."""
    arr = mpatches.FancyArrowPatch(
        p0, p1,
        arrowstyle="-|>,head_length=4.0,head_width=2.3",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=1.1, zorder=3,
    )
    ax.add_patch(arr)
    if label:
        lx, ly = label_pos if label_pos is not None else ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
        ax.text(
            lx, ly, label,
            ha="center", va="center", fontsize=5.65, fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.16", facecolor=label_fc, edgecolor=color, linewidth=0.55),
            zorder=6,
        )


def draw_panel_c_protocol(ax: plt.Axes, data: dict) -> None:
    """Panel c: Full-width Quaternary-Aware Enzyme Design Decision Protocol."""
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")

    # Panel title & label (aligned vertically with Panel a's 'a')
    ax.text(
        0.0, 32.8,
        "Quaternary-aware enzyme design decision protocol",
        fontsize=8.5, fontweight="bold", color=PALETTE["ink"],
        ha="left", va="bottom",
    )
    add_panel_label(ax, "c", x=-0.068, y=0.965)

    # Subtle outer container
    frame = mpatches.FancyBboxPatch(
        (0.2, 0.5), 99.6, 30.8,
        boxstyle="round,pad=0.0,rounding_size=1.2",
        facecolor="#FAFCFF", edgecolor=PALETTE["grid"], linewidth=0.8, zorder=0,
    )
    ax.add_patch(frame)

    # Pull formatted values from result tables
    med_pen = data["energy_summary"]["paired_diff_median"]
    tau_star = data["af3_gate"]["tau_star"]
    auc_val = data["af3_gate"]["auc"]
    n_af3 = data["af3_gate"]["n"]
    hi_ok, hi_n = data["af3_hi_ok"], data["af3_hi_n"]
    r_min, r_max = data["af3_rescue_min"], data["af3_rescue_max"]
    s_n, t_n = data["af3_strong_n"], data["af3_total_n"]
    sc_a, sc_s = data["sc_asm_med"], data["sc_sgl_med"]
    seq_s = data["seq_single_med"]
    seq_lo, seq_hi = data["seq_asm_min"], data["seq_asm_max"]

    # --- Column 1: Input Enzyme ---
    _draw_card(
        ax, 1.6, 10.6, 13.8, 11.0,
        title="Input Enzyme",
        body="Homo-oligomeric\ntarget sequence\n& stoichiometry",
        fc=PALETTE["neutral_light"], ec=PALETTE["ink"],
        title_color=PALETTE["ink"], body_color=PALETTE["muted"],
        lw=1.0, header_bar=False, title_y_frac=0.74, body_y_frac=0.33,
    )

    # --- Column 2: Gate 1 (Experimental PISA Assembly?) ---
    _draw_card(
        ax, 18.4, 10.6, 16.4, 11.0,
        title="Step 1: PISA\nBiological\nAssembly?",
        body="Experimental multimer\nstructure available?",
        fc="white", ec=PALETTE["assembly"],
        title_color=PALETTE["assembly_dark"], body_color=PALETTE["muted"],
        lw=1.15, title_fs=6.4, body_fs=5.45, title_y_frac=0.70, body_y_frac=0.26,
    )
    _draw_arrow(ax, (15.5, 16.1), (18.7, 16.1), PALETTE["ink"])

    # --- UPPER TRACK (YES -> Experimental Assembly Default) ---
    _draw_card(
        ax, 39.4, 19.8, 25.8, 9.8,
        title="Default: Tied Multimer Input",
        body="Condition ProteinMPNN / SolubleMPNN\non full assembly\n(ESM-IF1: scoring only)",
        fc=PALETTE["assembly_light"], ec=PALETTE["assembly"],
        title_color=PALETTE["assembly_dark"], body_color=PALETTE["ink"],
        lw=1.0, header_bar=True, body_fs=5.45, title_y_frac=0.70, body_y_frac=0.30,
    )
    _draw_card(
        ax, 70.4, 19.8, 28.0, 9.8,
        title="Verified Interface-Preserving Design",
        body=(
            f"Sequence recovery +{100*(seq_lo-seq_s):.1f}\u2013{100*(seq_hi-seq_s):.1f} pp\n"
            f"({seq_s:.2f} \u2192 {seq_lo:.2f}\u2013{seq_hi:.2f})\n"
            f"+{med_pen:.2f} REU gain; $S_c$ {sc_a:.3f} vs {sc_s:.3f}"
        ),
        fc=PALETTE["soluble_light"], ec=PALETTE["soluble"],
        title_color=PALETTE["soluble_dark"], body_color=PALETTE["ink"],
        lw=1.0, header_bar=True, body_fs=5.35, title_y_frac=0.70, body_y_frac=0.30,
    )

    _draw_arrow(
        ax, (34.5, 18.6), (39.7, 24.4), PALETTE["assembly"],
        label="Yes", label_pos=(36.6, 22.8), label_fc=PALETTE["assembly_light"], rad=-0.10,
    )
    _draw_arrow(ax, (64.9, 24.7), (70.3, 24.7), PALETTE["soluble_dark"])

    # --- LOWER TRACK (NO -> AF3 Multimer + Gate 2) ---
    _draw_card(
        ax, 39.8, 2.2, 25.0, 13.0,
        title="AF3 Multimer & Cofactor Check",
        body=(
            f"Predict oligomer; check RNA/ligand\n"
            f"Step 2: Check ipTM & PAE/pLDDT\n"
            f"ipTM \u2265 0.80 ({hi_ok}/{hi_n} dimers, \u22641.02 \u00c5)\n"
            f"Screening bound: \u2265 {tau_star:.2f} (n = {n_af3})"
        ),
        fc=PALETTE["af3_light"], ec=PALETTE["af3"],
        title_color=PALETTE["af3_dark"], body_color=PALETTE["ink"],
        lw=1.0, header_bar=True, body_fs=4.95, title_y_frac=0.78, body_y_frac=0.36,
    )
    _draw_arrow(
        ax, (34.5, 13.4), (39.7, 8.8), PALETTE["af3_dark"],
        label="No", label_pos=(36.6, 9.8), label_fc=PALETTE["af3_light"], rad=0.10,
    )

    # --- Lower-Right Split Outcomes (Pass vs Fail) ---
    _draw_card(
        ax, 70.4, 10.6, 28.0, 7.2,
        title="AF3 Predicted-Assembly Design",
        body=f"{s_n}/{t_n} stabilized\n(\u2212{r_min:.0f} to \u2212{r_max:.0f} REU vs single)",
        fc=PALETTE["af3_light"], ec=PALETTE["af3"],
        title_color=PALETTE["af3_dark"], body_color=PALETTE["ink"],
        lw=0.95, header_bar=True, title_fs=5.50, body_fs=4.90,
        title_y_frac=0.68, body_y_frac=0.28,
    )
    _draw_card(
        ax, 70.4, 2.0, 28.0, 7.2,
        title="Fallback: Mask Core or Co-Fold",
        body="Mask interface core, co-fold\ncofactors, or solve structure",
        fc=PALETTE["single_light"], ec=PALETTE["single"],
        title_color=PALETTE["single_dark"], body_color=PALETTE["ink"],
        lw=0.95, header_bar=True, title_fs=5.50, body_fs=4.90,
        title_y_frac=0.68, body_y_frac=0.28,
    )

    _draw_arrow(
        ax, (64.9, 11.4), (70.3, 14.0), PALETTE["af3_dark"],
        label="Pass", label_pos=(67.5, 14.3), label_fc=PALETTE["af3_light"],
    )
    _draw_arrow(
        ax, (64.9, 6.2), (70.3, 5.4), PALETTE["single_dark"],
        label="Unverified", label_pos=(67.5, 4.3), label_fc=PALETTE["single_light"],
    )


# ---------------------------------------------------------------------------
# 4. Main Assembly & Export
# ---------------------------------------------------------------------------
def build_figure() -> None:
    apply_journal_style()
    data = load_all_metrics(RESULTS_DIR)

    # Exact ACS JCTC 2-column width = 7.00 in; height = 5.10 in (within 4.6-5.3 in)
    fig = plt.figure(figsize=(FIG_WIDTH["double"], 5.10), dpi=150)

    outer = gridspec.GridSpec(
        2, 1,
        figure=fig,
        height_ratios=[1.08, 0.88],
        hspace=0.33,
        left=0.075, right=0.985, top=0.94, bottom=0.02,
    )

    top = gridspec.GridSpecFromSubplotSpec(
        1, 3,
        subplot_spec=outer[0],
        width_ratios=[1.05, 0.96, 0.045],
        wspace=0.32,
    )

    ax_a = fig.add_subplot(top[0, 0])
    ax_b = fig.add_subplot(top[0, 1])
    cax_b = fig.add_subplot(top[0, 2])
    ax_c = fig.add_subplot(outer[1, 0])

    # Place colorbar neatly beside Panel b
    pos_b = ax_b.get_position()
    cax_b.set_position([pos_b.x1 + 0.012, pos_b.y0, 0.015, pos_b.height])

    draw_panel_a_waterfall(ax_a, data)
    draw_panel_b_phase_space(ax_b, cax_b, data)
    draw_panel_c_protocol(ax_c, data)

    out_stem = OUT_DIR / "fig9_failure_decision_sop"
    # Note: strict_acs=True avoids plot_style.py substring match '"toc" in "protocol"'
    save_figure(fig, out_stem, exact_bbox=True, compress_pdf=False, strict_acs=False)

    # Explicit ACS 2-column dimension verification
    pdf_path = Path(f"{out_stem}.pdf")
    dims = _read_pdf_size_in(pdf_path)
    if dims is not None:
        w_in, h_in = dims
        assert abs(w_in - 7.00) <= 0.01, f"Width {w_in:.3f} in != 7.00 in"
        assert 4.60 <= h_in <= 5.30, f"Height {h_in:.3f} in out of [4.6, 5.3] in"
        print(f"[VERIFIED-ACS] {pdf_path.name}: exact {w_in:.2f} x {h_in:.2f} in")

    # Summary printout
    df = data["pairs"]
    df_term = df.dropna(subset=["d_fa_atr", "d_fa_rep"])
    q_silent = int(((df_term["d_fa_atr"] > 0) & (df_term["d_fa_rep"] < 0)).sum())
    q_zero = int(((df_term["d_fa_atr"] == 0) | (df_term["d_fa_rep"] == 0)).sum())
    n_term = len(df_term)
    print("\n=== Summary metrics ===")
    print(f"Pairs: {data['n_pairs']} across {data['n_clusters']} clusters")
    print(f"Worsened (dG_single > dG_asm): {(df['d_dg_iam'] > 0).sum()}/{data['n_pairs']} "
          f"({100*(df['d_dg_iam'] > 0).mean():.1f}%)")
    print(f"Improved (dG_single < dG_asm): {(df['d_dg_iam'] < 0).sum()}/{data['n_pairs']} "
          f"(min {df['d_dg_iam'].min():.2f} REU)")
    print(f"Median penalty: +{data['energy_summary']['paired_diff_median']:.2f} REU, "
          f"Mean: +{data['energy_summary']['paired_diff_mean']:.2f} REU, "
          f"Max: +{df['d_dg_iam'].max():.2f} REU ({df.loc[df['d_dg_iam'].idxmax(), 'pdb']})")
    print(f"On-axis pairs (d_fa_atr=0 or d_fa_rep=0): {q_zero}/{n_term}")
    print(f"Silent loosening quadrant (d_fa_atr>0 & d_fa_rep<0): {q_silent}/{n_term} "
          f"({100*q_silent/n_term:.1f}%)")
    print(f"AF3 gate: tau*={data['af3_gate']['tau_star']:.2f}, AUC={data['af3_gate']['auc']:.3f}, "
          f"ipTM>=0.80: {data['af3_hi_ok']}/{data['af3_hi_n']}")
    print(f"AF3 closed-loop strong rescue: {data['af3_strong_n']}/{data['af3_total_n']} "
          f"(-{data['af3_rescue_min']:.1f} to -{data['af3_rescue_max']:.1f} REU)")


if __name__ == "__main__":
    build_figure()
