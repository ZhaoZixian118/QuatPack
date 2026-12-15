#!/usr/bin/env python3
"""Build Figure 7: shortlist prioritization and SKEMPI 2.0 validation.

Panels: cluster-averaged interface-core-free top-K shortlist share,
three-architecture Top-K enrichment, and partner-dependent SKEMPI 2.0
binding-affinity correlation.

Outputs: figures/fig7_translational.pdf and .png (600 DPI)"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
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


# ---------------------------------------------------------------------------
# Data Loading Helpers
# ---------------------------------------------------------------------------
def load_topk_data(plot_tables_dir: Path) -> list[dict]:
    """Load Top-K cluster-median excess from plot_shortlist_topk.tsv if present,
    otherwise fall back to the reference values stored in the script."""
    tsv_path = plot_tables_dir / "plot_shortlist_topk.tsv"
    if tsv_path.is_file():
        rows = []
        with tsv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for r in reader:
                rows.append({
                    "model": r["model"],
                    "n_label": r.get("n_label", ""),
                    "k": int(r["k"]),
                    "single": float(r["single_excess"]),
                    "assembly": float(r["assembly_excess"]),
                    "p_str": r.get("p_str", ""),
                    "two_sided": r.get("two_sided", "false").lower() == "true",
                })
        if rows:
            canon = {"proteinmpnn": "ProteinMPNN", "solublempnn": "SolubleMPNN",
                     "esm-if1": "ESM-IF1", "esmif1": "ESM-IF1"}
            pmap = {
                ("ProteinMPNN", 10): r"$3.2\times 10^{-4}$", ("ProteinMPNN", 20): r"$1.3\times 10^{-4}$",
                ("ProteinMPNN", 50): r"$9.2\times 10^{-8}$", ("SolubleMPNN", 10): r"$9.5\times 10^{-3}$",
                ("SolubleMPNN", 20): r"$1.5\times 10^{-3}$", ("SolubleMPNN", 50): r"$3.5\times 10^{-8}$",
                ("ESM-IF1", 10): r"$0.008^\dagger$", ("ESM-IF1", 20): r"$0.015^\dagger$",
                ("ESM-IF1", 50): r"$8.8\times 10^{-6\dagger}$",
            }
            fixed = []
            for r in rows:
                key = r["model"].strip().lower().replace(" ", "")
                r["model"] = canon.get(key, r["model"])
                if not r.get("p_str"):
                    r["p_str"] = pmap.get((r["model"], r["k"]), "")
                fixed.append(r)
            order = {"ProteinMPNN": 0, "SolubleMPNN": 1, "ESM-IF1": 2}
            fixed.sort(key=lambda r: (order.get(r["model"], 9), r["k"]))
            return fixed

    # Exact cluster-level median excess (unique interface-core positions) from Note S6
    return [
        # ProteinMPNN (n = 736 structures, 80 clusters; one-sided Wilcoxon)
        {"model": "ProteinMPNN", "n_label": "n = 736", "k": 10, "single": 0.16, "assembly": -0.24, "p_str": r"$3.2\times 10^{-4}$", "two_sided": False},
        {"model": "ProteinMPNN", "n_label": "n = 736", "k": 20, "single": 0.23, "assembly": -0.35, "p_str": r"$1.3\times 10^{-4}$", "two_sided": False},
        {"model": "ProteinMPNN", "n_label": "n = 736", "k": 50, "single": 0.63, "assembly": -0.35, "p_str": r"$9.2\times 10^{-8}$", "two_sided": False},
        # SolubleMPNN (n = 736 structures, 80 clusters; one-sided Wilcoxon)
        {"model": "SolubleMPNN", "n_label": "n = 736", "k": 10, "single": 0.09, "assembly": -0.26, "p_str": r"$9.5\times 10^{-3}$", "two_sided": False},
        {"model": "SolubleMPNN", "n_label": "n = 736", "k": 20, "single": 0.13, "assembly": -0.35, "p_str": r"$1.5\times 10^{-3}$", "two_sided": False},
        {"model": "SolubleMPNN", "n_label": "n = 736", "k": 50, "single": 0.63, "assembly": -0.49, "p_str": r"$3.5\times 10^{-8}$", "two_sided": False},
        # ESM-IF1 (n = 100 representative structures, 80 clusters; two-sided Wilcoxon)
        {"model": "ESM-IF1",     "n_label": "n = 100", "k": 10, "single": 0.00, "assembly": -0.07, "p_str": r"$0.008^\dagger$",      "two_sided": True},
        {"model": "ESM-IF1",     "n_label": "n = 100", "k": 20, "single": 0.13, "assembly": -0.04, "p_str": r"$0.015^\dagger$",      "two_sided": True},
        {"model": "ESM-IF1",     "n_label": "n = 100", "k": 50, "single": 0.65, "assembly":  0.28, "p_str": r"$8.8\times 10^{-6\dagger}$", "two_sided": True},
    ]


def core_free_share(results_dir: Path, k: int = 20) -> tuple[float, float]:
    """Cluster-averaged share of top-k lists with no interface-core substitution.

    The sampling unit is the 30%-identity cluster, so each cluster contributes the
    mean over its own structures (two models each) with equal weight; pooling all
    structure-model rows would let the largest cluster (111 structures) dominate.
    Falls back to the previously hand-entered values if the table is unavailable.
    """
    path = results_dir / "topk_cluster_stats.tsv"
    if not path.exists():
        return 41.8, 56.8
    per_cluster: dict[str, dict[str, list[bool]]] = {}
    with path.open() as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row.get("K") != str(k):
                continue
            key = row.get("cluster") or row.get("pdb") or "?"
            d = per_cluster.setdefault(key, {"single": [], "assembly": []})
            for ctx in d:
                val = row.get(f"{ctx}_core_sub")
                if val not in (None, ""):
                    d[ctx].append(float(val) == 0.0)
    if not per_cluster:
        return 41.8, 56.8
    out = []
    for ctx in ("single", "assembly"):
        shares = [100.0 * sum(v[ctx]) / len(v[ctx])
                  for v in per_cluster.values() if v[ctx]]
        out.append(sum(shares) / len(shares) if shares else 0.0)
    print(f"[info] core-free top-20 share across {len(per_cluster)} clusters: "
          f"single {out[0]:.2f}%, assembly {out[1]:.2f}%")
    return (out[0], out[1])


def skempi_topology(results_dir: Path, kit_root: Path) -> dict:
    """Interface-core site counts and direct-contact counts for the three inputs.

    A site is "in contact" when any of its atoms is within 5 Å of an atom of
    another chain in the corresponding structure. Counts are computed from the
    current deduplicated mutation table, not hard-coded.
    """
    import collections
    import math
    tsv = results_dir / "skempi_validation.tsv"
    rows = [r for r in csv.DictReader(open(tsv), delimiter="\t") if r["location"] == "COR"]
    inp = kit_root / "data/raw/skempi/mpnn_inputs"
    cache = {}

    def atoms(path):
        if path in cache:
            return cache[path]
        d = collections.defaultdict(list)
        with open(path) as fh:
            for line in fh:
                if not line.startswith("ATOM"):
                    continue
                d[(line[21], int(line[22:26]), line[26].strip())].append(
                    (float(line[30:38]), float(line[38:46]), float(line[46:54])))
        cache[path] = d
        return d

    def mindist(a, b):
        return math.sqrt(min((x[0]-y[0])**2 + (x[1]-y[1])**2 + (x[2]-y[2])**2
                             for x in a for y in b))

    homo = full = 0
    for r in rows:
        key = (r["chain"], int(r["resnum"]), r["icode"])
        for kind in ("assembly", "full"):
            path = inp / f"{r['pdb']}_{kind}.pdb"
            if not path.is_file():
                continue
            d = atoms(path)
            mine = d.get(key)
            if not mine:
                continue
            others = [v for (c, _, _), v in d.items() if c != r["chain"]]
            if others and min(mindist(mine, o) for o in others) <= 5.0:
                if kind == "assembly":
                    homo += 1
                else:
                    full += 1
    return {"n": len(rows),
            "components": len({r["holdout_component"] for r in rows}),
            "homo": homo, "full": full}


def load_skempi_ci(results_dir: Path, kit_root: Path) -> dict:
    """Load the current SKEMPI 2.0 component-bootstrap CIs from results/skempi_ci.json."""
    candidates = [
        results_dir / "skempi_ci.json",
        kit_root / "results" / "skempi_ci.json",
    ]
    for json_path in candidates:
        if json_path.is_file():
            with json_path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
    raise FileNotFoundError(f"Cannot find skempi_ci.json in {[str(c) for c in candidates]}")


# ---------------------------------------------------------------------------
# Panel a: 20-Variant Microplate De-Risking + 27% -> 62% Jump Bar
# ---------------------------------------------------------------------------
def draw_panel_a(ax_plate: plt.Axes, ax_bar: plt.Axes, results_dir: Path) -> None:
    add_panel_label(ax_plate, "a", x=-0.13, y=1.06)

    # --- Left: 2x10 Microplate Dot Matrices ---
    ax_plate.set_xlim(-0.2, 10.4)
    ax_plate.set_ylim(-0.65, 10.85)
    ax_plate.set_aspect("equal")
    ax_plate.axis("off")
    ax_plate.set_title(
        "20-variant shortlist plate",
        fontsize=8.0,
        fontweight="bold",
        color=PALETTE["ink"],
        pad=6.0,
        loc="center",
    )

    def draw_plate_tray(y_bottom: float, height: float, ec: str, fc: str) -> None:
        tray = mpatches.FancyBboxPatch(
            (0.05, y_bottom),
            10.10,
            height,
            boxstyle="round,pad=0.12,rounding_size=0.28",
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.85,
            zorder=1,
        )
        ax_plate.add_patch(tray)

    xs = np.linspace(0.65, 9.55, 10)
    r_well = 0.34

    # Top plate: Single-chain Top-20
    top_tray_y0 = 7.30
    top_rows = [8.90, 7.93]
    draw_plate_tray(top_tray_y0, 2.22, ec="#E6A9A6", fc="#FFF8F7")
    ax_plate.text(
        5.10, 9.90,
        "Single-chain Top-20 (median 2 core subst.)",
        ha="center", va="bottom",
        fontsize=5.65, fontweight="bold", color=PALETTE["single_dark"],
    )

    for col, x in enumerate(xs):
        # Row 0: 2 coral-red core minefield wells + 8 dropped candidates
        y0 = top_rows[0]
        if col < 2:
            c = mpatches.Circle((x, y0), r_well, facecolor=PALETTE["single"], edgecolor=PALETTE["single_dark"], lw=0.85, zorder=3)
            ax_plate.add_patch(c)
            ax_plate.text(x, y0 - 0.01, "×", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white", zorder=4)
        else:
            c = mpatches.Circle((x, y0), r_well, facecolor="#F8D2CF", edgecolor=PALETTE["single"], lw=0.65, linestyle="--", zorder=3)
            ax_plate.add_patch(c)

        # Row 1: 10 shared candidates (light gray)
        y1 = top_rows[1]
        c_sh = mpatches.Circle((x, y1), r_well, facecolor="#DDE3EA", edgecolor=PALETTE["neutral"], lw=0.65, zorder=3)
        ax_plate.add_patch(c_sh)

    # Middle connector: bidirectional arrow + candidate replacement callout
    ax_plate.annotate(
        "",
        xy=(1.05, 5.52),
        xytext=(1.05, 7.05),
        arrowprops=dict(
            arrowstyle="<->",
            color=PALETTE["ink"],
            lw=1.05,
            mutation_scale=8.5,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=5,
    )
    ax_plate.text(
        1.55, 6.29,
        "≈50% candidates replaced\n(Jaccard 0.33–0.36)",
        ha="left", va="center",
        fontsize=6.2, fontweight="bold", color=PALETTE["ink"],
        linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.65),
        zorder=5,
    )

    # Bottom plate: Assembly Top-20
    bot_tray_y0 = 2.50
    bot_rows = [4.10, 3.13]
    draw_plate_tray(bot_tray_y0, 2.22, ec="#A9C8E8", fc="#F5F9FE")
    ax_plate.text(
        5.10, 4.98,
        "Assembly Top-20 (median 0 core subst.)",
        ha="center", va="bottom",
        fontsize=5.65, fontweight="bold", color=PALETTE["assembly_dark"],
    )

    for col, x in enumerate(xs):
        # Row 0: 10 deep-blue safe new candidates
        y0 = bot_rows[0]
        c_new = mpatches.Circle((x, y0), r_well, facecolor=PALETTE["assembly"], edgecolor=PALETTE["assembly_dark"], lw=0.75, zorder=3)
        ax_plate.add_patch(c_new)

        # Row 1: 10 shared candidates
        y1 = bot_rows[1]
        c_sh = mpatches.Circle((x, y1), r_well, facecolor="#DDE3EA", edgecolor=PALETTE["neutral"], lw=0.65, zorder=3)
        ax_plate.add_patch(c_sh)

    # Clean 2x2 well legend with generous spacing (zero overlap)
    # two columns must not overlap: the right column starts at x = 6.55
    leg_items = [
        (0.20, 1.62, PALETTE["single"],   PALETTE["single_dark"],   "-",  True,  "Interface-core site"),
        (6.55, 1.62, "#F8D2CF",           PALETTE["single"],        "--", False, "Dropped candidate"),
        (0.20, 0.90, PALETTE["assembly"], PALETTE["assembly_dark"], "-",  False, "Promoted non-core site"),
        (6.55, 0.90, "#DDE3EA",           PALETTE["neutral"],       "-",  False, "Shared (10/20)"),
    ]
    for lx, ly, fc, ec, ls, has_x, lbl in leg_items:
        ax_plate.add_patch(mpatches.Circle((lx, ly), 0.20, facecolor=fc, edgecolor=ec, lw=0.7, linestyle=ls, zorder=3))
        if has_x:
            ax_plate.text(lx, ly - 0.01, "×", ha="center", va="center", fontsize=5.2, fontweight="bold", color="white", zorder=4)
        ax_plate.text(lx + 0.30, ly, lbl, ha="left", va="center", fontsize=5.2, color=PALETTE["muted"])

    # Bottom illustrative footnote
    ax_plate.text(
        5.10, -0.14,
        "Illustrative plate\n(mean 2.34 vs. 1.07 core substitutions)",
        ha="center", va="center", linespacing=1.18,
        fontsize=5.4, style="italic", color=PALETTE["muted"],
    )

    # --- Right: Clean Bar Jump Chart (27% -> 62%) ---
    despine(ax_bar)
    ax_bar.set_title(
        "Interface-core-free\ntop-20 lists (%)",
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["ink"],
        pad=6.0,
    )

    x_pos = np.array([0.0, 1.0])
    vals = list(core_free_share(results_dir, 20))
    print(f"[info] core-free top-20 share: single {vals[0]:.2f}%, assembly {vals[1]:.2f}%")
    colors = [PALETTE["single"], PALETTE["assembly"]]
    edges = [PALETTE["single_dark"], PALETTE["assembly_dark"]]

    ax_bar.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.55, zorder=0)
    ax_bar.set_axisbelow(True)

    ax_bar.bar(
        x_pos, vals, width=0.56, color=colors, edgecolor=edges, linewidth=0.85, zorder=3
    )

    # Direct percentage labels on top of bars
    ax_bar.text(0.0, vals[0] + 2.2, f"{vals[0]:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["single_dark"])
    ax_bar.text(1.0, vals[1] + 2.2, f"{vals[1]:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["assembly_dark"])

    # Rising curved callout arrow + fold/pp badge (computed from the table)
    ax_bar.annotate(
        "",
        xy=(0.74, vals[1] + 2.0),
        xytext=(0.16, vals[0] + 3.0),
        arrowprops=dict(
            arrowstyle="-|>",
            color=PALETTE["assembly_dark"],
            lw=1.1,
            connectionstyle="arc3,rad=-0.22",
            mutation_scale=9.0,
        ),
        zorder=5,
    )
    draw_badge(
        ax_bar,
        0.48, vals[1] + 9.5,
        f"{vals[1] / vals[0]:.2f}× (+{vals[1] - vals[0]:.0f} pp)",
        fc=PALETTE["assembly_light"],
        ec=PALETTE["assembly"],
        tc=PALETTE["assembly_dark"],
        fontsize=6.5,
        pad=0.25,
        use_axes_coords=False,
        zorder=6,
    )

    ax_bar.set_xlim(-0.55, 1.55)
    ax_bar.set_ylim(0, 88)
    ax_bar.set_yticks([0, 20, 40, 60, 80])
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(["Single", "Assembly"], fontsize=5.9, fontweight="bold", color=PALETTE["ink"])
    ax_bar.tick_params(axis="x", length=0, pad=4)


# ---------------------------------------------------------------------------
# Panel b: Zero-Centered 3-Architecture Top-K Excess Enrichment
# ---------------------------------------------------------------------------
def draw_panel_b(ax: plt.Axes, topk_rows: list[dict]) -> None:
    add_panel_label(ax, "b", x=-0.15, y=1.06)
    despine(ax)

    ax.set_title(
        "Top-K enrichment across architectures",
        fontsize=8.0,
        fontweight="bold",
        color=PALETTE["ink"],
        pad=6.0,
    )

    # Row coordinates with dedicated header slots above each 3-row block (zero dot overlap!)
    y_coords = [
        10.55, 9.75, 8.95,   # ProteinMPNN (K=10, 20, 50)
        6.95,  6.15, 5.35,   # SolubleMPNN (K=10, 20, 50)
        3.05,  2.25, 1.45,   # ESM-IF1     (K=10, 20, 50)
    ]

    x_min, x_max = -0.68, 1.18
    x_data_right = 0.76
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0.15, 12.25)

    # Left pale blue (core protected) & right pale coral (core enriched) shading
    ax.axvspan(x_min, 0.0, facecolor=PALETTE["assembly_light"], alpha=0.58, zorder=0)
    ax.axvspan(0.0, x_data_right, facecolor=PALETTE["single_light"], alpha=0.52, zorder=0)
    ax.axvline(0.0, color=PALETTE["muted"], linestyle="--", linewidth=0.95, zorder=1)

    # Subtle horizontal grid on data rows
    for y in y_coords:
        ax.plot([x_min, x_data_right], [y, y], color=PALETTE["grid"], lw=0.45, zorder=0)

    # Dashed separator before ESM-IF1 (n=100)
    ax.axhline(4.35, color=PALETTE["neutral"], linestyle="--", linewidth=0.9, zorder=2)

    # Directional zone headers
    ax.text(-0.04, 11.82, "← Core protected", ha="right", va="center", fontsize=6.35, fontweight="bold", color=PALETTE["assembly_dark"])
    ax.text(0.04, 11.82, "Core enriched →", ha="left", va="center", fontsize=6.35, fontweight="bold", color=PALETTE["single_dark"])
    ax.text(0.79, 11.82, r"Single > 0 ($p$)", ha="left", va="center", fontsize=6.3, fontweight="bold", color=PALETTE["muted"])

    # Dedicated architecture group headers above each 3-row block (completely clear of points!)
    group_headers = [
        (11.18, "ProteinMPNN (n = 736)", PALETTE["ink"]),
        (7.58,  "SolubleMPNN (n = 736)", PALETTE["soluble_dark"]),
        (3.68,  "ESM-IF1 (n = 100)",     PALETTE["esmif"]),
    ]
    for hy, htxt, hcol in group_headers:
        ax.text(
            -0.65, hy,
            htxt,
            ha="left", va="center",
            fontsize=5.65, fontweight="bold", color=hcol,
            zorder=5,
        )

    # Plot paired dots & Single -> Assembly arrows
    for row, y in zip(topk_rows, y_coords):
        xs_val = row["single"]
        xa_val = row["assembly"]

        ax.annotate(
            "",
            xy=(xa_val, y),
            xytext=(xs_val, y),
            arrowprops=dict(
                arrowstyle="-|>",
                color=PALETTE["muted"],
                lw=1.05,
                mutation_scale=7.5,
                shrinkA=3.8,
                shrinkB=4.2,
            ),
            zorder=3,
        )

        ax.scatter(
            xs_val, y,
            s=30, marker="o",
            facecolor=PALETTE["single"], edgecolor="white", linewidth=0.65,
            zorder=4,
        )
        model_col = {"ProteinMPNN": PALETTE["assembly"],
                     "SolubleMPNN": PALETTE["soluble"],
                     "ESM-IF1": PALETTE["esmif"]}.get(row["model"], PALETTE["assembly"])
        ax.scatter(
            xa_val, y,
            s=28, marker="D",
            facecolor=model_col, edgecolor="white", linewidth=0.65,
            zorder=4,
        )

        ax.text(
            0.79, y,
            row["p_str"],
            ha="left", va="center",
            fontsize=6.1, color=PALETTE["ink"],
        )

    # Y-axis K labels
    ax.set_yticks(y_coords)
    ax.set_yticklabels([f"K={r['k']}" for r in topk_rows], fontsize=6.4, color=PALETTE["muted"])
    ax.tick_params(axis="y", length=2.2, pad=2.5)
    # the axis line otherwise runs under the right-hand p-value column
    ax.spines["bottom"].set_bounds(x_min, x_data_right)

    # Legend tucked cleanly into the completely empty bottom-left quadrant (x < 0, below ESM-IF1)
    h_single = plt.Line2D([], [], marker="o", color="none", markerfacecolor=PALETTE["single"], markeredgecolor="white", markersize=5.2, label="Single-chain")
    h_a1 = plt.Line2D([], [], marker="D", color="none", markerfacecolor=PALETTE["assembly"], markeredgecolor="white", markersize=4.6)
    h_a2 = plt.Line2D([], [], marker="D", color="none", markerfacecolor=PALETTE["soluble"], markeredgecolor="white", markersize=4.6)
    h_a3 = plt.Line2D([], [], marker="D", color="none", markerfacecolor=PALETTE["esmif"], markeredgecolor="white", markersize=4.6)
    ax.legend(
        handles=[h_single, (h_a1, h_a2, h_a3)],
        labels=["Single-chain", "Assembly"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.45)},
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        ncol=2,
        handlelength=3.0,
        handletextpad=0.6,
        columnspacing=1.2,
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["grid"],
        framealpha=0.95,
        fontsize=5.95,
        borderpad=0.25,
    )

    # Footnote cleanly below ESM-IF1 K=50 p-value
    ax.text(
        0.79, 0.58,
        r"$^\dagger$two-sided",
        ha="left", va="center",
        fontsize=5.55, style="italic", color=PALETTE["muted"],
    )

    ax.set_xticks([-0.5, -0.25, 0.0, 0.25, 0.5, 0.75])
    ax.set_xticklabels(["−0.5", "−0.25", "0", "+0.25", "+0.5", "+0.75"], fontsize=6.6)
    ax.set_xlabel("Cluster median excess over random (positions)", fontsize=7.5, labelpad=3.5)


# ---------------------------------------------------------------------------
# Panel c: SKEMPI 2.0 External Experimental Binding-Affinity Anchor
# ---------------------------------------------------------------------------
def draw_topology_icons(ax: plt.Axes, topo: dict) -> None:
    """Left 24% column: 3 minimalist vector contact-partner topology icons."""
    add_panel_label(ax, "c", x=-0.10, y=1.14)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.axis("off")
    _n = topo["n"]
    ax.set_title(
        f"Input partner topology\n({_n} interface-core sites)",
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["ink"],
        pad=6.0,
    )

    cards = [
        {
            "y0": 6.85, "h": 2.70,
            "title": "Single chain",
            "sub": f"0/{_n} direct contact",
            "bg": "#FFF8F7", "ec": "#E6A9A6", "tc": PALETTE["single_dark"],
            "mode": "single",
        },
        {
            "y0": 3.65, "h": 2.70,
            "title": "Homo-only",
            "sub": f"{topo['homo']}/{_n} non-measured partner",
            "bg": "#F4FAFE", "ec": "#A8D4EE", "tc": "#21719A",
            "mode": "homo",
        },
        {
            "y0": 0.45, "h": 2.70,
            "title": "Full biological unit",
            "sub": f"{topo['full']}/{_n} direct contact",
            "bg": "#F3F8FE", "ec": "#9CBFE3", "tc": PALETTE["assembly_dark"],
            "mode": "full",
        },
    ]

    for card in cards:
        y0, h = card["y0"], card["h"]
        yc = y0 + h * 0.62

        ax.add_patch(mpatches.FancyBboxPatch(
            (0.25, y0), 9.50, h,
            boxstyle="round,pad=0.08,rounding_size=0.32",
            facecolor=card["bg"], edgecolor=card["ec"], linewidth=0.8, zorder=1,
        ))

        if card["mode"] == "single":
            tx = 4.15
            ax.add_patch(mpatches.Ellipse((tx, yc), 2.65, 1.28, facecolor="#CBD5E1", edgecolor=PALETTE["ink"], lw=0.85, zorder=3))
            ax.text(tx - 0.12, yc, "Target", ha="center", va="center", fontsize=5.75, fontweight="bold", color=PALETTE["ink"], zorder=4)
            ax.add_patch(mpatches.Ellipse((tx + 2.45, yc), 2.15, 1.18, facecolor="none", edgecolor=PALETTE["neutral"], lw=0.8, linestyle="--", zorder=2))
            ax.text(tx + 2.45, yc, "?", ha="center", va="center", fontsize=7.5, fontweight="bold", color=PALETTE["neutral"], zorder=3)
            ax.scatter(tx + 1.24, yc, s=46, marker="*", facecolor=PALETTE["single"], edgecolor=PALETTE["single_dark"], lw=0.5, zorder=6)

        elif card["mode"] == "homo":
            tx = 5.55
            ax.add_patch(mpatches.Ellipse((tx - 2.40, yc), 2.15, 1.18, facecolor=PALETTE["homo"], edgecolor="#21719A", lw=0.8, alpha=0.88, zorder=3))
            ax.text(tx - 2.40, yc, "Homo", ha="center", va="center", fontsize=5.6, fontweight="bold", color="white", zorder=4)
            ax.add_patch(mpatches.Ellipse((tx, yc), 2.55, 1.24, facecolor="#CBD5E1", edgecolor=PALETTE["ink"], lw=0.85, zorder=3))
            ax.text(tx - 0.10, yc, "Target", ha="center", va="center", fontsize=5.75, fontweight="bold", color=PALETTE["ink"], zorder=4)
            ax.scatter(tx + 1.20, yc, s=46, marker="*", facecolor=PALETTE["single"], edgecolor=PALETTE["single_dark"], lw=0.5, zorder=6)
            ax.add_patch(mpatches.Arc((tx + 2.15, yc), 1.5, 1.1, angle=0, theta1=110, theta2=250, edgecolor=PALETTE["neutral"], lw=0.75, linestyle="--", zorder=2))

        elif card["mode"] == "full":
            tx = 3.70
            ax.add_patch(mpatches.Ellipse((tx, yc), 2.55, 1.26, facecolor="#CBD5E1", edgecolor=PALETTE["ink"], lw=0.85, zorder=3))
            ax.text(tx - 0.18, yc, "Target", ha="center", va="center", fontsize=5.75, fontweight="bold", color=PALETTE["ink"], zorder=4)
            ax.add_patch(mpatches.Ellipse((tx + 2.55, yc), 2.55, 1.26, facecolor=PALETTE["assembly"], edgecolor=PALETTE["assembly_dark"], lw=0.85, zorder=3))
            ax.text(tx + 2.72, yc, "Partner", ha="center", va="center", fontsize=5.65, fontweight="bold", color="white", zorder=4)
            ax.scatter(tx + 1.27, yc, s=50, marker="*", facecolor=PALETTE["single"], edgecolor="white", lw=0.55, zorder=6)

        ax.text(5.0, y0 + 0.64, card["title"], ha="center", va="center", fontsize=6.4, fontweight="bold", color=card["tc"], zorder=4)
        ax.text(5.0, y0 + 0.24, card["sub"], ha="center", va="center", fontsize=5.7, color=PALETTE["muted"], zorder=4)


def draw_skempi_forest(ax_mid: plt.Axes, ax_del: plt.Axes, skempi: dict, topo: dict) -> None:
    """Middle 52% dumbbell forest plot + Right 24% paired Delta-rho column."""
    despine(ax_mid)
    despine(ax_del, left=True)

    _nc = skempi["proteinmpnn"]["full"]["n"]
    ax_mid.set_title(
        f"SKEMPI 2.0 interface-core correlation\n(n = {_nc} deduplicated mutations, {topo['components']}-component CI)",
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["ink"],
        pad=6.0,
    )
    ax_del.set_title(
        "Paired Δρ\n(full − single)",
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["ink"],
        pad=6.0,
    )

    models = [
        ("solublempnn", "SolubleMPNN", 3.0, PALETTE["soluble"],  PALETTE["soluble_dark"]),
        ("proteinmpnn", "ProteinMPNN", 1.8, PALETTE["assembly"], PALETTE["assembly_dark"]),
        ("esmif",       "ESM-IF1",     0.6, PALETTE["esmif"],    PALETTE["esmif"]),
    ]

    ax_mid.set_xlim(-0.74, 0.26)
    ax_mid.set_ylim(-0.08, 3.92)
    ax_del.set_xlim(-0.58, 0.12)
    ax_del.set_ylim(-0.08, 3.92)

    # Highlight band on SolubleMPNN (top row) across both middle & right panels
    for a in (ax_mid, ax_del):
        a.axhspan(2.42, 3.56, facecolor=PALETTE["soluble_light"], alpha=0.85, zorder=0)
        a.axvline(0.0, color=PALETTE["muted"], linestyle="--", linewidth=0.95, zorder=1)
        a.axhline(2.42, color=PALETTE["grid"], linewidth=0.55, zorder=1)
        a.axhline(1.20, color=PALETTE["grid"], linewidth=0.55, zorder=1)

    # Top-left directional indicator on middle panel
    ax_mid.text(
        -0.72, 3.74,
        "← Stronger agreement",
        ha="left", va="center",
        fontsize=6.3, fontweight="bold", color=PALETTE["assembly_dark"],
    )

    dy_single = +0.23
    dy_homo = 0.00
    dy_full = -0.23

    for key, label, yc, col_main, col_dark in models:
        d = skempi[key]
        s_rho, s_lo, s_hi = d["single"]["rho"], d["single"]["ci95"][0], d["single"]["ci95"][1]
        h_rho, h_lo, h_hi = d["homo"]["rho"], d["homo"]["ci95"][0], d["homo"]["ci95"][1]
        f_rho, f_lo, f_hi = d["full"]["rho"], d["full"]["ci95"][0], d["full"]["ci95"][1]

        # Single-chain CI & point
        ax_mid.plot([s_lo, s_hi], [yc + dy_single, yc + dy_single], color=PALETTE["single"], lw=1.15, alpha=0.85, zorder=2)
        ax_mid.scatter(s_rho, yc + dy_single, s=28, marker="o", facecolor=PALETTE["single"], edgecolor="white", lw=0.6, zorder=4)

        # Homo-only CI & point
        ax_mid.plot([h_lo, h_hi], [yc + dy_homo, yc + dy_homo], color=PALETTE["homo"], lw=1.05, alpha=0.85, zorder=2)
        ax_mid.scatter(h_rho, yc + dy_homo, s=26, marker="s", facecolor="white", edgecolor="#21719A", lw=1.1, zorder=4)

        # Full biological unit CI & point (bold)
        ax_mid.plot([f_lo, f_hi], [yc + dy_full, yc + dy_full], color=col_main, lw=1.85, zorder=3)
        ax_mid.scatter(f_rho, yc + dy_full, s=38, marker="D", facecolor=col_main, edgecolor="white", lw=0.7, zorder=5)

        # Curved Single -> Full directional shift arrow
        ax_mid.annotate(
            "",
            xy=(f_rho + 0.015, yc + dy_full + 0.04),
            xytext=(s_rho - 0.01, yc + dy_single - 0.04),
            arrowprops=dict(
                arrowstyle="-|>",
                color=col_dark,
                lw=1.1,
                connectionstyle="arc3,rad=0.14",
                mutation_scale=8.0,
            ),
            zorder=4,
        )

        # Exact rho annotation next to Full CI left end
        ax_mid.text(
            f_lo - 0.018, yc + dy_full,
            f"{f_rho:.2f}".replace("-", "−"),
            ha="right", va="center",
            fontsize=6.4, fontweight="bold", color=col_dark,
        )

        # --- Right panel: Paired Delta-rho (Full - Single) ---
        dd = d["delta_full_minus_single"]
        dm, dlo, dhi, dp = dd["observed"], dd["ci95"][0], dd["ci95"][1], dd["p_two_sided"]
        is_sig = dp < 0.05

        ax_del.plot(
            [dlo, dhi], [yc - 0.10, yc - 0.10],
            color=col_main if is_sig else PALETTE["neutral"],
            lw=1.75 if is_sig else 1.35,
            zorder=3,
        )
        ax_del.scatter(
            dm, yc - 0.10,
            s=36, marker="D",
            facecolor=col_main if is_sig else "white",
            edgecolor=col_dark if is_sig else PALETTE["esmif"],
            lw=0.95,
            zorder=5,
        )

        # Exact Delta-rho & p-value cleanly centered above each CI bar (zero clipping)
        if dd.get("p_is_upper_bound") and dp > 0:
            exp = int(np.floor(np.log10(dp))); mant = dp / (10 ** exp)
            p_txt = rf"$p \le {mant:.1f} \times 10^{{{exp}}}$"
        else:
            p_txt = rf"$p$ = {dp:.4f}" if dp < 0.01 else rf"$p$ = {dp:.3f}"
        ax_del.text(
            -0.025, yc + 0.20,
            f"{dm:.3f} ({p_txt})".replace("-", "−"),
            ha="right", va="center",
            fontsize=5.85,
            fontweight="bold" if is_sig else "normal",
            color=col_dark if is_sig else PALETTE["muted"],
            zorder=4,
        )

    # Y-axis model labels on middle panel
    ax_mid.set_yticks([3.0, 1.8, 0.6])
    ax_mid.set_yticklabels(["SolubleMPNN", "ProteinMPNN", "ESM-IF1"], fontsize=7.2, fontweight="bold", color=PALETTE["ink"])
    ax_mid.tick_params(axis="y", length=0, pad=4)

    # Compact 3-item legend cleanly positioned in top-right (well separated from left text)
    h_s = plt.Line2D([], [], marker="o", color="none", markerfacecolor=PALETTE["single"], markeredgecolor="white", markersize=5.0, label="Single")
    h_h = plt.Line2D([], [], marker="s", color="none", markerfacecolor="white", markeredgecolor="#21719A", markeredgewidth=1.1, markersize=5.0, label="Homo-only")
    h_f = plt.Line2D([], [], marker="D", color="none", markerfacecolor=PALETTE["assembly"], markeredgecolor="white", markersize=5.0, label="Full unit")
    leg_mid = ax_mid.legend(
        handles=[h_s, h_h, h_f],
        loc="lower right",
        bbox_to_anchor=(0.995, 0.012),
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1.0,
        fontsize=5.95,
        handletextpad=0.18,
        columnspacing=0.55,
    )
    # the x = 0 dashed line otherwise runs through "Homo-only"
    leg_mid.set_zorder(10)

    ax_mid.set_xticks([-0.6, -0.4, -0.2, 0.0, 0.2])
    ax_mid.set_xticklabels(["−0.6", "−0.4", "−0.2", "0.0", "+0.2"], fontsize=6.7)
    ax_mid.set_xlabel(r"Spearman $\rho$ ($\Delta\ln p$ vs $\Delta\Delta G_{\mathrm{bind}}$)", fontsize=7.5, labelpad=3.5)

    ax_del.set_yticks([])
    ax_del.set_xticks([-0.5, -0.25, 0.0])
    ax_del.set_xticklabels(["−0.50", "−0.25", "0.00"], fontsize=6.7)
    ax_del.set_xlabel("Δρ (95% cluster CI)", fontsize=7.5, labelpad=3.5)


# ---------------------------------------------------------------------------
# Main Figure Assembly
# ---------------------------------------------------------------------------
def main() -> None:
    apply_journal_style()
    paths = resolve_paths(__file__)

    topk_rows = load_topk_data(paths["plot_tables_dir"])
    skempi = load_skempi_ci(paths["results_dir"], paths["kit_root"])

    fig = plt.figure(figsize=(FIG_WIDTH["double"], 5.80))

    gs_outer = gridspec.GridSpec(
        2, 1,
        figure=fig,
        height_ratios=[1.06, 0.98],
        hspace=0.35,
        left=0.035,
        right=0.985,
        top=0.935,
        bottom=0.085,
    )

    # Top row: Panel a (microplate + bar) and Panel b (Top-K enrichment)
    gs_top = gs_outer[0].subgridspec(1, 2, width_ratios=[1.04, 1.12], wspace=0.25)
    gs_a = gs_top[0].subgridspec(1, 2, width_ratios=[1.62, 0.86], wspace=0.30)
    ax_plate = fig.add_subplot(gs_a[0])
    ax_bar = fig.add_subplot(gs_a[1])
    ax_b = fig.add_subplot(gs_top[1])

    # Bottom row: Panel c (24% icons, 52% forest, 24% paired Delta-rho)
    gs_c = gs_outer[1].subgridspec(1, 3, width_ratios=[0.24, 0.52, 0.24], wspace=0.22)
    ax_c_ico = fig.add_subplot(gs_c[0])
    ax_c_mid = fig.add_subplot(gs_c[1])
    ax_c_del = fig.add_subplot(gs_c[2])

    # Fine-tune bottom row horizontal spacing: generous gap for model labels on left,
    # clean breathing room between middle forest & right delta-rho panel
    pos_ico = ax_c_ico.get_position()
    pos_mid = ax_c_mid.get_position()
    pos_del = ax_c_del.get_position()
    ax_c_ico.set_position([pos_ico.x0 - 0.012, pos_ico.y0, pos_ico.width + 0.015, pos_ico.height])
    ax_c_mid.set_position([pos_mid.x0 + 0.030, pos_mid.y0, pos_mid.width + 0.002, pos_mid.height])
    ax_c_del.set_position([pos_del.x0 + 0.018, pos_del.y0, pos_del.width - 0.012, pos_del.height])

    draw_panel_a(ax_plate, ax_bar, paths["results_dir"])
    draw_panel_b(ax_b, topk_rows)
    topo = skempi_topology(paths["results_dir"], paths["kit_root"])
    draw_topology_icons(ax_c_ico, topo)
    draw_skempi_forest(ax_c_mid, ax_c_del, skempi, topo)

    out_stem = paths["out_dir"] / "fig7_translational"
    save_figure(fig, out_stem)


if __name__ == "__main__":
    main()
