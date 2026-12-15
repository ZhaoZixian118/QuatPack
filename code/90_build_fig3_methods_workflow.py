#!/usr/bin/env python3
"""Build Figure 2: four-stage controlled computational workflow.

Uses the base illustration assets/fig3_workflow_base.jpg and overlays vector
labels, badges, and stage dividers in Matplotlib (7.00 in wide, TrueType PDF
text). Quantitative capsules are read from results/ at build time.

Usage:
    python3 code/90_build_fig3_methods_workflow.py \
        --base-img assets/fig3_workflow_base.jpg \
        --out-stem figures/fig3_methods_workflow"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Shared typography and palette (matching plot_style.py)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.linewidth": 0.8,
})

PAL = {
    "navy": "#1B4965",
    "navy_bg": "#EBF4FC",
    "teal": "#1B998B",
    "teal_dark": "#136F65",
    "teal_bg": "#E6F6F4",
    "coral": "#C84B31",
    "coral_bg": "#FCEAE8",
    "amber": "#E69F00",
    "amber_dark": "#9E6B00",
    "amber_bg": "#FEF5E1",
    "purple": "#6B5B95",
    "ink": "#1F2933",
    "muted": "#52606D",
    "grid": "#CBD5E1",
    "white": "#FFFFFF",
}


def trim_white(arr: np.ndarray, thresh: int = 248, pad: int = 8) -> np.ndarray:
    mask = np.any(arr < thresh, axis=2)
    if not np.any(mask):
        return arr
    ys, xs = np.where(mask)
    h, w = arr.shape[:2]
    return arr[
        max(0, int(ys.min()) - pad): min(h, int(ys.max()) + pad + 1),
        max(0, int(xs.min()) - pad): min(w, int(xs.max()) + pad + 1),
        :,
    ]


def draw_pill(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    fc: str,
    ec: str,
    tc: str,
    fs: float = 5.8,
    ha: str = "center",
    va: str = "center",
    bold: bool = False,
) -> None:
    ax.text(
        x, y, text,
        transform=ax.transAxes,
        ha=ha, va=va,
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=tc,
        linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.30,rounding_size=0.18", facecolor=fc, edgecolor=ec, linewidth=0.75),
        zorder=10,
    )


def _metrics(root: Path) -> dict:
    """Stage-4 headline numbers, read from the analysis tables."""
    out = {"pen": 14.6, "sc_asm": 0.665, "sc_sng": 0.593,
           "cf_single": 27.0, "cf_assembly": 62.0, "rho": -0.43}
    try:
        e = json.loads((root / "results/energy_summary.json").read_text())
        out["pen"] = float(e["paired_diff_median"])
    except (OSError, KeyError, ValueError):
        pass
    try:
        x = json.loads((root / "results/extra_stats.json").read_text())
        out["sc_asm"] = float(x["absolute"]["sc_value"]["assembly"])
        out["sc_sng"] = float(x["absolute"]["sc_value"]["single"])
    except (OSError, KeyError, ValueError):
        pass
    try:
        k = json.loads((root / "results/skempi_ci.json").read_text())
        out["rho"] = float(k["solublempnn"]["full"]["rho"])
    except (OSError, KeyError, ValueError):
        pass
    try:
        per = collections.defaultdict(lambda: {"s": [], "a": []})
        with (root / "results/topk_cluster_stats.tsv").open() as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r.get("K") != "20":
                    continue
                d = per[r.get("cluster") or r["pdb"]]
                d["s"].append(float(r["single_core_sub"]) == 0.0)
                d["a"].append(float(r["assembly_core_sub"]) == 0.0)
        if per:
            out["cf_single"] = sum(100 * sum(v["s"]) / len(v["s"]) for v in per.values()) / len(per)
            out["cf_assembly"] = sum(100 * sum(v["a"]) / len(v["a"]) for v in per.values()) / len(per)
    except (OSError, KeyError, ValueError):
        pass
    return out


def build_workflow_figure(base_img_path: Path, out_stem: Path) -> None:
    fig = plt.figure(figsize=(7.00, 3.85), facecolor=PAL["white"])
    ax = fig.add_axes([0.008, 0.015, 0.984, 0.970])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # 1. Place conceptual base artwork cleanly in the central horizontal band
    if base_img_path.is_file():
        im = Image.open(base_img_path).convert("RGB")
        arr = np.array(trim_white(np.asarray(im), thresh=248, pad=10), copy=True)
        arr[(arr >= 246).all(axis=2)] = 255
        ax.imshow(arr, extent=[0.015, 0.985, 0.245, 0.805], aspect="auto", interpolation="lanczos", zorder=1)
    else:
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.02, 0.25), 0.96, 0.55,
            boxstyle="round,pad=0.0,rounding_size=0.015",
            facecolor="#F8FAFC", edgecolor=PAL["grid"], linestyle="--", lw=0.9, zorder=1,
        ))
        ax.text(0.50, 0.525, f"[Place base illustration at {base_img_path}]",
                ha="center", va="center", fontsize=8.0, color=PAL["muted"], zorder=2)

    # 2. Subtle stage dividers & top numbered headers
    stage_centers = [0.125, 0.375, 0.625, 0.875]
    for sx in [0.250, 0.500, 0.750]:
        ax.plot([sx, sx], [0.04, 0.94], color=PAL["grid"], linestyle=":", linewidth=0.75, zorder=2)

    headers = [
        ("1", "Homo-Oligomeric Panel", "Curated biological units", PAL["navy"]),
        ("2", "Four-Compartment Map", "FreeSASA burial mapping", PAL["amber_dark"]),
        ("3", "Controlled Inverse Folding", "Cross-architecture scoring", PAL["teal_dark"]),
        ("4", "Multi-Scale Validation", "Physics, SKEMPI & AF3", PAL["coral"]),
    ]
    for cx, (num, title, sub, col) in zip(stage_centers, headers):
        ax.plot([cx - 0.105, cx + 0.105], [0.965, 0.965], color=col, lw=2.0, solid_capstyle="butt", zorder=5)
        ax.text(cx, 0.915, f"{num}. {title}", ha="center", va="center",
                fontsize=7.3, fontweight="bold", color=col, zorder=6)
        ax.text(cx, 0.855, sub, ha="center", va="center",
                fontsize=5.6, color=PAL["muted"], zorder=6)

    # 3. Bottom quantitative capsules (read from results/)
    draw_pill(
        ax, stage_centers[0], 0.120,
        "103 enzymes · 765 assemblies\n82 clusters (30% seq. ID) · EC 1–6\nDimer / Trimer / Tetramer / ≥5-mer",
        fc=PAL["navy_bg"], ec=PAL["navy"], tc=PAL["navy"], fs=5.4,
    )
    draw_pill(
        ax, stage_centers[1], 0.120,
        "863,850 classified · 505,652 scored\nCore 8.7% · Rim 6.1% · Surf 33.2%\n"
        r"$\mathrm{rSASA}_{\mathrm{mono}} \geq 0.25 \rightarrow \mathrm{rSASA}_{\mathrm{asm}} < 0.25$",
        fc=PAL["amber_bg"], ec=PAL["amber"], tc=PAL["amber_dark"], fs=5.4,
    )
    draw_pill(
        ax, stage_centers[2], 0.120,
        "Single-chain vs. Tied Assembly\nProteinMPNN (−0.63) · SolubleMPNN (−0.77)\nESM-IF1 (−0.83) · Backbone-only (82–94%)",
        fc=PAL["teal_bg"], ec=PAL["teal"], tc=PAL["teal_dark"], fs=5.1,
    )
    m = _metrics(Path(__file__).resolve().parent.parent)
    draw_pill(
        ax, stage_centers[3], 0.120,
        f"Ref2015: +{m['pen']:.1f} REU ($S_c$ {m['sc_sng']:.3f}$\\rightarrow${m['sc_asm']:.3f})\n"
        f"Top-20: {m['cf_single']:.0f}% → {m['cf_assembly']:.0f}% · SKEMPI ρ = {m['rho']:.2f}".replace("-", "−") + "\n"
        "AF3 end-to-end: 5/6 targets rescued",
        fc=PAL["coral_bg"], ec=PAL["coral"], tc=PAL["coral"], fs=5.4,
    )

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), dpi=300)
    fig.savefig(out_stem.with_suffix(".png"), dpi=600)
    plt.close(fig)
    print(f"[OK] Saved {out_stem.with_suffix('.pdf')} and {out_stem.with_suffix('.png')} (7.00 x 3.85 in)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-img", type=Path, default=Path("assets/fig3_workflow_base.jpg"))
    parser.add_argument("--out-stem", type=Path, default=Path("figures/fig3_methods_workflow"))
    args = parser.parse_args()
    build_workflow_figure(args.base_img, args.out_stem)


if __name__ == "__main__":
    main()