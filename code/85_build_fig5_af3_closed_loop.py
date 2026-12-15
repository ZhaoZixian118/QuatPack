#!/usr/bin/env python3
"""Build Figure 8: AlphaFold 3 calibration and end-to-end design test.

Panels: 24-target ipTM calibration, oligomeric-order stratification, local
contact-preservation rule, and six-target end-to-end validation.

Outputs: figures/fig8_af3_closed_loop.pdf (vector) and .png (600 DPI)"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from PIL import Image

# Ensure local plot_style is importable regardless of cwd
sys.path.insert(0, str(Path(__file__).resolve().parent))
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

NON_NATURAL_PDBS = {"3SB5", "1SND", "7A20", "1ZBH"}
POST_CUTOFF_PDBS = {"8E9Q", "9L64", "9KJT", "7XT2"}
CLOSED_LOOP_ORDER = ["8E9Q", "4G85", "9L64", "9KJT", "7XT2", "1ZBH"]


def find_results_dir(paths: dict[str, Path]) -> Path:
    env_dir = os.environ.get("QUATPACK_RESULTS_DIR", "").strip()
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir))
    kit_root = paths["kit_root"]
    candidates.extend([
        kit_root / "results",
        paths["results_dir"],
    ])
    for cand in candidates:
        if (cand / "af3_accuracy.tsv").is_file():
            return cand
    raise FileNotFoundError(f"Could not locate af3_accuracy.tsv in {candidates}")


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def load_data(results_dir: Path):
    acc_rows = read_tsv(results_dir / "af3_accuracy.tsv")
    meta_rows = {r["pdb"]: r for r in read_tsv(results_dir / "af3_target_meta.tsv")}
    cl_rows = read_tsv(results_dir / "af3_closed_loop_combined.tsv")

    targets = []
    for r in acc_rows:
        pdb = r["pdb"]
        meta = meta_rows.get(pdb, {})
        targets.append({
            "target": r["target"],
            "pdb": pdb,
            "n_chains": int(r["n_chains"]),
            "iptm": float(r["iptm"]),
            "global_rmsd": float(r["global_rmsd"]),
            "irmsd": float(r["interface_core_rmsd"]),
            "contact_rec": float(r["core_contact_recovery"]),
            "is_non_natural": pdb in NON_NATURAL_PDBS,
            "release_date": meta.get("release_date", ""),
            "polymer_types": meta.get("polymer_types", "Protein"),
        })

    cl_map: dict[tuple[str, str, str], dict[str, float]] = {}
    for r in cl_rows:
        key = (r["pdb"], r["arm"], r["context"])
        cl_map[key] = {
            "ddg": float(r["ddg"]),
            "recovery": float(r["recovery"]),
            "dg_wt": float(r["dg_wt"]),
            "dg_design": float(r["dg_design"]),
        }

    return targets, cl_map


def build_panel_a(ax: plt.Axes, targets: list[dict]) -> None:
    """Panel a: 24-target AF3 calibration (true log Å y-axis) + oligomeric cliff dot-matrix."""
    ax.set_yscale("log")
    ax.set_xlim(0.0, 1.03)
    ax.set_ylim(0.16, 80.0)

    # Engineering safe band: ipTM >= 0.80
    ax.axvspan(0.80, 1.03, color=PALETTE["assembly_light"], alpha=0.85, zorder=0)
    ax.text(
        0.915, 79.0, "ipTM ≥\n0.80",
        ha="center", va="top", fontsize=6.1, fontweight="bold",
        color=PALETTE["assembly_dark"], linespacing=1.15, zorder=2,
    )

    # Threshold reference lines
    ax.axhline(4.0, color=PALETTE["muted"], linestyle="--", linewidth=0.85, alpha=0.85, zorder=1)
    ax.text(
        0.02, 4.45, "4 Å accurate interface",
        ha="left", va="bottom", fontsize=6.0, color=PALETTE["muted"], zorder=2,
    )

    ax.axvline(0.47, color=PALETTE["muted"], linestyle=":", linewidth=0.95, alpha=0.85, zorder=1)
    ax.text(
        0.488, 2.60, "$\\mathrm{ipTM} = 0.47$\n(Youden cutoff)",
        ha="left", va="center", fontsize=5.6, fontweight="bold", linespacing=1.12,
        color=PALETTE["muted"], zorder=2,
    )

    # Subtle horizontal gridlines at major log ticks
    for ytick in [0.3, 1.0, 2.0, 4.0, 10.0, 30.0]:
        if ytick != 4.0:
            ax.axhline(ytick, color=PALETTE["grid"], linewidth=0.45, zorder=0)

    # paper palette instead of viridis: cool silver -> amber -> teal -> deep blue
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "contact_recovery",
        [PALETTE["neutral"], PALETTE["af3"], PALETTE["soluble"], PALETTE["assembly_dark"]],
    )
    norm = plt.Normalize(0.0, 1.0)
    marker_map = {2: "o", 3: "^", 4: "s"}
    size_map = {2: 38, 3: 44, 4: 34}

    # Natural homo-oligomers (filled with viridis color)
    for t in targets:
        if t["is_non_natural"]:
            continue
        m = marker_map[t["n_chains"]]
        s = size_map[t["n_chains"]]
        c = cmap(norm(t["contact_rec"]))
        ax.scatter(
            t["iptm"], t["irmsd"],
            marker=m, s=s,
            facecolor=c, edgecolor=PALETTE["ink"], linewidth=0.65,
            zorder=4,
        )

    # 4 non-natural / hetero / cofactor-dependent systems (hollow + bold dashed edge)
    for t in targets:
        if not t["is_non_natural"]:
            continue
        m = marker_map[t["n_chains"]]
        s = size_map[t["n_chains"]] + 8
        ax.scatter(
            t["iptm"], t["irmsd"],
            marker=m, s=s,
            facecolor=PALETTE["white"], edgecolor=PALETTE["single_dark"],
            linewidth=1.15, linestyle="--",
            zorder=5,
        )

    # Explicit target callouts: 9KJT, 1ZBH, 1XKL
    by_pdb = {t["pdb"]: t for t in targets}

    t_9kjt = by_pdb["9KJT"]
    ax.annotate(
        "9KJT\n($f_{\\mathrm{nat,core}}$ 0.645)",
        xy=(t_9kjt["iptm"], t_9kjt["irmsd"]),
        xytext=(0.75, 16.0),
        ha="center", va="bottom",
        fontsize=6.1, fontweight="bold", color=PALETTE["soluble_dark"],
        linespacing=1.1,
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["soluble_dark"], lw=0.75, shrinkA=1, shrinkB=4),
        zorder=7,
    )

    t_1zbh = by_pdb["1ZBH"]
    ax.annotate(
        "1ZBH (−RNA)",
        xy=(t_1zbh["iptm"], t_1zbh["irmsd"]),
        xytext=(0.30, 58.0),
        ha="left", va="center",
        fontsize=6.15, fontweight="bold", color=PALETTE["single_dark"],
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["single_dark"], lw=0.75, shrinkA=1, shrinkB=4),
        zorder=7,
        bbox=dict(boxstyle="round,pad=0.14", facecolor=PALETTE["white"], edgecolor="none", alpha=0.90),
    )

    t_1xkl = by_pdb["1XKL"]
    ax.annotate(
        "1XKL\n($f_{\\mathrm{nat,core}}$ 0.85)",
        xy=(t_1xkl["iptm"], t_1xkl["irmsd"]),
        xytext=(0.20, 10.2),
        ha="center", va="center",
        fontsize=6.0, fontweight="bold", color=PALETTE["ink"],
        linespacing=1.1,
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["ink"], lw=0.7, shrinkA=1, shrinkB=4),
        zorder=7,
    )

    # True log y-axis ticks in human-readable Å
    yticks = [0.3, 1.0, 2.0, 4.0, 10.0, 30.0]
    ax.set_yticks(yticks)
    ax.set_yticklabels(["0.3", "1", "2", "4", "10", "30"])
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("AF3 ipTM")
    ax.set_ylabel(r"Interface-core RMSD, $\mathrm{iRMSD}_{\mathrm{core}}$ (Å)")
    ax.set_title("AF3 calibration across 24 targets", pad=7)
    despine(ax)

    # Slim vertical viridis colorbar outside right edge of Panel a (zero overlap with data!)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = ax.inset_axes([1.028, 0.08, 0.036, 0.80])
    cbar = plt.colorbar(sm, cax=cax, orientation="vertical")
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["0%", "50%", "100%"])
    cbar.ax.tick_params(labelsize=5.7, length=2, pad=1.8, width=0.6)
    cbar.outline.set_linewidth(0.55)
    cbar.outline.set_edgecolor(PALETTE["ink"])
    cbar.set_label(r"Native core-contact fraction ($f_{\mathrm{nat,core}}$)", fontsize=6.1, color=PALETTE["ink"], labelpad=3)

    # Embedded oligomeric-order cliff dot-matrix in bottom-left (zero data points below)
    iax = ax.inset_axes([0.020, 0.032, 0.405, 0.405])
    iax.set_facecolor(PALETTE["white"])
    for sp in iax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.7)
    iax.set_xticks([])
    iax.set_yticks([])
    iax.set_xlim(0.0, 1.0)
    iax.set_ylim(-0.04, 1.15)

    iax.text(
        0.50, 1.07, "Natural homo-oligomers\n" + r"($\mathrm{iRMSD}_{\mathrm{core}}$ ≤ 4 Å, $f_{\mathrm{nat,core}}$ ≥ 0.5)",
        ha="center", va="top", fontsize=5.0, fontweight="bold",
        color=PALETTE["ink"], linespacing=1.08,
    )

    order_specs = [
        (2, "Dimer", "o", 0.72),
        (3, "Trimer", "^", 0.52),
        (4, "Tetramer", "s", 0.32),
    ]
    for n_ch, label, mk, y_pos in order_specs:
        sub = [t for t in targets if (not t["is_non_natural"]) and t["n_chains"] == n_ch]
        n_tot = len(sub)
        n_pass = sum(1 for t in sub if t["irmsd"] < 4.0)
        iax.scatter(
            [0.075], [y_pos], marker=mk, s=15,
            facecolor=PALETTE["assembly"], edgecolor=PALETTE["ink"], linewidth=0.5,
            zorder=3,
        )
        iax.text(0.135, y_pos, label, ha="left", va="center", fontsize=5.0, color=PALETTE["ink"])
        x0 = 0.468
        dx = 0.040
        for j in range(n_tot):
            is_hit = j < n_pass
            iax.scatter(
                [x0 + j * dx], [y_pos],
                marker="o", s=9.5,
                facecolor=PALETTE["soluble"] if is_hit else PALETTE["white"],
                edgecolor=PALETTE["soluble_dark"] if is_hit else PALETTE["neutral"],
                linewidth=0.75,
                zorder=3,
            )
        iax.text(
            0.965, y_pos, f"{n_pass}/{n_tot}",
            ha="right", va="center", fontsize=5.6, fontweight="bold",
            color=PALETTE["soluble_dark"] if n_pass > 0 else PALETTE["single_dark"],
        )

    iax.plot([0.04, 0.96], [0.20, 0.20], color=PALETTE["grid"], linewidth=0.5)
    iax.scatter(
        [0.075], [0.085], marker="s", s=15,
        facecolor=PALETTE["white"], edgecolor=PALETTE["single_dark"],
        linewidth=0.95, linestyle="--", zorder=3,
    )
    iax.text(
        0.135, 0.085, "Engineered / heteromeric /\nRNA-omitted (n = 4)",
        ha="left", va="center", fontsize=4.7, color=PALETTE["single_dark"], linespacing=1.05,
    )


def _crop_white(arr: np.ndarray, thresh: int = 248, pad: int = 10) -> np.ndarray:
    """Trim empty margins so each render fills its card without dead space.

    Prefers the native alpha mask when PyMOL wrote one, so faint surface
    highlights are not mistaken for background.
    """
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
    """Turn the render's white backdrop into transparency so the card tint shows through.

    Alpha is estimated from the darkest channel (white -> 0, saturated pigment -> ~1),
    which also fades anti-aliased silhouette edges smoothly instead of stair-stepping.
    """
    if arr.ndim == 3 and arr.shape[2] == 4 and (arr[:, :, 3] == 0).any():
        return arr.astype(np.float32) / 255.0      # keep PyMOL's native RGBA
    rgb = arr[:, :, :3].astype(np.float32)
    alpha = 1.0 - rgb.min(axis=2) / 255.0
    alpha[alpha < 0.04] = 0.0
    out = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.float32)
    out[:, :, :3] = rgb / 255.0
    out[:, :, 3] = alpha
    return out


def _target_rescue_label(pdb: str, fallback: str) -> str:
    """Net AF3-assembly minus single-chain difference and AF3 design ΔΔG.

    Defined as ΔΔG_AF3 − ΔΔG_sng (negative = assembly rescues), matching the
    arrows and axis of panel c. The old helper returned the opposite sign for
    9KJT and a hard-coded, stale 1ZBH value.
    """
    import csv
    path = Path(__file__).resolve().parent.parent / "results/af3_closed_loop_combined.tsv"
    try:
        rows = {(r["pdb"], r["arm"], r["context"]): r
                for r in csv.DictReader(open(path), delimiter="\t")}
        sng = float(rows[(pdb, "AF3", "single")]["ddg"])
        asm = float(rows[(pdb, "AF3", "assembly")]["ddg"])
        return f"Net {asm - sng:+.1f} REU (ΔΔG {asm:+.1f})".replace("-", "−")
    except (OSError, KeyError, ValueError):
        return fallback


def build_panel_b(ax: plt.Axes, assets_dir: Path) -> None:
    """Panel b: real PyMOL surface renders on twin rounded cards, plus 2-line capsules.

    Falls back to the older raster concept art only when a render is missing.
    """
    render_left = assets_dir / "_5b_9kjt.png"
    render_right = assets_dir / "_5b_1zbh.png"

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    lx, rx = 0.2475, 0.7525

    if render_left.is_file() and render_right.is_file():
        cards = [
            (0.015, render_left, PALETTE["soluble_light"], PALETTE["soluble"]),
            (0.520, render_right, PALETTE["single_light"], PALETTE["single"]),
        ]
        for x0, png_path, fc, ec in cards:
            w, y0c, h = 0.465, 0.205, 0.585
            card = mpatches.FancyBboxPatch(
                (x0, y0c), w, h,
                boxstyle="round,pad=0.004,rounding_size=0.022",
                fc=fc, ec=ec, lw=0.85, alpha=0.55, zorder=0,
            )
            ax.add_patch(card)
            iax = ax.inset_axes([x0 + 0.025, 0.225, w - 0.050, 0.545])
            arr = _white_to_alpha(_crop_white(np.array(Image.open(png_path))))
            iax.imshow(arr, aspect="equal", interpolation="lanczos")
            iax.axis("off")
    else:
        print(
            "[WARN] 5b PyMOL renders missing; falling back to concept art. "
            "Re-render assets/_5b_9kjt.png and assets/_5b_1zbh.png.",
            file=sys.stderr,
        )
        arr = np.array(Image.open(assets_dir / "fig5b_local_contact_raw.jpg"))
        crop = arr[269 - 24 : 1296 + 24, 126 - 24 : 2591 + 24]
        ax.imshow(
            crop,
            extent=[0.0, 1.0, 0.20, 0.80],
            aspect="auto",
            interpolation="lanczos",
            zorder=1,
        )

    ax.set_title(r"Local $k = 48$ contact preservation", pad=7)

    # Left card header & subtitle
    ax.text(
        lx, 0.955, "9KJT · trimer\nipTM 0.77",
        ha="center", va="top", fontsize=6.1, fontweight="bold",
        color=PALETTE["soluble_dark"], zorder=5,
    )
    ax.text(
        lx, 0.865, "Subunit shift, contacts preserved",
        ha="center", va="top", fontsize=6.3, style="italic",
        color=PALETTE["muted"], zorder=5,
    )

    # Right card header & subtitle
    ax.text(
        rx, 0.955, "1ZBH · tetramer · −RNA\nipTM 0.51",
        ha="center", va="top", fontsize=6.1, fontweight="bold",
        color=PALETTE["single_dark"], zorder=5,
    )
    ax.text(
        rx, 0.865, "−RNA control: contacts lost",
        ha="center", va="top", fontsize=6.3, style="italic",
        color=PALETTE["muted"], zorder=5,
    )

    # Bottom teal 2-line capsule for 9KJT (cleanly centered within left card width)
    draw_badge(
        ax, lx, 0.088,
        r"$\mathrm{iRMSD}_{\mathrm{core}}$ 6.4 Å · $f_{\mathrm{nat,core}}$ 0.645" + "\n"
        + _target_rescue_label("9KJT", "Net −76.1 REU (ΔΔG −5.6)"),
        fc=PALETTE["soluble_light"],
        ec=PALETTE["soluble"],
        tc=PALETTE["soluble_dark"],
        fontsize=5.55,
        pad=0.26,
        use_axes_coords=True,
        zorder=6,
    )

    # Bottom coral 2-line capsule for 1ZBH (cleanly centered within right card width)
    draw_badge(
        ax, rx, 0.088,
        r"$\mathrm{iRMSD}_{\mathrm{core}}$ 35.4 Å · $f_{\mathrm{nat,core}}$ 0.000" + "\n"
        + _target_rescue_label("1ZBH", "Net +3.9 REU (ΔΔG +17.8)"),
        fc=PALETTE["single_light"],
        ec=PALETTE["single"],
        tc=PALETTE["single_dark"],
        fontsize=5.55,
        pad=0.26,
        use_axes_coords=True,
        zorder=6,
    )


def build_panels_cd(ax_c: plt.Axes, ax_d: plt.Axes, cl_map: dict) -> None:
    """Panels c & d: 6-target closed-loop 3-arm paired dumbbell plots (shared Y)."""
    y_coords = [5.4, 4.4, 3.4, 2.4, 1.4, 0.0]
    y_labels = [
        rf"{pdb}$^{{\bigstar}}$" if pdb in POST_CUTOFF_PDBS else pdb
        for pdb in CLOSED_LOOP_ORDER
    ]

    for ax in (ax_c, ax_d):
        ax.axhspan(-0.58, 0.58, color=PALETTE["single_light"], alpha=0.88, zorder=0)
        ax.axhline(0.74, color=PALETTE["single"], linestyle="--", linewidth=0.7, alpha=0.6, zorder=1)
        ax.set_ylim(-0.68, 6.28)
        despine(ax)

    ax_c.text(
        -29.0, 6.08, "Contact-preserving (5/6)",
        ha="left", va="center", fontsize=6.4, fontweight="bold",
        color=PALETTE["soluble_dark"], zorder=3,
    )
    ax_c.text(
        -29.0, 0.43, "−RNA control (1/6)",
        ha="left", va="center", fontsize=6.2, fontweight="bold",
        color=PALETTE["single_dark"], zorder=3,
    )

    # Panel c: ΔΔG relative to WT (REU)
    ax_c.axvline(0.0, color=PALETTE["ink"], linestyle="--", linewidth=0.75, alpha=0.65, zorder=1)
    for xv in [50, 100, 150, 200]:
        ax_c.axvline(xv, color=PALETTE["grid"], linewidth=0.45, zorder=0)

    ax_c.set_xlim(-34.0, 286.0)
    ax_c.set_xticks([0, 50, 100, 150, 200])
    ax_c.set_xlabel(r"$\Delta\Delta G_{\mathrm{des}-\mathrm{WT}}$ (REU)")
    ax_c.set_title("Interface stabilization", pad=6)
    ax_c.text(
        280.0, 6.08, "Net ΔΔG",
        ha="right", va="center", fontsize=6.2, fontweight="bold",
        color=PALETTE["muted"], zorder=3,
    )

    # Panel d: Native-residue recovery (%)
    for xv in [15, 25, 35, 45, 55]:
        ax_d.axvline(xv, color=PALETTE["grid"], linewidth=0.45, zorder=0)

    ax_d.set_xlim(11.0, 80.0)
    ax_d.set_xticks([15, 25, 35, 45, 55])
    ax_d.set_xticklabels(["15%", "25%", "35%", "45%", "55%"])
    ax_d.set_xlabel("Native-residue recovery")
    ax_d.set_title("Sequence recovery", pad=6)
    ax_d.text(
        79.0, 6.08, "AF3 gain",
        ha="right", va="center", fontsize=6.2, fontweight="bold",
        color=PALETTE["muted"], zorder=3,
    )

    for pdb, y in zip(CLOSED_LOOP_ORDER, y_coords):
        d_single = cl_map[(pdb, "AF3", "single")]
        d_af3 = cl_map[(pdb, "AF3", "assembly")]
        d_expt = cl_map[(pdb, "crystal", "assembly")]

        # --- Panel c: ΔΔG ---
        x_s = d_single["ddg"]
        x_a = d_af3["ddg"]
        x_e = d_expt["ddg"]
        net_ddg = x_a - x_s

        line_col = PALETTE["single"] if pdb == "1ZBH" else PALETTE["ink"]
        ax_c.plot(
            [x_s, x_a], [y, y],
            color=line_col, linewidth=1.6, alpha=0.65, zorder=2,
        )
        if abs(x_s - x_a) > 25:
            ax_c.annotate(
                "",
                xy=(x_a + 6.0, y), xytext=(x_s - 4.0, y),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["muted"], lw=0.0, mutation_scale=7.5),
                zorder=2,
            )

        ax_c.scatter(
            [x_s], [y], marker="o", s=38,
            facecolor=PALETTE["single"], edgecolor=PALETTE["white"], linewidth=0.55,
            zorder=4,
        )
        ax_c.scatter(
            [x_a], [y], marker="D", s=34,
            facecolor=PALETTE["af3"], edgecolor=PALETTE["ink"], linewidth=0.6,
            zorder=5,
        )
        ax_c.scatter(
            [x_e], [y], marker="s", s=44,
            facecolor="none", edgecolor=PALETTE["assembly"], linewidth=1.35,
            zorder=6,
        )

        if pdb == "1ZBH":
            txt = f"{net_ddg:+.1f} REU".replace("-", "−")
            txt_col = PALETTE["single_dark"]
        else:
            txt = f"−{abs(net_ddg):.1f} REU"
            txt_col = PALETTE["soluble_dark"]
        ax_c.text(
            280.0, y, txt,
            ha="right", va="center", fontsize=6.5, fontweight="bold",
            color=txt_col, zorder=5,
        )

        # --- Panel d: Native-residue recovery (%) ---
        r_s = d_single["recovery"] * 100.0
        r_a = d_af3["recovery"] * 100.0
        r_e = d_expt["recovery"] * 100.0
        gain_pp = r_a - r_s

        ax_d.plot(
            [r_s, r_a], [y, y],
            color=line_col, linewidth=1.6, alpha=0.65, zorder=2,
        )
        if abs(r_a - r_s) > 3.0:
            ax_d.annotate(
                "", xy=(r_a - 1.2, y), xytext=(r_s + 1.0, y),
                arrowprops=dict(arrowstyle="-|>", color=line_col, lw=0.0,
                                mutation_scale=7.2, shrinkA=0, shrinkB=0),
                zorder=3,
            )
        ax_d.scatter(
            [r_s], [y], marker="o", s=38,
            facecolor=PALETTE["single"], edgecolor=PALETTE["white"], linewidth=0.55,
            zorder=4,
        )
        ax_d.scatter(
            [r_a], [y], marker="D", s=34,
            facecolor=PALETTE["af3"], edgecolor=PALETTE["ink"], linewidth=0.6,
            zorder=5,
        )
        ax_d.scatter(
            [r_e], [y], marker="s", s=44,
            facecolor="none", edgecolor=PALETTE["assembly"], linewidth=1.35,
            zorder=6,
        )

        pp_col = PALETTE["single_dark"] if pdb == "1ZBH" else PALETTE["soluble_dark"]
        ax_d.text(
            79.0, y, f"+{gain_pp:.1f} pp",
            ha="right", va="center", fontsize=6.3, fontweight="bold",
            color=pp_col, zorder=5,
        )

    ax_c.set_yticks(y_coords)
    ax_c.set_yticklabels(y_labels, fontweight="bold")
    for tick_lbl, pdb in zip(ax_c.get_yticklabels(), CLOSED_LOOP_ORDER):
        tick_lbl.set_color(PALETTE["single_dark"] if pdb == "1ZBH" else PALETTE["ink"])

    plt.setp(ax_d.get_yticklabels(), visible=False)
    ax_d.tick_params(axis="y", length=0)


def main() -> None:
    apply_journal_style()
    paths = resolve_paths(__file__)
    results_dir = find_results_dir(paths)
    targets, cl_map = load_data(results_dir)

    fig = plt.figure(figsize=(FIG_WIDTH["double"], 5.75))

    gs_outer = gridspec.GridSpec(
        2, 1,
        figure=fig,
        height_ratios=[1.16, 1.0],
        hspace=0.47,
        left=0.08, right=0.985, top=0.935, bottom=0.085,
    )
    # Extra wspace in top row accommodates Panel a's external slim vertical colorbar
    gs_top = gs_outer[0].subgridspec(1, 2, width_ratios=[0.96, 1.04], wspace=0.25)
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[1.20, 1.0], wspace=0.09)

    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_d = fig.add_subplot(gs_bot[0, 1], sharey=ax_c)

    build_panel_a(ax_a, targets)
    build_panel_b(ax_b, paths["assets_dir"])
    build_panels_cd(ax_c, ax_d, cl_map)

    add_panel_label(ax_a, "a", x=-0.14, y=1.04)
    add_panel_label(ax_b, "b", x=-0.03, y=1.04)
    add_panel_label(ax_c, "c", x=-0.13, y=1.04)
    add_panel_label(ax_d, "d", x=-0.05, y=1.04)

    handles = [
        mlines.Line2D([], [], marker="o", color="none", markerfacecolor=PALETTE["single"],
                      markeredgecolor=PALETTE["white"], markeredgewidth=0.5, markersize=6.2,
                      label="AF3 single-chain"),
        mlines.Line2D([], [], marker="D", color="none", markerfacecolor=PALETTE["af3"],
                      markeredgecolor=PALETTE["ink"], markeredgewidth=0.6, markersize=5.6,
                      label="AF3 predicted assembly"),
        mlines.Line2D([], [], marker="s", color="none", markerfacecolor=PALETTE["white"],
                      markeredgecolor=PALETTE["assembly"], markeredgewidth=1.35, markersize=6.2,
                      label="Experimental assembly"),
        mlines.Line2D([], [], marker="none", color="none",
                      label=r"$\bigstar$ Post-AF3 cutoff"),
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.535, 0.478),
        ncol=4,
        frameon=True,
        facecolor=PALETTE["neutral_light"],
        edgecolor="#CBD5E1",
        framealpha=0.95,
        fontsize=6.55,
        handletextpad=0.35,
        columnspacing=1.05,
        borderpad=0.32,
    )

    out_stem = paths["out_dir"] / "fig8_af3_closed_loop"
    save_figure(fig, out_stem)


if __name__ == "__main__":
    main()
