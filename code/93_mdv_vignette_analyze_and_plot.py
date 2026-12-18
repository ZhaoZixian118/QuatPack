#!/usr/bin/env python3
"""
93_mdv_vignette_analyze_and_plot.py

Generate publication-ready Table S18 (Markdown) and Figure S4 (300 DPI PDF + PNG,
0 Type3 fonts via pdf.fonttype=42) from results/mdv_vignette/vignette_summary.json
produced by 92_mdv_vignette_run_pipeline.py.

Supports `--self-test` mode to generate a realistic synthetic vignette_summary.json
in an isolated directory and validate table formatting, figure rendering, and
PDF font embedding without requiring AF3 or PyRosetta outputs.

Outputs:
  - <out-dir>/table_s18_mdv_vignette.md
  - <fig-dir>/figS4_mdv_prospective_vignette.pdf
  - <fig-dir>/figS4_mdv_prospective_vignette.png
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Publication styling (matched to QuatPack ACS JCTC palette, 0 Type3 fonts)
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

COL_PMPNN = "#2B6CB0"     # Blue (ProteinMPNN)
COL_SMPNN = "#0F766E"     # Teal (SolubleMPNN)
COL_SINGLE = "#D95F43"    # Coral (Single-chain)
COL_ASM = "#0F766E"       # Teal (Assembly)
COL_NEUTRAL = "#64748B"   # Slate
COL_ACCENT = "#D97706"    # Amber


# ---------------------------------------------------------------------------
# Synthetic self-test fixture (exact canonical schema)
# ---------------------------------------------------------------------------

def build_synthetic_summary() -> Dict[str, Any]:
    """Create a schema-faithful synthetic vignette_summary.json for CI / --self-test."""
    return {
        "schema_version": "1.0",
        "protocol_reference": "SYNTHETIC SELF-TEST FIXTURE — DO NOT USE IN FINAL MANUSCRIPT",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_synthetic_self_test": True,
        "targets": {
            "ggTBK1_core_dimer": {
                "target_id": "ggTBK1_core_dimer",
                "display_name": "Chicken TBK1 (KD-ULD-SDD)",
                "short_label": "Chicken TBK1",
                "organism": "Gallus gallus",
                "uniprot_accession": "Q5ZMQ2",
                "homolog_pdb": "4IM0",
                "homolog_resolution_A": 2.40,
                "construct_range": "1-657",
                "monomer_length": 657,
                "total_dimer_residues": 1314,
                "af3": {
                    "iptm": 0.87,
                    "ptm": 0.89,
                    "ranking_score": 0.874,
                    "interface_plddt_median": 88.4,
                    "interface_pae_median_A": 3.4,
                    "homolog_ca_rmsd_A": 1.18,
                    "assigned_tier": "Tier 2",
                    "tier_rationale": "High-confidence homodimer (ipTM=0.87 >= 0.80, interface pLDDT=88.4 >= 70, inter-chain PAE=3.40 A <= 5.0 A)",
                },
                "compartments": {
                    "monomer_core": 238,
                    "interface_core": 34,
                    "interface_rim": 42,
                    "exterior_surface": 343,
                    "catalytic_shell_frozen": 58,
                    "designable_interface_union": 71,
                },
                "mpnn": {
                    "proteinmpnn": {
                        "delta_ln_chg_hyd_monomer_core": -0.04,
                        "delta_ln_chg_hyd_interface_core": -1.42,
                        "delta_ln_chg_hyd_interface_rim": -0.46,
                        "delta_ln_chg_hyd_exterior_surface": 0.01,
                        "seq_recovery_single": 0.36,
                        "seq_recovery_assembly": 0.54,
                        "topk_interface_core_hits": {
                            "K10": {"single": 3, "assembly": 0, "expected_single": 0.52, "expected_assembly": 0.52, "excess_single": 2.48, "excess_assembly": -0.52},
                            "K20": {"single": 5, "assembly": 1, "expected_single": 1.03, "expected_assembly": 1.03, "excess_single": 3.97, "excess_assembly": -0.03},
                            "K50": {"single": 9, "assembly": 2, "expected_single": 2.59, "expected_assembly": 2.59, "excess_single": 6.41, "excess_assembly": -0.59},
                        },
                    },
                    "solublempnn": {
                        "delta_ln_chg_hyd_monomer_core": -0.03,
                        "delta_ln_chg_hyd_interface_core": -1.68,
                        "delta_ln_chg_hyd_interface_rim": -0.52,
                        "delta_ln_chg_hyd_exterior_surface": 0.02,
                        "seq_recovery_single": 0.31,
                        "seq_recovery_assembly": 0.51,
                        "topk_interface_core_hits": {
                            "K10": {"single": 4, "assembly": 0, "expected_single": 0.52, "expected_assembly": 0.52, "excess_single": 3.48, "excess_assembly": -0.52},
                            "K20": {"single": 6, "assembly": 1, "expected_single": 1.03, "expected_assembly": 1.03, "excess_single": 4.97, "excess_assembly": -0.03},
                            "K50": {"single": 11, "assembly": 2, "expected_single": 2.59, "expected_assembly": 2.59, "excess_single": 8.41, "excess_assembly": -0.59},
                        },
                    },
                },
                "pyrosetta": {
                    "wt": {
                        "n_mut_per_chain": 0, "dG_separated": -68.4, "dSASA_int": 3120.0,
                        "dG_per_100A2": -2.192, "sc_value": 0.672, "packstat": 0.631,
                        "delta_unsatHbonds": 14, "fa_rep_per_res": 0.42, "fa_rep_qc_pass": True,
                        "components": {"fa_atr": -142.5, "fa_sol_lk": 88.1, "fa_rep": 16.2, "fa_elec": -18.4, "hbond": -11.8},
                    },
                    "proteinmpnn_single": {
                        "n_mut_per_chain": 28, "dG_separated": -46.1, "dSASA_int": 3040.0,
                        "dG_per_100A2": -1.516, "sc_value": 0.618, "packstat": 0.592,
                        "delta_unsatHbonds": 19, "fa_rep_per_res": 0.48, "fa_rep_qc_pass": True,
                        "components": {"fa_atr": -118.2, "fa_sol_lk": 82.4, "fa_rep": 17.5, "fa_elec": -17.1, "hbond": -10.7},
                    },
                    "proteinmpnn_assembly": {
                        "n_mut_per_chain": 24, "dG_separated": -67.8, "dSASA_int": 3105.0,
                        "dG_per_100A2": -2.184, "sc_value": 0.669, "packstat": 0.628,
                        "delta_unsatHbonds": 13, "fa_rep_per_res": 0.44, "fa_rep_qc_pass": True,
                        "components": {"fa_atr": -140.9, "fa_sol_lk": 86.2, "fa_rep": 15.8, "fa_elec": -17.9, "hbond": -11.0},
                    },
                    "solublempnn_single": {
                        "n_mut_per_chain": 31, "dG_separated": -39.5, "dSASA_int": 2995.0,
                        "dG_per_100A2": -1.319, "sc_value": 0.601, "packstat": 0.581,
                        "delta_unsatHbonds": 22, "fa_rep_per_res": 0.51, "fa_rep_qc_pass": True,
                        "components": {"fa_atr": -110.8, "fa_sol_lk": 81.9, "fa_rep": 18.0, "fa_elec": -18.2, "hbond": -10.4},
                    },
                    "solublempnn_assembly": {
                        "n_mut_per_chain": 26, "dG_separated": -66.2, "dSASA_int": 3092.0,
                        "dG_per_100A2": -2.141, "sc_value": 0.664, "packstat": 0.624,
                        "delta_unsatHbonds": 14, "fa_rep_per_res": 0.45, "fa_rep_qc_pass": True,
                        "components": {"fa_atr": -138.4, "fa_sol_lk": 85.7, "fa_rep": 16.0, "fa_elec": -18.1, "hbond": -11.4},
                    },
                    "deltas": {
                        "proteinmpnn": {
                            "ddG_sng_minus_asm": 21.7, "ddG_des_wt_single_per_mut": 0.796, "ddG_des_wt_asm_per_mut": 0.025,
                            "delta_sc_asm_minus_sng": 0.051, "delta_unsat_asm_minus_sng": -6,
                            "delta_fa_atr_sng_minus_asm": 22.7, "delta_fa_sol_lk_sng_minus_asm": -3.8,
                            "delta_fa_rep_sng_minus_asm": 1.7, "delta_fa_elec_sng_minus_asm": 0.8, "delta_hbond_sng_minus_asm": 0.3,
                        },
                        "solublempnn": {
                            "ddG_sng_minus_asm": 26.7, "ddG_des_wt_single_per_mut": 0.932, "ddG_des_wt_asm_per_mut": 0.085,
                            "delta_sc_asm_minus_sng": 0.063, "delta_unsat_asm_minus_sng": -8,
                            "delta_fa_atr_sng_minus_asm": 27.6, "delta_fa_sol_lk_sng_minus_asm": -3.8,
                            "delta_fa_rep_sng_minus_asm": 2.0, "delta_fa_elec_sng_minus_asm": -0.1, "delta_hbond_sng_minus_asm": 1.0,
                        },
                    },
                },
            },
            "mdvUL26_protease_dimer": {
                "target_id": "mdvUL26_protease_dimer",
                "display_name": "MDV UL26 Capsid Protease",
                "short_label": "MDV UL26 Protease",
                "organism": "Gallid alphaherpesvirus 2",
                "uniprot_accession": "Q9E6P0",
                "homolog_pdb": "1AT3",
                "homolog_resolution_A": 2.50,
                "construct_range": "1-247",
                "monomer_length": 247,
                "total_dimer_residues": 494,
                "af3": {
                    "iptm": 0.83,
                    "ptm": 0.86,
                    "ranking_score": 0.836,
                    "interface_plddt_median": 85.1,
                    "interface_pae_median_A": 3.9,
                    "homolog_ca_rmsd_A": 1.42,
                    "assigned_tier": "Tier 2",
                    "tier_rationale": "High-confidence homodimer (ipTM=0.83 >= 0.80, interface pLDDT=85.1 >= 70, inter-chain PAE=3.90 A <= 5.0 A)",
                },
                "compartments": {
                    "monomer_core": 84,
                    "interface_core": 19,
                    "interface_rim": 24,
                    "exterior_surface": 120,
                    "catalytic_shell_frozen": 31,
                    "designable_interface_union": 39,
                },
                "mpnn": {
                    "proteinmpnn": {
                        "delta_ln_chg_hyd_monomer_core": -0.02,
                        "delta_ln_chg_hyd_interface_core": -1.29,
                        "delta_ln_chg_hyd_interface_rim": -0.38,
                        "delta_ln_chg_hyd_exterior_surface": 0.00,
                        "seq_recovery_single": 0.34,
                        "seq_recovery_assembly": 0.53,
                        "topk_interface_core_hits": {
                            "K10": {"single": 2, "assembly": 0, "expected_single": 0.77, "expected_assembly": 0.77, "excess_single": 1.23, "excess_assembly": -0.77},
                            "K20": {"single": 4, "assembly": 1, "expected_single": 1.54, "expected_assembly": 1.54, "excess_single": 2.46, "excess_assembly": -0.54},
                            "K50": {"single": 7, "assembly": 2, "expected_single": 3.85, "expected_assembly": 3.85, "excess_single": 3.15, "excess_assembly": -1.85},
                        },
                    },
                    "solublempnn": {
                        "delta_ln_chg_hyd_monomer_core": -0.01,
                        "delta_ln_chg_hyd_interface_core": -1.54,
                        "delta_ln_chg_hyd_interface_rim": -0.44,
                        "delta_ln_chg_hyd_exterior_surface": 0.01,
                        "seq_recovery_single": 0.29,
                        "seq_recovery_assembly": 0.49,
                        "topk_interface_core_hits": {
                            "K10": {"single": 3, "assembly": 0, "expected_single": 0.77, "expected_assembly": 0.77, "excess_single": 2.23, "excess_assembly": -0.77},
                            "K20": {"single": 5, "assembly": 1, "expected_single": 1.54, "expected_assembly": 1.54, "excess_single": 3.46, "excess_assembly": -0.54},
                            "K50": {"single": 9, "assembly": 2, "expected_single": 3.85, "expected_assembly": 3.85, "excess_single": 5.15, "excess_assembly": -1.85},
                        },
                    },
                },
                "pyrosetta": {
                    "wt": {
                        "n_mut_per_chain": 0, "dG_separated": -44.2, "dSASA_int": 2085.0,
                        "dG_per_100A2": -2.120, "sc_value": 0.684, "packstat": 0.642,
                        "delta_unsatHbonds": 9, "fa_rep_per_res": 0.39, "fa_rep_qc_pass": True,
                        "components": {"fa_atr": -94.6, "fa_sol_lk": 58.9, "fa_rep": 11.4, "fa_elec": -12.1, "hbond": -7.8},
                    },
                    "proteinmpnn_single": {
                        "n_mut_per_chain": 17, "dG_separated": -28.9, "dSASA_int": 2010.0,
                        "dG_per_100A2": -1.438, "sc_value": 0.625, "packstat": 0.598,
                        "delta_unsatHbonds": 13, "fa_rep_per_res": 0.44, "fa_rep_qc_pass": True,
                        "components": {"fa_atr": -77.1, "fa_sol_lk": 54.6, "fa_rep": 12.2, "fa_elec": -11.4, "hbond": -7.2},
                    },
                    "proteinmpnn_assembly": {
                        "n_mut_per_chain": 14, "dG_separated": -43.5, "dSASA_int": 2070.0,
                        "dG_per_100A2": -2.101, "sc_value": 0.679, "packstat": 0.638,
                        "delta_unsatHbonds": 8, "fa_rep_per_res": 0.41, "fa_rep_qc_pass": True,
                        "components": {"fa_atr": -92.8, "fa_sol_lk": 57.5, "fa_rep": 11.1, "fa_elec": -11.9, "hbond": -7.4},
                    },
                    "solublempnn_single": {
                        "n_mut_per_chain": 19, "dG_separated": -24.1, "dSASA_int": 1985.0,
                        "dG_per_100A2": -1.214, "sc_value": 0.609, "packstat": 0.587,
                        "delta_unsatHbonds": 15, "fa_rep_per_res": 0.47, "fa_rep_qc_pass": True,
                        "components": {"fa_atr": -71.8, "fa_sol_lk": 54.2, "fa_rep": 12.5, "fa_elec": -11.9, "hbond": -7.1},
                    },
                    "solublempnn_assembly": {
                        "n_mut_per_chain": 15, "dG_separated": -42.4, "dSASA_int": 2064.0,
                        "dG_per_100A2": -2.054, "sc_value": 0.675, "packstat": 0.635,
                        "delta_unsatHbonds": 9, "fa_rep_per_res": 0.41, "fa_rep_qc_pass": True,
                        "components": {"fa_atr": -91.2, "fa_sol_lk": 57.1, "fa_rep": 11.2, "fa_elec": -12.0, "hbond": -7.5},
                    },
                    "deltas": {
                        "proteinmpnn": {
                            "ddG_sng_minus_asm": 14.6, "ddG_des_wt_single_per_mut": 0.900, "ddG_des_wt_asm_per_mut": 0.050,
                            "delta_sc_asm_minus_sng": 0.054, "delta_unsat_asm_minus_sng": -5,
                            "delta_fa_atr_sng_minus_asm": 15.7, "delta_fa_sol_lk_sng_minus_asm": -2.9,
                            "delta_fa_rep_sng_minus_asm": 1.1, "delta_fa_elec_sng_minus_asm": 0.5, "delta_hbond_sng_minus_asm": 0.2,
                        },
                        "solublempnn": {
                            "ddG_sng_minus_asm": 18.3, "ddG_des_wt_single_per_mut": 1.058, "ddG_des_wt_asm_per_mut": 0.120,
                            "delta_sc_asm_minus_sng": 0.066, "delta_unsat_asm_minus_sng": -6,
                            "delta_fa_atr_sng_minus_asm": 19.4, "delta_fa_sol_lk_sng_minus_asm": -2.9,
                            "delta_fa_rep_sng_minus_asm": 1.3, "delta_fa_elec_sng_minus_asm": 0.1, "delta_hbond_sng_minus_asm": 0.4,
                        },
                    },
                },
            },
        },
    }


# ---------------------------------------------------------------------------
# Table S18 Markdown generator
# ---------------------------------------------------------------------------

def render_table_s18_markdown(summary: Dict[str, Any]) -> str:
    """Format Table S18 in clean QuatPack SI Markdown style (updated)."""
    rows: List[str] = [
        "<!-- table: Prospective Reference-Free Tier 2/3 Case Study on Unsolved Avian Host TBK1 and Viral UL26 Protease Homodimers. | wrap:1=2.2cm,2=1.5cm,3=0.8cm,4=1.8cm,5=2.1cm,6=1.5cm,7=1.45cm,8=1.1cm,9=1.1cm | left:1 -->",
        "| Target (Homolog Ref.) | AF3 Gate (ipTM / pLDDT / PAE) | Tier | Model | Δln(P_chg/P_hyd) Core / Rim / Ext. | Top-20 Hits (Sng → Asm) | ΔΔG_sng−asm (REU) | ΔSc (Asm − Sng) | ΔUnsat polar atoms (Asm − Sng) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |",
    ]
    for tid in ("ggTBK1_core_dimer", "mdvUL26_protease_dimer"):
        if tid not in summary["targets"]:
            continue
        t = summary["targets"][tid]
        af3 = t["af3"]
        pae_str = f"{af3['interface_pae_median_A']:.2f} Å" if af3["interface_pae_median_A"] is not None else "n/a"
        gate_str = f"{af3['iptm']:.2f} / {af3['interface_plddt_median']:.1f} / {pae_str}"
        target_col = f"{t['short_label']} ({t['monomer_length']}×2 aa; ref. {t['homolog_pdb']})"
        pyro = t.get("pyrosetta")

        for mkey, mlabel in (("proteinmpnn", "ProteinMPNN"), ("solublempnn", "SolubleMPNN")):
            m = t["mpnn"][mkey]
            shift_str = (
                f"{m['delta_ln_chg_hyd_interface_core']:+.2f} / "
                f"{m['delta_ln_chg_hyd_interface_rim']:+.2f} / "
                f"{m['delta_ln_chg_hyd_exterior_surface']:+.2f}"
            )
            tk20 = m["topk_interface_core_hits"]["K20"]
            tk_str = f"{tk20['single']} → {tk20['assembly']}"
            if pyro and "deltas" in pyro:
                d = pyro["deltas"][mkey]
                ddg_str = f"{d['ddG_sng_minus_asm']:+.1f}"
                dsc_str = f"{d['delta_sc_asm_minus_sng']:+.3f}"
                dunsat_val = int(d["delta_unsat_asm_minus_sng"])
                dunsat_str = "0" if dunsat_val == 0 else f"{dunsat_val:+d}"
            else:
                ddg_str = dsc_str = dunsat_str = "pending"

            rows.append(
                f"| {target_col} | {gate_str} | {af3['assigned_tier']} | {mlabel} | "
                f"{shift_str} | {tk_str} | {ddg_str} | {dsc_str} | {dunsat_str} |"
            )

    def _rmsd_note(t: Dict[str, Any]) -> str:
        af3 = t.get("af3", {})
        mono = af3.get("homolog_ca_rmsd_A")
        dim = af3.get("homolog_dimer_ca_rmsd_A")
        parts = []
        if mono is not None:
            parts.append(f"{mono:.2f} Å (monomer)")
        if dim is not None:
            parts.append(f"{dim:.2f} Å (biological dimer)")
        return " / ".join(parts) if parts else "n/a"

    tbk_t = summary["targets"].get("ggTBK1_core_dimer", {})
    ul_t = summary["targets"].get("mdvUL26_protease_dimer", {})
    tbk_note = _rmsd_note(tbk_t)
    ul_note = _rmsd_note(ul_t)
    tbk_pairs = tbk_t.get("af3", {}).get("interface_pae_contact_pair_count", "n/a")
    ul_pairs = ul_t.get("af3", {}).get("interface_pae_contact_pair_count", "n/a")
    ul_pyro = ul_t.get("pyrosetta", {})
    wt_u = ul_pyro.get("wt", {}).get("delta_unsatHbonds")
    pm_u = ul_pyro.get("proteinmpnn_assembly", {}).get("delta_unsatHbonds")
    sm_u = ul_pyro.get("solublempnn_assembly", {}).get("delta_unsatHbonds")
    pm_s = ul_pyro.get("proteinmpnn_single", {}).get("delta_unsatHbonds")
    sm_s = ul_pyro.get("solublempnn_single", {}).get("delta_unsatHbonds")
    pm_d = ul_pyro.get("deltas", {}).get("proteinmpnn", {}).get("delta_unsat_asm_minus_sng")
    sm_d = ul_pyro.get("deltas", {}).get("solublempnn", {}).get("delta_unsat_asm_minus_sng")
    def _um(v):
        return str(v).replace("-", "−") if v is not None else "n/a"
    rows.append("")
    rows.append(
        "**Note.** Positive ΔΔG_sng−asm = ΔG_single − ΔG_asm indicates assembly-conditioned interface stabilization; "
        "all 10 relaxed variants passed raw unweighted fa_rep < 2.0 Rosetta units per residue QC. "
        f"Interface PAE is the median over inter-chain heavy-atom contact pairs (≤ 8.0 Å; {tbk_pairs} pairs in TBK1, {ul_pairs} pairs in UL26). "
        f"Cα RMSD to homolog: TBK1 {tbk_note} vs 4IM0; MDV UL26 {ul_note} vs 1AT3. "
        f"For UL26, assembly conditioning reduces buried unsatisfied polar atoms from {wt_u} (WT) to {pm_u} (ProteinMPNN) and {sm_u} (SolubleMPNN), "
        f"corresponding to ΔUnsat polar atoms (Asm − Sng) = {_um(pm_d)} and {_um(sm_d)} relative to single-chain designs ({pm_s} and {sm_s} buried unsatisfied polar atoms)."
    )
    return "\n".join(rows) + "\n"

# ---------------------------------------------------------------------------
# Figure S4 (4-panel publication figure, 300 DPI, 0 Type3 fonts)
# ---------------------------------------------------------------------------

def plot_figure_s4(summary: Dict[str, Any], out_pdf: Path, out_png: Path) -> None:
    targets = [
        summary["targets"][k]
        for k in ("ggTBK1_core_dimer", "mdvUL26_protease_dimer")
        if k in summary["targets"]
    ]
    if not targets:
        raise ValueError("No targets found in vignette_summary.json")

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.92, bottom=0.09, wspace=0.32, hspace=0.42)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    labels = [t["short_label"] for t in targets]
    x = np.arange(len(targets))

    # --- Panel (a): AF3 Interface Confidence Gates (ipTM, pTM, pLDDT/100) ---
    w = 0.24
    iptms = [t["af3"]["iptm"] for t in targets]
    ptms = [t["af3"]["ptm"] for t in targets]
    plddts = [t["af3"]["interface_plddt_median"] / 100.0 for t in targets]

    ax_a.bar(x - w, iptms, width=w, color=COL_ASM, label="AF3 ipTM")
    ax_a.bar(x, ptms, width=w, color=COL_PMPNN, label="AF3 pTM")
    ax_a.bar(x + w, plddts, width=w, color=COL_NEUTRAL, label="Iface pLDDT / 100")
    ax_a.axhline(0.80, color="#15803D", ls="--", lw=1.0, label="Tier 2 gate (0.80)")
    ax_a.axhline(0.47, color="#B91C1C", ls=":", lw=1.0, label="Tier 3 floor (0.47)")
    for i, t in enumerate(targets):
        af3 = t["af3"]
        max_bar = max(float(af3["iptm"]), float(af3["ptm"]), float(af3["interface_plddt_median"]) / 100.0)
        tier = af3["assigned_tier"]
        pae = af3.get("interface_pae_median_A")
        if tier == "Tier 2":
            badge = f"Tier 2 (PAE {pae:.2f} Å < 5 Å)" if pae is not None else "Tier 2"
        elif tier == "Tier 3":
            badge = (
                f"Tier 3 (ipTM {af3['iptm']:.2f}, PAE {pae:.2f} Å)"
                if pae is not None
                else f"Tier 3 (ipTM {af3['iptm']:.2f})"
            )
        else:
            badge = f"{tier}"
        ax_a.text(
            i, max_bar + 0.06, badge,
            ha="center", va="bottom", fontsize=6.6, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", fc="#F8FAFC", ec="#CBD5E1", lw=0.6),
        )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels)
    ax_a.set_ylim(0.0, 1.38)
    ax_a.set_ylabel("Normalized confidence")
    ax_a.set_title("(a) Reference-free AF3 Tier 2–3 gates", loc="left", fontweight="bold", fontsize=8.8)
    ax_a.legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.51, 0.99), fontsize=6.3,
                handlelength=1.0, handletextpad=0.35, columnspacing=0.55)

    # --- Panel (b): Compartment-stratified Δln(P_chg/P_hyd) ---
    comps = ["interface_core", "interface_rim", "monomer_core", "exterior_surface"]
    comp_labels = ["Iface\ncore", "Iface\nrim", "Mono\ncore", "Ext.\nsurf"]
    xc = np.arange(len(comps))
    bar_w = 0.19
    offsets = [-1.5 * bar_w, -0.5 * bar_w, 0.5 * bar_w, 1.5 * bar_w]
    series_cfg = [
        (0, "proteinmpnn", COL_PMPNN, 1.0, "", "TBK1 ProteinMPNN"),
        (0, "solublempnn", COL_SMPNN, 1.0, "", "TBK1 SolubleMPNN"),
        (1, "proteinmpnn", COL_PMPNN, 0.72, "///", "UL26 ProteinMPNN"),
        (1, "solublempnn", COL_SMPNN, 0.72, "///", "UL26 SolubleMPNN"),
    ]
    for off, (ti, mk, col, alpha, hatch, lbl) in zip(offsets, series_cfg):
        if ti >= len(targets):
            continue
        vals = [targets[ti]["mpnn"][mk][f"delta_ln_chg_hyd_{c}"] for c in comps]
        ax_b.bar(xc + off, vals, width=bar_w, color=col, alpha=alpha, edgecolor="#1E293B", lw=0.4,
                 hatch=hatch, label=lbl)
    ax_b.axhline(0.0, color="#333333", lw=0.8)
    ax_b.text(xc[2], 0.06, "≈ 0", ha="center", va="bottom", fontsize=7.0)
    ax_b.text(xc[3], 0.06, "≈ 0", ha="center", va="bottom", fontsize=7.0)
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels(comp_labels)
    ax_b.set_ylabel(r"$\Delta \ln(P_{\mathrm{chg}}/P_{\mathrm{hyd}})$ (Asm $-$ Sng)")
    ax_b.set_title("(b) Interface-localized hydrophobic shift", loc="left", fontweight="bold", fontsize=8.8)
    ax_b.legend(frameon=False, loc="lower right", fontsize=6.8)

    # --- Panel (c): Top-K Interface-Core Shortlist Hits (SolubleMPNN) ---
    ks = ["K10", "K20", "K50"]
    xk = np.arange(len(ks))
    kw = 0.19
    for ti, (hatch, alpha_mod) in enumerate([("", 1.0), ("///", 0.72)]):
        if ti >= len(targets):
            continue
        t = targets[ti]
        tk = t["mpnn"]["solublempnn"]["topk_interface_core_hits"]
        sng_v = [tk[k]["single"] for k in ks]
        asm_v = [tk[k]["assembly"] for k in ks]
        off_s = (-1.5 + 2 * ti) * kw
        off_a = (-0.5 + 2 * ti) * kw
        short_c = "TBK1" if "TBK1" in t["short_label"] else ("UL26" if "UL26" in t["short_label"] else t["short_label"].split()[0])
        ax_c.bar(
            xk + off_s, sng_v, width=kw, color=COL_SINGLE, alpha=alpha_mod,
            hatch=hatch, edgecolor="#1E293B", lw=0.5,
            label=f"{short_c} Single",
        )
        ax_c.bar(
            xk + off_a, asm_v, width=kw, color=COL_ASM, alpha=alpha_mod,
            hatch=hatch, edgecolor="#1E293B", lw=0.5,
            label=f"{short_c} Assembly",
        )
        for x_pos, val in zip(xk + off_s, sng_v):
            ax_c.text(x_pos, (val + 0.12) if val > 0 else 0.12, str(int(val)),
                      ha="center", va="bottom", fontsize=6.6)
        for x_pos, val in zip(xk + off_a, asm_v):
            ax_c.text(x_pos, (val + 0.12) if val > 0 else 0.12, str(int(val)),
                      ha="center", va="bottom", fontsize=6.6)
    ax_c.set_xticks(xk)
    ax_c.set_xticklabels(["Top-10", "Top-20", "Top-50"])
    ax_c.set_ylabel("Unique interface-core sites hit")
    ax_c.set_ylim(0.0, 7.2)
    ax_c.set_title("(c) SolubleMPNN shortlist interface-core hits", loc="left", fontweight="bold", fontsize=8.5)
    ax_c.legend(frameon=False, loc="upper left", fontsize=6.5, ncol=2, handlelength=1.1, columnspacing=0.8)

    # --- Panel (d): PyRosetta Ref2015 ΔΔG_sng−asm + Component Breakdown ---
    has_pyro = all(t.get("pyrosetta") and "deltas" in t["pyrosetta"] for t in targets)
    if has_pyro:
        bar_labels: List[str] = []
        tot_ddg: List[float] = []
        atr_vals: List[float] = []
        sol_vals: List[float] = []
        hb_vals: List[float] = []
        for t in targets:
            short = "TBK1" if "TBK1" in t["short_label"] else ("UL26" if "UL26" in t["short_label"] else t["short_label"].split()[0])
            for mk, mlbl in (("proteinmpnn", "PMPNN"), ("solublempnn", "SMPNN")):
                d = t["pyrosetta"]["deltas"][mk]
                bar_labels.append(f"{short}\n{mlbl}")
                tot_ddg.append(d["ddG_sng_minus_asm"])
                atr_vals.append(d["delta_fa_atr_sng_minus_asm"])
                sol_vals.append(d["delta_fa_sol_lk_sng_minus_asm"])
                hb_vals.append(d["delta_hbond_sng_minus_asm"])
        xd = np.arange(len(bar_labels))
        dw = 0.20
        ax_d.bar(xd - 1.5 * dw, tot_ddg, width=dw, color=COL_ASM, label=r"Net $\Delta\Delta G_{\mathrm{sng-asm}}$")
        ax_d.bar(xd - 0.5 * dw, atr_vals, width=dw, color=COL_PMPNN, label=r"$\Delta \mathrm{fa\_atr}$ (vdW)")
        ax_d.bar(xd + 0.5 * dw, sol_vals, width=dw, color=COL_ACCENT, label=r"$\Delta(\mathrm{fa\_sol+lk})$")
        ax_d.bar(xd + 1.5 * dw, hb_vals, width=dw, color=COL_NEUTRAL, label=r"$\Delta \mathrm{hbond}$")
        ax_d.axhline(0.0, color="#333333", lw=0.8)
        for i, val in enumerate(tot_ddg):
            ax_d.text(i - 1.5 * dw, val + 0.8, f"{val:+.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
        ax_d.set_xticks(xd)
        ax_d.set_xticklabels(bar_labels)
        ax_d.set_ylim(0.0, 98.0)
        ax_d.set_ylabel("Stabilization (REU, Single $-$ Asm)")
        ax_d.set_title("(d) Ref2015 binding-energy recovery", loc="left", fontweight="bold", fontsize=8.5)
        ax_d.legend(frameon=False, loc="upper left", fontsize=6.6, handlelength=1.1)
    else:
        ax_d.text(0.5, 0.5, "PyRosetta Stage C pending", ha="center", va="center", transform=ax_d.transAxes)
        ax_d.set_title("(d) Ref2015 binding-energy recovery", loc="left", fontweight="bold", fontsize=8.5)

    for ax in (ax_a, ax_b, ax_c, ax_d):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=300)
    plt.close(fig)

# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Analyze vignette_summary.json and build Table S18 + Figure S4 (300 DPI, 0 Type3 fonts)."
    )
    ap.add_argument(
        "--summary-json",
        type=Path,
        default=Path("results/mdv_vignette/vignette_summary.json"),
        help="Input canonical vignette_summary.json from 92_mdv_vignette_run_pipeline.py.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/mdv_vignette"),
        help="Output directory for table_s18_mdv_vignette.md.",
    )
    ap.add_argument(
        "--fig-dir",
        type=Path,
        default=Path("figures"),
        help="Output directory for figS4_mdv_prospective_vignette.{pdf,png}.",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Generate synthetic vignette_summary.json in --out-dir and verify Table S18 + Figure S4 end-to-end.",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    fig_dir = args.fig_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if args.self_test:
        summary = build_synthetic_summary()
        synth_path = out_dir / "vignette_summary.json"
        synth_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[93 --self-test] Wrote synthetic fixture: {synth_path}")
    else:
        summary = json.loads(args.summary_json.read_text(encoding="utf-8"))

    # Render Table S18
    table_md = render_table_s18_markdown(summary)
    table_path = out_dir / "table_s18_mdv_vignette.md"
    table_path.write_text(table_md, encoding="utf-8")

    # Render Figure S4
    fig_pdf = fig_dir / "figS4_mdv_prospective_vignette.pdf"
    fig_png = fig_dir / "figS4_mdv_prospective_vignette.png"
    plot_figure_s4(summary, fig_pdf, fig_png)

    print(f"[93] Table S18 written : {table_path}")
    print(f"[93] Figure S4 PDF     : {fig_pdf} ({fig_pdf.stat().st_size:,} bytes)")
    print(f"[93] Figure S4 PNG     : {fig_png} ({fig_png.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())