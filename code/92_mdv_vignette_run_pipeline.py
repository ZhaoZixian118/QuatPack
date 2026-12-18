#!/usr/bin/env python3
"""
92_mdv_vignette_run_pipeline.py

End-to-end computational pipeline for the held-out QuatPack Prospective
Reference-Free Tier 2-3 Application Vignette (ggTBK1_core_dimer & mdvUL26_protease_dimer).

Benchmark-derived QuatPack protocol (§2.2-§2.4; see Stage C drift disclosure):
  - Stage A (AF3 Gates & FreeSASA 2.2.1):
      * Parses AF3 Server output (*_model_0.cif, *_summary_confidences_0.json,
        *_full_data_0.json).
      * Converts mmCIF -> clean heavy-atom PDB with sequential 1..L chain A/B numbering.
      * Evaluates QuatPack AF3 Tier gates:
          - Tier 2: homodimer & ipTM >= 0.80 & interface_PAE <= 5.0 A & interface_pLDDT >= 70.0 & dSASA > 0
          - Tier 3: 0.47 <= ipTM < 0.80 (or ipTM >= 0.80 with local PAE 5-8 A)
          - Tier 4: ipTM < 0.47
      * Computes FreeSASA 2.2.1 (Lee-Richards, n_slices=20, probe_radius=1.4 A,
        Tien et al. 2013 THEORETICAL MaxASA) on monomer vs homodimer:
          1. monomer_core     : rSASA_mono < 0.25
          2. interface_core   : rSASA_mono >= 0.25 and rSASA_asm < 0.25
          3. interface_rim    : rSASA_mono >= 0.25 and rSASA_asm >= 0.25 and delta_rSASA > 0.05
          4. exterior_surface : rSASA_mono >= 0.25 and rSASA_asm >= 0.25 and delta_rSASA <= 0.05
      * Symmetrizes interface mask across chains A & B (union), subtracts 8.0 A
        heavy-atom catalytic anchor shell (union across A & B).
  - Stage B (ProteinMPNN v_48_020 & SolubleMPNN solublempnn_v_48_020):
      * Zero-shot conditional log-probabilities under Single-Chain vs Assembly input.
      * Exact QuatPack sets:
          CHARGED_AAS     = {'D', 'E', 'K', 'R'}           (4 AA)
          HYDROPHOBIC_AAS = {'A', 'V', 'L', 'I', 'M', 'F', 'W'}  (7 AA, NO 'Y')
      * Computes delta_ln(P_chg/P_hyd) = r_asm - r_single across all 4 compartments,
        native sequence recovery, and Top-K (K=10, 20, 50) interface-core unique-site
        depletion metrics.
      * Symmetry-tied sequence sampling (T=0.1, seed=37, num_seq=3; pre-specified
        Sample 1 forwarded to PyRosetta) with identical fixed_positions_dict.jsonl
        for chains A & B and 1-element tied_positions_dict.jsonl [{"A":[i],"B":[i]}].
      * Automatic CPU fallback if PyTorch reports unsupported Blackwell sm_120 CUDA arch.
  - Stage C (PyRosetta Ref2015 Energetics & Rigid Decomposition):
      * Flags: -constant_seed -jran 1111 -mute all
      * Protocol-drift disclosure: runs FastRelax(sfxn, 3) directly on AF3 model_0
        (no Step 0 global WT pre-relax), 8.0 A symmetric interface-shell MoveMap
        (bb, chi, jump free inside shell); benchmark scripts 21/45 used FastRelax(sf, 1)
        on a globally pre-relaxed WT.
      * InterfaceAnalyzerMover (dG_separated, dSASA_int, sc_value, packstat,
        delta_unsatHbonds) + 1,000 A rigid-body separation decomposition
        (fa_atr, fa_sol + lk_ball_wtd, fa_rep, fa_elec, hbond).
      * Unweighted raw fa_rep < 2.0 per residue QC gate.
      * Memory-safe spawn multiprocessing capped at --max-workers 4 (prevents 23 GB
        WSL2 RAM OOM on 1,314-aa ggTBK1_core_dimer).

Outputs canonical JSON: results/mdv_vignette/vignette_summary.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Exact QuatPack biophysical constants (§2.2 - §2.5)
# ---------------------------------------------------------------------------

# Tien et al. (2013) PLoS ONE 8(11):e80635 — THEORETICAL MaxASA (A^2)
TIEN_2013_THEORETICAL_MAXASA: Dict[str, float] = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

AA3_TO_AA1: Dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLU": "E", "GLN": "Q", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA1_TO_AA3: Dict[str, str] = {v: k for k, v in AA3_TO_AA1.items()}
AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"

# Exact QuatPack §2.3 charged (4 AA) and hydrophobic (7 AA, excluding Tyr) sets
CHARGED_AAS: Set[str] = {"D", "E", "K", "R"}
HYDROPHOBIC_AAS: Set[str] = {"A", "V", "L", "I", "M", "F", "W"}

# FreeSASA compartment thresholds (§2.2)
RSASA_BURIAL_CUTOFF = 0.25
DELTA_RSASA_RIM_CUTOFF = 0.05

# AF3 Tier thresholds (§2.7 / §4.1)
AF3_TIER2_IPTM = 0.80
AF3_TIER3_IPTM = 0.47
AF3_TIER2_PAE_MAX = 5.0
AF3_TIER2_PLDDT_MIN = 70.0


# ---------------------------------------------------------------------------
# Stage A: AF3 parsing, mmCIF -> clean renumbered PDB, FreeSASA compartments
# ---------------------------------------------------------------------------

def locate_af3_files(af3_dir: Path) -> Dict[str, Optional[Path]]:
    """Find model_0.cif, summary_confidences_0.json, and full_data_0.json inside af3_dir."""
    cifs = sorted(af3_dir.rglob("*model_0.cif")) or sorted(af3_dir.rglob("*.cif"))
    summaries = sorted(af3_dir.rglob("*summary_confidences_0.json")) or sorted(
        af3_dir.rglob("*summary_confidences*.json")
    )
    fulls = sorted(af3_dir.rglob("*full_data_0.json")) or sorted(
        af3_dir.rglob("*full_data*.json")
    )
    if not cifs:
        raise FileNotFoundError(f"No AF3 model mmCIF found under {af3_dir}")
    if not summaries:
        raise FileNotFoundError(f"No AF3 summary_confidences JSON found under {af3_dir}")
    return {
        "cif": cifs[0],
        "summary_json": summaries[0],
        "full_json": fulls[0] if fulls else None,
    }


def convert_mmcif_to_clean_pdbs(
    cif_path: Path,
    out_dimer_pdb: Path,
    out_chainA_pdb: Path,
    out_chainB_pdb: Path,
) -> Dict[str, Any]:
    """
    Convert AF3 mmCIF to clean heavy-atom PDBs with strictly sequential 1..L numbering
    for chains A and B (stripping hydrogens and HETATMs). Returns sequence and heavy-atom
    coordinates per residue for catalytic-shell & homolog RMSD calculations.
    """
    from Bio.PDB import MMCIFParser, PDBIO, Select

    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure("af3", str(cif_path))
    model = next(struct.get_models())
    chains = [c for c in model.get_chains() if any(r.id[0] == " " for r in c.get_residues())]
    if len(chains) < 2:
        raise ValueError(f"Expected homodimer (>=2 protein chains) in {cif_path}, got {len(chains)}")

    # Rename first two protein chains cleanly to A and B, renumber residues 1..L
    chain_seqs: Dict[str, str] = {}
    chain_coords: Dict[str, Dict[int, np.ndarray]] = {}
    chain_ca_coords: Dict[str, np.ndarray] = {}
    chain_plddt: Dict[str, Dict[int, float]] = {}

    for new_id, chain in zip(("A", "B"), chains[:2]):
        chain.id = new_id
        std_res = [r for r in list(chain.get_residues()) if r.id[0] == " " and r.get_resname() in AA3_TO_AA1]
        # Detach non-standard / hetero residues
        for r in list(chain.get_residues()):
            if r not in std_res:
                chain.detach_child(r.id)
        # First move to temporary negative IDs to avoid residue-ID collision during renumbering
        for idx, r in enumerate(std_res, start=1):
            r.id = (" ", -10000 - idx, " ")
        seq_chars: List[str] = []
        res_coords: Dict[int, np.ndarray] = {}
        ca_list: List[np.ndarray] = []
        plddt_map: Dict[int, float] = {}
        for idx, r in enumerate(std_res, start=1):
            r.id = (" ", idx, " ")
            # Strip hydrogens
            for atom in list(r.get_atoms()):
                elem = (atom.element or "").strip().upper()
                if elem == "H" or atom.get_name().startswith("H"):
                    r.detach_child(atom.id)
            aa1 = AA3_TO_AA1[r.get_resname()]
            seq_chars.append(aa1)
            pts = np.array([a.get_coord() for a in r.get_atoms()], dtype=float)
            res_coords[idx] = pts
            if "CA" in r:
                ca_list.append(r["CA"].get_coord().astype(float))
                plddt_map[idx] = float(r["CA"].get_bfactor())
            else:
                ca_list.append(pts.mean(axis=0))
                plddt_map[idx] = float(np.mean([a.get_bfactor() for a in r.get_atoms()]))
        chain_seqs[new_id] = "".join(seq_chars)
        chain_coords[new_id] = res_coords
        chain_ca_coords[new_id] = np.vstack(ca_list)
        chain_plddt[new_id] = plddt_map

    class ChainSelect(Select):
        def __init__(self, keep: Set[str]):
            self.keep = keep

        def accept_chain(self, ch):
            return ch.id in self.keep

        def accept_residue(self, res):
            return res.id[0] == " "

        def accept_atom(self, atom):
            elem = (atom.element or "").strip().upper()
            return elem != "H" and not atom.get_name().startswith("H")

    io = PDBIO()
    io.set_structure(struct)
    out_dimer_pdb.parent.mkdir(parents=True, exist_ok=True)
    io.save(str(out_dimer_pdb), ChainSelect({"A", "B"}))
    io.save(str(out_chainA_pdb), ChainSelect({"A"}))
    io.save(str(out_chainB_pdb), ChainSelect({"B"}))

    return {
        "chain_seqs": chain_seqs,
        "chain_coords": chain_coords,
        "chain_ca_coords": chain_ca_coords,
        "chain_plddt": chain_plddt,
    }


def compute_freesasa_compartments(
    dimer_pdb: Path,
    chainA_pdb: Path,
    chainB_pdb: Path,
    chain_seqs: Dict[str, str],
) -> Dict[str, Any]:
    """
    Exact QuatPack §2.2 FreeSASA 2.2.1 compartment classification:
      Lee-Richards, n_slices=20, probe_radius=1.4 A, Tien 2013 theoretical MaxASA.
    Returns per-chain per-residue compartment labels and symmetrized interface union.
    """
    import freesasa

    params = freesasa.Parameters()
    params.setAlgorithm(freesasa.LeeRichards)
    params.setProbeRadius(1.4)
    params.setNSlices(20)

    def _res_sasa_map(pdb_path: Path) -> Dict[Tuple[str, int], float]:
        structure = freesasa.Structure(str(pdb_path))
        result = freesasa.calc(structure, params)
        areas = result.residueAreas()
        out: Dict[Tuple[str, int], float] = {}
        for ch_id, res_dict in areas.items():
            for res_num_str, area_obj in res_dict.items():
                m = re.match(r"(-?\d+)", str(res_num_str).strip())
                if not m:
                    continue
                out[(ch_id, int(m.group(1)))] = float(area_obj.total)
        return out

    sasa_asm = _res_sasa_map(dimer_pdb)
    sasa_A = _res_sasa_map(chainA_pdb)
    sasa_B = _res_sasa_map(chainB_pdb)
    sasa_mono = {**sasa_A, **sasa_B}

    per_chain: Dict[str, Dict[int, Dict[str, Any]]] = {"A": {}, "B": {}}
    for ch in ("A", "B"):
        seq = chain_seqs[ch]
        for pos in range(1, len(seq) + 1):
            aa = seq[pos - 1]
            max_asa = TIEN_2013_THEORETICAL_MAXASA[aa]
            a_mono = sasa_mono.get((ch, pos), 0.0)
            a_asm = sasa_asm.get((ch, pos), 0.0)
            r_mono = min(1.0, a_mono / max_asa)
            r_asm = min(1.0, a_asm / max_asa)
            d_rsasa = max(0.0, r_mono - r_asm)

            if r_mono < RSASA_BURIAL_CUTOFF:
                comp = "monomer_core"
            elif r_asm < RSASA_BURIAL_CUTOFF:
                comp = "interface_core"
            elif d_rsasa > DELTA_RSASA_RIM_CUTOFF:
                comp = "interface_rim"
            else:
                comp = "exterior_surface"

            per_chain[ch][pos] = {
                "aa": aa,
                "sasa_mono": a_mono,
                "sasa_asm": a_asm,
                "rSASA_mono": r_mono,
                "rSASA_asm": r_asm,
                "delta_rSASA": d_rsasa,
                "compartment": comp,
            }

    # Symmetrized interface union across chains A and B (prevents MPNN tying mismatch)
    L = min(len(chain_seqs["A"]), len(chain_seqs["B"]))
    iface_core_union = sorted(
        p for p in range(1, L + 1)
        if per_chain["A"][p]["compartment"] == "interface_core"
        or per_chain["B"][p]["compartment"] == "interface_core"
    )
    iface_rim_union = sorted(
        p for p in range(1, L + 1)
        if p not in iface_core_union
        and (
            per_chain["A"][p]["compartment"] == "interface_rim"
            or per_chain["B"][p]["compartment"] == "interface_rim"
        )
    )
    iface_union = sorted(set(iface_core_union) | set(iface_rim_union))

    counts_A = {
        c: sum(1 for v in per_chain["A"].values() if v["compartment"] == c)
        for c in ("monomer_core", "interface_core", "interface_rim", "exterior_surface")
    }
    return {
        "per_chain": per_chain,
        "counts_chainA": counts_A,
        "interface_core_union": iface_core_union,
        "interface_rim_union": iface_rim_union,
        "interface_union": iface_union,
    }


def compute_catalytic_shell_union(
    chain_coords: Dict[str, Dict[int, np.ndarray]],
    anchor_positions_1idx: List[int],
    radius_A: float = 8.0,
) -> List[int]:
    """Return sorted 1-indexed residue positions within radius_A heavy-atom distance of anchors (union A|B)."""
    frozen: Set[int] = set(anchor_positions_1idx)
    r2 = radius_A * radius_A
    for ch in ("A", "B"):
        coords_map = chain_coords[ch]
        anchor_pts_list = [coords_map[p] for p in anchor_positions_1idx if p in coords_map]
        if not anchor_pts_list:
            continue
        anchor_pts = np.vstack(anchor_pts_list)
        for pos, pts in coords_map.items():
            if pos in frozen:
                continue
            # Vectorized squared pairwise distance
            diff = pts[:, None, :] - anchor_pts[None, :, :]
            if float(np.min(np.sum(diff * diff, axis=-1))) <= r2:
                frozen.add(pos)
    return sorted(frozen)


def compute_homolog_ca_rmsd(
    af3_ca_A: np.ndarray,
    af3_seq_A: str,
    homolog_cif: Optional[Path],
    homolog_chain: str,
) -> Optional[float]:
    """Optional C-alpha Kabsch RMSD against experimental homolog chain (Biopython)."""
    if not homolog_cif or not homolog_cif.exists():
        return None
    try:
        from Bio.Align import PairwiseAligner
        from Bio.PDB import MMCIFParser, Superimposer

        parser = MMCIFParser(QUIET=True)
        struct = parser.get_structure("hom", str(homolog_cif))
        model = next(struct.get_models())
        chain = model[homolog_chain] if homolog_chain in model else next(model.get_chains())
        hom_res = [
            r for r in chain.get_residues()
            if r.id[0] == " " and r.get_resname() in AA3_TO_AA1 and "CA" in r
        ]
        if len(hom_res) < 30:
            return None
        hom_seq = "".join(AA3_TO_AA1[r.get_resname()] for r in hom_res)
        hom_ca = np.vstack([r["CA"].get_coord().astype(float) for r in hom_res])

        aligner = PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = 2.0
        aligner.mismatch_score = -1.0
        aligner.open_gap_score = -5.0
        aligner.extend_gap_score = -0.5
        aln = aligner.align(af3_seq_A, hom_seq)[0]

        idx_a: List[int] = []
        idx_b: List[int] = []
        pa, pb = 0, 0
        for ca, cb in zip(aln[0], aln[1]):
            if ca != "-" and cb != "-":
                idx_a.append(pa)
                idx_b.append(pb)
            if ca != "-":
                pa += 1
            if cb != "-":
                pb += 1
        if len(idx_a) < 30:
            return None

        P = af3_ca_A[idx_a]
        Q = hom_ca[idx_b]
        # Kabsch alignment
        P_c = P - P.mean(axis=0)
        Q_c = Q - Q.mean(axis=0)
        H = P_c.T @ Q_c
        U, _, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        R = Vt.T @ np.diag([1.0, 1.0, 1.0 if d > 0 else -1.0]) @ U.T
        diff = (P_c @ R.T) - Q_c
        rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
        return round(rmsd, 2)
    except Exception:
        return None


def get_interchain_contact_pairs(pdb_path: Path, cutoff: float = 8.0) -> List[Tuple[int, int]]:
    """Return sorted unique (resA_1idx, resB_1idx) pairs with any heavy-atom distance <= cutoff A.

    Residue pairs are taken from the cleaned AF3 dimer PDB (chains A and B, sequential numbering).
    """
    coords: Dict[str, Dict[int, List[List[float]]]] = {"A": {}, "B": {}}
    for line in Path(pdb_path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        ch = line[21]
        if ch not in ("A", "B"):
            continue
        atom_name = line[12:16].strip()
        elem = (line[76:78].strip() if len(line) >= 78 else "").upper()
        if elem == "H" or atom_name.startswith("H"):
            continue
        try:
            resi = int(line[22:26])
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        except ValueError:
            continue
        coords[ch].setdefault(resi, []).append(xyz)
    arr = {ch: {i: np.asarray(v, dtype=float) for i, v in d.items()} for ch, d in coords.items()}
    pairs: List[Tuple[int, int]] = []
    cutoff2 = cutoff * cutoff
    for ia, ca in arr["A"].items():
        for ib, cb in arr["B"].items():
            d2 = np.sum((ca[:, None, :] - cb[None, :, :]) ** 2, axis=-1)
            if float(d2.min()) <= cutoff2:
                pairs.append((ia, ib))
    return sorted(pairs)


def compute_homolog_dimer_ca_rmsd(
    af3_dimer_pdb: Path,
    af3_seq_A: str,
    homolog_cif: Optional[Path],
) -> Optional[Dict[str, Any]]:
    """Full biological-dimer C-alpha Kabsch RMSD of AF3 model (A+B) vs homolog biological dimer.

    Tests both chain mappings (A->h1, B->h2) and (A->h2, B->h1) and returns the minimum.
    For a CIF with one protein chain in the asymmetric unit (e.g. 4IM0), builds the
    biological dimer by applying the CIF assembly symmetry operators (oligomeric_count = 2).
    """
    if not homolog_cif or not Path(homolog_cif).exists():
        return None
    try:
        from Bio.Align import PairwiseAligner
        from Bio.PDB import MMCIFParser, PDBParser
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict

        af3_struct = PDBParser(QUIET=True).get_structure("af3", str(af3_dimer_pdb))
        af3_model = next(af3_struct.get_models())
        if "A" not in af3_model or "B" not in af3_model:
            return None
        af3_ca: Dict[str, Dict[int, np.ndarray]] = {"A": {}, "B": {}}
        for ch in ("A", "B"):
            for r in af3_model[ch].get_residues():
                if r.id[0] != " " or "CA" not in r:
                    continue
                af3_ca[ch][int(r.id[1])] = r["CA"].get_coord().astype(float)
        if len(af3_ca["A"]) < 30 or len(af3_ca["B"]) < 30:
            return None

        hom_struct = MMCIFParser(QUIET=True).get_structure("hom", str(homolog_cif))
        model = next(hom_struct.get_models())
        hom_chains: List[Tuple[str, str, np.ndarray]] = []
        for c in model.get_chains():
            res = [r for r in c.get_residues() if r.id[0] == " " and r.get_resname() in AA3_TO_AA1 and "CA" in r]
            if len(res) >= 30:
                seq_h = "".join(AA3_TO_AA1[r.get_resname()] for r in res)
                ca_h = np.vstack([r["CA"].get_coord().astype(float) for r in res])
                hom_chains.append((c.id, seq_h, ca_h))

        if len(hom_chains) < 2:
            # build biological dimer using assembly symmetry operators from CIF
            di = MMCIF2Dict(str(homolog_cif))
            ids = list(di.get("_pdbx_struct_assembly.id", []))
            counts = [int(x) for x in di.get("_pdbx_struct_assembly.oligomeric_count", [])]
            target = next((aid for aid, cnt in zip(ids, counts) if cnt == 2), None)
            if target is None:
                return None
            gens = list(di.get("_pdbx_struct_assembly_gen.assembly_id", []))
            exprs = list(di.get("_pdbx_struct_assembly_gen.oper_expression", []))
            if target not in gens:
                return None
            expr = str(exprs[gens.index(target)])
            opids = [x.strip() for x in expr.split(",")]
            op_ids = list(di.get("_pdbx_struct_oper_list.id", []))

            def _apply_op(opid: str) -> Tuple[np.ndarray, np.ndarray]:
                j = op_ids.index(opid)
                M = np.zeros((3, 3))
                v = np.zeros(3)
                for rr in range(3):
                    for cc in range(3):
                        M[rr, cc] = float(di[f"_pdbx_struct_oper_list.matrix[{rr+1}][{cc+1}]"][j])
                    v[rr] = float(di[f"_pdbx_struct_oper_list.vector[{rr+1}]"][j])
                return M, v

            base = hom_chains[0]
            hom_chains = []
            for opid in opids:
                M, v = _apply_op(opid)
                hom_chains.append((f"{base[0]}_{opid}", base[1], base[2] @ M.T + v))
        if len(hom_chains) < 2:
            return None

        aligner = PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = 2.0
        aligner.mismatch_score = -1.0
        aligner.open_gap_score = -5.0
        aligner.extend_gap_score = -0.5

        def _aligned_indices(sa: str, sb: str) -> Tuple[List[int], List[int]]:
            aln = aligner.align(sa, sb)[0]
            ia: List[int] = []
            ib: List[int] = []
            pa = pb = 0
            for ca, cb in zip(aln[0], aln[1]):
                if ca != "-" and cb != "-":
                    ia.append(pa)
                    ib.append(pb)
                if ca != "-":
                    pa += 1
                if cb != "-":
                    pb += 1
            return ia, ib

        best: Optional[Dict[str, Any]] = None
        for i, h1 in enumerate(hom_chains):
            for j, h2 in enumerate(hom_chains):
                if i == j:
                    continue
                ia1, ib1 = _aligned_indices(af3_seq_A, h1[1])
                ia2, ib2 = _aligned_indices(af3_seq_A, h2[1])
                if len(ia1) < 30 or len(ia2) < 30:
                    continue
                try:
                    P = np.vstack([
                        np.array([af3_ca["A"][k + 1] for k in ia1], dtype=float),
                        np.array([af3_ca["B"][k + 1] for k in ia2], dtype=float),
                    ])
                    Q = np.vstack([h1[2][ib1], h2[2][ib2]])
                except KeyError:
                    continue
                P_c = P - P.mean(axis=0)
                Q_c = Q - Q.mean(axis=0)
                U, _, Vt = np.linalg.svd(P_c.T @ Q_c)
                d = np.linalg.det(Vt.T @ U.T)
                R = Vt.T @ np.diag([1.0, 1.0, 1.0 if d > 0 else -1.0]) @ U.T
                diff = (P_c @ R.T) - Q_c
                rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
                if best is None or rmsd < best["rmsd_raw"]:
                    best = {
                        "rmsd_raw": rmsd,
                        "rmsd": round(rmsd, 2),
                        "mapping": f"A->{h1[0]};B->{h2[0]}",
                        "n_aligned_ca_pairs": len(ia1) + len(ia2),
                    }
        if best is None:
            return None
        return {
            "homolog_dimer_ca_rmsd_A": best["rmsd"],
            "mapping": best["mapping"],
            "n_aligned_ca_pairs": best["n_aligned_ca_pairs"],
        }
    except Exception:
        return None


def evaluate_af3_gates(
    summary_json: Path,
    full_json: Optional[Path],
    chain_plddt: Dict[str, Dict[int, float]],
    interface_union: List[int],
    monomer_len: int,
    homolog_ca_rmsd_A: Optional[float],
    dimer_pdb: Optional[Path] = None,
    homolog_dimer_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Parse AF3 confidence metrics and assign QuatPack Tier 2 / Tier 3 / Tier 4 gate.

    Interface PAE is the median over inter-chain heavy-atom contact pairs (<= 8.0 A,
    both directions), not the full Cartesian product of the interface-union positions.
    """
    summ = json.loads(summary_json.read_text(encoding="utf-8"))
    iptm = float(summ.get("iptm", 0.0))
    ptm = float(summ.get("ptm", 0.0))
    ranking_score = float(summ.get("ranking_score", 0.8 * iptm + 0.2 * ptm))

    # Interface pLDDT median across interface_union in chains A & B
    plddts: List[float] = []
    for ch in ("A", "B"):
        for p in interface_union:
            if p in chain_plddt[ch]:
                plddts.append(chain_plddt[ch][p])
    iface_plddt_med = round(float(np.median(plddts)), 2) if plddts else 0.0

    # Interface inter-chain PAE median from full_data_0.json
    iface_pae_med: Optional[float] = None
    iface_pae_union_med: Optional[float] = None
    contact_pair_count = 0
    if full_json and full_json.exists() and interface_union:
        try:
            full = json.loads(full_json.read_text(encoding="utf-8"))
            pae = np.asarray(full.get("pae", []), dtype=float)
            if pae.ndim == 2 and pae.shape[0] >= 2 * monomer_len:
                # legacy all-vs-all interface-union median (kept for audit comparison)
                idxA = np.array([p - 1 for p in interface_union], dtype=int)
                idxB = np.array([monomer_len + p - 1 for p in interface_union], dtype=int)
                sub_ab = pae[np.ix_(idxA, idxB)]
                sub_ba = pae[np.ix_(idxB, idxA)]
                iface_pae_union_med = round(
                    float(np.median(np.concatenate([sub_ab.ravel(), sub_ba.ravel()]))), 2
                )
                # contact-pair median (A1 fix)
                contact_pairs = get_interchain_contact_pairs(dimer_pdb, cutoff=8.0) if dimer_pdb else []
                if contact_pairs:
                    idx_a = np.array([a - 1 for a, _ in contact_pairs], dtype=int)
                    idx_b = np.array([monomer_len + b - 1 for _, b in contact_pairs], dtype=int)
                    pae_vals = np.concatenate([pae[idx_a, idx_b], pae[idx_b, idx_a]])
                    iface_pae_med = round(float(np.median(pae_vals)), 2)
                    contact_pair_count = len(contact_pairs)
                else:
                    iface_pae_med = iface_pae_union_med
        except Exception:
            iface_pae_med = None

    # Assign QuatPack Tier (§2.7 / §4.1)
    if iptm < AF3_TIER3_IPTM:
        tier = "Tier 4"
        rationale = f"ipTM={iptm:.2f} < 0.47 (low-confidence interface; requires experimental/template assembly)"
    elif (
        iptm >= AF3_TIER2_IPTM
        and iface_plddt_med >= AF3_TIER2_PLDDT_MIN
        and (iface_pae_med is None or iface_pae_med <= AF3_TIER2_PAE_MAX)
        and len(interface_union) > 0
    ):
        tier = "Tier 2"
        rationale = (
            f"High-confidence homodimer (ipTM={iptm:.2f} >= 0.80, "
            f"interface pLDDT={iface_plddt_med:.1f} >= 70"
            + (f", contact-pair inter-chain PAE={iface_pae_med:.2f} A <= 5.0 A" if iface_pae_med is not None else "")
            + ")"
        )
    else:
        tier = "Tier 3"
        rationale = (
            f"Intermediate-confidence / local-contact-verified homodimer "
            f"(ipTM={iptm:.2f}, interface pLDDT={iface_plddt_med:.1f}"
            + (f", contact-pair inter-chain PAE={iface_pae_med:.2f} A" if iface_pae_med is not None else "")
            + "; routed to Tier 3 per QuatPack §4.1)"
        )

    return {
        "iptm": round(iptm, 3),
        "ptm": round(ptm, 3),
        "ranking_score": round(ranking_score, 3),
        "interface_plddt_median": iface_plddt_med,
        "interface_pae_median_A": iface_pae_med,
        "interface_pae_median_interface_union_A": iface_pae_union_med,
        "interface_pae_contact_pair_count": contact_pair_count,
        "interface_pae_definition": (
            "median inter-chain PAE over heavy-atom contact pairs <= 8.0 A (both directions)"
            if contact_pair_count
            else "median inter-chain PAE over interface-union positions (fallback)"
        ),
        "homolog_ca_rmsd_A": homolog_ca_rmsd_A,
        "homolog_dimer_ca_rmsd_A": (homolog_dimer_info or {}).get("homolog_dimer_ca_rmsd_A"),
        "homolog_dimer_mapping": (homolog_dimer_info or {}).get("mapping"),
        "homolog_dimer_n_aligned_ca_pairs": (homolog_dimer_info or {}).get("n_aligned_ca_pairs"),
        "assigned_tier": tier,
        "tier_rationale": rationale,
    }

# ---------------------------------------------------------------------------
# Stage B: ProteinMPNN & SolubleMPNN zero-shot scoring + symmetry-tied design
# ---------------------------------------------------------------------------

def detect_torch_device(force_cpu: bool = False) -> str:
    """Return 'cuda' only if a real tensor matmul succeeds (guards against Blackwell sm_120 mismatch)."""
    if force_cpu:
        return "cpu"
    try:
        import torch
        if not torch.cuda.is_available():
            return "cpu"
        x = torch.zeros((4, 4), device="cuda")
        _ = (x @ x).sum().item()
        return "cuda"
    except Exception as exc:
        print(f"  [WARN] CUDA runtime check failed ({exc}); falling back safely to CPU for MPNN.")
        return "cpu"


def run_mpnn_subprocess(cmd: List[str], env: Dict[str, str], label: str) -> None:
    print(f"  [MPNN] Running {label} ...")
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"ProteinMPNN command failed ({label}, rc={res.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDERR:\n{res.stderr[-2000:]}"
        )


def parse_mpnn_conditional_probs(npz_path: Path, chain_A_len: int) -> np.ndarray:
    """
    Load conditional_probs_only .npz output from ProteinMPNN and return [L_A, 20]
    probabilities aligned to standard AA_ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'.
    """
    data = np.load(str(npz_path))
    # ProteinMPNN alphabet order: 'ACDEFGHIKLMNPQRSTVWYX' (first 20 match AA_ALPHABET)
    log_p = data["log_p"]
    if log_p.ndim == 3:
        log_p = log_p.mean(axis=0)  # average over num_samples if multiple
    probs = np.exp(log_p[:chain_A_len, :20])
    probs = probs / np.maximum(probs.sum(axis=-1, keepdims=True), 1e-12)
    return probs


def compute_mpnn_metrics(
    probs_single: np.ndarray,
    probs_asm: np.ndarray,
    seq_A: str,
    comp_map_A: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compute exact QuatPack §2.3 & §2.4 metrics:
      - delta_ln(P_chg/P_hyd)_i = r_asm - r_single using CHARGED={D,E,K,R}, HYDROPHOBIC={A,V,L,I,M,F,W}
      - Native sequence recovery on interface_core
      - Top-K (K=10, 20, 50) interface-core unique-site hits & excess over random
    """
    aa_to_idx = {aa: i for i, aa in enumerate(AA_ALPHABET)}
    chg_idx = [aa_to_idx[a] for a in sorted(CHARGED_AAS)]
    hyd_idx = [aa_to_idx[a] for a in sorted(HYDROPHOBIC_AAS)]
    eps = 1e-9

    r_sng = np.log((probs_single[:, chg_idx].sum(axis=1) + eps) / (probs_single[:, hyd_idx].sum(axis=1) + eps))
    r_asm = np.log((probs_asm[:, chg_idx].sum(axis=1) + eps) / (probs_asm[:, hyd_idx].sum(axis=1) + eps))
    delta_r = r_asm - r_sng  # negative = more hydrophobic in assembly

    comp_medians: Dict[str, float] = {}
    for comp in ("monomer_core", "interface_core", "interface_rim", "exterior_surface"):
        idxs = [p - 1 for p, info in comp_map_A.items() if info["compartment"] == comp]
        comp_medians[comp] = round(float(np.median(delta_r[idxs])), 4) if idxs else 0.0

    # Native sequence recovery on interface_core
    ic_idxs = [p - 1 for p, info in comp_map_A.items() if info["compartment"] == "interface_core"]
    if ic_idxs:
        rec_sng = float(np.mean([AA_ALPHABET[int(np.argmax(probs_single[i]))] == seq_A[i] for i in ic_idxs]))
        rec_asm = float(np.mean([AA_ALPHABET[int(np.argmax(probs_asm[i]))] == seq_A[i] for i in ic_idxs]))
    else:
        rec_sng, rec_asm = 0.0, 0.0

    # Top-K zero-shot shortlist (K = 10, 20, 50) on delta_ln_p = ln p(mut) - ln p(wt)
    L = len(seq_A)
    ic_set = {p for p, info in comp_map_A.items() if info["compartment"] == "interface_core"}
    f_core = len(ic_set) / max(1, L)

    def _topk_stats(probs: np.ndarray) -> Dict[str, Dict[str, Any]]:
        scored: List[Tuple[float, int, str]] = []
        for i in range(L):
            wt_idx = aa_to_idx[seq_A[i]]
            lp_wt = math.log(max(float(probs[i, wt_idx]), eps))
            for j in range(20):
                if j == wt_idx:
                    continue
                dlp = math.log(max(float(probs[i, j]), eps)) - lp_wt
                scored.append((dlp, i + 1, AA_ALPHABET[j]))
        scored.sort(key=lambda x: x[0], reverse=True)
        out: Dict[str, Dict[str, Any]] = {}
        for K in (10, 20, 50):
            top_slice = scored[:K]
            uniq_pos = {pos for _, pos, _ in top_slice}
            o_core = len(uniq_pos & ic_set)
            u_tot = len(uniq_pos)
            expected = round(u_tot * f_core, 2)
            out[f"K{K}"] = {
                "unique_positions": u_tot,
                "o_core": o_core,
                "expected": expected,
                "excess": round(o_core - expected, 2),
            }
        return out

    tk_sng = _topk_stats(probs_single)
    tk_asm = _topk_stats(probs_asm)
    topk_combined = {}
    for k_key in ("K10", "K20", "K50"):
        topk_combined[k_key] = {
            "single": tk_sng[k_key]["o_core"],
            "assembly": tk_asm[k_key]["o_core"],
            "expected_single": tk_sng[k_key]["expected"],
            "expected_assembly": tk_asm[k_key]["expected"],
            "excess_single": tk_sng[k_key]["excess"],
            "excess_assembly": tk_asm[k_key]["excess"],
        }

    return {
        "delta_ln_chg_hyd_monomer_core": comp_medians["monomer_core"],
        "delta_ln_chg_hyd_interface_core": comp_medians["interface_core"],
        "delta_ln_chg_hyd_interface_rim": comp_medians["interface_rim"],
        "delta_ln_chg_hyd_exterior_surface": comp_medians["exterior_surface"],
        "seq_recovery_single": round(rec_sng, 4),
        "seq_recovery_assembly": round(rec_asm, 4),
        "topk_interface_core_hits": topk_combined,
    }


def extract_sample1_sequence(fasta_path: Path) -> str:
    """Read pre-specified Sample 1 sequence (2nd FASTA record, after native record 0) from ProteinMPNN output."""
    records: List[str] = []
    buf: List[str] = []
    for line in fasta_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if buf:
                records.append("".join(buf))
                buf = []
        else:
            buf.append(line)
    if buf:
        records.append("".join(buf))
    if len(records) < 2:
        raise RuntimeError(f"Expected >=2 sequences (native + sample 1) in {fasta_path}, got {len(records)}")
    # For dimer FASTA, chain A and chain B are separated by '/'
    return records[1].split("/")[0].strip()


def run_stage_b_mpnn(
    target_id: str,
    work_dir: Path,
    dimer_pdb: Path,
    chainA_pdb: Path,
    seq_A: str,
    comp_map_A: Dict[int, Dict[str, Any]],
    designable_positions: List[int],
    mpnn_repo: Path,
    device: str,
    seed: int = 37,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """
    Execute ProteinMPNN (v_48_020) and SolubleMPNN (solublempnn_v_48_020):
      1. Zero-shot conditional_probs_only on Single-Chain vs Assembly.
      2. Symmetry-tied sequence sampling (T=0.1, seed=37, num_seq=3) on Single-Chain vs Assembly.
    Returns (mpnn_metrics_dict, sampled_sequences_dict).
    """
    mpnn_script = mpnn_repo / "protein_mpnn_run.py"
    if not mpnn_script.exists():
        raise FileNotFoundError(f"protein_mpnn_run.py not found under {mpnn_repo}")

    env = os.environ.copy()
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""

    L = len(seq_A)
    fixed_positions = sorted(set(range(1, L + 1)) - set(designable_positions))

    # Prepare helper JSONLs for ProteinMPNN
    cfg_dir = work_dir / "mpnn_configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    dimer_stem = dimer_pdb.stem
    mono_stem = chainA_pdb.stem

    # Chain ID dicts
    chain_id_dimer = cfg_dir / "chain_id_dimer.jsonl"
    chain_id_dimer.write_text(json.dumps({dimer_stem: [["A", "B"], []]}) + "\n", encoding="utf-8")
    chain_id_mono = cfg_dir / "chain_id_mono.jsonl"
    chain_id_mono.write_text(json.dumps({mono_stem: [["A"], []]}) + "\n", encoding="utf-8")

    # Fixed positions (identical for A and B on dimer!)
    fixed_dimer = cfg_dir / "fixed_dimer.jsonl"
    fixed_dimer.write_text(json.dumps({dimer_stem: {"A": fixed_positions, "B": fixed_positions}}) + "\n", encoding="utf-8")
    fixed_mono = cfg_dir / "fixed_mono.jsonl"
    fixed_mono.write_text(json.dumps({mono_stem: {"A": fixed_positions}}) + "\n", encoding="utf-8")

    # Tied positions: strictly 1-element lists per residue [{"A": [i], "B": [i]}, ...]
    tied_list = [{"A": [p], "B": [p]} for p in designable_positions]
    tied_dimer = cfg_dir / "tied_dimer.jsonl"
    tied_dimer.write_text(json.dumps({dimer_stem: tied_list}) + "\n", encoding="utf-8")

    mpnn_metrics: Dict[str, Any] = {}
    sampled_seqs: Dict[str, str] = {}

    model_specs = [
        ("proteinmpnn", ["--model_name", "v_48_020"]),
        ("solublempnn", ["--use_soluble_model", "--model_name", "v_48_020"]),
    ]

    for model_key, model_flags in model_specs:
        # 1. Zero-shot conditional probabilities (single vs assembly)
        out_probs_sng = work_dir / f"mpnn_probs_{model_key}_single"
        out_probs_asm = work_dir / f"mpnn_probs_{model_key}_asm"
        for d in (out_probs_sng, out_probs_asm):
            d.mkdir(parents=True, exist_ok=True)

        run_mpnn_subprocess(
            [
                sys.executable, str(mpnn_script),
                "--pdb_path", str(chainA_pdb),
                "--pdb_path_chains", "A",
                "--out_folder", str(out_probs_sng),
                "--conditional_probs_only", "1",
                "--num_seq_per_target", "1",
                "--batch_size", "1",
                "--seed", str(seed),
                *model_flags,
            ],
            env=env,
            label=f"{target_id} {model_key} probs (single)",
        )
        run_mpnn_subprocess(
            [
                sys.executable, str(mpnn_script),
                "--pdb_path", str(dimer_pdb),
                "--pdb_path_chains", "A B",
                "--out_folder", str(out_probs_asm),
                "--conditional_probs_only", "1",
                "--num_seq_per_target", "1",
                "--batch_size", "1",
                "--seed", str(seed),
                *model_flags,
            ],
            env=env,
            label=f"{target_id} {model_key} probs (assembly)",
        )

        npz_sng = out_probs_sng / "conditional_probs_only" / f"{mono_stem}.npz"
        npz_asm = out_probs_asm / "conditional_probs_only" / f"{dimer_stem}.npz"
        p_sng = parse_mpnn_conditional_probs(npz_sng, L)
        p_asm = parse_mpnn_conditional_probs(npz_asm, L)
        mpnn_metrics[model_key] = compute_mpnn_metrics(p_sng, p_asm, seq_A, comp_map_A)

        # 2. Sequence sampling (T=0.1, seed=37, num_seq=3)
        out_des_sng = work_dir / f"mpnn_des_{model_key}_single"
        out_des_asm = work_dir / f"mpnn_des_{model_key}_asm"
        for d in (out_des_sng, out_des_asm):
            d.mkdir(parents=True, exist_ok=True)

        run_mpnn_subprocess(
            [
                sys.executable, str(mpnn_script),
                "--pdb_path", str(chainA_pdb),
                "--chain_id_jsonl", str(chain_id_mono),
                "--fixed_positions_jsonl", str(fixed_mono),
                "--out_folder", str(out_des_sng),
                "--num_seq_per_target", "3",
                "--sampling_temp", "0.1",
                "--batch_size", "1",
                "--seed", str(seed),
                *model_flags,
            ],
            env=env,
            label=f"{target_id} {model_key} sample (single)",
        )
        run_mpnn_subprocess(
            [
                sys.executable, str(mpnn_script),
                "--pdb_path", str(dimer_pdb),
                "--chain_id_jsonl", str(chain_id_dimer),
                "--fixed_positions_jsonl", str(fixed_dimer),
                "--tied_positions_jsonl", str(tied_dimer),
                "--out_folder", str(out_des_asm),
                "--num_seq_per_target", "3",
                "--sampling_temp", "0.1",
                "--batch_size", "1",
                "--seed", str(seed),
                *model_flags,
            ],
            env=env,
            label=f"{target_id} {model_key} sample (assembly)",
        )

        sampled_seqs[f"{model_key}_single"] = extract_sample1_sequence(
            out_des_sng / "seqs" / f"{mono_stem}.fa"
        )
        sampled_seqs[f"{model_key}_assembly"] = extract_sample1_sequence(
            out_des_asm / "seqs" / f"{dimer_stem}.fa"
        )

    return mpnn_metrics, sampled_seqs


# ---------------------------------------------------------------------------
# Stage C: PyRosetta Ref2015 8 A shell FastRelax + 1,000 A rigid decomposition
# ---------------------------------------------------------------------------

def _pyrosetta_eval_worker(task: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """
    Isolated worker function (run via spawn multiprocessing) for one variant
    (wt, proteinmpnn_single, proteinmpnn_assembly, solublempnn_single, solublempnn_assembly).
    """
    import pyrosetta
    from pyrosetta import rosetta

    jran = int(task.get("jran", 1111))
    pyrosetta.init(
        f"-constant_seed -jran {jran} -mute all -ex1 -ex2aro -use_input_sc -ignore_unrecognized_res"
    )

    sfxn = pyrosetta.create_score_function("ref2015")
    pose = pyrosetta.pose_from_pdb(str(task["dimer_pdb"]))
    variant_name: str = task["variant_name"]
    target_seq: str = task["target_seq"]
    iface_union: List[int] = task["interface_union"]
    out_pdb = Path(task["out_relaxed_pdb"])
    out_pdb.parent.mkdir(parents=True, exist_ok=True)

    L = len(target_seq)
    n_mut = 0

    # Thread mutations symmetrically onto both chains A and B
    if variant_name != "wt":
        mutator = rosetta.protocols.simple_moves.MutateResidue()
        for ch_offset in (0, L):
            for pos_1idx in range(1, L + 1):
                pose_idx = ch_offset + pos_1idx
                cur_aa = pose.residue(pose_idx).name1()
                new_aa = target_seq[pos_1idx - 1]
                if cur_aa != new_aa and new_aa in AA1_TO_AA3:
                    mutator.set_target(pose_idx)
                    mutator.set_res_name(AA1_TO_AA3[new_aa])
                    mutator.apply(pose)
                    if ch_offset == 0:
                        n_mut += 1

    # Build 8.0 A symmetric interface-shell MoveMap (bb, chi, jump free inside shell)
    iface_selector = rosetta.core.select.residue_selector.ResidueIndexSelector()
    idx_list = [str(p) for p in iface_union] + [str(L + p) for p in iface_union]
    iface_selector.set_index(",".join(idx_list))
    shell_selector = rosetta.core.select.residue_selector.NeighborhoodResidueSelector(
        iface_selector, 8.0, True
    )
    shell_vec = shell_selector.apply(pose)

    mm = rosetta.core.kinematics.MoveMap()
    mm.set_bb(False)
    mm.set_chi(False)
    mm.set_jump(True)
    for i in range(1, pose.total_residue() + 1):
        if shell_vec[i]:
            mm.set_bb(i, True)
            mm.set_chi(i, True)

    # Coordinate-restrained FastRelax inside 8 A interface shell
    relax = rosetta.protocols.relax.FastRelax(sfxn, 3)
    relax.constrain_relax_to_start_coords(True)
    relax.coord_constrain_sidechains(False)
    relax.set_movemap(mm)
    relax.apply(pose)
    pose.dump_pdb(str(out_pdb))

    # InterfaceAnalyzerMover metrics
    iam = rosetta.protocols.analysis.InterfaceAnalyzerMover("A_B")
    iam.set_scorefunction(sfxn)
    iam.set_compute_packstat(True)
    iam.set_compute_interface_sc(True)
    iam.set_pack_separated(True)
    iam.apply(pose)

    dG_sep = float(iam.get_interface_dG())
    dSASA_int = float(iam.get_interface_delta_sasa())
    dG_per_100 = round(100.0 * dG_sep / max(dSASA_int, 1.0), 3)
    # PyRosetta 2026.6 binds sc_value on InterfaceAnalyzerData (no get_interface_sc
    # method); same accessor as code/40_sc_value.py in the 103-enzyme benchmark.
    sc_val = float(iam.get_all_data().sc_value)
    packstat = float(iam.get_interface_packstat())
    delta_unsat = int(iam.get_interface_delta_hbond_unsat())

    # 1,000 A rigid-body separation component decomposition
    sfxn(pose)
    bound_e = pose.energies().total_energies()
    sep_pose = pose.clone()
    trans = rosetta.protocols.rigid.RigidBodyTransMover(sep_pose, 1)
    trans.step_size(1000.0)
    trans.apply(sep_pose)
    sfxn(sep_pose)
    sep_e = sep_pose.energies().total_energies()

    st = rosetta.core.scoring.ScoreType
    weights = sfxn.weights()

    def _w_diff(score_type) -> float:
        return float(weights[score_type] * (bound_e[score_type] - sep_e[score_type]))

    fa_atr = _w_diff(st.fa_atr)
    fa_sol_lk = _w_diff(st.fa_sol) + _w_diff(st.lk_ball_wtd)
    fa_rep = _w_diff(st.fa_rep)
    fa_elec = _w_diff(st.fa_elec)
    hbond = (
        _w_diff(st.hbond_sr_bb)
        + _w_diff(st.hbond_lr_bb)
        + _w_diff(st.hbond_bb_sc)
        + _w_diff(st.hbond_sc)
    )

    # Raw unweighted fa_rep per residue QC gate (< 2.0 per residue)
    raw_fa_rep_per_res = float(bound_e[st.fa_rep]) / max(1, pose.total_residue())
    fa_rep_qc_pass = bool(raw_fa_rep_per_res < 2.0)

    return variant_name, {
        "n_mut_per_chain": n_mut,
        "dG_separated": round(dG_sep, 3),
        "dSASA_int": round(dSASA_int, 2),
        "dG_per_100A2": dG_per_100,
        "sc_value": round(sc_val, 4),
        "packstat": round(packstat, 4),
        "delta_unsatHbonds": delta_unsat,
        "fa_rep_per_res": round(raw_fa_rep_per_res, 4),
        "fa_rep_qc_pass": fa_rep_qc_pass,
        "relaxed_pdb": str(out_pdb),
        "components": {
            "fa_atr": round(fa_atr, 3),
            "fa_sol_lk": round(fa_sol_lk, 3),
            "fa_rep": round(fa_rep, 3),
            "fa_elec": round(fa_elec, 3),
            "hbond": round(hbond, 3),
        },
    }


def run_stage_c_pyrosetta(
    target_id: str,
    work_dir: Path,
    dimer_pdb: Path,
    wt_seq: str,
    sampled_seqs: Dict[str, str],
    interface_union: List[int],
    max_workers: int,
    jran: int = 1111,
) -> Dict[str, Any]:
    """Run PyRosetta Ref2015 evaluation across WT + 4 sampled designs using spawn workers."""
    relaxed_dir = work_dir / "pyrosetta_relaxed"
    relaxed_dir.mkdir(parents=True, exist_ok=True)

    # Cap workers conservatively on large dimers (>=1,000 aa) to avoid 23 GB WSL2 RAM OOM
    effective_workers = min(max_workers, 2 if len(wt_seq) >= 500 else 4)
    print(f"  [PyRosetta] Evaluating 5 structures for {target_id} (workers={effective_workers}, jran={jran}) ...")

    variants = [("wt", wt_seq)] + [(k, v) for k, v in sampled_seqs.items()]
    tasks = [
        {
            "variant_name": vname,
            "dimer_pdb": str(dimer_pdb),
            "target_seq": vseq,
            "interface_union": interface_union,
            "out_relaxed_pdb": str(relaxed_dir / f"{target_id}_{vname}_relaxed.pdb"),
            "jran": jran,
        }
        for vname, vseq in variants
    ]

    results: Dict[str, Any] = {}
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=effective_workers, mp_context=ctx) as ex:
        futs = [ex.submit(_pyrosetta_eval_worker, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            vname, vdata = fut.result()
            results[vname] = vdata
            print(
                f"    {vname:22s}: dG_sep={vdata['dG_separated']:7.2f} REU | "
                f"dSASA={vdata['dSASA_int']:7.1f} A^2 | Sc={vdata['sc_value']:.3f} | "
                f"fa_rep/res={vdata['fa_rep_per_res']:.3f} ({'PASS' if vdata['fa_rep_qc_pass'] else 'FAIL'})"
            )

    # Compute QuatPack paired sign-convention deltas:
    # ddG_sng_minus_asm = dG_single - dG_asm (POSITIVE = assembly stabilizes!)
    wt_dg = results["wt"]["dG_separated"]
    deltas: Dict[str, Any] = {}
    for model_key in ("proteinmpnn", "solublempnn"):
        sng = results[f"{model_key}_single"]
        asm = results[f"{model_key}_assembly"]
        n_sng = max(1, sng["n_mut_per_chain"])
        n_asm = max(1, asm["n_mut_per_chain"])
        deltas[model_key] = {
            "ddG_sng_minus_asm": round(sng["dG_separated"] - asm["dG_separated"], 3),
            "ddG_des_wt_single_per_mut": round((sng["dG_separated"] - wt_dg) / n_sng, 3),
            "ddG_des_wt_asm_per_mut": round((asm["dG_separated"] - wt_dg) / n_asm, 3),
            "delta_sc_asm_minus_sng": round(asm["sc_value"] - sng["sc_value"], 4),
            "delta_unsat_asm_minus_sng": int(asm["delta_unsatHbonds"] - sng["delta_unsatHbonds"]),
            "delta_fa_atr_sng_minus_asm": round(sng["components"]["fa_atr"] - asm["components"]["fa_atr"], 3),
            "delta_fa_sol_lk_sng_minus_asm": round(sng["components"]["fa_sol_lk"] - asm["components"]["fa_sol_lk"], 3),
            "delta_fa_rep_sng_minus_asm": round(sng["components"]["fa_rep"] - asm["components"]["fa_rep"], 3),
            "delta_fa_elec_sng_minus_asm": round(sng["components"]["fa_elec"] - asm["components"]["fa_elec"], 3),
            "delta_hbond_sng_minus_asm": round(sng["components"]["hbond"] - asm["components"]["hbond"], 3),
        }

    results["deltas"] = deltas
    return results


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run Stage A (AF3+FreeSASA), Stage B (ProteinMPNN/SolubleMPNN), and Stage C (PyRosetta) for the QuatPack MDV vignette."
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/mdv_vignette/targets_manifest.json"),
        help="Path to targets_manifest.json generated by 91_mdv_vignette_download_and_prep.py.",
    )
    ap.add_argument(
        "--af3-dir",
        type=Path,
        default=Path("data/mdv_vignette/af3_outputs"),
        help="Directory containing <target_id>/ subfolders with unzipped AF3 Server outputs.",
    )
    ap.add_argument(
        "--mpnn-repo",
        type=Path,
        default=Path("external/ProteinMPNN"),
        help="Path to local ProteinMPNN repository containing protein_mpnn_run.py.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/mdv_vignette"),
        help="Output directory for intermediate files and canonical vignette_summary.json.",
    )
    ap.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Max PyRosetta spawn workers (auto-capped at 2 for >=500-aa monomers to prevent 23 GB WSL2 OOM).",
    )
    ap.add_argument("--seed", type=int, default=37, help="ProteinMPNN seed (QuatPack default: 37).")
    ap.add_argument("--jran", type=int, default=1111, help="PyRosetta -jran seed (QuatPack default: 1111).")
    ap.add_argument("--force-cpu", action="store_true", help="Force CPU execution for ProteinMPNN/SolubleMPNN.")
    ap.add_argument(
        "--skip-pyrosetta",
        action="store_true",
        help="Skip Stage C (PyRosetta) for fast Stage A+B dry testing.",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = detect_torch_device(force_cpu=args.force_cpu)
    print(f"[92] Starting QuatPack MDV Vignette Pipeline | MPNN device={device} | max_workers={args.max_workers}")

    summary: Dict[str, Any] = {
        "schema_version": "1.0",
        "protocol_reference": (
            "QuatPack §2.2-2.7 (FreeSASA 2.2.1 Tien-2013 theoretical MaxASA; "
            "ProteinMPNN/SolubleMPNN v_48_020 T=0.1 seed=37; "
            "PyRosetta Ref2015 8A shell FastRelax + 1000A rigid decomposition)"
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "targets": {},
    }

    for target_id, tinfo in manifest["targets"].items():
        print(f"\n================ {target_id} ({tinfo['display_name']}) ================")
        t_work = out_dir / "work" / target_id
        t_work.mkdir(parents=True, exist_ok=True)

        # Stage A: AF3 parsing, clean PDBs, FreeSASA, catalytic shell
        af3_target_dir = args.af3_dir / target_id
        af3_files = locate_af3_files(af3_target_dir)
        dimer_pdb = t_work / f"{target_id}_dimer.pdb"
        chainA_pdb = t_work / f"{target_id}_chainA.pdb"
        chainB_pdb = t_work / f"{target_id}_chainB.pdb"

        pdb_info = convert_mmcif_to_clean_pdbs(af3_files["cif"], dimer_pdb, chainA_pdb, chainB_pdb)
        seq_A = pdb_info["chain_seqs"]["A"]
        L = len(seq_A)

        sasa_info = compute_freesasa_compartments(dimer_pdb, chainA_pdb, chainB_pdb, pdb_info["chain_seqs"])
        cat_anchors = tinfo["catalytic_anchors"]["anchor_positions_1idx"]
        cat_shell = compute_catalytic_shell_union(pdb_info["chain_coords"], cat_anchors, radius_A=8.0)
        designable_iface = sorted(set(sasa_info["interface_union"]) - set(cat_shell))

        hom_cif = Path(tinfo["homolog_cif_path"]) if tinfo.get("homolog_cif_path") else None
        hom_rmsd = compute_homolog_ca_rmsd(
            pdb_info["chain_ca_coords"]["A"], seq_A, hom_cif, tinfo.get("homolog_chain", "A")
        )
        hom_dimer = compute_homolog_dimer_ca_rmsd(dimer_pdb, seq_A, hom_cif)
        af3_gates = evaluate_af3_gates(
            af3_files["summary_json"],
            af3_files["full_json"],
            pdb_info["chain_plddt"],
            sasa_info["interface_union"],
            L,
            hom_rmsd,
            dimer_pdb=dimer_pdb,
            homolog_dimer_info=hom_dimer,
        )
        print(
            f"  [Stage A] {af3_gates['assigned_tier']} | ipTM={af3_gates['iptm']:.3f} | "
            f"pTM={af3_gates['ptm']:.3f} | iface_pLDDT={af3_gates['interface_plddt_median']:.1f} | "
            f"iface_PAE={af3_gates['interface_pae_median_A']} A | "
            f"designable_iface={len(designable_iface)} (cat_frozen={len(cat_shell)})"
        )

        # Stage B: ProteinMPNN & SolubleMPNN
        mpnn_metrics, sampled_seqs = run_stage_b_mpnn(
            target_id=target_id,
            work_dir=t_work,
            dimer_pdb=dimer_pdb,
            chainA_pdb=chainA_pdb,
            seq_A=seq_A,
            comp_map_A=sasa_info["per_chain"]["A"],
            designable_positions=designable_iface,
            mpnn_repo=args.mpnn_repo,
            device=device,
            seed=args.seed,
        )

        # Stage C: PyRosetta Ref2015
        if args.skip_pyrosetta:
            pyro_results = None
        else:
            pyro_results = run_stage_c_pyrosetta(
                target_id=target_id,
                work_dir=t_work,
                dimer_pdb=dimer_pdb,
                wt_seq=seq_A,
                sampled_seqs=sampled_seqs,
                interface_union=sasa_info["interface_union"],
                max_workers=args.max_workers,
                jran=args.jran,
            )

        summary["targets"][target_id] = {
            "target_id": target_id,
            "display_name": tinfo["display_name"],
            "short_label": tinfo["short_label"],
            "organism": tinfo["organism"],
            "uniprot_accession": tinfo["uniprot"]["accession"],
            "homolog_pdb": tinfo["homolog_pdb"],
            "homolog_resolution_A": tinfo["homolog_resolution_A"],
            "construct_range": tinfo["construct_range"],
            "monomer_length": L,
            "total_dimer_residues": 2 * L,
            "af3": af3_gates,
            "compartments": {
                **sasa_info["counts_chainA"],
                "catalytic_shell_frozen": len(cat_shell),
                "designable_interface_union": len(designable_iface),
            },
            "mpnn": mpnn_metrics,
            "pyrosetta": pyro_results,
        }

    summary_path = out_dir / "vignette_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[92] Pipeline complete. Canonical summary written to: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())