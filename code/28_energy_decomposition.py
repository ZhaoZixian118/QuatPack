#!/usr/bin/env python3
"""Tied-design physical scoring with energy decomposition and saved poses.

Uses the protocol in 21_pyrosetta_iface_v2.py (global restrained FastRelax,
8 A shell relaxation, InterfaceAnalyzerMover with packed separated state) and
adds:
  1. term-wise bound-complex scoring (fa_sol + lk_ball_wtd, hbond, fa_atr,
     fa_rep, fa_elec);
  2. interface buried area and normalised interface energy
     (dG_separated / dSASA_int x 100);
  3. writing relaxed poses to disk so they can be reused.

Interface-core charged-residue counts are computed from the design sequence
and the compartment table."""
from __future__ import annotations

import collections
import csv
import os
import statistics
import sys

import pyrosetta
from pyrosetta import pose_from_pdb
from pyrosetta.rosetta.core.pack.task.operation import InitializeFromCommandline, RestrictToRepacking
from pyrosetta.rosetta.core.select.residue_selector import (
    NeighborhoodResidueSelector, OrResidueSelector, ResidueIndexSelector)
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
from pyrosetta.rosetta.protocols.relax import FastRelax
from pyrosetta.rosetta.protocols.simple_moves import MutateResidue

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUTS = os.path.join(ROOT, "data/raw/mpnn_inputs")
SEQS = os.environ.get("SEQS_DIR", os.path.join(ROOT, "results/sampled_seqs_tied"))
MANIFEST = os.environ.get("MANIFEST", os.path.join(ROOT, "results/mpnn_manifest_representatives.tsv"))
OUT = os.environ.get("PYROSETTA_OUT", os.path.join(ROOT, "results/pyrosetta_decomp.tsv"))
POSEDIR = os.environ.get("POSE_DIR", os.path.join(ROOT, "results/relaxed_poses"))
CLASSIF = os.path.join(ROOT, "results/interface_classification.tsv")

AA3 = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN",
       "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
       "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
       "Y": "TYR", "V": "VAL"}
CHARGED = set("DEKR")
SHELL = 8.0
FAREP_PER_RES_MAX = 2.0
SC = pyrosetta.rosetta.core.scoring


def init():
    # -constant_seed: FastRelax is stochastic; without a recorded seed the
    # relaxation cannot be reproduced bit for bit across runs. JARAN lets the
    # variance calibration rerun the same protocol with other seeds.
    jran = os.environ.get("JARAN", "1111")
    pyrosetta.init("-mute all -ignore_unrecognized_res 1 -ignore_zero_occupancy false "
                   f"-ex1 -ex2aro -use_input_sc -constant_seed -jran {jran}")


def assert_no_insertion_codes(pdb_path):
    """The design->residue mapping assumes residue numbers are contiguous.

    ProteinMPNN pads missing numbers with X in its FASTA, so index i maps to
    residue base+i. An insertion code (e.g. 100A) breaks that identity.
    """
    seen = set()
    with open(pdb_path) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            key = (line[21], line[22:27])
            if key in seen:
                continue
            seen.add(key)
            if line[26].strip():
                raise SystemExit(
                    f"insertion code {line[22:26]}{line[26].strip()} in {os.path.basename(pdb_path)} "
                    "breaks the base+i design mapping; use an alignment-based mapping")


def native_by_chain(pdb_path):
    out = collections.defaultdict(list)
    seen = set()
    with open(pdb_path) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            k = (line[21], line[22:27])
            if k in seen:
                continue
            seen.add(k)
            res3 = line[17:20].strip()
            out[line[21]].append((int(line[22:26]),
                                  next((a for a, t in AA3.items() if t == res3), "X")))
    return out


def parse_designs(fa_path):
    recs, header = [], None
    for line in open(fa_path):
        line = line.rstrip("\n")
        if line.startswith(">"):
            header = line
        elif line and "sample=" in (header or ""):
            recs.append(line.split("/"))
    return recs


def interface_chain_ids(pose):
    return [pose.pdb_info().chain(pose.chain_begin(i)) for i in range(1, pose.num_chains() + 1)]


def shell_relax(pose, sf, positions):
    if not positions:
        return pose
    sel = ResidueIndexSelector(",".join(str(p) for p in sorted(positions)))
    shell = NeighborhoodResidueSelector(sel, SHELL, True)
    movemap = pyrosetta.MoveMap()
    movemap.set_bb(False); movemap.set_chi(False); movemap.set_jump(False)
    dom = OrResidueSelector(sel, shell).apply(pose)
    for i in range(1, pose.total_residue() + 1):
        if dom[i]:
            movemap.set_bb(i, True); movemap.set_chi(i, True)
    movemap.set_jump(True)
    fr = FastRelax(sf, 1)
    fr.constrain_relax_to_start_coords(True)
    fr.set_movemap(movemap)
    fr.apply(pose)
    return pose


def bound_terms(pose, sf):
    """Score terms of the bound complex. Summing these over the bound state is a
    well-defined quantity even though it is not itself the binding free energy;
    the paired assembly-minus-single difference is what the analysis reports."""
    pose.energies().clear()
    sf(pose)
    te = pose.energies().total_energies()

    def g(k):
        # total_energies() is unweighted; apply the score-function weight.
        try:
            return float(te[k]) * float(sf.get_weight(k))
        except Exception:
            return 0.0

    return {"fa_sol_lk": g(SC.fa_sol) + g(SC.lk_ball_wtd),
            "hbond_total": (g(SC.hbond_sr_bb) + g(SC.hbond_lr_bb)
                            + g(SC.hbond_bb_sc) + g(SC.hbond_sc)),
            "fa_atr": g(SC.fa_atr), "fa_rep": g(SC.fa_rep), "fa_elec": g(SC.fa_elec)}


def score_interface(pose, chains_arg, sf):
    ia = InterfaceAnalyzerMover(chains_arg)
    ia.set_pack_input(False)
    ia.set_pack_separated(True)
    ia.set_scorefunction(sf)
    ia.apply(pose)
    dg = ia.get_interface_dG()
    try:
        hb = ia.get_interface_delta_hbond_unsat()
    except Exception:
        hb = ""
    try:
        dsasa = ia.get_interface_delta_sasa()
    except Exception:
        dsasa = float("nan")
    return dg, hb, dsasa


def fa_rep_raw_per_residue(pose, sf):
    # Raw (unweighted) fa_rep per residue, matching the 2.0-unit QC cutoff.
    # Ref2015 weights fa_rep by 0.55, so 2.0 raw units = 1.10 REU per residue.
    pose.energies().clear()
    sf(pose)
    tot = pose.energies().total_energies()[SC.fa_rep]
    return tot / pose.total_residue()


def ca_rmsd(pose_a, pose_b):
    return pyrosetta.rosetta.core.scoring.CA_rmsd(pose_a, pose_b)


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    models = (sys.argv[2].split(",") if len(sys.argv) > 2 else ["proteinmpnn"])

    init()
    sf = pyrosetta.get_score_function()
    os.makedirs(POSEDIR, exist_ok=True)

    iface_residues = collections.defaultdict(list)
    core_residues = collections.defaultdict(list)
    with open(CLASSIF) as fh:
        for rec in csv.DictReader(fh, delimiter="\t"):
            if rec["compartment"] in ("interface_core", "interface_rim"):
                iface_residues[rec["pdb"]].append((rec["auth_chain"], int(rec["auth_seq"])))
            if rec["compartment"] == "interface_core":
                core_residues[rec["pdb"]].append((rec["auth_chain"], int(rec["auth_seq"])))

    rows = list(csv.DictReader(open(MANIFEST), delimiter="\t"))
    if limit:
        rows = rows[:limit]

    # n_mutations / n_mut_core / dN_charged_core count the whole designed
    # assembly; *_pair counts only the two chains that the interface energy is
    # scored on (chains_arg). For higher-order oligomers the whole-assembly
    # counts exceed the scored pair and must not be used as regression
    # predictors for a two-chain ddG.
    cols = ["model", "pdb", "assembly_id", "context", "n_mutations",
            "dg_wt", "dg_design", "ddg", "ca_rmsd", "fa_rep_per_res", "qcm_pass",
            "unsat_hbonds", "dSASA_int", "dg_per_100A2",
            "fa_sol_lk", "hbond_total", "fa_atr", "fa_rep", "fa_elec",
            "n_mut_core", "dN_charged_core",
            "n_mutations_pair", "n_mut_core_pair", "dN_charged_core_pair"]
    new = not os.path.exists(OUT)
    fh = open(OUT, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
    if new:
        w.writeheader()

    for r in rows:
        pdb, asm = r["pdb"], r["assembly_id"]
        src = os.path.join(INPUTS, f"{pdb}_assembly{asm}.pdb")
        if not os.path.exists(src):
            continue
        assert_no_insertion_codes(src)
        natives = native_by_chain(src)
        nat_by_chain = {L: dict(v) for L, v in natives.items()}

        # exported chain ids (A, B, ...) differ from author chain ids (A, A-2,
        # ...) in every assembly with more than one copy. The compartment table
        # is keyed by author chain, and ignoring the map dropped every partner
        # copy from the interface selection, so only one side of the interface
        # was ever relaxed.
        exp2auth, auth2exp = {}, collections.defaultdict(list)
        cm_path = src.replace(".pdb", ".chainmap.tsv")
        if os.path.exists(cm_path):
            with open(cm_path) as cmfh:
                for x in csv.DictReader(cmfh, delimiter="\t"):
                    exp2auth[x["exported_chain"]] = x["auth_chain"]
                    auth2exp[x["auth_chain"]].append(x["exported_chain"])
        for L in natives:
            exp2auth.setdefault(L, L)
            if L not in auth2exp[L]:
                auth2exp[L].append(L)

        wt_ref = pose_from_pdb(src)
        chains = interface_chain_ids(wt_ref)
        if len(chains) < 2:
            continue
        chains_arg = "_".join(chains[:2])
        fr = FastRelax(sf, 1)
        fr.constrain_relax_to_start_coords(True)
        fr.apply(wt_ref)

        index = {}
        for i in range(1, wt_ref.total_residue() + 1):
            index[(wt_ref.pdb_info().chain(i), wt_ref.pdb_info().number(i))] = i
        iface_positions = []
        for (ac, an) in iface_residues.get(pdb, []):
            for ec in auth2exp.get(ac, []):
                if (ec, an) in index:
                    iface_positions.append(index[(ec, an)])
        if not iface_positions:
            continue

        wt_pose = wt_ref.clone()
        shell_relax(wt_pose, sf, iface_positions)
        wt_pose.dump_pdb(os.path.join(POSEDIR, f"{pdb}_wt.pdb"))
        wt_terms = bound_terms(wt_pose.clone(), sf)
        dg_wt, hb_wt, dsasa_wt = score_interface(wt_pose.clone(), chains_arg, sf)
        print(f"{pdb}: dG_wt {dg_wt:.2f}", flush=True)

        for model in models:
            for ctx in ("single", "assembly"):
                fa = os.path.join(SEQS, f"{model}_{pdb}_{ctx}.fa")
                if not os.path.exists(fa):
                    continue
                designs = parse_designs(fa)
                if not designs:
                    continue
                chains_seq = designs[0]
                letters = sorted(natives)
                if ctx == "single":
                    seq_by_chain = {L: chains_seq[0] for L in letters}
                else:
                    if len(chains_seq) != len(letters):
                        continue
                    seq_by_chain = dict(zip(letters, chains_seq))

                muts, positions = [], []
                for L in letters:
                    seq = seq_by_chain.get(L, "")
                    if not seq:
                        continue
                    # ProteinMPNN's FASTA pads crystal numbering gaps with X, so
                    # design index i corresponds to residue number base + i even
                    # when residues are missing from the coordinates; those
                    # numbers simply return None from nat and are skipped. An
                    # order-based (i-th present residue) mapping would shift
                    # every position after the first gap.
                    base = min(rn for rn, _ in natives[L])
                    nat = nat_by_chain[L]
                    for i, des in enumerate(seq):
                        resnum = base + i
                        wt = nat.get(resnum)
                        if wt is None or des in ("X", "-") or des == wt:
                            continue
                        muts.append((L, resnum, des))
                        if (L, resnum) in index:
                            positions.append(index[(L, resnum)])
                if not muts:
                    continue

                pose = wt_ref.clone()
                for L, resnum, des in muts:
                    i = index.get((L, resnum))
                    if i:
                        MutateResidue(i, AA3[des]).apply(pose)
                # Wild type and every design must be relaxed over the same 8 A
                # interface shell; relaxing only the mutated positions gives
                # single-chain designs (more mutations) a different movable
                # region than the wild type.
                shell_relax(pose, sf, sorted(set(iface_positions) | set(positions)))
                pose.dump_pdb(os.path.join(POSEDIR, f"{pdb}_{model}_{ctx}.pdb"))

                terms = bound_terms(pose.clone(), sf)
                dg, hb, dsasa = score_interface(pose.clone(), chains_arg, sf)
                rmsd = ca_rmsd(pose, wt_ref)
                fper = fa_rep_raw_per_residue(pose, sf)
                qcm = int(fper < FAREP_PER_RES_MAX)

                core_set = {(c, n) for (c, n) in core_residues.get(pdb, [])}
                pair_chains = set(chains[:2])
                n_mut_core, dNc = 0, 0
                n_mut_core_pair, dNc_pair = 0, 0
                for (L, resnum, des) in muts:
                    if (exp2auth.get(L, L), resnum) in core_set:
                        n_mut_core += 1
                        wt = nat_by_chain[L].get(resnum)
                        if wt:
                            dNc += int(des in CHARGED) - int(wt in CHARGED)
                        if L in pair_chains:
                            n_mut_core_pair += 1
                            if wt:
                                dNc_pair += int(des in CHARGED) - int(wt in CHARGED)

                dsasa_ok = dsasa == dsasa and dsasa > 0
                w.writerow({"model": model, "pdb": pdb, "assembly_id": asm,
                            "context": ctx, "n_mutations": len(muts),
                            "dg_wt": round(dg_wt, 2), "dg_design": round(dg, 2),
                            "ddg": round(dg - dg_wt, 2), "ca_rmsd": round(rmsd, 3),
                            "fa_rep_per_res": round(fper, 3), "qcm_pass": qcm,
                            "unsat_hbonds": hb,
                            "dSASA_int": round(dsasa, 1) if dsasa_ok else "",
                            "dg_per_100A2": round(dg / dsasa * 100, 4) if dsasa_ok else "",
                            "fa_sol_lk": round(terms["fa_sol_lk"], 2),
                            "hbond_total": round(terms["hbond_total"], 2),
                            "fa_atr": round(terms["fa_atr"], 2),
                            "fa_rep": round(terms["fa_rep"], 2),
                            "fa_elec": round(terms["fa_elec"], 2),
                            "n_mut_core": n_mut_core, "dN_charged_core": dNc,
                            "n_mutations_pair": sum(1 for (L, _, _) in muts
                                                    if L in pair_chains),
                            "n_mut_core_pair": n_mut_core_pair,
                            "dN_charged_core_pair": dNc_pair})
                fh.flush()
                print(f"  {model}/{ctx}: {len(muts)} muts "
                      f"({sum(1 for (L, _, _) in muts if L in pair_chains)} in scored pair) "
                      f"ddG {dg - dg_wt:+.1f} "
                      f"dSASA {dsasa:.0f} fa_sol+lK {terms['fa_sol_lk']:.0f} "
                      f"rmsd {rmsd:.2f} qc={qcm}", flush=True)
    fh.close()
    print(f"done -> {OUT}")


if __name__ == "__main__":
    main()
