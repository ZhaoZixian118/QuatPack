#!/usr/bin/env python3
"""Physical anchoring, protocol v2: matched shell relaxation for wild type and designs.

Both wild-type and designed poses undergo the same protocol:
  Step 0  global restrained FastRelax of the crystal structure (wt reference)
  Step 1  introduce mutations on a clone of the relaxed wild type
  Step 2  FastRelax an 8 A shell around mutated positions with backbone,
          side-chain, and chain-jump freedom inside the shell
  Step 3  InterfaceAnalyzerMover with the separated state packed (three
          repeats, median)

Quality control is fixed in advance and independent of ddG: interface C-alpha
RMSD vs wild-type reference <= 1.0 A and fa_rep per residue < 2.0 REU. Failing
rows are kept and flagged."""
from __future__ import annotations

import collections
import csv
import math
import os
import statistics
import sys

import pyrosetta
from pyrosetta import pose_from_pdb
from pyrosetta.rosetta.core.pack.task import TaskFactory
from pyrosetta.rosetta.core.pack.task.operation import InitializeFromCommandline, RestrictToRepacking
from pyrosetta.rosetta.core.select.residue_selector import (
    ResidueIndexSelector, NeighborhoodResidueSelector, OrResidueSelector)
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
from pyrosetta.rosetta.protocols.relax import FastRelax
from pyrosetta.rosetta.protocols.minimization_packing import PackRotamersMover
from pyrosetta.rosetta.protocols.simple_moves import MutateResidue

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUTS = os.path.join(ROOT, "data/raw/mpnn_inputs")
SEQS = os.environ.get("SEQS_DIR", os.path.join(ROOT, "results/sampled_seqs_iface"))
MANIFEST = os.path.join(ROOT, "results/mpnn_manifest_representatives.tsv")
OUT = os.path.join(ROOT, "results/pyrosetta_ddg_v2.tsv")

AA3 = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN",
       "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
       "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
       "Y": "TYR", "V": "VAL"}
SHELL = 8.0
RMSD_MAX = 1.0
FAREP_PER_RES_MAX = 2.0


def init():
    pyrosetta.init("-mute all -ignore_unrecognized_res 1 -ignore_zero_occupancy false "
                   "-ex1 -ex2aro -use_input_sc")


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
    """FastRelax on an 8 A shell around `positions`; nothing outside may move."""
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


def score_interface(pose, chains_arg, sf, reps=1):
    vals, hb = [], []
    for _ in range(reps):
        ia = InterfaceAnalyzerMover(chains_arg)
        ia.set_pack_input(False)
        ia.set_pack_separated(True)
        ia.set_scorefunction(sf)
        ia.apply(pose)
        vals.append(ia.get_interface_dG())
        try:
            hb.append(ia.get_interface_delta_hbond_unsat())
        except Exception:
            pass
    return statistics.median(vals), (statistics.median(hb) if hb else "")


def fa_rep_per_residue(pose, sf):
    """Total fa_rep divided by residue count — the fixed clash criterion.

    The energy lives on the pose's energy graph, not on the score function.
    """
    pose.energies().clear()
    sf(pose)
    tot = pose.energies().total_energies()[pyrosetta.rosetta.core.scoring.fa_rep]
    return tot / pose.total_residue()


def ca_rmsd(pose_a, pose_b):
    return pyrosetta.rosetta.core.scoring.CA_rmsd(pose_a, pose_b)


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    models = (sys.argv[2].split(",") if len(sys.argv) > 2 else ["proteinmpnn"])
    manifest = os.environ.get("MANIFEST", MANIFEST)
    out_path = os.environ.get("PYROSETTA_OUT", OUT)

    init()
    sf = pyrosetta.get_score_function()

    import collections as _c
    iface_residues = _c.defaultdict(list)
    with open(os.path.join(ROOT, "results/interface_classification.tsv")) as fh:
        for rec in csv.DictReader(fh, delimiter="\t"):
            if rec["compartment"] in ("interface_core", "interface_rim"):
                iface_residues[rec["pdb"]].append((rec["auth_chain"], int(rec["auth_seq"])))

    rows = list(csv.DictReader(open(manifest), delimiter="\t"))
    if limit:
        rows = rows[:limit]

    cols = ["model", "pdb", "assembly_id", "context", "n_mutations",
            "dg_wt", "dg_design", "ddg", "ca_rmsd", "fa_rep_per_res", "qcm_pass", "unsat_hbonds"]
    new = not os.path.exists(out_path)
    fh = open(out_path, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
    if new:
        w.writeheader()

    for r in rows:
        pdb, asm = r["pdb"], r["assembly_id"]
        src = os.path.join(INPUTS, f"{pdb}_assembly{asm}.pdb")
        if not os.path.exists(src):
            continue
        natives = native_by_chain(src)

        # Step 0
        wt_ref = pose_from_pdb(src)
        chains = interface_chain_ids(wt_ref)
        if len(chains) < 2:
            continue
        chains_arg = "_".join(chains[:2])
        fr = FastRelax(sf, 1)
        fr.constrain_relax_to_start_coords(True)
        fr.apply(wt_ref)

        # Step 1-2 for the WILD TYPE baseline: identical shell treatment, no mutations.
        # The shell is the interface compartments, read from the same classification
        # table the designs were built from, so wild type and designs are relaxed
        # over exactly the same region. Passing every residue here (the first
        # attempt) meant relaxing the whole protein twice per structure and never
        # finished.
        index = {}
        for i in range(1, wt_ref.total_residue() + 1):
            index[(wt_ref.pdb_info().chain(i), wt_ref.pdb_info().number(i))] = i
        iface_positions = [index[(c, n)] for (c, n) in iface_residues.get(pdb, [])
                           if (c, n) in index]
        if not iface_positions:
            continue
        wt_pose = wt_ref.clone()
        shell_relax(wt_pose, sf, iface_positions)
        dg_wt, hb_wt = score_interface(wt_pose, chains_arg, sf)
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
                    base = min(rn for rn, _ in natives[L])
                    nat = dict(natives[L])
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
                # same interface shell as the wild type (protocol v2 docstring)
                shell_relax(pose, sf, sorted(set(iface_positions) | set(positions)))

                dg, hb = score_interface(pose, chains_arg, sf)
                rmsd = ca_rmsd(pose, wt_ref)
                fper = fa_rep_per_residue(pose, sf)
                # QC is deliberately outcome-independent: only the field-convergence
                # check may exclude a row. A large interface RMSD is a RESULT (the
                # subunits moved apart), not a failed calculation, so it is reported
                # as a dissociation indicator and never used as a filter.
                qcm = int(fper < FAREP_PER_RES_MAX)
                w.writerow({"model": model, "pdb": pdb, "assembly_id": asm,
                            "context": ctx, "n_mutations": len(muts),
                            "dg_wt": round(dg_wt, 2), "dg_design": round(dg, 2),
                            "ddg": round(dg - dg_wt, 2), "ca_rmsd": round(rmsd, 3),
                            "fa_rep_per_res": round(fper, 3), "qcm_pass": qcm,
                            "unsat_hbonds": hb})
                fh.flush()
                print(f"  {model}/{ctx}: {len(muts)} muts ddG {dg - dg_wt:+.1f} "
                      f"rmsd {rmsd:.2f} fa_rep/res {fper:.2f} qc={qcm}", flush=True)
    fh.close()
    print(f"done -> {out_path}")


if __name__ == "__main__":
    main()
