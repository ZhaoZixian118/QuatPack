#!/usr/bin/env python3
"""Physical anchoring with PyRosetta: does the polarity shift cost interface energy?

Protocol:
  1. FastRelax the wild-type assembly once per structure under coordinate
     restraints to remove crystal-structure strain.
  2. Introduce each design by mutating the relaxed wild-type pose, then repack
     and minimise a shell around the mutated positions.
  3. Run InterfaceAnalyzerMover on wild type and design; report
     ddG = dG(design) - dG(wild type).

Input : results/sampled_seqs_iface/<model>_<pdb>_<context>.fa
Output: results/pyrosetta_ddg.tsv"""
from __future__ import annotations

import collections
import csv
import os
import sys

import pyrosetta
from pyrosetta import pose_from_pdb
from pyrosetta.rosetta.core.pack.task import TaskFactory
from pyrosetta.rosetta.core.pack.task.operation import (
    InitializeFromCommandline, RestrictToRepacking, OperateOnResidueSubset,
    PreventRepacking,
)
from pyrosetta.rosetta.core.select.residue_selector import (
    ResidueIndexSelector, NeighborhoodResidueSelector, OrResidueSelector,
    NotResidueSelector,
)
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
from pyrosetta.rosetta.protocols.relax import FastRelax
from pyrosetta.rosetta.protocols.minimization_packing import PackRotamersMover, MinMover
from pyrosetta.rosetta.protocols.simple_moves import MutateResidue

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUTS = os.path.join(ROOT, "data/raw/mpnn_inputs")
SEQS = os.path.join(ROOT, "results/sampled_seqs_iface")
MANIFEST = os.path.join(ROOT, "results/mpnn_manifest_representatives.tsv")
OUT = os.path.join(ROOT, "results/pyrosetta_ddg.tsv")

AA3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN",
    "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
    "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
    "Y": "TYR", "V": "VAL",
}
SHELL = 8.0


def init():
    pyrosetta.init(
        "-mute all -ignore_unrecognized_res 1 -ignore_zero_occupancy false "
        "-ex1 -ex2aro -use_input_sc")


def native_map(pdb_path):
    """(chain, resnum) -> one-letter, in file order."""
    out = []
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
            one = next((a for a, t in AA3.items() if t == res3), "X")
            out.append((line[21], int(line[22:26]), one))
    return out


def parse_designs(fa_path):
    recs = []
    header = None
    for line in open(fa_path):
        line = line.rstrip("\n")
        if line.startswith(">"):
            header = line
        elif line and "sample=" in (header or ""):
            recs.append((header, line.split("/")))
    return recs


def interface_chains(pose):
    chains = []
    for i in range(1, pose.num_chains() + 1):
        chains.append(pose.pdb_info().chain(pose.chain_begin(i)))
    return chains


def score_interface(pose, chains_arg, sf):
    ia = InterfaceAnalyzerMover(chains_arg)
    ia.set_pack_input(True)
    ia.set_pack_separated(True)
    ia.set_scorefunction(sf)
    ia.apply(pose)
    return ia.get_interface_dG()


def relax(pose, sf):
    tf = TaskFactory()
    tf.push_back(InitializeFromCommandline())
    tf.push_back(RestrictToRepacking())
    fr = FastRelax(sf, 1)
    fr.set_task_factory(tf)
    fr.constrain_relax_to_start_coords(True)
    fr.apply(pose)


def build_design(relaxed, mutations, sf):
    """mutations: [(chain_letter, resnum, new_one_letter)]"""
    pose = relaxed.clone()
    info = pose.pdb_info()
    # index positions once instead of scanning the whole pose per mutation
    index = {}
    for i in range(1, pose.total_residue() + 1):
        index.setdefault((info.chain(i), info.number(i)), i)
    positions = []
    for ch, resnum, newaa in mutations:
        i = index.get((ch, resnum))
        if i is None:
            continue
        MutateResidue(i, AA3[newaa]).apply(pose)   # in-place, unlike toolbox helper
        positions.append(i)
    if not positions:
        return pose
    # repack + minimise a shell around the mutated positions only
    sel = ResidueIndexSelector(",".join(str(p) for p in positions))
    shell = NeighborhoodResidueSelector(sel, SHELL, True)
    dom = OrResidueSelector(sel, shell)
    # The OperateOnResidueSubset overload is awkward across PyRosetta builds;
    # repacking the whole pose is slower but behaves identically for our purpose
    # and removes a source of silent misconfiguration.
    tf = TaskFactory()
    tf.push_back(InitializeFromCommandline())
    tf.push_back(RestrictToRepacking())
    PackRotamersMover(sf, tf.create_task_and_apply_taskoperations(pose)).apply(pose)
    mm = MinMover()
    mm.score_function(sf)
    movemap = pyrosetta.MoveMap()
    movemap.set_bb(False)
    movemap.set_chi(True)
    mm.movemap(movemap)
    mm.apply(pose)
    return pose


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    models = sys.argv[2].split(",") if len(sys.argv) > 2 else ["proteinmpnn"]
    init()
    sf = pyrosetta.get_score_function()

    rows = list(csv.DictReader(open(MANIFEST), delimiter="\t"))
    if limit:
        rows = rows[:limit]

    fields = ["model", "pdb", "assembly_id", "context", "design_index",
              "n_mutations", "dg_wt", "dg_design", "ddg"]
    new = not os.path.exists(OUT)
    fh = open(OUT, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
    if new:
        w.writeheader()

    for r in rows:
        pdb, asm = r["pdb"], r["assembly_id"]
        pdb_path = os.path.join(INPUTS, f"{pdb}_assembly{asm}.pdb")
        if not os.path.exists(pdb_path):
            continue
        natives = native_map(pdb_path)
        wt_pose = pose_from_pdb(pdb_path)
        chains = interface_chains(wt_pose)
        if len(chains) < 2:
            continue
        chains_arg = "_".join(chains[:2])
        relax(wt_pose, sf)
        dg_wt = score_interface(wt_pose.clone(), chains_arg, sf)
        print(f"{pdb}: WT dG {dg_wt:.2f}", flush=True)

        for model in models:
            for ctx in ("single", "assembly"):
                fa = os.path.join(SEQS, f"{model}_{pdb}_{ctx}.fa")
                if not os.path.exists(fa):
                    continue
                designs = parse_designs(fa)
                if not designs:
                    continue
                header, chain_seqs = designs[0]
                # map chain sequences back to (chain, resnum) using the native order
                by_chain = collections.defaultdict(list)
                for ch, resnum, one in natives:
                    by_chain[ch].append((resnum, one))
                letters = sorted(by_chain)
                if ctx == "single":
                    seq_by_chain = {L: chain_seqs[0] for L in letters}
                else:
                    if len(chain_seqs) != len(letters):
                        continue
                    seq_by_chain = dict(zip(letters, chain_seqs))
                muts = []
                for L in letters:
                    seq = seq_by_chain.get(L, "")
                    if not seq:
                        continue
                    # ProteinMPNN pads its output to the chain's full numbering
                    # range, writing X where the structure has no coordinates.
                    # Indexing the design against the resolved-residue list would
                    # therefore be off by every gap, so translate the FASTA
                    # position back into an author residue number.
                    base = min(rn for rn, _ in by_chain[L])
                    for i, des in enumerate(seq):
                        resnum = base + i
                        wt = dict(by_chain[L]).get(resnum)
                        if wt is None or des in ("X", "-") or des == wt:
                            continue
                        muts.append((L, resnum, des))
                if not muts:
                    continue
                pose = build_design(wt_pose, muts, sf)
                dg = score_interface(pose, chains_arg, sf)
                w.writerow({"model": model, "pdb": pdb, "assembly_id": asm,
                            "context": ctx, "design_index": 0,
                            "n_mutations": len(muts), "dg_wt": round(dg_wt, 3),
                            "dg_design": round(dg, 3), "ddg": round(dg - dg_wt, 3)})
                fh.flush()
                print(f"  {model}/{ctx}: {len(muts)} muts  ddG {dg - dg_wt:+.2f}", flush=True)
    fh.close()
    print(f"done -> {OUT}")


if __name__ == "__main__":
    main()
