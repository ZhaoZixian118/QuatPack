#!/usr/bin/env python3
"""Binding term decomposition at fixed rotamers (bound minus rigidly separated).

Scoring only the bound complex would mix changes in intra-chain solvation
with the interface penalty when a hydrophobic residue is changed to a charged
one. Here the separated state is the same bound conformation with the partner
chain translated 1000 A away and no repacking. Every intra-chain term is therefore
identical in the two states and cancels exactly; the difference isolates the
inter-chain contribution of each score term.

The interface energy from InterfaceAnalyzerMover uses a packed separated
state, so the sum of the rigid-separation terms differs from dG_separated by
the separated-state repacking term. That residual is reported per design and
as a paired median, rather than hidden.

Consistency requirement: dG and the rigid terms are evaluated on the SAME
pose, namely the two-chain unit containing the first two interface chains.
Scoring dG on the full assembly while differencing terms on the truncated
unit would let inter-chain contacts outside the first two chains leak into
`repack_residual`. The full-assembly dG written by 28 is kept only as a
cross-check column (`dg_iam_full`). A five-assembly sensitivity test showed
paired ddG agree between the two bases within 1 REU for four of five
assemblies, with 7MNK/ProteinMPNN as the outlier (Note S5).

Completeness: every score term that does not cancel between the bound and
rigidly separated states must be in TERMS; the script asserts this (max
leftover term < 0.01 REU) and asserts a positive buried area.
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import statistics
import sys

import pyrosetta
from pyrosetta import pose_from_pdb, Pose
from pyrosetta.rosetta.core.scoring import ScoreType
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TABLE = os.path.join(ROOT, "results/pyrosetta_decomp.tsv")
POSEDIR = os.path.join(ROOT, "results/relaxed_poses")
OUT = os.path.join(ROOT, "results/energy_binding_decomposition.tsv")
OUT_JSON = os.path.join(ROOT, "results/energy_binding_decomposition.json")

TERMS = ("fa_sol_lk", "fa_atr", "fa_rep", "fa_elec", "hbond", "fa_dun", "dslf_fa13")


def init():
    pyrosetta.init("-mute all -ignore_unrecognized_res 1 -ignore_zero_occupancy false "
                   "-ex1 -ex2aro -use_input_sc -constant_seed -jran 1111")


def terms(ps, sf):
    ps.energies().clear()
    sf(ps)
    te = ps.energies().total_energies()

    def g(k):
        # total_energies() holds UNWEIGHTED raw term values; multiply by the
        # score-function weight so the sum matches sf(pose).
        try:
            return float(te[k]) * float(sf.get_weight(k))
        except Exception:
            return 0.0

    return {"fa_sol_lk": g(ScoreType.fa_sol) + g(ScoreType.lk_ball_wtd),
            "fa_atr": g(ScoreType.fa_atr), "fa_rep": g(ScoreType.fa_rep),
            "fa_elec": g(ScoreType.fa_elec),
            "hbond": sum(g(x) for x in (ScoreType.hbond_sr_bb, ScoreType.hbond_lr_bb,
                                        ScoreType.hbond_bb_sc, ScoreType.hbond_sc)),
            "fa_dun": g(ScoreType.fa_dun), "dslf_fa13": g(ScoreType.dslf_fa13)}


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    init()
    sf = pyrosetta.get_score_function()
    def _has_area(r):
        try:
            return float(r.get("dSASA_int") or 0) > 0
        except (TypeError, ValueError):
            return False

    rows = [r for r in csv.DictReader(open(TABLE), delimiter="\t")
            if r.get("ddg") and _has_area(r)]
    if limit:
        rows = rows[:limit]

    out = []
    excluded = []
    bad_pdbs = set()
    for n, r in enumerate(rows, 1):
        if r.get("qcm_pass") != "1":
            continue
        path = os.path.join(POSEDIR, f"{r['pdb']}_{r['model']}_{r['context']}.pdb")
        if not os.path.exists(path):
            continue
        full = pose_from_pdb(path)
        if full.num_chains() < 2:
            continue
        pose = Pose(full, 1, full.chain_end(2))
        b = terms(pose.clone(), sf)
        # Every non-cancelling term must be in TERMS. Intra-chain terms are
        # identical in the two states and drop out; anything left over would
        # mean a missing term (e.g. dslf_fa13), so assert it is empty.
        pb = pose.clone()
        pb.energies().clear(); sf(pb)
        total_b = float(pb.energies().total_energy())
        sep = pose.clone()
        vec = pyrosetta.rosetta.numeric.xyzVector_double_t(1000.0, 0.0, 0.0)
        for i in range(1, sep.total_residue() + 1):
            if sep.chain(i) == 2:
                for a in range(1, sep.residue(i).natoms() + 1):
                    sep.residue(i).set_xyz(a, sep.residue(i).xyz(a) + vec)
        s = terms(sep, sf)
        sep.energies().clear(); sf(sep)
        total_sep = float(sep.energies().total_energy())
        d = {k: b[k] - s[k] for k in TERMS}
        rigid = sum(d.values())
        leftover = abs((total_b - total_sep) - rigid)
        assert leftover < 1e-2, f"{r['pdb']} {r['model']} {r['context']}: missing term {leftover:.3f} REU"
        # An inter-chain disulfide makes rigid separation meaningless: the
        # 1,000 A translation stretches a covalent bond and the dslf_fa13 term
        # explodes. InterfaceAnalyzer splits the chains into separate poses,
        # so the main-table dG is unaffected, but the decomposition must drop
        # these pairs rather than let 1e7-scale values enter any average.
        if abs(d["dslf_fa13"]) > 1.0:
            # Exclude the whole PDB, not just this row: keeping the other
            # model/context rows would select on designs that happen to
            # mutate a cysteine and therefore avoid the covalent link.
            bad_pdbs.add(r["pdb"])
            excluded.append({"pdb": r["pdb"], "model": r["model"],
                             "dslf_fa13_diff": round(d["dslf_fa13"], 1)})
            continue
        # dG and the rigid terms are scored on the same truncated pose.
        ch = pose.pdb_info().chain(1) + "_" + pose.pdb_info().chain(pose.chain_begin(2))
        ia = InterfaceAnalyzerMover(ch)
        ia.set_pack_input(False)
        ia.set_pack_separated(True)
        ia.set_scorefunction(sf)
        ia.apply(pose)
        dg = float(ia.get_interface_dG())
        dsasa = float(ia.get_interface_delta_sasa())
        assert dsasa > 0.0, f"{r['pdb']} {r['model']} {r['context']}: non-positive buried area {dsasa}"
        assert dg == dg and abs(dg) < 1e4, f"{r['pdb']} {r['model']} {r['context']}: dG {dg}"
        row = {"pdb": r["pdb"], "model": r["model"], "context": r["context"],
               "dg_iam": round(dg, 2), "dg_iam_full": round(float(r["dg_design"]), 2),
               "dSASA_2chain": round(dsasa, 1),
               "rigid_sum": round(rigid, 2),
               "repack_residual": round(dg - rigid, 2),
               **{k: round(v, 2) for k, v in d.items()}}
        out.append(row)
        if n % 25 == 0:
            print(f"  {n}/{len(rows)}", flush=True)

    out = [x for x in out if x["pdb"] not in bad_pdbs]
    with open(OUT, "w", newline="") as fh:
        if out:
            w = csv.DictWriter(fh, fieldnames=list(out[0].keys()), delimiter="\t")
            w.writeheader(); w.writerows(out)

    per = collections.defaultdict(dict)
    for r in out:
        if r["context"] in ("single", "assembly"):
            per[(r["pdb"], r["model"])][r["context"]] = r
    pairs = [v for v in per.values() if len(v) == 2]
    summary = {"rows": len(out), "pairs": len(pairs), "excluded_disulfide_pdbs": sorted(bad_pdbs), "excluded_pairs": excluded, "terms": {}}
    for k in ("fa_sol_lk", "fa_atr", "fa_rep", "fa_elec", "hbond", "fa_dun",
              "dslf_fa13", "rigid_sum", "repack_residual", "dg_iam", "dg_iam_full"):
        vals = [v["single"][k] - v["assembly"][k] for v in pairs]
        if vals:
            summary["terms"][k] = {"median_paired_diff": round(statistics.median(vals), 2),
                                   "mean_paired_diff": round(statistics.mean(vals), 2)}
    json.dump(summary, open(OUT_JSON, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
