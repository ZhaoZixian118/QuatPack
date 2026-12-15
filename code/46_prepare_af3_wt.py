#!/usr/bin/env python3
"""Prepare relaxed wild-type poses for the three AF3 pilot targets."""
import collections, csv, os, sys
import pyrosetta
from pyrosetta import pose_from_pdb
from pyrosetta.rosetta.core.select.residue_selector import NeighborhoodResidueSelector, OrResidueSelector, ResidueIndexSelector
from pyrosetta.rosetta.protocols.relax import FastRelax
ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUTS=os.path.join(ROOT,"data/raw/mpnn_inputs"); OUT=os.path.join(ROOT,"results/relaxed_poses")
CLASSIF=os.path.join(ROOT,"results/interface_classification.tsv")
TARGETS={"8E9Q":"1","4G85":"1","9L64":"1","7XT2":"1","9KJT":"1","1ZBH":"1"}
def shell_relax(pose,sf,pos):
    sel=ResidueIndexSelector(",".join(str(p) for p in sorted(pos)))
    shell=NeighborhoodResidueSelector(sel,8.0,True)
    mm=pyrosetta.MoveMap(); mm.set_bb(False); mm.set_chi(False); mm.set_jump(False)
    dom=OrResidueSelector(sel,shell).apply(pose)
    for i in range(1,pose.total_residue()+1):
        if dom[i]: mm.set_bb(i,True); mm.set_chi(i,True)
    mm.set_jump(True)
    fr=FastRelax(sf,1); fr.constrain_relax_to_start_coords(True); fr.set_movemap(mm); fr.apply(pose)
def main():
    pyrosetta.init("-mute all -ignore_unrecognized_res 1 -ignore_zero_occupancy false -ex1 -ex2aro -use_input_sc")
    sf=pyrosetta.get_score_function()
    comp=collections.defaultdict(list)
    for r in csv.DictReader(open(CLASSIF),delimiter="\t"):
        if r["compartment"] in ("interface_core","interface_rim"): comp[r["pdb"]].append((r["auth_chain"],int(r["auth_seq"])))
    only=sys.argv[1] if len(sys.argv)>1 else None
    for pdb,asm in TARGETS.items():
        if only and pdb!=only: continue
        if os.path.exists(os.path.join(OUT,f"{pdb}_wt.pdb")):
            print("exists",pdb); continue
        src=os.path.join(INPUTS,f"{pdb}_assembly{asm}.pdb")
        pose=pose_from_pdb(src)
        fr=FastRelax(sf,1); fr.constrain_relax_to_start_coords(True); fr.apply(pose)
        cm={}
        cp=src.replace(".pdb",".chainmap.tsv")
        if os.path.exists(cp):
            for x in csv.DictReader(open(cp),delimiter="\t"): cm[x["auth_chain"]]=x["exported_chain"]
        index={(pose.pdb_info().chain(i),pose.pdb_info().number(i)):i for i in range(1,pose.total_residue()+1)}
        pos=[index[(cm.get(a,a),n)] for a,n in comp.get(pdb,[]) if (cm.get(a,a),n) in index]
        shell_relax(pose,sf,pos)
        out=os.path.join(OUT,f"{pdb}_wt.pdb"); pose.dump_pdb(out); print(pdb,"->",out,flush=True)
if __name__=="__main__": main()
