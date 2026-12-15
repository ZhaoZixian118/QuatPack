#!/usr/bin/env python3
"""Thread AF3-derived MPNN designs onto the relaxed crystal backbone and score."""
import collections, csv, json, os, statistics, sys
import pyrosetta
from pyrosetta import pose_from_pdb
from pyrosetta.rosetta.core.pack.task.operation import InitializeFromCommandline, RestrictToRepacking
from pyrosetta.rosetta.core.select.residue_selector import NeighborhoodResidueSelector, OrResidueSelector, ResidueIndexSelector
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
from pyrosetta.rosetta.protocols.relax import FastRelax
from pyrosetta.rosetta.protocols.simple_moves import MutateResidue
from Bio import Align
from Bio.Align import substitution_matrices

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUTS=os.path.join(ROOT,"data/raw/mpnn_inputs")
POSES=os.path.join(ROOT,"results/relaxed_poses")
SEQS=os.environ.get("SEQS_DIR",os.path.join(ROOT,"results/sampled_seqs_af3"))
CLASSIF=os.path.join(ROOT,"results/interface_classification.tsv")
OUT=os.environ.get("AF3_CLOSED_OUT",os.path.join(ROOT,"results/af3_closed_loop.tsv"))
TARGETS={"8E9Q":"1","4G85":"1","9L64":"1","7XT2":"1","9KJT":"1","1ZBH":"1"}
AA3={"A":"ALA","R":"ARG","N":"ASN","D":"ASP","C":"CYS","Q":"GLN","E":"GLU",
     "G":"GLY","H":"HIS","I":"ILE","L":"LEU","K":"LYS","M":"MET","F":"PHE",
     "P":"PRO","S":"SER","T":"THR","W":"TRP","Y":"TYR","V":"VAL"}
SHELL=8.0
AA1={v:k for k,v in AA3.items()}

def natives(path):
    out=collections.defaultdict(list); seen=set()
    for l in open(path):
        if not l.startswith("ATOM"): continue
        k=(l[21],l[22:27])
        if k in seen: continue
        seen.add(k); out[l[21]].append((int(l[22:26]), AA1.get(l[17:20].strip(),"X"), l[26].strip()))
    return out

def seq_of(nat): return "".join(a for _,a,_ in nat)

def designs(fa):
    recs=[]; h=None; rec=[]; orders=[]; header_order=None
    for l in open(fa):
        l=l.rstrip("\n")
        if l.startswith(">"):
            h=l
            # designed_chains is written only on the native (first) header,
            # not on the per-sample headers; capture it there and attach it
            # to every sample record.
            mo=__import__("re").search(r"designed_chains=\[([^\]]*)\]",h)
            if mo and mo.group(1).strip():
                header_order=[x.strip().strip("'\"") for x in mo.group(1).split(",")]
        elif l and "sample=" in (h or ""):
            recs.append(l.split("/"))
            m=__import__("re").search(r"seq_recovery=([0-9.]+)",h or "")
            rec.append(float(m.group(1)) if m else None)
            orders.append(header_order)
    return recs, rec, orders

def shell_relax(pose,sf,positions):
    sel=ResidueIndexSelector(",".join(str(p) for p in sorted(positions)))
    shell=NeighborhoodResidueSelector(sel,SHELL,True)
    mm=pyrosetta.MoveMap(); mm.set_bb(False); mm.set_chi(False); mm.set_jump(False)
    dom=OrResidueSelector(sel,shell).apply(pose)
    for i in range(1,pose.total_residue()+1):
        if dom[i]: mm.set_bb(i,True); mm.set_chi(i,True)
    mm.set_jump(True)
    fr=FastRelax(sf,1); fr.constrain_relax_to_start_coords(True); fr.set_movemap(mm); fr.apply(pose)

def score(pose,chains,sf):
    ia=InterfaceAnalyzerMover(chains); ia.set_pack_input(False); ia.set_pack_separated(True); ia.set_scorefunction(sf)
    ia.apply(pose); return ia.get_interface_dG(), ia.get_interface_delta_sasa()

def main():
    pyrosetta.init("-mute all -ignore_unrecognized_res 1 -ignore_zero_occupancy false -ex1 -ex2aro -use_input_sc -constant_seed -jran 37")
    sf=pyrosetta.get_score_function()
    comp=collections.defaultdict(list)
    for r in csv.DictReader(open(CLASSIF),delimiter="\t"):
        if r["compartment"] in ("interface_core","interface_rim"):
            comp[r["pdb"]].append((r["auth_chain"],int(r["auth_seq"]),r.get("icode","").strip()))
    aligner=Align.PairwiseAligner(); aligner.substitution_matrix=substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score=-11; aligner.extend_gap_score=-1
    rows=[]
    only=sys.argv[1] if len(sys.argv)>1 else None
    for pdb,asm in TARGETS.items():
        if only and pdb!=only: continue
        cpath=os.path.join(INPUTS,f"{pdb}_assembly{asm}.pdb")
        nat=natives(cpath); letters=sorted(nat)
        wt=pose_from_pdb(os.path.join(POSES,f"{pdb}_wt.pdb"))
        chains=[wt.pdb_info().chain(wt.chain_begin(i)) for i in range(1,wt.num_chains()+1)]
        chains_arg="_".join(chains[:2])
        index={(wt.pdb_info().chain(i),wt.pdb_info().number(i),wt.pdb_info().icode(i).strip()):i for i in range(1,wt.total_residue()+1)}
        # crystal interface positions: one auth chain can map to several exported copies
        cm=collections.defaultdict(list)
        cp=cpath.replace(".pdb",".chainmap.tsv")
        if os.path.exists(cp):
            for x in csv.DictReader(open(cp),delimiter="\t"):
                cm[x["auth_chain"]].append(x["exported_chain"])
        iface=[]
        iface_auth_keys=set()
        for a,n,ic in comp.get(pdb,[]):
            iface_auth_keys.add((n,ic))
            for ec in cm.get(a,[a]):
                if (ec,n,ic) in index: iface.append(index[(ec,n,ic)])
        iface=sorted(set(iface))
        iface_union=sorted({index[(L,n,ic)] for L in letters for (n,ic) in iface_auth_keys if (L,n,ic) in index})
        mask_check=bool(os.environ.get("MASK_CHECK"))
        if mask_check:
            wt_relaxed=wt
            dg_wt=dsasa_wt=0.0
        else:
            wt_relaxed=wt.clone(); shell_relax(wt_relaxed,sf,iface)
            dg_wt,dsasa_wt=score(wt_relaxed.clone(),chains_arg,sf)
        for ctx in ("assembly","single"):
            fa=os.path.join(SEQS,f"proteinmpnn_{pdb}_{ctx}.fa")
            if not os.path.exists(fa): continue
            ds,recs,orders=designs(fa)
            if not ds: continue
            seqs=ds[0]
            order=orders[0]
            assert order is not None, f"Missing designed_chains in FASTA header for {fa}"
            if ctx=="single":
                assert len(seqs)==1 and len(order)==1, (pdb,ctx,order,len(seqs))
                seq_by_chain={L:seqs[0] for L in letters}
            else:
                assert len(order)==len(seqs)==len(set(order)), (pdb,ctx,order,len(seqs))
                assert set(order)==set(letters), (pdb,ctx,set(order),set(letters))
                seq_by_chain=dict(zip(order,seqs))
            pose=wt_relaxed.clone(); muts=[]
            for L in letters:
                des=seq_by_chain.get(L,""); natseq=seq_of(nat[L])
                if not des: continue
                al=aligner.align(natseq,des)[0]
                for (c0,c1),(d0,d1) in zip(al.aligned[0],al.aligned[1]):
                    for k in range(c1-c0):
                        ci=c0+k; di=d0+k
                        if ci>=len(nat[L]) or di>=len(des): continue
                        wt_aa=nat[L][ci][1]; des_aa=des[di]; ic=nat[L][ci][2]
                        if des_aa in AA3 and des_aa!=wt_aa:
                            resnum=nat[L][ci][0]
                            if (L,resnum,ic) in index:
                                pi=index[(L,resnum,ic)]
                                assert wt_relaxed.residue(pi).name1()==wt_aa, (pdb,L,resnum,ic,wt_aa,wt_relaxed.residue(pi).name1())
                                muts.append((L,resnum,ic,des_aa))
            mut_pos=[index[(L,resnum,ic)] for L,resnum,ic,aa in muts if (L,resnum,ic) in index]
            _extra_chain = sorted(set(mut_pos) - set(iface))
            _extra_union = sorted(set(mut_pos) - set(iface_union))
            if _extra_chain or mask_check:
                print(
                    f"[mask] {pdb} {ctx}: outside_chain_iface={len(_extra_chain)}/{len(mut_pos)} "
                    f"(outside_union_iface={len(_extra_union)}/{len(mut_pos)}; "
                    f"iface={len(iface)}, union={len(iface_union)})",
                    flush=True,
                )
            if mask_check:
                continue
            for L,resnum,ic,aa in muts: MutateResidue(index[(L,resnum,ic)],AA3[aa]).apply(pose)
            shell_relax(pose,sf,iface+mut_pos)
            dg,dsasa=score(pose.clone(),chains_arg,sf)
            # MPNN's seq_recovery is the fraction of designed (interface)
            # positions that match the input structure; global identity over
            # fixed positions is not the recovery metric used in the paper.
            rec = recs[0] if recs else None
            nmut=len(muts)
            nmut_pair=sum(1 for L,resnum,ic,aa in muts if L in chains[:2])
            rows.append({"pdb":pdb,"context":ctx,"n_mutations":nmut,
                         "dg_wt":round(dg_wt,2),"dg_design":round(dg,2),
                         "ddg":round(dg-dg_wt,2),"recovery":round(rec,4) if rec is not None else "",
                         "dSASA_wt":round(dsasa_wt,1),"dSASA_design":round(dsasa,1),
                         "n_mutations_scored_pair":nmut_pair,
                         "ddg_per_mut":round((dg-dg_wt)/nmut_pair,4) if nmut_pair else "",
                         "dg_design_per_100A2":round(100*dg/dsasa,3) if dsasa else "",
                         "dg_wt_per_100A2":round(100*dg_wt/dsasa_wt,3) if dsasa_wt else "",
                         "rel_ddg_pct_wt":round(100*(dg-dg_wt)/abs(dg_wt),2) if dg_wt else ""})
            print(rows[-1],flush=True)
    if os.environ.get("MASK_CHECK"):
        print("[mask] MASK_CHECK complete; skipped writing", OUT, flush=True)
        return
    if not rows:
        raise SystemExit(f"No rows scored; refusing to overwrite {OUT}")
    with open(OUT,"w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0].keys()),delimiter="\t"); w.writeheader(); w.writerows(rows)
    print("wrote",OUT)

if __name__=="__main__": main()
