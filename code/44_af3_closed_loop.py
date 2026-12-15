#!/usr/bin/env python3
"""End-to-end AF3 design test: AF3 predicted assembly -> ProteinMPNN design -> crystal backbone.

Stages:
  prep    convert AF3 model_0.cif to PDB, build fixed-position masks by transferring
          the crystal interface compartments through a sequence alignment
  sample  run ProteinMPNN with tied positions on the predicted assembly and single
  thread  apply the sampled sequences to the crystal backbone by alignment
  energy  shell-relax and score the threaded designs with PyRosetta"""
from __future__ import annotations
import argparse, collections, csv, json, os, subprocess, sys
import numpy as np
from Bio import Align
from Bio.Align import substitution_matrices
import gemmi

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AF3=os.path.join(ROOT,"data/af3"); OUT=os.path.join(ROOT,"data/af3/mpnn_inputs")
FIX=os.path.join(ROOT,"data/af3/fixed"); TIED=os.path.join(ROOT,"data/af3/tied")
SEQS=os.path.join(ROOT,"results/sampled_seqs_af3")
MPNN_DIR=os.environ.get("PROTEINMPNN_DIR", os.path.join(ROOT,"external/ProteinMPNN"))
MPNN=os.path.join(MPNN_DIR,"protein_mpnn_run.py")
PY=os.environ.get("QUATPACK_PYTHON","python3")
WEIGHTS=os.path.join(MPNN_DIR,"vanilla_model_weights")
INPUTS=os.path.join(ROOT,"data/raw/mpnn_inputs")
CLASSIF=os.path.join(ROOT,"results/interface_classification.tsv")
TARGETS={"T03_8E9Q":("8E9Q","1"),"T04_4G85":("4G85","1"),"T05_9L64":("9L64","1"),
         "T01_7XT2":("7XT2","1"),"T02_8AMR":("8AMR","1"),"T06_6POA":("6POA","1"),
         "T08_5VR6":("5VR6","1"),"T12_1C4T":("1C4T","1"),"T10_9KJT":("9KJT","1"),
         "T22_1ZBH":("1ZBH","1")}
AA3={"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E",
     "GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F",
     "PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V"}

def read_pdb_chains(path):
    out=collections.defaultdict(list); seen=set()
    for line in open(path):
        if not line.startswith("ATOM"): continue
        k=(line[21],line[22:27])
        if k in seen: continue
        seen.add(k); out[line[21]].append(int(line[22:26]))
    return out

def chainmap(path):
    m={}; p=path.replace(".pdb",".chainmap.tsv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p),delimiter="\t"): m[r["exported_chain"]]=r["auth_chain"]
    return m

def seq_from_pdb(path, chain):
    seq=[]; seen=set()
    for line in open(path):
        if not line.startswith("ATOM") or line[21]!=chain: continue
        k=line[22:27]
        if k in seen: continue
        seen.add(k); seq.append(AA3.get(line[17:20].strip(),"X"))
    return "".join(seq)

def af3_to_pdb(cif, pdb):
    st=gemmi.read_structure(cif); st.setup_entities()
    # remove non-polymer/water
    st.remove_alternative_conformations(); st.remove_hydrogens()
    st.remove_ligands_and_waters()
    st.write_pdb(pdb)

def prep():
    os.makedirs(OUT,exist_ok=True); os.makedirs(FIX,exist_ok=True); os.makedirs(TIED,exist_ok=True)
    aligner=Align.PairwiseAligner(); aligner.substitution_matrix=substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score=-11; aligner.extend_gap_score=-1
    comp=collections.defaultdict(dict)
    for r in csv.DictReader(open(CLASSIF),delimiter="\t"):
        comp[r["pdb"]][(r["auth_chain"],int(r["auth_seq"]))]=r["compartment"]
    for tag,(pdb,asm) in TARGETS.items():
        cif=os.path.join(AF3,tag,"natural","model_0.cif")
        apdb=os.path.join(OUT,f"{pdb}_af3assembly.pdb")
        spdb=os.path.join(OUT,f"{pdb}_af3single.pdb")
        af3_to_pdb(cif,apdb)
        # single: keep chain A only
        st=gemmi.read_structure(apdb); m=st[0]
        while len(m) > 1:
            removed=False
            for ch in list(m):
                if ch.name!="A":
                    m.remove_chain(ch.name); removed=True; break
            if not removed: break
        st.write_pdb(spdb)
        cpath=os.path.join(INPUTS,f"{pdb}_assembly{asm}.pdb")
        cm=chainmap(cpath)
        af_chains=read_pdb_chains(apdb)
        fixed={}
        # transfer crystal non-interface positions to AF3 indices per chain
        for ac in sorted(af_chains):
            afseq=seq_from_pdb(apdb,ac)
            # find crystal chain with best identity
            best=None
            for cc in read_pdb_chains(cpath):
                cs=seq_from_pdb(cpath,cc)
                al=aligner.align(cs,afseq)[0]
                # str(al) is a formatted alignment block, not two aligned
                # strings; character indexing it returns constant garbage.
                matches=sum(1 for (c0,c1),(a0,a1) in zip(al.aligned[0],al.aligned[1])
                            for k in range(c1-c0) if cs[c0+k]==afseq[a0+k])
                ident=matches/max(len(cs),len(afseq),1)
                if best is None or ident>best[0]: best=(ident,cc,al)
            ident,cc,al=best; auth=cm.get(cc,cc)
            cnums=read_pdb_chains(cpath)[cc]; afn=af_chains[ac]
            # Only interface positions are designable; everything else is fixed,
            # including AF3 residues whose crystal counterparts have no density
            # (they are absent from the alignment and from the classification).
            designable=set()
            for (c0,c1),(a0,a1) in zip(al.aligned[0],al.aligned[1]):
                for k in range(c1-c0):
                    ci=c0+k; ai=a0+k
                    if ci>=len(cnums) or ai>=len(afn): continue
                    cls=comp.get(pdb,{}).get((auth,cnums[ci]))
                    if cls in ("interface_core","interface_rim"):
                        designable.add(int(ai)+1)
            fixed[ac]=[i for i in range(1,len(afn)+1) if i not in designable]
        name=f"{pdb}_af3assembly"
        json.dump({name:fixed},open(os.path.join(FIX,f"{pdb}_assembly.json"),"w"))
        # single: same fixed list for chain A
        json.dump({f"{pdb}_af3single":{"A":fixed.get("A",[])}},open(os.path.join(FIX,f"{pdb}_single.json"),"w"))
        # tied positions across all chains, position k
        lens={L:len(v) for L,v in af_chains.items()}; n=min(lens.values())
        tied=[{L:[k] for L in sorted(af_chains)} for k in range(1,n+1)]
        json.dump({name:tied},open(os.path.join(TIED,f"{pdb}_assembly.json"),"w"))
        json.dump({f"{pdb}_af3single":{}},open(os.path.join(TIED,f"{pdb}_single.json"),"w"))
        print(tag,"prepared",len(af_chains),"chains",{L:len(v) for L,v in af_chains.items()},"fixed",{k:len(v) for k,v in fixed.items()})

def sample():
    os.makedirs(SEQS,exist_ok=True)
    for tag,(pdb,asm) in TARGETS.items():
        for ctx,pdbf in (("assembly",f"{pdb}_af3assembly.pdb"),("single",f"{pdb}_af3single.pdb")):
            src=os.path.join(OUT,pdbf); marker=os.path.join(SEQS,f"proteinmpnn_{pdb}_{ctx}.fa")
            if os.path.exists(marker): continue
            cmd=[PY,MPNN,"--pdb_path",src,"--out_folder",SEQS,"--num_seq_per_target","3",
                 "--sampling_temp","0.1","--batch_size","1","--model_name","v_48_020",
                 "--path_to_model_weights",WEIGHTS,"--seed","37",
                 "--fixed_positions_jsonl",os.path.join(FIX,f"{pdb}_{ctx}.json")]
            tied=os.path.join(TIED,f"{pdb}_{ctx}.json")
            if ctx=="assembly": cmd+=["--tied_positions_jsonl",tied]
            r=subprocess.run(cmd,capture_output=True,text=True)
            out=os.path.join(SEQS,"seqs",pdbf.replace(".pdb",".fa"))
            if r.returncode==0 and os.path.exists(out): os.replace(out,marker); print("sampled",marker)
            else: print("FAIL",pdb,ctx,r.stderr[-300:])

if __name__=="__main__":
    stage=sys.argv[1] if len(sys.argv)>1 else "prep"
    globals()[stage]()
