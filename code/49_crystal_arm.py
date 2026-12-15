#!/usr/bin/env python3
"""Experimental-assembly positive-control designs for the six closed-loop targets.

Interface positions are fixed per homologous auth_seq across all copies (union),
and symmetric positions are tied by auth_seq, not by list index. A residue that
exists in only one copy is fixed in that copy.
"""
import collections, csv, json, os, subprocess, sys
ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUTS=os.path.join(ROOT,"data/raw/mpnn_inputs"); CLASSIF=os.path.join(ROOT,"results/interface_classification.tsv")
FIX=os.path.join(ROOT,"data/crystal_arm/fixed"); TIED=os.path.join(ROOT,"data/crystal_arm/tied"); SEQS=os.path.join(ROOT,"results/sampled_seqs_crystal")
MPNN_DIR=os.environ.get("PROTEINMPNN_DIR", os.path.join(ROOT,"external/ProteinMPNN"))
MPNN=os.path.join(MPNN_DIR,"protein_mpnn_run.py"); PY=os.environ.get("QUATPACK_PYTHON","python3")
WEIGHTS=os.path.join(MPNN_DIR,"vanilla_model_weights")
TARGETS={"8E9Q":"1","4G85":"1","9L64":"1","7XT2":"1","1ZBH":"1","9KJT":"1"}
FORCE=os.environ.get("FORCE","0")=="1"

def chain_residues(path):
    """chain -> [(auth_seq, icode)] in PDB order, plus local 1-based index."""
    out=collections.defaultdict(list); seen=set()
    for l in open(path):
        if not l.startswith("ATOM"): continue
        k=(l[21],l[22:27])
        if k in seen: continue
        seen.add(k)
        out[l[21]].append((int(l[22:26]), l[26].strip()))
    return out

def chainmap(path):
    m={}; p=path.replace(".pdb",".chainmap.tsv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p),delimiter="\t"):
            m[r["exported_chain"]]=r["auth_chain"]
    return m

def main():
    os.makedirs(FIX,exist_ok=True); os.makedirs(TIED,exist_ok=True); os.makedirs(SEQS,exist_ok=True)
    comp=collections.defaultdict(dict)
    for r in csv.DictReader(open(CLASSIF),delimiter="\t"):
        comp[r["pdb"]][(r["auth_chain"],int(r["auth_seq"]))]=r["compartment"]
    for pdb,asm in TARGETS.items():
        src=os.path.join(INPUTS,f"{pdb}_assembly{asm}.pdb"); cm=chainmap(src); ch=chain_residues(src)
        iface_auth=set()
        # union over copies: if any copy calls this auth_seq interface, design it everywhere
        for L,res in ch.items():
            auth=cm.get(L,L)
            for n,_ in res:
                if comp[pdb].get((auth,n)) in ("interface_core","interface_rim"):
                    iface_auth.add(n)
        fixed={}; local_index={}
        for L,res in ch.items():
            local_index[L]={n:i+1 for i,(n,_) in enumerate(res)}
            fixed[L]=[i+1 for i,(n,_) in enumerate(res) if n not in iface_auth]
            if not (0<len(fixed[L])<len(res)):
                raise SystemExit(f"{pdb} {L}: fixed positions {len(fixed[L])}/{len(res)}")
        name=f"{pdb}_assembly{asm}"
        json.dump({name:fixed},open(os.path.join(FIX,f"{pdb}.json"),"w"))
        # tie by auth_seq across copies; only groups present in >=2 chains
        groups=collections.defaultdict(dict)
        for L,res in ch.items():
            for i,(n,_) in enumerate(res):
                groups[n][L]=i+1
        tied=[{L:[idx] for L,idx in g.items()} for n,g in sorted(groups.items()) if len(g)>=2]
        json.dump({name:tied},open(os.path.join(TIED,f"{pdb}.json"),"w"))
        marker=os.path.join(SEQS,f"proteinmpnn_{pdb}_assembly.fa")
        if os.path.exists(marker) and not FORCE:
            print("exists (set FORCE=1 to resample)",pdb); continue
        cmd=[PY,MPNN,"--pdb_path",src,"--out_folder",SEQS,"--num_seq_per_target","3",
             "--sampling_temp","0.1","--batch_size","1","--model_name","v_48_020",
             "--path_to_model_weights",WEIGHTS,"--seed","37",
             "--fixed_positions_jsonl",os.path.join(FIX,f"{pdb}.json"),
             "--tied_positions_jsonl",os.path.join(TIED,f"{pdb}.json")]
        r=subprocess.run(cmd,capture_output=True,text=True)
        out=os.path.join(SEQS,"seqs",f"{pdb}_assembly{asm}.fa")
        if r.returncode==0 and os.path.exists(out): os.replace(out,marker); print("sampled",pdb)
        else: print("FAIL",pdb,r.stderr[-300:])
if __name__=="__main__": main()
