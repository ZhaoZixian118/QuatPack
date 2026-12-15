#!/usr/bin/env python3
"""ESM-IF1 teacher-forced per-position distributions for the benchmark assays."""
import csv, os, sys, time
import numpy as np, torch
torch.serialization.add_safe_globals([__import__("argparse").Namespace])
from esm.pretrained import load_model_and_alphabet_local
from esm.inverse_folding import multichain_util, util
from esm.inverse_folding.util import CoordBatchConverter
ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WEIGHTS=os.environ.get("ESMIF1_WEIGHTS", os.path.join(ROOT, "weights/esm_if1_gvp4_t16_142M_UR50.pt"))
OUT=os.path.join(ROOT,"results/pg_bench/esm"); os.makedirs(OUT,exist_ok=True)
AA="ACDEFGHIKLMNPQRSTVWY"
def per_position(model,alphabet,path,target):
    st=util.load_structure(path); chains=util.get_chains(st)
    if target not in chains: raise RuntimeError("target missing")
    coords,seqs=multichain_util.extract_coords_from_complex(st)
    seq=seqs[target]; L=len(seq)
    allc=multichain_util._concatenate_coords(coords,target)
    bc=CoordBatchConverter(alphabet)
    c,conf,strs,tokens,pm=bc([(allc,None,seq)])
    with torch.no_grad(): logits,_=model.forward(c,pm,conf,tokens[:,:-1])
    idx=torch.tensor([alphabet.get_idx(a) for a in AA])
    return torch.log_softmax(logits[0][:,:L].T[:,idx],dim=-1).numpy(),seq
def order(path,chain):
    out=[];seen=set()
    for l in open(path):
        if not l.startswith("ATOM") or l[21]!=chain: continue
        k=(int(l[22:26]),l[26].strip())
        if k in seen: continue
        seen.add(k); out.append(k)
    return out
rows=list(csv.DictReader(open(os.path.join(ROOT,"results/pg_bench/manifest.tsv")),delimiter="\t"))
model,alphabet=load_model_and_alphabet_local(WEIGHTS); model.eval()
for r in rows:
    if r["DMS_id"].startswith("DLG4_RAT"): continue
    for kind in ("assembly","single"):
        dst=os.path.join(OUT,f"{r['DMS_id']}_{kind}.npz")
        if os.path.exists(dst): continue
        src=os.path.join(ROOT,"results/pg_bench",f"{r['DMS_id']}_{kind}.pdb")
        t=time.time()
        try:
            lp,seq=per_position(model,alphabet,src,r["target_chain"])
        except Exception as e:
            print("fail",r["DMS_id"],kind,e,flush=True); continue
        ordr=order(src,r["target_chain"])
        if len(ordr)!=lp.shape[0]:
            print("len mismatch",r["DMS_id"],kind,len(ordr),lp.shape[0],flush=True); continue
        np.savez_compressed(dst,logp=lp.astype(np.float32),
            order=np.array([f"{a}|{b}" for a,b in ordr]),seq=seq)
        print("ok",r["DMS_id"],kind,round(time.time()-t,1),flush=True)
print("done")
