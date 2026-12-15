#!/usr/bin/env python3
"""ESM-IF1 on the two remaining tasks that do not need AF3: SKEMPI binding
affinity and top-K shortlist enrichment. Teacher forcing exactly as in 29.
"""
from __future__ import annotations
import argparse, collections, csv, itertools, json, os, re, statistics, sys
import numpy as np, torch
torch.serialization.add_safe_globals([argparse.Namespace])
from esm.pretrained import load_model_and_alphabet_local
from esm.inverse_folding import multichain_util, util
from esm.inverse_folding.util import CoordBatchConverter

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WEIGHTS=os.environ.get("ESMIF1_WEIGHTS", os.path.join(ROOT, "weights/esm_if1_gvp4_t16_142M_UR50.pt"))
CLASSIF=os.path.join(ROOT,"results/interface_classification.tsv")
MANIFEST=os.path.join(ROOT,"results/mpnn_manifest_representatives.tsv")
SKEMPI_TSV=os.path.join(ROOT,"results/skempi_validation.tsv")
SKEMPI_IN=os.path.join(ROOT,"data/raw/skempi/mpnn_inputs")
MPNN_IN=os.path.join(ROOT,"data/raw/mpnn_inputs")
AA="ACDEFGHIKLMNPQRSTVWY"; CHARGED="DEKR"; HYDROPHOBIC="AVLIMFW"
AA3={"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E",
     "GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F",
     "PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V"}

def load_model():
    m,a=load_model_and_alphabet_local(WEIGHTS); m.eval(); return m,a

def per_position_lp(model, alphabet, path, target=None):
    st=util.load_structure(path)
    chains=util.get_chains(st)
    if target is None: target=chains[0]
    if target not in chains: raise RuntimeError("target chain missing")
    coords,seqs=multichain_util.extract_coords_from_complex(st)
    seq=seqs[target]; L=len(seq)
    allc=multichain_util._concatenate_coords(coords,target)
    bc=CoordBatchConverter(alphabet)
    c,conf,strs,tokens,pm=bc([(allc,None,seq)])
    with torch.no_grad(): logits,_=model.forward(c,pm,conf,tokens[:,:-1])
    idx=torch.tensor([alphabet.get_idx(a) for a in AA])
    lp=torch.log_softmax(logits[0][:,:L].T[:,idx],dim=-1).numpy()
    return lp, seq

def pdb_order(path, chain):
    out=[]; seen=set()
    for line in open(path):
        if not line.startswith("ATOM") or line[21]!=chain: continue
        k=(int(line[22:26]), line[26].strip())
        if k in seen: continue
        seen.add(k); out.append(k)
    return out

def spearman(x,y):
    from scipy.stats import spearmanr
    if len(x)<10: return None
    r=spearmanr(x,y); return {"n":len(x),"rho":round(float(r.statistic),3),"p":float(r.pvalue)}

def skempi():
    model,alphabet=load_model(); print("model loaded",flush=True)
    rows=list(csv.DictReader(open(SKEMPI_TSV),delimiter="\t"))
    out=[]
    for pdb,g in itertools.groupby(rows,key=lambda r:r["pdb"]):
        g=list(g); target=g[0]["chain"]
        for kind in ("assembly","full","single"):
            path=os.path.join(SKEMPI_IN,f"{pdb}_{kind}.pdb")
            if not os.path.exists(path): continue
            try: lp,seq=per_position_lp(model,alphabet,path,target)
            except Exception as e: print("skip",pdb,kind,e,flush=True); continue
            order=pdb_order(path,target)
            if len(order)!=lp.shape[0]: print("len mismatch",pdb,kind,len(order),lp.shape[0]); continue
            pos={k:i for i,k in enumerate(order)}
            for r in g:
                key=(int(r["resnum"]), (r["icode"] or "").strip())
                i=pos.get(key)
                if i is None: continue
                wi=AA.index(r["wt"]); mi=AA.index(r["mut"])
                r[f"pred_{kind}"]=float(lp[i,mi]-lp[i,wi])
        for r in g: out.append(r)
    # dedup representative PDB per component as in 35
    comp=collections.defaultdict(list)
    for r in out: comp[r["holdout_component"]].append(r)
    reps={}
    for c,rs in comp.items():
        per=collections.Counter(r["pdb"] for r in rs)
        cor=collections.Counter(r["pdb"] for r in rs if r["location"] in ("COR","RIM"))
        reps[c]=max(per,key=lambda p:(cor[p],per[p],p))
    ded=[r for r in out if reps[r["holdout_component"]]==r["pdb"]]
    res={"n_all":len(out),"n_dedup":len(ded),"cor":{}}
    for cls,names in (("COR",{"COR"}),("RIM_SUR",{"RIM","SUR"}),("RIM",{"RIM"}),("SUR",{"SUR"})):
        res["cor"][cls]={}
        for kind in ("assembly","full","single"):
            sub=[r for r in ded if r["location"] in names and r.get(f"pred_{kind}") is not None]
            res["cor"][cls][kind]=spearman([float(r["ddG_bind"]) for r in sub],
                                           [r[f"pred_{kind}"] for r in sub])
    json.dump(res,open(os.path.join(ROOT,"results/esmif_skempi.json"),"w"),indent=1)
    with open(os.path.join(ROOT,"results/esmif_skempi.tsv"),"w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(out[0].keys()),delimiter="\t",extrasaction="ignore")
        w.writeheader(); w.writerows(out)
    print(json.dumps(res,indent=1))

def topk():
    model,alphabet=load_model(); print("model loaded",flush=True)
    comp=collections.defaultdict(dict)
    for r in csv.DictReader(open(CLASSIF),delimiter="\t"):
        comp[r["pdb"]][(r["auth_chain"],r["auth_seq"])]=r["compartment"]
    rows=list(csv.DictReader(open(MANIFEST),delimiter="\t"))
    out=[]
    for n,r in enumerate(rows,1):
        pdb,asm=r["pdb"],r["assembly_id"]
        ap=os.path.join(MPNN_IN,f"{pdb}_assembly{asm}.pdb"); sp=os.path.join(MPNN_IN,f"{pdb}_single.pdb")
        if not (os.path.exists(ap) and os.path.exists(sp)): continue
        # chainmap
        cm={}
        cp=ap.replace(".pdb",".chainmap.tsv")
        if os.path.exists(cp):
            for x in csv.DictReader(open(cp),delimiter="\t"): cm[x["exported_chain"]]=x["auth_chain"]
        try:
            st=util.load_structure(ap); chains=util.get_chains(st); ch=chains[0]
            la,seq=per_position_lp(model,alphabet,ap,ch)
            ls,_=per_position_lp(model,alphabet,sp,ch)
        except Exception as e:
            print("skip",pdb,e,flush=True); continue
        order=pdb_order(ap,ch)
        if len(order)!=la.shape[0]: continue
        auth=cm.get(ch,ch)
        cand=[]
        for i,(res,ic) in enumerate(order):
            if i>=len(seq): break
            wt=seq[i]
            if wt not in AA: continue
            wi=AA.index(wt)
            cls=comp.get(pdb,{}).get((auth,str(res)))
            if not cls: continue
            for mi,aa in enumerate(AA):
                if aa==wt: continue
                cand.append((float(la[i,mi]-la[i,wi]), cls, (auth,res), aa, float(ls[i,mi]-ls[i,wi])))
        pos_by_cls=collections.defaultdict(set)
        for x in cand: pos_by_cls[x[1]].add(x[2])
        npos=sum(len(v) for v in pos_by_cls.values())
        p_core=len(pos_by_cls["interface_core"])/npos if npos else 0.0
        for K in (10,20,50):
            a_top=sorted(cand,key=lambda x:-x[0])[:K]
            s_top=sorted(cand,key=lambda x:-x[4])[:K]
            a_core_pos={x[2] for x in a_top if x[1]=="interface_core"}
            s_core_pos={x[2] for x in s_top if x[1]=="interface_core"}
            a_uniq={x[2] for x in a_top}; s_uniq={x[2] for x in s_top}
            out.append({"pdb":pdb,"K":K,"assembly_core":len(a_core_pos),"single_core":len(s_core_pos),
                        "assembly_unique":len(a_uniq),"single_unique":len(s_uniq),"p_core":round(p_core,5),
                        "assembly_excess":round(len(a_core_pos)-len(a_uniq)*p_core,4),
                        "single_excess":round(len(s_core_pos)-len(s_uniq)*p_core,4)})
        if n%10==0: print(n,flush=True)
    with open(os.path.join(ROOT,"results/esmif_topk.tsv"),"w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(out[0].keys()),delimiter="\t"); w.writeheader(); w.writerows(out)
    # cluster-level excess (30% identity), as in 30_topk_cluster_stats.py
    link={}
    for r in csv.DictReader(open(os.path.join(ROOT,"results/enzyme_homo_link.tsv")),delimiter="\t"):
        link[(r["pdb"],r["assembly_id"])]=r["uniprot"]
    clu={}
    for line in open(os.path.join(ROOT,"data/derived/clusters_30pct.tsv")):
        q=line.split()
        if len(q)>=2: clu[q[0]]=q[0]; clu[q[1]]=q[0]
    asm_by_pdb={}
    for r in csv.DictReader(open(MANIFEST),delimiter="\t"): asm_by_pdb[r["pdb"]]=r["assembly_id"]
    def ckey(p):
        u=link.get((p,asm_by_pdb.get(p,"")),"")
        return clu.get(u,p)
    from scipy.stats import wilcoxon
    summ={}
    for K in (10,20,50):
        sub=[r for r in out if r["K"]==K]
        d={}
        for mode in ("assembly","single"):
            by=collections.defaultdict(list)
            for r in sub: by[ckey(r["pdb"])].append(r[f"{mode}_excess"])
            vals=[statistics.median(v) for v in by.values()]
            d[mode]={"median_core":statistics.median(r[f"{mode}_core"] for r in sub),
                     "mean_core":round(statistics.mean(r[f"{mode}_core"] for r in sub),2),
                     "n_clusters":len(vals),
                     "cluster_median_excess":round(statistics.median(vals),4),
                     "wilcoxon_p_two_sided":float(wilcoxon(vals).pvalue)}
        summ[K]={"n":len(sub),**d}
    json.dump(summ,open(os.path.join(ROOT,"results/esmif_topk.json"),"w"),indent=1)
    print(json.dumps(summ,indent=1))

if __name__=="__main__":
    mode=sys.argv[1] if len(sys.argv)>1 else "skempi"
    (skempi if mode=="skempi" else topk)()
