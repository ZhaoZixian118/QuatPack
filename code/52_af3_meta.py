#!/usr/bin/env python3
"""Fetch RCSB metadata for the 24 AF3 validation targets and compute
stoichiometry/leakage sensitivity statistics."""
import csv, json, os, statistics
import requests
from scipy.stats import spearmanr

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ACC=os.path.join(ROOT,"results/af3_accuracy.tsv")
OUT=os.path.join(ROOT,"results/af3_target_meta.tsv")
URL="https://data.rcsb.org/graphql"
Q="""query($id:String!){entry(entry_id:$id){
 rcsb_accession_info{deposit_date initial_release_date}
 rcsb_entry_info{experimental_method resolution_combined deposited_polymer_monomer_count polymer_entity_count_protein polymer_entity_count_nucleic_acid polymer_entity_count_DNA polymer_entity_count_RNA}
 struct{title}
 rcsb_entry_container_identifiers{polymer_entity_ids non_polymer_entity_ids}
 polymer_entities{entity_poly{rcsb_entity_polymer_type} rcsb_polymer_entity{pdbx_description}}
}}"""
rows=list(csv.DictReader(open(ACC),delimiter="\t"))
pdbs=[r["pdb"] for r in rows]
out=[]
for p in pdbs:
    try:
        r=requests.post(URL,json={"query":Q,"variables":{"id":p}},timeout=30).json()["data"]["entry"]
    except Exception as e:
        print("fail",p,e); out.append({"pdb":p}); continue
    info=r.get("rcsb_entry_info") or {}; acc=r.get("rcsb_accession_info") or {}
    types=[(e.get("entity_poly") or {}).get("rcsb_entity_polymer_type","") for e in (r.get("polymer_entities") or [])]
    descs=[(e.get("rcsb_polymer_entity") or {}).get("pdbx_description","") for e in (r.get("polymer_entities") or [])]
    out.append({"pdb":p,"title":(r.get("struct") or {}).get("title",""),
                "method":info.get("experimental_method",""),
                "resolution":info.get("resolution_combined",[None])[0] if isinstance(info.get("resolution_combined"),list) else info.get("resolution_combined"),
                "deposit_date":(acc.get("deposit_date") or "")[:10],
                "release_date":(acc.get("initial_release_date") or "")[:10],
                "n_protein_entities":info.get("polymer_entity_count_protein"),
                "n_rna_entities":info.get("polymer_entity_count_RNA"),
                "n_dna_entities":info.get("polymer_entity_count_DNA"),
                "n_nucleic_entities":info.get("polymer_entity_count_nucleic_acid"),
                "polymer_types":";".join(types),
                "entity_descriptions":" | ".join(descs)[:300]})
with open(OUT,"w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(out[0].keys()),delimiter="\t"); w.writeheader(); w.writerows(out)
# merge accuracy flags
acc={r["pdb"]:r for r in rows}
for r in out:
    a=acc[r["pdb"]]
    r["n_chains"]=int(a["n_chains"]); r["iptm"]=float(a["iptm"])
    r["irmsd"]=float(a["interface_core_rmsd"]); r["recovery"]=float(a["core_contact_recovery"])
    r["success"]=int(r["irmsd"]<=4.0 and r["recovery"]>=0.5)
cut="2021-09-30"
pre=sum(1 for r in out if r["release_date"] and r["release_date"]<cut)
res={"n":len(out),"n_pre_af3_cutoff":pre,"cutoff":cut,
     "n_cryoem":sum(1 for r in out if (r["method"] or "").upper() in ("EM","ELECTRON MICROSCOPY")),
     "n_rna_complex":sum(1 for r in out if (r["n_rna_entities"] or 0)>0),
     "n_dna_complex":sum(1 for r in out if (r["n_dna_entities"] or 0)>0)}
for k in (2,3,4):
    sub=[r for r in out if r["n_chains"]==k]
    res[f"chain{k}"]={"n":len(sub),"success":sum(r["success"] for r in sub)}
res["spearman_iptm_nchains"]=float(spearmanr([r["iptm"] for r in out],[r["n_chains"] for r in out]).statistic)
# partial Spearman(iptm, success | n_chains): rank residuals
import numpy as np
def rank(x):
    o=np.argsort(np.argsort(x)); return o.astype(float)
x=rank([r["iptm"] for r in out]); y=rank([r["success"] for r in out]); z=rank([r["n_chains"] for r in out])
def resid(a,b):
    A=np.c_[np.ones(len(b)),b]; return a-A@np.linalg.lstsq(A,a,rcond=None)[0]
res["partial_spearman_iptm_success_given_nchains"]=float(np.corrcoef(resid(x,z),resid(y,z))[0,1])
# bootstrap AUC and Youden threshold
def auc(x,y):
    x=np.asarray(x,float); y=np.asarray(y,int)
    pos=x[y==1]; neg=x[y==0]
    if len(pos)==0 or len(neg)==0: return float("nan")
    return float(((pos[:,None]>neg[None,:]).sum()+0.5*(pos[:,None]==neg[None,:]).sum())/(len(pos)*len(neg)))
def youden(x,y):
    best=(-1,None)
    for t in sorted(set(x)):
        tp=np.mean(np.asarray(x)[np.asarray(y)==1]>=t) if any(np.asarray(y)==1) else 0
        fp=np.mean(np.asarray(x)[np.asarray(y)==0]>=t) if any(np.asarray(y)==0) else 0
        if tp-fp>best[0]: best=(tp-fp,float(t))
    return best[1]
rng=np.random.default_rng(20261208)
xs=[r["iptm"] for r in out]; ys=[r["success"] for r in out]
bs_auc=[]; bs_tau=[]
for _ in range(10000):
    idx=rng.integers(0,len(out),len(out))
    xb=[xs[i] for i in idx]; yb=[ys[i] for i in idx]
    if len(set(yb))<2: continue
    bs_auc.append(auc(xb,yb)); bs_tau.append(youden(xb,yb))
res["auc_boot"]={"auc":auc(xs,ys),"ci95":[float(np.percentile(bs_auc,2.5)),float(np.percentile(bs_auc,97.5))],
                 "n_boot":len(bs_auc)}
res["tau_boot"]={"tau":youden(xs,ys),"ci95":[float(np.percentile(bs_tau,2.5)),float(np.percentile(bs_tau,97.5))]}
res["spearman_p"]={"recovery":float(spearmanr(xs,[r["recovery"] for r in out]).pvalue),
                   "irmsd":float(spearmanr(xs,[r["irmsd"] for r in out]).pvalue)}
# sensitivity: drop flagged artificial/hetero/RNA entries
flagged={"3SB5","1SND","7A20","1ZBH"}
sub=[r for r in out if r["pdb"] not in flagged]
res["sensitivity_drop4"]={"n":len(sub),"success":sum(r["success"] for r in sub),
   "spearman_iptm_recovery":float(spearmanr([r["iptm"] for r in sub],[r["recovery"] for r in sub]).statistic),
   "chain_counts":{k:sum(1 for r in sub if r["n_chains"]==k) for k in (2,3,4)}}
json.dump(res,open(os.path.join(ROOT,"results/af3_target_meta.json"),"w"),indent=1)
print(json.dumps(res,indent=1))
for r in out: print(r["pdb"],r["method"],r["release_date"],r["n_chains"],r["success"],r["title"][:70])
