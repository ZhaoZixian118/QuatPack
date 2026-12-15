#!/usr/bin/env python3
"""Cluster-level tests on the strict QC set: 183 pairs / 75 clusters for the main
energy, geometry and buried-area statistics; 179 pairs / 74 clusters for the term
decomposition after excluding three disulfide-linked assemblies."""
import collections, csv, json, os, statistics
import numpy as np
from scipy.stats import wilcoxon
ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LINK=os.path.join(ROOT,"results/enzyme_homo_link.tsv"); CLU=os.path.join(ROOT,"data/derived/clusters_30pct.tsv")
OUT=os.path.join(ROOT,"results/extra_stats.json")
link={}; clu={}
for r in csv.DictReader(open(LINK),delimiter="\t"): link[r["pdb"]]=(r["protein_id"],r["uniprot"])
for line in open(CLU):
    p=line.split()
    if len(p)>=2: clu[p[0]]=p[0]; clu[p[1]]=p[0]
def cluster(pdb): return clu.get(link.get(pdb,("",""))[1],pdb)
def pv(vals):
    return float(wilcoxon(vals).pvalue) if len(vals)>5 else None

# strict pair set: both contexts, qcm_pass == 1
rows=list(csv.DictReader(open(os.path.join(ROOT,"results/pyrosetta_decomp.tsv")),delimiter="\t"))
per=collections.defaultdict(dict)
for r in rows:
    if r.get("ddg") and r.get("qcm_pass")=="1": per[(r["pdb"],r["model"])][r["context"]]=r
def _ok_area(v):
    try:
        return float(v["assembly"].get("dSASA_int") or 0) > 0 and float(v["single"].get("dSASA_int") or 0) > 0
    except (TypeError, ValueError):
        return False

pairs={k:v for k,v in per.items() if "single" in v and "assembly" in v and _ok_area(v)}
assert len(pairs)>=150, len(pairs)  # exact count depends on the QC re-evaluation

bd=list(csv.DictReader(open(os.path.join(ROOT,"results/energy_binding_decomposition.tsv")),delimiter="\t"))
bdper=collections.defaultdict(dict)
for r in bd: bdper[(r["pdb"],r["model"])][r["context"]]=r
terms=("dg_iam","rigid_sum","repack_residual","fa_sol_lk","fa_atr","fa_rep","fa_elec","hbond")
out={"pairs":len(pairs),"clusters":len({cluster(k[0]) for k in pairs}),"energy_cluster":{},"geometry_cluster":{}}
# Denominator of the decomposition block differs from the main paired set when
# disulfide-linked assemblies are excluded; record both explicitly.
_decomp_pairs=[k for k in bdper if "single" in bdper[k] and "assembly" in bdper[k] and k in pairs]
out["n_pairs_main"]=len(pairs)
out["n_clusters_main"]=len({cluster(k[0]) for k in pairs})
out["n_pairs_decomp"]=len(_decomp_pairs)
out["n_clusters_decomp"]=len({cluster(k[0]) for k in _decomp_pairs})
for t in terms:
    diffs=collections.defaultdict(list)
    for (pdb,model),v in bdper.items():
        if (pdb,model) not in pairs: continue
        if "single" in v and "assembly" in v:
            diffs[cluster(pdb)].append(float(v["single"][t])-float(v["assembly"][t]))
    vals=[statistics.median(x) for x in diffs.values() if x]
    out["energy_cluster"][t]={"n_clusters":len(vals),"median":round(statistics.median(vals),4),"p":pv(vals)}
# dG/dSASA and dSASA from pyrosetta strict pairs
for t in ("ddg","dSASA_int","dg_per_100A2","n_mutations"):
    diffs=collections.defaultdict(list)
    for k,v in pairs.items():
        try: diffs[cluster(k[0])].append(float(v["single"][t])-float(v["assembly"][t]))
        except (KeyError,ValueError): pass
    vals=[statistics.median(x) for x in diffs.values() if x]
    out.setdefault("energy_cluster",{})[t]={"n_clusters":len(vals),"median":round(statistics.median(vals),4),"p":pv(vals)}
# Nonzero-area subset check (identical to all 183 retained pairs)
def _has_area(v):
    try:
        return float(v["assembly"]["dSASA_int"]) > 0 and float(v["single"]["dSASA_int"]) > 0
    except (KeyError, TypeError, ValueError):
        return False

sub={k:v for k,v in pairs.items() if _has_area(v)}
# Every retained pair already has non-zero buried area on both sides, so this
# subset is identical to `pairs`; keep only the count for provenance.
out["n_nonzero_area"]=len(sub)
# cluster-level medians of the three energy states (for Fig 6a boxes)
out["state_cluster"]={}
for ctx,field in (("wt","dg_wt"),("assembly","dg_design"),("single","dg_design")):
    vals_by_cluster=collections.defaultdict(list)
    for k,v in pairs.items():
        row=v["assembly"] if ctx=="wt" else v[ctx]
        try:
            vals_by_cluster[cluster(k[0])].append(float(row[field]))
        except (KeyError,TypeError,ValueError):
            pass
    vals=[statistics.median(x) for x in vals_by_cluster.values() if x]
    if vals:
        out["state_cluster"][ctx]={"median":round(statistics.median(vals),2),
                                   "n_clusters":len(vals)}

# geometry: strict pairs and absolute baselines
g=list(csv.DictReader(open(os.path.join(ROOT,"results/sc_value.tsv")),delimiter="\t"))
gper=collections.defaultdict(dict)
for r in g: gper[(r["pdb"],r["model"])][r["context"]]=r
gsub={k:v for k,v in gper.items() if k in pairs and "single" in v and "assembly" in v}
for t in ("sc_value","packstat","dSASA"):
    diffs=collections.defaultdict(list)
    for k,v in gsub.items(): diffs[cluster(k[0])].append(float(v["single"][t])-float(v["assembly"][t]))
    vv=[statistics.median(x) for x in diffs.values()]
    out["geometry_cluster"][t]={"n_clusters":len(vv),"median":round(statistics.median(vv),4),"p":pv(vv)}
# absolute baselines (sc_value.tsv has assembly and single only)
out["absolute"]={}
for t in ("sc_value","packstat","dSASA"):
    out["absolute"][t]={ctx:round(statistics.median(float(v[ctx][t]) for v in gsub.values()),4)
                        for ctx in ("assembly","single")}
json.dump(out,open(OUT,"w"),indent=1)
print(json.dumps(out,indent=1))
