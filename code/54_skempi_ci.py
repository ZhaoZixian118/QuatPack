#!/usr/bin/env python3
"""Component bootstrap for SKEMPI correlations and delta rho (full - single).

Components come from the holdout_component column written by
35_skempi_validation.py: shared SKEMPI hold-out PDB groups merged at >=30%
identity of the mutated target chains (17 components for the 21 structures).
Two-sided bootstrap p values are reported for every arm."""
import collections,csv,json,os
import numpy as np
from scipy.stats import spearmanr
ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
def boot(path,fields):
    all_rows=list(csv.DictReader(open(path),delimiter="\t"))
    # Representative PDB per component is chosen on the full row set (COR+RIM),
    # matching 35_skempi_validation.py, then the COR rows are selected.
    by_all=collections.defaultdict(list)
    for r in all_rows: by_all[r["holdout_component"]].append(r)
    reps={}
    for c,rs in by_all.items():
        n_all=collections.Counter(r["pdb"] for r in rs)
        n_cor=collections.Counter(r["pdb"] for r in rs if r["location"] in ("COR","RIM"))
        reps[c]=max(n_all,key=lambda p:(n_cor[p],n_all[p],p))
    rows=[r for r in all_rows if r["location"]=="COR" and reps[r["holdout_component"]]==r["pdb"]]
    by=collections.defaultdict(list)
    for r in rows: by[r["holdout_component"]].append(r)
    comps=sorted(by); rng=np.random.default_rng(37)
    def rho(sub,f): return float(spearmanr([float(r["ddG_bind"]) for r in sub],[float(r[f]) for r in sub]).statistic)
    out={}
    for label,f in fields.items():
        out[label]={"rho":round(rho(rows,f),3),"n":len(rows)}
    # per-field bootstrap CIs
    bs={k:[] for k in fields}
    for _ in range(5000):
        pick=rng.choice(comps,size=len(comps),replace=True)
        sub=[r for c in pick for r in by[c]]
        for k,f in fields.items(): bs[k].append(rho(sub,f))
    for k in fields:
        arr=np.asarray(bs[k],dtype=float)
        arr=arr[np.isfinite(arr)]
        out[k]["ci95"]=[round(float(np.percentile(arr,2.5)),3),round(float(np.percentile(arr,97.5)),3)]
        n_lo=int(np.sum(arr<=0)); n_hi=int(np.sum(arr>=0))
        # Phipson-Smyth continuity correction; when no replicate crosses zero
        # the p is a resolution-limited upper bound, 2/(B+1).
        out[k]["p_two_sided_boot"]=float(min(1.0, 2*(min(n_lo,n_hi)+1)/(len(arr)+1)))
        out[k]["p_is_upper_bound"]=bool(min(n_lo,n_hi)==0)
        out[k]["boot_median"]=round(float(np.median(arr)),3)
    fb,fs=bs["full"],bs["single"]
    d=[a-b for a,b in zip(fb,fs) if np.isfinite(a) and np.isfinite(b)]
    n_lo=int(np.sum(np.array(d)<=0)); n_hi=int(np.sum(np.array(d)>=0))
    out["delta_full_minus_single"]={
        "observed":round(rho(rows,fields["full"])-rho(rows,fields["single"]),3),
        "median":round(float(np.median(d)),3),
        "ci95":[round(float(np.percentile(d,2.5)),3),round(float(np.percentile(d,97.5)),3)],
        "p_two_sided":float(min(1.0, 2*(min(n_lo,n_hi)+1)/(len(d)+1))),
        "p_is_upper_bound":bool(min(n_lo,n_hi)==0)}
    return out
res={
 "proteinmpnn":boot(os.path.join(ROOT,"results/skempi_validation.tsv"),
   {"full":"predicted_assembly_full","single":"predicted_single","homo":"predicted_assembly"}),
 "solublempnn":boot(os.path.join(ROOT,"results/skempi_soluble.tsv"),
   {"full":"predicted_full","single":"predicted_single","homo":"predicted_assembly"}),
 "esmif":boot(os.path.join(ROOT,"results/esmif_skempi.tsv"),
   {"full":"pred_full","single":"pred_single","homo":"pred_assembly"}),
}
json.dump(res,open(os.path.join(ROOT,"results/skempi_ci.json"),"w"),indent=1)
print(json.dumps(res,indent=1))
