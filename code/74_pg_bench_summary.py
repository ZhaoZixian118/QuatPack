#!/usr/bin/env python3
"""Aggregate ProteinGym benchmark correlations across assays."""
import collections, csv, json, math, os, statistics
from scipy.stats import wilcoxon
ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
rows=list(csv.DictReader(open(os.path.join(ROOT,"results/pg_bench_correlations.tsv")),delimiter="\t"))
out={"n_assays":len(rows),"models":{}}
for model in ("proteinmpnn","solublempnn","esmif"):
    entry={}
    for subset in ("all","core","rim","surface","interior"):
        pairs=[]
        for r in rows:
            a=r.get(f"{model}_assembly_{subset}_rho"); s=r.get(f"{model}_single_{subset}_rho")
            if a not in (None,"") and s not in (None,""):
                fa_, fs_ = float(a), float(s)
                if math.isfinite(fa_) and math.isfinite(fs_):
                    pairs.append((fa_, fs_, r["DMS_id"], r["accession"]))
        if not pairs: continue
        d=[a-s for a,s,_,_ in pairs]
        byp=collections.defaultdict(lambda:[[],[]])
        for a,s0,pid,acc in pairs:
            byp[acc][0].append(a); byp[acc][1].append(s0)
        pa=[statistics.median(v[0]) for v in byp.values()]
        ps=[statistics.median(v[1]) for v in byp.values()]
        dp=[x-y for x,y in zip(pa,ps)]
        entry[subset]={"n":len(pairs),"median_assembly":round(statistics.median(a for a,_,_,_ in pairs),3),
                       "median_single":round(statistics.median(s for _,s,_,_ in pairs),3),
                       "median_diff":round(statistics.median(d),3),
                       "mean_diff":round(statistics.mean(d),3),
                       "wilcoxon_p":float(wilcoxon(d).pvalue) if len(d)>5 else None,
                       "pairs":{pid:[round(a,3),round(s,3)] for a,s,pid,_ in pairs},
                       "n_proteins":len(byp),
                       "protein_median_diff":round(statistics.median(dp),3),
                       "protein_wilcoxon_p":float(wilcoxon(dp).pvalue) if len(dp)>5 else None}
    out["models"][model]=entry
json.dump(out,open(os.path.join(ROOT,"results/pg_bench_summary.json"),"w"),indent=1)
print(json.dumps({m:{k:{kk:vv for kk,vv in v.items() if kk!="pairs"} for k,v in e.items()} for m,e in out["models"].items()},indent=1))
