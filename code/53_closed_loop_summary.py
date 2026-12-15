#!/usr/bin/env python3
"""Combine AF3-arm and experimental-assembly (crystal) closed-loop runs.

Writes one long table with normalized quantities: ddg_per_mut,
dG_design/dSASA, and ddG as a percentage of |dG_WT|."""
import csv, glob, json, os, statistics
ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT=os.path.join(ROOT,"results/af3_closed_loop_combined.tsv")
SUM=os.path.join(ROOT,"results/af3_closed_loop_summary.json")
rows=[]
def read(path,arm):
    for r in csv.DictReader(open(path),delimiter="\t"):
        r["arm"]=arm
        rows.append(r)
# Prefer the normalized AF3 rerun; fall back to the first-pass file for
# targets that have not been rerun yet.
import re
norm={re.search(r"norm_(.+?)\.tsv$",p).group(1):p for p in glob.glob(os.path.join(ROOT,"results/af3_closed_loop_norm_*.tsv"))}
old={re.search(r"af3_closed_loop_([0-9A-Za-z]+)\.tsv$",p).group(1):p
     for p in glob.glob(os.path.join(ROOT,"results/af3_closed_loop_*.tsv"))
     if "crystal" not in p and "norm" not in p and "combined" not in p}
for pdb in sorted(set(norm)|set(old)):
    path = norm.get(pdb) or old.get(pdb)
    if path is None:
        continue
    read(path,"AF3")
for p in sorted(glob.glob(os.path.join(ROOT,"results/af3_closed_loop_crystal_*.tsv"))): read(p,"crystal")
cols=["arm","pdb","context","n_mutations","dg_wt","dg_design","ddg","recovery",
      "dSASA_wt","dSASA_design","n_mutations_scored_pair","ddg_per_mut","dg_design_per_100A2","dg_wt_per_100A2","rel_ddg_pct_wt"]
with open(OUT,"w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=cols,delimiter="\t",extrasaction="ignore"); w.writeheader()
    for r in rows: w.writerow(r)
def pairs(arm):
    per={}
    for r in rows:
        if r["arm"]!=arm: continue
        per.setdefault(r["pdb"],{})[r["context"]]=r
    return per
summ={"n_rows":len(rows)}
for arm in ("AF3","crystal"):
    per=pairs(arm)
    asm={p:float(v["assembly"]["ddg"]) for p,v in per.items() if "assembly" in v}
    summ[arm]={"n_targets":len(asm),"assembly_ddg":asm}
    if arm=="AF3":
        res={p:float(v["single"]["ddg"])-float(v["assembly"]["ddg"]) for p,v in per.items()
             if "single" in v and "assembly" in v}
        summ[arm]["rescue"]=res
        summ[arm]["median_rescue"]=statistics.median(res.values()) if res else None
# head-to-head: AF3 assembly vs crystal assembly per target
a=pairs("AF3"); c=pairs("crystal")
head={}
for p in sorted(set(a)&set(c)):
    if "assembly" in a[p] and "assembly" in c[p]:
        head[p]={"af3_assembly_ddg":float(a[p]["assembly"]["ddg"]),
                 "crystal_assembly_ddg":float(c[p]["assembly"]["ddg"]),
                 "difference":round(float(a[p]["assembly"]["ddg"])-float(c[p]["assembly"]["ddg"]),2)}
summ["af3_minus_crystal_assembly"]=head
json.dump(summ,open(SUM,"w"),indent=1)
print(json.dumps(summ,indent=1))
