#!/usr/bin/env python3
"""Ingest AF3 Server outputs: keep model_0 and summary confidences only.

The raw zips contain MSAs, templates, five models and ~8 MB full_data JSONs.
Only the top model and its summary confidence are needed for the ipTM gate and
for threading back onto the crystal backbone.
"""
import csv, json, os, re, shutil, sys, zipfile

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC=os.environ.get("AF3_SRC", os.path.join(ROOT, "data/raw/af3_server"))
DEST=os.path.join(ROOT,"data/af3")
PANEL=os.path.join(ROOT,"results/web_panel.tsv")
OUT=os.path.join(ROOT,"results/af3_confidence.tsv")

panel={}
for r in csv.DictReader(open(PANEL),delimiter="\t"):
    panel[f"t{int(r['n_index']):02d}"]=(r["pdb"],int(r["n_copies"]))

pat=re.compile(r"^fold_(t\d{2})_([0-9a-z]{4})(?:_(\d+)mer)?\.zip$",re.I)
rows=[]; missing=[]
for fn in sorted(os.listdir(SRC)):
    m=pat.match(fn)
    if not m:
        print("skip name",fn); continue
    t,pdb,var=m.group(1).lower(),m.group(2).upper(),m.group(3)
    if t not in panel: missing.append((fn,"no panel")); continue
    _,n_nat=panel[t]
    kind="natural" if not var else f"wrong{var}mer"
    n_sub=n_nat if not var else int(var)
    tag=f"{t.upper()}_{pdb}"
    d=os.path.join(DEST,tag,kind); os.makedirs(d,exist_ok=True)
    with zipfile.ZipFile(os.path.join(SRC,fn)) as z:
        names=z.namelist()
        conf=[x for x in names if re.search(r"_summary_confidences_0\.json$",x)]
        model=[x for x in names if re.search(r"_model_0\.cif$",x)]
        if not conf or not model:
            missing.append((fn,"missing conf/model")); continue
        z.extract(conf[0],d); z.extract(model[0],d)
    cp=os.path.join(d,os.path.basename(conf[0])); mp=os.path.join(d,os.path.basename(model[0]))
    c=json.load(open(cp))
    os.rename(cp,os.path.join(d,"confidence.json")); os.rename(mp,os.path.join(d,"model_0.cif"))
    rows.append({"target":tag,"pdb":pdb,"kind":kind,"n_submitted":n_sub,
                 "iptm":c.get("iptm"),"ptm":c.get("ptm"),
                 "chain_iptm":json.dumps(c.get("chain_iptm")),
                 "ranking_score":c.get("ranking_score"),
                 "has_clash":c.get("has_clash"),
                 "fraction_disordered":c.get("fraction_disordered")})
with open(OUT,"w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0].keys()),delimiter="\t"); w.writeheader(); w.writerows(rows)
print("ingested",len(rows),"of",len(os.listdir(SRC)),"files")
print("missing",missing)
# summary by target
import collections, statistics
for kind in ("natural","wrong2mer","wrong3mer","wrong4mer"):
    vals=[r["iptm"] for r in rows if r["kind"]==kind and r["iptm"] is not None]
    if vals: print(kind,len(vals),"median ipTM",round(statistics.median(vals),3))
