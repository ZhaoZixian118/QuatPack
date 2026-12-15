#!/usr/bin/env python3
"""Drop disulfide-linked assemblies and re-aggregate the decomposition table.

The rigid-separation construction translates the partner chain 1,000 A away,
which severs any covalent disulfide linking the two chains and drives the
dslf_fa13 difference to 1e7 scale. A disulfide-linked interface is a property
of the PDB, not of one model or context, so the whole assembly is excluded:
keeping the other model's rows would select on designs that happen to mutate
a cysteine and therefore avoid the covalent link.

This script reads the per-row table, excludes every row of a PDB listed in
`excluded_pairs` (or detected by |dslf_fa13| > 1), keeps only complete
(assembly, single) pairs, and writes the cleaned table atomically together
with a fresh JSON summary. It exists because re-scoring 375 poses takes about
15 minutes and the exclusion is purely a post-processing step.
"""
from __future__ import annotations

import collections
import csv
import json
import os
import statistics

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results/energy_binding_decomposition.tsv")
OUT_JSON = os.path.join(ROOT, "results/energy_binding_decomposition.json")
THRESH = 1.0

# Keep an untouched copy of the scored table; the canonical file is the
# analysis table and is rewritten atomically below.
RAW = OUT.replace(".tsv", ".raw.tsv")
if not os.path.exists(RAW):
    import shutil
    shutil.copy2(OUT, RAW)
rows = list(csv.DictReader(open(OUT), delimiter="\t"))
bad = set()
try:
    prev = json.load(open(OUT_JSON))
    bad.update(prev.get("excluded_disulfide_pdbs", []))
    for e in prev.get("excluded_pairs", []):
        bad.add(e["pdb"])
except (OSError, ValueError, KeyError):
    pass
for r in rows:
    try:
        if abs(float(r["dslf_fa13"])) > THRESH:
            bad.add(r["pdb"])
    except (KeyError, TypeError, ValueError):
        pass

clean = [r for r in rows if r["pdb"] not in bad]
per = collections.defaultdict(dict)
for r in clean:
    if r["context"] in ("single", "assembly"):
        per[(r["pdb"], r["model"])][r["context"]] = r
pairs = [v for v in per.values() if len(v) == 2]
keep = [r for v in pairs for r in (v["assembly"], v["single"])]

tmp = OUT + ".tmp"
with open(tmp, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
    w.writeheader()
    w.writerows(keep)
os.replace(tmp, OUT)

summary = {"rows": len(keep), "pairs": len(pairs),
           "excluded_disulfide_pdbs": sorted(bad), "terms": {}}
for k in ("fa_sol_lk", "fa_atr", "fa_rep", "fa_elec", "hbond", "fa_dun",
          "dslf_fa13", "rigid_sum", "repack_residual", "dg_iam", "dg_iam_full"):
    vals = [float(v["single"][k]) - float(v["assembly"][k]) for v in pairs]
    if vals:
        summary["terms"][k] = {"median_paired_diff": round(statistics.median(vals), 2),
                               "mean_paired_diff": round(statistics.mean(vals), 2)}
json.dump(summary, open(OUT_JSON, "w"), indent=1)
print(json.dumps(summary, indent=1))
