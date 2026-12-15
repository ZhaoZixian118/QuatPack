#!/usr/bin/env python3
"""Seed-replicate variance of the paired interface penalty (Q2 calibration).

Reads results/relax_variance_<seed>.tsv for three seeds, forms per-(pdb,model)
single-minus-assembly differences, and reports the within-pair standard
deviation, the one-way ICC(1) of the pair means, and the sign-consistency of
the penalty across seeds.
"""
import collections
import glob
import json
import os
import re
import math
import statistics

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
files = {}
for p in glob.glob(os.path.join(ROOT, "results/relax_variance_*.tsv")):
    m = re.search(r"relax_variance_(\d+)\.tsv$", p)
    if m:
        files[m.group(1)] = p
print("seeds:", sorted(files))

data = collections.defaultdict(dict)  # (pdb, model) -> seed -> diff
for seed, path in sorted(files.items()):
    per = collections.defaultdict(dict)
    import csv
    for r in csv.DictReader(open(path), delimiter="\t"):
        if r.get("qcm_pass") != "1":
            continue
        try:
            if float(r.get("dSASA_int") or 0) <= 0:
                continue
        except (TypeError, ValueError):
            continue
        per[(r["pdb"], r["model"])][r["context"]] = float(r["ddg"])
    for k, v in per.items():
        if "single" in v and "assembly" in v:
            data[k][seed] = v["single"] - v["assembly"]

rows = []
for k, by_seed in sorted(data.items()):
    vals = list(by_seed.values())
    if len(vals) < 2:
        continue
    rows.append((k, vals))
if not rows:
    raise SystemExit("no complete pairs across seeds")

within = [statistics.stdev(v) if len(v) > 1 else 0.0 for _, v in rows]
means = [statistics.mean(v) for _, v in rows]
grand = statistics.mean(means)
k_rep = min(len(v) for _, v in rows)
# one-way ICC(1) with unequal repeats approximated by k_rep
ms_between = k_rep * sum((m - grand) ** 2 for m in means) / max(len(means) - 1, 1)
ss_within = sum(sum((x - statistics.mean(v)) ** 2 for x in v) for _, v in rows)
df_within = sum(len(v) for _, v in rows) - len(rows)
ms_within = ss_within / max(df_within, 1)
icc = (ms_between - ms_within) / (ms_between + (k_rep - 1) * ms_within) if (ms_between + (k_rep - 1) * ms_within) else None
sign_consistent = sum(1 for _, v in rows if len({x > 0 for x in v}) == 1)
out = {
    "seeds": sorted(files),
    "n_pairs": len(rows),
    "within_pair_sd_median": round(statistics.median(within), 2),
    "within_pair_sd_max": round(max(within), 2),
    "pooled_within_pair_sd": round(math.sqrt(ms_within), 2),
    "pooled_df": df_within,
    "icc1": round(icc, 3) if icc is not None else None,
    "icc_1_k_pair_mean": round((ms_between - ms_within) / ms_between, 3) if ms_between else None,
    "sign_consistency": f"{sign_consistent}/{len(rows)}",
    "sign_consistency_fraction": round(sign_consistent / len(rows), 3),
    "pair_details": {f"{k[0]}_{k[1]}": [round(x, 2) for x in v] for k, v in rows},
}
json.dump(out, open(os.path.join(ROOT, "results/relax_variance_summary.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "pair_details"}, indent=1))
print(json.dumps(out["pair_details"], indent=1))
