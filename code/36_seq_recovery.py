#!/usr/bin/env python3
"""Sequence recovery from the sampled FASTA headers, per enzyme and model.

Two sampling directories exist: the interface-restricted samples before the
symmetric tie (sampled_seqs_iface) and the tied samples used for the energy
analysis (sampled_seqs_tied). The tied samples are the current protocol, so they
are the primary numbers. Each file carries three samples; recovery is averaged
within a file, then a structure, then an enzyme, and the assembly-minus-single
difference is tested across enzymes with a Wilcoxon signed-rank test.
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import re
import statistics

from scipy.stats import wilcoxon

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LINK = os.path.join(ROOT, "results/enzyme_homo_link.tsv")
OUT = os.path.join(ROOT, "results/seq_recovery.json")


def main():
    link = {r["pdb"]: r["protein_id"]
            for r in csv.DictReader(open(LINK), delimiter="\t")}
    out = {}
    for d in ("sampled_seqs_iface", "sampled_seqs_tied"):
        out[d] = {}
        for model in ("proteinmpnn", "solublempnn"):
            per = collections.defaultdict(dict)
            for f in glob.glob(os.path.join(ROOT, f"results/{d}/{model}_*_*.fa")):
                b = os.path.basename(f)[:-3]
                m = re.match(rf"{model}_([0-9A-Za-z]{{4}})_(assembly|single)", b)
                if not m:
                    continue
                vals = [float(x) for x in re.findall(r"seq_recovery=([0-9.]+)", open(f).read())]
                if vals:
                    per[m.group(1)][m.group(2)] = statistics.mean(vals)
            enz = collections.defaultdict(list)
            for pdb, dd in per.items():
                if "assembly" in dd and "single" in dd:
                    enz[link.get(pdb, pdb)].append((dd["assembly"], dd["single"]))
            a = [statistics.median([x[0] for x in v]) for v in enz.values()]
            s = [statistics.median([x[1] for x in v]) for v in enz.values()]
            out[d][model] = {
                "n_enzymes": len(a),
                "assembly_median": round(statistics.median(a), 4),
                "single_median": round(statistics.median(s), 4),
                "assembly_higher": sum(1 for x, y in zip(a, s) if x > y),
                "wilcoxon_p": float(wilcoxon(a, s).pvalue),
            }
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
