#!/usr/bin/env python3
"""Collapse ESM-IF1 teacher-forced per-residue shifts to cluster level.

Reports structure, enzyme, and cluster medians and the number of clusters in
each compartment for the monomer-core, surface, rim, and interface-core
regions."""
from __future__ import annotations

import collections
import csv
import json
import os
import statistics

import numpy as np

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IN = os.path.join(ROOT, "results/esmif_teacher_forcing.tsv")
LINK = os.path.join(ROOT, "results/enzyme_homo_link.tsv")
CLUSTERS = os.path.join(ROOT, "data/derived/clusters_30pct.tsv")
OUT = os.path.join(ROOT, "results/esmif_cluster_level.json")

COMPARTMENTS = ("interface_core", "interface_rim", "interior", "surface")


def main():
    rows = list(csv.DictReader(open(IN), delimiter="\t"))
    link = {}
    for r in csv.DictReader(open(LINK), delimiter="\t"):
        link[r["pdb"]] = (r["protein_id"], r["uniprot"])
    clu = {}
    for line in open(CLUSTERS):
        p = line.split()
        if len(p) >= 2:
            clu[p[0]] = p[0]
            clu[p[1]] = p[0]

    per_struct = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        per_struct[r["pdb"]][r["compartment"]].append(float(r["delta"]))

    struct_med = {}
    for pdb, comp in per_struct.items():
        struct_med[pdb] = {c: statistics.median(v) for c, v in comp.items()}

    out = {"n_residues": len(rows), "n_structures": len(struct_med),
           "by_compartment": {}}
    for c in COMPARTMENTS:
        vals = [m[c] for m in struct_med.values() if c in m]
        by_enzyme = collections.defaultdict(list)
        by_cluster = collections.defaultdict(list)
        for pdb, m in struct_med.items():
            if c not in m:
                continue
            pid, uni = link.get(pdb, ("", ""))
            if pid:
                by_enzyme[pid].append(m[c])
            if uni in clu:
                by_cluster[clu[uni]].append(m[c])
        enz = [statistics.median(v) for v in by_enzyme.values()]
        cl = [statistics.median(v) for v in by_cluster.values()]
        out["by_compartment"][c] = {
            "n_positions": sum(len(per_struct[p][c]) for p in per_struct if c in per_struct[p]),
            "n_structures": len(vals),
            "n_enzymes": len(enz),
            "n_clusters": len(cl),
            "median_structure": round(statistics.median(vals), 4),
            "median_enzyme": round(statistics.median(enz), 4),
            "median_cluster": round(statistics.median(cl), 4),
            "q1_cluster": round(float(np.percentile(cl, 25)), 4) if cl else None,
            "q3_cluster": round(float(np.percentile(cl, 75)), 4) if cl else None,
        }
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
