#!/usr/bin/env python3
"""Jensen-Shannon divergence between the two input modes at cluster level.

One median is computed per structure, collapsed to enzymes and then to
30%-identity clusters. Per-position counts are kept as a descriptive summary.
JSD uses base 2, so its range is [0, 1]; 1 corresponds to disjoint support."""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import re
import statistics

import numpy as np

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NPZDIR = os.path.join(ROOT, "results/mpnn_npz")
INPUTS = os.path.join(ROOT, "data/raw/mpnn_inputs")
CLASSIF = os.path.join(ROOT, "results/interface_classification.tsv")
LINK = os.path.join(ROOT, "results/enzyme_homo_link.tsv")
CLUSTERS = os.path.join(ROOT, "data/derived/clusters_30pct.tsv")
OUT = os.path.join(ROOT, "results/jsd_cluster_level.tsv")
OUT_JSON = os.path.join(ROOT, "results/jsd_cluster_level.json")

COMPARTMENTS = ("interface_core", "interface_rim", "interior", "surface")


def residue_order(pdb_path):
    order, seen = [], set()
    with open(pdb_path) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            k = (line[21], line[22:27])
            if k in seen:
                continue
            seen.add(k)
            order.append((line[21], int(line[22:26])))
    return order


def load_probs(npz_path, pdb_path):
    d = np.load(npz_path)
    logp = d["log_p"]
    if logp.ndim == 3:
        logp = logp[0]
    mask = d["mask"].astype(bool)
    idx = np.where(mask)[0]
    order = residue_order(pdb_path)
    if len(idx) != len(order):
        raise RuntimeError("index mismatch")
    probs = np.exp(logp[idx][:, :20])
    probs /= probs.sum(axis=1, keepdims=True)
    return {order[k]: probs[k] for k in range(len(idx))}


def jsd(p, q):
    m = 0.5 * (p + q)
    def kl(a, b):
        keep = a > 0
        return float(np.sum(a[keep] * np.log2(a[keep] / b[keep])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def main():
    comp = collections.defaultdict(dict)
    with open(CLASSIF) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            comp[r["pdb"]][(r["auth_chain"], r["auth_seq"])] = r["compartment"]

    link = {}
    with open(LINK) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            link[(r["pdb"], r["assembly_id"])] = (r["protein_id"], r["uniprot"])

    clu = {}
    with open(CLUSTERS) as fh:
        for line in fh:
            parts = line.rstrip("\n").split()
            if len(parts) >= 2:
                clu[parts[0]] = parts[0]
                clu[parts[1]] = parts[0]

    rows = []
    failed = 0
    for ap in sorted(glob.glob(os.path.join(NPZDIR, "proteinmpnn_*_assembly*.npz"))):
        base = os.path.basename(ap)
        m = re.match(r"proteinmpnn_([0-9A-Za-z]{4})_assembly(\d+)\.npz", base)
        if not m:
            continue
        pdb, asm = m.group(1), m.group(2)
        sp = ap.replace(f"_assembly{asm}.npz", "_single.npz")
        apdb = os.path.join(INPUTS, f"{pdb}_assembly{asm}.pdb")
        spdb = os.path.join(INPUTS, f"{pdb}_single.pdb")
        if not (os.path.exists(sp) and os.path.exists(apdb) and os.path.exists(spdb)):
            continue
        try:
            a = load_probs(ap, apdb)
            s = load_probs(sp, spdb)
        except Exception:
            failed += 1
            continue
        cm = {}
        cm_path = apdb.replace(".pdb", ".chainmap.tsv")
        if os.path.exists(cm_path):
            with open(cm_path) as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    cm[r["exported_chain"]] = r["auth_chain"]
        first = sorted({k[0] for k in a})[0]
        per = collections.defaultdict(list)
        for (ch, resnum), p in a.items():
            if ch != first:
                continue
            q = s.get((first, resnum))
            if q is None:
                continue
            cls = comp.get(pdb, {}).get((cm.get(ch, ch), str(resnum)))
            if cls:
                per[cls].append(jsd(p, q))
        pid, uniprot = link.get((pdb, asm), ("", ""))
        row = {"pdb": pdb, "assembly_id": asm, "protein_id": pid,
               "uniprot": uniprot, "cluster": clu.get(uniprot, "")}
        for c in COMPARTMENTS:
            row[c] = round(statistics.median(per[c]), 6) if per.get(c) else ""
            row[f"n_{c}"] = len(per.get(c, []))
        rows.append(row)

    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(rows)

    summary = {"n_structures": len(rows), "failed": failed,
               "n_clusters": len({r["cluster"] for r in rows if r["cluster"]}),
               "by_compartment": {}}
    for c in COMPARTMENTS:
        vals_struct = [r[c] for r in rows if r[c] != ""]
        by_enzyme = collections.defaultdict(list)
        for r in rows:
            if r[c] != "" and r["protein_id"]:
                by_enzyme[r["protein_id"]].append(r[c])
        enz = [statistics.median(v) for v in by_enzyme.values()]
        by_cluster = collections.defaultdict(list)
        for r in rows:
            if r[c] != "" and r["cluster"]:
                by_cluster[r["cluster"]].append(r[c])
        cl = [statistics.median(v) for v in by_cluster.values()]
        summary["by_compartment"][c] = {
            "n_positions": sum(r[f"n_{c}"] for r in rows),
            "n_structures": len(vals_struct),
            "n_enzymes": len(enz),
            "n_clusters": len(cl),
            "median_structure": round(statistics.median(vals_struct), 6),
            "median_enzyme": round(statistics.median(enz), 6),
            "median_cluster": round(statistics.median(cl), 6),
            "q1_cluster": round(float(np.percentile(cl, 25)), 6),
            "q3_cluster": round(float(np.percentile(cl, 75)), 6),
        }
    with open(OUT_JSON, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
