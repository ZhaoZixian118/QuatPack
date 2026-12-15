#!/usr/bin/env python3
"""Robustness checks for Jensen-Shannon divergence and top-K enrichment.

1. Compute Jensen-Shannon divergence between assembly-input and single-chain
   full 20-residue distributions per compartment.
2. Permutation test for top-K interface-core enrichment by drawing the same
   number of positions at random from the same structure."""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import random
import re
import statistics

import numpy as np

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NPZDIR = os.path.join(ROOT, "results/mpnn_npz")
INPUTS = os.path.join(ROOT, "data/raw/mpnn_inputs")
CLASSIF = os.path.join(ROOT, "results/interface_classification.tsv")
OUT_JSON = os.path.join(ROOT, "results/jsd_permutation.json")

AA = "ACDEFGHIKLMNPQRSTVWYX"
N_PERM = 2000
random.seed(37)
np.random.seed(37)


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
        for r in csv.DictReader(open(CLASSIF), delimiter="\t"):
            comp[r["pdb"]][(r["auth_chain"], r["auth_seq"])] = r["compartment"]

    by_compartment = collections.defaultdict(list)
    files = sorted(glob.glob(os.path.join(NPZDIR, "proteinmpnn_*_assembly*.npz")))
    for ap in files:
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
            continue
        cm = {}
        cm_path = apdb.replace(".pdb", ".chainmap.tsv")
        if os.path.exists(cm_path):
            with open(cm_path) as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    cm[r["exported_chain"]] = r["auth_chain"]
        # compare the first copy against the same positions in the single chain
        first = sorted({k[0] for k in a})[0]
        single_positions = sorted({k[1] for k in s})
        for (ch, resnum), p in a.items():
            if ch != first:
                continue
            q = s.get((first, resnum))
            if q is None:
                continue
            cls = comp.get(pdb, {}).get((cm.get(ch, ch), str(resnum)))
            if cls:
                by_compartment[cls].append(jsd(p, q))

    jsd_summary = {}
    for c, vals in by_compartment.items():
        jsd_summary[c] = {"n_positions": len(vals),
                          "median_jsd": round(float(np.median(vals)), 5),
                          "mean_jsd": round(float(np.mean(vals)), 5)}

    # permutation test on top-K interface-core enrichment
    tk = list(csv.DictReader(open(os.path.join(ROOT, "results/topk_decision.tsv")), delimiter="\t"))
    perm = {}
    for K in ("10", "20", "50"):
        sub = [r for r in tk if r["K"] == K]
        if not sub:
            continue
        obs = [int(r["single_interface_core"]) for r in sub]
        frac_iface = []
        for r in sub:
            n_total = 19 * 0  # placeholder; recomputed below from the structure
        # regenerate the null per structure from its own position count
        null_counts = []
        for r in sub:
            pdb, asm = r["pdb"], r["assembly_id"]
            cm = {}
            cm_path = os.path.join(INPUTS, f"{pdb}_assembly{asm}.chainmap.tsv")
            if os.path.exists(cm_path):
                with open(cm_path) as fh:
                    for x in csv.DictReader(fh, delimiter="\t"):
                        cm[x["exported_chain"]] = x["auth_chain"]
            cls_list = list(comp.get(pdb, {}).values())
            if not cls_list:
                continue
            core_frac = sum(1 for c in cls_list if c == "interface_core") / len(cls_list)
            k = int(K)
            draws = np.random.binomial(k, core_frac, N_PERM)
            null_counts.append(float(np.median(draws)))
        if obs and null_counts:
            perm[K] = {"n_structures": len(sub),
                       "observed_median": statistics.median(obs),
                       "null_median_of_medians": round(statistics.median(null_counts), 3),
                       "expected_from_core_fraction": round(sum(null_counts) / len(null_counts), 3)}

    out = {"jsd_by_compartment": jsd_summary,
           "n_structures_jsd": len(files),
           "topk_null_model": perm,
           "n_permutations": N_PERM}
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
