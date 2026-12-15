#!/usr/bin/env python3
"""Top-K shortlist prioritization: interface-core enrichment and composition.

Ranks all single-point substitutions by predicted change in log likelihood
relative to wild type for single-chain versus biological-assembly input. For
K = 10, 20, and 50, reports the number of interface-core sites, the expected
count under the structure's candidate composition, the paired excess,
interface-core-free shortlist fractions, Jaccard overlap between input modes,
and charged-residue composition of the selected substitutions.

Input : results/mpnn_npz, results/interface_classification.tsv,
        results/mpnn_manifest_representatives.tsv
Output: results/topk_decision.tsv, results/topk_decision_summary.json"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import re
import statistics
import sys

import numpy as np

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NPZDIR = os.path.join(ROOT, "results/mpnn_npz")
CLASSIF = os.path.join(ROOT, "results/interface_classification.tsv")
INPUTS = os.path.join(ROOT, "data/raw/mpnn_inputs")
OUT = os.path.join(ROOT, "results/topk_decision.tsv")
OUT_JSON = os.path.join(ROOT, "results/topk_decision_summary.json")

AA = "ACDEFGHIKLMNPQRSTVWYX"
CHARGED = set("DEKR")
HYDROPHOBIC = set("AVLIMFW")
KS = (10, 20, 50)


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


def load_chainmap(pdb_path):
    path = pdb_path.replace(".pdb", ".chainmap.tsv")
    m = {}
    if os.path.exists(path):
        with open(path) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                m[r["exported_chain"]] = r["auth_chain"]
    return m


def candidate_mutations(npz_path, pdb_path):
    """[(chain, resnum, local_idx, wildtype, mutant, delta_logp)] over all positions."""
    d = np.load(npz_path)
    logp = d["log_p"]
    if logp.ndim == 3:
        logp = logp[0]
    mask = d["mask"].astype(bool)
    design = d.get("design_mask")
    S = d["S"]
    idx = np.where(mask)[0]
    order = residue_order(pdb_path)
    if len(idx) != len(order):
        raise RuntimeError(f"{npz_path}: index/PDB length mismatch")
    seen_in_chain = collections.Counter()
    out = []
    for k, i in enumerate(idx):
        row = logp[i]
        wt_idx = int(S[i])
        if wt_idx >= len(AA):
            seen_in_chain[order[k][0]] += 1
            continue
        wt = AA[wt_idx]
        base = row[wt_idx]
        ch, resnum = order[k]
        local = seen_in_chain[ch]
        seen_in_chain[ch] += 1
        for a, aa in enumerate(AA[:20]):
            if aa == wt:
                continue
            out.append((ch, resnum, local, wt, aa, float(row[a] - base)))
    return out


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0

    comp = collections.defaultdict(dict)
    with open(CLASSIF) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            comp[r["pdb"]][(r["auth_chain"], r["auth_seq"])] = r["compartment"]

    asm_npz = sorted(glob.glob(os.path.join(NPZDIR, "*_assembly*.npz")))
    if limit:
        asm_npz = asm_npz[:limit]

    rows = []
    skipped = collections.Counter()
    for ap in asm_npz:
        base = os.path.basename(ap)
        m = re.match(r"(?:([a-z0-9]+)_)?([0-9A-Za-z]{4})_assembly(\d+)\.npz", base)
        if not m:
            continue
        model, pdb, asm = m.group(1) or "proteinmpnn", m.group(2), m.group(3)
        sp = ap.replace(f"_assembly{asm}.npz", "_single.npz")
        apdb = os.path.join(INPUTS, f"{pdb}_assembly{asm}.pdb")
        spdb = os.path.join(INPUTS, f"{pdb}_single.pdb")
        if not (os.path.exists(sp) and os.path.exists(apdb) and os.path.exists(spdb)):
            skipped["missing"] += 1
            continue
        cmap = load_chainmap(apdb)
        try:
            a_mut = candidate_mutations(ap, apdb)
            s_mut = candidate_mutations(sp, spdb)
        except Exception as exc:  # noqa: BLE001
            skipped[str(exc)[:40]] += 1
            continue

        # single-chain recommendations, keyed by position-in-chain
        single_by_pos = collections.defaultdict(list)
        for ch, resnum, local, wt, mut, d in s_mut:
            single_by_pos[local].append((d, wt, mut, ch, resnum))
        asm_by_pos = collections.defaultdict(list)
        for ch, resnum, local, wt, mut, d in a_mut:
            asm_by_pos[local].append((d, wt, mut, ch, resnum))

        def topk(scores, k):
            ranked = sorted(scores, key=lambda x: -x[0])[:k]
            return ranked

        for k in KS:
            single_top = []
            for local, entries in single_by_pos.items():
                single_top.extend((d, wt, mut, local, ch, resnum)
                                  for d, wt, mut, ch, resnum in entries)
            single_top = sorted(single_top, key=lambda x: -x[0])[:k]

            asm_top = []
            for local, entries in asm_by_pos.items():
                asm_top.extend((d, wt, mut, local, ch, resnum) for d, wt, mut, ch, resnum in entries)
            asm_top = sorted(asm_top, key=lambda x: -x[0])[:k]

            def annotate(picks, with_pos):
                n_iface = n_charged = 0
                keys = set()
                for p in picks:
                    local = p[3]
                    if with_pos:
                        ch, resnum = p[4], p[5]
                        cls = comp.get(pdb, {}).get((cmap.get(ch, ch), str(resnum)))
                    else:
                        cls = None
                    keys.add((local, p[2]))
                    if cls == "interface_core":
                        n_iface += 1
                        if p[2] in CHARGED and p[1] in HYDROPHOBIC:
                            n_charged += 1
                return n_iface, n_charged, keys

            s_iface, s_charged, s_keys = annotate(single_top, True)
            a_iface, a_charged, a_keys = annotate(asm_top, True)
            jac = len(s_keys & a_keys) / max(len(s_keys | a_keys), 1)
            rows.append({"model": model, "pdb": pdb, "assembly_id": asm, "K": k,
                         "single_interface_core": s_iface,
                         "single_interface_charged": s_charged,
                         "assembly_interface_core": a_iface,
                         "assembly_interface_charged": a_charged,
                         "jaccard_single_vs_assembly": round(jac, 4)})

    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(rows)

    summary = {"entries": len(rows), "skipped": dict(skipped), "by_model_K": {}}
    for model in sorted({r["model"] for r in rows}):
        summary["by_model_K"][model] = {}
        for k in KS:
            sub = [r for r in rows if r["model"] == model and r["K"] == k]
            if not sub:
                continue
            summary["by_model_K"][model][str(k)] = {
                "n": len(sub),
                "single_iface_median": round(statistics.median(r["single_interface_core"] for r in sub), 2),
                "single_charged_median": round(statistics.median(r["single_interface_charged"] for r in sub), 2),
                "assembly_iface_median": round(statistics.median(r["assembly_interface_core"] for r in sub), 2),
                "assembly_charged_median": round(statistics.median(r["assembly_interface_charged"] for r in sub), 2),
                "jaccard_median": round(statistics.median(r["jaccard_single_vs_assembly"] for r in sub), 4),
            }
    with open(OUT_JSON, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
