#!/usr/bin/env python3
"""Top-K shortlist enrichment with distinct-position counts and cluster-level tests.

1. The primary count is the number of distinct positions in the top-K list;
   the substitution count is retained as a secondary number.
2. The paired excess (observed minus expected) is aggregated to the
   30%-identity cluster and tested with a Wilcoxon signed-rank test.

Expected counts use the interface-core fraction among the candidate positions
of the same structure. Results are computed from the existing npz files."""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import re
import statistics

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NPZDIR = os.path.join(ROOT, "results/mpnn_npz")
CLASSIF = os.path.join(ROOT, "results/interface_classification.tsv")
INPUTS = os.path.join(ROOT, "data/raw/mpnn_inputs")
LINK = os.path.join(ROOT, "results/enzyme_homo_link.tsv")
CLUSTERS = os.path.join(ROOT, "data/derived/clusters_30pct.tsv")
OUT = os.path.join(ROOT, "results/topk_cluster_stats.tsv")
OUT_JSON = os.path.join(ROOT, "results/topk_cluster_stats.json")

AA = "ACDEFGHIKLMNPQRSTVWYX"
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
    """[(auth_chain, resnum, local, wt, mutant, delta_logp)] over all positions."""
    d = np.load(npz_path)
    logp = d["log_p"]
    if logp.ndim == 3:
        logp = logp[0]
    mask = d["mask"].astype(bool)
    S = d["S"]
    idx = np.where(mask)[0]
    order = residue_order(pdb_path)
    if len(idx) != len(order):
        raise RuntimeError(f"{npz_path}: index/PDB length mismatch")
    cmap = load_chainmap(pdb_path)
    seen_in_chain = collections.Counter()
    out = []
    for k, i in enumerate(idx):
        row = logp[i]
        wt_idx = int(S[i])
        if wt_idx >= 20:
            continue
        wt = AA[wt_idx]
        base = row[wt_idx]
        ch, resnum = order[k]
        local = seen_in_chain[ch]
        seen_in_chain[ch] += 1
        for a, aa in enumerate(AA[:20]):
            if aa == wt:
                continue
            out.append((cmap.get(ch, ch), resnum, local, wt, aa, float(row[a] - base)))
    return out


def rank(muts, k):
    return sorted(muts, key=lambda x: -x[5])[:k]


def annotate(picks, comp, pdb):
    """Distinct positions and substitution counts landing in the interface core."""
    pos_iface, sub_iface, pos_keys = set(), 0, set()
    for (auth_ch, resnum, local, wt, mut, d) in picks:
        cls = comp.get(pdb, {}).get((auth_ch, str(resnum)))
        pos_keys.add((auth_ch, resnum))
        if cls == "interface_core":
            pos_iface.add((auth_ch, resnum))
            sub_iface += 1
    return len(pos_keys), len(pos_iface), sub_iface


def main():
    limit = int(os.environ.get("LIMIT", "0") or 0)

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

    files = sorted(glob.glob(os.path.join(NPZDIR, "*_assembly*.npz")))
    if limit:
        files = files[:limit]

    rows = []
    skipped = collections.Counter()
    for ap in files:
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
        if (pdb, asm) not in link:
            skipped["no_link"] += 1
            continue
        pid, uniprot = link[(pdb, asm)]
        if uniprot not in clu:
            skipped["no_cluster"] += 1
            continue
        try:
            a_mut = candidate_mutations(ap, apdb)
            s_mut = candidate_mutations(sp, spdb)
        except Exception as exc:  # noqa: BLE001
            skipped[str(exc)[:40]] += 1
            continue
        if not a_mut or not s_mut:
            skipped["empty"] += 1
            continue

        # candidate positions and their core fraction, separately for the two
        # input modes: the single-chain file contains one chain, the assembly
        # file contains every copy, and the null must use the matching universe
        cand_pos_a = {(x[0], x[1]) for x in a_mut}
        core_pos_a = {(x[0], x[1]) for x in a_mut
                      if comp.get(pdb, {}).get((x[0], str(x[1]))) == "interface_core"}
        p_core_a = len(core_pos_a) / len(cand_pos_a) if cand_pos_a else 0.0
        cand_pos_s = {(x[0], x[1]) for x in s_mut}
        core_pos_s = {(x[0], x[1]) for x in s_mut
                      if comp.get(pdb, {}).get((x[0], str(x[1]))) == "interface_core"}
        p_core_s = len(core_pos_s) / len(cand_pos_s) if cand_pos_s else 0.0

        for k in KS:
            s_top = rank(s_mut, k)
            a_top = rank(a_mut, k)
            s_u, s_pos_if, s_sub_if = annotate(s_top, comp, pdb)
            a_u, a_pos_if, a_sub_if = annotate(a_top, comp, pdb)
            rows.append({
                "model": model, "pdb": pdb, "assembly_id": asm,
                "protein_id": pid, "uniprot": uniprot, "cluster": clu[uniprot],
                "K": k, "n_candidates_single": len(cand_pos_s),
                "n_core_candidates_single": len(core_pos_s), "p_core_single": round(p_core_s, 5),
                "n_candidates_assembly": len(cand_pos_a),
                "n_core_candidates_assembly": len(core_pos_a), "p_core_assembly": round(p_core_a, 5),
                "single_unique": s_u, "single_core_unique": s_pos_if,
                "single_excess_unique": round(s_pos_if - s_u * p_core_s, 4),
                "single_core_sub": s_sub_if,
                "single_excess_sub": round(s_sub_if - k * p_core_s, 4),
                "assembly_unique": a_u, "assembly_core_unique": a_pos_if,
                "assembly_excess_unique": round(a_pos_if - a_u * p_core_a, 4),
                "assembly_core_sub": a_sub_if,
                "assembly_excess_sub": round(a_sub_if - k * p_core_a, 4),
            })

    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(rows)

    summary = {"rows": len(rows), "skipped": dict(skipped),
               "n_clusters": len({r["cluster"] for r in rows}),
               "by_model_K": {}}
    for model in sorted({r["model"] for r in rows}):
        summary["by_model_K"][model] = {}
        for k in KS:
            sub = [r for r in rows if r["model"] == model and r["K"] == k]
            if not sub:
                continue
            entry = {}
            for mode in ("single", "assembly"):
                entry[mode] = {
                    "n_structures": len(sub),
                    "median_p_core": round(statistics.median(r[f"p_core_{mode}"] for r in sub), 4),
                    "mean_expected_sub": round(statistics.mean(k * r[f"p_core_{mode}"] for r in sub), 3),
                    "mean_observed_sub": round(statistics.mean(r[f"{mode}_core_sub"] for r in sub), 3),
                    "median_observed_sub": statistics.median(r[f"{mode}_core_sub"] for r in sub),
                    "mean_unique_positions": round(statistics.mean(r[f"{mode}_unique"] for r in sub), 2),
                    "mean_core_unique": round(statistics.mean(r[f"{mode}_core_unique"] for r in sub), 3),
                    "mean_excess_unique": round(statistics.mean(r[f"{mode}_excess_unique"] for r in sub), 3),
                }
                # cluster-level paired test on the excess
                by_cluster = collections.defaultdict(list)
                for r in sub:
                    by_cluster[r["cluster"]].append(r[f"{mode}_excess_unique"])
                vals = [statistics.median(v) for v in by_cluster.values()]
                entry[mode]["n_clusters"] = len(vals)
                entry[mode]["cluster_median_excess"] = round(statistics.median(vals), 4)
                if len(vals) >= 5 and any(abs(v) > 1e-12 for v in vals):
                    t = wilcoxon(vals, alternative="greater")
                    entry[mode]["wilcoxon_p_greater"] = float(t.pvalue)
                    t2 = wilcoxon(vals, alternative="two-sided")
                    entry[mode]["wilcoxon_p_two_sided"] = float(t2.pvalue)
            summary["by_model_K"][model][str(k)] = entry

    with open(OUT_JSON, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
