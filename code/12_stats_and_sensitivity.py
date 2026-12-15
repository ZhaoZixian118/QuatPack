#!/usr/bin/env python3
"""Statistics, sensitivity checks, and the polarity-gain / interface-cost tradeoff.

Implements paired tests on the enzyme-level difference between SolubleMPNN and
ProteinMPNN (two-sided Wilcoxon signed-rank, matched-pairs rank-biserial
correlation, Hodges-Lehmann pseudo-median, 10,000-fold enzyme-level bootstrap
95% CI), repeats them per compartment, reports odds-ratio-scaled effects, runs
two coverage/assembly-type sensitivity analyses, and writes the trade-off table
of exterior solubilization gain versus interface-core cost.

Input : results/polarity_per_compartment.tsv, results/interface_entry_summary.tsv,
        results/coverage_per_enzyme.tsv, results/entry_assembly_catalog.tsv
Output: results/stats_main.json, results/sensitivity.json, results/tradeoff.tsv"""
from __future__ import annotations

import collections
import csv
import json
import math
import os
import random
import statistics

import numpy as np
from scipy import stats

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COMP = os.path.join(ROOT, "results/polarity_per_compartment.tsv")
LINK = os.path.join(ROOT, "results/enzyme_homo_link.tsv")
CATALOG = os.path.join(ROOT, "results/entry_assembly_catalog.tsv")
OUT_STATS = os.path.join(ROOT, "results/stats_main.json")
OUT_SENS = os.path.join(ROOT, "results/sensitivity.json")
OUT_TRADE = os.path.join(ROOT, "results/tradeoff.tsv")

COMPARTMENTS = ["interface_core", "interface_rim", "interior", "surface"]
N_BOOT = 10000
random.seed(37)


def rank_biserial(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation from a Wilcoxon signed-rank test."""
    d = d[d != 0]
    if len(d) == 0:
        return float("nan")
    ranks = stats.rankdata(np.abs(d))
    pos = ranks[d > 0].sum()
    neg = ranks[d < 0].sum()
    return float((pos - neg) / ranks.sum())


def hodges_lehmann(d: np.ndarray) -> float:
    n = len(d)
    walsh = [ (d[i] + d[j]) / 2 for i in range(n) for j in range(i, n) ]
    return float(np.median(walsh))


def boot_ci(vals, n=N_BOOT, alpha=0.05):
    vals = list(vals)
    meds = [statistics.median(random.choices(vals, k=len(vals))) for _ in range(n)]
    meds.sort()
    return float(meds[int(alpha / 2 * n)]), float(meds[int((1 - alpha / 2) * n) - 1])


def describe(vals):
    v = np.asarray(vals, dtype=float)
    if len(v) < 3:
        return {"n": len(v), "median": float(np.median(v)) if len(v) else None}
    w = stats.wilcoxon(v, alternative="two-sided")
    lo, hi = boot_ci(list(v))
    return {
        "n": int(len(v)),
        "median": round(float(np.median(v)), 4),
        "mean": round(float(np.mean(v)), 4),
        "odds_ratio_from_median": round(float(math.exp(abs(np.median(v)))), 3),
        "wilcoxon_stat": float(w.statistic),
        "wilcoxon_p": float(w.pvalue),
        "rank_biserial": round(rank_biserial(v), 4),
        "hodges_lehmann": round(hodges_lehmann(v), 4),
        "bootstrap_ci95": [round(lo, 4), round(hi, 4)],
        "n_negative": int((v < -0.05).sum()),
        "n_positive": int((v > 0.05).sum()),
        "n_near_zero": int(((v >= -0.05) & (v <= 0.05)).sum()),
    }


def load():
    rows = list(csv.DictReader(open(COMP), delimiter="\t"))
    pdb2enz = {}
    for r in csv.DictReader(open(LINK), delimiter="\t"):
        pdb2enz[r["pdb"]] = r["protein_id"]
    return rows, pdb2enz


def enzyme_level(rows, pdb2enz, model, compartment, keep=None):
    """Enzyme-level delta: median of the assembly-level medians per enzyme."""
    per = collections.defaultdict(list)
    for r in rows:
        if r["model"] != model or r["compartment"] != compartment:
            continue
        if keep is not None and not keep(r):
            continue
        per[pdb2enz.get(r["pdb"], r["pdb"])].append(float(r["delta_median"]))
    return {e: statistics.median(v) for e, v in per.items()}


def main():
    rows, pdb2enz = load()

    # ---------- main statistics ----------
    main_out = {}
    for model in ("proteinmpnn", "solublempnn"):
        main_out[model] = {}
        for c in COMPARTMENTS:
            vals = list(enzyme_level(rows, pdb2enz, model, c).values())
            if vals:
                main_out[model][c] = describe(vals)

    # paired dd-polarity per compartment
    dd_out = {}
    for c in COMPARTMENTS:
        a = enzyme_level(rows, pdb2enz, "proteinmpnn", c)
        b = enzyme_level(rows, pdb2enz, "solublempnn", c)
        common = sorted(set(a) & set(b))
        if common:
            dd_out[c] = describe([b[e] - a[e] for e in common])
    main_out["dd_polarity_solublempnn_minus_proteinmpnn"] = dd_out

    with open(OUT_STATS, "w") as fh:
        json.dump(main_out, fh, indent=1)
    print("interface core dd-polarity:", json.dumps(dd_out.get("interface_core", {}), indent=1))

    # ---------- sensitivity ----------
    # per-assembly coverage comes from the polarity run; rebuild from the summary
    summary = json.load(open(os.path.join(ROOT, "results/polarity_summary.json")))
    low = {(c["pdb"], c["assembly_id"]) for c in summary.get("coverage_incomplete", [])}

    auth = {}
    for r in csv.DictReader(open(CATALOG), delimiter="\t"):
        auth[(r["pdb"], r["assembly_id"])] = r["assembly_details"] or ""

    sens = {}
    for label, keep in [
        ("all", lambda r: True),
        ("drop_coverage_below_95pct",
         lambda r: (r["pdb"], r["assembly_id"]) not in low),
        ("author_defined_only",
         lambda r: auth.get((r["pdb"], r["assembly_id"]), "").startswith("author")),
    ]:
        per_model = {}
        for model in ("proteinmpnn", "solublempnn"):
            vals = list(enzyme_level(rows, pdb2enz, model, "interface_core", keep).values())
            if vals:
                per_model[model] = {"n_enzymes": len(vals),
                                    "median": round(statistics.median(vals), 4),
                                    "n_negative": int(sum(1 for v in vals if v < -0.05)),
                                    "n_positive": int(sum(1 for v in vals if v > 0.05))}
        sens[label] = per_model
    with open(OUT_SENS, "w") as fh:
        json.dump(sens, fh, indent=1)
    print("\nsensitivity:", json.dumps(sens, indent=1))

    # ---------- trade-off: surface gain vs interface cost ----------
    trade = []
    for model in ("proteinmpnn", "solublempnn"):
        surf = enzyme_level(rows, pdb2enz, model, "surface")
        core = enzyme_level(rows, pdb2enz, model, "interface_core")
        common = sorted(set(surf) & set(core))
        if common:
            trade.append({"model": model, "n_enzymes": len(common),
                          "surface_gain_median": round(statistics.median([surf[e] for e in common]), 4),
                          "interface_cost_median": round(statistics.median([core[e] for e in common]), 4)})
    # paired difference of the two models on the surface (the solubilisation gain)
    a = enzyme_level(rows, pdb2enz, "proteinmpnn", "surface")
    b = enzyme_level(rows, pdb2enz, "solublempnn", "surface")
    ac = enzyme_level(rows, pdb2enz, "proteinmpnn", "interface_core")
    bc = enzyme_level(rows, pdb2enz, "solublempnn", "interface_core")
    common = sorted(set(a) & set(b) & set(ac) & set(bc))
    if common:
        # both contrasts on the same enzyme set; the previous version paired the
        # surface difference (100 enzymes) with the global core median (98)
        trade.append({"model": "solublempnn_minus_proteinmpnn",
                      "n_enzymes": len(common),
                      "surface_gain_median": round(statistics.median([b[e] - a[e] for e in common]), 4),
                      "interface_cost_median": round(statistics.median([bc[e] - ac[e] for e in common]), 4)})
    with open(OUT_TRADE, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(trade[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(trade)
    print("\ntradeoff:", json.dumps(trade, indent=1))

    cl = cluster_statistics()
    if cl:
        print("\n=== cluster level (primary) ===")
        print("clusters:", cl["n_clusters_total"])
        print("dd-polarity interface_core:", json.dumps(cl["dd_polarity"]["interface_core"], indent=1))




# ---------------------------------------------------------------------------
# Cluster-level inference (added 2026-11-26).
#
# The enzyme-level p-values use 98 enzymes, but the panel contains only 82
# sequence-nonredundant clusters at 30% identity (largest cluster: 9 enzymes).
# Reporting an enzyme-level p-value as if the enzymes were independent is
# homologous pseudoreplication. The primary statistics are therefore recomputed
# with the cluster as the sampling unit; enzyme-level and assembly-level numbers
# stay as parallel sensitivity analyses.
# ---------------------------------------------------------------------------

CLUSTERS = os.path.join(ROOT, "data/derived/clusters_30pct.tsv")


def cluster_of():
    """UniProt accession -> 30%-identity cluster representative."""
    m = {}
    if not os.path.exists(CLUSTERS):
        return m
    with open(CLUSTERS) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                # mmseqs easy-cluster writes <representative> <member>; the map we
                # need is member -> representative. Reading it the other way round
                # split the largest cluster into singletons and inflated the
                # cluster count from 82 to 91 (88 after restricting to enzymes
                # with data), which is the impossible "88 clusters out of 82".
                m[parts[1]] = parts[0]
    return m


def to_cluster_level(enzyme_vals, prot2uni, clu):
    """Collapse enzyme-level values to cluster-level: median within cluster."""
    per = collections.defaultdict(list)
    for pid, v in enzyme_vals.items():
        uni = prot2uni.get(pid)
        c = clu.get(uni, uni or pid)
        per[c].append(v)
    return {c: statistics.median(v) for c, v in per.items()}


def cluster_statistics():
    rows, pdb2enz = load()
    prot2uni = {}
    for r in csv.DictReader(open(PRIMARY_TSV), delimiter="\t"):
        prot2uni[r["protein_id"]] = r["uniprot"]
    clu = cluster_of()
    if not clu:
        print("clusters file missing - skipping cluster-level statistics")
        return None

    out = {"n_clusters_total": len(set(clu.values())), "models": {}, "dd_polarity": {}}
    for model in ("proteinmpnn", "solublempnn"):
        out["models"][model] = {}
        for c in COMPARTMENTS:
            enz = enzyme_level(rows, pdb2enz, model, c)
            cl = to_cluster_level(enz, prot2uni, clu)
            if cl:
                d = describe(list(cl.values()))
                d["n_enzymes_collapsed"] = len(enz)
                out["models"][model][c] = d

    for c in COMPARTMENTS:
        # Pair the two models at the enzyme level first, then collapse to
        # clusters: subtracting separately collapsed cluster medians breaks the
        # enzyme pairing whenever a cluster contains more than one enzyme.
        a = enzyme_level(rows, pdb2enz, "proteinmpnn", c)
        b = enzyme_level(rows, pdb2enz, "solublempnn", c)
        common = sorted(set(a) & set(b))
        if not common:
            continue
        enz_diff = {e: b[e] - a[e] for e in common}
        cl = to_cluster_level(enz_diff, prot2uni, clu)
        if cl:
            d = describe(list(cl.values()))
            d["n_enzymes_paired"] = len(enz_diff)
            out["dd_polarity"][c] = d
    with open(os.path.join(ROOT, "results/stats_cluster_level.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


PRIMARY_TSV = os.path.join(ROOT, "results/protein_primary_structure.tsv")


if __name__ == "__main__":
    main()
