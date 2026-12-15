#!/usr/bin/env python3
"""Summarise the tied-design rerun and the term-wise decomposition.

Reads results/pyrosetta_decomp_shard_*.tsv (written by 28) and writes
results/energy_summary.json. Paired statistics use structure-model pairs with
both assembly and single-chain designs that pass the fixed fa_rep convergence
criterion. No outcome-based filtering is applied."""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import statistics

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results/energy_summary.json")

TERMS = ("fa_sol_lk", "hbond_total", "fa_rep", "dSASA_int",
         "dg_per_100A2", "dN_charged_core", "n_mut_core")


def load_rows():
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results/pyrosetta_decomp_shard_*.tsv"))):
        rows += [r for r in csv.DictReader(open(f), delimiter="\t") if r.get("ddg")]
    return rows


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


LINK = {}
CLU = {}
def _load_maps():
    if LINK:
        return
    link_path = os.path.join(ROOT, "results/enzyme_homo_link.tsv")
    if os.path.exists(link_path):
        for r in csv.DictReader(open(link_path), delimiter="\t"):
            LINK[r["pdb"]] = r["uniprot"]
    cl_path = os.path.join(ROOT, "data/derived/clusters_30pct.tsv")
    if os.path.exists(cl_path):
        for line in open(cl_path):
            parts = line.split()
            if len(parts) >= 2:
                CLU[parts[0]] = parts[0]
                CLU[parts[1]] = parts[0]


def link_cluster(pdb):
    _load_maps()
    return CLU.get(LINK.get(pdb, ""), pdb)


def cluster_medians(xs, ys, groups):
    """Collapse paired values to cluster medians before testing.

    The sampling unit is the 30%-identity cluster, so tests on 183
    structure-model pairs overstate precision when one cluster contributes
    many structures.
    """
    by = collections.defaultdict(lambda: ([], []))
    for x, y, g in zip(xs, ys, groups):
        if x is None or y is None:
            continue
        by[g][0].append(x)
        by[g][1].append(y)
    cx = [statistics.median(v[0]) for v in by.values()]
    cy = [statistics.median(v[1]) for v in by.values()]
    return cx, cy


def cluster_bootstrap_rho(xs, ys, groups, n_boot=5000, seed=37):
    """Cluster bootstrap for a pair-level Spearman correlation."""
    rng = np.random.default_rng(seed)
    by = collections.defaultdict(list)
    for x, y, g in zip(xs, ys, groups):
        by[g].append((x, y))
    keys = list(by)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(keys, size=len(keys), replace=True)
        sub = [p for g in pick for p in by[g]]
        xv = [p[0] for p in sub]
        yv = [p[1] for p in sub]
        if len(set(xv)) < 2 or len(set(yv)) < 2:
            continue
        vals.append(float(spearmanr(xv, yv).statistic))
    if not vals:
        return None
    arr = np.array(vals)
    n_lo = int((arr <= 0).sum()); n_hi = int((arr >= 0).sum())
    return {
        "ci95": [round(float(np.percentile(arr, 2.5)), 3),
                 round(float(np.percentile(arr, 97.5)), 3)],
        # Phipson-Smyth continuity correction; no replicate crossing zero
        # gives the resolution bound 2/(B+1), never an exact 0.0.
        "p_two_sided_boot": float(min(1.0, 2 * (min(n_lo, n_hi) + 1) / (len(arr) + 1))),
        "n_clusters": len(keys),
        "n_boot": len(vals),
    }


def main():
    rows = load_rows()
    ok = [r for r in rows if r.get("qcm_pass") == "1"]
    per = collections.defaultdict(dict)
    for r in ok:
        # include the assembly id: one PDB could in principle be represented by
        # more than one assembly, and pooling them would mix contexts
        per[(r["pdb"], r["model"], r.get("assembly_id", ""))][r["context"]] = r
    def _ok_area(v):
        try:
            return (float(v["single"].get("dSASA_int") or 0) > 0
                    and float(v["assembly"].get("dSASA_int") or 0) > 0)
        except (TypeError, ValueError):
            return False

    pairs = {k: v for k, v in per.items()
             if "single" in v and "assembly" in v and _ok_area(v)}

    def pairval(row, pair_field):
        """Two-chain-scoped count; refuse to fall back silently.

        Mixing whole-assembly counts into a paired contrast changes what the
        contrast means, so a missing pair column is an error, not a default.
        """
        v = row.get(pair_field)
        if v in (None, ""):
            raise SystemExit(f"missing {pair_field} for {row.get('pdb')} {row.get('model')} {row.get('context')}")
        return f(v)

    wt = [f(v["assembly"]["dg_wt"]) for v in pairs.values()]
    asm = [f(v["assembly"]["dg_design"]) for v in pairs.values()]
    sin = [f(v["single"]["dg_design"]) for v in pairs.values()]
    diff = [s - a for s, a in zip(sin, asm)]
    ddg_single = [f(v["single"]["ddg"]) for v in pairs.values()]
    ddg_asm = [f(v["assembly"]["ddg"]) for v in pairs.values()]

    out = {
        "rows_total": len(rows),
        "rows_qc_pass": len(ok),
        "pairs": len(pairs),
        "wt_median": round(statistics.median(wt), 2),
        "assembly_median": round(statistics.median(asm), 2),
        "single_median": round(statistics.median(sin), 2),
        "paired_diff_median": round(statistics.median(diff), 2),
        "paired_diff_mean": round(statistics.mean(diff), 2),
        "assembly_positive": sum(1 for x in asm if x > 0),
        "single_positive": sum(1 for x in sin if x > 0),
        "single_worse": sum(1 for x in diff if x > 0),
        "wilcoxon_p": float(wilcoxon(diff).pvalue),
        "decomposition": {},
        "matched": {},
    }

    for term in TERMS:
        vals = []
        for v in pairs.values():
            a = f(v["assembly"].get(term))
            s = f(v["single"].get(term))
            if a is not None and s is not None:
                vals.append(s - a)
        if vals:
            out["decomposition"][term] = {
                "n": len(vals),
                "median_paired_diff": round(statistics.median(vals), 3),
                "mean_paired_diff": round(statistics.mean(vals), 3),
            }

    # unsatisfied hydrogen bonds are a count, not an energy; summarise separately
    hb = []
    for v in pairs.values():
        a = f(v["assembly"].get("unsat_hbonds"))
        si = f(v["single"].get("unsat_hbonds"))
        if a is not None and si is not None:
            hb.append(si - a)
    if hb:
        out["decomposition"]["unsat_hbonds"] = {
            "n": len(hb), "median_paired_diff": round(statistics.median(hb), 2),
            "mean_paired_diff": round(statistics.mean(hb), 2)}

    for tol in (0.05, 0.10, 0.20):
        keep = []
        for k, v in pairs.items():
            ns = pairval(v["single"], "n_mutations_pair")
            na = pairval(v["assembly"], "n_mutations_pair")
            if ns is None or na is None:
                continue
            if abs(ns - na) <= tol * max(ns, na):
                keep.append((k, v))
        d = [f(v["single"]["ddg"]) - f(v["assembly"]["ddg"]) for _, v in keep]
        groups = [link_cluster(k[0]) for k, _ in keep]
        cx, cy = cluster_medians(d, d, groups)
        out["matched"][str(tol)] = {
            "n": len(d),
            "median": round(statistics.median(d), 2),
            "worse": sum(1 for x in d if x > 0),
            "cluster_n": len(cx),
            "cluster_median": round(statistics.median(cx), 2) if cx else None,
            "cluster_p": float(wilcoxon(cx).pvalue) if len(cx) > 5 else None,
            "p": float(wilcoxon(d).pvalue) if len(d) > 5 else None,
        }

    # correlations, pair-level and cluster-level (cluster medians)
    nmut = [pairval(v["single"], "n_mutations_pair") for v in pairs.values()]
    grp = [link_cluster(k[0]) for k in pairs]
    rr = spearmanr(nmut, diff)
    out["spearman_nmut_diff"] = {
        "rho": round(float(rr.statistic), 3),
        "p": float(rr.pvalue),
        "n": len(diff),
    }
    cx, cy = cluster_medians(nmut, diff, grp)
    rr_c = spearmanr(cx, cy)
    out["spearman_nmut_diff_cluster"] = {
        "rho": round(float(rr_c.statistic), 3),
        "p": float(rr_c.pvalue),
        "n": len(cx),
    }
    out["spearman_nmut_diff_boot"] = cluster_bootstrap_rho(nmut, diff, grp)

    pol = {}
    pol_path = os.path.join(ROOT, "results/polarity_per_compartment_full.tsv")
    if os.path.exists(pol_path):
        for r in csv.DictReader(open(pol_path), delimiter="\t"):
            if r["compartment"] == "interface_core":
                pol[(r["pdb"], r["model"])] = float(r["delta_median"])
    xs, ys, gs = [], [], []
    for k, v in pairs.items():
        if (k[0], k[1]) in pol:
            xs.append(pol[(k[0], k[1])])
            ys.append(f(v["single"]["ddg"]) - f(v["assembly"]["ddg"]))
            gs.append(link_cluster(k[0]))
    if len(xs) > 5:
        rr = spearmanr(xs, ys)
        out["spearman_polarity_diff"] = {
            "rho": round(float(rr.statistic), 3),
            "p": float(rr.pvalue),
            "n": len(xs),
        }
        cx, cy = cluster_medians(xs, ys, gs)
        rrc = spearmanr(cx, cy)
        out["spearman_polarity_diff_cluster"] = {
            "rho": round(float(rrc.statistic), 3),
            "p": float(rrc.pvalue),
            "n": len(cx),
        }
        out["spearman_polarity_diff_boot"] = cluster_bootstrap_rho(xs, ys, gs)

    # multiple regression: ddg difference on core charge gain, mutation count and
    # the PAIRED change in buried area. The absolute area was used in the first
    # pass, which is a different quantity and made the coefficient uninterpretable.
    link = {}
    for r in csv.DictReader(open(os.path.join(ROOT, "results/enzyme_homo_link.tsv")), delimiter="\t"):
        link[r["pdb"]] = (r["protein_id"], r["uniprot"])
    clu = {}
    cl_path = os.path.join(ROOT, "data/derived/clusters_30pct.tsv")
    if os.path.exists(cl_path):
        for line in open(cl_path):
            parts = line.split()
            if len(parts) >= 2:
                clu[parts[0]] = parts[0]; clu[parts[1]] = parts[0]

    X, y, groups = [], [], []
    for k, v in pairs.items():
        # Paired reference frame: the outcome and the area term are
        # single-minus-assembly differences, so the charge and mutation terms
        # must be paired differences too (not single-vs-WT counts).
        dn_s = pairval(v["single"], "dN_charged_core_pair")
        dn_a = pairval(v["assembly"], "dN_charged_core_pair")
        nm_s = pairval(v["single"], "n_mutations_pair")
        nm_a = pairval(v["assembly"], "n_mutations_pair")
        if None in (dn_s, dn_a, nm_s, nm_a):
            continue
        ds = f(v["single"].get("dSASA_int"))
        da = f(v["assembly"].get("dSASA_int"))
        if ds is None or da is None:
            continue
        X.append([1.0, dn_s - dn_a, nm_s - nm_a, ds - da])
        y.append(f(v["single"]["ddg"]) - f(v["assembly"]["ddg"]))
        pid, uni = link.get(k[0], ("", ""))
        groups.append(clu.get(uni, k[0]))
    if len(y) > 10:
        from scipy import stats as st
        Xm = np.array(X, dtype=float)
        yv = np.array(y, dtype=float)
        beta, *_ = np.linalg.lstsq(Xm, yv, rcond=None)
        resid = yv - Xm @ beta
        n, k = Xm.shape
        dof = n - k
        sigma2 = float(resid @ resid / dof)
        cov = sigma2 * np.linalg.inv(Xm.T @ Xm)
        se = np.sqrt(np.diag(cov))
        # cluster-robust covariance (CR1)
        bread = np.linalg.inv(Xm.T @ Xm)
        meat = np.zeros((k, k))
        for g in sorted(set(groups)):
            idx = np.array([i for i, gg in enumerate(groups) if gg == g])
            Xg = Xm[idx]; ug = resid[idx]
            s = Xg.T @ ug
            meat += np.outer(s, s)
        G = len(set(groups))
        cr = bread @ meat @ bread * (G / (G - 1)) * ((n - 1) / dof) if G > 1 else cov
        se_cr = np.sqrt(np.diag(cr))
        tvals = beta / se_cr
        pvals = 2 * st.t.sf(np.abs(tvals), G - 1)
        ss_tot = float(np.sum((yv - yv.mean()) ** 2))
        r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot else 0.0
        out["regression"] = {
            "n": n, "n_clusters": G,
            "terms": ["const", "delta_dN_charged_core_pair", "delta_n_mutations_pair", "delta_dSASA"],
            "coef": [round(float(x), 4) for x in beta],
            "p_classical": [float(x) for x in 2 * st.t.sf(np.abs(beta / se), dof)],
            "se_cluster_robust": [round(float(x), 4) for x in se_cr],
            "p_cluster_robust": [float(x) for x in pvals],
            "r2": round(r2, 3),
        }

    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
