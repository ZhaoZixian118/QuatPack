#!/usr/bin/env python3
"""Experimental anchor: do predicted mutation directions agree with measured effects?

For every FireProtDB substitution that maps onto a structure, this script takes
the model's predicted change in log-likelihood under each input mode and tests
its correlation with the measured stability effect.

Predicted quantity: log P(target residue | structure, context) minus
                    log P(wild-type residue | structure, context)

A substitution the model favors has a positive value; a destabilizing mutation
has a negative measured ddG (or lowered Tm), so the expected correlation is
negative for ddG. Results are reported per compartment.

Input : results/mpnn_npz (both models), results/mutation_compartment.tsv,
        FireProtDB measurement table
Output: results/experimental_anchor.tsv, results/experimental_anchor.json"""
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
from scipy.stats import spearmanr

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FP = os.environ.get("FIREPROTDB_DIR", os.path.join(ROOT, "data/raw/fireprotdb_dump_2025_09_22/extracted"))
NPZDIR = os.path.join(ROOT, "results/mpnn_npz")
INPUTS = os.path.join(ROOT, "data/raw/mpnn_inputs")
MUTMAP = os.path.join(ROOT, "results/mutation_compartment.tsv")
OUT = os.path.join(ROOT, "results/experimental_anchor.tsv")
OUT_JSON = os.path.join(ROOT, "results/experimental_anchor.json")

AA = "ACDEFGHIKLMNPQRSTVWYX"
STANDARD = {"DDG", "DTM"}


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


def per_position(npz_path, pdb_path):
    """{(auth_chain, resnum): array of 20 log-probabilities}"""
    d = np.load(npz_path)
    logp = d["log_p"]
    if logp.ndim == 3:
        logp = logp[0]
    mask = d["mask"].astype(bool)
    idx = np.where(mask)[0]
    order = residue_order(pdb_path)
    if len(idx) != len(order):
        raise RuntimeError("index mismatch")
    return {order[k]: logp[i][:20] for k, i in enumerate(idx)}


def load_measured():
    """(protein_id, position, target_aa) -> (ddG, dTm) from FireProtDB."""
    mut_src = {}
    with open(os.path.join(FP, "mutant.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            mut_src[int(r["id"])] = int(r["source_id"])
    sub = {}
    for r in csv.DictReader(open(os.path.join(FP, "substitution.tsv")), delimiter="\t"):
        sub[int(r["mutant_id"])] = (int(r["position"]), r["source_aa"], r["target_aa"])
    ddg, dtm = collections.defaultdict(list), collections.defaultdict(list)
    with open(os.path.join(FP, "measurement.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            t = r["type"]
            if t not in STANDARD:
                continue
            try:
                mid = int(r["mutant_id"])
            except (TypeError, ValueError):
                continue          # the dump carries \N placeholders
            if mid not in sub:
                continue
            pos, src, tgt = sub[mid]
            try:
                v = float(r["num_value"])
            except (TypeError, ValueError):
                continue
            key = (mut_src.get(mid), pos, tgt)
            (ddg if t == "DDG" else dtm)[key].append(v)
    return ddg, dtm


def main():
    ddg_meas, dtm_meas = load_measured()
    print(f"measured DDG keys {len(ddg_meas)}, DTM keys {len(dtm_meas)}", flush=True)

    # mutation -> (pdb, auth_chain, auth_seq, compartment, protein_id, target)
    mapped = []
    with open(MUTMAP) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            mapped.append(r)

    rows = []
    cache = {}
    for r in mapped:
        pdb, model = r["pdb"], r.get("model", "proteinmpnn")
        key = (pdb, "proteinmpnn")
        if key not in cache:
            ap = os.path.join(NPZDIR, f"proteinmpnn_{pdb}_assembly{r['assembly_id']}.npz")
            sp = os.path.join(NPZDIR, f"proteinmpnn_{pdb}_single.npz")
            apdb = os.path.join(INPUTS, f"{pdb}_assembly{r['assembly_id']}.pdb")
            spdb = os.path.join(INPUTS, f"{pdb}_single.pdb")
            if not (os.path.exists(ap) and os.path.exists(sp) and os.path.exists(apdb) and os.path.exists(spdb)):
                cache[key] = None
                continue
            try:
                cache[key] = (per_position(ap, apdb), per_position(sp, spdb))
            except Exception:
                cache[key] = None
        entry = cache[key]
        if entry is None:
            continue
        a_pos, s_pos = entry
        pos_key = (r["auth_chain"], int(r["pdb_seq"]))
        a_lp = a_pos.get(pos_key)
        s_lp = s_pos.get(pos_key)
        if a_lp is None or s_lp is None:
            continue
        tgt = r["target_aa"]
        wt = r["src_aa"]
        if tgt not in AA or wt not in AA:
            continue
        ti, wi = AA.index(tgt), AA.index(wt)
        pkey = (int(r["protein_id"]), int(r["uniprot_pos"]), tgt)

        dd = statistics.median(ddg_meas[pkey]) if pkey in ddg_meas else None
        dt = statistics.median(dtm_meas[pkey]) if pkey in dtm_meas else None
        if dd is None and dt is None:
            continue
        rows.append({"pdb": pdb, "compartment": r["compartment"],
                     "model": "proteinmpnn",
                     "predicted_assembly": round(float(a_lp[ti] - a_lp[wi]), 4),
                     "predicted_single": round(float(s_lp[ti] - s_lp[wi]), 4),
                     "measured_ddg": dd, "measured_dtm": dt})

    with open(OUT, "w", newline="") as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
            w.writeheader(); w.writerows(rows)

    summary = {"n_rows": len(rows), "by_compartment": {}}
    for comp in ("interface_core", "interface_rim", "interior", "surface"):
        sub = [r for r in rows if r["compartment"] == comp]
        entry = {"n": len(sub)}
        for meas in ("measured_ddg", "measured_dtm"):
            pairs = [(r["predicted_assembly"], r[meas]) for r in sub if r[meas] is not None]
            pairs_s = [(r["predicted_single"], r[meas]) for r in sub if r[meas] is not None]
            if len(pairs) >= 10:
                rho_a = spearmanr([p[0] for p in pairs], [p[1] for p in pairs])
                rho_s = spearmanr([p[0] for p in pairs_s], [p[1] for p in pairs_s])
                entry[meas] = {"n": len(pairs),
                               "rho_assembly": round(float(rho_a.statistic), 4),
                               "p_assembly": float(rho_a.pvalue),
                               "rho_single": round(float(rho_s.statistic), 4),
                               "p_single": float(rho_s.pvalue)}
        summary["by_compartment"][comp] = entry
    with open(OUT_JSON, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
