#!/usr/bin/env python3
"""Per-position polarity preference from ProteinMPNN/SolubleMPNN conditional probabilities.

Metric:
    polarity_logodds(pos) = log P(D,E,K,R | structure) - log P(A,V,L,I,M,F,W | structure)
computed from the conditional distribution at each position given the rest of
the chain(s) as context. No sampling is performed, so the number is deterministic.

Index mapping: in the .npz, positions with mask == 1 follow the input PDB in
file order and are keyed by (chain letter, author residue number). These join
directly onto results/interface_classification.tsv.

Input : directory holding <PDB>_assembly<N>.npz and <PDB>_single.npz
Output: results/polarity_per_residue.tsv
        results/polarity_per_compartment.tsv
        results/polarity_summary.json"""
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
CLASSIF = os.path.join(ROOT, "results/interface_classification.tsv")
PDBDIR = os.path.join(ROOT, "data/raw/mpnn_inputs")
OUT_RES = os.path.join(ROOT, "results/polarity_per_residue.tsv")
OUT_COMP = os.path.join(ROOT, "results/polarity_per_compartment.tsv")
OUT_JSON = os.path.join(ROOT, "results/polarity_summary.json")

AA = "ACDEFGHIKLMNPQRSTVWYX"
POLAR = set("DEKR")
HYDROPHOBIC = set("AVLIMFW")
COMPARTMENTS = ["interface_core", "interface_rim", "interior", "surface"]


def load_chainmap(assembly_pdb_path):
    """exported letter -> auth chain id, as written by code/07."""
    path = assembly_pdb_path.replace(".pdb", ".chainmap.tsv")
    if not os.path.exists(path):
        return None
    m = {}
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            m[r["exported_chain"]] = r["auth_chain"]
    return m


def residue_order(pdb_path):
    """[(chain, resnum)] in the same order ProteinMPNN parses the file."""
    order, seen = [], set()
    with open(pdb_path) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            key = (line[21], line[22:27])
            if key in seen:
                continue
            seen.add(key)
            order.append((line[21], int(line[22:26])))
    return order


def polarity_scores(npz_path, pdb_path):
    """[(chain, resnum, polarity_logodds)] for every real residue."""
    d = np.load(npz_path)
    logp = d["log_p"]
    if logp.ndim == 3:
        logp = logp[0]
    mask = d["mask"].astype(bool)
    idx = np.where(mask)[0]
    order = residue_order(pdb_path)
    if len(idx) != len(order):
        raise RuntimeError(f"{npz_path}: {len(idx)} modelled residues vs {len(order)} in PDB")

    out = []
    seen_in_chain = collections.Counter()
    for k, i in enumerate(idx):
        row = logp[i]
        p_pol = np.logaddexp.reduce([row[AA.index(a)] for a in POLAR if AA.index(a) < len(row)])
        p_hyd = np.logaddexp.reduce([row[AA.index(a)] for a in HYDROPHOBIC if AA.index(a) < len(row)])
        ch, resnum = order[k]
        # index of this residue within its own chain; copies of a homo-oligomer can
        # carry DIFFERENT author numbering per chain (e.g. chain A 1-107, chain D
        # 201-307 in 1QPF), so author numbers cannot be used to line copies up with
        # the monomer input. Position-in-chain can.
        local_idx = seen_in_chain[ch]
        seen_in_chain[ch] += 1
        out.append((ch, resnum, local_idx, float(p_pol - p_hyd)))
    return out


def main():
    npzdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results/mpnn_npz")

    comp = {}
    with open(CLASSIF) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            comp[(r["pdb"], r["assembly_id"], r["auth_chain"], r["auth_seq"])] = r

    cls_for_pdb = collections.defaultdict(dict)
    for (pdb, asm, chain, seq), r in comp.items():
        cls_for_pdb[pdb][(chain, int(seq))] = r["compartment"]

    per_res = []
    per_comp = collections.defaultdict(list)
    misses = collections.Counter()
    coverage = []

    asm_npz = sorted(glob.glob(os.path.join(npzdir, "*_assembly*.npz")))
    for ap in asm_npz:
        base = os.path.basename(ap)
        # files are <model>_<PDB>_assembly<N>.npz; the model prefix is optional so
        # the same script works on outputs from either model
        m = re.match(r"(?:([a-z0-9]+)_)?([0-9A-Za-z]{4})_assembly(\d+)\.npz", base)
        if not m:
            continue
        model, pdb, asm = m.group(1) or "proteinmpnn", m.group(2), m.group(3)
        sp = ap.replace(f"_assembly{asm}.npz", "_single.npz")
        apdb = os.path.join(PDBDIR, f"{pdb}_assembly{asm}.pdb")
        spdb = os.path.join(PDBDIR, f"{pdb}_single.pdb")
        if not (os.path.exists(sp) and os.path.exists(apdb) and os.path.exists(spdb)):
            misses["missing_inputs"] += 1
            continue
        try:
            a_scores = polarity_scores(ap, apdb)
            s_scores = polarity_scores(sp, spdb)
        except Exception as exc:  # noqa: BLE001
            misses[str(exc)[:60]] += 1
            continue

        chainmap = load_chainmap(apdb)
        if chainmap is None:
            misses["no_chainmap"] += 1
            continue

        single_map = {c[2]: c[3] for c in s_scores}   # keyed by position-in-chain
        # every copy of a homo-oligomer is the same protein, so a position in copy
        # B is compared against the SAME position in the single-chain input (which
        # only ever contains one chain). Matching on chain letter would silently
        # keep only the first copy.
        joined_here = 0
        for ch, resnum, local_idx, a_val in a_scores:
            auth_ch = chainmap.get(ch, ch)
            cls = cls_for_pdb.get(pdb, {}).get((auth_ch, resnum))
            if cls is None:
                misses["no_compartment"] += 1
                continue
            s_val = single_map.get(local_idx)
            per_res.append({
                "model": model, "pdb": pdb, "assembly_id": asm, "chain": ch, "resnum": resnum,
                "compartment": cls,
                "polarity_assembly": round(a_val, 4),
                "polarity_single": "" if s_val is None else round(s_val, 4),
                "delta": "" if s_val is None else round(a_val - s_val, 4),
            })
            if s_val is not None:
                per_comp[(model, pdb, asm, cls)].append((s_val, a_val, a_val - s_val))
                joined_here += 1

        # Coverage guard. Three separate join failures tonight were all silent
        # (renamed chains, copy-to-monomer matching, filename regex); each simply
        # produced fewer residues and exited cleanly. This assertion makes the
        # loss loud instead.
        if a_scores and joined_here < len(a_scores):
            cov = joined_here / len(a_scores)
            coverage.append({"model": model, "pdb": pdb, "assembly_id": asm,
                             "residues_in_pdb": len(a_scores), "residues_joined": joined_here,
                             "fraction": round(cov, 4)})
            if cov < 0.95:
                print(f"  COVERAGE WARNING {pdb}: {joined_here}/{len(a_scores)} = {cov:.1%}",
                      flush=True)

    with open(OUT_RES, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_res[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(per_res)

    rows = []
    for (model, pdb, asm, cls), vals in sorted(per_comp.items()):
        s = [v[0] for v in vals]; a = [v[1] for v in vals]; d = [v[2] for v in vals]
        rows.append({
            "model": model, "pdb": pdb, "assembly_id": asm, "compartment": cls, "n_positions": len(vals),
            "polarity_single_median": round(statistics.median(s), 4),
            "polarity_assembly_median": round(statistics.median(a), 4),
            "delta_median": round(statistics.median(d), 4),
            "delta_mean": round(statistics.mean(d), 4),
        })
    with open(OUT_COMP, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(rows)

    # Sign distribution, per enzyme (not per assembly): whether the polarity shift
    # has a consistent direction across the panel decides whether a mean is even
    # meaningful. A mean of -3.40 built from 55 negative and 48 positive enzymes is
    # not a result; it is two results cancelling.
    # Group by ENZYME, not by assembly: an enzyme can have several assemblies and
    # counting them separately would let a well-structured protein vote twice.
    pdb2enz = {}
    link_path = os.path.join(ROOT, "results/enzyme_homo_link.tsv")
    if os.path.exists(link_path):
        with open(link_path) as fh:
            for rec in csv.DictReader(fh, delimiter="\t"):
                pdb2enz[rec["pdb"]] = rec["protein_id"]

    enz_delta = collections.defaultdict(dict)
    for r in rows:
        if r["compartment"] != "interface_core":
            continue
        enz = pdb2enz.get(r["pdb"], r["pdb"])
        enz_delta[r["model"]].setdefault(enz, []).append(r["delta_median"])
    signs = {}
    for model, per_pdb in enz_delta.items():
        vals = [statistics.median(v) for v in per_pdb.values()]
        if not vals:
            continue
        neg = sum(1 for v in vals if v < -0.05)
        pos = sum(1 for v in vals if v > 0.05)
        flat = len(vals) - neg - pos
        signs[model] = {
            "enzymes_with_data": len(vals),
            "negative_lt_-0.05": neg, "positive_gt_0.05": pos, "near_zero": flat,
            "median": round(statistics.median(vals), 4),
            "mean": round(statistics.mean(vals), 4),
            "min": round(min(vals), 4), "max": round(max(vals), 4),
        }

    summary = {"npz_assemblies": len(asm_npz), "residues": len(per_res),
               "entries": len(rows), "misses": dict(misses),
               "coverage_incomplete": [c for c in coverage if c["fraction"] < 0.95],
               "interface_core_sign_distribution": signs}
    with open(OUT_JSON, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
