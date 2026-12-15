#!/usr/bin/env python3
"""Check fp32 versus fp16 consistency for per-residue polarity log-odds.

fp16 was introduced to fit larger assemblies. The ranking must agree with fp32
on the reported quantity: Spearman rho >= 0.99 per structure and median absolute
difference <= 0.02.

Usage:
  python code/11_check_fp16_consistency.py <fp32_dir> <fp16_dir>

Both directories must contain .npz files with identical basenames. The PDB is
looked up from data/raw/mpnn_inputs by that basename."""
from __future__ import annotations

import collections
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUTS = os.path.join(ROOT, "data/raw/mpnn_inputs")
OUT = os.path.join(ROOT, "results/fp16_consistency.json")

AA = "ACDEFGHIKLMNPQRSTVWYX"
POLAR = set("DEKR")
HYDROPHOBIC = set("AVLIMFW")


def polarity(npz_path, pdb_path):
    d = np.load(npz_path)
    logp = d["log_p"]
    if logp.ndim == 3:
        logp = logp[0]
    mask = d["mask"].astype(bool)
    idx = np.where(mask)[0]

    seen, order = set(), []
    with open(pdb_path) as fh:
        for l in fh:
            if not l.startswith("ATOM"):
                continue
            k = (l[21], l[22:27])
            if k in seen:
                continue
            seen.add(k); order.append(k)
    if len(idx) != len(order):
        raise RuntimeError(f"{npz_path}: {len(idx)} modelled vs {len(order)} pdb residues")

    vals = np.empty(len(idx))
    for k, i in enumerate(idx):
        row = logp[i]
        p_pol = np.logaddexp.reduce([row[AA.index(a)] for a in POLAR])
        p_hyd = np.logaddexp.reduce([row[AA.index(a)] for a in HYDROPHOBIC])
        vals[k] = p_pol - p_hyd
    return order, vals


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    d32, d16 = sys.argv[1], sys.argv[2]

    results = []
    for p32 in sorted(glob.glob(os.path.join(d32, "*.npz"))):
        base = os.path.basename(p32)
        p16 = os.path.join(d16, base)
        if not os.path.exists(p16):
            continue
        stem = base[:-4]
        pdbname = stem.split("_", 1)[1] if "_" in stem else stem
        cand = [os.path.join(INPUTS, f"{pdbname}.pdb")]
        pdb = next((c for c in cand if os.path.exists(c)), None)
        if pdb is None:
            results.append({"npz": base, "status": "pdb_not_found"})
            continue
        o32, v32 = polarity(p32, pdb)
        o16, v16 = polarity(p16, pdb)
        if o32 != o16:
            results.append({"npz": base, "status": "residue_order_differs"})
            continue
        rho = spearmanr(v32, v16).statistic
        mad = float(np.median(np.abs(v32 - v16)))
        results.append({
            "npz": base, "n_residues": len(v32),
            "spearman": round(float(rho), 5),
            "median_abs_diff": round(mad, 5),
            "pass": bool(rho >= 0.99 and mad <= 0.02),
        })
        print(f"  {base:34s} n={len(v32):5d}  rho={rho:.5f}  medAbsDiff={mad:.4f}  "
              f"{'PASS' if rho >= 0.99 and mad <= 0.02 else 'FAIL'}")

    ok = [r for r in results if r.get("pass")]
    summary = {
        "structures_compared": len(results),
        "passing": len(ok),
        "all_pass": bool(results) and len(ok) == len([r for r in results if "pass" in r]),
        "results": results,
    }
    with open(OUT, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"\n{summary['passing']}/{len(results)} structures pass -> {OUT}")


if __name__ == "__main__":
    main()
