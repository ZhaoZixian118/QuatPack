#!/usr/bin/env python3
"""SolubleMPNN replication on the 21 SKEMPI structures.

Reuses the preparation, input PDBs and mutation parsing of
35_skempi_validation.py; only the model weights and output directory change,
so the comparison is like-for-like with the ProteinMPNN result.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import statistics
import sys

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODE = os.path.join(ROOT, "code/35_skempi_validation.py")
OUT = os.path.join(ROOT, "results/skempi_soluble.json")

spec = importlib.util.spec_from_file_location("sk35", CODE)
sk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sk)

sk.MODEL_NAME = "solublempnn_v_48_020"
sk.WEIGHTS = os.environ.get("LIGANDMPNN_DIR", os.path.join(ROOT, "external/LigandMPNN/model_params"))
sk.NPZDIR = os.path.join(ROOT, "results/skempi_npz_soluble")
sk.RAW_NPZ = os.path.join(sk.NPZDIR, "_raw")
sk.MPNN_LOG = os.path.join(ROOT, "logs/skempi_soluble_mpnn.log")


def analyze():
    from scipy.stats import spearmanr
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results/skempi_validation.tsv")),
                               delimiter="\t"))
    by_pdb = {}
    for r in rows:
        r["resnum"] = int(r["resnum"])
        r["icode"] = r["icode"] or ""
        by_pdb.setdefault(r["pdb"], []).append(r)
    out_rows = []
    for pdb, muts in by_pdb.items():
        chain = muts[0]["chain"]
        for kind in ("assembly", "full", "single"):
            npz = os.path.join(sk.NPZDIR, f"{pdb}_{kind}.npz")
            pdb_in = os.path.join(sk.INPUTS, f"{pdb}_{kind}.pdb")
            if not (os.path.exists(npz) and os.path.exists(pdb_in)):
                continue
            parsed = sk.delta_logp(npz, pdb_in, muts, chain)
            for m, val, _ in parsed:
                m[f"predicted_{kind}"] = val
        for m in muts:
            if m.get("predicted_single") is not None and m.get("predicted_full") is not None \
                    and m.get("predicted_assembly") is not None:
                out_rows.append(m)

    def rho(sub, field):
        vals = [r for r in sub if r.get(field) is not None]
        if len(vals) < 10:
            return {"n": len(vals), "rho": None, "p": None}
        rr = spearmanr([float(r["ddG_bind"]) for r in vals],
                       [float(r[field]) for r in vals])
        return {"n": len(vals), "rho": round(float(rr.statistic), 3),
                "p": float(rr.pvalue)}

    # same redundancy rule as 35: one representative PDB per component
    comps = {}
    for r in out_rows:
        comps.setdefault(r["holdout_component"], []).append(r)
    reps = {}
    for c, rs in comps.items():
        per_pdb = {}
        for r in rs:
            per_pdb.setdefault(r["pdb"], [0, 0])
            per_pdb[r["pdb"]][0] += 1
            if r["location"] in ("COR", "RIM"):
                per_pdb[r["pdb"]][1] += 1
        reps[c] = max(per_pdb, key=lambda p: (per_pdb[p][1], per_pdb[p][0], p))
    dedup = [r for r in out_rows if reps[r["holdout_component"]] == r["pdb"]]

    def block(rows):
        out = {}
        for cls, names in (("COR", {"COR"}), ("RIM_SUR", {"RIM", "SUR"}),
                           ("RIM", {"RIM"}), ("SUR", {"SUR"})):
            sub = [r for r in rows if r["location"] in names]
            out[cls] = {k: rho(sub, f"predicted_{k}")
                        for k in ("assembly", "full", "single")}
        return out

    with open(os.path.join(ROOT, "results/skempi_soluble.tsv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()), delimiter="\t", extrasaction="ignore")
        w.writeheader(); w.writerows(out_rows)

    out = {"n_rows_all": len(out_rows), "n_rows_dedup": len(dedup),
           "n_components": len(comps), "cor_all": block(out_rows),
           "cor_dedup": block(dedup)}
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "mpnn":
        os.makedirs(sk.NPZDIR, exist_ok=True)
        sk.stage_mpnn()
    else:
        analyze()
