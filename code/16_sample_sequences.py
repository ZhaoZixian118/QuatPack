#!/usr/bin/env python3
"""Sample design sequences for interface redesign.

Sampling (rather than argmax) produces coordinated multi-site designs that can
be introduced together in structure-based energy calculations. For every
representative assembly:
    <PDB>_assembly<N>.pdb -> 3 sequences, assembly context
    <PDB>_single.pdb      -> 3 sequences, single-chain context
for both ProteinMPNN and SolubleMPNN.

Sampling parameters are fixed for reproducibility:
    --sampling_temp 0.1
    --num_seq_per_target 3
    --seed 37

Output: results/sampled_seqs/<model>_<pdb>_<context>.fa"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MPNN_DIR = os.environ.get("PROTEINMPNN_DIR", os.path.join(ROOT, "external/ProteinMPNN"))
ENTRY = os.path.join(MPNN_DIR, "protein_mpnn_run.py")
PY = os.environ.get("QUATPACK_PYTHON", "python3")
INPUTS = os.path.join(ROOT, "data/raw/mpnn_inputs")
OUTDIR = os.path.join(ROOT, "results/sampled_seqs")
MANIFEST = os.path.join(ROOT, "results/mpnn_manifest_representatives.tsv")
LOG = os.path.join(ROOT, "results/sampling_log.tsv")

MODELS = {
    "proteinmpnn": (os.path.join(MPNN_DIR, "vanilla_model_weights"), "v_48_020"),
    "solublempnn": (os.environ.get("LIGANDMPNN_DIR", os.path.join(ROOT, "external/LigandMPNN/model_params")), "solublempnn_v_48_020"),
}


def run(pdb_path, out_folder, weights, model_name, nseq=3, temp=0.1):
    cmd = [PY, ENTRY,
           "--pdb_path", pdb_path,
           "--out_folder", out_folder,
           "--num_seq_per_target", str(nseq),
           "--sampling_temp", str(temp),
           "--batch_size", "1",
           "--model_name", model_name,
           "--path_to_model_weights", weights,
           "--seed", "37"]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0, time.time() - t0, (proc.stderr or "")[-200:]


def main():
    model_tag = sys.argv[1] if len(sys.argv) > 1 else "proteinmpnn"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    if model_tag not in MODELS:
        sys.exit(f"unknown model {model_tag}")
    weights, model_name = MODELS[model_tag]
    os.makedirs(OUTDIR, exist_ok=True)

    rows = list(csv.DictReader(open(MANIFEST), delimiter="\t"))
    if limit:
        rows = rows[:limit]

    new = not os.path.exists(LOG)
    log = open(LOG, "a", newline="")
    lw = csv.writer(log, delimiter="\t")
    if new:
        lw.writerow(["model", "pdb", "assembly_id", "context", "seconds", "status"])

    done = skip = fail = 0
    for r in rows:
        pdb, asm = r["pdb"], r["assembly_id"]
        for ctx, pdbf in (("assembly", f"{pdb}_assembly{asm}.pdb"),
                          ("single", f"{pdb}_single.pdb")):
            src = os.path.join(INPUTS, pdbf)
            marker = os.path.join(OUTDIR, f"{model_tag}_{pdb}_{ctx}.fa")
            if os.path.exists(marker):
                skip += 1
                continue
            if not os.path.exists(src):
                fail += 1
                continue
            ok, dt, note = run(src, OUTDIR, weights, model_name)
            if ok:
                # ProteinMPNN writes <out>/seqs/<name>.fa
                produced = os.path.join(OUTDIR, "seqs", pdbf.replace(".pdb", ".fa"))
                if os.path.exists(produced):
                    os.replace(produced, marker)
                else:
                    ok = False
            lw.writerow([model_tag, pdb, asm, ctx, round(dt, 1), "ok" if ok else "fail"])
            log.flush()
            done += 1 if ok else 0
            fail += 0 if ok else 1
            if (done + skip) % 20 == 0 and done:
                print(f"  {done} sampled, {skip} cached, {fail} failed", flush=True)
    log.close()
    print(f"finished: sampled={done} cached={skip} failed={fail}")


if __name__ == "__main__":
    main()
