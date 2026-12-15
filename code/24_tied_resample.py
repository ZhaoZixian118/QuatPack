#!/usr/bin/env python3
"""Resample interface-isolated designs with symmetric positions tied.

A homo-oligomer is one protein, so every copy must carry the same substitution
at the same position. `--tied_positions_jsonl` enforces that symmetry across
subunits. The fixed-position mask, temperature, seed, and number of sequences
per condition are unchanged from interface-only sampling."""
from __future__ import annotations

import collections
import csv
import json
import os
import subprocess
import sys
import time

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MPNN_DIR = os.environ.get("PROTEINMPNN_DIR", os.path.join(ROOT, "external/ProteinMPNN"))
ENTRY = os.path.join(MPNN_DIR, "protein_mpnn_run.py")
PY = os.environ.get("QUATPACK_PYTHON", "python3")
INPUTS = os.path.join(ROOT, "data/raw/mpnn_inputs")
TIEDIR = os.path.join(ROOT, "data/mpnn_tied")
OUTDIR = os.path.join(ROOT, "results/sampled_seqs_tied")
MANIFEST = os.path.join(ROOT, "results/mpnn_manifest_representatives.tsv")
FIXDIR = os.path.join(ROOT, "data/mpnn_fixed")
LOG = os.path.join(ROOT, "results/tied_sampling_log.tsv")

MODELS = {
    "proteinmpnn": (os.path.join(MPNN_DIR, "vanilla_model_weights"), "v_48_020"),
    "solublempnn": (os.environ.get("LIGANDMPNN_DIR", os.path.join(ROOT, "external/LigandMPNN/model_params")), "solublempnn_v_48_020"),
}


def chain_lengths(pdb_path):
    """exported chain letter -> number of residues in that chain, in file order."""
    lens = collections.Counter()
    seen = set()
    for line in open(pdb_path):
        if not line.startswith("ATOM"):
            continue
        k = (line[21], line[22:27])
        if k in seen:
            continue
        seen.add(k)
        lens[line[21]] += 1
    return lens


def build_tied_json(pdb_path, out_json, single_chain=None):
    """Tie position k of every chain to position k of every other chain.

    Only positions present in all chains are tied; an incomplete copy cannot share a
    position that the others have.
    """
    lens = chain_lengths(pdb_path)
    letters = [single_chain] if single_chain else sorted(lens)
    if len(letters) < 2:
        with open(out_json, "w") as fh:
            json.dump({}, fh)
        return 0
    n = min(lens[L] for L in letters)
    # tied_featurize expects each tied group as a DICT mapping chain -> positions;
    # a list of (chain, position) pairs raises "unhashable type: list".
    # One dict per position ties that position across every copy.
    tied = [{L: [k] for L in letters} for k in range(1, n + 1)]
    name = os.path.basename(pdb_path).replace(".pdb", "")
    with open(out_json, "w") as fh:
        json.dump({name: tied}, fh)
    return len(tied)


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "proteinmpnn"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    if model not in MODELS:
        sys.exit(f"unknown model {model}")
    weights, model_name = MODELS[model]
    os.makedirs(TIEDIR, exist_ok=True)
    os.makedirs(OUTDIR, exist_ok=True)

    rows = list(csv.DictReader(open(MANIFEST), delimiter="\t"))
    if limit:
        rows = rows[:limit]

    new = not os.path.exists(LOG)
    log = open(LOG, "a", newline="")
    lw = csv.writer(log, delimiter="\t")
    if new:
        lw.writerow(["model", "pdb", "assembly_id", "context", "n_tied", "seconds", "status"])

    done = 0
    for r in rows:
        pdb, asm = r["pdb"], r["assembly_id"]
        for ctx, pdbf in (("assembly", f"{pdb}_assembly{asm}.pdb"),
                          ("single", f"{pdb}_single.pdb")):
            src = os.path.join(INPUTS, pdbf)
            marker = os.path.join(OUTDIR, f"{model}_{pdb}_{ctx}.fa")
            if os.path.exists(marker) or not os.path.exists(src):
                continue
            fixed_json = os.path.join(FIXDIR, f"{pdb}_{ctx}.json")
            tied_json = os.path.join(TIEDIR, f"{pdb}_{ctx}.json")
            single_chain = None
            if ctx == "single":
                for line in open(src):
                    if line.startswith("ATOM"):
                        single_chain = line[21]
                        break
            n_tied = build_tied_json(src, tied_json, single_chain=single_chain)

            t0 = time.time()
            cmd = [PY, ENTRY, "--pdb_path", src, "--out_folder", OUTDIR,
                   "--num_seq_per_target", "3", "--sampling_temp", "0.1",
                   "--batch_size", "1", "--model_name", model_name,
                   "--path_to_model_weights", weights, "--seed", "37",
                   "--fixed_positions_jsonl", fixed_json]
            # a single-chain input has nothing to tie; passing an empty dict makes
            # tied_featurize fail, so the flag is only added when ties exist
            if n_tied > 0:
                cmd += ["--tied_positions_jsonl", tied_json]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            produced = os.path.join(OUTDIR, "seqs", pdbf.replace(".pdb", ".fa"))
            ok = proc.returncode == 0 and os.path.exists(produced)
            if ok:
                os.replace(produced, marker)
            lw.writerow([model, pdb, asm, ctx, n_tied, round(time.time() - t0, 1),
                         "ok" if ok else "fail:" + (proc.stderr or "")[-90:]])
            log.flush()
            done += ok
            if done % 20 == 0 and done:
                print(f"  {done} sampled", flush=True)
    log.close()
    print(f"finished: {done}")


if __name__ == "__main__":
    main()
