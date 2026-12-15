#!/usr/bin/env python3
"""Interface-isolated redesign: resample with non-interface positions fixed.

ProteinMPNN takes `--fixed_positions_jsonl`, mapping a structure name to a
space-separated list of positions to hold fixed. Everything outside the
interface compartments is fixed, so the only variable is what the model puts
at the subunit interface when it can or cannot see the partner chains.

Input : results/mpnn_manifest_representatives.tsv, interface classification
Output: data/mpnn_fixed/<pdb>_assembly<N>.json and ..._single.json
        results/sampled_seqs_iface/"""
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
FIXDIR = os.path.join(ROOT, "data/mpnn_fixed")
OUTDIR = os.path.join(ROOT, "results/sampled_seqs_iface")
MANIFEST = os.path.join(ROOT, "results/mpnn_manifest_representatives.tsv")
CLASSIF = os.path.join(ROOT, "results/interface_classification.tsv")
LOG = os.path.join(ROOT, "results/sampling_iface_log.tsv")

MODELS = {
    "proteinmpnn": (os.path.join(MPNN_DIR, "vanilla_model_weights"), "v_48_020"),
    "solublempnn": (os.environ.get("LIGANDMPNN_DIR", os.path.join(ROOT, "external/LigandMPNN/model_params")), "solublempnn_v_48_020"),
}
DESIGN_COMPARTMENTS = {"interface_core", "interface_rim"}

# The compartment table has ~860k rows. Re-reading it once per structure turned a
# ~3 h job into ~11 h, which is how this cache came to exist.
_COMP_CACHE = None


def compartments():
    global _COMP_CACHE
    if _COMP_CACHE is None:
        _COMP_CACHE = collections.defaultdict(dict)
        with open(CLASSIF) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                _COMP_CACHE[r["pdb"]][(r["auth_chain"], r["auth_seq"])] = r["compartment"]
    return _COMP_CACHE


def build_fixed_json(pdb, asm, exported_pdb, out_json, single_chain=None):
    """Write {name: {chain: [1-based indices within that chain]}} of FIXED positions.

    ProteinMPNN reads `--fixed_positions_jsonl` line by line and then indexes
    `fixed_position_dict[name][chain]` as a list of per-chain positions
    (protein_mpnn_utils.py: `fixed_position_mask[np.array(fixed_pos_list)-1] = 0`).
    A space-separated string, which is the format used by *other* jsonl options,
    would raise here, so the nesting and the numbering both have to be right.
    """
    order, seen = [], set()
    with open(exported_pdb) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            k = (line[21], line[22:27])
            if k in seen:
                continue
            seen.add(k)
            order.append((line[21], int(line[22:26])))

    chainmap = {}
    cm_path = exported_pdb.replace(".pdb", ".chainmap.tsv")
    if os.path.exists(cm_path):
        with open(cm_path) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                chainmap[r["exported_chain"]] = r["auth_chain"]

    comp = compartments()

    fixed = collections.defaultdict(list)
    idx = collections.Counter()
    total = n_fixed = 0
    for label_chain, resnum in order:
        if single_chain is not None and label_chain != single_chain:
            continue
        idx[label_chain] += 1
        total += 1
        auth = chainmap.get(label_chain, label_chain)
        cls = comp.get(pdb, {}).get((auth, str(resnum)))
        if cls not in DESIGN_COMPARTMENTS:
            fixed[label_chain].append(idx[label_chain])
            n_fixed += 1

    name = os.path.basename(exported_pdb).replace(".pdb", "")
    with open(out_json, "w") as fh:
        json.dump({name: dict(fixed)}, fh)
    return n_fixed, total


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "proteinmpnn"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    if model not in MODELS:
        sys.exit(f"unknown model {model}")
    weights, model_name = MODELS[model]
    os.makedirs(FIXDIR, exist_ok=True)
    os.makedirs(OUTDIR, exist_ok=True)

    rows = list(csv.DictReader(open(MANIFEST), delimiter="\t"))
    if limit:
        rows = rows[:limit]

    new = not os.path.exists(LOG)
    log = open(LOG, "a", newline="")
    lw = csv.writer(log, delimiter="\t")
    if new:
        lw.writerow(["model", "pdb", "assembly_id", "context", "n_fixed", "n_total", "seconds", "status"])

    done = 0
    for r in rows:
        pdb, asm = r["pdb"], r["assembly_id"]
        for ctx, pdbf in (("assembly", f"{pdb}_assembly{asm}.pdb"),
                          ("single", f"{pdb}_single.pdb")):
            src = os.path.join(INPUTS, pdbf)
            marker = os.path.join(OUTDIR, f"{model}_{pdb}_{ctx}.fa")
            if os.path.exists(marker) or not os.path.exists(src):
                continue
            # both contexts fix the SAME positions so they differ only by context
            json_path = os.path.join(FIXDIR, f"{pdb}_{ctx}.json")
            single_chain = None
            if ctx == "single":
                with open(src) as fh2:
                    for line in fh2:
                        if line.startswith("ATOM"):
                            single_chain = line[21]
                            break
            n_fixed, n_total = build_fixed_json(
                pdb, asm, src, json_path, single_chain=single_chain)

            t0 = time.time()
            proc = subprocess.run(
                [PY, ENTRY, "--pdb_path", src, "--out_folder", OUTDIR,
                 "--num_seq_per_target", "3", "--sampling_temp", "0.1",
                 "--batch_size", "1", "--model_name", model_name,
                 "--path_to_model_weights", weights, "--seed", "37",
                 "--fixed_positions_jsonl", json_path],
                capture_output=True, text=True)
            produced = os.path.join(OUTDIR, "seqs", pdbf.replace(".pdb", ".fa"))
            ok = proc.returncode == 0 and os.path.exists(produced)
            if ok:
                os.replace(produced, marker)
            lw.writerow([model, pdb, asm, ctx, n_fixed, n_total,
                         round(time.time() - t0, 1), "ok" if ok else "fail:" + (proc.stderr or "")[-80:]])
            log.flush()
            done += ok
            if done % 20 == 0 and done:
                print(f"  {done} done", flush=True)
    log.close()
    print(f"finished: {done}")


if __name__ == "__main__":
    main()
