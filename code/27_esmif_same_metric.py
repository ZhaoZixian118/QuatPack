#!/usr/bin/env python3
"""ESM-IF1 on the same per-position metric as ProteinMPNN.

The script masks every position in one pass, returning p(s_i | structure) for
all positions, and computes the same charged-to-hydrophobic log ratio used for
ProteinMPNN. Runs on CPU because the upstream scorer does not move tensors to
the model's device."""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re
import statistics
import sys

import numpy as np
import torch

torch.serialization.add_safe_globals([argparse.Namespace])

from esm.pretrained import load_model_and_alphabet_local  # noqa: E402
from esm.inverse_folding import multichain_util, util  # noqa: E402

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WEIGHTS = os.environ.get("ESMIF1_WEIGHTS", os.path.join(ROOT, "weights/esm_if1_gvp4_t16_142M_UR50.pt"))
INPUTS = os.path.join(ROOT, "data/raw/mpnn_inputs")
CLASSIF = os.path.join(ROOT, "results/interface_classification.tsv")
MANIFEST = os.path.join(ROOT, "results/mpnn_manifest_representatives.tsv")
OUT = os.path.join(ROOT, "results/esmif_same_metric.tsv")
OUT_JSON = os.path.join(ROOT, "results/esmif_same_metric.json")

AA = "ACDEFGHIKLMNPQRSTVWYX"
CHARGED = "DEKR"
HYDROPHOBIC = "AVLIMFW"


def polarity_from_dist(probs, alphabet):
    """probs is a vector over the model vocabulary; map letters by index lookup,
    because ESM's alphabet order differs from ProteinMPNN's."""
    idx_c = [alphabet.get_idx(a) for a in CHARGED]
    idx_h = [alphabet.get_idx(a) for a in HYDROPHOBIC]
    return float(np.log(probs[idx_c].sum()) - np.log(probs[idx_h].sum()))


def _unused_polarity_from_dist(probs):
    idx_c = [AA.index(a) for a in CHARGED]
    idx_h = [AA.index(a) for a in HYDROPHOBIC]
    return float(np.log(probs[idx_c].sum()) - np.log(probs[idx_h].sum()))


def chain_polarity(model, alphabet, coords, target_chain, target_len):
    """p(s_i | structure) at every position of the target chain, from one masked pass."""
    all_coords = multichain_util._concatenate_coords(coords, target_chain)
    # _concatenate_coords returns a numpy array; the model wants a batch tensor plus an
    # explicit padding mask, a confidence vector and token ids
    coords_t = torch.tensor(all_coords, dtype=torch.float32).unsqueeze(0)
    L = coords_t.shape[1]
    padding_mask = torch.zeros(1, L, dtype=torch.bool)
    confidence = torch.ones(1, L, dtype=torch.float32)
    tokens = torch.zeros(1, L, dtype=torch.long)   # all <mask>: p(s_i | structure)
    with torch.no_grad():
        out = model(coords_t, padding_mask, confidence, tokens)
    logprobs = out[0] if isinstance(out, (tuple, list)) else out
    # shape is (batch, vocabulary, total_length); take the target chain and move
    # the vocabulary to the last axis
    lp = logprobs[0][:, :target_len].T          # (target_len, vocab)
    probs = torch.exp(lp.float()).numpy()
    return [polarity_from_dist(probs[i], alphabet) for i in range(target_len)]


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    model, alphabet = load_model_and_alphabet_local(WEIGHTS)
    model.eval()
    print("ESM-IF1 loaded (CPU)", flush=True)

    comp = collections.defaultdict(dict)
    with open(CLASSIF) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            comp[r["pdb"]][(r["auth_chain"], r["auth_seq"])] = r["compartment"]

    rows = list(csv.DictReader(open(MANIFEST), delimiter="\t"))
    if limit:
        rows = rows[:limit]

    out_rows = []
    failed = 0
    for n, r in enumerate(rows, 1):
        pdb, asm = r["pdb"], r["assembly_id"]
        apdb = os.path.join(INPUTS, f"{pdb}_assembly{asm}.pdb")
        spdb = os.path.join(INPUTS, f"{pdb}_single.pdb")
        if not (os.path.exists(apdb) and os.path.exists(spdb)):
            failed += 1
            continue
        try:
            full = util.load_structure(apdb)
            chains = util.get_chains(full)
            ch = chains[0]
            coords_full, seqs_full = multichain_util.extract_coords_from_complex(full)
            n_res = coords_full[ch].shape[0]
            single = util.load_structure(spdb, chain=ch)
            coords_single, _ = multichain_util.extract_coords_from_complex(single)
            a = chain_polarity(model, alphabet, coords_full, ch, n_res)
            s = chain_polarity(model, alphabet, coords_single, ch, n_res)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL {pdb}: {str(exc)[:70]}", flush=True)
            continue

        cmap = {}
        cm_path = apdb.replace(".pdb", ".chainmap.tsv")
        if os.path.exists(cm_path):
            with open(cm_path) as fh:
                for x in csv.DictReader(fh, delimiter="\t"):
                    cmap[x["exported_chain"]] = x["auth_chain"]
        auth = cmap.get(ch, ch)
        # residue numbers in file order for this chain
        resnums, seen = [], set()
        for line in open(apdb):
            if line.startswith("ATOM") and line[21] == ch:
                k = line[22:27]
                if k not in seen:
                    seen.add(k)
                    resnums.append(int(line[22:26]))
        for i in range(min(len(a), len(s), len(resnums))):
            cls = comp.get(pdb, {}).get((auth, str(resnums[i])))
            if cls:
                out_rows.append({"pdb": pdb, "compartment": cls,
                                 "assembly": round(a[i], 4), "single": round(s[i], 4),
                                 "delta": round(a[i] - s[i], 4)})
        if n % 10 == 0:
            print(f"  {n}/{len(rows)} ({len(out_rows)} positions)", flush=True)

    with open(OUT, "w", newline="") as fh:
        if out_rows:
            w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()), delimiter="\t")
            w.writeheader(); w.writerows(out_rows)

    summary = {"residues": len(out_rows), "failed_structures": failed, "by_compartment": {}}
    for c in ("interface_core", "interface_rim", "interior", "surface"):
        vals = [x["delta"] for x in out_rows if x["compartment"] == c]
        if vals:
            summary["by_compartment"][c] = {"n": len(vals),
                                            "median_delta": round(statistics.median(vals), 4)}
    with open(OUT_JSON, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
