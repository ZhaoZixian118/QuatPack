#!/usr/bin/env python3
"""ESM-IF1 on the same per-position metric, teacher-forced.

The ESM-IF1 decoder is a unidirectional autoregressive model trained with span
masking of the 3D coordinates; an all-mask decoder input lies outside the
training distribution. This script supplies the wild-type sequence as decoder
input (teacher forcing), places the target chain first in the coordinate
concatenation, and reads the per-position distribution over the 20 standard
amino acids from the logits. The charged-to-hydrophobic ratio is computed as
for ProteinMPNN. Runs on CPU."""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import statistics
import sys

import numpy as np
import torch

torch.serialization.add_safe_globals([argparse.Namespace])

from esm.pretrained import load_model_and_alphabet_local  # noqa: E402
from esm.inverse_folding import multichain_util, util  # noqa: E402
from esm.inverse_folding.util import CoordBatchConverter  # noqa: E402

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WEIGHTS = os.environ.get("ESMIF1_WEIGHTS", os.path.join(ROOT, "weights/esm_if1_gvp4_t16_142M_UR50.pt"))
INPUTS = os.path.join(ROOT, "data/raw/mpnn_inputs")
CLASSIF = os.path.join(ROOT, "results/interface_classification.tsv")
MANIFEST = os.environ.get("MANIFEST", os.path.join(ROOT, "results/mpnn_manifest_representatives.tsv"))
OUT = os.environ.get("ESMIF_OUT", os.path.join(ROOT, "results/esmif_teacher_forcing.tsv"))
OUT_JSON = os.environ.get("ESMIF_JSON", os.path.join(ROOT, "results/esmif_teacher_forcing.json"))

AA = "ACDEFGHIKLMNPQRSTVWY"
CHARGED = "DEKR"
HYDROPHOBIC = "AVLIMFW"


def polarity_from_logprobs(lp):
    """lp is a length-20 vector of log-probabilities over AA order."""
    ci = [AA.index(a) for a in CHARGED]
    hi = [AA.index(a) for a in HYDROPHOBIC]
    return float(np.logaddexp.reduce(lp[ci]) - np.logaddexp.reduce(lp[hi]))


def per_position_polarity(model, alphabet, all_coords, seq):
    """p(s_i | structure, wild-type prefix) at every position of the target chain."""
    bc = CoordBatchConverter(alphabet)
    coords_t, confidence, strs, tokens, padding_mask = bc([(all_coords, None, seq)])
    prev = tokens[:, :-1]
    with torch.no_grad():
        logits, _ = model.forward(coords_t, padding_mask, confidence, prev)
    L = len(seq)
    aa_idx = torch.tensor([alphabet.get_idx(a) for a in AA], dtype=torch.long)
    # the model returns (batch, vocabulary, length); move the vocabulary last
    lp = torch.log_softmax(logits[0][:, :L].T[:, aa_idx], dim=-1).numpy()
    return [polarity_from_logprobs(lp[i]) for i in range(L)]


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    model, alphabet = load_model_and_alphabet_local(WEIGHTS)
    model.eval()
    print("ESM-IF1 loaded (CPU, teacher forcing)", flush=True)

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
            seq = seqs_full[ch]
            n_res = coords_full[ch].shape[0]
            single = util.load_structure(spdb, chain=ch)
            coords_single, _ = multichain_util.extract_coords_from_complex(single)
            a = per_position_polarity(model, alphabet,
                                      multichain_util._concatenate_coords(coords_full, ch), seq)
            s = per_position_polarity(model, alphabet,
                                      multichain_util._concatenate_coords(coords_single, ch), seq)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL {pdb}: {str(exc)[:90]}", flush=True)
            continue

        cmap = {}
        cm_path = apdb.replace(".pdb", ".chainmap.tsv")
        if os.path.exists(cm_path):
            with open(cm_path) as fh:
                for x in csv.DictReader(fh, delimiter="\t"):
                    cmap[x["exported_chain"]] = x["auth_chain"]
        auth = cmap.get(ch, ch)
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
        if n % 5 == 0:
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
