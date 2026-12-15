#!/usr/bin/env python3
"""Cross-architecture check with ESM-IF1.

ESM-IF1 uses a different architecture (GVP-GNN encoder + autoregressive decoder)
trained on monomers, which tests whether the interface response is a property
of inverse folding rather than of one GNN. For each enzyme and chain:
    ll_complex   mean log-likelihood of the native chain given the whole assembly
    ll_single    the same given that chain alone
    delta        ll_complex - ll_single

The per-enzyme delta is correlated with the ProteinMPNN polarity shift. Runs on
CPU because the upstream scorer does not move tensors to the model's device.

Input : results/mpnn_manifest_representatives.tsv, data/raw/mpnn_inputs/
Output: results/esmif_crossarch.tsv"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time

import torch

torch.serialization.add_safe_globals([argparse.Namespace])

from esm.pretrained import load_model_and_alphabet_local  # noqa: E402
from esm.inverse_folding import multichain_util, util  # noqa: E402

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WEIGHTS = os.environ.get("ESMIF1_WEIGHTS", os.path.join(ROOT, "weights/esm_if1_gvp4_t16_142M_UR50.pt"))
INPUTS = os.path.join(ROOT, "data/raw/mpnn_inputs")
MANIFEST = os.path.join(ROOT, "results/mpnn_manifest_representatives.tsv")
OUT = os.path.join(ROOT, "results/esmif_crossarch.tsv")


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    model, alphabet = load_model_and_alphabet_local(WEIGHTS)
    model.eval()
    print(f"ESM-IF1 loaded ({sum(p.numel() for p in model.parameters()) / 1e6:.0f} M params, CPU)",
          flush=True)

    rows = list(csv.DictReader(open(MANIFEST), delimiter="\t"))
    if limit:
        rows = rows[:limit]

    fields = ["pdb", "assembly_id", "chain", "n_residues",
              "ll_complex", "ll_single", "delta"]
    out = open(OUT, "w", newline="")
    w = csv.DictWriter(out, fieldnames=fields, delimiter="\t")
    w.writeheader()

    done = failed = 0
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        pdb, asm = r["pdb"], r["assembly_id"]
        path = os.path.join(INPUTS, f"{pdb}_assembly{asm}.pdb")
        if not os.path.exists(path):
            failed += 1
            continue
        try:
            full = util.load_structure(path)
            chains = util.get_chains(full)
            if len(chains) < 2:
                failed += 1
                continue
            coords_full, seqs_full = multichain_util.extract_coords_from_complex(full)
            ch = chains[0]
            seq = seqs_full[ch]
            single = full[full.chain_id == ch]
            coords_single, _ = multichain_util.extract_coords_from_complex(single)
            with torch.no_grad():
                a = multichain_util.score_sequence_in_complex(model, alphabet, coords_full, ch, seq)
                b = multichain_util.score_sequence_in_complex(model, alphabet, coords_single, ch, seq)
            w.writerow({"pdb": pdb, "assembly_id": asm, "chain": ch,
                        "n_residues": len(seq),
                        "ll_complex": round(a[1], 5), "ll_single": round(b[1], 5),
                        "delta": round(a[1] - b[1], 5)})
            out.flush()
            done += 1
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL {pdb}: {str(exc)[:90]}", flush=True)
        if i % 10 == 0:
            el = time.time() - t0
            print(f"  {i}/{len(rows)}  done={done} fail={failed}  {el / i:.1f}s/structure",
                  flush=True)
    out.close()
    print(f"finished: done={done} failed={failed} -> {OUT}")


if __name__ == "__main__":
    main()
