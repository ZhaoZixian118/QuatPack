#!/usr/bin/env python3
"""Export biological assemblies and single chains as model-ready PDBs.

For each assembly two files are written: the complete assembly (all protein
chains) and one isolated chain (single-chain input). Chain letters and residue
numbering are preserved so the only difference between inputs is the presence
or absence of partner chains.

Usage: python code/07_export_for_mpnn.py [max_entries]"""
from __future__ import annotations

import collections
import csv
import importlib.util
import os
import sys

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("dr", os.path.join(ROOT, "code/03_interface_dRASA.py"))
dr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dr)

OUTDIR = os.path.join(ROOT, "data/raw/mpnn_inputs")
CATALOG = os.path.join(ROOT, "results/entry_assembly_catalog.tsv")
LINK = os.path.join(ROOT, "results/enzyme_homo_link.tsv")

CHARS = dr.CHARS


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    os.makedirs(OUTDIR, exist_ok=True)
    with open(CATALOG) as fh:
        catalog = list(csv.DictReader(fh, delimiter="\t"))
    with open(LINK) as fh:
        pdb_uni = {r["pdb"]: r["uniprot"] for r in csv.DictReader(fh, delimiter="\t")}
    if limit:
        catalog = catalog[:limit]

    rows = []
    for i, c in enumerate(catalog, 1):
        pdb, asm = c["pdb"], c["assembly_id"]
        src = os.path.join(ROOT, f"data/raw/assemblies/{pdb}-assembly{asm}.cif.gz")
        if not os.path.exists(src):
            rows.append((pdb, asm, "missing", 0, 0, ""))
            continue
        atoms = dr.read_atom_table(src)
        ents = collections.Counter(a["entity"] for a in atoms)
        target = next(iter(ents))
        sel = [a for a in atoms if a["entity"] == target]
        labels = sorted({a["label_asym"] for a in sel})
        names = {la: CHARS[k] for k, la in enumerate(labels)}

        full = os.path.join(OUTDIR, f"{pdb}_assembly{asm}.pdb")
        dr.write_pdb(sel, names, full)
        # The exported letters (A, B, C ...) are label_asym_id renamed, but the
        # compartment table is keyed by auth_asym_id (which for symmetric copies
        # looks like "A", "A-2", "A-3"). Write the translation or every join
        # beyond the first chain silently fails.
        auth_for = {}
        for a in sel:
            auth_for.setdefault(a["label_asym"], a["auth_asym"])
        with open(full.replace(".pdb", ".chainmap.tsv"), "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["exported_chain", "label_asym", "auth_chain"])
            for la in labels:
                w.writerow([names[la], la, auth_for.get(la, "")])
        first = labels[0]
        single = os.path.join(OUTDIR, f"{pdb}_single.pdb")
        # keep the same chain letter so the two files differ only by partner chains
        dr.write_pdb([a for a in sel if a["label_asym"] == first],
                     {first: names[first]}, single)
        rows.append((pdb, asm, "ok", len(sel), len(labels), names[first]))
        if i % 100 == 0:
            print(f"  {i}/{len(catalog)}", flush=True)

    man = os.path.join(ROOT, "results/mpnn_input_manifest.tsv")
    with open(man, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["pdb", "assembly_id", "status", "n_atoms_assembly", "n_chains", "single_chain_letter"])
        w.writerows(rows)
    ok = sum(1 for r in rows if r[2] == "ok")
    print(f"exported {ok}/{len(rows)} -> {OUTDIR}")
    print(f"manifest -> {man}")


if __name__ == "__main__":
    main()
