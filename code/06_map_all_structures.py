#!/usr/bin/env python3
"""Map each enzyme's mutations onto all of its homo-oligomeric structures.

Reports how many interface-core mutations are recovered beyond the single
primary structure. A substitution is counted once per enzyme; loose = core in
at least one covering structure, strict = core in every covering structure.
Residue identity is checked against the UniProt sequence at each mapped site.

Output: results/multistructure_compartment.tsv, results/g1_multistructure.json"""
from __future__ import annotations

import collections
import csv
import gzip
import json
import os

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FP = os.environ.get("FIREPROTDB_DIR", os.path.join(ROOT, "data/raw/fireprotdb_dump_2025_09_22/extracted"))
SIFTS = os.environ.get("SIFTS_PATH", os.path.join(ROOT, "data/raw/sifts/pdb_chain_uniprot.tsv.gz"))
CLASSIF = os.path.join(ROOT, "results/interface_classification.tsv")
LINK = os.path.join(ROOT, "results/enzyme_homo_link.tsv")
PRIMARY = os.path.join(ROOT, "results/protein_primary_structure.tsv")
OUT = os.path.join(ROOT, "results/multistructure_compartment.tsv")
OUT_JSON = os.path.join(ROOT, "results/g1_multistructure.json")


def ai(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def main():
    primary = {int(r["protein_id"]): r for r in csv.DictReader(open(PRIMARY), delimiter="\t")}
    links = collections.defaultdict(list)
    for r in csv.DictReader(open(LINK), delimiter="\t"):
        links[int(r["protein_id"])].append(r)
    print(f"proteins: {len(primary)}   structures: {sum(len(v) for v in links.values())}", flush=True)

    # classification: (pdb, asm, chain, auth_seq) -> compartment
    comp = {}
    for r in csv.DictReader(open(CLASSIF), delimiter="\t"):
        comp[(r["pdb"], r["assembly_id"], r["auth_chain"], r["auth_seq"])] = r
    print(f"  classified residues: {len(comp):,}", flush=True)

    pdbs = {r["pdb"] for v in links.values() for r in v}
    unis = {r["uniprot"] for v in links.values() for r in v}
    sifts = collections.defaultdict(list)
    with gzip.open(SIFTS, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            pdb = p[0].upper()
            if pdb not in pdbs or p[2] not in unis:
                continue
            sifts[(pdb, p[2])].append({
                "chain": p[1].upper(), "res_beg": ai(p[3]), "pdb_beg": ai(p[5]),
                "sp_beg": ai(p[7]), "sp_end": ai(p[8]),
            })
    print(f"  SIFTS rows for these entries: {sum(len(v) for v in sifts.values()):,}", flush=True)

    # UniProt sequences
    up = {}
    name, buf = None, []
    for line in open(os.path.join(ROOT, "data/raw/uniprot/canonical.fasta")):
        if line.startswith(">"):
            if name:
                up[name] = "".join(buf)
            name = line[1:].split("|")[1]; buf = []
        else:
            buf.append(line.strip())
    if name:
        up[name] = "".join(buf)

    # in-scope proteins and their canonical sequences
    prot_seq = collections.defaultdict(set)
    for r in csv.DictReader(open(os.path.join(FP, "protein_sequence.tsv")), delimiter="\t"):
        pid = ai(r["protein_id"])
        if pid in primary:
            prot_seq[pid].add(ai(r["sequence_id"]))
    seq_owner = {s: p for p, ss in prot_seq.items() for s in ss}

    # sequences (only the ones actually carrying mutations get loaded, but scanning
    # the file is one pass either way)
    needed = {s for ss in prot_seq.values() for s in ss}
    seqs = {}
    with open(os.path.join(FP, "sequence.tsv")) as fh:
        r = csv.reader(fh, delimiter="\t"); next(r, None)
        for row in r:
            if len(row) >= 2 and ai(row[0]) in needed:
                seqs[ai(row[0])] = row[1]

    mut_src = {}
    for r in csv.DictReader(open(os.path.join(FP, "mutant.tsv")), delimiter="\t"):
        mut_src[ai(r["id"])] = ai(r["source_id"])
    per_mut = collections.Counter()
    subs = []
    for r in csv.DictReader(open(os.path.join(FP, "substitution.tsv")), delimiter="\t"):
        mid = ai(r["mutant_id"]); per_mut[mid] += 1
        subs.append((mid, ai(r["position"]), r["source_aa"], r["target_aa"]))
    print(f"  substitutions: {len(subs):,}", flush=True)

    # group candidate mutations by protein (offset is 0: all mutations sit on the
    # UniProt-identical sequence, consistent with 05)
    by_protein = collections.defaultdict(set)
    for mid, pos, src, tgt in subs:
        if per_mut[mid] != 1:
            continue
        pid = seq_owner.get(mut_src.get(mid))
        if pid is None:
            continue
        fpseq = seqs.get(mut_src[mid])
        if fpseq is None or not (1 <= pos <= len(fpseq)) or fpseq[pos - 1] != src:
            continue
        by_protein[pid].add((pos, tgt))

    rows = []
    per_enzyme = {}
    for pid, muts in by_protein.items():
        acc = primary[pid]["uniprot"]
        upseq = up.get(acc, "")
        verdict = collections.defaultdict(list)   # (pos, tgt) -> list of compartments
        for ln in links[pid]:
            pdb, asm = ln["pdb"], ln["assembly_id"]
            for r in sifts.get((pdb, acc), []):
                if r["sp_beg"] is None or r["sp_end"] is None:
                    continue
                for pos, tgt in muts:
                    if not (r["sp_beg"] <= pos <= r["sp_end"]):
                        continue
                    if not (1 <= pos <= len(upseq)):
                        continue
                    up_aa = upseq[pos - 1]
                    for beg in (r["pdb_beg"], r["res_beg"]):
                        if beg is None:
                            continue
                        au = str(beg + (pos - r["sp_beg"]))
                        key = (pdb, asm, r["chain"], au)
                        row = comp.get(key)
                        # evidence check: the residue must be the UniProt amino acid
                        if row is not None and row["res1"] == up_aa:
                            verdict[(pos, tgt)].append((pdb, row["compartment"]))
                            break

        core_loose, core_strict, covered = set(), set(), set()
        for (pos, tgt), obs in verdict.items():
            labels = [c for _, c in obs]
            covered.add((pos, tgt))
            if any(c == "interface_core" for c in labels):
                core_loose.add((pos, tgt))
            uniq_pdbs = {p for p, _ in obs}
            n_struct = len({p for p, _ in obs})
            n_core = sum(1 for c in labels if c == "interface_core")
            if n_struct > 0 and n_core == len(labels) and len(labels) == len(obs):
                core_strict.add((pos, tgt))
            per_enzyme.setdefault(pid, {})
        per_enzyme[pid] = {
            "uniprot": acc,
            "n_structures": len(links[pid]),
            "mutations_total": len(muts),
            "mutations_covered_any_structure": len(covered),
            "interface_core_loose": len(core_loose),
            "interface_core_strict": len(core_strict),
        }
        for (pos, tgt) in covered:
            rows.append({
                "protein_id": pid, "uniprot": acc, "uniprot_pos": pos, "target_aa": tgt,
                "n_structures_covering": len({p for p, _ in verdict[(pos, tgt)]}),
                "n_structures_interface_core": sum(1 for _, c in verdict[(pos, tgt)] if c == "interface_core"),
                "core_loose": int((pos, tgt) in core_loose),
                "core_strict": int((pos, tgt) in core_strict),
            })

    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(rows)

    def tally(key):
        vals = [v[key] for v in per_enzyme.values()]
        return {f">= {t}": sum(1 for v in vals if v >= t) for t in (1, 3, 5, 10)}

    summary = {
        "proteins_with_mutations": len(by_protein),
        "enzymes_by_threshold": {
            "covered_any_structure": tally("mutations_covered_any_structure"),
            "interface_core_loose": tally("interface_core_loose"),
            "interface_core_strict": tally("interface_core_strict"),
        },
        "totals": {
            "interface_core_loose": sum(v["interface_core_loose"] for v in per_enzyme.values()),
            "interface_core_strict": sum(v["interface_core_strict"] for v in per_enzyme.values()),
            "mutations_covered": sum(v["mutations_covered_any_structure"] for v in per_enzyme.values()),
        },
        "top_enzymes": sorted(
            [{"protein_id": k, **v} for k, v in per_enzyme.items()],
            key=lambda d: -d["interface_core_loose"])[:15],
    }
    with open(OUT_JSON, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({k: summary[k] for k in ("proteins_with_mutations", "enzymes_by_threshold", "totals")}, indent=1))


if __name__ == "__main__":
    main()
