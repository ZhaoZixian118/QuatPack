#!/usr/bin/env python3
"""Select one primary structure per enzyme and log excluded candidates.

Resolution classes: A (<=2.50 A), B (2.50-3.50 A), C (>3.50 A or unknown).
Within the best class, prefer greater mutation-position coverage and then
ascending PDB ID. Coverage is computed from SIFTS UniProt ranges.

Input : results/interface_entry_summary.tsv, results/enzyme_homo_link.tsv
Output: results/protein_primary_structure.tsv
        results/structure_selection_log.tsv"""
from __future__ import annotations

import collections
import csv
import gzip
import json
import os
import time
import urllib.request

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FP = os.environ.get("FIREPROTDB_DIR", os.path.join(ROOT, "data/raw/fireprotdb_dump_2025_09_22/extracted"))
SIFTS = os.environ.get("SIFTS_PATH", os.path.join(ROOT, "data/raw/sifts/pdb_chain_uniprot.tsv.gz"))
LINK = os.path.join(ROOT, "results/enzyme_homo_link.tsv")
SUM = os.path.join(ROOT, "results/interface_entry_summary.tsv")
CACHE = os.path.join(ROOT, "data/cache/rcsb_gql")
OUT_PRIMARY = os.path.join(ROOT, "results/protein_primary_structure.tsv")
OUT_LOG = os.path.join(ROOT, "results/structure_selection_log.tsv")
GQL = "https://data.rcsb.org/graphql"

RES_A, RES_B = 2.50, 3.50


def ai(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def mutation_positions_by_protein():
    """protein_id -> Counter of mutated sequence positions (single substitutions)."""
    mut_src = {}
    with open(os.path.join(FP, "mutant.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            mut_src[ai(r["id"])] = ai(r["source_id"])
    prot_seq = collections.defaultdict(set)
    with open(os.path.join(FP, "protein_sequence.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            prot_seq[ai(r["protein_id"])].add(ai(r["sequence_id"]))
    seq_prot = {s: p for p, ss in prot_seq.items() for s in ss}

    per_mut = collections.Counter()
    with open(os.path.join(FP, "substitution.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            per_mut[ai(r["mutant_id"])] += 1

    pos = collections.defaultdict(set)
    with open(os.path.join(FP, "substitution.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            mid = ai(r["mutant_id"])
            if per_mut.get(mid, 0) != 1:
                continue  # single substitutions only
            sid = mut_src.get(mid)
            p = seq_prot.get(sid) if sid is not None else None
            if p is not None:
                pos[p].add(ai(r["position"]))
    return pos, prot_seq


def fetch_resolution(pdbs):
    os.makedirs(CACHE, exist_ok=True)
    Q = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        rcsb_entry_info { resolution_combined experimental_method }
      }
    }
    """
    out = {}
    B = 100
    for i in range(0, len(pdbs), B):
        chunk = pdbs[i:i + B]
        cpath = os.path.join(CACHE, f"res_{i:04d}.json")
        if os.path.exists(cpath):
            with open(cpath) as fh:
                payload = json.load(fh)
        else:
            body = json.dumps({"query": Q, "variables": {"ids": chunk}}).encode()
            req = urllib.request.Request(GQL, data=body,
                                         headers={"Content-Type": "application/json"})
            payload = json.load(urllib.request.urlopen(req, timeout=90))
            with open(cpath, "w") as fh:
                json.dump(payload, fh)
            time.sleep(0.2)
        for e in (payload.get("data") or {}).get("entries") or []:
            if not e:
                continue
            ei = e.get("rcsb_entry_info") or {}
            res = ei.get("resolution_combined")
            val = res[0] if isinstance(res, list) and res else res
            out[e["rcsb_id"].upper()] = {
                "resolution": val,
                "method": ei.get("experimental_method"),
            }
    return out


def load_sifts_for(pdbs, uniprots):
    """(pdb, uniprot) -> list of chain ranges."""
    m = collections.defaultdict(list)
    with gzip.open(SIFTS, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            pdb, uni = p[0].upper(), p[2]
            if pdb in pdbs and uni in uniprots:
                m[(pdb, uni)].append({
                    "chain": p[1].upper(),
                    "res_beg": ai(p[3]), "res_end": ai(p[4]),
                    "pdb_beg": ai(p[5]), "pdb_end": ai(p[6]),
                    "sp_beg": ai(p[7]), "sp_end": ai(p[8]),
                })
    return m


def coverage(mut_positions, ranges):
    """How many mutated UniProt positions fall inside the resolved ranges."""
    covered = 0
    for mp in mut_positions:
        for r in ranges:
            if r["sp_beg"] is not None and r["sp_end"] is not None:
                if r["sp_beg"] <= mp <= r["sp_end"]:
                    covered += 1
                    break
    return covered


def main():
    with open(LINK) as fh:
        links = list(csv.DictReader(fh, delimiter="\t"))
    with open(SUM) as fh:
        summaries = {(r["pdb"], r["assembly_id"]): r for r in csv.DictReader(fh, delimiter="\t")}

    pos, prot_seq = mutation_positions_by_protein()
    pdbs = sorted({r["pdb"] for r in links})
    print(f"entries: {len(pdbs)}", flush=True)

    res = fetch_resolution(pdbs)
    uniprots = {r["uniprot"] for r in links}
    sifts = load_sifts_for(set(pdbs), uniprots)

    by_protein = collections.defaultdict(list)
    for r in links:
        by_protein[r["protein_id"]].append(r)

    prim_rows, log_rows = [], []
    for pid, cands in sorted(by_protein.items()):
        # the mutated UniProt positions: sequence position -> we need UniProt numbering.
        # FireProtDB position is sequence-based; Stage D verifies the offset. For structure
        # ranking we use the raw set and require the SIFTS range to contain it; the final
        # count is re-derived after the offset check.
        muts = sorted(pos.get(int(pid), set()))
        scored = []
        for r in cands:
            pdb, asm = r["pdb"], r["assembly_id"]
            info = res.get(pdb, {})
            resolution = info.get("resolution")
            if resolution in (None, "?", "."):
                cls = "C"
                resval = None
            else:
                resval = float(resolution)
                cls = "A" if resval <= RES_A else ("B" if resval <= RES_B else "C")
            rng = sifts.get((pdb, r["uniprot"]), [])
            cov = coverage(muts, rng)
            s = summaries.get((pdb, asm))
            scored.append({
                "protein_id": pid, "uniprot": r["uniprot"], "pdb": pdb, "assembly_id": asm,
                "resolution": resval, "res_class": cls, "method": info.get("method"),
                "positions_covered": cov, "n_positions": len(muts),
                "assembly_details": r["assembly_details"],
                "n_copies": s["n_copies"] if s else "",
                "n_interface_core": s["n_interface_core"] if s else "",
                "interface_area_per_copy_A2": s["interface_area_per_copy_A2"] if s else "",
            })
        scored.sort(key=lambda x: (x["res_class"], -x["positions_covered"], x["pdb"]))
        primary = scored[0]
        prim_rows.append({
            "protein_id": pid, "uniprot": primary["uniprot"],
            "pdb": primary["pdb"], "assembly_id": primary["assembly_id"],
            "resolution": primary["resolution"], "res_class": primary["res_class"],
            "positions_covered": primary["positions_covered"],
            "n_positions": primary["n_positions"],
            "n_candidates": len(scored),
            "n_copies": primary["n_copies"],
            "n_interface_core": primary["n_interface_core"],
            "interface_area_per_copy_A2": primary["interface_area_per_copy_A2"],
            "assembly_details": primary["assembly_details"],
        })
        for s in scored:
            if s is primary:
                verdict, reason = "primary", "best resolution class; tie-break by coverage then PDB ID"
            elif s["res_class"] == "C":
                verdict, reason = "excluded", "resolution >3.5 A or missing (sensitivity only)"
            elif s["res_class"] == "B" and primary["res_class"] == "A":
                verdict, reason = "excluded", "class B while a class A structure exists"
            else:
                verdict, reason = "sensitivity", "eligible class but lower coverage / later PDB ID"
            log_rows.append({**s, "verdict": verdict, "reason": reason})

    with open(OUT_PRIMARY, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prim_rows[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(prim_rows)
    with open(OUT_LOG, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log_rows[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(log_rows)

    cls = collections.Counter(r["res_class"] for r in prim_rows)
    print(f"proteins: {len(prim_rows)}  resolution class of primary: {dict(cls)}")
    print(f"wrote {OUT_PRIMARY}\nwrote {OUT_LOG}")


if __name__ == "__main__":
    main()
