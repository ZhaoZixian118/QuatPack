#!/usr/bin/env python3
"""Build the homo-oligomeric enzyme entry index with biological-assembly IDs.

Reads FireProtDB 2.0 single-mutation tables and SIFTS mappings, keeps all
homooligomeric PDB entries per enzyme, and records which biological assembly
satisfies the one-protein-entity, >=2-copy criterion and whether that assembly
is author- or software-defined. The full assembly map is retained for
downstream download and interface classification."""
from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import json
import os
import sys
import time
import urllib.request

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOPIC = ROOT
FP = os.environ.get("FIREPROTDB_DIR", os.path.join(ROOT, "data/raw/fireprotdb_dump_2025_09_22/extracted"))
SIFTS = os.environ.get("SIFTS_PATH", os.path.join(ROOT, "data/raw/sifts/pdb_chain_uniprot.tsv.gz"))
CACHE = os.path.join(TOPIC, "data/cache/rcsb_gql")
RESULTS = os.path.join(TOPIC, "results")
LOGS = os.path.join(TOPIC, "logs")
GQL = "https://data.rcsb.org/graphql"


def rows(name):
    with open(os.path.join(FP, name + ".tsv"), encoding="utf-8") as fh:
        yield from csv.DictReader(fh, delimiter="\t")


def ai(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- enzyme set
def build_enzyme_set():
    mut_src = {ai(r["id"]): ai(r["source_id"]) for r in rows("mutant")}
    per_mut = collections.Counter()
    for r in rows("substitution"):
        per_mut[ai(r["mutant_id"])] += 1
    single = collections.Counter()
    for mid, n in per_mut.items():
        if n == 1:
            sid = mut_src.get(mid)
            if sid is not None:
                single[sid] += 1
    del per_mut

    prot_seq = collections.defaultdict(set)
    for r in rows("protein_sequence"):
        prot_seq[ai(r["protein_id"])].add(ai(r["sequence_id"]))
    seq_prot = {s: p for p, ss in prot_seq.items() for s in ss}
    del prot_seq

    pec, puni = collections.defaultdict(set), collections.defaultdict(set)
    for r in rows("protein_reference"):
        pid = ai(r["protein_id"])
        if r["type"] == "EC_NUMBER":
            pec[pid].add(r["accession"])
        elif r["type"] == "UNIPROTKB":
            puni[pid].add(r["accession"])

    pcount = collections.Counter()
    for sid, n in single.items():
        p = seq_prot.get(sid)
        if p is not None:
            pcount[p] += n
    enzymes = {p: {"uniprot": sorted(puni[p]), "ec": sorted(pec[p]), "mutations": pcount[p]}
               for p in pcount if pec.get(p) and pcount[p] >= 10 and puni.get(p)}
    return enzymes, pcount


# ---------------------------------------------------------------- SIFTS
def load_sifts(uniprot_set):
    """SP_PRIMARY -> list of (pdb, chain, res_beg, res_end, pdb_beg, pdb_end, sp_beg, sp_end)"""
    m = collections.defaultdict(list)
    with gzip.open(SIFTS, "rt") as fh:
        header = None
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if header is None:
                header = parts
                continue
            if len(parts) < 9:
                continue
            pdb, chain, sp = parts[0].upper(), parts[1], parts[2]
            if sp in uniprot_set:
                m[sp].append({
                    "pdb": pdb, "chain": chain,
                    "res_beg": ai(parts[3]), "res_end": ai(parts[4]),
                    "pdb_beg": ai(parts[5]), "pdb_end": ai(parts[6]),
                    "sp_beg": ai(parts[7]), "sp_end": ai(parts[8]),
                })
    return m


# ---------------------------------------------------------------- GraphQL
QUERY = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_entry_info { polymer_entity_count_protein deposited_polymer_entity_instance_count }
    assemblies {
      rcsb_id
      rcsb_assembly_info { polymer_entity_count_protein polymer_entity_instance_count_protein }
      pdbx_struct_assembly { details method_details oligomeric_details oligomeric_count }
    }
  }
}
"""


def gql_batch(ids, batch_no, retries=3):
    """Query one batch, with an on-disk cache so a re-run is free."""
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.sha256(("\n".join(ids)).encode()).hexdigest()[:16]
    cpath = os.path.join(CACHE, f"batch_{batch_no:03d}_{key}.json")
    if os.path.exists(cpath):
        with open(cpath) as fh:
            return json.load(fh)
    body = json.dumps({"query": QUERY, "variables": {"ids": ids}}).encode()
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                GQL, data=body,
                headers={"Content-Type": "application/json",
                         "User-Agent": "quatpack/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                payload = json.load(resp)
            if payload.get("errors"):
                raise RuntimeError(str(payload["errors"])[:200])
            with open(cpath, "w") as fh:
                json.dump(payload, fh)
            return payload
        except Exception as exc:  # noqa: BLE001 - network, retry everything
            last = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"batch {batch_no} failed after {retries} tries: {last}")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)

    print("[1/5] rebuilding enzyme set from FireProtDB ...", flush=True)
    enzymes, pcount = build_enzyme_set()
    uni = set()
    for e in enzymes.values():
        uni |= set(e["uniprot"])
    print(f"      enzymes with EC + >=10 single mutations: {len(enzymes)}")
    print(f"      distinct UniProt accessions: {len(uni)}", flush=True)

    print("[2/5] SIFTS -> candidate PDB entries ...", flush=True)
    sifts = load_sifts(uni)
    entries = sorted({r["pdb"] for recs in sifts.values() for r in recs})
    print(f"      candidate PDB entries: {len(entries)}", flush=True)

    print(f"[3/5] RCSB GraphQL over {len(entries)} entries ...", flush=True)
    entry_info = {}
    B = 100
    nbatch = (len(entries) + B - 1) // B
    for i in range(0, len(entries), B):
        batch_no = i // B
        payload = gql_batch(entries[i:i + B], batch_no)
        for e in (payload.get("data") or {}).get("entries") or []:
            if not e:
                continue
            ei = e.get("rcsb_entry_info") or {}
            asms = []
            for a in e.get("assemblies") or []:
                info = a.get("rcsb_assembly_info") or {}
                psa = a.get("pdbx_struct_assembly") or {}
                ec = info.get("polymer_entity_count_protein")
                ic = info.get("polymer_entity_instance_count_protein")
                if ec is None or ic is None:
                    continue
                rid = a.get("rcsb_id") or ""
                asm_num = rid.split("-")[-1] if "-" in rid else "1"
                asms.append({
                    "assembly_id": asm_num,
                    "entity_count": ec,
                    "instance_count": ic,
                    "details": psa.get("details"),
                    "method": psa.get("method_details"),
                    "oligomeric_details": psa.get("oligomeric_details"),
                    "oligomeric_count": psa.get("oligomeric_count"),
                })
            entry_info[e["rcsb_id"].upper()] = {
                "entry_entity_count": ei.get("polymer_entity_count_protein"),
                "entry_instance_count": ei.get("deposited_polymer_entity_instance_count"),
                "assemblies": asms,
            }
        if batch_no % 10 == 0:
            print(f"      {batch_no + 1}/{nbatch} batches", flush=True)

    print("[4/5] selecting the homooligomeric assembly per entry ...", flush=True)

    def pick(asm_list):
        """Choose which assembly to download and use as the biological unit.

        Criterion: exactly one protein entity and >=2 protein instances.
        Preference when several qualify: author-defined first, then the larger
        instance count (a hexamer beats a dimer of the same protein).
        """
        cand = [a for a in asm_list
                if a["entity_count"] == 1 and a["instance_count"] and a["instance_count"] >= 2]
        if not cand:
            return None
        cand.sort(key=lambda a: (
            0 if (a.get("details") or "").startswith("author") else 1,
            -(a["instance_count"] or 0),
            int(a["assembly_id"]) if str(a["assembly_id"]).isdigit() else 99,
        ))
        best = dict(cand[0])
        best["n_qualifying_assemblies"] = len(cand)
        best["all_qualifying"] = ";".join(
            f"{a['assembly_id']}:{a['instance_count']}:{(a.get('details') or 'NA')[:6]}" for a in cand)
        return best

    homo = {}
    for pdb, d in entry_info.items():
        b = pick(d["assemblies"])
        if b:
            homo[pdb] = b
    print(f"      entries with a homooligomeric assembly: {len(homo)}", flush=True)

    pdb2uni = collections.defaultdict(set)
    for u, recs in sifts.items():
        for r in recs:
            pdb2uni[r["pdb"]].add(u)

    # per-enzyme full (untruncated) list + per-enzyme -> entry table
    per_enzyme = []
    link_rows = []
    for pid, e in enzymes.items():
        us = set(e["uniprot"])
        hits = sorted(p for p in homo if pdb2uni.get(p, set()) & us)
        if not hits:
            continue
        rec = {
            "protein_id": pid,
            "uniprot": e["uniprot"],
            "ec": e["ec"],
            "mutations": e["mutations"],
            "n_homo_pdbs": len(hits),
            "homo_pdbs": hits,
        }
        per_enzyme.append(rec)
        for p in hits:
            a = homo[p]
            link_rows.append({
                "protein_id": pid,
                "uniprot": e["uniprot"][0],
                "ec": e["ec"][0],
                "pdb": p,
                "assembly_id": a["assembly_id"],
                "instance_count": a["instance_count"],
                "oligomeric_details": a.get("oligomeric_details"),
                "assembly_details": a.get("details"),
                "method_details": a.get("method"),
                "n_qualifying_assemblies": a["n_qualifying_assemblies"],
            })
    per_enzyme.sort(key=lambda x: -x["mutations"])

    with open(os.path.join(LOGS, "feas26_homo_enzymes_full.json"), "w") as fh:
        json.dump(per_enzyme, fh, indent=1)

    link_path = os.path.join(RESULTS, "enzyme_homo_link.tsv")
    with open(link_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(link_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(link_rows)

    cat_path = os.path.join(RESULTS, "entry_assembly_catalog.tsv")
    with open(cat_path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["pdb", "assembly_id", "instance_count", "oligomeric_details",
                    "assembly_details", "method_details", "n_qualifying_assemblies",
                    "n_enzymes"])
        for p in sorted(homo):
            a = homo[p]
            n_enzymes = sum(1 for r in link_rows if r["pdb"] == p)
            w.writerow([p, a["assembly_id"], a["instance_count"], a.get("oligomeric_details"),
                        a.get("details"), a.get("method"), a["n_qualifying_assemblies"], n_enzymes])

    unique_entries = sorted({r["pdb"] for r in link_rows})
    n_auth = sum(1 for p in unique_entries if (homo[p].get("details") or "").startswith("author"))
    n_soft = len(unique_entries) - n_auth
    summary = {
        "enzymes_ge10_mut": len(enzymes),
        "enzymes_with_any_pdb": sum(1 for pid, e in enzymes.items()
                                    if any(pdb2uni.get(p, set()) & set(e["uniprot"]) for p in pdb2uni)),
        "enzymes_with_homooligomeric_pdb": len(per_enzyme),
        "entries_queried": len(entry_info),
        "entries_with_homooligomeric_assembly": len(homo),
        "enzyme_entry_links": len(link_rows),
        "unique_entries_to_download": len(unique_entries),
        "unique_entries_author_defined": n_auth,
        "unique_entries_software_defined": n_soft,
    }
    with open(os.path.join(LOGS, "stageA_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)

    print("[5/5] done", flush=True)
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {link_path}\nwrote {cat_path}")
    print(f"wrote {os.path.join(LOGS, 'feas26_homo_enzymes_full.json')}")
    return summary


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
