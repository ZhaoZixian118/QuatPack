#!/usr/bin/env python3
"""Map FireProtDB single substitutions onto four compartments.

Maps experimental positions to UniProt positions and then to structure
residues with explicit sequence checks: protein sequences must match or be a
contiguous substring, and candidate SIFTS residue numbers are accepted only
when the residue identity agrees with the UniProt sequence. Mutations are
counted as raw records, unique substitutions, and unique positions.

Input : results/protein_primary_structure.tsv, results/interface_classification.tsv
Output: results/mutation_compartment.tsv, results/g1_counts.json"""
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
PRIMARY = os.path.join(ROOT, "results/protein_primary_structure.tsv")
CLASSIF = os.path.join(ROOT, "results/interface_classification.tsv")
OUT = os.path.join(ROOT, "results/mutation_compartment.tsv")
OUT_JSON = os.path.join(ROOT, "results/g1_counts.json")
UPDIR = os.path.join(ROOT, "data/raw/uniprot")

STANDARD = {"DDG", "DTM"}


def ai(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def fetch_uniprot(accessions):
    os.makedirs(UPDIR, exist_ok=True)
    cache = os.path.join(UPDIR, "canonical.fasta")
    have = {}
    if os.path.exists(cache):
        name, buf = None, []
        for line in open(cache):
            if line.startswith(">"):
                if name:
                    have[name] = "".join(buf)
                name = line[1:].split("|")[1] if "|" in line else line[1:].split()[0]
                buf = []
            else:
                buf.append(line.strip())
        if name:
            have[name] = "".join(buf)
    missing = [a for a in accessions if a not in have]
    if missing:
        print(f"  fetching {len(missing)} UniProt sequences", flush=True)
        B = 40
        with open(cache, "a") as out:
            for i in range(0, len(missing), B):
                chunk = missing[i:i + B]
                url = ("https://rest.uniprot.org/uniprotkb/accessions"
                       f"?accessions={','.join(chunk)}&format=fasta")
                text = None
                for attempt in range(3):
                    try:
                        with urllib.request.urlopen(url, timeout=90) as resp:
                            text = resp.read().decode()
                        break
                    except Exception:  # noqa: BLE001
                        time.sleep(3 * (attempt + 1))
                if text is None:
                    raise RuntimeError("UniProt fetch failed")
                out.write(text)
                for rec in text.split(">")[1:]:
                    head, _, seq = rec.partition("\n")
                    acc = head.split("|")[1] if "|" in head else head.split()[0]
                    have[acc] = seq.replace("\n", "").strip()
                time.sleep(0.4)
    return have


def load_sequences(needed_ids):
    seqs = {}
    with open(os.path.join(FP, "sequence.tsv")) as fh:
        r = csv.reader(fh, delimiter="\t")
        next(r, None)
        for row in r:
            if len(row) < 2:
                continue
            sid = ai(row[0])
            if sid in needed_ids:
                seqs[sid] = row[1]
    return seqs


def offset_of(fp_seq, up_seq):
    """(offset, support, mode) with up_pos = fp_pos + offset.

    Only exact-by-construction offsets are accepted; see module docstring.
    """
    if fp_seq == up_seq:
        return 0, 1.0, "identical"
    if len(fp_seq) == len(up_seq):
        same = sum(1 for a, b in zip(fp_seq, up_seq) if a == b)
        return 0, round(same / len(up_seq), 4), "same_length"
    i = up_seq.find(fp_seq)
    if i >= 0:
        return i, 1.0, "fp_is_substring"
    j = fp_seq.find(up_seq)
    if j >= 0:
        return -j, 1.0, "up_is_substring"
    n = min(len(fp_seq), len(up_seq))
    same = sum(1 for a, b in zip(fp_seq[:n], up_seq[:n]) if a == b)
    return None, round(same / max(n, 1), 4), "unaligned"


def load_sifts(pdbs, uniprots):
    m = collections.defaultdict(list)
    with gzip.open(SIFTS, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            pdb = p[0].upper()
            if pdb not in pdbs or p[2] not in uniprots:
                continue
            m[(pdb, p[2])].append({
                "chain": p[1].upper(),
                "res_beg": ai(p[3]), "pdb_beg": ai(p[5]), "pdb_end": ai(p[6]),
                "sp_beg": ai(p[7]), "sp_end": ai(p[8]),
            })
    return m


def main():
    with open(PRIMARY) as fh:
        primary = {int(r["protein_id"]): r for r in csv.DictReader(fh, delimiter="\t")}
    print(f"proteins with a primary structure: {len(primary)}", flush=True)

    comp = {}
    with open(CLASSIF) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            comp[(r["pdb"], r["assembly_id"], r["auth_chain"], r["auth_seq"])] = r

    prot_seq = collections.defaultdict(set)
    with open(os.path.join(FP, "protein_sequence.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            pid = ai(r["protein_id"])
            if pid in primary:
                prot_seq[pid].add(ai(r["sequence_id"]))
    needed = {s for ss in prot_seq.values() for s in ss}
    print(f"  sequences to load: {len(needed)}", flush=True)
    seqs = load_sequences(needed)
    print(f"  sequences loaded: {len(seqs)}", flush=True)

    accs = sorted({primary[p]["uniprot"] for p in primary})
    up = fetch_uniprot(accs)
    print(f"  UniProt sequences available: {len(up)}/{len(accs)}", flush=True)

    offset = {}
    modes = collections.Counter()
    for pid, sids in prot_seq.items():
        upseq = up.get(primary[pid]["uniprot"])
        if upseq is None:
            continue
        for sid in sids:
            s = seqs.get(sid)
            if s is None:
                continue
            offset[(pid, sid)] = offset_of(s, upseq)
            modes[offset[(pid, sid)][2]] += 1
    print(f"  offset modes over {sum(modes.values())} sequences: {dict(modes)}", flush=True)
    seq_owner = {sid: pid for pid, sids in prot_seq.items() for sid in sids}

    mut_src = {}
    with open(os.path.join(FP, "mutant.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            mut_src[ai(r["id"])] = ai(r["source_id"])

    std_mut = set()
    with open(os.path.join(FP, "measurement.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["type"] in STANDARD:
                std_mut.add(ai(r["mutant_id"]))
    print(f"  mutants with standard DDG/DTM measurement: {len(std_mut):,}", flush=True)

    per_mut = collections.Counter()
    subs = []
    with open(os.path.join(FP, "substitution.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            mid = ai(r["mutant_id"])
            per_mut[mid] += 1
            subs.append((mid, ai(r["position"]), r["source_aa"], r["target_aa"]))
    print(f"  substitution rows: {len(subs):,}", flush=True)

    sifts = load_sifts({p["pdb"] for p in primary.values()}, set(accs))

    rows = []
    skipped = collections.Counter()
    schemes = collections.Counter()
    for mid, pos, src_aa, tgt_aa in subs:
        if per_mut[mid] != 1:
            skipped["multi_substitution_mutant"] += 1
            continue
        sid = mut_src.get(mid)
        pid = seq_owner.get(sid)
        if pid is None:
            skipped["sequence_not_in_primary_set"] += 1
            continue
        info = primary[pid]
        pdb, asm, acc = info["pdb"], info["assembly_id"], info["uniprot"]

        fpseq = seqs.get(sid)
        if fpseq is None:
            skipped["sequence_text_missing"] += 1
            continue
        if not (1 <= pos <= len(fpseq)):
            skipped["position_out_of_range"] += 1
            continue
        if fpseq[pos - 1] != src_aa:
            skipped["source_aa_mismatch_in_sequence"] += 1
            continue

        off, support, mode = offset.get((pid, sid), (None, 0.0, "missing"))
        if off is None:
            skipped["unaligned_sequence"] += 1
            continue
        up_pos = pos + off
        upseq = up.get(acc)
        if upseq is None or not (1 <= up_pos <= len(upseq)):
            skipped["uniprot_position_out_of_range"] += 1
            continue
        up_aa = upseq[up_pos - 1]

        hit = None
        for r in sifts.get((pdb, acc), []):
            if r["sp_beg"] is None or r["sp_end"] is None:
                continue
            if not (r["sp_beg"] <= up_pos <= r["sp_end"]):
                continue
            for scheme, beg in (("pdb_beg", r["pdb_beg"]), ("res_beg", r["res_beg"])):
                if beg is None:
                    continue
                au = str(beg + (up_pos - r["sp_beg"]))
                c = comp.get((pdb, asm, r["chain"], au))
                if c is not None and c["res1"] == up_aa:
                    hit = (c, scheme)
                    break
            if hit:
                break
        if hit is None:
            skipped["no_residue_matched_uniprot_aa"] += 1
            continue
        c, scheme = hit
        schemes[scheme] += 1

        rows.append({
            "protein_id": pid, "uniprot": acc, "pdb": pdb, "assembly_id": asm,
            "auth_chain": c["auth_chain"],
            "uniprot_pos": up_pos, "pdb_seq": c["auth_seq"],
            "up_aa": up_aa, "src_aa": src_aa,
            "compartment": c["compartment"], "dasa_rel_med": c["dasa_rel_med"],
            "target_aa": tgt_aa,
            "has_standard_meas": 1 if mid in std_mut else 0,
            "offset_mode": mode, "offset_support": support,
            "residue_scheme": scheme,
        })

    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(rows)

    def counts(subset):
        u = {(r["protein_id"], r["uniprot_pos"], r["target_aa"]) for r in subset}
        p = {(r["protein_id"], r["uniprot_pos"]) for r in subset}
        by_c = collections.Counter(r["compartment"] for r in subset)
        return {
            "raw_records": len(subset),
            "unique_mutations": len(u),
            "unique_positions": len(p),
            "by_compartment_records": dict(by_c),
            "enzymes_with_any_mapped_mutation": len({r["protein_id"] for r in subset}),
            "enzymes_with_interface_core_mutation": len(
                {r["protein_id"] for r in subset if r["compartment"] == "interface_core"}),
        }

    core_all = {(r["protein_id"], r["uniprot_pos"], r["target_aa"])
                for r in rows if r["compartment"] == "interface_core"}
    core_strict = {(r["protein_id"], r["uniprot_pos"], r["target_aa"])
                   for r in rows if r["compartment"] == "interface_core" and r["has_standard_meas"]}

    by_mode = {}
    for mode in sorted({r["offset_mode"] for r in rows}):
        sub = [r for r in rows if r["offset_mode"] == mode]
        by_mode[mode] = {
            "records": len(sub),
            "unique_mutations": len({(r["protein_id"], r["uniprot_pos"], r["target_aa"])
                                     for r in sub}),
            "interface_core_unique": len({(r["protein_id"], r["uniprot_pos"], r["target_aa"])
                                          for r in sub if r["compartment"] == "interface_core"}),
            "enzymes": len({r["protein_id"] for r in sub}),
            "min_offset_support": min(r["offset_support"] for r in sub),
        }

    summary = {
        "proteins_in_primary": len(primary),
        "skipped_reasons": dict(skipped),
        "residue_scheme_used": dict(schemes),
        "primary_definition": counts(rows),
        "strict_definition_standard_DDG_DTM": counts([r for r in rows if r["has_standard_meas"]]),
        "g1_interface_core_unique_mutations": len(core_all),
        "g1_interface_core_unique_mutations_strict": len(core_strict),
        "g1_threshold": 400,
        "g1_pass": len(core_all) >= 400,
        "g1_by_offset_mode": by_mode,
    }
    with open(OUT_JSON, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
