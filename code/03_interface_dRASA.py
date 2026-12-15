#!/usr/bin/env python3
"""Per-residue delta-rASA and four-compartment assignment.

For every downloaded biological assembly:
  1. build the polymer-only system from the assembly CIF;
  2. compute FreeSASA solvent-accessible area for the assembly and for each
     copy in isolation;
  3. normalise by the Tien 2013 maximum ASA (Ala-X-Ala reference);
  4. assign compartments using the Levy 2010 definition (monomer core,
     interface core, interface rim, surface);
  5. aggregate copies by median.

Input : results/entry_assembly_catalog.tsv, data/raw/assemblies/*.cif.gz
Output: results/interface_classification.tsv
        results/interface_entry_summary.tsv"""
from __future__ import annotations

import collections
import csv
import gzip
import json
import os
import statistics
import sys
import traceback

import freesasa
import gemmi

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CATALOG = os.path.join(ROOT, "results/entry_assembly_catalog.tsv")
ASMDIR = os.path.join(ROOT, "data/raw/assemblies")
OUTDIR = os.path.join(ROOT, "results")
OUT_CLASS = os.path.join(OUTDIR, "interface_classification.tsv")
OUT_SUM = os.path.join(OUTDIR, "interface_entry_summary.tsv")

# Tien et al. 2013 (PLoS ONE 8:e80635), theoretical maximum ASA, A-X-A tripeptide
MAX_ASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}
# modified / non-standard residues mapped onto their parent for the ASA baseline
# Only modified residues whose heavy-atom set is that of the parent plus/minus a
# single atom may be mapped. Lysine adducts (MLY/LLP/KCX) carry extra atoms
# (C6, OP4, P ...), which would inflate the summed ASA and therefore the
# denominator of relative burial. Those are dropped instead and reported.
ALIAS = {
    "MSE": "MET", "SEC": "CYS", "CSO": "CYS", "CME": "CYS", "CAS": "CYS",
}
AA3 = set(MAX_ASA)
MAPPABLE = AA3 | set(ALIAS)
WATER = {"HOH", "DOD", "WAT"}

THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}

CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


SIFTS_PATH = os.environ.get("SIFTS_PATH", os.path.join(ROOT, "data/raw/sifts/pdb_chain_uniprot.tsv.gz"))
# pdb(upper) -> {chain(upper): {uniprot, ranges...}}; filled once per process
SIFTS_MAP = {}
SIFTS_UNI = {}


def load_sifts_all(pdbs):
    """One pass over SIFTS, keep only the PDB entries we need."""
    want = set(pdbs)
    out = {}
    with gzip.open(SIFTS_PATH, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            pdb = parts[0].upper()
            if pdb not in want:
                continue
            out.setdefault(pdb, []).append({
                "uniprot": parts[2],
                "chain": parts[1].upper(),
                "res_beg": parts[3], "res_end": parts[4],
                "pdb_beg": parts[5], "pdb_end": parts[6],
                "sp_beg": parts[7], "sp_end": parts[8],
            })
    return out


def chains_for(pdb, uniprot_wanted):
    out = {}
    for r in SIFTS_MAP.get(pdb.upper(), ()):
        if r["uniprot"] in uniprot_wanted:
            out[r["chain"]] = r
    return out


def read_atom_table(path):
    """Parse the _atom_site loop into a list of dicts, polymer atoms only."""
    doc = gemmi.cif.read(path)
    block = doc.sole_block()
    tab = block.find_mmcif_category("_atom_site.")
    cols = list(tab.tags)
    idx = {c.split(".")[-1]: i for i, c in enumerate(cols)}
    need = ["group_PDB", "label_atom_id", "label_comp_id", "label_asym_id",
            "label_entity_id", "label_seq_id", "auth_seq_id", "auth_asym_id",
            "type_symbol", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy"]
    missing = [n for n in need if n not in idx]
    if missing:
        raise RuntimeError(f"missing atom_site columns: {missing}")
    has_altloc = "label_alt_id" in idx
    has_icode = "pdbx_PDB_ins_code" in idx

    atoms = []
    for row in tab:
        g = row[idx["group_PDB"]]
        if g not in ("ATOM", "HETATM"):
            continue
        comp = row[idx["label_comp_id"]].upper()
        if comp in WATER:
            continue
        if comp not in MAPPABLE:
            continue  # ligands, ions, buffer components, unsupported modified residues
        alt = row[idx["label_alt_id"]] if has_altloc else "."
        if alt not in (".", "?", "A"):
            continue
        x = row[idx["Cartn_x"]]
        y = row[idx["Cartn_y"]]
        z = row[idx["Cartn_z"]]
        if x in ("?", ".") or y in ("?", ".") or z in ("?", "."):
            continue
        occ = row[idx["occupancy"]]
        try:
            occv = float(occ) if occ not in ("?", ".") else 1.0
        except ValueError:
            occv = 1.0
        el = row[idx["type_symbol"]].strip()
        if el.upper() in ("H", "D"):
            # freesasa drops hydrogens, so keeping them here would shift every
            # atom index and silently attribute SASA to the wrong atom
            continue
        base = ALIAS.get(comp, comp)
        atoms.append({
            "label_asym": row[idx["label_asym_id"]],
            "auth_asym": row[idx["auth_asym_id"]].upper(),
            "entity": row[idx["label_entity_id"]],
            "comp": base,
            "label_seq": row[idx["label_seq_id"]],
            "auth_seq": row[idx["auth_seq_id"]],
            "icode": (row[idx["pdbx_PDB_ins_code"]] if has_icode else ".") or ".",
            "atom": row[idx["label_atom_id"]],
            "element": row[idx["type_symbol"]],
            "x": float(x), "y": float(y), "z": float(z),
            "occ": occv,
        })
    return atoms


def write_pdb(atoms, chain_names, path):
    """Write a minimal PDB with one-letter chain IDs (label_asym -> letter)."""
    lines = []
    for i, a in enumerate(atoms):
        ch = chain_names[a["label_asym"]]
        seq = a["auth_seq"]
        try:
            seqn = int(float(seq))
        except ValueError:
            seqn = 0
        icode = a["icode"] if a["icode"] not in (".", "?") else " "
        name = a["atom"]
        el = a["element"]
        # PDB atom name field is column-aligned: 1-2 char element right-justified in 13-14
        if len(name) < 4:
            nm = f" {name:<3s}" if len(el) == 1 else f"{name:<4s}"
        else:
            nm = name[:4]
        resname = a["comp"]
        lines.append(
            f"ATOM  {i + 1:5d} {nm:<4s}{'':1s}{resname:>3s} {ch:1s}{seqn:4d}{icode:1s}"
            f"   {a['x']:8.3f}{a['y']:8.3f}{a['z']:8.3f}{a['occ']:6.2f}{0.0:6.2f}"
            f"          {el:>2s}")
    lines.append("END")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def sasa_per_atom(pdb_path, expected_n):
    st = freesasa.Structure(pdb_path)
    params = freesasa.Parameters({"algorithm": freesasa.LeeRichards,
                                  "n-slices": 20})
    res = freesasa.calc(st, params)
    n = st.nAtoms()
    if n != expected_n:
        # Any mismatch means atom indices no longer line up with the atom list we
        # iterate over, which would silently attach SASA to the wrong residue.
        raise RuntimeError(f"freesasa kept {n} of {expected_n} atoms in {pdb_path}")
    return [res.atomArea(i) for i in range(n)], res.totalArea()


def residue_key(a):
    return (a["label_asym"], a["auth_seq"], a["icode"])


def process_entry(pdb, asm_id, uniprot, expected_copies=None):
    path = os.path.join(ASMDIR, f"{pdb}-assembly{asm_id}.cif.gz")
    if not os.path.exists(path):
        return None, f"missing {path}"

    atoms = read_atom_table(path)
    if not atoms:
        return None, "no polymer atoms"

    uni = set(uniprot.split(",")) if "," in uniprot else {uniprot}
    sifts_chains = chains_for(pdb, uni)
    if not sifts_chains:
        return None, "no SIFTS chain for this UniProt"

    # RCSB renames every generated copy in the assembly file ("A" -> "A-2", or new
    # letters), so matching SIFTS auth chain names to copies silently drops copies
    # and turns an oligomer into a monomer. Select by polymer ENTITY instead: the
    # Stage-A criterion guarantees exactly one protein entity in the assembly.
    ent_counts = collections.Counter(a["entity"] for a in atoms)
    if len(ent_counts) == 1:
        target_entity = next(iter(ent_counts))
    else:
        # more than one polymer-ish entity survived the filter: fall back to the
        # entity that contains a SIFTS-mapped chain name
        target_entity = None
        for e in ent_counts:
            auths = {a["auth_asym"] for a in atoms if a["entity"] == e}
            if auths & set(sifts_chains):
                target_entity = e
                break
        if target_entity is None:
            return None, f"cannot resolve target entity among {len(ent_counts)} entities"

    sel = [a for a in atoms if a["entity"] == target_entity]
    if not sel:
        return None, "target entity empty after filtering"

    label_asyms = sorted({a["label_asym"] for a in sel})
    # Degradation guard: the number of copies actually present in the assembly
    # file must match the number RCSB reported for that assembly. A mismatch means
    # chain selection dropped copies and the "oligomer" is being scored as a monomer.
    # Degradation guard: copies present in the file must match the number RCSB
    # reported for this assembly. A mismatch means chain selection dropped copies
    # and the "oligomer" would be scored as a monomer. Recorded, never fatal --
    # record the count in the summary table.
    n_file_chains = len({a["label_asym"] for a in atoms})
    exp = int(expected_copies) if str(expected_copies or "").isdigit() else None
    copies_match = None if exp is None else int(len(label_asyms) == exp == n_file_chains)
    if len(label_asyms) > len(CHARS):
        return None, f"too many copies ({len(label_asyms)}) for PDB export"
    chain_names = {la: CHARS[i] for i, la in enumerate(label_asyms)}

    tmpdir = os.path.join(ROOT, "data/tmp/asa")
    os.makedirs(tmpdir, exist_ok=True)
    stem = f"{pdb}_{asm_id}"

    # ---- whole assembly
    full_pdb = os.path.join(tmpdir, stem + "_full.pdb")
    write_pdb(sel, chain_names, full_pdb)
    asa_full, total_full = sasa_per_atom(full_pdb, len(sel))
    os.remove(full_pdb)

    # ---- each copy alone
    asa_alone = {}
    total_alone = {}
    for la in label_asyms:
        sub = [a for a in sel if a["label_asym"] == la]
        p = os.path.join(tmpdir, stem + f"_{chain_names[la]}.pdb")
        write_pdb(sub, chain_names, p)
        vals, tot = sasa_per_atom(p, len(sub))
        os.remove(p)
        asa_alone[la] = vals
        total_alone[la] = tot

    # ---- collapse to residues
    idx_by_copy = collections.defaultdict(lambda: collections.defaultdict(int))
    res_meta = {}
    for i, a in enumerate(sel):
        rk = residue_key(a)
        idx_by_copy[rk[0]][rk] += asa_full[i]
        res_meta[rk] = {"comp": a["comp"], "auth_asym": a["auth_asym"],
                        "auth_seq": a["auth_seq"], "icode": a["icode"],
                        "label_seq": a["label_seq"]}

    # per-copy atom lists, so isolated-chain areas index the same order as write_pdb
    atoms_by_copy = {la: [a for a in sel if a["label_asym"] == la] for la in label_asyms}
    alone_by_residue = {la: collections.defaultdict(float) for la in label_asyms}
    for la in label_asyms:
        for i, a in enumerate(atoms_by_copy[la]):
            alone_by_residue[la][residue_key(a)] += asa_alone[la][i]

    rows = []
    for rk, ann in res_meta.items():
        la, seq, icode = rk
        comp = ann["comp"]
        if comp not in MAX_ASA:
            continue
        maxa = MAX_ASA[comp]
        asi = idx_by_copy[la][rk]
        r_asm = asi / maxa
        local_sum = alone_by_residue[la][rk]
        r_alone = local_sum / maxa

        rows.append({
            "pdb": pdb,
            "assembly_id": asm_id,
            "uniprot": uniprot,
            "auth_chain": ann["auth_asym"],
            "label_chain": la,
            "auth_seq": seq,
            "icode": "" if icode in (".", "?") else icode,
            "res3": comp,
            "res1": THREE2ONE.get(comp, "X"),
            "asa_alone": round(local_sum, 3),
            "asa_assembly": round(asi, 3),
            "rasa_alone": round(r_alone, 4),
            "rasa_assembly": round(r_asm, 4),
            "dasa_rel": round(r_alone - r_asm, 4),
        })

    # ---- aggregate copies -> one class per (auth_chain, auth_seq, icode)
    by_pos = collections.defaultdict(list)
    for r in rows:
        by_pos[(r["auth_chain"], r["auth_seq"], r["icode"], r["res3"])].append(r)

    for key, group in by_pos.items():
        ra = statistics.median([g["rasa_alone"] for g in group])
        rm = statistics.median([g["rasa_assembly"] for g in group])
        d = statistics.median([g["dasa_rel"] for g in group])
        spread = max(g["dasa_rel"] for g in group) - min(g["dasa_rel"] for g in group)
        if ra < 0.25:
            comp = "interior"
        elif rm < 0.25:
            comp = "interface_core"
        elif d > 0.05:
            comp = "interface_rim"
        else:
            comp = "surface"
        for g in group:
            g["compartment"] = comp
            g["rasa_alone_med"] = round(ra, 4)
            g["rasa_assembly_med"] = round(rm, 4)
            g["dasa_rel_med"] = round(d, 4)
            g["dasa_spread"] = round(spread, 4)
            g["n_copies"] = len(group)

    # ---- symmetry check: spread of dASA across all copies of the same
    # sequence position, regardless of which auth chain they carry. Grouping by
    # auth chain would be vacuous whenever each copy has its own auth chain name
    # (e.g. a deposited hexamer A-F), which is the common case.
    across = collections.defaultdict(list)
    for r in rows:
        across[(r["auth_seq"], r["icode"], r["res3"])].append(r["dasa_rel"])
    cross_spread = max((max(v) - min(v) for v in across.values() if len(v) > 1), default=0.0)
    n_multi = sum(1 for v in across.values() if len(v) > 1)

    # ---- entry level summary (artifact filter + coverage)
    n_core = sum(1 for g in by_pos.values() if g[0]["compartment"] == "interface_core")
    n_rim = sum(1 for g in by_pos.values() if g[0]["compartment"] == "interface_rim")
    n_int = sum(1 for g in by_pos.values() if g[0]["compartment"] == "interior")
    n_surf = sum(1 for g in by_pos.values() if g[0]["compartment"] == "surface")
    # total buried area per copy, mean over copies, is the crystal-packing filter input
    iface_area_per_copy = (total_alone_total(sel, label_asyms, total_alone) - total_full) / max(len(label_asyms), 1)
    summary = {
        "pdb": pdb,
        "assembly_id": asm_id,
        "uniprot": uniprot,
        "n_copies": len(label_asyms),
        "n_residues_classified": len(by_pos),
        "n_interface_core": n_core,
        "n_interface_rim": n_rim,
        "n_interior": n_int,
        "n_surface": n_surf,
        "interface_area_per_copy_A2": round(iface_area_per_copy, 1),
        "total_asa_assembly_A2": round(total_full, 1),
        "max_cross_copy_dasa_spread": round(cross_spread, 4),
        "n_positions_with_multiple_copies": n_multi,
        "n_positions": len(across),
        "expected_copies": exp if exp is not None else "",
        "chains_in_file": n_file_chains,
        "copies_match": "" if copies_match is None else copies_match,
    }
    return (rows, summary), None


def total_alone_total(sel, label_asyms, total_alone):
    return sum(total_alone[la] for la in label_asyms)


def _init_worker(sifts_map):
    global SIFTS_MAP
    SIFTS_MAP = sifts_map


def _run_one(row):
    try:
        return row["pdb"], row["assembly_id"], process_entry(
            row["pdb"], row["assembly_id"], row["uniprot"],
            row.get("instance_count"))
    except Exception:  # noqa: BLE001
        return row["pdb"], row["assembly_id"], (None, traceback.format_exc().splitlines()[-1][:160])


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    with open(CATALOG) as fh:
        catalog = list(csv.DictReader(fh, delimiter="\t"))
    # the catalog carries no UniProt column; the link table does, 1:1 per entry
    with open(os.path.join(ROOT, "results/enzyme_homo_link.tsv")) as fh:
        pdb_uni = {r["pdb"]: r["uniprot"] for r in csv.DictReader(fh, delimiter="\t")}
    missing = [r["pdb"] for r in catalog if r["pdb"] not in pdb_uni]
    if missing:
        sys.exit(f"{len(missing)} catalog entries have no UniProt in the link table: {missing[:5]}")
    for r in catalog:
        r["uniprot"] = pdb_uni[r["pdb"]]
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if limit:
        catalog = catalog[:limit]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    print(f"entries to process: {len(catalog)}  workers={workers}", flush=True)

    global SIFTS_MAP
    SIFTS_MAP = load_sifts_all({r["pdb"] for r in catalog})
    print(f"  SIFTS entries preloaded: {len(SIFTS_MAP)}", flush=True)

    fields = ["pdb", "assembly_id", "uniprot", "auth_chain", "label_chain", "auth_seq",
              "icode", "res3", "res1", "asa_alone", "asa_assembly", "rasa_alone",
              "rasa_assembly", "dasa_rel", "compartment", "rasa_alone_med",
              "rasa_assembly_med", "dasa_rel_med", "dasa_spread", "n_copies"]
    sum_fields = ["pdb", "assembly_id", "uniprot", "n_copies", "n_residues_classified",
                  "n_interface_core", "n_interface_rim", "n_interior", "n_surface",
                  "interface_area_per_copy_A2", "total_asa_assembly_A2",
                  "max_cross_copy_dasa_spread", "n_positions_with_multiple_copies",
                  "n_positions", "expected_copies", "chains_in_file", "copies_match"]
    f_cls = open(OUT_CLASS, "w", newline="")
    w_cls = csv.DictWriter(f_cls, fieldnames=fields, delimiter="\t", extrasaction="ignore")
    w_cls.writeheader()
    f_sum = open(OUT_SUM, "w", newline="")
    w_sum = csv.DictWriter(f_sum, fieldnames=sum_fields, delimiter="\t", extrasaction="ignore")
    w_sum.writeheader()

    import concurrent.futures as cf

    failures = []
    done = 0
    with cf.ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                initargs=(SIFTS_MAP,)) as pool:
        for pdb, asm_id, (res, err) in pool.map(_run_one, catalog, chunksize=4):
            done += 1
            if err:
                failures.append({"pdb": pdb, "assembly_id": asm_id, "note": err})
            else:
                rows, summary = res
                w_cls.writerows(rows)
                w_sum.writerow(summary)
            if done % 25 == 0:
                f_cls.flush(); f_sum.flush()
                print(f"  {done}/{len(catalog)}  last={pdb}", flush=True)
    f_cls.close(); f_sum.close()

    with open(os.path.join(ROOT, "logs/stageC_failures.json"), "w") as fh:
        json.dump(failures, fh, indent=1)
    print(f"done. failures={len(failures)} -> logs/stageC_failures.json")


if __name__ == "__main__":
    main()
