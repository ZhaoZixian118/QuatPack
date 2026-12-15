#!/usr/bin/env python3
"""SKEMPI 2.0 validation: ProteinMPNN conditional likelihoods for interface
mutations scored with the target chain's homo-oligomeric biological assembly
versus the target chain alone.

Stages (run separately; the GPU lock is held only for the MPNN batch):

    # 1. parse SKEMPI, download PDBs, build inputs (CPU only)
    python code/35_skempi_validation.py --stage prep

    # 2. run ProteinMPNN once around the whole batch
    python code/35_skempi_validation.py --stage mpnn

    # 3. parse npz, map mutations, correlate, write results (CPU only)
    python code/35_skempi_validation.py --stage analyze

`--stage all` runs all three in one process.

Inputs : data/raw/skempi/skempi_v2.csv, data/raw/skempi/pdb/*.pdb
Outputs: results/skempi_validation.tsv, results/skempi_validation.json,
         data/raw/skempi/mpnn_inputs/, results/skempi_npz/,
         logs/skempi_homo_pairs.log, logs/skempi_prep.log, logs/skempi_mpnn.log
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request

import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

ROOT = os.environ.get("QUATPACK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SKEMPI = os.path.join(ROOT, "data/raw/skempi/skempi_v2.csv")
PDBDIR = os.path.join(ROOT, "data/raw/skempi/pdb")
INPUTS = os.path.join(ROOT, "data/raw/skempi/mpnn_inputs")
NPZDIR = os.path.join(ROOT, "results/skempi_npz")
RAW_NPZ = os.path.join(NPZDIR, "_raw")
MANIFEST = os.path.join(INPUTS, "manifest.tsv")
OUT_TSV = os.path.join(ROOT, "results/skempi_validation.tsv")
OUT_JSON = os.path.join(ROOT, "results/skempi_validation.json")
HOMO_LOG = os.path.join(ROOT, "logs/skempi_homo_pairs.log")
PREP_LOG = os.path.join(ROOT, "logs/skempi_prep.log")
MPNN_LOG = os.path.join(ROOT, "logs/skempi_mpnn.log")

MPNN_DIR = os.environ.get("PROTEINMPNN_DIR", os.path.join(ROOT, "external/ProteinMPNN"))
PY = os.environ.get("QUATPACK_PYTHON", "python3")
ENTRY = os.path.join(MPNN_DIR, "protein_mpnn_run.py")
WEIGHTS = os.path.join(MPNN_DIR, "vanilla_model_weights")
GPU_LOCK = os.environ.get("QUATPACK_GPU_LOCK", "/tmp/quatpack_gpu.lock")
MODEL_NAME = "v_48_020"

R_GAS = 1.987e-3          # kcal mol^-1 K^-1
T_K = 298.15
DDG_CUT = None

MAX_STRUCTURES = 40       # GPU batch size cap
MIN_COR_RIM = 3           # "you may restrict to entries with at least 3 such mutations"
MIN_N_FOR_RHO = 10        # do not correlate on n < 10
USEFUL_N_COR = 20         # minimum COR mutations for a useful correlation
LOCATION_CLASSES = ("COR", "RIM", "SUR", "INT", "SUP")

# ProteinMPNN's own chain scan order and amino-acid alphabet.
CHAIN_ORDER = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
AA = "ACDEFGHIKLMNPQRSTVWYX"
AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}

MUT_RE = re.compile(r"^([A-Za-z])([A-Za-z0-9])(-?\d+)([A-Za-z]?)([A-Za-z*])$")
PDB_TOKEN_RE = re.compile(r"\b([0-9][A-Za-z0-9]{3})_[A-Za-z0-9_]+\b")

# ----------------------------------------------------------------------------
# SKEMPI parsing
# ----------------------------------------------------------------------------

def load_skempi():
    """Return (rows, mutation_records, meta). Only single point mutations."""
    if not os.path.exists(SKEMPI):
        src = "/tmp/skempi_v2.csv"
        if os.path.exists(src):
            os.makedirs(os.path.dirname(SKEMPI), exist_ok=True)
            with open(src, "rb") as fh, open(SKEMPI, "wb") as out:
                out.write(fh.read())
        else:
            raise SystemExit(f"missing {SKEMPI}; place SKEMPI 2.0 there first")

    rows = list(csv.DictReader(open(SKEMPI), delimiter=";"))
    muts = []
    counts = collections.Counter()
    for i, r in enumerate(rows):
        code = r["#Pdb"].split("_")[0]
        parts = [p.strip() for p in r["Mutation(s)_PDB"].split(",")]
        if len(parts) != 1:
            counts["skip_multi_mutant"] += 1
            continue
        m = MUT_RE.match(parts[0])
        if not m:
            counts["skip_unparsed_mutation"] += 1
            continue
        wt, chain, resnum, icode, mut = m.groups()
        icode = icode if icode and icode != " " else ""
        wt, mut = wt.upper(), mut.upper()
        if wt not in AA[:20] or mut not in AA[:20]:
            counts["skip_nonstandard_aa"] += 1
            continue
        try:
            kmut = float(r["Affinity_mut_parsed"])
            kwt = float(r["Affinity_wt_parsed"])
        except (TypeError, ValueError):
            counts["skip_missing_affinity"] += 1
            continue
        if kmut <= 0 or kwt <= 0:
            counts["skip_nonpositive_affinity"] += 1
            continue
        locs = [x.strip() for x in re.split(r"[,;]", r["iMutation_Location(s)"]) if x.strip()]
        if len(locs) != 1:
            counts["skip_ambiguous_location"] += 1
            continue
        loc = locs[0]
        ddg = R_GAS * T_K * math.log(kmut / kwt)
        muts.append({
            "pdb": code,
            "pdb_field": r["#Pdb"],
            "chain": chain,
            "resnum": int(resnum),
            "icode": icode,
            "wt": wt,
            "mut": mut,
            "location": loc,
            "ddG_bind": ddg,
            "holdout_type": r["Hold_out_type"].strip(),
            "holdout_proteins": r["Hold_out_proteins"].strip(),
            "row": i,
        })
        counts["single_mutations"] += 1
    codes = sorted({r["#Pdb"].split("_")[0] for r in rows})
    meta = {
        "skempi_rows_total": len(rows),
        "unique_pdb_codes": len(codes),
        "single_mutations_parsed": len(muts),
        "skip": dict(counts),
    }
    return rows, muts, codes, meta


def download_pdbs(codes):
    os.makedirs(PDBDIR, exist_ok=True)
    missing = [c for c in codes if not os.path.exists(os.path.join(PDBDIR, c + ".pdb"))]
    ok = fail = 0
    for c in missing:
        dst = os.path.join(PDBDIR, c + ".pdb")
        url = f"https://files.rcsb.org/download/{c}.pdb"
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=60) as fh, open(dst, "wb") as out:
                    out.write(fh.read())
                ok += 1
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    fail += 1
                    print(f"  download failed {c}: {exc}")
                    try:
                        os.remove(dst)
                    except OSError:
                        pass
    return len(missing), ok, fail


# ----------------------------------------------------------------------------
# PDB parsing / biological assembly
# ----------------------------------------------------------------------------

def iter_atom_lines(path):
    """ATOM records of the first model, altloc ' ' or 'A', heavy atoms only."""
    in_model = False
    seen_model = False
    for line in open(path):
        if line.startswith("MODEL"):
            if seen_model:
                break
            seen_model = True
            in_model = True
            continue
        if line.startswith("ENDMDL"):
            break
        if not in_model and seen_model:
            continue
        if not line.startswith("ATOM  "):
            continue
        if line[16] not in (" ", "A"):
            continue
        elem = line[76:78].strip().upper()
        if not elem:
            elem = re.sub(r"[^A-Za-z]", "", line[12:16].strip())[:1].upper()
        if elem in ("H", "D"):
            continue
        yield line


def parse_pdb(path):
    """chain -> {seq, residues [(num, icode, resname)], xyz, res [(num, icode)]}."""
    chains = collections.OrderedDict()
    for line in iter_atom_lines(path):
        ch = line[21]
        resname = line[17:20].strip()
        num = int(line[22:26])
        icode = line[26]
        icode = icode if icode != " " else ""
        c = chains.setdefault(ch, {"residues": [], "keys": set(), "xyz": [], "res": []})
        key = (num, icode)
        if key not in c["keys"]:
            c["keys"].add(key)
            c["residues"].append((num, icode, resname))
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        c["xyz"].append(xyz)
        c["res"].append(key)
    out = {}
    for ch, c in chains.items():
        out[ch] = {
            "seq": "".join(AA3.get(r[2], "X") for r in c["residues"]),
            "residues": c["residues"],
            "xyz": np.asarray(c["xyz"], float),
            "res": c["res"],
        }
    return out


def parse_remark350(path):
    """Return list of biomolecules: {id, groups:[{chains, mats:{t: 4x4}}]}."""
    bios = []
    cur = group = None
    for line in open(path):
        if not line.startswith("REMARK 350"):
            continue
        txt = line[11:].rstrip("\n")
        m = re.match(r"\s*BIOMOLECULE:\s*(\d+)", txt)
        if m:
            cur = {"id": int(m.group(1)), "groups": []}
            bios.append(cur)
            group = None
            continue
        if cur is None:
            continue
        m = re.match(r"\s*APPLY THE FOLLOWING TO CHAINS:\s*(.*)", txt)
        if m:
            group = {"chains": m.group(1).replace(" ", ""), "mats": {}}
            cur["groups"].append(group)
            continue
        m = re.match(
            r"\s*BIOMT([123])\s+(\d+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", txt)
        if m and group is not None:
            row = int(m.group(1)) - 1
            t = int(m.group(2))
            vals = [float(m.group(i)) for i in range(3, 7)]
            mat = group["mats"].setdefault(t, np.eye(4))
            mat[row, :] = vals
    return bios


_ALIGNER = PairwiseAligner()
_ALIGNER.mode = "global"
_ALIGNER.substitution_matrix = substitution_matrices.load("BLOSUM62")
_ALIGNER.open_gap_score = -11
_ALIGNER.extend_gap_score = -1
_IDENT_CACHE = {}


def seq_identity(s1, s2, key=None):
    if key is not None and key in _IDENT_CACHE:
        return _IDENT_CACHE[key]
    if not s1 or not s2:
        val = 0.0
    elif len(s1) == len(s2):
        val = sum(a == b for a, b in zip(s1, s2)) / len(s1)
    else:
        aln = _ALIGNER.align(s1, s2)[0]
        a, b = aln[0], aln[1]
        both = sum(1 for x, y in zip(a, b) if x != "-" and y != "-")
        val = sum(1 for x, y in zip(a, b) if x == y and x != "-") / both if both else 0.0
    if key is not None:
        _IDENT_CACHE[key] = val
    return val


def min_contact(xyz1, xyz2):
    if len(xyz1) == 0 or len(xyz2) == 0:
        return 999.0
    tree = cKDTree(xyz2)
    d, _ = tree.query(xyz1, k=1)
    return float(d.min())


def build_biomolecule(chains, bio):
    """copies: list of dicts {copy_id, auth, xyz, seq, residues, res, mat}."""
    copies = []
    used = set()
    pool = [c for c in CHAIN_ORDER]
    identity_seen = False
    for g in bio["groups"]:
        for t in sorted(g["mats"]):
            mat = g["mats"][t]
            identity = np.allclose(mat, np.eye(4))
            for ch in g["chains"]:
                if ch not in chains:
                    continue
                c = chains[ch]
                if identity:
                    if ch in used:
                        continue
                    copies.append({"copy_id": ch, "auth": ch, "xyz": c["xyz"],
                                   "seq": c["seq"], "residues": c["residues"],
                                   "res": c["res"], "mat": None})
                    used.add(ch)
                    identity_seen = True
                else:
                    newid = next(x for x in pool if x not in used)
                    used.add(newid)
                    xyz = c["xyz"] @ mat[:3, :3].T + mat[:3, 3]
                    copies.append({"copy_id": newid, "auth": ch, "xyz": xyz,
                                   "seq": c["seq"], "residues": c["residues"],
                                   "res": c["res"], "mat": mat})
    return copies


def homo_partners_for(pdb_code, chains, bios, target):
    """Best biological context for auth chain `target`.

    Returns None or a dict with bio_id, target copy, partner copies,
    all homo pairs found.
    """
    best = None
    for bio in bios:
        copies = build_biomolecule(chains, bio)
        tgt_copies = [c for c in copies if c["auth"] == target]
        if not tgt_copies:
            continue
        pairs = []
        partner_map = collections.defaultdict(list)  # id(tgt copy) -> partners
        for tc in tgt_copies:
            for c in copies:
                if c is tc:
                    continue
                key = (pdb_code, tc["auth"], c["auth"])
                ident = 1.0 if tc["auth"] == c["auth"] else seq_identity(tc["seq"], c["seq"], key)
                if ident < 0.95:
                    continue
                d = min_contact(tc["xyz"], c["xyz"])
                if d < 5.0:
                    pairs.append((tc["copy_id"], tc["auth"], c["copy_id"], c["auth"], d, ident))
                    partner_map[id(tc)].append((d, c))
        if not pairs:
            continue
        # Prefer the copy with auth id (identity copy), then most partners, then closest.
        def rank(tc):
            is_auth = 1 if tc["copy_id"] == tc["auth"] else 0
            return (is_auth, len(partner_map[id(tc)]))
        tc = max(tgt_copies, key=rank)
        score = (len(partner_map[id(tc)]), -min(d for d, _ in partner_map[id(tc)]))
        if best is None or score > best["score"]:
            best = {"bio_id": bio["id"], "target_copy": tc,
                    "partners": [c for _, c in sorted(partner_map[id(tc)], key=lambda x: x[0])],
                    "pairs": pairs, "score": score}
    return best


def assembly_copies(best, cap=4):
    """Target copy plus nearest homo partners, transitively contacting, capped."""
    chosen = [best["target_copy"]]
    remaining = list(best["partners"])
    while len(chosen) < cap and remaining:
        # pick the remaining partner with the shortest contact to any chosen copy
        best_pair = None
        for c in remaining:
            for inc in chosen:
                d = min_contact(inc["xyz"], c["xyz"])
                if d < 5.0 and (best_pair is None or d < best_pair[0]):
                    best_pair = (d, c)
        if best_pair is None:
            break
        chosen.append(best_pair[1])
        remaining.remove(best_pair[1])
    return chosen


def full_assembly_copies(chains, bios, bio_id, target, cap=4):
    """Full REMARK 350 biological unit containing the target, capped at 4 chains.

    This is a sensitivity analysis: it includes the heteromeric SKEMPI binding
    partner, which the homo-only assembly deliberately excludes.
    """
    bio = next((b for b in bios if b["id"] == bio_id), None)
    if bio is None:
        return None
    copies = build_biomolecule(chains, bio)
    tcs = [c for c in copies if c["auth"] == target]
    if not tcs:
        return None
    tc = next((c for c in tcs if c["copy_id"] == c["auth"]), tcs[0])
    others = [c for c in copies if c is not tc]
    others.sort(key=lambda c: min_contact(tc["xyz"], c["xyz"]))
    return [tc] + others[:cap - 1]


# ----------------------------------------------------------------------------
# Mutation mapping / input export
# ----------------------------------------------------------------------------

def map_mutations_to_chain(muts, code, target, chains):
    """Return (mapped, excluded) for single mutations on `target`."""
    c = chains.get(target)
    mapped, excluded = [], collections.Counter()
    if c is None:
        return mapped, excluded
    have = {r[:2] for r in c["residues"]}
    by_key = {(r[0], r[1]): r[2] for r in c["residues"]}
    for m in muts:
        if m["pdb"] != code or m["chain"] != target:
            continue
        k = (m["resnum"], m["icode"])
        if k not in have:
            excluded["residue_not_resolved"] += 1
            continue
        resname = by_key[k]
        observed = AA3.get(resname, "X")
        if observed != m["wt"]:
            excluded["wt_mismatch"] += 1
            continue
        mapped.append(m)
    return mapped, excluded


def choose_chain_ids(copies, target_auth):
    """Target copy gets its auth chain id; others get unused ids."""
    used = {target_auth}
    ids = {id(copies[0]): target_auth}
    for c in copies[1:]:
        if c["auth"] not in used:
            ids[id(c)] = c["auth"]
            used.add(c["auth"])
        else:
            newid = next(x for x in CHAIN_ORDER if x not in used)
            ids[id(c)] = newid
            used.add(newid)
    return ids


def write_input(path, copies, target_auth):
    """Write selected copies as ATOM-only PDB. Target copy keeps auth id + numbering."""
    ids = choose_chain_ids(copies, target_auth)
    # order chains by ProteinMPNN's scan order
    ordered = sorted(copies, key=lambda c: CHAIN_ORDER.index(ids[id(c)]))
    # iterate source lines per auth chain, in original PDB order
    src_lines = collections.defaultdict(list)
    src = os.path.join(PDBDIR, copies[0].get("pdb", "") + ".pdb")
    for c in copies:
        c["_lines"] = []
    auth_to_copies = collections.defaultdict(list)
    for c in copies:
        auth_to_copies[c["auth"]].append(c)
    for line in iter_atom_lines(src):
        auth = line[21]
        for c in auth_to_copies.get(auth, []):
            if c["mat"] is None:
                newline = line
            else:
                x, y, z = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                m = c["mat"]
                xyz = m[:3, :3] @ np.array([x, y, z]) + m[:3, 3]
                newline = line[:21] + ids[id(c)] + line[22:30] + \
                    f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}" + line[54:]
            c["_lines"].append(newline)
    with open(path, "w") as out:
        for c in ordered:
            out.writelines(c["_lines"])
            out.write("TER\n")
        out.write("END\n")
    chainmap = []
    for c in ordered:
        chainmap.append({"exported_chain": ids[id(c)], "auth_chain": c["auth"],
                         "copy_id": c["copy_id"],
                         "transform": "identity" if c["mat"] is None else "biomt"})
    return chainmap


def proteinmpnn_position_order(pdb_path):
    """Position order exactly as ProteinMPNN's parse_PDB_biounits concatenates chains."""
    chains = collections.OrderedDict()
    for line in open(pdb_path):
        if not line.startswith("ATOM"):
            continue
        ch = line[21]
        num = int(line[22:26])
        icode = line[26]
        icode = icode if icode != " " else ""
        chains.setdefault(ch, set()).add((num, icode))
    order = []
    for ch in sorted(chains, key=lambda c: CHAIN_ORDER.index(c) if c in CHAIN_ORDER else 999):
        residues = chains[ch]
        nums = [n for n, _ in residues]
        for n in range(min(nums), max(nums) + 1):
            icodes = sorted(ic for nn, ic in residues if nn == n)
            if not icodes:
                order.append((ch, n, None))   # GAP inserted by ProteinMPNN
            else:
                for ic in icodes:
                    order.append((ch, n, ic))
    return order


# ----------------------------------------------------------------------------
# Stage: prep
# ----------------------------------------------------------------------------

def stage_prep():
    os.makedirs(INPUTS, exist_ok=True)
    os.makedirs(NPZDIR, exist_ok=True)
    os.makedirs(os.path.dirname(HOMO_LOG), exist_ok=True)
    rows, muts, codes, meta = load_skempi()
    n_missing, ok, fail = download_pdbs(codes)
    print(f"[prep] SKEMPI rows={meta['skempi_rows_total']} codes={len(codes)} "
          f"single_muts={len(muts)} downloaded_new={ok} failed={fail}")

    # group mutations by PDB
    mut_by_pdb = collections.defaultdict(list)
    for m in muts:
        mut_by_pdb[m["pdb"]].append(m)

    homo_log = open(HOMO_LOG, "w")
    homo_log.write("pdb\ttarget_auth\tbio_id\ttarget_copy\tpartner_copy\tpartner_auth\t"
                   "seq_len\tidentity\tmin_heavy_atom_dist_A\tseq_target\tseq_partner\n")
    prep = open(PREP_LOG, "w")
    prep.write("pdb\tstatus\ttarget_chain\tbio_id\tn_assembly_chains\tn_cor_rim_mapped\t"
               "n_all_mapped\treason\n")

    cand = []
    counts = collections.Counter()
    for code in codes:
        pdb_path = os.path.join(PDBDIR, code + ".pdb")
        if not os.path.exists(pdb_path):
            counts["pdb_missing"] += 1
            continue
        try:
            chains = parse_pdb(pdb_path)
        except Exception as exc:  # noqa: BLE001
            counts["pdb_parse_fail"] += 1
            prep.write(f"{code}\tparse_fail\t\t\t\t\t\t{exc}\n")
            continue
        bios = parse_remark350(pdb_path)
        if not bios:
            counts["no_remark350_asu_fallback"] += 1
            bios = [{"id": 0, "groups": [{"chains": "".join(chains), "mats": {1: np.eye(4)}}]}]
        mutated_chains = sorted({m["chain"] for m in mut_by_pdb.get(code, [])})
        best = None
        for target in mutated_chains:
            ctx = homo_partners_for(code, chains, bios, target)
            if ctx is None:
                continue
            asm = assembly_copies(ctx)[:4]
            mapped, excl = map_mutations_to_chain(mut_by_pdb[code], code, target, chains)
            n_cor_rim = sum(1 for m in mapped if m["location"] in ("COR", "RIM"))
            n_all = len(mapped)
            key = (n_cor_rim, n_all)
            if best is None or key > best["key"]:
                best = {"code": code, "target": target, "ctx": ctx, "asm": asm,
                        "mapped": mapped, "excluded": excl, "key": key,
                        "n_cor_rim": n_cor_rim, "n_all": n_all}
        if best is None:
            counts["no_homo_context_for_mutated_chain"] += 1
            prep.write(f"{code}\tno_homo_context\t\t\t\t\t\t\n")
            continue
        counts["homo_context_found"] += 1
        # log all homo pairs for this target's chosen biological unit
        for (c1, a1, c2, a2, d, ident) in best["ctx"]["pairs"]:
            tc = best["ctx"]["target_copy"]
            if c1 == tc["copy_id"]:
                pc = next(c for c in best["ctx"]["partners"] if c["copy_id"] == c2)
                homo_log.write(f"{code}\t{best['target']}\t{best['ctx']['bio_id']}\t{c1}\t"
                               f"{c2}\t{a2}\t{len(tc['seq'])}\t{ident:.3f}\t{d:.2f}\t"
                               f"{tc['seq']}\t{pc['seq']}\n")
        status = "candidate" if best["n_cor_rim"] >= MIN_COR_RIM else "below_min_mutations"
        prep.write(f"{code}\t{status}\t{best['target']}\t{best['ctx']['bio_id']}\t"
                   f"{len(best['asm'])}\t{best['n_cor_rim']}\t{best['n_all']}\t"
                   f"{dict(best['excluded'])}\n")
        if best["n_cor_rim"] >= MIN_COR_RIM:
            cand.append(best)

    homo_log.close()
    cand.sort(key=lambda b: (-b["n_cor_rim"], -b["n_all"], b["code"]))
    selected = cand[:MAX_STRUCTURES]
    print(f"[prep] homo context found for {counts['homo_context_found']} PDBs; "
          f"candidates with >= {MIN_COR_RIM} mapped COR/RIM: {len(cand)}; "
          f"selected {len(selected)}")

    manifest_rows = []
    for b in selected:
        code, target = b["code"], b["target"]
        asm_src = [dict(c, pdb=code) for c in b["asm"]]
        tgt_src = [dict(b["ctx"]["target_copy"], pdb=code)]
        asm_pdb = os.path.join(INPUTS, f"{code}_assembly.pdb")
        single_pdb = os.path.join(INPUTS, f"{code}_single.pdb")
        cmap = write_input(asm_pdb, asm_src, target)
        write_input(single_pdb, tgt_src, target)
        full_src = None
        full_pdb = os.path.join(INPUTS, f"{code}_full.pdb")
        full_chains = ""
        full_residues = ""
        chains_asu = parse_pdb(os.path.join(PDBDIR, code + ".pdb"))
        bios_asu = parse_remark350(os.path.join(PDBDIR, code + ".pdb"))
        fc = full_assembly_copies(chains_asu, bios_asu, b["ctx"]["bio_id"], target)
        if fc is not None:
            full_src = [dict(c, pdb=code) for c in fc]
            fmap = write_input(full_pdb, full_src, target)
            full_chains = "".join(r["exported_chain"] for r in
                                  sorted(fmap, key=lambda r: CHAIN_ORDER.index(r["exported_chain"])))
            full_residues = len(proteinmpnn_position_order(full_pdb))
        # chain map file used only for the record
        with open(os.path.join(INPUTS, f"{code}.chainmap.tsv"), "w") as fh:
            fh.write("exported_chain\tauth_chain\tcopy_id\ttransform\n")
            for r in cmap:
                fh.write(f"{r['exported_chain']}\t{r['auth_chain']}\t{r['copy_id']}\t{r['transform']}\n")
        meta_row = {
            "pdb": code, "target_chain": target, "bio_id": b["ctx"]["bio_id"],
            "assembly_chains": "".join(r["exported_chain"] for r in
                                       sorted(cmap, key=lambda r: CHAIN_ORDER.index(r["exported_chain"]))),
            "n_assembly_chains": len(cmap),
            "n_assembly_residues": len(proteinmpnn_position_order(asm_pdb)),
            "n_single_residues": len(proteinmpnn_position_order(single_pdb)),
            "full_chains": full_chains,
            "n_full_residues": full_residues,
            "n_cor_rim_mapped": b["n_cor_rim"], "n_all_mapped": b["n_all"],
            "mutations": b["mapped"],
        }
        with open(os.path.join(INPUTS, code + "_meta.json"), "w") as fh:
            json.dump(meta_row, fh)
        manifest_rows.append(meta_row)

    with open(MANIFEST, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["pdb", "target_chain", "bio_id", "assembly_chains",
                    "n_assembly_chains", "n_assembly_residues", "n_single_residues",
                    "full_chains", "n_full_residues", "n_cor_rim_mapped", "n_all_mapped"])
        for r in manifest_rows:
            w.writerow([r["pdb"], r["target_chain"], r["bio_id"], r["assembly_chains"],
                        r["n_assembly_chains"], r["n_assembly_residues"],
                        r["n_single_residues"], r["full_chains"], r["n_full_residues"],
                        r["n_cor_rim_mapped"], r["n_all_mapped"]])
    prep.write(f"# selected={len(selected)} of candidates={len(cand)}\n")
    prep.close()

    summary = {
        "meta": meta,
        "counts": dict(counts),
        "n_candidates_ge_min": len(cand),
        "n_selected": len(selected),
        "n_assembly_residues": {r["pdb"]: r["n_assembly_residues"] for r in manifest_rows},
    }
    with open(os.path.join(INPUTS, "prep_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[prep] manifest -> {MANIFEST}")


# ----------------------------------------------------------------------------
# Stage: MPNN
# ----------------------------------------------------------------------------

def run_mpnn_one(pdb_path, outdir):
    cmd = [PY, ENTRY,
           "--pdb_path", pdb_path,
           "--out_folder", outdir,
           "--conditional_probs_only", "1",
           "--batch_size", "1",
           "--model_name", MODEL_NAME,
           "--path_to_model_weights", WEIGHTS,
           "--seed", "37"]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    ok = proc.returncode == 0 and "OutOfMemoryError" not in proc.stderr
    return ok, dt, (proc.stderr or "")[-500:]


def under_gpu_wrapper():
    """True when the GPU lock file descriptor is inherited."""
    try:
        return os.path.realpath("/proc/self/fd/9") == os.path.realpath(GPU_LOCK)
    except OSError:
        return False


def stage_mpnn():
    if not under_gpu_wrapper():
        raise SystemExit(
            "[mpnn] GPU lock not held. Run inside a wrapper that holds fd 9 on "
            "$QUATPACK_GPU_LOCK (default /tmp/quatpack_gpu.lock).")
    os.makedirs(RAW_NPZ, exist_ok=True)
    os.makedirs(os.path.dirname(MPNN_LOG), exist_ok=True)
    if not os.path.exists(MANIFEST):
        raise SystemExit("run --stage prep first")
    rows = list(csv.DictReader(open(MANIFEST), delimiter="\t"))
    new_log = not os.path.exists(MPNN_LOG)
    log = open(MPNN_LOG, "a", newline="")
    lw = csv.writer(log, delimiter="\t")
    if new_log:
        lw.writerow(["pdb", "kind", "residues", "seconds", "status", "note"])
    done = skipped = failed = 0
    for r in rows:
        code = r["pdb"]
        for kind, pdbf, npzf in [
            ("assembly", f"{code}_assembly.pdb", f"{code}_assembly.npz"),
            ("full", f"{code}_full.pdb", f"{code}_full.npz"),
            ("single", f"{code}_single.pdb", f"{code}_single.npz"),
        ]:
            dst = os.path.join(NPZDIR, npzf)
            if os.path.exists(dst):
                skipped += 1
                continue
            src = os.path.join(INPUTS, pdbf)
            if not os.path.exists(src):
                failed += 1
                lw.writerow([code, kind, "", "", "missing_input", ""])
                continue
            ok, dt, note = run_mpnn_one(src, RAW_NPZ)
            produced = os.path.join(RAW_NPZ, "conditional_probs_only", npzf)
            if ok and os.path.exists(produced):
                os.replace(produced, dst)
                done += 1
                status = "ok"
            else:
                failed += 1
                status = "fail"
                if ok:
                    note = "npz missing after run"
            lw.writerow([code, kind, r["n_assembly_residues"] if kind == "assembly"
                         else r["n_full_residues"] if kind == "full"
                         else r["n_single_residues"], round(dt, 1), status,
                         note.replace("\n", " ")])
            log.flush()
            print(f"[mpnn] {code} {kind}: {status} {dt:.1f}s {note[:120]}")
    log.close()
    print(f"[mpnn] done={done} skipped={skipped} failed={failed}")


# ----------------------------------------------------------------------------
# Stage: analyze
# ----------------------------------------------------------------------------

def load_npz_scores(npz_path):
    d = np.load(npz_path)
    logp = d["log_p"]
    if logp.ndim == 3:
        logp = logp[0]
    mask = d["mask"].astype(bool)
    S = d["S"]
    design = d["design_mask"].astype(bool) if "design_mask" in d else mask
    return logp, mask, S, design


def delta_logp(npz_path, pdb_path, muts, target_chain):
    """[(mutation, delta_logp or None, reason)] for target-chain mutations."""
    order = proteinmpnn_position_order(pdb_path)
    logp, mask, S, design = load_npz_scores(npz_path)
    if len(order) != logp.shape[0]:
        raise RuntimeError(f"{npz_path}: position mismatch {len(order)} vs {logp.shape[0]}")
    pos = {}
    for i, (ch, num, ic) in enumerate(order):
        if ic is not None:
            pos[(ch, num, ic)] = i
    out = []
    for m in muts:
        key = (target_chain, m["resnum"], m["icode"])
        i = pos.get(key)
        if i is None:
            out.append((m, None, "position_not_in_order"))
            continue
        if not mask[i] or not design[i]:
            out.append((m, None, "position_masked"))
            continue
        wt_i = AA.index(m["wt"])
        mut_i = AA.index(m["mut"])
        if int(S[i]) != wt_i:
            out.append((m, None, f"npz_wt_mismatch:{AA[int(S[i])]}"))
            continue
        base = float(logp[i, wt_i])
        out.append((m, float(logp[i, mut_i] - base), "ok"))
    return out


def holdout_components(codes):
    """Connected components of PDB codes sharing a Hold_out_proteins PDB list.

    The column mixes PDB_chain tokens with protein-class labels (Pr/PI, AB/AG,
    TCR/pMHC). The class labels span non-homologous proteins (Pr/PI alone
    contains bovine chymotrypsin, bovine trypsin and subtilisin), so only the
    PDB tokens are used for redundancy grouping.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Use every raw row: a hold-out group can be named by a PDB that is not
    # itself in the selected manifest (1KTZ and 2B0U are linked through 3B4V).
    raw = list(csv.DictReader(open(SKEMPI), delimiter=";"))
    for r in raw:
        code = r["#Pdb"].split("_")[0]
        find(code)
        # One Hold_out_proteins cell can list several PDB_chain tokens separated
        # by commas; they are all in the same redundant family, and the entry's
        # own code belongs to that family even when it is not listed itself.
        pdb_codes = PDB_TOKEN_RE.findall(r["Hold_out_proteins"])
        for c in pdb_codes:
            find(c)
            union(code, c)
        for c in pdb_codes[1:]:
            union(pdb_codes[0], c)
    return {c: find(c) for c in codes}


def _target_seq(pdb, chain):
    path = os.path.join(INPUTS, f"{pdb}_assembly.pdb")
    out, seen = [], set()
    for line in open(path):
        if not line.startswith("ATOM") or line[21] != chain:
            continue
        key = line[22:27]
        if key in seen:
            continue
        seen.add(key)
        out.append(AA3.get(line[17:20].strip(), "X"))
    return "".join(out)


def merge_identity_components(comp, codes, min_ident=0.30):
    """Merge components whose mutated target chains share >=30% identity.

    The Hold_out_proteins tokens do not cover every duplicated protein: BPTI
    is the mutated target of both 1CBW and 2FTL, but those two entries are not
    linked by any hold-out group. Identity clustering of the mutated chains
    removes that duplication and matches the 30% identity sampling unit used
    for the homo-oligomer dataset.
    """
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    seqs = {}
    for c in codes:
        meta = json.load(open(os.path.join(INPUTS, c + "_meta.json")))
        seqs[c] = _target_seq(c, meta["target_chain"])

    def ident(a, b):
        aln = aligner.align(a, b)[0]
        matches = sum(1 for (a0, a1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1])
                      for k in range(a1 - a0) if a[a0 + k] == b[b0 + k])
        return matches / max(len(a), len(b), 1)

    parent = {c: c for c in codes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    buckets = collections.defaultdict(list)
    for c in codes:
        buckets[comp[c]].append(c)
    for members in buckets.values():
        for m in members[1:]:
            union(members[0], m)
    for i, a in enumerate(codes):
        for b in codes[i + 1:]:
            if ident(seqs[a], seqs[b]) >= min_ident:
                union(a, b)
    return {c: find(c) for c in codes}


def rho_block(rows, value_field):
    xs = [r["ddG_bind"] for r in rows]
    ys = [r[value_field] for r in rows]
    if len(rows) < MIN_N_FOR_RHO:
        return {"n": len(rows), "spearman_rho": None, "p_value": None,
                "note": f"n < {MIN_N_FOR_RHO}; no correlation computed"}
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return {"n": len(rows), "spearman_rho": None, "p_value": None,
                "note": "constant vector"}
    rho, p = spearmanr(xs, ys)
    return {"n": len(rows), "spearman_rho": float(rho), "p_value": float(p)}


def stats_for(rows):
    out = {}
    for cls, names in [("COR", {"COR"}), ("RIM_SUR", {"RIM", "SUR"}),
                       ("RIM", {"RIM"}), ("SUR", {"SUR"})]:
        sub = [r for r in rows if r["location"] in names]
        full_sub = [r for r in sub if r.get("predicted_assembly_full") is not None]
        out[cls] = {
            "assembly": rho_block(sub, "predicted_assembly"),
            "single": rho_block(sub, "predicted_single"),
            "assembly_full": rho_block(full_sub, "predicted_assembly_full"),
        }
    return out


def stage_analyze():
    if not os.path.exists(MANIFEST):
        raise SystemExit("run --stage prep first")
    manifest = {r["pdb"]: r for r in csv.DictReader(open(MANIFEST), delimiter="\t")}
    all_rows = []
    skipped = collections.Counter()
    for code, mr in manifest.items():
        with open(os.path.join(INPUTS, code + "_meta.json")) as fh:
            meta = json.load(fh)
        muts = meta["mutations"]
        target = meta["target_chain"]
        asm_npz = os.path.join(NPZDIR, f"{code}_assembly.npz")
        full_npz = os.path.join(NPZDIR, f"{code}_full.npz")
        sgl_npz = os.path.join(NPZDIR, f"{code}_single.npz")
        if not (os.path.exists(asm_npz) and os.path.exists(sgl_npz)):
            skipped["missing_npz"] += 1
            continue
        try:
            a = delta_logp(asm_npz, os.path.join(INPUTS, f"{code}_assembly.pdb"), muts, target)
            s = delta_logp(sgl_npz, os.path.join(INPUTS, f"{code}_single.pdb"), muts, target)
            f = delta_logp(full_npz, os.path.join(INPUTS, f"{code}_full.pdb"), muts, target) \
                if os.path.exists(full_npz) else []
        except Exception as exc:  # noqa: BLE001
            skipped[f"parse:{str(exc)[:60]}"] += 1
            print(f"[analyze] skip {code}: {exc}")
            continue
        smap = {(m["resnum"], m["icode"], m["mut"]): (m, v, why) for m, v, why in s}
        fmap = {(m["resnum"], m["icode"], m["mut"]): (m, v, why) for m, v, why in f}
        for m, av, awhy in a:
            sv = smap.get((m["resnum"], m["icode"], m["mut"]))
            if sv is None:
                continue
            _, v, swhy = sv
            if av is None:
                skipped[f"assembly:{awhy}"] += 1
                continue
            if v is None:
                skipped[f"single:{swhy}"] += 1
                continue
            fv = fmap.get((m["resnum"], m["icode"], m["mut"]), (None, None, "no_full"))[1]
            all_rows.append({
                "pdb": code, "chain": m["chain"], "resnum": m["resnum"],
                "icode": m["icode"], "wt": m["wt"], "mut": m["mut"],
                "location": m["location"], "ddG_bind": m["ddG_bind"],
                "predicted_assembly": av, "predicted_single": v,
                "predicted_assembly_full": fv,
                "holdout_proteins": m["holdout_proteins"],
            })

    # repeated assays of the same mutation share one prediction vector but
    # carry different measured ddG values; keep one observation per mutation
    grouped = collections.OrderedDict()
    for r in all_rows:
        k = (r["pdb"], r["chain"], r["resnum"], r["icode"], r["wt"], r["mut"])
        grouped.setdefault(k, []).append(r)
    n_repeats_merged = sum(len(v) - 1 for v in grouped.values())
    deduped = []
    for rs in grouped.values():
        r = dict(rs[0])
        for fld in ("ddG_bind", "predicted_assembly", "predicted_single",
                    "predicted_assembly_full"):
            vals = [x[fld] for x in rs if x.get(fld) is not None]
            r[fld] = statistics.mean(vals) if vals else None
        deduped.append(r)
    all_rows = deduped

    # redundancy components
    comp = holdout_components(sorted(manifest))
    comp = merge_identity_components(comp, sorted(manifest))
    for r in all_rows:
        r["component"] = comp.get(r["pdb"], r["pdb"])
    # representative per component = PDB with most COR/RIM rows
    by_comp = collections.defaultdict(list)
    for r in all_rows:
        by_comp[r["component"]].append(r)
    reps = {}
    for c, rows in by_comp.items():
        per_pdb = collections.Counter(r["pdb"] for r in rows)
        cor_per = collections.Counter(r["pdb"] for r in rows if r["location"] in ("COR", "RIM"))
        rep = max(per_pdb, key=lambda p: (cor_per[p], per_pdb[p], p))
        reps[c] = rep
    dedup_rows = [r for r in all_rows if reps[r["component"]] == r["pdb"]]

    full_stats = stats_for(all_rows)
    dedup_stats = stats_for(dedup_rows)

    # write TSV
    os.makedirs(os.path.dirname(OUT_TSV), exist_ok=True)
    with open(OUT_TSV, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["pdb", "chain", "resnum", "icode", "wt", "mut", "location",
                    "ddG_bind", "predicted_assembly", "predicted_single",
                    "predicted_assembly_full", "holdout_component"])
        for r in sorted(all_rows, key=lambda r: (r["pdb"], r["chain"], r["resnum"], r["mut"])):
            fv = "" if r["predicted_assembly_full"] is None else f"{r['predicted_assembly_full']:.6f}"
            w.writerow([r["pdb"], r["chain"], r["resnum"], r["icode"], r["wt"], r["mut"],
                        r["location"], f"{r['ddG_bind']:.6f}",
                        f"{r['predicted_assembly']:.6f}", f"{r['predicted_single']:.6f}",
                        fv, r["component"]])

    n_cor = sum(1 for r in all_rows if r["location"] == "COR")
    n_rim = sum(1 for r in all_rows if r["location"] == "RIM")
    n_sur = sum(1 for r in all_rows if r["location"] == "SUR")
    n_rimsur = n_rim + n_sur
    n_cor_d = sum(1 for r in dedup_rows if r["location"] == "COR")
    n_rim_d = sum(1 for r in dedup_rows if r["location"] == "RIM")
    n_sur_d = sum(1 for r in dedup_rows if r["location"] == "SUR")
    n_rimsur_d = n_rim_d + n_sur_d

    _, _, _, meta0 = load_skempi()
    prep_summary = {}
    psum_path = os.path.join(INPUTS, "prep_summary.json")
    if os.path.exists(psum_path):
        prep_summary = json.load(open(psum_path))

    result = {
        "n_entries": len(manifest),
        "n_homo_pdbs": prep_summary.get("counts", {}).get("homo_context_found"),
        "n_homo_pdbs_any_biological_pair": prep_summary.get("counts", {}).get("homo_context_found"),
        "n_candidates_ge_min_cor_rim": prep_summary.get("n_candidates_ge_min"),
        "n_cor_rim_mutations_with_both_quantities": n_cor + n_rim,
        "n_cor_rim_sur_mutations_with_both_quantities": n_cor + n_rim + n_sur,
        "n_cor_mutations_with_both_quantities": n_cor,
        "n_rim_mutations_with_both_quantities": n_rim,
        "n_rim_sur_mutations_with_both_quantities": n_rimsur,
        "n_skempi_rows_total": meta0["skempi_rows_total"],
        "n_skempi_single_mutations": meta0["single_mutations_parsed"],
        "n_unique_pdb_codes": meta0["unique_pdb_codes"],
        "skempi_skip_counts": meta0["skip"],
        "n_mutations_with_both_quantities": len(all_rows),
        "n_repeated_assays_merged": n_repeats_merged,
        "n_pdb_in_tsv": len({r["pdb"] for r in all_rows}),
        "n_components_in_tsv": len({r["component"] for r in all_rows}),
        "n_pdb_after_dedup": len({r["pdb"] for r in dedup_rows}),
        "n_mutations_after_dedup": len(dedup_rows),
        "n_cor_after_dedup": n_cor_d,
        "n_rim_after_dedup": n_rim_d,
        "n_rim_sur_after_dedup": n_rimsur_d,
        "correlation_primary_deduplicated": dedup_stats,
        "correlation_secondary_full": full_stats,
        "note_assembly_inputs": (
            "assembly = target chain plus homo-oligomeric partner copies only; "
            "assembly_full = full REMARK 350 biological unit (target plus nearest chains, "
            "including the heteromeric SKEMPI binding partner), added as a sensitivity "
            "analysis because every SKEMPI measured interface is heteromeric"),
        "useful_n_cor_threshold": USEFUL_N_COR,
        "useful_n_cor_met_full": n_cor >= USEFUL_N_COR,
        "useful_n_cor_met_dedup": n_cor_d >= USEFUL_N_COR,
        "skipped": dict(skipped),
    }
    with open(OUT_JSON, "w") as fh:
        json.dump(result, fh, indent=2)

    print(f"[analyze] mutations with both quantities: {len(all_rows)} "
          f"(COR={n_cor}, RIM/SUR={n_rimsur}); dedup: {len(dedup_rows)} "
          f"(COR={n_cor_d}, RIM/SUR={n_rimsur_d})")
    for label, st in [("dedup", dedup_stats), ("full", full_stats)]:
        for cls in ("COR", "RIM_SUR"):
            print(f"  {label} {cls}: homo-asm {st[cls]['assembly']} | "
                  f"full-asm {st[cls]['assembly_full']} | single {st[cls]['single']}")
    print(f"[analyze] wrote {OUT_TSV} and {OUT_JSON}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prep", "mpnn", "analyze", "all"], default="all")
    args = ap.parse_args()
    if args.stage in ("prep", "all"):
        stage_prep()
    if args.stage in ("mpnn", "all"):
        stage_mpnn()
    if args.stage in ("analyze", "all"):
        stage_analyze()


if __name__ == "__main__":
    main()
