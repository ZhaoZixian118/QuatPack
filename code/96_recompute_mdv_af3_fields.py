#!/usr/bin/env python3
"""
96_recompute_mdv_af3_fields.py

Round 44 Workstream A1/A2: recompute the two AF3 confidence fields directly from the
saved AF3 model_0 files (no AF3 or PyRosetta rerun):

  A1. Interface PAE is the median over inter-chain heavy-atom contact pairs (<= 8.0 A,
      both directions), not the full Cartesian product of interface-union positions.
  A2. Biological-dimer (A+B) C-alpha Kabsch RMSD vs the homolog biological dimer
      (4IM0 for ggTBK1; 1AT3 dimer for mdvUL26), taking the minimum over both A/B mappings.

Updates results/mdv_vignette/{vignette_summary.json, vignette_summary_ul26.json,
vignette_summary_tbk1.json} atomically.  Uses the functions in
code/92_mdv_vignette_run_pipeline.py so full reruns produce identical fields.
"""
from __future__ import annotations

import importlib.util
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "results" / "mdv_vignette"
MANIFEST = ROOT / "data" / "mdv_vignette" / "targets_manifest.json"


def _load_mod92():
    spec = importlib.util.spec_from_file_location(
        "mdv92", str(ROOT / "code" / "92_mdv_vignette_run_pipeline.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _atomic_json_write(path: Path, obj: Dict[str, Any]) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


def _recompute_target(tid: str, tinfo: Dict[str, Any], af3: Dict[str, Any], mod92) -> Dict[str, Any]:
    work_pdb = SUMMARY_DIR / "work" / tid / f"{tid}_dimer.pdb"
    cif_glob = sorted((ROOT / "data" / "mdv_vignette" / "af3_outputs" / tid).glob("*_model_0.cif"))
    full_glob = sorted((ROOT / "data" / "mdv_vignette" / "af3_outputs" / tid).glob("*_full_data_0.json"))
    if not cif_glob or not full_glob or not work_pdb.exists():
        raise FileNotFoundError(f"missing AF3 model/full_data/dimer PDB for {tid}")
    full = json.loads(full_glob[0].read_text(encoding="utf-8"))
    pae = np.asarray(full["pae"], dtype=float)
    L = int(tinfo["monomer_length"])
    if pae.shape[0] < 2 * L or pae.shape[1] < 2 * L:
        raise ValueError(f"unexpected PAE shape {pae.shape} for {tid} (L={L})")

    pairs = mod92.get_interchain_contact_pairs(work_pdb, cutoff=8.0)
    if not pairs:
        raise RuntimeError(f"no inter-chain contact pairs for {tid}")
    idx_a = np.array([a - 1 for a, _ in pairs], dtype=int)
    idx_b = np.array([L + b - 1 for _, b in pairs], dtype=int)
    vals = np.concatenate([pae[idx_a, idx_b], pae[idx_b, idx_a]])
    contact_pae = round(float(np.median(vals)), 2)

    hom_cif = Path(tinfo["homolog_cif_path"])
    dimer = mod92.compute_homolog_dimer_ca_rmsd(work_pdb, tinfo["construct_sequence"], hom_cif)
    if not dimer:
        raise RuntimeError(f"dimer RMSD failed for {tid}")

    iptm = float(af3["iptm"])
    ptm = float(af3["ptm"])
    ranking_score = float(af3.get("ranking_score", round(0.8 * iptm + 0.2 * ptm, 3)))
    plddt = float(af3["interface_plddt_median"])
    n_iface = int(tinfo.get("n_interface_union", 1)) if "n_interface_union" in tinfo else 1
    # Keep the same tier logic as 92.evaluate_af3_gates
    if iptm < 0.47:
        tier = "Tier 4"
        rationale = f"ipTM={iptm:.2f} < 0.47 (low-confidence interface; requires experimental/template assembly)"
    elif iptm >= 0.80 and plddt >= 70.0 and contact_pae <= 5.0 and n_iface > 0:
        tier = "Tier 2"
        rationale = (
            f"High-confidence homodimer (ipTM={iptm:.2f} >= 0.80, "
            f"interface pLDDT={plddt:.1f} >= 70, "
            f"contact-pair inter-chain PAE={contact_pae:.2f} A <= 5.0 A)"
        )
    else:
        tier = "Tier 3"
        rationale = (
            f"Intermediate-confidence / local-contact-verified homodimer "
            f"(ipTM={iptm:.2f}, interface pLDDT={plddt:.1f}, "
            f"contact-pair inter-chain PAE={contact_pae:.2f} A; routed to Tier 3 per QuatPack §4.1)"
        )

    old_pae = af3.get("interface_pae_median_interface_union_A", af3.get("interface_pae_median_A"))
    new_af3 = dict(af3)
    new_af3.update({
        "iptm": round(iptm, 3),
        "ptm": round(ptm, 3),
        "ranking_score": round(ranking_score, 3),
        "interface_plddt_median": round(plddt, 2),
        "interface_pae_median_A": contact_pae,
        "interface_pae_median_interface_union_A": old_pae,
        "interface_pae_contact_pair_count": len(pairs),
        "interface_pae_definition": "median inter-chain PAE over heavy-atom contact pairs <= 8.0 A (both directions)",
        "homolog_ca_rmsd_A": af3.get("homolog_ca_rmsd_A"),
        "homolog_dimer_ca_rmsd_A": dimer["homolog_dimer_ca_rmsd_A"],
        "homolog_dimer_mapping": dimer["mapping"],
        "homolog_dimer_n_aligned_ca_pairs": dimer["n_aligned_ca_pairs"],
        "assigned_tier": tier,
        "tier_rationale": rationale,
    })
    print(
        f"[{tid}] PAE union={old_pae} -> contact-pair={contact_pae} (pairs={len(pairs)}); "
        f"dimer RMSD={dimer['homolog_dimer_ca_rmsd_A']} A ({dimer['mapping']}); "
        f"{af3.get('assigned_tier')} -> {tier}"
    )
    return new_af3


def main() -> int:
    mod92 = _load_mod92()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    files = {
        "canonical": SUMMARY_DIR / "vignette_summary.json",
        "ul26": SUMMARY_DIR / "vignette_summary_ul26.json",
        "tbk1": SUMMARY_DIR / "vignette_summary_tbk1.json",
    }
    docs = {k: json.loads(v.read_text(encoding="utf-8")) for k, v in files.items()}
    for tid, tinfo in manifest["targets"].items():
        af3 = docs["canonical"]["targets"][tid]["af3"]
        new_af3 = _recompute_target(tid, tinfo, af3, mod92)
        docs["canonical"]["targets"][tid]["af3"] = new_af3
        for k in ("ul26", "tbk1"):
            if tid in docs[k]["targets"]:
                docs[k]["targets"][tid]["af3"] = dict(new_af3)
    for k, path in files.items():
        _atomic_json_write(path, docs[k])
    print("updated:", ", ".join(str(p) for p in files.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
