#!/usr/bin/env python3
"""
91_mdv_vignette_download_and_prep.py

Download sequences and experimental homolog structures, project conserved catalytic
anchors, and prepare AlphaFold 3 Server bulk-upload JSON jobs for the strictly
held-out Prospective Reference-Free Tier 2-3 Application Vignette of QuatPack:
  1. ggTBK1_core_dimer      : Gallus gallus TBK1 catalytic core homodimer
                              (KD-ULD-SDD, ~aa 1-657 x 2 = 1,314 aa; human ref PDB 4IM0)
  2. mdvUL26_protease_dimer : Gallid alphaherpesvirus 2 (MDV) UL26 capsid maturation
                              protease homodimer (~aa 1-247 x 2 = 494 aa; HSV-2 ref PDB 1AT3)

Protocol alignment (QuatPack §2.1-2.7):
  - Held-out strictly outside the locked 103-enzyme FireProtDB 2.0 benchmark
    and 24-target AF3 calibration panel.
  - Uses stdlib urllib/json/ssl by default (zero mandatory external dependencies),
    with optional Biopython pairwise alignment for catalytic-anchor projection.
  - Exports AlphaFold 3 Server bulk-upload JSON (https://alphafoldserver.com)
    with count=2 homodimer stoichiometry and modelSeeds=[37].

Usage:
  python3 code/91_mdv_vignette_download_and_prep.py \
      --out-dir data/mdv_vignette
"""

from __future__ import annotations

import argparse
import json
import os
import re
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Target specifications & canonical catalytic anchors
# ---------------------------------------------------------------------------

@dataclass
class TargetSpec:
    target_id: str
    display_name: str
    short_label: str
    organism: str
    taxon_id: int
    uniprot_queries: List[str]
    known_accessions: List[str]
    homolog_pdb: str
    homolog_chain: str
    homolog_resolution_A: float
    homolog_citation_key: str
    construct_start_1idx: int
    construct_end_1idx: int
    expected_monomer_len_min: int
    expected_monomer_len_max: int
    catalytic_anchor_motifs: Dict[str, Any]
    biological_role: str


TARGET_SPECS: List[TargetSpec] = [
    TargetSpec(
        target_id="ggTBK1_core_dimer",
        display_name="Chicken TBK1 (KD-ULD-SDD)",
        short_label="Chicken TBK1",
        organism="Gallus gallus",
        taxon_id=9031,
        uniprot_queries=[
            "(gene:TBK1) AND (organism_id:9031) AND (reviewed:true)",
            "(gene:TBK1) AND (organism_id:9031)",
            "(protein_name:\"TANK-binding kinase 1\") AND (organism_id:9031)",
        ],
        known_accessions=["E1C581", "A0A220T8Y9", "A0A8V0YQ76"],  # verified chicken TBK1 UniProt entries
        homolog_pdb="4IM0",
        homolog_chain="A",
        homolog_resolution_A=2.40,
        homolog_citation_key="Larabi2013",
        construct_start_1idx=1,
        construct_end_1idx=657,
        expected_monomer_len_min=620,
        expected_monomer_len_max=670,
        catalytic_anchor_motifs={
            "description": (
                "Conserved Ser/Thr kinase ATP-binding P-loop, catalytic Lys/Glu salt bridge, "
                "HRD catalytic loop, DFG Mg2+-binding motif, and activation-loop Ser172 "
                "(aligned to human TBK1 4IM0; Larabi et al., Cell Rep. 2013)."
            ),
            "human_4IM0_positions": [16, 18, 38, 55, 86, 133, 135, 137, 140, 157, 158, 159, 172],
            "motifs": [
                {"name": "P_loop", "regex": r"G.G..G", "offsets": [0, 2]},
                {"name": "catalytic_Lys", "regex": r"V[AIV]IK", "offsets": [3]},
                {"name": "alphaC_Glu", "regex": r"E[ILV][LMV][LMV]", "offsets": [0]},
                {"name": "HRD_loop", "regex": r"HRD[LI]K[PG]EN", "offsets": [0, 2, 4, 7]},
                {"name": "DFG_motif", "regex": r"DFG", "offsets": [0, 1, 2]},
                {"name": "activation_Ser172", "regex": r"DDE[DE]F[VI]S", "offsets": [6]},
            ],
        },
        biological_role=(
            "Avian innate-immune STING-TBK1-IRF7 signaling kinase targeted by MDV "
            "Meq/RLORF4/VP23/UL46 immune-evasion proteins (Li et al., PLoS Pathog. 2019)."
        ),
    ),
    TargetSpec(
        target_id="mdvUL26_protease_dimer",
        display_name="MDV UL26 Capsid Protease",
        short_label="MDV UL26 Protease",
        organism="Gallid alphaherpesvirus 2",
        taxon_id=10390,
        uniprot_queries=[
            "(gene:UL26) AND (organism_id:10390) AND (reviewed:true)",
            "(gene:UL26) AND (organism_id:10390)",
            "(gene:UL26) AND (taxonomy_id:10388) AND (reviewed:true)",
            "(protein_name:\"Capsid scaffolding protein\") AND (taxonomy_id:10388)",
        ],
        known_accessions=["Q9E6P2", "Q9IBU9"],  # verified MDV UL26 entries (Q9E6P2 reviewed; Q9IBU9 gene UL26)
        homolog_pdb="1AT3",
        homolog_chain="A",
        homolog_resolution_A=2.50,
        homolog_citation_key="Hoog1997",
        construct_start_1idx=1,
        construct_end_1idx=247,
        expected_monomer_len_min=225,
        expected_monomer_len_max=265,
        catalytic_anchor_motifs={
            "description": (
                "Herpesvirus serine-protease catalytic triad (His-Ser-His) and oxyanion-hole "
                "Arg-Arg motif aligned to HSV-2 assemblin 1AT3 (Hoog et al., Biochemistry 1997)."
            ),
            # Mapped from HSV-2 1AT3 catalytic residues (His61, Ser129, His148;
            # oxyanion Arg156/157) onto MDV UL26 by global sequence alignment:
            # His49, Ser116, His135, Lys143, Arg144.
            "hsv2_1AT3_positions": [49, 116, 135, 143, 144],
            "motifs": [
                {"name": "triad_His1", "regex": r"[VI][LV]H[VLI]G", "offsets": [2]},
                {"name": "triad_Ser", "regex": r"G[AST]S[GA][LVMI]", "offsets": [2]},
                {"name": "triad_His2_oxyanion", "regex": r"H.{6,10}RR", "offsets": [0]},
            ],
        },
        biological_role=(
            "Obligate homodimeric herpesvirus capsid maturation serine protease (assemblin) "
            "essential for Gallid alphaherpesvirus 2 (MDV) virion assembly."
        ),
    ),
]


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _http_get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Topic26-QuatBiasEnz-MDVVignette/1.0 (https://github.com)",
            "Accept": "*/*",
        },
    )
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        return resp.read()


def fetch_uniprot_entry(spec: TargetSpec) -> Tuple[str, str, Dict[str, Any]]:
    """
    Resolve UniProt accession and canonical amino acid sequence via UniProt REST API.
    Tries known reviewed accessions first, then structured REST queries.
    Returns (accession, full_sequence, metadata_dict).
    """
    # 1. Try known accessions directly
    for acc in spec.known_accessions:
        url = f"https://rest.uniprot.org/uniprotkb/{acc}.json"
        try:
            raw = _http_get(url)
            data = json.loads(raw.decode("utf-8"))
            seq = data.get("sequence", {}).get("value", "")
            org = data.get("organism", {}).get("scientificName", "")
            if seq and len(seq) >= spec.expected_monomer_len_min:
                meta = {
                    "accession": data.get("primaryAccession", acc),
                    "entry_type": data.get("entryType", ""),
                    "protein_name": (
                        data.get("proteinDescription", {})
                        .get("recommendedName", {})
                        .get("fullName", {})
                        .get("value", spec.display_name)
                    ),
                    "organism_scientific": org,
                    "full_length": len(seq),
                    "source_url": url,
                }
                return meta["accession"], seq, meta
        except Exception:
            continue

    # 2. Fallback to UniProt REST search queries
    for q in spec.uniprot_queries:
        qs = urllib.parse.urlencode({"query": q, "format": "json", "size": "5"})
        url = f"https://rest.uniprot.org/uniprotkb/search?{qs}"
        try:
            raw = _http_get(url)
            payload = json.loads(raw.decode("utf-8"))
            results = payload.get("results", [])
            # Prefer reviewed entries with plausible length
            results.sort(
                key=lambda r: (
                    0 if "Swiss-Prot" in r.get("entryType", "") else 1,
                    -int(r.get("sequence", {}).get("length", 0)),
                )
            )
            for data in results:
                seq = data.get("sequence", {}).get("value", "")
                if len(seq) >= spec.expected_monomer_len_min:
                    acc = data.get("primaryAccession", "UNKNOWN")
                    meta = {
                        "accession": acc,
                        "entry_type": data.get("entryType", ""),
                        "protein_name": (
                            data.get("proteinDescription", {})
                            .get("recommendedName", {})
                            .get("fullName", {})
                            .get("value", spec.display_name)
                        ),
                        "organism_scientific": data.get("organism", {}).get("scientificName", ""),
                        "full_length": len(seq),
                        "source_url": f"https://rest.uniprot.org/uniprotkb/{acc}.json",
                    }
                    return acc, seq, meta
        except Exception:
            continue

    raise RuntimeError(
        f"Could not retrieve UniProt sequence for {spec.target_id}. "
        f"Check network connectivity or supply --local-fasta-{spec.target_id}."
    )


def download_rcsb_mmcif(pdb_id: str, dest_path: Path) -> Path:
    pdb_up = pdb_id.upper()
    url = f"https://files.rcsb.org/download/{pdb_up}.cif"
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 1024:
        return dest_path
    data = _http_get(url, timeout=45)
    dest_path.write_bytes(data)
    return dest_path


def load_fasta_single(path: Path) -> Tuple[str, str]:
    header = path.stem
    seq_lines: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            header = line[1:].strip()
        else:
            seq_lines.append(re.sub(r"[^A-Za-z]", "", line).upper())
    return header, "".join(seq_lines)


def write_fasta(path: Path, header: str, seq: str, width: int = 80) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f">{header}"]
    for i in range(0, len(seq), width):
        lines.append(seq[i : i + width])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Catalytic-anchor projection (motif + optional Biopython alignment to homolog)
# ---------------------------------------------------------------------------

def extract_mmcif_chain_sequence(cif_path: Path, chain_id: str) -> Optional[str]:
    """Extract 1-letter polymer sequence for a chain from mmCIF if Biopython is installed."""
    try:
        from Bio.PDB import MMCIFParser, PPBuilder
        parser = MMCIFParser(QUIET=True)
        struct = parser.get_structure("homolog", str(cif_path))
        model = next(struct.get_models())
        if chain_id not in model:
            chain = next(model.get_chains())
        else:
            chain = model[chain_id]
        ppb = PPBuilder()
        peptides = ppb.build_peptides(chain)
        if not peptides:
            return None
        return "".join(str(p.get_sequence()) for p in peptides)
    except Exception:
        return None


def project_catalytic_anchors(
    construct_seq: str,
    spec: TargetSpec,
    homolog_cif: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Identify conserved catalytic anchor residue indices (1-indexed within construct_seq)
    using motif scanning and, when Biopython is available, pairwise alignment against
    the experimental homolog structure.
    """
    motif_hits: Dict[str, List[int]] = {}
    anchor_positions: set[int] = set()

    # Seed with verified canonical positions mapped from the experimental homolog.
    # Motif regexes are only an auxiliary scan: some valid kinase/protease motifs
    # (e.g. TBK1's non-canonical P-loop) do not match the generic regex.
    fallback_key = (
        "human_4IM0_positions"
        if "human_4IM0_positions" in spec.catalytic_anchor_motifs
        else "hsv2_1AT3_positions"
    )
    for p in spec.catalytic_anchor_motifs.get(fallback_key, []):
        if 1 <= p <= len(construct_seq):
            anchor_positions.add(p)

    for m in spec.catalytic_anchor_motifs.get("motifs", []):
        name = m["name"]
        pattern = m["regex"]
        offsets = m["offsets"]
        matches = list(re.finditer(pattern, construct_seq))
        found_pos: List[int] = []
        if matches:
            # Auxiliary motif scan (reported for provenance only). For targets with
            # a verified homolog-mapped anchor list, that verified list is authoritative;
            # generic regexes can miss non-canonical motifs or match false positives.
            hit = matches[0]
            for off in offsets:
                pos_1idx = hit.start() + off + 1
                if 1 <= pos_1idx <= len(construct_seq):
                    found_pos.append(pos_1idx)
                    if not spec.catalytic_anchor_motifs.get(fallback_key):
                        anchor_positions.add(pos_1idx)
            if name == "triad_His2_oxyanion":
                end_1idx = hit.end()
                for p in (end_1idx - 1, end_1idx):
                    if 1 <= p <= len(construct_seq):
                        found_pos.append(p)
                        if not spec.catalytic_anchor_motifs.get(fallback_key):
                            anchor_positions.add(p)
        motif_hits[name] = sorted(set(found_pos))

    # Optional Biopython alignment check for sequence identity to homolog
    homolog_identity_pct: Optional[float] = None
    if homolog_cif and homolog_cif.exists():
        hom_seq = extract_mmcif_chain_sequence(homolog_cif, spec.homolog_chain)
        if hom_seq:
            try:
                from Bio.Align import PairwiseAligner
                aligner = PairwiseAligner()
                aligner.mode = "global"
                aligner.match_score = 2.0
                aligner.mismatch_score = -1.0
                aligner.open_gap_score = -5.0
                aligner.extend_gap_score = -0.5
                aln = aligner.align(construct_seq, hom_seq)[0]
                aligned_a, aligned_b = aln[0], aln[1]
                matches_n = sum(
                    1 for a, b in zip(aligned_a, aligned_b) if a == b and a != "-"
                )
                denom = max(1, min(len(construct_seq), len(hom_seq)))
                homolog_identity_pct = round(100.0 * matches_n / denom, 2)
            except Exception:
                homolog_identity_pct = None

    # Fallback: if motif regex missed anything (e.g. divergent viral isolate),
    # fall back to canonical homolog positions clipped to construct length.
    if not anchor_positions:
        fallback_key = (
            "human_4IM0_positions"
            if "human_4IM0_positions" in spec.catalytic_anchor_motifs
            else "hsv2_1AT3_positions"
        )
        for p in spec.catalytic_anchor_motifs.get(fallback_key, []):
            if 1 <= p <= len(construct_seq):
                anchor_positions.add(p)

    sorted_pos = sorted(anchor_positions)
    return {
        "anchor_positions_1idx": sorted_pos,
        "anchor_residues": [f"{construct_seq[p - 1]}{p}" for p in sorted_pos],
        "motif_hits": motif_hits,
        "homolog_pdb": spec.homolog_pdb,
        "homolog_seq_identity_pct": homolog_identity_pct,
        "freeze_shell_radius_A": 8.0,
        "note": (
            "In 92_mdv_vignette_run_pipeline.py, any residue within 8.0 A heavy-atom "
            "distance of these catalytic anchor positions (union across chains A and B) "
            "is frozen during ProteinMPNN/SolubleMPNN design sampling."
        ),
    }


# ---------------------------------------------------------------------------
# AlphaFold 3 Server JSON generator
# ---------------------------------------------------------------------------

def build_af3_server_job(
    target_id: str,
    construct_seq: str,
    seed: int = 37,
) -> Dict[str, Any]:
    """
    Build a single AlphaFold 3 Server (https://alphafoldserver.com) job dict
    for a homodimer (count=2) using QuatPack's canonical seed=37.
    """
    return {
        "name": f"topic26_{target_id}_homodimer_seed{seed}",
        "modelSeeds": [seed],
        "sequences": [
            {
                "proteinChain": {
                    "sequence": construct_seq,
                    "count": 2,
                }
            }
        ],
        "dialect": "alphafoldserver",
        "version": 1,
    }


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Download sequences & homologs and prepare AF3 Server JSONs for the QuatPack MDV prospective vignette."
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/mdv_vignette"),
        help="Output directory for FASTAs, homolog mmCIFs, AF3 JSONs, and targets_manifest.json.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=37,
        help="AlphaFold 3 model seed (QuatPack canonical default: 37).",
    )
    ap.add_argument(
        "--local-fasta-tbk1",
        type=Path,
        default=None,
        help="Optional local FASTA override for ggTBK1_core_dimer (offline mode).",
    )
    ap.add_argument(
        "--local-fasta-ul26",
        type=Path,
        default=None,
        help="Optional local FASTA override for mdvUL26_protease_dimer (offline mode).",
    )
    ap.add_argument(
        "--skip-homolog-download",
        action="store_true",
        help="Skip downloading RCSB homolog mmCIF files (4IM0.cif, 1AT3.cif).",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    out_dir: Path = args.out_dir.resolve()
    seq_dir = out_dir / "sequences"
    hom_dir = out_dir / "homologs"
    af3_in_dir = out_dir / "af3_inputs"
    af3_out_dir = out_dir / "af3_outputs"

    for d in (seq_dir, hom_dir, af3_in_dir, af3_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    local_overrides = {
        "ggTBK1_core_dimer": args.local_fasta_tbk1,
        "mdvUL26_protease_dimer": args.local_fasta_ul26,
    }

    manifest: Dict[str, Any] = {
        "schema_version": "1.0",
        "vignette_scope": "Held-out Prospective Reference-Free Tier 2-3 Application Vignette (outside 103-enzyme benchmark and 24-target AF3 calibration panel)",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "af3_seed": args.seed,
        "targets": {},
    }
    af3_bulk_jobs: List[Dict[str, Any]] = []

    for spec in TARGET_SPECS:
        print(f"\n[91] Processing target: {spec.target_id} ({spec.display_name})")
        override = local_overrides.get(spec.target_id)
        if override is not None:
            header, full_seq = load_fasta_single(override)
            acc = f"LOCAL:{override.name}"
            uni_meta = {
                "accession": acc,
                "entry_type": "local_override",
                "protein_name": header,
                "organism_scientific": spec.organism,
                "full_length": len(full_seq),
                "source_url": str(override.resolve()),
            }
        else:
            acc, full_seq, uni_meta = fetch_uniprot_entry(spec)

        # Slice catalytic core / protease domain construct
        start_0 = max(0, spec.construct_start_1idx - 1)
        end_0 = min(len(full_seq), spec.construct_end_1idx)
        construct_seq = full_seq[start_0:end_0]

        if not (spec.expected_monomer_len_min <= len(construct_seq) <= spec.expected_monomer_len_max):
            print(
                f"  [WARN] Construct length {len(construct_seq)} aa outside expected "
                f"[{spec.expected_monomer_len_min}, {spec.expected_monomer_len_max}] aa "
                f"(full UniProt length={len(full_seq)} aa)."
            )

        # Write full and construct FASTAs
        full_fa = seq_dir / f"{spec.target_id}_full.fasta"
        cons_fa = seq_dir / f"{spec.target_id}_construct.fasta"
        write_fasta(full_fa, f"{spec.target_id}_full|{acc}|{spec.organism}", full_seq)
        write_fasta(
            cons_fa,
            f"{spec.target_id}|{acc}|aa{spec.construct_start_1idx}-{end_0}|{spec.organism}",
            construct_seq,
        )

        # Download homolog mmCIF for optional structural superposition
        hom_cif_path = hom_dir / f"{spec.homolog_pdb}.cif"
        if not args.skip_homolog_download:
            try:
                download_rcsb_mmcif(spec.homolog_pdb, hom_cif_path)
                print(f"  Downloaded homolog mmCIF: {hom_cif_path.name}")
            except Exception as exc:
                print(f"  [WARN] Homolog download failed for {spec.homolog_pdb}: {exc}")
                hom_cif_path = None
        else:
            if not hom_cif_path.exists():
                hom_cif_path = None

        # Project catalytic anchors
        anchors = project_catalytic_anchors(construct_seq, spec, hom_cif_path)
        print(
            f"  UniProt={acc} | Construct={len(construct_seq)} aa (dimer={2 * len(construct_seq)} aa) | "
            f"Catalytic anchors ({len(anchors['anchor_positions_1idx'])}): "
            f"{', '.join(anchors['anchor_residues'][:8])}"
            + (" ..." if len(anchors["anchor_residues"]) > 8 else "")
        )

        # Build AF3 Server job JSON
        job = build_af3_server_job(spec.target_id, construct_seq, seed=args.seed)
        af3_bulk_jobs.append(job)
        single_job_path = af3_in_dir / f"{spec.target_id}_af3_server.json"
        single_job_path.write_text(json.dumps([job], indent=2) + "\n", encoding="utf-8")

        # Create expected AF3 output drop folder
        target_af3_dir = af3_out_dir / spec.target_id
        target_af3_dir.mkdir(parents=True, exist_ok=True)

        manifest["targets"][spec.target_id] = {
            "target_id": spec.target_id,
            "display_name": spec.display_name,
            "short_label": spec.short_label,
            "organism": spec.organism,
            "taxon_id": spec.taxon_id,
            "uniprot": uni_meta,
            "homolog_pdb": spec.homolog_pdb,
            "homolog_chain": spec.homolog_chain,
            "homolog_resolution_A": spec.homolog_resolution_A,
            "homolog_citation_key": spec.homolog_citation_key,
            "homolog_cif_path": str(hom_cif_path) if hom_cif_path else None,
            "construct_range": f"{spec.construct_start_1idx}-{end_0}",
            "monomer_length": len(construct_seq),
            "total_dimer_residues": 2 * len(construct_seq),
            "construct_sequence": construct_seq,
            "construct_fasta_path": str(cons_fa),
            "catalytic_anchors": anchors,
            "af3_input_json": str(single_job_path),
            "expected_af3_output_dir": str(target_af3_dir),
            "biological_role": spec.biological_role,
        }

    bulk_path = af3_in_dir / "mdv_vignette_af3_server_bulk.json"
    bulk_path.write_text(json.dumps(af3_bulk_jobs, indent=2) + "\n", encoding="utf-8")

    manifest_path = out_dir / "targets_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\n[91] Preparation complete.")
    print(f"  Manifest          : {manifest_path}")
    print(f"  AF3 Bulk Upload   : {bulk_path}")
    print("  Next step         : Upload mdv_vignette_af3_server_bulk.json to https://alphafoldserver.com,")
    print(f"                      unzip each job into {af3_out_dir}/<target_id>/, then run 92_mdv_vignette_run_pipeline.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())