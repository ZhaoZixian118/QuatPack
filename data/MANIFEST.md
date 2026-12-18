# Data manifest

Raw third-party datasets and model weights are not redistributed in this
repository. This file lists the exact releases used and where the pipeline
expects to find them. Paths are relative to the repository root unless set by
an environment variable.

## 1. FireProtDB 2.0

- Release: public dump `2025-09-22`.
- URL: `https://loschmidt.chemi.muni.cz/static/fireprotdb/fireprotdb_dump_2025_09_22.zip`
  (about 407 MB; PostgreSQL dump, 4.8 GB uncompressed).
- Expected path: `data/raw/fireprotdb_dump_2025_09_22/extracted/*.tsv`
  (tab-separated tables; e.g. `mutant.tsv`, `substitution.tsv`,
  `measurement.tsv`, `experiment.tsv`, `protein_sequence.tsv`, etc.).
- Override: `FIREPROTDB_DIR`.
- Used by: `code/01_homo_assembly_index.py`, `04_select_primary.py`,
  `05_map_mutations.py`, `06_map_all_structures.py`,
  `25_experimental_anchor.py`.
- Notes: the dump is a pg_dump text file; the table headers must be converted
  to tab-separated headers before reading with `csv.DictReader`. Only
  UniProt-linked single substitutions and standard `DDG`/`DTM` measurements
  are used by this pipeline. See `data/derived/clusters_30pct.tsv` for the
  clustering.

## 2. SIFTS PDB-to-UniProt mapping

- Release: PDB 47.26 / UniProt 2026.04 (file header dated 2026-11-22).
- URL: `https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_uniprot.tsv.gz`
- Expected path: `data/raw/sifts/pdb_chain_uniprot.tsv.gz`.
- Columns: `PDB, CHAIN, SP_PRIMARY, RES_BEG, RES_END, PDB_BEG, PDB_END, SP_BEG, SP_END`.
- Override: `SIFTS_PATH`.
- Used by: `code/01_homo_assembly_index.py`, `03_interface_dRASA.py`,
  `04_select_primary.py`, `05_map_mutations.py`, `06_map_all_structures.py`,
  `61_pg_prescreen.py`.

## 3. RCSB PDB biological assemblies

- Source: RCSB PDB, biological assembly mmCIF files
  (`https://files.rcsb.org/download/<PDB>-assembly<N>.cif.gz`), plus RCSB
  GraphQL metadata (`https://data.rcsb.org/graphql`), queried 2026-11-25.
- Companion files in this repository:
  - `results/entry_assembly_catalog.tsv` — selected assembly per PDB entry.
  - `results/assembly_download_manifest.tsv` — bytes and SHA-256 for every
    downloaded assembly.
- Pipeline-created paths:
  - `data/raw/assemblies/<PDB>-assembly<N>.cif.gz` (created by `code/02_download_assemblies.py`).
  - `data/raw/mpnn_inputs/` (created by `code/07_export_for_mpnn.py`).
  - `data/cache/rcsb_gql/` (optional cache of GraphQL responses).
- Note: a qualifying assembly is downloaded by its recorded assembly ID; it
  is not assumed to be assembly 1.

## 4. SKEMPI 2.0

- URL: `https://life.bsc.es/pid/skempi2/database/download/skempi_v2.csv`.
- Expected path: `data/raw/skempi/skempi_v2.csv`.
- PDB coordinates and MPNN inputs are created by
  `python code/35_skempi_validation.py --stage prep` under
  `data/raw/skempi/pdb/` and `data/raw/skempi/mpnn_inputs/`.
- Used by: `code/35_skempi_validation.py`,
  `38_skempi_soluble.py`, `41_esmif_skempi_topk.py`, `54_skempi_ci.py`.
- License: CC BY 4.0.

## 5. ProteinGym v1.3

- Substitution metadata:
  `https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/reference_files/DMS_substitutions.csv`
  → `data/raw/proteingym/DMS_substitutions.csv`
  (override: `PROTEINGYM_METADATA`).
- Substitution score files:
  `https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip`
  extracted to `data/raw/proteingym/subs/DMS_ProteinGym_substitutions/`
  (override: `PROTEINGYM_SUBS`).
- Used by: `code/61_pg_prescreen.py`, `62_pg_prescreen_stage2.py`,
  `70_pg_bench_prep.py`, `73_pg_bench_analyze.py`.
- License: MIT.

## 6. UniProt canonical sequences

- Source: UniProt REST (`https://rest.uniprot.org/`), canonical FASTA for the
  panel accessions.
- Expected path: `data/raw/uniprot/canonical.fasta`.
- Used by: `code/05_map_mutations.py`, `06_map_all_structures.py`.
- License: CC BY 4.0.

## 7. AlphaFold 3 server predictions

- Source: AlphaFold 3 Server, predictions accessed 2026-12-04.
- Expected path for raw server archives: `data/raw/af3_server/`
  (override: `AF3_SRC`); `code/42_ingest_af3.py` extracts `model_0.cif` and
  summary confidences into `data/af3/`.
- Raw prediction archives are not redistributed. Derived confidence and
  accuracy tables are in `results/af3_*.tsv` and `results/af3_*.json`.

## 8. Model weights and external tools

Not included in this repository. Point the scripts at local installations
with environment variables:

| Resource | Environment variable | Default path |
|---|---|---|
| ProteinMPNN checkout (with `protein_mpnn_run.py`) | `PROTEINMPNN_DIR` | `external/ProteinMPNN` |
| ProteinMPNN weights | `external/ProteinMPNN/vanilla_model_weights/` | `v_48_020.pt` |
| SolubleMPNN weights | `LIGANDMPNN_DIR` | `external/LigandMPNN/model_params` |
| SolubleMPNN weights (PG runner override) | `SOLUBLEMPNN_WEIGHTS_DIR` | `external/ProteinMPNN/soluble_model_weights` |
| ESM-IF1 weights | `ESMIF1_WEIGHTS` | `weights/esm_if1_gvp4_t16_142M_UR50.pt` |
| Python executable for subprocesses | `QUATPACK_PYTHON` | `python3` |
| PyRosetta | install via licensed channel | import `pyrosetta` |
| PyMOL | `PYMOL_BIN` | `pymol` |
| FreeSASA | import `freesasa` | — |
| MMseqs2 | `mmseqs` on `PATH` | — |

## 9. Environment variables recognized by the code

| Variable | Meaning | Default |
|---|---|---|
| `QUATPACK_ROOT` | Repository root | directory above `code/` |
| `QUATPACK_REPO_ROOT` | Repository root for `80_export_plot_tables.py` | directory above `code/` |
| `QUATPACK_RESULTS_DIR` | Results directory | `<root>/results` |
| `QUATPACK_RESIDUE_DIR` | Directory with per-residue tables | same as results |
| `QUATPACK_FIGURES_IN_DIR` | Directory with figure input assets | `<root>/figures` |
| `QUATPACK_OUT_DIR` | Figure output directory | `<root>/figures_preview` |
| `QUATPACK_ASSETS_DIR` | Figure asset directory | `<root>/assets` |
| `QUATPACK_GPU_LOCK` | GPU lock file for `35_skempi_validation.py` | `/tmp/quatpack_gpu.lock` |
| `QUATPACK_PYTHON` | Python interpreter used for subprocesses | `python3` |
| `QUATPACK_9KJT_CIF` | 9KJT CIF for `render_5b_assets.py` | `data/pdb/9KJT.cif` |
| `QUATPACK_1ZBH_POSE` | 1ZBH relaxed pose | `results/relaxed_poses/1ZBH_wt.pdb` |
| `FIREPROTDB_DIR` | FireProtDB extracted tables | `data/raw/fireprotdb_dump_2025_09_22/extracted` |
| `SIFTS_PATH` | SIFTS table | `data/raw/sifts/pdb_chain_uniprot.tsv.gz` |
| `PROTEINGYM_METADATA` | ProteinGym `DMS_substitutions.csv` | `data/raw/proteingym/DMS_substitutions.csv` |
| `PROTEINGYM_SUBS` | ProteinGym substitution CSV directory | `data/raw/proteingym/subs/DMS_ProteinGym_substitutions` |
| `AF3_SRC` | Raw AlphaFold 3 server archives | `data/raw/af3_server` |
| `PROTEINMPNN_DIR` | ProteinMPNN checkout | `external/ProteinMPNN` |
| `LIGANDMPNN_DIR` | SolubleMPNN/LigandMPNN weights | `external/LigandMPNN/model_params` |
| `SOLUBLEMPNN_WEIGHTS_DIR` | SolubleMPNN weights for the PG runner | `<PROTEINMPNN_DIR>/soluble_model_weights` |
| `ESMIF1_WEIGHTS` | ESM-IF1 checkpoint | `weights/esm_if1_gvp4_t16_142M_UR50.pt` |

## 10. Prospective MDV/avian case study inputs (v1.1.0)

- `data/mdv_vignette/targets_manifest.json` — target metadata, construct sequences, catalytic anchors and paths.
- `data/mdv_vignette/sequences/` — full and construct FASTA sequences for chicken TBK1 (`E1C581`) and MDV UL26 (`Q9E6P2`).
- `data/mdv_vignette/af3_inputs/` — AlphaFold Server input JSONs and plain sequence task sheet.
- `data/mdv_vignette/af3_outputs/<target>/` — retained AF3 Server top-ranked model_0 structure (`*_model_0.cif`) and summary confidences (`*_summary_confidences_0.json`).
