# Data, code, and third-party licenses

## Code

The Python code in `code/` is released under the MIT License (see `LICENSE`).

## Derived data in this repository

- `results/*.tsv`, `results/*.json`, `results/*.csv` and `figures/` contain
  derived analysis outputs and figure files generated from public structural
  and mutational data.
- `results/interface_classification.tsv.gz` and
  `results/polarity_per_residue.tsv.gz` are the complete per-residue
  compartment and polarity tables (863,850 and 1,014,916 data rows,
  respectively; gzip-compressed for distribution).
- `data/derived/clusters_30pct.tsv` lists the 30%-identity sequence clusters
  used as the primary sampling unit.

These derived tables are provided for research use under CC BY 4.0, with
attribution to the upstream databases and to the accompanying manuscript.
They contain no raw third-party dump and no personally identifying
information. Raw third-party data and model weights are not redistributed in
this repository.

## Upstream databases and structures

| Source | Version / release | URL | Terms |
|---|---|---|---|
| FireProtDB 2.0 | public dump 2025-09-22 | https://loschmidt.chemi.muni.cz/fireprotdb/ | academic research use; cite Musil et al. (2026) |
| SIFTS | PDB 47.26 / UniProt 2026.04 | https://ftp.ebi.ac.uk/pub/databases/msd/sifts/ | PDB/UniProt terms; see EMBL-EBI |
| RCSB PDB biological assemblies | queried 2026-11-25 | https://www.rcsb.org/ | CC0 1.0 |
| SKEMPI 2.0 | v2 release | https://life.bsc.es/pid/skempi2 | CC BY 4.0 |
| ProteinGym | v1.3 substitutions | https://github.com/OATML-Markslab/ProteinGym | MIT |
| UniProt | canonical sequences | https://www.uniprot.org/ | CC BY 4.0 |

The derived tables inherit the attribution requirements of these upstream
sources. Users re-downloading raw data are responsible for complying with
current upstream terms.

## Models and software

| Resource | Version used | Status in this repository |
|---|---|---|
| ProteinMPNN | weights `v_48_020` | code/weights not included; obtain from the original release |
| SolubleMPNN / LigandMPNN | weights `solublempnn_v_48_020` | code/weights not included; obtain from the original release |
| ESM-IF1 | `esm_if1_gvp4_t16_142M_UR50` | code/weights not included; obtain from the ESM release |
| PyRosetta | Release 2026.06, Ref2015 | not included; academic license required |
| FreeSASA | 2.2.1 | external executable / Python package; not vendored |
| MMseqs2 | 30% identity clustering | external executable; not included |
| PyMOL | 3.x | external executable; not included |
| AlphaFold 3 | Server, accessed 2026-12-04 | predictions not redistributed; derived metrics are in `results/` |
| NumPy / SciPy | 2.4.6 / 1.17.1 | Python dependencies, not vendored |
| Matplotlib / pandas | 3.10.9 / 3.0.5 | Python dependencies, not vendored |

No raw AlphaFold 3 archives, relaxed pose ensembles, MPNN per-position logits,
or model checkpoints are redistributed. `REPRODUCE.md` describes the pipeline
and required external resources.
