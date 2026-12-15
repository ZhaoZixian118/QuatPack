# Reproducing the analysis and figures

This repository contains the analysis code, derived result tables, and final
figures for the accompanying manuscript. Full recomputation from raw public
data requires the upstream datasets listed in `data/MANIFEST.md` plus external
model weights and licensed tools; every downstream table and figure can be
inspected or regenerated from the released files in `results/`.

## 1. Environment

Core analysis used **Python 3.13.2** (NumPy 2.4.6, SciPy 1.17.1, pandas 3.0.5,
Matplotlib 3.10.9, Biopython 1.88, Pillow 12.2.0, gemmi 0.7.5, FreeSASA
2.2.1, pypdf 7.3.0).  Create an isolated environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

External tools and models are not redistributed:

- **PyRosetta** (Release 2026.06, Ref2015) — install via the licensed channel.
- **ProteinMPNN** (weights `v_48_020`) and **SolubleMPNN**
  (`solublempnn_v_48_020`) — set `PROTEINMPNN_DIR` and `LIGANDMPNN_DIR`.
- **ESM-IF1** (`esm_if1_gvp4_t16_142M_UR50`) — set `ESMIF1_WEIGHTS`.
- **FreeSASA 2.2.1**, **MMseqs2**, **PyMOL 3.x** — on `PATH`
  (or set `PYMOL_BIN`).
- **AlphaFold 3 Server** — predictions were generated server-side and reduced
  to `results/af3_*.tsv`; raw server archives are not included.

All scripts resolve the repository root relative to their own location. Paths
to external inputs can be overridden by environment variables tabulated in
`data/MANIFEST.md`.

## 2. One-time decompression of the per-residue tables

Two complete per-residue tables are stored gzip-compressed:

```bash
gunzip -k results/interface_classification.tsv.gz
gunzip -k results/polarity_per_residue.tsv.gz
```

`code/87_plot_fig2_dataset_polarity_atlas.py` reads either the `.tsv` or
`.tsv.gz` form directly.  Several analysis scripts (`05`, `06`, `27`, `29`,
`41`, etc.) expect the uncompressed `.tsv` tables and should be run after
decompression.

## 3. Full pipeline from raw public data

The scripts are numbered roughly in execution order.  Paths in the commands
below assume the repository root is the working directory.

### 3.1 Panel curation, assembly download, and compartment classification

Required raw inputs: FireProtDB 2.0 dump, SIFTS table, RCSB PDB assemblies.
See `data/MANIFEST.md` for download URLs and expected paths.

```bash
python code/01_homo_assembly_index.py     # assembly index from FireProtDB + SIFTS + RCSB GraphQL
python code/02_download_assemblies.py     # download selected biological assemblies
python code/03_interface_dRASA.py         # FreeSASA delta-rASA and four compartments
python code/04_select_primary.py          # one primary structure per enzyme
python code/05_map_mutations.py           # map FireProtDB substitutions
python code/06_map_all_structures.py      # map mutations onto all structures
python code/07_export_for_mpnn.py         # model-ready assembly and single-chain PDBs
```

Primary outputs: `results/entry_assembly_catalog.tsv`,
`results/enzyme_homo_link.tsv`, `results/interface_classification.tsv`,
`results/polarity_per_compartment*.tsv`, `results/polarity_per_residue.tsv`,
`results/protein_primary_structure.tsv`, `results/mutation_compartment.tsv`,
`results/multistructure_compartment.tsv`.

### 3.2 Inverse-folding scoring across architectures

ProteinMPNN and SolubleMPNN conditional probabilities (needs GPU, model
checks; `08_mpnn_cond_fp16.py` provides fp16 autocast support):

```bash
python code/10_run_mpnn_batch.py
python code/09_analyze_conditional.py
python code/11_check_fp16_consistency.py
```

ESM-IF1 scoring and controls:

```bash
python code/13_esmif_crossarch.py
python code/27_esmif_same_metric.py
python code/29_esmif_teacher_forcing.py
python code/32_esmif_cluster.py
```

Statistics, divergence, and sensitivity analyses:

```bash
python code/12_stats_and_sensitivity.py
python code/26_jsd_permutation.py
python code/31_jsd_cluster.py
```

### 3.3 Design sampling, PyRosetta energetics, geometry, and shortlists

```bash
python code/16_sample_sequences.py         # sampled designs from assembly/single-chain inputs
python code/18_interface_only_sampling.py  # interface-only redesign
python code/24_tied_resample.py            # symmetry-tied interface sampling
python code/36_seq_recovery.py             # native sequence recovery
python code/19_pyrosetta_iface.py          # protocol v1 (kept for comparison)
python code/21_pyrosetta_iface_v2.py       # matched shell relaxation (v2)
python code/28_energy_decomposition.py     # tied-design scoring + term decomposition
python code/37_binding_decomposition.py    # fixed-rotamer binding-term decomposition
python code/37_resummarize.py              # exclude disulfide-linked assemblies
python code/40_sc_value.py                 # shape complementarity and packing density
python code/62_relax_variance_stats.py     # seed-replicate variance
python code/33_energy_summary.py           # energy_summary.json
python code/50_extra_stats.py              # cluster-level geometry/energy tests
python code/15_topk_decision.py            # Top-K shortlist composition
python code/30_topk_cluster_stats.py       # cluster-level shortlist enrichment
python code/25_experimental_anchor.py      # FireProtDB monomer-core anchor
```

### 3.4 External binding-affinity validation (SKEMPI 2.0)

```bash
python code/35_skempi_validation.py --stage prep
python code/35_skempi_validation.py --stage mpnn    # run inside a GPU lock wrapper holding fd 9 on $QUATPACK_GPU_LOCK
python code/35_skempi_validation.py --stage analyze
python code/38_skempi_soluble.py
python code/41_esmif_skempi_topk.py
python code/54_skempi_ci.py
```

`35_skempi_validation.py --stage mpnn` checks for the inherited GPU-lock file
descriptor; set `QUATPACK_GPU_LOCK` and run it under a lock wrapper as done
for the GPU batches.  Results: `results/skempi_validation.*`,
`results/skempi_soluble.*`, `results/skempi_ci.json`.

### 3.5 AlphaFold 3 calibration and end-to-end design test

```bash
python code/42_ingest_af3.py               # requires AF3_SRC with raw server archives
python code/52_af3_meta.py
python code/43_af3_accuracy.py
python code/44_af3_closed_loop.py
python code/45_af3_thread_energy.py
python code/46_prepare_af3_wt.py
python code/49_crystal_arm.py
python code/53_closed_loop_summary.py
```

### 3.6 ProteinGym deep-mutational-scanning stratification

```bash
python code/61_pg_prescreen.py
python code/62_pg_prescreen_stage2.py
python code/70_pg_bench_prep.py
python code/71_pg_bench_mpnn.py
python code/72_pg_bench_esm.py
python code/73_pg_bench_analyze.py
python code/74_pg_bench_summary.py
```

## 4. Regenerating figures from the released result tables

The released `results/` directory is sufficient for the downstream plotting
steps (the optional per-cluster table is read when present; otherwise the
reference cluster medians stored in the figure scripts are used).

```bash
python code/80_export_plot_tables.py --repo-root .
export QUATPACK_OUT_DIR=$PWD/figures_preview

python code/81_build_toc_and_fig1.py                    # Figure 1 + TOC
python code/82_build_fig2_geometry.py                   # Figure 4
python code/83_build_fig3_mechanism.py                  # Figure 5
python code/84_build_fig4_translational.py              # Figure 7
python code/85_build_fig5_af3_closed_loop.py            # Figure 8
python code/86_build_si_figures.py                      # Figures S1-S3
python code/87_plot_fig2_dataset_polarity_atlas.py      # Figure 3
python code/88_plot_fig7_failure_protocol.py            # Figure 9
python code/89_build_fig_structural_gallery.py          # Figure 6
python code/90_build_fig3_methods_workflow.py \
    --base-img assets/fig3_workflow_base.jpg \
    --out-stem "$QUATPACK_OUT_DIR/fig3_methods_workflow"  # Figure 2
```

Figure-number mapping and script/content notes are in `figures/README.md`.
The PyMOL assets under `assets/` are already the 600-dpi renders used in the
final figures.  To re-render them from coordinates, run
`code/render_structural_gallery.py` and `code/render_5b_assets.py` with PyMOL;
those scripts require relaxed poses or structures that are not all included
in this repository (see the script docstrings).

## 5. Checking released values

`results/energy_summary.json`, `results/extra_stats.json`,
`results/stats_cluster_level.json`, `results/skempi_ci.json`,
`results/af3_closed_loop_summary.json`, `results/af3_gate.json`,
`results/topk_cluster_stats.json`, `results/seq_recovery.json`, and
`results/pg_bench_correlations.tsv` contain the primary numbers reported in
the manuscript.  A concise mapping from result files to figure panels is
given in `results/README.md` and `figures/README.md`.
