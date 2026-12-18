# Code organization

Scripts are numbered in approximate execution order.  All paths default to
the repository root (the directory above `code/`); path overrides are listed
in `data/MANIFEST.md`.

## Curation and compartments

| Script | Purpose | Main outputs |
|---|---|---|
| `01_homo_assembly_index.py` | Build homo-oligomer entry index and select biological assembly IDs | `results/entry_assembly_catalog.tsv`, `results/enzyme_homo_link.tsv` |
| `02_download_assemblies.py` | Download selected biological assemblies from RCSB | `data/raw/assemblies/`, `results/assembly_download_manifest.tsv` |
| `03_interface_dRASA.py` | FreeSASA delta-rASA and four-compartment assignment | `results/interface_classification.tsv`, `results/interface_entry_summary.tsv` |
| `04_select_primary.py` | Choose one primary structure per enzyme | `results/protein_primary_structure.tsv`, `results/structure_selection_log.tsv` |
| `05_map_mutations.py` | Map FireProtDB substitutions onto compartments | `results/mutation_compartment.tsv`, `results/g1_counts.json` |
| `06_map_all_structures.py` | Map mutations onto all homo-oligomeric structures | `results/multistructure_compartment.tsv` |
| `07_export_for_mpnn.py` | Export assembly and single-chain PDBs | `data/raw/mpnn_inputs/` |

## Inverse-folding scoring and statistics

| Script | Purpose |
|---|---|
| `08_mpnn_cond_fp16.py` | ProteinMPNN conditional-probability wrapper with fp16 autocast |
| `09_analyze_conditional.py` | Per-position polarity analysis from conditional probabilities |
| `10_run_mpnn_batch.py` | Batch ProteinMPNN/SolubleMPNN scoring |
| `11_check_fp16_consistency.py` | fp32 versus fp16 consistency check |
| `12_stats_and_sensitivity.py` | Main paired statistics and sensitivity analyses |
| `13_esmif_crossarch.py` | ESM-IF1 cross-architecture log-likelihood comparison |
| `15_topk_decision.py` | Top-K shortlist composition analysis |
| `26_jsd_permutation.py` | JSD and permutation robustness checks |
| `27_esmif_same_metric.py` | ESM-IF1 on the same per-position metric |
| `29_esmif_teacher_forcing.py` | ESM-IF1 teacher-forced scoring |
| `30_topk_cluster_stats.py` | Cluster-level shortlist enrichment |
| `31_jsd_cluster.py` | Cluster-level Jensen-Shannon divergence |
| `32_esmif_cluster.py` | Cluster-level ESM-IF1 summary |
| `41_esmif_skempi_topk.py` | ESM-IF1 SKEMPI and shortlist analyses |
| `50_extra_stats.py` | Cluster-level energy/geometry tests |
| `54_skempi_ci.py` | Component bootstrap for SKEMPI correlations |

## Design sampling and energetics

| Script | Purpose |
|---|---|
| `16_sample_sequences.py` | Sample design sequences (ProteinMPNN/SolubleMPNN) |
| `18_interface_only_sampling.py` | Interface-restricted redesign |
| `24_tied_resample.py` | Symmetry-tied interface sampling |
| `36_seq_recovery.py` | Native interface sequence recovery |
| `19_pyrosetta_iface.py` | PyRosetta interface scoring protocol v1 |
| `21_pyrosetta_iface_v2.py` | Matched shell-relaxation protocol v2 |
| `28_energy_decomposition.py` | Tied-design scoring with term decomposition |
| `33_energy_summary.py` | Paired energy summary JSON |
| `37_binding_decomposition.py` | Fixed-rotamer binding-term decomposition |
| `37_resummarize.py` | Exclude disulfide-linked assemblies |
| `40_sc_value.py` | Shape complementarity and packing density |
| `62_relax_variance_stats.py` | Seed-replicate variance and ICC |
| `25_experimental_anchor.py` | FireProtDB experimental anchor |

## SKEMPI, AlphaFold 3, and ProteinGym

| Script | Purpose |
|---|---|
| `35_skempi_validation.py` | SKEMPI 2.0 prep / MPNN scoring / analysis |
| `38_skempi_soluble.py` | SolubleMPNN replication on SKEMPI |
| `42_ingest_af3.py` | Ingest AlphaFold 3 server outputs |
| `43_af3_accuracy.py` | AF3 interface accuracy calibration |
| `44_af3_closed_loop.py` | AF3 end-to-end design protocol |
| `45_af3_thread_energy.py` | Thread and score AF3-derived designs |
| `46_prepare_af3_wt.py` | Prepare relaxed wild-type poses for AF3 targets |
| `49_crystal_arm.py` | Experimental-assembly positive-control designs |
| `52_af3_meta.py` | RCSB metadata for AF3 targets |
| `53_closed_loop_summary.py` | Combine AF3 and crystal-arm results |
| `61_pg_prescreen.py`, `62_pg_prescreen_stage2.py` | ProteinGym assay pre-screen |
| `70_pg_bench_prep.py` | Prepare ProteinGym benchmark structures |
| `71_pg_bench_mpnn.py`, `72_pg_bench_esm.py` | Score ProteinGym variants with MPNN/ESM-IF1 |
| `73_pg_bench_analyze.py`, `74_pg_bench_summary.py` | Correlate scores with DMS and summarize |

## Figure generation

| Script | Final figure / output |
|---|---|
| `80_export_plot_tables.py` | Prepare `results/plot_tables/` |
| `81_build_toc_and_fig1.py` | Figure 1 (`fig1_hero_mechanism`) and TOC graphic |
| `82_build_fig2_geometry.py` | Figure 4 (`fig4_cross_arch_geometry`) |
| `83_build_fig3_mechanism.py` | Figure 5 (`fig6_physical_mechanism`) |
| `84_build_fig4_translational.py` | Figure 7 (`fig7_translational`) |
| `85_build_fig5_af3_closed_loop.py` | Figure 8 (`fig8_af3_closed_loop`) |
| `86_build_si_figures.py` | Figures S1-S3 |
| `87_plot_fig2_dataset_polarity_atlas.py` | Figure 3 (`fig2_dataset_compartments`) |
| `88_plot_fig7_failure_protocol.py` | Figure 9 (`fig9_failure_decision_sop`) |
| `89_build_fig_structural_gallery.py` | Figure 6 (`fig5_structural_gallery`) |
| `90_build_fig3_methods_workflow.py` | Figure 2 (`fig3_methods_workflow`) |
| `plot_style.py` | Shared Matplotlib style and path helpers |
| `fig1b_scene.py`, `render_fig1_compartments.py` | PyMOL/Figure 1b compartment asset |
| `render_5b_assets.py`, `render_structural_gallery.py` | PyMOL structure-card renders |

The file stem retains the historical script numbering while the manuscript
number is in `figures/README.md`.

## Prospective MDV/avian case study (v1.1.0)

| Script | Purpose | Outputs |
|---|---|---|
| `91_mdv_vignette_download_and_prep.py` | Prepare UniProt/RCSB inputs, catalytic anchors and AF3 input JSON for chicken TBK1 (`E1C581`, 1–657) and MDV UL26 (`Q9E6P2`, 1–247) | `data/mdv_vignette/` |
| `92_mdv_vignette_run_pipeline.py` | FreeSASA 2.2.1 compartments, symmetry-tied ProteinMPNN/SolubleMPNN, PyRosetta Ref2015 shell relaxation and contact-pair PAE/dimer RMSD gates | `results/mdv_vignette/` |
| `93_mdv_vignette_analyze_and_plot.py` | Table S18 and Figure S4 (`figS4_mdv_prospective_vignette`) | `results/`, `figures/` |
| `94_apply_mdv_vignette_manuscript_patch.py` | Optional manuscript integration utility for the case-study text and SI Note S13 | manuscript files |
| `96_recompute_mdv_af3_fields.py` | Recompute contact-pair PAE, contact-pair tier and biological-dimer Cα RMSD from saved AF3 `model_0` outputs | `results/mdv_vignette/*.json` |

