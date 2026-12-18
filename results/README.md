# Released result files

All numbers reported in the manuscript are derived from these tables.  Raw
third-party dumps and large regenerable intermediates (relaxed pose ensembles,
per-position logits, SKEMPI/ProteinGym structure caches) are not included.

## Panel and compartment tables

| File | Contents |
|---|---|
| `entry_assembly_catalog.tsv` | Homo-oligomeric PDB entries and selected biological assembly IDs |
| `enzyme_homo_link.tsv` | Enzyme, UniProt, EC, PDB, assembly, symmetry/assembly annotations |
| `protein_primary_structure.tsv` | One primary structure per enzyme |
| `structure_selection_log.tsv` | Candidate structures, selection verdicts, and reasons |
| `interface_classification.tsv.gz` | Complete per-residue four-compartment classification (863,850 data rows) |
| `polarity_per_residue.tsv.gz` | Complete per-position log charged-to-hydrophobic ratios (1,014,916 data rows) |
| `polarity_per_compartment.tsv` | Enzyme-level compartment polarity summaries (ProteinMPNN/SolubleMPNN) |
| `polarity_per_compartment_backbone.tsv` | Backbone-only control compartment summaries |
| `polarity_per_compartment_full.tsv` | Full per-structure compartment table |
| `polarity_summary*.json` | Aggregated compartment polarity statistics |
| `mutation_compartment.tsv`, `multistructure_compartment.tsv` | FireProtDB mutation mapping |
| `coverage_per_enzyme.tsv`, `entry_assembly_catalog.tsv` | Coverage and assembly catalog |
| `mpnn_input_manifest.tsv`, `mpnn_manifest_representatives.tsv`, `mpnn_run_log.tsv` | MPNN input and run records |
| `mpnn_excluded_assemblies.tsv` | Excluded assemblies |
| `assembly_download_manifest.tsv` | SHA-256 and bytes for downloaded assemblies |

## Statistics, divergence, and cross-architecture controls

| File | Contents |
|---|---|
| `stats_main.json`, `stats_cluster_level.json` | Enzyme- and cluster-level paired stats |
| `sensitivity.json`, `tradeoff.tsv` | Sensitivity analyses and trade-off table |
| `seq_recovery.json` | Native interface sequence recovery |
| `jsd_cluster_level.tsv`, `jsd_cluster_level.json`, `jsd_permutation.json` | Jensen-Shannon divergence and permutation checks |
| `esmif_crossarch.tsv`, `esmif_same_metric.tsv/.json`, `esmif_teacher_forcing.tsv/.json` | ESM-IF1 cross-architecture analyses |
| `esmif_cluster_level.json`, `esmif_topk.tsv/.json`, `esmif_skempi.tsv/.json` | ESM-IF1 compartment, shortlist, and SKEMPI summaries |
| `extra_stats.json` | Cluster-level energy/geometry statistics |

## Energetics, geometry, and sampling

| File | Contents |
|---|---|
| `pyrosetta_ddg.tsv`, `pyrosetta_ddg_v2.tsv` | Per-design interface energies (protocol v1/v2) |
| `pyrosetta_decomp.tsv` | Per-design term-level interface decomposition |
| `energy_binding_decomposition.tsv`, `energy_binding_decomposition.json` | Fixed-rotamer bound/separated binding decomposition (179 pairs/74 clusters) |
| `energy_summary.json` | Paired stabilization summary (183 pairs/75 clusters) |
| `sc_value.tsv`, `sc_value.json` | Shape complementarity, packstat, dSASA |
| `relax_variance_1111.tsv`, `relax_variance_2222.tsv`, `relax_variance_3333.tsv`, `relax_variance_summary.json` | Seed-replicate variance and ICC |
| `sampling_log.tsv`, `sampling_iface_log.tsv`, `tied_sampling_log.tsv` | Sampling run logs |
| `tradeoff.tsv` | Exterior-solubilization gain versus interface-core cost |

## Shortlists, SKEMPI, and experimental anchor

| File | Contents |
|---|---|
| `topk_decision.tsv`, `topk_decision_summary.json` | Top-K shortlist composition and Jaccard overlap |
| `topk_cluster_stats.tsv`, `topk_cluster_stats.json` | Cluster-level Top-K interface-core enrichment |
| `web_panel.tsv` | Panel metadata used for exploratory web tasking |
| `skempi_validation.tsv/.json`, `skempi_ci.json` | SKEMPI 2.0 correlations and component bootstrap |
| `skempi_soluble.tsv/.json` | SolubleMPNN SKEMPI replication |
| `experimental_anchor.tsv/.json` | FireProtDB monomer-core anchor |

## AlphaFold 3

| File | Contents |
|---|---|
| `af3_accuracy.tsv` | 24-target ipTM/iRMSD/contact-recovery calibration |
| `af3_confidence.tsv`, `af3_gate.json`, `af3_target_meta.tsv/.json` | AF3 confidence, gate thresholds, and target metadata |
| `af3_closed_loop_combined.tsv`, `af3_closed_loop_summary.json`, `af3_closed_loop_crystal_*.tsv`, `af3_closed_loop_norm_*.tsv` | Six-target end-to-end and experimental-arm results |

## ProteinGym

| File | Contents |
|---|---|
| `pg_bench_correlations.tsv` | Per-assay, per-model, per-input Spearman correlations |
| `pg_bench_summary.json`, `pg_bench_manifest.tsv` | Aggregated correlations and assay manifest |
| `pg_prescreen_stage1.json/.tsv`, `pg_prescreen_stage2.tsv`, `pg_prescreen_summary.json` | ProteinGym assay pre-screen |

## Plot tables

`plot_tables/` contains lightweight tables written by `code/80_export_plot_tables.py`:

| File | Consumed by |
|---|---|
| `plot_energy_decomp_cluster.tsv` | Figure 5a (energy decomposition) |
| `plot_geometry_paired.tsv` | Figure 5b (shape complementarity, packstat, buried area) |
| `plot_shortlist_topk.tsv` | Figure 7a (Top-K shortlist enrichment) |

`plot_compartment_shift.tsv` is optional; the Figure 4 script uses reference
cluster medians matching `stats_cluster_level.json` and
`esmif_cluster_level.json` when the table is absent.

## Prospective MDV/avian case study (v1.1.0)

| File | Contents |
|---|---|
| `vignette_summary.json` | Merged AF3 confidence, FreeSASA compartment, ProteinMPNN/SolubleMPNN and PyRosetta Ref2015 results for chicken TBK1 (`ggTBK1_core_dimer`) and MDV UL26 (`mdvUL26_protease_dimer`) |
| `table_s18_mdv_vignette.md` | Table S18 Markdown generated from `vignette_summary.json` |
