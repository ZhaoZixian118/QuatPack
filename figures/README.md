# Figures

Vector PDFs are 7.00 in wide (double-column); PNG previews are 600 dpi.  All
figures were generated from `results/` by the scripts in `code/` (PDF text
uses TrueType, `pdf.fonttype = 42`).

| Manuscript figure | File stem | Script | Main content |
|---|---|---|---|
| Figure 1 | `fig1_hero_mechanism` | `81_build_toc_and_fig1.py` | Headline mechanism and PDB 1AHG compartment definitions |
| Figure 2 | `fig3_methods_workflow` | `90_build_fig3_methods_workflow.py` | Four-stage workflow schematic |
| Figure 3 | `fig2_dataset_compartments` | `87_plot_fig2_dataset_polarity_atlas.py` | Dataset atlas, burial phase diagram, burial-dose response |
| Figure 4 | `fig4_cross_arch_geometry` | `82_build_fig2_geometry.py` | Cross-architecture shift, backbone-only control, sequence recovery |
| Figure 5 | `fig6_physical_mechanism` | `83_build_fig3_mechanism.py` | Ref2015 energy decomposition, geometry, SolubleMPNN decoupling |
| Figure 6 | `fig5_structural_gallery` | `89_build_fig_structural_gallery.py` | C2/C3/D2 structural gallery and 5VR6 atomic interface |
| Figure 7 | `fig7_translational` | `84_build_fig4_translational.py` | Shortlist enrichment and SKEMPI 2.0 validation |
| Figure 8 | `fig8_af3_closed_loop` | `85_build_fig5_af3_closed_loop.py` | AF3 calibration and six-target end-to-end test |
| Figure 9 | `fig9_failure_decision_sop` | `88_plot_fig7_failure_protocol.py` | Paired stabilization and four-tier decision protocol |
| Figure S1 | `figS1_robustness_jsd` | `86_build_si_figures.py` | Sample funnel, JSD, sensitivity |
| Figure S2 | `figS2_thermodynamics_regression` | `86_build_si_figures.py` | Mutation-matched subsets and joint regression |
| Figure S3 | `figS3_proteingym_stratified` | `86_build_si_figures.py` | ProteinGym physiological-state stratification |
| Figure S4 | `figS4_mdv_prospective_vignette` | `93_mdv_vignette_analyze_and_plot.py` | Prospective avian TBK1/MDV UL26 case study (v1.1.0) |

The figure stems retain the original script numbering; the table above maps
them to manuscript figure numbers.  Source data for the plotted values are in
`results/` (`plot_tables/` for Figures 4, 5, and 7; the full compartment and
per-residue tables for Figure 3; `af3_*.tsv`, `skempi_*.json`, and
`energy_*.json/tsv` for Figures 5, 7, 8, and 9).

`fig1b_compartments.png`, `_gallery_*.png`, `_atomic_*.png`, and
`_5b_*.png` are PyMOL-rendered panel inputs stored under `assets/`.  They
were produced by `code/render_fig1_compartments.py`,
`code/render_structural_gallery.py`, and `code/render_5b_assets.py`.

## Illustration credits

Conceptual base art in Figures 1a, 2, and 5d was generated with an AI
image-generation tool and annotated with vector overlays; all quantitative
data panels and atomic-structure renderings were produced from the analysis
outputs and PyMOL coordinates, respectively.
