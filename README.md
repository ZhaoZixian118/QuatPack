# Quaternary Backbone Geometry Preserves Interface Packing in Inverse-Folding Design of Oligomeric Enzymes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25249417.svg)](https://doi.org/10.5281/zenodo.25249417)

Archived release: v1.1.0 at [10.5281/zenodo.25398452](https://doi.org/10.5281/zenodo.25398452) (previous v1.0.0 at [10.5281/zenodo.25249418](https://doi.org/10.5281/zenodo.25249418)); concept DOI [10.5281/zenodo.25249417](https://doi.org/10.5281/zenodo.25249417).

**QuatPack** is the public code, derived-data, and figure-source release for this study. It provides the analysis pipeline, processed tables, and figure generator scripts behind a compartment-resolved benchmark of quaternary-aware inverse-folding design in homo-oligomeric enzymes.

Supplying complete biological assemblies to structure-based inverse-folding networks preserves oligomeric enzyme interfaces without model retraining. Local partner-chain backbone geometry encodes subunit-interface burial, shifting interface-core sequence preferences toward hydrophobic residues and preserving cohesive van der Waals packing that post-relaxation steric filters miss. Across 103 homo-oligomeric enzymes, the effect is spatially confined to the interface core, transfers across ProteinMPNN, SolubleMPNN, and monomer-trained ESM-IF1, and translates into improved experimental binding-affinity ranking, cleaner 10–50-variant screening shortlists, and an end-to-end AlphaFold 3 workflow when experimental complex structures are unavailable.

## What's new in v1.1.0

This update adds the Python scripts (91–94, 96), AF3 Server `model_0` structures, derived summary JSON, Table S18 and Figure S4 for a held-out prospective case study on two unsolved avian host–pathogen homodimers: chicken TBK1 (E1C581; 657×2 aa; AF3 ipTM 0.86, interface pLDDT 93.0, contact-pair PAE 2.90 Å, **Tier 2**) and Marek's disease virus UL26 protease (Q9E6P2; 247×2 aa; ipTM 0.61, pLDDT 64.1, PAE 8.85 Å, **Tier 3**). Assembly conditioning reproduced interface-core hydrophobic shifts and gave ΔΔG_sng−asm = +46.3 / +52.5 REU (TBK1) and +83.0 / +65.6 REU (UL26) for ProteinMPNN / SolubleMPNN; all 10 relaxed variants passed the raw `fa_rep < 2.0` Rosetta units per residue QC. See `figures/figS4_mdv_prospective_vignette.png`, `results/vignette_summary.json`, and `results/table_s18_mdv_vignette.md`.

<p align="center"><img src="figures/fig1_hero_mechanism.png" width="100%" alt="Figure 1. Quaternary backbone geometry preserves buried hydrophobic interface packing while retaining exterior surface solubilization."></p>
<p align="center"><em><b>Figure 1.</b> Quaternary backbone geometry preserves buried hydrophobic interface packing while retaining exterior surface solubilization. (a) Isolated single-chain input versus complete biological-assembly input. (b) Four solvent-accessibility compartments mapped onto the PDB 1AHG homodimer (closed assembly and open-book views). Summary callouts report the paired Ref2015 stabilization (+15.46 REU), shape complementarity (0.604 → 0.663), interface-core log-ratio shift (−0.63 to −0.83), shortlist enrichment (42% → 57% interface-core-free), and native recovery (0.333 → 0.444/0.448).</em></p>

## Key findings

- **A spatially specific interface-core response.** Across **103 homo-oligomeric enzymes** (**765 biological assemblies**, **82 sequence-nonredundant clusters** at 30% identity), supplying the biological assembly shifts the interface-core log charged-to-hydrophobic ratio (assembly minus single chain) by **−0.63** in ProteinMPNN (79 clusters, p = 1.1 × 10⁻¹¹), **−0.77** in SolubleMPNN, and **−0.83** in monomer-trained ESM-IF1 (78 clusters, p = 2.7 × 10⁻¹²). Non-interface controls are **>55- to >300-fold smaller** in ProteinMPNN (7- to 15-fold in ESM-IF1).
- **It is the backbone geometry, not partner sequence.** The interface-core shift survives complete sequence masking: the backbone-only control retains **82%** of the shift in ProteinMPNN (−0.606 versus −0.742) and **94%** in SolubleMPNN (−0.781 versus −0.833). Native interface sequence recovery rises from **0.333 to 0.444** (ProteinMPNN) and **0.448** (SolubleMPNN) across 98 enzymes.
- **Assembly conditioning preserves packing, not just avoids clashes.** Across **183 symmetry-tied structure–model pairs** (75 clusters), the cluster median Ref2015 binding-energy stabilization is **+15.46 REU** (single chain minus assembly; p = 6.1 × 10⁻¹³), with **159/183 pairs** favoring assembly. Term decomposition (179 pairs/74 clusters) shows improved attractive van der Waals packing (**+10.40 REU**, p = 1.2 × 10⁻¹¹), solvation (**+2.73 REU**, p = 0.011), and hydrogen bonding (**+0.78 REU**, p = 1.0 × 10⁻³) alongside reduced steric repulsion in single-chain designs (−2.10 REU, p = 2.2 × 10⁻¹¹) without buried unsatisfied polar atoms. Shape complementarity rises from **0.604 to 0.663**; packing density from 0.588 to 0.599; buried interface area from 1,770 to 1,984 Å².
- **Practical screening and affinity-ranking gains.** Assembly scoring keeps **57% versus 42%** of top-20 zero-shot shortlists free of interface-core sites (736 structures, 80 clusters), and roughly doubles zero-shot experimental binding-affinity ranking on SKEMPI 2.0 heteromeric cores (Spearman ρ = **−0.47** for SolubleMPNN and **−0.42** for ProteinMPNN versus −0.24 and −0.20 for single-chain input; 132 mutations, 17 components). The paired full-minus-single improvements are Δρ = **−0.217** (p = 0.034) and **−0.229** (p = 0.028); monomer-trained ESM-IF1 moves in the same direction (−0.120, p = 0.19).
- **A working path without experimental complexes.** AlphaFold 3 interface confidence tracks experimental interface accuracy across a 24-target panel (Spearman ρ = +0.80 with f_nat,core; ROC AUC = **0.945**), defining a screening bound of ipTM ≥ 0.47 and a high-confidence direct-design regime at ipTM ≥ 0.80. In a six-target end-to-end design test, contact-preserving predicted assemblies stabilize interfaces by **75.2–205.9 REU** over single-chain input in **five of six targets** (including all four post-cutoff targets) and match experimental-assembly energetics.
- **Benchmarking must match biological state.** In 12 ProteinGym v1.3 DMS assays (10 proteins, 3,545 interface-core mutations), all five physiological homo-oligomeric assays improved under assembly input in at least two of three models, whereas monomeric, crystal-packing, and conformation-mismatched constructs lost correlation. Stratifying inputs by assayed physiological state avoids cancellation in unstratified averages.

## Seeing the mechanism on real structures

Across C₂, C₃, and D₂ stoichiometries, assembly-conditioned designs preserve interface-core hydrophobic packing whereas single-chain designs relax into clash-free but underpacked interfaces. On 5VR6, for example, the single-chain interface loses **74.0 REU** of attractive van der Waals packing and **28.8 REU** of solvation relative to the assembly-conditioned design (single minus assembly), while shape complementarity drops to 0.63 and buried area contracts to 4,098 Å².

<p align="center"><img src="figures/fig5_structural_gallery.png" width="100%" alt="Figure 5. Assembly conditioning preserves atomic van der Waals packing and hydrophobic interface cores across C2, C3, and D2 enzyme stoichiometries."></p>
<p align="center"><em><b>Figure 5.</b> Assembly conditioning preserves atomic van der Waals packing and hydrophobic interface cores across C<sub>2</sub>, C<sub>3</sub>, and D<sub>2</sub> enzyme stoichiometries. (a–c) PyMOL surface renderings of PDB 5VR6, 3U1K, and 4D1N with interface-core residues colored by per-residue ProteinMPNN charged-to-hydrophobic shift (assembly minus single chain; −4.5 to 0.0), paired with binding-energy, shape-complementarity, and core-composition bars. (d) Atomic interface close-up for 5VR6 and its Ref2015 energy decomposition, where the single-chain pose loses van der Waals packing and solvation while steric repulsion is lower (clash-free underpacking).</em></p>

## A four-tier workflow for quaternary-aware enzyme design

1. **Tier 1 — Experimental PISA-validated biological assemblies (default).** Fetch the symmetry-tied assembly by RCSB assembly ID and condition ProteinMPNN/SolubleMPNN on the complete assembly. Pair quaternary conditioning with fixed catalytic shells (or ligand-aware redesign such as LigandMPNN) around active sites and cofactor-coordinating residues.
2. **Tier 2 — High-confidence predicted homodimers.** When no experimental complex exists, advance predicted homodimers with **ipTM ≥ 0.80** directly to symmetry-tied design (3/3 high-confidence calibration homodimers reached iRMSD_core ≤ 1.02 Å), after standard reference-free checks: low inter-chain PAE, high contact-residue pLDDT, plausible buried area, and no obligate cofactor/nucleic-acid annotations.
3. **Tier 3 — Cofactor co-folding and local-contact verification.** Higher-order or cofactor-dependent assemblies require explicit partner co-folding and local-contact checks. A predicted assembly can succeed despite moderate global displacement (9KJT trimer: ipTM 0.77, f_nat,core 0.645, **76.1 REU** stabilization), whereas marginal protein-only ipTM can mask a missing obligate partner (1ZBH without RNA: ipTM 0.51 but 0% native contacts and no design gain over single chain).
4. **Tier 4 — Homology-guided core masking or structure determination.** When local contact geometry remains unresolved, mask putative interface-core residues inferred from homologous assemblies or evolutionary conservation, or determine the experimental complex before redesign.

<p align="center"><img src="figures/fig9_failure_decision_sop.png" width="100%" alt="Figure 9. Paired stabilization, energy-component regimes, and the four-tier quaternary-aware enzyme design decision protocol."></p>
<p align="center"><em><b>Figure 9.</b> Upstream quaternary conditioning stabilizes 86.9% of enzyme designs through preserved van der Waals packing and anchors a four-tier engineering decision protocol. (a) Rank-ordered paired binding-energy differences (183 pairs, 75 clusters; median +15.46 REU). (b) Paired attractive van der Waals energy versus steric repulsion, colored by paired binding-energy difference; 77.1% of decomposed pairs fall in the clash-free underpacking regime. (c) Decision protocol mapping Tier 1 (experimental assembly) and Tiers 2–4 (predicted-multimer checks, cofactor co-folding/local contacts, and core masking or structure determination).</em></p>

## Repository structure

```text
quatpack/
├── README.md
├── REPRODUCE.md              # environment, data download, pipeline order
├── LICENSE                   # MIT (code)
├── DATA_LICENSES.md          # derived-data and third-party terms
├── requirements.txt
├── FILE_MANIFEST.tsv         # SHA-256, bytes, path for every released file
├── data/
│   ├── MANIFEST.md           # raw-data URLs, versions, expected paths, env vars
│   └── derived/
│       └── clusters_30pct.tsv
├── code/                     # analysis and figure scripts (see code/README.md)
├── results/                  # derived tables and JSON summaries (see results/README.md)
├── figures/                  # final PDFs, 600-dpi PNGs (see figures/README.md)
└── assets/                   # PyMOL-rendered panel inputs and base illustrations
```

## What is included and what is not

**Included:** analysis code in execution order; processed result tables (compartment assignments, per-position polarity ratios, interface energetics, shortlist/SKEMPI/AF3/ProteinGym summaries); the complete per-residue compartment and polarity tables (gzip-compressed); all 9 main and 3 Supporting Information figures as vector PDF and 600-dpi PNG; the PyMOL-rendered inputs used by the figure scripts; figure-generation tables; and manifest/license/documentation files.

**Not redistributed:** raw third-party dumps (FireProtDB 2.0, SIFTS, SKEMPI 2.0, ProteinGym, PDB assemblies, AlphaFold 3 server archives), model weights (ProteinMPNN, SolubleMPNN, ESM-IF1), licensed tools (PyRosetta, PyMOL, FreeSASA, MMseqs2), and large regenerable intermediates (relaxed pose ensembles, per-position logits, MMseqs2/SKEMPI caches). See `data/MANIFEST.md` and `DATA_LICENSES.md` for versions, URLs, and terms.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To regenerate figure panels from the released `results/`:

```bash
python code/80_export_plot_tables.py --repo-root .
export QUATPACK_OUT_DIR=$PWD/figures_preview

python code/82_build_fig2_geometry.py        # Figure 4
python code/83_build_fig3_mechanism.py       # Figure 5
python code/84_build_fig4_translational.py   # Figure 7
python code/85_build_fig5_af3_closed_loop.py # Figure 8
python code/86_build_si_figures.py           # Figures S1-S3
python code/87_plot_fig2_dataset_polarity_atlas.py  # Figure 3
python code/88_plot_fig7_failure_protocol.py # Figure 9
python code/89_build_fig_structural_gallery.py      # Figure 6
```

Full pipeline commands, environment-variable overrides, and data acquisition
steps are in `REPRODUCE.md` and `data/MANIFEST.md`.

## Citation

If you use this repository or the derived tables, please cite the accompanying manuscript:

*Quaternary Backbone Geometry Preserves Interface Packing in Inverse-Folding Design of Oligomeric Enzymes* (2026).

The v1.1.0 snapshot is archived on Zenodo:

- **Version DOI (v1.1.0):** [10.5281/zenodo.25398452](https://doi.org/10.5281/zenodo.25398452)
- **Concept DOI (latest version):** [10.5281/zenodo.25249417](https://doi.org/10.5281/zenodo.25249417)
- **Previous version DOI (v1.0.0):** [10.5281/zenodo.25249418](https://doi.org/10.5281/zenodo.25249418)
- **GitHub release:** [v1.1.0](https://github.com/ZhaoZixian118/QuatPack/releases/tag/v1.1.0)

Please cite the version DOI for reproducibility and the concept DOI for the latest archived version.

```bibtex
@misc{quatpack2026,
  author       = {[Author Name(s)]},
  title        = {Quaternary Backbone Geometry Preserves Interface Packing in Inverse-Folding Design of Oligomeric Enzymes},
  year         = {2026},
  howpublished = {QuatPack public repository: \url{https://github.com/ZhaoZixian118/QuatPack}},
  doi          = {10.5281/zenodo.25398452},
  url          = {https://github.com/ZhaoZixian118/QuatPack}
}
```

## Contributors and license

This release accompanies a manuscript by its sole author; no other contributors are listed. The repository is maintained by the same author.

- **Code:** MIT License (see `LICENSE`).
- **Derived tables and figure-source data:** research use under CC BY 4.0, with attribution to upstream databases (see `DATA_LICENSES.md`).
- **Upstream datasets and model weights:** remain subject to their original terms and are not redistributed here.
