<!-- table: Prospective Reference-Free Tier 2/3 Case Study on Unsolved Avian Host TBK1 and Viral UL26 Protease Homodimers. | wrap:1=2.2cm,2=1.5cm,3=0.8cm,4=1.8cm,5=2.1cm,6=1.5cm,7=1.45cm,8=1.1cm,9=1.1cm | left:1 -->
| Target (Homolog Ref.) | AF3 Gate (ipTM / pLDDT / PAE) | Tier | Model | Δln(P_chg/P_hyd) Core / Rim / Ext. | Top-20 Hits (Sng → Asm) | ΔΔG_sng−asm (REU) | ΔSc (Asm − Sng) | ΔUnsat polar atoms (Asm − Sng) |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| Chicken TBK1 (657×2 aa; ref. 4IM0) | 0.86 / 93.0 / 2.90 Å | Tier 2 | ProteinMPNN | -0.51 / +0.30 / +0.00 | 0 → 1 | +46.3 | -0.019 | 0 |
| Chicken TBK1 (657×2 aa; ref. 4IM0) | 0.86 / 93.0 / 2.90 Å | Tier 2 | SolubleMPNN | -0.22 / +0.29 / +0.00 | 1 → 0 | +52.5 | +0.127 | -4 |
| MDV UL26 Protease (247×2 aa; ref. 1AT3) | 0.61 / 64.1 / 8.85 Å | Tier 3 | ProteinMPNN | -0.95 / +0.30 / +0.00 | 1 → 5 | +83.0 | +0.091 | -20 |
| MDV UL26 Protease (247×2 aa; ref. 1AT3) | 0.61 / 64.1 / 8.85 Å | Tier 3 | SolubleMPNN | -1.50 / +0.56 / +0.00 | 0 → 3 | +65.6 | +0.075 | -19 |

**Note.** Positive ΔΔG_sng−asm = ΔG_single − ΔG_asm indicates assembly-conditioned interface stabilization; all 10 relaxed variants passed raw unweighted fa_rep < 2.0 Rosetta units per residue QC. Interface PAE is the median over inter-chain heavy-atom contact pairs (≤ 8.0 Å; 472 pairs in TBK1, 611 pairs in UL26). Cα RMSD to homolog: TBK1 1.96 Å (monomer) / 2.19 Å (biological dimer) vs 4IM0; MDV UL26 1.85 Å (monomer) / 2.61 Å (biological dimer) vs 1AT3. For UL26, assembly conditioning reduces buried unsatisfied polar atoms from 31 (WT) to 27 (ProteinMPNN) and 23 (SolubleMPNN), corresponding to ΔUnsat polar atoms (Asm − Sng) = −20 and −19 relative to single-chain designs (47 and 42 buried unsatisfied polar atoms).
