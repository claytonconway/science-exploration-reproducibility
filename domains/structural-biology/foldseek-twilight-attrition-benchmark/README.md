# Sequence-Twilight 3D Foldseek Recall vs. Four-Wall Functional-Transfer Attrition (`8,222` Alignments)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24651468.svg)](https://doi.org/10.5281/zenodo.24651468)

**Scientific Realm:** Structural Biology & Computational Pharmacology (`domains/structural-biology/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.24651468`](https://doi.org/10.5281/zenodo.24651468) | `v1.0.0` Record [`10.5281/zenodo.24651469`](https://zenodo.org/records/24651469)  
**Standalone Technical Report:** [report.pdf](report.pdf) (`20` pages, `834` synced macros, `62` references)  
**Ledger Claims:** `CLM-WS0405-01` (`PROVEN_ANALYTIC`), `CLM-WS0405-02` (`CAVEATED`), `CLM-WS04-RET-01` (`RETRACTED`), `CLM-WS05-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** Protein 3D backbones remain recognizable long after amino-acid sequences diverge below `25%` identity (the "sequence twilight zone"). AI structure libraries (AlphaFold) paired with ultra-fast 3D structural search (`Foldseek`) retrieve thousands of distant structural cousins in seconds, inspiring the hypothesis that remote fold search can directly uncover natural enzymes that degrade persistent `PFAS` fluorosurfactants or off-patent FDA generic drugs repurposable against bacterial metabolic enzymes.

**What failed and what worked.** Across `8,222` Foldseek alignments, 3D search amplified `< 25%` PDB scaffold recall **`16.21x`** over sequence search (`1,135` vs. `70` unique PDBs). Yet **`0 / 7,712`** strict `< 25%` alignments and **`0 / 7,849`** evaluated `< 30%` alignments survived multi-gate functional transfer (`CLM-WS04-RET-01`, `CLM-WS05-RET-01`), holding across all `16 / 16` clash-by-strain cells under explicit $\chi_1/\chi_2$ side-chain rotamer repacking. Four independent walls drove `100%` attrition: (1) default `pdb100` clusters masked `62.6%` of druglike holo crystals while `6 / 7` US Phase-4 bridges aligned `14.2--120.1 A` off-site; (2) in $\alpha/\beta$-hydrolases (`PDB: 3R3U`), the 3-donor halide cradle + di-arginine clamp co-evolved negatively with pocket volume ($122.8$ vs. $271.7\text{ \AA}^3$, two-sided $p = 0.00891$); (3) below `15%` sequence identity, convergent backbone hits lost active-site `PLIF` contacts (`Furosemide -> CoaD` `0/4`); and (4) human unbound `PK` toxicity and Gram-negative `eNTRy` porin rules (`4.56%` pass rate across `263` Phase-4 non-antibiotic drugs) eliminated remaining superfamily hits.

**Why it matters.** Global fold scores carry near-zero mutual information with twilight-zone functional transfer, causing global-only ranking to collapse under class imbalance (`PR-AUC = 0.5528` vs. `0.9167` for local pocket-electrostatic-PLIF scoring). A hierarchical 4-gate pre-filter screens all `8,222` alignments in `886 ms` (`2,494x` faster than brute-force 3D `L-BFGS-B` docking) with `100%` positive-control retention.

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (with Plain-Language Summary, Theorems 2.1--2.2, Proposition 2.3, and Arm A / Arm B benchmarks).
- `CHARTER.md` & `REPORT.md`: Stream hypothesis charter and Markdown verification report.
- `01_derive.py` (`01_derive.json`): Exact $\mathrm{SO}(3)$ Kabsch--Umeyama SVD optimality & $4\sigma_3$ chiral-reflection gap, positivity-free telescoping funnel covariance, Clopper--Pearson $1 - \alpha^{1/N}$ zero-numerator bounds, and $\mathrm{E}(3)$ globularity bounds.
- `02_solve.py` (`02_solve.json`): Unified `8,222`-alignment recall amplification and 4-wall attrition waterfalls across `PDB: 3R3U` (`5` databases) and `6` bacterial housekeeping enzymes (`1,951` UniProt-expanded PDBs).
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): 20-structure $\chi_1/\chi_2$ rotamer repacking (`KT1`), de-replicated positive/negative ROC-PR benchmarks (`KT2`), and empirically timed 4-gate pre-filter protocol (`KT3`).
- `04_figures.py` & `figures/`: 300-DPI publication figures.

```bash
# Run domain-isolated smoke check from repository root:
python3 -B run_smoke_tests.py --domain structural-biology
```
