# Hybrid Hodge-Screened Rational Farkas IIS Certificates & Witness-Triangle MILP L0 Curation in ChEMBL

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24704810.svg)](https://doi.org/10.5281/zenodo.24704810)

**Scientific Realm:** Cheminformatics & Bioactivity Curation (`domains/cheminformatics/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.24704810`](https://doi.org/10.5281/zenodo.24704810) | `v2.1.0` Record [`10.5281/zenodo.24704811`](https://zenodo.org/records/24704811)  
**Standalone Technical Report:** [report.pdf](report.pdf) (`24` pages, `551` synced macros, `48` references)  
**Rational Certificate Catalog:** [iis_certificate_catalog.csv](iis_certificate_catalog.csv) (`237` exact `fractions.Fraction` Farkas `IIS` cycle certificates)  
**Ledger Claims:** `CLM-WS12-01` (`PROVEN_ANALYTIC`), `CLM-WS12-02` (`CAVEATED`), `CLM-WS12-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** Public medicinal-chemistry and battery-materials databases merge thousands of laboratory tables measured under slightly different experimental setups. Sometimes an automated text-mining pipeline accidentally mixes a mutant protein, a whole-cell screen, a swapped mirror-image molecule, or a diluted salt concentration into a standard reference table under identical database tags. When overlapping tables disagree on shared molecules, can an algorithm prove beyond floating-point doubt that a contradiction exists, and pinpoint which table or measurement is responsible without throwing away trustworthy data?

**What failed and what worked.** First, network connectivity sets three mathematical walls that forbid blind database-wide automation (`CLM-WS12-RET-01`): nearly three-quarters (`73.39%`) of `ChEMBL_37` rows sit on open tree branches with zero closed loops, one-quarter (`25.04%`) of flagged assay collisions involve only two isolated tables where blaming Table A versus Table B is an exact fifty-fifty symmetry tie, and `16.25%` sit inside closed single-patent cliques where mutant columns outnumbering wild-type columns invert majority voting unless pinned to an external wild-type reference. Second, even inside three-or-more-assay witness triangles (`58.71%` of cross-document collisions) where a third independent table breaks that tie, smooth statistical fits (least-squares, Huber robust regression, and midpoint least-absolute-deviation regression) split disagreements equally across molecules measured in only two tables, inverting root-mean-square error rankings (`0.0%--0.5%` accuracy) whenever a heavily shared rogue table spans a wide potency range on a clean partner table. Combining fast linear cycle screening with exact fraction-arithmetic Farkas contradiction certificates and articulation-union integer optimization (`MILP` $L_0$) audits all `68,593` measurements in `4.32` seconds (`37.79x` faster than unscreened integer optimization with zero objective gap across all `13` exact-converged cohorts), verifies `100%` of contradictions in exact rational arithmetic, and achieves `100.0%` rogue-table pinpointing on disjoint-anchor witness triangles.

**Why it matters.** Auditing drug-discovery and electrolyte compilations before machine-learning training prevents silent label corruption while preserving valid low-overlap experiments (`2` clean spoke assays in `PIK3CA` and `EGFR`) that smooth leverage-based outlier pruning mistakenly discards. Across five multi-laboratory drug-target witness networks under strict molecule-holdout testing, discrete witness quarantine cuts cross-assay potency transfer error on multi-witness clean molecules by `57.4%` relative to raw pooling and by `24.2%` relative to smooth leverage-based pruning, lowers chemical-scaffold and Butina similarity-cluster regression error across all four out-of-fold `QSAR` benchmarks under strict single-variable parity, and provides human curators with a compact four-edge fraction-arithmetic proof of incompatibility.

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (`24` pages, Plain-Language Summary, proofs, forensic witness resolutions, and `QSAR` benchmarks).
- `iis_certificate_catalog.csv` & `iis_certificate_catalog.json`: Complete `237`-block exact rational Farkas `IIS` cycle certificate catalog across `14` experimental cohorts.
- `CHARTER.md`, `REPORT.md` & `LICENSE_NOTICES.md`: Stream hypothesis charter, verification report, and `CC BY-SA 3.0` / `MIT` attributions.
- `01_derive.py` (`01_derive.json`): Symbolic `SymPy`, exact `fractions.Fraction`, and `65`-digit `mpmath` proofs of Chebyshev--Karp cycle-mean duality, primal domination, rational `IIS` minimality, bipartite coding-theory identifiability, degree-`2` `50/50` convex splitting collapse, and Huber / $L_1$ bias laws.
- `02_solve.py` (`02_solve.json`): `14`-cohort (`68,593`-edge) topological identifiability census, `100%` rational `IIS` verification across three threshold regimes, `37.79x` articulation-union `MILP` $L_0$ benchmark, and `8` unmodified witness-network resolutions.
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): Primal-domination heavy-tail Sidak calibration (`KT1`), matched-FPR `MILP` $L_0$ vs. `L1 LAD` / `IRLS Huber` / `L2 LEO` benchmark (`KT2`), zero-leakage `LOMO` potency harmonization & single-variable-parity `GroupKFold` `QSAR` (`KT3`), and $\mathbb{Z}_2$ dipole / Byzantine majority / Hill-slope breakdown map (`KT4`).
- `04_figures.py` & `figures/`: `300 DPI` publication figures.

```bash
# Run domain-isolated smoke check from reproducibility archive root:
python3 -B run_smoke_tests.py --domain cheminformatics
```
