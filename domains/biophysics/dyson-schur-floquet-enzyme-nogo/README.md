# Rank-1 Dyson Factorization, Two-Sided Schur Collapse & Dual-Channel Cleland Escape in Driven Enzymes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24683681.svg)](https://doi.org/10.5281/zenodo.24683681)

**Scientific Realm:** Biophysics & Stochastic Thermodynamics (`domains/biophysics/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.24683681`](https://doi.org/10.5281/zenodo.24683681) | `v2.0.0` Record [`10.5281/zenodo.24683682`](https://zenodo.org/records/24683682)  
**Standalone Technical Report:** [report.pdf](report.pdf) (`26` pages, `318` synced macros, `60` references)  
**Ledger Claims:** `CLM-WS07-01` (`PROVEN_ANALYTIC`), `CLM-WS07-02` (`CAVEATED`), `CLM-WS07-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** Many medically important enzymes (such as *E. coli* dihydrofolate reductase, `DHFR`) break chemical bonds rapidly on their active site yet get stuck waiting for a protein loop ("lid") to open and release the finished product molecule. In standard steady-state laboratory tests, a product-release-choked enzyme produces the exact same reaction-speed curve as a simple textbook enzyme whose bond-breaking step is genuinely slow. Rather than using specialized stopped-flow or nuclear magnetic resonance instruments, could a biophysicist unmask a hidden product-release bottleneck simply by gently pulsing the incoming fuel (substrate) concentration up and down in a microfluidic trap and listening for harmonic ripples or molecule-counting noise?

**What failed and what worked.** Exact mathematical proofs and stochastic molecule-by-molecule simulations revealed a fundamental blind spot (`CLM-WS07-RET-01`): gentle substrate-only pulsing (`<= 20%` swing over `100,000` catalytic turnovers) cannot clear standard discovery thresholds (`SNR >= 5`), even under abrupt square-wave switching. Because incoming fuel touches only the empty enzyme, fast internal bond chemistry causes a multi-step choked enzyme's dynamic ripples and counting noise to collapse onto those of a simpler two-step enzyme, burying the tiny difference (`SNR <= 0.55` at the second harmonic; `<= 2.06` at the fundamental) under photon-counting static. Conversely, gently pulsing unlabeled *product* molecules in the background opens a second, back-door entry into the active site: once static product inhibition is measured, product rebinding directly exposes the internal bottleneck, reaching `SNR = 19.86` in *E. coli* `DHFR` at sub-micromolar product levels and classifying `1,024` blind simulated microfluidic wells with `99.4%--100%` accuracy (`ROC-AUC`) where substrate-only pulsing stays near coin-flip guessing.

**Why it matters.** Instead of wasting millions of turnovers chasing buried substrate harmonics, experimentalists can diagnose hidden product-release bottlenecks within `100,000` turnovers either by gently pulsing unlabeled product across `10--25` co-trapped enzymes (averaging out molecule-to-molecule conformer static) or by monitoring internal cofactor fluorescence directly.

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (`26` pages, Plain-Language Summary, complete proofs, `DHFR` benchmarks, disorder/mixing walls, and blind `KMC` `ROC`).
- `CHARTER.md` & `REPORT.md`: Stream hypothesis charter and Markdown verification report.
- `01_derive.py` (`01_derive.json`): Symbolic `SymPy` + `55`-digit `mpmath` proofs of Haldane `(k_cat, K_M, [S]_eq)` injectivity, rank-`1` Dyson factorization, two-sided Schur-complement adiabatic collapse, rank-`2` Cleland product-rebinding bottleneck law, compound-Poisson counting spectrum, and Koyuk--Seifert periodic `GTUR`.
- `02_solve.py` (`02_solve.json`): `55`-digit `12`th-order Gauss--Legendre Floquet & tilted-generator solvers cross-checked against `3 x 262,144` continuous-time Extrande Gillespie `KMC` trajectories (`<= 0.72%` max diff), `18`-model single-channel no-go grid, and `2D` Cleland / *E. coli* `DHFR` escape maps.
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): `N = 4` sequential & `ESS` substrate-inhibited networks, $L_\infty$-optimal `6`-harmonic square-wave switching, `20%--35%` static log-normal conformer disorder (`English et al. 2006`) + Taylor--Aris microfluidic mixing cutoffs, and `1,024`-well blind Extrande `KMC` classification.
- `04_figures.py` & `figures/`: `300 DPI` publication figures.

```bash
# Run domain-isolated smoke check from repository root:
python3 -B run_smoke_tests.py --domain biophysics
```
