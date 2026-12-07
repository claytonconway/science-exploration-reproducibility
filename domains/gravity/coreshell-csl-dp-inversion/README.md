# Generalized Rayleigh-Quotient Refutation of the Core-Shell CSL/DP Inversion Conjecture, Shell Double-Crossing Asymptotics, and Thermal-Dilution Kurtosis Bounds

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24951918.svg)](https://doi.org/10.5281/zenodo.24951918)

**Scientific Realm:** Gravitational Physics & Tabletop Quantum-Gravity Interfaces (`domains/gravity/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.24951918`](https://doi.org/10.5281/zenodo.24951918) | `v3.1.0` Record [`10.5281/zenodo.24951919`](https://zenodo.org/records/24951919) (Archive Concept DOI [`10.5281/zenodo.24641734`](https://doi.org/10.5281/zenodo.24641734))  
**Standalone Technical Report:** [report.pdf](report.pdf) (`25` pages, `434` synced macros, `57` references)  
**Ledger Claims:** `CLM-WS17-01` (`PROVEN_ANALYTIC`), `CLM-WS17-02` (`CAVEATED`), `CLM-WS17-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** When physicists place a microscopic glass or ceramic bead into a quantum superposition of two locations at once, two rival ideas predict that the superposition will eventually fade on its own even in a perfect vacuum. One family of theories blames a universal background hiss that constantly nudges matter toward definite positions over a characteristic hundred-nanometer blur scale; the other blames the tiny gravitational self-attraction between the two ghostly copies of the bead. Remarkably, recent work showed that making a spherical bead heavier or waiting longer boosts both effects equally, leaving their relative balance purely a matter of geometry: the bead's size, how far apart its two copies sit, and how mass is arranged from its center to its outer rim. That work conjectured that to tilt this balance as strongly as possible using a two-layer core-shell bead, an experimenter should always push the core-to-shell density contrast to the most extreme limit available (either the heaviest possible core or an almost hollow shell), and asked which observables can distinguish state-independent random momentum kicks from genuine wave-function collapse, motivating the companion question of how to tell discrete random momentum jolts apart from smooth continuous jitter when both blur the interference fringes identically.

**What failed and what worked.** Both intuitive shortcuts broke under exact mathematical analysis, revealing cleaner physical rules in their place. First, the extreme-contrast rule fails across a wide band of nanoparticle sizes around two to four times the hundred-nanometer blur scale: packing too much mass into a tiny ultra-dense metal core drives up its own compact gravitational self-energy penalty faster than it helps the spatial-blur rate, whereas an empty shell loses contrast across the interior. Rewriting the two-layer ratio as an exact two-by-two quadratic balance proves that moderate-density cores win strictly in the interior by nearly thirteen percent over both extreme designs, a sweet spot inhabited naturally by ordinary ceramic oxides such as alumina, zirconia, and hafnia coated in silica (and robust to manufacturing spread, gently blurred chemical interfaces, and slight oval shapes, provided the center-of-mass wavepacket is cooled well below a third of the particle radius). Even more surprisingly, hollow shells praised at very small and very large sizes actually dip below a uniform sphere across an intermediate size valley spanning nearly a factor of five in radius. Second, trying to tell discrete random momentum jolts apart from smooth diffusion by measuring heavy tails in the bead's momentum spread works cleanly only in extreme isolation: exact eighth-moment statistics show an optimal window of roughly three-eighths of a jolt per run (needing about fourteen hundred runs), whereas background thermal jitter exceeding ten times the signal inflates the required runs past one million and forces helium gas pressures below a tenth of a picopascal at a two-hundred-nanometer radius (about eighty-five femtopascals, tightening to near one femtopascal at fifty nanometers) alongside single-atom collision vetoes.

**Why it matters.** Next-generation levitated-nanoparticle interferometers do not need exotic ultra-dense noble metals or fragile hollow shells to maximize geometry-only discrimination between spontaneous-collapse and gravitational-self-energy models: standard, low-absorption core-shell ceramic oxides sit right on the mathematical optimum while avoiding severe optical heating. At the same time, our exact shot-count and cryogenic pressure formulas give experimentalists a quantitative checklist showing when single-time momentum-tail tests are feasible and when multi-time or trajectory-conditioned protocols become mandatory.

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (`25` pages, Plain-Language Summary, `3` theorems + fabrication-tolerance proposition, `58`--`85`-digit `mpmath` benchmarks, and `4` operational stress tests).
- `CHARTER.md`, `REPORT.md` & `REFEREE_AUDIT.md`: Stream hypothesis charter, verification report, and referee audit record.
- `01_derive.py` (`01_derive.json`): Symbolic `SymPy` (`48/48` exact zero residuals) and `55`--`65`-digit `mpmath` proofs of the $2\times 2$ SPD generalized Rayleigh-quotient structure of $\mathcal{A}_{f,\eta}(s,a)$, closed-form $C^3$ rational Diosi--Penrose and $\operatorname{erf}$/Gaussian CSL cross-kernels, exact small-$s$ and large-$s$ Plancherel expansions, and compound-Poisson excess-kurtosis dilution and eighth-moment sample-variance laws.
- `02_solve.py` (`02_solve.json`): Global 2D $(f, \eta)$ optimization in a subtraction-free disjoint shell-core basis down to $\min(f, 1-f) = 10^{-8}$ cross-checked across `SciPy` QUADPACK, composite Gauss--Legendre, and `58`-digit `mpmath` (`18/70` benchmark and `119/600` phase-map strict interior counterexamples up to `+12.76%`).
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): Contrast-bound $M$ sweep and `85`-digit $N = 20$ concentric-shell saturation (`79.05%`--`81.02%`, `KT1`), crystallographic ceramic oxides ($\mathrm{Al_2O_3/SiO_2}$, $\mathrm{ZrO_2/SiO_2}$, $\mathrm{HfO_2/SiO_2}$ vs. $\mathrm{Au/SiO_2}$ and hollow $\mathrm{SiO_2}$) under polydispersity, graded interdiffusion, and spheroidal eccentricity (`KT2`), finite center-of-mass wavepacket dispersion (`KT3`), and $N_{\mathrm{traj}} = 200{,}000$ compound-Poisson + Euler--Maruyama trajectories with cryogenic `4 K` He pressure and blackbody ceilings (`KT4`).
- `04_figures.py` & `figures/`: `300 DPI` publication figures (`fig1`--`fig4`).

```bash
# Run domain-isolated smoke check from reproducibility archive root:
python3 -B run_smoke_tests.py --domain gravity
```

***

## AI-Assisted Workflow Disclosure

Subquadratic's `SubQ Savant 1.4` (`subq-savant-1.4`) assisted with full-text multi-paper literature synthesis and independent cross-family auditing of code-to-equation parity and prior-art attribution, and Google Gemini (via Google Antigravity) assisted with workflow orchestration, code scaffolding, manuscript drafting, and multi-round blinded adversarial critique. No analytical theorem, numerical value, or bibliographic citation rests on unverified model output: all theorems are proved explicitly and verified symbolically in `SymPy`, all quantitative outputs come from deterministic dual-solver Python scripts synchronized automatically into LaTeX macros, and all references were verified against upstream arXiv/DOI records. The author takes full responsibility for all scientific content.
