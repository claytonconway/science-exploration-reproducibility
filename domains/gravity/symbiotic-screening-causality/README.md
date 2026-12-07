# Acoustic Trace Sum Rules, Exact Ghost Ceilings, Triple-Crossing Positivity Collapse, Quadrupole Anisotropy, and Two-Field Canonical Unfolding in Symbiotic Vainshtein--Chameleon Screening

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24899052.svg)](https://doi.org/10.5281/zenodo.24899052)

**Scientific Realm:** Gravitational Physics & Modified Gravity EFT (`domains/gravity/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.24899052`](https://doi.org/10.5281/zenodo.24899052) | `v3.0.0` Record [`10.5281/zenodo.24899053`](https://zenodo.org/records/24899053) (Archive Concept DOI [`10.5281/zenodo.24641734`](https://doi.org/10.5281/zenodo.24641734))  
**Standalone Technical Report:** [report.pdf](report.pdf) (`26` pages, `386` synced macros, `50` references)  
**Ledger Claims:** `CLM-WS18-01` (`PROVEN_ANALYTIC`), `CLM-WS18-02` (`CAVEATED`), `CLM-WS18-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** General relativity passes every solar-system test to extraordinary precision, so any extra gravitational force driven by a dark-energy scalar field must hide itself near dense objects like stars and galaxies through a process called screening. Two classic hiding strategies work in completely different ways: Chameleon fields become heavy and short-ranged where matter is dense, whereas Vainshtein (Galileon) fields stiffen their own gradients through higher-derivative self-interactions. Pure Vainshtein fields, however, suffer a notorious breakdown inside cosmic voids (the vast underdense bubbles between galaxies), where the static field equation loses real solutions altogether. A recent proposal suggested combining both mechanisms into a single "symbiotic" field, finding that the Chameleon potential heals the void breakdown and appears to widen the viable parameter range roughly tenfold. Does this hybrid field actually remain physically healthy (free of faster-than-light ripples, negative-energy ghosts, and inconsistencies with high-energy physics), or do hidden instabilities undo the rescue?

**What failed and what worked.** Four stringent tests revealed sharp physical walls in the single-field hybrid while identifying a clean alternative. First, separating out a known fourfold kinetic-rescaling factor and locating where negative-energy ghosts first strike along the void's inner wall shrinks the genuine ghost-free widening to less than twofold (about `1.76` times), and an exact mathematical sum rule proves that one hundred percent of those surviving void solutions carry faster-than-light scalar ripples, even on smooth, mass-compensated cosmological void profiles. Second, trying to cure those faster-than-light ripples by adding the quartic self-interaction required by standard high-energy scattering consistency (triple-crossing positivity bounds) backfires on dense galaxy halos: the extra interaction concentrates at the halo edge and collapses the static halo solution at an ultra-low energy cutoff near two inverse halo radii, leaving zero slower-than-light halo solutions across all seven halo configurations tested. Third, perturbing spherical halos and voids with non-spherical quadrupole tides exposes strong directional anisotropy, suppressing quadrupole forces near the halo edge while slightly amplifying them and eroding the ghost-stability margin along a void's inner wall. What worked is unfolding the higher-derivative interaction into a two-field theory with a strictly positive, smooth kinetic metric. That two-field formulation guarantees exact light-speed propagation and zero ghosts everywhere on both halos and voids, and produces an eightfold core kinetic stiffening inside a dense halo; yet it introduces its own transparent engineering trade-offs, namely a sharp low-frequency tachyonic mixing ceiling and flux-conservation limits that keep the far-field exterior profile close to a standard Chameleon.

**Why it matters.** Upcoming galaxy and cosmic-void surveys aim to test modified gravity across both dense clusters and empty voids. Our exact theorems and multi-solver benchmarks show that single-field Vainshtein--Chameleon hybrids cannot simultaneously heal cosmic voids, remain slower than light, and admit a standard high-energy completion on astrophysical halos. Instead, consistent high-energy-completable screening across both halos and voids points toward multi-field scalar theories with positive-definite kinetic metrics, where every stability boundary (tachyonic mixing ceilings and gradient-curvature walls) can be computed explicitly before building cosmological simulations.

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (`26` pages, Plain-Language Summary, `3` theorems + canonical positivity proposition, multi-solver spherical/quadrupole/two-field audits, and `4` operational stress tests).
- `CHARTER.md`, `REPORT.md` & `REFEREE_AUDIT.md`: Stream hypothesis charter, verification report, and dual-family referee audit record.
- `01_derive.py` (`01_derive.json`): Symbolic `SymPy` and `55`-digit `mpmath` proofs of the exact potential-independent Universal Acoustic Trace Sum Rule $c_r^2 + 2 c_\theta^2 \equiv 2 + (\epsilon\tilde{\alpha} - 3\kappa_4 y'^2)/\mathcal{G}^{tt}$, elliptic maximum-principle proof of unconditional void superluminality, exact central `8/9` ghost-to-discriminant ceiling, static-fold-to-Tricomi equivalence $\partial F/\partial y' \equiv x^2 N_r$, canonical Xu--Zhou triple-crossing positivity mapping (`C_pos = 0.144701`), and two-field completed-square Schur stability.
- `02_solve.py` (`02_solve.json`): Independent collocation (`solve_bvp`) and shooting (`DOP853`) boundary-value solutions across benchmark halos and top-hat voids locating inner-wall ghost preemption (`x = 0.911`, `70.70%` ceiling, `1.756x` dynamical ghost-free widening, `100%` superluminal).
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): Triple-crossing positivity halo collapse across `7` halo parameter regimes (`KT1`), mass-compensated Hamaus--Sutter--Wandelt (HSW) void ghost & causality audit (`KT2`), axisymmetric $\ell = 2$ Monge--Ampere quadrupole anisotropy cross-checked between collocation BVP and conservative finite-volume solvers (`KT3`), and two-field $f(\psi) = \cosh(\gamma\psi)$ canonical unfolding halo & void Schur-stability sweeps (`KT4`).
- `04_figures.py` & `figures/`: `300 DPI` publication figures (`fig1`--`fig4`).

```bash
# Run domain-isolated smoke check from reproducibility archive root:
python3 -B run_smoke_tests.py --domain gravity
```

***

## AI-Assisted Workflow Disclosure

Subquadratic's `SubQ Savant 1.4` (`subq-savant-1.4`) assisted with full-text multi-paper literature synthesis and independent cross-family auditing of code-to-equation parity and prior-art attribution, and Google Gemini (via Google Antigravity) assisted with workflow orchestration, code scaffolding, manuscript drafting, and multi-round blinded adversarial critique. No analytical theorem, numerical value, or bibliographic citation rests on unverified model output: all theorems are proved explicitly and verified symbolically in `SymPy`, all quantitative outputs come from deterministic dual-solver Python scripts synchronized automatically into LaTeX macros, and all references were verified against upstream arXiv/DOI records. The author takes full responsibility for all scientific content.
