# Exact Rational Farkas Certificates, All-Order 20:5:7 Wigner-6j Moment Locks, Universal-Regge-Slope Obstructions, and Subset Completeness in Gravitational SU(2) Scattering

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24951926.svg)](https://doi.org/10.5281/zenodo.24951926)

**Scientific Realm:** Gravitational Physics & S-Matrix Positivity (`domains/gravity/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.24951926`](https://doi.org/10.5281/zenodo.24951926) | `v3.1.0` Record [`10.5281/zenodo.24951927`](https://zenodo.org/records/24951927) (Archive Concept DOI [`10.5281/zenodo.24641734`](https://doi.org/10.5281/zenodo.24641734))  
**Standalone Technical Report:** [report.pdf](report.pdf) (`27` pages, `503` synced macros, `75` references)  
**Ledger Claims:** `CLM-WS19-01` (`PROVEN_ANALYTIC`), `CLM-WS19-02` (`CAVEATED`), `CLM-WS19-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** When massless particles that carry an internal symmetry charge collide in a universe with gravity, which types of heavy particles must exist at high energies so that signals never outrun light and scattering probabilities never turn negative? Gravity pulls on energy and momentum equally regardless of charge, acting like a single charge-blind balance scale that every collision direction must satisfy at once. A full menu of heavy charge states is widely expected in quantum gravity, yet recent work proved that basic four-particle scattering rules guarantee at least a halfway menu: if a theory avoids creating heavy particles with charges larger than the colliding particles themselves, then every charge from zero up to that halfway mark must appear. For the simplest nontrivial integer charge (charge one), an explicit string-like formula actually stops at the halfway mark, whereas for charge two and higher, standard single-pace string formulas break down. That left a sharp open puzzle: can high-energy physics genuinely stop at the halfway mark for charge two and above, or do deeper consistency rules of relativistic collisions secretly outlaw halfway-only particle menus?

**What failed and what worked.** Our first intuitive hunch failed cleanly under testing. We asked whether piling on hundreds of higher-order consistency equations from both head-on and angled collisions would eventually make a charge-two halfway-only menu mathematically impossible. Even after enforcing over one hundred simultaneous exact equations (and two hundred simultaneous high-precision equations) across multiple spacetime dimensions, halfway-only mathematical solutions refused to break whenever heavy particles were allowed to sit on arbitrarily staggered mass-and-spin ladders. What worked instead was uncovering a rigid symmetry gear ratio hidden inside three-dimensional rotation algebra itself. For colliding charge-two particles, the leading low-energy gravitational balance assigns zero net gravitational pull to the neutral heavy sector, yet our all-order symmetry law locks the high-spin strength of the neutral, charge-one, and charge-two heavy ladders into an exact `20 : 5 : 7` ratio at every energy order and in every spacetime dimension from four upward. Because a neutral sector with zero net gravitational pull must nevertheless supply nearly three times (`20/7`) as much high-spin weight as the main charge-two gravitational ladder, no halfway-only completion can organize its heavy states along universal spin-versus-mass staircases: any damped neutral ladder must climb in spin strictly faster with mass than the charged gravitational ladder, and its required steepness shifts systematically from one energy order to the next. Finally, auditing all one thousand and twelve nonempty charge menus up to charge four within the non-oscillatory gravitational cone confirmed the halfway species count up through charge seven-halves, while revealing an unexpected twist at charge four: an exact linear cancellation among four odd-charge balance vectors allows two specific four-species menus (one fewer than the usual five-species halfway count) to survive finite-order consistency checks when supported on steep multi-tier spin ladders.

**Why it matters.** Theorists searching for a bottom-up proof of full charge completeness in quantum gravity no longer need to spend computer time pushing finite-order single-channel numerical searches to higher and higher derivatives in hopes of ruling out halfway-complete spectra outright: staggered discrete spin ladders continue to thread single-multiplet sum rules through at least twentieth derivative order (two hundred simultaneous equations). At the same time, our exact `20 : 5 : 7` gear ratio and spin-versus-mass slope bound pinpoint the precise physical ingredient needed to cross from halfway completeness to higher charges, namely either a universal upper bound on spin-versus-mass slope across sectors or coupled multi-channel collisions involving the heavy states themselves.

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (`27` pages, Plain-Language Summary, `3` exact theorems over $\mathbb{Q}(D)$ + weight-5 Euler-zeta proposition, degree-`20` crossing-null audit, and `1,012`-subset completeness census).
- `CHARTER.md`, `REPORT.md` & `REFEREE_AUDIT.md`: Stream hypothesis charter, verification report, and referee audit record.
- `01_derive.py` (`01_derive.json`): Exact `SymPy`/`DomainMatrix(QQ)` (`21` exact `0.0` residuals) and `55`--`62`-digit `mpmath` proofs of closed-form weight-5 Euler-zeta moments ($2\mathcal{N}_0^{(2)} - 9\mathcal{N}_1^{(2)} \equiv 0$), float-free Sturm/Taylor-shift Farkas `IIS` certificates for `(2,0), (3,1), (3,2), (5,2)` across all $D \ge 4$ with minimal RREF supports `(1, 2, 1, 2)`, the all-$p$, all-$D$ `20 : 5 : 7` Wigner-$6j$ Cauchy hierarchy and unconditional linear-Regge bound ($K_* = 0.6135003482$), and the general-$J$ $S_3$ rank law $\operatorname{rank}(\Lambda_{\le J}^{(J)}) = J - \lfloor J/3\rfloor$.
- `02_solve.py` (`02_solve.json`): `100` `HiGHS` LP vs. exact `DomainMatrix(QQ)` primal/dual solves (`0` disagreements, `0.0` exact rational residual) and `245` `58`-digit `mpmath` vs. exact-$\mathbb{Q}$ Gegenbauer jet checks (`<= 1.10e-56`).
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): Degree `k = 6..20` nullspace dimension laws and cumulative feasibility (`110` exact-$\mathbb{Q}$ equations through $k = 16$; `200` LP equations through $k = 20$, `KT1`), sharp $\eta_{\mathrm{crit}} = 20/7$ phase transition and two-slope Euler Regge-slope drift (`KT2`), $D = 4..11$ dimension sweep separating all-$D$ group theory from $D_{\mathrm{crit}} = 10$ partial-wave positivity (`KT3`), and zero-primal-dual-gap `1,012`-subset exact `Fraction` Bland-Simplex census uncovering `{0, 1, 5, 7}` and `{0, 3, 5, 7}` at $J = 4$ (`KT4`).
- `04_figures.py` & `figures/`: `300 DPI` publication figures (`fig1`--`fig4`).

```bash
# Run domain-isolated smoke check from reproducibility archive root:
python3 -B run_smoke_tests.py --domain gravity
```

***

## AI-Assisted Workflow Disclosure

Subquadratic's `SubQ Savant 1.4` (`subq-savant-1.4`) assisted with full-text multi-paper literature synthesis and independent cross-family auditing of code-to-equation parity and prior-art attribution, and Google Gemini (via Google Antigravity) assisted with workflow orchestration, code scaffolding, manuscript drafting, and multi-round blinded adversarial critique. No analytical theorem, numerical value, or bibliographic citation rests on unverified model output: all theorems are proved explicitly and verified symbolically in `SymPy` and exact rational arithmetic, all quantitative outputs come from deterministic dual-solver Python scripts synchronized automatically into LaTeX macros, and all references were verified against upstream arXiv/DOI records. The author takes full responsibility for all scientific content.
