# Bromwich Complex-Frequency Spectroscopy, Causal Reflective-vs-Transmissive Asymmetry, Exceptional-Point Cancellation, and Cayley--Darboux Resolvent Bounds in Black Hole Ringdown

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24899046.svg)](https://doi.org/10.5281/zenodo.24899046)

**Scientific Realm:** Gravitational Physics & Black Hole Perturbation Theory (`domains/gravity/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.24899046`](https://doi.org/10.5281/zenodo.24899046) | `v3.0.0` Record [`10.5281/zenodo.24899047`](https://zenodo.org/records/24899047) (Archive Concept DOI [`10.5281/zenodo.24641734`](https://doi.org/10.5281/zenodo.24641734))  
**Standalone Technical Report:** [report.pdf](report.pdf) (`25` pages, `317` synced macros, `48` references)  
**Ledger Claims:** `CLM-WS14-01` (`PROVEN_ANALYTIC`), `CLM-WS14-02` (`CAVEATED`), `CLM-WS14-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** When two black holes collide and merge, the newly formed remnant rings like a struck bell before settling down, radiating gravitational waves whose pitch and fade-out rate encode its mass and spin. Recent theoretical work revealed a troubling surprise: adding even a tiny, distant bump of matter or a subtle modification near the event horizon can shatter the mathematically defined ringing frequencies across the complex frequency plane. If those ringing frequencies are so fragile, how can gravitational-wave astronomers tell the difference between three very different physical possibilities: a true modification of gravity right at the black hole's light ring, a distant shell of astrophysical gas or dark matter sitting far outside the black hole, or an exotic horizonless surface lurking deep near where the event horizon should be?

**What failed and what worked.** A natural hope was that weighting the recorded gravitational wave with a smooth, exponentially decaying time filter (shifting the frequency measurement off the real axis into the causal upper half of the complex plane, a procedure called Bromwich complex-frequency spectroscopy) would wash out all distant disturbances equally while leaving only local strong-gravity physics near the light ring. That blanket expectation failed on three decisive fronts. First, an exterior shell of matter located between the black hole and Earth does not wait for a delayed echo: the main outgoing gravitational wave passes straight through the shell on its way out, picking up an unavoidable, zero-delay timing shift that mimics a local modification of gravity regardless of the shell's shape. Second, abruptly slicing off the start of a noisy ringdown record creates artificial edge jumps that spoil exact mathematical equivalence between gravitational-wave strain and curvature measurements by more than fifty percent unless identical smooth fade-in ramps are applied to the same measured quantity in both data and model. Third, at current Advanced LIGO ringdown signal-to-noise ratios near thirty, detector noise swamps this passive timing diagnostic across all four modeled observatories. What worked, however, is a sharp physical separation driven by causality and exact operator bounds. Because any exotic reflective surface deep inside the light ring is causally hidden until a round-trip echo returns, increasing the exponential time damping makes a deep thirty-gravitational-time cavity benchmark collapse by more than eight hundred times (dropping a hundredfold below an equal-energy local shift); more generally, strong exponential decoupling persists down to a light-travel depth of twelve gravitational times (round-trip echo delay exceeding twenty-four gravitational times) for moderate-to-strong reflectors (or sixteen for weak reflectors), while its decay slope directly measures the cavity depth without ever fitting unstable ringing poles. Along the way, we proved that the same complex-frequency timing observable stays rock-solid even when two ringing modes collide and their individual amplitudes blow up, and we proved an exact operator bound showing why standard energy-norm stability maps differ only modestly between odd- and even-parity black hole waves even though arbitrary internal coordinate reshufflings can inflate those maps ten-thousandfold.

**Why it matters.** Gravitational-wave observers preparing for next-generation detectors such as the Einstein Telescope, Cosmic Explorer, and the space-based LISA observatory need ringdown tests that are immune to mathematical coordinate artifacts, immune to colliding-mode blowups, and honest about what noise and causality allow. Our results show that passive complex-frequency timing spectroscopy is not a universal eraser for distant astrophysical matter, nor an Advanced LIGO single-event discovery tool at moderate loudness; instead, it is a sharp, model-agnostic discriminator between deep near-horizon echo cavities and prompt light-ring or exterior-shell phase shifts at third-generation and space-based signal-to-noise ratios (roughly thirty-six to forty-five for raw third-generation observatories, or eighty to ninety-seven across space-based and ground detectors with causal bandpass filtering), directly complementing real-frequency greybody transmission diagnostics.

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (`25` pages, Plain-Language Summary, `3` theorems, dual-solver verifications, and `4` operational stress tests).
- `CHARTER.md`, `REPORT.md` & `REFEREE_AUDIT.md`: Stream hypothesis charter, verification report, and dual-family referee audit record.
- `01_derive.py` (`01_derive.json`): Symbolic `SymPy` and `50`-digit `mpmath` proofs of the right-regularized Causal Cayley--Darboux Resolvent Identity, Kato holomorphicity $\pm \delta^{-1/2}$ exceptional-point residue cancellation, and causal reflective-vs-transmissive forward-scattering Born/WKB-DWBA group-delay splitting.
- `02_solve.py` (`02_solve.json`): Minimal-gauge hyperboloidal Chebyshev--Lobatto pseudospectra ($N = 40, 60, 80, 100$), $\kappa_2 = 10^4$ interior-similarity invariance test, scattering transfer-matrix solver, and $1+1\mathrm{D}$ 4th-order RK4/FD time-domain ringdown evolutions (`3.99` Richardson convergence order).
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): Start-time truncation & cosine pre-taper commutator test (`KT1`), `2,000`-trial colored-noise PSD frontier across aLIGO O4, ET-D, Cosmic Explorer 40 km, and LISA (`KT2`), 2D cavity depth-vs-reflectivity phase map (`KT3`), and exterior shell profile & multipole WKB-DWBA universality test (`KT4`).
- `04_figures.py` & `figures/`: `300 DPI` publication figures (`fig1`--`fig4`).

```bash
# Run domain-isolated smoke check from reproducibility archive root:
python3 -B run_smoke_tests.py --domain gravity
```

***

## AI-Assisted Workflow Disclosure

Subquadratic's `SubQ Savant 1.4` (`subq-savant-1.4`) assisted with full-text multi-paper literature synthesis and independent cross-family auditing of code-to-equation parity and prior-art attribution, and Google Gemini (via Google Antigravity) assisted with workflow orchestration, code scaffolding, manuscript drafting, and multi-round blinded adversarial critique. No analytical theorem, numerical value, or bibliographic citation rests on unverified model output: all theorems are proved explicitly and verified symbolically in `SymPy`, all quantitative outputs come from deterministic dual-solver Python scripts synchronized automatically into LaTeX macros, and all references were verified against upstream arXiv/DOI records. The author takes full responsibility for all scientific content.
