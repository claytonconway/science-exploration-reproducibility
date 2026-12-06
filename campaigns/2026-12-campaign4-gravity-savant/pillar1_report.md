# Campaign 4 Pillar 1 Discovery & Wave 1 Scout Report (`C4-P1`)

**Pillar:** Strong-Field Black Hole Perturbation Theory, QNM Spectral Instability/Ringdown & Wave-Optics GW Lensing  
**Corpus:** `30` full-text arXiv `.tex` papers (`2020--2026`, `3.77 MB` cleaned TeX, `1.15M` bundled tokens with `science-exploration` & `poincare-sphere` ledgers, `intent/`, `sparks.jsonl`, and Gallier Ch. 17)  
**Savant Bundle:** `06f69a4e6e2ebc66` (`subq-savant-1.4`, `reasoning_effort="low"`, `6` runs, `\$0.623` total, `99.99%` peak cache hit on Q1)  
**Wave 1 Scouts Executed:** `WS-14` (`NARROWED`, high-priority Wave 2 candidate) and `WS-15` (`NARROWED`, clean companion Wave 2 candidate)

***

## Plain-Language Summary

**The everyday question.** When two black holes merge, the newly formed black hole rings like a struck bell, sending out gravitational ripples that carry fingerprints of its mass, spin, and surrounding space. Scientists face two puzzling headaches when reading those ripples. First, mathematical tests show that adding even a tiny speck of matter far away from a black hole can wildly scramble its textbook ringing frequencies, and changing the mathematical yardstick used to measure that fragility can swing the reported sensitivity by factors of ten to a thousand, even though the actual early ripple looks nearly unchanged. Second, when gravitational waves pass near a galaxy in certain modified theories of gravity, the galaxy's core acts like a funnel whose sharpest tip raises a subtle question: does the exact microscopic structure hidden at the center of the galaxy secretly change the wave far away?

**What failed and what worked.** For black hole ringing, we tested an idea borrowed from acoustic horn design: apply a smooth mathematical fade-out to the recorded gravitational-wave ripple so late echoes fade away exponentially while genuine near-black-hole changes stay visible, using a time-delay measure that never depends on arbitrary mathematical yardsticks. That simple idea revealed an unexpected split in how nature actually works. If an exotic hidden wall sits *behind* the black hole's light ring (close to the horizon), the fade-out method works brilliantly: the early signal is completely shielded, the late echo collapses by nearly `867x`, and its fade-out slope directly measures the hidden cavity's depth without ever fitting fragile frequencies. However, if a shell of astrophysical matter sits *outside* the black hole along the line of sight to Earth, the idea **fails** as a simple filter: the outgoing ripple must pass directly *through* that shell on its way to our detectors, picking up an immediate delay that mimics a change to the black hole itself. Realistic detector noise in today's LIGO instruments also washes out this fade-out test at ordinary loudness, restricting it to ultra-loud signals expected from next-generation observatories like Cosmic Explorer and LISA, and requiring a smooth start ramp rather than an abrupt cut of the signal. For modified-gravity galaxy lensing, we proved that an unexamined positive-coupling zone mathematically allows hidden central boundary effects, yet testing a realistic smooth galaxy core showed that a purely repulsive dark-matter core automatically erases that ambiguity as the core shrinks; only sizable galactic cores or a dense, attractive central object tuned near a resonance actually alter the passing gravitational wave.

**Why it matters.** These results give gravitational-wave astronomers two sharp, practical guardrails. First, frequency-domain fragility charts treat near-horizon exotic walls and exterior dust shells as near twins, but real time-of-flight physics splits them cleanly: fade-out delay spectroscopy can passively measure hidden near-horizon cavities in future ultra-loud detections, while exterior shells leave an unavoidable immediate phase delay that cannot be filtered away by time-windowing alone. Second, theorists studying modified-gravity wave lensing now have both an exact mathematical map of where central boundary conditions matter and a clear warning not to chase phantom core ambiguities in smooth repulsive dark-matter halos unless a compact attractive core is present.

***

## 1. Corpus Assembly & SubQ Savant Full-Text Synthesis

We assembled `30` full-text arXiv `.tex` sources (`archive/raw_inputs/campaign4_corpora/pillar1/corpus_manifest.json`) spanning three subtopics:
- **Subtopic A (11 papers, QNM pseudospectra, EPs & hyperboloidal foliations):** `2004.06434`, `2105.03451`, `2111.05415`, `2205.08547`, `2507.11663`, `2511.17067`, `2512.16372`, `2604.13182`, `2610.06954`, `2610.40323`, `2611.00853`.
- **Subtopic B (10 papers, nonlinear QNMs, echoes & greybody spectroscopy):** `2208.07380`, `2401.15516`, `2405.10270`, `2407.15191`, `2505.23895`, `2601.05734`, `2603.07469`, `2605.15429`, `2606.03256`, `2612.03836`.
- **Subtopic C (9 papers, wave-optics GW lensing & ringdown start-time bounds):** `2008.12814`, `2212.11960`, `2509.08099`, `2512.23933`, `2605.21584`, `2609.09704`, `2610.18958`, `2611.05472`, `2611.22618`.

### Key Savant Full-Text Findings & Pre-Build Prior-Art Catches
1. **Cross-subfield contradiction triage (`savant_q1.md`):** Anchored 4 cross-paper assumption collisions to exact LaTeX labels and caught pre-build that Collision 3 (`2401.15516` vs. `2405.10270` quadratic QNM parity ratio) was already resolved in `2405.10270` and `2505.23895` (`eq:quadraticRatio_schwarschild`), avoiding wasted build time.
2. **Cross-program tool collisions (`savant_q2.md`):** Linked `CLM-WS02-01` (EP Butterworth `1/N` area collapse) to `2511.17067` / `2610.40323` EP pseudospectra, `CLM-WS07-01` (Schur elimination) to `2610.40323` `eq:schur-discriminant`, and Gallier Ch. 17 Prop. 17.7 to `2604.13182` `eq:Pi_Flux_Orthogonality` (proving why no positive-definite norm can render the hyperboloidal QNM generator normal).
3. **Full-text `spark_binding` novelty gate (`savant_spark_binding.md`):** Audited all `30` full-text papers for both candidate mechanisms, confirming `0` matches for (i) Bromwich complex-frequency group-delay ringdown spectroscopy paired with Darboux/TSI resolvent bounds, and (ii) positive-coupling Weyl limit-circle classification (`0 < sigma_v^2 * xi < 3/16`) and finite-core scale-anomaly selection in curvature-coupled SIS lensing.
4. **Warm-cache telemetry note:** Q1 achieved a **`99.99%` prefix cache hit** (`1,148,160 / 1,148,227` tokens, `\$0.0168`, `7.1x` cheaper than cold) when reusing the warm `query` prefix; Q2, Q3, and `spark_binding` incurred cold input charges (`0%` cache hit, `\$0.118--\$0.125` each) due to prompt-prefix/system-prompt changes or backend replica eviction at `1.15M` tokens. Total Pillar 1 Savant spend: `\$0.623` (`0` truncations, `0` zero-visible outputs).

***

## 2. Blinded 4-Lens `serendipity-maximizer` v2.2 Scan

- **Abstracted Tension:** Separating genuine physical parameter shifts from norm/variable/truncation artifacts in an open dispersive wave-scattering system within a finite noisy passive observation window.
- **Blindness Audit:** `4/4` subagents passed `verified_clean` (`0` workspace reads/execs).
- **Grounded Convergent Pair (`[boundary_decoupling AND reversible_dissipation_deadband]`):**
  - `cand_0` (Acoustic Waveguides, Move D): Passive Bromwich complex-frequency scale shift ($\omega \to \omega + i\Gamma$) + branch-free complex group-delay mismatch $\Delta D_\Gamma(\omega)$.
  - `cand_2` (Intertidal Marine Biomechanics, Move B): Causal-horizon conjugate boundary-flux partition $(D_1^2, D_2^2, \rho_c)$.
- **Ambient Discovery Banked (`SPK-20261206-7F1A`, Move A):** Unexpected **Causal Reflective-vs.-Transmissive Asymmetry** uncovered during `WS-14` testing.

***

## 3. Wave 1 Fast-Falsification Scout Scorecard

| Lane | Sandbox | Verdict | Exact Baseline & Dual-Solver Parity | Key Effect / Theorem Verified | Hostile Kill-Test Boundaries | Recommend Wave 2? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`WS-14`** | `sandbox/sbx_14_bromwich_qnm_stability/` | **`NARROWED`** | 55-digit Leaver vs. `N=40` hyperboloidal Chebyshev `4.43e-13`; RW vs. Z `5.54e-13`; greybody unitarity `9.92e-13`; `1+1D` PDE refinement `3.41e-4`; SymPy Darboux `0` (`5.88e-11` hyp defect) | Darboux bound `100%` satisfied (`kappa_GE = 203.94`, Z/RW `[1.003, 1.377]`); $\kappa=10^4$ similarity blows up resolvent `1,424x` while Bromwich $\Delta D_\Gamma$ is invariant (`2.13e-14`); EP2 $\pm\delta^{-1/2}$ cancels to exact $O(\delta)$; interior ECO (`a=-30M`) collapses `866.7x` (`93.5x` vs. local, Lens B $\rho_c = 2.44\times 10^{-14}$, slope `-79.58M`) | **KT-0 FALSIFIED** for exterior shells (`a=+30M`: zero-delay Born transmission `9.85e-2`, slope `18.29M` vs. local `18.00M`, Born RMS ratio `1.091`); **KT-1** hard $t_0$ cut breaks $h \leftrightarrow \Psi_4$ (`57.6%` -> `0.92%` via `6M` cosine pre-taper); **KT-2** aLIGO O4 `SNR=30` killed (`sep_z = 0.36`), CE/LISA `SNR=300` survives (`sep_z = 6.46`); **KT-3** requires $|a| \gtrsim 12M$ | **YES (Primary Pillar 1 Track)** |
| **`WS-15`** | `sandbox/sbx_15_weyl_limit_circle_lensing/` | **`NARROWED`** | 50-digit GR Coulomb `5.90e-38`, Helmholtz `9.62e-26`; `mpmath` vs. `SciPy` DOP853 `9.74e-8`; unitarity `1.34e-51` (`mpmath`) / `1.11e-16` (`SciPy`); SymPy `x_crit = 3/16` exact | Positive window $0 < \sigma_v^2 \xi < 3/16$ is Weyl limit-circle (missed by `2605.21584`); `S_0` dispersion `0.0` at $\kappa=0$ vs. `1.954` at $\kappa=1$ (`305.8%` static $G_0$ shift); $\kappa = -0.5$ bound state `q_b = 1.1209` verified by shooting | **KT-1A FALSIFIED** for singular $r_c \to 0$ purely repulsive smooth CIS halos: $\kappa_{\text{eff}} = c_{\text{CIS}} r_c^{\sqrt{1+16\sigma_v^2\xi}} \to 0$ (`5.09e-10` constant spread over 3.4 decades) uniquely selects Friedrichs $\kappa = 0$; **KT-1B** finite core $r_c/R_E = 0.10$ gives `0.0126 rad` (`1.66x` limit-point control); **KT-2** central attractive core resonance activates **`2.487 rad`** even at $r_c/R_E = 10^{-3}$ | **YES (Sharp Analytical Companion)** |

***

## 4. Literature Sources & Compliance Notice

Searches and source downloads used `literature-search-arxiv`, `literature-search-openalex`, and `paper-finder`. Users are responsible for complying with arXiv API terms (https://info.arxiv.org/help/api/index.html), OpenAlex terms (https://help.openalex.org/), and individual paper licenses. All 30 corpus papers used:
https://arxiv.org/abs/2004.06434, https://arxiv.org/abs/2008.12814, https://arxiv.org/abs/2105.03451, https://arxiv.org/abs/2111.05415, https://arxiv.org/abs/2205.08547, https://arxiv.org/abs/2208.07380, https://arxiv.org/abs/2212.11960, https://arxiv.org/abs/2401.15516, https://arxiv.org/abs/2405.10270, https://arxiv.org/abs/2407.15191, https://arxiv.org/abs/2505.23895, https://arxiv.org/abs/2507.11663, https://arxiv.org/abs/2509.08099, https://arxiv.org/abs/2511.17067, https://arxiv.org/abs/2512.16372, https://arxiv.org/abs/2512.23933, https://arxiv.org/abs/2601.05734, https://arxiv.org/abs/2603.07469, https://arxiv.org/abs/2604.13182, https://arxiv.org/abs/2605.15429, https://arxiv.org/abs/2605.21584, https://arxiv.org/abs/2606.03256, https://arxiv.org/abs/2609.09704, https://arxiv.org/abs/2610.06954, https://arxiv.org/abs/2610.18958, https://arxiv.org/abs/2610.40323, https://arxiv.org/abs/2611.00853, https://arxiv.org/abs/2611.05472, https://arxiv.org/abs/2611.22618, https://arxiv.org/abs/2612.03836.
