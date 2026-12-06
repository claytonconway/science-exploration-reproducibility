# Cold Blinded Referee Audit History: ws_14_bromwich_qnm_stability

**Stream:** `streams/ws_14_bromwich_qnm_stability/` (Campaign 4 Pillar 1, Lane `WS-14`)  
**Automated Schema & Residual Audit (`physics_audit_results`):** `PASS` (`0 P0`, `0 P1`, `4/4` Hostile Kill-Tests)  
**Cold Blinded `referee-critic` Final Verdict:** **`PASS`** (Round 5: `P0 = 0`, `P1 = 0`, `P2 = 4`)  
**Date:** 2026-12-06

***

## Summary of Blinded Review Rounds

Every referee round invoked a fresh `referee-critic` subagent cold, providing ONLY the six stream artifacts (`CHARTER.md`, `01_derive.py`, `02_solve.py`, `03_kill_tests.py`, `results.json`, `REPORT.md`) without author chain-of-thought or prior-round narrative.

| Round | Subagent ID | Verdict | `P0` | `P1` | `P2` | Key Outcomes & Remediations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Round 1** | `29baf4ad-8fe7-4a57-9c37-f51a088f1c19` | `FAIL` | `2` | `6` | `4` | Embedded official Hild et al. (2011, `ET-0000A-18`) ET-D xylophone PSD; raised FFT padding to `n_pad = 32768` (ground) / `131072` (LISA) with `2x` convergence check; fixed exact sector-dependent $c_3^{\mathrm{Z}} = -(2L+6) - 12/\lambda$ (`iso_diff` dropped `9.37e-8 -> 2.91e-9`) and `Radau` cross-check on both RW and Z; restricted similarity control strictly to interior nodes in $G_E$ (`10,048.6x` blowup vs. `1.59e-10 M`); separated Laplace IBP (`0.84%`) vs. `[d^2/dt^2, w]` commutator (`19.52%`) in `KT1`; added adaptive $t_{\max} \le 240M$ in `KT3`; cited Kato; restored $1/M$ in $\beta_\ell$; dynamic f-strings in `results.json`. |
| **Round 2** | `f626f5fa-7583-49a7-8c75-a762922153de` | `CONDITIONAL_PASS` | `0` | `5` | `4` | Switched Theorem 1 intertwiners to right-regularized $T_+^{\mathrm{R}} = D_+ U_{\mathrm{RW}}, T_-^{\mathrm{R}} = D_- U_{\mathrm{Z}}$ with $N \in \{40, 60, 80, 100\}$ saturation ladder (`1.700 -> 1.663` for $\ell=2$, `2.639 -> 2.192` for $\ell=3$) and distributed Cayley identity; replaced noise-only bandpass with genuine causal Butterworth `sosfilt` applied jointly to `h + n` and `h_0` at fixed full-band SNR; added explicit `threshold_reached: bool` and censored `> 500` lower bound for raw LISA; fixed Theorem 2 dimensionful units (`M^-2`, `M`, `M^3`); added classical Schwarzschild/QNM/echo citations; fixed full-grid trapezoid normalization in `KT4` (`max WKB-DWBA err = 1.99%`). |
| **Round 3** | `98e03dd7-9b86-4229-919b-b21e2b0ae358` | `FAIL` | `1` | `3` | `4` | Fixed factor-of-2 normalization slip in `REPORT.md` Theorem 1 continuum $\mathcal{H}_E$ boundedness proof and verified $\tilde{\phi}'$ (with exact $\gamma'\psi$ cancellation) symbolically to `0` in `01_derive.py` alongside direct $D(L_{\mathrm{RW}})$ bounds for $\tilde{\phi} \in L^2_{q_{\mathrm{Z}}}$ and $\tilde{\psi} \in L^2_w$; logged matched-$\Gamma M = 0.085$ noiseless `KT2` raw vs. causal-BP diagnostics (`38.00x` vs. `37.82x`, causal group-delay shift `8.9M`, `e^{0.085 x 8.9} = 2.13x`); qualified LHP Blaschke prefactor (`> 1`) vs. real-axis/UHP operator-norm product; explicitly defined causal boundary-flux partition $\rho_c$ and scrubbed `"Lens B"`; added Warnick (2015) and Gasperín & Jaramillo (2022) citations; aligned 16-digit Leaver real parts across `01_derive.py` and `02_solve.py` (`9.60e-14`, `2.66e-14`). |
| **Round 4** | `ee6cc468-9857-47ec-98a8-2782441123d5` | `CONDITIONAL_PASS` | `0` | `5` | `4` | Aligned `REPORT.md` causal group-delay numbers exactly with `results.json` (`8.9M`, `2.13x`); corrected standard-deviation (`2.15x`) vs. variance (`4.61x`, $e^{2\Gamma\Delta t_{\mathrm{gd}}} = 4.54\times$) wording in `KT2`; fixed Theorem 2 `results.json` units metadata (dimensionless upper-right Jordan coupling); distinguished `~9.6%` leading $V_0(r_*)$ background shift from genuine finite-$\mathcal{I}_V$ nonlinear Born WKB-DWBA residuals (`[1.0109, 1.0530]` RMS, `16.95%--20.16%` complex error); added greybody-factor stability prior art (Kyutoku et al. `2207.11264`, Oshita 2024, Rosato et al. `2406.01692`) with exact $\Gamma = 0$ vs. $\Gamma > 0$ delta; resolved `KT3` `|a| < 12M` vs. `|a| >= 12M` inequality; made $m$-dissipativity and smooth-core extension explicit; scrubbed remaining `lens_b_*` internal keys in `.py` scripts. |
| **Round 5** | `75b5ba2d-9e11-4d85-b3bc-84df058063ea` | **`PASS`** | **`0`** | **`0`** | `4` | All 7 audit axes passed cold from first principles (Conventions/Signs/Units, Theorem Hygiene, Numerical Integrity & Zero Clamping, Kill-Tests & Matched Controls, Domain of Validity Honesty, Prior-Art Attribution, Cross-Artifact Parity). Only 4 minor editorial `P2` polish notes remained (noted below for manuscript drafting). |

***

## Final Round 5 Clearance Details (`75b5ba2d-9e11-4d85-b3bc-84df058063ea`)

- **Overall Verdict:** `PASS`
- **Blocking (`P0`):** `0`
- **Major (`P1`):** `0`
- **Minor Polish (`P2`, `4` non-blocking notes recorded for paper drafting):**
  1. Update inline banner comment at `03_kill_tests.py:532` from `4th-order Butterworth` to `8th-order causal Butterworth (4th-order prototype, 4 SOS sections)` (already accurately stated in `results.json`, `CHARTER.md`, `REPORT.md`, and `03_kill_tests.py:717`).
  2. When transferring Theorem 1's continuum proof into the paper, cite smooth resolvent regularity $U(C^\infty([0,1])^2) \subset C^\infty([0,1])^2$ (Warnick 2015) or restrict first to the dense subspace $(\beta_\ell I + i L_{\mathrm{Z}})^2 C^\infty([0,1])^2$ before extending by boundedness.
  3. Distinguish the plateaued $\ell = 2$ right-Cayley product (`1.700 -> 1.663`, varying `0.18%` over $N = 80..100$) from the still-decreasing $\ell = 3$ sequence (`2.639 -> 2.192`, `-5.0%` over $N = 80..100$, optionally extending $\ell = 3$ to $N = 120, 140$ in the manuscript).
  4. Cite Kastha et al. (*Phys. Rev. D* 98, 124033, 2018) explicitly for the 7-term CE 40 km analytical PSD fit in the manuscript, align `results.json` `conventions.hyperboloidal_minimal_gauge` to note `N = 40..100` for the saturation ladder, and specify `(across N = 40, 60)` next to the union LHP ratio range in the executive summary.
