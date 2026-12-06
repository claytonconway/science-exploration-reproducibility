# Lane WS-14 Wave 1 Scout Notes (`sbx_14_bromwich_qnm_stability`)

**Verdict:** `NARROWED`  
**Execution:** `.venv/bin/python -B sandbox/sbx_14_bromwich_qnm_stability/probe.py` (`7.65s`, all floats finite RFC-8259)

***

## 1. Exact Baseline Recovery & Un-Clamped Physical Invariants

- **55-digit `mpmath` Leaver vs. `N = 40` minimal-gauge hyperboloidal Chebyshev:** Schwarzschild $\ell = 2, s = 2$ fundamental QNM $\omega_{20} M = 0.3736716844180418 - 0.0889623156889357i$ recovered to `4.43e-13` (RW vs. Zerilli isospectrality `5.54e-13`; first overtone `4.13e-10`).
- **Symbolic Chandrasekhar--Darboux factorization (`SymPy`):** $V_{\text{RW}} = W^2 - dW/dr_* - \beta^2$ and $V_{\text{Z}} = W^2 + dW/dr_* - \beta^2$ with $\beta = 2$ and $W(r) = 2 + 3(r-2)/[r^2(2r+3)]$ verified to exact algebraic `0`; discretized hyperboloidal intertwiner $D_{\text{Ch}}$ maps the RW fundamental eigenmode to Zerilli with defect `5.88e-11`.
- **Un-clamped scattering conservation (`SciPy` DOP853):** $\max |1 - |R|^2 - |T|^2| = 9.92\times 10^{-13}$, Wronskian flux residual `9.22e-12`, and `1+1D` PDE grid-refinement L2 convergence `3.41e-4` (`dr_* = 0.25M` vs. `0.125M`).

***

## 2. Core Findings & Unexpected Discovery

1. **Exact Darboux Intertwining Bound on Isospectral Pseudospectrum Asymmetry:** Despite exact Schwarzschild isospectrality (`5.54e-13`), hyperboloidal resolvent ratios $\|R_{\text{Z}}(\omega)\|_G / \|R_{\text{RW}}(\omega)\|_G$ span `[1.0026, 1.3773]` in the energy norm $G_E$ (`[0.9423, 1.3919]` in $G_{L^2}$), satisfying $\kappa_G(D_{\text{Ch}})^{-1} \le \|R_{\text{Z}}\|_G / \|R_{\text{RW}}\|_G \le \kappa_G(D_{\text{Ch}})$ (`100%` of probes, $\kappa_{G_E}(D_{\text{Ch}}) = 203.94$). Under a $\kappa = 10^4$ interior similarity transform, conventional resolvent norms blow up `1,423.7x`, whereas the passive asymptotic Bromwich complex group-delay mismatch $\Delta D_\Gamma(\omega)$ stays invariant to `2.13e-14` (scale/phase) and `4.92e-6` ($h \leftrightarrow \Psi_4 = \ddot{h}$ from quiet pre-arrival baseline).
2. **Exact EP2 Residue Cancellation:** On the holomorphic upper-half-plane Bromwich contour $\omega + i\Gamma$ ($\Gamma M = 0.05$), coalescing EP2 pole pairs with individual residue blowups $\pm (2\sqrt{\delta})^{-1} \to 500$ at $\delta = 10^{-6}$ cancel algebraically to exact linear smoothness $\Delta D_\Gamma / \delta \to 745.3$ (`O(delta)`).
3. **Unexpected Causal Reflective-vs.-Transmissive Asymmetry (`Anomaly A`):**
   - **Near-horizon ECO / interior cavity bumps ($a = -30M$, behind the light ring):** Strictly causally shielded in the prompt window (max prompt residual `3.86e-11`), collapse by **`866.7x`** across $\Gamma M \in [0.015, 0.10]$ with exponential log-slope **`-79.58M`** (`93.5x` suppressed relative to energy-matched local light-ring shift at $\Gamma M = 0.10$), and yield Lens B causal flux partition $\rho_c = 2.44\times 10^{-14}$. Sweeping $a \in [-40M, -3M]$ recovers $\tau_{\text{echo}}(a) = 2|a| + \Delta t_{\text{src}}$ cleanly down to $|a| \approx 12M$ (`97.46M -> 79.58M -> 58.92M -> 43.47M`) before merging into the local light-ring floor (`18.00M`).
   - **Exterior Cheung-et-al. environmental shells ($a = +30M$, between light ring and $\mathscr{I}^+$):** Falsify naive exponential Bromwich decoupling (`5.56x` decay, neg-slope `18.29M` vs. local `18.00M`, Lens B $\rho_c = 0.8264$)! Because the outgoing prompt wave must transmit through an exterior barrier on its way to $\mathscr{I}^+$, it incurs an unavoidable zero-delay Born forward-scattering group delay $\Delta D_{\text{Born}}(\omega + i\Gamma) \approx (\int \delta V\,dr_*)/[2(\omega + i\Gamma)^2]$ (observed/predicted RMS ratio `1.091` at $\Gamma M = 0.10$, prompt leakage `9.85e-2`), scaling algebraically like a local light-ring deformation.

***

## 3. Hostile Kill-Test Boundaries

| Kill-Test | Attack | Observed Result | Boundary / Status |
| :--- | :--- | :--- | :--- |
| **KT-0 (Exterior Shell)** | Cheung bump at $a = +30M$ | Prompt leakage `9.85e-2`; slope `18.29M` vs. local `18.00M` | **FALSIFIED** for exterior shells ($a > 0$); **SURVIVES** for interior ECOs ($a < 0$) |
| **KT-1 (Start Time $t_0$)** | Hard cut at $t_{\text{peak}} + 10M$ | $h \leftrightarrow \Psi_4$ error `57.6%` (`6M` cosine pre-taper: `0.92%`) | Requires quiet pre-arrival margin or smooth causal pre-taper |
| **KT-2 (aLIGO O4 / CE PSD)** | Colored noise, $M_f = 62 M_\odot$ | ECO vs. local `sep_z = 0.36` (`SNR=30`), `1.32` (`SNR=100`), `6.46` (`SNR=300`) | **KILLED** at aLIGO O4 SNRs (`15--30`); **SURVIVES** at CE/LISA SNRs (`>= 200--300`) |
| **KT-3 (Close ECO Cavity)** | Sweep $a = -40M \to -3M$ | Slope ratio vs. local drops `4.84x -> 2.16x` (`-12M`) `-> 1.34x` (`-3M`) | Requires cavity depth $|a| \gtrsim 12M$ ($\tau_{\text{echo}} > \tau_{220} = 11.24M$) |

***

## 4. Prior-Art Delta

- `0` hits on arXiv `gr-qc` and OpenAlex `title_and_abstract` for `pseudospectrum` + `group delay`/`Bromwich`; `0` matches across 30 full-text 2020--2026 Pillar 1 papers audited via `subq-savant-1.4`.
- **Recommendation for Wave 2:** Strong candidate for graduation (`ws_14`: exact Darboux/TSI intertwining bounds + Bromwich causal reflective-vs.-transmissive asymmetry theorem + Kerr/CE/LISA observability phase diagram).
