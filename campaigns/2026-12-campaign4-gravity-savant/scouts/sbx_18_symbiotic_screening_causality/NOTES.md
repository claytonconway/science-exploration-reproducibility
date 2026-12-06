# Wave 1 Fast-Falsification Scout Notes: `WS-18`

**Lane:** `WS-18` (Campaign 4 Pillar 3: Modified Gravity Screening & EFT Positivity)  
**Verdict:** **`SURVIVED`** (exact analytical obstruction + 2-field canonical unfolding verified)  
**Primary Sources:** `arXiv:2610.36166` (Sirera, Baker, Burrage, Hallam, Naidoo 2026), `arXiv:2306.06639` (de Rham et al. 2023), `arXiv:2603.13986` (2026)

***

## 1. Exact Baseline Recovery & Dual-Solver Verification

- Recovered `arXiv:2610.36166` Eqs. `(eq:dimensionless_spherical)`, `(eq:Delta)`, `(eq:xVpCh_red)`, `(eq:eps_crit)`, and Figs. 1 and 4:
  - $G_0 = \Gamma(1/6)\Gamma(1/3)/(4\sqrt{\pi}) = 2.099869\dots$ verified against independent 50-digit `mpmath` quadrature (`max diff = 7.67e-20`).
  - Pure-Chameleon core elimination threshold $\epsilon_{\text{crit}} = 1.2990$ (exact `1.3005`, paper quotes `~1.3`).
  - Void ($\delta = -0.7, \epsilon = 0.1, \tilde{\alpha} = 2$) real-branch widening: $\beta_{\Delta}^{\max} / \beta_V^{\text{shift}} = 9.928\times$ (matching `2610.36166`'s quoted "factor of 10" to `0.7%`).
- **Dual-Solver Cross-Check:** `scipy.integrate.solve_bvp` (analytic Jacobian on `log y, I`) vs. independent IVP shooting (`DOP853` and `Radau` on `[1e-4, 3.5]`): max discrepancy `3.17e-10`.

***

## 2. Exact Analytical Theorems & Empirical Findings

1. **Universal Acoustic Trace Sum Rule (SymPy residual `0`, BVP max residual `1.78e-15`):**
   For every spherically symmetric solution of `2610.36166` extended by a quartic $k$-essence operator $+\kappa_4 X^2$ (`2306.06639`):
   $$c_r^2(x) + 2\,c_\theta^2(x) \equiv 2 + \frac{\epsilon\tilde{\alpha} - 3\kappa_4 (y'(x))^2}{\mathcal{G}^{tt}(x)}.$$
   At $\kappa_4 = 0$, every ghost-free region with $\Box y < 0$ (100% of void cores) satisfies $\mathcal{G}^{tt} < \epsilon\tilde{\alpha}$ and therefore $c_r^2 + 2 c_\theta^2 > 3$, proving **unconditional superluminality** ($\max(c_r^2, c_\theta^2) > 1$) for every $\beta > 0$. At $\beta = 0.025$ ($\delta = -0.7$), $c_r^2(0) = 1.1369$ and $\max_x c_r^2 = 1.6446$ (`1.4687` on a compensated Hamaus--Sutter--Wandelt ridge), vs. exact `1.0000` for the matched pure-Chameleon control ($\beta = 0$).
2. **Exact $8/9$ Central Ghost Ceiling & Inner-Wall Ghost Preemption:**
   At the void center $x \to 0$, exact algebra proves $\mathcal{G}^{tt}(0) = (\sqrt{D_0} - \epsilon\tilde{\alpha})/2$, locking the central no-ghost wall to $\beta_{\text{ghost}}(0) / \beta_\Delta(0) \equiv 8/9$ (`SymPy` exact) with $c_r^2(0) = c_\theta^2(0) \to +\infty$. Numerically, the void inner wall ($x \approx 0.912$) preempts the $8/9$ central bound even earlier at $\beta_{\text{ghost}}^{\text{wall}} = 0.03762$ (`70.74%` of $\beta_\Delta^{\max} = 0.05319$). Removing the trivial $\tilde{\alpha}^2 = 4$ normalization leaves only `1.756x` genuine dynamical ghost-free widening, 100% of which is superluminal.
3. **KT1: UV Triple-Crossing Positivity Collapse (`2306.06639` Eq. `galcons`):**
   Triple-crossing positivity mandates $g_k \ge g_3^2/16$, i.e. $\kappa_4 \ge \frac{\beta^2}{4\epsilon\tilde{\alpha}}(\Lambda_{\text{UV}} R)^2 > 0$. Exact differentiation proves $\partial F/\partial y' \equiv x^2 N_r(x)$ (`SymPy` residual `0`), so radial gradient collapse ($c_r^2 \to 0^+$) is identically a static halo saddle-node fold. On the symbiotic halo ($\hat{\rho}_{\text{in}} = 300, \hat{\rho}_{\text{bg}} = 3\times 10^{-4}, \epsilon = 1.5, \beta = 0.5$), Tricomi collapse destroys the real halo branch at $(\Lambda_{\text{UV}} R)_{\max} = 1.5495$ (forcing UV new physics right at the halo radius $R$, contradicting $\Lambda R \gg 1$), with **zero subluminal rescue window** because $-3\kappa_4(y')^2$ peaks at the $x \approx 1$ boundary layer and collapses it before canceling outer-shell $c_r^2 > 1$. At the void center ($y'(0)=0$), $\kappa_4 > 0$ has zero effect (`c_r^2(0) = 1.1369` unchanged at $\Lambda_{\text{UV}} R = 1$).
4. **KT2 & KT3: Non-Spherical $\ell = 2$ Quadrupole & Two-Field Canonical Unfolding:**
   On the symbiotic halo, the axisymmetric $\ell = 2$ Monge--Ampere perturbation shifts screening relative to $\ell = 0$ (`0.4865x` at $x = 1.0$, `0.7237x` at $x = 1.5$). Unfolding the single-field derivative operator into our serendipity-convergent 2-field canonical kinetic metric $f(\psi) > 0$ (`cand_2` / `2603.13986`) restores exact $c_r^2 \equiv c_\theta^2 \equiv 1$ and strictly positive kinetic eigenvalues (`min_K = 0.2034`) across both halos and voids, trading derivative pathologies for an exact $2\times 2$ Hessian Schur-complement tachyonic ceiling $g_{\text{int}} < 1.7471$.

***

## 3. Prior-Art Delta & Wave 2 Recommendation

SubQ Savant `spark_binding` across all 32 bundled Pillar 3 `.tex` papers confirmed **`0` exact full-text overlaps** on all four sub-claims (trace sum rule, $8/9$ central ghost ceiling and wall preemption, triple-crossing UV positivity Tricomi ceiling $(\Lambda_{\text{UV}} R)_{\max} = 1.55$, and $\ell = 2$ / 2-field canonical unfolding). **Strongly recommended for Wave 2 graduation.**
