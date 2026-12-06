# Lane WS-15 Wave 1 Scout Notes (`sbx_15_weyl_limit_circle_lensing`)

**Verdict:** `NARROWED`  
**Execution:** `.venv/bin/python -B sandbox/sbx_15_weyl_limit_circle_lensing/probe.py` (`0.58s`, all floats finite RFC-8259)

***

## 1. Exact GR Baseline Recovery & Un-Clamped Physical Invariants

- **50-digit `mpmath` GR (`xi = 0`) baselines:** Static partial-wave Green function recovers $1/|\mathbf{r} - \mathbf{r}_s|$ to `5.90e-38`; finite-frequency outgoing Rayleigh sum recovers $e^{i\omega R}/R$ to `9.62e-26`; Takahashi--Nakamura point-mass amplification $F_{\text{PM}}(w, y)$ matches low-frequency $F \to 1$ (`5.87e-5` at $w = 10^{-5}$) and geometric-optics two-image interference at $w = 40, y = 0.8$ (`3.29e-3`).
- **Symbolic Weyl Limit-Circle Theorem (`SymPy`):** For the s-wave ($\ell = 0$) curvature-coupled SIS radial operator $-d^2/dr^2 + 4\sigma_v^2 \xi / r^2$ (`2605.21584`, Eq. `eq:radial_static`), both Frobenius branches $r^{1/2 \pm \nu_0}$ ($\nu_0 = \frac{1}{2}\sqrt{1 + 16\sigma_v^2 \xi}$) lie in $L^2(0, 1)$ iff $\sigma_v^2 \xi < 3/16$ (exact symbolic root `3/16`, exact Wronskian $-2\nu_0$ residual `0`). Thus the entire **positive repulsive** window $0 < \sigma_v^2 \xi < 3/16$ is Weyl limit-circle with deficiency indices $(1, 1)$ (missed by `2605.21584`, which flagged self-adjointness ambiguity only for negative $\xi < -1/(16\sigma_v^2)$).
- **Dual-Solver Cross-Check & Unitarity (`x = 0.10`, $\nu_0 = 0.8062$):** Closed-form 50-digit `mpmath` Bessel/Hankel self-adjoint S-matrix $S_0(\omega; \kappa)$ agrees with independent `SciPy` DOP853 radial ODE integration across $\kappa \in \{0, 0.5, 1.0, -0.5\}$ to `9.74e-8`, with unclamped unitarity $| |S_0| - 1 | = 1.34\times 10^{-51}$ (`mpmath`) and `1.11e-16` (`SciPy`).

***

## 2. Core Findings: Scale Anomaly vs. Friedrichs UV Selection

1. **Exact Scale Covariance vs. Scale Anomaly:** For the Friedrichs extension ($\kappa = 0$, implicitly fixed by `2605.21584`), $S_0(\omega; 0)$ has `0.0` frequency dispersion across $\omega \in [0.5, 1.5]$ (exact $|\omega|^{-2}$ scale covariance). Any non-zero extension $\kappa \neq 0$ breaks scale covariance via the mixing ratio $\alpha(\omega; \kappa) = \kappa (\omega/2)^{2\nu_0}\Gamma(1-\nu_0)/\Gamma(1+\nu_0)$ (`S0` dispersion `1.954` at $\kappa = 1.0$; static $G_0$ differs by `305.8%` from $\kappa = 0$ at $r/r_s = 0.5$).
2. **Exact Bound-State / Tachyonic Pole ($\kappa < 0$):** Every negative self-adjoint extension $\kappa < 0$ spawns a unique bound state at $q_b = 2[(-1/\kappa)\Gamma(1+\nu_0)/\Gamma(1-\nu_0)]^{1/(2\nu_0)}$ (`q_b = 1.1209` at $\kappa = -0.5$, independently confirmed via DOP853 shooting sign flip).
3. **Exact Repulsive-Core UV Selection Law (KT-1):** For a purely repulsive smooth Cored Isothermal Sphere $V_{\text{CIS}}(r) = 4\sigma_v^2 \xi / (r^2 + r_c^2)$, ODE matching across 3.4 decades ($r_c \in [10^{-4}, 0.25]$) proves the exact scaling law $\kappa_{\text{eff}}^{\text{CIS}}(r_c) = c_{\text{CIS}}\,r_c^{\sqrt{1 + 16\sigma_v^2\xi}}$ with constant $c_{\text{CIS}}$ to `5.09e-10` relative spread. Consequently, as $r_c \to 0$, purely repulsive halos **uniquely select the Friedrichs extension $\kappa = 0$**, falsifying generic singular-limit ambiguity for purely repulsive profiles!

***

## 3. Hostile Kill-Test Summary

| Kill-Test | Physical Regime | Observed Result | Status |
| :--- | :--- | :--- | :--- |
| **KT-1A ($r_c \to 0$ repulsive CIS)** | Smooth repulsive core $r_c = 10^{-3}$ | $\Delta \delta_0 = 1.02\times 10^{-5}\text{ rad}$ ($\kappa_{\text{eff}} \propto r_c^{1.612} \to 0$) | **FALSIFIED** for singular $r_c \to 0$ repulsive halos (selects Friedrichs $\kappa = 0$) |
| **KT-1B (Finite halo core)** | Astrophysical core $r_c / R_E = 0.10$ | $\Delta \delta_0 = 0.0126\text{ rad}$ vs. limit-point control `0.0076 rad` (`1.66x`) | **SURVIVES (modest)**: fractional-power $(r_c/R_E)^{2\nu_0}$ slower than $O(r_c^2)$ |
| **KT-2 (Attractive compact core)** | Inner attractive core at tiny $r_c = 10^{-3}$ | Resonant zero-energy pole $v_{\text{crit}}$ sweeps $\Delta \delta_0$ up to **`2.487 rad`** | **SURVIVES (strong)**: non-Friedrichs $O(1)$ phase shifts activated even at $r_c/R_E = 10^{-3}$ |

***

## 4. Prior-Art Delta

- `0` hits on arXiv `gr-qc` and OpenAlex `title_and_abstract` for `self-adjoint extension` / `limit-circle` + `gravitational lensing`; `0` matches across 30 full-text Pillar 1 papers audited via `subq-savant-1.4`.
- **Recommendation for Wave 2:** Clean analytical & numerical companion paper (`ws_15`: positive-coupling Weyl limit-circle theorem for curvature-coupled GW lensing, exact Friedrichs UV selection proof for repulsive cores, and resonant compact-core activation).
