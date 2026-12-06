# Lane WS-17 Wave 1 Scout Notes (`sbx_17_coreshell_csl_dp_inversion`)

**Verdict:** `SURVIVED`  
**Execution:** `.venv/bin/python -B sandbox/sbx_17_coreshell_csl_dp_inversion/probe.py` (`1.50s`, all floats finite RFC-8259)

***

## 1. Exact Baseline Recovery & Un-Clamped Physical Invariants

- **Davila & Milburn (`arXiv:2608.05972`) baseline recovery:** Point-particle GRW crossover $x_* = 1.911038\,\text{nm}$ ($\ell_* = 1.745130\times 10^{-13}\,\text{m}$), exact homogeneous-sphere DP kernel $K_{\text{DP}}^{\text{sph}}(1) = 0.31875$, and all 4 Table `tab:two-layer-scan` entries recovered to rounded paper precision: dense core `(0.2436 vs. 0.244, 3.4804 vs. 3.480)` and shell weighted `(1.2445 vs. 1.244, 1.7850 vs. 1.785)`.
- **Un-clamped invariants & dual-solver cross-check:** Homogeneous identity $\mathcal{A}_{f,1}(s,a) = 1$ holds to `0.00e+00`; all $2\times 2$ Gram matrices are strictly positive definite (minimum eigenvalue `1.49e-6`); exact real-space sphere-average cross-kernel matches direct Fourier quadrature to `1.61e-9`; `SciPy` adaptive quadrature matches independent **50-digit `mpmath`** to **`4.44e-16`** (`0.00e+00` on `CE1` and `CE2`).

***

## 2. Core Theorem & Constructive Refutation of the Core-Shell Inversion Conjecture

1. **Exact $2 \times 2$ Generalized Rayleigh-Quotient Structure:** Because the two-layer form factor $F_{f,\eta}(u) = (1 - t) F_{\text{sph}}(u) + t F_{\text{sph}}(fu)$ is strictly affine in $t(\eta) = (\eta - 1)f^3 / [1 + (\eta - 1)f^3]$, the profile amplification factor is an exact Rayleigh quotient of two $2\times 2$ symmetric positive-definite Gram matrices:
   $$\mathcal{A}_{f,\eta}(s, a) = \frac{1}{Q_{\text{hom}}(s,a)} \frac{\mathbf{v}(t)^T \mathbf{A}_{\text{CSL}}(s,a,f)\,\mathbf{v}(t)}{\mathbf{v}(t)^T \mathbf{A}_{\text{DP}}(a,f)\,\mathbf{v}(t)}, \qquad \mathbf{v}(t) = \begin{pmatrix} 1-t \\ t \end{pmatrix}.$$
   `SymPy` confirms the numerator of $\partial_t \mathcal{A}$ has exact degree `2` in $t$: its stationary points are the two generalized eigenvectors of $(\mathbf{A}_{\text{CSL}}, \mathbf{A}_{\text{DP}})$. Whenever the principal generalized eigenvector lies inside $[t(M^{-1}), t(M)]$, the global maximizer over $\eta$ is strictly interior, **not** an extreme branch.
2. **Full 2D Refutation of Conjecture `[Core-shell inversion]` (`2608.05972` Sec. VI):** Scanning the full 2D domain $(f, \eta) \in [0.005, 0.9995] \times [M^{-1}, M]$ (explicitly including the thin-shell limit $f \to 1$) finds **strict 2D interior global counterexamples at `17/32` grid points** across $a \in \{0.2, 0.5, 1.0, 2.0\}$ and $s = R/r_C \in [1.5, 3.5]$. Three 50-digit `mpmath`-certified counterexamples at $M = 100$:
   - **`CE1` ($s = 2.0, a = 0.2$):** Interior $(f^* = 0.6576, \eta^* = 1.7630)$ gives **$\mathcal{A}^* = 1.06081360$** (`+6.07%` above both extreme branches: best shell `0.99999981`, best core `1.00011096`).
   - **`CE2` ($s = 3.0, a = 0.2$):** Interior $(f^* = 0.6588, \eta^* = 3.2536)$ gives **$\mathcal{A}^* = 1.16690765$** (`+8.00%` above best core `1.08046546` and best shell `0.99999981`).
   - **`CE3` ($s = 2.5, a = 1.0$):** Interior $(f^* = 0.6599, \eta^* = 2.5900)$ gives **$\mathcal{A}^* = 1.03713974$** vs. best core `1.02608456` and best shell `0.99999991`.
3. **Double-Crossing Shell Anomaly:** While dense-core profiles cross $\mathcal{A} = 1$ once (`s_* = 4.0187` for `f=0.2, eta=100`; `2.8661` for `f=0.5, eta=100`), shell-weighted profile `(f=0.8, eta=0.1, a=1.0)` crosses $\mathcal{A} = 1$ **twice** (`s_* = 1.2044` downward and `4.8773` upward), overturning the two-point impression that shells always satisfy $\mathcal{A} > 1$.

***

## 3. Matched Control & Hostile Kill-Test Boundaries

| Test / Control | Attack / Regime | Observed Result | Boundary / Status |
| :--- | :--- | :--- | :--- |
| **KT-1 (Contrast Bound $M$)** | Sweep $M \in [2, 1000]$ on `CE1` & `CE3` | `CE1` stays strictly interior for **all** $M \ge 2$ (`+0.29%` at $M=2$, `+6.08%` at $M=1000$, $\eta^* = 1.763$); `CE3` for all $M \ge 5$ | **SURVIVES** across all physically relevant contrast bounds |
| **KT-2 (Real Nanoparticles)** | $R = 200\,\text{nm}, \Delta x = 40\,\text{nm}, \tau = 1\,\text{s}$ | $\text{Al}_2\text{O}_3/\text{SiO}_2$ ($\eta=1.80, f=0.66$) gives $\mathcal{A} = 1.0607$ vs. $\text{Au}/\text{SiO}_2$ ($\eta=8.77$, $\mathcal{A} = 0.8320$) and hollow $\text{SiO}_2$ ($\mathcal{A} = 0.2720$) | **SURVIVES**: ordinary alumina-silica beats gold-core by `+27.5%` on CSL/DP ratio |
| **Matched Control (Open Prob. 2)** | Poisson random-unitary kicks vs. matched Gaussian diffusion | Identical variance $\kappa_2 = \mu\sigma_p^2$ and ensemble visibility, yet exact excess kurtosis $\gamma_2 = 3/\mu$ (`3.030` vs. `-0.001` at $\mu=1$, $Z = 123.7$) | **PASS**: kurtosis cleanly separates unravellings at matched ensemble kernel |
| **KT-3 (Thermal Dilution)** | Add Gaussian background heating $D_{\text{bg}}/D_{\text{CSL}} \in [0, 100]$ | $\gamma_2^{\text{obs}} = (3/\mu)(1 + D_{\text{bg}}/D_{\text{CSL}})^{-2}$; $5\sigma$ needs `67` shots (`0x`), `1.1e3` (`1x`), `9.8e5` (`10x`), `6.2e7` (`30x`) | **NARROWED**: kurtosis unravelling survives for $D_{\text{bg}}/D_{\text{CSL}} \lesssim 10$ and $\mu \lesssim 10$, killed above `~10x` thermal bath |

***

## 4. Prior-Art Delta

- `0` matches across 31 full-text Pillar 2 papers (`subq-savant-1.4` `spark_binding`); `0` relevant hits on arXiv/OpenAlex resolving `arXiv:2608.05972` Sec. VI.
- **Recommendation for Wave 2:** Prime companion formal theorem paper (`ws_17`: exact $2\times 2$ Rayleigh-quotient theorem + global 2D counterexample phase map + shell double-crossing + kurtosis unravelling thermal-dilution boundary).
