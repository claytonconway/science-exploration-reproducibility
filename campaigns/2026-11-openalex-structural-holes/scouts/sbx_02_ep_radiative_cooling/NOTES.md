# WS-02 Scout Notes: Non-Hermitian Exceptional Points (`EP2`) x Non-Reciprocal Radiative Cooling

**Session Status:** `KILLED`  
**Script & Data:** `sandbox/sbx_02_ep_radiative_cooling/probe.py` -> `probe_results.json` (`20.47 s`, `mpmath` 55-digit + layer-resolved Rytov fluctuational electrodynamics)

***

## 1. Causal Voigt Electrodynamics, Passivity & Pole-EP2 vs. Zero-EP2 Theorem

We model a planar Transverse-Magnetic (`TM`, $p$-polarized, $x$-$z$ incidence plane, $q_x = \sin\theta$) thermal emitter across the `8--13 um` (`23.06--37.47 THz`, center $\omega_0 = 1.9018 \times 10^{14}\text{ rad/s}$, $\lambda_0 = 9.906\text{ um}$) atmospheric transparency window at $T_{\mathrm{emit}} = 300\text{ K}$, using a causal Lorentz-force Magneto-Drude / Weyl-plasmonic Voigt permittivity tensor ($\varepsilon_{xx} = \varepsilon_{zz} = \varepsilon_d$, $\varepsilon_{xz} = -\varepsilon_{zx} = i \varepsilon_g$, magnetization along $+y$):

$$
\varepsilon_d(\omega) = \varepsilon_\infty - \frac{\omega_p^2 (\omega + i\gamma)}{\omega \left[ (\omega + i\gamma)^2 - \omega_c^2 \right]}, \qquad \varepsilon_g(\omega) = \frac{\omega_p^2 \omega_c}{\omega \left[ (\omega + i\gamma)^2 - \omega_c^2 \right]}
$$

with $\varepsilon_\infty = 12.37$, $\omega_p = 1.03 \sqrt{\varepsilon_\infty}\,\omega_0$, $\omega_c = -0.24\,\omega_0$, and realistic $300\text{ K}$ carrier scattering $\gamma = 0.035\,\omega_0$ ($6.66 \times 10^{12}\text{ rad/s}$), backed by a causal Drude gold reflector ($d_{\mathrm{Au}} = 0.25\text{ um}$) and `Ge`/`BaF2` Distributed Bragg Reflector (`DBR`) cavities. All poles lie strictly in $\mathrm{Im}\,\omega < 0$, and the Hermitian dissipation matrix $\mathbf{D}_{\mathrm{diss}}(\omega) = (\boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}^\dagger)/(2i)$ has eigenvalues $\mathrm{Im}\,\varepsilon_d \pm \lvert \mathrm{Im}\,\varepsilon_g \rvert > 0$ everywhere ($\min \lambda = 0.01722$).

**Exact Coupled-Mode Bandwidth Sum-Rule No-Go Theorem:** Mapping the coupled two-cavity Voigt heterostructure onto Temporal Coupled-Mode Theory (`TCMT`, front radiative rate $\gamma_r$, inter-cavity coupling $\kappa$, front/back intrinsic losses $\gamma_1, \gamma_2$) yields reflection $r(\Delta) = -[(\Delta + i(\gamma_1 - \gamma_r))(\Delta + i\gamma_2) - \kappa^2] / [(\Delta + i(\gamma_1 + \gamma_r))(\Delta + i\gamma_2) - \kappa^2]$. Suppressing off-resonant backward ground absorption requires a lossless front cavity ($\gamma_1 = 0$), for which Cauchy--Parseval integration yields the exact spectral area:

$$
\mathcal{I}(\kappa, \gamma_r; 0, \gamma_2) = \int_{-\infty}^{\infty} \alpha(\Delta)\,d\Delta = \frac{4\pi \gamma_r \gamma_2}{\gamma_r + \gamma_2} \cdot \frac{\kappa^2}{\gamma_r \gamma_2 + \kappa^2}, \qquad \frac{\partial \mathcal{I}}{\partial (\kappa^2)} = \frac{4\pi \gamma_r^2 \gamma_2^2}{(\gamma_r + \gamma_2)(\gamma_r \gamma_2 + \kappa^2)^2} > 0
$$

This identity exposes a strict dichotomy that kills broadband `EP2` radiative cooling:
1. **Scattering-Zero / Absorptive `Zero-EP2` (Sweeney--Stone coalescence on real $\omega$):** Coalescing both zeros of $r(\Delta)$ on the real axis requires $\gamma_r = \gamma_2$ and $\kappa = \gamma_2$, yielding an exact $100\%$ quartic Butterworth flat-top $\alpha(\Delta) = 4\gamma_2^4 / (\Delta^4 + 4\gamma_2^4)$, **but** locks $\mathcal{I}_{\mathrm{Zero\text{-}EP2}} = \pi \gamma_2$, an exact $50\%$ bandwidth loss vs. a single critically coupled cavity ($2\pi\gamma_2$) and up to $4\times$ below the over-coupled Chebyshev split-doublet limit ($4\pi\gamma_2$), which already retains identical $\Delta^{-4}$ stopband rejection off-EP.
2. **Hamiltonian `Pole-EP2` (complex pole coalescence):** Enforcing $\kappa = \lvert \gamma_r - \gamma_2 \rvert / 2$ decouples the back cavity ($\kappa = 0, \mathcal{I} = 0$) when $\gamma_r = \gamma_2$, and for $\gamma_r \neq \gamma_2$ destroys the quartic flat-top while remaining bounded below $2\pi\gamma_2$.

***

## 2. Exact Baselines, Un-Clamped Invariants & 55-Digit Dual-Solver Cross-Check

Directional absorptivity $\alpha_p(\omega, \theta)$ and emissivity $e_p(\omega, \theta)$ are computed independently via analytical layer-by-layer volume Ohmic dissipation $\mathbf{E}^\dagger \mathbf{D}_{\mathrm{diss}} \mathbf{E}$ and upward Green's function propagation of Rytov fluctuating currents $\langle \mathbf{J} \mathbf{J}^\dagger \rangle \propto \mathbf{D}_{\mathrm{diss}}$, without clamping or assuming $1 - R - T$:

| Verification Gate | Target / Identity | Observed Value / Residual | Status |
| :--- | :--- | :--- | :--- |
| Single-interface Voigt TM $R_p(\omega_0, 52^\circ)$ | Zhu--Fan / Pajovic analytic $0.0811679383$ | $0.0811679383$ (abs. err. $2.78 \times 10^{-17}$) | PASS |
| Butterworth `Zero-EP2` spectral sum rule | $\mathcal{I}_{\mathrm{Zero\text{-}EP2}} / \gamma_2 = \pi$ | $3.14159265358973$ (err. $6.22 \times 10^{-14}$) | PASS |
| Subtracted Kramers--Kronig ($\varepsilon_d$, Bosma $\varepsilon_g$) | Exact Hilbert transform rel. err. $< 10^{-12}$ | $\varepsilon_d$: $3.06 \times 10^{-16}$; $\varepsilon_g$: $6.88 \times 10^{-16}$ | PASS |
| Strict passivity across `3.5--35 um` | $\min \lambda(\mathbf{D}_{\mathrm{diss}}) > 0$, $\alpha_p \in [0, 1]$ | $\min \lambda = +0.01722$, $\alpha_p \in [1.75 \times 10^{-5}, 0.9995]$ | PASS |
| Un-clamped Ohmic unitarity (`float64`) | $\lvert 1 - R_{pp} - T_{pp} - \sum_j \alpha_{j,\mathrm{Ohmic}} \rvert < 10^{-13}$ | $1.03 \times 10^{-14}$ | PASS |
| Rytov fluctuational Kirchhoff law | $\lvert e_p^{\mathrm{Rytov}}(+\theta, +g) - \alpha_p^{\mathrm{Ohmic}}(-\theta, +g) \rvert$ | $1.67 \times 10^{-15}$ (vs. $\lvert e_p - \alpha_p \rvert = 0.954359$ at $+\theta_0$) | PASS |
| Second-Law isothermal `300 K` enclosure | $\lvert P_{\mathrm{eq}}(300\text{ K}, 300\text{ K}) \rvert < 10^{-13}\text{ W/m}^2$ | $1.80 \times 10^{-17}\text{ W/m}^2$ | PASS |
| Full-wave `Zero-EP2` & `Pole-EP2` Puiseux scaling | $\lvert \omega_+ - \omega_- \rvert \propto \lvert \delta d_{c1} \rvert^\nu$, $\nu = 0.5$ | `Zero-EP2`: $0.499992$; `Pole-EP2`: $0.499999$ | PASS |
| 55-digit `mpmath` `2x2` TMM vs. Redheffer S-matrix | Max $\lvert \alpha_{\mathrm{TMM}} - \alpha_{\mathrm{S\text{-}mat}} \rvert$ at `Zero-EP2` | $4.30 \times 10^{-54}$ (`float64` vs. `55d`: $0.0$) | PASS |

***

## 3. Adversarial `8--13 um` Vertical Radiative Cooling Kill-Test

We evaluate full-hemisphere (`4--30 um` and `8--13 um`, $\theta \in (-\pi/2, \pi/2)$) TM radiative cooling for a vertical panel facing the cold `3 K` sky through atmospheric transmittance $t_{\mathrm{atm}}(\omega)^{1/\sin\theta}$ ($+\theta$) and terrestrial ground ($-\theta$) across five matched architectures sharing identical `MO` thickness ($d_{\mathrm{MO}} = 0.55\text{ um}$) and $300\text{ K}$ damping ($\gamma = 0.035\,\omega_0$):

| Architecture (`d_MO = 0.55 um`) | Peak $\Delta e(\theta_0)$ | $\langle \alpha_{\mathrm{sky}} \rangle_{8\text{--}13}$ | $P_{\mathrm{net}}(300\text{ K}, T_{\mathrm{gnd}}=300\text{ K})$ | $P_{\mathrm{net}}(280\text{ K}, T_{\mathrm{gnd}}=300\text{ K})$ | $P_{\mathrm{net}}(300\text{ K}, T_{\mathrm{gnd}}=325\text{ K})$ | $\Delta T_{\mathrm{eq}}(300\text{ K})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Zero-EP2` (`12L` `(2,3)`-DBR)** | **$0.9540$** | $0.0945$ | $+0.821\text{ W/m}^2$ | $-0.284\text{ W/m}^2$ | $+0.105\text{ W/m}^2$ | $+14.31\text{ K}$ |
| **`Pole-EP2` (`12L` `(2,3)`-DBR)** | $0.9289$ | $0.2979$ | $+4.306\text{ W/m}^2$ | $+0.522\text{ W/m}^2$ | $+2.021\text{ W/m}^2$ | $+23.19\text{ K}$ |
| **Non-EP `Split-Doublet NR` (`12L`)** | $0.5571$ | **$0.3519$** | $+5.693\text{ W/m}^2$ | $+0.448\text{ W/m}^2$ | **$+2.707\text{ W/m}^2$** | $+21.95\text{ K}$ |
| **Conventional `Single-Cavity NR` (`4L`)** | $0.5769$ | $0.3465$ | **$+5.719\text{ W/m}^2$** | **$+0.622\text{ W/m}^2$** | **$+2.782\text{ W/m}^2$** | $+22.83\text{ K}$ |
| **Reciprocal `Gires--Tournois` (`g=0`, `12L`)** | $0.0000$ | $0.2707$ | $+3.658\text{ W/m}^2$ | $-0.373\text{ W/m}^2$ | $+0.471\text{ W/m}^2$ | $+17.94\text{ K}$ |

**Kill-Test Diagnosis (`KILLED`):**
1. **Coupling-Locking Bandwidth Collapse:** While `Zero-EP2` achieves $e_p(\omega_0, +\theta_0) = 1.0000$ and $95.44\%$ directional Kirchhoff violation, locking $\kappa = \gamma_r = \gamma_2$ pinches its `8--13 um` window absorptivity to $0.0945$, collapsing hot-ground cooling flux by **$25.8\times$** vs. the non-EP `Split-Doublet NR` in the identical 12-layer stack ($+0.105$ vs. $+2.707\text{ W/m}^2$) and **$26.5\times$** vs. the 4-layer `Single-Cavity NR` ($+2.782\text{ W/m}^2$), and causing net parasitic heating ($-0.284\text{ W/m}^2$) at $T_{\mathrm{emit}} = 280\text{ K}$. `Pole-EP2` reaches $+2.021\text{ W/m}^2$, still $25.4\%$ below `Split-Doublet NR` and $27.4\%$ below `Single-Cavity NR`.
2. **Damping--Bandwidth--Gyrotropy Tri-Wall:** Sweeping $\gamma / \omega_0 \in \{0.025, 0.035, 0.080, 0.160\}$ confirms that increasing carrier damping to widen `Zero-EP2` across the $47.6\%$ `8--13 um` window degrades $\lvert \omega_c \rvert / \gamma$ ($9.6 \to 1.5$), eroding peak non-reciprocity ($0.954 \to 0.669$); `Single-Cavity NR` strictly beats `Zero-EP2` at every damping rate ($+2.09$ vs. $-0.05$, $+2.78$ vs. $+0.10$, $+4.33$ vs. $+1.28$, and $+4.19$ vs. $+3.19\text{ W/m}^2$). `Zero-EP2` is optimal strictly for narrowband ($< 2\%$ bandwidth) zero-ripple infrared thermal rectifiers, not broadband sky radiative cooling.

***

## 4. Live Prior-Art Delta & Attribution Notice

Literature searches executed via `literature-search-openalex` (terms: https://help.openalex.org/) and `literature-search-arxiv` (terms: https://info.arxiv.org/help/api/index.html; always verify individual paper licenses for reuse restrictions), plus local `book-shelf` FTS5:
- `"exceptional point" AND ("radiative cooling" OR "nonreciprocal thermal" OR "Kirchhoff")`: **0 relevant hits** on OpenAlex (`3` circuit/crystal hits) and **0 hits** on arXiv.
- `("flat-top" OR "quartic") AND ("nonreciprocal thermal" OR "Kirchhoff")`: **0 thermal-emitter hits** on OpenAlex (`39` mechanical Kirchhoff plate/AWG hits) and **0 hits** on arXiv.
- Closest references: Zhu & Fan (2014, https://doi.org/10.1103/physrevb.90.220301); Buddhiraju, Santhanam & Fan (2018, https://doi.org/10.1073/pnas.1717595115); Pajovic et al. (2020, https://doi.org/10.1103/physrevb.102.165417); Sweeney, Hsu, Rotter & Stone (2019, https://doi.org/10.1103/physrevlett.122.093901); Pick et al. (2017, https://doi.org/10.1364/oe.25.012325, https://arxiv.org/abs/1604.06478v3); Zhong et al. (2020, https://doi.org/10.1103/PhysRevApplied.13.014071, https://arxiv.org/abs/1911.06071v3); Shi et al. (2024, https://doi.org/10.1515/nanoph-2023-0520); Liu et al. (2025, https://doi.org/10.1016/j.joule.2025.101887); and Liu et al. (2026, https://doi.org/10.1016/j.joule.2026.102348). Jordan normal form background checked in Gallier & Quaintance (`book-shelf` Ch. 31, pp. 1127--1128).
