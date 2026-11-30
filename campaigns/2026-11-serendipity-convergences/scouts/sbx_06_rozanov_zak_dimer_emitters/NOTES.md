# WS-06 Scout Notes: Biscale Sub-Wavelength Dimer Split & Conjugate Zak-Phase Passbands on the Causal Rozanov Ridge

**Session Status:** `KILLED`  
**Spark Evaluated:** `SPK-20261129-239E` (`WS-06`)  
**Script & Data:** `sandbox/sbx_06_rozanov_zak_dimer_emitters/probe.py` -> `probe_results.json` (`30.75 s`, `SymPy` + `mpmath` 55-digit + un-clamped Ohmic TMM)

***

## 1. Causal Sub-Wavelength SSH Electrodynamics & Rozanov Sum-Rule Framework

We test whether concatenating conjugate-parity sub-wavelength Su--Schrieffer--Heeger (`SSH`) polaritonic/plasmonic dimers (`0|pi`, joining Zak phase $\theta_{\mathrm{Zak}} = 0$ to $\theta_{\mathrm{Zak}} = \pi$ so lossless evanescent surface reactances satisfy $\mathrm{Im}\,Z_L + \mathrm{Im}\,Z_R = 0$) in single-scale or biscale stacks backed by a Perfect Electric Conductor (`PEC`) mirror outperforms identical-parity twins (`0|0`), coalesced Exceptional-Point (`Zero-EP2`) stacks, and thickness-matched non-topological Chebyshev / staggered Fabry--Perot absorbers across the `8--13 um` mid-IR window at `300 K`.

Each inversion-symmetric sub-wavelength `SSH` dimer cell of period $\Lambda = s_{\mathrm{intra}} + s_{\mathrm{inter}} + 2 d_p \ll \lambda_0$ has palindromic layer sequence $[D(s_{\mathrm{inter}}/2), P(d_p), D(s_{\mathrm{intra}}), P(d_p), D(s_{\mathrm{inter}}/2)]$, where $D$ is a lossless mid-IR dielectric (`Ge`, $\varepsilon_d = 16.0$, or `BaF2`, $\varepsilon_d = 2.10$) and $P$ is a causal `300 K` dispersive polaritonic/plasmonic medium (`n-InAs` Drude with $\lambda_p = 7.2\text{ um}$, $\gamma = 0.035\,\omega_s$; `4H-SiC` Lorentz phonon-polariton with $\omega_{\mathrm{TO}} = 797\text{ cm}^{-1}$, $\omega_{\mathrm{LO}} = 972\text{ cm}^{-1}$, $\gamma = 4.76\text{ cm}^{-1}$; or `a-SiO2` 3-oscillator phonon-polariton with $\gamma = 42\text{--}65\text{ cm}^{-1}$). All permittivity poles lie strictly in $\mathrm{Im}\,\omega < 0$, and every `PEC`-backed non-magnetic ($\mu_{s,j} = 1$) stack obeys the exact causal Rozanov reflection-integral bound:

$$
\int_{0}^{\infty} \bigl\lvert \ln \lvert R(\lambda) \rvert \bigr\rvert \, d\lambda = 2\pi^2 D_{\mathrm{tot}} - \pi \sum_{\mathrm{Im}\,k_n > 0} \lvert \mathrm{Im}\,\lambda_n \rvert \le 2\pi^2 \sum_{j=1}^{M} \mu_{s,j} d_j = 2\pi^2 D_{\mathrm{tot}}
$$

with Rozanov utilization $\eta_{\mathrm{Roz}} = \int \lvert \ln \lvert R(\lambda) \rvert \rvert \, d\lambda / (2\pi^2 D_{\mathrm{tot}}) \le 1$.

**Symbolic Vieta--Fano--Bode Trace Conservation:** For any $K$-resonator passive chain with uniform damping $\gamma$ and front port rate $\gamma_r$, symbolic `SymPy` determinant expansion proves $\sum_{m=1}^{K} \mathrm{Im}\,p_m = -(K\gamma + \gamma_r)$ and $\sum_{m=1}^{K} \mathrm{Im}\,z_m = -(K\gamma - \gamma_r)$ identically across `0|0`, `0|pi`, `Zero-EP`, and Chebyshev couplings. Exponential localization of a buried Jackiw--Rebbi domain-wall state behind $N_L$ dimers mismatches its port coupling relative to front cladding modes, forcing over-coupled Blaschke zeros ($\mathrm{Im}\,k_n > 0$) or undercoupled midgap lineshapes compared to non-topological Chebyshev equiripple zero placement.

***

## 2. Exact Baselines, Un-Clamped Passivity & 55-Digit Dual-Solver Verification

Absorptivity $A(\lambda)$ is verified independently via analytical layer-by-layer volume Ohmic dissipation $A_{\mathrm{Ohmic}}(\lambda) = \sum_{j=1}^{M} k_0 \mathrm{Im}\,\varepsilon_j \int \lvert E(z)/E_{\mathrm{inc}} \rvert^2 dz$ without clamping or assuming $1 - R - T$:

| Verification Gate | Reference / Exact Identity | Observed Value / Residual | Status |
| :-- | :-- | :-- | :--: |
| Causal Debye Rozanov integral (`d = 2.5 um`, $\chi_s = 4$) | Rozanov (2000) Eq. (12): $20\pi^2 = 197.392088\text{ um}$ | $197.392088\text{ um}$ (abs. err. $1.32 \times 10^{-37}$) | PASS |
| 1D `SSH` Wilson-loop Zak phase (`U0` vs. `Upi`) | Xiao--Zhang--Chan (2014): $(0, \pi)\text{ rad}$ | $(0.0, 3.141592653589793)\text{ rad}$ (err. $0.0$) | PASS |
| Lossless Jackiw--Rebbi reactance sum ($\lambda_{\mathrm{JR}} = 11.737\text{ um}$) | $\lvert \mathrm{Im}\,Z_L(\lambda_{\mathrm{JR}}) + \mathrm{Im}\,Z_R(\lambda_{\mathrm{JR}}) \rvert = 0$ | $5.10 \times 10^{-57}$ (`2-port` contrast $+24.91\text{ dB}$) | PASS |
| 55-digit subtracted Kramers--Kronig (`SiC`, `SiO2`, `InAs`) | Hilbert transform rel. err. $< 10^{-12}$ | `SiC`: $1.63 \times 10^{-56}$; `SiO2`: $6.34 \times 10^{-56}$; `InAs`: $0.0$ | PASS |
| Un-clamped Ohmic passivity (`PEC` & `2-port`, `float64`) | $\lvert 1 - R - T - A_{\mathrm{Ohmic}} \rvert < 10^{-14}$ | `PEC`: $3.11 \times 10^{-15}$; `2-port`: $1.33 \times 10^{-15}$ | PASS |
| Causal Rozanov bound across `0.35--600 um` | $\eta_{\mathrm{Roz}}^{\mathrm{wide}} \le 1$ across all stacks | $\max \eta_{\mathrm{Roz}}^{\mathrm{wide}} = 0.1369 \le 1$ | PASS |
| 55-digit `mpmath` `2x2` TMM vs. Redheffer S-matrix | Max $\lvert A_{\mathrm{TMM}} - A_{\mathrm{S\text{-}mat}} \rvert$ & Rozanov diff. | $9.18 \times 10^{-56}$ (`8--13 um` Rozanov diff.: $0.0$) | PASS |

***

## 3. Primary `300 K` Kill-Test: `SSH` Conjugate Dimers vs. `Zero-EP2` & Non-Topological Chebyshev Stacks

### A. Unified `Ge + 300 K n-InAs` Benchmark at Fixed Total Thickness `D_tot = 6.40 um`

| Architecture (`D_tot = 6.4000 um` on `PEC`) | Layers | $D_{\mathrm{InAs}}$ (`um`) | $\langle A \rangle_{8\text{--}13\text{ um}}$ | $\langle e \rangle_{300\text{ K}}$ | $\eta_{\mathrm{Roz}}(8\text{--}13\text{ um})$ | $\min A_{8\text{--}13\text{ um}}$ |
| :-- | :--: | :--: | :--: | :--: | :--: | :--: |
| **Biscale Conjugate `SSH` (`0\|pi`, `U0A UpiA U0B UpiB`)** | `17` | `2.6971` | $0.6858$ | $0.6818$ | $0.02869$ | $0.2259$ |
| **Biscale Identical-Parity Twin (`0\|0`, `U0A^2 U0B^2`)** | `17` | `2.6971` | $0.6843$ | $0.6776$ | $0.03279$ | $0.1808$ |
| **Single-Scale Conjugate `SSH` (`0\|pi`, `U0^2 Upi^2`)** | `17` | `2.7223` | $0.6850$ | $0.6826$ | $0.03069$ | $0.1243$ |
| **Single-Scale Identical-Parity Twin (`0\|0`, `U0^4`)** | `17` | `2.7223` | $0.6695$ | $0.6650$ | $0.02971$ | $0.1856$ |
| **Coalesced Scattering-Zero `Zero-EP2` (`[InAs,Ge]*2`)** | `4` | `1.5708` | $0.2067$ | $0.2028$ | $0.00956$ | $0.0204$ |
| **Non-Topo Composition-Matched Chebyshev (`17L`)** | `17` | `2.6971` | **$0.7522$** | **$0.7517$** | **$0.03055$** | **$0.3424$** |
| **Non-Topo Thickness-Matched Chebyshev (`9L`)** | `9` | `2.7455` | $0.7011$ | $0.7022$ | $0.02513$ | $0.2582$ |

### B. Cross-Platform `300 K` Polaritonic Sweep (`D_tot = 5.00 um` with `BaF2`) & Damping Wash-Out

- **Cross-Platform Chebyshev Dominance (`D_tot = 5.00 um`):** Non-topological `8L` Chebyshev / staggered Fabry--Perot stacks outperform optimized biscale `0|pi` `SSH` dimers across every `300 K` material platform in both $\langle A \rangle_{8\text{--}13\text{ um}}$ and $\eta_{\mathrm{Roz}}(8\text{--}13\text{ um})$:
  - `300 K 4H-SiC` ($\gamma = 4.76\text{ cm}^{-1}$): Chebyshev `0.1935` ($\eta_{\mathrm{Roz}} = 0.01055$) vs. Biscale `0|pi` `0.1538` ($\eta_{\mathrm{Roz}} = 0.00586$, ratio `0.7950`) and `0|0` twin `0.1485`.
  - `300 K a-SiO2` ($\gamma = 42\text{--}65\text{ cm}^{-1}$): Chebyshev `0.8269` ($\eta_{\mathrm{Roz}} = 0.05726$) vs. Biscale `0|pi` `0.7506` ($\eta_{\mathrm{Roz}} = 0.04593$, ratio `0.9077`) and `0|0` twin `0.7493` ($\eta_{\mathrm{Roz}} = 0.04628$).
  - `300 K n-InAs` ($\gamma = 0.035\,\omega_s$): Chebyshev `0.4465` ($\eta_{\mathrm{Roz}} = 0.01580$) vs. Biscale `0|pi` `0.4371` ($\eta_{\mathrm{Roz}} = 0.01524$, ratio `0.9789`) and `0|0` twin `0.4355`.
- **Spectral-Flow Waterbed & Damping Wash-Out (`D_tot = 6.96 um`, minigap `11.04--12.50 um`):** Across $\gamma/\omega_s \in \{0.005, 0.015, 0.035, 0.080, 0.160\}$, `0|pi` enhances narrowband minigap absorption by $2.47\times \to 2.01\times \to 1.36\times$ over `0|0`, **but** pulling 1 Jackiw--Rebbi state out of the bulk bands depletes passband-edge states so full `8--13 um` $\langle A \rangle(0|\pi)/\langle A \rangle(0|0)$ stays strictly $< 1$ (`0.810 -> 0.917 -> 0.997`), washing out completely once skin-layer attenuation and positive Herglotz surface resistance $\mathrm{Re}(Z_L + Z_R) > 0$ take over.
- **Root-Cause Verdict (`KILLED`):** While biscale `0|pi` avoids the $1/N$ bandwidth collapse of `Zero-EP2` ($3.32\times$ higher $\langle A \rangle$), transferring open-waveguide `0|pi` reactance cancellation onto a `PEC`-backed Rozanov absorber wastes half the stack thickness $D_{\mathrm{tot}}/2$ on a redundant $U_\pi$ Bragg back-cladding in front of a zero-thickness `PEC` reflector and sacrifices $2N - 1$ modes per stopband.

***

## 4. Prior-Art Delta & Literature Attribution

Searches executed via `literature-search-arxiv` (API terms: https://info.arxiv.org/help/api/index.html) and `literature-search-openalex` (terms: https://help.openalex.org/; verify individual paper licenses before reuse), plus `book-shelf` FTS5:
- `arXiv` `all:"Rozanov" AND (all:"Zak phase" OR all:"topological" OR all:"SSH")`: **0 photonics hits**; `all:"Jackiw-Rebbi" AND all:"thermal" AND (all:"emitter" OR all:"emission" OR all:"bandwidth")`: **0 hits**.
- `OpenAlex` co-citation intersections `cites:W2165714801,cites:W2024866259` (Rozanov 2000 x Xiao--Zhang--Chan 2014) and `cites:W2165714801,cites:W4399394711` (Rozanov 2000 x Ergoktas et al. 2024): **0 hits**.
- Key references: Rozanov (2000, https://doi.org/10.1109/8.884491); Xiao, Zhang & Chan (2014, https://doi.org/10.1103/PhysRevX.4.021017, https://arxiv.org/abs/1401.1309); Henriques et al. (2020, https://doi.org/10.1103/PhysRevA.101.043811, https://arxiv.org/abs/2001.10628); Firestein, Shlivinski & Hadad (2023, https://doi.org/10.1103/PhysRevB.108.014308, https://arxiv.org/abs/2210.06949); and Ergoktas et al. (2024, https://doi.org/10.1126/science.ado0534).
