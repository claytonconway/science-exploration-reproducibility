# WS-01 Scout Notes: Stochastic Thermodynamics (`TUR`) x Correlated Ion Hopping in Solid Electrolytes

**Session Status:** `NARROWED`  
**Script & Data:** `sandbox/sbx_01_tur_solid_electrolytes/probe.py` -> `probe_results.json` (`17.64 s`, `mpmath` 55-digit + 32,768-trajectory Gillespie KMC)

***

## 1. Microscopic Master-Equation Model & Exact Non-Equilibrium Theorem

We formulate a continuous-time Markov jump lattice gas on a periodic two-lane superionic channel ($2 \times L$ sites, $L = 5$, $N = 5$ mobile cations at half-filling $c = 0.5$, transverse lane-exchange rate $\gamma_\perp$ allowing ion overtaking) comparing:
- **Control (`m = 1`, uncorrelated single-ion exclusion):** Nearest-neighbor hops (`10 <-> 01`, charge transfer $\Delta Q = \pm 1$) with rate $\gamma_1 \exp(\pm A_{\mathrm{elem}} / 2)$ under per-bond affinity $A_{\mathrm{elem}} = q E a / (k_B T)$.
- **Concerted Superionic Channel (`m = 2, 3` string shifts):** Cooperative $m$-ion caterpillar shifts (`1^m 0 <-> 0 1^m`, modeling concerted migration in LGPS, LLZO, and argyrodites) moving $m$ contiguous ions simultaneously by one lattice spacing ($\Delta Q = \pm m$). Cycle consistency with $m$ sequential single-ion hops requires transition affinity $\pm m A_{\mathrm{elem}}$, giving rates $\gamma_m \exp(\pm m A_{\mathrm{elem}} / 2)$ alongside weak background single-ion rate $\gamma_1 = 0.05 \gamma_m$, rescaled to match exact equilibrium DC conductivity $D_\sigma = 0.555556$.

**Exact Non-Equilibrium Uniform Stationary Measure Theorem:** In every binary ring configuration $\mathcal{C}$, each contiguous cluster of ones of length $\ge m$ has one `1^m 0` right boundary and one `0 1^m` left boundary, so $N_{1^m 0}(\mathcal{C}) \equiv N_{0 1^m}(\mathcal{C})$ identically. Consequently, $W_{\mathrm{bulk}}(A_{\mathrm{elem}}) \mathbf{1} = \mathbf{0}$ holds for **all** $A_{\mathrm{elem}} \in \mathbb{R}$ (verified numerically to $5.55 \times 10^{-17}$), yielding exact closed-form nonlinear current and high-frequency (`HF`) MacDonald--Fulling noise plateau:

$$
\langle J_Q(A_{\mathrm{elem}}) \rangle = 2 \gamma_1 \langle N_{10} \rangle_{\mathrm{eq}} \sinh\!\left(\frac{A_{\mathrm{elem}}}{2}\right) + 2 m \gamma_m \langle N_{1^m 0} \rangle_{\mathrm{eq}} \sinh\!\left(\frac{m A_{\mathrm{elem}}}{2}\right)
$$

$$
S_{\mathrm{HF, bond}}(A_{\mathrm{elem}}) = 2 \gamma_1 \langle N_{10} \rangle_{\mathrm{eq}} \cosh\!\left(\frac{A_{\mathrm{elem}}}{2}\right) + 2 m^2 \gamma_m \langle N_{1^m 0} \rangle_{\mathrm{eq}} \cosh\!\left(\frac{m A_{\mathrm{elem}}}{2}\right)
$$

***

## 2. Analytical Baselines, 55-Digit Invariants & Dual-Solver Cross-Check

| Verification Gate | Target / Identity | Observed Value / Residual | Status |
| :--- | :--- | :--- | :--- |
| Compaan--Haven 2D single-vacancy $f_0$ | $1 / (\pi - 1) = 0.466942$ | $0.466925$ (rel. err. $3.62 \times 10^{-5}$) | PASS |
| Dilute Nernst--Einstein limit ($N = 1$) | $H_R = D^* / D_\sigma = 1$ | $1.0000000000000000$ (err. $0.0$) | PASS |
| Strictly 1D single-file ring ($L=6, N=3$) | $H_R = 1 / N = 1/3$ | $0.3333333333333338$ (err. $5.00 \times 10^{-16}$) | PASS |
| Stationary normalization (`mpmath` 55d) | $\lvert \sum_i \pi_i - 1 \rvert < 10^{-15}$ | $1.02 \times 10^{-56}$ (`float64`: $2.66 \times 10^{-15}$) | PASS |
| Generator nullspace (`mpmath` 55d) | $\lVert W \pi \rVert_\infty < 10^{-15}$ | $1.14 \times 10^{-56}$ (`float64`: $4.34 \times 10^{-16}$) | PASS |
| Equilibrium TUR / FDT limit ($A_{\mathrm{elem}} = 10^{-6}$) | $\lvert \mathcal{Q}_{\mathrm{TUR}}(0) - 1 \rvert < 10^{-10}$ | $5.93 \times 10^{-11}$ (all $m \in \{1, 2, 3\}$) | PASS |
| Schnakenberg entropy identity (`mpmath` 55d) | $\lvert \sigma / k_B - \langle J_Q \rangle A_{\mathrm{elem}} \rvert$ | $0.0$ (exact to 55 digits) | PASS |
| Lebowitz--Spohn bulk symmetry (`mpmath` 55d) | $\lvert \lambda(-s) - \lambda(s - A_{\mathrm{elem}}) \rvert < 10^{-35}$ | $5.23 \times 10^{-55}$ ($A_{\mathrm{elem}} = 1.5, s = 0.19$) | PASS |
| Lebowitz--Spohn inhomogeneous GB (`mpmath` 55d) | $\lvert \lambda_{\mathrm{ext}}(-s) - \lambda_{\mathrm{ext}}(s - A_{\mathrm{cell}}) \rvert < 10^{-35}$ | $3.82 \times 10^{-57}$ ($A_{\mathrm{cell}} = 5.0, s = 0.23$) | PASS |
| Dual-solver cross-check (`mpmath` vs KMC) | 32,768 trajectories ($A_{\mathrm{elem}} = 1.5, m = 3$) | $\langle J \rangle$: $0.097\%$; $D_J$: $0.77\%$; $F$: $0.87\%$ | PASS |

***

## 3. Matched-Conductivity Bulk Signal vs. Adversarial Grain-Boundary Kill-Test

At matched $D_\sigma = 0.555556$, equilibrium linear response is completely degenerate across mechanisms ($\mathcal{Q}_{\mathrm{TUR}}(0) = 1$ and identical $Z(\omega)$), whereas tracer correlation yields $H_R = 0.6848$ ($m = 1$), $H_R = 0.4387$ ($m = 2$), and $H_R = 0.3315$ ($m = 3$). Under finite bias in a **GB-free bulk channel**:

| $A_{\mathrm{elem}}$ | $F_{\mathrm{DC}}$ (`m=1`) | $F_{\mathrm{DC}}$ (`m=3`) | $\mathcal{Q}_{\mathrm{TUR}}$ (`m=1`) | $\mathcal{Q}_{\mathrm{TUR}}$ (`m=3`) | $F_{\mathrm{HF}}$ (`m=1`) | $F_{\mathrm{HF}}$ (`m=2`) | $F_{\mathrm{HF}}$ (`m=3`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $10^{-6}$ | $2.00 \times 10^6$ | $2.00 \times 10^6$ | $1.0000$ | $1.0000$ | $2.00 \times 10^6$ | $2.00 \times 10^6$ | $2.00 \times 10^6$ |
| $0.50$ | $4.117$ | $7.799$ | $1.0292$ | $1.9497$ | $4.083$ | $4.322$ | $4.708$ |
| $1.00$ | $2.231$ | $10.395$ | $1.1154$ | $5.1974$ | $2.164$ | $2.616$ | $3.293$ |
| $1.50$ | $1.673$ | $16.792$ | $1.2544$ | $12.5943$ | $1.574$ | $2.198$ | $3.047$ |
| $2.00$ | $1.442$ | $28.538$ | $1.4417$ | $28.5375$ | $1.313$ | $2.062$ | $3.000$ |
| $3.00$ | $1.298$ | $88.510$ | $1.9474$ | $132.7644$ | $1.105$ | $2.000$ | $2.994$ |

In GB-free channels at $A_{\mathrm{elem}} = 2.0$, $F_{\mathrm{HF}}$ converges directly to the concerted ion multiplicity ($3.000$ vs $2.062$ vs $1.313$, giving $+885.2\%$ excess noise above the $300\text{ K}$ Nyquist floor vs $+54.3\%$ for $m = 1$, a $16.3\times$ excess-SNR contrast), while $F_{\mathrm{DC}}$ exhibits $19.8\times$ super-Poissonian enhancement ($C_3 / C_2 = -101.4$) from persistent trimer bursts (`1110 -> 0111` preserves contiguous trimers until lane mixing breaks them).

**Adversarial Kill-Test (`R_GB / R_tot = 85.0%` at matched linear `Z(omega)`):**
Inserting a single-ion grain-boundary bottleneck at bond $L - 1 \to 0$ tuned so $S_{II}(0, 0) = 0.026845$ and $S_{II}(\infty, 0) = 0.178958$ match across $m \in \{1, 2, 3\}$ with self-consistent Gauss--Poisson screening $A_x - A_{x-1} = \kappa (\langle n_x \rangle - N/L)$ at $A_{\mathrm{cell}} = 10.0$ exposes two hard walls that **kill macroscopic pellet measurements**:
1. **DC Fano Collapse:** Terminal $F_{\mathrm{DC}}$ collapses from super-Poissonian to sub-Poissonian single-ion values ($0.5675$ for $m = 3$ vs $0.7297$ for $m = 1$ at $\kappa = 2.0$; $0.6291$ vs $0.5625$ at $\kappa = 5.0$).
2. **Finite-Frequency Voltage Dilution & Space-Charge Jamming:** Because non-equilibrium shot noise depends on the **per-hop** field $E^* = k_B T / (q a) \approx 51.7\text{ MV/m}$ ($300\text{ K}$, $a = 0.5\text{ nm}$), a $0.5\text{ um}$ grain ($L_{\mathrm{grain}} = 1000$ hops) receiving $15\%$ of $0.259\text{ V}$ experiences $A_{\mathrm{hop}} = 0.0015$, burying excess HF noise at $1.16 \times 10^{-6}$ ($-59.4\text{ dB}$) below the $300\text{ K}$ thermal Johnson--Nyquist floor. Even in nanoscale GB-bounded grains ($L = 5$), DC cation accumulation against the GB ($\langle n_3 \rangle = 1.39, \langle n_4 \rangle = 1.43$) starves forward `1^m 0` clusters of right-hand vacancies, quenching $S_{II}(\omega_{\mathrm{HF}}, V_{\mathrm{DC}})$ by $-44.9\%$ ($\kappa = 2.0$) and $-23.4\%$ ($\kappa = 5.0$) *below* the $300\text{ K}$ Nyquist floor.

**Narrowed Survival Regime:** Experimental observability survives strictly in **GB-free single-crystal nanojunctions, nanopores, or epitaxial ultrathin films** ($d \le 10\text{--}15\text{ nm}$, $L \le 20\text{--}30$ hops), where $V \le 0.5\text{ V}$ achieves $A_{\mathrm{elem}} \sim 0.5\text{--}2.0$ without dielectric breakdown or GB space-charge jamming.

***

## 4. Live Prior-Art Delta & Attribution Notice

Searches executed via `literature-search-openalex` (terms: https://help.openalex.org/) and `literature-search-arxiv` (terms: https://info.arxiv.org/help/api/index.html; verify individual paper licenses before reuse), plus local `book-shelf` FTS5:
- `"Haven ratio" AND ("Fano" OR "shot noise" OR "current fluctuations" OR "thermodynamic uncertainty")`: **0 hits** on OpenAlex (`tiab`) and **0 hits** on arXiv.
- `"concerted migration" AND ("shot noise" OR "Fano" OR "current fluctuations")`: **0 hits** on OpenAlex (`tiab`).
- Closest literature: Farhadi & Limmer (2025, https://doi.org/10.1063/5.0297861, https://arxiv.org/abs/2507.18556v1) analyze continuum dilute fluid electrolytes with $H_R = 1$; He et al. (2017, https://doi.org/10.1038/ncomms15893) establish concerted AIMD barriers without fluctuation cumulants; Murch (1982, https://doi.org/10.1016/0167-2738(82)90050-9) treats equilibrium $H_R$; Barato & Seifert (2015, https://doi.org/10.1103/physrevlett.114.158101), Lebowitz & Spohn (1999, https://doi.org/10.1023/a:1004589714161), Shreshtha & Harris (2019, https://arxiv.org/abs/1903.01972v2), and Derrida & Lebowitz (1998, https://doi.org/10.1103/physrevlett.80.209) establish TUR and single-species exclusion large deviations without superionic string multiplicity or GB impedance walls.
