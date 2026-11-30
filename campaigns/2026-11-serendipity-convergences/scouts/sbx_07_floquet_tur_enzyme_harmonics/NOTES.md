# WS-07 Scout Notes: Zero-Mean Oscillatory Harmonics (`1w` vs. `2w`) & Floquet `TUR` in Bottlenecked Enzymes

**Session Status:** `KILLED`  
**Spark Evaluated:** `SPK-20261129-E3D1` (`WS-07`, OpenAlex Hole `#4` `T11520+T10404`, score `5.111`)  
**Script & Data:** `sandbox/sbx_07_floquet_tur_enzyme_harmonics/probe.py` -> `probe_results.json` (`69.07 s`, `SymPy` + `55-digit mpmath` + `131,072`-trajectory Extrande Gillespie `KMC`)

***

## 1. Conserved-Site Markov Model, Exact Haldane Degeneracy & Rank-1 Dyson Factorization

We construct thermodynamically consistent reversible continuous-time Markov enzymatic cycles on a single conserved active site ($P_E(t) + P_{ES}(t) + P_{EP}(t) = 1$) catalyzing $E + S \rightleftharpoons ES \rightleftharpoons EP \rightleftharpoons E + P$ with pseudo-first-order substrate binding $k_1^+(t) = k_{10}[S](t)$, chemostatted product rebinding $k_{-3}$, and Schnakenberg cycle affinity $\mathcal{A}([S]) = \ln\bigl((k_{10}[S] k_2 k_3)/(k_{-1} k_{-2} k_{-3})\bigr) = \mathcal{A}_0 + \ln([S]/[S]_0)$. Symbolic `SymPy` elimination proves the exact Haldane turnover law:

$$
v_{\mathrm{ss}}([S]) = \frac{k_{\mathrm{cat}}([S] - [S]_{\mathrm{eq}})}{K_M + [S]}, \qquad k_{\mathrm{cat}} = \frac{k_2 k_3}{k_2 + k_{-2} + k_3}, \qquad K_M = \frac{k_2 k_3 + k_{-1}(k_{-2} + k_3) + k_{-3}(k_{-1} + k_2 + k_{-2})}{k_{10}(k_2 + k_{-2} + k_3)}
$$

Matching $(k_{\mathrm{cat}}, K_M, \mathcal{A}_0)$ across (a1) a reversible fast-chemistry bottleneck ($k_2 = k_{-2} = 10\,k_{\mathrm{cat}}$, slow release $k_3 = 2.222\,k_{\mathrm{cat}}$), (a2) a downhill fast-chemistry bottleneck ($k_2 = 10\,k_{\mathrm{cat}}, k_{-2} = 1\,k_{\mathrm{cat}}$, slow release $k_3 = 1.222\,k_{\mathrm{cat}}$), (b1) a 3-state catalysis-limited control ($k_2 = 1.05\,k_{\mathrm{cat}}, k_3 = 31.0\,k_{\mathrm{cat}}$), and (b2) a 2-state single-intermediate Michaelis--Menten (`MM`) control renders **both** $v_{\mathrm{ss}}([S])$ and stationary entropy production $\dot{\sigma}_{\mathrm{ss}}([S]) = k_B v_{\mathrm{ss}}([S]) \mathcal{A}([S])$ identical across all $[S] > 0$ (verified to $5.10 \times 10^{-56}$ across $[S]/K_M \in [10^{-3}, 10^3]$).

**Exact Rank-1 Dyson Resolvent Factorization:** Under zero-mean substrate modulation $[S](t) = [S]_0(1 + \varepsilon \cos(\omega t))$, perturbation enters solely via the rank-1 operator $M_1 = -k_{10}[S]_0 \mathbf{e}_1 \mathbf{1}^T$. Defining $H_E(s) = k_{10}[S]_0(s + \Gamma_{\mathrm{cat}})/(s^2 + \Gamma_{\mathrm{tot}} s + \Sigma_S)$ (with $H_E(0) \equiv [S]_0/(K_M + [S]_0)$) and $G_P(s) = k_{10}[S]_0(k_2 k_3 + k_{-3}(k_2 + k_{-2}) + k_{-3} s)/(s^2 + \Gamma_{\mathrm{tot}} s + \Sigma_S)$, symbolic algebra proves:

$$
\chi_1(\omega) = P_E^{(0)} G_P(i\omega), \qquad \chi_2(2\omega) = -\frac{1}{2} P_E^{(0)} H_E(i\omega) G_P(2i\omega), \qquad \Delta \bar{J}_2(\omega) = -\frac{1}{2} \chi_1(0)\,\mathrm{Re}[H_E(i\omega)]
$$

At $\omega \to 0$, $\chi_1(0) = [S]_0 v_{\mathrm{ss}}'([S]_0)$ and $\chi_2(0) = \Delta \bar{J}_2(0) = \frac{1}{4}[S]_0^2 v_{\mathrm{ss}}''([S]_0)$ are **identically degenerate** across all matched models.

***

## 2. Analytical Baselines, `55`-Digit Invariants & Dual-Solver Cross-Check

| Verification Gate | Exact Target / Literature Identity | Observed Value / Residual | Status |
| :--- | :--- | :--- | :---: |
| Kou--Xie 2-state `MM` Fano factor ($k_1^+=2, k_{-1}=1, k_2=2$) | Kou et al. (2005) Eq. (19): $17/25 = 0.68$ | $0.6800000000000000$ (err. $6.64 \times 10^{-20}$) | PASS |
| Moffitt--Bustamante 3-step Erlang bound | Unidirectional equal-rate $F_{\mathrm{DC}} = 1/3$ | $0.3333333333333333$ (err. $2.22 \times 10^{-19}$) | PASS |
| Barato--Seifert equilibrium `TUR` limit ($\delta\mathcal{A} = 10^{-7}$) | $\lim_{\mathcal{A}\to 0} \mathcal{Q}_{\mathrm{TUR}}(\mathcal{A}) = 1$ | $1.0000000000000009$ (err. $8.27 \times 10^{-16}$) | PASS |
| Symmetric-barrier no-pumping vs. 2-param Berry loop | $\lvert \bar{J}_{\mathrm{1\text{-}param}} \rvert = 0$ vs. $\bar{J}_{\mathrm{Berry}} \ne 0$ | $6.09 \times 10^{-58}$ vs. $-2.983 \times 10^{-3}$ | PASS |
| Active-site conservation & Floquet fixed point (`55d`) | $\lvert \sum_i P_i(t) - 1 \rvert$, $\lVert U_0(T)\pi_0 - \pi_0 \rVert_\infty$ | $1.84 \times 10^{-55}$, $1.94 \times 10^{-55}$ | PASS |
| Steady-state $v([S])$ & $\dot{\sigma}([S])$ degeneracy (`55d`) | $\max_{[S]} \lvert \Delta v_{\mathrm{ss}} \rvert$, $\max_{[S]} \lvert \Delta \dot{\sigma}_{\mathrm{ss}} \rvert$ | $5.10 \times 10^{-56}$, $6.53 \times 10^{-55}$ | PASS |
| Koyuk--Seifert--Pietzonka periodic `GTUR` ($\omega\tau_{\mathrm{rel}} \in [0.05, 20]$) | $\mathcal{Q}_{\mathrm{GTUR}}(\omega) \ge 1$ across all models | $\min \mathcal{Q}_{\mathrm{GTUR}} = 2.0611 \ge 1$ | PASS |
| `mpmath` (`55d`) vs. Extrande `KMC` ($131{,}072$ traj, $\varepsilon=0.20$) | $\bar{J}_{\mathrm{Fl}}$, $F_{\mathrm{Fl}}$, $\mathrm{Im}\,C_1$ ($\omega = 2.5$) | `0.025%`, `0.386%`, `1.39%` | PASS |
| `mpmath` (`55d`) vs. Extrande `KMC` ($131{,}072$ traj, $\varepsilon=0.60$) | Nonlinear $2\omega$ amplitude $\lvert C_2 \rvert$ ($\omega = 1.2$) | $0.018561$ vs. $0.018570$ (`0.045%`) | PASS |

***

## 3. Primary Kill-Test: Two-Sided Schur-Complement Collapse & Shot-Noise Wall (`eps <= 0.20`)

Evaluating two-sample lock-in discrimination `SNR` over $N_{\mathrm{turnovers}} \in \{10^4, 10^5\}$ using exact finite-frequency MacDonald--Chay--Hill counting noise $S_{JJ}(n\omega)$, fluorogenic photon detection efficiency $\eta_{\mathrm{det}} = 0.60$, and Poisson background rate $B_{\mathrm{bg}} = 0.10\,v_0$ (cross-checked by `512` synthetic microfluidic `KMC` experiments at $N_{\mathrm{turnovers}} = 10^4$, yielding empirical $\mathrm{SNR}_{1\omega} = 0.774$ and $\mathrm{SNR}_{2\omega} = 0.023$) kills `WS-07` across the parameter space (`k_2/k_cat in {5, 10, 25}`, `k_10 in {2, 5, 15}`):

| Benchmark Comparison (`k_cat = 1, K_M = 1, A_0 = 6, S_0 = 1, eps = 0.20`) | Pole Pair $(\lambda_1, \lambda_2)$ | $F_{\mathrm{DC}}$ | $\mathrm{SNR}_{1\omega}$ ($10^4$, real) | $\mathrm{SNR}_{1\omega}$ ($10^5$, real) | $\mathrm{SNR}_{2\omega}$ ($10^5$, real / ideal) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Unpinned $k_{10}$:** `cand_rev` ($k_2=k_{-2}=10$) vs. minimax 2-state ($k_{10}'=3.71$) | $(8.57, 25.92)$ vs. $7.41$ | $0.850$ vs. $0.870$ | $0.396$ | $1.253$ | $0.065$ / $0.092$ |
| **Unpinned $k_{10}$:** `cand_down` ($k_2=10, k_{-2}=1$) vs. minimax 2-state ($k_{10}'=1.68$) | $(3.42, 35.70)$ vs. $3.35$ | $0.686$ vs. $0.708$ | $0.158$ | $0.498$ | $0.009$ / $0.013$ |
| **Pinned $k_{10}=5$:** `cand_rev` ($k_2=k_{-2}=10$) vs. `ctrl_cat` ($k_2=1.05, k_3=31$) | $(8.57, 25.92)$ vs. $(10.33, 31.52)$ | $0.850$ vs. $0.877$ | $0.307$ | $0.971$ | $0.096$ / $0.136$ |
| **Pinned $k_{10}=5$:** `cand_down` ($k_2=10, k_{-2}=1$) vs. `ctrl_cat` ($k_2=1.05, k_3=31$) | $(3.42, 35.70)$ vs. $(10.33, 31.52)$ | $0.686$ vs. $0.877$ | $1.050$ | $3.322$ | $0.355$ / $0.506$ |
| **Global Max (`k_2/k_cat >= 10`):** Pinned $k_{10}=15$, `cand_down` vs. 2-state | $(3.65, 100.34)$ vs. $30.0$ | $0.722$ vs. $0.968$ | $1.505$ | **$4.759 < 5$** | $0.544$ / **$0.770 < 5$** |

1. **$\varepsilon^2$ Shot-Noise Wall on $2\omega$ Rectification & Floquet `TUR` Shifts:** Because $\chi_2(0)$ is degenerate and gentle non-denaturing driving restricts $\varepsilon^2 \le 0.04$, differential $2\omega$ amplitudes satisfy $\varepsilon^2 \lvert \Delta \chi_2(2\omega) \rvert \le 2.6 \times 10^{-3}\,k_{\mathrm{cat}}$, capping two-sample $\mathrm{SNR}_{2\omega} \le 0.770$ (ideal) and $\le 0.546$ (realistic fluorogenic) at $N_{\mathrm{turnovers}} = 10^5$ across all `18` grid models (requiring $1.98 \times 10^7$ turnovers on the primary benchmark to reach $\mathrm{SNR}_{2\omega} = 5$). Likewise, periodic Floquet Fano shifts satisfy $\lvert F_{\mathrm{Floquet}}(\omega) - F_{\mathrm{DC}} \rvert \le 1.12 \times 10^{-3}$, buried $> 20\times$ below finite-window variance.
2. **Two-Sided Schur-Complement Adiabatic Collapse on $1\omega$ Admittance:** Steady-state $v([S])$ fixes $(k_{\mathrm{cat}}, K_M)$ but leaves bare $k_{10} > k_{\mathrm{cat}}/K_M$ unpinned. When `ES <-> EP` is fast and reversible ($K_{\mathrm{chem}} \sim 1$), $ES \oplus EP$ lumps adiabatically into one bound state with $\lambda_{\mathrm{slow}} \to k_{10}(K_M + [S]_0)$, matching 2-state `MM` at the same $k_{10}$. Conversely, when `ES -> EP` is fast and downhill ($K_{\mathrm{chem}} \gg 1$), keeping $K_M$ fixed forces rapid pre-equilibrium unbinding $k_{-1} \gg k_2$ so $ES$ becomes a fleeting transition state and $(E, EP)$ collapses onto an effective 2-state `MM` cycle with $k_{10}^{\mathrm{eff}} = \lambda_{\mathrm{slow}}/(K_M + [S]_0)$, collapsing both $\mathrm{SNR}_{1\omega} \le 1.461 < 5$ and static $\lvert \Delta F_{\mathrm{DC}} \rvert \le 0.022$ ($0.0070$ at $k_{10}=15$). Even with $k_{10} \in [2, 15]$ externally pinned, realistic fluorogenic shot noise keeps $\mathrm{SNR}_{1\omega} \le 4.759 < 5$ for all $k_2/k_{\mathrm{cat}} \ge 10$.

***

## 4. Prior-Art Delta & Literature Attribution

Searches executed via `literature-search-openalex` (terms: https://help.openalex.org/), `literature-search-arxiv` (API terms: https://info.arxiv.org/help/api/index.html; verify individual paper licenses before reuse), and local `book-shelf` FTS5 (`[Sztrik, Basic Queueing Theory, Ch. 1, pp. 10--13]` for ergodic CTMC sojourn relations; `0` enzymatic Floquet/`TUR` books indexed):
- OpenAlex `tiab`: `"Michaelis-Menten" AND ("second harmonic" OR "nonlinear electrochemical" OR "Floquet") AND ("thermodynamic uncertainty" OR "Fano factor")` -> **0 hits** (confirming OpenAlex Hole `#4`).
- Closest literature: Watanabe, Ishiguro & Oka (2026, https://arxiv.org/abs/2607.17072v2) develop Floquet counting statistics for stepwise-switched 2-state `cAMP` `MM` reactions without 3-state product-release choke degeneracy or harmonic shot-noise `SNR` limits; Barato & Seifert (2015, https://doi.org/10.1021/acs.jpcb.5b01918) and Kou et al. (2005, https://doi.org/10.1021/jp051490q) analyze strictly stationary enzymatic Fano factors; Sinitsyn & Nemenman (2007, https://doi.org/10.1209/0295-5075/77/58001, https://arxiv.org/abs/q-bio/0612018v2; 2010, https://doi.org/10.1049/iet-syb.2010.0064, https://arxiv.org/abs/1001.4212v1) and Ohkubo (2008, https://doi.org/10.1063/1.3026510, https://arxiv.org/abs/0712.4105v2) treat 2-state geometric pumping; Koyuk, Seifert & Pietzonka (2019, https://doi.org/10.1088/1751-8121/aaeec4, https://arxiv.org/abs/1809.02113v2) and Barato et al. (2018, https://doi.org/10.1088/1367-2630/aae512, https://arxiv.org/abs/1806.07837v2; 2019, https://doi.org/10.1088/1742-5468/ab3457, https://arxiv.org/abs/1810.11894v1) establish general periodic `GTUR` bounds without enzymatic Schur-complement harmonic collapse.
