# Stream Charter: ws_01_tur_solid_electrolytes

**Title:** Exact Non-Equilibrium String-Parity Theorem, Carrier-Multiplicity Shot Noise, Floquet Grain-Boundary Unjamming, and Nanopore Observability in Concerted Solid Electrolytes  
**Graduated:** 2026-11-27  
**Updated:** 2026-11-28  
**Status:** verified (ready for Control Tower Round 3 `referee-critic` gate)

***

## 1. Core Hypothesis

In translationally invariant periodic multi-lane superionic channels ($M \times L$ sites, $N$ mobile cations, symmetric transverse lane exchanges) supporting concerted m-ion string shifts (`1^m 0 <-> 0 1^m` for $1 \le m \le L - 1$) alongside single-ion hops, exact combinatorial cluster-boundary parity $N_{1^m 0}(\mathcal{C}) \equiv N_{0 1^m}(\mathcal{C})$ enforces an exact bias-independent uniform non-equilibrium stationary state (`NESS`) $W_{\mathrm{bulk}}(\{A_{l,m}\}) \mathbf{1} = \mathbf{0}$ for arbitrary driving affinities. Consequently, at matched equilibrium conductivity $D_\sigma$ and matched transverse overtaking rate $\gamma_\perp$ (where linear impedance $Z(\omega)$ and equilibrium Nyquist noise $S_{II}(\omega, 0)$ are strictly degenerate across mechanisms), high-frequency MacDonald current noise converges directly to the longest active cooperative string length $F_{\mathrm{HF}}(A_{\mathrm{elem}}) \to m_{\max}$ while persistent string bursts amplify low-frequency $\mathcal{Q}_{\mathrm{TUR}}(A_{\mathrm{elem}}) \gg 1$.

Under soft nearest-neighbor Coulomb repulsion $V_{\mathrm{nn}} > 0$ (`KT1`), time-periodic Floquet grain-boundary driving (`KT2`), and exact Kohlrausch--Holm electro-thermal + interfacial impedance $2 Z_{\mathrm{int}}(\omega)$ + transimpedance amplifier budgets (`KT3`):
1. Carrier-multiplicity shot-noise contrast survives breaking Theorem 1's uniform measure across the sublattice-melted superionic regime ($\beta V_{\mathrm{nn}} \le 2.0$, $c \in [0.5, 0.7]$), starving only at simultaneous low filling and strong unscreened repulsion ($c = 0.3, \beta V_{\mathrm{nn}} = 3.0$).
2. High-frequency zero-mean bipolar/AC Floquet drive ($\omega_{\mathrm{drive}} \gg \omega_{\mathrm{GB}}$) completely eliminates nanoscale grain-boundary (`GB`) space-charge cation pile-up and rescues $F_{\mathrm{HF}} \to m$ in ultrathin nanocrystalline films ($d \le 10\text{--}15\text{ nm}$, where physical $f_{\mathrm{GB}} \ll f_{\mathrm{drive}} \ll f_{\mathrm{meas}} \sim f_{\mathrm{hop}}$), whereas the fundamental per-hop thermal field scale $E^* = k_B T / (q a) \approx 51.70\text{ MV/m}$ still dilutes micron-grain pellets ($L = 1000$ hops) below $0.05\%$ of the $300\text{ K}$ Nyquist floor at safe voltages.
3. By Kohlrausch's exact 3D elliptic identity, insulating-wall single-crystal nanopores ($V \le 0.35\text{ V}$) have exact geometry-independent peak supertemperature $\Delta T_{\mathrm{MH}} = \frac{\sigma V^2}{8 \kappa_{\mathrm{th}}} \le 0.0368\text{ K} \ll 1.0\text{ K}$ (and Au-contacted junctions have symmetric lumped isothermal-contact midplane temperature $\Delta T_{\mathrm{junc}} = \Delta T_{\mathrm{MH}} + \frac{G_{\mathrm{junc}} V^2}{4 \kappa_{\mathrm{elec}} d_{\mathrm{pore}}} \le 0.040\text{ K}$). Incorporating explicit electrode interfacial impedance $2 Z_{\mathrm{int}}(\omega)$ (`ASR_ct || c_dl`) proves that co-extensive nanoscale contacts ($\mathcal{A}_{\mathrm{exp}} = A_{\mathrm{contact}} / A_{\mathrm{pore}} = 1$) fail at $100\text{ kHz}$ IF ($\eta_{\mathrm{int}} < 10^{-3}$) and suffer $f_{\mathrm{int}} = \frac{\sigma}{\pi d_{\mathrm{mem}} c_{\mathrm{dl}} \mathcal{A}_{\mathrm{exp}}} > f_{\mathrm{hop}}$, whereas **both** (i) open-reservoir nanopores ($d_{\mathrm{pore}} \le 2 d_{\mathrm{mem}}$, $\mathcal{A}_{\mathrm{exp}} \ge 10^6$) and (ii) recessed micro-funnel / flared-via contacts ($\mathcal{A}_{\mathrm{exp}} \ge 200\text{--}500$ over low-k $\text{SiO}_2$ passivation, adding $< 10^{-4}\text{ pF}$ pad capacitance) achieve $10\text{ dB}$ Dicke radiometric mechanistic discrimination in sub-millisecond to $33\text{ ms}$ integration times across $\text{Li}_{10}\text{GeP}_2\text{S}_{12}$ (`LGPS`), $\text{Li}_6\text{PS}_5\text{Cl}$, and $\text{Li}_7\text{La}_3\text{Zr}_2\text{O}_{12}$ (`LLZO`) at $C_{\mathrm{par}} \le 0.2\text{ pF}$.

***

## 2. Shared Mathematical & Physical Conventions

- **Dimensionless Master-Equation Units (`01_derive.py`, `02_solve.py`, `KT1`, `KT2`):** Lattice spacing $a = 1$, mobile cation charge $q = 1$, thermal energy $k_B T = 1$ ($\beta = 1$), elementary per-bond affinity $A_{\mathrm{elem}} = q E a / (k_B T)$. Column-stochastic Markov generator $\dot{p} = W p$ ($\mathbf{1}^T W = \mathbf{0}^T$); tilted generator $W(s)_{ij} = \sum_{e: j \to i} r_e \exp(s \Delta Q_e)$ ($i \neq j$); scaled cumulant generating function $\lambda(s) = \sum_{n \ge 1} C_n s^n / n!$; bond Fano factors $F_{\mathrm{DC}} = C_2 / C_1 = 2 D_J / \langle J_Q \rangle$ and $F_{\mathrm{HF}} = S_{\mathrm{HF}} / \langle J_Q \rangle$; thermodynamic uncertainty quality ratio $\mathcal{Q}_{\mathrm{TUR}} = D_J \sigma_{\mathrm{ent}} / (k_B \langle J_Q \rangle^2) \ge 1$.
- **SI Experimental Nanopore, Interfacial & Radiometric Units (`KT2` dilution & `KT3`):** Ambient temperature $T = 300\text{ K}$, thermal voltage $V_T = k_B T / q = 25.852\text{ mV}$, hop vector $a = 0.5\text{ nm}$, characteristic field $E^* = V_T / a = 51.704\text{ MV/m}$; double-layer capacitance $c_{\mathrm{dl}} = 20\,\mu\text{F/cm}^2$, charge-transfer resistance $\mathrm{ASR}_{\mathrm{ct}} = 5.0\,\Omega\cdot\text{cm}^2$, contact-to-pore area expansion ratio $\mathcal{A}_{\mathrm{exp}} = A_{\mathrm{contact}} / A_{\mathrm{pore}}$; one-sided current power spectral density $S_{I,\mathrm{th}}(f) = 4 k_B T \, \mathrm{Re}[Y(f)]$ ($\text{A}^2/\text{Hz}$); conservative Dicke radiometer $10\text{ dB}$ threshold $\mathrm{SNR}_{\mathrm{Dicke}} = (\Delta S_I / S_{I,\mathrm{tot}}) \sqrt{B \tau_{\mathrm{int}}} \ge 10$.

***

## 3. Prior-Art Triage (arXiv / OpenAlex / Textbooks)

- **Farhadi & Limmer** (2025, `doi:10.1063/5.0297861`, `arXiv:2507.18556v1`): Continuum dilute fluid Poisson--Nernst--Planck electrolytes obeying $H_R = 1$; no discrete lattice exclusion, concerted m-ion string multiplicity, or series GB space-charge jamming.
- **He, Zhu, Epstein & Mo** (2017, `doi:10.1038/ncomms15893`): Ab initio MD demonstration of lowered concerted multi-ion migration barriers in LGPS, LLZO, and LATP without non-equilibrium fluctuation cumulants, Fano shot noise, or TUR bounds.
- **Barato & Seifert** (2015, `doi:10.1103/PhysRevLett.114.158101`), **Lebowitz & Spohn** (1999, `doi:10.1023/a:1004589714161`), & **Derrida & Lebowitz** (1998, `doi:10.1103/PhysRevLett.80.209`): Foundational Markovian TUR, fluctuation symmetry, and single-ion exclusion (`m = 1` ASEP) large deviations without cooperative m-ion string-boundary parity or Shockley--Ramo GB impedance walls.
- **Compaan & Haven** (1956, *Trans. Faraday Soc.* 52, 786) & **Murch** (1982, `doi:10.1016/0167-2738(82)90050-9`): Equilibrium tracer correlation factor and Haven ratio $H_R = D^* / D_\sigma$ restricted strictly to linear equilibrium response.
- **Kohlrausch** (1900, *Ann. Phys.* 306, 732), **MacDonald** (1949, *Rep. Prog. Phys.* 12, 56), **Holm** (1967, *Electric Contacts*), & **Rosenstein et al.** (2012, *Nat. Methods* 9, 487): Exact constriction supertemperature PDE, finite-frequency transit shot noise, and CMOS nanopore capacitive noise multiplication $e_n^2 \omega^2 C_{\mathrm{par}}^2$.

***

## 4. Explicit Kill-Tests & Stream Pipeline

- **Stage 1 (`01_derive.py` -> `01_derive.json`):** Symbolic `SymPy` and exact `fractions.Fraction` proofs of Theorem 1 (multi-lane string-boundary parity & uniform NESS across 1-, 2-, and 3-lane channels), Corollary 1.1 (exact equilibrium collective-current memory vanishing $J_1(0)\pi_{\mathrm{unif}} = \mathbf{0}$), Proposition 2 (exact hypergeometric $\langle N_{1^m 0} \rangle_{\mathrm{eq}}$ across `33` geometries), Theorem 3 ($\lim_{A \to \infty} F_{\mathrm{HF}} = m_{\max}$, $\lim_{A \to 0} \mathcal{Q}_{\mathrm{TUR}} = 1$), and Theorem 4 (Kohlrausch elliptic supertemperature $\nabla^2 u = 0 \implies \Delta T_{\mathrm{MH}} = \frac{\sigma V^2}{8 \kappa_{\mathrm{th}}}$).
- **Stage 2 (`02_solve.py` -> `02_solve.json`):** Unconfounded Haven-ratio map $H_R(m, c)$ at matched $D_\sigma$ and matched $\gamma_\perp = 2.0$, 55-digit `mpmath` 1st--4th cumulants ($C_1 \dots C_4$) across all bias points cross-checked against `float64` Drazin resolvents (`< 1e-12`) and `4 x 131,072`-trajectory Gillespie KMC (`< 1%`), plus full-frequency MacDonald spectra $S_{II}(\omega, A_{\mathrm{elem}})$.
- **Stage 3 (`03_kill_tests.py` -> `03_kill_tests.json`, `results.json`):**
  - **KT1:** Soft-Coulomb nearest-neighbor repulsion $\beta V_{\mathrm{nn}} \in \{0.0, 0.5, 1.0, 2.0, 3.0\}$ and fillings $c \in \{0.3, 0.5, 0.7\}$ breaking Theorem 1 (`55d mpmath` Lebowitz--Spohn & Schnakenberg + `65,536`-traj KMC + Glauber vs. Arrhenius rate check).
  - **KT2:** Time-periodic Floquet Gauss--Poisson master equation (`DOP853` vs. `Radau` `< 1e-14`) under zero-mean bipolar square-wave and sinusoidal AC drive across an 85%-resistance GB, testing nanograin space-charge unjamming vs. micron-grain ($L = 1000$) per-hop voltage dilution under breakdown-safe fields $E \le 100\text{ MV/m}$.
  - **KT3:** Exact Kohlrausch--Holm open-pore and Au-junction Joule self-heating, explicit series electrode interfacial impedance $2 Z_{\mathrm{int}}(\omega)$ across contact-area expansion $\mathcal{A}_{\mathrm{exp}} \in [1, 10^6]$, and TIA/cryo-HEMT $e_n^2 \omega^2 C_{\mathrm{par}}^2$ radiometric SNR budgets for LLZO, $\text{Li}_6\text{PS}_5\text{Cl}$, and LGPS ($d_{\mathrm{mem}} \in [5, 30]\text{ nm}$, $d_{\mathrm{pore}} \in [8, 100]\text{ nm}$, $V = 0.35\text{ V}$).
- **Stage 4 (`04_figures.py` -> `figures/*.png`):** Four 300-DPI publication figures visually audited for clarity and proportion.

***

## 5. Verification & Domain-of-Validity Contract

- [x] Analytical derivation + dimensional / limiting-case checks (`01_derive.py`, Theorems 1--4)
- [x] Un-clamped conservation / Schnakenberg / Lebowitz--Spohn / Gauss residuals logged in `results.json`
- [x] Independent dual-solver (`DOP853` vs. `Radau`, `mpmath` 55d LU vs. central-diff, `131,072`-traj bulk & `65,536`-traj KT1 Gillespie KMC, variable-area Kohlrausch BVP) cross-checks
- [x] Matched negative controls (`MC1`, `MC2`, `MC3` at matched linear $D_\sigma$, matched $\gamma_\perp$, and matched $Z(\omega)$)
- [x] EFT / UV / truncation / interfacial impedance / experimental geometry boundaries disclosed explicitly
- [ ] Cold `referee-critic` audit passed (0 P0, 0 P1) (Round 3 final check pending Control Tower review)
- [ ] Claims promoted to `ledger/claims.json` (`PROVEN_ANALYTIC | VERIFIED_NUMERIC | CAVEATED | RETRACTED`) (executed by Control Tower)
