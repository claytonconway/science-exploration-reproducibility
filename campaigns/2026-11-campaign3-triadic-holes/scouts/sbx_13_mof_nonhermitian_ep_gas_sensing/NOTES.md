# WS-13 Scout Notes: Non-Hermitian Exceptional-Point Optical Gas Sensing in Guest-Loaded Photonic MOFs vs. Passive Resolvent, Shot-Noise Fisher, and Film-Roughness Limits

**Session Status:** `KILLED` (`kill_wall_tag`: `passive-resolvent-and-roughness-null-collapse`)  
**Triadic Candidate Evaluated:** Campaign 3 Rank `#3` (`T10096+T11262`, Triadic Score `16.634` vs. flat baseline `6.384`; `c_AB = 0` direct 2020--2026 OpenAlex works; bridged via `T11682` Condensed Matter Physics & `T10666` Photonic Crystals; seeded spark `SPK-20261122-6A14`)  
**Execution Script:** `sandbox/sbx_13_mof_nonhermitian_ep_gas_sensing/probe.py` (`.venv/bin/python -B`, `11.06 s`)  
**Canonical Outputs:** `sandbox/sbx_13_mof_nonhermitian_ep_gas_sensing/probe_results.json`, `hmof_trace_ep_benchmark_summary.csv`

***

## 1. Three-Part Plain-Language Summary

1. **What We Tested:** Guided by `relate-db` pre-flight warnings (`CLM-WS02-RET-01` bandwidth-squeeze sum rule, `CLM-WS09-RET-01` throat-percolation choking, and `confounded-control-dilution`), we coupled exact Lorentz--Lorenz effective-medium gas-sorption optics across `3,291` crystallographic `hMOF` structures (`CO2`, `CH4`, `N2`, `Xe`), `54` experimental `CoRE-MOF 2019` rows (`47` unchoked on `CO2`), and `3` hysteretic gate-opening/breathing MOFs (`ELM-11`, `ZIF-8`, `MIL-53(Al)` under `SPK-20261122-6A14`) into passive 1D photonic-crystal dimers tuned to a **Pole-EP2** or **Zero-EP2**. Both exceptional-point sensors were benchmarked at strictly identical total MOF optical thickness ($D_{\mathrm{MOF}} = \lambda_0 / n_0$), intrinsic MOF scattering extinction ($\kappa_{\mathrm{loss}} = 0.0035$), and laser photon budget ($N_{\mathrm{phot}} = 10^{10}$) against a single-cavity critically coupled MOF Fabry--Perot (`CC-FP`), a non-EP split doublet (`DP-2`), a passive `2-Bounce CC-FP` retroreflector, and a balanced `CC-FP` bridge.
2. **What Happened (`KILLED` Across Both Arms):** In **Arm 1 (Linear Trace-Gas Sensing)**, we proved symbolically and verified in full-wave Maxwell electrodynamics that any Lorentz-reciprocal passive $N$-cavity network obeys $I_{\mathrm{int}}(\Delta) \le I_{\mathrm{QFI}}(\Delta) \le (N_{\mathrm{phot}} / \gamma_{\mathrm{loss}}^2)(1 - R(\Delta))^2 \le N_{\mathrm{phot}} / \gamma_{\mathrm{loss}}^2 \equiv I_{\mathrm{QFI}}^{\max}(\text{CC-FP})$. Single-cavity `CC-FP` already saturates the universal quantum bound (`1.000000`): passive MOF decay washes out real-frequency `Pole-EP2` dip splitting below $\lvert \Delta n_{\mathrm{bif}} \rvert = 15.418\,\kappa_{\mathrm{loss}} = 0.0540$ (`0 / 3,291` `hMOF`s split at `100--1,000 ppm`), realistic auxiliary-mirror loss ($\kappa_{\mathrm{aux}} = 5 \times 10^{-4}$) drops `Pole-EP2` strictly below `CC-FP` (`0.9694x` QFI; `0 / 3,291` wins in minimum detectable pressure $\sigma_P$), and `Zero-EP2` $\pi/2$ inter-cavity quadrature locking ($a_2 = -i a_1 \implies a_1^2 + a_2^2 = 0$) cancels on-resonance trace sensitivity (`0.5365x` off-resonance max). In **Arm 2 (Hysteretic Breathing Switches)**, Dual-MOF `Zero-EP2`'s ideal quartic deadband $R_{\mathrm{Zero\text{-}EP2}}(\omega_0; \epsilon) = [R_{\mathrm{CC\text{-}FP}}(\omega_0; \epsilon)]^2$ is algebraically identical to reflecting twice off a single non-EP `CC-FP` cavity (`2-Bounce CC-FP`, `23.0%` lower peak digital slope, `1.51x--1.54x < 2x` shot-noise Chernoff gain), while inter-cavity thickness disorder between two separate polycrystalline MOF films injects an un-tunable $\mathrm{Im}\det M_-(\Delta) = -2\eta\gamma_{\mathrm{loss}} \neq 0$ dark floor that collapses `ZIF-8` `Zero-EP2` contrast at `5 nm` spin-coat roughness from `278.99x` down to `7.33x` (`633 nm`), `8.21x` (`1550 nm`), and `14.12x` (`4260 nm`), losing across all three bands to 1-bounce `CC-FP` (`16.70x`) and by `20x--38x` to roughness-immune non-EP `2-Bounce CC-FP` (`278.99x`).
3. **Why It Matters:** Coupling porous MOF sorbents to passive optical exceptional points provides neither trace-gas Cramér--Rao SNR enhancement nor robust digital switching deadbands; a single critically coupled MOF Fabry--Perot cavity (used in 1-bounce mode for trace sensing or passive 2-bounce retroreflection for quartic background suppression) achieves the fundamental passive limit without inter-cavity lattice-matching collapse.

***

## 2. Step 0 `relate-db` Pre-Flight, Exact Theorems & 55-Digit Dual-Solver Verification

- **`relate-db` Epistemic Atlas Pre-Flight (`2,738` nodes, `5,143` edges, `26` claims, `12` scouts, `12` KillWalls, `1,229.59 ms`):** Surfaced `CLM-WS02-RET-01` (`sum-rule-bandwidth-squeeze`, hybrid `0.9172`), `CLM-WS09-RET-01` (`throat-percolation-congestion`, `0.8092`), `CLM-WS02-02` (`0.6155`), `CLM-WS09-02` (`0.6003`), and `CLM-WS06-RET-01` (`0.5927`). These directly mandated testing `WS-09` kinetic sieving ($\mathrm{PLD} \ge d_{\mathrm{kin}}$), matched MOF optical thickness, and non-EP `2-Bounce CC-FP` / bridge controls (`confounded-control-dilution`).
- **Exact Symbolic Theorems Verified in `SymPy` (`all_symbolic_residuals_zero == True`):**
  1. **Universal Passive Reciprocal Dissipation--Sensitivity Ceiling:** By Lorentz reciprocity, $\partial_{\epsilon_j} r(\Delta) = -i a_j(\Delta)^2$; combined with passive unitarity $1 - R(\Delta) = 2\langle a \vert \Gamma_{\mathrm{loss}} \vert a \rangle$ and $\Gamma_{\mathrm{loss}} \succeq \gamma_{\mathrm{loss}} P_{\mathrm{MOF}}$, Cauchy--Schwarz gives:

$$
I_{\mathrm{int}}(\Delta) \le I_{\mathrm{QFI}}(\Delta) = 4 N_{\mathrm{phot}} \left\lvert \frac{\partial r(\Delta)}{\partial \epsilon_0} \right\rvert^2 \le \frac{N_{\mathrm{phot}}}{\gamma_{\mathrm{loss}}^2} \bigl(1 - R(\Delta)\bigr)^2 \le \frac{N_{\mathrm{phot}}}{\gamma_{\mathrm{loss}}^2} = I_{\mathrm{QFI}}^{\max}(\text{CC-FP})
$$

  2. **`Pole-EP2` Manifold Bound:** Along $\kappa_0 = \lvert \gamma_r - \gamma_{\mathrm{loss}} \rvert / 2$ ($x = \gamma_r / \gamma_{\mathrm{loss}}$), complex poles split as $\mathrm{disc}_+(\epsilon_0) = \epsilon_0(\epsilon_0 + 4i\kappa_0)$, yet peak QFI obeys $I_{\mathrm{QFI}}^{\max}(\text{Pole-EP2}) / I_{\mathrm{QFI}}^{\max}(\text{CC-FP}) = [1 - (x^2 - 6x + 1)^2 / (x + 1)^4]^2 \le 1$, strictly $< 1$ whenever auxiliary loss $\gamma_1 > 0$.
  3. **Dual-MOF `Zero-EP2` Quadrature Cancellation & `2-Bounce` Factorization:** At $\gamma_1 = \gamma_2 = \gamma_{\mathrm{loss}}, \gamma_r = 2\gamma_{\mathrm{loss}}, \kappa = \gamma_{\mathrm{loss}}$, $a_2(0) = -i a_1(0) \implies a_1(0)^2 + a_2(0)^2 = 0$ ($I_{\mathrm{QFI}}(0) = 0$; off-resonance max $16/27 = 0.5926$), $R_{\mathrm{Zero\text{-}EP2}}(\omega_0; \epsilon_0) \equiv [R_{\mathrm{CC\text{-}FP}}(\omega_0; \epsilon_0)]^2$, max switching slope drops from $3\sqrt{3}/16 = 0.3248$ to $1/4 = 0.2500$, and inter-cavity detuning $\pm\eta$ locks $\mathrm{Im}\det M_-(\Delta) = -2\eta\gamma_{\mathrm{loss}} \neq 0$ for all $\Delta \in \mathbb{R}$.

| Verification Gate (`probe.py`) | Target / Theoretical Bound | Observed Value / Residual | Status |
| :-- | :-- | :-- | :--: |
| Lu & Hupp (2010) `ZIF-8` FP shift (`d = 1000 nm`, $m = 4$, $\Delta n = 0.04$) | `20--50 nm` experimental red-shift | `20.00 nm` at $\lambda_0 = 670.0\text{ nm}$ (`ws_02` area ratio `0.500`) | PASS |
| Un-clamped volume Ohmic passivity ($1 - R - T - A_{\mathrm{Ohmic}}$) | $\lvert \text{res} \rvert < 10^{-14}$ (`f64`), $< 10^{-50}$ (`55d`) | `2.33e-15` (`float64`), `3.77e-55` (`55d mpmath`) | PASS |
| `55`-digit `2x2` Abeles TMM vs. Redheffer S-matrix (`4` physical stacks) | `< 1e-13` on $r$, $\arg r$, integrated QFI | $\lvert \Delta r \rvert = 3.02 \times 10^{-54}$, $\Delta\arg r = 3.21 \times 10^{-53}$, QFI `9.83e-44` | PASS |
| `55`-digit TCMT quadrature vs. analytical Cauchy-residue integrals | `< 1e-13` across `5` Fisher integrals | `4.08e-56` max absolute discrepancy | PASS |
| Full-wave Puiseux root splitting vs. real-$\omega$ S-matrix linearity | $\nu_{\mathrm{EP2}} = 0.5$, $\nu_{S(\omega)} = 1.0$ | `Pole-EP2`: `0.500000`, `Zero-EP2`: `0.500000`, $S(\omega)$: `0.999995` | PASS |

***

## 3. Primary Two-Arm Kill-Test Results

### Arm 1: Linear Trace-Gas Cramér--Rao Bound (`3,291` `hMOF`s + `54` `CoRE-MOF 2019` Crystals, $N_{\mathrm{phot}} = 10^{10}$, $100\text{ um}^2$ Pixel)

| Analyte (`3,291` `hMOF`s; $d_{\mathrm{kin}}$) | Kinetic Sieve Choked ($\mathrm{PLD} < d_{\mathrm{kin}}$) | `Pole-EP2` Dip Splits at `100` / `1,000 ppm` | `EP2` Wins vs. `CC-FP` | Median $\sigma_P$ (`CC-FP`, `mPa`) | Median $\sigma_P$ (`Pole-EP2` real / `Zero-EP2` / `DP-2`, `mPa`) |
| :-- | :--: | :--: | :--: | :--: | :--: |
| **`CO2`** (`3.30 A`, $R_M = 6.65$) | `548` (`16.65%`) | `0` / `0` | **`0 / 2,743`** | **`125.63`** (`p10`: `13.02`) | `127.64` / `171.49` / `145.61` |
| **`CH4`** (`3.80 A`, $R_M = 6.58$) | `770` (`23.40%`) | `0` / `0` | **`0 / 2,521`** | **`710.06`** (`p10`: `165.94`) | `721.21` / `969.35` / `823.01` |
| **`N2`** (`3.64 A`, $R_M = 4.46$) | `548` (`16.65%`) | `0` / `0` | **`0 / 2,743`** | **`2435.36`** (`p10`: `842.58`) | `2473.52` / `3324.76` / `2822.80` |
| **`Xe`** (`3.96 A`, $R_M = 10.16$) | `770` (`23.40%`) | `0` / `0` | **`0 / 2,521`** | **`158.76`** (`p10`: `48.64`) | `161.30` / `216.71` / `184.00` |
| **`CoRE-MOF 2019 CO2`** (`54` rows) | `7` (`12.96%`) | `0` / `0` | **`0 / 47`** | **`12.25`** | `12.44` (`Pole-EP2` real) |

### Arm 2: `SPK-20261122-6A14` Hysteretic Breathing Switch & `PLD`-Sieve Common-Mode Rejection (`250`-Trial Roughness MC)

| Breathing MOF ($[\tau_{Af}, \tau_{Ms}]$ bar) | `1-Bounce CC-FP` CR ($\Delta R$) | Non-EP `2-Bounce CC-FP` CR ($\Delta R$) | `DP-2` CR | `Zero-EP2` CR (`0 nm` ideal) | `Zero-EP2` CR (`1` unit cell: `633` / `1550 nm`) | `Zero-EP2` CR (`5 nm` spin-coat: `633` / `1550` / `4260 nm`) |
| :-- | :--: | :--: | :--: | :--: | :--: | :--: |
| **`ELM-11`** (`[0.16, 0.35]`, $a = 1.28\text{ nm}$) | `16.52x` (`0.913`) | **`272.73x`** (`0.940`) | `24.83x` | `272.73x` | `8.99x` / `17.40x` | `7.10x` / `7.82x` / `12.50x` |
| **`ZIF-8`** (`[0.12, 0.22]`, $a = 1.70\text{ nm}$) | `16.70x` (`0.924`) | **`278.99x`** (`0.962`) | `25.29x` | `278.99x` | `8.65x` / `15.04x` | `7.33x` / `8.21x` / `14.12x` |
| **`MIL-53(Al)`** (`[2.10, 5.50]`, $a = 1.67\text{ nm}$) | `15.87x` (`0.922`) | **`251.74x`** (`0.965`) | `23.96x` | `251.74x` | `8.61x` / `14.97x` | `7.27x` / `8.13x` / `13.89x` |

- **Differential `2-MOF` `PLD`-Sieve Common-Mode Test (`66 / 72` `hMOF` scaffolds contain `CO2`-open / `CH4`-choked pairs):** Under common-mode interferent shift $u_{\mathrm{cm}} = 1.5$ and sieved target shift $u_{\mathrm{tgt}} = 3.0$, `Zero-EP2` leaks $R_{\mathrm{cm}} = 0.1296$ (`2.78:1` target/interferent ratio), whereas a non-EP balanced `CC-FP` bridge or `2`-pixel `CC-FP` readout achieves exact all-order common-mode cancellation ($R_{\mathrm{cm}} = 0.0000$, target signal `0.6923`).

***

## 4. Prior-Art Delta, Licensing Attributions & Recommendation

- **Literature & API Terms Notice:** Executed via `literature-search-openalex` (check terms at https://help.openalex.org/ and verify individual paper licenses before reuse) and `literature-search-arxiv` (check API terms at https://info.arxiv.org/help/api/index.html and individual paper licenses).
- **Prior-Art Counts & Key References:** OpenAlex (`topics.id:T10096,topics.id:T11262` -> `0` works; title/abstract `"exceptional point"` x `"metal-organic framework"|"ZIF-8"|"HKUST-1"` -> `0` MOF EP sensor works, with `32` full-text `"MOF"` hits arising from `"magneto-optical filters"` such as https://doi.org/10.1364/opticaopen.22191190) and arXiv (`0` hits) confirm zero prior combinations. Key anchors: Wiersig (2014, https://doi.org/10.1103/PhysRevLett.112.203901; 2020, https://doi.org/10.1038/s41467-020-16373-8), Hodaei et al. (2017, https://doi.org/10.1038/nature23280), Chen et al. (2017, https://doi.org/10.1038/nature23281), Lau & Clerk (2018, https://doi.org/10.1038/s41467-018-06477-7), Langbein (2018, https://doi.org/10.1103/PhysRevA.98.023805), Mortensen et al. (2018, https://doi.org/10.1364/OPTICA.5.001342), Duggan et al. (2022, https://doi.org/10.1021/acsphotonics.1c01535), Anderson et al. (2023, https://doi.org/10.1103/PhysRevApplied.19.034059), Lu & Hupp (2010, https://doi.org/10.1021/ja101415b), Hinterholzinger et al. (2012, https://doi.org/10.1039/c2jm15685g), and Serra-Crespo et al. (2012, https://doi.org/10.1021/ja300655f).
- **Recommendation (`KILLED`):** Do **not** graduate `WS-13`; record `passive-resolvent-and-roughness-null-collapse` in the `relate-db` Epistemic Atlas.
