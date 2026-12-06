# Lane WS-16 Wave 1 Scout Notes (`sbx_16_feedback_gie_detectability`)

**Verdict:** `NARROWED`  
**Execution:** `.venv/bin/python -B sandbox/sbx_16_feedback_gie_detectability/probe.py` (`29.02s`, all floats finite RFC-8259)

***

## 1. Exact Baseline Recovery & Un-Clamped Physical Invariants

- **Hatakeyama (`arXiv:2612.06073`) benchmark reproduction:** Exact gravitational softening $\epsilon_G = 0.515761$ ($\Omega_+ = 2.5133\times 10^{-3}\,\text{rad/s}$, $\Omega_- = 1.7489\times 10^{-3}\,\text{rad/s}$) recovers all five settings (`P30`, `P60`, `Q60`, `O60`, `O500`), including `O500`: $E_N = 1.211$ (paper `1.21`), $\beta = 8.634$ (`8.62`), $V_{qp}^- = 6.500$ (`6.499`), and closed-form Bartlett finite-time standard deviations $\sigma(\mathcal{V}_{qp}^-) = 1.795$ (paper Welch `1.93`) and $\sigma(\det\mathcal{V}^-) = 24.15$ (paper Welch `27.5`).
- **Dual-solver cross-check & invariants:** Closed-form Riccati matches `SciPy` CARE to `3.13e-13` and **50-digit `mpmath`** to `2.22e-15` (un-clamped Riccati residual `< 1e-49`). `SymPy` proves the exact closed-loop record identity $D_{\text{cl}}(\omega) I_{\text{cl}}(\omega) - D_{\text{open}}(\omega) I_{\text{open}}(\omega) \equiv 0$.

***

## 2. Core Theorem & Unexpected Spectral Cancellation Discovery (`SPK-20261206-2B9A`)

1. **Exact Zero-Bias Feedback-Decoupled Relative-Wiener Theorem:** In `2612.06073` Eq. `(eq:anticausal)`, conjugating the closed-loop causal filter $\overleftarrow{H}_q^{\text{naive}} = (\overrightarrow{H}_q^{\text{cl}})^*$ conjugates the causal feedback pole into a spurious anti-causal feedback force, causing catastrophic bias as feedback damping $g_{\text{fb}}$ increases ($\det\widehat{V}^- = -0.528 < 0$ at $g_{\text{fb}} = 0.1$, `+11.45` at $g_{\text{fb}} = 1.0$, `0.0%` GIE detection for $g_{\text{fb}} \ge 0.5$). Mapping the time-reversal-symmetric open-loop relative filter onto the closed-loop record via $H_j^{\text{exact}}(\omega) = H_{j,\text{open}}(\omega)\cdot[D_{\text{cl}}(\omega)/D_{\text{open}}(\omega)]$ eliminates feedback bias identically (**max bias `9.52e-13`** across $g_{\text{fb}} \in [0.005, 5.0]$) while keeping the true conditional covariance $V^\pm$ and $E_N$ strictly invariant.
2. **Impedance-Matched Cross-Entry Cancellation Beating the Oracle `Exact V_qp` Floor:** Broadening the closed-loop resonance from $g_{\text{fb}} = 0.005$ to $g_{\text{fb}}^* = 1.00$ (matching the conditional Kalman bandwidth $\omega_\theta^-$) slashes $\sigma(\mathcal{V}_{qp}^-)$ by **`25.0x`** (`1.795 -> 0.0717`), drives spectral overlap correlation $\rho(\mathcal{V}_{qq}^-, \mathcal{V}_{qp}^-)$ from `+0.100` to **`+0.973`**, and collapses $\sigma(\det\mathcal{V}^-)$ by **`18.58x`** (`24.146 -> 1.300`), which is **`23.5%` below even the irreducible oracle floor (`1.699`)** where an omniscient oracle supplies exact $V_{qp}^-$! Over-damping ($g_{\text{fb}} = 5.0$) flips $\rho$ negative (`-0.735`) and re-inflates $\sigma(\det\mathcal{V}^-)$ to `2.577`.
3. **Finite-Time GIE Rescue (`N = 2000` un-clamped Whittle Monte Carlo at $T = 3\times 10^6\,\text{s}$):**
   - **`O500`:** Detection jumps **`8.0x`** (`8.2%` naive -> **`65.5%`** exact at $g_{\text{fb}} = 1.0$, `67.2%` at $g_{\text{fb}} = 2.0$; at $T = 0.5\,\text{Ms}$, **`10.3x`** from `4.1% -> 42.2%`).
   - **`O60`:** Jumps from `78.2% ->` **`99.9%`** (`sig_det` `0.301 -> 0.092`). **`P30`:** Jumps from `72.3% ->` **`98.5%`** (`sig_det` `0.106 -> 0.062`).
   - **Independent time-domain Van Loan exact-exponential SDE check (`32` trials, $T_{\text{seg}} = 5.24\times 10^5\,\text{s}$):** Confirms **`25.0x`** collapse in $\sigma(\mathcal{V}_{qp}^-)$ (`1.721 -> 0.0689`) and **`17.8x`** collapse in $\sigma(\det\mathcal{V}^-)$ (`25.06 -> 1.410`), while exposing a practical low-frequency Welch window roll-off (`mean_Vpp = 6.547` vs. `6.646`, requiring long segments without constant-mean DC-notch detrending).

***

## 3. Matched Classical-LOCC / Oppenheim CQ Controls & Hostile Kill-Tests

| Test / Control | Attack / Regime | Observed Result | Boundary / Status |
| :--- | :--- | :--- | :--- |
| **Control C1 (Oppenheim CQ)** | Identical $\Omega_-$, excess diffusion $\Delta S_{ww}^{\text{CQ}}$ (`2203.01982`) | `2x` min CQ diffusion (`true_beta = -7.43`): **`0.0%`** false positives (`0/2000`); exact $\beta=1$ boundary gives `46.8%` by symmetry | **PASS** (and shows witness needs $\beta > 1 + z_\alpha\sigma_\beta$) |
| **Control C2 (Zero Gravity)** | $\epsilon_G = 0$ at `O500`, $g_{\text{fb}} = 1.0$ | **`0.05%`** false positive rate (`1/2000`) | **PASS** |
| **KT-1 (Calibration & Delay)** | Gain error $\delta g/g \in [0, 10\%]$, delay $\tau \in [0, 5\,\text{s}]$ | `dg/g = 1%`: `59.2%`, `2%`: `56.3%`, `5%`: `41.8%` (`det_h=0.71`), `10%`: `14.5%`; delay tolerant up to $\tau = 2\,\text{s}$ (`61.3%`) | Requires feedback gain calibration **`< 2%`** |
| **KT-2 (Optical Loss & Temp)** | $\eta_{\text{det}} \in [0.7, 1.0]$; $T_{\text{env}} \in [1, 15\,\text{K}]$ | $\eta = 0.95$: $E_N$ crashes `1.21 -> 0.065` (`18.5%`); **$\eta \le 0.90$ KILLED** ($E_N = 0$). Surprisingly, $T = 4\,\text{K}$ lifts `O500` to **`87.5%`** (wider $\det V^-$ margin) before thermal kill at $T = 8\,\text{K}$ | **KILLED** for $>5\%$ optical loss at $\theta = 2.988$; survives $T \le 4\,\text{K}$ |
| **KT-3 (Casimir--Polder)** | Gold cylinders, $d_{\text{gap}} = 399\,\mu\text{m} \to 15\,\mu\text{m}$ | At $399\,\mu\text{m}$: $\epsilon_{\text{CP}}/\epsilon_G = 5.16\times 10^{-6}$ (negligible); `10%` at `52.9 um`, `100%` masking at `33.3 um` | Safe for $d_{\text{gap}} \gtrsim 60\,\mu\text{m}$ |

***

## 4. Prior-Art Delta

- `0` matches across 31 full-text Pillar 2 papers (`subq-savant-1.4` `spark_binding`); only `1` arXiv match (`2612.06073` itself) and distinct from three-trajectory estimator `arXiv:2607.06431`.
- **Recommendation for Wave 2:** Primary Pillar 2 formal stream (`ws_16`: exact zero-bias feedback-decoupled theorem, Bartlett-Wishart variance tensor, impedance-matched cancellation law, multitaper/unwindowed low-frequency SDE verification, and Oppenheim CQ / optical-loss phase diagram).
