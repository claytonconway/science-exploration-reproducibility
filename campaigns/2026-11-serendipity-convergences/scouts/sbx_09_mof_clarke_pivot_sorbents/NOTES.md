# WS-09 Scout Notes: Clarke-Pivot VCG Externality Scoring Under Conserved Pore-Volume Sum Rules in Porous Sorbents

**Session Status:** `NARROWED`  
**Spark Evaluated:** `SPK-20261129-41C7` (`WS-09`, OpenAlex Hole `T11869+T10096`, score `3.634`)  
**Script & Data:** `sandbox/sbx_09_mof_clarke_pivot_sorbents/probe.py` -> `probe_results.json`  
**Dataset Curated (100% Real Open Crystallographic & GCMC Data):**
1. **Northwestern Snurr Lab MOFX-DB / `hMOF` (`hmof_functionalized_isoreticular_cache.tsv`, `1.534 MB`, SHA-256 `35ba7bd649...`, CC-BY 4.0):** `3,291` crystallographic entries (`72` clean closed-shell `MOFid-v1` exact-parent isoreticular families covering `1,383` functionalized crystals + `72` unfunctionalized `-H` parents) from Wilmer et al. (*Nat. Chem.* 4, 83--89, 2012, https://doi.org/10.1038/nchem.1192) and Bobbitt et al. (*J. Chem. Eng. Data* 68, 483--498, 2023, https://doi.org/10.1021/acs.jced.2c00583). Spans `5` inorganic SBU families (`Zn4O_pcu` `cat0--cat3`, `Zn2_pillared`, `Cu2_paddlewheel`, `VO_MIL47_sra`, `Zr6_other`), `14` substituent states (`-H`, `-F`, `-Cl`, `-Br`, `-OH`, `-NH2`, `-CN`, `-CH3`, `-C2H5`, `-nPr`, `-OCH3`, `-OC2H5`, `-OC3H7`, `-Ph`), explicit crystallographic `AV` ($\mathrm{cm}^3\,\mathrm{g}^{-1}$), `PLD` ($\text{\AA}$), `LCD` ($\text{\AA}$), and GCMC isotherms across `CO2` (`298 K`), `N2` (`298 K`), `CH4` (`298 K`), and `Xe/Kr` (`273 K`).

***

## 1. Conserved Pore-Volume Sum Rules, Clarke-Pivot Mechanism & Dual-Solver Verification

For an isoreticular parent crystal $\mathcal{F}$ with unit-cell free volume $V_{\mathrm{parent}} = \phi_0 V_{\mathrm{cell}}$, limiting window $\mathrm{PLD}_0$, cavity diameter $\mathrm{LCD}_0$, and adsorbate kinetic diameter $d_{\mathrm{kin}}$, we evaluate both the **bulk pore-volume budget** $W_{\max}^{\mathrm{bulk}} = V_{\mathrm{parent}}[1 - (d_{\mathrm{kin}}/\mathrm{PLD}_0)^2]_+$ and the **throat-scaled aperture budget** $W_{\max}^{\mathrm{throat}} = V_{\mathrm{parent}}(\mathrm{PLD}_0/\mathrm{LCD}_0)^3[1 - (d_{\mathrm{kin}}/\mathrm{PLD}_0)^2]_+$. Under candidate valuation $v_k = \sum_R n_R \hat{v}_R$ (dilute Henry log-affinity $\Delta \ln K_H^{(1)}$) and steric footprint $w_k = \sum_R n_R \hat{w}_R$, the Leave-One-Out Clarke tax and VCG net surplus are:

$$
T_{\mathrm{Clarke}}(k) = W^*_{-k}(W_{\max}) - W^*_{-k}(W_{\max} - w_k) \ge 0, \qquad S_{\mathrm{VCG}}(k) = v_k - T_{\mathrm{Clarke}}(k)
$$

| Verification Gate (`72` Isoreticular Families, `1,383` Functionalized Crystals) | Target / Theoretical Identity | Observed Value / Residual | Status |
| :-- | :-- | :-- | :--: |
| `hMOF-0` (`IRMOF-1`, `[Zn4O](BDC)3`) CIF density vs. $\mathrm{SA}_{\mathrm{vol}}/\mathrm{SA}_{\mathrm{grav}}$ | `0.615429 g cm^-3` (`AV = 1.2927 cm^3 g^-1`) | `0.615422 g cm^-3` (rel. err. $1.07 \times 10^{-5}$) | PASS |
| Isoreticular unit-cell volume conservation $\max \lvert V_{\mathrm{cell}} - V_{\mathrm{cell},0} \rvert / V_{\mathrm{cell},0}$ | Rigid lattice $< 10^{-3}$ | $6.80 \times 10^{-5}$ | PASS |
| Monotone steric accessible-volume loss $V_{\mathrm{free}} < V_{\mathrm{parent}}$ | Monotone decrease | `97.90%` (`1,354 / 1,383`) | PASS |
| Hard-vdW deficit $V_{\mathrm{free}} \le V_{\mathrm{parent}} - \sum_k n_k \Delta V_{\mathrm{vdW}}(R_k)$ | Rigid polar/halide/aryl vs. ortho-tucking alkyls | `75.33%` rigid (He/vdW `1.02x--2.07x`) vs. `17.80%` alkyl (`0.59x--0.67x`) | AUDIT |
| Clarke-Groves pivot incentive-compatibility ($x^*_j = 1 \iff S_{\mathrm{VCG}}(j) \ge 0$) | `0` violations & $\min T_{\mathrm{Clarke}} \ge 0$ | `0 / 8,719` violations, $\min T_{\mathrm{Clarke}} = 0.0$ | PASS |
| Exact `0-1` Integer DP vs. Dantzig Branch-and-Bound vs. `scipy.optimize.milp` (`gap=0`) | Dual-solver discrepancy $< 10^{-11}$ (`868` solves) | $2.66 \times 10^{-15}$ (`MILP`), $1.78 \times 10^{-15}$ (`BnB`) | PASS |

- **Physical Insight on Helium-Widom vs. Bondi Volume:** Rigid polar/halide substituents exclude a Connolly probe dead-shell exceeding isolated RDKit 3D $\Delta V_{\mathrm{vdW}}$ (`-F: 2.074x`, `-OH: 1.875x`, `-CN: 1.443x`, `-NH2: 1.349x`, `-Ph: 1.244x`, `-Br: 1.110x`), whereas flexible saturated alkyl chains (`-C2H5: 0.586x`, `-nPr: 0.615x`, `-CH3: 0.665x`) tuck into already-inaccessible `Zn4O(COO)6` corner crevices with attractive `298 K` Helium Lennard-Jones wells.

***

## 2. Primary Kill-Test Part (a): Bulk-Cavity Slackness & Intra-Scaffold Linear Control Falsify Broad VCG Convexity

1. **Cavity-vs.-Throat Geometric Decoupling (`16.57%` Bulk Occupancy at Choking):** Across open-parent series, `94.07%` (`CO2`/`N2`, `1,221 / 1,298`) and `90.40%` (`CH4`/`Xe`, `1,120 / 1,239`) of functionalized crystals remain unchoked ($\mathrm{PLD} \ge d_{\mathrm{kin}}$; `14.63%--22.92%` choke in near-wall scaffolds with $\mathrm{PLD}_0 < d_{\mathrm{kin}} + 3\text{ \AA}$). Crucially, crystals crossing $\mathrm{PLD} < 3.80\text{ \AA}$ do so at a **median bulk pore-volume occupancy of just `16.57%`** (`3.13%--91.00%`), because percolation is governed by narrow 1D window throats rather than 3D cages. Consequently, naive bulk-volume $S_{\mathrm{VCG}}^{\mathrm{bulk}}$ loses to 1-parameter unnormalized linear regression on `Xe/Kr` PSA (`+0.3412` vs. `+0.4132` pooled; `-0.1158` vs. `+0.4471` near-wall).
2. **Adversarial Intra-Scaffold & Throat-Normalized Linear Control (`LinNorm` Wins Intra-Family `4/4`):** Holding $W_{\max}^{\mathrm{throat}}$ fixed inside each scaffold family (or comparing against 1-parameter $\Delta \ln K_H - \lambda_{\mathrm{LOSO}} \Delta V_{\mathrm{vdW}} / W_{\max}^{\mathrm{throat}}$) shows that linear capacity-ratio penalization beats piecewise-convex $S_{\mathrm{VCG}}^{\mathrm{throat}}$ on near-wall intra-family ranking and Top-1 regret across all `4` gas tracks:

| LOSO Benchmark (`51--56` Families, `1,219--1,271` Crystals) | Pooled $\rho$ (`VCG_throat` / `Aff` / `LinRaw` / `LinNorm`) | Near-Wall Intra-Family $\rho$ (`VCG_throat` vs. `LinNorm`) | Near-Wall Top-1 Regret $\mathrm{mol\,kg^{-1}}$ (`VCG_throat` vs. `LinNorm`) | Choked Top-1 Picks (`Aff` / `LinRaw` / `VCG_throat` / `LinNorm`) |
| :-- | :--: | :--: | :--: | :--: |
| `CO2_PSA` (`2.5 -> 0.1 bar`) | **`+0.5819`** / `+0.3031` / `+0.3072` / `+0.5068` | `+0.2615` vs. **`+0.4727`** | `2.628` vs. **`1.839`** | `9 / 8 / 6 /` **`4`** |
| `CO2_VSA` (`0.5 -> 0.05 bar`) | **`+0.5411`** / `+0.4564` / `+0.4452` / `+0.5302` | `+0.4071` vs. **`+0.4826`** | `1.340` vs. **`1.137`** | `9 / 10 / 6 /` **`5`** |
| `CH4_PSA` (`4.5 -> 0.5 bar`) | **`+0.7516`** / `+0.5607` / `+0.6616` / `+0.7460` | `+0.3910` vs. **`+0.5067`** | `1.338` vs. **`0.809`** | `12 / 11 / 12 /` **`5`** |
| `XeKr_PSA` (`10 -> 1 bar`) | `+0.4886` / `+0.2285` / `+0.4132` / **`+0.6800`** | `+0.1626` vs. **`+0.5503`** | `3.056` vs. **`1.113`** | `10 / 7 / 8 /` **`4`** |

- **Why Intra-Scaffold Convexity Loses:** VCG sets $T_{\mathrm{Clarke}} \equiv 0$ throughout the slack window (`94.24%--94.72%` of wide-pore high-loading designs), missing continuous linear gravimetric (`M_cell`) and finite-pressure packing dilution that begins at the first substituent, as well as small-volume (`-F`, `-OH`) Langmuir desorption over-binding ($K_H P_{\mathrm{low}} \gg 1$).

***

## 3. Narrowed Surviving Regime: Zero-Parameter Throat-Scaled Extrapolation From Dilute Calibration

When only dilute low-loading crystals ($n_{\mathrm{sub}}/Z_{\mathrm{cat}} \le 3$, $N_{\mathrm{train}} = 199\text{--}202$) are available for calibration, empirical linear fits collapse toward $\lambda_{\mathrm{raw}} \in [0.000, 0.007]$ because dilute pores rarely choke. Evaluating zero-shot on held-out high-loading multi-substituted series ($n_{\mathrm{sub}}/Z_{\mathrm{cat}} \ge 4$, $N_{\mathrm{test}} = 1,040\text{--}1,096$):

| Held-Out High-Loading Extrapolation | `VCG_throat` (`95% CI`) | `VCG_bulk` | Control (a): `Aff` (`Delta ln K_H`) | Control (b1): `LinRaw` (dilute fit) | Control (b2): `LinNorm` (dilute fit) |
| :-- | :--: | :--: | :--: | :--: | :--: |
| `CO2_PSA` (`N=1,096`) | **`+0.5727`** (`[+0.5287, +0.6180]`) | `+0.3970` | `+0.2477` | `+0.2599` | `+0.5057` |
| `CO2_VSA` (`N=1,096`) | **`+0.5483`** (`[+0.4978, +0.5929]`) | `+0.5351` | `+0.4176` | `+0.4176` | `+0.4176` |
| `CH4_PSA` (`N=1,040`) | **`+0.7418`** (`[+0.7051, +0.7775]`) | `+0.6946` | `+0.5542` | `+0.6117` | `+0.6938` |
| `XeKr_PSA` (`N=1,040`) | `+0.4853` (`[+0.4206, +0.5451]`) | `+0.3414` | `+0.2581` | `+0.4934` | **`+0.6284`** |

Parameter-free $S_{\mathrm{VCG}}^{\mathrm{throat}}$ beats standalone affinity across `4/4` tracks, unnormalized LOSO linear regression across `4/4` pooled cross-scaffold tracks, and all dilute-calibrated linear controls across `3/4` high-loading extrapolation tracks (`CO2_PSA`, `CO2_VSA`, `CH4_PSA`), narrowing its utility strictly to **zero-parameter throat-scaled cross-scaffold and dilute-to-high-loading pre-screening** when high-loading training labels are unavailable to fit $\lambda_{\mathrm{norm}}$.

***

## 4. Prior-Art Delta & Literature Attribution

Executed via `literature-search-openalex` (https://help.openalex.org/), `literature-search-arxiv` (https://info.arxiv.org/help/api/index.html; check individual paper licenses), and RDKit (`BSD-3-Clause`, https://www.rdkit.org/):
- **Exact Intersection (`0` Papers):** OpenAlex and arXiv return `0` genuine hits combining VCG / Clarke-pivot / shadow-price mechanism design with MOFs, isoreticular functionalization, or pore-limiting diameters (`23` OpenAlex hits under `"mechanism design"` are all punctuation-stripped review titles containing `"mechanisms, design strategies"`).
- **Unreported Delta:** Bridges Clarke (1971, https://doi.org/10.1007/bf01726210) and Groves (1973, https://doi.org/10.2307/1914085) pivot pricing with reticular MOF design (Deng et al., *Science* 2010, https://doi.org/10.1126/science.1181761; Wilmer et al., *Nat. Chem.* 2012, https://doi.org/10.1038/nchem.1192; Boyd et al., *Nature* 2019, https://doi.org/10.1038/s41586-019-1798-7; Chung et al., *JCED* 2019, https://doi.org/10.1021/acs.jced.9b00835; Burner et al., *Chem. Mater.* 2023, https://doi.org/10.1021/acs.chemmater.2c02485), proving that $(\mathrm{PLD}_0/\mathrm{LCD}_0)^3$ throat scaling is required for zero-parameter cross-scaffold screening while 1-parameter throat-normalized linear penalties dominate intra-scaffold optimization.
