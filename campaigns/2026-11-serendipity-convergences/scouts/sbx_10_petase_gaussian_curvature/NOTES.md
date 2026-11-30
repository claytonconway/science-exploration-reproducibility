# WS-10 Scout Notes: Gaussian-Curvature Sign-Parity & Foppl--von Karman Isometric Barriers in Sequence-Twilight Plastic Hydrolases

**Session Status:** `KILLED`  
**Spark Evaluated:** `SPK-20261129-8925` (`WS-10`, OpenAlex Hole `T10753+T10044`, score `5.249`)  
**Execution Script:** `sandbox/sbx_10_petase_gaussian_curvature/probe.py` (`17.66 s`, `.venv/bin/python -B`)  
**Canonical Output:** `sandbox/sbx_10_petase_gaussian_curvature/probe_results.json`  
**Scope:** Strictly in-silico 3D surface differential geometry on `42` non-redundant crystal `Ser-His-Asp` hydrolases (`23` experimentally verified active polyester/PET depolymerases across `7` clades vs. `19` `< 25%` sequence-twilight `Ser-His-Asp` non-PETases conserving the 6-atom triad `<= 0.521 A`), `2,485` Foldseek alignments of `PDB: 6EQE` (`pdb100`, `afdb-swissprot`, `cath50`), `4` AlphaFold models (`AF:A0A0K8P6T7` + `3` `< 25%` Swiss-Prot hits), `PDB: 5XH3` (`IsPETase` + benign `HEMT` complex), and bistable lipase lid pair `PDB: 4TGL` (closed) vs. `PDB: 5TGL` (open).

***

## 1. Crystallographic Baseline, SE(3) Invariants & Dual-Solver Verification

Around catalytic nucleophile `Ser OG` within patch radius $R \in \{8, 10, 12\}\text{ \AA}$, we construct an SE(3)-covariant right-handed orthonormal cleft frame $(\mathbf{e}_1, \mathbf{e}_2, \mathbf{n}_{\mathrm{surf}})$ and cross-check two independent differential-geometric solvers:

1. **Solver A (`Weingarten` Shape Operator $\mathcal{S} = \mathrm{I}^{-1}\mathrm{II}$):** Weighted Monge quadric height fit $h(u,v) = c_0 + h_u u + h_v v + \frac{1}{2} h_{uu} u^2 + h_{uv} u v + \frac{1}{2} h_{vv} v^2$ yielding principal curvatures $(\kappa_1, \kappa_2)$, mean curvature $H = (\kappa_1 + \kappa_2)/2$, Gaussian curvature $K = \kappa_1 \kappa_2$, and Foppl--von Karman ratio $\alpha_{\mathrm{FvK}} = W^4 \lvert K \rvert / h^2$ ($W = 2R$), verified in `SciPy` `float64` against `55`-digit `mpmath` LU normal equations.
2. **Solver B (Discrete Angle-Deficit Gauss--Bonnet):** Intrinsic 3D mesh operator $K_{\mathrm{GB}}(v_0) = (2\pi - \sum_{f=1}^6 \theta_f) / A_{\mathrm{Voronoi}}(v_0)$ (Meyer et al. 2003 mixed Voronoi area on a symmetric valence-`6` tangent-plane hexagonal 1-ring, eliminating the non-umbilic $(\kappa_1 - \kappa_2)^2$ defect per Borrelli, Cazals & Morvan 2003).

| Verification Gate (`42` Crystal Enzymes, `1,050` SE(3) Trials) | Target / Theoretical Bound | Observed Value / Residual | Status |
| :-- | :-- | :-- | :--: |
| `PDB: 6EQE` (`0.92 A`) `Ser160.OG - His237.NE2` H-bond | `2.94 A` (`His237.ND1 - Asp206.OD = 2.66 A`) | `2.9444 A` (abs. err. `0.0044 A`) | PASS |
| `AF:A0A0K8P6T7` (`pLDDT = 94.19`) & `PDB: 5XH3` (`1.30 A`) vs. `6EQE` | Core/triad RMSD `< 0.25 A` | `0.1541 A` triad, `0.1415 A` `CA` | PASS |
| Canonical `R0 = 10 A` sphere, cylinder & saddle $K_{\mathrm{GB}}$ order | Quadratic $O(h^2)$ (`order = 2.00`) | `2.0031`, `2.0044`, `1.9973` | PASS |
| Proper SE(3) rotation + translation invariance of $(\kappa_1, \kappa_2, H, K)$ | `< 1e-13` across `1,050` random motions | $\max \lvert \Delta K_{\mathrm{W}} \rvert = 3.60 \times 10^{-16}\text{ \AA}^{-2}$ | PASS |
| Proper SE(3) invariance of 3D discrete $K_{\mathrm{GB}}$ & intrinsic `SASA` | `< 1e-13` across `1,050` random motions | $\max \lvert \Delta K_{\mathrm{GB}} \rvert = 7.05 \times 10^{-14}\text{ \AA}^{-2}$, `0.0` | PASS |
| `SciPy` `float64` vs. `55`-digit `mpmath` Weingarten $K$ | Machine precision `< 1e-14` | $2.78 \times 10^{-17}\text{ \AA}^{-2}$ | PASS |
| Solver A (`Weingarten`) vs. Solver B (`Gauss--Bonnet`) $\operatorname{sgn}(K)$ | `100%` sign parity match (`42 / 42`) | `42 / 42` ($\max \lvert \Delta K \rvert = 9.49 \times 10^{-6}\text{ \AA}^{-2}$) | PASS |

***

## 2. Adversarial Kill-Test Arm (a): Scale & `0.4 A` Coordinate-Jitter Sign Instability

- **Patch-Scale Sign Flip (`47.6%` Instability):** Sweeping patch radius across $R \in \{8\text{ \AA}, 10\text{ \AA}, 12\text{ \AA}\}$ flips determinant sign $\operatorname{sgn}(K)$ in **`20 / 42` (`47.62%`)** of crystal structures (`7NEI` `PHL7`, `8SPK`, `1CEX`, `4OYY`, `8B4U`, `7QJM`, `6QZ3`, `7V8U`, `5CML`, `6KMO`, `2WTM`, `6EIC`, `5XKS`, `4AO6`, `1PFQ`, `1M33`, `1EVQ`, `1JJI`, `4TGL`).
- **Thermal / AlphaFold `0.4 A` Coordinate Jitter (`22.0%` Mean Flip Rate):** Across `100` Monte Carlo `0.4 A` Gaussian coordinate perturbations per structure at $R = 10\text{ \AA}$, $\operatorname{sgn}(K)$ flips with mean probability **`0.220` (`17 / 42` enzymes exceed `20%` flip rate; up to `0.55` in `1CEX` and `0.82` in `1EVQ`)** because second derivatives $\partial_{ij} h \sim 2\Delta z / R^2$ amplify sub-angstrom shifts across the $\kappa_2 \approx 0$ parabolic groove boundary. Even `IsPETase` shifts nearly `2x` in magnitude between crystal `6EQE` (`K = -0.005098 A^-2`) and `AF:A0A0K8P6T7` (`K = -0.009681 A^-2`).

***

## 3. Adversarial Kill-Test Arm (b): Confounder Collapse & Sequence-Twilight Failure

Foldseek 3D alignment of `PDB: 6EQE` returns `2,485` hits (`899` `pdb100`, `785` `afdb-swissprot`, `801` `cath50`), including `1,847` high-confidence (`Prob >= 0.99`) `< 25%` sequence-twilight homologs. Benchmarking all `42` crystal structures (`23` active vs. `19` `< 25%` twilight inactive, all with 6-atom triad `RMSD <= 0.521 A`) alongside the target sequence-twilight subset (`n = 25`: `6` divergent/twilight active polyesterases vs. `19` `< 25%` twilight non-PETases) falsifies predictive lift:

| Cohort & Model Comparison | `K < 0` (`Active` vs. `Inactive`, Fisher $p$) | Univariate `ROC-AUC` (`TM` / `SASA_3.0A` / `-H` / `-K` / `-alpha_FvK`) | Controls `[TM+SASA+H]` `LOOCV AUC` | `+ Continuous K` (`LRT p`, `LOOCV Lift`) | Fold-Blind `[SASA+H] + K` (`LRT p`) |
| :-- | :--: | :--: | :--: | :--: | :--: |
| **All `42` Crystal Enzymes** (`23` pos, `19` neg) | `18/23` vs. `10/19` (`p = 0.1067`) | `0.8661` / `0.7815` / `0.6522` / `0.7666` / `0.3318` | `0.8192` | `p = 0.8615`, `-0.0183` (`0.8009`) | `p = 0.9964` (`-0.0297`) |
| **Sequence-Twilight `25`** (`6` pos, `19` neg) | `3/6` vs. `10/19` (`p = 1.0000`) | `0.4868` / `0.6491` / `0.4561` / `0.5526` / `0.4298` | `0.1579` | `p = 0.5950`, `-0.0088` (`0.1491`) | `p = 0.6247` (`+0.0088`) |

| Representative Structure | Role / Clade (`Seq ID`, `TM-Score`) | Triad `RMSD` (A) | $\kappa_1, \kappa_2$ ($\text{\AA}^{-1}$) | $K_{10\text{\AA}}$ ($\text{\AA}^{-2}$) | Scale `8/10/12` | `0.4 A` Flip | $h/W$ ($\alpha_{\mathrm{FvK}}$) | `SASA` `1.4 / 3.0 A` ($\text{\AA}^2$) |
| :-- | :-- | :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| `PDB:6EQE` (`IsPETase`) | Active Type IIb (`100%`, `1.000`) | `0.000` | `+0.069, -0.074` | `-0.005098` | Stable | `0.01` | `0.503` (`8.05`) | `284.0 / 180.3` |
| `PDB:4EB0` (`LCC`) | Active Type I (`48.2%`, `0.926`) | `0.130` | `+0.048, -0.073` | `-0.003479` | Stable | `0.00` | `0.499` (`5.59`) | `194.7 / 78.8` |
| `PDB:7NEI` (`PHL7`) | Active Type I (`47.1%`, `0.935`) | `0.105` | `+0.054, -0.025` | `-0.001329` | **Flips** | `0.09` | `0.519` (`1.97`) | `193.2 / 52.5` |
| `PDB:1CEX` (*F. solani*) | Active fungal twilight (`<25%`, `0.598`) | `0.357` | `+0.086, +0.003` | `+0.000223` | **Flips** | `0.55` | `0.594` (`0.25`) | `204.0 / 49.0` |
| `PDB:8B4U` (`PET46`) | Active archaeal lid (`17.2%`, `0.735`) | `0.112` | `+0.112, -0.014` | `-0.001615` | **Flips** | `0.25` | `0.525` (`2.34`) | `211.7 / 73.5` |
| `PDB:7QJM` (`202`) | Active hinged-lid (`16.0%`, `0.730`) | `0.309` | `+0.127, +0.089` | `+0.011249` | **Flips** | `0.16` | `0.538` (`15.53`) | `123.9 / 0.0` |
| `PDB:6QZ3` (`MHETase`) | Inactive on bulk PET (`<20%`, `0.730`) | `0.294` | `+0.084, -0.074` | `-0.006236` | **Flips** | `0.38` | `0.469` (`11.33`) | `315.6 / 124.3` |
| `PDB:3M81` (`TM0077`) | Inactive CE7 hexamer (`16.8%`, `0.685`) | `0.248` | `+0.112, -0.037` | `-0.004167` | Stable | `0.07` | `0.393` (`10.80`) | `204.7 / 91.0` |
| `PDB:7V8U` (`PsEst3`) | Inactive cap esterase (`15.3%`, `0.713`) | `0.305` | `+0.198, +0.030` | `+0.005922` | **Flips** | `0.41` | `0.530` (`8.44`) | `296.3 / 49.0` |
| `PDB:4TGL` / `5TGL` | Closed vs. open *R. miehei* lipase | `0.332` | `+0.173, +0.052` | `+0.0091 / +0.0059` | **Flips** | `0.05` | `0.497` (`14.68`) | `237.1 / 56.0` |

1. **Why Uncontrolled `-K` Was a Homology Mirage:** Across all `42` enzymes, uncontrolled `-K` (`AUC = 0.7666`, $p = 0.0034$) trails both global `TM-score` (`AUC = 0.8661`) and a zero-derivative `3.0 A` bulky-oligomer `SASA` probe (`AUC = 0.7815`, vs. `0.5915` for `1.4 A` water `SASA`). Holding `[TM-score + SASA_1.4A + SASA_3.0A + H]` fixed eliminates `K` completely (`LRT p = 0.8615`, binary `sgn(K) < 0` `p = 0.4183`, $\ln(1 + \alpha_{\mathrm{FvK}})$ `p = 0.5347`; fold-blind openness `LRT p = 0.9964`).
2. **Three Physical Violations of Foppl--von Karman Thin-Shell Theory in Enzymes:** (i) Globular $\alpha/\beta$-hydrolase backing walls have median $h/W = 0.520 = O(1)$ (violating $h/W \ll 1$); (ii) sequence-twilight active PETases `PDB: 7QJM` (`K = +0.0112 A^-2 > 0`) and `PDB: 8B4U` (`K_12A = +0.0012 A^-2 > 0`) use 1D backbone-hinged lid flaps that vent 2D isometric stretching, while *R. miehei* lipase retains `K > 0` in both closed (`4TGL`, `+0.0091`) and open (`5TGL`, `+0.0059`) states; and (iii) `10 / 19` (`52.6%`) inactive `< 25%` twilight esterases (`6QZ3`, `3M81`, `5HC3`, plus `AF:D5EXI2` among Swiss-Prot `< 25%` hits) display local saddles (`K < 0`) yet remain blocked by distal lids or multimeric cages.

***

## 4. Prior-Art Delta, Database Attributions & Verdict (`KILLED`)

- **Literature & Database Provenance:** Executed via `pdb-database` (RCSB PDB GraphQL & mmCIF downloads, https://www.rcsb.org/pages/usage-policy), `foldseek-structural-search` (https://search.foldseek.com/search), `alphafold-database-fetch-and-analyze` (`pLDDT = 93.25--98.12`, rigid single-domain `AF:A0A0K8P6T7`, https://alphafold.ebi.ac.uk/), `uniprot-database` (https://www.uniprot.org/help/license), `literature-search-openalex` (https://help.openalex.org/), `literature-search-europepmc` (https://europepmc.org/), and `literature-search-arxiv` (https://info.arxiv.org/help/api/index.html; verify individual paper licenses).
- **Prior-Art Delta (`0` Prior PETase/Cutinase Gaussian-Curvature Studies):** OpenAlex (`81` kirigami PET-film mechanics hits, `0` enzyme hits), EuropePMC (`0` PETase/cutinase hits among `26` pocket-geometry records), and arXiv (`0` hits) confirm `0` prior applications of active-site Gaussian curvature or Foppl--von Karman shell locking to plastic hydrolases, extending classical surface descriptors (Connolly 1986, https://doi.org/10.1002/bip.360250705; Kinoshita & Nakamura 2003, https://doi.org/10.1110/ps.0368703; Molecules 2026, https://doi.org/10.3390/molecules31111899) and PETase diversity benchmarks (Austin et al. 2018, https://doi.org/10.1073/pnas.1718804115; Erickson et al. 2022, https://doi.org/10.1038/s41467-022-35237-x; Perez-Garcia et al. 2023, https://doi.org/10.1038/s42004-023-00998-z).
- **Verdict (`KILLED`):** Do **not** graduate `WS-10`; archive as a clean negative result falsifying thin-shell *Theorema Egregium* active-site pre-scoring in globular sequence-twilight hydrolases.
