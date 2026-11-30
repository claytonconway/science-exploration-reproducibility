# WS-08 Scout Notes: Graph Hodge Cycle-Cut Decomposition (`ker B`) for Multi-Assay Bioactivity & Formulation Cliffs

**Session Status:** `NARROWED`  
**Spark Evaluated:** `SPK-20261129-9C60` (`WS-08`, OpenAlex Hole `T10281+T10211`, score `6.593`)  
**Script & Data:** `sandbox/sbx_08_hodge_cycle_activity_cliffs/probe.py` -> `probe_results.json`  
**Datasets Curated (100% Real Public Experimental Data):**
1. **ChEMBL_37 (`chembl_37_multiassay_cache.tsv`, CC-BY-SA 3.0):** `48,796` quantitative (`standard_relation = "="`, non-null `pchembl_value`, null `data_validity_comment`) bioactivity rows (`42,929` after purging `5,867` flagged `potential_duplicate = 1` citation copies) across three human single-protein benchmark targets: `CHEMBL240` (`hERG`), `CHEMBL4822` (`BACE1`), and `CHEMBL203` (`EGFR`) in both `Ki` and `IC50` modalities.
2. **Multi-Protocol Battery Electrolytes (`WS-03`):** `electrolyte_ce_multi_protocol.csv` (Kim et al., *PNAS* 120, e2214357120, 2023, https://doi.org/10.1073/pnas.2214357120; Ma et al., *Nat. Commun.* 16, 8396, 2025, https://doi.org/10.1038/s41467-025-63303-7; Coulombic efficiency `LCE`) and `electrolyte_edb1_conductivity.csv` (Kumar et al., *Chem. Mater.* 37, 2720--2734, 2025, https://doi.org/10.1021/acs.chemmater.4c03196; `1,298` single-solvent ionic conductivity rows across `(salt, molarity, T)` strata).

***

## 1. Bipartite Graph Hodge Formulation, Exact Invariants & Dual-Solver Verification

Let $G_{\mathrm{bip}} = (V_M \sqcup V_A, E_{\mathrm{obs}})$ be the directed bipartite measurement graph connecting $N_M = \lvert V_M \rvert$ standardized parent molecules to $N_A = \lvert V_A \rvert$ distinct assays/protocols with signed vertex-edge incidence $B \in \{-1, 0, +1\}^{(N_M + N_A) \times \lvert E_{\mathrm{obs}} \rvert}$ ($B_{i,e} = +1$ on molecule $i \in V_M$, $B_{\alpha,e} = -1$ on protocol $\alpha \in V_A$). Under an additive offset model $y_{i,\alpha} = \theta_i + \beta_\alpha + \varepsilon_{i,\alpha}$, setting $\phi = (\theta, -\beta)^T$ maps all intrinsic potencies and arbitrary inter-laboratory shifts into the cut-space coboundary $\mathrm{im}(B^T)$, orthogonal to the cycle circulation space $\ker(B)$ of dimension $b_1 = \lvert E_{\mathrm{obs}} \rvert - \lvert V_M \rvert - \lvert V_A \rvert + c$:

$$
\mathbb{R}^{E_{\mathrm{obs}}} = \mathrm{im}(B^T) \oplus \ker(B), \qquad \lVert y \rVert_2^2 = \lVert P_{\mathrm{cut}} y \rVert_2^2 + \lVert P_{\mathrm{cycle}} y \rVert_2^2, \qquad \langle c_Q, y \rangle = (y_{j,\alpha} - y_{i,\alpha}) - (y_{j,\beta} - y_{i,\beta}) \quad \forall c_Q \in \ker(B)
$$

Because cut-vertices carry zero edge-cycle coupling, $\ker(B) = \bigoplus_{k} \ker(B_{\mathrm{blk},k})$ decouples identically across Tarjan vertex-biconnected blocks (with $(P_{\mathrm{cycle}} y)_e \equiv 0$ on every $b_1 = 0$ tree/bridge edge). We also verify the Hodge decomposition on the paired intra-assay Hussain--Rea MMP multigraph $G_{\mathrm{MMP}} = (V_M, E_{\mathrm{intra\text{-}MMP}})$ carrying edge differences $\Delta y_e = y_{v,\alpha} - y_{u,\alpha}$.

| Verification Gate (Across All `8` Real Cohorts) | Target / Literature Identity | Observed Maximum Residual / Value | Status |
| :-- | :-- | :-- | :--: |
| Jiang et al. (2011) cycle-space trace identity (`EGFR_Ki`) | $\mathrm{tr}(P_{\mathrm{cycle}}) = b_1 = \lvert E \rvert - \lvert V \rvert + c = 150$ | `150.0` (abs. error `0.0`) | PASS |
| Landrum & Riniker (2024) inter-assay `IC50` discrepancy | Empirical ChEMBL inter-assay MAE `0.55--0.75` | `0.7227` (`EGFR`), `0.6672` (`BACE1`) | PASS |
| Bipartite Pythagorean identity $\lVert y \rVert_2^2 = \lVert P_{\mathrm{cut}} y \rVert_2^2 + \lVert P_{\mathrm{cycle}} y \rVert_2^2$ | Relative residual $< 10^{-13}$ | $1.89 \times 10^{-16}$ | PASS |
| Intra-assay MMP graph $\lVert \Delta y \rVert_2^2 = \lVert P_{\mathrm{cut}} \Delta y \rVert_2^2 + \lVert P_{\mathrm{cycle}} \Delta y \rVert_2^2$ | Relative residual $< 10^{-13}$ | $2.62 \times 10^{-16}$ | PASS |
| Cut-cycle orthogonality & cycle divergence $\lVert B P_{\mathrm{cycle}} y \rVert_\infty$ | $< 10^{-13}$ | $2.17 \times 10^{-18}$, $3.61 \times 10^{-15}$ | PASS |
| Arbitrary synthetic lab offset ($\delta_\alpha \in [-20, +20]$) leakage into `ker B` | $\lVert \Delta P_{\mathrm{cycle}} y \rVert_\infty < 10^{-14}$ & 4-cycle $< 10^{-14}$ | $9.88 \times 10^{-15}$, $7.11 \times 10^{-15}$ | PASS |
| Dense thin-SVD vs. Tarjan cycle-basis Cholesky vs. sparse `lsqr`/Laplacian | Dual-solver max discrepancy $< 10^{-10}$ | $1.82 \times 10^{-13}$ (`SVD`), $1.46 \times 10^{-11}$ (`Lap`) | PASS |

***

## 2. Primary Kill-Test Part (a): Bipartite Star-Forest Sparsity Kills `>= 2x` Cross-Assay MMP Expansion

Evaluating exact sparse-Boolean topology across all `138,220,400` cross-assay ChEMBL molecular pairs (`11,586` in electrolytes) and single-cut Hussain--Rea MMPs (`core_HA >= max(3, R_HA)`, `R_HA <= 10`, including symmetry-unique `[H][*:1]` sites; cross-scaffold defined via exact leaf-peeled Bemis--Murcko frameworks and `WS-03` ethereal chelate classes for acyclic solvents) falsifies broad corpus expansion:

| Cohort | $\lvert V_M \rvert$ / $\lvert V_A \rvert$ | $b_1$ (`inter-doc`) | Cross-Assay Pairs: `Assay 2-Core` / `Tree (b1=0)` / `Disconn` | Intra-Assay xScaf MMPs | Unfiltered Cycle xScaf Gain | Curl-Verified xScaf Gain |
| :-- | :--: | :--: | :--: | :--: | :--: | :--: |
| `hERG_Ki` | `1,485 / 159` | `8 (8)` | `0.11% / 0.22% / 99.67%` | `3,571` | `1.0000x` | **`1.0000x` (`+0`)** |
| `BACE1_Ki` | `2,217 / 112` | `27 (6)` | `0.04% / 0.66% / 99.31%` | `8,983` | `1.0004x` | **`1.0004x` (`+4`)** |
| `EGFR_Ki` | `429 / 78` | `150 (58)` | `0.65% / 0.99% / 98.36%` | `517` | `1.0600x` | **`1.0561x` (`+29`)** |
| `hERG_IC50` | `9,586 / 1,804` | `290 (184)` | `0.21% / 0.44% / 99.35%` | `13,073` | `1.0054x` | **`1.0028x` (`+37`)** |
| `BACE1_IC50` | `8,087 / 651` | `1,951 (847)` | `0.81% / 3.08% / 96.11%` | `24,946` | `1.1540x` | **`1.1414x` (`+3,527`)** |
| `EGFR_IC50` | `10,689 / 1,845` | `5,044 (2,846)` | `4.80% / 16.46% / 78.74%` | `24,828` | `1.1019x` | **`1.0309x` (`+766`)** |
| `Electrolyte_LCE` | `75 / 45` | `7 (5)` | `14.93% / 11.44% / 73.63%` | `94` | `1.1383x` | **`1.1383x` (`+13`)** |
| `Electrolyte_Cond` | `152 / 803` | `247 (0)` | `33.86% / 10.47% / 55.67%` | `28` | `1.3571x` | **`1.3571x` (`+10`)** |

1. **Star-Forest Attrition (`95.20%--99.96%` Outside Cyclic Blocks):** Pooled across all `138.2M` cross-assay ChEMBL pairs, only **`2.23%`** sit on biconnected assays (`0.00%--1.43%` molecule-biconnected); `78.74%--99.67%` lie in completely disconnected private-series components and `0.22%--16.46%` sit on singly-connected `b_1 = 0` star/tree bridges where $(P_{\mathrm{cycle}} y)_e \equiv 0$ cannot audit single-control errors.
2. **Congeneric Synthesis Locality (`+5.75%` Pooled Gain vs. `>= 2.0x` Target):** Because medicinal chemistry teams synthesize single-cut SAR analogues inside one primary assay (`70.38%--96.84%` of ChEMBL MMPs are already intra-assay), curl-verified Hodge cycle-bridging adds only `+4,363` cross-scaffold MMPs onto `75,918` intra-assay cross-scaffold MMPs (**`1.0575x` = `+5.75% < 10%`**; max `1.3571x` across all `8` cohorts).

***

## 3. Primary Kill-Test Part (b): Blind `P_cut` Fails (`76.72%`), Joint `P_cycle`-Gated `P_cut` Survives (`90.89%`)

On real Leave-Pair-Out (`LPO`) multi-assay quartets (holding out $(u, v)$ on verified intra-assay non-cliffs $\lvert \Delta y_{\mathrm{true}} \rvert < 0.50$ and predicting across distinct assays via remaining shared compounds):

| Cohort (`LPO` Real Benchmark) | Unfiltered `P_cut` MAE (`Raw -> Hodge`) | Unfiltered False-Cliff Strip | Curl-Gated `P_cut` MAE (`Raw -> Hodge`) | Curl-Gated False-Cliff Strip |
| :-- | :--: | :--: | :--: | :--: |
| `hERG_IC50` | `1.315 -> 0.548` | `79.65%` (`226 -> 46`) | `2.269 -> 0.261` | **`98.79%`** (`165 -> 2`) |
| `BACE1_IC50` | `0.735 -> 0.378` | `76.43%` (`1,332 -> 314`) | `0.667 -> 0.265` | **`91.98%`** (`860 -> 69`) |
| `EGFR_Ki` | `1.334 -> 0.452` | `79.37%` (`252 -> 52`) | `1.468 -> 0.320` | **`90.74%`** (`108 -> 10`) |
| `EGFR_IC50` | `0.864 -> 0.444` | `76.61%` (`6,429 -> 1,504`) | `0.723 -> 0.299` | **`90.40%`** (`3,730 -> 358`) |
| **Pooled ChEMBL (`5` cohorts)** | `n/a` | **`76.72% < 90%` (FAIL)** | `n/a` | **`90.89% >= 90%` (PASS)** |

- **Why Blind `P_cut` Fails (`76.72%` ChEMBL, `50.00%` `Electrolyte_Cond`):** Multi-assay overlaps preferentially connect **non-additive secondary counterscreens** that invert compound rank.
- **Metadata-Free Mechanism & Curation Defect Detection ($\lvert \mathrm{curl} \rvert > 3\sigma_{\mathrm{quad}}$):**
  1. **Unannotated ChEMBL Ontology Collision (`hERG_IC50`, `curl = 3.65`, $z = 15.21$):** `CHEMBL3096731` (whole-cell patch clamp) and `CHEMBL3096732` (`[3H]-astemizole` membrane displacement) carry identical `assay_type = B` and `BAO_0000219` tags, yet invert potency by `3.65` log units.
  2. **Unannotated Multi-Kinase Patent Column Collision (`EGFR_IC50`, `curl = 7.14`, $z = 11.35$):** `CHEMBL5736751` vs. `CHEMBL5736755` (`src_id = 37` patent table with `WT`, `Exon20NPG`, `L858R/T790M/C797S`, and `Her2` columns all mapped onto wild-type `CHEMBL203` with empty `variant_mutation`).
  3. **True Biological & Solvation Switches:** `EGFR_Ki` `L858R` vs. `L858R,T790M` (`CHEMBL3606412` vs. `CHEMBL3606413`, `curl = 3.39`), `BACE1_IC50` biochemical FRET vs. cellular secretion (`CHEMBL4183113` vs. `CHEMBL4183116`, `curl = 4.43`), `Electrolyte_Cond` `LiPF6` vs. `LiBF4` (`curl = 2.51`, `2.55x` median curl contrast over pure Arrhenius `T`-shifts `0.3022` vs. `0.1186`), plus `17` unflagged BindingDB verbatim `0.00`-diff continuation-patent assay duplicates.

***

## 4. Prior-Art Delta & Literature Attribution

Searches executed via `literature-search-openalex` (https://help.openalex.org/), `literature-search-arxiv` (https://info.arxiv.org/help/api/index.html; verify individual paper licenses), and `chembl-database` (CC-BY-SA 3.0, https://www.ebi.ac.uk/chembl/):
- **Exact Intersection:** OpenAlex returns `1` hit, Polomoshnov (2026, https://doi.org/10.26434/chemrxiv.15007931/v3), proving per-ligand experimental error is invisible to computational RBFE cycle closure; `arXiv` returns `0` hits.
- **Unreported Delta vs. Prior Art:** Unlike engineered 2-connected computational FEP perturbation networks (Wang et al., *JACS* 2015, https://doi.org/10.1021/ja512751q) or abstract pairwise HodgeRank (Jiang et al., *Math. Program.* 2011, https://doi.org/10.1007/s10107-010-0419-x), observational multi-assay ChEMBL and electrolyte graphs are star forests that limit valid cross-scaffold MMP expansion to `+5.75%`, narrowing bipartite Hodge decomposition to a zero-parameter `P_cycle`-gated curation and ontology-collision filter extending Landrum & Riniker (*JCIM* 2024, https://doi.org/10.1021/acs.jcim.4c00049).
