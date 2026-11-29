# Wave 1 Scout Notes (`WS-03`): Protocol-Stratified MMPA & Property-Cliff Mining in Battery Electrolytes

**Verdict:** `NARROWED`  
**Datasets Curated (100% Real Peer-Reviewed Experimental Data):**
1. **Kim et al., *PNAS* 120, e2214357120 (2023)** ([10.1073/pnas.2214357120](https://doi.org/10.1073/pnas.2214357120)), SMILES-curated in **Kumar et al., *Chem. Mater.* 37, 2720--2734 (2025)** ([10.1021/acs.chemmater.4c03196](https://doi.org/10.1021/acs.chemmater.4c03196)): `raw_kim2023_edb2_ce.csv` (`142` `Li||Cu` formulations, `53` unique canonical solvents, `46` single-solvent rows across `31` unique single solvents; target $\mathrm{LCE} = -\log_{10}(1 - \mathrm{CE})$).
2. **Ma, Kumar, Wang & Amanchukwu, *Nat. Commun.* 16, 8396 (2025)** ([10.1038/s41467-025-63303-7](https://doi.org/10.1038/s41467-025-63303-7), MIT License): `raw_ma2025_al_anode_free.csv` and `raw_ma2025_inhouse_replicates.csv` (`208` raw single-solvent anode-free LMB rows; `132` verified physical coin-cell rows after purging `76` virtual-search-space `LiPF6`/`LiDFOB` blocking copies in Batches 1--6; `97` unique canonical single solvents; `92` in the strict `1.0 M LiFSI`, `Cu||LiFePO4 150 mAh/g`, `50 uL`, `20 C` stratum, of which `45` are soluble cycling-competent with $C_{\mathrm{norm},20} > 0.02$).
- **Combined Curated Corpus (`curated_electrolyte_corpus.csv`):** `141` unique canonical-tautomer solvent molecules (`123` unique single-solvent molecules).

***

## 1. Baseline Recovery & Cheminformatics Hygiene Invariants

- **Published Replicate Benchmarks Recovered:**
  - `2.0 M LiFSI` in `DME` (`COCCOC`, `Cu||LFP`, $n = 3$): computed relative SD `5.55%` vs. Ma et al. reported `5.6%`.
  - `1.0 M LiFSI` in `F5-DEE` (`COCCOCC(F)(F)C(F)(F)F`, `Cu||LFP`, $n = 4$): computed relative SD `8.17%` vs. Ma et al. reported `8.2%` (error `0.034` percentage points).
  - Kim et al. (2023) $\ln(1 - \mathrm{CE})$ identity across all `142` rows: max residual `4.93e-10`.
  - Working-cell empirical RMS replicate SD in `1.0 M LiFSI` `Cu||LFP`: $\sigma_{\mathrm{rep}}(C_{\mathrm{norm},20}) = 0.0624$ and $\sigma_{\mathrm{rep}}(\mathrm{LCE}_{20}) = 0.1074$, where $\mathrm{LCE}_{20} = -\log_{10}(1 - C_{\mathrm{norm},20}^{1/20})$.
- **Exact Invariants Verified (`probe_results.json`):**
  - `0` invalid-valence molecules retained; `0` charged solvent molecules retained; `0` canonical-tautomer leakage across CV folds; `0` protocol-confounded MMPs in strict mode.
  - Merged `2` non-canonical `LiFSI` SMILES strings in raw `Ma 2025` (`[Li+].[N-](S(=O)(=O)F)S(=O)(=O)F` and `O=S(=O)(F)[N-]S(=O)(=O)F.[Li+]`) and purged `76` virtual-space `LiPF6`/`LiDFOB` label-copy rows.

***

## 2. Dual-Method Cross-Check & QSAR Cliff Blind-Spot Audit

1. **Exact Graph-Stitching Reconstruction (`solver_cross_check`):** Every single-cut Hussain--Rea MMP (`rdMMPA.FragmentMol` + explicit `[H][*:1]` attachment sites; core heavy atoms $\ge 3$ and $\ge R$ heavy atoms, $R \le 10$ heavy atoms) was independently reconstructed by `Chem.RWMol` dummy-atom stitching (`Core[*:1] + R[*:1] -> parent`). Across all `340` strict MMPs (`7` Kim 2023 + `333` Ma 2025), reconstruction discrepancy is `0.0` (`0` topological mismatches, `0` heavy-atom conservation errors).
2. **Out-of-Fold QSAR Cliff Blind-Spot (`N = 92` strict `1.0 M LiFSI` `Cu||LFP` solvents, `1024`-bit ECFP4 + `13` RDKit 2D descriptors, strict in-fold `StandardScaler`):**

| Split Protocol (`5`-Fold `GroupKFold`) | Model | OOF $R^2$ | $\mathrm{RMSE}_{\mathrm{cliff}}$ | $\mathrm{RMSE}_{\mathrm{noncliff}}$ | Cliff / Non-Cliff Ratio | Pairwise Cliff $\Delta y$ MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Bemis--Murcko Scaffold** | `RidgeCV` | `+0.133` | `0.362` | `0.194` | **`1.86x`** | `0.690` |
| **Bemis--Murcko Scaffold** | `RandomForest` | `+0.116` | `0.373` | `0.187` | **`1.99x`** | `0.696` |
| **Bemis--Murcko Scaffold** | `HistGradientBoosting` | `+0.259` | `0.311` | `0.203` | **`1.53x`** | `0.606` |
| **Butina Cluster (`cutoff = 0.4`)** | `RidgeCV` | `+0.151` | `0.340` | `0.211` | **`1.61x`** | `0.664` |
| **Butina Cluster (`cutoff = 0.4`)** | `RandomForest` | `-0.035` | `0.370` | `0.237` | **`1.56x`** | `0.671` |
| **Butina Cluster (`cutoff = 0.4`)** | `HistGradientBoosting` | `+0.085` | `0.325` | `0.243` | **`1.34x`** | `0.627` |

- Against the `200`-permutation Y-scrambled null (`mean OOF R^2 = -0.0415`), the recurring `-OCH2CH2O- -> -O(CH2)3O-` chelate ring-expansion rule (`COC[*:1]>>CO[*:1]`, $n = 5$ distinct cores, `100%` directional consistency) achieves `mean |Delta Cnorm20| = 0.2491` vs. `0.1396` null (`1.79x` contrast).

***

## 3. Two-Pronged Adversarial Kill-Test & Chemical Mechanism

1. **Attack 1 (Formulation-Confounder Wall Kills Multi-Paper Compilations):**
   - In `Kim 2023` (`Li||Cu`), unstratified single-solvent MMPA yields apparent cliffs up to $\lvert\Delta\mathrm{LCE}\rvert = 1.197$ (`CC1COC(=O)O1` PC `0.750` vs. `O=C1OCC(F)O1` FEC `1.947`). Under strict `(salt, molarity, protocol, J)` stratification, **`100%` of cliffs $\ge 0.25$ LCE vanish** (PC was tested in `1.0 M LiClO4` at `2.0 mA/cm^2`, FEC in `7.0 M LiFSI` at `0.25 mA/cm^2`), collapsing $\max \lvert\Delta\mathrm{LCE}\rvert$ to `0.158` (`0` cliffs $\ge 0.50$).
   - Conversely, within the strictly locked `1.0 M LiFSI` `Cu||LFP` single-solvent cohort (`Ma 2025`), even after restricting strictly to **`45` soluble cycling-competent solvents (`196` MMPs)** to exclude salt-insolubility zeros, **`48` MMPs exceed $\lvert\Delta\mathrm{LCE}_{20}\rvert \ge 0.50$ (`3.2x` Li-loss shift) and `19` exceed `0.70`** (max `1.123` $\mathrm{LCE}_{20}$ / `0.748` $C_{\mathrm{norm},20}$, exceeding replicate SD by `7x--12x`).
2. **Attack 2 (Single-Descriptor & Fluorination Triviality Fails to Kill Strict Cliffs):**
   - Across the `196` soluble strict MMPs (`333` all strict MMPs), linear regression of $\Delta y$ against single descriptors yields $R^2(\Delta\text{wt\% F}) = 0.0410$ (`0.0193`), $R^2(\Delta\mathrm{cLogP}) = 0.0001$ (`0.0033`), $R^2(\Delta\mathrm{MW}) = 0.0002$ (`0.0099`), and $R^2(\Delta\mathrm{TPSA}) = 0.0406$ (`0.0024`), **`> 20x` below the `0.85` triviality kill threshold** (`4` descriptors combined: `0.2155` soluble / `0.0337` all; adding chelate + 3D `ETKDGv3`/MMFF94s oxygen features raises all-MMP $R^2$ `10x` from `0.0337` to `0.3386`).
   - **Representative Non-Trivial Soluble `1.0 M LiFSI` Cliffs (`SALI` & 3D `ETKDGv3`/MMFF94s `d_min(O..O)`):**

| Solvent 1 (`SMILES`) | Solvent 2 (`SMILES`) | Transformation | `wt% F` (`1 -> 2`) | $C_{\mathrm{norm},20}$ (`1 -> 2`) | $\Delta\mathrm{LCE}_{20}$ | `SALI` | Mechanism & 3D $d_{\min}(\mathrm{O}\cdots\mathrm{O})$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `COCCOCCOC` (diglyme) | `CCOCCOCCOC` (Et-diglyme) | `[H][*:1]>>C[*:1]` | `0% -> 0%` | `0.112 -> 0.667` | **`+0.713`** | `2.58` | Terminal `Me->Et` breaks tridentate SSIP crown trapping |
| `CCCCOCCOC` | `CCCCOCCCOC` | `CO[*:1]>>COC[*:1]` | `0% -> 0%` | `0.285 -> 0.777` | **`+0.685`** | `3.11` | `5->6` ring chelate (`2.94 A -> 3.71 A`) weakens $\text{Li}^+$ grip |
| `COCCOCC(C)C` (`C7H16O2`) | `CCOCCCCOC` (`C7H16O2`) | Regioisomer (`Delta MW=0`) | `0% -> 0%` | `0.198 -> 0.772` | **`+0.782`** | `1.13` | `C2` (`2.94 A`) vs. `C4` (`4.33 A`) diether spacer isomer |
| `COCCCCOCC(F)(F)F` | `COCCOCOCC(F)(F)F` | `COCCC[*:1]>>COCCO[*:1]` | `30.6% -> 30.3%` | `0.726 -> 0.040` | **`-0.973`** | `2.25` | Iso-fluorinated (`F=3`) `CH2->O` acetal (`2.31 A`) cleavage |
| `COCCOCC(C)C` | `COCCOCC(F)F` | `CC(C)[*:1]>>FC(F)[*:1]` | `0% -> 27.1%` | `0.198 -> 0.771` | **`+0.779`** | `1.86` | Inductive $-\mathrm{CF}_2\mathrm{H}$ lowers ethereal O basicity |

***

## 4. Prior-Art Delta (`OpenAlex` / `EuropePMC` / `arXiv`)

- **Literature Queries:** `0` battery-electrolyte papers in OpenAlex (`C2 = 0`, `C2b = 0`), EuropePMC (`3` MMPA + `11` cliff hits are all medchem/toxicology), and arXiv (`0` MMPA, `0` cliff hits). Closest works are Kim et al. (*PNAS* 2023), Ma et al. (*Nat. Commun.* 2025), and Kumar et al. (*Chem. Mater.* 2025; *Mol. Syst. Des. Eng.* 2026).
- **Unreported Delta:** Quantifies why multi-paper electrolyte compilations fail MMPA (`100%` salt/molarity confounding), cleans active-learning proxy-row artifacts, and establishes `48` genuine soluble single-substituent cliffs (`22` zero-fluorine) governed by 3D $\text{Li}^+$ chelate ring geometry rather than global `wt% F`.
