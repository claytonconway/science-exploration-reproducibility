# WS-11 Scout Notes: 3D Metalloenzyme Secondary-Sphere Pocket Homology via Foldseek x Bio-Inspired CO2 Reduction Catalysis

**Session Status:** `NARROWED`  
**Triadic Candidate Evaluated:** Campaign 3 Rank `#1` (`T10044+T11784`, Triadic Score `17.958` vs. flat baseline `6.701`; `c_AB = 2` direct 2020--2026 OpenAlex works; bridged via `T11747` Metal-Catalyzed Oxygenation & `T11626` Metalloenzymes; seeded spark `SPK-20261129-5954`)  
**Execution Script:** `sandbox/sbx_11_metalloenzyme_co2r_pocket_homology/probe.py` (`.venv/bin/python -B`)  
**Canonical Output:** `sandbox/sbx_11_metalloenzyme_co2r_pocket_homology/probe_results.json`  
**Scope:** Strictly in-silico 3D active-site alignment, inner-sphere `Cys`/`Sec`/`His` chelate bite-angle geometry, and outer-sphere Warshel--Coulomb transition-state stabilization on public benign CO2-reducing metalloenzymes (`[NiFe]`-CODH `PDB: 3B52`/`3B51` and `[Mo/W]`-FDH `PDB: 1FDI`/`1FDO`/`6SDR`) and benign C1 species (`CO2`, `HCOO-`, `CO`). Zero wet-lab protocols or synthesis instructions.

***

## 1. Three-Part Plain-Language Summary

1. **What We Tested:** Reversible carbon dioxide (`CO2`) reduction in nature relies on two metalloenzyme families (`[NiFe]`-carbon monoxide dehydrogenase and `[Mo/W]`-formate dehydrogenase) that pair a sulfur/selenium-chelated metal cluster with an outer-sphere push-pull amino-acid clamp (`His` + `Lys`/`Arg`) to bend linear `CO2` into an activated carboxylate-like transition state. Guided by `relate-db` pre-flight warnings (`CLM-WS04-RET-01`, `CLM-WS05-RET-01`, `CLM-WS10-RET-01`, `SPK-20261129-5954`), we tested across `3,974` primary Foldseek 3D alignments (`6,577` total including `2IV2`) and `37` atomic structures whether `< 25%` sequence-identity 3D fold homologs preserve both the inner-sphere chelate and the outer-sphere `CO2` clamp.
2. **What Happened (`NARROWED`):** Broad cross-fold `< 25%` discovery and cofactor-free scaffold repurposing failed decisively: `123 / 123` (`100.0%`) of Foldseek-exclusive `< 25%` PDBs in `[Mo/W]`-FDH, `451 / 451` (`100.0%`) of `< 25%` `CATH50` domain hits, all divergent non-FDH bis-MGD enzymes (`NapA`/`NarG` nitrate reductases, `DMSO`/`TMAO` reductases, acetylene hydratase), and `17 / 18` (`94.44%`) of Foldseek-exclusive `< 25%` PDBs in `[NiFe]`-CODH (`[4Fe-2S-2O]` hybrid-cluster proteins and cofactor-less Rossmann folds) failed inner-sphere chelation or outer-sphere clamp stabilization. However, a single sequence-invisible (`14.3%--17.5%` sequence identity) archaeal Class IV `[NiFe4S4]` `CdhA` / `[4Fe-4S]` ferredoxin-domain sub-clade (`PDB: 3CF4` at `14.3%`, missed by RCSB sequence search at `E <= 10`, plus minimally annotated `AF:A0A133V3V0` at `16.0%`) cleared all three gates with `0.222--0.388 A` 6-donor heavy-atom RMSD and `-13.91` to `-17.97 kcal/mol` bent-`CO2` stabilization.
3. **Why It Matters:** Comparing `WS-11` against `WS-04` and `WS-10` pinpoints when `< 25%` Foldseek pocket transfer works versus fails: zero-derivative $r^{-2}$ Warshel--Coulomb electrostatics avoids second-derivative curvature jitter (`1.16%` mean sign flip vs. `21.98%` in `WS-10`), and although wide solvent clefts still anti-correlate with cofactor retention (`Cov = -0.05785`, confirming `WS-04`), triatomic `CO2` threads `1.53--2.09 A` curved hydrophobic gas tunnels that sterically blocked `C8` PFAS chains.

***

## 2. Step 0 `relate-db` Pre-Flight, Crystallographic Baselines & Dual-Solver Verification

- **`relate-db` Epistemic Atlas Pre-Flight (`2,719` nodes, `5,119` edges):** Surface hits `CLM-WS04-RET-01` (`steric-cradle-anticorrelation`, hybrid `0.8351`), `CLM-WS05-RET-01` (`pk-entry-accumulation-wall`, `0.8179`), `CLM-WS10-RET-01` (`discretization-patch-instability`, `0.8150`), `CLM-WS0405-02` (`0.6283`), and `CLM-WS09-RET-01` (`throat-percolation-congestion`, `0.6190`), plus `confounded-control-dilution` (catching and stripping a `20`-aa N-terminal `His6` tag on `3B51` that otherwise injected `1,874` spurious His-tagged PDB hits into sequence search: `1,988 -> 114`!).
- **Mathematical & Dual-Solver Invariants (`39` Cached `.cif` Files, `37` Superpositions):** We evaluate $\Delta E_{\mathrm{TS}} = E_{\mathrm{elec}}(\text{bent }\mathrm{CO_2^{\delta-}}) - E_{\mathrm{elec}}(\text{linear }\mathrm{CO_2})$ under Warshel distance-dependent screening $\varepsilon(r) = 4r$ across `BioPython`/`SciPy` `float64` and `55`-digit `mpmath`:

| Verification Check | Target / Theoretical Bound | Observed Value / Residual | Status |
| :-- | :-- | :-- | :--: |
| `PDB: 3B52` (`1.50 A`) bound `CO2` `O1-C-O2` angle & `Ni-C` bond | `133.0 deg`, `1.96 A` (`Lys563-O1 = 2.64 A`, `His93-O2 = 2.88 A`) | `132.5554 deg`, `1.9633 A` (`2.6371 A`, `2.8837 A`) | PASS |
| `PDB: 1FDI` (`2.90 A`) `Sec140.SE-Mo` & `Arg333.NH1-NO2.O2` | `2.71 A`, `2.89 A` (`His141.N-O2 = 3.00 A`) | `2.7082 A`, `2.8903 A` (`2.9999 A`) | PASS |
| Proper `SO(3)` Kabsch $\lVert R^T R - I \rVert_F$, $\lvert \det R - 1 \rvert$, & $4\sigma_3$ mirror gap | `< 1e-12` across `39` structures | `2.13e-15`, `1.55e-15`, `2.84e-13 A^2` | PASS |
| `200`-Trial rigid `SE(3)` invariance of `RMSD`, bite angle, & $\Delta E_{\mathrm{TS}}$ | `< 1e-12` | `1.64e-13 A`, `5.83e-13 deg`, `2.13e-13 kcal/mol` | PASS |
| `55`-digit `mpmath` vs. `SciPy`/`BioPython` `float64` (`RMSD`, bite, $\Delta E_{\mathrm{TS}}$) | `max_discrepancy < 1e-13` across `37` pairs | `1.75e-14 A`, `1.42e-14 deg`, `1.15e-14 kcal/mol` | PASS |
| Positive controls (`10/10` `>= 30%` orthologs) & mutant knockouts (`0/3`) | `100%` TP sensitivity, `100%` TN knockout rejection | `10/10` pass; `3/3` (`7ZXJ`, `7ZXL`, `7ZX3`) rejected | PASS |

***

## 3. Three-Gate Twilight Attrition Funnel & Mechanistic Stratification

Across `3,974` primary Foldseek alignments (`1,455` on `3B51` + `2,519` on `1FDI`; `3,141` at `< 25%` sequence identity), Foldseek amplifies unique `< 25%` `pdb100` recall by `3.47x` (`198` vs. `57` sequence-detected PDBs, yielding `141` Foldseek-exclusive `< 25%` PDBs: `18` CODH + `123` FDH):

| Structure / Clade | Role & Discovery Path (`Seq ID`) | Active `CA` (`6-Donor`) `RMSD` (A) | Chelate Bite (`Strain`, deg) | Outer Clamp Dyad | $\Delta E_{\mathrm{TS}}$ (kcal/mol) | `0.4 A` Flip | Curved Throat / Wide Cleft (A) | Gates `G1/G2/G3` |
| :-- | :-- | :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| `PDB:3B52` / `3B51` | WT `[NiFe]`-CODH (`100%`) | `0.000` (`0.000`) / `0.069` (`0.059`) | `101.1` (`0.0`) / `97.9` (`3.2`) | `HIS93 + LYS563` | `-16.07` / `-16.75` | `0.00` | `1.56 / 1.02` | **PASS (`1/1/1`)** |
| `1JQK` / `3I01` / `6B6Y` / `6YU9` | `>= 30%` CODH pos. ctrls (`43.6--57.4%`) | `0.174--0.560` (`0.210--0.937`) | `91.9--104.6` (`0.1--9.2`) | `HIS + LYS` | `-11.67` to `-32.12` | `0.00` | `1.48--2.30 / 0.66--1.21` | **PASS (`1/1/1`)** |
| `7ZXJ` (`K563A`) / `7ZXL` (`H93A`) | Outer-clamp knockouts (`99.8%`) | `0.161` / `0.148` | `92.2` (`8.9`) / `96.4` (`4.7`) | `HIS+ALA` / `ALA+LYS` | `-3.39` / `-2.85` | `0.00` | `1.58 / 1.11` | FAIL `G2` (`1/0/1`) |
| `7ZX3` (`C295D`) | Inner-`Fe_u` knockout (`99.8%`) | `0.168` (`C295->D`) | `93.2` (`7.9`) | `HIS93 + LYS563` | `-17.03` | `0.00` | `1.67 / 1.27` | FAIL `G1` (`0/1/1`) |
| **`PDB:3CF4`** (*M. barkeri* `CdhA`) | **Foldseek-only `< 25%` (`14.3%`)** | **`0.245` (`0.256`)** | **`101.7` (`0.55`)** | **`HIS117 + LYS637`** | **`-13.91`** | **`0.00`** | **`1.78 / 1.13`** | **PASS (`1/1/1`)** |
| **`AF:A0A133V3V0`** (`4Fe-4S` dom.) | **Unchar. `afdb50` `< 25%` (`16.0%`)** | **`0.268` (`0.388`)** | **`94.4` (`6.76`)** | **`HIS75 + LYS561`** | **`-15.70`** | **`0.00`** | **`2.09 / 0.78`** | **PASS (`1/1/1`)** |
| `AF:O29165` / `AF:Q57617` | Archaeal `CdhA` `< 25%` (`15.4--17.5%`) | `0.238` / `0.227` (`0.283`/`0.222`) | `100.4` / `97.5` (`0.8`/`3.7`) | `HIS + LYS` | `-17.97` / `-14.82` | `0.00` | `1.53--1.99 / 0.88--1.24` | **PASS (`1/1/1`)** |
| `1W9M` / `7E0L` / `7DE4` (`HCP`) | Foldseek-only Prismane (`14.4--16.0%`) | `1.801--1.955` (`C295->E/-`) | `67.3--70.4` (**`30.7--33.8`**) | `TYR/- + GLN` | `-12.26` to `+2.27` | `0.00--0.05` | `1.19--1.77 / 0.22--0.30` (`1` clash) | FAIL (`0/0/0`) |
| `4PG6` (`HSD`) / `3TSA` (`SpnG`) | Foldseek-only Rossmann (`11.0--14.1%`) | `3.766` / `4.669` (apo fold) | `n/a` (no Cys/His) | `GAP + GAP` | `-5.56` / `-8.71` | `0.00` | `2.43--3.05 / 1.46--2.60` (`1` clash) | FAIL (`0/0/0`) |
| `1FDI` / `1FDO` / `8J83` | WT & `>= 30%` FDH pos. ctrls (`36.1--100%`) | `0.000--0.406` | `44.3--45.2` (`0.0--0.9`) | `HIS + ARG` | `-5.11` to `-17.13` | `0.00` | `1.66--2.05 / 0.65--1.04` | **PASS (`1/1/1`)** |
| `6SDR` / `1H0H` / `1KQF` | Seq-shared `< 25%` FDH (`20.0--20.3%`) | `0.355--0.678` | `46.4--50.6` (`1.2--5.5`) | `HIS + ARG` | `-5.38` to `-6.24` | `0.00` | `1.68--2.06 / 1.11--1.66` | **PASS (`1/1/1`)** |
| `AF:P77561` (`YdeP`) / `P9WJP9` | Unchar. `FdhF/YdeP` `< 25%` (`21.3--23.5%`) | `0.361` / `0.367` | `42.5` / `40.3` (`2.7`/`4.9`) | `HIS + ARG` | `-6.50` / `-5.47` | `0.00` | `1.56--1.85 / 0.74--0.82` | **PASS (`1/1/1`)** |
| `3ML1` (`NapA`) / `AF:Q06457` | Nitrate reductases `< 25%` (`22.2--23.4%`) | `0.787` / `0.839` (`Cys` kept) | `57.3` (`12.1`) / `50.6` (`5.4`) | `MET + THR` | `+1.94` / `+1.09` | `0.00` | `1.57--1.81 / 0.93--1.20` | FAIL `G2` (`0..1/0/1`) |
| `3DMR` / `1TMO` / `2E7Z` / `6CZ7` | `DMSOR`/`TMAOR`/`AH`/`ArrA` (`17.3--22.0%`) | `0.609--6.011` (`Ser`/`Cys`) | `36.4--99.9` (`8.8--99.9`) | `THR/ILE/ALA` | `-8.67` to `+3.65` | `0.00--0.24` | `1.52--2.40 / 1.49--2.39` | FAIL `G1/G2` |
| `1Y5N` (`NuoG` Complex I) | Foldseek-only relic (`12.2%`) | `22.165` (cofactor lost) | `54.4` (`9.2`) | `LYS178 + SER536` | `+2.05` | `0.01` | `1.19 / 0.75` (`6` clashes) | FAIL (`0/0/0`) |

1. **Chelate Pinch Contraction (`SPK-20261129-5954`):** Hybrid Cluster Proteins (`1W9M`, `7E0L`) contract the `CB(526)-CB(295)-CB(261)` chelate angle by `30.7--33.8 deg` (`67.3--70.4 deg` vs. `101.1 deg` in `3B52` and `101.7 deg` in `3CF4`) while mutating `Cys295 -> Glu`, collapsing the open `Ni-Fe_u` `CO2` slot into a Ni-free oxo-bridged `[4Fe-2S-2O]` cluster.
2. **Escaping `CLM-WS10-RET-01` & Resolving `CLM-WS04-RET-01`:** Under `0.4 A` coordinate jitter (`100` MC trials/structure), $\operatorname{sgn}(\Delta E_{\mathrm{TS}})$ flips at a mean rate of **`0.01162` (`0.0%` across all `19` positive + twilight survivors)** vs. `0.2198` for Gaussian curvature $K$ in `WS-10`. Below `25%` sequence identity, wide straight-line clefts (`>= 1.40 A`) anti-correlate with Gate 1+2 retention (`Cov = -0.05785`; unobstructed continuous `Cov = -0.03871`), yet triatomic `CO2` traverses `1.53--2.09 A` curved tunnels without clash.

***

## 4. Prior-Art Delta, Database Attributions & Recommendation

- **Database & Literature Attributions (User Terms Notice):** Structural, sequence, and bibliometric records were retrieved via `pdb-database` (RCSB PDB usage policy: https://www.rcsb.org/pages/usage-policy), `foldseek-structural-search` (https://search.foldseek.com/search and https://github.com/steineggerlab/foldseek), AlphaFold DB (`CC-BY 4.0`, https://alphafold.ebi.ac.uk/), `literature-search-openalex` (https://help.openalex.org/), and `literature-search-arxiv` (https://info.arxiv.org/help/api/index.html; verify individual paper licenses before reuse).
- **Closest Prior Art & Exact Unreported Delta:** Extends crystal mechanisms of `[NiFe]`-CODH (Jeoung & Dobbek 2007, https://doi.org/10.1126/science.1148481; Ruickoldt et al. 2022, https://doi.org/10.1021/acscatal.2c02922; Gong et al. 2008, https://doi.org/10.1073/pnas.0800415105), `[W/Mo]`-FDH (Boyington et al. 1997, https://doi.org/10.1126/science.275.5304.1305; Oliveira et al. 2020, https://doi.org/10.1021/acscatal.0c00086; Jormakka et al. 2002, https://doi.org/10.1126/science.1068186), and 2026 de novo metalloenzyme design (https://doi.org/10.1021/jacs.6c07615; https://doi.org/10.1126/science.aej3009). OpenAlex (`0` hits on secondary-sphere homology + CO2R; `0` CO2R hits on `A0A133V3V0`, `YdeP`, or `Rv2900c`) and arXiv (`0` hits) confirm no prior Foldseek `< 25%` CO2R attrition benchmark.
- **Recommendation (`NARROWED`):** Candidate for focused graduation ONLY as a Comparative Metalloenzyme vs. Hydrolase Twilight-Transfer Boundary / Archaeal `[NiFe4S4]` Ferredoxin-Clade Mining study (`0/123` Foldseek-only FDH attrition vs. `14.3%--16.0%` `[NiFe4S4]` `3CF4`/`AF:A0A133V3V0` survival); do **not** pursue cofactor-free cross-fold outer-sphere repurposing (`0 / 451` in `CATH50`).
