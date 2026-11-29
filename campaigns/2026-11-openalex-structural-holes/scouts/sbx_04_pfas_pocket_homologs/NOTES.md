# Wave 1 Fast-Falsification Notes (`WS-04`: 3D Pocket Homology for Environmental Fluorosurfactant Hydrolases)

**Session Status:** `KILLED`  
**Execution Script:** `sandbox/sbx_04_pfas_pocket_homologs/probe.py` (`38.7 s`, `.venv/bin/python`)  
**Canonical Output:** `sandbox/sbx_04_pfas_pocket_homologs/probe_results.json`  
**Scope:** Strictly in-silico 3D structural alignment (`Foldseek` + `BioPython` / `SciPy` Kabsch SVD), active-site catalytic geometry, pocket volume, and `RDKit ETKDGv3` + `MMFF94s` / `SciPy L-BFGS-B` reactive-pose steric benchmarking on pH 7.4 `PFHxA` (`C6F11O2-`), `6:2 FTCA` (`C6F13CH2COO-`), and `PFOA` (`C8F15O2-`).

***

## 1. Reference Crystallographic Baseline & Geometric Invariants

Reference $\alpha/\beta$-hydrolase dehalogenase `PDB: 3R3U` (*Rhodopseudomonas palustris* `RPA1163` WT apo, `1.60 A`, UniProt `Q6NAM1`) and product-complex sibling `PDB: 3R3Z` (`1.50 A`) were benchmarked against classic 2-donor haloalkane dehalogenases `PDB: 1B6G` (`DhlA`, `1.15 A`) and `PDB: 4E46` (`DhaA`, `1.26 A`) plus canonical non-dehalogenating esterase negative control `PDB: 3HI4` (`2.25 A`):

- **Catalytic Triad & Oxyanion Hole (`PDB: 3R3U` Chain A):** Nucleophile-base H-bond `d(Asp110.OD2 - His280.NE2) = 2.7761 A` (literature target `2.78 A`, abs error `0.0039 A`); base-acid H-bond `d(His280.ND1 - Asp134.OD1) = 2.6237 A`; backbone amide oxyanion hole to `Asp110.OD1`: `Phe40.N = 2.8054 A`, `Arg111.N = 2.8228 A`.
- **3-Donor Fluoride-Extracting Cradle vs. 2-Donor Chloride Sites:** `PDB: 3R3Z` coordinates the C2 leaving-group locus via **three** simultaneous H-bond donors (`His155.NE2 = 2.9492 A`, `Trp156.NE1 = 2.9102 A`, `Tyr219.OH = 3.0561 A`, with `Trp185` forming the overlying aromatic cap wall) paired with a cationic di-arginine carboxylate clamp (`Arg111`, `Arg114`). By contrast, `PDB: 1B6G` (`Trp125.NE1 = 3.2821 A`, `Trp175.NE1 = 3.2496 A`) and `PDB: 4E46` (`Trp107.NE1 = 3.3169 A`, `Asn41.ND2 = 3.3398 A`) provide only 2 halide donors on the opposite $\beta 3/\alpha 4$ face and `0` carboxylate arginines, while esterase `PDB: 3HI4` (`Ser94-Asp222-His251`) has `0` halide donors and `0` carboxylate clamps.
- **AlphaFold vs. Crystal & Positive Control Recovery:** `AF:Q6NAM1` (`pLDDT = 97.69`) recovers the `PDB: 3R3U` 6-atom catalytic-triad `CA+CB` frame to `0.1112 A` RMSD. Placing the `C2` positive-control substrate (`ClCH2COO-`, `PDB: 5K3B` reference) into `PDB: 3R3U` (`32.2 A^3` closed cavity) yields `0` heavy-atom clashes (`d < 2.5 A`), `3` cradle donors, `2` `Arg` clamps, `d_attack = 2.808 A`, and `angle_SN2 = 150.1 deg`.

***

## 2. Foldseek 3D Search vs. Sequence-Similarity Negative Controls

Querying `PDB: 3R3U` chain A (`304` aa, InterPro `IPR000073` / `IPR000639` / `IPR029058`) across 5 `Foldseek` databases returned `4,525` structural alignments (`900` `pdb100`, `972` `afdb-swissprot`, `653` `cath50`, `1,000` `afdb50`, `1,000` `mgnify_esm30`):

- **Twilight-Zone Recall Contrast (`18.55x`):** Within `pdb100` (`Prob >= 0.99`), `Foldseek` recovers `575` unique twilight-zone (`< 25%` seq id) PDB structures vs. `31` detected by RCSB sequence search at `E <= 10` (`18.55x` gain). Top-300 `MMseqs2` (`ColabFold` UniRef MSA, `3,826` hits parsed) spans `35.7%--72.8%` seq id with `0` hits below `30%`.
- **Dual-Solver Cross-Check:** `BioPython SVDSuperimposer` and independent closed-form `SciPy` SVD Kabsch agree to `3.56e-15 A` max RMSD discrepancy across all `32` structures (`max ||R^T R - I||_F = 1.99e-15`). Discrete 32-conformer rigid scanning (Method A) and continuous 6-DOF + dihedral `SciPy L-BFGS-B` relaxation with in-loop `MMFF94s` strain (Method B) agree identically on `< 30%` twilight-zone survival (`0` vs. `0`).

***

## 3. Adversarial Kill-Test: The Steric Cap vs. Fluoride-Cradle Trade-Off

Across all `4,525` Foldseek alignments, only `3` hits below `30%` sequence identity conserve the full `Asp-Asp-His` triad + 3-donor `His-Trp-Tyr` cradle + `Arg111-Arg114` carboxylate clamp (`AF:A0A1Y2E827` at `25.7%`, `AF:A0A1V8V2V6` at `25.9%`, and `MGYP000106023060` at `29.0%`). Testing `32` representative 3D structures (`>= 38` `ETKDGv3 + MMFF94s` conformers/ligand) exposes an unbroken three-regime evolutionary trade-off:

| Structure ID | Class / Organism | Seq ID (%) | TM-Score | Triad `CA+CB` RMSD (A) | Pocket Vol ($A^3$) | `C2` Ctrl (`cl/don/coo+`) | `PFHxA` (`cl/bb/don/coo+/str`) | `6:2 FTCA` (`cl/bb/don/str`) | `PFOA` (`cl/bb/don/str`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `PDB:3R3U` | WT reference (*R. palustris*) | `100.0` | `1.000` | `0.000` | `32.2` | `0 / 3 / 2` | `6 / 0 / 3 / 2 / 8.39` | `11 / 1 / 2 / 9.83` | `11 / 2 / 2 / 10.43` |
| `AF:Q1JU72` | Closed ortholog (*Burkholderia*) | `41.7` | `0.917` | `0.160` | `8.9` | `1 / 0 / 2` | `10 / 5 / 1 / 2 / 8.37` | `14 / 2 / 1 / 5.47` | `16 / 2 / 3 / 10.48` |
| `PDB:8SDC` | Ortholog (*D. aromatica* `Daro3835`) | `42.4` | `0.911` | `0.084` | `80.9` | `0 / 3 / 2` | `7 / 2 / 2 / 2 / 9.99` | `9 / 4 / 3 / 5.54` | `9 / 1 / 3 / 8.83` |
| `PDB:3QYJ` | Sequence ortholog (*Nostoc* `ALR0039`) | `46.7` | `0.915` | `0.116` | `135.1` | `0 / 3 / 2` | `0 / 0 / 3 / 2 / 6.37` | `0 / 0 / 2 / 9.98` | `0 / 0 / 3 / 9.30` |
| `PDB:4B9A` | Acid-null `Thr131` (*P. aeruginosa*) | `44.1` | `0.888` | `0.370` | `488.8` | `0 / 3 / 2` | `0 / 0 / 3 / 2 / 3.91` | `0 / 0 / 4 / 0.00` | `0 / 0 / 4 / 4.77` |
| `PDB:6KXR` | Polyketide hydrolase `Alp1U` | `31.1` | `0.796` | `0.282` | `433.2` | `0 / 3 / 0` | `0 / 0 / 3 / 0 / 4.01` | `0 / 0 / 3 / 8.33` | `0 / 0 / 3 / 7.78` |
| `AF:A0A1V8V2V6` | Fungal (*Rachicladosporium*) | `25.9` | `0.816` | `0.226` | `115.9` | `3 / 1 / 2` | `6 / 0 / 1 / 2 / 11.70` | `4 / 0 / 1 / 9.78` | `10 / 1 / 1 / 10.72` |
| `AF:A0A1Y2E827` | Fungal (*Pseudomassariella*) | `25.7` | `0.809` | `0.179` | `77.9` | `3 / 2 / 2` | `5 / 0 / 2 / 2 / 10.35` | `12 / 1 / 2 / 10.77` | `15 / 1 / 3 / 10.49` |
| `PDB:5NG7` | Metagenomic EH (`Sibe-EH`) | `23.2` | `0.810` | `0.176` | `123.5` | `0 / 2 / 0` | `0 / 0 / 2 / 0 / 7.44` | `5 / 2 / 1 / 10.18` | `4 / 0 / 1 / 10.21` |
| `PDB:4HAI` | Human soluble EH (`EPHX2`) | `18.5` | `0.723` | `0.120` | `528.6` | `0 / 2 / 0` | `0 / 0 / 2 / 0 / 7.62` | `0 / 0 / 1 / 3.45` | `0 / 0 / 2 / 7.34` |
| `PDB:4H77` | Haloalkane dehalogenase `LinB` | `21.4` | `0.697` | `0.261` | `115.9` | `0 / 0 / 0` | `0 / 0 / 0 / 0 / 6.44` | `4 / 0 / 0 / 10.16` | `2 / 0 / 1 / 9.58` |
| `PDB:3HI4` | Esterase control (*P. fluorescens*) | `14.1` | `0.585` | `0.409` | `299.8` | `0 / 0 / 0` | `4 / 1 / 0 / 0 / 10.07` | `6 / 0 / 0 / 10.50` | `6 / 0 / 0 / 10.46` |

*(Columns report `cl` = heavy-atom clashes `< 2.5 A`, `bb` = main-chain/`CB` clashes `< 2.5 A`, `don` = halide-cradle donors in `[2.45, 3.55] A`, `coo+` = cationic `Arg/Lys` carboxylate clamps `<= 3.65 A`, `str` = `MMFF94s` strain in `kcal/mol`.)*

1. **Closed-Cap Twilight Fungal Hits (`25.7%--25.9%` seq id):** `AF:A0A1Y2E827` and `AF:A0A1V8V2V6` (`0` prior literature hits, pocket `pLDDT = 96.4--98.0`) preserve the entire `DDH + His-Trp-Tyr + Arg-Arg` cage (`0.18--0.23 A` triad RMSD), **but co-inherit closed helical caps (`77.9--115.9 A^3`) that inflict `4--15` heavy-atom clashes and `9.78--11.70 kcal/mol` strain on `PFHxA`, `6:2 FTCA`, and `PFOA`**.
2. **Wide-Tunnel Twilight Epoxide & Haloalkane Hydrolases (`< 25%` seq id):** `PDB: 5NG7` (`23.2%`) and `PDB: 4HAI` (`18.5%`) accommodate `PFHxA` with `0` clashes, **but drop from the 3-donor fluoride cradle to a 2-donor `Tyr-Tyr` epoxide-protonating pair and lose the `Arg111-Arg114` carboxylate clamp (`coo+ = 0`, replaced by hydrophobic `Trp`)**, matching experimental toxicology where `PFOA` binds human `EPHX2` (`PDB: 4HAI`) as a non-hydrolyzed inhibitor.
3. **Above-Twilight Boundary Controls (`> 30%` seq id):** `PDB: 6KXR` (`Alp1U`, `31.1%`, `433.2 A^3`, 3-donor `Trp186-Trp187-Tyr247`, `0` clashes) lacks cationic `-COO-` anchors (`Ile138/Met141`, `coo+ = 0`); `PDB: 4B9A` (`44.1%`) lacks the catalytic triad acid (`Thr131`); and `PDB: 3QYJ` (`46.7%`, retracted `Ile244` cap loop) is a close sequence ortholog already visible to standard `BLAST`/`MMseqs2`.

***

## 4. Prior-Art Delta & Final Verdict (`KILLED`)

- **Literature Delta (`EuropePMC` + `arXiv` + `OpenAlex`):** `0` prior studies apply `Foldseek` 3D pocket search to `PFAS`/fluorosurfactant hydrolases (`Khan & Khan 2025`, `10.3390/molecules31010045` is a general AI review; `Madushanka et al. 2026`, `10.1021/acs.jpcb.6c02887` performed sequence-only mining restricted to `C2` substrates).
- **Verdict (`KILLED`):** `0 / 4,525` Foldseek hits in the `< 30%` sequence twilight zone simultaneously preserve the `Asp-Acid-His` + 3-donor fluoride cradle + cationic carboxylate clamp while relieving `C6--C8` cap steric occlusion. Do **not** graduate `WS-04` to a discovery stream; record as a quantitative structural-evolutionary no-go (`RETRACTED` claim candidate).
