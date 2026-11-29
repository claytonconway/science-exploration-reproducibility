# Wave 1 Fast-Falsification Notes (`WS-05`: 3D Pocket Homology & Human-PK-Gated Off-Patent Ligand Repurposing)

**Session Status:** `KILLED`  
**Execution Script:** `sandbox/sbx_05_offpatent_pocket_repurposing/probe.py` (`71.6 s`, `.venv/bin/python`)  
**Canonical Output:** `sandbox/sbx_05_offpatent_pocket_repurposing/probe_results.json`  
**Scope:** Strictly in-silico computational structural pharmacology (`Foldseek` 3D search, `BioPython` / `SciPy` Kabsch SVD pocket alignment, `RDKit ETKDGv3` + `MMFF94s` / `SciPy L-BFGS-B` ligand relaxation, `ChEMBL` / `PubChem` bioactivity, `openFDA` regulatory/PK labeling, and `ClinicalTrials.gov` / `PubMed` novelty checks) on conserved model-organism housekeeping metabolic enzymes.

***

## 1. Conserved Non-Human Bacterial Enzyme Panel & Crystallographic Baseline Recovery

Six high-resolution (`1.63--1.95 A`) bacterial housekeeping enzymes spanning six distinct folds and `< 20%` global sequence identity to the human proteome (`max = 12.63%`) were validated against published crystallographic coordinates:

| Enzyme | PDB ID | Reference Organism | Fold Architecture | Res (A) | Global Human Seq ID (%) | Native Ligand | Literature Benchmark Metric | Target / Computed (A) | Native BB Clashes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `IspF` | `1GX1` | *E. coli* | Homotrimeric YgbB $\alpha/\beta$ | `1.80` | `0.00` | `CDP` + `Zn` | `d(Zn1157 - A:His10.NE2)` | `1.940 / 1.9348` | `0` |
| `IspD` | `1INI` | *E. coli* K-12 | Cytidylyltransferase | `1.82` | `12.41` | `CDM` + `Mg` | `d(CDM.O2A - A:Arg20.NH2)` | `2.650 / 2.6475` | `0` |
| `DapE` | `5VO3` | *H. influenzae* Rd | M20 binuclear `Zn` peptidase | `1.95` | `12.63` | `API` + `SIN` | `d(Zn503 - A:Asp100.OD1)` | `1.970 / 1.9719` | `0` |
| `MurI` | `1ZUW` | *B. subtilis* 168 | Two-domain `Cys/Cys` racemase | `1.75` | `0.00` | `DGL` | `d(DGL.OE2 - A:Ser11.OG)` | `2.550 / 2.5450` | `0` |
| `CoaD` | `1QJC` | *E. coli* K-12 | HxGH Rossmann PPAT | `1.63` | `6.67` | `PNS` | `d(PNS.O26 - B:Thr10.OG1)` | `2.680 / 2.6789` | `0` |
| `RibH` | `1NQU` | *A. aeolicus* VF5 | Pentameric lumazine synthase | `1.75` | `0.00` | `RDL` + `PO4` | `d(RDL.O15 - A:Glu58.OE2)` | `2.600 / 2.5979` | `0` |

- **Baseline & Positive Control:** Maximum crystallographic distance discrepancy across all 6 crystals is `0.0052 A` (`< 0.05 A` threshold) with `0` native backbone clashes. Relaxing native `D-glutamate` (`DGL`) in `1ZUW` via `SciPy L-BFGS-B` recovers `0` clashes and `0.000 kcal/mol` internal `MMFF94s` strain.

***

## 2. Foldseek Twilight-Zone Universe, Sequence Invisibility & Dual-Solver Cross-Check

- **Twilight Recall (`14.36x`) & Sequence Invisibility (`100%`):** Across `3,697` `Foldseek` `pdb100` alignments, `834` hit `< 25%` sequence identity with `Prob >= 0.90` or `TM-score >= 0.50`, yielding `560` unique twilight PDB scaffolds vs. `39` detected by `RCSB` sequence search at `E <= 10` (`14.36x` gain). Because `pdb100` stores a single 100%-identity cluster representative (often apo), chain-exact UniProt expansion was performed across `1,393` strict PDB co-crystals (`1,951` including `0.50 <= Prob < 0.90` sensitivity hits). All `7/7` (`100%`) US FDA `max_phase == 4` candidate bridges are invisible to `RCSB` sequence search at `E <= 10`.
- **Dual-Solver Invariants:** `BioPython SVDSuperimposer` and closed-form `SciPy` SVD Kabsch agree to `1.78e-15 A` max RMSD discrepancy (`max ||R^T R - I||_F = 1.59e-15`, `max |det(R) - 1| = 1.22e-15`). Discrete 32-conformer `ETKDGv3` pocket scanning (Method A) and continuous 6-DOF + dihedral `SciPy L-BFGS-B` relaxation with in-loop `MMFF94s` strain (Method B) agree identically on 3-gate survival (`0` vs. `0`).
- **Matched Phase-4 Decoy Control:** Across all 3 catalytic-pocket transfers, mean aligned `PLIF` conservation is `0.2966` vs. `0.2622` across `15` property-matched non-antibiotic US-FDA Phase-4 decoys (`1.13x` overall): true `Prob = 1.000` superfamily homologs (`Ubenimex -> DapE` `0.5263`, `Citicoline -> CoaD` `0.3636`) enrich aligned `PLIF` (`0.4450` vs. `0.2933` decoy mean, `1.52x`, with `1.0` vs. `4.5` heavy clashes), whereas moderate-confidence `Prob = 0.601` convergent Rossmann `Furosemide -> CoaD` yields `0.0000` aligned `PLIF` (`0/4` vs. `0.2000` decoy mean).

***

## 3. Adversarial 3-Gate Attrition Funnel (`KILLED`: `0` Survivors)

1. **Strict Funnel (`< 25%` seq id, `Prob >= 0.90` or `TM >= 0.50`, US `ChEMBL max_phase == 4`):** `1,393` cluster-expanded PDBs (`241` non-buffer `150--600 Da` ligands) -> `3` FDA-approved off-patent drugs -> `0` in catalytic pocket -> `0` Gate-1 -> `0` Gate-2 -> `0` Gate-3 survivors.
2. **Expanded Sensitivity Funnel (`Prob >= 0.50` + 2 `Prob = 1.000` international clinical controls):** `1,951` PDBs -> `9` drug bridges (`7` US Phase-4 generic drugs + `2` PMDA/EU active-site controls) -> `3` in catalytic pocket (`1` US Phase-4) -> `2` Gate-1 survivors (Method B; `0` US Phase-4) -> `0` joint Gate-1 + Gate-2 survivors -> `0` overall 3-gate survivors:

| Candidate Bridge (`Query <- Co-Crystal`) | Tier / US Phase | Seq ID (%) / Prob | Active-Site Dist (A) | Method B (`bb / hv / strain / aligned PLIF`) | Human `Ki/IC50` vs. Free PK (`fCmax` / `C_urine`, uM) | `eNTRy` (`NH3+ / glob / RotB`) | Gate `1 / 2 / 3` | Primary Failure Wall |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Chloramphenicol` (`5VO3 <- 7PHB`) | `Strict` / `P4` (`17` ANDAs) | `8.4 / 0.900` | `120.05` | `0 / 0 / 0.00 / 0.00` | `15.0` vs `13.88 / 65.0` (Boxed aplastic anemia) | `F / 0.10 / 6` | `F / F / F` | Multi-chain 70S rRNA bystander (`95.5 A` off chain E) |
| `Spectinomycin` (`5VO3 <- 7PIB`) | `Strict` / `P4` (`1971`) | `8.4 / 0.900` | `83.79` | `0 / 0 / 0.00 / 0.00` | `1000` vs `270 / 1500` (Known 30S antibiotic) | `F / 0.17 / 2` | `F / T / F` | Multi-chain 16S rRNA bystander (`51.0 A` off chain E) |
| `Thioguanine` (`5VO3 <- 4M5M`) | `Strict` / `P4` (`1966`) | `8.9 / 0.912` | `22.63` | `0 / 0 / 0.00 / 0.09` | `0.155` vs `0.21 / 0.05` (Cytotoxic oncology) | `F / 0.00 / 0` | `F / F / F` | Non-catalytic `DapE` lid (`185..293`) + hepatotoxic antimetabolite |
| `Furosemide` (`1QJC <- 8STE`) | `Relax` / `P4` (`30` ANDAs) | `10.8 / 0.601` | `4.84` | `0 / 0 / 1.59 / 0.00` | `0.052` (`CA2`) vs `0.218 / 120.0` (renal UTI) | `F / 0.08 / 5` | `F / T / F` | `0/4` aligned `PLIF` + anionic (`-1`), fails `eNTRy` (`PMID: 40855113`) |
| `Colchicine` (`1GX1 <- 5NM5`) | `Relax` / `P4` (`27` ANDAs) | `5.6 / 0.795` | `14.16` | `20 / 26 / 1.39 / 0.00` | `0.00028` vs `0.0055 / 0.45` (Fatal NTI) | `F / 0.17 / 5` | `F / F / F` | `20` `IspF` core backbone clashes + lethal `5.5 nM` human NTI |
| `Podofilox` (`1GX1 <- 1SA1`) | `Relax` / `P4` (`3` ANDAs) | `6.9 / 0.692` | `14.91` | `20 / 28 / 0.00 / 0.43` | `0.0004` vs `0.0024 / 0.0` (Topical cytotoxin) | `F / 0.13 / 4` | `F / F / F` | `20` `IspF` backbone clashes + topical-only antimitotic toxin |
| `Mebendazole` (`1GX1 <- 7ODN`) | `Relax` / `P4` (`1` ANDA) | `10.0 / 0.601` | `14.69` | `17 / 21 / 0.24 / 0.17` | `0.255` vs `0.0143 / 0.40` (`92.5%` PPB) | `F / 0.02 / 3` | `F / F / F` | `17` `IspF` backbone clashes + `14.3 nM` free plasma (`70x` short) |
| `Ubenimex` (`5VO3 <- 4RUH`) | `Control` / `US P2` (`PMDA`) | `18.0 / 1.000` | `5.33` | `0 / 0 / 4.83 / 0.53` | `0.0005` (`LAP3`) vs `2.04 / 45.0` (`0` US NDA) | `T / 0.04 / 8` | `T / F / F` | Passes Gate 1 (`10/19` `PLIF`), fails US FDA P4, `0.5 nM` human `LAP3` & `RotB=8` |
| `Citicoline` (`1QJC <- 3HL4`) | `Control` / `US P3` (`EU/JP`) | `18.0 / 1.000` | `9.72` | `0 / 2 / 3.50 / 0.36` | `100` vs `0.048 / 0.10` (`>99%` gut hydrolysis) | `F / 0.23 / 10` | `T / F / F` | Passes Gate 1 (`8/22` `PLIF`), fails US P4, prodrug hydrolysis & `TPSA=218.6` |

***

## 4. Literature Delta, Attributions & Final Verdict (`KILLED`)

- **Prior-Art Delta (`OpenAlex` + `PubMed` + `EuropePMC` + `ClinicalTrials.gov`):** `0` `PubMed` `Foldseek x drug repurposing` hits, `0` target-specific clinical trials across all `7` non-ribosomal candidates, and `Sapula et al. 2025` (`10.1038/s44259-025-00144-w`) independently confirms *E. coli* is uninhibited by furosemide exposure.
- **Data Attributions:** Structural coordinates/metadata from RCSB PDB (`https://www.rcsb.org/`), UniProt (`https://www.uniprot.org/`, CC-BY 4.0), and Foldseek (`https://search.foldseek.com/`); bioactivity/drug records from ChEMBL (`https://www.ebi.ac.uk/chembl/`, CC-BY-SA 3.0), PubChem (`https://pubchem.ncbi.nlm.nih.gov/`), openFDA (`https://open.fda.gov/`), ClinicalTrials.gov (`https://clinicaltrials.gov/`), Europe PMC (`https://europepmc.org/`), and NCBI PubMed (`https://pubmed.ncbi.nlm.nih.gov/`).
- **Verdict (`KILLED`):** `0` candidates survive the joint 3-gate funnel. Naive 3D fold-homology drug repurposing collapses on four orthogonal walls: (i) `pdb100` apo-representative masking, (ii) multi-chain ribosome/lid/intradimer locus mismatches (`6/7` US Phase-4 hits), (iii) loss of residue-level `PLIF` contacts at `< 12%` sequence identity (`Furosemide` `0/4`), and (iv) human primary-target toxicity/PK vs. `eNTRy` porin exclusion (`Ubenimex`, `Citicoline`, `Furosemide`). Record as a quantitative benchmark falsification (`RETRACTED` claim candidate).
