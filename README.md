# Cross-Disciplinary Science Exploration: Open Reproducibility Archive (`v2.2.0`)

[![Domain Smoke Tests](https://github.com/claytonconway/science-exploration-reproducibility/actions/workflows/smoke.yml/badge.svg)](https://github.com/claytonconway/science-exploration-reproducibility/actions/workflows/smoke.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24641734.svg)](https://doi.org/10.5281/zenodo.24641734)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An open, domain-organized, self-verifying computational research archive containing executable verification scripts, deterministic JSON datasets, `13` Wave 1 fast-falsification scout capsules across three discovery campaigns, a permanent `31`-entry Claim Ledger (preserving `13` falsified dead ends alongside `18` verified theorems and caveated discoveries), and `9` standalone technical reports with **Plain-Language Summaries** across **Condensed Matter**, **Cheminformatics**, **Materials Informatics**, **Biophysics**, **Photonics**, and **Structural Biology**.

***

## Transparency & Verification Standard

This archive is produced through a **human-directed, AI-assisted falsification-first symbolic and numerical workflow** designed so that nothing relies on credentials or authority:

- **Falsify first, promote second:** Every exploration begins as a disposable fast-falsification scout (`campaigns/`) tasked with breaking its own headline hypothesis against matched negative controls before any formal derivation or report is written.
- **Self-verifying proofs & dual solvers:** Every analytical theorem and numerical table in `domains/` is backed by executable Python, `SymPy`, `NumPy`/`SciPy` (`HiGHS`), `55`--`65`-digit `mpmath`, `fractions.Fraction`, `RDKit`, `scikit-learn`, and `BioPython` scripts with independent solver cross-checks and un-clamped conservation residuals logged in `results.json`.
- **Permanent negative-result memory:** The [Claim Ledger](ledger/CLAIMS.md) (`ledger/claims.json`) permanently preserves **retracted / falsified claims (`RETRACTED`)** (`CLM-WS01-RET-01` through `CLM-WS13-RET-01`) and their quantitative root causes so others never waste time repeating dead ends.
- **Plain-Language Accessibility:** Every technical report begins on Page 2 with a jargon-free **Plain-Language Summary** explaining what question was asked, what failed, what worked, and why it matters.

Independent scrutiny, reproduction, issue reports, and reuse of any solver or dataset are warmly welcomed.

***

## Plain-Language Guide to the Archive (`9` Domain Studies + `3` Purely Falsified Scouts)

1. **Condensed Matter ([superionic-shot-noise-tur](domains/condensed-matter/superionic-shot-noise-tur/)):** In the fastest ceramic battery electrolytes, lithium ions slide forward together like linked train cars (`3--4` at a time) rather than hopping one by one, yet ordinary electrical impedance tests cannot tell the difference. Naive DC noise tests on thick battery pellets fail because crystal grain boundaries act like tollbooths that back up traffic and muffle the signal (`CLM-WS01-RET-01`). Driving an ultrathin `15--30 nm` nanoscale pore with a fast alternating voltage unjams the traffic pile-up so high-frequency current crackle ("shot noise") counts the exact ion-train length in milliseconds without overheating the crystal.
2. **Cheminformatics I ([zero-fluorine-electrolyte-cliffs](domains/cheminformatics/zero-fluorine-electrolyte-cliffs/)):** High-energy "anode-free" lithium batteries normally rely on fluorinated solvents (`PFAS`) to stay stable. Auditing public battery tables showed that merging data from different lab protocols creates fake single-atom "breakthroughs" (`CLM-WS03-RET-01`), and uncovered `76` placeholder rows in an active-learning archive. Within strictly matched `1.0 M LiFSI` cells, lengthening a fluorine-free ether's bridge between two oxygen atoms by one carbon (`5`-ring glyme to `6`-ring `1,3-diether`) loosens its grip on `Li+` just enough to protect the cell, pointing to eight PFAS-free solvent candidates led by `1-ethoxy-3-methoxypropane`.
3. **Cheminformatics II ([bipartite-hodge-chembl-curation](domains/cheminformatics/bipartite-hodge-chembl-curation/)):** Public medicinal-chemistry databases like `ChEMBL` combine drug-potency numbers from thousands of laboratories whose experimental setups differ by three- to six-fold, creating fake single-atom "breakthroughs" when tables are merged naively. Auditing `202.9 million` molecule pairs showed why loop-based network alignment cannot double cross-lab dataset size (`CLM-WS08-RET-01`): over `98%` of public assays connect like isolated spokes on a wheel rather than closed loops, expanding valid cross-scaffold pairs by only `+3.4%`. Where closed loops *do* exist (`683` audited assay pairs), checking whether potency differences add up to zero around each loop strips `89.8%` of fake cross-lab cliffs without reading assay text and catches `171` hidden database mix-ups (wrong target proteins, collapsed multi-column patent tables, and swapped mirror-image drug isomers) that slip straight through standard metadata filters.
4. **Cheminformatics III ([formal-farkas-iis-chembl-curation](domains/cheminformatics/formal-farkas-iis-chembl-curation/)):** Once a closed loop flags a contradiction between overlapping laboratory tables, how do we prove beyond floating-point doubt that a contradiction exists and pinpoint which table is at fault without discarding valid data? Blind database-wide formal verification fails at three walls (`CLM-WS12-RET-01`): `73.39%` open tree branches with zero loops, `25.04%` isolated two-table pairs with an exact `50/50` blame tie, and `16.25%` closed single-patent cliques where mutant columns outnumbering wild-type columns invert majority voting unless pinned to a wild-type reference. Inside three-or-more-assay witness triangles (`58.71%` of cross-paper collisions), smooth statistical fits (least-squares, Huber, and midpoint `L1`) split disagreements `50/50` across two-table molecules and invert error rankings (`0.0%--0.5%` accuracy) under asymmetric potency spans, whereas Hodge-screened exact rational Farkas certificates and integer hitting-set (`MILP` $L_0$) optimization audit all `68,593` rows in `4.32 s` (`37.79x` speedup), pinpoint `100.0%` of rogue hubs, cut molecule-holdout potency error by `57.4%` vs. raw pooling (`24.2%` vs. leverage pruning, saving `2` clean low-overlap spoke assays), and improve all four `Scaffold`/`Butina` `QSAR` benchmarks.
5. **Materials Informatics ([throat-vcg-mof-prescreening](domains/materials-informatics/throat-vcg-mof-prescreening/)):** Metal-organic frameworks (`MOFs`) are crystalline sponges built from metal hubs and organic struts. Decorating struts with sticky chemical side groups helps capture carbon dioxide or methane at low pressure, but extra atoms also make the sponge heavier, trap gas during release, and can suddenly plug the narrow doorways ("window throats") between internal cages. Pricing each side group's crowding cost against total cage volume failed (`CLM-WS09-RET-01`) because doorways plug shut when the main cage is still `83%` empty, while wide-doorway crystals feel zero congestion penalty. Rescaling the crowding budget to doorway size and pairing it with analytical gas-loading and weight physics ranks unseen crystal families with *zero* fitted parameters until `18--47` high-pressure experiments have accumulated (where supervised machine learning takes over), while 3D crystal maps show why tiny rigid side groups block over twice their own volume (`2.21x`) whereas flexible hydrocarbon chains tuck neatly into metal-corner pockets (`0.81x`).
6. **Biophysics ([dyson-schur-floquet-enzyme-nogo](domains/biophysics/dyson-schur-floquet-enzyme-nogo/)):** Many vital enzymes break chemical bonds rapidly on their active site yet stall waiting for a molecular "lid" to open and release the finished product, producing the exact same steady-state reaction curve as an enzyme whose bond-breaking step is genuinely slow. We proved mathematically why gently pulsing the incoming fuel (substrate) concentration fails to tell them apart (`CLM-WS07-RET-01`): because fuel enters only the empty enzyme, fast internal chemistry collapses a multi-step choked enzyme onto the exact dynamic response of a simple two-step enzyme, burying the signal under photon-counting static over `100,000` turnovers. Gently pulsing unlabeled *product* molecules in the background opens a second back-door entry into the active site, cleanly separating product-release-choked enzymes (such as *E. coli* `DHFR`) from slow-chemistry twins in small `10--25`-enzyme microfluidic traps.
7. **Photonics ([nonreciprocal-ep-sum-rule](domains/photonics/nonreciprocal-ep-sum-rule/)):** Magnetic and topological "Weyl" materials act as one-way mirrors for infrared heat, while optical "Exceptional Points" (`EPs`) merge cavities into flat-topped filters. We proved an exact `1/N` area-conservation law showing why combining them for broadband `8--13 um` sky cooling fails (`CLM-WS02-RET-01`): flattening the peak squeezes total bandwidth by `1/N`, causing net heating on a warm-ground vertical wall in full 3D light. Conversely, that exact bandwidth squeeze makes `Zero-EP2` and `Zero-EP3` stacks ideal for `500 K` narrowband thermal diodes and thermophotovoltaics (`90%` window selectivity at `95.4%` one-way contrast).
8. **Structural Biology I ([foldseek-twilight-attrition-benchmark](domains/structural-biology/foldseek-twilight-attrition-benchmark/)):** Ultra-fast 3D protein shape search (`Foldseek`) finds `16.2x` more distant cousins (`< 25%` sequence identity) than sequence search, inspiring hopes of finding ready-made `PFAS`-degrading enzymes or repurposable off-patent FDA drugs. Testing `8,222` alignments showed **`0` out of `7,712`** twilight hits work off the shelf (`CLM-WS04-RET-01`, `CLM-WS05-RET-01`), even with flexing pocket side chains, due to four independent walls. A 4-step pre-filter screens all `8,222` hits in `0.89 s` (`2,494x` faster than brute-force 3D docking).
9. **Structural Biology II ([archaeal-nife4s4-co2r-twilight-boundary](domains/structural-biology/archaeal-nife4s4-co2r-twilight-boundary/)):** Why did structural searches for bulky `PFAS`-degrading enzymes hit `0%` survival, and can 3D search uncover genuine carbon-dioxide-reducing metalloenzymes hidden below `25%` sequence identity? Across `6,577` Foldseek alignments and `58` atomic 3D structures (`30` X-ray crystals, `1` cryo-EM structure, `27` AlphaFold v6 models), `100%` of cross-fold `CATH50` domains (`0/778`), `100%` of structure-only formate dehydrogenase PDB hits (`0/123`), and `17/18` (`94.4%`) of structure-only carbon monoxide dehydrogenase PDB hits (`10` `[4Fe-2S-2O]` hybrid-cluster prismanes pinched below `83.8` degrees + `7` cofactor-less fold decoys) failed (`CLM-WS11-RET-01`). However, `14/18` (`77.8%`) `< 25%` archaeal and metagenomic `[NiFe4S4]` `CdhA`/ferredoxin-clade scaffolds (`11.9%--17.5%` identity, led by sequence-invisible crystal `PDB: 3CF4` and uncultivated `MSBL1` archaeon `AF:A0A133U9R6`, sub-`0.3 A` donor superposition) clear all `3` physical gates (`13.80x` lower `0.40 A` jitter sign-flip rate than surface curvature; `1.000` `ROC-AUC` and `1.000` `PR-AUC` across `25` distinct crystal constructs and `15` out-of-template `< 25%` twilight crystals) by sheltering their oxygen-sensitive `[NiFe4S4]` cluster behind bent hydrophobic gas channels (`1.16--1.40 A` static throats dilated by `~0.25 A` thermal side-chain breathing vs. `0%` straight-line sightlines and `0%` bulky `C6--C8` chains).
10. **Preserved Campaign 2 & Campaign 3 Scout Kills (`campaigns/`):** Pairing mirror-image topological optical stacks (`CLM-WS06-RET-01`) loses to ordinary non-topological graded coatings (`0.686` vs. `0.752` infrared emission); saddle-shaped 3D surface curvature around plastic-eating enzyme active sites (`CLM-WS10-RET-01`) flips sign in `47.6%` of `42` crystal structures under a `2 A` patch shift (`p = 0.86`); and non-Hermitian `EP2` photonic `MOF` gas sensors fail across all `3,291` crystals (`CLM-WS13-RET-01`) because a single standard resonant `MOF` mirror already hits the exact passive quantum sensitivity limit while `1--5 nm` film roughness degrades `EP2` dark-null contrast by `20x--38x` relative to a non-EP two-bounce `MOF` mirror.

***

## Catalog by Scientific Realm (`domains/`)

Each domain study below is structured as a standalone Technical Note capsule (with `report.pdf`, `zenodo.json`, and self-contained verification scripts/datasets), while [`10.5281/zenodo.24641734`](https://doi.org/10.5281/zenodo.24641734) indexes the overarching cross-domain repository archive:

| Scientific Realm | Study Capsule | Standalone Technical Report | Zenodo Technical Note | Key Verified Claims & Datasets |
| :--- | :--- | :--- | :--- | :--- |
| **Condensed Matter** | [superionic-shot-noise-tur/](domains/condensed-matter/superionic-shot-noise-tur/) | [report.pdf](domains/condensed-matter/superionic-shot-noise-tur/report.pdf) (20 pp) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24651457.svg)](https://doi.org/10.5281/zenodo.24651457) | Exact string-parity theorem ($W\mathbf{1}=\mathbf{0}$), $F_{\mathrm{HF}} \to m_{\max}$, `+819.3%` Floquet GB rescue, `37.1 mK` nanopore bound (`CLM-WS01-01`, `CLM-WS01-02`, `CLM-WS01-RET-01`) |
| **Cheminformatics** | [zero-fluorine-electrolyte-cliffs/](domains/cheminformatics/zero-fluorine-electrolyte-cliffs/) | [report.pdf](domains/cheminformatics/zero-fluorine-electrolyte-cliffs/report.pdf) (21 pp) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24651455.svg)](https://doi.org/10.5281/zenodo.24651455) | `48` protocol-locked `1.0 M LiFSI` cliffs (`22` at `0% F`), `6`-ring `1,3-diether` sweet spot ($q \le 0.0324$), [pfas_free_candidate_dossier.csv](domains/cheminformatics/zero-fluorine-electrolyte-cliffs/pfas_free_candidate_dossier.csv) (`CLM-WS03-01`, `CLM-WS03-02`, `CLM-WS03-RET-01`) |
| **Cheminformatics** | [bipartite-hodge-chembl-curation/](domains/cheminformatics/bipartite-hodge-chembl-curation/) | [report.pdf](domains/cheminformatics/bipartite-hodge-chembl-curation/report.pdf) (24 pp) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24683693.svg)](https://doi.org/10.5281/zenodo.24683693) | Tarjan block Hodge split, `98.04%` `ChEMBL_37` star-forest sparsity, `89.78%` false-cliff removal, `171` LR2024-leaking collisions in [forensic_collision_catalog.csv](domains/cheminformatics/bipartite-hodge-chembl-curation/forensic_collision_catalog.csv) (`CLM-WS08-01`, `CLM-WS08-02`, `CLM-WS08-RET-01`) |
| **Cheminformatics** | [formal-farkas-iis-chembl-curation/](domains/cheminformatics/formal-farkas-iis-chembl-curation/) | [report.pdf](domains/cheminformatics/formal-farkas-iis-chembl-curation/report.pdf) (24 pp) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24704810.svg)](https://doi.org/10.5281/zenodo.24704810) | Exact rational Farkas `IIS` (`237/237` in [iis_certificate_catalog.csv](domains/cheminformatics/formal-farkas-iis-chembl-curation/iis_certificate_catalog.csv)), `37.79x` articulation-union `MILP` $L_0$, `100.0%` witness-triangle hub recovery vs. `<= 0.5%` convex RMS, `-57.4%` LOMO MAE (`CLM-WS12-01`, `CLM-WS12-02`, `CLM-WS12-RET-01`) |
| **Materials Informatics** | [throat-vcg-mof-prescreening/](domains/materials-informatics/throat-vcg-mof-prescreening/) | [report.pdf](domains/materials-informatics/throat-vcg-mof-prescreening/report.pdf) (22 pp) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24683719.svg)](https://doi.org/10.5281/zenodo.24683719) | $(\mathrm{PLD}_0/\mathrm{LCD}_0)^3$ choking & Slack Dead-Zone, Connolly `2.21x` vs. ortho-tucking `0.81x`, `+0.6982` `S_VCG,phys` across `hMOF` + `CoRE-MOF`, `HistGBDT` $N^*_{\mathrm{cross}} = 17.6\text{--}46.6$ (`CLM-WS09-01`, `CLM-WS09-02`, `CLM-WS09-RET-01`) |
| **Biophysics** | [dyson-schur-floquet-enzyme-nogo/](domains/biophysics/dyson-schur-floquet-enzyme-nogo/) | [report.pdf](domains/biophysics/dyson-schur-floquet-enzyme-nogo/report.pdf) (26 pp) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24683681.svg)](https://doi.org/10.5281/zenodo.24683681) | Rank-`1` Dyson factorization + two-sided Schur collapse (`SNR_2w <= 0.55`, `SNR_1w <= 2.06`), Cleland `[P](t)` escape (`DHFR` `SNR = 19.86`, `1.0000` `FRET` `ROC-AUC`) (`CLM-WS07-01`, `CLM-WS07-02`, `CLM-WS07-RET-01`) |
| **Photonics** | [nonreciprocal-ep-sum-rule/](domains/photonics/nonreciprocal-ep-sum-rule/) | [report.pdf](domains/photonics/nonreciprocal-ep-sum-rule/report.pdf) (23 pp) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24651464.svg)](https://doi.org/10.5281/zenodo.24651464) | Exact $(2\pi/N)\gamma_N$ `Zero-EP_N` area law, $\mathrm{SU}(1,1)$ Mobius contrast (`0.9544`), 3D Berreman cooling no-go vs. `500 K` narrowband rectifier (`CLM-WS02-01`, `CLM-WS02-02`, `CLM-WS02-RET-01`) |
| **Structural Biology** | [foldseek-twilight-attrition-benchmark/](domains/structural-biology/foldseek-twilight-attrition-benchmark/) | [report.pdf](domains/structural-biology/foldseek-twilight-attrition-benchmark/report.pdf) (20 pp) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24651468.svg)](https://doi.org/10.5281/zenodo.24651468) | Exact $\mathrm{SO}(3)$ $4\sigma_3$ chiral gap, `16.21x` `< 25%` recall vs. `0 / 7,712` survival across 4 walls, `0.9778` de-rep `ROC-AUC`, `2,494x` pre-filter (`CLM-WS0405-01`, `CLM-WS0405-02`, `CLM-WS04-RET-01`, `CLM-WS05-RET-01`) |
| **Structural Biology** | [archaeal-nife4s4-co2r-twilight-boundary/](domains/structural-biology/archaeal-nife4s4-co2r-twilight-boundary/) | [report.pdf](domains/structural-biology/archaeal-nife4s4-co2r-twilight-boundary/report.pdf) (23 pp) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24721729.svg)](https://doi.org/10.5281/zenodo.24721729) | $\theta_{\mathrm{crit}} = 83.844^\circ$ chelate pinch (`10` `HCP` prismanes + `7` decoys fail), `14/18` `< 25%` archaeal `[NiFe4S4]` survivors ([archaeal_nife4s4_mining_catalog.csv](domains/structural-biology/archaeal-nife4s4-co2r-twilight-boundary/archaeal_nife4s4_mining_catalog.csv)), `0.50 A` curved-tunnel rescue, `1.000` crystal `ROC-AUC` (`CLM-WS11-01`, `CLM-WS11-02`, `CLM-WS11-RET-01`) |

***

## Quick Start (`< 60 s` Verification: Full Archive or Per-Domain)

Install either the full cross-domain suite (`requirements/all.txt`) or only the lightweight dependencies for a specific realm (`requirements/core.txt` for `condensed-matter`, `photonics`, and `biophysics`; `requirements/materials-informatics.txt`; `requirements/cheminformatics.txt`; or `requirements/structural-biology.txt`):

```bash
python3 -m venv .venv
source .venv/bin/activate

# Option A: Verify the entire archive across all 6 realms / 9 domain capsules (< 2 s)
pip install -r requirements/all.txt
python3 -B run_smoke_tests.py

# Option B: Verify a single scientific realm with minimal dependencies
pip install -r requirements/core.txt
python3 -B run_smoke_tests.py --domain biophysics
```

***

## Directory Layout

```text
.
├── .zenodo.json                 # Zenodo archival metadata (ORCID + MIT)
├── CITATION.cff                 # GitHub / Zenodo citation metadata
├── LICENSE                      # MIT License (code)
├── .licenses/                   # Third-party database & dataset license attributions
├── pyproject.toml               # Modular core + per-domain optional extras
├── requirements/                # core.txt, materials-informatics.txt, biophysics.txt, cheminformatics.txt, structural-biology.txt, all.txt
├── src/                         # Shared runtime watchdog & thread-cap helpers (runtime_guard.py)
├── run_smoke_tests.py           # < 2 s verification suite (full archive or --domain <realm>)
├── ledger/                      # 31-claim ledger (CLAIMS.md + claims.json, incl. 13 RETRACTED)
├── campaigns/
│   ├── 2026-11-openalex-structural-holes/     # Campaign 1 tournament JSONs + 5 Wave-1 scout capsules (sbx_01..05)
│   ├── 2026-11-serendipity-convergences/      # Campaign 2 serendipity JSON + 5 Wave-1 scout capsules (sbx_06..10)
│   └── 2026-11-campaign3-triadic-holes/       # Campaign 3 triadic JSONs + 3 Wave-1 scout capsules (sbx_11..13)
└── domains/
    ├── condensed-matter/superionic-shot-noise-tur/
    ├── cheminformatics/
    │   ├── zero-fluorine-electrolyte-cliffs/
    │   ├── bipartite-hodge-chembl-curation/
    │   └── formal-farkas-iis-chembl-curation/
    ├── materials-informatics/throat-vcg-mof-prescreening/
    ├── biophysics/dyson-schur-floquet-enzyme-nogo/
    ├── photonics/nonreciprocal-ep-sum-rule/
    └── structural-biology/
        ├── foldseek-twilight-attrition-benchmark/
        └── archaeal-nife4s4-co2r-twilight-boundary/
```

***

## License

Source code in this archive is released under the [MIT License](LICENSE). Numerical JSON datasets, Claim Ledger, and technical reports are provided under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), with upstream public database licenses documented in [.licenses/third_party_attributions.md](.licenses/third_party_attributions.md).
