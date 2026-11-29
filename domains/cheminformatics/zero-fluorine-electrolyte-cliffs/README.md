# Protocol-Locked MMPA, 3D Li+-Chelate Ring-Expansion Cliffs & PFAS-Free Battery Solvents

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24651455.svg)](https://doi.org/10.5281/zenodo.24651455)

**Scientific Realm:** Cheminformatics & Energy Materials (`domains/cheminformatics/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.24651455`](https://doi.org/10.5281/zenodo.24651455) | `v1.0.0` Record [`10.5281/zenodo.24651456`](https://zenodo.org/records/24651456)  
**Standalone Technical Report:** [report.pdf](report.pdf) (`21` pages, `112` synced macros, `37` references)  
**Candidate Dataset:** [pfas_free_candidate_dossier.csv](pfas_free_candidate_dossier.csv)  
**Ledger Claims:** `CLM-WS03-01` (`PROVEN_ANALYTIC`), `CLM-WS03-02` (`CAVEATED`), `CLM-WS03-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** "Anode-free" lithium batteries store substantially more energy per kilogram by eliminating excess metallic lithium foil at assembly. However, liquid battery solvents tend to react with freshly plated lithium and drain the cell within a few dozen cycles. Today's best solvents prevent this by adding fluorine atoms, which face growing environmental restrictions as persistent "forever chemicals" (`PFAS`). Designing fluorine-free (`0% F`) replacements is difficult because battery liquids exhibit sharp "property cliffs": moving a single carbon or oxygen atom inside a solvent molecule can flip cell retention from `70%` to below `10%`, while global 1D descriptors like molecular weight and oxygen-to-carbon ratio remain identical.

**What failed and what worked.** Auditing three public battery-electrolyte datasets uncovered two major data traps: merging results across papers with different salts or charging currents creates illusory single-atom "cliffs," `100%` of which vanish once protocols are locked (`CLM-WS03-RET-01`); and one active-learning archive contained `76` virtual-space placeholder copies alongside real measurements. Within strictly protocol-locked `1.0 M LiFSI` coin cells, `48` genuine soluble cliffs survived (`22` at `0% F`). 3D $[\mathrm{Li(solvent)}]^+$ modeling revealed why: `5`-membered `1,2-glyme` rings grip $\mathrm{Li^+}$ too tightly (`1.76 kcal/mol` strain), whereas adding one carbon spacer (`1,3-diethers`, `6`-membered chelate ring, $96.17^\circ$ bite angle, `5.14 kcal/mol` pinch strain) loosens solvent binding just enough to promote anion-rich protective interphases, before wider $\ge 7$-membered rings turn over.

**Why it matters.** Incorporating 3D lithium-chelation geometry and antisymmetric Matched Molecular Pair kernels rescues out-of-fold cliff prediction on unseen molecular clusters and ranks eight fluorine-free `1,3-diethers` (led by `1-ethoxy-3-methoxypropane`) at the top of an 18-molecule candidate screen.

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (with Plain-Language Summary, proofs, ablations, and candidate dossier).
- `pfas_free_candidate_dossier.csv`: Top PFAS-free (`0% F`) solvent candidates with calibrated boiling/flash points, `SA` scores, and bootstrap `95%` intervals.
- `CHARTER.md` & `REPORT.md`: Stream hypothesis charter and Markdown verification report.
- `01_derive.py` (`01_derive.json`): Exact `RWMol` single-cut reconstruction identity (`529/529` MMPs), spacer partition $R_{\mathrm{chel}} = k_{\mathrm{top}} + 3$, 1D descriptor degeneracy across `321` regioisomers, and forensic active-learning audit.
- `02_solve.py` (`02_solve.json`): Conformer-pre-screened 3D $[\mathrm{Li(solvent)}]^+$ coordination mechanics and nested 10-model `GroupKFold` QSAR ablations.
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): Disjoint molecule-level FDR tests ($q \le 0.0324$), solubility-wall decomposition, and 6-gate PFAS-free candidate screening.
- `04_figures.py` & `figures/`: 300-DPI publication figures.

```bash
# Run domain-isolated smoke check from repository root:
python3 -B run_smoke_tests.py --domain cheminformatics
```
