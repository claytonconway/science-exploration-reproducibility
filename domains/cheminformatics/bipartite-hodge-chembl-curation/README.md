# Bipartite Graph Hodge Curation, Star-Forest Sparsity & Metadata-Free Collision Forensics in ChEMBL

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24683693.svg)](https://doi.org/10.5281/zenodo.24683693)

**Scientific Realm:** Cheminformatics & Bioactivity Curation (`domains/cheminformatics/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.24683693`](https://doi.org/10.5281/zenodo.24683693) | `v2.0.0` Record [`10.5281/zenodo.24683694`](https://zenodo.org/records/24683694)  
**Standalone Technical Report:** [report.pdf](report.pdf) (`24` pages, `184` synced macros, `46` references)  
**Forensic Audit Catalog:** [forensic_collision_catalog.csv](forensic_collision_catalog.csv) (`683` cyclic multi-anchor assay pairs)  
**Ledger Claims:** `CLM-WS08-01` (`PROVEN_ANALYTIC`), `CLM-WS08-02` (`CAVEATED`), `CLM-WS08-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** Modern drug discovery and battery design rely on public databases like `ChEMBL` that compile tens of thousands of chemical measurements from thousands of papers and patents. Because different laboratories use slightly different cell lines, buffers, and readouts, the same molecule measured in two labs often differs by three- to six-fold in reported potency. Merging tables naively creates fake single-atom "activity cliffs" that mislead machine-learning models, whereas strict text-metadata filtering throws away cross-paper overlap and still misses unannotated database curation mistakes.

**What failed and what worked.** Researchers hoped that loop-based network alignment (canceling out constant lab-to-lab offsets around closed rings of shared reference molecules) could stitch thousands of separate assays together and double the number of valid cross-lab comparisons. Auditing `202.9 million` cross-assay molecule pairs across `12` `ChEMBL_37` drug-target cohorts and `2` battery-electrolyte cohorts proved why that `2x` shortcut fails (`CLM-WS08-RET-01`): over `98%` of public assays connect like isolated spokes on a wheel (sharing zero or at most one reference compound, where loop cross-checking goes completely blind and noise doubles), expanding valid cross-scaffold comparisons by only `+3.4%`. Within the overlapping hubs where closed loops *do* exist (`683` audited assay pairs), however, checking whether potency differences sum to zero around each loop strips `89.8%` of fake cross-lab cliffs without reading a word of assay text, exposes `171` severe database mix-ups (wrong target proteins, collapsed multi-column patent tables, and swapped mirror-image drug isomers) that slip `100%` through standard metadata filters, and rescues multi-assay machine-learning accuracy.

**Why it matters.** Network loop checking is a fast, metadata-free forensic quality-control tool rather than a `2x` data-expansion shortcut: automatically catching hidden patent and ontology mix-ups inside multi-anchor hubs while warning modelers never to trust single-anchor cross-lab bridges.

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (`24` pages, Plain-Language Summary, proofs, forensic audit, and `QSAR` benchmarks).
- `forensic_collision_catalog.csv` & `forensic_collision_catalog.json`: Complete `683`-pair cyclic assay audit catalog across `12` `ChEMBL_37` cohorts.
- `CHARTER.md`, `REPORT.md` & `LICENSE_NOTICES.md`: Stream hypothesis charter, verification report, and `CC BY-SA 3.0` / `MIT` attributions.
- `01_derive.py` (`01_derive.json`): Exact `SymPy` + `55`-digit `mpmath` proofs of Tarjan block decoupling, `K = 1` bridge variance doubling, precision-weighted Cochran's $Q$, Leave-Subset-Out leverage, and slope-compression curl.
- `02_solve.py` (`02_solve.json`): `14`-cohort topological census, zero-leakage Leave-Pair-Out cliff suppression, and `683`-pair `ChEMBL_37` forensic collision classification vs. Landrum--Riniker (`2024`).
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): Dynamic-range slope compression, `IRLS` Huber anchor-outlier robustness (`77.94%--79.45%` bias cut), censored `>`/`<` cliffs, and `Scaffold`/`Butina` `QSAR` + `100`-permutation `Y`-randomization.
- `04_figures.py` & `figures/`: `300 DPI` publication figures.

```bash
# Run domain-isolated smoke check from repository root:
python3 -B run_smoke_tests.py --domain cheminformatics
```
