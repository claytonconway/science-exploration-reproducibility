# Throat-Scaled Clarke--Groves Pre-Screening, Connolly vs. Ortho-Tucking Volume Laws & Scarce-Label Crossover in MOFs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24683719.svg)](https://doi.org/10.5281/zenodo.24683719)

**Scientific Realm:** Materials Informatics & Porous Sorbents (`domains/materials-informatics/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.24683719`](https://doi.org/10.5281/zenodo.24683719) | `v2.0.0` Record [`10.5281/zenodo.24683720`](https://zenodo.org/records/24683720)  
**Standalone Technical Report:** [report.pdf](report.pdf) (`22` pages, `273` synced macros, `49` references)  
**Ledger Claims:** `CLM-WS09-01` (`PROVEN_ANALYTIC`), `CLM-WS09-02` (`CAVEATED`), `CLM-WS09-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** Metal-organic frameworks (`MOFs`) are crystalline molecular sponges assembled from metal hubs and organic struts. Chemists decorate those struts with sticky chemical side groups (such as fluoro, hydroxyl, amino, or hydrocarbon chains) to help the crystal grab carbon dioxide, methane, or xenon at low pressure. Yet adding side groups creates a crowding dilemma: extra atoms make the sponge heavier, shrink internal storage space, trap gas during low-pressure release, and can abruptly plug the narrow doorways ("window throats") through which gas molecules enter. How can we rank thousands of candidate side-group modifications across new crystal architectures *before* running any expensive high-pressure simulations or syntheses?

**What failed and what worked.** Pricing each side group's crowding cost against total internal cage volume using an economic auction rule (Clarke--Groves shadow pricing) failed (`CLM-WS09-RET-01`) for two physical reasons: first, gas transport chokes at the narrowest window doorway when the main cage is still over `83%` empty (`16.57%` median bulk occupancy); second, in wide-doorway crystals (`80%--90%` of wide pores), side groups never crowd the doorway at all, so pure auction pricing charges zero penalty and misses steady weight addition and gas over-binding. Rescaling the crowding budget by the cube of the doorway-to-cage ratio $(\mathrm{PLD}_0 / \mathrm{LCD}_0)^3$ and pairing it with analytical two-pressure gas-loading and weight physics solves both regimes using *zero* fitted parameters, outperforming dilute-affinity and `1`-parameter linear baselines across `72` simulated crystal families and `21` experimentally synthesized crystal families until `18--47` high-pressure measurements have accumulated. Direct 3D atomic-grid maps further explain why tiny rigid fluoro and hydroxyl groups block over twice their own atomic volume (`2.21x`), whereas flexible hydrocarbon chains tuck neatly into metal-corner crevices (`0.81x` apparent Helium exclusion).

**Why it matters.** Doorway-scaled physical shadow pricing gives materials scientists an instant, zero-training-label cold-start filter across unseen crystal families, while pinpointing the exact data budget (`18--47` high-pressure labels) where screening should hand off to supervised machine learning.

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (`22` pages, Plain-Language Summary, proofs, `hMOF` + `CoRE-MOF 2019` benchmarks, and `HistGBDT` crossover).
- `CHARTER.md`, `REPORT.md` & `LICENSE_NOTICES.md`: Stream hypothesis charter, verification report, and `CC-BY 4.0` (`MOFX-DB` / `ARC-MOF`) attributions.
- `01_derive.py` (`01_derive.json`): Exact `SymPy` + `55`-digit `mpmath` + `3`-solver (`DP` / `BnB` / `HiGHS MILP`) proofs of Clarke--Groves pivot optimality, Slack Dead-Zone, $(\mathrm{PLD}_0/\mathrm{LCD}_0)^3$ choking, cross-scaffold `OLS` attenuation, and Connolly shell amplification vs. corner ortho-tucking.
- `02_solve.py` (`02_solve.json`): `3,291`-crystal `hMOF` (`72` families) and `28`-crystal deduplicated `CoRE-MOF 2019` / `ARC-MOF DB12` (`21` families) cross-scaffold & dilute-to-dense benchmarks.
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): Non-`pcu` topology holdout, Slack Dead-Zone decomposition, `12`-feature `HistGBDT` / `GP` / `RF` / `Ridge` sample-complexity crossover, and `72^3` periodic `IRMOF-1` `.cif` Connolly + Helium-Widom integration.
- `04_figures.py`, `figures/` & `data/`: `300 DPI` publication figures and cached crystallographic datasets.

```bash
# Run domain-isolated smoke check from repository root:
python3 -B run_smoke_tests.py --domain materials-informatics
```
