# Superionic Shot Noise, Exact String-Parity Theorem & Nanopore Observability

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24651457.svg)](https://doi.org/10.5281/zenodo.24651457)

**Scientific Realm:** Condensed Matter & Solid-State Ionics (`domains/condensed-matter/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.24651457`](https://doi.org/10.5281/zenodo.24651457) | `v1.0.0` Record [`10.5281/zenodo.24651459`](https://zenodo.org/records/24651459)  
**Standalone Technical Report:** [report.pdf](report.pdf) (`20` pages, `101` synced macros, `35` references)  
**Ledger Claims:** `CLM-WS01-01` (`PROVEN_ANALYTIC`), `CLM-WS01-02` (`CAVEATED`), `CLM-WS01-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** Next-generation solid-state batteries replace flammable liquid electrolytes with ceramic crystals through which lithium ions hop from site to site. In ordinary solids, ions hop one at a time like solo pedestrians ($m = 1$). In the fastest "superionic" ceramics, however, several ions slide forward together like linked train cars ($m = 2, 3, 4$), lowering the energy barrier to motion. Standard electrical impedance tests cannot tell solo hopping apart from train-car hopping: two crystals with the same overall conductivity look identical under ordinary alternating-current measurements. Previously, proving train-car motion required nuclear reactors or magnetic-resonance experiments to track labeled atoms across millimeter-sized pellets.

**What failed and what worked.** We asked whether the tiny crackle of electrical current under an applied voltage ("shot noise") can count how many ions move together ($m$) using purely electrical wires. On millimeter-thick polycrystalline battery pellets, two obstacles killed the naive measurement (`CLM-WS01-RET-01`): resistive crystal grain boundaries acted like tollbooths that backed up traffic and muffled the noise under direct current (DC), while spreading a safe voltage across thousands of atomic layers diluted the push per hop below thermal static. However, we proved mathematically and verified in computer simulations that driving an ultrathin nanoscale crystal ($15\text{--}30\text{ nm}$ thick) with a fast, zero-average alternating voltage unjams the grain-boundary pile-up and causes high-frequency current noise to count the exact number of linked ions ($m = 3$ or $4$).

**Why it matters.** Combining exact probability theorems with device heat-transfer and amplifier calculations provides both an honest "no-go" warning for bulk pellets and a practical blueprint for nanoscale solid-electrolyte diagnostic pores that read out cooperative ion-train length in milliseconds without overheating the crystal.

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (with Plain-Language Summary, proofs, tables, and figures).
- `CHARTER.md` & `REPORT.md`: Stream hypothesis charter, kill-test criteria, and Markdown verification report.
- `01_derive.py` (`01_derive.json`): Exact multi-lane cyclic run-boundary parity theorem ($W\mathbf{1}=\mathbf{0}$), hypergeometric string expectations, and 3D Kohlrausch supertemperature theorem.
- `02_solve.py` (`02_solve.json`): 55-digit `mpmath` cumulants vs. continuous-time Gillespie KMC across $m = 1\dots 4$ at matched $D_\sigma = 5/9$.
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): Soft-Coulomb repulsion, zero-mean Floquet grain-boundary unjamming (`+819.3%`), and nanopore/flared-via radiometer SNR (`LGPS`, `Li6PS5Cl`, `LLZO`).
- `04_figures.py` & `figures/`: 300-DPI publication figures.

```bash
# Run domain-isolated smoke check from repository root:
python3 -B run_smoke_tests.py --domain condensed-matter
```
