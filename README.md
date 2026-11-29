# Cross-Disciplinary Science Exploration: Open Reproducibility Archive (`v1.0.0`)

[![Domain Smoke Tests](https://github.com/claytonconway/science-exploration-reproducibility/actions/workflows/smoke.yml/badge.svg)](https://github.com/claytonconway/science-exploration-reproducibility/actions/workflows/smoke.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24641734.svg)](https://doi.org/10.5281/zenodo.24641734)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An open, domain-organized, self-verifying computational research archive containing executable verification scripts, deterministic JSON datasets, a permanent Claim Ledger (preserving falsified dead ends alongside verified theorems), and standalone technical reports with **Plain-Language Summaries** across **Condensed Matter**, **Cheminformatics**, **Photonics**, and **Structural Biology**.

***

## Transparency & Verification Standard

This archive is produced through a **human-directed, AI-assisted falsification-first symbolic and numerical workflow** designed so that nothing relies on credentials or authority:

- **Falsify first, promote second:** Every exploration begins as a disposable fast-falsification scout (`campaigns/`) tasked with breaking its own headline hypothesis against matched negative controls before any formal derivation or report is written.
- **Self-verifying proofs & dual solvers:** Every analytical theorem and numerical table in `domains/` is backed by executable Python, `SymPy`, `NumPy`/`SciPy`, 55-digit `mpmath`, `RDKit`, and `BioPython` scripts with independent solver cross-checks and un-clamped conservation residuals logged in `results.json`.
- **Permanent negative-result memory:** The [Claim Ledger](ledger/CLAIMS.md) (`ledger/claims.json`) permanently preserves **retracted / falsified claims (`RETRACTED`)** and their quantitative root causes so others never waste time repeating dead ends.
- **Plain-Language Accessibility:** Every technical report begins on Page 2 with a jargon-free **Plain-Language Summary** explaining what question was asked, what failed, what worked, and why it matters.

Independent scrutiny, reproduction, issue reports, and reuse of any solver or dataset are warmly welcomed.

***

## Plain-Language Guide to the Archive

1. **Condensed Matter ([superionic-shot-noise-tur](domains/condensed-matter/superionic-shot-noise-tur/)):** In the fastest ceramic battery electrolytes, lithium ions slide forward together like linked train cars (`3--4` at a time) rather than hopping one by one, yet ordinary electrical impedance tests cannot tell the difference. Naive DC noise tests on thick battery pellets fail because crystal grain boundaries act like tollbooths that back up traffic and muffle the signal (`CLM-WS01-RET-01`). Driving an ultrathin `15--30 nm` nanoscale pore with a fast alternating voltage unjams the traffic pile-up so high-frequency current crackle ("shot noise") counts the exact ion-train length in milliseconds without overheating the crystal.
2. **Cheminformatics ([zero-fluorine-electrolyte-cliffs](domains/cheminformatics/zero-fluorine-electrolyte-cliffs/)):** High-energy "anode-free" lithium batteries normally rely on fluorinated solvents (`PFAS`) to stay stable. Auditing public battery tables showed that merging data from different lab protocols creates fake single-atom "breakthroughs" (`CLM-WS03-RET-01`), and uncovered `76` placeholder rows in an active-learning archive. Within strictly matched `1.0 M LiFSI` cells, lengthening a fluorine-free ether's bridge between two oxygen atoms by one carbon (`5`-ring glyme to `6`-ring `1,3-diether`) loosens its grip on `Li+` just enough to protect the cell, pointing to eight PFAS-free solvent candidates led by `1-ethoxy-3-methoxypropane`.
3. **Photonics ([nonreciprocal-ep-sum-rule](domains/photonics/nonreciprocal-ep-sum-rule/)):** Magnetic and topological "Weyl" materials act as one-way mirrors for infrared heat, while optical "Exceptional Points" (EPs) merge cavities into flat-topped filters. We proved an exact `1/N` area-conservation law showing why combining them for broadband `8--13 um` sky cooling fails (`CLM-WS02-RET-01`): flattening the peak squeezes total bandwidth by `1/N`, causing net heating on a warm-ground vertical wall in full 3D light. Conversely, that exact bandwidth squeeze makes `Zero-EP2` and `Zero-EP3` stacks ideal for `500 K` narrowband thermal diodes and thermophotovoltaics (`90%` window selectivity at `95.4%` one-way contrast).
4. **Structural Biology ([foldseek-twilight-attrition-benchmark](domains/structural-biology/foldseek-twilight-attrition-benchmark/)):** Ultra-fast 3D protein shape search (`Foldseek`) finds `16.2x` more distant cousins (`< 25%` sequence identity) than sequence search, inspiring hopes of finding ready-made `PFAS`-degrading enzymes or repurposable off-patent FDA drugs. Testing `8,222` alignments showed **`0` out of `7,712`** twilight hits work off the shelf (`CLM-WS04-RET-01`, `CLM-WS05-RET-01`), even with flexing pocket side chains, due to four independent walls (cluster holo masking/off-site domains, tight caps co-evolving with fluoride cages, lost drug contacts below `15%` identity, and human toxicity / bacterial membrane `eNTRy` rules). A 4-step pre-filter screens all `8,222` hits in `0.89 s` (`2,494x` faster than brute-force 3D docking).

***

## Catalog by Scientific Realm (`domains/`)

Each domain study below is archived as its own **standalone Zenodo Technical Note** (with an inline browser PDF preview, study-specific metadata, and a self-contained `<study-slug>-capsule.zip`), while [`10.5281/zenodo.24641734`](https://doi.org/10.5281/zenodo.24641734) indexes the overarching cross-domain repository snapshot:

| Scientific Realm | Study Capsule | Standalone Technical Report | Zenodo Technical Note DOI | Key Verified Claims & Datasets |
| :--- | :--- | :--- | :--- | :--- |
| **Condensed Matter** | [superionic-shot-noise-tur/](domains/condensed-matter/superionic-shot-noise-tur/) | [report.pdf](domains/condensed-matter/superionic-shot-noise-tur/report.pdf) (20 pp) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24651457.svg)](https://doi.org/10.5281/zenodo.24651457) | Exact string-parity theorem ($W\mathbf{1}=\mathbf{0}$), $F_{\mathrm{HF}} \to m_{\max}$, `+819.3%` Floquet GB rescue, `37.1 mK` nanopore bound (`CLM-WS01-01`, `CLM-WS01-02`, `CLM-WS01-RET-01`) |
| **Cheminformatics** | [zero-fluorine-electrolyte-cliffs/](domains/cheminformatics/zero-fluorine-electrolyte-cliffs/) | [report.pdf](domains/cheminformatics/zero-fluorine-electrolyte-cliffs/report.pdf) (21 pp) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24651455.svg)](https://doi.org/10.5281/zenodo.24651455) | `48` protocol-locked `1.0 M LiFSI` cliffs (`22` at `0% F`), `6`-ring `1,3-diether` sweet spot ($q \le 0.0324$), [pfas_free_candidate_dossier.csv](domains/cheminformatics/zero-fluorine-electrolyte-cliffs/pfas_free_candidate_dossier.csv) (`CLM-WS03-01`, `CLM-WS03-02`, `CLM-WS03-RET-01`) |
| **Photonics** | [nonreciprocal-ep-sum-rule/](domains/photonics/nonreciprocal-ep-sum-rule/) | [report.pdf](domains/photonics/nonreciprocal-ep-sum-rule/report.pdf) (23 pp) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24651464.svg)](https://doi.org/10.5281/zenodo.24651464) | Exact $(2\pi/N)\gamma_N$ `Zero-EP_N` area law, $\mathrm{SU}(1,1)$ Mobius contrast (`0.9544`), 3D Berreman cooling no-go vs. `500 K` narrowband rectifier (`CLM-WS02-01`, `CLM-WS02-02`, `CLM-WS02-RET-01`) |
| **Structural Biology** | [foldseek-twilight-attrition-benchmark/](domains/structural-biology/foldseek-twilight-attrition-benchmark/) | [report.pdf](domains/structural-biology/foldseek-twilight-attrition-benchmark/report.pdf) (20 pp) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24651468.svg)](https://doi.org/10.5281/zenodo.24651468) | Exact $\mathrm{SO}(3)$ $4\sigma_3$ chiral gap, `16.21x` `< 25%` recall vs. `0 / 7,712` survival across 4 walls, `0.9778` de-rep ROC-AUC, `2,494x` pre-filter (`CLM-WS0405-01`, `CLM-WS0405-02`, `CLM-WS04-RET-01`, `CLM-WS05-RET-01`) |

***

## Quick Start (`< 60 s` Verification: Full Archive or Per-Domain)

Install either the full cross-domain suite (`requirements/all.txt`) or only the lightweight dependencies for a specific realm (`requirements/core.txt` for `condensed-matter` and `photonics`; `requirements/cheminformatics.txt`; or `requirements/structural-biology.txt`):

```bash
python3 -m venv .venv
source .venv/bin/activate

# Option A: Verify the entire archive across all 4 realms (< 2 s)
pip install -r requirements/all.txt
python3 -B run_smoke_tests.py

# Option B: Verify a single scientific realm with minimal dependencies
pip install -r requirements/core.txt
python3 -B run_smoke_tests.py --domain photonics
```

***

## Directory Layout

```text
.
├── .zenodo.json                 # Zenodo v1.0.0 archival metadata (ORCID + MIT)
├── CITATION.cff                 # GitHub / Zenodo citation metadata
├── LICENSE                      # MIT License (code)
├── .licenses/                   # Third-party database & dataset license attributions
├── pyproject.toml               # Modular core + per-domain optional extras
├── requirements/                # core.txt, cheminformatics.txt, structural-biology.txt, all.txt
├── run_smoke_tests.py           # < 2 s verification suite (full archive or --domain <realm>)
├── ledger/                      # 13-claim ledger (CLAIMS.md + claims.json, incl. 5 RETRACTED)
├── campaigns/
│   └── 2026-11-openalex-structural-holes/   # Frozen tournament JSONs + 5 Wave-1 scout capsules
└── domains/
    ├── condensed-matter/superionic-shot-noise-tur/
    ├── cheminformatics/zero-fluorine-electrolyte-cliffs/
    ├── photonics/nonreciprocal-ep-sum-rule/
    └── structural-biology/foldseek-twilight-attrition-benchmark/
```

***

## License

Source code in this archive is released under the [MIT License](LICENSE). Numerical JSON datasets, Claim Ledger, and technical reports are provided under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), with upstream public database licenses documented in [.licenses/third_party_attributions.md](.licenses/third_party_attributions.md).
