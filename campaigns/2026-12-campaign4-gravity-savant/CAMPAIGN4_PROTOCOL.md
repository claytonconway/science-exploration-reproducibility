# Campaign 4 Protocol: Gravity White-Space Discovery & Dual-Family Verification (`subq-savant`)

**Campaign ID:** `2026-12-campaign4-gravity-savant`  
**Workspace:** `science-exploration` (unified multi-realm Control Tower; cross-collides with `poincare-sphere` via read-only `extra_repos`)  
**Execution Mode:** Mode A (Serial Control Tower dispatching isolated fresh-context `self` workers; atomic verification & git commit after every session)  
**Target Realm:** `reproducibility/domains/gravity/<study-slug>/`  
**Lane / Track Allocation:** `WS-14`..`WS-19` (`sandbox/sbx_14_*`..`sbx_19_*`), graduating to `streams/ws_1X_*` and `papers/track10_*`..`track12_*`

***

## 1. Three Isolated Gravity Pillars

1. **Pillar 1 (`C4-P1`, `WS-14` / `WS-15`):** Strong-Field Black Hole Perturbation Theory, QNM Spectral Instability (Pseudospectra), Nonlinear Ringdown & Wave-Optics GW Lensing.
2. **Pillar 2 (`C4-P2`, `WS-16` / `WS-17`):** Tabletop Quantum-Gravity Interfaces, BMV Gravitational Entanglement, Optomechanical Force/Collapse Bounds & Analogue Horizons.
3. **Pillar 3 (`C4-P3`, `WS-18` / `WS-19`):** Modified / Geometric / Topological Gravity, EFT Positivity & Causality Bounds, Screening Breakdowns & Cosmological Backreaction (explicitly excluding already-proven `poincare-sphere` $S^3/I^*$ claims while inheriting its `KillWall`s).

***

## 2. Standard 5-Step Per-Pillar Discovery + Wave 1 Scout Protocol

Each isolated pillar session (`C4-P1`, `C4-P2`, `C4-P3`) executes strictly inside its assigned write scope:
1. **Full-Text Corpus Assembly (`archive/raw_inputs/campaign4_corpora/pillarN/`, gitignored):** Query `literature-search-openalex` and `literature-search-arxiv` (2022--2026 frontier papers + canonical reviews), download 25--40 full-text papers (preferring arXiv `.tex` source via `paper-finder`, falling back to `paper-processing` PDF text), and emit `corpus_manifest.json`.
2. **Deterministic Bundling (`savant_bundle`, `\$0` local):** Bundle the pillar corpus + `science-exploration` `ledger/CLAIMS.md` + `intent/global.md` + `CONTROL_TOWER.md` + `poincare-sphere` `ledger/CLAIMS.md` + `~/.gemini/serendipity/sparks.jsonl` + targeted `book-shelf` slices. Check `dry_run: true` first (keep cold bundle `< 2.5M` tokens and `<= \$0.35`).
3. **Warm-Prefix Savant Mining (`savant_cli.py` + `savant_query`):**
   - Run 1 cold `savant_audit` (via `savant_cli.py` in background when `> 1M` tokens, locking `reasoning_effort`) with `preset="serendipity_tension"` to surface 3--5 exact `(paper_id, section, equation)` cross-paper assumption collisions.
   - Within 10 minutes on the same warm `bundle_id` (99%+ prefix cache, locked effort, strictly 1 task per call), run 3 sequential `savant_query` calls: (Q1) cross-subfield regime contradiction matrix; (Q2) cross-program mathematical tool transfer from `science-exploration`, `poincare-sphere`, `sparks.jsonl`, and `book-shelf`; (Q3) falsifiability & local-oracle triage (`SymPy`, `SciPy`, `mpmath`, or public datasets).
4. **Blinded 4-Lens Serendipity Divergence + Savant Novelty Gate:**
   - Run one full `serendipity-maximizer` v2.2 scan (`serendipity_plan_scan` -> 4 parallel blinded `orthogonal-lens` subagents -> `serendipity_evaluate_sparks` -> `serendipity_bind_sparks`) on the #1 domain-neutral `core_tension`.
   - Run `savant_audit(bundle_id=..., preset="spark_binding")` against the warm full-text corpus to verify novelty and detect hidden prior art under different terminology before coding.
5. **Wave 1 Fast-Falsification Scout (`sandbox/sbx_1X_<slug>/`):**
   - Build self-contained `probe.py` (importing `enforce_thread_caps, stage_timeout` from `src.runtime_guard`, zero `host-user` paths), run with `.venv/bin/python -B`, emit canonical `probe_results.json` + concise `NOTES.md` (`<= 150` lines, zero em-dashes), plus `campaigns/2026-12-campaign4-gravity-savant/pillarN_report.md` and `pillarN_savant_telemetry.json`.

***

## 3. Wave 2 Dual-Family Verification & Publication Protocol

For every genuinely surviving/narrowed (or exact analytical no-go) pillar winner graduated at Control Tower Gate 1:
1. **Formal Stream (`streams/ws_1X_<slug>/`):** `01_derive.py`, `02_solve.py`, `03_kill_tests.py`, `04_figures.py`, `results.json`, `REPORT.md`, audited via `physics_audit_results` (0 errors).
2. **Dual-Family Cold Audit:**
   - **Gemini blinded `referee-critic`:** Cold review of stream code, `results.json`, and manuscript until `0` P0/P1 findings.
   - **SubQ Savant independent whole-bundle audit (`savant_audit` + warm `savant_query`):** Ingest `streams/ws_1X_*/` code + `results.json` + `papers/track1X_*/main.tex` + `generated_numbers.tex` + top cited full-text prior-art papers in one bundle to audit equation-to-code parity, prose-to-JSON fidelity, and full-text prior-art attribution.
3. **Publication & Zenodo Readiness:** `citation-checker`, `physics_sync_latex`, `jheppub.sty` + mandatory Page-2 3-part **Plain-Language Summary**, `physics_audit_manuscript` (isolated scratch `pdflatex + bibtex` PASS), clean 8-file arXiv `.tar.gz`, and `reproducibility/domains/gravity/<study-slug>/` capsule (`README.md`, `zenodo.json`, smoke test) passing `.venv/bin/python -B verify_release.py`.
