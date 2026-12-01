# Campaign 3 Triadic Structural-Hole Discovery & Baseline Benchmark (`relate-db`)

Generated via `scripts/scan_triadic_holes.py` using the `literature-search-openalex` CLI
(`openalex_cli.py`) across all `91` symmetric cross-silo pairs of the `14` program seed topics,
`1,321` OpenAlex co-occurring bridge topics, Step 1's `KillWall` ledger, sibling `poincare-sphere`
methodological guards, and banked cross-domain `serendipity-maximizer` sparks.

***

## 1. Plain-Language Overview & Matched Baseline Falsification

Campaign 1 (`scan_structural_holes.py`) ranked `20` hand-curated topic pairs using a flat
emptiness formula (`flat_hole_score`) that rewards high publication growth and near-zero direct
overlap (`c_AB`). When that flat formula is applied without human pre-filtering across all
`91` possible pairs of our `14` topics, it fails by promoting **sterile domain collisions**
(such as `Microplastics x Non-Hermitian Physics` or `PFAS x Radiative Cooling`) that have zero
direct papers simply because they share neither an in-silico mathematical solver nor a mutual
mechanistic bridge.

Executing a 2-hop Cypher 25 triadic path query in `relate-db` (`TopicA -> BridgeTopicC <- TopicB`)
with inverse-silo specificity (`IDF^2`), mutual literature share floors (`>= 0.20%` and `>= 75`
works per wing), `FLOAT32` semantic spark matching, and automatic `KillWall` inheritance
eliminates sterile collisions cleanly:

| Metric (`Top-10` Unexplored Pairs) | Campaign 1 Flat `hole_score` | Step 2 `relate-db` Triadic Engine |
| :--- | :--- | :--- |
| **Oracle-Solvable (`Method x Target/Method`)** | `4 / 10` | **`10 / 10`** |
| **Substantive Mutual 2-Hop Bridge (`>= 0.20%`, `>= 75` works)** | `5 / 10` | **`10 / 10`** |
| **Jointly Actionable Campaign 3 Lanes** | `0 / 10` (`0%`) | **`10 / 10` (`100%`)** |
| **Newly Uncovered Outside Campaign 1's `20`-Pair List** | `n/a` (mostly sterile) | **`8 / 10` (`80%`)** |
| **Pre-Inoculated with Prior `KillWall` Checks** | `0 / 10` (`0%`) | **`10 / 10` (`100%`)** |

*Engine Telemetry:* `4217` nodes, `8086` edges,
`2803.4 KiB` directory store, compiled in `800.0 ms`;
Cypher 25 triadic ranking executed in `80.94 ms`, baseline comparison in `114.41 ms`.

***

## 2. Top 5 Ranked Campaign 3 White-Space Candidate Cards

### Candidate 1: `T10044+T11784` (Protein Structure & Dynamics x CO2 Reduction & Catalysts)

- **Triadic Score:** `17.958` (Flat baseline: `6.701`, 2020--2026 direct OpenAlex works: `2`, In Campaign 1 hand-picked 20: `False`)
- **Endpoint Roles:** `T10044` Protein Structure & Dynamics (`method_formalism`) x `T11784` CO2 Reduction & Catalysts (`target_system`)
- **Top Specific 2-Hop OpenAlex Bridges (`TopicA <-> BridgeC <-> TopicB`):**
  - `T11747` **Metal-Catalyzed Oxygenation Mechanisms** (`c_AC = 1340`, `c_BC = 1250`, seed promiscuity `d = 4/14`, `g_spec = 12.47`)
  - `T11626` **Metalloenzymes and iron-sulfur proteins** (`c_AC = 849`, `c_BC = 734`, seed promiscuity `d = 4/14`, `g_spec = 7.04`)
- **Closest Banked Serendipity Spark (`SPK-20261129-5954`, `sim = 0.557`, `Move C` from `coordination stereochemistry and protocol-stratified matched-pair informatics`):** Strict protocol stratification eliminates 100% of illusory inter-laboratory single-cut cliffs while isolating genuine composition-invariant regioisomeric cliffs governed by a non-monotonic 5-to-6-membered bidentate chelate ring expansion: adding one linkage spacer widens bite angle and injects calibrated pinch strain that weakens primary ligand over-binding just enough to admit passivating counter-ions before >= 7-membered rings turn over.
- **Inherited `science-exploration` KillWalls to Survive:** `['steric-cradle-anticorrelation', 'pk-entry-accumulation-wall', 'discretization-patch-instability']` (plus cross-repo `poincare-sphere` guards: `['empirical-falsification-wall', 'confounded-control-dilution']`)
- **OpenAlex Bridge Anchor Sources (`T11747` Metal-Catalyzed Oxygenation Mechanisms):**
  - *Wing A (`T10044`):* De novo metalloprotein design (2021, 161 cites, https://doi.org/10.1038/s41570-021-00339-5)
  - *Wing A (`T10044`):* Structure of a trapped radical transfer pathway within a ribonucleotide reductase holocomplex (2020, 144 cites, https://doi.org/10.1126/science.aba6794)
  - *Wing B (`T11784`):* Mechanism of Oxygen Evolution Catalyzed by Cobalt Oxyhydroxide: Cobalt Superoxide Species as a Key Intermediate and Dioxygen Release as a Rate-Determining Step (2020, 1042 cites, https://doi.org/10.1021/jacs.0c04867)
  - *Wing B (`T11784`):* A pyridinic Fe-N4 macrocycle models the active sites in Fe/N-doped carbon electrocatalysts (2020, 606 cites, https://doi.org/10.1038/s41467-020-18969-6)

### Candidate 2: `T10142+T10211` (Formal Methods in Verification x Computational Drug Discovery)

- **Triadic Score:** `16.985` (Flat baseline: `5.150`, 2020--2026 direct OpenAlex works: `6`, In Campaign 1 hand-picked 20: `False`)
- **Endpoint Roles:** `T10142` Formal Methods in Verification (`method_formalism`) x `T10211` Computational Drug Discovery (`method_formalism`)
- **Top Specific 2-Hop OpenAlex Bridges (`TopicA <-> BridgeC <-> TopicB`):**
  - `T10906` **AI-based Problem Solving and Planning** (`c_AC = 844`, `c_BC = 398`, seed promiscuity `d = 2/14`, `g_spec = 14.13`)
  - `T12026` **Explainable Artificial Intelligence (XAI)** (`c_AC = 425`, `c_BC = 476`, seed promiscuity `d = 2/14`, `g_spec = 11.08`)
  - `T11986` **Scientific Computing and Data Management** (`c_AC = 112`, `c_BC = 894`, seed promiscuity `d = 3/14`, `g_spec = 3.88`)
- **Closest Banked Serendipity Spark (`SPK-20261121-7DD4`, `sim = 0.573`, `Move A` from `Fault-injection verification & silent-masking test theory`):** When a capped-index scan iterates over a heterogeneous buffer whose prefix is occupied by non-target elements, downstream A/B non-harm tests pass vacuously because zero target elements are perturbed; removing the cap later unmasks dormant sign or stability defects in the downstream stage. Requiring enabled-branch tests to assert strictly positive target coverage and non-zero perturbation norm prevents silent vacuous passes.
- **Inherited `science-exploration` KillWalls to Survive:** `['protocol-confounder', 'pk-entry-accumulation-wall', 'bipartite-star-forest-sparsity']` (plus cross-repo `poincare-sphere` guards: `['empirical-falsification-wall', 'confounded-control-dilution']`)
- **OpenAlex Bridge Anchor Sources (`T10906` AI-based Problem Solving and Planning):**
  - *Wing A (`T10142`):* Plug in the Safety Chip: Enforcing Constraints for LLM-driven Robot Agents (2024, 171 cites, https://doi.org/10.1109/icra57147.2024.10611447)
  - *Wing A (`T10142`):* Multi-Agent Motion Planning From Signal Temporal Logic Specifications (2022, 169 cites, https://doi.org/10.1109/lra.2022.3146951)
  - *Wing B (`T10211`):* AiZynthFinder: a fast, robust and flexible open-source software for retrosynthetic planning (2020, 572 cites, https://doi.org/10.1186/s13321-020-00472-1)
  - *Wing B (`T10211`):* Computational planning of the synthesis of complex natural products (2020, 320 cites, https://doi.org/10.1038/s41586-020-2855-y)

### Candidate 3: `T10096+T11262` (Metal-Organic Frameworks (MOFs) x Non-Hermitian Physics)

- **Triadic Score:** `16.634` (Flat baseline: `6.384`, 2020--2026 direct OpenAlex works: `0`, In Campaign 1 hand-picked 20: `False`)
- **Endpoint Roles:** `T10096` Metal-Organic Frameworks (MOFs) (`target_system`) x `T11262` Non-Hermitian Physics (`method_formalism`)
- **Top Specific 2-Hop OpenAlex Bridges (`TopicA <-> BridgeC <-> TopicB`):**
  - `T11682` **Advanced Condensed Matter Physics** (`c_AC = 435`, `c_BC = 1236`, seed promiscuity `d = 4/14`, `g_spec = 16.43`)
- **Closest Banked Serendipity Spark (`SPK-20261122-6A14`, `sim = 0.582`, `Move A` from `Glass Tempering, Shot-Peening & Martensitic Phase Memory`):** Athermal Phase-Front Switch with Hysteretic Wake-Lock: keep >95% of quiescent bulk in a cheap coarse linear carrier, switch only cells crossing forward threshold tau_Ms into a conservative fine two-phase sub-solver, lock them in a hysteretic trailing wake down to tau_Af < tau_Ms to stop refinement chattering, and render the persisted wake phase-fraction directly as volumetric optical density.
- **Inherited `science-exploration` KillWalls to Survive:** `['sum-rule-bandwidth-squeeze', 'throat-percolation-congestion']` (plus cross-repo `poincare-sphere` guards: `['empirical-falsification-wall', 'confounded-control-dilution']`)
- **OpenAlex Bridge Anchor Sources (`T11682` Advanced Condensed Matter Physics):**
  - *Wing A (`T10096`):* Metal-organic magnets with large coercivity and ordering temperatures up to 242°C (2020, 219 cites, https://doi.org/10.1126/science.abb3861)
  - *Wing A (`T10096`):* Development of Single‐Molecule Magnets † (2020, 172 cites, https://doi.org/10.1002/cjoc.202000090)
  - *Wing B (`T11262`):* Higher-order band topology (2021, 629 cites, https://doi.org/10.1038/s42254-021-00323-4)
  - *Wing B (`T11262`):* Bulk–disclination correspondence in topological crystalline insulators (2021, 343 cites, https://doi.org/10.1038/s41586-020-03125-3)

### Candidate 4: `T10211+T10753` (Computational Drug Discovery x Microplastics & Plastic Pollution)

- **Triadic Score:** `16.276` (Flat baseline: `5.471`, 2020--2026 direct OpenAlex works: `48`, In Campaign 1 hand-picked 20: `False`)
- **Endpoint Roles:** `T10211` Computational Drug Discovery (`method_formalism`) x `T10753` Microplastics & Plastic Pollution (`target_system`)
- **Top Specific 2-Hop OpenAlex Bridges (`TopicA <-> BridgeC <-> TopicB`):**
  - `T10447` **Environmental Toxicology and Ecotoxicology** (`c_AC = 1383`, `c_BC = 18755`, seed promiscuity `d = 4/14`, `g_spec = 48.55`)
  - `T10686` **Effects and risks of endocrine disrupting chemicals** (`c_AC = 1041`, `c_BC = 4055`, seed promiscuity `d = 3/14`, `g_spec = 27.90`)
  - `T10122` **Toxic Organic Pollutants Impact** (`c_AC = 416`, `c_BC = 2323`, seed promiscuity `d = 3/14`, `g_spec = 11.59`)
- **Inherited `science-exploration` KillWalls to Survive:** `['protocol-confounder', 'pk-entry-accumulation-wall', 'bipartite-star-forest-sparsity', 'discretization-patch-instability']` (plus cross-repo `poincare-sphere` guards: `['empirical-falsification-wall', 'confounded-control-dilution']`)
- **OpenAlex Bridge Anchor Sources (`T10447` Environmental Toxicology and Ecotoxicology):**
  - *Wing A (`T10211`):* ProTox 3.0: a webserver for the prediction of toxicity of chemicals (2024, 2138 cites, https://doi.org/10.1093/nar/gkae303)
  - *Wing A (`T10211`):* The Tox21 10K Compound Library: Collaborative Chemistry Advancing Toxicology (2020, 376 cites, https://doi.org/10.1021/acs.chemrestox.0c00264)
  - *Wing B (`T10753`):* Twenty years of microplastic pollution research-what have we learned? (2024, 1815 cites, https://doi.org/10.1126/science.adl2746)
  - *Wing B (`T10753`):* Effective uptake of submicrometre plastics by crop plants via a crack-entry mode (2020, 1592 cites, https://doi.org/10.1038/s41893-020-0567-9)

### Candidate 5: `T10211+T11520` (Computational Drug Discovery x Stochastic/Advanced Thermodynamics)

- **Triadic Score:** `14.959` (Flat baseline: `6.107`, 2020--2026 direct OpenAlex works: `2`, In Campaign 1 hand-picked 20: `False`)
- **Endpoint Roles:** `T10211` Computational Drug Discovery (`method_formalism`) x `T11520` Stochastic/Advanced Thermodynamics (`method_formalism`)
- **Top Specific 2-Hop OpenAlex Bridges (`TopicA <-> BridgeC <-> TopicB`):**
  - `T10621` **Gene Regulatory Network Analysis** (`c_AC = 861`, `c_BC = 499`, seed promiscuity `d = 5/14`, `g_spec = 5.69`)
  - `T13539` **thermodynamics and calorimetric analyses** (`c_AC = 425`, `c_BC = 383`, seed promiscuity `d = 4/14`, `g_spec = 4.86`)
  - `T10521` **RNA and protein synthesis mechanisms** (`c_AC = 1002`, `c_BC = 123`, seed promiscuity `d = 5/14`, `g_spec = 2.36`)
- **Closest Banked Serendipity Spark (`SPK-20261127-01EA`, `sim = 0.613`, `Move A` from `Variational Geometric Optics / Perturbative Transport`):** Evaluating second-order travel-time or action perturbations along a frozen unperturbed trajectory omits both the positive-definite Schur-complement transverse-coupling excess (from matrix inversion of coupled longitudinal-transverse blocks) and variational transverse path relaxation, which strictly shorten optical/variational path length and can reverse the sign of subleading fluctuation corrections.
- **Inherited `science-exploration` KillWalls to Survive:** `['protocol-confounder', 'pk-entry-accumulation-wall', 'grain-boundary-bottleneck', 'rank1-schur-collapse', 'bipartite-star-forest-sparsity']` (plus cross-repo `poincare-sphere` guards: `['empirical-falsification-wall', 'confounded-control-dilution']`)
- **OpenAlex Bridge Anchor Sources (`T10621` Gene Regulatory Network Analysis):**
  - *Wing A (`T10211`):* decoupleR: ensemble of computational methods to infer biological activities from omics data (2022, 1414 cites, https://doi.org/10.1093/bioadv/vbac016)
  - *Wing A (`T10211`):* How to build the virtual cell with artificial intelligence: Priorities and opportunities (2024, 669 cites, https://doi.org/10.1016/j.cell.2024.11.015)
  - *Wing B (`T11520`):* Physical bioenergetics: Energy fluxes, budgets, and constraints in cells (2021, 161 cites, https://doi.org/10.1073/pnas.2026786118)
  - *Wing B (`T11520`):* Estimating Entropy Production from Waiting Time Distributions (2021, 153 cites, https://doi.org/10.1103/physrevlett.127.198101)
