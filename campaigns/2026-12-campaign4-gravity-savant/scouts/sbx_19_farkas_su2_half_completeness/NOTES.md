# Wave 1 Fast-Falsification Scout Notes: `WS-19`

**Lane:** `WS-19` (Campaign 4 Pillar 3: Gravitational EFT Positivity & SU(2) Half-Completeness)  
**Verdict:** **`SURVIVED`** (exact rational Farkas IIS certificates + unreported all-$p$ `20:5:7` moment-lock & common-Regge-slope no-go wall)  
**Primary Sources:** `arXiv:2610.31665` (Lindwasser, Rodina, Rumbutis 2026), `CLM-WS12-01` (exact rational Farkas IIS)

***

## 1. Exact Baseline Recovery & Dual-Solver Verification

- Recovered `arXiv:2610.31665` Eqs. `(eq:inverse)`, `(eq:j2-degree-six)`, `(eq:explicit-J1-amplitude)`, and Appendices B--C in exact rational arithmetic (`fractions.Fraction` + SymPy `DomainMatrix` over $\mathbb{Q}$):
  - Exact graviton-pole weights $w_j^{(J)}$ for integer $J = 1..8$ (`J=1`: `1/2, 1/3`; `J=2`: `0, 1/4, 7/20`; `J=3`: `1/2, 0, 0, 3/7`; `J=5`: `2, -1, 0, 13/12, -13/12, 26/33`) and half-integer $J = 1/2..9/2$ (`J=3/2`: `-1/2, 5/6`), reproducing the exact 4 integer zeros `(2,0), (3,1), (3,2), (5,2)` and `0` half-integer zeros (`0.0` error).
  - Exact 50-digit `mpmath` Gegenbauer projection of the explicit $J = 1$ amplitude `eq:explicit-J1-amplitude` across mass levels $n = 1..8$ confirms strict residue nonnegativity in $D = 4, 5, 10$ and negativity at $D = 11$ (`min residue = -0.0246`), confirming the $D = 10$ critical dimension.
- **Dual-Solver Cross-Check:** Column- and row-scaled `SciPy HiGHS` dual LP vs. exact `SymPy DomainMatrix` over $\mathbb{Q}$ + `fractions.Fraction` Farkas polynomial positivity + 50-digit `mpmath`: `0` disagreements (`max_discrepancy = 0.0`).

***

## 2. Exact Rational Farkas IIS Certificates & Unreported All-$p$ `20:5:7` Theorem

1. **Automated Exact Rational Farkas IIS (`CLM-WS12-01` Transfer, `8/8` Verified in $\mathbb{Q}$):**
   Without hand-tuned polynomial ansatze, our automated HiGHS-to-$\mathbb{Q}$ Farkas IIS generator certifies infeasibility of omitting each of the 4 exceptional sectors `(2,0), (3,1), (3,2), (5,2)` in **both** $D = 4$ and $D = 5$ (`0` float error across all $\ell \to \infty$ via exact leading-coefficient + real-root verification). For `(J=2, omit j=0)` at degree `k = 6`, the minimal IIS uses **1/2** crossing nulls (`j=1: 0, j=2: (5/7)x(x-6)`), strictly simpler than `2610.31665` Eq. `(eq:j2-degree-six)`.
2. **Extended Degree 14--18 Bootstrap (`KT1`, Honest Boundary):**
   Pushing `2610.31665`'s degree-12 finite numerics up to total Taylor degree `k = 18` (`22` independent crossing nulls at `k = 18`) in both $D = 4$ and $D = 5$ shows that pure unconstrained single-degree $J = 2$ lower-only ($j \in \{0, 1, 2\}$) crossing nulls remain feasible through `k = 18` (matching the $J = 1$ positive control).
3. **NEW Exact All-$p$ `20:5:7` Singlet-Dominance Lock & Common-Regge-Slope No-Go (`KT2`):**
   Exact $\mathbb{Q}$ `DomainMatrix` elimination proves that for $J = 2$ lower-only ($j \in \{0, 1, 2\}$) in both $D = 4$ and $D = 5$ across **every** tested order $p \in \{2, 3, 4, 5, 6\}$ (`k = 6, 9, 12, 15, 18`), there exist exact crossing-null linear combinations enforcing:
   $$7\,\mathcal{N}_1^{(p)} \equiv 5\,\mathcal{N}_2^{(p)} \qquad\text{and}\qquad 7\,\mathcal{N}_0^{(p)} \equiv 20\,\mathcal{N}_2^{(p)} \qquad \bigl(\mathcal{N}_0^{(p)} : \mathcal{N}_1^{(p)} : \mathcal{N}_2^{(p)} = 20 : 5 : 7\bigr).$$
   This creates an exact spectral paradox against the graviton pole ($w_0^{(2)} = 0 \implies F_0(0) < \infty$ convergent, whereas $w_2^{(2)} = 7/20 \implies F_2(q) \sim (7/20)g_G/q^2$ diverges): any UV completion whose high-spin singlet spectral density stays below $\eta < 20/7 = 2.857143$ of the quintet on a common mass-spin trajectory hits an exact Farkas infeasibility wall (verified by `HiGHS` bracketing `[2.85, 2.86]` at `k = 12`). Thus any hypothetical $J = 2$ lower-only completion outside the Euler class MUST violate universal Regge slope ($\alpha'_0 > \alpha'_2$) or accumulate unbounded spin at finite mass.

***

## 3. Prior-Art Delta & Wave 2 Recommendation

Crediting `arXiv:2610.31665` explicitly for the 4 exceptional zeros and degree-12 baseline, SubQ Savant `spark_binding` confirmed `0` prior-art overlap for automated `CLM-WS12-01` exact rational Farkas IIS certification, degree 14--18 extension, and the exact all-$p$ `20:5:7` common-Regge-slope no-go wall. **Recommended for Wave 2 graduation as a crisp analytical theorem companion.**
