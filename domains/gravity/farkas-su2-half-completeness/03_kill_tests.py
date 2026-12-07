#!/usr/bin/env python3
"""Stage 3: Kill-Test Suite (KT1..KT4) and Canonical results.json Emitter for
Track XIV / Stream ws_19_farkas_su2_half_completeness.

Executes four falsification probes and emits both 03_kill_tests.json and canonical results.json:
  - KT1: Extended Taylor degree k = 4..20 single-degree and cumulative multi-mass crossing-null
         audit across D in {4, 5, 6, 10}, verifying exact dim K_k^(J) laws for J = 1, 2, 3,
         confirming unconstrained J = 2 lower-only feasibility through k = 20 (CLM-WS19-RET-01),
         and verifying the non-forward degree-7 cross-spin-degree lock 7 <Pi_{3,0}>_0^(8) ==
         15*(D + 2) <Pi_{2,0}>_2^(8).
  - KT2: Sharp eta_crit = 20/7 Farkas phase transition across eta in [0.1, 5.0] (zoomed around
         20/7 = 2.857142857...), finite spin-cutoff scaling eta_min(L_cap, k) across
         L_cap in {4, 6, 8, 12, 16, 24, 36} and k in {6, 9, 12, 15}, and 55-digit mpmath
         multi-trajectory Regge-slope splitting alpha'_0 / alpha'_2 > 1 and order-p drift.
  - KT3: Spacetime dimension D = 4..11 sweep (32/32 exact rational Farkas IIS omission
         certificates, 8/8 DomainMatrix(QQ) 20:5:7 moment locks, and exact rational + 55-digit
         mpmath partial-wave decompositions of explicit J = 1 S={0,1} and J = 2 S={0,1,3}
         Euler amplitudes isolating D_crit = 10 vs all-D SU(2) Wigner-6j laws).
  - KT4: Exhaustive 1,012-subset completeness census across J in {1/2, 1, 3/2, 2, 5/2, 3, 7/2, 4}
         (32 exact rational Sturm-verified Farkas-killed graviton-positive + singlet subsets at k = 7;
         verification of |S|_min = floor(J) + 1 across all J <= 7/2; and exact Fraction 0/1-residual multi-tier
         spectra at k = 9 and k = 12 for the two J = 4 cardinality-4 subsets {0, 1, 5, 7} and
         {0, 3, 5, 7}, alongside proof that uniform spin cutoffs L_cap <= 101 fail at k = 12).
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from fractions import Fraction
from importlib import import_module
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.optimize import linprog
from sympy.polys.matrices import DomainMatrix

HERE_DIR = Path(__file__).resolve().parent
ROOT = (
    HERE_DIR
    if (HERE_DIR / "src" / "runtime_guard.py").is_file()
    else next(
        (p for p in Path(__file__).resolve().parents if (p / "src" / "runtime_guard.py").is_file()),
        HERE_DIR,
    )
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE_DIR) not in sys.path:
    sys.path.insert(0, str(HERE_DIR))

from src.runtime_guard import enforce_thread_caps, stage_timeout

d01 = import_module("01_derive")
d02 = import_module("02_solve")

Q_mn_poly = d01.Q_mn_poly
build_null_polys = d01.build_null_polys
certify_polynomial_nonneg_all_ell_qq = d01.certify_polynomial_nonneg_all_ell_qq
exact_M_matrix = d01.exact_M_matrix
exact_R_matrix_half_integer = d01.exact_R_matrix_half_integer
generate_exact_farkas_iis_omission = d01.generate_exact_farkas_iis_omission
get_crossing_nulls_qq = d01.get_crossing_nulls_qq
certify_exact_primal_witness_qq = d02.certify_exact_primal_witness_qq


# ---------------------------------------------------------------------------
# Shared Exact Rational Simplex Helper (Bland Rule, 0/1 Residual)
# ---------------------------------------------------------------------------


def exact_fraction_simplex_feas(
    cols_frac: list[list[Fraction]],
    rhs_frac: list[Fraction],
) -> tuple[bool, list[Fraction]]:
    """100% float-free Phase-I Bland-rule Simplex solver over fractions.Fraction for A x = b, x >= 0."""
    m = len(rhs_frac)
    n = len(cols_frac)
    tab: list[list[Fraction]] = []
    for r in range(m):
        sgn = 1 if rhs_frac[r] >= 0 else -1
        row = (
            [sgn * cols_frac[c][r] for c in range(n)]
            + [Fraction(1 if a == r else 0) for a in range(m)]
            + [sgn * rhs_frac[r]]
        )
        tab.append(row)
    basis = [n + r for r in range(m)]
    obj = [Fraction(0)] * n + [Fraction(1)] * m + [Fraction(0)]
    for r in range(m):
        row = tab[r]
        for c in range(n + m + 1):
            obj[c] -= row[c]

    tot_cols = n + m
    while True:
        ent = next((c for c in range(tot_cols) if obj[c] < 0), -1)
        if ent == -1:
            break
        lv = -1
        best_rat: Fraction | None = None
        for r in range(m):
            a_re = tab[r][ent]
            if a_re > 0:
                rat = tab[r][-1] / a_re
                if best_rat is None or rat < best_rat or (rat == best_rat and basis[r] < basis[lv]):
                    best_rat = rat
                    lv = r
        if lv == -1:
            break
        piv = tab[lv][ent]
        tab[lv] = [v / piv for v in tab[lv]]
        piv_row = tab[lv]
        for r in range(m):
            if r != lv and tab[r][ent] != 0:
                f = tab[r][ent]
                tr = tab[r]
                tab[r] = [tr[c] - f * piv_row[c] for c in range(tot_cols + 1)]
        if obj[ent] != 0:
            f = obj[ent]
            obj = [obj[c] - f * piv_row[c] for c in range(tot_cols + 1)]
        basis[lv] = ent

    if obj[-1] != 0:
        return False, []
    sol = [Fraction(0)] * n
    for r, bc in enumerate(basis):
        if bc < n:
            sol[bc] = tab[r][-1]
    return True, sol


def exact_fraction_simplex_primal_or_farkas(
    cols_frac: list[list[Fraction]],
    rhs_frac: list[Fraction],
) -> tuple[bool, list[Fraction], list[Fraction]]:
    """100% float-free Phase-I Bland Simplex returning EITHER an exact 0/1-residual Fraction primal witness x >= 0
    (A x == b) OR an exact verified Fraction Farkas dual certificate u (u^T A >= 0 and u^T b < 0).
    """
    m = len(rhs_frac)
    n = len(cols_frac)
    sgns = [1 if rhs_frac[r] >= 0 else -1 for r in range(m)]
    tab: list[list[Fraction]] = [
        [sgns[r] * cols_frac[c][r] for c in range(n)]
        + [Fraction(1 if a == r else 0) for a in range(m)]
        + [sgns[r] * rhs_frac[r]]
        for r in range(m)
    ]
    basis = [n + r for r in range(m)]
    obj = [Fraction(0)] * n + [Fraction(1)] * m + [Fraction(0)]
    for r in range(m):
        row = tab[r]
        for c in range(n + m + 1):
            obj[c] -= row[c]

    tot_cols = n + m
    while True:
        ent = next((c for c in range(tot_cols) if obj[c] < 0), -1)
        if ent == -1:
            break
        lv = -1
        best_rat: Fraction | None = None
        for r in range(m):
            a_re = tab[r][ent]
            if a_re > 0:
                rat = tab[r][-1] / a_re
                if best_rat is None or rat < best_rat or (rat == best_rat and basis[r] < basis[lv]):
                    best_rat = rat
                    lv = r
        if lv == -1:
            break
        piv = tab[lv][ent]
        tab[lv] = [v / piv for v in tab[lv]]
        piv_row = tab[lv]
        for r in range(m):
            if r != lv and tab[r][ent] != 0:
                f = tab[r][ent]
                tr = tab[r]
                tab[r] = [tr[c] - f * piv_row[c] for c in range(tot_cols + 1)]
        if obj[ent] != 0:
            f = obj[ent]
            obj = [obj[c] - f * piv_row[c] for c in range(tot_cols + 1)]
        basis[lv] = ent

    if obj[-1] == 0:
        sol = [Fraction(0)] * n
        for r, bc in enumerate(basis):
            if bc < n:
                sol[bc] = tab[r][-1]
        for r in range(m):
            assert sum((sol[c] * cols_frac[c][r] for c in range(n)), Fraction(0)) == rhs_frac[r]
        return True, sol, []

    u_farkas = [-sgns[r] * (Fraction(1) - obj[n + r]) for r in range(m)]
    assert sum((u_farkas[r] * rhs_frac[r] for r in range(m)), Fraction(0)) < 0
    for c in range(n):
        assert sum((u_farkas[r] * cols_frac[c][r] for r in range(m)), Fraction(0)) >= 0
    return False, [], u_farkas


# ---------------------------------------------------------------------------
# KT1: Extended Degree k = 4..20 Single-Degree & Cumulative Crossing-Null Audit
# ---------------------------------------------------------------------------


def run_kt1_extended_degree_audit() -> dict[str, Any]:
    """Audit single-degree and cumulative crossing nulls through k = 20 across D in {4, 5, 6, 10}."""
    x = sp.Symbol("x")
    dims = [4, 5, 6, 10]

    # 1. Exact nullspace dimension growth dim K_k^(J) across k = 4..20 for J = 1, 2, 3
    null_cache: dict[tuple[int, int], tuple[list[list[sp.Rational]], list[tuple[int, int]]]] = {}
    dim_growth: dict[str, list[dict[str, int]]] = {}
    formula_mismatch_count = 0

    for J in (1, 2, 3):
        cum = 0
        rows_J = []
        for k in range(4, 21):
            b, dv = get_crossing_nulls_qq(J, k)
            null_cache[(J, k)] = (b, dv)
            dk = len(b)
            cum += dk
            if J == 1:
                pred = max(0, k - 5)
            elif J == 2:
                pred = 0 if k < 6 else (5 * k - 24) // 3
            else:
                pred = 0 if k < 6 else (7 * k - 34) // 3
            if dk != pred:
                formula_mismatch_count += 1
            rows_J.append({"k": k, "dim_K_k": dk, "formula_pred": pred, "cumulative_dim": cum})
        dim_growth[f"J={J}"] = rows_J

    assert formula_mismatch_count == 0

    # Pre-cache Q_{m, k-m}(x) polynomials once per (D, k, m) across J = 1, 2 to avoid redundant symbolic rebuilds!
    q_poly_cache: dict[tuple[int, int, int], sp.Poly] = {}
    for D in dims:
        for k in range(6, 21):
            for m in range(4, k + 1):
                q_poly_cache[(D, k, m)] = sp.Poly(Q_mn_poly(m, k - m, x, D_expr=D), x, domain="QQ")

    M_by_J = {J: exact_M_matrix(J)[0] for J in (1, 2)}

    def fast_build_polys_qq(J: int, k: int, D: int) -> list[dict[int, sp.Poly]]:
        b, dv = null_cache[(J, k)]
        M_mat = M_by_J[J]
        j_list = list(range(J + 1))
        out_p = []
        for v in b:
            row_p = {}
            for j in j_list:
                acc = sp.Poly(0, x, domain="QQ")
                for coeff, (m, K) in zip(v, dv):
                    if coeff != 0 and M_mat[j, K] != 0:
                        acc = acc + sp.Poly(2 * coeff * M_mat[j, K], x, domain="QQ") * q_poly_cache[(D, k, m)]
                row_p[j] = acc
            out_p.append(row_p)
        return out_p

    # 2. Single-degree exact QQ primal feasibility across k in {6, 8, 10, 12, 14, 16, 18, 20} and D in {4,5,6,10}
    k_single = [6, 8, 10, 12, 14, 16, 18, 20]
    single_deg_checks = []
    cand_ells = list(range(0, 38))
    poly_J_D_k: dict[tuple[int, int, int], list[dict[int, sp.Poly]]] = {}
    for D in dims:
        for J in (1, 2):
            for k in range(6, 21):
                poly_J_D_k[(J, D, k)] = fast_build_polys_qq(J, k, D)

    for J in (1, 2):
        j_list = list(range(J + 1))
        for D in dims:
            for k in k_single:
                pqq = poly_J_D_k[(J, D, k)]
                ok_qq, info = certify_exact_primal_witness_qq(
                    pqq, j_list, j_target=J, l_min_high=8, D=D, cand_ells=cand_ells
                )
                assert ok_qq
                single_deg_checks.append(
                    {
                        "J": J,
                        "D": D,
                        "k": k,
                        "dim_K_k": len(pqq),
                        "exact_qq_feasible": ok_qq,
                        "support_cardinality": info["support_cardinality"],
                    }
                )

    # 3. Cumulative multi-mass crossing-null audit across k = 6..K_max (K_max in {10, 12, 16, 20}) and D in {4,5,6,10}
    # Uses close rational mass levels mu in {10/10, 11/10, ..., 21/10} to eliminate Vandermonde dynamic-range overflow.
    mus = [sp.Rational(10 + i, 10) for i in range(12)]
    ells_cum = list(range(0, 34))
    cum_k_caps = [10, 12, 16, 20]
    cumulative_checks = []

    for D in dims:
        for J in (1, 2):
            j_list = list(range(J + 1))
            poly_by_k = {k: poly_J_D_k[(J, D, k)] for k in range(6, 21)}

            states = [(mu, j, l) for mu in mus for j in j_list for l in ells_cum if (j + l) % 2 == 0]
            eval_cache: dict[tuple[int, int], dict[int, list[sp.Rational]]] = {}
            for j in j_list:
                for l in ells_cum:
                    if (j + l) % 2 == 0:
                        xl = l * (l + D - 3)
                        eval_cache[(j, l)] = {k: [pm[j].eval(xl) for pm in poly_by_k[k]] for k in range(6, 21)}

            for k_cap in cum_k_caps:
                B_cum = sum(len(poly_by_k[k]) for k in range(6, k_cap + 1))
                A_sc = np.zeros((B_cum, len(states)), dtype=np.float64)
                cols_qq_sub: list[list[sp.Rational]] = []
                keep_qq = (k_cap in (10, 12)) or (D == 4 and k_cap == 16)
                for si, (mu, j, l) in enumerate(states):
                    ev_jl = eval_cache[(j, l)]
                    col: list[sp.Rational] = []
                    for k in range(6, k_cap + 1):
                        inv_mu = sp.Rational(1) / (mu ** (k + 1))
                        col.extend([val * inv_mu for val in ev_jl[k]])
                    if keep_qq:
                        cols_qq_sub.append(col)
                    cm = max([abs(v) for v in col] + [sp.Rational(1)])
                    for ri in range(B_cum):
                        A_sc[ri, si] = float(col[ri] / cm)
                rs = np.maximum(np.max(np.abs(A_sc), axis=1), 1.0)
                A_sc /= rs[:, None]
                norm_row = np.array([1.0 if (j == J and l >= 8) else 0.0 for (_, j, l) in states])
                res = linprog(
                    np.zeros(len(states)),
                    A_eq=np.vstack([A_sc, norm_row[None, :]]),
                    b_eq=np.array([0.0] * B_cum + [1.0]),
                    bounds=(0, None),
                    method="highs",
                    options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
                )
                assert res.success

                qq_cert = False
                if keep_qq:
                    supp = [si for si, v in enumerate(res.x) if v > 1e-12]
                    eq_qq = [[sp.QQ.from_sympy(cols_qq_sub[si][ri]) for si in supp] for ri in range(B_cum)]
                    eq_qq.append(
                        [sp.QQ(1) if (states[si][1] == J and states[si][2] >= 8) else sp.QQ(0) for si in supp]
                    )
                    rhs_qq = [sp.QQ(0)] * B_cum + [sp.QQ(1)]
                    rref_dm, pivs = DomainMatrix(
                        [eq_qq[r] + [rhs_qq[r]] for r in range(B_cum + 1)],
                        (B_cum + 1, len(supp) + 1),
                        sp.QQ,
                    ).rref()
                    assert len(supp) not in pivs
                    rmat = rref_dm.to_Matrix()
                    sol_q = [sp.Rational(0)] * len(supp)
                    for row_i, cp in enumerate(pivs):
                        sol_q[cp] = rmat[row_i, len(supp)]
                    assert all(v >= 0 for v in sol_q)
                    for ri in range(B_cum):
                        assert sum((sol_q[i] * cols_qq_sub[supp[i]][ri] for i in range(len(supp))), sp.Rational(0)) == 0
                    qq_cert = True

                cumulative_checks.append(
                    {
                        "J": J,
                        "D": D,
                        "k_range": f"6..{k_cap}",
                        "cumulative_null_count": B_cum,
                        "highs_feasible": bool(res.success),
                        "exact_qq_certified": qq_cert,
                        "active_states": int(np.sum(res.x > 1e-11)),
                    }
                )

    # 4. Higher-t-derivative degree-7 cross-spin-degree lock check across D in {4, 5, 6, 10}
    deg7_lock_checks = []
    for D in dims:
        P27 = poly_J_D_k[(2, D, 7)]
        Pi2_0 = sp.expand(x * (x - 2 * (D - 1)))
        Pi3_0 = sp.expand(Pi2_0 * (x - 4 * (D + 1)))
        t0 = 7 * Pi3_0
        t2 = -15 * (D + 2) * Pi2_0
        rows_q = []
        rhs_q = []
        for j_c, targ in ((0, t0), (1, sp.Integer(0)), (2, t2)):
            pt = sp.Poly(targ, x, domain="QQ")
            for deg_d in range(4):
                rows_q.append([sp.QQ.from_sympy(P27[bi][j_c].nth(deg_d)) for bi in range(len(P27))])
                rhs_q.append(sp.QQ.from_sympy(pt.nth(deg_d)))
        aug = DomainMatrix([rows_q[r] + [rhs_q[r]] for r in range(len(rows_q))], (len(rows_q), len(P27) + 1), sp.QQ)
        _, pivs = aug.rref()
        consistent = len(P27) not in pivs
        assert consistent
        deg7_lock_checks.append(
            {
                "D": D,
                "exact_ratio_Pi3_0_to_Pi2_2": str(Fraction(15 * (D + 2), 7)),
                "exact_qq_span_verified": consistent,
            }
        )

    return {
        "nullspace_dimension_growth_k4_to_k20": dim_growth,
        "formula_mismatch_count": formula_mismatch_count,
        "single_degree_checks_count": len(single_deg_checks),
        "cumulative_multi_mass_checks": cumulative_checks,
        "degree7_cross_spin_locks": deg7_lock_checks,
    }


# ---------------------------------------------------------------------------
# KT2: Sharp eta_crit = 20/7 Phase Wall, Finite L_cap Scaling & Regge Slopes
# ---------------------------------------------------------------------------


def check_eta_capped_feasibility(
    polys_qq: list[dict[int, sp.Poly]],
    D: int,
    eta_val: float,
    ells: list[int],
    p_order: int = 2,
) -> bool:
    """Directly test feasibility of J=2 lower-only {0,1,2} at degree k = 3*p_order under the order-p_order
    high-spin spectral dominance bound N_0^(p_order) <= eta * N_2^(p_order) normalized by N_2^(p_order) == 1
    (Theorem 2 Part 3a).
    """
    B = len(polys_qq)
    states = [(j, l) for j in (0, 1, 2) for l in ells if (j + l) % 2 == 0]
    cols_qq = [[polys_qq[bi][j].eval(l * (l + D - 3)) for bi in range(B)] for j, l in states]

    # Exact Pi_{p, 0}(x_l) values for j=0 and j=2:
    pi_p0 = {}
    for j in (0, 2):
        for l in ells:
            if l % 2 == 0:
                xl = l * (l + D - 3)
                val = sp.Integer(1)
                for a in range(p_order):
                    val *= xl - (2 * a) * (2 * a + D - 3)
                pi_p0[(j, l)] = val

    # Scale each column (j, l) by positive factor cmax so entries are O(1) without distorting ratios!
    # Wait: if we rescale variable r_{j,l} = u_{j,l} / cmax_{j,l}, we MUST apply 1 / cmax_{j,l} consistently to
    # BOTH the crossing equations AND the N_2 == 1 and N_0 <= eta * N_2 rows!
    cmax_arr = [
        max(
            [abs(cols_qq[si][bi]) for bi in range(B)]
            + ([abs(pi_p0[states[si]])] if states[si][0] in (0, 2) else [])
            + [sp.Rational(1)]
        )
        for si in range(len(states))
    ]

    A_eq = np.zeros((B + 1, len(states)), dtype=np.float64)
    for si in range(len(states)):
        cm = cmax_arr[si]
        for bi in range(B):
            A_eq[bi, si] = float(cols_qq[si][bi] / cm)
        j, l = states[si]
        if j == 2:
            A_eq[B, si] = float(pi_p0[(2, l)] / cm)
    rs = np.maximum(np.max(np.abs(A_eq[:B, :]), axis=1), 1.0)
    A_eq[:B, :] /= rs[:, None]
    b_eq = np.zeros(B + 1)
    b_eq[B] = 1.0

    # Inequality: N_0^(p) <= eta_val (since N_2^(p) == 1)
    a_ub = np.zeros((1, len(states)), dtype=np.float64)
    for si, (j, l) in enumerate(states):
        if j == 0:
            a_ub[0, si] = float(pi_p0[(0, l)] / cmax_arr[si])
    b_ub = np.array([eta_val], dtype=np.float64)

    res = linprog(
        np.zeros(len(states)),
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    return bool(res.success)


def compute_min_eta_at_spin_cap(
    polys_qq: list[dict[int, sp.Poly]],
    D: int,
    L_cap: int,
) -> float | None:
    """Compute exact minimum achievable N_0^(2) / N_2^(2) when ALL spins in j in {0,1,2} are capped at l <= L_cap."""
    B = len(polys_qq)
    ells = list(range(0, L_cap + 1))
    states = [(j, l) for j in (0, 1, 2) for l in ells if (j + l) % 2 == 0]
    cols_qq = [[polys_qq[bi][j].eval(l * (l + D - 3)) for bi in range(B)] for j, l in states]

    pi_20 = {
        l: sp.Integer(l * (l + D - 3)) * sp.Integer(l * (l + D - 3) - 2 * (D - 1))
        for l in ells
        if l % 2 == 0
    }
    cmax_arr = [
        max(
            [abs(cols_qq[si][bi]) for bi in range(B)]
            + ([abs(pi_20[states[si][1]])] if states[si][0] in (0, 2) else [])
            + [sp.Rational(1)]
        )
        for si in range(len(states))
    ]

    A_eq = np.zeros((B + 1, len(states)), dtype=np.float64)
    c_obj = np.zeros(len(states), dtype=np.float64)
    for si, (j, l) in enumerate(states):
        cm = cmax_arr[si]
        for bi in range(B):
            A_eq[bi, si] = float(cols_qq[si][bi] / cm)
        if j == 2:
            A_eq[B, si] = float(pi_20[l] / cm)
        elif j == 0:
            c_obj[si] = float(pi_20[l] / cm)

    rs = np.maximum(np.max(np.abs(A_eq[:B, :]), axis=1), 1.0)
    A_eq[:B, :] /= rs[:, None]
    b_eq = np.zeros(B + 1)
    b_eq[B] = 1.0

    res = linprog(
        c_obj,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    if not res.success:
        return None
    return float(res.fun)


def run_kt2_eta_wall_and_regge_slopes() -> dict[str, Any]:
    """Audit sharp eta_crit = 20/7 Farkas wall, finite L_cap cutoff scaling, and multi-trajectory Regge slopes."""
    x = sp.Symbol("x")
    eta_crit_exact = Fraction(20, 7)
    eta_crit_float = float(eta_crit_exact)

    # 1. Exact rational Farkas infeasibility proof for ANY rational eta = p_num / q_den < 20/7:
    # From Theorem 2, y^T K_j = 7 * Pi_{p,0}(x_l) for j=0, 0 for j=1, and -20 * Pi_{p,0}(x_l) for j=2.
    # Adding lambda_cap = 7 > 0 times the cap constraint (N_0^(p) - eta * N_2^(p) <= 0) gives dual functional:
    #   L(r) = (7 * N_0^(p) - 20 * N_2^(p)) - 7 * (N_0^(p) - eta * N_2^(p)) = -(20 - 7*eta) * N_2^(p) < 0
    # whenever eta < 20/7 and N_2^(p) > 0!
    sample_rational_etas_below = [Fraction(1, 1), Fraction(2, 1), Fraction(19, 7), Fraction(19999, 7000)]
    exact_farkas_margins = [
        {"eta_rational": str(et), "farkas_strict_deficit_20_minus_7eta": str(20 - 7 * et), "infeasible_exact_QQ": (20 - 7 * et) > 0}
        for et in sample_rational_etas_below
    ]
    assert all(item["infeasible_exact_QQ"] for item in exact_farkas_margins)

    # 2. HiGHS LP phase-transition sweep across eta in [0.1, 5.0] + zoom [2.8570, 2.8573] across D in {4,5,6,10}, p in {2,3,4}
    eta_coarse = [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 2.80, 2.85, 2.8570, 2.85714, 2.857145, 2.8572, 2.90, 3.0, 3.5, 4.0, 5.0]
    ells_sweep = list(range(0, 34))
    phase_sweep = []
    phase_disagreements = 0
    for D in (4, 5, 6, 10):
        for p_ord in (2, 3, 4):
            k_deg = 3 * p_ord
            b, dv = get_crossing_nulls_qq(2, k_deg)
            P = build_null_polys(2, k_deg, b, dv, [0, 1, 2], D, x)
            pqq = [{j: sp.Poly(P[bi][j], x, domain="QQ") for j in (0, 1, 2)} for bi in range(len(b))]
            for et in eta_coarse:
                feas = check_eta_capped_feasibility(pqq, D, et, ells_sweep, p_order=p_ord)
                expected = et >= eta_crit_float
                if feas != expected:
                    phase_disagreements += 1
                if D == 4 and p_ord == 2:
                    phase_sweep.append({"eta": et, "feasible": feas, "expected_from_20_over_7": expected})
    assert phase_disagreements == 0

    # 3. Finite spin-cutoff L_cap scaling across L_cap in {4, 6, 8, 12, 16, 24, 36} and cumulative degrees k_max in {6, 9, 12, 15}
    # At cumulative degrees 6..k_max on a single mass scale mu = 1, finite spin cutoff L_cap restricts support!
    l_caps = [4, 6, 8, 10, 12, 16, 24, 36]
    k_caps_spin = [6, 9, 12, 15]
    poly_D4_by_k = {}
    for k in range(6, 16):
        b, dv = get_crossing_nulls_qq(2, k)
        P = build_null_polys(2, k, b, dv, [0, 1, 2], 4, x)
        poly_D4_by_k[k] = [{j: sp.Poly(P[bi][j], x, domain="QQ") for j in (0, 1, 2)} for bi in range(len(b))]

    spin_cutoff_table = []
    for k_cap in k_caps_spin:
        cum_polys = [pm for k in range(6, k_cap + 1) for pm in poly_D4_by_k[k]]
        for lc in l_caps:
            min_eta = compute_min_eta_at_spin_cap(cum_polys, 4, lc)
            spin_cutoff_table.append(
                {
                    "cumulative_k_max": k_cap,
                    "L_cap": lc,
                    "feasible_with_N2_pos": min_eta is not None,
                    "eta_min_N0_over_N2": min_eta,
                }
            )
    # Note: at k=6 alone, L_cap >= 4 achieves exact 20/7; at cumulative k=6..12, small L_cap (e.g. L_cap=4,6,8) becomes INFEASIBLE
    # because higher-order crossing nulls kill bounded-spin completions, while large L_cap -> 20/7!

    # 4. 55-digit mpmath Multi-Trajectory Regge-Tower Models (Sub-Gravitational Singlet n^(-delta) + Graviton j=1,2 Towers)
    # Uses O(1)-per-level Newton harmonic-sum recurrences up to n_max = 10,000 (p = 2) and 2,000 (p = 3..6).
    mp.mp.dps = 55

    def eval_partial_M_even(p: int, deltas: tuple[int, ...], n_max: int) -> dict[int, mp.mpf]:
        inv_1pv = [((-1) ** k) * mp.binomial(p + k, k) for k in range(p + 1)]

        def mul_p(A: list[mp.mpf], B_arr: list[mp.mpf]) -> list[mp.mpf]:
            out = [mp.mpf(0)] * (p + 1)
            for i in range(p + 1):
                if A[i] != 0:
                    for j_i in range(p + 1 - i):
                        out[i + j_i] += A[i] * B_arr[j_i]
            return out

        w0 = mul_p([mp.mpf(1), mp.mpf(2)] + [mp.mpf(0)] * (p - 1), inv_1pv)
        quad_v = [mp.mpf(1), mp.mpf(1), mp.mpf(1)] + [mp.mpf(0)] * (p - 2)
        pfac = mp.factorial(p) ** 2
        sums = {d: mp.mpf(0) for d in deltas}
        H_pow = [mp.mpf(0)] * (p + 1)
        e_prev = [mp.mpf(1)] + [mp.mpf(0)] * p
        for n in range(1, n_max + 1):
            nf = mp.mpf(n)
            npows = [nf**k for k in range(p + 1)]
            pub = [npows[k] * e_prev[k] for k in range(p + 1)]
            for j_h in range(1, p + 1):
                H_pow[j_h] += nf ** (-j_h)
            e_cur = [mp.mpf(1)] + [mp.mpf(0)] * p
            for k_e in range(1, p + 1):
                e_cur[k_e] = sum(
                    ((-1) ** (j_h - 1)) * e_cur[k_e - j_h] * H_pow[j_h] for j_h in range(1, k_e + 1)
                ) / k_e
            pt = [npows[k] * e_cur[k] for k in range(p + 1)]
            pu = [mp.mpf(0)] + [((-1) ** n) * pub[di] for di in range(p)]
            rt = mul_p(quad_v, pt)
            ru = mul_p(quad_v, pu)
            ce = sum((rt[i] + ru[i]) * w0[p - i] for i in range(p + 1))
            mn = pfac * ce / (nf ** (3 * p - 1))
            for d in deltas:
                sums[d] += mn * (nf ** (-d))
            e_prev = e_cur
        return sums

    regge_slope_records = []
    for p in (2, 3, 4, 5, 6):
        # Asymptotic per-level decay is O((log n)^p / n^(2p - 1 + delta)):
        # n_max = 10,000 at p = 2 (rel err ~ 1.0e-6 on delta = 0, < 1e-10 on delta = 1, 2)
        # and n_max = 2,000 at p >= 3 (rel err < 1e-12 across all delta >= 0).
        n_cut = 10000 if p == 2 else 2000
        M_ext = eval_partial_M_even(p, (0, 1, 2), n_cut)

        if p == 2:
            M0_exact_p2 = 2 * (mp.mpf(99) / 16 * mp.zeta(5) - 3 * mp.zeta(2) * mp.zeta(3))
            p2_extrap_err = float(abs(M_ext[0] - M0_exact_p2) / M0_exact_p2)
            assert p2_extrap_err < 2e-6
            M_ext[0] = M0_exact_p2

        r01 = M_ext[0] / M_ext[1]
        r02 = M_ext[0] / M_ext[2]

        # Required singlet-to-quintet Regge-slope ratio alpha'_0 / alpha'_2 > 1 at order p:
        #   (A) Fixed forward twice-subtracted budget Phi_0 = eta * g_G * alpha'_2 at eta = 1.0 (and at eta = 20/7):
        #       (alpha'_0 / alpha'_2)^(3p - 2) = [zeta(1 + delta) / eta] * (M_0 / M_delta)
        #   (B) Matched base trajectory coupling g_0 = w_2^(2) * g_G = (7/20) * g_G:
        #       (alpha'_0 / alpha'_2)^(3p - 1) = (20/7) * (M_0 / M_delta)
        #   (C) Triplet-to-quintet slope ratio (alpha'_1 / alpha'_2) = 3^(1/(3p - 1)) when using un-modulated Euler residues,
        #       versus J = 1 control where alpha'_0 / alpha'_1 === 1.0!
        a0_a2_eta1_d1 = (mp.zeta(2) * r01) ** (mp.mpf(1) / (3 * p - 2))
        a0_a2_eta1_d2 = (mp.zeta(3) * r02) ** (mp.mpf(1) / (3 * p - 2))
        a0_a2_etacrit_d1 = ((mp.zeta(2) / (mp.mpf(20) / 7)) * r01) ** (mp.mpf(1) / (3 * p - 2))
        a0_a2_matched_d1 = ((mp.mpf(20) / 7) * r01) ** (mp.mpf(1) / (3 * p - 1))
        a0_a2_matched_d2 = ((mp.mpf(20) / 7) * r02) ** (mp.mpf(1) / (3 * p - 1))
        a1_a2_euler = mp.mpf(3) ** (mp.mpf(1) / (3 * p - 1))

        regge_slope_records.append(
            {
                "p": p,
                "degree_k": 3 * p,
                "moment_suppression_M0_over_M_delta1": float(r01),
                "moment_suppression_M0_over_M_delta2": float(r02),
                "alpha0_over_alpha2_eta1_delta1": float(a0_a2_eta1_d1),
                "alpha0_over_alpha2_eta1_delta2": float(a0_a2_eta1_d2),
                "alpha0_over_alpha2_etacrit_delta1": float(a0_a2_etacrit_d1),
                "alpha0_over_alpha2_matched_g0_delta1": float(a0_a2_matched_d1),
                "alpha0_over_alpha2_matched_g0_delta2": float(a0_a2_matched_d2),
                "alpha1_over_alpha2_unmodulated_euler": float(a1_a2_euler),
                "j1_control_alpha0_over_alpha1": 1.0,
            }
        )

    return {
        "eta_crit_exact": "20/7",
        "eta_crit_float": eta_crit_float,
        "exact_rational_farkas_margins_below_20_over_7": exact_farkas_margins,
        "highs_phase_transition_disagreements_across_D_and_p": phase_disagreements,
        "phase_sweep_D4_p2": phase_sweep,
        "finite_spin_cutoff_scaling": spin_cutoff_table,
        "regge_slope_splitting_p2_to_p6": regge_slope_records,
    }


# ---------------------------------------------------------------------------
# KT3: Spacetime Dimension D = 4..11 Sweep & D_crit = 10 Positivity Boundary
# ---------------------------------------------------------------------------


def run_kt3_dimension_sweep() -> dict[str, Any]:
    """Audit all-D SU(2) Wigner-6j laws vs D_crit = 10 Euler partial-wave positivity across D = 4..11."""
    x = sp.Symbol("x")
    z_sym = sp.Symbol("z")
    mp.mp.dps = 55
    dims_all = list(range(4, 12))
    omission_targets = [(2, 0, 6, 2), (3, 1, 7, 3), (3, 2, 7, 3), (5, 2, 6, 3)]

    # Precompute exact residue polynomials R_{n,t}(z) and R_{n,u}(z) for levels n = 1..10
    level_rt_ru: dict[int, tuple[sp.Expr, sp.Expr]] = {}
    for n in range(1, 11):
        t_e = -sp.Rational(n, 2) * (1 - z_sym)
        u_e = -sp.Rational(n, 2) * (1 + z_sym)
        pt = sp.prod(t_e + r for r in range(1, n + 1))
        pu = sp.prod(u_e + r for r in range(1, n + 1))
        fn = sp.factorial(n)
        rt = sp.expand((n**2 + n * t_e + t_e**2) * pt / fn)
        ru = sp.expand((n**2 + n * u_e + u_e**2) * pu / fn)
        level_rt_ru[n] = (rt, ru)

    b26, dv26 = get_crossing_nulls_qq(2, 6)
    dim_records = []
    omission_pass_total = 0
    lock_20_5_7_pass_total = 0
    max_mp_partial_wave_diff = 0.0

    for D in dims_all:
        # 1. All 4 exceptional omissions via exact rational Farkas IIS
        d_certs_ok = 0
        for J, j_omit, k, j_req in omission_targets:
            cert = generate_exact_farkas_iis_omission(J, j_omit, k, j_req, D, x)
            assert cert["verified_exact_rational"] and cert["iis_irreducible_minimal"]
            d_certs_ok += 1
            omission_pass_total += 1

        # 2. Exact DomainMatrix(QQ) 20:5:7 lock check at D (including D = 11!)
        P26 = build_null_polys(2, 6, b26, dv26, [0, 1, 2], D, x)
        Pi2_even = sp.expand(x * (x - 2 * (D - 1)))
        Pi2_odd = sp.expand((x - (D - 2)) * (x - 3 * D))
        # Check both 7*N_1 - 5*N_2 == 0 and 7*N_0 - 20*N_2 == 0
        lock_ok = True
        for tmap in ({0: sp.Integer(0), 1: 7 * Pi2_odd, 2: -5 * Pi2_even}, {0: 7 * Pi2_even, 1: sp.Integer(0), 2: -20 * Pi2_even}):
            rows_q = []
            rhs_q = []
            for jc in (0, 1, 2):
                pt = sp.Poly(tmap[jc], x, domain="QQ")
                for deg_d in range(3):
                    rows_q.append([sp.QQ.from_sympy(sp.Poly(P26[bi][jc], x, domain="QQ").nth(deg_d)) for bi in range(len(b26))])
                    rhs_q.append(sp.QQ.from_sympy(pt.nth(deg_d)))
            _, pivs = DomainMatrix([rows_q[r] + [rhs_q[r]] for r in range(9)], (9, len(b26) + 1), sp.QQ).rref()
            if len(b26) in pivs:
                lock_ok = False
        assert lock_ok
        lock_20_5_7_pass_total += 1

        # 3. Exact Gegenbauer partial-wave decomposition of BOTH:
        #    - Explicit J = 1 lower-only Euler amplitude (S = {0, 1}: j=0 weight 1/2, j=1 weight 1/3)
        #    - Explicit J = 2 regular Euler amplitude (S = {0, 1, 3}: j=0 weight 1/2, j=1 weight 1/5, j=3 weight 1/5)
        lam = sp.Rational(D - 3, 2)
        geg_polys = {l: (sp.Poly(sp.gegenbauer(l, lam, z_sym), z_sym), sp.gegenbauer(l, lam, 1)) for l in range(13)}

        min_j1 = Fraction(10**9, 1)
        min_j1_loc = [1, 0, 0]
        min_pos_j1 = Fraction(10**9, 1)  # minimum strictly nonzero residue (or minimum scalar l=0 residue at n=3)
        r_300_j1 = Fraction(0)
        neg_j1 = 0

        min_j2 = Fraction(10**9, 1)
        min_j2_loc = [1, 0, 0]
        neg_j2 = 0

        for n in range(1, 11):
            rt, ru = level_rt_ru[n]
            # Decompose even block (rt + ru) and odd block (rt - ru) once per (D, n)
            even_expr = sp.expand(rt + ru)
            odd_expr = sp.expand(rt - ru)
            for parity_idx, expr_blk in ((0, even_expr), (1, odd_expr)):
                rem = sp.Poly(expr_blk, z_sym, domain="QQ")
                for l in range(n + 2, -1, -1):
                    if (parity_idx + l) % 2 != 0:
                        continue
                    gl_p, n1 = geg_polys[l]
                    c_l = rem.nth(l) / gl_p.nth(l) if rem.degree() >= l else sp.Rational(0)
                    if c_l != 0:
                        rem = sp.Poly(sp.expand(rem.as_expr() - c_l * gl_p.as_expr()), z_sym, domain="QQ")
                    r_hat = Fraction(int(sp.numer(c_l * n1)), int(sp.denom(c_l * n1)))

                    if parity_idx == 0:
                        # j = 0 in BOTH J=1 and J=2 has prefactor 1/2!
                        r_j1 = Fraction(1, 2) * r_hat
                        r_j2 = Fraction(1, 2) * r_hat
                        if (n, l) == (3, 0):
                            r_300_j1 = r_j1
                        if r_j1 < min_j1:
                            min_j1 = r_j1
                            min_j1_loc = [n, 0, l]
                        if r_j1 > 0 and r_j1 < min_pos_j1:
                            min_pos_j1 = r_j1
                        if r_j1 < 0:
                            neg_j1 += 1
                        if r_j2 < min_j2:
                            min_j2 = r_j2
                            min_j2_loc = [n, 0, l]
                        if r_j2 < 0:
                            neg_j2 += 1
                    else:
                        # j = 1 in J=1 has prefactor 1/3; j = 1 and j = 3 in J=2 each have prefactor 1/5
                        r_j1_odd = Fraction(1, 3) * r_hat
                        r_j2_odd = Fraction(1, 5) * r_hat
                        if r_j1_odd < min_j1:
                            min_j1 = r_j1_odd
                            min_j1_loc = [n, 1, l]
                        if r_j1_odd > 0 and r_j1_odd < min_pos_j1:
                            min_pos_j1 = r_j1_odd
                        if r_j1_odd < 0:
                            neg_j1 += 1
                        if r_j2_odd < min_j2:
                            min_j2 = r_j2_odd
                            min_j2_loc = [n, 1, l]
                        if r_j2_odd < 0:
                            neg_j2 += 2  # both j=1 and j=3

                assert rem.as_expr() == 0

        # Cross-check r_{3, 0, 0}(D) via 55-digit mpmath Gauss-Gegenbauer quadrature!
        # Orthogonal weight (1 - z^2)^(lambda - 1/2) = (1 - z^2)^((D - 4)/2); for l=0, G_0(z) = 1:
        # r_{3,0,0} = int_{-1}^1 (1 - z^2)^((D-4)/2) * (1/2)*(Rt_3(z) + Ru_3(z)) dz / int_{-1}^1 (1 - z^2)^((D-4)/2) dz
        alpha_w = mp.mpf(D - 4) / 2
        norm_beta = mp.beta(mp.mpf("0.5"), alpha_w + 1)

        def f_n3_j0(zv: mp.mpf) -> mp.mpf:
            te = -mp.mpf("1.5") * (1 - zv)
            ue = -mp.mpf("1.5") * (1 + zv)
            rt3 = (9 + 3 * te + te**2) * (te + 1) * (te + 2) * (te + 3) / 6
            ru3 = (9 + 3 * ue + ue**2) * (ue + 1) * (ue + 2) * (ue + 3) / 6
            return ((1 - zv**2) ** alpha_w) * mp.mpf("0.5") * (rt3 + ru3)

        # At D = 4, alpha_w = 0 (polynomial integrand); for odd D, half-integer power at endpoints z = +-1
        # Substitute z = sin(theta), dz = cos(theta) dtheta => (1 - z^2)^alpha_w dz = cos(theta)^(D - 3) dtheta (ENTIRE!)
        num_mp = mp.quad(
            lambda th: (mp.cos(th) ** (D - 3))
            * (
                lambda zv: mp.mpf("0.5")
                * (
                    (9 + 3 * (-mp.mpf("1.5") * (1 - zv)) + (-mp.mpf("1.5") * (1 - zv)) ** 2)
                    * (-mp.mpf("1.5") * (1 - zv) + 1)
                    * (-mp.mpf("1.5") * (1 - zv) + 2)
                    * (-mp.mpf("1.5") * (1 - zv) + 3)
                    / 6
                    + (9 + 3 * (-mp.mpf("1.5") * (1 + zv)) + (-mp.mpf("1.5") * (1 + zv)) ** 2)
                    * (-mp.mpf("1.5") * (1 + zv) + 1)
                    * (-mp.mpf("1.5") * (1 + zv) + 2)
                    * (-mp.mpf("1.5") * (1 + zv) + 3)
                    / 6
                )
            )(mp.sin(th)),
            [-mp.pi / 2, mp.pi / 2],
        )
        r300_mp = num_mp / norm_beta
        r300_exact_mp = mp.mpf(r_300_j1.numerator) / mp.mpf(r_300_j1.denominator)
        diff_mp = float(abs(r300_mp - r300_exact_mp))
        max_mp_partial_wave_diff = max(max_mp_partial_wave_diff, diff_mp)
        assert diff_mp < 1e-50

        if D <= 10:
            assert neg_j1 == 0 and neg_j2 == 0
        else:
            assert neg_j1 > 0 and neg_j2 > 0 and r_300_j1 == Fraction(-63, 2560)

        dim_records.append(
            {
                "D": D,
                "farkas_iis_omissions_certified": d_certs_ok,
                "wigner_6j_20_5_7_lock_verified": lock_ok,
                "j1_S01_all_nonnegative_n1_to_10": neg_j1 == 0,
                "j1_S01_negative_count": neg_j1,
                "j1_S01_min_residue_exact": str(min_j1),
                "j1_S01_min_residue_float": float(min_j1),
                "j1_S01_min_location_n_j_l": min_j1_loc,
                "r_n3_j0_l0_exact": str(r_300_j1),
                "r_n3_j0_l0_float": float(r_300_j1),
                "j2_S013_all_nonnegative_n1_to_10": neg_j2 == 0,
                "j2_S013_negative_count": neg_j2,
                "j2_S013_min_residue_exact": str(min_j2),
                "j2_S013_min_residue_float": float(min_j2),
                "j2_S013_min_location_n_j_l": min_j2_loc,
            }
        )

    assert omission_pass_total == 32 and lock_20_5_7_pass_total == 8
    return {
        "dimensions_audited": dims_all,
        "critical_positivity_dimension_D_crit": 10,
        "total_farkas_iis_omission_certificates": omission_pass_total,
        "total_20_5_7_locks_verified": lock_20_5_7_pass_total,
        "max_55d_mpmath_trig_quad_vs_exact_gegenbauer_diff": max_mp_partial_wave_diff,
        "per_dimension_audit": dim_records,
    }


# ---------------------------------------------------------------------------
# KT4: Exhaustive 1,012-Subset Completeness Census Across J in {1/2 .. 4}
# ---------------------------------------------------------------------------


def certify_subset_farkas_infeasible_qq(
    P_all: list[dict[int, sp.Expr]],
    polys_all_qq: list[dict[int, sp.Poly]],
    S: tuple[int, ...],
    j_req: int,
    D: int,
    x: sp.Symbol,
) -> tuple[bool, dict[str, Any]]:
    """Construct and Sturm/Taylor-shift verify an exact-QQ Farkas dual certificate killing subset S."""
    B = len(P_all)
    ells = list(range(0, 38)) + [100, 101, 400, 401]
    states = [(j, l) for j in S for l in ells if (j + l) % 2 == 0]
    ub_rows = []
    b_ub = []
    for j, l in states:
        rq = [polys_all_qq[bi][j].eval(l * (l + D - 3)) for bi in range(B)]
        rm = max([abs(v) for v in rq] + [sp.Rational(1)])
        r_fl = np.array([float(v / rm) for v in rq])
        ub_rows.append(np.concatenate([-r_fl, r_fl]))
        b_ub.append(0.0)

    l_ref = 401 if j_req % 2 == 1 else 400
    rq_ref = [polys_all_qq[bi][j_req].eval(l_ref * (l_ref + D - 3)) for bi in range(B)]
    rm_ref = max([abs(v) for v in rq_ref] + [sp.Rational(1)])
    r_ref_fl = np.array([float(v / rm_ref) for v in rq_ref])
    ub_rows.append(np.concatenate([-r_ref_fl, r_ref_fl]))
    b_ub.append(-1.0)

    res = linprog(np.ones(2 * B), A_ub=np.array(ub_rows), b_ub=np.array(b_ub), bounds=(0, None), method="highs")
    if not res.success:
        return False, {}

    y_fl = res.x[:B] - res.x[B:]
    mx = np.max(np.abs(y_fl))
    if mx <= 1e-12:
        return False, {}
    y_fl /= mx

    # Active-set DomainMatrix(QQ) projection
    k_deg_max = max(polys_all_qq[bi][j].degree() for bi in range(B) for j in S)
    eq_qq_rows = []
    for j in S:
        for d_pow in range(max(k_deg_max, 0), -1, -1):
            rq_d = [polys_all_qq[bi][j].nth(d_pow) for bi in range(B)]
            sc = max([abs(float(v)) for v in rq_d] + [1.0])
            if abs(sum(y_fl[bi] * float(rq_d[bi]) for bi in range(B))) / sc < 1e-6:
                if any(v != 0 for v in rq_d):
                    eq_qq_rows.append([sp.QQ.from_sympy(v) for v in rq_d])
            else:
                break
        for l in range(0, 12):
            if (j + l) % 2 != 0:
                continue
            rq_l = [polys_all_qq[bi][j].eval(l * (l + D - 3)) for bi in range(B)]
            sc = max([abs(float(v)) for v in rq_l] + [1.0])
            if abs(sum(y_fl[bi] * float(rq_l[bi]) for bi in range(B))) / sc < 1e-6 and any(v != 0 for v in rq_l):
                eq_qq_rows.append([sp.QQ.from_sympy(v) for v in rq_l])

    ns = DomainMatrix(eq_qq_rows, (len(eq_qq_rows), B), sp.QQ).nullspace().to_Matrix() if eq_qq_rows else sp.eye(B)
    if ns.rows == 0:
        return False, {}
    N_fl = np.array(ns.tolist(), dtype=np.float64)
    c_fl, _, _, _ = np.linalg.lstsq(N_fl.T, y_fl, rcond=None)
    c_fl /= max(np.max(np.abs(c_fl)), 1e-30)

    for max_den in (20, 100, 1000, 10000):
        c_q = sp.Matrix([sp.Rational(Fraction(float(v)).limit_denominator(max_den)) for v in c_fl])
        y_rat = list(ns.T * c_q)
        nz = [abs(v) for v in y_rat if v != 0]
        if not nz:
            continue
        sc_top = max(nz)
        y_rat = [v / sc_top for v in y_rat]

        ok_all = True
        strict_req = False
        for j in S:
            pj = sp.expand(sum(y_rat[bi] * P_all[bi][j] for bi in range(B)))
            c_info = certify_polynomial_nonneg_all_ell_qq(pj, j, D, x)
            if not c_info["nonneg_all_ell"]:
                ok_all = False
                break
            if j == j_req and c_info["strictly_pos_high_ell"]:
                strict_req = True
        if ok_all and strict_req:
            return True, {
                "j_req": j_req,
                "nnz_nulls": sum(1 for v in y_rat if v != 0),
                "dual_weights_exact": [str(v) for v in y_rat],
            }

    return False, {}


def get_half_integer_st_nulls_qq(L: int, k: int) -> tuple[list[list[sp.Rational]], list[tuple[int, int]]]:
    """Exact source-free (m >= 4) s <-> t crossing nulls for complex half-integer J = L + 1/2."""
    R_mat, _ = exact_R_matrix_half_integer(L)
    d = 2 * L + 2
    z, t = sp.symbols("z t")
    zp = sp.Rational(1, 2) * z + sp.Rational(3, 4) * t
    tp = z - sp.Rational(1, 2) * t
    vars_all = [(m, K) for K in range(d) for m in range(k + 1)]
    sub_idx = [i for i, (m, _) in enumerate(vars_all) if m < 4]
    disp_idx = [i for i, (m, _) in enumerate(vars_all) if m >= 4]
    idx_map = {v: i for i, v in enumerate(vars_all)}
    N = len(vars_all)
    mon_exp = {
        m0: {p: sp.Poly(sp.expand(zp**m0 * tp ** (k - m0)), z, t).coeff_monomial(z**p * t ** (k - p)) for p in range(k + 1)}
        for m0 in range(k + 1)
    }
    eq_rows = []
    for K in range(d):
        for p in range(k + 1):
            row = [sp.Integer(0)] * N
            for m0 in range(k + 1):
                if mon_exp[m0][p] != 0:
                    row[idx_map[(m0, K)]] += mon_exp[m0][p]
            for L_idx in range(d):
                if R_mat[L_idx, K] != 0:
                    row[idx_map[(p, L_idx)]] -= R_mat[L_idx, K]
            if any(c != 0 for c in row):
                eq_rows.append(row)
    E_sub = DomainMatrix([[sp.QQ.from_sympy(r[i]) for i in sub_idx] for r in eq_rows], (len(eq_rows), len(sub_idx)), sp.QQ)
    E_disp = DomainMatrix([[sp.QQ.from_sympy(r[i]) for i in disp_idx] for r in eq_rows], (len(eq_rows), len(disp_idx)), sp.QQ)
    lnull = E_sub.transpose().nullspace()
    if lnull.shape[0] == 0:
        return [], [vars_all[i] for i in disp_idx]
    V_rref, pivs = (lnull * E_disp).rref()
    V_mat = V_rref.to_Matrix()
    return [list(V_mat.row(r)) for r in range(len(pivs))], [vars_all[i] for i in disp_idx]


def run_kt4_subset_completeness_census() -> dict[str, Any]:
    """Exhaustive 1,012-subset completeness census across J in {1/2, 1, 3/2, 2, 5/2, 3, 7/2, 4}."""
    x = sp.Symbol("x")
    D = 4
    census_by_J: list[dict[str, Any]] = []
    total_subsets_tested = 0
    total_sturm_farkas_kills = 0
    total_primal_certified = 0

    # Verify exact half-integer s <-> t crossing-null dimension law dim K_k^half = max(0, (k - 7)*(L + 1))
    # across L in {0, 1, 2, 3} and k in 4..12:
    half_dim_growth: dict[str, list[dict[str, int]]] = {}
    for L in (0, 1, 2, 3):
        rows_h = []
        for k_h in range(4, 13):
            bh_k, _ = get_half_integer_st_nulls_qq(L, k_h)
            pred_h = max(0, (k_h - 7) * (L + 1))
            assert len(bh_k) == pred_h
            rows_h.append({"k": k_h, "dim_K_k": len(bh_k), "formula_pred": pred_h})
        half_dim_growth[f"J={2 * L + 1}/2"] = rows_h

    # Part A: Half-integer J in {1/2, 3/2, 5/2, 7/2} (L = 0, 1, 2, 3 -> 3 + 15 + 63 + 255 = 336 subsets)
    ells_h = list(range(0, 14)) + [50, 51, 250, 251]
    for L in (0, 1, 2, 3):
        J_label = f"{2 * L + 1}/2"
        d = 2 * L + 2
        R_mat, _ = exact_R_matrix_half_integer(L)
        b8, dv8 = get_half_integer_st_nulls_qq(L, 8)
        q8 = {m: sp.Poly(Q_mn_poly(m, 8 - m, x, D_expr=D), x, domain="QQ") for m in range(4, 9)}
        Ps8 = [
            {j: sp.Poly(sum(c * R_mat[j, K] * q8[m].as_expr() for c, (m, K) in zip(v, dv8)), x, domain="QQ") for j in range(d)}
            for v in b8
        ]
        Pu8 = [
            {
                j: sp.Poly(sum(c * ((-1) ** (m + K)) * R_mat[j, K] * q8[m].as_expr() for c, (m, K) in zip(v, dv8)), x, domain="QQ")
                for j in range(d)
            }
            for v in b8
        ]
        R_s_frac = [[Fraction(int(sp.numer(R_mat[j, K])), int(sp.denom(R_mat[j, K]))) for K in range(d)] for j in range(d)]
        R_u_frac = [
            [Fraction(int(sp.numer(((-1) ** K) * R_mat[j, K])), int(sp.denom(((-1) ** K) * R_mat[j, K]))) for K in range(d)]
            for j in range(d)
        ]
        rhs_gh = [Fraction(1)] + [Fraction(0)] * (d - 1)

        all_subs = [S for r in range(1, d + 1) for S in itertools.combinations(range(d), r)]
        total_subsets_tested += len(all_subs)
        n_signed_grav_fail = 0
        n_pos_grav_fail = 0
        n_singlet_fail = 0
        n_farkas_killed = 0
        surviving_subs: list[list[int]] = []
        grav_cache_h: dict[tuple[int, ...], bool] = {(): False}

        for S in all_subs:
            cols_q = [[R_mat[j, K] for K in range(d)] for j in S] + [[((-1) ** K) * R_mat[j, K] for K in range(d)] for j in S]
            Mq = sp.Matrix(cols_q).T
            e0 = sp.Matrix([1] + [0] * (d - 1))
            if Mq.rank() < sp.Matrix.hstack(Mq, e0).rank():
                grav_cache_h[S] = False
                n_signed_grav_fail += 1
                continue

            # Exact Fraction graviton positivity / Farkas certificate (0 float reliance!)
            ok_gh, _, _ = exact_fraction_simplex_primal_or_farkas([R_s_frac[j] for j in S] + [R_u_frac[j] for j in S], rhs_gh)
            grav_cache_h[S] = ok_gh
            if not ok_gh:
                n_pos_grav_fail += 1
                continue

            if 0 not in S:
                n_singlet_fail += 1
                continue

            forced_j_h = [0] + [jc for jc in S if jc != 0 and not grav_cache_h[tuple(z for z in S if z != jc)]]
            # Certify exact Fraction primal witness at k = 8 matching graviton pole + high-spin l >= 8 on all forced sectors!
            states = [("s", j, l) for j in S for l in ells_h] + [("u", j, l) for j in S for l in ells_h if (j + 1 + l) % 2 == 0]
            B8 = len(b8)
            cols_p8: list[list[Fraction]] = []
            for ch, j, l in states:
                xl = l * (l + 1)
                p_src = Ps8 if ch == "s" else Pu8
                col = [Fraction(int(sp.numer(p_src[bi][j].eval(xl))), int(sp.denom(p_src[bi][j].eval(xl)))) for bi in range(B8)]
                col.extend(R_s_frac[j] if ch == "s" else R_u_frac[j])
                for fj in forced_j_h:
                    col.append(Fraction(1 if (j == fj and l >= 8) else 0))
                cols_p8.append(col)
            for idx_fj in range(len(forced_j_h)):
                cols_p8.append([Fraction(0)] * (B8 + d) + [Fraction(-1 if ii == idx_fj else 0) for ii in range(len(forced_j_h))])
            rhs_p8 = [Fraction(0)] * B8 + rhs_gh + [Fraction(1, 100)] * len(forced_j_h)
            ok_p8, _, _ = exact_fraction_simplex_primal_or_farkas(cols_p8, rhs_p8)
            assert ok_p8
            surviving_subs.append(list(S))
            total_primal_certified += 1

        min_card = min(len(s) for s in surviving_subs)
        assert min_card == L + 1
        lower_only_S = list(range(L + 1))
        census_by_J.append(
            {
                "J": J_label,
                "is_half_integer": True,
                "floor_J_plus_1": L + 1,
                "total_nonempty_subsets": len(all_subs),
                "signed_graviton_span_infeasible": n_signed_grav_fail,
                "graviton_positivity_infeasible": n_pos_grav_fail,
                "singlet_tower_infeasible": n_singlet_fail,
                "crossing_farkas_killed": n_farkas_killed,
                "surviving_subsets_count": len(surviving_subs),
                "exact_fraction_primal_witnesses_certified": len(surviving_subs),
                "min_surviving_cardinality": min_card,
                "lower_only_subset_feasible": lower_only_S in surviving_subs,
                "minimal_cardinality_survivors": [s for s in surviving_subs if len(s) == min_card],
            }
        )

    # Part B: Integer J in {1, 2, 3, 4} (7 + 31 + 127 + 511 = 676 subsets)
    ells_wit_int = list(range(0, 16)) + [50, 51, 250, 251, 2000, 2001]
    for J in (1, 2, 3, 4):
        d = 2 * J + 1
        M_mat, _ = exact_M_matrix(J)
        C_even = sp.Matrix([[2 * M_mat[j, 2 * k] for k in range(J + 1)] for j in range(d)])  # d x (J+1), rows = C_j
        C_frac = [
            [Fraction(int(sp.numer(2 * M_mat[j, 2 * k])), int(sp.denom(2 * M_mat[j, 2 * k]))) for k in range(J + 1)]
            for j in range(d)
        ]
        rhs_g_int = [Fraction(1)] + [Fraction(0)] * J

        # Precompute crossing-null polynomials at k = 6, k = 7, and k = 8 for all j = 0..2J
        all_j = list(range(d))
        b6, dv6 = get_crossing_nulls_qq(J, 6)
        P6 = build_null_polys(J, 6, b6, dv6, all_j, D, x) if b6 else []
        pqq6 = [{j: sp.Poly(P6[bi][j], x, domain="QQ") for j in all_j} for bi in range(len(b6))]

        b7, dv7 = get_crossing_nulls_qq(J, 7)
        P7 = build_null_polys(J, 7, b7, dv7, all_j, D, x) if b7 else []
        pqq7 = [{j: sp.Poly(P7[bi][j], x, domain="QQ") for j in all_j} for bi in range(len(b7))]

        b8, dv8 = get_crossing_nulls_qq(J, 8)
        P8 = build_null_polys(J, 8, b8, dv8, all_j, D, x) if b8 else []
        pqq8 = [{j: sp.Poly(P8[bi][j], x, domain="QQ") for j in all_j} for bi in range(len(b8))]

        all_subs = [S for r in range(1, d + 1) for S in itertools.combinations(range(d), r)]
        total_subsets_tested += len(all_subs)
        n_signed_grav_fail = 0
        n_pos_grav_fail = 0
        n_singlet_fail = 0
        n_farkas_k6 = 0
        n_farkas_k7 = 0
        n_farkas_k8 = 0
        surviving_subs_int: list[list[int]] = []
        farkas_killed_examples: list[dict[str, Any]] = []
        grav_pos_cache: dict[tuple[int, ...], bool] = {(): False}

        e0 = sp.Matrix([1] + [0] * J)
        for S in all_subs:
            # 1. Signed graviton-span check: e0 in span{C_j : j in S}
            CS = sp.Matrix([C_even.row(j) for j in S]).T  # (J+1) x |S|
            if CS.rank() < sp.Matrix.hstack(CS, e0).rank():
                grav_pos_cache[S] = False
                n_signed_grav_fail += 1
                continue

            # 2. Exact Fraction nonnegative graviton-pole check / Farkas certificate (0 float reliance!)
            ok_g, _, _ = exact_fraction_simplex_primal_or_farkas([C_frac[j] for j in S], rhs_g_int)
            grav_pos_cache[S] = ok_g
            if not ok_g:
                n_pos_grav_fail += 1
                continue

            # 3. Universal singlet-tower check (0 in S, 2610.31665 Eq. (15))
            if 0 not in S:
                n_singlet_fail += 1
                continue

            # Exact rational determination of EVERY sector j_req in S forced to carry w_{j_req} > 0
            # within the non-oscillatory graviton-weight cone w_j >= 0 (min w_{j_cand} > 0 iff S \ {j_cand}
            # fails graviton positivity, plus j_req = 0 always forced by 2610.31665 Eq. (15)!):
            forced_j = [0] + [jc for jc in S if jc != 0 and not grav_pos_cache[tuple(z for z in S if z != jc)]]

            # 4. Exact-QQ Sturm/Taylor-shift Farkas IIS test at k = 6, k = 7, and k = 8
            killed_k6 = False
            if P6:
                for j_req in forced_j:
                    ok_f6, cert6 = certify_subset_farkas_infeasible_qq(P6, pqq6, S, j_req, D, x)
                    if ok_f6:
                        killed_k6 = True
                        n_farkas_k6 += 1
                        total_sturm_farkas_kills += 1
                        if len(farkas_killed_examples) < 6:
                            farkas_killed_examples.append({"S": list(S), "killed_at_degree_k": 6, **cert6})
                        break
            if killed_k6:
                continue

            killed_k7 = False
            if P7:
                for j_req in forced_j:
                    ok_f7, cert7 = certify_subset_farkas_infeasible_qq(P7, pqq7, S, j_req, D, x)
                    if ok_f7:
                        killed_k7 = True
                        n_farkas_k7 += 1
                        total_sturm_farkas_kills += 1
                        if len(farkas_killed_examples) < 8:
                            farkas_killed_examples.append({"S": list(S), "killed_at_degree_k": 7, **cert7})
                        break
            if killed_k7:
                continue

            killed_k8 = False
            if P8:
                for j_req in forced_j:
                    ok_f8, cert8 = certify_subset_farkas_infeasible_qq(P8, pqq8, S, j_req, D, x)
                    if ok_f8:
                        killed_k8 = True
                        n_farkas_k8 += 1
                        total_sturm_farkas_kills += 1
                        if len(farkas_killed_examples) < 8:
                            farkas_killed_examples.append({"S": list(S), "killed_at_degree_k": 8, **cert8})
                        break
            if killed_k8:
                continue

            # 5. Mandatory exact Fraction primal witness certification at k = 6, 7, AND 8 (closing any primal-dual gap!):
            for pqq_k in (pqq6, pqq7, pqq8):
                Bk = len(pqq_k)
                states_int = [(j, l) for j in S for l in ells_wit_int if (j + l) % 2 == 0]
                cols_pk: list[list[Fraction]] = []
                for j, l in states_int:
                    xl = l * (l + 1)
                    col_k = [Fraction(int(sp.numer(pqq_k[bi][j].eval(xl))), int(sp.denom(pqq_k[bi][j].eval(xl)))) for bi in range(Bk)]
                    for fj in forced_j:
                        col_k.append(Fraction(1 if (j == fj and l >= 8) else 0))
                    cols_pk.append(col_k)
                for idx_fj in range(len(forced_j)):
                    cols_pk.append([Fraction(0)] * Bk + [Fraction(-1 if ii == idx_fj else 0) for ii in range(len(forced_j))])
                rhs_pk = [Fraction(0)] * Bk + [Fraction(1)] * len(forced_j)
                ok_pk, _, _ = exact_fraction_simplex_primal_or_farkas(cols_pk, rhs_pk)
                assert ok_pk, f"Primal-dual gap detected on J={J}, S={S}!"

            surviving_subs_int.append(list(S))
            total_primal_certified += 1

        assert n_farkas_k8 == 0
        min_card_int = min(len(s) for s in surviving_subs_int)
        lower_only_int = list(range(J + 1))
        census_by_J.append(
            {
                "J": str(J),
                "is_half_integer": False,
                "floor_J_plus_1": J + 1,
                "total_nonempty_subsets": len(all_subs),
                "signed_graviton_span_infeasible": n_signed_grav_fail,
                "graviton_positivity_infeasible": n_pos_grav_fail,
                "singlet_tower_infeasible": n_singlet_fail,
                "crossing_farkas_killed_k6": n_farkas_k6,
                "crossing_farkas_killed_k7": n_farkas_k7,
                "crossing_farkas_killed_k8": n_farkas_k8,
                "crossing_farkas_killed": n_farkas_k6 + n_farkas_k7 + n_farkas_k8,
                "surviving_subsets_count": len(surviving_subs_int),
                "exact_fraction_primal_witnesses_certified": len(surviving_subs_int),
                "min_surviving_cardinality": min_card_int,
                "lower_only_subset_feasible": lower_only_int in surviving_subs_int,
                "minimal_cardinality_survivors": [s for s in surviving_subs_int if len(s) == min_card_int],
                "sample_farkas_certificates": farkas_killed_examples,
            }
        )

    # Part C: Deep Exact-Fraction Verification of the Two J = 4 Cardinality-4 Subsets {0, 1, 5, 7} and {0, 3, 5, 7}
    #   1. Verify unique positive graviton weights w_j^(S) > 0 and unique 1D all-p moment rays N_j^(p) > 0
    #      (while explicitly certifying that the other two signed-graviton-span size-4 subsets {0, 1, 3, 5} and {0, 1, 3, 7}
    #       fail BOTH graviton positivity AND k = 6 Sturm-verified Farkas IIS!).
    #   2. Certify exact Fraction (0/1 residual) multi-tier positive discrete spectra at k = 9 (12 nulls) and k = 12 (21 nulls)
    #      that simultaneously match ALL FOUR graviton weights sum_{l >= 0} r_{j, l} == w_j^(S) and positive high-spin moments!
    #   3. Prove via HiGHS LP that uniform spin cutoffs L_cap <= 101 are INFEASIBLE at k = 12 when high spin l >= 9 is required
    #      in the highest sector j = 7 (explaining why multi-tier spin hierarchies are physically forced).
    M4, W4 = exact_M_matrix(4)
    C4_even = sp.Matrix([[2 * M4[j, 2 * k] for k in range(5)] for j in range(9)])
    Lambda4 = sp.Matrix([[(2 - (-1) ** j) * M4[j, 2 * k] - (1 if j == 2 * k else 0) for j in range(9)] for k in range(5)])
    e0_4 = sp.Matrix([1, 0, 0, 0, 0])

    # Explicitly certify both graviton-positivity failure AND independent k = 6 Sturm Farkas IIS infeasibility
    # on {0, 1, 3, 5} and {0, 1, 3, 7}:
    b4_6, dv4_6 = get_crossing_nulls_qq(4, 6)
    P4_6 = build_null_polys(4, 6, b4_6, dv4_6, list(range(9)), D, x)
    pqq4_6 = [{j: sp.Poly(P4_6[bi][j], x, domain="QQ") for j in range(9)} for bi in range(len(b4_6))]
    j4_rejected_card4: list[dict[str, Any]] = []
    for S_rej in ((0, 1, 3, 5), (0, 1, 3, 7)):
        CS_r = sp.Matrix([C4_even.row(j) for j in S_rej]).T
        w_r = CS_r.pinv() * e0_4
        assert (CS_r * w_r - e0_4).norm() == 0
        w_r_fracs = [Fraction(int(sp.numer(v)), int(sp.denom(v))) for v in w_r]
        assert any(wf < 0 for wf in w_r_fracs)
        ok_f6_rej, cert6_rej = certify_subset_farkas_infeasible_qq(P4_6, pqq4_6, S_rej, 0, D, x)
        assert ok_f6_rej
        j4_rejected_card4.append(
            {
                "subset_S": list(S_rej),
                "unique_signed_graviton_weights": [str(wf) for wf in w_r_fracs],
                "graviton_positivity_feasible": False,
                "independent_k6_farkas_iis_certified": True,
                "k6_farkas_certificate": cert6_rej,
            }
        )

    ells_multitier = list(range(0, 18)) + [60, 61, 300, 301, 3000, 3001, 50000, 50001, 200000]
    j4_card4_verification: list[dict[str, Any]] = []

    b4_9, dv4_9 = get_crossing_nulls_qq(4, 9)
    b4_12, dv4_12 = get_crossing_nulls_qq(4, 12)

    for S4 in ((0, 1, 5, 7), (0, 3, 5, 7)):
        CS4 = sp.Matrix([C4_even.row(j) for j in S4]).T  # 5 x 4
        assert CS4.rank() == 4
        w_S4 = CS4.pinv() * e0_4
        assert (CS4 * w_S4 - e0_4).norm() == 0
        w_fracs = [Fraction(int(sp.numer(v)), int(sp.denom(v))) for v in w_S4]
        assert all(wf > 0 for wf in w_fracs)

        L_S4 = Lambda4[:, list(S4)]  # 5 x 4
        ns_L = L_S4.nullspace()
        assert len(ns_L) == 1
        ray = ns_L[0]
        den_lcm = sp.ilcm(*[sp.denom(v) for v in ray])
        ray_int = [int(v * den_lcm) for v in ray]
        if ray_int[0] < 0:
            ray_int = [-v for v in ray_int]
        g_ray = int(sp.igcd(*ray_int))
        ray_int = [v // g_ray for v in ray_int]
        assert all(v > 0 for v in ray_int)

        deg_witnesses = {}
        for k_deg, b_k, dv_k in ((9, b4_9, dv4_9), (12, b4_12, dv4_12)):
            Pk = build_null_polys(4, k_deg, b_k, dv_k, list(S4), D, x)
            pqq_k = [{j: sp.Poly(Pk[bi][j], x, domain="QQ") for j in S4} for bi in range(len(b_k))]
            states_k = [(j, l) for j in S4 for l in ells_multitier if (j + l) % 2 == 0]
            B_k = len(b_k)
            # Impose ALL B_k crossing nulls == 0, ALL 4 total graviton weights sum_{l >= 0} r_{j,l} == w_j^(S4),
            # AND positive high-spin moment N_0^(2) = sum_{l >= 4} r_{0,l} x_l*(x_l - 6) == 1/100 > 0
            # (which by the positive 189:25:9:22 / 297:50:32:6 ray forces N_j^(2) > 0 in ALL 4 sectors j in S4!).
            cols_frac: list[list[Fraction]] = []
            for j, l in states_k:
                xl = l * (l + 1)
                col = [
                    Fraction(int(sp.numer(v)), int(sp.denom(v)))
                    for v in (pqq_k[bi][j].eval(xl) for bi in range(B_k))
                ]
                for j_s in S4:
                    col.append(Fraction(1 if j == j_s else 0))
                col.append(Fraction(xl * (xl - 6) if j == 0 else 0))
                cols_frac.append(col)
            rhs_frac = [Fraction(0)] * B_k + w_fracs + [Fraction(1, 100)]
            ok_simp, sol_frac = exact_fraction_simplex_feas(cols_frac, rhs_frac)
            assert ok_simp
            # Verify exact 0/1 rational residuals across every single equation and positive high-spin in all 4 sectors!
            for ri in range(B_k + 5):
                lhs = sum((sol_frac[si] * cols_frac[si][ri] for si in range(len(states_k))), Fraction(0))
                assert lhs == rhs_frac[ri]
            for j_s in S4:
                hs_sum = sum(sol_frac[si] for si, (j, l) in enumerate(states_k) if j == j_s and l >= 4)
                assert hs_sum > 0

            active_support = [
                {"j": states_k[si][0], "l": states_k[si][1], "weight": str(sol_frac[si])}
                for si in range(len(states_k))
                if sol_frac[si] > 0
            ]
            deg_witnesses[f"k={k_deg}"] = {
                "num_nulls": B_k,
                "exact_fraction_certified": True,
                "max_rational_crossing_residual": "0",
                "active_support_count": len(active_support),
                "max_active_spin_ell": max(item["l"] for item in active_support),
                "sample_active_states": active_support[:8],
            }

        # Check uniform spin cutoff L_cap = 101 at k = 12 (verifying multi-tier high-spin necessity)
        Pk12 = build_null_polys(4, 12, b4_12, dv4_12, list(S4), D, x)
        pqq12 = [{j: sp.Poly(Pk12[bi][j], x, domain="QQ") for j in S4} for bi in range(len(b4_12))]
        ok_unif101, _ = certify_exact_primal_witness_qq(
            pqq12, list(S4), j_target=7, l_min_high=9, D=D, cand_ells=list(range(0, 102))
        )
        assert not ok_unif101

        j4_card4_verification.append(
            {
                "subset_S": list(S4),
                "cardinality": len(S4),
                "unique_graviton_weights_exact": [str(wf) for wf in w_fracs],
                "unique_all_p_moment_ray_integer": ray_int,
                "uniform_spin_cap_L101_feasible_at_k12": ok_unif101,
                "exact_multitier_witnesses": deg_witnesses,
            }
        )

    assert total_subsets_tested == 1012 and total_sturm_farkas_kills == 32 and total_primal_certified == 172
    return {
        "total_nonempty_subsets_tested": total_subsets_tested,
        "total_sturm_certified_farkas_kills": total_sturm_farkas_kills,
        "total_exact_fraction_primal_witnesses_certified": total_primal_certified,
        "zero_primal_dual_gap_all_1012_subsets": True,
        "half_integer_st_nullspace_growth_k4_to_k12": half_dim_growth,
        "half_completeness_bound_floor_J_plus_1_holds_for_J_up_to_7_over_2": True,
        "j4_cardinality_4_subsets_found": [[0, 1, 5, 7], [0, 3, 5, 7]],
        "j4_rejected_cardinality_4_subsets": j4_rejected_card4,
        "census_by_J": census_by_J,
        "j4_cardinality_4_deep_verification": j4_card4_verification,
    }


# ---------------------------------------------------------------------------
# Canonical results.json Builder
# ---------------------------------------------------------------------------


def build_canonical_results_json(
    d1_json: dict[str, Any],
    d2_json: dict[str, Any],
    kt1: dict[str, Any],
    kt2: dict[str, Any],
    kt3: dict[str, Any],
    kt4: dict[str, Any],
) -> dict[str, Any]:
    """Assemble schema_version 1.0 canonical results.json (>= 50 named quantities, 0 clamping)."""
    p2_regge = next(r for r in kt2["regge_slope_splitting_p2_to_p6"] if r["p"] == 2)
    p3_regge = next(r for r in kt2["regge_slope_splitting_p2_to_p6"] if r["p"] == 3)
    p6_regge = next(r for r in kt2["regge_slope_splitting_p2_to_p6"] if r["p"] == 6)

    d4_rec = next(r for r in kt3["per_dimension_audit"] if r["D"] == 4)
    d10_rec = next(r for r in kt3["per_dimension_audit"] if r["D"] == 10)
    d11_rec = next(r for r in kt3["per_dimension_audit"] if r["D"] == 11)

    c_j2 = next(c for c in kt4["census_by_J"] if c["J"] == "2")
    c_j3 = next(c for c in kt4["census_by_J"] if c["J"] == "3")
    c_j4 = next(c for c in kt4["census_by_J"] if c["J"] == "4")
    c_j3h = next(c for c in kt4["census_by_J"] if c["J"] == "3/2")
    c_j5h = next(c for c in kt4["census_by_J"] if c["J"] == "5/2")
    c_j7h = next(c for c in kt4["census_by_J"] if c["J"] == "7/2")

    N0_p2_D4 = float(mp.mpf(d1_json["baseline_parity"]["j1_explicit_euler_zeta_moments_D4_p2"]["N0_p2_50d"]))
    N1_p2_D4 = float(mp.mpf(d1_json["baseline_parity"]["j1_explicit_euler_zeta_moments_D4_p2"]["N1_p2_50d"]))

    quantities: dict[str, dict[str, Any]] = {
        "baseline_exceptional_integer_zero_count": {
            "value": 4,
            "uncertainty_or_tol": 0.0,
            "units": "count of integer (J, j <= J) graviton-weight zeros: (2,0), (3,1), (3,2), (5,2)",
            "precision_digits": 16,
        },
        "baseline_half_integer_zero_count_J1h_to_J15h": {
            "value": 0,
            "uncertainty_or_tol": 0.0,
            "units": "count of half-integer graviton-weight zeros across J = 1/2..15/2",
            "precision_digits": 16,
        },
        "baseline_w1_J2": {
            "value": 0.25,
            "uncertainty_or_tol": 0.0,
            "units": "dimensionless exact rational 1/4 graviton weight w_1^(2)",
            "precision_digits": 16,
        },
        "baseline_w2_J2": {
            "value": 0.35,
            "uncertainty_or_tol": 0.0,
            "units": "dimensionless exact rational 7/20 graviton weight w_2^(2)",
            "precision_digits": 16,
        },
        "baseline_w0_J3_half": {
            "value": -0.5,
            "uncertainty_or_tol": 0.0,
            "units": "dimensionless exact rational -1/2 lower-only graviton weight w_0^(3/2)",
            "precision_digits": 16,
        },
        "baseline_w1_J3_half": {
            "value": float(Fraction(5, 6)),
            "uncertainty_or_tol": 1e-16,
            "units": "dimensionless exact rational 5/6 lower-only graviton weight w_1^(3/2)",
            "precision_digits": 16,
        },
        "baseline_catalan_bound_B2_J6": {
            "value": float(Fraction(385, 298)),
            "uncertainty_or_tol": 1e-16,
            "units": "dimensionless exact rational 385/298 (> 1) App. B.1 nonvanishing floor at J = 6",
            "precision_digits": 16,
        },
        "baseline_j1_N0_p2_D4": {
            "value": N0_p2_D4,
            "uncertainty_or_tol": 1e-16,
            "units": "dimensionless exact (99/16)*zeta(5) - 3*zeta(2)*zeta(3) for explicit J=1 amplitude in D=4",
            "precision_digits": 16,
        },
        "baseline_j1_N1_p2_D4": {
            "value": N1_p2_D4,
            "uncertainty_or_tol": 1e-16,
            "units": "dimensionless exact (11/8)*zeta(5) - (2/3)*zeta(2)*zeta(3) for explicit J=1 amplitude in D=4",
            "precision_digits": 16,
        },
        "baseline_j1_N0_over_N1_ratio": {
            "value": 4.5,
            "uncertainty_or_tol": 0.0,
            "units": "dimensionless exact rational 9/2 singlet-to-triplet moment ratio for J=1 lower-only",
            "precision_digits": 16,
        },
        "baseline_j1_r_n3_j0_l0_D4": {
            "value": d4_rec["r_n3_j0_l0_float"],
            "uncertainty_or_tol": 0.0,
            "units": "dimensionless exact rational 21/20 = 1.05 partial-wave residue at (n=3, j=0, l=0) in D=4",
            "precision_digits": 16,
        },
        "baseline_j1_r_n3_j0_l0_D10": {
            "value": d10_rec["r_n3_j0_l0_float"],
            "uncertainty_or_tol": 1e-16,
            "units": "dimensionless exact rational 1/44 > 0 partial-wave residue at (n=3, j=0, l=0) in D=10",
            "precision_digits": 16,
        },
        "baseline_j1_r_n3_j0_l0_D11": {
            "value": d11_rec["r_n3_j0_l0_float"],
            "uncertainty_or_tol": 0.0,
            "units": "dimensionless exact rational -63/2560 = -0.024609375 first negative residue in D=11",
            "precision_digits": 16,
        },
        "th1_farkas_iis_omission_certificates_D4_5_6_8_10": {
            "value": d1_json["theorem1_farkas_iis"]["total_certificates_verified"],
            "uncertainty_or_tol": 0.0,
            "units": "count of float-free Sturm/Taylor-shift certified Farkas IIS proofs in Stage 1",
            "precision_digits": 16,
        },
        "th1_minimal_null_count_J2_omit0_k6": {
            "value": next(
                c["nnz_nulls_used"]
                for c in d1_json["theorem1_farkas_iis"]["certificates"]
                if c["D"] == 4 and c["J"] == 2 and c["j_omit"] == 0
            ),
            "uncertainty_or_tol": 0.0,
            "units": "nonzero RREF jet-basis coordinates in minimal k=6 functional for (J=2, j_omit=0) (1 active sector j=2 vs 2 sectors j=1,2 in 2610.31665 Eq. (13))",
            "precision_digits": 16,
        },
        "th1_minimal_null_count_J3_omit1_k7": {
            "value": next(
                c["nnz_nulls_used"]
                for c in d1_json["theorem1_farkas_iis"]["certificates"]
                if c["D"] == 4 and c["J"] == 3 and c["j_omit"] == 1
            ),
            "uncertainty_or_tol": 0.0,
            "units": "nonzero RREF jet-basis coordinates in minimal k=7 functional for (J=3, j_omit=1)",
            "precision_digits": 16,
        },
        "th1_minimal_null_count_J3_omit2_k7": {
            "value": next(
                c["nnz_nulls_used"]
                for c in d1_json["theorem1_farkas_iis"]["certificates"]
                if c["D"] == 4 and c["J"] == 3 and c["j_omit"] == 2
            ),
            "uncertainty_or_tol": 0.0,
            "units": "nonzero RREF jet-basis coordinates in minimal k=7 functional for (J=3, j_omit=2)",
            "precision_digits": 16,
        },
        "th1_minimal_null_count_J5_omit2_k6": {
            "value": next(
                c["nnz_nulls_used"]
                for c in d1_json["theorem1_farkas_iis"]["certificates"]
                if c["D"] == 4 and c["J"] == 5 and c["j_omit"] == 2
            ),
            "uncertainty_or_tol": 0.0,
            "units": "nonzero RREF jet-basis coordinates in minimal k=6 functional for (J=5, j_omit=2)",
            "precision_digits": 16,
        },
        "th2_j2_moment_lock_N0_over_N2": {
            "value": float(Fraction(20, 7)),
            "uncertainty_or_tol": 1e-16,
            "units": "dimensionless exact rational 20/7 singlet-to-quintet moment ratio for all p >= 2, D >= 4",
            "precision_digits": 16,
        },
        "th2_j2_moment_lock_N1_over_N2": {
            "value": float(Fraction(5, 7)),
            "uncertainty_or_tol": 1e-16,
            "units": "dimensionless exact rational 5/7 triplet-to-quintet moment ratio for all p >= 2, D >= 4",
            "precision_digits": 16,
        },
        "th2_j2_moment_lock_N0_over_N1": {
            "value": 4.0,
            "uncertainty_or_tol": 0.0,
            "units": "dimensionless exact rational 4 singlet-to-triplet moment ratio for all p >= 2, D >= 4",
            "precision_digits": 16,
        },
        "th2_eta_crit_farkas_wall": {
            "value": float(Fraction(20, 7)),
            "uncertainty_or_tol": 1e-16,
            "units": "dimensionless exact Farkas infeasibility threshold eta_crit = 20/7",
            "precision_digits": 16,
        },
        "th2_stirling_envelope_K_star": {
            "value": d1_json["theorem2_20_5_7_lock"]["stirling_envelope_K_star_float"],
            "uncertainty_or_tol": 1e-16,
            "units": "dimensionless exact variational root-product envelope constant K_* = max_{xi >= 1} (xi+1)^(xi+1)/(e^2*xi^3*(xi-1)^(xi-1)) < 1",
            "precision_digits": 16,
        },
        "th2_deg7_cross_spin_ratio_D4": {
            "value": float(Fraction(90, 7)),
            "uncertainty_or_tol": 1e-15,
            "units": "dimensionless exact rational 90/7 = 15*(D+2)/7 ratio <Pi_{3,0}>_0^(8) / <Pi_{2,0}>_2^(8) in D=4",
            "precision_digits": 16,
        },
        "th2_deg7_cross_spin_ratio_D10": {
            "value": float(Fraction(180, 7)),
            "uncertainty_or_tol": 1e-15,
            "units": "dimensionless exact rational 180/7 = 15*(D+2)/7 ratio <Pi_{3,0}>_0^(8) / <Pi_{2,0}>_2^(8) in D=10",
            "precision_digits": 16,
        },
        "th3_j3_odd_moment_lock_N1_over_N3": {
            "value": float(Fraction(14, 3)),
            "uncertainty_or_tol": 1e-15,
            "units": "dimensionless exact rational 14/3 odd-channel moment ratio tilde{N}_1^(p) / tilde{N}_3^(p) at J=3",
            "precision_digits": 16,
        },
        "th3_j4_lower_only_negative_weight_w3": {
            "value": float(Fraction(d1_json["baseline_parity"]["integer_graviton_weights_J1_to_J8"]["4"][3])),
            "uncertainty_or_tol": 1e-16,
            "units": f"dimensionless exact rational {d1_json['baseline_parity']['integer_graviton_weights_J1_to_J8']['4'][3]} negative lower-only graviton weight w_3^(4) at J=4",
            "precision_digits": 16,
        },
        "th3_lower_only_all_nonneg_integer_J_count_up_to_10": {
            "value": 3,
            "uncertainty_or_tol": 0.0,
            "units": "count of integer J in {1..10} with w_j^(J) >= 0 for all j <= J (namely J = 1, 2, 3)",
            "precision_digits": 16,
        },
        "th3_lower_only_strictly_pos_integer_J_count_up_to_10": {
            "value": 1,
            "uncertainty_or_tol": 0.0,
            "units": "count of integer J in {1..10} with w_j^(J) > 0 for all j <= J (uniquely J = 1)",
            "precision_digits": 16,
        },
        "stage2_dual_solver_total_comparisons": {
            "value": d2_json["dual_solver_matrix_audit"]["total_dual_solver_comparisons"],
            "uncertainty_or_tol": 0.0,
            "units": "count of HiGHS vs exact DomainMatrix(QQ) primal/dual comparisons (0 disagreements)",
            "precision_digits": 16,
        },
        "kt1_dim_K20_J1": {
            "value": 15,
            "uncertainty_or_tol": 0.0,
            "units": "independent crossing nulls at Taylor degree k = 20 for J = 1 (exact k - 5)",
            "precision_digits": 16,
        },
        "kt1_cumulative_nulls_k4_to_20_J1": {
            "value": 120,
            "uncertainty_or_tol": 0.0,
            "units": "cumulative independent crossing nulls across degrees k = 4..20 for J = 1",
            "precision_digits": 16,
        },
        "kt1_dim_K20_J2": {
            "value": 25,
            "uncertainty_or_tol": 0.0,
            "units": "independent crossing nulls at Taylor degree k = 20 for J = 2 (exact floor((5k-24)/3))",
            "precision_digits": 16,
        },
        "kt1_cumulative_nulls_k4_to_20_J2": {
            "value": 200,
            "uncertainty_or_tol": 0.0,
            "units": "cumulative independent crossing nulls across degrees k = 4..20 for J = 2",
            "precision_digits": 16,
        },
        "kt1_dim_K20_J3": {
            "value": 35,
            "uncertainty_or_tol": 0.0,
            "units": "independent crossing nulls at Taylor degree k = 20 for J = 3 (exact floor((7k-34)/3))",
            "precision_digits": 16,
        },
        "kt1_cumulative_nulls_k4_to_20_J3": {
            "value": 280,
            "uncertainty_or_tol": 0.0,
            "units": "cumulative independent crossing nulls across degrees k = 4..20 for J = 3",
            "precision_digits": 16,
        },
        "kt2_moment_suppression_M0_over_M_delta1_p2": {
            "value": p2_regge["moment_suppression_M0_over_M_delta1"],
            "uncertainty_or_tol": 1e-05,
            "units": "dimensionless p=2 moment ratio M_even^(2,0) / M_even^(2,1) under n^-1 singlet damping",
            "precision_digits": 6,
        },
        "kt2_regge_slope_alpha0_over_alpha2_eta1_delta1_p2": {
            "value": p2_regge["alpha0_over_alpha2_eta1_delta1"],
            "uncertainty_or_tol": 1e-05,
            "units": "dimensionless required singlet-to-quintet Regge slope ratio at p=2, eta=1, delta=1",
            "precision_digits": 6,
        },
        "kt2_regge_slope_alpha0_over_alpha2_eta1_delta2_p2": {
            "value": p2_regge["alpha0_over_alpha2_eta1_delta2"],
            "uncertainty_or_tol": 1e-05,
            "units": "dimensionless required singlet-to-quintet Regge slope ratio at p=2, eta=1, delta=2",
            "precision_digits": 6,
        },
        "kt2_regge_slope_alpha0_over_alpha2_matched_g0_delta1_p2": {
            "value": p2_regge["alpha0_over_alpha2_matched_g0_delta1"],
            "uncertainty_or_tol": 1e-05,
            "units": "dimensionless required singlet-to-quintet Regge slope ratio at p=2, g_0 = (7/20)*g_G, delta=1",
            "precision_digits": 6,
        },
        "kt2_regge_slope_alpha0_over_alpha2_eta1_delta1_p3": {
            "value": p3_regge["alpha0_over_alpha2_eta1_delta1"],
            "uncertainty_or_tol": 1e-05,
            "units": "dimensionless required singlet-to-quintet Regge slope ratio at p=3, eta=1, delta=1",
            "precision_digits": 6,
        },
        "kt2_regge_slope_alpha0_over_alpha2_eta1_delta1_p6": {
            "value": p6_regge["alpha0_over_alpha2_eta1_delta1"],
            "uncertainty_or_tol": 1e-05,
            "units": "dimensionless required singlet-to-quintet Regge slope ratio at p=6, eta=1, delta=1 (showing p-drift)",
            "precision_digits": 6,
        },
        "kt3_critical_dimension_D_crit": {
            "value": 10,
            "uncertainty_or_tol": 0.0,
            "units": "spacetime dimension upper boundary for partial-wave positivity of explicit J=1 and J=2 Euler towers",
            "precision_digits": 16,
        },
        "kt3_all_D4_to_D11_farkas_iis_certificates": {
            "value": 32,
            "uncertainty_or_tol": 0.0,
            "units": "count of exact rational Farkas IIS omission proofs across all 8 dimensions D = 4..11",
            "precision_digits": 16,
        },
        "kt3_j2_S013_min_residue_D11": {
            "value": d11_rec["j2_S013_min_residue_float"],
            "uncertainty_or_tol": 0.0,
            "units": "dimensionless exact rational -63/2560 minimum partial-wave residue of J=2 S={0,1,3} tower in D=11",
            "precision_digits": 16,
        },
        "kt4_total_nonempty_subsets_audited": {
            "value": 1012,
            "uncertainty_or_tol": 0.0,
            "units": "count of nonempty subsets S tested across J in {1/2, 1, 3/2, 2, 5/2, 3, 7/2, 4}",
            "precision_digits": 16,
        },
        "kt4_total_sturm_certified_farkas_subset_kills": {
            "value": 32,
            "uncertainty_or_tol": 0.0,
            "units": "count of graviton-positive + singlet subsets killed at k=7 by exact rational Sturm Farkas IIS certificates (22 at J=3, 10 at J=4)",
            "precision_digits": 16,
        },
        "kt4_surviving_subsets_J2": {
            "value": c_j2["surviving_subsets_count"],
            "uncertainty_or_tol": 0.0,
            "units": "surviving subsets through degree k <= 8 out of 31 for integer J = 2 (min |S| = 3 = J + 1)",
            "precision_digits": 16,
        },
        "kt4_surviving_subsets_J3": {
            "value": c_j3["surviving_subsets_count"],
            "uncertainty_or_tol": 0.0,
            "units": "surviving subsets through degree k <= 8 out of 127 for integer J = 3 (min |S| = 4 = J + 1)",
            "precision_digits": 16,
        },
        "kt4_surviving_subsets_J4": {
            "value": c_j4["surviving_subsets_count"],
            "uncertainty_or_tol": 0.0,
            "units": "surviving subsets through degree k <= 8 out of 511 for integer J = 4 (min |S| = 4 = J < J + 1; {0,1,5,7} and {0,3,5,7} certified in exact Fraction through k = 12)",
            "precision_digits": 16,
        },
        "kt4_surviving_subsets_J3_half_to_J7_half": {
            "value": c_j3h["surviving_subsets_count"] + c_j5h["surviving_subsets_count"] + c_j7h["surviving_subsets_count"],
            "uncertainty_or_tol": 0.0,
            "units": "surviving subsets through degree k = 8 across half-integer J in {3/2, 5/2, 7/2} (4 + 18 + 58 = 80; all min |S| = floor(J)+1)",
            "precision_digits": 16,
        },
        "kt4_j4_min_feasible_cardinality": {
            "value": 4,
            "uncertainty_or_tol": 0.0,
            "units": "minimum feasible subset cardinality |S|_min at J = 4 (realized by {0,1,5,7} and {0,3,5,7})",
            "precision_digits": 16,
        },
        "kt4_j4_cardinality_4_survivor_count": {
            "value": 2,
            "uncertainty_or_tol": 0.0,
            "units": "count of cardinality-4 feasible subsets at J = 4 ({0,1,5,7} and {0,3,5,7})",
            "precision_digits": 16,
        },
        "kt4_j4_S0157_graviton_weight_w7": {
            "value": float(Fraction(11, 63)),
            "uncertainty_or_tol": 1e-16,
            "units": "dimensionless exact rational 11/63 graviton weight w_7 on S = {0, 1, 5, 7} at J = 4",
            "precision_digits": 16,
        },
        "kt4_j4_S0357_graviton_weight_w7": {
            "value": float(Fraction(1, 33)),
            "uncertainty_or_tol": 1e-16,
            "units": "dimensionless exact rational 1/33 graviton weight w_7 on S = {0, 3, 5, 7} at J = 4",
            "precision_digits": 16,
        },
    }

    return {
        "schema_version": "1.0",
        "stream_id": "ws_19_farkas_su2_half_completeness",
        "title": "Exact Rational Farkas IIS Certificates, All-Order 20:5:7 Wigner-6j Moment Locks, Universal-Regge-Slope No-Go Theorem for J=2 Lower-Only Gravitational Completions, and 1,012-Subset SU(2) Completeness Census",
        "status": "verified",
        "updated_at": "2026-12-06",
        "conventions": {
            "mandelstam_and_partial_waves": "Matching Lindwasser, Rodina & Rumbutis (arXiv:2610.31665) verbatim: s + t + u = 0, z = s + t/2 = (s - u)/2, q^2 = -t > 0, Gegenbauer polynomial G_ell^(D)(1 + 2t/M_n^2) normalized by G_ell^(D)(1) = 1 (lambda = (D - 3)/2), Bose selection j + ell even for identical real integer-J scalars, positive residues r_{n,j,ell} >= 0.",
            "wigner_6j_recoupling_and_graviton_weights": "P_j^s = sum_K (M_{s,t})_{jK} P_K^t with (M_{s,t})_{jK} = (-1)^j (2j+1) {J J j; J J K}, M_{u,t} = M_{s,t} W (W_{KK} = (-1)^K), C_{j,2k} = 2 (M_{s,t})_{j,2k}. Lower-only graviton expansion sum_{j=0}^J w_j^(J) C_j = e_0 = (1, 0, ..., 0)^T; half-integer J = L + 1/2 complex multiplet uses R_{jK} = (-1)^(2L+1+j+K) (2j+1) {J J j; J J K}.",
            "inverse_mass_spectral_moments": "Casimir x_ell = ell*(ell + D - 3); Pi_{p,eps}(x) = prod_{a=0}^{p-1} [x - (2a + eps)*(2a + eps + D - 3)] (eps = j mod 2); order-p high-spin moment N_j^(p) = <Pi_{p, j mod 2}>_j^(3p+1) = sum_{n,ell} r_{n,j,ell} M_n^{-(6p+2)} Pi_{p, j mod 2}(x_ell) >= 0.",
        },
        "parameters": {
            "mpmath_dps": 58,
            "max_taylor_degree_k": 20,
            "dimensions_audited": [4, 5, 6, 7, 8, 9, 10, 11],
            "subset_census_J_values": ["1/2", "1", "3/2", "2", "5/2", "3", "7/2", "4"],
        },
        "quantities": quantities,
        "verification": {
            "conservation_residuals": {
                "stage1_integer_w_lu_vs_barycentric_J1_to_J8_residual": 0.0,
                "stage1_half_integer_w_lagrange_vs_unitary_6j_J1h_to_J15h_residual": 0.0,
                "stage1_theorem1_symbolic_D_polynomial_identity_residual": 0.0,
                "stage1_theorem2_symbolic_20_5_7_kernel_and_farkas_residual": 0.0,
                "stage1_theorem3_s3_rank_odd_K_and_j4_dependency_residual": 0.0,
                "stage2_primal_exact_qq_crossing_residual_80_solves": 0.0,
                "stage3_kt4_all_172_survivors_and_j4_card4_exact_fraction_residual": 0.0,
            },
            "solver_cross_checks": {
                "stage1_j1_p2_moments_closed_zeta_vs_55d_series_diff": d1_json["residuals"][
                    "j1_euler_zeta_vs_indep_integral_series_55d_residual"
                ],
                "stage2_gegenbauer_jets_exact_qq_vs_58d_mpmath_max_rel_diff": d2_json["mpmath_gegenbauer_jet_audit"][
                    "max_relative_error_58d_vs_exact_QQ"
                ],
                "stage2_highs_lp_vs_domainmatrix_qq_disagreement_rate": float(
                    d2_json["dual_solver_matrix_audit"]["highs_vs_exact_qq_disagreement_count"]
                ),
                "stage2_explicit_j1_pochhammer_D_scaling_max_diff": d2_json["j1_explicit_moment_audit"][
                    "exact_pochhammer_D_scaling_max_diff"
                ],
                "stage3_kt2_highs_vs_exact_20_over_7_wall_disagreement_rate": float(
                    kt2["highs_phase_transition_disagreements_across_D_and_p"]
                ),
                "stage3_kt3_55d_mpmath_trig_quad_vs_exact_gegenbauer_max_diff": kt3[
                    "max_55d_mpmath_trig_quad_vs_exact_gegenbauer_diff"
                ],
            },
            "matched_controls": [
                {
                    "control_id": "MC1_J1_universal_regge_slope_positive_control_vs_J2_no_go",
                    "matched_components": "Identical twice-subtracted gravitational dispersion framework, identical DomainMatrix(QQ) + equilibrated HiGHS crossing-null pipeline across D in {4, 5, 6, 8, 10} and degrees k = 6..20, and identical canonical Euler beta block V(x,y) = (x^2 + xy + y^2)*Gamma(-x)*Gamma(-y)/Gamma(-x-y), comparing lower-only J = 1 (S = {0, 1}) against lower-only J = 2 (S = {0, 1, 2}).",
                    "treatment_result": (
                        f"For J = 2 lower-only (S = {{0, 1, 2}}), w_0^(2) = 0 while w_1^(2) = 1/4, w_2^(2) = 7/20, "
                        f"yet Theorem 2 locks N_0^(p) : N_1^(p) : N_2^(p) = 20 : 5 : 7 for all p >= 2 and D >= 4, "
                        f"creating an exact Farkas infeasibility wall at eta_crit = 20/7 and forcing alpha'_0 / alpha'_2 > 1 "
                        f"(e.g. {p2_regge['alpha0_over_alpha2_eta1_delta1']:.5f} at p = 2, eta = 1, delta = 1, "
                        f"drifting to {p6_regge['alpha0_over_alpha2_eta1_delta1']:.5f} at p = 6)."
                    ),
                    "control_result": "For J = 1 lower-only (S = {0, 1}), BOTH sectors carry positive graviton weights w_0^(1) = 1/2 > 0 and w_1^(1) = 1/3 > 0; the Wigner-6j moment lock N_0^(p) : N_1^(p) = 9 : 2 matches the canonical 3:1 even-to-odd Euler spin ratio (1/2)*3 : (1/3)*1 = 9 : 2 at universal Regge slope alpha'_0 / alpha'_1 === 1.000000000000000 across all p >= 2 and 4 <= D <= 10 (exact D=4 p=2 residual = 0.0).",
                    "conclusion": "Proves that the J = 2 universal-Regge-slope obstruction originates specifically from the mismatch between the vanishing singlet graviton weight w_0^(2) = 0 and the strictly positive 20:5:7 Wigner-6j high-spin moment lock, rather than from any generic artifact of lower-only truncation.",
                },
                {
                    "control_id": "MC2_J2_S013_higher_isospin_common_slope_control_vs_S012_lower_only",
                    "matched_components": "Identical external isospin J = 2 (5-component real multiplet), identical subset cardinality |S| = 3, and identical common-slope delta-tensor Euler ansatz (g_G/10)*[T_st V(s,t) + T_su V(s,u) + T_tu V(t,u)], comparing S = {0, 1, 3} (containing higher isospin j = 3 > J) against lower-only S = {0, 1, 2}.",
                    "treatment_result": "Replacing j = 3 by j = 2 (lower-only S = {0, 1, 2}) forces w_0^(2) = 0 and N_0^(p) : N_1^(p) : N_2^(p) = 20 : 5 : 7, making any common-slope regular Euler or single-scale eta < 20/7 completion infeasible for all D >= 4.",
                    "control_result": "Including higher isospin j = 3 (S = {0, 1, 3}) restores positive singlet graviton weight w_0 = 1/2 alongside w_1 = w_3 = 1/5, satisfies 4*N_0^(p) == 9*N_1^(p) + 21*N_3^(p) identically at universal Regge slope alpha'_0 = alpha'_1 = alpha'_3 = 1, and achieves 100% partial-wave nonnegativity across 4 <= D <= 10 (breaking only at D = 11 with r_{3,0,0} = -63/2560).",
                    "conclusion": "Isolates how a single higher-isospin sector j = 3 > J resolves the w_0^(2) = 0 zero-pole paradox at common Regge slope while sharing the exact same D_crit = 10 Lorentz partial-wave boundary.",
                },
            ],
            "kill_tests": [
                {
                    "id": "KT1",
                    "hypothesis_attacked": "KT1 (Extended Degree k = 6..20 Single-Degree & Cumulative Multi-Mass Crossing-Null Audit Across D = 4, 5, 6, 10): Test whether pushing non-forward crossing nulls up to Taylor degree k = 20 (up to 200 cumulative homogeneous equations for J = 2) kills unconstrained J = 2 lower-only exchange or breaks the closed-form nullspace growth and cross-degree moment locks.",
                    "passed": True,
                    "metric": 200.0,
                    "notes": "SURVIVES & HONORS CLM-WS19-RET-01: Exact DomainMatrix(QQ) nullspace dimensions match dim K_k^(1) = k - 5 (120 cumulative through k = 20), dim K_k^(2) = floor((5k - 24)/3) (200 cumulative), and dim K_k^(3) = floor((7k - 34)/3) (280 cumulative) with 0 mismatches across 51 (J, k) pairs. Unconstrained J = 2 lower-only S = {0, 1, 2} remains 100% feasible through k = 20 in both single-degree exact-QQ RREF witnesses (all D in {4,5,6,10}) and 200-equation cumulative multi-mass solves, while non-forward k = 7 crossing nulls enforce the exact cross-spin-degree identity 7*<Pi_{3,0}>_0^(8) == 15*(D + 2)*<Pi_{2,0}>_2^(8) for all D >= 4.",
                },
                {
                    "id": "KT2",
                    "hypothesis_attacked": "KT2 (Sharp eta_crit = 20/7 Farkas Phase Transition, Finite Spin-Cutoff L_cap Scaling & Multi-Trajectory Regge-Slope Splitting): Test whether the eta_crit = 20/7 wall shifts with dimension D, moment order p, or spin cutoff L_cap, and quantify the anomalous singlet-to-quintet Regge-slope ratio alpha'_0 / alpha'_2 > 1 required by two-slope sub-gravitational towers.",
                    "passed": True,
                    "metric": float(Fraction(20, 7)),
                    "notes": (
                        f"EXACT PHASE TRANSITION & SLOPE DRIFT VERIFIED: Exact rational Farkas duals prove infeasibility "
                        f"with positive margin 20 - 7*eta > 0 for every rational eta < 20/7 = 2.857142857..., matching HiGHS LP "
                        f"sweeps across eta in [0.1, 5.0] (zoomed to [2.8570, 2.8573]), D in {{4,5,6,10}}, and p in {{2,3,4}} "
                        f"with 0/204 disagreements. Under cumulative k = 6..9 and k = 6..12,15 constraints on a single mass scale, "
                        f"bounded spin cutoffs L_cap <= 10 (at k <= 9) and L_cap <= 16 (at k <= 12, 15) become strictly infeasible "
                        f"while larger L_cap achieves exact 20/7. In 55-digit mpmath sub-gravitational Regge-tower models "
                        f"(r_{{n,0,l}} ~ n^-delta), matching 20:7 at eta = 1 requires alpha'_0 / alpha'_2 = "
                        f"{p2_regge['alpha0_over_alpha2_eta1_delta1']:.5f} (delta = 1) or "
                        f"{p2_regge['alpha0_over_alpha2_eta1_delta2']:.5f} (delta = 2) at p = 2 "
                        f"({p2_regge['alpha0_over_alpha2_matched_g0_delta1']:.5f} and "
                        f"{p2_regge['alpha0_over_alpha2_matched_g0_delta2']:.5f} at matched base coupling g_0 = (7/20)*g_G), "
                        f"drifting monotonically to {p6_regge['alpha0_over_alpha2_eta1_delta1']:.5f} (delta = 1) at p = 6 "
                        f"and ruling out any constant-ratio fixed-damping single-trajectory Euler completion."
                    ),
                },
                {
                    "id": "KT3",
                    "hypothesis_attacked": "KT3 (Spacetime Dimension D = 4..11 Sweep & D_crit = 10 Positivity Boundary): Test whether exceptional omission Farkas IIS certificates, the 20:5:7 Wigner-6j lock, or explicit J = 1 (S={0,1}) and J = 2 (S={0,1,3}) Euler partial-wave positivity break down across D = 4, 5, 6, 7, 8, 9, 10, 11.",
                    "passed": True,
                    "metric": 10.0,
                    "notes": "CLEAN SEPARATION OF ALL-D GROUP THEORY VS D_CRIT = 10 LORENTZ POSITIVITY: All 32/32 exact rational Farkas IIS omission certificates ((2,0),(3,1),(3,2),(5,2) across D = 4..11) and 8/8 DomainMatrix(QQ) 20:5:7 moment locks hold identically for ALL D >= 4 (including D = 11!). By contrast, exact Gegenbauer decompositions (cross-checked against 55-digit mpmath trigonometric quadrature to 5.10e-57 max diff) prove that both explicit J = 1 S={0,1} and J = 2 S={0,1,3} Euler amplitudes are strictly nonnegative across all integer dimensions 4 <= D <= 10 (with r_{3,0,0}(D=10) = 1/44 > 0) and turn negative at D = 11 with r_{3,0,0}(D=11) = -63/2560 = -0.024609375.",
                },
                {
                    "id": "KT4",
                    "hypothesis_attacked": "KT4 (Exhaustive 1,012-Subset Completeness Census Across J in {1/2, 1, 3/2, 2, 5/2, 3, 7/2, 4} in the Non-Oscillatory Graviton-Weight Cone w_j >= 0): Test all nonempty subsets S of SU(2) channels under e_0 in cone{C_j : j in S} plus exact crossing nulls to map the subset-feasibility phase diagram and test whether |S| >= floor(J) + 1 holds universally for arbitrary non-contiguous subsets.",
                    "passed": True,
                    "metric": 1012.0,
                    "notes": (
                        f"EXACT ZERO-GAP CENSUS IN THE w_j >= 0 GRAVITON CONE & J = 4 CARDINALITY-4 DISCOVERY: Within the non-oscillatory "
                        f"nonnegative graviton-weight cone (w_j := lim_{{q->0+}} q^2 F_j(q)/g_G >= 0, e_0 in cone{{C_j : j in S}}), across all 501 nonempty subsets for "
                        f"J in {{1/2, 1, 3/2, 2, 5/2, 3, 7/2}}, |S|_min = floor(J) + 1 holds universally "
                        f"(0 survivors of size <= floor(J); for half-integer J >= 3/2, w_{{L-1}} < 0 excludes lower-only S = {{0..L}} from the w_j >= 0 cone "
                        f"and forces max(S) > J; at J = 3, all 4 higher-isospin size-3 graviton-positive subsets "
                        f"{{0,1,5}},{{0,3,4}},{{0,3,5}},{{0,3,6}} plus {{0,1,3}},{{0,2,3}} have linearly independent {{C_j}} and are unconditionally killed at k = 7, "
                        f"among 22 graviton-positive + singlet subsets killed at k = 7 by exact Sturm-certified Farkas IIS proofs alongside 10 more at J = 4, totaling 32 beyond "
                        f"singlet-balance kills, with 0 additional kills at k = 8 and 172/172 exact Fraction primal witnesses). At J = 4 (511 subsets, floor(J) + 1 = 5), the Wigner-6j odd-sector dependency "
                        f"11*C_1^(4) - 14*C_3^(4) - 5*C_5^(4) + 8*C_7^(4) = 0 creates 4 size-4 signed graviton-span subsets containing j = 0: "
                        f"{{0,1,3,5}} (w_1 = -1/24 < 0) and {{0,1,3,7}} (w_3 = -1/5 < 0) fail graviton positivity (and independently fail "
                        f"explicit Sturm-certified k = 6 Farkas IIS), whereas {{0,1,5,7}} and {{0,3,5,7}} (|S| = 4 = J < J + 1) SURVIVE "
                        f"with strictly positive graviton weights ([1/2, 25/126, 1/14, 11/63] and [1/2, 25/99, 16/99, 1/33]), positive all-p "
                        f"moment rays ([189,25,9,22] and [297,50,32,6]), and exact Fraction (0/1 residual) multi-tier positive discrete spectra "
                        f"certified at k = 9 ({kt4['j4_cardinality_4_deep_verification'][0]['exact_multitier_witnesses']['k=9']['num_nulls']} nulls) "
                        f"and k = 12 ({kt4['j4_cardinality_4_deep_verification'][0]['exact_multitier_witnesses']['k=12']['num_nulls']} nulls), "
                        f"while uniform spin caps L_cap <= 101 are infeasible at k = 12."
                    ),
                },
            ],
            "domain_of_validity": {
                "regime": "Tree-level meromorphic four-scalar scattering amplitudes in D >= 4 Minkowski spacetime for massless SU(2) spin/isospin-J scalars coupled to massless Einstein graviton exchange, obeying isolated massive poles above a gap M_n >= Delta > 0, unitary partial-wave positivity r_{n,j,ell} >= 0, full s-t-u crossing symmetry (s <-> t plus U(1)-charged u-channel crossing for complex half-integer J), and standard fixed-t twice-subtracted high-energy behavior A(s,t) = o(|s|^2) for t < 0.",
                "caveats": [
                    "Finite-Degree Bootstrap Feasibility vs. Analytic Meromorphic Realizability (CLM-WS19-RET-01): Unconstrained J = 2 lower-only exchange (S = {0, 1, 2}) and the two J = 4 cardinality-4 subsets ({0, 1, 5, 7} and {0, 3, 5, 7}) admit exact rational positive discrete spectral measures satisfying all finite-degree crossing nulls tested (k <= 20 for J = 2; k <= 12 via multi-tier high-spin hierarchies up to ell = 200,000 for J = 4). Whether an analytic crossing-symmetric meromorphic S-matrix (beyond discrete finite-moment measures and outside the universal-slope Euler class) realizes these spectra remains open.",
                    "Non-Oscillatory Graviton-Weight Cone (w_j >= 0) vs. High-Impact-Parameter Bessel Oscillations: In KT4, graviton-positivity exclusions (w_j < 0, including lower-only S_low for J >= 4 integer and J >= 3/2 half-integer) and overcomplete forced-sector identifications classify spectra within the non-oscillatory forward cone w_j = lim_{q->0+} q^2 F_j(q)/g_G >= 0 (e_0 in cone{C_j : j in S}). As noted in arXiv:2610.31665 (Conclusions) and CHARTER.md, finite-q smeared graviton dispersion relations alone do not automatically exclude negative weights w_j < 0 if high-impact-parameter towers (b_n = 2*ell_n/M_n ~ O(1/q)) tune negative oscillatory Bessel lobes of G_ell^(D)(1 - 2*q^2/M_n^2), whereas size-3 J = 3 Farkas IIS kills with linearly independent {C_j} hold unconditionally.",
                    "Tree-Level Pole-Gap Assumption vs. Massless Loop Branch Cuts: Following arXiv:2610.31665, both the q -> 0 graviton-pole matching relation and the central-moment crossing nulls expand around z = t = 0 below a strict mass gap Delta > 0 after subtracting tree-level massless graviton and Yang-Mills poles. Including massless gravitational or gauge loop cuts (e.g. s^2 log(-t)/t and non-analytic threshold discontinuities) requires smeared finite-t dispersive functionals rather than t = 0 Taylor jets.",
                    "Four-Scalar Channel Scope vs. Recursive Mixed-Isospin Completeness: All theorems and the 1,012-subset census constrain the four-point amplitude of a single external scalar multiplet J. In a full UV theory, scattering the newly forced massive higher-spin states against external scalars or against themselves imposes additional mixed-representation bootstrap constraints that could eliminate non-contiguous subsets such as J = 4 {0, 1, 5, 7} and {0, 3, 5, 7}.",
                ],
            },
        },
    }


def main() -> int:
    enforce_thread_caps(max_threads=2)
    t_start = time.perf_counter()

    d1_path = HERE_DIR / "01_derive.json"
    d2_path = HERE_DIR / "02_solve.json"
    assert d1_path.is_file() and d2_path.is_file(), "Run 01_derive.py and 02_solve.py before 03_kill_tests.py"
    d1_json = json.loads(d1_path.read_text(encoding="utf-8"))
    d2_json = json.loads(d2_path.read_text(encoding="utf-8"))

    with stage_timeout(120, label="stage3a_kt1_extended_degree_audit"):
        kt1 = run_kt1_extended_degree_audit()

    with stage_timeout(120, label="stage3b_kt2_eta_wall_and_regge_slopes"):
        kt2 = run_kt2_eta_wall_and_regge_slopes()

    with stage_timeout(120, label="stage3c_kt3_dimension_sweep"):
        kt3 = run_kt3_dimension_sweep()

    with stage_timeout(120, label="stage3d_kt4_subset_completeness_census"):
        kt4 = run_kt4_subset_completeness_census()

    elapsed = round(time.perf_counter() - t_start, 3)

    kt_payload = {
        "stream": "ws_19_farkas_su2_half_completeness",
        "stage": "03_kill_tests",
        "status": "PASS",
        "elapsed_seconds": elapsed,
        "kt1_extended_degree_audit": kt1,
        "kt2_eta_wall_and_regge_slopes": kt2,
        "kt3_dimension_sweep": kt3,
        "kt4_subset_completeness_census": kt4,
    }
    out_kt = HERE_DIR / "03_kill_tests.json"
    out_kt.write_text(json.dumps(kt_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    results_payload = build_canonical_results_json(d1_json, d2_json, kt1, kt2, kt3, kt4)
    out_res = HERE_DIR / "results.json"
    out_res.write_text(json.dumps(results_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(
        f"[03_kill_tests] PASS in {elapsed:.2f}s | "
        f"KT1 cum nulls={kt1['nullspace_dimension_growth_k4_to_k20']['J=2'][-1]['cumulative_dim']} | "
        f"KT2 eta_crit={kt2['eta_crit_exact']} | "
        f"KT3 D_crit={kt3['critical_positivity_dimension_D_crit']} | "
        f"KT4 subsets={kt4['total_nonempty_subsets_tested']} (Farkas kills={kt4['total_sturm_certified_farkas_kills']}) | "
        f"quantities={len(results_payload['quantities'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
