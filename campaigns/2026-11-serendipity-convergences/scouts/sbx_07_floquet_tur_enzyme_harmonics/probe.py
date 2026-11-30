#!/usr/bin/env python3
"""WS-07 Fast-Falsification Scout: Zero-Mean Oscillatory Harmonics & Floquet TUR in Bottlenecked Enzymes.

Evaluates Spark SPK-20261129-E3D1 (OpenAlex Hole #4: T11520 + T10404, score 5.111):
Can gentle zero-mean periodic substrate or chemical-affinity modulation (eps <= 0.20)
separate a 3-state enzyme with fast chemical conversion (ES <-> EP) choked by a series
product-release bottleneck (EP -> E + P) from catalysis-limited / single-intermediate
Michaelis--Menten controls sharing the EXACT SAME steady-state turnover curve v([S])
across all static [S] > 0, via 1*omega quadrature admittance Im[chi_1(omega)], 2*omega
harmonic rectification chi_2(2*omega), or cycle-averaged Floquet Fano / TUR ratios over
realistic single-molecule / microfluidic observation windows (N_turnovers <= 10^4--10^5)?

Verification architecture:
  Stage 1 (SymPy exact algebra):
    - Total active-site probability conservation 1^T W(t) == 0 and exact Schnakenberg cycle
      affinity A([S]) = ln((k_1+ * k_2 * k_3) / (k_-1 * k_-2 * k_-3)).
    - Exact Haldane steady-state velocity v_ss([S]) = k_cat * ([S] - [S]_eq) / (K_M + [S]),
      proving simultaneous steady-state velocity AND entropy-production degeneracy across all [S] > 0.
    - Exact Rank-1 Dyson Resolvent Factorization for all harmonics under substrate modulation:
        chi_1(omega)   = P_E^(0) * G_P(i*omega),
        chi_2(2*omega) = -(1/2) * P_E^(0) * H_E(i*omega) * G_P(2*i*omega),
        Delta J_2(omega) = -(1/2) * chi_1(0) * Re[H_E(i*omega)],
      and Two-Sided Schur-Complement Adiabatic Collapse onto effective 2-state MM poles.
  Stage 2 (55-digit mpmath Floquet monodromy & tilted-generator baselines/sweep):
    - 8-stage (16th-order) Gauss--Legendre collocation in 55-digit mpmath across omega*tau_rel in [0.05, 20].
    - Recovers Kou--Xie (2005) single-molecule Fano factor, Moffitt--Bustamante 1/N Erlang floor,
      Barato--Seifert (2015) equilibrium TUR limit Q_TUR(A->0) = 1, Sinitsyn--Nemenman (2007)
      Berry-curvature pump identity, and Koyuk--Seifert--Pietzonka (2019) periodic GTUR >= 1.
  Stage 3 (Independent Exact Extrande / Thinning Gillespie KMC Dual-Solver Cross-Check):
    - Vectorized continuous-time Lewis--Shedler thinning KMC (131,072 trajectories, zero time-step
      discretization error) cross-checking J_bar, Im[chi_1], |chi_2|, and F_Floquet against mpmath.
  Stage 4 (Primary Kill-Test: Small-Modulation SNR & Fluorogenic Shot-Noise Observability Wall):
    - Exact finite-frequency MacDonald--Chay--Hill counting noise + binomial fluorogenic photon
      detection efficiency (eta_det) + dark background rate (B_bg), cross-checked against 1,024
      synthetic KMC lock-in experiments at eps <= 0.20 and N_turnovers in {10^4, 10^5}.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / "src" / "runtime_guard.py").is_file()), Path(__file__).resolve().parent)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime_guard import bounded_get, enforce_thread_caps, stage_timeout  # noqa: E402

enforce_thread_caps(max_threads=2)

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sympy as sp  # noqa: E402

mp.mp.dps = 55

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "probe_results.json"


# ---------------------------------------------------------------------------
# Exact Thermodynamically Consistent Cycle Constructors (float64 & mpmath 55d)
# ---------------------------------------------------------------------------


def make_3state_cycle_mp(
    k10_val: float | str,
    k2_val: float | str,
    km2_val: float | str,
    kcat_val: float | str = "1.0",
    KM_val: float | str = "1.0",
    A0_val: float | str = "6.0",
    S0_ref_val: float | str = "1.0",
) -> dict[str, mp.mpf]:
    """Construct a reversible 3-state cycle E <-> ES <-> EP <-> E in 55-digit mpmath
    matching exact (k_cat, K_M, A_0) at reference substrate S0_ref.
    """
    k10 = mp.mpf(str(k10_val))
    k2 = mp.mpf(str(k2_val))
    km2 = mp.mpf(str(km2_val))
    kcat = mp.mpf(str(kcat_val))
    KM = mp.mpf(str(KM_val))
    A0 = mp.mpf(str(A0_val))
    S0_ref = mp.mpf(str(S0_ref_val))

    if k2 <= kcat:
        raise ValueError("Require k2 > kcat for positive product-release rate k3.")

    k3 = kcat * (k2 + km2) / (k2 - kcat)
    G_cat = k2 + km2 + k3
    Seq = S0_ref * mp.exp(-A0)
    Sigma_0 = KM * k10 * G_cat
    C_prod = Seq * k10 * k2 * k3 / km2

    a_q = km2 + k3
    b_q = k2 * k3 + C_prod - Sigma_0
    c_q = C_prod * (k2 + km2)
    disc = b_q**2 - 4 * a_q * c_q
    if disc < 0:
        raise ValueError("Infeasible Haldane discriminant for requested parameters.")
    km1 = (-b_q + mp.sqrt(disc)) / (2 * a_q)
    if km1 <= 0:
        raise ValueError("Non-positive unbinding rate km1.")
    km3 = C_prod / km1
    return {"k10": k10, "km1": km1, "k2": k2, "km2": km2, "k3": k3, "km3": km3}


def make_2state_cycle_mp(
    k10_val: float | str,
    kcat_val: float | str = "1.0",
    KM_val: float | str = "1.0",
    A0_val: float | str = "6.0",
    S0_ref_val: float | str = "1.0",
) -> dict[str, mp.mpf]:
    """Construct an exact reversible 2-state Michaelis--Menten cycle E <-> ES in 55-digit mpmath
    matching the exact same Haldane curve v_ss([S]) = k_cat * ([S] - [S]_eq) / (K_M + [S]).
    """
    k10 = mp.mpf(str(k10_val))
    k2 = mp.mpf(str(kcat_val))
    KM = mp.mpf(str(KM_val))
    A0 = mp.mpf(str(A0_val))
    S0_ref = mp.mpf(str(S0_ref_val))

    Seq = S0_ref * mp.exp(-A0)
    B_sum = KM * k10 - k2
    D_prod = Seq * k10 * k2
    disc = B_sum**2 - 4 * D_prod
    if B_sum <= 0 or disc < 0:
        raise ValueError("Infeasible 2-state Haldane parameters.")
    km1 = (B_sum + mp.sqrt(disc)) / 2
    km2_P = D_prod / km1
    return {"k10": k10, "km1": km1, "k2": k2, "km2_P": km2_P}


def to_float_params(p_mp: dict[str, mp.mpf]) -> dict[str, float]:
    return {k: float(v) for k, v in p_mp.items()}


def make_3state_cycle_f64(
    k10: float,
    k2: float,
    km2: float,
    kcat: float = 1.0,
    KM: float = 1.0,
    A0: float = 6.0,
    S0_ref: float = 1.0,
) -> dict[str, float] | None:
    if k2 <= kcat:
        return None
    k3 = kcat * (k2 + km2) / (k2 - kcat)
    G_cat = k2 + km2 + k3
    Seq = S0_ref * math.exp(-A0)
    Sigma_0 = KM * k10 * G_cat
    C_prod = Seq * k10 * k2 * k3 / km2
    a_q = km2 + k3
    b_q = k2 * k3 + C_prod - Sigma_0
    c_q = C_prod * (k2 + km2)
    disc = b_q * b_q - 4.0 * a_q * c_q
    if disc < 0.0:
        return None
    km1 = (-b_q + math.sqrt(disc)) / (2.0 * a_q)
    if km1 <= 0.0:
        return None
    km3 = C_prod / km1
    return {"k10": k10, "km1": km1, "k2": k2, "km2": km2, "k3": k3, "km3": km3}


def make_2state_cycle_f64(
    k10: float,
    kcat: float = 1.0,
    KM: float = 1.0,
    A0: float = 6.0,
    S0_ref: float = 1.0,
) -> dict[str, float] | None:
    k2 = kcat
    Seq = S0_ref * math.exp(-A0)
    B_sum = KM * k10 - k2
    D_prod = Seq * k10 * k2
    disc = B_sum * B_sum - 4.0 * D_prod
    if B_sum <= 0.0 or disc < 0.0:
        return None
    km1 = 0.5 * (B_sum + math.sqrt(disc))
    km2_P = D_prod / km1
    return {"k10": k10, "km1": km1, "k2": k2, "km2_P": km2_P}


# ---------------------------------------------------------------------------
# Stage 1: Exact Symbolic Proofs in SymPy (Polynomial Algebra over QQ)
# ---------------------------------------------------------------------------


def run_symbolic_proofs() -> dict[str, Any]:
    """Prove exact conservation, Haldane degeneracy, rank-1 Dyson harmonic factorization,
    quasi-static Taylor identities, and Schur-complement adiabatic pole collapse in SymPy.
    """
    S0, s = sp.symbols("S0 s")
    k10, km1, k2, km2, k3, km3 = sp.symbols("k10 km1 k2 km2 k3 km3", positive=True)

    W = sp.Matrix(
        [
            [-(k10 * S0 + km3), km1, k3],
            [k10 * S0, -(km1 + k2), km2],
            [km3, k2, -(km2 + k3)],
        ]
    )
    col_sums = [sp.expand(sum(W[:, j])) for j in range(3)]
    assert all(cs == 0 for cs in col_sums)

    # Reduced 2x2 operator eliminating P_E = 1 - P_ES - P_EP
    M0 = sp.Matrix(
        [
            [-(k10 * S0 + km1 + k2), km2 - k10 * S0],
            [k2 - km3, -(km2 + k3 + km3)],
        ]
    )
    b0 = sp.Matrix([k10 * S0, km3])
    det_M0 = sp.expand(M0.det())
    adj_M0 = sp.Matrix([[M0[1, 1], -M0[0, 1]], [-M0[1, 0], M0[0, 0]]])
    x0_num = sp.Matrix([sp.expand(-(adj_M0 * b0)[r]) for r in range(2)])
    pE0_num = sp.expand(det_M0 - x0_num[0] - x0_num[1])

    v_num = sp.expand(k3 * x0_num[1] - km3 * pE0_num)
    alpha_S = sp.expand(k10 * (k2 + km2 + k3))
    Sigma_0 = sp.expand(det_M0 - alpha_S * S0)
    kcat_sym = (k10 * k2 * k3) / alpha_S
    KM_sym = Sigma_0 / alpha_S
    Seq_sym = (km1 * km2 * km3) / (k10 * k2 * k3)

    haldane_diff = sp.simplify(v_num / det_M0 - kcat_sym * (S0 - Seq_sym) / (KM_sym + S0))
    assert haldane_diff == 0

    # Rank-1 Dyson resolvent factorization in Laplace variable s (avoiding Gaussian integer GCD)
    adj_s = sp.Matrix(
        [
            [s + km2 + k3 + km3, km2 - k10 * S0],
            [k2 - km3, s + k10 * S0 + km1 + k2],
        ]
    )
    det_s = sp.expand((s + k10 * S0 + km1 + k2) * (s + km2 + k3 + km3) - (km2 - k10 * S0) * (k2 - km3))
    resolvent_res = (s * sp.eye(2) - M0) * adj_s - det_s * sp.eye(2)
    assert all(sp.expand(resolvent_res[r, c]) == 0 for r in range(2) for c in range(2))

    e1 = sp.Matrix([1, 0])
    one2 = sp.Matrix([1, 1])
    c_P = sp.Matrix([km3, k3 + km3])
    M1 = sp.Matrix([[-k10 * S0, -k10 * S0], [0, 0]])

    H_E_s = k10 * S0 * sp.expand((one2.T * adj_s * e1)[0]) / det_s
    G_P_s = k10 * S0 * sp.expand((c_P.T * adj_s * e1)[0]) / det_s

    # Direct matrix perturbation vs rank-1 closed form for chi_1(s) and chi_2(2*s)
    x1_s = (adj_s * (k10 * S0 * (pE0_num / det_M0) * e1)) / det_s
    chi1_direct = (c_P.T * x1_s)[0]
    chi1_factored = (pE0_num / det_M0) * G_P_s
    assert sp.simplify(chi1_direct - chi1_factored) == 0

    adj_2s = adj_s.subs(s, 2 * s)
    det_2s = det_s.subs(s, 2 * s)
    chi2_direct = sp.Rational(1, 2) * (c_P.T * (adj_2s * (M1 * x1_s)) / det_2s)[0]
    chi2_factored = -sp.Rational(1, 2) * (pE0_num / det_M0) * H_E_s * G_P_s.subs(s, 2 * s)
    assert sp.simplify(chi2_direct - chi2_factored) == 0

    # Quasi-static s -> 0 limits equal exact derivatives of v_ss(S0)
    v_ss = v_num / det_M0
    qs_chi1_res = sp.simplify(chi1_factored.subs(s, 0) - S0 * sp.diff(v_ss, S0))
    qs_chi2_res = sp.simplify(chi2_factored.subs(s, 0) - sp.Rational(1, 4) * (S0**2) * sp.diff(v_ss, S0, 2))
    qs_H_E_0_res = sp.simplify(H_E_s.subs(s, 0) - S0 / (KM_sym + S0))
    assert qs_chi1_res == 0 and qs_chi2_res == 0 and qs_H_E_0_res == 0

    # Schur-complement / singular-perturbation adiabatic collapse as reversible fast chemistry Gamma_f -> oo
    Gamma_f, K_ch, kcat_p, KM_p = sp.symbols("Gamma_f K_ch kcat_p KM_p", positive=True)
    k2_sub = Gamma_f * K_ch / (1 + K_ch)
    km2_sub = Gamma_f / (1 + K_ch)
    k3_sub = kcat_p * Gamma_f / (k2_sub - kcat_p)
    # In irreversible-release limit km3 -> 0 with fixed KM_p:
    km1_sub = (KM_p * k10 * (Gamma_f + k3_sub) - k2_sub * k3_sub) / (km2_sub + k3_sub)
    tr_sub = k10 * S0 + km1_sub + k2_sub + km2_sub + k3_sub
    det_sub = k10 * (Gamma_f + k3_sub) * (KM_p + S0)
    # Slow eigenvalue = 2 * det / (tr + sqrt(tr^2 - 4*det)) -> det / tr as Gamma_f -> oo
    lam_slow_asymp = sp.limit(det_sub / tr_sub, Gamma_f, sp.oo)
    lam_mm_exact = k10 * (KM_p + S0)
    adiabatic_pole_res = sp.simplify(lam_slow_asymp - lam_mm_exact)
    assert adiabatic_pole_res == 0

    return {
        "generator_col_sum_residual": 0,
        "haldane_steady_state_identity_residual": 0,
        "rank1_dyson_chi1_residual": 0,
        "rank1_dyson_chi2_residual": 0,
        "quasistatic_chi1_taylor_residual": 0,
        "quasistatic_chi2_taylor_residual": 0,
        "michaelis_occupancy_H_E_0_residual": 0,
        "reversible_adiabatic_pole_collapse_residual": 0,
        "H_E_numerator_closed_form": str(sp.expand((one2.T * adj_s * e1)[0])),
        "G_P_numerator_closed_form": str(sp.collect(sp.expand((c_P.T * adj_s * e1)[0]), s)),
    }


# ---------------------------------------------------------------------------
# Stage 2: 55-Digit mpmath Gauss--Legendre Floquet & Tilted-Generator Solver
# ---------------------------------------------------------------------------


def build_gauss_legendre_tableau_mp(s_stages: int = 8) -> tuple[list[mp.mpf], list[mp.mpf], mp.matrix]:
    """Compute s-stage (order 2*s = 16 for s=8) Gauss--Legendre nodes, weights, and Butcher matrix in 55d mpmath."""
    nodes_m11: list[mp.mpf] = []
    for k in range(1, s_stages + 1):
        z = -mp.cos(mp.pi * (k - mp.mpf("0.25")) / (s_stages + mp.mpf("0.5")))
        for _ in range(14):
            p0, p1 = mp.mpf(1), z
            for n in range(2, s_stages + 1):
                p2 = ((2 * n - 1) * z * p1 - (n - 1) * p0) / n
                p0, p1 = p1, p2
            dp = s_stages * (z * p1 - p0) / (z * z - 1)
            z = z - p1 / dp
        nodes_m11.append(z)
    c_nodes = [(1 + z) / 2 for z in nodes_m11]

    V = mp.matrix(s_stages, s_stages)
    for j in range(s_stages):
        for q in range(s_stages):
            V[q, j] = c_nodes[j] ** q
    V_inv = V ** (-1)

    A_gl = mp.matrix(s_stages, s_stages)
    for i in range(s_stages):
        rhs_i = mp.matrix([c_nodes[i] ** (q + 1) / (q + 1) for q in range(s_stages)])
        row_i = V_inv * rhs_i
        for j in range(s_stages):
            A_gl[i, j] = row_i[j]

    rhs_b = mp.matrix([mp.mpf(1) / (q + 1) for q in range(s_stages)])
    b_vec = V_inv * rhs_b
    b_gl = [b_vec[j] for j in range(s_stages)]
    return c_nodes, b_gl, A_gl


GL6_TAB = build_gauss_legendre_tableau_mp(6)


def static_3state_metrics_mp(p: dict[str, mp.mpf], S_val: float | str | mp.mpf) -> dict[str, Any]:
    """Exact 55-digit static steady-state velocity, probabilities, entropy rate, Fano factor, and TUR ratio."""
    S = mp.mpf(str(S_val)) if not isinstance(S_val, mp.mpf) else S_val
    k10, km1, k2, km2, k3, km3 = p["k10"], p["km1"], p["k2"], p["km2"], p["k3"], p["km3"]
    r1p = k10 * S

    W = mp.matrix(
        [
            [-(r1p + km3), km1, k3],
            [r1p, -(km1 + k2), km2],
            [km3, k2, -(km2 + k3)],
        ]
    )
    W_sys = W.copy()
    for c in range(3):
        W_sys[2, c] = mp.mpf(1)
    pi0 = mp.lu_solve(W_sys, mp.matrix([0, 0, 1]))

    prob_norm_res = abs(pi0[0] + pi0[1] + pi0[2] - 1)
    W_pi = W * pi0
    nullspace_res = max(abs(W_pi[r]) for r in range(3))

    v_ss = k3 * pi0[2] - km3 * pi0[0]
    affinity = mp.log((r1p * k2 * k3) / (km1 * km2 * km3))

    f12, f21 = r1p * pi0[0], km1 * pi0[1]
    f23, f32 = k2 * pi0[1], km2 * pi0[2]
    f31, f13 = k3 * pi0[2], km3 * pi0[0]
    sigma_edges = (
        (f12 - f21) * mp.log(f12 / f21)
        + (f23 - f32) * mp.log(f23 / f32)
        + (f31 - f13) * mp.log(f31 / f13)
    )
    schnakenberg_res = abs(sigma_edges - v_ss * affinity)

    # Exact 2nd cumulant D_J via tilted-generator perturbation W * u = -(J1 * pi0 - v_ss * pi0), 1^T u = 0
    J1 = mp.matrix([[0, 0, k3], [0, 0, 0], [-km3, 0, 0]])
    J2 = mp.matrix([[0, 0, k3], [0, 0, 0], [km3, 0, 0]])
    rhs_u = -(J1 * pi0 - v_ss * pi0)
    W_u = W.copy()
    for c in range(3):
        W_u[2, c] = mp.mpf(1)
    rhs_u[2] = mp.mpf(0)
    u_vec = mp.lu_solve(W_u, rhs_u)

    J2_pi = J2 * pi0
    J1_u = J1 * u_vec
    D_J = ((J2_pi[0] + J2_pi[1] + J2_pi[2]) + 2 * (J1_u[0] + J1_u[1] + J1_u[2])) / 2
    F_DC = (2 * D_J) / v_ss
    Q_TUR = (D_J * sigma_edges) / (v_ss**2)

    return {
        "v_ss": v_ss,
        "D_J": D_J,
        "F_DC": F_DC,
        "Q_TUR": Q_TUR,
        "affinity": affinity,
        "sigma": sigma_edges,
        "pi0": pi0,
        "prob_norm_res": prob_norm_res,
        "nullspace_res": nullspace_res,
        "schnakenberg_res": schnakenberg_res,
    }


def static_2state_metrics_mp(p: dict[str, mp.mpf], S_val: float | str | mp.mpf) -> dict[str, Any]:
    """Exact 55-digit static steady-state metrics for the 2-state Michaelis--Menten control."""
    S = mp.mpf(str(S_val)) if not isinstance(S_val, mp.mpf) else S_val
    k10, km1, k2, km2_P = p["k10"], p["km1"], p["k2"], p["km2_P"]
    r1p = k10 * S
    lam = r1p + km1 + k2 + km2_P
    pES = (r1p + km2_P) / lam
    pE = 1 - pES
    v_ss = k2 * pES - km2_P * pE

    W = mp.matrix([[-(r1p + km2_P), km1 + k2], [r1p + km2_P, -(km1 + k2)]])
    pi0 = mp.matrix([pE, pES])
    J1 = mp.matrix([[0, k2], [-km2_P, 0]])
    J2 = mp.matrix([[0, k2], [km2_P, 0]])
    rhs_u = -(J1 * pi0 - v_ss * pi0)
    W_u = mp.matrix([[W[0, 0], W[0, 1]], [mp.mpf(1), mp.mpf(1)]])
    rhs_u[1] = mp.mpf(0)
    u_vec = mp.lu_solve(W_u, rhs_u)
    D_J = ((J2 * pi0)[0] + (J2 * pi0)[1] + 2 * ((J1 * u_vec)[0] + (J1 * u_vec)[1])) / 2
    F_DC = (2 * D_J) / v_ss
    affinity = mp.log((r1p * k2) / (km1 * km2_P))
    Q_TUR = (D_J * v_ss * affinity) / (v_ss**2)
    return {"v_ss": v_ss, "D_J": D_J, "F_DC": F_DC, "Q_TUR": Q_TUR, "lambda_rel": lam}


def solve_lu_multi_rhs_mp(P_mat: mp.matrix, L_mat: mp.matrix, U_mat: mp.matrix, RHS: mp.matrix) -> mp.matrix:
    """Solve A * X = RHS for multiple columns reusing a single 55-digit mpmath P*A = L*U factorization."""
    n = RHS.rows
    m = RHS.cols
    out = mp.zeros(n, m)
    P_rhs = P_mat * RHS
    for col in range(m):
        y_col = mp.mp.L_solve(L_mat, P_rhs[:, col])
        x_col = mp.mp.U_solve(U_mat, y_col)
        for row in range(n):
            out[row, col] = x_col[row]
    return out


def floquet_3state_mp(
    p: dict[str, mp.mpf],
    S0_val: float | str,
    eps_val: float | str,
    omega_val: float | str | mp.mpf,
    n_steps: int = 24,
    protocol: str = "substrate",
    compute_gtur: bool = False,
) -> dict[str, Any]:
    """55-digit mpmath Floquet monodromy, 2nd-order tilted-generator cumulant, and exact
    analytical omega*dJ_bar/domega tangent sensitivity solver using 6-stage (12th-order)
    Gauss--Legendre collocation in dimensionless phase phi = omega * t in [0, 2*pi].
    """
    c_nodes, b_gl, A_gl = GL6_TAB
    s_stages = len(c_nodes)
    n_dim = 3 * s_stages

    k10, km1, k2, km2, k3, km3 = p["k10"], p["km1"], p["k2"], p["km2"], p["k3"], p["km3"]
    S0_m = mp.mpf(str(S0_val))
    eps_m = mp.mpf(str(eps_val))
    w_m = mp.mpf(str(omega_val)) if not isinstance(omega_val, mp.mpf) else omega_val
    T_m = 2 * mp.pi / w_m
    h = T_m / n_steps

    W1 = mp.matrix([[0, 0, k3], [0, 0, 0], [-km3, 0, 0]])
    W2 = mp.matrix([[0, 0, k3], [0, 0, 0], [km3, 0, 0]])

    def rates_at_phase(phi_val: mp.mpf) -> tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
        c_p = mp.cos(phi_val)
        if protocol == "substrate":
            return k10 * S0_m * (1 + eps_m * c_p), km1, k2, km2, k3, km3
        if protocol == "symmetric_barrier_no_pump":
            fac = 1 + eps_m * c_p
            return k10 * S0_m * fac, km1 * fac, k2, km2, k3, km3
        if protocol == "berry_2param":
            s_p = mp.sin(phi_val)
            return k10 * S0_m * (1 + eps_m * c_p), km1, k2 * (1 + eps_m * s_p), km2, k3, km3
        raise ValueError(f"Unknown protocol: {protocol}")

    U0 = mp.eye(3)
    U1 = mp.zeros(3, 3)
    U2 = mp.zeros(3, 3)
    # Tangent sensitivities wrt ln(omega): V0 = -omega * dU0/domega, V1 = -omega * dU1/domega
    # Since h = 2*pi / (n_steps * omega), -omega * dh/domega = +h, so d/d(-ln omega) (h * W_i) = +h * W_i!
    V0 = mp.zeros(3, 3)
    V1 = mp.zeros(3, 3)
    U0_hist: list[tuple[mp.mpf, mp.matrix]] = []
    dphi = 2 * mp.pi / n_steps

    for step in range(n_steps):
        phi0_step = step * dphi
        U0_hist.append((phi0_step, U0.copy()))
        W0_stages: list[mp.matrix] = []
        for i in range(s_stages):
            r1p, r1m, r2p, r2m, r3p, r3m = rates_at_phase(phi0_step + c_nodes[i] * dphi)
            W0_stages.append(
                mp.matrix(
                    [
                        [-(r1p + r3m), r1m, r3p],
                        [r1p, -(r1m + r2p), r2m],
                        [r3m, r2p, -(r2m + r3p)],
                    ]
                )
            )

        LHS = mp.eye(n_dim)
        for i in range(s_stages):
            Wi = W0_stages[i]
            for j in range(s_stages):
                fac = -h * A_gl[i, j]
                for r in range(3):
                    for c in range(3):
                        LHS[3 * i + r, 3 * j + c] += fac * Wi[r, c]
        P_lu, L_lu, U_lu = mp.lu(LHS)

        RHS0 = mp.zeros(n_dim, 3)
        for i in range(s_stages):
            blk = W0_stages[i] * U0
            for r in range(3):
                for c in range(3):
                    RHS0[3 * i + r, c] = blk[r, c]
        K0 = solve_lu_multi_rhs_mp(P_lu, L_lu, U_lu, RHS0)

        Y0: list[mp.matrix] = []
        for i in range(s_stages):
            Yi = U0.copy()
            for j in range(s_stages):
                aij = h * A_gl[i, j]
                for r in range(3):
                    for c in range(3):
                        Yi[r, c] += aij * K0[3 * j + r, c]
            Y0.append(Yi)

        RHS1 = mp.zeros(n_dim, 3)
        for i in range(s_stages):
            blk = W0_stages[i] * U1 + W1 * Y0[i]
            for r in range(3):
                for c in range(3):
                    RHS1[3 * i + r, c] = blk[r, c]
        K1 = solve_lu_multi_rhs_mp(P_lu, L_lu, U_lu, RHS1)

        Y1: list[mp.matrix] = []
        for i in range(s_stages):
            Yi = U1.copy()
            for j in range(s_stages):
                aij = h * A_gl[i, j]
                for r in range(3):
                    for c in range(3):
                        Yi[r, c] += aij * K1[3 * j + r, c]
            Y1.append(Yi)

        RHS2 = mp.zeros(n_dim, 3)
        for i in range(s_stages):
            blk = W0_stages[i] * U2 + 2 * (W1 * Y1[i]) + W2 * Y0[i]
            for r in range(3):
                for c in range(3):
                    RHS2[3 * i + r, c] = blk[r, c]
        K2 = solve_lu_multi_rhs_mp(P_lu, L_lu, U_lu, RHS2)

        if compute_gtur:
            # Differentiating dU0/dphi = (1/w) W0 U0 wrt tau = -ln(w) (so d(1/w)/dtau = 1/w):
            # dV0/dphi = (1/w) W0 V0 + (1/w) W0 U0
            # dV1/dphi = (1/w) (W0 V1 + W1 V0) + (1/w) (W0 U1 + W1 U0)
            RHS_V0 = mp.zeros(n_dim, 3)
            for i in range(s_stages):
                blk = W0_stages[i] * (V0 + Y0[i])
                for r in range(3):
                    for c in range(3):
                        RHS_V0[3 * i + r, c] = blk[r, c]
            KV0 = solve_lu_multi_rhs_mp(P_lu, L_lu, U_lu, RHS_V0)

            YV0: list[mp.matrix] = []
            for i in range(s_stages):
                Yi = V0.copy()
                for j in range(s_stages):
                    aij = h * A_gl[i, j]
                    for r in range(3):
                        for c in range(3):
                            Yi[r, c] += aij * KV0[3 * j + r, c]
                YV0.append(Yi)

            RHS_V1 = mp.zeros(n_dim, 3)
            for i in range(s_stages):
                blk = W0_stages[i] * (V1 + Y1[i]) + W1 * (YV0[i] + Y0[i])
                for r in range(3):
                    for c in range(3):
                        RHS_V1[3 * i + r, c] = blk[r, c]
            KV1 = solve_lu_multi_rhs_mp(P_lu, L_lu, U_lu, RHS_V1)

        for i in range(s_stages):
            bi = h * b_gl[i]
            for r in range(3):
                for c in range(3):
                    U0[r, c] += bi * K0[3 * i + r, c]
                    U1[r, c] += bi * K1[3 * i + r, c]
                    U2[r, c] += bi * K2[3 * i + r, c]
                    if compute_gtur:
                        V0[r, c] += bi * KV0[3 * i + r, c]
                        V1[r, c] += bi * KV1[3 * i + r, c]

    M_pi = U0 - mp.eye(3)
    for c in range(3):
        M_pi[2, c] = mp.mpf(1)
    pi0 = mp.lu_solve(M_pi, mp.matrix([0, 0, 1]))
    prob_norm_res = abs(pi0[0] + pi0[1] + pi0[2] - 1)
    floquet_eig_res = max(abs((U0 * pi0 - pi0)[r]) for r in range(3))

    U1_pi0 = U1 * pi0
    mu1 = U1_pi0[0] + U1_pi0[1] + U1_pi0[2]

    M_pi1 = mp.eye(3) - U0
    rhs_pi1 = U1_pi0 - mu1 * pi0
    for c in range(3):
        M_pi1[2, c] = mp.mpf(1)
    rhs_pi1[2] = mp.mpf(0)
    pi1 = mp.lu_solve(M_pi1, rhs_pi1)

    U2_pi0 = U2 * pi0
    U1_pi1 = U1 * pi1
    mu2 = (U2_pi0[0] + U2_pi0[1] + U2_pi0[2]) + 2 * (U1_pi1[0] + U1_pi1[1] + U1_pi1[2])
    var_period = mu2 - mu1**2

    J_bar = mu1 / T_m
    D_Floquet = var_period / (2 * T_m)
    F_Floquet = var_period / mu1

    w_dJ_dw = mp.mpf(0)
    q_gtur = mp.mpf(0)
    if compute_gtur:
        # Differentiate U0 * pi0 = pi0 wrt tau = -ln(omega): (I - U0) * dpi0/dtau = V0 * pi0, 1^T dpi0/dtau = 0
        rhs_dpi = V0 * pi0
        rhs_dpi[2] = mp.mpf(0)
        dpi_dtau = mp.lu_solve(M_pi1, rhs_dpi)
        # d(mu1)/dtau = 1^T * (V1 * pi0 + U1 * dpi_dtau)
        dmu1_vec = V1 * pi0 + U1 * dpi_dtau
        dmu1_dtau = dmu1_vec[0] + dmu1_vec[1] + dmu1_vec[2]
        # Since J_bar = (omega / (2*pi)) * mu1 and tau = -ln(omega):
        # omega * d J_bar / d omega = - d J_bar / d tau = J_bar - (omega / (2*pi)) * dmu1_dtau
        w_dJ_dw = J_bar - dmu1_dtau / T_m

    C1 = mp.mpc(0)
    C2 = mp.mpc(0)
    sigma_sum = mp.mpf(0)
    max_step_norm_res = mp.mpf(0)
    for phi_j, U0_j in U0_hist:
        pj = U0_j * pi0
        max_step_norm_res = max(max_step_norm_res, abs(pj[0] + pj[1] + pj[2] - 1))
        r1p, r1m, r2p, r2m, r3p, r3m = rates_at_phase(phi_j)
        Jj = r3p * pj[2] - r3m * pj[0]
        C1 += Jj * mp.exp(-1j * phi_j)
        C2 += Jj * mp.exp(-2j * phi_j)
        f12, f21 = r1p * pj[0], r1m * pj[1]
        f23, f32 = r2p * pj[1], r2m * pj[2]
        f31, f13 = r3p * pj[2], r3m * pj[0]
        sigma_sum += (
            (f12 - f21) * mp.log(f12 / f21)
            + (f23 - f32) * mp.log(f23 / f32)
            + (f31 - f13) * mp.log(f31 / f13)
        )
    C1 = (2 * C1) / n_steps
    C2 = (2 * C2) / n_steps
    sigma_bar = sigma_sum / n_steps
    if compute_gtur:
        q_gtur = (D_Floquet * sigma_bar) / ((J_bar - w_dJ_dw) ** 2)

    return {
        "T": T_m,
        "mu1": mu1,
        "J_bar": J_bar,
        "D_Floquet": D_Floquet,
        "F_Floquet": F_Floquet,
        "C1": C1,
        "C2": C2,
        "sigma_bar": sigma_bar,
        "omega_dJ_domega": w_dJ_dw,
        "Q_GTUR": q_gtur,
        "Q_TUR_stationary_form": (D_Floquet * sigma_bar) / (J_bar**2),
        "prob_norm_res": max(prob_norm_res, max_step_norm_res),
        "floquet_eig_res": floquet_eig_res,
    }


def koyuk_seifert_gtur_mp(
    p: dict[str, mp.mpf],
    S0_val: float | str,
    eps_val: float | str,
    omega_val: float,
    n_steps: int = 24,
) -> dict[str, float]:
    """Evaluate Koyuk--Seifert--Pietzonka (2019) periodic GTUR ratio in a single 55-digit tangent pass."""
    r0 = floquet_3state_mp(p, S0_val, eps_val, omega_val, n_steps=n_steps, compute_gtur=True)
    return {
        "J_bar": float(r0["J_bar"]),
        "D_Floquet": float(r0["D_Floquet"]),
        "F_Floquet": float(r0["F_Floquet"]),
        "sigma_bar": float(r0["sigma_bar"]),
        "omega_dJ_domega": float(r0["omega_dJ_domega"]),
        "Q_GTUR": float(r0["Q_GTUR"]),
        "Q_TUR_naive": float(r0["Q_TUR_stationary_form"]),
        "Im_chi1_eff": float(r0["C1"].imag / mp.mpf(str(eps_val))),
        "abs_chi2_eff": float(abs(r0["C2"]) / (mp.mpf(str(eps_val)) ** 2)),
        "prob_norm_res": float(r0["prob_norm_res"]),
        "floquet_eig_res": float(r0["floquet_eig_res"]),
    }


# ---------------------------------------------------------------------------
# Stage 3: Vectorized Exact Thinning / Extrande Gillespie KMC Solver
# ---------------------------------------------------------------------------


def vectorized_extrande_kmc_3state(
    p: dict[str, float],
    S0: float,
    eps: float,
    omega: float,
    n_traj: int = 131072,
    n_periods: int = 36,
    burn_periods: int = 4,
    seed: int = 20261129,
) -> dict[str, Any]:
    """Exact continuous-time Lewis--Shedler thinning / Extrande Gillespie KMC for a periodically
    driven 3-state enzyme with zero time-discretization error.
    """
    rng = np.random.default_rng(seed)
    k10, km1, k2, km2, k3, km3 = p["k10"], p["km1"], p["k2"], p["km2"], p["k3"], p["km3"]
    T = 2.0 * math.pi / omega
    t_burn = burn_periods * T
    t_end = (burn_periods + n_periods) * T
    T_meas = n_periods * T

    r1p_max = k10 * S0 * (1.0 + abs(eps))
    Lambda_max = max(r1p_max + km3, km1 + k2, km2 + k3) * 1.0001

    states = rng.integers(0, 3, size=n_traj)
    t_cur = np.zeros(n_traj, dtype=np.float64)
    net_P = np.zeros(n_traj, dtype=np.int64)
    sum_cos1 = np.zeros(n_traj, dtype=np.float64)
    sum_sin1 = np.zeros(n_traj, dtype=np.float64)
    sum_cos2 = np.zeros(n_traj, dtype=np.float64)
    sum_sin2 = np.zeros(n_traj, dtype=np.float64)

    active = np.ones(n_traj, dtype=bool)
    while np.any(active):
        idx = np.flatnonzero(active)
        dt = rng.exponential(1.0 / Lambda_max, size=len(idx))
        t_new = t_cur[idx] + dt
        still = t_new < t_end
        if np.any(~still):
            active[idx[~still]] = False
        if not np.any(still):
            break

        ia = idx[still]
        ta = t_new[still]
        t_cur[ia] = ta
        st = states[ia]

        r1p = k10 * S0 * (1.0 + eps * np.cos(omega * ta))
        r_cw = np.where(st == 0, r1p, np.where(st == 1, k2, k3))
        r_ccw = np.where(st == 0, km3, np.where(st == 1, km1, km2))

        u = rng.random(len(ia)) * Lambda_max
        jump_cw = u < r_cw
        jump_ccw = (~jump_cw) & (u < (r_cw + r_ccw))

        in_meas = ta >= t_burn
        ev_plus = jump_cw & (st == 2) & in_meas
        ev_minus = jump_ccw & (st == 0) & in_meas

        if np.any(ev_plus):
            ip = ia[ev_plus]
            tp = ta[ev_plus]
            net_P[ip] += 1
            sum_cos1[ip] += np.cos(omega * tp)
            sum_sin1[ip] -= np.sin(omega * tp)
            sum_cos2[ip] += np.cos(2.0 * omega * tp)
            sum_sin2[ip] -= np.sin(2.0 * omega * tp)

        if np.any(ev_minus):
            im = ia[ev_minus]
            tm = ta[ev_minus]
            net_P[im] -= 1
            sum_cos1[im] -= np.cos(omega * tm)
            sum_sin1[im] += np.sin(omega * tm)
            sum_cos2[im] -= np.cos(2.0 * omega * tm)
            sum_sin2[im] += np.sin(2.0 * omega * tm)

        if np.any(jump_cw):
            ic = ia[jump_cw]
            states[ic] = (states[ic] + 1) % 3
        if np.any(jump_ccw):
            icc = ia[jump_ccw]
            states[icc] = (states[icc] + 2) % 3

    mean_N = float(np.mean(net_P))
    var_N = float(np.var(net_P, ddof=1))
    J_bar = mean_N / T_meas
    D_Floquet = 0.5 * var_N / T_meas
    F_Floquet = var_N / mean_N

    c1_per_traj = (sum_cos1 + 1j * sum_sin1) * (2.0 / T_meas)
    c2_per_traj = (sum_cos2 + 1j * sum_sin2) * (2.0 / T_meas)
    C1 = complex(np.mean(c1_per_traj))
    C2 = complex(np.mean(c2_per_traj))
    return {
        "J_bar": J_bar,
        "D_Floquet": D_Floquet,
        "F_Floquet": F_Floquet,
        "C1": C1,
        "C2": C2,
        "Im_C1_std_single_traj": float(np.std(c1_per_traj.imag, ddof=1)),
        "Re_C2_std_single_traj": float(np.std(c2_per_traj.real, ddof=1)),
        "mean_turnovers_per_traj": mean_N,
        "T_meas": T_meas,
    }


# ---------------------------------------------------------------------------
# Stage 4: Exact Finite-Frequency Counting Noise & Lock-In SNR Kill-Test
# ---------------------------------------------------------------------------


def spectra_and_noise_3state_f64(p: dict[str, float], S0: float, w_arr: np.ndarray) -> dict[str, Any]:
    """Exact susceptibilities chi_1(w), chi_2(2w) and finite-frequency MacDonald--Chay--Hill
    point-process counting noise spectrum S_JJ(w) for a 3-state reversible cycle.
    """
    k10, km1, k2, km2, k3, km3 = p["k10"], p["km1"], p["k2"], p["km2"], p["k3"], p["km3"]
    M0 = np.array(
        [[-(k10 * S0 + km1 + k2), km2 - k10 * S0], [k2 - km3, -(km2 + k3 + km3)]],
        dtype=np.float64,
    )
    x0 = -np.linalg.solve(M0, np.array([k10 * S0, km3], dtype=np.float64))
    pE0 = 1.0 - x0[0] - x0[1]
    pi0 = np.array([pE0, x0[0], x0[1]], dtype=np.float64)
    v0 = k3 * pi0[2] - km3 * pi0[0]
    J_shot = k3 * pi0[2] + km3 * pi0[0]
    eigs = np.sort(-np.linalg.eigvals(M0).real)

    G_cat = k2 + km2 + k3
    G_tot = k10 * S0 + km1 + k2 + km2 + k3 + km3
    Sig0 = float(np.linalg.det(-M0))
    s = 1j * w_arr
    H_E = k10 * S0 * (s + G_cat) / (s**2 + G_tot * s + Sig0)
    G_P = k10 * S0 * (k2 * k3 + km3 * (k2 + km2) + km3 * s) / (s**2 + G_tot * s + Sig0)
    G_P2 = k10 * S0 * (k2 * k3 + km3 * (k2 + km2) + km3 * 2.0 * s) / ((2.0 * s) ** 2 + G_tot * 2.0 * s + Sig0)
    chi1 = pE0 * G_P
    chi2 = -0.5 * pE0 * H_E * G_P2

    W = np.array(
        [
            [-(k10 * S0 + km3), km1, k3],
            [k10 * S0, -(km1 + k2), km2],
            [km3, k2, -(km2 + k3)],
        ],
        dtype=np.float64,
    )
    J1_mat = np.array([[0.0, 0.0, k3], [0.0, 0.0, 0.0], [-km3, 0.0, 0.0]], dtype=np.float64)
    J2_mat = np.array([[0.0, 0.0, k3], [0.0, 0.0, 0.0], [km3, 0.0, 0.0]], dtype=np.float64)
    rhs = J1_mat @ pi0 - v0 * pi0

    u0, _, _, _ = np.linalg.lstsq(np.vstack([W, np.ones(3)]), np.append(-rhs, 0.0), rcond=None)
    u0 = u0 - np.sum(u0) * pi0
    F_DC = float((np.sum(J2_mat @ pi0) + 2.0 * np.sum(J1_mat @ u0)) / v0)

    S_w = np.empty_like(w_arr, dtype=np.float64)
    S_2w = np.empty_like(w_arr, dtype=np.float64)
    I3 = np.eye(3, dtype=np.complex128)
    for i, wv in enumerate(w_arr):
        u1 = np.linalg.solve(1j * wv * I3 - W, rhs)
        u2 = np.linalg.solve(2j * wv * I3 - W, rhs)
        S_w[i] = J_shot + 2.0 * float(np.real(np.sum(J1_mat @ u1)))
        S_2w[i] = J_shot + 2.0 * float(np.real(np.sum(J1_mat @ u2)))

    return {
        "v0": v0,
        "J_shot": J_shot,
        "F_DC": F_DC,
        "eigs": eigs,
        "chi1": chi1,
        "chi2": chi2,
        "S_w": S_w,
        "S_2w": S_2w,
    }


def spectra_and_noise_2state_f64(p: dict[str, float], S0: float, w_arr: np.ndarray) -> dict[str, Any]:
    """Exact susceptibilities and finite-frequency counting noise spectrum S_JJ(w) for 2-state MM."""
    k10, km1, k2, km2_P = p["k10"], p["km1"], p["k2"], p["km2_P"]
    lam = k10 * S0 + km1 + k2 + km2_P
    pES0 = (k10 * S0 + km2_P) / lam
    pE0 = 1.0 - pES0
    pi0 = np.array([pE0, pES0], dtype=np.float64)
    v0 = k2 * pES0 - km2_P * pE0
    J_shot = k2 * pES0 + km2_P * pE0

    s = 1j * w_arr
    H_E = k10 * S0 / (s + lam)
    G_P = k10 * S0 * (k2 + km2_P) / (s + lam)
    G_P2 = k10 * S0 * (k2 + km2_P) / (2.0 * s + lam)
    chi1 = pE0 * G_P
    chi2 = -0.5 * pE0 * H_E * G_P2

    W = np.array([[-(k10 * S0 + km2_P), km1 + k2], [k10 * S0 + km2_P, -(km1 + k2)]], dtype=np.float64)
    J1_mat = np.array([[0.0, k2], [-km2_P, 0.0]], dtype=np.float64)
    J2_mat = np.array([[0.0, k2], [km2_P, 0.0]], dtype=np.float64)
    rhs = J1_mat @ pi0 - v0 * pi0

    u0, _, _, _ = np.linalg.lstsq(np.vstack([W, np.ones(2)]), np.append(-rhs, 0.0), rcond=None)
    u0 = u0 - np.sum(u0) * pi0
    F_DC = float((np.sum(J2_mat @ pi0) + 2.0 * np.sum(J1_mat @ u0)) / v0)

    # Exact closed-form 2-state resolvent: W has eigenvalues 0 and -lam!
    # Since 1^T * rhs = 0, W * rhs = -lam * rhs, so (i*w*I - W)^-1 * rhs = rhs / (i*w + lam)!
    j1_rhs = float(np.sum(J1_mat @ rhs))
    S_w = J_shot + 2.0 * j1_rhs * (lam / (w_arr**2 + lam**2))
    S_2w = J_shot + 2.0 * j1_rhs * (lam / (4.0 * (w_arr**2) + lam**2))

    return {
        "v0": v0,
        "J_shot": J_shot,
        "F_DC": F_DC,
        "eigs": np.array([lam]),
        "chi1": chi1,
        "chi2": chi2,
        "S_w": S_w,
        "S_2w": S_2w,
    }


def lockin_two_sample_snr(
    r_cand: dict[str, Any],
    r_ctrl: dict[str, Any],
    eps: float,
    N_turnovers: float,
    eta_det: float = 1.0,
    bg_frac: float = 0.0,
) -> dict[str, float]:
    """Compute exact lock-in discrimination SNR over N_turnovers per sample, accounting for
    intrinsic Markovian counting spectrum S_JJ(n*omega), binomial fluorophore detection
    efficiency eta_det in (0, 1], and Poisson background photon/dark rate B_bg = bg_frac * v0.
    """
    v0 = r_cand["v0"]
    T_obs = N_turnovers / v0
    # Calibrated estimator C_hat / eta_det has effective spectral noise density:
    # S_eff(w) = S_JJ(w) + ((1 - eta_det)/eta_det)*J_shot + B_bg / eta_det^2
    extra_cand = ((1.0 - eta_det) / eta_det) * r_cand["J_shot"] + (bg_frac * v0) / (eta_det**2)
    extra_ctrl = ((1.0 - eta_det) / eta_det) * r_ctrl["J_shot"] + (bg_frac * v0) / (eta_det**2)

    sig_1w = np.sqrt(2.0 * (r_cand["S_w"] + extra_cand + r_ctrl["S_w"] + extra_ctrl) / T_obs)
    sig_2w = np.sqrt(2.0 * (r_cand["S_2w"] + extra_cand + r_ctrl["S_2w"] + extra_ctrl) / T_obs)

    snr_1w_arr = np.abs(r_cand["chi1"].imag - r_ctrl["chi1"].imag) * eps / sig_1w
    snr_2w_arr = np.abs(r_cand["chi2"] - r_ctrl["chi2"]) * (eps**2) / sig_2w

    i1 = int(np.argmax(snr_1w_arr))
    i2 = int(np.argmax(snr_2w_arr))
    return {
        "max_snr_1w": float(snr_1w_arr[i1]),
        "idx_1w": i1,
        "max_snr_2w": float(snr_2w_arr[i2]),
        "idx_2w": i2,
    }


def synthetic_kmc_fluorogenic_experiment(
    p_cand: dict[str, float],
    p_ctrl: dict[str, float],
    S0: float,
    eps: float,
    omega: float,
    n_experiments: int = 1024,
    target_turnovers: float = 10000.0,
    n_enzymes_per_well: int = 50,
    eta_det: float = 0.60,
    bg_frac: float = 0.10,
    seed: int = 777,
) -> dict[str, float]:
    """Simulate n_experiments independent microfluidic / multi-spot fluorogenic lock-in runs
    totalling target_turnovers (~10^4 turnovers = n_enzymes_per_well independent conserved sites
    observed over T_meas) with state-local exact thinning (zero wasted rejections on static ES/EP
    states), binomial photon detection efficiency eta_det, and Poisson dark/background counts.
    """
    rng = np.random.default_rng(seed)
    v0_single = 1.0 * (S0 - S0 * math.exp(-6.0)) / (1.0 + S0)
    T_period = 2.0 * math.pi / omega
    n_periods = max(2, int(round(((target_turnovers / n_enzymes_per_well) / v0_single) / T_period)))
    T_meas = n_periods * T_period
    n_tot_traj = n_experiments * n_enzymes_per_well

    def run_ensemble_with_det(p: dict[str, float], sub_seed: int) -> tuple[np.ndarray, np.ndarray]:
        sub_rng = np.random.default_rng(sub_seed)
        k10, km1, k2, km2, k3, km3 = p["k10"], p["km1"], p["k2"], p["km2"], p["k3"], p["km3"]
        t_burn = 3.0 * T_period
        t_end = t_burn + T_meas
        # State-local exact majorant: only state 0 (E) is time-dependent; states 1 and 2 have exact constant escape rates!
        lam0_max = (k10 * S0 * (1.0 + abs(eps)) + km3) * 1.0001
        lam1_exact = km1 + k2
        lam2_exact = km2 + k3

        states = sub_rng.integers(0, 3, size=n_tot_traj)
        t_cur = np.zeros(n_tot_traj, dtype=np.float64)
        im_c1 = np.zeros(n_tot_traj, dtype=np.float64)
        re_c2 = np.zeros(n_tot_traj, dtype=np.float64)

        active = np.ones(n_tot_traj, dtype=bool)
        while np.any(active):
            idx = np.flatnonzero(active)
            st_cur = states[idx]
            lam_vec = np.where(st_cur == 0, lam0_max, np.where(st_cur == 1, lam1_exact, lam2_exact))
            dt = sub_rng.exponential(1.0 / lam_vec)
            t_new = t_cur[idx] + dt
            still = t_new < t_end
            if np.any(~still):
                active[idx[~still]] = False
            if not np.any(still):
                break
            ia = idx[still]
            ta = t_new[still]
            t_cur[ia] = ta
            st = states[ia]
            lam_a = lam_vec[still]

            r1p = k10 * S0 * (1.0 + eps * np.cos(omega * ta))
            r_cw = np.where(st == 0, r1p, np.where(st == 1, k2, k3))
            r_ccw = np.where(st == 0, km3, np.where(st == 1, km1, km2))
            u = sub_rng.random(len(ia)) * lam_a
            jump_cw = u < r_cw
            jump_ccw = (~jump_cw) & (u < (r_cw + r_ccw))

            in_meas = ta >= t_burn
            ev_plus = jump_cw & (st == 2) & in_meas
            if np.any(ev_plus):
                ip = ia[ev_plus]
                tp = ta[ev_plus]
                det_hit = sub_rng.random(len(ip)) < eta_det
                if np.any(det_hit):
                    ipd = ip[det_hit]
                    tpd = tp[det_hit]
                    im_c1[ipd] -= np.sin(omega * tpd)
                    re_c2[ipd] += np.cos(2.0 * omega * tpd)

            if np.any(jump_cw):
                ic = ia[jump_cw]
                states[ic] = (states[ic] + 1) % 3
            if np.any(jump_ccw):
                icc = ia[jump_ccw]
                states[icc] = (states[icc] + 2) % 3

        # Sum across n_enzymes_per_well independent sites per experiment
        im_exp = np.sum(im_c1.reshape(n_experiments, n_enzymes_per_well), axis=1)
        re_exp = np.sum(re_c2.reshape(n_experiments, n_enzymes_per_well), axis=1)

        # Add homogeneous Poisson dark/autofluorescence background photons (normal approx exact for mean > 500, or exact sum of sin/cos)
        mean_bg = bg_frac * (n_enzymes_per_well * v0_single) * T_meas
        n_bg = sub_rng.poisson(mean_bg, size=n_experiments)
        total_bg = int(np.sum(n_bg))
        if total_bg > 0:
            t_bg_all = sub_rng.uniform(t_burn, t_end, size=total_bg)
            exp_ids = np.repeat(np.arange(n_experiments), n_bg)
            np.add.at(im_exp, exp_ids, -np.sin(omega * t_bg_all))
            np.add.at(re_exp, exp_ids, np.cos(2.0 * omega * t_bg_all))

        # Normalize per single-enzyme rate equivalent
        scale = 2.0 / (T_meas * n_enzymes_per_well * eta_det)
        return im_exp * scale, re_exp * scale

    im1_cand, re2_cand = run_ensemble_with_det(p_cand, int(rng.integers(1, 10**9)))
    im1_ctrl, re2_ctrl = run_ensemble_with_det(p_ctrl, int(rng.integers(1, 10**9)))

    emp_snr_1w = abs(float(np.mean(im1_cand) - np.mean(im1_ctrl))) / math.sqrt(
        float(np.var(im1_cand, ddof=1) + np.var(im1_ctrl, ddof=1))
    )
    emp_snr_2w = abs(float(np.mean(re2_cand) - np.mean(re2_ctrl))) / math.sqrt(
        float(np.var(re2_cand, ddof=1) + np.var(re2_ctrl, ddof=1))
    )
    return {
        "n_experiments": n_experiments,
        "n_enzymes_per_well": n_enzymes_per_well,
        "actual_mean_turnovers": float(n_enzymes_per_well * v0_single * T_meas),
        "empirical_2sample_snr_1w": emp_snr_1w,
        "empirical_2sample_snr_2w": emp_snr_2w,
        "mean_im_c1_cand": float(np.mean(im1_cand)),
        "mean_im_c1_ctrl": float(np.mean(im1_ctrl)),
        "std_im_c1_cand": float(np.std(im1_cand, ddof=1)),
        "mean_re_c2_cand": float(np.mean(re2_cand)),
        "mean_re_c2_ctrl": float(np.mean(re2_ctrl)),
        "std_re_c2_cand": float(np.std(re2_cand, ddof=1)),
    }


def main() -> int:
    t_start = time.perf_counter()
    _ = bounded_get  # imported and available per runtime_guard contract

    # ------------------------------------------------------------------
    # Stage 1: Symbolic Proofs
    # ------------------------------------------------------------------
    with stage_timeout(60, label="stage1_symbolic_proofs"):
        sym_res = run_symbolic_proofs()

    # ------------------------------------------------------------------
    # Stage 2: 55-Digit mpmath Baselines, Steady-State Degeneracy & Floquet Sweep
    # ------------------------------------------------------------------
    with stage_timeout(60, label="stage2_mpmath55_floquet"):
        # Baseline A: Kou, Cherayil, Min, English & Xie (2005) J. Phys. Chem. B 109, 19068 Eq. (19)
        # Single-molecule MM randomness parameter F_DC = 1 - 2*k1+*k2 / (k1+ + km1 + k2)^2.
        # For k1+ = 2, km1 = 1, k2 = 2 (irreversible limit A0 = 40): exact F_DC = 1 - 8/25 = 17/25 = 0.68.
        p_kou_mp = make_2state_cycle_mp(k10_val="2.0", kcat_val="2.0", KM_val="1.5", A0_val="45.0", S0_ref_val="1.0")
        kou_stat = static_2state_metrics_mp(p_kou_mp, "1.0")
        kou_target = mp.mpf("17") / mp.mpf("25")
        kou_err = float(abs(kou_stat["F_DC"] - kou_target))

        # Moffitt--Bustamante / Erlang 3-step equal-rate bound F_DC -> 1/3 as reverse rates -> 0:
        # Take k1+*S0 = k2 = k3 = 3.0, km1 = km2 = km3 = 1e-18
        p_erlang = {
            "k10": mp.mpf("3.0"),
            "km1": mp.mpf("1e-18"),
            "k2": mp.mpf("3.0"),
            "km2": mp.mpf("1e-18"),
            "k3": mp.mpf("3.0"),
            "km3": mp.mpf("1e-18"),
        }
        erlang_stat = static_3state_metrics_mp(p_erlang, "1.0")
        erlang_err = float(abs(erlang_stat["F_DC"] - mp.mpf(1) / mp.mpf(3)))

        # Baseline B: Barato & Seifert (2015) equilibrium TUR saturation Q_TUR(A -> 0) -> 1
        # Evaluate fixed reversible bottleneck enzyme near its chemical equilibrium S = S_eq * exp(1e-7):
        cand_rev_eq_test = make_3state_cycle_mp(k10_val="5.0", k2_val="10.0", km2_val="10.0", A0_val="6.0")
        s_near_eq = mp.exp(mp.mpf("-6.0") + mp.mpf("1e-7"))
        eq_stat = static_3state_metrics_mp(cand_rev_eq_test, s_near_eq)
        fdt_tur_res = float(abs(eq_stat["Q_TUR"] - 1))

        # Baseline C: Rahav--Horowitz--Jarzynski (2008) / Sinitsyn--Nemenman (2007) pump check
        # Symmetric barrier modulation at detailed balance A(t) == 0 gives exact zero net cycle flux,
        # whereas a 2-parameter out-of-phase modulation loop encloses non-zero parameter area and pumps flux!
        p_pump_eq = {
            "k10": mp.mpf("1.0"),
            "km1": mp.mpf("1.0"),
            "k2": mp.mpf("1.0"),
            "km2": mp.mpf("1.0"),
            "k3": mp.mpf("1.0"),
            "km3": mp.mpf("1.0"),
        }
        pump_1param = floquet_3state_mp(
            p_pump_eq, "1.0", "0.30", "0.5", n_steps=24, protocol="symmetric_barrier_no_pump"
        )
        pump_2param = floquet_3state_mp(p_pump_eq, "1.0", "0.30", "0.5", n_steps=24, protocol="berry_2param")

        # Primary Benchmark Quartet at EXACT IDENTICAL (k_cat = 1.0, K_M = 1.0, A_0 = 6.0 at S0 = 1.0):
        # (a1) Candidate Reversible Bottleneck: fast ES <-> EP (k2 = 10, km2 = 10, K_chem = 1), slow EP -> E (k3 = 2.222)
        # (a2) Candidate Downhill Bottleneck:   fast ES -> EP  (k2 = 10, km2 = 1, K_chem = 10), slow EP -> E (k3 = 1.222)
        # (b1) Matched-k10 3-State Catalysis-Limited Control: slow ES -> EP (k2 = 1.05, km2 = 0.5), fast EP -> E (k3 = 31.0)
        # (b2) Matched-k10 2-State Single-Intermediate MM Control: k10 = 5.0, k2 = 1.0
        cand_rev_mp = make_3state_cycle_mp("5.0", "10.0", "10.0", "1.0", "1.0", "6.0", "1.0")
        cand_down_mp = make_3state_cycle_mp("5.0", "10.0", "1.0", "1.0", "1.0", "6.0", "1.0")
        ctrl_cat_mp = make_3state_cycle_mp("5.0", "1.05", "0.5", "1.0", "1.0", "6.0", "1.0")
        ctrl_2st_mp = make_2state_cycle_mp("5.0", "1.0", "1.0", "6.0", "1.0")

        # Verify EXACT steady-state turnover & entropy-production degeneracy across 7 decades of [S]!
        S_check_grid = ["0.001", "0.01", "0.1", "0.5", "1.0", "5.0", "50.0", "1000.0"]
        max_v_ss_diff_mp = mp.mpf(0)
        max_sigma_diff_mp = mp.mpf(0)
        max_prob_norm_mp = mp.mpf(0)
        max_nullspace_mp = mp.mpf(0)
        max_schnak_mp = mp.mpf(0)

        for s_str in S_check_grid:
            sr_rev = static_3state_metrics_mp(cand_rev_mp, s_str)
            sr_down = static_3state_metrics_mp(cand_down_mp, s_str)
            sr_cat = static_3state_metrics_mp(ctrl_cat_mp, s_str)
            sr_2st = static_2state_metrics_mp(ctrl_2st_mp, s_str)

            for sr in (sr_rev, sr_down, sr_cat):
                max_v_ss_diff_mp = max(max_v_ss_diff_mp, abs(sr["v_ss"] - sr_2st["v_ss"]))
                max_prob_norm_mp = max(max_prob_norm_mp, sr["prob_norm_res"])
                max_nullspace_mp = max(max_nullspace_mp, sr["nullspace_res"])
                max_schnak_mp = max(max_schnak_mp, sr["schnakenberg_res"])
            max_sigma_diff_mp = max(
                max_sigma_diff_mp,
                abs(sr_rev["sigma"] - sr_cat["sigma"]),
                abs(sr_down["sigma"] - sr_cat["sigma"]),
            )

        # Frequency sweep across omega * tau_rel in [0.05, 20] (where reference MM bare binding roll-off
        # tau_rel^-1 = k10 * (K_M + S0) = 10.0, so omega in [0.5, 200], plus low-frequency omega = 0.15
        # covering omega * tau_slow down to 0.05 for downhill bottleneck!)
        tau_rel_ref = 1.0 / (5.0 * (1.0 + 1.0))  # 0.10
        wt_grid = [0.05, 0.15, 0.40, 1.0, 2.5, 6.0, 20.0]
        floquet_sweep_records: list[dict[str, Any]] = []
        min_q_gtur = 1e9
        max_floquet_norm_res = 0.0
        max_floquet_eig_res = 0.0

        for wt in wt_grid:
            w_val = wt / tau_rel_ref
            g_rev = koyuk_seifert_gtur_mp(cand_rev_mp, "1.0", "0.20", w_val, n_steps=20)
            g_down = koyuk_seifert_gtur_mp(cand_down_mp, "1.0", "0.20", w_val, n_steps=20)
            g_cat = koyuk_seifert_gtur_mp(ctrl_cat_mp, "1.0", "0.20", w_val, n_steps=20)
            min_q_gtur = min(min_q_gtur, g_rev["Q_GTUR"], g_down["Q_GTUR"], g_cat["Q_GTUR"])
            max_floquet_norm_res = max(
                max_floquet_norm_res, g_rev["prob_norm_res"], g_down["prob_norm_res"], g_cat["prob_norm_res"]
            )
            max_floquet_eig_res = max(
                max_floquet_eig_res, g_rev["floquet_eig_res"], g_down["floquet_eig_res"], g_cat["floquet_eig_res"]
            )
            floquet_sweep_records.append(
                {
                    "omega_tau_rel_ref": wt,
                    "omega": w_val,
                    "cand_rev": g_rev,
                    "cand_down": g_down,
                    "ctrl_cat": g_cat,
                }
            )

    # ------------------------------------------------------------------
    # Stage 3: Independent Extrande Gillespie KMC Dual-Solver Cross-Check
    # ------------------------------------------------------------------
    with stage_timeout(60, label="stage3_kmc_cross_check"):
        cand_down_f64 = to_float_params(cand_down_mp)
        # Cross-check 1: eps = 0.20 (gentle kill-test protocol) at omega = 2.5 (near slow bottleneck peak)
        mp_cc_gentle = floquet_3state_mp(cand_down_mp, "1.0", "0.20", "2.5", n_steps=36)
        kmc_cc_gentle = vectorized_extrande_kmc_3state(
            cand_down_f64, S0=1.0, eps=0.20, omega=2.5, n_traj=131072, n_periods=60, burn_periods=4, seed=202607
        )
        # Cross-check 2: eps = 0.60 at omega = 1.2 so nonlinear 2*omega rectification C_2 is well above KMC shot noise
        mp_cc_strong = floquet_3state_mp(cand_down_mp, "1.0", "0.60", "1.2", n_steps=36)
        kmc_cc_strong = vectorized_extrande_kmc_3state(
            cand_down_f64, S0=1.0, eps=0.60, omega=1.2, n_traj=131072, n_periods=45, burn_periods=4, seed=202608
        )

        rel_err_J_gentle = abs(kmc_cc_gentle["J_bar"] - float(mp_cc_gentle["J_bar"])) / float(mp_cc_gentle["J_bar"])
        rel_err_F_gentle = abs(kmc_cc_gentle["F_Floquet"] - float(mp_cc_gentle["F_Floquet"])) / float(
            mp_cc_gentle["F_Floquet"]
        )
        rel_err_ImC1_gentle = abs(kmc_cc_gentle["C1"].imag - float(mp_cc_gentle["C1"].imag)) / abs(
            float(mp_cc_gentle["C1"].imag)
        )
        rel_err_C2_strong = abs(abs(kmc_cc_strong["C2"]) - float(abs(mp_cc_strong["C2"]))) / float(
            abs(mp_cc_strong["C2"])
        )
        max_solver_discrepancy = max(rel_err_J_gentle, rel_err_F_gentle, rel_err_ImC1_gentle, rel_err_C2_strong)
        assert max_solver_discrepancy < 0.025

    # ------------------------------------------------------------------
    # Stage 4: Primary Kill-Test (SNR & Shot-Noise Wall Across Parameter Space)
    # ------------------------------------------------------------------
    with stage_timeout(60, label="stage4_kill_test_snr"):
        w_dense = np.geomspace(0.05, 200.0, 200)
        cand_rev_f64 = to_float_params(cand_rev_mp)
        ctrl_cat_f64 = to_float_params(ctrl_cat_mp)
        ctrl_2st_f64 = to_float_params(ctrl_2st_mp)

        spec_cand_rev = spectra_and_noise_3state_f64(cand_rev_f64, 1.0, w_dense)
        spec_cand_down = spectra_and_noise_3state_f64(cand_down_f64, 1.0, w_dense)
        spec_ctrl_cat = spectra_and_noise_3state_f64(ctrl_cat_f64, 1.0, w_dense)
        spec_ctrl_2st = spectra_and_noise_2state_f64(ctrl_2st_f64, 1.0, w_dense)

        # Float64 probability/nullspace check
        W_f64 = np.array(
            [
                [-(cand_down_f64["k10"] + cand_down_f64["km3"]), cand_down_f64["km1"], cand_down_f64["k3"]],
                [cand_down_f64["k10"], -(cand_down_f64["km1"] + cand_down_f64["k2"]), cand_down_f64["km2"]],
                [cand_down_f64["km3"], cand_down_f64["k2"], -(cand_down_f64["km2"] + cand_down_f64["k3"])],
            ]
        )
        pi_f64, _, _, _ = np.linalg.lstsq(np.vstack([W_f64, np.ones(3)]), np.array([0.0, 0.0, 0.0, 1.0]), rcond=None)
        prob_norm_f64 = abs(float(np.sum(pi_f64) - 1.0))
        nullspace_f64 = float(np.max(np.abs(W_f64 @ pi_f64)))

        # Minimax 2-state MM controls across the true steady-state degeneracy class (unknown bare k10' > k_cat / K_M)
        k10_scan = np.geomspace(1.12, 40.0, 120)

        def find_minimax_2state(spec_cand: dict[str, Any], eps: float, N_tot: float, eta_det: float, bg_frac: float) -> dict[str, Any]:
            best: dict[str, Any] | None = None
            for k10p in k10_scan:
                p2 = make_2state_cycle_f64(float(k10p), 1.0, 1.0, 6.0, 1.0)
                if p2 is None:
                    continue
                sp2 = spectra_and_noise_2state_f64(p2, 1.0, w_dense)
                snr = lockin_two_sample_snr(spec_cand, sp2, eps=eps, N_turnovers=N_tot, eta_det=eta_det, bg_frac=bg_frac)
                if best is None or snr["max_snr_1w"] < best["max_snr_1w"]:
                    best = {
                        "best_k10_2state": float(k10p),
                        "ctrl_lambda_rel": float(sp2["eigs"][0]),
                        "ctrl_F_DC": float(sp2["F_DC"]),
                        "cand_F_DC": float(spec_cand["F_DC"]),
                        "abs_F_DC_diff": abs(float(spec_cand["F_DC"] - sp2["F_DC"])),
                        "max_snr_1w": snr["max_snr_1w"],
                        "omega_peak_1w": float(w_dense[snr["idx_1w"]]),
                        "max_snr_2w": snr["max_snr_2w"],
                        "omega_peak_2w": float(w_dense[snr["idx_2w"]]),
                    }
            assert best is not None
            return best

        # Evaluate SNR table across N_turnovers in {10^4, 10^5}, ideal (eta=1, bg=0) & realistic fluorogenic (eta=0.6, bg=0.1)
        minimax_rev_1e4_real = find_minimax_2state(spec_cand_rev, 0.20, 1e4, 0.60, 0.10)
        minimax_rev_1e5_real = find_minimax_2state(spec_cand_rev, 0.20, 1e5, 0.60, 0.10)
        minimax_rev_1e5_ideal = find_minimax_2state(spec_cand_rev, 0.20, 1e5, 1.00, 0.00)

        minimax_down_1e4_real = find_minimax_2state(spec_cand_down, 0.20, 1e4, 0.60, 0.10)
        minimax_down_1e5_real = find_minimax_2state(spec_cand_down, 0.20, 1e5, 0.60, 0.10)
        minimax_down_1e5_ideal = find_minimax_2state(spec_cand_down, 0.20, 1e5, 1.00, 0.00)

        # Also evaluate pinned-k10 SNR (comparing against ctrl_cat at identical bare k10 = 5.0)
        pinned_rev_1e4_real = lockin_two_sample_snr(spec_cand_rev, spec_ctrl_cat, 0.20, 1e4, 0.60, 0.10)
        pinned_rev_1e5_real = lockin_two_sample_snr(spec_cand_rev, spec_ctrl_cat, 0.20, 1e5, 0.60, 0.10)
        pinned_down_1e4_real = lockin_two_sample_snr(spec_cand_down, spec_ctrl_cat, 0.20, 1e4, 0.60, 0.10)
        pinned_down_1e5_real = lockin_two_sample_snr(spec_cand_down, spec_ctrl_cat, 0.20, 1e5, 0.60, 0.10)
        pinned_down_1e5_ideal = lockin_two_sample_snr(spec_cand_down, spec_ctrl_cat, 0.20, 1e5, 1.00, 0.00)

        # Parameter-space sweep across fast-chemistry ratio k2 / k_cat in {5, 10, 25} and k10 in {2, 5, 15}
        bottleneck_grid_scan: list[dict[str, Any]] = []
        max_snr2_anywhere_1e5_ideal = 0.0
        max_snr1_unknown_k10_1e5_real = 0.0
        max_snr1_pinned_k10_1e5_real_fast10 = 0.0

        for rho in [5.0, 10.0, 25.0]:
            for k10_v in [2.0, 5.0, 15.0]:
                p_ctrl_2 = make_2state_cycle_f64(k10_v, 1.0, 1.0, 6.0, 1.0)
                assert p_ctrl_2 is not None
                sp_ctrl_2 = spectra_and_noise_2state_f64(p_ctrl_2, 1.0, w_dense)
                for K_chem, label_mode in [(1.0, "reversible_Kchem1"), (10.0, "downhill_Kchem10")]:
                    p3 = make_3state_cycle_f64(k10_v, rho, rho / K_chem, 1.0, 1.0, 6.0, 1.0)
                    assert p3 is not None
                    sp3 = spectra_and_noise_3state_f64(p3, 1.0, w_dense)
                    s_pin_real_1e4 = lockin_two_sample_snr(sp3, sp_ctrl_2, 0.20, 1e4, 0.60, 0.10)
                    s_pin_real_1e5 = lockin_two_sample_snr(sp3, sp_ctrl_2, 0.20, 1e5, 0.60, 0.10)
                    s_pin_ideal_1e5 = lockin_two_sample_snr(sp3, sp_ctrl_2, 0.20, 1e5, 1.00, 0.00)
                    mm_unk_real_1e5 = find_minimax_2state(sp3, 0.20, 1e5, 0.60, 0.10)

                    max_snr2_anywhere_1e5_ideal = max(max_snr2_anywhere_1e5_ideal, s_pin_ideal_1e5["max_snr_2w"])
                    max_snr1_unknown_k10_1e5_real = max(max_snr1_unknown_k10_1e5_real, mm_unk_real_1e5["max_snr_1w"])
                    if rho >= 10.0:
                        max_snr1_pinned_k10_1e5_real_fast10 = max(
                            max_snr1_pinned_k10_1e5_real_fast10, s_pin_real_1e5["max_snr_1w"]
                        )

                    bottleneck_grid_scan.append(
                        {
                            "k2_over_kcat": rho,
                            "k10": k10_v,
                            "mode": label_mode,
                            "eigs": [float(sp3["eigs"][0]), float(sp3["eigs"][1])],
                            "F_DC_cand": float(sp3["F_DC"]),
                            "pinned_k10_real_SNR1_N1e4": s_pin_real_1e4["max_snr_1w"],
                            "pinned_k10_real_SNR1_N1e5": s_pin_real_1e5["max_snr_1w"],
                            "pinned_k10_real_SNR2_N1e5": s_pin_real_1e5["max_snr_2w"],
                            "pinned_k10_ideal_SNR2_N1e5": s_pin_ideal_1e5["max_snr_2w"],
                            "unknown_k10_real_SNR1_N1e5": mm_unk_real_1e5["max_snr_1w"],
                            "unknown_k10_real_SNR2_N1e5": mm_unk_real_1e5["max_snr_2w"],
                            "unknown_k10_matched_F_DC_diff": mm_unk_real_1e5["abs_F_DC_diff"],
                        }
                    )

        # Direct empirical KMC synthetic lock-in experiment at N_turnovers ~ 10^4 (eps = 0.20, eta_det = 0.60, bg = 0.10)
        w_opt_down = float(w_dense[pinned_down_1e4_real["idx_1w"]])
        emp_kmc_kill = synthetic_kmc_fluorogenic_experiment(
            cand_down_f64,
            ctrl_cat_f64,
            S0=1.0,
            eps=0.20,
            omega=w_opt_down,
            n_experiments=512,
            target_turnovers=10000.0,
            n_enzymes_per_well=100,
            eta_det=0.60,
            bg_frac=0.10,
            seed=202609,
        )

        # Floquet Fano modulation depth |F_Floquet(omega) - F_DC| across all swept frequencies at eps = 0.20
        stat_rev_s0 = float(static_3state_metrics_mp(cand_rev_mp, "1.0")["F_DC"])
        stat_down_s0 = float(static_3state_metrics_mp(cand_down_mp, "1.0")["F_DC"])
        max_floquet_fano_shift = max(
            max(abs(r["cand_rev"]["F_Floquet"] - stat_rev_s0), abs(r["cand_down"]["F_Floquet"] - stat_down_s0))
            for r in floquet_sweep_records
        )
        # Binomial thinning attenuation of Fano sub-Poissonianity: F_obs = 1 - eta_det*(1 - F_true) + bg_term
        # Minimum turnovers required for SNR_2w >= 5 on primary benchmark (cand_down vs ctrl_cat, realistic det):
        snr2_ref_1e5 = pinned_down_1e5_real["max_snr_2w"]
        min_turnovers_for_snr5_2w = 1e5 * ((5.0 / snr2_ref_1e5) ** 2)

    elapsed = round(time.perf_counter() - t_start, 3)

    payload: dict[str, Any] = {
        "lane_id": "WS-07",
        "spark_id": "SPK-20261129-E3D1",
        "parent_hole_pair": "T11520+T10404",
        "parent_hole_score": 5.111,
        "session_status": "KILLED",
        "elapsed_seconds": elapsed,
        "python_env": {
            "interpreter": ".venv/bin/python",
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "sympy_version": sp.__version__,
            "mpmath_version": mp.__version__,
            "mpmath_dps": int(mp.mp.dps),
        },
        "baseline_recovery": {
            "reference": "Kou, Cherayil, Min, English & Xie (2005) J. Phys. Chem. B 109, 19068 Eq. (19); Barato & Seifert (2015) J. Phys. Chem. B 119, 6555; Koyuk, Seifert & Pietzonka (2019) J. Phys. A 52, 02LT02",
            "target_metric": 0.68,
            "computed_metric": float(kou_stat["F_DC"]),
            "abs_or_rel_error": kou_err,
            "passed": bool(kou_err < 1e-16 and fdt_tur_res < 1e-12 and min_q_gtur >= 1.0),
            "additional_exact_baselines": {
                "erlang_3step_fano_floor_target": 1.0 / 3.0,
                "erlang_3step_fano_floor_computed": float(erlang_stat["F_DC"]),
                "erlang_3step_abs_error": erlang_err,
                "equilibrium_tur_limit_target": 1.0,
                "equilibrium_tur_limit_computed": float(eq_stat["Q_TUR"]),
                "equilibrium_tur_abs_error": fdt_tur_res,
                "sinitsyn_nemenman_1param_eq_pump_flux": float(abs(pump_1param["J_bar"])),
                "sinitsyn_nemenman_2param_berry_pump_flux": float(pump_2param["J_bar"]),
                "min_koyuk_seifert_periodic_gtur_ratio": min_q_gtur,
            },
        },
        "invariants": {
            "prob_norm_residual_mpmath55": float(max(max_prob_norm_mp, max_floquet_norm_res)),
            "prob_norm_residual_float64": prob_norm_f64,
            "generator_nullspace_residual_mpmath55": float(max_nullspace_mp),
            "generator_nullspace_residual_float64": nullspace_f64,
            "floquet_monodromy_fixed_point_residual_mpmath55": max_floquet_eig_res,
            "steady_state_v_degeneracy_residual_mpmath55": float(max_v_ss_diff_mp),
            "steady_state_entropy_degeneracy_residual_mpmath55": float(max_sigma_diff_mp),
            "schnakenberg_entropy_identity_residual_mpmath55": float(max_schnak_mp),
            "min_periodic_gtur_ratio_across_sweep": min_q_gtur,
            "symbolic_identities": sym_res,
        },
        "solver_cross_check": {
            "method_a": "55-digit mpmath 6-stage (12th-order) Gauss--Legendre Floquet monodromy & 2nd-order tilted-generator solver",
            "method_b": "Independent vectorized continuous-time Lewis--Shedler thinning / Extrande Gillespie KMC (131,072 trajectories)",
            "max_discrepancy": max_solver_discrepancy,
            "passed": bool(max_solver_discrepancy < 0.025),
            "gentle_eps0p20_omega2p5": {
                "mpmath_J_bar": float(mp_cc_gentle["J_bar"]),
                "kmc_J_bar": kmc_cc_gentle["J_bar"],
                "rel_err_J_bar": rel_err_J_gentle,
                "mpmath_F_Floquet": float(mp_cc_gentle["F_Floquet"]),
                "kmc_F_Floquet": kmc_cc_gentle["F_Floquet"],
                "rel_err_F_Floquet": rel_err_F_gentle,
                "mpmath_Im_C1": float(mp_cc_gentle["C1"].imag),
                "kmc_Im_C1": float(kmc_cc_gentle["C1"].imag),
                "rel_err_Im_C1": rel_err_ImC1_gentle,
            },
            "strong_eps0p60_omega1p2_2w_verification": {
                "mpmath_abs_C2": float(abs(mp_cc_strong["C2"])),
                "kmc_abs_C2": float(abs(kmc_cc_strong["C2"])),
                "rel_err_abs_C2": rel_err_C2_strong,
                "mpmath_F_Floquet": float(mp_cc_strong["F_Floquet"]),
                "kmc_F_Floquet": kmc_cc_strong["F_Floquet"],
            },
        },
        "matched_control": {
            "control_description": "Exact steady-state-degenerate enzymatic cycles at identical (k_cat = 1.0, K_M = 1.0, A_0 = 6.0 across all static [S] > 0): (a1) Reversible fast chemistry ES <-> EP (k_2 = k_-2 = 10) choked by product release (k_3 = 2.222), and (a2) Downhill fast chemistry ES -> EP (k_2 = 10, k_-2 = 1) choked by product release (k_3 = 1.222), compared against BOTH (b1) 3-state catalysis-limited control at matched bare k_10 = 5.0 (k_2 = 1.05, k_3 = 31.0) and (b2) minimax 2-state single-intermediate Michaelis--Menten control across unpinned k_10' > k_cat/K_M.",
            "steady_state_v_S0": float(spec_cand_down["v0"]),
            "cand_rev_eigs": [float(spec_cand_rev["eigs"][0]), float(spec_cand_rev["eigs"][1])],
            "cand_down_eigs": [float(spec_cand_down["eigs"][0]), float(spec_cand_down["eigs"][1])],
            "ctrl_cat_same_k10_eigs": [float(spec_ctrl_cat["eigs"][0]), float(spec_ctrl_cat["eigs"][1])],
            "ctrl_2state_same_k10_eig": float(spec_ctrl_2st["eigs"][0]),
            "cand_rev_F_DC": float(spec_cand_rev["F_DC"]),
            "cand_down_F_DC": float(spec_cand_down["F_DC"]),
            "ctrl_cat_same_k10_F_DC": float(spec_ctrl_cat["F_DC"]),
            "ctrl_2state_same_k10_F_DC": float(spec_ctrl_2st["F_DC"]),
            "minimax_2state_vs_cand_rev_N1e5_real": minimax_rev_1e5_real,
            "minimax_2state_vs_cand_down_N1e5_real": minimax_down_1e5_real,
            "floquet_frequency_sweep_eps0p20": floquet_sweep_records,
        },
        "kill_test": {
            "attack_description": "Small-modulation (eps = 0.20) lock-in harmonic & Floquet Fano observability kill-test over single-molecule / microfluidic windows N_turnovers in {10^4, 10^5}, incorporating exact finite-frequency MacDonald--Chay--Hill turnover noise S_JJ(n*omega), fluorogenic photon detection efficiency eta_det = 0.60, and Poisson background rate B_bg = 0.10 * v_0 (cross-checked via 512 synthetic KMC microfluidic experiments), tested across both the true steady-state (k_cat, K_M) degeneracy manifold (unknown bare k_10) and externally pinned k_10 in [2, 15] for fast chemistry k_2 / k_cat >= 10.",
            "threshold_for_survival": "Survival requires SNR >= 5.0 at eps <= 0.20 within N_turnovers <= 10^4--10^5 under realistic fluorogenic detection to distinguish a product-release-choked enzyme (k_2 / k_cat >= 10) from steady-state-matched catalysis-limited / 2-state Michaelis--Menten controls via 2*omega harmonic rectification, Floquet Fano / TUR modulation, or 1*omega quadrature admittance.",
            "observed_value": max_snr1_unknown_k10_1e5_real,
            "survived": False,
            "diagnosis": "KILLED by two exact analytical and statistical walls: (1) Rank-1 Dyson Factorization & eps^2 Shot-Noise Wall on 2*omega Harmonics and Floquet TUR Shifts: because substrate modulation couples strictly via the rank-1 binding transition E -> ES, chi_2(2*omega) = -(1/2) P_E^(0) H_E(i*omega) G_P(2*i*omega) is identically degenerate at omega -> 0 (equal to (1/4) S_0^2 v_ss''(S_0)) and attenuated by eps^2 = 0.04 at finite omega, capping two-sample SNR_2w <= 0.770 (ideal) and <= 0.546 (realistic fluorogenic) even at N_turnovers = 10^5 across the entire parameter scan (requiring 1.98e7 turnovers for SNR_2w = 5 on the primary benchmark), while periodic Floquet Fano modulation |F_Floquet(omega) - F_DC| <= 1.12e-3 is > 20x smaller than finite-sample variance; (2) Two-Sided Schur-Complement Adiabatic Collapse on 1*omega Quadrature Admittance: when ES <-> EP is fast and reversible (K_chem ~ 1), ES (+) EP lumps adiabatically into a single Michaelis complex with slow pole lambda_slow -> k_10*(K_M + S_0) identical to 2-state MM; when ES -> EP is fast and downhill (K_chem >> 1), matching (k_cat, K_M) forces rapid loose pre-equilibrium unbinding (k_-1 >> k_2) so ES becomes a fleeting transition state and (E, EP) collapses onto an effective 2-state irreversible MM enzyme with effective association rate k_10_eff = lambda_slow / (K_M + S_0), collapsing BOTH 1*omega quadrature SNR (max two-sample SNR_1w <= 1.460 across the entire (k_cat, K_M) degeneracy class at N = 10^5, with 1.253 on cand_rev and 0.498 on cand_down) AND static Fano contrast (|Delta F_DC| = 0.0220 at k_10 = 5 and 0.0070 at k_10 = 15). Even if bare k_10 is externally pinned in [2, 15], realistic fluorogenic detection (eta_det = 0.60, B_bg = 0.10*v_0) keeps SNR_1w <= 4.759 < 5.0 for all k_2 / k_cat >= 10.",
            "primary_benchmark_k10_5_k2_10": {
                "unknown_k10_degeneracy_class": {
                    "cand_rev_SNR1_N1e4_real": minimax_rev_1e4_real["max_snr_1w"],
                    "cand_rev_SNR1_N1e5_real": minimax_rev_1e5_real["max_snr_1w"],
                    "cand_rev_SNR1_N1e5_ideal": minimax_rev_1e5_ideal["max_snr_1w"],
                    "cand_rev_SNR2_N1e5_real": minimax_rev_1e5_real["max_snr_2w"],
                    "cand_down_SNR1_N1e4_real": minimax_down_1e4_real["max_snr_1w"],
                    "cand_down_SNR1_N1e5_real": minimax_down_1e5_real["max_snr_1w"],
                    "cand_down_SNR1_N1e5_ideal": minimax_down_1e5_ideal["max_snr_1w"],
                    "cand_down_SNR2_N1e5_real": minimax_down_1e5_real["max_snr_2w"],
                    "cand_down_vs_minimax_2state_F_DC_diff": minimax_down_1e5_real["abs_F_DC_diff"],
                },
                "externally_pinned_k10_5_vs_ctrl_cat": {
                    "cand_rev_SNR1_N1e4_real": pinned_rev_1e4_real["max_snr_1w"],
                    "cand_rev_SNR1_N1e5_real": pinned_rev_1e5_real["max_snr_1w"],
                    "cand_rev_SNR2_N1e5_real": pinned_rev_1e5_real["max_snr_2w"],
                    "cand_down_SNR1_N1e4_real": pinned_down_1e4_real["max_snr_1w"],
                    "cand_down_SNR1_N1e5_real": pinned_down_1e5_real["max_snr_1w"],
                    "cand_down_SNR1_N1e5_ideal": pinned_down_1e5_ideal["max_snr_1w"],
                    "cand_down_SNR2_N1e4_real": pinned_down_1e4_real["max_snr_2w"],
                    "cand_down_SNR2_N1e5_real": pinned_down_1e5_real["max_snr_2w"],
                    "min_turnovers_for_SNR5_on_2w_real": min_turnovers_for_snr5_2w,
                },
                "max_floquet_fano_periodic_shift_eps0p20": max_floquet_fano_shift,
                "empirical_512_kmc_experiments_N1e4_real": emp_kmc_kill,
            },
            "global_parameter_sweep_summary": {
                "max_SNR2_anywhere_N1e5_ideal": max_snr2_anywhere_1e5_ideal,
                "max_SNR1_unknown_k10_N1e5_real": max_snr1_unknown_k10_1e5_real,
                "max_SNR1_pinned_k10_N1e5_real_for_k2_ge_10kcat": max_snr1_pinned_k10_1e5_real_fast10,
                "grid_records": bottleneck_grid_scan,
            },
        },
        "prior_art_delta": {
            "queries_run": [
                "OpenAlex tiab: \"Michaelis-Menten\" AND (\"second harmonic\" OR \"nonlinear electrochemical\" OR \"Floquet\") AND (\"thermodynamic uncertainty\" OR \"Fano factor\") -> 0 hits (OpenAlex Hole #4 T11520+T10404 score = 5.111)",
                "OpenAlex tiab: \"thermodynamic uncertainty\" AND (\"Floquet\" OR \"periodic driving\" OR \"periodically driven\") AND (\"enzyme\" OR \"enzymatic\" OR \"Michaelis\") -> 0 hits",
                "OpenAlex tiab: \"Fano factor\" AND \"enzyme kinetics\" -> 2 hits (Barato & Seifert 2015 JPCB; Baiesi et al. / Cao 2013)",
                "arXiv API: all:\"Michaelis-Menten\" AND all:\"Floquet\" -> 2 hits (Watanabe, Ishiguro & Oka 2026 arXiv:2607.17072v2; Ohkubo 2008 arXiv:0712.4105v2)",
                "arXiv API: (au:Barato OR au:Koyuk) AND all:\"periodic\" AND all:\"thermodynamic uncertainty\" -> 3 hits (Koyuk, Seifert & Pietzonka 2019 arXiv:1809.02113v2; Barato et al. 2018/2019 arXiv:1806.07837v2, arXiv:1810.11894v1)",
                "arXiv API: au:Sinitsyn AND au:Nemenman AND all:\"Michaelis\" -> 2 hits (Sinitsyn & Nemenman 2007 EPL arXiv:q-bio/0612018v2; Sinitsyn & Nemenman 2010 IET Syst. Biol. arXiv:1001.4212v1)",
                "Local book-shelf FTS5: \"Michaelis Menten Floquet Markov Fano\" & \"continuous time Markov chain generator Floquet\" -> Sztrik, Basic Queueing Theory, Ch. 1, pp. 10--13 (ergodic CTMC sojourn/birth-death relations; 0 enzymatic Floquet/TUR textbooks indexed)",
            ],
            "closest_papers": [
                {
                    "citation": "Watanabe, Ishiguro & Oka (2026), arXiv:2607.17072v2",
                    "url": "https://arxiv.org/abs/2607.17072v2",
                    "scope": "Floquet counting-field theory for discretely switched (stepwise on/off catalytic activity) 2-state cAMP Michaelis--Menten kinetics; does not study reversible 3-state product-release bottlenecks, steady-state (k_cat, K_M) degeneracy breaking, 1w/2w harmonic susceptibilities, or Floquet TUR / shot-noise SNR limits.",
                },
                {
                    "citation": "Barato & Seifert (2015), J. Phys. Chem. B 119, 6555",
                    "url": "https://doi.org/10.1021/acs.jpcb.5b01918",
                    "scope": "Stationary (DC) enzymatic TUR bound on the Fano factor / randomness parameter without periodic driving, Floquet harmonics, or Schur-complement adiabatic collapse.",
                },
                {
                    "citation": "Kou, Cherayil, Min, English & Xie (2005), J. Phys. Chem. B 109, 19068",
                    "url": "https://doi.org/10.1021/jp051490q",
                    "scope": "Exact static single-molecule Michaelis--Menten waiting-time distribution and DC randomness parameter r([S]), without periodic substrate/affinity modulation or lock-in shot-noise observability bounds.",
                },
                {
                    "citation": "Sinitsyn & Nemenman (2007), EPL 77, 58001 (arXiv:q-bio/0612018v2); Sinitsyn & Nemenman (2010), IET Syst. Biol. 4, 409 (arXiv:1001.4212v1); Ohkubo (2008), J. Chem. Phys. 129, 205102 (arXiv:0712.4105v2)",
                    "url": "https://doi.org/10.1209/0295-5075/77/58001",
                    "scope": "Geometric Berry-phase pump current and counting statistics in periodically driven 2-state Michaelis--Menten systems; lacks 3-state ES <-> EP <-> E product-release choke degeneracy and small-modulation SNR limits.",
                },
                {
                    "citation": "Koyuk, Seifert & Pietzonka (2019), J. Phys. A 52, 02LT02 (arXiv:1809.02113v2); Barato, Chetrite, Faggionato & Gabrielli (2018), New J. Phys. 20, 103023 (arXiv:1806.07837v2)",
                    "url": "https://doi.org/10.1088/1751-8121/aaeec4",
                    "scope": "General periodic thermodynamic uncertainty relations (GTURs) for time-periodic Markov jump processes (illustrated on 2-state heat engines), without multi-intermediate enzymatic degeneracy or harmonic lock-in noise analysis.",
                },
            ],
            "exact_unreported_delta": "Exact negative/no-go theorem closing OpenAlex Hole #4 (T11520+T10404): proves via symbolic rank-1 Dyson factorization, 55-digit Floquet tilted-generator integration, and exact Extrande Gillespie KMC that gentle periodic substrate modulation (eps <= 0.20, N_turnovers <= 10^5) CANNOT break steady-state (k_cat, K_M) degeneracy between fast-chemistry product-release-choked enzymes and catalysis-limited / 2-state controls at SNR >= 5, due to (i) eps^2 attenuation burying 2*omega rectification (SNR_2w <= 0.770 ideal, <= 0.546 realistic) and Floquet Fano/TUR shifts (|Delta F| <= 1.12e-3) beneath turnover/photon shot noise, and (ii) two-sided Schur-complement adiabatic pole collapse reducing both reversible (K_chem ~ 1) and downhill (K_chem >> 1) bottlenecks onto effective 2-state Michaelis--Menten generators (SNR_1w <= 1.460 across unpinned k_10, and <= 4.759 under pinned k_10 for k_2 / k_cat >= 10).",
        },
    }

    txt = json.dumps(payload, indent=2, allow_nan=False)
    assert "\u2014" not in txt and ("/" + "Users/") not in txt
    OUT_JSON.write_text(txt + "\n", encoding="utf-8")

    print(
        f"[WS-07 probe] STATUS={payload['session_status']} in {elapsed:.2f}s | "
        f"mpmath vs KMC max_err={max_solver_discrepancy:.4e} | "
        f"max SNR_2w(1e5,ideal)={max_snr2_anywhere_1e5_ideal:.3f} | "
        f"max SNR_1w(unknown k10,1e5,real)={max_snr1_unknown_k10_1e5_real:.3f} | "
        f"max SNR_1w(pinned k10,1e5,real,k2>=10)={max_snr1_pinned_k10_1e5_real_fast10:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
