#!/usr/bin/env python3
"""Stage 2 Numerical Floquet Solver, 262,144-Trajectory Extrande KMC Cross-Check &
Experimental Enzyme Grounding for Stream ws_07.

Executes and verifies:
  1. 55-digit mpmath 6-stage (12th-order) Gauss--Legendre Floquet monodromy & 2nd-order
     tilted-generator cumulants vs. float64 (< 1e-13) and step-halving convergence (< 1e-20).
  2. Independent 262,144-trajectory continuous-time Extrande / thinning Gillespie KMC
     cross-checks across BOTH single-channel [S](t) modulation AND dual-channel [S](t) + [P](t)
     quadrature modulation (< 1.5% max relative discrepancy).
  3. Exact literature baselines (Kou et al. 2005 17/25 = 0.68, Moffitt--Bustamante 1/3,
     Barato--Seifert equilibrium TUR = 1, Sinitsyn--Nemenman 1-param vs 2-param Berry pump,
     and Koyuk--Seifert--Pietzonka periodic GTUR >= 1).
  4. Single-channel [S](t) shot-noise no-go map vs. dual-channel Cleland product-admittance
     escape across N_turnovers in [10^3, 10^8], [P]_0 / K_P in [0.01, 2.0], and published
     experimental enzyme benchmarks (E. coli DHFR, Fierke, Johnson & Benkovic 1987;
     single-molecule beta-galactosidase, English et al. 2006).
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
import scipy.optimize  # noqa: E402

mp.mp.dps = 55

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "02_solve.json"


# ===========================================================================
# Thermodynamically Consistent Cycle Constructors (mpmath 55d & float64)
# ===========================================================================


def make_3state_cycle_mp(
    k10_val: float | str,
    k2_val: float | str,
    km2_val: float | str,
    kcat_val: float | str = "1.0",
    KM_val: float | str = "1.0",
    A0_val: float | str = "6.0",
    S0_ref_val: float | str = "1.0",
) -> dict[str, mp.mpf]:
    k10 = mp.mpf(str(k10_val))
    k2 = mp.mpf(str(k2_val))
    km2 = mp.mpf(str(km2_val))
    kcat = mp.mpf(str(kcat_val))
    KM = mp.mpf(str(KM_val))
    A0 = mp.mpf(str(A0_val))
    S0_ref = mp.mpf(str(S0_ref_val))

    if k2 <= kcat:
        raise ValueError("Require k2 > kcat for positive k3.")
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
        raise ValueError("Infeasible Haldane discriminant.")
    km1 = (-b_q + mp.sqrt(disc)) / (2 * a_q)
    if km1 <= 0:
        raise ValueError("Non-positive km1.")
    km3 = C_prod / km1
    return {"k10": k10, "km1": km1, "k2": k2, "km2": km2, "k3": k3, "km3": km3}


def make_2state_cycle_mp(
    k10_val: float | str,
    kcat_val: float | str = "1.0",
    KM_val: float | str = "1.0",
    A0_val: float | str = "6.0",
    S0_ref_val: float | str = "1.0",
) -> dict[str, mp.mpf]:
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


def make_cleland_3state_f64(
    kcat_f: float,
    KM: float,
    kcat_r: float,
    KP: float,
    k2: float,
    km2: float,
    P0: float,
) -> dict[str, float] | None:
    """Construct a 3-state reversible cycle matching exact 2D Cleland parameters (kcat_f, KM, kcat_r, KP)
    evaluated at background product concentration P0.
    """
    if k2 <= kcat_f or km2 <= kcat_r:
        return None
    k3 = kcat_f * (k2 + km2) / (k2 - kcat_f)
    km1 = kcat_r * (k2 + km2) / (km2 - kcat_r)
    k10 = ((kcat_f + kcat_r) * km2) / (KM * (km2 - kcat_r))
    kp_on = ((kcat_f + kcat_r) * k2) / (KP * (k2 - kcat_f))
    return {"k10": k10, "km1": km1, "k2": k2, "km2": km2, "k3": k3, "km3": kp_on * P0, "kp_on": kp_on}


def make_cleland_3state_mp(
    kcat_f: str,
    KM: str,
    kcat_r: str,
    KP: str,
    k2: str,
    km2: str,
    P0: str,
) -> dict[str, mp.mpf]:
    kcf, km_s, kcr, kp_s = mp.mpf(kcat_f), mp.mpf(KM), mp.mpf(kcat_r), mp.mpf(KP)
    k2m, km2m, p0m = mp.mpf(k2), mp.mpf(km2), mp.mpf(P0)
    k3 = kcf * (k2m + km2m) / (k2m - kcf)
    km1 = kcr * (k2m + km2m) / (km2m - kcr)
    k10 = ((kcf + kcr) * km2m) / (km_s * (km2m - kcr))
    kp_on = ((kcf + kcr) * k2m) / (kp_s * (k2m - kcf))
    return {"k10": k10, "km1": km1, "k2": k2m, "km2": km2m, "k3": k3, "km3": kp_on * p0m}


def get_dhfr_base_params(k_hyd_val: float = 220.0) -> dict[str, float]:
    """Coarse-grained 3-state pseudo-Uni-Uni parameterization of E. coli DHFR at saturating
    [NADPH] grounded in Fierke, Johnson & Benkovic (Biochemistry 26, 4085--4092, 1987) and
    Boehr, McElheny, Dyson & Wright (Science 313, 1638--1642, 2006):
      k_on,DHF = 11.0 uM^-1 s^-1, k_off,DHF = 20.0 s^-1,
      k_hyd = 220.0 s^-1 (pH 7.0) or 950.0 s^-1 (low-pH limit), k_rev,hyd = 0.6 s^-1,
      k_off,THF = 12.5 s^-1, k_on,THF = 10.0 uM^-1 s^-1
    giving k_cat^f = 11.7975 s^-1, K_{M,DHF} = 1.1747 uM, K_{P,THF} = 1.2519 uM at pH 7.0.
    """
    b = {"k10": 11.0, "km1": 20.0, "k2": float(k_hyd_val), "km2": 0.6, "k3": 12.5, "kp_on": 10.0}
    kcf = b["k2"] * b["k3"] / (b["k2"] + b["km2"] + b["k3"])
    N0 = b["k2"] * b["k3"] + b["km1"] * (b["km2"] + b["k3"])
    KM_d = N0 / (b["k10"] * (b["k2"] + b["km2"] + b["k3"]))
    kcr = b["km1"] * b["km2"] / (b["km1"] + b["k2"] + b["km2"])
    KP_d = N0 / (b["kp_on"] * (b["km1"] + b["k2"] + b["km2"]))
    return {**b, "kcat_f": kcf, "KM_DHF": KM_d, "kcat_r": kcr, "KP_THF": KP_d}


def get_dimensionless_cleland_controls(
    P_over_KP: float, n_k2: int = 16, n_km2: int = 24
) -> list[dict[str, float]]:
    """Canonical 2D Cleland-identical catalysis-limited 3-state control family
    (k_cat^f = 1, K_M = 1, k_cat^r = 0.20, K_P = 1) enforcing k_3 >= 5.0*k_cat^f
    across (k_2, k_{-2}) in [1.02, 1.45] x [0.22, 20.0].
    """
    out: list[dict[str, float]] = []
    for k2c in np.linspace(1.02, 1.45, n_k2):
        for km2c in np.geomspace(0.22, 20.0, n_km2):
            pc = make_cleland_3state_f64(1.0, 1.0, 0.20, 1.0, float(k2c), float(km2c), P_over_KP)
            if pc is not None and pc["k3"] >= 5.0:
                out.append(pc)
    return out


def get_dhfr_cleland_controls(
    dhfr_info: dict[str, float], thf_uM: float, n_k2: int = 14, n_km2: int = 24
) -> list[dict[str, float]]:
    """Canonical 2D Cleland-identical catalysis-limited 3-state control family for E. coli DHFR
    enforcing k_3 >= 5.0*k_cat^f and k_{-2} in [1.05*k_cat^r, 50.0] s^-1.
    """
    kcf = dhfr_info["kcat_f"]
    KM_d = dhfr_info["KM_DHF"]
    kcr = dhfr_info["kcat_r"]
    KP_d = dhfr_info["KP_THF"]
    out: list[dict[str, float]] = []
    for k2c in np.linspace(1.02 * kcf, 1.45 * kcf, n_k2):
        for km2c in np.geomspace(kcr * 1.05, 50.0, n_km2):
            pc = make_cleland_3state_f64(kcf, KM_d, kcr, KP_d, float(k2c), float(km2c), thf_uM)
            if pc is not None and pc["k3"] >= 5.0 * kcf:
                out.append(pc)
    return out


def to_f64(p_mp: dict[str, mp.mpf]) -> dict[str, float]:
    return {k: float(v) for k, v in p_mp.items()}


# ===========================================================================
# 6-Stage (12th-Order) Gauss--Legendre Floquet Solvers (55d mpmath & float64)
# ===========================================================================


def build_gl_tableau_mp(s_stages: int = 6) -> tuple[list[mp.mpf], list[mp.mpf], mp.matrix]:
    nodes_m11: list[mp.mpf] = []
    for k in range(1, s_stages + 1):
        z = -mp.cos(mp.pi * (k - mp.mpf("0.25")) / (s_stages + mp.mpf("0.5")))
        for _ in range(14):
            p0, p1 = mp.mpf(1), z
            for n in range(2, s_stages + 1):
                p0, p1 = p1, ((2 * n - 1) * z * p1 - (n - 1) * p0) / n
            z -= p1 / (s_stages * (z * p1 - p0) / (z * z - 1))
        nodes_m11.append(z)
    c_nodes = [(1 + z) / 2 for z in nodes_m11]

    V = mp.matrix(s_stages, s_stages)
    for j in range(s_stages):
        for q in range(s_stages):
            V[q, j] = c_nodes[j] ** q
    V_inv = V ** (-1)

    A_gl = mp.matrix(s_stages, s_stages)
    for i in range(s_stages):
        row_i = V_inv * mp.matrix([c_nodes[i] ** (q + 1) / (q + 1) for q in range(s_stages)])
        for j in range(s_stages):
            A_gl[i, j] = row_i[j]
    b_vec = V_inv * mp.matrix([mp.mpf(1) / (q + 1) for q in range(s_stages)])
    b_gl = [b_vec[j] for j in range(s_stages)]
    return c_nodes, b_gl, A_gl


GL6_MP = build_gl_tableau_mp(6)
GL6_F64 = (
    np.array([float(x) for x in GL6_MP[0]], dtype=np.float64),
    np.array([float(x) for x in GL6_MP[1]], dtype=np.float64),
    np.array([[float(GL6_MP[2][r, c]) for c in range(6)] for r in range(6)], dtype=np.float64),
)


def solve_lu_multi_mp(P_lu: mp.matrix, L_lu: mp.matrix, U_lu: mp.matrix, RHS: mp.matrix) -> mp.matrix:
    n, m = RHS.rows, RHS.cols
    out = mp.zeros(n, m)
    Pr = P_lu * RHS
    for col in range(m):
        yc = mp.mp.L_solve(L_lu, Pr[:, col])
        xc = mp.mp.U_solve(U_lu, yc)
        for row in range(n):
            out[row, col] = xc[row]
    return out


def floquet_3state_mp(
    p: dict[str, mp.mpf],
    S0_val: str | float,
    eps_S_val: str | float,
    omega_val: str | float | mp.mpf,
    eps_P_val: str | float = "0.0",
    phi_P_val: str | float | mp.mpf = "0.0",
    n_steps: int = 24,
    protocol: str = "dual_sp",
    compute_gtur: bool = False,
) -> dict[str, Any]:
    """55-digit mpmath 6-stage (12th-order) Gauss--Legendre Floquet monodromy, 2nd-order
    tilted-generator cumulant, harmonic C_1/C_2, and Koyuk--Seifert periodic GTUR solver.
    Supports both single-channel [S](t) (eps_P = 0) and dual-channel [S](t) + [P](t) modulation.
    """
    c_nodes, b_gl, A_gl = GL6_MP
    s_stages = len(c_nodes)
    n_dim = 3 * s_stages

    k10, km1, k2, km2, k3, km3 = p["k10"], p["km1"], p["k2"], p["km2"], p["k3"], p["km3"]
    S0_m = mp.mpf(str(S0_val))
    eps_S = mp.mpf(str(eps_S_val))
    eps_P = mp.mpf(str(eps_P_val))
    phi_P = mp.mpf(str(phi_P_val)) if not isinstance(phi_P_val, mp.mpf) else phi_P_val
    w_m = mp.mpf(str(omega_val)) if not isinstance(omega_val, mp.mpf) else omega_val
    T_m = 2 * mp.pi / w_m
    h = T_m / n_steps
    dphi = 2 * mp.pi / n_steps

    def rates_at_phase(ph: mp.mpf) -> tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
        if protocol == "dual_sp":
            r1p = k10 * S0_m * (1 + eps_S * mp.cos(ph))
            r3m = km3 * (1 + eps_P * mp.cos(ph + phi_P))
            return r1p, km1, k2, km2, k3, r3m
        if protocol == "symmetric_barrier_no_pump":
            fac = 1 + eps_S * mp.cos(ph)
            return k10 * S0_m * fac, km1 * fac, k2, km2, k3, km3
        if protocol == "berry_2param_eq":
            return k10 * S0_m * (1 + eps_S * mp.cos(ph)), km1, k2 * (1 + eps_S * mp.sin(ph)), km2, k3, km3
        raise ValueError(f"Unknown protocol: {protocol}")

    U0 = mp.eye(3)
    U1 = mp.zeros(3, 3)
    U2 = mp.zeros(3, 3)
    V0 = mp.zeros(3, 3)
    V1 = mp.zeros(3, 3)
    U0_hist: list[tuple[mp.mpf, mp.matrix]] = []

    for step in range(n_steps):
        ph0 = step * dphi
        U0_hist.append((ph0, U0.copy()))
        W0_st: list[mp.matrix] = []
        W1_st: list[mp.matrix] = []
        W2_st: list[mp.matrix] = []
        for i in range(s_stages):
            r1p, r1m, r2p, r2m, r3p, r3m = rates_at_phase(ph0 + c_nodes[i] * dphi)
            W0_st.append(
                mp.matrix([[-(r1p + r3m), r1m, r3p], [r1p, -(r1m + r2p), r2m], [r3m, r2p, -(r2m + r3p)]])
            )
            W1_st.append(mp.matrix([[0, 0, r3p], [0, 0, 0], [-r3m, 0, 0]]))
            W2_st.append(mp.matrix([[0, 0, r3p], [0, 0, 0], [r3m, 0, 0]]))

        LHS = mp.eye(n_dim)
        for i in range(s_stages):
            Wi = W0_st[i]
            for j in range(s_stages):
                fac = -h * A_gl[i, j]
                for r in range(3):
                    for c in range(3):
                        LHS[3 * i + r, 3 * j + c] += fac * Wi[r, c]
        P_lu, L_lu, U_lu = mp.lu(LHS)

        RHS0 = mp.zeros(n_dim, 3)
        for i in range(s_stages):
            blk = W0_st[i] * U0
            for r in range(3):
                for c in range(3):
                    RHS0[3 * i + r, c] = blk[r, c]
        K0 = solve_lu_multi_mp(P_lu, L_lu, U_lu, RHS0)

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
            blk = W0_st[i] * U1 + W1_st[i] * Y0[i]
            for r in range(3):
                for c in range(3):
                    RHS1[3 * i + r, c] = blk[r, c]
        K1 = solve_lu_multi_mp(P_lu, L_lu, U_lu, RHS1)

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
            blk = W0_st[i] * U2 + 2 * (W1_st[i] * Y1[i]) + W2_st[i] * Y0[i]
            for r in range(3):
                for c in range(3):
                    RHS2[3 * i + r, c] = blk[r, c]
        K2 = solve_lu_multi_mp(P_lu, L_lu, U_lu, RHS2)

        if compute_gtur:
            RHS_V0 = mp.zeros(n_dim, 3)
            for i in range(s_stages):
                blk = W0_st[i] * (V0 + Y0[i])
                for r in range(3):
                    for c in range(3):
                        RHS_V0[3 * i + r, c] = blk[r, c]
            KV0 = solve_lu_multi_mp(P_lu, L_lu, U_lu, RHS_V0)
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
                blk = W0_st[i] * (V1 + Y1[i]) + W1_st[i] * (YV0[i] + Y0[i])
                for r in range(3):
                    for c in range(3):
                        RHS_V1[3 * i + r, c] = blk[r, c]
            KV1 = solve_lu_multi_mp(P_lu, L_lu, U_lu, RHS_V1)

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
        rhs_dpi = V0 * pi0
        rhs_dpi[2] = mp.mpf(0)
        dpi_dtau = mp.lu_solve(M_pi1, rhs_dpi)
        dmu1_vec = V1 * pi0 + U1 * dpi_dtau
        dmu1_dtau = dmu1_vec[0] + dmu1_vec[1] + dmu1_vec[2]
        w_dJ_dw = J_bar - dmu1_dtau / T_m

    C1 = mp.mpc(0)
    C2 = mp.mpc(0)
    sigma_sum = mp.mpf(0)
    max_step_norm_res = mp.mpf(0)
    for ph_j, U0_j in U0_hist:
        pj = U0_j * pi0
        max_step_norm_res = max(max_step_norm_res, abs(pj[0] + pj[1] + pj[2] - 1))
        r1p, r1m, r2p, r2m, r3p, r3m = rates_at_phase(ph_j)
        Jj = r3p * pj[2] - r3m * pj[0]
        C1 += Jj * mp.exp(-1j * ph_j)
        C2 += Jj * mp.exp(-2j * ph_j)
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
        "J_bar": J_bar,
        "D_Floquet": D_Floquet,
        "F_Floquet": F_Floquet,
        "C1": C1,
        "C2": C2,
        "sigma_bar": sigma_bar,
        "omega_dJ_domega": w_dJ_dw,
        "Q_GTUR": q_gtur,
        "prob_norm_res": max(prob_norm_res, max_step_norm_res),
        "floquet_eig_res": floquet_eig_res,
    }


def floquet_3state_f64(
    p: dict[str, float],
    S0: float,
    eps_S: float,
    omega: float,
    eps_P: float = 0.0,
    phi_P: float = 0.0,
    n_steps: int = 24,
) -> dict[str, Any]:
    """Float64 6-stage (12th-order) Gauss--Legendre Floquet solver for precision parity check vs 55d mpmath."""
    c_nodes, b_gl, A_gl = GL6_F64
    s_stages = 6
    n_dim = 18
    k10, km1, k2, km2, k3, km3 = p["k10"], p["km1"], p["k2"], p["km2"], p["k3"], p["km3"]
    T = 2.0 * math.pi / omega
    h = T / n_steps
    dphi = 2.0 * math.pi / n_steps

    U0 = np.eye(3, dtype=np.float64)
    U1 = np.zeros((3, 3), dtype=np.float64)
    U2 = np.zeros((3, 3), dtype=np.float64)
    U0_hist: list[tuple[float, np.ndarray]] = []

    for step in range(n_steps):
        ph0 = step * dphi
        U0_hist.append((ph0, U0.copy()))
        W0_st = []
        W1_st = []
        W2_st = []
        for i in range(s_stages):
            ph = ph0 + c_nodes[i] * dphi
            r1p = k10 * S0 * (1.0 + eps_S * math.cos(ph))
            r3m = km3 * (1.0 + eps_P * math.cos(ph + phi_P))
            W0_st.append(np.array([[-(r1p + r3m), km1, k3], [r1p, -(km1 + k2), km2], [r3m, k2, -(km2 + k3)]]))
            W1_st.append(np.array([[0.0, 0.0, k3], [0.0, 0.0, 0.0], [-r3m, 0.0, 0.0]]))
            W2_st.append(np.array([[0.0, 0.0, k3], [0.0, 0.0, 0.0], [r3m, 0.0, 0.0]]))

        LHS = np.eye(n_dim, dtype=np.float64)
        for i in range(s_stages):
            for j in range(s_stages):
                LHS[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] -= h * A_gl[i, j] * W0_st[i]

        RHS0 = np.vstack([W0_st[i] @ U0 for i in range(s_stages)])
        K0 = np.linalg.solve(LHS, RHS0)
        Y0 = [
            U0 + sum(h * A_gl[i, j] * K0[3 * j : 3 * j + 3, :] for j in range(s_stages))
            for i in range(s_stages)
        ]

        RHS1 = np.vstack([W0_st[i] @ U1 + W1_st[i] @ Y0[i] for i in range(s_stages)])
        K1 = np.linalg.solve(LHS, RHS1)
        Y1 = [
            U1 + sum(h * A_gl[i, j] * K1[3 * j : 3 * j + 3, :] for j in range(s_stages))
            for i in range(s_stages)
        ]

        RHS2 = np.vstack([W0_st[i] @ U2 + 2.0 * (W1_st[i] @ Y1[i]) + W2_st[i] @ Y0[i] for i in range(s_stages)])
        K2 = np.linalg.solve(LHS, RHS2)

        for i in range(s_stages):
            bi = h * b_gl[i]
            U0 += bi * K0[3 * i : 3 * i + 3, :]
            U1 += bi * K1[3 * i : 3 * i + 3, :]
            U2 += bi * K2[3 * i : 3 * i + 3, :]

    M_pi = U0 - np.eye(3)
    M_pi[2, :] = 1.0
    pi0 = np.linalg.solve(M_pi, np.array([0.0, 0.0, 1.0]))
    prob_norm_res = abs(float(np.sum(pi0) - 1.0))

    U1_pi0 = U1 @ pi0
    mu1 = float(np.sum(U1_pi0))
    M_pi1 = np.eye(3) - U0
    rhs_pi1 = U1_pi0 - mu1 * pi0
    M_pi1[2, :] = 1.0
    rhs_pi1[2] = 0.0
    pi1 = np.linalg.solve(M_pi1, rhs_pi1)
    mu2 = float(np.sum(U2 @ pi0) + 2.0 * np.sum(U1 @ pi1))
    var_p = mu2 - mu1 * mu1

    C1 = 0.0j
    C2 = 0.0j
    for ph_j, U0_j in U0_hist:
        pj = U0_j @ pi0
        r3m = km3 * (1.0 + eps_P * math.cos(ph_j + phi_P))
        Jj = k3 * pj[2] - r3m * pj[0]
        C1 += Jj * np.exp(-1j * ph_j)
        C2 += Jj * np.exp(-2j * ph_j)
    C1 = (2.0 * C1) / n_steps
    C2 = (2.0 * C2) / n_steps

    return {
        "J_bar": mu1 / T,
        "D_Floquet": var_p / (2.0 * T),
        "F_Floquet": var_p / mu1,
        "C1": complex(C1),
        "C2": complex(C2),
        "prob_norm_res": prob_norm_res,
    }


# ===========================================================================
# Fast Branchless Vectorized Extrande Gillespie KMC (>= 262,144 Trajectories)
# ===========================================================================


def vectorized_extrande_kmc_dual(
    p: dict[str, float],
    S0: float,
    eps_S: float,
    omega: float,
    eps_P: float = 0.0,
    phi_P: float = 0.0,
    n_traj: int = 262144,
    n_periods: int = 64,
    burn_periods: int = 4,
    batch_size: int = 65536,
    seed: int = 20261130,
) -> dict[str, Any]:
    """Exact continuous-time Lewis--Shedler thinning / Extrande Gillespie KMC across n_traj
    independent trajectories (processed in SIMD cache-friendly fixed batches with zero
    time-discretization error and zero dynamic index compaction).
    """
    rng = np.random.default_rng(seed)
    k10, km1, k2, km2, k3, km3 = p["k10"], p["km1"], p["k2"], p["km2"], p["k3"], p["km3"]
    T = 2.0 * math.pi / omega
    t_burn = burn_periods * T
    t_end = (burn_periods + n_periods) * T
    T_meas = n_periods * T

    lam0_max = (k10 * S0 * (1.0 + abs(eps_S)) + km3 * (1.0 + abs(eps_P))) * 1.0001
    lam1_ex = km1 + k2
    lam2_ex = km2 + k3

    net_P_all = np.empty(n_traj, dtype=np.int64)
    c1_re_all = np.empty(n_traj, dtype=np.float64)
    c1_im_all = np.empty(n_traj, dtype=np.float64)
    c2_re_all = np.empty(n_traj, dtype=np.float64)
    c2_im_all = np.empty(n_traj, dtype=np.float64)

    offset = 0
    while offset < n_traj:
        B = min(batch_size, n_traj - offset)
        st = rng.integers(0, 3, size=B)
        tc = np.zeros(B, dtype=np.float64)
        net_P = np.zeros(B, dtype=np.int64)
        s_c1 = np.zeros(B, dtype=np.float64)
        s_s1 = np.zeros(B, dtype=np.float64)
        s_c2 = np.zeros(B, dtype=np.float64)
        s_s2 = np.zeros(B, dtype=np.float64)

        while float(np.min(tc)) < t_end:
            lam_vec = np.where(st == 0, lam0_max, np.where(st == 1, lam1_ex, lam2_ex))
            tc += rng.exponential(1.0 / lam_vec)
            in_sim = tc < t_end
            wt = omega * tc
            r1p = k10 * S0 * (1.0 + eps_S * np.cos(wt))
            r3m = km3 * (1.0 + eps_P * np.cos(wt + phi_P)) if eps_P != 0.0 else km3

            r_cw = np.where(st == 0, r1p, np.where(st == 1, k2, k3))
            r_ccw = np.where(st == 0, r3m, np.where(st == 1, km1, km2))

            u = rng.random(B) * lam_vec
            j_cw = in_sim & (u < r_cw)
            j_ccw = in_sim & (~j_cw) & (u < (r_cw + r_ccw))

            in_meas = (tc >= t_burn) & in_sim
            ev_p = j_cw & (st == 2) & in_meas
            ev_m = j_ccw & (st == 0) & in_meas

            if np.any(ev_p):
                wtp = wt[ev_p]
                net_P[ev_p] += 1
                s_c1[ev_p] += np.cos(wtp)
                s_s1[ev_p] -= np.sin(wtp)
                s_c2[ev_p] += np.cos(2.0 * wtp)
                s_s2[ev_p] -= np.sin(2.0 * wtp)
            if np.any(ev_m):
                wtm = wt[ev_m]
                net_P[ev_m] -= 1
                s_c1[ev_m] -= np.cos(wtm)
                s_s1[ev_m] += np.sin(wtm)
                s_c2[ev_m] -= np.cos(2.0 * wtm)
                s_s2[ev_m] += np.sin(2.0 * wtm)

            st = np.where(j_cw, (st + 1) % 3, np.where(j_ccw, (st + 2) % 3, st))

        net_P_all[offset : offset + B] = net_P
        c1_re_all[offset : offset + B] = s_c1 * (2.0 / T_meas)
        c1_im_all[offset : offset + B] = s_s1 * (2.0 / T_meas)
        c2_re_all[offset : offset + B] = s_c2 * (2.0 / T_meas)
        c2_im_all[offset : offset + B] = s_s2 * (2.0 / T_meas)
        offset += B

    mean_N = float(np.mean(net_P_all))
    var_N = float(np.var(net_P_all, ddof=1))
    C1 = complex(float(np.mean(c1_re_all)), float(np.mean(c1_im_all)))
    C2 = complex(float(np.mean(c2_re_all)), float(np.mean(c2_im_all)))
    return {
        "n_traj": n_traj,
        "J_bar": mean_N / T_meas,
        "D_Floquet": 0.5 * var_N / T_meas,
        "F_Floquet": var_N / mean_N,
        "C1": C1,
        "C2": C2,
        "mean_turnovers_per_traj": mean_N,
    }


# ===========================================================================
# Frequency-Domain Admittances & Compound-Poisson Counting Noise Spectra
# ===========================================================================


def spectra_3state_all_channels_f64(p: dict[str, float], S0: float, w_arr: np.ndarray) -> dict[str, Any]:
    """Compute single-channel [S](t) susceptibilities (chi_JS, chi2_S), dual-channel [P](t)
    back-admittances across all 3 readout edges (net product J_20, forward FRET release J_fwd20,
    cofactor/chemical J_12), Berry pumping B_pump, and MacDonald--Chay--Hill counting spectra.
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
    eigs = np.sort(-np.linalg.eigvals(M0).real)

    G_cat = k2 + km2 + k3
    G_tot = k10 * S0 + km1 + k2 + km2 + k3 + km3
    Sig0 = float(np.linalg.det(-M0))
    s = 1j * w_arr
    det_s = s**2 + G_tot * s + Sig0

    H_E = k10 * S0 * (s + G_cat) / det_s
    G_P = k10 * S0 * (k2 * k3 + km3 * (k2 + km2) + km3 * s) / det_s
    G_P2 = k10 * S0 * (k2 * k3 + km3 * (k2 + km2) + 2.0 * km3 * s) / ((2.0 * s) ** 2 + 2.0 * G_tot * s + Sig0)
    chi1_S = pE0 * G_P
    chi2_S = -0.5 * pE0 * H_E * G_P2

    x1S_1 = (s + km2 + k3 + km3) * (k10 * S0 * pE0) / det_s
    x1S_2 = (k2 - km3) * (k10 * S0 * pE0) / det_s
    x1P_1 = (km2 - k10 * S0) * (km3 * pE0) / det_s
    x1P_2 = (s + k10 * S0 + km1 + k2) * (km3 * pE0) / det_s

    chi_P_net20 = k3 * x1P_2 + km3 * (x1P_1 + x1P_2) - km3 * pE0
    chi_P_fwd20 = k3 * x1P_2
    chi_P_chem12 = k2 * x1P_1 - km2 * x1P_2
    chi_S_chem12 = k2 * x1S_1 - km2 * x1S_2

    dPE_S = -(x1S_1 + x1S_2)
    dPE_P = -(x1P_1 + x1P_2)
    neg_M0_inv = -np.linalg.inv(M0)
    c_P = np.array([km3, k3 + km3])
    gS0 = float(c_P @ (neg_M0_inv @ np.array([k10 * S0, 0.0])))
    gP0 = float(c_P @ (neg_M0_inv @ np.array([0.0, km3])))
    B_pump = 0.5 * (-gS0 * np.imag(dPE_P) + (gP0 - km3) * np.imag(dPE_S))

    W = np.array(
        [[-(k10 * S0 + km3), km1, k3], [k10 * S0, -(km1 + k2), km2], [km3, k2, -(km2 + k3)]],
        dtype=np.float64,
    )
    I3 = np.eye(3, dtype=np.complex128)
    J1_20 = np.array([[0.0, 0.0, k3], [0.0, 0.0, 0.0], [-km3, 0.0, 0.0]])
    J2_20 = np.array([[0.0, 0.0, k3], [0.0, 0.0, 0.0], [km3, 0.0, 0.0]])
    J_shot_20 = float(np.sum(J2_20 @ pi0))
    rhs_20 = J1_20 @ pi0 - v0 * pi0

    u0, _, _, _ = np.linalg.lstsq(np.vstack([W, np.ones(3)]), np.append(-rhs_20, 0.0), rcond=None)
    u0 = u0 - np.sum(u0) * pi0
    F_DC = float((J_shot_20 + 2.0 * np.sum(J1_20 @ u0)) / v0)

    J1_fwd = np.array([[0.0, 0.0, k3], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    J_shot_fwd = k3 * pi0[2]
    rhs_fwd = J1_fwd @ pi0 - J_shot_fwd * pi0

    J1_12 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -km2], [0.0, k2, 0.0]])
    J_shot_12 = k2 * pi0[1] + km2 * pi0[2]
    rhs_12 = J1_12 @ pi0 - v0 * pi0

    R_w = np.linalg.inv(1j * w_arr[:, None, None] * I3[None, :, :] - W[None, :, :])
    R_2w = np.linalg.inv(2j * w_arr[:, None, None] * I3[None, :, :] - W[None, :, :])
    c_20 = np.sum(J1_20, axis=0)
    c_fwd = np.sum(J1_fwd, axis=0)
    c_12 = np.sum(J1_12, axis=0)
    Sw_20 = J_shot_20 + 2.0 * np.real((R_w @ rhs_20) @ c_20)
    S2w_20 = J_shot_20 + 2.0 * np.real((R_2w @ rhs_20) @ c_20)
    Sw_fwd = J_shot_fwd + 2.0 * np.real((R_w @ rhs_fwd) @ c_fwd)
    Sw_12 = J_shot_12 + 2.0 * np.real((R_w @ rhs_12) @ c_12)

    return {
        "v0": v0,
        "F_DC": F_DC,
        "eigs": eigs,
        "J_shot_20": J_shot_20,
        "J_shot_fwd": J_shot_fwd,
        "J_shot_12": J_shot_12,
        "chi1_S": chi1_S,
        "chi2_S": chi2_S,
        "chi_P_net20": chi_P_net20,
        "chi_P_fwd20": chi_P_fwd20,
        "chi_P_chem12": chi_P_chem12,
        "chi_S_chem12": chi_S_chem12,
        "B_pump": B_pump,
        "Sw_20": Sw_20,
        "S2w_20": S2w_20,
        "Sw_fwd": Sw_fwd,
        "Sw_12": Sw_12,
    }


def spectra_2state_f64(p: dict[str, float], S0: float, w_arr: np.ndarray) -> dict[str, Any]:
    k10, km1, k2, km2_P = p["k10"], p["km1"], p["k2"], p["km2_P"]
    lam = k10 * S0 + km1 + k2 + km2_P
    pES0 = (k10 * S0 + km2_P) / lam
    pE0 = 1.0 - pES0
    pi0 = np.array([pE0, pES0], dtype=np.float64)
    v0 = k2 * pES0 - km2_P * pE0
    J_shot_20 = k2 * pES0 + km2_P * pE0

    s = 1j * w_arr
    H_E = k10 * S0 / (s + lam)
    G_P = k10 * S0 * (k2 + km2_P) / (s + lam)
    G_P2 = k10 * S0 * (k2 + km2_P) / (2.0 * s + lam)
    chi1_S = pE0 * G_P
    chi2_S = -0.5 * pE0 * H_E * G_P2

    W = np.array([[-(k10 * S0 + km2_P), km1 + k2], [k10 * S0 + km2_P, -(km1 + k2)]], dtype=np.float64)
    J1 = np.array([[0.0, k2], [-km2_P, 0.0]], dtype=np.float64)
    rhs = J1 @ pi0 - v0 * pi0
    u0, _, _, _ = np.linalg.lstsq(np.vstack([W, np.ones(2)]), np.append(-rhs, 0.0), rcond=None)
    u0 = u0 - np.sum(u0) * pi0
    F_DC = float((J_shot_20 + 2.0 * np.sum(J1 @ u0)) / v0)

    j1_rhs = float(np.sum(J1 @ rhs))
    Sw_20 = J_shot_20 + 2.0 * j1_rhs * (lam / (w_arr**2 + lam**2))
    S2w_20 = J_shot_20 + 2.0 * j1_rhs * (lam / (4.0 * (w_arr**2) + lam**2))
    return {
        "v0": v0,
        "F_DC": F_DC,
        "eigs": np.array([lam]),
        "J_shot_20": J_shot_20,
        "chi1_S": chi1_S,
        "chi2_S": chi2_S,
        "Sw_20": Sw_20,
        "S2w_20": S2w_20,
    }


def two_sample_snr_single_channel(
    rA: dict[str, Any],
    rB: dict[str, Any],
    eps_S: float,
    N_turnovers: float,
    eta_det: float = 0.60,
    bg_frac: float = 0.10,
) -> dict[str, float]:
    v0 = rA["v0"]
    T_obs = N_turnovers / v0
    exA = ((1.0 - eta_det) / eta_det) * rA["J_shot_20"] + (bg_frac * v0) / (eta_det**2)
    exB = ((1.0 - eta_det) / eta_det) * rB["J_shot_20"] + (bg_frac * v0) / (eta_det**2)

    sig1 = np.sqrt(2.0 * (rA["Sw_20"] + exA + rB["Sw_20"] + exB) / T_obs)
    sig2 = np.sqrt(2.0 * (rA["S2w_20"] + exA + rB["S2w_20"] + exB) / T_obs)

    # Quadrature Im[chi_1] SNR AND full complex vector |chi_1| SNR:
    snr1_quad = np.abs(rA["chi1_S"].imag - rB["chi1_S"].imag) * eps_S / sig1
    snr1_vec = np.abs(rA["chi1_S"] - rB["chi1_S"]) * eps_S / sig1
    snr2_vec = np.abs(rA["chi2_S"] - rB["chi2_S"]) * (eps_S**2) / sig2

    i1 = int(np.argmax(snr1_quad))
    i1v = int(np.argmax(snr1_vec))
    i2 = int(np.argmax(snr2_vec))
    return {
        "max_snr_1w_quad": float(snr1_quad[i1]),
        "idx_1w_quad": i1,
        "max_snr_1w_vec": float(snr1_vec[i1v]),
        "max_snr_2w": float(snr2_vec[i2]),
        "idx_2w": i2,
    }


def main() -> int:
    t0 = time.perf_counter()
    _ = bounded_get

    # ==================================================================
    # Block 1: 55-Digit Baselines, Precision Parity & Periodic GTUR
    # ==================================================================
    with stage_timeout(60, label="stage2_mpmath_baselines_and_parity"):
        # Kou et al. (2005) 17/25 = 0.68
        p_kou = make_2state_cycle_mp("2.0", "2.0", "1.5", "45.0", "1.0")
        r_kou_f64 = spectra_2state_f64(to_f64(p_kou), 1.0, np.array([1.0]))
        # Exact 55d check via static formula
        lam_kou = p_kou["k10"] + p_kou["km1"] + p_kou["k2"] + p_kou["km2_P"]
        pES_kou = (p_kou["k10"] + p_kou["km2_P"]) / lam_kou
        v_kou = p_kou["k2"] * pES_kou - p_kou["km2_P"] * (1 - pES_kou)
        W_kou = mp.matrix(
            [[-(p_kou["k10"] + p_kou["km2_P"]), p_kou["km1"] + p_kou["k2"]], [mp.mpf(1), mp.mpf(1)]]
        )
        J1_kou = mp.matrix([[0, p_kou["k2"]], [-p_kou["km2_P"], 0]])
        pi_kou = mp.matrix([1 - pES_kou, pES_kou])
        rhs_kou = -(J1_kou * pi_kou - v_kou * pi_kou)
        rhs_kou[1] = mp.mpf(0)
        u_kou = mp.lu_solve(W_kou, rhs_kou)
        FDC_kou = ((p_kou["k2"] * pES_kou + p_kou["km2_P"] * (1 - pES_kou)) + 2 * ((J1_kou * u_kou)[0] + (J1_kou * u_kou)[1])) / v_kou
        kou_err = float(abs(FDC_kou - mp.mpf(17) / mp.mpf(25)))
        assert kou_err < 1e-18

        # Erlang 3-step 1/3 bound
        p_erl = {k: mp.mpf("3.0") if not k.startswith("km") else mp.mpf("1e-18") for k in ("k10", "km1", "k2", "km2", "k3", "km3")}
        fl_erl = floquet_3state_mp(p_erl, "1.0", "0.0", "1.0", n_steps=12)
        erlang_err = float(abs(fl_erl["F_Floquet"] - mp.mpf(1) / mp.mpf(3)))
        assert erlang_err < 1e-17

        # Barato--Seifert equilibrium TUR limit Q_TUR(A -> 0) -> 1
        cand_rev_mp = make_3state_cycle_mp("5.0", "10.0", "10.0", "1.0", "1.0", "6.0", "1.0")
        cand_down_mp = make_3state_cycle_mp("5.0", "10.0", "1.0", "1.0", "1.0", "6.0", "1.0")
        ctrl_cat_mp = make_3state_cycle_mp("5.0", "1.05", "0.5", "1.0", "1.0", "6.0", "1.0")
        ctrl_2st_mp = make_2state_cycle_mp("5.0", "1.0", "1.0", "6.0", "1.0")

        s_eq_near = mp.exp(mp.mpf("-6.0") + mp.mpf("1e-7"))
        fl_eq = floquet_3state_mp(cand_rev_mp, str(s_eq_near), "0.0", "1.0", n_steps=12)
        q_tur_eq = float((fl_eq["D_Floquet"] * fl_eq["sigma_bar"]) / (fl_eq["J_bar"] ** 2))
        tur_eq_err = abs(q_tur_eq - 1.0)
        assert tur_eq_err < 1e-13

        # 1-param symmetric barrier no-pump vs 2-param Berry pump at detailed balance
        p_eq_1 = {k: mp.mpf("1.0") for k in ("k10", "km1", "k2", "km2", "k3", "km3")}
        pump_1p = floquet_3state_mp(p_eq_1, "1.0", "0.30", "0.5", n_steps=24, protocol="symmetric_barrier_no_pump")
        pump_2p = floquet_3state_mp(p_eq_1, "1.0", "0.30", "0.5", n_steps=24, protocol="berry_2param_eq")
        assert abs(pump_1p["J_bar"]) < 1e-53 and abs(pump_2p["J_bar"]) > 1e-3

        # Precision parity: float64 vs 55d mpmath AND GL12 step-halving (n_steps = 24 vs 48) on BOTH single & dual channel!
        dual_choke_mp = make_cleland_3state_mp("1.0", "1.0", "0.20", "1.0", "10.0", "1.0", "0.50")
        fl_mp_24 = floquet_3state_mp(dual_choke_mp, "1.0", "0.20", "3.0", "0.20", mp.pi / 2, n_steps=24, compute_gtur=True)
        fl_mp_48 = floquet_3state_mp(dual_choke_mp, "1.0", "0.20", "3.0", "0.20", mp.pi / 2, n_steps=48, compute_gtur=True)
        fl_f64_24 = floquet_3state_f64(to_f64(dual_choke_mp), 1.0, 0.20, 3.0, 0.20, math.pi / 2.0, n_steps=24)

        gl12_step_halving_diff = float(
            max(
                abs(fl_mp_24["J_bar"] - fl_mp_48["J_bar"]),
                abs(fl_mp_24["F_Floquet"] - fl_mp_48["F_Floquet"]),
                abs(fl_mp_24["Q_GTUR"] - fl_mp_48["Q_GTUR"]),
            )
        )
        f64_vs_mp55_diff = float(
            max(
                abs(fl_f64_24["J_bar"] - float(fl_mp_24["J_bar"])),
                abs(fl_f64_24["F_Floquet"] - float(fl_mp_24["F_Floquet"])),
                abs(fl_f64_24["C1"] - complex(fl_mp_24["C1"])),
                abs(fl_f64_24["C2"] - complex(fl_mp_24["C2"])),
            )
        )
        assert gl12_step_halving_diff < 1e-19 and f64_vs_mp55_diff < 1e-13

        # Koyuk--Seifert periodic GTUR sweep across BOTH single-channel and dual-channel protocols
        w_gtur_grid = [0.5, 1.5, 4.0, 10.0, 25.0, 60.0, 200.0]
        min_q_gtur_single = 1e9
        min_q_gtur_dual = 1e9
        max_prob_norm_mp = 0.0
        max_floquet_eig_mp = 0.0
        floquet_fano_shifts: list[float] = []
        stat_down_f64 = spectra_3state_all_channels_f64(to_f64(cand_down_mp), 1.0, np.array([1.0]))["F_DC"]
        stat_rev_f64 = spectra_3state_all_channels_f64(to_f64(cand_rev_mp), 1.0, np.array([1.0]))["F_DC"]

        for wv in w_gtur_grid:
            rs_rev = floquet_3state_mp(cand_rev_mp, "1.0", "0.20", wv, n_steps=20, compute_gtur=True)
            rs_down = floquet_3state_mp(cand_down_mp, "1.0", "0.20", wv, n_steps=20, compute_gtur=True)
            rd_choke = floquet_3state_mp(dual_choke_mp, "1.0", "0.20", wv, "0.20", mp.pi / 2, n_steps=20, compute_gtur=True)
            min_q_gtur_single = min(min_q_gtur_single, float(rs_rev["Q_GTUR"]), float(rs_down["Q_GTUR"]))
            min_q_gtur_dual = min(min_q_gtur_dual, float(rd_choke["Q_GTUR"]))
            max_prob_norm_mp = max(
                max_prob_norm_mp,
                float(rs_rev["prob_norm_res"]),
                float(rs_down["prob_norm_res"]),
                float(rd_choke["prob_norm_res"]),
            )
            max_floquet_eig_mp = max(
                max_floquet_eig_mp,
                float(rs_rev["floquet_eig_res"]),
                float(rs_down["floquet_eig_res"]),
                float(rd_choke["floquet_eig_res"]),
            )
            floquet_fano_shifts.extend(
                [abs(float(rs_rev["F_Floquet"]) - stat_rev_f64), abs(float(rs_down["F_Floquet"]) - stat_down_f64)]
            )
        assert min_q_gtur_single >= 1.0 and min_q_gtur_dual >= 1.0

    # ==================================================================
    # Block 2: 262,144-Trajectory Extrande Gillespie KMC Cross-Checks
    # ==================================================================
    with stage_timeout(60, label="stage2_extrande_kmc_262k_single_and_dual"):
        cand_down_f64 = to_f64(cand_down_mp)
        dual_choke_f64 = to_f64(dual_choke_mp)

        # (a) Single-channel [S](t) at gentle eps_S = 0.20, omega = 2.5 (262,144 trajectories, 72 periods)
        mp_sc_gentle = floquet_3state_mp(cand_down_mp, "1.0", "0.20", "2.5", n_steps=36)
        kmc_sc_gentle = vectorized_extrande_kmc_dual(
            cand_down_f64, S0=1.0, eps_S=0.20, omega=2.5, eps_P=0.0, n_traj=262144, n_periods=72, seed=20260701
        )
        # (b) Single-channel [S](t) nonlinear 2*omega check at eps_S = 0.60, omega = 1.2 (262,144 trajectories, 48 periods)
        mp_sc_strong = floquet_3state_mp(cand_down_mp, "1.0", "0.60", "1.2", n_steps=36)
        kmc_sc_strong = vectorized_extrande_kmc_dual(
            cand_down_f64, S0=1.0, eps_S=0.60, omega=1.2, eps_P=0.0, n_traj=262144, n_periods=48, seed=20260702
        )
        # (c) Dual-channel [S](t) + [P](t) quadrature at eps_S = 0.20, eps_P = 0.20, phi = +pi/2, omega = 3.0 (262,144 trajectories, 72 periods)
        mp_dc_gentle = fl_mp_48
        kmc_dc_gentle = vectorized_extrande_kmc_dual(
            dual_choke_f64,
            S0=1.0,
            eps_S=0.20,
            omega=3.0,
            eps_P=0.20,
            phi_P=math.pi / 2.0,
            n_traj=262144,
            n_periods=72,
            seed=20260703,
        )

        rel_sc_J = abs(kmc_sc_gentle["J_bar"] - float(mp_sc_gentle["J_bar"])) / float(mp_sc_gentle["J_bar"])
        rel_sc_F = abs(kmc_sc_gentle["F_Floquet"] - float(mp_sc_gentle["F_Floquet"])) / float(mp_sc_gentle["F_Floquet"])
        rel_sc_ImC1 = abs(kmc_sc_gentle["C1"].imag - float(mp_sc_gentle["C1"].imag)) / abs(float(mp_sc_gentle["C1"].imag))
        rel_sc_C2 = abs(abs(kmc_sc_strong["C2"]) - float(abs(mp_sc_strong["C2"]))) / float(abs(mp_sc_strong["C2"]))
        rel_sc_strong_F = abs(kmc_sc_strong["F_Floquet"] - float(mp_sc_strong["F_Floquet"])) / float(
            mp_sc_strong["F_Floquet"]
        )

        rel_dc_J = abs(kmc_dc_gentle["J_bar"] - float(mp_dc_gentle["J_bar"])) / float(mp_dc_gentle["J_bar"])
        rel_dc_F = abs(kmc_dc_gentle["F_Floquet"] - float(mp_dc_gentle["F_Floquet"])) / float(mp_dc_gentle["F_Floquet"])
        rel_dc_C1 = abs(kmc_dc_gentle["C1"] - complex(mp_dc_gentle["C1"])) / abs(complex(mp_dc_gentle["C1"]))

        max_kmc_rel_err = max(
            rel_sc_J, rel_sc_F, rel_sc_ImC1, rel_sc_C2, rel_sc_strong_F, rel_dc_J, rel_dc_F, rel_dc_C1
        )
        assert max_kmc_rel_err < 0.015

    # ==================================================================
    # Block 3: Dimensionless Phase Diagram, Dual-Channel Thresholds & Real Enzymes
    # ==================================================================
    with stage_timeout(60, label="stage2_phase_diagrams_and_dhfr"):
        w_dense = np.geomspace(0.05, 300.0, 200)
        k10_scan_2st = np.geomspace(1.06, 50.0, 140)
        sp_2st_cache = []
        for k10p in k10_scan_2st:
            p2 = make_2state_cycle_f64(float(k10p), 1.0, 1.0, 6.0, 1.0)
            if p2 is not None:
                sp_2st_cache.append((float(k10p), spectra_2state_f64(p2, 1.0, w_dense)))

        def minimax_vs_2st(sp3: dict[str, Any], N_tot: float, eta_det: float, bg_frac: float) -> dict[str, float]:
            best_q = 1e9
            best_v = 1e9
            best_rec: dict[str, float] = {}
            for k10p, sp2 in sp_2st_cache:
                snr = two_sample_snr_single_channel(sp3, sp2, 0.20, N_tot, eta_det, bg_frac)
                best_v = min(best_v, snr["max_snr_1w_vec"])
                if snr["max_snr_1w_quad"] < best_q:
                    best_q = snr["max_snr_1w_quad"]
                    best_rec = {
                        "best_k10_2st": k10p,
                        "max_snr_1w_quad": snr["max_snr_1w_quad"],
                        "max_snr_1w_vec": snr["max_snr_1w_vec"],
                        "max_snr_2w": snr["max_snr_2w"],
                        "abs_F_DC_diff": abs(sp3["F_DC"] - sp2["F_DC"]),
                    }
            best_rec["minimax_snr_1w_vec"] = best_v
            return best_rec

        # 18-point single-channel grid across Lambda in {5, 10, 25}, k10 in {2, 5, 15}, K_chem in {1, 10}
        single_channel_grid: list[dict[str, Any]] = []
        max_snr2_real_1e5 = 0.0
        max_snr2_ideal_1e5 = 0.0
        max_snr1_unpinned_quad_1e5 = 0.0
        max_snr1_unpinned_vec_1e5 = 0.0
        max_snr1_pinned_fast10_1e5 = 0.0

        for rho in [5.0, 10.0, 25.0]:
            for k10_v in [2.0, 5.0, 15.0]:
                p2_pin = make_2state_cycle_f64(k10_v, 1.0, 1.0, 6.0, 1.0)
                assert p2_pin is not None
                sp2_pin = spectra_2state_f64(p2_pin, 1.0, w_dense)
                for K_ch, mode_lbl in [(1.0, "reversible_Kchem1"), (10.0, "downhill_Kchem10")]:
                    p3 = make_3state_cycle_f64(k10_v, rho, rho / K_ch, 1.0, 1.0, 6.0, 1.0)
                    assert p3 is not None
                    sp3 = spectra_3state_all_channels_f64(p3, 1.0, w_dense)
                    s_pin_real = two_sample_snr_single_channel(sp3, sp2_pin, 0.20, 1e5, 0.60, 0.10)
                    s_pin_ideal = two_sample_snr_single_channel(sp3, sp2_pin, 0.20, 1e5, 1.00, 0.00)
                    mm_unk = minimax_vs_2st(sp3, 1e5, 0.60, 0.10)

                    max_snr2_real_1e5 = max(max_snr2_real_1e5, s_pin_real["max_snr_2w"])
                    max_snr2_ideal_1e5 = max(max_snr2_ideal_1e5, s_pin_ideal["max_snr_2w"])
                    max_snr1_unpinned_quad_1e5 = max(max_snr1_unpinned_quad_1e5, mm_unk["max_snr_1w_quad"])
                    max_snr1_unpinned_vec_1e5 = max(max_snr1_unpinned_vec_1e5, mm_unk["minimax_snr_1w_vec"])
                    if rho >= 10.0:
                        max_snr1_pinned_fast10_1e5 = max(max_snr1_pinned_fast10_1e5, s_pin_real["max_snr_1w_quad"])

                    single_channel_grid.append(
                        {
                            "Lambda": rho,
                            "k10": k10_v,
                            "mode": mode_lbl,
                            "eigs": [float(sp3["eigs"][0]), float(sp3["eigs"][1])],
                            "F_DC": float(sp3["F_DC"]),
                            "unpinned_SNR1_quad_1e5": mm_unk["max_snr_1w_quad"],
                            "unpinned_SNR1_vec_1e5": mm_unk["minimax_snr_1w_vec"],
                            "unpinned_SNR2_1e5": mm_unk["max_snr_2w"],
                            "unpinned_F_DC_diff": mm_unk["abs_F_DC_diff"],
                            "pinned_SNR1_quad_1e5": s_pin_real["max_snr_1w_quad"],
                            "pinned_SNR2_real_1e5": s_pin_real["max_snr_2w"],
                            "pinned_SNR2_ideal_1e5": s_pin_ideal["max_snr_2w"],
                        }
                    )

        # Dual-channel Cleland manifold sweep across [P]_0 / K_P and N_turnovers in [10^3, 10^8]
        # Candidate: downhill choke (Lambda = 10, km2 = 1.0, k3 = 1.222) at Cleland (kcat_f=1, KM=1, kcat_r=0.20, KP=1)
        # Controls: ALL Cleland-identical catalysis-limited controls (k3_ctrl >= 5.0, unpinned k10_ctrl via km2_ctrl > kcat_r)
        eta_det, bg_frac = 0.60, 0.10

        def cleland_minimax_dual_snr(P_over_KP: float, N_tot: float = 1e5) -> dict[str, float]:
            p_cd = make_cleland_3state_f64(1.0, 1.0, 0.20, 1.0, 10.0, 1.0, P_over_KP)
            assert p_cd is not None
            rd = spectra_3state_all_channels_f64(p_cd, 1.0, w_dense)
            T_obs = N_tot / rd["v0"]

            min_S_only = 1e9
            min_P_net20 = 1e9
            min_P_fwd20 = 1e9
            min_dual_net20 = 1e9
            min_P_chem12 = 1e9
            min_S_chem12 = 1e9
            min_berry = 1e9

            for pc in get_dimensionless_cleland_controls(P_over_KP):
                rc = spectra_3state_all_channels_f64(pc, 1.0, w_dense)

                ex_d20 = ((1.0 - eta_det) / eta_det) * rd["J_shot_20"] + (bg_frac * rd["v0"]) / (eta_det**2)
                ex_c20 = ((1.0 - eta_det) / eta_det) * rc["J_shot_20"] + (bg_frac * rc["v0"]) / (eta_det**2)
                sig20 = np.sqrt(2.0 * (rd["Sw_20"] + ex_d20 + rc["Sw_20"] + ex_c20) / T_obs)

                dS20 = rd["chi1_S"] - rc["chi1_S"]
                dP20 = rd["chi_P_net20"] - rc["chi_P_net20"]
                sS = float(np.max(np.abs(dS20) * 0.20 / sig20))
                sP = float(np.max(np.abs(dP20) * 0.20 / sig20))
                # Single simultaneous quadrature run (N_turnovers = N_tot total budget, phi = +-pi/2):
                s_dual_1run = float(
                    np.max(np.maximum(np.abs(dS20 + 1j * dP20), np.abs(dS20 - 1j * dP20)) * 0.20 / sig20)
                )
                min_S_only = min(min_S_only, sS)
                min_P_net20 = min(min_P_net20, sP)
                min_dual_net20 = min(min_dual_net20, s_dual_1run)

                ex_df = ((1.0 - eta_det) / eta_det) * rd["J_shot_fwd"] + (bg_frac * rd["v0"]) / (eta_det**2)
                ex_cf = ((1.0 - eta_det) / eta_det) * rc["J_shot_fwd"] + (bg_frac * rc["v0"]) / (eta_det**2)
                sigf = np.sqrt(2.0 * (rd["Sw_fwd"] + ex_df + rc["Sw_fwd"] + ex_cf) / T_obs)
                min_P_fwd20 = min(min_P_fwd20, float(np.max(np.abs(rd["chi_P_fwd20"] - rc["chi_P_fwd20"]) * 0.20 / sigf)))

                ex_d12 = ((1.0 - eta_det) / eta_det) * rd["J_shot_12"] + (bg_frac * rd["v0"]) / (eta_det**2)
                ex_c12 = ((1.0 - eta_det) / eta_det) * rc["J_shot_12"] + (bg_frac * rc["v0"]) / (eta_det**2)
                sig12 = np.sqrt(2.0 * (rd["Sw_12"] + ex_d12 + rc["Sw_12"] + ex_c12) / T_obs)
                min_P_chem12 = min(
                    min_P_chem12, float(np.max(np.abs(rd["chi_P_chem12"] - rc["chi_P_chem12"]) * 0.20 / sig12))
                )
                min_S_chem12 = min(
                    min_S_chem12, float(np.max(np.abs(rd["chi_S_chem12"] - rc["chi_S_chem12"]) * 0.20 / sig12))
                )

                sig_dc = math.sqrt(4.0 * (rd["Sw_20"][0] + ex_d20 + rc["Sw_20"][0] + ex_c20) / T_obs)
                min_berry = min(min_berry, float(np.max(np.abs(2.0 * 0.04 * (rd["B_pump"] - rc["B_pump"])) / sig_dc)))

            return {
                "P0_over_KP": P_over_KP,
                "v0": float(rd["v0"]),
                "minimax_SNR_S_only": min_S_only,
                "minimax_SNR_P_net20": min_P_net20,
                "minimax_SNR_dual_net20": min_dual_net20,
                "minimax_SNR_P_fwd20_FRET": min_P_fwd20,
                "minimax_SNR_P_chem12": min_P_chem12,
                "minimax_SNR_S_chem12": min_S_chem12,
                "minimax_SNR_Berry_DC": min_berry,
            }

        p_ratio_grid = [0.01, 0.02, 0.05, 0.10, 0.15, 0.25, 0.50, 1.00, 2.00]
        dual_cleland_sweep = [cleland_minimax_dual_snr(pr_v, 1e5) for pr_v in p_ratio_grid]

        # Exact root-finding for minimum [P]_0 / K_P clearing SNR = 5.0 at N = 10^5:
        thresh_P_net20 = float(
            scipy.optimize.brentq(lambda x: cleland_minimax_dual_snr(x, 1e5)["minimax_SNR_dual_net20"] - 5.0, 0.05, 0.20, xtol=1e-4)
        )
        thresh_P_fwd20 = float(
            scipy.optimize.brentq(lambda x: cleland_minimax_dual_snr(x, 1e5)["minimax_SNR_P_fwd20_FRET"] - 5.0, 0.05, 0.20, xtol=1e-4)
        )

        # N_turnovers scaling ladder in [10^3, 10^8] at [P]_0 / K_P = 0.25 (dual) vs [P]_0 = 0 (single-channel primary benchmark)
        sp_cand_down_s0 = spectra_3state_all_channels_f64(cand_down_f64, 1.0, w_dense)
        sp_ctrl_cat_s0 = spectra_3state_all_channels_f64(to_f64(ctrl_cat_mp), 1.0, w_dense)
        snr2_1e5_prim = two_sample_snr_single_channel(sp_cand_down_s0, sp_ctrl_cat_s0, 0.20, 1e5, 0.60, 0.10)["max_snr_2w"]
        snr1_unk_1e5_prim = minimax_vs_2st(sp_cand_down_s0, 1e5, 0.60, 0.10)["max_snr_1w_quad"]
        dual_0p25_1e5 = cleland_minimax_dual_snr(0.25, 1e5)

        n_turnover_ladder = []
        for n_exp in [1e3, 1e4, 1e5, 1e6, 1e7, 1e8]:
            scale = math.sqrt(n_exp / 1e5)
            n_turnover_ladder.append(
                {
                    "N_turnovers": n_exp,
                    "single_S_unpinned_SNR1": snr1_unk_1e5_prim * scale,
                    "single_S_pinned_SNR2": snr2_1e5_prim * scale,
                    "dual_SP_P0p25_net20_SNR": dual_0p25_1e5["minimax_SNR_dual_net20"] * scale,
                    "dual_SP_P0p25_FRET_SNR": dual_0p25_1e5["minimax_SNR_P_fwd20_FRET"] * scale,
                    "dual_Berry_DC_P0p25_SNR": dual_0p25_1e5["minimax_SNR_Berry_DC"] * scale,
                }
            )

        min_N_single_2w_snr5_primary = 1e5 * ((5.0 / snr2_1e5_prim) ** 2)
        min_N_single_2w_snr5_grid18 = 1e5 * ((5.0 / max_snr2_real_1e5) ** 2)
        min_N_single_1w_unpinned_snr5 = 1e5 * ((5.0 / max_snr1_unpinned_quad_1e5) ** 2)
        min_N_dual_P0p25_net20_snr5 = 1e5 * ((5.0 / dual_0p25_1e5["minimax_SNR_dual_net20"]) ** 2)
        min_N_dual_P0p25_fret_snr5 = 1e5 * ((5.0 / dual_0p25_1e5["minimax_SNR_P_fwd20_FRET"]) ** 2)

        # Uncharacterized 1D fixed-[P]_0 slice (static K_P NOT measured; only 1D v_ss([S]) at fixed [P]_0 is matched):
        # Root-find critical thermodynamic affinity A_{0,crit} where [P](t) back-admittance crosses SNR = 5.0
        # against ALL steady-state-identical 3-state catalysis-limited twins (k_3 >= 5.0, unpinned k_10 and k_{-2}).
        def unpinned_1d_slice_P_snr(A0_val: float) -> float:
            p_cand = make_3state_cycle_f64(5.0, 10.0, 1.0, 1.0, 1.0, A0_val, 1.0)
            assert p_cand is not None
            rd_1d = spectra_3state_all_channels_f64(p_cand, 1.0, w_dense)
            T_1d = 1e5 / rd_1d["v0"]
            min_p20 = 1e9
            for k10c in np.geomspace(1.06, 25.0, 22):
                for k2c in np.linspace(1.02, 1.24, 8):
                    for km2c in np.geomspace(0.05, 15.0, 14):
                        pc_1d = make_3state_cycle_f64(float(k10c), float(k2c), float(km2c), 1.0, 1.0, A0_val, 1.0)
                        if pc_1d is None or pc_1d["k3"] < 5.0:
                            continue
                        rc_1d = spectra_3state_all_channels_f64(pc_1d, 1.0, w_dense)
                        ex_d = ((1.0 - eta_det) / eta_det) * rd_1d["J_shot_20"] + (bg_frac * rd_1d["v0"]) / (eta_det**2)
                        ex_c = ((1.0 - eta_det) / eta_det) * rc_1d["J_shot_20"] + (bg_frac * rc_1d["v0"]) / (eta_det**2)
                        sig20 = np.sqrt(2.0 * (rd_1d["Sw_20"] + ex_d + rc_1d["Sw_20"] + ex_c) / T_1d)
                        min_p20 = min(min_p20, float(np.max(np.abs(rd_1d["chi_P_net20"] - rc_1d["chi_P_net20"]) * 0.20 / sig20)))
            return min_p20

        a0_crit_1d_net20 = float(
            scipy.optimize.brentq(lambda a_v: unpinned_1d_slice_P_snr(a_v) - 5.0, 1.8, 3.6, xtol=2e-3)
        )
        seq_over_s0_crit_1d_net20 = math.exp(-a0_crit_1d_net20)

        # Published Experimental Benchmark 1: E. coli DHFR (Fierke, Johnson & Benkovic, Biochemistry 1987; Boehr et al., Science 2006)
        # Check BOTH physiological pH 7.0 (k_hyd = 220 s^-1) AND low-pH limit (k_hyd = 950 s^-1)
        w_dhfr = np.geomspace(0.5, 4000.0, 200)

        def evaluate_dhfr_regime(k_hyd_val: float, label_ph: str) -> dict[str, Any]:
            dhfr_base = get_dhfr_base_params(k_hyd_val)
            kcf = dhfr_base["kcat_f"]
            KM_d = dhfr_base["KM_DHF"]
            kcr = dhfr_base["kcat_r"]
            KP_d = dhfr_base["KP_THF"]
            S0_d = KM_d

            def dhfr_snr_at_thf(thf_uM: float) -> dict[str, float]:
                p_d = dict(dhfr_base)
                p_d["km3"] = dhfr_base["kp_on"] * thf_uM
                rd = spectra_3state_all_channels_f64(p_d, S0_d, w_dhfr)
                T_obs = 1e5 / rd["v0"]
                min_S, min_P20, min_Pfwd, min_P12, min_S12 = 1e9, 1e9, 1e9, 1e9, 1e9
                for pc in get_dhfr_cleland_controls(dhfr_base, thf_uM):
                    rc = spectra_3state_all_channels_f64(pc, S0_d, w_dhfr)
                    ex_d = ((1.0 - eta_det) / eta_det) * rd["J_shot_20"] + (bg_frac * rd["v0"]) / (eta_det**2)
                    ex_c = ((1.0 - eta_det) / eta_det) * rc["J_shot_20"] + (bg_frac * rc["v0"]) / (eta_det**2)
                    sig20 = np.sqrt(2.0 * (rd["Sw_20"] + ex_d + rc["Sw_20"] + ex_c) / T_obs)
                    min_S = min(min_S, float(np.max(np.abs(rd["chi1_S"] - rc["chi1_S"]) * 0.20 / sig20)))
                    min_P20 = min(min_P20, float(np.max(np.abs(rd["chi_P_net20"] - rc["chi_P_net20"]) * 0.20 / sig20)))

                    ex_df = ((1.0 - eta_det) / eta_det) * rd["J_shot_fwd"] + (bg_frac * rd["v0"]) / (eta_det**2)
                    ex_cf = ((1.0 - eta_det) / eta_det) * rc["J_shot_fwd"] + (bg_frac * rc["v0"]) / (eta_det**2)
                    sigf = np.sqrt(2.0 * (rd["Sw_fwd"] + ex_df + rc["Sw_fwd"] + ex_cf) / T_obs)
                    min_Pfwd = min(min_Pfwd, float(np.max(np.abs(rd["chi_P_fwd20"] - rc["chi_P_fwd20"]) * 0.20 / sigf)))

                    ex_d12 = ((1.0 - eta_det) / eta_det) * rd["J_shot_12"] + (bg_frac * rd["v0"]) / (eta_det**2)
                    ex_c12 = ((1.0 - eta_det) / eta_det) * rc["J_shot_12"] + (bg_frac * rc["v0"]) / (eta_det**2)
                    sig12 = np.sqrt(2.0 * (rd["Sw_12"] + ex_d12 + rc["Sw_12"] + ex_c12) / T_obs)
                    min_P12 = min(
                        min_P12, float(np.max(np.abs(rd["chi_P_chem12"] - rc["chi_P_chem12"]) * 0.20 / sig12))
                    )
                    min_S12 = min(
                        min_S12, float(np.max(np.abs(rd["chi_S_chem12"] - rc["chi_S_chem12"]) * 0.20 / sig12))
                    )
                return {
                    "THF_uM": thf_uM,
                    "THF_over_KP": thf_uM / KP_d,
                    "v0_s_inv": float(rd["v0"]),
                    "SNR_S_only": min_S,
                    "SNR_P_net20": min_P20 if thf_uM > 0 else 0.0,
                    "SNR_P_fwd20_FRET": min_Pfwd if thf_uM > 0 else 0.0,
                    "SNR_P_chem12_NADPH": min_P12 if thf_uM > 0 else 0.0,
                    "SNR_S_chem12_NADPH": min_S12,
                }

            thf_sweep = [dhfr_snr_at_thf(tv) for tv in [0.0, 0.2, 0.5, 1.0, 2.0, 5.0]]
            thf_min_net20 = float(
                scipy.optimize.brentq(lambda x: dhfr_snr_at_thf(x)["SNR_P_net20"] - 5.0, 0.02, 0.5, xtol=1e-4)
            )
            thf_min_fret = float(
                scipy.optimize.brentq(lambda x: dhfr_snr_at_thf(x)["SNR_P_fwd20_FRET"] - 5.0, 0.02, 0.5, xtol=1e-4)
            )
            return {
                "regime": label_ph,
                "k_hyd_s_inv": k_hyd_val,
                "k_off_THF_s_inv": 12.5,
                "kcat_f_s_inv": kcf,
                "KM_DHF_uM": KM_d,
                "kcat_r_s_inv": kcr,
                "KP_THF_uM": KP_d,
                "Lambda_choke_ratio": k_hyd_val / kcf,
                "min_THF_uM_for_SNR5_net20": thf_min_net20,
                "min_THF_uM_for_SNR5_FRET": thf_min_fret,
                "thf_sweep": thf_sweep,
            }

        dhfr_ph7 = evaluate_dhfr_regime(220.0, "E_coli_DHFR_pH7_25C")
        dhfr_lowph = evaluate_dhfr_regime(950.0, "E_coli_DHFR_low_pH_protonated")

        # Store representative frequency-response spectra for Figure 2 & Figure 3 plotting
        p_cd_fig = make_cleland_3state_f64(1.0, 1.0, 0.20, 1.0, 10.0, 1.0, 0.25)
        p_cc_fig = make_cleland_3state_f64(1.0, 1.0, 0.20, 1.0, 1.08, 0.35, 0.25)
        assert p_cd_fig is not None and p_cc_fig is not None
        sp_cd_fig = spectra_3state_all_channels_f64(p_cd_fig, 1.0, w_dense)
        sp_cc_fig = spectra_3state_all_channels_f64(p_cc_fig, 1.0, w_dense)

    elapsed = round(time.perf_counter() - t0, 3)
    payload: dict[str, Any] = {
        "stream_id": "ws_07_dyson_schur_floquet_enzyme_nogo",
        "stage": "02_solve",
        "status": "verified",
        "elapsed_seconds": elapsed,
        "baselines_and_invariants": {
            "kou_xie_2005_F_DC_target": 0.68,
            "kou_xie_2005_F_DC_computed": float(FDC_kou),
            "kou_xie_2005_abs_err": kou_err,
            "moffitt_bustamante_erlang3_abs_err": erlang_err,
            "barato_seifert_eq_tur_computed": q_tur_eq,
            "barato_seifert_eq_tur_abs_err": tur_eq_err,
            "sinitsyn_nemenman_1param_eq_flux": float(abs(pump_1p["J_bar"])),
            "sinitsyn_nemenman_2param_berry_flux": float(pump_2p["J_bar"]),
            "min_koyuk_seifert_gtur_single_channel": min_q_gtur_single,
            "min_koyuk_seifert_gtur_dual_channel": min_q_gtur_dual,
            "max_prob_norm_residual_mpmath55": max_prob_norm_mp,
            "max_floquet_fixed_point_residual_mpmath55": max_floquet_eig_mp,
            "gl12_step_halving_24_vs_48_max_diff": gl12_step_halving_diff,
            "float64_vs_mpmath55_max_diff": f64_vs_mp55_diff,
            "max_floquet_fano_periodic_shift_eps0p20": max(floquet_fano_shifts),
        },
        "extrande_kmc_262144_cross_checks": {
            "n_trajectories_per_protocol": 262144,
            "max_relative_discrepancy": max_kmc_rel_err,
            "single_channel_gentle_eps0p20_w2p5": {
                "mpmath_J_bar": float(mp_sc_gentle["J_bar"]),
                "kmc_J_bar": kmc_sc_gentle["J_bar"],
                "rel_err_J_bar": rel_sc_J,
                "mpmath_F_Floquet": float(mp_sc_gentle["F_Floquet"]),
                "kmc_F_Floquet": kmc_sc_gentle["F_Floquet"],
                "rel_err_F_Floquet": rel_sc_F,
                "mpmath_Im_C1": float(mp_sc_gentle["C1"].imag),
                "kmc_Im_C1": float(kmc_sc_gentle["C1"].imag),
                "rel_err_Im_C1": rel_sc_ImC1,
            },
            "single_channel_nonlinear_eps0p60_w1p2": {
                "mpmath_abs_C2": float(abs(mp_sc_strong["C2"])),
                "kmc_abs_C2": float(abs(kmc_sc_strong["C2"])),
                "rel_err_abs_C2": rel_sc_C2,
                "mpmath_F_Floquet": float(mp_sc_strong["F_Floquet"]),
                "kmc_F_Floquet": kmc_sc_strong["F_Floquet"],
                "rel_err_F_Floquet": rel_sc_strong_F,
            },
            "dual_channel_quadrature_eps0p20_w3p0": {
                "mpmath_J_bar": float(mp_dc_gentle["J_bar"]),
                "kmc_J_bar": kmc_dc_gentle["J_bar"],
                "rel_err_J_bar": rel_dc_J,
                "mpmath_F_Floquet": float(mp_dc_gentle["F_Floquet"]),
                "kmc_F_Floquet": kmc_dc_gentle["F_Floquet"],
                "rel_err_F_Floquet": rel_dc_F,
                "mpmath_abs_C1": float(abs(mp_dc_gentle["C1"])),
                "kmc_abs_C1": float(abs(kmc_dc_gentle["C1"])),
                "rel_err_C1_vec": rel_dc_C1,
            },
        },
        "single_channel_nogo_summary": {
            "max_SNR2_real_N1e5": max_snr2_real_1e5,
            "max_SNR2_ideal_N1e5": max_snr2_ideal_1e5,
            "primary_benchmark_SNR2_real_N1e5": snr2_1e5_prim,
            "max_SNR1_unpinned_quad_N1e5": max_snr1_unpinned_quad_1e5,
            "max_SNR1_unpinned_vec_N1e5": max_snr1_unpinned_vec_1e5,
            "max_SNR1_pinned_Lambda_ge_10_N1e5": max_snr1_pinned_fast10_1e5,
            "min_N_turnovers_for_SNR5_on_2w_primary": min_N_single_2w_snr5_primary,
            "min_N_turnovers_for_SNR5_on_2w_grid18": min_N_single_2w_snr5_grid18,
            "min_N_turnovers_for_SNR5_on_1w_unpinned": min_N_single_1w_unpinned_snr5,
            "grid_18_models": single_channel_grid,
        },
        "dual_channel_cleland_escape": {
            "min_P0_over_KP_for_SNR5_net20_N1e5": thresh_P_net20,
            "min_P0_over_KP_for_SNR5_FRET_fwd20_N1e5": thresh_P_fwd20,
            "min_N_turnovers_at_P0p25_net20": min_N_dual_P0p25_net20_snr5,
            "min_N_turnovers_at_P0p25_FRET": min_N_dual_P0p25_fret_snr5,
            "uncharacterized_1d_slice_A0_crit_net20": a0_crit_1d_net20,
            "uncharacterized_1d_slice_Seq_over_S0_crit_net20": seq_over_s0_crit_1d_net20,
            "P0_over_KP_sweep": dual_cleland_sweep,
            "N_turnovers_scaling_ladder": n_turnover_ladder,
            "example_spectra_P0p25": {
                "w_grid": [float(x) for x in w_dense[::4]],
                "choke_Im_chiS": [float(x) for x in sp_cd_fig["chi1_S"].imag[::4]],
                "catlim_Im_chiS": [float(x) for x in sp_cc_fig["chi1_S"].imag[::4]],
                "choke_abs_chiP_net20": [float(x) for x in np.abs(sp_cd_fig["chi_P_net20"])[::4]],
                "catlim_abs_chiP_net20": [float(x) for x in np.abs(sp_cc_fig["chi_P_net20"])[::4]],
                "choke_abs_chiP_fwd20": [float(x) for x in np.abs(sp_cd_fig["chi_P_fwd20"])[::4]],
                "catlim_abs_chiP_fwd20": [float(x) for x in np.abs(sp_cc_fig["chi_P_fwd20"])[::4]],
            },
        },
        "experimental_enzyme_benchmarks": {
            "dhfr_pH7": dhfr_ph7,
            "dhfr_low_pH": dhfr_lowph,
            "beta_galactosidase_english_2006_reference": {
                "kcat_100uM_RGP_s_inv": 730.0,
                "KM_RGP_uM": 390.0,
                "single_molecule_trace_turnover_window": [1000.0, 100000.0],
                "static_conformer_rate_CV_range": [0.20, 0.30],
                "citation": "English et al., Nat. Chem. Biol. 2, 87--94 (2006), doi:10.1038/nchembio759",
            },
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[02_solve] PASS in {elapsed:.3f}s | max_KMC_rel_err={max_kmc_rel_err:.4%} | "
        f"f64_vs_mp55={f64_vs_mp55_diff:.2e} -> {OUT_JSON.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
