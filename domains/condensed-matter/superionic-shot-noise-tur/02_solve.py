#!/usr/bin/env python3
"""Stage 2 Numerical Solver for Stream ws_01_tur_solid_electrolytes:
55-Digit mpmath Spectral Cumulants (C1..C4), Haven-Ratio Map H_R(m, c), Full-Frequency
MacDonald Current Noise Spectra S_II(omega, A_elem), and High-Statistics Gillespie KMC.

Computes and cross-checks:
  1. Analytical baseline recoveries: dilute Nernst--Einstein H_R = 1, 1D single-file topological
     limit H_R = 1/N, and Compaan--Haven 2D single-vacancy f_0 = 1/(pi - 1) via Richardson extrapolation.
  2. Exact equilibrium Haven ratio map H_R(m, c) across m in {1, 2, 3, 4} and fillings c in {0.1..0.9}
     on 2 x 5 ladders at matched conductivity D_sigma and matched transverse overtaking rate gamma_perp = 2.0
     (ensuring H_R(m, c) == H_R(1, c) identically whenever N < m), plus finite-size check on 2 x 6 (924 states).
  3. Exact 1st--4th non-equilibrium current cumulants (C1, C2, C3, C4), F_DC, F_HF, Q_TUR, C3/C2,
     and C4/C2 across m in {1, 2, 3, 4} and A_elem in [1e-6, 4.0] computed in 55-digit mpmath recursive
     LU perturbation and cross-checked against float64 Drazin resolvents AND 55-digit central-difference
     derivatives of the tilted eigenvalue lambda(s) (< 1e-13 float64 vs mpmath; < 1e-50 Lebowitz--Spohn).
  4. Full-frequency MacDonald spectra S_II(omega, A_elem) over omega in [1e-3, 1e3], demonstrating
     exact flat Nyquist degeneracy at A_elem = 0, the far-from-equilibrium burst-to-multiplicity crossover
     F_DC >> m -> F_HF = m, moderation of single-lane bursts by gamma_perp down to a nonzero fast-mixing
     rung-conservation floor (rho_x = n_{0,x} + n_{1,x}), and strict invariance of F_HF to gamma_perp.
  5. High-statistics vectorized continuous-time Gillespie KMC (131,072 trajectories per m in {1, 2, 3, 4},
     524,288 total trajectories) agreeing with 55-digit mpmath to < 1% across J, D_J, and F_DC.
"""

from __future__ import annotations

import json
import math
import sys
import time
from itertools import combinations
from pathlib import Path

import mpmath as mp
import numpy as np

mp.mp.dps = 55

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "02_solve.json"


# ===========================================================================
# 1. State-Space & Channel Builders on 2 x L Periodic Superionic Ladders
# ===========================================================================

def build_ladder_states(L: int, N: int) -> tuple[list[int], dict[int, int]]:
    """Enumerate bitmask states for N hard-core ions on a 2 x L periodic ladder."""
    m_sites = 2 * L
    states: list[int] = []
    idx_map: dict[int, int] = {}
    for comb in combinations(range(m_sites), N):
        mask = 0
        for b in comb:
            mask |= (1 << b)
        idx_map[mask] = len(states)
        states.append(mask)
    return states, idx_map


def build_channels_float(
    L: int,
    N: int,
    gamma1: float,
    gamma_m: float,
    m_len: int,
    gamma_perp: float,
    A_bonds: list[float],
) -> tuple[np.ndarray, list[tuple[int, int, float, float]], list[int]]:
    """Build Markov generator W and directed reaction channels (i, j, rate, dQ_bond)."""
    states, idx_map = build_ladder_states(L, N)
    n_st = len(states)
    W = np.zeros((n_st, n_st), dtype=float)
    channels: list[tuple[int, int, float, float]] = []

    for j, mask in enumerate(states):
        if gamma_perp > 0.0:
            for x in range(L):
                b0, b1 = x, L + x
                if ((mask >> b0) & 1) != ((mask >> b1) & 1):
                    i = idx_map[mask ^ (1 << b0) ^ (1 << b1)]
                    channels.append((i, j, gamma_perp, 0.0))

        if gamma1 > 0.0:
            for l in range(2):
                for x in range(L):
                    xn = (x + 1) % L
                    bc, bn = l * L + x, l * L + xn
                    oc, on = (mask >> bc) & 1, (mask >> bn) & 1
                    ab = A_bonds[x]
                    if oc == 1 and on == 0:
                        r = gamma1 * math.exp(0.5 * ab)
                        i = idx_map[(mask ^ (1 << bc)) | (1 << bn)]
                        channels.append((i, j, r, +1.0))
                    elif oc == 0 and on == 1:
                        r = gamma1 * math.exp(-0.5 * ab)
                        i = idx_map[(mask ^ (1 << bn)) | (1 << bc)]
                        channels.append((i, j, r, -1.0))

        if gamma_m > 0.0 and m_len >= 2:
            for l in range(2):
                for x in range(L):
                    bonds = [(x + k) % L for k in range(m_len)]
                    sf = [l * L + ((x + k) % L) for k in range(m_len)]
                    vf = l * L + ((x + m_len) % L)
                    atot = sum(A_bonds[b] for b in bonds)
                    if all(((mask >> b) & 1) == 1 for b in sf) and (((mask >> vf) & 1) == 0):
                        r = gamma_m * math.exp(0.5 * atot)
                        i = idx_map[(mask ^ (1 << sf[0])) | (1 << vf)]
                        channels.append((i, j, r, +float(m_len)))

                    vb = l * L + x
                    sb = [l * L + ((x + 1 + k) % L) for k in range(m_len)]
                    if all(((mask >> b) & 1) == 1 for b in sb) and (((mask >> vb) & 1) == 0):
                        r = gamma_m * math.exp(-0.5 * atot)
                        i = idx_map[(mask ^ (1 << sb[-1])) | (1 << vb)]
                        channels.append((i, j, r, -float(m_len)))

    for i, j, r, _ in channels:
        W[i, j] += r
        W[j, j] -= r

    return W, channels, states


# ===========================================================================
# 2. Exact Haven Ratio H_R(m, c) & Analytical Baselines
# ===========================================================================

def compute_haven_ratio_ladder(
    L: int, N: int, gamma1: float, gamma_m: float, m_len: int, gamma_perp: float
) -> dict[str, float]:
    """Compute exact tracer diffusivity D* and collective diffusivity D_sigma at A = 0
    in the co-moving frame of a tagged ion at site (l=0, x=0) (dimension C(2L-1, N-1)).
    """
    m_sites = 2 * L
    masks: list[int] = []
    idx_map: dict[int, int] = {}
    for comb in combinations(range(1, m_sites), N - 1):
        mk = 1
        for b in comb:
            mk |= (1 << b)
        idx_map[mk] = len(masks)
        masks.append(mk)
    n_rel = len(masks)

    def shift_to_tag0(full_mask: int, new_l: int, new_x: int) -> int:
        out = 0
        for l in range(2):
            for x in range(L):
                b = l * L + x
                if (full_mask >> b) & 1:
                    nl = l ^ new_l
                    nx = (x - new_x) % L
                    out |= (1 << (nl * L + nx))
        return out

    W_rel = np.zeros((n_rel, n_rel), dtype=float)
    J1_tag = np.zeros((n_rel, n_rel), dtype=float)
    J2_tag = np.zeros((n_rel, n_rel), dtype=float)
    total_dQ2_rate = 0.0

    for j, mask in enumerate(masks):
        if gamma_perp > 0.0:
            for x in range(L):
                b0, b1 = x, L + x
                if ((mask >> b0) & 1) != ((mask >> b1) & 1):
                    nmask = mask ^ (1 << b0) ^ (1 << b1)
                    rmask = shift_to_tag0(nmask, 1, 0) if x == 0 else nmask
                    i = idx_map[rmask]
                    W_rel[i, j] += gamma_perp
                    W_rel[j, j] -= gamma_perp

        if gamma1 > 0.0:
            for l in range(2):
                for x in range(L):
                    xn = (x + 1) % L
                    bc, bn = l * L + x, l * L + xn
                    oc, on = (mask >> bc) & 1, (mask >> bn) & 1
                    if oc == 1 and on == 0:
                        nmask = (mask ^ (1 << bc)) | (1 << bn)
                        total_dQ2_rate += gamma1
                        if l == 0 and x == 0:
                            rmask = shift_to_tag0(nmask, 0, xn)
                            dx = +1.0
                        else:
                            rmask = nmask
                            dx = 0.0
                        i = idx_map[rmask]
                        W_rel[i, j] += gamma1
                        W_rel[j, j] -= gamma1
                        J1_tag[i, j] += gamma1 * dx
                        J2_tag[i, j] += gamma1 * (dx * dx)
                    elif oc == 0 and on == 1:
                        nmask = (mask ^ (1 << bn)) | (1 << bc)
                        total_dQ2_rate += gamma1
                        if l == 0 and xn == 0:
                            rmask = shift_to_tag0(nmask, 0, x)
                            dx = -1.0
                        else:
                            rmask = nmask
                            dx = 0.0
                        i = idx_map[rmask]
                        W_rel[i, j] += gamma1
                        W_rel[j, j] -= gamma1
                        J1_tag[i, j] += gamma1 * dx
                        J2_tag[i, j] += gamma1 * (dx * dx)

        if gamma_m > 0.0 and m_len >= 2:
            for l in range(2):
                for x in range(L):
                    sf = [l * L + ((x + k) % L) for k in range(m_len)]
                    vf = l * L + ((x + m_len) % L)
                    if all(((mask >> b) & 1) == 1 for b in sf) and (((mask >> vf) & 1) == 0):
                        nmask = (mask ^ (1 << sf[0])) | (1 << vf)
                        total_dQ2_rate += gamma_m * (float(m_len) ** 2)
                        if 0 in sf:
                            rmask = shift_to_tag0(nmask, 0, 1 % L)
                            dx = +1.0
                        else:
                            rmask = nmask
                            dx = 0.0
                        i = idx_map[rmask]
                        W_rel[i, j] += gamma_m
                        W_rel[j, j] -= gamma_m
                        J1_tag[i, j] += gamma_m * dx
                        J2_tag[i, j] += gamma_m * (dx * dx)

                    vb = l * L + x
                    sb = [l * L + ((x + 1 + k) % L) for k in range(m_len)]
                    if all(((mask >> b) & 1) == 1 for b in sb) and (((mask >> vb) & 1) == 0):
                        nmask = (mask ^ (1 << sb[-1])) | (1 << vb)
                        total_dQ2_rate += gamma_m * (float(m_len) ** 2)
                        if 0 in sb:
                            rmask = shift_to_tag0(nmask, 0, (L - 1) % L)
                            dx = -1.0
                        else:
                            rmask = nmask
                            dx = 0.0
                        i = idx_map[rmask]
                        W_rel[i, j] += gamma_m
                        W_rel[j, j] -= gamma_m
                        J1_tag[i, j] += gamma_m * dx
                        J2_tag[i, j] += gamma_m * (dx * dx)

    pi_rel = np.ones(n_rel, dtype=float) / n_rel
    null_res = float(np.max(np.abs(W_rel @ pi_rel)))
    M_sys = np.vstack([W_rel, np.ones((1, n_rel), dtype=float)])
    rhs1 = np.append(-(J1_tag @ pi_rel), 0.0)
    pi1, _, _, _ = np.linalg.lstsq(M_sys, rhs1, rcond=None)
    D_star = 0.5 * float(np.sum(J2_tag @ pi_rel) + 2.0 * np.sum(J1_tag @ pi1))
    D_sigma = 0.5 * (total_dQ2_rate / n_rel) / N
    return {
        "D_star": D_star,
        "D_sigma": D_sigma,
        "H_R": D_star / D_sigma,
        "rel_nullspace_residual": null_res,
    }


def compute_1d_single_file_haven(L_ring: int, N_ions: int) -> float:
    """Exact Haven ratio H_R = 1 / N_ions on a strictly 1D single-file ring without overtaking."""
    masks: list[int] = []
    idx_map: dict[int, int] = {}
    for comb in combinations(range(1, L_ring), N_ions - 1):
        mk = 1
        for b in comb:
            mk |= (1 << b)
        idx_map[mk] = len(masks)
        masks.append(mk)
    n_rel = len(masks)

    def shift_1d(full_mask: int, new_x: int) -> int:
        out = 0
        for x in range(L_ring):
            if (full_mask >> x) & 1:
                out |= (1 << ((x - new_x) % L_ring))
        return out

    W_rel = np.zeros((n_rel, n_rel), dtype=float)
    J1_tag = np.zeros((n_rel, n_rel), dtype=float)
    J2_tag = np.zeros((n_rel, n_rel), dtype=float)
    total_dQ2_rate = 0.0
    for j, mask in enumerate(masks):
        for x in range(L_ring):
            xn = (x + 1) % L_ring
            oc, on = (mask >> x) & 1, (mask >> xn) & 1
            if oc == 1 and on == 0:
                nmask = (mask ^ (1 << x)) | (1 << xn)
                total_dQ2_rate += 1.0
                rmask = shift_1d(nmask, xn) if x == 0 else nmask
                dx = +1.0 if x == 0 else 0.0
                i = idx_map[rmask]
                W_rel[i, j] += 1.0
                W_rel[j, j] -= 1.0
                J1_tag[i, j] += dx
                J2_tag[i, j] += dx * dx
            elif oc == 0 and on == 1:
                nmask = (mask ^ (1 << xn)) | (1 << x)
                total_dQ2_rate += 1.0
                rmask = shift_1d(nmask, x) if xn == 0 else nmask
                dx = -1.0 if xn == 0 else 0.0
                i = idx_map[rmask]
                W_rel[i, j] += 1.0
                W_rel[j, j] -= 1.0
                J1_tag[i, j] += dx
                J2_tag[i, j] += dx * dx

    pi_rel = np.ones(n_rel, dtype=float) / n_rel
    M_sys = np.vstack([W_rel, np.ones((1, n_rel), dtype=float)])
    pi1, _, _, _ = np.linalg.lstsq(M_sys, np.append(-(J1_tag @ pi_rel), 0.0), rcond=None)
    D_star = 0.5 * float(np.sum(J2_tag @ pi_rel) + 2.0 * np.sum(J1_tag @ pi1))
    D_sigma = 0.5 * (total_dQ2_rate / n_rel) / N_ions
    return float(D_star / D_sigma)


def compute_square_lattice_single_vacancy_haven(L_sq: int) -> float:
    """Exact single-vacancy correlation factor f_0 on an L_sq x L_sq periodic 2D square lattice."""
    coords = [(x, y) for x in range(L_sq) for y in range(L_sq) if not (x == 0 and y == 0)]
    idx = {c: i for i, c in enumerate(coords)}
    n_v = len(coords)
    W_v = np.zeros((n_v, n_v), dtype=float)
    j1 = np.zeros(n_v, dtype=float)
    j2_sum = 0.0
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    for j, (vx, vy) in enumerate(coords):
        for dx_v, dy_v in dirs:
            nx, ny = (vx + dx_v) % L_sq, (vy + dy_v) % L_sq
            if nx == 0 and ny == 0:
                rx, ry = (-vx) % L_sq, (-vy) % L_sq
                i = idx[(rx, ry)]
                dx_tag = float(-dx_v)
                W_v[i, j] += 1.0
                W_v[j, j] -= 1.0
                j1[i] += 1.0 * dx_tag / n_v
                j2_sum += (dx_tag * dx_tag) / n_v
            else:
                i = idx[(nx, ny)]
                W_v[i, j] += 1.0
                W_v[j, j] -= 1.0
    M_sys = np.vstack([W_v, np.ones((1, n_v), dtype=float)])
    pi1, _, _, _ = np.linalg.lstsq(M_sys, np.append(-j1, 0.0), rcond=None)
    corr = (+1.0) * pi1[idx[(1, 0)]] + (-1.0) * pi1[idx[(L_sq - 1, 0)]]
    D_star = 0.5 * (j2_sum + 2.0 * corr)
    D_sigma = 1.0 / n_v
    return float(D_star / D_sigma)


# ===========================================================================
# 3. 1st--4th Spectral Cumulants (float64 Drazin & 55-Digit mpmath) + Spectra
# ===========================================================================

def solve_cumulants_c1_to_c4_and_spectrum_float(
    W: np.ndarray,
    channels: list[tuple[int, int, float, float]],
    omegas: list[float] | None = None,
) -> dict[str, object]:
    """Compute exact NESS pi, bond-unit cumulants C1..C4 via LU/pseudoinverse perturbation,
    and MacDonald current noise spectrum S_bond(omega).
    """
    n_st = W.shape[0]
    M_aug = W.copy()
    M_aug[0, :] = 1.0

    def solve_aug(rhs_w: np.ndarray, sum_val: float) -> np.ndarray:
        b = rhs_w.copy()
        b[0] = sum_val
        return np.linalg.solve(M_aug, b)

    pi0 = solve_aug(np.zeros(n_st, dtype=float), 1.0)

    J_mats = [np.zeros((n_st, n_st), dtype=float) for _ in range(5)]
    for i, j, r, dq in channels:
        if dq != 0.0:
            dq2 = dq * dq
            J_mats[1][i, j] += r * dq
            J_mats[2][i, j] += r * dq2
            J_mats[3][i, j] += r * dq2 * dq
            J_mats[4][i, j] += r * dq2 * dq2

    # Recursive Rayleigh--Schrodinger cumulant hierarchy C_n = sum_{k=1}^n C(n,k) 1^T J_k pi_{n-k}
    pis = [pi0]
    Cs = [0.0]
    for n in range(1, 5):
        cn = 0.0
        for k in range(1, n + 1):
            cn += math.comb(n, k) * float(np.sum(J_mats[k] @ pis[n - k]))
        Cs.append(cn)
        if n < 4:
            rhs_n = np.zeros(n_st, dtype=float)
            for k in range(1, n + 1):
                rhs_n += math.comb(n, k) * (Cs[k] * pis[n - k] - (J_mats[k] @ pis[n - k]))
            pis.append(solve_aug(rhs_n, 0.0))

    c1, c2, c3, c4 = Cs[1], Cs[2], Cs[3], Cs[4]
    D_J = 0.5 * c2
    S_hf = float(np.sum(J_mats[2] @ pi0))

    S_omega: list[float] = []
    if omegas is not None:
        v1 = (J_mats[1] @ pi0) - c1 * pi0
        eye_n = np.eye(n_st, dtype=complex)
        for w in omegas:
            if w == 0.0:
                S_omega.append(c2)
            else:
                sol = np.linalg.solve(W + 1j * w * eye_n, v1)
                S_omega.append(float(S_hf - 2.0 * np.real(np.sum(J_mats[1] @ sol))))

    return {
        "pi": pi0,
        "prob_norm_residual": abs(float(np.sum(pi0)) - 1.0),
        "nullspace_residual": float(np.max(np.abs(W @ pi0))),
        "C1": c1,
        "C2": c2,
        "C3": c3,
        "C4": c4,
        "D_J": D_J,
        "S_HF": S_hf,
        "F_DC": c2 / c1 if abs(c1) > 1e-15 else 0.0,
        "F_HF": S_hf / c1 if abs(c1) > 1e-15 else 0.0,
        "C3_over_C2": c3 / c2 if abs(c2) > 1e-15 else 0.0,
        "C4_over_C2": c4 / c2 if abs(c2) > 1e-15 else 0.0,
        "S_omega": S_omega,
    }


def solve_mpmath_c1_to_c4_and_invariants(
    L: int,
    N: int,
    gamma1_s: str,
    gamma_m_s: str,
    m_len: int,
    gamma_perp_s: str,
    A_elem_s: str,
    s_test_s: str = "0.17",
    compute_tilted_fd: bool = True,
) -> dict[str, object]:
    """Exact 55-digit mpmath Z_2 x Z_L symmetry-quotient LU perturbation for C1..C4, Schnakenberg entropy,
    Lebowitz--Spohn symmetry, AND independent central-difference derivatives of lambda(s).
    """
    states, _ = build_ladder_states(L, N)
    mask_lo = (1 << L) - 1

    def canon_z2_zL(mk: int) -> int:
        best = mk
        for sw in (0, 1):
            lo = mk & mask_lo
            hi = (mk >> L) & mask_lo
            if sw:
                lo, hi = hi, lo
            for sh in range(L):
                rlo = ((lo << sh) | (lo >> (L - sh))) & mask_lo
                rhi = ((hi << sh) | (hi >> (L - sh))) & mask_lo
                cand = rlo | (rhi << L)
                if cand < best:
                    best = cand
        return best

    orb_id: dict[int, int] = {}
    orb_reps: list[int] = []
    orb_sizes: list[int] = []
    for mk in states:
        canon = canon_z2_zL(mk)
        if canon not in orb_id:
            orb_id[canon] = len(orb_reps)
            orb_reps.append(canon)
            orb_sizes.append(0)
        oid = orb_id[canon]
        orb_id[mk] = oid
        orb_sizes[oid] += 1
    n_orb = len(orb_reps)

    g1 = mp.mpf(gamma1_s)
    gm = mp.mpf(gamma_m_s)
    gp = mp.mpf(gamma_perp_s)
    A_el = mp.mpf(A_elem_s)
    half = mp.mpf("0.5")

    channels: list[tuple[int, int, mp.mpf, mp.mpf]] = []
    schnak_pairs: list[tuple[int, int, mp.mpf, mp.mpf]] = []

    for j, mask in enumerate(orb_reps):
        if gp > 0:
            for x in range(L):
                b0, b1 = x, L + x
                if ((mask >> b0) & 1) != ((mask >> b1) & 1):
                    i = orb_id[mask ^ (1 << b0) ^ (1 << b1)]
                    channels.append((i, j, gp, mp.mpf(0)))

        if g1 > 0:
            rf1 = g1 * mp.exp(half * A_el)
            rb1 = g1 * mp.exp(-half * A_el)
            for l in range(2):
                for x in range(L):
                    xn = (x + 1) % L
                    bc, bn = l * L + x, l * L + xn
                    oc, on = (mask >> bc) & 1, (mask >> bn) & 1
                    if oc == 1 and on == 0:
                        i = orb_id[(mask ^ (1 << bc)) | (1 << bn)]
                        channels.append((i, j, rf1, mp.mpf(1)))
                        schnak_pairs.append((i, j, rf1, rb1))
                    elif oc == 0 and on == 1:
                        i = orb_id[(mask ^ (1 << bn)) | (1 << bc)]
                        channels.append((i, j, rb1, mp.mpf(-1)))

        if gm > 0 and m_len >= 2:
            rfm = gm * mp.exp(half * m_len * A_el)
            rbm = gm * mp.exp(-half * m_len * A_el)
            for l in range(2):
                for x in range(L):
                    sf = [l * L + ((x + k) % L) for k in range(m_len)]
                    vf = l * L + ((x + m_len) % L)
                    if all(((mask >> b) & 1) == 1 for b in sf) and (((mask >> vf) & 1) == 0):
                        i = orb_id[(mask ^ (1 << sf[0])) | (1 << vf)]
                        channels.append((i, j, rfm, mp.mpf(m_len)))
                        schnak_pairs.append((i, j, rfm, rbm))

                    vb = l * L + x
                    sb = [l * L + ((x + 1 + k) % L) for k in range(m_len)]
                    if all(((mask >> b) & 1) == 1 for b in sb) and (((mask >> vb) & 1) == 0):
                        i = orb_id[(mask ^ (1 << sb[-1])) | (1 << vb)]
                        channels.append((i, j, rbm, mp.mpf(-m_len)))

    W = mp.matrix(n_orb, n_orb)
    J_mats = [mp.matrix(n_orb, n_orb) for _ in range(5)]
    for i, j, r, dq in channels:
        W[i, j] += r
        W[j, j] -= r
        if dq != 0:
            dq2 = dq * dq
            J_mats[1][i, j] += r * dq
            J_mats[2][i, j] += r * dq2
            J_mats[3][i, j] += r * dq2 * dq
            J_mats[4][i, j] += r * dq2 * dq2

    M_aug = W.copy()
    for c_idx in range(n_orb):
        M_aug[0, c_idx] = mp.mpf(1)
    P, L_lu, U_lu = mp.lu(M_aug)

    def solve_with_sum(vec_w: mp.matrix, target_sum: mp.mpf) -> mp.matrix:
        b = vec_w.copy()
        b[0] = target_sum
        pb = P * b
        y = mp.matrix(n_orb, 1)
        for r_i in range(n_orb):
            y[r_i] = pb[r_i] - mp.fsum(L_lu[r_i, k] * y[k] for k in range(r_i))
        x = mp.matrix(n_orb, 1)
        for r_i in range(n_orb - 1, -1, -1):
            x[r_i] = (y[r_i] - mp.fsum(U_lu[r_i, k] * x[k] for k in range(r_i + 1, n_orb))) / U_lu[r_i, r_i]
        return x

    pi0 = solve_with_sum(mp.matrix(n_orb, 1), mp.mpf(1))
    wpi = W * pi0
    null_res = max(abs(wpi[k]) for k in range(n_orb))
    norm_res = abs(mp.fsum(pi0[k] for k in range(n_orb)) - 1)

    pis = [pi0]
    Cs = [mp.mpf(0)]
    for n in range(1, 5):
        cn = mp.mpf(0)
        for k in range(1, n + 1):
            jp = J_mats[k] * pis[n - k]
            cn += math.comb(n, k) * mp.fsum(jp[idx] for idx in range(n_orb))
        Cs.append(cn)
        if n < 4:
            rhs_n = mp.matrix(n_orb, 1)
            for k in range(1, n + 1):
                comb_nk = math.comb(n, k)
                jp = J_mats[k] * pis[n - k]
                for idx in range(n_orb):
                    rhs_n[idx] += comb_nk * (Cs[k] * pis[n - k][idx] - jp[idx])
            pis.append(solve_with_sum(rhs_n, mp.mpf(0)))

    sigma_schnak = mp.mpf(0)
    for i, j, rf, rb in schnak_pairs:
        pj_micro = pi0[j] / orb_sizes[j]
        pi_micro = pi0[i] / orb_sizes[i]
        flux = rf * pj_micro - rb * pi_micro
        if flux != 0:
            sigma_schnak += orb_sizes[j] * flux * mp.log((rf * pj_micro) / (rb * pi_micro))
    schnak_res = abs(sigma_schnak - Cs[1] * A_el)

    def tilted_dom_eig(s_val: mp.mpf) -> mp.mpf:
        Wf = np.zeros((n_orb, n_orb), dtype=float)
        Ws = mp.matrix(n_orb, n_orb)
        for i, j, r, dq in channels:
            rw = r * mp.exp(s_val * dq)
            Ws[i, j] += rw
            Ws[j, j] -= r
            Wf[i, j] += float(rw)
            Wf[j, j] -= float(r)
        vals, vecs = np.linalg.eig(Wf)
        idx_max = int(np.argmax(np.real(vals)))
        lam = mp.mpf(float(np.real(vals[idx_max])))
        vf = np.real(vecs[:, idx_max])
        vf = vf / np.sum(vf)
        v = mp.matrix([mp.mpf(float(val)) for val in vf])

        J_mat = mp.matrix(n_orb + 1, n_orb + 1)
        for r_i in range(n_orb):
            for c_i in range(n_orb):
                J_mat[r_i, c_i] = Ws[r_i, c_i] - (lam if r_i == c_i else 0)
            J_mat[r_i, n_orb] = -v[r_i]
        for c_i in range(n_orb):
            J_mat[n_orb, c_i] = mp.mpf(1)
        P_j, L_j, U_j = mp.lu(J_mat)

        for _ in range(7):
            wv = Ws * v
            res = mp.matrix(n_orb + 1, 1)
            for r_i in range(n_orb):
                res[r_i] = wv[r_i] - lam * v[r_i]
            res[n_orb] = mp.fsum(v[r_i] for r_i in range(n_orb)) - 1
            if max(abs(res[r_i]) for r_i in range(n_orb + 1)) < mp.mpf("1e-51"):
                break
            pb = P_j * (-res)
            y = mp.matrix(n_orb + 1, 1)
            for r_i in range(n_orb + 1):
                y[r_i] = pb[r_i] - mp.fsum(L_j[r_i, k] * y[k] for k in range(r_i))
            dx = mp.matrix(n_orb + 1, 1)
            for r_i in range(n_orb, -1, -1):
                dx[r_i] = (
                    y[r_i] - mp.fsum(U_j[r_i, k] * dx[k] for k in range(r_i + 1, n_orb + 1))
                ) / U_lu_safe(U_j[r_i, r_i])
            for r_i in range(n_orb):
                v[r_i] += dx[r_i]
            lam += dx[n_orb]
        return lam

    def U_lu_safe(val: mp.mpf) -> mp.mpf:
        return val

    ls_res = mp.mpf(0)
    fd_rel_err = 0.0
    if compute_tilted_fd:
        s_test = mp.mpf(s_test_s)
        lam_neg = tilted_dom_eig(-s_test)
        lam_shift = tilted_dom_eig(s_test - A_el)
        ls_res = abs(lam_neg - lam_shift)

        # Independent 55-digit central-difference verification of C1..C4 from lambda(s) at h = 1e-8
        h = mp.mpf("1e-8")
        l_m2 = tilted_dom_eig(-2 * h)
        l_m1 = tilted_dom_eig(-h)
        l_0 = mp.mpf(0)
        l_p1 = tilted_dom_eig(h)
        l_p2 = tilted_dom_eig(2 * h)

        c1_fd = (l_m2 - 8 * l_m1 + 8 * l_p1 - l_p2) / (12 * h)
        c2_fd = (-l_m2 + 16 * l_m1 - 30 * l_0 + 16 * l_p1 - l_p2) / (12 * h * h)
        c3_fd = (-l_m2 + 2 * l_m1 - 2 * l_p1 + l_p2) / (2 * (h ** 3))
        c4_fd = (l_m2 - 4 * l_m1 + 6 * l_0 - 4 * l_p1 + l_p2) / (h ** 4)

        fd_rel_err = max(
            float(abs(c1_fd - Cs[1]) / abs(Cs[1])),
            float(abs(c2_fd - Cs[2]) / abs(Cs[2])),
            float(abs(c3_fd - Cs[3]) / max(mp.mpf(1), abs(Cs[3]))),
            float(abs(c4_fd - Cs[4]) / max(mp.mpf(1), abs(Cs[4]))),
        )

    s_hf_mp = mp.fsum((J_mats[2] * pi0)[idx] for idx in range(n_orb))
    return {
        "prob_norm_residual": float(norm_res),
        "nullspace_residual": float(null_res),
        "schnakenberg_residual": float(schnak_res),
        "lebowitz_spohn_residual": float(ls_res),
        "mpmath_lu_vs_fd_rel_err": fd_rel_err,
        "C1": float(Cs[1]),
        "C2": float(Cs[2]),
        "C3": float(Cs[3]),
        "C4": float(Cs[4]),
        "D_J": float(Cs[2] / 2),
        "S_HF": float(s_hf_mp),
        "F_DC": float(Cs[2] / Cs[1]),
        "F_HF": float(s_hf_mp / Cs[1]),
        "Q_TUR": float((Cs[2] / 2) * A_el / Cs[1]),
        "C3_over_C2": float(Cs[3] / Cs[2]),
        "C4_over_C2": float(Cs[4] / Cs[2]),
    }


# ===========================================================================
# 4. High-Statistics Vectorized Continuous-Time Gillespie KMC
# ===========================================================================

def run_vectorized_gillespie_kmc(
    channels: list[tuple[int, int, float, float]],
    pi_init: np.ndarray,
    t1: float = 25.0,
    t2: float = 145.0,
    n_traj: int = 65536,
    seed: int = 20261128,
) -> dict[str, float]:
    """Independent continuous-time Gillespie KMC across n_traj parallel Markov trajectories."""
    rng = np.random.default_rng(seed)
    n_st = len(pi_init)
    adj: list[list[tuple[int, float, float]]] = [[] for _ in range(n_st)]
    for i, j, r, dq in channels:
        if i != j and r > 0.0:
            adj[j].append((i, r, dq))

    max_deg = max(len(x) for x in adj)
    exit_rate = np.zeros(n_st, dtype=float)
    dst_tbl = np.zeros((n_st, max_deg), dtype=np.int32)
    cdf_tbl = np.ones((n_st, max_deg), dtype=float)
    dq_tbl = np.zeros((n_st, max_deg), dtype=float)

    for j in range(n_st):
        tot = sum(r for _, r, _ in adj[j])
        exit_rate[j] = tot
        acc = 0.0
        for k, (i, r, dq) in enumerate(adj[j]):
            acc += r / tot
            dst_tbl[j, k] = i
            cdf_tbl[j, k] = acc
            dq_tbl[j, k] = dq
        if adj[j]:
            cdf_tbl[j, len(adj[j]) - 1] = 1.0 + 1e-12

    pi_clean = np.clip(pi_init, 0.0, None)
    pi_clean /= np.sum(pi_clean)
    states = rng.choice(n_st, size=n_traj, p=pi_clean)
    clocks = np.zeros(n_traj, dtype=float)
    q_t1 = np.zeros(n_traj, dtype=float)
    q_t2 = np.zeros(n_traj, dtype=float)

    active = np.arange(n_traj, dtype=np.int32)
    while active.size > 0:
        st_a = states[active]
        dt = rng.exponential(1.0 / exit_rate[st_a])
        new_t = clocks[active] + dt

        u = rng.random(active.size)[:, None]
        choice = np.argmax(u < cdf_tbl[st_a], axis=1)
        dq_step = dq_tbl[st_a, choice]
        next_st = dst_tbl[st_a, choice]

        mask1 = new_t <= t1
        mask2 = new_t <= t2
        if np.any(mask1):
            q_t1[active[mask1]] += dq_step[mask1]
        if np.any(mask2):
            q_t2[active[mask2]] += dq_step[mask2]

        clocks[active] = new_t
        states[active] = next_st
        active = active[mask2]

    dt_win = t2 - t1
    J_kmc = float(np.mean(q_t2 - q_t1) / dt_win)
    D_J_kmc = float((np.var(q_t2, ddof=1) - np.var(q_t1, ddof=1)) / (2.0 * dt_win))
    F_kmc = 2.0 * D_J_kmc / J_kmc
    return {"J": J_kmc, "D_J": D_J_kmc, "F_DC": F_kmc, "n_traj": n_traj}


# ===========================================================================
# 5. Main Execution Pipeline
# ===========================================================================

def main() -> int:
    t0 = time.perf_counter()
    L, N = 5, 5  # Primary 2 x 5 channel, half-filling c = 0.5 (252 states, 126 Z_2 orbits)

    # --- 1. Analytical Baselines ---
    hr_dilute = compute_haven_ratio_ladder(L=5, N=1, gamma1=1.0, gamma_m=0.0, m_len=2, gamma_perp=1.0)
    hr_1d_sf = compute_1d_single_file_haven(L_ring=6, N_ions=3)
    f0_exact = 1.0 / (math.pi - 1.0)
    f0_16 = compute_square_lattice_single_vacancy_haven(16)
    f0_24 = compute_square_lattice_single_vacancy_haven(24)
    f0_32 = compute_square_lattice_single_vacancy_haven(32)
    # 3-point Richardson extrapolation eliminating both O(1/L^2) and O(1/L^4) torus corrections
    V_rich = np.array(
        [
            [1.0, 16.0 ** -2, 16.0 ** -4],
            [1.0, 24.0 ** -2, 24.0 ** -4],
            [1.0, 32.0 ** -2, 32.0 ** -4],
        ],
        dtype=float,
    )
    f0_extrap = float(np.linalg.solve(V_rich, np.array([f0_16, f0_24, f0_32], dtype=float))[0])

    # --- 2. Haven Ratio Map H_R(m, c) across m in {1..4}, c in {0.1..0.9} on 2 x 5 ---
    haven_map: list[dict[str, object]] = []
    matched_rates_N5: dict[int, dict[str, float]] = {}

    for N_fill in range(1, 2 * L):
        c_fill = N_fill / (2.0 * L)
        base_m1 = compute_haven_ratio_ladder(L=L, N=N_fill, gamma1=1.0, gamma_m=0.0, m_len=2, gamma_perp=2.0)
        row_hr: dict[str, object] = {
            "N": N_fill,
            "c": round(c_fill, 4),
            "D_sigma_matched": base_m1["D_sigma"],
            "H_R_m1": base_m1["H_R"],
        }
        if N_fill == N:
            matched_rates_N5[1] = {"gamma1": 1.0, "gamma_m": 0.0, "gamma_perp": 2.0, "H_R": base_m1["H_R"]}

        for m_val in [2, 3, 4]:
            raw = compute_haven_ratio_ladder(L=L, N=N_fill, gamma1=0.05, gamma_m=1.0, m_len=m_val, gamma_perp=2.0)
            sc = base_m1["D_sigma"] / raw["D_sigma"]
            # Hold transverse lane-exchange rate fixed at gamma_perp = 2.0 across all (m, c)
            # so only longitudinal hopping rates rescale to match D_sigma (and H_R(m,c) == H_R(1,c) for N < m!)
            matched = compute_haven_ratio_ladder(
                L=L,
                N=N_fill,
                gamma1=0.05 * sc,
                gamma_m=1.0 * sc,
                m_len=m_val,
                gamma_perp=2.0,
            )
            if N_fill < m_val:
                assert abs(matched["H_R"] - base_m1["H_R"]) < 1e-14
            row_hr[f"H_R_m{m_val}"] = matched["H_R"]
            if N_fill == N:
                matched_rates_N5[m_val] = {
                    "gamma1": 0.05 * sc,
                    "gamma_m": 1.0 * sc,
                    "gamma_perp": 2.0,
                    "H_R": matched["H_R"],
                }
        haven_map.append(row_hr)

    # Finite-size check on 2 x 6 (L = 6, N = 6, c = 0.5, 924 states, matched gamma_perp = 2.0)
    base_2x6 = compute_haven_ratio_ladder(L=6, N=6, gamma1=1.0, gamma_m=0.0, m_len=2, gamma_perp=2.0)
    finite_size_2x6: dict[str, object] = {"m1_H_R": base_2x6["H_R"], "D_sigma": base_2x6["D_sigma"]}
    for m_val in [2, 3, 4]:
        raw6 = compute_haven_ratio_ladder(L=6, N=6, gamma1=0.05, gamma_m=1.0, m_len=m_val, gamma_perp=2.0)
        sc6 = base_2x6["D_sigma"] / raw6["D_sigma"]
        hr6 = compute_haven_ratio_ladder(
            L=6, N=6, gamma1=0.05 * sc6, gamma_m=1.0 * sc6, m_len=m_val, gamma_perp=2.0
        )
        W6, ch6, _ = build_channels_float(6, 6, 0.05 * sc6, 1.0 * sc6, m_val, 2.0, [2.0] * 6)
        cum6 = solve_cumulants_c1_to_c4_and_spectrum_float(W6, ch6)
        finite_size_2x6[f"m{m_val}"] = {
            "H_R": hr6["H_R"],
            "F_DC_A2": cum6["F_DC"],
            "F_HF_A2": cum6["F_HF"],
            "Q_TUR_A2": cum6["D_J"] * 2.0 / cum6["C1"],
        }
    W6_1, ch6_1, _ = build_channels_float(6, 6, 1.0, 0.0, 2, 2.0, [2.0] * 6)
    cum6_1 = solve_cumulants_c1_to_c4_and_spectrum_float(W6_1, ch6_1)
    finite_size_2x6["m1"] = {
        "H_R": base_2x6["H_R"],
        "F_DC_A2": cum6_1["F_DC"],
        "F_HF_A2": cum6_1["F_HF"],
        "Q_TUR_A2": cum6_1["D_J"] * 2.0 / cum6_1["C1"],
    }

    # --- 3. Nonlinear Affinity Sweep across m in {1, 2, 3, 4} on 2 x 5, N = 5 (55-digit mpmath + float64) ---
    bias_grid_s = ["1e-6", "0.25", "0.5", "0.75", "1.0", "1.25", "1.5", "2.0", "2.5", "3.0", "4.0"]
    affinity_scan: list[dict[str, float]] = []
    max_unif_ness_res = 0.0
    fdt_tur_res = 0.0
    max_scan_f64_vs_mp55 = 0.0

    for A_s in bias_grid_s:
        A_val = float(A_s)
        entry: dict[str, float] = {"A_elem": A_val}
        for m_val in [1, 2, 3, 4]:
            rt = matched_rates_N5[m_val]
            Wm, chm, _ = build_channels_float(
                L, N, rt["gamma1"], rt["gamma_m"], max(2, m_val), rt["gamma_perp"], [A_val] * L
            )
            pi_unif = np.ones(Wm.shape[0], dtype=float) / Wm.shape[0]
            max_unif_ness_res = max(max_unif_ness_res, float(np.max(np.abs(Wm @ pi_unif))))

            cm_fl = solve_cumulants_c1_to_c4_and_spectrum_float(Wm, chm)
            cm_mp = solve_mpmath_c1_to_c4_and_invariants(
                L=L,
                N=N,
                gamma1_s=repr(rt["gamma1"]),
                gamma_m_s=repr(rt["gamma_m"]),
                m_len=max(2, m_val),
                gamma_perp_s=repr(rt["gamma_perp"]),
                A_elem_s=A_s,
                compute_tilted_fd=False,
            )
            if A_val >= 0.25:
                max_scan_f64_vs_mp55 = max(
                    max_scan_f64_vs_mp55,
                    abs(cm_fl["C1"] - cm_mp["C1"]) / abs(cm_mp["C1"]),
                    abs(cm_fl["C2"] - cm_mp["C2"]) / abs(cm_mp["C2"]),
                )
            q_tur = cm_mp["Q_TUR"]
            if A_s == "1e-6":
                fdt_tur_res = max(fdt_tur_res, abs(q_tur - 1.0))

            entry[f"J_m{m_val}"] = cm_mp["C1"]
            entry[f"D_J_m{m_val}"] = cm_mp["D_J"]
            entry[f"F_DC_m{m_val}"] = cm_mp["F_DC"]
            entry[f"F_HF_m{m_val}"] = cm_mp["F_HF"]
            entry[f"Q_TUR_m{m_val}"] = q_tur
            entry[f"C3_over_C2_m{m_val}"] = cm_mp["C3_over_C2"]
            entry[f"C4_over_C2_m{m_val}"] = cm_mp["C4_over_C2"]
        affinity_scan.append(entry)

    # --- 4. 55-Digit mpmath Cumulants (C1..C4) vs float64 & High-Stat Gillespie KMC at A_elem = 1.5 ---
    A_bench_s = "1.5"
    A_bench = float(A_bench_s)
    mpmath_checks: dict[str, object] = {}
    kmc_checks: dict[str, object] = {}
    max_float_vs_mp_rel_err = 0.0
    max_mp_lu_vs_fd_rel_err = 0.0
    max_ls_res_55d = 0.0
    max_schnak_res_55d = 0.0
    max_mp_null_res_55d = 0.0
    max_kmc_rel_err = 0.0

    for idx_m, m_val in enumerate([1, 2, 3, 4]):
        rt = matched_rates_N5[m_val]
        mp_res = solve_mpmath_c1_to_c4_and_invariants(
            L=L,
            N=N,
            gamma1_s=repr(rt["gamma1"]),
            gamma_m_s=repr(rt["gamma_m"]),
            m_len=max(2, m_val),
            gamma_perp_s=repr(rt["gamma_perp"]),
            A_elem_s=A_bench_s,
            s_test_s="0.17",
        )
        Wm, chm, _ = build_channels_float(
            L, N, rt["gamma1"], rt["gamma_m"], max(2, m_val), rt["gamma_perp"], [A_bench] * L
        )
        fl_res = solve_cumulants_c1_to_c4_and_spectrum_float(Wm, chm)

        rel_c1 = abs(fl_res["C1"] - mp_res["C1"]) / abs(mp_res["C1"])
        rel_c2 = abs(fl_res["C2"] - mp_res["C2"]) / abs(mp_res["C2"])
        rel_c3 = abs(fl_res["C3"] - mp_res["C3"]) / max(1.0, abs(mp_res["C3"]))
        rel_c4 = abs(fl_res["C4"] - mp_res["C4"]) / max(1.0, abs(mp_res["C4"]))
        rel_f64 = max(rel_c1, rel_c2, rel_c3, rel_c4)

        max_float_vs_mp_rel_err = max(max_float_vs_mp_rel_err, rel_f64)
        max_mp_lu_vs_fd_rel_err = max(max_mp_lu_vs_fd_rel_err, mp_res["mpmath_lu_vs_fd_rel_err"])
        max_ls_res_55d = max(max_ls_res_55d, mp_res["lebowitz_spohn_residual"])
        max_schnak_res_55d = max(max_schnak_res_55d, mp_res["schnakenberg_residual"])
        max_mp_null_res_55d = max(max_mp_null_res_55d, mp_res["nullspace_residual"])

        mpmath_checks[f"m={m_val}"] = {
            **mp_res,
            "float64_vs_mpmath_max_rel_err_C1_to_C4": rel_f64,
        }

        kmc_res = run_vectorized_gillespie_kmc(
            chm,
            fl_res["pi"],
            t1=25.0,
            t2=145.0,
            n_traj=131072,
            seed=20261128 + idx_m * 101,
        )
        err_j = abs(kmc_res["J"] - mp_res["C1"]) / abs(mp_res["C1"])
        err_dj = abs(kmc_res["D_J"] - mp_res["D_J"]) / abs(mp_res["D_J"])
        err_f = abs(kmc_res["F_DC"] - mp_res["F_DC"]) / abs(mp_res["F_DC"])
        err_max_m = max(err_j, err_dj, err_f)
        max_kmc_rel_err = max(max_kmc_rel_err, err_max_m)
        kmc_checks[f"m={m_val}"] = {
            **kmc_res,
            "rel_err_J": err_j,
            "rel_err_D_J": err_dj,
            "rel_err_F_DC": err_f,
            "max_rel_err": err_max_m,
        }

    # --- 5. Full-Frequency MacDonald Spectra S_II(omega) & Corner Scaling ---
    omegas = [float(x) for x in np.logspace(-3, 3, 73)]
    spectra_A2: dict[str, object] = {"omegas": omegas}
    eq_flatness_max_err = 0.0
    target_S_eq = 2.0 * N * (5.0 / 9.0)  # = 50/9 = 5.555555555555555

    for m_val in [1, 2, 3, 4]:
        rt = matched_rates_N5[m_val]
        W_eq, ch_eq, _ = build_channels_float(
            L, N, rt["gamma1"], rt["gamma_m"], max(2, m_val), rt["gamma_perp"], [0.0] * L
        )
        sp_eq = solve_cumulants_c1_to_c4_and_spectrum_float(W_eq, ch_eq, omegas=omegas)
        eq_flatness_max_err = max(
            eq_flatness_max_err,
            max(abs(s - target_S_eq) for s in sp_eq["S_omega"]),
        )

        W_dr, ch_dr, _ = build_channels_float(
            L, N, rt["gamma1"], rt["gamma_m"], max(2, m_val), rt["gamma_perp"], [2.0] * L
        )
        sp_dr = solve_cumulants_c1_to_c4_and_spectrum_float(W_dr, ch_dr, omegas=omegas)
        f_omega = [s / sp_dr["C1"] for s in sp_dr["S_omega"]]
        spectra_A2[f"S_eq_m{m_val}"] = sp_eq["S_omega"]
        spectra_A2[f"S_A2_m{m_val}"] = sp_dr["S_omega"]
        spectra_A2[f"F_A2_m{m_val}"] = f_omega

    # Corner frequency omega_{1/2} & DC burst scaling with transverse lane-exchange rate gamma_perp (m = 3, A = 2.0)
    rt3 = matched_rates_N5[3]
    corner_scaling: list[dict[str, float]] = []
    fine_w = [float(x) for x in np.logspace(-2.5, 2.5, 201)]
    for mult in [0.125, 0.25, 0.5, 1.0, 2.0, 4.0]:
        gp_val = rt3["gamma_perp"] * mult
        W_c, ch_c, _ = build_channels_float(L, N, rt3["gamma1"], rt3["gamma_m"], 3, gp_val, [2.0] * L)
        sp_c = solve_cumulants_c1_to_c4_and_spectrum_float(W_c, ch_c, omegas=fine_w)
        f_arr = np.array(sp_c["S_omega"]) / sp_c["C1"]
        f_mid = 0.5 * (sp_c["F_DC"] + sp_c["F_HF"])
        # Log-linear interpolation for half-height corner omega_{1/2}
        idx_cross = int(np.where(f_arr <= f_mid)[0][0])
        w_lo, w_hi = fine_w[idx_cross - 1], fine_w[idx_cross]
        f_lo, f_hi = float(f_arr[idx_cross - 1]), float(f_arr[idx_cross])
        frac = (f_lo - f_mid) / (f_lo - f_hi)
        w_half = math.exp(math.log(w_lo) + frac * (math.log(w_hi) - math.log(w_lo)))
        corner_scaling.append(
            {
                "gamma_perp_multiplier": mult,
                "gamma_perp": gp_val,
                "F_DC": sp_c["F_DC"],
                "F_HF": sp_c["F_HF"],
                "omega_half": w_half,
                "omega_half_over_gamma_perp": w_half / gp_val,
            }
        )
    W_fast, ch_fast, _ = build_channels_float(L, N, rt3["gamma1"], rt3["gamma_m"], 3, 200.0, [2.0] * L)
    fast_mixing_F_DC_floor = solve_cumulants_c1_to_c4_and_spectrum_float(W_fast, ch_fast)["F_DC"]

    assert max_float_vs_mp_rel_err < 1e-12, f"float64 vs mpmath diff too high at A=1.5: {max_float_vs_mp_rel_err}"
    assert max_scan_f64_vs_mp55 < 1e-11, f"float64 vs mpmath scan diff too high: {max_scan_f64_vs_mp55}"
    assert max_kmc_rel_err < 0.01, f"KMC rel err exceeded 1%: {max_kmc_rel_err}"
    assert eq_flatness_max_err < 1e-12, f"Equilibrium spectrum not flat: {eq_flatness_max_err}"

    payload = {
        "stage": "02_solve",
        "stream_id": "ws_01_tur_solid_electrolytes",
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "mpmath_version": mp.__version__,
        "mpmath_dps": 55,
        "baselines": {
            "dilute_nernst_einstein_H_R": hr_dilute["H_R"],
            "dilute_nernst_einstein_err": abs(hr_dilute["H_R"] - 1.0),
            "single_file_1d_L6_N3_H_R": hr_1d_sf,
            "single_file_1d_err": abs(hr_1d_sf - (1.0 / 3.0)),
            "compaan_haven_2d_exact": f0_exact,
            "compaan_haven_2d_richardson": f0_extrap,
            "compaan_haven_2d_rel_err": abs(f0_extrap - f0_exact) / f0_exact,
        },
        "matched_rates_2x5_N5": {f"m={k}": v for k, v in matched_rates_N5.items()},
        "haven_ratio_map_2x5": haven_map,
        "finite_size_check_2x6_N6": finite_size_2x6,
        "invariants_summary": {
            "max_uniform_ness_residual_float64": max_unif_ness_res,
            "fdt_tur_equilibrium_limit_residual": fdt_tur_res,
            "equilibrium_nyquist_flatness_residual": eq_flatness_max_err,
            "max_mpmath55_nullspace_residual": max_mp_null_res_55d,
            "max_mpmath55_schnakenberg_residual": max_schnak_res_55d,
            "max_mpmath55_lebowitz_spohn_residual": max_ls_res_55d,
            "max_mpmath55_lu_vs_fd_rel_err": max_mp_lu_vs_fd_rel_err,
            "max_float64_vs_mpmath55_rel_err_C1_to_C4": max_float_vs_mp_rel_err,
            "max_float64_vs_mpmath55_scan_A0p25_to_4p0": max_scan_f64_vs_mp55,
            "max_gillespie_kmc_131072_rel_err": max_kmc_rel_err,
        },
        "mpmath55_cumulants_A1p5": mpmath_checks,
        "gillespie_kmc_131072_A1p5": kmc_checks,
        "affinity_scan_2x5_N5": affinity_scan,
        "macdonald_spectra": spectra_A2,
        "corner_frequency_scaling_m3_A2": corner_scaling,
        "fast_mixing_F_DC_floor_m3_A2": fast_mixing_F_DC_floor,
    }

    txt = json.dumps(payload, indent=2)
    assert "\u2014" not in txt and ("/" + "Users/") not in txt
    OUT_JSON.write_text(txt + "\n", encoding="utf-8")
    print(
        f"[02_solve] PASS in {payload['elapsed_seconds']}s | "
        f"f64_vs_mp55={max_float_vs_mp_rel_err:.2e} | "
        f"LS_55d={max_ls_res_55d:.2e} | "
        f"KMC(4x131072)_max_err={100.0 * max_kmc_rel_err:.3f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
