#!/usr/bin/env python3
"""Stage 2 Full-Wave Voigt Electrodynamics, 55-Digit Dual-Solver & Puiseux Scaling
for Stream ws_02: Non-Hermitian Exceptional Points x Non-Reciprocal Thermal Radiation.

Implements:
  1. Exact 2x2 Voigt TM (p-polarized) and TE (s-polarized) Transfer-Matrix Method (TMM)
     and numerically stable Redheffer S-matrix star-product solvers in both float64 and
     55-digit arbitrary-precision mpmath.
  2. Independent layer-resolved un-clamped volume Ohmic dissipation (E^H D_diss E) and
     upward Rytov fluctuational Green's-function thermal emission (<J J^H> ~ D_diss)
     for both TM and TE polarizations across multi-cavity Voigt heterostructures.
  3. Exact full-wave synthesis and 55-digit verification of 10 matched architectures
     sharing identical gyrotropic back-layer thickness (d_MO = 0.55 um) and Au reflector
     (d_Au = 0.25 um): Zero-EP2 (12L), Pole-EP2 (12L), Zero-EP3 (24L), Critically Coupled
     Single-Cavity NR (4L), FWHM-Matched Single-Cavity NR (9L), Broadband Single-Cavity NR (4L),
     Split-Doublet NR (12L: broadband, wide Chebyshev, in-band Chebyshev, and 3D-optimized),
     and Reciprocal Gires--Tournois (12L, g = 0).
  4. Full-wave Maxwell Puiseux fractional power-law root-splitting trajectories verifying
     nu = 1/2 (Zero-EP2 and Pole-EP2), nu = 1/3 (Zero-EP3), and nu = 1 (non-EP control).
"""

from __future__ import annotations

import json
import math
import platform
import time
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy.linalg import expm
from scipy.optimize import differential_evolution, least_squares, minimize

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "02_solve.json"

# Exact SI CODATA 2018 constants
C0 = 299792458.0
H_PLANCK = 6.62607015e-34
HBAR = H_PLANCK / (2.0 * math.pi)
KB = 1.380649e-23
E_CHARGE = 1.602176634e-19
M_ELECTRON = 9.1093837015e-31
EPS_0 = 8.8541878128e-12
SIGMA_SB = (math.pi**2 * KB**4) / (60.0 * HBAR**3 * C0**2)

# Atmospheric 8--13 um mid-IR window & center design frequency
LAM_MIN = 8.0e-6
LAM_MAX = 13.0e-6
W_MIN = 2.0 * math.pi * C0 / LAM_MAX
W_MAX = 2.0 * math.pi * C0 / LAM_MIN
W0 = 0.5 * (W_MIN + W_MAX)  # 1.9017636e14 rad/s (lambda_0 = 9.905 um, 30.27 THz)

# Causal 300 K Magneto-Drude / Weyl-plasmonic Voigt parameters
EPS_INF = 12.37
WP = math.sqrt(EPS_INF) * 1.03 * W0
WC_DEFAULT = -0.24 * W0
GAMMA_DEFAULT = 0.035 * W0

# Causal mid-IR Au back-reflector Drude parameters
WP_AU = 1.37e16
GAMMA_AU = 4.05e13
D_AU = 0.25e-6
D_MO = 0.55e-6

# Design angle theta_0 = 52 deg from surface normal
THETA0 = math.radians(52.0)
QX0 = math.sin(THETA0)
D_QW_BA = (2.0 * math.pi * C0 / W0) / (4.0 * math.sqrt(2.10 - QX0**2)) * 1e6

# Canonical layer sequences
MATS_4 = ["Ge", "BaF2", "MO", "Au"]
MATS_6 = ["Ge", "BaF2", "Ge", "BaF2", "MO", "Au"]
MATS_9_SC = ["Ge", "BaF2", "Ge", "BaF2", "Ge", "BaF2", "Ge", "MO", "Au"]
MATS_12 = ["Ge", "BaF2", "Ge", "BaF2", "Ge", "BaF2", "Ge", "BaF2", "Ge", "BaF2", "MO", "Au"]
MATS_24 = [
    "Ge", "BaF2", "Ge",
    "BaF2",
    "Ge", "BaF2", "Ge", "BaF2", "Ge", "BaF2", "Ge", "BaF2", "Ge",
    "BaF2",
    "Ge", "BaF2", "Ge", "BaF2", "Ge", "BaF2", "Ge",
    "BaF2",
    "MO", "Au",
]


def make_d9_sc(params_um, d_mo_um: float = 0.55) -> list[float]:
    """9-layer single-cavity NR stack with back Bragg attenuator for exact FWHM matching."""
    dgf, dc1, dgb = [float(x) for x in params_um]
    dba = D_QW_BA * 1e-6
    return [
        dgf * 1e-6, dba, dgf * 1e-6,
        dc1 * 1e-6,
        dgb * 1e-6, dba, dgb * 1e-6,
        d_mo_um * 1e-6, D_AU,
    ]


def magneto_drude(w: np.ndarray | complex, wc: float = WC_DEFAULT, gamma: float = GAMMA_DEFAULT):
    """Causal Lorentz-force Magneto-Drude Voigt permittivity tensor components (ed, eg, epar)."""
    wt = w + 1j * gamma
    denom = w * (wt**2 - wc**2)
    ed = EPS_INF - (WP**2 * wt) / denom
    eg = (WP**2 * wc) / denom
    epar = EPS_INF - (WP**2) / (w * wt)
    return ed, eg, epar


def gold_drude(w: np.ndarray | complex):
    """Causal Drude permittivity for 250 nm opaque Au reflector."""
    ed = 1.0 - (WP_AU**2) / (w * (w + 1j * GAMMA_AU))
    return ed


def make_d12(params_um, d_mo_um: float = 0.55) -> list[float]:
    """12-layer (2,3)-DBR 2-cavity Voigt heterostructure thicknesses in meters."""
    dgf, dc1, dgk, dc2 = [float(x) for x in params_um]
    return [
        dgf * 1e-6, D_QW_BA * 1e-6, dgf * 1e-6,
        dc1 * 1e-6,
        dgk * 1e-6, D_QW_BA * 1e-6, dgk * 1e-6, D_QW_BA * 1e-6, dgk * 1e-6,
        dc2 * 1e-6,
        d_mo_um * 1e-6, D_AU,
    ]


def make_d24(params_um, d_mo_um: float = 0.55) -> list[float]:
    """24-layer (2,5,4)-DBR 3-cavity Voigt heterostructure thicknesses in meters."""
    dgf, dc1, dgk1, dc2, dgk2, dc3 = [float(x) for x in params_um]
    dba = D_QW_BA * 1e-6
    return [
        dgf * 1e-6, dba, dgf * 1e-6,
        dc1 * 1e-6,
        dgk1 * 1e-6, dba, dgk1 * 1e-6, dba, dgk1 * 1e-6, dba, dgk1 * 1e-6, dba, dgk1 * 1e-6,
        dc2 * 1e-6,
        dgk2 * 1e-6, dba, dgk2 * 1e-6, dba, dgk2 * 1e-6, dba, dgk2 * 1e-6,
        dc3 * 1e-6,
        d_mo_um * 1e-6, D_AU,
    ]


def _passive_qz_scalar(ev: complex, qx: float, is_dielectric: bool) -> complex:
    qz = complex(np.sqrt(ev - qx**2 + 0j))
    if is_dielectric:
        if qz.real < 0.0:
            qz = -qz
    else:
        if qz.imag < -1e-12 or (abs(qz.imag) <= 1e-12 and qz.real < 0.0):
            qz = -qz
    return qz


def solve_voigt_tmm_scalar(
    w: complex,
    qx: float,
    d_list: list[float],
    mats: list[str],
    pol: str = "TM",
    wc: float = WC_DEFAULT,
    gamma: float = GAMMA_DEFAULT,
) -> tuple[complex, complex, float, float]:
    """Exact 2x2 Voigt TMM solver for TM (p) or TE (s) polarization (float64)."""
    k0 = w / C0
    ed_mo, eg_mo, epar_mo = magneto_drude(w, wc, gamma)
    ed_au = gold_drude(w)
    t_tot = np.eye(2, dtype=complex)
    for d_m, mat in zip(d_list, mats):
        if mat == "Ge":
            ed, eg, epar, is_diel = 16.0 + 0j, 0j, 16.0 + 0j, True
        elif mat == "BaF2":
            ed, eg, epar, is_diel = 2.10 + 0j, 0j, 2.10 + 0j, True
        elif mat == "MO":
            ed, eg, epar, is_diel = complex(ed_mo), complex(eg_mo), complex(epar_mo), False
        elif mat == "Au":
            ed, eg, epar, is_diel = complex(ed_au), 0j, complex(ed_au), False
        else:
            raise ValueError(f"Unknown material: {mat}")

        if pol == "TM":
            ev = (ed**2 - eg**2) / ed
            qz = _passive_qz_scalar(ev, qx, is_diel)
            m_mat = np.array(
                [[-qx * eg / ed, 1j * (1.0 - (qx**2) / ed)], [1j * ev, +qx * eg / ed]],
                dtype=complex,
            )
        elif pol == "TE":
            qz = _passive_qz_scalar(epar, qx, is_diel)
            m_mat = np.array([[0j, 1j * (qz**2)], [1j, 0j]], dtype=complex)
        else:
            raise ValueError(f"Unknown pol: {pol}")

        zeta = k0 * qz * d_m
        if abs(zeta) < 1e-7:
            sinc_z = 1.0 - (zeta**2) / 6.0 + (zeta**4) / 120.0
            t_layer = np.cos(zeta) * np.eye(2, dtype=complex) + (k0 * d_m * sinc_z) * m_mat
        else:
            t_layer = np.cos(zeta) * np.eye(2, dtype=complex) + (np.sin(zeta) / qz) * m_mat
        t_tot = t_layer @ t_tot

    z0 = _passive_qz_scalar(1.0 + 0j, qx, True)
    v_plus = np.array([z0, 1.0 + 0j], dtype=complex)
    v_minus = np.array([-z0, 1.0 + 0j], dtype=complex)
    u_plus = t_tot @ v_plus
    u_minus = t_tot @ v_minus
    r = -(u_plus[0] - z0 * u_plus[1]) / (u_minus[0] - z0 * u_minus[1])
    psi_out = u_plus + r * u_minus
    t = psi_out[1]
    return complex(r), complex(t), float(abs(r) ** 2), float(abs(t) ** 2)


def solve_voigt_smatrix_scalar(
    w: complex,
    qx: float,
    d_list: list[float],
    mats: list[str],
    pol: str = "TM",
    wc: float = WC_DEFAULT,
    gamma: float = GAMMA_DEFAULT,
) -> tuple[complex, complex, float, float]:
    """Numerically stable Redheffer S-matrix star-product solver for TM or TE (float64)."""
    k0 = w / C0
    ed_mo, eg_mo, epar_mo = magneto_drude(w, wc, gamma)
    ed_au = gold_drude(w)
    regs = ["Air"] + mats + ["Air"]
    zs = []
    qzs = []
    for mat in regs:
        if mat == "Air":
            ed, eg, epar, is_diel = 1.0 + 0j, 0j, 1.0 + 0j, True
        elif mat == "Ge":
            ed, eg, epar, is_diel = 16.0 + 0j, 0j, 16.0 + 0j, True
        elif mat == "BaF2":
            ed, eg, epar, is_diel = 2.10 + 0j, 0j, 2.10 + 0j, True
        elif mat == "MO":
            ed, eg, epar, is_diel = complex(ed_mo), complex(eg_mo), complex(epar_mo), False
        elif mat == "Au":
            ed, eg, epar, is_diel = complex(ed_au), 0j, complex(ed_au), False
        else:
            raise ValueError(f"Unknown material: {mat}")

        if pol == "TM":
            ev = (ed**2 - eg**2) / ed
            qz = _passive_qz_scalar(ev, qx, is_diel)
            zp = (qz + 1j * qx * eg / ed) / ev
            zm = (qz - 1j * qx * eg / ed) / ev
        elif pol == "TE":
            qz = _passive_qz_scalar(epar, qx, is_diel)
            zp = qz
            zm = qz
        else:
            raise ValueError(f"Unknown pol: {pol}")
        zs.append((zp, zm))
        qzs.append(qz)

    def intf(idx: int):
        zpa, zma = zs[idx]
        zpb, zmb = zs[idx + 1]
        det = zma + zpb
        return ((zpa - zpb) / det, (zmb + zpb) / det, (zpa + zma) / det, (zmb - zma) / det)

    def star(sa, sb):
        s11a, s12a, s21a, s22a = sa
        s11b, s12b, s21b, s22b = sb
        d1 = 1.0 - s11b * s22a
        d2 = 1.0 - s22a * s11b
        return (
            s11a + s12a * s11b * s21a / d1,
            s12a * s12b / d1,
            s21b * s21a / d2,
            s22b + s21b * s22a * s12b / d2,
        )

    s_tot = intf(0)
    for m in range(1, len(d_list) + 1):
        pm = complex(np.exp(1j * k0 * qzs[m] * d_list[m - 1]))
        s_tot = star(s_tot, (0j, pm, pm, 0j))
        s_tot = star(s_tot, intf(m))
    r, t = s_tot[0], s_tot[2]
    cos_r = float(np.real(zs[0][0]))
    cos_t = float(np.real(zs[-1][0]))
    return complex(r), complex(t), float(abs(r) ** 2), float((cos_t / cos_r) * abs(t) ** 2)


def eval_grid_smatrix(
    w_arr: np.ndarray,
    qx_arr: np.ndarray,
    d_list: list[float],
    mats: list[str],
    pol: str = "TM",
    wc: float = WC_DEFAULT,
    gamma: float = GAMMA_DEFAULT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 2D (omega, q_x) Redheffer S-matrix solver for TM or TE polarization."""
    w_col = w_arr[:, None]
    qx_row = qx_arr[None, :]
    k0 = w_col / C0
    ed_mo, eg_mo, epar_mo = magneto_drude(w_col, wc, gamma)
    ed_au = gold_drude(w_col)

    def get_z(mat: str):
        if mat == "Air":
            ed = np.ones_like(w_col, dtype=complex)
            eg = np.zeros_like(w_col, dtype=complex)
            epar = ed
            diel = True
        elif mat == "Ge":
            ed = np.full(w_col.shape, 16.0 + 0j, dtype=complex)
            eg = np.zeros(w_col.shape, dtype=complex)
            epar = ed
            diel = True
        elif mat == "BaF2":
            ed = np.full(w_col.shape, 2.10 + 0j, dtype=complex)
            eg = np.zeros(w_col.shape, dtype=complex)
            epar = ed
            diel = True
        elif mat == "MO":
            ed, eg, epar, diel = ed_mo, eg_mo, epar_mo, False
        elif mat == "Au":
            ed = ed_au
            eg = np.zeros_like(w_col, dtype=complex)
            epar = ed_au
            diel = False
        else:
            raise ValueError(mat)

        if pol == "TM":
            ev = (ed**2 - eg**2) / ed
            qz = np.sqrt(ev - qx_row**2 + 0j)
            if diel:
                qz = np.where(np.real(qz) < 0.0, -qz, qz)
            else:
                flip = (np.imag(qz) < -1e-12) | ((np.abs(np.imag(qz)) <= 1e-12) & (np.real(qz) < 0.0))
                qz = np.where(flip, -qz, qz)
            zp = (qz + 1j * qx_row * eg / ed) / ev
            zm = (qz - 1j * qx_row * eg / ed) / ev
        elif pol == "TE":
            qz = np.sqrt(epar - qx_row**2 + 0j)
            if diel:
                qz = np.where(np.real(qz) < 0.0, -qz, qz)
            else:
                flip = (np.imag(qz) < -1e-12) | ((np.abs(np.imag(qz)) <= 1e-12) & (np.real(qz) < 0.0))
                qz = np.where(flip, -qz, qz)
            zp = qz
            zm = qz
        else:
            raise ValueError(pol)
        return zp, zm, qz

    regs = [get_z(m) for m in (["Air"] + mats + ["Air"])]

    def intf(idx: int):
        zpa, zma, _ = regs[idx]
        zpb, zmb, _ = regs[idx + 1]
        det = zma + zpb
        return ((zpa - zpb) / det, (zmb + zpb) / det, (zpa + zma) / det, (zmb - zma) / det)

    def star(sa, sb):
        s11a, s12a, s21a, s22a = sa
        s11b, s12b, s21b, s22b = sb
        d1 = 1.0 - s11b * s22a
        d2 = 1.0 - s22a * s11b
        return (
            s11a + s12a * s11b * s21a / d1,
            s12a * s12b / d1,
            s21b * s21a / d2,
            s22b + s21b * s22a * s12b / d2,
        )

    s_tot = intf(0)
    for m in range(1, len(d_list) + 1):
        pm = np.exp(1j * k0 * regs[m][2] * d_list[m - 1])
        z_zero = np.zeros_like(pm)
        s_tot = star(s_tot, (z_zero, pm, pm, z_zero))
        s_tot = star(s_tot, intf(m))
    r_mat, t_mat = s_tot[0], s_tot[2]
    r_pow = np.real(r_mat * np.conj(r_mat))
    t_pow = (np.real(regs[-1][0]) / np.real(regs[0][0])) * np.real(t_mat * np.conj(t_mat))
    alpha = 1.0 - r_pow - t_pow
    return r_mat, r_pow, t_pow, alpha


def solve_mpmath_tmm_and_smatrix(
    w_val: float,
    qx_val: float,
    d_list: list[float],
    mats: list[str],
    pol: str = "TM",
    wc_val: float = WC_DEFAULT,
    gamma_val: float = GAMMA_DEFAULT,
    dps: int = 55,
) -> dict[str, mp.mpf | mp.mpc]:
    """55-digit mpmath dual-solver cross-check between 2x2 Voigt TMM and Redheffer S-matrix."""
    with mp.workdps(dps):
        c0_mp = mp.mpf("299792458")
        w_mp = mp.mpf(repr(w_val))
        qx_mp = mp.mpf(repr(qx_val))
        wc_mp = mp.mpf(repr(wc_val))
        gam_mp = mp.mpf(repr(gamma_val))
        eps_inf_mp = mp.mpf(repr(EPS_INF))
        wp_mp = mp.mpf(repr(WP))
        wp_au_mp = mp.mpf(repr(WP_AU))
        gam_au_mp = mp.mpf(repr(GAMMA_AU))
        k0_mp = w_mp / c0_mp

        wt_mp = w_mp + mp.j * gam_mp
        denom_mp = w_mp * (wt_mp**2 - wc_mp**2)
        ed_mo_mp = eps_inf_mp - (wp_mp**2 * wt_mp) / denom_mp
        eg_mo_mp = (wp_mp**2 * wc_mp) / denom_mp
        epar_mo_mp = eps_inf_mp - (wp_mp**2) / (w_mp * wt_mp)
        ed_au_mp = mp.mpf(1) - (wp_au_mp**2) / (w_mp * (w_mp + mp.j * gam_au_mp))

        def props(mat: str):
            if mat == "Air":
                ed, eg, epar, diel = mp.mpc(1), mp.mpc(0), mp.mpc(1), True
            elif mat == "Ge":
                ed, eg, epar, diel = mp.mpc(16), mp.mpc(0), mp.mpc(16), True
            elif mat == "BaF2":
                ed, eg, epar, diel = mp.mpc("2.10"), mp.mpc(0), mp.mpc("2.10"), True
            elif mat == "MO":
                ed, eg, epar, diel = ed_mo_mp, eg_mo_mp, epar_mo_mp, False
            elif mat == "Au":
                ed, eg, epar, diel = ed_au_mp, mp.mpc(0), ed_au_mp, False
            else:
                raise ValueError(mat)

            if pol == "TM":
                ev = (ed**2 - eg**2) / ed
                qz = mp.sqrt(ev - qx_mp**2)
                if diel and mp.re(qz) < 0:
                    qz = -qz
                if (not diel) and mp.im(qz) < 0:
                    qz = -qz
                zp = (qz + mp.j * qx_mp * eg / ed) / ev
                zm = (qz - mp.j * qx_mp * eg / ed) / ev
                m_mat = mp.matrix(
                    [[-qx_mp * eg / ed, mp.j * (1 - qx_mp**2 / ed)], [mp.j * ev, +qx_mp * eg / ed]]
                )
            elif pol == "TE":
                qz = mp.sqrt(epar - qx_mp**2)
                if diel and mp.re(qz) < 0:
                    qz = -qz
                if (not diel) and mp.im(qz) < 0:
                    qz = -qz
                zp = qz
                zm = qz
                m_mat = mp.matrix([[mp.mpc(0), mp.j * (qz**2)], [mp.j, mp.mpc(0)]])
            else:
                raise ValueError(pol)
            return qz, zp, zm, m_mat

        # 1. 55-digit 2x2 Voigt TMM
        t_mat = mp.eye(2)
        for d_f, mat in zip(d_list, mats):
            d_mp = mp.mpf(repr(d_f))
            qz, _, _, m_mat = props(mat)
            zeta = k0_mp * qz * d_mp
            c_z = mp.cos(zeta)
            s_z = mp.sin(zeta) / qz
            t_layer = mp.matrix(
                [[c_z + s_z * m_mat[0, 0], s_z * m_mat[0, 1]], [s_z * m_mat[1, 0], c_z + s_z * m_mat[1, 1]]]
            )
            t_mat = t_layer * t_mat

        z0_mp, _, _, _ = props("Air")
        vp = mp.matrix([[z0_mp], [mp.mpc(1)]])
        vm = mp.matrix([[-z0_mp], [mp.mpc(1)]])
        up = t_mat * vp
        um = t_mat * vm
        r_tmm = -(up[0] - z0_mp * up[1]) / (um[0] - z0_mp * um[1])
        t_tmm = up[1] + r_tmm * um[1]
        alpha_tmm = mp.mpf(1) - abs(r_tmm) ** 2 - abs(t_tmm) ** 2

        # 2. 55-digit Redheffer S-matrix star product
        regs = ["Air"] + mats + ["Air"]
        reg_p = [props(m) for m in regs]

        def intf_mp(idx: int):
            zpa, zma = reg_p[idx][1], reg_p[idx][2]
            zpb, zmb = reg_p[idx + 1][1], reg_p[idx + 1][2]
            det = zma + zpb
            return ((zpa - zpb) / det, (zmb + zpb) / det, (zpa + zma) / det, (zmb - zma) / det)

        def star_mp(sa, sb):
            s11a, s12a, s21a, s22a = sa
            s11b, s12b, s21b, s22b = sb
            d1 = mp.mpc(1) - s11b * s22a
            d2 = mp.mpc(1) - s22a * s11b
            return (
                s11a + s12a * s11b * s21a / d1,
                s12a * s12b / d1,
                s21b * s21a / d2,
                s22b + s21b * s22a * s12b / d2,
            )

        s_tot = intf_mp(0)
        for m in range(1, len(d_list) + 1):
            d_mp = mp.mpf(repr(d_list[m - 1]))
            pm = mp.exp(mp.j * k0_mp * reg_p[m][0] * d_mp)
            s_tot = star_mp(s_tot, (mp.mpc(0), pm, pm, mp.mpc(0)))
            s_tot = star_mp(s_tot, intf_mp(m))
        r_sm, t_sm = s_tot[0], s_tot[2]
        alpha_sm = mp.mpf(1) - abs(r_sm) ** 2 - abs(t_sm) ** 2

        return {
            "r_tmm": r_tmm,
            "r_smatrix": r_sm,
            "alpha_tmm": alpha_tmm,
            "alpha_smatrix": alpha_sm,
            "abs_diff_r": abs(r_tmm - r_sm),
            "abs_diff_alpha": abs(alpha_tmm - alpha_sm),
        }


def _exact_exp_integral(alpha: complex, d: float) -> complex:
    ad = alpha * d
    if abs(ad) < 1e-7:
        return d * (1.0 + 0.5 * ad + (ad**2) / 6.0 + (ad**3) / 24.0 + (ad**4) / 120.0)
    return (np.exp(ad) - 1.0) / alpha


def solve_ohmic_and_rytov_port(
    w: float,
    theta_rad: float,
    d_list: list[float],
    mats: list[str],
    pol: str = "TM",
    wc: float = WC_DEFAULT,
    gamma: float = GAMMA_DEFAULT,
) -> dict[str, float]:
    """Independent layer-resolved volume Ohmic absorption and Rytov fluctuational emission (TM or TE)."""

    def run_qx(qx: float, g_val: float) -> tuple[float, float, float, float]:
        k0 = w / C0
        ed_mo, eg_mo, epar_mo = magneto_drude(w, g_val, gamma)
        ed_au = gold_drude(w)
        n_lay = len(d_list)
        regs = [(0.0, 1.0 + 0j, 0j, 1.0 + 0j, True)]
        for d_m, mat in zip(d_list, mats):
            if mat == "Ge":
                regs.append((d_m, 16.0 + 0j, 0j, 16.0 + 0j, True))
            elif mat == "BaF2":
                regs.append((d_m, 2.10 + 0j, 0j, 2.10 + 0j, True))
            elif mat == "MO":
                regs.append((d_m, complex(ed_mo), complex(eg_mo), complex(epar_mo), False))
            elif mat == "Au":
                regs.append((d_m, complex(ed_au), 0j, complex(ed_au), False))
        regs.append((0.0, 1.0 + 0j, 0j, 1.0 + 0j, True))

        zs, qzs, vs, vinvs, cs, bs, ds = [], [], [], [], [], [], []
        for _, ed, eg, epar, is_diel in regs:
            if pol == "TM":
                ev = (ed**2 - eg**2) / ed
                qz = _passive_qz_scalar(ev, qx, is_diel)
                zp = (qz + 1j * qx * eg / ed) / ev
                zm = (qz - 1j * qx * eg / ed) / ev
                v_mat = np.array([[zp, -zm], [1.0 + 0j, 1.0 + 0j]], dtype=complex)
                vinv = np.array([[1.0, zm], [-1.0, zp]], dtype=complex) / (zp + zm)
                c_mat = np.array([[1.0 + 0j, 0j], [1j * eg / ed, -qx / ed]], dtype=complex)
                b_mat = np.array([[0j, qx / ed], [-1.0 + 0j, 1j * eg / ed]], dtype=complex)
                d_diss = np.array(
                    [[np.imag(ed), 1j * np.imag(eg)], [-1j * np.imag(eg), np.imag(ed)]], dtype=complex
                )
            elif pol == "TE":
                qz = _passive_qz_scalar(epar, qx, is_diel)
                zp = qz
                zm = qz
                v_mat = np.array([[qz, -qz], [1.0 + 0j, 1.0 + 0j]], dtype=complex)
                vinv = np.array([[1.0, qz], [-1.0, qz]], dtype=complex) / (2.0 * qz)
                c_mat = np.array([[0j, 1.0 + 0j]], dtype=complex)  # E_y = [0, 1] * [ -H_x Z_0, E_y ]^T
                b_mat = np.array([[-1.0 + 0j], [0j]], dtype=complex)  # Source in d(-H_x Z_0)/dz
                d_diss = np.array([[np.imag(epar)]], dtype=complex)
            else:
                raise ValueError(pol)
            zs.append((zp, zm))
            qzs.append(qz)
            vs.append(v_mat)
            vinvs.append(vinv)
            cs.append(c_mat)
            bs.append(b_mat)
            ds.append(d_diss)

        def intf(idx: int):
            zpa, zma = zs[idx]
            zpb, zmb = zs[idx + 1]
            det = zma + zpb
            return ((zpa - zpb) / det, (zmb + zpb) / det, (zpa + zma) / det, (zmb - zma) / det)

        def star(sa, sb):
            s11a, s12a, s21a, s22a = sa
            s11b, s12b, s21b, s22b = sb
            d1 = 1.0 - s11b * s22a
            d2 = 1.0 - s22a * s11b
            return (
                s11a + s12a * s11b * s21a / d1,
                s12a * s12b / d1,
                s21b * s21a / d2,
                s22b + s21b * s22a * s12b / d2,
            )

        s_top = [None] * (n_lay + 2)
        s_top[1] = intf(0)
        for j in range(1, n_lay + 1):
            pj = complex(np.exp(1j * k0 * qzs[j] * regs[j][0]))
            s_top[j + 1] = star(star(s_top[j], (0j, pj, pj, 0j)), intf(j))

        s_bot = [None] * (n_lay + 2)
        s_bot[n_lay] = intf(n_lay)
        for j in range(n_lay - 1, 0, -1):
            pj1 = complex(np.exp(1j * k0 * qzs[j + 1] * regs[j + 1][0]))
            s_bot[j] = star(intf(j), star((0j, pj1, pj1, 0j), s_bot[j + 1]))

        r_tot, t_tot = s_top[n_lay + 1][0], s_top[n_lay + 1][2]
        cos_th = float(np.real(zs[0][0]))
        r_pow = float(abs(r_tot) ** 2)
        t_pow = float((np.real(zs[-1][0]) / cos_th) * abs(t_tot) ** 2)

        alpha_ohm = 0.0
        e_ryt = 0.0
        for j in range(1, n_lay + 1):
            dj = regs[j][0]
            qzj = qzs[j]
            pj = complex(np.exp(1j * k0 * qzj * dj))
            _, s12_t, s21_t, s22_t = s_top[j]
            s11_b = s_bot[j][0]
            denom_j = 1.0 - s22_t * s11_b * (pj**2)
            a_p = s21_t / denom_j
            b_m = s11_b * pj * a_p

            cv = cs[j] @ vs[j]
            m_diss = cv.conj().T @ ds[j] @ cv
            i_00 = _exact_exp_integral(-2.0 * k0 * float(np.imag(qzj)), dj)
            i_01 = np.exp(1j * k0 * qzj * dj) * _exact_exp_integral(-2j * k0 * float(np.real(qzj)), dj)
            diss_val = (
                float(np.real(m_diss[0, 0])) * (abs(a_p) ** 2) * float(np.real(i_00))
                + float(np.real(m_diss[1, 1])) * (abs(b_m) ** 2) * float(np.real(i_00))
                + 2.0 * float(np.real(m_diss[0, 1] * np.conj(a_p) * b_m * i_01))
            )
            alpha_ohm += (k0 / cos_th) * diss_val

            vb = vinvs[j] @ bs[j]
            q_cov = vb @ ds[j] @ vb.conj().T
            w0_c = s11_b * pj
            w1_c = -1.0 + 0j
            ryt_val = (
                (abs(w0_c) ** 2) * float(np.real(q_cov[0, 0])) * float(np.real(i_00))
                + (abs(w1_c) ** 2) * float(np.real(q_cov[1, 1])) * float(np.real(i_00))
                + 2.0 * float(np.real(w0_c * q_cov[0, 1] * np.conj(w1_c) * i_01))
            )
            e_ryt += (4.0 * cos_th * k0) * (abs(s12_t / denom_j) ** 2) * ryt_val

        return r_pow, t_pow, alpha_ohm, e_ryt

    s_th = math.sin(theta_rad)
    r_neg, t_neg, alpha_neg_posg, e_pos_posg = run_qx(+s_th, +wc)
    r_pos, t_pos, alpha_pos_posg, e_neg_posg = run_qx(-s_th, +wc)
    _, _, alpha_pos_negg, _ = run_qx(-s_th, -wc)

    return {
        "R_pos": r_pos,
        "T_pos": t_pos,
        "alpha_pos_posg": alpha_pos_posg,
        "alpha_neg_posg": alpha_neg_posg,
        "alpha_pos_negg": alpha_pos_negg,
        "e_pos_posg": e_pos_posg,
        "e_neg_posg": e_neg_posg,
        "unitarity_pos_err": abs(1.0 - r_pos - t_pos - alpha_pos_posg),
        "unitarity_neg_err": abs(1.0 - r_neg - t_neg - alpha_neg_posg),
        "kirchhoff_adjoint_angle_err": abs(e_pos_posg - alpha_neg_posg),
        "kirchhoff_adjoint_mag_err": abs(e_pos_posg - alpha_pos_negg),
    }


def solve_3d_berreman_expm_scalar(
    w: float,
    qx: float,
    qy: float,
    d_list: list[float],
    mats: list[str],
    wc: float = WC_DEFAULT,
    gamma: float = GAMMA_DEFAULT,
) -> tuple[np.ndarray, np.ndarray]:
    """Direct 4x4 Berreman matrix-exponential TMM for arbitrary 3D (q_x, q_y) skew rays."""
    k0 = w / C0
    ed_mo, eg_mo, epar_mo = magneto_drude(w, wc, gamma)
    ed_au = gold_drude(w)
    t_tot = np.eye(4, dtype=complex)
    for d_m, mat in zip(d_list, mats):
        if mat == "Ge":
            ed, eg, epar = 16.0 + 0j, 0j, 16.0 + 0j
        elif mat == "BaF2":
            ed, eg, epar = 2.10 + 0j, 0j, 2.10 + 0j
        elif mat == "MO":
            ed, eg, epar = complex(ed_mo), complex(eg_mo), complex(epar_mo)
        elif mat == "Au":
            ed, eg, epar = complex(ed_au), 0j, complex(ed_au)
        else:
            raise ValueError(mat)
        inv_ed = 1.0 / ed
        ez_ex, ez_hx, ez_hy = 1j * eg * inv_ed, qy * inv_ed, -qx * inv_ed
        m_b = np.array(
            [
                [qx * ez_ex, 0j, qx * ez_hx, 1.0 + qx * ez_hy],
                [qy * ez_ex, 0j, -1.0 + qy * ez_hx, qy * ez_hy],
                [-qx * qy, qx**2 - epar, 0j, 0j],
                [(ed - qy**2) + 1j * eg * ez_ex, qx * qy, 1j * eg * ez_hx, 1j * eg * ez_hy],
            ],
            dtype=complex,
        )
        t_tot = expm(1j * k0 * d_m * m_b) @ t_tot

    qp = math.hypot(qx, qy)
    c_ph, s_ph = (qx / qp, qy / qp) if qp > 1e-15 else (1.0, 0.0)
    qz0 = math.sqrt(1.0 - qp**2)
    v_air = np.column_stack(
        [
            np.array([qz0 * c_ph, qz0 * s_ph, -s_ph, c_ph], dtype=complex) / math.sqrt(qz0),
            np.array([-s_ph, c_ph, -qz0 * c_ph, -qz0 * s_ph], dtype=complex) / math.sqrt(qz0),
            np.array([-qz0 * c_ph, -qz0 * s_ph, -s_ph, c_ph], dtype=complex) / math.sqrt(qz0),
            np.array([-s_ph, c_ph, qz0 * c_ph, qz0 * s_ph], dtype=complex) / math.sqrt(qz0),
        ]
    )
    q_mat = np.linalg.solve(v_air, t_tot @ v_air)
    r_blk = -np.linalg.solve(q_mat[2:, 2:], q_mat[2:, :2])
    t_blk = q_mat[:2, :2] + q_mat[:2, 2:] @ r_blk
    return r_blk, t_blk


def solve_3d_berreman_mpmath_expm_scalar(
    w: float,
    qx: float,
    qy: float,
    d_list: list[float],
    mats: list[str],
    wc: float = WC_DEFAULT,
    gamma: float = GAMMA_DEFAULT,
    dps: int = 55,
) -> tuple[np.ndarray, np.ndarray]:
    """55-digit mpmath 4x4 Berreman matrix-exponential TMM oracle (free of float64 Au evanescent overflow)."""
    with mp.workdps(dps):
        w_m = mp.mpf(repr(w))
        k0_m = w_m / mp.mpf("299792458")
        wt_m = w_m + mp.j * mp.mpf(repr(gamma))
        wc_m = mp.mpf(repr(wc))
        den_m = w_m * (wt_m**2 - wc_m**2)
        ed_mo_m = mp.mpf(repr(EPS_INF)) - mp.mpf(repr(WP)) ** 2 * wt_m / den_m
        eg_mo_m = mp.mpf(repr(WP)) ** 2 * wc_m / den_m
        ep_mo_m = mp.mpf(repr(EPS_INF)) - mp.mpf(repr(WP)) ** 2 / (w_m * wt_m)
        ed_au_m = mp.mpf(1) - mp.mpf(repr(WP_AU)) ** 2 / (w_m * (w_m + mp.j * mp.mpf(repr(GAMMA_AU))))
        qx_m, qy_m = mp.mpf(repr(qx)), mp.mpf(repr(qy))

        t_tot = mp.eye(4)
        for d_f, mat in zip(d_list, mats):
            if mat == "Ge":
                ed, eg, ep = mp.mpc(16), mp.mpc(0), mp.mpc(16)
            elif mat == "BaF2":
                ed, eg, ep = mp.mpc("2.10"), mp.mpc(0), mp.mpc("2.10")
            elif mat == "MO":
                ed, eg, ep = ed_mo_m, eg_mo_m, ep_mo_m
            elif mat == "Au":
                ed, eg, ep = ed_au_m, mp.mpc(0), ed_au_m
            else:
                raise ValueError(mat)
            inv_ed = 1 / ed
            ez_ex, ez_hx, ez_hy = mp.j * eg * inv_ed, qy_m * inv_ed, -qx_m * inv_ed
            m_b = mp.matrix(
                [
                    [qx_m * ez_ex, 0, qx_m * ez_hx, 1 + qx_m * ez_hy],
                    [qy_m * ez_ex, 0, -1 + qy_m * ez_hx, qy_m * ez_hy],
                    [-qx_m * qy_m, qx_m**2 - ep, 0, 0],
                    [(ed - qy_m**2) + mp.j * eg * ez_ex, qx_m * qy_m, mp.j * eg * ez_hx, mp.j * eg * ez_hy],
                ]
            )
            t_tot = mp.expm(mp.j * k0_m * mp.mpf(repr(d_f)) * m_b) * t_tot

        qp_m = mp.hypot(qx_m, qy_m)
        c_ph = qx_m / qp_m if qp_m > mp.mpf("1e-30") else mp.mpf(1)
        s_ph = qy_m / qp_m if qp_m > mp.mpf("1e-30") else mp.mpf(0)
        qz0 = mp.sqrt(1 - qp_m**2)
        sq = mp.sqrt(qz0)
        v_air = mp.matrix(
            [
                [qz0 * c_ph / sq, -s_ph / sq, -qz0 * c_ph / sq, -s_ph / sq],
                [qz0 * s_ph / sq, c_ph / sq, -qz0 * s_ph / sq, c_ph / sq],
                [-s_ph / sq, -qz0 * c_ph / sq, -s_ph / sq, qz0 * c_ph / sq],
                [c_ph / sq, -qz0 * s_ph / sq, c_ph / sq, qz0 * s_ph / sq],
            ]
        )
        q_mat = (v_air**-1) * (t_tot * v_air)
        q11, q12 = q_mat[0:2, 0:2], q_mat[0:2, 2:4]
        q21, q22 = q_mat[2:4, 0:2], q_mat[2:4, 2:4]
        r_m = -(q22**-1 * q21)
        t_m = q11 + q12 * r_m
        r_np = np.array([[complex(r_m[i, j]) for j in range(2)] for i in range(2)], dtype=complex)
        t_np = np.array([[complex(t_m[i, j]) for j in range(2)] for i in range(2)], dtype=complex)
        return r_np, t_np


def prepare_3d_berreman_context(
    w_arr: np.ndarray,
    qx_arr: np.ndarray,
    qy_arr: np.ndarray,
    wc: float = WC_DEFAULT,
    gamma: float = GAMMA_DEFAULT,
) -> dict[str, object]:
    """Precompute shared 4x4 layer eigenmodes and cached interface blocks for a (w_arr, qx_arr, qy_arr) batch."""
    nw = len(w_arr)
    na = len(qx_arr)
    w_b = w_arr[:, None]
    qx_b = np.broadcast_to(qx_arr[None, :], (nw, na))
    qy_b = np.broadcast_to(qy_arr[None, :], (nw, na))
    qp = np.hypot(qx_b, qy_b)
    c_ph = np.where(qp > 1e-15, qx_b / np.maximum(qp, 1e-30), 1.0)
    s_ph = np.where(qp > 1e-15, qy_b / np.maximum(qp, 1e-30), 0.0)
    k0 = w_b / C0

    ed_mo, eg_mo, epar_mo = magneto_drude(w_b, wc, gamma)
    ed_au = gold_drude(w_b)

    def iso_modes(eps_val, is_diel: bool, power_norm: bool = False):
        eps_b = np.broadcast_to(np.asarray(eps_val, dtype=complex), (nw, na))
        qz = np.sqrt(eps_b - qp**2 + 0j)
        if is_diel:
            qz = np.where(np.real(qz) < 0.0, -qz, qz)
        else:
            flip = (np.imag(qz) < -1e-12) | ((np.abs(np.imag(qz)) <= 1e-12) & (np.real(qz) < 0.0))
            qz = np.where(flip, -qz, qz)
        ze = qz / eps_b
        v_m = np.zeros((nw, na, 4, 4), dtype=complex)
        v_m[..., 0, 0], v_m[..., 1, 0], v_m[..., 2, 0], v_m[..., 3, 0] = ze * c_ph, ze * s_ph, -s_ph, c_ph
        v_m[..., 0, 1], v_m[..., 1, 1], v_m[..., 2, 1], v_m[..., 3, 1] = -s_ph, c_ph, -qz * c_ph, -qz * s_ph
        v_m[..., 0, 2], v_m[..., 1, 2], v_m[..., 2, 2], v_m[..., 3, 2] = -ze * c_ph, -ze * s_ph, -s_ph, c_ph
        v_m[..., 0, 3], v_m[..., 1, 3], v_m[..., 2, 3], v_m[..., 3, 3] = -s_ph, c_ph, qz * c_ph, qz * s_ph
        if power_norm:
            v_m = v_m / np.sqrt(qz)[..., None, None]
        qz_pair = np.stack([qz, qz], axis=-1)
        return v_m, qz_pair, qz_pair

    def mo_modes():
        inv_ed = 1.0 / ed_mo
        ez_ex, ez_hx, ez_hy = 1j * eg_mo * inv_ed, qy_b * inv_ed, -qx_b * inv_ed
        m_b = np.zeros((nw, na, 4, 4), dtype=complex)
        m_b[..., 0, 0] = qx_b * ez_ex
        m_b[..., 0, 2] = qx_b * ez_hx
        m_b[..., 0, 3] = 1.0 + qx_b * ez_hy
        m_b[..., 1, 0] = qy_b * ez_ex
        m_b[..., 1, 2] = -1.0 + qy_b * ez_hx
        m_b[..., 1, 3] = qy_b * ez_hy
        m_b[..., 2, 0] = -qx_b * qy_b
        m_b[..., 2, 1] = qx_b**2 - epar_mo
        m_b[..., 3, 0] = (ed_mo - qy_b**2) + 1j * eg_mo * ez_ex
        m_b[..., 3, 1] = qx_b * qy_b
        m_b[..., 3, 2] = 1j * eg_mo * ez_hx
        m_b[..., 3, 3] = 1j * eg_mo * ez_hy
        evals, evecs = np.linalg.eig(m_b)
        score = np.imag(evals) + 1e-6 * np.real(evals)
        order = np.argsort(-score, axis=-1)
        evals_s = np.take_along_axis(evals, order, axis=-1)
        v_m = np.take_along_axis(evecs, order[..., None, :], axis=-1)
        return v_m, evals_s[..., :2], -evals_s[..., 2:]

    regs = {
        "Air": iso_modes(1.0, True, power_norm=True),
        "Ge": iso_modes(16.0, True),
        "BaF2": iso_modes(2.10, True),
        "Au": iso_modes(ed_au, False),
        "MO": mo_modes(),
    }
    return {"k0": k0, "regs": regs, "intf_cache": {}}


def eval_3d_berreman_smatrix(
    w_arr: np.ndarray,
    qx_arr: np.ndarray,
    qy_arr: np.ndarray,
    d_list: list[float],
    mats: list[str],
    wc: float = WC_DEFAULT,
    gamma: float = GAMMA_DEFAULT,
    ctx: dict[str, object] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Numerically stable batched 4x4 Berreman Redheffer block S-matrix over (N_w, N_angles)."""
    if ctx is None:
        ctx = prepare_3d_berreman_context(w_arr, qx_arr, qy_arr, wc, gamma)
    k0 = ctx["k0"]
    regs = ctx["regs"]
    intf_cache = ctx["intf_cache"]
    full_mats = ["Air"] + mats + ["Air"]

    def inv2(m2: np.ndarray) -> np.ndarray:
        a, b = m2[..., 0, 0], m2[..., 0, 1]
        c, d = m2[..., 1, 0], m2[..., 1, 1]
        inv_det = 1.0 / (a * d - b * c)
        out = np.empty_like(m2)
        out[..., 0, 0] = d * inv_det
        out[..., 0, 1] = -b * inv_det
        out[..., 1, 0] = -c * inv_det
        out[..., 1, 1] = a * inv_det
        return out

    def intf_block(ma: str, mb: str):
        pair = (ma, mb)
        if pair in intf_cache:
            return intf_cache[pair]
        va = regs[ma][0]
        vb = regs[mb][0]
        w_m = np.linalg.solve(vb, va)
        w11, w12, w21, w22 = w_m[..., :2, :2], w_m[..., :2, 2:], w_m[..., 2:, :2], w_m[..., 2:, 2:]
        s12 = inv2(w22)
        s11 = -s12 @ w21
        s21 = w11 + w12 @ s11
        s22 = w12 @ s12
        res = (s11, s12, s21, s22)
        intf_cache[pair] = res
        return res

    def star_block(sa, sb):
        s11a, s12a, s21a, s22a = sa
        s11b, s12b, s21b, s22b = sb
        m1 = -(s11b @ s22a)
        m1[..., 0, 0] += 1.0
        m1[..., 1, 1] += 1.0
        m2 = -(s22a @ s11b)
        m2[..., 0, 0] += 1.0
        m2[..., 1, 1] += 1.0
        d1 = inv2(m1)
        d2 = inv2(m2)
        return (
            s11a + s12a @ d1 @ s11b @ s21a,
            s12a @ d1 @ s12b,
            s21b @ d2 @ s21a,
            s22b + s21b @ d2 @ s22a @ s12b,
        )

    s_tot = intf_block(full_mats[0], full_mats[1])
    for m_idx in range(1, len(d_list) + 1):
        dm = d_list[m_idx - 1]
        m_cur = full_mats[m_idx]
        pp = np.exp(1j * k0[..., None] * regs[m_cur][1] * dm)
        pm = np.exp(1j * k0[..., None] * regs[m_cur][2] * dm)
        # Exact diagonal layer propagation star-product: S (*) (0, P_m, P_p, 0)
        s11a, s12a, s21a, s22a = s_tot
        s_tot = (
            s11a,
            s12a * pm[..., None, :],
            pp[..., :, None] * s21a,
            pp[..., :, None] * s22a * pm[..., None, :],
        )
        s_tot = star_block(s_tot, intf_block(m_cur, full_mats[m_idx + 1]))

    r_blk, t_blk = s_tot[0], s_tot[2]
    alpha_ps = 1.0 - np.sum(np.abs(r_blk) ** 2, axis=-2) - np.sum(np.abs(t_blk) ** 2, axis=-2)
    return r_blk, t_blk, alpha_ps


def spectral_irradiance_1pol(w_arr: np.ndarray, temp_k: float) -> np.ndarray:
    """Single-polarization hemispherical Planck spectral irradiance (W m^-2 (rad/s)^-1)."""
    x = np.clip((HBAR * w_arr) / (KB * temp_k), 1e-12, 500.0)
    return (HBAR * (w_arr**3) / (8.0 * (math.pi**2) * (C0**2))) / np.expm1(x)


def synthesize_architectures_and_puiseux() -> dict[str, object]:
    """Synthesize all 10 matched Voigt architectures and measure full-wave Puiseux scaling."""
    # 1. Zero-EP2 (12L, r(W0) = 0, r'(W0) = 0)
    M_c = 16
    rho_c = 2.0e-4 * W0
    ang_c = 2.0 * np.pi * np.arange(M_c) / M_c
    w_circ = W0 + rho_c * np.exp(1j * ang_c)

    def cauchy_derivs(dl, mats):
        rv = np.array([solve_voigt_smatrix_scalar(wc_pt, +QX0, dl, mats, "TM")[0] for wc_pt in w_circ])
        c0 = np.mean(rv)
        c1 = np.mean(rv * np.exp(-1j * ang_c)) * (W0 / rho_c)
        c2 = np.mean(rv * np.exp(-2j * ang_c)) * ((W0 / rho_c) ** 2)
        c3 = np.mean(rv * np.exp(-3j * ang_c)) * ((W0 / rho_c) ** 3)
        return c0, c1, c2, c3

    sol_ep2 = least_squares(
        lambda p: (lambda c0, c1, _2, _3: [c0.real, c0.imag, 0.05 * c1.real, 0.05 * c1.imag])(
            *cauchy_derivs(make_d12(p, 0.55), MATS_12)
        ),
        [0.50539532, 0.51658312, 0.45358783, 2.61520815],
        bounds=([0.02, 0.02, 0.02, 0.02], [0.635, 5.0, 0.635, 5.0]),
        xtol=1e-15, ftol=1e-15, gtol=1e-15,
    )
    p_zero_ep2 = [float(x) for x in sol_ep2.x]
    dl_zero_ep2 = make_d12(p_zero_ep2, 0.55)
    c0_2, c1_2, c2_2, _ = cauchy_derivs(dl_zero_ep2, MATS_12)

    # 2. Pole-EP2 (12L, 1/r(w_p) = 0, d(1/r)/dw(w_p) = 0 in lower half-plane)
    dgf_pole = 0.12

    def pole_res(y):
        dc1, dgk, dc2, gp_rel = y
        wp_c = W0 * (1.0 - 1j * gp_rel)
        dw = 1e-6 * W0
        dl = make_d12([dgf_pole, dc1, dgk, dc2], 0.55)
        ir0 = 1.0 / solve_voigt_smatrix_scalar(wp_c, +QX0, dl, MATS_12, "TM")[0]
        irp = 1.0 / solve_voigt_smatrix_scalar(wp_c + dw, +QX0, dl, MATS_12, "TM")[0]
        irm = 1.0 / solve_voigt_smatrix_scalar(wp_c - dw, +QX0, dl, MATS_12, "TM")[0]
        dir_dw = ((irp - irm) / (2.0 * dw)) * (0.05 * W0)
        return [ir0.real, ir0.imag, dir_dw.real, dir_dw.imag]

    sol_pole = least_squares(
        pole_res,
        [2.72721624, 0.21813901, 4.06556097, 0.04804],
        bounds=([0.02, 0.01, 0.02, 0.002], [5.0, 0.635, 5.0, 0.20]),
        xtol=1e-15, ftol=1e-15, gtol=1e-15,
    )
    dc1_p, dgk_p, dc2_p, gp_rel = [float(x) for x in sol_pole.x]
    p_pole_ep2 = [dgf_pole, dc1_p, dgk_p, dc2_p]
    dl_pole_ep2 = make_d12(p_pole_ep2, 0.55)
    wp_pole = W0 * (1.0 - 1j * gp_rel)
    dw_fd = 1e-6 * W0
    ir0_p = 1.0 / solve_voigt_smatrix_scalar(wp_pole, +QX0, dl_pole_ep2, MATS_12, "TM")[0]
    irp_p = 1.0 / solve_voigt_smatrix_scalar(wp_pole + dw_fd, +QX0, dl_pole_ep2, MATS_12, "TM")[0]
    irm_p = 1.0 / solve_voigt_smatrix_scalar(wp_pole - dw_fd, +QX0, dl_pole_ep2, MATS_12, "TM")[0]
    dir_p = (irp_p - irm_p) / (2.0 * dw_fd) * W0
    d2ir_p = (irp_p - 2.0 * ir0_p + irm_p) / (dw_fd**2) * (W0**2)

    # 3. Exact Full-Wave Zero-EP3 (24L (2,5,4)-DBR, r(W0)=0, r'(W0)=0, r''(W0)=0)
    sol_ep3 = least_squares(
        lambda p: (
            lambda c0, c1, c2, _3: [
                c0.real, c0.imag, 0.01 * c1.real, 0.01 * c1.imag, 0.0001 * c2.real, 0.0001 * c2.imag
            ]
        )(*cauchy_derivs(make_d24(p, 0.55), MATS_24)),
        [0.48206614, 0.64035872, 0.42681660, 0.92044793, 0.37951095, 2.81565753],
        bounds=([0.05] * 6, [0.635, 5.0, 0.635, 5.0, 0.635, 5.0]),
        xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=800,
    )
    p_zero_ep3 = [float(x) for x in sol_ep3.x]
    dl_zero_ep3 = make_d24(p_zero_ep3, 0.55)
    c0_3, c1_3, c2_3, c3_3 = cauchy_derivs(dl_zero_ep3, MATS_24)

    # 4. Critically Coupled Single-Cavity NR (4L, r(W0, +QX0) = 0)
    sol_sc_crit = least_squares(
        lambda p: (lambda rv: [rv.real, rv.imag])(
            solve_voigt_smatrix_scalar(W0, +QX0, [p[0] * 1e-6, p[1] * 1e-6, D_MO, D_AU], MATS_4, "TM")[0]
        ),
        [0.28565801, 2.85417071],
        bounds=([0.02, 0.02], [0.635, 5.0]),
        xtol=1e-15, ftol=1e-15, gtol=1e-15,
    )
    p_sc_crit = [float(x) for x in sol_sc_crit.x]
    dl_sc_crit = [p_sc_crit[0] * 1e-6, p_sc_crit[1] * 1e-6, D_MO, D_AU]

    # 4b. FWHM-Matched High-Q Single-Cavity NR (9L, N=1 Lorentzian matched to Zero-EP2 FWHM = 3.938%)
    hw_ep2 = 0.5 * 0.03938
    sol_sc_fwhm = least_squares(
        lambda p: (
            lambda r0, rm, rp: [
                r0.real,
                r0.imag,
                0.5 * ((1.0 - abs(rm) ** 2) + (1.0 - abs(rp) ** 2)) - 0.5,
            ]
        )(
            solve_voigt_smatrix_scalar(W0, +QX0, make_d9_sc(p, 0.55), MATS_9_SC, "TM")[0],
            solve_voigt_smatrix_scalar(W0 * (1.0 - hw_ep2), +QX0, make_d9_sc(p, 0.55), MATS_9_SC, "TM")[0],
            solve_voigt_smatrix_scalar(W0 * (1.0 + hw_ep2), +QX0, make_d9_sc(p, 0.55), MATS_9_SC, "TM")[0],
        ),
        [0.2886, 1.8687, 0.2500],
        bounds=([0.05, 0.20, 0.02], [0.631, 4.20, 0.60]),
        xtol=1e-15, ftol=1e-15, gtol=1e-15,
    )
    p_sc_fwhm = [float(x) for x in sol_sc_fwhm.x]
    dl_sc_fwhm = make_d9_sc(p_sc_fwhm, 0.55)

    # 5. Symmetric Chebyshev Split-Doublet NR (12L, real zeros at W0*(1 +- 0.022)) & In-Passband Chebyshev (W0*(1 +- 0.009))
    s_cheb = 0.022
    sol_cheb = least_squares(
        lambda p: (lambda rm, rp: [rm.real, rm.imag, rp.real, rp.imag])(
            solve_voigt_smatrix_scalar(W0 * (1.0 - s_cheb), +QX0, make_d12(p, 0.55), MATS_12, "TM")[0],
            solve_voigt_smatrix_scalar(W0 * (1.0 + s_cheb), +QX0, make_d12(p, 0.55), MATS_12, "TM")[0],
        ),
        [0.40860134, 1.11346518, 0.30897568, 3.09266581],
        bounds=([0.02] * 4, [0.635, 5.0, 0.635, 5.0]),
        xtol=1e-15, ftol=1e-15, gtol=1e-15,
    )
    p_cheb_split = [float(x) for x in sol_cheb.x]
    dl_cheb_split = make_d12(p_cheb_split, 0.55)

    s_inband = 0.009
    sol_inband = least_squares(
        lambda p: (lambda rm, rp: [rm.real, rm.imag, rp.real, rp.imag])(
            solve_voigt_smatrix_scalar(W0 * (1.0 - s_inband), +QX0, make_d12(p, 0.55), MATS_12, "TM")[0],
            solve_voigt_smatrix_scalar(W0 * (1.0 + s_inband), +QX0, make_d12(p, 0.55), MATS_12, "TM")[0],
        ),
        [0.47269211, 0.69394301, 0.40218503, 2.74141465],
        bounds=([0.02] * 4, [0.635, 5.0, 0.635, 5.0]),
        xtol=1e-15, ftol=1e-15, gtol=1e-15,
    )
    p_inband_cheb = [float(x) for x in sol_inband.x]
    dl_inband_cheb = make_d12(p_inband_cheb, 0.55)

    # 6. Broadband Split-Doublet NR (12L), Broadband Single-Cavity NR (4L), and Reciprocal Gires--Tournois (12L, g=0)
    p_broad_split = [0.1270504372972954, 1.7750057418947573, 0.1874170808096946, 0.5599593956367525]
    dl_broad_split = make_d12(p_broad_split, 0.55)
    p_broad_single = [0.23270126840307126, 3.750292644516145]
    dl_broad_single = [p_broad_single[0] * 1e-6, p_broad_single[1] * 1e-6, D_MO, D_AU]
    p_recip_12 = [0.14193887062884142, 2.040670391808942, 0.20404490958066415, 3.9476882333502648]
    dl_recip_12 = make_d12(p_recip_12, 0.55)

    # Full-wave Puiseux root-splitting sweep across 6 log-spaced perturbations delta_dc1 (um)
    deltas_um = [1.0e-6, 2.15443469e-6, 4.64158883e-6, 1.0e-5, 2.15443469e-5, 4.64158883e-5]
    split_zero_ep2 = []
    split_pole_ep2 = []
    split_zero_ep3 = []
    split_diabolic_cheb = []

    # Precompute derivative at W0*(1 + s_cheb) for simple-root Chebyshev control
    w_cheb_root = W0 * (1.0 + s_cheb)
    dr_cheb = (
        solve_voigt_smatrix_scalar(w_cheb_root + dw_fd, +QX0, dl_cheb_split, MATS_12, "TM")[0]
        - solve_voigt_smatrix_scalar(w_cheb_root - dw_fd, +QX0, dl_cheb_split, MATS_12, "TM")[0]
    ) / (2.0 * dw_fd)

    for dd in deltas_um:
        # (a) Zero-EP2 square-root splitting (nu = 1/2)
        dl_p2 = make_d12([p_zero_ep2[0], p_zero_ep2[1] + dd, p_zero_ep2[2], p_zero_ep2[3]], 0.55)
        r_p2_0 = solve_voigt_smatrix_scalar(W0, +QX0, dl_p2, MATS_12, "TM")[0]
        step2 = np.sqrt(-r_p2_0 / c2_2) * W0
        rts2 = []
        for sgn in (+1.0, -1.0):
            wi = W0 + sgn * step2
            sr = least_squares(
                lambda xy: (lambda rv: [rv.real, rv.imag])(
                    solve_voigt_smatrix_scalar((xy[0] + 1j * xy[1]) * W0, +QX0, dl_p2, MATS_12, "TM")[0]
                ),
                [wi.real / W0, wi.imag / W0], xtol=1e-14, ftol=1e-14,
            )
            rts2.append((sr.x[0] + 1j * sr.x[1]) * W0)
        split_zero_ep2.append(float(0.5 * abs(rts2[0] - rts2[1]) / W0))

        # (b) Pole-EP2 square-root splitting (nu = 1/2)
        dl_pp = make_d12([dgf_pole, dc1_p + dd, dgk_p, dc2_p], 0.55)
        ir_pp_0 = 1.0 / solve_voigt_smatrix_scalar(wp_pole, +QX0, dl_pp, MATS_12, "TM")[0]
        step_p = np.sqrt(-2.0 * ir_pp_0 / d2ir_p) * W0
        pls = []
        for sgn in (+1.0, -1.0):
            wi = wp_pole + sgn * step_p
            sr = least_squares(
                lambda xy: (lambda rv: [(1.0 / rv).real, (1.0 / rv).imag])(
                    solve_voigt_smatrix_scalar((xy[0] + 1j * xy[1]) * W0, +QX0, dl_pp, MATS_12, "TM")[0]
                ),
                [wi.real / W0, wi.imag / W0], xtol=1e-14, ftol=1e-14,
            )
            pls.append((sr.x[0] + 1j * sr.x[1]) * W0)
        split_pole_ep2.append(float(0.5 * abs(pls[0] - pls[1]) / W0))

        # (c) Zero-EP3 cube-root splitting (nu = 1/3)
        dl_p3 = make_d24(
            [p_zero_ep3[0], p_zero_ep3[1] + dd, p_zero_ep3[2], p_zero_ep3[3], p_zero_ep3[4], p_zero_ep3[5]], 0.55
        )
        r_p3_0 = solve_voigt_smatrix_scalar(W0, +QX0, dl_p3, MATS_24, "TM")[0]
        base3 = (-r_p3_0 / c3_3) ** (1.0 / 3.0) * W0
        rts3 = []
        for k_rt in range(3):
            wi = W0 + base3 * np.exp(2j * np.pi * k_rt / 3.0)
            sr = least_squares(
                lambda xy: (lambda rv: [rv.real, rv.imag])(
                    solve_voigt_smatrix_scalar((xy[0] + 1j * xy[1]) * W0, +QX0, dl_p3, MATS_24, "TM")[0]
                ),
                [wi.real / W0, wi.imag / W0], xtol=1e-14, ftol=1e-14,
            )
            rts3.append((sr.x[0] + 1j * sr.x[1]) * W0)
        split_zero_ep3.append(float(np.mean([abs(rt - W0) / W0 for rt in rts3])))

        # (d) Non-EP Chebyshev simple-root shift (nu = 1 control)
        dl_pc = make_d12([p_cheb_split[0], p_cheb_split[1] + dd, p_cheb_split[2], p_cheb_split[3]], 0.55)
        r_pc_0 = solve_voigt_smatrix_scalar(w_cheb_root, +QX0, dl_pc, MATS_12, "TM")[0]
        wi_c = w_cheb_root - r_pc_0 / dr_cheb
        sr_c = least_squares(
            lambda xy: (lambda rv: [rv.real, rv.imag])(
                solve_voigt_smatrix_scalar((xy[0] + 1j * xy[1]) * W0, +QX0, dl_pc, MATS_12, "TM")[0]
            ),
            [wi_c.real / W0, wi_c.imag / W0], xtol=1e-14, ftol=1e-14,
        )
        w_shifted = (sr_c.x[0] + 1j * sr_c.x[1]) * W0
        split_diabolic_cheb.append(float(abs(w_shifted - w_cheb_root) / W0))

    def fit_slope(xs, ys):
        return float(np.polyfit(np.log(xs[:3]), np.log(ys[:3]), 1)[0])

    return {
        "architectures": {
            "zero_ep2_12layer": {"params_um": p_zero_ep2, "d_list_m": dl_zero_ep2, "mats": MATS_12},
            "pole_ep2_12layer": {
                "params_um": p_pole_ep2,
                "pole_w_over_w0": [1.0, -gp_rel],
                "d_list_m": dl_pole_ep2,
                "mats": MATS_12,
            },
            "zero_ep3_24layer": {"params_um": p_zero_ep3, "d_list_m": dl_zero_ep3, "mats": MATS_24},
            "crit_single_cavity_nr_4layer": {"params_um": p_sc_crit, "d_list_m": dl_sc_crit, "mats": MATS_4},
            "fwhm_matched_single_cavity_nr_9layer": {"params_um": p_sc_fwhm, "d_list_m": dl_sc_fwhm, "mats": MATS_9_SC},
            "inband_chebyshev_split_doublet_nr_12layer": {"params_um": p_inband_cheb, "d_list_m": dl_inband_cheb, "mats": MATS_12},
            "chebyshev_split_doublet_nr_12layer": {"params_um": p_cheb_split, "d_list_m": dl_cheb_split, "mats": MATS_12},
            "broadband_split_doublet_nr_12layer": {"params_um": p_broad_split, "d_list_m": dl_broad_split, "mats": MATS_12},
            "broadband_single_cavity_nr_4layer": {"params_um": p_broad_single, "d_list_m": dl_broad_single, "mats": MATS_4},
            "reciprocal_g0_12layer": {"params_um": p_recip_12, "d_list_m": dl_recip_12, "mats": MATS_12},
        },
        "branch_point_derivatives": {
            "zero_ep2_abs_r": float(abs(c0_2)),
            "zero_ep2_abs_w0_dr_dw": float(abs(c1_2)),
            "zero_ep2_abs_half_w02_d2r_dw2": float(abs(c2_2)),
            "pole_ep2_abs_inv_r": float(abs(ir0_p)),
            "pole_ep2_abs_w0_dinv_r_dw": float(abs(dir_p)),
            "zero_ep3_abs_r": float(abs(c0_3)),
            "zero_ep3_abs_w0_dr_dw": float(abs(c1_3)),
            "zero_ep3_abs_half_w02_d2r_dw2": float(abs(c2_3)),
            "zero_ep3_abs_sixth_w03_d3r_dw3": float(abs(c3_3)),
        },
        "puiseux_scaling": {
            "delta_dc1_um": deltas_um,
            "zero_ep2_half_splitting_over_w0": split_zero_ep2,
            "pole_ep2_half_splitting_over_w0": split_pole_ep2,
            "zero_ep3_mean_radius_over_w0": split_zero_ep3,
            "non_ep_chebyshev_shift_over_w0": split_diabolic_cheb,
            "zero_ep2_puiseux_exponent": fit_slope(deltas_um, split_zero_ep2),
            "pole_ep2_puiseux_exponent": fit_slope(deltas_um, split_pole_ep2),
            "zero_ep3_puiseux_exponent": fit_slope(deltas_um, split_zero_ep3),
            "non_ep_chebyshev_exponent": fit_slope(deltas_um, split_diabolic_cheb),
        },
    }


def main() -> int:
    t0 = time.perf_counter()

    # 1. Exact analytical single-interface Voigt TM & TE Fresnel baselines + Stefan--Boltzmann
    ed_b, eg_b, epar_b = magneto_drude(W0, WC_DEFAULT, GAMMA_DEFAULT)
    ev_b = (ed_b**2 - eg_b**2) / ed_b
    qz_tm = _passive_qz_scalar(ev_b, +QX0, False)
    qz_te = _passive_qz_scalar(epar_b, +QX0, False)
    cos_b = math.cos(THETA0)
    r_tm_exact = (ev_b * cos_b - qz_tm - 1j * QX0 * (eg_b / ed_b)) / (
        ev_b * cos_b + qz_tm + 1j * QX0 * (eg_b / ed_b)
    )
    r_te_exact = (cos_b - qz_te) / (cos_b + qz_te)
    r_tm_num = solve_voigt_smatrix_scalar(W0, +QX0, [150.0e-6], ["MO"], "TM")[0]
    r_te_num = solve_voigt_smatrix_scalar(W0, +QX0, [150.0e-6], ["MO"], "TE")[0]
    voigt_tm_err = abs(float(abs(r_tm_exact) ** 2) - float(abs(r_tm_num) ** 2))
    voigt_te_err = abs(float(abs(r_te_exact) ** 2) - float(abs(r_te_num) ** 2))

    # 2. Synthesize architectures & Puiseux scaling
    synth = synthesize_architectures_and_puiseux()
    archs = synth["architectures"]

    # 3. 55-digit mpmath TMM vs Redheffer S-matrix across all architectures & both polarizations
    mp55_checks = {}
    max_mp55_diff_tm = 0.0
    max_mp55_diff_te = 0.0
    max_f64_vs_mp55_diff = 0.0

    for name, info in archs.items():
        wc_use = 0.0 if name == "reciprocal_g0_12layer" else WC_DEFAULT
        dl = info["d_list_m"]
        mats = info["mats"]
        mp_tm_p = solve_mpmath_tmm_and_smatrix(W0, +QX0, dl, mats, "TM", wc_use, GAMMA_DEFAULT, 55)
        mp_tm_m = solve_mpmath_tmm_and_smatrix(W0, -QX0, dl, mats, "TM", wc_use, GAMMA_DEFAULT, 55)
        mp_te_p = solve_mpmath_tmm_and_smatrix(W0, +QX0, dl, mats, "TE", wc_use, GAMMA_DEFAULT, 55)
        mp_te_m = solve_mpmath_tmm_and_smatrix(W0, -QX0, dl, mats, "TE", wc_use, GAMMA_DEFAULT, 55)

        _, _, r_f64_p, t_f64_p = solve_voigt_smatrix_scalar(W0, +QX0, dl, mats, "TM", wc_use, GAMMA_DEFAULT)
        a_f64_p = 1.0 - r_f64_p - t_f64_p
        diff_tm = float(max(mp_tm_p["abs_diff_alpha"], mp_tm_m["abs_diff_alpha"], mp_tm_p["abs_diff_r"]))
        diff_te = float(max(mp_te_p["abs_diff_alpha"], mp_te_m["abs_diff_alpha"], mp_te_p["abs_diff_r"]))
        f64_diff = abs(a_f64_p - float(mp_tm_p["alpha_smatrix"]))
        max_mp55_diff_tm = max(max_mp55_diff_tm, diff_tm)
        max_mp55_diff_te = max(max_mp55_diff_te, diff_te)
        max_f64_vs_mp55_diff = max(max_f64_vs_mp55_diff, f64_diff)

        mp55_checks[name] = {
            "e_TM_plus_theta0_55d": float(mp_tm_p["alpha_smatrix"]),
            "e_TM_minus_theta0_55d": float(mp_tm_m["alpha_smatrix"]),
            "delta_e_TM_theta0_55d": float(mp_tm_p["alpha_smatrix"] - mp_tm_m["alpha_smatrix"]),
            "e_TE_plus_theta0_55d": float(mp_te_p["alpha_smatrix"]),
            "e_TE_minus_theta0_55d": float(mp_te_m["alpha_smatrix"]),
            "te_reciprocity_abs_diff_55d": float(abs(mp_te_p["alpha_smatrix"] - mp_te_m["alpha_smatrix"])),
            "tmm_vs_smatrix_TM_max_diff_55d": diff_tm,
            "tmm_vs_smatrix_TE_max_diff_55d": diff_te,
            "float64_vs_mpmath55_abs_diff": f64_diff,
        }

    # Verify 55-digit Poincare-disk Mobius contrast invariance across N=1 (4L & 9L FWHM-matched), N=2 (Zero-EP2), N=3 (Zero-EP3)
    de_n1 = mp55_checks["crit_single_cavity_nr_4layer"]["delta_e_TM_theta0_55d"]
    de_n1_fwhm = mp55_checks["fwhm_matched_single_cavity_nr_9layer"]["delta_e_TM_theta0_55d"]
    de_n2 = mp55_checks["zero_ep2_12layer"]["delta_e_TM_theta0_55d"]
    de_n3 = mp55_checks["zero_ep3_24layer"]["delta_e_TM_theta0_55d"]
    de_vals = [de_n1, de_n1_fwhm, de_n2, de_n3]
    mobius_spread_n1_n2_n3 = max(de_vals) - min(de_vals)

    # Verify 3D 4x4 Berreman expm TMM (both 55d mpmath and float64) vs 4x4 Redheffer S-matrix on 12L & 24L,
    # sagittal 2x2 limit, and exact 2x2 complex reflection-matrix Lorentz reciprocity at (theta, phi) = (52 deg, 37 deg)
    dl_z2_ref = archs["zero_ep2_12layer"]["d_list_m"]
    dl_z3_ref = archs["zero_ep3_24layer"]["d_list_m"]
    skew_theta_deg, skew_phi_deg = 52.0, 37.0
    th_skew, ph_skew = math.radians(skew_theta_deg), math.radians(skew_phi_deg)
    qx_sk, qy_sk = math.sin(th_skew) * math.cos(ph_skew), math.sin(th_skew) * math.sin(ph_skew)

    r_exp12_f64, t_exp12_f64 = solve_3d_berreman_expm_scalar(W0, qx_sk, qy_sk, dl_z2_ref, MATS_12, +0.24 * W0)
    r_exp12_mp55, t_exp12_mp55 = solve_3d_berreman_mpmath_expm_scalar(W0, qx_sk, qy_sk, dl_z2_ref, MATS_12, +0.24 * W0)
    r_sm12, t_sm12, _ = eval_3d_berreman_smatrix(
        np.array([W0]), np.array([qx_sk]), np.array([qy_sk]), dl_z2_ref, MATS_12, +0.24 * W0
    )
    berreman_f64_expm_vs_smat_12L = float(
        max(np.max(np.abs(r_exp12_f64 - r_sm12[0, 0])), np.max(np.abs(t_exp12_f64 - t_sm12[0, 0])))
    )
    berreman_mp55_expm_vs_smat_12L = float(
        max(np.max(np.abs(r_exp12_mp55 - r_sm12[0, 0])), np.max(np.abs(t_exp12_mp55 - t_sm12[0, 0])))
    )

    r_exp24_f64, t_exp24_f64 = solve_3d_berreman_expm_scalar(W0, qx_sk, qy_sk, dl_z3_ref, MATS_24, +0.24 * W0)
    r_exp24_mp55, t_exp24_mp55 = solve_3d_berreman_mpmath_expm_scalar(W0, qx_sk, qy_sk, dl_z3_ref, MATS_24, +0.24 * W0)
    r_sm24, t_sm24, _ = eval_3d_berreman_smatrix(
        np.array([W0]), np.array([qx_sk]), np.array([qy_sk]), dl_z3_ref, MATS_24, +0.24 * W0
    )
    berreman_f64_expm_vs_smat_24L = float(
        max(np.max(np.abs(r_exp24_f64 - r_sm24[0, 0])), np.max(np.abs(t_exp24_f64 - t_sm24[0, 0])))
    )
    berreman_mp55_expm_vs_smat_24L = float(
        max(np.max(np.abs(r_exp24_mp55 - r_sm24[0, 0])), np.max(np.abs(t_exp24_mp55 - t_sm24[0, 0])))
    )

    _, _, a_sm_sag = eval_3d_berreman_smatrix(
        np.array([W0]), np.array([-QX0, +QX0]), np.array([0.0, 0.0]), dl_z2_ref, MATS_12, +0.24 * W0
    )
    _, _, r2_tm, t2_tm = solve_voigt_smatrix_scalar(W0, -QX0, dl_z2_ref, MATS_12, "TM", +0.24 * W0)
    _, _, r2_te, t2_te = solve_voigt_smatrix_scalar(W0, -QX0, dl_z2_ref, MATS_12, "TE", +0.24 * W0)
    berreman_sagittal_diff = float(
        max(abs(a_sm_sag[0, 0, 0] - (1.0 - r2_tm - t2_tm)), abs(a_sm_sag[0, 0, 1] - (1.0 - r2_te - t2_te)))
    )

    # Exact complex 2x2 reflection-matrix Lorentz reciprocity: R(-qx, -qy, -wc) = Sigma R^T(+qx, +qy, +wc) Sigma
    # with Sigma = diag(1, -1) in our (E_p, E_s) air eigenmode convention (since under (c_phi, s_phi) -> (-c_phi, -s_phi),
    # E_perp,p^in(-q) = +E_perp,p^out(+q) while E_perp,s^in(-q) = -E_perp,s^out(+q)).
    sig_lor = np.diag([1.0, -1.0])
    r_neg12, _, _ = eval_3d_berreman_smatrix(
        np.array([W0]), np.array([-qx_sk]), np.array([-qy_sk]), dl_z2_ref, MATS_12, -0.24 * W0
    )
    r_neg24, _, _ = eval_3d_berreman_smatrix(
        np.array([W0]), np.array([-qx_sk]), np.array([-qy_sk]), dl_z3_ref, MATS_24, -0.24 * W0
    )
    berreman_R_lorentz_recip_12L = float(np.max(np.abs(r_neg12[0, 0] - sig_lor @ r_sm12[0, 0].T @ sig_lor)))
    berreman_R_lorentz_recip_24L = float(np.max(np.abs(r_neg24[0, 0] - sig_lor @ r_sm24[0, 0].T @ sig_lor)))
    berreman_R_lorentz_recip_max = max(berreman_R_lorentz_recip_12L, berreman_R_lorentz_recip_24L)
    if berreman_R_lorentz_recip_max > 1e-13:
        raise AssertionError(f"3D complex R-matrix Lorentz reciprocity residual too large: {berreman_R_lorentz_recip_max}")

    _, _, a_rev_k = eval_3d_berreman_smatrix(
        np.array([W0]), np.array([-qx_sk]), np.array([-qy_sk]), dl_z2_ref, MATS_12, +0.24 * W0
    )
    _, _, a_rev_b = eval_3d_berreman_smatrix(
        np.array([W0]), np.array([+qx_sk]), np.array([+qy_sk]), dl_z2_ref, MATS_12, -0.24 * W0
    )
    berreman_unpol_mirror_err = float(abs(np.sum(a_rev_k) - np.sum(a_rev_b)))

    # 4. Layer-resolved un-clamped Ohmic unitarity, Rytov Kirchhoff & 300 K Second-Law enclosure (TM + TE)
    w_samples = [0.82 * W0, 0.92 * W0, W0, 1.08 * W0, 1.20 * W0]
    th_samples = [math.radians(20.0), math.radians(38.0), THETA0, math.radians(68.0)]
    max_unitarity_tm = 0.0
    max_unitarity_te = 0.0
    max_kirchhoff_tm_angle = 0.0
    max_kirchhoff_tm_mag = 0.0
    max_kirchhoff_te = 0.0

    for arch_key in ("zero_ep2_12layer", "pole_ep2_12layer", "zero_ep3_24layer"):
        dl_a = archs[arch_key]["d_list_m"]
        mt_a = archs[arch_key]["mats"]
        for ws in w_samples:
            for ths in th_samples:
                c_tm = solve_ohmic_and_rytov_port(ws, ths, dl_a, mt_a, "TM")
                c_te = solve_ohmic_and_rytov_port(ws, ths, dl_a, mt_a, "TE")
                max_unitarity_tm = max(max_unitarity_tm, c_tm["unitarity_pos_err"], c_tm["unitarity_neg_err"])
                max_unitarity_te = max(max_unitarity_te, c_te["unitarity_pos_err"], c_te["unitarity_neg_err"])
                max_kirchhoff_tm_angle = max(max_kirchhoff_tm_angle, c_tm["kirchhoff_adjoint_angle_err"])
                max_kirchhoff_tm_mag = max(max_kirchhoff_tm_mag, c_tm["kirchhoff_adjoint_mag_err"])
                max_kirchhoff_te = max(
                    max_kirchhoff_te,
                    c_te["kirchhoff_adjoint_angle_err"],
                    abs(c_te["e_pos_posg"] - c_te["alpha_pos_posg"]),
                )

    # Isothermal 300 K Second-Law enclosure net flux (independent Rytov e vs Ohmic alpha, TM + TE)
    w_gl_u, w_gl_w = np.polynomial.legendre.leggauss(24)
    w_iso = 0.5 * (W_MAX - W_MIN) * w_gl_u + 0.5 * (W_MAX + W_MIN)
    dw_iso = 0.5 * (W_MAX - W_MIN) * w_gl_w
    s_gl_u, s_gl_w = np.polynomial.legendre.leggauss(14)
    u_iso = 0.5 * (0.98 - 0.02) * s_gl_u + 0.5 * (0.98 + 0.02)
    du_iso = 0.5 * (0.98 - 0.02) * s_gl_w

    p_iso_tm = 0.0
    p_iso_te = 0.0
    dl_z2 = archs["zero_ep2_12layer"]["d_list_m"]
    for wi_v, dwi_v in zip(w_iso, dw_iso):
        m_bb = float(spectral_irradiance_1pol(np.array([wi_v]), 300.0)[0])
        s_tm = 0.0
        s_te = 0.0
        for ui_v, dui_v in zip(u_iso, du_iso):
            thi = math.asin(float(ui_v))
            ctm = solve_ohmic_and_rytov_port(float(wi_v), thi, dl_z2, MATS_12, "TM")
            cte = solve_ohmic_and_rytov_port(float(wi_v), thi, dl_z2, MATS_12, "TE")
            s_tm += 0.5 * ((ctm["e_pos_posg"] - ctm["alpha_pos_posg"]) + (ctm["e_neg_posg"] - ctm["alpha_neg_posg"])) * float(dui_v)
            s_te += 0.5 * ((cte["e_pos_posg"] - cte["alpha_pos_posg"]) + (cte["e_neg_posg"] - cte["alpha_neg_posg"])) * float(dui_v)
        p_iso_tm += m_bb * s_tm * float(dwi_v)
        p_iso_te += m_bb * s_te * float(dwi_v)

    # Save dense directional lineshapes around W0 for Figure 2 & KT2 reuse
    w_dense = np.linspace(0.84 * W0, 1.16 * W0, 801)
    lineshapes = {"w_over_w0": [float(x / W0) for x in w_dense]}
    for key in (
        "crit_single_cavity_nr_4layer",
        "fwhm_matched_single_cavity_nr_9layer",
        "zero_ep2_12layer",
        "zero_ep3_24layer",
        "pole_ep2_12layer",
        "inband_chebyshev_split_doublet_nr_12layer",
        "chebyshev_split_doublet_nr_12layer",
        "broadband_split_doublet_nr_12layer",
    ):
        dl_k = archs[key]["d_list_m"]
        mt_k = archs[key]["mats"]
        _, _, _, a_tm = eval_grid_smatrix(w_dense, np.array([-QX0, +QX0]), dl_k, mt_k, "TM")
        _, _, _, a_te = eval_grid_smatrix(w_dense, np.array([+QX0]), dl_k, mt_k, "TE")
        lineshapes[key] = {
            "e_TM_plus_theta0": [float(v) for v in a_tm[:, 1]],
            "e_TM_minus_theta0": [float(v) for v in a_tm[:, 0]],
            "e_TE_theta0": [float(v) for v in a_te[:, 0]],
        }

    elapsed = time.perf_counter() - t0
    out = {
        "stream_id": "ws_02_ep_sum_rule_nogo_and_rectifier",
        "stage": "02_solve",
        "elapsed_seconds": round(elapsed, 3),
        "python_env": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "mpmath_version": mp.__version__,
            "mpmath_dps": 55,
        },
        "single_interface_baselines": {
            "voigt_TM_R_target": float(abs(r_tm_exact) ** 2),
            "voigt_TM_R_abs_err": voigt_tm_err,
            "voigt_TE_R_target": float(abs(r_te_exact) ** 2),
            "voigt_TE_R_abs_err": voigt_te_err,
        },
        "invariants": {
            "max_mpmath55_tmm_vs_smatrix_TM_diff": max_mp55_diff_tm,
            "max_mpmath55_tmm_vs_smatrix_TE_diff": max_mp55_diff_te,
            "max_float64_vs_mpmath55_diff": max_f64_vs_mp55_diff,
            "berreman_4x4_skew_test_theta_deg": skew_theta_deg,
            "berreman_4x4_skew_test_phi_deg": skew_phi_deg,
            "berreman_4x4_mpmath55_expm_vs_smatrix_12L_diff": berreman_mp55_expm_vs_smat_12L,
            "berreman_4x4_mpmath55_expm_vs_smatrix_24L_diff": berreman_mp55_expm_vs_smat_24L,
            "berreman_4x4_mpmath55_expm_vs_smatrix_skew_max_diff": max(
                berreman_mp55_expm_vs_smat_12L, berreman_mp55_expm_vs_smat_24L
            ),
            "berreman_4x4_float64_expm_vs_smatrix_12L_diff": berreman_f64_expm_vs_smat_12L,
            "berreman_4x4_float64_expm_vs_smatrix_24L_diff": berreman_f64_expm_vs_smat_24L,
            "berreman_4x4_sagittal_limit_vs_2x2_diff": berreman_sagittal_diff,
            "berreman_4x4_skew_R_matrix_lorentz_reciprocity_12L_err": berreman_R_lorentz_recip_12L,
            "berreman_4x4_skew_R_matrix_lorentz_reciprocity_24L_err": berreman_R_lorentz_recip_24L,
            "berreman_4x4_skew_R_matrix_lorentz_reciprocity_max_err": berreman_R_lorentz_recip_max,
            "berreman_4x4_skew_unpol_mirror_err": berreman_unpol_mirror_err,
            "max_unclamped_ohmic_unitarity_TM_err": max_unitarity_tm,
            "max_unclamped_ohmic_unitarity_TE_err": max_unitarity_te,
            "max_rytov_kirchhoff_TM_angle_err": max_kirchhoff_tm_angle,
            "max_rytov_kirchhoff_TM_mag_err": max_kirchhoff_tm_mag,
            "max_rytov_kirchhoff_TE_reciprocity_err": max_kirchhoff_te,
            "isothermal_300K_enclosure_TM_flux_W_m2": abs(p_iso_tm),
            "isothermal_300K_enclosure_TE_flux_W_m2": abs(p_iso_te),
            "poincare_mobius_peak_contrast_spread_N1_N2_N3": mobius_spread_n1_n2_n3,
        },
        "mpmath55_architecture_cross_checks": mp55_checks,
        "architectures": archs,
        "branch_point_derivatives": synth["branch_point_derivatives"],
        "puiseux_scaling": synth["puiseux_scaling"],
        "lineshapes_theta0": lineshapes,
    }

    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON.name} in {elapsed:.2f}s")
    print(
        f"  55d TMM vs S-mat max diff : TM={max_mp55_diff_tm:.2e}, TE={max_mp55_diff_te:.2e}\n"
        f"  Ohmic unitarity max err   : TM={max_unitarity_tm:.2e}, TE={max_unitarity_te:.2e}\n"
        f"  Rytov Kirchhoff max err   : TM={max_kirchhoff_tm_angle:.2e}, TE={max_kirchhoff_te:.2e}\n"
        f"  Isothermal 300 K net flux : TM={abs(p_iso_tm):.2e} W/m^2, TE={abs(p_iso_te):.2e} W/m^2\n"
        f"  Mobius contrast N=1,2,3   : {de_n1:.12f}, {de_n2:.12f}, {de_n3:.12f} (spread={mobius_spread_n1_n2_n3:.2e})\n"
        f"  Puiseux exponents         : Zero-EP2={synth['puiseux_scaling']['zero_ep2_puiseux_exponent']:.6f}, "
        f"Pole-EP2={synth['puiseux_scaling']['pole_ep2_puiseux_exponent']:.6f}, "
        f"Zero-EP3={synth['puiseux_scaling']['zero_ep3_puiseux_exponent']:.6f}, "
        f"Non-EP={synth['puiseux_scaling']['non_ep_chebyshev_exponent']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
