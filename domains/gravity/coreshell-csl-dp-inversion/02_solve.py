#!/usr/bin/env python3
"""Stage 2: High-Precision Global 2D (f, eta) Optimization, Generalized-Eigenvalue
Phase Diagram, 55-Digit Counterexample Certification, and Shell Double-Crossing Loci
for Track XIII / Stream ws_17_coreshell_csl_dp_inversion.

Cross-checks vectorized composite Gauss-Legendre Fourier-Bessel + exact C^3 rational
real-space DP solver against independent 55-digit mpmath (both direct Fourier-Bessel
quadrature and exact closed-form erf+Gaussian analytical evaluation) to <= 1e-14.
"""

from __future__ import annotations

import json
import math
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
from scipy import integrate, linalg, optimize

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

from src.runtime_guard import enforce_thread_caps, stage_timeout

_ST1_CACHE: Any = None


def _get_st1() -> Any:
    global _ST1_CACHE
    if _ST1_CACHE is None:
        spec = spec_from_file_location("stage1_derive", HERE_DIR / "01_derive.py")
        assert spec is not None and spec.loader is not None
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ST1_CACHE = mod
    return _ST1_CACHE


def f_sph_vec(u: np.ndarray) -> np.ndarray:
    """Normalized homogeneous-sphere radial Fourier form factor 3(sin u - u cos u)/u^3."""
    u_arr = np.asarray(u, dtype=float)
    out = np.empty_like(u_arr)
    mask = np.abs(u_arr) > 1e-4
    um = u_arr[mask]
    out[mask] = 3.0 * (np.sin(um) - um * np.cos(um)) / (um**3)
    us = u_arr[~mask]
    u2 = us * us
    out[~mask] = 1.0 - u2 / 10.0 + (u2 * u2) / 280.0 - (u2**3) / 15120.0 + (u2**4) / 1330560.0
    return out


def one_minus_sinc_vec(z: np.ndarray) -> np.ndarray:
    """Cancellation-free evaluation of 1 - sin(z)/z for all z >= 0."""
    z_arr = np.asarray(z, dtype=float)
    out = np.empty_like(z_arr)
    mask = np.abs(z_arr) > 1e-3
    zm = z_arr[mask]
    out[mask] = 1.0 - np.sin(zm) / zm
    zs = z_arr[~mask]
    z2 = zs * zs
    out[~mask] = z2 / 6.0 - (z2 * z2) / 120.0 + (z2**3) / 5040.0 - (z2**4) / 362880.0
    return out


def k_dp_sph_exact(a: float) -> float:
    """Exact closed-form homogeneous-sphere DP shape kernel (2608.05972 Cor. homogeneous-sphere)."""
    if a <= 0.0:
        return 0.0
    if a <= 2.0:
        return 0.5 * (a**2) - 0.1875 * (a**3) + (a**5) / 160.0
    return 1.2 - 1.0 / a


def k_dp_cross_exact(a: float, f: float) -> float:
    """Exact C^3 rational closed-form DP cross-kernel A_DP,01(a, f) for 0 < f <= 1."""
    if a <= 0.0:
        return 0.0
    if a <= 1.0 - f:
        return 0.5 * (a**2)
    if a >= 1.0 + f:
        return 1.5 - 0.3 * (f**2) - 1.0 / a
    # Overlap regime 1 - f < a < 1 + f; compute delta = (a - 1.0) + f to avoid subtraction loss near a = 1
    delta = (a - 1.0) + f
    if f < 1e-3:
        # High-order Gauss-Legendre on [0, f] of exact sphere-averaged potential avoids tiny-f division cancellation
        xg, wg = np.polynomial.legendre.leggauss(24)
        rhos = 0.5 * f * (1.0 + xg)
        wts = 0.5 * f * wg
        vals = np.empty_like(rhos)
        for idx, rh in enumerate(rhos):
            r_lo = abs(a - rh)
            r_hi = a + rh
            if r_lo >= 1.0:
                vals[idx] = 1.0 / max(a, rh)
            elif r_hi <= 1.0:
                vals[idx] = 1.5 - 0.5 * (a**2 + rh**2)
            else:
                in_p = 0.625 - 0.75 * (r_lo**2) + 0.125 * (r_lo**4)
                vals[idx] = (in_p + (r_hi - 1.0)) / (2.0 * a * rh)
        u_a = float(np.dot(wts, (3.0 / (f**3)) * (rhos**2) * vals))
        return (1.5 - 0.3 * (f**2)) - u_a
    poly = a**2 - 4.0 * a * (f - 1.0) - 5.0 * (f**2 + 4.0 * f + 1.0)
    return 0.5 * (a**2) + (delta**4) * poly / (160.0 * a * (f**3))


def make_gl_q_grid(q_max: float = 10.5, n_panels: int = 28, order: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre grid on [0, q_max] (exp(-10.5^2) ~ 1.4e-48)."""
    xg, wg = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(0.0, q_max, n_panels + 1)
    nodes, weights = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        nodes.append(mid + half * xg)
        weights.append(half * wg)
    return np.concatenate(nodes), np.concatenate(weights)


def gram_pair_gl(
    s: float, a: float, f: float, q_nodes: np.ndarray, q_weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 2x2 SPD Gram matrices (A_CSL, A_DP) at (s, a, f)."""
    qs = q_nodes * s
    wc = q_weights * (4.0 / math.sqrt(math.pi)) * (q_nodes**2) * np.exp(-(q_nodes**2)) * one_minus_sinc_vec(qs * a)
    f1 = f_sph_vec(qs)
    f2 = f_sph_vec(qs * f)
    ac00 = float(np.dot(wc, f1 * f1))
    ac01 = float(np.dot(wc, f1 * f2))
    ac11 = float(np.dot(wc, f2 * f2))
    a_csl = np.array([[ac00, ac01], [ac01, ac11]], dtype=float)

    ad00 = k_dp_sph_exact(a)
    ad01 = k_dp_cross_exact(a, f)
    ad11 = k_dp_sph_exact(a / f) / f
    a_dp = np.array([[ad00, ad01], [ad01, ad11]], dtype=float)
    return a_csl, a_dp


def gram_pair_adaptive_scipy(s: float, a: float, f: float) -> tuple[np.ndarray, np.ndarray]:
    """Independent adaptive SciPy QUADPACK evaluator for A_CSL + piecewise real-space A_DP."""
    def csl_ij(i: int, j: int) -> float:
        def integrand(q: float) -> float:
            qs = q * s
            z = qs * a
            om_sinc = z * z / 6.0 - (z**4) / 120.0 if z < 1e-3 else 1.0 - math.sin(z) / z
            f1 = 1.0 - (qs**2) / 10.0 + (qs**4) / 280.0 if qs < 1e-4 else 3.0 * (math.sin(qs) - qs * math.cos(qs)) / (qs**3)
            qsf = qs * f
            f2 = 1.0 - (qsf**2) / 10.0 + (qsf**4) / 280.0 if qsf < 1e-4 else 3.0 * (math.sin(qsf) - qsf * math.cos(qsf)) / (qsf**3)
            fi = f1 if i == 0 else f2
            fj = f1 if j == 0 else f2
            return (4.0 / math.sqrt(math.pi)) * (q**2) * math.exp(-(q**2)) * fi * fj * om_sinc

        val, _ = integrate.quad(integrand, 0.0, 10.5, points=[2.5, 5.5], epsabs=1e-15, epsrel=1e-13, limit=500)
        return float(val)

    a_csl = np.array([[csl_ij(0, 0), csl_ij(0, 1)], [csl_ij(0, 1), csl_ij(1, 1)]], dtype=float)
    a_dp = np.array(
        [[k_dp_sph_exact(a), k_dp_cross_exact(a, f)], [k_dp_cross_exact(a, f), k_dp_sph_exact(a / f) / f]],
        dtype=float,
    )
    return a_csl, a_dp


def _shell_form_factor_scalar(u: float, f: float, eta: float, xg8: np.ndarray, wg8: np.ndarray) -> float:
    """Subtraction-free evaluation of F_{f,eta}(u) = [3 int_f^1 r^2 sinc(u r) dr + eta f^3 F_sph(f u)] / [(1-f^3) + eta f^3]."""
    mid = 0.5 * (1.0 + f)
    half = 0.5 * (1.0 - f)
    rs = mid + half * xg8
    ur = u * rs
    sinc_ur = np.sinc(ur / math.pi)
    shell_part = 3.0 * half * float(np.dot(wg8, (rs * rs) * sinc_ur))
    uf = u * f
    f_core = 1.0 - (uf**2) / 10.0 + (uf**4) / 280.0 - (uf**6) / 15120.0 if uf < 1e-4 else 3.0 * (math.sin(uf) - uf * math.cos(uf)) / (uf**3)
    denom = (1.0 - f) * (1.0 + f + f * f) + eta * (f**3)
    return (shell_part + eta * (f**3) * f_core) / denom


def eval_A_direct_adaptive_scipy(s: float, a: float, f: float, eta: float) -> float:
    """Cancellation-free adaptive QUADPACK evaluation of A_{f,eta}(s, a) integrating |F_{f,eta}|^2 directly."""
    w = (eta - 1.0) * (f**3)
    t = w / (1.0 + w)
    xg8, wg8 = np.polynomial.legendre.leggauss(12)

    def csl_int(use_prof: bool) -> float:
        def integrand(q: float) -> float:
            qs = q * s
            z = qs * a
            om_sinc = z * z / 6.0 - (z**4) / 120.0 + (z**6) / 5040.0 if z < 1e-3 else 1.0 - math.sin(z) / z
            f1 = 1.0 - (qs**2) / 10.0 + (qs**4) / 280.0 - (qs**6) / 15120.0 if qs < 1e-4 else 3.0 * (math.sin(qs) - qs * math.cos(qs)) / (qs**3)
            if not use_prof:
                f_val = f1
            elif f > 0.85 and eta < 1.0:
                f_val = _shell_form_factor_scalar(qs, f, eta, xg8, wg8)
            else:
                qsf = qs * f
                f2 = 1.0 - (qsf**2) / 10.0 + (qsf**4) / 280.0 - (qsf**6) / 15120.0 if qsf < 1e-4 else 3.0 * (math.sin(qsf) - qsf * math.cos(qsf)) / (qsf**3)
                f_val = f1 + t * (f2 - f1)
            return (4.0 / math.sqrt(math.pi)) * (q**2) * math.exp(-(q**2)) * (f_val * f_val) * om_sinc

        val, _ = integrate.quad(integrand, 0.0, 10.5, points=[2.5, 5.5], epsabs=1e-15, epsrel=1e-13, limit=500)
        return float(val)

    kc_prof = csl_int(True)
    kc_hom = csl_int(False)
    if abs(t) > 2.0:
        st1 = _get_st1()
        with mp.workdps(35):
            ma, mf, meta = mp.mpf(repr(a)), mp.mpf(repr(f)), mp.mpf(repr(eta))
            mw = (meta - 1) * (mf**3)
            mt = mw / (1 + mw)
            kd_hom_mp = st1.k_dp_sph_mp(ma)
            kd_prof_mp = (
                (1 - mt) ** 2 * kd_hom_mp
                + 2 * (1 - mt) * mt * st1.k_dp_cross_closed_mp(ma, mf)
                + (mt**2) * st1.k_dp_sph_mp(ma / mf) / mf
            )
            dp_ratio = float(kd_hom_mp / kd_prof_mp)
    else:
        b00 = k_dp_sph_exact(a)
        b01 = k_dp_cross_exact(a, f)
        b11 = k_dp_sph_exact(a / f) / f
        dp_ratio = b00 / ((1.0 - t) ** 2 * b00 + 2.0 * (1.0 - t) * t * b01 + (t**2) * b11)
    return float((kc_prof / kc_hom) * dp_ratio)


def eval_A_direct_gl(s: float, a: float, f: float, eta: float, q_nodes: np.ndarray, q_weights: np.ndarray) -> float:
    """Cancellation-free composite Gauss-Legendre evaluation of A_{f,eta}(s, a)."""
    w = (eta - 1.0) * (f**3)
    t = w / (1.0 + w)
    qs = q_nodes * s
    wc = q_weights * (4.0 / math.sqrt(math.pi)) * (q_nodes**2) * np.exp(-(q_nodes**2)) * one_minus_sinc_vec(qs * a)
    f1 = f_sph_vec(qs)
    if f > 0.85 and eta < 1.0:
        xg8, wg8 = np.polynomial.legendre.leggauss(12)
        mid = 0.5 * (1.0 + f)
        half = 0.5 * (1.0 - f)
        rs = mid + half * xg8
        ur = np.outer(qs, rs)
        shell_part = 3.0 * half * (np.sinc(ur / math.pi) @ ((rs * rs) * wg8))
        denom = (1.0 - f) * (1.0 + f + f * f) + eta * (f**3)
        f_prof = (shell_part + eta * (f**3) * f_sph_vec(qs * f)) / denom
    else:
        f2 = f_sph_vec(qs * f)
        f_prof = f1 + t * (f2 - f1)
    kc_prof = float(np.dot(wc, f_prof * f_prof))
    kc_hom = float(np.dot(wc, f1 * f1))
    if abs(t) > 2.0:
        st1 = _get_st1()
        with mp.workdps(35):
            ma, mf, meta = mp.mpf(repr(a)), mp.mpf(repr(f)), mp.mpf(repr(eta))
            mw = (meta - 1) * (mf**3)
            mt = mw / (1 + mw)
            kd_hom_mp = st1.k_dp_sph_mp(ma)
            kd_prof_mp = (
                (1 - mt) ** 2 * kd_hom_mp
                + 2 * (1 - mt) * mt * st1.k_dp_cross_closed_mp(ma, mf)
                + (mt**2) * st1.k_dp_sph_mp(ma / mf) / mf
            )
            dp_ratio = float(kd_hom_mp / kd_prof_mp)
    else:
        b00 = k_dp_sph_exact(a)
        b01 = k_dp_cross_exact(a, f)
        b11 = k_dp_sph_exact(a / f) / f
        dp_ratio = b00 / ((1.0 - t) ** 2 * b00 + 2.0 * (1.0 - t) * t * b01 + (t**2) * b11)
    return float((kc_prof / kc_hom) * dp_ratio)


_XG12, _WG12 = np.polynomial.legendre.leggauss(12)


def disjoint_gram_pair_gl(
    s: float,
    a: float,
    f: float,
    q_nodes: np.ndarray,
    q_weights: np.ndarray,
    kc_hom: float | None = None,
    kd_hom: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Evaluate 2x2 SPD Gram matrices in the uniformly non-collinear disjoint basis
    {Phi_shell(u; f), Phi_core(u; f)}, where Phi_shell(u; f) = (3/(2*(1+f+f^2))) sum w_m r_m^2 sinc(u r_m)
    cancels (1 - f) analytically and approaches sinc(u) smoothly as f -> 1^-, while Phi_core(u; f) = F_sph(f u)
    approaches 1 smoothly as f -> 0^+. Returns (G_CSL, G_DP, Q_hom).
    """
    qs = q_nodes * s
    wc = q_weights * (4.0 / math.sqrt(math.pi)) * (q_nodes**2) * np.exp(-(q_nodes**2)) * one_minus_sinc_vec(qs * a)
    if kc_hom is None:
        f_hom = f_sph_vec(qs)
        kc_hom = float(np.dot(wc, f_hom * f_hom))
    if kd_hom is None:
        kd_hom = k_dp_sph_exact(a)

    # Subtraction-free shell form factor Phi_shell(qs; f) via 12-pt Gauss-Legendre on [f, 1]
    mid = 0.5 * (1.0 + f)
    half = 0.5 * (1.0 - f)
    rs = mid + half * _XG12
    ur = np.outer(qs, rs)
    phi_shell = (1.5 / (1.0 + f + f * f)) * (np.sinc(ur / math.pi) @ ((rs * rs) * _WG12))
    phi_core = f_sph_vec(qs * f)

    gc00 = float(np.dot(wc, phi_shell * phi_shell))
    gc01 = float(np.dot(wc, phi_shell * phi_core))
    gc11 = float(np.dot(wc, phi_core * phi_core))
    g_csl = np.array([[gc00, gc01], [gc01, gc11]], dtype=float)

    if f > 0.88:
        st1 = _get_st1()
        with mp.workdps(45):
            ma, mf = mp.mpf(repr(a)), mp.mpf(repr(f))
            omf3 = (1 - mf) * (1 + mf + mf * mf)
            b00 = st1.k_dp_sph_mp(ma)
            b01 = st1.k_dp_cross_closed_mp(ma, mf)
            b11 = st1.k_dp_sph_mp(ma / mf) / mf
            gd00 = float((b00 - 2 * (mf**3) * b01 + (mf**6) * b11) / (omf3 * omf3))
            gd01 = float((b01 - (mf**3) * b11) / omf3)
            gd11 = float(b11)
    else:
        omf3 = (1.0 - f) * (1.0 + f + f * f)
        b00 = kd_hom
        b01 = k_dp_cross_exact(a, f)
        b11 = k_dp_sph_exact(a / f) / f
        gd00 = (b00 - 2.0 * (f**3) * b01 + (f**6) * b11) / (omf3 * omf3)
        gd01 = (b01 - (f**3) * b11) / omf3
        gd11 = b11
    g_dp = np.array([[gd00, gd01], [gd01, gd11]], dtype=float)
    return g_csl, g_dp, float(kc_hom / kd_hom)


def exact_rayleigh_opt_eta_disjoint(
    g_csl: np.ndarray, g_dp: np.ndarray, q_hom: float, f: float, M: float
) -> dict[str, Any]:
    """Exact closed-form Rayleigh optimization over eta in [1/M, M] in the disjoint core-plus-shell
    basis using convex core-mass weight theta = m_core/m in (0, 1), Citardauq root selection,
    and zero discriminant clamping.
    """
    a00, a01, a11 = float(g_csl[0, 0]), float(g_csl[0, 1]), float(g_csl[1, 1])
    b00, b01, b11 = float(g_dp[0, 0]), float(g_dp[0, 1]), float(g_dp[1, 1])

    omf3 = (1.0 - f) * (1.0 + f + f * f)
    f3 = f**3

    den_lo = omf3 + f3 / M
    theta_lo = (f3 / M) / den_lo
    om_theta_lo = omf3 / den_lo

    den_hi = omf3 + M * f3
    theta_hi = (M * f3) / den_hi
    om_theta_hi = omf3 / den_hi

    def A_of_pair(om_th: float, th: float) -> float:
        num = om_th * om_th * a00 + 2.0 * om_th * th * a01 + th * th * a11
        den = om_th * om_th * b00 + 2.0 * om_th * th * b01 + th * th * b11
        return (num / den) / q_hom

    A_lo = A_of_pair(om_theta_lo, theta_lo)
    A_hi = A_of_pair(om_theta_hi, theta_hi)

    al0, al1, al2 = a00, a01 - a00, a00 - 2.0 * a01 + a11
    be0, be1, be2 = b00, b01 - b00, b00 - 2.0 * b01 + b11
    c2 = al2 * be1 - al1 * be2
    c1 = al2 * be0 - al0 * be2
    c0 = al1 * be0 - al0 * be1

    det_a = a00 * a11 - a01 * a01
    det_b = b00 * b11 - b01 * b01
    tr_adj = a00 * b11 + a11 * b00 - 2.0 * a01 * b01
    raw_disc = tr_adj * tr_adj - 4.0 * det_a * det_b
    assert raw_disc >= 0.0, f"Negative raw Rayleigh discriminant in disjoint basis: {raw_disc} at f={f}"
    sqrt_disc = math.sqrt(raw_disc)

    lam_min = (tr_adj - sqrt_disc) / (2.0 * det_b)
    lam_max = (tr_adj + sqrt_disc) / (2.0 * det_b)

    theta_star_unconstrained: float | None = None
    if c1 <= 0.0:
        denom_cit = sqrt_disc - c1
        if denom_cit > 0.0:
            theta_star_unconstrained = (2.0 * c0) / denom_cit
    elif c2 != 0.0:
        theta_star_unconstrained = -(c1 + sqrt_disc) / (2.0 * c2)

    candidates: list[tuple[float, float, float]] = [(A_lo, theta_lo, 1.0 / M), (A_hi, theta_hi, M)]
    if theta_star_unconstrained is not None and (theta_lo < theta_star_unconstrained < theta_hi):
        om_th_star = 1.0 - theta_star_unconstrained
        eta_cand = (omf3 * theta_star_unconstrained) / (om_th_star * f3)
        candidates.append((A_of_pair(om_th_star, theta_star_unconstrained), theta_star_unconstrained, eta_cand))

    best_A, best_theta, eta_star = max(candidates, key=lambda tup: tup[0])
    best_t = (best_theta - f3) / omf3
    is_interior_eta = bool(
        theta_star_unconstrained is not None
        and (theta_lo < best_theta < theta_hi)
        and (best_A > max(A_lo, A_hi) + 1e-12)
    )

    min_eig_csl = (2.0 * det_a) / ((a00 + a11) + math.hypot(a00 - a11, 2.0 * a01))
    min_eig_dp = (2.0 * det_b) / ((b00 + b11) + math.hypot(b00 - b11, 2.0 * b01))
    return {
        "eta_star": float(eta_star),
        "t_star": float(best_t),
        "theta_star": float(best_theta),
        "A_star": float(best_A),
        "A_lo": float(A_lo),
        "A_hi": float(A_hi),
        "is_strict_interior_eta": is_interior_eta,
        "lambda_min_over_Qhom": float(lam_min / q_hom),
        "lambda_max_over_Qhom": float(lam_max / q_hom),
        "min_eig_csl": float(min_eig_csl),
        "min_eig_dp": float(min_eig_dp),
        "raw_discriminant": float(raw_disc),
    }


def eval_A_from_grams(a_csl: np.ndarray, a_dp: np.ndarray, f: float, eta: float) -> float:
    """Evaluate profile amplification factor A_{f,eta}(s, a)."""
    w = (eta - 1.0) * (f**3)
    t = w / (1.0 + w)
    v0 = 1.0 - t
    num = v0 * v0 * a_csl[0, 0] + 2.0 * v0 * t * a_csl[0, 1] + t * t * a_csl[1, 1]
    den = v0 * v0 * a_dp[0, 0] + 2.0 * v0 * t * a_dp[0, 1] + t * t * a_dp[1, 1]
    return float((num / den) / (a_csl[0, 0] / a_dp[0, 0]))


def exact_rayleigh_opt_eta(a_csl: np.ndarray, a_dp: np.ndarray, f: float, M: float) -> dict[str, Any]:
    """Exact closed-form Theorem 1 Rayleigh maximization over eta in [1/M, M] with branch-safe
    Citardauq root selection and zero silent discriminant clamping.
    """
    a00, a01, a11 = float(a_csl[0, 0]), float(a_csl[0, 1]), float(a_csl[1, 1])
    b00, b01, b11 = float(a_dp[0, 0]), float(a_dp[0, 1]), float(a_dp[1, 1])
    q_hom = a00 / b00

    w_lo = (1.0 / M - 1.0) * (f**3)
    w_hi = (M - 1.0) * (f**3)
    t_lo = w_lo / (1.0 + w_lo)
    t_hi = w_hi / (1.0 + w_hi)

    al0, al1, al2 = a00, a01 - a00, a00 - 2.0 * a01 + a11
    be0, be1, be2 = b00, b01 - b00, b00 - 2.0 * b01 + b11
    c2 = al2 * be1 - al1 * be2
    c1 = al2 * be0 - al0 * be2
    c0 = al1 * be0 - al0 * be1

    det_a = a00 * a11 - a01 * a01
    det_b = b00 * b11 - b01 * b01
    tr_adj = a00 * b11 + a11 * b00 - 2.0 * a01 * b01
    raw_disc = tr_adj * tr_adj - 4.0 * det_a * det_b
    assert raw_disc >= 0.0, f"Negative raw Rayleigh discriminant: {raw_disc} at f={f}"
    sqrt_disc = math.sqrt(raw_disc)

    lam_min = (tr_adj - sqrt_disc) / (2.0 * det_b)
    lam_max = (tr_adj + sqrt_disc) / (2.0 * det_b)

    def A_of_t(tv: float) -> float:
        v0 = 1.0 - tv
        num = v0 * v0 * a00 + 2.0 * v0 * tv * a01 + tv * tv * a11
        den = v0 * v0 * b00 + 2.0 * v0 * tv * b01 + tv * tv * b11
        return (num / den) / q_hom

    A_lo = A_of_t(t_lo)
    A_hi = A_of_t(t_hi)

    # Branch-safe Citardauq unconstrained maximizer t_*(s, a, f) from Theorem 1(2)
    t_star_unconstrained: float | None = None
    if c1 <= 0.0:
        denom_cit = sqrt_disc - c1
        if denom_cit > 0.0:
            t_star_unconstrained = (2.0 * c0) / denom_cit
    elif c2 != 0.0:
        t_star_unconstrained = -(c1 + sqrt_disc) / (2.0 * c2)

    candidates = [(A_lo, t_lo), (A_hi, t_hi)]
    if t_star_unconstrained is not None and (t_lo < t_star_unconstrained < t_hi):
        candidates.append((A_of_t(t_star_unconstrained), t_star_unconstrained))

    best_A, best_t = max(candidates, key=lambda pair: pair[0])
    eta_star = 1.0 + best_t / ((1.0 - best_t) * (f**3))
    is_interior_eta = bool(
        t_star_unconstrained is not None
        and (t_lo + 1e-12 < best_t < t_hi - 1e-12)
        and (best_A > max(A_lo, A_hi) + 1e-12)
    )
    min_eig_csl = (2.0 * det_a) / ((a00 + a11) + math.hypot(a00 - a11, 2.0 * a01))
    min_eig_dp = (2.0 * det_b) / ((b00 + b11) + math.hypot(b00 - b11, 2.0 * b01))
    return {
        "eta_star": float(eta_star),
        "t_star": float(best_t),
        "t_star_unconstrained": float(t_star_unconstrained) if t_star_unconstrained is not None else 0.0,
        "A_star": float(best_A),
        "A_lo": float(A_lo),
        "A_hi": float(A_hi),
        "is_strict_interior_eta": is_interior_eta,
        "lambda_min_over_Qhom": float(lam_min / q_hom),
        "lambda_max_over_Qhom": float(lam_max / q_hom),
        "min_eig_csl": float(min_eig_csl),
        "min_eig_dp": float(min_eig_dp),
        "raw_discriminant": float(raw_disc),
    }


def build_zoomed_f_grid() -> np.ndarray:
    """Dense interior + logarithmically zoomed endpoint grid on (0, 1) down to 1e-8."""
    return np.unique(
        np.concatenate(
            [
                np.geomspace(1e-8, 0.05, 60),
                np.linspace(0.05, 0.95, 181),
                1.0 - np.geomspace(1e-8, 0.05, 70),
            ]
        )
    )


def global_2d_optimize_point(
    s: float, a: float, M: float, f_grid: np.ndarray, q_nodes: np.ndarray, q_weights: np.ndarray
) -> dict[str, Any]:
    """Exact global 2D optimization of A_{f,eta}(s, a) over f in (0, 1) and eta in [1/M, M]
    in the uniformly well-conditioned disjoint core-plus-shell basis down to min(f, 1-f) = 1e-8,
    refining BOTH extreme branches (eta = 1/M and eta = M) AND the interior Rayleigh branch
    continuously in f, including the exact f -> 0^+ and f -> 1^- homogeneous limit A = 1.
    """
    qs = q_nodes * s
    wc = q_weights * (4.0 / math.sqrt(math.pi)) * (q_nodes**2) * np.exp(-(q_nodes**2)) * one_minus_sinc_vec(qs * a)
    f_hom = f_sph_vec(qs)
    kc_hom = float(np.dot(wc, f_hom * f_hom))
    kd_hom = k_dp_sph_exact(a)

    n_f = len(f_grid)
    vals_lo = np.empty(n_f, dtype=float)
    vals_hi = np.empty(n_f, dtype=float)
    vals_opt = np.empty(n_f, dtype=float)
    min_eig_all = float("inf")
    min_disc_all = float("inf")

    for i, fv in enumerate(f_grid):
        gc, gd, qh = disjoint_gram_pair_gl(s, a, float(fv), q_nodes, q_weights, kc_hom=kc_hom, kd_hom=kd_hom)
        res = exact_rayleigh_opt_eta_disjoint(gc, gd, qh, float(fv), M)
        vals_lo[i] = res["A_lo"]
        vals_hi[i] = res["A_hi"]
        vals_opt[i] = res["A_star"]
        min_eig_all = min(min_eig_all, res["min_eig_csl"], res["min_eig_dp"])
        min_disc_all = min(min_disc_all, res["raw_discriminant"])

    def refine_1d_curve(grid_vals: np.ndarray, eval_fn, top_k: int = 4) -> tuple[float, float]:
        # Include exact endpoint limit lim_{f->0^+, 1^-} A_{f,eta}(s, a) = 1.0 for finite M
        best_val = 1.0
        best_f = 0.0
        # Collect local maxima + global top_k indices
        cand_indices: set[int] = set(int(idx) for idx in np.argsort(grid_vals)[-top_k:])
        for k in range(1, n_f - 1):
            if grid_vals[k] >= grid_vals[k - 1] and grid_vals[k] >= grid_vals[k + 1]:
                cand_indices.add(k)
        for idx in cand_indices:
            lo = float(f_grid[max(0, idx - 2)])
            hi = float(f_grid[min(n_f - 1, idx + 2)])
            opt_res = optimize.minimize_scalar(
                lambda fv: -eval_fn(float(fv)),
                bounds=(lo, hi),
                method="bounded",
                options={"xatol": 1e-12, "maxiter": 200},
            )
            val_cand = float(-opt_res.fun)
            if val_cand > best_val:
                best_val = val_cand
                best_f = float(opt_res.x)
        return best_val, best_f

    def eval_disjoint_at(fv: float) -> dict[str, Any]:
        gc, gd, qh = disjoint_gram_pair_gl(s, a, fv, q_nodes, q_weights, kc_hom=kc_hom, kd_hom=kd_hom)
        return exact_rayleigh_opt_eta_disjoint(gc, gd, qh, fv, M)

    best_lo_A, best_lo_f = refine_1d_curve(
        vals_lo,
        lambda fv: eval_disjoint_at(fv)["A_lo"],
    )
    best_hi_A, best_hi_f = refine_1d_curve(
        vals_hi,
        lambda fv: eval_disjoint_at(fv)["A_hi"],
    )
    best_all_A, best_all_f = refine_1d_curve(
        vals_opt,
        lambda fv: eval_disjoint_at(fv)["A_star"],
        top_k=6,
    )

    if best_all_f > 0.0:
        opt_best = eval_disjoint_at(best_all_f)
        best_all_A = opt_best["A_star"]
        best_all_eta = opt_best["eta_star"]
        lam_max_star = opt_best["lambda_max_over_Qhom"]
    else:
        best_all_eta = 1.0
        lam_max_star = 1.0

    # Ensure numerical consistency best_all_A >= max(best_lo_A, best_hi_A)
    ext_sup = max(best_lo_A, best_hi_A)
    if ext_sup > best_all_A:
        best_all_A = ext_sup
        if best_lo_A >= best_hi_A:
            best_all_f = best_lo_f
            best_all_eta = 1.0 / M
        else:
            best_all_f = best_hi_f
            best_all_eta = M

    gain_over_ext_pct = 100.0 * (best_all_A - ext_sup) / ext_sup
    strict_2d_ce = bool(
        (best_all_A > ext_sup + 1e-6)
        and (1e-4 < best_all_f < 1.0 - 1e-4)
        and ((1.0 / M) * 1.01 < best_all_eta < M * 0.99)
    )
    winning_regime = (
        "interior_moderate_core"
        if (strict_2d_ce and best_all_eta > 1.0)
        else (
            "interior_shell"
            if (strict_2d_ce and best_all_eta < 1.0)
            else ("extreme_shell" if best_lo_A >= best_hi_A else "extreme_core")
        )
    )
    return {
        "s": float(s),
        "a": float(a),
        "M": float(M),
        "sup_shell_extreme": {"A": float(best_lo_A), "f": float(best_lo_f), "eta": float(1.0 / M)},
        "sup_core_extreme": {"A": float(best_hi_A), "f": float(best_hi_f), "eta": float(M)},
        "global_2d_optimum": {
            "A": float(best_all_A),
            "f": float(best_all_f),
            "eta": float(best_all_eta),
            "unconstrained_lambda_max_over_Qhom": float(lam_max_star),
        },
        "interior_gain_over_extremes_pct": float(gain_over_ext_pct),
        "strict_2d_counterexample": strict_2d_ce,
        "winning_regime": winning_regime,
        "min_gram_eigenvalue_on_grid": float(min_eig_all),
        "min_unclamped_discriminant_on_grid": float(min_disc_all),
    }


def mpmath_55d_eval_A(s: mp.mpf, a: mp.mpf, f: mp.mpf, eta: mp.mpf, use_quad: bool = False) -> mp.mpf:
    """55-digit mpmath evaluation of A_{f,eta}(s, a) using either direct Fourier-Bessel quadrature
    or exact closed-form erf+Gaussian + C^3 rational formulas.
    """
    from importlib.util import module_from_spec, spec_from_file_location

    mw = (eta - 1) * (f**3)
    mt = mw / (1 + mw)

    def kdp_sph(av: mp.mpf) -> mp.mpf:
        if av <= 2:
            return (av**2) / 2 - mp.mpf(3) * (av**3) / 16 + (av**5) / 160
        return mp.mpf(6) / 5 - 1 / av

    def kdp_cross(av: mp.mpf, fv: mp.mpf) -> mp.mpf:
        if av <= 1 - fv:
            return (av**2) / 2
        if av < 1 + fv:
            num = ((av + fv - 1) ** 4) * (av**2 - 4 * av * (fv - 1) - 5 * (fv**2 + 4 * fv + 1))
            return (av**2) / 2 + num / (160 * av * (fv**3))
        return mp.mpf("1.5") - mp.mpf("0.3") * (fv**2) - 1 / av

    kd_hom = kdp_sph(a)
    kd_prof = (1 - mt) ** 2 * kd_hom + 2 * (1 - mt) * mt * kdp_cross(a, f) + (mt**2) * kdp_sph(a / f) / f

    if use_quad:
        def fsph(uv: mp.mpf) -> mp.mpf:
            if abs(uv) < mp.mpf("1e-18"):
                return 1 - uv**2 / 10 + uv**4 / 280 - uv**6 / 15120
            return 3 * (mp.sin(uv) - uv * mp.cos(uv)) / (uv**3)

        def sinc_m(zv: mp.mpf) -> mp.mpf:
            if abs(zv) < mp.mpf("1e-18"):
                return 1 - zv**2 / 6 + zv**4 / 120 - zv**6 / 5040
            return mp.sin(zv) / zv

        kc_prof = (4 / mp.sqrt(mp.pi)) * mp.quad(
            lambda q: (q**2)
            * mp.exp(-(q**2))
            * (((1 - mt) * fsph(q * s) + mt * fsph(q * s * f)) ** 2)
            * (1 - sinc_m(q * s * a)),
            [0, 2, 5, 10, 16],
        )
        kc_hom = (4 / mp.sqrt(mp.pi)) * mp.quad(
            lambda q: (q**2) * mp.exp(-(q**2)) * (fsph(q * s) ** 2) * (1 - sinc_m(q * s * a)),
            [0, 2, 5, 10, 16],
        )
    else:
        st1 = _get_st1()
        ac00 = st1.a_csl_entry_closed_mp(s, a, mp.mpf(1), mp.mpf(1))
        ac01 = st1.a_csl_entry_closed_mp(s, a, mp.mpf(1), f)
        ac11 = st1.a_csl_entry_closed_mp(s, a, f, f)
        kc_hom = ac00
        kc_prof = (1 - mt) ** 2 * ac00 + 2 * (1 - mt) * mt * ac01 + (mt**2) * ac11

    return (kc_prof / kd_prof) / (kc_hom / kd_hom)


def certify_counterexample_55d(
    ce_id: str,
    s_val: float,
    a_val: float,
    M_val: float,
    rec_sp: dict[str, Any],
    dps: int = 58,
) -> dict[str, Any]:
    """Polish interior optimum (f*, eta*) to 55 digits in mpmath, verify zero gradient and
    negative-definite 2x2 Hessian, and cross-check against SciPy + 55d Fourier quadrature.
    """
    st1 = _get_st1()

    with mp.workdps(dps):
        ms = mp.mpf(str(s_val))
        ma = mp.mpf(str(a_val))

        def rayleigh_max_at_f(mf: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
            ac00 = st1.a_csl_entry_closed_mp(ms, ma, mp.mpf(1), mp.mpf(1))
            ac01 = st1.a_csl_entry_closed_mp(ms, ma, mp.mpf(1), mf)
            ac11 = st1.a_csl_entry_closed_mp(ms, ma, mf, mf)
            ad00 = st1.k_dp_sph_mp(ma)
            ad01 = st1.k_dp_cross_closed_mp(ma, mf)
            ad11 = st1.k_dp_sph_mp(ma / mf) / mf

            al0, al1, al2 = ac00, ac01 - ac00, ac00 - 2 * ac01 + ac11
            be0, be1, be2 = ad00, ad01 - ad00, ad00 - 2 * ad01 + ad11
            c2 = al2 * be1 - al1 * be2
            c1 = al2 * be0 - al0 * be2
            c0 = al1 * be0 - al0 * be1
            det_a = ac00 * ac11 - ac01**2
            det_b = ad00 * ad11 - ad01**2
            tr_adj = ac00 * ad11 + ac11 * ad00 - 2 * ac01 * ad01
            disc = tr_adj**2 - 4 * det_a * det_b
            sqrt_disc = mp.sqrt(disc)
            lam_max = (tr_adj + sqrt_disc) / (2 * det_b)
            t_star = (2 * c0 / (sqrt_disc - c1)) if (c1 <= 0) else (-(c1 + sqrt_disc) / (2 * c2))
            eta_star = 1 + t_star / ((1 - t_star) * (mf**3))
            return lam_max / (ac00 / ad00), eta_star

        # Polish f* in 55-digit arithmetic by solving d/df [lambda_max(f)/Q_hom] = 0 via secant/findroot
        f0_mp = mp.mpf(repr(rec_sp["global_2d_optimum"]["f"]))
        h_fd = mp.mpf("1e-22")
        f_star_mp = mp.findroot(
            lambda fv: (rayleigh_max_at_f(fv + h_fd)[0] - rayleigh_max_at_f(fv - h_fd)[0]) / (2 * h_fd),
            f0_mp,
            tol=mp.mpf("1e-48"),
        )
        a_star_closed_mp, eta_star_mp = rayleigh_max_at_f(f_star_mp)

        # Independent 55-digit direct Fourier-Bessel quadrature check at (f*, eta*)
        a_star_quad_mp = mpmath_55d_eval_A(ms, ma, f_star_mp, eta_star_mp, use_quad=True)

        # Compute 2D gradient and 2x2 Hessian of A(f, eta) at (f*, eta*) in 55-digit arithmetic
        def A_2d(fv: mp.mpf, etav: mp.mpf) -> mp.mpf:
            ac00 = st1.a_csl_entry_closed_mp(ms, ma, mp.mpf(1), mp.mpf(1))
            ac01 = st1.a_csl_entry_closed_mp(ms, ma, mp.mpf(1), fv)
            ac11 = st1.a_csl_entry_closed_mp(ms, ma, fv, fv)
            ad00 = st1.k_dp_sph_mp(ma)
            ad01 = st1.k_dp_cross_closed_mp(ma, fv)
            ad11 = st1.k_dp_sph_mp(ma / fv) / fv
            mw = (etav - 1) * (fv**3)
            mt = mw / (1 + mw)
            kc = (1 - mt) ** 2 * ac00 + 2 * (1 - mt) * mt * ac01 + (mt**2) * ac11
            kd = (1 - mt) ** 2 * ad00 + 2 * (1 - mt) * mt * ad01 + (mt**2) * ad11
            return (kc / kd) / (ac00 / ad00)

        h2 = mp.mpf("1e-14")
        g_f = (A_2d(f_star_mp + h2, eta_star_mp) - A_2d(f_star_mp - h2, eta_star_mp)) / (2 * h2)
        g_e = (A_2d(f_star_mp, eta_star_mp + h2) - A_2d(f_star_mp, eta_star_mp - h2)) / (2 * h2)
        grad_norm = mp.sqrt(g_f**2 + g_e**2)

        a_c = A_2d(f_star_mp, eta_star_mp)
        h_ff = (A_2d(f_star_mp + h2, eta_star_mp) - 2 * a_c + A_2d(f_star_mp - h2, eta_star_mp)) / (h2**2)
        h_ee = (A_2d(f_star_mp, eta_star_mp + h2) - 2 * a_c + A_2d(f_star_mp, eta_star_mp - h2)) / (h2**2)
        h_fe = (
            A_2d(f_star_mp + h2, eta_star_mp + h2)
            - A_2d(f_star_mp + h2, eta_star_mp - h2)
            - A_2d(f_star_mp - h2, eta_star_mp + h2)
            + A_2d(f_star_mp - h2, eta_star_mp - h2)
        ) / (4 * h2**2)
        hess_tr = h_ff + h_ee
        hess_disc = (h_ff - h_ee) ** 2 + 4 * (h_fe**2)
        eig_max_hess = mp.mpf("0.5") * (hess_tr + mp.sqrt(hess_disc))

        # 55-digit check of both continuous boundary suprema
        f_lo_sp = rec_sp["sup_shell_extreme"]["f"]
        a_lo_mp = A_2d(mp.mpf(repr(f_lo_sp)), mp.mpf(1) / mp.mpf(str(M_val))) if f_lo_sp > 0 else mp.mpf(1)
        f_hi_sp = rec_sp["sup_core_extreme"]["f"]
        a_hi_mp = A_2d(mp.mpf(repr(f_hi_sp)), mp.mpf(str(M_val))) if f_hi_sp > 0 else mp.mpf(1)

        # SciPy adaptive quad at the exact 55d point
        a_sp_at_exact = eval_A_direct_adaptive_scipy(s_val, a_val, float(f_star_mp), float(eta_star_mp))

        ext_mp = max(a_lo_mp, a_hi_mp)
        gain_pct_mp = 100 * (a_star_closed_mp - ext_mp) / ext_mp

        return {
            "id": ce_id,
            "s": s_val,
            "a": a_val,
            "M": M_val,
            "f_star_55d": mp.nstr(f_star_mp, 55),
            "f_star_float": float(f_star_mp),
            "eta_star_55d": mp.nstr(eta_star_mp, 55),
            "eta_star_float": float(eta_star_mp),
            "m_core_over_m_float": float(eta_star_mp * (f_star_mp**3) / (1 + (eta_star_mp - 1) * (f_star_mp**3))),
            "A_star_55d_str": mp.nstr(a_star_closed_mp, 55),
            "A_star_float": float(a_star_closed_mp),
            "A_star_scipy_quad_float": float(a_sp_at_exact),
            "scipy_vs_mpmath55_abs_diff": float(abs(mp.mpf(repr(a_sp_at_exact)) - a_star_closed_mp)),
            "closed_vs_fourier_quad_55d_diff": float(abs(a_star_closed_mp - a_star_quad_mp)),
            "sup_shell_extreme_55d_float": float(a_lo_mp),
            "sup_shell_extreme_f": float(f_lo_sp),
            "sup_core_extreme_55d_float": float(a_hi_mp),
            "sup_core_extreme_f": float(f_hi_sp),
            "interior_gain_over_extremes_pct": float(gain_pct_mp),
            "stationarity_grad_norm": float(grad_norm),
            "hessian_max_eigenvalue": float(eig_max_hess),
            "strictly_negative_definite_hessian": bool(eig_max_hess < 0),
            "certified_55digit_strict_counterexample": bool(
                (a_star_closed_mp > ext_mp + mp.mpf("1e-10")) and (eig_max_hess < 0)
            ),
        }


def compute_crossing_loci(q_nodes: np.ndarray, q_weights: np.ndarray) -> list[dict[str, Any]]:
    """Map exact roots s_* of A_{f,eta}(s_*, a) == 1 across dense-core and shell-weighted profiles,
    polishing every root to 55 decimal digits in mpmath.
    """
    st1 = _get_st1()

    profiles = [
        ("dense_core_table1_f0p2_eta100_a1", 0.2, 100.0, 1.0),
        ("dense_core_f0p5_eta100_a1", 0.5, 100.0, 1.0),
        ("alumina_silica_f0p66_eta1p8_a0p2", 0.66, 1.80, 0.2),
        ("shell_double_cross_f0p8_eta0p1_a1", 0.80, 0.10, 1.0),
        ("shell_double_cross_f0p85_eta0p05_a1", 0.85, 0.05, 1.0),
        ("shell_table1_f0p9_eta0p02_a1", 0.90, 0.02, 1.0),
        ("shell_double_cross_f0p75_eta0p1_a0p5", 0.75, 0.10, 0.5),
    ]
    s_scan = np.geomspace(0.02, 80.0, 400)
    results = []
    for label, f_c, eta_c, a_c in profiles:
        def f_diff(sv: float) -> float:
            ac, ad = gram_pair_gl(sv, a_c, f_c, q_nodes, q_weights)
            return eval_A_from_grams(ac, ad, f_c, eta_c) - 1.0

        vals = [f_diff(float(sv)) for sv in s_scan]
        roots_float: list[float] = []
        roots_55d: list[str] = []
        for idx in range(len(s_scan) - 1):
            if vals[idx] * vals[idx + 1] < 0.0:
                r_sp = float(optimize.brentq(f_diff, float(s_scan[idx]), float(s_scan[idx + 1]), xtol=1e-13))
                with mp.workdps(58):
                    mf, meta, ma = mp.mpf(str(f_c)), mp.mpf(str(eta_c)), mp.mpf(str(a_c))
                    mw = (meta - 1) * (mf**3)
                    mt = mw / (1 + mw)
                    ad00 = st1.k_dp_sph_mp(ma)
                    kd_p = (
                        (1 - mt) ** 2 * ad00
                        + 2 * (1 - mt) * mt * st1.k_dp_cross_closed_mp(ma, mf)
                        + (mt**2) * st1.k_dp_sph_mp(ma / mf) / mf
                    )

                    def mp_diff(ms: mp.mpf) -> mp.mpf:
                        ac00 = st1.a_csl_entry_closed_mp(ms, ma, mp.mpf(1), mp.mpf(1))
                        ac01 = st1.a_csl_entry_closed_mp(ms, ma, mp.mpf(1), mf)
                        ac11 = st1.a_csl_entry_closed_mp(ms, ma, mf, mf)
                        kc_p = (1 - mt) ** 2 * ac00 + 2 * (1 - mt) * mt * ac01 + (mt**2) * ac11
                        return (kc_p / kd_p) / (ac00 / ad00) - 1

                    r_mp = mp.findroot(mp_diff, mp.mpf(repr(r_sp)), tol=mp.mpf("1e-50"))
                    roots_float.append(float(r_mp))
                    roots_55d.append(mp.nstr(r_mp, 55))

        # Polish exact interior extremum between roots when root_count == 2
        extremum_s: float | None = None
        extremum_A: float | None = None
        if len(roots_float) == 2:
            s_mid = math.sqrt(roots_float[0] * roots_float[1])
            sign_ext = 1.0 if f_diff(s_mid) < 0.0 else -1.0
            opt_ext = optimize.minimize_scalar(
                lambda sv: sign_ext * (f_diff(float(sv)) + 1.0),
                bounds=(roots_float[0], roots_float[1]),
                method="bounded",
                options={"xatol": 1e-12, "maxiter": 250},
            )
            extremum_s = float(opt_ext.x)
            extremum_A = float(sign_ext * opt_ext.fun)

        # Sample smooth curve across s in [0.05, 50] for plotting
        s_curve = np.geomspace(0.05, 50.0, 140)
        a_curve = [float(f_diff(float(sv)) + 1.0) for sv in s_curve]
        results.append(
            {
                "label": label,
                "f": f_c,
                "eta": eta_c,
                "a": a_c,
                "root_count": len(roots_float),
                "crossing_s_roots": roots_float,
                "crossing_s_roots_55d": roots_55d,
                "extremum_between_roots_s": extremum_s,
                "extremum_between_roots_A": extremum_A,
                "min_A_on_scan": float(min(a_curve)),
                "max_A_on_scan": float(max(a_curve)),
                "curve_s": [float(sv) for sv in s_curve],
                "curve_A": a_curve,
            }
        )
    return results


def main() -> int:
    enforce_thread_caps(max_threads=2)
    t0 = time.perf_counter()

    q_nodes, q_weights = make_gl_q_grid(q_max=10.5, n_panels=28, order=32)
    f_grid = build_zoomed_f_grid()

    with stage_timeout(120, label="02_solve_benchmark_grid_and_55d_ce"):
        # 1. Benchmark 70-point audit grid across s in [0.2, 8.0] and a in [0.05, 2.5] at M = 100
        s_bench = [0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0]
        a_bench = [0.05, 0.2, 0.5, 1.0, 1.5, 2.0, 2.5]
        benchmark_scan = []
        max_eta1_err = 0.0
        min_gram_eig = float("inf")
        min_raw_disc = float("inf")
        for av in a_bench:
            for sv in s_bench:
                rec = global_2d_optimize_point(sv, av, 100.0, f_grid, q_nodes, q_weights)
                benchmark_scan.append(rec)
                min_gram_eig = min(min_gram_eig, rec["min_gram_eigenvalue_on_grid"])
                min_raw_disc = min(min_raw_disc, rec["min_unclamped_discriminant_on_grid"])
                ac_chk, ad_chk = gram_pair_gl(sv, av, 0.65, q_nodes, q_weights)
                max_eta1_err = max(max_eta1_err, abs(eval_A_from_grams(ac_chk, ad_chk, 0.65, 1.0) - 1.0))

        # 2. Certify 4 flagship strict 2D interior counterexamples to 55 decimal digits
        ce_specs = [
            ("CE1_s2p0_a0p2", 2.0, 0.2, 100.0),
            ("CE2_s2p5_a0p2", 2.5, 0.2, 100.0),
            ("CE3_s3p0_a0p2", 3.0, 0.2, 100.0),
            ("CE4_s2p5_a1p0", 2.5, 1.0, 100.0),
        ]
        ce_55d = []
        for ce_id, sv, av, mv in ce_specs:
            rec_sp = next(r for r in benchmark_scan if abs(r["s"] - sv) < 1e-12 and abs(r["a"] - av) < 1e-12)
            ce_55d.append(certify_counterexample_55d(ce_id, sv, av, mv, rec_sp, dps=58))

        # Additional dual-solver cross-checks across all regimes (GL vs SciPy adaptive quad vs 55d mpmath)
        max_gl_vs_scipy_diff = 0.0
        max_scipy_vs_mp55_diff = max(c["scipy_vs_mpmath55_abs_diff"] for c in ce_55d)
        for sv, av, fv, etav in [
            (0.2, 0.05, 0.85, 0.02),
            (0.5, 1.0, 0.994, 0.01),
            (2.0, 0.2, 0.65755565, 1.76304439),
            (4.0, 1.5, 0.50, 50.0),
            (8.0, 2.5, 0.30, 100.0),
        ]:
            a_gl = eval_A_direct_gl(sv, av, fv, etav, q_nodes, q_weights)
            a_sq = eval_A_direct_adaptive_scipy(sv, av, fv, etav)
            max_gl_vs_scipy_diff = max(max_gl_vs_scipy_diff, abs(a_gl - a_sq))
            with mp.workdps(58):
                a_mp = float(mpmath_55d_eval_A(mp.mpf(str(sv)), mp.mpf(str(av)), mp.mpf(str(fv)), mp.mpf(str(etav)), use_quad=False))
            max_scipy_vs_mp55_diff = max(max_scipy_vs_mp55_diff, abs(a_sq - a_mp))

    with stage_timeout(120, label="02_solve_phase_diagram_and_crossings"):
        # 3. Fine 2D (s, a) phase diagram (30 x 20 = 600 grid points) for smooth figure contours
        s_phase = np.linspace(0.2, 6.0, 30)
        a_phase = np.linspace(0.05, 2.5, 20)
        f_grid_phase = np.unique(
            np.concatenate(
                [
                    np.geomspace(1e-8, 0.05, 30),
                    np.linspace(0.05, 0.95, 91),
                    1.0 - np.geomspace(1e-8, 0.05, 35),
                ]
            )
        )
        gain_pct_grid = []
        regime_code_grid = []  # 0: extreme_shell, 1: interior_moderate_core, 2: extreme_core
        eta_star_grid = []
        f_star_grid = []
        a_star_grid = []
        for av in a_phase:
            row_gain, row_reg, row_eta, row_f, row_a = [], [], [], [], []
            for sv in s_phase:
                rec = global_2d_optimize_point(float(sv), float(av), 100.0, f_grid_phase, q_nodes, q_weights)
                row_gain.append(rec["interior_gain_over_extremes_pct"])
                code = (
                    1
                    if rec["strict_2d_counterexample"]
                    else (0 if rec["winning_regime"] == "extreme_shell" else 2)
                )
                row_reg.append(code)
                row_eta.append(rec["global_2d_optimum"]["eta"])
                row_f.append(rec["global_2d_optimum"]["f"])
                row_a.append(rec["global_2d_optimum"]["A"])
            gain_pct_grid.append(row_gain)
            regime_code_grid.append(row_reg)
            eta_star_grid.append(row_eta)
            f_star_grid.append(row_f)
            a_star_grid.append(row_a)

        # Also save a 2D (f, eta) landscape slice at CE2 (s = 2.5, a = 0.2) for Figure 1(a)
        f_land = np.linspace(0.04, 0.96, 75)
        eta_land = np.geomspace(0.01, 100.0, 81)
        A_landscape_ce2 = []
        rayleigh_curve_ce2 = []
        for fv in f_land:
            ac_l, ad_l = gram_pair_gl(2.5, 0.2, float(fv), q_nodes, q_weights)
            opt_l = exact_rayleigh_opt_eta(ac_l, ad_l, float(fv), 100.0)
            rayleigh_curve_ce2.append(
                {
                    "f": float(fv),
                    "eta_star": opt_l["eta_star"],
                    "A_star": opt_l["A_star"],
                    "A_lo": opt_l["A_lo"],
                    "A_hi": opt_l["A_hi"],
                }
            )
            A_landscape_ce2.append([eval_A_from_grams(ac_l, ad_l, float(fv), float(ev)) for ev in eta_land])

        # 4. Exact crossing manifolds (dense-core single crossing vs shell double crossing)
        crossing_loci = compute_crossing_loci(q_nodes, q_weights)

    strict_bench_count = sum(1 for r in benchmark_scan if r["strict_2d_counterexample"])
    strict_phase_count = sum(1 for row in regime_code_grid for c in row if c == 1)
    max_gain_bench = max(r["interior_gain_over_extremes_pct"] for r in benchmark_scan)

    assert min_gram_eig > 0.0, f"Non-positive float64 Gram eigenvalue detected: {min_gram_eig}"
    assert min_raw_disc > 0.0, f"Non-positive unclamped discriminant detected: {min_raw_disc}"
    assert max_scipy_vs_mp55_diff <= 1e-14, f"Dual-solver diff exceeded 1e-14: {max_scipy_vs_mp55_diff}"
    assert all(c["certified_55digit_strict_counterexample"] for c in ce_55d)

    elapsed = time.perf_counter() - t0
    payload = {
        "stream_id": "ws_17_coreshell_csl_dp_inversion",
        "stage": "02_solve",
        "elapsed_s": elapsed,
        "invariants_and_cross_checks": {
            "max_eta1_identity_error": max_eta1_err,
            "min_gram_eigenvalue_across_benchmark_grid": min_gram_eig,
            "min_unclamped_discriminant_across_benchmark_grid": min_raw_disc,
            "max_gl_vs_scipy_quad_diff": max_gl_vs_scipy_diff,
            "max_scipy_vs_mpmath55_diff": max_scipy_vs_mp55_diff,
            "max_ce_55d_closed_vs_fourier_diff": max(c["closed_vs_fourier_quad_55d_diff"] for c in ce_55d),
            "max_ce_55d_stationarity_grad_norm": max(c["stationarity_grad_norm"] for c in ce_55d),
        },
        "counterexample_55d_certificates": ce_55d,
        "benchmark_70pt_scan_summary": {
            "total_points": len(benchmark_scan),
            "strict_2d_counterexample_count": strict_bench_count,
            "interior_shell_counterexample_count": sum(
                1 for r in benchmark_scan if r["winning_regime"] == "interior_shell"
            ),
            "max_interior_gain_pct": max_gain_bench,
            "records": benchmark_scan,
        },
        "phase_diagram_600pt": {
            "s_grid": [float(x) for x in s_phase],
            "a_grid": [float(x) for x in a_phase],
            "M": 100.0,
            "strict_2d_counterexample_count": strict_phase_count,
            "total_points": len(s_phase) * len(a_phase),
            "interior_gain_pct_grid": gain_pct_grid,
            "regime_code_grid": regime_code_grid,
            "eta_star_grid": eta_star_grid,
            "f_star_grid": f_star_grid,
            "A_star_grid": a_star_grid,
        },
        "ce2_landscape_s2p5_a0p2": {
            "s": 2.5,
            "a": 0.2,
            "M": 100.0,
            "f_grid": [float(x) for x in f_land],
            "eta_grid": [float(x) for x in eta_land],
            "A_grid": A_landscape_ce2,
            "rayleigh_ridge": rayleigh_curve_ce2,
        },
        "crossing_loci_55d": crossing_loci,
    }

    out_path = HERE_DIR / "02_solve.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"[02_solve] PASS in {elapsed:.2f}s -> {out_path.name}")
    print(f"  Benchmark grid: {strict_bench_count}/{len(benchmark_scan)} strict 2D counterexamples (max gain +{max_gain_bench:.3f}%)")
    print(f"  Phase grid:     {strict_phase_count}/{len(s_phase)*len(a_phase)} strict 2D counterexamples")
    print(f"  Max SciPy vs 55d mpmath diff: {max_scipy_vs_mp55_diff:.2e}, GL vs SciPy diff: {max_gl_vs_scipy_diff:.2e}")
    for c in ce_55d:
        print(
            f"  {c['id']:14s}: f*={c['f_star_float']:.6f}, eta*={c['eta_star_float']:.6f}, "
            f"A*={c['A_star_float']:.8f} (+{c['interior_gain_over_extremes_pct']:.3f}% vs shell={c['sup_shell_extreme_55d_float']:.6f}, core={c['sup_core_extreme_55d_float']:.6f}) | "
            f"|grad|={c['stationarity_grad_norm']:.2e}, H_eig_max={c['hessian_max_eigenvalue']:.3f}"
        )
    for cl in crossing_loci:
        print(f"  Crossing {cl['label']:36s}: roots = {[round(x, 6) for x in cl['crossing_s_roots']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
