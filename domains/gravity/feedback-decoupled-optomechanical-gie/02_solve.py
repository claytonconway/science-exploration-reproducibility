#!/usr/bin/env python3
"""Stage 2 (WS-16): Dual-Solver CARE Recovery, Dense g_fb Sweep (N=4000 Whittle MC),
All-5-Settings GIE Rescue, and Independent Van Loan Time-Domain SDE Parity (N=64).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
from scipy import integrate, linalg, optimize, signal

HERE_DIR = Path(__file__).resolve().parent
ROOT = HERE_DIR if (HERE_DIR / "src" / "runtime_guard.py").is_file() else next((p for p in Path(__file__).resolve().parents if (p / "src" / "runtime_guard.py").is_file()), HERE_DIR)
sys.path.insert(0, str(ROOT))

from src.runtime_guard import enforce_thread_caps, stage_timeout

# Physical constants (exact SI 2019 / CODATA 2022)
HBAR = 1.054571817e-34
KB = 1.380649e-23
G_N = 6.67430e-11
C_LIGHT = 299792458.0

# Mirror & interferometer baseline parameters (arXiv:2612.06073)
MASS = 1.0e-3
RHO_GOLD = 2.0e4
H_CYL = (4.0 * MASS / (math.pi * RHO_GOLD)) ** (1.0 / 3.0)
R_CYL = 0.5 * H_CYL
L_SEP = 1.1 * H_CYL
D_GAP = L_SEP - H_CYL
LAMBDA_FORM = 1.034
OMEGA_0 = 2.0 * math.pi * 0.4e-3
GAMMA_0 = 2.0 * math.pi * 1.1e-19
T_ENV_0 = 1.0
OMEGA_C = 2.0 * math.pi * 2.818e14
ARM_ELL = 0.10
G_FB_BASE = 5.0e-3
OMEGA_FB_BASE = 10.0 * OMEGA_0
EPS_G = 4.0 * G_N * MASS * LAMBDA_FORM / (L_SEP**3 * OMEGA_0**2)
OMEGA_P = OMEGA_0
OMEGA_M = OMEGA_0 * math.sqrt(1.0 - EPS_G)


def quad_inf(fn, pts: list[float]) -> float:
    """Adaptive quadrature on [0, inf) split cleanly at finite breakpoints."""
    clean_pts = sorted({p for p in pts if p > 0.0 and math.isfinite(p)})
    w_hi = max(clean_pts) * 6.0 if clean_pts else 1.0
    v1, _ = integrate.quad(fn, 0.0, w_hi, points=clean_pts, epsabs=1e-13, epsrel=1e-11, limit=300)
    v2, _ = integrate.quad(fn, w_hi, np.inf, epsabs=1e-13, epsrel=1e-11, limit=200)
    return float(v1 + v2)


def mode_params(
    om: float,
    p_in: float,
    theta: float,
    *,
    t_env: float = T_ENV_0,
    eta_det: float = 1.0,
    extra_s_ww: float = 0.0,
) -> dict[str, float]:
    """Linearized optomechanical parameters for one normal mode."""
    alpha2 = 4.0 * OMEGA_C * p_in / (MASS * om * C_LIGHT**2)
    alpha = math.sqrt(alpha2)
    c_meas = math.sqrt(eta_det) * alpha * math.sin(theta)
    lam = c_meas**2
    l_th = math.sqrt(eta_det) * alpha * math.cos(theta)
    lam_th = c_meas * l_th
    n_th = KB * t_env / (HBAR * om)
    s_ww = 2.0 * GAMMA_0 * (2.0 * n_th + 1.0) + alpha2 + extra_s_ww
    return {
        "om": om,
        "gam": GAMMA_0,
        "alpha2": alpha2,
        "alpha": alpha,
        "c": c_meas,
        "lam": lam,
        "l_th": l_th,
        "lam_th": lam_th,
        "n_th": n_th,
        "s_ww": s_ww,
    }


def exact_theta_opt_plus(p_in: float, t_env: float = T_ENV_0) -> float:
    """Exact Eq. (9) GIE-enhancing homodyne angle theta_opt^+ (2612.06073)."""
    mp_tmp = mode_params(OMEGA_P, p_in, math.pi / 2.0, t_env=t_env)
    zeta_p = mp_tmp["s_ww"] / OMEGA_P
    return (-0.5 * math.atan(2.0 / zeta_p)) % math.pi


def get_settings() -> dict[str, tuple[float, float]]:
    """All 5 representative Hatakeyama (2612.06073) settings with exact theta_opt^+."""
    return {
        "P30": (30.0e-9, math.pi / 2.0),
        "P60": (60.0e-9, math.pi / 2.0),
        "Q60": (60.0e-9, math.pi / 4.0),
        "O60": (60.0e-9, exact_theta_opt_plus(60.0e-9)),
        "O500": (500.0e-9, exact_theta_opt_plus(500.0e-9)),
    }


def solve_riccati_analytic(mpars: dict[str, float]) -> dict[str, float]:
    """Closed-form stabilizing CARE solution (2612.06073 Eqs. (B5)--(B6))."""
    om = mpars["om"]
    gam = mpars["gam"]
    lam = mpars["lam"]
    lam_th = mpars["lam_th"]
    s_ww = mpars["s_ww"]
    w_th = (om**2 * (om * (om + 2.0 * lam_th) + s_ww * lam)) ** 0.25
    g_th = math.sqrt(gam**2 - 2.0 * om * (om + lam_th) + 2.0 * w_th**2)
    vqq = (g_th - gam) / lam
    vqp = (g_th - gam) ** 2 / (2.0 * om * lam)
    vpp = vqq * (w_th**2 / om**2 - gam * (g_th - gam) / (2.0 * om**2))
    det_v = vqq * vpp - vqp**2
    return {
        "w_th": w_th,
        "g_th": g_th,
        "Vqq": vqq,
        "Vpp": vpp,
        "Vqp": vqp,
        "detV": det_v,
    }


def solve_riccati_scipy(mpars: dict[str, float]) -> tuple[np.ndarray, float]:
    """Independent CARE solver via scipy.linalg.solve_continuous_are (un-clamped residual)."""
    om = mpars["om"]
    gam = mpars["gam"]
    c = mpars["c"]
    l_th = mpars["l_th"]
    s_ww = mpars["s_ww"]
    A = np.array([[0.0, om], [-om, -gam]], dtype=float)
    C = np.array([[c, 0.0]], dtype=float)
    N = np.array([[0.0, 0.0], [0.0, s_ww]], dtype=float)
    L = np.array([[0.0], [l_th]], dtype=float)
    M = np.array([[1.0]], dtype=float)
    A_eff = A - L @ C
    Q_eff = N - L @ L.T
    V = linalg.solve_continuous_are(A_eff.T, C.T, Q_eff, M)
    K = V @ C.T + L
    res = A @ V + V @ A.T + N - K @ K.T
    return V, float(linalg.norm(res, ord="fro"))


def solve_riccati_mpmath(mpars: dict[str, float], dps: int = 55) -> dict[str, float]:
    """55-digit mpmath CARE oracle + un-clamped Frobenius residual (recomputing lam, lam_th at 55 digits)."""
    with mp.workdps(dps):
        om = mp.mpf(repr(mpars["om"]))
        gam = mp.mpf(repr(mpars["gam"]))
        c = mp.mpf(repr(mpars["c"]))
        l_th = mp.mpf(repr(mpars["l_th"]))
        s_ww = mp.mpf(repr(mpars["s_ww"]))
        lam = c**2
        lam_th = c * l_th
        w_th = mp.power(om**2 * (om * (om + 2 * lam_th) + s_ww * lam), mp.mpf("0.25"))
        g_th = mp.sqrt(gam**2 - 2 * om * (om + lam_th) + 2 * w_th**2)
        vqq = (g_th - gam) / lam
        vqp = (g_th - gam) ** 2 / (2 * om * lam)
        vpp = vqq * (w_th**2 / om**2 - gam * (g_th - gam) / (2 * om**2))
        det_v = vqq * vpp - vqp**2
        r1 = 2 * om * vqp - lam * vqq**2
        r2 = om * (vpp - vqq) - gam * vqp - (lam * vqp + lam_th) * vqq
        r3 = -2 * om * vqp - 2 * gam * vpp + s_ww - (c * vqp + l_th) ** 2
        res_frob = mp.sqrt(r1**2 + 2 * r2**2 + r3**2)
        return {
            "Vqq": float(vqq),
            "Vpp": float(vpp),
            "Vqp": float(vqp),
            "detV": float(det_v),
            "riccati_residual": float(res_frob),
        }


def two_mirror_invariants(
    vp: tuple[float, float, float],
    vm: tuple[float, float, float],
    om_p: float,
    om_m: float,
) -> dict[str, float]:
    """Exact two-mirror symplectic invariants (un-clamped det_p, det_m, beta)."""
    vqq_p, vpp_p, vqp_p = vp
    vqq_m, vpp_m, vqp_m = vm
    det_p = vqq_p * vpp_p - vqp_p**2
    det_m = vqq_m * vpp_m - vqp_m**2
    det_v = det_p * det_m
    sigma = (om_m / om_p) * vqq_p * vpp_m + (om_p / om_m) * vpp_p * vqq_m - 2.0 * vqp_p * vqp_m
    beta = sigma - det_v
    disc = sigma * sigma - 4.0 * det_v
    if disc >= 0.0 and det_p >= 1.0 and det_m >= 1.0:
        nu_tilde_sq = 0.5 * (sigma - math.sqrt(disc))
        nu_tilde = math.sqrt(nu_tilde_sq) if nu_tilde_sq > 0.0 else float("nan")
        en = max(0.0, -math.log2(nu_tilde)) if (math.isfinite(nu_tilde) and nu_tilde > 0.0) else 0.0
    else:
        nu_tilde = float("nan")
        en = 0.0
    return {
        "det_p": det_p,
        "det_m": det_m,
        "det_V": det_v,
        "Sigma": sigma,
        "beta": beta,
        "nu_tilde_minus": nu_tilde if math.isfinite(nu_tilde) else -1.0,
        "E_N": en,
    }


def spectral_kernels_and_bartlett(
    mpars: dict[str, float],
    ric: dict[str, float],
    g_fb_true: float,
    w_fb: float,
    *,
    g_fb_model: float | None = None,
    tau_delay: float = 0.0,
    estimator: str = "exact_decoupled",
    t_meas: float = 3.0e6,
) -> dict[str, Any]:
    """Exact pole-free reconstruction V_hat, 3x3 Bartlett covariance Sigma,
    exact Jensen determinant bias, and exact Gaussian Isserlis determinant std."""
    if g_fb_model is None:
        g_fb_model = g_fb_true
    om = mpars["om"]
    gam = mpars["gam"]
    c = mpars["c"]
    l_th = mpars["l_th"]
    s_ww = mpars["s_ww"]
    w_th = ric["w_th"]
    g_th = ric["g_th"]

    # Pure operational pole-cancelled Gamma=0 filter prefactors (Theorem 1.2, zero model-rescaling):
    pref_q = 2.0 * (g_th**2) / (c**2)
    pref_p = 2.0 * (g_th**2) * (w_th**4) / (c**2 * om**2)

    def eval_integrands(w: float) -> tuple[float, float, float]:
        gfb_t = ((-1j * w * g_fb_true * w_fb) / (w_fb - 1j * w)) * np.exp(1j * w * tau_delay)
        d_open = om**2 - w**2 - 1j * w * gam
        d_cl_t = d_open + om * gfb_t
        fp = w_th**2 - 1j * g_th * w - w**2
        fp_sq = float(abs(fp) ** 2)
        d_cl_t_sq = float(abs(d_cl_t) ** 2)
        # Exact spectral factorization: S_II_true = |F'(w)|^2 / |D_cl_true(w)|^2
        s_ii_t = fp_sq / d_cl_t_sq

        gfb_m = (-1j * w * g_fb_model * w_fb) / (w_fb - 1j * w)
        d_cl_m = d_open + om * gfb_m
        hq_cl = (w_th**2 - om**2 - 1j * w * (g_th - gam) - om * gfb_m) / (c * fp)
        hp_cl = ((g_th - gam - 1j * w) * hq_cl - (g_th - gam) / c) / om

        if estimator == "naive":
            hq_r = (hq_cl - np.conj(hq_cl)) / math.sqrt(2.0)
            hp_r = (hp_cl + np.conj(hp_cl)) / math.sqrt(2.0)
            i_qq = float(abs(hq_r) ** 2 * s_ii_t)
            i_pp = float(abs(hp_r) ** 2 * s_ii_t)
        elif estimator == "exact_decoupled":
            # Pole-free exact filter: |H_q^exact|^2 * S_II_true = pref_q * w^2 / |F'|^2 * |D_cl_m / D_cl_t|^2
            ratio_sq = 1.0 if (g_fb_true == g_fb_model and tau_delay == 0.0) else float(abs(d_cl_m) ** 2 / d_cl_t_sq)
            i_qq = (pref_q * (w**2) / fp_sq) * ratio_sq
            i_pp = (pref_p / fp_sq) * ratio_sq
        else:
            raise ValueError(f"Unknown estimator {estimator!r}")

        i_qp = float(-np.real(hq_cl * np.conj(hp_cl)) * s_ii_t)
        return i_qq, i_pp, i_qp

    pts = [om, w_th, w_fb, 10.0 * w_th]
    vqq_h = quad_inf(lambda w: eval_integrands(w)[0] / math.pi, pts)
    vpp_h = quad_inf(lambda w: eval_integrands(w)[1] / math.pi, pts)
    vqp_h = quad_inf(lambda w: eval_integrands(w)[2] / math.pi, pts)
    det_h = vqq_h * vpp_h - vqp_h**2

    C = np.zeros((3, 3), dtype=float)
    for i in range(3):
        for j in range(i, 3):
            val = quad_inf(lambda w: (2.0 / t_meas) * eval_integrands(w)[i] * eval_integrands(w)[j] / math.pi, pts)
            C[i, j] = C[j, i] = val

    gvec = np.array([vpp_h, vqq_h, -2.0 * vqp_h], dtype=float)
    lin_var = float(gvec @ C @ gvec)
    # Exact Gaussian Isserlis quadratic variance (proved in Stage 1 Theorem 2):
    quad_var = float(C[0, 0] * C[1, 1] + C[0, 1] ** 2 + 2.0 * C[2, 2] ** 2 - 4.0 * C[0, 2] * C[1, 2])
    sig_det = math.sqrt(max(0.0, lin_var + quad_var))
    sig_det_lin = math.sqrt(max(0.0, lin_var))

    lin_var_oracle = float(gvec[:2] @ C[:2, :2] @ gvec[:2])
    quad_var_oracle = float(C[0, 0] * C[1, 1] + C[0, 1] ** 2)
    sig_det_oracle_qp = math.sqrt(max(0.0, lin_var_oracle + quad_var_oracle))
    sig_det_lin_oracle = math.sqrt(max(0.0, lin_var_oracle))

    jensen_det_bias = float(C[0, 1] - C[2, 2])
    rho_qq_qp = float(C[0, 2] / math.sqrt(max(1e-30, C[0, 0] * C[2, 2])))
    rho_pp_qp = float(C[1, 2] / math.sqrt(max(1e-30, C[1, 1] * C[2, 2])))
    # Correlation between U = Vpp*Vqq_hat + Vqq*Vpp_hat and Vqp_hat:
    cov_u_qp = vpp_h * C[0, 2] + vqq_h * C[1, 2]
    rho_u_qp = float(cov_u_qp / math.sqrt(max(1e-30, lin_var_oracle * C[2, 2])))
    oracle_thresh = float(abs(vqp_h) * math.sqrt(max(0.0, C[2, 2])) / max(1e-30, sig_det_lin_oracle))

    return {
        "Vqq_hat": vqq_h,
        "Vpp_hat": vpp_h,
        "Vqp_hat": vqp_h,
        "det_hat": det_h,
        "expected_det_finite_T": det_h + jensen_det_bias,
        "jensen_det_bias": jensen_det_bias,
        "bias_qq": vqq_h - ric["Vqq"],
        "bias_pp": vpp_h - ric["Vpp"],
        "bias_qp": vqp_h - ric["Vqp"],
        "bias_det": det_h - ric["detV"],
        "C_bartlett": C.tolist(),
        "rsd_pct": [
            100.0 * math.sqrt(max(0.0, C[0, 0])) / abs(vqq_h),
            100.0 * math.sqrt(max(0.0, C[1, 1])) / abs(vpp_h),
            100.0 * math.sqrt(max(0.0, C[2, 2])) / max(1e-12, abs(vqp_h)),
        ],
        "sig_qp": math.sqrt(max(0.0, C[2, 2])),
        "sig_det": sig_det,
        "sig_det_lin": sig_det_lin,
        "sig_det_oracle_qp": sig_det_oracle_qp,
        "sig_det_lin_oracle": sig_det_lin_oracle,
        "rho_qq_qp": rho_qq_qp,
        "rho_pp_qp": rho_pp_qp,
        "rho_U_qp": rho_u_qp,
        "oracle_beating_threshold": oracle_thresh,
        "beats_oracle_linear": bool(lin_var < lin_var_oracle),
        "beats_oracle_total": bool(sig_det < sig_det_oracle_qp),
    }


def whittle_monte_carlo_detection(
    mpars_p: dict[str, float],
    ric_p: dict[str, float],
    mpars_m: dict[str, float],
    ric_m: dict[str, float],
    g_fb_true: float,
    w_fb: float,
    *,
    g_fb_model: float | None = None,
    tau_delay: float = 0.0,
    estimator: str = "exact_decoupled",
    t_meas: float = 3.0e6,
    n_trials: int = 4000,
    seed: int = 20261206,
    ref_beta_true: float | None = None,
    return_det_samples: bool = False,
) -> dict[str, Any]:
    """Exact non-Gaussian Whittle periodogram Monte Carlo (Exp(1)/Gamma(m_k, 1/m_k) bins).

    No Gaussian approximation on det(V) or beta(V); zero clamping of unphysical states.
    Also evaluates the oracle Exact-V_qp diagnostic on the exact same draws.
    """
    if g_fb_model is None:
        g_fb_model = g_fb_true
    rng = np.random.default_rng(seed)

    def build_integrand_grid(mpars: dict[str, float], ric: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
        om = mpars["om"]
        gam = mpars["gam"]
        c = mpars["c"]
        w_th = ric["w_th"]
        g_th = ric["g_th"]
        # Pure operational pole-cancelled Gamma=0 filter prefactors (Theorem 1.2)
        pref_q = 2.0 * (g_th**2) / (c**2)
        pref_p = 2.0 * (g_th**2) * (w_th**4) / (c**2 * om**2)

        dw0 = 2.0 * math.pi / t_meas
        # Exact discrete Fourier modes of a real stationary Gaussian record of length T:
        # k = 0 (DC) has half-bin [0, 0.5*dw0] with S_hat(0)/S_true(0) ~ chi^2_1 = Gamma(0.5, 2.0);
        # k >= 1 have bins [(k-0.5)*dw0, (k+0.5)*dw0] grouped in m_k >= 1 modes ~ Gamma(m_k, 1/m_k).
        edges = [0.5 * dw0]
        w_cur = 0.5 * dw0
        w_max = 1200.0 * max(w_th, w_fb) * max(1.0, g_fb_true, g_fb_model)
        while w_cur < w_max:
            dist_res = abs(w_cur - om)
            if dist_res < max(8.0 * g_fb_true * om, 0.12 * om):
                m_k = 1
            elif w_cur < 12.0 * w_th:
                m_k = max(1, int(round(0.005 * w_cur / dw0)))
            else:
                m_k = max(1, int(round(0.015 * w_cur / dw0)))
            w_next = w_cur + m_k * dw0
            edges.append(w_next)
            w_cur = w_next
        edges_arr = np.asarray(edges, dtype=float)
        w_cut = float(edges_arr[-1])
        bin_lo = np.concatenate(([0.0], edges_arr[:-1]))
        bin_hi = np.concatenate(([0.5 * dw0], edges_arr[1:]))
        dw = bin_hi - bin_lo
        m_counts = np.concatenate(([0.5], np.maximum(1.0, np.round(np.diff(edges_arr) / dw0))))

        # 3-point Gauss-Legendre quadrature over each bin [bin_lo, bin_hi] -> exact bin mean to < 1e-10!
        gl_x = np.array([-math.sqrt(0.6), 0.0, math.sqrt(0.6)], dtype=float)
        gl_w = np.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0], dtype=float)
        w_pts = 0.5 * (bin_lo[:, None] + bin_hi[:, None]) + 0.5 * dw[:, None] * gl_x[None, :]

        gfb_t = ((-1j * w_pts * g_fb_true * w_fb) / (w_fb - 1j * w_pts)) * np.exp(1j * w_pts * tau_delay)
        d_open = om**2 - w_pts**2 - 1j * w_pts * gam
        d_cl_t = d_open + om * gfb_t
        fp = w_th**2 - 1j * g_th * w_pts - w_pts**2
        fp_sq = np.abs(fp) ** 2
        d_cl_t_sq = np.abs(d_cl_t) ** 2
        s_ii_t = fp_sq / d_cl_t_sq

        gfb_m = (-1j * w_pts * g_fb_model * w_fb) / (w_fb - 1j * w_pts)
        d_cl_m = d_open + om * gfb_m
        hq_cl = (w_th**2 - om**2 - 1j * w_pts * (g_th - gam) - om * gfb_m) / (c * fp)
        hp_cl = ((g_th - gam - 1j * w_pts) * hq_cl - (g_th - gam) / c) / om

        if estimator == "naive":
            hq_r = (hq_cl - np.conj(hq_cl)) / math.sqrt(2.0)
            hp_r = (hp_cl + np.conj(hp_cl)) / math.sqrt(2.0)
            i_qq_pts = np.abs(hq_r) ** 2 * s_ii_t
            i_pp_pts = np.abs(hp_r) ** 2 * s_ii_t
        else:
            ratio_sq = 1.0 if (g_fb_true == g_fb_model and tau_delay == 0.0) else (np.abs(d_cl_m) ** 2 / d_cl_t_sq)
            i_qq_pts = (pref_q * (w_pts**2) / fp_sq) * ratio_sq
            i_pp_pts = (pref_p / fp_sq) * ratio_sq

        i_qp_pts = -np.real(hq_cl * np.conj(hp_cl)) * s_ii_t
        w_qq = (i_qq_pts @ gl_w) * dw / math.pi
        w_pp = (i_pp_pts @ gl_w) * dw / math.pi
        w_qp = (i_qp_pts @ gl_w) * dw / math.pi

        # Exact deterministic UV tail above w_cut (eliminates O(1e-3) UV cutoff bias on det V^-)
        def uv_fn(wv: float, idx: int) -> float:
            gf_t = ((-1j * wv * g_fb_true * w_fb) / (w_fb - 1j * wv)) * np.exp(1j * wv * tau_delay)
            d_o = om**2 - wv**2 - 1j * wv * gam
            d_ct = d_o + om * gf_t
            fp_v = w_th**2 - 1j * g_th * wv - wv**2
            fp_v2 = float(abs(fp_v) ** 2)
            d_ct2 = float(abs(d_ct) ** 2)
            s_t = fp_v2 / d_ct2
            gf_m = (-1j * wv * g_fb_model * w_fb) / (w_fb - 1j * wv)
            d_cm = d_o + om * gf_m
            hqc = (w_th**2 - om**2 - 1j * wv * (g_th - gam) - om * gf_m) / (c * fp_v)
            hpc = ((g_th - gam - 1j * wv) * hqc - (g_th - gam) / c) / om
            if idx == 2:
                return float(-np.real(hqc * np.conj(hpc)) * s_t / math.pi)
            if estimator == "naive":
                if idx == 0:
                    return float(abs((hqc - np.conj(hqc)) / math.sqrt(2.0)) ** 2 * s_t / math.pi)
                return float(abs((hpc + np.conj(hpc)) / math.sqrt(2.0)) ** 2 * s_t / math.pi)
            rsq = 1.0 if (g_fb_true == g_fb_model and tau_delay == 0.0) else float(abs(d_cm) ** 2 / d_ct2)
            if idx == 0:
                return float((pref_q * (wv**2) / fp_v2) * rsq / math.pi)
            return float((pref_p / fp_v2) * rsq / math.pi)

        t_qq, _ = integrate.quad(lambda wv: uv_fn(wv, 0), w_cut, np.inf, epsabs=1e-13, epsrel=1e-10, limit=150)
        t_pp, _ = integrate.quad(lambda wv: uv_fn(wv, 1), w_cut, np.inf, epsabs=1e-13, epsrel=1e-10, limit=150)
        t_qp, _ = integrate.quad(lambda wv: uv_fn(wv, 2), w_cut, np.inf, epsabs=1e-13, epsrel=1e-10, limit=150)
        return m_counts, w_qq, w_pp, w_qp, (float(t_qq), float(t_pp), float(t_qp))

    def sample_mode(mpars: dict[str, float], ric: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        m_counts, w_qq, w_pp, w_qp, (t_qq, t_pp, t_qp) = build_integrand_grid(mpars, ric)
        n_bins = len(m_counts)
        vqq_s = np.empty(n_trials, dtype=float)
        vpp_s = np.empty(n_trials, dtype=float)
        vqp_s = np.empty(n_trials, dtype=float)
        batch = 400
        for start in range(0, n_trials, batch):
            end = min(n_trials, start + batch)
            bs = end - start
            draws = rng.gamma(shape=m_counts[None, :], scale=1.0 / m_counts[None, :], size=(bs, n_bins))
            vqq_s[start:end] = draws @ w_qq + t_qq
            vpp_s[start:end] = draws @ w_pp + t_pp
            vqp_s[start:end] = draws @ w_qp + t_qp

        # Exact non-Gaussian Gamma(m_k, 1/m_k) cumulant variance for det(V_hat) (P1-4):
        # kappa_2 = 1/m_k, kappa_3 = 2/m_k^2, kappa_4 = 6/m_k^3
        eq = float(np.sum(w_qq) + t_qq)
        ep = float(np.sum(w_pp) + t_pp)
        ec = float(np.sum(w_qp) + t_qp)
        k2 = 1.0 / m_counts
        k3 = 2.0 / (m_counts**2)
        k4 = 6.0 / (m_counts**3)
        c00 = float(np.sum((w_qq**2) * k2))
        c11 = float(np.sum((w_pp**2) * k2))
        c22 = float(np.sum((w_qp**2) * k2))
        c01 = float(np.sum(w_qq * w_pp * k2))
        c02 = float(np.sum(w_qq * w_qp * k2))
        c12 = float(np.sum(w_pp * w_qp * k2))
        ell = ep * w_qq + eq * w_pp - 2.0 * ec * w_qp
        q_diag = w_qq * w_pp - w_qp**2
        var_lin = float(np.sum((ell**2) * k2))
        var_quad_gauss = c00 * c11 + c01**2 + 2.0 * c22**2 - 4.0 * c02 * c12
        cov_lq_ng = float(np.sum(ell * q_diag * k3))
        var_q_k4_ng = float(np.sum((q_diag**2) * k4))
        sig_det_exact_ng = math.sqrt(max(0.0, var_lin + var_quad_gauss + 2.0 * cov_lq_ng + var_q_k4_ng))
        exp_det_err = abs((eq * ep - ec**2) - ric["detV"])
        return vqq_s, vpp_s, vqp_s, sig_det_exact_ng, exp_det_err

    q_p, p_p, c_p, _, _ = sample_mode(mpars_p, ric_p)
    q_m, p_m, c_m, sig_det_m_ng_exact, exp_det_m_err = sample_mode(mpars_m, ric_m)

    det_p = q_p * p_p - c_p**2
    det_m = q_m * p_m - c_m**2
    phys = (q_p > 0.0) & (p_p > 0.0) & (q_m > 0.0) & (p_m > 0.0) & (det_p >= 1.0) & (det_m >= 1.0)
    phys_m = (q_m > 0.0) & (p_m > 0.0) & (det_m >= 1.0)

    om_p, om_m = mpars_p["om"], mpars_m["om"]
    sigma = (om_m / om_p) * q_p * p_m + (om_p / om_m) * p_p * q_m - 2.0 * c_p * c_m
    beta = sigma - det_p * det_m

    # Oracle Exact-V_qp diagnostic on exact same draws
    det_p_orc = q_p * p_p - ric_p["Vqp"] ** 2
    det_m_orc = q_m * p_m - ric_m["Vqp"] ** 2
    phys_orc = (q_p > 0.0) & (p_p > 0.0) & (q_m > 0.0) & (p_m > 0.0) & (det_p_orc >= 1.0) & (det_m_orc >= 1.0)
    sigma_orc = (om_m / om_p) * q_p * p_m + (om_p / om_m) * p_p * q_m - 2.0 * ric_p["Vqp"] * ric_m["Vqp"]
    beta_orc = sigma_orc - det_p_orc * det_m_orc

    if ref_beta_true is None:
        true_inv = two_mirror_invariants(
            (ric_p["Vqq"], ric_p["Vpp"], ric_p["Vqp"]),
            (ric_m["Vqq"], ric_m["Vpp"], ric_m["Vqp"]),
            om_p,
            om_m,
        )
        ref_beta_true = true_inv["beta"]

    delta_beta = max(0.0, ref_beta_true - 1.0)
    gie_ent = phys & (beta > 1.0)
    gie_win = phys & (beta > 1.0) & (beta < 1.0 + 2.0 * delta_beta)
    gie_orc_win = phys_orc & (beta_orc > 1.0) & (beta_orc < 1.0 + 2.0 * delta_beta)

    rho_emp_qq_qp = float(np.corrcoef(q_m, c_m)[0, 1])

    out: dict[str, Any] = {
        "n_trials": int(n_trials),
        "phys_pct": 100.0 * float(np.mean(phys)),
        "phys_minus_pct": 100.0 * float(np.mean(phys_m)),
        "unphys_minus_pct": 100.0 * float(np.mean(~phys_m)),
        "gie_window_pct": 100.0 * float(np.mean(gie_win)),
        "gie_any_entangled_pct": 100.0 * float(np.mean(gie_ent)),
        "oracle_exact_qp_gie_window_pct": 100.0 * float(np.mean(gie_orc_win)),
        "oracle_exact_qp_phys_pct": 100.0 * float(np.mean(phys_orc)),
        "mean_Vqq_m": float(np.mean(q_m)),
        "mean_Vpp_m": float(np.mean(p_m)),
        "mean_Vqp_m": float(np.mean(c_m)),
        "std_Vqp_m": float(np.std(c_m, ddof=1)),
        "mean_det_m": float(np.mean(det_m)),
        "std_det_m": float(np.std(det_m, ddof=1)),
        "sig_det_m_nongaussian_cumulant_exact": sig_det_m_ng_exact,
        "grid_exp_det_m_abs_err": exp_det_m_err,
        "std_det_m_oracle_qp": float(np.std(det_m_orc, ddof=1)),
        "rho_emp_qq_qp_m": rho_emp_qq_qp,
        "mean_beta": float(np.mean(beta)),
        "std_beta": float(np.std(beta, ddof=1)),
    }
    if return_det_samples:
        out["det_m_samples"] = det_m
    return out


def time_domain_sde_verification(
    mpars: dict[str, float],
    ric: dict[str, float],
    g_fb: float,
    w_fb: float,
    *,
    t_meas: float = 3.0e6,
    t_burn: float = 1.0e5,
    dt: float = 2.0,
    n_trials: int = 64,
    batch_size: int = 32,
    seed: int = 99123,
) -> dict[str, Any]:
    """Independent Van Loan exact-exponential 3-state SDE verification (N=64 trajectories).

    Compares on identical trajectories:
      1. welch_short_detrend_const: Welch Hann (nperseg=16384, detrend='constant') -> quantifies DC-notch bias on V_pp.
      2. welch_long_detrend_const: Welch Hann (nperseg=262144, detrend='constant').
      3. welch_long_nodetrend: Welch Hann (nperseg=262144, detrend=False) -> preserves w -> 0 bin.
      4. full_periodogram_boxcar: Full-record unwindowed (ENBW=1.0) periodogram (detrend=False) -> exact 1.0x Bartlett parity.
    """
    om = mpars["om"]
    gam = mpars["gam"]
    c = mpars["c"]
    l_th = mpars["l_th"]
    s_ww = mpars["s_ww"]
    w_th = ric["w_th"]
    g_th = ric["g_th"]
    k_fb = g_fb * w_fb / c

    A3 = np.array(
        [
            [0.0, om, 0.0],
            [-(om + k_fb * c), -gam, k_fb * w_fb],
            [c, 0.0, -w_fb],
        ],
        dtype=float,
    )
    B3 = np.array([[0.0, 0.0], [1.0, -k_fb], [0.0, 1.0]], dtype=float)
    Q_wv = np.array([[s_ww, l_th], [l_th, 1.0]], dtype=float)

    A4 = np.zeros((4, 4), dtype=float)
    A4[:3, :3] = A3
    A4[3, 0] = c
    B4 = np.zeros((4, 2), dtype=float)
    B4[:3, :] = B3
    B4[3, 1] = 1.0
    G4 = B4 @ Q_wv @ B4.T

    M8 = np.zeros((8, 8), dtype=float)
    M8[:4, :4] = -A4
    M8[:4, 4:] = G4
    M8[4:, 4:] = A4.T
    E8 = linalg.expm(M8 * dt)
    Phi4 = E8[4:, 4:].T
    Qd4 = Phi4 @ E8[:4, 4:]
    Qd4 = 0.5 * (Qd4 + Qd4.T)
    eigvals, eigvecs = linalg.eigh(Qd4)
    min_qd_eig = float(np.min(eigvals))
    eigvals_pos = np.maximum(eigvals, 0.0)
    L4 = eigvecs @ np.diag(np.sqrt(eigvals_pos))

    Phi3 = Phi4[:3, :3]
    Phi_yx = Phi4[3, :3]

    n_burn = int(round(t_burn / dt))
    n_keep = int(round(t_meas / dt))
    n_tot = n_burn + n_keep
    nperseg_short = 1 << 14  # 16384 samples = 3.28e4 s (exposes DC-notch bias under detrend='constant')
    nperseg_long = 1 << 18   # 262144 samples = 5.24e5 s

    # Pure operational pole-cancelled Gamma=0 filter prefactors (Theorem 1.2, zero model-rescaling):
    pref_q = 2.0 * (g_th**2) / (c**2)
    pref_p = 2.0 * (g_th**2) * (w_th**4) / (c**2 * om**2)

    def make_kernels(n_fft: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        freqs_hz = np.fft.rfftfreq(n_fft, d=dt)
        w = 2.0 * math.pi * freqs_hz
        gfb_m = (-1j * w * g_fb * w_fb) / (w_fb - 1j * w)
        d_open = om**2 - w**2 - 1j * w * gam
        d_cl = d_open + om * gfb_m
        fp = w_th**2 - 1j * g_th * w - w**2
        fp_sq = np.abs(fp) ** 2
        d_cl_sq = np.abs(d_cl) ** 2
        # Pole-free exact kernels K_qq, K_pp! (Zero 0/0 singularity at w == om!)
        k_qq = pref_q * (w**2) * d_cl_sq / (fp_sq**2)
        k_pp = pref_p * d_cl_sq / (fp_sq**2)
        hq_cl = (w_th**2 - om**2 - 1j * w * (g_th - gam) - om * gfb_m) / (c * fp)
        hp_cl = ((g_th - gam - 1j * w) * hq_cl - (g_th - gam) / c) / om
        k_qp = -np.real(hq_cl * np.conj(hp_cl))
        # Unit weights: scipy.signal.welch(return_onesided=True) and our boxcar PSD already apply
        # the 0.5 endpoint factor at DC (k=0) and Nyquist (k=N/2), satisfying discrete Parseval sum(Pxx)*df = Var!
        df = float(freqs_hz[1] - freqs_hz[0])
        return k_qq, k_pp, k_qp, freqs_hz, df

    kq_ws, kp_ws, kc_ws, _, df_ws = make_kernels(nperseg_short)
    kq_w, kp_w, kc_w, _, df_w = make_kernels(nperseg_long)
    kq_f, kp_f, kc_f, _, df_f = make_kernels(n_keep)

    # Exact deterministic high-frequency analytical tail above Nyquist (w > pi/dt)
    w_nyq = math.pi / dt

    def tail_int(idx: int) -> float:
        def fn(wv: float) -> float:
            gfb_v = (-1j * wv * g_fb * w_fb) / (w_fb - 1j * wv)
            d_c = (om**2 - wv**2 - 1j * wv * gam) + om * gfb_v
            fp_v = w_th**2 - 1j * g_th * wv - wv**2
            fp_sq = float(abs(fp_v) ** 2)
            s_t = fp_sq / float(abs(d_c) ** 2)
            if idx == 0:
                return (pref_q * (wv**2) / fp_sq) / math.pi
            if idx == 1:
                return (pref_p / fp_sq) / math.pi
            hqc = (w_th**2 - om**2 - 1j * wv * (g_th - gam) - om * gfb_v) / (c * fp_v)
            hpc = ((g_th - gam - 1j * wv) * hqc - (g_th - gam) / c) / om
            return float(-np.real(hqc * np.conj(hpc)) * s_t / math.pi)

        val, _ = integrate.quad(fn, w_nyq, np.inf, epsabs=1e-12, epsrel=1e-10, limit=200)
        return float(val)

    tail_qq, tail_pp, tail_qp = tail_int(0), tail_int(1), tail_int(2)

    rng = np.random.default_rng(seed)
    res_storage: dict[str, dict[str, list[float]]] = {
        mode: {"qq": [], "pp": [], "qp": []}
        for mode in ("welch_short_detrend_const", "welch_long_detrend_const", "welch_long_nodetrend", "full_periodogram_boxcar")
    }

    boxcar_scale = 2.0 / ((1.0 / dt) * float(n_keep))

    inv_dt = 1.0 / dt
    n_done = 0
    parseval_max_rel_err = 0.0
    while n_done < n_trials:
        bs = min(batch_size, n_trials - n_done)
        X = np.zeros((3, bs), dtype=float)
        I_rec = np.empty((bs, n_keep), dtype=float)
        for k in range(n_tot):
            z = rng.standard_normal((4, bs))
            noise = L4 @ z
            y_inc = Phi_yx @ X + noise[3]
            X = Phi3 @ X + noise[:3]
            if k >= n_burn:
                I_rec[:, k - n_burn] = y_inc * inv_dt

        # 1. Short Welch detrend='constant' (nperseg=16384 -> quantifies severe DC-notch bias on V_pp)
        _, pxx_sdc = signal.welch(
            I_rec, fs=inv_dt, window="hann", nperseg=nperseg_short, noverlap=nperseg_short // 2,
            detrend="constant", return_onesided=True, scaling="density", axis=1
        )
        res_storage["welch_short_detrend_const"]["qq"].extend(((pxx_sdc @ kq_ws) * df_ws + tail_qq).tolist())
        res_storage["welch_short_detrend_const"]["pp"].extend(((pxx_sdc @ kp_ws) * df_ws + tail_pp).tolist())
        res_storage["welch_short_detrend_const"]["qp"].extend(((pxx_sdc @ kc_ws) * df_ws + tail_qp).tolist())

        # 2. Long Welch detrend='constant' (nperseg=262144)
        _, pxx_dc = signal.welch(
            I_rec, fs=inv_dt, window="hann", nperseg=nperseg_long, noverlap=nperseg_long // 2,
            detrend="constant", return_onesided=True, scaling="density", axis=1
        )
        res_storage["welch_long_detrend_const"]["qq"].extend(((pxx_dc @ kq_w) * df_w + tail_qq).tolist())
        res_storage["welch_long_detrend_const"]["pp"].extend(((pxx_dc @ kp_w) * df_w + tail_pp).tolist())
        res_storage["welch_long_detrend_const"]["qp"].extend(((pxx_dc @ kc_w) * df_w + tail_qp).tolist())

        # 3. Long Welch detrend=False (nperseg=262144, preserves w -> 0 bin)
        _, pxx_nd = signal.welch(
            I_rec, fs=inv_dt, window="hann", nperseg=nperseg_long, noverlap=nperseg_long // 2,
            detrend=False, return_onesided=True, scaling="density", axis=1
        )
        res_storage["welch_long_nodetrend"]["qq"].extend(((pxx_nd @ kq_w) * df_w + tail_qq).tolist())
        res_storage["welch_long_nodetrend"]["pp"].extend(((pxx_nd @ kp_w) * df_w + tail_pp).tolist())
        res_storage["welch_long_nodetrend"]["qp"].extend(((pxx_nd @ kc_w) * df_w + tail_qp).tolist())

        # 4. Full-record unwindowed (boxcar, ENBW=1.0) periodogram (nperseg=n_keep, detrend=False -> exact 1.0x Bartlett parity)
        for bi in range(bs):
            fft_vals = np.fft.rfft(I_rec[bi])
            pxx_f = (fft_vals.real**2 + fft_vals.imag**2) * boxcar_scale
            pxx_f[0] *= 0.5
            if n_keep % 2 == 0:
                pxx_f[-1] *= 0.5
            ms_time = float(np.mean(I_rec[bi] ** 2))
            ms_freq = float(np.sum(pxx_f) * df_f)
            rel_p = abs(ms_freq - ms_time) / ms_time
            parseval_max_rel_err = max(parseval_max_rel_err, rel_p)
            assert rel_p < 1e-12, f"Parseval mismatch on trial {n_done + bi}: {rel_p}"
            res_storage["full_periodogram_boxcar"]["qq"].append(float(np.dot(pxx_f, kq_f) * df_f + tail_qq))
            res_storage["full_periodogram_boxcar"]["pp"].append(float(np.dot(pxx_f, kp_f) * df_f + tail_pp))
            res_storage["full_periodogram_boxcar"]["qp"].append(float(np.dot(pxx_f, kc_f) * df_f + tail_qp))

        n_done += bs

    def summarize(d: dict[str, list[float]]) -> dict[str, float]:
        qq = np.asarray(d["qq"], dtype=float)
        pp = np.asarray(d["pp"], dtype=float)
        qp = np.asarray(d["qp"], dtype=float)
        det = qq * pp - qp**2
        return {
            "mean_Vqq": float(np.mean(qq)),
            "mean_Vpp": float(np.mean(pp)),
            "mean_Vqp": float(np.mean(qp)),
            "bias_Vpp_vs_true": float(np.mean(pp) - ric["Vpp"]),
            "se_mean_Vpp": float(np.std(pp, ddof=1) / math.sqrt(len(pp))),
            "mean_det": float(np.mean(det)),
            "std_Vqq": float(np.std(qq, ddof=1)),
            "std_Vpp": float(np.std(pp, ddof=1)),
            "std_Vqp": float(np.std(qp, ddof=1)),
            "std_det": float(np.std(det, ddof=1)),
            "rho_qq_qp": float(np.corrcoef(qq, qp)[0, 1]),
            "phys_pct": 100.0 * float(np.mean((qq > 0.0) & (pp > 0.0) & (det >= 1.0))),
        }

    return {
        "n_trials": int(n_trials),
        "dt": dt,
        "t_meas": t_meas,
        "t_burn": t_burn,
        "nperseg_welch_short": int(nperseg_short),
        "nperseg_welch_long": int(nperseg_long),
        "van_loan_min_Qd_eigenvalue": min_qd_eig,
        "boxcar_parseval_max_rel_err_all64": parseval_max_rel_err,
        "tail_corrections": [tail_qq, tail_pp, tail_qp],
        "methods": {m: summarize(v) for m, v in res_storage.items()},
    }


def main() -> int:
    enforce_thread_caps(max_threads=2)
    t0 = time.perf_counter()
    settings = get_settings()

    with stage_timeout(120, label="ws16_stage2_baseline_recovery"):
        baseline: dict[str, Any] = {}
        max_care_diff = 0.0
        max_mp_diff = 0.0
        max_care_res = 0.0
        max_mp_res = 0.0
        for sid, (p_in, theta) in settings.items():
            mp_p = mode_params(OMEGA_P, p_in, theta)
            mp_m = mode_params(OMEGA_M, p_in, theta)
            ric_p = solve_riccati_analytic(mp_p)
            ric_m = solve_riccati_analytic(mp_m)
            Vp_c, res_p = solve_riccati_scipy(mp_p)
            Vm_c, res_m = solve_riccati_scipy(mp_m)
            mp_p55 = solve_riccati_mpmath(mp_p, dps=55)
            mp_m55 = solve_riccati_mpmath(mp_m, dps=55)
            d_care = max(
                abs(Vp_c[0, 0] - ric_p["Vqq"]), abs(Vp_c[1, 1] - ric_p["Vpp"]), abs(Vp_c[0, 1] - ric_p["Vqp"]),
                abs(Vm_c[0, 0] - ric_m["Vqq"]), abs(Vm_c[1, 1] - ric_m["Vpp"]), abs(Vm_c[0, 1] - ric_m["Vqp"]),
            )
            d_mp = max(
                abs(mp_p55["Vqq"] - ric_p["Vqq"]), abs(mp_p55["Vpp"] - ric_p["Vpp"]),
                abs(mp_m55["Vqq"] - ric_m["Vqq"]), abs(mp_m55["detV"] - ric_m["detV"]),
            )
            max_care_diff = max(max_care_diff, d_care)
            max_mp_diff = max(max_mp_diff, d_mp)
            max_care_res = max(max_care_res, res_p, res_m)
            max_mp_res = max(max_mp_res, mp_p55["riccati_residual"], mp_m55["riccati_residual"])

            inv_true = two_mirror_invariants(
                (ric_p["Vqq"], ric_p["Vpp"], ric_p["Vqp"]),
                (ric_m["Vqq"], ric_m["Vpp"], ric_m["Vqp"]),
                OMEGA_P, OMEGA_M,
            )
            naive_p = spectral_kernels_and_bartlett(mp_p, ric_p, G_FB_BASE, OMEGA_FB_BASE, estimator="naive")
            naive_m = spectral_kernels_and_bartlett(mp_m, ric_m, G_FB_BASE, OMEGA_FB_BASE, estimator="naive")
            inv_naive = two_mirror_invariants(
                (naive_p["Vqq_hat"], naive_p["Vpp_hat"], naive_p["Vqp_hat"]),
                (naive_m["Vqq_hat"], naive_m["Vpp_hat"], naive_m["Vqp_hat"]),
                OMEGA_P, OMEGA_M,
            )
            baseline[sid] = {
                "P_in_nW": p_in * 1e9,
                "theta_exact_rad": theta,
                "E_N": inv_true["E_N"],
                "beta": inv_true["beta"],
                "beta_hat_naive_g0p005": inv_naive["beta"],
                "V_plus": [ric_p["Vqq"], ric_p["Vpp"], ric_p["Vqp"], ric_p["detV"]],
                "V_minus": [ric_m["Vqq"], ric_m["Vpp"], ric_m["Vqp"], ric_m["detV"]],
                "V_hat_naive_minus": [naive_m["Vqq_hat"], naive_m["Vpp_hat"], naive_m["Vqp_hat"], naive_m["det_hat"]],
                "bartlett_rsd_minus_pct": naive_m["rsd_pct"],
                "bartlett_sig_qp_minus": naive_m["sig_qp"],
                "bartlett_sig_det_minus": naive_m["sig_det"],
            }

    with stage_timeout(240, label="ws16_stage2_gfb_sweep_and_all5_mc"):
        mp_p500 = mode_params(OMEGA_P, *settings["O500"])
        mp_m500 = mode_params(OMEGA_M, *settings["O500"])
        ric_p500 = solve_riccati_analytic(mp_p500)
        ric_m500 = solve_riccati_analytic(mp_m500)

        # Continuous exact minimizer g_fb* of sigma(det V^-) on O500
        opt_res = optimize.minimize_scalar(
            lambda g: spectral_kernels_and_bartlett(mp_m500, ric_m500, float(g), OMEGA_FB_BASE, estimator="exact_decoupled")["sig_det"],
            bounds=(0.2, 2.5),
            method="bounded",
            options={"xatol": 1e-4},
        )
        g_fb_opt_exact = float(opt_res.x)

        g_fb_grid = sorted({
            0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50,
            0.70, 0.85, round(g_fb_opt_exact, 4), 1.00, 1.25, 1.50, 2.00, 3.00, 5.00
        })
        sweep_o500 = []
        max_exact_bias = 0.0
        hist_payload: dict[str, Any] = {}

        for gfb in g_fb_grid:
            naive_m = spectral_kernels_and_bartlett(mp_m500, ric_m500, gfb, OMEGA_FB_BASE, estimator="naive")
            exact_m = spectral_kernels_and_bartlett(mp_m500, ric_m500, gfb, OMEGA_FB_BASE, estimator="exact_decoupled")
            max_exact_bias = max(
                max_exact_bias,
                abs(exact_m["bias_qq"]), abs(exact_m["bias_pp"]),
                abs(exact_m["bias_qp"]), abs(exact_m["bias_det"]),
            )
            save_hist = (gfb == 0.005) or (abs(gfb - round(g_fb_opt_exact, 4)) < 1e-9)
            mc_naive = whittle_monte_carlo_detection(
                mp_p500, ric_p500, mp_m500, ric_m500, gfb, OMEGA_FB_BASE,
                estimator="naive", n_trials=4000, seed=101, return_det_samples=save_hist,
            )
            mc_exact = whittle_monte_carlo_detection(
                mp_p500, ric_p500, mp_m500, ric_m500, gfb, OMEGA_FB_BASE,
                estimator="exact_decoupled", n_trials=4000, seed=101, return_det_samples=save_hist,
            )
            if save_hist:
                key = "g0p005" if gfb == 0.005 else "g_opt"
                det_n = mc_naive.pop("det_m_samples")
                det_e = mc_exact.pop("det_m_samples")
                edges_wide = np.linspace(-40.0, 40.0, 81)
                edges_zoom = np.linspace(-4.0, 15.0, 77)
                c_n_w, _ = np.histogram(det_n, bins=edges_wide, density=False)
                c_e_w, _ = np.histogram(det_e, bins=edges_wide, density=False)
                c_n_z, _ = np.histogram(det_n, bins=edges_zoom, density=False)
                c_e_z, _ = np.histogram(det_e, bins=edges_zoom, density=False)
                bw_w = float(edges_wide[1] - edges_wide[0])
                bw_z = float(edges_zoom[1] - edges_zoom[0])
                n_tot_h = float(len(det_n))
                hist_payload[key] = {
                    "g_fb": gfb,
                    "edges_wide": edges_wide.tolist(),
                    "naive_density_wide": (c_n_w / (n_tot_h * bw_w)).tolist(),
                    "exact_density_wide": (c_e_w / (n_tot_h * bw_w)).tolist(),
                    "edges_zoom": edges_zoom.tolist(),
                    "naive_density_zoom": (c_n_z / (n_tot_h * bw_z)).tolist(),
                    "exact_density_zoom": (c_e_z / (n_tot_h * bw_z)).tolist(),
                }

            if abs(gfb - round(g_fb_opt_exact, 4)) < 1e-9:
                assert mc_exact["grid_exp_det_m_abs_err"] < 1e-4, f"Whittle grid det bias too large: {mc_exact['grid_exp_det_m_abs_err']}"
            sweep_o500.append({
                "g_fb": gfb,
                "naive_det_hat_m": naive_m["det_hat"],
                "naive_bias_det_m": naive_m["bias_det"],
                "naive_sig_det_m": naive_m["sig_det"],
                "naive_mc_phys_pct": mc_naive["phys_pct"],
                "naive_mc_gie_window_pct": mc_naive["gie_window_pct"],
                "exact_det_hat_m": exact_m["det_hat"],
                "exact_max_bias": max(
                    abs(exact_m["bias_qq"]), abs(exact_m["bias_pp"]),
                    abs(exact_m["bias_qp"]), abs(exact_m["bias_det"]),
                ),
                "exact_jensen_det_bias_theory": exact_m["jensen_det_bias"],
                "exact_jensen_det_bias_mc": mc_exact["mean_det_m"] - ric_m500["detV"],
                "exact_grid_det_err": mc_exact["grid_exp_det_m_abs_err"],
                "exact_sig_qp_m": exact_m["sig_qp"],
                "exact_sig_det_m": exact_m["sig_det"],
                "exact_sig_det_nongaussian_cumulant": mc_exact["sig_det_m_nongaussian_cumulant_exact"],
                "exact_sig_det_lin_m": exact_m["sig_det_lin"],
                "exact_sig_det_oracle_qp": exact_m["sig_det_oracle_qp"],
                "exact_sig_det_lin_oracle": exact_m["sig_det_lin_oracle"],
                "exact_rho_qq_qp": exact_m["rho_qq_qp"],
                "exact_rho_pp_qp": exact_m["rho_pp_qp"],
                "exact_rho_U_qp": exact_m["rho_U_qp"],
                "exact_oracle_beating_threshold": exact_m["oracle_beating_threshold"],
                "exact_beats_oracle_linear": exact_m["beats_oracle_linear"],
                "exact_beats_oracle_total": exact_m["beats_oracle_total"],
                "exact_mc_sig_qp_m": mc_exact["std_Vqp_m"],
                "exact_mc_sig_det_m": mc_exact["std_det_m"],
                "exact_mc_sig_det_oracle": mc_exact["std_det_m_oracle_qp"],
                "exact_mc_rho_qq_qp": mc_exact["rho_emp_qq_qp_m"],
                "exact_mc_phys_pct": mc_exact["phys_pct"],
                "exact_mc_unphys_minus_pct": mc_exact["unphys_minus_pct"],
                "exact_mc_gie_window_pct": mc_exact["gie_window_pct"],
                "exact_mc_gie_any_pct": mc_exact["gie_any_entangled_pct"],
                "exact_mc_oracle_gie_window_pct": mc_exact["oracle_exact_qp_gie_window_pct"],
            })

        # All 5 settings rescue table (N = 4,000 Whittle MC each at baseline g=0.005 naive, exact g=0.005, exact g_opt=g_fb_opt_exact)
        all5_rescue: dict[str, Any] = {}
        for idx, (sid, (p_in, theta)) in enumerate(settings.items()):
            mp_ps = mode_params(OMEGA_P, p_in, theta)
            mp_ms = mode_params(OMEGA_M, p_in, theta)
            ric_ps = solve_riccati_analytic(mp_ps)
            ric_ms = solve_riccati_analytic(mp_ms)
            # Also find each setting's own optimal g_fb*
            opt_s = optimize.minimize_scalar(
                lambda g: spectral_kernels_and_bartlett(mp_ms, ric_ms, float(g), OMEGA_FB_BASE, estimator="exact_decoupled")["sig_det"],
                bounds=(0.05, 3.0), method="bounded", options={"xatol": 1e-3},
            )
            g_s_opt = float(opt_s.x)
            b_naive = spectral_kernels_and_bartlett(mp_ms, ric_ms, G_FB_BASE, OMEGA_FB_BASE, estimator="naive")
            b_opt = spectral_kernels_and_bartlett(mp_ms, ric_ms, g_s_opt, OMEGA_FB_BASE, estimator="exact_decoupled")
            mc_naive_s = whittle_monte_carlo_detection(
                mp_ps, ric_ps, mp_ms, ric_ms, G_FB_BASE, OMEGA_FB_BASE,
                estimator="naive", n_trials=4000, seed=200 + idx,
            )
            mc_exact_s = whittle_monte_carlo_detection(
                mp_ps, ric_ps, mp_ms, ric_ms, g_s_opt, OMEGA_FB_BASE,
                estimator="exact_decoupled", n_trials=4000, seed=200 + idx,
            )
            all5_rescue[sid] = {
                "g_fb_opt_setting": g_s_opt,
                "naive_g0p005_sig_det_m": b_naive["sig_det"],
                "exact_opt_sig_det_m": b_opt["sig_det"],
                "exact_opt_sig_det_oracle_m": b_opt["sig_det_oracle_qp"],
                "exact_opt_rho_qq_qp": b_opt["rho_qq_qp"],
                "sig_det_reduction_factor": b_naive["sig_det"] / b_opt["sig_det"],
                "naive_g0p005_phys_pct": mc_naive_s["phys_pct"],
                "naive_g0p005_gie_window_pct": mc_naive_s["gie_window_pct"],
                "oracle_exact_qp_naive_gie_window_pct": mc_naive_s["oracle_exact_qp_gie_window_pct"],
                "oracle_exact_qp_unbiased_gie_window_pct": mc_exact_s["oracle_exact_qp_gie_window_pct"],
                "exact_opt_phys_pct": mc_exact_s["phys_pct"],
                "exact_opt_gie_window_pct": mc_exact_s["gie_window_pct"],
                "exact_opt_gie_any_pct": mc_exact_s["gie_any_entangled_pct"],
            }

    with stage_timeout(240, label="ws16_stage2_van_loan_sde_N64"):
        sde_base = time_domain_sde_verification(
            mp_m500, ric_m500, G_FB_BASE, OMEGA_FB_BASE, n_trials=64, batch_size=32, seed=7771
        )
        sde_opt = time_domain_sde_verification(
            mp_m500, ric_m500, round(g_fb_opt_exact, 4), OMEGA_FB_BASE, n_trials=64, batch_size=32, seed=7772
        )

    elapsed = time.perf_counter() - t0
    best_row = min(sweep_o500, key=lambda r: r["exact_sig_det_m"])
    base_row = sweep_o500[0]

    out = {
        "stream_id": "ws_16_feedback_gie_detectability",
        "stage": "02_solve",
        "elapsed_s": elapsed,
        "dual_solver_cross_checks": {
            "analytic_vs_scipy_care_max_diff": max_care_diff,
            "analytic_vs_mpmath55_max_diff": max_mp_diff,
            "max_scipy_care_residual": max_care_res,
            "max_mpmath55_riccati_residual": max_mp_res,
            "max_exact_decoupled_bias_across_gfb": max_exact_bias,
        },
        "baseline_settings_5": baseline,
        "o500_gfb_opt_continuous": g_fb_opt_exact,
        "o500_summary": {
            "base_g0p005_exact_sig_det_m": base_row["exact_sig_det_m"],
            "opt_exact_sig_det_m": best_row["exact_sig_det_m"],
            "oracle_exact_qp_sig_det_m": best_row["exact_sig_det_oracle_qp"],
            "sig_det_collapse_ratio": base_row["exact_sig_det_m"] / best_row["exact_sig_det_m"],
            "beats_oracle_ratio": best_row["exact_sig_det_m"] / best_row["exact_sig_det_oracle_qp"],
            "opt_rho_qq_qp": best_row["exact_rho_qq_qp"],
            "opt_sig_qp_collapse_ratio": base_row["exact_sig_qp_m"] / best_row["exact_sig_qp_m"],
            "naive_g0p005_gie_pct": base_row["naive_mc_gie_window_pct"],
            "exact_opt_gie_pct": best_row["exact_mc_gie_window_pct"],
            "gie_lift_factor": best_row["exact_mc_gie_window_pct"] / max(1e-9, base_row["naive_mc_gie_window_pct"]),
        },
        "o500_feedback_sweep": sweep_o500,
        "o500_det_histograms": hist_payload,
        "all5_settings_rescue": all5_rescue,
        "time_domain_sde_N64": {
            "g_fb_0p005": sde_base,
            "g_fb_opt": sde_opt,
            "true_V_minus_O500": [ric_m500["Vqq"], ric_m500["Vpp"], ric_m500["Vqp"], ric_m500["detV"]],
        },
    }

    out_path = Path(__file__).resolve().parent / "02_solve.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"Stage 2 (02_solve.py) completed in {elapsed:.2f}s -> {out_path.name}")
    print(f"Dual-solver max CARE diff={max_care_diff:.2e}, mpmath55 diff={max_mp_diff:.2e}, CARE res={max_care_res:.2e}, exact bias={max_exact_bias:.2e}")
    print(f"O500 continuous optimal g_fb* = {g_fb_opt_exact:.4f}")
    print(f"O500 sig_det collapse: {base_row['exact_sig_det_m']:.3f} -> {best_row['exact_sig_det_m']:.3f} ({base_row['exact_sig_det_m']/best_row['exact_sig_det_m']:.2f}x; oracle={best_row['exact_sig_det_oracle_qp']:.3f}, ratio={best_row['exact_sig_det_m']/best_row['exact_sig_det_oracle_qp']:.4f})")
    print("\n--- O500 FEEDBACK SWEEP (N=4000 Whittle MC) ---")
    for r in sweep_o500:
        print(
            f"g={r['g_fb']:6.4f} | naive det={r['naive_det_hat_m']:+7.2f} GIE={r['naive_mc_gie_window_pct']:5.1f}% "
            f"| exact sig_det={r['exact_sig_det_m']:6.3f} (NG {r['exact_sig_det_nongaussian_cumulant']:6.3f}, MC {r['exact_mc_sig_det_m']:6.3f}, orc {r['exact_sig_det_oracle_qp']:.3f}) "
            f"rho={r['exact_rho_qq_qp']:+.3f} Jen={r['exact_jensen_det_bias_theory']:+.3f}({r['exact_jensen_det_bias_mc']:+.3f}) "
            f"gridErr={r['exact_grid_det_err']:.1e} phys={r['exact_mc_phys_pct']:5.1f}% GIE={r['exact_mc_gie_window_pct']:5.1f}%"
        )
    print("\n--- ALL 5 SETTINGS RESCUE (N=4000) ---")
    for sid, r in all5_rescue.items():
        print(
            f"{sid:4s}: g*={r['g_fb_opt_setting']:.3f} | sig_det {r['naive_g0p005_sig_det_m']:.3f}->{r['exact_opt_sig_det_m']:.3f} "
            f"(orc {r['exact_opt_sig_det_oracle_m']:.3f}) | GIE naive={r['naive_g0p005_gie_window_pct']:5.1f}% "
            f"orc_unb={r['oracle_exact_qp_unbiased_gie_window_pct']:5.1f}% exact_opt={r['exact_opt_gie_window_pct']:5.1f}%"
        )
    print("\n--- VAN LOAN SDE PARITY (N=64, O500 minus mode) ---")
    for label, sde in [("g=0.005", sde_base), (f"g={round(g_fb_opt_exact,4)}", sde_opt)]:
        print(f"  [{label}] min_Qd_eig={sde['van_loan_min_Qd_eigenvalue']:.2e}")
        for mname, md in sde["methods"].items():
            print(
                f"    {mname:22s}: mean=({md['mean_Vqq']:.3f},{md['mean_Vpp']:.3f},{md['mean_Vqp']:.3f}) "
                f"bias_Vpp={md['bias_Vpp_vs_true']:+.4f}+-{md['se_mean_Vpp']:.4f} "
                f"std_qp={md['std_Vqp']:.4f} std_det={md['std_det']:.3f} rho={md['rho_qq_qp']:+.3f} phys={md['phys_pct']:.1f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
