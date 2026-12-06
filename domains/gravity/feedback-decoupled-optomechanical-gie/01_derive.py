#!/usr/bin/env python3
"""Stage 1 (WS-16): Exact Symbolic (SymPy) and 55-Digit (mpmath) Derivations.

Proves and verifies:
  - Theorem 1: Closed-loop record identity & spectral factorization (all Gamma >= 0),
    operational pole-cancelled relative-Wiener zero-bias & Kalman noise-sensitivity
    theorem (exact at Gamma = 0, high-Q regime Gamma << gamma_theta), finite-Gamma
    rescaling no-go, and exact viscous naive bias scaling.
  - Theorem 2: Exact Bartlett 3x3 Spectral Covariance Tensor, Feedback-Invariant
    Closed-Form Diagonal Submatrix, Exact Jensen Determinant Bias, Gaussian
    Isserlis Determinant Variance, Impedance-Matched Cancellation Law, and Exact
    Analytical I_2(omega) Alignment & Over-Damped Sign-Flip Proof.
  - Theorem 3: Classical-Quantum (Oppenheim) Margin Bound, Symplectic
    Factorization Lemma, and Unphysical-Region Partition Identity.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import mpmath as mp
import sympy as sp

HERE_DIR = Path(__file__).resolve().parent
ROOT = HERE_DIR if (HERE_DIR / "src" / "runtime_guard.py").is_file() else next((p for p in Path(__file__).resolve().parents if (p / "src" / "runtime_guard.py").is_file()), HERE_DIR)
sys.path.insert(0, str(ROOT))

from src.runtime_guard import enforce_thread_caps, stage_timeout

# Exact SI 2019 / CODATA 2022 constants
HBAR_STR = "1.054571817e-34"
KB_STR = "1.380649e-23"
G_N_STR = "6.67430e-11"
C_LIGHT_STR = "299792458"


def _mp_baseline_constants(dps: int = 55) -> dict[str, mp.mpf]:
    """Return 55-digit mpmath baseline interferometer parameters (arXiv:2612.06073)."""
    with mp.workdps(dps):
        hbar = mp.mpf(HBAR_STR)
        kb = mp.mpf(KB_STR)
        g_n = mp.mpf(G_N_STR)
        c_l = mp.mpf(C_LIGHT_STR)
        mass = mp.mpf("1e-3")
        rho = mp.mpf("2e4")
        h_cyl = mp.power(4 * mass / (mp.pi * rho), mp.mpf(1) / mp.mpf(3))
        r_cyl = h_cyl / 2
        l_sep = mp.mpf("1.1") * h_cyl
        d_gap = l_sep - h_cyl
        lam_form = mp.mpf("1.034")
        om_0 = 2 * mp.pi * mp.mpf("0.4e-3")
        gam_0 = 2 * mp.pi * mp.mpf("1.1e-19")
        t_env_0 = mp.mpf("1.0")
        om_c = 2 * mp.pi * mp.mpf("2.818e14")
        eps_g = 4 * g_n * mass * lam_form / (l_sep**3 * om_0**2)
        om_p = om_0
        om_m = om_0 * mp.sqrt(1 - eps_g)
        om_fb = 10 * om_0
        return {
            "hbar": hbar,
            "kb": kb,
            "g_n": g_n,
            "c_l": c_l,
            "mass": mass,
            "rho": rho,
            "h_cyl": h_cyl,
            "r_cyl": r_cyl,
            "l_sep": l_sep,
            "d_gap": d_gap,
            "lam_form": lam_form,
            "om_0": om_0,
            "gam_0": gam_0,
            "t_env_0": t_env_0,
            "om_c": om_c,
            "eps_g": eps_g,
            "om_p": om_p,
            "om_m": om_m,
            "om_fb": om_fb,
        }


def _mp_mode_riccati(
    bc: dict[str, mp.mpf],
    om: mp.mpf,
    p_in: mp.mpf,
    theta: mp.mpf,
    *,
    t_env: mp.mpf | None = None,
    eta_det: mp.mpf | None = None,
    extra_s_ww: mp.mpf | None = None,
    dps: int = 55,
) -> dict[str, mp.mpf]:
    """55-digit mpmath closed-form CARE solution + un-clamped residuals."""
    with mp.workdps(dps):
        t_e = bc["t_env_0"] if t_env is None else t_env
        eta = mp.mpf(1) if eta_det is None else eta_det
        ex_s = mp.mpf(0) if extra_s_ww is None else extra_s_ww
        gam = bc["gam_0"]
        alpha2 = 4 * bc["om_c"] * p_in / (bc["mass"] * om * bc["c_l"] ** 2)
        alpha = mp.sqrt(alpha2)
        c_m = mp.sqrt(eta) * alpha * mp.sin(theta)
        lam = c_m**2
        l_th = mp.sqrt(eta) * alpha * mp.cos(theta)
        lam_th = c_m * l_th
        n_th = bc["kb"] * t_e / (bc["hbar"] * om)
        s_ww = 2 * gam * (2 * n_th + 1) + alpha2 + ex_s
        w_th = mp.power(om**2 * (om * (om + 2 * lam_th) + s_ww * lam), mp.mpf("0.25"))
        g_th = mp.sqrt(gam**2 - 2 * om * (om + lam_th) + 2 * w_th**2)
        vqq = (g_th - gam) / lam
        vqp = (g_th - gam) ** 2 / (2 * om * lam)
        vpp = vqq * (w_th**2 / om**2 - gam * (g_th - gam) / (2 * om**2))
        det_v = vqq * vpp - vqp**2
        r1 = 2 * om * vqp - lam * vqq**2
        r2 = om * (vpp - vqq) - gam * vqp - (lam * vqp + lam_th) * vqq
        r3 = -2 * om * vqp - 2 * gam * vpp + s_ww - (c_m * vqp + l_th) ** 2
        res_frob = mp.sqrt(r1**2 + 2 * r2**2 + r3**2)
        return {
            "om": om,
            "gam": gam,
            "alpha2": alpha2,
            "c": c_m,
            "lam": lam,
            "l_th": l_th,
            "lam_th": lam_th,
            "n_th": n_th,
            "s_ww": s_ww,
            "w_th": w_th,
            "g_th": g_th,
            "Vqq": vqq,
            "Vpp": vpp,
            "Vqp": vqp,
            "detV": det_v,
            "riccati_frob_residual": res_frob,
        }


def _mp_two_mirror(vp: dict[str, mp.mpf], vm: dict[str, mp.mpf], dps: int = 55) -> dict[str, mp.mpf]:
    """55-digit two-mirror symplectic invariants (un-clamped)."""
    with mp.workdps(dps):
        om_p, om_m = vp["om"], vm["om"]
        det_p, det_m = vp["detV"], vm["detV"]
        det_v = det_p * det_m
        sigma = (om_m / om_p) * vp["Vqq"] * vm["Vpp"] + (om_p / om_m) * vp["Vpp"] * vm["Vqq"] - 2 * vp["Vqp"] * vm["Vqp"]
        beta = sigma - det_v
        disc = sigma**2 - 4 * det_v
        nu_m_sq = (sigma - mp.sqrt(disc)) / 2
        nu_p_sq = (sigma + mp.sqrt(disc)) / 2
        nu_m = mp.sqrt(nu_m_sq)
        nu_p = mp.sqrt(nu_p_sq)
        en = -mp.log(nu_m) / mp.log(2) if nu_m < 1 else mp.mpf(0)
        factor_res = (beta - 1) - (1 - nu_m_sq) * (nu_p_sq - 1)
        return {
            "det_p": det_p,
            "det_m": det_m,
            "det_V": det_v,
            "Sigma": sigma,
            "beta": beta,
            "nu_minus": nu_m,
            "nu_plus": nu_p,
            "E_N": en,
            "symplectic_factorization_residual": abs(factor_res),
        }


def prove_theorem_1_symbolic() -> dict[str, Any]:
    """SymPy proofs of Theorem 1: record identity and spectral factorization (all Gamma >= 0),
    prior-art CARE feedback invariance & stationary V_qp law-of-total-covariance identity,
    pole cancellation and exact zero-bias / Kalman noise sensitivity at Gamma = 0, finite-Gamma
    rescaling sensitivity deficit, and naive closed-loop conjugation bias scaling."""
    w, Om, Gam, c, Lth, Sww = sp.symbols("w Om Gam c Lth Sww", real=True, positive=True)
    # Allow Gam = 0 separately where needed, keep positive symbols for contour integrals
    w_sym = sp.Symbol("w", real=True)
    Gfb_r, Gfb_i = sp.symbols("Gfb_r Gfb_i", real=True)
    Gfb = Gfb_r + sp.I * Gfb_i
    w_sig, v_sig = sp.symbols("w_sig v_sig")

    # 1. Exact closed-loop record identity D_cl * I_cl - D_open * I_open == 0
    D_open = Om**2 - w_sym**2 - sp.I * w_sym * Gam
    D_cl = D_open + Om * Gfb
    q_cl = (Om * w_sig - (Om * Gfb / c) * v_sig) / D_cl
    I_cl = sp.simplify(c * q_cl + v_sig)
    q_open = (Om * w_sig) / D_open
    I_open = sp.simplify(c * q_open + v_sig)
    record_id_res = sp.simplify(D_cl * I_cl - D_open * I_open)

    # 2. Exact CARE invariance under feedback F_fb
    # Mechanical SDE: dr = A r dt + b dW_w + b dF_fb
    # Causal estimator: dr_hat = A r_hat dt + b dF_fb + K (I dt - C r_hat dt)
    # Subtract: de = dr - dr_hat = (A - K C) e dt + b dW_w - K dW_v
    q_s, p_s, qh, ph, dWw, dWv, dF, k1, k2 = sp.symbols("q_s p_s qh ph dWw dWv dF k1 k2")
    r_vec = sp.Matrix([q_s, p_s])
    rh_vec = sp.Matrix([qh, ph])
    A_mat = sp.Matrix([[0, Om], [-Om, -Gam]])
    b_vec = sp.Matrix([0, 1])
    C_row = sp.Matrix([[c, 0]])
    K_vec = sp.Matrix([k1, k2])
    dr = A_mat * r_vec + b_vec * dWw + b_vec * dF
    I_inc = (C_row * r_vec)[0] + dWv
    dr_hat = A_mat * rh_vec + b_vec * dF + K_vec * (I_inc - (C_row * rh_vec)[0])
    de = sp.simplify(dr - dr_hat)
    e_vec = r_vec - rh_vec
    de_expected = (A_mat - K_vec * C_row) * e_vec + b_vec * dWw - K_vec * dWv
    care_fb_cancel_res = sp.simplify(de - de_expected)
    care_fb_indep_of_dF = sp.diff(de, dF)

    # 2b. Exact symbolic contour/Lyapunov proof of Prior-Art Lemma 1.2 for PROPER high-pass feedback
    # G_fb(w) = -i*w*gfb*wfb / (wfb - i*w) (O(1) as w -> inf, so Hp_cl in L^2(R)!) at Gamma = 0,
    # arbitrary (Om, w_th, g_th, c, gfb, wfb) > 0:
    # First prove the 3rd-order companion Lyapunov integral formula for P3(s) = s^3 + a2*s^2 + a1*s + a0:
    #   int_{-inf}^{inf} (b4*w^4 + b2*w^2 + b0) / |P3(-i*w)|^2 dw/(2pi) = (b4*a1*a0 + b2*a0 + b0*a2) / (2*a0*(a2*a1 - a0)).
    a2_3, a1_3, a0_3 = sp.symbols("a2_3 a1_3 a0_3", real=True, positive=True)
    p00_3, p01_3, p02_3, p11_3, p12_3, p22_3 = sp.symbols("p00_3 p01_3 p02_3 p11_3 p12_3 p22_3")
    A3 = sp.Matrix([[0, 1, 0], [0, 0, 1], [-a0_3, -a1_3, -a2_3]])
    P3_mat = sp.Matrix([[p00_3, p01_3, p02_3], [p01_3, p11_3, p12_3], [p02_3, p12_3, p22_3]])
    Q3_mat = sp.Matrix([[0, 0, 0], [0, 0, 0], [0, 0, 1]])
    lyap3 = A3 * P3_mat + P3_mat * A3.T + Q3_mat
    sol_P3 = sp.solve(
        [lyap3[0, 0], lyap3[0, 1], lyap3[0, 2], lyap3[1, 1], lyap3[1, 2], lyap3[2, 2]],
        [p00_3, p01_3, p02_3, p11_3, p12_3, p22_3],
    )
    # P3_00 = int 1/|P3|^2 dw/(2pi), P3_11 = int w^2/|P3|^2 dw/(2pi), P3_22 = int w^4/|P3|^2 dw/(2pi)
    J0_3 = sp.simplify(sol_P3[p00_3])
    J2_3 = sp.simplify(sol_P3[p11_3])
    J4_3 = sp.simplify(sol_P3[p22_3])

    w_th_p, g_th_p, gfb_p, wfb_p = sp.symbols("w_th_p g_th_p gfb_p wfb_p", real=True, positive=True)
    # Closed-loop denominator * (wfb - i*w) = P3(-i*w) with a2=wfb, a1=Om^2 + Om*gfb*wfb, a0=Om^2*wfb
    Nq_hp = sp.expand((w_th_p**2 - Om**2 - sp.I * g_th_p * w_sym) * (wfb_p - sp.I * w_sym) + sp.I * w_sym * Om * gfb_p * wfb_p)
    Fp_star_hp = w_th_p**2 - w_sym**2 + sp.I * g_th_p * w_sym
    # K2(w) * S_II_cl(w) = (g_th/Om)*(Re(Hq_cl)/c - |Hq_cl|^2) * |Fp|^2 / |D_cl|^2
    # Since |D_cl|^2 = |P3(-i*w)|^2 / (wfb^2 + w^2), the factor (wfb^2 + w^2) cancels identically:
    N2_hp = sp.expand((g_th_p / Om) * (sp.re(Nq_hp * Fp_star_hp * (wfb_p + sp.I * w_sym)) - Nq_hp * sp.conjugate(Nq_hp)))
    poly_N2 = sp.Poly(N2_hp, w_sym)
    b0_hp = sp.simplify(poly_N2.coeff_monomial(1))
    b2_hp = sp.simplify(poly_N2.coeff_monomial(w_sym**2))
    b4_hp = sp.simplify(poly_N2.coeff_monomial(w_sym**4))
    subs_a3 = {a2_3: wfb_p, a1_3: Om**2 + Om * gfb_p * wfb_p, a0_3: Om**2 * wfb_p}
    Vqp_hat_proper_hp = sp.simplify((b0_hp * J0_3 + b2_hp * J2_3 + b4_hp * J4_3).subs(subs_a3) / c**2)
    Vqp_exact_gam0 = g_th_p**2 / (2 * Om * c**2)
    vqp_proper_hp_res = sp.simplify(Vqp_hat_proper_hp - Vqp_exact_gam0)
    # 3. Exact spectral factorization |D_cl|^2 * S_II_cl == |F'(w)|^2 for ALL Gam >= 0, Gfb
    # Define w_th^4 and g_th^2 from Riccati filter relations
    lam = c**2
    lam_th = c * Lth
    w_th4 = Om**2 * (Om * (Om + 2 * lam_th) + Sww * lam)
    g_th2_minus_2w_th2 = Gam**2 - 2 * Om * (Om + lam_th)
    # Numerator of S_II_cl = |c*Om|^2 Sww + |D_open|^2 + 2 Re(c*Om * conj(D_open)) Lth
    # (using I_cl = (c*Om*w + D_open*v) / D_cl!)
    S_num = (
        (c * Om) ** 2 * Sww
        + sp.expand(D_open * sp.conjugate(D_open))
        + 2 * c * Om * Lth * (Om**2 - w_sym**2)
    )
    # |F'(w)|^2 = w^4 + (g_th^2 - 2*w_th^2)*w^2 + w_th^4
    Fp_sq = w_sym**4 + g_th2_minus_2w_th2 * w_sym**2 + w_th4
    spec_fact_res = sp.simplify(sp.expand(S_num - Fp_sq))

    # 4. Exact algebraic cancellation of D_0(w) = Om^2 - w^2 in H_{j,open} at Gam = 0
    w_th, g_th = sp.symbols("w_th g_th", real=True, positive=True)
    Fp = w_th**2 - w_sym**2 - sp.I * g_th * w_sym
    Fp_conj = w_th**2 - w_sym**2 + sp.I * g_th * w_sym
    Fp_abs2 = sp.expand(Fp * Fp_conj)
    # At Gam = 0:
    Hq_o_0 = (w_th**2 - Om**2 - sp.I * w_sym * g_th) / (c * Fp)
    Hq_o_0_conj = (w_th**2 - Om**2 + sp.I * w_sym * g_th) / (c * Fp_conj)
    Hq_rel_0 = sp.simplify((Hq_o_0 - Hq_o_0_conj) / sp.sqrt(2))
    # Multiply by D_cl / (Om^2 - w^2):
    D_0 = Om**2 - w_sym**2
    Hq_dec_0 = sp.simplify(Hq_rel_0 * D_cl / D_0)
    Hq_exact_0 = sp.sqrt(2) * g_th * (-sp.I * w_sym) * D_cl / (c * Fp_abs2)
    # Note sign: Im[(A - i*w*B)(w_th^2-w^2 + i*w*g_th)] = w*(A*g_th - B*(w_th^2-w^2)) = -w*g_th*(Om^2 - w^2)
    # So (Hq - Hq*)/sqrt(2) = sqrt(2)*i * (-w*g_th*(Om^2 - w^2))/(c*|Fp|^2) = sqrt(2)*g_th*(-i*w)*(Om^2-w^2)/(c*|Fp|^2)
    hq_pole_cancel_res = sp.simplify(Hq_dec_0 - Hq_exact_0)

    # Momentum filter at Gam = 0:
    Hp_o_0 = sp.simplify(((g_th - sp.I * w_sym) * Hq_o_0 - g_th / c) / Om)
    Hp_o_0_conj = sp.simplify(((g_th + sp.I * w_sym) * Hq_o_0_conj - g_th / c) / Om)
    Hp_rel_0 = sp.simplify((Hp_o_0 + Hp_o_0_conj) / sp.sqrt(2))
    Hp_dec_0 = sp.simplify(Hp_rel_0 * D_cl / D_0)
    # Wait: check sign of Hp_dec_0:
    # Re[(-g_th*Om^2 - i*w*(w_th^2 - Om^2))*(w_th^2 - w^2 + i*w*g_th)] = -g_th*w_th^2*(Om^2 - w^2)
    Hp_exact_0 = -sp.sqrt(2) * g_th * w_th**2 * D_cl / (c * Om * Fp_abs2)
    hp_pole_cancel_res = sp.simplify(Hp_dec_0 - Hp_exact_0)

    # 5. Exact contour integrals J_0, J_2 via residue theorem (verified symbolically)
    # Poles of 1/Fp(w) are in Im(w) < 0: w = +- sqrt(w_th^2 - g_th^2/4) - i*g_th/2
    # Poles of 1/Fp_conj(w) are in Im(w) > 0: w_1, w_2 with w_1 + w_2 = i*g_th, w_1 * w_2 = -w_th^2
    # Using exact symbolic integration via Residue sum over upper half-plane (or Parseval / Lyapunov!)
    # Check using exact Lyapunov/Parseval for the 2nd-order filter x'' + g_th x' + w_th^2 x = u(t) (white noise):
    # State z = [x, x'], A_f = [[0, 1], [-w_th^2, -g_th]], Q_f = [[0, 0], [0, 1]].
    # Stationary covariance P satisfies A_f P + P A_f^T + Q_f = 0 => P_00 = J_0, P_11 = J_2!
    P00, P01, P11 = sp.symbols("P00 P01 P11")
    A_f = sp.Matrix([[0, 1], [-(w_th**2), -g_th]])
    P_f = sp.Matrix([[P00, P01], [P01, P11]])
    Q_f = sp.Matrix([[0, 0], [0, 1]])
    lyap_eq = A_f * P_f + P_f * A_f.T + Q_f
    sol_P = sp.solve([lyap_eq[0, 0], lyap_eq[0, 1], lyap_eq[1, 1]], [P00, P01, P11])
    J0_exact = sp.simplify(sol_P[P00])  # 1 / (2 * g_th * w_th^2)
    J2_exact = sp.simplify(sol_P[P11])  # 1 / (2 * g_th)

    # Verify exact zero bias of operational Gamma=0 filters H_q^dec, H_p^dec AND
    # exact Kalman-optimal first-order noise sensitivity dV_hat/dS_ww == dV_true/dS_ww at Gamma=0!
    Vqq_gam0 = g_th / c**2
    Vpp_gam0 = g_th * w_th**2 / (c**2 * Om**2)
    Vqq_hat_gam0 = sp.simplify(2 * g_th**2 / c**2 * J2_exact)
    Vpp_hat_gam0 = sp.simplify(2 * g_th**2 * w_th**4 / (c**2 * Om**2) * J0_exact)
    bias_qq_gam0_res = sp.simplify(Vqq_hat_gam0 - Vqq_gam0)
    bias_pp_gam0_res = sp.simplify(Vpp_hat_gam0 - Vpp_gam0)

    # First-order noise sensitivity to unmodeled excess white force noise dS_ww > 0:
    # dS_II_cl / dS_ww = (c*Om)^2 / |D_cl|^2.
    # For operational H_q^dec (Gamma=0):
    #   dVqq_hat / dS_ww = int |H_q^dec|^2 * (c*Om)^2 / |D_cl|^2 dw/(2pi) = 2*g_th^2*Om^2 * K_2
    #   where K_2 = 1/(4*g_th^3*w_th^2) => dVqq_hat / dS_ww = Om^2 / (2*g_th*w_th^2).
    # For true CARE Vqq at Gamma=0: w_th^4 = Om^2*(Om*(Om+2*c*Lth) + Sww*c^2), g_th^2 = 2*w_th^2 - 2*Om*(Om+c*Lth)
    #   d(w_th^2)/dSww = c^2*Om^2 / (2*w_th^2), d(g_th)/dSww = d(w_th^2)/dSww / g_th = c^2*Om^2 / (2*g_th*w_th^2)
    #   => dVqq_true/dSww = (1/c^2)*d(g_th)/dSww = Om^2 / (2*g_th*w_th^2) == dVqq_hat/dSww IDENTICALLY!
    #   => dVpp_true/dSww = (1/(c^2*Om^2))*(w_th^2*dg_th/dSww + g_th*d(w_th^2)/dSww) = (w_th^2 + g_th^2)/(2*g_th*w_th^2)
    #   and for H_p^dec: int |H_p^dec|^2*(c*Om)^2/|D_cl|^2 dw/(2pi) = 2*g_th^2*w_th^4 * K_0 = (g_th^2 + w_th^2)/(2*g_th*w_th^2)!
    K0_4 = (g_th**2 + w_th**2) / (4 * g_th**3 * w_th**6)
    K2_4 = 1 / (4 * g_th**3 * w_th**2)
    dVqq_hat_dSww_gam0 = sp.simplify(2 * g_th**2 * Om**2 * K2_4)
    dVpp_hat_dSww_gam0 = sp.simplify(2 * g_th**2 * w_th**4 * K0_4)
    dVqq_true_dSww_gam0 = sp.simplify(Om**2 / (2 * g_th * w_th**2))
    dVpp_true_dSww_gam0 = sp.simplify((w_th**2 + g_th**2) / (2 * g_th * w_th**2))
    kalman_sens_qq_res = sp.simplify(dVqq_hat_dSww_gam0 - dVqq_true_dSww_gam0)
    kalman_sens_pp_res = sp.simplify(dVpp_hat_dSww_gam0 - dVpp_true_dSww_gam0)

    # Check model-rescaled finite-Gamma filter sensitivity deficit (proving Kalman-bound violation at Gamma > 0):
    # Rescaled filter multiplies |H_q^dec|^2 by (1 - Gam/g_th), giving sensitivity (1 - Gam/g_th)*Om^2/(2*g_th*w_th^2)
    # while true CARE dVqq_true/dSww = Om^2/(2*g_th*w_th^2) STILL holds for all Gamma >= 0!
    # Verify dVqq_true/dSww at arbitrary Gamma >= 0: g_th^2 = Gam^2 - 2*Om*(Om+c*Lth) + 2*w_th^2 => dg_th/dSww = c^2*Om^2/(2*g_th*w_th^2)!
    rescaled_sens_ratio = sp.simplify((2 * g_th * (g_th - Gam) * Om**2 * K2_4) / dVqq_true_dSww_gam0)

    # 6. Symbolic verification of O(g_fb) bias in naive closed-loop conjugation at Gam = 0
    # Take pure viscous feedback G_fb(w) = -i*w*g_fb (w_fb -> inf limit, exact algebraic demonstration):
    gfb_s = sp.Symbol("gfb", real=True, positive=True)
    Gfb_visc = -sp.I * w_sym * gfb_s
    D_cl_v = Om**2 - w_sym**2 - sp.I * w_sym * Om * gfb_s
    Hq_cl_v = (w_th**2 - Om**2 - sp.I * w_sym * g_th - Om * Gfb_visc) / (c * Fp)
    Hq_naive_r = (Hq_cl_v - sp.conjugate(Hq_cl_v)) / sp.sqrt(2)
    # Integrand ratio |Hq_naive_r|^2 * |Fp|^2 / |D_cl_v|^2 vs exact 2*g_th^2*w^2/(c^2*|Fp|^2):
    # Numerator of Im(Hq_cl_v) is w * [(w_th^2 - Om^2)*g_th - (g_th - Om*gfb_s)*(w_th^2 - w^2)]
    # = w * [-g_th*(Om^2 - w^2) + Om*gfb_s*(w_th^2 - w^2)]!
    num_im_naive = sp.simplify(
        sp.expand(
            (w_th**2 - Om**2) * g_th - (g_th - Om * gfb_s) * (w_th**2 - w_sym**2)
            - (-g_th * (Om**2 - w_sym**2) + Om * gfb_s * (w_th**2 - w_sym**2))
        )
    )
    # Notice: at gfb_s > 0, naive integrand = 2*w^2 * [-g_th*(Om^2-w^2) + Om*gfb_s*(w_th^2-w^2)]^2 / (c^2*|Fp|^2*|D_cl_v|^2)
    # Using Parseval on the 4th-order denominator |Fp|^2 * |D_cl_v|^2 -> evaluate explicit O(gfb^2) bias at w_th=2, g_th=1, Om=1, c=1!
    # Wait: even better, compute exact rational closed form of naive Vqq_hat(gfb) via 4x4 Lyapunov equation!
    # Denominator poly: P4(s) = (s^2 + g_th*s + w_th^2)(s^2 + Om*gfb*s + Om^2)
    # = s^4 + a3 s^3 + a2 s^2 + a1 s + a0
    # Numerator poly in w: sqrt(2)/c * [-i*w * (-g_th*(Om^2-w^2) + Om*gfb*(w_th^2-w^2))]
    # Wait: in Laplace s = -i*w (so w^2 = -s^2):
    # Om^2 - w^2 = s^2 + Om^2, w_th^2 - w^2 = s^2 + w_th^2
    # So N(s) = sqrt(2)/c * s * [ -g_th*(s^2 + Om^2) + Om*gfb*(s^2 + w_th^2) ]
    # = sqrt(2)/c * [ (Om*gfb - g_th)*s^3 + (Om*gfb*w_th^2 - g_th*Om^2)*s ]!
    # Exact Hurwitz-Lyapunov formula for int |b3 s^3 + b2 s^2 + b1 s + b0|^2 / |s^4 + a3 s^3 + a2 s^2 + a1 s + a0|^2 dw/(2pi):
    # = [ b3^2*(a2*a1 - a3*a0) + (b2^2 - 2*b3*b1)*a1 + (b1^2 - 2*b2*b0)*a3 + b0^2*(a3*a2 - a1)/a0 ] / [ 2*(a3*a2*a1 - a1^2 - a3^2*a0) ]
    a3 = g_th + Om * gfb_s
    a2 = w_th**2 + Om**2 + g_th * Om * gfb_s
    a1 = g_th * Om**2 + Om * gfb_s * w_th**2
    a0 = w_th**2 * Om**2
    b3 = sp.sqrt(2) / c * (Om * gfb_s - g_th)
    b1 = sp.sqrt(2) / c * (Om * gfb_s * w_th**2 - g_th * Om**2)
    denom_h = 2 * (a3 * a2 * a1 - a1**2 - a3**2 * a0)
    Vqq_naive_closed = sp.simplify(
        (b3**2 * (a2 * a1 - a3 * a0) + (-2 * b3 * b1) * a1 + b1**2 * a3) / denom_h
    )
    bias_naive_closed = sp.simplify(Vqq_naive_closed - g_th / c**2)
    bias_naive_series = sp.series(bias_naive_closed, gfb_s, 0, 3).removeO()
    # Simplify leading order in gfb_s (small g_fb -> 0) and exact high-gain limit (g_fb -> inf):
    lead_gfb1 = sp.simplify(sp.diff(bias_naive_closed, gfb_s).subs(gfb_s, 0))
    lead_gfb2 = sp.simplify(sp.diff(bias_naive_closed, gfb_s, 2).subs(gfb_s, 0) / 2)
    high_gain_viscous_slope = sp.simplify(sp.limit(bias_naive_closed / gfb_s, gfb_s, sp.oo))

    return {
        "record_identity_residual": str(record_id_res),
        "record_identity_exact_zero": bool(record_id_res == 0),
        "care_feedback_cancel_residual": str(list(care_fb_cancel_res)),
        "care_feedback_cancel_exact_zero": bool(care_fb_cancel_res == sp.Matrix([0, 0])),
        "care_error_diff_wrt_dF_zero": bool(care_fb_indep_of_dF == sp.Matrix([0, 0])),
        "lemma_vqp_proper_highpass_symbolic_residual": str(vqp_proper_hp_res),
        "lemma_vqp_proper_highpass_exact_zero": bool(vqp_proper_hp_res == 0),
        "spectral_factorization_residual": str(spec_fact_res),
        "spectral_factorization_exact_zero": bool(spec_fact_res == 0),
        "hq_pole_cancellation_at_Gamma0_residual": str(hq_pole_cancel_res),
        "hq_pole_cancellation_exact_zero": bool(hq_pole_cancel_res == 0),
        "hp_pole_cancellation_at_Gamma0_residual": str(hp_pole_cancel_res),
        "hp_pole_cancellation_exact_zero": bool(hp_pole_cancel_res == 0),
        "hp_dec_exact_sign": "negative: -sqrt(2)*g_th*w_th^2*D_cl/(c*Om*|F'|^2)",
        "contour_J0_exact": str(J0_exact),
        "contour_J2_exact": str(J2_exact),
        "operational_Gamma0_bias_qq_residual": str(bias_qq_gam0_res),
        "operational_Gamma0_bias_pp_residual": str(bias_pp_gam0_res),
        "operational_Gamma0_exact_zero_bias": bool(bias_qq_gam0_res == 0 and bias_pp_gam0_res == 0),
        "kalman_noise_sensitivity_qq_residual": str(kalman_sens_qq_res),
        "kalman_noise_sensitivity_pp_residual": str(kalman_sens_pp_res),
        "kalman_noise_sensitivity_exact_match_Gamma0": bool(kalman_sens_qq_res == 0 and kalman_sens_pp_res == 0),
        "finite_Gamma_rescaled_sensitivity_ratio": str(rescaled_sens_ratio),
        "naive_im_numerator_identity_exact_zero": bool(num_im_naive == 0),
        "naive_Vqq_bias_closed_form_viscous": str(bias_naive_closed),
        "naive_Vqq_bias_O_gfb1_coeff": str(lead_gfb1),
        "naive_Vqq_bias_O_gfb2_coeff": str(lead_gfb2),
        "naive_Vqq_bias_high_gain_viscous_slope": str(high_gain_viscous_slope),
        "naive_Vqq_bias_series_to_gfb2": str(sp.simplify(bias_naive_series)),
    }


def prove_theorem_2_symbolic() -> dict[str, Any]:
    """SymPy proofs of Theorem 2: closed-form feedback-invariant diagonal Bartlett
    covariance submatrix (Sigma_00, Sigma_11, Sigma_01), exact Jensen finite-sample
    determinant bias, exact Gaussian Isserlis determinant variance, and exact
    necessary/sufficient oracle-beating condition."""
    w_th, g_th, Om, Gam, c, T = sp.symbols("w_th g_th Om Gam c T", real=True, positive=True)

    # 1. Exact contour integrals K_0, K_2, K_4 for 1 / |F'(w)|^4 via 4th-order Lyapunov equation!
    # System: (s^2 + g_th*s + w_th^2)^2 X(s) = U(s)
    # = s^4 + 2*g_th*s^3 + (g_th^2 + 2*w_th^2)*s^2 + 2*g_th*w_th^2*s + w_th^4
    a3 = 2 * g_th
    a2 = g_th**2 + 2 * w_th**2
    a1 = 2 * g_th * w_th**2
    a0 = w_th**4
    denom = 2 * (a3 * a2 * a1 - a1**2 - a3**2 * a0)
    # int_(-inf)^(inf) |b3 s^3 + b2 s^2 + b1 s + b0|^2 / |P(s)|^2 dw/(2pi):
    # b0 = 1 -> K_0 = (a3*a2 - a1) / (a0 * denom)
    # b1 = 1 -> K_2 = a3 / denom
    # b2 = 1 -> K_4 = a1 / denom
    # b3 = 1 -> K_6 = (a2*a1 - a3*a0) / denom
    K0 = sp.simplify((a3 * a2 - a1) / (a0 * denom))
    K2 = sp.simplify(a3 / denom)
    K4 = sp.simplify(a1 / denom)

    # Feedback-invariant Bartlett diagonal covariance entries (Gamma=0 operational H_q^dec, H_p^dec):
    # Sigma_ab = (2/T) * int_(-inf)^(inf) I_a(w) I_b(w) dw/(2pi)
    # I_0(w) = A_q * w^2 / |Fp|^2, A_q = 2*g_th^2 / c^2 = 2*g_th*Vqq
    # I_1(w) = A_p / |Fp|^2,       A_p = 2*g_th^2*w_th^4 / (c^2*Om^2) = 2*g_th*w_th^2*Vpp
    A_q = 2 * g_th**2 / c**2
    A_p = 2 * g_th**2 * w_th**4 / (c**2 * Om**2)
    Vqq = g_th / c**2
    Vpp = g_th * w_th**2 / (c**2 * Om**2)

    Sig00 = sp.simplify((2 / T) * A_q**2 * K4)
    Sig11 = sp.simplify((2 / T) * A_p**2 * K0)
    Sig01 = sp.simplify((2 / T) * A_q * A_p * K2)

    # Check exact normalized dimensionless ratios Sig_ab / (V_a * V_b):
    ratio_00 = sp.simplify(Sig00 / Vqq**2)  # 2 / (T * g_th)
    ratio_11 = sp.simplify(Sig11 / Vpp**2)  # 2 * (g_th^2 + w_th^2) / (T * g_th * w_th^2)
    ratio_01 = sp.simplify(Sig01 / (Vqq * Vpp))
    rho_01 = sp.simplify(Sig01 / sp.sqrt(Sig00 * Sig11))

    # 2. Exact Gaussian Isserlis proof for det(V_hat) = (Vqq + dq)(Vpp + dp) - (Vqp + dc)^2
    # Represent [dq, dp, dc]^T = L * [z1, z2, z3]^T where z1, z2, z3 ~ iid N(0, 1) and L*L^T = C!
    Vqq_s, Vpp_s, Vqp_s = sp.symbols("Vqq_s Vpp_s Vqp_s", real=True)
    l11, l21, l22, l31, l32, l33 = sp.symbols("l11 l21 l22 l31 l32 l33", real=True)
    L = sp.Matrix([[l11, 0, 0], [l21, l22, 0], [l31, l32, l33]])
    C_sym = L * L.T
    z1, z2, z3 = sp.symbols("z1 z2 z3", real=True)
    dvec = L * sp.Matrix([z1, z2, z3])
    dq, dp, dc = dvec[0], dvec[1], dvec[2]

    def gauss_expect(expr: sp.Expr) -> sp.Expr:
        """Exact expectation over iid standard normals z1, z2, z3."""
        poly = sp.Poly(sp.expand(expr), z1, z2, z3)
        moments = {0: 1, 1: 0, 2: 1, 3: 0, 4: 3}
        total = sp.Integer(0)
        for (p1, p2, p3), coeff in poly.terms():
            if p1 % 2 == 0 and p2 % 2 == 0 and p3 % 2 == 0:
                total += coeff * moments[p1] * moments[p2] * moments[p3]
        return sp.expand(total)

    det_hat = (Vqq_s + dq) * (Vpp_s + dp) - (Vqp_s + dc) ** 2
    det_true = Vqq_s * Vpp_s - Vqp_s**2
    e_det_hat = gauss_expect(det_hat)
    jensen_bias_res = sp.simplify((e_det_hat - det_true) - (C_sym[0, 1] - C_sym[2, 2]))

    var_det_exact = sp.expand(gauss_expect((det_hat - e_det_hat) ** 2))
    gvec = sp.Matrix([Vpp_s, Vqq_s, -2 * Vqp_s])
    lin_var = sp.expand((gvec.T * C_sym * gvec)[0])
    quad_var = sp.expand(
        C_sym[0, 0] * C_sym[1, 1]
        + C_sym[0, 1] ** 2
        + 2 * C_sym[2, 2] ** 2
        - 4 * C_sym[0, 2] * C_sym[1, 2]
    )
    isserlis_var_res = sp.simplify(var_det_exact - (lin_var + quad_var))

    # 3. Necessary & sufficient oracle-beating condition on linear variance:
    # Var_lin(det) - Var_lin_oracle(det) = 4*Vqp^2*C22 - 4*Vqp*(Vpp*C02 + Vqq*C12)
    C00, C11, C22, C01, C02, C12 = sp.symbols("C00 C11 C22 C01 C02 C12", real=True)
    C_gen = sp.Matrix([[C00, C01, C02], [C01, C11, C12], [C02, C12, C22]])
    g_orc = sp.Matrix([Vpp_s, Vqq_s, 0])
    oracle_diff = sp.simplify((gvec.T * C_gen * gvec)[0] - (g_orc.T * C_gen * g_orc)[0])
    oracle_diff_expected = 4 * Vqp_s * (Vqp_s * C22 - Vpp_s * C02 - Vqq_s * C12)
    oracle_cond_res = sp.simplify(oracle_diff - oracle_diff_expected)

    # 4. Exact analytical proof of I_2(w) spectral alignment and over-damped sign flip (P1-4):
    # General Gamma=0 identity for K_2(w) = -Re[Hq_cl * conj(Hp_cl)]:
    # Since Hp_cl = ((g_th - i*w)*Hq_cl - g_th/c) / Om, writing Hq_cl = hr + i*hi:
    w_s, hr_s, hi_s, gfb_s = sp.symbols("w_s hr_s hi_s gfb_s", real=True)
    Hq_gen = hr_s + sp.I * hi_s
    Hp_gen = ((g_th - sp.I * w_s) * Hq_gen - g_th / c) / Om
    K2_direct = sp.expand(-sp.re(Hq_gen * sp.conjugate(Hp_gen)))
    K2_identity = sp.expand((g_th / Om) * (hr_s / c - (hr_s**2 + hi_s**2)))
    K2_identity_res = sp.simplify(K2_direct - K2_identity)

    # Viscous feedback G_fb(w) = -i*w*gfb at matched frequency w_th = Om (Gamma = 0):
    # Hq_cl = -i*w*(g_th - Om*gfb) / (c * Fp), Fp = Om^2 - w^2 - i*g_th*w, |Fp|^2 = (Om^2 - w^2)^2 + g_th^2*w^2
    # D_cl = Om^2 - w^2 - i*Om*gfb*w, S_II_cl = |Fp|^2 / |D_cl|^2.
    Fp_m = Om**2 - w_s**2 - sp.I * g_th * w_s
    Fp_m_abs2 = (Om**2 - w_s**2) ** 2 + g_th**2 * w_s**2
    D_cl_m_abs2 = (Om**2 - w_s**2) ** 2 + (Om * gfb_s * w_s) ** 2
    Hq_m = (-sp.I * w_s * (g_th - Om * gfb_s)) / (c * Fp_m)
    hr_m = sp.simplify(sp.re(Hq_m))
    hq_m_abs2 = sp.simplify(sp.expand(Hq_m * sp.conjugate(Hq_m)))
    I2_matched = sp.simplify((g_th / Om) * (hr_m / c - hq_m_abs2) * Fp_m_abs2 / D_cl_m_abs2)
    I2_matched_expected = g_th * gfb_s * (g_th - Om * gfb_s) * w_s**2 / (c**2 * D_cl_m_abs2)
    I2_alignment_signflip_res = sp.simplify(I2_matched - I2_matched_expected)
    # Check exact spectral proportionality I2 / I0 -> const as Om*gfb -> g_th^- (drives rho -> +1)
    # and strict negativity I2 < 0 for all w > 0 when Om*gfb > g_th (over-damped sign flip -> rho < 0),
    # PLUS exact non-commutativity of w_fb -> inf vs eps -> 0^+:
    # (a) Integrating the improper w_fb=inf viscous I2_matched over w in (-inf, inf) via 2nd-order Lyapunov
    #     (int w^2 / |Om^2 - w^2 - i*Om*gfb*w|^2 dw/(2pi) = 1/(2*Om*gfb)) gives V_qp*(1 - Om*gfb/g_th) != V_qp,
    #     dropping exact missing mass g_th*gfb/(2*c^2)!
    # (b) For proper high-pass feedback G_fb = -i*w*gfb*wfb/(wfb - i*w), the missing mass resides in the
    #     high-frequency Lorentzian tail I2_HF(w) = g_th*gfb*wfb / (c^2*(wfb^2 + w^2)), whose exact integral
    #     is g_th*gfb/(2*c^2) (independent of wfb, restoring V_qp identically!) and whose exact Bartlett variance
    #     contribution is Sigma_22_HF = (2/T)*int_0^inf I2_HF(w)^2 dw/pi = (g_th/c^2)^2 * gfb^2 / (2*T*wfb) = O(wfb^-1).
    I0_matched = 2 * g_th**2 * w_s**2 / (c**2 * Fp_m_abs2)
    eps_s = sp.Symbol("eps_s", real=True, positive=True)
    wfb_s = sp.Symbol("wfb_s", real=True, positive=True)
    ratio_I2_I0_near_match = sp.simplify(
        (I2_matched_expected / (eps_s * I0_matched)).subs(gfb_s, (g_th / Om) * (1 - eps_s))
    )
    ratio_I2_I0_limit = sp.simplify(sp.limit(ratio_I2_I0_near_match, eps_s, 0))  # g_th/(2*Om) independent of w_s!

    Vqp_lf_improper = sp.simplify((g_th * gfb_s * (g_th - Om * gfb_s) / c**2) * (1 / (2 * Om * gfb_s)))
    Vqp_exact_sym = g_th**2 / (2 * Om * c**2)
    missing_mass_expected = g_th * gfb_s / (2 * c**2)
    improper_viscous_deficit_res = sp.simplify((Vqp_exact_sym - Vqp_lf_improper) - missing_mass_expected)

    # Derive I2_HF(w) = g_th*gfb*wfb / (c^2*(wfb^2 + w^2)) DIRECTLY via symbolic rescaled limit
    # lim_{wfb -> inf} wfb * I2_proper_hp(u * wfb; wfb) = g_th * gfb / (c^2 * (1 + u^2))
    # from the exact rational integrand N2_hp / (c^2 * |P3(-i*w)|^2) at matched frequency w_th = Om!
    u_s = sp.Symbol("u_s", real=True, positive=True)
    Nq_hp_m = sp.expand((-sp.I * g_th * w_s) * (wfb_s - sp.I * w_s) + sp.I * w_s * Om * gfb_s * wfb_s)
    Fp_star_m = Om**2 - w_s**2 + sp.I * g_th * w_s
    N2_hp_m = sp.expand((g_th / Om) * (sp.re(Nq_hp_m * Fp_star_m * (wfb_s + sp.I * w_s)) - Nq_hp_m * sp.conjugate(Nq_hp_m)))
    P3_hp_m = sp.expand((Om**2 - w_s**2) * (wfb_s - sp.I * w_s) - sp.I * w_s * Om * gfb_s * wfb_s)
    P3_hp_m_abs2 = sp.expand(P3_hp_m * sp.conjugate(P3_hp_m))
    I2_hp_rescaled = sp.simplify((wfb_s * N2_hp_m / (c**2 * P3_hp_m_abs2)).subs(w_s, u_s * wfb_s))
    I2_hf_derived = sp.simplify(sp.limit(I2_hp_rescaled, wfb_s, sp.oo))
    I2_hf_expected_u = g_th * gfb_s / (c**2 * (1 + u_s**2))
    hf_asymptotic_limit_res = sp.simplify(I2_hf_derived - I2_hf_expected_u)

    # Also verify general-Gamma >= 0 HF rescaled limit (arbitrary w_th, Gam >= 0):
    # lim_{wfb -> inf} wfb * I2_proper_hp(u * wfb; wfb, Gam) = (g_th - Gam) * gfb / (c^2 * (1 + u^2)),
    # giving exact lost mass (g_th - Gam) * gfb / (2 * c^2) = V_qq * gfb / 2 for ALL Gamma >= 0!
    D_open_g = Om**2 - w_s**2 - sp.I * Gam * w_s
    G_hp_g = -sp.I * w_s * gfb_s * wfb_s / (wfb_s - sp.I * w_s)
    D_cl_g = sp.together(D_open_g + Om * G_hp_g)
    Fp_g = w_th**2 - w_s**2 - sp.I * g_th * w_s
    Hq_g = (w_th**2 - Om**2 - sp.I * (g_th - Gam) * w_s - Om * G_hp_g) / (c * Fp_g)
    Hp_g = ((g_th - Gam - sp.I * w_s) * Hq_g - (g_th - Gam) / c) / Om
    K2_g = -sp.re(Hq_g * sp.conjugate(Hp_g))
    S_II_g = (Fp_g * sp.conjugate(Fp_g)) / (D_cl_g * sp.conjugate(D_cl_g))
    I2_g_rescaled = sp.simplify((wfb_s * K2_g * S_II_g).subs(w_s, u_s * wfb_s))
    I2_hf_gen_gam = sp.simplify(sp.limit(I2_g_rescaled, wfb_s, sp.oo))
    I2_hf_gen_gam_expected = (g_th - Gam) * gfb_s / (c**2 * (1 + u_s**2))
    hf_gen_gam_limit_res = sp.simplify(I2_hf_gen_gam - I2_hf_gen_gam_expected)

    # Exact HF Lorentzian integrals via 1st-order residue: int_{-inf}^{inf} 1/(wfb^2 + w^2) dw/(2pi) = 1/(2*wfb),
    # int_{-inf}^{inf} 1/(wfb^2 + w^2)^2 dw/(2pi) = 1/(4*wfb^3)
    I2_hf_integral = sp.simplify((g_th * gfb_s * wfb_s / c**2) * (1 / (2 * wfb_s)))
    hf_mass_restore_res = sp.simplify((Vqp_lf_improper + I2_hf_integral) - Vqp_exact_sym)
    # Bartlett Sigma_22_HF = (2/T)*int_0^inf I2_HF^2 dw/pi = (2/T)*int_{-inf}^{inf} I2_HF^2 dw/(2pi)
    Sigma22_hf_exact = sp.simplify((2 / T) * (g_th * gfb_s * wfb_s / c**2) ** 2 * (1 / (4 * wfb_s**3)))
    Vqq_gam0_sym = g_th / c**2
    Sigma22_hf_expected = Vqq_gam0_sym**2 * gfb_s**2 / (2 * T * wfb_s)
    hf_var_res = sp.simplify(Sigma22_hf_exact - Sigma22_hf_expected)

    return {
        "K0_exact": str(K0),
        "K2_exact": str(K2),
        "K4_exact": str(K4),
        "Sigma00_over_Vqq2": str(ratio_00),
        "Sigma11_over_Vpp2": str(ratio_11),
        "Sigma01_over_VqqVpp": str(ratio_01),
        "rho_qq_pp_exact": str(rho_01),
        "jensen_det_bias_formula": "Sigma_01 - Sigma_22",
        "jensen_det_bias_symbolic_residual": str(jensen_bias_res),
        "jensen_det_bias_exact_zero": bool(jensen_bias_res == 0),
        "isserlis_det_var_formula": "g^T Sigma g + Sigma_00*Sigma_11 + Sigma_01^2 + 2*Sigma_22^2 - 4*Sigma_02*Sigma_12",
        "isserlis_det_var_symbolic_residual": str(isserlis_var_res),
        "isserlis_det_var_exact_zero": bool(isserlis_var_res == 0),
        "oracle_beating_diff_formula": str(oracle_diff_expected),
        "oracle_beating_symbolic_residual": str(oracle_cond_res),
        "oracle_beating_exact_zero": bool(oracle_cond_res == 0),
        "K2_general_identity_exact_zero": bool(K2_identity_res == 0),
        "I2_viscous_matched_formula": str(I2_matched_expected),
        "I2_viscous_alignment_signflip_exact_zero": bool(I2_alignment_signflip_res == 0),
        "I2_over_I0_spectral_alignment_limit_freq_indep": str(ratio_I2_I0_limit),
        "I2_over_I0_limit_is_freq_independent": bool(w_s not in ratio_I2_I0_limit.free_symbols),
        "improper_viscous_Vqp_deficit_formula": str(missing_mass_expected),
        "improper_viscous_Vqp_deficit_exact_zero": bool(improper_viscous_deficit_res == 0),
        "hf_tail_asymptotic_limit_formula": str(I2_hf_derived),
        "hf_tail_asymptotic_limit_exact_zero": bool(hf_asymptotic_limit_res == 0),
        "hf_tail_general_Gamma_limit_formula": str(I2_hf_gen_gam),
        "hf_tail_general_Gamma_limit_exact_zero": bool(hf_gen_gam_limit_res == 0),
        "hf_tail_mass_restore_exact_zero": bool(hf_mass_restore_res == 0),
        "hf_tail_Sigma22_formula": str(Sigma22_hf_expected),
        "hf_tail_variance_exact_zero": bool(hf_var_res == 0),
    }


def prove_theorem_3_symbolic() -> dict[str, Any]:
    """SymPy proofs of Theorem 3: symplectic factorization of beta - 1,
    exact analytical gradient nabla_{V^+, V^-} beta for delta-method sigma_beta,
    and classical-quantum boundary margin identity."""
    nu_m, nu_p = sp.symbols("nu_m nu_p", real=True, positive=True)
    Sigma_s = nu_m**2 + nu_p**2
    detV_s = nu_m**2 * nu_p**2
    beta_s = Sigma_s - detV_s
    symp_fact_res = sp.simplify((beta_s - 1) - (1 - nu_m**2) * (nu_p**2 - 1))

    # Exact gradients of beta wrt (Vqq_p, Vpp_p, Vqp_p) and (Vqq_m, Vpp_m, Vqp_m)
    qp, pp, cp, qm, pm, cm, omp, omm = sp.symbols("qp pp cp qm pm cm omp omm", real=True)
    det_p = qp * pp - cp**2
    det_m = qm * pm - cm**2
    beta_v = (omm / omp) * qp * pm + (omp / omm) * pp * qm - 2 * cp * cm - det_p * det_m
    grad_p = [sp.simplify(sp.diff(beta_v, v)) for v in (qp, pp, cp)]
    grad_m = [sp.simplify(sp.diff(beta_v, v)) for v in (qm, pm, cm)]

    # Verify exact Euler-like structure of gradients
    grad_p_exp = [
        (omm / omp) * pm - pp * det_m,
        (omp / omm) * qm - qp * det_m,
        -2 * cm + 2 * cp * det_m,
    ]
    grad_m_exp = [
        (omp / omm) * pp - pm * det_p,
        (omm / omp) * qp - qm * det_p,
        -2 * cp + 2 * cm * det_p,
    ]
    grad_p_res = [sp.simplify(a - b) for a, b in zip(grad_p, grad_p_exp)]
    grad_m_res = [sp.simplify(a - b) for a, b in zip(grad_m, grad_m_exp)]

    return {
        "symplectic_beta_minus_1_residual": str(symp_fact_res),
        "symplectic_beta_minus_1_exact_zero": bool(symp_fact_res == 0),
        "grad_beta_plus": [str(g) for g in grad_p],
        "grad_beta_minus": [str(g) for g in grad_m],
        "grad_beta_identities_exact_zero": bool(all(r == 0 for r in grad_p_res + grad_m_res)),
    }


def mpmath_55digit_oracles(dps: int = 55) -> dict[str, Any]:
    """55-digit mpmath verification of:
      1. CARE solutions & exact theta_opt+ for all 5 Hatakeyama settings.
      2. Exact zero-bias verification at both physical Gamma_0 and synthetic finite Gamma = 0.2*Omega.
      3. Closed-form Bartlett diagonal covariance entries vs 55-digit quadrature.
      4. Exact Oppenheim CQ separability boundary diffusion Delta S_ww^CQ (beta == 1 to < 1e-50).
    """
    with mp.workdps(dps):
        bc = _mp_baseline_constants(dps=dps)

        def exact_theta_opt(p_in: mp.mpf) -> mp.mpf:
            mp_tmp = _mp_mode_riccati(bc, bc["om_p"], p_in, mp.pi / 2, dps=dps)
            zeta_p = mp_tmp["s_ww"] / bc["om_p"]
            return (-mp.mpf("0.5") * mp.atan(2 / zeta_p)) % mp.pi

        th_o60 = exact_theta_opt(mp.mpf("60e-9"))
        th_o500 = exact_theta_opt(mp.mpf("500e-9"))

        settings_mp: dict[str, tuple[mp.mpf, mp.mpf]] = {
            "P30": (mp.mpf("30e-9"), mp.pi / 2),
            "P60": (mp.mpf("60e-9"), mp.pi / 2),
            "Q60": (mp.mpf("60e-9"), mp.pi / 4),
            "O60": (mp.mpf("60e-9"), th_o60),
            "O500": (mp.mpf("500e-9"), th_o500),
        }

        settings_out: dict[str, Any] = {}
        max_ric_res = mp.mpf(0)
        max_symp_res = mp.mpf(0)
        for sid, (p_in, theta) in settings_mp.items():
            vp = _mp_mode_riccati(bc, bc["om_p"], p_in, theta, dps=dps)
            vm = _mp_mode_riccati(bc, bc["om_m"], p_in, theta, dps=dps)
            inv = _mp_two_mirror(vp, vm, dps=dps)
            max_ric_res = max(max_ric_res, vp["riccati_frob_residual"], vm["riccati_frob_residual"])
            max_symp_res = max(max_symp_res, inv["symplectic_factorization_residual"])
            settings_out[sid] = {
                "P_in_nW": float(p_in * 1e9),
                "theta_exact_rad": float(theta),
                "V_plus": [float(vp["Vqq"]), float(vp["Vpp"]), float(vp["Vqp"]), float(vp["detV"])],
                "V_minus": [float(vm["Vqq"]), float(vm["Vpp"]), float(vm["Vqp"]), float(vm["detV"])],
                "w_th_minus_rad_s": float(vm["w_th"]),
                "g_th_minus_rad_s": float(vm["g_th"]),
                "E_N": float(inv["E_N"]),
                "beta": float(inv["beta"]),
                "nu_minus": float(inv["nu_minus"]),
                "riccati_residual_max": float(max(vp["riccati_frob_residual"], vm["riccati_frob_residual"])),
            }

        # Check O500 with rounded table angle 2.988 for explicit transparency
        vp_r = _mp_mode_riccati(bc, bc["om_p"], mp.mpf("500e-9"), mp.mpf("2.988"), dps=dps)
        vm_r = _mp_mode_riccati(bc, bc["om_m"], mp.mpf("500e-9"), mp.mpf("2.988"), dps=dps)
        inv_r = _mp_two_mirror(vp_r, vm_r, dps=dps)

        # Operational Gamma=0 filter evaluated on physical O500 baseline (Gamma_0 / g_th^- = 1.99e-16)
        vm500 = _mp_mode_riccati(bc, bc["om_m"], mp.mpf("500e-9"), th_o500, dps=dps)
        wt, gt, c500, om500, gam500 = vm500["w_th"], vm500["g_th"], vm500["c"], vm500["om"], vm500["gam"]
        # Operational pole-cancelled filter H_q^dec, H_p^dec (no model-rescaled 1 - Gam/g_th prefactor):
        vqq_op_o500 = gt / (c500**2)
        vpp_op_o500 = gt * (wt**2) / (c500**2 * om500**2)
        o500_operational_gam0_bias_qq = abs(vqq_op_o500 - vm500["Vqq"])
        o500_operational_gam0_bias_pp = abs(vpp_op_o500 - vm500["Vpp"])

        # Synthetic finite-Gamma = 0.2 * Om diagnostic:
        # (a) Unadjusted open-loop conjugation H_{q,open}*(D_cl/D_open) -> 10.90% bias
        # (b) Model-rescaled spectral ratio filter -> 0 bias at nominal S_ww, BUT violates Kalman lower bound under dS_ww > 0!
        om_t = mp.mpf("1.0")
        gam_t = mp.mpf("0.2")
        lam_t = mp.mpf("0.5")
        c_t = mp.sqrt(lam_t)
        lth_t = mp.mpf("0.3")
        sww_t = mp.mpf("4.0")
        lam_th_t = c_t * lth_t
        w_th_t = mp.power(om_t**2 * (om_t * (om_t + 2 * lam_th_t) + sww_t * lam_t), mp.mpf("0.25"))
        g_th_t = mp.sqrt(gam_t**2 - 2 * om_t * (om_t + lam_th_t) + 2 * w_th_t**2)
        vqq_t = (g_th_t - gam_t) / lam_t
        vqp_t = (g_th_t - gam_t) ** 2 / (2 * om_t * lam_t)
        vpp_t = vqq_t * (w_th_t**2 / om_t**2 - gam_t * (g_th_t - gam_t) / (2 * om_t**2))

        def quad_mp_inf(fn) -> mp.mpf:
            return mp.quad(lambda u: fn(mp.tan(u)) / (mp.cos(u) ** 2), [0, mp.pi / 4, mp.pi / 2])

        g_fb_t = mp.mpf("1.0")
        w_fb_t = mp.mpf("10.0")

        def eval_finite_gam(w_v: mp.mpf) -> tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
            gfb_v = (-1j * w_v * g_fb_t * w_fb_t) / (w_fb_t - 1j * w_v)
            d_o = om_t**2 - w_v**2 - 1j * w_v * gam_t
            d_c = d_o + om_t * gfb_v
            fp = w_th_t**2 - w_v**2 - 1j * w_v * g_th_t
            s_c = abs(fp) ** 2 / abs(d_c) ** 2
            # Operational Gamma=0 pole-cancelled filter applied at Gamma=0.2 (overestimates by +gam/lam = +0.4)
            hq_op = mp.sqrt(2) * g_th_t * (-1j * w_v) * d_c / (c_t * abs(fp) ** 2)
            # Causal V_qp filter (exact for all Gamma >= 0)
            hq_cl = (w_th_t**2 - om_t**2 - 1j * w_v * (g_th_t - gam_t) - om_t * gfb_v) / (c_t * fp)
            hp_cl = ((g_th_t - gam_t - 1j * w_v) * hq_cl - (g_th_t - gam_t) / c_t) / om_t
            # Unadjusted open-loop conjugation H_{q,open} * (D_cl / D_open)
            hq_o = (w_th_t**2 - om_t**2 - 1j * w_v * (g_th_t - gam_t)) / (c_t * fp)
            hq_o_rel = (hq_o - mp.conj(hq_o)) / mp.sqrt(2)
            s_o = abs(fp) ** 2 / abs(d_o) ** 2
            # Sensitivity of model-rescaled filter under +1% excess white noise dS_ww
            ds_test = mp.mpf("0.04")
            s_c_ex = s_c + (c_t * om_t) ** 2 * ds_test / abs(d_c) ** 2
            hq_rescaled_sq = 2 * g_th_t * (g_th_t - gam_t) * (w_v**2) * abs(d_c) ** 2 / (c_t**2 * abs(fp) ** 4)
            return (
                abs(hq_op) ** 2 * s_c / mp.pi,
                -mp.re(hq_cl * mp.conj(hp_cl)) * s_c / mp.pi,
                abs(hq_o_rel) ** 2 * s_o / mp.pi,
                hq_rescaled_sq * s_c_ex / mp.pi,
            )

        vqq_op_fg = quad_mp_inf(lambda wv: eval_finite_gam(wv)[0])
        vqp_ex_fg = quad_mp_inf(lambda wv: eval_finite_gam(wv)[1])
        vqq_open_conj_fg = quad_mp_inf(lambda wv: eval_finite_gam(wv)[2])
        vqq_rescaled_under_excess = quad_mp_inf(lambda wv: eval_finite_gam(wv)[3])
        # True CARE Vqq under +0.04 excess S_ww at Gamma=0.2:
        w_th_ex = mp.power(om_t**2 * (om_t * (om_t + 2 * lam_th_t) + (sww_t + mp.mpf("0.04")) * lam_t), mp.mpf("0.25"))
        g_th_ex = mp.sqrt(gam_t**2 - 2 * om_t * (om_t + lam_th_t) + 2 * w_th_ex**2)
        vqq_true_under_excess = (g_th_ex - gam_t) / lam_t

        # Verify closed-form Bartlett diagonal submatrix on O500 minus mode vs 55-digit quadrature
        t_meas = mp.mpf("3e6")
        k0_mp = (gt**2 + wt**2) / (4 * gt**3 * wt**6)
        k2_mp = 1 / (4 * gt**3 * wt**2)
        k4_mp = 1 / (4 * gt**3)
        aq_mp = 2 * (gt**2) / (c500**2)
        ap_mp = 2 * (gt**2) * (wt**4) / (c500**2 * om500**2)
        sig00_cf = (2 / t_meas) * aq_mp**2 * k4_mp
        sig11_cf = (2 / t_meas) * ap_mp**2 * k0_mp
        sig01_cf = (2 / t_meas) * aq_mp * ap_mp * k2_mp
        sig_lin_oracle_cf = vqq_op_o500 * vpp_op_o500 * mp.sqrt((2 / (t_meas * gt)) * (4 + (gt / wt) ** 2))

        def o500_i01(wv: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
            fp_sq = (wt**2 - wv**2) ** 2 + (gt * wv) ** 2
            i0 = aq_mp * wv**2 / fp_sq
            i1 = ap_mp / fp_sq
            return i0, i1

        # Split around wt for high-accuracy 55-digit quadrature
        def quad_o500(fn) -> mp.mpf:
            # Rescale w = wt * tan(u) so resonance is centered at u = pi/4!
            return mp.quad(lambda u: fn(wt * mp.tan(u)) * wt / (mp.cos(u) ** 2), [0, mp.pi / 4, mp.pi / 2])

        sig00_q = quad_o500(lambda wv: (2 / t_meas) * o500_i01(wv)[0] ** 2 / mp.pi)
        sig11_q = quad_o500(lambda wv: (2 / t_meas) * o500_i01(wv)[1] ** 2 / mp.pi)
        sig01_q = quad_o500(lambda wv: (2 / t_meas) * o500_i01(wv)[0] * o500_i01(wv)[1] / mp.pi)

        bartlett_diag_rel_err = max(
            abs(sig00_cf - sig00_q) / sig00_q,
            abs(sig11_cf - sig11_q) / sig11_q,
            abs(sig01_cf - sig01_q) / sig01_q,
        )

        # Exact Oppenheim CQ boundary Delta S_ww^CQ for O500 (bisection to 50 digits)
        vp500 = _mp_mode_riccati(bc, bc["om_p"], mp.mpf("500e-9"), th_o500, dps=dps)

        def cq_beta_m1(ds: mp.mpf) -> mp.mpf:
            vm_c = _mp_mode_riccati(bc, bc["om_m"], mp.mpf("500e-9"), th_o500, extra_s_ww=ds, dps=dps)
            return _mp_two_mirror(vp500, vm_c, dps=dps)["beta"] - 1

        lo, hi = mp.mpf(0), vm500["s_ww"] * 2
        while cq_beta_m1(hi) > 0:
            hi *= 2
        for _ in range(180):
            mid = (lo + hi) / 2
            if cq_beta_m1(mid) > 0:
                lo = mid
            else:
                hi = mid
        ds_cq = (lo + hi) / 2
        vm_cq = _mp_mode_riccati(bc, bc["om_m"], mp.mpf("500e-9"), th_o500, extra_s_ww=ds_cq, dps=dps)
        inv_cq = _mp_two_mirror(vp500, vm_cq, dps=dps)
        cq_res = abs(inv_cq["beta"] - 1)

        return {
            "dps": dps,
            "eps_G_55d": float(bc["eps_g"]),
            "Omega_plus_rad_s": float(bc["om_p"]),
            "Omega_minus_rad_s": float(bc["om_m"]),
            "d_gap_um": float(bc["d_gap"] * 1e6),
            "theta_opt_O60_exact_rad": float(th_o60),
            "theta_opt_O500_exact_rad": float(th_o500),
            "o500_dimensionless_filter_ratios": {
                "w_th_over_Om_minus": float(wt / bc["om_m"]),
                "g_th_over_Om_minus": float(gt / bc["om_m"]),
                "half_g_th_over_Om_minus": float(gt / (2 * bc["om_m"])),
                "sigma_qp_hf_floor_g2p0_T3Ms": float(vm500["Vqq"] * mp.mpf("2.0") / mp.sqrt(2 * mp.mpf("3e6") * 10 * bc["om_p"])),
            },
            "settings_exact_theta": settings_out,
            "O500_rounded_table_angle_2p988_check": {
                "E_N": float(inv_r["E_N"]),
                "beta": float(inv_r["beta"]),
                "V_minus": [float(vm_r["Vqq"]), float(vm_r["Vpp"]), float(vm_r["Vqp"]), float(vm_r["detV"])],
            },
            "max_55d_riccati_residual": float(max_ric_res),
            "max_55d_symplectic_factorization_residual": float(max_symp_res),
            "o500_operational_Gamma0_filter_bias_at_physical_Gamma0": {
                "Gamma0_over_g_th_minus": float(gam500 / gt),
                "bias_Vqq": float(o500_operational_gam0_bias_qq),
                "bias_Vpp": float(o500_operational_gam0_bias_pp),
            },
            "finite_Gamma_0p2_diagnostic": {
                "Gamma_over_Omega": 0.2,
                "g_fb": 1.0,
                "causal_filter_bias_Vqp": float(abs(vqp_ex_fg - vqp_t)),
                "operational_Gamma0_filter_conservative_excess_Vqq": float(vqq_op_fg - vqq_t),
                "unadjusted_open_loop_conj_bias_Vqq": float(vqq_open_conj_fg - vqq_t),
                "unadjusted_open_loop_conj_rel_bias_pct": float(100 * abs(vqq_open_conj_fg - vqq_t) / vqq_t),
                "rescaled_filter_kalman_violation_under_excess_Sww": float(vqq_rescaled_under_excess - vqq_true_under_excess),
                "rescaled_filter_violates_kalman_lower_bound": bool(vqq_rescaled_under_excess < vqq_true_under_excess),
            },
            "bartlett_diagonal_closed_form_vs_55d_quad_O500": {
                "Sigma00_cf": float(sig00_cf),
                "Sigma11_cf": float(sig11_cf),
                "Sigma01_cf": float(sig01_cf),
                "rho_qq_pp_cf": float(sig01_cf / mp.sqrt(sig00_cf * sig11_cf)),
                "sigma_lin_oracle_cf": float(sig_lin_oracle_cf),
                "max_rel_diff_vs_55d_quad": float(bartlett_diag_rel_err),
            },
            "oppenheim_cq_boundary_O500_55d": {
                "delta_S_ww_CQ": float(ds_cq),
                "ratio_to_baseline_S_ww": float(ds_cq / vm500["s_ww"]),
                "det_V_plus_CQ": float(vp500["detV"]),
                "det_V_minus_CQ": float(vm_cq["detV"]),
                "V_minus_CQ": [float(vm_cq["Vqq"]), float(vm_cq["Vpp"]), float(vm_cq["Vqp"])],
                "beta_minus_1_residual": float(cq_res),
            },
        }


def main() -> int:
    enforce_thread_caps(max_threads=2)
    t0 = time.perf_counter()

    with stage_timeout(120, label="ws16_stage1_symbolic"):
        th1 = prove_theorem_1_symbolic()
        th2 = prove_theorem_2_symbolic()
        th3 = prove_theorem_3_symbolic()

    with stage_timeout(120, label="ws16_stage1_mpmath55"):
        mp55 = mpmath_55digit_oracles(dps=55)

    elapsed = time.perf_counter() - t0
    out = {
        "stream_id": "ws_16_feedback_gie_detectability",
        "stage": "01_derive",
        "elapsed_s": elapsed,
        "theorem_1_symbolic": th1,
        "theorem_2_symbolic": th2,
        "theorem_3_symbolic": th3,
        "mpmath_55digit_verification": mp55,
    }

    out_path = Path(__file__).resolve().parent / "01_derive.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"Stage 1 (01_derive.py) completed in {elapsed:.2f}s -> {out_path.name}")
    print("Theorem 1 symbolic checks:")
    for k in (
        "record_identity_exact_zero",
        "care_feedback_cancel_exact_zero",
        "spectral_factorization_exact_zero",
        "hq_pole_cancellation_exact_zero",
        "hp_pole_cancellation_exact_zero",
        "operational_Gamma0_exact_zero_bias",
        "kalman_noise_sensitivity_exact_match_Gamma0",
    ):
        print(f"  {k}: {th1[k]}")
    print(f"  finite-Gamma rescaled sensitivity ratio: {th1['finite_Gamma_rescaled_sensitivity_ratio']}")
    print(f"  naive Vqq bias O(g_fb^1): {th1['naive_Vqq_bias_O_gfb1_coeff']}")
    print(f"  naive Vqq bias high-gain viscous slope: {th1['naive_Vqq_bias_high_gain_viscous_slope']}")
    print("Theorem 2 symbolic checks:")
    print(f"  Sigma00/Vqq^2 = {th2['Sigma00_over_Vqq2']}")
    print(f"  Sigma11/Vpp^2 = {th2['Sigma11_over_Vpp2']}")
    print(f"  Sigma01/(Vqq*Vpp) = {th2['Sigma01_over_VqqVpp']}")
    print(f"  rho_qq_pp = {th2['rho_qq_pp_exact']}")
    print(f"  jensen_det_bias_exact_zero: {th2['jensen_det_bias_exact_zero']}")
    print(f"  isserlis_det_var_exact_zero: {th2['isserlis_det_var_exact_zero']}")
    print(f"  oracle_beating_exact_zero: {th2['oracle_beating_exact_zero']}")
    print("Theorem 3 symbolic checks:")
    print(f"  symplectic_beta_minus_1_exact_zero: {th3['symplectic_beta_minus_1_exact_zero']}")
    print(f"  grad_beta_identities_exact_zero: {th3['grad_beta_identities_exact_zero']}")
    print("55-digit mpmath checks:")
    print(f"  max_55d_riccati_residual: {mp55['max_55d_riccati_residual']:.3e}")
    print(f"  max_55d_symplectic_factorization_residual: {mp55['max_55d_symplectic_factorization_residual']:.3e}")
    print(f"  O500 operational Gamma=0 bias at physical Gamma_0 (qq, pp): ({mp55['o500_operational_Gamma0_filter_bias_at_physical_Gamma0']['bias_Vqq']:.3e}, {mp55['o500_operational_Gamma0_filter_bias_at_physical_Gamma0']['bias_Vpp']:.3e})")
    fg = mp55["finite_Gamma_0p2_diagnostic"]
    print(f"  finite_Gamma=0.2 diagnostic: causal Vqp bias={fg['causal_filter_bias_Vqp']:.3e}, unadj conj rel bias={fg['unadjusted_open_loop_conj_rel_bias_pct']:.2f}%, rescaled violates Kalman bound={fg['rescaled_filter_violates_kalman_lower_bound']} ({fg['rescaled_filter_kalman_violation_under_excess_Sww']:+.3e})")
    print(f"  bartlett diagonal closed-form vs 55d quad max rel diff: {mp55['bartlett_diagonal_closed_form_vs_55d_quad_O500']['max_rel_diff_vs_55d_quad']:.3e}")
    print(f"  O500 CQ boundary Delta S_ww = {mp55['oppenheim_cq_boundary_O500_55d']['delta_S_ww_CQ']:.8e}, |beta-1| = {mp55['oppenheim_cq_boundary_O500_55d']['beta_minus_1_residual']:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
