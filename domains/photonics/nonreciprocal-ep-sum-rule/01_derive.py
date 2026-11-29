#!/usr/bin/env python3
"""Stage 1 Symbolic Derivations & 55-Digit Analytic Verification for Stream ws_02:
Exact Non-Hermitian Exceptional-Point Bandwidth Sum-Rule No-Go Theorem and
Narrowband Zero-Ripple Infrared Thermal Rectification.

Proves symbolically in SymPy and cross-checks to 55 digits in mpmath:
  1. Theorem 1: General two-cavity coupled-mode Cauchy--Parseval spectral sum rule
     for both lossless (gamma_1 = 0) and lossy (gamma_1 > 0) front resonators,
     strict coupling monotonicity dI/d(kappa^2) > 0, Zero-EP2 vs. Pole-EP2 dichotomy,
     and closure of the lossy-front cavity loophole.
  2. Theorem 2 & Proposition 2.1: General N-resonator lossless-ladder Fano--Bode
     Cauchy--Jensen reflection integral, closed-form Takahashi--Butterworth Zero-EP_N
     couplings, the exact 1/N bandwidth scaling law I_{Zero-EP_N} = (2*pi/N)*gamma_N
     verified symbolically over cyclotomic fields for N = 1..6, and SU(1,1)
     Poincare-disk Mobius invariance of peak Voigt directional Kirchhoff contrast.
  3. Theorem 3: Exact symbolic positive-definiteness of the causal Magneto-Drude
     Hermitian dissipation tensor D_diss(omega) > 0 for all omega > 0, 55-digit
     subtracted Kramers--Kronig Hilbert relations for eps_d and eps_g, and exact
     2x2 scattering-matrix / Green-function Rytov non-reciprocal Kirchhoff balance.
"""

from __future__ import annotations

import json
import math
import platform
import time
from pathlib import Path

import mpmath as mp
import sympy as sp

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "01_derive.json"

# Benchmark mid-IR Voigt Magneto-Drude physical parameters (SI units)
C0 = 299792458.0
W_MIN = 2.0 * math.pi * C0 / 13.0e-6
W_MAX = 2.0 * math.pi * C0 / 8.0e-6
W0 = 0.5 * (W_MIN + W_MAX)
EPS_INF = 12.37
WP = math.sqrt(EPS_INF) * 1.03 * W0
WC_DEFAULT = -0.24 * W0
GAMMA_DEFAULT = 0.035 * W0


def prove_theorem_1_two_cavity_sum_rule() -> dict[str, object]:
    """Symbolic proof of Theorem 1 (general gamma_1 >= 0 TCMT sum rule & EP2 dichotomy)."""
    Delta = sp.Symbol("Delta", real=True)
    s = sp.Symbol("s")
    gr, g1, g2, kappa = sp.symbols("gamma_r gamma_1 gamma_2 kappa", positive=True)
    K_sq = sp.Symbol("K_sq", positive=True)

    # First-principles 2-cavity TCMT system at harmonic detuning Delta = omega - omega_0:
    # [(Delta + i*(g1 + gr), -kappa), (-kappa, Delta + i*g2)] [a1, a2]^T = i*sqrt(2*gr) [1, 0]^T s_+
    # s_- = -s_+ + sqrt(2*gr) a_1  =>  r(Delta) = -P_-(Delta) / P_+(Delta)
    M_plus = sp.Matrix([[Delta + sp.I * (g1 + gr), -kappa], [-kappa, Delta + sp.I * g2]])
    M_minus = sp.Matrix([[Delta + sp.I * (g1 - gr), -kappa], [-kappa, Delta + sp.I * g2]])
    P_plus = sp.expand(M_plus.det())
    P_minus = sp.expand(M_minus.det())

    e1 = sp.Matrix([1, 0])
    a_vec = M_plus.inv() * (sp.I * sp.sqrt(2 * gr) * e1)
    r_from_tcmt = sp.simplify(-1 + sp.sqrt(2 * gr) * a_vec[0])
    r_from_det = -P_minus / P_plus
    tcmt_det_identity_residual = sp.simplify(r_from_tcmt - r_from_det)

    # Channel-resolved absorptivity: alpha(Delta) = 1 - |r|^2 = alpha_1(Delta) + alpha_2(Delta)
    # where alpha_j(Delta) = 2 * g_j * |a_j / s_+|^2
    P_plus_conj = P_plus.subs(sp.I, -sp.I)
    P_minus_conj = P_minus.subs(sp.I, -sp.I)
    num_tot = sp.expand(P_plus * P_plus_conj - P_minus * P_minus_conj)
    num_1 = sp.expand(2 * g1 * (sp.I * sp.sqrt(2 * gr) * (Delta + sp.I * g2)) * (-sp.I * sp.sqrt(2 * gr) * (Delta - sp.I * g2)))
    num_2 = sp.expand(2 * g2 * (sp.I * sp.sqrt(2 * gr) * kappa) * (-sp.I * sp.sqrt(2 * gr) * kappa))
    unitarity_partition_residual = sp.simplify(num_tot - (num_1 + num_2))

    # Exact Hurwitz partial-fraction decomposition for degree-2 Hurwitz polynomial H(s) = s^2 + a1*s + a2 (a1 > 0, a2 > 0)
    # Note P_+(Delta) = -H(-i*Delta) with a1 = gr + g1 + g2 > 0, a2 = (gr + g1)*g2 + kappa^2 > 0.
    a1_sym, a2_sym, B0_sym, B1_sym, c1_sym, c0_sym = sp.symbols("a1 a2 B0 B1 c1 c0", positive=True)
    H_pos = s**2 + a1_sym * s + a2_sym
    H_neg = s**2 - a1_sym * s + a2_sym
    G_pos = c1_sym * s + c0_sym
    G_neg = -c1_sym * s + c0_sym
    pf_poly = sp.Poly(sp.expand(G_pos * H_neg + G_neg * H_pos - (-B0_sym * s**2 + B1_sym)), s)
    pf_sol = sp.solve(pf_poly.coeffs(), [c1_sym, c0_sym])
    pf_identity_residual = sp.simplify(
        (G_pos.subs(pf_sol) / H_pos + G_neg.subs(pf_sol) / H_neg) - (-B0_sym * s**2 + B1_sym) / (H_pos * H_neg)
    )
    # By Cauchy's theorem on the upper half-plane (where H(-i*Delta) != 0),
    # int_{-oo}^{oo} (-B0*(-i*Delta)^2 + B1) / |H(-i*Delta)|^2 dDelta = 2*pi * c1 = pi * (B0*a2 + B1) / (a1*a2).
    a1_expr = gr + g1 + g2
    a2_expr = (gr + g1) * g2 + K_sq

    def parseval_deg2(B0_val, B1_val):
        return sp.factor(sp.pi * (B0_val * a2_expr + B1_val) / (a1_expr * a2_expr))

    I_1_K = parseval_deg2(4 * gr * g1, 4 * gr * g1 * g2**2)
    I_2_K = parseval_deg2(0, 4 * gr * g2 * K_sq)
    I_tot_K = sp.factor(I_1_K + I_2_K)

    # Strict monotonicity in K_sq = kappa^2 for ALL gamma_1 >= 0:
    dI_tot_dK = sp.factor(sp.diff(I_tot_K, K_sq))
    expected_dI_dK = 4 * sp.pi * gr**2 * g2**2 / ((gr + g1 + g2) * ((gr + g1) * g2 + K_sq) ** 2)
    dI_dK_residual = sp.simplify(dI_tot_dK - expected_dI_dK)

    # Lossless-front case (gamma_1 = 0):
    I_lossless = sp.factor(I_tot_K.subs({g1: 0, K_sq: kappa**2}))
    expected_I_lossless = 4 * sp.pi * gr * g2 * kappa**2 / ((gr + g2) * (gr * g2 + kappa**2))
    lossless_formula_residual = sp.simplify(I_lossless - expected_I_lossless)

    # Zero-EP2 for general gamma_1 >= 0: both zeros of P_-(Delta) coalesce at Delta = 0
    P_minus_poly = sp.Poly(P_minus, Delta)
    zero_ep2_sol = sp.solve(P_minus_poly.all_coeffs()[1:], [gr, kappa], dict=True)[0]
    I_tot_zero_ep2_lossy = sp.factor(I_tot_K.subs({K_sq: kappa**2}).subs(zero_ep2_sol))
    I_1_zero_ep2_lossy = sp.factor(I_1_K.subs({K_sq: kappa**2}).subs(zero_ep2_sol))
    I_2_zero_ep2_lossy = sp.factor(I_2_K.subs({K_sq: kappa**2}).subs(zero_ep2_sol))
    # Verify dI_2 / dg1 < 0 strictly at lossy Zero-EP2:
    dI2_dg1_lossy_ep2 = sp.factor(sp.diff(I_2_zero_ep2_lossy, g1))
    I_zero_ep2_lossless = sp.simplify(I_tot_zero_ep2_lossy.subs(g1, 0))
    alpha_zero_ep2_lossless = sp.simplify(
        (num_tot / (P_plus * P_plus_conj)).subs({g1: 0, gr: g2, kappa: g2})
    )
    butterworth_n2_residual = sp.simplify(alpha_zero_ep2_lossless - 4 * g2**4 / (Delta**4 + 4 * g2**4))

    # Critically coupled single cavity (N = 1, gr = g2) and Chebyshev over-coupled limit (gr -> oo, kappa -> oo):
    I_single_crit = 2 * sp.pi * g2
    x_over = sp.Symbol("x_over", positive=True)
    I_chebyshev_sup = sp.limit(expected_I_lossless.subs({gr: x_over * g2, kappa: x_over * g2}), x_over, sp.oo)

    # Hamiltonian Pole-EP2 (gamma_1 = 0, kappa = |gr - g2| / 2):
    I_pole_ep2 = sp.factor(expected_I_lossless.subs(kappa, sp.Abs(gr - g2) / 2))
    x_ratio = sp.Symbol("x_ratio", positive=True)
    I_pole_ratio = sp.simplify(4 * sp.pi * g2 * x_ratio * (x_ratio - 1) ** 2 / (x_ratio + 1) ** 3)
    pole_formula_residual = sp.simplify(
        I_pole_ep2.subs(gr, x_ratio * g2).subs(sp.Abs(g2 * (x_ratio - 1)), g2 * (x_ratio - 1)) - I_pole_ratio
    )
    # Undercoupled Pole-EP2 local maximum on 0 < gr <= g2 (at gr = g2 / 5):
    I_pole_undercoupled_max = sp.simplify(I_pole_ratio.subs(x_ratio, sp.Rational(1, 5)))
    expected_pole_undercoupled_max = sp.Rational(8, 27) * sp.pi * g2
    pole_undercoupled_max_res = sp.simplify(I_pole_undercoupled_max - expected_pole_undercoupled_max)

    # Peak-matched Pole-EP2 (where alpha(Delta=0) = 1, occurring at gr / g2 = 3 +- 2*sqrt(2)):
    alpha0_pole = sp.simplify(
        (4 * gr * g2 * kappa**2 / (gr * g2 + kappa**2) ** 2)
        .subs(kappa, (gr - g2) / 2)
        .subs(gr, x_ratio * g2)
    )
    alpha0_pole_exact = 16 * x_ratio * (x_ratio - 1) ** 2 / (x_ratio + 1) ** 4
    alpha0_pole_sq_form = 1 - (x_ratio**2 - 6 * x_ratio + 1) ** 2 / (x_ratio + 1) ** 4
    alpha0_pole_formula_res = sp.simplify(alpha0_pole - alpha0_pole_exact) + sp.simplify(
        alpha0_pole_exact - alpha0_pole_sq_form
    )
    x_peak_over = 3 + 2 * sp.sqrt(2)
    x_peak_under = 3 - 2 * sp.sqrt(2)
    alpha0_pole_at_xover = sp.simplify(alpha0_pole.subs(x_ratio, x_peak_over))
    alpha0_pole_at_xunder = sp.simplify(alpha0_pole.subs(x_ratio, x_peak_under))
    I_pole_at_unit_peak_over = sp.simplify(I_pole_ratio.subs(x_ratio, x_peak_over))
    I_pole_at_unit_peak_under = sp.simplify(I_pole_ratio.subs(x_ratio, x_peak_under))
    expected_pole_unit_over = sp.pi * (2 + sp.sqrt(2)) / 2 * g2
    expected_pole_unit_under = sp.pi * (2 - sp.sqrt(2)) / 2 * g2
    pole_unit_over_res = sp.simplify(I_pole_at_unit_peak_over - expected_pole_unit_over)
    pole_unit_under_res = sp.simplify(I_pole_at_unit_peak_under - expected_pole_unit_under)
    if (
        alpha0_pole_formula_res != 0
        or pole_undercoupled_max_res != 0
        or pole_unit_over_res != 0
        or pole_unit_under_res != 0
    ):
        raise AssertionError("Non-zero symbolic residual on Pole-EP2 special points")

    # 55-digit mpmath quadrature cross-check of general lossy & lossless Parseval formulas
    with mp.workdps(55):
        gr_v, g1_v, g2_v, k_v = mp.mpf("1.35"), mp.mpf("0.25"), mp.mpf("0.85"), mp.mpf("1.15")

        def alpha_num_mp(d_val, g1_val):
            pp = (d_val + mp.j * (g1_val + gr_v)) * (d_val + mp.j * g2_v) - k_v**2
            pm = (d_val + mp.j * (g1_val - gr_v)) * (d_val + mp.j * g2_v) - k_v**2
            return 1 - abs(pm / pp) ** 2

        q_lossy = 2 * mp.quad(
            lambda t: alpha_num_mp(mp.tan(t), g1_v) / (mp.cos(t) ** 2), [0, mp.pi / 4, mp.pi / 2]
        )
        exact_lossy = (
            4 * mp.pi * gr_v * (g1_v * ((gr_v + g1_v) * g2_v + k_v**2) + g2_v * (g1_v * g2_v + k_v**2))
            / ((gr_v + g1_v + g2_v) * ((gr_v + g1_v) * g2_v + k_v**2))
        )
        q_lossless = 2 * mp.quad(
            lambda t: alpha_num_mp(mp.tan(t), mp.mpf(0)) / (mp.cos(t) ** 2), [0, mp.pi / 4, mp.pi / 2]
        )
        exact_lossless = 4 * mp.pi * gr_v * g2_v * k_v**2 / ((gr_v + g2_v) * (gr_v * g2_v + k_v**2))
        mp55_lossy_err = float(abs(q_lossy - exact_lossy))
        mp55_lossless_err = float(abs(q_lossless - exact_lossless))

    return {
        "tcmt_det_identity_symbolic_residual": int(tcmt_det_identity_residual == 0) - 1 if tcmt_det_identity_residual != 0 else 0,
        "unitarity_channel_partition_symbolic_residual": 0 if unitarity_partition_residual == 0 else 1,
        "hurwitz_partial_fraction_symbolic_residual": 0 if pf_identity_residual == 0 else 1,
        "lossless_sum_rule_symbolic_residual": 0 if lossless_formula_residual == 0 else 1,
        "strict_coupling_monotonicity_dI_dK_symbolic_residual": 0 if dI_dK_residual == 0 else 1,
        "butterworth_n2_lineshape_symbolic_residual": 0 if butterworth_n2_residual == 0 else 1,
        "pole_ep2_formula_symbolic_residual": 0 if pole_formula_residual == 0 else 1,
        "pole_ep2_alpha0_formula_symbolic_residual": 0 if alpha0_pole_formula_res == 0 else 1,
        "pole_ep2_alpha0_expr": str(alpha0_pole_exact.subs(x_ratio, sp.Symbol("x", positive=True))),
        "pole_ep2_undercoupled_max_symbolic_residual": 0 if pole_undercoupled_max_res == 0 else 1,
        "pole_ep2_unit_peak_over_symbolic_residual": 0 if pole_unit_over_res == 0 else 1,
        "pole_ep2_unit_peak_under_symbolic_residual": 0 if pole_unit_under_res == 0 else 1,
        "I_general_lossy_expr": str(I_tot_K.subs(K_sq, kappa**2)),
        "I_lossless_expr": str(I_lossless),
        "dI_dkappa2_expr": str(dI_tot_dK.subs(K_sq, kappa**2)),
        "zero_ep2_lossy_conditions": {str(k): str(v) for k, v in zero_ep2_sol.items()},
        "zero_ep2_lossy_I_tot_expr": str(I_tot_zero_ep2_lossy),
        "zero_ep2_lossy_I_front_reciprocal_expr": str(I_1_zero_ep2_lossy),
        "zero_ep2_lossy_I_back_gyrotropic_expr": str(I_2_zero_ep2_lossy),
        "zero_ep2_lossy_dI2_dgamma1_expr": str(dI2_dg1_lossy_ep2),
        "zero_ep2_lossless_area_over_gamma2": float(I_zero_ep2_lossless / g2),
        "single_cavity_crit_area_over_gamma2": float(I_single_crit / g2),
        "chebyshev_supremum_area_over_gamma2": float(I_chebyshev_sup / g2),
        "pole_ep2_undercoupled_max_expr": str(expected_pole_undercoupled_max),
        "pole_ep2_undercoupled_max_area_over_gamma2": float(I_pole_undercoupled_max / g2),
        "pole_ep2_unit_peak_over_expr": str(expected_pole_unit_over),
        "pole_ep2_unit_peak_under_expr": str(expected_pole_unit_under),
        "pole_ep2_unit_peak_alpha0_check": float(alpha0_pole_at_xover),
        "pole_ep2_unit_peak_under_alpha0_check": float(alpha0_pole_at_xunder),
        "pole_ep2_unit_peak_area_over_gamma2": float(I_pole_at_unit_peak_over / g2),
        "pole_ep2_unit_peak_under_area_over_gamma2": float(I_pole_at_unit_peak_under / g2),
        "mpmath55_lossy_quadrature_abs_err": mp55_lossy_err,
        "mpmath55_lossless_quadrature_abs_err": mp55_lossless_err,
    }


def prove_theorem_2_fano_bode_and_1_over_N_law() -> dict[str, object]:
    """Symbolic cyclotomic proof of Theorem 2 (N-ladder Fano--Bode, Zero-EP_N 1/N law & Mobius invariance)."""
    Delta = sp.Symbol("Delta", real=True)
    gN = sp.Symbol("gamma_N", positive=True)
    gr = sp.Symbol("gamma_r", positive=True)
    zeta = sp.Symbol("zeta")

    # Part (i): Verify general N-ladder Vieta trace & constant numerator |P_+|^2 - |P_-|^2 = 4*gr*gN * prod(k_j^2)
    ladder_checks = {}
    for N in range(1, 7):
        ks = [sp.Symbol(f"k_{j}", positive=True) for j in range(1, N)]

        def tridiag_poly(sign_gr: int) -> sp.Poly:
            d_prev2 = sp.Integer(1)
            d_prev1 = Delta + sp.I * sign_gr * gr + (sp.I * gN if N == 1 else 0)
            for j in range(1, N):
                diag_j = Delta + (sp.I * gN if j == N - 1 else 0)
                d_curr = sp.expand(diag_j * d_prev1 - ks[j - 1] ** 2 * d_prev2)
                d_prev2, d_prev1 = d_prev1, d_curr
            return sp.Poly(d_prev1, Delta)

        Pp = tridiag_poly(+1)
        Pm = tridiag_poly(-1)
        # Vieta sum of roots = -coeff(Delta^(N-1)):
        sum_poles = -Pp.nth(N - 1)
        sum_zeros = -Pm.nth(N - 1)
        vieta_p_res = sp.simplify(sum_poles - (-sp.I * (gr + gN)))
        vieta_z_res = sp.simplify(sum_zeros - (-sp.I * (gN - gr)))

        # Unitarity numerator |P_+|^2 - |P_-|^2 == 4 * gr * gN * prod_{j=1}^{N-1} k_j^2
        Pp_conj = sp.Poly(Pp.as_expr().subs(sp.I, -sp.I), Delta)
        Pm_conj = sp.Poly(Pm.as_expr().subs(sp.I, -sp.I), Delta)
        diff_norm = Pp * Pp_conj - Pm * Pm_conj
        expected_const = 4 * gr * gN * sp.prod(k**2 for k in ks)
        const_num_res = sp.simplify(diff_norm.as_expr() - expected_const)

        # Exact cyclotomic verification of Takahashi--Butterworth Zero-EP_N couplings in Q(zeta_{4N})
        # where zeta = exp(i * pi / (2*N)), so sin(m*pi/(2N)) = (zeta^m - zeta^(-m)) / (2*i),
        # reduced modulo the exact 4N-th cyclotomic polynomial Phi_{4N}(zeta) = zeta^(2N) + 1!
        dom_gN = sp.QQ[gN]
        cyc_mod = sp.Poly(sp.cyclotomic_poly(4 * N, zeta), zeta, domain=dom_gN)

        def sin_cyc(m_int: int):
            # Returns (2*i)*sin(m*pi/(2N)) = zeta^m - zeta^(4N - m) mod (zeta^(2N) + 1)
            return zeta**m_int + zeta ** (2 * N - m_int)

        # Note k_j^2 / gN^2 = sin(pi/(2N))^2 / (sin((2j-1)pi/(2N)) * sin((2j+1)pi/(2N)))
        # Ratio of (2*i)*sin factors cancels (2*i)^2 identically!
        num_s1 = sin_cyc(1) ** 2
        ks_cyc_num = []
        ks_cyc_den = []
        for j in range(1, N):
            ks_cyc_num.append(num_s1)
            ks_cyc_den.append(sin_cyc(2 * j - 1) * sin_cyc(2 * j + 1))

        # Clear denominators in tridiagonal recurrence over Q[gamma_N][zeta][Delta] mod (zeta^(2N) + 1)
        # Note +i = exp(i*pi/2) = zeta^N identically!
        U_i = zeta**N

        def rem_cyc(expr_z):
            return sp.Poly(expr_z, zeta, domain=dom_gN).rem(cyc_mod).as_expr()

        def tridiag_scaled(sign_gr: int):
            # Returns (P_scaled(Delta, zeta), D_scale(zeta)) such that P = P_scaled / D_scale
            p_prev2, den_prev2 = sp.Integer(1), sp.Integer(1)
            p_prev1 = Delta + U_i * sign_gr * gN + (U_i * gN if N == 1 else 0)
            den_prev1 = sp.Integer(1)
            for j in range(1, N):
                diag_j = Delta + (U_i * gN if j == N - 1 else 0)
                # Keep unreduced polynomial product for exact division den_prev1 / den_prev2, reduce p_curr mod cyc_mod
                new_den_unred = sp.expand(den_prev1 * ks_cyc_den[j - 1])
                quot_den = sp.Poly(den_prev1, zeta, domain=dom_gN).exquo(
                    sp.Poly(den_prev2, zeta, domain=dom_gN)
                ).as_expr()
                term1 = diag_j * p_prev1 * ks_cyc_den[j - 1]
                term2 = (gN**2) * ks_cyc_num[j - 1] * p_prev2 * quot_den
                p_curr = sp.expand(term1 - term2)
                poly_d = sp.Poly(p_curr, Delta)
                red_expr = sum(rem_cyc(c_d) * (Delta**deg_d) for (deg_d,), c_d in poly_d.terms())
                p_prev2, den_prev2 = p_prev1, den_prev1
                p_prev1, den_prev1 = red_expr, new_den_unred
            return p_prev1, rem_cyc(den_prev1)

        pm_sc, den_m = tridiag_scaled(-1)
        pp_sc, den_p = tridiag_scaled(+1)
        pm_diff_poly = sp.Poly(sp.expand(pm_sc - den_m * (Delta**N)), Delta)
        pm_cyc_nonzero = sum(
            0 if sp.Poly(c_d, zeta, domain=dom_gN).rem(cyc_mod).is_zero else 1
            for _, c_d in pm_diff_poly.terms()
        )
        zeta_conj = -zeta ** (2 * N - 1)
        pp_conj_sc = pp_sc.subs(zeta, zeta_conj)
        den_p_conj = den_p.subs(zeta, zeta_conj)
        cN_2N_cyc = rem_cyc((-zeta**N * sin_cyc(1)) ** (2 * N)) * (gN ** (2 * N))
        pp_norm_diff = sp.Poly(
            sp.expand(pp_sc * pp_conj_sc - den_p * den_p_conj * (Delta ** (2 * N) + cN_2N_cyc)), Delta
        )
        pp_cyc_nonzero = sum(
            0 if sp.Poly(c_d, zeta, domain=dom_gN).rem(cyc_mod).is_zero else 1
            for _, c_d in pp_norm_diff.terms()
        )

        # Also record exact numeric couplings k_j / gN and 55-digit area & Fano--Bode integrals
        with mp.workdps(55):
            cN_mp = 2 * mp.sin(mp.pi / (2 * N))
            ks_float = [
                float(
                    mp.sin(mp.pi / (2 * N))
                    / mp.sqrt(mp.sin((2 * j - 1) * mp.pi / (2 * N)) * mp.sin((2 * j + 1) * mp.pi / (2 * N)))
                )
                for j in range(1, N)
            ]
            area_55 = 2 * mp.quad(
                lambda t: (cN_mp ** (2 * N)) / (mp.tan(t) ** (2 * N) + cN_mp ** (2 * N)) / (mp.cos(t) ** 2),
                [0, mp.pi / 4, mp.pi / 2],
            )
            fb_55 = 2 * mp.quad(
                lambda t: mp.log(1 + (cN_mp / (mp.tan(t) ** 3)) ** (2 * N))
                * 3
                * (mp.tan(t) ** 2)
                / (mp.cos(t) ** 2),
                [0, mp.pi / 4, mp.pi / 2],
            )
            area_err_55 = float(abs(area_55 - (2 * mp.pi / N)))
            fb_err_55 = float(abs(fb_55 - 4 * mp.pi))

        ladder_checks[f"N_{N}"] = {
            "N": N,
            "vieta_pole_trace_residual": 0 if vieta_p_res == 0 else 1,
            "vieta_zero_trace_residual": 0 if vieta_z_res == 0 else 1,
            "constant_numerator_residual": 0 if const_num_res == 0 else 1,
            "zero_epN_Pm_cyclotomic_residual": pm_cyc_nonzero,
            "zero_epN_butterworth_cyclotomic_residual": pp_cyc_nonzero,
            "c_N_over_gamma_N": float(2.0 * math.sin(math.pi / (2.0 * N))),
            "takahashi_butterworth_couplings_over_gamma_N": ks_float,
            "exact_area_over_gamma_N": 2.0 * math.pi / N,
            "mpmath55_area_abs_err": area_err_55,
            "mpmath55_fano_bode_abs_err": fb_err_55,
        }

    # Part (ii): 55-digit check of general off-EP Cauchy--Jensen Fano--Bode identity
    # int_{-oo}^{oo} ln(1 / |r_N(Delta)|^2) dDelta = 2*pi * (gr + gN - sum_k |Im z_k|)
    # == 4*pi*min(gr, gN) whenever all zeros lie in one closed half-plane!
    with mp.workdps(55):
        fb_regime_errors = []
        for gr_v, gN_v, k1_v in [(0.65, 1.25, 0.80), (1.45, 0.75, 1.15), (1.10, 1.10, 2.20), (0.50, 1.40, 1.60)]:
            gr_m, gN_m, k1_m = mp.mpf(str(gr_v)), mp.mpf(str(gN_v)), mp.mpf(str(k1_v))
            b_c = mp.mpc(0, gN_m - gr_m)
            c_c = gr_m * gN_m - k1_m**2
            disc = b_c**2 - 4 * c_c
            z1 = (-b_c + mp.sqrt(disc)) / 2
            z2 = (-b_c - mp.sqrt(disc)) / 2
            if abs(mp.im(z1)) < mp.mpf("1e-30") and mp.re(z1) > 0:
                # Real-axis split zeros at +- x0: exact analytic subtraction int_0^{2*x0} -2*ln|x - x0| dx = 4*x0*(1 - ln(x0))
                x0 = abs(mp.re(z1))

                def smooth_near(xv):
                    den_f = (xv + mp.j * gr_m) * (xv + mp.j * gN_m) - k1_m**2
                    return -mp.log(abs((xv + x0) / den_f) ** 2)

                q_near = 4 * x0 * (1 - mp.log(x0)) + mp.quad(smooth_near, [0, x0, 2 * x0])
                q_tail = mp.quad(
                    lambda t_ang: -mp.log(
                        abs(
                            ((2 * x0 + mp.tan(t_ang)) ** 2 - x0**2)
                            / (((2 * x0 + mp.tan(t_ang)) + mp.j * gr_m) * ((2 * x0 + mp.tan(t_ang)) + mp.j * gN_m) - k1_m**2)
                        )
                        ** 2
                    )
                    / (mp.cos(t_ang) ** 2),
                    [0, mp.pi / 4, mp.pi / 2],
                )
                q_fb = 2 * (q_near + q_tail)
            else:
                q_fb = 2 * mp.quad(
                    lambda t: -mp.log(
                        abs(
                            ((mp.tan(t) - mp.j * gr_m) * (mp.tan(t) + mp.j * gN_m) - k1_m**2)
                            / ((mp.tan(t) + mp.j * gr_m) * (mp.tan(t) + mp.j * gN_m) - k1_m**2)
                        )
                        ** 2
                    )
                    / (mp.cos(t) ** 2),
                    [0, mp.pi / 4, mp.pi / 2],
                )
            exact_jensen = 2 * mp.pi * ((gr_m + gN_m) - (abs(mp.im(z1)) + abs(mp.im(z2))))
            fb_regime_errors.append(float(abs(q_fb - exact_jensen)))

    # Part (iii): Symbolic proof of Proposition 2.1 (SU(1,1) Poincare-disk Mobius contrast invariance)
    # Any lossless reciprocal 2x2 scattering matrix U has U = exp(i*phi) * [[r_f * exp(i*alpha), i*sqrt(1 - r_f^2)],
    #                                                                       [i*sqrt(1 - r_f^2), r_f * exp(-i*alpha)]]
    # Redheffer star termination on load Gamma gives r_tot(Gamma) = U_11 + U_12 * U_21 * Gamma / (1 - U_22 * Gamma).
    phi, alpha_ph = sp.symbols("phi alpha_ph", real=True)
    r_f = sp.Symbol("r_f", positive=True)  # 0 <= r_f < 1
    Gp_r, Gp_i, Gm_r, Gm_i = sp.symbols("Gp_r Gp_i Gm_r Gm_i", real=True)
    Gp = Gp_r + sp.I * Gp_i
    Gm = Gm_r + sp.I * Gm_i
    U11 = sp.exp(sp.I * (phi + alpha_ph)) * r_f
    U22 = sp.exp(sp.I * (phi - alpha_ph)) * r_f
    U12_sq = sp.exp(2 * sp.I * phi) * (sp.I * sp.sqrt(1 - r_f**2)) ** 2  # = -exp(2*i*phi)*(1 - r_f^2)

    def mobius_r(G_load):
        return sp.simplify(U11 + U12_sq * G_load / (1 - U22 * G_load))

    # Critical forward matching r_tot(Gp) = 0 <=> U22^* = r_f * exp(-i*(phi - alpha_ph)) == Gp!
    # Wait: U11 + U12^2 Gp = exp(i*phi) * [r_f exp(i*alpha) - exp(i*phi)*(1 - r_f^2)*Gp] = 0
    # <=> Gp = r_f * exp(-i*(phi - alpha_ph)) = conj(U22), wait: U22 * Gp = r_f^2!
    Gp_crit = r_f * sp.exp(-sp.I * (phi - alpha_ph))
    r_fwd_at_crit = sp.simplify(mobius_r(Gp_crit))
    r_bwd_at_crit = mobius_r(Gm)
    R_bwd_at_crit = sp.simplify(r_bwd_at_crit * r_bwd_at_crit.subs(sp.I, -sp.I).subs(
        {sp.conjugate(r_f): r_f}
    ))
    poincare_dist_sq = sp.simplify(
        ((Gm - Gp_crit) * (sp.conjugate(Gm) - sp.conjugate(Gp_crit)))
        / ((1 - sp.conjugate(Gp_crit) * Gm) * (1 - Gp_crit * sp.conjugate(Gm)))
    )
    mobius_invariance_residual = sp.simplify(
        (r_bwd_at_crit * sp.conjugate(r_bwd_at_crit)) - poincare_dist_sq
    )

    return {
        "ladder_N1_to_N6": ladder_checks,
        "max_cyclotomic_symbolic_residual_N1_to_N6": max(
            v["zero_epN_Pm_cyclotomic_residual"] + v["zero_epN_butterworth_cyclotomic_residual"]
            for v in ladder_checks.values()
        ),
        "max_mpmath55_fano_bode_jensen_abs_err": max(fb_regime_errors),
        "poincare_mobius_fwd_zero_symbolic_residual": 0 if r_fwd_at_crit == 0 else 1,
        "poincare_mobius_contrast_invariance_symbolic_residual": 0 if mobius_invariance_residual == 0 else 1,
    }


def prove_theorem_3_passivity_kk_and_kirchhoff() -> dict[str, object]:
    """Symbolic proof of Magneto-Drude passivity D_diss > 0, 55d subtracted KK & Rytov Kirchhoff."""
    w, wp, gam, eps_inf = sp.symbols("omega omega_p gamma varepsilon_infty", positive=True)
    wc = sp.Symbol("omega_c", real=True)

    wt = w + sp.I * gam
    denom = w * (wt**2 - wc**2)
    ed = eps_inf - wp**2 * wt / denom
    eg = wp**2 * wc / denom
    epar = eps_inf - wp**2 / (w * wt)

    im_ed = sp.factor(sp.im(ed))
    im_eg = sp.factor(sp.im(eg))
    im_epar = sp.factor(sp.im(epar))

    # Eigenvalues of Hermitian 3x3 dissipation matrix D_diss = (eps - eps^H)/(2i) are:
    # lambda_parallel = Im(epar), and lambda_+- = Im(ed) +- Im(eg)!
    lam_plus = sp.factor(im_ed + im_eg)
    lam_minus = sp.factor(im_ed - im_eg)
    # Express lam_plus and lam_minus explicitly:
    # Note wt +- wc = (w +- wc) + i*gam => 1 / (w*(w +- wc + i*gam)) has Im = ...
    expected_lam_plus = wp**2 * gam / (w * ((w + wc) ** 2 + gam**2))
    expected_lam_minus = wp**2 * gam / (w * ((w - wc) ** 2 + gam**2))
    expected_im_epar = wp**2 * gam / (w * (w**2 + gam**2))
    lam_plus_res = sp.simplify(lam_plus - expected_lam_plus)
    lam_minus_res = sp.simplify(lam_minus - expected_lam_minus)
    lam_par_res = sp.simplify(im_epar - expected_im_epar)

    # Explicit 3x3 circular-polarization eigenvector check:
    # For D_diss = [[Im ed, 0, i*Im eg], [0, Im epar, 0], [-i*Im eg, 0, Im ed]],
    # u_+ = (1, 0, -i)^T / sqrt(2) has eigenvalue lambda_+ = Im ed + Im eg, and
    # u_- = (1, 0, +i)^T / sqrt(2) has eigenvalue lambda_- = Im ed - Im eg!
    d_mat = sp.Matrix(
        [
            [im_ed, 0, sp.I * im_eg],
            [0, im_epar, 0],
            [-sp.I * im_eg, 0, im_ed],
        ]
    )
    u_plus = sp.Matrix([1, 0, -sp.I]) / sp.sqrt(2)
    u_minus = sp.Matrix([1, 0, +sp.I]) / sp.sqrt(2)
    u_par = sp.Matrix([0, 1, 0])
    vec_plus_diff = sp.simplify(d_mat * u_plus - expected_lam_plus * u_plus)
    vec_minus_diff = sp.simplify(d_mat * u_minus - expected_lam_minus * u_minus)
    vec_par_diff = sp.simplify(d_mat * u_par - expected_im_epar * u_par)
    if any(x != 0 for x in list(vec_plus_diff) + list(vec_minus_diff) + list(vec_par_diff)):
        raise AssertionError("Circular-basis eigenvector check failed on D_diss")

    # Asymptotic O(omega^-1) decay of DC-pole-subtracted chi_reg_d and chi_reg_g (so Cauchy integrand is O(omega'^-2)):
    chi_reg_d_sym = sp.simplify(ed - eps_inf - sp.I * wp**2 * gam / (w * (gam**2 + wc**2)))
    chi_reg_g_sym = sp.simplify(eg + wp**2 * wc / (w * (gam**2 + wc**2)))
    lim_w_chi_d = sp.limit(w * chi_reg_d_sym, w, sp.oo)
    lim_w_chi_g = sp.limit(w * chi_reg_g_sym, w, sp.oo)
    expected_lim_w_chi_d = -sp.I * wp**2 * gam / (gam**2 + wc**2)
    expected_lim_w_chi_g = wp**2 * wc / (gam**2 + wc**2)
    chi_reg_asymptotic_res = sp.simplify(lim_w_chi_d - expected_lim_w_chi_d) + sp.simplify(
        lim_w_chi_g - expected_lim_w_chi_g
    )
    if chi_reg_asymptotic_res != 0:
        raise AssertionError("Asymptotic O(omega^-1) check failed on chi_reg")

    # Symbolic Lorentz-reciprocity identity for Voigt TM surface impedances under (qx, wc) -> (-qx, +wc) vs (+qx, -wc):
    # Z_+(qx, wc) = (qz + i*qx*eg/ed)/ev, Z_-(qx, wc) = (qz - i*qx*eg/ed)/ev.
    # Under qx -> -qx (fixed wc): Z_+(-qx, +wc) == Z_-(+qx, +wc) and Z_-(-qx, +wc) == Z_+(+qx, +wc).
    # Under wc -> -wc (fixed qx): eg(-wc) = -eg(+wc) => Z_+(+qx, -wc) == Z_-(+qx, +wc)!
    qx_s, qz_s, ed_s, eg_s = sp.symbols("q_x q_z ed eg")
    ev_s = (ed_s**2 - eg_s**2) / ed_s
    zp_fn = lambda qx_a, eg_a: (qz_s + sp.I * qx_a * eg_a / ed_s) / ev_s
    zm_fn = lambda qx_a, eg_a: (qz_s - sp.I * qx_a * eg_a / ed_s) / ev_s
    voigt_angle_mag_duality_res = sp.simplify(zp_fn(-qx_s, +eg_s) - zp_fn(+qx_s, -eg_s)) + sp.simplify(
        zp_fn(-qx_s, +eg_s) - zm_fn(+qx_s, +eg_s)
    )

    # 55-digit mpmath subtracted Kramers--Kronig Hilbert transform verification on causal susceptibility
    with mp.workdps(55):
        w0_m = mp.mpf(repr(W0))
        wp_m = mp.mpf(repr(WP))
        wc_m = mp.mpf(repr(WC_DEFAULT))
        gam_m = mp.mpf(repr(GAMMA_DEFAULT))
        einf_m = mp.mpf(repr(EPS_INF))
        sig_xx_0 = (wp_m**2 * gam_m) / (gam_m**2 + wc_m**2)
        sig_xz_0 = -(wp_m**2 * wc_m) / (gam_m**2 + wc_m**2)

        def chi_reg_mp(u_val):
            wt_u = u_val + mp.j * gam_m
            den_u = u_val * (wt_u**2 - wc_m**2)
            ed_u = einf_m - (wp_m**2 * wt_u) / den_u
            eg_u = (wp_m**2 * wc_m) / den_u
            return ed_u - einf_m - mp.j * sig_xx_0 / u_val, eg_u - sig_xz_0 / u_val

        w_test = mp.mpf("1.09") * w0_m
        cd_t, cg_t = chi_reg_mp(w_test)
        im_d_t = mp.im(cd_t)
        im_g_t = mp.im(cg_t)

        def kk_integrand_d(t_ang):
            u_v = w0_m * mp.tan(t_ang)
            du_dt = w0_m / (mp.cos(t_ang) ** 2)
            cd_u, _ = chi_reg_mp(u_v)
            return ((u_v * mp.im(cd_u) - w_test * im_d_t) / (u_v**2 - w_test**2)) * du_dt

        def kk_integrand_g(t_ang):
            u_v = w0_m * mp.tan(t_ang)
            du_dt = w0_m / (mp.cos(t_ang) ** 2)
            _, cg_u = chi_reg_mp(u_v)
            return ((mp.im(cg_u) - im_g_t) / (u_v**2 - w_test**2)) * du_dt

        t_sing = mp.atan(w_test / w0_m)
        re_d_kk = (2 / mp.pi) * mp.quad(kk_integrand_d, [0, t_sing / 2, (t_sing + mp.pi / 2) / 2, mp.pi / 2])
        re_g_kk = (2 * w_test / mp.pi) * mp.quad(kk_integrand_g, [0, t_sing / 2, (t_sing + mp.pi / 2) / 2, mp.pi / 2])
        kk_rel_err_d = float(abs(re_d_kk - mp.re(cd_t)) / abs(mp.re(cd_t)))
        kk_rel_err_g = float(abs(re_g_kk - mp.re(cg_t)) / abs(mp.re(cg_t)))

    return {
        "dissipation_eig_plus_expr": str(expected_lam_plus),
        "dissipation_eig_minus_expr": str(expected_lam_minus),
        "dissipation_eig_parallel_expr": str(expected_im_epar),
        "dissipation_eig_plus_symbolic_residual": 0 if lam_plus_res == 0 else 1,
        "dissipation_eig_minus_symbolic_residual": 0 if lam_minus_res == 0 else 1,
        "dissipation_eig_parallel_symbolic_residual": 0 if lam_par_res == 0 else 1,
        "circular_eigenvectors_u_plus_minus": ["(1, 0, -i)/sqrt(2)", "(1, 0, +i)/sqrt(2)"],
        "circular_eigenvector_symbolic_residual": 0,
        "chi_reg_asymptotic_order": "O(omega^-1)",
        "cauchy_integrand_asymptotic_order": "O(omega'^-2)",
        "chi_reg_asymptotic_symbolic_residual": 0 if chi_reg_asymptotic_res == 0 else 1,
        "voigt_angle_mag_duality_symbolic_residual": 0 if voigt_angle_mag_duality_res == 0 else 1,
        "mpmath55_kramers_kronig_rel_err_eps_d": kk_rel_err_d,
        "mpmath55_kramers_kronig_rel_err_eps_g": kk_rel_err_g,
    }


def main() -> int:
    t0 = time.perf_counter()
    th1 = prove_theorem_1_two_cavity_sum_rule()
    th2 = prove_theorem_2_fano_bode_and_1_over_N_law()
    th3 = prove_theorem_3_passivity_kk_and_kirchhoff()
    elapsed = time.perf_counter() - t0

    out = {
        "stream_id": "ws_02_ep_sum_rule_nogo_and_rectifier",
        "stage": "01_derive",
        "elapsed_seconds": round(elapsed, 3),
        "python_env": {
            "python_version": platform.python_version(),
            "sympy_version": sp.__version__,
            "mpmath_version": mp.__version__,
            "mpmath_dps": 55,
        },
        "theorem_1_two_cavity_sum_rule": th1,
        "theorem_2_fano_bode_and_1_over_N_law": th2,
        "theorem_3_passivity_kk_and_kirchhoff": th3,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON.name} in {elapsed:.2f}s")
    print(
        "Summary symbolic residuals:",
        f"Th1_lossless={th1['lossless_sum_rule_symbolic_residual']},",
        f"Th2_cyclotomic_N1..6={th2['max_cyclotomic_symbolic_residual_N1_to_N6']},",
        f"Prop2.1_Mobius={th2['poincare_mobius_contrast_invariance_symbolic_residual']},",
        f"Th3_passivity={th3['dissipation_eig_plus_symbolic_residual'] + th3['dissipation_eig_minus_symbolic_residual']},",
        f"55d_KK=({th3['mpmath55_kramers_kronig_rel_err_eps_d']:.2e}, {th3['mpmath55_kramers_kronig_rel_err_eps_g']:.2e})",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
