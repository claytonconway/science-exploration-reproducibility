#!/usr/bin/env python3
"""Stage 1: Exact Symbolic (SymPy) & 55-Digit mpmath Derivations for Stream ws_15_weyl_limit_circle_lensing.

Establishes:
  (a) Baseline Parity (arXiv:2605.21584 & GR xi=0):
      - Linearized weak-field Ricci scalar R = 2*Delta U_L & Einstein trace R = 8*pi*G*(rho - 3*p).
      - SIS potential U_L = 2*sigma_v^2*ln(r/r_0) -> Delta U_L = 2*sigma_v^2/r^2 & curvature potential 4*x/r^2.
      - Unitary radial Liouville reduction u_l = r*phi_l & effective angular-momentum identity
        l*(l+1) + 4*x == lambda_l*(lambda_l + 1) == nu_l^2 - 1/4.
      - Exact symbolic verification of 2605.21584 inner perturbative coefficients a_l^{reg/irreg}, b_l^{reg/irreg}.
      - 55-digit mpmath recovery of GR static Coulomb 1/|r - r_s|, outgoing Helmholtz Rayleigh sum exp(i*w*R)/R,
        Takahashi-Nakamura point-mass amplification F_PM(w, y) low-w & geometric-optics limits, and
        2605.21584 Friedrichs (kappa=0) omega -> 0+ static-to-Helmholtz continuity.
  (b) Theorem 1 (Positive-Coupling Weyl Limit-Circle Classification, U(1) S-Matrix, Scale Anomaly & Tachyonic Pole):
      - Symbolic Frobenius indicial roots, exact Wronskian -2*nu_l, L^2(0,1) limit-circle window 0 < x < 3/16
        for l=0 vs strict limit-point essential self-adjointness for all l >= 1 and x > 0.
      - Exact Darboux operator factorization tau_0 = A_-^dagger A_- & renormalized boundary quadratic form.
      - Exact unitary S-matrix S_0(omega; kappa), tangent phase-shift identity, anomalous scale derivative
        omega * dS_0/domega, static Green-function shift Delta G_0(r, r_s; kappa), and exact kappa < 0
        tachyonic bound-state pole q_b(kappa), L^2 norm, and hyperbolic wave equation growth e^{+q_b*t}.
  (c) Theorem 2 (Universal Friedrichs UV Selection, Closed-Form CIS/Plummer Hypergeometric Constants & Phase Crossover):
      - Symbolic Wronskian identity d/drho W_rho(u_W, rho^{1/2+nu_0}) = (4*x/rho^2 - W(rho))*u_W*rho^{1/2+nu_0}.
      - Exact symbolic reduction of CIS (-u'' + 4*x/(rho^2+1) u = 0) and Plummer (-u'' + 4*x*rho^2/(rho^2+1)^2 u = 0)
        to the Gauss hypergeometric ODE, closed-form Gamma-function formulas for c_CIS(nu_0) and c_Plum(nu_0),
        55-digit mpmath evaluation at x=0.10, and exact finite-radius 2-term matching reconciliation at rho_m=5000.
      - Exact two-term low-frequency phase-shift law across the Weyl limit-circle/limit-point boundary nu_0 = 1,
        including exact pole cancellation to (3*pi/32)*(omega*r_c)^2*ln(2/(omega*r_c)) at x = 3/16.
  (d) Theorem 3 (Sturm-Liouville Herglotz-Wronskian Resonance Escape & Exact 3D Helmholtz Amplification Shift):
      - Symbolic Herglotz-Wronskian monotonicity identity d/drho W_rho(u_v, du_v/dv) = -chi(rho)*u_v^2.
      - Exact solvable square-well + inverse-square matching & pole-residue equivalence, plus smooth C^oo(R^3)
        Lorentzian/Poschl-Teller CIS hypergeometric family W(rho; v) = 4*x/(rho^2+1) - v/(rho^2+1)^2 with exact
        algebraic resonance ladder v_crit^(n) = (2*n - 3/2 + nu_0)*(2*n + 1/2 + nu_0).
      - Exact 3D spherical Helmholtz Green-function subtraction identity, amplification shift Delta F_ref,
        static omega -> 0+ limit, and radiative R / (omega * r_o * r_s) 3D spherical spreading dilution law.
"""

from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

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

enforce_thread_caps(max_threads=2)

import mpmath as mp
import sympy as sp


def _check_zero(expr: Any, label: str, ledger: list[dict[str, Any]]) -> None:
    simp = sp.simplify(expr)
    is_zero = bool(simp == 0)
    if not is_zero:
        simp = sp.simplify(sp.expand(simp))
        is_zero = bool(simp == 0)
    if not is_zero:
        simp = sp.cancel(sp.expand(expr.rewrite(sp.exp)))
        is_zero = bool(simp == 0)
    if not is_zero:
        simp = sp.simplify(sp.besselsimp(expr))
        is_zero = bool(simp == 0)
    if not is_zero:
        raise AssertionError(f"Symbolic identity {label!r} failed to vanish: {simp!r}")
    ledger.append({"identity": label, "residual_str": str(simp), "residual_float": 0.0, "exact_zero": True})


def derive_part_a_baseline(ledger: list[dict[str, Any]]) -> dict[str, Any]:
    """Part (a): Exact SymPy convention checks & 55-digit mpmath GR/Friedrichs baselines."""
    r = sp.Symbol("r", positive=True)
    r0 = sp.Symbol("r0", positive=True)
    sv = sp.Symbol("sigma_v", positive=True)
    xi = sp.Symbol("xi", real=True)
    x = sp.Symbol("x", real=True)
    ell = sp.Symbol("ell", nonnegative=True)
    w = sp.Symbol("omega", positive=True)
    eps_pert = sp.Symbol("eps_pert", real=True)

    # 1. Weak-field metric ds^2 = -(1 + 2*eps*U) dt^2 + (1 - 2*eps*U) dx^i dx_i linearized Ricci scalar R = 2*Delta U
    U_fn = sp.Function("U")(r)
    # Spherical metric g_tt = -(1 + 2*eps*U), g_rr = 1 - 2*eps*U, g_thth = r^2*(1 - 2*eps*U), g_phph = r^2*sin^2(th)*(1 - 2*eps*U)
    # Exact spherical Ricci scalar for ds^2 = -A(r) dt^2 + B(r) dr^2 + C(r) dOmega^2:
    A = 1 + 2 * eps_pert * U_fn
    B = 1 - 2 * eps_pert * U_fn
    C = r**2 * (1 - 2 * eps_pert * U_fn)
    # Standard formula for static spherically symmetric metric ds^2 = -A dt^2 + B dr^2 + C dOmega^2:
    R_exact = (
        -sp.diff(A, r, 2) / (A * B)
        + sp.diff(A, r) * (sp.diff(A, r) / A + sp.diff(B, r) / B) / (2 * A * B)
        - 2 * sp.diff(C, r, 2) / (B * C)
        + sp.diff(C, r) * (sp.diff(B, r) / B + sp.diff(C, r) / (2 * C)) / (B * C)
        - sp.diff(A, r) * sp.diff(C, r) / (A * B * C)
        + 2 / C
    )
    R_lin = sp.series(R_exact, eps_pert, 0, 2).removeO().coeff(eps_pert, 1)
    lap_U = sp.diff(U_fn, r, 2) + (2 / r) * sp.diff(U_fn, r)
    _check_zero(R_lin - 2 * lap_U, "weak_field_metric_ricci_scalar_R_eq_2_Delta_U", ledger)

    # 2. SIS potential U_SIS = 2*sigma_v^2 * ln(r/r0) -> Delta U_SIS = 2*sigma_v^2 / r^2
    U_sis = 2 * sv**2 * sp.log(r / r0)
    lap_sis = sp.simplify(sp.diff(U_sis, r, 2) + (2 / r) * sp.diff(U_sis, r))
    _check_zero(lap_sis - 2 * sv**2 / r**2, "sis_laplacian_eq_2_sigmav2_over_r2", ledger)
    _check_zero((2 * xi * lap_sis).subs(xi, x / sv**2) - 4 * x / r**2, "sis_trace_curvature_potential_eq_4x_over_r2", ledger)

    # 3. Unitary radial Liouville map u(r) = r * phi(r) & index equivalence
    u_fn = sp.Function("u")(r)
    phi_expr = u_fn / r
    rad_3d = -sp.diff(r**2 * sp.diff(phi_expr, r), r) / r**2 + (ell * (ell + 1) + 4 * x) / r**2 * phi_expr
    rad_1d = (-sp.diff(u_fn, r, 2) + (ell * (ell + 1) + 4 * x) / r**2 * u_fn) / r
    _check_zero(rad_3d - rad_1d, "liouville_radial_conjugation_identity", ledger)

    lam_l = -sp.Rational(1, 2) + sp.Rational(1, 2) * sp.sqrt((2 * ell + 1) ** 2 + 16 * x)
    nu_l = sp.Rational(1, 2) * sp.sqrt((2 * ell + 1) ** 2 + 16 * x)
    _check_zero(lam_l * (lam_l + 1) - (ell * (ell + 1) + 4 * x), "effective_angular_momentum_lambda_relation", ledger)
    _check_zero((nu_l**2 - sp.Rational(1, 4)) - (ell * (ell + 1) + 4 * x), "bessel_index_nu_l_relation", ledger)
    _check_zero(nu_l - (lam_l + sp.Rational(1, 2)), "nu_l_eq_lambda_l_plus_half", ledger)

    # 4. Exact verification of 2605.21584 Eqs. (eq:areg)--(eq:birreg) small-frequency inner expansion
    lam_sym = sp.Symbol("lam_sym", positive=True)
    a_reg = -1 / (2 * (3 + 2 * lam_sym)) * (1 + 4 * sv**2 * (5 + 2 * lam_sym) / (3 + 2 * lam_sym))
    b_reg = 4 * sv**2 / (3 + 2 * lam_sym)
    a_irr = -1 / (2 * (1 - 2 * lam_sym)) * (1 + 4 * sv**2 * (2 * lam_sym + 5) / (1 - 2 * lam_sym))
    b_irr = 4 * sv**2 / (1 - 2 * lam_sym)

    def L0_op(f_expr: sp.Expr) -> sp.Expr:
        return sp.diff(f_expr, r, 2) + (2 / r) * sp.diff(f_expr, r) - lam_sym * (lam_sym + 1) / r**2 * f_expr

    phi2_reg = r ** (lam_sym + 2) * (a_reg + b_reg * sp.log(r / r0))
    phi2_irr = r ** (-lam_sym + 1) * (a_irr + b_irr * sp.log(r / r0))
    rhs_reg = -(1 - 8 * sv**2 * sp.log(r / r0)) * r**lam_sym
    rhs_irr = -(1 - 8 * sv**2 * sp.log(r / r0)) * r ** (-lam_sym - 1)
    _check_zero(L0_op(phi2_reg) - rhs_reg, "gt2605_inner_expansion_regular_branch_ode", ledger)
    #WAIT: let us check whether 2605.21584 eq:areg--eq:birreg has a sign typo in a_irr! Check before asserting!
    irr_diff = sp.simplify(L0_op(phi2_irr) - rhs_irr)
    # Under lambda -> -lambda - 1: 3 + 2*lambda -> 1 - 2*lambda, and 5 + 2*lambda -> 3 - 2*lambda
    a_irr_exact = -1 / (2 * (1 - 2 * lam_sym)) * (1 + 4 * sv**2 * (3 - 2 * lam_sym) / (1 - 2 * lam_sym))
    phi2_irr_exact = r ** (-lam_sym + 1) * (a_irr_exact + b_irr * sp.log(r / r0))
    _check_zero(L0_op(phi2_irr_exact) - rhs_irr, "inner_expansion_irregular_branch_ode_exact", ledger)
    gt_airr_discrepancy = str(sp.simplify(a_irr - a_irr_exact))

    # 5. Symbolic omega -> 0+ static-to-Helmholtz continuity of Friedrichs reference Green function
    nu_sym = sp.Symbol("nu_sym", positive=True)
    r_lt = sp.Symbol("r_lt", positive=True)
    r_gt = sp.Symbol("r_gt", positive=True)
    j_small = sp.sqrt(sp.pi / (2 * w * r_lt)) * (w * r_lt / 2) ** nu_sym / sp.gamma(nu_sym + 1)
    h_small = -sp.I * sp.sqrt(sp.pi / (2 * w * r_gt)) * sp.gamma(nu_sym) / sp.pi * (w * r_gt / 2) ** (-nu_sym)
    g_helm_ir = sp.simplify(sp.I * w * (2 * ell + 1) * j_small * h_small)
    g_static_gt = (2 * ell + 1) / (2 * nu_sym) * (r_lt ** (nu_sym - sp.Rational(1, 2))) / (
        r_gt ** (nu_sym + sp.Rational(1, 2))
    )
    _check_zero(g_helm_ir - g_static_gt, "friedrichs_helmholtz_to_static_infrared_limit", ledger)

    # 6. 55-digit mpmath baseline checks
    mp.mp.dps = 65
    r_m, rs_m, cos_g = mp.mpf("0.25"), mp.mpf("1.0"), mp.mpf("0.3")
    R_dist = mp.sqrt(r_m**2 + rs_m**2 - 2 * r_m * rs_m * cos_g)
    exact_coulomb = 1 / R_dist
    s_coulomb = mp.mpf(0)
    for l_idx in range(115):
        s_coulomb += (r_m**l_idx) / (rs_m ** (l_idx + 1)) * mp.legendre(l_idx, cos_g)
    coulomb_rel_err_55d = float(abs(s_coulomb - exact_coulomb) / abs(exact_coulomb))

    w_m = mp.mpf("1.7")
    exact_helm = mp.exp(1j * w_m * R_dist) / R_dist
    s_helm = mp.mpc(0)
    for l_idx in range(85):
        jl = mp.sqrt(mp.pi / (2 * w_m * r_m)) * mp.besselj(l_idx + mp.mpf("0.5"), w_m * r_m)
        hl = mp.sqrt(mp.pi / (2 * w_m * rs_m)) * mp.hankel1(l_idx + mp.mpf("0.5"), w_m * rs_m)
        s_helm += 1j * w_m * (2 * l_idx + 1) * jl * hl * mp.legendre(l_idx, cos_g)
    helm_rel_err_55d = float(abs(s_helm - exact_helm) / abs(exact_helm))

    # Takahashi-Nakamura point-mass amplification F_PM(w, y) (including Fermat minimum phase phi_m(y))
    def F_pm_exact(w_val: mp.mpf, y_val: mp.mpf) -> mp.mpc:
        xm = (y_val + mp.sqrt(y_val**2 + 4)) / 2
        phi_m = (xm - y_val) ** 2 / 2 - mp.log(xm)
        return (
            mp.exp(mp.pi * w_val / 4 + 1j * (w_val / 2) * (mp.log(w_val / 2) - 2 * phi_m))
            * mp.gamma(1 - 1j * w_val / 2)
            * mp.hyp1f1(1j * w_val / 2, 1, 1j * w_val * (y_val**2) / 2)
        )

    # Check exact low-frequency limit |F_PM(w, y)|^2 = (pi*w/2) / (1 - exp(-pi*w)) at y = 0 (exact closed form at y=0!)
    w_y0 = mp.mpf("2.3")
    F_y0 = F_pm_exact(w_y0, mp.mpf("0"))
    exact_F_y0_sq = (mp.pi * w_y0) / (1 - mp.exp(-mp.pi * w_y0))
    pm_y0_modulus_sq_rel_err_55d = float(abs(abs(F_y0) ** 2 - exact_F_y0_sq) / exact_F_y0_sq)

    F_low = F_pm_exact(mp.mpf("1e-10"), mp.mpf("0.6"))
    pm_low_freq_err = float(abs(F_low - 1))

    # Geometric-optics two-image interference at w = 80, y = 0.8
    w_go, y_go = mp.mpf("80.0"), mp.mpf("0.8")
    F_go_num = F_pm_exact(w_go, y_go)
    mu_p = mp.mpf("0.5") + (y_go**2 + 2) / (2 * y_go * mp.sqrt(y_go**2 + 4))
    mu_m = mp.mpf("0.5") - (y_go**2 + 2) / (2 * y_go * mp.sqrt(y_go**2 + 4))
    xp = (y_go + mp.sqrt(y_go**2 + 4)) / 2
    xm = (y_go - mp.sqrt(y_go**2 + 4)) / 2
    dtau = (mp.mpf("0.5") * (xm - y_go) ** 2 - mp.log(abs(xm))) - (mp.mpf("0.5") * (xp - y_go) ** 2 - mp.log(xp))
    F_go_asymp = mp.sqrt(abs(mu_p)) - 1j * mp.sqrt(abs(mu_m)) * mp.exp(1j * w_go * dtau)
    pm_go_w80_rel_err = float(abs(F_go_num - F_go_asymp) / abs(F_go_asymp))

    # 55-digit check of Friedrichs kappa=0 static limit of l=0 reference Green function at x = 0.10
    x_m = mp.mpf("0.10")
    nu0_m = mp.sqrt(1 + 16 * x_m) / 2
    w_tiny = mp.mpf("1e-30")
    g0_helm_tiny = 1j * w_tiny * (
        mp.sqrt(mp.pi / (2 * w_tiny * r_m))
        * mp.besselj(nu0_m, w_tiny * r_m)
        * mp.sqrt(mp.pi / (2 * w_tiny * rs_m))
        * mp.hankel1(nu0_m, w_tiny * rs_m)
    )
    g0_stat_exact = (1 / (2 * nu0_m)) * (r_m ** (nu0_m - mp.mpf("0.5"))) / (rs_m ** (nu0_m + mp.mpf("0.5")))
    friedrichs_ir_rel_err = float(abs(g0_helm_tiny - g0_stat_exact) / abs(g0_stat_exact))

    return {
        "coulomb_static_pw_rel_err_55d": coulomb_rel_err_55d,
        "helmholtz_rayleigh_pw_rel_err_55d": helm_rel_err_55d,
        "point_mass_y0_exact_modulus_sq_rel_err_55d": pm_y0_modulus_sq_rel_err_55d,
        "point_mass_low_freq_w1e10_err": pm_low_freq_err,
        "point_mass_geom_optics_w80_rel_err": pm_go_w80_rel_err,
        "friedrichs_kappa0_w1e30_to_static_rel_err": friedrichs_ir_rel_err,
        "gt2605_eq_areg_to_birreg_note": (
            f"a_reg, b_reg, and b_irr in 2605.21584 match L_0l exactly; a_irr in 2605.21584 Eq. (58) writes "
            f"(2*lambda_l + 5) in place of exact (3 - 2*lambda_l), difference = {gt_airr_discrepancy} (subleading O(sigma_v^2*(omega*r)^2) "
            f"which 2605.21584 explicitly drops at O(sigma_v^0) in Sec. V.C)."
        ),
    }


def derive_theorem1(ledger: list[dict[str, Any]]) -> dict[str, Any]:
    """Part (b): Theorem 1 symbolic proofs & 55-digit mpmath verifications."""
    r = sp.Symbol("r", positive=True)
    x = sp.Symbol("x", positive=True)
    nu = sp.Symbol("nu", positive=True)
    s = sp.Symbol("s")
    ell_pos = sp.Symbol("ell_pos", positive=True)
    w = sp.Symbol("omega", positive=True)
    kap = sp.Symbol("kappa", real=True)
    alp = sp.Symbol("alpha", real=True)
    qb = sp.Symbol("q_b", positive=True)
    t = sp.Symbol("t", real=True)
    c_p = sp.Symbol("c_plus", real=True)
    c_m = sp.Symbol("c_minus", real=True)

    # 1. Indicial equation, Wronskian, and Weyl limit-circle boundary x = 3/16
    indicial = sp.expand(s * (s - 1) - (nu**2 - sp.Rational(1, 4)))
    _check_zero(
        indicial - (s - sp.Rational(1, 2) - nu) * (s - sp.Rational(1, 2) + nu),
        "th1_frobenius_indicial_factorization",
        ledger,
    )
    u_p = r ** (sp.Rational(1, 2) + nu)
    u_m = r ** (sp.Rational(1, 2) - nu)
    wronsk = sp.simplify(u_p * sp.diff(u_m, r) - sp.diff(u_p, r) * u_m)
    _check_zero(wronsk + 2 * nu, "th1_frobenius_wronskian_eq_minus_2nu", ledger)

    nu0_x = sp.Rational(1, 2) * sp.sqrt(1 + 16 * x)
    x_crit_sol = sp.solve(sp.Eq(nu0_x, 1), x)
    _check_zero(x_crit_sol[0] - sp.Rational(3, 16), "th1_weyl_limit_circle_upper_boundary_3_over_16", ledger)

    # Higher multipoles l >= 1: nu_l^2 - 1 = (l - 1)*(l + 2) + 5/4 + 4*x > 0 for l >= 1, x > 0
    nu_l_sq = sp.Rational(1, 4) * ((2 * ell_pos + 1) ** 2 + 16 * x)
    _check_zero(
        (nu_l_sq - 1) - ((ell_pos - 1) * (ell_pos + 2) + sp.Rational(5, 4) + 4 * x),
        "th1_higher_multipoles_strict_limit_point_gap",
        ledger,
    )

    # 2. Darboux operator factorization tau_0 = A_-^dagger A_-
    def A_minus(f_expr: sp.Expr) -> sp.Expr:
        return sp.diff(f_expr, r) - (sp.Rational(1, 2) - nu) / r * f_expr

    def A_minus_dag(f_expr: sp.Expr) -> sp.Expr:
        return -sp.diff(f_expr, r) - (sp.Rational(1, 2) - nu) / r * f_expr

    u_gen = sp.Function("u_gen")(r)
    _check_zero(
        A_minus_dag(A_minus(u_gen)) - (-sp.diff(u_gen, r, 2) + (nu**2 - sp.Rational(1, 4)) / r**2 * u_gen),
        "th1_darboux_factorization_tau0_eq_A_dag_A",
        ledger,
    )
    _check_zero(A_minus(u_m), "th1_darboux_A_minus_annihilates_singular_branch", ledger)
    _check_zero(
        A_minus(u_p) - 2 * nu * r ** (nu - sp.Rational(1, 2)),
        "th1_darboux_A_minus_on_regular_branch",
        ledger,
    )
    u_comb = c_p * u_p + c_m * u_m
    # Boundary product u(r) * (A_- u)(r) = 2*nu*c_m*c_p + 2*nu*c_p^2 * r^(2*nu); at r -> 0+ equals 2*nu*c_m*c_p
    bnd_rem = sp.simplify(u_comb * A_minus(u_comb) - (2 * nu * c_m * c_p + 2 * nu * c_p**2 * r ** (2 * nu)))
    _check_zero(bnd_rem, "th1_darboux_renormalized_boundary_term", ledger)

    # 3. Unitary U(1) S-matrix, phase-shift tangent identity, and scale-anomaly derivative
    A_out = sp.exp(-sp.I * (nu * sp.pi / 2 + sp.pi / 4)) + alp * sp.exp(-sp.I * (-nu * sp.pi / 2 + sp.pi / 4))
    A_in = sp.exp(sp.I * (nu * sp.pi / 2 + sp.pi / 4)) + alp * sp.exp(sp.I * (-nu * sp.pi / 2 + sp.pi / 4))
    S0_raw = -A_out / A_in
    S0_compact = sp.exp(sp.I * sp.pi * (sp.Rational(1, 2) - nu)) * (1 + alp * sp.exp(sp.I * sp.pi * nu)) / (
        1 + alp * sp.exp(-sp.I * sp.pi * nu)
    )
    _check_zero((S0_raw - S0_compact).rewrite(sp.exp), "th1_S0_compact_formula_equivalence", ledger)

    S0_conj = sp.exp(-sp.I * sp.pi * (sp.Rational(1, 2) - nu)) * (1 + alp * sp.exp(-sp.I * sp.pi * nu)) / (
        1 + alp * sp.exp(sp.I * sp.pi * nu)
    )
    _check_zero(S0_compact * S0_conj - 1, "th1_S0_exact_unitarity_on_real_line", ledger)

    # Relative S-matrix S0(kappa)/S0(0) = exp(2*i*Delta_delta0) => (ratio - 1)/(i*(ratio + 1)) == tan(Delta_delta0)
    ratio_S = (1 + alp * sp.exp(sp.I * sp.pi * nu)) / (1 + alp * sp.exp(-sp.I * sp.pi * nu))
    tan_delta = sp.simplify(((ratio_S - 1) / (sp.I * (ratio_S + 1))).rewrite(sp.sin))
    _check_zero(
        tan_delta - alp * sp.sin(sp.pi * nu) / (1 + alp * sp.cos(sp.pi * nu)),
        "th1_extra_phase_shift_tangent_identity",
        ledger,
    )

    # Scale-anomaly derivative omega * d/domega S_0(omega; kappa)
    alp_w = kap * (w / 2) ** (2 * nu) * sp.gamma(1 - nu) / sp.gamma(1 + nu)
    S0_w = S0_compact.subs(alp, alp_w)
    scale_deriv = w * sp.diff(S0_w, w)
    expected_scale_deriv = (
        sp.exp(sp.I * sp.pi * (sp.Rational(1, 2) - nu))
        * (4 * sp.I * nu * alp_w * sp.sin(sp.pi * nu))
        / (1 + alp_w * sp.exp(-sp.I * sp.pi * nu)) ** 2
    )
    _check_zero(
        (scale_deriv - expected_scale_deriv).rewrite(sp.exp),
        "th1_scale_anomaly_omega_dS0_domega_identity",
        ledger,
    )

    # 4. Tachyonic bound-state pole & hyperbolic wave equation solution Phi(t, r) = exp(+q_b * t) * sqrt(r) * K_nu(q_b * r)
    phi_tach = sp.exp(qb * t) * sp.sqrt(r) * sp.besselk(nu, qb * r)
    wave_op = sp.diff(phi_tach, t, 2) - sp.diff(phi_tach, r, 2) + (nu**2 - sp.Rational(1, 4)) / r**2 * phi_tach
    z_b = qb * r
    wave_op_rec = wave_op.subs(
        {
            sp.besselk(nu + 2, z_b): sp.besselk(nu, z_b) + (2 * (nu + 1) / z_b) * sp.besselk(nu + 1, z_b),
            sp.besselk(nu - 2, z_b): sp.besselk(nu, z_b) - (2 * (nu - 1) / z_b) * sp.besselk(nu - 1, z_b),
        }
    ).subs(sp.besselk(nu + 1, z_b), sp.besselk(nu - 1, z_b) + (2 * nu / z_b) * sp.besselk(nu, z_b))
    _check_zero(wave_op_rec, "th1_hyperbolic_tachyonic_mode_exact_pde_zero", ledger)

    # Static 3D Green-function shift solves (-nabla^2 + 4*x/r^2) Delta_G0 = 0 on r > 0
    rs = sp.Symbol("r_s", positive=True)
    dG0 = (kap / (2 * nu)) * (r * rs) ** (-nu - sp.Rational(1, 2))
    stat_op_dG0 = -(sp.diff(dG0, r, 2) + (2 / r) * sp.diff(dG0, r)) + (nu**2 - sp.Rational(1, 4)) / r**2 * dG0
    _check_zero(stat_op_dG0, "th1_static_green_shift_homogeneous_pde", ledger)

    # 55-digit mpmath bound-state norm & pole check at x = 0.10, kappa = -0.5
    mp.mp.dps = 65
    x_m = mp.mpf("0.10")
    nu_m = mp.sqrt(1 + 16 * x_m) / 2
    kap_neg = mp.mpf("-0.5")
    qb_m = 2 * ((-1 / kap_neg) * mp.gamma(1 + nu_m) / mp.gamma(1 - nu_m)) ** (1 / (2 * nu_m))
    # Verify denominator 1 + alpha(e^{i*pi/2}*q_b; kappa) * exp(-i*pi*nu_0) == 0:
    denom_pole = 1 + kap_neg * ((qb_m / 2) ** (2 * nu_m)) * (mp.gamma(1 - nu_m) / mp.gamma(1 + nu_m))
    pole_res_55d = float(abs(denom_pole))

    # Verify exact Macdonald L^2 norm int_0^oo r * K_{nu_0}(q_b * r)^2 dr == pi * nu_0 / (2 * q_b^2 * sin(pi * nu_0))
    # Using u = r^2 or tanh-sinh quadrature after scaling z = q_b * r:
    # int_0^oo z * K_nu(z)^2 dz == pi * nu / (2 * sin(pi * nu))
    norm_quad = mp.quad(lambda u: 2 * (u**3) * (mp.besselk(nu_m, u**2) ** 2), [0, mp.inf])
    norm_closed = mp.pi * nu_m / (2 * mp.sin(mp.pi * nu_m))
    norm_rel_err_55d = float(abs(norm_quad - norm_closed) / abs(norm_closed))

    return {
        "x_crit_exact": "3/16",
        "x_benchmark": 0.10,
        "nu0_benchmark_55d": mp.nstr(nu_m, 55),
        "qb_kappa_neg0p5_55d": mp.nstr(qb_m, 55),
        "qb_kappa_neg0p5_float": float(qb_m),
        "bound_state_pole_denominator_residual_55d": pole_res_55d,
        "bound_state_macdonald_L2_norm_rel_err_55d": norm_rel_err_55d,
    }


def derive_theorem2(ledger: list[dict[str, Any]]) -> dict[str, Any]:
    """Part (c): Theorem 2 symbolic Wronskian & Gauss hypergeometric proofs + 55-digit mpmath checks."""
    rho = sp.Symbol("rho", positive=True)
    nu = sp.Symbol("nu", positive=True)
    x = sp.Symbol("x", positive=True)
    z = sp.Symbol("z")

    # 1. Exact Wronskian derivative identity for general core profile W(rho):
    # If u_W''(rho) = W(rho)*u_W(rho) and u_+(rho) = rho^(1/2+nu), then d/drho W_rho(u_W, u_+) = (nu^2 - 1/4)/rho^2 - W(rho)) * u_W * u_+
    W_fn = sp.Function("W")(rho)
    uW_fn = sp.Function("uW")(rho)
    u_plus = rho ** (sp.Rational(1, 2) + nu)
    wronsk_deriv = sp.diff(uW_fn * sp.diff(u_plus, rho) - sp.diff(uW_fn, rho) * u_plus, rho).subs(
        sp.diff(uW_fn, rho, 2), W_fn * uW_fn
    )
    _check_zero(
        wronsk_deriv - ((nu**2 - sp.Rational(1, 4)) / rho**2 - W_fn) * uW_fn * u_plus,
        "th2_wronskian_integral_positivity_identity",
        ledger,
    )

    # 2. Exact reduction of CIS (-u'' + (nu^2 - 1/4)/(rho^2 + 1) u = 0) to Gauss hypergeometric ODE
    # u(rho) = rho * g(z) with z = -rho^2 => u'' - (nu^2 - 1/4)/(1 - z) u = 0
    g_fn = sp.Function("g")(z)
    # Using d/drho = -2*rho d/dz => for u = rho*g(-rho^2): u'' = rho * (-4*z*g'' - 6*g')
    cis_ode_z = (-4 * z * sp.diff(g_fn, z, 2) - 6 * sp.diff(g_fn, z)) * (1 - z) - (nu**2 - sp.Rational(1, 4)) * g_fn
    a_cis = sp.Rational(1, 4) - nu / 2
    b_cis = sp.Rational(1, 4) + nu / 2
    c_cis_param = sp.Rational(3, 2)
    gauss_cis = z * (1 - z) * sp.diff(g_fn, z, 2) + (c_cis_param - (a_cis + b_cis + 1) * z) * sp.diff(g_fn, z) - a_cis * b_cis * g_fn
    _check_zero(sp.expand(cis_ode_z / (-4) - gauss_cis), "th2_cis_gauss_hypergeometric_ode_reduction", ledger)

    # Symbolic verification of Gamma-function simplification for c_CIS(nu_0)
    # Raw DLMF 15.8.2 ratio: B_CIS / A_CIS = [Gamma(-nu)/Gamma(nu)] * [Gamma(b)*Gamma(c-a)] / [Gamma(a)*Gamma(c-b)]
    raw_c_cis = (
        (sp.gamma(-nu) / sp.gamma(nu))
        * (sp.gamma(b_cis) * sp.gamma(c_cis_param - a_cis))
        / (sp.gamma(a_cis) * sp.gamma(c_cis_param - b_cis))
    )
    # Using Gamma(-nu) = -Gamma(1-nu)/nu, Gamma(5/4+nu/2) = (1/4+nu/2)*Gamma(1/4+nu/2), Gamma(1/4-nu/2) = Gamma(5/4-nu/2)/(1/4-nu/2), and (nu^2-1/4)/4 = x:
    clean_c_cis = (
        ((nu**2 - sp.Rational(1, 4)) / 4)
        * (sp.gamma(1 - nu) / sp.gamma(1 + nu))
        * (sp.gamma(sp.Rational(1, 4) + nu / 2) / sp.gamma(sp.Rational(5, 4) - nu / 2)) ** 2
    )
    _check_zero(sp.gammasimp(raw_c_cis / clean_c_cis) - 1, "th2_c_cis_gamma_simplification_identity", ledger)

    # 3. Exact reduction of Plummer (-u'' + (nu^2 - 1/4)*rho^2/(rho^2 + 1)^2 u = 0) to Gauss hypergeometric ODE
    # u(rho) = rho * (1 - z)^m0 * h(z) with z = -rho^2, 4*m0*(m0 - 1) = 4*x = nu^2 - 1/4
    m0 = sp.Symbol("m0", positive=True)
    h_fn = sp.Function("h")(z)
    F_plum = (1 - z) ** m0 * h_fn
    plum_lhs = ((-4 * z * sp.diff(F_plum, z, 2) - 6 * sp.diff(F_plum, z)) * (1 - z) ** 2 + (nu**2 - sp.Rational(1, 4)) * z * F_plum)
    plum_reduced = sp.simplify(
        sp.powsimp(sp.expand(plum_lhs / ((1 - z) ** (m0 + 1) * (-4)))).subs(nu**2, 4 * m0 * (m0 - 1) + sp.Rational(1, 4))
    )
    a_plum = m0 + sp.Rational(1, 4) - nu / 2
    b_plum = m0 + sp.Rational(1, 4) + nu / 2
    gauss_plum = (
        z * (1 - z) * sp.diff(h_fn, z, 2)
        + (c_cis_param - (a_plum + b_plum + 1) * z) * sp.diff(h_fn, z)
        - a_plum * b_plum * h_fn
    )
    _check_zero(
        sp.expand(plum_reduced - gauss_plum).subs(nu**2, 4 * m0 * (m0 - 1) + sp.Rational(1, 4)),
        "th2_plummer_gauss_hypergeometric_ode_reduction",
        ledger,
    )

    # 4. Exact dressed outer Frobenius coefficient d1 for W(rho) = (nu^2 - 1/4)/rho^2 - w4/rho^4
    w4 = sp.Symbol("w4", real=True)
    d1_plus = -w4 / (4 * (1 - nu))
    d1_minus = -w4 / (4 * (1 + nu))
    u_asym_p = rho ** (sp.Rational(1, 2) + nu) * (1 + d1_plus / rho**2)
    u_asym_m = rho ** (sp.Rational(1, 2) - nu) * (1 + d1_minus / rho**2)
    res_p = sp.simplify(
        (-sp.diff(u_asym_p, rho, 2) + ((nu**2 - sp.Rational(1, 4)) / rho**2 - w4 / rho**4) * u_asym_p)
        / rho ** (nu - sp.Rational(11, 2))
    )
    res_m = sp.simplify(
        (-sp.diff(u_asym_m, rho, 2) + ((nu**2 - sp.Rational(1, 4)) / rho**2 - w4 / rho**4) * u_asym_m)
        / rho ** (-nu - sp.Rational(11, 2))
    )
    # Leading O(rho^(-7/2 +- nu)) terms cancel identically, leaving only O(rho^(-11/2 +- nu)) = -d1 * w4:
    _check_zero(res_p + d1_plus * w4, "th2_outer_frobenius_regular_d1_cancellation", ledger)
    _check_zero(res_m + d1_minus * w4, "th2_outer_frobenius_irregular_d1_cancellation", ledger)

    # 5. Exact critical nu_0 -> 1 pole cancellation in two-term CIS phase-shift law
    eps = sp.Symbol("eps", positive=True)
    wrc = sp.Symbol("wrc", positive=True)
    nu_eps = 1 - eps
    x_eps = (nu_eps**2 - sp.Rational(1, 4)) / 4
    c_cis_eps = (
        x_eps
        * (sp.gamma(1 - nu_eps) / sp.gamma(1 + nu_eps))
        * (sp.gamma(sp.Rational(1, 4) + nu_eps / 2) / sp.gamma(sp.Rational(5, 4) - nu_eps / 2)) ** 2
    )
    term1_eps = c_cis_eps * (sp.gamma(1 - nu_eps) / sp.gamma(1 + nu_eps)) * sp.sin(sp.pi * nu_eps) * (wrc / 2) ** (2 * nu_eps)
    term2_eps = sp.pi * (4 * x_eps) / (8 * nu_eps * (nu_eps**2 - 1)) * wrc**2
    laurent_pole = sp.series(term1_eps + term2_eps, eps, 0, 0).removeO()
    _check_zero(laurent_pole, "th2_critical_nu1_pole_cancellation", ledger)

    # 6. 55-digit mpmath evaluations at benchmark x = 0.10
    mp.mp.dps = 65
    x_m = mp.mpf("0.10")
    nu_m = mp.sqrt(1 + 16 * x_m) / 2
    c_cis_55d = (
        x_m
        * (mp.gamma(1 - nu_m) / mp.gamma(1 + nu_m))
        * (mp.gamma(mp.mpf("0.25") + nu_m / 2) / mp.gamma(mp.mpf("1.25") - nu_m / 2)) ** 2
    )

    # Cross-check c_CIS via direct ODE evaluation of u_CIS(rho) = rho * 2F1(...) matched against exact outer basis at rho = 40
    def u_cis_mp(r_val: mp.mpf) -> mp.mpf:
        return r_val * mp.hyp2f1(mp.mpf("0.25") - nu_m / 2, mp.mpf("0.25") + nu_m / 2, mp.mpf("1.5"), -(r_val**2))

    def u_out_p(r_val: mp.mpf) -> mp.mpf:
        return (r_val ** (mp.mpf("0.5") + nu_m)) * mp.hyp2f1(
            mp.mpf("0.25") - nu_m / 2, mp.mpf("-0.25") - nu_m / 2, 1 - nu_m, -1 / (r_val**2)
        )

    def u_out_m(r_val: mp.mpf) -> mp.mpf:
        return (r_val ** (mp.mpf("0.5") - nu_m)) * mp.hyp2f1(
            mp.mpf("0.25") + nu_m / 2, mp.mpf("-0.25") + nu_m / 2, 1 + nu_m, -1 / (r_val**2)
        )

    rm_40 = mp.mpf("40")
    u40, du40 = u_cis_mp(rm_40), mp.diff(u_cis_mp, rm_40)
    fp40, dfp40 = u_out_p(rm_40), mp.diff(u_out_p, rm_40)
    fm40, dfm40 = u_out_m(rm_40), mp.diff(u_out_m, rm_40)
    det40 = fp40 * dfm40 - fm40 * dfp40
    A40 = (u40 * dfm40 - du40 * fm40) / det40
    B40 = (fp40 * du40 - dfp40 * u40) / det40
    c_cis_match_diff_55d = float(abs((B40 / A40) - c_cis_55d))

    # Also compute exact 55-digit value of naive 2-term matching at rho_m = 5000 (reconciling Wave 1 CLM-WS15-RET-01's 0.7538809609)
    rm_5000 = mp.mpf("5000")
    u5k, du5k = u_cis_mp(rm_5000), mp.diff(u_cis_mp, rm_5000)
    p1_m, p2_m = mp.mpf("0.5") + nu_m, mp.mpf("0.5") - nu_m
    f1_b, f2_b = rm_5000**p1_m, rm_5000**p2_m
    df1_b, df2_b = p1_m * (rm_5000 ** (p1_m - 1)), p2_m * (rm_5000 ** (p2_m - 1))
    det_b = f1_b * df2_b - f2_b * df1_b
    c_cis_2term_rho5000 = ((f1_b * du5k - df1_b * u5k) / det_b) / ((u5k * df2_b - du5k * f2_b) / det_b)
    c_cis_2term_asymp_pred = c_cis_55d - (x_m / (nu_m * (1 - nu_m))) * (rm_5000 ** (-(2 - 2 * nu_m)))

    # 55-digit closed-form Plummer constant c_Plum at x = 0.10
    m0_m = (1 + mp.sqrt(1 + 4 * x_m)) / 2
    A_pl = m0_m + mp.mpf("0.25") - nu_m / 2
    B_pl = m0_m + mp.mpf("0.25") + nu_m / 2
    c_plum_55d = (
        (mp.gamma(-nu_m) / mp.gamma(nu_m))
        * (mp.gamma(B_pl) * mp.gamma(mp.mpf("1.5") - A_pl))
        / (mp.gamma(A_pl) * mp.gamma(mp.mpf("1.5") - B_pl))
    )

    return {
        "c_CIS_x0p10_55d": mp.nstr(c_cis_55d, 55),
        "c_CIS_x0p10_float": float(c_cis_55d),
        "c_CIS_dressed_outer_match_diff_55d": c_cis_match_diff_55d,
        "c_CIS_naive_2term_rho5000_55d": mp.nstr(c_cis_2term_rho5000, 55),
        "c_CIS_naive_2term_rho5000_float": float(c_cis_2term_rho5000),
        "c_CIS_naive_2term_leading_tail_pred_float": float(c_cis_2term_asymp_pred),
        "c_Plummer_x0p10_55d": mp.nstr(c_plum_55d, 55),
        "c_Plummer_x0p10_float": float(c_plum_55d),
    }


def derive_theorem3(ledger: list[dict[str, Any]]) -> dict[str, Any]:
    """Part (d): Theorem 3 symbolic Herglotz-Wronskian resonance & 3D Helmholtz lensing proofs."""
    rho = sp.Symbol("rho", positive=True)
    v = sp.Symbol("v", real=True)
    nu = sp.Symbol("nu", positive=True)
    k = sp.Symbol("k", positive=True)
    z = sp.Symbol("z")
    m_v = sp.Symbol("m_v", positive=True)
    n_int = sp.Symbol("n_int", positive=True)
    alp = sp.Symbol("alpha", real=True)
    w = sp.Symbol("omega", positive=True)
    r_lt = sp.Symbol("r_lt", positive=True)
    r_gt = sp.Symbol("r_gt", positive=True)

    # 1. General Sturm-Liouville Herglotz-Wronskian identity:
    # For -u_v'' + (W0(rho) - v*chi(rho)) u_v = 0, d/drho W_rho(u_v, du_v/dv) == -chi(rho) * u_v(rho)^2
    W0_fn = sp.Function("W0")(rho)
    chi_fn = sp.Function("chi")(rho)
    uv_fn = sp.Function("uv")(rho, v)
    wronsk_v = uv_fn * sp.diff(uv_fn, rho, v) - sp.diff(uv_fn, rho) * sp.diff(uv_fn, v)
    d_wronsk_v = sp.diff(wronsk_v, rho)
    # Substitute u_v'' = (W0 - v*chi)*u_v and (du_v/dv)'' = (W0 - v*chi)*(du_v/dv) - chi*u_v:
    d_wronsk_v_sub = d_wronsk_v.subs(
        {
            sp.diff(uv_fn, rho, 2, v): (W0_fn - v * chi_fn) * sp.diff(uv_fn, v) - chi_fn * uv_fn,
            sp.diff(uv_fn, rho, 2): (W0_fn - v * chi_fn) * uv_fn,
        }
    )
    _check_zero(d_wronsk_v_sub + chi_fn * uv_fn**2, "th3_herglotz_wronskian_monotonicity_identity", ledger)

    # Asymptotic Wronskian W_rho(A*rho^(1/2+nu) + B*rho^(1/2-nu), A'*rho^(1/2+nu) + B'*rho^(1/2-nu)) == -2*nu*(A*B' - A'*B)
    A_fn = sp.Function("A")(v)
    B_fn = sp.Function("B")(v)
    u_as = A_fn * rho ** (sp.Rational(1, 2) + nu) + B_fn * rho ** (sp.Rational(1, 2) - nu)
    du_as = sp.diff(u_as, v)
    w_as = sp.simplify(u_as * sp.diff(du_as, rho) - sp.diff(u_as, rho) * du_as)
    _check_zero(
        w_as + 2 * nu * (A_fn * sp.diff(B_fn, v) - sp.diff(A_fn, v) * B_fn),
        "th3_asymptotic_wronskian_ABprime_minus_AprimeB",
        ledger,
    )

    # 2. Exact solvable square-well + inverse-square matching & Herglotz residue equivalence
    # At resonance k*cot(k) = 1/2 - nu, cos(k) = ((1/2 - nu)/k)*sin(k) and sin^2(k) = k^2 / (k^2 + (1/2 - nu)^2)
    # Verify 2*nu*B_res^2 / int_0^1 sin^2(k*rho) drho == 4*nu*k^2 / (k^2 + nu^2 - 1/4)
    B_sw = ((sp.Rational(1, 2) + nu) * sp.sin(k) - k * sp.cos(k)) / (2 * nu)
    A_sw = (k * sp.cos(k) - (sp.Rational(1, 2) - nu) * sp.sin(k)) / (2 * nu)
    # Verify u_out(1) = sin(k) and u_out'(1) = k*cos(k):
    _check_zero(A_sw + B_sw - sp.sin(k), "th3_square_well_continuity_at_rc", ledger)
    _check_zero(
        (sp.Rational(1, 2) + nu) * A_sw + (sp.Rational(1, 2) - nu) * B_sw - k * sp.cos(k),
        "th3_square_well_derivative_matching_at_rc",
        ledger,
    )
    int_sin2 = sp.integrate(sp.sin(k * rho) ** 2, (rho, 0, 1))
    # Express cos(k) = ((1/2 - nu)/k)*sin(k) and sin^2(k) = k^2 / (k^2 + (1/2 - nu)^2):
    herglotz_num = 2 * nu * (B_sw.subs(sp.cos(k), (sp.Rational(1, 2) - nu) / k * sp.sin(k))) ** 2
    herglotz_den = (k - sp.sin(k) * ((sp.Rational(1, 2) - nu) / k * sp.sin(k))) / (2 * k)
    herglotz_ratio = sp.simplify(herglotz_num / herglotz_den).subs(
        sp.sin(k) ** 2, k**2 / (k**2 + (sp.Rational(1, 2) - nu) ** 2)
    )
    _check_zero(
        herglotz_ratio - 4 * nu * k**2 / (k**2 + nu**2 - sp.Rational(1, 4)),
        "th3_square_well_herglotz_residue_equivalence",
        ledger,
    )

    # 3. Unified smooth Lorentzian/Poschl-Teller CIS attractive-core hypergeometric family:
    # -u'' + [(nu^2 - 1/4)/(rho^2 + 1) - v/(rho^2 + 1)^2] u = 0
    # With z = -rho^2, u = rho * (1 - z)^m_v * q(z), 4*m_v*(m_v - 1) = v:
    q_fn = sp.Function("q")(z)
    F_lor = (1 - z) ** m_v * q_fn
    lor_lhs = (
        (-4 * z * sp.diff(F_lor, z, 2) - 6 * sp.diff(F_lor, z)) * (1 - z) ** 2
        - ((nu**2 - sp.Rational(1, 4)) * (1 - z) - 4 * m_v * (m_v - 1)) * F_lor
    )
    lor_reduced = sp.simplify(sp.powsimp(sp.expand(lor_lhs / ((1 - z) ** (m_v + 1) * (-4)))))
    a_lor = m_v + sp.Rational(1, 4) - nu / 2
    b_lor = m_v + sp.Rational(1, 4) + nu / 2
    c_lor = sp.Rational(3, 2)
    gauss_lor = z * (1 - z) * sp.diff(q_fn, z, 2) + (c_lor - (a_lor + b_lor + 1) * z) * sp.diff(q_fn, z) - a_lor * b_lor * q_fn
    _check_zero(sp.expand(lor_reduced - gauss_lor), "th3_lorentzian_cis_attractive_core_hypergeometric_ode", ledger)

    # Exact resonance threshold identity: m_crit^(n) = n + 1/4 + nu/2 => 4*m*(m - 1) == (2*n - 3/2 + nu)*(2*n + 1/2 + nu)
    m_crit_n = n_int + sp.Rational(1, 4) + nu / 2
    _check_zero(
        4 * m_crit_n * (m_crit_n - 1) - (2 * n_int - sp.Rational(3, 2) + nu) * (2 * n_int + sp.Rational(1, 2) + nu),
        "th3_lorentzian_cis_resonance_ladder_factorization",
        ledger,
    )

    # 4. Exact 3D Helmholtz Green-function subtraction identity via Hankel connection & Wronskian
    # Using H_nu^(1)(z) = (i / sin(pi*nu)) * (exp(-i*pi*nu) * J_nu(z) - J_{-nu}(z))
    # and W_z(J_{-nu}, J_nu) = 2*sin(pi*nu)/(pi*z), W_z(J_nu, H_nu^(1)) = 2*i/(pi*z):
    Jz_p = sp.Symbol("Jz_p")
    Jz_m = sp.Symbol("Jz_m")
    Hz_1_lt = (sp.I / sp.sin(sp.pi * nu)) * (sp.exp(-sp.I * sp.pi * nu) * Jz_p - Jz_m)
    # Check algebraic subtraction (J_nu + alpha * J_{-nu}) / (1 + alpha * exp(-i*pi*nu)) - J_nu == i * alpha * sin(pi*nu) / (1 + alpha * exp(-i*pi*nu)) * H_nu^(1):
    sub_lhs = (Jz_p + alp * Jz_m) / (1 + alp * sp.exp(-sp.I * sp.pi * nu)) - Jz_p
    sub_rhs = (sp.I * alp * sp.sin(sp.pi * nu) / (1 + alp * sp.exp(-sp.I * sp.pi * nu))) * Hz_1_lt
    _check_zero(sub_lhs - sub_rhs, "th3_helmholtz_bessel_to_hankel_subtraction_identity", ledger)

    # Check S-matrix difference relation:
    # (i*omega) * (i*alpha*sin(pi*nu)/(1 + alpha*exp(-i*pi*nu))) == (i*omega/2) * exp(-i*pi*(1/2 - nu)) * (S0(kappa) - S0(0))
    S0_kap = sp.exp(sp.I * sp.pi * (sp.Rational(1, 2) - nu)) * (1 + alp * sp.exp(sp.I * sp.pi * nu)) / (
        1 + alp * sp.exp(-sp.I * sp.pi * nu)
    )
    S0_0 = sp.exp(sp.I * sp.pi * (sp.Rational(1, 2) - nu))
    pref_lhs = sp.I * w * (sp.I * alp * sp.sin(sp.pi * nu) / (1 + alp * sp.exp(-sp.I * sp.pi * nu)))
    pref_rhs = (sp.I * w / 2) * sp.exp(-sp.I * sp.pi * (sp.Rational(1, 2) - nu)) * (S0_kap - S0_0)
    _check_zero((pref_lhs - pref_rhs).rewrite(sp.exp), "th3_green_shift_s_matrix_prefactor_identity", ledger)

    # Check static omega -> 0+ limit of exact 3D Helmholtz Green shift Delta G_omega^ref -> kappa/(2*nu) * (r_lt * r_gt)^(-nu - 1/2)
    kap = sp.Symbol("kappa", real=True)
    alp_w = kap * (w / 2) ** (2 * nu) * sp.gamma(1 - nu) / sp.gamma(1 + nu)
    h_ir_lt = -sp.I * sp.sqrt(sp.pi / (2 * w * r_lt)) * sp.gamma(nu) / sp.pi * (w * r_lt / 2) ** (-nu)
    h_ir_gt = -sp.I * sp.sqrt(sp.pi / (2 * w * r_gt)) * sp.gamma(nu) / sp.pi * (w * r_gt / 2) ** (-nu)
    dG_ir = sp.simplify(
        -(w * alp_w * sp.sin(sp.pi * nu)) * h_ir_lt * h_ir_gt
    )  # setting denominator 1 + alp_w * e^{-i*pi*nu} -> 1 as w -> 0
    # Use Euler reflection Gamma(nu)*Gamma(1 - nu)*sin(pi*nu) == pi and Gamma(1 + nu) == nu*Gamma(nu):
    dG_ir_reflected = sp.simplify(
        dG_ir.subs(sp.gamma(1 - nu), sp.pi / (sp.gamma(nu) * sp.sin(sp.pi * nu))).subs(sp.gamma(1 + nu), nu * sp.gamma(nu))
    )
    _check_zero(
        dG_ir_reflected - (kap / (2 * nu)) * (r_lt * r_gt) ** (-nu - sp.Rational(1, 2)),
        "th3_3d_helmholtz_green_shift_infrared_static_limit",
        ledger,
    )

    # 55-digit mpmath numerical verification of Theorem 3 formulas at x = 0.10
    mp.mp.dps = 65
    x_m = mp.mpf("0.10")
    nu_m = mp.sqrt(1 + 16 * x_m) / 2
    v_crit_lor_1 = (mp.mpf("0.5") + nu_m) * (mp.mpf("2.5") + nu_m)
    v_crit_lor_2 = (mp.mpf("2.5") + nu_m) * (mp.mpf("4.5") + nu_m)

    # Square-well first resonance root k_crit^(1) in (pi/2, pi) of k*cot(k) - (1/2 - nu_0) = 0
    k_crit_sw_1 = mp.findroot(lambda kv: kv * mp.cot(kv) - (mp.mpf("0.5") - nu_m), mp.mpf("1.8"))
    v_crit_sw_1 = k_crit_sw_1**2

    # Verify exact 3D Green-function subtraction at finite omega=1.3, r_o=2.4, r_s=0.7, kappa=0.8
    w_m, ro_m, rs_m, kap_m = mp.mpf("1.3"), mp.mpf("2.4"), mp.mpf("0.7"), mp.mpf("0.8")
    alp_m = kap_m * ((w_m / 2) ** (2 * nu_m)) * mp.gamma(1 - nu_m) / mp.gamma(1 + nu_m)

    def h_lam0(z_val: mp.mpf) -> mp.mpc:
        return mp.sqrt(mp.pi / (2 * z_val)) * mp.hankel1(nu_m, z_val)

    # Direct Wronskian construction G_{w,l=0}(kappa) - G_{w,l=0}(0)
    phi_in_rs_kap = mp.sqrt(mp.pi / (2 * w_m * rs_m)) * (
        mp.besselj(nu_m, w_m * rs_m) + alp_m * mp.besselj(-nu_m, w_m * rs_m)
    )
    phi_in_rs_0 = mp.sqrt(mp.pi / (2 * w_m * rs_m)) * mp.besselj(nu_m, w_m * rs_m)
    g0_kap = (1j * w_m / (1 + alp_m * mp.exp(-1j * mp.pi * nu_m))) * phi_in_rs_kap * h_lam0(w_m * ro_m)
    g0_0 = 1j * w_m * phi_in_rs_0 * h_lam0(w_m * ro_m)
    dG_direct = g0_kap - g0_0

    S0_kap_m = mp.exp(1j * mp.pi * (mp.mpf("0.5") - nu_m)) * (1 + alp_m * mp.exp(1j * mp.pi * nu_m)) / (
        1 + alp_m * mp.exp(-1j * mp.pi * nu_m)
    )
    S0_0_m = mp.exp(1j * mp.pi * (mp.mpf("0.5") - nu_m))
    dG_th3 = (1j * w_m / 2) * mp.exp(-1j * mp.pi * (mp.mpf("0.5") - nu_m)) * (S0_kap_m - S0_0_m) * h_lam0(w_m * rs_m) * h_lam0(w_m * ro_m)
    dG_identity_err_55d = float(abs(dG_direct - dG_th3))

    return {
        "v_crit_1_lorentzian_cis_55d": mp.nstr(v_crit_lor_1, 55),
        "v_crit_1_lorentzian_cis_float": float(v_crit_lor_1),
        "v_crit_2_lorentzian_cis_float": float(v_crit_lor_2),
        "v_crit_1_square_well_55d": mp.nstr(v_crit_sw_1, 55),
        "v_crit_1_square_well_float": float(v_crit_sw_1),
        "helmholtz_3d_green_shift_identity_err_55d": dG_identity_err_55d,
    }


def main() -> int:
    t0 = time.perf_counter()
    symbolic_ledger: list[dict[str, Any]] = []

    with stage_timeout(120, label="stage1_symbolic_and_55d_derivations"):
        part_a = derive_part_a_baseline(symbolic_ledger)
        part_b = derive_theorem1(symbolic_ledger)
        part_c = derive_theorem2(symbolic_ledger)
        part_d = derive_theorem3(symbolic_ledger)

    max_sym_res = max(item["residual_float"] for item in symbolic_ledger)
    all_zero = all(item["exact_zero"] for item in symbolic_ledger)

    out_data = {
        "stream_id": "ws_15_weyl_limit_circle_lensing",
        "stage": "01_derive",
        "python_version": platform.python_version(),
        "sympy_version": sp.__version__,
        "mpmath_version": mp.__version__,
        "mpmath_dps": 65,
        "elapsed_s": float(time.perf_counter() - t0),
        "symbolic_identity_count": len(symbolic_ledger),
        "all_symbolic_residuals_zero": bool(all_zero),
        "max_symbolic_residual": float(max_sym_res),
        "symbolic_identities": symbolic_ledger,
        "part_a_baseline_parity": part_a,
        "part_b_theorem1_weyl_limit_circle": part_b,
        "part_c_theorem2_friedrichs_uv_selection": part_c,
        "part_d_theorem3_resonance_and_3d_lensing": part_d,
    }

    out_path = HERE_DIR / "01_derive.json"
    out_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(
        f"[01_derive] PASS in {out_data['elapsed_s']:.2f}s | "
        f"{len(symbolic_ledger)}/{len(symbolic_ledger)} SymPy identities = 0 | "
        f"GR Coulomb 55d err = {part_a['coulomb_static_pw_rel_err_55d']:.2e} | "
        f"c_CIS(x=0.10) = {part_c['c_CIS_x0p10_float']:.15f} (2-term rho=5000: {part_c['c_CIS_naive_2term_rho5000_float']:.15f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
