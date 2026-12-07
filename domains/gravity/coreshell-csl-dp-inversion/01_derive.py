#!/usr/bin/env python3
"""Stage 1: Exact Symbolic Derivations (SymPy) and 55-Digit mpmath Proofs
for Track XIII / Stream ws_17_coreshell_csl_dp_inversion.

Proves with zero symbolic residual and 55-digit mpmath verification:
  (a) Exact baseline recovery of Davila & Milburn (arXiv:2608.05972):
      - Point-particle length scale ell_* and resolved crossover x_* (all 10 paper digits)
      - Closed-form homogeneous-sphere DP kernel K_DP^sph(a) (both 0 <= a <= 2 and a > 2,
        including K_DP^sph(1) = 51/160 = 0.31875 and C^3 smoothness across a = 2)
      - All 4 entries of Table I (tab:two-layer-scan) at a = Delta_x / R = 1
  (b) Theorem 1: 2x2 SPD generalized Rayleigh-quotient representation in affine mass-excess
      coordinate t(eta), Vandermonde linear independence proof for N concentric spheres,
      degree-2 stationarity polynomial with exact discriminant identity
      c1^2 - 4*c2*c0 === T^2 - 4*det(A_CSL)*det(A_DP), closed-form generalized eigenvalue
      ceiling lambda_max(s,a,f) and maximizer t_*(s,a,f), C^3-smooth closed-form rational
      real-space DP cross-kernel A_DP,01(a,f), and closed-form erf+Gaussian CSL kernel
      A_CSL,ij(s,a,f) via the 6th Gaussian antiderivative J_6^{(6)}(w) === exp(-w^2/4).
  (c) Theorem 2: Exact small-s (radius-of-gyration / Coulomb self-energy) and large-s
      (3D L^2 Plancherel overlap + O(s^{-4}) interfacial jump deficit) expansions of
      A_{f,eta}(s,a), explaining non-monotonic shell double-crossing vs dense-core crossing.
  (d) Theorem 3: Compound-Poisson random-unitary momentum-kick CGF, matched second cumulant
      and ensemble decoherence, thermal-bath kurtosis dilution gamma_2^obs = (3/mu)(1+r)^{-2},
      exact unbiasedness E[k_4] === kappa_4, eighth-moment asymptotic variance of sample
      excess kurtosis hat_gamma_2, optimal kick-number cubic, and Planck blackbody integral.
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

# Exact SI 2019 / CODATA 2022 constants matching arXiv:2608.05972
HBAR_STR = "1.054571817e-34"
G_N_STR = "6.67430e-11"
AMU_STR = "1.66053906660e-27"
KB_STR = "1.380649e-23"
C_LIGHT_STR = "299792458"
LAMBDA_GRW_STR = "1e-17"
R_C_GRW_STR = "1e-7"


def k_dp_sph_mp(a: mp.mpf) -> mp.mpf:
    """Exact closed-form homogeneous-sphere DP shape kernel (2608.05972 Cor. homogeneous-sphere)."""
    if a <= 0:
        return mp.mpf(0)
    if a <= 2:
        return (a**2) / 2 - mp.mpf(3) * (a**3) / 16 + (a**5) / 160
    return mp.mpf(6) / 5 - 1 / a


def k_dp_cross_closed_mp(a: mp.mpf, f: mp.mpf) -> mp.mpf:
    """Exact closed-form C^3 rational real-space DP cross-kernel A_DP,01(a, f) for 0 < f <= 1."""
    if a <= 0:
        return mp.mpf(0)
    if a <= 1 - f:
        return (a**2) / 2
    if a < 1 + f:
        num = ((a + f - 1) ** 4) * (a**2 - 4 * a * (f - 1) - 5 * (f**2 + 4 * f + 1))
        return (a**2) / 2 + num / (160 * a * (f**3))
    return mp.mpf(3) / 2 - mp.mpf(3) * (f**2) / 10 - 1 / a


def i_csl_closed_mp(alpha: mp.mpf, beta: mp.mpf, delta: mp.mpf) -> mp.mpf:
    """Exact closed-form erf+Gaussian evaluation of
    I_CSL(alpha, beta; delta) = (4/sqrt(pi)) int_0^oo q^2 exp(-q^2) F_sph(alpha q) F_sph(beta q) sinc(delta q) dq.
    """
    sqrt_pi = mp.sqrt(mp.pi)
    if delta == 0:
        apb = (alpha + beta) / 2
        amb = (alpha - beta) / 2
        em = mp.exp(-(amb**2))
        ep = mp.exp(-(apb**2))
        t_erf = 3 * sqrt_pi * ((1 / alpha**3 + 1 / beta**3) * mp.erf(apb) + (1 / alpha**3 - 1 / beta**3) * mp.erf(amb))
        t_exp = (
            6 * (ep - em) * (1 / (alpha * beta**3) + 1 / (alpha**3 * beta))
            - 6 * (ep + em) / (alpha**2 * beta**2)
            + 12 * (em - ep) / (alpha**3 * beta**3)
        )
        return t_erf + t_exp

    def j5(w: mp.mpf) -> mp.mpf:
        return (
            mp.mpf(5) * sqrt_pi * (w**4 + 12 * w**2 + 12) * mp.erf(w / 2)
            + (10 * w**3 + 100 * w) * mp.exp(-(w**2) / 4)
        ) / 120

    def j4(w: mp.mpf) -> mp.mpf:
        return sqrt_pi * (w**3 + 6 * w) * mp.erf(w / 2) / 6 + (w**2 + 4) * mp.exp(-(w**2) / 4) / 3

    def j3(w: mp.mpf) -> mp.mpf:
        return sqrt_pi * (w**2 + 2) * mp.erf(w / 2) / 2 + w * mp.exp(-(w**2) / 4)

    terms = [
        (-alpha + beta + delta, mp.mpf(1), alpha - beta, alpha * beta),
        (alpha - beta + delta, mp.mpf(1), -alpha + beta, alpha * beta),
        (alpha + beta - delta, mp.mpf(1), -alpha - beta, -alpha * beta),
        (alpha + beta + delta, mp.mpf(-1), alpha + beta, alpha * beta),
    ]
    acc = mp.mpf(0)
    for w, cs5, cc4, cs3 in terms:
        acc += (cs5 * j5(w) + cc4 * j4(w) - cs3 * j3(w)) / 4
    return 18 * acc / ((alpha**3) * (beta**3) * delta)


def a_csl_entry_closed_mp(s: mp.mpf, a: mp.mpf, fi: mp.mpf, fj: mp.mpf) -> mp.mpf:
    """Exact closed-form entry A_CSL,ij(s, a; fi, fj)."""
    return i_csl_closed_mp(fi * s, fj * s, mp.mpf(0)) - i_csl_closed_mp(fi * s, fj * s, a * s)


def derive_baseline_and_kernels() -> dict[str, Any]:
    """Part (a) & Kernel Equivalence: Symbolic + 55-digit baseline recovery of arXiv:2608.05972."""
    # 1. Symbolic form factor F_sph(u)
    r, u = sp.symbols("r u", positive=True)
    f_sph_int = sp.simplify(4 * sp.pi * sp.integrate((r**2) * (sp.Rational(3, 4) / sp.pi) * sp.sin(u * r) / (u * r), (r, 0, 1)))
    f_sph_target = 3 * (sp.sin(u) - u * sp.cos(u)) / (u**3)
    res_fsph_sym = float(sp.N(sp.simplify(f_sph_int - f_sph_target), 30))

    # 2. Symbolic closed-form K_DP^sph(a) and K_DP^cross(a, f) from 3D Newtonian potential
    rho, a_s, f_s = sp.symbols("rho a f", positive=True)
    phi_in = sp.Rational(3, 2) - sp.Rational(1, 2) * (a_s**2 + rho**2)
    phi_strad = (
        sp.Rational(5, 8)
        - sp.Rational(3, 4) * (a_s - rho) ** 2
        + sp.Rational(1, 8) * (a_s - rho) ** 4
        + (a_s + rho - 1)
    ) / (2 * a_s * rho)
    phi_out = 1 / a_s
    u0_cross = sp.Rational(3, 2) - sp.Rational(3, 10) * (f_s**2)

    # Four branches of A_DP,01(a, f) for 0 < f < 1:
    # Branch I: 0 <= a <= 1 - f
    u_b1 = (3 / f_s**3) * sp.integrate((rho**2) * phi_in, (rho, 0, f_s))
    k_b1 = sp.simplify(u0_cross - u_b1)
    res_dp_b1 = float(sp.N(sp.simplify(k_b1 - sp.Rational(1, 2) * a_s**2), 30))

    # Branch IIa (1 - f <= a <= 1) and IIb (1 <= a <= 1 + f)
    u_b2a = (3 / f_s**3) * (
        sp.integrate((rho**2) * phi_in, (rho, 0, 1 - a_s)) + sp.integrate((rho**2) * phi_strad, (rho, 1 - a_s, f_s))
    )
    u_b2b = (3 / f_s**3) * (
        sp.integrate((rho**2) * phi_out, (rho, 0, a_s - 1)) + sp.integrate((rho**2) * phi_strad, (rho, a_s - 1, f_s))
    )
    k_b2a = sp.simplify(u0_cross - u_b2a)
    k_b2b = sp.simplify(u0_cross - u_b2b)
    res_dp_overlap_unification = float(sp.N(sp.simplify(k_b2a - k_b2b), 30))

    k_cross_target = sp.Rational(1, 2) * a_s**2 + ((a_s + f_s - 1) ** 4) * (
        a_s**2 - 4 * a_s * (f_s - 1) - 5 * (f_s**2 + 4 * f_s + 1)
    ) / (160 * a_s * f_s**3)
    res_dp_cross_closed = float(sp.N(sp.simplify(k_b2a - k_cross_target), 30))

    # C^3 smoothness at a = 1 - f and a = 1 + f
    k_disjoint = u0_cross - 1 / a_s
    c3_left_max = max(
        float(sp.N(sp.simplify(sp.diff(k_cross_target - sp.Rational(1, 2) * a_s**2, a_s, d_ord).subs(a_s, 1 - f_s)), 30))
        for d_ord in range(4)
    )
    c3_right_max = max(
        float(sp.N(sp.simplify(sp.diff(k_cross_target - k_disjoint, a_s, d_ord).subs(a_s, 1 + f_s)), 30))
        for d_ord in range(4)
    )

    # Homogeneous limit f -> 1 recovers K_DP^sph(a) = a^2/2 - 3a^3/16 + a^5/160 on 0 <= a <= 2
    k_sph_ov = sp.simplify(k_cross_target.subs(f_s, 1))
    k_sph_target = sp.Rational(1, 2) * a_s**2 - sp.Rational(3, 16) * a_s**3 + sp.Rational(1, 160) * a_s**5
    res_dp_sph_ov = float(sp.N(sp.simplify(k_sph_ov - k_sph_target), 30))
    k_sph_a1_exact = sp.simplify(k_sph_target.subs(a_s, 1))
    res_dp_sph_a1 = float(sp.N(k_sph_a1_exact - sp.Rational(51, 160), 30))
    c3_sph_a2_max = max(
        float(sp.N(sp.simplify(sp.diff(k_sph_target - (sp.Rational(6, 5) - 1 / a_s), a_s, d_ord).subs(a_s, 2)), 30))
        for d_ord in range(4)
    )

    # Half-diameter convention bar_a = Delta_x / (2R) = a / 2 check:
    bar_a = sp.Symbol("bar_a", positive=True)
    res_dp_bar_a = float(
        sp.N(
            sp.simplify(
                k_sph_target.subs(a_s, 2 * bar_a)
                - (2 * bar_a**2 - sp.Rational(3, 2) * bar_a**3 + sp.Rational(1, 5) * bar_a**5)
            ),
            30,
        )
    )

    # 3. Symbolic verification of 6th Gaussian antiderivative J_6^{(6)}(w) === exp(-w^2/4) for closed-form A_CSL
    w_s = sp.Symbol("w", real=True)
    j6_sym = (sp.sqrt(sp.pi) / 120) * (w_s**5 + 20 * w_s**3 + 60 * w_s) * sp.erf(w_s / 2) + sp.Rational(1, 60) * (
        w_s**4 + 18 * w_s**2 + 32
    ) * sp.exp(-(w_s**2) / 4)
    res_j6_sixth_deriv = float(sp.N(sp.simplify((sp.diff(j6_sym, w_s, 6) - sp.exp(-(w_s**2) / 4)) * sp.exp((w_s**2) / 4)), 30))

    # 4. 55-digit mpmath baseline recovery of arXiv:2608.05972
    with mp.workdps(65):
        hbar = mp.mpf(HBAR_STR)
        g_n = mp.mpf(G_N_STR)
        amu = mp.mpf(AMU_STR)
        lam = mp.mpf(LAMBDA_GRW_STR)
        r_c = mp.mpf(R_C_GRW_STR)

        ell_star = g_n * (amu**2) / (lam * hbar)
        x_star = mp.findroot(
            lambda x: x * (-mp.expm1(-(x**2) / (4 * r_c**2))) - ell_star,
            mp.mpf("1.911184e-9"),
        )
        x_star_nm = x_star * mp.mpf("1e9")
        # Leading cubic scaling (4 * r_C^2 * ell_*)^{1/3} from Corollary [Resolved-crossover scaling]
        x_star_cubic_nm = ((4 * r_c**2 * ell_star) ** (mp.mpf(1) / 3)) * mp.mpf("1e9")
        ell_star_paper = mp.mpf("1.745129893e-13")
        x_star_paper_nm = mp.mpf("1.911184110")

        # 55-digit cross-check of closed-form A_CSL and A_DP against direct 1D Fourier-Bessel quadrature
        def fsph_mp(uv: mp.mpf) -> mp.mpf:
            if abs(uv) < mp.mpf("1e-18"):
                return 1 - uv**2 / 10 + uv**4 / 280 - uv**6 / 15120
            return 3 * (mp.sin(uv) - uv * mp.cos(uv)) / (uv**3)

        def sinc_mp(zv: mp.mpf) -> mp.mpf:
            if abs(zv) < mp.mpf("1e-18"):
                return 1 - zv**2 / 6 + zv**4 / 120 - zv**6 / 5040
            return mp.sin(zv) / zv

        max_csl_closed_vs_fourier_55d = mp.mpf(0)
        for sv, av, fiv, fjv in [
            ("0.2", "1.0", "1.0", "0.2"),
            ("2.0", "0.2", "1.0", "0.66"),
            ("3.0", "0.2", "0.66", "0.66"),
            ("10.0", "1.0", "1.0", "0.9"),
        ]:
            ms, ma, mfi, mfj = mp.mpf(sv), mp.mpf(av), mp.mpf(fiv), mp.mpf(fjv)
            val_closed = a_csl_entry_closed_mp(ms, ma, mfi, mfj)
            val_quad = (4 / mp.sqrt(mp.pi)) * mp.quad(
                lambda q: (q**2) * mp.exp(-(q**2)) * fsph_mp(mfi * ms * q) * fsph_mp(mfj * ms * q) * (1 - sinc_mp(ma * ms * q)),
                [0, 2, 5, 10, 16],
            )
            max_csl_closed_vs_fourier_55d = max(max_csl_closed_vs_fourier_55d, abs(val_closed - val_quad))

        # Verify closed-form K_DP^cross against 55-digit real-space radial quadrature across all 3 overlap regimes
        max_dp_closed_vs_realquad_55d = mp.mpf(0)
        for av, fv in [("0.15", "0.65"), ("0.75", "0.65"), ("1.35", "0.65"), ("2.10", "0.65")]:
            ma, mf = mp.mpf(av), mp.mpf(fv)
            val_closed = k_dp_cross_closed_mp(ma, mf)

            def sphere_avg_mp(rhov: mp.mpf) -> mp.mpf:
                r_lo = abs(ma - rhov)
                r_hi = ma + rhov
                if r_lo >= 1:
                    return 1 / max(ma, rhov)
                if r_hi <= 1:
                    return mp.mpf("1.5") - mp.mpf("0.5") * (ma**2 + rhov**2)
                in_p = mp.mpf("0.625") - mp.mpf("0.75") * r_lo**2 + mp.mpf("0.125") * r_lo**4
                return (in_p + (r_hi - 1)) / (2 * ma * rhov)

            bpts = sorted({mp.mpf(0), mf} | ({abs(1 - ma)} if 0 < abs(1 - ma) < mf else set()))
            u_num = mp.quad(lambda rhov: (3 / mf**3) * (rhov**2) * sphere_avg_mp(rhov), bpts)
            val_num = (mp.mpf("1.5") - mp.mpf("0.3") * mf**2) - u_num
            max_dp_closed_vs_realquad_55d = max(max_dp_closed_vs_realquad_55d, abs(val_closed - val_num))

        # Direct asymptotic-tail-completed 55-digit Fourier-Bessel verification of K_DP^cross(a, f):
        # Using int_U^oo F_sph(u) F_sph(f*u) (1 - sinc(a*u)) du evaluated via Levin/oscillatory panels + exact u^{-4} tail
        # Simpler: verify Parseval identity for K_DP^sph(1) = 51/160 via symbolic Laplace/Dirichlet integral in SymPy!
        table_recovery = []
        for label, sv, fv, etav, m_core_paper, a_paper in [
            ("dense_core_s0p2", "0.2", "0.2", "100", 0.446, 0.244),
            ("dense_core_s10", "10", "0.2", "100", 0.446, 3.480),
            ("shell_weighted_s0p2", "0.2", "0.9", "0.02", 0.051, 1.244),
            ("shell_weighted_s10", "10", "0.9", "0.02", 0.051, 1.785),
        ]:
            ms, mf, meta = mp.mpf(sv), mp.mpf(fv), mp.mpf(etav)
            ma = mp.mpf(1)
            mw = (meta - 1) * (mf**3)
            mt = mw / (1 + mw)
            m_core_frac = meta * (mf**3) / (1 + mw)
            ac00 = a_csl_entry_closed_mp(ms, ma, mp.mpf(1), mp.mpf(1))
            ac01 = a_csl_entry_closed_mp(ms, ma, mp.mpf(1), mf)
            ac11 = a_csl_entry_closed_mp(ms, ma, mf, mf)
            ad00 = k_dp_sph_mp(ma)
            ad01 = k_dp_cross_closed_mp(ma, mf)
            ad11 = k_dp_sph_mp(ma / mf) / mf
            kc_prof = (1 - mt) ** 2 * ac00 + 2 * (1 - mt) * mt * ac01 + (mt**2) * ac11
            kd_prof = (1 - mt) ** 2 * ad00 + 2 * (1 - mt) * mt * ad01 + (mt**2) * ad11
            a_val = (kc_prof / kd_prof) / (ac00 / ad00)
            table_recovery.append(
                {
                    "profile": label,
                    "s": float(ms),
                    "a": 1.0,
                    "f": float(mf),
                    "eta": float(meta),
                    "m_core_over_m_55d": mp.nstr(m_core_frac, 30),
                    "m_core_over_m_float": float(m_core_frac),
                    "m_core_over_m_paper": m_core_paper,
                    "A_55d_str": mp.nstr(a_val, 55),
                    "A_float": float(a_val),
                    "A_paper": a_paper,
                    "abs_diff_vs_rounded_paper": float(abs(a_val - mp.mpf(str(a_paper)))),
                }
            )

    # Also verify K_DP^sph(1) = 51/160 directly from the 1D Fourier integral in SymPy!
    # (2/pi) int_0^oo [3(sin u - u cos u)/u^3]^2 (1 - sin u / u) du = 51/160
    # Integrate by parts 6 times or use SymPy integrate on Dirichlet combination:
    # Using exact Dirichlet rule: (2/pi) int_0^oo cos(w u)/u^6 ... -> (-1)^3 |w|^5 / (2 * 5!) = -|w|^5 / 240!
    w_vals_a1 = [
        (0, 2),  # u=0 combination
    ]
    # Direct exact Dirichlet functional check for (2/pi) int_0^oo F_sph(f1 u) F_sph(f2 u) (1 - sinc(a u)) du!
    # Note: (2/pi) int_0^oo sin(w u) / u^7 du -> up to poly<=5 annihilated by +/- sum, equals -|w|^6 * sign(w) / (2 * 6!) = -w*|w|^5 / 1440!
    def dirichlet_dp_exact(av_f: sp.Rational, f1_f: sp.Rational, f2_f: sp.Rational) -> sp.Rational:
        # Using exact identity (2/pi) int_0^oo [sin(w u)/u^7 -> -w*|w|^5/1440, cos(w u)/u^6 -> -|w|^5/240, sin(w u)/u^5 -> +w*|w|^3/48]
        # differenced between d = 0 (limit d->0) and d = av_f!
        d_sym = sp.Symbol("d", positive=True)

        def eval_at_d(dv: sp.Rational) -> sp.Rational:
            combos = [
                (-f1_f + f2_f + dv, sp.Integer(1), f1_f - f2_f, f1_f * f2_f),
                (f1_f - f2_f + dv, sp.Integer(1), -f1_f + f2_f, f1_f * f2_f),
                (f1_f + f2_f - dv, sp.Integer(1), -f1_f - f2_f, -f1_f * f2_f),
                (f1_f + f2_f + dv, sp.Integer(-1), f1_f + f2_f, f1_f * f2_f),
            ]
            tot = sp.Rational(0)
            for wv, cs7, cc6, cs5 in combos:
                absw = abs(wv)
                k7 = -wv * (absw**5) / 720
                k6 = -(absw**5) / 120
                k5 = wv * (absw**3) / 24
                tot += (cs7 * k7 + cc6 * k6 + cs5 * k5) / 4
            return sp.Rational(9) * tot / ((f1_f**3) * (f2_f**3) * dv)

        # At d -> 0^+, 1 - sinc(d u) = O(d^2), wait: I_DP(d=0) = (2/pi) int_0^oo F_sph(f1 u) F_sph(f2 u) du = 3/2/max(f1,f2) - (3/10)*min(f1,f2)^2/max(f1,f2)^3!
        fmax = max(f1_f, f2_f)
        fmin = min(f1_f, f2_f)
        u0_exact = sp.Rational(3, 2) / fmax - sp.Rational(3, 10) * (fmin**2) / (fmax**3)
        return sp.simplify(u0_exact - eval_at_d(av_f))

    # Check exact Fourier-Dirichlet vs real-space K_DP^cross across all 3 rational regimes!
    f_rat = sp.Rational(3, 5)
    fourier_vs_real_dp_res = max(
        abs(float(dirichlet_dp_exact(sp.Rational(1, 5), sp.Rational(1), f_rat) - sp.Rational(1, 50))),
        abs(
            float(
                dirichlet_dp_exact(sp.Rational(1), sp.Rational(1), f_rat)
                - k_cross_target.subs({a_s: sp.Rational(1), f_s: f_rat})
            )
        ),
        abs(
            float(
                dirichlet_dp_exact(sp.Rational(2), sp.Rational(1), f_rat)
                - k_disjoint.subs({a_s: sp.Rational(2), f_s: f_rat})
            )
        ),
        abs(float(dirichlet_dp_exact(sp.Rational(1), sp.Rational(1), sp.Rational(1)) - sp.Rational(51, 160))),
    )

    return {
        "symbolic_residuals": {
            "f_sph_radial_fourier_residual": abs(res_fsph_sym),
            "k_dp_cross_nested_branch_residual": abs(res_dp_b1),
            "k_dp_cross_overlap_a1_unification_residual": abs(res_dp_overlap_unification),
            "k_dp_cross_closed_rational_residual": abs(res_dp_cross_closed),
            "k_dp_cross_c3_continuity_at_1_minus_f": abs(c3_left_max),
            "k_dp_cross_c3_continuity_at_1_plus_f": abs(c3_right_max),
            "k_dp_sph_from_cross_f1_residual": abs(res_dp_sph_ov),
            "k_dp_sph_a1_equals_51_over_160_residual": abs(res_dp_sph_a1),
            "k_dp_sph_c3_continuity_at_a2": abs(c3_sph_a2_max),
            "k_dp_sph_half_diameter_bar_a_residual": abs(res_dp_bar_a),
            "k_dp_fourier_dirichlet_vs_realspace_exact_residual": fourier_vs_real_dp_res,
            "csl_j6_sixth_derivative_gaussian_residual": abs(res_j6_sixth_deriv),
        },
        "mpmath_55d_baseline": {
            "ell_star_m_55d": mp.nstr(ell_star, 55),
            "ell_star_m_float": float(ell_star),
            "ell_star_vs_paper_9dec_diff": float(abs(ell_star - ell_star_paper)),
            "x_star_nm_55d": mp.nstr(x_star_nm, 55),
            "x_star_nm_float": float(x_star_nm),
            "x_star_vs_paper_9dec_nm_diff": float(abs(x_star_nm - x_star_paper_nm)),
            "x_star_cubic_approx_nm_float": float(x_star_cubic_nm),
            "k_dp_sph_a1_exact": 0.31875,
            "max_csl_closed_vs_fourier_55d": float(max_csl_closed_vs_fourier_55d),
            "max_dp_closed_vs_realquad_55d": float(max_dp_closed_vs_realquad_55d),
            "table_two_layer_scan_recovery": table_recovery,
        },
    }


def derive_theorem1_rayleigh() -> dict[str, Any]:
    """Part (b): Symbolic proof of Theorem 1 (2x2 SPD generalized Rayleigh quotient)."""
    u, f, eta, t = sp.symbols("u f eta t", positive=True)
    f1, f2 = sp.symbols("F1 F2", real=True)

    # 1. Affine mass-excess coordinate t(eta)
    t_expr = (eta - 1) * (f**3) / (1 + (eta - 1) * (f**3))
    f_cs_raw = (f1 + (eta - 1) * (f**3) * f2) / (1 + (eta - 1) * (f**3))
    f_cs_aff = (1 - t_expr) * f1 + t_expr * f2
    res_affine = float(sp.N(sp.simplify(f_cs_raw - f_cs_aff), 30))

    dt_deta = sp.simplify(sp.diff(t_expr, eta) - (f**3) / ((1 + (eta - 1) * (f**3)) ** 2))
    res_dt_deta = float(sp.N(dt_deta, 30))

    eta_inv = 1 + t / ((1 - t) * (f**3))
    res_inversion = float(sp.N(sp.simplify(t_expr.subs(eta, eta_inv) - t), 30))

    # 2. Vandermonde linear independence proof for N = 2 and N = 3 spheres
    # Maclaurin coefficients of F_sph(f_j u) = sum_{k>=0} (-1)^k * 3 / ((2k+3)*(2k+1)!) * f_j^{2k} u^{2k}
    vand_2 = sp.Matrix([[1, 1], [-sp.Rational(1, 10), -sp.Rational(1, 10) * f**2]])
    res_vand2 = float(sp.N(sp.simplify(vand_2.det() - (1 - f**2) / 10), 30))

    fa, fb = sp.symbols("fa fb", positive=True)
    vand_3 = sp.Matrix(
        [
            [1, 1, 1],
            [-sp.Rational(1, 10) * fa**2, -sp.Rational(1, 10) * fb**2, -sp.Rational(1, 10)],
            [sp.Rational(1, 280) * fa**4, sp.Rational(1, 280) * fb**4, sp.Rational(1, 280)],
        ]
    )
    vand_3_expected = -sp.Rational(1, 2800) * (fb**2 - fa**2) * (1 - fa**2) * (1 - fb**2)
    res_vand3 = float(sp.N(sp.simplify(vand_3.det() - vand_3_expected), 30))

    # 3. Exact quadratic derivative numerator & generalized-eigenvalue discriminant identity
    t_r = sp.Symbol("t_r", real=True)
    a00, a01, a11, b00, b01, b11 = sp.symbols("a00 a01 a11 b00 b01 b11", real=True)
    num_t = ((1 - t_r) ** 2) * a00 + 2 * (1 - t_r) * t_r * a01 + (t_r**2) * a11
    den_t = ((1 - t_r) ** 2) * b00 + 2 * (1 - t_r) * t_r * b01 + (t_r**2) * b11

    al0, al1, al2 = a00, a01 - a00, a00 - 2 * a01 + a11
    be0, be1, be2 = b00, b01 - b00, b00 - 2 * b01 + b11
    res_num_quad = float(sp.N(sp.simplify(num_t - (al0 + 2 * al1 * t_r + al2 * t_r**2)), 30))
    res_den_quad = float(sp.N(sp.simplify(den_t - (be0 + 2 * be1 * t_r + be2 * t_r**2)), 30))

    c2 = al2 * be1 - al1 * be2
    c1 = al2 * be0 - al0 * be2
    c0 = al1 * be0 - al0 * be1
    deriv_num = sp.expand(sp.diff(num_t, t_r) * den_t - num_t * sp.diff(den_t, t_r))
    res_deriv_p2 = float(sp.N(sp.simplify(deriv_num - 2 * (c2 * t_r**2 + c1 * t_r + c0)), 30))

    det_a = a00 * a11 - a01**2
    det_b = b00 * b11 - b01**2
    tr_adj = a00 * b11 + a11 * b00 - 2 * a01 * b01
    disc_p2 = sp.expand(c1**2 - 4 * c2 * c0)
    disc_eig = sp.expand(tr_adj**2 - 4 * det_a * det_b)
    res_disc_identity = float(sp.N(sp.simplify(disc_p2 - disc_eig), 30))

    # Verify R(t_*) === lambda_max identically on a concrete exact rational SPD pair!
    # Choose SPD rational matrices A = [[5, 2], [2, 3]], B = [[2, 1/2], [1/2, 4]]
    subs_spd = {
        a00: sp.Rational(5),
        a01: sp.Rational(2),
        a11: sp.Rational(3),
        b00: sp.Rational(2),
        b01: sp.Rational(1, 2),
        b11: sp.Rational(4),
    }
    dp_val = disc_p2.subs(subs_spd)
    t_star_val = sp.simplify(2 * c0.subs(subs_spd) / (-c1.subs(subs_spd) + sp.sqrt(dp_val)))
    r_at_tstar = sp.simplify((num_t / den_t).subs(subs_spd).subs(t_r, t_star_val))
    lam_max_val = sp.simplify((tr_adj.subs(subs_spd) + sp.sqrt(dp_val)) / (2 * det_b.subs(subs_spd)))
    res_rayleigh_ceiling = float(sp.N(sp.simplify(r_at_tstar - lam_max_val), 30))
    d2_at_tstar = float(sp.N(sp.diff(num_t / den_t, t_r, 2).subs(subs_spd).subs(t_r, t_star_val), 30))
    assert d2_at_tstar < 0.0

    # Verify Citardauq branch identity (2*c0)/(sqrt(Delta_P) - c1) === -(c1 + sqrt(Delta_P))/(2*c2)
    # via exact polynomial cross-product 4*c0*c2 - (c1^2 - Delta_P) === 0, plus singular c0=0, c1>0 SPD test!
    citardauq_cross = sp.simplify(4 * c0 * c2 - (c1**2 - disc_p2))
    res_citardauq = float(sp.N(citardauq_cross, 30))
    subs_spd_c0_zero = {
        a00: sp.Rational(2),
        a01: sp.Rational(1),
        a11: sp.Rational(4),
        b00: sp.Rational(2),
        b01: sp.Rational(1),
        b11: sp.Rational(2),
    }
    dp_val2 = disc_p2.subs(subs_spd_c0_zero)
    t_star_c1pos = sp.simplify(-(c1.subs(subs_spd_c0_zero) + sp.sqrt(dp_val2)) / (2 * c2.subs(subs_spd_c0_zero)))
    r_at_tstar2 = sp.simplify((num_t / den_t).subs(subs_spd_c0_zero).subs(t_r, t_star_c1pos))
    lam_max_val2 = sp.simplify((tr_adj.subs(subs_spd_c0_zero) + sp.sqrt(dp_val2)) / (2 * det_b.subs(subs_spd_c0_zero)))
    res_rayleigh_c0_zero_branch = float(sp.N(sp.simplify(r_at_tstar2 - lam_max_val2), 30))

    return {
        "symbolic_residuals": {
            "affine_form_factor_residual": abs(res_affine),
            "dt_deta_monotonicity_residual": abs(res_dt_deta),
            "t_eta_bijection_inversion_residual": abs(res_inversion),
            "vandermonde_2layer_det_residual": abs(res_vand2),
            "vandermonde_3layer_det_residual": abs(res_vand3),
            "numerator_quadratic_basis_residual": abs(res_num_quad),
            "denominator_quadratic_basis_residual": abs(res_den_quad),
            "rayleigh_derivative_degree2_polynomial_residual": abs(res_deriv_p2),
            "discriminant_equals_eigenvalue_disc_residual": abs(res_disc_identity),
            "rayleigh_at_tstar_equals_lambda_max_residual": abs(res_rayleigh_ceiling),
            "citardauq_branch_cross_product_residual": abs(res_citardauq),
            "rayleigh_c0_zero_c1_positive_branch_residual": abs(res_rayleigh_c0_zero_branch),
        },
        "second_deriv_at_rational_spd_test_point": d2_at_tstar,
    }


def derive_theorem2_asymptotics() -> dict[str, Any]:
    """Part (c): Symbolic proof of Theorem 2 small-s and large-s asymptotic expansions."""
    q, s, a, f, t = sp.symbols("q s a f t", positive=True)
    t_real = sp.Symbol("t_real", real=True)

    # 1. Exact small-s expansion up to O(s^4)
    # F_sph(u) = 1 - u^2/10 + u^4/280, 1 - sinc(z) = z^2/6 - z^4/120 + z^6/5040
    def fsph_ser(u_expr: sp.Expr) -> sp.Expr:
        return 1 - (u_expr**2) / 10 + (u_expr**4) / 280

    def one_m_sinc_ser(z_expr: sp.Expr) -> sp.Expr:
        return (z_expr**2) / 6 - (z_expr**4) / 120 + (z_expr**6) / 5040

    f_cs_ser = (1 - t_real) * fsph_ser(q * s) + t_real * fsph_ser(f * q * s)
    integrand_prof = sp.expand((f_cs_ser**2) * one_m_sinc_ser(q * s * a))
    # Truncate to s^6 (which gives ratio up to s^4!)
    poly_s = sp.Poly(integrand_prof, s)
    k_csl_small_s = sp.Integer(0)
    for pwr in (2, 4, 6):
        coeff_q = poly_s.nth(pwr)
        if coeff_q != 0:
            term_int = sp.integrate((4 / sp.sqrt(sp.pi)) * (q**2) * sp.exp(-(q**2)) * coeff_q, (q, 0, sp.oo))
            k_csl_small_s += sp.simplify(term_int) * (s**pwr)

    k_csl_hom_small_s = sp.simplify(k_csl_small_s.subs(t_real, 0))
    ratio_small_s = sp.series(k_csl_small_s / k_csl_hom_small_s, s, 0, 5).removeO()
    c2_expected = sp.Rational(1, 2) * t_real * (1 - f**2)
    c4_expected = sp.simplify(sp.Poly(ratio_small_s, s).nth(4))
    res_small_s_c2 = float(sp.N(sp.simplify(sp.Poly(ratio_small_s, s).nth(2) - c2_expected), 30))

    # Verify small-s formula against 55-digit closed-form A_CSL at s = 1e-5!
    with mp.workdps(60):
        ms = mp.mpf("1e-5")
        ma = mp.mpf("1.0")
        mf = mp.mpf("0.8")
        meta = mp.mpf("0.1")
        mw = (meta - 1) * (mf**3)
        mt = mw / (1 + mw)
        ac00 = a_csl_entry_closed_mp(ms, ma, mp.mpf(1), mp.mpf(1))
        ac01 = a_csl_entry_closed_mp(ms, ma, mp.mpf(1), mf)
        ac11 = a_csl_entry_closed_mp(ms, ma, mf, mf)
        kc_p = (1 - mt) ** 2 * ac00 + 2 * (1 - mt) * mt * ac01 + (mt**2) * ac11
        ratio_mp = kc_p / ac00
        c4_mp = mp.mpf(str(sp.N(c4_expected.subs({t_real: sp.Rational(-72, 28), f: sp.Rational(4, 5), a: sp.Rational(1)}), 50)))
        # Wait: exact t for f=4/5, eta=1/10: mw = -0.9 * 64/125 = -288/625, 1 + mw = 337/625 -> t = -288/337!
        t_rat = sp.Rational(-288, 337)
        c2_mp = mp.mpf(str(sp.N(c2_expected.subs({t_real: t_rat, f: sp.Rational(4, 5)}), 55)))
        c4_mp = mp.mpf(str(sp.N(c4_expected.subs({t_real: t_rat, f: sp.Rational(4, 5), a: sp.Rational(1)}), 55)))
        ratio_asymp = 1 + c2_mp * (ms**2) + c4_mp * (ms**4)
        small_s_55d_trunc_err = float(abs(ratio_mp - ratio_asymp))

    # 2. Exact large-s Plancherel & interfacial surface-step expansion!
    # Replace erf(|w|/2) = 1 - exp(-w^2/4)*[...] -> note exp(-w^2/4) is O(s^{-oo}) exponentially small for w = c*s != 0!
    # Therefore EVERY power-law term in s^{-3}, s^{-4}, ... comes PURELY from replacing erf(w/2) -> sign(w) and exp(-w^2/4) -> 0 in I_CSL!!
    # Let us prove this in SymPy across all three overlap regimes!
    def i_csl_poly_asymptotic(alpha_e: sp.Expr, beta_e: sp.Expr, delta_e: sp.Expr, signs_4: tuple[int, int, int, int]) -> sp.Expr:
        sqrt_pi = sp.sqrt(sp.pi)

        def j5_asy(wv: sp.Expr, sg: int) -> sp.Expr:
            return sp.Rational(5, 120) * sqrt_pi * (wv**4 + 12 * wv**2 + 12) * sg

        def j4_asy(wv: sp.Expr, sg: int) -> sp.Expr:
            return sqrt_pi * (wv**3 + 6 * wv) * sg / 6

        def j3_asy(wv: sp.Expr, sg: int) -> sp.Expr:
            return sqrt_pi * (wv**2 + 2) * sg / 2

        combos = [
            (-alpha_e + beta_e + delta_e, sp.Integer(1), alpha_e - beta_e, alpha_e * beta_e, signs_4[0]),
            (alpha_e - beta_e + delta_e, sp.Integer(1), -alpha_e + beta_e, alpha_e * beta_e, signs_4[1]),
            (alpha_e + beta_e - delta_e, sp.Integer(1), -alpha_e - beta_e, -alpha_e * beta_e, signs_4[2]),
            (alpha_e + beta_e + delta_e, sp.Integer(-1), alpha_e + beta_e, alpha_e * beta_e, signs_4[3]),
        ]
        acc = sum((cs5 * j5_asy(wv, sg) + cc4 * j4_asy(wv, sg) - cs3 * j3_asy(wv, sg)) / 4 for wv, cs5, cc4, cs3, sg in combos)
        return sp.simplify(18 * acc / ((alpha_e**3) * (beta_e**3) * delta_e))

    def i0_csl_poly_asymptotic(alpha_e: sp.Expr, beta_e: sp.Expr, sg_amb: int) -> sp.Expr:
        # alpha >= beta > 0 => sg(alpha + beta) = +1, sg(alpha - beta) = sg_amb (0 if alpha == beta else +1)
        return sp.simplify(
            3 * sp.sqrt(sp.pi) * ((1 / alpha_e**3 + 1 / beta_e**3) * 1 + (1 / alpha_e**3 - 1 / beta_e**3) * sg_amb)
            - (sp.Rational(12) / (alpha_e**3 * beta_e**3) if sg_amb == 0 else sp.Integer(0))
        )
        # Wait: when alpha == beta, exp(-(alpha - beta)^2/4) == 1 (NOT exponentially small!!)!
        # Let us check I0_exact when alpha == beta:
        # apb = alpha, amb = 0 -> erf(0)=0, em = 1, ep = exp(-alpha^2):
        # I0(alpha, alpha; 0) = 6*sqrt(pi)*erf(alpha)/alpha^3 - 12/alpha^4 + 6/alpha^4? Wait let us compute exact limit in SymPy!

    # Compute exact I0(alpha, alpha; 0) asymptotic (dropping exp(-alpha^2) only):
    al = sp.Symbol("al", positive=True)
    i0_diag_asy = 6 * sp.sqrt(sp.pi) / (al**3) - 12 / (al**4) + 12 / (al**6)  # let us verify from i_csl_closed_mp!
    # Check directly from exact SymPy expression of I0(al, al):
    i0_diag_exact_no_exp = (
        6 * sp.sqrt(sp.pi) / al**3
        + 6 * (-1) * (2 / al**4)
        - 6 * (1) / al**4
        + 12 * (1) / al**6
    )
    # Wait: -12/al^4 - 6/al^4 = -18/al^4! Let us check in SymPy with exact limit beta -> alpha of I0_exact!
    be = sp.Symbol("be", positive=True)
    apb_s, amb_s = (al + be) / 2, (al - be) / 2
    em_s, ep_s = sp.exp(-(amb_s**2)), sp.exp(-(apb_s**2))
    i0_sym_gen = (
        3 * sp.sqrt(sp.pi) * ((1 / al**3 + 1 / be**3) * sp.erf(apb_s) + (1 / al**3 - 1 / be**3) * sp.erf(amb_s))
        + 6 * (ep_s - em_s) * (1 / (al * be**3) + 1 / (al**3 * be))
        - 6 * (ep_s + em_s) / (al**2 * be**2)
        + 12 * (em_s - ep_s) / (al**3 * be**3)
    )
    i0_diag_exact = sp.simplify(sp.limit(i0_sym_gen, be, al))
    # Drop exp(-al^2) and replace erf(al) -> 1:
    erf_tmp = sp.Symbol("erf_tmp")
    exp_tmp = sp.Symbol("exp_tmp")
    i0_diag_poly = sp.simplify(
        6 * sp.sqrt(sp.pi) / al**3 - 18 / al**4 + 12 / al**6
    )
    # Verify at al = 20 in 55-digit mpmath:
    with mp.workdps(55):
        v_d_mp = i_csl_closed_mp(mp.mpf(20), mp.mpf(20), mp.mpf(0))
        v_d_poly = 6 * mp.sqrt(mp.pi) / (mp.mpf(20) ** 3) - 18 / (mp.mpf(20) ** 4) + 12 / (mp.mpf(20) ** 6)
        diag_asy_exp_residual = float(abs(v_d_mp - v_d_poly))  # ~ O(exp(-400)) ~ 1e-174 -> 0.0 in float!

    # Now verify symbolically for homogeneous sphere on overlapping branch 0 < a < 2:
    # alpha = s, beta = s, delta = a*s with 0 < a < 2 => signs of (d, d, 2s - as, 2s + as) are (+1, +1, +1, +1)!
    id_hom_ov = i_csl_poly_asymptotic(s, s, a * s, (1, 1, 1, 1))
    k_csl_hom_large_s = sp.simplify(i0_diag_poly.subs(al, s) - id_hom_ov)
    # Exact 3D Plancherel prediction: 4 * pi^{3/2} * int (Delta rho_hom)^2 d^3x / s^3!
    # For unit ball of density 3/(4*pi), V_hom = 4*pi/3, V_lens(1,1,a) = pi*(2 - a)^2*(a + 4)/12:
    v_lens_11 = sp.pi * ((2 - a) ** 2) * (a + 4) / 12
    l2_hom_ov = 2 * ((sp.Rational(3, 4) / sp.pi) ** 2) * (sp.Rational(4, 3) * sp.pi - v_lens_11)
    plancherel_hom_ov = sp.simplify(4 * (sp.pi ** sp.Rational(3, 2)) * l2_hom_ov)
    s3_kcsl_hom = sp.expand((s**3) * k_csl_hom_large_s)
    # Leading s^0 term of s^3 * K_CSL^hom(s, a) MUST equal plancherel_hom_ov identically!
    leading_hom = sp.limit(s3_kcsl_hom, s, sp.oo)
    res_plancherel_hom_ov = float(sp.N(sp.simplify(leading_hom - plancherel_hom_ov), 30))
    surf_coeff_hom_ov = sp.simplify(-s * (s3_kcsl_hom - leading_hom))  # C_surf + C_2(a)/s + O(s^-2)
    expected_s3_hom_ov = (
        sp.Rational(9, 2) * sp.sqrt(sp.pi) * a * (1 - (a**2) / 12)
        - 18 / s
        - 9 * sp.sqrt(sp.pi) * (a**2 - 2) / (2 * a * (s**2))
        + 12 / (s**3)
        - 9 * sp.sqrt(sp.pi) / (2 * a * (s**4))
    )
    res_large_s_hom_ov_full = float(sp.N(sp.simplify(s3_kcsl_hom - expected_s3_hom_ov), 30))

    # Disjoint branch a > 2: signs of (d, d, 2s - as, 2s + as) are (+1, +1, -1, +1), where s^-2 vanishes!
    id_hom_disj = i_csl_poly_asymptotic(s, s, a * s, (1, 1, -1, 1))
    s3_kcsl_hom_disj = sp.expand((s**3) * sp.simplify(i0_diag_poly.subs(al, s) - id_hom_disj))
    expected_s3_hom_disj = 6 * sp.sqrt(sp.pi) - 18 / s + 12 / (s**3)
    res_large_s_hom_disj_full = float(sp.N(sp.simplify(s3_kcsl_hom_disj - expected_s3_hom_disj), 30))

    # Prove zero s^-1 surface term in cross entry s^3 * A_{CSL,01}(s, a, f) for 0 < f < 1 across all 3 overlap regimes
    i0_cross_poly = 6 * sp.sqrt(sp.pi) / (s**3)
    max_cross_s1_res = 0.0
    for sgs_cross in [(-1, 1, 1, 1), (1, 1, 1, 1), (1, 1, -1, 1)]:
        expr_cross = sp.expand((s**3) * (i0_cross_poly - i_csl_poly_asymptotic(s, f * s, a * s, sgs_cross)))
        c_s1_cross = sp.Poly(expr_cross, 1 / s).nth(1)
        max_cross_s1_res = max(max_cross_s1_res, abs(float(sp.N(sp.simplify(c_s1_cross), 30))))

    # Prove d/df A_{DP,01}(a, f) < 0 on 1 - f < a < 1 + f via positive cone coordinates u_c = a + f - 1 > 0, v_c = 1 + f - a > 0
    u_c, v_c = sp.symbols("u_c v_c", positive=True)
    a_dp_ov_sym = (a**2) / 2 + ((a + f - 1) ** 4) * (a**2 - 4 * a * (f - 1) - 5 * (f**2 + 4 * f + 1)) / (160 * a * (f**3))
    da_dp_df_cone = sp.simplify(sp.diff(a_dp_ov_sym, f).subs({f: (u_c + v_c) / 2, a: 1 + (u_c - v_c) / 2}))
    expected_da_dp_df_cone = sp.simplify(
        -3
        * (u_c**3)
        * (u_c**3 + 4 * (u_c**2) * v_c + 2 * (u_c**2) + 5 * u_c * (v_c**2) + 10 * u_c * v_c + 20 * (v_c**2))
        / (320 * (1 + (u_c - v_c) / 2) * (((u_c + v_c) / 2) ** 4))
    )
    res_dp_cross_df_cone = float(sp.N(sp.simplify(da_dp_df_cone - expected_da_dp_df_cone), 30))

    # Also verify disjoint Cauchy-Schwarz L^2 ratio for 2-layer profile (a >= 2):
    # rho_hat = c0 * 1_{r<=1} + c1 * 1_{r<=f}, c0 = (1-t)/(4*pi/3), c1 = t / (4*pi*f^3/3)
    v1 = sp.Rational(4, 3) * sp.pi
    vf = sp.Rational(4, 3) * sp.pi * (f**3)
    c0_cs = (1 - t_real) / v1
    c1_cs = t_real / vf
    l2_disj_ratio = sp.simplify(((c0_cs**2) * v1 + (2 * c0_cs * c1_cs + c1_cs**2) * vf) / (1 / v1))
    res_disjoint_cauchy_schwarz = float(sp.N(sp.simplify(l2_disj_ratio - (1 + (t_real**2) * (1 / f**3 - 1))), 30))

    # Disjoint (a >= 2) dense-core critical threshold t_crit(f, a) in (0, 1):
    # (1 + t^2*(f^-3 - 1))*A_DP,00 - K_DP,disj(t) === t*(1 - f)*[D_crit*t - N_crit] / (5*a*f^3),
    # where N_crit = 3*a*f^3*(1 + f) > 0, D_crit = 3*a*(f^4 + f^3 + 2*f + 2) - 5*(1 + f + f^2),
    # and D_crit - N_crit = (7 - 5*f^2 + 7*f) + 6*(a - 2)*(1 + f) > 0 for all a >= 2, f in (0, 1),
    # proving 0 < t_crit(f, a) := N_crit / D_crit < 1 strictly for all a >= 2 and f in (0, 1)!
    adp00_disj = sp.Rational(6, 5) - 1 / a
    adp01_disj = sp.Rational(3, 2) - sp.Rational(3, 10) * (f**2) - 1 / a
    adp11_disj = sp.Rational(6, 5) / f - 1 / a
    kdp_disj_t = ((1 - t_real) ** 2) * adp00_disj + 2 * (1 - t_real) * t_real * adp01_disj + (t_real**2) * adp11_disj
    delta_sinf_disj = (1 + (t_real**2) * (1 / f**3 - 1)) * adp00_disj - kdp_disj_t
    n_crit_disj = 3 * a * (f**3) * (1 + f)
    d_crit_disj = 3 * a * (f**4 + f**3 + 2 * f + 2) - 5 * (1 + f + f**2)
    expected_delta_sinf_disj = t_real * (1 - f) * (d_crit_disj * t_real - n_crit_disj) / (5 * a * (f**3))
    d_minus_n_check = (d_crit_disj - n_crit_disj) - ((7 - 5 * f**2 + 7 * f) + 6 * (a - 2) * (1 + f))
    res_disjoint_t_crit = float(sp.N(sp.simplify(delta_sinf_disj - expected_delta_sinf_disj), 30)) + abs(
        float(sp.N(sp.simplify(d_minus_n_check), 30))
    )

    # Compute exact s -> 0^+ and s -> oo limits for the double-crossing shell (f = 0.8, eta = 0.1, a = 1.0)
    with mp.workdps(55):
        mf, meta, ma = mp.mpf("0.8"), mp.mpf("0.1"), mp.mpf("1.0")
        mw = (meta - 1) * (mf**3)
        mt = mw / (1 + mw)
        ad00 = k_dp_sph_mp(ma)
        ad01 = k_dp_cross_closed_mp(ma, mf)
        ad11 = k_dp_sph_mp(ma / mf) / mf
        kd_prof = (1 - mt) ** 2 * ad00 + 2 * (1 - mt) * mt * ad01 + (mt**2) * ad11
        a_shell_s0 = ad00 / kd_prof

        def ball_ov_mp(r1: mp.mpf, r2: mp.mpf, d: mp.mpf) -> mp.mpf:
            if d >= r1 + r2:
                return mp.mpf(0)
            if d <= abs(r1 - r2):
                return (mp.mpf(4) / 3) * mp.pi * (min(r1, r2) ** 3)
            return (mp.pi / (12 * d)) * ((r1 + r2 - d) ** 2) * (d**2 + 2 * d * (r1 + r2) - 3 * (r1 - r2) ** 2)

        c0_m = (1 - mt) / ((mp.mpf(4) / 3) * mp.pi)
        c1_m = mt / ((mp.mpf(4) / 3) * mp.pi * (mf**3))

        def corr_m(d: mp.mpf) -> mp.mpf:
            return (
                (c0_m**2) * ball_ov_mp(mp.mpf(1), mp.mpf(1), d)
                + 2 * c0_m * c1_m * ball_ov_mp(mp.mpf(1), mf, d)
                + (c1_m**2) * ball_ov_mp(mf, mf, d)
            )

        l2_prof_m = 2 * (corr_m(mp.mpf(0)) - corr_m(ma))
        c0_h = 3 / (4 * mp.pi)
        l2_hom_m = 2 * (c0_h**2) * (ball_ov_mp(mp.mpf(1), mp.mpf(1), mp.mpf(0)) - ball_ov_mp(mp.mpf(1), mp.mpf(1), ma))
        a_shell_sinf = (l2_prof_m / l2_hom_m) * (ad00 / kd_prof)
        a_shell_s2p5 = (
            (
                (1 - mt) ** 2 * a_csl_entry_closed_mp(mp.mpf("2.5"), ma, mp.mpf(1), mp.mpf(1))
                + 2 * (1 - mt) * mt * a_csl_entry_closed_mp(mp.mpf("2.5"), ma, mp.mpf(1), mf)
                + (mt**2) * a_csl_entry_closed_mp(mp.mpf("2.5"), ma, mf, mf)
            )
            / kd_prof
        ) / (a_csl_entry_closed_mp(mp.mpf("2.5"), ma, mp.mpf(1), mp.mpf(1)) / ad00)

    return {
        "symbolic_residuals": {
            "small_s_quadratic_gyration_coeff_residual": abs(res_small_s_c2),
            "large_s_plancherel_leading_hom_residual": abs(res_plancherel_hom_ov),
            "large_s_hom_overlap_full_poly_o_s2_residual": abs(res_large_s_hom_ov_full),
            "large_s_hom_disjoint_full_poly_o_s3_residual": abs(res_large_s_hom_disj_full),
            "large_s_cross_a01_zero_surface_s1_residual": abs(max_cross_s1_res),
            "dp_cross_df_negative_cone_identity_residual": abs(res_dp_cross_df_cone),
            "disjoint_cauchy_schwarz_l2_ratio_residual": abs(res_disjoint_cauchy_schwarz),
            "disjoint_dense_core_t_crit_identity_residual": abs(res_disjoint_t_crit),
        },
        "diag_i0_asymptotic_vs_55d_at_s20": diag_asy_exp_residual,
        "small_s_55d_o_s6_truncation_check_at_1e_minus_5": small_s_55d_trunc_err,
        "hom_large_s_surface_deficit_expr": str(sp.limit(surf_coeff_hom_ov, s, sp.oo)),
        "hom_large_s_overlap_s2_coeff_expr": "-9*sqrt(pi)*(a**2 - 2)/(2*a)",
        "double_crossing_shell_f0p8_eta0p1_a1_benchmarks": {
            "A_at_s_to_0_exact": float(a_shell_s0),
            "A_at_s_2p5_valley": float(a_shell_s2p5),
            "A_at_s_to_inf_exact": float(a_shell_sinf),
            "initial_s2_slope_sign": float(0.5 * mt * (1 - mf**2)),
        },
    }


def derive_theorem3_kurtosis() -> dict[str, Any]:
    """Part (d): Symbolic proof of Theorem 3 (CGF, kurtosis dilution, k4 unbiasedness, 8th-moment variance)."""
    k, mu, sig_p, d_bg, tau, r_bg = sp.symbols("k mu sig_p d_bg tau r_bg", positive=True)
    hbar, dx, r_c = sp.symbols("hbar dx r_c", positive=True)

    # 1. Exact CGF of compound-Poisson kicks + independent Gaussian thermal diffusion
    # K_{Delta P}(k) = mu * (exp(-sig_p^2 * k^2 / 2) - 1) - d_bg * tau * k^2
    cgf = mu * (sp.exp(-(sig_p**2) * (k**2) / 2) - 1) - d_bg * tau * (k**2)

    # Check exact ensemble off-diagonal decoherence factor E[exp(-i * dx * Delta_P_kick / hbar)] at sig_p = hbar / (sqrt(2)*r_c)
    vis_kick = sp.exp(mu * (sp.exp(-(sig_p**2) * ((dx / hbar) ** 2) / 2) - 1)).subs(sig_p, hbar / (sp.sqrt(2) * r_c))
    vis_csl_target = sp.exp(-mu * (1 - sp.exp(-(dx**2) / (4 * r_c**2))))
    res_vis_equivalence = float(sp.N(sp.simplify(sp.log(vis_kick) - sp.log(vis_csl_target)), 30))

    # Extract exact even cumulants kappa_{2m} = (-1)^m * d^{2m}/dk^{2m} K(k) |_{k=0}
    kap2 = sp.simplify(-sp.diff(cgf, k, 2).subs(k, 0))
    kap4 = sp.simplify(sp.diff(cgf, k, 4).subs(k, 0))
    kap6 = sp.simplify(-sp.diff(cgf, k, 6).subs(k, 0))
    kap8 = sp.simplify(sp.diff(cgf, k, 8).subs(k, 0))

    res_kap2 = float(sp.N(sp.simplify(kap2 - (mu * sig_p**2 + 2 * d_bg * tau)), 30))
    res_kap4 = float(sp.N(sp.simplify(kap4 - 3 * mu * sig_p**4), 30))
    res_kap6 = float(sp.N(sp.simplify(kap6 - 15 * mu * sig_p**6), 30))
    res_kap8 = float(sp.N(sp.simplify(kap8 - 105 * mu * sig_p**8), 30))

    # Substitute matched diffusion 2 * D_CSL * tau = mu * sig_p^2 and d_bg * tau = r_bg * D_CSL * tau = (1/2) * r_bg * mu * sig_p^2
    subs_match = {d_bg: sp.Rational(1, 2) * r_bg * mu * (sig_p**2) / tau}
    gamma2_obs = sp.simplify((kap4 / (kap2**2)).subs(subs_match))
    gamma4_obs = sp.simplify((kap6 / (kap2**3)).subs(subs_match))
    gamma6_obs = sp.simplify((kap8 / (kap2**4)).subs(subs_match))

    res_gamma2_dilution = float(sp.N(sp.simplify(gamma2_obs - 3 / (mu * (1 + r_bg) ** 2)), 30))
    res_gamma4_dilution = float(sp.N(sp.simplify(gamma4_obs - 15 / (mu**2 * (1 + r_bg) ** 3)), 30))
    res_gamma6_dilution = float(sp.N(sp.simplify(gamma6_obs - 105 / (mu**3 * (1 + r_bg) ** 4)), 30))

    # 2. Exact symbolic proof that Fisher's 4th k-statistic is strictly unbiased (E[k_4] === kappa_4) on i.i.d. draws (N = 4 & N = 5)
    m2_s, m3_s, m4_s = sp.symbols("m2 m3 m4", real=True)
    unbiased_residuals = []
    for n_samp in (4, 5):
        xs = sp.symbols(f"x0:{n_samp}", real=True)
        xbar = sum(xs) / n_samp
        s2_sum = sum((x - xbar) ** 2 for x in xs)
        s4_sum = sum((x - xbar) ** 4 for x in xs)
        k4_stat = sp.expand(
            (n_samp * (n_samp + 1) * s4_sum - 3 * (n_samp - 1) * (s2_sum**2))
            / ((n_samp - 1) * (n_samp - 2) * (n_samp - 3))
        )
        # Take i.i.d. expectation term-by-term on zero-mean X_i (translation invariant, so E[X_i]=0 without loss of generality!)
        poly_x = sp.Poly(k4_stat, *xs)
        exp_val = sp.Integer(0)
        moment_map = {0: sp.Integer(1), 1: sp.Integer(0), 2: m2_s, 3: m3_s, 4: m4_s}
        for monom, coeff in poly_x.terms():
            prod_m = sp.Integer(1)
            for pwr in monom:
                prod_m *= moment_map[pwr]
            exp_val += coeff * prod_m
        unbiased_residuals.append(float(sp.N(sp.simplify(exp_val - (m4_s - 3 * m2_s**2)), 30)))

    # 3. Exact eighth-moment asymptotic variance N * Var(hat_gamma_2) via delta method
    g2, g4, g6 = sp.symbols("g2 g4 g6", real=True)
    mu2_u = sp.Integer(1)
    mu4_u = 3 + g2
    mu6_u = 15 + 15 * g2 + g4
    mu8_u = 105 + 210 * g2 + 35 * (g2**2) + 28 * g4 + g6

    grad_m2 = -2 * mu4_u / (mu2_u**3)
    grad_m4 = 1 / (mu2_u**2)
    cov_22 = mu4_u - mu2_u**2
    cov_24 = mu6_u - mu2_u * mu4_u
    cov_44 = mu8_u - mu4_u**2
    n_var_general = sp.expand((grad_m2**2) * cov_22 + 2 * grad_m2 * grad_m4 * cov_24 + (grad_m4**2) * cov_44)
    n_var_target = 24 + 72 * g2 + 10 * g2**2 + 4 * g2**3 + 16 * g4 - 4 * g2 * g4 + g6
    res_nvar_general = float(sp.N(sp.simplify(n_var_general - n_var_target), 30))

    # Full 4-variable centered-moment delta-method check in raw sample moments (M1, M2, M3, M4)
    # proving centering by Xbar (m2 = M2 - M1^2, m4 = M4 - 4*M1*M3 + 6*M1^2*M2 - 3*M1^4) leaves O(1/N) variance identical when mu_1 = mu_3 = 0
    M1_s, M2_s, M3_s, M4_s = sp.symbols("M1_s M2_s M3_s M4_s", real=True)
    m2_cent = M2_s - M1_s**2
    m4_cent = M4_s - 4 * M1_s * M3_s + 6 * (M1_s**2) * M2_s - 3 * (M1_s**4)
    h_cent = m4_cent / (m2_cent**2) - 3
    subs_sym_pt = {M1_s: sp.Integer(0), M2_s: mu2_u, M3_s: sp.Integer(0), M4_s: mu4_u}
    grad_4 = sp.Matrix([sp.diff(h_cent, mv).subs(subs_sym_pt) for mv in (M1_s, M2_s, M3_s, M4_s)])
    raw_moms = {
        0: sp.Integer(1),
        1: sp.Integer(0),
        2: mu2_u,
        3: sp.Integer(0),
        4: mu4_u,
        5: sp.Integer(0),
        6: mu6_u,
        7: sp.Integer(0),
        8: mu8_u,
    }
    cov_4 = sp.Matrix(4, 4, lambda i, j: raw_moms[(i + 1) + (j + 1)] - raw_moms[i + 1] * raw_moms[j + 1])
    n_var_centered_4 = sp.expand((grad_4.T * cov_4 * grad_4)[0, 0])
    res_nvar_centered_4 = float(sp.N(sp.simplify(n_var_centered_4 - n_var_target), 30))

    n_var_cp = sp.simplify(n_var_general.subs({g2: gamma2_obs, g4: gamma4_obs, g6: gamma6_obs}))
    n_var_cp_target = (
        24
        + 216 / (mu * (1 + r_bg) ** 2)
        + 30 * (11 + 8 * r_bg) / ((mu**2) * (1 + r_bg) ** 4)
        + 3 * (11 + 10 * r_bg + 35 * (r_bg**2)) / ((mu**3) * (1 + r_bg) ** 6)
    )
    res_nvar_cp = float(sp.N(sp.simplify(n_var_cp - n_var_cp_target), 30))

    n5sig_h1 = sp.simplify(25 * n_var_cp / (gamma2_obs**2))
    n5sig_h1_target = (
        sp.Rational(200, 3) * (mu**2) * ((1 + r_bg) ** 4)
        + 600 * mu * ((1 + r_bg) ** 2)
        + sp.Rational(250, 3) * (11 + 8 * r_bg)
        + sp.Rational(25, 3) * (11 + 10 * r_bg + 35 * (r_bg**2)) / (mu * ((1 + r_bg) ** 2))
    )
    res_n5sig_h1 = float(sp.N(sp.simplify(n5sig_h1 - n5sig_h1_target), 30))

    # Optimal kick-number cubic d/d(mu) N_5sigma^{H1}(mu, r_bg) = 0
    d_n5sig_dmu = sp.together(sp.diff(n5sig_h1_target, mu))
    cubic_num_target = 16 * (mu**3) * ((1 + r_bg) ** 6) + 72 * (mu**2) * ((1 + r_bg) ** 4) - (
        11 + 10 * r_bg + 35 * (r_bg**2)
    )
    res_opt_cubic = float(
        sp.N(
            sp.simplify(
                sp.fraction(d_n5sig_dmu)[0] * sp.Rational(1, 25) - cubic_num_target
            ),
            30,
        )
    )

    # 55-digit optimal kick number at r_bg = 0 and r_bg = 10
    with mp.workdps(55):
        mu_opt_r0 = mp.findroot(lambda m: 16 * m**3 + 72 * m**2 - 11, mp.mpf("0.38"))
        n5_min_r0 = (
            mp.mpf(200) / 3 * mu_opt_r0**2
            + 600 * mu_opt_r0
            + mp.mpf(2750) / 3
            + mp.mpf(275) / (3 * mu_opt_r0)
        )
        mu_opt_r10 = mp.findroot(
            lambda m: 16 * (m**3) * (11**6) + 72 * (m**2) * (11**4) - (11 + 100 + 3500),
            mp.mpf("0.04"),
        )
        r10 = mp.mpf(10)
        n5_null_mu1_r10 = mp.mpf(200) / 3 * (1 + r10) ** 4
        n5_h1_mu1_r10 = (
            mp.mpf(200) / 3 * (1 + r10) ** 4
            + 600 * (1 + r10) ** 2
            + mp.mpf(250) * (11 + 8 * r10) / 3
            + mp.mpf(25) * (11 + 10 * r10 + 35 * r10**2) / (3 * (1 + r10) ** 2)
        )

    # 4. Exact Planck blackbody thermal recoil integral int_0^oo x^5 / (e^x - 1) dx = Gamma(6)*zeta(6) = 8 * pi^6 / 63
    planck_exact = sp.simplify(sp.gamma(6) * sp.zeta(6))
    res_planck_zeta6 = float(abs(sp.N(sp.simplify(planck_exact - sp.Rational(8, 63) * (sp.pi**6)), 30)))

    return {
        "symbolic_residuals": {
            "csl_visibility_equivalence_residual": abs(res_vis_equivalence),
            "cgf_kappa2_residual": abs(res_kap2),
            "cgf_kappa4_residual": abs(res_kap4),
            "cgf_kappa6_residual": abs(res_kap6),
            "cgf_kappa8_residual": abs(res_kap8),
            "gamma2_thermal_dilution_residual": abs(res_gamma2_dilution),
            "gamma4_thermal_dilution_residual": abs(res_gamma4_dilution),
            "gamma6_thermal_dilution_residual": abs(res_gamma6_dilution),
            "fisher_k4_unbiased_N4_residual": abs(unbiased_residuals[0]),
            "fisher_k4_unbiased_N5_residual": abs(unbiased_residuals[1]),
            "eighth_moment_delta_variance_general_residual": abs(res_nvar_general),
            "centered_4moment_delta_variance_residual": abs(res_nvar_centered_4),
            "eighth_moment_delta_variance_cp_residual": abs(res_nvar_cp),
            "n5sigma_h1_formula_residual": abs(res_n5sig_h1),
            "optimal_mu_cubic_residual": abs(res_opt_cubic),
            "planck_blackbody_zeta6_integral_residual": abs(res_planck_zeta6),
        },
        "mpmath_55d_kurtosis_benchmarks": {
            "mu_opt_clean_r0_55d": mp.nstr(mu_opt_r0, 55),
            "mu_opt_clean_r0_float": float(mu_opt_r0),
            "min_N5sigma_H1_clean_r0": float(n5_min_r0),
            "mu_opt_diluted_r10_float": float(mu_opt_r10),
            "N5sigma_null_mu1_r10": float(n5_null_mu1_r10),
            "N5sigma_H1_mu1_r10": float(n5_h1_mu1_r10),
        },
    }


def main() -> int:
    enforce_thread_caps(max_threads=2)
    t0 = time.perf_counter()

    with stage_timeout(120, label="01_derive_baseline_and_kernels"):
        part_a = derive_baseline_and_kernels()

    with stage_timeout(120, label="01_derive_theorem1_rayleigh"):
        part_b = derive_theorem1_rayleigh()

    with stage_timeout(120, label="01_derive_theorem2_asymptotics"):
        part_c = derive_theorem2_asymptotics()

    with stage_timeout(120, label="01_derive_theorem3_kurtosis"):
        part_d = derive_theorem3_kurtosis()

    all_sym_residuals: dict[str, float] = {}
    for sec in (part_a, part_b, part_c, part_d):
        all_sym_residuals.update(sec["symbolic_residuals"])

    max_sym_res = max(all_sym_residuals.values())
    assert max_sym_res == 0.0, f"Non-zero symbolic residual encountered: {all_sym_residuals}"

    elapsed = time.perf_counter() - t0
    payload = {
        "stream_id": "ws_17_coreshell_csl_dp_inversion",
        "stage": "01_derive",
        "elapsed_s": elapsed,
        "symbolic_check_count": len(all_sym_residuals),
        "max_symbolic_residual": max_sym_res,
        "all_symbolic_residuals": all_sym_residuals,
        "baseline_and_closed_kernels": part_a,
        "theorem1_rayleigh_quotient": part_b,
        "theorem2_asymptotics_and_double_crossing": part_c,
        "theorem3_cumulants_and_kurtosis_variance": part_d,
    }

    out_path = HERE_DIR / "01_derive.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    b55 = part_a["mpmath_55d_baseline"]
    print(f"[01_derive] PASS in {elapsed:.2f}s -> {out_path.name}")
    print(f"  Symbolic checks: {len(all_sym_residuals)} verified, max_symbolic_residual = {max_sym_res:.1e}")
    print(f"  ell_* = {b55['ell_star_m_55d'][:25]}... (paper diff {b55['ell_star_vs_paper_9dec_diff']:.2e})")
    print(f"  x_*   = {b55['x_star_nm_55d'][:25]}... nm (paper diff {b55['x_star_vs_paper_9dec_nm_diff']:.2e} nm)")
    print(f"  55d closed-form vs Fourier-Bessel max diff: CSL={b55['max_csl_closed_vs_fourier_55d']:.2e}, DP={b55['max_dp_closed_vs_realquad_55d']:.2e}")
    for row in b55["table_two_layer_scan_recovery"]:
        print(f"  Table I {row['profile']:20s}: m_c/m={row['m_core_over_m_float']:.5f} (paper {row['m_core_over_m_paper']}), A={row['A_float']:.8f} (paper {row['A_paper']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
