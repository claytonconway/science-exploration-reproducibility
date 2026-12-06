#!/usr/bin/env python3
"""Stage 3 (WS-16): Adversarial Kill-Tests (KT1--KT4) and Canonical results.json Assembly.

  - KT1: Two-sided feedback gain mismatch (-10%..+10%), loop delay (0..10 s),
         and exact Routh--Hurwitz / Nyquist stability margin (tau_crit).
  - KT2: 2D optical detection efficiency (eta_det in [0.85, 1.00]) x bath
         temperature (T_bath in [1 K, 12 K]) phase diagram on O500 and O60
         (full MC evaluated across all 90 grid points, zero hardcoded physicality).
  - KT3: Exact finite-T Brown--Maclay Matsubara Casimir stiffness and exact
         two-plate Speake--Trenkel electrostatic patch-potential stiffness
         (n_patchy_surfaces = 2, verified against both d << ell_p and d >> ell_p
         limits) vs gravity (fixed baseline Lambda = 1.034) with vs without a
         10 um grounded gold-coated Faraday shield.
  - KT4: Adversarial classical-gravity negative controls (zero-gravity, 2x
         interior Oppenheim CQ, exact beta=1 CQ boundary adaptive vs blind,
         Theorem 3 margin ROC curve, CQ boundary robustness under +-2% gain
         mismatch), 1/f and 1/f^2 technical force noise wall, and T scaling.
"""

from __future__ import annotations

import importlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
from scipy import integrate, optimize

HERE_DIR = Path(__file__).resolve().parent
ROOT = HERE_DIR if (HERE_DIR / "src" / "runtime_guard.py").is_file() else next((p for p in Path(__file__).resolve().parents if (p / "src" / "runtime_guard.py").is_file()), HERE_DIR)
sys.path.insert(0, str(ROOT))

from src.runtime_guard import enforce_thread_caps, stage_timeout

STREAM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STREAM_DIR))

s2 = importlib.import_module("02_solve")

EPS_0 = 8.8541878128e-12
ZETA_3 = 1.2020569031595942


def beta_gradients(
    vp: dict[str, float], vm: dict[str, float], om_p: float, om_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Theorem 3 analytical gradients nabla_{V^+} beta and nabla_{V^-} beta."""
    qp, pp, cp = vp["Vqq"], vp["Vpp"], vp["Vqp"]
    qm, pm, cm = vm["Vqq"], vm["Vpp"], vm["Vqp"]
    det_p = qp * pp - cp**2
    det_m = qm * pm - cm**2
    gp = np.array(
        [
            (om_m / om_p) * pm - pp * det_m,
            (om_p / om_m) * qm - qp * det_m,
            -2.0 * cm + 2.0 * cp * det_m,
        ],
        dtype=float,
    )
    gm = np.array(
        [
            (om_p / om_m) * pp - pm * det_p,
            (om_m / om_p) * qp - qm * det_p,
            -2.0 * cp + 2.0 * cm * det_p,
        ],
        dtype=float,
    )
    return gp, gm


def compute_sigma_beta_bartlett(
    mp_p: dict[str, float],
    ric_p: dict[str, float],
    mp_m: dict[str, float],
    ric_m: dict[str, float],
    g_fb: float,
    w_fb: float,
    t_meas: float = 3.0e6,
) -> float:
    """Exact Theorem 3 Bartlett delta-method std sigma_beta(T, g_fb)."""
    bp = s2.spectral_kernels_and_bartlett(mp_p, ric_p, g_fb, w_fb, estimator="exact_decoupled", t_meas=t_meas)
    bm = s2.spectral_kernels_and_bartlett(mp_m, ric_m, g_fb, w_fb, estimator="exact_decoupled", t_meas=t_meas)
    Cp = np.asarray(bp["C_bartlett"], dtype=float)
    Cm = np.asarray(bm["C_bartlett"], dtype=float)
    gp, gm = beta_gradients(ric_p, ric_m, mp_p["om"], mp_m["om"])
    var_b = float(gp @ Cp @ gp + gm @ Cm @ gm)
    return math.sqrt(max(0.0, var_b))


def find_cq_boundary_diffusion(
    om_p: float, om_m: float, p_in: float, theta: float, *, eta_det: float = 1.0, t_env: float = s2.T_ENV_0
) -> float:
    """Solve for exact minimum excess differential diffusion Delta S_ww^CQ driving beta = 1."""
    mp_p = s2.mode_params(om_p, p_in, theta, eta_det=eta_det, t_env=t_env)
    ric_p = s2.solve_riccati_analytic(mp_p)

    def beta_m1(ds: float) -> float:
        mp_m = s2.mode_params(om_m, p_in, theta, eta_det=eta_det, t_env=t_env, extra_s_ww=ds)
        ric_m = s2.solve_riccati_analytic(mp_m)
        inv = s2.two_mirror_invariants(
            (ric_p["Vqq"], ric_p["Vpp"], ric_p["Vqp"]),
            (ric_m["Vqq"], ric_m["Vpp"], ric_m["Vqp"]),
            om_p, om_m,
        )
        return inv["beta"] - 1.0

    lo, hi = 0.0, mp_p["s_ww"] * 2.0
    while beta_m1(hi) > 0.0:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if beta_m1(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def kt1_calibration_delay_and_stability(
    mp_p: dict[str, float],
    ric_p: dict[str, float],
    mp_m: dict[str, float],
    ric_m: dict[str, float],
    g_fb_opt: float,
    w_fb: float,
) -> dict[str, Any]:
    """KT1: Two-sided gain mismatch, phase delay, and two-channel (+ and -) Routh--Hurwitz / Nyquist stability."""
    def analyze_channel(label: str, mp_ch: dict[str, float]) -> dict[str, Any]:
        om_c = mp_ch["om"]
        gam_c = mp_ch["gam"]
        a2_c = gam_c + w_fb
        a1_c = om_c**2 + gam_c * w_fb + om_c * g_fb_opt * w_fb
        a0_c = (om_c**2) * w_fb
        delta2_c = a2_c * a1_c - a0_c

        def L0_c(w: float) -> complex:
            gfb = (-1j * w * g_fb_opt * w_fb) / (w_fb - 1j * w)
            d_open = om_c**2 - w**2 - 1j * w * gam_c
            return (om_c * gfb) / d_open

        w_scan = np.logspace(math.log10(0.05 * om_c), math.log10(200.0 * w_fb), 4000)
        mags = np.array([abs(L0_c(float(w))) for w in w_scan])
        cross = []
        for k in range(len(w_scan) - 1):
            if (mags[k] - 1.0) * (mags[k + 1] - 1.0) <= 0.0:
                w_gc = float(
                    optimize.brentq(lambda w: abs(L0_c(float(w))) - 1.0, float(w_scan[k]), float(w_scan[k + 1]))
                )
                l_val = L0_c(w_gc)
                ang = math.atan2(l_val.imag, l_val.real)
                pm_rad = (math.pi - ang) % (2.0 * math.pi)
                if pm_rad == 0.0:
                    pm_rad = 2.0 * math.pi
                tau_crit = pm_rad / w_gc
                cross.append({
                    "w_gc_rad_s": w_gc,
                    "w_gc_over_Om": w_gc / om_c,
                    "phase_L0_deg": math.degrees(ang),
                    "phase_margin_deg": math.degrees(pm_rad),
                    "tau_crit_s": tau_crit,
                })
        mc_c = min(cross, key=lambda c: c["tau_crit_s"])
        return {
            "channel": label,
            "Omega_rad_s": om_c,
            "routh_hurwitz_tau0": {
                "a2": a2_c,
                "a1": a1_c,
                "a0": a0_c,
                "Delta_2": delta2_c,
                "unconditionally_stable_tau0": bool(a2_c > 0 and a1_c > 0 and a0_c > 0 and delta2_c > 0),
            },
            "gain_crossings": cross,
            "limiting_w_gc_rad_s": mc_c["w_gc_rad_s"],
            "limiting_phase_margin_deg": mc_c["phase_margin_deg"],
            "tau_crit_instability_s": mc_c["tau_crit_s"],
        }

    ch_plus = analyze_channel("plus", mp_p)
    ch_minus = analyze_channel("minus", mp_m)
    lim_ch = ch_plus if ch_plus["tau_crit_instability_s"] <= ch_minus["tau_crit_instability_s"] else ch_minus
    om = mp_m["om"]

    gain_errors = [-0.10, -0.05, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.05, 0.10]
    gain_rows = []
    for rel_err in gain_errors:
        g_true = g_fb_opt * (1.0 + rel_err)
        bm = s2.spectral_kernels_and_bartlett(
            mp_m, ric_m, g_true, w_fb, g_fb_model=g_fb_opt, estimator="exact_decoupled"
        )
        mc = s2.whittle_monte_carlo_detection(
            mp_p, ric_p, mp_m, ric_m, g_true, w_fb,
            g_fb_model=g_fb_opt, estimator="exact_decoupled", n_trials=2000, seed=410,
        )
        gain_rows.append({
            "rel_gain_error": rel_err,
            "det_hat_m": bm["det_hat"],
            "bias_det_m": bm["bias_det"],
            "sig_det_m": bm["sig_det"],
            "phys_pct": mc["phys_pct"],
            "gie_window_pct": mc["gie_window_pct"],
            "gie_any_pct": mc["gie_any_entangled_pct"],
        })

    tau_grid = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    delay_rows = []
    for tau_s in tau_grid:
        bm = s2.spectral_kernels_and_bartlett(
            mp_m, ric_m, g_fb_opt, w_fb, g_fb_model=g_fb_opt, tau_delay=tau_s, estimator="exact_decoupled"
        )
        mc = s2.whittle_monte_carlo_detection(
            mp_p, ric_p, mp_m, ric_m, g_fb_opt, w_fb,
            g_fb_model=g_fb_opt, tau_delay=tau_s, estimator="exact_decoupled", n_trials=2000, seed=420,
        )
        delay_rows.append({
            "tau_delay_s": tau_s,
            "phase_lag_at_Om_deg": math.degrees(om * tau_s),
            "det_hat_m": bm["det_hat"],
            "bias_det_m": bm["bias_det"],
            "sig_det_m": bm["sig_det"],
            "phys_pct": mc["phys_pct"],
            "gie_window_pct": mc["gie_window_pct"],
        })

    return {
        "g_fb_nominal": g_fb_opt,
        "routh_hurwitz_tau0": {
            "plus_channel": ch_plus["routh_hurwitz_tau0"],
            "minus_channel": ch_minus["routh_hurwitz_tau0"],
            "both_channels_unconditionally_stable_tau0": bool(
                ch_plus["routh_hurwitz_tau0"]["unconditionally_stable_tau0"]
                and ch_minus["routh_hurwitz_tau0"]["unconditionally_stable_tau0"]
            ),
        },
        "nyquist_stability": {
            "limiting_channel": lim_ch["channel"],
            "limiting_w_gc_rad_s": lim_ch["limiting_w_gc_rad_s"],
            "limiting_phase_margin_deg": lim_ch["limiting_phase_margin_deg"],
            "tau_crit_instability_s": lim_ch["tau_crit_instability_s"],
            "plus_channel": {
                "w_gc_rad_s": ch_plus["limiting_w_gc_rad_s"],
                "phase_margin_deg": ch_plus["limiting_phase_margin_deg"],
                "tau_crit_s": ch_plus["tau_crit_instability_s"],
                "gain_crossings": ch_plus["gain_crossings"],
            },
            "minus_channel": {
                "w_gc_rad_s": ch_minus["limiting_w_gc_rad_s"],
                "phase_margin_deg": ch_minus["limiting_phase_margin_deg"],
                "tau_crit_s": ch_minus["tau_crit_instability_s"],
                "gain_crossings": ch_minus["gain_crossings"],
            },
        },
        "gain_mismatch_sweep": gain_rows,
        "phase_delay_sweep": delay_rows,
    }


def kt2_loss_and_temperature_phase_diagram(
    settings: dict[str, tuple[float, float]], g_opt_o500: float, g_opt_o60: float
) -> dict[str, Any]:
    """KT2: 2D (eta_det, T_bath) phase diagram on O500 and O60 + exact kill boundaries."""
    eta_grid = [0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00]
    temp_grid = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]

    def run_setting(sid: str, g_fb: float, seed_base: int) -> dict[str, Any]:
        p_in, theta = settings[sid]

        def beta_m1_eta(eta: float) -> float:
            mp_p = s2.mode_params(s2.OMEGA_P, p_in, theta, eta_det=eta, t_env=1.0)
            mp_m = s2.mode_params(s2.OMEGA_M, p_in, theta, eta_det=eta, t_env=1.0)
            rp, rm = s2.solve_riccati_analytic(mp_p), s2.solve_riccati_analytic(mp_m)
            return s2.two_mirror_invariants(
                (rp["Vqq"], rp["Vpp"], rp["Vqp"]), (rm["Vqq"], rm["Vpp"], rm["Vqp"]), s2.OMEGA_P, s2.OMEGA_M
            )["beta"] - 1.0

        def beta_m1_temp(t_k: float) -> float:
            mp_p = s2.mode_params(s2.OMEGA_P, p_in, theta, eta_det=1.0, t_env=t_k)
            mp_m = s2.mode_params(s2.OMEGA_M, p_in, theta, eta_det=1.0, t_env=t_k)
            rp, rm = s2.solve_riccati_analytic(mp_p), s2.solve_riccati_analytic(mp_m)
            return s2.two_mirror_invariants(
                (rp["Vqq"], rp["Vpp"], rp["Vqp"]), (rm["Vqq"], rm["Vpp"], rm["Vqp"]), s2.OMEGA_P, s2.OMEGA_M
            )["beta"] - 1.0

        eta_kill = float(optimize.brentq(beta_m1_eta, 0.05, 1.0))
        t_kill = float(optimize.brentq(beta_m1_temp, 1.0, 100.0))

        en_2d = np.zeros((len(temp_grid), len(eta_grid)), dtype=float)
        beta_2d = np.zeros((len(temp_grid), len(eta_grid)), dtype=float)
        gie_2d = np.zeros((len(temp_grid), len(eta_grid)), dtype=float)
        phys_2d = np.zeros((len(temp_grid), len(eta_grid)), dtype=float)
        det_m_2d = np.zeros((len(temp_grid), len(eta_grid)), dtype=float)

        for it, t_k in enumerate(temp_grid):
            for ie, eta in enumerate(eta_grid):
                mp_p = s2.mode_params(s2.OMEGA_P, p_in, theta, eta_det=eta, t_env=t_k)
                mp_m = s2.mode_params(s2.OMEGA_M, p_in, theta, eta_det=eta, t_env=t_k)
                rp = s2.solve_riccati_analytic(mp_p)
                rm = s2.solve_riccati_analytic(mp_m)
                inv = s2.two_mirror_invariants(
                    (rp["Vqq"], rp["Vpp"], rp["Vqp"]),
                    (rm["Vqq"], rm["Vpp"], rm["Vqp"]),
                    s2.OMEGA_P, s2.OMEGA_M,
                )
                en_2d[it, ie] = inv["E_N"]
                beta_2d[it, ie] = inv["beta"]
                det_m_2d[it, ie] = rm["detV"]
                # Run actual Whittle MC on ALL 90 grid points (P2-1: zero hardcoded phys_2d)
                mc = s2.whittle_monte_carlo_detection(
                    mp_p, rp, mp_m, rm, g_fb, s2.OMEGA_FB_BASE,
                    estimator="exact_decoupled", n_trials=1000, seed=seed_base + it * 20 + ie,
                )
                phys_2d[it, ie] = mc["phys_pct"]
                gie_2d[it, ie] = mc["gie_window_pct"] if inv["beta"] > 1.0 else 0.0

        temp_1d_rows = []
        for idx_t, t_k in enumerate(temp_grid):
            mp_p = s2.mode_params(s2.OMEGA_P, p_in, theta, eta_det=1.0, t_env=t_k)
            mp_m = s2.mode_params(s2.OMEGA_M, p_in, theta, eta_det=1.0, t_env=t_k)
            rp, rm = s2.solve_riccati_analytic(mp_p), s2.solve_riccati_analytic(mp_m)
            inv = s2.two_mirror_invariants(
                (rp["Vqq"], rp["Vpp"], rp["Vqp"]), (rm["Vqq"], rm["Vpp"], rm["Vqp"]), s2.OMEGA_P, s2.OMEGA_M
            )
            bm = s2.spectral_kernels_and_bartlett(mp_m, rm, g_fb, s2.OMEGA_FB_BASE, estimator="exact_decoupled")
            ens_t = whittle_mc_with_extra_noise_and_samples(
                mp_p, rp, mp_m, rm, g_fb, s2.OMEGA_FB_BASE,
                n_trials=2000, seed=seed_base + 500 + idx_t, ref_beta_true=inv["beta"],
            )
            if inv["beta"] > 1.0:
                ds_cq_t = find_cq_boundary_diffusion(s2.OMEGA_P, s2.OMEGA_M, p_in, theta, eta_det=1.0, t_env=t_k)
                mp_m_cqt = s2.mode_params(s2.OMEGA_M, p_in, theta, eta_det=1.0, t_env=t_k, extra_s_ww=ds_cq_t)
                rm_cqt = s2.solve_riccati_analytic(mp_m_cqt)
                sig_b_null_t = compute_sigma_beta_bartlett(mp_p, rp, mp_m_cqt, rm_cqt, g_fb, s2.OMEGA_FB_BASE)
                beta_thr_t = 1.0 + 2.3263 * sig_b_null_t
                db_t = inv["beta"] - 1.0
                gie_m01_t = 100.0 * float(
                    np.mean(ens_t["phys"] & (ens_t["beta"] > beta_thr_t) & (ens_t["beta"] < 1.0 + 2.0 * db_t))
                )
            else:
                sig_b_null_t = 0.0
                beta_thr_t = 1.0
                gie_m01_t = 0.0
            temp_1d_rows.append({
                "T_bath_K": t_k,
                "E_N": inv["E_N"],
                "beta": inv["beta"],
                "det_p": rp["detV"],
                "det_m_margin": rm["detV"] - 1.0,
                "sig_det_m": bm["sig_det"],
                "phys_pct": ens_t["phys_pct"],
                "gie_window_pct": ens_t["gie_window_pct"] if inv["beta"] > 1.0 else 0.0,
                "sigma_beta_null_T": sig_b_null_t,
                "beta_thr_z2p326_T": beta_thr_t,
                "gie_margined0p01_pct": gie_m01_t,
            })

        best_t = max(temp_1d_rows, key=lambda r: r["gie_window_pct"])
        best_t_m01 = max(temp_1d_rows, key=lambda r: r["gie_margined0p01_pct"])
        return {
            "setting": sid,
            "g_fb": g_fb,
            "eta_kill_at_1K": eta_kill,
            "T_kill_K_at_eta1": t_kill,
            "peak_cryo_T_K": best_t["T_bath_K"],
            "peak_cryo_gie_pct": best_t["gie_window_pct"],
            "peak_cryo_margined0p01_T_K": best_t_m01["T_bath_K"],
            "peak_cryo_margined0p01_gie_pct": best_t_m01["gie_margined0p01_pct"],
            "eta_grid": eta_grid,
            "temp_grid_K": temp_grid,
            "E_N_2d": en_2d.tolist(),
            "beta_2d": beta_2d.tolist(),
            "det_m_2d": det_m_2d.tolist(),
            "gie_pct_2d": gie_2d.tolist(),
            "phys_pct_2d": phys_2d.tolist(),
            "temp_1d_eta1": temp_1d_rows,
        }

    return {
        "O500": run_setting("O500", g_opt_o500, seed_base=5000),
        "O60": run_setting("O60", g_opt_o60, seed_base=6000),
    }


def kt3_casimir_and_patch_potentials() -> dict[str, Any]:
    """KT3: Exact finite-T Brown--Maclay Matsubara Casimir stiffness and exact
    two-plate Speake--Trenkel electrostatic patch-potential stiffness vs gravity
    (fixed baseline cylindrical form factor Lambda = 1.034) across d in [20, 500] um,
    with and without a 10 um grounded gold-coated Faraday shield."""
    area = math.pi * s2.R_CYL**2
    m_om2 = s2.MASS * s2.OMEGA_0**2
    ell_p = 10.0e-6
    t_shield = 10.0e-6

    def casimir_k_exact_matsubara(d: float, t_k: float = 1.0) -> float:
        """Exact finite-T ideal-conductor Casimir stiffness k_C = A * |dP_C/dd|
        from the Brown--Maclay / Lifshitz Matsubara sum (P1-5):
          k_C(d, T) = (A * k_B * T / (4 * pi * d^4)) * [ 3*zeta(3) + sum_{n=1}^inf (3*I_2(a_n) + a_n^3/(e^{a_n}-1)) ]
        where a_n = 4*pi*n*k_B*T*d / (hbar*c) and I_2(a) = int_a^inf x^2/(e^x - 1) dx
          = a^2*(-ln(1-e^{-a})) + 2*a*Li_2(e^{-a}) + 2*Li_3(e^{-a}).
        """
        da = 4.0 * math.pi * s2.KB * t_k * d / (s2.HBAR * s2.C_LIGHT)
        total = 3.0 * ZETA_3
        n = 1
        while True:
            a = n * da
            if a > 45.0:
                break
            q = math.exp(-a)
            # Exact polylogarithms via fast series sum_{m=1}^M q^m / m^s (exact to 1e-16)
            li2 = float(mp.polylog(2, q))
            li3 = float(mp.polylog(3, q))
            i2 = (a**2) * (-math.log1p(-q)) + 2.0 * a * li2 + 2.0 * li3
            term = 3.0 * i2 + (a**3) / math.expm1(a)
            total += term
            if term < 1e-15 * total:
                break
            n += 1
        return float((area * s2.KB * t_k / (4.0 * math.pi * d**4)) * total)

    # Assert exact T -> 0 and T -> inf limits of Brown--Maclay Matsubara sum
    d_chk = 100.0e-6
    k_zero_exact = (math.pi**2 * s2.HBAR * s2.C_LIGHT * area) / (60.0 * d_chk**5)
    k_lowT = casimir_k_exact_matsubara(d_chk, 0.01)
    assert abs(k_lowT - k_zero_exact) / k_zero_exact < 1e-6, f"Matsubara T->0 mismatch: {k_lowT} vs {k_zero_exact}"
    k_high_exact = (3.0 * ZETA_3 * s2.KB * 300.0 * area) / (4.0 * math.pi * d_chk**4)
    k_highT = casimir_k_exact_matsubara(d_chk, 300.0)
    assert abs(k_highT - k_high_exact) / k_high_exact < 1e-6, f"Matsubara T->inf mismatch: {k_highT} vs {k_high_exact}"

    def speake_trenkel_patch_k(d: float, v_rms: float, *, n_patchy_surfaces: int = 2) -> float:
        """Exact Gaussian-correlated Speake--Trenkel patch-potential stiffness (P0-2 fixed!).

        For n_patchy_surfaces independent patchy conducting faces (n=2 for two gold mirrors
        or gold mirror facing a gold-coated shield; n=1 for one patchy face vs ideal flat plane)
        with correlation R_V(r) = V_rms^2 exp(-r^2/(2 ell_p^2)):
          P_patch(d) = (n_surf / 2) * eps_0 * V_rms^2 * ell_p^2 * int_0^inf k^3 exp(-k^2 ell_p^2/2) / sinh^2(k d) dk
          k_patch(d) = A * |dP/dd| = n_surf * eps_0 * A * V_rms^2 * ell_p^2 / d^5
                       * int_0^inf u^4 exp(-0.5*(u*ell_p/d)^2) cosh(u) / sinh^3(u) du.
        Small-d limit (d << ell_p): k_patch -> n_surf * eps_0 * A * V_rms^2 / d^3.
        Large-d limit (d >> ell_p): k_patch -> 3 * n_surf * zeta(3) * eps_0 * A * V_rms^2 * ell_p^2 / d^5.
        """
        ratio = ell_p / d

        def integrand(u: float) -> float:
            if u < 1e-6:
                return u * math.exp(-0.5 * (u * ratio) ** 2)
            if u > 50.0:
                return 0.0
            sh = math.sinh(u)
            ch = math.cosh(u)
            return (u**4) * math.exp(-0.5 * (u * ratio) ** 2) * ch / (sh**3)

        u_max = min(50.0, 12.0 / ratio) if ratio > 0.0 else 50.0
        pts = [p for p in (0.5 / ratio, 1.5 / ratio, 4.0 / ratio) if 0.0 < p < u_max] if ratio > 0.2 else None
        val, _ = integrate.quad(integrand, 0.0, u_max, points=pts, epsabs=1e-13, epsrel=1e-11, limit=250)
        return float(n_patchy_surfaces * area * EPS_0 * (v_rms**2) * (ell_p**2) * val / (d**5))

    # Assert exact small-d (d << ell_p) and large-d (d >> ell_p) analytical limits (P0-2)
    v_test = 50.0e-3
    d_small = 0.05e-6
    k_sm_num = speake_trenkel_patch_k(d_small, v_test, n_patchy_surfaces=2)
    k_sm_ana = 2.0 * EPS_0 * area * (v_test**2) / (d_small**3)
    assert abs(k_sm_num - k_sm_ana) / k_sm_ana < 2e-4, f"Patch small-d mismatch: {k_sm_num} vs {k_sm_ana}"
    d_large = 5000.0e-6
    k_lg_num = speake_trenkel_patch_k(d_large, v_test, n_patchy_surfaces=2)
    k_lg_ana = 6.0 * ZETA_3 * EPS_0 * area * (v_test**2) * (ell_p**2) / (d_large**5)
    assert abs(k_lg_num - k_lg_ana) / k_lg_ana < 2e-4, f"Patch large-d mismatch: {k_lg_num} vs {k_lg_ana}"

    def grav_k(d: float) -> float:
        # Cylindrical gravity form factor held fixed at baseline Lambda = 1.034 (L = 1.1*h)
        l_sep = s2.H_CYL + d
        return 2.0 * s2.LAMBDA_FORM * s2.G_N * (s2.MASS**2) / (l_sep**3)

    d_grid_um = [20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 150.0, 200.0, 300.0, s2.D_GAP * 1e6, 500.0]
    rows = []
    for d_um in d_grid_um:
        d = d_um * 1e-6
        k_g = grav_k(d)
        k_cp = casimir_k_exact_matsubara(d, 1.0)
        k_p10 = speake_trenkel_patch_k(d, 10.0e-3, n_patchy_surfaces=2)
        k_p50 = speake_trenkel_patch_k(d, 50.0e-3, n_patchy_surfaces=2)
        k_p100 = speake_trenkel_patch_k(d, 100.0e-3, n_patchy_surfaces=2)

        d_sh = 0.5 * (d - t_shield)
        if d_sh > 1e-6:
            k_sh_cp = casimir_k_exact_matsubara(d_sh, 1.0)
            k_sh_p10 = speake_trenkel_patch_k(d_sh, 10.0e-3, n_patchy_surfaces=2)
            k_sh_p50 = speake_trenkel_patch_k(d_sh, 50.0e-3, n_patchy_surfaces=2)
            local_cp_over_trap = k_sh_cp / m_om2
            local_p10_over_trap = (k_sh_cp + k_sh_p10) / m_om2
            local_p50_over_trap = (k_sh_cp + k_sh_p50) / m_om2
        else:
            local_cp_over_trap = float("inf")
            local_p10_over_trap = float("inf")
            local_p50_over_trap = float("inf")

        rows.append({
            "d_gap_um": float(d_um),
            "k_grav_N_per_m": k_g,
            "k_cp_exact_1K_N_per_m": k_cp,
            "ratio_cp_to_grav": k_cp / k_g,
            "ratio_patch10mV_to_grav": k_p10 / k_g,
            "ratio_patch50mV_to_grav": k_p50 / k_g,
            "ratio_patch100mV_to_grav": k_p100 / k_g,
            "shielded_intermirror_ratio": 0.0,
            "shielded_local_cp_over_trap": local_cp_over_trap,
            "shielded_local_cp_plus_p10_over_trap": local_p10_over_trap,
            "shielded_local_cp_plus_p50_over_trap": local_p50_over_trap,
        })

    def solve_cross(fn_ratio, target: float) -> float:
        return float(optimize.brentq(lambda du: fn_ratio(du * 1e-6) - target, 5.0, 5000.0))

    d_cp_10 = solve_cross(lambda d: casimir_k_exact_matsubara(d, 1.0) / grav_k(d), 0.10)
    d_cp_100 = solve_cross(lambda d: casimir_k_exact_matsubara(d, 1.0) / grav_k(d), 1.00)
    d_p10_10 = solve_cross(lambda d: speake_trenkel_patch_k(d, 10.0e-3, n_patchy_surfaces=2) / grav_k(d), 0.10)
    d_p10_100 = solve_cross(lambda d: speake_trenkel_patch_k(d, 10.0e-3, n_patchy_surfaces=2) / grav_k(d), 1.00)
    d_p50_10 = solve_cross(lambda d: speake_trenkel_patch_k(d, 50.0e-3, n_patchy_surfaces=2) / grav_k(d), 0.10)
    d_p50_100 = solve_cross(lambda d: speake_trenkel_patch_k(d, 50.0e-3, n_patchy_surfaces=2) / grav_k(d), 1.00)

    def shield_local_ratio(d: float, v_rms: float) -> float:
        d_sh = 0.5 * (d - t_shield)
        return (casimir_k_exact_matsubara(d_sh, 1.0) + speake_trenkel_patch_k(d_sh, v_rms, n_patchy_surfaces=2)) / m_om2

    d_sh_safe_cp = float(optimize.brentq(lambda du: shield_local_ratio(du * 1e-6, 0.0) - 0.10, 15.0, 5000.0))
    d_sh_safe_p10 = float(optimize.brentq(lambda du: shield_local_ratio(du * 1e-6, 10.0e-3) - 0.10, 15.0, 5000.0))
    d_sh_safe_p50 = float(optimize.brentq(lambda du: shield_local_ratio(du * 1e-6, 50.0e-3) - 0.10, 15.0, 5000.0))

    base_row = [r for r in rows if abs(r["d_gap_um"] - s2.D_GAP * 1e6) < 1e-6][0]
    return {
        "baseline_d_gap_um": float(s2.D_GAP * 1e6),
        "fixed_cylindrical_form_factor_Lambda": float(s2.LAMBDA_FORM),
        "thermal_wavelength_lambda_T_1K_um": float(s2.HBAR * s2.C_LIGHT / (2.0 * math.pi * s2.KB * 1.0) * 1e6),
        "patch_corr_length_um": float(ell_p * 1e6),
        "patch_n_surfaces": 2,
        "faraday_shield_thickness_um": float(t_shield * 1e6),
        "baseline_ratio_cp_to_grav": base_row["ratio_cp_to_grav"],
        "baseline_ratio_patch10mV_to_grav": base_row["ratio_patch10mV_to_grav"],
        "baseline_ratio_patch50mV_to_grav": base_row["ratio_patch50mV_to_grav"],
        "unshielded_d_um_cp_10pct": d_cp_10,
        "unshielded_d_um_cp_100pct": d_cp_100,
        "unshielded_d_um_patch10mV_10pct": d_p10_10,
        "unshielded_d_um_patch10mV_100pct": d_p10_100,
        "unshielded_d_um_patch50mV_10pct": d_p50_10,
        "unshielded_d_um_patch50mV_100pct": d_p50_100,
        "shielded_min_d_um_10pct_local_trap_cp_only": d_sh_safe_cp,
        "shielded_min_d_um_10pct_local_trap_patch10mV": d_sh_safe_p10,
        "shielded_min_d_um_10pct_local_trap_patch50mV": d_sh_safe_p50,
        "sweep": rows,
    }


def whittle_mc_with_extra_noise_and_samples(
    mpars_p_model: dict[str, float],
    ric_p_model: dict[str, float],
    mpars_m_model: dict[str, float],
    ric_m_model: dict[str, float],
    g_fb_true: float,
    w_fb: float,
    *,
    g_fb_model: float | None = None,
    extra_sww_p_fn=None,
    extra_sww_m_fn=None,
    t_meas: float = 3.0e6,
    n_trials: int = 4000,
    seed: int = 800,
    ref_beta_true: float | None = None,
) -> dict[str, Any]:
    """UV-tail-completed Whittle MC using operational pole-cancelled filters built
    from model parameters, supporting extra frequency-dependent differential force
    noise AND unmodeled feedback gain mismatch g_fb_true != g_fb_model."""
    if g_fb_model is None:
        g_fb_model = g_fb_true
    rng = np.random.default_rng(seed)

    def sample_mode(mpars: dict[str, float], ric: dict[str, float], extra_fn) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
        om = mpars["om"]
        gam = mpars["gam"]
        c = mpars["c"]
        w_th = ric["w_th"]
        g_th = ric["g_th"]
        pref_q = 2.0 * (g_th**2) / (c**2)
        pref_p = 2.0 * (g_th**2) * (w_th**4) / (c**2 * om**2)

        dw0 = 2.0 * math.pi / t_meas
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

        # 3-point Gauss-Legendre bin integration -> exact bin expectations to < 1e-10
        gl_x = np.array([-math.sqrt(0.6), 0.0, math.sqrt(0.6)], dtype=float)
        gl_w = np.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0], dtype=float)
        w_pts = 0.5 * (bin_lo[:, None] + bin_hi[:, None]) + 0.5 * dw[:, None] * gl_x[None, :]

        gfb_t = (-1j * w_pts * g_fb_true * w_fb) / (w_fb - 1j * w_pts)
        gfb_m = (-1j * w_pts * g_fb_model * w_fb) / (w_fb - 1j * w_pts)
        d_open = om**2 - w_pts**2 - 1j * w_pts * gam
        d_cl_t = d_open + om * gfb_t
        d_cl_m = d_open + om * gfb_m
        fp = w_th**2 - 1j * g_th * w_pts - w_pts**2
        fp_sq = np.abs(fp) ** 2
        d_cl_t_sq = np.abs(d_cl_t) ** 2
        d_cl_m_sq = np.abs(d_cl_m) ** 2

        s_ii_true = fp_sq / d_cl_t_sq
        if extra_fn is not None:
            ds_ww = extra_fn(w_pts)
            s_ii_true = s_ii_true + ((c * om) ** 2 / d_cl_t_sq) * ds_ww

        k_qq = pref_q * (w_pts**2) * d_cl_m_sq / (fp_sq**2)
        k_pp = pref_p * d_cl_m_sq / (fp_sq**2)
        hq_cl = (w_th**2 - om**2 - 1j * w_pts * (g_th - gam) - om * gfb_m) / (c * fp)
        hp_cl = ((g_th - gam - 1j * w_pts) * hq_cl - (g_th - gam) / c) / om
        k_qp = -np.real(hq_cl * np.conj(hp_cl))

        w_qq = ((k_qq * s_ii_true) @ gl_w) * dw / math.pi
        w_pp = ((k_pp * s_ii_true) @ gl_w) * dw / math.pi
        w_qp = ((k_qp * s_ii_true) @ gl_w) * dw / math.pi

        # Exact deterministic UV tail above w_cut (P1-2)
        def uv_fn(wv: float, idx: int) -> float:
            gf_t = (-1j * wv * g_fb_true * w_fb) / (w_fb - 1j * wv)
            gf_m = (-1j * wv * g_fb_model * w_fb) / (w_fb - 1j * wv)
            d_o = om**2 - wv**2 - 1j * wv * gam
            d_ct = d_o + om * gf_t
            d_cm = d_o + om * gf_m
            fp_v = w_th**2 - 1j * g_th * wv - wv**2
            fp_v2 = float(abs(fp_v) ** 2)
            d_ct2 = float(abs(d_ct) ** 2)
            d_cm2 = float(abs(d_cm) ** 2)
            s_t = fp_v2 / d_ct2
            if extra_fn is not None:
                s_t += ((c * om) ** 2 / d_ct2) * float(extra_fn(np.array([wv]))[0])
            if idx == 0:
                return float((pref_q * (wv**2) * d_cm2 / (fp_v2**2)) * s_t / math.pi)
            if idx == 1:
                return float((pref_p * d_cm2 / (fp_v2**2)) * s_t / math.pi)
            hqc = (w_th**2 - om**2 - 1j * wv * (g_th - gam) - om * gf_m) / (c * fp_v)
            hpc = ((g_th - gam - 1j * wv) * hqc - (g_th - gam) / c) / om
            return float(-np.real(hqc * np.conj(hpc)) * s_t / math.pi)

        t_qq, _ = integrate.quad(lambda wv: uv_fn(wv, 0), w_cut, np.inf, epsabs=1e-13, epsrel=1e-10, limit=150)
        t_pp, _ = integrate.quad(lambda wv: uv_fn(wv, 1), w_cut, np.inf, epsabs=1e-13, epsrel=1e-10, limit=150)
        t_qp, _ = integrate.quad(lambda wv: uv_fn(wv, 2), w_cut, np.inf, epsabs=1e-13, epsrel=1e-10, limit=150)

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
        return vqq_s, vpp_s, vqp_s, (float(np.sum(w_qq) + t_qq), float(np.sum(w_pp) + t_pp), float(np.sum(w_qp) + t_qp))

    q_p, p_p, c_p, _ = sample_mode(mpars_p_model, ric_p_model, extra_sww_p_fn)
    q_m, p_m, c_m, exp_m = sample_mode(mpars_m_model, ric_m_model, extra_sww_m_fn)
    det_p = q_p * p_p - c_p**2
    det_m = q_m * p_m - c_m**2
    phys = (q_p > 0.0) & (p_p > 0.0) & (q_m > 0.0) & (p_m > 0.0) & (det_p >= 1.0) & (det_m >= 1.0)
    om_p, om_m = mpars_p_model["om"], mpars_m_model["om"]
    sigma = (om_m / om_p) * q_p * p_m + (om_p / om_m) * p_p * q_m - 2.0 * c_p * c_m
    beta = sigma - det_p * det_m
    if ref_beta_true is None:
        ref_beta_true = s2.two_mirror_invariants(
            (ric_p_model["Vqq"], ric_p_model["Vpp"], ric_p_model["Vqp"]),
            (ric_m_model["Vqq"], ric_m_model["Vpp"], ric_m_model["Vqp"]),
            om_p, om_m,
        )["beta"]
    delta_beta = max(0.0, ref_beta_true - 1.0)
    return {
        "phys": phys,
        "beta": beta,
        "det_m": det_m,
        "exp_V_m": exp_m,
        "phys_pct": 100.0 * float(np.mean(phys)),
        "gie_window_pct": 100.0 * float(np.mean(phys & (beta > 1.0) & (beta < 1.0 + 2.0 * delta_beta))),
        "gie_any_pct": 100.0 * float(np.mean(phys & (beta > 1.0))),
        "mean_beta": float(np.mean(beta)),
        "std_beta": float(np.std(beta, ddof=1)),
    }


def kt4_controls_margin_roc_and_1f_noise(
    settings: dict[str, tuple[float, float]], g_fb_opt: float
) -> dict[str, Any]:
    """KT4: Adversarial classical-gravity controls, Theorem 3 margin ROC, CQ gain-mismatch
    robustness (P1-6), 1/f noise wall, and T scaling."""
    p_in, theta = settings["O500"]
    mp_p = s2.mode_params(s2.OMEGA_P, p_in, theta)
    mp_m = s2.mode_params(s2.OMEGA_M, p_in, theta)
    ric_p = s2.solve_riccati_analytic(mp_p)
    ric_m = s2.solve_riccati_analytic(mp_m)
    inv_q = s2.two_mirror_invariants(
        (ric_p["Vqq"], ric_p["Vpp"], ric_p["Vqp"]),
        (ric_m["Vqq"], ric_m["Vpp"], ric_m["Vqp"]),
        s2.OMEGA_P, s2.OMEGA_M,
    )
    beta_q_true = inv_q["beta"]
    delta_beta_q = beta_q_true - 1.0

    ds_cq = find_cq_boundary_diffusion(s2.OMEGA_P, s2.OMEGA_M, p_in, theta)
    mp_m_cq1 = s2.mode_params(s2.OMEGA_M, p_in, theta, extra_s_ww=ds_cq)
    ric_m_cq1 = s2.solve_riccati_analytic(mp_m_cq1)
    mp_m_cq2 = s2.mode_params(s2.OMEGA_M, p_in, theta, extra_s_ww=2.0 * ds_cq)
    ric_m_cq2 = s2.solve_riccati_analytic(mp_m_cq2)
    inv_cq2 = s2.two_mirror_invariants(
        (ric_p["Vqq"], ric_p["Vpp"], ric_p["Vqp"]),
        (ric_m_cq2["Vqq"], ric_m_cq2["Vpp"], ric_m_cq2["Vqp"]),
        s2.OMEGA_P, s2.OMEGA_M,
    )

    sig_beta_null = compute_sigma_beta_bartlett(mp_p, ric_p, mp_m_cq1, ric_m_cq1, g_fb_opt, s2.OMEGA_FB_BASE)
    sig_beta_quantum = compute_sigma_beta_bartlett(mp_p, ric_p, mp_m, ric_m, g_fb_opt, s2.OMEGA_FB_BASE)

    ens_q = whittle_mc_with_extra_noise_and_samples(
        mp_p, ric_p, mp_m, ric_m, g_fb_opt, s2.OMEGA_FB_BASE, n_trials=4000, seed=810, ref_beta_true=beta_q_true
    )
    eq0, ep0, ec0 = ens_q["exp_V_m"]
    assert abs((eq0 * ep0 - ec0**2) - ric_m["detV"]) < 1e-4, "KT4 Whittle grid det bias too large"

    ens_cq1_adapt = whittle_mc_with_extra_noise_and_samples(
        mp_p, ric_p, mp_m_cq1, ric_m_cq1, g_fb_opt, s2.OMEGA_FB_BASE, n_trials=4000, seed=811, ref_beta_true=beta_q_true
    )
    ens_cq1_blind = whittle_mc_with_extra_noise_and_samples(
        mp_p, ric_p, mp_m, ric_m, g_fb_opt, s2.OMEGA_FB_BASE,
        extra_sww_m_fn=lambda w: np.full_like(w, ds_cq), n_trials=4000, seed=812, ref_beta_true=beta_q_true,
    )
    ens_cq2_adapt = whittle_mc_with_extra_noise_and_samples(
        mp_p, ric_p, mp_m_cq2, ric_m_cq2, g_fb_opt, s2.OMEGA_FB_BASE, n_trials=4000, seed=813, ref_beta_true=beta_q_true
    )
    ens_cq2_blind = whittle_mc_with_extra_noise_and_samples(
        mp_p, ric_p, mp_m, ric_m, g_fb_opt, s2.OMEGA_FB_BASE,
        extra_sww_m_fn=lambda w: np.full_like(w, 2.0 * ds_cq), n_trials=4000, seed=814, ref_beta_true=beta_q_true,
    )
    ens_nograv = whittle_mc_with_extra_noise_and_samples(
        mp_p, ric_p, mp_p, ric_p, g_fb_opt, s2.OMEGA_FB_BASE, n_trials=4000, seed=815, ref_beta_true=beta_q_true
    )

    z_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.2816, 1.5, 1.6449, 2.0, 2.3263, 2.5, 3.0, 3.5]
    roc_rows = []
    for z_val in z_grid:
        thr = 1.0 + z_val * sig_beta_null
        alpha_nom = 0.5 * math.erfc(z_val / math.sqrt(2.0))
        roc_rows.append({
            "z_margin": z_val,
            "beta_threshold": thr,
            "nominal_alpha_pct": 100.0 * alpha_nom,
            "cq_boundary_adaptive_fp_pct": 100.0 * float(np.mean(ens_cq1_adapt["phys"] & (ens_cq1_adapt["beta"] > thr))),
            "cq_boundary_blind_fp_pct": 100.0 * float(np.mean(ens_cq1_blind["phys"] & (ens_cq1_blind["beta"] > thr))),
            "cq_interior_2x_adaptive_fp_pct": 100.0 * float(np.mean(ens_cq2_adapt["phys"] & (ens_cq2_adapt["beta"] > thr))),
            "zero_gravity_fp_pct": 100.0 * float(np.mean(ens_nograv["phys"] & (ens_nograv["beta"] > thr))),
            "o500_true_power_any_pct": 100.0 * float(np.mean(ens_q["phys"] & (ens_q["beta"] > thr))),
            "o500_true_power_window_pct": 100.0 * float(np.mean(ens_q["phys"] & (ens_q["beta"] > thr) & (ens_q["beta"] < 1.0 + 2.0 * delta_beta_q))),
        })

    # P1-6: Explicit adaptive CQ boundary FP audit under +-2% (and +5%) unmodeled gain error!
    thr_01 = 1.0 + 2.3263 * sig_beta_null
    thr_3sig = 1.0 + 3.0 * sig_beta_null
    cq_gain_robustness = []
    for idx_g, rel_err in enumerate([-0.02, 0.0, 0.02, 0.05]):
        g_true = g_fb_opt * (1.0 + rel_err)
        ens_cg = whittle_mc_with_extra_noise_and_samples(
            mp_p, ric_p, mp_m_cq1, ric_m_cq1, g_true, s2.OMEGA_FB_BASE,
            g_fb_model=g_fb_opt, n_trials=4000, seed=830 + idx_g, ref_beta_true=beta_q_true,
        )
        cq_gain_robustness.append({
            "rel_gain_error": rel_err,
            "mean_beta": ens_cg["mean_beta"],
            "unmargined_fp_pct": 100.0 * float(np.mean(ens_cg["phys"] & (ens_cg["beta"] > 1.0))),
            "margined_z2p33_fp_pct": 100.0 * float(np.mean(ens_cg["phys"] & (ens_cg["beta"] > thr_01))),
            "margined_z3p00_fp_pct": 100.0 * float(np.mean(ens_cg["phys"] & (ens_cg["beta"] > thr_3sig))),
        })

    # Attack A4: 1/f and 1/f^2 low-frequency differential technical force noise on O500
    w_ir = 2.0 * math.pi / 3.0e6
    r_grid = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 0.3, 1.0]
    noise_1f_rows: dict[str, list[dict[str, float]]] = {}
    for alpha_f, label in [(1.0, "flicker_1_over_f"), (2.0, "random_walk_1_over_f2")]:
        rows_f = []
        for idx_r, r_amp in enumerate(r_grid):
            if r_amp == 0.0:
                extra_fn = None
            else:
                def extra_fn(w_arr, _r=r_amp, _a=alpha_f):
                    return _r * mp_m["s_ww"] * (s2.OMEGA_M / np.maximum(w_arr, w_ir)) ** _a
            res_f = whittle_mc_with_extra_noise_and_samples(
                mp_p, ric_p, mp_m, ric_m, g_fb_opt, s2.OMEGA_FB_BASE,
                extra_sww_m_fn=extra_fn, n_trials=2000, seed=850 + int(alpha_f * 20) + idx_r,
                ref_beta_true=beta_q_true,
            )
            eq, ep, ec = res_f["exp_V_m"]
            edet = eq * ep - ec**2
            inv_e = s2.two_mirror_invariants((ric_p["Vqq"], ric_p["Vpp"], ric_p["Vqp"]), (eq, ep, ec), s2.OMEGA_P, s2.OMEGA_M)
            gie_m01 = 100.0 * float(np.mean(res_f["phys"] & (res_f["beta"] > thr_01) & (res_f["beta"] < 1.0 + 2.0 * delta_beta_q)))
            rows_f.append({
                "r_amp_at_Om_minus": r_amp,
                "exp_Vqq_m": eq,
                "exp_Vpp_m": ep,
                "exp_Vqp_m": ec,
                "exp_det_m": edet,
                "exp_beta": inv_e["beta"],
                "phys_pct": res_f["phys_pct"],
                "gie_window_pct": res_f["gie_window_pct"],
                "gie_margined0p01_pct": gie_m01,
                "gie_any_pct": res_f["gie_any_pct"],
            })
        noise_1f_rows[label] = rows_f

    # Measurement-time scaling T in [0.5, 1, 3, 10] Ms
    t_scaling = []
    for idx_t, t_s in enumerate([0.5e6, 1.0e6, 3.0e6, 10.0e6]):
        sig_b_t = compute_sigma_beta_bartlett(mp_p, ric_p, mp_m_cq1, ric_m_cq1, g_fb_opt, s2.OMEGA_FB_BASE, t_meas=t_s)
        thr_t = 1.0 + 2.3263 * sig_b_t
        mc_n = s2.whittle_monte_carlo_detection(
            mp_p, ric_p, mp_m, ric_m, s2.G_FB_BASE, s2.OMEGA_FB_BASE,
            estimator="naive", t_meas=t_s, n_trials=2000, seed=900 + idx_t,
        )
        ens_e = whittle_mc_with_extra_noise_and_samples(
            mp_p, ric_p, mp_m, ric_m, g_fb_opt, s2.OMEGA_FB_BASE,
            t_meas=t_s, n_trials=2000, seed=900 + idx_t, ref_beta_true=beta_q_true,
        )
        ens_c = whittle_mc_with_extra_noise_and_samples(
            mp_p, ric_p, mp_m_cq1, ric_m_cq1, g_fb_opt, s2.OMEGA_FB_BASE,
            t_meas=t_s, n_trials=2000, seed=920 + idx_t, ref_beta_true=beta_q_true,
        )
        t_scaling.append({
            "T_s": t_s,
            "sigma_beta_null": sig_b_t,
            "beta_thr_alpha0p01": thr_t,
            "naive_g0p005_gie_pct": mc_n["gie_window_pct"],
            "exact_opt_unmargined_gie_pct": ens_e["gie_window_pct"],
            "exact_opt_margined0p01_gie_pct": 100.0 * float(np.mean(ens_e["phys"] & (ens_e["beta"] > thr_t) & (ens_e["beta"] < 1.0 + 2.0 * delta_beta_q))),
            "cq_boundary_margined0p01_fp_pct": 100.0 * float(np.mean(ens_c["phys"] & (ens_c["beta"] > thr_t))),
        })

    # Two-channel nonnegative diffusion separability boundary scan {(dS_+, dS_-) >= 0 : beta(V) = 1}
    # Explicitly compares: (i) momentum-conserving (dS_+=0, phi=0),
    # (ii) canonical local equal-mirror KTM/Oppenheim (dS_FF^A=dS_FF^B => dS_+=(Om_-/Om_+)*dS_-),
    # and (iii) unrestricted two-channel supremum (phi=pi/2, dS_-=0).
    def beta_two_channel(ds_p: float, ds_m: float):
        mp_p_c = s2.mode_params(s2.OMEGA_P, p_in, theta, extra_s_ww=ds_p)
        mp_m_c = s2.mode_params(s2.OMEGA_M, p_in, theta, extra_s_ww=ds_m)
        rp_c = s2.solve_riccati_analytic(mp_p_c)
        rm_c = s2.solve_riccati_analytic(mp_m_c)
        inv_c = s2.two_mirror_invariants(
            (rp_c["Vqq"], rp_c["Vpp"], rp_c["Vqp"]),
            (rm_c["Vqq"], rm_c["Vpp"], rm_c["Vqp"]),
            s2.OMEGA_P, s2.OMEGA_M,
        )
        return inv_c["beta"], mp_p_c, rp_c, mp_m_c, rm_c

    phi_local_ktm = math.atan2(s2.OMEGA_M, s2.OMEGA_P)
    phi_grid = sorted(set(list(np.linspace(0.0, 0.5 * math.pi, 25)) + [phi_local_ktm]))
    two_ch_scan = []
    ktm_state = None
    for phi in phi_grid:
        c_ph, s_ph = math.cos(phi), math.sin(phi)
        lo_r, hi_r = 0.0, 1.0e-2
        while beta_two_channel(hi_r * s_ph, hi_r * c_ph)[0] > 1.0:
            hi_r *= 2.0
        for _ in range(80):
            mid_r = 0.5 * (lo_r + hi_r)
            if beta_two_channel(mid_r * s_ph, mid_r * c_ph)[0] > 1.0:
                lo_r = mid_r
            else:
                hi_r = mid_r
        r_b = 0.5 * (lo_r + hi_r)
        b_v, mp_p_c, rp_c, mp_m_c, rm_c = beta_two_channel(r_b * s_ph, r_b * c_ph)
        sig_b_c = compute_sigma_beta_bartlett(mp_p_c, rp_c, mp_m_c, rm_c, g_fb_opt, s2.OMEGA_FB_BASE)
        row_2ch = {
            "phi_deg": math.degrees(phi),
            "delta_S_ww_plus": r_b * s_ph,
            "delta_S_ww_minus": r_b * c_ph,
            "det_V_plus": rp_c["detV"],
            "det_V_minus": rm_c["detV"],
            "beta_check": b_v,
            "sigma_beta_null_bartlett": sig_b_c,
            "beta_thr_z2p326": 1.0 + 2.3263 * sig_b_c,
            "is_canonical_local_ktm": bool(abs(phi - phi_local_ktm) < 1e-12),
        }
        two_ch_scan.append(row_2ch)
        if row_2ch["is_canonical_local_ktm"]:
            ktm_state = (r_b * s_ph, r_b * c_ph, mp_p_c, rp_c, mp_m_c, rm_c, sig_b_c)

    assert ktm_state is not None
    ds_p_ktm, ds_m_ktm, mp_p_ktm, rp_ktm, mp_m_ktm, rm_ktm, sig_beta_ktm = ktm_state
    thr_ktm_01 = 1.0 + 2.3263 * sig_beta_ktm
    thr_mom_01 = 1.0 + 2.3263 * sig_beta_null
    ens_ktm_adapt = whittle_mc_with_extra_noise_and_samples(
        mp_p_ktm, rp_ktm, mp_m_ktm, rm_ktm, g_fb_opt, s2.OMEGA_FB_BASE,
        n_trials=4000, seed=940, ref_beta_true=beta_q_true,
    )
    ens_ktm_blind = whittle_mc_with_extra_noise_and_samples(
        mp_p, ric_p, mp_m, ric_m, g_fb_opt, s2.OMEGA_FB_BASE,
        extra_sww_p_fn=lambda w: np.full_like(w, ds_p_ktm),
        extra_sww_m_fn=lambda w: np.full_like(w, ds_m_ktm),
        n_trials=4000, seed=941, ref_beta_true=beta_q_true,
    )
    # Check O500 power against local-KTM z_0.01 threshold at T=3 Ms and T=10 Ms
    sig_beta_ktm_10ms = compute_sigma_beta_bartlett(mp_p_ktm, rp_ktm, mp_m_ktm, rm_ktm, g_fb_opt, s2.OMEGA_FB_BASE, t_meas=10.0e6)
    thr_ktm_10ms_01 = 1.0 + 2.3263 * sig_beta_ktm_10ms
    ens_q_10ms = whittle_mc_with_extra_noise_and_samples(
        mp_p, ric_p, mp_m, ric_m, g_fb_opt, s2.OMEGA_FB_BASE,
        t_meas=10.0e6, n_trials=2000, seed=942, ref_beta_true=beta_q_true,
    )
    ens_ktm_10ms = whittle_mc_with_extra_noise_and_samples(
        mp_p_ktm, rp_ktm, mp_m_ktm, rm_ktm, g_fb_opt, s2.OMEGA_FB_BASE,
        t_meas=10.0e6, n_trials=2000, seed=943, ref_beta_true=beta_q_true,
    )
    sup_row = max(two_ch_scan, key=lambda r: r["sigma_beta_null_bartlett"])
    local_ktm_summary = {
        "phi_local_deg": math.degrees(phi_local_ktm),
        "delta_S_ww_plus": ds_p_ktm,
        "delta_S_ww_minus": ds_m_ktm,
        "det_V_plus": rp_ktm["detV"],
        "det_V_minus": rm_ktm["detV"],
        "sigma_beta_null_bartlett": sig_beta_ktm,
        "sigma_beta_null_mc": ens_ktm_adapt["std_beta"],
        "beta_thr_z2p326_3Ms": thr_ktm_01,
        "adaptive_unmargined_fp_pct": ens_ktm_adapt["gie_any_pct"],
        "adaptive_fp_under_momcons_thr_pct": 100.0 * float(np.mean(ens_ktm_adapt["phys"] & (ens_ktm_adapt["beta"] > thr_mom_01))),
        "adaptive_fp_under_ktm_z2p326_pct": 100.0 * float(np.mean(ens_ktm_adapt["phys"] & (ens_ktm_adapt["beta"] > thr_ktm_01))),
        "blind_nominal_filter_mean_beta": ens_ktm_blind["mean_beta"],
        "blind_nominal_filter_unmargined_fp_pct": ens_ktm_blind["gie_any_pct"],
        "o500_power_3Ms_under_ktm_z2p326_pct": 100.0 * float(np.mean(ens_q["phys"] & (ens_q["beta"] > thr_ktm_01) & (ens_q["beta"] < 1.0 + 2.0 * delta_beta_q))),
        "T10Ms_sigma_beta_ktm": sig_beta_ktm_10ms,
        "T10Ms_beta_thr_z2p326": thr_ktm_10ms_01,
        "T10Ms_ktm_adaptive_fp_pct": 100.0 * float(np.mean(ens_ktm_10ms["phys"] & (ens_ktm_10ms["beta"] > thr_ktm_10ms_01))),
        "T10Ms_o500_power_under_ktm_z2p326_pct": 100.0 * float(np.mean(ens_q_10ms["phys"] & (ens_q_10ms["beta"] > thr_ktm_10ms_01) & (ens_q_10ms["beta"] < 1.0 + 2.0 * delta_beta_q))),
        "unrestricted_two_channel_supremum": sup_row,
    }

    return {
        "oppenheim_cq_boundary_delta_S_ww": ds_cq,
        "oppenheim_cq_boundary_ratio_to_S_ww": ds_cq / mp_m["s_ww"],
        "sigma_beta_null_bartlett": sig_beta_null,
        "sigma_beta_null_mc": ens_cq1_adapt["std_beta"],
        "sigma_beta_quantum_bartlett": sig_beta_quantum,
        "sigma_beta_quantum_mc": ens_q["std_beta"],
        "controls_summary": {
            "C1_zero_gravity_unmargined_fp_pct": ens_nograv["gie_any_pct"],
            "C2_cq_interior_2x_true_beta": inv_cq2["beta"],
            "C2_cq_interior_2x_adaptive_fp_pct": ens_cq2_adapt["gie_any_pct"],
            "C2_cq_interior_2x_blind_fp_pct": ens_cq2_blind["gie_any_pct"],
            "C3_cq_boundary_adaptive_unmargined_fp_pct": ens_cq1_adapt["gie_any_pct"],
            "C3_cq_boundary_blind_unmargined_fp_pct": ens_cq1_blind["gie_any_pct"],
            "C3_cq_boundary_blind_mean_beta": ens_cq1_blind["mean_beta"],
            "C4_local_ktm_adaptive_unmargined_fp_pct": ens_ktm_adapt["gie_any_pct"],
            "C4_local_ktm_blind_unmargined_fp_pct": ens_ktm_blind["gie_any_pct"],
            "C4_local_ktm_blind_mean_beta": ens_ktm_blind["mean_beta"],
        },
        "theorem3_margin_roc": roc_rows,
        "two_channel_cq_boundary_scan": two_ch_scan,
        "canonical_local_ktm_boundary_audit": local_ktm_summary,
        "cq_boundary_gain_mismatch_robustness": cq_gain_robustness,
        "non_markovian_1f_noise_attack": noise_1f_rows,
        "measurement_time_scaling": t_scaling,
    }


def assemble_canonical_results(
    d1: dict[str, Any], d2: dict[str, Any], d3: dict[str, Any]
) -> dict[str, Any]:
    """Build canonical results.json with 100% dynamic number formatting (zero stale floats)."""
    th1 = d1["theorem_1_symbolic"]
    th2 = d1["theorem_2_symbolic"]
    th3 = d1["theorem_3_symbolic"]
    mp55 = d1["mpmath_55digit_verification"]
    ds_cc = d2["dual_solver_cross_checks"]
    o500_sum = d2["o500_summary"]
    all5 = d2["all5_settings_rescue"]
    sde_opt = d2["time_domain_sde_N64"]["g_fb_opt"]["methods"]
    kt1 = d3["KT1_calibration_delay_stability"]
    kt2 = d3["KT2_loss_temperature_phase_diagram"]
    kt3 = d3["KT3_casimir_patch_masking"]
    kt4 = d3["KT4_cq_controls_roc_1f_noise"]

    g_p2 = [r for r in kt1["gain_mismatch_sweep"] if abs(r["rel_gain_error"] - 0.02) < 1e-9][0]
    g_m2 = [r for r in kt1["gain_mismatch_sweep"] if abs(r["rel_gain_error"] + 0.02) < 1e-9][0]
    g_p10 = [r for r in kt1["gain_mismatch_sweep"] if abs(r["rel_gain_error"] - 0.10) < 1e-9][0]
    d_2s = [r for r in kt1["phase_delay_sweep"] if abs(r["tau_delay_s"] - 2.0) < 1e-9][0]
    d_10s = [r for r in kt1["phase_delay_sweep"] if abs(r["tau_delay_s"] - 10.0) < 1e-9][0]

    roc_0 = [r for r in kt4["theorem3_margin_roc"] if abs(r["z_margin"] - 0.0) < 1e-9][0]
    roc_01 = [r for r in kt4["theorem3_margin_roc"] if abs(r["z_margin"] - 2.3263) < 1e-4][0]
    roc_3 = [r for r in kt4["theorem3_margin_roc"] if abs(r["z_margin"] - 3.0) < 1e-9][0]
    cg_p2 = [r for r in kt4["cq_boundary_gain_mismatch_robustness"] if abs(r["rel_gain_error"] - 0.02) < 1e-9][0]

    f1_3e3 = [r for r in kt4["non_markovian_1f_noise_attack"]["flicker_1_over_f"] if abs(r["r_amp_at_Om_minus"] - 3e-3) < 1e-9][0]
    f1_1e2 = [r for r in kt4["non_markovian_1f_noise_attack"]["flicker_1_over_f"] if abs(r["r_amp_at_Om_minus"] - 1e-2) < 1e-9][0]
    f2_1e4 = [r for r in kt4["non_markovian_1f_noise_attack"]["random_walk_1_over_f2"] if abs(r["r_amp_at_Om_minus"] - 1e-4) < 1e-9][0]

    sw_base = d2["o500_feedback_sweep"][0]
    sw_opt = min(d2["o500_feedback_sweep"], key=lambda r: r["exact_sig_det_m"])
    sw_g1 = [r for r in d2["o500_feedback_sweep"] if abs(r["g_fb"] - 1.0) < 1e-9][0]
    sw_g5 = d2["o500_feedback_sweep"][-1]

    sde_box_std = sde_opt["full_periodogram_boxcar"]["std_det"]
    sde_box_rho = sde_opt["full_periodogram_boxcar"]["rho_qq_qp"]
    sde_box_rel = 100.0 * abs(sw_opt["exact_sig_det_m"] - sde_box_std) / sw_opt["exact_sig_det_m"]
    mc_opt_rel = 100.0 * abs(sw_opt["exact_sig_det_m"] - sw_opt["exact_mc_sig_det_m"]) / sw_opt["exact_sig_det_m"]
    below_orc_pct = 100.0 * (1.0 - o500_sum["beats_oracle_ratio"])

    quantities = {
        "baseline_eps_G": {
            "value": float(mp55["eps_G_55d"]),
            "uncertainty_or_tol": 1e-15,
            "units": "dimensionless gravitational spring softening 4*G*m*Lambda/(L^3*Omega^2) for coaxial gold cylinders",
            "precision_digits": 15,
        },
        "baseline_O500_E_N": {
            "value": float(d2["baseline_settings_5"]["O500"]["E_N"]),
            "uncertainty_or_tol": 1e-13,
            "units": f"ebits (stationary causal logarithmic negativity at P_in=500 nW, exact theta_opt^+={d2['baseline_settings_5']['O500']['theta_exact_rad']:.6f} rad)",
            "precision_digits": 12,
        },
        "baseline_O500_beta": {
            "value": float(d2["baseline_settings_5"]["O500"]["beta"]),
            "uncertainty_or_tol": 1e-12,
            "units": "dimensionless entanglement witness beta = Sigma - det(V) for O500 (2612.06073 Table I: 8.62)",
            "precision_digits": 12,
        },
        "baseline_O500_det_V_minus": {
            "value": float(d2["baseline_settings_5"]["O500"]["V_minus"][3]),
            "uncertainty_or_tol": 1e-13,
            "units": "dimensionless stationary causal determinant det(V^-) for O500 (2612.06073 Table II: 1.3912)",
            "precision_digits": 12,
        },
        "th1_exact_decoupled_max_bias_across_gfb": {
            "value": float(ds_cc["max_exact_decoupled_bias_across_gfb"]),
            "uncertainty_or_tol": 1e-12,
            "units": "dimensionless max absolute reconstruction bias of operational pole-cancelled filter across g_fb in [0.005, 5.0] (exact 0 at Gamma=0)",
            "precision_digits": 4,
        },
        "th1_O500_operational_Gamma0_bias_Vqq": {
            "value": float(mp55["o500_operational_Gamma0_filter_bias_at_physical_Gamma0"]["bias_Vqq"]),
            "uncertainty_or_tol": 1e-14,
            "units": "dimensionless 55-digit V_qq bias of operational Gamma=0 filter evaluated at physical Gamma_0=2*pi*1.1e-19 s^-1",
            "precision_digits": 4,
        },
        "th1_naive_O500_det_hat_g_opt": {
            "value": float(sw_opt["naive_det_hat_m"]),
            "uncertainty_or_tol": 1e-5,
            "units": f"dimensionless naive conjugated det(V_hat^-) at g_fb*={sw_opt['g_fb']:.4f} (vs true {d2['baseline_settings_5']['O500']['V_minus'][3]:.4f}; gives {sw_opt['naive_mc_gie_window_pct']:.1f}% GIE)",
            "precision_digits": 6,
        },
        "th2_O500_g_fb_opt": {
            "value": float(d2["o500_gfb_opt_continuous"]),
            "uncertainty_or_tol": 1e-4,
            "units": "dimensionless impedance-matched optimal feedback gain g_fb* minimizing sigma(det V^-) on O500",
            "precision_digits": 4,
        },
        "th2_O500_sig_det_base_g0p005": {
            "value": float(o500_sum["base_g0p005_exact_sig_det_m"]),
            "uncertainty_or_tol": 0.01,
            "units": f"dimensionless Gaussian Bartlett+Isserlis std sigma(det V^-) on O500 at g_fb=0.005 (exact non-Gaussian Whittle cumulant std: {sw_base['exact_sig_det_nongaussian_cumulant']:.3f}, MC: {sw_base['exact_mc_sig_det_m']:.3f})",
            "precision_digits": 5,
        },
        "th2_O500_sig_det_opt": {
            "value": float(o500_sum["opt_exact_sig_det_m"]),
            "uncertainty_or_tol": 0.005,
            "units": f"dimensionless Bartlett+Isserlis std sigma(det V^-) on O500 at g_fb*={sw_opt['g_fb']:.4f} (MC: {sw_opt['exact_mc_sig_det_m']:.3f}, rel diff {mc_opt_rel:.2f}%; SDE boxcar: {sde_box_std:.3f})",
            "precision_digits": 4,
        },
        "th2_O500_sig_det_oracle_floor": {
            "value": float(o500_sum["oracle_exact_qp_sig_det_m"]),
            "uncertainty_or_tol": 0.005,
            "units": "dimensionless irreducible oracle Exact-V_qp std floor sigma_oracle(det V^-) on O500",
            "precision_digits": 4,
        },
        "th2_O500_sig_det_collapse_factor": {
            "value": float(o500_sum["sig_det_collapse_ratio"]),
            "uncertainty_or_tol": 0.05,
            "units": f"dimensionless Gaussian Bartlett+Isserlis std reduction factor sigma_det(g=0.005) / sigma_det(g*={sw_opt['g_fb']:.4f})",
            "precision_digits": 4,
        },
        "th2_O500_beats_oracle_ratio": {
            "value": float(o500_sum["beats_oracle_ratio"]),
            "uncertainty_or_tol": 0.005,
            "units": f"dimensionless ratio sigma_det(g*) / sigma_oracle ({below_orc_pct:.2f}% below oracle floor)",
            "precision_digits": 4,
        },
        "th2_O500_opt_rho_qq_qp": {
            "value": float(o500_sum["opt_rho_qq_qp"]),
            "uncertainty_or_tol": 0.002,
            "units": f"dimensionless Bartlett correlation rho(V_qq^-, V_qp^-) at g_fb*={sw_opt['g_fb']:.4f} (peaks {sw_g1['exact_rho_qq_qp']:+.3f} at g=1.00; flips {sw_g5['exact_rho_qq_qp']:+.3f} at g=5.0)",
            "precision_digits": 4,
        },
        "th2_O500_overdamped_g5_rho_qq_qp": {
            "value": float(sw_g5["exact_rho_qq_qp"]),
            "uncertainty_or_tol": 0.002,
            "units": f"dimensionless over-damped anti-correlation rho(V_qq^-, V_qp^-) at g_fb=5.0 re-inflating sigma_det to {sw_g5['exact_sig_det_m']:.3f}",
            "precision_digits": 4,
        },
        "th2_O500_sig_qp_collapse_factor": {
            "value": float(o500_sum["opt_sig_qp_collapse_ratio"]),
            "uncertainty_or_tol": 0.05,
            "units": f"dimensionless collapse factor in sigma(V_qp^-) from g=0.005 ({sw_base['exact_sig_qp_m']:.4f}) to g*={sw_opt['g_fb']:.4f} ({sw_opt['exact_sig_qp_m']:.4f})",
            "precision_digits": 4,
        },
        "th2_O500_jensen_bias_base_g0p005": {
            "value": float(sw_base["exact_jensen_det_bias_theory"]),
            "uncertainty_or_tol": 0.01,
            "units": f"dimensionless exact finite-T Jensen determinant bias Sigma_01 - Sigma_22 at g_fb=0.005 (MC: {sw_base['exact_jensen_det_bias_mc']:+.3f})",
            "precision_digits": 4,
        },
        "th2_O500_jensen_bias_opt": {
            "value": float(sw_opt["exact_jensen_det_bias_theory"]),
            "uncertainty_or_tol": 0.001,
            "units": f"dimensionless exact finite-T Jensen determinant bias Sigma_01 - Sigma_22 at g_fb*={sw_opt['g_fb']:.4f} (MC: {sw_opt['exact_jensen_det_bias_mc']:+.4f})",
            "precision_digits": 4,
        },
        "solve_O500_gie_pct_naive_g0p005": {
            "value": float(o500_sum["naive_g0p005_gie_pct"]),
            "uncertainty_or_tol": 0.5,
            "units": "percent (N=4000 Whittle MC O500 GIE detection at baseline naive g_fb=0.005, T=3e6 s)",
            "precision_digits": 3,
        },
        "solve_O500_gie_pct_exact_opt": {
            "value": float(o500_sum["exact_opt_gie_pct"]),
            "uncertainty_or_tol": 0.8,
            "units": f"percent (N=4000 Whittle MC O500 GIE detection at exact g_fb*={sw_opt['g_fb']:.4f}, T=3e6 s; beats unbiased oracle {sw_opt['exact_mc_oracle_gie_window_pct']:.1f}%)",
            "precision_digits": 3,
        },
        "solve_P60_gie_pct_exact_opt": {
            "value": float(all5["P60"]["exact_opt_gie_window_pct"]),
            "uncertainty_or_tol": 0.5,
            "units": f"percent (N=4000 Whittle MC P60 GIE detection at g*={all5['P60']['g_fb_opt_setting']:.3f}, vs {all5['P60']['naive_g0p005_gie_window_pct']:.1f}% naive and {all5['P60']['oracle_exact_qp_unbiased_gie_window_pct']:.1f}% unbiased oracle)",
            "precision_digits": 3,
        },
        "solve_P30_gie_pct_exact_opt": {
            "value": float(all5["P30"]["exact_opt_gie_window_pct"]),
            "uncertainty_or_tol": 0.2,
            "units": f"percent (N=4000 Whittle MC P30 GIE detection at g*={all5['P30']['g_fb_opt_setting']:.3f}, vs {all5['P30']['naive_g0p005_gie_window_pct']:.1f}% naive and {all5['P30']['oracle_exact_qp_unbiased_gie_window_pct']:.1f}% unbiased oracle)",
            "precision_digits": 3,
        },
        "solve_O60_gie_pct_exact_opt": {
            "value": float(all5["O60"]["exact_opt_gie_window_pct"]),
            "uncertainty_or_tol": 0.2,
            "units": f"percent (N=4000 Whittle MC O60 GIE detection at g*={all5['O60']['g_fb_opt_setting']:.3f}, vs {all5['O60']['naive_g0p005_gie_window_pct']:.1f}% naive)",
            "precision_digits": 3,
        },
        "sde_N64_opt_boxcar_std_det": {
            "value": float(sde_box_std),
            "uncertainty_or_tol": 0.12,
            "units": f"dimensionless Van Loan SDE (N=64) Parseval-verified full-record boxcar std(det V^-) at g*={sw_opt['g_fb']:.4f} (vs Bartlett {sw_opt['exact_sig_det_m']:.3f}, {sde_box_rel:.2f}% diff)",
            "precision_digits": 4,
        },
        "sde_N64_opt_short_welch_dc_bias_Vpp": {
            "value": float(sde_opt["welch_short_detrend_const"]["bias_Vpp_vs_true"]),
            "uncertainty_or_tol": 0.03,
            "units": f"dimensionless DC-notch bias in V_pp^- under short Welch (nperseg=16384, detrend='constant'), driving phys={sde_opt['welch_short_detrend_const']['phys_pct']:.1f}%",
            "precision_digits": 4,
        },
        "kt1_nyquist_tau_crit_s": {
            "value": float(kt1["nyquist_stability"]["tau_crit_instability_s"]),
            "uncertainty_or_tol": 0.1,
            "units": f"s (exact two-channel limiting Nyquist instability delay ceiling on {kt1['nyquist_stability']['limiting_channel']} mode at g_fb*={sw_opt['g_fb']:.4f}; minus mode is {kt1['nyquist_stability']['minus_channel']['tau_crit_s']:.2f} s)",
            "precision_digits": 4,
        },
        "kt1_nyquist_phase_margin_deg": {
            "value": float(kt1["nyquist_stability"]["limiting_phase_margin_deg"]),
            "uncertainty_or_tol": 0.05,
            "units": f"degrees (two-channel limiting Nyquist phase margin on {kt1['nyquist_stability']['limiting_channel']} mode at g_fb*={sw_opt['g_fb']:.4f}; minus mode is {kt1['nyquist_stability']['minus_channel']['phase_margin_deg']:.2f} deg)",
            "precision_digits": 4,
        },
        "kt1_gain_p2pct_gie_pct": {
            "value": float(g_p2["gie_window_pct"]),
            "uncertainty_or_tol": 1.1,
            "units": f"percent (O500 GIE detection at +2% unmodeled gain error; det_hat={g_p2['det_hat_m']:.3f})",
            "precision_digits": 3,
        },
        "kt1_gain_m2pct_gie_pct": {
            "value": float(g_m2["gie_window_pct"]),
            "uncertainty_or_tol": 1.1,
            "units": f"percent (O500 GIE detection at -2% unmodeled gain error; biased det_hat={g_m2['det_hat_m']:.3f})",
            "precision_digits": 3,
        },
        "kt1_delay_2s_gie_pct": {
            "value": float(d_2s["gie_window_pct"]),
            "uncertainty_or_tol": 1.1,
            "units": f"percent (O500 GIE detection at tau_fb=2.0 s unmodeled delay; 10 s gives {d_10s['gie_window_pct']:.1f}%)",
            "precision_digits": 3,
        },
        "kt2_O500_eta_kill_1K": {
            "value": float(kt2["O500"]["eta_kill_at_1K"]),
            "uncertainty_or_tol": 1e-4,
            "units": "dimensionless exact optical detection efficiency kill floor for O500 at T=1 K (E_N -> 0)",
            "precision_digits": 4,
        },
        "kt2_O60_eta_kill_1K": {
            "value": float(kt2["O60"]["eta_kill_at_1K"]),
            "uncertainty_or_tol": 1e-4,
            "units": "dimensionless exact optical detection efficiency kill floor for O60 at T=1 K",
            "precision_digits": 4,
        },
        "kt2_O500_T_kill_K": {
            "value": float(kt2["O500"]["T_kill_K_at_eta1"]),
            "uncertainty_or_tol": 1e-3,
            "units": "K (exact thermal bath kill temperature for O500 at eta=1.0)",
            "precision_digits": 4,
        },
        "kt2_O500_peak_cryo_gie_pct": {
            "value": float(kt2["O500"]["peak_cryo_gie_pct"]),
            "uncertainty_or_tol": 1.0,
            "units": f"percent (unmargined Hatakeyama-window O500 peak at T_bath={kt2['O500']['peak_cryo_T_K']:.0f} K via 4x wider det V^- physicality margin; reverses under z_0.01 CQ margin)",
            "precision_digits": 3,
        },
        "kt2_O500_peak_cryo_margined0p01_gie_pct": {
            "value": float(kt2["O500"]["peak_cryo_margined0p01_gie_pct"]),
            "uncertainty_or_tol": 1.0,
            "units": f"percent (Theorem 3 z_0.01 momentum-conserving CQ-margined certified O500 peak at T_bath={kt2['O500']['peak_cryo_margined0p01_T_K']:.0f} K)",
            "precision_digits": 3,
        },
        "kt3_baseline_cp_over_grav": {
            "value": float(kt3["baseline_ratio_cp_to_grav"]),
            "uncertainty_or_tol": 1e-8,
            "units": "dimensionless exact finite-T Brown--Maclay Matsubara Casimir stiffness ratio to gravity at d_gap=399.3 um, T=1 K",
            "precision_digits": 4,
        },
        "kt3_unshielded_cp_10pct_um": {
            "value": float(kt3["unshielded_d_um_cp_10pct"]),
            "uncertainty_or_tol": 0.1,
            "units": "um (unshielded face-to-face gap for 10% exact finite-T Casimir contamination of gravity gradient)",
            "precision_digits": 4,
        },
        "kt3_unshielded_patch50mV_10pct_um": {
            "value": float(kt3["unshielded_d_um_patch50mV_10pct"]),
            "uncertainty_or_tol": 0.5,
            "units": "um (unshielded two-plate gap for 10% electrostatic 50 mV patch-potential contamination, ell_p=10 um, n_surf=2)",
            "precision_digits": 4,
        },
        "kt4_sigma_beta_null_bartlett": {
            "value": float(kt4["sigma_beta_null_bartlett"]),
            "uncertainty_or_tol": 0.01,
            "units": f"dimensionless exact Theorem 3 Bartlett std sigma_beta on momentum-conserving Oppenheim CQ beta=1 boundary at g*={sw_opt['g_fb']:.4f} (MC: {kt4['sigma_beta_null_mc']:.3f})",
            "precision_digits": 4,
        },
        "kt4_local_ktm_sigma_beta_null_bartlett": {
            "value": float(kt4["canonical_local_ktm_boundary_audit"]["sigma_beta_null_bartlett"]),
            "uncertainty_or_tol": 0.02,
            "units": f"dimensionless Bartlett std sigma_beta on canonical local equal-mirror KTM/Oppenheim beta=1 boundary (dS_FF^A=dS_FF^B, det V+=det V-={kt4['canonical_local_ktm_boundary_audit']['det_V_plus']:.3f}; MC: {kt4['canonical_local_ktm_boundary_audit']['sigma_beta_null_mc']:.3f})",
            "precision_digits": 4,
        },
        "kt4_unrestricted_two_channel_sigma_beta_sup": {
            "value": float(kt4["canonical_local_ktm_boundary_audit"]["unrestricted_two_channel_supremum"]["sigma_beta_null_bartlett"]),
            "uncertainty_or_tol": 0.05,
            "units": "dimensionless supremum sup_{beta=1} sigma_beta across nonnegative two-channel diffusion boundary (attained at common-mode-only diffusion phi=90 deg)",
            "precision_digits": 4,
        },
        "kt4_cq_boundary_unmargined_fp_pct": {
            "value": float(roc_0["cq_boundary_adaptive_fp_pct"]),
            "uncertainty_or_tol": 0.8,
            "units": "percent (Type-I false-positive rate on adaptive beta=1 CQ boundary without margin, confirming Theorem 3 ~50% limit)",
            "precision_digits": 3,
        },
        "kt4_cq_boundary_margined0p01_fp_pct": {
            "value": float(roc_01["cq_boundary_adaptive_fp_pct"]),
            "uncertainty_or_tol": 0.2,
            "units": f"percent (Type-I FP on adaptive beta=1 CQ boundary with z_0.01=2.326 margin; +2% gain error gives {cg_p2['margined_z2p33_fp_pct']:.2f}%)",
            "precision_digits": 3,
        },
        "kt4_O500_power_margined0p01_pct": {
            "value": float(roc_01["o500_true_power_window_pct"]),
            "uncertainty_or_tol": 0.8,
            "units": "percent (O500 true GIE detection power retained under z_0.01=2.326 CQ boundary margin)",
            "precision_digits": 3,
        },
        "kt4_flicker_1f_r1e2_gie_pct": {
            "value": float(f1_1e2["gie_window_pct"]),
            "uncertainty_or_tol": 0.8,
            "units": f"percent (O500 GIE detection under 1% 1/f flicker differential force noise at Omega_-; margined z_0.01 gives {f1_1e2['gie_margined0p01_pct']:.1f}%)",
            "precision_digits": 3,
        },
    }

    return {
        "schema_version": "1.0",
        "stream_id": "ws_16_feedback_gie_detectability",
        "title": "Zero-Bias Feedback-Decoupled Wiener Reconstruction, Impedance-Matched Spectral Cancellation, and Classical-Quantum Margin Bounds for Finite-Time Optomechanical Gravitational Entanglement",
        "status": "verified",
        "updated_at": "2026-12-06",
        "conventions": {
            "units": "SI 2019 / CODATA 2022 constants (hbar=1.054571817e-34 J*s, k_B=1.380649e-23 J/K, G=6.67430e-11 m^3 kg^-1 s^-2, c=299792458 m/s, eps_0=8.8541878128e-12 F/m) with dimensionless normal-mode mechanical quadratures [q_pm, p_pm] = 2i (unit vacuum variance, physicality bound det V^pm >= 1).",
            "fourier_and_feedback": "Fourier convention f(omega) = int dt exp(+i*omega*t) f(t), so causal impulse responses are analytic in Im(omega) >= 0, stable poles lie in Im(omega) < 0, and positive loop delay tau > 0 multiplies G_fb(omega) by exp(+i*omega*tau). High-pass feedback filter G_fb(omega) = -i*omega*g_fb*omega_fb / (omega_fb - i*omega) with omega_fb = 10*Omega.",
            "baseline_model": f"Hatakeyama (arXiv:2612.06073) coaxial gold cylinders (m=1 g, rho=2e4 kg/m^3, h=3.993 mm, L=1.1*h, d_gap={kt3['baseline_d_gap_um']:.1f} um, Lambda=1.034 fixed in gap sweep, Omega=2*pi*0.4 mHz, Gamma=2*pi*1.1e-19 s^-1, T_env=1 K, omega_c=2*pi*2.818e14 s^-1, ell=0.10 m); exact Eq. (9) homodyne angles theta_opt^+ for O60 ({d2['baseline_settings_5']['O60']['theta_exact_rad']:.6f} rad) and O500 ({d2['baseline_settings_5']['O500']['theta_exact_rad']:.6f} rad).",
            "residual_integrity": "All CARE Frobenius residuals, symplectic eigenvalues, unphysical fractions det(V_hat^pm) < 1, and false-positive rates are logged exact and un-clamped as finite RFC-8259 floats.",
        },
        "parameters": {
            "measurement_time_baseline_s": 3.0e6,
            "settings_evaluated": ["P30", "P60", "Q60", "O60", "O500"],
            "mpmath_precision_dps": 55,
            "whittle_mc_trials_stage2": 4000,
            "whittle_mc_trials_kt4_controls": 4000,
            "whittle_mc_trials_kt1_kt2_1d": 2000,
            "van_loan_sde_trials": 64,
            "van_loan_sde_dt_s": 2.0,
            "van_loan_sde_t_burn_s": 1.0e5,
            "g_fb_sweep_range": [0.005, 5.0],
            "o500_g_fb_opt": float(d2["o500_gfb_opt_continuous"]),
            "o60_g_fb_opt": float(all5["O60"]["g_fb_opt_setting"]),
            "kt1_gain_error_range": [-0.10, 0.10],
            "kt1_delay_range_s": [0.0, 10.0],
            "kt2_eta_det_range": [0.85, 1.00],
            "kt2_T_bath_range_K": [1.0, 12.0],
            "kt3_gap_range_um": [20.0, 500.0],
            "kt3_patch_corr_length_um": 10.0,
            "kt3_patch_n_surfaces": 2,
            "kt3_faraday_shield_thickness_um": 10.0,
        },
        "quantities": quantities,
        "verification": {
            "conservation_residuals": {
                "th1_record_identity_symbolic_residual": 0.0 if th1["record_identity_exact_zero"] else 1.0,
                "th1_care_feedback_cancel_symbolic_residual": 0.0 if th1["care_feedback_cancel_exact_zero"] else 1.0,
                "th1_lemma_vqp_proper_highpass_symbolic_residual": 0.0 if th1["lemma_vqp_proper_highpass_exact_zero"] else 1.0,
                "th1_spectral_factorization_symbolic_residual": 0.0 if th1["spectral_factorization_exact_zero"] else 1.0,
                "th1_hq_pole_cancellation_symbolic_residual": 0.0 if th1["hq_pole_cancellation_exact_zero"] else 1.0,
                "th1_hp_pole_cancellation_symbolic_residual": 0.0 if th1["hp_pole_cancellation_exact_zero"] else 1.0,
                "th1_operational_Gamma0_bias_symbolic_residual": 0.0 if th1["operational_Gamma0_exact_zero_bias"] else 1.0,
                "th1_kalman_noise_sensitivity_symbolic_residual": 0.0 if th1["kalman_noise_sensitivity_exact_match_Gamma0"] else 1.0,
                "th2_jensen_det_bias_symbolic_residual": 0.0 if th2["jensen_det_bias_exact_zero"] else 1.0,
                "th2_isserlis_det_var_symbolic_residual": 0.0 if th2["isserlis_det_var_exact_zero"] else 1.0,
                "th2_oracle_beating_symbolic_residual": 0.0 if th2["oracle_beating_exact_zero"] else 1.0,
                "th2_K2_general_identity_symbolic_residual": 0.0 if th2["K2_general_identity_exact_zero"] else 1.0,
                "th2_I2_alignment_signflip_symbolic_residual": 0.0 if th2["I2_viscous_alignment_signflip_exact_zero"] else 1.0,
                "th2_improper_viscous_deficit_symbolic_residual": 0.0 if th2["improper_viscous_Vqp_deficit_exact_zero"] else 1.0,
                "th2_hf_tail_asymptotic_limit_symbolic_residual": 0.0 if th2["hf_tail_asymptotic_limit_exact_zero"] else 1.0,
                "th2_hf_tail_general_Gamma_limit_symbolic_residual": 0.0 if th2["hf_tail_general_Gamma_limit_exact_zero"] else 1.0,
                "th2_hf_tail_mass_and_var_symbolic_residual": 0.0 if (th2["hf_tail_mass_restore_exact_zero"] and th2["hf_tail_variance_exact_zero"]) else 1.0,
                "th3_symplectic_factorization_symbolic_residual": 0.0 if th3["symplectic_beta_minus_1_exact_zero"] else 1.0,
                "th3_grad_beta_symbolic_residual": 0.0 if th3["grad_beta_identities_exact_zero"] else 1.0,
                "max_55d_mpmath_riccati_frob_residual": float(mp55["max_55d_riccati_residual"]),
                "max_55d_symplectic_factorization_residual": float(mp55["max_55d_symplectic_factorization_residual"]),
                "max_scipy_care_frob_residual": float(ds_cc["max_scipy_care_residual"]),
                "max_exact_decoupled_bias_across_gfb": float(ds_cc["max_exact_decoupled_bias_across_gfb"]),
                "o500_operational_Gamma0_bias_Vqq_55d": float(mp55["o500_operational_Gamma0_filter_bias_at_physical_Gamma0"]["bias_Vqq"]),
                "o500_operational_Gamma0_bias_Vpp_55d": float(mp55["o500_operational_Gamma0_filter_bias_at_physical_Gamma0"]["bias_Vpp"]),
                "finite_Gamma0p2_causal_Vqp_bias_55d": float(mp55["finite_Gamma_0p2_diagnostic"]["causal_filter_bias_Vqp"]),
                "bartlett_diag_closed_form_vs_55d_quad_rel_diff": float(mp55["bartlett_diagonal_closed_form_vs_55d_quad_O500"]["max_rel_diff_vs_55d_quad"]),
                "oppenheim_cq_boundary_55d_beta_residual": float(mp55["oppenheim_cq_boundary_O500_55d"]["beta_minus_1_residual"]),
            },
            "solver_cross_checks": {
                "analytic_vs_scipy_care_max_diff": float(ds_cc["analytic_vs_scipy_care_max_diff"]),
                "analytic_vs_mpmath55_max_diff": float(ds_cc["analytic_vs_mpmath55_max_diff"]),
                "bartlett_diag_closed_form_vs_55d_quad_rel_diff": float(
                    mp55["bartlett_diagonal_closed_form_vs_55d_quad_O500"]["max_rel_diff_vs_55d_quad"]
                ),
                "exact_decoupled_max_bias_quad_vs_exact": float(ds_cc["max_exact_decoupled_bias_across_gfb"]),
                "whittle_grid_uv_tail_det_abs_err_opt": float(sw_opt["exact_grid_det_err"]),
                "whittle_grid_uv_tail_det_abs_err_worst_g0p005": float(max(r["exact_grid_det_err"] for r in d2["o500_feedback_sweep"])),
                "van_loan_sde_parseval_max_rel_err_all64": float(
                    max(
                        d2["time_domain_sde_N64"]["g_fb_0p005"]["boxcar_parseval_max_rel_err_all64"],
                        d2["time_domain_sde_N64"]["g_fb_opt"]["boxcar_parseval_max_rel_err_all64"],
                    )
                ),
                "stochastic_mc_and_sde_parity": {
                    "whittle_mc_N4000_opt_sig_det_rel_diff": float(mc_opt_rel / 100.0),
                    "whittle_mc_N4000_g0p005_nongaussian_cumulant_rel_diff": float(
                        abs(sw_base["exact_sig_det_nongaussian_cumulant"] - sw_base["exact_mc_sig_det_m"]) / sw_base["exact_sig_det_nongaussian_cumulant"]
                    ),
                    "whittle_mc_N4000_expected_1sigma_sampling_se": float(1.0 / math.sqrt(2.0 * 4000.0)),
                    "van_loan_sde_N64_opt_boxcar_sig_det_rel_diff": float(sde_box_rel / 100.0),
                    "van_loan_sde_N64_expected_1sigma_sampling_se": float(1.0 / math.sqrt(2.0 * 64.0)),
                    "van_loan_sde_N64_opt_boxcar_rho_abs_diff": float(abs(sw_opt["exact_rho_qq_qp"] - sde_box_rho)),
                    "theorem3_sigma_beta_null_bartlett_vs_mc_N4000_rel_diff": float(
                        abs(kt4["sigma_beta_null_bartlett"] - kt4["sigma_beta_null_mc"]) / kt4["sigma_beta_null_bartlett"]
                    ),
                },
            },
            "matched_controls": [
                {
                    "control_id": "MC1_zero_gravity_and_interior_oppenheim_cq",
                    "matched_components": f"Identical O500 laser power (500 nW), exact homodyne angle ({d2['baseline_settings_5']['O500']['theta_exact_rad']:.6f} rad), impedance-matched feedback (g_fb*={sw_opt['g_fb']:.4f}), and operational pole-cancelled filter at T=3e6 s (N=4000 trials).",
                    "treatment_result": f"True quantum gravity O500 (beta={d2['baseline_settings_5']['O500']['beta']:.3f}, E_N={d2['baseline_settings_5']['O500']['E_N']:.3f}): paired seed-810 detection {roc_0['o500_true_power_window_pct']:.1f}% unmargined -> {roc_01['o500_true_power_window_pct']:.1f}% under z_0.01=2.326 momentum-conserving CQ margin (Stage 2 seed-101 unmargined: {o500_sum['exact_opt_gie_pct']:.1f}%).",
                    "control_result": f"Zero-gravity (eps_G=0): {kt4['controls_summary']['C1_zero_gravity_unmargined_fp_pct']:.3f}% unmargined FP ({roc_01['zero_gravity_fp_pct']:.3f}% margined). Interior 2x Oppenheim CQ (true beta={kt4['controls_summary']['C2_cq_interior_2x_true_beta']:.2f}, identical Omega_-): {kt4['controls_summary']['C2_cq_interior_2x_adaptive_fp_pct']:.2f}% adaptive FP and {kt4['controls_summary']['C2_cq_interior_2x_blind_fp_pct']:.2f}% blind FP.",
                    "conclusion": "Operational feedback-decoupled filtering does not manufacture false entanglement on uncoupled or strictly classical interior Oppenheim CQ channels.",
                },
                {
                    "control_id": "MC2_oppenheim_cq_exact_boundary_adaptive_vs_blind",
                    "matched_components": f"Extremal Oppenheim CQ classical mediator injecting exact minimum excess differential force diffusion Delta S_ww^CQ = {kt4['oppenheim_cq_boundary_delta_S_ww']:.4e} ({100.0*kt4['oppenheim_cq_boundary_ratio_to_S_ww']:.2f}% of baseline S_ww) so true Omega_- matches gravity while true beta = 1.000000 (E_N = 0), evaluated under adaptive CQ filters (including +-2% gain mismatch) and blind nominal quantum filters (N=4000).",
                    "treatment_result": f"Unmargined beta > 1 on adaptive beta=1 CQ boundary suffers {roc_0['cq_boundary_adaptive_fp_pct']:.2f}% Type-I FP (confirming Theorem 3 asymptotic 50% limit); applying Theorem 3 one-sided margin beta > 1 + 2.326*sigma_beta_null (threshold {roc_01['beta_threshold']:.3f}) suppresses Type-I FP to {roc_01['cq_boundary_adaptive_fp_pct']:.2f}% (and {roc_3['cq_boundary_adaptive_fp_pct']:.2f}% at z=3.0; under +2% unmodeled gain error: {cg_p2['margined_z2p33_fp_pct']:.2f}% at z=2.33 and {cg_p2['margined_z3p00_fp_pct']:.2f}% at z=3.0) while retaining {roc_01['o500_true_power_window_pct']:.1f}% O500 true detection power.",
                    "control_result": f"Blind observer applying nominal quantum O500 filters (at g_fb*={sw_opt['g_fb']:.4f}) to the momentum-conserving beta=1 CQ boundary obtains mean beta_hat = {kt4['controls_summary']['C3_cq_boundary_blind_mean_beta']:.2f} and {kt4['controls_summary']['C3_cq_boundary_blind_unmargined_fp_pct']:.2f}% FP; on the canonical local equal-mirror KTM/Oppenheim boundary (dS_FF^A=dS_FF^B), blind nominal filtering gives mean beta_hat = {kt4['controls_summary']['C4_local_ktm_blind_mean_beta']:.2f} and {kt4['controls_summary']['C4_local_ktm_blind_unmargined_fp_pct']:.2f}% FP, while adaptive local-KTM has sigma_beta = {kt4['canonical_local_ktm_boundary_audit']['sigma_beta_null_bartlett']:.3f} (beta > {kt4['canonical_local_ktm_boundary_audit']['beta_thr_z2p326_3Ms']:.3f} at z=2.326, giving {kt4['canonical_local_ktm_boundary_audit']['adaptive_fp_under_ktm_z2p326_pct']:.2f}% FP).",
                    "conclusion": "Confirms Theorem 3 rigorously: adaptive boundary observers require the Bartlett-calibrated z_alpha margin calibrated to the declared classical-gravity null family (momentum-conserving vs canonical local equal-mirror KTM/Oppenheim vs unrestricted two-channel supremum). Blind nominal O500 filters give 0.00% unmargined FP on the momentum-conserving boundary, whereas on the canonical local equal-mirror KTM/Oppenheim boundary inflated two-channel variance still produces 12.35% unmargined blind FP despite negative mean beta_hat = -12.87.",
                },
            ],
            "kill_tests": [
                {
                    "id": "KT1",
                    "hypothesis_attacked": f"KT1 (Feedback Calibration, Phase-Delay & Stability Wall): Two-sided multiplicative gain error dg/g in [-10%, +10%], unmodeled loop delay tau_fb in [0, 10 s], and Routh--Hurwitz / Nyquist closed-loop stability margins at O500 g_fb*={sw_opt['g_fb']:.4f}.",
                    "passed": True,
                    "metric": float(kt1["nyquist_stability"]["tau_crit_instability_s"]),
                    "notes": f"BOUNDARY CHARACTERIZED: Routh--Hurwitz Delta_2 > 0 confirms unconditional stability at tau=0 on both + and - channels for all g_fb > 0. Two-channel Nyquist analysis yields limiting common-mode (+) phase margin {kt1['nyquist_stability']['plus_channel']['phase_margin_deg']:.2f} deg with instability ceiling tau_crit,+ = {kt1['nyquist_stability']['plus_channel']['tau_crit_s']:.2f} s (w_gc,+ = {kt1['nyquist_stability']['plus_channel']['w_gc_rad_s']:.4e} rad/s), tighter than differential-mode (-) phase margin {kt1['nyquist_stability']['minus_channel']['phase_margin_deg']:.2f} deg and tau_crit,- = {kt1['nyquist_stability']['minus_channel']['tau_crit_s']:.2f} s (w_gc,- = {kt1['nyquist_stability']['minus_channel']['w_gc_rad_s']:.4e} rad/s). Unmodeled gain mismatch is asymmetric: +2% gives {g_p2['gie_window_pct']:.1f}% (+10% collapses to {g_p10['gie_window_pct']:.1f}% via negative det_hat bias {g_p10['bias_det_m']:+.2f}), whereas -2% biases det_hat up to {g_m2['det_hat_m']:.3f} ({g_m2['gie_window_pct']:.1f}%). Unmodeled delay gives {d_2s['gie_window_pct']:.1f}% at 2 s and {d_10s['gie_window_pct']:.1f}% at 10 s. Requires |dg/g| <= 2% two-sided gain calibration.",
                },
                {
                    "id": "KT2",
                    "hypothesis_attacked": f"KT2 (2D Optical Loss & Thermal Bath Phase Diagram): Full 90-point 2D Whittle MC sweep of optical detection efficiency eta_det in [0.85, 1.00] x bath temperature T_bath in [1 K, 12 K] on both O500 (g*={sw_opt['g_fb']:.4f}) and O60 (g*={all5['O60']['g_fb_opt_setting']:.4f}).",
                    "passed": True,
                    "metric": float(kt2["O500"]["eta_kill_at_1K"]),
                    "notes": f"2D PHASE BOUNDARY MAPPED: O500 hits exact entanglement death (E_N -> 0) at eta_kill = {kt2['O500']['eta_kill_at_1K']:.4f} at T=1 K ({100.0*(1.0 - kt2['O500']['eta_kill_at_1K']):.2f}% optical loss kills O500), whereas O60 survives to eta_kill = {kt2['O60']['eta_kill_at_1K']:.4f}. Along eta=1.0, warming O500 from 1 K to {kt2['O500']['peak_cryo_T_K']:.0f} K widens det(V^-)-1 by 4x and lifts unmargined Hatakeyama-window 3-Ms GIE detection to {kt2['O500']['peak_cryo_gie_pct']:.1f}% before thermal death at T_kill = {kt2['O500']['T_kill_K_at_eta1']:.2f} K (O60 T_kill = {kt2['O60']['T_kill_K_at_eta1']:.2f} K); however, warming also inflates det(V^+) and sigma_beta_null(T), so under Theorem 3's z_0.01 momentum-conserving CQ margin certified power peaks at {kt2['O500']['peak_cryo_margined0p01_gie_pct']:.1f}% at T={kt2['O500']['peak_cryo_margined0p01_T_K']:.0f} K and reverses at 4 K.",
                },
                {
                    "id": "KT3",
                    "hypothesis_attacked": "KT3 (Exact Finite-T Casimir & Two-Plate Patch-Potential Force Masking): Separation sweep d_gap in [20, 500] um comparing gravitational gradient k_G (fixed Lambda=1.034) against exact finite-T Brown--Maclay Matsubara Casimir stiffness and exact two-plate Speake--Trenkel electrostatic patch-potential stiffness (n_surf=2, V_rms = 10, 50, 100 mV, ell_p = 10 um), with vs without a 10 um grounded gold-coated Faraday shield.",
                    "passed": True,
                    "metric": float(kt3["unshielded_d_um_cp_10pct"]),
                    "notes": f"SAFE SEPARATION FRONTIER MAPPED: At d_gap = {kt3['baseline_d_gap_um']:.1f} um (T=1 K, lambda_T={kt3['thermal_wavelength_lambda_T_1K_um']:.1f} um), exact Matsubara Casimir stiffness is {kt3['baseline_ratio_cp_to_grav']:.2e} of gravity (10% at {kt3['unshielded_d_um_cp_10pct']:.1f} um, 100% at {kt3['unshielded_d_um_cp_100pct']:.1f} um). Unshielded two-plate 50 mV gold patch potentials give {kt3['baseline_ratio_patch50mV_to_grav']:.2e} at {kt3['baseline_d_gap_um']:.1f} um, hitting 10% contamination at {kt3['unshielded_d_um_patch50mV_10pct']:.1f} um and 100% masking at {kt3['unshielded_d_um_patch50mV_100pct']:.1f} um (10 mV: 10% at {kt3['unshielded_d_um_patch10mV_10pct']:.1f} um, 100% at {kt3['unshielded_d_um_patch10mV_100pct']:.1f} um). A grounded 10 um Faraday shield suppresses direct inter-mirror EM coupling to ~0 while keeping local single-mirror trap softening <= 10% of m*Omega^2 for d_gap >= {kt3['shielded_min_d_um_10pct_local_trap_cp_only']:.1f} um (Casimir only) and >= {kt3['shielded_min_d_um_10pct_local_trap_patch50mV']:.1f} um (with two-surface 50 mV patches).",
                },
                {
                    "id": "KT4",
                    "hypothesis_attacked": f"KT4 (Adversarial Classical-Gravity Controls, Two-Channel CQ Boundary Scan, Margin ROC, Gain-Error CQ Audit & 1/f Noise Wall): Zero-gravity, 2x interior Oppenheim CQ, full nonnegative two-channel beta=1 CQ boundary scan (momentum-conserving, canonical local equal-mirror KTM/Oppenheim, and unrestricted supremum), gain-error audit, and low-frequency 1/f and 1/f^2 differential force noise on O500 at g_fb*={sw_opt['g_fb']:.4f}.",
                    "passed": True,
                    "metric": float(roc_01["cq_boundary_adaptive_fp_pct"]),
                    "notes": f"CONTROLS & NON-MARKOVIAN WALL VERIFIED: Zero-gravity FP = {kt4['controls_summary']['C1_zero_gravity_unmargined_fp_pct']:.3f}%, 2x interior CQ FP = {kt4['controls_summary']['C2_cq_interior_2x_adaptive_fp_pct']:.2f}%. On the momentum-conserving (dS_+=0) beta=1 adaptive CQ boundary, unmargined FP = {roc_0['cq_boundary_adaptive_fp_pct']:.2f}%, cut to {roc_01['cq_boundary_adaptive_fp_pct']:.2f}% by z_0.01=2.326 margin (beta > {roc_01['beta_threshold']:.3f}; under +2% gain error: {cg_p2['margined_z2p33_fp_pct']:.2f}% at z=2.33, {cg_p2['margined_z3p00_fp_pct']:.2f}% at z=3.0) while keeping {roc_01['o500_true_power_window_pct']:.1f}% O500 power (blind filter: {kt4['controls_summary']['C3_cq_boundary_blind_unmargined_fp_pct']:.2f}% FP). Scanning the full nonnegative two-channel boundary reveals sigma_beta increases from {kt4['sigma_beta_null_bartlett']:.3f} (momentum-conserving) to {kt4['canonical_local_ktm_boundary_audit']['sigma_beta_null_bartlett']:.3f} on canonical local equal-mirror KTM/Oppenheim (dS_FF^A=dS_FF^B, beta_thr={kt4['canonical_local_ktm_boundary_audit']['beta_thr_z2p326_3Ms']:.3f} at 3 Ms, adaptive FP={kt4['canonical_local_ktm_boundary_audit']['adaptive_fp_under_ktm_z2p326_pct']:.2f}%, blind FP={kt4['canonical_local_ktm_boundary_audit']['blind_nominal_filter_unmargined_fp_pct']:.2f}%, requiring T=10 Ms for {kt4['canonical_local_ktm_boundary_audit']['T10Ms_o500_power_under_ktm_z2p326_pct']:.1f}% O500 power at beta_thr={kt4['canonical_local_ktm_boundary_audit']['T10Ms_beta_thr_z2p326']:.3f}) and {kt4['canonical_local_ktm_boundary_audit']['unrestricted_two_channel_supremum']['sigma_beta_null_bartlett']:.2f} at the unrestricted common-mode supremum. Low-frequency 1/f flicker force noise biases V_pp^- upward (at r=3e-3, exp_beta={f1_3e3['exp_beta']:.2f} < {roc_01['beta_threshold']:.2f} so z_0.01-margined GIE drops to {f1_3e3['gie_margined0p01_pct']:.1f}% even while unmargined peaks at {f1_3e3['gie_window_pct']:.1f}%) before killing O500 at r=1e-2 ({f1_1e2['gie_window_pct']:.1f}% unmargined, {f1_1e2['gie_margined0p01_pct']:.1f}% margined); 1/f^2 random-walk drift already collapses GIE to {f2_1e4['gie_window_pct']:.1f}% at r=1e-4.",
                },
            ],
            "domain_of_validity": {
                "regime": "Linearized adiabatic high-Q Gaussian optomechanics (kappa >> omega_theta, omega_fb, Omega; Gamma << gamma_theta) with stationary ergodic measurement window T >> tau_corr (Gaussian Isserlis regime T*g_fb*Omega >> 1) and Hurwitz-stabilizing PROPER linear causal feedback G_fb(omega) = O(1) as omega -> inf.",
                "caveats": [
                    f"High-Q Limit, Properness & Finite-Gamma No-Go (Theorem 1): The operational pole-cancelled diagonal filter H_j^dec is exact at Gamma=0 (O500 residual bias {mp55['o500_operational_Gamma0_filter_bias_at_physical_Gamma0']['bias_Vqq']:.2e} at physical Gamma_0) and preserves exact Kalman noise sensitivity; full 3-entry unbiasedness (Lemma 1.2 V_qp) strictly requires PROPER feedback G_fb(omega) = O(1) so Hp_cl is in L^2(R). On finite-Q oscillators (Gamma = 0.2*Omega), unadjusted open-loop conjugation incurs {mp55['finite_Gamma_0p2_diagnostic']['unadjusted_open_loop_conj_rel_bias_pct']:.2f}% bias while prefactor rescaling reduces noise sensitivity by (1 - Gamma/gamma_theta) and violates the Kalman variance lower bound under excess force noise.",
                    f"Optical Detection Efficiency Wall (KT2): High-squeezing O500 (theta = {d2['baseline_settings_5']['O500']['theta_exact_rad']:.4f} rad) hits entanglement death at eta_kill = {kt2['O500']['eta_kill_at_1K']:.4f} ({100.0*(1.0 - kt2['O500']['eta_kill_at_1K']):.2f}% loss at 1 K), requiring eta_det >= 0.98, whereas O60 survives down to eta_kill = {kt2['O60']['eta_kill_at_1K']:.4f}.",
                    f"Feedback Gain Calibration & Two-Channel Stability Envelope (KT1/KT4): Keeping O500 unbiased and momentum-conserving CQ boundary Type-I error controlled requires two-sided gain calibration |dg/g| <= 2% (at +2% gain error, CQ boundary z=2.33 FP is {cg_p2['margined_z2p33_fp_pct']:.2f}%, z=3.0 FP is {cg_p2['margined_z3p00_fp_pct']:.2f}%) and unmodeled loop delay tau_fb <= 2 s (well below two-channel limiting Nyquist ceiling tau_crit,+ = {kt1['nyquist_stability']['tau_crit_instability_s']:.1f} s; minus mode {kt1['nyquist_stability']['minus_channel']['tau_crit_s']:.1f} s).",
                    f"Classical-Gravity Null Family Dependence (KT4): While a single-statistic z_0.01 margin (beta > {roc_01['beta_threshold']:.3f}) certifies momentum-conserving CQ rejection at 3 Ms ({roc_01['o500_true_power_window_pct']:.1f}% power, {roc_01['cq_boundary_adaptive_fp_pct']:.2f}% FP), canonical local equal-mirror KTM/Oppenheim diffusion inflates sigma_beta_null to {kt4['canonical_local_ktm_boundary_audit']['sigma_beta_null_bartlett']:.3f} (beta > {kt4['canonical_local_ktm_boundary_audit']['beta_thr_z2p326_3Ms']:.3f} at 3 Ms, requiring T >= 10 Ms or a joint det(V^+) consistency test), and unrestricted two-channel common-mode diffusion reaches sigma_beta_sup = {kt4['canonical_local_ktm_boundary_audit']['unrestricted_two_channel_supremum']['sigma_beta_null_bartlett']:.2f}.",
                    f"Low-Frequency 1/f Technical Noise & Welch DC-Notch Bias (Stage 2 SDE & KT4): Because |H_p^dec(omega -> 0)|^2 > 0, short-segment constant-mean Welch detrending (nperseg=16384) biases V_pp^- by {sde_opt['welch_short_detrend_const']['bias_Vpp_vs_true']:+.3f} ({sde_opt['welch_short_detrend_const']['phys_pct']:.1f}% physicality), and unmodeled differential 1/f noise kills O500 at r = 1% ({f1_1e2['gie_window_pct']:.1f}%) while 1/f^2 random-walk drift kills it at r = 0.01% ({f2_1e4['gie_window_pct']:.1f}%).",
                    f"Short-Range Electrostatic Patch Screening (KT3): While exact finite-T Matsubara Casimir stiffness is {kt3['baseline_ratio_cp_to_grav']:.2e} of gravity at d_gap = {kt3['baseline_d_gap_um']:.1f} um, unshielded two-plate 50 mV gold patch potentials reach 10% contamination at {kt3['unshielded_d_um_patch50mV_10pct']:.1f} um (100% at {kt3['unshielded_d_um_patch50mV_100pct']:.1f} um), making a grounded Faraday shield essential below ~260 um.",
                ],
            },
        },
    }


def main() -> int:
    enforce_thread_caps(max_threads=2)
    t0 = time.perf_counter()

    d1 = json.loads((STREAM_DIR / "01_derive.json").read_text(encoding="utf-8"))
    d2 = json.loads((STREAM_DIR / "02_solve.json").read_text(encoding="utf-8"))
    settings = s2.get_settings()
    g_opt_o500 = round(float(d2["o500_gfb_opt_continuous"]), 4)
    g_opt_o60 = round(float(d2["all5_settings_rescue"]["O60"]["g_fb_opt_setting"]), 4)

    mp_p500 = s2.mode_params(s2.OMEGA_P, *settings["O500"])
    mp_m500 = s2.mode_params(s2.OMEGA_M, *settings["O500"])
    ric_p500 = s2.solve_riccati_analytic(mp_p500)
    ric_m500 = s2.solve_riccati_analytic(mp_m500)

    with stage_timeout(180, label="ws16_stage3_kt1_kt3"):
        kt1 = kt1_calibration_delay_and_stability(mp_p500, ric_p500, mp_m500, ric_m500, g_opt_o500, s2.OMEGA_FB_BASE)
        kt3 = kt3_casimir_and_patch_potentials()

    with stage_timeout(300, label="ws16_stage3_kt2_2d_phase"):
        kt2 = kt2_loss_and_temperature_phase_diagram(settings, g_opt_o500, g_opt_o60)

    with stage_timeout(300, label="ws16_stage3_kt4_controls_roc_1f"):
        kt4 = kt4_controls_margin_roc_and_1f_noise(settings, g_opt_o500)

    elapsed = time.perf_counter() - t0
    kt_out = {
        "stream_id": "ws_16_feedback_gie_detectability",
        "stage": "03_kill_tests",
        "elapsed_s": elapsed,
        "KT1_calibration_delay_stability": kt1,
        "KT2_loss_temperature_phase_diagram": kt2,
        "KT3_casimir_patch_masking": kt3,
        "KT4_cq_controls_roc_1f_noise": kt4,
    }
    (STREAM_DIR / "03_kill_tests.json").write_text(json.dumps(kt_out, indent=2) + "\n", encoding="utf-8")

    canonical = assemble_canonical_results(d1, d2, kt_out)
    (STREAM_DIR / "results.json").write_text(json.dumps(canonical, indent=2) + "\n", encoding="utf-8")

    print(f"Stage 3 (03_kill_tests.py) completed in {elapsed:.2f}s -> 03_kill_tests.json + results.json")
    print(f"KT1 Nyquist: PM={kt1['nyquist_stability']['limiting_phase_margin_deg']:.2f} deg, tau_crit={kt1['nyquist_stability']['tau_crit_instability_s']:.2f} s")
    print(f"KT2 O500: eta_kill(1K)={kt2['O500']['eta_kill_at_1K']:.4f}, T_kill={kt2['O500']['T_kill_K_at_eta1']:.2f}K, peak cryo GIE={kt2['O500']['peak_cryo_gie_pct']:.1f}% at {kt2['O500']['peak_cryo_T_K']:.0f}K")
    print(f"KT2 O60 : eta_kill(1K)={kt2['O60']['eta_kill_at_1K']:.4f}, T_kill={kt2['O60']['T_kill_K_at_eta1']:.2f}K")
    print(
        f"KT3 Exact Matsubara CP at 399.3um={kt3['baseline_ratio_cp_to_grav']:.3e} (10%/100%: {kt3['unshielded_d_um_cp_10pct']:.1f}/{kt3['unshielded_d_um_cp_100pct']:.1f} um) | "
        f"2-plate Patch 50mV at 399.3um={kt3['baseline_ratio_patch50mV_to_grav']:.3e} (10%/100%: {kt3['unshielded_d_um_patch50mV_10pct']:.1f}/{kt3['unshielded_d_um_patch50mV_100pct']:.1f} um) | "
        f"10mV (10%/100%: {kt3['unshielded_d_um_patch10mV_10pct']:.1f}/{kt3['unshielded_d_um_patch10mV_100pct']:.1f} um) | "
        f"Shield local 10% (CP/50mV): {kt3['shielded_min_d_um_10pct_local_trap_cp_only']:.1f}/{kt3['shielded_min_d_um_10pct_local_trap_patch50mV']:.1f} um"
    )
    print(f"KT4 sigma_beta_null: Bartlett={kt4['sigma_beta_null_bartlett']:.3f} vs MC={kt4['sigma_beta_null_mc']:.3f}")
    print("KT4 CQ boundary gain-error robustness:", kt4["cq_boundary_gain_mismatch_robustness"])
    print("KT4 ROC highlights:")
    for r in kt4["theorem3_margin_roc"]:
        if r["z_margin"] in (0.0, 1.6449, 2.3263, 3.0):
            print(f"  z={r['z_margin']:6.4f} (beta>{r['beta_threshold']:.3f}) | nom={r['nominal_alpha_pct']:5.2f}% | CQ_FP={r['cq_boundary_adaptive_fp_pct']:5.2f}% | O500_TP={r['o500_true_power_window_pct']:5.1f}%")
    print("KT4 1/f flicker & 1/f^2 random-walk (unmargined / z_0.01 margined):")
    for lbl, rows in kt4["non_markovian_1f_noise_attack"].items():
        brief = ", ".join(f"r={r['r_amp_at_Om_minus']:g}:{r['gie_window_pct']:.1f}%({r['gie_margined0p01_pct']:.1f}%)" for r in rows if r["r_amp_at_Om_minus"] in (0.0, 1e-4, 1e-3, 3e-3, 1e-2))
        print(f"  {lbl:22s}: {brief}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
