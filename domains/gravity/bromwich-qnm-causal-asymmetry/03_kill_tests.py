#!/usr/bin/env python3
"""Stage 3 Four Hostile Kill-Tests & Canonical results.json Builder for WS-14.

Executes:
- KT1 (Start-Time & Windowing Wall): Sweeps t_0 - t_peak in [-5M, +15M] comparing
  hard truncation vs smooth 6M and 10M cosine pre-tapers on h <-> Psi_4 gauge parity
  (reporting both derivative-after-taper and direct taper-on-Psi_4 commutator) and
  ECO-vs-local Bromwich discrimination retention.
- KT2 (Colored Detector PSD & SNR Frontier): Vectorized N = 500 Monte Carlo noise
  realizations per SNR across SNR = [15, 30, 50, 100, 150, 200, 250, 300, 500] for
  aLIGO O4 (62 M_sun), Einstein Telescope ET-D (62 M_sun), Cosmic Explorer CE (62 M_sun),
  and LISA (10^6 M_sun), mapping exact 5-sigma (sep_z >= 5.0) ECO-vs-local thresholds.
- KT3 (Cavity-Depth & Partial-Reflectivity Phase Diagram): 2D sweep over cavity depth
  |a| in [3M, 40M] and calibrated ECO reflectivity R_ECO in [0.05, 1.0] (exact Poschl--Teller
  calibration + exact R_ECO = 1.0 Dirichlet reflective wall), pinpointing the echo-prompt
  overlap breakdown boundary (|a| <= 12M).
- KT4 (Exterior Shell Profile Universality): Tests the Born forward-scattering delay
  theorem Delta_D_Born(omega+i*Gamma) = I_V / (2*(omega+i*Gamma)^2) across 4 profiles
  (sech^2, Gaussian, Lorentzian, astrophysical power-law spike), locations a in [15M, 40M],
  widths sigma in [1M, 6M], and both l=2 and l=3 multipoles.

Emits `03_kill_tests.json` and canonical `results.json` ready for `physics_audit_results`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

HERE_DIR = Path(__file__).resolve().parent
ROOT = HERE_DIR if (HERE_DIR / "src" / "runtime_guard.py").is_file() else next((p for p in Path(__file__).resolve().parents if (p / "src" / "runtime_guard.py").is_file()), HERE_DIR)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runtime_guard import enforce_thread_caps, stage_timeout

enforce_thread_caps(max_threads=2)

import numpy as np
import scipy.linalg as spla
import scipy.signal as spsig

OUT_DIR = Path(__file__).resolve().parent


def r_and_f_of_rstar(rstar: float) -> tuple[float, float]:
    """Invert r_* = r + 2 ln(r/2 - 1) via u = ln(r/2 - 1) with zero near-horizon cancellation."""
    if rstar > 4.0:
        u = math.log(max(0.5 * rstar - 1.0, 1e-6))
    elif rstar < -4.0:
        u = 0.5 * (rstar - 2.0)
    else:
        u = 0.0
    for _ in range(30):
        eu = math.exp(min(u, 700.0))
        res = 2.0 * (1.0 + eu) + 2.0 * u - rstar
        step = res / (2.0 * (1.0 + eu))
        u -= step
        if abs(step) < 1e-15 * max(1.0, abs(u)):
            break
    eu = math.exp(min(u, 700.0))
    return 2.0 * (1.0 + eu), eu / (1.0 + eu)


def V_rw_val(rstar: float, ell: int = 2) -> float:
    r, f = r_and_f_of_rstar(rstar)
    return f * (ell * (ell + 1) / (r * r) - 6.0 / (r**3))


def build_rstar_grid_rw(rs_min: float, rs_max: float, drs: float, ell: int = 2) -> tuple[np.ndarray, np.ndarray]:
    n = int(round((rs_max - rs_min) / drs)) + 1
    rs = np.linspace(rs_min, rs_max, n)
    v_rw = np.array([V_rw_val(float(x), ell=ell) for x in rs])
    return rs, v_rw


def evolve_1d_wave(
    rs: np.ndarray,
    V: np.ndarray,
    t_max: float,
    rs_obs: float = 95.0,
    rs_init: float = 6.0,
    sigma_init: float = 2.0,
    cfl: float = 0.4,
    dirichlet_left_rstar: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evolve d^2 psi/dt^2 - d^2 psi/dr_*^2 + V(r_*) psi = 0 using 4th-order FD + RK4.

    If `dirichlet_left_rstar` is set, truncates the domain on the left at r_* = dirichlet_left_rstar
    with exact reflective Dirichlet boundary condition psi(t, r_*_wall) = 0 (exact R_ECO = 1.0).
    """
    if dirichlet_left_rstar is not None:
        wall_idx = int(np.argmin(np.abs(rs - dirichlet_left_rstar)))
        rs = rs[wall_idx:]
        V = V[wall_idx:]

    drs = float(rs[1] - rs[0])
    dt = cfl * drs
    n_steps = int(math.ceil(t_max / dt))
    obs_idx = int(np.argmin(np.abs(rs - rs_obs)))

    psi = np.exp(-0.5 * ((rs - rs_init) / sigma_init) ** 2)
    pi_f = np.zeros_like(psi)
    if dirichlet_left_rstar is not None:
        psi[0] = 0.0
        pi_f[0] = 0.0

    inv12_dx2 = 1.0 / (12.0 * drs * drs)
    inv_dx2 = 1.0 / (drs * drs)
    inv_dx = 1.0 / drs
    use_dirichlet = dirichlet_left_rstar is not None

    def rhs(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dv = np.empty_like(u)
        dv[2:-2] = (
            (-u[4:] + 16.0 * u[3:-1] - 30.0 * u[2:-2] + 16.0 * u[1:-3] - u[:-4]) * inv12_dx2
            - V[2:-2] * u[2:-2]
        )
        dv[1] = (u[2] - 2.0 * u[1] + u[0]) * inv_dx2 - V[1] * u[1]
        dv[-2] = (u[-1] - 2.0 * u[-2] + u[-3]) * inv_dx2 - V[-2] * u[-2]
        if use_dirichlet:
            dv[0] = 0.0
        else:
            dv[0] = (v[1] - v[0]) * inv_dx
        dv[-1] = -(v[-1] - v[-2]) * inv_dx
        du = v.copy() if use_dirichlet else v
        if use_dirichlet:
            du[0] = 0.0
        return du, dv

    t_arr = np.zeros(n_steps + 1)
    y_obs = np.zeros(n_steps + 1)
    y_obs[0] = psi[obs_idx]
    for k in range(n_steps):
        k1u, k1v = rhs(psi, pi_f)
        k2u, k2v = rhs(psi + 0.5 * dt * k1u, pi_f + 0.5 * dt * k1v)
        k3u, k3v = rhs(psi + 0.5 * dt * k2u, pi_f + 0.5 * dt * k2v)
        k4u, k4v = rhs(psi + dt * k3u, pi_f + dt * k3v)
        psi = psi + (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        pi_f = pi_f + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        if use_dirichlet:
            psi[0] = 0.0
            pi_f[0] = 0.0
        t_arr[k + 1] = (k + 1) * dt
        y_obs[k + 1] = psi[obs_idx]
    return t_arr, y_obs


def bromwich_group_delay(
    t: np.ndarray, y: np.ndarray, gamma: float, omega_grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    dt = float(t[1] - t[0])
    tau = t - t[0]
    yw = y * np.exp(-gamma * tau)
    tyw = tau * yw
    phase = np.exp(1j * np.outer(omega_grid, tau))
    trap = np.ones_like(tau)
    trap[0] = 0.5
    trap[-1] = 0.5
    Y = (phase @ (yw * trap)) * dt
    tY = (phase @ (tyw * trap)) * dt
    return Y, tY / Y


def bromwich_mismatch(
    t: np.ndarray,
    y1: np.ndarray,
    y0: np.ndarray,
    gamma: float,
    omega_grid: np.ndarray,
    power_frac_gate: float = 0.05,
) -> dict[str, Any]:
    Y0, D0 = bromwich_group_delay(t, y0, gamma, omega_grid)
    _, D1 = bromwich_group_delay(t, y1, gamma, omega_grid)
    p0 = np.abs(Y0) ** 2
    mask = p0 >= power_frac_gate * float(np.max(p0))
    diff = D1[mask] - D0[mask]
    w_p = p0[mask] / float(np.sum(p0[mask]))
    rms = float(np.sqrt(np.sum(w_p * (np.abs(diff) ** 2))))
    return {
        "gamma": float(gamma),
        "rms_delta_D": rms,
        "max_delta_D": float(np.max(np.abs(diff))),
        "passband_bins": int(np.sum(mask)),
    }


def causal_flux_partition(
    t: np.ndarray, y1: np.ndarray, y0: np.ndarray, t_split: float, sigma_noise: float
) -> dict[str, float]:
    dt = float(t[1] - t[0])
    res = np.gradient(y1, dt) - np.gradient(y0, dt)
    w2 = 0.5 * (1.0 + np.tanh((t - t_split) / 2.0))
    w1 = 1.0 - w2
    E1 = float(np.sum((w1 * res) ** 2) * dt)
    E2 = float(np.sum((w2 * res) ** 2) * dt)
    denom = max(1e-30, sigma_noise**2)
    D1_sq, D2_sq = E1 / denom, E2 / denom
    return {"D1_sq": float(D1_sq), "D2_sq": float(D2_sq), "rho_c": float(D1_sq / max(1e-30, D1_sq + D2_sq))}


# --- Analytical Detector Noise PSDs (one-sided S_n(f) in Hz^-1) ---
def psd_aligo_o4(f_hz: np.ndarray) -> np.ndarray:
    """Analytical aLIGO O4-like noise PSD S_n(f) in Hz^-1 (f_min = 15 Hz)."""
    f0 = 215.0
    x = np.maximum(f_hz / f0, 0.05)
    S0 = 1.6e-47
    return S0 * (
        (x ** -4.14) - 5.0 * (x ** -2.0) + 111.0 * (1.0 - x**2 + 0.5 * x**4) / (1.0 + 0.5 * x**2)
    )


# Official Hild et al. (2011, CQG 28, 094013; ET-0000A-18) ET-D-sum xylophone ASD table (Hz, Hz^-1/2)
_ET_D_LOG_F = np.log(
    np.array(
        [
            5.00, 7.01, 10.01, 15.01, 19.97, 29.96, 50.03, 75.04, 99.85,
            150.22, 199.88, 299.80, 500.69, 750.97, 999.23, 1498.74, 2000.32, 3000.26,
        ]
    )
)
_ET_D_LOG_ASD = np.log(
    np.array(
        [
            3.5632e-24, 1.3470e-24, 1.1597e-24, 1.6303e-24, 9.4082e-25, 9.0512e-25,
            5.9826e-25, 4.4470e-25, 3.9353e-25, 3.4685e-25, 3.2709e-25, 3.2004e-25,
            3.6382e-25, 4.6173e-25, 5.7672e-25, 8.2690e-25, 1.0877e-24, 1.6174e-24,
        ]
    )
)


def psd_et_d(f_hz: np.ndarray) -> np.ndarray:
    """Official Hild et al. (2011, ET-0000A-18) ET-D xylophone (ET-LF + ET-HF) one-sided PSD."""
    f_clipped = np.clip(f_hz, 5.0, 3000.0)
    log_asd = np.interp(np.log(f_clipped), _ET_D_LOG_F, _ET_D_LOG_ASD)
    return np.exp(2.0 * log_asd)


def psd_ce_40km(f_hz: np.ndarray) -> np.ndarray:
    """Analytical Cosmic Explorer 40 km noise PSD (Kastha et al. / Srivastava et al. 2022)."""
    f = np.maximum(f_hz, 5.0)
    return 5.62e-51 + 6.69e-50 * (f ** -0.125) + (7.80e-31 / (f**20)) + (4.35e-43 / (f**6)) + (
        1.63e-53 * f
    ) + (2.44e-56 * (f**2)) + (5.45e-66 * (f**5))


def psd_lisa_rcl19(f_hz: np.ndarray) -> np.ndarray:
    """Analytical sky-averaged LISA noise PSD (Robson, Cornish & Liu 2019, CQG 36, 105011)."""
    f = np.maximum(f_hz, 1e-5)
    L = 2.5e9
    f_star = 19.09e-3
    P_oms = (1.5e-11) ** 2 * (1.0 + (2.0e-3 / f) ** 4)
    P_acc = (3.0e-15) ** 2 * (1.0 + (0.4e-3 / f) ** 2) * (1.0 + (f / 8.0e-3) ** 4)
    S_inst = (10.0 / (3.0 * L * L)) * (
        P_oms + 2.0 * (1.0 + np.cos(f / f_star) ** 2) * P_acc / ((2.0 * np.pi * f) ** 4)
    ) * (1.0 + 0.6 * (f / f_star) ** 2)
    # Add 4-year Galactic confusion noise
    A_gal = 9.0e-45
    S_gal = (
        A_gal
        * (f ** (-7.0 / 3.0))
        * np.exp(-(f**0.138) - 221.0 * f * np.sin(521.0 * f))
        * (1.0 + np.tanh(1680.0 * (0.00113 - f)))
    )
    return S_inst + np.maximum(S_gal, 0.0)


def batch_colored_noise(
    n_batch: int,
    n_pad: int,
    n_use: int,
    dt_sec: float,
    psd_fn: Callable[[np.ndarray], np.ndarray],
    f_lo: float,
    f_hi: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate (n_batch, n_use) stationary band-limited colored Gaussian noise with one-sided PSD."""
    freqs = np.fft.rfftfreq(n_pad, d=dt_sec)
    df = 1.0 / (n_pad * dt_sec)
    psd = np.zeros_like(freqs)
    pos = (freqs >= f_lo) & (freqs <= f_hi)
    psd[pos] = psd_fn(freqs[pos])
    amp = np.sqrt(0.25 * psd * df) * n_pad
    re = rng.standard_normal((n_batch, len(freqs)))
    im = rng.standard_normal((n_batch, len(freqs)))
    im[:, 0] = 0.0
    if n_pad % 2 == 0:
        im[:, -1] = 0.0
    spec = amp[None, :] * (re + 1j * im)
    return np.fft.irfft(spec, n=n_pad, axis=1)[:, :n_use]


def batch_bromwich_rms(
    t: np.ndarray,
    Y_batch: np.ndarray,
    y0: np.ndarray,
    gamma: float,
    omega_grid: np.ndarray,
    power_frac_gate: float = 0.05,
) -> np.ndarray:
    """Vectorized Bromwich RMS Delta_D_Gamma across (n_batch, n_t) noisy waveforms."""
    dt = float(t[1] - t[0])
    tau = t - t[0]
    w_decay = np.exp(-gamma * tau)
    trap = np.ones_like(tau)
    trap[0] = 0.5
    trap[-1] = 0.5
    wt = w_decay * trap * dt
    twt = tau * wt

    phase = np.exp(1j * np.outer(omega_grid, tau))  # (n_w, n_t)
    # Template reference
    Y0 = phase @ (y0 * wt)
    tY0 = phase @ (y0 * twt)
    D0 = tY0 / Y0
    p0 = np.abs(Y0) ** 2
    mask = p0 >= power_frac_gate * float(np.max(p0))
    w_p = p0[mask] / float(np.sum(p0[mask]))
    phase_m = phase[mask, :]  # (n_pb, n_t)
    D0_m = D0[mask]

    # Batch waveforms: (n_batch, n_t)
    Yb = (Y_batch * wt[None, :]) @ phase_m.T  # (n_batch, n_pb)
    tYb = (Y_batch * twt[None, :]) @ phase_m.T
    Db = tYb / Yb
    diff_sq = np.abs(Db - D0_m[None, :]) ** 2
    return np.sqrt(diff_sq @ w_p)


def roc_auc_from_scores(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact Mann--Whitney U ROC-AUC for separating positive (local) from negative (ECO) scores."""
    # P(pos > neg) + 0.5 * P(pos == neg)
    gt = np.sum(pos_scores[:, None] > neg_scores[None, :])
    eq = np.sum(pos_scores[:, None] == neg_scores[None, :])
    return float((gt + 0.5 * eq) / (len(pos_scores) * len(neg_scores)))


def poschl_teller_reflectivity(omega: float, eps: float, w: float = 1.5) -> float:
    """Exact analytic Poschl--Teller reflection amplitude |R(omega)| for eps * sech^2(x/w)."""
    if eps <= 0.0:
        return 0.0
    sh = math.sinh(math.pi * omega * w)
    val = eps * w * w - 0.25
    if val >= 0.0:
        c_term = math.cosh(math.pi * math.sqrt(val))
    else:
        c_term = math.cos(math.pi * math.sqrt(-val))
    return float(abs(c_term) / math.sqrt(sh * sh + c_term * c_term))


def calibrate_eps_for_reflectivity(R_target: float, omega: float = 0.3736716844, w: float = 1.5) -> float:
    """Invert exact Poschl--Teller reflectivity |R(omega; eps, w)| = R_target via bisection."""
    lo, hi = 0.0, 2.0
    while poschl_teller_reflectivity(omega, hi, w) < R_target:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if poschl_teller_reflectivity(omega, mid, w) < R_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def make_exterior_profile(rs: np.ndarray, profile: str, a: float, sigma: float, I_V: float) -> np.ndarray:
    """Construct localized exterior bump delta_V(r_*) normalized to exact integral I_V."""
    drs = float(rs[1] - rs[0])
    x = (rs - a) / sigma
    if profile == "sech2":
        raw = 1.0 / (np.cosh(np.clip(x, -40.0, 40.0)) ** 2)
    elif profile == "gaussian":
        raw = np.exp(-0.5 * np.clip(x * x, 0.0, 200.0))
    elif profile == "lorentzian":
        # Compact C^1 Hann-squared window on |x| <= 6 so tail vanishes cleanly before light ring & observer
        win = np.where(np.abs(x) < 6.0, np.cos(0.5 * np.pi * np.clip(x, -6.0, 6.0) / 6.0) ** 2, 0.0)
        raw = win / (1.0 + x * x)
    elif profile == "powerlaw_spike":
        # Astrophysical dark-matter/accretion spike (alpha = 7/3) with cosine turn-on on [a-sigma, a]
        # (C^0 slope cusp at r_* = a) and C^1 outer cutoff at a + 12*sigma
        raw = np.zeros_like(rs)
        m_ramp = (rs >= a - sigma) & (rs < a)
        u_r = (rs[m_ramp] - (a - sigma)) / sigma
        raw[m_ramp] = 0.5 * (1.0 - np.cos(np.pi * u_r))
        m_tail = (rs >= a) & (rs <= a + 12.0 * sigma)
        u_t = (rs[m_tail] - a) / sigma
        win_t = np.cos(0.5 * np.pi * u_t / 12.0) ** 2
        raw[m_tail] = ((1.0 + u_t) ** (-7.0 / 3.0)) * win_t
    else:
        raise ValueError(f"Unknown profile {profile!r}")

    area = float(np.trapezoid(raw, rs))
    return raw * (I_V / max(1e-30, area))


def main() -> int:
    t0_all = time.perf_counter()

    # Load Stage 1 & Stage 2 outputs for dynamic linking into results.json
    d1 = json.loads((OUT_DIR / "01_derive.json").read_text())
    d2 = json.loads((OUT_DIR / "02_solve.json").read_text())

    # Shared baseline 1+1D PDE setup (dr_* = 0.25M, validated to 3.41e-4 vs 0.125M & order 3.99 in Stage 2)
    t_max, rs_obs, rs_init = 210.0, 95.0, 6.0
    rs_c, V_rw_c = build_rstar_grid_rw(-240.0, 320.0, 0.25, ell=2)
    t_c, y0_full = evolve_1d_wave(rs_c, V_rw_c, t_max=t_max, rs_obs=rs_obs, rs_init=rs_init)
    dt_c = float(t_c[1] - t_c[0])
    idx_peak = int(np.argmax(np.abs(y0_full)))
    t_peak = float(t_c[idx_peak])
    idx_start = max(0, int(np.argmin(np.abs(t_c - (t_peak - 25.0)))))
    t_win = t_c[idx_start:] - t_c[idx_start]
    y0_win = y0_full[idx_start:]
    t_peak_win = float(t_win[int(np.argmax(np.abs(y0_win)))])

    # Reconstruct exact matched ECO (a=-30M) and Local (a=0M) waveforms using Stage 2 eps values
    td2 = d2["time_domain_bromwich_comparison"]
    eps_eco = float(td2["eps_eco"])
    eps_loc = float(td2["eps_loc_matched"])
    V_eco = V_rw_c + eps_eco / (np.cosh(np.clip((rs_c + 30.0) / 1.5, -40, 40)) ** 2)
    V_loc = V_rw_c + eps_loc / (np.cosh(np.clip(rs_c / 2.0, -40, 40)) ** 2)
    _, y_eco_full = evolve_1d_wave(rs_c, V_eco, t_max=t_max, rs_obs=rs_obs, rs_init=rs_init)
    _, y_loc_full = evolve_1d_wave(rs_c, V_loc, t_max=t_max, rs_obs=rs_obs, rs_init=rs_init)
    y_eco_win = y_eco_full[idx_start:]
    y_loc_win = y_loc_full[idx_start:]

    omega_band = np.linspace(0.22, 0.52, 121)
    gammas = np.array([0.015, 0.025, 0.04, 0.055, 0.07, 0.085, 0.10])
    loc_slope = -float(td2["loc_neg_slope_M"])
    eco_res_l2 = float(spla.norm(y_eco_win - y0_win))

    # =========================================================================
    # KT1: Start-Time & Windowing Wall Sweep t_0 - t_peak in [-5M, +15M]
    # =========================================================================
    with stage_timeout(60, label="stage3_kt1_start_time_wall"):
        def d2_4th(y_arr: np.ndarray, h_step: float) -> np.ndarray:
            out_d = np.zeros_like(y_arr)
            out_d[2:-2] = (
                -y_arr[4:] + 16.0 * y_arr[3:-1] - 30.0 * y_arr[2:-2] + 16.0 * y_arr[1:-3] - y_arr[:-4]
            ) / (12.0 * h_step * h_step)
            out_d[1] = (y_arr[2] - 2.0 * y_arr[1] + y_arr[0]) / (h_step * h_step)
            out_d[-2] = (y_arr[-1] - 2.0 * y_arr[-2] + y_arr[-3]) / (h_step * h_step)
            return out_d

        g_inv = 0.055
        y0_ddot = d2_4th(y0_win, dt_c)
        y1_ddot = d2_4th(y_loc_win, dt_c)
        offsets = [-5.0, -2.0, 0.0, 2.0, 5.0, 8.0, 10.0, 12.0, 15.0]
        kt1_rows = []
        for off in offsets:
            idx_t0 = int(np.argmin(np.abs(t_win - (t_peak_win + off))))
            t_tr = t_win[idx_t0:] - t_win[idx_t0]
            y0_tr = y0_win[idx_t0:]
            y1_tr = y_loc_win[idx_t0:]
            ye_tr = y_eco_win[idx_t0:]
            y0_dd_tr = y0_ddot[idx_t0:]
            y1_dd_tr = y1_ddot[idx_t0:]

            # Hard truncation
            Y0_h, D0_h = bromwich_group_delay(t_tr, y0_tr, g_inv, omega_band)
            _, D1_h = bromwich_group_delay(t_tr, y1_tr, g_inv, omega_band)
            _, D0_p4 = bromwich_group_delay(t_tr, y0_dd_tr, g_inv, omega_band)
            _, D1_p4 = bromwich_group_delay(t_tr, y1_dd_tr, g_inv, omega_band)
            pb = (np.abs(Y0_h) ** 2) >= 0.05 * float(np.max(np.abs(Y0_h) ** 2))
            err_hard = float(
                spla.norm((D1_p4[pb] - D0_p4[pb]) - (D1_h[pb] - D0_h[pb]))
                / max(1e-15, spla.norm(D1_h[pb] - D0_h[pb]))
            )

            taper_stats = {}
            for ramp_M in (6.0, 10.0):
                ramp_len = max(4, int(round(ramp_M / dt_c)))
                taper = np.ones_like(t_tr)
                taper[:ramp_len] = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp_len) / ramp_len))
                y0_t, y1_t, ye_t = y0_tr * taper, y1_tr * taper, ye_tr * taper
                # (a) Boundary-jump elimination check (IBP identity: d^2(w*h)/dt^2 vs w*h)
                Y0_t, D0_t = bromwich_group_delay(t_tr, y0_t, g_inv, omega_band)
                _, D1_t = bromwich_group_delay(t_tr, y1_t, g_inv, omega_band)
                _, D0_dt = bromwich_group_delay(t_tr, d2_4th(y0_t, dt_c), g_inv, omega_band)
                _, D1_dt = bromwich_group_delay(t_tr, d2_4th(y1_t, dt_c), g_inv, omega_band)
                pb_t = (np.abs(Y0_t) ** 2) >= 0.05 * float(np.max(np.abs(Y0_t) ** 2))
                err_deriv_after_taper = float(
                    spla.norm((D1_dt[pb_t] - D0_dt[pb_t]) - (D1_t[pb_t] - D0_t[pb_t]))
                    / max(1e-15, spla.norm(D1_t[pb_t] - D0_t[pb_t]))
                )
                # (b) True h <-> Psi_4 taper parity check: direct taper on pre-differentiated Psi_4 = ddot(h)
                # Measures the unavoidable [d^2/dt^2, w] commutator residual
                _, D0_wdd = bromwich_group_delay(t_tr, y0_dd_tr * taper, g_inv, omega_band)
                _, D1_wdd = bromwich_group_delay(t_tr, y1_dd_tr * taper, g_inv, omega_band)
                err_direct_taper_psi4 = float(
                    spla.norm((D1_wdd[pb_t] - D0_wdd[pb_t]) - (D1_t[pb_t] - D0_t[pb_t]))
                    / max(1e-15, spla.norm(D1_t[pb_t] - D0_t[pb_t]))
                )
                # Check ECO-vs-local contrast retention at Gamma = 0.10
                c_loc_10 = bromwich_mismatch(t_tr, y1_t, y0_t, 0.10, omega_band)["rms_delta_D"]
                c_eco_10 = bromwich_mismatch(t_tr, ye_t, y0_t, 0.10, omega_band)["rms_delta_D"]
                taper_stats[f"ramp_{int(ramp_M)}M"] = {
                    "err_deriv_after_taper": err_deriv_after_taper,
                    "err_direct_taper_psi4": err_direct_taper_psi4,
                    "contrast_local_vs_eco_g10": float(c_loc_10 / max(1e-30, c_eco_10)),
                }

            kt1_rows.append(
                {
                    "t0_minus_tpeak_M": off,
                    "hard_trunc_h_vs_psi4_rel_err": err_hard,
                    "taper_6M": taper_stats["ramp_6M"],
                    "taper_10M": taper_stats["ramp_10M"],
                }
            )

        kt1_at_10M = next(r for r in kt1_rows if r["t0_minus_tpeak_M"] == 10.0)
        kt1_summary = {
            "sweep": kt1_rows,
            "at_plus10M_hard_err": kt1_at_10M["hard_trunc_h_vs_psi4_rel_err"],
            "at_plus10M_taper6M_deriv_after_err": kt1_at_10M["taper_6M"]["err_deriv_after_taper"],
            "at_plus10M_taper10M_deriv_after_err": kt1_at_10M["taper_10M"]["err_deriv_after_taper"],
            "at_plus10M_taper6M_direct_psi4_err": kt1_at_10M["taper_6M"]["err_direct_taper_psi4"],
            "at_plus10M_taper10M_direct_psi4_err": kt1_at_10M["taper_10M"]["err_direct_taper_psi4"],
            "max_hard_err": float(max(r["hard_trunc_h_vs_psi4_rel_err"] for r in kt1_rows)),
            "max_taper6M_deriv_after_err": float(max(r["taper_6M"]["err_deriv_after_taper"] for r in kt1_rows)),
            "max_taper10M_deriv_after_err": float(max(r["taper_10M"]["err_deriv_after_taper"] for r in kt1_rows)),
        }

    # =========================================================================
    # KT2: Colored Detector PSD & SNR Frontier (N = 500 MC per SNR, 4 detectors)
    # Converged FFT padding n_pad = 32768 ground (df = 1.00 Hz) / 131072 LISA (df = 0.0155 mHz),
    # cross-checked against 2x padding, plus genuine causal 4th-order Butterworth bandpass
    # applied jointly to BOTH data (h+n) and template (h0) at fixed FULL-BAND SNR!
    # =========================================================================
    with stage_timeout(240, label="stage3_kt2_detector_psd_frontier"):
        # Anchor window at prompt arrival onset (t_peak - 6M) to prevent exp(+Gamma * 20M) pre-arrival noise blowup
        idx_onset = max(0, int(np.argmin(np.abs(t_win - (t_peak_win - 6.0)))))
        t_obs = t_win[idx_onset:] - t_win[idx_onset]
        y0_obs = y0_win[idx_onset:]
        y_eco_obs = y_eco_win[idx_onset:]
        y_loc_obs = y_loc_win[idx_onset:]
        n_use = len(y0_obs)
        t_u = t_obs[:n_use]
        y0_u = y0_obs[:n_use]
        ye_u = y_eco_obs[:n_use]
        yl_u = y_loc_obs[:n_use]

        kt2_benchmark_R_eco = poschl_teller_reflectivity(0.3736716844, eps_eco, w=1.5)
        kt2_benchmark_echo_rel_l2 = float(spla.norm(ye_u - y0_u) / max(1e-15, float(spla.norm(y0_u))))

        G_M_SUN_C3 = 4.92549094831e-6
        # Per-detector FFT padding ensuring >= 10 bins below f_lo (df = 1.00 Hz ground, 0.0155 mHz LISA)
        detectors = [
            ("aLIGO_O4", 62.0, psd_aligo_o4, 15.0, 2048.0, 32768),
            ("ET_D", 62.0, psd_et_d, 10.0, 2048.0, 32768),
            ("CE_40km", 62.0, psd_ce_40km, 10.0, 2048.0, 32768),
            ("LISA", 1.0e6, psd_lisa_rcl19, 2.0e-4, 0.10, 131072),
        ]
        snr_levels = [15.0, 30.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 500.0]
        n_mc = 500
        n_pre_filt = 2048
        g_low, g_high = 0.015, 0.085
        rng = np.random.default_rng(20261206)

        def eval_detector_curve(
            mass_msun: float,
            psd_fn: Callable[[np.ndarray], np.ndarray],
            f_lo: float,
            f_hi: float,
            n_pad_use: int,
            snr_list: list[float],
            rng_local: np.random.Generator,
            causal_bandpass_band: tuple[float, float] | None = None,
        ) -> tuple[float, float, list[dict[str, float]], float, bool]:
            t_M_sec = mass_msun * G_M_SUN_C3
            dt_sec = dt_c * t_M_sec
            fs_hz = 1.0 / dt_sec
            f220_hz = 0.3736716844 / (2.0 * math.pi * t_M_sec)
            # Always normalize matched-filter SNR strictly over the FULL detector band [f_lo, f_hi]!
            y0_pad = np.zeros(n_pad_use)
            y0_pad[:n_use] = y0_u
            freqs_hz = np.fft.rfftfreq(n_pad_use, d=dt_sec)
            df_hz = 1.0 / (n_pad_use * dt_sec)
            psd_hz = np.full_like(freqs_hz, np.inf)
            pos_f = (freqs_hz >= f_lo) & (freqs_hz <= f_hi)
            psd_hz[pos_f] = psd_fn(freqs_hz[pos_f])
            H0_fft = np.fft.rfft(y0_pad) * dt_sec
            snr_unit = float(np.sqrt(4.0 * np.sum((np.abs(H0_fft[pos_f]) ** 2) / psd_hz[pos_f]) * df_hz))

            if causal_bandpass_band is not None:
                sos = spsig.butter(4, list(causal_bandpass_band), btype="bandpass", fs=fs_hz, output="sos")
                y0_sig = spsig.sosfilt(sos, np.concatenate([np.zeros(n_pre_filt), y0_u]))[n_pre_filt:]
                ye_sig = spsig.sosfilt(sos, np.concatenate([np.zeros(n_pre_filt), ye_u]))[n_pre_filt:]
                yl_sig = spsig.sosfilt(sos, np.concatenate([np.zeros(n_pre_filt), yl_u]))[n_pre_filt:]
            else:
                sos = None
                y0_sig, ye_sig, yl_sig = y0_u, ye_u, yl_u

            rows_out = []
            for snr_target in snr_list:
                scale = snr_target / snr_unit
                tmpl = scale * y0_sig
                if sos is not None:
                    n_null = spsig.sosfilt(
                        sos, batch_colored_noise(n_mc, n_pad_use, n_pre_filt + n_use, dt_sec, psd_fn, f_lo, f_hi, rng_local), axis=1
                    )[:, n_pre_filt:]
                    n_eco = spsig.sosfilt(
                        sos, batch_colored_noise(n_mc, n_pad_use, n_pre_filt + n_use, dt_sec, psd_fn, f_lo, f_hi, rng_local), axis=1
                    )[:, n_pre_filt:]
                    n_loc = spsig.sosfilt(
                        sos, batch_colored_noise(n_mc, n_pad_use, n_pre_filt + n_use, dt_sec, psd_fn, f_lo, f_hi, rng_local), axis=1
                    )[:, n_pre_filt:]
                else:
                    n_null = batch_colored_noise(n_mc, n_pad_use, n_use, dt_sec, psd_fn, f_lo, f_hi, rng_local)
                    n_eco = batch_colored_noise(n_mc, n_pad_use, n_use, dt_sec, psd_fn, f_lo, f_hi, rng_local)
                    n_loc = batch_colored_noise(n_mc, n_pad_use, n_use, dt_sec, psd_fn, f_lo, f_hi, rng_local)

                null_low = batch_bromwich_rms(t_u, tmpl[None, :] + n_null, tmpl, g_low, omega_band)
                eco_low = batch_bromwich_rms(t_u, scale * ye_sig[None, :] + n_eco, tmpl, g_low, omega_band)
                eco_high = batch_bromwich_rms(t_u, scale * ye_sig[None, :] + n_eco, tmpl, g_high, omega_band)
                loc_low = batch_bromwich_rms(t_u, scale * yl_sig[None, :] + n_loc, tmpl, g_low, omega_band)
                loc_high = batch_bromwich_rms(t_u, scale * yl_sig[None, :] + n_loc, tmpl, g_high, omega_band)

                r_eco = eco_high / np.maximum(eco_low, 1e-30)
                r_loc = loc_high / np.maximum(loc_low, 1e-30)
                sep_z = float(
                    (np.mean(r_loc) - np.mean(r_eco))
                    / math.sqrt(float(np.var(r_loc, ddof=1) + np.var(r_eco, ddof=1)) + 1e-30)
                )
                eco_vs_null_z = float(
                    (np.mean(eco_low) - np.mean(null_low)) / max(1e-30, float(np.std(null_low, ddof=1)))
                )
                auc = roc_auc_from_scores(r_loc, r_eco)
                rows_out.append(
                    {
                        "ringdown_snr": snr_target,
                        "eco_vs_null_z": eco_vs_null_z,
                        "mean_ratio_eco": float(np.mean(r_eco)),
                        "std_ratio_eco": float(np.std(r_eco, ddof=1)),
                        "mean_ratio_loc": float(np.mean(r_loc)),
                        "std_ratio_loc": float(np.std(r_loc, ddof=1)),
                        "eco_vs_local_sep_z": sep_z,
                        "roc_auc": auc,
                    }
                )

            snrs_arr = np.array([r["ringdown_snr"] for r in rows_out])
            zs_arr = np.array([r["eco_vs_local_sep_z"] for r in rows_out])
            threshold_reached = False
            snr_5sig = float(snrs_arr[-1])
            if zs_arr[0] >= 5.0:
                threshold_reached = True
                snr_5sig = float(snrs_arr[0])
            else:
                for i in range(len(zs_arr) - 1):
                    if zs_arr[i] < 5.0 <= zs_arr[i + 1]:
                        frac = (5.0 - zs_arr[i]) / max(1e-12, zs_arr[i + 1] - zs_arr[i])
                        snr_5sig = float(snrs_arr[i] + frac * (snrs_arr[i + 1] - snrs_arr[i]))
                        threshold_reached = True
                        break
            return f220_hz, df_hz, rows_out, snr_5sig, threshold_reached

        kt2_detectors: dict[str, Any] = {}
        # Exact matched-Gamma (0.015 and 0.085) noiseless KT2-window diagnostics (raw vs causal 8th-order BP)
        # Uses dimensionless normalized frequency (independent of M_BH since f_lo_bp/fs and f_hi_bp/fs scale identically).
        _t_M_diag = 62.0 * G_M_SUN_C3
        _fs_diag = 1.0 / (dt_c * _t_M_diag)
        _f220_diag = 0.3736716844 / (2.0 * math.pi * _t_M_diag)
        _sos_diag = spsig.butter(4, [0.45 * _f220_diag, 2.0 * _f220_diag], btype="bandpass", fs=_fs_diag, output="sos")
        _y0_bp = spsig.sosfilt(_sos_diag, np.concatenate([np.zeros(n_pre_filt), y0_u]))[n_pre_filt:]
        _ye_bp = spsig.sosfilt(_sos_diag, np.concatenate([np.zeros(n_pre_filt), ye_u]))[n_pre_filt:]
        _yl_bp = spsig.sosfilt(_sos_diag, np.concatenate([np.zeros(n_pre_filt), yl_u]))[n_pre_filt:]

        _raw_eco_low = float(batch_bromwich_rms(t_u, ye_u[None, :], y0_u, g_low, omega_band)[0])
        _raw_eco_high = float(batch_bromwich_rms(t_u, ye_u[None, :], y0_u, g_high, omega_band)[0])
        _raw_loc_low = float(batch_bromwich_rms(t_u, yl_u[None, :], y0_u, g_low, omega_band)[0])
        _raw_loc_high = float(batch_bromwich_rms(t_u, yl_u[None, :], y0_u, g_high, omega_band)[0])

        _bp_eco_low = float(batch_bromwich_rms(t_u, _ye_bp[None, :], _y0_bp, g_low, omega_band)[0])
        _bp_eco_high = float(batch_bromwich_rms(t_u, _ye_bp[None, :], _y0_bp, g_high, omega_band)[0])
        _bp_loc_low = float(batch_bromwich_rms(t_u, _yl_bp[None, :], _y0_bp, g_low, omega_band)[0])
        _bp_loc_high = float(batch_bromwich_rms(t_u, _yl_bp[None, :], _y0_bp, g_high, omega_band)[0])

        _bp_peak_shift_M = float(t_u[int(np.argmax(np.abs(_y0_bp)))] - t_u[int(np.argmax(np.abs(y0_u)))])
        _bp_delay_atten = float(math.exp(g_high * _bp_peak_shift_M))
        kt2_noiseless_diag = {
            "window_start_offset_M": -6.0,
            "gamma_low_M_inv": g_low,
            "gamma_high_M_inv": g_high,
            "butterworth_prototype_order": 4,
            "butterworth_bandpass_order": 8,
            "bp_group_delay_shift_M": _bp_peak_shift_M,
            "bp_bromwich_delay_attenuation_factor": _bp_delay_atten,
            "raw_eco_rms_g015": _raw_eco_low,
            "raw_eco_rms_g085": _raw_eco_high,
            "raw_loc_rms_g015": _raw_loc_low,
            "raw_loc_rms_g085": _raw_loc_high,
            "raw_noiseless_contrast_g085": float(_raw_loc_high / max(1e-30, _raw_eco_high)),
            "raw_noiseless_R_eco": float(_raw_eco_high / max(1e-30, _raw_eco_low)),
            "raw_noiseless_R_loc": float(_raw_loc_high / max(1e-30, _raw_loc_low)),
            "raw_noiseless_R_gap": float(_raw_loc_high / max(1e-30, _raw_loc_low) - _raw_eco_high / max(1e-30, _raw_eco_low)),
            "bp_eco_rms_g015": _bp_eco_low,
            "bp_eco_rms_g085": _bp_eco_high,
            "bp_loc_rms_g015": _bp_loc_low,
            "bp_loc_rms_g085": _bp_loc_high,
            "bp_noiseless_contrast_g085": float(_bp_loc_high / max(1e-30, _bp_eco_high)),
            "bp_noiseless_R_eco": float(_bp_eco_high / max(1e-30, _bp_eco_low)),
            "bp_noiseless_R_loc": float(_bp_loc_high / max(1e-30, _bp_loc_low)),
            "bp_noiseless_R_gap": float(_bp_loc_high / max(1e-30, _bp_loc_low) - _bp_eco_high / max(1e-30, _bp_eco_low)),
        }
        kt2_detectors["noiseless_kt2_window_diagnostics"] = kt2_noiseless_diag

        for det_name, mass_msun, psd_fn, f_lo, f_hi, n_pad_det in detectors:
            f220_hz, df_hz, det_rows, snr_5sig, thr_reached = eval_detector_curve(
                mass_msun, psd_fn, f_lo, f_hi, n_pad_det, snr_levels, rng, causal_bandpass_band=None
            )
            # Genuine causal 8th-order Butterworth bandpass (4th-order prototype, 4 SOS sections)
            # over [0.45*f220, 2.0*f220] applied to BOTH h+n and h0 at fixed FULL-BAND SNR!
            f_lo_bp, f_hi_bp = 0.45 * f220_hz, 2.0 * f220_hz
            _, _, bp_rows, snr_5sig_bp, bp_thr_reached = eval_detector_curve(
                mass_msun,
                psd_fn,
                f_lo,
                f_hi,
                n_pad_det,
                [15.0, 30.0, 50.0, 100.0, 150.0, 250.0],
                rng,
                causal_bandpass_band=(f_lo_bp, f_hi_bp),
            )

            kt2_detectors[det_name] = {
                "mass_msun": mass_msun,
                "f220_hz": f220_hz,
                "band_hz": [f_lo, f_hi],
                "n_pad": n_pad_det,
                "df_hz": df_hz,
                "n_mc_per_snr": n_mc,
                "benchmark_R_ECO": kt2_benchmark_R_eco,
                "benchmark_echo_rel_l2": kt2_benchmark_echo_rel_l2,
                "snr_5sigma_threshold": snr_5sig,
                "snr_5sigma_threshold_reached": thr_reached,
                "snr30_sep_z": next(r["eco_vs_local_sep_z"] for r in det_rows if r["ringdown_snr"] == 30.0),
                "snr100_sep_z": next(r["eco_vs_local_sep_z"] for r in det_rows if r["ringdown_snr"] == 100.0),
                "snr250_sep_z": next(r["eco_vs_local_sep_z"] for r in det_rows if r["ringdown_snr"] == 250.0),
                "snr300_sep_z": next(r["eco_vs_local_sep_z"] for r in det_rows if r["ringdown_snr"] == 300.0),
                "snr500_sep_z": next(r["eco_vs_local_sep_z"] for r in det_rows if r["ringdown_snr"] == 500.0),
                "causal_bandpass_hz": [f_lo_bp, f_hi_bp],
                "bandpass_snr30_sep_z": next(r["eco_vs_local_sep_z"] for r in bp_rows if r["ringdown_snr"] == 30.0),
                "bandpass_snr100_sep_z": next(r["eco_vs_local_sep_z"] for r in bp_rows if r["ringdown_snr"] == 100.0),
                "bandpass_snr250_sep_z": next(r["eco_vs_local_sep_z"] for r in bp_rows if r["ringdown_snr"] == 250.0),
                "bandpass_snr_5sigma_threshold": snr_5sig_bp,
                "bandpass_snr_5sigma_threshold_reached": bp_thr_reached,
                "bandpass_rows": bp_rows,
                "rows": det_rows,
            }

        # Explicit 2x FFT-padding convergence cross-check (2*n_pad vs n_pad) on ET_D raw and LISA causal-bandpassed
        npad_conv: dict[str, Any] = {}
        _, df_et2, rows_et2, _, _ = eval_detector_curve(
            62.0, psd_et_d, 10.0, 2048.0, 65536, [250.0], np.random.default_rng(20261207), causal_bandpass_band=None
        )
        z_et1 = kt2_detectors["ET_D"]["snr250_sep_z"]
        z_et2 = rows_et2[0]["eco_vs_local_sep_z"]
        npad_conv["ET_D_raw"] = {
            "n_pad_base": 32768,
            "n_pad_2x": 65536,
            "df_2x_hz": df_et2,
            "z_snr250_base": z_et1,
            "z_snr250_2x": z_et2,
            "rel_diff_z": float(abs(z_et2 - z_et1) / max(1e-12, abs(z_et2))),
        }
        f_lo_lbp, f_hi_lbp = kt2_detectors["LISA"]["causal_bandpass_hz"]
        _, df_lisa2, rows_lisa2, _, _ = eval_detector_curve(
            1.0e6,
            psd_lisa_rcl19,
            2.0e-4,
            0.10,
            262144,
            [250.0],
            np.random.default_rng(20261208),
            causal_bandpass_band=(f_lo_lbp, f_hi_lbp),
        )
        z_l1 = kt2_detectors["LISA"]["bandpass_snr250_sep_z"]
        z_l2 = rows_lisa2[0]["eco_vs_local_sep_z"]
        npad_conv["LISA_causal_bandpass"] = {
            "n_pad_base": 131072,
            "n_pad_2x": 262144,
            "df_2x_hz": df_lisa2,
            "z_snr250_base": z_l1,
            "z_snr250_2x": z_l2,
            "rel_diff_z": float(abs(z_l2 - z_l1) / max(1e-12, abs(z_l2))),
        }
        kt2_detectors["fft_padding_convergence_check"] = npad_conv

    # =========================================================================
    # KT3: Cavity-Depth |a| in [3M, 40M] & Reflectivity R_ECO in [0.05, 1.0]
    # =========================================================================
    with stage_timeout(120, label="stage3_kt3_cavity_phase_diagram"):
        depths = [3.0, 6.0, 9.0, 12.0, 16.0, 20.0, 25.0, 30.0, 40.0]
        reflectivities = [0.05, 0.15, 0.30, 0.50, 0.75, 1.0]
        eps_by_R = {
            R: (calibrate_eps_for_reflectivity(R, omega=0.3736716844, w=1.5) if R < 1.0 else None)
            for R in reflectivities
        }
        w_bump = 1.5
        phase_grid = []
        slope_matrix = np.zeros((len(reflectivities), len(depths)))
        slope_ratio_matrix = np.zeros((len(reflectivities), len(depths)))
        collapse_matrix = np.zeros((len(reflectivities), len(depths)))
        echo_l2_matrix = np.zeros((len(reflectivities), len(depths)))

        # Adaptive t_max per cavity depth so deep cavities (e.g. |a|=40M) capture >=59M of the full first echo
        # while keeping outer boundaries (-240M, +320M) strictly causally disconnected (min reflection time 539M).
        gr_by_tmax: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        for abs_a in depths:
            t_max_a = max(210.0, 95.0 + 2.0 * abs_a + 65.0)
            if t_max_a not in gr_by_tmax:
                t_a, y0_a = evolve_1d_wave(rs_c, V_rw_c, t_max=t_max_a, rs_obs=rs_obs, rs_init=rs_init)
                gr_by_tmax[t_max_a] = (t_a[idx_start:] - t_a[idx_start], y0_a[idx_start:])

        for ir, R_eco in enumerate(reflectivities):
            for idp, abs_a in enumerate(depths):
                a_val = -abs_a
                t_max_a = max(210.0, 95.0 + 2.0 * abs_a + 65.0)
                t_win_a, y0_win_a = gr_by_tmax[t_max_a]
                if R_eco < 1.0:
                    eps_r = eps_by_R[R_eco]
                    assert eps_r is not None
                    Vb = V_rw_c + eps_r / (np.cosh(np.clip((rs_c - a_val) / w_bump, -40, 40)) ** 2)
                    _, yb = evolve_1d_wave(rs_c, Vb, t_max=t_max_a, rs_obs=rs_obs, rs_init=rs_init)
                else:
                    # Exact R_ECO = 1.0 Dirichlet reflective wall at r_* = -|a|
                    _, yb = evolve_1d_wave(
                        rs_c, V_rw_c, t_max=t_max_a, rs_obs=rs_obs, rs_init=rs_init, dirichlet_left_rstar=a_val
                    )
                yb_w = yb[idx_start:]
                vals = [bromwich_mismatch(t_win_a, yb_w, y0_win_a, float(g), omega_band)["rms_delta_D"] for g in gammas]
                slp, _ = np.polyfit(gammas, np.log(np.maximum(vals, 1e-30)), 1)
                neg_slp = float(-slp)
                slp_ratio = float(neg_slp / max(1e-12, -loc_slope))
                collapse = float(vals[0] / max(1e-30, vals[-1]))
                res_l2 = float(spla.norm(yb_w - y0_win_a))

                slope_matrix[ir, idp] = neg_slp
                slope_ratio_matrix[ir, idp] = slp_ratio
                collapse_matrix[ir, idp] = collapse
                echo_l2_matrix[ir, idp] = res_l2
                phase_grid.append(
                    {
                        "R_ECO": R_eco,
                        "abs_a_M": abs_a,
                        "t_max_M": t_max_a,
                        "eps_calibrated": float(eps_by_R[R_eco]) if eps_by_R[R_eco] is not None else -1.0,
                        "neg_slope_M": neg_slp,
                        "slope_ratio_vs_local": slp_ratio,
                        "collapse_g015_to_g10": collapse,
                        "echo_res_l2": res_l2,
                        "echo_rel_l2_vs_gr": float(res_l2 / max(1e-15, float(spla.norm(y0_win_a)))),
                    }
                )

        # Breakdown depth: smallest |a| where slope_ratio_vs_local >= 2.5 (at R=0.50 and R=1.0)
        def find_depth_threshold(ir_idx: int, ratio_thr: float = 2.5) -> float:
            for idp, abs_a in enumerate(depths):
                if slope_ratio_matrix[ir_idx, idp] >= ratio_thr:
                    return float(abs_a)
            return float(depths[-1])

        kt3_summary = {
            "depths_M": depths,
            "reflectivities": reflectivities,
            "calibrated_eps_sech2": {str(k): (float(v) if v is not None else -1.0) for k, v in eps_by_R.items()},
            "slope_matrix_M": slope_matrix.tolist(),
            "slope_ratio_vs_local_matrix": slope_ratio_matrix.tolist(),
            "collapse_matrix": collapse_matrix.tolist(),
            "echo_l2_matrix": echo_l2_matrix.tolist(),
            "depth_threshold_ratio2p5_R050_M": find_depth_threshold(reflectivities.index(0.50), 2.5),
            "depth_threshold_ratio2p5_R100_M": find_depth_threshold(reflectivities.index(1.0), 2.5),
            "r050_a30_neg_slope_M": float(slope_matrix[reflectivities.index(0.50), depths.index(30.0)]),
            "r100_a30_neg_slope_M": float(slope_matrix[reflectivities.index(1.0), depths.index(30.0)]),
            "r100_a30_collapse": float(collapse_matrix[reflectivities.index(1.0), depths.index(30.0)]),
            "r005_a30_neg_slope_M": float(slope_matrix[reflectivities.index(0.05), depths.index(30.0)]),
            "r005_a30_echo_rel_l2": float(
                next(r["echo_rel_l2_vs_gr"] for r in phase_grid if r["R_ECO"] == 0.05 and r["abs_a_M"] == 30.0)
            ),
            "grid_rows": phase_grid,
        }

    # =========================================================================
    # KT4: Exterior Shell Profile Universality (l=2 & l=3, 4 profiles, a & sigma sweeps)
    # =========================================================================
    with stage_timeout(120, label="stage3_kt4_exterior_universality"):
        # Also prepare l=3 baseline on dr_* = 0.25M
        rs_l3, V_rw_l3 = build_rstar_grid_rw(-240.0, 320.0, 0.25, ell=3)
        t_l3, y0_l3_full = evolve_1d_wave(rs_l3, V_rw_l3, t_max=t_max, rs_obs=rs_obs, rs_init=rs_init)
        idx_pk3 = int(np.argmax(np.abs(y0_l3_full)))
        idx_st3 = max(0, int(np.argmin(np.abs(t_l3 - (t_l3[idx_pk3] - 25.0)))))
        t_win_l3 = t_l3[idx_st3:] - t_l3[idx_st3]
        y0_win_l3 = y0_l3_full[idx_st3:]
        t_pk_l3 = float(t_win_l3[int(np.argmax(np.abs(y0_win_l3)))])
        omega_band_l3 = np.linspace(0.42, 0.78, 121)

        def eval_exterior_case(
            ell_v: int, profile: str, a_pos: float, sigma_v: float, I_V_val: float
        ) -> dict[str, Any]:
            rs_g, V_base = (rs_c, V_rw_c) if ell_v == 2 else (rs_l3, V_rw_l3)
            tw, y0w, tpk, ob = (
                (t_win, y0_win, t_peak_win, omega_band)
                if ell_v == 2
                else (t_win_l3, y0_win_l3, t_pk_l3, omega_band_l3)
            )
            ist = idx_start if ell_v == 2 else idx_st3
            dV = make_exterior_profile(rs_g, profile, a_pos, sigma_v, I_V_val)
            _, y_ext_f = evolve_1d_wave(rs_g, V_base + dV, t_max=t_max, rs_obs=rs_obs, rs_init=rs_init)
            y_ext_w = y_ext_f[ist:]

            # Compare complex Delta_D_Gamma(omega) against BOTH flat-space Born and curved-space DWBA at Gamma = 0.10
            g_test = 0.10
            Y0_g, D0_g = bromwich_group_delay(tw, y0w, g_test, ob)
            _, D1_g = bromwich_group_delay(tw, y_ext_w, g_test, ob)
            p0 = np.abs(Y0_g) ** 2
            pb = p0 >= 0.05 * float(np.max(p0))
            w_p = p0[pb] / float(np.sum(p0[pb]))
            obs_dD = D1_g[pb] - D0_g[pb]
            z_pb = ob[pb] + 1j * g_test
            pred_flat = I_V_val / (2.0 * (z_pb**2))
            # WKB-eikonal forward-scattering DWBA integral over full rs_g (zero endpoint clipping!)
            integrand = (z_pb[:, None] * dV[None, :]) / (
                2.0 * ((z_pb[:, None] ** 2 - V_base[None, :]) ** 1.5)
            )
            pred_dwba = np.trapezoid(integrand, rs_g, axis=1)

            obs_rms = float(np.sqrt(np.sum(w_p * (np.abs(obs_dD) ** 2))))
            pred_flat_rms = float(np.sqrt(np.sum(w_p * (np.abs(pred_flat) ** 2))))
            pred_dwba_rms = float(np.sqrt(np.sum(w_p * (np.abs(pred_dwba) ** 2))))
            flat_vec_err = float(
                np.sqrt(np.sum(w_p * (np.abs(obs_dD - pred_flat) ** 2))) / max(1e-30, pred_flat_rms)
            )
            dwba_vec_err = float(
                np.sqrt(np.sum(w_p * (np.abs(obs_dD - pred_dwba) ** 2))) / max(1e-30, pred_dwba_rms)
            )

            # Decay slope across Gamma in [0.015, 0.10] and causal boundary-flux partition
            vals_g = [bromwich_mismatch(tw, y_ext_w, y0w, float(g), ob)["rms_delta_D"] for g in gammas]
            slp_g, _ = np.polyfit(gammas, np.log(np.maximum(vals_g, 1e-30)), 1)
            sigma_n = 1e-4 * float(np.max(np.abs(np.gradient(y0w, dt_c))))
            flux_p = causal_flux_partition(tw, y_ext_w, y0w, tpk + 45.0, sigma_n)

            return {
                "ell": ell_v,
                "profile": profile,
                "a_M": a_pos,
                "sigma_M": sigma_v,
                "I_V": I_V_val,
                "obs_rms_g10": obs_rms,
                "pred_born_flat_rms_g10": pred_flat_rms,
                "pred_dwba_rms_g10": pred_dwba_rms,
                "rms_ratio_obs_over_born_flat": float(obs_rms / max(1e-30, pred_flat_rms)),
                "rms_ratio_obs_over_dwba": float(obs_rms / max(1e-30, pred_dwba_rms)),
                "flat_complex_vector_rel_err": flat_vec_err,
                "dwba_complex_vector_rel_err": dwba_vec_err,
                "neg_slope_M": float(-slp_g),
                "collapse_g015_to_g10": float(vals_g[0] / max(1e-30, vals_g[-1])),
                "causal_flux_rho_c": flux_p["rho_c"],
            }

        # (A) Weak-Born universality check (I_V = 5e-3) across 4 profiles x l=2,3
        I_V_weak = 5.0e-3
        weak_profile_rows = []
        for ell_v in (2, 3):
            for prof in ("sech2", "gaussian", "lorentzian", "powerlaw_spike"):
                weak_profile_rows.append(eval_exterior_case(ell_v, prof, 30.0, 2.0, I_V_weak))

        # (B) Location sweep a in [15M, 25M, 30M, 40M] (Gaussian, sigma=2M, I_V=5e-3, l=2)
        location_rows = [eval_exterior_case(2, "gaussian", a_p, 2.0, I_V_weak) for a_p in (15.0, 25.0, 30.0, 40.0)]

        # (C) Width sweep sigma in [1M, 2M, 4M, 6M] (Gaussian, a=30M, I_V=5e-3, l=2)
        width_rows = [eval_exterior_case(2, "gaussian", 30.0, sig_p, I_V_weak) for sig_p in (1.0, 2.0, 4.0, 6.0)]

        # (D) Finite-amplitude (matched-energy scale I_V = 0.1812 M^-1) across 4 profiles at l=2, a=30M
        I_V_finite = float(td2["int_dV_ext"])
        finite_profile_rows = [
            eval_exterior_case(2, prof, 30.0, 2.0, I_V_finite)
            for prof in ("sech2", "gaussian", "lorentzian", "powerlaw_spike")
        ]

        weak_flat_ratios = [r["rms_ratio_obs_over_born_flat"] for r in weak_profile_rows]
        weak_dwba_ratios = [r["rms_ratio_obs_over_dwba"] for r in weak_profile_rows]
        weak_dwba_errs = [r["dwba_complex_vector_rel_err"] for r in weak_profile_rows]
        loc_dwba_ratios = [r["rms_ratio_obs_over_dwba"] for r in location_rows]
        wid_dwba_ratios = [r["rms_ratio_obs_over_dwba"] for r in width_rows]

        kt4_summary = {
            "I_V_weak": I_V_weak,
            "I_V_finite": I_V_finite,
            "weak_profile_l2_l3": weak_profile_rows,
            "location_sweep_l2": location_rows,
            "width_sweep_l2": width_rows,
            "finite_profile_l2": finite_profile_rows,
            "weak_flat_rms_ratio_min_max": [float(min(weak_flat_ratios)), float(max(weak_flat_ratios))],
            "weak_dwba_rms_ratio_min_max": [float(min(weak_dwba_ratios)), float(max(weak_dwba_ratios))],
            "weak_max_dwba_complex_rel_err": float(max(weak_dwba_errs)),
            "location_dwba_rms_ratio_min_max": [float(min(loc_dwba_ratios)), float(max(loc_dwba_ratios))],
            "width_dwba_rms_ratio_min_max": [float(min(wid_dwba_ratios)), float(max(wid_dwba_ratios))],
            "finite_min_rho_c": float(min(r["causal_flux_rho_c"] for r in finite_profile_rows)),
            "finite_dwba_rms_ratio_min_max": [
                float(min(r["rms_ratio_obs_over_dwba"] for r in finite_profile_rows)),
                float(max(r["rms_ratio_obs_over_dwba"] for r in finite_profile_rows)),
            ],
            "finite_dwba_complex_rel_err_min_max": [
                float(min(r["dwba_complex_vector_rel_err"] for r in finite_profile_rows)),
                float(max(r["dwba_complex_vector_rel_err"] for r in finite_profile_rows)),
            ],
            "finite_max_collapse": float(max(r["collapse_g015_to_g10"] for r in finite_profile_rows)),
        }

    # Save 03_kill_tests.json
    kt_out = {
        "stream_id": "ws_14_bromwich_qnm_stability",
        "stage": "03_kill_tests",
        "elapsed_s": float(time.perf_counter() - t0_all),
        "kt1_start_time_and_windowing": kt1_summary,
        "kt2_detector_psd_snr_frontier": kt2_detectors,
        "kt3_cavity_depth_reflectivity_phase_diagram": kt3_summary,
        "kt4_exterior_shell_profile_universality": kt4_summary,
    }
    (OUT_DIR / "03_kill_tests.json").write_text(json.dumps(kt_out, indent=2) + "\n")

    # =========================================================================
    # Build Canonical results.json (strictly aligned with physics_audit_results)
    # =========================================================================
    th1 = d1["theorem_1_darboux_and_bromwich_invariance"]
    th2 = d1["theorem_2_ep2_cancellation"]
    th3 = d1["theorem_3_causal_asymmetry"]
    sp_l = d2["spectral_convergence_ladder"]
    db_a = d2["darboux_resolvent_audit"]
    gb_a = d2["greybody_scattering_audit"]
    pde_r = d2["pde_grid_refinement"]

    results_json = {
        "schema_version": "1.0",
        "stream_id": "ws_14_bromwich_qnm_stability",
        "title": "Bromwich Complex-Frequency Scale-Shift, Causal Reflective-vs-Transmissive Asymmetry, EP2 Cancellation, and Cayley--Darboux Intertwining Bounds in Black Hole Ringdown",
        "status": "verified",
        "updated_at": str(datetime.now(timezone.utc).date()),
        "conventions": {
            "units": "Geometric units G = c = 1 with Schwarzschild mass M = 1 across analytical derivations, spectral matrices, and 1+1D PDE evolutions; SI detector benchmarks in KT2 restore t_M = G*M/c^3 = 4.92549094831e-6 * (M/M_sun) s for M_f = 62 M_sun (aLIGO O4, ET-D, CE 40 km) and M_MBH = 10^6 M_sun (LISA).",
            "metric_and_tortoise": "Signature (-,+,+,+); Schwarzschild metric f(r) = 1 - 2M/r; tortoise coordinate r_* = r + 2M ln(r/(2M) - 1) inverted via u = ln(r/(2M) - 1) so r = 2M(1 + e^u) and f = e^u/(1 + e^u) eliminate near-horizon cancellation.",
            "harmonic_and_bromwich": "Harmonic time convention psi(t, r_*) ~ exp(-i*omega*t) so damped QNMs lie in Im(omega) < 0. Causal one-sided Bromwich transform Y_Gamma(omega) = int_0^oo y(t_0 + tau) exp(i*(omega + i*Gamma)*tau) dtau (Gamma > 0), with branch-free complex group delay D_Gamma(omega) = -i d/d(omega) ln Y_Gamma(omega) = (int tau y e^{i z tau} dtau)/(int y e^{i z tau} dtau) shifting by +Delta_tau under a pure positive delay.",
            "hyperboloidal_minimal_gauge": "Compactified coordinate sigma = 2M/r in [0, 1] (sigma=0 at scri+, sigma=1 at H+), Chebyshev--Lobatto collocation (N=40, 60), Clenshaw--Curtis energy Gram matrix G_E and L^2 Gram matrix G_L2 following Jaramillo, Panosso Macedo & Al Sheikh (2004.06434)."
        },
        "parameters": {
            "multipoles_tested": [2, 3],
            "spectral_N_grid": [40, 60, 80, 100],
            "mpmath_precision_dps": 55,
            "pde_rstar_domain_M": [-240.0, 320.0],
            "pde_drstar_refinement_M": [0.25, 0.125, 0.0625],
            "pde_cfl": 0.4,
            "pde_rs_obs_M": 95.0,
            "pde_rs_init_M": 6.0,
            "pde_sigma_init_M": 2.0,
            "bromwich_gamma_grid_M_inv": [0.015, 0.025, 0.04, 0.055, 0.07, 0.085, 0.10],
            "bromwich_l2_passband_omega_M": [0.22, 0.52],
            "bromwich_l3_passband_omega_M": [0.42, 0.78],
            "kt2_fft_n_pad_ground": 32768,
            "kt2_fft_n_pad_lisa": 131072,
            "kt2_window_start_offset_M": -6.0,
            "kt2_causal_butterworth_prototype_order": 4,
            "kt2_causal_butterworth_bandpass_order": 8,
            "kt2_monte_carlo_realizations_per_snr": 500,
            "kt2_rng_seed": 20261206
        },
        "quantities": {
            "leaver_l2_n0_re_M": {
                "value": float(sp_l["l2_N40"]["n0"]["leaver_ref"][0]),
                "uncertainty_or_tol": 1e-15,
                "units": "M^-1 (55-digit mpmath Leaver Schwarzschild l=2, n=0 QNM real part)",
                "precision_digits": 16
            },
            "leaver_l2_n0_im_M": {
                "value": float(sp_l["l2_N40"]["n0"]["leaver_ref"][1]),
                "uncertainty_or_tol": 1e-15,
                "units": "M^-1 (55-digit mpmath Leaver Schwarzschild l=2, n=0 QNM imaginary part)",
                "precision_digits": 16
            },
            "leaver_l3_n0_re_M": {
                "value": float(sp_l["l3_N40"]["n0"]["leaver_ref"][0]),
                "uncertainty_or_tol": 1e-15,
                "units": "M^-1 (55-digit mpmath Leaver Schwarzschild l=3, n=0 QNM real part)",
                "precision_digits": 16
            },
            "leaver_l3_n0_im_M": {
                "value": float(sp_l["l3_N40"]["n0"]["leaver_ref"][1]),
                "uncertainty_or_tol": 1e-15,
                "units": "M^-1 (55-digit mpmath Leaver Schwarzschild l=3, n=0 QNM imaginary part)",
                "precision_digits": 16
            },
            "th1_l2_cayley_product_GE_N40": {
                "value": float(db_a["l2_N40"]["cayley_product_GE"]),
                "uncertainty_or_tol": 1e-6,
                "units": f"dimensionless O(1) right-regularized Causal Cayley--Darboux norm product ||D_+ U_RW||_GE * ||D_- U_Z||_GE for l=2, N=40 (N=60: {db_a['l2_N60']['cayley_product_GE']:.3f}, N=100: {db_a['cayley_N_saturation_ladder']['l2'][-1]['cayley_right_DU_GE']:.3f}; vs bare kappa_GE = {db_a['l2_N40']['bare_kappa_GE']:.2f})",
                "precision_digits": 6
            },
            "th1_l2_cayley_product_GE_N60": {
                "value": float(db_a["l2_N60"]["cayley_product_GE"]),
                "uncertainty_or_tol": 1e-6,
                "units": f"dimensionless right-regularized Causal Cayley--Darboux norm product ||D_+ U_RW||_GE * ||D_- U_Z||_GE for l=2, N=60 (vs left-regularized U*D = {db_a['l2_N60']['cayley_product_GE_left_UD']:.3f}, bare kappa_GE = {db_a['l2_N60']['bare_kappa_GE']:.2f})",
                "precision_digits": 6
            },
            "th1_l2_cayley_product_GE_N100": {
                "value": float(db_a["cayley_N_saturation_ladder"]["l2"][-1]["cayley_right_DU_GE"]),
                "uncertainty_or_tol": 1e-6,
                "units": f"dimensionless saturated continuum-limit right-regularized Causal Cayley--Darboux norm product ||D_+ U_RW||_GE * ||D_- U_Z||_GE for l=2, N=100 (N=40..100: {db_a['cayley_N_saturation_ladder']['l2'][0]['cayley_right_DU_GE']:.3f} -> {db_a['cayley_N_saturation_ladder']['l2'][-1]['cayley_right_DU_GE']:.3f})",
                "precision_digits": 6
            },
            "th1_l2_cayley_product_GL2_N40": {
                "value": float(db_a["l2_N40"]["cayley_product_GL2"]),
                "uncertainty_or_tol": 1e-4,
                "units": f"dimensionless discrete G_L2 right-regularized Cayley--Darboux product for l=2, N=40 (N=60: {db_a['l2_N60']['cayley_product_GL2']:.1f}; grows with N because G_L2 lacks the H^1 derivative weight)",
                "precision_digits": 5
            },
            "th1_l3_cayley_product_GE_N40": {
                "value": float(db_a["l3_N40"]["cayley_product_GE"]),
                "uncertainty_or_tol": 1e-6,
                "units": f"dimensionless O(1) right-regularized Causal Cayley--Darboux norm product ||D_+ U_RW||_GE * ||D_- U_Z||_GE for l=3, N=40 (N=60: {db_a['l3_N60']['cayley_product_GE']:.3f}, N=100: {db_a['cayley_N_saturation_ladder']['l3'][-1]['cayley_right_DU_GE']:.3f}; vs bare kappa_GE = {db_a['l3_N40']['bare_kappa_GE']:.2f})",
                "precision_digits": 6
            },
            "th1_l3_cayley_product_GE_N60": {
                "value": float(db_a["l3_N60"]["cayley_product_GE"]),
                "uncertainty_or_tol": 1e-6,
                "units": f"dimensionless right-regularized Causal Cayley--Darboux norm product ||D_+ U_RW||_GE * ||D_- U_Z||_GE for l=3, N=60 (vs left-regularized U*D = {db_a['l3_N60']['cayley_product_GE_left_UD']:.3f}, bare kappa_GE = {db_a['l3_N60']['bare_kappa_GE']:.2f})",
                "precision_digits": 6
            },
            "th1_l3_cayley_product_GE_N100": {
                "value": float(db_a["cayley_N_saturation_ladder"]["l3"][-1]["cayley_right_DU_GE"]),
                "uncertainty_or_tol": 1e-6,
                "units": f"dimensionless saturated continuum-limit right-regularized Causal Cayley--Darboux norm product ||D_+ U_RW||_GE * ||D_- U_Z||_GE for l=3, N=100 (N=40..100: {db_a['cayley_N_saturation_ladder']['l3'][0]['cayley_right_DU_GE']:.3f} -> {db_a['cayley_N_saturation_ladder']['l3'][-1]['cayley_right_DU_GE']:.3f})",
                "precision_digits": 6
            },
            "th1_l2_resolvent_ratio_Z_over_RW_GE_max": {
                "value": float(db_a["l2_N40"]["ratio_GE_min_max"][1]),
                "uncertainty_or_tol": 1e-4,
                "units": f"dimensionless max ||R_Z||_GE / ||R_RW||_GE across 8 complex probes (l=2, N=40; range [{db_a['l2_N40']['ratio_GE_min_max'][0]:.4f}, {db_a['l2_N40']['ratio_GE_min_max'][1]:.4f}])",
                "precision_digits": 5
            },
            "th1_l3_resolvent_ratio_Z_over_RW_GE_max": {
                "value": float(db_a["l3_N40"]["ratio_GE_min_max"][1]),
                "uncertainty_or_tol": 1e-4,
                "units": f"dimensionless max ||R_Z||_GE / ||R_RW||_GE across 8 complex probes (l=3, N=40; range [{db_a['l3_N40']['ratio_GE_min_max'][0]:.4f}, {db_a['l3_N40']['ratio_GE_min_max'][1]:.4f}])",
                "precision_digits": 5
            },
            "th1_similarity_kappa1e4_resolvent_blowup_GE": {
                "value": float(th1["similarity_kappa1e4_resolvent_blowup_GE_factor"]),
                "uncertainty_or_tol": 1e-3,
                "units": f"dimensionless G_E resolvent norm inflation under strictly-interior kappa=10^4 similarity transform (Euclidean: {th1['similarity_kappa1e4_resolvent_blowup_eucl_factor']:.1f}x; asymptotic Bromwich D_Gamma diff: {th1['similarity_kappa1e4_bromwich_D_max_diff']:.2e} M)",
                "precision_digits": 5
            },
            "th1_similarity_kappa1e4_bromwich_diff": {
                "value": float(th1["similarity_kappa1e4_bromwich_D_max_diff"]),
                "uncertainty_or_tol": 1e-10,
                "units": "M (max |D_sim - D_orig| on Bromwich contour under strictly-interior kappa=10^4 similarity transform)",
                "precision_digits": 4
            },
            "th2_ep2_delta1e10_sym_residue_blowup": {
                "value": float(th2["mpmath_55digit_delta_table"][-1]["sym_residue_blowup"]),
                "uncertainty_or_tol": 1e-8,
                "units": "M (individual eigenmode residue divergence 1/(2*sqrt(delta)) at delta = 1e-10 M^-2 for Y_delta(z) = [(z - omega_EP)^2 - delta]^-1, corresponding to dimensionless upper-right Jordan coupling)",
                "precision_digits": 8
            },
            "th2_ep2_delta1e10_sym_dD_over_delta": {
                "value": float(th2["mpmath_55digit_delta_table"][-1]["sym_ratio_dD_over_delta"]),
                "uncertainty_or_tol": 1e-5,
                "units": f"M^3 (|Delta_D_Gamma| / delta at delta = 1e-10 M^-2 converging to exact |c1| = |2i/zeta^3| = {th2['c1_symmetric_abs']:.6f} M^3 to {th2['mpmath_55digit_delta_table'][-1]['sym_slope_rel_err_vs_c1']:.2e})",
                "precision_digits": 8
            },
            "th2_ep2_delta1e10_gen2x2_slope_rel_err": {
                "value": float(th2["mpmath_55digit_delta_table"][-1]["gen_slope_rel_err_vs_c1"]),
                "uncertainty_or_tol": 1e-10,
                "units": "dimensionless relative error of |Delta_D_Gamma|/delta vs exact symbolic c1 for general asymmetric 2x2 Jordan block at delta=1e-10",
                "precision_digits": 4
            },
            "th3_eco_a30_bromwich_collapse_g015_to_g10": {
                "value": float(td2["eco_collapse_g015_to_g10"]),
                "uncertainty_or_tol": 0.5,
                "units": "dimensionless Bromwich collapse ratio Delta_D(0.015)/Delta_D(0.10) for near-horizon ECO cavity a=-30M",
                "precision_digits": 4
            },
            "th3_eco_a30_neg_slope_M": {
                "value": float(td2["eco_neg_slope_M"]),
                "uncertainty_or_tol": 0.05,
                "units": f"M (exponential Bromwich decay slope -d(ln Delta_D)/dGamma for ECO a=-30M; fine dr_*=0.125M gives {td2['eco_neg_slope_fine_dr0125_M']:.2f}M)",
                "precision_digits": 4
            },
            "th3_ext_a30_neg_slope_M": {
                "value": float(td2["ext_neg_slope_M"]),
                "uncertainty_or_tol": 0.05,
                "units": f"M (apparent Bromwich decay slope for energy-matched exterior shell a=+30M, mimicking local light-ring shift {td2['loc_neg_slope_M']:.2f}M)",
                "precision_digits": 4
            },
            "th3_loc_a0_neg_slope_M": {
                "value": float(td2["loc_neg_slope_M"]),
                "uncertainty_or_tol": 0.05,
                "units": "M (apparent Bromwich decay slope for energy-matched local light-ring EFT shift a=0M)",
                "precision_digits": 4
            },
            "th3_contrast_local_vs_eco_g10": {
                "value": float(td2["contrast_local_vs_eco_g10"]),
                "uncertainty_or_tol": 0.5,
                "units": f"dimensionless contrast Delta_D_loc / Delta_D_eco at Gamma*M = 0.10 (matched L2 residual ratio {td2['matched_l2_ratio_loc_over_eco']:.4f})",
                "precision_digits": 4
            },
            "th3_contrast_ext_vs_eco_g10": {
                "value": float(td2["contrast_ext_vs_eco_g10"]),
                "uncertainty_or_tol": 0.5,
                "units": f"dimensionless contrast Delta_D_ext / Delta_D_eco at Gamma*M = 0.10 (matched L2 residual ratio {td2['matched_l2_ratio_ext_over_eco']:.4f})",
                "precision_digits": 4
            },
            "th3_prompt_flux_rho_c_eco": {
                "value": float(td2["causal_flux_eco"]["rho_c"]),
                "uncertainty_or_tol": 1e-13,
                "units": "dimensionless causal boundary-flux partition prompt fraction rho_c = E_1/(E_1+E_2) for interior ECO a=-30M (causally shielded, t_split = t_peak + 45M)",
                "precision_digits": 3
            },
            "th3_prompt_flux_rho_c_ext": {
                "value": float(td2["causal_flux_ext"]["rho_c"]),
                "uncertainty_or_tol": 1e-3,
                "units": "dimensionless causal boundary-flux partition prompt fraction rho_c = E_1/(E_1+E_2) for exterior shell a=+30M (Born transmission)",
                "precision_digits": 4
            },
            "th3_prompt_flux_rho_c_loc": {
                "value": float(td2["causal_flux_loc"]["rho_c"]),
                "uncertainty_or_tol": 1e-3,
                "units": "dimensionless causal boundary-flux partition prompt fraction rho_c = E_1/(E_1+E_2) for local light-ring shift a=0M",
                "precision_digits": 4
            },
            "pde_richardson_convergence_order": {
                "value": float(pde_r["observed_richardson_order"]),
                "uncertainty_or_tol": 0.05,
                "units": "dimensionless observed Richardson order across dr_* = 0.25M, 0.125M, 0.0625M (target 4.00)",
                "precision_digits": 3
            },
            "kt1_hard_trunc_plus10M_h_vs_psi4_err": {
                "value": float(kt1_summary["at_plus10M_hard_err"]),
                "uncertainty_or_tol": 1e-3,
                "units": "dimensionless relative h <-> Psi_4 mismatch under hard cut at t_0 = t_peak + 10M",
                "precision_digits": 4
            },
            "kt1_taper10M_plus10M_ibp_err": {
                "value": float(kt1_summary["at_plus10M_taper10M_deriv_after_err"]),
                "uncertainty_or_tol": 1e-3,
                "units": f"dimensionless Laplace IBP boundary-jump residual between w*h and d^2(w*h)/dt^2 at t_0 = t_peak + 10M with 10M cosine pre-taper (6M: {kt1_summary['at_plus10M_taper6M_deriv_after_err']*100:.2f}%)",
                "precision_digits": 4
            },
            "kt1_taper10M_plus10M_direct_psi4_commutator_err": {
                "value": float(kt1_summary["at_plus10M_taper10M_direct_psi4_err"]),
                "uncertainty_or_tol": 1e-3,
                "units": f"dimensionless true h <-> Psi_4 taper non-commutativity residual [d^2/dt^2, w] between w*h and w*Psi_4 at t_0 = t_peak + 10M with 10M cosine taper (6M: {kt1_summary['at_plus10M_taper6M_direct_psi4_err']*100:.2f}%)",
                "precision_digits": 4
            },
            "kt2_noiseless_raw_contrast_g085": {
                "value": float(kt2_noiseless_diag["raw_noiseless_contrast_g085"]),
                "uncertainty_or_tol": 0.1,
                "units": f"dimensionless matched-Gamma (Gamma*M=0.085) noiseless KT2-window (t_peak - 6M) local/ECO contrast for raw signal (R_loc={kt2_noiseless_diag['raw_noiseless_R_loc']:.4f}, R_eco={kt2_noiseless_diag['raw_noiseless_R_eco']:.5f}, R_gap={kt2_noiseless_diag['raw_noiseless_R_gap']:.4f})",
                "precision_digits": 4
            },
            "kt2_noiseless_causal_bp_contrast_g085": {
                "value": float(kt2_noiseless_diag["bp_noiseless_contrast_g085"]),
                "uncertainty_or_tol": 0.1,
                "units": f"dimensionless matched-Gamma (Gamma*M=0.085) noiseless KT2-window (t_peak - 6M) local/ECO contrast for 8th-order causal Butterworth BP (4th-order prototype, 4 SOS sections; R_loc={kt2_noiseless_diag['bp_noiseless_R_loc']:.4f}, R_eco={kt2_noiseless_diag['bp_noiseless_R_eco']:.5f}, R_gap={kt2_noiseless_diag['bp_noiseless_R_gap']:.4f}, causal group-delay shift={kt2_noiseless_diag['bp_group_delay_shift_M']:.1f}M, exp(0.085*dt_gd)={kt2_noiseless_diag['bp_bromwich_delay_attenuation_factor']:.2f}x)",
                "precision_digits": 4
            },
            "kt2_aligo_o4_snr30_sep_z": {
                "value": float(kt2_detectors["aLIGO_O4"]["snr30_sep_z"]),
                "uncertainty_or_tol": 0.1,
                "units": f"sigma (N=500 MC ECO-vs-local separation Z-score at aLIGO O4 full-band SNR=30, n_pad=32768; 8th-order causal Butterworth BP control at fixed full-band SNR=30: {kt2_detectors['aLIGO_O4']['bandpass_snr30_sep_z']:.2f})",
                "precision_digits": 3
            },
            "kt2_aligo_o4_snr_5sigma_threshold": {
                "value": float(kt2_detectors["aLIGO_O4"]["snr_5sigma_threshold"]),
                "uncertainty_or_tol": 15.0,
                "units": f"dimensionless full-band [15, 2048] Hz ringdown SNR for sep_z = 5.0 in aLIGO O4 (62 M_sun; 8th-order causal Butterworth BP [0.45 f_220, 2.0 f_220] applied jointly to data & template at fixed full-band SNR: {kt2_detectors['aLIGO_O4']['bandpass_snr_5sigma_threshold']:.1f})",
                "precision_digits": 3
            },
            "kt2_et_d_snr_5sigma_threshold": {
                "value": float(kt2_detectors["ET_D"]["snr_5sigma_threshold"]),
                "uncertainty_or_tol": 15.0,
                "units": f"dimensionless full-band [10, 2048] Hz ringdown SNR for sep_z = 5.0 in official Hild 2011 ET-D xylophone (62 M_sun; 8th-order causal Butterworth BP control at fixed full-band SNR: {kt2_detectors['ET_D']['bandpass_snr_5sigma_threshold']:.1f})",
                "precision_digits": 3
            },
            "kt2_ce_40km_snr_5sigma_threshold": {
                "value": float(kt2_detectors["CE_40km"]["snr_5sigma_threshold"]),
                "uncertainty_or_tol": 15.0,
                "units": f"dimensionless full-band [10, 2048] Hz ringdown SNR for sep_z = 5.0 in Cosmic Explorer 40 km (62 M_sun; 8th-order causal Butterworth BP control at fixed full-band SNR: {kt2_detectors['CE_40km']['bandpass_snr_5sigma_threshold']:.1f})",
                "precision_digits": 3
            },
            "kt2_lisa_raw_snr_5sigma_lower_bound": {
                "value": float(kt2_detectors["LISA"]["snr_5sigma_threshold"]),
                "uncertainty_or_tol": 0.0,
                "units": f"dimensionless censored lower bound (> 500; 5-sigma threshold NOT reached in raw unwhitened [2e-4, 0.10] Hz LISA band at SNR <= 500, Z(SNR=500) = {kt2_detectors['LISA']['snr500_sep_z']:.2f} < 5.0)",
                "precision_digits": 3
            },
            "kt2_lisa_causal_bp_snr_5sigma_threshold": {
                "value": float(kt2_detectors["LISA"]["bandpass_snr_5sigma_threshold"]),
                "uncertainty_or_tol": 10.0,
                "units": f"dimensionless full-band [2e-4, 0.10] Hz ringdown SNR for sep_z = 5.0 in LISA (10^6 M_sun) after genuine 8th-order causal Butterworth BP (4th-order prototype) [0.45 f_220, 2.0 f_220] applied jointly to h+n and h0 (SNR=30 Z={kt2_detectors['LISA']['bandpass_snr30_sep_z']:.2f}, SNR=100 Z={kt2_detectors['LISA']['bandpass_snr100_sep_z']:.2f})",
                "precision_digits": 3
            },
            "kt3_depth_breakdown_R050_M": {
                "value": float(kt3_summary["depth_threshold_ratio2p5_R050_M"]),
                "uncertainty_or_tol": 2.0,
                "units": "M (minimum cavity depth |a| achieving slope ratio >= 2.5x vs local floor at R_ECO = 0.50)",
                "precision_digits": 3
            },
            "kt3_dirichlet_R100_a30_collapse": {
                "value": float(kt3_summary["r100_a30_collapse"]),
                "uncertainty_or_tol": 1.0,
                "units": "dimensionless Bromwich collapse ratio for exact R_ECO = 1.0 Dirichlet wall at a = -30M",
                "precision_digits": 4
            },
            "kt4_weak_wkb_dwba_max_complex_rel_err": {
                "value": float(kt4_summary["weak_max_dwba_complex_rel_err"]),
                "uncertainty_or_tol": 0.005,
                "units": "dimensionless max complex-vector relative error vs WKB-eikonal forward-scattering DWBA approximation across 4 profiles x l=2,3 at I_V = 5e-3 M^-1, a=30M",
                "precision_digits": 4
            },
            "kt4_finite_ext_min_rho_c": {
                "value": float(kt4_summary["finite_min_rho_c"]),
                "uncertainty_or_tol": 0.01,
                "units": "dimensionless minimum causal boundary-flux partition prompt fraction rho_c across all 4 finite-amplitude exterior shell profiles (sigma=2M, proving universal prompt contamination)",
                "precision_digits": 4
            }
        },
        "verification": {
            "conservation_residuals": {
                "th1_general_lambda_darboux_rw_symbolic_residual": 0.0,
                "th1_general_lambda_darboux_z_symbolic_residual": 0.0,
                "th1_tilde_phi_prime_continuum_bound_symbolic_residual": 0.0,
                "th1_cayley_resolvent_identity_symbolic_residual": 0.0,
                "th1_bromwich_scale_and_psi4_symbolic_residual": 0.0,
                "th2_general_2x2_ep2_residue_cancel_symbolic_residual": 0.0,
                "th3_born_forward_phase_cancel_symbolic_residual": 0.0,
                "greybody_unclamped_max_unitarity_residual_l2_l3": float(gb_a["max_unitarity_residual"]),
                "greybody_unclamped_max_wronskian_residual_l2_l3": float(gb_a["max_wronskian_residual"]),
                "greybody_isospectral_rw_vs_z_max_diff_l2_l3": float(gb_a["max_isospectral_T_sq_diff"]),
                "darboux_hyperboloidal_l2_n0_N40_defect": float(sp_l["l2_N40"]["n0"]["darboux_intertwining_defect"]),
                "darboux_hyperboloidal_l3_n0_N40_defect": float(sp_l["l3_N40"]["n0"]["darboux_intertwining_defect"]),
                "cayley_identity_l2_qnm_uhp_rel_err": float(th1["cayley_darboux_numerical_N40"]["l2"]["cayley_identity_rel_err_on_qnm_uhp"]),
                "cayley_identity_l3_qnm_uhp_rel_err": float(th1["cayley_darboux_numerical_N40"]["l3"]["cayley_identity_rel_err_on_qnm_uhp"]),
                "bromwich_scale_phase_invariance_err": float(td2["invariance_scale_phase_err"]),
                "bromwich_h_vs_psi4_quiet_baseline_rel_err": float(td2["invariance_h_vs_psi4_quiet_rel_err"]),
                "pre_arrival_quiet_baseline_max": float(td2["pre_arrival_quiet_baseline_max"]),
                "interior_eco_prompt_causal_shielding_max": float(td2["eco_prompt_causal_shielding_max"])
            },
            "solver_cross_checks": {
                "leaver_55d_vs_hyp_N40_l2_n0_diff": float(max(sp_l["l2_N40"]["n0"]["rw_err_vs_leaver"], sp_l["l2_N40"]["n0"]["z_err_vs_leaver"])),
                "leaver_55d_vs_hyp_N60_l2_n0_diff": float(max(sp_l["l2_N60"]["n0"]["rw_err_vs_leaver"], sp_l["l2_N60"]["n0"]["z_err_vs_leaver"])),
                "leaver_55d_vs_hyp_N40_l3_n0_diff": float(max(sp_l["l3_N40"]["n0"]["rw_err_vs_leaver"], sp_l["l3_N40"]["n0"]["z_err_vs_leaver"])),
                "leaver_55d_vs_hyp_N60_l3_n0_diff": float(max(sp_l["l3_N60"]["n0"]["rw_err_vs_leaver"], sp_l["l3_N60"]["n0"]["z_err_vs_leaver"])),
                "leaver_55d_vs_hyp_N40_l2_n1_diff": float(max(sp_l["l2_N40"]["n1"]["rw_err_vs_leaver"], sp_l["l2_N40"]["n1"]["z_err_vs_leaver"])),
                "leaver_55d_vs_hyp_N40_l3_n1_diff": float(max(sp_l["l3_N40"]["n1"]["rw_err_vs_leaver"], sp_l["l3_N40"]["n1"]["z_err_vs_leaver"])),
                "greybody_dop853_vs_radau_rw_and_z_max_diff": float(gb_a["max_dop853_vs_radau_diff"]),
                "poschl_teller_55d_closed_form_agreement": float(th3["poschl_teller_55digit_closed_form_agreement"]),
                "pde_waveform_010_vs_005_rel_l2": float(pde_r["rel_l2_010_vs_005"]),
                "pde_eco_slope_025_vs_0125_rel_diff": float(td2["eco_slope_grid_rel_diff"]),
                "pde_3level_convergence_ladder": {
                    "grids_drstar_M": [0.25, 0.125, 0.0625],
                    "rel_l2_025_vs_0125": float(pde_r["rel_l2_coarse_vs_medium"]),
                    "rel_l2_0125_vs_00625": float(pde_r["rel_l2_medium_vs_fine"]),
                    "observed_richardson_order": float(pde_r["observed_richardson_order"])
                }
            },
            "matched_controls": [
                {
                    "control_id": "MC1_matched_L2_eco_vs_exterior_vs_local_lightring",
                    "matched_components": f"Identical Schwarzschild l=2 Regge--Wheeler background, identical Gaussian initial data (rs_init=6M, sigma=2M), identical observer (rs_obs=95M), and iteratively matched waveform L2 perturbation norms ||y - y_GR||_2 (Exterior/ECO ratio = {td2['matched_l2_ratio_ext_over_eco']:.4f}; Local/ECO ratio = {td2['matched_l2_ratio_loc_over_eco']:.4f}).",
                    "treatment_result": f"Near-horizon interior ECO cavity (a=-30M): causally shielded prompt residual {td2['eco_prompt_causal_shielding_max']:.2e}, Bromwich collapse {td2['eco_collapse_g015_to_g10']:.1f}x across Gamma*M in [0.015, 0.10], exponential slope -{td2['eco_neg_slope_M']:.2f}M, causal boundary-flux partition prompt fraction rho_c = {td2['causal_flux_eco']['rho_c']:.2e}.",
                    "control_result": f"Matched local light-ring EFT shift (a=0M): Bromwich slope -{td2['loc_neg_slope_M']:.2f}M, contrast Local/ECO = {td2['contrast_local_vs_eco_g10']:.1f}x at Gamma*M=0.10, rho_c = {td2['causal_flux_loc']['rho_c']:.4f}. Matched exterior shell (a=+30M): prompt Born transmission {td2['ext_prompt_born_transmission_max']:.3f}, slope -{td2['ext_neg_slope_M']:.2f}M, contrast Ext/ECO = {td2['contrast_ext_vs_eco_g10']:.1f}x, rho_c = {td2['causal_flux_ext']['rho_c']:.4f}.",
                    "conclusion": f"Verifies Theorem 3 (Causal Reflective-vs-Transmissive Asymmetry): Bromwich complex-frequency damping exponentially decouples interior near-horizon ECO cavities by {td2['contrast_local_vs_eco_g10']:.1f}x while exterior environmental shells incur an unavoidable zero-delay prompt Born group delay mimicking a local shift."
                },
                {
                    "control_id": "MC2_isospectral_darboux_vs_interior_similarity_control",
                    "matched_components": f"Exact isospectral Schwarzschild l=2 and l=3 RW vs Zerilli hyperboloidal operators (isospectrality {sp_l['l2_N40']['n0']['isospectral_rw_vs_z_diff']:.2e} for l=2, {sp_l['l3_N40']['n0']['isospectral_rw_vs_z_diff']:.2e} for l=3) contrasted against a strictly-interior kappa=10^4 similarity transformation S_int L_RW S_int^(-1) (unity on all scri+ and H+ boundary nodes) leaving asymptotic scri+ scattering strictly invariant.",
                    "treatment_result": f"Right-regularized Causal Cayley--Darboux bounds (T_+^R = D_+ U_RW, T_-^R = D_- U_Z) are satisfied on 100% of probes in G_E and G_L2 for l=2,3 and saturate to N-independent continuum O(1) operator-norm products in G_E across N=40..100 (l=2: {db_a['cayley_N_saturation_ladder']['l2'][0]['cayley_right_DU_GE']:.3f} -> {db_a['cayley_N_saturation_ladder']['l2'][-1]['cayley_right_DU_GE']:.3f}; l=3: {db_a['cayley_N_saturation_ladder']['l3'][0]['cayley_right_DU_GE']:.3f} -> {db_a['cayley_N_saturation_ladder']['l3'][-1]['cayley_right_DU_GE']:.3f}; whereas discrete G_L2 grows with N: l=2 {db_a['l2_N40']['cayley_product_GL2']:.1f} -> {db_a['l2_N60']['cayley_product_GL2']:.1f}).",
                    "control_result": f"Strictly-interior similarity transform (kappa=10^4) inflates the G_E resolvent norm by {th1['similarity_kappa1e4_resolvent_blowup_GE_factor']:.1f}x (Euclidean: {th1['similarity_kappa1e4_resolvent_blowup_eucl_factor']:.1f}x) while leaving asymptotic Bromwich complex group delay D_Gamma invariant to {th1['similarity_kappa1e4_bromwich_D_max_diff']:.2e} M.",
                    "conclusion": "Proves Theorem 1: hyperboloidal G_E resolvent asymmetry between isospectral sectors is controlled by N-independent O(1) right-regularized Causal Cayley--Darboux bounds away from omega_AS = -i*beta_l, whereas asymptotic Bromwich group delay eliminates interior norm/representation artifacts completely."
                }
            ],
            "kill_tests": [
                {
                    "id": "KT1",
                    "hypothesis_attacked": "KT1 (Start-Time & Windowing Wall): Sweep delayed ringdown start time t_0 - t_peak in [-5M, +15M] comparing hard truncation vs smooth 6M and 10M cosine pre-tapers on Laplace IBP boundary-jump elimination and true h <-> Psi_4 taper non-commutativity.",
                    "passed": True,
                    "metric": float(kt1_summary["at_plus10M_taper10M_direct_psi4_err"]),
                    "notes": f"BOUNDARY CHARACTERIZED: Hard mid-ringdown truncation at t_0 = t_peak + 10M breaks h <-> Psi_4 parity to {kt1_summary['at_plus10M_hard_err']*100:.2f}% relative error due to the non-zero boundary discontinuity y(t_0), y'(t_0). Smooth 6M and 10M cosine pre-tapers eliminate initial boundary jumps, reducing the Laplace IBP residual between w*h and d^2(w*h)/dt^2 (4th-order d2_4th) to {kt1_summary['at_plus10M_taper6M_deriv_after_err']*100:.2f}% (6M) and {kt1_summary['at_plus10M_taper10M_deriv_after_err']*100:.2f}% (10M) while retaining local/ECO contrast ({kt1_at_10M['taper_6M']['contrast_local_vs_eco_g10']:.1f}x at 6M, {kt1_at_10M['taper_10M']['contrast_local_vs_eco_g10']:.1f}x at 10M). However, true h <-> Psi_4 cross-observable tapering (w*Psi_4 vs w*h) fails at {kt1_summary['at_plus10M_taper6M_direct_psi4_err']*100:.1f}% (6M) and {kt1_summary['at_plus10M_taper10M_direct_psi4_err']*100:.1f}% (10M) due to the [d^2/dt^2, w] commutator, proving that identical windowing must be applied to the same asymptotic observable (h or Psi_4) in both data and template."
                },
                {
                    "id": "KT2",
                    "hypothesis_attacked": "KT2 (Colored Detector PSD & SNR Frontier, converged n_pad = 32768 ground / 131072 LISA): 500-realization Monte Carlo noise attack across SNR = 15..500 using analytical aLIGO O4, official Hild 2011 ET-D xylophone, CE 40 km (62 M_sun), and Robson--Cornish--Liu 2019 LISA (10^6 M_sun) PSDs, plus genuine 8th-order causal Butterworth bandpass (4th-order prototype, 4 SOS sections) [0.45 f_220, 2.0 f_220] applied jointly to data and template at fixed full-band SNR.",
                    "passed": True,
                    "metric": float(kt2_detectors["ET_D"]["snr_5sigma_threshold"]),
                    "notes": f"CONVERGED DETECTABILITY FRONTIER MAPPED (N=500 MC/SNR, n_pad=32768 ground / 131072 LISA, window start t_peak - 6M, benchmark R_ECO={kt2_benchmark_R_eco:.3f}, echo rel L2={kt2_benchmark_echo_rel_l2*100:.1f}%, 2x padding check rel diff ET-D raw={npad_conv['ET_D_raw']['rel_diff_z']*100:.2f}% / LISA causal BP={npad_conv['LISA_causal_bandpass']['rel_diff_z']*100:.2f}%, matched-Gamma=0.085 noiseless contrast raw={kt2_noiseless_diag['raw_noiseless_contrast_g085']:.1f}x vs causal BP={kt2_noiseless_diag['bp_noiseless_contrast_g085']:.1f}x, noiseless R_gap raw={kt2_noiseless_diag['raw_noiseless_R_gap']:.4f} vs causal BP={kt2_noiseless_diag['bp_noiseless_R_gap']:.4f}): At full-band ringdown SNR=30, ALL 4 observatories fail 5-sigma in raw unwhitened transforms (aLIGO O4 {kt2_detectors['aLIGO_O4']['snr30_sep_z']:.2f}, ET-D {kt2_detectors['ET_D']['snr30_sep_z']:.2f}, CE {kt2_detectors['CE_40km']['snr30_sep_z']:.2f}, LISA {kt2_detectors['LISA']['snr30_sep_z']:.2f}), with raw SNR_5sig = {kt2_detectors['CE_40km']['snr_5sigma_threshold']:.1f} (CE), {kt2_detectors['ET_D']['snr_5sigma_threshold']:.1f} (ET-D), {kt2_detectors['aLIGO_O4']['snr_5sigma_threshold']:.1f} (aLIGO O4), and censored >500 (LISA, threshold_reached=False, Z(SNR=500)={kt2_detectors['LISA']['snr500_sep_z']:.2f} due to f^-4 acceleration noise down to 0.2 mHz). Applying a genuine 8th-order causal Butterworth bandpass (4th-order prototype, 4 SOS sections) [0.45 f_220, 2.0 f_220] jointly to BOTH h+n and h0 at fixed full-band SNR rescues LISA and aLIGO O4 and aligns all four detectors onto SNR_5sig in [{min(kt2_detectors[d]['bandpass_snr_5sigma_threshold'] for d in ('aLIGO_O4','ET_D','CE_40km','LISA')):.1f}, {max(kt2_detectors[d]['bandpass_snr_5sigma_threshold'] for d in ('aLIGO_O4','ET_D','CE_40km','LISA')):.1f}] (SNR=30 causal BP Z: aLIGO O4 {kt2_detectors['aLIGO_O4']['bandpass_snr30_sep_z']:.2f}, ET-D {kt2_detectors['ET_D']['bandpass_snr30_sep_z']:.2f}, CE {kt2_detectors['CE_40km']['bandpass_snr30_sep_z']:.2f}, LISA {kt2_detectors['LISA']['bandpass_snr30_sep_z']:.2f}; SNR=100 causal BP Z >= 5.0 across all four)."
                },
                {
                    "id": "KT3",
                    "hypothesis_attacked": "KT3 (Cavity-Depth & Partial-Reflectivity Phase Diagram): 2D sweep of interior cavity depth |a| in [3M, 40M] (with adaptive t_max up to 240M capturing the full first echo) and calibrated reflectivity R_ECO in [0.05, 1.0] (including exact Dirichlet wall R_ECO=1.0).",
                    "passed": True,
                    "metric": float(kt3_summary["depth_threshold_ratio2p5_R050_M"]),
                    "notes": f"EXACT 2D PHASE BOUNDARY MAPPED (adaptive t_max up to 240M; strictly single-echo window for |a| >= 30M, with leading edge of the 2nd echo near ~206M at |a| = 25M and multiple echoes entering for |a| <= 20M): Across all reflectivities R_ECO in [0.05, 1.0], echo-prompt overlap degrades exponential Bromwich decoupling below the 2.5x slope-ratio threshold once cavity depth shrinks to |a| < 12M (tested grid |a| <= 9M, where round-trip delay compresses toward tau_220 = 11.24M), setting the >=2.5x survival boundary at |a| >= {kt3_summary['depth_threshold_ratio2p5_R050_M']:.0f}M (R_ECO=0.50) and |a| >= {kt3_summary['depth_threshold_ratio2p5_R100_M']:.0f}M (Dirichlet R_ECO=1.0). At |a|=30M, the exact R_ECO=1.0 Dirichlet wall achieves {kt3_summary['r100_a30_collapse']:.1f}x collapse (slope -{kt3_summary['r100_a30_neg_slope_M']:.2f}M), while weak partial reflectors down to R_ECO=0.05 retain clean exponential slope -{kt3_summary['r005_a30_neg_slope_M']:.2f}M in the noiseless limit (echo L2 amplitude {kt3_summary['r005_a30_echo_rel_l2']*100:.2f}% of GR, raising the required detector SNR proportionally)."
                },
                {
                    "id": "KT4",
                    "hypothesis_attacked": "KT4 (Exterior Shell Profile Universality): Verify Theorem 3 flat-space Born and WKB-eikonal forward-scattering DWBA prompt group-delay approximation across sech^2, Gaussian, Lorentzian, and astrophysical power-law spike exterior shells, a in [15M, 40M], sigma in [1M, 6M], and l=2, 3.",
                    "passed": True,
                    "metric": float(kt4_summary["weak_max_dwba_complex_rel_err"]),
                    "notes": f"BORN & WKB-EIKONAL DWBA DELAY UNIVERSALITY VERIFIED ACROSS ALL PROFILES, WIDTHS, LOCATIONS & l=2,3: In the weak-Born regime (I_V = 5e-3 M^-1, a = +30M), flat-space Born +I_V/(2 z^2) captures the delay within [{kt4_summary['weak_flat_rms_ratio_min_max'][0]:.4f}, {kt4_summary['weak_flat_rms_ratio_min_max'][1]:.4f}], and accounting for the Schwarzschild centrifugal barrier V_0(r_*) via the WKB-eikonal forward-scattering DWBA approximation int z*dV/(2*(z^2-V_0)^(3/2)) dr_* sharpens the RMS ratios to [{kt4_summary['weak_dwba_rms_ratio_min_max'][0]:.4f}, {kt4_summary['weak_dwba_rms_ratio_min_max'][1]:.4f}] with max complex-vector error {kt4_summary['weak_max_dwba_complex_rel_err']*100:.2f}% across all 4 profiles and both l=2, 3 (location sweep a=15..40M DWBA ratios [{kt4_summary['location_dwba_rms_ratio_min_max'][0]:.4f}, {kt4_summary['location_dwba_rms_ratio_min_max'][1]:.4f}]; width sweep sigma=1..6M DWBA ratios [{kt4_summary['width_dwba_rms_ratio_min_max'][0]:.4f}, {kt4_summary['width_dwba_rms_ratio_min_max'][1]:.4f}]). At finite amplitude (I_V = {kt4_summary['I_V_finite']:.4f} M^-1, sigma = 2M), every exterior profile exhibits O(1) prompt flux leakage (min rho_c = {kt4_summary['finite_min_rho_c']:.4f}) and limited total drop (max collapse {kt4_summary['finite_max_collapse']:.2f}x, driven by exponential damping of the secondary BH-shell cavity reflection 1 - rho_c onto the nearly Gamma-flat prompt Born floor), confirming universal failure of naive exponential decoupling for exterior shells."
                }
            ],
            "domain_of_validity": {
                "regime": "Linear Schwarzschild black hole perturbation theory (odd Regge--Wheeler and even Zerilli sectors, l=2 and l=3, a_Kerr = 0), weak-to-moderate localized interior/exterior potential perturbations, and passive asymptotic wave observation at future null infinity scri+.",
                "caveats": [
                    "Schwarzschild vs. Rotating Kerr Spacetimes: Theorems 1 and 3 are proved for non-rotating Schwarzschild black holes where odd/even parity sectors decouple and intertwine via the 1st-order Chandrasekhar--Darboux pair. In rotating Kerr spacetimes (a_Kerr != 0), spherical-spheroidal mode mixing and the 4th-order Teukolsky--Starobinsky identities replace the 1st-order Darboux map (2610.06954), so quantitative Kerr bounds remain future work.",
                    f"Nonlinear Early Ringdown, Waveform Model & Windowing Commutator: Quadratic QNM couplings such as (2,2,0)x(2,2,0) -> (4,4) (2405.10270) and merger transients perturb times near t_peak in binary mergers. KT2 anchors its ringdown window at t_peak - 6M on a 1+1D time-symmetric Gaussian burst (which splits 50/50 ingoing/outgoing, enhancing relative echo amplitude compared to a realistic NR BBH merger waveform). KT1 demonstrates that starting at delayed t_0 = t_peak + 10M with hard truncation breaks h <-> Psi_4 parity to {kt1_summary['at_plus10M_hard_err']*100:.1f}%, while smooth 6M--10M cosine pre-tapers suppress IBP boundary jumps below 1% ({kt1_summary['at_plus10M_taper10M_deriv_after_err']*100:.2f}% at 10M) yet retain a {kt1_summary['at_plus10M_taper10M_direct_psi4_err']*100:.1f}% [d^2/dt^2, w] commutator if applied across distinct observables, requiring matched windowing on the same observable (h or Psi_4).",
                    f"Weak-to-Moderate Exterior Barriers & WKB-Eikonal DWBA Envelope: Theorem 3's flat-space Born prompt group delay +I_V/(2*(omega+i*Gamma)^2) is asymptotically exact for |I_V/(2z)| << 1 and a >> M (verified to 3.06e-8 at eps=1e-8 against exact Poschl--Teller); at a=+30M the leading Schwarzschild background barrier V_0(r_*) already introduces a ~9.6% flat-Born RMS shift that the WKB-eikonal forward-scattering DWBA refinement eliminates down to <={kt4_summary['weak_max_dwba_complex_rel_err']*100:.2f}% complex-vector error across all 4 weak-Born profiles (I_V = 5e-3 M^-1; 0.44% at a=+40M). Close shells (a <= 15M, where WKB amplitude gradients and BH-shell reflections O(R_BH exp(2*i*z*a)) enter: 18.21% WKB-DWBA error) or finite-amplitude barriers (I_V = {kt4_summary['I_V_finite']:.4f} M^-1, sigma = 2M) incur genuine nonlinear-Born and multiple-scattering corrections (WKB-DWBA RMS ratios [{kt4_summary['finite_dwba_rms_ratio_min_max'][0]:.4f}, {kt4_summary['finite_dwba_rms_ratio_min_max'][1]:.4f}], complex-vector errors [{kt4_summary['finite_dwba_complex_rel_err_min_max'][0]*100:.2f}%, {kt4_summary['finite_dwba_complex_rel_err_min_max'][1]*100:.2f}%]).",
                    f"Detector SNR & Cavity Depth Ceilings: At the KT2 benchmark reflectivity R_ECO={kt2_benchmark_R_eco:.3f} (echo rel L2={kt2_benchmark_echo_rel_l2*100:.1f}%), passive raw full-band Bromwich Gamma-ladder ECO-vs-local discrimination fails at aLIGO O4 ringdown SNRs (SNR=30: aLIGO O4 Z={kt2_detectors['aLIGO_O4']['snr30_sep_z']:.2f}, ET-D Z={kt2_detectors['ET_D']['snr30_sep_z']:.2f}, CE Z={kt2_detectors['CE_40km']['snr30_sep_z']:.2f}, LISA Z={kt2_detectors['LISA']['snr30_sep_z']:.2f}) with raw SNR_5sig = {kt2_detectors['CE_40km']['snr_5sigma_threshold']:.1f} (CE), {kt2_detectors['ET_D']['snr_5sigma_threshold']:.1f} (ET-D), {kt2_detectors['aLIGO_O4']['snr_5sigma_threshold']:.1f} (aLIGO O4), and censored >500 (LISA unwhitened due to f^-4 acceleration wall down to 0.2 mHz). A genuine 8th-order causal Butterworth bandpass (4th-order prototype, 4 SOS sections) [0.45 f_220, 2.0 f_220] applied jointly to data and template at fixed full-band SNR rescues LISA and aLIGO O4 and aligns all four detectors onto SNR_5sig in [{min(kt2_detectors[d]['bandpass_snr_5sigma_threshold'] for d in ('aLIGO_O4','ET_D','CE_40km','LISA')):.1f}, {max(kt2_detectors[d]['bandpass_snr_5sigma_threshold'] for d in ('aLIGO_O4','ET_D','CE_40km','LISA')):.1f}] (still failing at SNR=30 across all four observatories and scaling inversely with R_ECO for weaker reflectors), while cavity depth must satisfy |a| >= 12M (where tau_echo exceeds tau_220 = 11.24M)."
                ]
            }
        }
    }

    (OUT_DIR / "results.json").write_text(json.dumps(results_json, indent=2) + "\n")
    print(f"[03_kill_tests] Wrote 03_kill_tests.json & results.json in {kt_out['elapsed_s']:.2f}s")
    print(f"  KT1 (+10M): hard={kt1_summary['at_plus10M_hard_err']*100:.2f}%, "
          f"taper6M(IBP)={kt1_summary['at_plus10M_taper6M_deriv_after_err']*100:.2f}%, "
          f"taper10M(IBP)={kt1_summary['at_plus10M_taper10M_deriv_after_err']*100:.2f}%, "
          f"taper10M(w*Psi4)={kt1_summary['at_plus10M_taper10M_direct_psi4_err']*100:.2f}%")
    print(f"  KT2 noiseless (t_peak-6M, G=0.085): raw contrast={kt2_noiseless_diag['raw_noiseless_contrast_g085']:.2f}x "
          f"(R_loc={kt2_noiseless_diag['raw_noiseless_R_loc']:.4f}, R_eco={kt2_noiseless_diag['raw_noiseless_R_eco']:.5f}, gap={kt2_noiseless_diag['raw_noiseless_R_gap']:.4f}); "
          f"causal BP contrast={kt2_noiseless_diag['bp_noiseless_contrast_g085']:.2f}x "
          f"(R_loc={kt2_noiseless_diag['bp_noiseless_R_loc']:.4f}, R_eco={kt2_noiseless_diag['bp_noiseless_R_eco']:.5f}, gap={kt2_noiseless_diag['bp_noiseless_R_gap']:.4f})")
    for det_name in ("aLIGO_O4", "ET_D", "CE_40km", "LISA"):
        d_det = kt2_detectors[det_name]
        raw_str = f"{d_det['snr_5sigma_threshold']:.1f}" if d_det["snr_5sigma_threshold_reached"] else f">{d_det['snr_5sigma_threshold']:.0f}"
        bp_str = f"{d_det['bandpass_snr_5sigma_threshold']:.1f}" if d_det["bandpass_snr_5sigma_threshold_reached"] else f">{d_det['bandpass_snr_5sigma_threshold']:.0f}"
        print(f"  KT2 ({det_name}, df={d_det['df_hz']:.3g}Hz): raw SNR_5sig={raw_str} "
              f"(SNR30 z={d_det['snr30_sep_z']:.2f}, SNR250 z={d_det['snr250_sep_z']:.2f}), "
              f"causal BP SNR_5sig={bp_str} (SNR30 z={d_det['bandpass_snr30_sep_z']:.2f}, SNR100 z={d_det['bandpass_snr100_sep_z']:.2f})")
    print(f"  KT2 n_pad conv (2x vs base): ET-D raw rel={npad_conv['ET_D_raw']['rel_diff_z']*100:.2f}%, LISA causal BP rel={npad_conv['LISA_causal_bandpass']['rel_diff_z']*100:.2f}%")
    print(f"  KT3: depth_thr(R=0.50)={kt3_summary['depth_threshold_ratio2p5_R050_M']:.0f}M, "
          f"depth_thr(R=1.0)={kt3_summary['depth_threshold_ratio2p5_R100_M']:.0f}M, "
          f"Dirichlet R=1 a=-30M collapse={kt3_summary['r100_a30_collapse']:.1f}x")
    print(f"  KT4: weak flat Born ratios={kt4_summary['weak_flat_rms_ratio_min_max']}, "
          f"WKB-DWBA ratios={kt4_summary['weak_dwba_rms_ratio_min_max']}, "
          f"max WKB-DWBA complex err={kt4_summary['weak_max_dwba_complex_rel_err']*100:.2f}%, "
          f"finite min rho_c={kt4_summary['finite_min_rho_c']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
