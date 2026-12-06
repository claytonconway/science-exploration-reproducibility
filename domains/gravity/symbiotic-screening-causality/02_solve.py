#!/usr/bin/env python3
"""Stage 2: Core Symbiotic Vainshtein--Chameleon BVP Solver, Baseline Recovery,
Void Phase Diagram, Matched Pure-Chameleon Controls, and Dual-Solver Cross-Checks (WS-18).

Cross-checks scipy.integrate.solve_bvp (with analytic Jacobian) against independent
IVP shooting (DOP853 and Radau) on top-hat void, exact mass-compensated HSW void,
and symbiotic halo profiles. Never clamps conservation/trace/first-integral residuals.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

HERE_DIR = Path(__file__).resolve().parent
ROOT = HERE_DIR if (HERE_DIR / "src" / "runtime_guard.py").is_file() else next((p for p in Path(__file__).resolve().parents if (p / "src" / "runtime_guard.py").is_file()), HERE_DIR)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runtime_guard import enforce_thread_caps, stage_timeout

OUT_DIR = Path(__file__).resolve().parent


def smooth_tophat(x: np.ndarray, rho_in: float, rho_bg: float, w: float = 0.05) -> np.ndarray:
    """Smooth top-hat density profile matching Sirera et al. (2610.36166)."""
    arg = np.clip((x - 1.0) / w, -40.0, 40.0)
    return rho_bg + 0.5 * (rho_in - rho_bg) * (1.0 - np.tanh(arg))


def hsw_compensated_void(
    x: np.ndarray,
    delta_c: float,
    rho_bg: float = 1.0,
    alpha_v: float = 2.0,
    beta_v: float = 8.0,
) -> np.ndarray:
    """Exact mass-compensated Hamaus--Sutter--Wandelt (2014) smooth void profile:
        rho(x) / rho_bg = 1 + delta_c * (1 - (x / s_v)^alpha_v) / (1 + x^beta_v)
    where s_v^alpha_v = sin(3*pi/beta_v) / sin((3+alpha_v)*pi/beta_v) guarantees
    exact zero integrated mass excess int_0^inf x^2 (rho/rho_bg - 1) dx === 0.
    For (alpha_v, beta_v) = (2, 8), s_v === 1 exactly and profile is C^inf at x = 0.
    """
    s_v = (math.sin(3.0 * math.pi / beta_v) / math.sin((3.0 + alpha_v) * math.pi / beta_v)) ** (1.0 / alpha_v)
    frac = (1.0 - (x / s_v) ** alpha_v) / (1.0 + x**beta_v)
    return np.maximum(rho_bg * (1.0 + delta_c * frac), 1e-8)


def solve_cubic_yp(
    x: np.ndarray,
    I_val: np.ndarray,
    eps: float,
    atilde: float,
    beta: float,
    k4: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Solve F(x, yp) = eps*atilde*x^2*yp + 2*beta*x*yp^2 - k4*x^2*yp^3 = I_val
    for the physical branch continuously connected to yp = 0 at I = 0 where Nr > 0.
    """
    ea = eps * atilde
    x_safe = np.maximum(x, 1e-12)
    if k4 == 0.0:
        if beta == 0.0:
            yp = I_val / (ea * x_safe**2)
            nr = np.full_like(x_safe, ea)
            return yp, nr, True
        Delta = (ea * x_safe) ** 2 + 8.0 * beta * I_val / x_safe
        if np.any(Delta < 0.0):
            return np.full_like(x_safe, np.nan), np.full_like(x_safe, np.nan), False
        yp = (-ea * x_safe + np.sqrt(np.maximum(Delta, 0.0))) / (4.0 * beta)
        nr = np.sqrt(np.maximum(Delta, 0.0)) / x_safe
        return yp, nr, True

    disc_e = (2.0 * beta / x_safe) ** 2 + 3.0 * ea * k4
    sqrt_e = np.sqrt(disc_e)
    yp_plus = (2.0 * beta / x_safe + sqrt_e) / (3.0 * k4)
    yp_minus = (2.0 * beta / x_safe - sqrt_e) / (3.0 * k4)

    def f_eval(u: np.ndarray) -> np.ndarray:
        return ea * (x_safe**2) * u + 2.0 * beta * x_safe * (u**2) - k4 * (x_safe**2) * (u**3)

    I_max = f_eval(yp_plus)
    I_min = f_eval(yp_minus)
    if np.any(I_val > I_max) or np.any(I_val < I_min):
        return np.full_like(x_safe, np.nan), np.full_like(x_safe, np.nan), False

    lo = yp_minus.copy()
    hi = yp_plus.copy()
    u = np.clip(I_val / (ea * x_safe**2), lo + 1e-12 * (hi - lo), hi - 1e-12 * (hi - lo))
    for _ in range(55):
        fu = f_eval(u) - I_val
        dfu = (x_safe**2) * (ea + 4.0 * beta * u / x_safe - 3.0 * k4 * u**2)
        lo = np.where(fu < 0.0, u, lo)
        hi = np.where(fu > 0.0, u, hi)
        step_ok = dfu > 1e-14 * ea * x_safe**2
        u_new = np.where(step_ok, u - fu / np.where(step_ok, dfu, 1.0), 0.5 * (lo + hi))
        out_of_bracket = (u_new <= lo) | (u_new >= hi)
        u = np.where(out_of_bracket, 0.5 * (lo + hi), u_new)
        if np.max(np.abs(hi - lo)) < 1e-15 * (1.0 + np.max(np.abs(u))):
            break
    nr = ea + 4.0 * beta * u / x_safe - 3.0 * k4 * (u**2)
    return u, nr, True


def solve_symbiotic_bvp(
    rho_fn: Any,
    rho_bg: float,
    eps: float,
    atilde: float,
    beta: float,
    k4: float = 0.0,
    x_min: float = 1e-4,
    x_max: float = 15.0,
    n_grid: int = 380,
    prev_sol: Any = None,
    use_log_y: bool = True,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Solve the 1st-order spherical BVP (u = ln y or y, I) with analytic Jacobian."""
    ea = eps * atilde
    y_bg = rho_bg ** (-0.5)
    m_bg = math.sqrt(2.0 / (ea * y_bg**3))

    if prev_sol is None:
        x1 = np.geomspace(x_min, 0.5, n_grid // 4)
        x2 = np.linspace(0.5, 1.8, n_grid // 2)[1:]
        x3 = np.geomspace(1.8, x_max, n_grid // 4)[1:]
        x_mesh = np.concatenate([x1, x2, x3])
        rho_init = rho_fn(x_mesh)
        rho0_est = float(rho_init[0])
        if rho0_est > 2.0 * rho_bg:
            y_in = rho0_est ** (-0.5)
            dy = y_bg - y_in
            y_init = np.where(
                x_mesh < 1.0,
                y_in + 0.5 * dy * (x_mesh**2),
                y_bg - 0.5 * dy * np.exp(-m_bg * np.maximum(x_mesh - 1.0, 0.0)) / np.maximum(x_mesh, 1.0),
            )
            yp_init = np.where(
                x_mesh < 1.0,
                dy * x_mesh,
                0.5
                * dy
                * (m_bg + 1.0 / np.maximum(x_mesh, 1.0))
                * np.exp(-m_bg * np.maximum(x_mesh - 1.0, 0.0))
                / np.maximum(x_mesh, 1.0),
            )
            I_init = ea * (x_mesh**2) * yp_init
        else:
            y_init = rho_init ** (-0.5)
            I_init = np.zeros_like(x_mesh)
        u_init = np.log(y_init) if use_log_y else y_init
        Y_guess = np.vstack([u_init, I_init])
    else:
        x_mesh = prev_sol.x
        Y_guess = prev_sol.y

    def ode(x: np.ndarray, Y: np.ndarray) -> np.ndarray:
        u_val, I_val = Y[0], Y[1]
        y_val = np.exp(np.clip(u_val, -30.0, 30.0)) if use_log_y else np.maximum(u_val, 1e-12)
        yp, _, ok = solve_cubic_yp(x, I_val, eps, atilde, beta, k4=k4)
        if not ok:
            yp = np.where(np.isfinite(yp), yp, 1e3 * np.sign(I_val + 1e-30))
        dI = (x**2) * (rho_fn(x) - 1.0 / (y_val**2))
        du = yp / y_val if use_log_y else yp
        return np.vstack([du, dI])

    def fun_jac(x: np.ndarray, Y: np.ndarray) -> np.ndarray:
        u_val, I_val = Y[0], Y[1]
        y_val = np.exp(np.clip(u_val, -30.0, 30.0)) if use_log_y else np.maximum(u_val, 1e-12)
        yp, Nr_val, ok = solve_cubic_yp(x, I_val, eps, atilde, beta, k4=k4)
        Nr_safe = np.where(ok & np.isfinite(Nr_val) & (Nr_val > 1e-12), Nr_val, 1e-12)
        yp_safe = np.where(ok & np.isfinite(yp), yp, 0.0)
        J = np.zeros((2, 2, len(x)))
        if use_log_y:
            J[0, 0] = -yp_safe / y_val
            J[0, 1] = 1.0 / ((x**2) * Nr_safe * y_val)
            J[1, 0] = 2.0 * (x**2) / (y_val**2)
        else:
            J[0, 0] = 0.0
            J[0, 1] = 1.0 / ((x**2) * Nr_safe)
            J[1, 0] = 2.0 * (x**2) / (y_val**3)
        return J

    def bc(Ya: np.ndarray, Yb: np.ndarray) -> np.ndarray:
        y0 = math.exp(max(min(float(Ya[0]), 30.0), -30.0)) if use_log_y else max(float(Ya[0]), 1e-12)
        rho0 = float(rho_fn(np.array([x_min]))[0])
        I0_target = (rho0 - 1.0 / (y0**2)) * (x_min**3) / 3.0
        yb = math.exp(max(min(float(Yb[0]), 30.0), -30.0)) if use_log_y else max(float(Yb[0]), 1e-12)
        yp_b_arr, _, ok = solve_cubic_yp(
            np.array([x_max]), np.array([float(Yb[1])]), eps, atilde, beta, k4=k4
        )
        yp_b = float(yp_b_arr[0]) if ok else 1e6
        bc_right = yp_b + (m_bg + 1.0 / x_max) * (yb - y_bg)
        return np.array([float(Ya[1]) - I0_target, bc_right])

    try:
        sol = solve_bvp(ode, bc, x_mesh, Y_guess, fun_jac=fun_jac, tol=tol, max_nodes=14000)
    except (OverflowError, ValueError, FloatingPointError) as exc:
        return {"success": False, "message": f"Solver exception: {exc}", "sol": None}
    if not sol.success:
        return {"success": False, "message": sol.message, "sol": None}

    x = sol.x
    y = np.exp(sol.y[0]) if use_log_y else sol.y[0]
    I_val = sol.y[1]
    yp, Nr, ok = solve_cubic_yp(x, I_val, eps, atilde, beta, k4=k4)
    if not ok or not np.all(np.isfinite(yp)):
        return {"success": False, "message": "Real-branch discriminant/fold breakdown", "sol": None}
    if np.any(Nr <= 0.0):
        return {"success": False, "message": "Tricomi radial collapse Nr <= 0", "sol": None}

    source = rho_fn(x) - 1.0 / (y**2)
    ypp = (source - (2.0 * ea / x) * yp - (2.0 * beta / x**2) * (yp**2) + (2.0 * k4 / x) * (yp**3)) / Nr
    ypp[0] = float(yp[0] / x[0])

    Box_y = ypp + 2.0 * yp / x
    Gtt = ea - k4 * (yp**2) + 2.0 * beta * Box_y
    Nth = ea - k4 * (yp**2) + 2.0 * beta * (ypp + yp / x)
    cr2 = Nr / Gtt
    cth2 = Nth / Gtt

    # Un-clamped algebraic identity check on BVP grid & non-tautological conservation/ODE residuals
    trace_res = np.abs((cr2 + 2.0 * cth2) - (2.0 + (ea - 3.0 * k4 * yp**2) / Gtt))
    Delta = (ea * x) ** 2 + 8.0 * beta * I_val / x
    Delta_over_x2 = Delta / (x**2)

    # Non-tautological first-integral conservation residual:
    # Evaluate ONLY the continuous BVP scalar profile y(x) and its derivative y'(x) from sol.sol
    # on an independent dense grid (refined around x=1), compute int_0^x s^2 (rho(s) - 1/y(s)^2) ds
    # from scratch via spline antiderivative, and compare against F(x, y'(x)) without using I_val!
    x_q1 = np.geomspace(float(x[0]), 0.65, 350)
    x_q2 = np.linspace(0.65, 1.45, 900)[1:]
    x_q3 = np.geomspace(1.45, float(x[-1]), 350)[1:]
    x_q = np.concatenate([x_q1, x_q2, x_q3])
    if use_log_y:
        u_q = sol.sol(x_q)[0]
        du_q = sol.sol(x_q, 1)[0]
        y_q = np.exp(u_q)
        yp_q = y_q * du_q
    else:
        y_q = sol.sol(x_q)[0]
        yp_q = sol.sol(x_q, 1)[0]
    src_q = rho_fn(x_q) - 1.0 / (y_q**2)
    I_origin = (float(src_q[0]) * (float(x_q[0]) ** 3)) / 3.0
    I_quad = I_origin + CubicSpline(x_q, (x_q**2) * src_q).antiderivative()(x_q)
    F_indep = ea * (x_q**2) * yp_q + 2.0 * beta * x_q * (yp_q**2) - k4 * (x_q**2) * (yp_q**3)
    I_scale = max(1.0, float(np.max(np.abs(I_quad))))
    first_int_res = float(np.max(np.abs(F_indep[1:-1] - I_quad[1:-1])) / I_scale)

    # Non-tautological 2nd-order ODE residual using independent cubic-spline derivative of yp(x)
    ypp_indep = CubicSpline(x, yp)(x, 1)
    ode2_lhs = Nr * ypp_indep + (2.0 * ea / x) * yp + (2.0 * beta / x**2) * (yp**2) - (2.0 * k4 / x) * (yp**3)
    ode2_res = float(np.max(np.abs(ode2_lhs[2:-2] - source[2:-2])))

    # Non-tautological origin acoustic values using independent spline derivative ypp_indep[0]
    Box_y_origin_indep = float(ypp_indep[0] + 2.0 * yp[0] / x[0])
    Gtt_origin_indep = float(ea - k4 * (yp[0] ** 2) + 2.0 * beta * Box_y_origin_indep)
    cr2_origin_indep = float(Nr[0] / Gtt_origin_indep)

    return {
        "success": True,
        "sol": sol,
        "x": x,
        "y": y,
        "yp": yp,
        "ypp": ypp,
        "I": I_val,
        "Delta": Delta,
        "Gtt": Gtt,
        "Nr": Nr,
        "Nth": Nth,
        "cr2": cr2,
        "cth2": cth2,
        "y0": float(y[0]),
        "min_Delta": float(np.min(Delta)),
        "min_Delta_over_x2": float(np.min(Delta_over_x2)),
        "min_Gtt": float(np.min(Gtt)),
        "x_min_Gtt": float(x[int(np.argmin(Gtt))]),
        "min_Nr": float(np.min(Nr)),
        "x_min_Nr": float(x[int(np.argmin(Nr))]),
        "min_Nth": float(np.min(Nth)),
        "min_cr2": float(np.min(cr2)),
        "max_cr2": float(np.max(cr2)),
        "x_max_cr2": float(x[int(np.argmax(cr2))]),
        "min_cth2": float(np.min(cth2)),
        "max_cth2": float(np.max(cth2)),
        "cr2_origin": float(cr2[0]),
        "cth2_origin": float(cth2[0]),
        "Gtt_origin": float(Gtt[0]),
        "Gtt_origin_indep": Gtt_origin_indep,
        "cr2_origin_indep": cr2_origin_indep,
        "max_trace_residual": float(np.max(trace_res)),
        "first_integral_residual": first_int_res,
        "ode2_residual": ode2_res,
        "max_rms_bvp_res": float(np.max(sol.rms_residuals)),
    }


def shooting_cross_check(
    rho_fn: Any,
    rho_bg: float,
    eps: float,
    atilde: float,
    beta: float,
    x_min: float = 1e-4,
    x_max: float = 3.5,
    bvp_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Independent IVP shooting cross-check (DOP853 vs Radau) against solve_bvp on [x_min, x_max]."""
    if bvp_ref is None:
        bvp_ref = solve_symbiotic_bvp(rho_fn, rho_bg, eps, atilde, beta, x_min=x_min, x_max=x_max)
    assert bvp_ref["success"], "BVP reference failed on shooting domain"
    y0_bvp = bvp_ref["y0"]
    ea = eps * atilde
    y_bg = rho_bg ** (-0.5)
    m_bg = math.sqrt(2.0 / (ea * y_bg**3))

    def rhs(x: float, state: np.ndarray) -> np.ndarray:
        u_val, I_val = float(state[0]), float(state[1])
        y_val = math.exp(max(min(u_val, 30.0), -30.0))
        Delta = (ea * x) ** 2 + 8.0 * beta * I_val / x
        if Delta < 0.0:
            raise ValueError("Discriminant negative during shooting")
        yp = (-ea * x + math.sqrt(Delta)) / (4.0 * beta) if beta > 0 else I_val / (ea * x**2)
        dI = (x**2) * (float(rho_fn(np.array([x]))[0]) - 1.0 / (y_val**2))
        return np.array([yp / y_val, dI])

    def shoot_residual(log_y0: float, method: str) -> float:
        y0 = math.exp(log_y0)
        rho0 = float(rho_fn(np.array([x_min]))[0])
        I0 = (rho0 - 1.0 / (y0**2)) * (x_min**3) / 3.0
        try:
            ivp = solve_ivp(
                rhs,
                (x_min, x_max),
                np.array([log_y0, I0]),
                method=method,
                rtol=1e-12,
                atol=1e-14,
            )
        except ValueError:
            return -1e6
        if not ivp.success:
            return -1e6
        yb = math.exp(float(ivp.y[0, -1]))
        Ib = float(ivp.y[1, -1])
        Delta_b = (ea * x_max) ** 2 + 8.0 * beta * Ib / x_max
        if Delta_b < 0.0:
            return -1e6
        yp_b = (-ea * x_max + math.sqrt(Delta_b)) / (4.0 * beta) if beta > 0 else Ib / (ea * x_max**2)
        return yp_b + (m_bg + 1.0 / x_max) * (yb - y_bg)

    lu0 = math.log(y0_bvp)
    span = 1e-6
    r_lo = shoot_residual(lu0 - span, "DOP853")
    r_hi = shoot_residual(lu0 + span, "DOP853")
    while r_lo * r_hi > 0 and span < 5e-2:
        span *= 2.0
        r_lo = shoot_residual(lu0 - span, "DOP853")
        r_hi = shoot_residual(lu0 + span, "DOP853")
    assert r_lo * r_hi <= 0, f"Shooting failed to bracket root around log_y0={lu0}"

    lu_dop = brentq(lambda lu: shoot_residual(lu, "DOP853"), lu0 - span, lu0 + span, xtol=1e-13, rtol=1e-13)
    lu_rad = brentq(lambda lu: shoot_residual(lu, "Radau"), lu0 - span, lu0 + span, xtol=1e-13, rtol=1e-13)
    y0_dop = math.exp(lu_dop)
    y0_rad = math.exp(lu_rad)

    # Also compare full profile L_inf error at dense evaluation nodes
    x_eval = np.linspace(0.05, x_max, 80)
    rho0 = float(rho_fn(np.array([x_min]))[0])
    I0_dop = (rho0 - 1.0 / (y0_dop**2)) * (x_min**3) / 3.0
    ivp_dop = solve_ivp(rhs, (x_min, x_max), np.array([lu_dop, I0_dop]), method="DOP853", t_eval=x_eval, rtol=1e-12, atol=1e-14)
    ivp_rad = solve_ivp(rhs, (x_min, x_max), np.array([lu_rad, (rho0 - 1.0 / (y0_rad**2)) * (x_min**3) / 3.0]), method="Radau", t_eval=x_eval, rtol=1e-12, atol=1e-14)
    y_bvp_eval = np.exp(bvp_ref["sol"].sol(x_eval)[0])
    y_dop_eval = np.exp(ivp_dop.y[0])
    y_rad_eval = np.exp(ivp_rad.y[0])

    return {
        "x_max_domain": x_max,
        "y0_bvp": y0_bvp,
        "y0_dop853": y0_dop,
        "y0_radau": y0_rad,
        "bvp_vs_dop853_y0_diff": abs(y0_bvp - y0_dop),
        "bvp_vs_radau_y0_diff": abs(y0_bvp - y0_rad),
        "dop853_vs_radau_y0_diff": abs(y0_dop - y0_rad),
        "profile_linf_bvp_vs_dop853": float(np.max(np.abs(y_bvp_eval - y_dop_eval))),
        "profile_linf_dop853_vs_radau": float(np.max(np.abs(y_dop_eval - y_rad_eval))),
    }


def find_void_thresholds(
    rho_fn: Any,
    rho_bg: float,
    rho_in: float,
    eps: float,
    atilde: float,
    x_max: float = 15.0,
) -> dict[str, Any]:
    """Compute exact real-branch beta_Delta_max, global inner-wall beta_ghost_wall,
    and void-center 8/9 analytic ghost ratio for a given void density profile.
    """
    # Step upward in beta with adaptive step to bracket ghost onset and real-branch failure
    prev_sol = None
    cur_b = 0.0
    cur_res = solve_symbiotic_bvp(rho_fn, rho_bg, eps, atilde, 0.0, x_max=x_max)
    assert cur_res["success"]
    prev_sol = cur_res["sol"]

    b_last_ghost_free = 0.0
    sol_last_ghost_free = prev_sol
    b_first_ghost = None

    step = 0.0025
    while cur_b < 0.35 and step > 2e-6:
        nxt = solve_symbiotic_bvp(rho_fn, rho_bg, eps, atilde, cur_b + step, prev_sol=prev_sol, x_max=x_max)
        if nxt["success"]:
            cur_b += step
            prev_sol = nxt["sol"]
            cur_res = nxt
            if nxt["min_Gtt"] > 0.0 and b_first_ghost is None:
                b_last_ghost_free = cur_b
                sol_last_ghost_free = nxt["sol"]
            elif nxt["min_Gtt"] <= 0.0 and b_first_ghost is None:
                b_first_ghost = cur_b
        else:
            step *= 0.5

    beta_delta_max = cur_b

    # Bisect exact wall ghost onset min_Gtt == 0
    assert b_first_ghost is not None, "Void never crossed Gtt = 0 before branch loss"
    lo_g, hi_g = b_last_ghost_free, b_first_ghost
    seed_g = sol_last_ghost_free
    for _ in range(26):
        mid = 0.5 * (lo_g + hi_g)
        rm = solve_symbiotic_bvp(rho_fn, rho_bg, eps, atilde, mid, prev_sol=seed_g, x_max=x_max)
        if rm["success"] and rm["min_Gtt"] > 0.0:
            lo_g = mid
            seed_g = rm["sol"]
        else:
            hi_g = mid
    beta_ghost_wall = 0.5 * (lo_g + hi_g)
    res_at_ghost = solve_symbiotic_bvp(rho_fn, rho_bg, eps, atilde, lo_g, prev_sol=seed_g, x_max=x_max)
    x_ghost_wall = res_at_ghost["x_min_Gtt"]

    # Local void-center 8/9 ceiling evaluated at y0(beta_ghost_wall)
    S0_at_ghost = 1.0 / (res_at_ghost["y0"] ** 2) - rho_in
    beta_delta_center_est = 3.0 * ((eps * atilde) ** 2) / (8.0 * S0_at_ghost)
    beta_ghost_center_8_9 = (8.0 / 9.0) * beta_delta_center_est

    # Pure Vainshtein thresholds (shift-symmetric and norm-matched)
    beta_V_shift = 3.0 * (eps**2) / (8.0 * (rho_bg - rho_in))
    beta_V_norm = (atilde**2) * beta_V_shift

    return {
        "beta_V_shift": beta_V_shift,
        "beta_V_norm": beta_V_norm,
        "beta_ghost_wall": beta_ghost_wall,
        "x_ghost_wall": x_ghost_wall,
        "beta_ghost_center_8_9_est": beta_ghost_center_8_9,
        "beta_delta_max_real": beta_delta_max,
        "ghost_wall_over_delta_max": beta_ghost_wall / beta_delta_max,
        "total_real_widening_vs_shift": beta_delta_max / beta_V_shift,
        "dynamical_real_widening_vs_norm": beta_delta_max / beta_V_norm,
        "dynamical_ghost_free_widening_vs_norm": beta_ghost_wall / beta_V_norm,
        "Gtt_origin_at_wall_ghost": res_at_ghost["Gtt_origin"],
        "cr2_origin_at_wall_ghost": res_at_ghost["cr2_origin"],
    }


def main() -> int:
    enforce_thread_caps(max_threads=2)
    t0 = time.perf_counter()

    eps_v, at_v, rho_bg_v, delta_v = 0.1, 2.0, 1.0, -0.7
    rho_in_v = rho_bg_v * (1.0 + delta_v)
    void_rho = lambda x: smooth_tophat(x, rho_in_v, rho_bg_v, w=0.05)
    hsw_rho = lambda x: hsw_compensated_void(x, delta_v, rho_bg_v, alpha_v=2.0, beta_v=8.0)

    # =========================================================================
    # 1. BENCHMARK VOID SWEEP, THRESHOLDS, & EXACT ORIGIN VERIFICATION
    # =========================================================================
    with stage_timeout(120, label="void_benchmark_and_phase_diagram"):
        void_thresholds = find_void_thresholds(void_rho, rho_bg_v, rho_in_v, eps_v, at_v, x_max=15.0)

        # Fine beta sweep for Table & Figure 1
        beta_sweep_grid = [0.0, 0.002, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.037, 0.040, 0.045, 0.050, 0.052]
        void_sweep = []
        prev = None
        for b in beta_sweep_grid:
            r = solve_symbiotic_bvp(void_rho, rho_bg_v, eps_v, at_v, b, prev_sol=prev, x_max=15.0)
            assert r["success"], f"Void sweep failed at beta={b}"
            prev = r["sol"]
            void_sweep.append({
                "beta": b,
                "y0": r["y0"],
                "min_Delta_over_x2": r["min_Delta_over_x2"],
                "min_Gtt": r["min_Gtt"],
                "x_min_Gtt": r["x_min_Gtt"],
                "Gtt_origin": r["Gtt_origin"],
                "cr2_origin": r["cr2_origin"],
                "max_cr2": r["max_cr2"],
                "max_cth2": r["max_cth2"],
                "min_cth2": r["min_cth2"],
                "max_trace_residual": r["max_trace_residual"],
                "first_integral_residual": r["first_integral_residual"],
                "max_rms_bvp_res": r["max_rms_bvp_res"],
            })

        res_void_cham = solve_symbiotic_bvp(void_rho, rho_bg_v, eps_v, at_v, 0.0, x_max=15.0)
        res_void_mid = solve_symbiotic_bvp(void_rho, rho_bg_v, eps_v, at_v, 0.025, x_max=15.0)
        res_void_near_ghost = solve_symbiotic_bvp(void_rho, rho_bg_v, eps_v, at_v, 0.035, x_max=15.0)

        # Non-tautological Theorem 2 origin verification at beta = 0.025 using independent spline ypp_indep[0]
        S0_mid = 1.0 / (res_void_mid["y0"] ** 2) - rho_in_v
        D0_mid = (3.0 * eps_v * at_v) ** 2 - 24.0 * 0.025 * S0_mid
        Gtt0_th2 = 0.5 * (math.sqrt(D0_mid) - eps_v * at_v)
        cr2_0_th2 = (2.0 * math.sqrt(D0_mid)) / (3.0 * (math.sqrt(D0_mid) - eps_v * at_v))
        Gtt0_err = abs(res_void_mid["Gtt_origin_indep"] - Gtt0_th2)
        cr2_0_err = abs(res_void_mid["cr2_origin_indep"] - cr2_0_th2)

        # Multi-depth void phase diagram (delta in [-0.9, -0.3]) for Figure 1
        delta_phase = []
        for d_val in (-0.30, -0.45, -0.60, -0.70, -0.80, -0.90):
            ri = rho_bg_v * (1.0 + d_val)
            rf = lambda x, ri_loc=ri: smooth_tophat(x, ri_loc, rho_bg_v, w=0.05)
            th = find_void_thresholds(rf, rho_bg_v, ri, eps_v, at_v, x_max=15.0)
            th["delta"] = d_val
            delta_phase.append(th)

        # HSW compensated void at beta = 0.025 and pure Chameleon control
        res_hsw_cham = solve_symbiotic_bvp(hsw_rho, rho_bg_v, eps_v, at_v, 0.0, x_max=15.0)
        res_hsw_mid = solve_symbiotic_bvp(hsw_rho, rho_bg_v, eps_v, at_v, 0.025, x_max=15.0)

    # =========================================================================
    # 2. BENCHMARK SYMBIOTIC HALO + PURE CHAMELEON CONTROL
    # =========================================================================
    with stage_timeout(90, label="halo_benchmark"):
        rho_in_h, rho_bg_h, eps_h, at_h, beta_h = 300.0, 3e-4, 1.5, 2.0, 0.5
        halo_rho = lambda x: smooth_tophat(x, rho_in_h, rho_bg_h, w=0.05)

        prev_h = None
        for e_step in (2.5, 2.0, eps_h):
            rh0 = solve_symbiotic_bvp(halo_rho, rho_bg_h, e_step, at_h, 0.0, prev_sol=prev_h, x_max=20.0)
            assert rh0["success"], f"Halo eps homotopy failed at eps={e_step}"
            prev_h = rh0["sol"]
        res_halo_cham = rh0

        for b_step in (0.005, 0.02, 0.08, 0.25, beta_h):
            rh = solve_symbiotic_bvp(halo_rho, rho_bg_h, eps_h, at_h, b_step, prev_sol=prev_h, x_max=20.0)
            assert rh["success"], f"Halo beta homotopy failed at beta={b_step}"
            prev_h = rh["sol"]
        res_halo_sym = rh

    # =========================================================================
    # 3. DUAL-SOLVER CROSS-CHECKS (solve_bvp vs DOP853 vs Radau shooting)
    # =========================================================================
    with stage_timeout(90, label="dual_solver_crosschecks"):
        xcheck_void = shooting_cross_check(void_rho, rho_bg_v, eps_v, at_v, 0.025, x_max=3.5)
        xcheck_hsw = shooting_cross_check(hsw_rho, rho_bg_v, eps_v, at_v, 0.025, x_max=3.5)

        # Halo shooting cross-check on x in [1e-4, 4.0] (using BVP solution on identical domain)
        prev_hs = None
        for e_step in (2.5, 2.0, eps_h):
            rh_s0 = solve_symbiotic_bvp(halo_rho, rho_bg_h, e_step, at_h, 0.0, prev_sol=prev_hs, x_max=4.0)
            assert rh_s0["success"]
            prev_hs = rh_s0["sol"]
        for b_step in (0.01, 0.05, 0.2, beta_h):
            rh_s = solve_symbiotic_bvp(halo_rho, rho_bg_h, eps_h, at_h, b_step, prev_sol=prev_hs, x_max=4.0)
            assert rh_s["success"]
            prev_hs = rh_s["sol"]
        xcheck_halo = shooting_cross_check(halo_rho, rho_bg_h, eps_h, at_h, beta_h, x_max=4.0, bvp_ref=rh_s)

    # =========================================================================
    # 4. EXPORT COMPACT PROFILES FOR STAGE 4 FIGURES & SUMMARY JSON
    # =========================================================================
    x_plot = np.linspace(0.01, 3.0, 240)

    def sample_profile(res: dict[str, Any], x_q: np.ndarray) -> dict[str, list[float]]:
        return {
            "x": [float(v) for v in x_q],
            "y": [float(v) for v in np.interp(x_q, res["x"], res["y"])],
            "yp": [float(v) for v in np.interp(x_q, res["x"], res["yp"])],
            "Gtt": [float(v) for v in np.interp(x_q, res["x"], res["Gtt"])],
            "Nr": [float(v) for v in np.interp(x_q, res["x"], res["Nr"])],
            "Nth": [float(v) for v in np.interp(x_q, res["x"], res["Nth"])],
            "cr2": [float(v) for v in np.interp(x_q, res["x"], res["cr2"])],
            "cth2": [float(v) for v in np.interp(x_q, res["x"], res["cth2"])],
        }

    elapsed = time.perf_counter() - t0
    out = {
        "stage": "02_solve",
        "runtime_seconds": round(elapsed, 3),
        "void_benchmark_delta_neg0p7": {
            "parameters": {"eps": eps_v, "atilde": at_v, "rho_bg": rho_bg_v, "delta": delta_v, "w": 0.05},
            "thresholds": void_thresholds,
            "beta_0p025_summary": {
                "y0": res_void_mid["y0"],
                "Gtt_origin": res_void_mid["Gtt_origin"],
                "Gtt_origin_th2_analytic": Gtt0_th2,
                "Gtt_origin_abs_err": Gtt0_err,
                "cr2_origin": res_void_mid["cr2_origin"],
                "cr2_origin_th2_analytic": cr2_0_th2,
                "cr2_origin_abs_err": cr2_0_err,
                "max_cr2": res_void_mid["max_cr2"],
                "x_max_cr2": res_void_mid["x_max_cr2"],
                "max_cth2": res_void_mid["max_cth2"],
                "min_Gtt": res_void_mid["min_Gtt"],
                "x_min_Gtt": res_void_mid["x_min_Gtt"],
                "max_trace_residual": res_void_mid["max_trace_residual"],
                "first_integral_residual": res_void_mid["first_integral_residual"],
                "ode2_residual": res_void_mid["ode2_residual"],
                "max_rms_bvp_res": res_void_mid["max_rms_bvp_res"],
            },
            "void_100pct_superluminal_all_positive_beta": all(
                (r["max_cr2"] > 1.0 or r["max_cth2"] > 1.0)
                for r in void_sweep
                if r["beta"] > 0.0 and r["min_Gtt"] > 0.0
            ),
            "beta_sweep": void_sweep,
            "delta_phase_diagram": delta_phase,
        },
        "halo_benchmark": {
            "parameters": {"eps": eps_h, "atilde": at_h, "rho_in": rho_in_h, "rho_bg": rho_bg_h, "beta": beta_h, "w": 0.05},
            "symbiotic_k4_0": {
                "y0": res_halo_sym["y0"],
                "min_Gtt": res_halo_sym["min_Gtt"],
                "min_Nr": res_halo_sym["min_Nr"],
                "min_Nth": res_halo_sym["min_Nth"],
                "min_cr2": res_halo_sym["min_cr2"],
                "max_cr2": res_halo_sym["max_cr2"],
                "x_max_cr2": res_halo_sym["x_max_cr2"],
                "min_cth2": res_halo_sym["min_cth2"],
                "max_cth2": res_halo_sym["max_cth2"],
                "max_trace_residual": res_halo_sym["max_trace_residual"],
                "first_integral_residual": res_halo_sym["first_integral_residual"],
                "ode2_residual": res_halo_sym["ode2_residual"],
                "max_rms_bvp_res": res_halo_sym["max_rms_bvp_res"],
            },
        },
        "matched_pure_chameleon_controls": {
            "void_tophat_beta0": {
                "y0": res_void_cham["y0"],
                "min_cr2": res_void_cham["min_cr2"],
                "max_cr2": res_void_cham["max_cr2"],
                "min_cth2": res_void_cham["min_cth2"],
                "max_cth2": res_void_cham["max_cth2"],
                "min_Gtt": res_void_cham["min_Gtt"],
                "max_trace_residual": res_void_cham["max_trace_residual"],
            },
            "void_hsw_beta0": {
                "y0": res_hsw_cham["y0"],
                "min_cr2": res_hsw_cham["min_cr2"],
                "max_cr2": res_hsw_cham["max_cr2"],
                "max_cth2": res_hsw_cham["max_cth2"],
                "max_trace_residual": res_hsw_cham["max_trace_residual"],
            },
            "halo_beta0": {
                "y0": res_halo_cham["y0"],
                "min_cr2": res_halo_cham["min_cr2"],
                "max_cr2": res_halo_cham["max_cr2"],
                "min_cth2": res_halo_cham["min_cth2"],
                "max_cth2": res_halo_cham["max_cth2"],
                "max_trace_residual": res_halo_cham["max_trace_residual"],
            },
        },
        "solver_cross_checks": {
            "void_tophat_beta0p025": xcheck_void,
            "void_hsw_beta0p025": xcheck_hsw,
            "halo_beta0p5": xcheck_halo,
        },
        "plot_profiles": {
            "void_beta0_cham": sample_profile(res_void_cham, x_plot),
            "void_beta0p025": sample_profile(res_void_mid, x_plot),
            "void_beta0p035": sample_profile(res_void_near_ghost, x_plot),
            "hsw_beta0p025": sample_profile(res_hsw_mid, x_plot),
            "halo_beta0p5_k4_0": sample_profile(res_halo_sym, x_plot),
        },
    }

    out_path = OUT_DIR / "02_solve.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Stage 2 (02_solve.py) completed in {elapsed:.2f}s -> {out_path.name}")
    print(f"  Void delta=-0.7: beta_Delta_max={void_thresholds['beta_delta_max_real']:.6f}, beta_ghost_wall={void_thresholds['beta_ghost_wall']:.6f} ({void_thresholds['ghost_wall_over_delta_max']:.4f}) at x={void_thresholds['x_ghost_wall']:.4f}")
    print(f"  Widening split: total={void_thresholds['total_real_widening_vs_shift']:.3f}x = 4x norm * {void_thresholds['dynamical_real_widening_vs_norm']:.3f}x real -> {void_thresholds['dynamical_ghost_free_widening_vs_norm']:.3f}x ghost-free")
    print(f"  Origin Theorem 2 err: Gtt={Gtt0_err:.3e}, cr2={cr2_0_err:.3e}; trace_res={res_void_mid['max_trace_residual']:.3e}")
    print(f"  Dual-solver max diff (y0): void={xcheck_void['bvp_vs_dop853_y0_diff']:.3e} (DOP/Rad={xcheck_void['dop853_vs_radau_y0_diff']:.3e}), HSW={xcheck_hsw['bvp_vs_dop853_y0_diff']:.3e}, halo={xcheck_halo['bvp_vs_dop853_y0_diff']:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
