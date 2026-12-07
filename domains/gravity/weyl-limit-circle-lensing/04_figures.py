#!/usr/bin/env python3
"""Stage 4: Publication-Grade 300-DPI Figures for Stream ws_15_weyl_limit_circle_lensing.

Generates four two-panel 300-DPI figures from verified JSON outputs with >= 10pt serif
typography, colorblind-safe academic palettes, zero internal lab codes, zero Unicode
em-dashes, and zero overlapping labels:
  - figures/fig1_weyl_extensions_dispersion_and_pde.png
  - figures/fig2_repulsive_core_universality_and_crossover.png
  - figures/fig3_attractive_resonance_and_tachyonic_wall.png
  - figures/fig4_3d_spherical_dilution_and_detector_snr.png
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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

enforce_thread_caps()

FIG_DIR = HERE_DIR / "figures"

# Colorblind-safe academic palette (Okabe-Ito / Tol high-contrast)
NAVY = "#1B365D"
CRIMSON = "#B8293D"
TEAL = "#0E7C7B"
AMBER = "#D97706"
PURPLE = "#6D28D9"
FOREST = "#15803D"
SLATE = "#475569"
SOFT_TEAL = "#E6F6F5"
SOFT_RED = "#FDECEC"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
            "mathtext.fontset": "stix",
            "font.size": 10.5,
            "axes.titlesize": 11.4,
            "axes.labelsize": 10.8,
            "xtick.labelsize": 10.0,
            "ytick.labelsize": 10.0,
            "legend.fontsize": 10.0,
            "axes.linewidth": 0.95,
            "grid.linewidth": 0.55,
            "grid.alpha": 0.30,
            "savefig.dpi": 300,
            "figure.dpi": 150,
        }
    )


def make_fig1(d2: dict[str, Any]) -> Path:
    """Fig 1: (a) U(1) Weyl self-adjoint phase dispersion; (b) 1+1D Darboux-FEM PDE stability."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"wspace": 0.27})

    # Panel (a): Anomalous s-wave phase dispersion across kappa
    f1 = d2["figure1_dispersion_curves_x0p10"]
    w_arr = np.array(f1["omega_grid"])
    curves = f1["delta_extra_rad_by_kappa"]

    specs = [
        ("kappa_0_Friedrichs", r"$\kappa = 0$ (Friedrichs)", NAVY, "-", 2.2),
        ("kappa_0p25", r"$\kappa = 0.25$ (stable)", TEAL, "-", 2.1),
        ("kappa_1p0", r"$\kappa = 1.0$ (stable)", FOREST, "-.", 2.1),
        ("kappa_inf_KvN", r"$\kappa = \infty$ (Krein-von Neumann)", PURPLE, "--", 2.0),
        ("kappa_neg0p5", r"$\kappa = -0.5$ (tachyonic)", CRIMSON, ":", 2.3),
    ]
    for key, lbl, col, ls, lw in specs:
        ax1.plot(w_arr, curves[key], label=lbl, color=col, linestyle=ls, linewidth=lw)

    # Overlay dual-solver ODE benchmark markers at omega = 1.2
    bench = d2["scattering_dual_solver_summary"]["benchmark_slice_x0p10_w1p2"]
    target_kappas = {0.0: NAVY, 0.25: TEAL, 1.0: FOREST, "inf": PURPLE, -0.5: CRIMSON}
    first_marker = True
    for row in bench:
        kv = row["kappa"]
        if kv in target_kappas:
            ax1.scatter(
                [1.2],
                [row["delta_extra_rad"]],
                color=target_kappas[kv],
                edgecolor="white",
                s=46,
                zorder=6,
                label="DOP853 / Radau ODE" if first_marker else None,
            )
            first_marker = False

    ax1.set_xscale("log")
    ax1.set_xlim(0.03, 12.0)
    ax1.set_ylim(-3.35, 3.05)
    ax1.axhline(0.0, color=SLATE, linewidth=0.7, alpha=0.5)
    ax1.grid(True, which="both")
    ax1.set_xlabel(r"Dimensionless frequency $\omega$")
    ax1.set_ylabel(r"Extra s-wave phase shift $\Delta\delta_0(\omega; \kappa)$ [rad]")
    ax1.set_title(r"(a) Anomalous $U(1)$ Phase Dispersion ($x = 0.10, \nu_0 = 0.8062$)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.93, ncol=1)

    # Panel (b): 1+1D Darboux-renormalized Crank-Nicolson PDE time evolution
    pde_runs = d2["hyperbolic_1p1d_pde_verification"]["runs"]
    pde_styles = {
        "0.0": ("bounded", NAVY, "-", 2.2),
        "1.0": ("bounded", FOREST, "-.", 2.0),
        "inf": ("bounded", PURPLE, "--", 1.9),
        "-0.25": ("tachyonic", AMBER, "-", 2.1),
        "-0.5": ("tachyonic", CRIMSON, "-", 2.2),
        "-1.0": ("tachyonic", "#7C2D12", "-", 2.0),
    }
    ax2.axhspan(-0.15, 0.25, color=SOFT_TEAL, alpha=0.65, zorder=0)
    first_analytic = True
    for run in pde_runs:
        kl = run["kappa_label"]
        if kl not in pde_styles:
            continue
        tag, col, ls, lw = pde_styles[kl]
        if kl == "inf":
            lbl = r"$\kappa = \infty$ (bounded)"
        elif kl == "0.0":
            lbl = r"$\kappa = 0$ (bounded)"
        elif run["kappa_is_negative"]:
            q_ex = run["exact_bound_state_q"]
            lbl = rf"$\kappa = {float(kl):.2f}$ ($q_b = {q_ex:.3f}$)"
        else:
            lbl = rf"$\kappa = {kl}$ ({tag})"
        t_tr = np.array(run["t_trace"])
        y_tr = np.array(run["log10_L2_ratio_trace"])
        ax2.plot(t_tr, y_tr, label=lbl, color=col, linestyle=ls, linewidth=lw, zorder=4)
        if run["kappa_is_negative"]:
            q_ex = run["exact_bound_state_q"]
            # Anchor analytic slope exp(q_b * t) to final point to display slope agreement cleanly
            y_an = y_tr[-1] + (q_ex / math.log(10.0)) * (t_tr - t_tr[-1])
            mask_an = t_tr >= 0.35 * t_tr[-1]
            ax2.plot(
                t_tr[mask_an],
                y_an[mask_an],
                color="black",
                linestyle=":",
                linewidth=1.35,
                zorder=5,
                label=r"Exact $\exp(+q_b t)$ slope" if first_analytic else None,
            )
            first_analytic = False

    ax2.set_xlim(0.0, 19.8)
    ax2.set_ylim(-0.35, 9.2)
    ax2.grid(True)
    ax2.set_xlabel(r"Evolution time $t$")
    ax2.set_ylabel(r"$\log_{10}\left(\|\Phi(t)\|_{L^2} / \|\Phi(0)\|_{L^2}\right)$")
    ax2.set_title(r"(b) $1+1\mathrm{D}$ Hyperbolic Wave Stability vs. Tachyonic Pole")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=10.0)

    out_p = FIG_DIR / "fig1_weyl_extensions_dispersion_and_pde.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_p


def make_fig2(d3: dict[str, Any]) -> Path:
    """Fig 2: (a) Universal repulsive-core Friedrichs selection; (b) Limit-circle vs limit-point scaling."""
    kt1 = d3["kt1_repulsive_core_universality"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"wspace": 0.27})

    prof_styles = [
        ("Plummer", "Plummer cavity", PURPLE, "s"),
        ("Burkert", "Burkert-matched", AMBER, "^"),
        ("CIS", "Cored Isothermal", NAVY, "o"),
        ("Quartic", "Quartic flat-core", TEAL, "D"),
    ]

    # Panel (a): kappa_eff(r_c) = c_W * r_c^(2*nu_0) -> 0 across 4 decades of core radius
    for pname, title_lbl, col, mk in prof_styles:
        c_val = kt1["profiles"][pname]["c_W_dop853"]
        lbl = rf"{title_lbl} ($c_W = {c_val:.3f}$)"
        rows = kt1["profiles"][pname]["rows"]
        rc_vals = np.array([r["r_c"] for r in rows])
        kap_vals = np.array([r["kappa_eff"] for r in rows])
        ax1.plot(
            rc_vals,
            kap_vals,
            label=lbl,
            color=col,
            marker=mk,
            markersize=5.5,
            linewidth=1.9,
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(7.5e-5, 0.33)
    ax1.set_ylim(5.0e-8, 0.45)
    ax1.grid(True, which="both")
    ax1.annotate(
        r"Universal Friedrichs UV limit" "\n" r"$\kappa_{\mathrm{eff}}(r_c) = c_W r_c^{2\nu_0} \to 0^+$ ($c_W > 0$)",
        xy=(3.0e-4, 4.0e-7),
        xytext=(2.2e-3, 1.3e-7),
        fontsize=10.0,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": SOFT_TEAL, "edgecolor": TEAL, "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.1},
    )
    ax1.set_xlabel(r"Core regularization radius $r_c$")
    ax1.set_ylabel(r"Effective extension parameter $\kappa_{\mathrm{eff}}(r_c)$")
    ax1.set_title(r"(a) Universal Nonnegative-Core Friedrichs Selection ($x = 0.10$)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94)

    # Panel (b): Low-frequency phase shift scaling: limit-circle (w*r_c)^(2*nu_0) vs limit-point (w*r_c)^2
    lc_plot = [
        ("Plummer", r"$\ell=0, x=0.10$ Plummer ($\propto (\omega r_c)^{1.612}$)", PURPLE, "s", "-"),
        ("CIS", r"$\ell=0, x=0.10$ CIS ($\propto (\omega r_c)^{1.612}$)", NAVY, "o", "-"),
        ("Quartic", r"$\ell=0, x=0.10$ Quartic ($\propto (\omega r_c)^{1.612}$)", TEAL, "D", "-"),
    ]
    for pname, lbl, col, mk, ls in lc_plot:
        rows = kt1["profiles"][pname]["rows"]
        rc_v = np.array([r["r_c"] for r in rows])
        del_ode = np.array([abs(r["delta_extra_ode_rad"]) for r in rows])
        del_th2 = np.array([abs(r["delta_extra_2term_th2_rad"]) for r in rows])
        ax2.plot(rc_v, del_th2, color=col, linestyle=ls, linewidth=1.85, label=lbl)
        ax2.scatter(rc_v, del_ode, color=col, marker=mk, s=34, zorder=5)

    # Matched Weyl limit-point controls
    lp_l0 = kt1["matched_limit_point_l0_x0p25"]["rows"]
    ax2.plot(
        [r["r_c"] for r in lp_l0],
        [abs(r["delta_ode_rad"]) for r in lp_l0],
        color=CRIMSON,
        linestyle="--",
        marker="^",
        markersize=5.5,
        linewidth=2.0,
        label=r"$\ell=0, x=0.25$ Limit-Point ($\propto (\omega r_c)^2$)",
    )
    hl_l1 = kt1["matched_higher_multipoles_x0p10"]["ell_1"]["rows"]
    ax2.plot(
        [r["r_c"] for r in hl_l1],
        [abs(r["delta_ode_rad"]) for r in hl_l1],
        color=AMBER,
        linestyle="-.",
        marker="v",
        markersize=5.5,
        linewidth=2.0,
        label=r"$\ell=1, x=0.10$ Multipole ($\propto (\omega r_c)^2$)",
    )
    hl_l2 = kt1["matched_higher_multipoles_x0p10"]["ell_2"]["rows"]
    ax2.plot(
        [r["r_c"] for r in hl_l2],
        [abs(r["delta_ode_rad"]) for r in hl_l2],
        color=SLATE,
        linestyle=":",
        marker="P",
        markersize=5.5,
        linewidth=1.9,
        label=r"$\ell=2, x=0.10$ Multipole ($\propto (\omega r_c)^2$)",
    )

    contrast_1e4 = kt1["contrast_lc_vs_lp_rc1e4"]
    cis_1e4 = abs(kt1["profiles"]["CIS"]["rows"][0]["delta_extra_ode_rad"])
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(7.5e-5, 0.33)
    ax2.set_ylim(2.0e-10, 35.0)
    ax2.grid(True, which="both")
    ax2.annotate(
        rf"${contrast_1e4:.1f}\times$ CIS limit-circle gain" "\n" r"over $x = 0.25$ at $\omega r_c = 10^{-4}$",
        xy=(1.0e-4, cis_1e4),
        xytext=(2.6e-3, 5.5e-10),
        fontsize=10.0,
        color=CRIMSON,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": SOFT_RED, "edgecolor": CRIMSON, "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.1},
    )
    ax2.set_xlabel(r"Dimensionless core scale $\omega r_c$")
    ax2.set_ylabel(r"Finite-core phase shift $|\Delta\delta_\ell(\omega; r_c)|$ [rad]")
    ax2.set_title(r"(b) Fractional Limit-Circle Scaling vs. Limit-Point Controls")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=10.0)

    out_p = FIG_DIR / "fig2_repulsive_core_universality_and_crossover.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_p


def make_fig3(d3: dict[str, Any]) -> Path:
    """Fig 3: (a) Subcritical attractive-core resonance tuning; (b) Smooth-core 1+1D tachyonic wall."""
    kt2 = d3["kt2_attractive_core_resonance"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"wspace": 0.27})

    tw_by_rc = {w["r_c"]: w for w in kt2["tuning_windows"]}
    # Panel (a): Stable phase shift Delta_delta_0 vs fractional distance below threshold (1 - v/v_crit^(1))
    rc_specs = [
        (1.0e-2, "rc_1e-02", r"\omega r_c = 10^{-2}", NAVY, "-"),
        (1.0e-3, "rc_1e-03", r"\omega r_c = 10^{-3}", TEAL, "-."),
        (1.0e-4, "rc_1e-04", r"\omega r_c = 10^{-4}", PURPLE, "--"),
    ]
    for rc_f, key, rc_tex, col, ls in rc_specs:
        dv_frac = tw_by_rc[rc_f]["lorentzian_delta_v_over_vcrit_for_1rad"]
        exp10 = int(math.floor(math.log10(dv_frac)))
        mant = dv_frac / (10.0**exp10)
        lbl = rf"${rc_tex}$ ($\Delta v / v_{{\mathrm{{crit}}}} = {mant:.2f}\times 10^{{{exp10}}}$)"
        sw = kt2["resonance_sweeps_by_rc"][key]
        v_rat = np.array(sw["v_over_vcrit"])
        del_r = np.array(sw["delta_extra_rad"])
        sub = v_rat < 1.0
        dist_below = 1.0 - v_rat[sub]
        ax1.plot(dist_below, del_r[sub], label=lbl, color=col, linestyle=ls, linewidth=2.2)

    # Mark DOP853/Radau full-ODE checkpoints at zero-energy v_1rad (showing O((omega*r_c)^(2-2*nu0)) effective-range convergence to 1 rad)
    tw = kt2["tuning_windows"]
    ax1.scatter(
        [w["lorentzian_delta_v_over_vcrit_for_1rad"] for w in tw],
        [w["full_ode_dop853_phase_at_v_1rad"] for w in tw],
        color=CRIMSON,
        edgecolor="white",
        s=58,
        zorder=6,
        label=r"Full-ODE phase at zero-energy $v_{1\,\mathrm{rad}}$",
    )
    ax1.axhline(1.0, color=CRIMSON, linestyle=":", linewidth=1.2, alpha=0.8)
    ax1.axhline(math.pi * 0.5 * math.sqrt(2.6), color=SLATE, linestyle="--", linewidth=1.0, alpha=0.75)
    ax1.text(1.2e-2, 2.58, r"Krein-von Neumann ceiling $\pi\nu_0 = 2.533\ \mathrm{rad}$", fontsize=10.0, color=SLATE)

    ax1.set_xscale("log")
    ax1.invert_xaxis()
    ax1.set_xlim(0.95, 1.0e-7)
    ax1.set_ylim(-0.08, 4.35)
    ax1.grid(True, which="both")
    ax1.set_xlabel(r"Fractional distance below threshold $(v_{\mathrm{crit}}^{(1)} - v) / v_{\mathrm{crit}}^{(1)}$")
    ax1.set_ylabel(r"Stable s-wave phase shift $\Delta\delta_0$ [rad]")
    ax1.set_title(r"(a) Zero-Energy Resonance Fine-Tuning ($\propto (\omega r_c)^{2\nu_0}$)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=10.0)

    # Panel (b): Regular-origin smooth-core 1+1D PDE sweep across v = v_crit^(1)
    pde_runs = kt2["smooth_core_1p1d_pde_sweep_rc1e2"]["runs"]
    v_styles = {
        0.0: ("stable", NAVY, "-"),
        0.85: ("stable", TEAL, "--"),
        0.999: ("resonant stable", FOREST, "-."),
        1.03: ("tachyonic", AMBER, "-"),
        1.10: ("tachyonic", CRIMSON, "-"),
        1.25: ("tachyonic", PURPLE, "-"),
    }
    ax2.axhspan(-0.20, 0.25, color=SOFT_TEAL, alpha=0.65, zorder=0)
    for run in pde_runs:
        vf = round(float(run["v_over_vcrit"]), 3)
        if vf not in v_styles:
            continue
        tag, col, ls = v_styles[vf]
        qb = run.get("q_bound_continuum_dop853", run["q_bound_eigenvalue"])
        if qb > 0.0:
            lbl = rf"$v / v_{{\mathrm{{crit}}}}^{{(1)}} = {vf:.2f}$ ($q_b = {qb:.2f}$)"
        else:
            lbl = rf"$v / v_{{\mathrm{{crit}}}}^{{(1)}} = {vf:g}$ ({tag})"
        ax2.plot(run["t_trace"], run["log10_L2_ratio_trace"], label=lbl, color=col, linestyle=ls, linewidth=2.1)

    ax2.set_xlim(0.0, 9.2)
    ax2.set_ylim(-0.35, 7.5)
    ax2.grid(True)
    ax2.set_xlabel(r"Evolution time $t$ ($r_c = 10^{-2}$)")
    ax2.set_ylabel(r"$\log_{10}\left(\|u(t)\|_{L^2} / \|u(0)\|_{L^2}\right)$")
    ax2.set_title(r"(b) Smooth-Core $1+1\mathrm{D}$ Wave Evolution Across $v_{\mathrm{crit}}^{(1)}$")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=10.0)

    out_p = FIG_DIR / "fig3_attractive_resonance_and_tachyonic_wall.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_p


def make_fig4(d3: dict[str, Any]) -> Path:
    """Fig 4: (a) 10-decade 3D spherical spreading dilution; (b) Detector-band Fisher SNR_5sigma."""
    kt3 = d3["kt3_3d_dilution_and_newtonian"]
    kt4 = d3["kt4_detector_fisher_audit"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"wspace": 0.27})

    # Panel (a): 10-decade 3D spherical dilution |Delta F_ref| vs omega * r_s
    dc = kt3["dilution_curves"]
    wrs = np.array(dc["omega_r_s_grid"])
    df_res = np.array(dc["resonant_unitary_abs_Delta_F"])
    df_rad = np.array(dc["resonant_radiative_law"])
    df_cis = np.array(dc["repulsive_cis_wrc0p20_abs_Delta_F"])

    ax1.axvspan(0.05, 2.0 * math.pi * 100.0, color=SOFT_TEAL, alpha=0.55, zorder=0, label=r"Near-zone window ($r_s \leq 100\,\lambda_{\mathrm{GW}}$)")
    ax1.plot(wrs, df_res, color=NAVY, linewidth=2.3, label=r"Unitary resonant ceiling ($|\sin\Delta\delta_0| = 1$)")
    ax1.plot(wrs, df_rad, color=CRIMSON, linestyle="--", linewidth=1.7, label=r"Radiative $R / (\omega r_o r_s)$ scaling")
    ax1.plot(wrs, df_cis, color=TEAL, linestyle="-.", linewidth=2.0, label=r"Repulsive CIS core ($\omega r_c = 0.20$)")

    # Vertical astrophysical benchmarks at 1 mHz placed in clear open space above curves
    ax1.axvline(2.0 * math.pi, color=FOREST, linestyle=":", linewidth=1.3)
    ax1.text(2.6 * math.pi, 1.8, r"$r_s = 1\,\lambda_{\mathrm{GW}}$", fontsize=10.0, color=FOREST)
    ax1.axvline(6.46e5, color=SLATE, linestyle=":", linewidth=1.3)
    ax1.text(8.5e5, 2.5e-3, r"$1\,\mathrm{pc}$ triple" "\n" r"($1\,\mathrm{mHz}$)", fontsize=10.0, color=SLATE)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.05, 1.0e8)
    ax1.set_ylim(3.0e-10, 25.0)
    ax1.grid(True, which="both")
    ax1.set_xlabel(r"Dimensionless source-lens separation $\omega r_s$")
    ax1.set_ylabel(r"3D amplification shift $|\Delta F_{\mathrm{ref}}(\omega)|$")
    ax1.set_title(r"(a) 3D Monopole Spherical Dilution ($|\Delta F_{\mathrm{ref}}| \propto (\omega r_<)^{-1}$)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=10.0)

    # Panel (b): 6-parameter marginalized 5-sigma SNR across LISA, ET-D, and CE 40 km
    rs_lam = np.array(kt4["rs_over_lambda_grid"])
    dets = kt4["detectors"]

    det_curves = [
        ("LISA", "near_zone_resonant_core", r"LISA resonant ($r_c = 0.01\,\lambda_{\mathrm{GW}}$)", NAVY, "o", "-"),
        ("ET_D", "near_zone_resonant_core", r"ET-D resonant ($r_c = 0.01\,\lambda_{\mathrm{GW}}$)", TEAL, "s", "-"),
        ("CE_40km", "near_zone_resonant_core", r"CE 40 km resonant ($r_c = 0.01\,\lambda_{\mathrm{GW}}$)", FOREST, "^", "-"),
        ("LISA", "near_zone_repulsive_cis_rc0p05_lambda", r"LISA repulsive CIS ($r_c = 0.05\,\lambda_{\mathrm{GW}}$)", AMBER, "D", "--"),
        ("LISA", "near_zone_repulsive_cis_rc0p01_lambda", r"LISA repulsive CIS ($r_c = 0.01\,\lambda_{\mathrm{GW}}$)", CRIMSON, "v", ":"),
    ]
    ax2.axhspan(10.0, 2500.0, color=SOFT_TEAL, alpha=0.55, zorder=0, label=r"Loud-merger horizon ($\mathrm{SNR} \leq 2500$)")
    for did, branch, lbl, col, mk, ls in det_curves:
        snr_vals = [row["SNR_5sigma_marginalized_6param"] for row in dets[did][branch]]
        ax2.plot(rs_lam, snr_vals, label=lbl, color=col, marker=mk, markersize=5.5, linestyle=ls, linewidth=2.0)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.85, 118.0)
    ax2.set_ylim(80.0, 3.5e7)
    ax2.grid(True, which="both")
    ax2.set_xlabel(r"Near-zone separation $r_s / \lambda_{\mathrm{GW}}(f_{\mathrm{ref}})$")
    ax2.set_ylabel(r"Marginalized $5\sigma$ threshold $\mathrm{SNR}_{5\sigma}^{\mathrm{marg}}$")
    ax2.set_title(r"(b) 6-Parameter Fisher Marginalized Detectability")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=10.0)

    out_p = FIG_DIR / "fig4_3d_spherical_dilution_and_detector_snr.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_p


def main() -> int:
    t0 = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    d2 = json.loads((HERE_DIR / "02_solve.json").read_text(encoding="utf-8"))
    d3 = json.loads((HERE_DIR / "03_kill_tests.json").read_text(encoding="utf-8"))

    with stage_timeout(120, label="generate_all_four_figures"):
        p1 = make_fig1(d2)
        p2 = make_fig2(d3)
        p3 = make_fig3(d3)
        p4 = make_fig4(d3)

    elapsed = time.perf_counter() - t0
    print(
        f"[04_figures] PASS in {elapsed:.2f}s | saved 4 300-DPI figures: "
        f"{p1.name}, {p2.name}, {p3.name}, {p4.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
