#!/usr/bin/env python3
"""Stage 4 Publication Figures (300 DPI) for Stream ws_02:
Exact Non-Hermitian Exceptional-Point Bandwidth Sum-Rule No-Go Theorem for Broadband
Radiative Cooling and Narrowband Zero-Ripple Infrared Thermal Rectification.

Generates 4 multi-panel 300-DPI PNG figures inside figures/:
  1. fig1_ep_sum_rule_and_1_over_N_law.png
  2. fig2_fullwave_voigt_kirchhoff_and_puiseux.png
  3. fig3_broadband_cooling_nogo_vs_damping.png
  4. fig4_narrowband_tpv_rectifier_and_tolerance.png
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
DERIVE_JSON = OUT_DIR / "01_derive.json"
SOLVE_JSON = OUT_DIR / "02_solve.json"
KT_JSON = OUT_DIR / "03_kill_tests.json"

_spec = importlib.util.spec_from_file_location("ws02_solve", OUT_DIR / "02_solve.py")
s2 = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(s2)

# Clean publication typography (zero em-dashes, clear contrast, proportional labels)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.4,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "axes.linewidth": 0.9,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
    }
)

C_EP2 = "#1b4f72"
C_EP3 = "#7d3c98"
C_POLE = "#d35400"
C_SPLIT = "#117a65"
C_INBAND = "#1e8449"
C_SC = "#b03a2e"
C_FWHM_SC = "#cb4335"
C_RECIP = "#5d6d7e"
C_TE = "#7f8c8d"
C_3D = "#2874a6"


def make_fig1(derive_data: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.8), constrained_layout=True)

    # Panel (a): 2-cavity TCMT sum-rule map I(kappa, gamma_r; 0, gamma_2) / gamma_2
    ax = axes[0, 0]
    gr_grid = np.linspace(0.05, 4.0, 240)
    k_grid = np.linspace(0.05, 4.0, 240)
    GR, KK = np.meshgrid(gr_grid, k_grid)
    I_map = (4.0 * np.pi * GR * (KK**2)) / ((GR + 1.0) * (GR + KK**2))
    cf = ax.contourf(GR, KK, I_map / np.pi, levels=np.linspace(0.0, 3.6, 19), cmap="YlGnBu")
    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label(r"Spectral area $\mathcal{I} / (\pi \gamma_2)$")
    cs = ax.contour(
        GR, KK, I_map / np.pi, levels=[1.0, 2.0, 3.0],
        colors=["#111111", "#b03a2e", "#117a65"], linewidths=1.2,
    )
    ax.clabel(cs, fmt={1.0: r"$\pi\gamma_2$", 2.0: r"$2\pi\gamma_2$", 3.0: r"$3\pi\gamma_2$"}, fontsize=8)
    ax.plot(gr_grid, 0.5 * np.abs(gr_grid - 1.0), color=C_POLE, lw=2.0, ls="--", label="Pole-EP2 locus")
    ax.plot(gr_grid, np.sqrt(gr_grid), color="#2c3e50", lw=1.3, ls=":", label=r"Unit peak $\kappa=\sqrt{\gamma_r\gamma_2}$")
    ax.scatter([1.0], [1.0], s=80, color="#f1c40f", edgecolor="#111111", zorder=6, label=r"Zero-EP2 ($\mathcal{I}=\pi\gamma_2$)")
    ax.set_xlabel(r"Radiative port ratio $\gamma_r / \gamma_2$")
    ax.set_ylabel(r"Inter-cavity coupling $\kappa / \gamma_2$")
    ax.set_title("(a) Lossless-Front Cauchy-Parseval Sum Rule")
    ax.legend(loc="upper left", framealpha=0.92)

    # Panel (b): Lossy-front cavity loophole closure (gamma_1 / gamma_2 > 0 at Zero-EP2)
    ax = axes[0, 1]
    g1_ratio = np.linspace(0.0, 2.0, 200)
    i2_back = 1.0 / (1.0 + g1_ratio)
    i1_front = g1_ratio * (2.0 * g1_ratio + 3.0) / (1.0 + g1_ratio)
    itot = 2.0 * g1_ratio + 1.0
    ax.plot(g1_ratio, i2_back, color=C_EP2, lw=2.4, label=r"Back gyrotropic $\mathcal{I}_2 / (\pi\gamma_2)$ (non-recip.)")
    ax.plot(g1_ratio, i1_front, color=C_SC, lw=2.2, ls="--", label=r"Front parasitic $\mathcal{I}_1 / (\pi\gamma_2)$ (reciprocal)")
    ax.plot(g1_ratio, itot, color="#2c3e50", lw=1.7, ls=":", label=r"Total $\mathcal{I}_{\mathrm{tot}} / (\pi\gamma_2) = 2\gamma_1/\gamma_2 + 1$")
    ax.axhline(1.0, color="gray", lw=0.9, ls="-.")
    ax.set_xlabel(r"Front-cavity intrinsic loss ratio $\gamma_1 / \gamma_2$")
    ax.set_ylabel(r"Normalized area $\mathcal{I} / (\pi \gamma_2)$")
    ax.set_title("(b) Lossy-Front Zero-EP2 Loophole Closure")
    ax.grid(True)
    ax.legend(loc="upper left", framealpha=0.92)

    # Panel (c): Higher-order Zero-EP_N Butterworth lineshapes vs Chebyshev split-doublet
    ax = axes[1, 0]
    d_grid = np.linspace(-3.5, 3.5, 700)
    colors_n = {1: C_SC, 2: C_EP2, 3: C_EP3, 4: "#2e86c1", 6: "#1f618d"}
    for n_ord in [1, 2, 3, 4, 6]:
        cn = 2.0 * math.sin(math.pi / (2.0 * n_ord))
        alpha_n = (cn ** (2 * n_ord)) / (np.abs(d_grid) ** (2 * n_ord) + cn ** (2 * n_ord))
        lbl = f"N={n_ord} ({'Single' if n_ord == 1 else f'Zero-EP{n_ord}'})"
        ax.plot(d_grid, alpha_n, lw=2.0 if n_ord <= 3 else 1.5, color=colors_n[n_ord], label=lbl)
    gr_c, k_c = 2.5, 2.2
    alpha_cheb = (4.0 * gr_c * (k_c**2)) / ((d_grid**2 - gr_c - k_c**2) ** 2 + ((gr_c + 1.0) ** 2) * (d_grid**2))
    ax.plot(d_grid, alpha_cheb, lw=2.0, ls="--", color=C_SPLIT, label=r"Non-EP Split-Doublet ($\gamma_r=2.5,\kappa=2.2$)")
    ax.set_xlabel(r"Normalized detuning $\Delta / \gamma_N$")
    ax.set_ylabel(r"Spectral absorptivity $\alpha_N(\Delta)$")
    ax.set_title(r"(c) Zero-EP$_N$ Butterworth Flat-Top vs. Split-Doublet")
    ax.set_ylim(-0.02, 1.30)
    ax.grid(True)
    ax.legend(loc="upper center", ncol=2, fontsize=7.2, framealpha=0.93)

    # Panel (d): Exact 1/N Zero-EP_N spectral area law vs Fano-Bode ceiling
    ax = axes[1, 1]
    n_vals = np.arange(1, 7)
    n_cont = np.linspace(1.0, 6.2, 200)
    areas_exact = [
        derive_data["theorem_2_fano_bode_and_1_over_N_law"]["ladder_N1_to_N6"][f"N_{n}"]["exact_area_over_gamma_N"] / math.pi
        for n in n_vals
    ]
    c_vals = [
        derive_data["theorem_2_fano_bode_and_1_over_N_law"]["ladder_N1_to_N6"][f"N_{n}"]["c_N_over_gamma_N"]
        for n in n_vals
    ]
    ax.axhline(4.0, color=C_SPLIT, lw=1.8, ls="--", label=r"Fano-Bode passive ceiling $4\pi\gamma_N$")
    ax.plot(n_cont, 2.0 / n_cont, color=C_EP2, lw=2.2, label=r"Exact Theorem 2: $\mathcal{I}_{\mathrm{Zero\text{-}EP}_N}/(\pi\gamma_N) = 2/N$")
    ax.scatter(n_vals, areas_exact, s=65, color=C_EP2, zorder=5, label="SymPy cyclotomic & 55d mpmath")
    ax.plot(n_vals, c_vals, color=C_EP3, lw=1.8, ls="-.", marker="s", ms=5, label=r"Half-width $c_N/\gamma_N = 2\sin(\pi/2N)$")
    ax.set_xlabel(r"Resonator / Zero-EP coalescence order $N$")
    ax.set_ylabel(r"Normalized scale (units of $\pi\gamma_N$ or $\gamma_N$)")
    ax.set_xticks(n_vals)
    ax.set_ylim(0.0, 4.45)
    ax.set_title(r"(d) Exact $1/N$ Bandwidth Pinching Law ($N = 1..6$)")
    ax.grid(True)
    ax.legend(loc="center right", framealpha=0.92)

    out_path = FIG_DIR / "fig1_ep_sum_rule_and_1_over_N_law.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig2(solve_data: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.8), constrained_layout=True)
    ls = solve_data["lineshapes_theta0"]
    w_rel = np.array(ls["w_over_w0"])

    # Panel (a): Full-wave Voigt lineshapes & Poincare-disk peak contrast invariant
    ax = axes[0, 0]
    ax.plot(
        w_rel, ls["fwhm_matched_single_cavity_nr_9layer"]["e_TM_plus_theta0"],
        color=C_SC, lw=1.9, ls=":", label=r"FWHM-Matched 1-Cav $e_p(+\theta_0)$ ($N=1$, 9L)",
    )
    ax.plot(w_rel, ls["zero_ep2_12layer"]["e_TM_plus_theta0"], color=C_EP2, lw=2.3, label=r"Zero-EP2 $e_p(+\theta_0)$ ($N=2$, 12L)")
    ax.plot(w_rel, ls["zero_ep3_24layer"]["e_TM_plus_theta0"], color=C_EP3, lw=2.3, label=r"Zero-EP3 $e_p(+\theta_0)$ ($N=3$, 24L)")
    ax.plot(w_rel, ls["zero_ep2_12layer"]["e_TM_minus_theta0"], color=C_EP2, lw=1.5, ls="--", label=r"Zero-EP2 $\alpha_p(+\theta_0)=e_p(-\theta_0)$")
    ax.plot(w_rel, ls["zero_ep3_24layer"]["e_TM_minus_theta0"], color=C_EP3, lw=1.5, ls="-.", label=r"Zero-EP3 $\alpha_p(+\theta_0)=e_p(-\theta_0)$")
    ax.plot(w_rel, ls["zero_ep2_12layer"]["e_TE_theta0"], color=C_TE, lw=1.3, label=r"Reciprocal TE $e_s(\pm\theta_0)$")
    ax.annotate(
        r"Mobius invariant $\Delta e = 0.9544$" + "\n" + r"($N=1,2,3$ identical at $\omega_0$)",
        xy=(1.0, 0.98), xytext=(1.028, 0.76),
        arrowprops={"arrowstyle": "->", "lw": 1.0, "color": "#222222"},
        fontsize=7.8, bbox={"boxstyle": "round,pad=0.25", "fc": "#fef9e7", "ec": "#b7950b"},
    )
    ax.set_xlim(0.90, 1.10)
    ax.set_ylim(-0.02, 1.06)
    ax.set_xlabel(r"Normalized frequency $\omega / \omega_0$ ($\theta_0 = 52^\circ$, $+B$ emitter)")
    ax.set_ylabel("Directional emissivity / absorptivity")
    ax.set_title("(a) Full-Wave Voigt Lineshapes & Mobius Invariance")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.1, framealpha=0.92)

    # Panel (b): Log-log stopband rejection Delta^-2 vs Delta^-4 vs Delta^-6
    ax = axes[0, 1]
    archs = solve_data["architectures"]
    det_pos = np.logspace(-3.0, -0.85, 160)
    w_det = (1.0 - det_pos) * s2.W0
    for key, col, ls_s, lbl in [
        ("crit_single_cavity_nr_4layer", "#888888", "--", r"Crit 1-Cav (4L, $\Delta^{-2}$)"),
        ("fwhm_matched_single_cavity_nr_9layer", C_SC, "-", r"FWHM-Matched 1-Cav (9L, $\Delta^{-2}$)"),
        ("zero_ep2_12layer", C_EP2, "-", r"Zero-EP2 (12L, $\Delta^{-4}$)"),
        ("zero_ep3_24layer", C_EP3, "-", r"Zero-EP3 (24L, $\Delta^{-6}$)"),
    ]:
        _, _, _, a_sub = s2.eval_grid_smatrix(w_det, np.array([+s2.QX0]), archs[key]["d_list_m"], archs[key]["mats"], "TM")
        ax.loglog(det_pos, a_sub[:, 0], color=col, ls=ls_s, lw=2.1, label=lbl)
    d_ref = np.array([0.028, 0.10])
    ax.loglog(d_ref, 0.25 * (d_ref / 0.028) ** (-2), color=C_SC, ls=":", lw=1.1)
    ax.loglog(d_ref, 0.12 * (d_ref / 0.028) ** (-4), color=C_EP2, ls=":", lw=1.1)
    ax.loglog(d_ref, 0.015 * (d_ref / 0.028) ** (-6), color=C_EP3, ls=":", lw=1.1)
    ax.set_xlabel(r"Sub-resonant detuning $(\omega_0 - \omega) / \omega_0$")
    ax.set_ylabel(r"Forward emissivity $e_p(\omega, +\theta_0)$")
    ax.set_ylim(1e-6, 2.0)
    ax.set_title("(b) Sub-Bandgap Stopband Roll-Off Order")
    ax.grid(True, which="both")
    ax.legend(loc="lower left", fontsize=7.3, framealpha=0.92)

    # Panel (c): Layer-resolved Rytov fluctuational emission vs Ohmic absorption across angle
    ax = axes[1, 0]
    th_deg = np.linspace(5.0, 82.0, 60)
    dl_z2 = archs["zero_ep2_12layer"]["d_list_m"]
    e_ryt_p, a_ohm_m, a_ohm_p, e_ryt_te = [], [], [], []
    for td in th_deg:
        tr = math.radians(float(td))
        ctm = s2.solve_ohmic_and_rytov_port(s2.W0, tr, dl_z2, s2.MATS_12, "TM")
        cte = s2.solve_ohmic_and_rytov_port(s2.W0, tr, dl_z2, s2.MATS_12, "TE")
        e_ryt_p.append(ctm["e_pos_posg"])
        a_ohm_m.append(ctm["alpha_neg_posg"])
        a_ohm_p.append(ctm["alpha_pos_posg"])
        e_ryt_te.append(cte["e_pos_posg"])
    ax.plot(th_deg, e_ryt_p, color=C_EP2, lw=2.3, label=r"Rytov Green's $e_p(+\theta, +B)$")
    ax.scatter(th_deg[::3], a_ohm_m[::3], s=26, facecolors="none", edgecolors="#111111", lw=1.2, zorder=5, label=r"Volume Ohmic $\alpha_p(-\theta, +B)$")
    ax.plot(th_deg, a_ohm_p, color=C_POLE, lw=2.0, ls="--", label=r"Volume Ohmic $\alpha_p(+\theta, +B)$")
    ax.plot(th_deg, e_ryt_te, color=C_TE, lw=1.5, ls="-.", label=r"Reciprocal TE $e_s(\pm\theta)=\alpha_s(\pm\theta)$")
    ax.axvline(52.0, color="gray", lw=0.9, ls=":")
    ax.set_xlabel(r"Polar angle $\theta$ from normal (deg) at $\omega = \omega_0$")
    ax.set_ylabel("Port emissivity / Ohmic absorptivity")
    ax.set_ylim(-0.02, 1.06)
    ax.set_title("(c) Un-Clamped Rytov vs. Ohmic Kirchhoff Verification")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    # Panel (d): Full-wave Puiseux root-splitting log-log scaling
    ax = axes[1, 1]
    ps = solve_data["puiseux_scaling"]
    dd_nm = np.array(ps["delta_dc1_um"]) * 1e3
    ax.loglog(
        dd_nm, ps["zero_ep3_mean_radius_over_w0"], color=C_EP3, marker="^", lw=2.1,
        label=rf"Zero-EP3 ($\nu = {ps['zero_ep3_puiseux_exponent']:.4f} \approx 1/3$)",
    )
    ax.loglog(
        dd_nm, ps["zero_ep2_half_splitting_over_w0"], color=C_EP2, marker="o", lw=2.1,
        label=rf"Zero-EP2 ($\nu = {ps['zero_ep2_puiseux_exponent']:.4f} \approx 1/2$)",
    )
    ax.loglog(
        dd_nm, ps["pole_ep2_half_splitting_over_w0"], color=C_POLE, marker="s", lw=1.9, ls="--",
        label=rf"Pole-EP2 ($\nu = {ps['pole_ep2_puiseux_exponent']:.4f} \approx 1/2$)",
    )
    ax.loglog(
        dd_nm, ps["non_ep_chebyshev_shift_over_w0"], color=C_SPLIT, marker="d", lw=1.9, ls="-.",
        label=rf"Non-EP simple zero ($\nu = {ps['non_ep_chebyshev_exponent']:.4f} \approx 1$)",
    )
    ax.set_xlabel(r"Cavity-1 thickness perturbation $\delta d_{c1}$ (nm)")
    ax.set_ylabel(r"Complex root splitting $|\Delta \omega_{\mathrm{root}}| / \omega_0$")
    ax.set_title("(d) Full-Wave Maxwell Puiseux Branch Scaling")
    ax.grid(True, which="both")
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    out_path = FIG_DIR / "fig2_fullwave_voigt_kirchhoff_and_puiseux.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig3(solve_data: dict, kt_data: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11.9, 8.9), constrained_layout=True)
    archs = solve_data["architectures"]
    kt1 = kt_data["kt1_broadband_cooling_nogo"]
    ac_sag = kt1["sagittal_architecture_cooling"]
    ac_3d = kt1["full3d_2pi_hemisphere_cooling"]
    wc_cooler = +0.24 * s2.W0

    # Panel (a): 8--13 um atmospheric window directional spectra under vertical-cooler polarity wc = +0.24*w0 (-B)
    ax = axes[0, 0]
    lam_um = np.linspace(7.5, 13.5, 500)
    w_win = 2.0 * np.pi * s2.C0 / (lam_um * 1e-6)
    t_atm = 0.86 * np.exp(-(((lam_um - 10.5) / 2.65) ** 8)) * (1.0 - 0.22 * np.exp(-(((lam_um - 9.6) / 0.28) ** 2)))
    ax.fill_between(lam_um, 0.0, t_atm, color="#d6eaf8", alpha=0.55, label=r"Zenith $t_{\mathrm{atm}}(\lambda)$")
    for key, col, ls_s, lbl in [
        ("broadband_split_doublet_nr_12layer", C_SPLIT, "-", "Non-EP Split-Doublet NR (12L)"),
        ("broadband_single_cavity_nr_4layer", C_SC, "-.", "Non-EP Single-Cavity NR (4L)"),
        ("pole_ep2_12layer", C_POLE, "--", "Pole-EP2 (12L)"),
        ("zero_ep2_12layer", C_EP2, "-", "Zero-EP2 (12L)"),
        ("zero_ep3_24layer", C_EP3, ":", "Zero-EP3 (24L)"),
    ]:
        # Incoming sky ray from +theta_0 has q_x = -sin(theta_0) = -QX0 under wc_cooler = +0.24*w0 (-B)
        _, _, _, a_sky = s2.eval_grid_smatrix(
            w_win, np.array([-s2.QX0]), archs[key]["d_list_m"], archs[key]["mats"], "TM", wc_cooler
        )
        ax.plot(lam_um, a_sky[:, 0], color=col, ls=ls_s, lw=2.0, label=lbl)
    ax.set_xlim(7.5, 13.5)
    ax.set_ylim(0.0, 1.06)
    ax.set_xlabel(r"Wavelength $\lambda$ ($\mu$m) at $\theta_0 = 52^\circ$ ($\omega_c = +0.24\,\omega_0$, $-B$)")
    ax.set_ylabel(r"$\alpha_{\mathrm{sky},p}(\lambda, +\theta_0) = e_{\mathrm{gnd},p}(\lambda, -\theta_0)$")
    ax.set_title("(a) Broadband 8\u201313 $\\mu$m Window Coverage Collapse")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.92)

    # Panel (b): Architecture comparison across Sagittal TM, Sagittal Unpol, and Full 3D 4x4 Berreman 2*pi-sr Unpol
    ax = axes[0, 1]
    order_keys = [
        ("zero_ep3_24layer", "Zero-EP3\n(24L)"),
        ("zero_ep2_12layer", "Zero-EP2\n(12L)"),
        ("reciprocal_g0_12layer", "Reciprocal\n(g=0, 12L)"),
        ("pole_ep2_12layer", "Pole-EP2\n(12L)"),
        ("full3d_opt_single_cavity_nr_4layer", "3D-Opt 1-Cav\nNR (4L)"),
        ("full3d_opt_split_doublet_nr_12layer", "3D-Opt Split\nNR (12L)"),
        ("broadband_split_doublet_nr_12layer", "Sag-Opt Split\nNR (12L)"),
    ]
    x_pos = np.arange(len(order_keys))
    sag_tm_vals = [ac_sag[k]["P_TM_1pol_300K_gnd325K_W_m2"] for k, _ in order_keys]
    sag_unp_vals = [ac_sag[k]["P_unpol_2pol_sum_300K_gnd325K_W_m2"] for k, _ in order_keys]
    full3d_unp_vals = [ac_3d[k]["P_3D_unpol_2pol_sum_300K_gnd325K_W_m2"] for k, _ in order_keys]
    w_bar = 0.25
    ax.bar(x_pos - w_bar, sag_tm_vals, width=w_bar, color=C_EP2, label=r"Sagittal $k_y=0$ TM (1-pol)")
    ax.bar(x_pos, sag_unp_vals, width=w_bar, color=C_SPLIT, label=r"Sagittal $k_y=0$ Unpol (TM+TE)")
    ax.bar(x_pos + w_bar, full3d_unp_vals, width=w_bar, color=C_POLE, label=r"Full 3D $2\pi$-sr Unpol ($4\times 4$)")
    ax.axhline(0.0, color="#111111", lw=1.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in order_keys], fontsize=7.4)
    ax.set_ylabel(r"Net cooling flux $P_{\mathrm{net}}$ ($\mathrm{W/m^2}$)")
    ax.set_title(r"(b) Sagittal vs. Full 3D $2\pi$-sr Cooling ($300\,$K, $T_{\mathrm{gnd}}=325\,$K)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=7.3, framealpha=0.93)

    # Panel (c): Damping-bandwidth-gyrotropy tri-wall sweep (with extra headroom for legend!)
    ax = axes[1, 0]
    ds = kt1["damping_tri_wall_sweep"]
    gam_arr = [r["gamma_over_w0"] for r in ds]
    p_ep2_tm = [r["zero_ep2_P_TM_gnd325K_W_m2"] for r in ds]
    p_sc_tm = [r["single_nr_P_TM_gnd325K_W_m2"] for r in ds]
    p_ep2_unp = [r["zero_ep2_P_unpol_2pol_gnd325K_W_m2"] for r in ds]
    p_sc_unp = [r["single_nr_P_unpol_2pol_gnd325K_W_m2"] for r in ds]
    de_arr = [r["zero_ep2_peak_nr_contrast_TM"] for r in ds]

    ax.plot(gam_arr, p_sc_tm, color=C_SC, marker="o", lw=2.2, label="Single-Cav NR (TM)")
    ax.plot(gam_arr, p_sc_unp, color=C_SC, marker="o", lw=1.7, ls="--", label="Single-Cav NR (TM+TE)")
    ax.plot(gam_arr, p_ep2_tm, color=C_EP2, marker="s", lw=2.2, label="Zero-EP2 (TM)")
    ax.plot(gam_arr, p_ep2_unp, color=C_EP2, marker="s", lw=1.7, ls="--", label="Zero-EP2 (TM+TE)")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_ylim(-0.90, 6.20)
    ax.set_xlabel(r"Normalized Drude carrier damping $\gamma / \omega_0$")
    ax.set_ylabel(r"Sagittal $P_{\mathrm{net}}(300\,\mathrm{K}, T_{\mathrm{gnd}}=325\,\mathrm{K})$ ($\mathrm{W/m^2}$)")
    ax.set_title("(c) Damping-Bandwidth-Gyrotropy Tri-Wall")
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.plot(gam_arr, de_arr, color=C_POLE, marker="^", lw=1.6, ls=":", label=r"Peak $\Delta e_{\mathrm{TM}}$")
    ax2.set_ylabel(r"Peak Kirchhoff contrast $\Delta e_{\mathrm{TM}}$", color=C_POLE)
    ax2.tick_params(axis="y", labelcolor=C_POLE)
    ax2.set_ylim(0.50, 1.22)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", ncol=2, fontsize=6.8, framealpha=0.94)

    # Panel (d): Gyrotropy |wc|/w0 sweep
    ax = axes[1, 1]
    gs = kt1["gyrotropy_sweep"]
    wc_arr = [r["abs_wc_over_w0"] for r in gs]
    ax.plot(wc_arr, [r["single_nr_P_TM_gnd325K_W_m2"] for r in gs], color=C_SC, marker="o", lw=2.2, label="Non-EP Single-Cavity NR (TM)")
    ax.plot(wc_arr, [r["zero_ep2_P_TM_gnd325K_W_m2"] for r in gs], color=C_EP2, marker="s", lw=2.2, label="Exact Zero-EP2 (TM)")
    ax.axhline(0.0, color="#111111", lw=0.9, ls=":")
    ax.set_xlabel(r"Magneto-optic / Weyl gyrotropy $|\omega_c| / \omega_0$")
    ax.set_ylabel(r"Sagittal $P_{\mathrm{net,TM}}(300\,\mathrm{K}, T_{\mathrm{gnd}}=325\,\mathrm{K})$ ($\mathrm{W/m^2}$)")
    ax.set_title("(d) Non-EP Dominance Across All Gyrotropy Strengths")
    ax.grid(True)
    ax.legend(loc="upper left", framealpha=0.92)

    out_path = FIG_DIR / "fig3_broadband_cooling_nogo_vs_damping.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig4(solve_data: dict, kt_data: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11.9, 8.9), constrained_layout=True)
    ls = solve_data["lineshapes_theta0"]
    w_rel = np.array(ls["w_over_w0"])
    kt2 = kt_data["kt2_narrowband_tpv_and_rectifier"]
    kt3 = kt_data["kt3_tolerance_cone_and_materials"]
    pc2 = kt2["primary_comparison"]

    # Panel (a): Narrowband TPV / angular thermal-rectifier passband & bandwidth-matched controls at 500 K
    ax = axes[0, 0]
    ax.axvspan(0.985, 1.015, color="#d4efdf", alpha=0.65, label="3.0% window")
    ax.axvspan(0.84, 0.985, color="#fadbd8", alpha=0.35, label=r"Sub-bandgap ($\omega < \omega_g$)")
    ax.axvline(0.985, color="#117a65", lw=1.2, ls="--")
    ax.plot(
        w_rel, ls["fwhm_matched_single_cavity_nr_9layer"]["e_TM_plus_theta0"],
        color=C_SC, lw=2.0, ls=":", label="FWHM-Matched 1-Cav (9L, 3.94%)",
    )
    ax.plot(
        w_rel, ls["inband_chebyshev_split_doublet_nr_12layer"]["e_TM_plus_theta0"],
        color=C_SPLIT, lw=2.0, ls="--", label="In-Band Chebyshev (12L, s=0.9%)",
    )
    ax.plot(w_rel, ls["zero_ep2_12layer"]["e_TM_plus_theta0"], color=C_EP2, lw=2.3, label="Zero-EP2 (12L, 3.94%)")
    ax.plot(w_rel, ls["zero_ep3_24layer"]["e_TM_plus_theta0"], color=C_EP3, lw=2.3, label="Zero-EP3 (24L, 2.70%)")
    ax.set_xlim(0.91, 1.09)
    ax.set_ylim(-0.02, 1.28)
    ax.set_xlabel(r"Normalized frequency $\omega / \omega_0$ ($T_{\mathrm{emit}} = 500\,$K, $< T_C(\mathrm{Co_2MnGa})$)")
    ax.set_ylabel(r"Forward emissivity $e_p(\omega, +\theta_0)$")
    ax.set_title("(a) Bandwidth-Matched & In-Band Chebyshev Controls")
    ax.grid(True)
    ax.legend(loc="upper center", ncol=2, fontsize=6.9, framealpha=0.94)

    # Panel (b): Window width sweep of eta_win (%) + semi-infinite TPV ultimate efficiency box at 500 K
    ax = axes[0, 1]
    bws = kt2["passband_width_sweep"]
    x_bw = [r["passband_pct"] for r in bws]
    for key, col, mk, ls_s, lbl in [
        ("zero_ep3_24layer", C_EP3, "^", "-", "Zero-EP3 (24L)"),
        ("zero_ep2_12layer", C_EP2, "o", "-", "Zero-EP2 (12L)"),
        ("inband_chebyshev_split_doublet_nr_12layer", C_INBAND, "P", "--", "In-Band Chebyshev (s=0.9%)"),
        ("chebyshev_split_doublet_nr_12layer", C_SPLIT, "s", "-.", "Chebyshev (s=2.2%)"),
        ("fwhm_matched_single_cavity_nr_9layer", C_SC, "d", ":", "FWHM-Matched 1-Cav (9L)"),
    ]:
        ax.plot(x_bw, [100.0 * r[key]["eta_window_TM"] for r in bws], color=col, marker=mk, ls=ls_s, lw=2.0, ms=5.0, label=lbl)
    ax.axvline(3.0, color="gray", lw=1.0, ls=":")
    ax.text(
        0.022, 0.77,
        rf"Semi-inf $\eta_{{\mathrm{{TPV,ult}}}}(0.985\,\omega_0)$:" + "\n"
        + rf"  Zero-EP3: {100.0 * pc2['zero_ep3_24layer']['eta_tpv_semi_inf_wg0p985_TM']:.1f}%" + "\n"
        + rf"  Zero-EP2: {100.0 * pc2['zero_ep2_12layer']['eta_tpv_semi_inf_wg0p985_TM']:.1f}%" + "\n"
        + rf"  In-Band Cheb: {100.0 * pc2['inband_chebyshev_split_doublet_nr_12layer']['eta_tpv_semi_inf_wg0p985_TM']:.1f}%" + "\n"
        + rf"  FWHM 1-Cav: {100.0 * pc2['fwhm_matched_single_cavity_nr_9layer']['eta_tpv_semi_inf_wg0p985_TM']:.1f}%",
        transform=ax.transAxes, fontsize=6.6,
        bbox={"boxstyle": "round,pad=0.20", "fc": "#ebf5fb", "ec": "#2e86c1", "alpha": 0.94},
    )
    ax.set_xlabel(r"Symmetric window fractional width $\Delta\omega / \omega_0$ (%)")
    ax.set_ylabel(r"Stopband window selectivity $\eta_{\mathrm{win}}$ (%)")
    ax.set_ylim(0.0, 122.0)
    ax.set_title(r"(b) Window Selectivity & Semi-Infinite TPV ($500\,$K)")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=6.9, framealpha=0.93)

    # Panel (c): 500-realization Gaussian layer-thickness perturbation Monte Carlo (staggered x-offsets!)
    ax = axes[1, 0]
    mc = kt3["monte_carlo_thickness_tolerance"]
    for key, col, mk, dx_off, lbl in [
        ("zero_ep3_24layer", C_EP3, "^", -0.35, "Zero-EP3 (24L, 500 MC)"),
        ("zero_ep2_12layer", C_EP2, "o", -0.12, "Zero-EP2 (12L, 500 MC)"),
        ("fwhm_matched_single_cavity_nr_9layer", C_FWHM_SC, "s", +0.12, "FWHM-Matched 1-Cav (9L, 500 MC)"),
        ("crit_single_cavity_nr_4layer", "#7f8c8d", "d", +0.35, "Crit 1-Cav (4L, 500 MC)"),
    ]:
        rows = mc[key]
        sigs = np.array([r["sigma_d_nm"] for r in rows], dtype=float) + dx_off
        means = [100.0 * r["mean_eta_window"] for r in rows]
        stds = [100.0 * r["std_eta_window"] for r in rows]
        ax.errorbar(sigs, means, yerr=stds, color=col, marker=mk, lw=2.0, ms=5.0, capsize=3.2, label=lbl)
    exp_q = kt3["zero_ep2_intensity_loss_scaling_exponent_1_to_3nm"]
    ax.text(
        0.025, 0.49,
        rf"Observable loss $1-\langle e_+(\omega_0)\rangle \propto \sigma_d^{{{exp_q:.2f}}}$"
        + "\n(smooth quadratic Vieta regularity)",
        transform=ax.transAxes, fontsize=7.0,
        bbox={"boxstyle": "round,pad=0.22", "fc": "#ebf5fb", "ec": "#2e86c1", "alpha": 0.94},
    )
    ax.set_xlabel(r"Per-layer Gaussian thickness error $\sigma_d$ (nm)")
    ax.set_ylabel(r"Monte Carlo $\eta_{\mathrm{win}}$ (%, mean $\pm 1\sigma$)")
    ax.set_ylim(20.0, 96.0)
    ax.set_title(r"(c) 500-Trial Fabrication Tolerance Monte Carlo ($500\,$K)")
    ax.grid(True)
    ax.legend(loc="center right", bbox_to_anchor=(0.88, 0.34), fontsize=6.7, framealpha=0.94)

    # Panel (d): Finite angular acceptance cone Delta_theta & Material / Curie audit
    ax = axes[1, 1]
    cs = kt3["angular_cone_sweep"]
    dth = [r["half_cone_deg"] for r in cs]
    ax.plot(dth, [100.0 * r["zero_ep3_24layer"]["cone_eta_window"] for r in cs], color=C_EP3, marker="^", lw=2.1, label=r"Zero-EP3 $\langle\eta_{\mathrm{win}}\rangle$")
    ax.plot(dth, [100.0 * r["zero_ep2_12layer"]["cone_eta_window"] for r in cs], color=C_EP2, marker="o", lw=2.1, label=r"Zero-EP2 $\langle\eta_{\mathrm{win}}\rangle$")
    ax.plot(
        dth, [100.0 * r["fwhm_matched_single_cavity_nr_9layer"]["cone_eta_window"] for r in cs],
        color=C_SC, marker="d", lw=1.9, ls=":", label=r"FWHM 1-Cav $\langle\eta_{\mathrm{win}}\rangle$",
    )
    ax.plot(
        dth, [100.0 * r["zero_ep2_12layer"]["cone_R_stopband_tot"] for r in cs],
        color=C_EP2, marker="s", lw=1.7, ls="--", label=r"Zero-EP2 $\langle\mathcal{R}_{\mathrm{tot}}\rangle$",
    )

    mat = kt3["material_realization_audit"]
    b15 = mat["moderate_field_nInAs_zero_ep2_realizations"][0]["delta_e_at_w0"]
    b30 = mat["moderate_field_nInAs_zero_ep2_realizations"][1]["delta_e_at_w0"]
    wsm_2b = mat["equivalent_zero_field_WSM_node_separation_2b_nm_inv"]
    ax.text(
        0.50, 0.49,
        rf"Material audit ($\lambda_0=9.905\,\mu\mathrm{{m}}$):" + "\n"
        + rf"n-InAs ($0.033\,m_e$): $B=1.5\,$T ($\Delta e={b15:.2f}$)," + "\n"
        + rf"  $B=3.0\,$T ($\Delta e={b30:.2f}$), $B=8.56\,$T ($\Delta e=0.95$)" + "\n"
        + rf"WSM ($B=0\,$T): $2b={wsm_2b:.3f}\,\mathrm{{nm}}^{{-1}}$" + "\n"
        + r"$\mathrm{Co_2MnGa}$ $T_C \approx 694\,$K ($>500\,$K)",
        transform=ax.transAxes, fontsize=6.5,
        bbox={"boxstyle": "round,pad=0.20", "fc": "#fef9e7", "ec": "#b7950b", "alpha": 0.94},
    )
    ax.set_xlabel(r"Acceptance half-cone $\Delta\theta$ around $\theta_0 = 52^\circ$ (deg)")
    ax.set_ylabel("Cone-averaged metric (%)")
    ax.set_ylim(18.0, 102.0)
    ax.set_title("(d) Angular Acceptance Cone & Material Realization")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=6.9, framealpha=0.93)

    out_path = FIG_DIR / "fig4_narrowband_tpv_rectifier_and_tolerance.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    derive_data = json.loads(DERIVE_JSON.read_text(encoding="utf-8"))
    solve_data = json.loads(SOLVE_JSON.read_text(encoding="utf-8"))
    kt_data = json.loads(KT_JSON.read_text(encoding="utf-8"))

    paths = [
        make_fig1(derive_data),
        make_fig2(solve_data),
        make_fig3(solve_data, kt_data),
        make_fig4(solve_data, kt_data),
    ]
    for p in paths:
        print(f"Saved {p.relative_to(OUT_DIR)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
