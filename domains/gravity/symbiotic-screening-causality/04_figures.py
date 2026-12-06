#!/usr/bin/env python3
"""Stage 4: Publication-Ready 300-DPI Figures for Symbiotic Screening Causality Stream.

Generates four clean, journal-grade figures with zero internal lab tags, zero
hardcoded user paths, zero overlapping text/legends, and colorblind-safe styling:
  - figures/fig1_void_superluminality_and_ghost_wall.png
  - figures/fig2_uv_positivity_tricomi_collapse.png
  - figures/fig3_hsw_void_and_quadrupole_anisotropy.png
  - figures/fig4_twofield_canonical_unfolding.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE_DIR = Path(__file__).resolve().parent
ROOT = HERE_DIR if (HERE_DIR / "src" / "runtime_guard.py").is_file() else next((p for p in Path(__file__).resolve().parents if (p / "src" / "runtime_guard.py").is_file()), HERE_DIR)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runtime_guard import enforce_thread_caps, stage_timeout

STREAM_DIR = Path(__file__).resolve().parent
FIG_DIR = STREAM_DIR / "figures"

# Colorblind-safe academic palette
NAVY = "#1B365D"
CRIMSON = "#B8293D"
TEAL = "#0E7C7B"
AMBER = "#D97706"
SLATE = "#475569"
PURPLE = "#6D28D9"
LIGHT_RED = "#FDE8E8"
LIGHT_AMBER = "#FEF3C7"
LIGHT_TEAL = "#CCFBF1"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 10.5,
        "axes.titlesize": 11.2,
        "axes.labelsize": 10.8,
        "xtick.labelsize": 9.6,
        "ytick.labelsize": 9.6,
        "legend.fontsize": 8.6,
        "axes.linewidth": 0.9,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.35,
        "savefig.dpi": 300,
        "figure.dpi": 150,
    })


def make_fig1(s2: dict) -> None:
    """Fig 1: Void Acoustic Superluminality Profiles and (delta, beta) Ghost-Wall Phase Diagram."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.7), gridspec_kw={"wspace": 0.28})

    p025 = s2["plot_profiles"]["void_beta0p025"]
    p035 = s2["plot_profiles"]["void_beta0p035"]
    x = np.array(p025["x"])

    ax1.axhspan(1.0, 4.6, color=LIGHT_AMBER, alpha=0.42, zorder=0, label=r"Superluminal ($c^2 > 1$)")
    ax1.axhline(1.0, color=SLATE, ls="--", lw=1.2, label=r"Pure Chameleon ($\beta = 0$, $c^2 \equiv 1$)")
    ax1.plot(x, p025["cr2"], color=NAVY, lw=2.1, label=r"$c_r^2(x)$, $\beta = 0.025$")
    ax1.plot(x, p025["cth2"], color=TEAL, lw=1.9, ls="-.", label=r"$c_\theta^2(x)$, $\beta = 0.025$")
    ax1.plot(x, p035["cr2"], color=CRIMSON, lw=2.0, label=r"$c_r^2(x)$, $\beta = 0.035$ (near wall)")

    x_ghost = s2["void_benchmark_delta_neg0p7"]["thresholds"]["x_ghost_wall"]
    ax1.axvline(x_ghost, color=CRIMSON, ls=":", lw=1.35)
    ax1.annotate(
        rf"Inner-wall ghost locus" + "\n" + rf"$x_{{\mathrm{{ghost}}}} = {x_ghost:.3f}$",
        xy=(x_ghost, 2.35),
        xytext=(1.35, 2.25),
        fontsize=8.6,
        color=CRIMSON,
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.05},
        bbox={"boxstyle": "round,pad=0.26", "fc": "white", "ec": CRIMSON, "alpha": 0.94},
    )
    ax1.set_xlim(0.0, 2.6)
    ax1.set_ylim(0.85, 4.45)
    ax1.set_xlabel(r"Dimensionless radius $x = r/R$")
    ax1.set_ylabel(r"Squared acoustic speed $c_r^2,\; c_\theta^2$")
    ax1.set_title(r"(a) Acoustic speeds across top-hat void ($\delta = -0.7$)")
    ax1.grid(True)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94)

    # Panel (b): Void (|delta|, beta) phase diagram with clean upper headroom for legend
    dp = s2["void_benchmark_delta_neg0p7"]["delta_phase_diagram"]
    deltas = np.array([abs(r["delta"]) for r in dp])
    b_shift = np.array([r["beta_V_shift"] for r in dp])
    b_norm = np.array([r["beta_V_norm"] for r in dp])
    b_ghost = np.array([r["beta_ghost_wall"] for r in dp])
    b_89 = np.array([(8.0 / 9.0) * r["beta_delta_max_real"] for r in dp])
    b_dmax = np.array([r["beta_delta_max_real"] for r in dp])

    ax2.fill_between(deltas, b_dmax, 0.75, color="#E2E8F0", alpha=0.60, label=r"No real branch ($\Delta < 0$)")
    ax2.fill_between(deltas, b_ghost, b_dmax, color=LIGHT_RED, alpha=0.80, label=r"Real yet ghost-unstable ($\mathcal{G}^{tt} < 0$)")
    ax2.fill_between(deltas, b_norm, b_ghost, color=LIGHT_AMBER, alpha=0.65, label=r"Dynamical rescue (100% superluminal)")

    ax2.plot(deltas, b_dmax, color=SLATE, lw=2.0, marker="s", ms=4.2, label=r"Real-branch ceiling $\beta_\Delta^{\max}$")
    ax2.plot(deltas, b_89, color=PURPLE, lw=1.6, ls=":", label=r"Reference $(8/9)\,\beta_\Delta^{\max}$ benchmark")
    ax2.plot(deltas, b_ghost, color=CRIMSON, lw=2.2, marker="o", ms=4.5, label=r"Inner-wall ghost onset $\beta_{\mathrm{ghost}}^{\mathrm{wall}}$")
    ax2.plot(deltas, b_norm, color=NAVY, lw=1.7, ls="--", label=r"Norm-matched Galileon $\tilde{\alpha}^2 \beta_{\mathrm{V}}^{\mathrm{shift}}$")
    ax2.plot(deltas, b_shift, color=TEAL, lw=1.5, ls="-.", label=r"Shift-symmetric Galileon $\beta_{\mathrm{V}}^{\mathrm{shift}}$")

    th7 = s2["void_benchmark_delta_neg0p7"]["thresholds"]
    ax2.annotate(
        rf"$\delta = -0.7$: $70.7\%$ of $\beta_\Delta^{{\max}}$" + "\n" + r"($1.76\times$ ghost-free dyn. rescue)",
        xy=(0.70, th7["beta_ghost_wall"]),
        xytext=(0.31, 0.0033),
        fontsize=8.2,
        color=CRIMSON,
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.05, "connectionstyle": "arc3,rad=0.20"},
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": CRIMSON, "alpha": 0.94},
    )

    ax2.set_yscale("log")
    ax2.set_xlim(0.28, 0.92)
    ax2.set_ylim(0.0024, 0.72)
    ax2.set_xlabel(r"Central void depth $|\delta|$")
    ax2.set_ylabel(r"Vainshtein coupling $\beta$")
    ax2.set_title(r"(b) Void stability phase diagram ($\epsilon = 0.1,\; \tilde{\alpha} = 2$)")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.95, ncol=2, columnspacing=0.9, handlelength=1.8)

    fig.savefig(FIG_DIR / "fig1_void_superluminality_and_ghost_wall.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(kt: dict) -> None:
    """Fig 2: Triple-Crossing UV Positivity Disjoint-Peak Collapse on Symbiotic Halos."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"wspace": 0.28})

    bench = kt["kt1_uv_positivity_collapse"]["benchmark_halo"]
    profs = bench["profiles"]
    keys = sorted(profs.keys(), key=lambda k: profs[k]["Lambda_R_3null"])

    # Panel (a): c_r^2(x) and c_theta^2(x) showing disjoint-peak mechanism
    ax1.axhspan(0.0, 1.0, color=LIGHT_TEAL, alpha=0.34, zorder=0, label=r"Subluminal ($0 < c^2 \leq 1$)")
    ax1.axhline(1.0, color=SLATE, ls="--", lw=1.0)
    ax1.axhline(0.0, color="black", ls="-", lw=0.85)

    p0 = profs[keys[0]]
    p_mid = profs[keys[2]]
    p_fold = profs[keys[3]]
    x = np.array(p0["x"])

    ax1.plot(x, p0["cr2"], color=NAVY, lw=2.0, label=r"$c_r^2$, $\Lambda_{\mathrm{UV}} R = 0$")
    ax1.plot(x, p0["cth2"], color=NAVY, lw=1.6, ls=":", label=r"$c_\theta^2$, $\Lambda_{\mathrm{UV}} R = 0$")
    ax1.plot(x, p_mid["cr2"], color=AMBER, lw=1.9, label=rf"$c_r^2$, $\Lambda_{{\mathrm{{UV}}}} R = {p_mid['Lambda_R_3null']:.2f}$")
    ax1.plot(x, p_fold["cr2"], color=CRIMSON, lw=2.1, label=rf"$c_r^2$, $\Lambda_{{\mathrm{{UV}}}} R = {p_fold['Lambda_R_3null']:.2f}$")
    ax1.plot(x, p_fold["cth2"], color=CRIMSON, lw=1.8, ls="-.", label=rf"$c_\theta^2$, $\Lambda_{{\mathrm{{UV}}}} R = {p_fold['Lambda_R_3null']:.2f}$")

    ax1.annotate(
        "Outer shell stays\nsuperluminal ($c_r^2 > 1.33$)",
        xy=(2.05, 1.35),
        xytext=(1.60, 1.62),
        fontsize=8.3,
        color=NAVY,
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": NAVY, "alpha": 0.94},
    )
    ax1.annotate(
        r"Boundary-layer collapse" + "\n" + r"($x \approx 1$: $c_\theta^2 < 0,\; N_r \to 0^+$)",
        xy=(1.15, -0.32),
        xytext=(1.58, -0.50),
        fontsize=8.3,
        color=CRIMSON,
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": CRIMSON, "alpha": 0.94},
    )

    ax1.set_xlim(0.0, 2.8)
    ax1.set_ylim(-0.68, 1.88)
    ax1.set_xlabel(r"Dimensionless radius $x = r/R$")
    ax1.set_ylabel(r"Squared acoustic speed $c_r^2,\; c_\theta^2$")
    ax1.set_title(r"(a) Disjoint-peak collapse across halo ($\hat{\rho}_{\mathrm{in}} = 300,\; \beta = 0.5$)")
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.94, ncol=1)

    # Panel (b): Sweep of min c_r^2, min c_theta^2, max c_r^2 vs Lambda_UV * R
    sw = bench["sweep"]
    lam = np.array([r["Lambda_R_3null"] for r in sw])
    max_cr2 = np.array([r["max_cr2"] for r in sw])
    min_cr2 = np.array([r["min_cr2"] for r in sw])
    min_cth2 = np.array([r["min_cth2"] for r in sw])

    lam_ang = bench["Lambda_R_ang_3null"]
    lam_fold = bench["Lambda_R_fold_3null"]

    ax2.axvspan(lam_fold, 2.38, color="#E2E8F0", alpha=0.75, zorder=0)
    ax2.axvspan(lam_ang, lam_fold, color=LIGHT_RED, alpha=0.65, zorder=0)
    ax2.axhline(1.0, color=SLATE, ls="--", lw=1.0)
    ax2.axhline(0.0, color="black", ls="-", lw=0.85)

    ax2.plot(lam, max_cr2, color=NAVY, lw=2.2, marker="o", ms=3.8, label=r"$\max_x c_r^2(x)$ (stays $> 1.33$)")
    ax2.plot(lam, min_cr2, color=TEAL, lw=2.0, marker="s", ms=3.5, label=r"$\min_x c_r^2(x)$ (Tricomi fold)")
    ax2.plot(lam, min_cth2, color=CRIMSON, lw=2.1, marker="^", ms=3.8, label=r"$\min_x c_\theta^2(x)$ (angular instability)")

    ax2.axvline(lam_ang, color=AMBER, ls=":", lw=1.5)
    ax2.axvline(lam_fold, color=CRIMSON, ls="--", lw=1.6)
    ax2.text(lam_ang - 0.04, 1.66, rf"$c_\theta^2=0$" + "\n" + rf"${lam_ang:.2f}$", color=AMBER, fontsize=8.3, ha="right", fontweight="bold")
    ax2.text(lam_fold + 0.04, 0.78, rf"Tricomi fold" + "\n" + rf"$(\Lambda_{{\mathrm{{UV}}}}R)_{{\max}}={lam_fold:.2f}$" + "\n(no real branch)", color=CRIMSON, fontsize=8.2, ha="left", fontweight="bold", rotation=90, va="center")

    # Place 7-halo robustness inset in open band cleanly above min c_r^2 curve
    rob = kt["kt1_uv_positivity_collapse"]["robustness_grid"]
    ax_in = ax2.inset_axes([0.09, 0.515, 0.45, 0.195])
    short_lbls = [r"$\beta{=}0.1$", "Bench", r"$\beta{=}2$", r"$\epsilon{=}0.8$", r"$\epsilon{=}3$", r"$\hat{\rho}{=}100$", r"$\hat{\rho}{=}600$"]
    vals_in = [r["Lambda_R_fold_3null"] for r in rob]
    colors_in = [CRIMSON if i == 1 else NAVY for i in range(len(rob))]
    ax_in.bar(range(len(rob)), vals_in, color=colors_in, width=0.66, alpha=0.90)
    ax_in.set_xticks(range(len(rob)))
    ax_in.set_xticklabels(short_lbls, fontsize=6.3, rotation=24, ha="right")
    ax_in.set_ylabel(r"$(\Lambda_{\mathrm{UV}}R)_{\max}$", fontsize=7.0)
    ax_in.set_ylim(0, 5.2)
    ax_in.tick_params(axis="y", labelsize=6.6)
    ax_in.text(0.50, 0.87, "7-halo sweep (0 subluminal)", transform=ax_in.transAxes, fontsize=7.2, ha="center", va="center", fontweight="bold", color=NAVY)
    ax_in.grid(axis="y", alpha=0.35)
    ax_in.set_facecolor("white")

    ax2.set_xlim(0.0, 2.36)
    ax2.set_ylim(-0.32, 2.04)
    ax2.set_xlabel(r"UV cutoff ratio $\Lambda_{\mathrm{UV}} R$ (triple-crossing bound)")
    ax2.set_ylabel(r"Extremal squared acoustic speed")
    ax2.set_title(r"(b) Collapse ceiling under triple-crossing positivity")
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.94)

    fig.savefig(FIG_DIR / "fig2_uv_positivity_tricomi_collapse.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3(s2: dict, kt: dict) -> None:
    """Fig 3: Compensated HSW Void Ghost Preemption & Axisymmetric l=2 Quadrupole Anisotropy."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"wspace": 0.34})

    # Panel (a): beta_ghost_wall / beta_Delta_max across void depth for HSW(2,8) vs smooth top-hat
    hsw_sw = kt["kt2_compensated_hsw_voids"]["depth_sweep"]
    th_dp = s2["void_benchmark_delta_neg0p7"]["delta_phase_diagram"]

    d_hsw = np.array([abs(r["delta_c"]) for r in hsw_sw])
    rat_hsw = np.array([r["ghost_wall_over_delta_max"] for r in hsw_sw])
    d_th = np.array([abs(r["delta"]) for r in th_dp])
    rat_th = np.array([r["ghost_wall_over_delta_max"] for r in th_dp])

    ax1.axhline(8.0 / 9.0, color=PURPLE, ls="--", lw=1.8, label=r"Local central benchmark $8/9 \approx 0.889$")
    ax1.axhspan(8.0 / 9.0, 0.96, color="#EDE9FE", alpha=0.45, zorder=0)
    ax1.plot(d_hsw, rat_hsw, color=TEAL, lw=2.2, marker="o", ms=5.8, label=r"Compensated HSW ($\alpha_v=2,\; \beta_v=8$)")
    ax1.plot(d_th, rat_th, color=CRIMSON, lw=2.1, marker="s", ms=5.4, ls="-.", label=r"Smooth top-hat ($w = 0.05$)")

    hsw7 = [r for r in hsw_sw if abs(r["delta_c"] + 0.7) < 1e-6][0]
    hsw7_b025 = [r for r in kt["kt2_compensated_hsw_voids"]["shape_and_width_sweep"] if r["family"] == "HSW(a=2,b=8)"][0]
    ax1.annotate(
        rf"HSW ($\delta_c = -0.7$):" + "\n" + rf"$\beta_{{\mathrm{{ghost}}}}/\beta_\Delta^{{\max}} = {hsw7['ghost_wall_over_delta_max']:.3f}$" + "\n" + rf"$\max c_r^2 = {hsw7_b025['max_cr2_beta0p025']:.3f}$ ($\beta=0.025$)",
        xy=(0.70, hsw7["ghost_wall_over_delta_max"]),
        xytext=(0.31, 0.745),
        fontsize=8.3,
        color=TEAL,
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": TEAL, "alpha": 0.94},
    )
    ax1.text(0.60, 0.918, r"Reference $8/9$ fixed-$y_0$ central benchmark", color=PURPLE, fontsize=8.3, ha="center", fontweight="bold")

    ax1.set_xlim(0.26, 0.94)
    ax1.set_ylim(0.56, 0.955)
    ax1.set_xlabel(r"Central void depth $|\delta_c|$")
    ax1.set_ylabel(r"Ghost-to-real-branch ratio $\beta_{\mathrm{ghost}} / \beta_\Delta^{\max}$")
    ax1.set_title(r"(a) Ghost ceiling on compensated voids")
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=8.2, frameon=True, framealpha=0.94)

    # Panel (b): Axisymmetric l=2 / l=0 screening ratio S_2(x) / S_0(x)
    q_h = kt["kt3_axisymmetric_quadrupole"]["halo"]
    q_v = kt["kt3_axisymmetric_quadrupole"]["void"]
    xh = np.array(q_h["curve"]["x"])
    rh = np.array(q_h["curve"]["ratio"])
    xv = np.array(q_v["curve"]["x"])
    rv = np.array(q_v["curve"]["ratio"])

    ax2.axhline(1.0, color=SLATE, ls="--", lw=1.2, label=r"Isotropic baseline ($S_2 / S_0 = 1$)")
    ax2.axvline(1.0, color=SLATE, ls=":", lw=1.0)
    ax2.plot(xh, rh, color=NAVY, lw=2.3, label=r"Symbiotic halo ($\hat{\rho}_{\mathrm{in}} = 300,\; \beta = 0.5$)")
    ax2.plot(xv, rv, color=CRIMSON, lw=2.1, ls="-.", label=r"Symbiotic void ($\delta = -0.7,\; \beta = 0.025$)")

    ax2.scatter([1.0, 1.5, 2.5], [q_h["ratio_l2_over_l0_x1p0"], q_h["ratio_l2_over_l0_x1p5"], q_h["ratio_l2_over_l0_x2p5"]], color=NAVY, s=34, zorder=5)
    ax2.scatter([1.0], [q_v["ratio_l2_over_l0_x1p0"]], color=CRIMSON, s=34, zorder=5)

    ax2.annotate(
        rf"Halo edge: $S_2/S_0 = {q_h['ratio_l2_over_l0_x1p0']:.3f}$" + "\n" + r"(stiff interior $N_\theta > \epsilon\tilde{\alpha}$)",
        xy=(1.0, q_h["ratio_l2_over_l0_x1p0"]),
        xytext=(0.43, 0.72),
        fontsize=8.2,
        color=NAVY,
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.23", "fc": "white", "ec": NAVY, "alpha": 0.94},
    )
    ax2.annotate(
        rf"Outer halo shell: $S_2/S_0 = {q_h['ratio_l2_over_l0_x2p5']:.3f}$" + "\n" + rf"(soft $N_\theta$, $\max N_r/N_\theta = {q_h['max_Nr_over_Nth_anisotropy']:.2f}$)",
        xy=(2.5, q_h["ratio_l2_over_l0_x2p5"]),
        xytext=(1.68, 1.24),
        fontsize=8.1,
        color=NAVY,
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": NAVY, "alpha": 0.94},
    )
    ax2.annotate(
        rf"Void anti-screening: {q_v['ratio_l2_over_l0_x1p0']:.3f}" + "\n" + rf"$10\%$ polar vol. tide:" + "\n" + rf"{100*q_v['tidal_10pct_polar_frac_margin_erosion']:.1f}% $\mathcal{{G}}^{{tt}}$ erosion",
        xy=(1.0, q_v["ratio_l2_over_l0_x1p0"]),
        xytext=(0.42, 1.17),
        fontsize=8.0,
        color=CRIMSON,
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": CRIMSON, "alpha": 0.94},
    )

    ax2.set_xlim(0.38, 3.0)
    ax2.set_ylim(0.35, 1.40)
    ax2.set_xlabel(r"Dimensionless radius $x = r/R$")
    ax2.set_ylabel(r"Quadrupole-to-monopole screening ratio $S_2(x) / S_0(x)$")
    ax2.set_title("(b) Axisymmetric $\\ell = 2$ Monge\u2013Amp\u00e8re anisotropy")
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=8.1, frameon=True, framealpha=0.94)

    fig.savefig(FIG_DIR / "fig3_hsw_void_and_quadrupole_anisotropy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4(kt: dict) -> None:
    """Fig 4: Two-Field Canonical Kinetic Unfolding f(psi)=cosh(gamma*psi) & Schur Tachyonic Wall."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"wspace": 0.34})

    tf = kt["kt4_twofield_canonical_unfolding"]
    hp = tf["plot_profiles"]["halo"]
    x = np.array(hp["x"])

    # Panel (a): Halo fifth-force gradient & canonical kinetic weight f(psi)
    l1 = ax1.plot(x, hp["yp_chameleon"], color=SLATE, lw=1.7, ls="--", label=r"Pure Chameleon ($\beta = 0$)")
    l2 = ax1.plot(x, hp["yp_singlefield_sym"], color=CRIMSON, lw=2.0, ls="-.", label=r"Single-field symbiosis ($\beta = 0.5$, superluminal)")
    l3 = ax1.plot(x, hp["yp_twofield_cosh"], color=NAVY, lw=2.3, label=r"Two-field canonical ($\gamma = 0.18$, $c^2 \equiv 1$)")

    ax1_r = ax1.twinx()
    l4 = ax1_r.plot(x, hp["f_psi_halo"], color=TEAL, lw=2.1, ls=":", label=r"Kinetic weight $f(\psi) = \cosh(\gamma\psi)$")
    ax1_r.set_ylabel(r"Canonical kinetic weight $f(\psi)$", color=TEAL)
    ax1_r.tick_params(axis="y", labelcolor=TEAL)
    ax1_r.set_ylim(0.5, 11.4)

    f0_halo = tf["halo_selected_stable"]["max_f_psi"]
    ax1.annotate(
        rf"Core kinetic boost $f(\psi_0) = {f0_halo:.2f}$" + "\n" + r"(exact $c_r^2 \equiv c_\theta^2 \equiv 1$, $S_{\mathrm{Schur}} > 0$)",
        xy=(0.35, 7.60),
        xycoords=ax1_r.transData,
        xytext=(1.22, 5.85),
        textcoords=ax1_r.transData,
        fontsize=8.2,
        color=TEAL,
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": TEAL, "alpha": 0.94},
    )

    ax1.set_xlim(0.0, 2.8)
    ax1.set_ylim(0.0, 42.5)
    ax1.set_xlabel(r"Dimensionless radius $x = r/R$")
    ax1.set_ylabel(r"Fifth-force gradient $y'(x)$")
    ax1.set_title(r"(a) Halo screening in luminal two-field unfolding")
    ax1.grid(True)

    lines = l1 + l2 + l3 + l4
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right", fontsize=7.8, frameon=True, framealpha=0.94)

    # Panel (b): Void Schur-complement tachyonic boundary vs g_int
    gsw = tf["void_g_int_tachyonic_sweep"]
    gs = np.array([r["g_int"] for r in gsw])
    s_full = np.array([r["min_full_schur"] for r in gsw])
    fmax = np.array([r["max_f_psi"] for r in gsw])
    g_crit = tf["void_selected_stable"]["g_tach_core_selfconsistent"]

    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.axhspan(-3.4, 0.0, color=LIGHT_RED, alpha=0.52, zorder=0)
    ax2.axvspan(0.0, g_crit, color=LIGHT_TEAL, alpha=0.20, zorder=0)
    ax2.axvline(g_crit, color=CRIMSON, ls="--", lw=1.6)

    p1 = ax2.plot(gs, s_full, color=NAVY, lw=2.3, marker="o", ms=4.5, label=r"Completed-square $\min_x S_{\mathrm{Schur}}$")
    ax2_r = ax2.twinx()
    p2 = ax2_r.plot(gs, fmax, color=AMBER, lw=1.9, ls="-.", marker="s", ms=3.8, label=r"Peak kinetic weight $\max_x f(\psi)$")
    ax2_r.axhline(np.sqrt(2.0), color=AMBER, ls=":", lw=1.3)
    ax2_r.set_ylabel(r"Peak kinetic weight $\max_x f(\psi)$", color=AMBER)
    ax2_r.tick_params(axis="y", labelcolor=AMBER)
    # Shift secondary y-axis so f=1 sits comfortably above the lower-left legend
    ax2_r.set_ylim(0.62, 2.02)

    ax2.annotate(
        rf"Self-consistent core wall" + "\n" + rf"$g_{{\mathrm{{tach}}}}^{{\mathrm{{core}}}} = {g_crit:.3f}$",
        xy=(g_crit, 0.0),
        xytext=(0.68, -2.02),
        fontsize=8.1,
        color=CRIMSON,
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.05, "connectionstyle": "arc3,rad=0.14"},
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": CRIMSON, "alpha": 0.96},
    )
    ax2.text(0.55, 1.45, "Tachyon-free &\nluminal ($c^2 \\equiv 1$)", color=TEAL, fontsize=8.5, fontweight="bold", ha="center")
    ax2_r.text(0.06, np.sqrt(2.0) + 0.04, r"Inflection $f = \sqrt{2}$ ($(1/f)'' = 0$)", color=AMBER, fontsize=8.0, fontweight="bold")

    ax2.set_xlim(0.0, 2.30)
    ax2.set_ylim(-3.35, 3.45)
    ax2.set_xlabel(r"Two-field potential mixing coupling $g_{\mathrm{int}}$")
    ax2.set_ylabel(r"Minimum Schur complement $\min_x S_{\mathrm{Schur}}$")
    ax2.set_title(r"(b) Void Schur-complement stability boundary ($\gamma = 8,\; m_\psi = 2$)")
    ax2.grid(True)

    lines2 = p1 + p2
    labels2 = [l.get_label() for l in lines2]
    ax2.legend(lines2, labels2, loc="lower left", fontsize=8.0, frameon=True, framealpha=0.95)

    fig.savefig(FIG_DIR / "fig4_twofield_canonical_unfolding.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    enforce_thread_caps(max_threads=2)
    t0 = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    s2 = json.loads((STREAM_DIR / "02_solve.json").read_text(encoding="utf-8"))
    kt = json.loads((STREAM_DIR / "03_kill_tests.json").read_text(encoding="utf-8"))

    with stage_timeout(60, label="generate_4_figures"):
        make_fig1(s2)
        make_fig2(kt)
        make_fig3(s2, kt)
        make_fig4(kt)

    elapsed = time.perf_counter() - t0
    print(f"Stage 4 (04_figures.py) generated 4 publication figures in {elapsed:.2f}s -> {FIG_DIR.name}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
