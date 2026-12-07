#!/usr/bin/env python3
"""Stage 4: Publication-Grade 300-DPI Figures for Stream ws_17_coreshell_csl_dp_inversion.

Generates four clean, self-contained figures with >= 10pt typography, colorblind-safe
palettes, zero internal lab codes, zero Unicode em-dashes, and zero overlapping labels:
  - figures/fig1_rayleigh_counterexample_phase_map.png
  - figures/fig2_shell_double_crossing_and_multilayer.png
  - figures/fig3_nanoparticle_materials_and_tolerances.png
  - figures/fig4_kurtosis_unravelling_and_thermal_wall.png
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
import matplotlib.patheffects as patheffects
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

FIG_DIR = HERE_DIR / "figures"

# Colorblind-safe academic palette
NAVY = "#1B365D"
CRIMSON = "#B8293D"
TEAL = "#0E7C7B"
AMBER = "#D97706"
SLATE = "#475569"
PURPLE = "#6D28D9"
FOREST = "#15803D"
LIGHT_TEAL = "#CCFBF1"
LIGHT_AMBER = "#FEF3C7"
LIGHT_RED = "#FDE8E8"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
            "mathtext.fontset": "stix",
            "font.size": 10.5,
            "axes.titlesize": 11.3,
            "axes.labelsize": 10.8,
            "xtick.labelsize": 10.0,
            "ytick.labelsize": 10.0,
            "legend.fontsize": 9.1,
            "axes.linewidth": 0.95,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.32,
            "savefig.dpi": 300,
            "figure.dpi": 150,
        }
    )


def make_fig1(d2: dict[str, Any]) -> Path:
    """Fig 1: (a) 2D (f, eta) Rayleigh landscape at s=2.5, a=0.2; (b) Global (s, a) phase diagram."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"wspace": 0.30})

    # Panel (a): 2D (f, eta) landscape at s = 2.5, a = 0.2
    land = d2["ce2_landscape_s2p5_a0p2"]
    f_arr = np.array(land["f_grid"])
    eta_arr = np.array(land["eta_grid"])
    a_mat = np.array(land["A_grid"]).T  # shape (len(eta), len(f))

    levels = np.linspace(0.40, 1.12, 19)
    cf1 = ax1.contourf(f_arr, eta_arr, a_mat, levels=levels, cmap="YlGnBu", extend="min")
    cs1 = ax1.contour(f_arr, eta_arr, a_mat, levels=[0.80, 1.00, 1.05, 1.10], colors="black", linewidths=0.8, alpha=0.70)
    cl1 = ax1.clabel(cs1, fmt="%.2f", fontsize=8.6, manual=[(0.56, 0.14), (0.76, 15.0), (0.64, 4.4), (0.72, 1.8)])
    for txt_lbl in cl1:
        txt_lbl.set_path_effects([patheffects.withStroke(linewidth=2.2, foreground="white")])

    # Plot Rayleigh ridge eta_*(f) where interior
    ridge_f = [r["f"] for r in land["rayleigh_ridge"] if 0.012 < r["eta_star"] < 98.0]
    ridge_eta = [r["eta_star"] for r in land["rayleigh_ridge"] if 0.012 < r["eta_star"] < 98.0]
    ax1.plot(ridge_f, ridge_eta, color=CRIMSON, lw=2.2, ls="--", label=r"Rayleigh ridge $\eta_*(f)$")
    ax1.axhline(1.0, color=SLATE, lw=1.1, ls=":", label=r"Homogeneous ($\eta = 1$, $\mathcal{A} = 1$)")

    ce2 = next(c for c in d2["counterexample_55d_certificates"] if c["id"] == "CE2_s2p5_a0p2")
    ax1.scatter(
        [ce2["f_star_float"]],
        [ce2["eta_star_float"]],
        s=115,
        marker="*",
        color="#FFFBEB",
        edgecolor=CRIMSON,
        linewidth=1.5,
        zorder=6,
        label=rf"Global max $\mathcal{{A}}^* = {ce2['A_star_float']:.4f}$",
    )
    ax1.annotate(
        rf"Interior global max" + "\n" + rf"$(f^* = {ce2['f_star_float']:.3f},\; \eta^* = {ce2['eta_star_float']:.2f})$" + "\n" + rf"$+{ce2['interior_gain_over_extremes_pct']:.1f}\%$ over extremes",
        xy=(ce2["f_star_float"], ce2["eta_star_float"]),
        xytext=(0.10, 8.5),
        fontsize=9.0,
        color=NAVY,
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.15},
        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": CRIMSON, "alpha": 0.99},
        zorder=10,
    )

    cb1 = fig.colorbar(cf1, ax=ax1, pad=0.02)
    cb1.set_label(r"Amplification factor $\mathcal{A}_{f,\eta}(2.5,\,0.2)$", fontsize=10.0)
    ax1.set_yscale("log")
    ax1.set_xlim(0.04, 0.96)
    ax1.set_ylim(0.01, 100.0)
    ax1.set_xlabel(r"Core radius fraction $f = R_{\mathrm{core}} / R$")
    ax1.set_ylabel(r"Core-to-shell density ratio $\eta = \rho_{\mathrm{core}} / \rho_{\mathrm{shell}}$")
    ax1.set_title(r"(a) Core-shell landscape ($s = 2.5,\; a = 0.2,\; M = 100$)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94)

    # Panel (b): Global (s, a) phase diagram of interior gain % over extreme branches
    pd = d2["phase_diagram_600pt"]
    s_g = np.array(pd["s_grid"])
    a_g = np.array(pd["a_grid"])
    gain_mat = np.array(pd["interior_gain_pct_grid"])
    reg_mat = np.array(pd["regime_code_grid"])

    cf2 = ax2.contourf(
        s_g,
        a_g,
        np.maximum(0.0, gain_mat),
        levels=np.linspace(0.0, 13.0, 27),
        cmap="YlOrRd",
    )
    # Exact single-line boundary enclosing the strict interior counterexample island (1 < eta* < M)
    ax2.contour(s_g, a_g, (reg_mat == 1).astype(float), levels=[0.5], colors=[CRIMSON], linewidths=1.5, linestyles=["--"])

    # Mark certified 55-digit counterexamples with clean non-overlapping callout offsets
    ce_markers = [
        ("CE1_s2p0_a0p2", (-1.75, 0.48), r"$(2.0, 0.2)$: $+5.9\%$"),
        ("CE2_s2p5_a0p2", (0.95, 0.48), r"$(2.5, 0.2)$: $+10.6\%$"),
        ("CE3_s3p0_a0p2", (0.90, 0.06), r"$(3.0, 0.2)$: $+8.0\%$"),
        ("CE4_s2p5_a1p0", (0.85, 0.22), r"$(2.5, 1.0)$: $+1.1\%$"),
    ]
    ce_lookup = {c["id"]: c for c in d2["counterexample_55d_certificates"]}
    for cid, (dx_t, dy_t), txt in ce_markers:
        c = ce_lookup[cid]
        ax2.scatter([c["s"]], [c["a"]], s=65, color="white", edgecolor=NAVY, linewidth=1.5, zorder=6)
        ax2.annotate(
            txt,
            xy=(c["s"], c["a"]),
            xytext=(c["s"] + dx_t, c["a"] + dy_t),
            fontsize=8.8,
            color=NAVY,
            arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 0.95},
            bbox={"boxstyle": "round,pad=0.20", "fc": "white", "ec": NAVY, "alpha": 0.92},
        )

    ax2.text(0.42, 2.15, "Extreme shell\noptimal\n" + r"($\eta^* = M^{-1}$)", fontsize=9.2, color=NAVY, fontweight="bold",
             bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": NAVY, "alpha": 0.88})
    ax2.text(4.25, 2.05, "Extreme core\noptimal\n" + r"($\eta^* = M$)", fontsize=9.2, color=SLATE, fontweight="bold",
             bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": SLATE, "alpha": 0.88})
    ax2.text(1.72, 1.68, "Interior counterexample\nisland " + r"($1 < \eta^* < M$)", fontsize=9.0, color=CRIMSON, fontweight="bold",
             bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": CRIMSON, "alpha": 0.90})

    cb2 = fig.colorbar(cf2, ax=ax2, pad=0.02)
    cb2.set_label(r"Interior gain over extreme branches (%)", fontsize=10.0)
    ax2.set_xlim(0.2, 6.0)
    ax2.set_ylim(0.05, 2.5)
    ax2.set_xlabel(r"Dimensionless radius $s = R / r_C$")
    ax2.set_ylabel(r"Dimensionless separation $a = \Delta x / R$")
    ax2.set_title(r"(b) Global 2D refutation phase map ($M = 100$)")

    out = FIG_DIR / "fig1_rayleigh_counterexample_phase_map.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2(d1: dict[str, Any], d2: dict[str, Any], d3: dict[str, Any]) -> Path:
    """Fig 2: (a) Shell double-crossing vs dense-core monotonic crossing; (b) N-layer profile convergence."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"wspace": 0.28})

    cross_map = {c["label"]: c for c in d2["crossing_loci_55d"]}
    c_core2 = cross_map["dense_core_table1_f0p2_eta100_a1"]
    c_core5 = cross_map["dense_core_f0p5_eta100_a1"]
    c_sh80 = cross_map["shell_double_cross_f0p8_eta0p1_a1"]
    c_sh85 = cross_map["shell_double_cross_f0p85_eta0p05_a1"]
    c_sh90 = cross_map["shell_table1_f0p9_eta0p02_a1"]

    ax1.axhline(1.0, color="black", lw=1.2, ls="--", label=r"Homogeneous baseline ($\mathcal{A} = 1$)")
    ax1.plot(c_core2["curve_s"], c_core2["curve_A"], color=NAVY, lw=2.1, label=r"Dense core ($f = 0.2,\; \eta = 100$)")
    ax1.plot(c_core5["curve_s"], c_core5["curve_A"], color=PURPLE, lw=1.9, ls="-.", label=r"Dense core ($f = 0.5,\; \eta = 100$)")
    ax1.plot(c_sh80["curve_s"], c_sh80["curve_A"], color=CRIMSON, lw=2.4, label=r"Hollow shell ($f = 0.80,\; \eta = 0.10$)")
    ax1.plot(c_sh85["curve_s"], c_sh85["curve_A"], color=AMBER, lw=1.9, ls="--", label=r"Hollow shell ($f = 0.85,\; \eta = 0.05$)")
    ax1.plot(c_sh90["curve_s"], c_sh90["curve_A"], color=TEAL, lw=1.9, ls=":", label=r"Thin shell ($f = 0.90,\; \eta = 0.02$)")

    # Mark exact double-crossing roots of f=0.80, eta=0.10
    r1, r2 = c_sh80["crossing_s_roots"]
    ax1.scatter([r1, r2], [1.0, 1.0], s=65, color=CRIMSON, zorder=6)
    ax1.annotate(
        rf"Double crossing:" + "\n" + rf"$s_{{*,1}} = {r1:.3f}$, $s_{{*,2}} = {r2:.3f}$",
        xy=(r1, 1.0),
        xytext=(0.08, 0.42),
        fontsize=9.0,
        color=CRIMSON,
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.05},
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": CRIMSON, "alpha": 0.94},
    )
    ax1.annotate(
        "",
        xy=(r2, 1.0),
        xytext=(0.72, 0.52),
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.05},
    )

    t2_bench = d1["theorem2_asymptotics_and_double_crossing"]["double_crossing_shell_f0p8_eta0p1_a1_benchmarks"]
    ax1.axhline(t2_bench["A_at_s_to_inf_exact"], color=CRIMSON, lw=1.0, ls=":", alpha=0.65)
    ax1.annotate(
        rf"$s\to\infty$ limit ({t2_bench['A_at_s_to_inf_exact']:.2f})" + "\n" + r"for $f = 0.80,\; \eta = 0.10$",
        xy=(38.0, t2_bench["A_at_s_to_inf_exact"]),
        xytext=(7.8, 0.44),
        fontsize=8.5,
        color=CRIMSON,
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 0.95},
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": CRIMSON, "alpha": 0.94},
    )

    ax1.set_xscale("log")
    ax1.set_xlim(0.05, 50.0)
    ax1.set_ylim(0.15, 3.85)
    ax1.set_xlabel(r"Dimensionless radius $s = R / r_C$")
    ax1.set_ylabel(r"Amplification factor $\mathcal{A}_{f,\eta}(s,\; a = 1)$")
    ax1.set_title(r"(a) Dense-core crossing vs. shell double crossing ($a = 1$)")
    ax1.grid(True)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94)

    # Panel (b): Multi-shell N = 2, 3, 5, 10, 20 radial optimization
    ml_ce2 = next(m for m in d3["kt1"]["multilayer_continuous_generalization"] if m["benchmark"] == "CE2_s2p5_a0p2")
    ml_ce1 = next(m for m in d3["kt1"]["multilayer_continuous_generalization"] if m["benchmark"] == "CE1_s2p0_a0p2")

    ns = [r["N_layers"] for r in ml_ce2["ladder"]]
    phys_ce2 = [r["A_physical_nonneg_M100"] for r in ml_ce2["ladder"]]
    ceil_ce2 = [r["A_unconstrained_signed_rayleigh_ceiling"] for r in ml_ce2["ladder"]]
    phys_ce1 = [r["A_physical_nonneg_M100"] for r in ml_ce1["ladder"]]
    ceil_ce1 = [r["A_unconstrained_signed_rayleigh_ceiling"] for r in ml_ce1["ladder"]]

    ax2.plot(ns, phys_ce2, color=CRIMSON, lw=2.2, marker="o", ms=5.0, zorder=4, label=r"Nonnegative bounded shells ($s=2.5, a=0.2$)")
    ax2.plot(
        ns,
        ceil_ce2,
        color=CRIMSON,
        lw=1.5,
        ls="--",
        marker="s",
        ms=8.6,
        markerfacecolor="none",
        markeredgewidth=1.7,
        zorder=5,
        label=r"Unconstrained Rayleigh ceiling ($s=2.5, a=0.2$)",
    )
    ax2.axhline(ml_ce2["A_opt_2layer"], color=CRIMSON, lw=1.0, ls=":", alpha=0.75)

    ax2.plot(ns, phys_ce1, color=NAVY, lw=2.1, marker="o", ms=5.0, zorder=4, label=r"Nonnegative bounded shells ($s=2.0, a=0.2$)")
    ax2.plot(
        ns,
        ceil_ce1,
        color=NAVY,
        lw=1.5,
        ls="--",
        marker="s",
        ms=8.6,
        markerfacecolor="none",
        markeredgewidth=1.7,
        zorder=5,
        label=r"Unconstrained Rayleigh ceiling ($s=2.0, a=0.2$)",
    )
    ax2.axhline(1.0, color=SLATE, lw=1.0, ls=":")

    sat_pct = ml_ce2["ladder"][-1]["two_layer_saturation_of_phys_N_pct"]
    y_max_b = max(max(ceil_ce2), max(phys_ce2)) * 1.06
    ax2.annotate(
        rf"2-layer step captures {sat_pct:.1f}%" + "\n" + r"of $N=20$ uniform-shell $(\mathcal{A}-1)$",
        xy=(20, phys_ce2[-1]),
        xytext=(6.6, phys_ce2[-1] - 0.048),
        fontsize=8.9,
        color=NAVY,
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": CRIMSON, "alpha": 0.94},
    )

    ax2.set_xticks(ns)
    ax2.set_xlim(1.3, 21.0)
    ax2.set_ylim(0.995, max(y_max_b, 1.24))
    ax2.set_xlabel(r"Number of concentric radial shells $N$")
    ax2.set_ylabel(r"Optimal amplification factor $\mathcal{A}_{\max}^{(N)}$")
    ax2.set_title(r"(b) Multi-shell radial optimization ($N \leq 20,\; M = 100$)")
    ax2.grid(True)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=8.6)

    out = FIG_DIR / "fig2_shell_double_crossing_and_multilayer.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3(d3: dict[str, Any]) -> Path:
    """Fig 3: (a) Crystallographic core-shell materials across R; (b) Fabrication & wavepacket tolerances."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"wspace": 0.28})

    mat_map = {m["material_id"]: m for m in d3["kt2"]["material_radius_table"]}
    style_specs = [
        ("Al2O3_SiO2", TEAL, "-", "o", r"$\mathrm{Al_2O_3 / SiO_2}$ ($\eta = 1.80$)"),
        ("ZrO2_SiO2", CRIMSON, "-", "s", r"$\mathrm{ZrO_2 / SiO_2}$ ($\eta = 2.58$)"),
        ("HfO2_SiO2", PURPLE, "-", "^", r"$\mathrm{HfO_2 / SiO_2}$ ($\eta = 4.40$)"),
        ("Au_SiO2", AMBER, "--", "D", r"$\mathrm{Au / SiO_2}$ ($\eta = 8.77$)"),
        ("Pt_SiO2", SLATE, "-.", "v", r"$\mathrm{Pt / SiO_2}$ ($\eta = 9.75$)"),
        ("Hollow_SiO2", NAVY, ":", "x", r"Hollow $\mathrm{SiO_2}$ ($f = 0.85$)"),
    ]
    ax1.axhline(1.0, color="black", lw=1.2, ls="--", label=r"Homogeneous $\mathrm{SiO_2}$ ($\mathcal{A} = 1$)")
    for mid, col, ls, mk, lbl in style_specs:
        rows = mat_map[mid]["radius_sweep"]
        rs = [r["R_nm"] for r in rows]
        avals = [r["A_at_f_nominal"] for r in rows]
        ax1.plot(rs, avals, color=col, ls=ls, marker=mk, ms=5.5, lw=2.0, label=lbl)

    al200 = next(r for r in mat_map["Al2O3_SiO2"]["radius_sweep"] if r["R_nm"] == 200.0)["A_at_f_nominal"]
    au200 = next(r for r in mat_map["Au_SiO2"]["radius_sweep"] if r["R_nm"] == 200.0)["A_at_f_nominal"]
    gain_al_vs_au = 100.0 * (al200 - au200) / au200
    ax1.annotate(
        rf"$R = 200\,\mathrm{{nm}}$: $\mathrm{{Al_2O_3/SiO_2}}$" + "\n" + rf"beats $\mathrm{{Au/SiO_2}}$ by $+{gain_al_vs_au:.1f}\%$",
        xy=(200.0, al200),
        xytext=(112.0, 1.33),
        fontsize=8.9,
        color=TEAL,
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": TEAL, "alpha": 0.94},
    )

    ax1.set_xlim(90.0, 515.0)
    ax1.set_ylim(-0.03, 1.56)
    ax1.set_xlabel(r"Outer nanoparticle radius $R$ (nm) [$r_C = 100\,\mathrm{nm}$]")
    ax1.set_ylabel(r"Amplification factor $\mathcal{A}_{f,\eta}$ ($\Delta x = 0.2 R$; $f = 0.66$ oxides/metals)")
    ax1.set_title(r"(a) Crystallographic core-shell materials vs. radius")
    ax1.grid(True)
    ax1.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.95, fontsize=7.8, columnspacing=0.8, labelspacing=0.35)

    # Panel (b): Wavepacket dispersion, graded interdiffusion, core decentering, and eccentricity
    wp_rows = next(w for w in d3["kt3"]["finite_wavepacket_sweeps"] if w["benchmark"] == "CE2_s2p5_a0p2")["sweep"]
    grad_rows = d3["kt2"]["graded_interdiffusion_sweep"]
    dec_rows = d3["kt3"]["core_decentering_rotational_sweep"]
    ecc_rows = d3["kt2"]["spheroidal_eccentricity_sweep"]

    ax2.axhline(1.0, color="black", lw=1.2, ls="--", label=r"Homogeneous baseline ($\mathcal{A} = 1$)")
    ax2.plot(
        [r["sigma_wp_over_R"] for r in wp_rows],
        [r["A_fixed_oxide_particle"] for r in wp_rows],
        color=CRIMSON,
        lw=2.2,
        marker="o",
        ms=5.8,
        label=r"CoM wavepacket width $\sigma_{\mathrm{wp}} / R$",
    )
    ax2.plot(
        [r["sigma_int_over_R"] for r in grad_rows],
        [r["A_graded"] for r in grad_rows],
        color=TEAL,
        lw=2.1,
        marker="s",
        ms=5.5,
        label=r"Graded interface width $\sigma_{\mathrm{int}} / R$",
    )
    ax2.plot(
        [r["d_off_over_R"] for r in dec_rows],
        [r["A_rot_averaged"] for r in dec_rows],
        color=NAVY,
        lw=2.0,
        ls="-.",
        marker="^",
        ms=5.8,
        label=r"Core decentering $d_{\mathrm{off}} / R$ ($S^2$ avg.)",
    )
    ax2.plot(
        [r["eccentricity_e"] for r in ecc_rows],
        [r["A_S2_orientation_averaged"] for r in ecc_rows],
        color=AMBER,
        lw=2.0,
        ls=":",
        marker="D",
        ms=5.2,
        label=r"Spheroidal eccentricity $e$ ($S^2$ avg.)",
    )

    ax2.axvspan(0.0, 0.08, color=LIGHT_TEAL, alpha=0.38, zorder=0)
    ax2.text(0.010, 1.006, "Cooled &\nsynthesis\nwindow", fontsize=8.6, color=TEAL, fontweight="bold")
    wp30 = next(r["A_fixed_oxide_particle"] for r in wp_rows if abs(r["sigma_wp_over_R"] - 0.30) < 1e-9)
    ax2.annotate(
        r"$\sigma_{\mathrm{wp}}/R \geq 0.30$: $0\%$ interior gain" + "\n" + r"(extreme core $\eta^* = M$ wins)",
        xy=(0.30, wp30),
        xytext=(0.165, 1.046),
        fontsize=8.6,
        color=CRIMSON,
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.05},
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": CRIMSON, "alpha": 0.94},
    )

    ax2.set_xlim(-0.01, 0.52)
    ax2.set_ylim(0.965, 1.138)
    ax2.set_xlabel(r"Dimensionless imperfection or dispersion parameter")
    ax2.set_ylabel(r"Amplification $\mathcal{A}$ ($\mathrm{ZrO_2/SiO_2}$, $R = 250\,\mathrm{nm}$)")
    ax2.set_title(r"(b) Fixed-nanoparticle dispersion & synthesis tolerances")
    ax2.grid(True)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.6)

    out = FIG_DIR / "fig3_nanoparticle_materials_and_tolerances.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig4(d1: dict[str, Any], d3: dict[str, Any]) -> Path:
    """Fig 4: (a) Kurtosis & eighth-moment optimal shot window vs mu; (b) Thermal dilution & UHV walls."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), gridspec_kw={"wspace": 0.34})

    # Panel (a): Shot count N_5sigma^{H1}(mu, 0) vs N_5sigma^{null}(mu, 0) + MC excess kurtosis on twin axis
    mu_cont = np.geomspace(0.08, 25.0, 220)
    n5_null_c = (200.0 / 3.0) * (mu_cont**2)
    n5_h1_c = (200.0 / 3.0) * (mu_cont**2) + 600.0 * mu_cont + (2750.0 / 3.0) + 275.0 / (3.0 * mu_cont)

    ax1.plot(mu_cont, n5_h1_c, color=NAVY, lw=2.3, label=r"Exact 8th-moment $N_{5\sigma}^{H_1}(\mu, 0)$")
    ax1.plot(mu_cont, n5_null_c, color=SLATE, lw=1.8, ls="--", label=r"Gaussian-null $N_{5\sigma}^{\mathrm{null}}(\mu, 0) = \frac{200}{3}\mu^2$")

    kb = d1["theorem3_cumulants_and_kurtosis_variance"]["mpmath_55d_kurtosis_benchmarks"]
    mu_opt = kb["mu_opt_clean_r0_float"]
    n5_min = kb["min_N5sigma_H1_clean_r0"]
    ax1.scatter([mu_opt], [n5_min], s=95, marker="*", color=AMBER, edgecolor=NAVY, linewidth=1.2, zorder=6)
    ax1.annotate(
        rf"Exact optimal window" + "\n" + rf"$\mu_{{\mathrm{{opt}}}} = {mu_opt:.3f}$ ({n5_min:.0f} shots)",
        xy=(mu_opt, n5_min),
        xytext=(0.105, 4300.0),
        fontsize=8.8,
        color=NAVY,
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": NAVY, "alpha": 0.94},
    )

    ax1_r = ax1.twinx()
    mc_rows = d3["kt4"]["mu_sweep_and_mc2_control"]
    ax1_r.plot(mu_cont, 3.0 / mu_cont, color=CRIMSON, lw=1.7, ls="-.", alpha=0.85, label=r"Exact $\gamma_2 = 3/\mu$")
    ax1_r.scatter(
        [r["mu"] for r in mc_rows],
        [r["gamma2_ru_mc"] for r in mc_rows],
        color=CRIMSON,
        marker="o",
        s=42,
        zorder=5,
        label=r"Poisson-kick MC ($2\times 10^5$ shots)",
    )
    null_se = math.sqrt(24.0 / float(d3["kt4"]["N_traj"]))
    ax1_r.axhline(null_se, color=TEAL, lw=1.15, ls=":", alpha=0.85, label=r"Null $1\sigma$ SE ($\sqrt{24/N}$)")
    ax1_r.scatter(
        [r["mu"] for r in mc_rows],
        [abs(r["gamma2_ctrl_mc"]) for r in mc_rows],
        color=TEAL,
        marker="^",
        s=40,
        zorder=5,
        label=r"Matched Wiener control $|\hat{\gamma}_2|$",
    )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1_r.set_yscale("log")
    ax1.set_xlim(0.08, 25.0)
    ax1.set_ylim(20.0, 6.0e6)
    ax1_r.set_ylim(4e-4, 300.0)
    ax1.set_xlabel(r"Mean Poisson kick count $\mu = \gamma_{\mathrm{kick}}\tau$")
    ax1.set_ylabel(r"Required $5\sigma$ shot count $N_{5\sigma}$", color=NAVY)
    ax1_r.set_ylabel(r"Excess momentum kurtosis $\gamma_2$", color=CRIMSON)
    ax1.set_title(r"(a) Optimal interrogation window & MC parity ($D_{\mathrm{bg}} = 0$)")
    ax1.grid(True)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True, framealpha=0.94, fontsize=8.1)

    # Panel (b): Thermal dilution shot wall vs D_bg/D_CSL (and physical P_gas / T_int callouts)
    r_cont = np.geomspace(0.05, 60.0, 200)
    n5_h1_r = (
        (200.0 / 3.0) * ((1.0 + r_cont) ** 4)
        + 600.0 * ((1.0 + r_cont) ** 2)
        + (250.0 / 3.0) * (11.0 + 8.0 * r_cont)
        + (25.0 / 3.0) * (11.0 + 10.0 * r_cont + 35.0 * (r_cont**2)) / ((1.0 + r_cont) ** 2)
    )
    n5_null_r = (200.0 / 3.0) * ((1.0 + r_cont) ** 4)

    ax2.axhspan(1.0e6, 2.0e9, color=LIGHT_RED, alpha=0.45, zorder=0, label=r"Infeasible shot wall ($N_{5\sigma} > 10^6$)")
    ax2.axhline(1.0e6, color=CRIMSON, lw=1.3, ls=":")
    ax2.axvline(10.0, color=CRIMSON, lw=1.3, ls="--")

    ax2.plot(r_cont, n5_h1_r, color=NAVY, lw=2.3, label=r"Exact $N_{5\sigma}^{H_1}(\mu=1,\; D_{\mathrm{bg}}/D_{\mathrm{CSL}})$")
    ax2.plot(r_cont, n5_null_r, color=TEAL, lw=1.8, ls="-.", label=r"Gaussian-null $N_{5\sigma}^{\mathrm{null}}(\mu=1)$")

    dil_rows = d3["kt4"]["thermal_dilution_sweep_mu1"]
    ax2.scatter(
        [max(0.05, r["D_bg_over_D_CSL"]) for r in dil_rows if r["D_bg_over_D_CSL"] > 0],
        [r["N5sigma_H1"] for r in dil_rows if r["D_bg_over_D_CSL"] > 0],
        color=NAVY,
        s=45,
        zorder=5,
    )

    pw = d3["kt4"]["physical_cryogenic_gas_blackbody_wall"]["radius_sweep"]
    pw200 = next(r for r in pw if r["R_nm"] == 200.0)["regimes"]["GRW_1e-17"]
    pw50 = next(r for r in pw if r["R_nm"] == 50.0)["regimes"]["GRW_1e-17"]
    p200_str = f"{pw200['P_gas_4K_He_at_10x_Pa']:.1e}"
    p50_str = f"{pw50['P_gas_4K_He_at_10x_Pa']:.1e}"
    t200_val = pw200["T_int_blackbody_at_10x_K"]
    t50_val = pw50["T_int_blackbody_at_10x_K"]

    ax2.annotate(
        r"$10\times$ thermal dilution wall" + "\n"
        + rf"($N_{{5\sigma}}^{{H_1}} = 1.06\times 10^6$ at $\mu = 1$)" + "\n"
        + rf"$R=200\,\mathrm{{nm}}$: $P_{{\mathrm{{He}}}} \leq 8.5\times 10^{{-14}}\,\mathrm{{Pa}}$, $T_{{\mathrm{{int}}}} \leq {t200_val:.0f}\,\mathrm{{K}}$" + "\n"
        + rf"$R=50\,\mathrm{{nm}}$: $P_{{\mathrm{{He}}}} \leq 1.3\times 10^{{-15}}\,\mathrm{{Pa}}$, $T_{{\mathrm{{int}}}} \leq {t50_val:.0f}\,\mathrm{{K}}$",
        xy=(10.0, kb["N5sigma_H1_mu1_r10"]),
        xytext=(0.062, 2.2e7),
        fontsize=8.3,
        color=NAVY,
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.15},
        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": CRIMSON, "alpha": 0.96},
    )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.05, 60.0)
    ax2.set_ylim(60.0, 1.5e9)
    ax2.set_xlabel(r"Background-to-CSL diffusion ratio $D_{\mathrm{bg}} / D_{\mathrm{CSL}}$")
    ax2.set_ylabel(r"Required $5\sigma$ shot count $N_{5\sigma}$ ($\mu = 1$)")
    ax2.set_title(r"(b) Environmental thermal dilution wall ($\propto (1 + r)^4$)")
    ax2.grid(True)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.4)

    out = FIG_DIR / "fig4_kurtosis_unravelling_and_thermal_wall.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    enforce_thread_caps(max_threads=2)
    t0 = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    d1 = json.loads((HERE_DIR / "01_derive.json").read_text(encoding="utf-8"))
    d2 = json.loads((HERE_DIR / "02_solve.json").read_text(encoding="utf-8"))
    d3 = json.loads((HERE_DIR / "03_kill_tests.json").read_text(encoding="utf-8"))

    with stage_timeout(120, label="04_generate_all_figures"):
        f1 = make_fig1(d2)
        f2 = make_fig2(d1, d2, d3)
        f3 = make_fig3(d3)
        f4 = make_fig4(d1, d3)

    elapsed = time.perf_counter() - t0
    print(f"[04_figures] PASS in {elapsed:.2f}s:")
    for fp in (f1, f2, f3, f4):
        print(f"  -> {fp.name} ({fp.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
