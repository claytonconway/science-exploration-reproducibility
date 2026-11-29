#!/usr/bin/env python3
"""Stage 4 Publication Figure Generator for Stream ws_01_tur_solid_electrolytes.

Renders 4 crisp, colorblind-safe, 300-DPI publication figures into figures/:
  1. fig1_ness_fano_tur_curves.png
  2. fig2_frequency_resolved_macdonald_spectra.png
  3. fig3_coulomb_and_floquet_gb_rescue.png
  4. fig4_nanopore_joule_snr_operating_window.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
SOLVE_JSON = OUT_DIR / "02_solve.json"
KT_JSON = OUT_DIR / "03_kill_tests.json"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.1,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.4,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
        "axes.linewidth": 0.9,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.28,
        "lines.linewidth": 1.9,
        "savefig.dpi": 300,
    }
)

COLORS_M = {
    1: "#1f4e79",  # Muted deep navy
    2: "#008080",  # Teal
    3: "#c0392b",  # Vermilion red
    4: "#7d3c98",  # Deep plum
}


def make_fig1(solve_d: dict[str, object]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.3), constrained_layout=True)

    # Panel (a): Unconfounded Equilibrium Haven ratio map H_R(m, c) at matched D_sigma & gamma_perp = 2.0
    ax = axes[0, 0]
    hmap = solve_d["haven_ratio_map_2x5"]
    c_vals = [r["c"] for r in hmap]
    markers = {1: "o", 2: "s", 3: "^", 4: "D"}
    for m_val in [1, 2, 3, 4]:
        ax.plot(
            c_vals,
            [r[f"H_R_m{m_val}"] for r in hmap],
            marker=markers[m_val],
            markersize=5.2,
            color=COLORS_M[m_val],
            label=f"m = {m_val} ({'single-ion' if m_val == 1 else f'{m_val}-ion string'})",
        )
    ax.axhline(1.0, color="#555555", linestyle=":", linewidth=1.0, label="Nernst-Einstein H_R = 1")
    ax.axvline(0.5, color="#888888", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.set_xlabel("Mobile-cation filling fraction c = N / (2L)")
    ax.set_ylabel("Equilibrium Haven ratio H_R = D* / D_sigma")
    ax.set_title("(a) Haven-Ratio Map (Matched D_sigma & gamma_perp = 2)")
    ax.set_ylim(0.18, 1.09)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94)

    # Panel (b): High-frequency Fano plateau F_HF(A_elem) -> m
    ax = axes[0, 1]
    scan = [r for r in solve_d["affinity_scan_2x5_N5"] if r["A_elem"] >= 0.25]
    A_vals = [r["A_elem"] for r in scan]
    for m_val in [1, 2, 3, 4]:
        ax.plot(
            A_vals,
            [r[f"F_HF_m{m_val}"] for r in scan],
            marker=markers[m_val],
            markersize=4.8,
            color=COLORS_M[m_val],
            label=f"m = {m_val} (55d mpmath)",
        )
        ax.axhline(float(m_val), color=COLORS_M[m_val], linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_xlabel("Per-bond driving affinity A_elem = q E a / (k_B T)")
    ax.set_ylabel("High-frequency Fano factor F_HF")
    ax.set_title("(b) Topological Carrier-Multiplicity Plateau (F_HF -> m)")
    ax.set_ylim(0.8, 9.0)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94)

    # Panel (c): TUR quality ratio Q_TUR(A_elem) (all 44 points from 55-digit mpmath) + Gillespie KMC
    ax = axes[1, 0]
    scan_all = solve_d["affinity_scan_2x5_N5"]
    A_all = [r["A_elem"] for r in scan_all]
    for m_val in [1, 2, 3, 4]:
        ax.semilogy(
            A_all,
            [r[f"Q_TUR_m{m_val}"] for r in scan_all],
            marker=markers[m_val],
            markersize=4.4,
            color=COLORS_M[m_val],
            label=f"m = {m_val} (55d mpmath)",
        )
    kmc_d = solve_d["gillespie_kmc_131072_A1p5"]
    n_tr_kmc = kmc_d["m=1"]["n_traj"]
    for idx, m_val in enumerate([1, 2, 3, 4]):
        kr = kmc_d[f"m={m_val}"]
        q_kmc = kr["D_J"] * 1.5 / kr["J"]
        ax.semilogy(
            [1.5],
            [q_kmc],
            marker="*",
            markersize=10.5,
            linestyle="None",
            markerfacecolor="none",
            markeredgecolor="#111111",
            markeredgewidth=1.2,
            label=f"Gillespie KMC ({n_tr_kmc:,} traj)" if idx == 0 else None,
        )
    ax.axhline(1.0, color="#444444", linestyle=":", linewidth=1.1, label="TUR bound Q_TUR = 1")
    ax.set_xlabel("Per-bond driving affinity A_elem = q E a / (k_B T)")
    ax.set_ylabel("TUR quality ratio Q_TUR = D_J sigma / (k_B <J>^2)")
    ax.set_title("(c) Far-From-Equilibrium TUR Divergence & KMC Check")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94)

    # Panel (d): 3rd and 4th cumulant non-Gaussianity at A_elem = 1.5 (55-digit mpmath)
    ax = axes[1, 1]
    mp_d = solve_d["mpmath55_cumulants_A1p5"]
    x_pos = np.arange(4)
    width = 0.35
    c3_abs = [abs(mp_d[f"m={m}"]["C3_over_C2"]) for m in [1, 2, 3, 4]]
    c4_abs = [abs(mp_d[f"m={m}"]["C4_over_C2"]) for m in [1, 2, 3, 4]]
    ax.bar(x_pos - width / 2, c3_abs, width, color="#2980b9", label="|C_3 / C_2| (skewness scale)")
    ax.bar(x_pos + width / 2, c4_abs, width, color="#d35400", label="|C_4 / C_2| (kurtosis scale)")
    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["m = 1\n(control)", "m = 2\n(dimer)", "m = 3\n(trimer)", "m = 4\n(tetramer)"])
    ax.set_ylabel("Cumulant ratio magnitude (log scale)")
    ax.set_title("(d) Non-Gaussian Cumulants at A_elem = 1.5 (55d mpmath)")
    ax.set_ylim(0.5, 1.4e4)
    ax.grid(True, which="both", axis="y")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94)

    out_path = FIG_DIR / "fig1_ness_fano_tur_curves.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig2(solve_d: dict[str, object]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), constrained_layout=True)

    # Panel (a): Full-frequency MacDonald F(omega) at A_elem = 2.0 + Equilibrium Nyquist flat line
    ax = axes[0]
    spec = solve_d["macdonald_spectra"]
    omegas = spec["omegas"]
    for m_val in [1, 2, 3, 4]:
        ax.loglog(
            omegas,
            spec[f"F_A2_m{m_val}"],
            color=COLORS_M[m_val],
            label=f"m = {m_val} driven F(omega) (A_elem = 2.0)",
        )
        ax.axhline(float(m_val), color=COLORS_M[m_val], linestyle=":", linewidth=0.9, alpha=0.6)

    s_eq_norm = [s / (50.0 / 9.0) for s in spec["S_eq_m3"]]
    ax.loglog(
        omegas,
        s_eq_norm,
        color="#333333",
        linestyle="--",
        linewidth=1.4,
        label="Equilibrium S_eq(omega) / S_Nyq (all m)",
    )
    ax.set_xlabel("Angular frequency omega (dimensionless hop units)")
    ax.set_ylabel("Fano spectrum F(omega) = S_bond(omega) / <J_Q>")
    ax.set_title("(a) MacDonald-Fulling Burst-to-Multiplicity Crossover")
    ax.set_ylim(0.75, 150.0)
    ax.grid(True, which="both")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94)

    # Panel (b): Lane-mixing suppression of DC burst Fano vs strictly invariant HF topological plateau
    ax1 = axes[1]
    c_rows = solve_d["corner_frequency_scaling_m3_A2"]
    gp_vals = [r["gamma_perp"] for r in c_rows]
    f_dc_vals = [r["F_DC"] for r in c_rows]
    f_hf_vals = [r["F_HF"] for r in c_rows]
    w_half = [r["omega_half"] for r in c_rows]
    fast_floor = solve_d["fast_mixing_F_DC_floor_m3_A2"]

    l1 = ax1.semilogx(
        gp_vals,
        f_dc_vals,
        marker="o",
        markersize=5.8,
        color="#c0392b",
        label="DC burst Fano F_DC (single-lane burst breakup)",
    )
    l2 = ax1.semilogx(
        gp_vals,
        f_hf_vals,
        marker="s",
        markersize=5.4,
        color="#1f4e79",
        linestyle="--",
        label=f"HF multiplicity F_HF (invariant = {f_hf_vals[0]:.3f})",
    )
    ax1.axhline(
        fast_floor,
        color="#c0392b",
        linestyle=":",
        linewidth=1.1,
        alpha=0.78,
        label=f"Fast-mixing rung-conservation floor ({fast_floor:.1f})",
    )
    ax1.set_xlabel("Transverse lane-exchange rate gamma_perp (m = 3, A_elem = 2.0)")
    ax1.set_ylabel("Fano factor (F_DC and F_HF)", color="#111111")
    ax1.set_ylim(0.0, max(f_dc_vals) * 1.25)
    ax1.grid(True, which="both")

    ax2 = ax1.twinx()
    l3 = ax2.semilogx(
        gp_vals,
        w_half,
        marker="^",
        markersize=5.2,
        color="#008080",
        linestyle="-.",
        label="Low-freq cluster corner omega_{1/2} (rung-limited)",
    )
    ax1.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    ax1.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8"])
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax2.set_ylabel("Half-height corner omega_{1/2}", color="#008080")
    ax2.tick_params(axis="y", labelcolor="#008080")
    ax2.set_ylim(0.15, 0.72)

    lines = l1 + l2 + [ax1.lines[-1]] + l3
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="upper right", frameon=True, framealpha=0.94, fontsize=7.6)
    ax1.set_title("(b) Lane-Mixing Burst Moderation vs. Invariant F_HF")

    out_path = FIG_DIR / "fig2_frequency_resolved_macdonald_spectra.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig3(kt_d: dict[str, object]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.4), constrained_layout=True)

    kt1 = kt_d["kt1_soft_coulomb"]
    kt2 = kt_d["kt2_floquet_gb"]

    # Panel (a): KT1 Soft-Coulomb nearest-neighbor interaction sweep (shaded [0, 2.0] matching prose)
    ax = axes[0, 0]
    c_styles = {
        0.3: ("#d35400", "o"),
        0.5: ("#c0392b", "s"),
        0.7: ("#7d3c98", "^"),
    }
    ax.axvspan(0.0, 2.0, color="#e8f6f3", alpha=0.85, label="Superionic regime (V_nn <= 2 k_B T)")
    for c_val, (col, mk) in c_styles.items():
        sub = [r for r in kt1["grid"] if abs(r["c"] - c_val) < 1e-9]
        bV = [r["beta_Vnn"] for r in sub]
        ax.plot(bV, [r["F_HF_m3_A2"] for r in sub], marker=mk, color=col, label=f"m = 3, c = {c_val:.1f}")
        ax.plot(
            bV,
            [r["F_HF_m1_A2"] for r in sub],
            marker=mk,
            markersize=4.2,
            color=col,
            linestyle="--",
            alpha=0.68,
            label=f"m = 1, c = {c_val:.1f}",
        )
    ax.axhline(3.0, color="#444444", linestyle=":", linewidth=0.9)
    ax.set_xlabel("Nearest-neighbor Coulomb repulsion V_nn / (k_B T)")
    ax.set_ylabel("High-frequency Fano factor F_HF (A_elem = 2.0)")
    ax.set_title("(a) KT1: Soft-Coulomb Repulsion & Filling Boundary")
    ax.set_ylim(0.52, 3.30)
    ax.grid(True)
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.94, fontsize=7.4)

    # Panel (b): KT2 Floquet AC/Square-Wave Unjamming vs DC Space-Charge Quenching
    ax = axes[0, 1]
    fscan = kt2["floquet_frequency_scan_A10_kappa2"]
    w_drv = [r["omega_drive"] for r in fscan]
    dc_m3 = 100.0 * kt2["dc_jammed_baselines_A10_kappa2"]["m=3"]["dS_HF_over_Nyquist"]
    dc_m1 = 100.0 * kt2["dc_jammed_baselines_A10_kappa2"]["m=1"]["dS_HF_over_Nyquist"]

    ax.semilogx(
        w_drv,
        [100.0 * r["sq_dS_HF_over_Nyq_m3"] for r in fscan],
        marker="o",
        color="#c0392b",
        label="Floquet bipolar square (m = 3)",
    )
    ax.semilogx(
        w_drv,
        [100.0 * r["sin_dS_HF_over_Nyq_m3"] for r in fscan],
        marker="^",
        color="#d35400",
        linestyle="-.",
        label="Floquet sinusoidal AC (m = 3)",
    )
    ax.semilogx(
        w_drv,
        [100.0 * r["sq_dS_HF_over_Nyq_m1"] for r in fscan],
        marker="s",
        color="#1f4e79",
        label="Floquet bipolar square (m = 1)",
    )
    ax.axhline(dc_m3, color="#c0392b", linestyle=":", linewidth=1.2, label=f"DC jammed m = 3 ({dc_m3:.1f}%)")
    ax.axhline(dc_m1, color="#1f4e79", linestyle=":", linewidth=1.1, label=f"DC jammed m = 1 ({dc_m1:.1f}%)")
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xlabel("Floquet drive frequency omega_drive (|A_cell| = 10, kappa = 2)")
    ax.set_ylabel("Cycle-avg excess HF noise dS_HF / S_Nyq (%)")
    ax.set_title("(b) KT2: Floquet GB Space-Charge Unjamming")
    ax.set_ylim(-95.0, 900.0)
    ax.grid(True, which="both")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.6)

    # Panel (c): KT2 GB Cation Pile-Up Collapse & Rectified Bulk F_HF Recovery
    ax1 = axes[1, 0]
    l1 = ax1.semilogx(
        w_drv,
        [r["sq_max_inst_pileup_m3"] for r in fscan],
        marker="o",
        color="#7d3c98",
        label="Peak inst. max_x |rho_x(t) - 1|",
    )
    l2 = ax1.semilogx(
        w_drv,
        [r["sq_mean_pileup_m3"] for r in fscan],
        marker="d",
        color="#8e44ad",
        linestyle="--",
        label="Cycle-mean max_x |<rho_x> - 1|",
    )
    ax1.set_xlabel("Floquet drive frequency omega_drive (square wave)")
    ax1.set_ylabel("GB cation density deviation |rho - 1|", color="#7d3c98")
    ax1.tick_params(axis="y", labelcolor="#7d3c98")
    ax1.set_ylim(-0.03, 0.88)
    ax1.grid(True, which="both")

    ax2 = ax1.twinx()
    l3 = ax2.semilogx(
        w_drv,
        [r["sq_F_HF_bulk_m3"] for r in fscan],
        marker="s",
        color="#c0392b",
        label=f"Rectified bulk F_HF (m = 3 -> {fscan[-1]['sq_F_HF_bulk_m3']:.3f})",
    )
    l4 = ax2.semilogx(
        w_drv,
        [r["sq_F_HF_bulk_m1"] for r in fscan],
        marker="^",
        color="#1f4e79",
        linestyle="-.",
        label=f"Rectified bulk F_HF (m = 1 -> {fscan[-1]['sq_F_HF_bulk_m1']:.3f})",
    )
    ax2.set_ylabel("Rectified bulk HF Fano ratio", color="#c0392b")
    ax2.tick_params(axis="y", labelcolor="#c0392b")
    ax2.set_ylim(0.95, 4.15)

    lns = l1 + l2 + l3 + l4
    ax1.legend(lns, [x.get_label() for x in lns], loc="upper right", frameon=True, framealpha=0.94, fontsize=7.4)
    ax1.set_title("(c) KT2: Vacancy Unjamming & Bulk F_HF Restoration")

    # Panel (d): KT2 Nanograin vs. Micron-Grain Per-Hop Voltage Dilution Wall (capped at E <= 100 MV/m)
    ax = axes[1, 1]
    gscan = kt2["grain_length_voltage_dilution_scan"]
    sub_035 = [
        r for r in gscan if abs(r["V_pk_volts"] - 0.35) < 1e-9 and r["within_100MV_m_breakdown_ceiling"]
    ]
    sub_100 = [
        r for r in gscan if abs(r["V_pk_volts"] - 1.00) < 1e-9 and r["within_100MV_m_breakdown_ceiling"]
    ]

    ax.loglog(
        [r["thickness_nm"] for r in sub_035],
        [100.0 * r["floquet_square_dS_over_Nyq_m3"] for r in sub_035],
        marker="o",
        color="#c0392b",
        label="Floquet GB-shorted m = 3 (0.35 V, E <= 70 MV/m)",
    )
    ax.loglog(
        [r["thickness_nm"] for r in sub_035],
        [100.0 * r["dc_resistive_divided_dS_over_Nyq_m3"] for r in sub_035],
        marker="o",
        color="#c0392b",
        linestyle=":",
        alpha=0.72,
        label="DC 85%-GB diluted m = 3 (0.35 V)",
    )
    ax.loglog(
        [r["thickness_nm"] for r in sub_100],
        [100.0 * r["floquet_square_dS_over_Nyq_m3"] for r in sub_100],
        marker="s",
        color="#008080",
        label="Floquet GB-shorted m = 3 (1.00 V, E <= 100 MV/m)",
    )
    ax.axhline(5.0, color="#444444", linestyle="--", linewidth=1.0, label="5% practical excess-noise floor")
    ax.axvspan(5.0, 15.0, color="#eaf2f8", alpha=0.75, label="Nanoscale window (5--15 nm)")
    ax.set_xlabel("Electrolyte / grain thickness d = L * a (nm)")
    ax.set_ylabel("Excess HF shot noise dS_HF / S_Nyq (%)")
    ax.set_title("(d) KT2: E* = 51.7 MV/m Dilution Wall (E <= 100 MV/m)")
    ax.set_ylim(2e-4, 5e3)
    ax.grid(True, which="both")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.3)

    out_path = FIG_DIR / "fig3_coulomb_and_floquet_gb_rescue.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig4(kt_d: dict[str, object]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.4), constrained_layout=True)
    kt3 = kt_d["kt3_nanopore_snr"]
    grid = kt3["operating_grid"]
    iscan = kt3["interfacial_expansion_scan_8x30nm"]

    mat_colors = {
        "LGPS": "#c0392b",
        "Li6PS5Cl": "#008080",
        "LLZO": "#1f4e79",
    }
    mat_markers = {"LGPS": "o", "Li6PS5Cl": "s", "LLZO": "^"}

    # Panel (a): Exact Kohlrausch Open-Pore dT_MH & Au-Contacted Junction Midplane dT_junc (V = 0.35 V)
    ax = axes[0, 0]
    for mat_name in ["LGPS", "Li6PS5Cl", "LLZO"]:
        sub = [
            r
            for r in grid
            if r["material"] == mat_name and r["d_mem_nm"] == 8.0 and r["C_par_pF"] == 0.2
        ]
        sub.sort(key=lambda r: r["d_pore_nm"])
        dp = [r["d_pore_nm"] for r in sub]
        ax.semilogy(
            dp,
            [r["dT_junc_Au_K"] for r in sub],
            marker=mat_markers[mat_name],
            color=mat_colors[mat_name],
            label=f"{mat_name} Au-junc dT_junc",
        )
        ax.axhline(
            sub[0]["dT_open_MH_K"],
            color=mat_colors[mat_name],
            linestyle="--",
            linewidth=1.1,
            alpha=0.78,
            label=f"{mat_name} open dT_MH",
        )
    ax.axhline(1.0, color="#222222", linestyle=":", linewidth=1.3, label="1.0 K ceiling")
    ax.set_xlabel("Nanopore / via diameter d_pore (nm)")
    ax.set_ylabel("Steady-state peak temperature rise dT (K)")
    ax.set_title("(a) KT3: Kohlrausch Open-Pore & Au-Junction dT (0.35 V)")
    ax.set_ylim(2e-4, 90.0)
    ax.grid(True, which="both")
    ax.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=6.8,
        columnspacing=0.9,
        handlelength=1.8,
    )

    # Panel (b): Interfacial Impedance 2 Z_int(omega) vs. Contact-Area Expansion Ratio A_exp (8x30 nm LGPS)
    ax = axes[0, 1]
    lgps_i = [r for r in iscan if r["material"] == "LGPS"]
    lgps_i.sort(key=lambda r: r["A_exp"])
    a_exp = [r["A_exp"] for r in lgps_i]

    l1 = ax.semilogx(
        a_exp,
        [100.0 * r["eta_int_at_f_drive"] for r in lgps_i],
        marker="o",
        color="#c0392b",
        label="LGPS HF Floquet transfer |H_int(f_drive)| (%)",
    )
    l2 = ax.semilogx(
        a_exp,
        [100.0 * r["eta_int_at_100kHz"] for r in lgps_i],
        marker="d",
        color="#7d3c98",
        linestyle="--",
        label="LGPS 100 kHz IF transfer |H_int(100 kHz)| (%)",
    )
    ax.axvspan(200.0, 1.5e6, color="#eafaf1", alpha=0.75, label="Viable A_exp >= 200 (flared via / open pore)")
    ax.set_xlabel("Contact-to-pore area expansion A_exp = A_contact / A_pore")
    ax.set_ylabel("Channel voltage fraction |H_int| (%)", color="#111111")
    ax.set_ylim(-4.0, 108.0)
    ax.grid(True, which="both")

    ax2 = ax.twinx()
    l3 = ax2.loglog(
        a_exp,
        [r["tau_10dB_HF_roomCMOS_s"] for r in lgps_i],
        marker="s",
        color="#1f4e79",
        linestyle="-.",
        label="LGPS HF tau_10dB (0.2 pF CMOS TIA)",
    )
    ax2.set_ylabel("10 dB HF integration time tau_int (s)", color="#1f4e79")
    ax2.tick_params(axis="y", labelcolor="#1f4e79")
    ax2.set_ylim(2e-5, 1e8)

    lns = l1 + l2 + [ax.patches[0]] + l3
    ax.legend(lns, [x.get_label() for x in lns], loc="center right", frameon=True, framealpha=0.94, fontsize=7.2)
    ax.set_title("(b) KT3: Interfacial 2 Z_int(omega) & A_exp Rule (8x30 nm)")

    # Panel (c): Dicke 10 dB Integration Time vs. Parasitic Capacitance C_par (Flared Via A_exp = 500)
    ax = axes[1, 0]
    c_pars = [0.2, 0.5, 2.0]
    for mat_name in ["LGPS", "Li6PS5Cl", "LLZO"]:
        sub_c = [
            r
            for r in grid
            if r["material"] == mat_name and r["d_mem_nm"] == 8.0 and r["d_pore_nm"] == 30.0
        ]
        sub_c.sort(key=lambda r: r["C_par_pF"])
        ax.loglog(
            c_pars,
            [r["tau_10dB_junc_flared_disc_room_temp_CMOS_TIA_s"] for r in sub_c],
            marker=mat_markers[mat_name],
            color=mat_colors[mat_name],
            label=f"{mat_name} Flared CMOS",
        )
        ax.loglog(
            c_pars,
            [r["tau_10dB_junc_flared_disc_cryo_HEMT_probe_s"] for r in sub_c],
            marker=mat_markers[mat_name],
            color=mat_colors[mat_name],
            linestyle="--",
            alpha=0.82,
            label=f"{mat_name} Flared HEMT",
        )
    ax.axhline(1.0, color="#333333", linestyle=":", linewidth=1.0, label="tau_int = 1 s threshold")
    ax.set_xlabel("Parasitic input capacitance C_par (pF)")
    ax.set_ylabel("10 dB m=3 vs m=1 integration time tau_int (s)")
    ax.set_title("(c) KT3: Amplifier C_par Budget (8x30 nm, A_exp = 500)")
    ax.set_ylim(8e-6, 45.0)
    ax.set_xticks([0.2, 0.5, 1.0, 2.0])
    ax.set_xticklabels(["0.2", "0.5", "1.0", "2.0"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.grid(True, which="both")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.94, fontsize=7.3)

    # Panel (d): 2D Feasibility Heatmap log10(tau_int / s) for LGPS Flared Via (A_exp = 500, 0.35 V, 0.2 pF)
    ax = axes[1, 1]
    d_mems = [5.0, 8.0, 12.0, 20.0, 30.0]
    d_pores = [8.0, 15.0, 30.0, 60.0, 100.0]
    Z = np.zeros((len(d_mems), len(d_pores)), dtype=float)
    for i_m, dm in enumerate(d_mems):
        for j_p, dp_val in enumerate(d_pores):
            rec = [
                r
                for r in grid
                if r["material"] == "LGPS"
                and r["d_mem_nm"] == dm
                and r["d_pore_nm"] == dp_val
                and r["C_par_pF"] == 0.2
            ][0]
            Z[i_m, j_p] = math.log10(rec["tau_10dB_junc_flared_disc_room_temp_CMOS_TIA_s"])

    im = ax.imshow(
        Z,
        origin="lower",
        aspect="auto",
        cmap="viridis_r",
        vmin=-5.5,
        vmax=2.0,
    )
    ax.set_xticks(range(len(d_pores)))
    ax.set_xticklabels([f"{int(x)}" for x in d_pores])
    ax.set_yticks(range(len(d_mems)))
    ax.set_yticklabels([f"{int(y)}" for y in d_mems])
    for i_m in range(len(d_mems)):
        for j_p in range(len(d_pores)):
            val = Z[i_m, j_p]
            txt_col = "white" if val > -0.3 else "black"
            ax.text(
                j_p,
                i_m,
                f"{10**val:.2g}s",
                ha="center",
                va="center",
                color=txt_col,
                fontsize=7.8,
                fontweight="bold",
            )
    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label("log10(tau_int / s) for 10 dB SNR")
    ax.set_xlabel("Via diameter d_pore (nm)")
    ax.set_ylabel("Membrane thickness d_mem (nm)")
    ax.set_title("(d) LGPS Flared-Via Window (A_exp=500, 0.35V, 0.2pF)")

    out_path = FIG_DIR / "fig4_nanopore_joule_snr_operating_window.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    solve_d = json.loads(SOLVE_JSON.read_text(encoding="utf-8"))
    kt_d = json.loads(KT_JSON.read_text(encoding="utf-8"))

    p1 = make_fig1(solve_d)
    p2 = make_fig2(solve_d)
    p3 = make_fig3(kt_d)
    p4 = make_fig4(kt_d)
    for p in (p1, p2, p3, p4):
        print(f"[04_figures] Wrote {p.relative_to(OUT_DIR)} ({p.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
