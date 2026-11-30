#!/usr/bin/env python3
"""Stage 4 Publication Figures (300 DPI) for Stream ws_07_dyson_schur_floquet_enzyme_nogo:
Exact Rank-1 Dyson Factorization, Two-Sided Schur-Complement Adiabatic Collapse,
Lock-In Shot-Noise No-Go Bounds, and Dual-Channel Product-Admittance Escape in
Periodically Driven Conserved-Site Enzymes.

Generates 4 multi-panel 300-DPI PNG figures inside figures/:
  1. fig1_dyson_schur_adiabatic_collapse.png
  2. fig2_single_channel_snr_nogo_map.png
  3. fig3_dual_channel_escape_and_dhfr.png
  4. fig4_disorder_mixing_and_blind_kmc_roc.png
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runtime_guard import bounded_get, enforce_thread_caps, stage_timeout

enforce_thread_caps()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
DERIVE_JSON = OUT_DIR / "01_derive.json"
SOLVE_JSON = OUT_DIR / "02_solve.json"
KT_JSON = OUT_DIR / "03_kill_tests.json"

_spec2 = importlib.util.spec_from_file_location("ws07_solve", OUT_DIR / "02_solve.py")
s2 = importlib.util.module_from_spec(_spec2)
assert _spec2.loader is not None
_spec2.loader.exec_module(s2)

_spec3 = importlib.util.spec_from_file_location("ws07_kt", OUT_DIR / "03_kill_tests.py")
s3 = importlib.util.module_from_spec(_spec3)
assert _spec3.loader is not None
_spec3.loader.exec_module(s3)

_ = bounded_get

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.1,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "axes.linewidth": 0.9,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
    }
)

C_NAVY = "#1b4f72"
C_TEAL = "#117a65"
C_ORANGE = "#d35400"
C_CRIMSON = "#b03a2e"
C_PURPLE = "#7d3c98"
C_SLATE = "#5d6d7e"
C_GREEN = "#1e8449"


def make_fig1(derive_data: dict, solve_data: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.0), constrained_layout=True)

    # Panel (a): Exact N-state steady-state v_ss([S]) and sigma_ss([S]) degeneracy
    ax = axes[0, 0]
    s_grid = np.geomspace(0.05, 8.0, 120)
    seq = math.exp(-6.0)
    m_mm = s2.make_2state_cycle_f64(5.0, kcat=1.0, KM=1.0, A0=6.0, S0_ref=1.0)
    m_rev = s2.make_3state_cycle_f64(5.0, k2=10.0, km2=10.0, kcat=1.0, KM=1.0, A0=6.0, S0_ref=1.0)
    m_down = s2.make_3state_cycle_f64(5.0, k2=10.0, km2=1.0, kcat=1.0, KM=1.0, A0=6.0, S0_ref=1.0)
    m_n4 = s3.make_4state_sequential(5.0, k2=20.0, km2=20.0, k3=20.0, km3=20.0, kcat=1.0, KM=1.0, A0=6.0, S0_ref=1.0)
    assert m_mm is not None and m_rev is not None and m_down is not None and m_n4 is not None

    v_exact = 1.0 * (s_grid - seq) / (1.0 + s_grid)
    sig_exact = v_exact * np.log(s_grid / seq)
    ax.plot(s_grid, v_exact, color=C_NAVY, lw=2.3, label=r"$v_{\mathrm{ss}}([S]) / k_{\mathrm{cat}}$ (exact curve)")

    s_pts = np.geomspace(0.07, 7.0, 11)
    w_dummy = np.array([1.0])
    for kind, mdl, marker, col, lbl in [
        ("2st", m_mm, "o", C_CRIMSON, r"2-state MM ($k_{10}=5$)"),
        ("3st", m_rev, "s", C_TEAL, r"3-state rev. choke ($\Lambda=10$)"),
        ("3st", m_down, "^", C_ORANGE, r"3-state downhill ($\Lambda=10$)"),
        ("4st", m_n4, "D", C_PURPLE, r"4-state chain ($N=4$)"),
    ]:
        v_m = []
        for sv in s_pts:
            if kind == "2st":
                v_m.append(s2.spectra_2state_f64(mdl, float(sv), w_dummy)["v0"])
            elif kind == "3st":
                v_m.append(s2.spectra_3state_all_channels_f64(mdl, float(sv), w_dummy)["v0"])
            else:
                k10, km1, k2, km2, k3, km3, k4, km4 = (
                    mdl["k10"], mdl["km1"], mdl["k2"], mdl["km2"], mdl["k3"], mdl["km3"], mdl["k4"], mdl["km4"]
                )
                W4 = np.array([
                    [-(k10 * sv + km4), km1, 0.0, k4],
                    [k10 * sv, -(km1 + k2), km2, 0.0],
                    [0.0, k2, -(km2 + k3), km3],
                    [km4, 0.0, k3, -(km3 + k4)],
                ])
                pi4, _, _, _ = np.linalg.lstsq(np.vstack([W4, np.ones(4)]), np.array([0.0, 0.0, 0.0, 0.0, 1.0]), rcond=None)
                v_m.append(float(k4 * pi4[3] - km4 * pi4[0]))
        ax.scatter(s_pts, v_m, marker=marker, s=34, facecolors="none", edgecolors=col, linewidths=1.3, zorder=5, label=lbl)

    ax2 = ax.twinx()
    ax2.plot(s_grid, sig_exact, color=C_SLATE, lw=1.8, ls="--", label=r"$\dot{\sigma}_{\mathrm{ss}}([S]) / (k_B k_{\mathrm{cat}})$ (right axis)")
    ax2.set_ylabel(r"Entropy production $\dot{\sigma}_{\mathrm{ss}} / (k_B k_{\mathrm{cat}})$", color=C_SLATE)
    ax2.tick_params(axis="y", labelcolor=C_SLATE)
    ax.set_xscale("log")
    ax.set_xlabel(r"Normalized substrate concentration $[S] / K_M$")
    ax.set_ylabel(r"Normalized turnover $v_{\mathrm{ss}}([S]) / k_{\mathrm{cat}}$")
    ax.set_ylim(-0.02, 1.08)
    ax2.set_ylim(-0.15, 8.6)
    ax.set_title("(a) Exact N-State Haldane Steady-State Degeneracy")
    ax.grid(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.0, framealpha=0.92)

    # Panel (b): Rank-1 Dyson 1w & 2w susceptibilities + Two-Sided Collapse + KMC
    ax = axes[0, 1]
    w_grid = np.geomspace(0.06, 40.0, 90)
    k10_eff = derive_data["theorem_2_two_sided_schur_adiabatic_collapse"]["branch_ii_k10_eff_A0_6_value"]
    m_mm_eff = s2.make_2state_cycle_f64(k10_eff, kcat=1.0, KM=1.0, A0=6.0, S0_ref=1.0)
    assert m_mm_eff is not None

    sp_rev = s2.spectra_3state_all_channels_f64(m_rev, 1.0, w_grid)
    sp_down = s2.spectra_3state_all_channels_f64(m_down, 1.0, w_grid)
    sp_mm5 = s2.spectra_2state_f64(m_mm, 1.0, w_grid)
    sp_mmeff = s2.spectra_2state_f64(m_mm_eff, 1.0, w_grid)

    ax.plot(w_grid, np.abs(sp_rev["chi1_S"].imag), color=C_TEAL, lw=2.2, label=r"$|\mathrm{Im}\,\chi_1|$: 3-st rev. ($\Lambda=10, k_{10}=5$)")
    ax.plot(w_grid, np.abs(sp_mm5["chi1_S"].imag), color=C_CRIMSON, lw=1.7, ls="--", label=r"$|\mathrm{Im}\,\chi_1|$: 2-st MM ($k_{10}'=5.00$)")
    ax.plot(w_grid, np.abs(sp_down["chi1_S"].imag), color=C_ORANGE, lw=2.2, label=r"$|\mathrm{Im}\,\chi_1|$: 3-st downhill ($\Lambda=10$)")
    ax.plot(w_grid, np.abs(sp_mmeff["chi1_S"].imag), color=C_NAVY, lw=1.7, ls=":", label=rf"$|\mathrm{{Im}}\,\chi_1|$: 2-st MM ($k_{{10}}^{{\mathrm{{eff}}}}={k10_eff:.2f}$)")
    ax.plot(w_grid, np.abs(sp_rev["chi2_S"]), color=C_TEAL, lw=1.4, alpha=0.65, label=r"$|\chi_2(2\omega)|$: 3-st rev. (solid) vs. 2-st MM (dashed)")
    ax.plot(w_grid, np.abs(sp_mm5["chi2_S"]), color=C_TEAL, lw=1.3, ls="--", alpha=0.80)

    kmc_sc = solve_data["extrande_kmc_262144_cross_checks"]["single_channel_gentle_eps0p20_w2p5"]
    ax.scatter(
        [2.5],
        [abs(kmc_sc["kmc_Im_C1"]) / 0.20],
        marker="*",
        s=115,
        color="#f1c40f",
        edgecolor="#111111",
        zorder=7,
        label="262,144-traj Extrande KMC",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(2e-3, 1.8e0)
    ax.set_xlabel(r"Normalized drive frequency $\omega / k_{\mathrm{cat}}$")
    ax.set_ylabel(r"Harmonic susceptibility ($k_{\mathrm{cat}}$ units)")
    ax.set_title("(b) Rank-1 Dyson Harmonics & Two-Sided Collapse")
    ax.grid(True)
    ax.legend(loc="upper left", ncol=2, fontsize=6.4, framealpha=0.92)

    # Panel (c): Theorem 2 55-digit O(1/Lambda) Schur-complement convergence ladder
    ax = axes[1, 0]
    lad1 = derive_data["theorem_2_two_sided_schur_adiabatic_collapse"]["branch_i_mpmath55_ladder"]
    lad2 = derive_data["theorem_2_two_sided_schur_adiabatic_collapse"]["branch_ii_mpmath55_ladder"]
    lam_vals = np.array([r["Lambda"] for r in lad1])

    ax.plot(lam_vals, [r["abs_d_chi1"] for r in lad1], "o-", color=C_TEAL, lw=2.0, ms=5.5, label=r"Branch (i) rev.: $|\Delta\chi_1(\omega)|$ ($k_{10}'=k_{10}$)")
    ax.plot(lam_vals, [r["abs_d_F_DC"] for r in lad1], "s--", color=C_TEAL, lw=1.6, ms=5.0, label=r"Branch (i) rev.: $|\Delta F_{\mathrm{DC}}|$")
    ax.plot(lam_vals, [r["abs_d_chi1"] for r in lad2], "^-", color=C_ORANGE, lw=2.0, ms=5.8, label=rf"Branch (ii) down.: $|\Delta\chi_1(\omega)|$ ($k_{{10}}^{{\mathrm{{eff}}}}={k10_eff:.2f}$)")
    ax.plot(lam_vals, [r["abs_d_chi2"] for r in lad2], "d--", color=C_PURPLE, lw=1.6, ms=5.0, label=r"Branch (ii) down.: $|\Delta\chi_2(2\omega)|$")

    ref_line = 0.25 / lam_vals
    ax.plot(lam_vals, ref_line, ":", color="#2c3e50", lw=1.7, label=r"Exact $O(\Lambda^{-1})$ asymptotic slope")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Fast-chemistry ratio $\Lambda = k_2 / k_{\mathrm{cat}}$")
    ax.set_ylabel("55-digit collapse residual vs. 2-state MM")
    ax.set_title(r"(c) Two-Sided Schur-Complement $O(\Lambda^{-1})$ Convergence")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.92)

    # Panel (d): Koyuk-Seifert Periodic GTUR >= 1 across frequency
    ax = axes[1, 1]
    w_gtur = np.geomspace(0.08, 25.0, 14)
    q_sc20, q_sc50, q_dual = [], [], []
    m_rev_mp = {k: s2.mp.mpf(str(v)) for k, v in m_rev.items()}
    m_dual_mp = s2.make_cleland_3state_mp("1.0", "1.0", "0.20", "1.0", "10.0", "1.0", "0.25")
    for w in w_gtur:
        r20 = s2.floquet_3state_mp(m_rev_mp, "1.0", "0.20", float(w), n_steps=16, compute_gtur=True)
        r50 = s2.floquet_3state_mp(m_rev_mp, "1.0", "0.50", float(w), n_steps=16, compute_gtur=True)
        rdu = s2.floquet_3state_mp(m_dual_mp, "1.0", "0.20", float(w), eps_P_val="0.20", phi_P_val=0.5 * s2.mp.pi, n_steps=16, compute_gtur=True)
        q_sc20.append(float(r20["Q_GTUR"]))
        q_sc50.append(float(r50["Q_GTUR"]))
        q_dual.append(float(rdu["Q_GTUR"]))

    ax.axhline(1.0, color=C_CRIMSON, lw=2.0, ls="--", label="Universal Koyuk\u2013Seifert bound " + r"$\mathcal{Q}_{\mathrm{GTUR}} = 1$")
    ax.plot(w_gtur, q_sc20, "o-", color=C_NAVY, lw=2.0, ms=4.5, label=r"Single-channel $[S](t)$ ($\varepsilon_S=0.20, \mathcal{A}_0=6$)")
    ax.plot(w_gtur, q_sc50, "s--", color=C_PURPLE, lw=1.8, ms=4.2, label=r"Nonlinear $[S](t)$ ($\varepsilon_S=0.50, \mathcal{A}_0=6$)")
    ax.plot(w_gtur, q_dual, "^-", color=C_TEAL, lw=2.0, ms=4.8, label=r"Dual-channel $[S](t)+[P](t)$ ($[P]_0/K_P=0.25$)")
    ax.scatter(
        [0.10],
        [solve_data["baselines_and_invariants"]["barato_seifert_eq_tur_computed"]],
        s=75,
        color="#f1c40f",
        edgecolor="#111111",
        zorder=6,
        label=r"Near-eq. FDT limit ($\mathcal{A}_0=10^{-7}, \varepsilon=0$): 1.000",
    )
    ax.set_xscale("log")
    ax.set_ylim(0.85, 3.05)
    ax.set_xlabel(r"Normalized drive frequency $\omega / k_{\mathrm{cat}}$")
    ax.set_ylabel(r"Periodic precision product $\mathcal{Q}_{\mathrm{GTUR}}(\omega)$")
    ax.set_title("(d) Periodic Generalized TUR Consistency")
    ax.grid(True)
    ax.legend(loc="center right", fontsize=7.0, framealpha=0.92)

    out_path = FIG_DIR / "fig1_dyson_schur_adiabatic_collapse.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig2(solve_data: dict, kt_data: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.0), constrained_layout=True)

    # Panel (a): 18-model (Lambda, k10, K_chem) single-channel SNR no-go map
    ax = axes[0, 0]
    recs = solve_data["single_channel_nogo_summary"]["grid_18_models"]
    rev_recs = [r for r in recs if "rev" in r["mode"]]
    down_recs = [r for r in recs if "rev" not in r["mode"]]
    labels = [f"L{int(r['Lambda'])}\nk{int(r['k10'])}" for r in rev_recs]
    x = np.arange(len(rev_recs))
    w_bar = 0.21

    ax.bar(x - 1.5 * w_bar, [r["unpinned_SNR1_quad_1e5"] for r in rev_recs], width=w_bar, color=C_TEAL, label=r"Rev. unpinned $1\omega$ (quad)")
    ax.bar(x - 0.5 * w_bar, [r["unpinned_SNR1_quad_1e5"] for r in down_recs], width=w_bar, color=C_ORANGE, label=r"Downhill unpinned $1\omega$ (quad)")
    ax.bar(x + 0.5 * w_bar, [r["unpinned_SNR1_vec_1e5"] for r in rev_recs], width=w_bar, color=C_NAVY, alpha=0.82, label=r"Rev. unpinned $1\omega$ (vector)")
    ax.bar(x + 1.5 * w_bar, [r["pinned_SNR2_real_1e5"] for r in down_recs], width=w_bar, color=C_PURPLE, label=r"Primary $2\omega$ ($\eta_{\mathrm{det}}=0.60$)")

    ax.axhline(5.0, color=C_CRIMSON, lw=2.0, ls="--", label="SNR = 5.0 discovery threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0.0, 6.45)
    ax.set_xlabel(r"Model grid $(\Lambda = k_2/k_{\mathrm{cat}},\, k_{10})$ at $N_{\mathrm{turnovers}} = 10^5$")
    ax.set_ylabel("Lock-in discrimination SNR")
    ax.set_title(r"(a) Single-Channel $[S](t)$ Shot-Noise No-Go ($\varepsilon_S = 0.20$)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.77), fontsize=7.0, ncol=2, framealpha=0.92)

    # Panel (b): Turnover scaling N_turnovers in [10^3, 10^8]
    ax = axes[0, 1]
    n_lad = solve_data["dual_channel_cleland_escape"]["N_turnovers_scaling_ladder"]
    n_vals = np.array([r["N_turnovers"] for r in n_lad])
    ax.plot(n_vals, [r["dual_SP_P0p25_FRET_SNR"] for r in n_lad], "o-", color=C_GREEN, lw=2.2, ms=5.0, label=r"Dual-channel FRET release ($[P]_0/K_P=0.25$)")
    ax.plot(n_vals, [r["dual_SP_P0p25_net20_SNR"] for r in n_lad], "s--", color=C_TEAL, lw=2.0, ms=4.8, label=r"Dual-channel net current ($[P]_0/K_P=0.25$)")
    ax.plot(n_vals, [r["single_S_unpinned_SNR1"] for r in n_lad], "^-", color=C_ORANGE, lw=2.0, ms=5.0, label=r"Single $[S](t)$ unpinned $1\omega$ ($\Lambda=10, k_{10}=5$)")
    ax.plot(n_vals, [r["single_S_pinned_SNR2"] for r in n_lad], "d-", color=C_PURPLE, lw=2.0, ms=4.8, label=r"Single $[S](t)$ harmonic $2\omega$ ($\Lambda=10, k_{10}=5$)")
    ax.plot(n_vals, [r["dual_Berry_DC_P0p25_SNR"] for r in n_lad], "v:", color=C_SLATE, lw=1.7, ms=4.5, label=r"Berry-loop DC pump $O(\varepsilon_S\varepsilon_P)$")

    ax.axhline(5.0, color=C_CRIMSON, lw=1.9, ls="--", label="SNR = 5.0 threshold")
    ax.axvspan(1e3, 1e5, color="#fadbd8", alpha=0.24, label=r"Single-molecule / microfluidic ($\leq 10^5$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(4e-4, 3.5e3)
    ax.set_xlabel(r"Observed catalytic turnovers $N_{\mathrm{turnovers}} = v_0 T_{\mathrm{obs}}$")
    ax.set_ylabel("Minimax discrimination SNR")
    ax.set_title(r"(b) Sample-Complexity Scaling ($N_{\mathrm{turnovers}} \in [10^3, 10^8]$)")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.6, framealpha=0.93)

    # Panel (c): N=4 sequential & branched ESS substrate-inhibition topology stress test
    ax = axes[1, 0]
    n4_recs = kt_data["kt1"]["n4_sequential_records"]
    ess_recs = kt_data["kt1"]["ess_branched_records"]
    x_n4 = np.arange(len(n4_recs))
    x_ess = np.arange(len(n4_recs) + 1, len(n4_recs) + 1 + len(ess_recs))

    ax.bar(x_n4 - 0.16, [r["unpinned_SNR1_quad_1e5"] for r in n4_recs], width=0.32, color=C_NAVY, label=r"$N=4$ chain unpinned $1\omega$")
    ax.bar(x_n4 + 0.16, [r["unpinned_SNR2_1e5"] for r in n4_recs], width=0.32, color=C_PURPLE, label=r"$N=4$ chain $2\omega$")
    ax.bar(x_ess - 0.16, [r["unpinned_SNR1_quad_1e5"] for r in ess_recs], width=0.32, color=C_TEAL, label=r"Branched $ESS$ unpinned $1\omega$")
    ax.bar(x_ess + 0.16, [r["unpinned_SNR2_1e5"] for r in ess_recs], width=0.32, color=C_ORANGE, label=r"Branched $ESS$ $2\omega$")
    ax.axhline(5.0, color=C_CRIMSON, lw=2.0, ls="--", label="SNR = 5.0 threshold")
    ax.axvline(len(n4_recs) - 0.0, color="gray", lw=1.0, ls=":")

    tick_pos = list(x_n4[::2]) + list(x_ess)
    tick_lbls = [f"N4\n#{i+1}" for i in range(0, len(n4_recs), 2)] + [
        (rf"$K_I$={int(r['KI_over_KM'])}" + "\nrev") if "rev" in r["mode"] else "\ndn" for r in ess_recs
    ]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbls, fontsize=6.9)
    ax.set_ylim(0.0, 6.45)
    ax.set_xlabel(r"Extended $N=4$ sequential (left) & $ESS$ substrate-inhibited (right) models")
    ax.set_ylabel(r"Unpinned single-channel SNR ($N = 10^5$)")
    ax.set_title("(c) Multi-Intermediate & Branched Topology Stress Test")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.77), fontsize=7.0, ncol=2, framealpha=0.92)

    # Panel (d): L_inf-optimal discontinuous square-wave / 6-harmonic switching bound
    ax = axes[1, 1]
    sq_recs = kt_data["kt2"]["grid_records"]
    sin_1w = [r["unpinned_SNR1_quad_1e5"] for r in recs]
    sq_1w = [r["sq_unpinned_SNR1_quad_1e5"] for r in sq_recs]
    sq_m6 = [r["sq_unpinned_SNR_multi6_vec_1e5"] for r in sq_recs]
    idx = np.arange(len(sq_recs))

    ax.plot(idx, sin_1w, "o-", color=C_SLATE, lw=1.6, ms=4.5, label=r"Sinusoid $1\omega$ quadrature ($\max = 1.46$)")
    ax.plot(idx, sq_1w, "s-", color=C_ORANGE, lw=1.9, ms=4.8, label=r"Square-wave $1\omega$ ($4/\pi$ gain, $\max = 1.89$)")
    ax.plot(idx, sq_m6, "^-", color=C_NAVY, lw=2.0, ms=5.2, label=r"Square-wave 6-harmonic filter ($\max = 2.71$)")
    ax.axhline(5.0, color=C_CRIMSON, lw=2.0, ls="--", label="SNR = 5.0 threshold")
    ax.set_ylim(0.0, 6.45)
    ax.set_xticks(idx[::2])
    ax.set_xticklabels([f"M{i+1}" for i in idx[::2]], fontsize=7.8)
    ax.set_xlabel(r"18-model $(\Lambda, k_{10}, K_{\mathrm{chem}})$ benchmark index ($|\delta[S]|/[S]_0 \leq 0.20$)")
    ax.set_ylabel(r"Unpinned discrimination SNR ($N = 10^5$)")
    ax.set_title(r"(d) $L_\infty$-Optimal Square-Wave & Multi-Harmonic Bound")
    ax.grid(True)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.77), fontsize=7.2, framealpha=0.92)

    out_path = FIG_DIR / "fig2_single_channel_snr_nogo_map.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig3(solve_data: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.0), constrained_layout=True)

    # Panel (a): Cleland product back-admittance vs collapsed substrate susceptibility
    ax = axes[0, 0]
    spec = solve_data["dual_channel_cleland_escape"]["example_spectra_P0p25"]
    w_g = np.array(spec["w_grid"])
    ax.plot(w_g, spec["choke_abs_chiP_fwd20"], color=C_GREEN, lw=2.3, label=r"$|\chi_{J_+,P}(\omega)|$: release-choked ($\Lambda=10$)")
    ax.plot(w_g, spec["catlim_abs_chiP_fwd20"], color=C_GREEN, lw=1.8, ls="--", label=r"$|\chi_{J_+,P}(\omega)|$: catalysis-limited twin")
    ax.plot(w_g, spec["choke_abs_chiP_net20"], color=C_NAVY, lw=2.1, label=r"$|\chi_{J,P}(\omega)|$: release-choked ($\Lambda=10$)")
    ax.plot(w_g, spec["catlim_abs_chiP_net20"], color=C_NAVY, lw=1.6, ls=":", label=r"$|\chi_{J,P}(\omega)|$: catalysis-limited twin")
    ax.plot(w_g, np.abs(spec["choke_Im_chiS"]), color=C_ORANGE, lw=1.8, label=r"$|\mathrm{Im}\,\chi_{J,S}|$: choked (solid) vs. twin (dashed)")
    ax.plot(w_g, np.abs(spec["catlim_Im_chiS"]), color=C_ORANGE, lw=1.4, ls="--", alpha=0.82)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(2e-3, 40.0)
    ax.set_xlabel(r"Normalized drive frequency $\omega / k_{\mathrm{cat}}^f$")
    ax.set_ylabel(r"Admittance magnitude ($k_{\mathrm{cat}}^f$ units)")
    ax.set_title(r"(a) Product Back-Admittance vs. Collapsed $\chi_{J,S}(\omega)$")
    ax.grid(True)
    ax.legend(loc="upper left", ncol=2, fontsize=6.4, framealpha=0.92)

    # Panel (b): Dual-channel SNR vs [P]_0 / K_P on Cleland manifold (single-run N=10^5 parity)
    ax = axes[0, 1]
    psweep = solve_data["dual_channel_cleland_escape"]["P0_over_KP_sweep"]
    p_rat = np.array([r["P0_over_KP"] for r in psweep])
    ax.plot(p_rat, [r["minimax_SNR_P_fwd20_FRET"] for r in psweep], "o-", color=C_GREEN, lw=2.2, ms=5.0, label=r"Unlabeled-$[P](t)$ active-site FRET release")
    ax.plot(p_rat, [r["minimax_SNR_dual_net20"] for r in psweep], "s-", color=C_TEAL, lw=2.0, ms=4.6, label=r"Single-run $[S](t)+[P](t)$ quadrature net flux")
    ax.plot(p_rat, [r["minimax_SNR_P_net20"] for r in psweep], "^--", color=C_NAVY, lw=1.7, ms=4.5, label=r"Pure $[P](t)$ net back-admittance")
    ax.plot(p_rat, [r["minimax_SNR_S_chem12"] for r in psweep], "d-.", color=C_PURPLE, lw=1.7, ms=4.4, label=r"Internal burst $[S](t)$ chemical flux ($J_{12}$)")
    ax.plot(p_rat, [r["minimax_SNR_S_only"] for r in psweep], "v-", color=C_ORANGE, lw=1.8, ms=4.5, label=r"Single-channel $[S](t)$ product flux (collapsed)")

    p_crit = solve_data["dual_channel_cleland_escape"]["min_P0_over_KP_for_SNR5_net20_N1e5"]
    ax.axhline(5.0, color=C_CRIMSON, lw=1.9, ls="--", label="SNR = 5.0 threshold")
    ax.axvline(p_crit, color=C_TEAL, lw=1.3, ls=":", label=rf"Net-flux threshold $[P]_0/K_P = {p_crit:.3f}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1.5e-1, 1.5e3)
    ax.set_xlabel(r"Product background ratio $[P]_0 / K_P$")
    ax.set_ylabel(r"Minimax discrimination SNR ($N_{\mathrm{turnovers}} = 10^5$)")
    ax.set_title("(b) Cleland Dual-Channel Escape Threshold")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.6, framealpha=0.92)

    # Panel (c): E. coli DHFR THF product-release bottleneck benchmark
    ax = axes[1, 0]
    dhfr7 = solve_data["experimental_enzyme_benchmarks"]["dhfr_pH7"]
    dhfr_lp = solve_data["experimental_enzyme_benchmarks"]["dhfr_low_pH"]
    kp_thf = dhfr7["KP_THF_uM"]

    # Dense smooth evaluation across [0.01, 5.0] uM using canonical 2D DHFR control grid from 02_solve.py
    thf_uM = np.geomspace(0.01, 5.0, 18)
    w_dh = np.geomspace(0.5, 4000.0, 200)
    b7 = s2.get_dhfr_base_params(220.0)
    blp = s2.get_dhfr_base_params(950.0)

    def eval_dhfr_curve(b_info: dict, thf_arr: np.ndarray) -> dict[str, list[float]]:
        KM_d = b_info["KM_DHF"]
        out_s, out_p20, out_pf, out_s12 = [], [], [], []
        for tv in thf_arr:
            pd = dict(b_info)
            pd["km3"] = b_info["kp_on"] * float(tv)
            rd = s2.spectra_3state_all_channels_f64(pd, KM_d, w_dh)
            T_obs = 1e5 / rd["v0"]
            ms, mp20, mpf, ms12 = 1e9, 1e9, 1e9, 1e9
            for pc in s2.get_dhfr_cleland_controls(b_info, float(tv)):
                rc = s2.spectra_3state_all_channels_f64(pc, KM_d, w_dh)
                exd = (0.4 / 0.6) * rd["J_shot_20"] + (0.1 * rd["v0"]) / 0.36
                exc = (0.4 / 0.6) * rc["J_shot_20"] + (0.1 * rc["v0"]) / 0.36
                sig20 = np.sqrt(2.0 * (rd["Sw_20"] + exd + rc["Sw_20"] + exc) / T_obs)
                ms = min(ms, float(np.max(np.abs(rd["chi1_S"] - rc["chi1_S"]) * 0.20 / sig20)))
                mp20 = min(mp20, float(np.max(np.abs(rd["chi_P_net20"] - rc["chi_P_net20"]) * 0.20 / sig20)))
                exdf = (0.4 / 0.6) * rd["J_shot_fwd"] + (0.1 * rd["v0"]) / 0.36
                excf = (0.4 / 0.6) * rc["J_shot_fwd"] + (0.1 * rc["v0"]) / 0.36
                sigf = np.sqrt(2.0 * (rd["Sw_fwd"] + exdf + rc["Sw_fwd"] + excf) / T_obs)
                mpf = min(mpf, float(np.max(np.abs(rd["chi_P_fwd20"] - rc["chi_P_fwd20"]) * 0.20 / sigf)))
                exd12 = (0.4 / 0.6) * rd["J_shot_12"] + (0.1 * rd["v0"]) / 0.36
                exc12 = (0.4 / 0.6) * rc["J_shot_12"] + (0.1 * rc["v0"]) / 0.36
                sig12 = np.sqrt(2.0 * (rd["Sw_12"] + exd12 + rc["Sw_12"] + exc12) / T_obs)
                ms12 = min(ms12, float(np.max(np.abs(rd["chi_S_chem12"] - rc["chi_S_chem12"]) * 0.20 / sig12)))
            out_s.append(ms)
            out_p20.append(mp20)
            out_pf.append(mpf)
            out_s12.append(ms12)
        return {"S": out_s, "P20": out_p20, "Pf": out_pf, "S12": out_s12}

    c7 = eval_dhfr_curve(b7, thf_uM)
    clp = eval_dhfr_curve(blp, thf_uM)

    ax.plot(thf_uM, c7["Pf"], "o-", color=C_GREEN, lw=2.1, ms=4.2, label=r"DHFR pH 7.0 ($k_{\mathrm{hyd}}=220\,\mathrm{s}^{-1}$): $[P](t)$ FRET")
    ax.plot(thf_uM, c7["P20"], "s-", color=C_NAVY, lw=1.9, ms=4.0, label=r"DHFR pH 7.0: $[P](t)$ net THF flux")
    ax.plot(thf_uM, clp["P20"], "^--", color=C_TEAL, lw=1.7, ms=3.8, label=r"DHFR low-pH ($k_{\mathrm{hyd}}=950\,\mathrm{s}^{-1}$): net THF flux")
    ax.plot(thf_uM, c7["S12"], "d-.", color=C_PURPLE, lw=1.7, ms=3.8, label=r"DHFR pH 7.0: $[\mathrm{DHF}](t)$ internal NADPH ($J_{12}$)")
    ax.plot(thf_uM, c7["S"], "v-", color=C_ORANGE, lw=1.7, ms=3.8, label=r"DHFR single-channel $[\mathrm{DHF}](t)$ product flux")

    thf_crit = dhfr7["min_THF_uM_for_SNR5_net20"]
    ax.axhline(5.0, color=C_CRIMSON, lw=1.9, ls="--", label="SNR = 5.0 threshold")
    ax.axvline(thf_crit, color=C_NAVY, lw=1.3, ls=":", label=rf"$[\mathrm{{THF}}]_{{\mathrm{{min}}}} = {thf_crit:.4f}\,\mu\mathrm{{M}}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.01, 0.05, round(thf_crit, 3), 0.5, 1.0, 5.0])
    ax.set_xticklabels(["0.01", "0.05", f"{thf_crit:.3f}", "0.5", "1.0", "5.0"])
    ax.set_ylim(2e-2, 1.5e3)
    ax.set_xlabel(rf"Unlabeled product background $[\mathrm{{THF}}]_0$ ($\mu\mathrm{{M}}$, $K_{{P,\mathrm{{THF}}}} = {kp_thf:.2f}\,\mu\mathrm{{M}}$)")
    ax.set_ylabel(r"Minimax SNR at $10^5$ turnovers ($\varepsilon = 0.20$)")
    ax.set_title("(c) E. coli DHFR Product-Release Bottleneck Benchmark")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.4, framealpha=0.93)

    # Panel (d): 262,144-Trajectory Extrande KMC vs 55-digit mpmath verification
    ax = axes[1, 1]
    kmc = solve_data["extrande_kmc_262144_cross_checks"]
    sc_g = kmc["single_channel_gentle_eps0p20_w2p5"]
    sc_nl = kmc["single_channel_nonlinear_eps0p60_w1p2"]
    du_q = kmc["dual_channel_quadrature_eps0p20_w3p0"]

    obs_names = [
        r"Single $\bar{J}$",
        r"Single $F_{\mathrm{Fl}}$",
        r"Single $|\mathrm{Im}\,C_1|$",
        r"Nonlin. $|C_2|$",
        r"Nonlin. $F_{\mathrm{Fl}}$",
        r"Dual $\bar{J}$",
        r"Dual $F_{\mathrm{Fl}}$",
        r"Dual $|C_1|$",
    ]
    mp_vals = np.array([
        sc_g["mpmath_J_bar"],
        sc_g["mpmath_F_Floquet"],
        abs(sc_g["mpmath_Im_C1"]) * 10.0,
        sc_nl["mpmath_abs_C2"] * 10.0,
        sc_nl["mpmath_F_Floquet"],
        du_q["mpmath_J_bar"],
        du_q["mpmath_F_Floquet"],
        du_q["mpmath_abs_C1"] * 10.0,
    ])
    kmc_vals = np.array([
        sc_g["kmc_J_bar"],
        sc_g["kmc_F_Floquet"],
        abs(sc_g["kmc_Im_C1"]) * 10.0,
        sc_nl["kmc_abs_C2"] * 10.0,
        sc_nl["kmc_F_Floquet"],
        du_q["kmc_J_bar"],
        du_q["kmc_F_Floquet"],
        du_q["kmc_abs_C1"] * 10.0,
    ])
    rel_pct = 100.0 * np.abs(kmc_vals - mp_vals) / mp_vals

    xpos = np.arange(len(obs_names))
    ax.bar(xpos - 0.18, mp_vals, width=0.36, color=C_NAVY, label="55-digit mpmath GL12 Floquet")
    ax.bar(xpos + 0.18, kmc_vals, width=0.36, color=C_TEAL, label="262,144-traj Extrande KMC")
    for xp, mv, kv, rp in zip(xpos, mp_vals, kmc_vals, rel_pct):
        ax.text(xp, max(mv, kv) + 0.025, f"{rp:.2f}%", ha="center", va="bottom", fontsize=7.0, color="#2c3e50")

    ax.set_xticks(xpos)
    ax.set_xticklabels(obs_names, rotation=22, ha="right", fontsize=7.6)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel(r"Observable value ($10\times$ scaled for $|C_1|, |C_2|$)")
    ax.set_title("(d) 55-Digit Floquet vs. Extrande KMC Cross-Check")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.92)

    out_path = FIG_DIR / "fig3_dual_channel_escape_and_dhfr.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig4(kt_data: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.0), constrained_layout=True)

    # Panel (a): Dimensionless disorder x microfluidic mixing phase map (N_enz = 10 co-trapped)
    ax = axes[0, 0]
    dgrid = kt_data["kt3"]["dimensionless_disorder_mixing_grid"]
    sig_vals = sorted(set(r["sigma_lnk"] for r in dgrid))
    tau_vals = sorted(t for t in set(r["tau_mix_kcat"] for r in dgrid) if t <= 0.15)
    Z = np.zeros((len(sig_vals), len(tau_vals)))
    for r in dgrid:
        if r["tau_mix_kcat"] <= 0.15:
            i = sig_vals.index(r["sigma_lnk"])
            j = tau_vals.index(r["tau_mix_kcat"])
            Z[i, j] = r["minimax_SNR_P_net20"]

    TAU, SIG = np.meshgrid(tau_vals, sig_vals)
    cf = ax.contourf(TAU, SIG, Z, levels=np.linspace(0.0, 10.5, 22), cmap="YlGnBu")
    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label(r"Net-flux minimax SNR ($N_{\mathrm{enz}}=10, [P]_0/K_P=0.25$)")
    cs = ax.contour(TAU, SIG, Z, levels=[5.0], colors=[C_CRIMSON], linewidths=2.2, linestyles="--")
    ax.clabel(cs, fmt={5.0: "SNR = 5.0"}, fontsize=8.2)
    ax.axhline(0.20, color=C_ORANGE, lw=1.7, ls=":", label=r"English et al. (2006) $\sigma_{\ln k} = 0.20$")
    ax.set_xlabel(r"Microfluidic mixing product $\tau_{\mathrm{mix}} k_{\mathrm{cat}}^f$")
    ax.set_ylabel(r"Log-normal static rate disorder $\sigma_{\ln k}$")
    ax.set_title(r"(a) Static Disorder & Chamber Mixing ($N_{\mathrm{enz}} = 10$)")
    ax.legend(loc="upper right", fontsize=7.4, framealpha=0.92)

    # Panel (b): E. coli DHFR microfluidic mixing roll-off & background sweep (N_enz = 25)
    ax = axes[0, 1]
    msweep = kt_data["kt3"]["dhfr_20pct_disorder_mixing_sweep"]
    tau_ms = np.array([max(0.5, r["tau_mix_ms"]) for r in msweep])
    snr_net = np.array([r["SNR_net20"] for r in msweep])
    snr_fret = np.array([r["SNR_FRET_fwd20"] for r in msweep])
    tau_crit = kt_data["kt3"]["dhfr_1uM_dis20_critical_tau_mix_max_net20_ms"]

    ax.plot(
        tau_ms,
        snr_fret,
        "o-",
        color=C_GREEN,
        lw=2.2,
        ms=5.2,
        label=rf"Unidirectional FRET release ($\mathrm{{SNR}} \geq {min(snr_fret):.1f}$)",
    )
    ax.plot(
        tau_ms,
        snr_net,
        "s-",
        color=C_NAVY,
        lw=2.2,
        ms=5.0,
        label=rf"Signed net THF flux ($\tau_{{\mathrm{{mix,max}}}} = {tau_crit:.2f}\,\mathrm{{ms}}$)",
    )
    ax.axhline(5.0, color=C_CRIMSON, lw=1.9, ls="--", label="SNR = 5.0 threshold")
    ax.axvline(tau_crit, color=C_NAVY, lw=1.4, ls=":", label=rf"Net-flux mixing cutoff ({tau_crit:.2f} ms)")

    bgs = kt_data["kt3"]["dhfr_20pct_disorder_bg_sweep_at_5ms"]
    y_top = max(float(np.max(snr_fret)), float(np.max(snr_net))) * 1.16
    ax.set_xscale("log")
    ax.set_ylim(0.0, y_top)
    ax.set_xlabel(r"Microfluidic mixing time $\tau_{\mathrm{mix}}$ (ms; 0 ms plotted at 0.5 ms)")
    ax.set_ylabel(r"DHFR SNR ($20\%$ disorder, $N_{\mathrm{enz}}=25, [\mathrm{THF}]_0=1\,\mu\mathrm{M}$)")
    ax.set_title("(b) DHFR Taylor\u2013Aris Mixing Cutoff vs. FRET Immunity")
    ax.grid(True)
    ax.text(
        max(18.0, tau_crit * 1.55),
        y_top * 0.48,
        rf"Dark-count wall at 5 ms ($B_{{\mathrm{{bg}}}}/v_0 = 2.0$):"
        + "\n"
        + f"FRET SNR = {bgs[-1]['SNR_FRET_fwd20']:.2f}, Net SNR = {bgs[-1]['SNR_net20']:.2f}",
        fontsize=7.0,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8f9f9", "edgecolor": "#bdc3c7"},
    )
    ax.legend(loc="lower left", fontsize=6.9, framealpha=0.93)

    # Panel (c): Full 1,024-experiment (512 + 512) blind KMC standardized z-score distributions
    ax = axes[1, 0]
    sc_ch = np.array(kt_data["kt4_single"]["choke_Im_C1_samples"])
    sc_cl = np.array(kt_data["kt4_single"]["catlim_Im_C1_samples"])
    assert len(sc_ch) == 512 and len(sc_cl) == 512
    sc_mu, sc_sd = float(np.mean(sc_cl)), float(np.std(sc_cl))
    z_sc_ch = -(sc_ch - sc_mu) / sc_sd
    z_sc_cl = -(sc_cl - sc_mu) / sc_sd

    du_ch = np.log10(np.maximum(1e-12, np.array(kt_data["kt4_dual"]["choke_abs_C1_samples"])))
    du_cl = np.log10(np.maximum(1e-12, np.array(kt_data["kt4_dual"]["catlim_abs_C1_samples"])))
    assert len(du_ch) == 512 and len(du_cl) == 512
    du_mu, du_sd = float(np.mean(du_cl)), float(np.std(du_cl))
    z_du_ch = -(du_ch - du_mu) / du_sd
    z_du_cl = -(du_cl - du_mu) / du_sd

    bins = np.linspace(-3.8, 9.8, 52)
    ax.hist(z_sc_cl, bins=bins, density=True, alpha=0.38, color=C_SLATE, label=r"Single $[S](t)$ ($-\mathrm{Im}\,\hat{C}_1$): cat.-lim. (512 wells)")
    ax.hist(z_sc_ch, bins=bins, density=True, alpha=0.45, color=C_ORANGE, label=r"Single $[S](t)$ ($-\mathrm{Im}\,\hat{C}_1$): choked (512 wells)")
    ax.hist(z_du_ch, bins=bins, density=True, alpha=0.55, color=C_GREEN, label=r"Dual $[P](t)$ ($-\log_{10}|\hat{C}_1|$): choked (512 wells)")
    ax.hist(z_du_cl, bins=bins, density=True, histtype="step", lw=1.8, color=C_NAVY, label=r"Dual $[P](t)$ ($-\log_{10}|\hat{C}_1|$): cat.-lim. (512 wells)")

    ax.set_ylim(0.0, 0.95)
    ax.set_xlabel(r"Control-standardized z-score ($-\mathrm{Im}\,\hat{C}_1$ single vs. $-\log_{10}|\hat{C}_1|$ dual)")
    ax.set_ylabel("Empirical density across 1,024 KMC wells")
    ax.set_title(r"(c) Blind 1,024-Well KMC Lock-In Distributions ($10^5$ Turnovers)")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=6.8, framealpha=0.92)

    # Panel (d): Empirical blind classification ROC curves
    ax = axes[1, 1]
    fpr_s = np.array(kt_data["kt4_single"]["roc_fpr"])
    tpr_s = np.array(kt_data["kt4_single"]["roc_tpr"])
    fpr_df = np.array(kt_data["kt4_dual"]["roc_fpr"])
    tpr_df = np.array(kt_data["kt4_dual"]["roc_tpr"])
    fpr_dn = np.array(kt_data["kt4_dual"]["roc_fpr_net"])
    tpr_dn = np.array(kt_data["kt4_dual"]["roc_tpr_net"])

    auc_s1 = kt_data["kt4_single"]["roc_auc_1w"]
    auc_s2 = kt_data["kt4_single"]["roc_auc_2w"]
    auc_df = kt_data["kt4_dual"]["roc_auc_dual_P_FRET"]
    auc_dn = kt_data["kt4_dual"]["roc_auc_dual_P_net20"]

    ax.plot(fpr_df, tpr_df, color=C_GREEN, lw=2.5, label=f"Dual-channel FRET release (AUC = {auc_df:.4f})")
    ax.plot(fpr_dn, tpr_dn, color=C_TEAL, lw=2.2, ls="--", label=f"Dual-channel signed net flux (AUC = {auc_dn:.4f})")
    ax.plot(fpr_s, tpr_s, color=C_ORANGE, lw=2.1, label=rf"Single-channel $1\omega$ quadrature (AUC = {auc_s1:.4f})")
    ax.plot([0.0, 1.0], [0.0, 1.0], color=C_SLATE, lw=1.4, ls=":", label=rf"Chance diagonal (single $2\omega$ AUC = {auc_s2:.4f})")
    ax.axvline(0.05, color=C_CRIMSON, lw=1.2, ls="-.", alpha=0.8, label="5% false-positive rate")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("False positive rate (catalysis-limited misclassified)")
    ax.set_ylabel("True positive rate (product-release choke detected)")
    ax.set_title("(d) Blind 1,024-Well KMC Classification ROC Curves")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.92)

    out_path = FIG_DIR / "fig4_disorder_mixing_and_blind_kmc_roc.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(DERIVE_JSON, encoding="utf-8") as f:
        derive_data = json.load(f)
    with open(SOLVE_JSON, encoding="utf-8") as f:
        solve_data = json.load(f)
    with open(KT_JSON, encoding="utf-8") as f:
        kt_data = json.load(f)

    with stage_timeout(60, label="fig1_dyson_schur_adiabatic_collapse"):
        p1 = make_fig1(derive_data, solve_data)
    with stage_timeout(60, label="fig2_single_channel_snr_nogo_map"):
        p2 = make_fig2(solve_data, kt_data)
    with stage_timeout(60, label="fig3_dual_channel_escape_and_dhfr"):
        p3 = make_fig3(solve_data)
    with stage_timeout(60, label="fig4_disorder_mixing_and_blind_kmc_roc"):
        p4 = make_fig4(kt_data)

    for p in (p1, p2, p3, p4):
        assert p.exists() and p.stat().st_size > 20_000, f"Figure missing or empty: {p}"
    print(f"[04_figures] PASS -> generated 4 figures in {FIG_DIR.name}/")


if __name__ == "__main__":
    main()
