#!/usr/bin/env python3
"""Stage 4 (WS-16): Publication-Ready 300-DPI Figures (fig1..fig4.png).

Generates four journal-grade figures directly from 02_solve.json and 03_kill_tests.json
with zero internal lab tags in titles, axis labels, annotations, or legends.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE_DIR = Path(__file__).resolve().parent
ROOT = HERE_DIR if (HERE_DIR / "src" / "runtime_guard.py").is_file() else next((p for p in Path(__file__).resolve().parents if (p / "src" / "runtime_guard.py").is_file()), HERE_DIR)
sys.path.insert(0, str(ROOT))

from src.runtime_guard import enforce_thread_caps, stage_timeout

STREAM_DIR = Path(__file__).resolve().parent
FIG_DIR = STREAM_DIR / "figures"

# Colorblind-safe Okabe--Ito / publication palette
C_NAVY = "#1B3B6F"
C_TEAL = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#7A4988"
C_GOLD = "#E69F00"
C_GRAY = "#555555"
C_RED = "#B22222"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 10.0,
        "axes.titlesize": 10.8,
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.6,
        "axes.linewidth": 0.9,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.35,
        "savefig.dpi": 300,
    })


def make_fig1(d2: dict) -> Path:
    """Fig 1: Naive bias vs exact zero-bias filter + impedance-matched variance cancellation."""
    sweep = d2["o500_feedback_sweep"]
    g = np.array([r["g_fb"] for r in sweep], dtype=float)
    det_naive = np.array([r["naive_det_hat_m"] for r in sweep], dtype=float)
    det_exact = np.array([r["exact_det_hat_m"] for r in sweep], dtype=float)
    sig_th = np.array([r["exact_sig_det_m"] for r in sweep], dtype=float)
    sig_ng = np.array([r["exact_sig_det_nongaussian_cumulant"] for r in sweep], dtype=float)
    sig_mc = np.array([r["exact_mc_sig_det_m"] for r in sweep], dtype=float)
    sig_orc = float(sweep[0]["exact_sig_det_oracle_qp"])
    rho_th = np.array([r["exact_rho_qq_qp"] for r in sweep], dtype=float)
    rho_mc = np.array([r["exact_mc_rho_qq_qp"] for r in sweep], dtype=float)
    g_opt = float(d2["o500_gfb_opt_continuous"])
    sde_opt_std = float(d2["time_domain_sde_N64"]["g_fb_opt"]["methods"]["full_periodogram_boxcar"]["std_det"])
    sde_opt_rho = float(d2["time_domain_sde_N64"]["g_fb_opt"]["methods"]["full_periodogram_boxcar"]["rho_qq_qp"])

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.35), constrained_layout=True)

    # Panel (a): Theoretical reconstructed determinant det(V_hat^-)
    ax = axes[0]
    ax.plot(g, det_naive, color=C_ORANGE, lw=2.0, marker="s", ms=4.2, label="Naive closed-loop conjugation")
    ax.plot(g, det_exact, color=C_TEAL, lw=2.2, label="Exact feedback-decoupled")
    ax.axhline(1.0, color=C_GRAY, lw=1.0, ls=":", label=r"Physicality bound ($\det V^- = 1$)")
    ax.axvline(g_opt, color=C_GREEN, lw=1.1, ls="--", alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=2.0)
    ax.set_yticks([-1.0, 0.0, 1.0, 10.0, 100.0, 1000.0])
    ax.set_yticklabels([r"$-1$", r"$0$", r"$1$", r"$10^1$", r"$10^2$", r"$10^3$"])
    ax.set_xlabel(r"Feedback gain $g_{\mathrm{fb}}$")
    ax.set_ylabel(r"Reconstructed determinant $\det\widehat{V}^-$")
    ax.set_title(r"(a) Elimination of Feedback Bias (O500)")
    ax.set_ylim(-1.6, 5000.0)
    ax.grid(True, which="major")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.annotate(
        r"$\det\widehat{V}^- = -0.55$",
        xy=(0.10, -0.55), xytext=(0.015, -1.35),
        fontsize=8.3, color=C_ORANGE,
        arrowprops={"arrowstyle": "->", "color": C_ORANGE, "lw": 0.9},
    )
    ax.annotate(
        r"$g_{\mathrm{fb}}^* = 0.903$",
        xy=(g_opt, 1.39), xytext=(1.45, 0.2),
        fontsize=8.5, color=C_GREEN,
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 0.9},
    )

    # Panel (b): Determinant standard deviation sigma(det V^-) vs Oracle floor
    ax = axes[1]
    below_mask = sig_th < sig_orc
    ax.fill_between(
        g, sig_th, sig_orc, where=below_mask, interpolate=True,
        color=C_GREEN, alpha=0.16, label="Beats oracle floor"
    )
    ax.plot(g, sig_th, color=C_NAVY, lw=2.1, label="Bartlett + Isserlis (Gauss)")
    ax.plot(g, sig_ng, color=C_GOLD, lw=1.6, ls=":", label="Exact non-Gaussian cumulant")
    ax.plot(g, sig_mc, "o", color=C_TEAL, ms=4.5, mfc="white", mew=1.3, label=r"Whittle MC ($N=4000$)")
    ax.plot([g_opt], [sde_opt_std], "*", color=C_RED, ms=10.0, zorder=6, label=r"Van Loan SDE ($N=64$)")
    ax.axhline(sig_orc, color=C_ORANGE, lw=1.6, ls="--", label=r"Oracle exact-$V_{qp}^-$ floor ($1.70$)")
    ax.axvline(g_opt, color=C_GREEN, lw=1.1, ls="--", alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Feedback gain $g_{\mathrm{fb}}$")
    ax.set_ylabel(r"Determinant std $\sigma(\det\widehat{\mathcal{V}}^-)$")
    ax.set_title(r"(b) $18.4\times$ Variance Collapse Below Oracle")
    ax.set_ylim(0.95, 40.0)
    ax.grid(True, which="major")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)
    ax.annotate(
        r"$-24.2\%$ vs oracle",
        xy=(g_opt, 1.286), xytext=(0.055, 1.08),
        fontsize=8.3, color=C_GREEN, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 1.0},
    )

    # Panel (c): Cross-entry spectral correlation rho(V_qq^-, V_qp^-)
    ax = axes[2]
    ax.axhspan(0.0, 1.08, color=C_GREEN, alpha=0.06)
    ax.axhspan(-1.0, 0.0, color=C_ORANGE, alpha=0.06)
    ax.plot(g, rho_th, color=C_PURPLE, lw=2.1, label="Bartlett theory")
    ax.plot(g, rho_mc, "o", color=C_PURPLE, ms=4.2, mfc="white", mew=1.2, label="Whittle MC")
    ax.plot([g_opt], [sde_opt_rho], "*", color=C_RED, ms=10.0, zorder=6, label="Van Loan SDE")
    ax.axhline(0.0, color=C_GRAY, lw=0.9, ls=":")
    ax.axvline(g_opt, color=C_GREEN, lw=1.1, ls="--", alpha=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"Feedback gain $g_{\mathrm{fb}}$")
    ax.set_ylabel(r"Correlation $\rho(\widehat{\mathcal{V}}_{qq}^-, \widehat{\mathcal{V}}_{qp}^-)$")
    ax.set_title(r"(c) Impedance-Matched Spectral Overlap")
    ax.set_ylim(-0.92, 1.12)
    ax.grid(True, which="major")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.2)
    ax.annotate(
        r"Peak $\rho = +0.973$",
        xy=(1.0, 0.973), xytext=(0.04, 0.88),
        fontsize=8.4, color=C_PURPLE,
        arrowprops={"arrowstyle": "->", "color": C_PURPLE, "lw": 0.9},
    )
    ax.text(2.15, -0.82, "Over-damped\nsign flip", fontsize=8.1, color=C_ORANGE, ha="center")

    out = FIG_DIR / "fig1_wiener_bias_and_cancellation.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig2(d2: dict) -> Path:
    """Fig 2: All-5 settings GIE rescue + det(V^-) histograms + Van Loan SDE parity."""
    all5 = d2["all5_settings_rescue"]
    sids = ["P30", "P60", "Q60", "O60", "O500"]
    naive_vals = [all5[s]["naive_g0p005_gie_window_pct"] for s in sids]
    orc_vals = [all5[s]["oracle_exact_qp_unbiased_gie_window_pct"] for s in sids]
    opt_vals = [all5[s]["exact_opt_gie_window_pct"] for s in sids]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4), constrained_layout=True)

    # Panel (a): 5-setting grouped bar chart
    ax = axes[0]
    x = np.arange(len(sids))
    w = 0.26
    ax.bar(x - w, naive_vals, width=w, color=C_ORANGE, alpha=0.85, label=r"Naive ($g_{\mathrm{fb}}=0.005$)")
    ax.bar(x, orc_vals, width=w, color=C_GOLD, alpha=0.88, label=r"Unbiased oracle (exact $V_{qp}$)")
    ax.bar(x + w, opt_vals, width=w, color=C_TEAL, alpha=0.92, label=r"Exact decoupled ($g_{\mathrm{fb}}^*$)")
    for i, val in enumerate(opt_vals):
        ax.text(x[i] + w, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6, color=C_NAVY, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(sids)
    ax.set_ylabel("3-Ms GIE detection rate (%)")
    ax.set_title("(a) Finite-Time Detection Rescue Across Settings")
    ax.set_ylim(0.0, 128.0)
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.95, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))

    # Panel (b): Un-clamped det(V^-) histograms on O500
    ax = axes[1]
    h_base = d2["o500_det_histograms"]["g0p005"]
    h_opt = d2["o500_det_histograms"]["g_opt"]
    edges = np.asarray(h_opt["edges_zoom"], dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax.axvspan(-4.0, 1.0, color=C_RED, alpha=0.09, label=r"Unphysical ($\det\widehat{\mathcal{V}}^- < 1$)")
    ax.step(centers, h_base["naive_density_zoom"], where="mid", color=C_GRAY, lw=1.6, ls="--",
            label=r"Baseline naive ($g_{\mathrm{fb}}=0.005$)")
    ax.step(centers, h_opt["exact_density_zoom"], where="mid", color=C_TEAL, lw=2.0,
            label=r"Exact decoupled ($g_{\mathrm{fb}}^*=0.903$)")
    ax.fill_between(centers, 0.0, h_opt["exact_density_zoom"], step="mid", color=C_TEAL, alpha=0.18)
    ax.step(centers, h_opt["naive_density_zoom"], where="mid", color=C_ORANGE, lw=1.8,
            label=r"Naive ($g_{\mathrm{fb}}^*=0.903$, 0% GIE)")
    ax.axvline(1.0, color=C_RED, lw=1.1, ls=":")
    ax.axvline(1.3914, color=C_NAVY, lw=1.1, ls="-.", label=r"True $\det V^- = 1.391$")
    ax.set_xlim(-4.0, 15.0)
    ax.set_ylim(0.0, 0.72)
    ax.set_xlabel(r"Reconstructed determinant $\det\widehat{\mathcal{V}}^-$")
    ax.set_ylabel("Probability density")
    ax.set_title("(b) O500 Un-Clamped Determinant Distributions")
    ax.grid(True)
    ax.legend(loc="upper center", frameon=True, framealpha=0.92, fontsize=7.5)

    # Panel (c): Time-domain Van Loan SDE parity & DC-notch bias diagnostic (g_fb* = 0.9034)
    ax = axes[2]
    sde_m = d2["time_domain_sde_N64"]["g_fb_opt"]["methods"]
    th_sig = float(d2["o500_summary"]["opt_exact_sig_det_m"])
    labels = ["Bartlett\ntheory", "SDE\nboxcar", "SDE long\nWelch\n(no DC)", "SDE long\nWelch\n(DC cut)", "SDE short\nWelch\n(DC cut)"]
    sig_vals = [
        th_sig,
        sde_m["full_periodogram_boxcar"]["std_det"],
        sde_m["welch_long_nodetrend"]["std_det"],
        sde_m["welch_long_detrend_const"]["std_det"],
        sde_m["welch_short_detrend_const"]["std_det"],
    ]
    vpp_bias = [
        0.0,
        sde_m["full_periodogram_boxcar"]["bias_Vpp_vs_true"],
        sde_m["welch_long_nodetrend"]["bias_Vpp_vs_true"],
        sde_m["welch_long_detrend_const"]["bias_Vpp_vs_true"],
        sde_m["welch_short_detrend_const"]["bias_Vpp_vs_true"],
    ]
    vpp_se = [
        0.0,
        sde_m["full_periodogram_boxcar"]["se_mean_Vpp"],
        sde_m["welch_long_nodetrend"]["se_mean_Vpp"],
        sde_m["welch_long_detrend_const"]["se_mean_Vpp"],
        sde_m["welch_short_detrend_const"]["se_mean_Vpp"],
    ]
    y_pos = np.arange(len(labels))
    bar_colors = [C_NAVY, C_TEAL, C_TEAL, C_TEAL, C_TEAL]
    ax.barh(y_pos - 0.17, sig_vals, height=0.32, color=bar_colors, alpha=0.88, label=r"$\sigma(\det\widehat{\mathcal{V}}^-)$")
    ax.barh(y_pos + 0.17, vpp_bias, height=0.32, xerr=vpp_se, color=C_PURPLE, alpha=0.78, capsize=2.5,
            label=r"$\mathbb{E}[\widehat{\mathcal{V}}_{pp}^-] - V_{pp}^-$")
    # Highlight legend swatch matching primary SDE teal bars cleanly
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=C_NAVY, alpha=0.88, label=r"Bartlett $\sigma(\det\widehat{\mathcal{V}}^-)$"),
        Patch(facecolor=C_TEAL, alpha=0.88, label=r"SDE $\sigma(\det\widehat{\mathcal{V}}^-)$"),
        Patch(facecolor=C_PURPLE, alpha=0.78, label=r"$\mathbb{E}[\widehat{\mathcal{V}}_{pp}^-] - V_{pp}^-$"),
    ]
    ax.axvline(0.0, color=C_GRAY, lw=0.8)
    ax.axvline(th_sig, color=C_NAVY, lw=1.0, ls=":")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlabel(r"Determinant std / $\widehat{\mathcal{V}}_{pp}^-$ bias")
    ax.set_title(r"(c) Van Loan SDE Parity & DC-Notch Bias ($N=64$)")
    ax.set_xlim(-0.75, 1.85)
    ax.grid(True, axis="x")
    ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.93, fontsize=7.5)
    dc_bias_val = vpp_bias[4]
    dc_phys_pct = sde_m["welch_short_detrend_const"]["phys_pct"]
    ax.annotate(
        f"{dc_bias_val:+.3f}\n({dc_phys_pct:.1f}% phys)",
        xy=(dc_bias_val, 4.17), xytext=(-0.64, 3.05),
        fontsize=7.4, color=C_RED, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 0.8},
    )

    out = FIG_DIR / "fig2_gie_detectability_and_sde.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig3(d3: dict) -> Path:
    """Fig 3: 2D (eta_det, T_bath) phase diagrams (O500 & O60) + gain/delay tolerances."""
    kt1 = d3["KT1_calibration_delay_stability"]
    kt2 = d3["KT2_loss_temperature_phase_diagram"]

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.6), constrained_layout=True)

    # Panels (a) and (b): 2D heatmaps for O500 and O60
    for idx, (sid, panel_lbl) in enumerate([("O500", "(a) O500 Optical-Loss & Thermal Phase Map"), ("O60", "(b) O60 Optical-Loss & Thermal Phase Map")]):
        ax = axes[0, idx]
        sub = kt2[sid]
        eta = np.asarray(sub["eta_grid"], dtype=float)
        temp = np.asarray(sub["temp_grid_K"], dtype=float)
        gie = np.asarray(sub["gie_pct_2d"], dtype=float)
        beta = np.asarray(sub["beta_2d"], dtype=float)

        im = ax.pcolormesh(eta, temp, gie, shading="nearest", cmap="viridis", vmin=0.0, vmax=100.0)
        cs = ax.contour(eta, temp, beta, levels=[1.0], colors=["#FFFFFF"], linewidths=[2.0], linestyles=["--"])
        lbl_pos = [(0.972, 5.8)] if sid == "O500" else [(0.945, 2.0)]
        ax.clabel(cs, fmt={1.0: r"$E_N = 0$"}, fontsize=8.5, colors=["#FFFFFF"], manual=lbl_pos)
        ax.set_xlim(0.845, 1.005)
        ax.set_ylim(0.5, 12.5)
        cbar = fig.colorbar(im, ax=ax, pad=0.02)
        cbar.set_label("3-Ms GIE detection (%)")
        ax.set_xlabel(r"Optical detection efficiency $\eta_{\mathrm{det}}$")
        ax.set_ylabel(r"Bath temperature $T_{\mathrm{bath}}$ (K)")
        ax.set_title(panel_lbl)
        if sid == "O500":
            ax.plot([1.0], [4.0], "*", color=C_GOLD, ms=11.0, mec="black", mew=0.6, zorder=6)
            ax.annotate(
                f"Unmargined peak:\n{sub['peak_cryo_gie_pct']:.1f}% at {sub['peak_cryo_T_K']:.0f} K\n($z_{{0.01}}$ peak: {sub['peak_cryo_margined0p01_gie_pct']:.1f}% at {sub['peak_cryo_margined0p01_T_K']:.0f} K)",
                xy=(0.996, 4.0), xytext=(0.851, 2.2),
                fontsize=7.6, color="white", fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": C_GOLD, "lw": 1.1},
            )
            ax.text(0.855, 9.6, f"Killed:\n$\\eta < {sub['eta_kill_at_1K']:.3f}$\nor $T > {sub['T_kill_K_at_eta1']:.1f}$ K",
                    color="#FFE8D6", fontsize=8.2, bbox={"facecolor": "black", "alpha": 0.45, "pad": 3})
        else:
            ax.text(0.855, 8.6, f"More loss-tolerant:\n$\\eta_{{\\mathrm{{kill}}}} = {sub['eta_kill_at_1K']:.3f}$\n$T_{{\\mathrm{{kill}}}} = {sub['T_kill_K_at_eta1']:.1f}$ K",
                    color="#FFE8D6", fontsize=8.2, bbox={"facecolor": "black", "alpha": 0.45, "pad": 3})

    # Panel (c): Two-sided feedback gain calibration mismatch
    ax = axes[1, 0]
    g_rows = kt1["gain_mismatch_sweep"]
    dg_pct = np.array([r["rel_gain_error"] * 100.0 for r in g_rows], dtype=float)
    gie_g = np.array([r["gie_window_pct"] for r in g_rows], dtype=float)
    det_g = np.array([r["det_hat_m"] for r in g_rows], dtype=float)

    ax.axvspan(-2.0, 2.0, color=C_GREEN, alpha=0.12, label=r"$\pm 2\%$ calibration target")
    ax.plot(dg_pct, gie_g, color=C_NAVY, lw=2.1, marker="o", ms=5.0, label="GIE detection rate (%)")
    ax.set_xlabel(r"Unmodeled feedback gain error $\delta g / g_{\mathrm{fb}}$ (%)")
    ax.set_ylabel("O500 GIE detection rate (%)", color=C_NAVY)
    ax.tick_params(axis="y", labelcolor=C_NAVY)
    ax.set_ylim(0.0, 92.0)
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.plot(dg_pct, det_g, color=C_ORANGE, lw=1.8, ls="--", marker="s", ms=4.2, label=r"Reconstructed $\det\widehat{V}^-$")
    ax2.axhline(1.0, color=C_RED, lw=1.0, ls=":", label=r"Physicality bound ($\det V^- = 1$)")
    ax2.set_ylabel(r"Theoretical $\det\widehat{V}^-$", color=C_ORANGE)
    ax2.tick_params(axis="y", labelcolor=C_ORANGE)
    ax2.set_ylim(0.5, 2.35)
    ax.set_title("(c) Asymmetric Gain Calibration Sensitivity (O500)")

    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, loc="lower left", frameon=True, framealpha=0.92, fontsize=7.8)

    # Panel (d): Feedback loop phase/time delay tolerance + Nyquist ceiling callout
    ax = axes[1, 1]
    d_rows = kt1["phase_delay_sweep"]
    tau_s = np.array([r["tau_delay_s"] for r in d_rows], dtype=float)
    gie_d = np.array([r["gie_window_pct"] for r in d_rows], dtype=float)
    det_d = np.array([r["det_hat_m"] for r in d_rows], dtype=float)

    ax.axvspan(0.0, 2.0, color=C_GREEN, alpha=0.12, label=r"Low-bias regime ($\tau_{\mathrm{fb}} \leq 2$ s)")
    ax.plot(tau_s, gie_d, color=C_TEAL, lw=2.1, marker="o", ms=5.0, label="GIE detection rate (%)")
    ax.set_xlabel(r"Unmodeled feedback loop delay $\tau_{\mathrm{fb}}$ (s)")
    ax.set_ylabel("O500 GIE detection rate (%)", color=C_TEAL)
    ax.tick_params(axis="y", labelcolor=C_TEAL)
    ax.set_ylim(30.0, 72.0)
    ax.grid(True)

    ax2d = ax.twinx()
    ax2d.plot(tau_s, det_d, color=C_PURPLE, lw=1.8, ls="--", marker="^", ms=4.5, label=r"Reconstructed $\det\widehat{V}^-$")
    ax2d.axhline(1.0, color=C_RED, lw=1.0, ls=":")
    ax2d.set_ylabel(r"Theoretical $\det\widehat{V}^-$", color=C_PURPLE)
    ax2d.tick_params(axis="y", labelcolor=C_PURPLE)
    ax2d.set_ylim(0.80, 1.52)
    ax.set_title(r"(d) Loop Delay Tolerance & Nyquist Stability Margin")

    nyq = kt1["nyquist_stability"]
    ax.text(
        4.15, 60.5,
        f"Two-channel Nyquist:\nLimiting (+) PM = {nyq['limiting_phase_margin_deg']:.1f}$^\\circ$\n"
        f"$\\tau_{{\\mathrm{{crit}},+}} = {nyq['tau_crit_instability_s']:.1f}$ s\n"
        f"($\\tau_{{\\mathrm{{crit}},-}} = {nyq['minus_channel']['tau_crit_s']:.1f}$ s)",
        fontsize=8.0,
        bbox={"facecolor": "#F7F9FC", "edgecolor": C_NAVY, "alpha": 0.94, "pad": 4},
    )
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2d.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower left", frameon=True, framealpha=0.92, fontsize=7.9)

    out = FIG_DIR / "fig3_loss_temperature_calibration_map.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig4(d3: dict) -> Path:
    """Fig 4: Casimir/patch separation frontier + CQ boundary ROC + 1/f noise wall."""
    kt3 = d3["KT3_casimir_patch_masking"]
    kt4 = d3["KT4_cq_controls_roc_1f_noise"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4), constrained_layout=True)

    # Panel (a): Casimir--Polder & electrostatic patch-potential gradients vs gravity
    ax = axes[0]
    sw = kt3["sweep"]
    d_um = np.array([r["d_gap_um"] for r in sw], dtype=float)
    r_cp = np.array([r["ratio_cp_to_grav"] for r in sw], dtype=float)
    r_p10 = np.array([r["ratio_patch10mV_to_grav"] for r in sw], dtype=float)
    r_p50 = np.array([r["ratio_patch50mV_to_grav"] for r in sw], dtype=float)
    r_sh = np.array([r["shielded_local_cp_plus_p50_over_trap"] for r in sw], dtype=float)

    ax.loglog(d_um, r_cp, color=C_TEAL, lw=2.0, marker="o", ms=4.0, label="Unshielded Casimir (1 K)")
    ax.loglog(d_um, r_p10, color=C_GOLD, lw=1.9, marker="s", ms=3.8, label=r"Unshielded patch ($10$ mV)")
    ax.loglog(d_um, r_p50, color=C_ORANGE, lw=2.0, marker="^", ms=4.2, label=r"Unshielded patch ($50$ mV)")
    ax.loglog(d_um, r_sh, color=C_PURPLE, lw=1.7, ls="--", label=r"Shielded local trap ($50$ mV)")
    ax.axhline(0.10, color=C_GRAY, lw=1.0, ls=":")
    ax.axhline(1.00, color=C_RED, lw=1.1, ls="--")
    ax.axvline(kt3["baseline_d_gap_um"], color=C_GREEN, lw=1.2, ls="-.", label=r"Baseline gap ($399\,\mu$m)")
    ax.text(535.0, 1.45, "100% masking", fontsize=7.9, color=C_RED, ha="right")
    ax.text(21.0, 0.14, "10% threshold", fontsize=7.9, color=C_GRAY)
    ax.set_xticks([20, 50, 100, 200, 400])
    ax.set_xticklabels(["20", "50", "100", "200", "400"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel(r"Face-to-face mirror gap $d_{\mathrm{gap}}$ ($\mu$m)")
    ax.set_ylabel(r"Stiffness ratio ($k_{\mathrm{EM}}/k_G$ or $k_{\mathrm{loc}}/m\Omega^2$)")
    ax.set_title("(a) Casimir & Patch-Potential Separation Frontier")
    ax.set_xlim(18.0, 560.0)
    ax.set_ylim(1e-6, 1e3)
    ax.grid(True, which="major")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.5)

    # Panel (b): Oppenheim CQ boundary margin ROC curve
    ax = axes[1]
    roc = kt4["theorem3_margin_roc"]
    z = np.array([r["z_margin"] for r in roc], dtype=float)
    fp_cq = np.array([r["cq_boundary_adaptive_fp_pct"] for r in roc], dtype=float)
    nom_a = np.array([r["nominal_alpha_pct"] for r in roc], dtype=float)
    tp_q = np.array([r["o500_true_power_window_pct"] for r in roc], dtype=float)

    ax.plot(z, tp_q, color=C_TEAL, lw=2.2, marker="o", ms=4.5, label="Quantum O500 power (%)")
    ax.plot(z, fp_cq, color=C_ORANGE, lw=2.1, marker="s", ms=4.3, label=r"Adaptive $\beta=1$ CQ FP ($\Delta S_{ww}^+=0$)")
    ax.plot(z, nom_a, color=C_GRAY, lw=1.3, ls="--", label=r"Gaussian tail $1-\Phi(z)$ (%)")
    ax.axvline(2.3263, color=C_GREEN, lw=1.2, ls="-.", label=r"$z_{0.01} = 2.33$ ($\beta > 4.69$)")
    ax.set_xlabel(r"One-sided margin multiplier $z_\alpha$ ($\widehat{\beta} > 1 + z_\alpha \sigma_\beta^{\mathrm{null}}$)")
    ax.set_ylabel("Probability / rate (%)")
    ax.set_title("(b) Classical-Quantum Boundary Margin Trade-Off")
    ax.set_xlim(-0.08, 3.6)
    ax.set_ylim(-2.0, 72.0)
    ax.grid(True)
    ax.legend(loc="center right", frameon=True, framealpha=0.93, fontsize=7.7)
    fp_z0 = float(fp_cq[0])
    idx_01 = int(np.argmin(np.abs(z - 2.3263)))
    fp_z01 = float(fp_cq[idx_01])
    ax.annotate(
        f"FP: {fp_z0:.1f}% \u2192 {fp_z01:.2f}%",
        xy=(float(z[idx_01]), fp_z01), xytext=(1.02, 16.0),
        fontsize=8.2, color=C_ORANGE, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_ORANGE, "lw": 1.0},
    )

    # Panel (c): Non-Markovian 1/f and 1/f^2 differential force noise attack
    ax = axes[2]
    f1 = [r for r in kt4["non_markovian_1f_noise_attack"]["flicker_1_over_f"] if r["r_amp_at_Om_minus"] > 0]
    f2 = [r for r in kt4["non_markovian_1f_noise_attack"]["random_walk_1_over_f2"] if r["r_amp_at_Om_minus"] > 0]
    r1 = np.array([r["r_amp_at_Om_minus"] for r in f1], dtype=float)
    g1 = np.array([r["gie_window_pct"] for r in f1], dtype=float)
    g1_m = np.array([r["gie_margined0p01_pct"] for r in f1], dtype=float)
    r2 = np.array([r["r_amp_at_Om_minus"] for r in f2], dtype=float)
    g2 = np.array([r["gie_window_pct"] for r in f2], dtype=float)
    g_clean = float(kt4["non_markovian_1f_noise_attack"]["flicker_1_over_f"][0]["gie_window_pct"])
    i_pk = int(np.argmax(g1))

    ax.semilogx(r1, g1, color=C_NAVY, lw=2.1, marker="o", ms=4.6, label=r"$1/f$ flicker (unmargined)")
    ax.semilogx(r1, g1_m, color=C_TEAL, lw=1.9, ls="--", marker="s", ms=4.0, label=r"$1/f$ flicker ($z_{0.01}$ margined)")
    ax.semilogx(r2, g2, color=C_RED, lw=2.1, marker="^", ms=5.0, label=r"$1/f^2$ random-walk drift")
    ax.axhline(g_clean, color=C_GREEN, lw=1.2, ls=":", label=f"White-noise baseline ({g_clean:.1f}%)")
    ax.set_xlabel(r"Low-frequency noise ratio $r = S_{ww}^{\mathrm{tech}}(\Omega_-)/S_{ww,0}$")
    ax.set_ylabel("O500 GIE detection rate (%)")
    ax.set_title("(c) Non-Markovian Low-Frequency Force Noise Wall")
    ax.set_xlim(8e-5, 1.3)
    ax.set_ylim(-4.0, 112.0)
    ax.grid(True, which="major")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)
    ax.annotate(
        f"Biased peak ({g1[i_pk]:.1f}%)\nsuppressed by margin",
        xy=(r1[i_pk], g1[i_pk]), xytext=(1.05e-4, 98.5),
        fontsize=7.5, color=C_NAVY,
        arrowprops={"arrowstyle": "->", "color": C_NAVY, "lw": 0.9},
    )

    out = FIG_DIR / "fig4_casimir_and_cq_controls.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> int:
    enforce_thread_caps(max_threads=2)
    t0 = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    d2 = json.loads((STREAM_DIR / "02_solve.json").read_text(encoding="utf-8"))
    d3 = json.loads((STREAM_DIR / "03_kill_tests.json").read_text(encoding="utf-8"))

    with stage_timeout(60, label="ws16_stage4_figures"):
        p1 = make_fig1(d2)
        p2 = make_fig2(d2)
        p3 = make_fig3(d3)
        p4 = make_fig4(d3)

    elapsed = time.perf_counter() - t0
    print(f"Stage 4 (04_figures.py) generated 4 300-DPI PNGs in {elapsed:.2f}s:")
    for p in (p1, p2, p3, p4):
        print(f"  {p.name} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
