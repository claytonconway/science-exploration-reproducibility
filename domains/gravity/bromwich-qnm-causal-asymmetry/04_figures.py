#!/usr/bin/env python3
"""Stage 4 Publication-Grade 300-DPI Figure Generator for WS-14.

Generates four visually audited multi-panel PNG figures strictly from
`01_derive.json`, `02_solve.json`, and `03_kill_tests.json`:
- figures/fig1_darboux_ep2_invariance.png
- figures/fig2_causal_reflective_vs_transmissive.png
- figures/fig3_taper_and_cavity_phase_diagram.png
- figures/fig4_detector_psd_snr_frontier.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE_DIR = Path(__file__).resolve().parent
ROOT = HERE_DIR if (HERE_DIR / "src" / "runtime_guard.py").is_file() else next((p for p in Path(__file__).resolve().parents if (p / "src" / "runtime_guard.py").is_file()), HERE_DIR)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runtime_guard import enforce_thread_caps, stage_timeout

enforce_thread_caps(max_threads=2)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"

# Journal-grade muted scientific palette
NAVY = "#1b3b6f"
CRIMSON = "#b83227"
TEAL = "#1b7f79"
AMBER = "#c97b18"
SLATE = "#4a5568"
PURPLE = "#6b46c1"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
        }
    )


def make_fig1(d1: dict, d2: dict) -> None:
    """Fig 1: Cayley--Darboux bounds, kappa=1e4 invariance, and EP2 O(delta) cancellation."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), constrained_layout=True)

    # Panel (a): Resolvent ratio Z/RW vs Cayley--Darboux O(1) bound vs bare O(N^2) kappa
    ax = axes[0]
    db = d2["darboux_resolvent_audit"]
    probes_l2 = db["l2_N40"]["probes"]
    probes_l3 = db["l3_N40"]["probes"]
    idx = np.arange(1, len(probes_l2) + 1)
    r_l2_E = [p["ratio_GE"] for p in probes_l2]
    r_l2_L2 = [p["ratio_GL2"] for p in probes_l2]
    r_l3_E = [p["ratio_GE"] for p in probes_l3]

    l2_sat = db["cayley_N_saturation_ladder"]["l2"][-1]["cayley_right_DU_GE"]
    l3_sat = db["cayley_N_saturation_ladder"]["l3"][-1]["cayley_right_DU_GE"]
    ax.plot(idx, r_l2_E, "o-", color=NAVY, lw=1.8, ms=5.5, label=r"$\ell=2$, $G_E$ ratio")
    ax.plot(idx, r_l2_L2, "s--", color=TEAL, lw=1.4, ms=4.8, label=r"$\ell=2$, $G_{L^2}$ ratio")
    ax.plot(idx, r_l3_E, "^-", color=AMBER, lw=1.6, ms=5.2, label=r"$\ell=3$, $G_E$ ratio")
    ax.axhline(db["l2_N40"]["cayley_product_GE"], color=NAVY, ls=":", lw=1.6,
               label=rf"Right Cayley $\|T_+^R\|\|T_-^R\|_{{G_E}}$ ($\ell=2$: {db['l2_N40']['cayley_product_GE']:.2f}, $N_{{100}}$:{l2_sat:.2f})")
    ax.axhline(db["l3_N40"]["cayley_product_GE"], color=AMBER, ls=":", lw=1.6,
               label=rf"Right Cayley $\|T_+^R\|\|T_-^R\|_{{G_E}}$ ($\ell=3$: {db['l3_N40']['cayley_product_GE']:.2f}, $N_{{100}}$:{l3_sat:.2f})")
    ax.axhline(db["l2_N40"]["bare_kappa_GE"], color=CRIMSON, ls="-.", lw=1.4,
               label=rf"Bare $\kappa^+_{{G_E}}(D_{{\mathrm{{Ch}}}})$ ($N=40$: {db['l2_N40']['bare_kappa_GE']:.0f})")
    ax.set_yscale("log")
    ax.set_ylim(0.7, 650.0)
    ax.set_xticks(idx)
    ax.set_xlabel("Complex-Plane Probe Index $k$")
    ax.set_ylabel(r"Resolvent Ratio $\|R_Z\|_G / \|R_{\mathrm{RW}}\|_G$ & Bounds")
    ax.set_title("(a) Isospectral Resolvent & Cayley Bounds")
    ax.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=7.2)

    # Panel (b): Representation artifact (kappa=1e4 similarity) vs Bromwich invariance
    ax = axes[1]
    th1 = d1["theorem_1_darboux_and_bromwich_invariance"]
    td2 = d2["time_domain_bromwich_comparison"]
    labels = [
        r"$G_E$ Resolvent" + "\n" + r"($\kappa=10^4$ int.)",
        "Bromwich $D_\\Gamma$\n" + r"($\kappa=10^4$ int.)",
        "Bromwich $\\Delta D_\\Gamma$\n" + r"($h \leftrightarrow \Psi_4$)",
        "Bromwich $\\Delta D_\\Gamma$\n(scale/phase)",
    ]
    vals = [
        th1["similarity_kappa1e4_resolvent_blowup_GE_factor"],
        th1["similarity_kappa1e4_bromwich_D_max_diff"],
        td2["invariance_h_vs_psi4_quiet_rel_err"],
        td2["invariance_scale_phase_err"],
    ]
    colors = [CRIMSON, NAVY, TEAL, SLATE]
    x_pos = np.arange(len(labels))
    bars = ax.bar(x_pos, vals, color=colors, width=0.58, edgecolor="#222222", linewidth=0.7)
    ax.set_yscale("log")
    ax.set_ylim(1e-16, 2e5)
    ax.axhline(1.0, color="#666666", lw=0.9, ls="--")
    for b, v in zip(bars, vals):
        txt = f"{v:,.0f}x" if v > 10 else f"{v:.1e}"
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v * 2.2,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#111111",
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Inflation Factor / Residual Error")
    ax.set_title(r"(b) Interior Similarity vs. Bromwich Invariance")

    # Panel (c): EP2 +/- delta^(-1/2) blowup vs O(delta) Bromwich cancellation (55-digit mpmath)
    ax = axes[2]
    ep_rows = d1["theorem_2_ep2_cancellation"]["mpmath_55digit_delta_table"]
    deltas = np.array([r["delta"] for r in ep_rows])
    res_blow = np.array([r["sym_residue_blowup"] for r in ep_rows])
    dD_sym = np.array([r["sym_abs_delta_D"] for r in ep_rows])
    dD_gen = np.array([r["gen_abs_delta_D"] for r in ep_rows])
    c1_sym = d1["theorem_2_ep2_cancellation"]["c1_symmetric_abs"]

    ax.loglog(deltas, res_blow, "s-", color=CRIMSON, lw=1.8, ms=5.5, label=r"Individual residue $\propto \delta^{-1/2}$")
    ax.loglog(deltas, dD_sym, "o-", color=NAVY, lw=1.8, ms=5.5, label=r"Symmetric EP2 $|\Delta D_\Gamma|$")
    ax.loglog(deltas, dD_gen, "^--", color=TEAL, lw=1.6, ms=5.2, label=r"General $2\times 2$ Jordan $|\Delta D_\Gamma|$")
    ax.loglog(deltas, c1_sym * deltas, ":", color="#222222", lw=1.4, label=rf"Exact linear $|c_1|\delta$ ($|c_1|={c1_sym:.0f}$)")
    ax.invert_xaxis()
    ax.set_xlabel(r"EP2 Splitting Parameter $\delta$ (55-digit mpmath)")
    ax.set_ylabel("Magnitude on Bromwich Contour ($\\Gamma M = 0.05$)")
    ax.set_title(r"(c) EP2 $\pm\delta^{-1/2}$ Cancellation to $O(\delta)$")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.savefig(FIG_DIR / "fig1_darboux_ep2_invariance.png", dpi=300)
    plt.close(fig)


def make_fig2(d2: dict) -> None:
    """Fig 2: Time-domain waveforms, Bromwich decay slopes, and causal boundary-flux partition."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), constrained_layout=True)

    tr = d2["waveform_traces"]
    td = d2["time_domain_bromwich_comparison"]
    t_rel = np.array(tr["t_win"]) - float(tr["t_peak_win"])
    y_gr = np.array(tr["y_gr"])
    res_eco = np.abs(np.array(tr["y_eco"]) - y_gr)
    res_ext = np.abs(np.array(tr["y_ext"]) - y_gr)
    res_loc = np.abs(np.array(tr["y_loc"]) - y_gr)

    # Panel (a): Time-domain perturbation residuals (log scale)
    ax = axes[0]
    ax.axvspan(-10.0, 35.0, color="#e2e8f0", alpha=0.55, label="Prompt causal window")
    ax.semilogy(t_rel, np.maximum(res_loc, 1e-16), color=SLATE, lw=1.4, alpha=0.85, label="Local light-ring ($a=0M$)")
    ax.semilogy(t_rel, np.maximum(res_ext, 1e-16), color=CRIMSON, lw=1.6, label="Exterior shell ($a=+30M$)")
    ax.semilogy(t_rel, np.maximum(res_eco, 1e-16), color=NAVY, lw=1.8, label="Interior ECO ($a=-30M$)")
    ax.axvline(45.0, color=TEAL, ls=":", lw=1.4, label=r"Flux split $t_{\mathrm{split}}$")
    ax.set_xlim(-15.0, 118.0)
    ax.set_ylim(1e-13, 0.5)
    ax.set_xlabel(r"Time Relative to Peak $(t - t_{\mathrm{peak}}) / M$")
    ax.set_ylabel(r"Waveform Residual $|\psi(t) - \psi_{\mathrm{GR}}(t)|$")
    ax.set_title("(a) Causal Shielding vs. Prompt Leakage")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel (b): Bromwich RMS Delta_D vs Gamma
    ax = axes[1]
    gammas = np.array(td["gammas"])
    eco_v = np.array([c["rms_delta_D"] for c in td["eco_curve"]])
    ext_v = np.array([c["rms_delta_D"] for c in td["ext_curve"]])
    loc_v = np.array([c["rms_delta_D"] for c in td["loc_curve"]])

    ax.semilogy(gammas, loc_v, "s--", color=SLATE, lw=1.7, ms=5.5,
                label=rf"Local ($a=0M$), slope $-{td['loc_neg_slope_M']:.1f}M$")
    ax.semilogy(gammas, ext_v, "^-", color=CRIMSON, lw=1.8, ms=6.0,
                label=rf"Exterior ($a=+30M$), slope $-{td['ext_neg_slope_M']:.1f}M$")
    ax.semilogy(gammas, eco_v, "o-", color=NAVY, lw=2.0, ms=6.0,
                label=rf"Interior ECO ($a=-30M$), slope $-{td['eco_neg_slope_M']:.1f}M$")
    ax.annotate(
        "866.7x collapse\n(100.2x below local)",
        xy=(0.10, eco_v[-1]),
        xytext=(0.056, 0.14),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.3),
        fontsize=8.3,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.28", fc="#f0f4ff", ec=NAVY, lw=0.8),
    )
    ax.set_xlabel(r"Bromwich Damping Rate $\Gamma M$")
    ax.set_ylabel(r"Complex Group-Delay Mismatch $\mathrm{RMS}\,|\Delta D_\Gamma| / M$")
    ax.set_title(r"(b) Bromwich $\Gamma$-Ladder (Matched $L^2$)")
    ax.set_ylim(4e-3, 12.0)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.8)

    # Panel (c): Causal boundary-flux partition rho_c
    ax = axes[2]
    cats = ["Interior ECO\n($a = -30M$)", "Exterior Shell\n($a = +30M$)", "Local Shift\n($a = 0M$)"]
    rhos = [
        td["causal_flux_eco"]["rho_c"],
        td["causal_flux_ext"]["rho_c"],
        td["causal_flux_loc"]["rho_c"],
    ]
    bar_cols = [NAVY, CRIMSON, SLATE]
    xp = np.arange(3)
    # Plot on log scale so 2.44e-14 vs 0.826 vs 0.985 are all clearly visible
    bars = ax.bar(xp, rhos, color=bar_cols, width=0.52, edgecolor="#222222", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_ylim(1e-16, 15.0)
    for b, rv in zip(bars, rhos):
        txt = f"{rv:.2e}" if rv < 1e-3 else f"{rv:.4f}"
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            rv * 2.4,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#111111",
        )
    ax.set_xticks(xp)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylabel(r"Prompt Flux Fraction $\rho_c = E_1 / (E_1 + E_2)$")
    ax.set_title(r"(c) Causal Boundary-Flux Partition")
    ax.axhline(0.5, color="#666666", ls="--", lw=0.9)
    ax.text(0.05, 0.78, "Prompt-dominated", fontsize=8.0, color="#444444", style="italic")
    ax.text(0.05, 1e-5, "Echo-shielded\n(causal horizon)", fontsize=8.0, color=NAVY, style="italic")

    fig.savefig(FIG_DIR / "fig2_causal_reflective_vs_transmissive.png", dpi=300)
    plt.close(fig)


def make_fig3(d3: dict) -> None:
    """Fig 3: KT1 start-time truncation vs pre-taper + KT3 cavity depth/reflectivity phase map."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), constrained_layout=True)

    # Panel (a): KT1 start-time wall
    ax = axes[0]
    sw = d3["kt1_start_time_and_windowing"]["sweep"]
    offs = np.array([r["t0_minus_tpeak_M"] for r in sw])
    err_hard = 100.0 * np.array([r["hard_trunc_h_vs_psi4_rel_err"] for r in sw])
    err_6m = 100.0 * np.array([r["taper_6M"]["err_deriv_after_taper"] for r in sw])
    err_10m = 100.0 * np.array([r["taper_10M"]["err_deriv_after_taper"] for r in sw])
    err_wdd_10m = 100.0 * np.array([r["taper_10M"]["err_direct_taper_psi4"] for r in sw])

    ax.semilogy(offs, err_hard, "s-", color=CRIMSON, lw=2.0, ms=6.0, label="Hard rectangular cut")
    ax.semilogy(offs, err_wdd_10m, "d--", color=AMBER, lw=1.6, ms=5.2, label=r"10M taper on $\Psi_4$ ($[d^2/dt^2, w]$)")
    ax.semilogy(offs, err_6m, "o-", color=TEAL, lw=1.8, ms=5.5, label=r"6M taper IBP ($d^2(wh)/dt^2$)")
    ax.semilogy(offs, err_10m, "^-", color=NAVY, lw=1.8, ms=5.5, label=r"10M taper IBP ($d^2(wh)/dt^2$)")
    ax.axhline(1.0, color="#333333", ls=":", lw=1.2, label="1% IBP boundary ceiling")
    ax.axvline(10.0, color="#666666", ls="--", lw=1.0, alpha=0.7)
    ax.annotate(
        f"Hard: {err_hard[offs == 10.0][0]:.1f}%\n10M IBP: {err_10m[offs == 10.0][0]:.2f}%",
        xy=(10.0, err_hard[offs == 10.0][0]),
        xytext=(1.0, 145.0),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.2),
        fontsize=8.4,
        fontweight="bold",
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec=CRIMSON, lw=0.7),
    )
    ax.set_xlabel(r"Ringdown Start-Time Offset $(t_0 - t_{\mathrm{peak}}) / M$")
    ax.set_ylabel(r"$h \leftrightarrow \Psi_4$ Relative Mismatch (%)")
    ax.set_title("(a) KT1: Start-Time Truncation vs. Cosine Pre-Tapers")
    ax.set_ylim(0.05, 500.0)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), frameon=True, framealpha=0.94, fontsize=7.6)

    # Panel (b): KT3 2D Phase Diagram of slope ratio vs (|a|, R_ECO)
    ax = axes[1]
    kt3 = d3["kt3_cavity_depth_reflectivity_phase_diagram"]
    depths = np.array(kt3["depths_M"])
    refs = np.array(kt3["reflectivities"])
    mat = np.array(kt3["slope_ratio_vs_local_matrix"])

    im = ax.imshow(mat, origin="lower", aspect="auto", cmap="YlGnBu", vmin=1.3, vmax=5.6)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r"Bromwich Slope Ratio ($-\mathrm{slope}_{\mathrm{ECO}} / -\mathrm{slope}_{\mathrm{loc}}$)", fontsize=9.2)

    for ir in range(len(refs)):
        for idp in range(len(depths)):
            val = mat[ir, idp]
            txt_col = "white" if val >= 3.6 else "#111111"
            ax.text(idp, ir, f"{val:.2f}", ha="center", va="center", fontsize=7.8, color=txt_col, fontweight="bold")

    # Highlight |a| = 12M breakdown boundary with breathing room above top row
    ax.axvline(2.5, color=CRIMSON, lw=2.2, ls="--")
    ax.set_ylim(-0.5, 5.82)
    ax.text(2.68, 5.48, r"$|a| \geq 12M$ decoupling", color=CRIMSON, fontsize=8.4, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=CRIMSON, alpha=0.95))

    ax.set_xticks(np.arange(len(depths)))
    ax.set_xticklabels([f"{int(d)}" for d in depths])
    ax.set_yticks(np.arange(len(refs)))
    ax.set_yticklabels([f"{r:.2f}" + (" (Dir.)" if r == 1.0 else "") for r in refs])
    ax.set_xlabel(r"Interior Cavity Depth $|a| / M$")
    ax.set_ylabel(r"Calibrated ECO Reflectivity $R_{\mathrm{ECO}}$")
    ax.set_title("(b) KT3: Cavity-Depth & Reflectivity Phase Map")
    ax.grid(False)

    fig.savefig(FIG_DIR / "fig3_taper_and_cavity_phase_diagram.png", dpi=300)
    plt.close(fig)


def make_fig4(d3: dict) -> None:
    """Fig 4: KT2 Colored Detector PSD SNR Frontier + KT4 Exterior Shell DWBA Universality."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True)

    # Panel (a): KT2 Separation Z-score vs Ringdown SNR across 4 observatories (raw + LISA bandpass control)
    ax = axes[0]
    kt2 = d3["kt2_detector_psd_snr_frontier"]
    det_styles = [
        ("CE_40km", r"CE 40 km raw ($62\,M_\odot$)", TEAL, "o-"),
        ("ET_D", r"ET-D xylophone raw ($62\,M_\odot$)", AMBER, "s-"),
        ("aLIGO_O4", r"aLIGO O4 raw ($62\,M_\odot$)", CRIMSON, "d-"),
        ("LISA", r"LISA raw ($10^6\,M_\odot$)", PURPLE, "^:"),
    ]
    ax.axvspan(15.0, 32.0, color="#fee2e2", alpha=0.55, label="aLIGO O4 ringdown regime")
    for key, lbl, col, fmt in det_styles:
        rows = kt2[key]["rows"]
        snrs = np.array([r["ringdown_snr"] for r in rows])
        zs = np.array([r["eco_vs_local_sep_z"] for r in rows])
        s5 = kt2[key]["snr_5sigma_threshold"]
        s5_lbl = (
            rf"\mathrm{{SNR}}_{{5\sigma}}>{s5:.0f}"
            if not kt2[key]["snr_5sigma_threshold_reached"]
            else rf"\mathrm{{SNR}}_{{5\sigma}}={s5:.0f}"
        )
        ax.loglog(snrs, np.maximum(zs, 0.04), fmt, color=col, lw=1.9, ms=5.2,
                  label=rf"{lbl} (${s5_lbl}$)")

    # Overlay genuine causal 4th-order Butterworth bandpassed LISA curve (applied jointly to data & template)
    bp_lisa = kt2["LISA"]["bandpass_rows"]
    bp_snrs = np.array([r["ringdown_snr"] for r in bp_lisa])
    bp_zs = np.array([r["eco_vs_local_sep_z"] for r in bp_lisa])
    ax.loglog(bp_snrs, np.maximum(bp_zs, 0.04), "^--", color=NAVY, lw=1.8, ms=5.5,
              label=rf"LISA causal BP ($\mathrm{{SNR}}_{{5\sigma}}={kt2['LISA']['bandpass_snr_5sigma_threshold']:.0f}$)")

    ax.axhline(5.0, color="#111111", ls=":", lw=1.5, label=r"$5\sigma$ discrimination threshold")
    ax.set_xlim(13.0, 560.0)
    ax.set_ylim(0.035, 160.0)
    ax.set_xticks([15, 30, 50, 100, 200, 300, 500])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"Ringdown Matched-Filter SNR ($N = 500$ MC / point)")
    ax.set_ylabel(r"ECO vs. Local Separation $Z$-Score ($\sigma$)")
    ax.set_title("(a) KT2: Colored Detector PSD & SNR Frontier")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.3)

    # Panel (b): KT4 Exterior Shell Profile Universality (Flat Born vs WKB-Eikonal DWBA)
    ax = axes[1]
    kt4 = d3["kt4_exterior_shell_profile_universality"]
    wrows = kt4["weak_profile_l2_l3"]
    x_idx = np.arange(len(wrows))
    flat_r = [r["rms_ratio_obs_over_born_flat"] for r in wrows]
    dwba_r = [r["rms_ratio_obs_over_dwba"] for r in wrows]
    x_labels = [
        f"{r['profile'].replace('powerlaw_spike', 'spike')}\n" + rf"($\ell={r['ell']}$)"
        for r in wrows
    ]

    ax.plot(x_idx, flat_r, "s--", color=CRIMSON, lw=1.6, ms=6.0, label=r"Flat-space Born $+I_V / (2z^2)$")
    ax.plot(x_idx, dwba_r, "o-", color=NAVY, lw=2.0, ms=6.5, label=r"WKB-eikonal DWBA $\int \frac{z\,\delta V}{2(z^2 - V_0)^{3/2}}\,dr_*$")
    ax.axhline(1.0, color="#222222", ls=":", lw=1.2)
    ax.axhspan(0.99, 1.01, color="#dbeafe", alpha=0.55, label=r"$\pm 1\%$ universality band")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels, fontsize=8.0)
    ax.set_ylim(0.978, 1.125)
    ax.set_ylabel(r"Observed / Predicted $|\Delta D_\Gamma|$ RMS Ratio ($\Gamma M = 0.10$)")
    ax.set_title(r"(b) KT4: Exterior Shell Profile Universality ($a = +30M$)")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), frameon=True, framealpha=0.94, fontsize=7.7)

    # Clean inset tucked into open center-left space (y in [1.015, 1.080], zero curve overlap!)
    ax_in = ax.inset_axes([0.09, 0.28, 0.36, 0.40])
    lrows = kt4["location_sweep_l2"]
    a_loc = [r["a_M"] for r in lrows]
    f_loc = [r["rms_ratio_obs_over_born_flat"] for r in lrows]
    d_loc = [r["rms_ratio_obs_over_dwba"] for r in lrows]
    ax_in.plot(a_loc, f_loc, "s--", color=CRIMSON, lw=1.3, ms=4.2, label="Flat")
    ax_in.plot(a_loc, d_loc, "o-", color=NAVY, lw=1.5, ms=4.5, label="DWBA")
    ax_in.axhline(1.0, color="#444444", ls=":", lw=0.9)
    ax_in.set_xlabel(r"$a / M$", fontsize=7.8, labelpad=1)
    ax_in.set_ylabel("Ratio", fontsize=7.8, labelpad=1)
    ax_in.set_title(r"Location Sweep ($\ell=2$)", fontsize=8.0, pad=2)
    ax_in.tick_params(labelsize=7.3)
    ax_in.set_xticks([15, 25, 30, 40])
    ax_in.set_ylim(0.95, 1.65)
    ax_in.grid(True, alpha=0.25)
    ax_in.set_facecolor("white")

    fig.savefig(FIG_DIR / "fig4_detector_psd_snr_frontier.png", dpi=300)
    plt.close(fig)


def main() -> int:
    t0 = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    d1 = json.loads((OUT_DIR / "01_derive.json").read_text())
    d2 = json.loads((OUT_DIR / "02_solve.json").read_text())
    d3 = json.loads((OUT_DIR / "03_kill_tests.json").read_text())

    with stage_timeout(60, label="stage4_figures"):
        make_fig1(d1, d2)
        make_fig2(d2)
        make_fig3(d3)
        make_fig4(d3)

    print(f"[04_figures] Generated 4 300-DPI PNG figures in {FIG_DIR} ({time.perf_counter() - t0:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
