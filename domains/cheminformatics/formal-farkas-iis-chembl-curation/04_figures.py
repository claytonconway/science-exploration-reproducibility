#!/usr/bin/env python3
"""Stage 4 (04_figures.py): Generate Four Publication-Grade 300-DPI Figures for
Hybrid Hodge-Screened Rational Farkas IIS Certificates, Extreme-Value Noise Calibration,
Convex vs. Combinatorial Witness-Network Fault Localization, and Multi-Assay QSAR Rescue.

All titles, axis labels, legends, and annotations use journal-clean scientific
nomenclature (zero internal lab or kill-test codes, zero em-dashes, zero text
overlaps, and zero hardcoded paths).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HERE_DIR = Path(__file__).resolve().parent
REPO_ROOT = HERE_DIR if (HERE_DIR / "src" / "runtime_guard.py").is_file() else next((p for p in Path(__file__).resolve().parents if (p / "src" / "runtime_guard.py").is_file()), HERE_DIR)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime_guard import enforce_thread_caps, stage_timeout  # noqa: E402

enforce_thread_caps(max_threads=2)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
from matplotlib.patches import Patch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "navy": "#1B365D",
    "teal": "#0D9488",
    "blue": "#2563EB",
    "sky": "#60A5FA",
    "amber": "#D97706",
    "crimson": "#DC2626",
    "plum": "#7C3AED",
    "emerald": "#15803D",
    "slate": "#64748B",
    "light_slate": "#CBD5E1",
}


def apply_journal_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "font.size": 9.8,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.6,
            "xtick.labelsize": 8.7,
            "ytick.labelsize": 8.7,
            "legend.fontsize": 8.0,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.linewidth": 0.95,
            "axes.edgecolor": "#334155",
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.8,
        }
    )


def clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.55, zorder=0)


def build_fig1_topology_and_hybrid_speed(solve_res: dict[str, Any]) -> Path:
    """Figure 1: 14-cohort edge identifiability census, 683 forensic collision strata,
    and Hybrid Hodge-Screened Articulation-Union MILP vs. Unscreened MILP wall-clock scaling.
    """
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(16.0, 5.6), gridspec_kw={"width_ratios": [1.24, 1.05, 1.13]}, layout="constrained"
    )

    cohort_order = [
        ("hERG_Ki", "hERG ($K_i$)"),
        ("BACE1_Ki", "BACE1 ($K_i$)"),
        ("Thrombin_Ki", "Thrombin ($K_i$)"),
        ("PIK3CA_Ki", "PIK3CA ($K_i$)"),
        ("DRD2_Ki", "DRD2 ($K_i$)"),
        ("EGFR_Ki", "EGFR ($K_i$)"),
        ("hERG_IC50", "hERG ($\\mathrm{IC}_{50}$)"),
        ("Thrombin_IC50", "Thrombin ($\\mathrm{IC}_{50}$)"),
        ("PIK3CA_IC50", "PIK3CA ($\\mathrm{IC}_{50}$)"),
        ("DRD2_IC50", "DRD2 ($\\mathrm{IC}_{50}$)"),
        ("BACE1_IC50", "BACE1 ($\\mathrm{IC}_{50}$)"),
        ("EGFR_IC50", "EGFR ($\\mathrm{IC}_{50}$)"),
        ("Electrolyte_LCE", "Electrolyte ($\\mathrm{LCE}$)"),
        ("Electrolyte_Cond", "Electrolyte ($\\log_{10}\\sigma$)"),
    ]
    per_c = solve_res["topological_and_identifiability_census"]["per_cohort"]
    y_pos = np.arange(len(cohort_order))

    br_pct = np.array([100.0 * per_c[k]["n_tree_star_bridge_edges"] / per_c[k]["n_edges"] for k, _ in cohort_order])
    dip_pct = np.array([100.0 * per_c[k]["n_isolated_dipole_edges"] / per_c[k]["n_edges"] for k, _ in cohort_order])
    wit_pct = np.array([100.0 * per_c[k]["n_multi_assay_block_edges"] / per_c[k]["n_edges"] for k, _ in cohort_order])

    clean_spines(ax_a)
    ax_a.barh(
        y_pos,
        br_pct,
        height=0.70,
        color=PALETTE["light_slate"],
        edgecolor="#475569",
        linewidth=0.5,
        label="Acyclic Bridge ($b_1 = 0$)",
        zorder=3,
    )
    ax_a.barh(
        y_pos,
        dip_pct,
        left=br_pct,
        height=0.70,
        color=PALETTE["amber"],
        edgecolor="#475569",
        linewidth=0.5,
        label="2-Assay Dipole ($\\mathbb{Z}_2$ Tie)",
        zorder=3,
    )
    ax_a.barh(
        y_pos,
        wit_pct,
        left=br_pct + dip_pct,
        height=0.70,
        color=PALETTE["teal"],
        edgecolor="#0F172A",
        linewidth=0.6,
        label="Witness Block ($|V_A| \\geq 3$)",
        zorder=4,
    )
    p12 = solve_res["topological_and_identifiability_census"]["pooled_12_chembl_edges"]
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([lbl for _, lbl in cohort_order], fontsize=8.6)
    ax_a.set_xlabel(
        f"Share of Bipartite Edges (%)  [ChEMBL 37 ({p12['total_edges']:,}): "
        f"{p12['tree_star_bridge_b1_zero_pct']:.1f}% $b_1=0$, "
        f"{p12['isolated_2assay_dipole_pct_of_all']:.1f}% Dipole, "
        f"{p12['multi_assay_va_ge3_pct_of_all']:.1f}% $|V_A|\\geq 3$]",
        fontsize=8.3,
    )
    ax_a.set_xlim(0, 102)
    ax_a.set_ylim(-0.65, 13.75)
    ax_a.set_title("(a) 14-Cohort Formal Identifiability Census", pad=26)
    ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        fontsize=7.1,
        handlelength=1.2,
        columnspacing=0.8,
    )

    # Panel (b): 683 Forensic Collision Identifiability Strata vs 171 Metadata-Leaking Subset
    f683 = solve_res["topological_and_identifiability_census"]["forensic_683_identifiability"]["counts_by_stratum"]
    f171 = solve_res["topological_and_identifiability_census"]["strict_lr2024_leaking_171_identifiability"][
        "counts_by_stratum"
    ]
    strata_keys = [
        ("witness_triangle_cross_doc_anchored", "Cross-Doc Witness\n($|V_A|\\geq 3$, Anchored)"),
        ("witness_triangle_closed_single_doc", "Single-Doc Clique\n($|V_A|\\geq 3$, Unanchored)"),
        ("z2_isolated_2assay_dipole_kge3", "2-Assay Dipole\n($K\\geq 3$, $\\mathbb{Z}_2$ Tie)"),
        ("z2_ha_articulation_bridge", "Cut-Bridge Pair\n($H_A$ Articulation)"),
        ("z2_isolated_2assay_dipole_k2", "Minimal 4-Cycle\n($K=2$, 4-Way Tie)"),
    ]
    y_b = np.arange(len(strata_keys))
    vals_683 = np.array([100.0 * f683[k] / 683.0 for k, _ in strata_keys])
    vals_171 = np.array([100.0 * f171[k] / 171.0 for k, _ in strata_keys])

    clean_spines(ax_b)
    h_b = 0.36
    bars1 = ax_b.barh(
        y_b + h_b / 2,
        vals_683,
        height=h_b,
        color=PALETTE["navy"],
        edgecolor="#0F172A",
        linewidth=0.6,
        label="All Forensic Collisions ($N = 683$)",
        zorder=3,
    )
    bars2 = ax_b.barh(
        y_b - h_b / 2,
        vals_171,
        height=h_b,
        color=PALETTE["crimson"],
        edgecolor="#0F172A",
        linewidth=0.6,
        label="Strict Metadata-Leaking ($N = 171$)",
        zorder=3,
    )
    for bar in bars1:
        w = bar.get_width()
        ax_b.text(w + 0.9, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=7.6, color="#0F172A")
    for bar in bars2:
        w = bar.get_width()
        ax_b.text(
            w + 0.9, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=7.6, color=PALETTE["crimson"]
        )

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([lbl for _, lbl in strata_keys], fontsize=8.4)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Share of Flagged Collision Pairs (%)")
    ax_b.set_xlim(0, 71)
    ax_b.set_title("(b) Collision Identifiability Partition")
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.96, fontsize=7.6)

    # Panel (c): Hybrid Hodge-Screened Articulation-Union MILP vs Unscreened MILP Wall-Clock Time
    bench = solve_res["farkas_iis_and_hybrid_speed_benchmark"]
    hyb_t = bench["hybrid_calibrated_per_cohort_s"]
    hyb_det = bench["hybrid_calibrated_per_cohort_detail"]
    und_t = bench["undecomposed_per_cohort"]

    clean_spines(ax_c)
    edges_arr = np.array([per_c[k]["n_edges"] for k, _ in cohort_order], dtype=float)
    hyb_arr = np.array([max(4e-4, hyb_t[k]) for k, _ in cohort_order], dtype=float)
    und_arr = np.array([und_t[k]["elapsed_s"] for k, _ in cohort_order], dtype=float)
    to_mask = np.array([not und_t[k]["proven_optimal"] for k, _ in cohort_order], dtype=bool)
    hyb_to_mask = np.array([not hyb_det[k]["all_proven_optimal"] for k, _ in cohort_order], dtype=bool)
    both_cap = to_mask & hyb_to_mask

    und_x = np.where(both_cap, 0.92 * edges_arr, edges_arr)
    hyb_x = np.where(both_cap, 1.08 * edges_arr, edges_arr)

    for i in range(len(cohort_order)):
        if not both_cap[i]:
            ax_c.plot(
                [edges_arr[i], edges_arr[i]],
                [hyb_arr[i], und_arr[i]],
                color="#94A3B8",
                linestyle=":",
                linewidth=1.0,
                zorder=2,
            )

    ax_c.scatter(
        und_x[~to_mask],
        und_arr[~to_mask],
        s=54,
        color=PALETTE["crimson"],
        edgecolor="#0F172A",
        linewidth=0.6,
        marker="s",
        label="Unscreened MILP (Exact)",
        zorder=4,
    )
    if np.any(to_mask):
        ax_c.scatter(
            und_x[to_mask],
            und_arr[to_mask],
            s=72,
            color=PALETTE["amber"],
            edgecolor="#0F172A",
            linewidth=0.8,
            marker="^",
            label="Unscreened MILP (2.0 s Cap)",
            zorder=5,
        )
    ax_c.scatter(
        hyb_x[~hyb_to_mask],
        hyb_arr[~hyb_to_mask],
        s=58,
        color=PALETTE["teal"],
        edgecolor="#0F172A",
        linewidth=0.6,
        marker="o",
        label="Hybrid Screened MILP (Exact)",
        zorder=5,
    )
    if np.any(hyb_to_mask):
        gap_pct = 100.0 * float(bench["hybrid_calibrated_max_mip_gap"])
        ax_c.scatter(
            hyb_x[hyb_to_mask],
            hyb_arr[hyb_to_mask],
            s=68,
            color=PALETTE["sky"],
            edgecolor="#0F172A",
            linewidth=0.8,
            marker="D",
            label=f"Hybrid Screened (2.0 s Cap, {gap_pct:.1f}% Gap)",
            zorder=5,
        )

    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlabel("Cohort Bipartite Edge Count $m$ (log scale)")
    ax_c.set_ylabel("Solver Wall-Clock Time (s, log scale)")
    ax_c.set_xlim(90, 26000)
    ax_c.set_ylim(2.5e-4, 24.0)
    ax_c.set_title("(c) Matched $\\tau_{\\mathrm{bench}}$ ($m_{\\mathrm{ref}}=30$) Speedup")
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.96, fontsize=7.2)

    ex_cnt = bench["exact_converged_cohorts_count"]
    ex_hyb = bench["exact_converged_hybrid_wall_clock_s"]
    ex_und = bench["exact_converged_undecomposed_wall_clock_s"]
    sp_ex = bench["exact_converged_speedup_x"]
    n_iis_bench = bench["farkas_iis_rational_verified_tau_bench_mref30"]
    n_iis_cal = bench["farkas_iis_rational_verified_tau_calibrated"]
    n_iis_fix = bench["farkas_iis_rational_verified_tau_fixed"]
    ax_c.text(
        0.97,
        0.04,
        f"{ex_cnt}/14 exact cohorts (0 $L_0$ gap):\n"
        f"{ex_hyb:.2f} s vs {ex_und:.1f} s ({sp_ex:.1f}$\\times$ speedup)\n"
        f"Blocks ($\\tau_{{\\mathrm{{bench}}}}/\\tau_{{\\mathrm{{cal}}}}/\\tau_{{\\mathrm{{fix}}}}$): "
        f"{n_iis_bench} / {n_iis_cal} / {n_iis_fix} (100% IIS)",
        transform=ax_c.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F0FDF4", "edgecolor": PALETTE["emerald"], "alpha": 0.96},
    )

    out_path = FIG_DIR / "fig1_topological_identifiability_and_iis_speed.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_fig2_calibration_and_convex_comparison(derive_res: dict[str, Any], kt_res: dict[str, Any]) -> Path:
    """Figure 2: Extreme-value Sidak noise calibration across heavy-tailed distributions,
    4-way convex vs. MILP L_0 fault-localization benchmark, and clean-anchor bias laws.
    """
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(16.0, 5.4), gridspec_kw={"width_ratios": [1.16, 1.20, 1.04]}, layout="constrained"
    )

    # Panel (a): Naive 2*sigma_rep vs Exact 1x Sidak vs Heavy-Tail sqrt(2) Sidak
    sweep = kt_res["KT1_extreme_value_noise_calibration"]["sweep_table"]
    m_vals = sorted({r["m_cyc_edges"] for r in sweep})

    clean_spines(ax_a)
    fam_styles = [
        ("gaussian", "Gaussian", PALETTE["blue"], "o", 0.55),
        ("laplace", "Laplace", PALETTE["amber"], "s", -0.55),
        ("student_t4", "Student-$t_4$", PALETTE["crimson"], "^", 0.0),
    ]
    for fam, lbl, col, mk, zero_dodge in fam_styles:
        rows_f = [next(r for r in sweep if r["noise_family"] == fam and r["m_cyc_edges"] == m) for m in m_vals]
        ax_a.plot(
            m_vals,
            [r["clean_block_fqr_naive_2p0_pct"] for r in rows_f],
            linestyle="--",
            marker=mk,
            markersize=5.2,
            linewidth=1.5,
            color=col,
            alpha=0.84,
            label=f"Fixed $2\\sigma_{{\\mathrm{{rep}}}}$ ({lbl})",
            zorder=3,
        )
        cal_vals = [
            (r["clean_block_fqr_calibrated_pct"] + zero_dodge)
            if r["clean_block_fqr_calibrated_pct"] == 0.0
            else r["clean_block_fqr_calibrated_pct"]
            for r in rows_f
        ]
        ax_a.plot(
            m_vals,
            cal_vals,
            linestyle="-",
            marker=mk,
            markersize=5.8,
            linewidth=2.1,
            color=col,
            label=f"$\\sqrt{{2}}$ \u0160id\u00e1k $\\tau_{{\\mathrm{{HT}}}}$ ({lbl})",
            zorder=5,
        )

    # Also plot 1x Gaussian Sidak on Student-t4 (shows heavy-tail breach > 5%) and Gaussian (<= 5%)
    rows_t4 = [next(r for r in sweep if r["noise_family"] == "student_t4" and r["m_cyc_edges"] == m) for m in m_vals]
    ax_a.plot(
        m_vals,
        [r["clean_block_fqr_gauss_sidak_1x_pct"] for r in rows_t4],
        linestyle=":",
        marker="v",
        markersize=5.5,
        linewidth=1.8,
        color=PALETTE["plum"],
        label="Exact $1\\times$ \u0160id\u00e1k ($t_4$: 7.3%)",
        zorder=4,
    )

    ax_a.axhline(5.0, color=PALETTE["emerald"], linestyle=":", linewidth=1.5, label="Nominal $\\alpha = 5\\%$ FWER", zorder=2)
    ax_a.set_xscale("log")
    ax_a.set_xticks(m_vals)
    ax_a.set_xticklabels([str(mv) for mv in m_vals])
    ax_a.minorticks_off()
    ax_a.set_xlabel("Cyclic Block Edge Count $m_{\\mathrm{cyc}}$ (log scale)")
    ax_a.set_ylabel("Clean-Block False Quarantine Rate (%)")
    ax_a.set_ylim(-3.5, 108.0)
    ax_a.set_title("(a) Primal-Domination \u0160id\u00e1k Calibration")
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.75, ncol=1)
    ax_a.text(
        0.97,
        0.13,
        "Power ($\\Delta = 3.2$): 100% (15/15)\n(0% curves dodged $\\pm 0.5\\%$)",
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.1,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "alpha": 0.95},
    )

    # Panel (b): 4-Way Head-to-Head Exact Fault Recovery Across Corruption Regimes
    kt2 = kt_res["KT2_convex_l1_lad_huber_l2_head_to_head"]
    regimes = [
        "Single-Edge\nWitness ($s=1$)",
        "40% Breakdown\nHetero ($s=2$)",
        "Two-Edge Real\nBlocks ($s=2$)",
        "Disjoint-Anchor\nTriangle (RMS)",
    ]
    milp_acc = [
        kt2["r1_single_edge_witness_blocks_200_trials"]["milp_l0"]["exact_subset_recovery_pct"],
        kt2["r2_heterogeneous_k5_s2_200_trials"]["milp_l0"]["exact_subset_recovery_pct"],
        kt2["r3_two_edge_real_witness_blocks_200_trials"]["milp_l0"]["exact_subset_recovery_pct"],
        kt2["r4_disjoint_anchor_witness_triangle_200_trials"]["milp_l0_exact_assay_recovery_pct"],
    ]
    l1_acc = [
        kt2["r1_single_edge_witness_blocks_200_trials"]["l1_lad_matched_milp_fpr"]["exact_subset_recovery_pct"],
        kt2["r2_heterogeneous_k5_s2_200_trials"]["l1_lad_matched_milp_fpr"]["exact_subset_recovery_pct"],
        kt2["r3_two_edge_real_witness_blocks_200_trials"]["l1_lad_matched_milp_fpr"]["exact_subset_recovery_pct"],
        kt2["r4_disjoint_anchor_witness_triangle_200_trials"]["l1_lad_midpoint_rms_top1_accuracy_pct"],
    ]
    hub_acc = [
        kt2["r1_single_edge_witness_blocks_200_trials"]["irls_huber_matched_milp_fpr"]["exact_subset_recovery_pct"],
        kt2["r2_heterogeneous_k5_s2_200_trials"]["irls_huber_matched_milp_fpr"]["exact_subset_recovery_pct"],
        kt2["r3_two_edge_real_witness_blocks_200_trials"]["irls_huber_matched_milp_fpr"]["exact_subset_recovery_pct"],
        kt2["r4_disjoint_anchor_witness_triangle_200_trials"]["irls_huber_rms_top1_accuracy_pct"],
    ]
    l2_acc = [
        kt2["r1_single_edge_witness_blocks_200_trials"]["l2_leo_matched_milp_fpr"]["exact_subset_recovery_pct"],
        kt2["r2_heterogeneous_k5_s2_200_trials"]["l2_leo_matched_milp_fpr"]["exact_subset_recovery_pct"],
        kt2["r3_two_edge_real_witness_blocks_200_trials"]["l2_leo_matched_milp_fpr"]["exact_subset_recovery_pct"],
        kt2["r4_disjoint_anchor_witness_triangle_200_trials"]["l2_rms_top1_accuracy_pct"],
    ]

    clean_spines(ax_b)
    x_b = np.arange(len(regimes))
    w_b = 0.19
    ax_b.bar(
        x_b - 1.5 * w_b,
        milp_acc,
        width=w_b,
        color=PALETTE["teal"],
        edgecolor="#0F172A",
        linewidth=0.6,
        label="Combinatorial MILP $L_0$",
        zorder=4,
    )
    ax_b.bar(
        x_b - 0.5 * w_b,
        l1_acc,
        width=w_b,
        color=PALETTE["blue"],
        edgecolor="#0F172A",
        linewidth=0.6,
        label="Convex $L_1$ LAD (Matched FPR / Mid)",
        zorder=3,
    )
    ax_b.bar(
        x_b + 0.5 * w_b,
        hub_acc,
        width=w_b,
        color=PALETTE["amber"],
        edgecolor="#0F172A",
        linewidth=0.6,
        label="Convex IRLS Huber (Matched FPR)",
        zorder=3,
    )
    ax_b.bar(
        x_b + 1.5 * w_b,
        l2_acc,
        width=w_b,
        color=PALETTE["crimson"],
        edgecolor="#0F172A",
        linewidth=0.6,
        label="Linear $L_2$ LEO / RMS (Matched FPR)",
        zorder=3,
    )
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(regimes, fontsize=8.2)
    ax_b.set_ylabel("Exact Fault-Set Recovery (%)")
    ax_b.set_ylim(0, 126)
    ax_b.set_title("(b) Combinatorial $L_0$ vs. Convex M-Estimators")
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.4)

    # Panel (c): Clean-Anchor Shift Bias Laws at K=5, s=2 Coherent Outliers (Unclipped Gaussian)
    r2_hom = kt2["r2_homogeneous_k5_s2_200_trials"]
    r2_bias = r2_hom["clean_shift_signed_bias"]
    r2_mae = r2_hom["clean_shift_mae"]

    methods_c = [
        "MILP $L_0$\n(Pruned)",
        "$L_1$ LAD\n(Order Stat.)",
        "IRLS Huber\n($2s\\delta / (K-s)$)",
        "$L_2$ Hodge\n($s\\Delta / K$)",
    ]
    emp_bias = [r2_bias["milp_l0"], r2_bias["l1_lad"], r2_bias["irls_huber"], r2_bias["l2_hodge"]]
    emp_mae = [r2_mae["milp_l0"], r2_mae["l1_lad"], r2_mae["irls_huber"], r2_mae["l2_hodge"]]
    theo_bias = [
        0.0,
        r2_hom["analytic_l1_order_stat_bias"],
        r2_hom["analytic_huber_linear_tail_bias"],
        r2_hom["analytic_l2_mean_bias"],
    ]

    clean_spines(ax_c)
    x_c = np.arange(len(methods_c))
    w_c = 0.34
    ax_c.bar(
        x_c - w_c / 2,
        emp_mae,
        width=w_c,
        color=PALETTE["navy"],
        edgecolor="#0F172A",
        linewidth=0.6,
        label="Empirical Clean-Shift MAE",
        zorder=3,
    )
    ax_c.bar(
        x_c + w_c / 2,
        emp_bias,
        width=w_c,
        color=PALETTE["amber"],
        edgecolor="#0F172A",
        linewidth=0.6,
        label="Empirical Signed Bias",
        zorder=3,
    )
    ax_c.scatter(
        x_c + w_c / 2,
        theo_bias,
        s=62,
        marker="D",
        color=PALETTE["crimson"],
        edgecolor="white",
        linewidth=0.8,
        label="Exact Analytic Bias Law",
        zorder=5,
    )
    ax_c.axhline(0.0, color="#334155", linewidth=0.8)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(methods_c, fontsize=8.2)
    ax_c.set_ylabel("Clean-Assay Offset Error (pChEMBL)")
    ax_c.set_ylim(-0.08, 1.38)
    ax_c.set_title("(c) Coherent-Outlier Bias ($K=5, s=2$)")
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.5)

    out_path = FIG_DIR / "fig2_extreme_value_calibration_and_convex_comparison.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_fig3_forensic_witness_resolutions(solve_res: dict[str, Any]) -> Path:
    """Figure 3: Unmodified ChEMBL 37 and Electrolyte witness-network resolutions:
    (a) PIK3CA 9-assay witness network where L_2 LEO misranks clean spoke CHEMBL5654100,
    (b) DRD2 D2S/D2L and hERG [3H]astemizole vs. patch-clamp witness triangles,
    (c) Multi-temperature LiTFSI electrolyte conductivity witness block.
    """
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(16.0, 5.4), gridspec_kw={"width_ratios": [1.26, 1.10, 1.04]}, layout="constrained"
    )
    cases = {c["case_label"]: c for c in solve_res["forensic_witness_case_studies"]}

    # Panel (a): Case 2 PIK3CA 9-Assay Witness Network
    c2 = cases["Case2_PIK3CA_9Assay_Witness_Hub_Isolation"]
    m2 = sorted(c2["per_assay_metrics"], key=lambda r: r["l2_leo_mean"], reverse=True)
    y_a = np.arange(len(m2))
    leo_vals = [r["l2_leo_mean"] for r in m2]
    hub_vals = [r["huber_rms"] for r in m2]
    is_quar = [r["milp_quarantined"] == 1 for r in m2]
    labels_a = [f"{r['assay_id']}*" if r["milp_quarantined"] == 1 else r["assay_id"] for r in m2]

    clean_spines(ax_a)
    h_a = 0.36
    bar_cols = [PALETTE["crimson"] if q else PALETTE["slate"] for q in is_quar]
    ax_a.barh(
        y_a - h_a / 2,
        leo_vals,
        height=h_a,
        color=bar_cols,
        edgecolor="#0F172A",
        linewidth=0.6,
        zorder=3,
    )
    ax_a.barh(
        y_a + h_a / 2,
        hub_vals,
        height=h_a,
        color=PALETTE["sky"],
        edgecolor="#0F172A",
        linewidth=0.5,
        zorder=3,
    )
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels(labels_a, fontsize=8.3)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Per-Assay Residual / Studentized Score")
    ax_a.set_xlim(0, 1.25)
    ax_a.set_title("(a) PIK3CA 9-Assay Hub vs. Spoke Leverage Inversion")
    ax_a.legend(
        handles=[
            Patch(facecolor=PALETTE["crimson"], edgecolor="#0F172A", label="$L_2$ LEO (MILP Rogue Hub*)"),
            Patch(facecolor=PALETTE["slate"], edgecolor="#0F172A", label="$L_2$ LEO (Retained Clean)"),
            Patch(facecolor=PALETTE["sky"], edgecolor="#0F172A", label="IRLS Huber RMS (pChEMBL)"),
        ],
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=7.2,
    )

    ax_a.annotate(
        "Clean spoke misranked #1\nby $L_2$ LEO (1.02)",
        xy=(1.0245, -0.18),
        xytext=(0.66, 1.05),
        arrowprops={"arrowstyle": "->", "color": "#334155", "lw": 1.1},
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFBEB", "edgecolor": PALETTE["amber"]},
    )
    rogue_idx = next(i for i, q in enumerate(is_quar) if q)
    ax_a.annotate(
        f"Unique MILP $L_0$ quarantine*\n($\\tau^*$: {c2['tau_star_before']:.2f} $\\rightarrow$ {c2['tau_star_after_assay_quarantine']:.2f})",
        xy=(leo_vals[rogue_idx], rogue_idx - 0.18),
        xytext=(0.66, rogue_idx + 1.55),
        arrowprops={"arrowstyle": "->", "color": PALETTE["crimson"], "lw": 1.2},
        fontsize=7.6,
        color=PALETTE["crimson"],
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FEF2F2", "edgecolor": PALETTE["crimson"]},
    )

    # Panel (b): DRD2 (D2S vs D2L) and hERG ([3H]astemizole vs Functional) Witness Triangles
    c3 = cases["Case3_DRD2_SpliceIsoform_D2S_vs_D2L_Witness_Triangle"]
    c5 = cases["Case5_hERG_Radioligand_Binding_vs_Functional_Witness_Triangle"]
    tri_rows = [
        ("DRD2 D2S*\n(3117737)", c3["per_assay_metrics"][0], True),
        ("DRD2 D2L\n(3117738)", c3["per_assay_metrics"][1], False),
        ("DRD2 D2L\n(3117739)", c3["per_assay_metrics"][2], False),
        ("hERG Bind*\n(1909190)", c5["per_assay_metrics"][0], True),
        ("hERG Func\n(766814)", c5["per_assay_metrics"][1], False),
        ("hERG Func\n(829152)", c5["per_assay_metrics"][2], False),
    ]
    clean_spines(ax_b)
    x_tri = np.arange(len(tri_rows))
    w_tri = 0.27
    ax_b.bar(
        x_tri - w_tri,
        [r[1]["l2_rms"] for r in tri_rows],
        width=w_tri,
        color=[PALETTE["crimson"] if r[2] else PALETTE["slate"] for r in tri_rows],
        edgecolor="#0F172A",
        linewidth=0.6,
        zorder=3,
    )
    ax_b.bar(
        x_tri,
        [r[1]["l1_lad_mean_abs"] for r in tri_rows],
        width=w_tri,
        color=PALETTE["blue"],
        edgecolor="#0F172A",
        linewidth=0.6,
        zorder=3,
    )
    ax_b.bar(
        x_tri + w_tri,
        [r[1]["huber_rms"] for r in tri_rows],
        width=w_tri,
        color=PALETTE["amber"],
        edgecolor="#0F172A",
        linewidth=0.6,
        zorder=3,
    )
    ax_b.axvline(2.5, color="#475569", linestyle="--", linewidth=1.0)
    ax_b.set_xticks(x_tri)
    ax_b.set_xticklabels([r[0] for r in tri_rows], fontsize=7.9)
    ax_b.set_ylabel("Per-Assay Residual Magnitude (pChEMBL)")
    ax_b.set_ylim(0, 0.66)
    ax_b.set_title("(b) Isoform & Assay-Format Witness Triangles")
    ax_b.legend(
        handles=[
            Patch(facecolor=PALETTE["crimson"], edgecolor="#0F172A", label="$L_2$ RMS (MILP Quarantine*)"),
            Patch(facecolor=PALETTE["slate"], edgecolor="#0F172A", label="$L_2$ RMS (Retained Clean)"),
            Patch(facecolor=PALETTE["blue"], edgecolor="#0F172A", label="$L_1$ LAD Mean $|r|$"),
            Patch(facecolor=PALETTE["amber"], edgecolor="#0F172A", label="IRLS Huber RMS"),
        ],
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=6.9,
    )
    ax_b.text(
        0.97,
        0.95,
        f"hERG $\\tau^*$: {c5['tau_star_before']:.2f} $\\rightarrow$ {c5['tau_star_after_assay_quarantine']:.2f}\n"
        f"DRD2 $\\tau^*$: {c3['tau_star_before']:.2f} $\\rightarrow$ {c3['tau_star_after_assay_quarantine']:.2f}",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8"},
    )

    # Panel (c): Electrolyte_Cond Multi-Temperature Witness Block
    c8 = cases["Case8_Electrolyte_Cond_MultiTemp_Witness_Block"]
    elec_lbls = ["LiTFSI 0.2M*\n(25 C)", "LiTFSI 1.0M\n(20 C)", "LiTFSI 1.0M\n(25 C)", "LiTFSI 1.0M\n(30 C)"]
    m8 = c8["per_assay_metrics"]
    clean_spines(ax_c)
    x_e = np.arange(len(m8))
    w_e = 0.28
    ax_c.bar(
        x_e - w_e / 2,
        [r["l2_leo_mean"] for r in m8],
        width=w_e,
        color=[PALETTE["crimson"] if r["milp_quarantined"] == 1 else PALETTE["teal"] for r in m8],
        edgecolor="#0F172A",
        linewidth=0.6,
        zorder=4,
    )
    ax_c.bar(
        x_e + w_e / 2,
        [r["l1_lad_mean_abs"] for r in m8],
        width=w_e,
        color=PALETTE["navy"],
        edgecolor="#0F172A",
        linewidth=0.6,
        zorder=3,
    )
    ax_c.set_xticks(x_e)
    ax_c.set_xticklabels(elec_lbls, fontsize=8.2)
    ax_c.set_ylabel("Conductivity Residual ($\\log_{10}\\,\\mathrm{mS\\,cm^{-1}}$)")
    ax_c.set_ylim(0, 0.88)
    ax_c.set_title("(c) Electrolyte Multi-Temperature Witness")
    ax_c.legend(
        handles=[
            Patch(facecolor=PALETTE["crimson"], edgecolor="#0F172A", label="$L_2$ LEO (Quarantined 0.2 M*)"),
            Patch(facecolor=PALETTE["teal"], edgecolor="#0F172A", label="$L_2$ LEO (Retained 1.0 M)"),
            Patch(facecolor=PALETTE["navy"], edgecolor="#0F172A", label="$L_1$ LAD Mean $|r|$"),
        ],
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=7.1,
    )
    ax_c.text(
        0.96,
        0.66,
        f"Unique MILP $L_0$ quarantine:\n0.2 M concentration branch*\n"
        f"$\\tau^*$: {c8['tau_star_before']:.3f} $\\rightarrow$ {c8['tau_star_after_assay_quarantine']:.3f}\n"
        f"(below $\\tau = {c8['tau_threshold']:.2f}$)",
        transform=ax_c.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F0FDF4", "edgecolor": PALETTE["emerald"]},
    )

    out_path = FIG_DIR / "fig3_forensic_witness_network_resolutions.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_fig4_qsar_rescue_and_breakdown_map(kt_res: dict[str, Any]) -> Path:
    """Figure 4: Downstream witness-network harmonization & zero-leakage GroupKFold QSAR
    rescue (including Single-Assay baseline), Byzantine majority phase transition, and Hill-slope boundary.
    """
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(16.0, 5.4), gridspec_kw={"width_ratios": [1.28, 1.04, 1.10]}, layout="constrained"
    )

    kt3 = kt_res["KT3_witness_harmonization_and_qsar_rescue"]
    a3a = kt3["arm3a_witness_network_potency_harmonization"]
    q_sr = kt3["arm3b_multi_assay_qsar_group_kfold"]["scaffold_ridge"]["rmse_by_mode"]
    q_sh = kt3["arm3b_multi_assay_qsar_group_kfold"]["scaffold_hist_gbdt"]["rmse_by_mode"]
    q_br = kt3["arm3b_multi_assay_qsar_group_kfold"]["butina_ridge"]["rmse_by_mode"]
    y_scr = kt3["y_scramble_100perm_scaffold_ridge"]

    clean_spines(ax_a)
    eval_groups = [
        "LOMO Witness\nPotency MAE",
        "Scaffold\nRidge RMSE",
        "Scaffold\nGBDT RMSE",
        "Butina\nRidge RMSE",
    ]
    w_a = 0.155
    # Group 0 (LOMO Witness Potency MAE: 4 cross-assay harmonization methods)
    ax_a.bar(0.0 - 1.5 * w_a, a3a["pooled_held_out_mae_raw"], width=w_a, color=PALETTE["crimson"], edgecolor="#0F172A", lw=0.6, zorder=3)
    ax_a.bar(0.0 - 0.5 * w_a, a3a["pooled_held_out_mae_blind_pcut"], width=w_a, color=PALETTE["amber"], edgecolor="#0F172A", lw=0.6, zorder=3)
    ax_a.bar(0.0 + 0.5 * w_a, a3a["pooled_held_out_mae_l2_leo_topk"], width=w_a, color=PALETTE["blue"], edgecolor="#0F172A", lw=0.6, zorder=3)
    ax_a.bar(0.0 + 1.5 * w_a, a3a["pooled_held_out_mae_milp_l0"], width=w_a, color=PALETTE["teal"], edgecolor="#0F172A", lw=0.7, zorder=4)

    # Groups 1..3 (Zero-Leakage GroupKFold QSAR: all 5 methods including Single-Assay!)
    qsar_dicts = [q_sr, q_sh, q_br]
    x_q = np.array([1.0, 2.0, 3.0])
    ax_a.bar(x_q - 2.0 * w_a, [d["raw_pooled"] for d in qsar_dicts], width=w_a, color=PALETTE["crimson"], edgecolor="#0F172A", lw=0.6, label="Raw Pooled", zorder=3)
    ax_a.bar(x_q - 1.0 * w_a, [d["blind_pcut"] for d in qsar_dicts], width=w_a, color=PALETTE["amber"], edgecolor="#0F172A", lw=0.6, label="Blind $P_{\\mathrm{cut}}^{(W)}$", zorder=3)
    ax_a.bar(x_q, [d["l2_leo_topk_pcut_w"] for d in qsar_dicts], width=w_a, color=PALETTE["blue"], edgecolor="#0F172A", lw=0.6, label="$L_2$-LEO Top-$k + P_{\\mathrm{cut}}^{(W)}$", zorder=3)
    ax_a.bar(x_q + 1.0 * w_a, [d["single_assay"] for d in qsar_dicts], width=w_a, color=PALETTE["slate"], edgecolor="#0F172A", lw=0.6, label="Single-Assay Only", zorder=3)
    ax_a.bar(x_q + 2.0 * w_a, [d["milp_l0_pcut_w"] for d in qsar_dicts], width=w_a, color=PALETTE["teal"], edgecolor="#0F172A", lw=0.7, label="MILP $L_0 + P_{\\mathrm{cut}}^{(W)}$", zorder=4)

    ax_a.hlines(
        y_scr["null_mean_rmse"],
        1.0 - 0.38,
        1.0 + 0.38,
        colors=PALETTE["plum"],
        linestyles="--",
        linewidth=1.6,
        label=f"100-Perm Y-Scramble ({y_scr['null_mean_rmse']:.2f})",
        zorder=5,
    )
    ax_a.set_xticks(np.arange(len(eval_groups)))
    ax_a.set_xticklabels(eval_groups, fontsize=8.3)
    ax_a.set_ylabel("Out-of-Fold Error (pChEMBL)")
    ax_a.set_ylim(0, 1.66)
    ax_a.set_title("(a) Zero-Leakage Harmonization & QSAR Rescue")
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.95, ncol=2)

    # Panel (b): Byzantine Rogue-Assay Majority Phase Transition & WT Anchor Rescue
    kt4 = kt_res["KT4_adversarial_breakdown_map"]
    byz = kt4["subtest_4b_byzantine_majority_phase_transition"]
    f_arr = [100.0 * r["rogue_fraction_f_a"] for r in byz]

    clean_spines(ax_b)
    ax_b.axvline(50.0, color="#475569", linestyle="--", linewidth=1.2, zorder=2)
    ax_b.axvspan(50.0, 76.0, color="#FEE2E2", alpha=0.45, zorder=1)
    ax_b.plot(
        f_arr,
        [r["unpinned_exact_rogue_recovery_pct"] for r in byz],
        marker="o",
        linewidth=2.2,
        color=PALETTE["teal"],
        label="Unpinned MILP $L_0$ Exact Recovery",
        zorder=4,
    )
    ax_b.plot(
        f_arr,
        [r["unpinned_byzantine_wt_inversion_pct"] for r in byz],
        marker="s",
        linestyle="--",
        linewidth=1.9,
        color=PALETTE["crimson"],
        label="Unpinned Wild-Type Inversion",
        zorder=3,
    )
    ax_b.plot(
        f_arr,
        [r["wt_literature_anchored_recovery_pct"] for r in byz],
        marker="^",
        linestyle="-.",
        linewidth=2.0,
        color=PALETTE["navy"],
        label="1-WT-Anchored MILP $L_0$",
        zorder=5,
    )
    ax_b.text(51.5, 52.0, "Byzantine Majority\nZone ($f_A \\geq 50\\%$)", fontsize=7.7, color=PALETTE["crimson"])
    ax_b.set_xlabel("Corrupted Mutant/Off-Target Assay Share $f_A$ (%)")
    ax_b.set_ylabel("Trial Outcome Rate (%)")
    ax_b.set_xlim(10, 75)
    ax_b.set_ylim(-4, 109)
    ax_b.set_title("(b) Byzantine Majority Boundary & 1-WT Pin")
    ax_b.legend(loc="center left", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.3)

    # Panel (c): Hill-Slope Dynamic-Range Compression Sweep
    hill = kt4["subtest_4c_hill_slope_compression_sweep"]
    gam_arr = [r["gamma_slope"] for r in hill]
    quar_arr = [r["rogue_assay_unique_quarantine_pct"] for r in hill]
    mae_arr = [r["survivor_pcut_span_mae"] if r["accepted_survivor_pct"] > 0 else np.nan for r in hill]

    clean_spines(ax_c)
    ax_c.axvspan(0.85, 1.15, color="#DCFCE7", alpha=0.55, zorder=1, label="Safe Shift Zone ($|1-\\gamma|\\leq 0.15$)")
    ax_c.plot(
        gam_arr,
        quar_arr,
        marker="o",
        linewidth=2.1,
        color=PALETTE["teal"],
        label="Unique MILP Quarantine (%)",
        zorder=4,
    )
    ax_c.set_xlabel("Multiplicative Hill-Slope Factor $\\gamma$")
    ax_c.set_ylabel("Unique MILP $L_0$ Quarantine Rate (%)", color=PALETTE["teal"])
    ax_c.tick_params(axis="y", labelcolor=PALETTE["teal"])
    ax_c.set_ylim(-4, 108)

    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.plot(
        gam_arr,
        mae_arr,
        marker="s",
        linestyle="--",
        linewidth=1.9,
        color=PALETTE["amber"],
        label="Accepted $P_{\\mathrm{cut}}$ Span MAE",
        zorder=4,
    )
    ax_c2.set_ylabel("Survivor $P_{\\mathrm{cut}}$ Span MAE (pChEMBL)", color=PALETTE["amber"])
    ax_c2.tick_params(axis="y", labelcolor=PALETTE["amber"])
    ax_c2.set_ylim(0, 1.05)
    ax_c.set_title("(c) Multiplicative Hill-Slope Distortion ($\\gamma \\neq 1$)")

    lines1, labels1 = ax_c.get_legend_handles_labels()
    lines2, labels2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper center",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=7.1,
    )

    out_path = FIG_DIR / "fig4_downstream_qsar_rescue_and_breakdown_map.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    apply_journal_style()
    derive_res = json.loads((HERE / "01_derive.json").read_text(encoding="utf-8"))
    solve_res = json.loads((HERE / "02_solve.json").read_text(encoding="utf-8"))
    kt_res = json.loads((HERE / "03_kill_tests.json").read_text(encoding="utf-8"))

    with stage_timeout(90, label="fig1_topology_and_speed"):
        p1 = build_fig1_topology_and_hybrid_speed(solve_res)
    with stage_timeout(90, label="fig2_calibration_and_convex"):
        p2 = build_fig2_calibration_and_convex_comparison(derive_res, kt_res)
    with stage_timeout(90, label="fig3_forensic_witness_resolutions"):
        p3 = build_fig3_forensic_witness_resolutions(solve_res)
    with stage_timeout(90, label="fig4_qsar_and_breakdown"):
        p4 = build_fig4_qsar_rescue_and_breakdown_map(kt_res)

    for p in (p1, p2, p3, p4):
        if not p.exists() or p.stat().st_size < 10_000:
            raise AssertionError(f"Figure missing or unexpectedly small: {p}")

    print(
        f"[04_figures] PASS | Generated 4 300-DPI figures: "
        f"{p1.name}, {p2.name}, {p3.name}, {p4.name}"
    )


if __name__ == "__main__":
    main()
