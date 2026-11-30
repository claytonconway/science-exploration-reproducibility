#!/usr/bin/env python3
"""Stage 4 (04_figures.py): Generate Four Publication-Grade 300-DPI Figures for
Bipartite Graph Hodge Star-Forest Sparsity, Curl-Gated Multi-Assay Harmonization,
Forensic Ontology/Patent Collision Auditing, and QSAR Generalization Rescue.

All titles, axis labels, legends, and annotations use journal-clean scientific
nomenclature (10--12 pt typography, clear (a), (b), (c) panel labels, zero
internal lab or kill-test codes, zero text overlaps, and zero hardcoded paths).
"""

from __future__ import annotations

import csv
import io
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / "src" / "runtime_guard.py").is_file()), Path(__file__).resolve().parent)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime_guard import bounded_get, enforce_thread_caps, stage_timeout  # noqa: E402

enforce_thread_caps(max_threads=2)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdCoordGen  # noqa: E402
from rdkit.Chem.Draw import rdMolDraw2D  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402

RDLogger.DisableLog("rdApp.*")
_LFC = rdMolStandardize.LargestFragmentChooser()
_UNCH = rdMolStandardize.Uncharger()


def _std_smi(raw_smi: str) -> str:
    mol = Chem.MolFromSmiles(raw_smi)
    if mol is None:
        return ""
    mol = _UNCH.uncharge(_LFC.choose(mol))
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

_HTTP_HELPER = bounded_get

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
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.6,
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


def render_mol_png(smi: str, width: int = 540, height: int = 280) -> np.ndarray:
    mol = Chem.MolFromSmiles(smi)
    rdCoordGen.AddCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.1
    opts.padding = 0.08
    opts.addStereoAnnotation = True
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return mpimg.imread(io.BytesIO(drawer.GetDrawingText()), format="png")


def build_fig1_star_forest_topology(derive_res: dict[str, Any], solve_res: dict[str, Any]) -> Path:
    """Figure 1: Star-forest topology census, cross-scaffold MMP expansion bound, and K-anchor variance law."""
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(15.6, 5.6), gridspec_kw={"width_ratios": [1.22, 1.18, 1.02]}, layout="constrained"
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
    cohs = solve_res["cohorts"]
    y_pos = np.arange(len(cohort_order))

    disconn = np.array([cohs[k]["cross_assay_mol_pair_topology"]["disconnected_pct"] for k, _ in cohort_order])
    tree_b0 = np.array([cohs[k]["cross_assay_mol_pair_topology"]["tree_bridge_b1_zero_pct"] for k, _ in cohort_order])
    cyc_b1 = np.array([cohs[k]["cross_assay_mol_pair_topology"]["assay_biconnected_total_pct"] for k, _ in cohort_order])

    ax_a.barh(y_pos, disconn, height=0.68, color=PALETTE["light_slate"], edgecolor="#475569", linewidth=0.5, label="Disconnected ($b_1=0$)", zorder=3)
    ax_a.barh(y_pos, tree_b0, left=disconn, height=0.68, color=PALETTE["amber"], edgecolor="#475569", linewidth=0.5, label="Tree Bridge ($K=1, b_1=0$)", zorder=3)
    ax_a.barh(y_pos, cyc_b1, left=disconn + tree_b0, height=0.68, color=PALETTE["teal"], edgecolor="#0F172A", linewidth=0.6, label="Cyclic Block ($b_1 \\geq 1$)", zorder=4)

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([lbl for _, lbl in cohort_order], fontsize=9.0)
    ax_a.set_xlabel("Share of Cross-Assay Molecular Pairs (%)")
    ax_a.set_xlim(0, 103)
    ax_a.set_ylim(-0.65, 17.2)
    ax_a.set_title("(a) Bipartite Star-Forest Sparsity Census")
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.96, fontsize=7.8)
    p12 = solve_res["pooled_12_chembl_summary"]
    ax_a.text(
        0.98,
        0.98,
        f"Pooled ChEMBL:\nCyclic = {p12['assay_biconnected_pair_pct']:.2f}%\n"
        f"$K=1$: {p12['total_single_anchor_b1_zero_bridges']:,}\n"
        f"$K\\geq 2$: {p12['total_multi_anchor_cyclic_assay_pairs']:,}",
        transform=ax_a.transAxes,
        va="top",
        ha="right",
        fontsize=7.8,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": PALETTE["navy"], "alpha": 0.96},
        zorder=5,
    )
    clean_spines(ax_a)

    # Panel (b): Cross-Scaffold MMP Expansion Ratio vs 2.0x Target
    unfilt_gain = np.array([cohs[k]["mmp_recovery"]["cross_scaffold_unfiltered_cycle_gain_ratio"] for k, _ in cohort_order])
    curl_gain = np.array([cohs[k]["mmp_recovery"]["cross_scaffold_curl_verified_gain_ratio"] for k, _ in cohort_order])

    h = 0.34
    ax_b.barh(y_pos + h / 2, unfilt_gain, height=h, color=PALETTE["sky"], edgecolor="#1E293B", linewidth=0.55, label="Unfiltered Cyclic MMPs", zorder=3)
    ax_b.barh(y_pos - h / 2, curl_gain, height=h, color=PALETTE["navy"], edgecolor="#0F172A", linewidth=0.55, label="Curl-Verified Cyclic MMPs", zorder=4)
    ax_b.axvline(1.0, color="#334155", linestyle=":", linewidth=1.0, zorder=2)
    ax_b.axvline(2.0, color=PALETTE["crimson"], linestyle="--", linewidth=1.35, label="2.0x Expansion Threshold", zorder=2)

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(["" for _ in cohort_order])
    ax_b.set_xlabel("Cross-Scaffold MMP Expansion Ratio (vs. Intra-Assay)")
    ax_b.set_xlim(0.95, 2.15)
    ax_b.set_ylim(-0.65, 17.2)
    ax_b.set_title("(b) Cross-Scaffold MMP Expansion Wall")
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.96, fontsize=8.0)
    ax_b.text(
        1.42,
        8.2,
        f"Pooled ChEMBL:\n{p12['curl_verified_cross_scaffold_gain_ratio']:.3f}x (+{100*(p12['curl_verified_cross_scaffold_gain_ratio']-1):.1f}%)\n"
        f"(+{p12['curl_verified_cross_scaffold_mmps_added']:,} / {p12['intra_assay_cross_scaffold_mmps']:,})\nBroad 2x Expansion\nFalsified",
        fontsize=8.3,
        fontweight="bold",
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.26", "fc": "#FEF2F2", "ec": PALETTE["crimson"], "alpha": 0.96},
        zorder=5,
    )
    clean_spines(ax_b)

    # Panel (c): Theorem 2 Exact K-Anchor Variance Law
    k_vals = np.arange(1, 13, dtype=float)
    var_mult = 2.0 + 2.0 / k_vals
    h_cyc = (k_vals - 1.0) / (2.0 * k_vals)

    ax_c.plot(
        k_vals,
        var_mult,
        marker="o",
        markersize=6.2,
        linewidth=2.1,
        color=PALETTE["navy"],
        label=r"Exact $\mathrm{Var}(\hat{\theta}_v - \hat{\theta}_u) / \sigma_{\mathrm{rep}}^2 = 2 + 2/K$",
        zorder=4,
    )
    thm2 = derive_res["theorem_2_k_anchor_variance_chi2_and_hat_leverage"]
    ax_c.scatter(
        [5.0],
        [thm2["monte_carlo_K5_emp_var_multiplier"]],
        marker="*",
        s=150,
        color=PALETTE["amber"],
        edgecolors="#0F172A",
        linewidths=0.8,
        label=f"100k Monte Carlo ($K=5$: {thm2['monte_carlo_K5_emp_var_multiplier']:.3f})",
        zorder=6,
    )
    ax_c.axhline(2.0, color=PALETTE["teal"], linestyle="--", linewidth=1.2, label=r"Intra-Assay Floor ($2\sigma_{\mathrm{rep}}^2$)", zorder=2)

    ax_c.annotate(
        "$K=1$ Bridge ($b_1=0$):\n$4.0\\,\\sigma_{\\mathrm{rep}}^2$ ($h_{ee}^{\\mathrm{cycle}}=0$)",
        xy=(1.0, 4.0),
        xytext=(2.1, 3.28),
        fontsize=8.0,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": PALETTE["crimson"], "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": PALETTE["crimson"], "lw": 1.0},
        zorder=5,
    )
    ax_c.plot(k_vals, 2.0 + 2.0 * h_cyc, linestyle=":", linewidth=1.3, color=PALETTE["plum"], label=r"$2 + 2 h_{ee}^{\mathrm{cycle}}$ (Cycle Leverage)")

    ax_c.set_xlabel("Shared Anchor Compounds $K$ Between Assays")
    ax_c.set_ylabel(r"Normalized Error Variance ($\sigma_{\mathrm{rep}}^2$ units)")
    ax_c.set_xticks([1, 2, 3, 5, 8, 12])
    ax_c.set_ylim(1.75, 4.95)
    ax_c.set_title("(c) Exact $K$-Anchor Variance & Leverage Law")
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.96, fontsize=7.6)
    clean_spines(ax_c)

    out_path = FIG_DIR / "fig1_star_forest_topology.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_fig2_lpo_harmonization(solve_res: dict[str, Any], kt_res: dict[str, Any]) -> Path:
    """Figure 2: Out-of-sample LPO false-cliff harmonization, Landrum-Riniker comparison, and tau/Huber robustness."""
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(15.6, 5.4), gridspec_kw={"width_ratios": [1.22, 1.08, 1.12]}, layout="constrained"
    )

    cohs = solve_res["cohorts"]
    p12 = solve_res["pooled_12_chembl_summary"]

    # Panel (a): LPO False-Cliff Suppression across well-powered cyclic cohorts (fc >= 25) + Pooled 12-ChEMBL
    maj_cohs = [
        ("Electrolyte_Cond", "Electrolyte\n($\\log_{10}\\sigma$)"),
        ("DRD2_Ki", "DRD2\n($K_i$)"),
        ("BACE1_IC50", "BACE1\n($\\mathrm{IC}_{50}$)"),
        ("PIK3CA_IC50", "PIK3CA\n($\\mathrm{IC}_{50}$)"),
        ("EGFR_IC50", "EGFR\n($\\mathrm{IC}_{50}$)"),
        ("Thrombin_Ki", "Thrombin\n($K_i$)"),
    ]
    labels_a = [lbl for _, lbl in maj_cohs] + ["Pooled\nChEMBL (12)"]
    unfilt_s = [cohs[k]["false_cliff_lpo_test"]["unfiltered_all_cyclic"]["false_cliff_strip_pct"] for k, _ in maj_cohs] + [
        p12["lpo_unfiltered_p_cut"]["false_cliff_strip_pct"]
    ]
    curl_s = [cohs[k]["false_cliff_lpo_test"]["curl_gated_low_curl"]["false_cliff_strip_pct"] for k, _ in maj_cohs] + [
        p12["lpo_curl_gated_p_cut"]["false_cliff_strip_pct"]
    ]
    w_s = [cohs[k]["false_cliff_lpo_test"]["heteroscedastic_curl_gated_w"]["false_cliff_strip_pct"] for k, _ in maj_cohs] + [
        p12["lpo_heteroscedastic_curl_gated_p_cut_w"]["false_cliff_strip_pct"]
    ]

    x_a = np.arange(len(labels_a))
    w_bar = 0.25
    ax_a.bar(x_a - w_bar, unfilt_s, width=w_bar, color=PALETTE["amber"], edgecolor="#1E293B", linewidth=0.7, label="Blind Unfiltered $P_{\\mathrm{cut}}$", zorder=3)
    ax_a.bar(x_a, curl_s, width=w_bar, color=PALETTE["blue"], edgecolor="#1E293B", linewidth=0.7, label="Curl-Gated $P_{\\mathrm{cut}}$", zorder=3)
    ax_a.bar(x_a + w_bar, w_s, width=w_bar, color=PALETTE["teal"], edgecolor="#0F172A", linewidth=0.7, label="Heteroscedastic $P_{\\mathrm{cut}}^{(W)}$", zorder=4)
    ax_a.axhline(90.0, color=PALETTE["crimson"], linestyle="--", linewidth=1.25, label="90% Suppression Criterion", zorder=2)

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(labels_a, fontsize=8.6)
    ax_a.set_ylabel("Inter-Assay False-Cliff Suppression (%)")
    ax_a.set_ylim(0, 128)
    ax_a.set_title("(a) Zero-Leakage Leave-Pair-Out Harmonization")
    ax_a.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.96, fontsize=7.4)
    ax_a.text(
        len(labels_a) - 1,
        max(curl_s[-1], w_s[-1]) + 2.2,
        f"{curl_s[-1]:.1f}%",
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    clean_spines(ax_a)

    # Panel (b): Head-to-Head vs Landrum & Riniker (2024) Strict Metadata Curation
    kt2 = kt_res["kt2_head_to_head_vs_landrum_riniker_2024"]
    st = kt2["strategies"]
    strat_keys = [
        ("S0_raw_cross_assay_pool", "Uncalibrated\nPool"),
        ("S1_lr2024_strict_metadata_raw", "Strict Metadata\nLock (Raw)"),
        ("S2_lr2024_strict_metadata_plus_p_cut", "Strict Metadata\n+ Blind $P_{\\mathrm{cut}}$"),
        ("S3_metadata_free_p_cycle_gated_p_cut_w", "Metadata-Free\n$P_{\\mathrm{cycle}}$ + $P_{\\mathrm{cut}}^{(W)}$"),
    ]
    maes = [st[k]["mae"] for k, _ in strat_keys]
    fc_rates = [st[k]["false_cliff_rate_on_noncliffs_pct"] for k, _ in strat_keys]
    x_b = np.arange(len(strat_keys))

    bars_b = ax_b.bar(
        x_b,
        maes,
        width=0.52,
        color=[PALETTE["slate"], PALETTE["amber"], PALETTE["sky"], PALETTE["teal"]],
        edgecolor="#1E293B",
        linewidth=0.85,
        zorder=3,
    )
    for b_rect, m_val, fcr in zip(bars_b, maes, fc_rates):
        ax_b.text(
            b_rect.get_x() + b_rect.get_width() / 2.0,
            m_val + 0.022,
            f"MAE {m_val:.2f}\n({fcr:.1f}% FC)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#0F172A",
        )
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([lbl for _, lbl in strat_keys], fontsize=8.8)
    ax_b.set_ylabel("Cross-Assay Prediction MAE ($\\mathrm{pChEMBL}$)")
    ax_b.set_ylim(0, max(maes) * 1.40)
    ax_b.set_title("(b) Comparison vs. Strict Ontology Metadata")
    ax_b.text(
        0.97,
        0.96,
        f"{kt2['high_curl_fdr001_collisions_leaking_through_strict_lr2024_metadata']} high-curl collisions leak\n"
        f"through strict BAO+Type+Variant;\n{kt2['legitimate_cross_bao_curl_consistent_assay_pairs_rescued']} clean cross-BAO pairs rescued",
        transform=ax_b.transAxes,
        va="top",
        ha="right",
        fontsize=8.1,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": PALETTE["teal"], "alpha": 0.95},
    )
    clean_spines(ax_b)

    # Panel (c): Curl Threshold Sweep & IRLS Huber Laplace Typo Robustness
    kt1 = kt_res["kt1_fdr_and_heavy_tail_huber"]
    tsw = kt1["tau_sensitivity_sweep"]
    taus = [r["tau_threshold"] for r in tsw]
    strips = [r["false_cliff_strip_pct"] for r in tsw]
    rets = [r["retained_pct"] for r in tsw]

    ax_c.plot(taus, strips, marker="o", linewidth=2.1, color=PALETTE["teal"], label="False-Cliff Suppression (%)", zorder=4)
    ax_c.plot(taus, rets, marker="s", linewidth=1.9, linestyle="--", color=PALETTE["navy"], label="Retained Cyclic Pairs (%)", zorder=3)
    ax_c.axhline(90.0, color=PALETTE["crimson"], linestyle=":", linewidth=1.15, zorder=2)
    ax_c.axvline(3.0, color="#475569", linestyle="-.", linewidth=1.0, label="Dimensionless Gate ($\\tau = 3.0$)", zorder=2)

    ubm = kt1["unit_shift_vs_typo_benchmark"]
    ax_c.text(
        0.03,
        0.54,
        f"3.0-log unit shift: {ubm['pure_3log_unit_shift_repair_pct']:.0f}% repaired\n"
        f"Laplace typo AUC: {ubm['laplace_typo_anchor_roc_auc_irls_huber']:.3f}\n"
        f"Huber bias: -{ubm['huber_bias_reduction_pct']:.1f}% (1-typo),\n"
        f"  -{ubm['two_typo_huber_bias_reduction_pct']:.1f}% (2-typo)",
        transform=ax_c.transAxes,
        va="center",
        ha="left",
        fontsize=7.6,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": PALETTE["navy"], "alpha": 0.95},
        zorder=5,
    )
    ax_c.set_xlabel(r"Normalized Curl Gate Threshold $\tau$ ($\sigma_{\mathrm{quad}}$ units)")
    ax_c.set_ylabel("Percentage (%)")
    ax_c.set_ylim(0, 128)
    ax_c.set_title("(c) Gate Sensitivity & Heavy-Tail Robustness")
    ax_c.legend(loc="upper left", ncol=1, frameon=True, facecolor="white", framealpha=0.96, fontsize=7.4)
    clean_spines(ax_c)

    out_path = FIG_DIR / "fig2_lpo_false_cliff_harmonization.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_fig3_forensic_collisions(catalog_res: dict[str, Any]) -> Path:
    """Figure 3: Forensic taxonomy of ChEMBL collisions, real potency inversion scatter, and 2D stereoisomer swap."""
    fig = plt.figure(figsize=(15.6, 5.8), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.25, 1.02], height_ratios=[1.0, 1.0])
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[:, 1])
    ax_s1 = fig.add_subplot(gs[0, 2])
    ax_s2 = fig.add_subplot(gs[1, 2])

    # Panel (a): Forensic Class Breakdown & Strict Metadata Leak Share
    entries = catalog_res["entries"]
    classes_spec = [
        ("orthogonal_biological_or_format_counterscreen", "Orthogonal Format /\nMutant Counterscreens"),
        ("unannotated_bao_ontology_collision", "Unannotated BAO\nOntology Collisions"),
        ("unflagged_verbatim_duplicate_assay_pair", "Unflagged Verbatim /\nPartial Duplicates"),
        ("unannotated_mutant_or_offtarget_patent_collision", "Patent Panel / Target /\nStereocenter Collisions"),
    ]
    y_pos = np.arange(len(classes_spec))
    caught_meta = []
    leaked_meta = []
    for ckey, _ in classes_spec:
        sub = [e for e in entries if e["forensic_class"] == ckey]
        lk = sum(1 for e in sub if e["same_strict_lr2024_metadata"])
        caught_meta.append(len(sub) - lk)
        leaked_meta.append(lk)

    ax_a.barh(y_pos, caught_meta, height=0.56, color=PALETTE["sky"], edgecolor="#1E293B", linewidth=0.7, label="Caught by Strict Metadata", zorder=3)
    ax_a.barh(y_pos, leaked_meta, left=caught_meta, height=0.56, color=PALETTE["crimson"], edgecolor="#0F172A", linewidth=0.7, label="Leaks Through Metadata (Caught by $P_{\\mathrm{cycle}}$)", zorder=4)

    for idx_y, (cm, lm) in enumerate(zip(caught_meta, leaked_meta)):
        tot = cm + lm
        ax_a.text(tot + 8, idx_y, f"{tot} ({lm} leaked)", va="center", ha="left", fontsize=8.6, fontweight="bold", color="#0F172A")

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([lbl for _, lbl in classes_spec], fontsize=9.2)
    ax_a.set_xlabel("Audited ChEMBL_37 Assay Pairs ($|z_{\\mathrm{curl}}| > 3, q < 0.01$ or $K \\geq 4$ Verbatim)")
    ax_a.set_xlim(0, max(c + l for c, l in zip(caught_meta, leaked_meta)) * 1.32)
    ax_a.set_ylim(-0.55, 4.25)
    ax_a.set_title("(a) Taxonomy of Audited Multi-Assay Collisions")
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.96, fontsize=7.9)
    clean_spines(ax_a)

    # Panel (b): Real Experimental Potency Scatter on Metadata-Identical Collisions
    # Use exact standardized-SMILES medians & |Delta y| >= 0.50 discordance threshold matching 02_solve.py!
    target_aids = {"CHEMBL3887679", "CHEMBL5734173", "CHEMBL5736751", "CHEMBL5736755", "CHEMBL3096731", "CHEMBL3096732"}
    raw_aid_mol: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with (DATA_DIR / "chembl_37_activities.tsv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if int(r["potential_duplicate"]) == 1:
                continue
            aid = r["assay_chembl_id"]
            if aid in target_aids:
                s_std = _std_smi(r["canonical_smiles"])
                if s_std:
                    raw_aid_mol[aid][s_std].append(float(r["pchembl_value"]))
    by_aid_mol: dict[str, dict[str, float]] = {
        aid: {s: float(np.median(vs)) for s, vs in sm.items()} for aid, sm in raw_aid_mol.items()
    }

    b1_sh = sorted(set(by_aid_mol["CHEMBL3887679"]) & set(by_aid_mol["CHEMBL5734173"]))
    b1_conc_x, b1_conc_y, b1_swap_x, b1_swap_y = [], [], [], []
    for m in b1_sh:
        v1, v2 = by_aid_mol["CHEMBL3887679"][m], by_aid_mol["CHEMBL5734173"][m]
        if abs(v2 - v1) >= 0.50:
            b1_swap_x.append(v1)
            b1_swap_y.append(v2)
        else:
            b1_conc_x.append(v1)
            b1_conc_y.append(v2)

    eg_sh = sorted(set(by_aid_mol["CHEMBL5736751"]) & set(by_aid_mol["CHEMBL5736755"]))
    eg_x = [by_aid_mol["CHEMBL5736751"][m] for m in eg_sh]
    eg_y = [by_aid_mol["CHEMBL5736755"][m] for m in eg_sh]

    hg_sh = sorted(set(by_aid_mol["CHEMBL3096731"]) & set(by_aid_mol["CHEMBL3096732"]))
    hg_x = [by_aid_mol["CHEMBL3096731"][m] for m in hg_sh]
    hg_y = [by_aid_mol["CHEMBL3096732"][m] for m in hg_sh]

    ax_b.plot([4.0, 10.5], [4.0, 10.5], linestyle="--", color="#475569", linewidth=1.1, label="1:1 Concordance ($\\Delta\\beta = 0$)", zorder=2)
    ax_b.scatter(b1_conc_x, b1_conc_y, s=46, color=PALETTE["teal"], alpha=0.85, edgecolors="#0F172A", linewidths=0.6, label=f"BACE1 Concordant ($|\\Delta y|<0.5, n={len(b1_conc_x)}$)", zorder=3)
    ax_b.scatter(b1_swap_x, b1_swap_y, s=68, marker="D", color=PALETTE["crimson"], edgecolors="#0F172A", linewidths=0.7, label=f"BACE1 Discordant ($|\\Delta y|\\geq 0.5, n={len(b1_swap_x)}$)", zorder=5)
    ax_b.scatter(eg_x, eg_y, s=50, marker="^", color=PALETTE["amber"], alpha=0.88, edgecolors="#1E293B", linewidths=0.6, label="EGFR 9-Kinase/HER2 Panel ($\\mathrm{curl}=7.14$)", zorder=4)
    ax_b.scatter(hg_x, hg_y, s=56, marker="s", color=PALETTE["plum"], alpha=0.90, edgecolors="#1E293B", linewidths=0.6, label="hERG Patch vs. Radioligand ($\\mathrm{curl}=3.65$)", zorder=4)

    ax_b.annotate(
        "CHEMBL3912399\n(6.37 vs. 8.68)",
        xy=(6.37, 8.68),
        xytext=(4.35, 9.45),
        fontsize=8.0,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": PALETTE["crimson"], "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": PALETTE["crimson"], "lw": 0.9},
        zorder=6,
    )
    ax_b.annotate(
        "CHEMBL4112850\n(8.68 vs. 6.37)",
        xy=(8.68, 6.37),
        xytext=(7.85, 4.55),
        fontsize=8.0,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": PALETTE["crimson"], "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": PALETTE["crimson"], "lw": 0.9},
        zorder=6,
    )

    ax_b.set_xlabel("Assay 1 Potency ($\\mathrm{pChEMBL}$)")
    ax_b.set_ylabel("Assay 2 Potency ($\\mathrm{pChEMBL}$)")
    ax_b.set_xlim(4.1, 10.6)
    ax_b.set_ylim(2.35, 10.8)
    ax_b.set_title("(b) Metadata-Identical Potency Rank Inversions")
    ax_b.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.96, fontsize=7.5)
    clean_spines(ax_b)

    # Panel (c): 2D Chemical Depictions of Swapped BACE1 Spiro-Aminohydantoin Enantiomers
    img_1 = render_mol_png("COC1CCC2(CC1)Cc1ccc(OCC3CC3)cc1[C@@]21N=C(N)N(C)C1=O")
    img_2 = render_mol_png("COC1CCC2(CC1)Cc1ccc(OCC3CC3)cc1[C@]21N=C(N)N(C)C1=O")

    ax_s1.imshow(img_1)
    ax_s1.set_xticks([])
    ax_s1.set_yticks([])
    for sp_side in ax_s1.spines.values():
        sp_side.set_edgecolor("#94A3B8")
    ax_s1.set_title("(c) CHEMBL3912399 (S): pChEMBL 6.37 (A1) / 8.68 (A2)", fontsize=9.0, fontweight="bold")

    ax_s2.imshow(img_2)
    ax_s2.set_xticks([])
    ax_s2.set_yticks([])
    for sp_side in ax_s2.spines.values():
        sp_side.set_edgecolor("#94A3B8")
    ax_s2.set_title("CHEMBL4112850 (R Enantiomer): 8.68 (A1) / 6.37 (A2)", fontsize=9.0, fontweight="bold")

    out_path = FIG_DIR / "fig3_forensic_curl_collisions.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_fig4_qsar_and_breakdown(kt_res: dict[str, Any]) -> Path:
    """Figure 4: Downstream multi-assay QSAR rescue, interpretable 2D feature attribution, and Hill-slope breakdown."""
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(15.6, 5.4), gridspec_kw={"width_ratios": [1.22, 1.05, 1.15]}, layout="constrained"
    )

    # Panel (a): Pooled 5-Fold GroupKFold QSAR Generalization Rescue
    kt3 = kt_res["kt3_downstream_multi_assay_qsar_rescue"]
    ps = kt3["pooled_summary"]

    groups_x = [
        ("butina_0p4", "RidgeCV", "Butina\nRidgeCV"),
        ("butina_0p4", "HistGBDT", "Butina\nHistGBDT"),
        ("bemis_murcko_scaffold", "RidgeCV", "Scaffold\nRidgeCV"),
        ("bemis_murcko_scaffold", "HistGBDT", "Scaffold\nHistGBDT"),
    ]
    regimes = [
        ("raw_pooled", "Raw Multi-Assay Pool", PALETTE["crimson"]),
        ("single_assay", "Single-Assay Restricted", PALETTE["slate"]),
        ("blind_p_cut", "Blind Unfiltered $P_{\\mathrm{cut}}$", PALETTE["amber"]),
        ("curl_gated_p_cut_w", "1-Hop Curl-Gated Huber WLS", PALETTE["teal"]),
    ]
    x_a = np.arange(len(groups_x))
    w_a = 0.19
    for idx_r, (rkey, rlbl, rcol) in enumerate(regimes):
        vals = [ps[sp_n][mt]["regimes"][rkey]["pooled_oof_rmse"] for sp_n, mt, _ in groups_x]
        ax_a.bar(
            x_a + (idx_r - 1.5) * w_a,
            vals,
            width=w_a,
            color=rcol,
            edgecolor="#1E293B",
            linewidth=0.65,
            label=rlbl,
            zorder=3,
        )

    null_ctrl = kt3["y_scrambled_100perm_null_control"]
    st_br = ps["butina_0p4"]["RidgeCV"]["statistical_tests"]["curl_gated_vs_raw_pooled"]
    st_bs = ps["butina_0p4"]["RidgeCV"]["statistical_tests"]["curl_gated_vs_single_assay"]
    ax_a.text(
        0.025,
        0.97,
        f"Butina Ridge vs. Raw: {st_br['delta_rmse']:+.3f}\n"
        f"  95% CI [{st_br['cluster_bootstrap_95_ci'][0]:+.3f}, {st_br['cluster_bootstrap_95_ci'][1]:+.3f}]\n"
        f"vs. Single: {st_bs['delta_rmse']:+.3f} "
        f"[{st_bs['cluster_bootstrap_95_ci'][0]:+.2f}, {st_bs['cluster_bootstrap_95_ci'][1]:+.2f}]\n"
        f"Multi-Assay Y-Scramble $p = {null_ctrl['empirical_p_value']:.4f}$",
        transform=ax_a.transAxes,
        va="top",
        ha="left",
        fontsize=7.3,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": PALETTE["teal"], "alpha": 0.95},
        zorder=5,
    )
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([lbl for _, _, lbl in groups_x], fontsize=9.0)
    ax_a.set_ylabel("ChEMBL Out-of-Fold RMSE ($\\mathrm{pChEMBL}$, 4 Panels)")
    max_rmse_a = max(
        ps[sp_n][mt]["regimes"][rk]["pooled_oof_rmse"]
        for sp_n, mt, _ in groups_x
        for rk, _, _ in regimes
    )
    ax_a.set_ylim(0, max_rmse_a * 1.52)
    ax_a.set_title("(a) Multi-Assay QSAR Generalization Rescue")
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.3)
    clean_spines(ax_a)

    # Panel (b): Interpretable Standardized Continuous 2D Descriptor Coefficients
    betas = kt3["interpretable_standardized_2d_betas"][::-1]
    pretty_names = {
        "MW": "Molecular Weight (MW)",
        "cLogP": "Lipophilicity (cLogP)",
        "TPSA": "Topological Polar Area (TPSA)",
        "HBD": "H-Bond Donors (HBD)",
        "HBA": "H-Bond Acceptors (HBA)",
        "RotB": "Rotatable Bonds (RotB)",
        "Fsp3": "Fraction $sp^3$ Carbons ($F_{\\mathrm{sp3}}$)",
        "AromaticRings": "Aromatic Ring Count",
        "QED": "Drug-Likeness (QED)",
    }
    yb = np.arange(len(betas))
    b_vals = [d["mean_standardized_beta"] for d in betas]
    b_cols = [PALETTE["teal"] if v >= 0 else PALETTE["crimson"] for v in b_vals]

    ax_b.barh(yb, b_vals, height=0.60, color=b_cols, edgecolor="#1E293B", linewidth=0.7, zorder=3)
    ax_b.axvline(0.0, color="#334155", linewidth=0.95, zorder=2)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([pretty_names.get(d["feature"], d["feature"]) for d in betas], fontsize=8.8)
    ax_b.set_xlabel(r"Mean Standardized Regression Coefficient ($\beta$)")
    ax_b.set_title("(b) Continuous Physical Feature Attribution")
    clean_spines(ax_b)

    # Panel (c): Non-Linear Hill-Slope / Dynamic-Range Compression Breakdown Sweep
    kt4 = kt_res["kt4_nonlinear_hill_slope_compression"]
    gsw = kt4["gamma_sweep"]
    gammas = [r["gamma_slope"] for r in gsw]
    theo_rej = [r["theoretical_cochran_q_reject_pct"] for r in gsw]
    emp_rej = [r["empirical_cochran_q_reject_pct"] for r in gsw]
    unfilt_mae_pct = [min(100.0, 50.0 * r["unfiltered_p_cut_mae"]) for r in gsw]

    ax_c.axvspan(0.85, 1.15, color=PALETTE["teal"], alpha=0.14, label=r"Additive Safe Zone ($|1-\gamma| \leq 0.15$)", zorder=1)
    ax_c.axvspan(-0.55, 0.25, color=PALETTE["crimson"], alpha=0.09, label=r"$\geq 90\%$ Quarantine ($\gamma \leq 0.25$)", zorder=1)
    ax_c.plot(gammas, theo_rej, linewidth=2.2, color=PALETTE["navy"], label=r"Analytical Non-Central $\chi^2_{K-1}$ Power (%)", zorder=3)
    ax_c.scatter(gammas, emp_rej, s=42, color=PALETTE["amber"], edgecolors="#0F172A", linewidths=0.65, label="Empirical Simulation Rejection (%)", zorder=4)

    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    unfilt_mae = [r["unfiltered_p_cut_mae"] for r in gsw]
    ax_c2.plot(gammas, unfilt_mae, linestyle="--", linewidth=1.8, color=PALETTE["crimson"], label="Unfiltered $P_{\\mathrm{cut}}$ MAE ($\\mathrm{pChEMBL}$)", zorder=3)
    ax_c2.set_ylabel("Unfiltered $P_{\\mathrm{cut}}$ MAE ($\\mathrm{pChEMBL}$)", color=PALETTE["crimson"], fontsize=9.6)
    ax_c2.tick_params(axis="y", labelcolor=PALETTE["crimson"])
    ax_c2.set_ylim(0, max(unfilt_mae) * 1.18)

    ax_c.set_xlabel(r"Dynamic-Range Slope $\gamma$ ($y_{i,\beta} = \bar{\theta} + \gamma(\theta_i - \bar{\theta}) + \Delta\beta$)")
    ax_c.set_ylabel("Cycle-Curl Quarantine Rate (%)")
    ax_c.set_xlim(-0.55, 1.85)
    ax_c.set_ylim(-3, 118)
    ax_c.set_title("(c) Dynamic-Range Slope Breakdown Boundary")
    lines1, labels1 = ax_c.get_legend_handles_labels()
    lines2, labels2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(lines1 + lines2, labels1 + labels2, loc="upper center", bbox_to_anchor=(0.62, 0.99), frameon=True, facecolor="white", framealpha=0.95, fontsize=7.2)
    clean_spines(ax_c)

    out_path = FIG_DIR / "fig4_qsar_cliff_rescue_and_breakdown.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    apply_journal_style()

    derive_res = json.loads((HERE / "01_derive.json").read_text(encoding="utf-8"))
    solve_res = json.loads((HERE / "02_solve.json").read_text(encoding="utf-8"))
    catalog_res = json.loads((HERE / "forensic_collision_catalog.json").read_text(encoding="utf-8"))
    kt_res = json.loads((HERE / "03_kill_tests.json").read_text(encoding="utf-8"))

    with stage_timeout(60, label="build_fig1"):
        p1 = build_fig1_star_forest_topology(derive_res, solve_res)

    with stage_timeout(60, label="build_fig2"):
        p2 = build_fig2_lpo_harmonization(solve_res, kt_res)

    with stage_timeout(60, label="build_fig3"):
        p3 = build_fig3_forensic_collisions(catalog_res)

    with stage_timeout(60, label="build_fig4"):
        p4 = build_fig4_qsar_and_breakdown(kt_res)

    print(f"[04_figures] Generated 4 300-DPI PNGs: {p1.name}, {p2.name}, {p3.name}, {p4.name}")


if __name__ == "__main__":
    main()
