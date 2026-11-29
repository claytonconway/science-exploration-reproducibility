#!/usr/bin/env python3
"""Stage 4 Publication-Grade 300-DPI Multi-Panel Figures for WS-04/05.

Generates four high-craft 300-DPI figures in streams/ws_04_05_foldseek_twilight_attrition_benchmark/figures/:
1. fig1_twilight_recall_vs_sequence_horizon.png
2. fig2_ws04_cap_vs_cradle_pareto_and_rotamer_kt1.png
3. fig3_ws05_holo_expansion_and_four_wall_waterfall.png
4. fig4_global_local_decoupling_and_roc_benchmark.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import precision_recall_curve, roc_curve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SBX04 = ROOT / "sandbox" / "sbx_04_pfas_pocket_homologs"
SBX05 = ROOT / "sandbox" / "sbx_05_offpatent_pocket_repurposing"
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PAL = {
    "navy": "#1B365D",
    "teal": "#0D9488",
    "blue": "#2563EB",
    "sky": "#60A5FA",
    "amber": "#D97706",
    "crimson": "#DC2626",
    "plum": "#7C3AED",
    "emerald": "#15803D",
    "slate": "#64748B",
    "light": "#E2E8F0",
    "dark": "#0F172A",
}


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "#334155",
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.75,
    })


def clean_ax(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis != "none":
        ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.55, zorder=0)


def build_fig1(d01: dict[str, Any], s02: dict[str, Any]) -> Path:
    """Figure 1: 8,222-Alignment Sequence-Twilight Horizon, Recall Amplification & Exact Bounds."""
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), constrained_layout=True)

    # Panel A: Sequence-Identity Bin Distribution & Foldseek Confidence / TM-score
    ax = axes[0]
    clean_ax(ax, "y")
    bins_labels = ["<15%", "15\u201320%", "20\u201325%", "25\u201330%", ">=30%"]
    keys = ["lt_15pct", "15_to_20pct", "20_to_25pct", "25_to_30pct", "ge_30pct"]
    dist04 = s02["unified_corpus_summary"]["seq_identity_bin_distributions"]["ws04_4525_alignments"]
    dist05 = s02["unified_corpus_summary"]["seq_identity_bin_distributions"]["ws05_3697_alignments_with_tCa_tm"]

    c04 = [dist04[k]["count"] for k in keys]
    c05 = [dist05[k]["count"] for k in keys]
    tm05 = [dist05[k]["mean_tm_max"] for k in keys]

    x = np.arange(len(keys))
    w = 0.36
    b1 = ax.bar(x - w / 2, c04, width=w, color=PAL["navy"], alpha=0.88, label="WS-04 Hydrolases ($N=4,525$)", zorder=3)
    b2 = ax.bar(x + w / 2, c05, width=w, color=PAL["teal"], alpha=0.88, label="WS-05 Bacterial Panel ($N=3,697$)", zorder=3)
    ax.axvspan(-0.5, 2.5, color="#FEF3C7", alpha=0.32, zorder=1, label="<25% Twilight Zone (93.8%)")
    ax.axvline(2.5, color=PAL["amber"], linestyle="--", linewidth=1.1, zorder=2)

    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 45, f"{int(h)}", ha="center", va="bottom", fontsize=7.0, color=PAL["navy"])
    for rect in b2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 45, f"{int(h)}", ha="center", va="bottom", fontsize=7.0, color=PAL["teal"])

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x + w / 2, tm05, color=PAL["crimson"], marker="o", linewidth=1.8, markersize=5.0, label="WS-05 Mean $\\mathrm{TM}_{\\max}$", zorder=5)
    ax2.set_ylabel("WS-05 Mean Kabsch $\\mathrm{TM}_{\\max}$", color=PAL["crimson"], fontsize=8.5)
    ax2.tick_params(axis="y", labelcolor=PAL["crimson"])
    ax2.set_ylim(0.0, 1.08)

    ax.set_xticks(x)
    ax.set_xticklabels(bins_labels)
    ax.set_xlabel("Pairwise Sequence Identity Bin")
    ax.set_ylabel("Foldseek 3D Alignment Count")
    ax.set_ylim(0, 3350)
    ax.set_title("A. 8,222-Alignment Sequence-Twilight Distribution")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.1)

    # Panel B: <25% Sequence-Twilight Unique PDB Recall Amplification
    ax = axes[1]
    clean_ax(ax, "y")
    tw = s02["unified_corpus_summary"]["twilight_lt25_pdb_recall_amplification"]
    arms = ["WS-04\n(PDB: 3R3U)", "WS-05\n(6 Bacterial Folds)", "Deduplicated\nGlobal Union"]
    fs_vals = [tw["ws04_foldseek_unique_pdbs"], tw["ws05_foldseek_unique_pdbs"], tw["deduplicated_global_unique_foldseek_pdbs"]]
    sq_vals = [tw["ws04_seq_E10_detected_pdbs"], tw["ws05_seq_E10_detected_pdbs"], tw["deduplicated_global_unique_seq_detected_pdbs"]]
    ratios = [tw["ws04_recall_ratio"], tw["ws05_recall_ratio"], tw["deduplicated_global_recall_ratio"]]

    xb = np.arange(len(arms))
    wb = 0.35
    r_fs = ax.bar(xb - wb / 2, fs_vals, width=wb, color=PAL["blue"], label="Foldseek 3D (<25% Seq ID)", zorder=3)
    r_sq = ax.bar(xb + wb / 2, sq_vals, width=wb, color=PAL["slate"], label="RCSB Sequence ($E \\leq 10$)", zorder=3)

    for idx, (rf, rs, rat) in enumerate(zip(r_fs, r_sq, ratios)):
        hf, hs = rf.get_height(), rs.get_height()
        ax.text(rf.get_x() + rf.get_width() / 2, hf + 18, f"{int(hf)}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PAL["blue"])
        ax.text(rs.get_x() + rs.get_width() / 2, hs + 18, f"{int(hs)}", ha="center", va="bottom", fontsize=7.8, color=PAL["dark"])
        ax.annotate(
            f"{rat:.2f}x",
            xy=(xb[idx], max(hf, hs) + 95),
            ha="center", va="bottom",
            fontsize=8.3, fontweight="bold", color=PAL["crimson"],
            bbox={"boxstyle": "round,pad=0.22", "fc": "#FEF2F2", "ec": PAL["crimson"], "lw": 0.8},
        )

    ax.set_xticks(xb)
    ax.set_xticklabels(arms)
    ax.set_ylabel("Unique Twilight (<25% Seq ID) PDB Scaffolds")
    ax.set_ylim(0, 1360)
    ax.set_title("B. 3D vs. Sequence Recall in <25% Twilight Space")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    # Panel C: Clopper--Pearson Exact Zero-Survivor Ceiling & SO(3) Chiral Gap Verification
    ax = axes[2]
    clean_ax(ax, "both")
    n_grid = np.logspace(0.7, 4.05, 250)
    cp_one = 1.0 - np.power(0.05, 1.0 / n_grid)
    cp_two = 1.0 - np.power(0.025, 1.0 / n_grid)
    rule_3 = np.log(20.0) / n_grid

    ax.loglog(n_grid, cp_one, color=PAL["navy"], linewidth=2.0, label="One-Sided 95% CP: $1 - 0.05^{1/N}$")
    ax.loglog(n_grid, cp_two, color=PAL["plum"], linestyle="--", linewidth=1.4, label="Two-Sided 95% CP: $1 - 0.025^{1/N}$")
    ax.loglog(n_grid, rule_3, color=PAL["slate"], linestyle=":", linewidth=1.2, label="Asymptotic $\\ln(20)/N$ Envelope")

    pts_highlight = [
        (20, "WS-04 3D (<30%)\n$N=20$", (16, 12)),
        (1135, "Dedup. <25% PDBs\n$N=1,135$ ($2.64\\times 10^{-3}$)", (-132, 10)),
        (4268, "WS-04 <25%\n$N=4,268$", (-86, -12)),
        (7712, "Unified <25% $N=7,712$\n($3.88\\times 10^{-4}$)", (-124, -34)),
    ]
    for nv, lbl, offset in pts_highlight:
        pv = 1.0 - (0.05 ** (1.0 / nv))
        ax.scatter([nv], [pv], color=PAL["crimson"], s=38, zorder=6)
        ax.annotate(
            lbl, xy=(nv, pv), xytext=offset, textcoords="offset points",
            fontsize=7.0, color=PAL["dark"],
            arrowprops={"arrowstyle": "->", "color": PAL["slate"], "lw": 0.7},
        )

    ax.set_xlabel("Evaluated Cohort Size $N$ (0 Survivors)")
    ax.set_ylabel("Exact Upper Credible Survival Rate $p_{\\mathrm{upper}}$")
    ax.set_xlim(5, 22000)
    ax.set_ylim(8e-5, 0.75)
    ax.set_title("C. Exact Zero-Numerator Clopper\u2013Pearson Bounds")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    out = FIG_DIR / "fig1_twilight_recall_vs_sequence_horizon.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_fig2(p04: dict[str, Any], s02: dict[str, Any], kt03: dict[str, Any]) -> Path:
    """Figure 2: WS-04 Cap-Volume vs Halide-Cradle Pareto Frontier & KT1 Rotamer Stress Test."""
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), constrained_layout=True)

    # Panel A: Pocket Volume vs Catalytic Electrostatic Preorganization (32 structures)
    ax = axes[0]
    clean_ax(ax, "both")
    rows = p04["benchmark_3d_table"]

    # Shade empty <30% survival target zone (V_poc >= 120 A^3 AND donors+clamp >= 4 with triad intact)
    ax.axvspan(120, 610, ymin=(3.8 + 0.35) / 7.20, ymax=1.0, color="#DCFCE7", alpha=0.45, zorder=1)
    ax.text(445, 6.15, "Empty <30% Evaluated\nSurvival Zone (0/4,390)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=PAL["emerald"])
    ax.axvline(120.0, color=PAL["emerald"], linestyle="--", linewidth=1.0, alpha=0.8)
    ax.axhline(3.8, color=PAL["emerald"], linestyle="--", linewidth=1.0, alpha=0.8)

    rng = np.random.default_rng(42)
    for r in rows:
        vol = float(r["pocket_volume_A3"])
        elec = float(len(r["static_cradle_donors"]) + len(r["static_arg_lys_clamp"])) if r["asp_his_triad_intact"] else 0.25
        elec_j = elec + rng.uniform(-0.08, 0.08)
        sid = float(r["seq_identity_pct"])
        if sid >= 30.0:
            col, mk, sz, zo = PAL["blue"], "s", 44, 4
        elif len(r["static_cradle_donors"]) >= 3 and len(r["static_arg_lys_clamp"]) >= 1:
            col, mk, sz, zo = PAL["crimson"], "D", 68, 7
        elif r["category"].startswith("control_"):
            col, mk, sz, zo = PAL["slate"], "X", 48, 4
        else:
            col, mk, sz, zo = PAL["amber"], "o", 44, 4
        ax.scatter([vol], [elec_j], c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.6, zorder=zo)

    # Legend proxies placed in open window (x=0..270, y=2.55..3.65)
    ax.scatter([], [], c=PAL["crimson"], marker="D", s=54, label="<30% Cradle+Clamp Fungal ($n=2$, Closed)")
    ax.scatter([], [], c=PAL["amber"], marker="o", s=44, label="<30% Wide/Diverged Homologs ($n=15$)")
    ax.scatter([], [], c=PAL["blue"], marker="s", s=44, label=">=30% Sequence Orthologs ($n=12$)")
    ax.scatter([], [], c=PAL["slate"], marker="X", s=46, label="Esterase / 2-Trp Controls ($n=3$)")

    row_by_id = {r["id"]: r for r in rows}
    def y_elec(rid: str) -> float:
        rr = row_by_id[rid]
        return float(len(rr["static_cradle_donors"]) + len(rr["static_arg_lys_clamp"])) if rr["asp_his_triad_intact"] else 0.25

    annots = [
        ("PDB:3R3U (WT)", 32.2, y_elec("PDB:3R3U"), (-10, -28)),
        ("AF:A0A1Y2E827 (25.7%)", 77.9, y_elec("AF:A0A1Y2E827"), (-52, -32)),
        ("AF:A0A1V8V2V6 (25.9%)", 115.9, y_elec("AF:A0A1V8V2V6"), (16, 14)),
        ("PDB:3QYJ (46.7% Ortholog)", 135.1, y_elec("PDB:3QYJ"), (18, -16)),
        ("PDB:6KXR (31.1%, 0 Arg)", 433.2, y_elec("PDB:6KXR"), (-52, 22)),
        ("PDB:4HAI (18.5%, 0 Arg)", 528.6, y_elec("PDB:4HAI"), (-96, 18)),
        ("PDB:3HI4 (Esterase)", 299.8, y_elec("PDB:3HI4"), (-35, 16)),
    ]
    for txt, xv, yv, off in annots:
        ax.annotate(txt, xy=(xv, yv), xytext=off, textcoords="offset points", fontsize=6.8,
                    arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.7}, zorder=8)

    ax.set_xlim(-15, 610)
    ax.set_ylim(-0.35, 6.85)
    ax.set_xlabel("Connected Pocket Volume $V_{\\mathrm{poc}}$ ($\\mathrm{\\AA}^3$)")
    ax.set_ylabel("Triad-Gated Cradle Donors + Arg/Lys Clamps")
    ax.set_title("A. WS-04 Cap-Volume vs. Cradle Pareto Trade-Off")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.43), frameon=True, facecolor="white", framealpha=0.94, fontsize=6.6)

    # Panel B: Rigid vs Induced-Fit chi_1/chi_2 Repacking Heavy-Atom Clashes (<2.5 A)
    ax = axes[1]
    clean_ax(ax, "y")
    rep_tbl = kt03["kt1_rotamer_and_threshold_sensitivity"]["ws04_chi1_chi2_repacking_table"]
    targets_b = ["PDB:3R3U\n(100% WT)", "AF:A0A1Y2E827\n(25.7%)", "AF:A0A1V8V2V6\n(25.9%)", "PDB:3QYJ\n(46.7% Ctrl)"]
    tkeys_b = ["PDB:3R3U", "AF:A0A1Y2E827", "AF:A0A1V8V2V6", "PDB:3QYJ"]

    pf_rig = [rep_tbl[k]["PFHxA"]["rigid_receptor"]["clashes_by_cutoff"]["2.5"] for k in tkeys_b]
    pf_rep = [rep_tbl[k]["PFHxA"]["chi1_chi2_repacked_receptor"]["clashes_by_cutoff"]["2.5"] for k in tkeys_b]
    pfoa_rig = [rep_tbl[k]["PFOA"]["rigid_receptor"]["clashes_by_cutoff"]["2.5"] for k in tkeys_b]
    pfoa_rep = [rep_tbl[k]["PFOA"]["chi1_chi2_repacked_receptor"]["clashes_by_cutoff"]["2.5"] for k in tkeys_b]

    xp = np.arange(len(tkeys_b))
    wp = 0.19
    ax.bar(xp - 1.5 * wp, pf_rig, width=wp, color=PAL["navy"], label="PFHxA (Rigid Receptor)", zorder=3)
    ax.bar(xp - 0.5 * wp, pf_rep, width=wp, color=PAL["sky"], label="PFHxA ($\\chi_1/\\chi_2$ Repacked)", zorder=3)
    ax.bar(xp + 0.5 * wp, pfoa_rig, width=wp, color=PAL["crimson"], label="PFOA (Rigid Receptor)", zorder=3)
    ax.bar(xp + 1.5 * wp, pfoa_rep, width=wp, color=PAL["amber"], label="PFOA ($\\chi_1/\\chi_2$ Repacked)", zorder=3)

    for i in range(len(tkeys_b)):
        for off_m, val in [(-1.5, pf_rig[i]), (-0.5, pf_rep[i]), (0.5, pfoa_rig[i]), (1.5, pfoa_rep[i])]:
            ax.text(xp[i] + off_m * wp, val + 0.3, f"{int(val)}", ha="center", va="bottom", fontsize=7.0)

    ax.set_xticks(xp)
    ax.set_xticklabels(targets_b)
    ax.set_ylabel("Heavy-Atom Steric Clashes ($d < 2.5\\,\\mathrm{\\AA}$)")
    ax.set_ylim(0, 18.0)
    ax.set_title("B. Induced-Fit $\\chi_1/\\chi_2$ Rotamer Repacking (KT1)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.1)

    # Panel C: 4x4 Clash Cutoff x MMFF94s Strain Sensitivity Grid (<30% Repacked Survivors)
    ax = axes[2]
    cuts = [2.5, 2.3, 2.1, 2.0]
    strains = [10.0, 12.5, 15.0, 20.0]
    grid_rep = kt03["kt1_rotamer_and_threshold_sensitivity"]["ws04_4x4_sensitivity_grid_chi1_chi2_repacked_lt30"]
    mat = np.zeros((len(cuts), len(strains)), dtype=float)
    for i, dc in enumerate(cuts):
        for j, sc in enumerate(strains):
            mat[i, j] = grid_rep[f"clash_{dc:.1f}A_strain_{sc:.1f}kcal"]["joint_pfhxa_ftca_pfoa_survivors"]

    im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=2.0, aspect="auto")
    for i in range(len(cuts)):
        for j in range(len(strains)):
            v = int(mat[i, j])
            sub_txt = "0 / 20" if v == 0 else f"{v} / 20*"
            ax.text(j, i, sub_txt, ha="center", va="center", fontsize=8.5, fontweight="bold",
                    color="white" if v >= 2 else PAL["dark"])

    ax.set_xticks(np.arange(len(strains)))
    ax.set_xticklabels([f"{s:.1f}" for s in strains])
    ax.set_yticks(np.arange(len(cuts)))
    ax.set_yticklabels([f"{c:.1f} $\\mathrm{{\\AA}}$" for c in cuts])
    ax.set_xlabel("MMFF94s Internal Strain Ceiling (kcal/mol)")
    ax.set_ylabel("Heavy-Atom Clash Cutoff")
    ax.set_title("C. <30% Repacked C6\u2013C8 Survival Grid ($N=20$)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Joint C6\u2013C8 Survivors", fontsize=8.0)

    out = FIG_DIR / "fig2_ws04_cap_vs_cradle_pareto_and_rotamer_kt1.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_fig3(s02: dict[str, Any]) -> Path:
    """Figure 3: WS-05 Holo Cluster Expansion & Four-Wall Attrition Decomposition."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), constrained_layout=True)

    # Panel A: Wall 1 Apo/Buffer Masking vs UniProt Holo Expansion
    ax = axes[0, 0]
    clean_ax(ax, "y")
    w1 = s02["wall_1_apo_masking_and_locus_offset"]
    tiers = [
        ("pdb100 Strict\n($N=560$)", w1["pdb100_strict_560_representatives"]),
        ("pdb100 Prob>=0.5\n($N=856$)", w1["pdb100_prob50_856_representatives"]),
        ("UniProt Strict\n($N=1,393$)", w1["uniprot_chain_exact_1393_expanded"]),
        ("UniProt Expanded\n($N=1,951$)", w1["uniprot_prob50_plus_drugbank_1951_expanded"]),
    ]
    xt = np.arange(len(tiers))
    apo_c = np.array([t[1]["apo_no_nonpolymer_pdbs"] for t in tiers])
    buf_c = np.array([t[1]["buffer_or_ion_only_pdbs"] for t in tiers])
    holo_c = np.array([t[1]["druglike_150_600Da_holo_pdbs"] for t in tiers])

    ax.bar(xt, holo_c, width=0.52, color=PAL["teal"], label="Druglike Holo (150\u2013600 Da)", zorder=3)
    ax.bar(xt, buf_c, width=0.52, bottom=holo_c, color=PAL["sky"], label="Buffer / Ion Only", zorder=3)
    ax.bar(xt, apo_c, width=0.52, bottom=holo_c + buf_c, color=PAL["slate"], label="Apo (No Nonpolymer)", zorder=3)

    for i, (hc, tot) in enumerate(zip(holo_c, apo_c + buf_c + holo_c)):
        ax.text(xt[i], hc / 2, f"{hc}\nholo", ha="center", va="center", fontsize=7.8, fontweight="bold", color="white")
        ax.text(xt[i], tot + 28, f"Total {tot}", ha="center", va="bottom", fontsize=7.6, color=PAL["dark"])

    ax.annotate("2.68x holo\nexpansion", xy=(2, holo_c[2]), xytext=(1.1, 1220),
                fontsize=8.0, fontweight="bold", color=PAL["teal"],
                arrowprops={"arrowstyle": "->", "color": PAL["teal"], "lw": 1.0})

    ax.set_xticks(xt)
    ax.set_xticklabels([t[0] for t in tiers])
    ax.set_ylabel("PDB Structure Count")
    ax.set_ylim(0, 2220)
    ax.set_title("A. Wall 1: pdb100 Apo Masking vs. UniProt Holo Expansion")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Wall 1 & Wall 3 Active-Site Locus Offset vs Aligned PLIF Conservation
    ax = axes[0, 1]
    clean_ax(ax, "both")
    p05 = json.loads((SBX05 / "probe_results.json").read_text(encoding="utf-8"))
    cands = p05["candidate_bridge_evaluations"]

    ax.axvspan(3.0, 12.0, ymin=0.30 / 0.65, ymax=1.0, color="#DCFCE7", alpha=0.45, zorder=1)
    ax.axvline(12.0, color=PAL["crimson"], linestyle="--", linewidth=1.1, label="Catalytic Pocket Cutoff ($12\\,\\mathrm{\\AA}$)")
    ax.axhline(0.30, color=PAL["emerald"], linestyle=":", linewidth=1.1, label="Gate 1 Aligned PLIF Floor ($0.30$)")

    offsets_b = {
        "Chloramphenicol_7PHB": (-62, 10),
        "Spectinomycin_7PIB": (-78, 28),
        "Thioguanine_4M5M": (8, 8),
        "Furosemide_8STE": (8, 10),
        "Colchicine_5NM5": (10, -4),
        "Podofilox_1SA1": (8, 6),
        "Mebendazole_7ODN": (10, 6),
        "Ubenimex_Bestatin_4RUH": (8, -6),
        "Citicoline_3HL4": (8, 6),
    }
    for c in cands:
        d_act = float(c["dist_to_bacterial_active_site_A"])
        plif = float(c["method_b_lbfgsb_relaxed"]["plif_conservation_frac"])
        is_us4 = c["max_phase_us"] == 4
        col = PAL["navy"] if is_us4 else PAL["emerald"]
        mk = "o" if is_us4 else "D"
        ax.scatter([d_act], [plif], c=col, marker=mk, s=58, edgecolors="white", linewidths=0.6, zorder=5)
        short = c["drug_name"].split(" ")[0]
        use_arrow = {"arrowstyle": "->", "color": PAL["slate"], "lw": 0.7} if c["id"] in ("Chloramphenicol_7PHB", "Spectinomycin_7PIB") else None
        ax.annotate(f"{short} ({c['foldseek_seq_id_pct']:.1f}%)", xy=(d_act, plif),
                    xytext=offsets_b.get(c["id"], (6, 6)), textcoords="offset points", fontsize=7.2,
                    arrowprops=use_arrow)

    ax.scatter([], [], c=PAL["navy"], marker="o", s=52, label="US FDA Phase-4 Generic ($n=7$)")
    ax.scatter([], [], c=PAL["emerald"], marker="D", s=52, label="PMDA/EU Prob=1.000 Superfamily ($n=2$)")
    ax.set_xscale("log")
    ax.set_xlim(3.5, 190.0)
    ax.set_ylim(-0.04, 0.65)
    ax.set_xlabel("Transferred Centroid Distance to Bacterial Active Site ($\\mathrm{\\AA}$, log scale)")
    ax.set_ylabel("Aligned Pocket PLIF Conservation Fraction")
    ax.set_title("B. Walls 1 & 3: Domain/rRNA Locus Offset & <15% PLIF Collapse")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    # Panel C: Wall 4 Human Primary-Target Selectivity vs Unbound Exposure & eNTRy
    ax = axes[1, 0]
    clean_ax(ax, "both")
    pk_tbl = s02["wall_4_pk_and_entry_orthogonality"]["candidate_pk_entry_table"]

    ax.axvline(0.0, color=PAL["slate"], linestyle="--", linewidth=1.0)
    ax.axhline(0.0, color=PAL["crimson"], linestyle="--", linewidth=1.0)
    ax.fill_between([0.0, 3.6], -4.0, 0.0, color="#DCFCE7", alpha=0.35, zorder=1)
    ax.text(1.85, -2.6, "Systemic Safe Window\n($fC_{\\max} \\geq 1\\,\\mu\\mathrm{M}$, $fC_{\\max} < K_{i,\\mathrm{hum}}$)\n0/2 Gate-1 Survivors Enter",
            ha="center", va="center", fontsize=7.2, color=PAL["emerald"], fontweight="bold")

    offsets_c = {
        "Chloramphenicol": (-76, 8),
        "Spectinomycin": (-72, -16),
        "Thioguanine": (-64, -12),
        "Furosemide": (8, 6),
        "Colchicine": (8, -4),
        "Podofilox": (8, -12),
        "Mebendazole": (8, 6),
        "Ubenimex (Bestatin)": (-78, -6),
        "Citicoline (CDP-choline)": (10, 4),
    }
    for r in pk_tbl:
        xv = math.log10(max(1e-5, float(r["cmax_free_uM"])))
        yv = float(r["log10_fcmax_over_human_ki"])
        col = PAL["emerald"] if r["gate1_b"] else PAL["crimson"]
        mk = "D" if r["gate1_b"] else "o"
        ax.scatter([xv], [yv], c=col, marker=mk, s=55, edgecolors="white", linewidths=0.6, zorder=5)
        lbl = r["drug_name"].split(" ")[0]
        arr_c = {"arrowstyle": "->", "color": PAL["slate"], "lw": 0.7} if lbl in ("Ubenimex", "Citicoline") else None
        ax.annotate(lbl, xy=(xv, yv), xytext=offsets_c.get(r["drug_name"], (6, 6)),
                    textcoords="offset points", fontsize=7.2, arrowprops=arr_c)

    ent_aud = s02["wall_4_pk_and_entry_orthogonality"]["fda_phase4_nonantibiotic_pool_entry_audit"]
    ax.text(
        -2.95, 3.85,
        f"Gram-Negative eNTRy Audit:\n"
        f"- Drug Bridges: 0 / 9 (0.0%)\n"
        f"- US Phase-4 Non-Antibiotic Pool:\n"
        f"  {ent_aud['n_passing_all3_entry_rules']} / {ent_aud['n_verified_phase4_drugs']} ({100*ent_aud['frac_passing_all3_entry_rules']:.1f}%) pass all 3 rules",
        fontsize=7.3, va="top", ha="left",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#F8FAFC", "ec": "#94A3B8", "lw": 0.8},
    )
    ax.scatter([], [], c=PAL["emerald"], marker="D", s=50, label="Gate-1 Active-Site Pass ($n=2$, Fails PK/eNTRy)")
    ax.scatter([], [], c=PAL["crimson"], marker="o", s=50, label="Gate-1 Structural Fail ($n=7$)")
    ax.set_xlim(-3.1, 3.4)
    ax.set_ylim(-3.8, 4.2)
    ax.set_xlabel("$\\log_{10}(C_{\\max,\\mathrm{free}} / 1\\,\\mu\\mathrm{M})$ Human Unbound Plasma Exposure")
    ax.set_ylabel("$\\log_{10}(C_{\\max,\\mathrm{free}} / K_{i,\\mathrm{human}})$ Off-Target Saturation")
    ax.set_title("C. Wall 4: Human Free-PK Saturation & eNTRy Orthogonality")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.9)

    # Panel D: Unit-Consistent Monotone Survival Waterfalls with Exact 95% Clopper--Pearson Upper Bounds
    ax = axes[1, 1]
    clean_ax(ax, "y")
    wf04_30 = s02["survival_waterfalls_with_clopper_pearson"]["ws04_lt30_evaluated_waterfall"]
    wf05_pdb = s02["survival_waterfalls_with_clopper_pearson"]["ws05_strict_pdb_waterfall"]
    cp_7712 = s02["survival_waterfalls_with_clopper_pearson"]["unified_twilight_lt25_alignments"]["ci95_one_high"]
    cp_1135 = s02["survival_waterfalls_with_clopper_pearson"]["unified_deduplicated_twilight_lt25_unique_pdbs"]["ci95_one_high"]

    disp_floor = 1.1e-4
    # Pad 5-stage WS-04 <30% evaluated alignment waterfall (4390 -> 3954 -> 685 -> 2 -> 0 -> 0) to 6 stages matching WS-05 PDB stages
    wf04_6 = wf04_30 + [wf04_30[-1]]
    s_x = np.arange(6)
    s04_y = [max(w["rate"], disp_floor) for w in wf04_6]
    s04_hi = [w["ci95_one_high"] for w in wf04_6]

    # Unit-consistent WS-05 PDB structure waterfall (1393 -> 688 -> 438 -> 7 -> 0 -> 0; every stage in PDB structure units!)
    s05_y = [max(w["rate"], disp_floor) for w in wf05_pdb]
    s05_hi = [w["ci95_one_high"] for w in wf05_pdb]

    ax.plot(s_x, s04_y, marker="o", linewidth=2.0, color=PAL["navy"], label="WS-04 <30% Evaluated ($N=4,390$ Align.)")
    ax.fill_between(s_x, s04_y, s04_hi, color=PAL["navy"], alpha=0.14)
    ax.plot(s_x, s05_y, marker="s", linewidth=2.0, color=PAL["teal"], label="WS-05 Strict Cluster ($N=1,393$ PDBs)")
    ax.fill_between(s_x, s05_y, s05_hi, color=PAL["teal"], alpha=0.14)

    ax.axhline(cp_1135, color=PAL["amber"], linestyle="-.", linewidth=1.0,
               label=f"Dedup. $N=1,135$ PDBs 95% CP ($2.64\\times 10^{{-3}}$)")
    ax.axhline(cp_7712, color=PAL["crimson"], linestyle="--", linewidth=1.1,
               label=f"Unified <25% $N=7,712$ 95% CP ($3.88\\times 10^{{-4}}$)")
    ax.axhline(disp_floor, color=PAL["slate"], linestyle=":", linewidth=0.9, label="$k=0$ Log Display Floor")
    ax.set_yscale("log")
    ax.set_xticks(s_x)
    ax.set_xticklabels(["Initial\nCohort", "High-Conf /\nHolo PDBs", "Dyad /\nNon-Cofactor", "Motif /\nUS Phase-4", "Catalytic\nPocket/Cap", "All Gates\n($k=0$)"])
    ax.set_ylim(7e-5, 2.2)
    ax.set_ylabel("Unit-Consistent Survival Fraction (log scale)")
    ax.set_title("D. Unit-Consistent Waterfalls & 95% Credible Ceilings")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.4)

    out = FIG_DIR / "fig3_ws05_holo_expansion_and_four_wall_waterfall.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_fig4(p04: dict[str, Any], p05: dict[str, Any], kt03: dict[str, Any]) -> Path:
    """Figure 4: KT2 ROC/PR Discrimination & KT3 Global-vs-Local Decoupling / 4-Gate Speedup."""
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.8), constrained_layout=True)

    # Recompute exact ROC & PR curve coordinate arrays for WS-04 and Unified benchmark
    row_map = {r["id"]: r for r in p04["benchmark_3d_table"]}
    ws04_pairs = [
        ("PDB:3R3U", "C2_Cl_ctrl", 1),
        ("PDB:8SDC", "C2_Cl_ctrl", 1),
        ("PDB:3QYJ", "C2_Cl_ctrl", 1),
        ("PDB:3QYJ", "PFHxA", 1),
        ("PDB:3QYJ", "FTCA_6_2", 1),
        ("PDB:3QYJ", "PFOA", 1),
    ]
    seen = {(s, l) for s, l, _ in ws04_pairs}
    for r in p04["benchmark_3d_table"]:
        sid = r["id"]
        if r["seq_identity_pct"] < 30.0 or sid in ("PDB:3R3U", "PDB:4B9A", "PDB:6KXR", "AF:Q1JU72"):
            for lg in ("PFHxA", "FTCA_6_2", "PFOA"):
                if (sid, lg) not in seen:
                    ws04_pairs.append((sid, lg, 0))
                    seen.add((sid, lg))

    y04, glb04, loc04 = [], [], []
    for sid, lg, yt in ws04_pairs:
        r = row_map[sid]
        m = r[lg]
        triad_ok = 1.0 if r["asp_his_triad_intact"] else 0.0
        sl = triad_ok * (
            float(m["halide_cradle_donors"]) + float(m["cationic_coo_clamps"])
            - 0.8 * float(m["clash_heavy_2p5"]) - 0.1 * max(0.0, float(m["strain_kcal_mol"]) - 10.0)
        )
        y04.append(yt)
        glb04.append(float(r["tm_score"]))
        loc04.append(sl)
    y04_a, glb04_a, loc04_a = np.array(y04), np.array(glb04), np.array(loc04)

    kt2 = kt03["kt2_positive_control_and_roc_pr"]
    roc04_loc = kt2["ws04_catalytic_benchmark"]["local_composite_score"]["roc_auc"]
    roc04_glb = kt2["ws04_catalytic_benchmark"]["global_fold_score_only"]["roc_auc"]
    pr04_loc = kt2["ws04_catalytic_benchmark"]["local_composite_score"]["pr_auc"]
    pr04_glb = kt2["ws04_catalytic_benchmark"]["global_fold_score_only"]["pr_auc"]

    roc05_loc = kt2["ws05_active_site_benchmark_all"]["local_composite_score"]["roc_auc"]
    roc05_glb = kt2["ws05_active_site_benchmark_all"]["global_fold_score_only"]["roc_auc"]
    pr05_loc = kt2["ws05_active_site_benchmark_all"]["local_composite_score"]["pr_auc"]
    pr05_glb = kt2["ws05_active_site_benchmark_all"]["global_fold_score_only"]["pr_auc"]

    rocu_loc = kt2["unified_standardized_benchmark"]["local_composite_score"]["roc_auc"]
    rocu_glb = kt2["unified_standardized_benchmark"]["global_fold_score_only"]["roc_auc"]
    pru_loc = kt2["unified_standardized_benchmark"]["local_composite_score"]["pr_auc"]
    pru_glb = kt2["unified_standardized_benchmark"]["global_fold_score_only"]["pr_auc"]

    fpr04_l, tpr04_l, _ = roc_curve(y04_a, loc04_a)
    fpr04_g, tpr04_g, _ = roc_curve(y04_a, glb04_a)
    prec04_l, rec04_l, _ = precision_recall_curve(y04_a, loc04_a)
    prec04_g, rec04_g, _ = precision_recall_curve(y04_a, glb04_a)

    # Panel A: ROC Comparison + Summary Bar Inset / Curves
    ax = axes[0]
    clean_ax(ax, "both")
    ax.plot(fpr04_l, tpr04_l, color=PAL["navy"], linewidth=2.2, label=f"WS-04 Local Pocket Score (AUC = {roc04_loc:.3f})")
    ax.plot(fpr04_g, tpr04_g, color=PAL["sky"], linestyle="--", linewidth=1.8, label=f"WS-04 Global TM-Score Only (AUC = {roc04_glb:.3f})")
    ax.plot([0, 1], [0, 1], color=PAL["slate"], linestyle=":", linewidth=1.0, label="10k-Perm Random Null (Mean = 0.500)")

    rocu_dr_loc = kt2["unified_dereplicated_docked_only_benchmark"]["local_composite_score"]["roc_auc"]
    rocu_dr_glb = kt2["unified_dereplicated_docked_only_benchmark"]["global_fold_score_only"]["roc_auc"]
    ax.text(
        0.34, 0.27,
        f"Cross-Cohort ROC-AUC Summary (KT2):\n"
        f"- WS-04 ($n=6$ vs $72$): {roc04_loc:.3f} vs {roc04_glb:.3f}\n"
        f"- WS-05 ($n=9$ vs $22$): {roc05_loc:.3f} vs {roc05_glb:.3f}\n"
        f"- Unified ($n=15$ vs $94$): {rocu_loc:.3f} vs {rocu_glb:.3f}\n"
        f"- De-Rep. Docked ($n=6$ vs $45$): {rocu_dr_loc:.3f} vs {rocu_dr_glb:.3f}",
        fontsize=7.0, va="center", ha="left",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#F8FAFC", "ec": "#94A3B8", "lw": 0.8},
    )
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_title("A. Positive-Control ROC Discrimination (KT2)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    # Panel B: Precision--Recall AUC Collapse of Global-Only Ranking vs Local Scoring
    ax = axes[1]
    clean_ax(ax, "y")
    cohorts = ["WS-04\nCatalytic", "WS-05\nActive-Site", "WS-05 Docked/\nTransferred", "Unified\nBenchmark"]
    pr_locs = [
        pr04_loc,
        pr05_loc,
        kt2["ws05_active_site_benchmark_docked_transferred_only"]["local_composite_score"]["pr_auc"],
        pru_loc,
    ]
    pr_glbs = [
        pr04_glb,
        pr05_glb,
        kt2["ws05_active_site_benchmark_docked_transferred_only"]["global_fold_score_only"]["pr_auc"],
        pru_glb,
    ]
    xc = np.arange(len(cohorts))
    wc = 0.35
    b_loc = ax.bar(xc - wc / 2, pr_locs, width=wc, color=PAL["emerald"], label="Local Pocket + Electrostatic / PLIF", zorder=3)
    b_glb = ax.bar(xc + wc / 2, pr_glbs, width=wc, color=PAL["amber"], label="Global Fold Score Only (TM / Prob)", zorder=3)

    for rl, rg in zip(b_loc, b_glb):
        ax.text(rl.get_x() + rl.get_width() / 2, rl.get_height() + 0.02, f"{rl.get_height():.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PAL["emerald"])
        ax.text(rg.get_x() + rg.get_width() / 2, rg.get_height() + 0.02, f"{rg.get_height():.2f}", ha="center", va="bottom", fontsize=7.6, color=PAL["dark"])

    ax.set_xticks(xc)
    ax.set_xticklabels(cohorts)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Precision\u2013Recall AUC (Average Precision)")
    ax.set_title("B. Precision\u2013Recall Rescue Under Class Imbalance")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.1)

    # Panel C: KT3 Global-vs-Local MI Decoupling & Actionable 4-Gate Pre-Filter Funnel
    ax = axes[2]
    clean_ax(ax, "y")
    kt3 = kt03["kt3_global_local_decoupling_and_4gate_protocol"]
    pf = kt3["actionable_4gate_prefilter_benchmark"]
    stages_pf = ["Raw 3D\nAlignments", "Gate 1:\nMotif/Locus", "Gate 2:\nVol/PLIF", "Gate 3:\nL-BFGS-B", "Gate 4:\nPK/eNTRy"]
    counts_pf = [
        pf["n_input_alignments"],
        pf["after_gate1_motif_and_locus_filter"],
        pf["after_gate2_pocket_vol_and_plif_filter"],
        pf["after_gate3_lbfgsb_mmff94s_strain_filter_twilight_us_p4"],
        pf["after_gate4_human_pk_and_entry_filter"],
    ]
    plot_c = [max(0.25, float(c)) for c in counts_pf]
    xp = np.arange(len(stages_pf))
    bars_pf = ax.bar(xp, plot_c, width=0.54, color=[PAL["slate"], PAL["blue"], PAL["teal"], PAL["crimson"], PAL["crimson"]], zorder=3)

    for idx, (rect, raw_v) in enumerate(zip(bars_pf, counts_pf)):
        yv = rect.get_height()
        lbl_v = f"{raw_v}" if raw_v > 0 else "0"
        ax.text(rect.get_x() + rect.get_width() / 2, yv * 1.35, lbl_v, ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    dec04 = kt3["ws04_twilight_decoupling"]
    dec05 = kt3["ws05_twilight_decoupling"]
    ax.text(
        1.15, 2200,
        f"Global-vs-Local Decoupling (KT3):\n"
        f"- Joint Twilight Survival MI: 0.0000 bits\n"
        f"- WS-04 Bits vs Motif MI: {dec04['mi_bits_score_vs_full_motif']:.4f} bits\n"
        f"- WS-05 TM vs Holo MI: {dec05['mi_tm_vs_druglike_holo_bits']:.4f} bits\n"
        f"- Hierarchical 4-Gate Speedup: {pf['computational_speedup_factor']:.0f}x\n"
        f"  ({pf['gated_4stage_pipeline_ms']:.0f} ms vs {pf['estimated_bruteforce_8222_lbfgsb_ms']/1000:.0f} s brute-force)",
        fontsize=7.2, va="top", ha="left",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#FEFCE8", "ec": PAL["amber"], "lw": 0.8},
    )

    ax.set_yscale("log")
    ax.set_xticks(xp)
    ax.set_xticklabels(stages_pf)
    ax.set_ylim(0.15, 25000)
    ax.set_ylabel("Candidates Remaining (log scale)")
    ax.set_title("C. Global-Local Decoupling & 4-Gate Pre-Filter")

    out = FIG_DIR / "fig4_global_local_decoupling_and_roc_benchmark.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> int:
    apply_style()
    d01 = json.loads((HERE / "01_derive.json").read_text(encoding="utf-8"))
    s02 = json.loads((HERE / "02_solve.json").read_text(encoding="utf-8"))
    kt03 = json.loads((HERE / "03_kill_tests.json").read_text(encoding="utf-8"))
    p04 = json.loads((SBX04 / "probe_results.json").read_text(encoding="utf-8"))
    p05 = json.loads((SBX05 / "probe_results.json").read_text(encoding="utf-8"))

    f1 = build_fig1(d01, s02)
    f2 = build_fig2(p04, s02, kt03)
    f3 = build_fig3(s02)
    f4 = build_fig4(p04, p05, kt03)
    for fp in (f1, f2, f3, f4):
        print(f"[04_figures] Wrote {fp.relative_to(HERE)} ({fp.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
