#!/usr/bin/env python3
"""Stage 4 (04_figures.py): Generate Four Publication-Grade 300-DPI Figures for
Protocol-Locked Electrolyte MMPA, 3D Li+-Chelate Mechanics, 2D-vs-3D Kernel Cliff Rescue,
and Stereospecific PFAS-Free Candidate Screening.

All titles, legends, and annotations use journal-clean scientific nomenclature and
proper matplotlib mathtext ($...$) with zero internal lab/kill-test codes, zero
legend-over-point collisions, and zero hardcoded user paths.
"""

from __future__ import annotations

import csv
import importlib
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

d01 = importlib.import_module("01_derive")
s02 = importlib.import_module("02_solve")

PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "blue": "#2B6CB0",
    "sky": "#4A90D9",
    "amber": "#D97706",
    "crimson": "#C53030",
    "plum": "#6B46C1",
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
            "font.size": 9.3,
            "axes.titlesize": 10.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.3,
            "legend.fontsize": 7.8,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.linewidth": 0.9,
            "axes.edgecolor": "#334155",
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.8,
        }
    )


def clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.55, zorder=0)


def render_mol_png_array(smi: str, width: int = 440, height: int = 220) -> np.ndarray:
    mol = Chem.MolFromSmiles(smi)
    Chem.rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.0
    opts.padding = 0.08
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    png_bytes = drawer.GetDrawingText()
    return mpimg.imread(io.BytesIO(png_bytes), format="png")


def build_fig1(derive_res: dict[str, Any], y_1m: dict[str, float], desc_rows: dict[str, dict[str, str]]) -> Path:
    """Figure 1: Multi-paper protocol-confounder collapse vs. strict 1.0 M LiFSI SALI cliff landscape."""
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(12.6, 5.4), gridspec_kw={"width_ratios": [1.0, 1.48]}, layout="constrained"
    )

    p3 = derive_res["proposition3_protocol_confounder_vs_strict_cliffs"]
    categories = [
        "Multi-Paper Li||Cu\n(Unstratified)",
        "Multi-Paper Li||Cu\n(Protocol-Locked)",
        "Single-Lab Cu||LFP\n(1.0 M LiFSI, Soluble)",
    ]
    max_lce = [
        p3["kim2023_unstratified_max_abs_delta_lce"],
        p3["kim2023_strict_max_abs_delta_lce"],
        p3["ma2025_1M_soluble_max_abs_delta_lce20"],
    ]

    strata_rows = list(csv.DictReader((DATA_DIR / "curated_electrolyte_strata.csv").open(encoding="utf-8")))
    kim_u: dict[str, list[float]] = {}
    for r in strata_rows:
        if r["cohort"] == "Kim2023_EDB2_Li_Cu":
            kim_u.setdefault(r["solvent_smiles"], []).append(float(r["value"]))
    kim_u_mmps = d01.extract_mmp_pairs({k: float(np.mean(v)) for k, v in kim_u.items()})
    unstrat_cliffs = sum(1 for p in kim_u_mmps if p["abs_delta_y"] >= 0.50)

    x_pos = np.arange(len(categories))
    bars = ax_a.bar(
        x_pos,
        max_lce,
        width=0.54,
        color=[PALETTE["amber"], PALETTE["slate"], PALETTE["teal"]],
        edgecolor="#1E293B",
        linewidth=0.9,
        zorder=3,
    )
    ax_a.axhline(
        0.50,
        color=PALETTE["crimson"],
        linestyle="--",
        linewidth=1.2,
        zorder=2,
        label=r"Cliff threshold ($|\Delta\mathrm{LCE}| = 0.50$)",
    )
    ax_a.axhline(
        0.107,
        color="#475569",
        linestyle=":",
        linewidth=1.1,
        zorder=2,
        label=r"Replicate RMS SD ($0.107\ \mathrm{LCE}_{20}$)",
    )
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(categories, fontsize=8.4)
    ax_a.set_ylabel(r"Maximum Matched-Pair $|\Delta\mathrm{LCE}|$")
    ax_a.set_ylim(0, 1.54)
    ax_a.set_title("A. Formulation Confounder Collapse vs. Strict Survival")
    clean_spines(ax_a)

    bar_notes = [
        f"{max_lce[0]:.2f} LCE\n({unstrat_cliffs} illusory cliffs;\nsalt/J confounded)",
        f"{max_lce[1]:.2f} LCE\n(0 cliffs " + r"$\geq$" + " 0.50;\n100% collapsed)",
        f"{max_lce[2]:.2f} " + r"$\mathrm{LCE}_{20}$" + "\n(48 true cliffs;\n22 at 0% F)",
    ]
    for b, txt in zip(bars, bar_notes):
        ax_a.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + 0.03,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#0F172A",
        )
    ax_a.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.6)

    # Panel B: Soluble 1.0 M LiFSI SALI Cliff Landscape (zero legend-over-point overlap!)
    sol_lce = {s: float(-math.log10(1.0 - (v ** (1.0 / 20.0)))) for s, v in y_1m.items() if v > 0.02}
    sol_mmps = d01.extract_mmp_pairs(sol_lce)

    groups_plot = {
        r"Non-cliff pairs ($< 0.50\ \mathrm{LCE}_{20}$)": ([], [], [], PALETTE["light_slate"], 0.62),
        r"Fluorinated inductive cliffs ($\geq 0.50$)": ([], [], [], PALETTE["amber"], 0.86),
        r"Acetal / sulfonyl cleavage cliffs ($\geq 0.50$)": ([], [], [], PALETTE["crimson"], 0.86),
        r"Zero-fluorine (0% F) chelate/steric cliffs ($\geq 0.50$)": ([], [], [], PALETTE["teal"], 0.92),
    }
    keys_ordered = list(groups_plot.keys())

    for p in sol_mmps:
        sim = p["tanimoto_ecfp4"]
        ady = p["abs_delta_y"]
        sz = 22.0 + 34.0 * min(p["sali"], 3.5)
        r1 = desc_rows[p["mol_1"]]
        r2 = desc_rows[p["mol_2"]]
        nf1, nf2 = int(r1["n_f"]), int(r2["n_f"])
        is_cleave = (
            int(r1["k_top"]) == 1
            or int(r2["k_top"]) == 1
            or "S(=O)(=O)F" in p["mol_1"]
            or "S(=O)(=O)F" in p["mol_2"]
        )
        if ady < 0.50:
            g_key = keys_ordered[0]
        elif nf1 == 0 and nf2 == 0 and not is_cleave:
            g_key = keys_ordered[3]
        elif is_cleave:
            g_key = keys_ordered[2]
        else:
            g_key = keys_ordered[1]
        groups_plot[g_key][0].append(sim)
        groups_plot[g_key][1].append(ady)
        groups_plot[g_key][2].append(sz)

    for lbl, (xs, ys, szs, col, alph) in groups_plot.items():
        is_nc = "Non-cliff" in lbl
        ax_b.scatter(
            xs,
            ys,
            s=szs,
            c=col,
            alpha=alph,
            edgecolors="#94A3B8" if is_nc else "#1E293B",
            linewidths=0.65,
            label=lbl,
            zorder=2 if is_nc else 3,
        )

    ax_b.axhline(0.50, color=PALETTE["crimson"], linestyle="--", linewidth=1.15, zorder=2)
    ax_b.set_xlabel("ECFP4 Tanimoto Structural Similarity")
    ax_b.set_ylabel(r"Matched-Pair Magnitude $|\Delta\mathrm{LCE}_{20}|$")
    ax_b.set_xlim(0.18, 0.99)
    # Max data y is 1.123, and for x >= 0.72 max data y is 0.713: upper-right [0.73, 0.98] x [0.76, 1.28] is 100% point-free!
    ax_b.set_ylim(-0.04, 1.56)
    ax_b.set_title("B. Soluble 1.0 M LiFSI Single-Cut MMP & SALI Cliff Landscape (N = 196 Pairs)")
    clean_spines(ax_b)

    callouts = [
        (("COCCOCCOC", "CCOCCOCCOC"), r"Diglyme $\rightarrow$ Et-Diglyme" + "\n(+0.71, 0% F)", (0.74, 1.01)),
        (("CCCCOCCOC", "CCCCOCCCOC"), r"BuME $\rightarrow$ BuMP ($5\rightarrow 6$ ring)" + "\n(+0.69, 0% F)", (0.74, 0.80)),
        (("CCCCOCCCOC", "CCCCOCCOCCCC"), r"BuMP vs. $\mathrm{Bu_2}$-Glyme" + "\n(+0.85, 0% F)", (0.58, 1.15)),
        (("COCCCCOCC(F)(F)F", "COCCOCOCC(F)(F)F"), r"$\mathrm{CH_2}\rightarrow\mathrm{O}$ Acetal Cleavage" + "\n(-0.97, iso-F3)", (0.28, 1.17)),
    ]
    for (m1, m2), text_lbl, xy_text in callouts:
        match = next((p for p in sol_mmps if {p["mol_1"], p["mol_2"]} == {m1, m2}), None)
        if match is not None:
            ax_b.annotate(
                text_lbl,
                xy=(match["tanimoto_ecfp4"], match["abs_delta_y"]),
                xytext=xy_text,
                fontsize=7.4,
                fontweight="bold",
                color="#0F172A",
                bbox={"boxstyle": "round,pad=0.20", "fc": "white", "ec": "#94A3B8", "alpha": 0.93},
                arrowprops={"arrowstyle": "->", "color": "#334155", "lw": 0.85},
                zorder=5,
            )

    ax_b.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.3)
    out_path = FIG_DIR / "fig1_confounder_collapse_and_sali_landscape.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_fig2(
    solve_res: dict[str, Any],
    kt_res: dict[str, Any],
    y_1m: dict[str, float],
    desc_rows: dict[str, dict[str, str]],
) -> Path:
    """Figure 2: 3D [Li(solvent)]+ chelate ring-expansion mechanism & node-disjoint trajectories."""
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(14.2, 5.0), layout="constrained")

    classes = [
        ("P1_acetal_4ring", "4-Ring\nAcetal\n" + r"($k_{\mathrm{top}}=1$)", PALETTE["crimson"]),
        ("P2_glyme_5ring", "5-Ring\n1,2-Glyme\n" + r"($k_{\mathrm{top}}=2$)", PALETTE["amber"]),
        ("P3_13diether_6ring", "6-Ring\n1,3-Diether\n" + r"($k_{\mathrm{top}}=3$)", PALETTE["teal"]),
        ("P4plus_wide_diether", r"$\geq$7-Ring" + "\nWide Diether\n" + r"($k_{\mathrm{top}}\geq 4$)", PALETTE["blue"]),
    ]
    rng = np.random.default_rng(42)
    for idx_c, (ckey, clbl, col) in enumerate(classes):
        vals = [y_1m[s] for s in sorted(y_1m) if desc_rows[s]["partition_class"] == ckey]
        ax_a.boxplot(
            [vals],
            positions=[idx_c],
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#0F172A", "linewidth": 1.6},
            boxprops={"facecolor": col, "alpha": 0.30, "edgecolor": col, "linewidth": 1.2},
            whiskerprops={"color": col, "linewidth": 1.1},
            capprops={"color": col, "linewidth": 1.1},
        )
        jitter = rng.uniform(-0.13, 0.13, size=len(vals))
        ax_a.scatter(
            np.full(len(vals), idx_c) + jitter,
            vals,
            c=col,
            s=34,
            alpha=0.88,
            edgecolors="#1E293B",
            linewidths=0.55,
            zorder=4,
        )
        ax_a.scatter(
            [idx_c], [np.mean(vals)], marker="D", s=46, c="white", edgecolors="#0F172A", linewidths=1.2, zorder=5
        )

    ax_a.set_xticks(range(len(classes)))
    ax_a.set_xticklabels([c[1] for c in classes], fontsize=8.1)
    ax_a.set_ylabel(r"20-Cycle Retention $C_{\mathrm{norm},20}$ (1.0 M LiFSI)")
    ax_a.set_ylim(-0.04, 1.04)
    ax_a.set_title(r"A. Topological $\mathrm{Li}^+$-Metallacycle Partition")
    hyps = {h["id"]: h["bh_fdr_q"] for h in kt_res["kt1_multi_cohort_and_fdr"]["mechanistic_hypotheses_bh_fdr"]}
    ax_a.text(
        0.03,
        0.96,
        f"6-Ring vs. 4-Ring: BH q = {hyps['H1_6ring_vs_4ring_acetal_molecules']:.4f}\n"
        f"0% F 6-Ring (n=4) vs. 0% F 5-Ring (n=17): q = {hyps['H2_symmetric_0pctF_6ring_vs_5ring_molecules']:.4f}",
        transform=ax_a.transAxes,
        va="top",
        ha="left",
        fontsize=7.3,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": PALETTE["teal"], "alpha": 0.94},
    )
    clean_spines(ax_a)

    # Panel B: 3D [Li(solvent)]+ Bite Angle vs Heuristic Chelation Reorganization Score S_reorg^chel
    diethers = [
        s
        for s in sorted(y_1m)
        if int(desc_rows[s]["n_o_ethereal"]) >= 2
        and int(desc_rows[s]["is_bidentate_feasible"]) == 1
        and not Chem.MolFromSmiles(s).HasSubstructMatch(s02.SMARTS_REACTIVE_LEAVE)
        and not Chem.MolFromSmiles(s).HasSubstructMatch(s02.SMARTS_SILYL_BORATE)
        and not Chem.MolFromSmiles(s).HasSubstructMatch(s02.SMARTS_SULFONYL_F)
        and not Chem.MolFromSmiles(s).HasSubstructMatch(s02.SMARTS_AMINE_THIO)
    ]
    bites = [float(desc_rows[s]["chel_bite_deg"]) for s in diethers]
    s_reorg = [float(desc_rows[s]["chel_eff_dg_kcal"]) for s in diethers]
    crs = [y_1m[s] for s in diethers]

    sc_plot = ax_b.scatter(
        bites,
        s_reorg,
        c=crs,
        cmap="viridis",
        vmin=0.0,
        vmax=0.82,
        s=56,
        edgecolors="#1E293B",
        linewidths=0.65,
        zorder=4,
    )
    cbar = fig.colorbar(sc_plot, ax=ax_b, pad=0.02, fraction=0.048)
    cbar.set_label(r"Experimental $C_{\mathrm{norm},20}$", fontsize=8.3)

    ax_b.axvspan(65, 74, color=PALETTE["crimson"], alpha=0.08, zorder=1)
    ax_b.axvspan(94.0, 100.5, color=PALETTE["teal"], alpha=0.10, zorder=1)
    ax_b.axvspan(100.5, 109.8, color=PALETTE["blue"], alpha=0.06, zorder=1)
    ax_b.text(
        69.5, 12.1, "4-Ring Acetal\nCleavage", fontsize=7.2, color=PALETTE["crimson"], ha="center", fontweight="bold"
    )
    ax_b.text(
        83.5,
        12.1,
        "Low-Strain 5-Ring\nSSIP Trap",
        fontsize=7.2,
        color=PALETTE["amber"],
        ha="center",
        fontweight="bold",
    )
    ax_b.text(
        97.25, 12.1, "6-Ring CIP/AGG\nSweet Spot", fontsize=7.0, color=PALETTE["teal"], ha="center", fontweight="bold"
    )
    ax_b.text(
        105.2, 12.1, r"$\geq$7-Ring" + "\nTurnover", fontsize=7.0, color=PALETTE["blue"], ha="center", fontweight="bold"
    )

    for smi_lbl, nm_lbl, tx, ty in [
        ("COCCOC", "DME (0.32)", 74.8, 5.2),
        ("COCCOCCOC", "Diglyme (0.11)", 74.5, 0.9),
        ("COCCCOC", "1,3-DMP (0.75)", 82.0, 9.2),
        ("CCCCOCCCOC", "BuMP (0.78)", 82.0, 7.3),
    ]:
        if smi_lbl in desc_rows:
            bx = float(desc_rows[smi_lbl]["chel_bite_deg"])
            gy = float(desc_rows[smi_lbl]["chel_eff_dg_kcal"])
            ax_b.annotate(
                nm_lbl,
                xy=(bx, gy),
                xytext=(tx, ty),
                fontsize=7.3,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "#CBD5E1", "alpha": 0.92},
                arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#334155"},
                zorder=6,
            )

    ax_b.set_xlabel(r"3D $[\mathrm{Li(solvent)}]^+$ Bite Angle $\theta_{\mathrm{bite}}$ (deg)")
    ax_b.set_ylabel(r"Heuristic Chelation Score $S_{\mathrm{reorg}}^{\mathrm{chel}}$ (kcal/mol)")
    ax_b.set_xlim(64, 110)
    ax_b.set_ylim(-0.3, 13.5)
    ax_b.set_title(r"B. 3D $[\mathrm{Li(solvent)}]^+$ Bite Angle & Reorg. Score")
    clean_spines(ax_b)

    # Panel C: Single-Cut MMP Ring-Expansion Pairs, 2-Cut Triether Homolog & 1M->2M Cross-Molarity Trajectory
    trajs = kt_res["kt1_multi_cohort_and_fdr"]["paired_ring_expansion_trajectories"]
    short_names = [
        r"DME $\rightarrow$ 1,3-DMP (1-cut, 0% F)",
        r"BuME $\rightarrow$ BuMP (1-cut, 0% F)",
        r"F4-DEE $\rightarrow$ F4-DMP (1-cut)",
        r"Et-Diglyme $\rightarrow$ EtMe-1,4-B (1-cut, 0% F)",
        r"Diglyme $\rightarrow$ Diprop-Triether (2-cut, 0% F)",
    ]
    cols_c = [PALETTE["teal"], PALETTE["navy"], PALETTE["amber"], PALETTE["emerald"], PALETTE["blue"]]
    lstyles_c = ["-", "-", "-", "-", ":"]
    for tr_row, snm, c_line, ls_c in zip(trajs, short_names, cols_c, lstyles_c):
        ax_c.plot(
            [0, 1],
            [tr_row["cr20_before"], tr_row["cr20_after"]],
            marker="o",
            markersize=6.4,
            linewidth=1.9,
            linestyle=ls_c,
            color=c_line,
            label=f"{snm} (+{tr_row['delta_cr20']:.2f})",
            zorder=4,
        )

    dme_1m = y_1m["COCCOC"]
    dme_2m = kt_res["kt1_multi_cohort_and_fdr"]["cross_molarity_1M_vs_2M_LiFSI"]["all_2M_solvents"]["COCCOC"]
    ax_c.plot(
        [0, 1],
        [dme_1m, dme_2m],
        marker="s",
        markersize=6.0,
        linewidth=1.7,
        linestyle="--",
        color="#334155",
        label=r"DME: 1 M $\rightarrow$ 2 M LiFSI" + f" (+{dme_2m - dme_1m:.2f})",
        zorder=3,
    )

    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["5-Ring Glyme\n(1.0 M LiFSI)", "6/7-Ring Expanded\n(or 2.0 M LiFSI)"], fontsize=8.5)
    ax_c.set_xlim(-0.18, 1.18)
    ax_c.set_ylim(0.02, 0.96)
    ax_c.set_ylabel(r"20-Cycle Capacity Retention $C_{\mathrm{norm},20}$")
    ax_c.set_title("C. Homologous Ring Expansion & 2 M Rescue")
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.2)
    clean_spines(ax_c)

    out_path = FIG_DIR / "fig2_3d_li_chelate_ring_expansion_mechanism.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_fig3(solve_res: dict[str, Any]) -> Path:
    """Figure 3: QSAR cliff blind spot, 2D-topology vs 3D-chelate ablation, kernel rescue & attribution."""
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(15.4, 5.2), gridspec_kw={"width_ratios": [1.32, 1.18, 1.12]}, layout="constrained"
    )

    model_keys = [
        ("M2_ECFP4_2D_RidgeCV", "ECFP4\nRidge"),
        ("M2c_Hybrid_Standard2D", "Hybrid\nStd-2D"),
        ("M3b_ECFP4_2D_HistGBDT", "ECFP4\nGBDT"),
        ("M4_PureChelateTopo", "Pure\nChelate"),
        ("M4a_Chelate2D_Topology_Ablation", "2D-Topo\n+Reac"),
        ("M4_Chelate3D_Physics_Hybrid", "3D-Chelate\nHybrid"),
        ("M5_Pairwise_MMP_Kernel_Transfer", "Pairwise\nMMP-Kernel"),
    ]

    bm_scaff = solve_res["ml_cliff_rescue_benchmark"]["bemis_murcko_scaffold"]["models"]
    bm_butina = solve_res["ml_cliff_rescue_benchmark"]["butina_cluster_0p4"]["models"]

    x = np.arange(len(model_keys))
    w = 0.19
    sc_cl = [bm_scaff[k]["rmse_cliff"] for k, _ in model_keys]
    sc_nc = [bm_scaff[k]["rmse_noncliff"] for k, _ in model_keys]
    bu_cl = [bm_butina[k]["rmse_cliff"] for k, _ in model_keys]
    bu_nc = [bm_butina[k]["rmse_noncliff"] for k, _ in model_keys]

    ax_a.bar(
        x - 1.5 * w,
        sc_cl,
        width=w,
        color=PALETTE["crimson"],
        edgecolor="#1E293B",
        linewidth=0.6,
        label="Scaffold CV: Cliff RMSE",
        zorder=3,
    )
    ax_a.bar(
        x - 0.5 * w,
        sc_nc,
        width=w,
        color="#FCA5A5",
        edgecolor="#1E293B",
        linewidth=0.6,
        label="Scaffold CV: Non-Cliff RMSE",
        zorder=3,
    )
    ax_a.bar(
        x + 0.5 * w,
        bu_cl,
        width=w,
        color=PALETTE["navy"],
        edgecolor="#1E293B",
        linewidth=0.6,
        label="Butina CV: Cliff RMSE",
        zorder=3,
    )
    ax_a.bar(
        x + 1.5 * w,
        bu_nc,
        width=w,
        color=PALETTE["sky"],
        edgecolor="#1E293B",
        linewidth=0.6,
        label="Butina CV: Non-Cliff RMSE",
        zorder=3,
    )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in model_keys], fontsize=7.6)
    ax_a.set_ylabel(r"Out-of-Fold Prediction RMSE ($C_{\mathrm{norm},20}$)")
    ax_a.set_ylim(0.0, 0.48)
    ax_a.set_title("A. Cliff Blind Spot & 2D-Topo vs. 3D Rescue")
    ax_a.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=7.1)
    clean_spines(ax_a)

    # Panel B: Directional Sign Accuracy (%) & OOF R^2 vs Exact Nested-CV M4 Y-Scrambled Null
    sign_butina = [bm_butina[k]["cliff_pair_sign_accuracy_pct"] for k, _ in model_keys]
    r2_butina = [bm_butina[k]["r2_oof"] for k, _ in model_keys]
    null_info = solve_res["y_scrambled_exact_pipeline_null_control"]
    null_sign = null_info["m4_3d_mean_cliff_sign_accuracy_pct"]
    n_perm = int(null_info["n_permutations"])

    colors_b = [
        PALETTE["amber"],
        PALETTE["slate"],
        PALETTE["amber"],
        PALETTE["sky"],
        PALETTE["blue"],
        PALETTE["teal"],
        PALETTE["emerald"],
    ]
    bars_b = ax_b.bar(x, sign_butina, width=0.52, color=colors_b, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax_b.axhline(
        null_sign,
        color=PALETTE["crimson"],
        linestyle="--",
        linewidth=1.2,
        label=f"Exact {n_perm}-Perm Nested M4 Null ({null_sign:.1f}%)",
        zorder=2,
    )
    for idx_b, (b, r2v, sgv) in enumerate(zip(bars_b, r2_butina, sign_butina)):
        near_null = (null_sign - 7.5) <= sgv <= (null_sign + 3.0)
        y_lbl = (null_sign + 2.2) if near_null else (b.get_height() + 1.6)
        ax_b.text(
            b.get_x() + b.get_width() / 2.0,
            y_lbl,
            f"{sgv:.1f}%\n" + f"$R^2$={r2v:+.2f}",
            ha="center",
            va="bottom",
            fontsize=6.6,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "none", "alpha": 0.90} if near_null else None,
            zorder=5,
        )
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([lbl for _, lbl in model_keys], fontsize=7.6)
    ax_b.set_ylabel("Pairwise Cliff Sign Accuracy (%) [Butina CV]")
    ax_b.set_ylim(0, 96)
    ax_b.set_title("B. Cliff Sign Accuracy & OOF $R^2$ vs. Null")
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.4)
    clean_spines(ax_b)

    # Panel C: Top 10 Interpretable Standardized Physics Feature Coefficients
    betas_raw = solve_res["interpretable_standardized_physics_betas"][:10][::-1]
    pretty_map = {
        "has_reactive_leaving_or_ester": "Reactive Leaving / Ester Group",
        "is_substituted_labile_acetal": "Substituted Labile Acetal/Ketal",
        "is_k3_13diether": r"6-Ring 1,3-Diether ($k_{\mathrm{top}}=3$)",
        "is_k1_acetal": r"4-Ring Acetal/Formal ($k_{\mathrm{top}}=1$)",
        "is_k4plus_wide": r"Wide Diether ($k_{\mathrm{top}}\geq 4$)",
        "is_k2_glyme": r"5-Ring 1,2-Glyme ($k_{\mathrm{top}}=2$)",
        "solvation_oc_window_potential": "O:C Solvation Window Potential",
        "cip_chelate_reorg_window_potential": r"3D CIP $S_{\mathrm{reorg}}^{\mathrm{chel}}$ Window",
        "is_geminal_acetal_ketal": "Geminal Acetal/Ketal (4-Ring)",
        "n_unshielded_methoxy_glyme_ends": r"Unshielded $\mathrm{MeO\text{-}C_2H_4\text{-}O}$ Ends",
        "wt_pct_F": "Fluorine Content (wt% F)",
        "li_coordination_Vbur_3p5A_pct": r"3D $\mathrm{Li}^+$ Buried Volume ($\%V_{\mathrm{bur}}$)",
        "normalized_bite_expansion": r"3D Bite Angle $\theta_{\mathrm{bite}}$ Expansion",
        "li_chelate_ligand_strain_kcal": "3D Ligand Pinch Strain",
        "li_chelate_reorg_score_kcal": r"3D Chelation Score $S_{\mathrm{reorg}}^{\mathrm{chel}}$",
        "k_top_spacer_norm": r"2D Spacer $k_{\mathrm{top}}$",
        "is_bidentate_chelate_feasible": "Bidentate Chelate Feasibility",
        "has_amine_or_thioether": "Amine / Thioether Group",
        "has_silyl_or_borate": "Silyl / Borate Linkage",
        "cLogP": "Lipophilicity (cLogP)",
        "rotatable_bonds": "Rotatable Bond Count",
        "mean_gasteiger_q_O": r"Ethereal Oxygen Charge $q_{\mathrm{O}}$",
        "min_gasteiger_q_O": r"Minimum Oxygen Charge $q_{\mathrm{O,min}}$",
        "eth_o_to_c_ratio": r"Ethereal $N_{\mathrm{O,eth}}/N_{\mathrm{C}}$ Ratio",
        "n_o_ethereal": r"Ethereal Oxygen Count $N_{\mathrm{O}}$",
        "free_min_OO_dist_A": r"Free Conformer $d_{\min}(\mathrm{O}\cdots\mathrm{O})$",
        "free_boltzmann_OO_dist_A": r"300 K Boltzmann $\langle d(\mathrm{O}\cdots\mathrm{O})\rangle$",
        "is_sulfonyl_fluoride": "Sulfonyl Fluoride Motif",
    }
    b_labels = [pretty_map.get(d["feature"], d["feature"]) for d in betas_raw]
    b_vals = [d["mean_standardized_beta"] for d in betas_raw]
    b_cols = [PALETTE["teal"] if v > 0 else PALETTE["crimson"] for v in b_vals]

    y_pos = np.arange(len(b_labels))
    ax_c.barh(y_pos, b_vals, height=0.62, color=b_cols, edgecolor="#1E293B", linewidth=0.7, zorder=3)
    ax_c.axvline(0.0, color="#334155", linewidth=0.9, zorder=2)
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(b_labels, fontsize=7.9)
    ax_c.set_xlabel(r"Standardized Regression Coefficient ($\beta$)")
    ax_c.set_title("C. Interpretable Feature Attribution")
    clean_spines(ax_c)

    out_path = FIG_DIR / "fig3_qsar_cliff_blindspot_and_3d_kernel_rescue.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_fig4(
    dossier: dict[str, Any],
    y_1m: dict[str, float],
    desc_rows: dict[str, dict[str, str]],
) -> Path:
    """Figure 4: Ethereal O:C solubility boundary, LOO-calibrated Tb vs retention Pareto frontier,
    and ACS-style 2D chemical structures of the Top 2 stereospecific PFAS-free designs."""
    fig = plt.figure(figsize=(14.5, 5.8), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.22, 1.38, 1.05], height_ratios=[1.0, 1.0])
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[:, 1])
    ax_s1 = fig.add_subplot(gs[0, 2])
    ax_s2 = fig.add_subplot(gs[1, 2])

    top8 = dossier["top_8_candidates"]

    exp_f0_clean_x, exp_f0_clean_y = [], []
    exp_fpos_x, exp_fpos_y = [], []
    exp_reac_x, exp_reac_y = [], []

    for s, cr in y_1m.items():
        r = desc_rows[s]
        oc = float(r["eth_o_to_c_ratio"])
        nf = int(r["n_f"])
        mol = Chem.MolFromSmiles(s)
        is_bad = (
            int(r["k_top"]) == 1
            or mol.HasSubstructMatch(s02.SMARTS_REACTIVE_LEAVE)
            or mol.HasSubstructMatch(s02.SMARTS_AMINE_THIO)
            or mol.HasSubstructMatch(s02.SMARTS_SILYL_BORATE)
            or mol.HasSubstructMatch(s02.SMARTS_SULFONYL_F)
        )
        if is_bad:
            exp_reac_x.append(oc)
            exp_reac_y.append(cr)
        elif nf > 0:
            exp_fpos_x.append(oc)
            exp_fpos_y.append(cr)
        else:
            exp_f0_clean_x.append(oc)
            exp_f0_clean_y.append(cr)

    ax_a.axvspan(
        0.22,
        0.40,
        color=PALETTE["teal"],
        alpha=0.10,
        zorder=1,
        label=r"Target 0% F Window ($0.22 \leq N_{\mathrm{O}}/N_{\mathrm{C}} \leq 0.40$)",
    )
    ax_a.scatter(
        exp_reac_x,
        exp_reac_y,
        c=PALETTE["light_slate"],
        marker="x",
        s=36,
        label="Experimental: Labile Acetal / Reactive",
        zorder=2,
    )
    ax_a.scatter(
        exp_fpos_x,
        exp_fpos_y,
        c=PALETTE["amber"],
        alpha=0.78,
        s=42,
        edgecolors="#1E293B",
        linewidths=0.5,
        label="Experimental: Fluorinated Solvents",
        zorder=3,
    )
    ax_a.scatter(
        exp_f0_clean_x,
        exp_f0_clean_y,
        c=PALETTE["blue"],
        alpha=0.88,
        s=48,
        edgecolors="#1E293B",
        linewidths=0.6,
        label="Experimental: 0% F Stable Ethers",
        zorder=4,
    )

    cand_ocs = [c["o_to_c_ratio"] for c in top8]
    cand_prs = [c["pred_cr20_full_ens"] for c in top8]
    ax_a.scatter(
        cand_ocs,
        cand_prs,
        c=PALETTE["emerald"],
        marker="*",
        s=155,
        edgecolors="#0F172A",
        linewidths=0.8,
        label="Top 8 0% F Candidates (Unseen in Ma/Kim)",
        zorder=6,
    )

    ax_a.annotate(
        "O/C = 0: Salt\nInsoluble (0.00)",
        xy=(0.0, 0.0),
        xytext=(0.02, 0.13),
        fontsize=7.3,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "lw": 0.8},
    )
    ax_a.annotate(
        r"$\mathrm{C_{10}}$ Dipentyl Ether" + "\n(O/C = 0.10, 0.055)",
        xy=(0.10, y_1m["CCCCCOCCCCC"]),
        xytext=(0.01, 0.27),
        fontsize=7.2,
        arrowprops={"arrowstyle": "->", "lw": 0.8},
    )
    ax_a.annotate(
        r"$\mathrm{C_{10}}\ \mathrm{Bu_2}$-Glyme" + "\n(O/C = 0.20, 0.154)",
        xy=(0.20, y_1m["CCCCOCCOCCCC"]),
        xytext=(0.05, 0.46),
        fontsize=7.2,
        arrowprops={"arrowstyle": "->", "lw": 0.8},
    )
    ax_a.annotate(
        "DME SSIP Trap\n(O/C = 0.50, 0.324)",
        xy=(0.50, y_1m["COCCOC"]),
        xytext=(0.35, 0.17),
        fontsize=7.2,
        arrowprops={"arrowstyle": "->", "lw": 0.8},
    )

    ax_a.set_xlabel(r"Ethereal Oxygen-to-Carbon Ratio ($N_{\mathrm{O,eth}} / N_{\mathrm{C}}$)")
    ax_a.set_ylabel(r"20-Cycle Retention $C_{\mathrm{norm},20}$ (1.0 M LiFSI)")
    ax_a.set_xlim(-0.03, 0.55)
    # Max data y is 0.8276; extending ylim to 1.20 puts the legend cleanly in [0.89, 1.19] with ZERO point overlap!
    ax_a.set_ylim(-0.04, 1.20)
    ax_a.set_title("A. Solvation Stoichiometry & Solubility Boundaries")
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.1)
    clean_spines(ax_a)

    # Panel B: LOO-Calibrated vs Experimental Boiling Point Pareto Map + 95% Cluster-Bootstrap CIs
    ax_b.axvline(
        110.0,
        color=PALETTE["crimson"],
        linestyle="--",
        linewidth=1.2,
        zorder=2,
        label=r"Volatility Safety Floor ($T_b \geq 110\ ^\circ\mathrm{C}$)",
    )
    bench_pts = [
        ("DME (exp)", 84.5, y_1m["COCCOC"], PALETTE["crimson"], (88.0, 0.23)),
        ("1,3-DMP (exp)", 105.5, y_1m["COCCCOC"], PALETTE["amber"], (92.0, 0.69)),
        ("CPME (exp)", 106.0, y_1m["COC1CCCC1"], PALETTE["amber"], (93.0, 0.86)),
        ("DEE (exp)", 121.0, y_1m["CCOCCOCC"], PALETTE["blue"], (121.0, 0.88)),
        ("Diglyme (exp)", 162.0, y_1m["COCCOCCOC"], PALETTE["slate"], (164.0, 0.20)),
    ]
    for idx_bm, (b_nm, b_tb, b_cr, b_col, b_xy) in enumerate(bench_pts):
        ax_b.scatter(
            [b_tb],
            [b_cr],
            c=b_col,
            marker="o",
            s=54,
            edgecolors="#1E293B",
            linewidths=0.7,
            label=r"Experimental benchmarks (NIST $T_b$)" if idx_bm == 3 else None,
            zorder=4,
        )
        ax_b.annotate(
            b_nm,
            xy=(b_tb, b_cr),
            xytext=b_xy,
            fontsize=7.0,
            ha="center",
            arrowprops={"arrowstyle": "->", "lw": 0.65, "color": "#475569"},
        )

    # Assign radially separated, non-crossing label slots around each boiling-point cluster:
    # - Tb ~ 118 C (#1): straight below at (104.0, 0.34)
    # - Tb ~ 143.5 C (#2, #3, #5): #2 straight above at (133.0, 0.87); #3 below-left at (126.0, 0.22); #5 below-right at (141.0, 0.31)
    # - Tb ~ 170 C (#4, #6, #7): above-right at (174.0, 0.94 / 0.86 / 0.78)
    # - Tb ~ 195.5 C (#8): right at (202.0, 0.58)
    left_cands = sorted([c for c in top8 if c["calibrated_bp_C"] < 152.0], key=lambda d: d["pred_cr20_full_ens"], reverse=True)
    mid_cands = sorted([c for c in top8 if 152.0 <= c["calibrated_bp_C"] < 185.0], key=lambda d: d["pred_cr20_full_ens"], reverse=True)
    far_cands = sorted([c for c in top8 if c["calibrated_bp_C"] >= 185.0], key=lambda d: d["pred_cr20_full_ens"], reverse=True)
    slot_map: dict[int, tuple[float, float]] = {}
    left_fixed_slots = [(98.0, 0.35), (132.0, 0.86), (118.0, 0.21), (141.0, 0.31)]
    for idx_lc, c_item in enumerate(left_cands):
        slot_map[c_item["rank"]] = left_fixed_slots[idx_lc] if idx_lc < len(left_fixed_slots) else (112.0, 0.14)
    for c_item, my in zip(mid_cands, np.linspace(0.94, 0.78, max(1, len(mid_cands)))):
        slot_map[c_item["rank"]] = (174.0, float(my))
    for c_item, fy in zip(far_cands, np.linspace(0.58, 0.46, max(1, len(far_cands)))):
        slot_map[c_item["rank"]] = (202.0, float(fy))

    has_methine_plotted = False
    has_primary_plotted = False
    for c in top8:
        tb = c["calibrated_bp_C"]
        pm = c["pred_cr20_full_ens"]
        lo = max(0.0, pm - c["pred_cr20_mean_ci95_low"])
        hi = max(0.0, c["pred_cr20_mean_ci95_high"] - pm)
        is_methine = bool(c["alpha_methine_peroxide_risk"])
        mk = "D" if is_methine else "*"
        msz = 7.5 if is_methine else 11.5
        mcol = PALETTE["teal"] if is_methine else PALETTE["emerald"]
        ax_b.errorbar(
            [tb],
            [pm],
            yerr=[[lo], [hi]],
            fmt=mk,
            markersize=msz,
            color=mcol,
            ecolor=mcol,
            elinewidth=1.0,
            capsize=2.8,
            markeredgecolor="#0F172A",
            markeredgewidth=0.7,
            zorder=5,
        )
        if is_methine and not has_methine_plotted:
            ax_b.scatter(
                [],
                [],
                c=PALETTE["teal"],
                marker="D",
                s=55,
                edgecolors="#0F172A",
                label=r"0% F unseen in Ma/Kim ($\alpha$-methine, LOO $T_{b,\mathrm{cal}}$)",
            )
            has_methine_plotted = True
        elif (not is_methine) and (not has_primary_plotted):
            ax_b.scatter(
                [],
                [],
                c=PALETTE["emerald"],
                marker="*",
                s=130,
                edgecolors="#0F172A",
                label=r"0% F unseen in Ma/Kim (LOO $T_{b,\mathrm{cal}}$, 95% mean CI)",
            )
            has_primary_plotted = True

        lx, ly = slot_map[c["rank"]]
        ax_b.annotate(
            f"#{c['rank']} CID {c['pubchem_cid']}",
            xy=(tb, pm),
            xytext=(lx, ly),
            fontsize=6.9,
            fontweight="bold",
            color="#064E3B",
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "#A7F3D0", "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "lw": 0.65, "color": mcol},
            zorder=6,
        )

    ax_b.set_xlabel(r"Normal Boiling Point $T_b$ ($^\circ\mathrm{C}$, NIST Exp. or LOO-Calibrated)")
    ax_b.set_ylabel(r"Experimental or Full-Ensemble $C_{\mathrm{norm},20}$ (1.0 M LiFSI)")
    ax_b.set_xlim(75, 236)
    ax_b.set_ylim(-0.02, 1.16)
    ax_b.set_title("B. Volatility Safety vs. Retention Pareto Map")
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.9)
    clean_spines(ax_b)

    # Right column: Crisp ACS 2D depictions of Top 2 Stereospecific PFAS-Free Candidates (Unseen in Ma/Kim)
    for ax_s, cand_row in [(ax_s1, top8[0]), (ax_s2, top8[1])]:
        img_arr = render_mol_png_array(cand_row["canonical_smiles"], width=440, height=220)
        ax_s.imshow(img_arr)
        ax_s.set_xticks([])
        ax_s.set_yticks([])
        for sp_side in ax_s.spines.values():
            sp_side.set_edgecolor("#CBD5E1")
            sp_side.set_linewidth(1.0)
        ax_s.set_title(
            f"#{cand_row['rank']}: {cand_row['iupac_name']} (CID {cand_row['pubchem_cid']})\n"
            f"{cand_row['r_chel_ring_size']}-Ring | Ens = {cand_row['pred_cr20_full_ens']:.2f} | "
            + r"$T_{b,\mathrm{cal}}$"
            + f" = {cand_row['calibrated_bp_C']:.0f}"
            + r"$^\circ\mathrm{C}$ | $T_{\mathrm{flash}}$"
            + f" = {cand_row['est_closed_cup_flash_point_C']:.0f}"
            + r"$^\circ\mathrm{C}$",
            fontsize=7.4,
            pad=5,
        )

    out_path = FIG_DIR / "fig4_solubility_window_and_pfas_free_candidates.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> int:
    apply_journal_style()
    derive_res = json.loads((HERE / "01_derive.json").read_text(encoding="utf-8"))
    solve_res = json.loads((HERE / "02_solve.json").read_text(encoding="utf-8"))
    kt_res = json.loads((HERE / "03_kill_tests.json").read_text(encoding="utf-8"))
    dossier = json.loads((HERE / "pfas_free_candidate_dossier.json").read_text(encoding="utf-8"))

    desc_rows = {
        r["smiles"]: r
        for r in csv.DictReader((DATA_DIR / "solvent_3d_chelate_descriptors.csv").open(encoding="utf-8"))
    }
    y_1m = {
        s: float(desc_rows[s]["cr20_1M_LiFSI"])
        for s in desc_rows
        if desc_rows[s]["cr20_1M_LiFSI"] != ""
    }

    f1 = build_fig1(derive_res, y_1m, desc_rows)
    f2 = build_fig2(solve_res, kt_res, y_1m, desc_rows)
    f3 = build_fig3(solve_res)
    f4 = build_fig4(dossier, y_1m, desc_rows)

    for fp in (f1, f2, f3, f4):
        print(f"[04_figures] Saved {fp.name} ({fp.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
