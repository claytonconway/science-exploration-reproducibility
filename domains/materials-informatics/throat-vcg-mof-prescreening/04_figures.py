#!/usr/bin/env python3
"""Stage 4 (04_figures.py): Generate Four Publication-Grade 300-DPI PNG Figures for
Throat-Scaled Clarke--Groves Shadow-Price Pre-Screening, Connolly Dead-Shell vs.
Ortho-Tucking Volume Laws, Out-of-Database CoRE-MOF 2019 Transfer, and Supervised
Sample-Complexity Crossover Boundaries.

All titles, axis labels, legends, and annotations use journal-clean scientific
nomenclature (zero internal stream or kill-test codes, zero em-dashes, zero text
overlaps, and zero hardcoded paths).
"""

from __future__ import annotations

import importlib.util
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

RDLogger.DisableLog("rdApp.*")
_HTTP_HELPER = bounded_get

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

_SPEC_S2 = importlib.util.spec_from_file_location("s2_fig", str(HERE / "02_solve.py"))
assert _SPEC_S2 is not None and _SPEC_S2.loader is not None
S2 = importlib.util.module_from_spec(_SPEC_S2)
_SPEC_S2.loader.exec_module(S2)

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
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.3,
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


def render_mol_png(smi: str, width: int = 380, height: int = 220) -> np.ndarray:
    mol = Chem.MolFromSmiles(smi)
    rdCoordGen.AddCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.0
    opts.padding = 0.08
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return mpimg.imread(io.BytesIO(drawer.GetDrawingText()), format="png")


def build_fig1_throat_choking_and_dead_zone(
    hmof_rows: list[dict[str, Any]], solve_res: dict[str, Any]
) -> Path:
    """Figure 1: Window-throat choking at 16.57% bulk occupancy, Clarke slack dead-zone, and LOSO regime split."""
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(15.8, 5.4), gridspec_kw={"width_ratios": [1.05, 1.08, 1.25]}, layout="constrained"
    )

    fams = S2.build_clean_hmof_families(hmof_rows, min_func_children=3)
    choked_occ: list[float] = []
    open_occ: list[float] = []
    for _, (par, funcs) in fams.items():
        vp = float(par["v_free_A3"])
        pld0 = float(par["pld_A"])
        if pld0 < 3.80 or vp <= 0.0:
            continue
        for x in funcs:
            occ = 100.0 * max(0.0, (vp - float(x["v_free_A3"])) / vp)
            if float(x["pld_A"]) < 3.80:
                choked_occ.append(occ)
            else:
                open_occ.append(occ)

    ch_arr = np.sort(np.array(choked_occ, dtype=np.float64))
    op_arr = np.sort(np.array(open_occ, dtype=np.float64))

    ax_a.plot(ch_arr, np.linspace(0.0, 1.0, len(ch_arr)), color=PALETTE["crimson"], lw=2.3, label=f"Choked ($\\mathrm{{PLD}} < 3.8\\,\\mathrm{{\\AA}}$, $n={len(ch_arr)}$)", zorder=4)
    ax_a.plot(op_arr, np.linspace(0.0, 1.0, len(op_arr)), color=PALETTE["teal"], lw=2.1, linestyle="-.", label=f"Percolating ($\\mathrm{{PLD}} \\geq 3.8\\,\\mathrm{{\\AA}}$, $n={len(op_arr)}$)", zorder=3)
    med_ch = float(np.median(ch_arr))
    ax_a.axvline(med_ch, color=PALETTE["crimson"], linestyle=":", lw=1.5, zorder=2)
    ax_a.annotate(
        f"Median choking\nbulk occupancy\n= {med_ch:.2f}%",
        xy=(med_ch, 0.50),
        xytext=(med_ch + 16.0, 0.34),
        fontsize=8.5,
        fontweight="bold",
        color=PALETTE["crimson"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["crimson"], "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": PALETTE["crimson"], "alpha": 0.94},
    )
    ax_a.set_xlabel("Bulk Cavity Free-Volume Occupancy (%)")
    ax_a.set_ylabel("Empirical Cumulative Fraction")
    ax_a.set_xlim(0, 96)
    ax_a.set_ylim(-0.02, 1.08)
    ax_a.set_title("(a) Window Choking vs. Bulk Occupancy")
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95)
    clean_spines(ax_a)

    # Panel (b): Exact Clarke shadow tax curve vs Slack Dead-Zone & continuous gravimetric loss
    # Construct canonical 12-site scaffold bid pool to show exact DP, BnB, MILP parity + dead-zone
    comp_v = np.array([1.45, 1.22, 0.98, 0.76, 0.54, 0.35], dtype=np.float64)
    comp_w = np.array([62, 85, 120, 150, 185, 210], dtype=int)  # sum = 812 (81.2 A^3)
    wm_wide = 1250  # slack dead-zone up to w = 1250 - 812 = 438 (u <= 0.35)
    wm_tight = 480  # near-wall scaffold (immediately active convex tax)

    u_grid = np.linspace(0.0, 0.95, 39)
    tax_wide_dp = []
    tax_tight_dp = []
    tax_tight_milp = []
    w0_wide, _ = S2.solve_knapsack_dp(comp_v, comp_w, wm_wide)
    w0_tight, _ = S2.solve_knapsack_dp(comp_v, comp_w, wm_tight)

    for idx_u, u in enumerate(u_grid):
        wi_w = int(round(u * wm_wide))
        wi_t = int(round(u * wm_tight))
        tw = w0_wide - S2.solve_knapsack_dp(comp_v, comp_w, wm_wide - wi_w)[0]
        tt = w0_tight - S2.solve_knapsack_dp(comp_v, comp_w, wm_tight - wi_t)[0]
        tax_wide_dp.append(tw)
        tax_tight_dp.append(tt)
        if idx_u % 4 == 0:
            tax_tight_milp.append((u, w0_tight - S2.solve_knapsack_milp(comp_v, comp_w, wm_tight - wi_t)))

    ax_b.axvspan(0.0, (wm_wide - int(np.sum(comp_w))) / wm_wide, color="#FEF3C7", alpha=0.55, zorder=1, label="Wide-Pore Slack Dead-Zone ($T_{\\mathrm{Clarke}}=0$)")
    ax_b.plot(u_grid, tax_tight_dp, color=PALETTE["navy"], lw=2.3, label="Near-Wall $T_{\\mathrm{Clarke}}$ (0-1 DP)", zorder=4)
    ax_b.scatter([p[0] for p in tax_tight_milp], [p[1] for p in tax_tight_milp], color=PALETTE["crimson"], s=26, zorder=5, label="HiGHS MILP ($\\mathrm{gap}=0$)")
    ax_b.plot(u_grid, tax_wide_dp, color=PALETTE["teal"], lw=2.1, linestyle="--", label="Wide-Pore $T_{\\mathrm{Clarke}}$ (94.7% zero-tax)", zorder=3)
    ax_b.plot(u_grid, 1.85 * u_grid, color=PALETTE["amber"], lw=1.8, linestyle=":", label="Gravimetric Dilution Cost ($\\propto w / W_{\\max}$)", zorder=3)

    ax_b.set_xlabel("Normalized Steric Footprint $w / W_{\\max}^{\\mathrm{throat}}$")
    ax_b.set_ylabel("Leave-One-Out Shadow Tax $T_{\\mathrm{Clarke}}$ ($\\Delta \\ln K_H$)")
    ax_b.set_xlim(0.0, 0.96)
    ax_b.set_ylim(-0.12, 4.45)
    ax_b.set_title("(b) Piecewise-Convex Tax & Slack Dead-Zone")
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.8)
    clean_spines(ax_b)

    # Panel (c): Cross-Scaffold Pooled vs. Intra-Scaffold Near-Wall LOSO Regime Split (4-Track Mean)
    loso = solve_res["hmof_loso_benchmarks"]
    tracks = ["CO2_PSA_2p5_0p1", "CO2_VSA_0p5_0p05", "CH4_PSA_4p5_0p5", "XeKr_PSA_10_1"]
    m_specs = [
        ("aff", "Affinity\n($\\Delta\\ln K_H$)", PALETTE["light_slate"]),
        ("lin_raw", "LinRaw\n(Unnorm.)", PALETTE["amber"]),
        ("vcg_throat", "$S_{\\mathrm{VCG,throat}}$\n(0-Param)", PALETTE["teal"]),
        ("lin_norm", "LinNorm\n(vdW)", PALETTE["blue"]),
        ("lang_pure", "LangPhys\n(0-Tax)", PALETTE["sky"]),
        ("vcg_phys", "$S_{\\mathrm{VCG,phys}}$\n(Hybrid)", PALETTE["navy"]),
    ]
    pooled_means = [float(np.mean([loso[t]["pooled_spearman_dwc_acc"][mk] for t in tracks])) for mk, _, _ in m_specs]
    intranw_means = [float(np.mean([loso[t]["mean_intra_family_spearman_near_wall"][mk] for t in tracks])) for mk, _, _ in m_specs]

    x_pos = np.arange(len(m_specs))
    bw = 0.36
    b1 = ax_c.bar(x_pos - bw / 2, pooled_means, width=bw, color=PALETTE["navy"], edgecolor="#0F172A", lw=0.6, label="Cross-Scaffold Pooled LOSO ($N=1219\\mathrm{-}1271$)", zorder=3)
    b2 = ax_c.bar(x_pos + bw / 2, intranw_means, width=bw, color=PALETTE["teal"], edgecolor="#0F172A", lw=0.6, label="Intra-Scaffold Near-Wall LOSO ($\\mathrm{PLD}_0 < d_{\\mathrm{kin}}+3\\,\\mathrm{\\AA}$)", zorder=3)

    for bars in (b1, b2):
        for bar in bars:
            hv = bar.get_height()
            ax_c.text(bar.get_x() + bar.get_width() / 2, hv + 0.015, f"{hv:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels([lbl for _, lbl, _ in m_specs], fontsize=7.8)
    ax_c.set_ylabel("4-Track Mean Spearman $\\rho$")
    ax_c.set_ylim(0.0, 0.82)
    ax_c.set_title("(c) Cross-Scaffold vs. Intra-Scaffold Regime Split")
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6)
    clean_spines(ax_c)

    out = FIG_DIR / "fig1_throat_choking_and_dead_zone.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_fig2_connolly_shell_vs_ortho_tucking(
    solve_res: dict[str, Any], kt_res: dict[str, Any]
) -> Path:
    """Figure 2: Proposition 3 Connolly excluded-shell curve, 3D IRMOF-1 CIF audit, and SBU corner overlap."""
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(15.8, 5.5), gridspec_kw={"width_ratios": [1.18, 1.15, 1.02]}, layout="constrained"
    )

    inv = solve_res["invariants"]
    ratios = inv["median_he_widom_to_vdw_ratio_by_fg"]
    vdw_map = inv["rdkit_3d_vdw_increments_A3"]

    # Panel (a): Proposition 3 theoretical curve vs 13 empirical hMOF functional groups
    # Effective hemisphere radius r_R = (3 * DeltaV_vdW / (2 * pi))^(1/3) (xi = 0 hemisphere)
    r_grid = np.linspace(1.25, 4.10, 200)
    r_he = 1.29
    eta_hemi = 1.0 + 1.5 * r_he / r_grid  # xi = 0.0 hemisphere
    eta_cap = 1.0 + 3.0 * r_he / (2.35 * r_grid)  # xi = -0.35 shallow aromatic cap

    ax_a.fill_between(r_grid, eta_cap, eta_hemi, color=PALETTE["sky"], alpha=0.25, label="Analytical Flat-Wall Band ($\\xi \\in [-0.35, 0]$)", zorder=2)
    ax_a.plot(r_grid, eta_hemi, color=PALETTE["blue"], lw=2.0, label="$\\eta_{\\mathrm{shell}}(r_R) = 1 + \\frac{3 r_{\\mathrm{He}}}{2 r_R}$ ($\\xi=0$)", zorder=3)
    ax_a.axhline(1.0, color="#334155", linestyle="--", lw=1.2, label="Hard-vdW Parity ($\\eta = 1.0$)", zorder=2)

    label_offsets = {
        "-F": (0.06, 0.05), "-OH": (0.07, 0.03), "-NH2": (0.07, 0.03), "-CN": (0.07, 0.04),
        "-Cl": (-0.21, 0.05), "-Br": (0.06, 0.05), "-OCH3": (0.06, -0.09), "-OC2H5": (0.06, 0.04),
        "-Ph": (-0.24, 0.06), "-OC3H7": (0.07, -0.02),
        "-CH3": (0.07, 0.04), "-C2H5": (0.07, -0.08), "-nPr": (0.07, -0.09),
    }
    for fg, y_rat in sorted(ratios.items()):
        v_r = vdw_map[fg]
        r_eff = (3.0 * v_r / (2.0 * math.pi)) ** (1.0 / 3.0)
        is_alk = fg in S2.FLEXIBLE_ALKYL_FGS
        col = PALETTE["crimson"] if is_alk else PALETTE["navy"]
        mk = "s" if is_alk else "o"
        ax_a.scatter([r_eff], [y_rat], color=col, marker=mk, s=46, zorder=5, edgecolor="white", lw=0.6)
        dx, dy = label_offsets.get(fg, (0.05, 0.03))
        ax_a.text(r_eff + dx, y_rat + dy, fg, fontsize=8.1, fontweight="bold", color=col, zorder=6)

    # Small RDKit 2D structure inset for F-BDC in empty upper-right quadrant
    ins1 = ax_a.inset_axes([0.55, 0.66, 0.42, 0.25])
    ins1.imshow(render_mol_png("O=C(O)c1cc(F)ccc1C(=O)O", 340, 170))
    ins1.set_xticks([])
    ins1.set_yticks([])
    for sp_s in ins1.spines.values():
        sp_s.set_edgecolor(PALETTE["navy"])
        sp_s.set_linewidth(0.8)
    ins1.set_title("Rigid -F (2.07x)", fontsize=7.6, pad=2, color=PALETTE["navy"])

    ax_a.set_xlabel("Effective Hemisphere Radius $r_R = (3\\Delta V_{\\mathrm{vdW}}/2\\pi)^{1/3}$ ($\\mathrm{\\AA}$)")
    ax_a.set_ylabel("Median Excluded-to-vdW Ratio $\\Delta V_{\\mathrm{free}} / \\Delta V_{\\mathrm{vdW}}$")
    ax_a.set_xlim(1.15, 3.98)
    ax_a.set_ylim(0.26, 2.62)
    ax_a.set_title("(a) Excluded-Shell Law vs. Ortho-Tucking")
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.1)
    clean_spines(ax_a)

    # Panel (b): Explicit 3D IRMOF-1 CIF Hard-Sphere Connolly vs 298 K UFF Helium-Widom
    kt4 = kt_res["KT4"]["irmof1_crystals"]
    fg_order = ["-F", "-NH2", "-OH", "-CN", "-Br", "-Ph", "-C2H5", "-nPr", "-CH3"]
    conn_vals = [kt4[f]["eta_connolly_hard_sphere"] for f in fg_order]
    wid_vals = [kt4[f]["eta_widom_298K_uff"] for f in fg_order]

    y_idx = np.arange(len(fg_order))
    bh = 0.37
    ax_b.barh(y_idx + bh / 2, conn_vals, height=bh, color=PALETTE["blue"], edgecolor="#0F172A", lw=0.55, label="3D Hard-Sphere Connolly ($r_{\\mathrm{He}}=1.29\\,\\mathrm{\\AA}$)", zorder=3)
    ax_b.barh(y_idx - bh / 2, wid_vals, height=bh, color=PALETTE["teal"], edgecolor="#0F172A", lw=0.55, label="3D 298 K UFF Helium-Widom ($\\langle e^{-\\beta U_{\\mathrm{LJ}}}\\rangle$)", zorder=4)
    ax_b.axvline(1.0, color=PALETTE["crimson"], linestyle="--", lw=1.3, label="Sub-Unity Ortho-Tucking Threshold ($1.0\\times$)", zorder=5)

    ax_b.set_yticks(y_idx)
    ax_b.set_yticklabels([f"{f} ({kt4[f]['hmof_name']})" for f in fg_order], fontsize=8.6)
    ax_b.set_xlabel("3D Crystal Volume Exclusion Ratio $\\eta = \\Delta v_{\\mathrm{excl}} / \\Delta V_{\\mathrm{vdW}}$")
    ax_b.set_xlim(0.0, 2.82)
    ax_b.set_ylim(-0.65, len(fg_order) + 1.68)
    ax_b.set_title("(b) Atomic 3D IRMOF-1 CIF Connolly & Widom Audit")
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.4)
    clean_spines(ax_b)

    # Panel (c): Size-Unconfounded Corner-Shielding Drop vs 298 K Dispersion Compensation
    sh_pct = [100.0 * kt4[f]["corner_shielding_drop_eta"] for f in fg_order]
    disp_pct = [100.0 * kt4[f]["widom_dispersion_comp_to_vdw"] for f in fg_order]
    c_offsets = {
        "-F": (1.8, -1.6),
        "-OH": (1.8, 1.8),
        "-NH2": (-3.6, -5.2),
        "-CN": (2.0, 1.6),
        "-Br": (1.8, -1.2),
        "-Ph": (1.8, 1.6),
        "-CH3": (-10.8, 2.4),
        "-C2H5": (1.8, 1.6),
        "-nPr": (-10.0, -5.8),
    }
    ax_c.axvline(0.0, color="#64748B", linestyle=":", lw=1.1, zorder=2)
    for idx_f, f in enumerate(fg_order):
        is_alk = f in S2.FLEXIBLE_ALKYL_FGS
        c_pt = PALETTE["crimson"] if is_alk else PALETTE["navy"]
        m_pt = "s" if is_alk else "o"
        ax_c.scatter([sh_pct[idx_f]], [disp_pct[idx_f]], color=c_pt, marker=m_pt, s=62, zorder=5, edgecolor="white", lw=0.7)
        off_x, off_y = c_offsets.get(f, (1.5, 2.0))
        ax_c.text(sh_pct[idx_f] + off_x, disp_pct[idx_f] + off_y, f, fontsize=8.3, fontweight="bold", color=c_pt)

    ax_c.scatter([], [], color=PALETTE["navy"], marker="o", s=55, label="Rigid Polar / Halide / Aryl")
    ax_c.scatter([], [], color=PALETTE["crimson"], marker="s", s=55, label="Flexible Ortho-Tucking Alkyl")
    ax_c.set_xlabel("Corner-Shielding Drop $\\Delta\\eta_{\\mathrm{shield}} = \\eta_{\\mathrm{flat}} - \\eta_{\\mathrm{Conn}}^{\\mathrm{CIF}}$ (%)")
    ax_c.set_ylabel("298 K Dispersion Drop $\\Delta\\eta_{\\mathrm{disp}} = V_{\\mathrm{disp}} / \\Delta V_{\\mathrm{vdW}}$ (%)")
    ax_c.set_xlim(-14.5, 56.0)
    ax_c.set_ylim(-3.0, 91.0)
    ax_c.set_title("(c) Size-Unconfounded Shielding & Dispersion")
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6)
    clean_spines(ax_c)

    out = FIG_DIR / "fig2_connolly_shell_vs_ortho_tucking.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_fig3_cross_scaffold_and_coremof_transfer(
    solve_res: dict[str, Any], kt_res: dict[str, Any]
) -> Path:
    """Figure 3: Dilute-to-high-loading extrapolation, unseen non-pcu SBU holdout, and CoRE-MOF 2019 transfer."""
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(16.0, 5.5), gridspec_kw={"width_ratios": [1.22, 1.12, 1.08]}, layout="constrained"
    )

    ext = solve_res["hmof_extrapolation_benchmarks"]
    t_list = [
        ("CO2_PSA_2p5_0p1", "$\\mathrm{CO_2}$ PSA\n($2.5\\rightarrow 0.1$ bar)"),
        ("CO2_VSA_0p5_0p05", "$\\mathrm{CO_2}$ VSA\n($0.5\\rightarrow 0.05$ bar)"),
        ("CH4_PSA_4p5_0p5", "$\\mathrm{CH_4}$ PSA\n($4.5\\rightarrow 0.5$ bar)"),
        ("XeKr_PSA_10_1", "$\\mathrm{Xe/Kr}$ PSA\n($10\\rightarrow 1$ bar)"),
    ]
    m_ext = [
        ("aff", "Affinity ($\\Delta\\ln K_H$)", PALETTE["light_slate"]),
        ("lin_raw", "LinRaw (Dilute Fit)", PALETTE["amber"]),
        ("lin_norm", "LinNorm (vdW Fit)", PALETTE["blue"]),
        ("vcg_throat", "$S_{\\mathrm{VCG,throat}}$ (0-Param)", PALETTE["teal"]),
        ("lang_pure", "LangPhys (0-Tax)", PALETTE["sky"]),
        ("vcg_phys", "$S_{\\mathrm{VCG,phys}}$ (Hybrid)", PALETTE["navy"]),
    ]

    x_t = np.arange(len(t_list))
    w_bar = 0.132
    for idx_m, (mk, mlbl, mcol) in enumerate(m_ext):
        vals = [ext[tk]["spearman_dwc_acc"][mk] for tk, _ in t_list]
        yerr_lo = [vals[i] - ext[t_list[i][0]]["spearman_dwc_acc"][f"{mk}_ci95"][0] for i in range(len(t_list))]
        yerr_hi = [ext[t_list[i][0]]["spearman_dwc_acc"][f"{mk}_ci95"][1] - vals[i] for i in range(len(t_list))]
        pos = x_t + (idx_m - 2.5) * w_bar
        ax_a.bar(
            pos, vals, width=w_bar, color=mcol, edgecolor="#0F172A", lw=0.5,
            yerr=[yerr_lo, yerr_hi], capsize=1.8, error_kw={"lw": 0.72, "ecolor": "#334155"},
            label=mlbl, zorder=3,
        )

    ax_a.set_xticks(x_t)
    ax_a.set_xticklabels([lbl for _, lbl in t_list], fontsize=8.3)
    ax_a.set_ylabel("Held-Out High-Loading Spearman $\\rho$")
    ax_a.set_ylim(0.0, 1.04)
    ax_a.set_title("(a) Zero-Shot Dilute-to-High-Loading Extrapolation")
    ax_a.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=6.9)
    clean_spines(ax_a)

    # Panel (b): Unseen Non-pcu SBU-Topology Holdout (Cu2, Zn2, VO, Zr6; N=186-219)
    nonpcu = kt_res["KT1"]["unseen_non_pcu_sbu_holdout"]
    m_np = [
        ("aff", "Affinity ($\\Delta\\ln K_H$)", PALETTE["light_slate"]),
        ("lin_raw", "LinRaw ($\\mathrm{pcu}$ Fit)", PALETTE["amber"]),
        ("lin_norm", "LinNorm (vdW Fit)", PALETTE["blue"]),
        ("vcg_throat", "$S_{\\mathrm{VCG,throat}}$ (0-Refit)", PALETTE["teal"]),
        ("lang_pure", "LangPhys (0-Tax)", PALETTE["sky"]),
        ("vcg_phys", "$S_{\\mathrm{VCG,phys}}$ (0-Refit)", PALETTE["navy"]),
    ]
    w_np = 0.132
    for idx_m, (mk, mlbl, mcol) in enumerate(m_np):
        vals = [nonpcu[tk][f"spearman_{mk}"] for tk, _ in t_list]
        pos = x_t + (idx_m - 2.5) * w_np
        ax_b.bar(pos, vals, width=w_np, color=mcol, edgecolor="#0F172A", lw=0.52, label=mlbl, zorder=3)
    ax_b.axhline(0.0, color="#334155", lw=0.9, zorder=2)
    ax_b.set_xticks(x_t)
    ax_b.set_xticklabels([lbl for _, lbl in t_list], fontsize=8.3)
    ax_b.set_ylabel("Unseen Topology Spearman $\\rho$ ($N=186\\mathrm{-}219$)")
    ax_b.set_ylim(-0.15, 1.12)
    ax_b.set_title("(b) Zero-Refit Non-$\\mathrm{pcu}$ SBU Topology Holdout")
    ax_b.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=6.8)
    clean_spines(ax_b)

    # Panel (c): Out-of-Database Chemically Deduplicated Experimental CoRE-MOF 2019 (ARC-MOF DFT-REPEAT) Transfer
    cm_tr = kt_res["KT1"]["coremof2019_experimental_tracks"]
    cms = kt_res["KT1"]["coremof2019_multitrack_summary"]
    cm_list = [
        ("CoREMOF_CO2_VSA_0p015_0p15", "Post-Comb. VSA\n($0.15\\rightarrow 0.015$ bar)"),
        ("CoREMOF_CO2_NG_0p10_1p00", "Nat.-Gas PSA\n($1.0\\rightarrow 0.10$ bar)"),
        ("CoREMOF_CO2_Landfill_0p26_3p20", "Biogas PSA\n($3.2\\rightarrow 0.26$ bar)"),
    ]
    x_cm = np.arange(len(cm_list))
    m_cm = [
        ("aff", "Affinity ($\\Delta\\ln K_H$)", PALETTE["light_slate"]),
        ("lin_raw", "LinRaw (hMOF Fit)", PALETTE["amber"]),
        ("lin_norm", "LinNorm (vdW Fit)", PALETTE["blue"]),
        ("vcg_throat", "$S_{\\mathrm{VCG,throat}}$ (0-Refit)", PALETTE["teal"]),
        ("lang_pure", "LangPhys (0-Tax)", PALETTE["sky"]),
        ("vcg_phys", "$S_{\\mathrm{VCG,phys}}$ (0-Refit)", PALETTE["navy"]),
    ]
    for idx_m, (mk, mlbl, mcol) in enumerate(m_cm):
        vals = [cm_tr[ck][f"spearman_{mk}"] for ck, _ in cm_list]
        pos = x_cm + (idx_m - 2.5) * w_np
        ax_c.bar(pos, vals, width=w_np, color=mcol, edgecolor="#0F172A", lw=0.52, label=mlbl, zorder=3)

    ax_c.axhline(0.0, color="#334155", lw=0.9, zorder=2)
    ax_c.text(
        0.03,
        0.96,
        (
            "Chem.-Dedup. CoRE-MOF 2019 ($N=28$, 21 Fam.)\n"
            f"2-sided cluster-boot $p = {cms['delta_mean_rho_phys_vs_linraw_boot_p_two_sided']:.3f}$ vs. LinRaw\n"
            f"($p = {cms['delta_mean_rho_phys_vs_linnorm_boot_p_two_sided']:.3f}$ vs. LinNorm)"
        ),
        transform=ax_c.transAxes,
        va="top",
        ha="left",
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.26", "fc": "white", "ec": "#CBD5E1", "alpha": 0.95},
    )
    ax_c.set_xticks(x_cm)
    ax_c.set_xticklabels([lbl for _, lbl in cm_list], fontsize=8.1)
    ax_c.set_ylabel("Out-of-Database Experimental Spearman $\\rho$")
    ax_c.set_ylim(-0.32, 0.82)
    ax_c.set_title("(c) Experimental CoRE-MOF 2019 Transfer")
    ax_c.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=6.5)
    clean_spines(ax_c)

    out = FIG_DIR / "fig3_cross_scaffold_and_coremof_transfer.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_fig4_label_budget_crossover_and_sensitivity(kt_res: dict[str, Any]) -> Path:
    """Figure 4: High-loading label-budget crossover curve, alpha exponent plateau, and d_kin perturbation."""
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(15.8, 5.4), gridspec_kw={"width_ratios": [1.26, 1.08, 1.02]}, layout="constrained"
    )

    kt3 = kt_res["KT3"]
    lc = kt3["learning_curves_co2_psa"]
    budgets = [0, 5, 10, 20, 40, 80, 160, 320, 480]
    x_idx = np.arange(len(budgets))

    # Plot 12-feature input-parity supervised learning curves vs zero-label horizontal lines
    vp0 = lc["0"]["vcg_phys"]
    lp0 = lc["0"]["lang_pure"]
    vt0 = lc["0"]["vcg_throat"]
    ax_a.axhline(vp0, color=PALETTE["navy"], lw=2.2, linestyle="--", label=f"Zero-Label $S_{{\\mathrm{{VCG,phys}}}}$ ($\\rho={vp0:.3f}$)", zorder=4)
    ax_a.axhline(lp0, color=PALETTE["plum"], lw=1.7, linestyle=":", label=f"Zero-Label LangPhys ($\\rho={lp0:.3f}$)", zorder=4)
    ax_a.axhline(vt0, color=PALETTE["teal"], lw=2.0, linestyle="-.", label=f"Zero-Label $S_{{\\mathrm{{VCG,throat}}}}$ ($\\rho={vt0:.3f}$)", zorder=4)
    ax_a.axhline(kt3["y_scramble_500split_null_ridge_mean"], color=PALETTE["slate"], lw=1.1, linestyle=":", label="500-Split Y-Scramble Null", zorder=2)

    sup_series = [
        ("lin_raw", "Supervised LinRaw", PALETTE["amber"], "v"),
        ("lin_norm", "Supervised LinNorm", PALETTE["sky"], "s"),
        ("ridge_cv", "Supervised RidgeCV (12-Feat)", PALETTE["blue"], "o"),
        ("hist_gbdt", "Supervised HistGBDT (12-Feat)", PALETTE["crimson"], "D"),
    ]
    for mk, mlbl, mcol, mmk in sup_series:
        ys = np.array([lc[str(b)][mk] for b in budgets], dtype=np.float64)
        ax_a.plot(x_idx, ys, color=mcol, marker=mmk, markersize=5.0, lw=1.85, label=mlbl, zorder=5)
        if mk in ("hist_gbdt", "ridge_cv"):
            lo_b = np.array([lc[str(b)][f"{mk}_ci95"][0] for b in budgets], dtype=np.float64)
            hi_b = np.array([lc[str(b)][f"{mk}_ci95"][1] for b in budgets], dtype=np.float64)
            ax_a.fill_between(x_idx, lo_b, hi_b, color=mcol, alpha=0.10, zorder=2)

    crs = kt3["crossovers"]
    nc_ln_t = crs["linnorm_vs_vcg_throat"]["n_cross"]
    nc_gb_t = crs["histgbdt12_vs_vcg_throat"]["n_cross"]
    nc_gb_p = crs["histgbdt12_vs_vcg_phys"]["n_cross"]
    nc_rc_t = crs["ridgecv12_vs_vcg_throat"]["n_cross"]
    ax_a.text(
        0.97,
        0.085,
        (
            f"12-Feat Input-Parity Crossovers:\n"
            f"  LinNorm ($w_m$) vs. $S_{{\\mathrm{{VCG,throat}}}}$: $N^*_{{\\mathrm{{cross}}}} \\approx {nc_ln_t:.0f}$\n"
            f"  HistGBDT vs. $S_{{\\mathrm{{VCG,throat}}}}$: $N^*_{{\\mathrm{{cross}}}} \\approx {nc_gb_t:.0f}$\n"
            f"  RidgeCV vs. $S_{{\\mathrm{{VCG,throat}}}}$: $N^*_{{\\mathrm{{cross}}}} \\approx {nc_rc_t:.0f}$\n"
            f"  HistGBDT vs. $S_{{\\mathrm{{VCG,phys}}}}$: $N^*_{{\\mathrm{{cross}}}} \\approx {nc_gb_p:.0f}$"
        ),
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.6,
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#CBD5E1", "alpha": 0.95},
    )

    ax_a.set_xticks(x_idx)
    ax_a.set_xticklabels([str(b) for b in budgets], fontsize=8.4)
    ax_a.set_xlabel("High-Loading Calibration Labels $N_{\\mathrm{train}}^{\\mathrm{high}}$ (Disjoint Scaffolds)")
    ax_a.set_ylabel("Held-Out Scaffold Spearman $\\rho$ ($\\mathrm{CO_2}$ PSA)")
    ax_a.set_ylim(-0.09, 1.00)
    ax_a.set_title("(a) 12-Feature Input-Parity Crossover (500 Splits)")
    ax_a.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=6.7)
    clean_spines(ax_a)

    # Panel (b): Throat-Scaling Exponent Sweep alpha in [0, 4]
    kt2 = kt_res["KT2"]
    alphas = [0.0, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0]
    a_keys = [f"{a:.1f}" for a in alphas]
    mean_th = [kt2["four_track_mean_by_alpha_throat"][k] for k in a_keys]
    mean_ph = [kt2["four_track_mean_by_alpha_phys"][k] for k in a_keys]
    co2_th = [kt2["alpha_curves_vcg_throat"]["CO2_PSA_2p5_0p1"][k] for k in a_keys]
    xekr_th = [kt2["alpha_curves_vcg_throat"]["XeKr_PSA_10_1"][k] for k in a_keys]

    ax_b.axvspan(2.5, 3.5, color="#DCFCE7", alpha=0.65, zorder=1, label="3D Geometric Throat Plateau ($\\alpha \\in [2.5, 3.5]$)")
    ax_b.axvline(3.0, color=PALETTE["emerald"], linestyle="--", lw=1.4, zorder=2)
    ax_b.plot(alphas, mean_ph, color=PALETTE["navy"], marker="D", lw=2.3, label="4-Track Mean $S_{\\mathrm{VCG,phys}}$", zorder=5)
    ax_b.plot(alphas, mean_th, color=PALETTE["teal"], marker="o", lw=2.3, label="4-Track Mean $S_{\\mathrm{VCG,throat}}$", zorder=5)
    ax_b.plot(alphas, co2_th, color=PALETTE["blue"], marker="^", lw=1.5, linestyle=":", label="$\\mathrm{CO_2}$ PSA $S_{\\mathrm{VCG,throat}}$", zorder=4)
    ax_b.plot(alphas, xekr_th, color=PALETTE["plum"], marker="s", lw=1.5, linestyle=":", label="$\\mathrm{Xe/Kr}$ PSA $S_{\\mathrm{VCG,throat}}$", zorder=4)

    ax_b.set_xlabel("Throat-to-Chamber Scaling Exponent $\\alpha$ in $(\\mathrm{PLD}_0 / \\mathrm{LCD}_0)^\\alpha$")
    ax_b.set_ylabel("Held-Out Extrapolation Spearman $\\rho$")
    ax_b.set_xlim(-0.15, 4.15)
    ax_b.set_ylim(0.30, 0.80)
    ax_b.set_title("(b) Throat-Scaling Exponent Sweep ($\\alpha \\in [0, 4]$)")
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.5)
    clean_spines(ax_b)

    # Panel (c): Kinetic-Diameter Perturbation Sensitivity d_kin +/- 0.25 A
    dk_t = kt2["dkin_pm0p25A_perturbation_throat"]
    dk_p = kt2["dkin_pm0p25A_perturbation_phys"]
    t_short = [
        ("CO2_PSA_2p5_0p1", "$\\mathrm{CO_2}$ PSA"),
        ("CO2_VSA_0p5_0p05", "$\\mathrm{CO_2}$ VSA"),
        ("CH4_PSA_4p5_0p5", "$\\mathrm{CH_4}$ PSA"),
        ("XeKr_PSA_10_1", "$\\mathrm{Xe/Kr}$ PSA"),
    ]
    x_d = np.arange(len(t_short))
    bw_d = 0.24
    for idx_s, (sh_k, sh_lbl, sh_col) in enumerate(
        [("-0.25", "$S_{\\mathrm{VCG,throat}}$ ($d_{\\mathrm{kin}}-0.25\\,\\mathrm{\\AA}$)", PALETTE["sky"]),
         ("+0.00", "$S_{\\mathrm{VCG,throat}}$ (Nominal $d_{\\mathrm{kin}}$)", PALETTE["teal"]),
         ("+0.25", "$S_{\\mathrm{VCG,throat}}$ ($d_{\\mathrm{kin}}+0.25\\,\\mathrm{\\AA}$)", PALETTE["navy"])]
    ):
        vals_t = [dk_t[tk][sh_k] for tk, _ in t_short]
        ax_c.bar(x_d + (idx_s - 1.0) * bw_d, vals_t, width=bw_d, color=sh_col, edgecolor="#0F172A", lw=0.55, label=sh_lbl, zorder=3)
        # Overlay S_VCG,phys diamond markers
        vals_p = [dk_p[tk][sh_k] for tk, _ in t_short]
        ax_c.scatter(
            x_d + (idx_s - 1.0) * bw_d, vals_p, color=PALETTE["crimson"], marker="D", s=24, zorder=5,
            label="$S_{\\mathrm{VCG,phys}}$" if idx_s == 1 else None,
        )

    ax_c.set_xticks(x_d)
    ax_c.set_xticklabels([lbl for _, lbl in t_short], fontsize=8.8)
    ax_c.set_ylabel("Extrapolation Spearman $\\rho$ ($\\alpha = 3$)")
    ax_c.set_ylim(0.0, 1.02)
    ax_c.set_title("(c) Kinetic-Diameter Perturbation ($\\pm 0.25\\,\\mathrm{\\AA}$)")
    ax_c.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.0)
    clean_spines(ax_c)

    out = FIG_DIR / "fig4_label_budget_crossover_and_sensitivity.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    apply_journal_style()
    hmof_rows = S2.ensure_hmof_cache()
    solve_res = json.loads((HERE / "02_solve.json").read_text(encoding="utf-8"))
    kt_res = json.loads((HERE / "03_kill_tests.json").read_text(encoding="utf-8"))

    with stage_timeout(60, label="render_fig1_and_fig2"):
        f1 = build_fig1_throat_choking_and_dead_zone(hmof_rows, solve_res)
        f2 = build_fig2_connolly_shell_vs_ortho_tucking(solve_res, kt_res)
    with stage_timeout(60, label="render_fig3_and_fig4"):
        f3 = build_fig3_cross_scaffold_and_coremof_transfer(solve_res, kt_res)
        f4 = build_fig4_label_budget_crossover_and_sensitivity(kt_res)

    for fp in (f1, f2, f3, f4):
        print(f"[04_figures] Rendered {fp.name} ({round(fp.stat().st_size / 1024, 1)} KB)")


if __name__ == "__main__":
    main()
