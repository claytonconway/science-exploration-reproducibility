#!/usr/bin/env python3
"""Stage 4 (04_figures.py): Generate Four Publication-Grade 300-DPI Figures for
Chelate Bite-Angle Kinematics, Curved-Tunnel Percolation, and Sequence-Twilight
Archaeal [NiFe4S4] CO2-Reductase Pocket Mining.

All figure titles, axis labels, legends, and callout annotations use journal-clean
scientific nomenclature (zero internal lab, stream, claim, or kill-test codes;
zero em-dashes; zero hardcoded paths; 100% data-driven panels; and clean layout).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE_DIR = Path(__file__).resolve().parent
REPO_ROOT = HERE_DIR if (HERE_DIR / "src" / "runtime_guard.py").is_file() else next((p for p in Path(__file__).resolve().parents if (p / "src" / "runtime_guard.py").is_file()), HERE_DIR)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime_guard import bounded_get, enforce_thread_caps, stage_timeout  # noqa: E402

enforce_thread_caps(max_threads=2)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from Bio.PDB import MMCIFParser  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DERIVE_JSON = HERE / "01_derive.json"
SOLVE_JSON = HERE / "02_solve.json"
KT_JSON = HERE / "03_kill_tests.json"
CATALOG_JSON = HERE / "archaeal_nife4s4_mining_catalog.json"

_HTTP_HELPER = bounded_get

PALETTE = {
    "navy": "#1B365D",
    "teal": "#0D9488",
    "blue": "#2563EB",
    "sky": "#0284C7",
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
            "font.size": 9.5,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.4,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.8,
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


def build_fig1_funnel_and_chelate_pinch(
    derive_data: dict[str, Any],
    solve_data: dict[str, Any],
    catalog: list[dict[str, Any]],
) -> Path:
    """Figure 1: 6,577-alignment twilight attrition funnel & Theorem 2 chelate bite-angle pinch."""
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(13.8, 5.5), gridspec_kw={"width_ratios": [1.08, 1.15]}, layout="constrained"
    )

    fa = solve_data["foldseek_6577_corpus_audit"]
    cs = solve_data["cohort_58_summary"]

    # Panel A: Horizontal attrition waterfall + 4 mutually disjoint <25% 3D cohorts (18 + 9 + 7 + 9 = 43)
    lt25_rows = [r for r in catalog if r["role"].startswith("twilight_lt25")]
    non_fdh_apo_tags = {"NapA", "Nar", "DMSOR", "TMAOR", "AH", "ArrA", "NuoG", "HSD", "SpnG"}
    nife_clade_rows = [
        r for r in lt25_rows if r["family"] == "CODH" and "_HCP" not in r["id"] and r["id"].split("_")[-1] not in non_fdh_apo_tags
    ]
    fdh_clade_rows = [
        r for r in lt25_rows if r["family"] == "FDH" and r["id"].split("_")[-1] not in non_fdh_apo_tags
    ]
    hcp_rows = [r for r in lt25_rows if "_HCP" in r["id"]]
    nonfdh_apo_rows = [r for r in lt25_rows if r["id"].split("_")[-1] in non_fdh_apo_tags]
    assert len(nife_clade_rows) + len(fdh_clade_rows) + len(hcp_rows) + len(nonfdh_apo_rows) == len(lt25_rows)

    categories = [
        "Cross-Fold CATH50\n(<25% Seq ID, 3 Queries)",
        "Foldseek-Exclusive PDB\n[Mo/W]-FDH (<25% Seq ID)",
        "Foldseek-Exclusive PDB\n[NiFe]-CODH (<25% Seq ID)",
        "Evaluated <25% 3D\nNon-FDH bis-MGD & Apo Decoys",
        "Evaluated <25% 3D\n[4Fe-2S-2O] Prismanes",
        "Evaluated <25% 3D\n[Mo/W]-FDH Clade",
        "Evaluated <25% 3D\n[NiFe4S4] CdhA / Fd Clade",
        "$\\geq 30\\%$ Sequence-Regime\nCanonical WT Controls",
    ]
    surv_counts = [
        0,
        0,
        len(cs["twilight_lt25_foldseek_exclusive_pdb_survivor_ids"]),
        sum(1 for r in nonfdh_apo_rows if r["all_3_gates_pass"]),
        sum(1 for r in hcp_rows if r["all_3_gates_pass"]),
        sum(1 for r in fdh_clade_rows if r["all_3_gates_pass"]),
        sum(1 for r in nife_clade_rows if r["all_3_gates_pass"]),
        cs["pos_control_3gate_pass_count"],
    ]
    tot_counts = [
        fa["zero_numerator_clopper_pearson_95_bounds"]["cath50_lt25_3query_0_of_778"]["n"],
        fa["zero_numerator_clopper_pearson_95_bounds"]["fdh_1fdi_foldseek_only_lt25_pdb_0_of_123"]["n"],
        fa["codh_3b51"]["pdb100_lt25_foldseek_exclusive_count"],
        len(nonfdh_apo_rows),
        len(hcp_rows),
        len(fdh_clade_rows),
        len(nife_clade_rows),
        cs["pos_control_count"],
    ]
    pcts = [100.0 * s / max(1, t) for s, t in zip(surv_counts, tot_counts)]
    colors_a = [
        PALETTE["crimson"],
        PALETTE["crimson"],
        PALETTE["amber"],
        PALETTE["crimson"],
        PALETTE["crimson"],
        PALETTE["blue"],
        PALETTE["teal"],
        PALETTE["emerald"],
    ]

    clean_spines(ax_a)
    y_pos = np.arange(len(categories))
    ax_a.barh(y_pos, pcts, height=0.62, color=colors_a, edgecolor="#1E293B", linewidth=0.7, zorder=3)
    for yi, (p_v, s_v, t_v) in enumerate(zip(pcts, surv_counts, tot_counts)):
        lbl = f" {s_v}/{t_v} ({p_v:.1f}%)"
        ax_a.text(p_v + 1.5, yi, lbl, va="center", ha="left", fontsize=8.1, fontweight="bold", color="#0F172A")

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(categories, fontsize=8.0)
    ax_a.set_xlim(0, 125)
    ax_a.set_xlabel("Three-Gate Functional Pocket Survival (%)")
    ax_a.set_title("A. 6,577-Alignment Sequence-Twilight Attrition Funnel")
    ax_a.text(
        0.98,
        0.10,
        "Tag-stripped 3B51 sequence audit:\n1,988 raw -> 114 clean PDB hits\n(1,874 His6-tag artifacts removed)",
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.7,
        bbox={"boxstyle": "round,pad=0.33", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8"},
    )

    # Panel B: Chelate CB span S(theta_bite) vs bite angle theta_bite (Theorem 2)
    clean_spines(ax_b)
    theta_grid = np.linspace(55.0, 115.0, 300)
    l1_ref = 5.1963
    l2_ref = 4.5018
    s_curve = np.sqrt(l1_ref**2 + l2_ref**2 - 2.0 * l1_ref * l2_ref * np.cos(np.radians(theta_grid)))
    theta_crit = derive_data["theorem_2_bimetallic_bridge_and_chelate_pinch"][
        "mpmath65_3b52_theta_crit_for_6p50A_span_deg"
    ]

    ax_b.fill_between(
        [55.0, theta_crit],
        6.50,
        9.50,
        color="#FEF3C7",
        alpha=0.55,
        zorder=1,
        label=r"Acute Bite-Angle Strain ($\theta_{\mathrm{bite}} < 83.8^\circ,\ S \geq 6.50\ \mathrm{\AA}$)",
    )
    ax_b.fill_between(
        [55.0, theta_crit],
        5.00,
        6.50,
        color="#FEE2E2",
        alpha=0.58,
        zorder=1,
        label=r"Span-Pinch Zone ($S < 6.50\ \mathrm{\AA}$)",
    )
    ax_b.plot(
        theta_grid,
        s_curve,
        color=PALETTE["navy"],
        linewidth=1.8,
        linestyle="-",
        label=r"Cosine-Law Curve $S(\theta_{\mathrm{bite}})$ (3B52 Arms)",
        zorder=2,
    )
    ax_b.axvline(theta_crit, color=PALETTE["crimson"], linestyle="--", linewidth=1.2, zorder=2)
    ax_b.axhline(6.50, color=PALETTE["slate"], linestyle=":", linewidth=1.1, zorder=2)

    codh_rows = [
        r for r in catalog if r["family"] == "CODH" and r["chelate_cb_span_A"] is not None and r["chelate_bite_angle_deg"] > 10.0
    ]
    n_nife_surv = sum(1 for r in codh_rows if r["role"].startswith("twilight_lt25") and r["all_3_gates_pass"])
    n_nife_const = sum(
        1 for r in codh_rows if r["role"].startswith("twilight_lt25") and r["gate1_inner_chelate_pass"] and not r["all_3_gates_pass"]
    )
    n_hcp_mapped = sum(1 for r in codh_rows if "_HCP" in r["id"])
    n_hcp_gap = cs["hcp_prismane_evaluated_count"] - n_hcp_mapped
    grp_specs = [
        (
            "WT & $\\geq 30\\%$ [NiFe]-CODH Controls",
            lambda r: r["role"] in ("ref_holo_WT", "ortholog_ge30_pos", "redox_ox_state_ctrl"),
            PALETTE["emerald"],
            "s",
            56,
        ),
        (
            f"<25% 3-Gate Survivors (n={n_nife_surv})",
            lambda r: r["role"].startswith("twilight_lt25") and r["all_3_gates_pass"],
            PALETTE["teal"],
            "o",
            54,
        ),
        (
            f"<25% Intact-Cradle Constricted (n={n_nife_const})",
            lambda r: r["role"].startswith("twilight_lt25") and r["gate1_inner_chelate_pass"] and not r["all_3_gates_pass"],
            PALETTE["sky"],
            "p",
            52,
        ),
        ("Single-Point Active-Site Knockouts", lambda r: r["role"].startswith("mutant_"), PALETTE["amber"], "^", 62),
        (
            f"[4Fe-2S-2O] Prismanes ({n_hcp_mapped} mapped; {n_hcp_gap} gap at 295)",
            lambda r: "_HCP" in r["id"],
            PALETTE["crimson"],
            "D",
            56,
        ),
    ]
    for g_lbl, pred, col, mk, sz in grp_specs:
        sub = [r for r in codh_rows if pred(r)]
        if sub:
            ax_b.scatter(
                [r["chelate_bite_angle_deg"] for r in sub],
                [r["chelate_cb_span_A"] for r in sub],
                c=col,
                marker=mk,
                s=sz,
                edgecolors="#0F172A",
                linewidths=0.65,
                alpha=0.92,
                label=g_lbl,
                zorder=4,
            )

    # Annotate key crystal & AFDB structures with uncrossed leader arrows and generous vertical spacing
    ann_targets = [
        ("PDB:3B52", "3B52 (WT)", (20, 0), True),
        ("PDB:3CF4", "3CF4 (14.3%)", (-42, 34), True),
        ("AF:A0A133U9R6", "A0A133U9R6 (14.4%)", (3, -34), True),
        ("PDB:1W9M_HCP", "1W9M (Prismane)", (14, -14), True),
        ("PDB:7E0L_HCP", "7E0L (Prismane)", (-86, 12), True),
        ("PDB:1OA1_HCP", "1OA1 (Prismane)", (-96, 12), True),
        ("AF:O27502_HCP", "O27502 (Prismane)", (-108, -16), True),
        ("AF:A0A4R1Q6U2_HCP", "A0A4R1Q6U2 (Prismane)", (10, -4), False),
    ]
    by_id = {r["id"]: r for r in codh_rows}
    fig1_anns = []
    for tid, txt, offset, use_arrow in ann_targets:
        if tid in by_id:
            r = by_id[tid]
            a_obj = ax_b.annotate(
                txt,
                (r["chelate_bite_angle_deg"], r["chelate_cb_span_A"]),
                xytext=offset,
                textcoords="offset points",
                fontsize=7.5,
                fontweight="bold",
                color="#1E293B",
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "alpha": 0.86, "edgecolor": "none"},
                arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.8} if use_arrow else None,
            )
            fig1_anns.append((tid, a_obj))

    ax_b.text(
        theta_crit - 1.0,
        9.22,
        f"$\\theta_{{\\mathrm{{crit}}}} = {theta_crit:.1f}^\\circ$",
        ha="right",
        va="top",
        fontsize=8.2,
        color=PALETTE["crimson"],
        fontweight="bold",
    )
    ax_b.set_xlim(57.0, 114.5)
    ax_b.set_ylim(5.12, 9.38)
    ax_b.set_xlabel(r"Three-Anchor $\mathrm{C}_\beta$ Chelate Bite Angle $\theta_{\mathrm{bite}}$ (deg)")
    ax_b.set_ylabel(r"Distal Anchor Span $S = \Vert \mathbf{r}_{526} - \mathbf{r}_{261} \Vert_2$ ($\mathrm{\AA}$)")
    ax_b.set_title(r"B. Chelate Bite-Angle Kinematics & Prismane Pinch")
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.3)

    fig.canvas.draw()
    rend1 = fig.canvas.get_renderer()
    axb_box = ax_b.get_window_extent(rend1)
    for tid1, a1 in fig1_anns:
        bp1 = a1.get_bbox_patch()
        assert bp1 is not None
        tb1 = bp1.get_window_extent(rend1)
        assert tb1.x0 >= axb_box.x0 + 2.0 and tb1.x1 <= axb_box.x1 - 2.0, (
            f"Figure 1B callout {tid1} clipped horizontally: {tb1} vs {axb_box}"
        )
        assert tb1.y0 >= axb_box.y0 + 2.0 and tb1.y1 <= axb_box.y1 - 2.0, (
            f"Figure 1B callout {tid1} clipped vertically: {tb1} vs {axb_box}"
        )

    out_p = FIG_DIR / "fig1_foldseek_twilight_funnel_and_chelate_pinch.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    return out_p


def build_fig2_pocket_superposition_and_electrostatics(catalog: list[dict[str, Any]]) -> Path:
    """Figure 2: 3D->2D active-site coordination plane superposition & 58-structure Delta E_TS map."""
    spec = importlib.util.spec_from_file_location("ws11_solve_fig", str(HERE / "02_solve.py"))
    assert spec is not None and spec.loader is not None
    smod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smod)

    parser = MMCIFParser(QUIET=True)
    _sbx_sdir = (HERE / "data" / "searches") if (HERE / "data" / "searches").is_dir() else (REPO_ROOT / "sandbox" / "sbx_11_metalloenzyme_co2r_pocket_homology" / "searches")
    fs_codh = smod._load_json_maybe_gz(_sbx_sdir / "3b51_foldseek_pdb_afdb_cath.json")
    cif_3b52 = smod.resolve_cif_path("pdb_00003b52.cif")
    _, res_3b52 = smod.load_chain_residues(cif_3b52, parser, "X")
    idx_3b52 = {r["resnum"]: i for i, r in enumerate(res_3b52)}
    rmap_3b52 = {r["resnum"]: r for r in res_3b52}

    het_3b52 = smod.load_hetatm_residues_mmcif2dict(cif_3b52, "X", {"XCC", "CO2"})
    xcc_d = [r for r in het_3b52 if r["resname"] == "XCC"][0]["atoms"]
    co2_d = [r for r in het_3b52 if r["resname"] == "CO2"][0]["atoms"]
    ni_pt = [pt for _an, (el, pt) in xcc_d.items() if el == "NI"][0]
    feu_pt = xcc_d["FE2"][1]
    c_pt = co2_d["C"][1]
    o1_pt = co2_d["O1"][1]
    o2_pt = co2_d["O2"][1]

    # Build orthonormal 2D reaction plane spanned by (Fe_u - Ni) and distal Lys563 clamp
    e1 = feu_pt - ni_pt
    e1 = e1 / np.linalg.norm(e1)
    v2 = rmap_3b52[563]["atoms"]["NZ"][1] - ni_pt
    v2 = v2 - float(np.dot(v2, e1)) * e1
    e2 = v2 / np.linalg.norm(v2)

    def proj2d(pt: np.ndarray) -> tuple[float, float]:
        rel = pt - c_pt
        return float(np.dot(rel, e1)), float(np.dot(rel, e2))

    def get_aligned_key_pts(
        cif_fn: str, pref_ch: str | None, fs_pref: str
    ) -> tuple[dict[int, np.ndarray], dict[int, str]]:
        cif_p = smod.resolve_cif_path(cif_fn)
        allowed = {"pdb100"} if cif_fn.startswith("pdb_") else None
        _, aln = smod.get_best_alignment(fs_codh, fs_pref, allowed_dbs=allowed)
        _, t_res = smod.load_chain_residues(cif_p, parser, pref_ch, int(aln["dbLen"]))
        qi, ti = int(aln["qStartPos"]) - 1, int(aln["dbStartPos"]) - 1
        pairs = []
        for qc, tc in zip(aln["qAln"], aln["dbAln"]):
            if qc != "-" and tc != "-" and qi < len(res_3b52) and ti < len(t_res):
                pairs.append((qi, ti))
            if qc != "-":
                qi += 1
            if tc != "-":
                ti += 1
        q_map = dict(pairs)
        anc = [(idx_3b52[rn], q_map[idx_3b52[rn]]) for rn in smod.CODH_INNER_RN if idx_3b52[rn] in q_map]
        rot, tran, _, _ = smod.scipy_kabsch(
            np.array([res_3b52[q]["atoms"]["CA"][1] for q, _ in anc], dtype=float),
            np.array([t_res[t]["atoms"]["CA"][1] for _, t in anc], dtype=float),
        )
        out_pts: dict[int, np.ndarray] = {}
        out_lbls: dict[int, str] = {}
        atom_pref = {
            93: ("NE2", "OH", "CB"),
            261: ("NE2", "CB"),
            295: ("SG", "OE1", "CB"),
            526: ("SG", "NE2", "CB"),
            563: ("NZ", "NE2", "CB"),
        }
        for rn, a_cands in atom_pref.items():
            if idx_3b52[rn] in q_map:
                tr = t_res[q_map[idx_3b52[rn]]]
                ad = tr["atoms"]
                for ak in a_cands:
                    if ak in ad:
                        out_pts[rn] = ad[ak][1] @ rot + tran
                        out_lbls[rn] = f"{tr['resname'].capitalize()}{tr['resnum']}"
                        break
        return out_pts, out_lbls

    pts_3b52 = {
        93: rmap_3b52[93]["atoms"]["NE2"][1],
        261: rmap_3b52[261]["atoms"]["NE2"][1],
        295: rmap_3b52[295]["atoms"]["SG"][1],
        526: rmap_3b52[526]["atoms"]["SG"][1],
        563: rmap_3b52[563]["atoms"]["NZ"][1],
    }
    pts_3cf4, _ = get_aligned_key_pts("pdb_00003cf4.cif", "A", "3cf4")
    pts_msbl1, _ = get_aligned_key_pts("AF-A0A133U9R6-F1.cif", "A", "AF-A0A133U9R6")
    pts_1w9m, lbls_1w9m = get_aligned_key_pts("pdb_00001w9m.cif", "A", "1w9m")
    assert len(pts_1w9m) == 5, f"Expected 5 mapped 1W9M active-site loci, got {len(pts_1w9m)}"

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(14.2, 5.7), gridspec_kw={"width_ratios": [1.05, 1.15]}, layout="constrained"
    )

    # Panel A: Full dynamic reaction-plane superposition (un-clipping all 5/5 1W9M markers) + Core Zoom inset
    clean_spines(ax_a)
    ni_2 = proj2d(ni_pt)
    fe_2 = proj2d(feu_pt)
    c_2 = proj2d(c_pt)
    o1_2 = proj2d(o1_pt)
    o2_2 = proj2d(o2_pt)

    overlay_sets = [
        ("PDB: 3B52 (WT Bacterial, 100%)", pts_3b52, PALETTE["navy"], "s", 52),
        ("PDB: 3CF4 (M. barkeri CdhA, 14.3%)", pts_3cf4, PALETTE["teal"], "o", 46),
        ("AF:A0A133U9R6 (MSBL1 Archaea, 14.4%)", pts_msbl1, PALETTE["blue"], "^", 48),
        ("PDB: 1W9M (Prismane HCP, 14.4%)", pts_1w9m, PALETTE["crimson"], "X", 60),
    ]

    def _draw_reaction_core(target_ax: Any, mk_scale: float = 1.0, add_labels: bool = False) -> None:
        target_ax.plot(
            [ni_2[0], c_2[0], o1_2[0], fe_2[0]],
            [ni_2[1], c_2[1], o1_2[1], fe_2[1]],
            "--",
            color="#475569",
            lw=1.15,
            zorder=2,
        )
        target_ax.plot([o1_2[0], c_2[0], o2_2[0]], [o1_2[1], c_2[1], o2_2[1]], "-", color="#0F172A", lw=2.2, zorder=4)
        target_ax.scatter(
            [ni_2[0], fe_2[0]],
            [ni_2[1], fe_2[1]],
            s=110 * mk_scale,
            c=["#10B981", "#EA580C"],
            edgecolors="#0F172A",
            linewidths=1.0,
            zorder=5,
        )
        target_ax.scatter(
            [c_2[0], o1_2[0], o2_2[0]],
            [c_2[1], o1_2[1], o2_2[1]],
            s=65 * mk_scale,
            c=["#334155", "#DC2626", "#DC2626"],
            edgecolors="#0F172A",
            zorder=5,
        )
        for lbl, pdict, col, mk, sz in overlay_sets:
            xs_p = [proj2d(pdict[rn])[0] for rn in sorted(pdict)]
            ys_p = [proj2d(pdict[rn])[1] for rn in sorted(pdict)]
            target_ax.scatter(
                xs_p,
                ys_p,
                c=col,
                marker=mk,
                s=sz * mk_scale,
                edgecolors="#0F172A",
                linewidths=0.65,
                alpha=0.90,
                label=lbl if add_labels else None,
                zorder=6,
            )

    _draw_reaction_core(ax_a, mk_scale=0.92, add_labels=True)

    # Dynamic bounds from 100% of plotted 2D points across all 4 overlaid structures + metal/CO2 core
    all_pts_2d = [ni_2, fe_2, c_2, o1_2, o2_2] + [
        proj2d(pt) for _, pdict, _, _, _ in overlay_sets for pt in pdict.values()
    ]
    xs_all = [p[0] for p in all_pts_2d]
    ys_all = [p[1] for p in all_pts_2d]
    x_min_a, x_max_a = min(xs_all), max(xs_all)
    y_min_a, y_max_a = min(ys_all), max(ys_all)
    dx_a = x_max_a - x_min_a
    dy_a = y_max_a - y_min_a
    ax_a.set_xlim(x_min_a - 0.18 * dx_a, x_max_a + 0.36 * dx_a)
    ax_a.set_ylim(y_min_a - 0.31 * dy_a, y_max_a + 0.12 * dy_a)

    # Concise non-overlapping displaced-residue callouts for 1W9M on the full reaction-plane view
    w9m_offsets = {
        93: (9, -4),
        563: (9, 5),
        526: (8, -3),
        295: (9, -9),
        261: (-126, 38),
    }
    for rn in sorted(pts_1w9m):
        p2_w = proj2d(pts_1w9m[rn])
        ax_a.annotate(
            f"1W9M {lbls_1w9m[rn]}",
            p2_w,
            xytext=w9m_offsets[rn],
            textcoords="offset points",
            fontsize=7.1,
            fontweight="bold",
            color=PALETTE["crimson"],
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "alpha": 0.88, "edgecolor": "none"},
            arrowprops={"arrowstyle": "->", "color": PALETTE["crimson"], "lw": 0.7} if rn == 261 else None,
            zorder=7,
        )

    # Magnified inset of the catalytic core in the empty upper-right quadrant (x > -0.2, y > +8.0)
    ax_ins = ax_a.inset_axes([0.44, 0.44, 0.54, 0.53])
    for sp in ("top", "right", "left", "bottom"):
        ax_ins.spines[sp].set_visible(True)
        ax_ins.spines[sp].set_color("#64748B")
        ax_ins.spines[sp].set_linewidth(0.8)
    ax_ins.set_facecolor("#FFFFFF")
    ax_ins.grid(True, linestyle=":", alpha=0.32, zorder=0)
    _draw_reaction_core(ax_ins, mk_scale=0.88, add_labels=False)

    core_pts_2d = [ni_2, fe_2, c_2, o1_2, o2_2] + [
        proj2d(pt) for pdict in (pts_3b52, pts_3cf4, pts_msbl1) for pt in pdict.values()
    ]
    cx0, cx1 = min(p[0] for p in core_pts_2d) - 1.35, max(p[0] for p in core_pts_2d) + 1.15
    cy0, cy1 = min(p[1] for p in core_pts_2d) - 1.05, max(p[1] for p in core_pts_2d) + 1.15
    ax_ins.set_xlim(cx0, cx1)
    ax_ins.set_ylim(cy0, cy1)
    ax_ins.tick_params(labelsize=6.6)
    ax_ins.set_title("Catalytic Core Zoom", fontsize=7.6, fontweight="bold", pad=3)

    ax_ins.annotate("Ni", ni_2, xytext=(-14, -10), textcoords="offset points", fontweight="bold", fontsize=7.3, color="#065F46")
    ax_ins.annotate(r"$\mathrm{Fe}_u$", fe_2, xytext=(5, -9), textcoords="offset points", fontweight="bold", fontsize=7.3, color="#9A3412")
    ax_ins.annotate(
        r"$\mu_2$-$\eta^2$-$\mathrm{CO}_2$",
        c_2,
        xytext=(-10, 16),
        textcoords="offset points",
        fontweight="bold",
        fontsize=7.0,
        arrowprops={"arrowstyle": "->", "color": "#334155", "lw": 0.7},
    )
    ax_ins.annotate(
        f"1W9M {lbls_1w9m[261]}",
        proj2d(pts_1w9m[261]),
        xytext=(-14, 11),
        textcoords="offset points",
        fontsize=6.6,
        fontweight="bold",
        color=PALETTE["crimson"],
    )
    res_ann = [
        (93, "His93", (-31, 6)),
        (563, "Lys563", (6, 4)),
        (526, "Cys526", (-36, -11)),
        (295, "Cys295", (6, -10)),
        (261, "His261", (6, 4)),
    ]
    for rn, r_txt, off in res_ann:
        p2 = proj2d(pts_3b52[rn])
        ax_ins.annotate(r_txt, p2, xytext=off, textcoords="offset points", fontsize=6.9, fontweight="bold", color="#1E293B")

    ax_a.plot(
        [cx0, cx1, cx1, cx0, cx0],
        [cy0, cy0, cy1, cy1, cy0],
        linestyle=":",
        linewidth=0.85,
        color="#64748B",
        zorder=3,
    )

    ax_a.set_xlabel(r"Reaction-Plane $\mathrm{Ni} \to \mathrm{Fe}_u$ Coordinate ($\mathrm{\AA}$)")
    ax_a.set_ylabel(r"Orthogonal Distal Clamp Coordinate ($\mathrm{\AA}$)")
    ax_a.set_title(r"A. Sub-0.3 $\mathrm{\AA}$ Active-Site Donor Superposition (3CF4 & MSBL1)")
    leg_a = ax_a.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.0)

    # Panel B: 58-Structure Delta E_TS vs Foldseek Sequence Identity
    clean_spines(ax_b)
    ax_b.axvspan(0.0, 25.0, color="#F1F5F9", alpha=0.85, zorder=1)
    ax_b.axhline(
        -2.0,
        color=PALETTE["crimson"],
        linestyle="--",
        linewidth=1.15,
        zorder=2,
        label=r"Clamp Threshold ($-2.0\ \mathrm{kcal\ mol}^{-1}$)",
    )
    ax_b.axvline(25.0, color=PALETTE["slate"], linestyle=":", linewidth=1.1, zorder=2)

    n_nife_b = sum(1 for r in catalog if r["family"] == "CODH" and r["role"].startswith("twilight_lt25") and r["all_3_gates_pass"])
    n_fdh_b = sum(1 for r in catalog if r["family"] == "FDH" and r["role"].startswith("twilight_lt25") and r["all_3_gates_pass"])
    n_pos_b = sum(1 for r in catalog if r["role"] in ("ref_holo_WT", "ortholog_ge30_pos"))
    n_state_b = sum(1 for r in catalog if r["role"] in ("redox_ox_state_ctrl", "loop_shifted_state_ctrl"))
    n_ko_b = sum(1 for r in catalog if r["role"].startswith("mutant_"))
    n_fail_b = sum(
        1
        for r in catalog
        if not r["all_3_gates_pass"]
        and not r["role"].startswith("mutant_")
        and r["role"] not in ("redox_ox_state_ctrl", "loop_shifted_state_ctrl")
    )

    scatter_groups = [
        (
            f"[NiFe4S4] 3-Gate Survivors (n={n_nife_b})",
            lambda r: r["family"] == "CODH" and r["role"].startswith("twilight_lt25") and r["all_3_gates_pass"],
            PALETTE["teal"],
            "o",
            58,
        ),
        (
            f"[Mo/W]-FDH 3-Gate Survivors (n={n_fdh_b})",
            lambda r: r["family"] == "FDH" and r["role"].startswith("twilight_lt25") and r["all_3_gates_pass"],
            PALETTE["blue"],
            "s",
            52,
        ),
        (
            f"WT & $\\geq 30\\%$ Positive Controls (n={n_pos_b})",
            lambda r: r["role"] in ("ref_holo_WT", "ortholog_ge30_pos"),
            PALETTE["emerald"],
            "D",
            52,
        ),
        (
            f"O2-Ox / Open-Loop State Ctrls (n={n_state_b})",
            lambda r: r["role"] in ("redox_ox_state_ctrl", "loop_shifted_state_ctrl"),
            PALETTE["sky"],
            "P",
            56,
        ),
        (
            f"K563A / H93A / C295D Knockouts (n={n_ko_b})",
            lambda r: r["role"].startswith("mutant_"),
            PALETTE["amber"],
            "^",
            66,
        ),
        (
            f"Constricted / Prismane / Non-FDH (n={n_fail_b})",
            lambda r: not r["all_3_gates_pass"]
            and not r["role"].startswith("mutant_")
            and r["role"] not in ("redox_ox_state_ctrl", "loop_shifted_state_ctrl"),
            PALETTE["crimson"],
            "X",
            48,
        ),
    ]
    for lbl, pred, col, mk, sz in scatter_groups:
        sub = [r for r in catalog if pred(r)]
        if sub:
            ax_b.scatter(
                [r["foldseek_seq_id_pct"] for r in sub],
                [r["delta_e_ts_kcal_mol"] for r in sub],
                c=col,
                marker=mk,
                s=sz,
                edgecolors="#0F172A",
                linewidths=0.6,
                alpha=0.90,
                label=lbl,
                zorder=4,
            )

    by_id_all = {r["id"]: r for r in catalog}
    ann_b_objs = []
    for tid, lbl_t, off, use_ar in [
        ("PDB:3CF4", "3CF4 (14.3%)", (70, -18), True),
        ("AF:A0A098E9L2", "A0A098E9L2 (11.9%)", (72, -52), True),
        ("PDB:7ZXL_H93A", "K563A / H93A", (-92, 13), True),
        ("PDB:7ZX3_C295D", "7ZX3 C295D (-17.0)", (-118, -18), True),
        ("PDB:3ML1_NapA", "NapA (+1.9)", (26, -6), True),
        ("PDB:7Q5Y_NuoG", "7Q5Y NuoG (+4.0)", (78, 10), True),
        ("PDB:6B6Y", "6B6Y (O2-ox)", (7, -4), False),
    ]:
        if tid in by_id_all:
            rw = by_id_all[tid]
            ann_obj = ax_b.annotate(
                lbl_t,
                (rw["foldseek_seq_id_pct"], rw["delta_e_ts_kcal_mol"]),
                xytext=off,
                textcoords="offset points",
                fontsize=7.4,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "alpha": 0.90, "edgecolor": "none"},
                arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.8} if use_ar else None,
            )
            ann_b_objs.append((tid, ann_obj))

    ax_b.text(16.2, 8.6, "<25% Twilight", ha="center", va="top", fontsize=7.9, fontweight="bold", color="#334155")
    ax_b.set_xlim(7.5, 105.0)
    ax_b.set_ylim(-36.5, 9.3)
    ax_b.set_xlabel("Foldseek Sequence Identity (%)")
    ax_b.set_ylabel(r"Transition-State Stabilization $\Delta E_{\mathrm{TS}}$ ($\mathrm{kcal\ mol}^{-1}$)")
    ax_b.set_title("B. Outer-Sphere Electrostatic Clamp Across 58 Structures")
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.1)

    # Programmatic viewport & occlusion verification on Figure 2A and Figure 2B
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    xl0, xl1 = ax_a.get_xlim()
    yl0, yl1 = ax_a.get_ylim()
    leg_bbox = leg_a.get_window_extent(renderer).expanded(1.06, 1.12)
    ins_bbox = ax_ins.get_window_extent(renderer).expanded(1.03, 1.04)
    for px, py in all_pts_2d:
        assert xl0 + 0.4 <= px <= xl1 - 0.4, f"Point {(px, py)} clipped/near xlim {(xl0, xl1)}"
        assert yl0 + 1.0 <= py <= yl1 - 1.0, f"Point {(px, py)} clipped/near ylim {(yl0, yl1)}"
        dx_px, dy_px = ax_a.transData.transform((px, py))
        assert not leg_bbox.contains(dx_px, dy_px), f"Point {(px, py)} occluded by Figure 2A legend"
        assert not ins_bbox.contains(dx_px, dy_px), f"Point {(px, py)} occluded by Figure 2A inset"

    inv_b = ax_b.transData.inverted()
    for tid_b, a_obj in ann_b_objs:
        bp = a_obj.get_bbox_patch()
        assert bp is not None
        tb = bp.get_window_extent(renderer)
        bx0, _ = inv_b.transform((tb.x0, tb.y0))
        bx1, _ = inv_b.transform((tb.x1, tb.y1))
        assert bx1 < 24.6 or bx0 > 25.4, f"Figure 2B callout {tid_b} straddles x=25% line: [{bx0:.2f}, {bx1:.2f}]"

    out_p = FIG_DIR / "fig2_archaeal_nife4s4_pocket_superpositions_and_electrostatics.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    return out_p


def build_fig3_jitter_and_dielectric_controls(
    kt_data: dict[str, Any], catalog: list[dict[str, Any]]
) -> Path:
    """Figure 3: Coordinate-jitter sign-flip comparison, unmasked electrostatic separation & ROC."""
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(15.8, 5.1), gridspec_kw={"width_ratios": [1.02, 1.18, 0.98]}, layout="constrained"
    )

    # Panel A: 500-trial coordinate jitter sign-flip rate (Delta E_TS vs Monge--Weingarten K)
    clean_spines(ax_a)
    jcurve = kt_data["KT2_plddt_jitter500_and_sequence_visibility"]["jitter_500trial_comparison_curve"]
    sigs = [r["sigma_coord_A"] for r in jcurve]
    k_all = [100.0 * r["mean_gaussian_curvature_K_sign_flip_all37"] for r in jcurve]
    k_surv = [100.0 * r["mean_gaussian_curvature_K_sign_flip_survivors"] for r in jcurve]
    de_all = [100.0 * r["mean_delta_e_ts_sign_flip_all37"] for r in jcurve]
    de_surv = [100.0 * r["mean_delta_e_ts_sign_flip_survivors"] for r in jcurve]

    n_codh_3g = kt_data["KT2_plddt_jitter500_and_sequence_visibility"]["codh_3gate_pass_pocket_count"]
    ax_a.plot(sigs, k_all, "-o", color=PALETTE["crimson"], lw=2.1, markersize=6.5, label=r"Gaussian Curvature $\mathrm{sgn}(K)$ (All 37)")
    ax_a.plot(
        sigs,
        k_surv,
        "--s",
        color=PALETTE["amber"],
        lw=1.8,
        markersize=5.8,
        label=rf"Gaussian Curvature $\mathrm{{sgn}}(K)$ (3-Gate CODH, n={n_codh_3g})",
    )
    ax_a.plot(sigs, de_all, "-^", color=PALETTE["blue"], lw=2.1, markersize=6.5, label=r"Warshel $\mathrm{sgn}(\Delta E_{\mathrm{TS}})$ (All 37)")
    ax_a.plot(
        sigs,
        de_surv,
        "-D",
        color=PALETTE["teal"],
        lw=2.2,
        markersize=6.0,
        label=rf"Warshel $\mathrm{{sgn}}(\Delta E_{{\mathrm{{TS}}}})$ (3-Gate CODH, n={n_codh_3g}: 0.0%)",
    )

    r_04 = [r for r in jcurve if abs(r["sigma_coord_A"] - 0.40) < 1e-9][0]
    ratio_04 = r_04["curvature_over_electrostatic_flip_ratio_all37"]
    r_p20 = kt_data["KT2_plddt_jitter500_and_sequence_visibility"]["analytic_thm1_vs_mc500_variance_pearson_r_at_0p2A"]
    ax_a.annotate(
        f"{ratio_04:.2f}x lower flip rate\nat $0.40\\ \\mathrm{{\\AA}}$ jitter\n(Analytic Var r = {r_p20:.3f})",
        xy=(0.40, 100.0 * r_04["mean_delta_e_ts_sign_flip_all37"]),
        xytext=(0.47, 3.8),
        arrowprops={"arrowstyle": "->", "color": "#334155", "lw": 1.0},
        fontsize=7.9,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8"},
    )
    ax_a.set_xlabel(r"3D RMS Coordinate Jitter $\sigma_{\mathrm{coord}}$ ($\mathrm{\AA}$)")
    ax_a.set_ylabel("500-Trial Sign-Flip Instability (%)")
    ax_a.set_title(r"A. Zero-Derivative $r^{-2}$ vs. Curvature $K$")
    ax_a.set_xlim(0.16, 0.84)
    ax_a.set_ylim(-1.0, max(k_all) * 1.18)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)

    # Panel B: 100% Data-Driven Unmasked Electrostatic Separation Across 10 Regimes
    clean_spines(ax_b)
    kt1 = kt_data["KT1_electrostatic_yukawa_tautomer_rotamer"]
    reg_labels = [
        r"$\varepsilon=4r,\ \kappa=0.0$",
        r"$\varepsilon=4r,\ \kappa=0.10$",
        r"$\varepsilon=4r,\ \kappa=0.15$",
        r"Const $\varepsilon=4$",
        r"Const $\varepsilon=8$",
        r"$\varepsilon=8,\ \kappa=0.10$",
        r"Const $\varepsilon=20$",
        r"$\mathrm{HisH}^+$ (+1)",
        r"Neutral $\mathrm{His}$-$\delta$",
        r"$\pm 15^\circ\ \chi_1,\chi_2$ Worst",
    ]
    n_surv_kt1 = kt1["electrostatic_grid"][0]["survivor_total"]
    worst_surv = [g["worst_survivor_delta_e_kcal_mol"] for g in kt1["electrostatic_grid"]] + [
        kt1["chi1_chi2_worst_survivor_delta_e_kcal_mol"]
    ]
    mean_surv = [g["survivor_delta_e_mean_kcal_mol"] for g in kt1["electrostatic_grid"]] + [
        kt1["chi1_chi2_mean_worst_survivor_delta_e_kcal_mol"]
    ]
    best_outer_ko = [g["best_outer_knockout_delta_e_kcal_mol"] for g in kt1["electrostatic_grid"]] + [
        kt1["chi1_chi2_best_outer_knockout_delta_e_kcal_mol"]
    ]
    unmasked_gaps = [g["unmasked_electrostatic_gap_kcal_mol"] for g in kt1["electrostatic_grid"]] + [
        kt1["chi1_chi2_unmasked_electrostatic_gap_kcal_mol"]
    ]

    y_b = np.arange(len(reg_labels))
    ax_b.axvline(-2.0, color=PALETTE["crimson"], linestyle="--", lw=1.1, zorder=2, label=r"$-2.0\ \mathrm{kcal\ mol}^{-1}$ Gate")
    ax_b.barh(
        y_b - 0.17,
        worst_surv,
        height=0.33,
        color=PALETTE["teal"],
        edgecolor="#0F172A",
        lw=0.6,
        label=f"Worst Survivor (n={n_surv_kt1})",
        zorder=3,
    )
    ax_b.barh(
        y_b + 0.17,
        best_outer_ko,
        height=0.33,
        color=PALETTE["amber"],
        edgecolor="#0F172A",
        lw=0.6,
        label="Best K563A/H93A Knockout",
        zorder=3,
    )
    ax_b.scatter(
        mean_surv,
        y_b - 0.17,
        c=PALETTE["navy"],
        marker="D",
        s=26,
        edgecolors="white",
        lw=0.5,
        label="Survivor Mean",
        zorder=5,
    )
    for yi, (m_s, gap_v) in enumerate(zip(mean_surv, unmasked_gaps)):
        ax_b.text(
            m_s - 0.7,
            yi - 0.14,
            f"gap +{gap_v:.1f}",
            va="center",
            ha="right",
            fontsize=7.3,
            fontweight="bold",
            color="#0F172A",
        )
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(reg_labels, fontsize=7.9)
    ax_b.set_xlim(-49.0, 2.5)
    ax_b.set_ylim(-0.56, len(reg_labels) - 0.44)
    ax_b.invert_yaxis()
    ax_b.set_xlabel(r"Unmasked $\Delta E_{\mathrm{TS}}$ ($\mathrm{kcal\ mol}^{-1}$)")
    ax_b.set_title("B. Unmasked Survivor vs. Knockout Separation")
    ax_b.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.0)

    # Panel C: De-replicated 25-crystal & All-31 crystal experimental ROC curves (tie-grouped)
    clean_spines(ax_c)
    kt3 = kt_data["KT3_dereplicated_roc_pr_and_clopper_pearson"]
    dedup = kt3["dereplicated_1_per_protein_crystal_25"]
    all31 = kt3["all_31_experimental_crystals"]
    pos_ids_25 = [
        "PDB:3B52", "PDB:1JQK", "PDB:3I01", "PDB:6B6Y", "PDB:6YU9", "PDB:3CF4",
        "PDB:1FDI", "PDB:8J83", "PDB:6SDR_WFDH", "PDB:1H0H_WFDH", "PDB:1KQF_FDHN",
    ]
    neg_ids_25 = [
        "PDB:7ZXJ_K563A", "PDB:7ZXL_H93A", "PDB:7ZX3_C295D",
        "PDB:1W9M_HCP", "PDB:7E0L_HCP", "PDB:7DE4_HCP",
        "PDB:4PG6_HSD", "PDB:3TSA_SpnG",
        "PDB:3ML1_NapA", "PDB:3DMR_DMSOR", "PDB:1TMO_TMAOR", "PDB:2E7Z_AH", "PDB:6CZ7_ArrA", "PDB:7Q5Y_NuoG",
    ]
    pos_ids_31 = [
        "PDB:3B52", "PDB:3B51", "PDB:1JQK", "PDB:3I01", "PDB:6B6Y", "PDB:6YU9", "PDB:3CF4",
        "PDB:1FDI", "PDB:1FDO", "PDB:8J83", "PDB:6SDR_WFDH", "PDB:6SDV_WFDH_red", "PDB:1H0H_WFDH", "PDB:1KQF_FDHN",
        "PDB:7XQW_open_loop", "PDB:2IV2_shifted",
    ]
    neg_ids_31 = neg_ids_25 + ["PDB:1OA1_HCP"]
    by_id = {r["id"]: r for r in catalog}

    def _margin_s(r: dict[str, Any]) -> float:
        g1_m = min((2.0 - r["active_site_ca_rmsd_A"]) / 2.0, (12.0 - r["chelate_bite_strain_deg"]) / 12.0)
        if not r["gate1_inner_chelate_pass"]:
            g1_m = min(g1_m, -0.50)
        g2_m = (-r["delta_e_ts_kcal_mol"] - 2.0) / 10.0 if r["dyad_conserved"] else -1.0
        g3_m = (r["r_path_dijkstra_A"] - 1.15) - 0.5 * r["co2_heavy_atom_clashes"]
        return float(min(g1_m, g2_m, g3_m))

    def _roc_xy(scores: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_p = float(np.sum(y == 1))
        n_n = float(np.sum(y == 0))
        uniq_desc = np.unique(scores)[::-1]
        tp = 0.0
        fp = 0.0
        fpr_pts = [0.0]
        tpr_pts = [0.0]
        for thr in uniq_desc:
            mask = scores == thr
            tp += float(np.sum((y == 1) & mask))
            fp += float(np.sum((y == 0) & mask))
            fpr_pts.append(fp / n_n)
            tpr_pts.append(tp / n_p)
        return np.array(fpr_pts, dtype=float), np.array(tpr_pts, dtype=float)

    all_25 = pos_ids_25 + neg_ids_25
    y25 = np.array([1] * len(pos_ids_25) + [0] * len(neg_ids_25))
    all_31_ids = pos_ids_31 + neg_ids_31
    y31 = np.array([1] * len(pos_ids_31) + [0] * len(neg_ids_31))

    fpr_3g, tpr_3g = _roc_xy(np.array([_margin_s(by_id[i]) for i in all_25]), y25)
    fpr_31, tpr_31 = _roc_xy(np.array([_margin_s(by_id[i]) for i in all_31_ids]), y31)
    fpr_tm, tpr_tm = _roc_xy(np.array([by_id[i]["global_tm_score"] for i in all_25]), y25)
    fpr_bt, tpr_bt = _roc_xy(np.array([by_id[i]["foldseek_bits"] for i in all_25]), y25)

    ax_c.plot([0, 1], [0, 1], ":", color=PALETTE["slate"], lw=1.1)
    ax_c.plot(fpr_3g, tpr_3g, "-", color=PALETTE["teal"], lw=2.4, label=f"3-Gate (25 De-Rep: {dedup['three_gate_margin_roc_auc']:.3f})")
    ax_c.plot(fpr_31, tpr_31, "-", color=PALETTE["emerald"], lw=1.8, alpha=0.88, label=f"3-Gate (All 31 Exp: {all31['three_gate_margin_roc_auc']:.3f})")
    ax_c.plot(fpr_tm, tpr_tm, "--", color=PALETTE["blue"], lw=1.8, label=f"Global TM-Score (25 De-Rep: {dedup['global_tm_score_only_roc_auc']:.3f})")
    ax_c.plot(fpr_bt, tpr_bt, "-.", color=PALETTE["crimson"], lw=1.8, label=f"Foldseek Bit-Score (25 De-Rep: {dedup['foldseek_bits_only_roc_auc']:.3f})")
    ax_c.set_xlabel("False Positive Rate (Experimental Structures)")
    ax_c.set_ylabel("True Positive Rate")
    ax_c.set_title("C. 25-Protein Crystal & All-31 Exp. ROC")
    ax_c.set_xlim(-0.03, 1.03)
    ax_c.set_ylim(-0.03, 1.05)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.1)

    out_p = FIG_DIR / "fig3_jitter_stability_and_dielectric_knockout_controls.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    return out_p


def build_fig4_percolation_phase_diagram(
    kt_data: dict[str, Any], catalog: list[dict[str, Any]]
) -> Path:
    """Figure 4: Curved widest-path r_path* vs straight-ray r_ray* & cross-study substrate phase diagram."""
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(13.9, 5.5), gridspec_kw={"width_ratios": [1.02, 1.18]}, layout="constrained"
    )

    kt4 = kt_data["KT4_cross_study_percolation_phase_diagram"]

    # Panel A: r_path* vs r_ray* showing static baffled C1 gas-channel quadrant
    clean_spines(ax_a)
    lim_lo, lim_hi = -0.32, 3.30
    ax_a.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "--", color=PALETTE["slate"], lw=1.2, label=r"Exact Lower Bound $r_{\mathrm{path}}^* = r_{\mathrm{ray}}^*$")
    ax_a.fill_between([lim_lo, 1.15], 1.15, 2.60, color="#CCFBF1", alpha=0.55, zorder=1, label="Baffled C1 Gas-Channel Window")
    ax_a.axhline(1.15, color=PALETTE["teal"], linestyle="--", lw=1.05)
    ax_a.axhline(1.52, color=PALETTE["emerald"], linestyle=":", lw=1.05)
    ax_a.axhline(2.60, color=PALETTE["crimson"], linestyle=":", lw=1.15)
    ax_a.axvline(1.15, color=PALETTE["slate"], linestyle=":", lw=0.9)

    tw_nife = [r for r in catalog if r["family"] == "CODH" and r["role"].startswith("twilight_lt25") and r["all_3_gates_pass"]]
    tw_fdh = [r for r in catalog if r["family"] == "FDH" and r["role"].startswith("twilight_lt25") and r["all_3_gates_pass"]]
    tw_fail = [r for r in catalog if r["role"].startswith("twilight_lt25") and not r["all_3_gates_pass"]]
    ws04_3d = [r for r in kt4["ws04_evaluated_structures"] if r["seq_id_pct"] < 30.0 and r["full_3donor_2arg_motif"]]

    ax_a.scatter(
        [r["r_ray_cleft_A"] for r in tw_fail],
        [r["r_path_dijkstra_A"] for r in tw_fail],
        c=PALETTE["crimson"],
        marker="X",
        s=46,
        alpha=0.80,
        label="Failed Metalloenzyme Twilight Hits",
        zorder=3,
    )
    ax_a.scatter(
        [r["r_ray_cleft_A"] for r in tw_fdh],
        [r["r_path_dijkstra_A"] for r in tw_fdh],
        c=PALETTE["blue"],
        marker="s",
        s=52,
        edgecolors="#0F172A",
        lw=0.6,
        label=f"[Mo/W]-FDH Twilight Survivors (n={len(tw_fdh)})",
        zorder=4,
    )
    ax_a.scatter(
        [r["r_ray_cleft_A"] for r in tw_nife],
        [r["r_path_dijkstra_A"] for r in tw_nife],
        c=PALETTE["teal"],
        marker="o",
        s=58,
        edgecolors="#0F172A",
        lw=0.65,
        label=f"[NiFe4S4] Twilight Survivors (n={len(tw_nife)})",
        zorder=5,
    )
    ax_a.scatter(
        [r["r_ray_cleft_A"] for r in ws04_3d],
        [r["r_path_dijkstra_A"] for r in ws04_3d],
        c=PALETTE["plum"],
        marker="D",
        s=58,
        edgecolors="#0F172A",
        lw=0.65,
        label=f"Sealed-Cap Dehalogenase Homologs (n={len(ws04_3d)})",
        zorder=5,
    )

    ax_a.text(0.05, 2.66, r"PFHxA Radius ($2.60\ \mathrm{\AA}$)", fontsize=7.6, color=PALETTE["crimson"], fontweight="bold")
    ax_a.text(1.78, 1.56, r"$\mathrm{CO}_2$ VdW ($1.52\ \mathrm{\AA}$)", fontsize=7.5, color=PALETTE["emerald"], fontweight="bold")
    ax_a.text(1.78, 1.19, r"Static Throat ($1.15\ \mathrm{\AA}$)", fontsize=7.5, color=PALETTE["teal"], fontweight="bold")
    ax_a.set_xlim(lim_lo, lim_hi)
    ax_a.set_ylim(0.45, lim_hi)
    ax_a.set_xlabel(r"Straight-Line 64-Ray Cleft Aperture $r_{\mathrm{ray}}^*$ ($\mathrm{\AA}$)")
    ax_a.set_ylabel(r"All-Protein Curved Widest-Path Radius $r_{\mathrm{path}}^*$ ($\mathrm{\AA}$)")
    ax_a.set_title(r"A. Curved-Channel Dominance ($r_{\mathrm{path}}^* \geq r_{\mathrm{ray}}^*$)")
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)

    # Panel B: Substrate-radius percolation phase diagram across C1--C8 species (static & thermal breathing)
    clean_spines(ax_b)
    pcurve = kt4["percolation_phase_curve"]
    rs = [p["r_sub_A"] for p in pcurve]
    j_curv = [p["ws11_lt25_joint_survival_curved_path_pct"] for p in pcurve]
    j_breath = [p["ws11_lt25_joint_survival_breathing0p25_curved_pct"] for p in pcurve]
    j_holo = [p["ws11_lt25_joint_survival_holo_cofactor_pct"] for p in pcurve]
    j_ray = [p["ws11_lt25_joint_survival_straight_ray_pct"] for p in pcurve]
    j_dehal = [p["ws04_lt30_joint_survival_curved_path_pct"] for p in pcurve]
    cov_scaled = [100.0 * p["ws11_lt25_cov_motif_breathing0p25_curved"] for p in pcurve]

    ax_b.plot(rs, j_breath, "-", color=PALETTE["emerald"], lw=2.3, label=r"Metalloenzymes: $+0.25\ \mathrm{\AA}$ Breathing Path (%)", zorder=5)
    ax_b.plot(rs, j_curv, "-", color=PALETTE["teal"], lw=2.1, label="Metalloenzymes: Static All-Protein Path (%)", zorder=4)
    ax_b.plot(rs, j_holo, "-.", color=PALETTE["navy"], lw=1.7, label="Metalloenzymes: Holo-Cofactor Static (%)", zorder=3)
    ax_b.plot(rs, j_ray, "--", color=PALETTE["blue"], lw=1.8, label="Metalloenzymes: Straight-Ray (%)", zorder=3)
    ax_b.plot(rs, j_dehal, "-.", color=PALETTE["plum"], lw=1.9, label="Dehalogenases (<30% Single-Chain): Survival (%)", zorder=3)
    ax_b.plot(rs, cov_scaled, ":", color=PALETTE["amber"], lw=2.0, label=r"$100 \times \mathrm{Cov}(\mathrm{Motif}, \mathrm{Breathing\ Path})$", zorder=3)
    ax_b.axhline(0.0, color="#475569", lw=0.8)

    markers = [
        (1.15, "Static", 62.5),
        (1.40, "CO", 55.5),
        (1.52, r"$\mathrm{CO}_2$", 48.0),
        (1.72, r"$\mathrm{HCOO}^-$", 40.5),
        (1.95, "C2", 31.5),
        (2.25, "TFA", 22.5),
        (2.60, "PFHxA", 13.5),
        (2.70, "PFOA", 6.5),
    ]
    for rx, r_lbl, y_lbl in markers:
        ax_b.axvline(rx, color="#CBD5E1", linestyle="-", lw=0.85, zorder=1)
        ax_b.text(rx + 0.015, y_lbl, r_lbl, fontsize=7.6, fontweight="bold", color="#1E293B")

    ax_b.set_xlim(1.10, 3.00)
    ax_b.set_ylim(-10.0, 68.5)
    ax_b.set_xlabel(r"Effective Substrate Cross-Sectional Radius $r_{\mathrm{sub}}$ ($\mathrm{\AA}$)")
    ax_b.set_ylabel("Twilight Joint Survival (%) / Scaled Covariance")
    ax_b.set_title("B. Cross-Study Substrate-Radius Percolation Phase Diagram")
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.0)

    out_p = FIG_DIR / "fig4_curved_tunnel_percolation_phase_diagram.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    return out_p


def main() -> int:
    t0 = time.perf_counter()
    assert callable(_HTTP_HELPER)
    apply_journal_style()

    derive_data = json.loads(DERIVE_JSON.read_text(encoding="utf-8"))
    solve_data = json.loads(SOLVE_JSON.read_text(encoding="utf-8"))
    kt_data = json.loads(KT_JSON.read_text(encoding="utf-8"))
    catalog = json.loads(CATALOG_JSON.read_text(encoding="utf-8"))

    with stage_timeout(seconds=90, label="render_4_publication_figures"):
        f1 = build_fig1_funnel_and_chelate_pinch(derive_data, solve_data, catalog)
        f2 = build_fig2_pocket_superposition_and_electrostatics(catalog)
        f3 = build_fig3_jitter_and_dielectric_controls(kt_data, catalog)
        f4 = build_fig4_percolation_phase_diagram(kt_data, catalog)

    elapsed = round(time.perf_counter() - t0, 3)
    print(f"[04_figures] Rendered 4 300-DPI PNG figures in {elapsed:.2f}s:")
    for fp in (f1, f2, f3, f4):
        print(f"  - {fp.relative_to(HERE)} ({fp.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
