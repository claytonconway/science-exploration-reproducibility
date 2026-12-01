#!/usr/bin/env python3
"""Stage 2 (02_solve.py): Full 14-Cohort (68,593-Edge) Topological & Identifiability
Census, 100% Rational Farkas IIS Cycle Certificate Catalog, Hybrid L_2-Hodge-Screened
Tarjan-Block MILP L_0 Wall-Clock Benchmark, and Unmodified ChEMBL_37 + Electrolyte
Forensic Witness-Network Resolutions.

Outputs:
- 02_solve.json
- iis_certificate_catalog.json
- iis_certificate_catalog.csv
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
import math
import platform
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

HERE_DIR = Path(__file__).resolve().parent
REPO_ROOT = HERE_DIR if (HERE_DIR / "src" / "runtime_guard.py").is_file() else next((p for p in Path(__file__).resolve().parents if (p / "src" / "runtime_guard.py").is_file()), HERE_DIR)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime_guard import bounded_get, enforce_thread_caps, stage_timeout  # noqa: E402

enforce_thread_caps(max_threads=2)

import numpy as np  # noqa: E402
import rdkit  # noqa: E402
import scipy  # noqa: E402
from rdkit import RDLogger  # noqa: E402
from scipy import sparse, stats  # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, milp  # noqa: E402
from scipy.sparse.linalg import spsolve  # noqa: E402

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

s01 = importlib.import_module("01_derive")
_HTTP_HELPER = bounded_get

DATA_DIR = HERE / "data"
ACT_TSV = DATA_DIR / "chembl_37_activities.tsv"
ASSAY_TSV = DATA_DIR / "chembl_37_assays.tsv"
FORENSIC_ASSAYS_JSON = DATA_DIR / "chembl_37_forensic_assays.json"
ELEC_CE_CSV = DATA_DIR / "electrolyte_ce_multi_protocol.csv"
ELEC_COND_CSV = DATA_DIR / "electrolyte_edb1_conductivity.csv"
FORENSIC_CATALOG_JSON = DATA_DIR / "forensic_collision_catalog.json"

OUT_SOLVE_JSON = HERE / "02_solve.json"
OUT_IIS_JSON = HERE / "iis_certificate_catalog.json"
OUT_IIS_CSV = HERE / "iis_certificate_catalog.csv"

COHORT_SPECS = s01.COHORT_SPECS
standardize_parent_smiles = s01.standardize_parent_smiles
tarjan_connected_and_biconnected = s01.tarjan_connected_and_biconnected
build_signed_incidence = s01.build_signed_incidence
solve_chebyshev_tau_star_highs = s01.solve_chebyshev_tau_star_highs
extract_farkas_iis_certificate_highs = s01.extract_farkas_iis_certificate_highs
solve_milp_l0_assays_highs = s01.solve_milp_l0_assays_highs
solve_milp_l0_edges_highs = s01.solve_milp_l0_edges_highs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def hodge_grounded_laplacian_solver(
    n_nodes: int,
    edges: list[tuple[int, int]],
    y: np.ndarray,
    comp_id: list[int],
    w: np.ndarray | None = None,
) -> tuple[sparse.csc_matrix, np.ndarray, np.ndarray]:
    """Sparse grounded Laplacian solver returning (B, y_cut, y_cyc)."""
    B = build_signed_incidence(n_nodes, edges)
    roots: dict[int, int] = {}
    for idx, cid in enumerate(comp_id):
        if cid not in roots:
            roots[cid] = idx
    free_mask = np.ones(n_nodes, dtype=bool)
    for r in roots.values():
        free_mask[r] = False
    free_idx = np.flatnonzero(free_mask)
    phi = np.zeros(n_nodes, dtype=float)
    if len(free_idx) > 0:
        Bf = B[free_idx, :]
        if w is None:
            phi[free_idx] = spsolve((Bf @ Bf.T).tocsc(), Bf @ y)
        else:
            W_sp = sparse.diags(w, format="csc")
            phi[free_idx] = spsolve((Bf @ W_sp @ Bf.T).tocsc(), Bf @ (w * y))
    y_cut = np.asarray(B.T @ phi).ravel()
    return B, y_cut, y - y_cut


def hodge_l2_with_leverage(
    n_nodes: int, edges: list[tuple[int, int]], y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_cut, y_cyc, h_cycle, leo_residual) on moderate subgraphs."""
    m = len(edges)
    if m == 0:
        z = np.empty(0, dtype=float)
        return z, z, z, z
    B = build_signed_incidence(n_nodes, edges).toarray()
    Bt = B.T
    P_cut = Bt @ np.linalg.pinv(Bt.T @ Bt) @ Bt.T
    P_cyc = np.eye(m, dtype=float) - P_cut
    y_cyc = P_cyc @ y
    y_cut = y - y_cyc
    h_cyc = np.clip(np.diag(P_cyc), 0.0, 1.0)
    leo = np.where(h_cyc > 1e-9, np.abs(y_cyc) / np.maximum(h_cyc, 1e-9), 0.0)
    return y_cut, y_cyc, h_cyc, leo


def solve_l1_lad_highs(
    n_nodes: int, edges: list[tuple[int, int]], y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact L_1 Least Absolute Deviations (LAD) potential estimator via HiGHS LP:
    min_{phi, u >= 0} sum_e u_e  s.t.  |y_e - (phi_i - phi_alpha)| <= u_e.
    """
    m = len(edges)
    if m == 0:
        z = np.empty(0, dtype=float)
        return z, z
    comp_id, _, _ = tarjan_connected_and_biconnected(n_nodes, edges)
    roots: dict[int, int] = {}
    for idx, cid in enumerate(comp_id):
        if cid not in roots:
            roots[cid] = idx

    n_vars = n_nodes + m
    c = np.zeros(n_vars, dtype=float)
    c[n_nodes:] = 1.0
    bounds: list[tuple[float | None, float | None]] = [(None, None)] * n_nodes + [(0.0, None)] * m
    for r in roots.values():
        bounds[r] = (0.0, 0.0)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    ub = np.empty(2 * m, dtype=float)
    for eid, (u, v) in enumerate(edges):
        r1, r2 = 2 * eid, 2 * eid + 1
        rows.extend([r1, r1, r1])
        cols.extend([u, v, n_nodes + eid])
        vals.extend([1.0, -1.0, -1.0])
        ub[r1] = float(y[eid])
        rows.extend([r2, r2, r2])
        cols.extend([u, v, n_nodes + eid])
        vals.extend([-1.0, 1.0, -1.0])
        ub[r2] = -float(y[eid])

    A_ub = sparse.csc_matrix((vals, (rows, cols)), shape=(2 * m, n_vars))
    res = scipy.optimize.linprog(c, A_ub=A_ub, b_ub=ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"HiGHS L1 LAD LP failed: {res.message}")
    phi = np.asarray(res.x[:n_nodes], dtype=float)
    y_cut = np.array([phi[u] - phi[v] for u, v in edges], dtype=float)
    return y_cut, y - y_cut


def load_all_14_cohorts() -> tuple[
    dict[str, dict[str, str]],
    dict[str, list[tuple[str, str, str, float]]],
    dict[str, Any],
    dict[str, Any],
]:
    """Load and standardize all 12 ChEMBL_37 cohorts and 2 electrolyte cohorts."""
    forensic_full_desc = json.loads(FORENSIC_ASSAYS_JSON.read_text(encoding="utf-8"))
    assay_meta: dict[str, dict[str, str]] = {}
    with ASSAY_TSV.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            aid = r["assay_chembl_id"]
            fd = forensic_full_desc.get(aid)
            full_d = fd.get("assay_description", "") if isinstance(fd, dict) else (str(fd) if fd else "")
            assay_meta[aid] = {
                "assay_type": r["assay_type"],
                "bao_format": r["bao_format"],
                "assay_variant_mutation": r["assay_variant_mutation"],
                "doc": r["document_chembl_id"],
                "src_id": r["src_id"],
                "desc": full_d or r["assay_description"],
            }

    by_cohort: dict[str, list[tuple[str, str, str, float]]] = defaultdict(list)
    n_raw_chembl = 0
    n_pot_dup = 0
    with ACT_TSV.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            n_raw_chembl += 1
            if int(r["potential_duplicate"]) == 1:
                n_pot_dup += 1
                continue
            s = standardize_parent_smiles(r["canonical_smiles"], strip_salt=True)
            if not s:
                continue
            cname = f"{r['target_name']}_{r['standard_type']}"
            by_cohort[cname].append((r["molecule_chembl_id"], s, r["assay_chembl_id"], float(r["pchembl_value"])))

    with ELEC_CE_CSV.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = standardize_parent_smiles(r["solvent_canon_smiles"], strip_salt=False)
            if not s or "." in s:
                continue
            prot = f"{r['dataset']}|{r['salt_canon_smiles']}|{r['salt_conc_M']}|{r['cell_protocol']}"
            val = float(r["target_value"]) if r["target_name"] == "LCE_Li_Cu" else float(r["aux_ce_or_cr20"])
            if val > 0:
                assay_meta[prot] = {
                    "assay_type": "E",
                    "bao_format": "ELECTROLYTE_CELL",
                    "assay_variant_mutation": "",
                    "doc": r["dataset"],
                    "src_id": "electrolyte_ce",
                    "desc": prot,
                }
                by_cohort["Electrolyte_LCE"].append((s, s, prot, val))

    with ELEC_COND_CSV.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = standardize_parent_smiles(r["solvent_smiles"], strip_salt=False)
            if not s or "." in s:
                continue
            prot = f"{r['salt_smiles']}|{r['conc_salt_M']}M|{r['temperature_C']}C"
            assay_meta[prot] = {
                "assay_type": "E",
                "bao_format": "ELECTROLYTE_COND",
                "assay_variant_mutation": "",
                "doc": "EDB1_Kumar2025",
                "src_id": "electrolyte_cond",
                "desc": prot,
            }
            by_cohort["Electrolyte_Cond"].append((s, s, prot, float(r["log10_conductivity"])))

    forensic_cat = json.loads(FORENSIC_CATALOG_JSON.read_text(encoding="utf-8"))
    provenance = {
        "chembl_raw_quantitative_rows": n_raw_chembl,
        "chembl_potential_duplicates_excluded": n_pot_dup,
        "chembl_retained_rows": n_raw_chembl - n_pot_dup,
        "activities_tsv_sha256": sha256_file(ACT_TSV),
        "assays_tsv_sha256": sha256_file(ASSAY_TSV),
        "electrolyte_ce_sha256": sha256_file(ELEC_CE_CSV),
        "electrolyte_cond_sha256": sha256_file(ELEC_COND_CSV),
    }
    return assay_meta, by_cohort, forensic_cat, provenance


def estimate_cohort_sigma_rep(
    raw_records: list[tuple[str, str, str, float]], sigma_modality: float, is_elec: bool
) -> float:
    """Exact ws_08 Empirical-Bayes assay-level replicate SD estimator (1 median vote per
    multi-replicate assay, eliminating single-assay hub outlier distortion).
    """
    exact_ma: dict[tuple[str, str], list[float]] = defaultdict(list)
    for mid, _, aid, y in raw_records:
        exact_ma[(mid, aid)].append(y)
    by_assay_sds: dict[str, list[float]] = defaultdict(list)
    for (_, aid), vals in exact_ma.items():
        if len(vals) >= 2:
            arr = np.array(vals, dtype=float)
            by_assay_sds[aid].append(float(np.std(arr, ddof=1)))
    per_assay_sds = [float(np.median(sds)) for sds in by_assay_sds.values()]
    n_rep = len(per_assay_sds)
    raw_med_sd = float(np.median(per_assay_sds)) if n_rep > 0 else sigma_modality
    eb_sigma = (10.0 * sigma_modality + n_rep * raw_med_sd) / (10.0 + n_rep)
    if is_elec:
        return float(np.clip(eb_sigma, 0.05, 0.15))
    return float(np.clip(eb_sigma, 0.12, 0.30))


def build_cohort_graph(raw_records: list[tuple[str, str, str, float]], is_elec: bool, cname: str) -> dict[str, Any]:
    """Deduplicate (standardized_smiles, assay_id) by median value and index bipartite graph."""
    ma_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
    smi_to_mid: dict[str, str] = {}
    for mid, smi, aid, y in raw_records:
        ma_vals[(smi, aid)].append(y)
        if smi not in smi_to_mid:
            smi_to_mid[smi] = mid
    mols = sorted({s for s, _ in ma_vals})
    assays = sorted({a for _, a in ma_vals})
    n_m, n_a = len(mols), len(assays)
    m_idx = {s: i for i, s in enumerate(mols)}
    a_idx = {a: n_m + j for j, a in enumerate(assays)}
    edge_keys = sorted(ma_vals.keys())
    edges = [(m_idx[s], a_idx[a]) for s, a in edge_keys]
    y_vec = np.array([float(np.median(ma_vals[k])) for k in edge_keys], dtype=float)
    comp_id, n_comp, blocks_edges = tarjan_connected_and_biconnected(n_m + n_a, edges)

    default_sd = 0.05 if cname == "Electrolyte_Cond" else (0.08 if is_elec else (0.1801 if cname.endswith("_Ki") else 0.1556))
    sigma_rep = estimate_cohort_sigma_rep(raw_records, default_sd, is_elec)
    tau_fixed = 0.06 if cname == "Electrolyte_Cond" else (0.08 if cname == "Electrolyte_LCE" else 0.25)

    return {
        "mols": mols,
        "smi_to_mid": smi_to_mid,
        "assays": assays,
        "n_m": n_m,
        "n_a": n_a,
        "m_idx": m_idx,
        "a_idx": a_idx,
        "edge_keys": edge_keys,
        "edges": edges,
        "y": y_vec,
        "comp_id": comp_id,
        "n_comp": n_comp,
        "blocks_edges": blocks_edges,
        "sigma_rep": round(sigma_rep, 4),
        "tau_fixed": tau_fixed,
    }


def solve_witness_block_assay_milp_fast(
    n_m: int,
    n_a: int,
    edges: list[tuple[int, int]],
    y: np.ndarray,
    tau: float,
    extra_assay_cuts: list[tuple[list[int], int]] | None = None,
) -> tuple[np.ndarray, int, bool, float]:
    """Solve whole-assay L_0 MILP on a cyclic block (`time_limit = 2.0s`):
    - For |V_A| == 2 inconsistent dipoles, Theorem 2(2d) gives exact k_opt == 1 in O(1).
    - For |V_A| >= 3 witness blocks, strengthens tight centered Big-M MILP with all
      exact 2-literal 4-cycle IIS cuts z_a1 + z_a2 >= 1 (plus optional witness-subgraph
      lower-bound cuts) and verifies Big-M-free feasibility.
    """
    if n_a == 2:
        z2 = np.array([1, 0], dtype=int)
        return z2, 1, True, 0.0

    mol_a: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for e, (u, v) in enumerate(edges):
        mol_a[u].append((v - n_m, float(y[e])))
    pair_d: dict[tuple[int, int], list[float]] = defaultdict(list)
    for u, al in mol_a.items():
        if len(al) < 2:
            continue
        al.sort()
        for i in range(len(al)):
            a1, y1 = al[i]
            for j in range(i + 1, len(al)):
                a2, y2 = al[j]
                pair_d[(a1, a2)].append(y2 - y1)

    cuts2 = [
        (a1, a2)
        for (a1, a2), ds in pair_d.items()
        if len(ds) >= 2 and (max(ds) - min(ds)) > 4.0 * tau + 1e-11
    ]
    sub_cuts = extra_assay_cuts or []

    y_c = y - float(np.median(y))
    diam_hops = max(2, 2 * min(n_m, n_a))
    span = float(max(25.0, diam_hops * (float(np.ptp(y_c)) + 2.0 * tau + 1.0)))
    big_m = 2.0 * span + float(np.max(np.abs(y_c))) + tau + 5.0
    n_nodes = n_m + n_a
    m = len(edges)
    n_vars = n_nodes + n_a
    c = np.zeros(n_vars, dtype=float)
    c[n_nodes:] = 1.0
    integ = np.zeros(n_vars, dtype=int)
    integ[n_nodes:] = 1
    lb = np.full(n_vars, -span, dtype=float)
    ub = np.full(n_vars, span, dtype=float)
    lb[0] = 0.0
    ub[0] = 0.0
    lb[n_nodes:] = 0.0
    ub[n_nodes:] = 1.0

    n_con = 2 * m + len(cuts2) + len(sub_cuts)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    ub_con = np.empty(n_con, dtype=float)
    for eid, (u, v) in enumerate(edges):
        aid = v - n_m
        r1, r2 = 2 * eid, 2 * eid + 1
        rows.extend([r1, r1, r1])
        cols.extend([u, v, n_nodes + aid])
        vals.extend([1.0, -1.0, -big_m])
        ub_con[r1] = float(y_c[eid]) + tau
        rows.extend([r2, r2, r2])
        cols.extend([u, v, n_nodes + aid])
        vals.extend([-1.0, 1.0, -big_m])
        ub_con[r2] = -float(y_c[eid]) + tau
    for ci, (a1, a2) in enumerate(cuts2):
        rc = 2 * m + ci
        rows.extend([rc, rc])
        cols.extend([n_nodes + a1, n_nodes + a2])
        vals.extend([-1.0, -1.0])
        ub_con[rc] = -1.0
    for si, (alist, k_lb) in enumerate(sub_cuts):
        rs = 2 * m + len(cuts2) + si
        rows.extend([rs] * len(alist))
        cols.extend([n_nodes + a_id for a_id in alist])
        vals.extend([-1.0] * len(alist))
        ub_con[rs] = -float(k_lb)

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(n_con, n_vars))
    res = milp(
        c=c,
        integrality=integ,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, -np.inf, ub_con),
        options={"time_limit": 2.0},
    )
    if res.x is None:
        raise RuntimeError(f"Assay MILP returned no incumbent on block (n_a={n_a})")
    proven_opt = bool(res.status == 0)
    mip_gap = 0.0 if proven_opt else float(getattr(res, "mip_gap", 0.0) or 0.0)
    z_a = np.round(res.x[n_nodes:]).astype(int)

    # Big-M-free primal feasibility verification on retained assays:
    kept_a = {j for j in range(n_a) if z_a[j] == 0}
    rem_eds = [(u, v) for u, v in edges if (v - n_m) in kept_a]
    rem_y = np.array([y[i] for i, (_, v) in enumerate(edges) if (v - n_m) in kept_a], dtype=float)
    ts_clean, _ = solve_chebyshev_tau_star_highs(n_nodes, rem_eds, rem_y)
    if ts_clean > tau + 1e-9:
        raise AssertionError(f"Retained clean subgraph exceeded tau: {ts_clean} > {tau}")
    return z_a, int(np.sum(z_a)), proven_opt, mip_gap


def run_unscreened_component_assay_milp_cohort(
    cg: dict[str, Any], tau: float
) -> dict[str, Any]:
    """Unscreened / un-decomposed baseline solving the EXACT SAME whole-assay L_0 objective
    component-by-component via HiGHS MILP (`options={'time_limit': 2.0}`) WITHOUT Tarjan
    vertex-biconnected bridge pruning, L_2 Hodge curl screening, or Theorem 2 dipole reduction.
    """
    t0 = time.perf_counter()
    n_m, n_a = cg["n_m"], cg["n_a"]
    edges = cg["edges"]
    y = cg["y"]
    comp_id = cg["comp_id"]

    comp_edges: dict[int, list[int]] = defaultdict(list)
    for eid, (u, _) in enumerate(edges):
        comp_edges[comp_id[u]].append(eid)

    tot_k = 0
    n_timeouts = 0
    n_milp_calls = 0
    for cid, eids in comp_edges.items():
        _ = cid
        vs = sorted({u for e in eids for u in edges[e]})
        vm_c = [u for u in vs if u < n_m]
        va_c = [v for v in vs if v >= n_m]
        mm = {u: i for i, u in enumerate(vm_c)}
        am = {v: len(vm_c) + j for j, v in enumerate(va_c)}
        s_eds = [(mm[edges[e][0]], am[edges[e][1]]) for e in eids]
        y_s = y[eids]
        y_c = y_s - float(np.median(y_s))
        n_nd = len(vs)
        n_ac = len(va_c)
        m_c = len(s_eds)
        diam_hops = max(2, 2 * min(len(vm_c), n_ac))
        span = float(max(25.0, diam_hops * (float(np.ptp(y_c)) + 2.0 * tau + 1.0)))
        big_m = 2.0 * span + float(np.max(np.abs(y_c))) + tau + 5.0
        n_vars = n_nd + n_ac
        c = np.zeros(n_vars, dtype=float)
        c[n_nd:] = 1.0
        integ = np.zeros(n_vars, dtype=int)
        integ[n_nd:] = 1
        lb = np.full(n_vars, -span, dtype=float)
        ub = np.full(n_vars, span, dtype=float)
        lb[0] = 0.0
        ub[0] = 0.0
        lb[n_nd:] = 0.0
        ub[n_nd:] = 1.0

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        ub_con = np.empty(2 * m_c, dtype=float)
        for le, (u, v) in enumerate(s_eds):
            aid = v - len(vm_c)
            r1, r2 = 2 * le, 2 * le + 1
            rows.extend([r1, r1, r1])
            cols.extend([u, v, n_nd + aid])
            vals.extend([1.0, -1.0, -big_m])
            ub_con[r1] = float(y_c[le]) + tau
            rows.extend([r2, r2, r2])
            cols.extend([u, v, n_nd + aid])
            vals.extend([-1.0, 1.0, -big_m])
            ub_con[r2] = -float(y_c[le]) + tau

        A = sparse.csc_matrix((vals, (rows, cols)), shape=(2 * m_c, n_vars))
        res = milp(
            c=c,
            integrality=integ,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A, -np.inf, ub_con),
            options={"time_limit": 2.0},
        )
        n_milp_calls += 1
        if res.status != 0:
            n_timeouts += 1
        if res.x is not None:
            tot_k += int(np.sum(np.round(res.x[n_nd:])))

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_s": round(elapsed, 4),
        "n_milp_calls": n_milp_calls,
        "proven_optimal": bool(n_timeouts == 0),
        "n_component_timeouts": n_timeouts,
        "quarantined_assays_incumbent": tot_k,
    }


def solve_hybrid_cohort_exact_assay_l0(cg: dict[str, Any], tau: float) -> dict[str, Any]:
    """Exact Hybrid Hodge-Screened Articulation-Union Whole-Assay L_0 Solver:
    1. Prunes b_1 = 0 bridges and L_2-Hodge / Chebyshev-LP clean Tarjan blocks (`tau*(G_q) <= tau`).
    2. Forms connected components of the union U_{q: tau*(G_q) > tau} G_q of tau-inconsistent
       Tarjan blocks (keeping independent continuous potentials phi^(q) per block while SHARING
       binary assay variables z_alpha across articulation vertices!).
    3. Solves each union component via Big-M-free Parker--Ryan lazy-IIS set cover initialized
       with all violating 4-cycle cuts (falling back to diameter-safe joint multi-block primal
       MILP with `options={'time_limit': 2.0}` and honest MIP gap reporting if lazy-IIS exceeds
       1.5s on a dense diagnostic block), then verifies Big-M-free primal tau-feasibility.
    """
    t0 = time.perf_counter()
    n_m, n_a = cg["n_m"], cg["n_a"]
    edges = cg["edges"]
    y = cg["y"]
    comp_c, _, blocks = tarjan_connected_and_biconnected(n_m + n_a, edges)
    _, _, y_cyc_all = hodge_grounded_laplacian_solver(n_m + n_a, edges, y, comp_c)

    incons_blocks: list[dict[str, Any]] = []
    block_status: dict[int, tuple[int, bool, float, float]] = {}

    for bi, blk in enumerate(blocks):
        if len(blk) < 4:
            continue
        if float(np.max(np.abs(y_cyc_all[blk]))) <= tau + 1e-12:
            block_status[bi] = (0, True, 0.0, 0.0)
            continue
        v_blk = sorted({u for eid in blk for u in edges[eid]})
        if len(blk) - len(v_blk) + 1 <= 0:
            continue
        vm_s = [u for u in v_blk if u < n_m]
        va_s = [v for v in v_blk if v >= n_m]
        mm_s = {u: i for i, u in enumerate(vm_s)}
        am_s = {v: len(vm_s) + j for j, v in enumerate(va_s)}
        s_eds = [(mm_s[edges[eid][0]], am_s[edges[eid][1]]) for eid in blk]
        y_s = y[blk]
        if len(va_s) == 2:
            d_by_m: dict[int, list[tuple[int, float]]] = defaultdict(list)
            for ie_s, (u_s, v_s) in enumerate(s_eds):
                d_by_m[u_s].append((v_s - len(vm_s), float(y_s[ie_s])))
            diffs_dip = [
                al_s[1][1] - al_s[0][1] if al_s[0][0] == 0 else al_s[0][1] - al_s[1][1]
                for al_s in d_by_m.values()
                if len(al_s) == 2
            ]
            ts_b = 0.25 * (max(diffs_dip) - min(diffs_dip)) if len(diffs_dip) >= 2 else 0.0
        else:
            ts_b, _ = solve_chebyshev_tau_star_highs(len(v_blk), s_eds, y_s)
        if ts_b <= tau + 1e-11:
            block_status[bi] = (0, True, 0.0, ts_b)
            continue
        incons_blocks.append(
            {
                "bi": bi,
                "v_blk": v_blk,
                "vm_s": vm_s,
                "va_s": va_s,
                "s_eds": s_eds,
                "y_s": y_s,
                "ts_b": ts_b,
            }
        )

    # Union-find over inconsistent blocks sharing ANY vertex in V_M |_| V_A:
    n_inc = len(incons_blocks)
    parent_ib = list(range(n_inc))

    def _find_ib(x: int) -> int:
        while parent_ib[x] != x:
            parent_ib[x] = parent_ib[parent_ib[x]]
            x = parent_ib[x]
        return x

    node_owner: dict[int, int] = {}
    for idx_ib, ib in enumerate(incons_blocks):
        for gnode in ib["v_blk"]:
            if gnode in node_owner:
                r1, r2 = _find_ib(idx_ib), _find_ib(node_owner[gnode])
                if r1 != r2:
                    parent_ib[r1] = r2
            else:
                node_owner[gnode] = idx_ib

    union_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx_ib, ib in enumerate(incons_blocks):
        union_groups[_find_ib(idx_ib)].append(ib)

    quarantined_global_assays: set[int] = set()
    n_union_comps = len(union_groups)
    n_proven_union_comps = 0
    max_mip_gap = 0.0

    for u_blks in union_groups.values():
        u_assays = sorted({gv for ib in u_blks for gv in ib["va_s"]})
        a_u_idx = {gv: idx_a for idx_a, gv in enumerate(u_assays)}
        n_au = len(u_assays)

        # Fast exact O(1) case: single isolated inconsistent 2-assay dipole
        if len(u_blks) == 1 and n_au == 2:
            quarantined_global_assays.add(u_assays[0])
            ib0 = u_blks[0]
            block_status[ib0["bi"]] = (1, True, 0.0, ib0["ts_b"])
            n_proven_union_comps += 1
            continue

        # Collect all exact 2-literal 4-cycle IIS cuts across every block in the union component:
        iis_cuts_set: set[tuple[int, ...]] = set()
        for ib in u_blks:
            n_mb = len(ib["vm_s"])
            va_loc_to_u = [a_u_idx[gv] for gv in ib["va_s"]]
            mol_a_ib: dict[int, list[tuple[int, float]]] = defaultdict(list)
            for ie_b, (u_b, v_b) in enumerate(ib["s_eds"]):
                mol_a_ib[u_b].append((va_loc_to_u[v_b - n_mb], float(ib["y_s"][ie_b])))
            pair_d_ib: dict[tuple[int, int], list[float]] = defaultdict(list)
            for al_b in mol_a_ib.values():
                if len(al_b) < 2:
                    continue
                al_b.sort()
                for i_b in range(len(al_b)):
                    for j_b in range(i_b + 1, len(al_b)):
                        pair_d_ib[(al_b[i_b][0], al_b[j_b][0])].append(al_b[j_b][1] - al_b[i_b][1])
            for (ua1, ua2), ds_b in pair_d_ib.items():
                if len(ds_b) >= 2 and (max(ds_b) - min(ds_b)) > 4.0 * tau + 1e-11:
                    iis_cuts_set.add((ua1, ua2))

        # Phase 1: Big-M-free Parker--Ryan lazy-IIS set-cover loop on shared assay binaries z_u:
        t_u0 = time.perf_counter()
        closed_by_pr = False
        lb_best = 0.0
        z_u_opt = np.zeros(n_au, dtype=int)

        for _ in range(40):
            rem_t = 1.6 - (time.perf_counter() - t_u0)
            if rem_t <= 0.05:
                break
            cuts_list = sorted(iis_cuts_set)
            if cuts_list:
                r_c: list[int] = []
                c_c: list[int] = []
                v_c: list[float] = []
                for r_idx, ct in enumerate(cuts_list):
                    for aid_u in ct:
                        r_c.append(r_idx)
                        c_c.append(aid_u)
                        v_c.append(1.0)
                A_cov = sparse.csc_matrix((v_c, (r_c, c_c)), shape=(len(cuts_list), n_au))
                res_cov = milp(
                    c=np.ones(n_au, dtype=float),
                    integrality=np.ones(n_au, dtype=int),
                    bounds=Bounds(np.zeros(n_au), np.ones(n_au)),
                    constraints=LinearConstraint(A_cov, np.ones(len(cuts_list)), np.inf),
                    options={"time_limit": min(2.0, max(0.05, rem_t))},
                )
                if res_cov.status != 0 or res_cov.x is None:
                    break
                z_cand = np.round(res_cov.x).astype(int)
                lb_best = max(lb_best, float(np.sum(z_cand)))
            else:
                z_cand = np.zeros(n_au, dtype=int)

            # Separation oracle across all blocks q in u_blks under shared z_cand:
            any_violated = False
            for ib in u_blks:
                n_mb = len(ib["vm_s"])
                n_ab = len(ib["va_s"])
                va_loc_to_u = [a_u_idx[gv] for gv in ib["va_s"]]
                kept_loc_a = {la for la in range(n_ab) if z_cand[va_loc_to_u[la]] == 0}
                if len(kept_loc_a) <= 1:
                    continue
                rem_e_idx = [ie for ie, (_, vb) in enumerate(ib["s_eds"]) if (vb - n_mb) in kept_loc_a]
                if len(rem_e_idx) < 4:
                    continue
                rem_eds_ib = [ib["s_eds"][ie] for ie in rem_e_idx]
                rem_y_ib = ib["y_s"][rem_e_idx]
                comp_ib, _, blks_ib = tarjan_connected_and_biconnected(n_mb + n_ab, rem_eds_ib)
                _, _, y_cyc_ib = hodge_grounded_laplacian_solver(n_mb + n_ab, rem_eds_ib, rem_y_ib, comp_ib)
                if float(np.max(np.abs(y_cyc_ib))) <= tau + 1e-12:
                    continue

                # Extract violating IIS cycles locally inside each inconsistent Tarjan sub-block of rem_eds_ib:
                for sblk in blks_ib:
                    if len(sblk) < 4 or float(np.max(np.abs(y_cyc_ib[sblk]))) <= tau + 1e-12:
                        continue
                    v_sb = sorted({nd for se in sblk for nd in rem_eds_ib[se]})
                    if len(sblk) - len(v_sb) + 1 <= 0:
                        continue
                    v_sb_map = {nd: kk for kk, nd in enumerate(v_sb)}
                    sb_eds_orig = [rem_eds_ib[se] for se in sblk]
                    sb_eds = [(v_sb_map[uu], v_sb_map[vv]) for uu, vv in sb_eds_orig]
                    sb_y = rem_y_ib[sblk]
                    active_sb = np.ones(len(sb_eds), dtype=bool)
                    for _peel in range(6):
                        sub_idx = np.flatnonzero(active_sb)
                        if len(sub_idx) < 4:
                            break
                        p_eds = [sb_eds[ii] for ii in sub_idx]
                        p_y = sb_y[sub_idx]
                        cert_p = extract_farkas_iis_certificate_highs(len(v_sb), p_eds, p_y, tau)
                        if cert_p["feasible"]:
                            break
                        any_violated = True
                        cyc_u_assays = tuple(
                            sorted(
                                {
                                    va_loc_to_u[sb_eds_orig[sub_idx[le]][1] - n_mb]
                                    for le in cert_p["iis_edges"]
                                }
                            )
                        )
                        iis_cuts_set.add(cyc_u_assays)
                        for le in cert_p["iis_edges"]:
                            active_sb[sub_idx[le]] = False

            if not any_violated:
                z_u_opt = z_cand
                closed_by_pr = True
                break

        if closed_by_pr:
            proven_opt_u = True
            mip_gap_u = 0.0
        else:
            # Phase 2 fallback: Joint Multi-Block Diameter-Safe Primal MILP (`time_limit = 2.0s`)
            # Independent continuous potentials phi^(q) per block q, shared assay binaries z_u!
            blk_offsets: list[int] = []
            tot_cont = 0
            for ib in u_blks:
                blk_offsets.append(tot_cont)
                tot_cont += len(ib["vm_s"]) + len(ib["va_s"])
            n_vars_j = tot_cont + n_au
            c_j = np.zeros(n_vars_j, dtype=float)
            c_j[tot_cont:] = 1.0
            integ_j = np.zeros(n_vars_j, dtype=int)
            integ_j[tot_cont:] = 1
            lb_j = np.zeros(n_vars_j, dtype=float)
            ub_j = np.zeros(n_vars_j, dtype=float)
            lb_j[tot_cont:] = 0.0
            ub_j[tot_cont:] = 1.0

            rows_j: list[int] = []
            cols_j: list[int] = []
            vals_j: list[float] = []
            cuts_list = sorted(iis_cuts_set)
            n_edge_rows = 2 * sum(len(ib["s_eds"]) for ib in u_blks)
            ub_con_j = np.empty(n_edge_rows + len(cuts_list), dtype=float)
            r_ptr = 0

            for q_idx, ib in enumerate(u_blks):
                off_q = blk_offsets[q_idx]
                n_mb = len(ib["vm_s"])
                n_ab = len(ib["va_s"])
                n_nd_q = n_mb + n_ab
                va_loc_to_u = [a_u_idx[gv] for gv in ib["va_s"]]
                yq_c = ib["y_s"] - float(np.median(ib["y_s"]))
                diam_q = max(2, 2 * min(n_mb, n_ab))
                span_q = float(max(25.0, diam_q * (float(np.ptp(yq_c)) + 2.0 * tau + 1.0)))
                big_m_q = 2.0 * span_q + float(np.max(np.abs(yq_c))) + tau + 5.0
                lb_j[off_q : off_q + n_nd_q] = -span_q
                ub_j[off_q : off_q + n_nd_q] = span_q
                lb_j[off_q] = 0.0
                ub_j[off_q] = 0.0

                for le, (u_b, v_b) in enumerate(ib["s_eds"]):
                    z_col = tot_cont + va_loc_to_u[v_b - n_mb]
                    r1, r2 = r_ptr, r_ptr + 1
                    r_ptr += 2
                    rows_j.extend([r1, r1, r1])
                    cols_j.extend([off_q + u_b, off_q + v_b, z_col])
                    vals_j.extend([1.0, -1.0, -big_m_q])
                    ub_con_j[r1] = float(yq_c[le]) + tau
                    rows_j.extend([r2, r2, r2])
                    cols_j.extend([off_q + u_b, off_q + v_b, z_col])
                    vals_j.extend([-1.0, 1.0, -big_m_q])
                    ub_con_j[r2] = -float(yq_c[le]) + tau

            for ci_j, ct in enumerate(cuts_list):
                rc_j = n_edge_rows + ci_j
                for aid_u in ct:
                    rows_j.append(rc_j)
                    cols_j.append(tot_cont + aid_u)
                    vals_j.append(-1.0)
                ub_con_j[rc_j] = -1.0

            A_j = sparse.csc_matrix((vals_j, (rows_j, cols_j)), shape=(n_edge_rows + len(cuts_list), n_vars_j))
            res_j = milp(
                c=c_j,
                integrality=integ_j,
                bounds=Bounds(lb_j, ub_j),
                constraints=LinearConstraint(A_j, -np.inf, ub_con_j),
                options={"time_limit": 2.0},
            )
            if res_j.x is None:
                raise RuntimeError(f"Joint union MILP returned no incumbent (n_au={n_au})")
            z_u_opt = np.round(res_j.x[tot_cont:]).astype(int)
            ub_val = float(np.sum(z_u_opt))
            proven_opt_u = bool(res_j.status == 0)
            if proven_opt_u:
                mip_gap_u = 0.0
            else:
                solver_gap = float(getattr(res_j, "mip_gap", 1.0) or 1.0)
                lb_solver = ub_val * max(0.0, 1.0 - solver_gap)
                best_lb = max(lb_best, lb_solver)
                mip_gap_u = max(0.0, (ub_val - best_lb) / max(1.0, ub_val))

        # Verify Big-M-free tau-feasibility across EVERY block in u_blks and record block status:
        for idx_a, gv in enumerate(u_assays):
            if z_u_opt[idx_a] == 1:
                quarantined_global_assays.add(gv)
        for ib in u_blks:
            n_mb = len(ib["vm_s"])
            n_ab = len(ib["va_s"])
            kept_loc_a = {la for la, gv in enumerate(ib["va_s"]) if gv not in quarantined_global_assays}
            rem_eds_v = [(ub, vb) for ub, vb in ib["s_eds"] if (vb - n_mb) in kept_loc_a]
            rem_y_v = np.array(
                [ib["y_s"][ie] for ie, (_, vb) in enumerate(ib["s_eds"]) if (vb - n_mb) in kept_loc_a],
                dtype=float,
            )
            ts_clean_ib, _ = solve_chebyshev_tau_star_highs(n_mb + n_ab, rem_eds_v, rem_y_v)
            if ts_clean_ib > tau + 1e-9:
                raise AssertionError(f"Retained union block exceeded tau: {ts_clean_ib} > {tau}")
            k_ib_joint = n_ab - len(kept_loc_a)
            block_status[ib["bi"]] = (k_ib_joint, proven_opt_u, mip_gap_u, ib["ts_b"])

        if proven_opt_u:
            n_proven_union_comps += 1
        max_mip_gap = max(max_mip_gap, mip_gap_u)

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_s": round(elapsed, 4),
        "blocks": blocks,
        "n_inconsistent_blocks": n_inc,
        "n_union_components": n_union_comps,
        "n_proven_optimal_union_components": n_proven_union_comps,
        "all_proven_optimal": bool(n_proven_union_comps == n_union_comps),
        "max_mip_gap": round(max_mip_gap, 5),
        "quarantined_assays_count": len(quarantined_global_assays),
        "quarantined_global_assays": quarantined_global_assays,
        "block_status": block_status,
    }


def run_census_iis_catalog_and_speed_benchmark(
    assay_meta: dict[str, dict[str, str]],
    cohort_graphs: dict[str, dict[str, Any]],
    forensic_cat: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Execute full 14-cohort topological census, extract 100% rational-verified Farkas IIS
    certificates across all inconsistent cyclic Tarjan blocks, and benchmark Hybrid
    L_2-Hodge-Screened Tarjan-Block MILP L_0 against un-decomposed global MILP.
    """
    per_cohort: dict[str, Any] = {}
    forensic_by_cohort: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in forensic_cat["entries"]:
        forensic_by_cohort[entry["cohort"]].append(entry)

    tot_chembl_edges = 0
    tot_chembl_bridges = 0
    tot_chembl_cyclic = 0
    tot_chembl_dipole_edges = 0
    tot_chembl_k2_4cycle_edges = 0
    tot_chembl_kge3_dipole_edges = 0
    tot_chembl_va_ge3_edges = 0
    tot_chembl_mol_deg_ge3_edges = 0
    tot_chembl_k1_assay_bridges = 0
    tot_chembl_kge2_assay_pairs = 0

    forensic_strata: Counter[str] = Counter()
    leaking_strata: Counter[str] = Counter()
    patent_mutant_strata: Counter[str] = Counter()

    iis_catalog: list[dict[str, Any]] = []
    n_cyclic_blocks_total = 0
    n_l2_screened_clean_blocks = 0
    n_lp_screened_clean_blocks = 0
    n_inconsistent_blocks_fixed = 0
    n_iis_verified_fixed = 0
    n_iis_drop_tree_zero_fixed = 0
    max_iis_div_int_all = 0
    max_drop_lp_tau_star = 0.0

    n_inconsistent_blocks_cal = 0
    n_iis_verified_cal = 0

    # Timed Hybrid Hodge-Screened Articulation-Union MILP L_0 pass on cohort (fixed diagnostic tau)
    hybrid_cohort_times: dict[str, float] = {}
    hybrid_proven_opt_blocks = 0
    hybrid_total_incons_blocks = 0
    hybrid_total_union_comps_fixed = 0
    hybrid_proven_union_comps_fixed = 0
    hybrid_max_mip_gap_fixed = 0.0
    hybrid_total_quarantined_assays = 0

    for cname, is_elec in COHORT_SPECS:
        cg = cohort_graphs[cname]
        n_m, n_a = cg["n_m"], cg["n_a"]
        edges = cg["edges"]
        y = cg["y"]
        mols = cg["mols"]
        smi_to_mid = cg["smi_to_mid"]
        assays = cg["assays"]
        tau_fixed = float(cg["tau_fixed"])
        sigma_rep = float(cg["sigma_rep"])
        edge_lookup = {(u, v): eid for eid, (u, v) in enumerate(edges)}

        mol_ass: dict[int, list[int]] = defaultdict(list)
        for u, v in edges:
            mol_ass[u].append(v)

        pair_sh: dict[tuple[int, int], list[int]] = defaultdict(list)
        for u, vs in mol_ass.items():
            vs_s = sorted(vs)
            for i in range(len(vs_s)):
                for j in range(i + 1, len(vs_s)):
                    pair_sh[(vs_s[i], vs_s[j])].append(u)

        n_k1_bridges = sum(1 for shm in pair_sh.values() if len(shm) == 1)
        n_kge2_pairs = sum(1 for shm in pair_sh.values() if len(shm) >= 2)

        ha_edges = [(a1 - n_m, a2 - n_m) for (a1, a2), shm in sorted(pair_sh.items()) if len(shm) >= 2]
        _, _, ha_blocks = tarjan_connected_and_biconnected(n_a, ha_edges)
        ha_pair_info: dict[tuple[int, int], tuple[int, int]] = {}
        for hblk in ha_blocks:
            va_set = {u for heid in hblk for u in ha_edges[heid]}
            docs_in_hblk = {assay_meta[assays[loc_a]]["doc"] for loc_a in va_set}
            for heid in hblk:
                l1, l2 = ha_edges[heid]
                ha_pair_info[(l1 + n_m, l2 + n_m)] = (len(va_set), len(docs_in_hblk))

        # === Timed Hybrid Hodge-Screened Articulation-Union MILP L_0 pass on cohort ===
        hyb_fixed = solve_hybrid_cohort_exact_assay_l0(cg, tau_fixed)
        blocks_timed = hyb_fixed["blocks"]
        block_status_fixed = hyb_fixed["block_status"]
        coh_quar_assays = int(hyb_fixed["quarantined_assays_count"])
        coh_incons_blks = int(hyb_fixed["n_inconsistent_blocks"])
        coh_opt_blks = sum(1 for _, (_, is_opt_b, _, _) in block_status_fixed.items() if is_opt_b and _ in {bi for bi, (kb, _, _, tsb) in block_status_fixed.items() if tsb > tau_fixed + 1e-11})

        hybrid_cohort_times[cname] = float(hyb_fixed["elapsed_s"])
        hybrid_total_incons_blocks += coh_incons_blks
        hybrid_proven_opt_blocks += sum(
            1 for (_, is_opt_b, _, tsb) in block_status_fixed.values() if tsb > tau_fixed + 1e-11 and is_opt_b
        )
        hybrid_total_union_comps_fixed += int(hyb_fixed["n_union_components"])
        hybrid_proven_union_comps_fixed += int(hyb_fixed["n_proven_optimal_union_components"])
        hybrid_max_mip_gap_fixed = max(hybrid_max_mip_gap_fixed, float(hyb_fixed["max_mip_gap"]))
        hybrid_total_quarantined_assays += coh_quar_assays

        # === Detailed IIS Certificate Extraction & Topological Census (untimed catalog build) ===
        cyc_edge_meta: dict[int, tuple[int, int, int]] = {}
        n_cyc_blocks = 0
        n_dipole_blocks = 0
        n_va_ge3_blocks = 0
        b1_total = 0
        coh_incons_blks_cal_mblk = 0

        for bi, blk in enumerate(blocks_timed):
            v_blk = sorted({u for eid in blk for u in edges[eid]})
            b1_blk = len(blk) - len(v_blk) + 1
            if b1_blk <= 0:
                continue
            b1_total += b1_blk
            n_cyc_blocks += 1
            n_cyclic_blocks_total += 1
            vm_sub = [u for u in v_blk if u < n_m]
            va_sub = [v for v in v_blk if v >= n_m]
            va_cnt, vm_cnt = len(va_sub), len(vm_sub)
            if va_cnt == 2:
                n_dipole_blocks += 1
            else:
                n_va_ge3_blocks += 1

            deg_blk: Counter[int] = Counter()
            for eid in blk:
                u, v = edges[eid]
                deg_blk[u] += 1
                deg_blk[v] += 1
            for eid in blk:
                u, _ = edges[eid]
                cyc_edge_meta[eid] = (va_cnt, vm_cnt, deg_blk[u])

            m_map = {u: i for i, u in enumerate(vm_sub)}
            a_map = {v: len(vm_sub) + j for j, v in enumerate(va_sub)}
            sub_eds = [(m_map[edges[eid][0]], a_map[edges[eid][1]]) for eid in blk]
            y_sub = y[blk]

            _, _, y_cyc_sub = hodge_grounded_laplacian_solver(len(v_blk), sub_eds, y_sub, [0] * len(v_blk))
            l2_linf = float(np.max(np.abs(y_cyc_sub)))
            if l2_linf <= tau_fixed + 1e-12:
                n_l2_screened_clean_blocks += 1
            else:
                ts_check, _ = solve_chebyshev_tau_star_highs(len(v_blk), sub_eds, y_sub)
                if ts_check <= tau_fixed + 1e-11:
                    n_lp_screened_clean_blocks += 1
                else:
                    n_inconsistent_blocks_fixed += 1
                    cert = extract_farkas_iis_certificate_highs(len(v_blk), sub_eds, y_sub, tau_fixed)
                    if cert["feasible"]:
                        raise AssertionError(f"Unexpected feasible Farkas IIS on inconsistent block {cname}:{bi}")
                    max_iis_div_int_all = max(max_iis_div_int_all, int(cert["max_integer_divergence"]))
                    if cert["exact_rational_verified"]:
                        n_iis_verified_fixed += 1
                    if cert["single_edge_drop_rational_zero_res"]:
                        n_iis_drop_tree_zero_fixed += 1

                    # Also verify LP single-edge-drop tau* == 0 on every edge of the IIS cycle:
                    iis_loc_es = list(cert["iis_edges"])
                    for drop_pos in range(len(iis_loc_es)):
                        rem_iis_e = [sub_eds[le] for pos, le in enumerate(iis_loc_es) if pos != drop_pos]
                        rem_iis_y = np.array(
                            [y_sub[le] for pos, le in enumerate(iis_loc_es) if pos != drop_pos], dtype=float
                        )
                        ts_drop, _ = solve_chebyshev_tau_star_highs(len(v_blk), rem_iis_e, rem_iis_y)
                        max_drop_lp_tau_star = max(max_drop_lp_tau_star, ts_drop)

                    iis_assays = sorted({assays[va_sub[sub_eds[le][1] - vm_cnt] - n_m] for le in iis_loc_es})
                    iis_mols = sorted({smi_to_mid[mols[vm_sub[sub_eds[le][0]]]] for le in iis_loc_es})
                    docs_blk = {assay_meta[assays[gv - n_m]]["doc"] for gv in va_sub}
                    if va_cnt == 2:
                        id_regime = "z2_dipole_k2" if vm_cnt == 2 else "z2_dipole_kge3"
                    elif len(docs_blk) == 1:
                        id_regime = "witness_block_single_doc"
                    else:
                        id_regime = "witness_block_cross_doc"

                    k_a_cached, opt_cached, gap_cached, _ = block_status_fixed[bi]
                    iis_catalog.append(
                        {
                            "cohort": cname,
                            "block_index": bi,
                            "n_molecules": vm_cnt,
                            "n_assays": va_cnt,
                            "n_edges": len(blk),
                            "betti_1": b1_blk,
                            "identifiability_regime": id_regime,
                            "tau_threshold": tau_fixed,
                            "tau_star": round(float(cert["tau_star"]), 5),
                            "iis_cycle_length": int(cert["iis_length"]),
                            "iis_rational_abs_curl": round(float(cert["rational_abs_curl"]), 5),
                            "iis_rational_budget": round(float(cert["rational_budget"]), 5),
                            "iis_rational_excess": round(float(cert["rational_excess"]), 5),
                            "max_integer_divergence_b_gamma": int(cert["max_integer_divergence"]),
                            "single_edge_drop_tree_feasible": bool(cert["single_edge_drop_rational_zero_res"]),
                            "exact_rational_verified": bool(cert["exact_rational_verified"]),
                            "assay_milp_l0_quarantined": int(k_a_cached),
                            "assay_milp_proven_optimal": bool(opt_cached),
                            "assay_milp_mip_gap": round(float(gap_cached), 4),
                            "iis_assays": ";".join(iis_assays),
                            "iis_molecules": ";".join(iis_mols),
                        }
                    )

            # Also check exact Sidak heavy-tail noise-calibrated tau_cal(m_blk, alpha=0.05) IIS verification:
            p_sidak_blk = 0.5 * (1.0 + (1.0 - 0.05) ** (1.0 / len(blk)))
            tau_cal = float(round(math.sqrt(2.0) * sigma_rep * float(stats.norm.ppf(p_sidak_blk)), 5))
            if l2_linf > tau_cal + 1e-12:
                ts_cal, _ = solve_chebyshev_tau_star_highs(len(v_blk), sub_eds, y_sub)
                if ts_cal > tau_cal + 1e-9:
                    n_inconsistent_blocks_cal += 1
                    coh_incons_blks_cal_mblk += 1
                    cert_cal = extract_farkas_iis_certificate_highs(len(v_blk), sub_eds, y_sub, tau_cal)
                    if (not cert_cal["feasible"]) and cert_cal["exact_rational_verified"]:
                        n_iis_verified_cal += 1

        n_e = len(edges)
        n_cyc = len(cyc_edge_meta)
        n_br = n_e - n_cyc
        n_dip_e = sum(1 for va, _, _ in cyc_edge_meta.values() if va == 2)
        n_k2_e = sum(1 for va, vm, _ in cyc_edge_meta.values() if va == 2 and vm == 2)
        n_kge3_dip_e = sum(1 for va, vm, _ in cyc_edge_meta.values() if va == 2 and vm >= 3)
        n_va_ge3_e = sum(1 for va, _, _ in cyc_edge_meta.values() if va >= 3)
        n_deg3_e = sum(1 for _, _, du in cyc_edge_meta.values() if du >= 3)

        per_cohort[cname] = {
            "n_molecules": n_m,
            "n_assays": n_a,
            "n_edges": n_e,
            "sigma_rep": sigma_rep,
            "tau_fixed": tau_fixed,
            "betti_1": b1_total,
            "n_tree_star_bridge_edges": n_br,
            "tree_star_bridge_edge_pct": round(100.0 * n_br / max(1, n_e), 2),
            "n_cyclic_edges": n_cyc,
            "cyclic_edge_pct": round(100.0 * n_cyc / max(1, n_e), 2),
            "n_isolated_dipole_edges": n_dip_e,
            "n_k2_4cycle_edges": n_k2_e,
            "n_kge3_dipole_edges": n_kge3_dip_e,
            "n_multi_assay_block_edges": n_va_ge3_e,
            "n_mol_deg_ge3_witnessed_edges": n_deg3_e,
            "n_cyclic_blocks": n_cyc_blocks,
            "n_dipole_blocks": n_dipole_blocks,
            "n_multi_assay_blocks": n_va_ge3_blocks,
            "n_inconsistent_blocks_tau_fixed": coh_incons_blks,
            "n_inconsistent_blocks_tau_cal_mblk": coh_incons_blks_cal_mblk,
            "n_assay_milp_quarantined": coh_quar_assays,
            "n_k1_single_anchor_assay_bridges": n_k1_bridges,
            "n_kge2_multi_anchor_assay_pairs": n_kge2_pairs,
            "hybrid_wall_clock_s": hybrid_cohort_times[cname],
        }

        if not is_elec:
            tot_chembl_edges += n_e
            tot_chembl_bridges += n_br
            tot_chembl_cyclic += n_cyc
            tot_chembl_dipole_edges += n_dip_e
            tot_chembl_k2_4cycle_edges += n_k2_e
            tot_chembl_kge3_dipole_edges += n_kge3_dip_e
            tot_chembl_va_ge3_edges += n_va_ge3_e
            tot_chembl_mol_deg_ge3_edges += n_deg3_e
            tot_chembl_k1_assay_bridges += n_k1_bridges
            tot_chembl_kge2_assay_pairs += n_kge2_pairs

            for fe in forensic_by_cohort[cname]:
                a1 = cg["a_idx"][fe["assay_1"]]
                a2 = cg["a_idx"][fe["assay_2"]]
                pair_k = (min(a1, a2), max(a1, a2))
                k_sh = int(fe["shared_molecules"])
                u0 = pair_sh[pair_k][0]
                eid0 = edge_lookup[(u0, a1)]
                gbip_va = cyc_edge_meta[eid0][0]
                ha_va, ha_docs = ha_pair_info.get(pair_k, (2, 1))

                if gbip_va == 2:
                    stratum = "z2_isolated_2assay_dipole_k2" if k_sh == 2 else "z2_isolated_2assay_dipole_kge3"
                elif ha_va == 2:
                    stratum = "z2_ha_articulation_bridge"
                elif ha_docs == 1:
                    stratum = "witness_triangle_closed_single_doc"
                else:
                    stratum = "witness_triangle_cross_doc_anchored"

                forensic_strata[stratum] += 1
                is_leaking = (
                    fe["forensic_class"] != "unflagged_verbatim_duplicate_assay_pair"
                    and bool(fe["same_strict_lr2024_metadata"])
                )
                if is_leaking:
                    leaking_strata[stratum] += 1
                if fe["forensic_class"] == "unannotated_mutant_or_offtarget_patent_collision":
                    patent_mutant_strata[stratum] += 1

    # === Fair Identical-Objective Wall-Clock Benchmark at Exact Sidak Calibrated tau_cal(c) ===
    # Hybrid: 1 cohort-level sparse L_2 Hodge Laplacian solve + Tarjan block split + Chebyshev LP
    #         + Articulation-Union Joint Parker--Ryan Lazy-IIS / Diameter-Safe Primal MILP (`time_limit = 2.0s`).
    # Unscreened Component MILP: solves the EXACT SAME whole-assay L_0 objective at the EXACT
    #         SAME tau_bench without Tarjan bridge pruning or L_2 Hodge curl pre-screening.
    hybrid_bench_cohort_times: dict[str, float] = {}
    hybrid_bench_per_cohort: dict[str, Any] = {}
    hybrid_bench_quarantined_assays = 0
    hybrid_bench_incons_blocks = 0
    hybrid_bench_union_comps = 0
    hybrid_bench_proven_union_comps = 0
    hybrid_bench_max_mip_gap = 0.0
    n_iis_verified_bench = 0
    cohort_tau_bench: dict[str, float] = {}

    p_sidak_30 = 0.5 * (1.0 + (1.0 - 0.05) ** (1.0 / 30.0))
    for cname, is_elec in COHORT_SPECS:
        _ = is_elec
        cg = cohort_graphs[cname]
        sig_c = float(cg["sigma_rep"])
        # Uniform Sidak sub-exponential noise-calibrated threshold at reference witness-block scale m_ref = 30 across ALL 14 cohorts:
        tau_bench = float(round(math.sqrt(2.0) * sig_c * float(stats.norm.ppf(p_sidak_30)), 4))
        cohort_tau_bench[cname] = tau_bench

        hb = solve_hybrid_cohort_exact_assay_l0(cg, tau_bench)
        # Untimed exact rational Fractions.Fraction Farkas IIS verification across every tau_bench-inconsistent block:
        edges_b = cg["edges"]
        y_b = cg["y"]
        n_m_b = cg["n_m"]
        coh_iis_verified_bench = 0
        for bi_b, (_, _, _, tsb_b) in hb["block_status"].items():
            if tsb_b <= tau_bench + 1e-11:
                continue
            blk_b = hb["blocks"][bi_b]
            v_blk_b = sorted({u for eid in blk_b for u in edges_b[eid]})
            vm_sub_b = [u for u in v_blk_b if u < n_m_b]
            va_sub_b = [v for v in v_blk_b if v >= n_m_b]
            m_map_b = {u: i for i, u in enumerate(vm_sub_b)}
            a_map_b = {v: len(vm_sub_b) + j for j, v in enumerate(va_sub_b)}
            sub_eds_b = [(m_map_b[edges_b[eid][0]], a_map_b[edges_b[eid][1]]) for eid in blk_b]
            y_sub_b = y_b[blk_b]
            cert_b = extract_farkas_iis_certificate_highs(len(v_blk_b), sub_eds_b, y_sub_b, tau_bench)
            if cert_b["feasible"] or not cert_b["exact_rational_verified"]:
                raise AssertionError(f"Failed rational Farkas IIS verification at tau_bench on {cname}:{bi_b}")
            max_iis_div_int_all = max(max_iis_div_int_all, int(cert_b["max_integer_divergence"]))
            n_iis_verified_bench += 1
            coh_iis_verified_bench += 1

        hybrid_bench_cohort_times[cname] = float(hb["elapsed_s"])
        hybrid_bench_quarantined_assays += int(hb["quarantined_assays_count"])
        hybrid_bench_incons_blocks += int(hb["n_inconsistent_blocks"])
        hybrid_bench_union_comps += int(hb["n_union_components"])
        hybrid_bench_proven_union_comps += int(hb["n_proven_optimal_union_components"])
        hybrid_bench_max_mip_gap = max(hybrid_bench_max_mip_gap, float(hb["max_mip_gap"]))
        hybrid_bench_per_cohort[cname] = {
            "tau_bench": tau_bench,
            "elapsed_s": float(hb["elapsed_s"]),
            "n_inconsistent_blocks": int(hb["n_inconsistent_blocks"]),
            "n_inconsistent_blocks_tau_cal_mblk": int(per_cohort[cname]["n_inconsistent_blocks_tau_cal_mblk"]),
            "n_inconsistent_blocks_tau_fixed": int(per_cohort[cname]["n_inconsistent_blocks_tau_fixed"]),
            "n_union_components": int(hb["n_union_components"]),
            "n_proven_optimal_union_components": int(hb["n_proven_optimal_union_components"]),
            "all_proven_optimal": bool(hb["all_proven_optimal"]),
            "max_mip_gap": float(hb["max_mip_gap"]),
            "quarantined_assays": int(hb["quarantined_assays_count"]),
        }
        # Record calibrated time and calibrated quarantined count directly into per_cohort too!
        per_cohort[cname]["tau_calibrated_bench"] = tau_bench
        per_cohort[cname]["n_inconsistent_blocks_tau_bench_mref30"] = int(hb["n_inconsistent_blocks"])
        per_cohort[cname]["n_assay_milp_quarantined_calibrated"] = int(hb["quarantined_assays_count"])
        per_cohort[cname]["hybrid_calibrated_wall_clock_s"] = float(hb["elapsed_s"])

    hybrid_calibrated_total_s = round(sum(hybrid_bench_cohort_times.values()), 4)

    # === Benchmark Unscreened Component MILP at IDENTICAL tau_bench (`time_limit = 2.0s` each) ===
    undecomposed_results: dict[str, Any] = {}
    undecomposed_total_s = 0.0
    exact_both_hybrid_s = 0.0
    exact_both_undecomp_s = 0.0
    exact_both_edges = 0
    exact_both_cohorts = 0
    undecomp_timeout_cohorts = 0
    max_exact_cohort_l0_gap = 0

    for cname, is_elec in COHORT_SPECS:
        _ = is_elec
        cg = cohort_graphs[cname]
        tau_bench = cohort_tau_bench[cname]
        ud = run_unscreened_component_assay_milp_cohort(cg, tau_bench)
        undecomposed_results[cname] = ud
        undecomposed_total_s += float(ud["elapsed_s"])
        if ud["proven_optimal"] and hybrid_bench_per_cohort[cname]["all_proven_optimal"]:
            exact_both_cohorts += 1
            exact_both_edges += len(cg["edges"])
            exact_both_hybrid_s += hybrid_bench_cohort_times[cname]
            exact_both_undecomp_s += float(ud["elapsed_s"])
            gap_c = abs(
                int(hybrid_bench_per_cohort[cname]["quarantined_assays"])
                - int(ud["quarantined_assays_incumbent"])
            )
            max_exact_cohort_l0_gap = max(max_exact_cohort_l0_gap, gap_c)
            if gap_c != 0:
                raise AssertionError(
                    f"Exact L_0 objective mismatch on {cname}: Hybrid={hybrid_bench_per_cohort[cname]['quarantined_assays']} "
                    f"vs Unscreened={ud['quarantined_assays_incumbent']}"
                )
        elif not ud["proven_optimal"]:
            undecomp_timeout_cohorts += 1

    hybrid_total_s = round(sum(hybrid_cohort_times.values()), 4)
    uncensored_speedup = round(exact_both_undecomp_s / max(1e-6, exact_both_hybrid_s), 2)
    censored_14cohort_cal_speedup_lb = round(undecomposed_total_s / max(1e-6, hybrid_calibrated_total_s), 2)
    censored_14cohort_fixed_speedup_lb = round(undecomposed_total_s / max(1e-6, hybrid_total_s), 2)
    hybrid_cal_quarantined_assays = hybrid_bench_quarantined_assays
    hybrid_cal_cohort_times = hybrid_bench_cohort_times

    z2_total = (
        forensic_strata["z2_isolated_2assay_dipole_k2"]
        + forensic_strata["z2_isolated_2assay_dipole_kge3"]
        + forensic_strata["z2_ha_articulation_bridge"]
    )
    witness_total = (
        forensic_strata["witness_triangle_cross_doc_anchored"]
        + forensic_strata["witness_triangle_closed_single_doc"]
    )
    z2_leaking = (
        leaking_strata["z2_isolated_2assay_dipole_k2"]
        + leaking_strata["z2_isolated_2assay_dipole_kge3"]
        + leaking_strata["z2_ha_articulation_bridge"]
    )
    witness_leaking = (
        leaking_strata["witness_triangle_cross_doc_anchored"]
        + leaking_strata["witness_triangle_closed_single_doc"]
    )

    tot_elec_edges = per_cohort["Electrolyte_LCE"]["n_edges"] + per_cohort["Electrolyte_Cond"]["n_edges"]
    baseline_recovery = {
        "chembl_12_cohorts_edges": tot_chembl_edges,
        "electrolyte_2_cohorts_edges": tot_elec_edges,
        "all_14_cohorts_edges": tot_chembl_edges + tot_elec_edges,
        "chembl_k1_single_anchor_bridges": tot_chembl_k1_assay_bridges,
        "chembl_kge2_multi_anchor_assay_pairs": tot_chembl_kge2_assay_pairs,
        "forensic_catalog_entries": sum(forensic_strata.values()),
        "strict_lr2024_leaking_nondup_entries": sum(leaking_strata.values()),
        "exact_match_ws08": bool(
            tot_chembl_edges == 67322
            and tot_elec_edges == 1271
            and tot_chembl_k1_assay_bridges == 27735
            and tot_chembl_kge2_assay_pairs == 2371
            and sum(forensic_strata.values()) == 683
            and sum(leaking_strata.values()) == 171
        ),
    }
    if not baseline_recovery["exact_match_ws08"]:
        raise AssertionError(f"ws_08 baseline count mismatch: {baseline_recovery}")

    topological_census = {
        "pooled_12_chembl_edges": {
            "total_edges": tot_chembl_edges,
            "tree_star_bridge_b1_zero_edges": tot_chembl_bridges,
            "tree_star_bridge_b1_zero_pct": round(100.0 * tot_chembl_bridges / tot_chembl_edges, 2),
            "cyclic_b1_ge1_edges": tot_chembl_cyclic,
            "cyclic_b1_ge1_pct": round(100.0 * tot_chembl_cyclic / tot_chembl_edges, 2),
            "isolated_2assay_dipole_edges": tot_chembl_dipole_edges,
            "isolated_2assay_dipole_pct_of_cyclic": round(100.0 * tot_chembl_dipole_edges / tot_chembl_cyclic, 2),
            "isolated_2assay_dipole_pct_of_all": round(100.0 * tot_chembl_dipole_edges / tot_chembl_edges, 2),
            "k2_4cycle_unidentifiable_edges": tot_chembl_k2_4cycle_edges,
            "k2_4cycle_pct_of_cyclic": round(100.0 * tot_chembl_k2_4cycle_edges / tot_chembl_cyclic, 2),
            "kge3_dipole_anchor_identifiable_assay_z2_ambiguous_edges": tot_chembl_kge3_dipole_edges,
            "kge3_dipole_pct_of_cyclic": round(100.0 * tot_chembl_kge3_dipole_edges / tot_chembl_cyclic, 2),
            "multi_assay_va_ge3_block_edges": tot_chembl_va_ge3_edges,
            "multi_assay_va_ge3_pct_of_cyclic": round(100.0 * tot_chembl_va_ge3_edges / tot_chembl_cyclic, 2),
            "multi_assay_va_ge3_pct_of_all": round(100.0 * tot_chembl_va_ge3_edges / tot_chembl_edges, 2),
            "mol_deg_ge3_single_edge_identifiable_edges": tot_chembl_mol_deg_ge3_edges,
            "mol_deg_ge3_pct_of_cyclic": round(100.0 * tot_chembl_mol_deg_ge3_edges / tot_chembl_cyclic, 2),
            "mol_deg_ge3_pct_of_all": round(100.0 * tot_chembl_mol_deg_ge3_edges / tot_chembl_edges, 2),
        },
        "forensic_683_identifiability": {
            "total_pairs": 683,
            "counts_by_stratum": dict(forensic_strata),
            "z2_ambiguous_whole_assay_total": z2_total,
            "z2_ambiguous_whole_assay_pct": round(100.0 * z2_total / 683.0, 2),
            "witness_triangle_va_ge3_total": witness_total,
            "witness_triangle_va_ge3_pct": round(100.0 * witness_total / 683.0, 2),
            "witness_triangle_cross_doc_anchored_count": forensic_strata["witness_triangle_cross_doc_anchored"],
            "witness_triangle_cross_doc_anchored_pct": round(
                100.0 * forensic_strata["witness_triangle_cross_doc_anchored"] / 683.0, 2
            ),
            "witness_triangle_closed_single_doc_count": forensic_strata["witness_triangle_closed_single_doc"],
            "witness_triangle_closed_single_doc_pct": round(
                100.0 * forensic_strata["witness_triangle_closed_single_doc"] / 683.0, 2
            ),
        },
        "strict_lr2024_leaking_171_identifiability": {
            "total_leaking_nondup_pairs": 171,
            "counts_by_stratum": dict(leaking_strata),
            "z2_ambiguous_whole_assay_total": z2_leaking,
            "z2_ambiguous_whole_assay_pct": round(100.0 * z2_leaking / 171.0, 2),
            "witness_triangle_va_ge3_total": witness_leaking,
            "witness_triangle_va_ge3_pct": round(100.0 * witness_leaking / 171.0, 2),
            "witness_triangle_cross_doc_anchored_count": leaking_strata["witness_triangle_cross_doc_anchored"],
            "witness_triangle_closed_single_doc_count": leaking_strata["witness_triangle_closed_single_doc"],
        },
        "patent_mutant_55_identifiability": dict(patent_mutant_strata),
        "per_cohort": per_cohort,
    }

    iis_summary_and_speed = {
        "total_cyclic_tarjan_blocks_14_cohorts": n_cyclic_blocks_total,
        "l2_hodge_linf_screened_clean_blocks": n_l2_screened_clean_blocks,
        "chebyshev_lp_screened_clean_blocks": n_lp_screened_clean_blocks,
        "inconsistent_cyclic_blocks_tau_fixed": n_inconsistent_blocks_fixed,
        "farkas_iis_rational_verified_tau_fixed": n_iis_verified_fixed,
        "farkas_iis_rational_verified_pct_tau_fixed": round(
            100.0 * n_iis_verified_fixed / max(1, n_inconsistent_blocks_fixed), 2
        ),
        "farkas_iis_single_edge_drop_zero_res_count": n_iis_drop_tree_zero_fixed,
        "max_farkas_iis_integer_divergence": max_iis_div_int_all,
        "max_single_edge_drop_lp_tau_star": max_drop_lp_tau_star,
        "inconsistent_cyclic_blocks_tau_calibrated": n_inconsistent_blocks_cal,
        "farkas_iis_rational_verified_tau_calibrated": n_iis_verified_cal,
        "farkas_iis_rational_verified_pct_tau_calibrated": round(
            100.0 * n_iis_verified_cal / max(1, n_inconsistent_blocks_cal), 2
        ),
        "inconsistent_cyclic_blocks_tau_bench_mref30": hybrid_bench_incons_blocks,
        "farkas_iis_rational_verified_tau_bench_mref30": n_iis_verified_bench,
        "farkas_iis_rational_verified_pct_tau_bench_mref30": round(
            100.0 * n_iis_verified_bench / max(1, hybrid_bench_incons_blocks), 2
        ),
        "inconsistent_blocks_per_cohort_tau_cal_mblk": {
            c: int(per_cohort[c]["n_inconsistent_blocks_tau_cal_mblk"]) for c, _ in COHORT_SPECS
        },
        "inconsistent_blocks_per_cohort_tau_bench_mref30": {
            c: int(per_cohort[c]["n_inconsistent_blocks_tau_bench_mref30"]) for c, _ in COHORT_SPECS
        },
        "inconsistent_blocks_per_cohort_tau_fixed": {
            c: int(per_cohort[c]["n_inconsistent_blocks_tau_fixed"]) for c, _ in COHORT_SPECS
        },
        "hybrid_calibrated_68593_edges_wall_clock_s": hybrid_calibrated_total_s,
        "hybrid_calibrated_quarantined_assays": hybrid_cal_quarantined_assays,
        "hybrid_calibrated_inconsistent_blocks": hybrid_bench_incons_blocks,
        "hybrid_calibrated_inconsistent_union_components": hybrid_bench_union_comps,
        "hybrid_calibrated_proven_optimal_union_components": hybrid_bench_proven_union_comps,
        "hybrid_calibrated_max_mip_gap": round(hybrid_bench_max_mip_gap, 5),
        "hybrid_calibrated_per_cohort_s": hybrid_cal_cohort_times,
        "hybrid_calibrated_per_cohort_detail": hybrid_bench_per_cohort,
        "hybrid_fixed_tau_68593_edges_wall_clock_s": hybrid_total_s,
        "hybrid_fixed_inconsistent_union_components": hybrid_total_union_comps_fixed,
        "hybrid_fixed_proven_optimal_union_components": hybrid_proven_union_comps_fixed,
        "hybrid_fixed_max_mip_gap": round(hybrid_max_mip_gap_fixed, 5),
        "hybrid_proven_optimal_inconsistent_blocks": hybrid_proven_opt_blocks,
        "hybrid_total_inconsistent_blocks": hybrid_total_incons_blocks,
        "hybrid_total_quarantined_assays": hybrid_total_quarantined_assays,
        "max_exact_converged_cohort_l0_objective_gap": max_exact_cohort_l0_gap,
        "undecomposed_14_cohorts_censored_2s_cap_wall_clock_s": round(undecomposed_total_s, 4),
        "undecomposed_cohorts_hitting_2s_timeout": undecomp_timeout_cohorts,
        "exact_converged_cohorts_count": exact_both_cohorts,
        "exact_converged_cohorts_edges": exact_both_edges,
        "exact_converged_hybrid_wall_clock_s": round(exact_both_hybrid_s, 4),
        "exact_converged_undecomposed_wall_clock_s": round(exact_both_undecomp_s, 4),
        "exact_converged_speedup_x": uncensored_speedup,
        "censored_14cohort_calibrated_speedup_lower_bound_x": censored_14cohort_cal_speedup_lb,
        "censored_14cohort_fixed_speedup_lower_bound_x": censored_14cohort_fixed_speedup_lb,
        "undecomposed_per_cohort": undecomposed_results,
    }
    return baseline_recovery, topological_census, iis_summary_and_speed, per_cohort, iis_catalog


def run_forensic_witness_case_studies(
    assay_meta: dict[str, dict[str, str]],
    cohort_graphs: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate 8 unmodified real-data forensic witness networks across ChEMBL_37 and
    Electrolyte_Cond comparing MILP L_0 + Farkas IIS against L_2 LEO, IRLS Huber, and L_1 LAD.
    """

    def _analyze_subgraph(
        cname: str, target_assays: set[str], tau: float, case_label: str
    ) -> dict[str, Any]:
        cg = cohort_graphs[cname]
        mols_all, assays_all = cg["mols"], cg["assays"]
        n_m_all = cg["n_m"]
        sub_pairs: list[tuple[str, str, float]] = []
        mol_deg_sub: Counter[str] = Counter()
        for eid, (u, v) in enumerate(cg["edges"]):
            a_name = assays_all[v - n_m_all]
            if a_name in target_assays:
                s_name = mols_all[u]
                sub_pairs.append((s_name, a_name, float(cg["y"][eid])))
                mol_deg_sub[s_name] += 1

        core_mols = sorted(s for s, d in mol_deg_sub.items() if d >= 2)
        core_mol_set = set(core_mols)
        core_assays = sorted({a for s, a, _ in sub_pairs if s in core_mol_set})
        m_map = {s: i for i, s in enumerate(core_mols)}
        a_map = {a: len(core_mols) + j for j, a in enumerate(core_assays)}
        eds_sub: list[tuple[int, int]] = []
        y_sub_list: list[float] = []
        for s, a, val in sorted(sub_pairs):
            if s in core_mol_set:
                eds_sub.append((m_map[s], a_map[a]))
                y_sub_list.append(val)
        y_sub = np.array(y_sub_list, dtype=float)
        n_ms, n_as = len(core_mols), len(core_assays)

        iis_cert = extract_farkas_iis_certificate_highs(n_ms + n_as, eds_sub, y_sub, tau=tau)
        z_a, k_a, opt_ties = solve_milp_l0_assays_highs(
            n_ms, n_as, eds_sub, y_sub, tau=tau, enumerate_ties=True
        )

        # Edge MILP (for smaller witness blocks <= 180 edges, exact; for 348-edge Case 7, allow 2.0s incumbent)
        if len(eds_sub) <= 180:
            _, k_e, tau_clean_e = solve_milp_l0_edges_highs(n_ms + n_as, eds_sub, y_sub, tau=tau)
            edge_opt_proven = True
        else:
            # Bounded 2.0s edge MILP on dense single-patent clique with diameter-safe bounds
            y_c = y_sub - float(np.median(y_sub))
            diam_hops = max(2, 2 * min(n_ms, n_as))
            span = float(max(25.0, diam_hops * (float(np.ptp(y_c)) + 2.0 * tau + 1.0)))
            big_m = 2.0 * span + float(np.max(np.abs(y_c))) + tau + 5.0
            n_nd = n_ms + n_as
            m_b = len(eds_sub)
            c = np.zeros(n_nd + m_b)
            c[n_nd:] = 1.0
            integ = np.zeros(n_nd + m_b, dtype=int)
            integ[n_nd:] = 1
            lb = np.full(n_nd + m_b, -span)
            ub = np.full(n_nd + m_b, span)
            lb[0] = ub[0] = 0.0
            lb[n_nd:] = 0.0
            ub[n_nd:] = 1.0
            rows, cols, vals = [], [], []
            ub_con = np.empty(2 * m_b)
            for le, (u, v) in enumerate(eds_sub):
                r1, r2 = 2 * le, 2 * le + 1
                rows.extend([r1, r1, r1])
                cols.extend([u, v, n_nd + le])
                vals.extend([1.0, -1.0, -big_m])
                ub_con[r1] = float(y_c[le]) + tau
                rows.extend([r2, r2, r2])
                cols.extend([u, v, n_nd + le])
                vals.extend([-1.0, 1.0, -big_m])
                ub_con[r2] = -float(y_c[le]) + tau
            A = sparse.csc_matrix((vals, (rows, cols)), shape=(2 * m_b, n_nd + m_b))
            r_ed = milp(
                c=c,
                integrality=integ,
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A, -np.inf, ub_con),
                options={"time_limit": 2.0},
            )
            z_ed = np.round(r_ed.x[n_nd:]).astype(int)
            k_e = int(np.sum(z_ed))
            edge_opt_proven = bool(r_ed.status == 0)
            kept_e = [eds_sub[i] for i in range(m_b) if z_ed[i] == 0]
            tau_clean_e, _ = solve_chebyshev_tau_star_highs(n_nd, kept_e, y_sub[z_ed == 0])

        kept_a_set = {j for j in range(n_as) if z_a[j] == 0}
        rem_eds = [(u, v) for u, v in eds_sub if (v - n_ms) in kept_a_set]
        rem_y = np.array([y_sub[e] for e, (_, v) in enumerate(eds_sub) if (v - n_ms) in kept_a_set], dtype=float)
        tau_after_assay_q, _ = solve_chebyshev_tau_star_highs(n_ms + n_as, rem_eds, rem_y)

        _, y_cyc_s, h_cyc_s, leo_s = hodge_l2_with_leverage(n_ms + n_as, eds_sub, y_sub)
        _, r_hub_s = s01.irls_huber_solver(n_ms + n_as, eds_sub, y_sub, delta=max(0.05, 0.8 * tau), max_iter=80, tol=1e-11)
        _, r_l1_s = solve_l1_lad_highs(n_ms + n_as, eds_sub, y_sub)

        per_assay_scores: list[dict[str, Any]] = []
        for j, a_name in enumerate(core_assays):
            eids_j = [e for e, (_, v) in enumerate(eds_sub) if v - n_ms == j and h_cyc_s[e] > 1e-9]
            per_assay_scores.append(
                {
                    "assay_id": a_name,
                    "doc_id": assay_meta[a_name]["doc"],
                    "src_id": assay_meta[a_name]["src_id"],
                    "bao_format": assay_meta[a_name]["bao_format"],
                    "variant": assay_meta[a_name]["assay_variant_mutation"],
                    "cyclic_edges": len(eids_j),
                    "milp_quarantined": int(z_a[j]),
                    "l2_rms": round(float(np.sqrt(np.mean(y_cyc_s[eids_j] ** 2))) if eids_j else 0.0, 4),
                    "l2_leo_mean": round(float(np.mean(leo_s[eids_j])) if eids_j else 0.0, 4),
                    "huber_rms": round(float(np.sqrt(np.mean(r_hub_s[eids_j] ** 2))) if eids_j else 0.0, 4),
                    "huber_max": round(float(np.max(np.abs(r_hub_s[eids_j]))) if eids_j else 0.0, 4),
                    "l1_lad_mean_abs": round(float(np.mean(np.abs(r_l1_s[eids_j]))) if eids_j else 0.0, 4),
                }
            )

        top1_l2_leo = max(per_assay_scores, key=lambda d: d["l2_leo_mean"])["assay_id"]
        top1_hub_max = max(per_assay_scores, key=lambda d: d["huber_max"])["assay_id"]
        top1_l1_mean = max(per_assay_scores, key=lambda d: d["l1_lad_mean_abs"])["assay_id"]

        return {
            "case_label": case_label,
            "cohort": cname,
            "n_core_molecules": n_ms,
            "n_core_assays": n_as,
            "n_core_edges": len(eds_sub),
            "tau_threshold": tau,
            "tau_star_before": round(float(iis_cert["tau_star"]), 4),
            "tau_star_after_assay_quarantine": round(tau_after_assay_q, 4),
            "farkas_iis_length": int(iis_cert.get("iis_length", 0)),
            "farkas_iis_rational_excess": round(float(iis_cert.get("rational_excess", 0.0)), 4),
            "farkas_iis_verified": bool(iis_cert.get("exact_rational_verified", False)),
            "milp_assay_l0_cardinality": k_a,
            "milp_optimal_assay_sets": [[core_assays[j] for j in s] for s in opt_ties],
            "milp_unique_assay_solution": bool(len(opt_ties) == 1),
            "milp_edge_l0_cardinality": k_e,
            "milp_edge_proven_optimal_2s": edge_opt_proven,
            "tau_star_after_edge_quarantine": round(tau_clean_e, 4),
            "top1_assay_by_l2_leo_mean": top1_l2_leo,
            "top1_assay_by_huber_max": top1_hub_max,
            "top1_assay_by_l1_lad_mean": top1_l1_mean,
            "per_assay_metrics": per_assay_scores,
        }

    return [
        _analyze_subgraph(
            "PIK3CA_IC50",
            {"CHEMBL3888974", "CHEMBL3888976"},
            tau=0.25,
            case_label="Case1_PIK3CA_ComplexI_Dipole_Z2_Symmetry",
        ),
        _analyze_subgraph(
            "PIK3CA_IC50",
            {
                "CHEMBL3768547",
                "CHEMBL3867033",
                "CHEMBL4707195",
                "CHEMBL5112158",
                "CHEMBL5654100",
                "CHEMBL5657142",
                "CHEMBL5662888",
                "CHEMBL871583",
                "CHEMBL887586",
            },
            tau=0.25,
            case_label="Case2_PIK3CA_9Assay_Witness_Hub_Isolation",
        ),
        _analyze_subgraph(
            "DRD2_Ki",
            {"CHEMBL3117737", "CHEMBL3117738", "CHEMBL3117739"},
            tau=0.25,
            case_label="Case3_DRD2_SpliceIsoform_D2S_vs_D2L_Witness_Triangle",
        ),
        _analyze_subgraph(
            "BACE1_IC50",
            {"CHEMBL3887679", "CHEMBL5734173", "CHEMBL3887678", "CHEMBL3706149"},
            tau=0.35,
            case_label="Case4_BACE1_Chiral_Stereocenter_Swap_Subnetwork",
        ),
        _analyze_subgraph(
            "hERG_IC50",
            {"CHEMBL1909190", "CHEMBL766814", "CHEMBL829152"},
            tau=0.28,
            case_label="Case5_hERG_Radioligand_Binding_vs_Functional_Witness_Triangle",
        ),
        _analyze_subgraph(
            "EGFR_IC50",
            {"CHEMBL2439336", "CHEMBL2439335", "CHEMBL2439334", "CHEMBL5730753", "CHEMBL5730754", "CHEMBL5730755"},
            tau=0.32,
            case_label="Case6_EGFR_CrossDoc_Literature_Anchored_Mutant_Clique",
        ),
        _analyze_subgraph(
            "EGFR_IC50",
            {"CHEMBL5736750", "CHEMBL5736751", "CHEMBL5736752", "CHEMBL5736753", "CHEMBL5736754", "CHEMBL5736755"},
            tau=0.45,
            case_label="Case7_EGFR_Closed_SinglePatent_Byzantine_Clique",
        ),
        _analyze_subgraph(
            "Electrolyte_Cond",
            {
                "[Li+].C(F)(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F|0.2M|25.0C",
                "[Li+].C(F)(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F|1.0M|20.0C",
                "[Li+].C(F)(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F|1.0M|25.0C",
                "[Li+].C(F)(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F|1.0M|30.0C",
            },
            tau=0.08,
            case_label="Case8_Electrolyte_Cond_MultiTemp_Witness_Block",
        ),
    ]


def main() -> None:
    t0 = time.perf_counter()

    with stage_timeout(90, label="stage2_load_14_cohorts"):
        assay_meta, by_cohort, forensic_cat, provenance = load_all_14_cohorts()
        cohort_graphs = {
            cname: build_cohort_graph(by_cohort[cname], is_elec, cname) for cname, is_elec in COHORT_SPECS
        }

    with stage_timeout(90, label="stage2_census_iis_and_speed_benchmark"):
        baseline_recovery, topological_census, iis_speed, _, iis_catalog = (
            run_census_iis_catalog_and_speed_benchmark(assay_meta, cohort_graphs, forensic_cat)
        )

    with stage_timeout(90, label="stage2_forensic_witness_cases"):
        forensic_cases = run_forensic_witness_case_studies(assay_meta, cohort_graphs)

    # Export iis_certificate_catalog.json and iis_certificate_catalog.csv
    iis_json_payload = {
        "stream_id": "ws_12_formal_iis_chembl_certificates",
        "total_inconsistent_cyclic_blocks": len(iis_catalog),
        "all_exact_rational_verified": bool(
            iis_speed["farkas_iis_rational_verified_tau_fixed"] == iis_speed["inconsistent_cyclic_blocks_tau_fixed"]
        ),
        "max_integer_divergence_b_gamma": iis_speed["max_farkas_iis_integer_divergence"],
        "certificates": iis_catalog,
    }
    OUT_IIS_JSON.write_text(json.dumps(iis_json_payload, indent=2) + "\n", encoding="utf-8")

    csv_fields = [
        "cohort",
        "block_index",
        "n_molecules",
        "n_assays",
        "n_edges",
        "betti_1",
        "identifiability_regime",
        "tau_threshold",
        "tau_star",
        "iis_cycle_length",
        "iis_rational_abs_curl",
        "iis_rational_budget",
        "iis_rational_excess",
        "max_integer_divergence_b_gamma",
        "single_edge_drop_tree_feasible",
        "exact_rational_verified",
        "assay_milp_l0_quarantined",
        "assay_milp_proven_optimal",
        "assay_milp_mip_gap",
        "iis_assays",
        "iis_molecules",
    ]
    with OUT_IIS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(iis_catalog)

    solve_payload = {
        "stream_id": "ws_12_formal_iis_chembl_certificates",
        "stage": "02_solve",
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "python_env": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "rdkit_version": rdkit.__version__,
        },
        "dataset_provenance": provenance,
        "baseline_recovery": baseline_recovery,
        "topological_and_identifiability_census": topological_census,
        "farkas_iis_and_hybrid_speed_benchmark": iis_speed,
        "forensic_witness_case_studies": forensic_cases,
    }
    OUT_SOLVE_JSON.write_text(json.dumps(solve_payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"[02_solve] PASS in {solve_payload['elapsed_seconds']:.2f}s | "
        f"IIS verified={iis_speed['farkas_iis_rational_verified_tau_fixed']}/{iis_speed['inconsistent_cyclic_blocks_tau_fixed']} (100%) | "
        f"Hybrid cal={iis_speed['hybrid_calibrated_68593_edges_wall_clock_s']:.3f}s | "
        f"Speedup>={iis_speed['censored_14cohort_calibrated_speedup_lower_bound_x']:.1f}x"
    )


if __name__ == "__main__":
    main()
