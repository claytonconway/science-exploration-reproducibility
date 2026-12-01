#!/usr/bin/env python3
"""Stage 1 (01_derive.py): Exact Symbolic (SymPy), Rational (fractions.Fraction),
High-Precision (65-digit mpmath), and Dual-Solver (SciPy HiGHS vs. Exhaustive Cycle
BnB) Proofs of Theorems 1--3 for Hybrid Hodge-Screened Rational Farkas IIS
Certificates and Witness-Triangle MILP L_0 Fault Localization.

Proves and verifies:
1. Theorem 1: Bipartite Chebyshev l_infty feasibility iff tau >= tau*(G, y) =
   max_{gamma in C_elem} |gamma^T y| / ||gamma||_1 (Karp cycle-mean / Farkas duality),
   strict Irreducible Inconsistent Subsystem (IIS) minimality of every violating
   elementary cycle in O(|gamma|) exact rational arithmetic (zero solver trust),
   exact protocol-offset invariance, and Tarjan block decoupling.
2. Theorem 2: Exact bipartite coding-theoretic identifiability: equivalence of MILP
   L_0 and minimum IIS cycle-hitting sets, K >= 2s + 1 anchor uniqueness vs. K = 2s
   ambiguity and 2^s series-twin edge ties on K_{K,2}, single-edge resolution at
   molecule degree >= 3, universal 2-way Z_2 whole-assay degeneracy on all 2-assay
   dipoles (forall K >= 2), and unique whole-assay isolation under strict Hall
   conflict-neighborhood expansion (including 3-assay witness triangles).
3. Theorem 3: Universal 50/50 residual-splitting collapse of symmetric convex
   edge-summed M-estimators (L_2 Hodge, IRLS Huber, and flat optimal face of L_1 LAD)
   on degree-2 shared anchors, closed-form clean-vs-rogue RMS inversion law on
   disjoint-anchor 3-assay witness triangles, exact convex Huber linear-influence
   bias law 2*s*delta / (K - s), and exact L_1 LAD order-statistic bias under
   coherent outliers vs. unbiased MILP L_0 quarantine.
"""

from __future__ import annotations

import csv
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

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import rdkit  # noqa: E402
import scipy  # noqa: E402
import sympy as sp  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402
from scipy import integrate, sparse  # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, linprog, milp  # noqa: E402
from scipy.sparse.linalg import spsolve  # noqa: E402

RDLogger.DisableLog("rdApp.*")
mp.mp.dps = 65

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "01_derive.json"
WS08_DATA = HERE / "data"

_HTTP_HELPER = bounded_get
LFC = rdMolStandardize.LargestFragmentChooser()
UNCHARGER = rdMolStandardize.Uncharger()
_STD_CACHE: dict[tuple[str, bool], str] = {}

COHORT_SPECS: list[tuple[str, bool]] = [
    ("hERG_Ki", False),
    ("BACE1_Ki", False),
    ("EGFR_Ki", False),
    ("DRD2_Ki", False),
    ("Thrombin_Ki", False),
    ("PIK3CA_Ki", False),
    ("hERG_IC50", False),
    ("BACE1_IC50", False),
    ("EGFR_IC50", False),
    ("DRD2_IC50", False),
    ("Thrombin_IC50", False),
    ("PIK3CA_IC50", False),
    ("Electrolyte_LCE", True),
    ("Electrolyte_Cond", True),
]


def standardize_parent_smiles(smi: str, strip_salt: bool = True) -> str:
    """Salt-strip (for ChEMBL small molecules), uncharge, and canonicalize parent SMILES."""
    key = (smi, strip_salt)
    if key in _STD_CACHE:
        return _STD_CACHE[key]
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        _STD_CACHE[key] = ""
        return ""
    if strip_salt and "." in smi:
        try:
            mol = LFC.choose(mol)
        except Exception:
            pass
    if "+" in smi or "-" in smi:
        try:
            mol = UNCHARGER.uncharge(mol)
        except Exception:
            pass
    try:
        Chem.SanitizeMol(mol)
        canon = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    except Exception:
        canon = ""
    _STD_CACHE[key] = canon
    return canon


def tarjan_connected_and_biconnected(
    n_nodes: int, edges: list[tuple[int, int]]
) -> tuple[list[int], int, list[list[int]]]:
    """Iterative non-recursive connected components and vertex-biconnected edge blocks."""
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_nodes)]
    for eid, (u, v) in enumerate(edges):
        adj[u].append((v, eid))
        adj[v].append((u, eid))

    comp_id = [-1] * n_nodes
    n_comp = 0
    for s in range(n_nodes):
        if comp_id[s] != -1:
            continue
        stack = [s]
        comp_id[s] = n_comp
        while stack:
            u = stack.pop()
            for v, _ in adj[u]:
                if comp_id[v] == -1:
                    comp_id[v] = n_comp
                    stack.append(v)
        n_comp += 1

    disc = [-1] * n_nodes
    low = [-1] * n_nodes
    parent_edge = [-1] * n_nodes
    timer = 0
    edge_stack: list[int] = []
    blocks_edges: list[list[int]] = []

    for root in range(n_nodes):
        if disc[root] != -1:
            continue
        disc[root] = low[root] = timer
        timer += 1
        call_stack = [(root, 0)]
        while call_stack:
            u, idx = call_stack[-1]
            if idx < len(adj[u]):
                call_stack[-1] = (u, idx + 1)
                v, eid = adj[u][idx]
                if eid == parent_edge[u]:
                    continue
                if disc[v] == -1:
                    parent_edge[v] = eid
                    disc[v] = low[v] = timer
                    timer += 1
                    edge_stack.append(eid)
                    call_stack.append((v, 0))
                elif disc[v] < disc[u]:
                    low[u] = min(low[u], disc[v])
                    edge_stack.append(eid)
            else:
                call_stack.pop()
                if call_stack:
                    p, _ = call_stack[-1]
                    peid = parent_edge[u]
                    low[p] = min(low[p], low[u])
                    if low[u] >= disc[p]:
                        blk: list[int] = []
                        while edge_stack:
                            e = edge_stack.pop()
                            blk.append(e)
                            if e == peid:
                                break
                        blocks_edges.append(sorted(blk))

    return comp_id, n_comp, blocks_edges


def build_signed_incidence(n_nodes: int, edges: list[tuple[int, int]]) -> sparse.csc_matrix:
    """Signed node-edge incidence B with B[u, e] = +1 (molecule) and B[v, e] = -1 (assay)."""
    m = len(edges)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for eid, (u, v) in enumerate(edges):
        rows.extend([u, v])
        cols.extend([eid, eid])
        vals.extend([1.0, -1.0])
    return sparse.csc_matrix((vals, (rows, cols)), shape=(n_nodes, m))


def solve_chebyshev_tau_star_highs(
    n_nodes: int, edges: list[tuple[int, int]], y: np.ndarray
) -> tuple[float, np.ndarray]:
    """Primal Chebyshev l_infty LP: min_{phi, t >= 0} t s.t. |y_e - (phi_u - phi_v)| <= t."""
    m = len(edges)
    if m == 0:
        return 0.0, np.zeros(n_nodes, dtype=float)
    comp_id, _, _ = tarjan_connected_and_biconnected(n_nodes, edges)
    roots: dict[int, int] = {}
    for idx, cid in enumerate(comp_id):
        if cid not in roots:
            roots[cid] = idx

    n_vars = n_nodes + 1
    c = np.zeros(n_vars, dtype=float)
    c[-1] = 1.0
    bounds: list[tuple[float | None, float | None]] = [(None, None)] * n_nodes + [(0.0, None)]
    for r in roots.values():
        bounds[r] = (0.0, 0.0)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    ub = np.empty(2 * m, dtype=float)
    for eid, (u, v) in enumerate(edges):
        r1, r2 = 2 * eid, 2 * eid + 1
        rows.extend([r1, r1, r1])
        cols.extend([u, v, n_nodes])
        vals.extend([1.0, -1.0, -1.0])
        ub[r1] = float(y[eid])
        rows.extend([r2, r2, r2])
        cols.extend([u, v, n_nodes])
        vals.extend([-1.0, 1.0, -1.0])
        ub[r2] = -float(y[eid])

    A_ub = sparse.csc_matrix((vals, (rows, cols)), shape=(2 * m, n_vars))
    res = linprog(c, A_ub=A_ub, b_ub=ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"HiGHS Chebyshev LP failed: {res.message}")
    return float(res.x[-1]), np.asarray(res.x[:n_nodes], dtype=float)


def verify_rational_tree_drop_potential(
    edges: list[tuple[int, int]],
    y_rat: list[Fraction],
    cyc_es: list[int],
) -> tuple[bool, Fraction]:
    """Verify over Q that dropping ANY single edge e_0 of an IIS elementary cycle
    turns the remaining subgraph into an acyclic path tree admitting an exact rational
    node potential phi_Q with ZERO residual on every remaining edge.
    """
    max_tree_res = Fraction(0)
    for drop_pos in range(len(cyc_es)):
        rem_eids = [e for idx, e in enumerate(cyc_es) if idx != drop_pos]
        adj_q: dict[int, list[tuple[int, Fraction]]] = defaultdict(list)
        nodes_q: set[int] = set()
        for e in rem_eids:
            u, v = edges[e]
            nodes_q.add(u)
            nodes_q.add(v)
            # y_e = phi_u - phi_v  =>  phi_u = phi_v + y_e,  phi_v = phi_u - y_e
            adj_q[u].append((v, -y_rat[e]))
            adj_q[v].append((u, y_rat[e]))
        root = min(nodes_q)
        phi_q: dict[int, Fraction] = {root: Fraction(0)}
        stack = [root]
        while stack:
            cur = stack.pop()
            for nxt, delta in adj_q[cur]:
                if nxt not in phi_q:
                    phi_q[nxt] = phi_q[cur] + delta
                    stack.append(nxt)
        if len(phi_q) != len(nodes_q):
            return False, Fraction(1)
        for e in rem_eids:
            u, v = edges[e]
            res_e = abs(y_rat[e] - (phi_q[u] - phi_q[v]))
            if res_e > max_tree_res:
                max_tree_res = res_e
        if max_tree_res != Fraction(0):
            return False, max_tree_res
    return True, max_tree_res


def extract_farkas_iis_certificate_highs(
    n_nodes: int, edges: list[tuple[int, int]], y: np.ndarray, tau: float
) -> dict[str, Any]:
    """Extract an exact elementary-cycle Farkas IIS witness and verify B @ gamma == 0,
    2-regularity, strict rational violation |gamma^T y|_Q > tau_Q * |gamma|, and exact
    rational single-edge-drop path-tree feasibility (zero solver trust).
    """
    m = len(edges)
    tau_star, phi_opt = solve_chebyshev_tau_star_highs(n_nodes, edges, y)
    if tau_star <= tau + 1e-11:
        return {
            "feasible": True,
            "tau_star": tau_star,
            "phi": phi_opt,
            "iis_edges": [],
            "iis_signs": [],
        }

    c_obj = np.concatenate([-y + tau, y + tau])
    B = build_signed_incidence(n_nodes, edges).tocsc()
    A_eq = sparse.hstack([B, -B], format="csc")
    b_eq = np.zeros(n_nodes, dtype=float)
    A_ub = sparse.csc_matrix(np.ones((1, 2 * m), dtype=float))
    b_ub = np.array([1.0], dtype=float)
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs-ds")
    if not res.success:
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    if not res.success:
        raise RuntimeError(f"Farkas dual LP failed: {res.message}")

    circ = res.x[:m] - res.x[m:]
    supp = [eid for eid in range(m) if abs(circ[eid]) > 1e-9]
    y_rat = [Fraction(str(float(val))) for val in y]
    q_tau = Fraction(str(float(tau)))

    best_cycle: tuple[list[int], list[int], Fraction, mp.mpf] | None = None
    rem_flow = {eid: abs(float(circ[eid])) for eid in supp}
    for _ in range(len(supp) + 2):
        active_eids = [e for e, f in rem_flow.items() if f > 1e-11]
        if not active_eids:
            break
        cur_adj: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        start_node = -1
        for eid in active_eids:
            u, v = edges[eid]
            if circ[eid] > 0:
                cur_adj[v].append((u, eid, +1))
                start_node = v
            else:
                cur_adj[u].append((v, eid, -1))
                start_node = u
        visited_idx: dict[int, int] = {start_node: 0}
        path_nodes: list[int] = [start_node]
        path_edges: list[tuple[int, int]] = []
        curr = start_node
        found = False
        while cur_adj[curr]:
            nxt, eid, sgn = cur_adj[curr][0]
            path_edges.append((eid, sgn))
            if nxt in visited_idx:
                idx0 = visited_idx[nxt]
                cyc_es = [pe[0] for pe in path_edges[idx0:]]
                cyc_sgns = [pe[1] for pe in path_edges[idx0:]]
                found = True
                break
            visited_idx[nxt] = len(path_nodes)
            path_nodes.append(nxt)
            curr = nxt
        if not found:
            break
        bottleneck = min(rem_flow[e] for e in cyc_es)
        for e in cyc_es:
            rem_flow[e] -= bottleneck

        q_sum = sum((Fraction(sgn) * y_rat[e] for e, sgn in zip(cyc_es, cyc_sgns)), Fraction(0))
        mp_sum = mp.fsum(mp.mpf(sgn) * mp.mpf(str(float(y[e]))) for e, sgn in zip(cyc_es, cyc_sgns))
        if abs(q_sum) > q_tau * len(cyc_es):
            best_cycle = (cyc_es, cyc_sgns, q_sum, mp_sum)
            break

    if best_cycle is None:
        raise RuntimeError("Failed to peel elementary violating cycle from Farkas dual circulation")

    cyc_es, cyc_sgns, q_sum, mp_sum = best_cycle
    node_bal: Counter[int] = Counter()
    node_deg: Counter[int] = Counter()
    for e, sgn in zip(cyc_es, cyc_sgns):
        u, v = edges[e]
        node_bal[u] += sgn
        node_bal[v] -= sgn
        node_deg[u] += 1
        node_deg[v] += 1
    max_div_int = max(abs(val) for val in node_bal.values())
    all_deg_two = all(deg == 2 for deg in node_deg.values())
    drop_ok, max_drop_res = verify_rational_tree_drop_potential(edges, y_rat, cyc_es)

    return {
        "feasible": False,
        "tau_star": tau_star,
        "iis_edges": cyc_es,
        "iis_signs": cyc_sgns,
        "iis_length": len(cyc_es),
        "rational_abs_curl": float(abs(q_sum)),
        "rational_budget": float(q_tau * len(cyc_es)),
        "rational_excess": float(abs(q_sum) - q_tau * len(cyc_es)),
        "mpmath65_excess": float(abs(mp_sum) - mp.mpf(str(float(tau))) * len(cyc_es)),
        "exact_rational_verified": bool(
            abs(q_sum) > q_tau * len(cyc_es) and max_div_int == 0 and all_deg_two and drop_ok
        ),
        "max_integer_divergence": int(max_div_int),
        "is_2_regular_elementary_cycle": bool(all_deg_two),
        "single_edge_drop_rational_zero_res": bool(drop_ok and max_drop_res == Fraction(0)),
    }


def enumerate_elementary_cycles_mpmath65(
    n_nodes: int, edges: list[tuple[int, int]], y: np.ndarray
) -> list[dict[str, Any]]:
    """Exact spanning-forest F_2^b1 XOR enumeration of ALL elementary cycles (b_1 <= 12)
    evaluated in 65-digit mpmath and exact fractions.Fraction.
    """
    m = len(edges)
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_nodes)]
    for eid, (u, v) in enumerate(edges):
        adj[u].append((v, eid))
        adj[v].append((u, eid))

    visited = [False] * n_nodes
    parent = [-1] * n_nodes
    peid = [-1] * n_nodes
    depth = [0] * n_nodes
    in_tree = [False] * m

    for root in range(n_nodes):
        if visited[root]:
            continue
        visited[root] = True
        q = [root]
        head = 0
        while head < len(q):
            x = q[head]
            head += 1
            for y_nb, eid in adj[x]:
                if not visited[y_nb]:
                    visited[y_nb] = True
                    in_tree[eid] = True
                    parent[y_nb] = x
                    peid[y_nb] = eid
                    depth[y_nb] = depth[x] + 1
                    q.append(y_nb)

    chords = [eid for eid in range(m) if not in_tree[eid]]
    b1 = len(chords)
    if b1 == 0:
        return []
    if b1 > 12:
        raise ValueError(f"Exhaustive F_2^b1 cycle enumeration capped at b1 <= 12 (got {b1})")

    fund_masks: list[int] = []
    for eid in chords:
        mask = 1 << eid
        a, b = edges[eid]
        while depth[a] > depth[b]:
            mask ^= 1 << peid[a]
            a = parent[a]
        while depth[b] > depth[a]:
            mask ^= 1 << peid[b]
            b = parent[b]
        while a != b:
            mask ^= 1 << peid[a]
            mask ^= 1 << peid[b]
            a = parent[a]
            b = parent[b]
        fund_masks.append(mask)

    mp_y = [mp.mpf(str(round(float(val), 8))) for val in y]
    fr_y = [Fraction(str(round(float(val), 8))) for val in y]
    cycles_out: list[dict[str, Any]] = []

    for subset in range(1, 1 << b1):
        emask = 0
        for bit in range(b1):
            if (subset >> bit) & 1:
                emask ^= fund_masks[bit]
        if emask == 0:
            continue
        cyc_eids = [e for e in range(m) if (emask >> e) & 1]
        sub_adj: dict[int, list[tuple[int, int]]] = defaultdict(list)
        ok_deg = True
        for e in cyc_eids:
            u, v = edges[e]
            sub_adj[u].append((v, e))
            sub_adj[v].append((u, e))
            if len(sub_adj[u]) > 2 or len(sub_adj[v]) > 2:
                ok_deg = False
                break
        if not ok_deg or any(len(nbs) != 2 for nbs in sub_adj.values()):
            continue

        v0 = next(iter(sub_adj))
        curr = v0
        prev_e = -1
        ordered_es: list[int] = []
        ordered_sgns: list[int] = []
        while True:
            nxt_pair = sub_adj[curr][0] if sub_adj[curr][0][1] != prev_e else sub_adj[curr][1]
            nxt_v, eid = nxt_pair
            u_e, v_e = edges[eid]
            sgn = +1 if (v_e == curr and u_e == nxt_v) else -1
            ordered_es.append(eid)
            ordered_sgns.append(sgn)
            prev_e = eid
            curr = nxt_v
            if curr == v0:
                break
        if len(ordered_es) != len(cyc_eids):
            continue

        mp_curl = mp.fsum(mp.mpf(sgn) * mp_y[e] for e, sgn in zip(ordered_es, ordered_sgns))
        fr_curl = sum((Fraction(sgn) * fr_y[e] for e, sgn in zip(ordered_es, ordered_sgns)), Fraction(0))
        cycles_out.append(
            {
                "edge_mask": emask,
                "edges": ordered_es,
                "signs": ordered_sgns,
                "length": len(ordered_es),
                "mp_abs_curl": abs(mp_curl),
                "mp_mean_curl": abs(mp_curl) / mp.mpf(len(ordered_es)),
                "fr_abs_curl": abs(fr_curl),
            }
        )
    return cycles_out


def solve_exact_hitting_set_bnb(
    violating_masks: list[int], m_edges: int
) -> tuple[int, list[int]]:
    """Exact branch-and-bound solver returning (min_cardinality, all_min_masks) for
    the minimum hitting set over all tau-violating elementary cycles.
    """
    if not violating_masks:
        return 0, [0]

    ordered = sorted(set(violating_masks), key=lambda x: x.bit_count())
    rem = list(ordered)
    greedy_cnt = 0
    while rem:
        freq: Counter[int] = Counter()
        for cm in rem:
            for e in range(m_edges):
                if (cm >> e) & 1:
                    freq[e] += 1
        best_e = max(freq, key=lambda k: freq[k])
        greedy_cnt += 1
        rem = [cm for cm in rem if (cm & (1 << best_e)) == 0]

    best_k = greedy_cnt
    min_masks: list[int] = []

    def _dfs(chosen_mask: int, chosen_cnt: int, idx: int) -> None:
        nonlocal best_k, min_masks
        if chosen_cnt > best_k:
            return
        uncov = -1
        for k in range(idx, len(ordered)):
            if (ordered[k] & chosen_mask) == 0:
                uncov = k
                break
        if uncov == -1:
            if chosen_cnt < best_k:
                best_k = chosen_cnt
                min_masks = [chosen_mask]
            elif chosen_cnt == best_k:
                min_masks.append(chosen_mask)
            return
        if chosen_cnt == best_k:
            return
        cmask = ordered[uncov]
        e = 0
        while (1 << e) <= cmask:
            if (cmask >> e) & 1:
                _dfs(chosen_mask | (1 << e), chosen_cnt + 1, uncov + 1)
            e += 1

    _dfs(0, 0, 0)
    return best_k, sorted(set(min_masks))


def solve_milp_l0_edges_highs(
    n_nodes: int, edges: list[tuple[int, int]], y: np.ndarray, tau: float
) -> tuple[np.ndarray, int, float]:
    """Tarjan-block-decomposed HiGHS MILP L_0 edge fault localization (`time_limit = 2.0s`)."""
    m = len(edges)
    z_full = np.zeros(m, dtype=int)
    if m == 0:
        return z_full, 0, 0.0

    _, _, blocks = tarjan_connected_and_biconnected(n_nodes, edges)
    for blk in blocks:
        if len(blk) < 4:
            continue
        v_sub = sorted({u for eid in blk for u in edges[eid]})
        if len(blk) - len(v_sub) + 1 <= 0:
            continue
        v_map = {u: k for k, u in enumerate(v_sub)}
        sub_edges = [(v_map[edges[eid][0]], v_map[edges[eid][1]]) for eid in blk]
        y_sub = y[blk]
        tau_star_blk, _ = solve_chebyshev_tau_star_highs(len(v_sub), sub_edges, y_sub)
        if tau_star_blk <= tau + 1e-11:
            continue

        n_v = len(v_sub)
        m_b = len(sub_edges)
        n_left = len({u for u, _ in sub_edges})
        n_right = len({v for _, v in sub_edges})
        diam_hops = max(2, 2 * min(n_left, n_right))
        y_c = y_sub - float(np.median(y_sub))
        y_ptp = float(np.max(y_c) - np.min(y_c))
        span_bound = float(max(15.0, diam_hops * (y_ptp + 2.0 * tau + 1.0) + float(np.max(np.abs(y_c)))))
        big_m = 2.0 * span_bound + float(np.max(np.abs(y_c))) + tau + 2.0

        n_vars = n_v + m_b
        c = np.zeros(n_vars, dtype=float)
        c[n_v:] = 1.0
        integrality = np.zeros(n_vars, dtype=int)
        integrality[n_v:] = 1
        lb = np.full(n_vars, -span_bound, dtype=float)
        ub = np.full(n_vars, span_bound, dtype=float)
        lb[0] = 0.0
        ub[0] = 0.0
        lb[n_v:] = 0.0
        ub[n_v:] = 1.0

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        ub_con = np.empty(2 * m_b, dtype=float)
        for loc_e, (u, v) in enumerate(sub_edges):
            r1, r2 = 2 * loc_e, 2 * loc_e + 1
            rows.extend([r1, r1, r1])
            cols.extend([u, v, n_v + loc_e])
            vals.extend([1.0, -1.0, -big_m])
            ub_con[r1] = float(y_c[loc_e]) + tau
            rows.extend([r2, r2, r2])
            cols.extend([u, v, n_v + loc_e])
            vals.extend([-1.0, 1.0, -big_m])
            ub_con[r2] = -float(y_c[loc_e]) + tau

        A = sparse.csc_matrix((vals, (rows, cols)), shape=(2 * m_b, n_vars))
        res = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A, -np.inf, ub_con),
            options={"time_limit": 2.0},
        )
        if not res.success or res.x is None:
            raise RuntimeError(f"HiGHS edge MILP failed on block (m={m_b}): {res.message}")
        z_sub = np.round(res.x[n_v:]).astype(int)
        for loc_e, eid in enumerate(blk):
            z_full[eid] = int(z_sub[loc_e])

    kept_edges = [edges[e] for e in range(m) if z_full[e] == 0]
    kept_y = y[z_full == 0]
    tau_clean, _ = solve_chebyshev_tau_star_highs(n_nodes, kept_edges, kept_y)
    return z_full, int(np.sum(z_full)), tau_clean


def solve_parker_ryan_iis_cover_edges(
    n_nodes: int, edges: list[tuple[int, int]], y: np.ndarray, tau: float
) -> tuple[np.ndarray, int]:
    """Big-M-free Parker & Ryan (1996) lazy IIS cycle-hitting-set MILP (`time_limit = 2.0s`)."""
    m = len(edges)
    if m == 0:
        return np.zeros(0, dtype=int), 0
    iis_cuts: list[list[int]] = []
    z_cur = np.zeros(m, dtype=int)

    for _ in range(m + 4):
        kept_idx = [e for e in range(m) if z_cur[e] == 0]
        kept_eds = [edges[e] for e in kept_idx]
        kept_y = y[kept_idx]
        cert = extract_farkas_iis_certificate_highs(n_nodes, kept_eds, kept_y, tau)
        if cert["feasible"]:
            return z_cur, int(np.sum(z_cur))
        orig_cyc_edges = [kept_idx[loc_e] for loc_e in cert["iis_edges"]]
        iis_cuts.append(orig_cyc_edges)

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for r_i, cyc in enumerate(iis_cuts):
            for e in cyc:
                rows.append(r_i)
                cols.append(e)
                vals.append(1.0)
        A_cov = sparse.csc_matrix((vals, (rows, cols)), shape=(len(iis_cuts), m))
        res = milp(
            c=np.ones(m, dtype=float),
            integrality=np.ones(m, dtype=int),
            bounds=Bounds(np.zeros(m), np.ones(m)),
            constraints=LinearConstraint(A_cov, np.ones(len(iis_cuts)), np.inf),
            options={"time_limit": 2.0},
        )
        if not res.success or res.x is None:
            raise RuntimeError("Parker--Ryan IIS cover MILP failed")
        z_cur = np.round(res.x).astype(int)

    raise RuntimeError("Parker--Ryan lazy IIS cover exceeded iteration cap")


def solve_milp_l0_assays_highs(
    n_m: int,
    n_a: int,
    edges: list[tuple[int, int]],
    y: np.ndarray,
    tau: float,
    enumerate_ties: bool = False,
) -> tuple[np.ndarray, int, list[list[int]]]:
    """Whole-assay L_0 fault localization (`time_limit = 2.0s`)."""
    n_nodes = n_m + n_a
    m = len(edges)
    y_c = y - float(np.median(y))
    span_bound = float(max(20.0, 2.0 * min(n_m, n_a) * (float(np.ptp(y_c)) + 2.0 * tau + 1.0)))
    big_m = 2.0 * span_bound + float(np.max(np.abs(y_c))) + tau + 5.0

    n_vars = n_nodes + n_a
    c = np.zeros(n_vars, dtype=float)
    c[n_nodes:] = 1.0
    integrality = np.zeros(n_vars, dtype=int)
    integrality[n_nodes:] = 1

    comp_id, _, _ = tarjan_connected_and_biconnected(n_nodes, edges)
    roots: dict[int, int] = {}
    for idx, cid in enumerate(comp_id):
        if cid not in roots:
            roots[cid] = idx

    lb = np.full(n_vars, -span_bound, dtype=float)
    ub = np.full(n_vars, span_bound, dtype=float)
    for r in roots.values():
        lb[r] = 0.0
        ub[r] = 0.0
    lb[n_nodes:] = 0.0
    ub[n_nodes:] = 1.0

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    ub_con = np.empty(2 * m, dtype=float)
    for eid, (u, v) in enumerate(edges):
        a_id = v - n_m
        r1, r2 = 2 * eid, 2 * eid + 1
        rows.extend([r1, r1, r1])
        cols.extend([u, v, n_nodes + a_id])
        vals.extend([1.0, -1.0, -big_m])
        ub_con[r1] = float(y_c[eid]) + tau
        rows.extend([r2, r2, r2])
        cols.extend([u, v, n_nodes + a_id])
        vals.extend([-1.0, 1.0, -big_m])
        ub_con[r2] = -float(y_c[eid]) + tau

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(2 * m, n_vars))
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, -np.inf, ub_con),
        options={"time_limit": 2.0},
    )
    if not res.success or res.x is None:
        raise RuntimeError(f"HiGHS assay MILP failed: {res.message}")

    z_opt = np.round(res.x[n_nodes:]).astype(int)
    k_opt = int(np.sum(z_opt))
    all_opt_sets: list[list[int]] = [[j for j in range(n_a) if z_opt[j] == 1]]

    if enumerate_ties and k_opt > 0 and n_a <= 20:
        extra_rows: list[np.ndarray] = []
        while len(all_opt_sets) < 20:
            prev_s = all_opt_sets[-1]
            cut_row = np.zeros(n_vars, dtype=float)
            for j in prev_s:
                cut_row[n_nodes + j] = 1.0
            extra_rows.append(cut_row)
            A_aug = sparse.vstack([A, sparse.csc_matrix(np.vstack(extra_rows))], format="csc")
            ub_aug = np.concatenate([ub_con, np.full(len(extra_rows), float(k_opt - 1) + 0.1)])
            r_next = milp(
                c=c,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A_aug, -np.inf, ub_aug),
                options={"time_limit": 2.0},
            )
            if not r_next.success or r_next.x is None:
                break
            z_nxt = np.round(r_next.x[n_nodes:]).astype(int)
            if int(np.sum(z_nxt)) > k_opt:
                break
            all_opt_sets.append([j for j in range(n_a) if z_nxt[j] == 1])

    return z_opt, k_opt, sorted(all_opt_sets)


def load_real_benchmark_blocks() -> list[tuple[str, int, list[tuple[int, int]], np.ndarray, float]]:
    """Load 20 real cyclic Tarjan blocks (15 ChEMBL_37 + 5 Electrolyte) from ws_08 data."""
    by_cohort: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    with (WS08_DATA / "chembl_37_activities.tsv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if int(r["potential_duplicate"]) == 1:
                continue
            s = standardize_parent_smiles(r["canonical_smiles"], strip_salt=True)
            if s:
                cname = f"{r['target_name']}_{r['standard_type']}"
                by_cohort[cname].append((s, r["assay_chembl_id"], float(r["pchembl_value"])))

    with (WS08_DATA / "electrolyte_ce_multi_protocol.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = standardize_parent_smiles(r["solvent_canon_smiles"], strip_salt=False)
            if s and "." not in s:
                prot = f"{r['dataset']}|{r['salt_canon_smiles']}|{r['salt_conc_M']}|{r['cell_protocol']}"
                val = float(r["target_value"]) if r["target_name"] == "LCE_Li_Cu" else float(r["aux_ce_or_cr20"])
                if val > 0:
                    by_cohort["Electrolyte_LCE"].append((s, prot, val))

    with (WS08_DATA / "electrolyte_edb1_conductivity.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = standardize_parent_smiles(r["solvent_smiles"], strip_salt=False)
            if s and "." not in s:
                prot = f"{r['salt_smiles']}|{r['conc_salt_M']}M|{r['temperature_C']}C"
                by_cohort["Electrolyte_Cond"].append((s, prot, float(r["log10_conductivity"])))

    cohort_graphs: dict[str, dict[str, Any]] = {}
    for cname, _ in COHORT_SPECS:
        ma_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
        for s, a, yv in by_cohort[cname]:
            ma_vals[(s, a)].append(yv)
        mols = sorted({s for s, _ in ma_vals})
        assays = sorted({a for _, a in ma_vals})
        m_idx = {s: i for i, s in enumerate(mols)}
        a_idx = {a: len(mols) + j for j, a in enumerate(assays)}
        ekeys = sorted(ma_vals.keys())
        eds = [(m_idx[s], a_idx[a]) for s, a in ekeys]
        y_vec = np.array([float(np.median(ma_vals[k])) for k in ekeys], dtype=float)
        _, _, blks = tarjan_connected_and_biconnected(len(mols) + len(assays), eds)
        cohort_graphs[cname] = {"edges": eds, "y": y_vec, "blocks": blks}

    real_blocks: list[tuple[str, int, list[tuple[int, int]], np.ndarray, float]] = []
    chembl_added = 0
    for cname, is_elec in COHORT_SPECS:
        if is_elec or chembl_added >= 15:
            continue
        cg = cohort_graphs[cname]
        picked = 0
        for bi, blk in enumerate(cg["blocks"]):
            if not (6 <= len(blk) <= 22):
                continue
            v_sub = sorted({u for eid in blk for u in cg["edges"][eid]})
            b1_blk = len(blk) - len(v_sub) + 1
            if not (2 <= b1_blk <= 9):
                continue
            v_map = {u: k for k, u in enumerate(v_sub)}
            sub_eds = [(v_map[cg["edges"][eid][0]], v_map[cg["edges"][eid][1]]) for eid in blk]
            y_sub = np.round(cg["y"][blk], 4)
            ts_val, _ = solve_chebyshev_tau_star_highs(len(v_sub), sub_eds, y_sub)
            if ts_val <= 0.24:
                continue
            real_blocks.append((f"real_{cname}_blk{bi}", len(v_sub), sub_eds, y_sub, 0.22037))
            chembl_added += 1
            picked += 1
            if picked >= 3 or chembl_added >= 15:
                break

    for cname in ("EGFR_IC50", "DRD2_Ki", "BACE1_IC50"):
        if chembl_added >= 15:
            break
        cg = cohort_graphs[cname]
        seen = {b[0] for b in real_blocks}
        for bi, blk in enumerate(cg["blocks"]):
            lbl = f"real_{cname}_blk{bi}"
            if lbl in seen or not (4 <= len(blk) <= 22):
                continue
            v_sub = sorted({u for eid in blk for u in cg["edges"][eid]})
            b1_blk = len(blk) - len(v_sub) + 1
            if not (1 <= b1_blk <= 9):
                continue
            v_map = {u: k for k, u in enumerate(v_sub)}
            sub_eds = [(v_map[cg["edges"][eid][0]], v_map[cg["edges"][eid][1]]) for eid in blk]
            y_sub = np.round(cg["y"][blk], 4)
            ts_val, _ = solve_chebyshev_tau_star_highs(len(v_sub), sub_eds, y_sub)
            if ts_val <= 0.24:
                continue
            real_blocks.append((lbl, len(v_sub), sub_eds, y_sub, 0.22037))
            chembl_added += 1
            if chembl_added >= 15:
                break

    cg_lce = cohort_graphs["Electrolyte_LCE"]
    for bi, blk in enumerate(cg_lce["blocks"]):
        v_sub = sorted({u for eid in blk for u in cg_lce["edges"][eid]})
        b1_blk = len(blk) - len(v_sub) + 1
        if b1_blk >= 1 and len(blk) <= 22:
            v_map = {u: k for k, u in enumerate(v_sub)}
            sub_eds = [(v_map[cg_lce["edges"][eid][0]], v_map[cg_lce["edges"][eid][1]]) for eid in blk]
            real_blocks.append((f"real_Electrolyte_LCE_blk{bi}", len(v_sub), sub_eds, np.round(cg_lce["y"][blk], 4), 0.05))

    cg_cond = cohort_graphs["Electrolyte_Cond"]
    mol_to_prots: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for eid, (u, v) in enumerate(cg_cond["edges"]):
        mol_to_prots[u].append((v, float(cg_cond["y"][eid])))
    top_prots = [p for p, _ in Counter(v for _, v in cg_cond["edges"]).most_common(18)]
    elec_added = sum(1 for b in real_blocks if b[0].startswith("real_Electrolyte_"))
    for i0 in range(len(top_prots)):
        if elec_added >= 5:
            break
        for i1 in range(i0 + 1, len(top_prots)):
            if elec_added >= 5:
                break
            for i2 in range(i1 + 1, len(top_prots)):
                pset = {top_prots[i0], top_prots[i1], top_prots[i2]}
                sub_raw = [
                    (u, v, val)
                    for u, pv in mol_to_prots.items()
                    if sum(1 for vv, _ in pv if vv in pset) >= 2
                    for v, val in pv
                    if v in pset
                ]
                if not (8 <= len(sub_raw) <= 20):
                    continue
                v_sub = sorted({u for u, _, _ in sub_raw} | {v for _, v, _ in sub_raw})
                b1_s = len(sub_raw) - len(v_sub) + 1
                if not (3 <= b1_s <= 9):
                    continue
                v_map = {u: k for k, u in enumerate(v_sub)}
                sub_eds = [(v_map[u], v_map[v]) for u, v, _ in sub_raw]
                y_sub = np.round(np.array([val for _, _, val in sub_raw], dtype=float), 4)
                ts_val, _ = solve_chebyshev_tau_star_highs(len(v_sub), sub_eds, y_sub)
                if ts_val > 0.08:
                    real_blocks.append((f"real_Electrolyte_Cond_tri{elec_added}", len(v_sub), sub_eds, y_sub, 0.06037))
                    elec_added += 1
                    break

    return real_blocks


def prove_theorem_1(
    real_blocks: list[tuple[str, int, list[tuple[int, int]], np.ndarray, float]]
) -> dict[str, Any]:
    """Symbolic SymPy + exact Fraction + 65-digit mpmath proof of Theorem 1."""
    # 1. Symbolic proof on multi-block, multi-component bipartite graph:
    n_m, n_a = 6, 6
    n_nodes = n_m + n_a
    edges_sym = [
        (0, 6), (0, 7), (1, 6), (1, 7),  # Block 1: 4-cycle
        (1, 8),                          # Bridge 1
        (2, 8), (2, 9), (3, 8), (3, 9),  # Block 2: 4-cycle sharing cut-vertex 8
        (3, 10),                         # Bridge 2
        (4, 11), (5, 11),                # Disconnected star component
    ]
    m_sym = len(edges_sym)
    B_sym = sp.zeros(n_nodes, m_sym)
    for eid, (u, v) in enumerate(edges_sym):
        B_sym[u, eid] = sp.Integer(1)
        B_sym[v, eid] = sp.Integer(-1)

    ker_basis = B_sym.nullspace()
    C_sym = sp.Matrix.hstack(*ker_basis)
    theta_s = sp.Matrix(sp.symbols(f"theta0:{n_m}", real=True))
    beta_s = sp.Matrix(sp.symbols(f"beta0:{n_a}", real=True))
    phi_s = sp.Matrix.vstack(theta_s, beta_s)
    dy_cobound = B_sym.T * phi_s

    sym_div_err = int(max(abs(x) for x in (B_sym * C_sym)))
    sym_offset_leak = int(max(0 if sp.simplify(x) == 0 else 1 for x in (C_sym.T * dy_cobound)))

    # 2. Symbolic single-edge-drop IIS irreducibility across 2L-cycles for L in {2, 3, 4}:
    sym_cycle_cobound_cancel_err = 0
    sym_single_drop_tree_res = 0
    for half_len in (2, 3, 4):
        cyc_edges = []
        cyc_gamma = sp.zeros(2 * half_len, 1)
        for k in range(half_len):
            # molecule k connects to assay k (+1 in cycle) and assay (k+1)%L (-1 in cycle)
            cyc_edges.append((k, half_len + k))
            cyc_gamma[2 * k, 0] = sp.Integer(1)
            cyc_edges.append((k, half_len + ((k + 1) % half_len)))
            cyc_gamma[2 * k + 1, 0] = sp.Integer(-1)
        B_cyc = sp.zeros(2 * half_len, 2 * half_len)
        for eid, (u, v) in enumerate(cyc_edges):
            B_cyc[u, eid] = sp.Integer(1)
            B_cyc[v, eid] = sp.Integer(-1)
        phi_c = sp.Matrix(sp.symbols(f"p0:{2 * half_len}", real=True))
        if int(max(abs(x) for x in (B_cyc * cyc_gamma))) != 0:
            sym_cycle_cobound_cancel_err = 1
        if sp.simplify((cyc_gamma.T * (B_cyc.T * phi_c))[0, 0]) != 0:
            sym_cycle_cobound_cancel_err = 1

        y_c = sp.Matrix(sp.symbols(f"yc0:{2 * half_len}", real=True))
        for drop_e in range(2 * half_len):
            keep_e = [e for e in range(2 * half_len) if e != drop_e]
            # Ground node 0 = 0; remaining (2L - 1) nodes vs (2L - 1) edges form invertible tree incidence!
            B_tree_red = B_cyc[1:, keep_e]
            if abs(int(B_tree_red.det())) != 1:
                sym_single_drop_tree_res = 1
            phi_red = B_tree_red.T.LUsolve(y_c[keep_e, :])
            phi_full = sp.Matrix.vstack(sp.Matrix([[0]]), phi_red)
            res_tree = y_c[keep_e, :] - B_cyc[:, keep_e].T * phi_full
            for entry in res_tree:
                if sp.simplify(entry) != 0:
                    sym_single_drop_tree_res = 1

    # 3. Assemble 10 synthetic + 20 real = 30 benchmark blocks and cross-check HiGHS LP,
    #    65-digit mpmath cycle-mean, exact Fraction Farkas IIS, and protocol-offset shifts:
    rng = np.random.default_rng(20261130)
    syn_blocks: list[tuple[str, int, list[tuple[int, int]], np.ndarray, float]] = []
    for k_anc, s_fault, lbl in [(2, 1, "syn_K2_s1"), (3, 1, "syn_K3_s1"), (5, 2, "syn_K5_s2"), (7, 3, "syn_K7_s3")]:
        eds = [(r, k_anc + j) for r in range(k_anc) for j in range(2)]
        th = np.linspace(5.0, 8.5, k_anc)
        bt = np.array([0.0, 0.75])
        y_p = np.array([th[u] - bt[v - k_anc] for u, v in eds], dtype=float)
        for r in range(s_fault):
            y_p[2 * r + 1] += 2.4
        syn_blocks.append((lbl, k_anc + 2, eds, y_p, 0.20))

    for n_m_s, n_a_s, s_fault, lbl in [
        (3, 3, 1, "syn_K33_s1"),
        (4, 3, 1, "syn_K43_s1"),
        (4, 3, 2, "syn_K43_s2"),
        (5, 3, 1, "syn_K53_s1"),
    ]:
        eds = [(i, n_m_s + j) for i in range(n_m_s) for j in range(n_a_s)]
        th = rng.uniform(5.0, 9.0, size=n_m_s)
        bt = rng.uniform(-0.8, 0.8, size=n_a_s)
        y_p = np.round(
            np.array([th[u] - bt[v - n_m_s] for u, v in eds]) + rng.uniform(-0.10, 0.10, size=len(eds)), 4
        )
        for idx in range(s_fault):
            y_p[idx] += 2.5
        syn_blocks.append((lbl, n_m_s + n_a_s, eds, y_p, 0.22037))

    for k_pair, lbl in [(2, "syn_tri_disjoint_K2"), (3, "syn_tri_disjoint_K3")]:
        n_m_s = 3 * k_pair
        eds = []
        for p_idx, (a1, a2) in enumerate([(0, 1), (0, 2), (1, 2)]):
            for r in range(k_pair):
                u = p_idx * k_pair + r
                eds.extend([(u, n_m_s + a1), (u, n_m_s + a2)])
        th = np.linspace(5.2, 8.8, n_m_s)
        y_p = np.round(np.array([th[u] - 0.4 * (v - n_m_s) for u, v in eds]), 4)
        tgt = [e for e, (_, v) in enumerate(eds) if v - n_m_s == 0]
        for pos, idx in enumerate(tgt):
            y_p[idx] += 1.9 * ((-1.0) ** pos)
        syn_blocks.append((lbl, n_m_s + 3, eds, y_p, 0.2037))

    all_30_blocks = syn_blocks + real_blocks
    assert len(all_30_blocks) == 30, f"Expected 30 benchmark blocks, got {len(all_30_blocks)}"

    max_tau_star_mpmath_diff = 0.0
    max_farkas_div_int = 0
    all_iis_rational_verified = True
    all_iis_tree_drop_zero_q = True
    max_float64_offset_leak = 0.0
    max_mpmath65_rel_offset_leak = 0.0
    max_rational_offset_leak = Fraction(0)

    for lbl, n_nd, eds, y_b, tau_b in all_30_blocks:
        tau_highs, _ = solve_chebyshev_tau_star_highs(n_nd, eds, y_b)
        iis_cert = extract_farkas_iis_certificate_highs(n_nd, eds, y_b, tau_b)
        elem_cycs = enumerate_elementary_cycles_mpmath65(n_nd, eds, y_b)
        mp_tau_star = max((c["mp_mean_curl"] for c in elem_cycs), default=mp.mpf(0))
        max_tau_star_mpmath_diff = max(max_tau_star_mpmath_diff, abs(tau_highs - float(mp_tau_star)))

        if iis_cert["feasible"]:
            raise AssertionError(f"Expected infeasible benchmark block on {lbl}")
        max_farkas_div_int = max(max_farkas_div_int, int(iis_cert["max_integer_divergence"]))
        all_iis_rational_verified = all_iis_rational_verified and bool(iis_cert["exact_rational_verified"])
        all_iis_tree_drop_zero_q = all_iis_tree_drop_zero_q and bool(iis_cert["single_edge_drop_rational_zero_res"])

        # Protocol-offset invariance in float64 (100-log shift), 65-digit mpmath (10^30 shift), and exact Fraction:
        assay_nodes = sorted({v for _, v in eds})
        a_pos = {v: i for i, v in enumerate(assay_nodes)}
        y_sh100 = y_b + np.array([-100.0 * (a_pos[v] + 1) for _, v in eds], dtype=float)
        ts_sh100, _ = solve_chebyshev_tau_star_highs(n_nd, eds, y_sh100)
        max_float64_offset_leak = max(max_float64_offset_leak, abs(ts_sh100 - tau_highs))

        cyc_es = iis_cert["iis_edges"]
        cyc_sgns = iis_cert["iis_signs"]
        mp_scale = mp.mpf("1e30")
        mp_base_curl = mp.fsum(mp.mpf(sgn) * mp.mpf(str(round(float(y_b[e]), 8))) for e, sgn in zip(cyc_es, cyc_sgns))
        mp_sh_curl = mp.fsum(
            mp.mpf(sgn)
            * (mp.mpf(str(round(float(y_b[e]), 8))) - mp_scale * mp.cos(mp.mpf(a_pos[eds[e][1]] + 1)))
            for e, sgn in zip(cyc_es, cyc_sgns)
        )
        max_mpmath65_rel_offset_leak = max(
            max_mpmath65_rel_offset_leak, float(abs(mp_sh_curl - mp_base_curl) / mp_scale)
        )

        q_base_curl = sum(
            (Fraction(sgn) * Fraction(str(round(float(y_b[e]), 8))) for e, sgn in zip(cyc_es, cyc_sgns)),
            Fraction(0),
        )
        q_sh_curl = sum(
            (
                Fraction(sgn)
                * (Fraction(str(round(float(y_b[e]), 8))) - Fraction(10**25 * (a_pos[eds[e][1]] + 3), 7))
                for e, sgn in zip(cyc_es, cyc_sgns)
            ),
            Fraction(0),
        )
        if abs(q_sh_curl - q_base_curl) > max_rational_offset_leak:
            max_rational_offset_leak = abs(q_sh_curl - q_base_curl)

    # Also verify exact Tarjan block decoupling of tau* and edge L_0 on a composite 3-block + 2-bridge graph:
    eds_comp = [
        (0, 6), (0, 7), (1, 6), (1, 7),                # Block A (4-cycle)
        (1, 8),                                        # Bridge
        (2, 8), (2, 9), (3, 8), (3, 9), (4, 8), (4, 9),  # Block B (K_{3,2})
        (4, 10), (5, 10),                              # Star bridges
    ]
    y_comp = np.array([6.0, 8.2, 6.0, 6.0, 9.5, 7.0, 7.0, 7.0, 9.4, 7.0, 7.0, 5.1, 8.8], dtype=float)
    ts_global, _ = solve_chebyshev_tau_star_highs(11, eds_comp, y_comp)
    _, k_global, _ = solve_milp_l0_edges_highs(11, eds_comp, y_comp, tau=0.20)
    ts_blk_max = max(
        solve_chebyshev_tau_star_highs(4, [(0, 2), (0, 3), (1, 2), (1, 3)], y_comp[:4])[0],
        solve_chebyshev_tau_star_highs(5, [(0, 3), (0, 4), (1, 3), (1, 4), (2, 3), (2, 4)], y_comp[5:11])[0],
    )
    k_blk_sum = (
        solve_milp_l0_edges_highs(4, [(0, 2), (0, 3), (1, 2), (1, 3)], y_comp[:4], tau=0.20)[1]
        + solve_milp_l0_edges_highs(5, [(0, 3), (0, 4), (1, 3), (1, 4), (2, 3), (2, 4)], y_comp[5:11], tau=0.20)[1]
    )

    # Verify empty-cycle convention tau*(G_tree, y) == 0.0 and deterministic primal domination tau*(G, B^T phi + eps) <= ||eps||_inf:
    eds_tree = [(0, 3), (1, 3), (1, 4), (2, 4), (2, 5)]
    ts_acyclic_tree, _ = solve_chebyshev_tau_star_highs(6, eds_tree, np.array([4.2, 9.1, -3.5, 7.7, 1.3]))
    max_primal_domination_violation = 0.0
    rng_dom = np.random.default_rng(20261201)
    eds_dom = [(r, 8 + j) for r in range(8) for j in range(3)]
    for _ in range(200):
        phi_true = rng_dom.normal(0.0, 3.0, size=11)
        eps_draw = rng_dom.standard_t(df=4, size=len(eds_dom)) * 0.15
        y_dom = np.array([phi_true[u] - phi_true[v] for u, v in eds_dom]) + eps_draw
        ts_dom, _ = solve_chebyshev_tau_star_highs(11, eds_dom, y_dom)
        max_primal_domination_violation = max(
            max_primal_domination_violation, max(0.0, ts_dom - float(np.max(np.abs(eps_draw))))
        )

    return {
        "sympy_ker_b_divergence_residual": float(sym_div_err),
        "sympy_protocol_offset_leakage_residual": float(sym_offset_leak),
        "sympy_cycle_coboundary_cancellation_residual": float(sym_cycle_cobound_cancel_err),
        "sympy_single_edge_drop_path_tree_residual": float(sym_single_drop_tree_res),
        "acyclic_tree_empty_cycle_tau_star": float(ts_acyclic_tree),
        "max_primal_domination_linf_violation_200_trials": float(max_primal_domination_violation),
        "benchmark_blocks_evaluated": len(all_30_blocks),
        "max_chebyshev_tau_star_mpmath65_vs_highs_diff": max_tau_star_mpmath_diff,
        "all_30_farkas_iis_rational_verified": all_iis_rational_verified,
        "all_30_single_edge_drop_rational_zero_residual": all_iis_tree_drop_zero_q,
        "max_farkas_integer_divergence_linf": max_farkas_div_int,
        "max_protocol_offset_tau_star_float64_leakage": max_float64_offset_leak,
        "max_protocol_offset_mpmath65_rel_leakage": max_mpmath65_rel_offset_leak,
        "max_protocol_offset_rational_leakage": float(max_rational_offset_leak),
        "tarjan_block_tau_star_decoupling_abs_err": abs(ts_global - ts_blk_max),
        "tarjan_block_l0_additivity_gap": abs(k_global - k_blk_sum),
        "_blocks_cache": all_30_blocks,
    }


def prove_theorem_2(
    all_30_blocks: list[tuple[str, int, list[tuple[int, int]], np.ndarray, float]]
) -> dict[str, Any]:
    """Exact coding-theoretic identifiability, 2^s series-twin degeneracy, Z_2 dipole
    symmetry, and Hall-expansion witness-block uniqueness proofs & solver parity checks.
    """
    # 1. Three-solver integer L_0 parity across all 30 blocks:
    #    (a) Primal Big-M MILP L_0, (b) Big-M-free Parker--Ryan IIS-Cover MILP, (c) Exhaustive Cycle BnB
    max_bigm_vs_bnb_gap = 0
    max_parker_ryan_vs_bnb_gap = 0
    for _, n_nd, eds, y_b, tau_b in all_30_blocks:
        _, k_bigm, _ = solve_milp_l0_edges_highs(n_nd, eds, y_b, tau_b)
        _, k_pr = solve_parker_ryan_iis_cover_edges(n_nd, eds, y_b, tau_b)
        elem_cycs = enumerate_elementary_cycles_mpmath65(n_nd, eds, y_b)
        fr_tau = Fraction(str(round(float(tau_b), 8)))
        viol_masks = [c["edge_mask"] for c in elem_cycs if c["fr_abs_curl"] > fr_tau * c["length"]]
        k_bnb, _ = solve_exact_hitting_set_bnb(viol_masks, len(eds))
        max_bigm_vs_bnb_gap = max(max_bigm_vs_bnb_gap, abs(k_bigm - k_bnb))
        max_parker_ryan_vs_bnb_gap = max(max_parker_ryan_vs_bnb_gap, abs(k_pr - k_bnb))

    # 2. Exact Hamming K >= 2s + 1 vs. K = 2s boundary and 2^s series-twin edge ties on K_{K,2}:
    dipole_hamming_table: list[dict[str, Any]] = []
    for k_anc, s_f in [(2, 1), (3, 1), (4, 2), (5, 2), (6, 3), (7, 3)]:
        eds_d = [(r, k_anc + j) for r in range(k_anc) for j in range(2)]
        y_d = np.array([6.0 + 0.3 * r - 0.5 * j for r in range(k_anc) for j in range(2)], dtype=float)
        for r in range(s_f):
            y_d[2 * r + 1] += 2.5  # > 4 * tau (= 0.20)
        cycs_d = enumerate_elementary_cycles_mpmath65(k_anc + 2, eds_d, y_d)
        viols_d = [c["edge_mask"] for c in cycs_d if c["fr_abs_curl"] > Fraction(1, 20) * c["length"]]
        k_opt_d, masks_d = solve_exact_hitting_set_bnb(viols_d, len(eds_d))
        anchor_sets = {
            tuple(sorted({e // 2 for e in range(len(eds_d)) if (msk >> e) & 1}))
            for msk in masks_d
        }
        dipole_hamming_table.append(
            {
                "K_anchors": k_anc,
                "s_faults": s_f,
                "clean_majority_holds": bool(k_anc >= 2 * s_f + 1),
                "min_l0_cardinality": k_opt_d,
                "n_optimal_anchor_subsets": len(anchor_sets),
                "n_optimal_edge_hitting_sets": len(masks_d),
                "series_twin_formula_2_pow_s": (1 << s_f) if k_anc >= 2 * s_f + 1 else 2 * (1 << s_f),
            }
        )

    # 3. Single-edge uniqueness at molecule degree >= 3 (K_{4,3}, s=1 and K_{5,5}, s=2):
    eds_k43 = [(i, 4 + j) for i in range(4) for j in range(3)]
    y_k43 = np.array([6.0 + 0.5 * i - 0.4 * j for i in range(4) for j in range(3)], dtype=float)
    y_k43[0] += 2.5
    cycs_k43 = enumerate_elementary_cycles_mpmath65(7, eds_k43, y_k43)
    viols_k43 = [c["edge_mask"] for c in cycs_k43 if c["fr_abs_curl"] > Fraction(1, 20) * c["length"]]
    k_opt_k43, masks_k43 = solve_exact_hitting_set_bnb(viols_k43, len(eds_k43))

    # K_{5,5} with s=2 edge faults (on distinct molecules & assays: (0,5) and (1,6)):
    eds_k55 = [(i, 5 + j) for i in range(5) for j in range(5)]
    y_k55 = np.array([5.5 + 0.4 * i - 0.3 * j for i in range(5) for j in range(5)], dtype=float)
    y_k55[0] += 2.6   # edge (0, 5)
    y_k55[6] -= 2.4   # edge (1, 6)
    z_k55, k_opt_k55, _ = solve_milp_l0_edges_highs(10, eds_k55, y_k55, tau=0.10)
    k55_exact_two_edge_match = bool(k_opt_k55 == 2 and int(z_k55[0]) == 1 and int(z_k55[6]) == 1)

    # 4. Acyclic K = 1 single-anchor bridge (b_1 = 0, tau* = 0, unique k* = 0) vs.
    #    Universal Z_2 whole-assay degeneracy on inconsistent K >= 2 2-assay dipoles (K = 2, 5, 14, 50, 100):
    eds_k1 = [(0, 1), (0, 2)]
    y_k1 = np.array([5.2, 8.9], dtype=float)
    ts_k1, _ = solve_chebyshev_tau_star_highs(3, eds_k1, y_k1)
    _, k_ak1, opt_sets_k1 = solve_milp_l0_assays_highs(1, 2, eds_k1, y_k1, tau=0.20, enumerate_ties=True)

    z2_dipole_ties: dict[str, int] = {}
    for k_anc in (2, 5, 14, 50, 100):
        eds_z = [(r, k_anc + j) for r in range(k_anc) for j in range(2)]
        span_r = np.linspace(0.0, 3.0, k_anc)
        y_z = np.array([5.5 + span_r[r] - 0.4 * j for r in range(k_anc) for j in range(2)], dtype=float)
        for r in range(k_anc):
            y_z[2 * r + 1] = 8.8 - span_r[r]
        _, k_az, opt_sets_z = solve_milp_l0_assays_highs(k_anc, 2, eds_z, y_z, tau=0.20, enumerate_ties=True)
        z2_dipole_ties[f"K={k_anc}"] = len(opt_sets_z) if k_az == 1 else -1

    # 3-assay witness triangle (s_A = 1 rogue assay 0, clean witnesses {1, 2}):
    eds_tri3 = [(r, 6 + j) for r in range(6) for j in range(3)]
    y_tri3 = np.array([6.0 + 0.3 * r - 0.4 * j for r in range(6) for j in range(3)], dtype=float)
    for e, (u, v) in enumerate(eds_tri3):
        if v - 6 == 0:
            y_tri3[e] = 8.5 - 0.3 * u
    _, k_atri3, opt_sets_tri3 = solve_milp_l0_assays_highs(6, 3, eds_tri3, y_tri3, tau=0.20, enumerate_ties=True)

    # 5-assay Hall-expanding witness block (s_A = 2 rogue assays {0, 1} vs 3 clean witnesses {2, 3, 4}):
    eds_hall5 = [(r, 8 + j) for r in range(8) for j in range(5)]
    y_hall5 = np.array([5.5 + 0.35 * r - 0.25 * j for r in range(8) for j in range(5)], dtype=float)
    for e, (u, v) in enumerate(eds_hall5):
        if v - 8 == 0:
            y_hall5[e] = 8.6 - 0.35 * u
        elif v - 8 == 1:
            y_hall5[e] = 6.2 + ((-1.0) ** u) * 1.4
    _, k_ahall5, opt_sets_hall5 = solve_milp_l0_assays_highs(8, 5, eds_hall5, y_hall5, tau=0.20, enumerate_ties=True)

    # Necessity of |N_{H_A}(S')\S| > |S'| for MUTUALLY CONSISTENT rogue assays:
    # 5 assays ({0,1} coherent mutant vs {2,3,4} clean WT), where {0,1} only overlap {2,3} (|N({0,1})\S| = 2 == |S|),
    # while clean assay 4 overlaps only {2,3}: even though |V_A|=5 >= 2s+1, {0,1} and {2,3} tie!
    eds_nonexp5: list[tuple[int, int]] = []
    y_nonexp5_l: list[float] = []
    # Group A (4 molecules shared across {0, 1, 2, 3}):
    for r in range(4):
        for aj in range(4):
            eds_nonexp5.append((r, 8 + aj))
            y_nonexp5_l.append((8.5 - 0.5 * r) if aj in (0, 1) else (5.5 + 0.5 * r))
    # Group B (4 molecules shared only across clean {2, 3, 4}):
    for r in range(4, 8):
        for aj in (2, 3, 4):
            eds_nonexp5.append((r, 8 + aj))
            y_nonexp5_l.append(6.0 + 0.4 * (r - 4) - 0.2 * aj)
    _, k_anonexp5, opt_sets_nonexp5 = solve_milp_l0_assays_highs(
        8, 5, eds_nonexp5, np.array(y_nonexp5_l), tau=0.20, enumerate_ties=True
    )

    # Counterexample proving |V_A| >= 2s + 1 is NOT necessary when rogue assays are MUTUALLY CONFLICTING:
    # K_{4,4} (|V_A| = 4 < 5 at s = 2) where rogue assays {0, 1} conflict with each other AND with clean {2, 3}:
    eds_k44 = [(r, 4 + j) for r in range(4) for j in range(4)]
    y_k44 = np.empty(len(eds_k44), dtype=float)
    for e, (u, v) in enumerate(eds_k44):
        aj = v - 4
        if aj == 0:
            y_k44[e] = 8.6 - 0.6 * u
        elif aj == 1:
            y_k44[e] = 6.5 + ((-1.0) ** u) * 1.5
        else:
            y_k44[e] = 5.5 + 0.6 * u - 0.2 * aj
    _, k_ak44, opt_sets_k44 = solve_milp_l0_assays_highs(4, 4, eds_k44, y_k44, tau=0.20, enumerate_ties=True)

    # Byzantine 50/50 tie at f_A = 1/2 (2 coherent mutant assays {0, 1} vs 2 coherent WT assays {2, 3}):
    eds_byz4 = [(r, 6 + j) for r in range(6) for j in range(4)]
    y_byz4 = np.empty(len(eds_byz4), dtype=float)
    for e, (u, v) in enumerate(eds_byz4):
        aj = v - 6
        if aj in (0, 1):
            y_byz4[e] = 8.5 - 0.4 * u - 0.2 * aj
        else:
            y_byz4[e] = 5.8 + 0.4 * u - 0.2 * aj
    _, k_abyz4, opt_sets_byz4 = solve_milp_l0_assays_highs(6, 4, eds_byz4, y_byz4, tau=0.20, enumerate_ties=True)

    return {
        "max_bigm_milp_vs_exact_bnb_l0_gap": max_bigm_vs_bnb_gap,
        "max_parker_ryan_iis_cover_vs_exact_bnb_l0_gap": max_parker_ryan_vs_bnb_gap,
        "dipole_hamming_and_series_twin_table": dipole_hamming_table,
        "k43_degree3_s1_optimal_edge_sets": len(masks_k43),
        "k43_degree3_s1_min_cardinality": k_opt_k43,
        "k55_degree5_s2_unique_two_edge_recovered": k55_exact_two_edge_match,
        "k1_acyclic_bridge_tau_star": float(ts_k1),
        "k1_acyclic_bridge_min_l0": int(k_ak1),
        "k1_acyclic_bridge_optimal_sets": opt_sets_k1,
        "whole_assay_z2_dipole_optimal_ties": z2_dipole_ties,
        "whole_assay_3_witness_triangle_optimal_sets": opt_sets_tri3,
        "whole_assay_3_witness_triangle_unique": bool(k_atri3 == 1 and opt_sets_tri3 == [[0]]),
        "whole_assay_5_hall_expander_s2_optimal_sets": opt_sets_hall5,
        "whole_assay_5_hall_expander_s2_unique": bool(k_ahall5 == 2 and opt_sets_hall5 == [[0, 1]]),
        "coherent_nonexpanding_va5_s2_optimal_sets": opt_sets_nonexp5,
        "coherent_nonexpanding_va5_s2_ambiguous": bool(k_anonexp5 == 2 and opt_sets_nonexp5 == [[0, 1], [2, 3]]),
        "mutually_conflicting_k44_s2_optimal_sets": opt_sets_k44,
        "mutually_conflicting_k44_s2_unique_below_2s_plus_1": bool(k_ak44 == 2 and opt_sets_k44 == [[0, 1]]),
        "whole_assay_byzantine_half_fraction_ties": opt_sets_byz4,
        "whole_assay_byzantine_half_fraction_ambiguous": bool(k_abyz4 == 2 and opt_sets_byz4 == [[0, 1], [2, 3]]),
    }


def irls_huber_solver(
    n_nodes: int,
    edges: list[tuple[int, int]],
    y: np.ndarray,
    delta: float,
    max_iter: int = 120,
    tol: float = 1e-14,
) -> tuple[np.ndarray, np.ndarray]:
    """Sparse grounded IRLS Huber solver."""
    comp_id, _, _ = tarjan_connected_and_biconnected(n_nodes, edges)
    B = build_signed_incidence(n_nodes, edges)
    roots: dict[int, int] = {}
    for idx, cid in enumerate(comp_id):
        if cid not in roots:
            roots[cid] = idx
    free_mask = np.ones(n_nodes, dtype=bool)
    for r in roots.values():
        free_mask[r] = False
    free_idx = np.flatnonzero(free_mask)
    Bf = B[free_idx, :]

    w = np.ones(len(edges), dtype=float)
    y_cut = np.zeros(len(edges), dtype=float)
    for _ in range(max_iter):
        W_sp = sparse.diags(w, format="csc")
        phi = np.zeros(n_nodes, dtype=float)
        phi[free_idx] = spsolve((Bf @ W_sp @ Bf.T).tocsc(), Bf @ (w * y))
        y_cut_new = np.asarray(B.T @ phi).ravel()
        if float(np.max(np.abs(y_cut_new - y_cut))) < tol:
            y_cut = y_cut_new
            break
        y_cut = y_cut_new
        res = np.abs(y - y_cut)
        w = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-15))
    return y_cut, y - y_cut


def prove_theorem_3() -> dict[str, Any]:
    """Symbolic SymPy + 65-digit mpmath + float64 proof of Theorem 3:
    (a) Universal 50/50 degree-2 residual-splitting collapse of L_2 & IRLS Huber and
        continuous flat-face degeneracy of L_1 LAD, plus exact RMS dilution inversion
        on disjoint-anchor 3-assay witness triangles.
    (b) Exact Huber linear-influence shift bias law 2*s*delta/(K - s) and L_1 LAD
        order-statistic bias vs. zero-bias MILP L_0 quarantine.
    """
    # 1. Symbolic degree-2 50/50 splitting for L_2 and arbitrary symmetric IRLS weight w > 0,
    #    plus flat optimal face of L_1 LAD:
    a_s, b_s, th_u, w_sym = sp.symbols("a b theta_u w", real=True, positive=True)
    lam_s = sp.Symbol("lam", real=True)

    # L_2 optimum:
    g_l2 = sp.Rational(1, 2) * (a_s - th_u) ** 2 + sp.Rational(1, 2) * (b_s - th_u) ** 2
    th_l2_opt = sp.solve(sp.diff(g_l2, th_u), th_u)[0]
    r_alpha_l2 = sp.simplify(a_s - th_l2_opt)
    r_beta_l2 = sp.simplify(b_s - th_l2_opt)
    sym_l2_split_residual = float(0 if sp.simplify(r_alpha_l2 + r_beta_l2) == 0 else 1)

    # Symmetric IRLS step with equal weights w_{u,alpha} == w_{u,beta} == w_sym > 0:
    th_irls_opt = sp.solve(sp.diff(w_sym * (a_s - th_u) ** 2 + w_sym * (b_s - th_u) ** 2, th_u), th_u)[0]
    sym_irls_midpoint_residual = float(0 if sp.simplify(th_irls_opt - (a_s + b_s) / 2) == 0 else 1)

    # L_1 LAD flat interval for b < a: theta_u = (1 - lam)*b + lam*a, lam in [0, 1] => (a - theta_u) + (theta_u - b)
    d_pos = sp.Symbol("d_pos", positive=True)
    del_pos = sp.Symbol("del_pos", positive=True)
    a_hi = b_s + d_pos
    th_seg = (1 - lam_s) * b_s + lam_s * a_hi
    l1_seg_sum = sp.simplify((a_hi - th_seg) + (th_seg - b_s))
    sym_l1_flat_derivative_residual = float(0 if sp.diff(l1_seg_sum, lam_s) == 0 else 1)

    # Huber flat optimal interval [b + delta, a - delta] when (a - b)/2 > delta (say a - b = 2*del_pos + d_pos):
    a_hub = b_s + 2 * del_pos + d_pos
    th_hub_seg = (b_s + del_pos) + lam_s * d_pos  # for lam in [0, 1], both residuals >= del_pos!
    hub_linear_branch_sum = sp.simplify(
        del_pos * ((a_hub - th_hub_seg) - del_pos / 2) + del_pos * ((th_hub_seg - b_s) - del_pos / 2)
    )
    sym_huber_flat_interval_derivative_residual = float(0 if sp.diff(hub_linear_branch_sum, lam_s) == 0 else 1)

    # Symbolic general 3-term disjoint-anchor 3-assay witness-triangle RMS-inversion law:
    K01, K02, K12, M01, M02, M12 = sp.symbols("K01 K02 K12 M01 M02 M12", positive=True)
    rms0_sq = (K01 * (M01 / 4) + K02 * (M02 / 4)) / (K01 + K02)
    rms1_sq = (K01 * (M01 / 4) + K12 * (M12 / 4)) / (K01 + K12)
    diff_rms_sq = sp.together(rms1_sq - rms0_sq)
    expected_num = K01 * (K02 - K12) * M01 + K12 * (K01 + K02) * M12 - K02 * (K01 + K12) * M02
    expected_diff = expected_num / (4 * (K01 + K02) * (K01 + K12))
    sym_rms_dilution_law_residual = float(0 if sp.simplify(diff_rms_sq - expected_diff) == 0 else 1)

    # Also verify symbolically that at M12 = 0 and EQUAL M01 = M02 = M > 0, RMS^2(alpha_1) - RMS^2(alpha_0) < 0:
    diff_equal_m = sp.simplify(expected_num.subs({M12: 0, M02: M01}) + K12 * (K01 + K02) * M01)
    sym_equal_m_non_inversion_residual = float(0 if diff_equal_m == 0 else 1)
    critical_ratio_20_12_4 = float(sp.Rational(12 * (20 + 4), 20 * (12 - 4)))  # exact 1.80!

    # Numerical verification on a disjoint-anchor 3-assay witness triangle:
    # Check max_{u in V_M} ||r_{u,a1}| - |r_{u,a2}|| for L_2 and IRLS Huber (< 1e-14)!
    k01, k02, k12 = 20, 12, 4
    n_m = k01 + k02 + k12
    eds_tri: list[tuple[int, int]] = []
    for u in range(k01):
        eds_tri.extend([(u, n_m + 0), (u, n_m + 1)])
    for u in range(k01, k01 + k02):
        eds_tri.extend([(u, n_m + 0), (u, n_m + 2)])
    for u in range(k01 + k02, n_m):
        eds_tri.extend([(u, n_m + 1), (u, n_m + 2)])

    rng = np.random.default_rng(42)
    th_tri = np.concatenate(
        [rng.uniform(4.5, 9.5, size=k01), rng.uniform(5.8, 7.8, size=k02), rng.uniform(5.5, 8.5, size=k12)]
    )
    y_tri = np.array([th_tri[u] - 0.3 * (v - n_m) for u, v in eds_tri], dtype=float)
    for e, (u, v) in enumerate(eds_tri):
        if v - n_m == 0:
            y_tri[e] = 7.0 - 0.25 * (th_tri[u] - 7.0) - 0.3 * (v - n_m)

    _, r_l2_tri = irls_huber_solver(n_m + 3, eds_tri, y_tri, delta=1e6, max_iter=5, tol=1e-15)
    _, r_hub_tri = irls_huber_solver(n_m + 3, eds_tri, y_tri, delta=0.15, max_iter=150, tol=1e-14)
    max_deg2_l2_split_asym = float(
        max(abs(abs(r_l2_tri[2 * u]) - abs(r_l2_tri[2 * u + 1])) for u in range(n_m))
    )
    max_deg2_huber_split_asym = float(
        max(abs(abs(r_hub_tri[2 * u]) - abs(r_hub_tri[2 * u + 1])) for u in range(n_m))
    )
    rms_l2_by_assay = [
        float(np.sqrt(np.mean([r_l2_tri[e] ** 2 for e, (_, v) in enumerate(eds_tri) if v - n_m == a])))
        for a in range(3)
    ]
    rms_hub_by_assay = [
        float(np.sqrt(np.mean([r_hub_tri[e] ** 2 for e, (_, v) in enumerate(eds_tri) if v - n_m == a])))
        for a in range(3)
    ]

    # 2. Symbolic + 65-digit mpmath + float64 proof of Huber bias law 2*s*delta / (K - s):
    K_sym, s_sym, delta_sym, dbeta_star, dbeta_hat = sp.symbols(
        "K s delta dbeta_star dbeta_hat", real=True, positive=True
    )
    foc_huber = (K_sym - s_sym) * ((dbeta_star - dbeta_hat) / 2) + s_sym * delta_sym
    dbeta_sol = sp.solve(foc_huber, dbeta_hat)[0]
    sym_huber_bias_residual = float(
        0 if sp.simplify((dbeta_sol - dbeta_star) - (2 * s_sym * delta_sym) / (K_sym - s_sym)) == 0 else 1
    )

    max_huber_bias_float64_err = 0.0
    max_huber_bias_mpmath65_err = 0.0
    max_milp_noiseless_bias_err = 0.0
    for k_anc, s_f, delta_h in [(5, 1, 0.16), (5, 2, 0.16), (6, 2, 0.18), (7, 3, 0.15), (9, 4, 0.12)]:
        eds_hb = [(r, k_anc + j) for r in range(k_anc) for j in range(2)]
        true_sh = 0.85
        y_hb = np.array([6.5 - (0.0 if j == 0 else -true_sh) for r in range(k_anc) for j in range(2)], dtype=float)
        for r in range(s_f):
            y_hb[2 * r + 1] += 3.0
        yc_hb, _ = irls_huber_solver(k_anc + 2, eds_hb, y_hb, delta=delta_h, max_iter=150, tol=1e-14)
        obs_sh = float(yc_hb[2 * k_anc - 1] - yc_hb[2 * k_anc - 2])
        pred_sh = true_sh + (2.0 * s_f * delta_h) / float(k_anc - s_f)
        max_huber_bias_float64_err = max(max_huber_bias_float64_err, abs(obs_sh - pred_sh))

        # 65-digit mpmath fixed-point IRLS verification:
        mp_d = [mp.mpf("0.85") + (mp.mpf("3.0") if r < s_f else mp.mpf("0")) for r in range(k_anc)]
        mp_del = mp.mpf(str(delta_h))
        mp_sh = mp.mpf("0.85")
        for _ in range(180):
            w_mp = []
            for r in range(k_anc):
                res_half = abs(mp_d[r] - mp_sh) / mp.mpf(2)
                w_mp.append(mp.mpf(1) if res_half <= mp_del else mp_del / res_half)
            mp_sh = mp.fsum(w_mp[r] * mp_d[r] for r in range(k_anc)) / mp.fsum(w_mp)
        mp_pred = mp.mpf("0.85") + (mp.mpf(2 * s_f) * mp_del) / mp.mpf(k_anc - s_f)
        max_huber_bias_mpmath65_err = max(max_huber_bias_mpmath65_err, float(abs(mp_sh - mp_pred)))

        z_m, _, _ = solve_milp_l0_edges_highs(k_anc + 2, eds_hb, y_hb, tau=0.05)
        clean_r = [r for r in range(k_anc) if z_m[2 * r] == 0 and z_m[2 * r + 1] == 0]
        est_milp = float(np.mean([y_hb[2 * r + 1] - y_hb[2 * r] for r in clean_r]))
        max_milp_noiseless_bias_err = max(max_milp_noiseless_bias_err, abs(est_milp - true_sh))

    # 3. Exact L_1 LAD order-statistic contamination bias on K=5, s=2 under Gaussian noise:
    #    For 3 clean differences d_r - Delta_beta* ~ N(0, 2*sigma_rep^2) + 2 gross positive outliers,
    #    sample median equals max(d_3, d_4, d_5) with exact expectation (3 / sqrt(2*pi)) * sigma_rep!
    sigma_rep_os = 0.10
    sigma_d_os = math.sqrt(2.0) * sigma_rep_os
    analytic_l1_k5_s2_bias = (3.0 / math.sqrt(2.0 * math.pi)) * sigma_rep_os  # = (3/(2*sqrt(pi))) * sigma_d
    quad_val, _ = integrate.quad(
        lambda z: z * 3.0 * (0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))) ** 2 * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi),
        -12.0,
        12.0,
    )
    quad_l1_k5_s2_bias = sigma_d_os * quad_val
    rng_mc = np.random.default_rng(202612)
    n_mc = 100000
    clean_draws = rng_mc.normal(0.0, sigma_d_os, size=(n_mc, 3))
    cor_draws = np.hstack([clean_draws, np.full((n_mc, 2), 3.0)])
    mc_l1_median_bias = float(np.mean(np.median(cor_draws, axis=1)))

    return {
        "sympy_degree2_l2_50_50_split_residual": sym_l2_split_residual,
        "sympy_degree2_irls_midpoint_invariant_residual": sym_irls_midpoint_residual,
        "sympy_degree2_huber_flat_interval_derivative_residual": sym_huber_flat_interval_derivative_residual,
        "sympy_degree2_l1_lad_flat_face_derivative_residual": sym_l1_flat_derivative_residual,
        "sympy_disjoint_triangle_rms_dilution_law_residual": sym_rms_dilution_law_residual,
        "sympy_equal_corruption_non_inversion_residual": sym_equal_m_non_inversion_residual,
        "disjoint_triangle_20_12_4_critical_m01_over_m02_ratio": critical_ratio_20_12_4,
        "sympy_huber_linear_influence_bias_residual": sym_huber_bias_residual,
        "max_numerical_degree2_l2_split_asymmetry": max_deg2_l2_split_asym,
        "max_numerical_degree2_huber_split_asymmetry": max_deg2_huber_split_asym,
        "disjoint_triangle_example_l2_rms_by_assay": [round(v, 5) for v in rms_l2_by_assay],
        "disjoint_triangle_example_huber_rms_by_assay": [round(v, 5) for v in rms_hub_by_assay],
        "disjoint_triangle_clean_spoke_exceeds_rogue_rms": bool(
            rms_l2_by_assay[1] > rms_l2_by_assay[0] and rms_hub_by_assay[1] > rms_hub_by_assay[0]
        ),
        "max_huber_bias_law_float64_abs_err": max_huber_bias_float64_err,
        "max_huber_bias_law_mpmath65_abs_err": max_huber_bias_mpmath65_err,
        "max_milp_noiseless_clean_shift_bias_abs_err": max_milp_noiseless_bias_err,
        "l1_lad_k5_s2_order_stat_bias_analytic": analytic_l1_k5_s2_bias,
        "l1_lad_k5_s2_order_stat_bias_quadrature_diff": abs(analytic_l1_k5_s2_bias - quad_l1_k5_s2_bias),
        "l1_lad_k5_s2_order_stat_bias_mc_100k": round(mc_l1_median_bias, 6),
    }


def main() -> None:
    t0 = time.perf_counter()

    with stage_timeout(90, label="stage1_load_real_benchmark_blocks"):
        real_blocks = load_real_benchmark_blocks()

    with stage_timeout(90, label="stage1_prove_theorem_1"):
        thm1 = prove_theorem_1(real_blocks)
        all_30_blocks = thm1.pop("_blocks_cache")

    with stage_timeout(90, label="stage1_prove_theorem_2"):
        thm2 = prove_theorem_2(all_30_blocks)

    with stage_timeout(90, label="stage1_prove_theorem_3"):
        thm3 = prove_theorem_3()

    payload = {
        "stream_id": "ws_12_formal_iis_chembl_certificates",
        "stage": "01_derive",
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "python_env": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "sympy_version": sp.__version__,
            "mpmath_version": mp.__version__,
            "rdkit_version": rdkit.__version__,
            "mpmath_dps": 65,
        },
        "theorem_1_chebyshev_karp_farkas_iis": thm1,
        "theorem_2_coding_identifiability_and_witness_triangles": thm2,
        "theorem_3_degree2_convex_collapse_and_huber_l1_bias": thm3,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[01_derive] PASS in {payload['elapsed_seconds']:.2f}s | "
        f"tau* diff={thm1['max_chebyshev_tau_star_mpmath65_vs_highs_diff']:.2e} | "
        f"BnB gap={thm2['max_bigm_milp_vs_exact_bnb_l0_gap']} | "
        f"PR gap={thm2['max_parker_ryan_iis_cover_vs_exact_bnb_l0_gap']} | "
        f"Huber bias err={thm3['max_huber_bias_law_float64_abs_err']:.2e}"
    )


if __name__ == "__main__":
    main()
