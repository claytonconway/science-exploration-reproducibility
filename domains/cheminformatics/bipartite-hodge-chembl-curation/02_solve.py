#!/usr/bin/env python3
"""Stage 2 (02_solve.py): Expanded 14-Cohort Multi-Family ChEMBL_37 and Battery
Electrolyte Bipartite Hodge Solver, Star-Forest Sparsity Census, Zero-Leakage
Leave-Pair-Out (LPO) Harmonization Benchmark, and Forensic Collision Catalog.

Evaluates 14 real experimental cohorts:
- 6 diverse human single-protein target families x 2 modalities (Ki, IC50) = 12 ChEMBL_37 cohorts:
  * CHEMBL240 (hERG / KCNH2 voltage-gated potassium channel)
  * CHEMBL4822 (BACE1 aspartic protease)
  * CHEMBL203 (EGFR receptor tyrosine kinase)
  * CHEMBL217 (DRD2 Class A GPCR)
  * CHEMBL204 (Thrombin / Coagulation factor II serine protease)
  * CHEMBL4005 (PIK3CA lipid kinase)
- 2 peer-reviewed multi-protocol battery electrolyte compilations:
  * Electrolyte_LCE (Kim et al., PNAS 2023 + Ma et al., Nat. Commun. 2025)
  * Electrolyte_Cond (Kumar et al., Chem. Mater. 2025)
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / "src" / "runtime_guard.py").is_file()), Path(__file__).resolve().parent)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime_guard import bounded_get, enforce_thread_caps, stage_timeout  # noqa: E402

enforce_thread_caps(max_threads=2)

import numpy as np  # noqa: E402
import rdkit  # noqa: E402
import scipy  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdMMPA  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402
from scipy import linalg as dense_la  # noqa: E402
from scipy import sparse, stats  # noqa: E402
from scipy.sparse.linalg import lsqr, spsolve  # noqa: E402

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
ACT_TSV = DATA_DIR / "chembl_37_activities.tsv"
ASSAY_TSV = DATA_DIR / "chembl_37_assays.tsv"
FORENSIC_ASSAYS_JSON = DATA_DIR / "chembl_37_forensic_assays.json"
ELEC_CE_CSV = DATA_DIR / "electrolyte_ce_multi_protocol.csv"
ELEC_COND_CSV = DATA_DIR / "electrolyte_edb1_conductivity.csv"

OUT_SOLVE_JSON = HERE / "02_solve.json"
OUT_CATALOG_CSV = HERE / "forensic_collision_catalog.csv"
OUT_CATALOG_JSON = HERE / "forensic_collision_catalog.json"

_HTTP_HELPER = bounded_get

TARGET_FAMILY_META = {
    "hERG": {"chembl_id": "CHEMBL240", "family": "Ion channel (KCNH2)"},
    "BACE1": {"chembl_id": "CHEMBL4822", "family": "Aspartic protease"},
    "EGFR": {"chembl_id": "CHEMBL203", "family": "Receptor tyrosine kinase"},
    "DRD2": {"chembl_id": "CHEMBL217", "family": "Class A GPCR"},
    "Thrombin": {"chembl_id": "CHEMBL204", "family": "Serine protease (Factor IIa)"},
    "PIK3CA": {"chembl_id": "CHEMBL4005", "family": "Lipid kinase (PI3K-alpha)"},
}

COHORT_SPECS = [
    ("hERG_Ki", True, 1.0, 0.5),
    ("BACE1_Ki", True, 1.0, 0.5),
    ("EGFR_Ki", True, 1.0, 0.5),
    ("DRD2_Ki", False, 1.0, 0.5),
    ("Thrombin_Ki", True, 1.0, 0.5),
    ("PIK3CA_Ki", True, 1.0, 0.5),
    ("hERG_IC50", False, 1.0, 0.5),
    ("BACE1_IC50", False, 1.0, 0.5),
    ("EGFR_IC50", False, 1.0, 0.5),
    ("DRD2_IC50", True, 1.0, 0.5),
    ("Thrombin_IC50", True, 1.0, 0.5),
    ("PIK3CA_IC50", False, 1.0, 0.5),
    ("Electrolyte_LCE", True, 0.5, 0.2),
    ("Electrolyte_Cond", True, 0.5, 0.2),
]

LFC = rdMolStandardize.LargestFragmentChooser()
UNCHARGER = rdMolStandardize.Uncharger()

_STD_CACHE: dict[tuple[str, bool], str] = {}
_BM_CACHE: dict[str, str] = {}
_FRAG_CACHE: dict[str, list[tuple[str, str]]] = {}
_HA_STR_CACHE: dict[str, int] = {}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def standardize_parent_smiles(smi: str, strip_salt: bool = True) -> str:
    """Salt-strip (for ChEMBL small molecules), neutralize formal charges where valid, and canonicalize."""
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


def exact_bemis_murcko_scaffold(smi: str) -> str:
    """Graph 2-core leaf-peeling Bemis--Murcko scaffold (or ethereal chelate spacer class for acyclic solvents)."""
    if smi in _BM_CACHE:
        return _BM_CACHE[smi]
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        _BM_CACHE[smi] = ""
        return ""
    if mol.GetRingInfo().NumRings() == 0:
        eth_o = [
            a.GetIdx()
            for a in mol.GetAtoms()
            if a.GetAtomicNum() == 8
            and a.GetTotalDegree() == 2
            and not a.GetIsAromatic()
            and all(
                nb.GetAtomicNum() == 6 and nb.GetHybridization() == Chem.HybridizationType.SP3
                for nb in a.GetNeighbors()
            )
        ]
        if len(eth_o) == 0:
            res = "ACYCLIC_P0"
        elif len(eth_o) == 1:
            res = "ACYCLIC_PMONO"
        else:
            k_min = min(
                len(Chem.rdmolops.GetShortestPath(mol, eth_o[i], eth_o[j])) - 2
                for i in range(len(eth_o))
                for j in range(i + 1, len(eth_o))
            )
            res = f"ACYCLIC_CHELATE_K{k_min}"
        _BM_CACHE[smi] = res
        return res

    n = mol.GetNumAtoms()
    deg = [a.GetDegree() for a in mol.GetAtoms()]
    alive = [True] * n
    queue = [i for i in range(n) if deg[i] <= 1]
    while queue:
        u = queue.pop()
        if not alive[u]:
            continue
        alive[u] = False
        for nb in mol.GetAtomWithIdx(u).GetNeighbors():
            v = nb.GetIdx()
            if alive[v]:
                deg[v] -= 1
                if deg[v] <= 1:
                    queue.append(v)

    keep = {i for i in range(n) if alive[i]}
    for i in list(keep):
        atom = mol.GetAtomWithIdx(i)
        for bond in atom.GetBonds():
            j = bond.GetOtherAtomIdx(i)
            if j not in keep and bond.GetBondType() == Chem.BondType.DOUBLE and mol.GetAtomWithIdx(j).GetDegree() == 1:
                keep.add(j)

    if not keep:
        _BM_CACHE[smi] = ""
        return ""
    try:
        rw = Chem.RWMol(mol)
        for idx in range(n - 1, -1, -1):
            if idx not in keep:
                atom = rw.GetAtomWithIdx(idx)
                for nb in atom.GetNeighbors():
                    if nb.GetIdx() in keep and nb.GetIsAromatic() and nb.GetAtomicNum() in (7, 15, 16):
                        nb.SetNumExplicitHs(nb.GetNumExplicitHs() + 1)
                rw.RemoveAtom(idx)
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        scaf = Chem.MolToSmiles(out, isomericSmiles=False, canonical=True)
    except Exception:
        scaf = smi
    _BM_CACHE[smi] = scaf
    return scaf


def _count_heavy_atoms_frag(frag_smi: str) -> int:
    if frag_smi in _HA_STR_CACHE:
        return _HA_STR_CACHE[frag_smi]
    m = Chem.MolFromSmiles(frag_smi)
    c = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 1) if m is not None else 0
    _HA_STR_CACHE[frag_smi] = c
    return c


def single_cut_hussain_rea(smi: str) -> list[tuple[str, str]]:
    """Extract single-cut Hussain--Rea (Core[*:1], R[*:1]) pairs with core_HA >= max(3, R_HA), R_HA <= 10."""
    if smi in _FRAG_CACHE:
        return _FRAG_CACHE[smi]
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        _FRAG_CACHE[smi] = []
        return []
    ha = mol.GetNumHeavyAtoms()
    if ha < 3 or ha > 60:
        _FRAG_CACHE[smi] = []
        return []
    out: set[tuple[str, str]] = set()
    try:
        raw_frags = rdMMPA.FragmentMol(mol, maxCuts=1, resultsAsMols=False, maxCutBonds=30)
    except Exception:
        raw_frags = ()
    for _, chains in raw_frags:
        if not chains or "." not in chains:
            continue
        p0, p1 = chains.split(".", 1)
        ha0 = _count_heavy_atoms_frag(p0)
        ha1 = _count_heavy_atoms_frag(p1)
        if ha0 >= 3 and ha0 >= ha1 and ha1 <= 10:
            out.add((p0, p1))
        if ha1 >= 3 and ha1 >= ha0 and ha0 <= 10:
            out.add((p1, p0))

    try:
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
        seen_rk: set[int] = set()
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() > 1 and atom.GetTotalNumHs() > 0:
                rk = ranks[atom.GetIdx()]
                if rk in seen_rk:
                    continue
                seen_rk.add(rk)
                rw = Chem.RWMol(mol)
                aa = rw.GetAtomWithIdx(atom.GetIdx())
                if aa.GetNumExplicitHs() > 0:
                    aa.SetNumExplicitHs(aa.GetNumExplicitHs() - 1)
                d_idx = rw.AddAtom(Chem.Atom(0))
                rw.GetAtomWithIdx(d_idx).SetAtomMapNum(1)
                rw.AddBond(atom.GetIdx(), d_idx, Chem.BondType.SINGLE)
                mc = rw.GetMol()
                Chem.SanitizeMol(mc)
                out.add((Chem.MolToSmiles(mc, isomericSmiles=True, canonical=True), "[H][*:1]"))
    except Exception:
        pass

    res = sorted(out)
    _FRAG_CACHE[smi] = res
    return res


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
                        blocks_edges.append(blk)

    return comp_id, n_comp, blocks_edges


def build_signed_incidence(n_nodes: int, edges: list[tuple[int, int]]) -> sparse.csc_matrix:
    m = len(edges)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for eid, (u, v) in enumerate(edges):
        rows.extend([u, v])
        cols.extend([eid, eid])
        vals.extend([1.0, -1.0])
    return sparse.csc_matrix((vals, (rows, cols)), shape=(n_nodes, m))


def _solve_single_block_cycle_basis(
    n_nodes: int, edges: list[tuple[int, int]], y: np.ndarray, w: np.ndarray | None = None
) -> tuple[np.ndarray, int, float]:
    """Spanning-forest integer cycle-basis Cholesky/LU solver for y_cyc (homoscedastic or W-weighted)."""
    m = len(edges)
    B = build_signed_incidence(n_nodes, edges)
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_nodes)]
    for eid, (u, v) in enumerate(edges):
        adj[u].append((v, eid))
        adj[v].append((u, eid))

    visited = [False] * n_nodes
    parent = [-1] * n_nodes
    peid = [-1] * n_nodes
    psign = [0.0] * n_nodes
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
                    u_e, v_e = edges[eid]
                    psign[y_nb] = 1.0 if (u_e == y_nb and v_e == x) else -1.0
                    depth[y_nb] = depth[x] + 1
                    q.append(y_nb)

    chords = [eid for eid in range(m) if not in_tree[eid]]
    b1 = len(chords)
    if b1 == 0:
        return np.zeros_like(y), 0, 0.0

    c_rows: list[int] = []
    c_cols: list[int] = []
    c_vals: list[float] = []
    for k, eid in enumerate(chords):
        u0, v0 = edges[eid]
        c_rows.append(eid)
        c_cols.append(k)
        c_vals.append(1.0)
        a, b = u0, v0
        while depth[a] > depth[b]:
            c_rows.append(peid[a])
            c_cols.append(k)
            c_vals.append(-psign[a])
            a = parent[a]
        while depth[b] > depth[a]:
            c_rows.append(peid[b])
            c_cols.append(k)
            c_vals.append(+psign[b])
            b = parent[b]
        while a != b:
            c_rows.append(peid[a])
            c_cols.append(k)
            c_vals.append(-psign[a])
            c_rows.append(peid[b])
            c_cols.append(k)
            c_vals.append(+psign[b])
            a = parent[a]
            b = parent[b]

    C = sparse.csc_matrix((c_vals, (c_rows, c_cols)), shape=(m, b1))
    bc_norm = float(sparse.linalg.norm(B @ C))
    rhs = C.T @ y
    if w is None:
        G_cyc = (C.T @ C).tocsc()
    else:
        W_inv = sparse.diags(1.0 / w, format="csc")
        G_cyc = (C.T @ W_inv @ C).tocsc()

    if b1 <= 3500:
        cf = dense_la.cho_factor(G_cyc.toarray(), lower=True)
        alpha = dense_la.cho_solve(cf, rhs)
    else:
        alpha = spsolve(G_cyc, rhs)

    raw_cyc = np.asarray(C @ alpha).ravel()
    y_cyc = raw_cyc if w is None else (raw_cyc / w)
    return y_cyc, b1, bc_norm


def hodge_block_cycle_solver(
    n_nodes: int,
    edges: list[tuple[int, int]],
    y: np.ndarray,
    blocks_edges: list[list[int]],
    w: np.ndarray | None = None,
) -> dict[str, Any]:
    """Tarjan-block-decomposed integer cycle-basis Cholesky Hodge solver (homoscedastic or W-weighted)."""
    B = build_signed_incidence(n_nodes, edges)
    y_cyc = np.zeros_like(y)
    tot_b1 = 0
    max_bc_norm = 0.0

    for blk in blocks_edges:
        if len(blk) < 2:
            continue
        v_sub = sorted({u for eid in blk for u in edges[eid]})
        b1_blk = len(blk) - len(v_sub) + 1
        if b1_blk <= 0:
            continue
        v_map = {u: k for k, u in enumerate(v_sub)}
        sub_edges = [(v_map[edges[eid][0]], v_map[edges[eid][1]]) for eid in blk]
        w_sub = None if w is None else w[blk]
        yc_sub, b1_s, bc_s = _solve_single_block_cycle_basis(len(v_sub), sub_edges, y[blk], w=w_sub)
        y_cyc[blk] = yc_sub
        tot_b1 += b1_s
        max_bc_norm = max(max_bc_norm, bc_s)

    y_cut = y - y_cyc

    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_nodes)]
    for eid, (u, v) in enumerate(edges):
        adj[u].append((v, eid))
        adj[v].append((u, eid))
    phi = np.zeros(n_nodes, dtype=float)
    visited = [False] * n_nodes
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
                    u_e, v_e = edges[eid]
                    phi[y_nb] = (phi[x] + y_cut[eid]) if (u_e == y_nb and v_e == x) else (phi[x] - y_cut[eid])
                    q.append(y_nb)

    return {
        "B": B,
        "phi": phi,
        "y_cut": y_cut,
        "y_cyc": y_cyc,
        "b1": tot_b1,
        "bc_norm": max_bc_norm,
    }


def hodge_grounded_laplacian_solver(
    n_nodes: int,
    edges: list[tuple[int, int]],
    y: np.ndarray,
    comp_id: list[int],
    w: np.ndarray | None = None,
) -> tuple[sparse.csc_matrix, np.ndarray, np.ndarray]:
    """Sparse grounded node-Laplacian solver (D_free W D_free^T)."""
    D = build_signed_incidence(n_nodes, edges)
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
        Df = D[free_idx, :]
        if w is None:
            phi[free_idx] = spsolve((Df @ Df.T).tocsc(), Df @ y)
        else:
            W_sp = sparse.diags(w, format="csc")
            phi[free_idx] = spsolve((Df @ W_sp @ Df.T).tocsc(), Df @ (w * y))
    y_cut = np.asarray(D.T @ phi).ravel()
    return D, y_cut, y - y_cut


def hodge_dense_svd_solver(B: sparse.csc_matrix, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    Bt = B.toarray().T
    U, s, _ = dense_la.svd(Bt, full_matrices=False)
    tol = max(Bt.shape) * np.finfo(float).eps * (s[0] if len(s) > 0 else 1.0)
    U_r = U[:, s > tol]
    y_cut = U_r @ (U_r.T @ y)
    y_cyc = y - y_cut
    trace_p_cycle = float(Bt.shape[0] - U_r.shape[1])
    return y_cut, y_cyc, trace_p_cycle


_EPHYS_RE = re.compile(
    r"patch[- ]?clamp|patchxpress|patch\s+express|qpatch|ionworks|syncropatch|voltage[- ]?clamp|whole[- ]?cell\s+current|electrophys"
)
_ANTAG_RE = re.compile(r"\bantagonis(?:m|t|ts|tic)\b")
_AGON_RE = re.compile(r"\bagonis(?:m|t|ts|tic)\b")
_D2_LONG_RE = re.compile(r"\bd2\s*(?:-\s*)?\(?(?:long|l)\)?\b")
_D2_SHORT_RE = re.compile(r"\bd2\s*(?:-\s*)?\(?(?:short|s)\)?\b")
_MUT_TOKEN_RE = re.compile(
    r"(?:\bL858R\b|\bT790M\b|\bC797S\b|\bG719[A-Z]\b|\bD761Y\b|\bL861Q\b|\bH1047R\b|\bE545K\b|\bE542K\b"
    r"|\bEXON\s*20(?:NPG)?\b|\b[A-Z]\d+_[A-Z]\d+INS[A-Z]{1,6}\b|(?:EXON\s*20|HER2|EGFR)[-\s]*INS[A-Z]{2,5}\b"
    r"|\bDEL\s*19\b|\b19\s*DEL\b|\bEXON\s*19\s+DELETION\b|\bDEL\s*\(?\d+\s*(?:TO|-)\s*\d+\)?\b"
    r"|\b[A-Z]\d+\s*-\s*[A-Z]\d+\s*(?:DEL|DELETION)\b)",
    re.IGNORECASE,
)


def _extract_mut_tokens(text: str) -> list[str]:
    """Extract canonicalized HGVS/clinical mutation tokens without matching English words (e.g. insect/instead)."""
    normed: set[str] = set()
    for raw_tok in _MUT_TOKEN_RE.findall(text):
        tok = re.sub(r"[\s()]+", "", raw_tok.upper())
        if tok in {"19DEL", "DEL19", "EXON19DELETION"} or tok.startswith(("DEL746", "DEL747", "E746-A750")):
            normed.add("EXON19_DEL")
        else:
            normed.add(tok)
    return sorted(normed)


def has_same_strict_lr2024_metadata(r1: dict[str, str], r2: dict[str, str]) -> bool:
    """Strict Landrum & Riniker (JCIM 2024) metadata compatibility: identical BAO format,
    identical assay_type, and identical resolved variant_mutation (excluding ChEMBL's
    unresolved 'UNDEFINED MUTATION' sentinel across distinct assays).
    """
    v1 = (r1.get("assay_variant_mutation") or "").strip()
    v2 = (r2.get("assay_variant_mutation") or "").strip()
    if v1.upper() == "UNDEFINED MUTATION" or v2.upper() == "UNDEFINED MUTATION":
        return False
    return r1["bao_format"] == r2["bao_format"] and r1["assay_type"] == r2["assay_type"] and v1 == v2


def is_verbatim_duplicate_diffs(diffs: Any) -> bool:
    """Detect verbatim 0.00-diff duplicate assay pairs without inspecting held-out test pairs when applied to d_tr."""
    n = len(diffs)
    if n == 0:
        return False
    n_zero = sum(1 for d in diffs if abs(float(d)) < 1e-9)
    if n <= 3:
        return n_zero == n
    return (n_zero / n) >= 0.5


def infer_assay_signature(row: dict[str, str], full_desc: str = "") -> str:
    """Metadata-plus-text format signature used ONLY for post-hoc evaluation (never by P_cycle)."""
    desc = (full_desc or row.get("assay_description") or "").lower()
    mut = (row.get("assay_variant_mutation") or "").upper().strip()
    if not mut or mut == "UNDEFINED MUTATION":
        muts = _extract_mut_tokens(desc)
        if _D2_LONG_RE.search(desc):
            muts.append("D2L")
        elif _D2_SHORT_RE.search(desc):
            muts.append("D2S")
        if re.search(r"\bher2\b|\berbb2\b", desc):
            muts.append("HER2")
        if muts:
            mut = ",".join(sorted(set(muts)))
        elif "erbb" in desc and "protac" in desc:
            mut = "MULTI_ERBB_PANEL"
        elif mut == "UNDEFINED MUTATION":
            mut = "UNDEFINED_MUTATION"

    if "mitochondria" in desc and ("complex i" in desc or "decylubiquinone" in desc):
        mod = "offtarget_mitochondrial_complex_I"
    elif _EPHYS_RE.search(desc):
        mod = "patch_clamp"
    elif (
        "fibrin clot" in desc
        or "clotting" in desc
        or "thrombin generation in human plasma" in desc
        or "factor iia generation in human plasma" in desc
    ):
        mod = "plasma_coagulation_clotting"
    elif _ANTAG_RE.search(desc) and not _AGON_RE.search(desc):
        mod = "gpcr_functional_antagonism"
    elif _AGON_RE.search(desc) and not _ANTAG_RE.search(desc):
        mod = "gpcr_functional_agonism"
    elif _ANTAG_RE.search(desc) and _AGON_RE.search(desc):
        mod = "gpcr_functional_mixed"
    elif (
        "displacement" in desc
        or "radioligand" in desc
        or "[3h]" in desc
        or "[125i]" in desc
        or "scintillation" in desc
    ):
        mod = "radioligand_displacement"
    elif "rubidium" in desc or "rb+" in desc or "thallium" in desc or "flux" in desc:
        mod = "ion_flux"
    elif (
        row.get("bao_format") == "BAO_0000219"
        or row.get("assay_type") == "F"
        or any(
            w in desc
            for w in (
                "cell",
                "hek293",
                "a431",
                "cho ",
                "chok1",
                "hela",
                "u87mg",
                "rat1",
                "mda-mb-453",
                "pc9",
                "cellular",
                "proliferation",
                "viability",
                "autophosphorylation",
            )
        )
    ):
        mod = "cellular_functional"
    else:
        mod = f"biochem_{row.get('bao_format', '')}_{row.get('assay_type', '')}"
    return f"{mod}|mut={mut or 'WT'}"


def classify_forensic_pair(
    cohort: str,
    r1: dict[str, str],
    r2: dict[str, str],
    desc1: str,
    desc2: str,
    diffs: list[float],
    mol_pairs_vals: list[tuple[str, float, float]],
) -> tuple[str, str]:
    """Classify an audited ChEMBL assay pair into one of the 4 canonical forensic classes."""
    n_sh = len(diffs)
    zero_frac = sum(1 for d in diffs if abs(d) < 1e-9) / max(1, n_sh)
    if n_sh >= 4 and zero_frac >= 0.5:
        src_pair = f"src={r1['src_id']}/{r2['src_id']}"
        same_doc = r1["doc"] == r2["doc"]
        n_zeros = sum(1 for d in diffs if abs(d) < 1e-9)
        sub_kind = "exact verbatim copy" if n_zeros == n_sh else "partial verbatim copy with localized discrepancy"
        note = (
            f"Unflagged potential_duplicate=0 {sub_kind} ({n_zeros}/{n_sh} "
            f"exact 0.00 log10 diffs; {'same document ' + r1['doc'] if same_doc else 'cross-document ' + r1['doc'] + ' vs ' + r2['doc']}; {src_pair})."
        )
        return "unflagged_verbatim_duplicate_assay_pair", note

    same_strict_meta = has_same_strict_lr2024_metadata(r1, r2)
    d1_l, d2_l = desc1.lower(), desc2.lower()
    src1, src2 = str(r1.get("src_id", "")), str(r2.get("src_id", ""))
    src_tag = f"src_id={src1}" if src1 == src2 else f"src_id={src1}/{src2}"
    both_patent = src1 == "37" and src2 == "37"
    meta_tag = f"{r1['bao_format']} + {r1['assay_type']}"
    v1_str = (r1.get("assay_variant_mutation") or "").strip()
    v2_str = (r2.get("assay_variant_mutation") or "").strip()
    v_note_lbl = f"variant_mutation='{v1_str}'" if v1_str else "empty variant_mutation"

    # Count distinct UNORDERED swapped compound pairs {a, b} (idx_a < idx_b) with |v1_a - v1_b| >= 0.50:
    disc_pts = [(round(v1, 2), round(v2, 2)) for _, v1, v2 in mol_pairs_vals if abs(v1 - v2) >= 0.5]
    n_disc = len(disc_pts)
    n_swap_pairs = 0
    for idx_a in range(n_disc):
        a1_v, a2_v = disc_pts[idx_a]
        for idx_b in range(idx_a + 1, n_disc):
            b1_v, b2_v = disc_pts[idx_b]
            if abs(a1_v - b1_v) >= 0.5 and abs(a1_v - b2_v) <= 0.02 and abs(b1_v - a2_v) <= 0.02:
                n_swap_pairs += 1

    if same_strict_meta:
        if ("complex i" in d1_l or "decylubiquinone" in d1_l) or ("complex i" in d2_l or "decylubiquinone" in d2_l):
            return (
                "unannotated_mutant_or_offtarget_patent_collision",
                f"Patent NLP target-mapping error ({src_tag}): mitochondrial Complex I (DCPIP/decylubiquinone) assay mapped onto PIK3CA (CHEMBL4005) with identical {meta_tag} and {v_note_lbl}.",
            )
        if re.search(r"\bher2\b|\berbb2\b|\berbb\s+kinases\b|\bexon20npg\b", d1_l) or re.search(
            r"\bher2\b|\berbb2\b|\berbb\s+kinases\b|\bexon20npg\b", d2_l
        ):
            if both_patent:
                return (
                    "unannotated_mutant_or_offtarget_patent_collision",
                    f"Multi-kinase patent table column collision ({src_tag}, doc {r1['doc']}): 9-panel ERBB/HER2/L858R/T790M/C797S/Exon20 columns mapped onto wild-type EGFR (CHEMBL203) with {v_note_lbl} and identical {meta_tag}.",
                )
            return (
                "unannotated_mutant_or_offtarget_patent_collision",
                f"Unannotated paralog/mutant target-mapping collision ({src_tag}, doc {r1['doc']}): EGFR vs HER2 assay mapped onto wild-type EGFR (CHEMBL203) with {v_note_lbl} and identical {meta_tag}.",
            )
        if both_patent and n_sh >= 10 and n_swap_pairs >= 3:
            return (
                "unannotated_mutant_or_offtarget_patent_collision",
                f"Patent stereoisomer/eutomer-distomer swap ({src_tag}, {n_swap_pairs} exact swapped compound pairs = {2 * n_swap_pairs} anchors; {n_disc}/{n_sh} discordant chiral anchors) across patent extractions {r1['doc']} vs {r2['doc']} under identical {meta_tag} and {v_note_lbl}.",
            )
        d1_d2l, d2_d2l = bool(_D2_LONG_RE.search(d1_l)), bool(_D2_LONG_RE.search(d2_l))
        d1_d2s, d2_d2s = bool(_D2_SHORT_RE.search(d1_l)), bool(_D2_SHORT_RE.search(d2_l))
        if (d1_d2l and d2_d2s) or (d1_d2s and d2_d2l):
            return (
                "unannotated_mutant_or_offtarget_patent_collision",
                f"Unannotated receptor splice-isoform switch ({src_tag}, cloned D2-long vs D2-short) carrying identical {meta_tag} and {v_note_lbl}.",
            )
        muts_1 = _extract_mut_tokens(d1_l)
        muts_2 = _extract_mut_tokens(d2_l)
        if muts_1 != muts_2:
            return (
                "unannotated_mutant_or_offtarget_patent_collision",
                f"Unannotated mutant/variant collision ({src_tag}, doc {r1['doc']} vs {r2['doc']}): {', '.join(muts_1) or 'WT'} vs {', '.join(muts_2) or 'WT'} mapped onto target ID with {v_note_lbl} and identical {meta_tag}.",
            )
        if both_patent and r1["doc"] == r2["doc"] and (d1_l == d2_l or ("enzyme form" in d1_l and "enzyme form" in d2_l)):
            return (
                "unannotated_mutant_or_offtarget_patent_collision",
                f"Same-patent multi-column assay collision ({src_tag}, doc {r1['doc']}): distinct target/mutant table columns extracted with boilerplate text, identical {meta_tag}, and {v_note_lbl}.",
            )
        # Identical BAO + assay_type + variant, discordant physical readout -> unannotated BAO ontology collision!
        if bool(_EPHYS_RE.search(d1_l)) != bool(_EPHYS_RE.search(d2_l)):
            return (
                "unannotated_bao_ontology_collision",
                f"Identical {meta_tag} tags applied to whole-cell/automated patch-clamp electrophysiology vs non-electrophysiological binding/flux assay ({src_tag}).",
            )
        d1_ag = bool(_AGON_RE.search(d1_l)) and not bool(_ANTAG_RE.search(d1_l))
        d2_ag = bool(_AGON_RE.search(d2_l)) and not bool(_ANTAG_RE.search(d2_l))
        d1_an = bool(_ANTAG_RE.search(d1_l)) and not bool(_AGON_RE.search(d1_l))
        d2_an = bool(_ANTAG_RE.search(d2_l)) and not bool(_AGON_RE.search(d2_l))
        if (d1_ag and d2_an) or (d1_an and d2_ag):
            return (
                "unannotated_bao_ontology_collision",
                f"Identical {meta_tag} tags applied to opposing GPCR agonism vs GPCR antagonism functional tests ({src_tag}).",
            )
        if ("fibrin clot" in d1_l) != ("fibrin clot" in d2_l):
            return (
                "unannotated_bao_ontology_collision",
                f"Identical {meta_tag} tags applied to macroscopic fibrin clot formation vs chromogenic S2238 amidolysis ({src_tag}).",
            )
        return (
            "unannotated_bao_ontology_collision",
            f"Identical {r1['bao_format']} + assay_type={r1['assay_type']} + variant='{v1_str or 'WT'}' metadata masking discordant experimental condition/substrate/tracer readout ({src_tag}).",
        )

    if v1_str.upper() == "UNDEFINED MUTATION" and v2_str.upper() == "UNDEFINED MUTATION":
        m1_d = ", ".join(_extract_mut_tokens(d1_l)) or "unspecified"
        m2_d = ", ".join(_extract_mut_tokens(d2_l)) or "unspecified"
        return (
            "orthogonal_biological_or_format_counterscreen",
            f"Unresolved ChEMBL UNDEFINED MUTATION sentinel pair ({r1['assay_type']}:{r1['bao_format']} vs {r2['assay_type']}:{r2['bao_format']}; parsed description variants {m1_d} vs {m2_d}).",
        )

    # Explicit metadata difference (BAO format, assay_type B vs F, or annotated mutation)
    return (
        "orthogonal_biological_or_format_counterscreen",
        f"Annotated format/variant switch ({r1['assay_type']}:{r1['bao_format']}:mut={v1_str or 'WT'} vs {r2['assay_type']}:{r2['bao_format']}:mut={v2_str or 'WT'}).",
    )


def bh_fdr_adjust(pvals: list[float]) -> list[float]:
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for rank_rev in range(n - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, pvals[idx] * n / float(rank_rev + 1))
        q[idx] = val
        prev = val
    return q.tolist()


def analyze_cohort(
    cname: str,
    raw_records: list[tuple[str, str, str, float]],
    assay_meta: dict[str, dict[str, str]],
    forensic_full_desc: dict[str, str],
    sigma_modality: float,
    run_dense_svd: bool,
    cliff_thr: float,
    noncliff_thr: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run full homoscedastic & heteroscedastic bipartite Hodge decomposition, triple-solver check,
    Tarjan star-forest census, zero-leakage LPO harmonization benchmark, and forensic curl audit.
    """
    # Group by (standardized_parent_smiles, assay_id) AND track exact (mol_id, assay_id) intra-assay replicates
    ma_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
    exact_mol_assay_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
    for mol_id, smi_std, aid, y in raw_records:
        ma_vals[(smi_std, aid)].append(y)
        exact_mol_assay_vals[(mol_id, aid)].append(y)

    # Empirical Bayes assay-level replicate precision (1 vote per multi-replicate assay -> zero single-assay hub bias)
    assay_rep_ss: dict[str, float] = defaultdict(float)
    assay_rep_df: dict[str, int] = defaultdict(int)
    per_assay_sds: list[float] = []
    by_assay_sds: dict[str, list[float]] = defaultdict(list)
    for (_, aid), vals in exact_mol_assay_vals.items():
        if len(vals) >= 2:
            arr = np.array(vals, dtype=float)
            mu = float(np.mean(arr))
            assay_rep_ss[aid] += float(np.sum((arr - mu) ** 2))
            assay_rep_df[aid] += len(vals) - 1
            by_assay_sds[aid].append(float(np.std(arr, ddof=1)))
    for aid, sds in by_assay_sds.items():
        per_assay_sds.append(float(np.median(sds)))

    n_rep_assays = len(per_assay_sds)
    raw_med_sd = float(np.median(per_assay_sds)) if n_rep_assays > 0 else sigma_modality
    eb_sigma = (10.0 * sigma_modality + n_rep_assays * raw_med_sd) / (10.0 + n_rep_assays)
    sigma_rep = float(np.clip(eb_sigma, 0.12, 0.30))
    sigma_quad = 2.0 * sigma_rep

    mols = sorted({s for s, _ in ma_vals})
    assays = sorted({a for _, a in ma_vals})
    n_m, n_a = len(mols), len(assays)
    n_nodes = n_m + n_a
    m_idx = {s: i for i, s in enumerate(mols)}
    a_idx = {a: n_m + j for j, a in enumerate(assays)}

    # Assay empirical Bayes variance hat_sigma_alpha^2 (prior nu_0 = 4)
    nu_0 = 4.0
    assay_var_eb: dict[str, float] = {}
    for a in assays:
        assay_var_eb[a] = (nu_0 * (sigma_rep**2) + assay_rep_ss[a]) / (nu_0 + assay_rep_df[a])

    edge_keys = sorted(ma_vals.keys())
    edges = [(m_idx[s], a_idx[a]) for s, a in edge_keys]
    y_vec = np.empty(len(edge_keys), dtype=float)
    edge_var = np.empty(len(edge_keys), dtype=float)

    for eid, (s, a) in enumerate(edge_keys):
        vals = ma_vals[(s, a)]
        n_rep = len(vals)
        y_vec[eid] = float(np.median(vals))
        if n_rep >= 2:
            arr = np.array(vals, dtype=float)
            ss_ea = float(np.sum((arr - np.mean(arr)) ** 2))
            v_ea = (nu_0 * assay_var_eb[a] + ss_ea) / ((nu_0 + n_rep - 1.0) * n_rep)
        else:
            v_ea = assay_var_eb[a]
        edge_var[eid] = max(v_ea, (0.06**2))

    w_vec = 1.0 / edge_var

    comp_id, n_comp, blocks_edges = tarjan_connected_and_biconnected(n_nodes, edges)
    cb = hodge_block_cycle_solver(n_nodes, edges, y_vec, blocks_edges, w=None)
    cb_w = hodge_block_cycle_solver(n_nodes, edges, y_vec, blocks_edges, w=w_vec)

    B = cb["B"]
    phi = cb["phi"]
    y_cut = cb["y_cut"]
    y_cyc = cb["y_cyc"]
    b1 = cb["b1"]

    y_cut_w = cb_w["y_cut"]
    y_cyc_w = cb_w["y_cyc"]

    # Homoscedastic & Heteroscedastic Pythagorean + Orthogonality + Divergence Invariants
    y_norm2 = max(1e-30, float(y_vec @ y_vec))
    pyth_rel_err = abs(float(y_vec @ y_vec) - float(y_cut @ y_cut) - float(y_cyc @ y_cyc)) / y_norm2
    orth_rel_err = abs(float(y_cut @ y_cyc)) / y_norm2
    div_linf_err = float(np.max(np.abs(B @ y_cyc))) if len(y_cyc) > 0 else 0.0
    cut_recon_err = float(np.max(np.abs((B.T @ phi) - y_cut))) if len(y_cut) > 0 else 0.0

    yw_norm2 = max(1e-30, float(np.sum(w_vec * (y_vec**2))))
    w_pyth_rel_err = (
        abs(
            float(np.sum(w_vec * (y_vec**2)))
            - float(np.sum(w_vec * (y_cut_w**2)))
            - float(np.sum(w_vec * (y_cyc_w**2)))
        )
        / yw_norm2
    )
    w_div_linf_err = float(np.max(np.abs(B @ (w_vec * y_cyc_w)))) if len(y_cyc_w) > 0 else 0.0

    # Triple-Solver Cross-Check:
    # 1) Grounded sparse Laplacian (homoscedastic & heteroscedastic) + lsqr
    _, y_cut_lap, _ = hodge_grounded_laplacian_solver(n_nodes, edges, y_vec, comp_id, w=None)
    _, y_cut_lap_w, _ = hodge_grounded_laplacian_solver(n_nodes, edges, y_vec, comp_id, w=w_vec)
    lsqr_vs_cb_max_diff = float(np.max(np.abs(y_cut_lap - y_cut)))
    w_lap_vs_cb_max_diff = float(np.max(np.abs(y_cut_lap_w - y_cut_w)))

    if n_nodes <= 4500:
        lsqr_sol = lsqr(B.T, y_vec, atol=1e-15, btol=1e-15, iter_lim=20000)
        y_cut_lsqr = np.asarray(B.T @ lsqr_sol[0]).ravel()
        lsqr_vs_cb_max_diff = max(lsqr_vs_cb_max_diff, float(np.max(np.abs(y_cut_lsqr - y_cut))))

    # 2) Dense thin-SVD on full bipartite graph or largest cyclic Tarjan block
    if run_dense_svd and len(edges) <= 4500:
        _, y_cyc_svd, tr_p_cyc = hodge_dense_svd_solver(B, y_vec)
        svd_vs_cb_max_diff = float(np.max(np.abs(y_cyc_svd - y_cyc)))
        svd_trace_b1_err = abs(tr_p_cyc - float(b1))
    else:
        cyc_blks_sorted = sorted(blocks_edges, key=len, reverse=True)
        blk0 = cyc_blks_sorted[0]
        v_sub = sorted({u for eid in blk0 for u in edges[eid]})
        v_map = {u: k for k, u in enumerate(v_sub)}
        sub_edges = [(v_map[edges[eid][0]], v_map[edges[eid][1]]) for eid in blk0]
        y_sub = y_vec[blk0]
        cb_sub = hodge_block_cycle_solver(len(v_sub), sub_edges, y_sub, [list(range(len(sub_edges)))], w=None)
        _, y_cyc_svd_sub, tr_p_cyc_sub = hodge_dense_svd_solver(cb_sub["B"], y_sub)
        svd_vs_cb_max_diff = float(np.max(np.abs(y_cyc_svd_sub - cb_sub["y_cyc"])))
        svd_trace_b1_err = abs(tr_p_cyc_sub - float(cb_sub["b1"]))

    # Synthetic [-20, +20] protocol offset zero-leakage verification (both homoscedastic & W-weighted)
    rng = np.random.default_rng(20261129)
    synth_offsets = rng.uniform(-20.0, 20.0, size=n_a)
    y_shifted = y_vec + np.array([synth_offsets[v - n_m] for _, v in edges], dtype=float)
    cb_shifted = hodge_block_cycle_solver(n_nodes, edges, y_shifted, blocks_edges, w=None)
    cb_w_shifted = hodge_block_cycle_solver(n_nodes, edges, y_shifted, blocks_edges, w=w_vec)
    cycle_proj_leakage = float(np.max(np.abs(cb_shifted["y_cyc"] - y_cyc)))
    w_cycle_proj_leakage = float(np.max(np.abs(cb_w_shifted["y_cyc"] - y_cyc_w)))

    mol_assays: dict[int, set[int]] = defaultdict(set)
    assay_mols: dict[int, dict[int, float]] = defaultdict(dict)
    assay_mol_vars: dict[int, dict[int, float]] = defaultdict(dict)
    edge_lookup: dict[tuple[int, int], int] = {}
    for eid, (u, v) in enumerate(edges):
        mol_assays[u].add(v)
        assay_mols[v][u] = float(y_vec[eid])
        assay_mol_vars[v][u] = float(edge_var[eid])
        edge_lookup[(u, v)] = eid

    pair_shared: dict[tuple[int, int], list[int]] = defaultdict(list)
    for u in range(n_m):
        aus = sorted(mol_assays[u])
        if len(aus) < 2:
            continue
        for p in range(len(aus)):
            a1 = aus[p]
            for q in range(p + 1, len(aus)):
                pair_shared[(a1, aus[q])].append(u)

    n_single_anchor_bridges = sum(1 for shm in pair_shared.values() if len(shm) == 1)
    n_multi_anchor_pairs = sum(1 for shm in pair_shared.values() if len(shm) >= 2)

    max_4cycle_offset_leak = 0.0
    checked_4cycles = 0
    for (a1, a2), shm in pair_shared.items():
        if len(shm) >= 2 and checked_4cycles < 2000:
            u0, u1 = shm[0], shm[1]
            c_orig = (
                y_vec[edge_lookup[(u1, a1)]]
                - y_vec[edge_lookup[(u0, a1)]]
                - y_vec[edge_lookup[(u1, a2)]]
                + y_vec[edge_lookup[(u0, a2)]]
            )
            c_sh = (
                y_shifted[edge_lookup[(u1, a1)]]
                - y_shifted[edge_lookup[(u0, a1)]]
                - y_shifted[edge_lookup[(u1, a2)]]
                + y_shifted[edge_lookup[(u0, a2)]]
            )
            max_4cycle_offset_leak = max(max_4cycle_offset_leak, abs(c_sh - c_orig))
            checked_4cycles += 1

    # Cyclic blocks & sparse-Boolean molecular pair topology census
    node_cyc_blocks: dict[int, set[int]] = defaultdict(set)
    n_cyclic_blocks = 0
    n_interdoc_cyclic_blocks = 0
    b1_interdoc = 0
    for bi, blk in enumerate(blocks_edges):
        v_blk = {u for eid in blk for u in edges[eid]}
        b1_blk = len(blk) - len(v_blk) + 1
        if b1_blk >= 1:
            n_cyclic_blocks += 1
            docs = {assay_meta[assays[v - n_m]]["doc"] for v in v_blk if v >= n_m}
            if len(docs) >= 2:
                n_interdoc_cyclic_blocks += 1
                b1_interdoc += b1_blk
            for v in v_blk:
                node_cyc_blocks[v].add(bi)

    tot_mol_pairs = n_m * (n_m - 1) // 2
    M_A = sparse.csr_matrix(
        ([1] * len(edges), ([u for u, _ in edges], [v - n_m for _, v in edges])),
        shape=(n_m, n_a),
        dtype=np.int8,
    )
    intra_mat = (M_A @ M_A.T) > 0
    n_intra_mol_pairs = int((intra_mat.nnz - n_m) // 2)

    mol_blk_union = [
        set().union(*(node_cyc_blocks[a] for a in mol_assays[u])) if mol_assays[u] else set()
        for u in range(n_m)
    ]
    cyc_b_ids = sorted({bi for s in mol_blk_union for bi in s})
    if cyc_b_ids:
        b_map = {bi: k for k, bi in enumerate(cyc_b_ids)}
        r_m2 = [u for u in range(n_m) for bi in node_cyc_blocks[u]]
        c_m2 = [b_map[bi] for u in range(n_m) for bi in node_cyc_blocks[u]]
        r_a2 = [u for u in range(n_m) for bi in mol_blk_union[u]]
        c_a2 = [b_map[bi] for u in range(n_m) for bi in mol_blk_union[u]]
        M_B_mol = sparse.csr_matrix(([1] * len(r_m2), (r_m2, c_m2)), shape=(n_m, len(cyc_b_ids)), dtype=np.int8)
        M_B_ass = sparse.csr_matrix(([1] * len(r_a2), (r_a2, c_a2)), shape=(n_m, len(cyc_b_ids)), dtype=np.int8)

        ass2_mat = (M_B_ass @ M_B_ass.T) > 0
        mol2_mat = (M_B_mol @ M_B_mol.T) > 0
        ass2_no_intra = ass2_mat - ass2_mat.multiply(intra_mat)
        ass2_no_intra.setdiag(0)
        ass2_no_intra.eliminate_zeros()
        mol2_no_intra = mol2_mat - mol2_mat.multiply(intra_mat)
        mol2_no_intra.setdiag(0)
        mol2_no_intra.eliminate_zeros()
        n_mol2_pairs = int(mol2_no_intra.nnz // 2)
        n_ass2_tot_pairs = int(ass2_no_intra.nnz // 2)
    else:
        n_mol2_pairs = 0
        n_ass2_tot_pairs = 0

    comp_cnts = Counter(comp_id[:n_m])
    n_conn_tot_pairs = sum(c * (c - 1) // 2 for c in comp_cnts.values())
    n_disconn_pairs = tot_mol_pairs - n_conn_tot_pairs
    n_tree_pairs = n_conn_tot_pairs - n_intra_mol_pairs - n_ass2_tot_pairs
    n_cross_assay_pairs = max(1, tot_mol_pairs - n_intra_mol_pairs)

    # Hussain--Rea MMPs & Intra-Assay MMP Difference Graph
    scaffolds = [exact_bemis_murcko_scaffold(s) for s in mols]
    core_to_mols: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for i, s in enumerate(mols):
        for c_s, r_s in single_cut_hussain_rea(s):
            core_to_mols[c_s].append((i, r_s))

    mmp_pairs: set[tuple[int, int]] = set()
    for lst in core_to_mols.values():
        n_l = len(lst)
        for p in range(n_l):
            i1, r1 = lst[p]
            for q in range(p + 1, n_l):
                i2, r2 = lst[q]
                if i1 == i2 or r1 == r2:
                    continue
                mmp_pairs.add((i1, i2) if i1 < i2 else (i2, i1))

    mmp_diff_edges: list[tuple[int, int]] = []
    mmp_diff_vals: list[float] = []
    for u, v in sorted(mmp_pairs):
        for a in sorted(mol_assays[u] & mol_assays[v]):
            mmp_diff_edges.append((v, u))
            mmp_diff_vals.append(assay_mols[a][v] - assay_mols[a][u])

    if mmp_diff_edges:
        dy_mmp = np.array(mmp_diff_vals, dtype=float)
        c_mmp, n_c_mmp, _ = tarjan_connected_and_biconnected(n_m, mmp_diff_edges)
        _, dy_cut_mmp, dy_cyc_mmp = hodge_grounded_laplacian_solver(n_m, mmp_diff_edges, dy_mmp, c_mmp)
        dy_norm2 = max(1e-30, float(dy_mmp @ dy_mmp))
        mmp_pyth_rel_err = (
            abs(float(dy_mmp @ dy_mmp) - float(dy_cut_mmp @ dy_cut_mmp) - float(dy_cyc_mmp @ dy_cyc_mmp))
            / dy_norm2
        )
        mmp_b1 = len(mmp_diff_edges) - n_m + n_c_mmp
    else:
        mmp_pyth_rel_err = 0.0
        mmp_b1 = 0

    # Cycle-Curl Audit, Cochran-Q BH-FDR, and Forensic Collision Catalog Candidates
    thr_curl = 3.0 * sigma_quad
    adj_curl_valid: dict[int, list[int]] = defaultdict(list)
    n_assay_pairs_b1 = 0
    n_dup_copy_assay_pairs = 0
    n_curl_valid_assay_pairs = 0
    same_sig_curls: list[float] = []
    diff_sig_curls: list[float] = []

    pair_records_for_fdr: list[dict[str, Any]] = []
    dup_catalog_entries: list[dict[str, Any]] = []

    is_chembl = not cname.startswith("Electrolyte_")

    for (a1, a2), shm in pair_shared.items():
        if len(shm) < 2:
            continue
        n_assay_pairs_b1 += 1
        s1_name = assays[a1 - n_m]
        s2_name = assays[a2 - n_m]
        diffs = [assay_mols[a2][u] - assay_mols[a1][u] for u in shm]
        vars_pair = [assay_mol_vars[a1][u] + assay_mol_vars[a2][u] for u in shm]

        if is_verbatim_duplicate_diffs(diffs):
            n_dup_copy_assay_pairs += 1
            if is_chembl and len(shm) >= 4:
                r1_m = assay_meta[s1_name]
                r2_m = assay_meta[s2_name]
                desc1 = forensic_full_desc.get(s1_name, r1_m["desc"])
                desc2 = forensic_full_desc.get(s2_name, r2_m["desc"])
                f_cls, f_note = classify_forensic_pair(cname, r1_m, r2_m, desc1, desc2, diffs, [])
                dup_mc = float(max(diffs) - min(diffs))
                dup_iv = np.array([1.0 / v for v in vars_pair], dtype=float)
                dup_da = np.array(diffs, dtype=float)
                dup_dw = float(np.sum(dup_iv * dup_da) / np.sum(dup_iv))
                dup_cq = float(np.sum(dup_iv * ((dup_da - dup_dw) ** 2)))
                dup_cp = float(stats.chi2.sf(dup_cq, df=len(shm) - 1)) if dup_cq > 0 else 1.0
                dup_catalog_entries.append(
                    {
                        "cohort": cname,
                        "assay_1": s1_name,
                        "assay_2": s2_name,
                        "shared_molecules": len(shm),
                        "max_abs_curl": round(dup_mc, 4),
                        "z_curl": round(dup_mc / max(1e-9, sigma_quad), 2),
                        "cochran_q": round(dup_cq, 3),
                        "cochran_p": dup_cp,
                        "bh_fdr_q": None,
                        "assay_1_type_bao": f"{r1_m['assay_type']}:{r1_m['bao_format']}",
                        "assay_2_type_bao": f"{r2_m['assay_type']}:{r2_m['bao_format']}",
                        "variant_1": r1_m["assay_variant_mutation"] or "WT",
                        "variant_2": r2_m["assay_variant_mutation"] or "WT",
                        "src_1": r1_m["src_id"],
                        "src_2": r2_m["src_id"],
                        "doc_1": r1_m["doc"],
                        "doc_2": r2_m["doc"],
                        "same_strict_lr2024_metadata": has_same_strict_lr2024_metadata(r1_m, r2_m),
                        "forensic_class": f_cls,
                        "forensic_note": f_note,
                    }
                )
            continue

        max_curl = float(max(diffs) - min(diffs))
        z_curl = max_curl / max(1e-9, sigma_quad)
        inv_v = np.array([1.0 / v for v in vars_pair], dtype=float)
        d_arr = np.array(diffs, dtype=float)
        d_w = float(np.sum(inv_v * d_arr) / np.sum(inv_v))
        cochran_q = float(np.sum(inv_v * ((d_arr - d_w) ** 2)))
        cochran_p = float(stats.chi2.sf(cochran_q, df=len(shm) - 1))

        if max_curl <= thr_curl:
            n_curl_valid_assay_pairs += 1
            adj_curl_valid[a1].append(a2)
            adj_curl_valid[a2].append(a1)

        sig1 = assay_meta[s1_name]["sig"]
        sig2 = assay_meta[s2_name]["sig"]
        is_diff_sig = sig1 != sig2
        if is_diff_sig:
            diff_sig_curls.append(max_curl)
        else:
            same_sig_curls.append(max_curl)

        u_hi = shm[int(np.argmax(diffs))]
        u_lo = shm[int(np.argmin(diffs))]
        pair_records_for_fdr.append(
            {
                "assay_1": s1_name,
                "assay_2": s2_name,
                "sig_1": sig1,
                "sig_2": sig2,
                "discordant_signature": bool(is_diff_sig),
                "shared_molecules": len(shm),
                "max_abs_curl": round(max_curl, 4),
                "z_curl": round(z_curl, 2),
                "cochran_q": round(cochran_q, 3),
                "cochran_p": cochran_p,
                "mol_hi_smiles": mols[u_hi],
                "mol_lo_smiles": mols[u_lo],
                "diffs": diffs,
                "mol_pairs_vals": [(mols[u], assay_mols[a1][u], assay_mols[a2][u]) for u in shm],
            }
        )

    bh_qs = bh_fdr_adjust([r["cochran_p"] for r in pair_records_for_fdr])
    for rec, qv in zip(pair_records_for_fdr, bh_qs):
        rec["bh_fdr_q"] = qv

    forensic_entries: list[dict[str, Any]] = list(dup_catalog_entries)
    top_curl_outliers: list[dict[str, Any]] = []

    for rec in sorted(pair_records_for_fdr, key=lambda d: d["max_abs_curl"], reverse=True):
        if rec["z_curl"] > 3.0:
            top_curl_outliers.append(
                {
                    "max_abs_curl": rec["max_abs_curl"],
                    "z_curl": rec["z_curl"],
                    "bh_fdr_q": float(f"{float(rec['bh_fdr_q']):.6e}"),
                    "assay_1": rec["assay_1"],
                    "assay_2": rec["assay_2"],
                    "sig_1": rec["sig_1"],
                    "sig_2": rec["sig_2"],
                    "discordant_signature": rec["discordant_signature"],
                    "shared_molecules": rec["shared_molecules"],
                    "mol_hi_smiles": rec["mol_hi_smiles"],
                    "mol_lo_smiles": rec["mol_lo_smiles"],
                }
            )
            if is_chembl and rec["bh_fdr_q"] < 0.01:
                s1_n, s2_n = rec["assay_1"], rec["assay_2"]
                r1_m, r2_m = assay_meta[s1_n], assay_meta[s2_n]
                desc1 = forensic_full_desc.get(s1_n, r1_m["desc"])
                desc2 = forensic_full_desc.get(s2_n, r2_m["desc"])
                f_cls, f_note = classify_forensic_pair(
                    cname, r1_m, r2_m, desc1, desc2, rec["diffs"], rec["mol_pairs_vals"]
                )
                forensic_entries.append(
                    {
                        "cohort": cname,
                        "assay_1": s1_n,
                        "assay_2": s2_n,
                        "shared_molecules": rec["shared_molecules"],
                        "max_abs_curl": rec["max_abs_curl"],
                        "z_curl": rec["z_curl"],
                        "cochran_q": rec["cochran_q"],
                        "cochran_p": rec["cochran_p"],
                        "bh_fdr_q": float(f"{float(rec['bh_fdr_q']):.6e}"),
                        "assay_1_type_bao": f"{r1_m['assay_type']}:{r1_m['bao_format']}",
                        "assay_2_type_bao": f"{r2_m['assay_type']}:{r2_m['bao_format']}",
                        "variant_1": r1_m["assay_variant_mutation"] or "WT",
                        "variant_2": r2_m["assay_variant_mutation"] or "WT",
                        "src_1": r1_m["src_id"],
                        "src_2": r2_m["src_id"],
                        "doc_1": r1_m["doc"],
                        "doc_2": r2_m["doc"],
                        "same_strict_lr2024_metadata": has_same_strict_lr2024_metadata(r1_m, r2_m),
                        "forensic_class": f_cls,
                        "forensic_note": f_note,
                    }
                )

    # Connected components of curl-verified assays for cross-scaffold MMP recovery bound
    curl_valid_comp: dict[int, int] = {}
    cv_cid = 0
    for a_node in range(n_m, n_nodes):
        if a_node in curl_valid_comp:
            continue
        st = [a_node]
        curl_valid_comp[a_node] = cv_cid
        while st:
            cur = st.pop()
            for nb in adj_curl_valid[cur]:
                if nb not in curl_valid_comp:
                    curl_valid_comp[nb] = cv_cid
                    st.append(nb)
        cv_cid += 1

    mmp_cat_all: Counter[str] = Counter()
    mmp_cat_xscaf: Counter[str] = Counter()
    curl_valid_xassay_all = 0
    curl_valid_xassay_xscaf = 0

    for u, v in mmp_pairs:
        xs = scaffolds[u] != scaffolds[v]
        au = mol_assays[u]
        av = mol_assays[v]
        if au & av:
            cat = "intra_assay"
        else:
            if comp_id[u] != comp_id[v]:
                cat = "disconnected"
            elif node_cyc_blocks[u] & node_cyc_blocks[v]:
                cat = "mol_biconnected"
            elif mol_blk_union[u] & mol_blk_union[v]:
                cat = "assay_biconnected"
            else:
                cat = "tree_bridge"

            cv_u = {curl_valid_comp[a] for a in au}
            cv_v = {curl_valid_comp[a] for a in av}
            if cv_u & cv_v:
                curl_valid_xassay_all += 1
                if xs:
                    curl_valid_xassay_xscaf += 1

        mmp_cat_all[cat] += 1
        if xs:
            mmp_cat_xscaf[cat] += 1

    # Zero-Leakage Leave-Pair-Out (LPO) Multi-Assay False-Cliff Suppression Benchmark (4 Estimators):
    # Strictly computes both shift calibration AND curl gating ONLY on training anchors A_tr = S_{a1,a2} \ {u, v}!
    rng_lpo = np.random.default_rng(101)
    sd_gate_thr = max(0.42, 1.85 * sigma_rep)

    acc = {
        "unfiltered_p_cut": {"raw_e": [], "est_e": [], "n_nc": 0, "fc_raw": 0, "fc_est": 0},
        "curl_gated_p_cut": {"raw_e": [], "est_e": [], "n_nc": 0, "fc_raw": 0, "fc_est": 0},
        "heteroscedastic_curl_gated_p_cut_w": {"raw_e": [], "est_e": [], "n_nc": 0, "fc_raw": 0, "fc_est": 0},
    }

    for (a1, a2), shm in sorted(pair_shared.items()):
        n_sh = len(shm)
        if n_sh < 4:
            continue
        diffs_all = np.array([assay_mols[a2][u] - assay_mols[a1][u] for u in shm], dtype=float)
        inv_v_all = np.array([1.0 / (assay_mol_vars[a1][u] + assay_mol_vars[a2][u]) for u in shm], dtype=float)

        idx_pairs = [(i, j) for i in range(n_sh) for j in range(i + 1, n_sh)]
        if len(idx_pairs) > 200:
            pick = rng_lpo.choice(len(idx_pairs), size=200, replace=False)
            idx_pairs = [idx_pairs[k] for k in pick]

        all_indices = np.arange(n_sh)
        for i, j in idx_pairs:
            tr_mask = (all_indices != i) & (all_indices != j)
            d_tr = diffs_all[tr_mask]
            # Strict training-only verbatim-copy filter on K - 2 >= 2 training anchors (zero inspection of test pair u, v!):
            if is_verbatim_duplicate_diffs(d_tr):
                continue
            iv_tr = inv_v_all[tr_mask]
            u, v = shm[i], shm[j]
            dy_true = assay_mols[a1][v] - assay_mols[a1][u]
            dy_raw = assay_mols[a2][v] - assay_mols[a1][u]
            is_nc = abs(dy_true) < noncliff_thr
            is_fc_raw = abs(dy_raw) >= cliff_thr

            # 1) Unfiltered homoscedastic P_cut
            shift_hom = float(np.mean(d_tr))
            dy_hom = dy_raw - shift_hom
            b_u = acc["unfiltered_p_cut"]
            b_u["raw_e"].append(abs(dy_raw - dy_true))
            b_u["est_e"].append(abs(dy_hom - dy_true))
            if is_nc:
                b_u["n_nc"] += 1
                if is_fc_raw:
                    b_u["fc_raw"] += 1
                if abs(dy_hom) >= cliff_thr:
                    b_u["fc_est"] += 1

            # 2) & 3) Zero-leakage training-anchor curl gate (matched sample comparing homoscedastic P_cut vs W-weighted P_cut^(W))
            sd_tr = float(np.std(d_tr, ddof=1))
            rng_tr = float(np.max(d_tr) - np.min(d_tr))
            if sd_tr <= sd_gate_thr and rng_tr <= thr_curl:
                b_c = acc["curl_gated_p_cut"]
                b_c["raw_e"].append(abs(dy_raw - dy_true))
                b_c["est_e"].append(abs(dy_hom - dy_true))
                if is_nc:
                    b_c["n_nc"] += 1
                    if is_fc_raw:
                        b_c["fc_raw"] += 1
                    if abs(dy_hom) >= cliff_thr:
                        b_c["fc_est"] += 1

                shift_w = float(np.sum(iv_tr * d_tr) / np.sum(iv_tr))
                dy_w = dy_raw - shift_w
                b_w = acc["heteroscedastic_curl_gated_p_cut_w"]
                b_w["raw_e"].append(abs(dy_raw - dy_true))
                b_w["est_e"].append(abs(dy_w - dy_true))
                if is_nc:
                    b_w["n_nc"] += 1
                    if is_fc_raw:
                        b_w["fc_raw"] += 1
                    if abs(dy_w) >= cliff_thr:
                        b_w["fc_est"] += 1

    def _summarize_lpo(d: dict[str, Any]) -> dict[str, Any]:
        fc_r, fc_e = d["fc_raw"], d["fc_est"]
        strip = 100.0 * (1.0 - fc_e / fc_r) if fc_r > 0 else 0.0
        return {
            "n_evaluated_pairs": len(d["raw_e"]),
            "raw_cross_assay_mae": round(float(np.mean(d["raw_e"])), 4) if d["raw_e"] else 0.0,
            "hodge_cut_mae": round(float(np.mean(d["est_e"])), 4) if d["est_e"] else 0.0,
            "n_ground_truth_noncliffs": d["n_nc"],
            "false_cliffs_raw": fc_r,
            "false_cliffs_hodge": fc_e,
            "false_cliff_strip_pct": round(strip, 2),
        }

    intra_xs = mmp_cat_xscaf["intra_assay"]
    unfiltered_cyc_xs = mmp_cat_xscaf["mol_biconnected"] + mmp_cat_xscaf["assay_biconnected"]
    intra_all = mmp_cat_all["intra_assay"]
    unfiltered_cyc_all = mmp_cat_all["mol_biconnected"] + mmp_cat_all["assay_biconnected"]

    same_out = sum(1 for c in same_sig_curls if c > thr_curl)
    diff_out = sum(1 for c in diff_sig_curls if c > thr_curl)

    res = {
        "n_molecules": n_m,
        "n_protocols": n_a,
        "n_observations": len(edges),
        "n_connected_components": n_comp,
        "betti_1": b1,
        "n_cyclic_blocks": n_cyclic_blocks,
        "n_interdoc_cyclic_blocks": n_interdoc_cyclic_blocks,
        "betti_1_interdoc": b1_interdoc,
        "n_single_anchor_bridges": n_single_anchor_bridges,
        "n_multi_anchor_assay_pairs": n_multi_anchor_pairs,
        "sigma_rep": round(sigma_rep, 4),
        "sigma_quad": round(sigma_quad, 4),
        "invariants": {
            "bipartite_pythagorean_rel_err": pyth_rel_err,
            "bipartite_w_pythagorean_rel_err": w_pyth_rel_err,
            "mmp_diff_graph_pythagorean_rel_err": mmp_pyth_rel_err,
            "mmp_diff_graph_betti_1": mmp_b1,
            "cut_cycle_orthogonality_rel_err": orth_rel_err,
            "cycle_divergence_linf_err": div_linf_err,
            "w_cycle_divergence_linf_err": w_div_linf_err,
            "cut_potential_recon_linf_err": cut_recon_err,
            "integer_cycle_basis_bc_norm": cb["bc_norm"],
            "synthetic_offset_cycle_proj_leakage": cycle_proj_leakage,
            "synthetic_offset_w_cycle_proj_leakage": w_cycle_proj_leakage,
            "synthetic_offset_4cycle_leakage": max_4cycle_offset_leak,
        },
        "solver_agreement": {
            "svd_vs_cycle_basis_max_diff": svd_vs_cb_max_diff,
            "lsqr_vs_cycle_basis_max_diff": lsqr_vs_cb_max_diff,
            "w_laplacian_vs_w_cycle_basis_max_diff": w_lap_vs_cb_max_diff,
            "svd_trace_betti1_abs_err": svd_trace_b1_err,
        },
        "cross_assay_mol_pair_topology": {
            "total_cross_assay_pairs": n_cross_assay_pairs,
            "mol_biconnected_pct": round(100.0 * n_mol2_pairs / n_cross_assay_pairs, 4),
            "assay_biconnected_total_pct": round(100.0 * n_ass2_tot_pairs / n_cross_assay_pairs, 4),
            "tree_bridge_b1_zero_pct": round(100.0 * n_tree_pairs / n_cross_assay_pairs, 4),
            "disconnected_pct": round(100.0 * n_disconn_pairs / n_cross_assay_pairs, 4),
        },
        "mmp_recovery": {
            "all_mmps_total": len(mmp_pairs),
            "all_mmps_by_stratum": dict(mmp_cat_all),
            "all_mmp_unfiltered_cycle_gain_ratio": round((intra_all + unfiltered_cyc_all) / max(1, intra_all), 4),
            "all_mmp_curl_verified_gain_ratio": round((intra_all + curl_valid_xassay_all) / max(1, intra_all), 4),
            "cross_scaffold_mmps_total": sum(mmp_cat_xscaf.values()),
            "cross_scaffold_by_stratum": dict(mmp_cat_xscaf),
            "cross_scaffold_unfiltered_cycle_gain_ratio": round((intra_xs + unfiltered_cyc_xs) / max(1, intra_xs), 4),
            "cross_scaffold_curl_verified_gain_ratio": round(
                (intra_xs + curl_valid_xassay_xscaf) / max(1, intra_xs), 4
            ),
            "cross_scaffold_curl_verified_added": curl_valid_xassay_xscaf,
        },
        "false_cliff_lpo_test": {
            "unfiltered_all_cyclic": _summarize_lpo(acc["unfiltered_p_cut"]),
            "curl_gated_low_curl": _summarize_lpo(acc["curl_gated_p_cut"]),
            "heteroscedastic_curl_gated_w": _summarize_lpo(acc["heteroscedastic_curl_gated_p_cut_w"]),
        },
        "cycle_curl_mechanism_audit": {
            "n_cyclic_assay_pairs": n_assay_pairs_b1,
            "n_verbatim_duplicate_copy_pairs_flagged": n_dup_copy_assay_pairs,
            "n_curl_consistent_assay_pairs": n_curl_valid_assay_pairs,
            "n_fdr_q001_z3_outliers": sum(1 for e in forensic_entries if e["forensic_class"] != "unflagged_verbatim_duplicate_assay_pair"),
            "concordant_sig_outlier_rate_pct": round(100.0 * same_out / max(1, len(same_sig_curls)), 2),
            "discordant_sig_outlier_rate_pct": round(100.0 * diff_out / max(1, len(diff_sig_curls)), 2),
            "concordant_sig_median_max_curl": round(float(np.median(same_sig_curls)), 4) if same_sig_curls else 0.0,
            "discordant_sig_median_max_curl": round(float(np.median(diff_sig_curls)), 4) if diff_sig_curls else 0.0,
            "top_curl_outliers": top_curl_outliers[:5],
        },
    }
    return res, forensic_entries


def main() -> None:
    t0 = time.perf_counter()

    with stage_timeout(60, label="load_14_cohort_corpora"):
        forensic_full_desc: dict[str, str] = {}
        if FORENSIC_ASSAYS_JSON.exists():
            raw_fa = json.loads(FORENSIC_ASSAYS_JSON.read_text(encoding="utf-8"))
            for aid, info in raw_fa.items():
                forensic_full_desc[aid] = info.get("full_description") or ""

        assay_meta: dict[str, dict[str, str]] = {}
        with ASSAY_TSV.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                aid = r["assay_chembl_id"]
                fdesc = forensic_full_desc.get(aid, "")
                assay_meta[aid] = {
                    "assay_type": r["assay_type"],
                    "bao_format": r["bao_format"],
                    "bao_label": r["bao_label"],
                    "assay_variant_mutation": r["assay_variant_mutation"],
                    "doc": r["document_chembl_id"],
                    "year": r["document_year"],
                    "src_id": r["src_id"],
                    "desc": r["assay_description"],
                    "sig": infer_assay_signature(r, fdesc),
                }

        by_cohort: dict[str, list[tuple[str, str, str, float]]] = defaultdict(list)
        n_raw_chembl = 0
        n_pot_dup_excluded = 0

        # Also compute modality-level intra-assay replicate SD baselines (Ki vs IC50)
        mod_mol_assay: dict[tuple[str, str, str], list[float]] = defaultdict(list)

        with ACT_TSV.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                n_raw_chembl += 1
                if int(r["potential_duplicate"]) == 1:
                    n_pot_dup_excluded += 1
                    continue
                s = standardize_parent_smiles(r["canonical_smiles"], strip_salt=True)
                if not s:
                    continue
                cname = f"{r['target_name']}_{r['standard_type']}"
                aid = r["assay_chembl_id"]
                pval = float(r["pchembl_value"])
                mid = r["molecule_chembl_id"]
                by_cohort[cname].append((mid, s, aid, pval))
                mod_mol_assay[(r["standard_type"], mid, aid)].append(pval)

        mod_assay_sds: dict[str, dict[str, list[float]]] = {"Ki": defaultdict(list), "IC50": defaultdict(list)}
        for (stype, _, aid), vals in mod_mol_assay.items():
            if len(vals) >= 2:
                mod_assay_sds[stype][aid].append(float(np.std(vals, ddof=1)))
        sigma_modality_map = {
            stype: float(np.median([np.median(v) for v in amap.values()])) if amap else 0.16
            for stype, amap in mod_assay_sds.items()
        }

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
                        "bao_label": "coin-cell cycling",
                        "assay_variant_mutation": "",
                        "doc": r["dataset"],
                        "year": "2023-2025",
                        "src_id": "electrolyte_ce",
                        "desc": prot,
                        "sig": f"{r['dataset']}|{r['salt_canon_smiles']}|{r['salt_conc_M']}M",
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
                    "bao_label": "ionic conductivity",
                    "assay_variant_mutation": "",
                    "doc": "EDB1_Kumar2025",
                    "year": "2025",
                    "src_id": "electrolyte_cond",
                    "desc": prot,
                    "sig": f"{r['salt_smiles']}|{r['conc_salt_M']}M",
                }
                by_cohort["Electrolyte_Cond"].append((s, s, prot, float(r["log10_conductivity"])))

    all_unique_smiles = sorted({s for recs in by_cohort.values() for _, s, _, _ in recs})
    chunk_sz = 6000
    for start_i in range(0, len(all_unique_smiles), chunk_sz):
        batch_smi = all_unique_smiles[start_i : start_i + chunk_sz]
        with stage_timeout(60, label=f"index_mmp_batch_{start_i}"):
            for smi in batch_smi:
                exact_bemis_murcko_scaffold(smi)
                single_cut_hussain_rea(smi)

    cohort_results: dict[str, Any] = {}
    all_forensic_entries: list[dict[str, Any]] = []

    for cname, do_svd, c_thr, nc_thr in COHORT_SPECS:
        sig_mod = (
            sigma_modality_map["Ki"]
            if cname.endswith("_Ki")
            else (sigma_modality_map["IC50"] if cname.endswith("_IC50") else 0.12)
        )
        with stage_timeout(60, label=f"solve_{cname}"):
            cres, fentries = analyze_cohort(
                cname=cname,
                raw_records=by_cohort[cname],
                assay_meta=assay_meta,
                forensic_full_desc=forensic_full_desc,
                sigma_modality=sig_mod,
                run_dense_svd=do_svd,
                cliff_thr=c_thr,
                noncliff_thr=nc_thr,
            )
            cohort_results[cname] = cres
            all_forensic_entries.extend(fentries)

    # Sort forensic catalog cleanly: verbatim duplicates + highest-curl collisions across all classes/cohorts
    all_forensic_entries.sort(
        key=lambda r: (
            0 if r["forensic_class"] == "unflagged_verbatim_duplicate_assay_pair" else 1,
            -r["max_abs_curl"],
            -r["shared_molecules"],
            r["cohort"],
        )
    )

    class_counts = Counter(e["forensic_class"] for e in all_forensic_entries)
    same_lr_meta_collision_cnt = sum(
        1
        for e in all_forensic_entries
        if e["forensic_class"] != "unflagged_verbatim_duplicate_assay_pair" and e["same_strict_lr2024_metadata"]
    )

    # Export forensic_collision_catalog.csv (all verbatim duplicates + top collisions across all cohorts/classes)
    # Keep CSV compact & complete: export ALL audited entries (let's check size: ~500 rows -> ~110 KB!)
    csv_fields = [
        "cohort",
        "forensic_class",
        "assay_1",
        "assay_2",
        "shared_molecules",
        "max_abs_curl",
        "z_curl",
        "cochran_q",
        "bh_fdr_q",
        "same_strict_lr2024_metadata",
        "assay_1_type_bao",
        "assay_2_type_bao",
        "variant_1",
        "variant_2",
        "src_1",
        "src_2",
        "doc_1",
        "doc_2",
        "forensic_note",
    ]
    with OUT_CATALOG_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in all_forensic_entries:
            out_r = {k: row[k] for k in csv_fields}
            out_r["bh_fdr_q"] = "" if row["bh_fdr_q"] is None else f"{row['bh_fdr_q']:.3e}"
            writer.writerow(out_r)

    catalog_json_payload = {
        "total_audited_entries": len(all_forensic_entries),
        "counts_by_forensic_class": dict(class_counts),
        "non_duplicate_collisions_leaking_through_strict_bao_type_variant_lock": same_lr_meta_collision_cnt,
        "entries": all_forensic_entries,
    }
    with OUT_CATALOG_JSON.open("w", encoding="utf-8") as f:
        json.dump(catalog_json_payload, f, indent=2, allow_nan=False)
        f.write("\n")

    # Global aggregates across all 14 cohorts & 12 ChEMBL cohorts
    chembl_keys = [k for k, _, _, _ in COHORT_SPECS if not k.startswith("Electrolyte_")]

    max_pyth_bip = max(c["invariants"]["bipartite_pythagorean_rel_err"] for c in cohort_results.values())
    max_w_pyth_bip = max(c["invariants"]["bipartite_w_pythagorean_rel_err"] for c in cohort_results.values())
    max_pyth_mmp = max(c["invariants"]["mmp_diff_graph_pythagorean_rel_err"] for c in cohort_results.values())
    max_orth = max(c["invariants"]["cut_cycle_orthogonality_rel_err"] for c in cohort_results.values())
    max_div = max(c["invariants"]["cycle_divergence_linf_err"] for c in cohort_results.values())
    max_w_div = max(c["invariants"]["w_cycle_divergence_linf_err"] for c in cohort_results.values())
    max_leak_proj = max(c["invariants"]["synthetic_offset_cycle_proj_leakage"] for c in cohort_results.values())
    max_w_leak_proj = max(c["invariants"]["synthetic_offset_w_cycle_proj_leakage"] for c in cohort_results.values())
    max_leak_4cyc = max(c["invariants"]["synthetic_offset_4cycle_leakage"] for c in cohort_results.values())
    max_svd_cb = max(c["solver_agreement"]["svd_vs_cycle_basis_max_diff"] for c in cohort_results.values())
    max_lsqr_cb = max(c["solver_agreement"]["lsqr_vs_cycle_basis_max_diff"] for c in cohort_results.values())
    max_w_lap_cb = max(c["solver_agreement"]["w_laplacian_vs_w_cycle_basis_max_diff"] for c in cohort_results.values())
    max_svd_tr_err = max(c["solver_agreement"]["svd_trace_betti1_abs_err"] for c in cohort_results.values())

    tot_chembl_xassay_pairs = sum(
        cohort_results[k]["cross_assay_mol_pair_topology"]["total_cross_assay_pairs"] for k in chembl_keys
    )
    tot_chembl_ass2_pairs = sum(
        cohort_results[k]["cross_assay_mol_pair_topology"]["total_cross_assay_pairs"]
        * cohort_results[k]["cross_assay_mol_pair_topology"]["assay_biconnected_total_pct"]
        / 100.0
        for k in chembl_keys
    )
    pooled_chembl_ass2_pct = 100.0 * tot_chembl_ass2_pairs / max(1, tot_chembl_xassay_pairs)

    tot_chembl_intra_xs = sum(
        cohort_results[k]["mmp_recovery"]["cross_scaffold_by_stratum"].get("intra_assay", 0) for k in chembl_keys
    )
    tot_chembl_unfilt_xs = sum(
        cohort_results[k]["mmp_recovery"]["cross_scaffold_by_stratum"].get("mol_biconnected", 0)
        + cohort_results[k]["mmp_recovery"]["cross_scaffold_by_stratum"].get("assay_biconnected", 0)
        for k in chembl_keys
    )
    tot_chembl_curl_xs = sum(
        cohort_results[k]["mmp_recovery"]["cross_scaffold_curl_verified_added"] for k in chembl_keys
    )
    pooled_chembl_unfilt_xs_ratio = (tot_chembl_intra_xs + tot_chembl_unfilt_xs) / max(1, tot_chembl_intra_xs)
    pooled_chembl_curl_xs_ratio = (tot_chembl_intra_xs + tot_chembl_curl_xs) / max(1, tot_chembl_intra_xs)

    def _pool_lpo(key_sub: str) -> dict[str, Any]:
        fc_r = sum(cohort_results[k]["false_cliff_lpo_test"][key_sub]["false_cliffs_raw"] for k in chembl_keys)
        fc_h = sum(cohort_results[k]["false_cliff_lpo_test"][key_sub]["false_cliffs_hodge"] for k in chembl_keys)
        n_ev = sum(cohort_results[k]["false_cliff_lpo_test"][key_sub]["n_evaluated_pairs"] for k in chembl_keys)
        n_nc = sum(cohort_results[k]["false_cliff_lpo_test"][key_sub]["n_ground_truth_noncliffs"] for k in chembl_keys)
        raw_mae_num = sum(
            cohort_results[k]["false_cliff_lpo_test"][key_sub]["raw_cross_assay_mae"]
            * cohort_results[k]["false_cliff_lpo_test"][key_sub]["n_evaluated_pairs"]
            for k in chembl_keys
        )
        est_mae_num = sum(
            cohort_results[k]["false_cliff_lpo_test"][key_sub]["hodge_cut_mae"]
            * cohort_results[k]["false_cliff_lpo_test"][key_sub]["n_evaluated_pairs"]
            for k in chembl_keys
        )
        return {
            "n_evaluated_pairs": n_ev,
            "n_ground_truth_noncliffs": n_nc,
            "false_cliffs_raw": fc_r,
            "false_cliffs_hodge": fc_h,
            "false_cliff_strip_pct": round(100.0 * (1.0 - fc_h / max(1, fc_r)), 2),
            "weighted_raw_mae": round(raw_mae_num / max(1, n_ev), 4),
            "weighted_hodge_mae": round(est_mae_num / max(1, n_ev), 4),
        }

    pooled_lpo_unfilt = _pool_lpo("unfiltered_all_cyclic")
    pooled_lpo_curl = _pool_lpo("curl_gated_low_curl")
    pooled_lpo_w = _pool_lpo("heteroscedastic_curl_gated_w")

    elapsed = time.perf_counter() - t0

    solve_payload = {
        "stream_id": "ws_08_hodge_curl_chembl_curation",
        "stage": "02_solve",
        "elapsed_seconds": round(elapsed, 3),
        "python_env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "rdkit": rdkit.__version__,
        },
        "dataset_provenance": {
            "chembl_release": "ChEMBL_37",
            "n_target_families": 6,
            "n_chembl_cohorts": 12,
            "n_electrolyte_cohorts": 2,
            "n_total_cohorts": 14,
            "chembl_raw_quantitative_rows": n_raw_chembl,
            "chembl_potential_duplicates_excluded": n_pot_dup_excluded,
            "chembl_retained_rows": n_raw_chembl - n_pot_dup_excluded,
            "activities_tsv_sha256": sha256_file(ACT_TSV),
            "assays_tsv_sha256": sha256_file(ASSAY_TSV),
            "electrolyte_ce_sha256": sha256_file(ELEC_CE_CSV),
            "electrolyte_cond_sha256": sha256_file(ELEC_COND_CSV),
            "modality_intra_assay_sd_baselines": {k: round(v, 4) for k, v in sigma_modality_map.items()},
        },
        "global_invariants": {
            "max_bipartite_pythagorean_rel_err": max_pyth_bip,
            "max_bipartite_w_pythagorean_rel_err": max_w_pyth_bip,
            "max_mmp_diff_graph_pythagorean_rel_err": max_pyth_mmp,
            "max_cut_cycle_orthogonality_rel_err": max_orth,
            "max_cycle_divergence_linf_err": max_div,
            "max_w_cycle_divergence_linf_err": max_w_div,
            "max_synthetic_offset_cycle_proj_leakage": max_leak_proj,
            "max_synthetic_offset_w_cycle_proj_leakage": max_w_leak_proj,
            "max_synthetic_offset_4cycle_leakage": max_leak_4cyc,
            "max_svd_vs_cycle_basis_diff": max_svd_cb,
            "max_lsqr_vs_cycle_basis_diff": max_lsqr_cb,
            "max_w_laplacian_vs_w_cycle_basis_diff": max_w_lap_cb,
            "max_svd_trace_betti1_abs_err": max_svd_tr_err,
        },
        "pooled_12_chembl_summary": {
            "total_unique_standardized_observations": sum(cohort_results[k]["n_observations"] for k in chembl_keys),
            "total_cross_assay_mol_pairs": tot_chembl_xassay_pairs,
            "assay_biconnected_pair_pct": round(pooled_chembl_ass2_pct, 4),
            "total_single_anchor_b1_zero_bridges": sum(
                cohort_results[k]["n_single_anchor_bridges"] for k in chembl_keys
            ),
            "total_multi_anchor_cyclic_assay_pairs": sum(
                cohort_results[k]["n_multi_anchor_assay_pairs"] for k in chembl_keys
            ),
            "intra_assay_cross_scaffold_mmps": tot_chembl_intra_xs,
            "unfiltered_cycle_cross_scaffold_gain_ratio": round(pooled_chembl_unfilt_xs_ratio, 4),
            "curl_verified_cross_scaffold_gain_ratio": round(pooled_chembl_curl_xs_ratio, 4),
            "curl_verified_cross_scaffold_mmps_added": tot_chembl_curl_xs,
            "lpo_unfiltered_p_cut": pooled_lpo_unfilt,
            "lpo_curl_gated_p_cut": pooled_lpo_curl,
            "lpo_heteroscedastic_curl_gated_p_cut_w": pooled_lpo_w,
        },
        "forensic_collision_summary": {
            "total_catalog_entries": len(all_forensic_entries),
            "counts_by_forensic_class": dict(class_counts),
            "non_duplicate_collisions_with_identical_bao_type_variant": same_lr_meta_collision_cnt,
        },
        "cohorts": cohort_results,
    }

    with OUT_SOLVE_JSON.open("w", encoding="utf-8") as f:
        json.dump(solve_payload, f, indent=2, allow_nan=False)
        f.write("\n")

    print(
        f"[02_solve] PASS in {elapsed:.2f}s | 14 cohorts | "
        f"xScaf_gain={pooled_chembl_curl_xs_ratio:.4f}x (ass2={pooled_chembl_ass2_pct:.2f}%) | "
        f"LPO_strip: unfilt={pooled_lpo_unfilt['false_cliff_strip_pct']:.2f}% -> "
        f"curl={pooled_lpo_curl['false_cliff_strip_pct']:.2f}% -> "
        f"W_curl={pooled_lpo_w['false_cliff_strip_pct']:.2f}% | "
        f"forensic={dict(class_counts)}"
    )


if __name__ == "__main__":
    main()
