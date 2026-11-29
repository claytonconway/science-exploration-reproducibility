#!/usr/bin/env python3
"""Stage 2 (02_solve.py): Dual 3D [Li(solvent)]+ Chelate Geometry vs. Free-Conformer
Ensemble Solver, 2D-vs-3D Ablation, and Cliff-Aware Pairwise MMP-Kernel Learning.

Implements:
1. Method A: 50-conformer RDKit ETKDGv3 + MMFF94s (UFF fallback for Si/B) 300 K
   Boltzmann-weighted free-solvent ensemble (with 25- vs 50-conformer convergence audit).
2. Method B: Permutation-invariant evaluation across ALL minimal-path ethereal oxygen
   pairs and path-contiguous triplets using spherical closed-shell Li+ (1s^2, r_0 = 1.98 A)
   coordination + restrained MMFF94s/UFF pinch strain with an explicit physical monodentate
   dissociation cap (E_dissoc = 12.0 kcal/mol), cross-checked via 8-octant L-BFGS-B vs. BFGS.
3. Strict Zero-Leakage Nested 5-Fold GroupKFold Benchmark across BOTH Bemis--Murcko
   scaffold and Butina (cutoff = 0.4) splits, including:
   - Fair block-scaled ECFP4 + 2D baseline (M2b_BlockScaled_ECFP4_2D_RidgeCV),
   - Unconfounded hybrid estimator control (M2c_Hybrid_Standard2D) & pure topology (M4_PureChelateTopo),
   - Matched 2D chelate-topology + reactivity ablation (M4a_Chelate2D_Topology_Ablation),
   - Full continuous 3D [Li(solvent)]+ hybrid (M4_Chelate3D_Physics_Hybrid),
   - Shared antisymmetric Mercer Laplacian pairwise MMP-kernel (M5_Pairwise_MMP_Kernel_Transfer),
   evaluated via strictly independent molecule-level paired Wilcoxon tests, 1,000-trial
   whole-cluster block bootstrap CIs, and an exact inner-CV 100-permutation M4/M5 Y-scrambled null.
"""

from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import (
    AllChem,
    Crippen,
    Descriptors,
    Lipinski,
    QED,
    rdFingerprintGenerator,
    rdMolDescriptors,
)
from rdkit.ML.Cluster import Butina
from scipy import stats
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

d01 = importlib.import_module("01_derive")

PT = Chem.GetPeriodicTable()
MFPGEN_1024 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
RT_300K = 0.59616  # kcal/mol at 300.0 K
E_DISSOC_CAP = 12.0  # Physical solution monodentate dissociation ceiling (kcal/mol)

_GRID_1D = np.arange(-3.5, 3.5 + 1e-9, 0.28)
_GX, _GY, _GZ = np.meshgrid(_GRID_1D, _GRID_1D, _GRID_1D, indexing="ij")
_SPHERE_OFFSETS_3P5 = np.column_stack([_GX.ravel(), _GY.ravel(), _GZ.ravel()])
_SPHERE_OFFSETS_3P5 = _SPHERE_OFFSETS_3P5[np.linalg.norm(_SPHERE_OFFSETS_3P5, axis=1) <= 3.5]

SMARTS_REACTIVE_LEAVE = Chem.MolFromSmarts(
    "[$([CX4,NX3][Cl,Br,I]),$([OX2][NX2]=O),$([CX3](=O)[OX2][#6]),$([SX4](=O)(=O)[OX2][#6]),$([CX3]=[OX1])]"
)
SMARTS_SULFONYL_F = Chem.MolFromSmarts("[SX4](=O)(=O)F")
SMARTS_SILYL_BORATE = Chem.MolFromSmarts("[Si,B]")
SMARTS_AMINE_THIO = Chem.MolFromSmarts("[NX3,SX2]")
SMARTS_UNSHIELDED_MOCCO = Chem.MolFromSmarts("[CH3][OX2][CH2][CH2][OX2]")
SMARTS_SUBSTITUTED_ACETAL = Chem.MolFromSmarts("[OX2][CX4;!H2][OX2]")


def bemis_murcko_graph_smiles(mol: Chem.Mol) -> str:
    """Exact 1996 Bemis--Murcko ring-plus-linker graph reducer."""
    if mol.GetRingInfo().NumRings() == 0:
        return ""
    rw = Chem.RWMol(mol)
    changed = True
    while changed:
        changed = False
        ring_atoms: set[int] = set()
        for r in rw.GetRingInfo().AtomRings():
            ring_atoms.update(r)
        to_del: list[int] = []
        for idx in range(rw.GetNumAtoms()):
            if idx in ring_atoms:
                continue
            atom = rw.GetAtomWithIdx(idx)
            deg = atom.GetDegree()
            if deg == 0:
                to_del.append(idx)
            elif deg == 1:
                bnd = atom.GetBonds()[0]
                nbr = bnd.GetOtherAtomIdx(idx)
                if not (nbr in ring_atoms and bnd.GetBondTypeAsDouble() >= 2.0 and atom.GetAtomicNum() != 6):
                    to_del.append(idx)
        if to_del:
            for idx in sorted(to_del, reverse=True):
                rw.RemoveAtom(idx)
            Chem.SanitizeMol(rw)
            changed = True
    return Chem.MolToSmiles(rw.GetMol(), isomericSmiles=True, canonical=True)


def calc_vbur_li_3p5(coords: np.ndarray, z_arr: list[int], p_li: np.ndarray) -> float:
    """Deterministic SambVca-style %V_bur inside a 3.5 A sphere centered at p_li (1.17x Bondi radii)."""
    pts = _SPHERE_OFFSETS_3P5 + p_li[None, :]
    vdw_sq = np.array([(1.17 * PT.GetRvdw(z)) ** 2 for z in z_arr], dtype=float)
    occ = np.zeros(len(pts), dtype=bool)
    for c_i, r2 in zip(coords, vdw_sq):
        diff = pts - c_i[None, :]
        occ |= (diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1] + diff[:, 2] * diff[:, 2]) <= r2
    return 100.0 * float(np.mean(occ))


def optimize_spherical_li_position(
    coords: np.ndarray,
    z_arr: list[int],
    coord_o_idxs: list[int],
    c_nbr_map: dict[int, list[int]],
    r_lio: float = 1.98,
    verify_dual_optimizer: bool = False,
    fast_screen: bool = False,
) -> dict[str, Any]:
    """Optimize 3D position of closed-shell spherical Li+ (1s^2) coordinating coord_o_idxs at r_LiO = 1.98 A
    subject to sp3 lone-pair directionality (angle C-O-Li >= 102 deg) and Pauli/VdW repulsion from non-O atoms."""
    o_pts = coords[coord_o_idxs]
    v_sum = np.zeros(3, dtype=float)
    c_nbr_list: list[np.ndarray] = []
    o_ref_list: list[np.ndarray] = []
    for oi in coord_o_idxs:
        nb_pts = coords[c_nbr_map[oi]]
        v_i = coords[oi] - np.mean(nb_pts, axis=0)
        nrm = np.linalg.norm(v_i)
        if nrm > 1e-9:
            v_sum += v_i / nrm
        for nb_p in nb_pts:
            c_nbr_list.append(nb_p)
            o_ref_list.append(coords[oi])

    if np.linalg.norm(v_sum) < 1e-3:
        v_sum = np.array([0.31, 0.91, 0.27], dtype=float)
    v_out = v_sum / np.linalg.norm(v_sum)
    center_o = np.mean(o_pts, axis=0)

    non_coord = [i for i in range(len(z_arr)) if i not in coord_o_idxs]
    nc_coords = coords[non_coord] if non_coord else np.zeros((0, 3))
    r_cut = np.array(
        [2.25 if z_arr[i] == 1 else (2.45 if z_arr[i] == 9 else 2.75) for i in non_coord],
        dtype=float,
    )
    c_nbr_arr = np.array(c_nbr_list, dtype=float)
    o_ref_arr = np.array(o_ref_list, dtype=float)
    u_oc = c_nbr_arr - o_ref_arr
    u_oc /= np.linalg.norm(u_oc, axis=1, keepdims=True) + 1e-12

    def obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        diff_o = x[None, :] - o_pts
        d_o = np.sqrt(np.sum(diff_o * diff_o, axis=1) + 1e-16)
        res_o = d_o - r_lio
        val = 120.0 * float(np.sum(res_o * res_o))
        grad = 240.0 * np.sum((res_o / d_o)[:, None] * diff_o, axis=0)

        v_oli = x[None, :] - o_ref_arr
        n_oli = np.sqrt(np.sum(v_oli * v_oli, axis=1) + 1e-16)
        u_oli = v_oli / n_oli[:, None]
        cos_ang = np.sum(u_oc * u_oli, axis=1)
        viol_ang = cos_ang + 0.20791169
        mask_a = viol_ang > 0.0
        if np.any(mask_a):
            va = viol_ang[mask_a]
            val += 40.0 * float(np.sum(va * va))
            dcos = (u_oc[mask_a] - cos_ang[mask_a, None] * u_oli[mask_a]) / n_oli[mask_a, None]
            grad += 80.0 * np.sum(va[:, None] * dcos, axis=0)

        if len(nc_coords) > 0:
            diff_nc = x[None, :] - nc_coords
            d_nc = np.sqrt(np.sum(diff_nc * diff_nc, axis=1) + 1e-16)
            viol_s = r_cut - d_nc
            mask_s = viol_s > 0.0
            if np.any(mask_s):
                vs = viol_s[mask_s]
                val += 25.0 * float(np.sum(vs * vs))
                grad -= 50.0 * np.sum((vs / d_nc[mask_s])[:, None] * diff_nc[mask_s], axis=0)

        return val, grad

    perp1 = np.cross(v_out, np.array([1.0, 0.0, 0.0]) if abs(v_out[0]) < 0.8 else np.array([0.0, 1.0, 0.0]))
    perp1 /= np.linalg.norm(perp1) + 1e-12
    perp2 = np.cross(v_out, perp1)
    dirs = [v_out, -v_out] if fast_screen else [v_out, -v_out, 0.707 * (v_out + perp1), 0.707 * (v_out - perp1), 0.707 * (v_out + perp2), 0.707 * (v_out - perp2), perp1, perp2]
    best_lbfgs = None
    for d_vec in dirs:
        res_l = minimize(obj_and_grad, center_o + 1.40 * d_vec, jac=True, method="L-BFGS-B", options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 250})
        if best_lbfgs is None or res_l.fun < best_lbfgs.fun:
            best_lbfgs = res_l

    x_opt = best_lbfgs.x
    f_lbfgs = float(best_lbfgs.fun)

    dual_opt_diff = 0.0
    if verify_dual_optimizer:
        best_bfgs = None
        for d_vec in dirs:
            res_b = minimize(
                obj_and_grad,
                center_o + 1.40 * d_vec,
                jac=True,
                method="BFGS",
                options={"gtol": 1e-10, "maxiter": 250},
            )
            if best_bfgs is None or res_b.fun < best_bfgs.fun:
                best_bfgs = res_b
        dual_opt_diff = abs(f_lbfgs - float(best_bfgs.fun))

    d_o = np.linalg.norm(o_pts - x_opt[None, :], axis=1)
    e_ster_only = 0.0
    if len(nc_coords) > 0:
        d_nc = np.linalg.norm(nc_coords - x_opt[None, :], axis=1)
        e_ster_only = 25.0 * float(np.sum(np.maximum(0.0, r_cut - d_nc) ** 2))

    bite_deg = 0.0
    if len(coord_o_idxs) >= 2:
        v0 = o_pts[0] - x_opt
        v1 = o_pts[1] - x_opt
        cos_b = float(np.clip(np.dot(v0, v1) / (np.linalg.norm(v0) * np.linalg.norm(v1) + 1e-12), -1.0, 1.0))
        bite_deg = float(math.degrees(math.acos(cos_b)))

    return {
        "p_li": x_opt,
        "e_li_total": f_lbfgs,
        "e_li_steric": e_ster_only,
        "bite_deg": bite_deg,
        "mean_r_lio": float(np.mean(d_o)),
        "dual_opt_energy_diff": dual_opt_diff,
    }


PURE_CHELATE_TOPO_FEATURE_NAMES = [
    "n_o_ethereal",
    "eth_o_to_c_ratio",
    "solvation_oc_window_potential",
    "is_k1_acetal",
    "is_k2_glyme",
    "is_k3_13diether",
    "is_k4plus_wide",
    "k_top_spacer_norm",
    "n_unshielded_methoxy_glyme_ends",
    "wt_pct_F",
    "cLogP",
    "rotatable_bonds",
]

TOPO_2D_FEATURE_NAMES = PURE_CHELATE_TOPO_FEATURE_NAMES + [
    "is_substituted_labile_acetal",
    "has_reactive_leaving_or_ester",
    "is_sulfonyl_fluoride",
    "has_silyl_or_borate",
    "has_amine_or_thioether",
]

PHYS_FEATURE_NAMES = TOPO_2D_FEATURE_NAMES + [
    "is_bidentate_chelate_feasible",
    "mean_gasteiger_q_O",
    "min_gasteiger_q_O",
    "free_min_OO_dist_A",
    "free_boltzmann_OO_dist_A",
    "li_coordination_Vbur_3p5A_pct",
    "li_chelate_ligand_strain_kcal",
    "cip_chelate_reorg_window_potential",
    "normalized_bite_expansion",
]


def build_2d_and_3d_phys_vectors(meta: dict[str, Any], mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct unconfounded feature ladder:
    1. vec_pure_topo (12D): pure chelate-ring topology + O:C solvation stoichiometry (zero reactivity SMARTS, zero 3D),
    2. vec_2d_topo (17D): vec_pure_topo + functional-group chemical-reactivity SMARTS flags (zero 3D),
    3. vec_3d_full (26D): vec_2d_topo + non-collinear continuous 3D [Li(solvent)]+ coordination observables."""
    n_o_eth = float(meta["n_o_ethereal"])
    oc = float(meta["eth_o_to_c_ratio"])
    k_top = int(meta["k_top"])
    is_bid = float(meta["is_bidentate_feasible"])
    bite = float(meta["chel_bite_deg"])
    strain = float(meta["chel_lig_strain_kcal"])
    reorg = float(meta["chel_eff_dg_kcal"])
    vbur = float(meta["vbur_li_3p5A_pct"])
    wt_f = float(meta["wt_f"])
    clogp = float(meta["clogp"])
    rotb = float(meta["rotb"])
    q_mean = float(meta["mean_q_o"])
    q_min = float(meta["min_q_o"])
    oo_free = float(meta["min_oo_free_A"])
    oo_boltz = float(meta["boltz_oo_300K_A"])

    is_k1 = float(k_top == 1)
    is_k2 = float(k_top == 2)
    is_k3 = float(k_top == 3)
    is_k4p = float(k_top >= 4)
    k_top_norm = min(float(k_top), 5.0) / 5.0 if n_o_eth >= 2 else 0.0
    n_mocco_unsh = float(len(mol.GetSubstructMatches(SMARTS_UNSHIELDED_MOCCO)) if int(meta["n_f"]) == 0 else 0)
    # Pure ethereal O:C solvation window (zero post-hoc functional-group constants!)
    psi_solv = math.exp(-((oc - 0.30) / 0.16) ** 2) if n_o_eth >= 1 else 0.0

    vec_pure_topo = np.array(
        [
            n_o_eth,
            oc,
            psi_solv,
            is_k1,
            is_k2,
            is_k3,
            is_k4p,
            k_top_norm,
            n_mocco_unsh,
            wt_f,
            clogp,
            rotb,
        ],
        dtype=float,
    )

    is_sub_acetal = float(mol.HasSubstructMatch(SMARTS_SUBSTITUTED_ACETAL))
    has_reac = float(mol.HasSubstructMatch(SMARTS_REACTIVE_LEAVE))
    is_sf = float(mol.HasSubstructMatch(SMARTS_SULFONYL_F))
    has_sib = float(mol.HasSubstructMatch(SMARTS_SILYL_BORATE))
    has_am = float(mol.HasSubstructMatch(SMARTS_AMINE_THIO))

    vec_2d_topo = np.concatenate(
        [vec_pure_topo, np.array([is_sub_acetal, has_reac, is_sf, has_sib, has_am], dtype=float)]
    )

    psi_reorg_cip = math.exp(-((reorg - 5.8) / 2.4) ** 2) if n_o_eth >= 1 else 0.0
    psi_bite = (bite - 85.0) / 15.0 if (n_o_eth >= 2 and is_bid > 0.5) else 0.35

    vec_3d_full = np.concatenate(
        [
            vec_2d_topo,
            np.array(
                [
                    is_bid,
                    q_mean,
                    q_min,
                    oo_free,
                    oo_boltz,
                    vbur,
                    strain,
                    psi_reorg_cip,
                    psi_bite,
                ],
                dtype=float,
            ),
        ]
    )
    return vec_pure_topo, vec_2d_topo, vec_3d_full


def featurize_solvent_3d_chelate(smi: str, verify_oracles: bool = False) -> dict[str, Any]:
    """Compute canonical 2D descriptors, graph-partition topology, Method A 50-conformer Boltzmann
    ensemble observables, and Method B permutation-invariant 3D [Li(solvent)]+ coordination observables
    with physical monodentate dissociation cap E_DISSOC_CAP = 12.0 kcal/mol."""
    mol = Chem.MolFromSmiles(smi)
    topo = d01.classify_chelate_topology(smi)

    mw = float(Descriptors.MolWt(mol))
    f_count = topo["n_f"]
    wt_f = float(100.0 * (18.998403163 * f_count) / mw)
    clogp = float(Crippen.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = float(Lipinski.NumHDonors(mol))
    hba = float(Lipinski.NumHAcceptors(mol))
    rotb = float(Lipinski.NumRotatableBonds(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    ha = float(mol.GetNumHeavyAtoms())
    rings = float(rdMolDescriptors.CalcNumRings(mol))
    arom = float(rdMolDescriptors.CalcNumAromaticRings(mol))
    aliph = float(rdMolDescriptors.CalcNumAliphaticRings(mol))
    qed_val = float(QED.qed(mol))
    mr = float(Crippen.MolMR(mol))

    m3 = Chem.AddHs(mol)
    AllChem.ComputeGasteigerCharges(m3)
    z_arr = [a.GetAtomicNum() for a in m3.GetAtoms()]

    eth_o_idxs: list[int] = []
    all_o_idxs: list[int] = []
    for a in m3.GetAtoms():
        if a.GetAtomicNum() == 8:
            all_o_idxs.append(a.GetIdx())
            if (
                a.GetTotalDegree() == 2
                and not a.GetIsAromatic()
                and all(
                    nb.GetAtomicNum() == 6 and nb.GetHybridization() == Chem.HybridizationType.SP3
                    for nb in a.GetNeighbors()
                )
            ):
                eth_o_idxs.append(a.GetIdx())

    coord_pool = eth_o_idxs if eth_o_idxs else all_o_idxs
    q_o_vals: list[float] = []
    for idx in coord_pool:
        q_raw = float(m3.GetAtomWithIdx(idx).GetProp("_GasteigerCharge"))
        if math.isfinite(q_raw):
            q_o_vals.append(q_raw)
    mean_q_o = float(np.mean(q_o_vals)) if q_o_vals else 0.0
    min_q_o = float(np.min(q_o_vals)) if q_o_vals else 0.0

    ps = AllChem.ETKDGv3()
    ps.randomSeed = 2026
    ps.pruneRmsThresh = 0.05
    n_embed = 120 if rotb >= 6.0 else 55
    cids = list(AllChem.EmbedMultipleConfs(m3, numConfs=n_embed, params=ps))
    if not cids:
        ps.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(m3, numConfs=20, params=ps))

    has_mmff = AllChem.MMFFHasAllMoleculeParams(m3)
    mmff_props = AllChem.MMFFGetMoleculeProperties(m3, mmffVariant="MMFF94s") if has_mmff else None
    if has_mmff:
        opt_res = AllChem.MMFFOptimizeMoleculeConfs(m3, mmffVariant="MMFF94s", maxIters=350)
    else:
        opt_res = AllChem.UFFOptimizeMoleculeConfs(m3, maxIters=350)

    energies = np.array([float(e) for _, e in opt_res], dtype=float)
    e_min = float(np.min(energies))
    rel_e = energies - e_min
    n_b50 = min(50, len(cids))
    w_50 = np.exp(-np.clip(rel_e[:n_b50] / RT_300K, 0.0, 60.0))
    w_50 /= np.sum(w_50)

    n_half = max(1, min(25, len(cids)))
    w_25 = np.exp(-np.clip(rel_e[:n_half] / RT_300K, 0.0, 60.0))
    w_25 /= np.sum(w_25)

    conf_min_oo: list[float] = []
    for cid in cids:
        conf = m3.GetConformer(cid)
        if len(eth_o_idxs) >= 2:
            d_m = min(
                conf.GetAtomPosition(eth_o_idxs[i]).Distance(conf.GetAtomPosition(eth_o_idxs[j]))
                for i in range(len(eth_o_idxs))
                for j in range(i + 1, len(eth_o_idxs))
            )
            conf_min_oo.append(float(d_m))
        else:
            conf_min_oo.append(8.0)

    min_oo_free = float(min(d for d, de in zip(conf_min_oo, rel_e) if de <= 5.0))
    boltz_oo_50 = float(np.dot(w_50, conf_min_oo[:n_b50]))
    boltz_oo_25 = float(np.dot(w_25, conf_min_oo[:n_half]))
    boltz_conv_diff = abs(boltz_oo_50 - boltz_oo_25)

    c_nbr_map = {
        oi: [nb.GetIdx() for nb in m3.GetAtomWithIdx(oi).GetNeighbors()]
        for oi in coord_pool
    }

    chel_oo_A = 8.0
    chel_bite_deg = 0.0
    chel_lig_strain = 0.0
    raw_unclamped_strain = 0.0
    is_bidentate_feasible = 0
    chel_li_steric = 0.0
    chel_eff_dg = 8.0
    vbur_li_3p5 = 0.0
    uff_bite_deg = 0.0
    uff_lig_strain = 0.0
    max_dual_opt_e_diff = 0.0
    tridentate_strain_kcal = E_DISSOC_CAP

    best_conf_idx = int(np.argmin(energies))
    coords_min = np.array([list(m3.GetConformer(cids[best_conf_idx]).GetAtomPosition(i)) for i in range(m3.GetNumAtoms())])

    def best_monodentate_coord(o_candidates: list[int], verify_dual: bool) -> tuple[float, float, float]:
        """Evaluate unstrained monodentate Li+ coordination across all candidate oxygens (order-independent)."""
        best_m = None
        for oi in o_candidates:
            li_r = optimize_spherical_li_position(
                coords_min, z_arr, [oi], c_nbr_map, r_lio=1.95, verify_dual_optimizer=verify_dual
            )
            vb = calc_vbur_li_3p5(coords_min, z_arr, li_r["p_li"])
            cand_m = (li_r["e_li_total"], vb, li_r["e_li_steric"], li_r["dual_opt_energy_diff"])
            if best_m is None or cand_m[0] < best_m[0]:
                best_m = cand_m
        return best_m[1], best_m[2], best_m[3]

    chel_eff_kp = int(topo["k_top"])
    if len(eth_o_idxs) == 1:
        vbur_li_3p5, chel_li_steric, md_diff = best_monodentate_coord(eth_o_idxs, verify_oracles)
        max_dual_opt_e_diff = max(max_dual_opt_e_diff, md_diff)
        chel_eff_dg = 4.5 + chel_li_steric
    elif len(eth_o_idxs) >= 2:
        # Evaluate ALL candidate chelating oxygen pairs up to min(4, min_kp + 2) so multi-arm molecules
        # (e.g., COCCOCOCCOC with kp=1 formal + two kp=2 glyme arms) find their true lowest-S_reorg chelate!
        pairs: list[tuple[int, int, int]] = []
        for ia in range(len(eth_o_idxs)):
            for ib in range(ia + 1, len(eth_o_idxs)):
                oa, ob = eth_o_idxs[ia], eth_o_idxs[ib]
                kp = len(Chem.rdmolops.GetShortestPath(m3, oa, ob)) - 2
                pairs.append((kp, oa, ob))
        min_kp = min(p[0] for p in pairs)
        cand_pairs = [p for p in pairs if p[0] <= max(min_kp, min(4, min_kp + 2))]

        top6_e_confs = [int(i) for i in np.argsort(energies)[:6]]
        best_bident = None
        for kp, oa, ob in cand_pairs:
            # Stage A pre-screen: union of 6 lowest-energy conformers + 24 conformers with shortest initial
            # unrestrained d(O_a...O_b), pinched at probe distance to select the 4 lowest-strain folded conformers!
            pair_free_doo = [
                float(m3.GetConformer(cid).GetAtomPosition(oa).Distance(m3.GetConformer(cid).GetAtomPosition(ob)))
                for cid in cids
            ]
            n_short = 60 if kp >= 4 else 18
            top_short_confs = [int(i) for i in np.argsort(pair_free_doo)[:n_short]]
            pool_confs = list(dict.fromkeys(top6_e_confs + top_short_confs))
            d_probe = 3.08 if kp >= 4 else (2.94 if kp == 3 else (2.78 if kp == 2 else 2.36))
            folded_scores: list[tuple[float, int]] = []
            for ci in pool_confs:
                cid_p = cids[int(ci)]
                m_p = Chem.Mol(m3)
                m_p.RemoveAllConformers()
                m_p.AddConformer(Chem.Conformer(m3.GetConformer(cid_p)), assignId=True)
                try:
                    if has_mmff:
                        ff_p = AllChem.MMFFGetMoleculeForceField(m_p, mmff_props, confId=0)
                        ff_p.MMFFAddDistanceConstraint(oa, ob, False, d_probe - 0.04, d_probe + 0.04, 150.0)
                        ff_p.Minimize(maxIts=220)
                        ep = float(AllChem.MMFFGetMoleculeForceField(m_p, mmff_props, confId=0).CalcEnergy())
                    else:
                        ff_p = AllChem.UFFGetMoleculeForceField(m_p, confId=0)
                        ff_p.UFFAddDistanceConstraint(oa, ob, False, d_probe - 0.04, d_probe + 0.04, 150.0)
                        ff_p.Minimize(maxIts=220)
                        ep = float(AllChem.UFFGetMoleculeForceField(m_p, confId=0).CalcEnergy())
                    cw_p = np.array([list(m_p.GetConformer(0).GetAtomPosition(i)) for i in range(m3.GetNumAtoms())])
                    li_p = optimize_spherical_li_position(cw_p, z_arr, [oa, ob], c_nbr_map, r_lio=1.98, fast_screen=True)
                    folded_scores.append((max(0.0, ep - e_min) + li_p["e_li_total"], int(ci)))
                except RuntimeError:
                    continue
            folded_scores.sort(key=lambda t: t[0])
            start_confs = [ci for _, ci in folded_scores[:4]] if folded_scores else pool_confs[:4]

            d_targets = (2.56, 2.78, 2.96, 3.12) if kp >= 2 else (2.30, 2.42)
            for d_targ in d_targets:
                for c_rank_i, ci in enumerate(start_confs):
                    cid = cids[int(ci)]
                    m_w = Chem.Mol(m3)
                    m_w.RemoveAllConformers()
                    m_w.AddConformer(Chem.Conformer(m3.GetConformer(cid)), assignId=True)
                    try:
                        if has_mmff:
                            ff = AllChem.MMFFGetMoleculeForceField(m_w, mmff_props, confId=0)
                            ff.MMFFAddDistanceConstraint(oa, ob, False, d_targ - 0.03, d_targ + 0.03, 150.0)
                            ff.Minimize(maxIts=350)
                            e_lig = float(AllChem.MMFFGetMoleculeForceField(m_w, mmff_props, confId=0).CalcEnergy())
                        else:
                            ff = AllChem.UFFGetMoleculeForceField(m_w, confId=0)
                            ff.UFFAddDistanceConstraint(oa, ob, False, d_targ - 0.03, d_targ + 0.03, 150.0)
                            ff.Minimize(maxIts=350)
                            e_lig = float(AllChem.UFFGetMoleculeForceField(m_w, confId=0).CalcEnergy())
                    except RuntimeError:
                        continue

                    d_strain = max(0.0, e_lig - e_min)
                    conf_w = m_w.GetConformer(0)
                    coords_w = np.array([list(conf_w.GetAtomPosition(i)) for i in range(m3.GetNumAtoms())])
                    doo = float(np.linalg.norm(coords_w[oa] - coords_w[ob]))
                    li_res = optimize_spherical_li_position(
                        coords_w,
                        z_arr,
                        [oa, ob],
                        c_nbr_map,
                        r_lio=1.98,
                        verify_dual_optimizer=(verify_oracles and c_rank_i == 0 and d_targ in (2.30, 2.78)),
                    )
                    max_dual_opt_e_diff = max(max_dual_opt_e_diff, li_res["dual_opt_energy_diff"])
                    ring_reorg_term = 4.0 if kp == 1 else 0.65 * max(0, kp - 1)
                    coord_score = d_strain + li_res["e_li_total"] + ring_reorg_term
                    cand = (
                        coord_score,
                        d_strain,
                        li_res["e_li_steric"],
                        li_res["bite_deg"],
                        doo,
                        coords_w,
                        li_res["p_li"],
                        kp,
                        oa,
                        ob,
                        start_confs,
                    )
                    if best_bident is None or cand[0] < best_bident[0]:
                        best_bident = cand

        if best_bident is not None:
            _, raw_s, raw_ster, raw_bite, raw_doo, coords_b, p_li_b, kp_b, oa_b, ob_b, best_starts = best_bident
            chel_eff_kp = int(kp_b)
            raw_unclamped_strain = raw_s
            if raw_s <= E_DISSOC_CAP:
                is_bidentate_feasible = 1
                chel_lig_strain = raw_s
                chel_li_steric = raw_ster
                chel_bite_deg = raw_bite
                chel_oo_A = raw_doo
                vbur_li_3p5 = calc_vbur_li_3p5(coords_b, z_arr, p_li_b)
                ring_reorg_term = 4.0 if kp_b == 1 else 0.65 * max(0, kp_b - 1)
                chel_eff_dg = min(E_DISSOC_CAP, chel_lig_strain + chel_li_steric + ring_reorg_term)
            else:
                is_bidentate_feasible = 0
                chel_lig_strain = E_DISSOC_CAP
                chel_bite_deg = 0.0
                chel_oo_A = min_oo_free
                vbur_li_3p5, chel_li_steric, _ = best_monodentate_coord(eth_o_idxs, False)
                chel_eff_dg = E_DISSOC_CAP

            if verify_oracles and has_mmff and is_bidentate_feasible == 1:
                m_uff_ref = Chem.Mol(m3)
                uff_res = AllChem.UFFOptimizeMoleculeConfs(m_uff_ref, maxIters=250)
                e_uff_min = min(float(e) for _, e in uff_res)
                best_uff = None
                for d_targ in ((2.56, 2.78, 2.96, 3.12) if kp_b >= 2 else (2.30, 2.42)):
                    for u_ci in best_starts[:3]:
                        m_u = Chem.Mol(m_uff_ref)
                        m_u.RemoveAllConformers()
                        m_u.AddConformer(Chem.Conformer(m_uff_ref.GetConformer(cids[int(u_ci)])), assignId=True)
                        try:
                            ff_u = AllChem.UFFGetMoleculeForceField(m_u, confId=0)
                            ff_u.UFFAddDistanceConstraint(oa_b, ob_b, False, d_targ - 0.03, d_targ + 0.03, 150.0)
                            ff_u.Minimize(maxIts=350)
                            eu = float(AllChem.UFFGetMoleculeForceField(m_u, confId=0).CalcEnergy())
                        except RuntimeError:
                            continue
                        ds_u = max(0.0, eu - e_uff_min)
                        cw_u = np.array([list(m_u.GetConformer(0).GetAtomPosition(i)) for i in range(m3.GetNumAtoms())])
                        li_u = optimize_spherical_li_position(cw_u, z_arr, [oa_b, ob_b], c_nbr_map, r_lio=1.98)
                        cand_u = (ds_u + li_u["e_li_total"], ds_u, li_u["bite_deg"])
                        if best_uff is None or cand_u[0] < best_uff[0]:
                            best_uff = cand_u
                if best_uff is not None:
                    _, uff_lig_strain, uff_bite_deg = best_uff

        if len(eth_o_idxs) >= 3:
            triplets: list[tuple[int, int, int, int]] = []
            for i_mid in eth_o_idxs:
                others = [o for o in eth_o_idxs if o != i_mid]
                for idx1 in range(len(others)):
                    for idx2 in range(idx1 + 1, len(others)):
                        o1, o3 = others[idx1], others[idx2]
                        d12 = len(Chem.rdmolops.GetShortestPath(m3, o1, i_mid)) - 1
                        d23 = len(Chem.rdmolops.GetShortestPath(m3, i_mid, o3)) - 1
                        triplets.append((d12 + d23, o1, i_mid, o3))
            min_tlen = min(t[0] for t in triplets)
            best_tri = E_DISSOC_CAP
            for _, t0, t1, t2 in [t for t in triplets if t[0] == min_tlen]:
                m_tri = Chem.Mol(m3)
                m_tri.RemoveAllConformers()
                m_tri.AddConformer(Chem.Conformer(m3.GetConformer(cids[best_conf_idx])), assignId=True)
                try:
                    if has_mmff:
                        ff_t = AllChem.MMFFGetMoleculeForceField(m_tri, mmff_props, confId=0)
                        ff_t.MMFFAddDistanceConstraint(t0, t1, False, 2.70, 2.90, 120.0)
                        ff_t.MMFFAddDistanceConstraint(t1, t2, False, 2.70, 2.90, 120.0)
                        ff_t.MMFFAddDistanceConstraint(t0, t2, False, 3.15, 3.65, 80.0)
                        ff_t.Minimize(maxIts=250)
                        et_lig = float(AllChem.MMFFGetMoleculeForceField(m_tri, mmff_props, confId=0).CalcEnergy())
                    else:
                        ff_t = AllChem.UFFGetMoleculeForceField(m_tri, confId=0)
                        ff_t.Minimize(maxIts=250)
                        et_lig = float(AllChem.UFFGetMoleculeForceField(m_tri, confId=0).CalcEnergy())
                    cw_t = np.array([list(m_tri.GetConformer(0).GetAtomPosition(i)) for i in range(m3.GetNumAtoms())])
                    li_t = optimize_spherical_li_position(cw_t, z_arr, [t0, t1, t2], c_nbr_map, r_lio=2.02)
                    t_s = min(E_DISSOC_CAP, max(0.0, et_lig - e_min) + li_t["e_li_steric"])
                    best_tri = min(best_tri, t_s)
                except RuntimeError:
                    pass
            tridentate_strain_kcal = best_tri
    elif len(all_o_idxs) >= 1:
        vbur_li_3p5, _, _ = best_monodentate_coord(all_o_idxs, False)

    meta = {
        "smiles": smi,
        "formula": topo["formula"],
        "partition_class": topo["partition_class"],
        "k_top": topo["k_top"],
        "chel_eff_kp": chel_eff_kp,
        "r_chel_ring_size": topo["r_chel_ring_size"],
        "n_c": topo["n_c"],
        "n_o_ethereal": topo["n_o_ethereal"],
        "n_f": f_count,
        "eth_o_to_c_ratio": topo["eth_o_to_c_ratio"],
        "mw": mw,
        "wt_f": wt_f,
        "clogp": clogp,
        "tpsa": tpsa,
        "rotb": rotb,
        "qed": qed_val,
        "is_bidentate_feasible": is_bidentate_feasible,
        "mean_q_o": mean_q_o,
        "min_q_o": min_q_o,
        "min_oo_free_A": min_oo_free,
        "boltz_oo_300K_A": boltz_oo_50,
        "boltz_25_vs_50_diff_A": boltz_conv_diff,
        "chel_oo_A": chel_oo_A,
        "chel_bite_deg": chel_bite_deg,
        "chel_lig_strain_kcal": chel_lig_strain,
        "raw_unclamped_bidentate_strain_kcal": raw_unclamped_strain,
        "chel_li_steric_kcal": chel_li_steric,
        "chel_eff_dg_kcal": chel_eff_dg,
        "vbur_li_3p5A_pct": vbur_li_3p5,
        "tridentate_strain_kcal": tridentate_strain_kcal,
        "has_mmff94s": bool(has_mmff),
        "uff_bite_deg": uff_bite_deg,
        "uff_lig_strain_kcal": uff_lig_strain,
        "max_dual_opt_e_diff_kcal": max_dual_opt_e_diff,
    }
    meta["desc_classical_4d"] = np.array([wt_f, clogp, mw, tpsa], dtype=float)
    meta["desc_2d_13"] = np.array(
        [mw, wt_f, clogp, tpsa, hbd, hba, rotb, fsp3, ha, rings, arom, aliph, mr],
        dtype=float,
    )
    meta["fp_1024"] = MFPGEN_1024.GetFingerprintAsNumPy(mol).astype(float)
    vpure, v2d, v3d = build_2d_and_3d_phys_vectors(meta, mol)
    meta["pure_topo_vec"] = vpure
    meta["topo_2d_vec"] = v2d
    meta["phys_chelate_vec"] = v3d
    return meta


def fit_block_hybrid_model(
    X_dense_tr: np.ndarray,
    X_fp_tr: np.ndarray,
    y_tr: np.ndarray,
    grp_tr: list[Any],
    random_seed: int = 42,
) -> dict[str, Any]:
    """Fit inner-GroupKFold tuned block-scaled RidgeCV + ExtraTrees hybrid on (X_dense_tr, X_fp_tr).
    Caches inner-fold ExtraTrees predictions once per fold (algebraically identical, 4x faster)."""
    sc_p = StandardScaler().fit(X_dense_tr)
    Xp_tr = sc_p.transform(X_dense_tr)
    fp_scale = 1.0 / math.sqrt(X_fp_tr.shape[1])
    Xf_tr = X_fp_tr * fp_scale

    n_uniq = len(set(grp_tr))
    inner_gkf = GroupKFold(n_splits=min(4, max(2, n_uniq)))
    inner_splits = list(inner_gkf.split(Xp_tr, y_tr, grp_tr))
    tree_val_cache: list[np.ndarray] = []
    for itr, ival in inner_splits:
        reg_t = ExtraTreesRegressor(
            n_estimators=160, min_samples_leaf=2, max_features=0.7, random_state=random_seed, n_jobs=1
        ).fit(Xp_tr[itr], y_tr[itr])
        tree_val_cache.append(reg_t.predict(Xp_tr[ival]))

    cand_configs = [(0.15, 0.45), (0.25, 0.50), (0.0, 0.55), (0.20, 0.30)]
    best_cfg = cand_configs[0]
    best_mse = float("inf")

    for w_fp, w_tree in cand_configs:
        X_comb = np.hstack([Xp_tr, w_fp * Xf_tr]) if w_fp > 0 else Xp_tr
        inner_oof = np.zeros(len(y_tr), dtype=float)
        for (itr, ival), tp_val in zip(inner_splits, tree_val_cache):
            reg_l = RidgeCV(alphas=np.logspace(-1, 3, 15)).fit(X_comb[itr], y_tr[itr])
            inner_oof[ival] = np.clip((1.0 - w_tree) * reg_l.predict(X_comb[ival]) + w_tree * tp_val, 0.0, 1.0)
        mse = float(mean_squared_error(y_tr, inner_oof))
        if mse < best_mse:
            best_mse = mse
            best_cfg = (w_fp, w_tree)

    w_fp_opt, w_tree_opt = best_cfg
    X_comb_full = np.hstack([Xp_tr, w_fp_opt * Xf_tr]) if w_fp_opt > 0 else Xp_tr
    reg_lin_full = RidgeCV(alphas=np.logspace(-1, 3, 15)).fit(X_comb_full, y_tr)
    reg_tree_full = ExtraTreesRegressor(
        n_estimators=220, min_samples_leaf=2, max_features=0.7, random_state=random_seed, n_jobs=1
    ).fit(Xp_tr, y_tr)

    return {
        "scaler": sc_p,
        "fp_scale": fp_scale,
        "w_fp": w_fp_opt,
        "w_tree": w_tree_opt,
        "reg_lin": reg_lin_full,
        "reg_tree": reg_tree_full,
        "dense_betas": reg_lin_full.coef_[: X_dense_tr.shape[1]].copy(),
    }


def predict_block_hybrid_model(bundle: dict[str, Any], X_dense_eval: np.ndarray, X_fp_eval: np.ndarray) -> np.ndarray:
    Xp = bundle["scaler"].transform(X_dense_eval)
    Xf = X_fp_eval * bundle["fp_scale"]
    X_comb = np.hstack([Xp, bundle["w_fp"] * Xf]) if bundle["w_fp"] > 0 else Xp
    p_l = bundle["reg_lin"].predict(X_comb)
    p_t = bundle["reg_tree"].predict(Xp)
    return np.clip((1.0 - bundle["w_tree"]) * p_l + bundle["w_tree"] * p_t, 0.0, 1.0)


def antisym_laplacian_kernel(U: np.ndarray, V: np.ndarray, gamma: float) -> np.ndarray:
    """Exact Mercer antisymmetric Laplacian transformation kernel:
    K_Delta(u, v) = exp(-gamma * ||u - v||_1) - exp(-gamma * ||u + v||_1)."""
    d_minus = np.sum(np.abs(U[:, None, :] - V[None, :, :]), axis=2)
    d_plus = np.sum(np.abs(U[:, None, :] + V[None, :, :]), axis=2)
    return np.exp(-gamma * d_minus) - np.exp(-gamma * d_plus)


def fit_pairwise_mmp_kernel_bundle(
    X_phys_tr: np.ndarray,
    X_fp_tr: np.ndarray,
    tanimoto_tr_tr: np.ndarray,
    mmp_adj_tr_tr: np.ndarray,
    y_tr: np.ndarray,
    grp_tr: list[Any],
    random_seed: int = 42,
) -> dict[str, Any]:
    """Fit shared Pairwise MMP-Difference Kernel + M4 base bundle strictly on training data.
    Used identically in Stage 2 OOF CV, Stage 2 inner-CV Y-scrambling, and Stage 3 KT3 scoring!"""
    m4_bundle = fit_block_hybrid_model(X_phys_tr, X_fp_tr, y_tr, grp_tr, random_seed=random_seed)
    sc_k = StandardScaler().fit(X_phys_tr)
    Phi_tr = sc_k.transform(X_phys_tr)

    def build_pairs_local(sub_idx: np.ndarray, Phi_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u_l: list[np.ndarray] = []
        dy_l: list[float] = []
        for a_p in range(len(sub_idx)):
            ia = int(sub_idx[a_p])
            for b_p in range(a_p + 1, len(sub_idx)):
                ib = int(sub_idx[b_p])
                if mmp_adj_tr_tr[ia, ib] > 0 or tanimoto_tr_tr[ia, ib] >= 0.38:
                    u_l.append(Phi_mat[ib] - Phi_mat[ia])
                    dy_l.append(float(y_tr[ib] - y_tr[ia]))
                    if mmp_adj_tr_tr[ia, ib] > 0:
                        u_l.append(Phi_mat[ib] - Phi_mat[ia])
                        dy_l.append(float(y_tr[ib] - y_tr[ia]))
        if not u_l:
            return np.zeros((0, Phi_mat.shape[1])), np.zeros(0)
        return np.array(u_l, dtype=float), np.array(dy_l, dtype=float)

    n_uniq = len(set(grp_tr))
    inner_gkf = GroupKFold(n_splits=min(4, max(2, n_uniq)))
    grid = [
        (0.06, 1.5, 10.0, 0.50),
        (0.08, 2.0, 12.0, 0.60),
        (0.05, 2.5, 8.0, 0.35),
        (0.07, 3.0, 10.0, 0.25),
    ]
    inner_cache = []
    for itr, ival in inner_gkf.split(X_phys_tr, y_tr, grp_tr):
        sc_in = StandardScaler().fit(X_phys_tr[itr])
        Phi_in = np.zeros_like(X_phys_tr)
        Phi_in[itr] = sc_in.transform(X_phys_tr[itr])
        Phi_in[ival] = sc_in.transform(X_phys_tr[ival])
        grp_itr = [grp_tr[i] for i in itr]
        b_in = fit_block_hybrid_model(X_phys_tr[itr], X_fp_tr[itr], y_tr[itr], grp_itr, random_seed=random_seed)
        base_iv = predict_block_hybrid_model(b_in, X_phys_tr[ival], X_fp_tr[ival])
        U_itr, dy_itr = build_pairs_local(itr, Phi_in)
        if len(U_itr) > 0:
            dm_tt = np.sum(np.abs(U_itr[:, None, :] - U_itr[None, :, :]), axis=2)
            dp_tt = np.sum(np.abs(U_itr[:, None, :] + U_itr[None, :, :]), axis=2)
            val_items = []
            for pos_j, j_loc in enumerate(ival):
                sims = tanimoto_tr_tr[j_loc, itr]
                mmp_v = mmp_adj_tr_tr[j_loc, itr]
                eff_s = sims + 0.25 * mmp_v
                top6 = np.argsort(eff_s)[-6:]
                anc = itr[top6]
                anc_s = eff_s[top6]
                u_ja = Phi_in[j_loc][None, :] - Phi_in[anc]
                dm_ja = np.sum(np.abs(u_ja[:, None, :] - U_itr[None, :, :]), axis=2)
                dp_ja = np.sum(np.abs(u_ja[:, None, :] + U_itr[None, :, :]), axis=2)
                conf = min(1.0, max(0.0, (float(np.max(sims)) - 0.30) / 0.45) + (0.30 if np.any(mmp_v > 0) else 0.0))
                val_items.append((pos_j, j_loc, anc, anc_s, dm_ja, dp_ja, conf))
        else:
            dm_tt = np.zeros((0, 0))
            dp_tt = np.zeros((0, 0))
            val_items = []
        inner_cache.append((ival, base_iv, U_itr, dy_itr, dm_tt, dp_tt, val_items))

    best_hp = grid[0]
    best_mse = float("inf")
    for gamma, alpha_r, beta_s, max_bl in grid:
        ioof = np.zeros(len(y_tr), dtype=float)
        for ival, base_iv, U_itr, dy_itr, dm_tt, dp_tt, val_items in inner_cache:
            if len(U_itr) == 0:
                ioof[ival] = base_iv
                continue
            K_tt = np.exp(-gamma * dm_tt) - np.exp(-gamma * dp_tt)
            dw = np.linalg.solve(K_tt + alpha_r * np.eye(len(U_itr)), dy_itr)
            for pos_j, j_loc, anc, anc_s, dm_ja, dp_ja, conf in val_items:
                d_hat = (np.exp(-gamma * dm_ja) - np.exp(-gamma * dp_ja)) @ dw
                y_ests = np.clip(y_tr[anc] + d_hat, 0.0, 1.0)
                wt = np.exp(beta_s * (anc_s - np.max(anc_s)))
                wt /= np.sum(wt)
                lam = max_bl * conf
                ioof[j_loc] = np.clip(lam * float(np.dot(wt, y_ests)) + (1.0 - lam) * base_iv[pos_j], 0.0, 1.0)
        mse = float(mean_squared_error(y_tr, ioof))
        if mse < best_mse:
            best_mse = mse
            best_hp = (gamma, alpha_r, beta_s, max_bl)

    gamma_opt, alpha_opt, beta_opt, max_bl_opt = best_hp
    U_full, dy_full = build_pairs_local(np.arange(len(y_tr)), Phi_tr)
    dual_w = (
        np.linalg.solve(antisym_laplacian_kernel(U_full, U_full, gamma_opt) + alpha_opt * np.eye(len(U_full)), dy_full)
        if len(U_full) > 0
        else np.zeros(0)
    )

    self_err = 0.0
    anti_err = 0.0
    if len(U_full) > 0:
        u_z = np.zeros((1, Phi_tr.shape[1]), dtype=float)
        self_err = float(np.max(np.abs(antisym_laplacian_kernel(u_z, U_full, gamma_opt) @ dual_w)))
        u_pr = U_full[: min(25, len(U_full))]
        anti_err = float(
            np.max(
                np.abs(
                    antisym_laplacian_kernel(u_pr, U_full, gamma_opt) @ dual_w
                    + antisym_laplacian_kernel(-u_pr, U_full, gamma_opt) @ dual_w
                )
            )
        )

    return {
        "m4_bundle": m4_bundle,
        "scaler_k": sc_k,
        "Phi_tr": Phi_tr,
        "y_tr": y_tr.copy(),
        "U_full": U_full,
        "dual_w": dual_w,
        "gamma": gamma_opt,
        "alpha": alpha_opt,
        "beta_sim": beta_opt,
        "max_blend": max_bl_opt,
        "self_shift_err": self_err,
        "antisymmetry_err": anti_err,
    }


def predict_pairwise_mmp_kernel_bundle(
    bundle: dict[str, Any],
    X_phys_eval: np.ndarray,
    X_fp_eval: np.ndarray,
    sims_eval_to_tr: np.ndarray,
    mmp_eval_to_tr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (pred_m4, pred_m5) for eval molecules given sims_eval_to_tr (N_eval, N_tr)
    and mmp_eval_to_tr (N_eval, N_tr). Supports optional cluster-multiplicity anchor_mult."""
    pred_m4 = predict_block_hybrid_model(bundle["m4_bundle"], X_phys_eval, X_fp_eval)
    if len(bundle["U_full"]) == 0:
        return pred_m4, pred_m4.copy()

    Phi_eval = bundle["scaler_k"].transform(X_phys_eval)
    Phi_tr = bundle["Phi_tr"]
    y_tr = bundle["y_tr"]
    U_full = bundle["U_full"]
    dual_w = bundle["dual_w"]
    gamma = bundle["gamma"]
    beta_s = bundle["beta_sim"]
    max_bl = bundle["max_blend"]
    anc_mult = bundle.get("anchor_mult")

    pred_m5 = np.zeros(len(X_phys_eval), dtype=float)
    for j in range(len(X_phys_eval)):
        sims = sims_eval_to_tr[j]
        mmp_v = mmp_eval_to_tr[j]
        eff_s = sims + 0.25 * mmp_v
        top6 = np.argsort(eff_s)[-6:]
        anc_s = eff_s[top6]
        d_hat = antisym_laplacian_kernel(Phi_eval[j][None, :] - Phi_tr[top6], U_full, gamma) @ dual_w
        y_ests = np.clip(y_tr[top6] + d_hat, 0.0, 1.0)
        wt = np.exp(beta_s * (anc_s - np.max(anc_s)))
        if anc_mult is not None:
            wt = wt * anc_mult[top6]
        wt /= np.sum(wt)
        y_trans = float(np.dot(wt, y_ests))
        conf = min(1.0, max(0.0, (float(np.max(sims)) - 0.30) / 0.45) + (0.30 if np.any(mmp_v > 0) else 0.0))
        lam = max_bl * conf
        pred_m5[j] = np.clip(lam * y_trans + (1.0 - lam) * pred_m4[j], 0.0, 1.0)

    return pred_m4, pred_m5


def evaluate_oof_predictions(
    y: np.ndarray,
    oof: np.ndarray,
    cliff_idx: list[int],
    noncliff_idx: list[int],
    cliff_pairs: list[tuple[int, int, float]],
) -> dict[str, Any]:
    rmse_all = float(math.sqrt(mean_squared_error(y, oof)))
    rmse_cl = float(math.sqrt(mean_squared_error(y[cliff_idx], oof[cliff_idx])))
    rmse_nc = float(math.sqrt(mean_squared_error(y[noncliff_idx], oof[noncliff_idx])))
    pair_errs = [abs((oof[j] - oof[i]) - dy) for i, j, dy in cliff_pairs]
    sign_hits = [
        1.0 if (oof[j] - oof[i]) * dy > 0 else 0.0
        for i, j, dy in cliff_pairs
        if abs(dy) > 1e-9
    ]
    return {
        "r2_oof": float(r2_score(y, oof)),
        "pearson_r": float(stats.pearsonr(y, oof).statistic),
        "spearman_rho": float(stats.spearmanr(y, oof).statistic),
        "rmse_all": rmse_all,
        "rmse_cliff": rmse_cl,
        "rmse_noncliff": rmse_nc,
        "cliff_to_noncliff_rmse_ratio": float(rmse_cl / rmse_nc),
        "cliff_pair_delta_mae": float(np.mean(pair_errs)),
        "cliff_pair_sign_accuracy_pct": float(100.0 * np.mean(sign_hits)),
    }


def cluster_block_bootstrap_comparison(
    y: np.ndarray,
    oof_cand: np.ndarray,
    oof_base: np.ndarray,
    groups: list[Any],
    cliff_set: set[int],
    cliff_pairs: list[tuple[int, int, float]],
    n_boot: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Valid whole-cluster block bootstrap (resampling entire scaffold/Butina groups with replacement)
    plus strictly independent molecule-level paired Wilcoxon signed-rank tests (1 datum per unique molecule,
    zero MMP graph-hub duplication!)."""
    cliff_idx = sorted(cliff_set)
    mol_abs_cand = np.abs(y[cliff_idx] - oof_cand[cliff_idx])
    mol_abs_base = np.abs(y[cliff_idx] - oof_base[cliff_idx])
    mol_wilcox_cliff_p = float(stats.wilcoxon(mol_abs_cand, mol_abs_base, alternative="less").pvalue)

    all_abs_cand = np.abs(y - oof_cand)
    all_abs_base = np.abs(y - oof_base)
    mol_wilcox_all_p = float(stats.wilcoxon(all_abs_cand, all_abs_base, alternative="less").pvalue)

    uniq_grps = sorted(set(groups), key=str)
    grp_to_members = {g: [i for i, gi in enumerate(groups) if gi == g] for g in uniq_grps}
    n_g = len(uniq_grps)

    rng = np.random.default_rng(seed)
    dr2_list: list[float] = []
    drmse_cl_list: list[float] = []
    dmae_pair_list: list[float] = []

    for _ in range(n_boot):
        sampled_g = [uniq_grps[int(k)] for k in rng.integers(0, n_g, size=n_g)]
        boot_mols: list[int] = []
        mol_mult: dict[int, int] = {}
        for g in sampled_g:
            for m_i in grp_to_members[g]:
                boot_mols.append(m_i)
                mol_mult[m_i] = mol_mult.get(m_i, 0) + 1

        b_arr = np.array(boot_mols, dtype=int)
        if np.std(y[b_arr]) > 1e-9:
            dr2_list.append(float(r2_score(y[b_arr], oof_cand[b_arr]) - r2_score(y[b_arr], oof_base[b_arr])))

        b_cl = [m_i for m_i in boot_mols if m_i in cliff_set]
        if len(b_cl) >= 5:
            b_cl_arr = np.array(b_cl, dtype=int)
            rc = math.sqrt(float(mean_squared_error(y[b_cl_arr], oof_cand[b_cl_arr])))
            rb = math.sqrt(float(mean_squared_error(y[b_cl_arr], oof_base[b_cl_arr])))
            drmse_cl_list.append(rc - rb)

        # Cluster-induced edge weighting: pair (i, j) enters with weight mult(i) * mult(j)
        w_sum = 0.0
        err_c_sum = 0.0
        err_b_sum = 0.0
        for i, j, dy in cliff_pairs:
            wij = mol_mult.get(i, 0) * mol_mult.get(j, 0)
            if wij > 0:
                w_sum += wij
                err_c_sum += wij * abs((oof_cand[j] - oof_cand[i]) - dy)
                err_b_sum += wij * abs((oof_base[j] - oof_base[i]) - dy)
        if w_sum > 0:
            dmae_pair_list.append((err_c_sum - err_b_sum) / w_sum)

    return {
        "molecule_level_wilcoxon_cliff_abs_err_p": mol_wilcox_cliff_p,
        "molecule_level_wilcoxon_all92_abs_err_p": mol_wilcox_all_p,
        "cluster_bootstrap_95ci_delta_r2": [
            float(np.percentile(dr2_list, 2.5)),
            float(np.percentile(dr2_list, 97.5)),
        ],
        "cluster_bootstrap_95ci_delta_rmse_cliff": [
            float(np.percentile(drmse_cl_list, 2.5)),
            float(np.percentile(drmse_cl_list, 97.5)),
        ],
        "cluster_bootstrap_p_rmse_cliff_less_0": float(np.mean([1.0 if x >= 0.0 else 0.0 for x in drmse_cl_list])),
        "cluster_bootstrap_95ci_delta_pair_mae": [
            float(np.percentile(dmae_pair_list, 2.5)),
            float(np.percentile(dmae_pair_list, 97.5)),
        ],
        "cluster_bootstrap_p_pair_mae_less_0": float(np.mean([1.0 if x >= 0.0 else 0.0 for x in dmae_pair_list])),
    }


def _run_one_y_scramble_perm(
    args: tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int], list[tuple[np.ndarray, np.ndarray]], list[tuple[int, int, float]]],
) -> tuple[float, float, float, float]:
    """Execute one exact outer-and-inner GroupKFold Y-scrambled permutation through the
    genuine fit_pairwise_mmp_kernel_bundle and predict_pairwise_mmp_kernel_bundle functions."""
    perm_i, y_perm, X_phys3d, X_fp1024, tanimoto_mat, mmp_adj, butina_groups, b_splits, cliff_pairs = args
    oof_p4 = np.zeros_like(y_perm)
    oof_p5 = np.zeros_like(y_perm)
    for tr, te in b_splits:
        grp_tr = [butina_groups[int(i)] for i in tr]
        b_perm = fit_pairwise_mmp_kernel_bundle(
            X_phys3d[tr],
            X_fp1024[tr],
            tanimoto_mat[np.ix_(tr, tr)],
            mmp_adj[np.ix_(tr, tr)],
            y_perm[tr],
            grp_tr,
            random_seed=1000 + perm_i,
        )
        p4_te, p5_te = predict_pairwise_mmp_kernel_bundle(
            b_perm, X_phys3d[te], X_fp1024[te], tanimoto_mat[np.ix_(te, tr)], mmp_adj[np.ix_(te, tr)]
        )
        oof_p4[te] = p4_te
        oof_p5[te] = p5_te
    r4 = float(r2_score(y_perm, oof_p4))
    r5 = float(r2_score(y_perm, oof_p5))
    h4 = [1.0 if (oof_p4[j] - oof_p4[i]) * (y_perm[j] - y_perm[i]) > 0 else 0.0 for i, j, _ in cliff_pairs if abs(y_perm[j] - y_perm[i]) > 1e-9]
    h5 = [1.0 if (oof_p5[j] - oof_p5[i]) * (y_perm[j] - y_perm[i]) > 0 else 0.0 for i, j, _ in cliff_pairs if abs(y_perm[j] - y_perm[i]) > 1e-9]
    return r4, r5, float(100.0 * np.mean(h4)), float(100.0 * np.mean(h5))


def _assert_finite(obj: Any, label: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {label}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{label}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{label}[{i}]")


def main() -> int:
    t0 = time.perf_counter()

    strata_rows = list(csv.DictReader((DATA_DIR / "curated_electrolyte_strata.csv").open(encoding="utf-8")))
    s1m_raw: dict[str, list[float]] = {}
    s2m_raw: dict[str, list[float]] = {}
    cond_1m_raw: dict[str, list[float]] = {}
    for r in strata_rows:
        s = r["solvent_smiles"]
        if r["cohort"] == "Ma2025_Cu_LFP_AnodeFree" and r["protocol_stratum"] == "Cu_cathode150|vol=50uL|20C":
            c = float(r["salt_conc_M"])
            if c == 1.0:
                s1m_raw.setdefault(s, []).append(float(r["value"]))
            elif c == 2.0:
                s2m_raw.setdefault(s, []).append(float(r["value"]))
        elif r["cohort"] == "Kumar2025_RT_Conductivity":
            cond_1m_raw.setdefault(s, []).append(float(r["value"]))

    y_1m = {s: float(np.mean(vals)) for s, vals in s1m_raw.items()}
    solvs_92 = sorted(y_1m.keys())
    extra_solvs = sorted((set(s2m_raw.keys()) | set(cond_1m_raw.keys())) - set(solvs_92))

    feats_all: dict[str, dict[str, Any]] = {}
    for s in solvs_92:
        feats_all[s] = featurize_solvent_3d_chelate(s, verify_oracles=True)
    for s in extra_solvs:
        feats_all[s] = featurize_solvent_3d_chelate(s, verify_oracles=False)

    rng_smi = np.random.default_rng(2026)
    smiles_perm_k_err = 0
    for probe_smi in ("CCOCCOCCOC", "CCCCOCCCOC", "COCCOCC(F)(F)C(F)F", "COCCOB(OCCOC)OCCOC"):
        m_p = Chem.MolFromSmiles(probe_smi)
        perm = list(rng_smi.permutation(m_p.GetNumAtoms()))
        m_renum = Chem.RenumberAtoms(m_p, [int(x) for x in perm])
        rand_smi = Chem.MolToSmiles(m_renum, canonical=False)
        t_orig = d01.classify_chelate_topology(probe_smi)
        t_rand = d01.classify_chelate_topology(rand_smi)
        if t_orig["k_top"] != t_rand["k_top"] or t_orig["partition_class"] != t_rand["partition_class"]:
            smiles_perm_k_err += 1

    csv_cols = [
        "smiles", "formula", "partition_class", "k_top", "chel_eff_kp", "r_chel_ring_size",
        "n_c", "n_o_ethereal", "n_f", "eth_o_to_c_ratio", "mw", "wt_f", "clogp", "tpsa", "rotb", "qed",
        "is_bidentate_feasible", "mean_q_o", "min_q_o", "min_oo_free_A", "boltz_oo_300K_A",
        "chel_oo_A", "chel_bite_deg", "chel_lig_strain_kcal", "raw_unclamped_bidentate_strain_kcal",
        "chel_li_steric_kcal", "chel_eff_dg_kcal", "vbur_li_3p5A_pct", "tridentate_strain_kcal", "cr20_1M_LiFSI",
    ]
    with (DATA_DIR / "solvent_3d_chelate_descriptors.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_cols)
        w.writeheader()
        for s in solvs_92 + extra_solvs:
            f = feats_all[s]
            row_d = {k: (round(f[k], 6) if isinstance(f[k], float) else f[k]) for k in csv_cols if k != "cr20_1M_LiFSI"}
            row_d["cr20_1M_LiFSI"] = round(y_1m[s], 6) if s in y_1m else ""
            w.writerow(row_d)

    max_dual_opt_e_diff = max(feats_all[s]["max_dual_opt_e_diff_kcal"] for s in solvs_92)
    mean_boltz_25_50_diff = float(np.mean([feats_all[s]["boltz_25_vs_50_diff_A"] for s in solvs_92]))
    mmff_vs_uff_pairs = [
        (feats_all[s]["chel_bite_deg"], feats_all[s]["uff_bite_deg"])
        for s in solvs_92
        if feats_all[s]["has_mmff94s"] and feats_all[s]["is_bidentate_feasible"] == 1 and feats_all[s]["uff_bite_deg"] > 0
    ]
    bite_spearman_mmff_uff = float(stats.spearmanr([x[0] for x in mmff_vs_uff_pairs], [x[1] for x in mmff_vs_uff_pairs]).statistic)
    bite_mae_mmff_uff_deg = float(np.mean([abs(x[0] - x[1]) for x in mmff_vs_uff_pairs]))

    chelate_3d_by_ktop: dict[str, Any] = {}
    for cls_key in ("P1_acetal_4ring", "P2_glyme_5ring", "P3_13diether_6ring", "P4plus_wide_diether"):
        sub = [feats_all[s] for s in solvs_92 if feats_all[s]["partition_class"] == cls_key]
        chelate_3d_by_ktop[cls_key] = {
            "n_solvents": len(sub),
            "n_zero_fluorine": sum(1 for x in sub if x["n_f"] == 0),
            "n_bidentate_feasible": sum(1 for x in sub if x["is_bidentate_feasible"] == 1),
            "mean_free_min_oo_A": float(np.mean([x["min_oo_free_A"] for x in sub])),
            "mean_boltz_oo_300K_A": float(np.mean([x["boltz_oo_300K_A"] for x in sub])),
            "mean_chel_oo_A": float(np.mean([x["chel_oo_A"] for x in sub])),
            "mean_chel_bite_deg": float(np.mean([x["chel_bite_deg"] for x in sub])),
            "mean_chel_lig_strain_kcal": float(np.mean([x["chel_lig_strain_kcal"] for x in sub])),
            "mean_chel_reorg_score_kcal": float(np.mean([x["chel_eff_dg_kcal"] for x in sub])),
            "mean_vbur_li_3p5A_pct": float(np.mean([x["vbur_li_3p5A_pct"] for x in sub])),
            "mean_cr20_1M": float(np.mean([y_1m[x["smiles"]] for x in sub])),
        }

    b1 = chelate_3d_by_ktop["P1_acetal_4ring"]["mean_chel_bite_deg"]
    b2 = chelate_3d_by_ktop["P2_glyme_5ring"]["mean_chel_bite_deg"]
    b3 = chelate_3d_by_ktop["P3_13diether_6ring"]["mean_chel_bite_deg"]
    b4 = chelate_3d_by_ktop["P4plus_wide_diether"]["mean_chel_bite_deg"]
    monotone_bite_expansion = bool(b1 < b2 < b3 < b4)

    y_arr = np.array([y_1m[s] for s in solvs_92], dtype=float)
    X_4d = np.array([feats_all[s]["desc_classical_4d"] for s in solvs_92], dtype=float)
    X_desc13 = np.array([feats_all[s]["desc_2d_13"] for s in solvs_92], dtype=float)
    X_fp1024 = np.array([feats_all[s]["fp_1024"] for s in solvs_92], dtype=float)
    X_hybrid_ecfp = np.hstack([X_desc13, X_fp1024])
    X_pure_topo = np.array([feats_all[s]["pure_topo_vec"] for s in solvs_92], dtype=float)
    X_topo2d = np.array([feats_all[s]["topo_2d_vec"] for s in solvs_92], dtype=float)
    X_phys3d = np.array([feats_all[s]["phys_chelate_vec"] for s in solvs_92], dtype=float)

    s_to_idx = {s: i for i, s in enumerate(solvs_92)}
    mmps_1m = d01.extract_mmp_pairs(y_1m)

    fps_92 = [MFPGEN_1024.GetFingerprint(Chem.MolFromSmiles(s)) for s in solvs_92]
    n_92 = len(solvs_92)
    tanimoto_mat = np.eye(n_92, dtype=float)
    for i in range(n_92):
        for j in range(i + 1, n_92):
            sim = DataStructs.TanimotoSimilarity(fps_92[i], fps_92[j])
            tanimoto_mat[i, j] = sim
            tanimoto_mat[j, i] = sim

    mmp_adj = np.zeros((n_92, n_92), dtype=float)
    cliff_set: set[int] = set()
    cliff_pairs: list[tuple[int, int, float]] = []
    for p in mmps_1m:
        i1, i2 = s_to_idx[p["mol_1"]], s_to_idx[p["mol_2"]]
        mmp_adj[i1, i2] = 1.0
        mmp_adj[i2, i1] = 1.0
        if p["abs_delta_y"] >= 0.40 and p["tanimoto_ecfp4"] >= 0.50:
            cliff_set.add(i1)
            cliff_set.add(i2)
            cliff_pairs.append((i1, i2, p["delta_y"]))
    cliff_idx = sorted(cliff_set)
    noncliff_idx = [i for i in range(n_92) if i not in cliff_set]

    scaff_groups: list[str] = []
    for s in solvs_92:
        sc = bemis_murcko_graph_smiles(Chem.MolFromSmiles(s))
        if not sc:
            f = feats_all[s]
            sc = f"ACYC_{f['partition_class']}_NO{f['n_o_ethereal']}"
        scaff_groups.append(sc)

    dists: list[float] = []
    for i in range(1, n_92):
        sims = DataStructs.BulkTanimotoSimilarity(fps_92[i], fps_92[:i])
        dists.extend([1.0 - x for x in sims])
    clusters = Butina.ClusterData(dists, n_92, 0.4, isDistData=True)
    butina_groups = [0] * n_92
    for cid, members in enumerate(clusters):
        for m_i in members:
            butina_groups[m_i] = cid

    ml_benchmark: dict[str, Any] = {}
    max_kernel_self_shift_err = 0.0
    max_kernel_antisym_err = 0.0
    fold_leakage_total = 0
    phys_std_betas_accum: list[np.ndarray] = []

    for split_name, grp in [
        ("bemis_murcko_scaffold", scaff_groups),
        ("butina_cluster_0p4", butina_groups),
    ]:
        gkf = GroupKFold(n_splits=5)
        oof_preds: dict[str, np.ndarray] = {
            "M1_Classical_4D_RidgeCV": np.zeros(n_92),
            "M2_ECFP4_2D_RidgeCV": np.zeros(n_92),
            "M2b_BlockScaled_ECFP4_2D_RidgeCV": np.zeros(n_92),
            "M2c_Hybrid_Standard2D": np.zeros(n_92),
            "M3a_ECFP4_2D_RandomForest": np.zeros(n_92),
            "M3b_ECFP4_2D_HistGBDT": np.zeros(n_92),
            "M4_PureChelateTopo": np.zeros(n_92),
            "M4a_Chelate2D_Topology_Ablation": np.zeros(n_92),
            "M4_Chelate3D_Physics_Hybrid": np.zeros(n_92),
            "M5_Pairwise_MMP_Kernel_Transfer": np.zeros(n_92),
        }

        for tr, te in gkf.split(X_4d, y_arr, grp):
            fold_leakage_total += len({solvs_92[i] for i in tr} & {solvs_92[i] for i in te})
            fold_leakage_total += len({grp[i] for i in tr} & {grp[i] for i in te})
            grp_tr = [grp[i] for i in tr]

            sc4 = StandardScaler().fit(X_4d[tr])
            m1 = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(sc4.transform(X_4d[tr]), y_arr[tr])
            oof_preds["M1_Classical_4D_RidgeCV"][te] = np.clip(m1.predict(sc4.transform(X_4d[te])), 0.0, 1.0)

            sc_h = StandardScaler().fit(X_hybrid_ecfp[tr])
            Xh_tr = sc_h.transform(X_hybrid_ecfp[tr])
            Xh_te = sc_h.transform(X_hybrid_ecfp[te])
            m2 = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(Xh_tr, y_arr[tr])
            oof_preds["M2_ECFP4_2D_RidgeCV"][te] = np.clip(m2.predict(Xh_te), 0.0, 1.0)

            sc_13 = StandardScaler().fit(X_desc13[tr])
            X2b_tr = np.hstack([sc_13.transform(X_desc13[tr]), (0.20 / math.sqrt(1024.0)) * X_fp1024[tr]])
            X2b_te = np.hstack([sc_13.transform(X_desc13[te]), (0.20 / math.sqrt(1024.0)) * X_fp1024[te]])
            m2b = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(X2b_tr, y_arr[tr])
            oof_preds["M2b_BlockScaled_ECFP4_2D_RidgeCV"][te] = np.clip(m2b.predict(X2b_te), 0.0, 1.0)

            # M2c: Unconfounded estimator control (exact fit_block_hybrid_model on standard 13 RDKit 2D + ECFP4)
            b_m2c = fit_block_hybrid_model(X_desc13[tr], X_fp1024[tr], y_arr[tr], grp_tr, random_seed=42)
            oof_preds["M2c_Hybrid_Standard2D"][te] = predict_block_hybrid_model(b_m2c, X_desc13[te], X_fp1024[te])

            m3a = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=1).fit(Xh_tr, y_arr[tr])
            oof_preds["M3a_ECFP4_2D_RandomForest"][te] = np.clip(m3a.predict(Xh_te), 0.0, 1.0)

            m3b = HistGradientBoostingRegressor(max_iter=150, random_state=42).fit(Xh_tr, y_arr[tr])
            oof_preds["M3b_ECFP4_2D_HistGBDT"][te] = np.clip(m3b.predict(Xh_te), 0.0, 1.0)

            # M4_PureChelateTopo: Pure chelate-ring topology + O:C stoichiometry only (zero reactivity SMARTS, zero 3D)
            b_mpure = fit_block_hybrid_model(X_pure_topo[tr], X_fp1024[tr], y_arr[tr], grp_tr, random_seed=42)
            oof_preds["M4_PureChelateTopo"][te] = predict_block_hybrid_model(b_mpure, X_pure_topo[te], X_fp1024[te])

            # M4a: 2D Chelate-Topology + Chemical-Reactivity SMARTS (zero 3D features)
            b_m4a = fit_block_hybrid_model(X_topo2d[tr], X_fp1024[tr], y_arr[tr], grp_tr, random_seed=42)
            oof_preds["M4a_Chelate2D_Topology_Ablation"][te] = predict_block_hybrid_model(b_m4a, X_topo2d[te], X_fp1024[te])

            # M4 + M5: Full continuous 3D [Li(solvent)]+ Hybrid & Pairwise MMP-Kernel Transfer
            b_m45 = fit_pairwise_mmp_kernel_bundle(
                X_phys3d[tr], X_fp1024[tr], tanimoto_mat[np.ix_(tr, tr)], mmp_adj[np.ix_(tr, tr)], y_arr[tr], grp_tr, random_seed=42
            )
            p_m4, p_m5 = predict_pairwise_mmp_kernel_bundle(
                b_m45, X_phys3d[te], X_fp1024[te], tanimoto_mat[np.ix_(te, tr)], mmp_adj[np.ix_(te, tr)]
            )
            oof_preds["M4_Chelate3D_Physics_Hybrid"][te] = p_m4
            oof_preds["M5_Pairwise_MMP_Kernel_Transfer"][te] = p_m5
            phys_std_betas_accum.append(b_m45["m4_bundle"]["dense_betas"])
            max_kernel_self_shift_err = max(max_kernel_self_shift_err, b_m45["self_shift_err"])
            max_kernel_antisym_err = max(max_kernel_antisym_err, b_m45["antisymmetry_err"])

        metrics_by_model = {
            mname: evaluate_oof_predictions(y_arr, pred_v, cliff_idx, noncliff_idx, cliff_pairs)
            for mname, pred_v in oof_preds.items()
        }

        ml_benchmark[split_name] = {
            "models": metrics_by_model,
            "statistical_tests_cluster_block_and_molecule_level": {
                "M2c_HybridStd2D_vs_M2_RidgeCV": cluster_block_bootstrap_comparison(
                    y_arr, oof_preds["M2c_Hybrid_Standard2D"], oof_preds["M2_ECFP4_2D_RidgeCV"], grp, cliff_set, cliff_pairs
                ),
                "M4_PureChelateTopo_vs_M2c_HybridStd2D": cluster_block_bootstrap_comparison(
                    y_arr, oof_preds["M4_PureChelateTopo"], oof_preds["M2c_Hybrid_Standard2D"], grp, cliff_set, cliff_pairs
                ),
                "M4a_2D_Topo_vs_M2_RidgeCV": cluster_block_bootstrap_comparison(
                    y_arr, oof_preds["M4a_Chelate2D_Topology_Ablation"], oof_preds["M2_ECFP4_2D_RidgeCV"], grp, cliff_set, cliff_pairs
                ),
                "M4_3D_vs_M2_RidgeCV": cluster_block_bootstrap_comparison(
                    y_arr, oof_preds["M4_Chelate3D_Physics_Hybrid"], oof_preds["M2_ECFP4_2D_RidgeCV"], grp, cliff_set, cliff_pairs
                ),
                "M5_Kernel_vs_M2_RidgeCV": cluster_block_bootstrap_comparison(
                    y_arr, oof_preds["M5_Pairwise_MMP_Kernel_Transfer"], oof_preds["M2_ECFP4_2D_RidgeCV"], grp, cliff_set, cliff_pairs
                ),
                "M4_3D_vs_M3b_GBDT": cluster_block_bootstrap_comparison(
                    y_arr, oof_preds["M4_Chelate3D_Physics_Hybrid"], oof_preds["M3b_ECFP4_2D_HistGBDT"], grp, cliff_set, cliff_pairs
                ),
                "M4_3D_vs_M4a_2D_Topo_Ablation": cluster_block_bootstrap_comparison(
                    y_arr, oof_preds["M4_Chelate3D_Physics_Hybrid"], oof_preds["M4a_Chelate2D_Topology_Ablation"], grp, cliff_set, cliff_pairs
                ),
            },
            "oof_predictions": {mname: [round(float(v), 6) for v in pred_v] for mname, pred_v in oof_preds.items()},
        }

    # True 100-permutation Y-scrambled null executed through the GENUINE inner-CV fit_pairwise_mmp_kernel_bundle!
    N_PERM_NULL = 100
    rng_null = np.random.default_rng(2026)
    gkf_b = GroupKFold(n_splits=5)
    b_splits = [(tr, te) for tr, te in gkf_b.split(X_phys3d, y_arr, butina_groups)]
    perm_tasks = [
        (perm_i, rng_null.permutation(y_arr), X_phys3d, X_fp1024, tanimoto_mat, mmp_adj, butina_groups, b_splits, cliff_pairs)
        for perm_i in range(N_PERM_NULL)
    ]
    n_workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        perm_results = list(pool.map(_run_one_y_scramble_perm, perm_tasks))

    null_r2_m4 = [r[0] for r in perm_results]
    null_r2_m5 = [r[1] for r in perm_results]
    null_sign_m4 = [r[2] for r in perm_results]
    null_sign_m5 = [r[3] for r in perm_results]

    real_r2_m4 = ml_benchmark["butina_cluster_0p4"]["models"]["M4_Chelate3D_Physics_Hybrid"]["r2_oof"]
    real_r2_m5 = ml_benchmark["butina_cluster_0p4"]["models"]["M5_Pairwise_MMP_Kernel_Transfer"]["r2_oof"]
    emp_p_r2_m4 = float((1 + sum(1 for v in null_r2_m4 if v >= real_r2_m4)) / (len(null_r2_m4) + 1))
    emp_p_r2_m5 = float((1 + sum(1 for v in null_r2_m5 if v >= real_r2_m5)) / (len(null_r2_m5) + 1))

    mean_betas = np.mean(np.vstack(phys_std_betas_accum), axis=0)
    interpretable_feature_betas = [
        {"feature": fname, "mean_standardized_beta": round(float(bval), 5)}
        for fname, bval in sorted(zip(PHYS_FEATURE_NAMES, mean_betas), key=lambda kv: abs(kv[1]), reverse=True)
    ]

    out_json: dict[str, Any] = {
        "stage": "02_solve",
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "cohort_summary": {
            "n_solvents_1M_LiFSI": n_92,
            "n_cliff_molecules": len(cliff_idx),
            "n_noncliff_molecules": len(noncliff_idx),
            "n_high_similarity_cliff_mmp_pairs": len(cliff_pairs),
            "cliff_subset_definition": "Strict single-cut MMPs across all N=92 1.0 M LiFSI solvents satisfying |Delta C_{norm,20}| >= 0.40 and Tanimoto_{ECFP4} >= 0.50 (32 pairs spanning 34 unique cliff molecules vs. 58 non-cliff molecules).",
            "acyclic_scaffold_grouping_rule": "Molecules with NumRings == 0 are grouped by ACYC_{partition_class}_NO{n_o_ethereal} so homologous acyclic glymes/diethers never straddle train and test folds.",
            "monodentate_dissociation_strain_cap_kcal": E_DISSOC_CAP,
            "solvents_order": solvs_92,
            "y_cr20_order": [round(float(v), 6) for v in y_arr],
            "cliff_molecule_indices": cliff_idx,
        },
        "solver_cross_checks": {
            "lbfgsb_vs_bfgs_3d_li_placement_max_energy_diff_kcal": max_dual_opt_e_diff,
            "smiles_atom_renumbering_topology_discrepancy": smiles_perm_k_err,
            "boltzmann_25_vs_50_conformer_oo_mean_diff_A": mean_boltz_25_50_diff,
            "mmff94s_vs_uff_bite_angle_spearman_rho": bite_spearman_mmff_uff,
            "mmff94s_vs_uff_bite_angle_mae_deg": bite_mae_mmff_uff_deg,
            "monotone_chelate_bite_expansion_k1_lt_k2_lt_k3_lt_k4": monotone_bite_expansion,
            "pairwise_kernel_zero_self_shift_max_residual": max_kernel_self_shift_err,
            "pairwise_kernel_antisymmetry_max_residual": max_kernel_antisym_err,
            "cv_group_and_tautomer_leakage_count": fold_leakage_total,
        },
        "chelate_3d_coordination_ladder": chelate_3d_by_ktop,
        "ml_cliff_rescue_benchmark": ml_benchmark,
        "y_scrambled_exact_pipeline_null_control": {
            "n_permutations": N_PERM_NULL,
            "exact_inner_groupkfold_hyperparameter_search_included": True,
            "outer_extra_trees_n_estimators": 220,
            "m4_3d_mean_oof_r2": float(np.mean(null_r2_m4)),
            "m4_3d_p95_oof_r2": float(np.percentile(null_r2_m4, 95.0)),
            "m4_3d_max_oof_r2": float(np.max(null_r2_m4)),
            "m4_3d_empirical_p_value": emp_p_r2_m4,
            "m4_3d_mean_cliff_sign_accuracy_pct": float(np.mean(null_sign_m4)),
            "m5_kernel_mean_oof_r2": float(np.mean(null_r2_m5)),
            "m5_kernel_p95_oof_r2": float(np.percentile(null_r2_m5, 95.0)),
            "m5_kernel_max_oof_r2": float(np.max(null_r2_m5)),
            "m5_kernel_empirical_p_value": emp_p_r2_m5,
            "m5_kernel_mean_cliff_sign_accuracy_pct": float(np.mean(null_sign_m5)),
        },
        "interpretable_standardized_physics_betas": interpretable_feature_betas,
    }

    _assert_finite(out_json)
    (HERE / "02_solve.json").write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")
    print(f"[02_solve] PASS in {out_json['elapsed_seconds']}s -> 02_solve.json")
    for sp_k in ("bemis_murcko_scaffold", "butina_cluster_0p4"):
        print(f"=== {sp_k} ===")
        for mn, md in ml_benchmark[sp_k]["models"].items():
            print(
                f"  {mn:35s} | R2={md['r2_oof']:+.3f} | RMSE_cl={md['rmse_cliff']:.3f} | "
                f"RMSE_nc={md['rmse_noncliff']:.3f} | dMAE={md['cliff_pair_delta_mae']:.3f} | "
                f"sign={md['cliff_pair_sign_accuracy_pct']:.1f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
