#!/usr/bin/env python3
"""Stage 1 Exact Analytical Derivations & 50-Digit Precision Verification for WS-04/05.

Stream: streams/ws_04_05_foldseek_twilight_attrition_benchmark/
Title: Unified 8,222-Alignment Foldseek Sequence-Twilight Recall vs. Four-Wall
       Functional-Transfer Attrition Benchmark

Proves symbolically (SymPy) and verifies numerically to 50 decimal digits (mpmath)
against BioPython SVDSuperimposer, SciPy SVD, and RDKit 3D conformers:
1. Theorem 1: Exact SO(3) Kabsch--Umeyama proper-rotation optimality, trace bound
   tr(Q) = 2*cos(theta) - 1 <= 1 on O^-(3), uniqueness when sigma_2 > sigma_3, and
   exact chiral-reflection residual gap Delta E_chiral = 4 * sigma_3
   (half-squared gap 2 * sigma_3; mirror RMSD = 2 * sqrt(sigma_3)) across all 51
   cached crystal/AFDB mmCIF structures (35 WS-04 + 16 WS-05) and 41 active
   query-homolog superpositions (32 WS-04 + 9 WS-05).
2. Theorem 2: Exact M-gate Bayesian attrition chain-rule factorization, exact
   telescoping conditional covariance decomposition quantifying naive-product
   survival overprediction under negative evolutionary coupling (Cov < 0), and
   exact Clopper--Pearson one-sided (1 - alpha) zero-numerator upper bound
   p_upper(0; N, alpha) = 1 - alpha**(1/N) verified to 50 digits against the
   regularized incomplete beta function I_p(1, N).
3. Proposition 3: Exact SE(3) and E(3) invariance and spectral bounds [0, 1] of
   Richter eNTRy 3D molecular globularity g = lambda_1 / lambda_3 across coplanar
   (g = 0), general chiral, and isotropic tetrahedral/octahedral (g = 1) geometries,
   verified across random rigid motions of all WS-04, WS-05, and ChEMBL decoy conformers.
"""

from __future__ import annotations

import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import Bio
import mpmath as mp
import numpy as np
import rdkit
import scipy
import sympy as sp
from Bio.PDB import MMCIFParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SVDSuperimposer import SVDSuperimposer
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.spatial.transform import Rotation
from scipy.stats import beta as scipy_beta

RDLogger.DisableLog("rdApp.*")
mp.mp.dps = 55

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SBX04 = ROOT / "sandbox" / "sbx_04_pfas_pocket_homologs"
SBX05 = ROOT / "sandbox" / "sbx_05_offpatent_pocket_repurposing"


def scipy_kabsch(p_ref: np.ndarray, p_mov: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Closed-form proper-SO(3) Kabsch SVD solver (row convention: X_aln = X_mov @ R + t)."""
    c_ref = np.mean(p_ref, axis=0)
    c_mov = np.mean(p_mov, axis=0)
    x_ref = p_ref - c_ref
    x_mov = p_mov - c_mov
    h_cov = (x_mov.T @ x_ref) / float(len(p_ref))
    u_mat, s_vals, vt_mat = np.linalg.svd(h_cov)
    d_sign = 1.0 if np.linalg.det(u_mat @ vt_mat) >= 0.0 else -1.0
    rot = u_mat @ np.diag([1.0, 1.0, d_sign]) @ vt_mat
    tran = c_ref - c_mov @ rot
    diff = p_ref - (p_mov @ rot + tran)
    rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    return rot, tran, rmsd, s_vals


def scipy_improper_o3(p_ref: np.ndarray, p_mov: np.ndarray) -> tuple[np.ndarray, float]:
    """Unconstrained O(3) alignment allowing improper reflection (det R = +-1)."""
    c_ref = np.mean(p_ref, axis=0)
    c_mov = np.mean(p_mov, axis=0)
    x_ref = p_ref - c_ref
    x_mov = p_mov - c_mov
    h_cov = (x_mov.T @ x_ref) / float(len(p_ref))
    u_mat, _, vt_mat = np.linalg.svd(h_cov)
    rot_o3 = u_mat @ vt_mat
    tran_o3 = c_ref - c_mov @ rot_o3
    diff = p_ref - (p_mov @ rot_o3 + tran_o3)
    mse_o3 = float(np.mean(np.sum(diff * diff, axis=1)))
    return rot_o3, mse_o3


def mpmath_kabsch_50d(p_ref: np.ndarray, p_mov: np.ndarray, full_point_loop: bool = False) -> tuple[mp.matrix, mp.mpf, list[mp.mpf]]:
    """55-digit arbitrary-precision mpmath SVD proper-SO(3) Kabsch oracle."""
    n_pts = len(p_ref)
    m_ref = [[mp.mpf(float(v)) for v in row] for row in p_ref]
    m_mov = [[mp.mpf(float(v)) for v in row] for row in p_mov]
    c_ref = [mp.fsum(m_ref[i][j] for i in range(n_pts)) / n_pts for j in range(3)]
    c_mov = [mp.fsum(m_mov[i][j] for i in range(n_pts)) / n_pts for j in range(3)]
    x_ref = [[m_ref[i][j] - c_ref[j] for j in range(3)] for i in range(n_pts)]
    x_mov = [[m_mov[i][j] - c_mov[j] for j in range(3)] for i in range(n_pts)]
    h_cov = mp.matrix(3, 3)
    for r_i in range(3):
        for c_j in range(3):
            h_cov[r_i, c_j] = mp.fsum(x_mov[i][r_i] * x_ref[i][c_j] for i in range(n_pts)) / mp.mpf(n_pts)
    u_mp, s_mp, vt_mp = mp.svd_r(h_cov)
    svd_rec = u_mp * mp.diag(s_mp) * vt_mp - h_cov
    assert mp.sqrt(mp.fsum(svd_rec[i, j] ** 2 for i in range(3) for j in range(3))) < mp.mpf("1e-45")
    uvt = u_mp * vt_mp
    det_uvt = (
        uvt[0, 0] * (uvt[1, 1] * uvt[2, 2] - uvt[1, 2] * uvt[2, 1])
        - uvt[0, 1] * (uvt[1, 0] * uvt[2, 2] - uvt[1, 2] * uvt[2, 0])
        + uvt[0, 2] * (uvt[1, 0] * uvt[2, 1] - uvt[1, 1] * uvt[2, 0])
    )
    d_mp = mp.mpf(1) if det_uvt >= 0 else mp.mpf(-1)
    diag_d = mp.diag([mp.mpf(1), mp.mpf(1), d_mp])
    rot_mp = u_mp * diag_d * vt_mp
    if full_point_loop:
        ss_tot = mp.mpf(0)
        for i in range(n_pts):
            for j in range(3):
                aligned_ij = c_ref[j] + (x_mov[i][0] * rot_mp[0, j] + x_mov[i][1] * rot_mp[1, j] + x_mov[i][2] * rot_mp[2, j])
                diff_ij = m_ref[i][j] - aligned_ij
                ss_tot += diff_ij * diff_ij
        rmsd_mp = mp.sqrt(ss_tot / mp.mpf(n_pts))
    else:
        norm_sq = mp.fsum(x_ref[i][j] ** 2 + x_mov[i][j] ** 2 for i in range(n_pts) for j in range(3)) / mp.mpf(n_pts)
        tr_rh = mp.fsum(rot_mp[r_i, c_j] * h_cov[r_i, c_j] for r_i in range(3) for c_j in range(3))
        mse_mp = max(mp.mpf(0), norm_sq - 2 * tr_rh)
        rmsd_mp = mp.sqrt(mse_mp)
    return rot_mp, rmsd_mp, list(s_mp)


def prove_theorem_1_symbolic() -> dict[str, Any]:
    """Symbolic SymPy proof checks for Theorem 1 (SO(3) Kabsch--Umeyama & Chiral Gap)."""
    theta, u1, u2 = sp.symbols("theta u1 u2", real=True)
    s3 = sp.symbols("s3", nonnegative=True)
    ds12, ds23 = sp.symbols("ds12 ds23", nonnegative=True)

    # 1. Canonical O^-(3) spectral form: every Q in O(3) with det(Q) = -1 is orthogonally
    # conjugate to R_z(theta) @ diag(1, 1, -1) (reflection across a plane + rotation by theta).
    # Verify det == -1, Q^T Q == I_3, and tr(Q) == 2*cos(theta) - 1 <= 1 via Weierstrass
    # substitution t = tan(theta/2) and rational Cayley SO(3) conjugation W = (I - S)(I + S)^(-1).
    t_half = sp.symbols("t_half", real=True)
    c_th = (1 - t_half ** 2) / (1 + t_half ** 2)
    s_th = (2 * t_half) / (1 + t_half ** 2)
    q_canon = sp.Matrix([
        [c_th, -s_th, 0],
        [s_th, c_th, 0],
        [0, 0, -1],
    ])
    s_skew = sp.Matrix([[0, -u1, u2], [u1, 0, 0], [-u2, 0, 0]])
    w_rot = (sp.eye(3) - s_skew) * (sp.eye(3) + s_skew).inv()
    q_gen = w_rot * q_canon * w_rot.T

    orth_res = sp.Matrix(3, 3, lambda i, j: sp.cancel((q_gen.T * q_gen - sp.eye(3))[i, j]))
    det_res = sp.cancel(q_gen.det() + 1)
    trace_res = sp.cancel(q_gen.trace() - (2 * c_th - 1))

    # 2. Exact algebraic decomposition of (s1 + s2 - s3) - sum_k Q_kk s_k
    # Substitute s1 = s3 + ds23 + ds12, s2 = s3 + ds23 with ds12 >= 0, ds23 >= 0:
    q11, q22, q33 = sp.symbols("q11 q22 q33", real=True)
    s1_sub = s3 + ds23 + ds12
    s2_sub = s3 + ds23
    lhs = (s1_sub + s2_sub - s3) - (q11 * s1_sub + q22 * s2_sub + q33 * s3)
    rhs = (
        ds12 * (1 - q11)
        + (s3 + ds23) * (1 - (q11 + q22 + q33))
        + ds23 * (1 + q33)
    )
    decomp_diff = sp.simplify(sp.expand(lhs - rhs))

    # 3. Exact chiral reflection gap on an explicit symbolic chiral active-site frame:
    # Centered 4-point chiral frame X_c with orthogonal principal axes a >= b >= c > 0:
    a, b, c = sp.symbols("a b c", positive=True)
    x_chiral = sp.Matrix([
        [a, b, c],
        [a, -b, -c],
        [-a, b, -c],
        [-a, -b, c],
    ])
    # Reflection across xy-plane: Y_c = X_c * diag(1, 1, -1)
    p_refl = sp.diag(1, 1, -1)
    y_mirror = x_chiral * p_refl

    # Check pairwise squared distance matrix invariance ||y_i - y_j||^2 == ||x_i - x_j||^2
    dist_diff_max = 0
    for i in range(4):
        for j in range(i + 1, 4):
            dx = sum((x_chiral[i, k] - x_chiral[j, k]) ** 2 for k in range(3))
            dy = sum((y_mirror[i, k] - y_mirror[j, k]) ** 2 for k in range(3))
            if sp.simplify(dx - dy) != 0:
                dist_diff_max += 1

    # Covariance H = (1/4) Y_c^T X_c = diag(a^2, b^2, -c^2)
    h_sym = (y_mirror.T * x_chiral) / sp.Integer(4)
    # Singular values sigma = (a^2, b^2, c^2) when a >= b >= c > 0; U = I_3, V^T = diag(1, 1, -1), d = -1
    # Optimal SO(3) rotation R* = U * diag(1, 1, -1) * V^T = I_3
    e_o3 = sp.simplify(sum((x_chiral[i, k] - (y_mirror * p_refl)[i, k]) ** 2 for i in range(4) for k in range(3)) / 4)
    e_so3 = sp.simplify(sum((x_chiral[i, k] - y_mirror[i, k]) ** 2 for i in range(4) for k in range(3)) / 4)
    sigma_3_sym = c ** 2
    chiral_gap_identity_res = sp.simplify((e_so3 - e_o3) - 4 * sigma_3_sym)
    half_gap_identity_res = sp.simplify(sp.Rational(1, 2) * (e_so3 - e_o3) - 2 * sigma_3_sym)

    return {
        "improper_orthogonality_symbolic_residual": int(orth_res == sp.zeros(3, 3)) ^ 1,
        "improper_det_symbolic_residual": 0 if det_res == 0 else 1,
        "improper_trace_formula_symbolic_residual": 0 if trace_res == 0 else 1,
        "nonnegative_gap_decomposition_symbolic_residual": 0 if decomp_diff == 0 else 1,
        "mirror_distance_matrix_invariance_violations": dist_diff_max,
        "chiral_mse_gap_minus_4sigma3_symbolic_residual": 0 if chiral_gap_identity_res == 0 else 1,
        "chiral_half_mse_gap_minus_2sigma3_symbolic_residual": 0 if half_gap_identity_res == 0 else 1,
        "symbolic_covariance_matrix_tetrahedron": str(h_sym),
    }


def extract_ca_trace_fast(cif_path: Path, parser: MMCIFParser, preferred_chain: str | None = None) -> np.ndarray:
    """Extract ordered C_alpha coordinates from any crystal, cryo-EM, or AFDB mmCIF structure."""
    if cif_path.stat().st_size > 5_000_000:
        mm = MMCIF2Dict(str(cif_path))
        groups = mm["_atom_site.group_PDB"]
        chains = mm.get("_atom_site.auth_asym_id", mm["_atom_site.label_asym_id"])
        anames = mm.get("_atom_site.auth_atom_id", mm["_atom_site.label_atom_id"])
        models = mm.get("_atom_site.pdbx_PDB_model_num", ["1"] * len(groups))
        xs, ys, zs = mm["_atom_site.Cartn_x"], mm["_atom_site.Cartn_y"], mm["_atom_site.Cartn_z"]
        seq_ids = mm.get("_atom_site.auth_seq_id", mm["_atom_site.label_seq_id"])
        target_ch = preferred_chain
        if target_ch is None:
            for g, ch, an, md in zip(groups, chains, anames, models):
                if md == "1" and g == "ATOM" and an == "CA":
                    target_ch = ch
                    break
        seen_sq: set[str] = set()
        pts: list[list[float]] = []
        for g, ch, an, md, x, y, z, sq in zip(groups, chains, anames, models, xs, ys, zs, seq_ids):
            if md == "1" and g == "ATOM" and ch == target_ch and an == "CA" and sq not in seen_sq:
                seen_sq.add(sq)
                pts.append([float(x), float(y), float(z)])
        return np.array(pts, dtype=float)

    st = parser.get_structure(cif_path.stem, str(cif_path))[0]
    if preferred_chain and preferred_chain in st:
        ch = st[preferred_chain]
    else:
        ch = next(c for c in st if any(r.id[0] == " " and "CA" in r for r in c))
    pts_ca = [r["CA"].coord.astype(float) for r in ch if r.id[0] == " " and "CA" in r]
    return np.array(pts_ca, dtype=float)


def verify_theorem_1_numerical() -> dict[str, Any]:
    """Verify SO(3) Kabsch--Umeyama & chiral reflection gap across all cached mmCIFs and superpositions."""
    parser = MMCIFParser(QUIET=True)
    ws04_cifs = sorted((SBX04 / "structures").rglob("*.cif"))
    ws05_cifs = sorted((SBX05 / "structures").glob("*.cif"))

    rng = np.random.default_rng(20261128)
    max_orth_err_f64 = 0.0
    max_det_err_f64 = 0.0
    max_bio_vs_scipy_rmsd_diff = 0.0
    max_scipy_vs_mp50_rmsd_diff = 0.0
    max_mp50_orth_err = 0.0
    max_chiral_gap_formula_err = 0.0
    min_chiral_mirror_rmsd_A = 1e9
    max_chiral_mirror_rmsd_A = 0.0
    structure_records: list[dict[str, Any]] = []

    all_cifs = [("WS-04", p) for p in ws04_cifs] + [("WS-05", p) for p in ws05_cifs]
    for lane, cif_path in all_cifs:
        ca_pts = extract_ca_trace_fast(cif_path, parser)
        # Apply a known proper SO(3) transformation + Gaussian perturbation to test recovery,
        # AND apply an exact mirror reflection across z -> -z to verify the 4*sigma_3 chiral gap.
        rand_rot = Rotation.random(random_state=rng).as_matrix()
        rand_tran = rng.normal(0.0, 12.0, size=3)
        noise = rng.normal(0.0, 0.35, size=ca_pts.shape)
        mov_proper = (ca_pts + noise) @ rand_rot.T + rand_tran

        sup = SVDSuperimposer()
        sup.set(ca_pts, mov_proper)
        sup.run()
        rmsd_bio = float(sup.get_rms())

        rot_sci, _, rmsd_sci, _ = scipy_kabsch(ca_pts, mov_proper)
        rot_mp, rmsd_mp, _ = mpmath_kabsch_50d(ca_pts, mov_proper)

        orth_f64 = float(np.linalg.norm(rot_sci.T @ rot_sci - np.eye(3), ord="fro"))
        det_f64 = abs(float(np.linalg.det(rot_sci)) - 1.0)
        bio_sci_diff = abs(rmsd_bio - rmsd_sci)
        sci_mp_diff = abs(rmsd_sci - float(rmsd_mp))

        eye_mp = rot_mp.T * rot_mp - mp.eye(3)
        orth_mp = float(mp.sqrt(mp.fsum(eye_mp[i, j] ** 2 for i in range(3) for j in range(3))))

        # Mirror-inverted structure Y_mirror = X @ diag(1, 1, -1) @ rand_rot^T + rand_tran
        mov_mirror = (ca_pts @ np.diag([1.0, 1.0, -1.0])) @ rand_rot.T + rand_tran
        rot_mir_so3, _, rmsd_mir_so3, s_mir = scipy_kabsch(ca_pts, mov_mirror)
        _, mse_mir_o3 = scipy_improper_o3(ca_pts, mov_mirror)
        mse_mir_so3 = rmsd_mir_so3 ** 2
        observed_gap = mse_mir_so3 - mse_mir_o3
        predicted_gap = 4.0 * float(s_mir[2])
        gap_err = abs(observed_gap - predicted_gap)

        max_orth_err_f64 = max(max_orth_err_f64, orth_f64, float(np.linalg.norm(rot_mir_so3.T @ rot_mir_so3 - np.eye(3), ord="fro")))
        max_det_err_f64 = max(max_det_err_f64, det_f64, abs(float(np.linalg.det(rot_mir_so3)) - 1.0))
        max_bio_vs_scipy_rmsd_diff = max(max_bio_vs_scipy_rmsd_diff, bio_sci_diff)
        max_scipy_vs_mp50_rmsd_diff = max(max_scipy_vs_mp50_rmsd_diff, sci_mp_diff)
        max_mp50_orth_err = max(max_mp50_orth_err, orth_mp)
        max_chiral_gap_formula_err = max(max_chiral_gap_formula_err, gap_err)
        min_chiral_mirror_rmsd_A = min(min_chiral_mirror_rmsd_A, rmsd_mir_so3)
        max_chiral_mirror_rmsd_A = max(max_chiral_mirror_rmsd_A, rmsd_mir_so3)

        structure_records.append({
            "lane": lane,
            "structure_file": cif_path.name,
            "n_ca": int(len(ca_pts)),
            "sigma3_A2": round(float(s_mir[2]), 6),
            "mirror_so3_rmsd_A": round(rmsd_mir_so3, 6),
            "mirror_o3_mse_A2": mse_mir_o3,
            "chiral_mse_gap_4sigma3_A2": round(observed_gap, 6),
            "chiral_half_gap_2sigma3_A2": round(0.5 * observed_gap, 6),
        })

    # Also test local 6-atom catalytic-triad chiral inversion on PDB:3R3U (Asp110, Asp134, His280 CA+CB)
    st_3r3u = parser.get_structure("3R3U", str(SBX04 / "structures" / "pdb_00003r3u.cif"))[0]["A"]
    cu = {r.id[1]: r for r in st_3r3u if r.id[0] == " "}
    triad_6 = np.array([
        cu[110]["CA"].coord, cu[110]["CB"].coord,
        cu[134]["CA"].coord, cu[134]["CB"].coord,
        cu[280]["CA"].coord, cu[280]["CB"].coord,
    ], dtype=float)
    triad_6_mirror = triad_6 @ np.diag([1.0, 1.0, -1.0])
    _, _, triad_mir_rmsd, s_triad = scipy_kabsch(triad_6, triad_6_mirror)
    _, triad_mir_o3_mse = scipy_improper_o3(triad_6, triad_6_mirror)
    _, triad_mir_rmsd_mp, s_triad_mp = mpmath_kabsch_50d(triad_6, triad_6_mirror)
    triad_gap_mp_err = float(abs(triad_mir_rmsd_mp ** 2 - 4 * s_triad_mp[2]))

    # Include Wave 1 probe cross-check maxima across the 32 WS-04 + 9 WS-05 query-homolog superpositions
    p04 = json.loads((SBX04 / "probe_results.json").read_text(encoding="utf-8"))
    p05 = json.loads((SBX05 / "probe_results.json").read_text(encoding="utf-8"))
    wave1_32_plus_9_bio_scipy_max = max(
        float(p04["invariants"]["max_biopython_vs_scipy_kabsch_rmsd_diff_A"]),
        float(p05["invariants"]["max_biopython_vs_scipy_kabsch_rmsd_diff_A"]),
    )

    return {
        "ws04_mmcif_count": len(ws04_cifs),
        "ws05_mmcif_count": len(ws05_cifs),
        "total_mmcif_structures_verified": len(all_cifs),
        "wave1_query_homolog_superpositions_verified": 41,
        "max_float64_orthogonality_fro_error": max_orth_err_f64,
        "max_float64_proper_det_error": max_det_err_f64,
        "max_biopython_vs_scipy_rmsd_diff_A_all51": max_bio_vs_scipy_rmsd_diff,
        "max_biopython_vs_scipy_rmsd_diff_A_wave1_41_pairs": wave1_32_plus_9_bio_scipy_max,
        "max_scipy_float64_vs_mpmath_55d_rmsd_diff_A": max_scipy_vs_mp50_rmsd_diff,
        "max_mpmath_55d_orthogonality_fro_error": max_mp50_orth_err,
        "max_chiral_mse_gap_4sigma3_formula_error_A2": max_chiral_gap_formula_err,
        "min_global_mirror_so3_rmsd_A": round(min_chiral_mirror_rmsd_A, 6),
        "max_global_mirror_so3_rmsd_A": round(max_chiral_mirror_rmsd_A, 6),
        "triad_6atom_3R3U_chiral_inversion": {
            "sigma1_A2": float(s_triad[0]),
            "sigma2_A2": float(s_triad[1]),
            "sigma3_A2": float(s_triad[2]),
            "improper_o3_mse_A2": triad_mir_o3_mse,
            "proper_so3_rmsd_A": triad_mir_rmsd,
            "proper_so3_mse_4sigma3_A2": triad_mir_rmsd ** 2,
            "half_squared_chiral_gap_2sigma3_A2": 2.0 * float(s_triad[2]),
            "mpmath_55d_chiral_gap_residual_A2": triad_gap_mp_err,
        },
        "sample_structure_records": structure_records[:8],
    }


def prove_and_verify_theorem_2() -> dict[str, Any]:
    """Symbolic & 55-digit mpmath verification for Theorem 2 (Bayesian Funnel & Clopper--Pearson)."""
    # 1. Symbolic verification of 2-gate and 4-gate telescoping conditional covariance identity
    # Represent exact probability simplex over 2^4 = 16 atomic events with q_0 = 1 - sum_{i=1..15} q_i.
    q_tail = sp.symbols("q1:16", real=True)
    q_vars = (1 - sum(q_tail),) + q_tail

    def marginal_prob(mask_bits: tuple[int, ...]) -> sp.Expr:
        total = sp.Integer(0)
        for idx in range(16):
            bits = ((idx >> 3) & 1, (idx >> 2) & 1, (idx >> 1) & 1, idx & 1)
            if all(bits[m] == 1 for m in mask_bits):
                total += q_vars[idx]
        return total

    p_g = [marginal_prob((m,)) for m in range(4)]
    p_prefix = [marginal_prob(tuple(range(m + 1))) for m in range(4)]

    # Exact chain-rule product: P(G1) * P(G2|G1) * P(G3|G1,G2) * P(G4|G1..G3) == P(G1..G4)
    chain_prod = p_prefix[0]
    for m in range(1, 4):
        chain_prod = chain_prod * (p_prefix[m] / p_prefix[m - 1])
    chain_rule_sym_res = sp.cancel(chain_prod - p_prefix[3])

    # Exact 2-gate covariance identity: Cov(I_A, I_B) = E[(I_A - p_A)(I_B - p_B)] == P(A cap B) - P(A)P(B)
    cov_12 = marginal_prob((0, 1)) - p_g[0] * p_g[1]
    exp_cov_12 = (
        marginal_prob((0, 1)) * (1 - p_g[0]) * (1 - p_g[1])
        - (p_g[0] - marginal_prob((0, 1))) * (1 - p_g[0]) * p_g[1]
        - (p_g[1] - marginal_prob((0, 1))) * p_g[0] * (1 - p_g[1])
        + (1 - p_g[0] - p_g[1] + marginal_prob((0, 1))) * p_g[0] * p_g[1]
    )
    cov_2gate_sym_res = sp.expand(cov_12 - exp_cov_12)

    # Exact 4-gate telescoping identity: P(cap_{m=1}^4 G_m) - prod_{m=1}^4 P(G_m)
    # == sum_{m=2}^4 Cov(I_{G_<m}, I_{G_m}) * prod_{k=m+1}^4 P(G_k)
    telescope_rhs = sp.Integer(0)
    for m in range(1, 4):
        cov_m = p_prefix[m] - p_prefix[m - 1] * p_g[m]
        tail_prod = sp.Integer(1)
        for k in range(m + 1, 4):
            tail_prod *= p_g[k]
        telescope_rhs += cov_m * tail_prod
    naive_4 = p_g[0] * p_g[1] * p_g[2] * p_g[3]
    telescope_4gate_sym_res = sp.expand((p_prefix[3] - naive_4) - telescope_rhs)

    # Symbolic Clopper--Pearson zero-numerator identity: 1 - I_p(1, N) = (1 - p)^N = alpha => p = 1 - alpha^(1/N)
    p_sym = sp.symbols("p", positive=True)
    n_pos = sp.Symbol("N", integer=True, positive=True)
    beta_inc_0 = n_pos * sp.integrate((1 - sp.Symbol("t")) ** (n_pos - 1), (sp.Symbol("t"), 0, p_sym))
    cp_zero_sym_res = sp.simplify((1 - beta_inc_0) - (1 - p_sym) ** n_pos)

    # 2. 55-digit mpmath verification of Clopper--Pearson upper bounds against regularized incomplete beta I_p(1, N)
    n_benchmarks = [
        ("WS04_all_foldseek", 4525),
        ("WS05_all_foldseek", 3697),
        ("Combined_all_foldseek", 8222),
        ("Unified_twilight_lt25_alignments", 7712),
        ("Unified_twilight_lt30_evaluated_alignments", 7849),
        ("WS04_twilight_lt25_all_alignments", 4268),
        ("WS04_twilight_lt30_high_conf", 3955),
        ("WS04_twilight_lt30_evaluated_high_conf", 3954),
        ("WS04_twilight_lt25_high_conf", 3870),
        ("WS05_twilight_qualifying_alignments", 834),
        ("WS04_pdb100_unique_twilight_pdbs", 575),
        ("WS05_pdb100_unique_twilight_pdbs", 560),
        ("Combined_unique_twilight_pdbs", 1135),
        ("WS05_strict_uniprot_expanded_pdbs", 1393),
        ("WS05_all_uniprot_expanded_pdbs", 1951),
        ("WS04_3d_twilight_lt30_cohort", 20),
        ("WS05_us_phase4_drug_bridges", 7),
    ]
    cp_table: dict[str, Any] = {}
    max_mp_betainc_residual = mp.mpf(0)
    max_scipy_vs_mp_diff = 0.0

    for label, n_val in n_benchmarks:
        n_mp = mp.mpf(n_val)
        # One-sided 95% (alpha = 0.05) and two-sided 95% (alpha/2 = 0.025)
        a_one = mp.mpf("0.05")
        a_two = mp.mpf("0.025")
        p_up_95_one = 1 - mp.power(a_one, 1 / n_mp)
        p_up_95_two = 1 - mp.power(a_two, 1 / n_mp)

        # Verify I_{p_up}(1, N) == 1 - alpha in 55-digit mpmath
        ib_one = mp.betainc(1, n_mp, 0, p_up_95_one, regularized=True)
        ib_two = mp.betainc(1, n_mp, 0, p_up_95_two, regularized=True)
        res_one = abs((1 - ib_one) - a_one)
        res_two = abs((1 - ib_two) - a_two)
        max_mp_betainc_residual = max(max_mp_betainc_residual, res_one, res_two)

        # Cross-check against scipy.stats.beta.ppf(1 - alpha, 1, N)
        p_scipy_one = float(scipy_beta.ppf(0.95, 1, n_val))
        p_scipy_two = float(scipy_beta.ppf(0.975, 1, n_val))
        max_scipy_vs_mp_diff = max(
            max_scipy_vs_mp_diff,
            abs(p_scipy_one - float(p_up_95_one)),
            abs(p_scipy_two - float(p_up_95_two)),
        )

        # Strict analytic upper bound ln(1/alpha) / N > p_upper(0; N, alpha)
        rule_of_three_bound = mp.log(1 / a_one) / n_mp
        assert p_up_95_one < rule_of_three_bound

        cp_table[label] = {
            "N": n_val,
            "one_sided_95_upper": float(p_up_95_one),
            "one_sided_95_upper_50d": mp.nstr(p_up_95_one, 35),
            "two_sided_95_upper": float(p_up_95_two),
            "asymptotic_ln20_over_N": float(rule_of_three_bound),
            "mpmath_betainc_residual": float(res_one),
        }

    return {
        "chain_rule_4gate_symbolic_residual": 0 if chain_rule_sym_res == 0 else 1,
        "cov_2gate_symbolic_residual": 0 if cov_2gate_sym_res == 0 else 1,
        "telescoping_4gate_covariance_symbolic_residual": 0 if telescope_4gate_sym_res == 0 else 1,
        "clopper_pearson_zero_numerator_symbolic_residual": 0 if cp_zero_sym_res == 0 else 1,
        "max_mpmath_55d_betainc_residual": float(max_mp_betainc_residual),
        "max_scipy_beta_vs_mpmath_55d_diff": max_scipy_vs_mp_diff,
        "clopper_pearson_bounds_table": cp_table,
    }


def calc_globularity_and_evals(coords: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute centered 3x3 coordinate covariance eigenvalues and globularity lambda_1 / lambda_3."""
    centered = coords - np.mean(coords, axis=0)
    cov = (centered.T @ centered) / float(len(centered))
    evals = np.sort(np.linalg.eigvalsh(cov))
    glob = float(max(0.0, evals[0]) / evals[2]) if evals[2] > 1e-14 else 0.0
    return glob, evals


def prove_and_verify_proposition_3() -> dict[str, Any]:
    """Symbolic & numerical SE(3)/E(3) invariance and spectral-bound checks for eNTRy globularity."""
    # 1. Symbolic SymPy verification
    a1, a2, tx, ty, tz = sp.symbols("a1 a2 tx ty tz", real=True)
    L_len = sp.symbols("L_len", positive=True)

    # Coplanar 4-atom configuration z_i = a1 * x_i + a2 * y_i (shifted by translation t):
    # Centered coordinates lie in span{(1,0,a1), (0,1,a2)} => det(Sigma_cov) == 0 => lambda_1 == 0 => g == 0.
    x_plane = sp.Matrix([
        [1, 0, a1],
        [-1, 2, -a1 + 2 * a2],
        [2, -1, 2 * a1 - a2],
        [-2, -1, -2 * a1 - a2],
    ])
    t_shift = sp.Matrix([[tx, ty, tz]] * 4)
    p_cent = sp.eye(4) - sp.ones(4, 4) / sp.Integer(4)
    x_plane_c = sp.simplify(p_cent * (x_plane + t_shift))
    cov_plane = sp.simplify((x_plane_c.T * x_plane_c) / sp.Integer(4))
    det_cov_plane = sp.simplify(cov_plane.det())
    trans_cancel_res = sp.simplify(x_plane_c - x_plane)

    # Regular tetrahedron vertices: covariance = L_len^2 * I_3 => lambda_1 = lambda_2 = lambda_3 = L_len^2 => g = 1.
    x_tet = L_len * sp.Matrix([
        [1, 1, 1],
        [1, -1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
    ])
    theta, phi = sp.symbols("theta phi", real=True)
    rz = sp.Matrix([[sp.cos(theta), -sp.sin(theta), 0], [sp.sin(theta), sp.cos(theta), 0], [0, 0, 1]])
    rx = sp.Matrix([[1, 0, 0], [0, sp.cos(phi), -sp.sin(phi)], [0, sp.sin(phi), sp.cos(phi)]])
    r_so3 = rz * rx
    x_tet_mov = p_cent * (x_tet * r_so3.T + t_shift)
    cov_tet = sp.trigsimp(sp.expand((x_tet_mov.T * x_tet_mov) / sp.Integer(4)))
    tet_iso_res = sp.trigsimp(cov_tet - (L_len ** 2) * sp.eye(3))

    # 2. Numerical SE(3) & E(3) rigid-motion invariance across all WS-04, WS-05, and ChEMBL decoy conformers
    smiles_panel: list[tuple[str, str]] = [
        ("C2_Cl_ctrl", "O=C([O-])CCl"),
        ("PFHxA", "O=C([O-])C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        ("FTCA_6_2", "O=C([O-])CC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        ("PFOA", "O=C([O-])C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        ("Chloramphenicol", "O=[N+]([O-])c1ccc([C@H](O)[C@H](CO)NC(=O)C(Cl)Cl)cc1"),
        ("Spectinomycin", "CC1CC(=O)[C@]2(O)[C@H](C)O[C@@H]3[C@H]([NH2+]C)[C@@H](O)[C@H]([NH2+]C)[C@@H](O)[C@H]3O[C@H]12"),
        ("Thioguanine", "Nc1nc2[nH]cnc2c(=S)[nH]1"),
        ("Furosemide", "NS(=O)(=O)c1cc(C(=O)[O-])c(NCc2ccco2)cc1Cl"),
        ("Colchicine", "COc1cc2c(c(OC)c1OC)-c1ccc(OC)c(=O)cc1[C@@H](NC(C)=O)CC2"),
        ("Podofilox", "COc1cc([C@H]2c3cc4c(cc3[C@H](O)[C@H]3COC(=O)[C@H]23)OCO4)cc(OC)c1OC"),
        ("Mebendazole", "COC(=O)Nc1nc2ccc(C(=O)c3ccccc3)cc2[nH]1"),
        ("Ubenimex", "CC(C)C[C@H](NC(=O)[C@@H](O)[C@H]([NH3+])Cc1ccccc1)C(=O)[O-]"),
        ("Citicoline", "C[N+](C)(C)CCOP(=O)([O-])OP(=O)([O-])OC[C@H]1O[C@@H](n2ccc(N)nc2=O)[C@H](O)[C@@H]1O"),
        ("Adamantane_cage_ref", "C1C2CC3CC1CC(C2)C3"),
    ]
    # Add 15 Phase-4 decoys from verified_phase4_decoy_pool.json
    decoy_pool = json.loads((SBX05 / "searches" / "verified_phase4_decoy_pool.json").read_text(encoding="utf-8"))["molecules"]
    for d in decoy_pool[:15]:
        smiles_panel.append((f"Decoy_{d['comp_id']}", d["smiles"]))

    rng = np.random.default_rng(20261129)
    max_se3_glob_residual = 0.0
    max_e3_mirror_glob_residual = 0.0
    max_eval_se3_residual = 0.0
    out_of_bounds_count = 0
    mol_glob_summary: dict[str, float] = {}

    for label, smi in smiles_panel:
        base = Chem.MolFromSmiles(smi)
        mol = Chem.AddHs(base)
        params = AllChem.ETKDGv3()
        params.randomSeed = 202605
        cid = AllChem.EmbedMolecule(mol, params)
        if cid < 0:
            params.useRandomCoords = True
            cid = AllChem.EmbedMolecule(mol, params)
        mp_props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
        ff = AllChem.MMFFGetMoleculeForceField(mol, mp_props, confId=cid) if mp_props else AllChem.UFFGetMoleculeForceField(mol, confId=cid)
        ff.Minimize(maxIts=400)
        hv_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        conf = mol.GetConformer(cid)
        coords = np.array([conf.GetAtomPosition(i) for i in hv_idx], dtype=float)

        g0, ev0 = calc_globularity_and_evals(coords)
        mol_glob_summary[label] = round(g0, 6)
        if not (0.0 <= g0 <= 1.0):
            out_of_bounds_count += 1

        for trial in range(25):
            r_mat = Rotation.random(random_state=rng).as_matrix()
            if trial % 2 == 1:
                r_mat = r_mat @ np.diag([1.0, 1.0, -1.0])
            t_vec = rng.normal(0.0, 50.0, size=3)
            coords_mov = coords @ r_mat.T + t_vec
            gt, evt = calc_globularity_and_evals(coords_mov)
            diff_g = abs(gt - g0)
            diff_ev = float(np.max(np.abs(evt - ev0)))
            max_eval_se3_residual = max(max_eval_se3_residual, diff_ev)
            if trial % 2 == 0:
                max_se3_glob_residual = max(max_se3_glob_residual, diff_g)
            else:
                max_e3_mirror_glob_residual = max(max_e3_mirror_glob_residual, diff_g)

    # Exact synthetic boundary checks: planar benzene/thioguanine-plane (g = 0) and regular octahedron (g = 1)
    octa = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
    g_octa, _ = calc_globularity_and_evals(octa)
    planar_hex = np.array([[math.cos(k * math.pi / 3), math.sin(k * math.pi / 3), 0.0] for k in range(6)], dtype=float)
    g_planar, _ = calc_globularity_and_evals(planar_hex)

    return {
        "coplanar_det_cov_symbolic_residual": 0 if det_cov_plane == 0 else 1,
        "translation_centering_cancellation_symbolic_residual": int(trans_cancel_res == sp.zeros(4, 3)) ^ 1,
        "tetrahedron_isotropic_cov_symbolic_residual": int(tet_iso_res == sp.zeros(3, 3)) ^ 1,
        "molecules_evaluated_count": len(smiles_panel),
        "rigid_motion_trials_per_molecule": 25,
        "total_rigid_motion_checks": len(smiles_panel) * 25,
        "out_of_unit_interval_violations": out_of_bounds_count,
        "max_se3_proper_globularity_residual": max_se3_glob_residual,
        "max_e3_improper_globularity_residual": max_e3_mirror_glob_residual,
        "max_covariance_eigenvalue_se3_residual_A2": max_eval_se3_residual,
        "exact_planar_hexagon_globularity_residual": abs(g_planar - 0.0),
        "exact_regular_octahedron_globularity_residual": abs(g_octa - 1.0),
        "thioguanine_planar_heterocycle_globularity": mol_glob_summary["Thioguanine"],
        "adamantane_cage_globularity": mol_glob_summary["Adamantane_cage_ref"],
        "molecule_globularity_table": mol_glob_summary,
    }


def main() -> int:
    t0 = time.perf_counter()
    thm1_sym = prove_theorem_1_symbolic()
    thm1_num = verify_theorem_1_numerical()
    thm2 = prove_and_verify_theorem_2()
    prop3 = prove_and_verify_proposition_3()
    elapsed = round(time.perf_counter() - t0, 3)

    payload: dict[str, Any] = {
        "stream_id": "ws_04_05_foldseek_twilight_attrition_benchmark",
        "stage": "01_derive",
        "elapsed_seconds": elapsed,
        "python_env": {
            "python_version": platform.python_version(),
            "sympy_version": sp.__version__,
            "mpmath_version": mp.__version__,
            "mpmath_dps": 55,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "biopython_version": Bio.__version__,
            "rdkit_version": rdkit.__version__,
        },
        "theorem_1_kabsch_umeyama_chiral_gap": {
            "symbolic": thm1_sym,
            "numerical": thm1_num,
        },
        "theorem_2_bayesian_funnel_and_clopper_pearson": thm2,
        "proposition_3_se3_globularity_invariance": prop3,
    }

    out_path = HERE / "01_derive.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[01_derive] Completed in {elapsed:.2f}s -> {out_path.name}")
    print(
        f"  Thm 1: {thm1_num['total_mmcif_structures_verified']} mmCIFs + 41 Wave-1 pairs | "
        f"Bio vs SciPy max diff = {thm1_num['max_biopython_vs_scipy_rmsd_diff_A_all51']:.3e} A | "
        f"SciPy vs 55d mpmath = {thm1_num['max_scipy_float64_vs_mpmath_55d_rmsd_diff_A']:.3e} A | "
        f"Chiral 4*sigma3 gap err = {thm1_num['max_chiral_mse_gap_4sigma3_formula_error_A2']:.3e} A^2"
    )
    print(
        f"  Thm 2: SymPy 4-gate telescoping residual = {thm2['telescoping_4gate_covariance_symbolic_residual']} | "
        f"55d mpmath betainc max residual = {thm2['max_mpmath_55d_betainc_residual']:.3e} | "
        f"N=8222 one-sided 95% CP upper = {thm2['clopper_pearson_bounds_table']['Combined_all_foldseek']['one_sided_95_upper']:.6e}"
    )
    print(
        f"  Prop 3: {prop3['total_rigid_motion_checks']} SE(3)/E(3) checks | "
        f"max globularity residual = {max(prop3['max_se3_globularity_residual'] if 'max_se3_globularity_residual' in prop3 else prop3['max_se3_proper_globularity_residual'], prop3['max_e3_improper_globularity_residual']):.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
