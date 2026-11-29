#!/usr/bin/env python3
"""Fast, path-independent smoke test suite for science-exploration.

Validates:
1. Frozen OpenAlex Structural-Hole Tournament baseline JSONs (SHA-256 + schema + top hole metrics).
2. Python syntax compilation (py_compile) across all tracked scripts in reproducibility/, sandbox/, streams/, and papers/.
3. Zero hardcoded '/Users/' absolute user-path leaks across reproducibility/, src/, streams/, and papers/.
4. Live algebraic, cheminformatics, optical, and geometric spot checks across all 4 formal streams (ws_01, ws_03, ws_02, ws_04_05).

Run from any working directory:
    /path/to/.venv/bin/python /path/to/reproducibility/run_smoke_tests.py
"""

from __future__ import annotations

import hashlib
import json
import math
import py_compile
import time
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from scipy import integrate, linalg

REPRO_DIR = Path(__file__).resolve().parent
REPO_ROOT = REPRO_DIR.parent

EXPECTED_TOURNAMENT_HASHES = {
    "openalex_structural_holes.json": "f8e95372c42ebe99cdcc3c80e20e795f5c9e92d7d7ddafa21ca1beda53bf133e",
    "verify_exact_tiabs.json": "827ff48c88d54828595c59e08eccb3bddcdaa4712a799bffbebaf3a43428fd3f",
    "verify_hypotheses.json": "9c99a8b5aaf713a00891f8246dd1e6b9b25bcd996c47be6387970cd96b2d4d98",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def check_tournament_baseline() -> str:
    t0 = time.perf_counter()
    bdir = REPRO_DIR / "tournament_baseline"
    for fname, expected_sha in EXPECTED_TOURNAMENT_HASHES.items():
        fpath = bdir / fname
        if not fpath.is_file():
            raise AssertionError(f"Missing tournament baseline file: {fpath}")
        actual_sha = sha256_file(fpath)
        if actual_sha != expected_sha:
            raise AssertionError(f"SHA-256 mismatch for {fname}: got {actual_sha}, expected {expected_sha}")

    holes = json.loads((bdir / "openalex_structural_holes.json").read_text(encoding="utf-8"))
    pairs = holes.get("pairs", [])
    if len(pairs) != 20 or len(holes.get("topics", {})) != 14:
        raise AssertionError("Unexpected topic/pair count in openalex_structural_holes.json")
    assert pairs[0]["pair"] == "T11520+T10281" and abs(pairs[0]["hole_score"] - 6.71) < 1e-6
    assert pairs[1]["pair"] == "T10281+T10211" and abs(pairs[1]["hole_score"] - 6.593) < 1e-6

    tiabs = json.loads((bdir / "verify_exact_tiabs.json").read_text(encoding="utf-8"))
    for zero_key in (
        "C1_TUR_x_SolidElectrolyte",
        "C2_ActivityCliff_x_Electrolyte",
        "C3_Foldseek_x_PFAS",
        "C4_EP_x_RadiativeCooling",
        "C5_Foldseek_x_DrugRepurposing_AMR",
    ):
        if tiabs.get(zero_key, {}).get("count_2020_2026") != 0:
            raise AssertionError(f"Expected 0 exact count for {zero_key}")

    return f"PASS (3 SHA-256 hashes verified, 14 topics, 20 pairs, 5 exact-zero gaps; {time.perf_counter() - t0:.2f}s)"


def check_py_compile_and_path_hygiene() -> str:
    t0 = time.perf_counter()
    compile_roots = [
        REPO_ROOT / "reproducibility",
        REPO_ROOT / "src",
        REPO_ROOT / "sandbox",
        REPO_ROOT / "streams",
        REPO_ROOT / "papers",
        REPO_ROOT / "tests",
    ]
    leak_roots = [
        REPO_ROOT / "reproducibility",
        REPO_ROOT / "src",
        REPO_ROOT / "streams",
        REPO_ROOT / "papers",
        REPO_ROOT / "tests",
    ]
    py_count = 0
    text_exts = {".py", ".json", ".md", ".tex", ".bib", ".toml", ".cff"}
    forbidden_prefix = "/" + "Users/"

    for sroot in compile_roots:
        if not sroot.exists():
            continue
        for path in sorted(sroot.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            py_compile.compile(str(path), doraise=True)
            py_count += 1

    for sroot in leak_roots:
        if not sroot.exists():
            continue
        for path in sorted(sroot.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix in text_exts:
                content = path.read_text(encoding="utf-8", errors="ignore")
                if path.resolve() != Path(__file__).resolve() and forbidden_prefix in content:
                    raise AssertionError(f"Hardcoded user path leak found in {path.relative_to(REPO_ROOT)}")

    return f"PASS ({py_count} Python files compiled, 0 user-path leaks; {time.perf_counter() - t0:.2f}s)"


def check_live_stream_invariants() -> str:
    t0 = time.perf_counter()

    # 1. Stream ws_01: Exact hypergeometric string expectation & high-frequency Fano multiplicity
    r01 = json.loads((REPO_ROOT / "streams" / "ws_01_tur_solid_electrolytes" / "results.json").read_text("utf-8"))
    m_lanes, l_sites, n_ions, m_str = 2, 5, 5, 3
    exact_n1110 = m_lanes * l_sites * math.comb(m_lanes * l_sites - m_str - 1, n_ions - m_str) / math.comb(
        m_lanes * l_sites, n_ions
    )
    assert abs(exact_n1110 - 25.0 / 42.0) == 0.0
    assert abs(r01["quantities"]["th1_combinatorial_N1110_eq_2x5_N5"]["value"] - exact_n1110) < 1e-15
    assert 2.999 < r01["quantities"]["bulk_F_HF_m3_A2p0"]["value"] < 3.001

    # 2. Stream ws_03: Exact 1D global descriptor degeneracy vs. chelate spacer topology (k_top = 3 vs 2)
    r03 = json.loads((REPO_ROOT / "streams" / "ws_03_electrolyte_chelate_cliffs" / "results.json").read_text("utf-8"))
    mol_13 = Chem.MolFromSmiles("CCOCCCOC")  # 1-ethoxy-3-methoxypropane (6-ring chelate, k_top = 3)
    mol_12 = Chem.MolFromSmiles("CCOCCOCC")  # 1,2-diethoxyethane (5-ring glyme, k_top = 2)
    assert mol_13 is not None and mol_12 is not None
    assert abs(Descriptors.ExactMolWt(mol_13) - Descriptors.ExactMolWt(mol_12)) < 1e-12
    assert abs(rdMolDescriptors.CalcTPSA(mol_13) - rdMolDescriptors.CalcTPSA(mol_12)) < 1e-12
    o_13 = [a.GetIdx() for a in mol_13.GetAtoms() if a.GetAtomicNum() == 8]
    o_12 = [a.GetIdx() for a in mol_12.GetAtoms() if a.GetAtomicNum() == 8]
    assert len(Chem.rdmolops.GetShortestPath(mol_13, o_13[0], o_13[1])) - 1 == 4  # k_top = 3 -> R_chel = 6
    assert len(Chem.rdmolops.GetShortestPath(mol_12, o_12[0], o_12[1])) - 1 == 3  # k_top = 2 -> R_chel = 5
    assert r03["quantities"]["ma2025_gp_virtual_proxy_copies_purged"]["value"] == 76.0
    assert r03["quantities"]["ma2025_1M_soluble_cliffs_ge_0p50_lce20"]["value"] == 48.0

    # 3. Stream ws_02: Exact Zero-EP_N (2*pi/N) Butterworth area law & SU(1,1) Mobius contrast invariance
    r02 = json.loads(
        (REPO_ROOT / "streams" / "ws_02_ep_sum_rule_nogo_and_rectifier" / "results.json").read_text("utf-8")
    )
    for n_order, key in ((2, "th1_zero_ep2_area_over_gamma2"), (3, "th2_zero_ep3_area_over_gamma3")):
        c_n = 2.0 * math.sin(math.pi / (2 * n_order))
        num_area, _ = integrate.quad(lambda d, cn=c_n, nn=n_order: 1.0 / (1.0 + (d / cn) ** (2 * nn)), -np.inf, np.inf)
        assert abs(num_area - (2.0 * math.pi / n_order)) < 1e-11
        assert abs(r02["quantities"][key]["value"] - (2.0 * math.pi / n_order)) < 1e-15
    gamma_p, gamma_m = 0.31 - 0.44j, -0.52 + 0.29j
    psi = 0.73
    m_minus = cmath_mobius_crit(gamma_p, gamma_m, psi)
    inv_contrast = abs((gamma_m - gamma_p) / (1.0 - gamma_p.conjugate() * gamma_m)) ** 2
    assert abs((1.0 - (1.0 - abs(m_minus) ** 2)) - inv_contrast) < 1e-15

    # 4. Stream ws_04_05: Exact SO(3) Kabsch chiral-reflection 4*sigma_3 gap, E(3) globularity & Clopper--Pearson bound
    r45 = json.loads(
        (REPO_ROOT / "streams" / "ws_04_05_foldseek_twilight_attrition_benchmark" / "results.json").read_text("utf-8")
    )
    rng = np.random.default_rng(20261128)
    x_ref = rng.normal(size=(8, 3))
    x_ref -= x_ref.mean(axis=0, keepdims=True)
    y_mir = -x_ref  # Improper chiral inversion (det = -1)
    h_mat = (y_mir.T @ x_ref) / len(x_ref)
    u_m, s_vals, vt_m = linalg.svd(h_mat)
    d_sign = float(np.linalg.det(u_m @ vt_m))
    assert d_sign < 0.0
    r_so3 = u_m @ np.diag([1.0, 1.0, d_sign]) @ vt_m
    r_o3 = u_m @ vt_m
    mse_so3 = float(np.mean(np.sum((y_mir @ r_so3 - x_ref) ** 2, axis=1)))
    mse_o3 = float(np.mean(np.sum((y_mir @ r_o3 - x_ref) ** 2, axis=1)))
    assert abs((mse_so3 - mse_o3) - 4.0 * float(s_vals[2])) < 1e-14
    eig_x = np.linalg.eigvalsh((x_ref.T @ x_ref) / len(x_ref))
    q_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    x_rot = x_ref @ q_rot + np.array([4.2, -1.7, 9.3])
    x_rot_c = x_rot - x_rot.mean(axis=0, keepdims=True)
    eig_rot = np.linalg.eigvalsh((x_rot_c.T @ x_rot_c) / len(x_rot_c))
    assert abs((eig_x[0] / eig_x[2]) - (eig_rot[0] / eig_rot[2])) < 1e-14
    cp_7712 = 1.0 - (0.05 ** (1.0 / 7712.0))
    assert abs(r45["quantities"]["clopper_pearson_95_onesided_upper_bound_lt25_7712"]["value"] - cp_7712) < 1e-15
    assert abs(r45["quantities"]["unified_twilight_lt25_pdb_recall_ratio"]["value"] - (1135.0 / 70.0)) < 1e-12

    return f"PASS (4/4 formal streams algebraically & numerically spot-checked; {time.perf_counter() - t0:.2f}s)"


def cmath_mobius_crit(gamma_plus: complex, gamma_minus: complex, psi: float) -> complex:
    phase = complex(math.cos(psi), math.sin(psi))
    return phase * (gamma_plus - gamma_minus) / (1.0 - gamma_plus.conjugate() * gamma_minus)


def main() -> int:
    print("=" * 72)
    print("science-exploration: Reproducibility Smoke Test Suite")
    print("=" * 72)
    checks = [
        ("1. Tournament Baseline Integrity", check_tournament_baseline),
        ("2. Syntax & Path-Leak Hygiene", check_py_compile_and_path_hygiene),
        ("3. Live 4-Stream Invariant Checks", check_live_stream_invariants),
    ]
    for label, fn in checks:
        res = fn()
        print(f"[OK] {label:34s} : {res}")
    print("-" * 72)
    print("ALL SMOKE TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
