#!/usr/bin/env python3
"""Self-contained, domain-modular smoke test suite for science-exploration-reproducibility (v2.0.0).

Validates:
1. Campaign baselines & scouts (SHA-256 OpenAlex + Serendipity JSONs + 10 Wave-1 scout capsules).
2. Claim Ledger integrity (24 claims incl. 10 permanently preserved RETRACTED claims) & zero em-dashes / path leaks.
3. Python syntax compilation across all scripts in the selected domain(s) and shared runtime helpers.
4. Domain capsule completeness (7 capsules across 6 realms: results.json kill-tests, standalone report.pdf)
   & live algebraic/numerical invariant checks.

Usage:
    python3 -B run_smoke_tests.py                                 # Verify entire archive (all 6 realms / 7 capsules)
    python3 -B run_smoke_tests.py --domain biophysics             # Verify a single scientific realm
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import py_compile
import time
from pathlib import Path

import numpy as np
from scipy import integrate, linalg

ARCHIVE_ROOT = Path(__file__).resolve().parent
EM_DASH = "\u2014"

EXPECTED_TOURNAMENT_HASHES = {
    "openalex_structural_holes.json": "f8e95372c42ebe99cdcc3c80e20e795f5c9e92d7d7ddafa21ca1beda53bf133e",
    "verify_exact_tiabs.json": "827ff48c88d54828595c59e08eccb3bddcdaa4712a799bffbebaf3a43428fd3f",
    "verify_hypotheses.json": "9c99a8b5aaf713a00891f8246dd1e6b9b25bcd996c47be6387970cd96b2d4d98",
}

EXPECTED_CAMPAIGN2_BASELINE_SHA = "897f98999d062a59d3a6ff9badf1d807548422244bdbf5adebe7f28334d5f37c"

EXPECTED_RETRACTED_CLAIMS = {
    "CLM-WS01-RET-01",
    "CLM-WS02-RET-01",
    "CLM-WS03-RET-01",
    "CLM-WS04-RET-01",
    "CLM-WS05-RET-01",
    "CLM-WS06-RET-01",
    "CLM-WS07-RET-01",
    "CLM-WS08-RET-01",
    "CLM-WS09-RET-01",
    "CLM-WS10-RET-01",
    "CLM-WS11-RET-01",
    "CLM-WS12-RET-01",
    "CLM-WS13-RET-01",
}

DOMAIN_CAPSULES: dict[str, list[Path]] = {
    "condensed-matter": [
        ARCHIVE_ROOT / "domains" / "condensed-matter" / "superionic-shot-noise-tur",
    ],
    "cheminformatics": [
        ARCHIVE_ROOT / "domains" / "cheminformatics" / "zero-fluorine-electrolyte-cliffs",
        ARCHIVE_ROOT / "domains" / "cheminformatics" / "bipartite-hodge-chembl-curation",
        ARCHIVE_ROOT / "domains" / "cheminformatics" / "formal-farkas-iis-chembl-curation",
    ],
    "materials-informatics": [
        ARCHIVE_ROOT / "domains" / "materials-informatics" / "throat-vcg-mof-prescreening",
    ],
    "biophysics": [
        ARCHIVE_ROOT / "domains" / "biophysics" / "dyson-schur-floquet-enzyme-nogo",
    ],
    "photonics": [
        ARCHIVE_ROOT / "domains" / "photonics" / "nonreciprocal-ep-sum-rule",
    ],
    "structural-biology": [
        ARCHIVE_ROOT / "domains" / "structural-biology" / "foldseek-twilight-attrition-benchmark",
        ARCHIVE_ROOT / "domains" / "structural-biology" / "archaeal-nife4s4-co2r-twilight-boundary",
    ],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _assert_finite_json(obj: object, label: str) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float {obj!r} in {label}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_json(v, f"{label}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_finite_json(item, f"{label}[{idx}]")


def check_campaigns_and_ledger() -> str:
    t0 = time.perf_counter()
    c1_dir = ARCHIVE_ROOT / "campaigns" / "2026-11-openalex-structural-holes"
    b1_dir = c1_dir / "tournament_baseline"
    for fname, expected_sha in EXPECTED_TOURNAMENT_HASHES.items():
        fpath = b1_dir / fname
        if not fpath.is_file():
            raise AssertionError(f"Missing tournament baseline file: {fpath}")
        if sha256_file(fpath) != expected_sha:
            raise AssertionError(f"SHA-256 mismatch for {fname}")

    holes = json.loads((b1_dir / "openalex_structural_holes.json").read_text("utf-8"))
    pairs = holes.get("pairs", [])
    assert len(pairs) == 20 and len(holes.get("topics", {})) == 14
    assert pairs[0]["pair"] == "T11520+T10281" and abs(pairs[0]["hole_score"] - 6.71) < 1e-6

    probes_c1 = sorted((c1_dir / "scouts").glob("sbx_*/probe_results.json"))
    if len(probes_c1) != 5:
        raise AssertionError(f"Expected 5 Campaign-1 Wave-1 scout files, found {len(probes_c1)}")

    c2_dir = ARCHIVE_ROOT / "campaigns" / "2026-11-serendipity-convergences"
    c2_base = c2_dir / "serendipity_campaign2_baseline.json"
    if not c2_base.is_file():
        raise AssertionError(f"Missing Campaign-2 baseline file: {c2_base}")
    if sha256_file(c2_base) != EXPECTED_CAMPAIGN2_BASELINE_SHA:
        raise AssertionError("SHA-256 mismatch for serendipity_campaign2_baseline.json")
    c2_data = json.loads(c2_base.read_text("utf-8"))
    assert len(c2_data.get("lanes", [])) == 5

    probes_c2 = sorted((c2_dir / "scouts").glob("sbx_*/probe_results.json"))
    if len(probes_c2) != 5:
        raise AssertionError(f"Expected 5 Campaign-2 Wave-1 scout files, found {len(probes_c2)}")

    c3_dir = ARCHIVE_ROOT / "campaigns" / "2026-11-campaign3-triadic-holes"
    c3_base = c3_dir / "triadic_tournament_results.json"
    if not c3_base.is_file():
        raise AssertionError(f"Missing Campaign-3 tournament file: {c3_base}")
    probes_c3 = sorted((c3_dir / "scouts").glob("sbx_*/probe_results.json"))
    if len(probes_c3) != 3:
        raise AssertionError(f"Expected 3 Campaign-3 Wave-1 scout files, found {len(probes_c3)}")

    for p in [*probes_c1, *probes_c2, *probes_c3]:
        _assert_finite_json(json.loads(p.read_text("utf-8")), str(p.relative_to(ARCHIVE_ROOT)))

    ledger = json.loads((ARCHIVE_ROOT / "ledger" / "claims.json").read_text("utf-8"))
    _assert_finite_json(ledger, "ledger/claims.json")
    claims = ledger.get("claims", [])
    retracted_ids = {c["id"] for c in claims if c.get("status") == "RETRACTED" and c.get("retraction_reason")}
    if not EXPECTED_RETRACTED_CLAIMS.issubset(retracted_ids):
        raise AssertionError(f"Missing preserved RETRACTED claims: {EXPECTED_RETRACTED_CLAIMS - retracted_ids}")

    return (
        f"PASS (4 SHA-256 campaign baselines + Campaign 3 triadic baseline, 13/13 scouts, {len(claims)} claims incl. "
        f"{len(retracted_ids)} RETRACTED; {time.perf_counter() - t0:.2f}s)"
    )


def check_hygiene(selected_domains: list[str]) -> str:
    t0 = time.perf_counter()
    capsule_dirs = [cdir for d in selected_domains for cdir in DOMAIN_CAPSULES[d]]
    scan_paths = [
        ARCHIVE_ROOT / "README.md",
        ARCHIVE_ROOT / "src",
        ARCHIVE_ROOT / "ledger",
        ARCHIVE_ROOT / "campaigns",
        *capsule_dirs,
    ]

    py_count = 0
    doc_count = 0
    forbidden_prefix = "/" + "Users/"
    text_exts = {".py", ".json", ".md", ".toml", ".cff"}

    for item in scan_paths:
        if not item.exists():
            continue
        files = [item] if item.is_file() else sorted(item.rglob("*"))
        for path in files:
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix == ".py":
                py_compile.compile(str(path), doraise=True)
                py_count += 1
            if path.suffix in text_exts:
                txt = path.read_text("utf-8", errors="ignore")
                if path.resolve() != Path(__file__).resolve() and forbidden_prefix in txt:
                    raise AssertionError(f"Hardcoded user path leak in {path.relative_to(ARCHIVE_ROOT)}")
                if path.suffix == ".md":
                    doc_count += 1
                    if EM_DASH in txt:
                        raise AssertionError(f"Unicode em-dash in {path.relative_to(ARCHIVE_ROOT)}")

    return f"PASS ({py_count} Python scripts compiled, {doc_count} Markdown docs 0 em-dashes/path-leaks; {time.perf_counter() - t0:.2f}s)"


def _verify_capsule_common(cdir: Path) -> dict:
    pdf_path = cdir / "report.pdf"
    res_path = cdir / "results.json"
    readme_path = cdir / "README.md"
    zenodo_path = cdir / "zenodo.json"
    if not pdf_path.is_file() or pdf_path.stat().st_size < 500_000:
        raise AssertionError(f"Missing or truncated report.pdf in {cdir.relative_to(ARCHIVE_ROOT)}")
    if not readme_path.is_file():
        raise AssertionError(f"Missing README.md in {cdir.relative_to(ARCHIVE_ROOT)}")
    readme_txt = readme_path.read_text("utf-8")
    for req_marker in (
        "## Plain-Language Summary",
        "**The everyday question.**",
        "**What failed and what worked.**",
        "**Why it matters.**",
    ):
        if req_marker not in readme_txt:
            raise AssertionError(f"{readme_path.relative_to(ARCHIVE_ROOT)} missing {req_marker!r}")
    if not zenodo_path.is_file():
        raise AssertionError(f"Missing zenodo.json in {cdir.relative_to(ARCHIVE_ROOT)}")
    zenodo_spec = json.loads(zenodo_path.read_text("utf-8"))
    if "Plain-Language Summary" not in zenodo_spec.get("metadata", {}).get("description", ""):
        raise AssertionError(f"{zenodo_path.relative_to(ARCHIVE_ROOT)} missing Plain-Language Summary in metadata.description")
    data = json.loads(res_path.read_text("utf-8"))
    _assert_finite_json(data, str(res_path.relative_to(ARCHIVE_ROOT)))
    assert data.get("status") == "verified"
    kts = data.get("verification", {}).get("kill_tests", [])
    assert len(kts) >= 3 and all(kt.get("passed") is True for kt in kts)
    return data


def _check_condensed_matter() -> None:
    r01 = _verify_capsule_common(DOMAIN_CAPSULES["condensed-matter"][0])
    m_lanes, l_sites, n_ions, m_str = 2, 5, 5, 3
    exact_n1110 = m_lanes * l_sites * math.comb(m_lanes * l_sites - m_str - 1, n_ions - m_str) / math.comb(
        m_lanes * l_sites, n_ions
    )
    assert abs(exact_n1110 - 25.0 / 42.0) == 0.0
    assert abs(r01["quantities"]["th1_combinatorial_N1110_eq_2x5_N5"]["value"] - exact_n1110) < 1e-15
    assert 2.999 < r01["quantities"]["bulk_F_HF_m3_A2p0"]["value"] < 3.001


def _check_cheminformatics() -> None:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors

    # Study 1: zero-fluorine-electrolyte-cliffs (WS-03)
    cdir_03 = DOMAIN_CAPSULES["cheminformatics"][0]
    r03 = _verify_capsule_common(cdir_03)
    assert (cdir_03 / "pfas_free_candidate_dossier.csv").is_file()
    mol_13 = Chem.MolFromSmiles("CCOCCCOC")
    mol_12 = Chem.MolFromSmiles("CCOCCOCC")
    assert mol_13 is not None and mol_12 is not None
    assert abs(Descriptors.ExactMolWt(mol_13) - Descriptors.ExactMolWt(mol_12)) < 1e-12
    assert abs(rdMolDescriptors.CalcTPSA(mol_13) - rdMolDescriptors.CalcTPSA(mol_12)) < 1e-12
    o_13 = [a.GetIdx() for a in mol_13.GetAtoms() if a.GetAtomicNum() == 8]
    o_12 = [a.GetIdx() for a in mol_12.GetAtoms() if a.GetAtomicNum() == 8]
    assert len(Chem.rdmolops.GetShortestPath(mol_13, o_13[0], o_13[1])) - 1 == 4
    assert len(Chem.rdmolops.GetShortestPath(mol_12, o_12[0], o_12[1])) - 1 == 3
    assert r03["quantities"]["ma2025_gp_virtual_proxy_copies_purged"]["value"] == 76.0
    assert r03["quantities"]["ma2025_1M_soluble_cliffs_ge_0p50_lce20"]["value"] == 48.0

    # Study 2: bipartite-hodge-chembl-curation (WS-08)
    cdir_08 = DOMAIN_CAPSULES["cheminformatics"][1]
    r08 = _verify_capsule_common(cdir_08)
    assert (cdir_08 / "forensic_collision_catalog.csv").is_file()
    # Live bipartite Hodge K_{3,2} (3 molecules x 2 assays, b_1 = 2) orthogonal split & offset annihilation
    b_inc = np.zeros((5, 6), dtype=float)
    edges = [(0, 3), (1, 3), (2, 3), (0, 4), (1, 4), (2, 4)]
    for e_idx, (m_i, a_j) in enumerate(edges):
        b_inc[m_i, e_idx] = 1.0
        b_inc[a_j, e_idx] = -1.0
    p_cut = b_inc.T @ linalg.pinv(b_inc @ b_inc.T) @ b_inc
    p_cyc = np.eye(6) - p_cut
    rng = np.random.default_rng(20261130)
    y_obs = rng.normal(size=6)
    phi_pot = np.array([2.1, -0.7, 1.4, -3.5, 4.9])
    assert abs(float(np.dot(y_obs, y_obs)) - float(np.dot(p_cut @ y_obs, p_cut @ y_obs) + np.dot(p_cyc @ y_obs, p_cyc @ y_obs))) < 1e-13
    assert float(np.linalg.norm(p_cyc @ (b_inc.T @ phi_pot))) < 1e-13
    assert r08["quantities"]["n_total_cohorts"]["value"] == 14.0
    assert abs(r08["quantities"]["chembl_assay_biconnected_pair_pct"]["value"] - 1.9594) < 1e-6

    # Study 3: formal-farkas-iis-chembl-curation (WS-12)
    from fractions import Fraction

    cdir_12 = DOMAIN_CAPSULES["cheminformatics"][2]
    r12 = _verify_capsule_common(cdir_12)
    assert (cdir_12 / "iis_certificate_catalog.csv").is_file()
    # Live exact rational Farkas IIS 4-cycle verification + 1-edge-drop path-tree zero residual + 9/5 triangle threshold
    b_4cyc = [[1, 1, 0, 0], [0, 0, 1, 1], [-1, 0, -1, 0], [0, -1, 0, -1]]
    gamma_iis = [1, -1, -1, 1]
    assert all(sum(b_4cyc[v][e] * gamma_iis[e] for e in range(4)) == 0 for v in range(4))
    y_q = [Fraction(65, 10), Fraction(51, 10), Fraction(60, 10), Fraction(62, 10)]
    tau_q = Fraction(1, 4)
    curl_q = abs(sum(gamma_iis[e] * y_q[e] for e in range(4)))
    assert curl_q == Fraction(8, 5) and curl_q > 4 * tau_q
    k01, k02, k12 = 20, 12, 4
    assert Fraction(k02 * (k01 + k12), k01 * (k02 - k12)) == Fraction(9, 5)
    assert r12["quantities"]["all_14_cohorts_deduplicated_edges"]["value"] == 68593.0
    assert r12["quantities"]["farkas_iis_rational_verified_pct"]["value"] == 100.0
    assert r12["quantities"]["kt2_disjoint_triangle_milp_top1_pct"]["value"] == 100.0


def _check_materials_informatics() -> None:
    cdir_09 = DOMAIN_CAPSULES["materials-informatics"][0]
    r09 = _verify_capsule_common(cdir_09)
    # Live Leave-One-Out Clarke--Groves 0-1 knapsack pivot equivalence & Slack Dead-Zone check
    vals = np.array([1.4, 0.9, 1.1, 0.45])
    wts = np.array([0.42, 0.36, 0.48, 0.25])
    w_max = 0.85

    def opt_welfare(mask_exclude: int | None, cap: float) -> tuple[float, list[int]]:
        best_v, best_set = 0.0, []
        idxs = [i for i in range(len(vals)) if i != mask_exclude]
        for bits in range(1 << len(idxs)):
            chosen = [idxs[b] for b in range(len(idxs)) if (bits >> b) & 1]
            if sum(wts[i] for i in chosen) <= cap + 1e-12:
                tot = float(sum(vals[i] for i in chosen))
                if tot > best_v:
                    best_v, best_set = tot, chosen
        return best_v, best_set

    _, x_star = opt_welfare(None, w_max)
    for k in range(len(vals)):
        w_no_k, _ = opt_welfare(k, w_max)
        w_with_k_cap, _ = opt_welfare(k, w_max - wts[k])
        t_clarke = w_no_k - w_with_k_cap
        assert t_clarke >= -1e-15
        s_vcg = vals[k] - t_clarke
        assert bool(k in x_star) == bool(wts[k] <= w_max and s_vcg > 0.0)

    # Slack Dead-Zone check (W_max >= sum w_j => T_Clarke == 0)
    w_slack = float(np.sum(wts)) + 0.5
    for k in range(len(vals)):
        assert abs(opt_welfare(k, w_slack)[0] - opt_welfare(k, w_slack - wts[k])[0]) < 1e-15

    assert r09["quantities"]["hmof_clean_isoreticular_families"]["value"] == 72.0
    assert r09["quantities"]["three_solver_cross_checked_instances"]["value"] == 1564.0
    assert r09["quantities"]["kt4_mean_alkyl_eta_widom"]["value"] < 1.0


def _check_biophysics() -> None:
    cdir_07 = DOMAIN_CAPSULES["biophysics"][0]
    r07 = _verify_capsule_common(cdir_07)
    # Live 3-state rank-1 Dyson harmonic factorization & Cleland product-rebinding bottleneck law check
    k10, s0, km1, k2, km2, k3 = 5.0, 1.0, 20.0, 100.0, 10.0, 11.0
    w0 = np.array(
        [
            [-k10 * s0, km1, k3],
            [k10 * s0, -(km1 + k2), km2],
            [0.0, k2, -(km2 + k3)],
        ],
        dtype=float,
    )
    assert np.max(np.abs(np.sum(w0, axis=0))) < 1e-14
    # Stationary vector via nullspace + normalization
    _, _, vt = linalg.svd(w0)
    p0 = vt[-1] / np.sum(vt[-1])
    m_s = np.array([[-k10 * s0, 0.0, 0.0], [k10 * s0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=float)
    omega = 2.3
    res_1 = linalg.solve(1j * omega * np.eye(3) - w0, m_s @ p0)
    res_2 = linalg.solve(2j * omega * np.eye(3) - w0, m_s @ res_1)
    chi1_direct = k3 * res_1[2]
    chi2_direct = 0.5 * k3 * res_2[2]
    # Rank-1 Dyson scalar transfer functions H_E(iw) and G_P(2iw)
    e_pert = np.array([-k10 * s0, k10 * s0, 0.0], dtype=float)
    u_1 = linalg.solve(1j * omega * np.eye(3) - w0, e_pert)
    u_2 = linalg.solve(2j * omega * np.eye(3) - w0, e_pert)
    h_e_1 = -u_1[0]
    g_p_1 = k3 * u_1[2]
    g_p_2 = k3 * u_2[2]
    assert abs(chi1_direct - p0[0] * g_p_1) < 1e-14
    assert abs(chi2_direct - (-0.5 * p0[0] * h_e_1 * g_p_2)) < 1e-14
    assert r07["quantities"]["th3_n3_joint_input_subspace_rank"]["value"] == 2.0
    assert r07["quantities"]["kt4_blind1024_dual_P_FRET_roc_auc"]["value"] == 1.0


def _check_photonics() -> None:
    r02 = _verify_capsule_common(DOMAIN_CAPSULES["photonics"][0])
    for n_order, key in ((2, "th1_zero_ep2_area_over_gamma2"), (3, "th2_zero_ep3_area_over_gamma3")):
        c_n = 2.0 * math.sin(math.pi / (2 * n_order))
        num_area, _ = integrate.quad(lambda d, cn=c_n, nn=n_order: 1.0 / (1.0 + (d / cn) ** (2 * nn)), -np.inf, np.inf)
        assert abs(num_area - (2.0 * math.pi / n_order)) < 1e-11
        assert abs(r02["quantities"][key]["value"] - (2.0 * math.pi / n_order)) < 1e-15
    gamma_p, gamma_m = 0.31 - 0.44j, -0.52 + 0.29j
    phase = complex(math.cos(0.73), math.sin(0.73))
    m_minus = phase * (gamma_p - gamma_m) / (1.0 - gamma_p.conjugate() * gamma_m)
    inv_contrast = abs((gamma_m - gamma_p) / (1.0 - gamma_p.conjugate() * gamma_m)) ** 2
    assert abs(abs(m_minus) ** 2 - inv_contrast) < 1e-15


def _check_structural_biology() -> None:
    r45 = _verify_capsule_common(DOMAIN_CAPSULES["structural-biology"][0])
    rng = np.random.default_rng(20261128)
    x_ref = rng.normal(size=(8, 3))
    x_ref -= x_ref.mean(axis=0, keepdims=True)
    y_mir = -x_ref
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

    # Study 2: archaeal-nife4s4-co2r-twilight-boundary (WS-11)
    cdir_11 = DOMAIN_CAPSULES["structural-biology"][1]
    r11 = _verify_capsule_common(cdir_11)
    assert (cdir_11 / "archaeal_nife4s4_mining_catalog.csv").is_file()
    # Live chelate bite-angle threshold inversion & Monge 9-point flat curvature variance 11/24 check
    l1, l2, s_min = 5.1963, 4.5018, 6.50
    theta_crit = math.degrees(math.acos((l1 * l1 + l2 * l2 - s_min * s_min) / (2.0 * l1 * l2)))
    assert abs(theta_crit - r11["quantities"]["ref_3b52_theta_crit_6p50A_span_deg"]["value"]) < 2e-3
    s_inv = math.sqrt(l1 * l1 + l2 * l2 - 2.0 * l1 * l2 * math.cos(math.radians(theta_crit)))
    assert abs(s_inv - s_min) < 1e-14
    pts_9 = np.array([(u, v) for u in (-1.0, 0.0, 1.0) for v in (-1.0, 0.0, 1.0)], dtype=float)
    a_monge = np.column_stack([np.ones(9), pts_9[:, 0], pts_9[:, 1], 0.5 * pts_9[:, 0] ** 2, 0.5 * pts_9[:, 1] ** 2, pts_9[:, 0] * pts_9[:, 1]])
    g_inv = linalg.inv(a_monge.T @ a_monge)
    assert abs(g_inv[3, 3] - 2.0) < 1e-14 and abs(g_inv[5, 5] - 0.25) < 1e-14
    var_huu, var_huv = g_inv[3, 3] / 3.0, g_inv[5, 5] / 3.0
    var_k_coeff = var_huu * var_huu + 2.0 * (var_huv * var_huv)
    assert abs(var_k_coeff - 11.0 / 24.0) < 1e-15
    assert r11["quantities"]["total_foldseek_alignments_audited"]["value"] == 6577.0
    assert r11["quantities"]["twilight_lt25_nife4s4_survivors_count"]["value"] == 14.0
    assert r11["quantities"]["kt3_dereplicated_crystal_3gate_roc_auc"]["value"] == 1.0


DOMAIN_CHECKERS = {
    "condensed-matter": _check_condensed_matter,
    "cheminformatics": _check_cheminformatics,
    "materials-informatics": _check_materials_informatics,
    "biophysics": _check_biophysics,
    "photonics": _check_photonics,
    "structural-biology": _check_structural_biology,
}


def check_domains(selected_domains: list[str]) -> str:
    t0 = time.perf_counter()
    n_caps = sum(len(DOMAIN_CAPSULES[d]) for d in selected_domains)
    for d in selected_domains:
        DOMAIN_CHECKERS[d]()
    return (
        f"PASS ({n_caps}/{n_caps} domain capsules across {len(selected_domains)} realm(s), PDFs & live invariants verified: "
        f"{', '.join(selected_domains)}; {time.perf_counter() - t0:.2f}s)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Domain-modular reproducibility smoke test suite.")
    parser.add_argument(
        "--domain",
        choices=["all", *DOMAIN_CAPSULES.keys()],
        default="all",
        help="Verify all domains (default) or a single scientific realm.",
    )
    args = parser.parse_args()
    selected = list(DOMAIN_CAPSULES.keys()) if args.domain == "all" else [args.domain]

    print("=" * 72)
    print(f"science-exploration-reproducibility: Smoke Suite (domain={args.domain})")
    print("=" * 72)
    checks = [
        ("1. Campaigns & Claim Ledger", check_campaigns_and_ledger),
        ("2. Syntax & Hygiene Audit", lambda: check_hygiene(selected)),
        ("3. Domain Capsules & Invariants", lambda: check_domains(selected)),
    ]
    for label, fn in checks:
        res = fn()
        print(f"[OK] {label:32s} : {res}")
    print("-" * 72)
    print("ALL SMOKE TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
