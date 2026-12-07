#!/usr/bin/env python3
"""Self-contained, domain-modular smoke test suite for science-exploration-reproducibility (v3.1.0).

Validates:
1. Campaign baselines & scouts (Campaign 1--4 baselines + 19 Wave-1 scout capsules).
2. Claim Ledger integrity (49 claims incl. 19 permanently preserved RETRACTED claims) & zero em-dashes / path leaks.
3. Python syntax compilation across all scripts in the selected domain(s) and shared runtime helpers.
4. Domain capsule completeness (15 capsules across 7 realms: results.json kill-tests, standalone report.pdf)
   & live algebraic/numerical invariant checks.

Usage:
    python3 -B run_smoke_tests.py                                 # Verify entire archive (all 7 realms / 15 capsules)
    python3 -B run_smoke_tests.py --domain gravity                # Verify a single scientific realm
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
    "CLM-WS14-RET-01",
    "CLM-WS15-RET-01",
    "CLM-WS16-RET-01",
    "CLM-WS17-RET-01",
    "CLM-WS18-RET-01",
    "CLM-WS19-RET-01",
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
    "gravity": [
        ARCHIVE_ROOT / "domains" / "gravity" / "bromwich-qnm-causal-asymmetry",
        ARCHIVE_ROOT / "domains" / "gravity" / "feedback-decoupled-optomechanical-gie",
        ARCHIVE_ROOT / "domains" / "gravity" / "symbiotic-screening-causality",
        ARCHIVE_ROOT / "domains" / "gravity" / "coreshell-csl-dp-inversion",
        ARCHIVE_ROOT / "domains" / "gravity" / "farkas-su2-half-completeness",
        ARCHIVE_ROOT / "domains" / "gravity" / "weyl-limit-circle-lensing",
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

    c4_dir = ARCHIVE_ROOT / "campaigns" / "2026-12-campaign4-gravity-savant"
    for req_c4 in (
        "CAMPAIGN4_PROTOCOL.md",
        "SAVANT_EVAL.md",
        "pillar1_savant_telemetry.json",
        "pillar2_savant_telemetry.json",
        "pillar3_savant_telemetry.json",
        "track10_dual_family_audit.json",
        "track11_dual_family_audit.json",
        "track12_dual_family_audit.json",
        "track13_dual_family_audit.json",
        "track14_dual_family_audit.json",
        "track15_dual_family_audit.json",
    ):
        c4_p = c4_dir / req_c4
        if not c4_p.is_file():
            raise AssertionError(f"Missing Campaign-4 file: {c4_p}")
        if c4_p.suffix == ".json":
            _assert_finite_json(json.loads(c4_p.read_text("utf-8")), str(c4_p.relative_to(ARCHIVE_ROOT)))
    probes_c4 = sorted((c4_dir / "scouts").glob("sbx_*/probe_results.json"))
    if len(probes_c4) != 6:
        raise AssertionError(f"Expected 6 Campaign-4 Wave-1 scout files, found {len(probes_c4)}")

    for p in [*probes_c1, *probes_c2, *probes_c3, *probes_c4]:
        _assert_finite_json(json.loads(p.read_text("utf-8")), str(p.relative_to(ARCHIVE_ROOT)))

    ledger = json.loads((ARCHIVE_ROOT / "ledger" / "claims.json").read_text("utf-8"))
    _assert_finite_json(ledger, "ledger/claims.json")
    claims = ledger.get("claims", [])
    retracted_ids = {c["id"] for c in claims if c.get("status") == "RETRACTED" and c.get("retraction_reason")}
    if not EXPECTED_RETRACTED_CLAIMS.issubset(retracted_ids):
        raise AssertionError(f"Missing preserved RETRACTED claims: {EXPECTED_RETRACTED_CLAIMS - retracted_ids}")

    return (
        f"PASS (4 campaigns verified, 19/19 scouts, {len(claims)} claims incl. "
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


def _check_gravity() -> None:
    # Study 1: bromwich-qnm-causal-asymmetry (Track X / WS-14)
    cdir_14 = DOMAIN_CAPSULES["gravity"][0]
    r14 = _verify_capsule_common(cdir_14)
    # Exact Chandrasekhar--Darboux V_RW / V_Z superpotential identity for l = 2, 3 (M = 1)
    for ell in (2, 3):
        lam = 0.5 * (ell - 1) * (ell + 2)
        beta = lam * (lam + 1.0) / 3.0
        for r_val in (2.5, 3.0, 5.0, 12.0):
            f_r = 1.0 - 2.0 / r_val
            v_rw = f_r * ((2.0 * lam + 2.0) / r_val**2 - 6.0 / r_val**3)
            v_z = (
                f_r
                * (2.0 * lam**2 * (lam + 1.0) * r_val**3 + 6.0 * lam**2 * r_val**2 + 18.0 * lam * r_val + 18.0)
                / (r_val**3 * (lam * r_val + 3.0) ** 2)
            )
            denom = r_val**2 * (lam * r_val + 3.0)
            delta_w = 3.0 * (r_val - 2.0) / denom
            w2_minus_b2 = delta_w * (2.0 * beta + delta_w)
            dw_dr = 3.0 * (denom - (r_val - 2.0) * (3.0 * lam * r_val**2 + 6.0 * r_val)) / (denom**2)
            dw_drstar = f_r * dw_dr
            assert abs((w2_minus_b2 - dw_drstar) - v_rw) < 1e-14
            assert abs((w2_minus_b2 + dw_drstar) - v_z) < 1e-14
    # Exact EP2 +/- delta^(-1/2) residue cancellation on Bromwich Im z = Gamma > 0
    z_br = 0.3736716844180418 + 0.05j
    z0_ep = 0.3736716844180418 - 0.0889623156889357j
    delta_ep = 1e-10
    sqrt_d = math.sqrt(delta_ep)
    r_plus, r_minus = 0.5 / sqrt_d, -0.5 / sqrt_d
    assert abs(abs(r_plus) - 50000.0) < 1e-9
    z_p, z_m = z0_ep + sqrt_d, z0_ep - sqrt_d
    y_ep = r_plus / (z_br - z_p) + r_minus / (z_br - z_m)
    dy_ep = -(r_plus / (z_br - z_p) ** 2 + r_minus / (z_br - z_m) ** 2)
    d_ep = -1j * dy_ep / y_ep
    d_ep0 = 2j / (z_br - z0_ep)
    d_slope_exact = 2j / (z_br - z0_ep) ** 3
    assert abs((d_ep - d_ep0) / delta_ep - d_slope_exact) / abs(d_slope_exact) < 1e-5
    assert r14["quantities"]["th3_eco_a30_bromwich_collapse_g015_to_g10"]["value"] > 800.0
    assert r14["quantities"]["th3_contrast_local_vs_eco_g10"]["value"] > 100.0
    assert r14["quantities"]["th3_prompt_flux_rho_c_eco"]["value"] < 1e-12
    assert r14["quantities"]["th3_prompt_flux_rho_c_ext"]["value"] > 0.8
    assert r14["quantities"]["th1_similarity_kappa1e4_bromwich_diff"]["value"] < 1e-9

    # Study 2: feedback-decoupled-optomechanical-gie (Track XI / WS-16)
    cdir_16 = DOMAIN_CAPSULES["gravity"][1]
    r16 = _verify_capsule_common(cdir_16)
    # Exact closed-loop record identity D_cl(w) I_cl(w) == D_open(w) I_open(w)
    om_m, gamma_m, c_gain, w_fb = 2.51327412287e-3, 1.0e-18, 0.42, 10.0 * 2.51327412287e-3
    w_noise, v_shot = 1.3 - 0.7j, -0.5 + 0.9j
    for g_fb in (0.005, 0.903389728, 5.0):
        for w_freq in (0.5 * om_m, om_m, 3.0 * om_m):
            d_open = om_m**2 - w_freq**2 - 1j * gamma_m * w_freq
            g_filt = (-1j * w_freq * g_fb * w_fb) / (w_fb - 1j * w_freq)
            d_cl = d_open + om_m * g_filt
            i_open = (c_gain * om_m * w_noise) / d_open + v_shot
            i_cl = (c_gain * om_m * w_noise + d_open * v_shot) / d_cl
            assert abs(d_cl * i_cl - d_open * i_open) < 1e-14 * abs(d_open * i_open)
    # Bartlett determinant variance collapse beating the exact-V_qp oracle floor
    sig_base = r16["quantities"]["th2_O500_sig_det_base_g0p005"]["value"]
    sig_opt = r16["quantities"]["th2_O500_sig_det_opt"]["value"]
    sig_oracle = r16["quantities"]["th2_O500_sig_det_oracle_floor"]["value"]
    assert abs(sig_base / sig_opt - r16["quantities"]["th2_O500_sig_det_collapse_factor"]["value"]) < 1e-10
    assert sig_opt < sig_oracle and abs(sig_opt / sig_oracle - r16["quantities"]["th2_O500_beats_oracle_ratio"]["value"]) < 1e-12
    assert r16["quantities"]["th1_exact_decoupled_max_bias_across_gfb"]["value"] < 1e-12
    assert r16["quantities"]["th2_O500_opt_rho_qq_qp"]["value"] > 0.96
    assert r16["quantities"]["solve_O500_gie_pct_exact_opt"]["value"] > 60.0

    # Study 3: symbiotic-screening-causality (Track XII / WS-18)
    cdir_18 = DOMAIN_CAPSULES["gravity"][2]
    r18 = _verify_capsule_common(cdir_18)
    # Exact G_0 = Gamma(1/6)*Gamma(1/3) / (4*sqrt(pi))
    g0_exact = math.gamma(1.0 / 6.0) * math.gamma(1.0 / 3.0) / (4.0 * math.sqrt(math.pi))
    assert abs(g0_exact - r18["quantities"]["baseline_G0_55d"]["value"]) < 1e-14
    # Universal Acoustic Trace Sum Rule: c_r^2 + 2 c_theta^2 == 2 + (eps*atilde - 3*k4*yp^2) / G^tt
    rng_g = np.random.default_rng(20261206)
    for _ in range(12):
        ea = float(rng_g.uniform(0.5, 3.0))
        bt = float(rng_g.uniform(0.01, 1.0))
        k4 = float(rng_g.uniform(0.0, 0.2))
        xv = float(rng_g.uniform(0.3, 2.5))
        yp = float(rng_g.uniform(-0.4, 0.4))
        ypp = float(rng_g.uniform(-0.3, 0.8))
        g_tt = ea + 2.0 * bt * (ypp + 2.0 * yp / xv) - k4 * yp**2
        if abs(g_tt) < 0.2:
            continue
        n_r = ea + 4.0 * bt * yp / xv - 3.0 * k4 * yp**2
        n_th = ea + 2.0 * bt * (ypp + yp / xv) - k4 * yp**2
        lhs = n_r / g_tt + 2.0 * (n_th / g_tt)
        rhs = 2.0 + (ea - 3.0 * k4 * yp**2) / g_tt
        assert abs(lhs - rhs) < 1e-14
    # Exact 8/9 void-center ghost ratio
    ea0, s0_void = 2.0, 0.65
    beta_delta_0 = 3.0 * ea0**2 / (8.0 * s0_void)
    beta_ghost_0 = ea0**2 / (3.0 * s0_void)
    assert abs(beta_ghost_0 / beta_delta_0 - 8.0 / 9.0) < 1e-15
    assert abs(r18["quantities"]["th2_exact_central_ghost_ratio"]["value"] - 8.0 / 9.0) < 1e-15
    assert r18["quantities"]["void_dynamical_ghost_free_widening"]["value"] < 1.8
    assert r18["quantities"]["kt1_halo_Lambda_R_fold_3null"]["value"] < 2.1
    assert r18["quantities"]["kt4_twofield_halo_max_f_psi"]["value"] > 8.0

    # Study 4: coreshell-csl-dp-inversion (Track XIII / WS-17)
    cdir_17 = DOMAIN_CAPSULES["gravity"][3]
    r17 = _verify_capsule_common(cdir_17)
    # Exact rational homogeneous-sphere DP kernel K_DP^sph(a = 1) = 51/160 = 0.31875
    assert abs(r17["quantities"]["baseline_K_DP_sph_a1"]["value"] - 51.0 / 160.0) == 0.0
    # Live 2x2 SPD generalized Rayleigh-quotient interior maximizer & generalized-eigenvector check
    a_csl = np.array([[1.0, 0.96], [0.96, 1.18]], dtype=float)
    a_dp = np.array([[1.0, 0.84], [0.84, 1.09]], dtype=float)
    eigvals, eigvecs = linalg.eigh(a_csl, a_dp)
    v_top = eigvecs[:, -1]
    t_star = float(v_top[1] / (v_top[0] + v_top[1]))
    assert 0.0 < t_star < 1.0
    v_aff = np.array([1.0 - t_star, t_star], dtype=float)
    rq_star = float((v_aff @ a_csl @ v_aff) / (v_aff @ a_dp @ v_aff))
    assert abs(rq_star - float(eigvals[-1])) < 1e-14
    # Exact CGF excess-kurtosis thermal dilution & Gaussian-null 5-sigma shot count at mu=1, D_bg/D_CSL=10
    gamma2_dil10 = (3.0 / 1.0) * (1.0 + 10.0) ** (-2)
    n5_null_exact = 24.0 * 25.0 / (gamma2_dil10**2)
    assert abs(n5_null_exact - r17["quantities"]["kt4_N5sigma_null_10x_dilution"]["value"]) < 1e-9
    assert r17["quantities"]["ce2_s2p5_a0p2_gain_pct"]["value"] > 10.6
    assert r17["quantities"]["kt2_al2o3_sio2_R200_A"]["value"] > r17["quantities"]["kt2_au_sio2_R200_A"]["value"]

    # Study 5: farkas-su2-half-completeness (Track XIV / WS-19)
    cdir_19 = DOMAIN_CAPSULES["gravity"][4]
    r19 = _verify_capsule_common(cdir_19)
    # Exact J=1 weight-5 Euler-zeta moment lock 2*N_0^(2) == 9*N_1^(2) & J=2 20:5:7 lock
    n0_j1 = r19["quantities"]["baseline_j1_N0_p2_D4"]["value"]
    n1_j1 = r19["quantities"]["baseline_j1_N1_p2_D4"]["value"]
    assert abs(2.0 * n0_j1 - 9.0 * n1_j1) < 1e-14
    assert abs(r19["quantities"]["th2_j2_moment_lock_N0_over_N2"]["value"] - 20.0 / 7.0) < 1e-15
    assert abs(r19["quantities"]["th2_j2_moment_lock_N1_over_N2"]["value"] - 5.0 / 7.0) < 1e-15
    assert abs(r19["quantities"]["baseline_j1_r_n3_j0_l0_D11"]["value"] - (-63.0 / 2560.0)) == 0.0
    # Live variational root-product envelope constant K_* = max_{xi >= 1} (xi+1)^(xi+1)/(e^2*xi^3*(xi-1)^(xi-1))
    xi_s = 1.1647
    for _ in range(12):
        f_xi = math.log((xi_s + 1.0) / (xi_s - 1.0)) - 3.0 / xi_s
        df_xi = -2.0 / (xi_s**2 - 1.0) + 3.0 / (xi_s**2)
        xi_s -= f_xi / df_xi
    k_star_live = ((xi_s + 1.0) ** (xi_s + 1.0)) / ((math.e**2) * (xi_s**3) * ((xi_s - 1.0) ** (xi_s - 1.0)))
    assert abs(k_star_live - r19["quantities"]["th2_stirling_envelope_K_star"]["value"]) < 1e-14
    assert r19["quantities"]["kt4_total_nonempty_subsets_audited"]["value"] == 1012
    assert r19["quantities"]["kt4_j4_cardinality_4_survivor_count"]["value"] == 2

    # Study 6: weyl-limit-circle-lensing (Track XV / WS-15)
    cdir_15 = DOMAIN_CAPSULES["gravity"][5]
    r15 = _verify_capsule_common(cdir_15)
    # Exact positive Weyl limit-circle threshold x_crit = 3/16, tachyonic pole q_b, and Lorentzian-CIS resonances
    assert abs(r15["quantities"]["th1_weyl_limit_circle_upper_coupling_x_crit"]["value"] - 3.0 / 16.0) == 0.0
    x_bench = 0.10
    nu0 = 0.5 * math.sqrt(1.0 + 16.0 * x_bench)
    assert 0.5 < nu0 < 1.0 and 0.5 * math.sqrt(9.0 + 16.0 * x_bench) > 1.5
    assert abs(nu0 - r15["quantities"]["th1_benchmark_x0p10_bessel_index_nu0"]["value"]) < 1e-15
    qb_neg0p5 = 2.0 * (2.0 * math.gamma(1.0 + nu0) / math.gamma(1.0 - nu0)) ** (1.0 / (2.0 * nu0))
    assert abs(qb_neg0p5 - r15["quantities"]["th1_tachyonic_bound_momentum_qb_kappa_neg0p5"]["value"]) < 1e-14
    assert abs(qb_neg0p5 - r15["quantities"]["stage2_pde_kappa_neg0p5_q_richardson"]["value"]) / qb_neg0p5 < 1e-8
    assert abs((0.5 + nu0) * (2.5 + nu0) - r15["quantities"]["th3_v_crit_1_lorentzian_cis_x0p10"]["value"]) < 1e-14
    assert abs((2.5 + nu0) * (4.5 + nu0) - r15["quantities"]["th3_v_crit_2_lorentzian_cis_x0p10"]["value"]) < 1e-13
    assert r15["quantities"]["kt3_cosmological_100Mpc_max_abs_Delta_F_1mHz"]["value"] < 1e-13
    assert r15["quantities"]["kt4_etd_resonant_rs1_lambda_SNR5_marg6"]["value"] < 250.0


DOMAIN_CHECKERS = {
    "condensed-matter": _check_condensed_matter,
    "cheminformatics": _check_cheminformatics,
    "materials-informatics": _check_materials_informatics,
    "biophysics": _check_biophysics,
    "photonics": _check_photonics,
    "structural-biology": _check_structural_biology,
    "gravity": _check_gravity,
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
