#!/usr/bin/env python3
"""Self-contained, domain-modular smoke test suite for science-exploration-reproducibility.

Validates:
1. Campaign baselines & scouts (SHA-256 OpenAlex tournament JSONs + 5 Wave-1 scout capsules).
2. Claim Ledger integrity (13 claims incl. 5 permanently preserved RETRACTED claims) & zero em-dashes / path leaks.
3. Python syntax compilation across all scripts in the selected domain(s).
4. Domain capsule completeness (results.json kill-tests, standalone report.pdf) & live algebraic/numerical checks.

Usage:
    python3 -B run_smoke_tests.py                        # Verify entire archive (all domains)
    python3 -B run_smoke_tests.py --domain photonics     # Verify a single scientific realm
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

EXPECTED_RETRACTED_CLAIMS = {
    "CLM-WS01-RET-01",
    "CLM-WS02-RET-01",
    "CLM-WS03-RET-01",
    "CLM-WS04-RET-01",
    "CLM-WS05-RET-01",
}

DOMAIN_CAPSULES = {
    "condensed-matter": ARCHIVE_ROOT / "domains" / "condensed-matter" / "superionic-shot-noise-tur",
    "cheminformatics": ARCHIVE_ROOT / "domains" / "cheminformatics" / "zero-fluorine-electrolyte-cliffs",
    "photonics": ARCHIVE_ROOT / "domains" / "photonics" / "nonreciprocal-ep-sum-rule",
    "structural-biology": ARCHIVE_ROOT / "domains" / "structural-biology" / "foldseek-twilight-attrition-benchmark",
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
    cdir = ARCHIVE_ROOT / "campaigns" / "2026-11-openalex-structural-holes"
    bdir = cdir / "tournament_baseline"
    for fname, expected_sha in EXPECTED_TOURNAMENT_HASHES.items():
        fpath = bdir / fname
        if not fpath.is_file():
            raise AssertionError(f"Missing tournament baseline file: {fpath}")
        if sha256_file(fpath) != expected_sha:
            raise AssertionError(f"SHA-256 mismatch for {fname}")

    holes = json.loads((bdir / "openalex_structural_holes.json").read_text("utf-8"))
    pairs = holes.get("pairs", [])
    assert len(pairs) == 20 and len(holes.get("topics", {})) == 14
    assert pairs[0]["pair"] == "T11520+T10281" and abs(pairs[0]["hole_score"] - 6.71) < 1e-6

    probes = sorted((cdir / "scouts").glob("sbx_*/probe_results.json"))
    if len(probes) != 5:
        raise AssertionError(f"Expected 5 Wave-1 scout probe_results.json files, found {len(probes)}")
    for p in probes:
        _assert_finite_json(json.loads(p.read_text("utf-8")), str(p.relative_to(ARCHIVE_ROOT)))

    ledger = json.loads((ARCHIVE_ROOT / "ledger" / "claims.json").read_text("utf-8"))
    _assert_finite_json(ledger, "ledger/claims.json")
    claims = ledger.get("claims", [])
    retracted_ids = {c["id"] for c in claims if c.get("status") == "RETRACTED" and c.get("retraction_reason")}
    if not EXPECTED_RETRACTED_CLAIMS.issubset(retracted_ids):
        raise AssertionError(f"Missing preserved RETRACTED claims: {EXPECTED_RETRACTED_CLAIMS - retracted_ids}")

    return (
        f"PASS (3 SHA-256 tournament baselines, 5/5 scouts, {len(claims)} claims incl. "
        f"{len(retracted_ids)} RETRACTED; {time.perf_counter() - t0:.2f}s)"
    )


def check_hygiene(selected_domains: list[str]) -> str:
    t0 = time.perf_counter()
    scan_paths = [
        ARCHIVE_ROOT / "README.md",
        ARCHIVE_ROOT / "ledger",
        ARCHIVE_ROOT / "campaigns",
    ] + [DOMAIN_CAPSULES[d] for d in selected_domains]

    py_count = 0
    doc_count = 0
    forbidden_prefix = "/" + "Users/"
    text_exts = {".py", ".json", ".md", ".toml", ".cff"}

    for item in scan_paths:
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
    if not pdf_path.is_file() or pdf_path.stat().st_size < 500_000:
        raise AssertionError(f"Missing or truncated report.pdf in {cdir.relative_to(ARCHIVE_ROOT)}")
    data = json.loads(res_path.read_text("utf-8"))
    _assert_finite_json(data, str(res_path.relative_to(ARCHIVE_ROOT)))
    assert data.get("status") == "verified"
    kts = data.get("verification", {}).get("kill_tests", [])
    assert len(kts) >= 3 and all(kt.get("passed") is True for kt in kts)
    return data


def _check_condensed_matter() -> None:
    r01 = _verify_capsule_common(DOMAIN_CAPSULES["condensed-matter"])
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

    cdir = DOMAIN_CAPSULES["cheminformatics"]
    r03 = _verify_capsule_common(cdir)
    assert (cdir / "pfas_free_candidate_dossier.csv").is_file()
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


def _check_photonics() -> None:
    r02 = _verify_capsule_common(DOMAIN_CAPSULES["photonics"])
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
    r45 = _verify_capsule_common(DOMAIN_CAPSULES["structural-biology"])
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


DOMAIN_CHECKERS = {
    "condensed-matter": _check_condensed_matter,
    "cheminformatics": _check_cheminformatics,
    "photonics": _check_photonics,
    "structural-biology": _check_structural_biology,
}


def check_domains(selected_domains: list[str]) -> str:
    t0 = time.perf_counter()
    for d in selected_domains:
        DOMAIN_CHECKERS[d]()
    return (
        f"PASS ({len(selected_domains)}/{len(selected_domains)} domain capsules, PDFs & live invariants verified: "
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
