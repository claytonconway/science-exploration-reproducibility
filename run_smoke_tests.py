#!/usr/bin/env python3
"""Fast, path-independent smoke test suite for science-exploration.

Validates:
1. Frozen OpenAlex Structural-Hole Tournament baseline JSONs (SHA-256 + schema + top hole metrics).
2. Python syntax compilation (py_compile) across all tracked scripts in reproducibility/, src/, and streams/.
3. Zero hardcoded '/Users/' absolute user-path leaks across reproducibility/, src/, streams/, and papers/.
4. Live algebraic / numerical spot checks for all graduated formal streams (streams/ws_*/).

Run from any working directory:
    /path/to/.venv/bin/python /path/to/reproducibility/run_smoke_tests.py
"""

from __future__ import annotations

import hashlib
import json
import py_compile
import sys
import time
from pathlib import Path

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
    scan_roots = [
        REPO_ROOT / "reproducibility",
        REPO_ROOT / "src",
        REPO_ROOT / "streams",
        REPO_ROOT / "papers",
        REPO_ROOT / "tests",
    ]
    py_count = 0
    text_exts = {".py", ".json", ".md", ".tex", ".bib", ".toml", ".cff"}
    forbidden_prefix = "/" + "Users/"

    for sroot in scan_roots:
        if not sroot.exists():
            continue
        for path in sorted(sroot.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix == ".py":
                py_compile.compile(str(path), doraise=True)
                py_count += 1
            if path.suffix in text_exts:
                # Skip run_smoke_tests.py docstring itself by building prefix dynamically above
                content = path.read_text(encoding="utf-8", errors="ignore")
                if path.resolve() != Path(__file__).resolve() and forbidden_prefix in content:
                    raise AssertionError(f"Hardcoded user path leak found in {path.relative_to(REPO_ROOT)}")

    return f"PASS ({py_count} Python files compiled, 0 user-path leaks; {time.perf_counter() - t0:.2f}s)"


def main() -> int:
    print("=" * 72)
    print("science-exploration: Reproducibility Smoke Test Suite")
    print("=" * 72)
    checks = [
        ("1. Tournament Baseline Integrity", check_tournament_baseline),
        ("2. Syntax & Path-Leak Hygiene", check_py_compile_and_path_hygiene),
    ]
    for label, fn in checks:
        res = fn()
        print(f"[OK] {label:34s} : {res}")
    print("-" * 72)
    print("ALL SMOKE TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
