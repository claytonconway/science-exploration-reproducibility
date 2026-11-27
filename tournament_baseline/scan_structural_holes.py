#!/usr/bin/env python3
"""Empirical OpenAlex Structural-Hole White-Space Scanner (uses openalex_cli.py strictly)."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
DEFAULT_OA_CLI = (
    Path.home()
    / ".gemini"
    / "config"
    / "plugins"
    / "chemistry"
    / "skills"
    / "literature_search_openalex"
    / "scripts"
    / "openalex_cli.py"
)
OA_CLI = os.environ.get("OPENALEX_CLI_PATH", str(DEFAULT_OA_CLI))

ENV = dict(os.environ)
ENV["PATH"] = f"/opt/homebrew/bin:{Path.home() / '.local' / 'bin'}:{ENV.get('PATH', '')}"

TOPICS = {
    "T10044": "Protein Structure & Dynamics",
    "T10211": "Computational Drug Discovery",
    "T10404": "Enzyme Catalysis & Immobilization",
    "T11869": "PFAS Research",
    "T10753": "Microplastics & Plastic Pollution",
    "T10195": "Antimicrobial Resistance (Staph/AMR)",
    "T10281": "Solid Electrolytes & Li-Metal/Li-S",
    "T11784": "CO2 Reduction & Catalysts",
    "T10096": "Metal-Organic Frameworks (MOFs)",
    "T11262": "Non-Hermitian Physics",
    "T11520": "Stochastic/Advanced Thermodynamics",
    "T12442": "Radiative Cooling & Thermal Radiation",
    "T10657": "Topological Materials",
    "T10142": "Formal Methods in Verification",
}

PAIRS = [
    ("T11869", "T10404", "PFAS x Enzyme Catalysis (enzymatic C-F defluorination)"),
    ("T11869", "T10044", "PFAS x Protein Structure (3D binding / fold-search for C-F binders & toxicity)"),
    ("T11869", "T10211", "PFAS x Comp Drug Discovery (QSAR / docking for PFAS-binding proteins & sorbents)"),
    ("T11869", "T10096", "PFAS x MOFs (selective capture & degradation sorbents)"),
    ("T10753", "T10044", "Plastics x Protein Structure (AlphaFold/Foldseek plastic-degrading enzymes)"),
    ("T10753", "T10404", "Plastics x Enzyme Catalysis (PET/PE/PVC depolymerase kinetics)"),
    ("T10195", "T10044", "AMR x Protein Structure (Foldseek dark-homolog antibiotic targets)"),
    ("T10195", "T10211", "AMR x Comp Drug Discovery (off-patent repurposing & efflux inhibitors)"),
    ("T10281", "T10211", "Solid Electrolytes x Comp Drug Discovery/Cheminformatics (molecular solvation / ML-SAR)"),
    ("T10281", "T10096", "Solid Electrolytes x MOFs (ion-conducting MOF solid electrolytes)"),
    ("T11784", "T10404", "CO2 Reduction x Enzyme Catalysis (bio-inspired metalloenzyme CO2R)"),
    ("T11784", "T10096", "CO2 Reduction x MOFs (integrated capture + electroreduction)"),
    ("T11262", "T12442", "Non-Hermitian Physics x Radiative Cooling/Thermal Radiation (EP thermal emitters & non-reciprocal thermal diodes)"),
    ("T10657", "T12442", "Topological Materials x Radiative Cooling/Thermal Radiation (topological thermal routing)"),
    ("T11520", "T10404", "Stochastic Thermodynamics x Enzyme Catalysis (thermodynamic uncertainty relations in enzyme efficiency)"),
    ("T11520", "T10281", "Stochastic Thermodynamics x Solid Electrolytes (non-equilibrium ion transport & dissipation bounds)"),
    ("T11520", "T10142", "Stochastic Thermodynamics x Formal Verification (verified reversible/thermodynamic computing bounds)"),
    ("T11262", "T11520", "Non-Hermitian Physics x Stochastic Thermodynamics (EP thermodynamic cost & sensing limits)"),
    ("T10142", "T10044", "Formal Methods x Protein Structure (formally verified biophysical / structural constraints)"),
    ("T10142", "T11262", "Formal Methods x Non-Hermitian/Quantum Physics (certified spectral / stability bounds)"),
]


def oa_count(filter_expr: str) -> int:
    cmd = [
        "uv",
        "run",
        OA_CLI,
        "filter",
        "works",
        "--filter",
        filter_expr,
        "--per-page",
        "1",
        "--select",
        "id",
    ]
    proc = subprocess.run(cmd, env=ENV, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    return int(data["meta"]["count"])


def main() -> None:
    topic_stats = {}
    print("=== 1. INDIVIDUAL TOPIC VOLUME & 2024-2025 vs 2020-2021 VELOCITY ===")
    for tid, name in TOPICS.items():
        c_early = oa_count(f"topics.id:{tid},publication_year:2020-2021")
        c_late = oa_count(f"topics.id:{tid},publication_year:2024-2025")
        c_6yr = oa_count(f"topics.id:{tid},publication_year:2020-2026")
        growth = (c_late / c_early) if c_early > 0 else 0.0
        topic_stats[tid] = {
            "name": name,
            "c_2020_2021": c_early,
            "c_2024_2025": c_late,
            "c_2020_2026": c_6yr,
            "growth_ratio": round(growth, 3),
        }
        print(f"  {tid} | {name:40s} | 20-21={c_early:6d} | 24-25={c_late:6d} | growth={growth:.2f}x | 6yr={c_6yr:7d}")

    print("\n=== 2. CROSS-SILO STRUCTURAL-HOLE MATRIX (2020-2026) ===")
    pair_rows = []
    for a, b, desc in PAIRS:
        c_ab = oa_count(f"topics.id:{a},topics.id:{b},publication_year:2020-2026")
        c_ab_recent = oa_count(f"topics.id:{a},topics.id:{b},publication_year:2024-2026")
        sa, sb = topic_stats[a], topic_stats[b]
        geom_vol = math.sqrt(sa["c_2020_2026"] * sb["c_2020_2026"])
        geom_growth = math.sqrt(sa["growth_ratio"] * sb["growth_ratio"])
        overlap_ppm = (c_ab / geom_vol) * 1e6 if geom_vol > 0 else 0.0
        hole_score = (math.log10(geom_vol + 1) * geom_growth) / math.log10(c_ab + 10)
        row = {
            "pair": f"{a}+{b}",
            "desc": desc,
            "c_2020_2026": c_ab,
            "c_2024_2026": c_ab_recent,
            "geom_vol": round(geom_vol, 1),
            "geom_growth": round(geom_growth, 3),
            "overlap_ppm": round(overlap_ppm, 1),
            "hole_score": round(hole_score, 3),
        }
        pair_rows.append(row)

    pair_rows.sort(key=lambda r: r["hole_score"], reverse=True)
    for i, r in enumerate(pair_rows, 1):
        print(
            f"  #{i:2d} | hole={r['hole_score']:.2f} | 6yr={r['c_2020_2026']:5d} (24-26={r['c_2024_2026']:4d}) "
            f"| ppm={r['overlap_ppm']:7.1f} | g={r['geom_growth']:.2f}x | {r['desc']}"
        )

    out = {"topics": topic_stats, "pairs": pair_rows}
    (OUT_DIR / "openalex_structural_holes.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved to:", OUT_DIR / "openalex_structural_holes.json")


if __name__ == "__main__":
    main()
