#!/usr/bin/env python3
"""Stage 2 (02_solve.py): Multi-Database Crystallographic Solve, 3-Solver Exact
Clarke--Groves Verification, and Zero-Parameter Physical Langmuir-Gravimetric Pre-Screening.

Executes across two independent 100%-real crystallographic & GCMC sorbent cohorts:
  1. hMOF / MOFX-DB Isoreticular Cohort (Wilmer et al., Nat. Chem. 2012; Bobbitt et al.,
     J. Chem. Eng. Data 2023; CC-BY 4.0): 3,291 crystals, 72 clean MOFid-v1 exact-parent
     families, 1,383 functionalized crystals across CO2 PSA, CO2 VSA, CH4 PSA, Xe/Kr PSA.
  2. Out-of-Database Experimental CoRE-MOF 2019 / ARC-MOF DB12 DFT-REPEAT Cohort
     (Chung et al., J. Chem. Eng. Data 2019; Burner et al., Chem. Mater. 2023; CC-BY 4.0):
     Experimentally synthesized X-ray crystal structures strictly locked by RCSR topology,
     catenation multiplicity, metal SBU stoichiometry, linker core formula, <=15% cell
     conservation, and 6-letter CSD refcode deduplication, with ab initio DFT-REPEAT
     CO2 post-combustion VSA (0.015 -> 0.15 bar), natural-gas CO2 PSA (0.10 -> 1.00 bar),
     and biogas/landfill CO2 PSA (0.26 -> 3.20 bar) isotherms.

Cross-checks all discrete resource allocations and Leave-One-Out Clarke taxes across
3 exact solvers (0-1 Integer DP, Dantzig Branch-and-Bound, and HiGHS MILP mip_rel_gap=0.0).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import re
import shutil
import sys
import tarfile
import time
from collections import Counter, defaultdict
from functools import reduce
from math import gcd
from pathlib import Path
from typing import Any

REPO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / "src" / "runtime_guard.py").is_file()), Path(__file__).resolve().parent)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime_guard import bounded_get, enforce_thread_caps, stage_timeout  # noqa: E402

enforce_thread_caps(max_threads=2)

import numpy as np  # noqa: E402
import rdkit  # noqa: E402
import requests  # noqa: E402
import scipy  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import AllChem  # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, milp  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SANDBOX_HMOF_TSV = REPO_ROOT / "sandbox" / "sbx_09_mof_clarke_pivot_sorbents" / "hmof_functionalized_isoreticular_cache.tsv"
HMOF_CACHE_TSV = DATA_DIR / "hmof_functionalized_isoreticular_cache.tsv"
COREMOF_CACHE_TSV = DATA_DIR / "coremof2019_arcmof_experimental_isoreticular_cache.tsv"
OUT_JSON = HERE / "02_solve.json"

AVOGADRO_A3_TO_CM3: float = 0.602214076  # N_A * 1e-24
SCALE_INT: int = 10  # 0.1 A^3 exact integer capacity lattice

ATOMIC_MASS: dict[str, float] = {
    "H": 1.00794, "Li": 6.941, "Be": 9.01218, "B": 10.811, "C": 12.0107,
    "N": 14.0067, "O": 15.9994, "F": 18.9984, "Na": 22.98977, "Mg": 24.305,
    "Al": 26.98154, "Si": 28.0855, "P": 30.9738, "S": 32.065, "Cl": 35.453,
    "K": 39.0983, "Ca": 40.078, "Sc": 44.9559, "Ti": 47.867, "V": 50.9415,
    "Cr": 51.9961, "Mn": 54.938, "Fe": 55.845, "Co": 58.9332, "Ni": 58.6934,
    "Cu": 63.546, "Zn": 65.38, "Ga": 69.723, "Ge": 72.64, "Se": 78.96,
    "Br": 79.904, "Y": 88.9059, "Zr": 91.224, "Nb": 92.9064, "Mo": 95.96,
    "Ru": 101.07, "Rh": 102.9055, "Pd": 106.42, "Ag": 107.8682, "Cd": 112.411,
    "In": 114.818, "Sn": 118.71, "I": 126.9045, "La": 138.9055, "Ce": 140.116,
    "Eu": 151.964, "Gd": 157.25, "Tb": 158.925, "Dy": 162.5, "Er": 167.259,
    "Yb": 173.054, "Hf": 178.49, "W": 183.84, "Bi": 208.98,
}
METALS_EXT: set[str] = {
    "Li", "Be", "Mg", "Al", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co",
    "Ni", "Cu", "Zn", "Ga", "Y", "Zr", "Nb", "Mo", "Ru", "Rh", "Pd", "Ag",
    "Cd", "In", "Sn", "La", "Ce", "Eu", "Gd", "Tb", "Dy", "Er", "Yb", "Hf", "W", "Bi",
}
R_COV: dict[str, float] = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Br": 1.20, "I": 1.39,
}
MAX_VAL: dict[str, int] = {
    "H": 1, "F": 1, "Cl": 1, "Br": 1, "I": 1,
    "O": 2, "N": 3, "C": 4, "B": 4, "Si": 4, "P": 5, "S": 6,
}

SUB_BY_FORMULA: dict[tuple[tuple[str, int], ...], str] = {
    (("F", 1),): "-F",
    (("Cl", 1),): "-Cl",
    (("Br", 1),): "-Br",
    (("I", 1),): "-I",
    (("H", 1), ("O", 1)): "-OH",
    (("H", 2), ("N", 1)): "-NH2",
    (("N", 1), ("O", 2)): "-NO2",
    (("H", 1), ("O", 3), ("S", 1)): "-SO3H",
    (("C", 1), ("F", 3)): "-CF3",
    (("C", 1), ("N", 1)): "-CN",
    (("C", 1), ("H", 3)): "-CH3",
    (("C", 2), ("H", 5)): "-C2H5",
    (("C", 3), ("H", 7)): "-nPr",
    (("C", 4), ("H", 9)): "-nBu",
    (("C", 1), ("H", 3), ("O", 1)): "-OCH3",
    (("C", 2), ("H", 5), ("O", 1)): "-OC2H5",
    (("C", 3), ("H", 7), ("O", 1)): "-OC3H7",
    (("C", 4), ("H", 9), ("O", 1)): "-OC4H9",
    (("C", 1), ("H", 1), ("O", 2)): "-COOH",
    (("C", 1), ("H", 1), ("O", 1)): "-HCO",
    (("C", 6), ("H", 5)): "-Ph",
}

DELTA_MASS_AMU: dict[str, float] = {
    fg: sum(ATOMIC_MASS[el] * c for el, c in ft) - ATOMIC_MASS["H"]
    for ft, fg in SUB_BY_FORMULA.items()
}

FG_REF_SMILES: dict[str, str] = {
    "-H": "c1ccccc1", "-F": "Fc1ccccc1", "-Cl": "Clc1ccccc1", "-Br": "Brc1ccccc1",
    "-I": "Ic1ccccc1", "-OH": "Oc1ccccc1", "-NH2": "Nc1ccccc1", "-NO2": "O=[N+]([O-])c1ccccc1",
    "-SO3H": "O=S(=O)(O)c1ccccc1", "-CF3": "FC(F)(F)c1ccccc1", "-CN": "N#Cc1ccccc1",
    "-CH3": "Cc1ccccc1", "-C2H5": "CCc1ccccc1", "-nPr": "CCCc1ccccc1", "-nBu": "CCCCc1ccccc1",
    "-OCH3": "COc1ccccc1", "-OC2H5": "CCOc1ccccc1", "-OC3H7": "CCCOc1ccccc1",
    "-OC4H9": "CCCCOc1ccccc1", "-COOH": "O=C(O)c1ccccc1", "-HCO": "O=Cc1ccccc1",
    "-Ph": "c1ccc(-c2ccccc2)cc1",
}

RIGID_POLAR_HALIDE_ARYL_FGS: set[str] = {
    "-F", "-Cl", "-Br", "-I", "-OH", "-NH2", "-NO2", "-SO3H",
    "-CF3", "-CN", "-OCH3", "-OC2H5", "-COOH", "-HCO", "-Ph",
}
FLEXIBLE_ALKYL_FGS: set[str] = {"-CH3", "-C2H5", "-nPr", "-nBu", "-OC3H7", "-OC4H9"}

KINETIC_DIAMETER_A: dict[str, float] = {
    "CO2": 3.30,
    "N2": 3.64,
    "CH4": 3.80,
    "XeKr": 4.05,
}

# NIST / handbook saturated condensed-phase adsorbate molar densities (mol L^-1 == mol g / (kg cm^3))
RHO_MOLAR_LIQ: dict[str, float] = {
    "CO2": 23.4,
    "CH4": 26.4,
    "XeKr": 22.5,
    "N2": 28.8,
}

GAS_BENCHMARKS: tuple[tuple[str, str, str, str, str, float, float, float], ...] = (
    ("CO2_PSA_2p5_0p1", "CO2", "co2_0p01_mol_kg", "co2_0p10_mol_kg", "co2_2p50_mol_kg", 0.01, 0.10, 2.50),
    ("CO2_VSA_0p5_0p05", "CO2", "co2_0p01_mol_kg", "co2_0p05_mol_kg", "co2_0p50_mol_kg", 0.01, 0.05, 0.50),
    ("CH4_PSA_4p5_0p5", "CH4", "ch4_0p05_mol_kg", "ch4_0p50_mol_kg", "ch4_4p50_mol_kg", 0.05, 0.50, 4.50),
    ("XeKr_PSA_10_1", "XeKr", "xekr_1p0_mol_kg", "xekr_1p0_mol_kg", "xekr_10p0_mol_kg", 1.00, 1.00, 10.00),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def compute_rdkit_vdw_increments() -> dict[str, float]:
    """Compute 3D RDKit ETKDGv3/MMFF substituent van der Waals volume increments Delta V_vdW(R) in A^3."""
    vols: dict[str, float] = {}
    for fg, smi in FG_REF_SMILES.items():
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        params = AllChem.ETKDGv3()
        params.randomSeed = 20261129
        AllChem.EmbedMolecule(mol, params)
        AllChem.MMFFOptimizeMolecule(mol)
        vols[fg] = float(AllChem.ComputeMolVolume(mol, gridSpacing=0.15))
    v0 = vols["-H"]
    return {fg: max(0.0, vols[fg] - v0) for fg in vols}


def cell_matrix_and_vol(
    a: float, b: float, c: float, alpha: float, beta: float, gamma: float
) -> tuple[np.ndarray, float]:
    ar, br, gr = map(math.radians, (alpha, beta, gamma))
    ca, cb, cg = math.cos(ar), math.cos(br), math.cos(gr)
    sg = math.sin(gr)
    v = math.sqrt(max(0.0, 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg))
    mat = np.array(
        [
            [a, b * cg, c * cb],
            [0.0, b * sg, c * (ca - cb * cg) / sg],
            [0.0, 0.0, c * v / sg],
        ],
        dtype=np.float64,
    )
    return mat, float(a * b * c * v)


def parse_experimental_cif_vec(cif_str: str) -> dict[str, Any] | None:
    """Vectorized periodic CIF parser resolving inorganic bridges, organic linkers, and R-group counts."""
    a = b = c = alpha = beta = gamma = None
    elems: list[str] = []
    fracs: list[list[float]] = []
    headers: list[str] = []
    in_atoms = False

    for raw in cif_str.splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith("_cell_length_a"):
            a = float(ln.split()[1].split("(")[0])
        elif ln.startswith("_cell_length_b"):
            b = float(ln.split()[1].split("(")[0])
        elif ln.startswith("_cell_length_c"):
            c = float(ln.split()[1].split("(")[0])
        elif ln.startswith("_cell_angle_alpha"):
            alpha = float(ln.split()[1].split("(")[0])
        elif ln.startswith("_cell_angle_beta"):
            beta = float(ln.split()[1].split("(")[0])
        elif ln.startswith("_cell_angle_gamma"):
            gamma = float(ln.split()[1].split("(")[0])
        elif ln.startswith("loop_"):
            in_atoms = False
            headers = []
        elif ln.startswith("_atom_site_"):
            headers.append(ln.split()[0])
            in_atoms = True
        elif in_atoms and not ln.startswith("_"):
            parts = ln.split()
            if len(parts) >= len(headers) and "_atom_site_fract_x" in headers:
                sym_col = headers.index("_atom_site_type_symbol") if "_atom_site_type_symbol" in headers else 1
                el = "".join(ch for ch in parts[sym_col] if ch.isalpha())
                elems.append(el)
                fracs.append(
                    [
                        float(parts[headers.index("_atom_site_fract_x")].split("(")[0]),
                        float(parts[headers.index("_atom_site_fract_y")].split("(")[0]),
                        float(parts[headers.index("_atom_site_fract_z")].split("(")[0]),
                    ]
                )

    if a is None or b is None or c is None or alpha is None or beta is None or gamma is None:
        return None
    if not elems or len(elems) > 950 or any(el not in ATOMIC_MASS for el in elems):
        return None

    L, vol_a3 = cell_matrix_and_vol(a, b, c, alpha, beta, gamma)
    F = np.array(fracs, dtype=np.float64)
    n_atoms = len(elems)
    is_m = np.array([e in METALS_EXT for e in elems], dtype=bool)
    metal_idx = np.nonzero(is_m)[0].tolist()
    non_m = np.nonzero(~is_m)[0]
    if not metal_idx or len(non_m) == 0:
        return None

    Fn = F[non_m]
    dFn = Fn[:, None, :] - Fn[None, :, :]
    dFn -= np.round(dFn)
    Dn = np.linalg.norm(dFn @ L.T, axis=-1)
    iu, ju = np.nonzero(np.triu((Dn > 0.68) & (Dn <= 2.65), k=1))

    cand_edges: list[tuple[float, int, int]] = []
    for idx_k in range(len(iu)):
        ia = int(iu[idx_k])
        ib = int(ju[idx_k])
        i = int(non_m[ia])
        j = int(non_m[ib])
        ei = elems[i]
        ej = elems[j]
        if ei == "H" and ej == "H":
            continue
        dij = float(Dn[ia, ib])
        if ei == "H" or ej == "H":
            if dij <= 1.24:
                cand_edges.append((dij, i, j))
        else:
            if 0.95 < dij <= R_COV.get(ei, 0.77) + R_COV.get(ej, 0.77) + 0.24:
                cand_edges.append((dij, i, j))

    cand_edges.sort(key=lambda x: x[0])
    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    for _, i, j in cand_edges:
        if len(adj[i]) < MAX_VAL.get(elems[i], 4) and len(adj[j]) < MAX_VAL.get(elems[j], 4):
            adj[i].append(j)
            adj[j].append(i)

    Fm = F[metal_idx]
    dFm = Fm[:, None, :] - Fn[None, :, :]
    dFm -= np.round(dFm)
    Dm = np.linalg.norm(dFm @ L.T, axis=-1)
    min_dm = np.min(Dm, axis=0)
    coord_to_metal = {
        int(non_m[ia])
        for ia in range(len(non_m))
        if elems[int(non_m[ia])] in ("O", "N", "S", "F", "Cl") and min_dm[ia] < 2.55
    }
    coord_carbons = {
        int(i)
        for i in non_m
        if elems[int(i)] == "C"
        and sum(1 for nb in adj[int(i)] if elems[nb] in ("O", "N", "S") and nb in coord_to_metal) >= 2
    }

    visited = [False] * n_atoms
    linker_cores: list[str] = []
    total_subs: Counter[str] = Counter()
    sub_sites = 0

    for i_np in non_m:
        i = int(i_np)
        if visited[i]:
            continue
        comp: list[int] = []
        q = [i]
        visited[i] = True
        while q:
            u = q.pop()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        if not any(elems[x] == "C" for x in comp):
            if any(x in coord_to_metal for x in comp):
                continue
            return None
        anchors = {x for x in comp if x in coord_to_metal or x in coord_carbons}
        if len(anchors) < 2:
            return None

        cand_branches: list[tuple[int, int, int, frozenset[int]]] = []
        for u in comp:
            for v in adj[u]:
                seen_b = {v}
                qb = [v]
                has_anc = False
                while qb:
                    curr = qb.pop()
                    if curr in anchors:
                        has_anc = True
                        break
                    for w in adj[curr]:
                        if w != u and w not in seen_b:
                            seen_b.add(w)
                            qb.append(w)
                if not has_anc and not (len(seen_b) == 1 and elems[v] == "H"):
                    cand_branches.append((len(seen_b), u, v, frozenset(seen_b)))

        cand_branches.sort(reverse=True)
        kept: list[tuple[int, frozenset[int]]] = []
        covered: set[int] = set()
        for _, u, _, bset in cand_branches:
            if bset & covered:
                continue
            covered |= bset
            kept.append((u, bset))

        for _, bset in kept:
            form = tuple(sorted(Counter(elems[idx] for idx in bset).items()))
            fg = SUB_BY_FORMULA.get(form)
            if fg is None:
                return None
            total_subs[fg] += 1

        core_cnt = Counter(elems[idx] for idx in comp if idx not in covered)
        core_cnt["H"] += len(kept)
        sub_sites += core_cnt["H"]
        linker_cores.append("".join(f"{el}{core_cnt[el]}" for el in sorted(core_cnt)))

    if not linker_cores:
        return None

    mcnt = Counter(elems[i] for i in metal_idx)
    mset = sorted(mcnt.keys())
    if len(mset) != 1:
        return None
    m_el = mset[0]
    m_n = mcnt[m_el]
    cell_mass = sum(ATOMIC_MASS[el] for el in elems)
    rho = cell_mass / (AVOGADRO_A3_TO_CM3 * vol_a3)

    return {
        "metal_el": m_el,
        "metal_n": int(m_n),
        "cell_volume_A3": float(vol_a3),
        "cell_mass_amu": float(cell_mass),
        "rho_cryst_g_cm3": float(rho),
        "n_ch_sites_cell": int(sub_sites),
        "linker_cnt": Counter(linker_cores),
        "subs": dict(sorted(total_subs.items())),
    }


def canonical_csd_prefix(stem: str) -> str:
    """Extract canonical 6-letter CSD refcode prefix (or DOI paper structure ID) to block redetermination duplicates."""
    clean = stem.replace("_clean_h", "").replace("_clean", "").replace("_freeONLY", "").replace("_SL", "").replace("_manual", "").replace("_charged", "")
    m = re.match(r"^([A-Z]{6})\d{0,2}$", clean)
    if m:
        return m.group(1)
    return clean


def ensure_hmof_cache() -> list[dict[str, Any]]:
    if not HMOF_CACHE_TSV.exists():
        if not SANDBOX_HMOF_TSV.exists():
            raise FileNotFoundError(f"Missing baseline hMOF cache: {SANDBOX_HMOF_TSV.name}")
        shutil.copyfile(SANDBOX_HMOF_TSV, HMOF_CACHE_TSV)
    with HMOF_CACHE_TSV.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def harvest_or_load_coremof_cache(refresh: bool = False) -> list[dict[str, Any]]:
    """Harvest or load RCSR-topology-locked, CSD-deduplicated CoRE-MOF 2019 + ARC-MOF DB12 DFT-REPEAT cohort."""
    cols = [
        "stem", "arcmof_key", "csd_prefix", "family_id", "metal_el", "topology", "catenated_copies",
        "z_red", "cell_volume_A3", "reduced_vol_A3", "cell_mass_amu", "rho_cryst_g_cm3",
        "void_fraction", "av_cm3_g", "v_free_A3", "pld_A", "lcd_A", "n_ch_sites_cell",
        "fg_label", "n_sub_total", "subs_json", "reduced_subs_json",
        "co2_0p015_mol_kg", "co2_0p15_mol_kg", "co2_hoa_kcal_mol",
        "co2_ng_0p10_mol_kg", "co2_ng_1p00_mol_kg",
        "co2_lf_0p26_mol_kg", "co2_lf_3p20_mol_kg",
    ]
    if COREMOF_CACHE_TSV.exists() and not refresh:
        with COREMOF_CACHE_TSV.open("r", encoding="utf-8", newline="") as fh:
            raw_rows = list(csv.DictReader(fh, delimiter="\t"))
        seen_comp: set[tuple[str, str]] = set()
        dedup_rows: list[dict[str, Any]] = []
        for r in raw_rows:
            ck = (r["family_id"], r["reduced_subs_json"])
            if ck not in seen_comp:
                seen_comp.add(ck)
                dedup_rows.append(r)
        if len(dedup_rows) != len(raw_rows):
            with COREMOF_CACHE_TSV.open("w", encoding="utf-8", newline="") as fh_w:
                writer = csv.DictWriter(fh_w, fieldnames=cols, delimiter="\t")
                writer.writeheader()
                writer.writerows(dedup_rows)
        return dedup_rows

    # Stage A: Fetch CoRE-MOF 2019 ASR metadata, RCSR topologies, and parse CIFs
    with stage_timeout(60, label="coremof_cif_and_topology_harvest"):
        r_top = bounded_get(
            "https://zenodo.org/api/records/14184621/files/topologies_individual_with_domains.tsv/content"
        )
        topo_map: dict[str, tuple[str, int]] = {}
        for ln in r_top.text.splitlines()[1:]:
            parts = ln.split("\t")
            if len(parts) >= 4:
                fn_stem = parts[0].replace(".cif", "").strip()
                top_s = parts[2].strip()
                cat_s = parts[3].strip()
                if top_s and top_s not in ("UNKNOWN", "ERROR", "NA", "None", "-"):
                    cat_i = int(cat_s) if cat_s.isdigit() else 1
                    topo_map[fn_stem] = (top_s, cat_i)

        r_csv = bounded_get(
            "https://raw.githubusercontent.com/AndreyBezrukov/CoREMOF_dashboard/master/2019-11-01-ASR-public_12020.csv"
        )
        meta: dict[str, dict[str, float]] = {}
        for ln in r_csv.text.splitlines()[1:]:
            p = ln.split(",")
            if len(p) > 12 and p[0] and float(p[9]) > 0.01:
                meta[p[0].strip()] = {
                    "lcd_A": float(p[1]),
                    "pld_A": float(p[2]),
                    "vf": float(p[9]),
                    "av_cm3_g": float(p[10]),
                }

        r_tar = bounded_get(
            "https://raw.githubusercontent.com/coudertlab/CoRE-MOF/main/src/CoRE_MOF/data/2019-ASR.tar.xz",
            timeout=(5.0, 35.0),
        )
        parsed_crysts: list[dict[str, Any]] = []
        with tarfile.open(fileobj=io.BytesIO(r_tar.content), mode="r:xz") as tf:
            for member in tf.getmembers():
                if not member.isfile() or not member.name.endswith(".cif") or member.size > 95000:
                    continue
                stem = member.name.split("/")[-1].replace(".cif", "")
                if stem not in meta or stem not in topo_map:
                    continue
                cif_s = tf.extractfile(member).read().decode("utf-8", errors="ignore")
                if cif_s.count("\n") > 1050:
                    continue
                cr = parse_experimental_cif_vec(cif_s)
                if cr is None:
                    continue
                top_s, cat_i = topo_map[stem]
                vals = list(cr["linker_cnt"].values()) + [cr["metal_n"]]
                g = reduce(gcd, vals)
                red_l = "+".join(f"{k}x{v // g}" for k, v in sorted(cr["linker_cnt"].items()))
                fam_base = f"{cr['metal_el']}{cr['metal_n'] // g}|{top_s}.cat{cat_i}|{red_l}"
                red_subs = {fg: cnt / g for fg, cnt in cr["subs"].items()}
                parsed_crysts.append(
                    {
                        "stem": stem,
                        "csd_prefix": canonical_csd_prefix(stem),
                        "fam_base": fam_base,
                        "metal_el": cr["metal_el"],
                        "topology": top_s,
                        "catenated_copies": cat_i,
                        "z_red": g,
                        "cell_volume_A3": cr["cell_volume_A3"],
                        "reduced_vol_A3": cr["cell_volume_A3"] / g,
                        "cell_mass_amu": cr["cell_mass_amu"],
                        "rho_cryst_g_cm3": cr["rho_cryst_g_cm3"],
                        "n_ch_sites_cell": cr["n_ch_sites_cell"],
                        "subs": cr["subs"],
                        "red_subs": red_subs,
                        "meta": meta[stem],
                    }
                )

    # Group into RCSR-locked, <=15%-cell-conserved, CSD-deduplicated experimental families
    by_base: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in parsed_crysts:
        by_base[item["fam_base"]].append(item)

    candidate_items: list[dict[str, Any]] = []
    for fam_base, items in sorted(by_base.items()):
        pars = [x for x in items if len(x["subs"]) == 0]
        funcs = [x for x in items if len(x["subs"]) > 0]
        if not pars or not funcs:
            continue
        pars.sort(key=lambda x: x["reduced_vol_A3"])
        used_csd: set[str] = set()
        sub_idx = 0
        for pm in pars:
            if pm["csd_prefix"] in used_csd:
                continue
            v0 = pm["reduced_vol_A3"]
            matched_f: list[dict[str, Any]] = []
            for fc in sorted(funcs, key=lambda z: z["stem"]):
                if fc["csd_prefix"] in used_csd or fc["csd_prefix"] == pm["csd_prefix"]:
                    continue
                if abs(fc["reduced_vol_A3"] - v0) / v0 > 0.15:
                    continue
                used_csd.add(fc["csd_prefix"])
                matched_f.append(fc)
            if matched_f:
                used_csd.add(pm["csd_prefix"])
                fam_id = f"{fam_base}|V{int(round(v0))}_{sub_idx}"
                sub_idx += 1
                pm_copy = dict(pm)
                pm_copy["family_id"] = fam_id
                candidate_items.append(pm_copy)
                for fc in matched_f:
                    fc_copy = dict(fc)
                    fc_copy["family_id"] = fam_id
                    candidate_items.append(fc_copy)

    # Map candidate stems to ARC-MOF DB12 identifiers
    stem_lookup: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in candidate_items:
        st = it["stem"]
        base_r = st.replace("_clean_h", "").replace("_clean", "").replace("_freeONLY", "")
        for cand_k in {st, f"{base_r}_clean", f"{base_r}_freeONLY"}:
            stem_lookup[cand_k].append(it)

    iso_store: dict[str, dict[str, float]] = defaultdict(dict)

    def _stream_arcmof_csv(fname: str, tag_lo: tuple[float, str], tag_hi: tuple[float, str], hoa_col: str | None = None) -> None:
        url = f"https://zenodo.org/api/records/16802743/files/{fname}/content"
        resp = requests.get(url, stream=True, timeout=(5.0, 25.0), headers={"User-Agent": "science-exploration/2.0"})
        resp.raise_for_status()
        hdr_seen = False
        for ln in resp.iter_lines(decode_unicode=True):
            if not hdr_seen:
                hdr_seen = True
                continue
            if not ln.startswith("DB12-"):
                continue
            p = ln.split(",")
            k_clean = p[0][5:].replace("_repeat", "")
            if k_clean not in stem_lookup:
                continue
            pr = round(float(p[2]), 4)
            mmol_g = float(p[4])
            if abs(pr - tag_lo[0]) < 1e-3:
                iso_store[k_clean][tag_lo[1]] = mmol_g
                if hoa_col is not None and p[10] and p[10] != "nan":
                    iso_store[k_clean][hoa_col] = float(p[10])
            elif abs(pr - tag_hi[0]) < 1e-3:
                iso_store[k_clean][tag_hi[1]] = mmol_g

    with stage_timeout(60, label="stream_arcmof_postcomb_vsa"):
        _stream_arcmof_csv("post_comb_vsa-CO2.csv", (0.015, "co2_0p015_mol_kg"), (0.15, "co2_0p15_mol_kg"), "co2_hoa_kcal_mol")
    with stage_timeout(60, label="stream_arcmof_methane_purif"):
        _stream_arcmof_csv("methane_purification-CO2.csv", (0.10, "co2_ng_0p10_mol_kg"), (1.00, "co2_ng_1p00_mol_kg"))
    with stage_timeout(60, label="stream_arcmof_landfill"):
        _stream_arcmof_csv("landfill-CO2.csv", (0.26, "co2_lf_0p26_mol_kg"), (3.20, "co2_lf_3p20_mol_kg"))

    # Emit only families whose parent AND >=1 child have verified ARC-MOF DFT-REPEAT isotherms!
    rows_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in candidate_items:
        st = it["stem"]
        base_r = st.replace("_clean_h", "").replace("_clean", "").replace("_freeONLY", "")
        matched_ak = None
        for cand_k in (st, f"{base_r}_clean", f"{base_r}_freeONLY"):
            if cand_k in iso_store and "co2_0p015_mol_kg" in iso_store[cand_k] and "co2_0p15_mol_kg" in iso_store[cand_k]:
                matched_ak = cand_k
                break
        if matched_ak is None:
            continue
        isos = iso_store[matched_ak]
        m = it["meta"]
        n_sub = sum(it["subs"].values())
        fg_lbl = "-H" if n_sub == 0 else "+".join(f"{k}:{v}" for k, v in it["subs"].items())
        out_r: dict[str, Any] = {
            "stem": st,
            "arcmof_key": f"DB12-{matched_ak}_repeat",
            "csd_prefix": it["csd_prefix"],
            "family_id": it["family_id"],
            "metal_el": it["metal_el"],
            "topology": it["topology"],
            "catenated_copies": it["catenated_copies"],
            "z_red": it["z_red"],
            "cell_volume_A3": f"{it['cell_volume_A3']:.6f}",
            "reduced_vol_A3": f"{it['reduced_vol_A3']:.6f}",
            "cell_mass_amu": f"{it['cell_mass_amu']:.4f}",
            "rho_cryst_g_cm3": f"{it['rho_cryst_g_cm3']:.6f}",
            "void_fraction": f"{m['vf']:.6f}",
            "av_cm3_g": f"{m['av_cm3_g']:.6f}",
            "v_free_A3": f"{(m['vf'] * it['cell_volume_A3']):.6f}",
            "pld_A": f"{m['pld_A']:.4f}",
            "lcd_A": f"{m['lcd_A']:.4f}",
            "n_ch_sites_cell": it["n_ch_sites_cell"],
            "fg_label": fg_lbl,
            "n_sub_total": n_sub,
            "subs_json": json.dumps(it["subs"], separators=(",", ":")),
            "reduced_subs_json": json.dumps({k: round(v, 4) for k, v in sorted(it["red_subs"].items())}, separators=(",", ":")),
        }
        for c_iso in (
            "co2_0p015_mol_kg", "co2_0p15_mol_kg", "co2_hoa_kcal_mol",
            "co2_ng_0p10_mol_kg", "co2_ng_1p00_mol_kg",
            "co2_lf_0p26_mol_kg", "co2_lf_3p20_mol_kg",
        ):
            val = isos.get(c_iso)
            out_r[c_iso] = "" if val is None else f"{val:.6f}"
        rows_by_fam[it["family_id"]].append(out_r)

    final_rows: list[dict[str, Any]] = []
    for fid, flst in sorted(rows_by_fam.items()):
        seen_chem: set[str] = set()
        dedup_flst: list[dict[str, Any]] = []
        for r in flst:
            rs_key = r["reduced_subs_json"]
            if rs_key not in seen_chem:
                seen_chem.add(rs_key)
                dedup_flst.append(r)
        has_par = any(int(r["n_sub_total"]) == 0 for r in dedup_flst)
        has_func = any(int(r["n_sub_total"]) > 0 for r in dedup_flst)
        if has_par and has_func:
            final_rows.extend(dedup_flst)

    with COREMOF_CACHE_TSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        writer.writeheader()
        writer.writerows(final_rows)

    return harvest_or_load_coremof_cache(refresh=False)


def solve_knapsack_dp(v: np.ndarray, w_int: np.ndarray, cap_int: int) -> tuple[float, list[int]]:
    if cap_int <= 0 or len(v) == 0:
        return 0.0, []
    idx = [i for i in range(len(v)) if v[i] > 0.0 and int(w_int[i]) <= cap_int]
    if not idx:
        return 0.0, []
    if sum(int(w_int[i]) for i in idx) <= cap_int:
        return float(sum(float(v[i]) for i in idx)), idx

    m = len(idx)
    dp = np.zeros((m + 1, cap_int + 1), dtype=np.float64)
    for r_i, orig_i in enumerate(idx, start=1):
        wi = int(w_int[orig_i])
        vi = float(v[orig_i])
        dp[r_i, :wi] = dp[r_i - 1, :wi]
        cand = dp[r_i - 1, :-wi] + vi
        prev = dp[r_i - 1, wi:]
        dp[r_i, wi:] = np.where(cand > prev, cand, prev)

    chosen: list[int] = []
    rem = cap_int
    for r_i in range(m, 0, -1):
        orig_i = idx[r_i - 1]
        wi = int(w_int[orig_i])
        if rem >= wi and dp[r_i, rem] > dp[r_i - 1, rem] + 1e-13:
            chosen.append(orig_i)
            rem -= wi
    chosen.reverse()
    return float(dp[m, cap_int]), chosen


def solve_knapsack_bnb(v: np.ndarray, w_int: np.ndarray, cap_int: int) -> float:
    if cap_int <= 0 or len(v) == 0:
        return 0.0
    items = [(float(v[i]), int(w_int[i])) for i in range(len(v)) if v[i] > 0.0 and int(w_int[i]) <= cap_int]
    if not items:
        return 0.0
    if sum(w for _, w in items) <= cap_int:
        return float(sum(val for val, _ in items))
    items.sort(key=lambda x: x[0] / x[1], reverse=True)
    n = len(items)
    best = 0.0

    def _lp_ub(idx: int, cur_w: int, cur_v: float) -> float:
        rem = cap_int - cur_w
        ub = cur_v
        for j in range(idx, n):
            vj, wj = items[j]
            if wj <= rem:
                rem -= wj
                ub += vj
            else:
                ub += vj * (rem / wj)
                break
        return ub

    def _dfs(idx: int, cur_w: int, cur_v: float) -> None:
        nonlocal best
        if cur_v > best:
            best = cur_v
        if idx >= n or _lp_ub(idx, cur_w, cur_v) <= best + 1e-13:
            return
        vj, wj = items[idx]
        if cur_w + wj <= cap_int:
            _dfs(idx + 1, cur_w + wj, cur_v + vj)
        _dfs(idx + 1, cur_w, cur_v)

    _dfs(0, 0, 0.0)
    return float(best)


def solve_knapsack_milp(v: np.ndarray, w_int: np.ndarray, cap_int: int) -> float:
    if cap_int <= 0 or len(v) == 0:
        return 0.0
    idx = [i for i in range(len(v)) if v[i] > 0.0 and int(w_int[i]) <= cap_int]
    if not idx:
        return 0.0
    v_sub = np.array([float(v[i]) for i in idx], dtype=np.float64)
    w_sub = np.array([float(w_int[i]) for i in idx], dtype=np.float64)
    if float(np.sum(w_sub)) <= float(cap_int):
        return float(np.sum(v_sub))
    res = milp(
        c=-v_sub,
        integrality=np.ones(len(idx), dtype=int),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(w_sub.reshape(1, -1), -np.inf, float(cap_int)),
        options={"mip_rel_gap": 0.0},
    )
    if not res.success:
        raise RuntimeError(f"HiGHS MILP failed: {res.message}")
    return float(-res.fun)


def build_clean_hmof_families(
    rows: list[dict[str, Any]], min_func_children: int = 3
) -> dict[str, tuple[dict[str, Any], list[dict[str, Any]]]]:
    by_scaf: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        mid = r["mofid"]
        if not mid or "MOFid-v1." not in mid:
            continue
        topo = mid.split("MOFid-v1.", 1)[1].strip()
        if any(bad in topo for bad in ("ERROR", "UNKNOWN", "NA")):
            continue
        topo_clean = topo.split(";")[0].strip()
        v_cell = int(round(float(r["cell_volume_A3"])))
        key = f"{r['scaffold_id']}|{topo_clean}|V{v_cell}"
        by_scaf[key].append(r)

    families: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    for k, lst in sorted(by_scaf.items()):
        pars = [x for x in lst if int(x["n_sub_total"]) == 0]
        funcs = [x for x in lst if int(x["n_sub_total"]) > 0]
        if pars and len(funcs) >= min_func_children:
            pars.sort(key=lambda x: float(x["v_free_A3"]))
            families[k] = (pars[len(pars) // 2], funcs)
    return families


def build_complementary_pool(
    v_hat: dict[str, float], w_hat: dict[str, float], z_cat: int, n_sites_cell: int
) -> tuple[np.ndarray, np.ndarray]:
    pos_fgs = sorted([(v_hat[f] / w_hat[f], f) for f in v_hat if f in w_hat and v_hat[f] > 0.0], reverse=True)
    comp_v: list[float] = []
    comp_w: list[int] = []
    sites_used = 0
    while sites_used < n_sites_cell and pos_fgs:
        progressed = False
        for _, fg_c in pos_fgs:
            if sites_used + z_cat <= n_sites_cell:
                comp_v.append(float(v_hat[fg_c] * z_cat))
                comp_w.append(max(1, int(round(SCALE_INT * w_hat[fg_c] * z_cat))))
                sites_used += z_cat
                progressed = True
        if not progressed:
            break
    return np.array(comp_v, dtype=np.float64), np.array(comp_w, dtype=int)


def compute_wmax(par: dict[str, Any], d_kin: float, mode: str, alpha: float = 3.0) -> float:
    pld0 = float(par["pld_A"])
    lcd0 = max(pld0, float(par["lcd_A"]))
    vp = float(par["v_free_A3"])
    base = vp * max(0.0, 1.0 - (d_kin / pld0) ** 2)
    if mode == "throat":
        return base * ((pld0 / lcd0) ** alpha)
    return base


def langmuir_phys_delta_q(
    par: dict[str, Any],
    subs: dict[str, float],
    v_hat: dict[str, float],
    w_hat: dict[str, float],
    gas: str,
    p_ref: float,
    p_lo: float,
    p_hi: float,
    kh_val_par: float,
    v0_override: float | None = None,
    m0_override: float | None = None,
) -> tuple[float, float, float]:
    """Zero-parameter analytical Langmuir-gravimetric swing prediction (0 fitted weights)."""
    av0 = float(par["av_cm3_g"])
    v0 = float(par["v_free_A3"]) if v0_override is None else v0_override
    m0_amu = (
        float(par["rho_cryst_g_cm3"]) * AVOGADRO_A3_TO_CM3 * float(par["cell_volume_A3"])
        if m0_override is None
        else m0_override
    )
    dm_amu = sum(cnt * DELTA_MASS_AMU[fg] for fg, cnt in subs.items())
    w_tot = sum(cnt * w_hat[fg] for fg, cnt in subs.items())
    gamma_grav = (m0_amu / max(1.0, m0_amu + dm_amu)) * max(0.02, 1.0 - w_tot / max(1.0, v0))
    qmax0 = max(0.5, RHO_MOLAR_LIQ[gas] * av0)
    q_ref0 = max(1e-6, kh_val_par)
    th0 = min(0.92, q_ref0 / qmax0)
    kh0 = th0 / (p_ref * (1.0 - th0))
    v_m = sum(cnt * v_hat.get(fg, 0.0) for fg, cnt in subs.items())
    kh_x = kh0 * math.exp(min(8.0, v_m)) / max(0.10, gamma_grav)
    wc0_lang = qmax0 * (kh0 * p_hi / (1.0 + kh0 * p_hi) - kh0 * p_lo / (1.0 + kh0 * p_lo))
    wcx_lang = gamma_grav * qmax0 * (kh_x * p_hi / (1.0 + kh_x * p_hi) - kh_x * p_lo / (1.0 + kh_x * p_lo))
    return wcx_lang - wc0_lang, wcx_lang, wc0_lang


def score_vcg_phys_scaffold(
    par: dict[str, Any],
    subs: dict[str, float],
    v_hat: dict[str, float],
    w_hat: dict[str, float],
    gas: str,
    d_kin: float,
    p_ref: float,
    p_lo: float,
    p_hi: float,
    kh_val_par: float,
    z_cat: int,
    n_sites_cell: int,
    alpha: float = 3.0,
    v0_override: float | None = None,
    m0_override: float | None = None,
    wm_override: float | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray, int]:
    """Compute zero-parameter S_VCG,phys and Leave-One-Out physical Clarke shadow tax."""
    wm = compute_wmax(par, d_kin, "throat", alpha=alpha) if wm_override is None else wm_override
    wm_i = int(round(SCALE_INT * wm))
    dq_phys, _, wc0_l = langmuir_phys_delta_q(
        par, subs, v_hat, w_hat, gas, p_ref, p_lo, p_hi, kh_val_par, v0_override=v0_override, m0_override=m0_override
    )
    v_phys_fg: dict[str, float] = {}
    for fg in w_hat:
        dq_fg, _, _ = langmuir_phys_delta_q(
            par, {fg: float(z_cat)}, v_hat, w_hat, gas, p_ref, p_lo, p_hi, kh_val_par,
            v0_override=v0_override, m0_override=m0_override
        )
        v_phys_fg[fg] = max(0.0, dq_fg / max(1, z_cat))
    cv_p, cw_p = build_complementary_pool(v_phys_fg, w_hat, max(1, z_cat), max(1, n_sites_cell))
    w_wo_p, _ = solve_knapsack_dp(cv_p, cw_p, wm_i)
    md_p = max(
        (float(cv_p[i]) / (int(cw_p[i]) / SCALE_INT) for i in range(len(cv_p))),
        default=(wc0_l / max(1.0, wm)),
    )
    w_m = sum(cnt * w_hat[fg] for fg, cnt in subs.items())
    w_m_i = int(round(SCALE_INT * w_m))
    if w_m_i <= wm_i:
        tax_p = w_wo_p - solve_knapsack_dp(cv_p, cw_p, wm_i - w_m_i)[0]
        sv_p = dq_phys - tax_p
    else:
        tax_p = wc0_l + w_wo_p + md_p * (w_m - wm)
        sv_p = -tax_p
    return sv_p, tax_p, cv_p, cw_p, wm_i


def cluster_bootstrap_spearman(
    scores: np.ndarray, targets: np.ndarray, fam_ids: list[str], n_boot: int = 800, seed: int = 20261129
) -> tuple[float, list[float]]:
    """Family-cluster bootstrap 95% confidence interval for Spearman rho."""
    rho = float(spearmanr(scores, targets).statistic)
    by_f: dict[str, list[int]] = defaultdict(list)
    for idx, f in enumerate(fam_ids):
        by_f[f].append(idx)
    fkeys = sorted(by_f.keys())
    nf = len(fkeys)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen_f = rng.integers(0, nf, size=nf)
        ix = [i for fk_i in chosen_f for i in by_f[fkeys[int(fk_i)]]]
        val = spearmanr(scores[ix], targets[ix]).statistic
        boots[b] = 0.0 if math.isnan(val) else float(val)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(rho, 4), [round(float(lo), 4), round(float(hi), 4)]


def paired_cluster_bootstrap_spearman_delta(
    s_cand: np.ndarray,
    s_ctrl: np.ndarray,
    targets: np.ndarray,
    fam_ids: list[str],
    n_boot: int = 2000,
    seed: int = 20261129,
) -> dict[str, Any]:
    """Paired scaffold-family cluster-bootstrap delta, 95% CI, and two-sided p-value (zero split pseudoreplication)."""
    obs = float(spearmanr(s_cand, targets).statistic) - float(spearmanr(s_ctrl, targets).statistic)
    by_f: dict[str, list[int]] = defaultdict(list)
    for idx, f in enumerate(fam_ids):
        by_f[f].append(idx)
    fkeys = sorted(by_f.keys())
    nf = len(fkeys)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        cf = rng.integers(0, nf, size=nf)
        ix = [i for fk_i in cf for i in by_f[fkeys[int(fk_i)]]]
        r1 = spearmanr(s_cand[ix], targets[ix]).statistic
        r0 = spearmanr(s_ctrl[ix], targets[ix]).statistic
        v1 = 0.0 if math.isnan(r1) else float(r1)
        v0 = 0.0 if math.isnan(r0) else float(r0)
        diffs[b] = v1 - v0
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_le = (1.0 + float(np.sum(diffs <= 0.0))) / (n_boot + 1.0)
    p_ge = (1.0 + float(np.sum(diffs >= 0.0))) / (n_boot + 1.0)
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "n_independent_families": nf,
        "delta_rho": round(obs, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_two_sided": round(p_two, 5),
    }


def run_solve(refresh: bool = False) -> dict[str, Any]:
    t0 = time.time()

    hmof_rows = ensure_hmof_cache()
    coremof_rows = harvest_or_load_coremof_cache(refresh=refresh)

    with stage_timeout(60, label="rdkit_3d_vdw_increments"):
        vdw = compute_rdkit_vdw_increments()

    families = build_clean_hmof_families(hmof_rows, min_func_children=3)
    loso_families = {k: v for k, v in families.items() if len(v[1]) >= 5}

    # 1. Baseline & Crystallographic Volume-Sum-Rule Invariants
    with stage_timeout(60, label="crystallographic_invariants"):
        hmof0 = next(r for r in hmof_rows if r["name"] == "hMOF-0")
        rho_cif = float(hmof0["rho_cryst_g_cm3"])
        rho_sa = float(hmof0["sa_m2_cm3"]) / float(hmof0["sa_m2_g"])
        rho_rel_err = abs(rho_cif - rho_sa) / rho_sa

        rel_cell_drifts: list[float] = []
        n_func_total = 0
        n_monotone_loss = 0
        n_rigid_tot = n_rigid_def = 0
        n_alkyl_tot = n_alkyl_def = 0
        fg_he_ratios: dict[str, list[float]] = defaultdict(list)
        choked_bulk_occ: list[float] = []

        for _, (par, funcs) in families.items():
            vp = float(par["v_free_A3"])
            cp = float(par["cell_volume_A3"])
            pld0 = float(par["pld_A"])
            for x in funcs:
                n_func_total += 1
                vx = float(x["v_free_A3"])
                cx = float(x["cell_volume_A3"])
                rel_cell_drifts.append(abs(cx - cp) / cp)
                if vx < vp:
                    n_monotone_loss += 1
                subs = json.loads(x["subs_json"])
                sv = sum(cnt * vdw[fg] for fg, cnt in subs.items())
                is_def = vx <= vp - sv + 1e-6
                fg_set = set(subs.keys())
                if fg_set <= RIGID_POLAR_HALIDE_ARYL_FGS:
                    n_rigid_tot += 1
                    if is_def:
                        n_rigid_def += 1
                elif fg_set <= FLEXIBLE_ALKYL_FGS:
                    n_alkyl_tot += 1
                    if is_def:
                        n_alkyl_def += 1
                if len(subs) == 1 and sv > 0:
                    fg_only, _ = next(iter(subs.items()))
                    fg_he_ratios[fg_only].append((vp - vx) / sv)
                if pld0 >= 3.80 and float(x["pld_A"]) < 3.80 and vp > 0:
                    choked_bulk_occ.append((vp - vx) / vp)

    # Dilute low-loading vs held-out high-loading partition on hMOF
    train_low: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    test_high: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for k, (par, funcs) in families.items():
        for x in funcs:
            if int(x["n_sub_total"]) / int(x["z_cat"]) <= 3.0:
                train_low.append((k, par, x))
            else:
                test_high.append((k, par, x))

    w_samp_low: dict[str, list[float]] = defaultdict(list)
    for _, par, x in train_low:
        subs = json.loads(x["subs_json"])
        if len(subs) == 1:
            fg, cnt = next(iter(subs.items()))
            dv = (float(par["v_free_A3"]) - float(x["v_free_A3"])) / cnt
            if dv > 0:
                w_samp_low[fg].append(dv)
    w_hat_global = {fg: float(np.median(w_samp_low[fg])) if w_samp_low[fg] else vdw[fg] for fg in vdw if fg != "-H"}

    # 2. 3-Solver Exact Parity Audit (DP vs BnB vs HiGHS MILP across S_VCG,throat, S_VCG,phys, and CoRE-MOF)
    with stage_timeout(60, label="three_solver_parity_audit"):
        max_dp_bnb_diff = 0.0
        max_dp_milp_diff = 0.0
        n_3solver_instances = 0
        n_pivot_ir_checks = 0
        n_pivot_ir_violations = 0
        min_clarke_tax = float("inf")

        v_co2_s: dict[str, list[float]] = defaultdict(list)
        for _, par, x in train_low:
            if par["co2_0p01_mol_kg"] and x["co2_0p01_mol_kg"]:
                subs = json.loads(x["subs_json"])
                if len(subs) == 1:
                    fg, cnt = next(iter(subs.items()))
                    v_co2_s[fg].append(
                        (math.log(max(1e-6, float(x["co2_0p01_mol_kg"]))) - math.log(max(1e-6, float(par["co2_0p01_mol_kg"]))))
                        / cnt
                    )
        v_co2_hat = {fg: float(np.median(v_co2_s[fg])) if v_co2_s[fg] else 0.0 for fg in w_hat_global}

        for mode in ("bulk", "throat"):
            for gas, d_kin in KINETIC_DIAMETER_A.items():
                for _, (par, _) in families.items():
                    if float(par["pld_A"]) < d_kin:
                        continue
                    wm = compute_wmax(par, d_kin, mode)
                    wm_i = int(round(SCALE_INT * wm))
                    cv, cw = build_complementary_pool(v_co2_hat, w_hat_global, int(par["z_cat"]), int(par["n_ch_sites_cell"]))
                    if len(cv) == 0:
                        continue
                    opt_dp, chosen_idx = solve_knapsack_dp(cv, cw, wm_i)
                    opt_bnb = solve_knapsack_bnb(cv, cw, wm_i)
                    opt_milp = solve_knapsack_milp(cv, cw, wm_i)
                    n_3solver_instances += 1
                    max_dp_bnb_diff = max(max_dp_bnb_diff, abs(opt_dp - opt_bnb))
                    max_dp_milp_diff = max(max_dp_milp_diff, abs(opt_dp - opt_milp))

                    chosen_set = set(chosen_idx)
                    for j in range(len(cv)):
                        mask_l = np.ones(len(cv), dtype=bool)
                        mask_l[j] = False
                        cv_l, cw_l = cv[mask_l], cw[mask_l]
                        w_loo_f, _ = solve_knapsack_dp(cv_l, cw_l, wm_i)
                        if int(cw[j]) <= wm_i:
                            rem_c = wm_i - int(cw[j])
                            w_loo_r, _ = solve_knapsack_dp(cv_l, cw_l, rem_c)
                            if mode == "throat" and j < 2:
                                m_f = solve_knapsack_milp(cv_l, cw_l, wm_i)
                                b_f = solve_knapsack_bnb(cv_l, cw_l, wm_i)
                                m_r = solve_knapsack_milp(cv_l, cw_l, rem_c)
                                b_r = solve_knapsack_bnb(cv_l, cw_l, rem_c)
                                n_3solver_instances += 2
                                max_dp_milp_diff = max(max_dp_milp_diff, abs(w_loo_f - m_f), abs(w_loo_r - m_r))
                                max_dp_bnb_diff = max(max_dp_bnb_diff, abs(w_loo_f - b_f), abs(w_loo_r - b_r))
                            tax_j = w_loo_f - w_loo_r
                            min_clarke_tax = min(min_clarke_tax, tax_j)
                            surplus_j = float(cv[j]) - tax_j
                            n_pivot_ir_checks += 1
                            if (j in chosen_set and surplus_j < -1e-11) or (j not in chosen_set and surplus_j > 1e-11):
                                n_pivot_ir_violations += 1

                # Also verify 3-solver parity on S_VCG,phys scaffold bid pools for CO2_PSA!
                if mode == "throat" and gas == "CO2":
                    for _, (par, _) in families.items():
                        if float(par["pld_A"]) < d_kin or not par["co2_0p01_mol_kg"]:
                            continue
                        _, _, cv_p, cw_p, wm_i_p = score_vcg_phys_scaffold(
                            par, {}, v_co2_hat, w_hat_global, "CO2", d_kin, 0.01, 0.10, 2.50,
                            float(par["co2_0p01_mol_kg"]), int(par["z_cat"]), int(par["n_ch_sites_cell"])
                        )
                        if len(cv_p) > 0:
                            dp_p, _ = solve_knapsack_dp(cv_p, cw_p, wm_i_p)
                            bnb_p = solve_knapsack_bnb(cv_p, cw_p, wm_i_p)
                            milp_p = solve_knapsack_milp(cv_p, cw_p, wm_i_p)
                            n_3solver_instances += 1
                            max_dp_bnb_diff = max(max_dp_bnb_diff, abs(dp_p - bnb_p))
                            max_dp_milp_diff = max(max_dp_milp_diff, abs(dp_p - milp_p))

    # 3. Multi-Regime hMOF Evaluation (Dilute-to-High Extrapolation + LOSO Cross-Scaffold + Intra-Scaffold)
    with stage_timeout(60, label="hmof_multiregime_benchmarks"):
        extrapolation_benchmarks: dict[str, Any] = {}
        loso_benchmarks: dict[str, Any] = {}
        guard_counts = {
            "total_langmuir_evals": 0,
            "th0_at_0p92_cap": 0,
            "gamma_grav_at_0p10_floor": 0,
            "av_frac_at_0p02_floor": 0,
            "vm_at_8p0_cap": 0,
        }

        for tname, gas, kh_col, plow_col, phigh_col, p_ref, p_lo, p_hi in GAS_BENCHMARKS:
            d_kin = KINETIC_DIAMETER_A[gas]

            # --- (A) Zero-Shot Dilute-to-High-Loading Extrapolation ---
            v_s_tr: dict[str, list[float]] = defaultdict(list)
            for _, par, x in train_low:
                if par[kh_col] and x[kh_col]:
                    subs = json.loads(x["subs_json"])
                    if len(subs) == 1:
                        fg, cnt = next(iter(subs.items()))
                        v_s_tr[fg].append(
                            (math.log(max(1e-6, float(x[kh_col]))) - math.log(max(1e-6, float(par[kh_col])))) / cnt
                        )
            v_hat_tr = {fg: float(np.median(v_s_tr[fg])) if v_s_tr[fg] else 0.0 for fg in w_hat_global}

            # Calibrate 1-parameter LinRaw, LinNorm(vdW), and matched-footprint LinNorm(w_m) strictly on dilute train_low
            tr_va, tr_vw, tr_vwn, tr_wn, tr_y = [], [], [], [], []
            for _, par, x in train_low:
                if float(par["pld_A"]) < d_kin or not x[plow_col] or not x[phigh_col] or not par[plow_col] or not par[phigh_col]:
                    continue
                subs = json.loads(x["subs_json"])
                va = sum(c * v_hat_tr[f] for f, c in subs.items())
                vw = sum(c * vdw[f] for f, c in subs.items())
                wm_sub = sum(c * w_hat_global[f] for f, c in subs.items())
                wm_t = max(1.0, compute_wmax(par, d_kin, "throat"))
                wc0 = float(par[phigh_col]) - float(par[plow_col])
                wc_eq = float(x[phigh_col]) - float(x[plow_col])
                wc_acc = wc_eq if float(x["pld_A"]) >= d_kin else 0.0
                tr_va.append(va)
                tr_vw.append(vw)
                tr_vwn.append(vw / wm_t)
                tr_wn.append(wm_sub / wm_t)
                tr_y.append(wc_acc - wc0)

            va_arr = np.array(tr_va, dtype=np.float64)
            vw_arr = np.array(tr_vw, dtype=np.float64)
            vwn_arr = np.array(tr_vwn, dtype=np.float64)
            wn_arr = np.array(tr_wn, dtype=np.float64)
            ytr_arr = np.array(tr_y, dtype=np.float64)

            lam_dil_raw = float(max(np.linspace(0.0, 0.20, 201), key=lambda l: spearmanr(va_arr - l * vw_arr, ytr_arr).statistic))
            lam_dil_norm = float(max(np.linspace(0.0, 8.0, 161), key=lambda l: spearmanr(va_arr - l * vwn_arr, ytr_arr).statistic))
            lam_dil_norm_he = float(max(np.linspace(0.0, 8.0, 161), key=lambda l: spearmanr(va_arr - l * wn_arr, ytr_arr).statistic))

            scaf_cache: dict[tuple[str, str], tuple[float, float, np.ndarray, np.ndarray, int, float]] = {}
            phys_scaf_cache: dict[str, tuple[np.ndarray, np.ndarray, float, int, float, float]] = {}
            test_rows: list[dict[str, Any]] = []

            for k, par, x in test_high:
                pld0 = float(par["pld_A"])
                if pld0 < d_kin or not x[plow_col] or not x[phigh_col] or not par[plow_col] or not par[phigh_col] or not par[kh_col]:
                    continue
                subs = json.loads(x["subs_json"])
                v_m = sum(c * v_hat_tr[f] for f, c in subs.items())
                w_m = sum(c * w_hat_global[f] for f, c in subs.items())
                vw_m = sum(c * vdw[f] for f, c in subs.items())
                w_m_i = int(round(SCALE_INT * w_m))

                sc_modes: dict[str, tuple[float, float]] = {}
                for mode in ("bulk", "throat"):
                    ck = (k, mode)
                    if ck not in scaf_cache:
                        wm = compute_wmax(par, d_kin, mode)
                        wm_i = int(round(SCALE_INT * wm))
                        cv, cw = build_complementary_pool(v_hat_tr, w_hat_global, int(par["z_cat"]), int(par["n_ch_sites_cell"]))
                        w_wo, _ = solve_knapsack_dp(cv, cw, wm_i)
                        md = max((float(cv[i]) / (int(cw[i]) / SCALE_INT) for i in range(len(cv))), default=1.0)
                        scaf_cache[ck] = (wm, w_wo, cv, cw, wm_i, md)
                    wm, w_wo, cv, cw, wm_i, md = scaf_cache[ck]
                    if w_m_i <= wm_i:
                        tax = w_wo - solve_knapsack_dp(cv, cw, wm_i - w_m_i)[0]
                    else:
                        tax = w_wo + md * (w_m - wm)
                    min_clarke_tax = min(min_clarke_tax, tax)
                    sc_modes[mode] = (v_m - tax, tax)

                # Zero-parameter S_VCG,phys
                if k not in phys_scaf_cache:
                    wm_p = scaf_cache[(k, "throat")][0]
                    wm_i_p = scaf_cache[(k, "throat")][4]
                    z_c = int(par["z_cat"])
                    _, _, wc0_l = langmuir_phys_delta_q(par, {}, v_hat_tr, w_hat_global, gas, p_ref, p_lo, p_hi, float(par[kh_col]))
                    vp_fg = {}
                    for fg in w_hat_global:
                        dq_fg, _, _ = langmuir_phys_delta_q(
                            par, {fg: float(z_c)}, v_hat_tr, w_hat_global, gas, p_ref, p_lo, p_hi, float(par[kh_col])
                        )
                        vp_fg[fg] = max(0.0, dq_fg / z_c)
                    cv_p, cw_p = build_complementary_pool(vp_fg, w_hat_global, z_c, int(par["n_ch_sites_cell"]))
                    w_wo_p, _ = solve_knapsack_dp(cv_p, cw_p, wm_i_p)
                    md_p = max((float(cv_p[i]) / (int(cw_p[i]) / SCALE_INT) for i in range(len(cv_p))), default=(wc0_l / max(1.0, wm_p)))
                    phys_scaf_cache[k] = (cv_p, cw_p, w_wo_p, wm_i_p, md_p, wc0_l)

                cv_p, cw_p, w_wo_p, wm_i_p, md_p, wc0_l = phys_scaf_cache[k]
                wm_throat = scaf_cache[(k, "throat")][0]
                dq_phys, _, _ = langmuir_phys_delta_q(par, subs, v_hat_tr, w_hat_global, gas, p_ref, p_lo, p_hi, float(par[kh_col]))
                # Audit numerical guard activations transparently
                guard_counts["total_langmuir_evals"] += 1
                m0_chk = float(par["rho_cryst_g_cm3"]) * AVOGADRO_A3_TO_CM3 * float(par["cell_volume_A3"])
                dm_chk = sum(c * DELTA_MASS_AMU[f] for f, c in subs.items())
                av_frac_raw = 1.0 - w_m / max(1.0, float(par["v_free_A3"]))
                if av_frac_raw <= 0.02:
                    guard_counts["av_frac_at_0p02_floor"] += 1
                gam_raw = (m0_chk / max(1.0, m0_chk + dm_chk)) * max(0.02, av_frac_raw)
                if gam_raw <= 0.10:
                    guard_counts["gamma_grav_at_0p10_floor"] += 1
                qmax_chk = max(0.5, RHO_MOLAR_LIQ[gas] * float(par["av_cm3_g"]))
                if float(par[kh_col]) / qmax_chk >= 0.92:
                    guard_counts["th0_at_0p92_cap"] += 1
                if v_m >= 8.0:
                    guard_counts["vm_at_8p0_cap"] += 1

                lang_sieve_val = dq_phys if w_m_i <= wm_i_p else -(wc0_l + (wc0_l / max(1.0, wm_throat)) * (w_m - wm_throat))
                if w_m_i <= wm_i_p:
                    tax_p = w_wo_p - solve_knapsack_dp(cv_p, cw_p, wm_i_p - w_m_i)[0]
                    sv_phys = dq_phys - tax_p
                else:
                    tax_p = wc0_l + w_wo_p + md_p * (w_m - wm_throat)
                    sv_phys = -tax_p
                min_clarke_tax = min(min_clarke_tax, tax_p)

                wc0 = float(par[phigh_col]) - float(par[plow_col])
                wc_eq = float(x[phigh_col]) - float(x[plow_col])
                choked = 1 if float(x["pld_A"]) < d_kin else 0
                wc_acc = 0.0 if choked else wc_eq
                test_rows.append(
                    {
                        "fam": k,
                        "tight": 1 if pld0 < d_kin + 3.0 else 0,
                        "choked": choked,
                        "dwc_acc": wc_acc - wc0,
                        "vcg_phys": sv_phys,
                        "lang_pure": dq_phys,
                        "lang_sieve": lang_sieve_val,
                        "vcg_throat": sc_modes["throat"][0],
                        "vcg_bulk": sc_modes["bulk"][0],
                        "aff": v_m,
                        "lin_raw": v_m - lam_dil_raw * vw_m,
                        "lin_norm": v_m - lam_dil_norm * (vw_m / max(1.0, wm_throat)),
                        "lin_norm_he": v_m - lam_dil_norm_he * (w_m / max(1.0, wm_throat)),
                        "tax_throat": sc_modes["throat"][1],
                        "tax_bulk": sc_modes["bulk"][1],
                    }
                )

            y_te = np.array([r["dwc_acc"] for r in test_rows], dtype=np.float64)
            fams_te = [r["fam"] for r in test_rows]
            tight_te = np.array([r["tight"] for r in test_rows], dtype=int)
            tax_t_te = np.array([r["tax_throat"] for r in test_rows], dtype=np.float64)

            spearman_ext: dict[str, Any] = {}
            arr_map: dict[str, np.ndarray] = {}
            for mkey in ("vcg_phys", "lang_pure", "lang_sieve", "vcg_throat", "vcg_bulk", "aff", "lin_raw", "lin_norm", "lin_norm_he"):
                arr = np.array([r[mkey] for r in test_rows], dtype=np.float64)
                arr_map[mkey] = arr
                rho_m, ci_m = cluster_bootstrap_spearman(arr, y_te, fams_te)
                spearman_ext[mkey] = rho_m
                spearman_ext[f"{mkey}_ci95"] = ci_m

            paired_deltas = {
                "vcg_phys_vs_lang_pure": paired_cluster_bootstrap_spearman_delta(arr_map["vcg_phys"], arr_map["lang_pure"], y_te, fams_te),
                "vcg_phys_vs_lang_sieve": paired_cluster_bootstrap_spearman_delta(arr_map["vcg_phys"], arr_map["lang_sieve"], y_te, fams_te),
                "vcg_phys_vs_lin_norm_he": paired_cluster_bootstrap_spearman_delta(arr_map["vcg_phys"], arr_map["lin_norm_he"], y_te, fams_te),
                "vcg_throat_vs_vcg_bulk": paired_cluster_bootstrap_spearman_delta(arr_map["vcg_throat"], arr_map["vcg_bulk"], y_te, fams_te),
            }

            extrapolation_benchmarks[tname] = {
                "n_train_dilute": len(tr_va),
                "n_test_high_loading": len(test_rows),
                "n_test_choked": int(sum(r["choked"] for r in test_rows)),
                "lambda_dilute_raw": round(lam_dil_raw, 5),
                "lambda_dilute_throat_norm": round(lam_dil_norm, 5),
                "lambda_dilute_throat_norm_he": round(lam_dil_norm_he, 5),
                "slack_zero_tax_pct_throat_all": round(100.0 * float(np.mean(tax_t_te < 1e-12)), 2),
                "slack_zero_tax_pct_throat_wide": round(100.0 * float(np.mean(tax_t_te[tight_te == 0] < 1e-12)), 2),
                "slack_zero_tax_pct_throat_nearwall": round(100.0 * float(np.mean(tax_t_te[tight_te == 1] < 1e-12)), 2),
                "spearman_dwc_acc": spearman_ext,
                "paired_cluster_bootstrap_deltas": paired_deltas,
            }

            # --- (B) Leave-One-Scaffold-Out (LOSO) Cross-Validation ---
            valid_fams = sorted(
                k
                for k, (par, _) in loso_families.items()
                if float(par["pld_A"]) >= d_kin and par[plow_col] and par[phigh_col] and par[kh_col]
            )
            pooled_loso: list[dict[str, Any]] = []
            intra_all: dict[str, list[float]] = defaultdict(list)
            intra_nw: dict[str, list[float]] = defaultdict(list)
            reg_nw: dict[str, list[float]] = defaultdict(list)
            choke_fp: Counter[str] = Counter()

            for held_k in valid_fams:
                w_s, v_s = defaultdict(list), defaultdict(list)
                for tr_k in valid_fams:
                    if tr_k == held_k:
                        continue
                    par_t, funcs_t = loso_families[tr_k]
                    kh0_t = max(1e-6, float(par_t[kh_col]))
                    vp_t = float(par_t["v_free_A3"])
                    for x in funcs_t:
                        if int(x["n_sub_total"]) / int(x["z_cat"]) <= 3.0 and x[kh_col]:
                            subs = json.loads(x["subs_json"])
                            if len(subs) == 1:
                                fg, cnt = next(iter(subs.items()))
                                dv = (vp_t - float(x["v_free_A3"])) / cnt
                                if dv > 0:
                                    w_s[fg].append(dv)
                                v_s[fg].append((math.log(max(1e-6, float(x[kh_col]))) - math.log(kh0_t)) / cnt)
                w_h = {fg: float(np.median(w_s[fg])) if w_s[fg] else vdw[fg] for fg in vdw if fg != "-H"}
                v_h = {fg: float(np.median(v_s[fg])) if v_s[fg] else 0.0 for fg in w_h}

                tr_va_l, tr_vw_l, tr_vwn_l, tr_wn_l, tr_y_l = [], [], [], [], []
                for tr_k in valid_fams:
                    if tr_k == held_k:
                        continue
                    par_t, funcs_t = loso_families[tr_k]
                    wm_t = max(1.0, compute_wmax(par_t, d_kin, "throat"))
                    wc0_t = float(par_t[phigh_col]) - float(par_t[plow_col])
                    for x in funcs_t:
                        if not x[plow_col] or not x[phigh_col]:
                            continue
                        subs = json.loads(x["subs_json"])
                        va = sum(c * v_h[f] for f, c in subs.items())
                        vw = sum(c * vdw[f] for f, c in subs.items())
                        w_sub_l = sum(c * w_h[f] for f, c in subs.items())
                        wc_eq = float(x[phigh_col]) - float(x[plow_col])
                        wc_acc = wc_eq if float(x["pld_A"]) >= d_kin else 0.0
                        tr_va_l.append(va)
                        tr_vw_l.append(vw)
                        tr_vwn_l.append(vw / wm_t)
                        tr_wn_l.append(w_sub_l / wm_t)
                        tr_y_l.append(wc_acc - wc0_t)

                va_la = np.array(tr_va_l, dtype=np.float64)
                vw_la = np.array(tr_vw_l, dtype=np.float64)
                vwn_la = np.array(tr_vwn_l, dtype=np.float64)
                wn_la = np.array(tr_wn_l, dtype=np.float64)
                y_la = np.array(tr_y_l, dtype=np.float64)
                lam_loso_raw = float(max(np.linspace(0.0, 0.15, 151), key=lambda l: spearmanr(va_la - l * vw_la, y_la).statistic))
                lam_loso_norm = float(max(np.linspace(0.0, 8.0, 161), key=lambda l: spearmanr(va_la - l * vwn_la, y_la).statistic))
                lam_loso_norm_he = float(max(np.linspace(0.0, 8.0, 161), key=lambda l: spearmanr(va_la - l * wn_la, y_la).statistic))

                par, funcs = loso_families[held_k]
                pld0 = float(par["pld_A"])
                tight = 1 if pld0 < d_kin + 3.0 else 0
                wm_throat = compute_wmax(par, d_kin, "throat")
                wm_throat_i = int(round(SCALE_INT * wm_throat))
                wm_bulk = compute_wmax(par, d_kin, "bulk")
                wm_bulk_i = int(round(SCALE_INT * wm_bulk))
                z_c = int(par["z_cat"])
                n_s = int(par["n_ch_sites_cell"])
                cv, cw = build_complementary_pool(v_h, w_h, z_c, n_s)
                w_wo_t, _ = solve_knapsack_dp(cv, cw, wm_throat_i)
                w_wo_b, _ = solve_knapsack_dp(cv, cw, wm_bulk_i)
                md = max((float(cv[i]) / (int(cw[i]) / SCALE_INT) for i in range(len(cv))), default=1.0)

                _, _, wc0_l = langmuir_phys_delta_q(par, {}, v_h, w_h, gas, p_ref, p_lo, p_hi, float(par[kh_col]))
                vp_fg = {}
                for fg in w_h:
                    dq_fg, _, _ = langmuir_phys_delta_q(par, {fg: float(z_c)}, v_h, w_h, gas, p_ref, p_lo, p_hi, float(par[kh_col]))
                    vp_fg[fg] = max(0.0, dq_fg / z_c)
                cv_p, cw_p = build_complementary_pool(vp_fg, w_h, z_c, n_s)
                w_wo_p, _ = solve_knapsack_dp(cv_p, cw_p, wm_throat_i)
                md_p = max((float(cv_p[i]) / (int(cw_p[i]) / SCALE_INT) for i in range(len(cv_p))), default=(wc0_l / max(1.0, wm_throat)))

                wc0 = float(par[phigh_col]) - float(par[plow_col])
                fam_eval: list[dict[str, Any]] = []
                for x in funcs:
                    if not x[plow_col] or not x[phigh_col]:
                        continue
                    subs = json.loads(x["subs_json"])
                    v_m = sum(c * v_h[f] for f, c in subs.items())
                    w_m = sum(c * w_h[f] for f, c in subs.items())
                    vw_m = sum(c * vdw[f] for f, c in subs.items())
                    w_m_i = int(round(SCALE_INT * w_m))

                    tax_t = (w_wo_t - solve_knapsack_dp(cv, cw, wm_throat_i - w_m_i)[0]) if w_m_i <= wm_throat_i else (w_wo_t + md * (w_m - wm_throat))
                    tax_b = (w_wo_b - solve_knapsack_dp(cv, cw, wm_bulk_i - w_m_i)[0]) if w_m_i <= wm_bulk_i else (w_wo_b + md * (w_m - wm_bulk))
                    dq_phys, _, _ = langmuir_phys_delta_q(par, subs, v_h, w_h, gas, p_ref, p_lo, p_hi, float(par[kh_col]))
                    ls_loso = dq_phys if w_m_i <= wm_throat_i else -(wc0_l + (wc0_l / max(1.0, wm_throat)) * (w_m - wm_throat))
                    if w_m_i <= wm_throat_i:
                        sv_phys = dq_phys - (w_wo_p - solve_knapsack_dp(cv_p, cw_p, wm_throat_i - w_m_i)[0])
                    else:
                        sv_phys = -(wc0_l + w_wo_p + md_p * (w_m - wm_throat))

                    wc_eq = float(x[phigh_col]) - float(x[plow_col])
                    choked = 1 if float(x["pld_A"]) < d_kin else 0
                    wc_acc = 0.0 if choked else wc_eq
                    item = {
                        "tight": tight,
                        "choked": choked,
                        "dwc_acc": wc_acc - wc0,
                        "wc_acc": wc_acc,
                        "vcg_phys": sv_phys,
                        "lang_pure": dq_phys,
                        "lang_sieve": ls_loso,
                        "vcg_throat": v_m - tax_t,
                        "vcg_bulk": v_m - tax_b,
                        "aff": v_m,
                        "lin_raw": v_m - lam_loso_raw * vw_m,
                        "lin_norm": v_m - lam_loso_norm * (vw_m / max(1.0, wm_throat)),
                        "lin_norm_he": v_m - lam_loso_norm_he * (w_m / max(1.0, wm_throat)),
                    }
                    pooled_loso.append(item)
                    fam_eval.append(item)

                loso_mkeys = ("vcg_phys", "lang_pure", "lang_sieve", "vcg_throat", "vcg_bulk", "aff", "lin_raw", "lin_norm", "lin_norm_he")
                if len(fam_eval) >= 5 and np.std([it["dwc_acc"] for it in fam_eval]) > 1e-6:
                    yf = [it["dwc_acc"] for it in fam_eval]
                    best_wc = max(it["wc_acc"] for it in fam_eval)
                    for mkey in loso_mkeys:
                        scf = [it[mkey] for it in fam_eval]
                        if np.std(scf) > 1e-9:
                            rv = float(spearmanr(scf, yf).statistic)
                            intra_all[mkey].append(rv)
                            if tight:
                                intra_nw[mkey].append(rv)
                        pick = max(fam_eval, key=lambda it: it[mkey])
                        if tight:
                            reg_nw[mkey].append(best_wc - pick["wc_acc"])
                        if pick["choked"] == 1:
                            choke_fp[mkey] += 1

            y_p = np.array([it["dwc_acc"] for it in pooled_loso], dtype=np.float64)
            loso_mkeys = ("vcg_phys", "lang_pure", "lang_sieve", "vcg_throat", "vcg_bulk", "aff", "lin_raw", "lin_norm", "lin_norm_he")
            loso_benchmarks[tname] = {
                "n_families": len(valid_fams),
                "n_crystals": len(pooled_loso),
                "pooled_spearman_dwc_acc": {
                    mkey: round(float(spearmanr([it[mkey] for it in pooled_loso], y_p).statistic), 4)
                    for mkey in loso_mkeys
                },
                "mean_intra_family_spearman_all": {
                    mkey: round(float(np.mean(intra_all[mkey])), 4)
                    for mkey in loso_mkeys
                },
                "mean_intra_family_spearman_near_wall": {
                    mkey: round(float(np.mean(intra_nw[mkey])), 4)
                    for mkey in loso_mkeys
                },
                "mean_top1_regret_mol_kg_near_wall": {
                    mkey: round(float(np.mean(reg_nw[mkey])), 4)
                    for mkey in loso_mkeys
                },
                "top1_choked_pore_false_positives": dict(choke_fp),
            }

    # 4. Out-of-Database Experimental CoRE-MOF 2019 (ARC-MOF DB12 DFT-REPEAT) Cohort Summary & Zero-Refit Score
    with stage_timeout(60, label="coremof_experimental_summary"):
        cm_by_fam: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
        tmp_cm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in coremof_rows:
            tmp_cm[r["family_id"]].append(r)
        for fid, flst in sorted(tmp_cm.items()):
            pars = [x for x in flst if int(x["n_sub_total"]) == 0]
            funcs = [x for x in flst if int(x["n_sub_total"]) > 0]
            if pars and funcs:
                cm_by_fam[fid] = (pars[0], funcs)

        # Evaluate zero-parameter transfer on experimental CoRE-MOF 2019 across all 3 DFT-REPEAT CO2 swing conditions!
        # Transfer dilute v_hat and w_hat from hMOF dilute single-substituent set (ZERO refitting on CoRE-MOF!)
        v_s_co2_dil: dict[str, list[float]] = defaultdict(list)
        for _, par, x in train_low:
            if par["co2_0p01_mol_kg"] and x["co2_0p01_mol_kg"]:
                subs = json.loads(x["subs_json"])
                if len(subs) == 1:
                    fg, cnt = next(iter(subs.items()))
                    v_s_co2_dil[fg].append(
                        (math.log(max(1e-6, float(x["co2_0p01_mol_kg"]))) - math.log(max(1e-6, float(par["co2_0p01_mol_kg"])))) / cnt
                    )
        v_co2_zero_refit = {fg: float(np.median(v_s_co2_dil[fg])) if v_s_co2_dil[fg] else 0.0 for fg in vdw if fg != "-H"}
        w_co2_zero_refit = {fg: float(np.median(w_samp_low[fg])) if w_samp_low[fg] else vdw[fg] for fg in vdw if fg != "-H"}
        lam_dil_co2_raw = extrapolation_benchmarks["CO2_PSA_2p5_0p1"]["lambda_dilute_raw"]
        lam_dil_co2_norm = extrapolation_benchmarks["CO2_PSA_2p5_0p1"]["lambda_dilute_throat_norm"]
        lam_dil_co2_norm_he = extrapolation_benchmarks["CO2_PSA_2p5_0p1"]["lambda_dilute_throat_norm_he"]

        cm_tracks = (
            ("CoREMOF_CO2_VSA_0p015_0p15", "co2_0p015_mol_kg", "co2_0p15_mol_kg", 0.015, 0.015, 0.15),
            ("CoREMOF_CO2_NG_0p10_1p00", "co2_ng_0p10_mol_kg", "co2_ng_1p00_mol_kg", 0.015, 0.10, 1.00),
            ("CoREMOF_CO2_Landfill_0p26_3p20", "co2_lf_0p26_mol_kg", "co2_lf_3p20_mol_kg", 0.015, 0.26, 3.20),
        )
        coremof_transfer: dict[str, Any] = {}
        d_kin_co2 = KINETIC_DIAMETER_A["CO2"]

        for cm_name, lo_c, hi_c, p_ref_c, p_lo_c, p_hi_c in cm_tracks:
            eval_cm: list[dict[str, Any]] = []
            for fid, (par, funcs) in cm_by_fam.items():
                if float(par["pld_A"]) < d_kin_co2 or not par[lo_c] or not par[hi_c] or not par["co2_0p015_mol_kg"]:
                    continue
                # Normalize extensive crystal quantities to reduced formula unit z_red = 1 so P1 vs conventional Z match!
                z_par = max(1, int(par["z_red"]))
                v0_red = float(par["v_free_A3"]) / z_par
                m0_red = float(par["cell_mass_amu"]) / z_par
                n_sites_red = max(1, int(round(int(par["n_ch_sites_cell"]) / z_par)))
                pld0 = float(par["pld_A"])
                lcd0 = max(pld0, float(par["lcd_A"]))
                wm_red = v0_red * ((pld0 / lcd0) ** 3) * max(0.0, 1.0 - (d_kin_co2 / pld0) ** 2)
                wm_red_i = int(round(SCALE_INT * wm_red))
                wm_bulk_red = v0_red * max(0.0, 1.0 - (d_kin_co2 / pld0) ** 2)
                wm_bulk_red_i = int(round(SCALE_INT * wm_bulk_red))

                cv_cm, cw_cm = build_complementary_pool(v_co2_zero_refit, w_co2_zero_refit, 1, n_sites_red)
                w_wo_cm, _ = solve_knapsack_dp(cv_cm, cw_cm, wm_red_i)
                w_wo_b_cm, _ = solve_knapsack_dp(cv_cm, cw_cm, wm_bulk_red_i)
                if len(cv_cm) > 0:
                    bnb_cm = solve_knapsack_bnb(cv_cm, cw_cm, wm_red_i)
                    milp_cm = solve_knapsack_milp(cv_cm, cw_cm, wm_red_i)
                    n_3solver_instances += 1
                    max_dp_bnb_diff = max(max_dp_bnb_diff, abs(w_wo_cm - bnb_cm))
                    max_dp_milp_diff = max(max_dp_milp_diff, abs(w_wo_cm - milp_cm))

                md_cm = max((float(cv_cm[i]) / (int(cw_cm[i]) / SCALE_INT) for i in range(len(cv_cm))), default=1.0)
                wc0_cm = float(par[hi_c]) - float(par[lo_c])

                for x in funcs:
                    if not x[lo_c] or not x[hi_c]:
                        continue
                    r_subs = json.loads(x["reduced_subs_json"])
                    v_m = sum(cnt * v_co2_zero_refit.get(fg, 0.0) for fg, cnt in r_subs.items())
                    w_m = sum(cnt * w_co2_zero_refit.get(fg, vdw.get(fg, 15.0)) for fg, cnt in r_subs.items())
                    vw_m = sum(cnt * vdw.get(fg, 15.0) for fg, cnt in r_subs.items())
                    w_m_i = int(round(SCALE_INT * w_m))

                    tax_t = (w_wo_cm - solve_knapsack_dp(cv_cm, cw_cm, wm_red_i - w_m_i)[0]) if w_m_i <= wm_red_i else (w_wo_cm + md_cm * (w_m - wm_red))
                    tax_b = (w_wo_b_cm - solve_knapsack_dp(cv_cm, cw_cm, wm_bulk_red_i - w_m_i)[0]) if w_m_i <= wm_bulk_red_i else (w_wo_b_cm + md_cm * (w_m - wm_bulk_red))

                    dq_cm, _, wc0_l_cm = langmuir_phys_delta_q(
                        par, r_subs, v_co2_zero_refit, w_co2_zero_refit, "CO2",
                        p_ref_c, p_lo_c, p_hi_c, float(par["co2_0p015_mol_kg"]),
                        v0_override=v0_red, m0_override=m0_red
                    )
                    ls_cm = dq_cm if w_m_i <= wm_red_i else -(wc0_l_cm + (wc0_l_cm / max(1.0, wm_red)) * (w_m - wm_red))
                    sv_phys, _, _, _, _ = score_vcg_phys_scaffold(
                        par, r_subs, v_co2_zero_refit, w_co2_zero_refit, "CO2", d_kin_co2,
                        p_ref_c, p_lo_c, p_hi_c, float(par["co2_0p015_mol_kg"]),
                        1, n_sites_red, v0_override=v0_red, m0_override=m0_red, wm_override=wm_red
                    )

                    wc_eq = float(x[hi_c]) - float(x[lo_c])
                    choked = 1 if float(x["pld_A"]) < d_kin_co2 else 0
                    wc_acc = 0.0 if choked else wc_eq
                    eval_cm.append(
                        {
                            "fam": fid,
                            "choked": choked,
                            "dwc_acc": wc_acc - wc0_cm,
                            "vcg_phys": sv_phys,
                            "lang_pure": dq_cm,
                            "lang_sieve": ls_cm,
                            "vcg_throat": v_m - tax_t,
                            "vcg_bulk": v_m - tax_b,
                            "aff": v_m,
                            "lin_raw_dil": v_m - lam_dil_co2_raw * vw_m,
                            "lin_norm_dil": v_m - lam_dil_co2_norm * (vw_m / max(1.0, wm_red)),
                            "lin_norm_he_dil": v_m - lam_dil_co2_norm_he * (w_m / max(1.0, wm_red)),
                        }
                    )

            y_cm = np.array([r["dwc_acc"] for r in eval_cm], dtype=np.float64)
            fams_cm = [r["fam"] for r in eval_cm]
            sp_cm: dict[str, Any] = {}
            for mk in ("vcg_phys", "lang_pure", "lang_sieve", "vcg_throat", "vcg_bulk", "aff", "lin_raw_dil", "lin_norm_dil", "lin_norm_he_dil"):
                arr_cm = np.array([r[mk] for r in eval_cm], dtype=np.float64)
                rho_c, ci_c = cluster_bootstrap_spearman(arr_cm, y_cm, fams_cm, n_boot=800)
                sp_cm[mk] = rho_c
                sp_cm[f"{mk}_ci95"] = ci_c

            coremof_transfer[cm_name] = {
                "n_families": len({r["fam"] for r in eval_cm}),
                "n_functionalized_crystals": len(eval_cm),
                "n_choked": int(sum(r["choked"] for r in eval_cm)),
                "spearman_dwc_acc": sp_cm,
            }

    # 5. Intensive Z^0 Site-Fraction Valuation Sensitivity & Full 1,096-Crystal Supercell k=8 Audit
    with stage_timeout(60, label="intensive_z0_site_fraction_sensitivity"):
        intensive_hmof: dict[str, Any] = {}
        z0_vm_cap8_count = 0
        z0_total_evals = 0
        ksup_audit = 8
        unknown_k_vint_max_diff = 0.0
        unknown_k_uthroat_max_diff = 0.0
        unknown_k_langmuir_max_diff = 0.0
        zred_reduced_dp_max_diff = 0.0
        unred_dp_diffs: list[float] = []
        unred_dp_scores_k8: list[float] = []
        n_sup_audited = 0
        n_sup_active_tax = 0

        for tname, gas, kh_col, plow_col, phigh_col, p_ref, p_lo, p_hi in GAS_BENCHMARKS:
            d_kin = KINETIC_DIAMETER_A[gas]
            beta_s_tr: dict[str, list[float]] = defaultdict(list)
            for _, par, x in train_low:
                if par[kh_col] and x[kh_col]:
                    subs = json.loads(x["subs_json"])
                    if len(subs) == 1:
                        fg, cnt = next(iter(subs.items()))
                        ns_p = max(1, int(par["n_ch_sites_cell"]))
                        theta_r = cnt / ns_p
                        beta_s_tr[fg].append(
                            (math.log(max(1e-6, float(x[kh_col]))) - math.log(max(1e-6, float(par[kh_col])))) / theta_r
                        )
            beta_hat_tr = {fg: float(np.median(beta_s_tr[fg])) if beta_s_tr[fg] else 0.0 for fg in w_hat_global}

            z0_scaf_t: dict[str, tuple[float, float, np.ndarray, np.ndarray, int, float, dict[str, float]]] = {}
            z0_scaf_p: dict[str, tuple[np.ndarray, np.ndarray, float, int, float, float]] = {}
            unred_k8_scaf_t: dict[str, tuple[float, float, np.ndarray, np.ndarray, int, float, dict[str, float], dict[str, Any]]] = {}
            z0_rows: list[dict[str, Any]] = []

            for k, par, x in test_high:
                pld0 = float(par["pld_A"])
                if pld0 < d_kin or not x[plow_col] or not x[phigh_col] or not par[plow_col] or not par[phigh_col] or not par[kh_col]:
                    continue
                subs = json.loads(x["subs_json"])
                ns_p = max(1, int(par["n_ch_sites_cell"]))
                zc_p = max(1, int(par["z_cat"]))
                w_m = sum(c * w_hat_global[f] for f, c in subs.items())
                w_m_i = int(round(SCALE_INT * w_m))

                if k not in z0_scaf_t:
                    v_scaled = {fg: beta_hat_tr[fg] / ns_p for fg in w_hat_global}
                    wm = compute_wmax(par, d_kin, "throat")
                    wm_i = int(round(SCALE_INT * wm))
                    cv, cw = build_complementary_pool(v_scaled, w_hat_global, zc_p, ns_p)
                    w_wo, _ = solve_knapsack_dp(cv, cw, wm_i)
                    md = max((float(cv[i]) / (int(cw[i]) / SCALE_INT) for i in range(len(cv))), default=1.0)
                    z0_scaf_t[k] = (wm, w_wo, cv, cw, wm_i, md, v_scaled)

                    _, _, wc0_l = langmuir_phys_delta_q(par, {}, v_scaled, w_hat_global, gas, p_ref, p_lo, p_hi, float(par[kh_col]))
                    vp_fg = {}
                    for fg in w_hat_global:
                        dq_fg, _, _ = langmuir_phys_delta_q(
                            par, {fg: float(zc_p)}, v_scaled, w_hat_global, gas, p_ref, p_lo, p_hi, float(par[kh_col])
                        )
                        vp_fg[fg] = max(0.0, dq_fg / zc_p)
                    cv_p, cw_p = build_complementary_pool(vp_fg, w_hat_global, zc_p, ns_p)
                    w_wo_p, _ = solve_knapsack_dp(cv_p, cw_p, wm_i)
                    md_p = max((float(cv_p[i]) / (int(cw_p[i]) / SCALE_INT) for i in range(len(cv_p))), default=(wc0_l / max(1.0, wm)))
                    z0_scaf_p[k] = (cv_p, cw_p, w_wo_p, wm_i, md_p, wc0_l)

                    if tname == "CO2_PSA_2p5_0p1":
                        par_sup = dict(par)
                        par_sup["v_free_A3"] = str(ksup_audit * float(par["v_free_A3"]))
                        par_sup["cell_volume_A3"] = str(ksup_audit * float(par["cell_volume_A3"]))
                        v_sc_u = {fg: beta_hat_tr[fg] / (ksup_audit * ns_p) for fg in w_hat_global}
                        wm_u = compute_wmax(par_sup, d_kin, "throat")
                        wm_u_i = int(round(SCALE_INT * wm_u))
                        # Unknown-k unreduced pool: uses zc_p (NOT ksup * zc_p) across ksup * ns_p sites
                        cv_u, cw_u = build_complementary_pool(v_sc_u, w_hat_global, zc_p, ksup_audit * ns_p)
                        w_wo_u, _ = solve_knapsack_dp(cv_u, cw_u, wm_u_i)
                        md_u = max((float(cv_u[i]) / (int(cw_u[i]) / SCALE_INT) for i in range(len(cv_u))), default=1.0)
                        unred_k8_scaf_t[k] = (wm_u, w_wo_u, cv_u, cw_u, wm_u_i, md_u, v_sc_u, par_sup)

                wm, w_wo, cv, cw, wm_i, md, v_scaled = z0_scaf_t[k]
                cv_p, cw_p, w_wo_p, wm_ip, md_p, wc0_l = z0_scaf_p[k]
                v_int = sum(c * v_scaled[f] for f, c in subs.items())
                z0_total_evals += 1
                if v_int >= 8.0:
                    z0_vm_cap8_count += 1

                tax_t = (w_wo - solve_knapsack_dp(cv, cw, wm_i - w_m_i)[0]) if w_m_i <= wm_i else (w_wo + md * (w_m - wm))
                dq_p, _, _ = langmuir_phys_delta_q(par, subs, v_scaled, w_hat_global, gas, p_ref, p_lo, p_hi, float(par[kh_col]))
                if w_m_i <= wm_ip:
                    sv_p = dq_p - (w_wo_p - solve_knapsack_dp(cv_p, cw_p, wm_ip - w_m_i)[0])
                else:
                    sv_p = -(wc0_l + w_wo_p + md_p * (w_m - wm))

                # Full 1,096-crystal 2x2x2 (k=8) supercell audit across ALL CO2 PSA test crystals (including all 421 active-tax crystals!)
                if tname == "CO2_PSA_2p5_0p1":
                    n_sup_audited += 1
                    if tax_t > 1e-12:
                        n_sup_active_tax += 1
                    wm_u, w_wo_u, cv_u, cw_u, wm_u_i, md_u, v_sc_u, par_sup = unred_k8_scaf_t[k]
                    subs_sup = {f: ksup_audit * c for f, c in subs.items()}
                    v_int_u = sum(c * v_sc_u[f] for f, c in subs_sup.items())
                    w_m_u = sum(c * w_hat_global[f] for f, c in subs_sup.items())
                    dq_p_u, _, _ = langmuir_phys_delta_q(par_sup, subs_sup, v_sc_u, w_hat_global, gas, p_ref, p_lo, p_hi, float(par[kh_col]))
                    unknown_k_vint_max_diff = max(unknown_k_vint_max_diff, abs(v_int - v_int_u))
                    unknown_k_uthroat_max_diff = max(unknown_k_uthroat_max_diff, abs(w_m / wm - w_m_u / wm_u))
                    unknown_k_langmuir_max_diff = max(unknown_k_langmuir_max_diff, abs(dq_p - dq_p_u))

                    # (A) Stoichiometrically Z_red-reduced 0-1 DP (dividing crystal unit-cell stoichiometry by Z_red = ksup_audit)
                    v_free_red = float(par_sup["v_free_A3"]) / ksup_audit
                    m0_red_s = (float(par_sup["rho_cryst_g_cm3"]) * AVOGADRO_A3_TO_CM3 * float(par_sup["cell_volume_A3"])) / ksup_audit
                    ns_red_s = (ksup_audit * ns_p) // ksup_audit
                    subs_red_s = {f: c / ksup_audit for f, c in subs_sup.items()}
                    wm_red_s = v_free_red * ((pld0 / max(pld0, float(par["lcd_A"]))) ** 3) * max(0.0, 1.0 - (d_kin / pld0) ** 2)
                    v_sc_red = {fg: beta_hat_tr[fg] / ns_red_s for fg in w_hat_global}
                    sv_p_zred, _, _, _, _ = score_vcg_phys_scaffold(
                        par_sup, subs_red_s, v_sc_red, w_hat_global, gas, d_kin, p_ref, p_lo, p_hi,
                        float(par[kh_col]), zc_p, ns_red_s, v0_override=v_free_red, m0_override=m0_red_s, wm_override=wm_red_s
                    )
                    zred_reduced_dp_max_diff = max(zred_reduced_dp_max_diff, abs(sv_p - sv_p_zred))

                    # (B) Unreduced unknown-k 0-1 DP (feeding 8x cell directly without Z_red reduction)
                    w_mu_i = int(round(SCALE_INT * w_m_u))
                    tax_tu = (w_wo_u - solve_knapsack_dp(cv_u, cw_u, wm_u_i - w_mu_i)[0]) if w_mu_i <= wm_u_i else (w_wo_u + md_u * (w_m_u - wm_u))
                    sv_t_u = v_int_u - tax_tu
                    unred_dp_diffs.append(abs((v_int - tax_t) - sv_t_u))
                    unred_dp_scores_k8.append(sv_t_u)

                wc0 = float(par[phigh_col]) - float(par[plow_col])
                wc_acc = 0.0 if float(x["pld_A"]) < d_kin else (float(x[phigh_col]) - float(x[plow_col]))
                z0_rows.append(
                    {
                        "dwc_acc": wc_acc - wc0,
                        "vcg_phys_z0": sv_p,
                        "lang_pure_z0": dq_p,
                        "vcg_throat_z0": v_int - tax_t,
                        "aff_z0": v_int,
                    }
                )

            yz = np.array([r["dwc_acc"] for r in z0_rows], dtype=np.float64)
            intensive_hmof[tname] = {
                mk: round(float(spearmanr([r[mk] for r in z0_rows], yz).statistic), 4)
                for mk in ("vcg_phys_z0", "lang_pure_z0", "vcg_throat_z0", "aff_z0")
            }
            if tname == "CO2_PSA_2p5_0p1":
                rho_unred_k8 = round(float(spearmanr(unred_dp_scores_k8, yz).statistic), 4)

        # Intensive Z^0 zero-refit transfer onto CoRE-MOF 2019
        beta_co2_s: dict[str, list[float]] = defaultdict(list)
        for _, par, x in train_low:
            if par["co2_0p01_mol_kg"] and x["co2_0p01_mol_kg"]:
                subs = json.loads(x["subs_json"])
                if len(subs) == 1:
                    fg, cnt = next(iter(subs.items()))
                    ns_p = max(1, int(par["n_ch_sites_cell"]))
                    beta_co2_s[fg].append(
                        (math.log(max(1e-6, float(x["co2_0p01_mol_kg"]))) - math.log(max(1e-6, float(par["co2_0p01_mol_kg"]))))
                        / (cnt / ns_p)
                    )
        beta_co2_zero = {fg: float(np.median(beta_co2_s[fg])) if beta_co2_s[fg] else 0.0 for fg in w_co2_zero_refit}

        intensive_coremof: dict[str, Any] = {}
        for cm_name, lo_c, hi_c, p_ref_c, p_lo_c, p_hi_c in cm_tracks:
            z0_cm_rows: list[dict[str, Any]] = []
            for fid, (par, funcs) in cm_by_fam.items():
                if float(par["pld_A"]) < d_kin_co2 or not par[lo_c] or not par[hi_c] or not par["co2_0p015_mol_kg"]:
                    continue
                z_par = max(1, int(par["z_red"]))
                v0_red = float(par["v_free_A3"]) / z_par
                m0_red = float(par["cell_mass_amu"]) / z_par
                n_sites_red = max(1, int(round(int(par["n_ch_sites_cell"]) / z_par)))
                v_sc_cm = {fg: beta_co2_zero[fg] / n_sites_red for fg in w_co2_zero_refit}
                pld0 = float(par["pld_A"])
                lcd0 = max(pld0, float(par["lcd_A"]))
                wm_red = v0_red * ((pld0 / lcd0) ** 3) * max(0.0, 1.0 - (d_kin_co2 / pld0) ** 2)
                wm_red_i = int(round(SCALE_INT * wm_red))
                cv_cm, cw_cm = build_complementary_pool(v_sc_cm, w_co2_zero_refit, 1, n_sites_red)
                w_wo_cm, _ = solve_knapsack_dp(cv_cm, cw_cm, wm_red_i)
                md_cm = max((float(cv_cm[i]) / (int(cw_cm[i]) / SCALE_INT) for i in range(len(cv_cm))), default=1.0)
                wc0_cm = float(par[hi_c]) - float(par[lo_c])
                for x in funcs:
                    if not x[lo_c] or not x[hi_c]:
                        continue
                    r_subs = json.loads(x["reduced_subs_json"])
                    v_int_cm = sum(cnt * v_sc_cm.get(fg, 0.0) for fg, cnt in r_subs.items())
                    w_m = sum(cnt * w_co2_zero_refit.get(fg, vdw.get(fg, 15.0)) for fg, cnt in r_subs.items())
                    w_m_i = int(round(SCALE_INT * w_m))
                    tax_t = (w_wo_cm - solve_knapsack_dp(cv_cm, cw_cm, wm_red_i - w_m_i)[0]) if w_m_i <= wm_red_i else (w_wo_cm + md_cm * (w_m - wm_red))
                    dq_cm, _, _ = langmuir_phys_delta_q(
                        par, r_subs, v_sc_cm, w_co2_zero_refit, "CO2",
                        p_ref_c, p_lo_c, p_hi_c, float(par["co2_0p015_mol_kg"]),
                        v0_override=v0_red, m0_override=m0_red
                    )
                    sv_p_cm, _, _, _, _ = score_vcg_phys_scaffold(
                        par, r_subs, v_sc_cm, w_co2_zero_refit, "CO2", d_kin_co2,
                        p_ref_c, p_lo_c, p_hi_c, float(par["co2_0p015_mol_kg"]),
                        1, n_sites_red, v0_override=v0_red, m0_override=m0_red, wm_override=wm_red
                    )
                    wc_acc = 0.0 if float(x["pld_A"]) < d_kin_co2 else (float(x[hi_c]) - float(x[lo_c]))
                    z0_cm_rows.append(
                        {
                            "dwc_acc": wc_acc - wc0_cm,
                            "vcg_phys_z0": sv_p_cm,
                            "lang_pure_z0": dq_cm,
                            "vcg_throat_z0": v_int_cm - tax_t,
                            "aff_z0": v_int_cm,
                        }
                    )
            yz_cm = np.array([r["dwc_acc"] for r in z0_cm_rows], dtype=np.float64)
            intensive_coremof[cm_name] = {
                mk: round(float(spearmanr([r[mk] for r in z0_cm_rows], yz_cm).statistic), 4)
                for mk in ("vcg_phys_z0", "lang_pure_z0", "vcg_throat_z0", "aff_z0")
            }

        intensive_sensitivity = {
            "definition": "Supercell-invariant Z^0 site-fraction valuation v_int(x) = sum_R (n_R / N_sites) hat_beta_R with hat_beta_R calibrated on dilute single-substituent delta ln K_H / (n_R / N_sites).",
            "supercell_2x2x2_k8_audit": {
                "n_co2_psa_crystals_audited": n_sup_audited,
                "n_active_clarke_tax_crystals": n_sup_active_tax,
                "unknown_k_vint_max_diff": unknown_k_vint_max_diff,
                "unknown_k_uthroat_max_diff": unknown_k_uthroat_max_diff,
                "unknown_k_langmuir_phys_max_diff": unknown_k_langmuir_max_diff,
                "zred_reduced_dp_max_diff": zred_reduced_dp_max_diff,
                "unreduced_unknown_k_dp_max_diff": round(float(max(unred_dp_diffs)), 6),
                "unreduced_unknown_k_dp_median_diff": round(float(np.median(unred_dp_diffs)), 6),
                "co2_psa_spearman_vcg_throat_k1": intensive_hmof["CO2_PSA_2p5_0p1"]["vcg_throat_z0"],
                "co2_psa_spearman_vcg_throat_k8_unreduced": rho_unred_k8,
            },
            "vm_at_8p0_cap_activations": z0_vm_cap8_count,
            "total_high_loading_evals": z0_total_evals,
            "hmof_extrapolation_spearman": intensive_hmof,
            "hmof_four_track_mean": {
                mk: round(float(np.mean([intensive_hmof[tk][mk] for tk, *_ in GAS_BENCHMARKS])), 4)
                for mk in ("vcg_phys_z0", "lang_pure_z0", "vcg_throat_z0", "aff_z0")
            },
            "coremof2019_zero_refit_spearman": intensive_coremof,
            "coremof2019_three_track_mean": {
                mk: round(float(np.mean([intensive_coremof[ck][mk] for ck, *_ in cm_tracks])), 4)
                for mk in ("vcg_phys_z0", "lang_pure_z0", "vcg_throat_z0", "aff_z0")
            },
        }

    elapsed = round(time.time() - t0, 3)
    payload: dict[str, Any] = {
        "stream_id": "ws_09_throat_vcg_mof_prescreening",
        "stage": "02_solve",
        "status": "verified",
        "elapsed_seconds": elapsed,
        "python_env": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "rdkit_version": rdkit.__version__,
        },
        "datasets": {
            "hmof_mofxdb": {
                "cache_file": HMOF_CACHE_TSV.name,
                "cache_sha256": sha256_file(HMOF_CACHE_TSV),
                "cache_size_mb": round(HMOF_CACHE_TSV.stat().st_size / 1e6, 4),
                "total_rows": len(hmof_rows),
                "clean_isoreticular_families": len(families),
                "clean_functionalized_crystals": n_func_total,
            },
            "coremof2019_arcmof_experimental": {
                "cache_file": COREMOF_CACHE_TSV.name,
                "cache_sha256": sha256_file(COREMOF_CACHE_TSV),
                "cache_size_mb": round(COREMOF_CACHE_TSV.stat().st_size / 1e6, 4),
                "total_rows": len(coremof_rows),
                "rcsr_locked_families": len(cm_by_fam),
                "functionalized_experimental_crystals": sum(len(v[1]) for v in cm_by_fam.values()),
                "metals_covered": sorted({r["metal_el"] for r in coremof_rows}),
                "rcsr_topologies_covered": sorted({r["topology"] for r in coremof_rows}),
            },
        },
        "invariants": {
            "hmof0_cif_vs_sa_density_rel_err": rho_rel_err,
            "max_isoreticular_cell_volume_rel_drift": max(rel_cell_drifts),
            "monotone_steric_free_volume_loss_pct": round(100.0 * n_monotone_loss / max(1, n_func_total), 2),
            "hard_vdw_sum_rule_rigid_polar_halide_aryl_pct": round(100.0 * n_rigid_def / max(1, n_rigid_tot), 2),
            "hard_vdw_sum_rule_flexible_alkyl_pct": round(100.0 * n_alkyl_def / max(1, n_alkyl_tot), 2),
            "median_he_widom_to_vdw_ratio_by_fg": {
                fg: round(float(np.median(vals)), 4) for fg, vals in sorted(fg_he_ratios.items())
            },
            "rdkit_3d_vdw_increments_A3": {fg: round(v, 4) for fg, v in sorted(vdw.items())},
            "bulk_pore_occupancy_at_pld_3p8A_choking_median": round(float(np.median(choked_bulk_occ)), 4),
            "min_clarke_tax_observed": float(max(0.0, min_clarke_tax)) if min_clarke_tax >= -1e-13 else float(min_clarke_tax),
            "clarke_pivot_ir_checks": n_pivot_ir_checks,
            "clarke_pivot_ir_violations": n_pivot_ir_violations,
            "langmuir_guard_activations": guard_counts,
        },
        "three_solver_cross_check": {
            "solvers": [
                "Exact 0-1 Integer Dynamic Programming",
                "Dantzig Fractional-LP-Pruned Branch-and-Bound",
                "scipy.optimize.milp (HiGHS, mip_rel_gap = 0.0)",
            ],
            "n_cross_checked_instances": n_3solver_instances,
            "max_dp_vs_bnb_diff": max_dp_bnb_diff,
            "max_dp_vs_milp_diff": max_dp_milp_diff,
            "passed": bool(max(max_dp_bnb_diff, max_dp_milp_diff) < 1e-11),
        },
        "hmof_extrapolation_benchmarks": extrapolation_benchmarks,
        "hmof_loso_benchmarks": loso_benchmarks,
        "coremof2019_zero_refit_transfer": coremof_transfer,
        "intensive_site_fraction_sensitivity": intensive_sensitivity,
    }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Multi-Database Solve for ws_09_throat_vcg_mof_prescreening")
    parser.add_argument("--refresh", action="store_true", help="Re-harvest CoRE-MOF 2019 / ARC-MOF DB12 cache")
    args = parser.parse_args()

    payload = run_solve(refresh=args.refresh)
    OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[02_solve] Wrote {OUT_JSON.name} in {payload['elapsed_seconds']}s")
    print("  3-Solver instances:", payload["three_solver_cross_check"]["n_cross_checked_instances"],
          "max diff:", max(payload["three_solver_cross_check"]["max_dp_vs_bnb_diff"], payload["three_solver_cross_check"]["max_dp_vs_milp_diff"]))
    for k, v in payload["hmof_extrapolation_benchmarks"].items():
        s = v["spearman_dwc_acc"]
        print(f"  [Extrap] {k:18s}: VCG_phys={s['vcg_phys']:+.4f} VCG_throat={s['vcg_throat']:+.4f} Aff={s['aff']:+.4f} LinRaw={s['lin_raw']:+.4f} LinNorm={s['lin_norm']:+.4f}")
    for k, v in payload["coremof2019_zero_refit_transfer"].items():
        s = v["spearman_dwc_acc"]
        print(f"  [CoREMOF] {k:30s} (N={v['n_functionalized_crystals']}): VCG_phys={s['vcg_phys']:+.4f} VCG_throat={s['vcg_throat']:+.4f} Aff={s['aff']:+.4f} LinRaw={s['lin_raw_dil']:+.4f}")


if __name__ == "__main__":
    main()
