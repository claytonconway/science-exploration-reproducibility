# Exact 1/N Exceptional-Point Sum-Rule No-Go for Radiative Cooling & Narrowband Thermal Rectification

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24651464.svg)](https://doi.org/10.5281/zenodo.24651464)

**Scientific Realm:** Thermal Photonics & Non-Hermitian Electrodynamics (`domains/photonics/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.24651464`](https://doi.org/10.5281/zenodo.24651464) | `v1.0.0` Record [`10.5281/zenodo.24651465`](https://zenodo.org/records/24651465)  
**Standalone Technical Report:** [report.pdf](report.pdf) (`23` pages, `464` synced macros, `52` references)  
**Ledger Claims:** `CLM-WS02-01` (`PROVEN_ANALYTIC`), `CLM-WS02-02` (`CAVEATED`), `CLM-WS02-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** Ordinary surfaces obey Kirchhoff's directional radiation law: emitting heat well toward a given angle and wavelength forces equal absorption of incoming heat from that same direction. Magneto-optic semiconductors and magnetic Weyl metals break this symmetry, acting like one-way mirrors for infrared heat. Independently, non-Hermitian "Exceptional Points" (EPs) merge coupled optical cavities to turn rounded resonance peaks into flat-topped, steep-walled filters. A natural cross-disciplinary question was whether combining both effects could boost passive sky radiative cooling across Earth's $8\text{--}13\,\mu\mathrm{m}$ atmospheric window while blocking heat from warm ground.

**What failed and what worked.** Both exact complex-analytic contour proofs and full-wave 3D electromagnetic solvers proved that broadband EP cooling fails decisively (`CLM-WS02-RET-01`). Tuning $N$ coupled lossless cavities to an order-$N$ scattering-zero Exceptional Point (`Zero-EP_N`) flattens the peak only by compressing total integrated spectral area to $(2\pi/N)\gamma_N$. On a $300\text{ K}$ vertical wall facing $325\text{ K}$ ground, `Zero-EP2` and `Zero-EP3` lose so much $8\text{--}13\,\mu\mathrm{m}$ bandwidth that they experience net heating in full 3D unpolarized hemispheres (`-0.483` and `-0.549 W/m^2`), whereas non-EP staggered split-doublets achieve `+1.388 W/m^2`. Conversely, that exact `1/N` bandwidth compression makes `Zero-EP2` and `Zero-EP3` optimal for **$500\text{ K}$ narrowband thermal diodes and thermophotovoltaics**, concentrating `90.0%` of stopband emission into a `3%` ripple-free window (`92.1%` above-bandgap TPV efficiency) at `95.4%` peak directional contrast.

**Why it matters.** The exact `1/N` area law and $\mathrm{SU}(1,1)$ Mobius contrast theorem establish a clear design rule for thermal photonics: avoid passive EPs in broadband heat-rejection windows, and deploy them in narrowband directional emitters where steep $\Delta^{-2N}$ out-of-band suppression prevents sub-bandgap waste heat and degrades smoothly ($\propto \sigma_d^2$) under nanometer layer-thickness errors.

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (with Plain-Language Summary, Theorems 2.1--2.4, Proposition 2.3, and 2D/3D benchmarks).
- `CHARTER.md` & `REPORT.md`: Stream hypothesis charter and Markdown verification report.
- `01_derive.py` (`01_derive.json`): Symbolic `SymPy` + 55-digit `mpmath` proofs of the two-cavity $\gamma_1 \ge 0$ sum rule, $N$-resonator Fano--Bode ceiling and $(2\pi/N)\gamma_N$ `Zero-EP_N` law, $\mathrm{SU}(1,1)$ Mobius invariance, and causal Magneto-Drude Kramers--Kronig analyticity.
- `02_solve.py` (`02_solve.json`): 55-digit `2x2` Voigt and 3D `4x4` Berreman `expm` TMM vs. Redheffer block S-matrix solvers, unclamped Rytov fluctuational Kirchhoff checks, and full-wave Puiseux root-splitting ($\nu_2 = 1/2, \nu_3 = 1/3$).
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): 2D sagittal + 3D $2\pi$-sr vertical-wall cooling no-go (`KT1`), `500 K` narrowband rectifier/TPV vs. FWHM-matched & in-band Chebyshev controls (`KT2`), and 500-trial thickness Monte Carlo + `n-InAs`/Weyl `Co2MnGa` material bounds (`KT3`).
- `04_figures.py` & `figures/`: 300-DPI publication figures.

```bash
# Run domain-isolated smoke check from repository root:
python3 -B run_smoke_tests.py --domain photonics
```
