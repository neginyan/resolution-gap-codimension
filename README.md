# resolution-gap-codimension

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25333806.svg)](https://doi.org/10.5281/zenodo.25333806)
[![verify](https://github.com/neginyan/resolution-gap-codimension/actions/workflows/verify.yml/badge.svg)](https://github.com/neginyan/resolution-gap-codimension/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code and stored outputs for the paper

> Taishi Namba, *The codimension of the set of maximal strain decides how closely Gaussian coarse-graining can approach the maximal strain rate*, doi:[`10.5281/zenodo.25333806`](https://doi.org/10.5281/zenodo.25333806).

A Hamiltonian flow with *d* degrees of freedom is observed through an isotropic Gaussian blur of width σ.
The resolution gap *g* measures how far the critical coarse-graining rate *R* of a state (the rate at which the resolution must widen for the coarse-grained entropy not to decrease) stays below the maximal strain rate of the flow, per unit of resolution.
The paper proves that, when the strain rate is maximal on a flat set of codimension *k*, the smallest gap over all states behaves like 1/√ln(1/σ) for *k* = 1, like 1/√(ln ln(1/σ)) for *k* = 2, and like a constant for *k* ≥ 3, with explicit two-sided constants, and that the total number *d* drops out.

The proofs are analytic and are in the paper. This repository contains

* the **interval-arithmetic certificates** of the constants used in the paper (two independently written programs for each certified constant);
* the **evaluations of the proved formulas** that give the tables of constants;
* the **numerical checks** of every inequality used in the proofs, each run against deliberately wrong versions that the checks must detect;
* the **numerical observations** (the limit functional and the comb states for *k* ≥ 3, evaluated from the definition of *g*, with a Monte Carlo error analysis).

## How to run

```bash
pip install -r requirements.txt
bash src/run_all.sh quick   # about ten minutes on two cores; outputs in out/ with the suffix _quick
bash src/run_all.sh         # full run, about fifty minutes
```

Every script prints its results and writes a `.json` file to `out/`; the run ends with `RUN ALL DONE`.
The quick mode uses fewer states and shorter scans; the certificates and the tables of constants are the same in both modes.
The directory `out/` holds the stored outputs of a full run; a few scripts of the quick mode compare with them (for example `ripple3_def.py` reads `out/ripple_k.json`).
The GitHub workflow `verify` runs the quick mode.

## Where the numbers of the paper come from

| Numbers in the paper | Script (output in `out/`) |
|---|---|
| Table II and Table III: lower and upper constants and their ratios (0.2500, 0.7071, 0.7887, 0.3873, 1.0908, 0.6708, 2.1479, 0.0520, 1.9486, 0.0693, 2.4743; ratios 2.83, 3.15, 2.82, 3.20, 37.5, 35.7; families of discs and rods) | `lower_table19.py` (uses `lower_table.py`) |
| Fig. 1 | `fig_laws.py` (constants of Table II) |
| Explicit bounds at σ = 10⁻²⁰ (0.0197, 0.1474, 0.0260, 1.7751, 0.0427, 1.948634); ranges of σ of the remainder (2.2×10⁻⁶, 1.6×10⁻⁹, 4.7×10⁻¹⁰); C⊥, C_a | `constants_table.py` |
| Upper bound 1.782/√(ln ln(1/σ) − 2.822), C ∈ [1.781496, 1.781497], C″ ∈ [2.821357, 2.821358] | `cert_mp.py`, `cert_dec.py`, `cert_compare.py` |
| c₀ = 0.150 for (2/3)cos q₁(1+½cos q₂), failure at 0.1535; c₀ = 0.082 in d = 3 | `cert_c0.py`, `cert_c0_dec.py` |
| c₀ = 301/4560 and 27/2450 (V_nd2, V_nd3) | `cert_P_nd.py` |
| Gaussian constant 1.948634381 | `cert_gauss.py` |
| Smallest g over all Gaussian states for the d = 3 example, 1.94892 at σ = 10⁻⁸ | `gauss_min.py` |
| Gaussian constants of non-diagonal forms (1.0908 vs 1.3783, 2.4743 vs 2.6045), local constant c₀ | `limits_table.py`, `corr_gauss_tests.py`, `basis_tests.py` |
| Comb state: g = 2.6437, 2.6101, 2.6001 (± 0.0016), smallest Gaussian 2.7817, 2.7869, 2.7883, ratios 0.9504, 0.9365, 0.9325; truncation table | `comb3_pos.py` |
| Comb design, limit-functional value 2.5903, teeth without background 2.8527 | `comb3_def.py` |
| Limit functional: 4.2426/3.7732 (k = 3), 5.6569/5.4071 (k = 4), 7.0711/6.9200 (k = 5), single harmonic 7.47; anisotropic forms; power checks | `formal_functional.py` |
| Bound 𝒢 of the ripple with an anisotropic envelope; crossover thresholds ε ≤ 10⁻⁵ (disc), 10⁻⁸⁰ (rod) | `ripple_k.py` |
| Ripple states from the definition (ratios 0.88–0.93) | `ripple3_def.py` |
| Rotated band: closed form to 7×10⁻¹³ | `rot_band.py` |
| Identity on lines with two directions (3.3×10⁻⁶; wrong versions ≥ 134 standard errors) | `identity9p_tests.py` |
| Tilted weight (margins 0.96–0.98; untilted weight fails by 1.375) | `ellipsoid_tests.py` |
| Weight along the stiffest direction, V_soft2 | `thmBpp_tests.py` |
| Transplant, the role of hypothesis (P) and of L > 0 | `transplant_tests.py`, `hypothesis_tests.py` |
| Tweedie step with k in place of d fails (power check 4) | `codim_tests.py` |
| Remainder under the weaker hypothesis (W) | `remainder_tests.py` |

Helper modules: `potentials.py`, `exact_eval.py`, `gm.py`, `gmk.py`, `gauss_closed.py`, `upper_state.py`, `single_gauss.py`; `ref/route2_tests.json` holds stored states used by `codim_tests.py`.

## Use of AI assistants

This work used AI assistants: Anthropic Claude, Google Gemini and OpenAI ChatGPT.
Their roles are described in the acknowledgments of the paper.

## License

MIT (see `LICENSE`).
