# FYP Data Handoff Package
## Lab-on-a-Disc Digital Twin Project

**Student:** Samuel Richards (A19376533), DCU
**Supervisor:** Prof. Jens Ducrée
**Date:** 2026-02-28
**Source:** Ducree 2021, Microsystems & Nanoengineering 7:104

---

## Contents

| File | Description |
|------|-------------|
| `01_monte_carlo_results.md` | Monte Carlo simulation results (n=10,000) |
| `02_design_optimization.md` | V_C and R sweep data |
| `03_performance_metrics.md` | Normalised bandwidth and max valves |
| `04_assay_protocol.md` | 3-step ELISA protocol |
| `05_physics_equations.md` | All equations with parameters |
| `data/` | CSV files for all numerical data |
| `figures/` | PNG figures (copy from FYP_Figures) |
| `latex/` | LaTeX table code |

---

## Quick Reference

### Critical Frequencies (Validated)
| Valve | Eq. | f_crit (Hz) | Behavior | Paper Target |
|-------|-----|-------------|----------|--------------|
| Capillary Siphon | 19 | 8.12 | LOW-PASS | 8.1 Hz (0.2% error) |
| Capillary Burst | 12 | 12.55 | HIGH-PASS | — |
| CP-DF Siphon | 23 | 22.45 | HIGH-PASS | 22 Hz (2% error) |

### Key Results
- **Max valves in [5,55] Hz corridor (M=4):**
  - Capillary Siphon: **19 valves** (best)
  - CP-DF Siphon: 3 valves
  - Capillary Burst: 2 valves

- **Design Optimization:**
  - Larger V_C → Lower ΔΩ (4.28 Hz at 50nL → 1.36 Hz at 500nL)
  - Larger R → Lower ΔΩ (3.15 Hz at 20mm → 1.66 Hz at 45mm)

---

## Verification Status

All data has been **QUADRUPLE CHECKED** against:
1. Ducree 2021 paper equations
2. cpdf_monte_carlo_validation.py source code
3. Monte Carlo simulation output
4. Independent recalculation

**Status: VERIFIED ✓**
