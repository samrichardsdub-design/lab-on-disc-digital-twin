# Lab-on-a-Disc Digital Twin Project

## Project Overview

**Student:** Sam  
**Institution:** DCU (Dublin City University)  
**Project Type:** Final Year Project (FYP)  
**Topic:** Digital Twins for Lab-on-a-Disc Microfluidic Valve Systems

This project implements interactive Python simulations of centrifugal microfluidic valves based on the Ducree 2021 paper. Each valve has physics-based modeling with dynamic visualization.

---

## Reference Paper (ALWAYS CONSULT)

**Primary Source:** Ducree, J. "Systematic review of centrifugal valving based on digital twin modeling towards highly integrated Lab-on-a-Disc systems"  
**Journal:** Microsystems & Nanoengineering (2021) 7:104  
**DOI:** https://doi.org/10.1038/s41378-021-00317-3

**CRITICAL:** All physics equations, parameter values, and schematics MUST be verified against this paper before implementation.

---

## Key Physics Equations (from Ducree 2021)

### Centrifugal Pressure (Eq. 3)
```
dp_cf = 0.5 * rho * omega^2 * (r2^2 - r1^2)
```
Where:
- rho = liquid density (kg/m^3)
- omega = angular velocity (rad/s)
- r1, r2 = inner and outer meniscus positions (m)

### Pneumatic Pressure - Isothermal (Eq. 5)
```
p_V = p0 * V0 / V
```
Where:
- p0 = initial pressure (typically P_ATM)
- V0 = initial gas volume
- V = compressed gas volume

### Capillary Pressure (Eq. 28)
```
p_cap = 4 * sigma * cos(theta) / D_h
```
Where:
- sigma = surface tension (N/m)
- theta = contact angle
- D_h = hydraulic diameter = 2*d*w/(d+w)

### Critical Frequency for CP-DF Siphon (Eq. 14/23)
```
Omega = sqrt[ p0 * (V_C/V - 1) / (rho * r_bar * delta_r) ]
```

### Transfer Time (Eq. 35)
Used for siphon flow dynamics.

**ALWAYS cite equation numbers in code docstrings** (e.g., "Eq. 3", "Eq. 23")

---

## Default Parameters (Table 2 from Paper)

```python
# Physical Constants
RHO = 1000.0        # kg/m^3, water density
P_ATM = 101325.0    # Pa, atmospheric pressure
SIGMA = 0.072       # N/m, water-air surface tension
ETA = 1.0e-3        # Pa*s, dynamic viscosity

# Geometry Defaults
R = 30e-3           # m, radial position (30 mm)
CHANNEL_DEPTH = 150e-6  # m, typical depth (150 um)

# CP-DF Siphon Valve
R_crest = 22e-3     # m, siphon crest position
Z = 8e-3            # m, siphon height
V_C = 80e-12        # m^3, compression chamber (80 nL)
U0 = 100e-12        # m^3, inlet volume (100 nL)

# Capillary Burst Valve
contact_angle = 120  # degrees (hydrophobic for burst)
constriction_diameter = 100e-6  # m
```

---

## Template Code Structure

**USE `Centrifugal_Pneumatic_valve_Code.py` AS THE TEMPLATE FOR ALL VALVES**

### Required Color Scheme
```python
COLORS = {
    'liquid': '#3498db',        # Blue
    'headspace': '#f8f9fa',     # Very light gray
    'wall': '#2c3e50',          # Dark blue-gray
    'disc': '#ecf0f1',          # Light gray
    'gas_light': '#a8e6cf',     # Light green
    'gas_dark': '#1c5f1c',      # Dark green
    'cf_arrow': '#e74c3c',      # Red (centrifugal)
    'gas_arrow': '#27ae60',     # Green (pneumatic)
    'text': '#2c3e50',          # Dark text
}
```

### Standard Code Structure
1. **Header docstring** with description and features
2. **Imports** (numpy, matplotlib, widgets)
3. **Physical Constants** section
4. **Physics Functions** with equation citations
5. **Model Computation** function
6. **Visualization** functions (schematic, disc view, plots)
7. **Interactive Dashboard** with sliders and checkboxes
8. **Main execution** block

### Required Features for Each Valve
- Frequency slider (0-60 Hz typical range)
- Pressure balance plots (dp_cf vs counter-pressure)
- Disc top-view visualization
- Schematic view matching paper figures
- Dynamic visualization responding to parameter changes
- Checkbox panel for graph selection

---

## Schematic Diagram Requirements

**CRITICAL:** Schematics must match figures from the Ducree 2021 paper:

| Valve Type | Reference Figure |
|------------|------------------|
| Capillary Burst | Fig. 2-3 |
| Centrifugal Pneumatic | Fig. 7 |
| Isoradial Pneumatic | Fig. 7 variant |
| CP-DF Siphon | Fig. 9 |
| Capillary Siphon | Fig. 10 |

### Diagram Conventions
- **r-axis points DOWNWARD** (radially outward from disc center)
- Show liquid (blue), gas (green), walls (dark gray)
- Label key dimensions: R, Z, r0, r1, V_C
- Indicate meniscus positions dynamically
- Show pressure arrows when relevant

---

## Completed Valve Implementations

| Valve | File | Status | Features |
|-------|------|--------|----------|
| Centrifugal Pneumatic | `centrifugal_pneumatic_valve_polished.py` | **POLISHED** | Spin cycle animation, flow arrows, outlet chamber |
| Capillary Burst | `capillary_burst_valve_polished.py` | **POLISHED** | Spin cycle animation, flow arrows, metering dynamics |
| Isoradial Pneumatic | `isoradial_pneumatic_valve_polished.py` | **POLISHED** | Spin cycle animation, flow arrows, two-chamber transfer |
| CP-DF Siphon | `cp_df_siphon_valve (21).py` | **POLISHED** | Spin cycle animation, flow arrows, V_out fill visualization |
| Capillary Siphon | `capillary_siphon_valve_v20.py` | **POLISHED** | Spin cycle animation, flow arrows, LOW-PASS behavior |

### Most Recent Work (CP-DF Siphon)
- Added spin cycle animation with 5 phases: PRIMING → DF DISSOLVE → RELEASE → TRANSFER → SPIN DOWN
- Flow arrows showing liquid direction during transfer
- Liquid stream effect from siphon to V_out
- Volume conservation (U0 drains as V_out fills)
- Larger V_out chamber for visibility
- Parameter sliders for R, Z, V_C, U0, t_DF

---

## Valve Behaviors Summary

| Valve | Type | Behavior |
|-------|------|----------|
| Capillary Burst | High-pass | CLOSED at low f, OPENS above f_burst |
| Centrifugal Pneumatic | High-pass | CLOSED at low f, OPENS when gas fully compressed |
| CP-DF Siphon | High-pass | RETAINS below Omega/2pi, RELEASES above |
| Capillary Siphon | Low-pass | RELEASES below Omega/2pi, RETAINS above |

---

## Cross-Platform Compatibility

The project requires demonstrations on:
- **Desktop Python** (primary development)
- **Google Colab** (for sharing/portability)

---

## Code Quality Standards

1. **Verify physics** against paper before implementing
2. **Cite equations** in docstrings (e.g., "Based on Eq. 3 from Ducree 2021")
3. **Use realistic parameter ranges** (nL volumes, um channels)
4. **Match paper figure styling** for schematics
5. **Consistent color scheme** across all valves
6. **Interactive sliders** for key parameters
7. **Clear state indicators** (OPEN/CLOSED, PRIMING/RELEASING)

---

## Matplotlib Backend Handling

```python
import matplotlib
try:
    matplotlib.use('TkAgg')
except:
    try:
        matplotlib.use('Qt5Agg')
    except:
        matplotlib.use('Agg')
```

---

## Common Issues & Solutions

1. **Unicode errors in comments:** Use ASCII alternatives (omega -> w, micro -> u)
2. **Backend issues:** Use the try/except backend handling above
3. **Slider responsiveness:** Use `valstep` for discrete steps
4. **Figure sizing:** Use `figsize=(14, 10)` or similar for dashboard views

---

## Workflow for New Valve Implementation

1. **Read the paper section** for that valve type
2. **Identify key equations** and cite them
3. **Copy template structure** from Centrifugal_Pneumatic_valve_Code.py
4. **Implement physics functions** with proper units
5. **Create schematic** matching paper figure
6. **Add interactive dashboard** with appropriate sliders
7. **Test critical frequency** against paper values
8. **Verify visual appearance** matches paper diagrams

---

## Contact & Context

This is Sam's FYP at DCU. The goal is demonstration-ready code for supervisor meetings, with accurate physics modeling based on the Ducree 2021 paper. The digital twins should help visualize and understand microfluidic valve behavior for bioassay applications.

---

## Progress Tracking

### Session Log

**2024-02-08 - Polished All Three Main Valves**

**CP-DF Siphon Valve (cp_df_siphon_valve (21).py)**
- Enlarged V_out chamber (16x14 scale units) for better visibility
- Added flow arrows showing liquid path during transfer
- Added liquid stream effect with droplets from siphon outlet to V_out
- Fixed layout issues (elements getting cut off/overlapping)
- Repositioned status badges to avoid overlap
- Improved siphon outbound drainage visualization
- Added depth gradients to liquid for 3D effect
- 5-phase spin cycle animation: PRIMING → DF DISSOLVE → RELEASE → TRANSFER → SPIN DOWN

**Capillary Burst Valve (capillary_burst_valve_polished.py)**
- Added SPIN button with cycle counter
- Added spin cycle animation (4 phases: PRIMING → BURST! → TRANSFER → SPIN DOWN)
- Added flow arrows showing liquid movement during burst/transfer
- HIGH-PASS behavior: Opens ABOVE critical frequency

**Capillary Siphon Valve (capillary_siphon_valve_v20.py)**
- Added SPIN button with cycle counter
- Added spin cycle animation (5 phases: OPEN → CLOSING → CLOSED → OPENING → RELEASING)
- Added flow arrows showing capillary-driven flow during release
- LOW-PASS behavior: Opens BELOW critical frequency (opposite of others!)

### Next Steps (Priority Order)
1. [x] Polish Capillary Burst valve (add spin animation) - DONE
2. [x] Polish Capillary Siphon valve (add spin animation) - DONE
3. [x] Polish Centrifugal Pneumatic valve (add spin animation, flow arrows) - DONE
4. [x] Polish Isoradial Pneumatic valve (add spin animation, flow arrows) - DONE
5. [x] Test all five polished valves - DONE
6. [x] Create HIGH-PASS vs LOW-PASS comparison figure - DONE
7. [x] Generate FYP report figures/screenshots - DONE (2026-02-28)
8. [x] Validate critical frequencies against paper values - DONE (QUADRUPLE CHECKED)

### Valve Status Summary (2026-02-11)

| Valve | Status | Has SPIN Button | Has Animation | Has Flow Arrows |
|-------|--------|-----------------|---------------|-----------------|
| CP-DF Siphon | **POLISHED** | Yes | Yes | Yes |
| Capillary Burst | **POLISHED** | Yes | Yes | Yes |
| Capillary Siphon | **POLISHED** | Yes | Yes | Yes |
| Centrifugal Pneumatic | **POLISHED** | Yes | Yes | Yes |
| Isoradial Pneumatic | **POLISHED** | Yes | Yes | Yes |

**ALL 5 VALVES NOW POLISHED!**

### Monte Carlo & Tolerance Analysis

Added `valve_monte_carlo_analysis.py` for tolerance analysis:
- Monte Carlo simulation (configurable iterations, default 10,000)
- Parameter uncertainty modeling with manufacturing tolerances
- Statistical analysis (mean, std, CV, percentiles)
- Sensitivity analysis (tornado plots)
- Tolerance window visualization
- **Valve schematics** for each valve type (matching Ducree 2021 figures)
- **Sequence analysis** for multi-valve actuation:
  - Shows all valve tolerance windows on frequency axis
  - Calculates separation gaps between adjacent valves
  - Warns of overlapping windows (risk of mis-actuation)
  - Critical for designing reliable LOD assay sequences
- CSV export functionality
- Interactive valve selection

Supported valves:
- Capillary Burst (HIGH-PASS)
- Centrifugal Pneumatic (HIGH-PASS)
- CP-DF Siphon (HIGH-PASS)
- Capillary Siphon (LOW-PASS)

**Sequence Analysis Concept:**
In LOD devices, valves are actuated by ramping spin frequency. For reliable sequencing:
- Each valve's 90% tolerance window should NOT overlap with adjacent valves
- Positive gap = safe sequencing
- Negative gap (overlap) = risk of triggering wrong valve

### Known Issues
- Unified simulator (`unified_lod_valve_simulator.py`) needs rework (low priority)

### Files in Downloads Folder (Polished Versions)
- `cp_df_siphon_valve (21).py` - POLISHED
- `capillary_burst_valve_polished.py` - POLISHED
- `capillary_siphon_valve_v20.py` - POLISHED
- `centrifugal_pneumatic_valve_polished.py` - POLISHED (NEW)
- `isoradial_pneumatic_valve_polished.py` - POLISHED (NEW)
- `valve_monte_carlo_analysis.py` - Monte Carlo tolerance analysis tool (NEW)

### Legacy Files (superseded)
- `Centrifugal Pneumatic valve Code (1).py` - Original, superseded by polished version
- `Isoradial_pneumatic_valve (1) (2).py` - Original, superseded by polished version
- `unified_lod_valve_simulator.py` - Attempted unified version (incomplete)

---

## Session Update (2026-02-28) - FYP FIGURES GENERATED

### Physics Validation (QUADRUPLE CHECKED)

All valve physics verified against Ducree 2021 paper:

| Valve | Equation | Formula | Status |
|-------|----------|---------|--------|
| Capillary Siphon | Eq. 19 | Ω² = 4σ·cos(θ)/(ρ·r̄·Δr·D_h) | VERIFIED |
| Capillary Burst | Eq. 12 | Ω² = **-4σ·cos(θ)**/(ρ·r̄·Δr·D) | VERIFIED |
| CP-DF Siphon | Eq. 23 | Ω² = P₀·A·Z/(ρ·r̄·Δr·V_C) | VERIFIED |

**Key Difference:** Capillary Burst uses **negative** sign before cos(θ) because θ>90° (hydrophobic).

### FYP Figures Generated

Output directory: `C:\Users\samri\Downloads\FYP_Figures\`

| Figure | Filename | Description |
|--------|----------|-------------|
| Capillary Burst Schematic | `capillary_burst_schematic.png/pdf` | 3-panel: RETAIN → THRESHOLD → BURST |
| Capillary Siphon Schematic | `capillary_siphon_schematic.png/pdf` | 3-panel: OPEN → THRESHOLD → CLOSED |
| CP-DF Siphon Schematic | `cpdf_siphon_schematic.png/pdf` | 3-panel: RETAIN → DF DISSOLVE → RELEASE |
| Valve Comparison | `valve_comparison.png/pdf` | All 3 valves + frequency response curves |
| Physics Summary | `physics_equations_summary.png/pdf` | All equations in one figure |
| Monte Carlo - Burst | `monte_carlo_capillary_burst.png/pdf` | Histogram with stats |
| Monte Carlo - Siphon | `monte_carlo_capillary_siphon.png/pdf` | Histogram with stats |
| Monte Carlo - CP-DF | `monte_carlo_cpdf_siphon.png/pdf` | Histogram with stats |
| Combined Monte Carlo | `lod_valve_monte_carlo_*.png/pdf` | All valves combined analysis |

### Capillary Burst Valve Updates

- Added **Sequence view** (3-panel: RETAIN → THRESHOLD → BURST)
- Added **SPIN animation** using FuncAnimation (stable)
- Added **SPIN button** with cycle counter and phase display
- **Cleaned up schematic** - more compact, less cluttered
- Animation phases: RETAIN → BURSTING → BURST → SLOWING

### Monte Carlo Validation Code

File: `cpdf_monte_carlo_validation.py`

Now includes ALL THREE valve types:
1. Capillary Siphon (LOW-PASS) - Eq. 19
2. Capillary Burst (HIGH-PASS) - Eq. 12
3. CP-DF Siphon (HIGH-PASS) - Eq. 23

Features:
- Latin Hypercube Sampling (n=10,000)
- Individual histograms per valve
- Combined tolerance windows for sequencing
- Statistics table comparison
- Validation summary with equations

### Figure Generator Script

File: `generate_fyp_figures.py`

Generates all publication-ready figures automatically:
- Uses `matplotlib.use('Agg')` for non-interactive saving
- Outputs PNG (300 DPI) and PDF (vector)
- All figures saved to `~/Downloads/FYP_Figures/`

---

## Session Update (2026-02-28 Evening) - PHASE 3 COMPLETE

### Project Status: ~90% Complete

All three phases now complete:
- Phase 1: Individual valve simulations - COMPLETE
- Phase 2: Digital twin tolerance analysis - COMPLETE
- Phase 3: Design optimization & multiplexed protocols - **COMPLETE**

### Three Tasks Completed (from Handoff Document)

#### Task 1: Design Optimization Sweep - COMPLETE

Swept V_C (50-500 nL) and R (20-45 mm) for CP-DF siphon valve.

**Key Results:**
| Sweep | Start | End | Reduction |
|-------|-------|-----|-----------|
| V_C | 4.28 Hz at 50 nL | 1.36 Hz at 500 nL | 68% |
| R | 3.15 Hz at 20 mm | 1.66 Hz at 45 mm | 47% |

**Finding:** Larger structures reduce relative tolerance impact (matches paper Figs. 2a/2b).

Files generated:
- `optimization_sweep_VC.png/pdf/csv`
- `optimization_sweep_R.png/pdf/csv`

#### Task 2: Normalised Performance Metrics - COMPLETE

Computed metrics from Eq. 29-30 for all valve types.

| Valve | sigma (Hz) | Band (M=4) | Max Valves |
|-------|-----------|------------|------------|
| Cap. Siphon | 0.33 | 2.64 Hz | **19** |
| Cap. Burst | 2.61 | 20.88 Hz | 2 |
| CP-DF Siphon | 2.17 | 17.36 Hz | 3 |

**Finding:** Capillary Siphon allows 19 valves in [5,55] Hz corridor - best for multiplexing.

Files generated:
- `performance_metrics_table.png/pdf/csv/tex`

#### Task 3: Worked Multiplexed Assay Protocol - COMPLETE

Designed 3-step ELISA protocol demonstrating HIGH-PASS/LOW-PASS coordination.

| Step | Name | Freq | Cap. Siphon | Cap. Burst | CP-DF |
|------|------|------|-------------|------------|-------|
| 1 | Sample Loading | 3 Hz | OPEN | CLOSED | CLOSED |
| 2 | Reagent A | 15 Hz | CLOSED | OPEN | CLOSED |
| 3 | Reagent B | 28 Hz | CLOSED | TRIGGERED | OPEN |

**Verification:** All protocol frequencies fall in safe zones between tolerance windows.

Files generated:
- `assay_protocol_timeline.png/pdf`
- `tolerance_windows_protocol.png/pdf`
- `assay_protocol.csv`

### Handoff Package Created

Created `FYP_HANDOFF_DATA/` folder for Claude.ai integration:

```
FYP_HANDOFF_DATA/
├── 00_README.md                    # Overview and quick reference
├── 01_monte_carlo_results.md       # Full MC results + sensitivity
├── 02_design_optimization.md       # V_C and R sweep tables
├── 03_performance_metrics.md       # Normalised bandwidth, max valves
├── 04_assay_protocol.md            # 3-step ELISA protocol
├── 05_physics_equations.md         # All equations with parameters
├── data/                           # All CSV files
├── figures/                        # All PNG figures
└── latex/                          # LaTeX table code
```

### Verification Status: QUADRUPLE CHECKED

| Check | Source | Result |
|-------|--------|--------|
| Monte Carlo values | cpdf_monte_carlo_validation.py | PASS |
| Paper validation | Ducree 2021 (8.1 Hz, 22 Hz) | PASS (<1% error) |
| Performance metrics | Eq. 29-30 recalculated | PASS |
| Protocol frequencies | Tolerance windows | PASS (safe zones) |

### Scripts Created Today

| Script | Purpose |
|--------|---------|
| `design_optimization_sweep.py` | V_C and R parameter sweeps |
| `performance_metrics_table.py` | Normalised bandwidth calculations |
| `assay_protocol_timeline.py` | Protocol timeline visualization |

### Next Steps

1. [ ] Give `FYP_HANDOFF_DATA/` to Claude.ai for LaTeX paper completion
2. [ ] Write Introduction section
3. [ ] Write Discussion section (interpret results)
4. [ ] Write Conclusions section
5. [ ] Final proofreading and submission

### Files Location Summary

| Folder | Contents |
|--------|----------|
| `Downloads/FYP_Figures/` | All generated figures + scripts |
| `Downloads/FYP_HANDOFF_DATA/` | Clean handoff package for Claude.ai |
| `Downloads/` | Polished valve simulation files |
