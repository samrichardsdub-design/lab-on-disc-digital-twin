# Lab-on-a-Disc Digital Twin

Interactive Python simulations of centrifugal microfluidic valves for Lab-on-a-Disc (LOD) platforms.

**Author:** Sam Richards
**Institution:** Dublin City University (DCU)
**Project:** Final Year Project (FYP) 2026

---

## Overview

This project implements digital twins for five centrifugal microfluidic valve types based on the physics models from:

> Ducree, J. (2021). "Systematic review of centrifugal valving based on digital twin modeling towards highly integrated Lab-on-a-Disc systems." *Microsystems & Nanoengineering*, 7:104. [DOI: 10.1038/s41378-021-00317-3](https://doi.org/10.1038/s41378-021-00317-3)

Each valve simulation features:
- Real-time physics calculations
- Interactive frequency control with sliders
- Animated spin cycle visualization
- State indicators (OPEN/CLOSED, RETAIN/RELEASE)
- Flow arrow animations during liquid transfer

---

## Valve Types

| Valve | Behavior | Equation | Description |
|-------|----------|----------|-------------|
| **Capillary Siphon** | LOW-PASS | Eq. 19 | Opens below critical frequency (capillary-driven) |
| **Capillary Burst** | HIGH-PASS | Eq. 12 | Opens above critical frequency (overcomes capillary barrier) |
| **CP-DF Siphon** | HIGH-PASS | Eq. 23 | Centrifugo-pneumatic with dissolvable film |
| **Centrifugal Pneumatic** | HIGH-PASS | Eq. 7 | Gas compression valve |
| **Isoradial Pneumatic** | HIGH-PASS | Eq. 7 | Isoradial channel variant |

---

## Repository Structure

```
lab-on-disc-digital-twin/
├── valve_simulations/     # Interactive valve simulators (5 polished versions)
├── analysis/              # Monte Carlo tolerance & design optimization
├── demos/                 # Multi-valve protocol demonstrations
├── figures/               # Generated publication figures (PNG/PDF)
├── docs/                  # Documentation and physics reference
└── paper/                 # FYP paper drafts
```

---

## Quick Start

### Requirements

```bash
pip install numpy matplotlib scipy
```

### Run a Valve Simulation

```bash
python valve_simulations/capillary_burst_valve_polished.py
```

### Run the 6-Valve ELISA Demo

```bash
python demos/spin_cycle_6valve_demo.py
```

Click **PLAY** to watch the sequential valve actuation through a full ELISA protocol.

---

## Valve Simulations

| File | Valve Type | Behavior | Features |
|------|------------|----------|----------|
| `cp_df_siphon_valve_polished.py` | CP-DF Siphon | HIGH-PASS | Spin animation, flow arrows |
| `capillary_burst_valve_polished.py` | Capillary Burst | HIGH-PASS | Spin animation, flow arrows |
| `capillary_siphon_continuous_FINAL.py` | Capillary Siphon | LOW-PASS | Spin animation, flow arrows |
| `centrifugal_pneumatic_valve_polished.py` | Centrifugal Pneumatic | HIGH-PASS | Spin animation, flow arrows |
| `isoradial_pneumatic_valve_polished.py` | Isoradial Pneumatic | HIGH-PASS | Spin animation, flow arrows |

---

## Key Physics

### Capillary Burst Valve (Eq. 12)
```
Omega^2 = -4 * sigma * cos(theta) / (rho * r_bar * delta_r * D)
```
For theta > 90 deg (hydrophobic), -cos(theta) > 0.

### Capillary Siphon Valve (Eq. 19)
```
Omega^2 = 4 * sigma * cos(theta) / (rho * r_bar * delta_r * D_h)
```
For theta < 90 deg (hydrophilic), cos(theta) > 0.

### CP-DF Siphon Valve (Eq. 23)
```
Omega^2 = P0 * A * Z / (rho * r_bar * delta_r * V_C)
```

**Parameters:**
- `sigma` = surface tension (0.072 N/m for water)
- `theta` = contact angle (degrees)
- `rho` = liquid density (1000 kg/m^3)
- `r_bar` = mean radial position (m)
- `D`, `D_h` = constriction/hydraulic diameter (m)
- `V_C` = compression chamber volume (m^3)

---

## Analysis Tools

### Monte Carlo Tolerance Analysis
```bash
python analysis/cpdf_monte_carlo_validation.py
```
Runs Latin Hypercube sampling (n=10,000) to determine manufacturing tolerance impact on critical frequencies.

### Design Optimization Contour Maps
```bash
python analysis/contour_maps_burst_siphon.py
```
Generates 2D contour maps showing how geometry parameters affect frequency tolerance.

---

## Sample Results

| Valve | f_crit (Hz) | CV (%) | Max Valves in [5-55 Hz] |
|-------|-------------|--------|-------------------------|
| Capillary Siphon | 8.1 | 4.0 | **19** |
| Capillary Burst | 12.6 | 20.7 | 2 |
| CP-DF Siphon | 22.0 | 9.9 | 3 |

The Capillary Siphon's low tolerance makes it ideal for highly multiplexed LOD assays.

---

## 6-Valve ELISA Protocol Demo

The `spin_cycle_6valve_demo.py` demonstrates a complete ELISA protocol:

| Step | Valve | Type | Reagent | f_crit |
|------|-------|------|---------|--------|
| 1 | V1 | Capillary Siphon | Sample | 8 Hz |
| 2 | V2 | Capillary Burst | Wash 1 | 14 Hz |
| 3 | V3 | Capillary Burst | Primary Ab | 20 Hz |
| 4 | V4 | Capillary Burst | Wash 2 | 26 Hz |
| 5 | V5 | Capillary Burst | Secondary Ab | 32 Hz |
| 6 | V6 | CP-DF Siphon | Substrate | 38 Hz |

---

## Figures

Key generated figures in `figures/`:
- `burst_contour_deltaomega.png` - Burst valve tolerance map
- `siphon_contour_deltaomega.png` - Siphon valve tolerance map
- `*_contour_fcrit.png` - Critical frequency maps
- `capillary_*_schematic.png` - Valve schematics
- `lod_valve_monte_carlo_*.png` - Combined MC analysis
- `assay_protocol_timeline.png` - Protocol visualization

---

## License

This project is for academic purposes (DCU Final Year Project 2026).

## Acknowledgments

- Dr. Jens Ducree for the foundational LOD valve physics (Ducree 2021)
- DCU School of Physical Sciences
