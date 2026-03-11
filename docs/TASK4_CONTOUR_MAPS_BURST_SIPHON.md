# TASK 4: 2D Contour Maps for Capillary Burst and Capillary Siphon Valves

Generate 2D design optimisation contour maps for the remaining two valve types, matching the style and methodology of the existing CP-DF contour maps (`optimization_contour_deltaomega.png` and `optimization_contour_fcrit.png`).

---

## PART A: Capillary Burst Valve (Eq. 12)

### Physics

```
Ω² = -4σ·cos(Θ) / (ρ · r̄ · Δr · D)
f_crit = √(Ω²) / (2π)
```

For Θ > 90°, cos(Θ) < 0, so -cos(Θ) > 0 and the sqrt is valid.

### Fixed parameters (from capillary_burst_valve_polished.py main())

```python
RHO = 1000.0          # kg/m³
SIGMA = 0.072         # N/m
r_inlet = 0.025       # 25 mm
r_constriction = 0.030  # 30 mm
inlet_width = 500e-6  # 500 μm
depth = 1e-3          # 1 mm (CHANNEL_DEPTH)

# Derived (these stay fixed)
A_inlet = inlet_width * depth
H_chamber = r_constriction - r_inlet  # 5 mm
V_max = A_inlet * H_chamber
liquid_volume = 0.8 * V_max

h_liquid = liquid_volume / A_inlet
r_front = r_constriction
r_rear = r_constriction - h_liquid
r_mean = 0.5 * (r_front + r_rear)
delta_r = r_front - r_rear
```

### Swept parameters (x and y axes)

- **X-axis:** Constriction diameter D: 50 μm to 500 μm (20 points)
- **Y-axis:** Contact angle Θ: 100° to 140° (20 points)

### Monte Carlo tolerances

| Parameter | Tolerance |
|-----------|-----------|
| r_constriction (R) | ±2% |
| inlet_width | ±5% |
| depth | ±5% |
| D (constriction diameter) | ±8% |
| Θ (contact angle) | ±5% |
| σ (surface tension) | ±2% |
| ρ (density) | ±1% |

n = 2000 samples per grid point, Latin Hypercube Sampling.

**IMPORTANT:** When D and Θ are swept as grid parameters, the tolerances are applied as percentage perturbations around the SWEPT value (not the default). For example, at grid point D = 100 μm, each MC sample draws D from 100 μm × (1 ± 0.08 × normal).

For each MC sample, recompute r_mean and delta_r from the perturbed geometry:
```python
# Perturbed values
h_liquid_p = liquid_volume / (inlet_width_p * depth_p)
r_rear_p = r_constriction_p - h_liquid_p
r_mean_p = 0.5 * (r_constriction_p + r_rear_p)
delta_r_p = r_constriction_p - r_rear_p

# Then Eq. 12:
numerator = -4.0 * sigma_p * np.cos(np.deg2rad(theta_p))
denominator = rho_p * r_mean_p * delta_r_p * D_p
omega_sq = numerator / denominator
f_crit = np.sqrt(omega_sq) / (2 * np.pi)
```

### Default operating point

D = 200 μm, Θ = 120° (mark with red square on both plots)

### Output: Two figures

**Figure 1: `burst_contour_deltaomega.png`**
- Filled contour (contourf), x = D (μm), y = Θ (degrees)
- Colour = ΔΩ/2π (Hz), colourmap = RdYlGn_r (green = good/low)
- Colourbar labelled "ΔΩ/2π (Hz)"
- Red square at default (200 μm, 120°)
- Gold star at optimal (minimum ΔΩ)
- Contour lines with labels
- Title: "Design Optimisation: Capillary Burst Valve (Eq. 12)\nFrequency Tolerance ΔΩ/2π as function of D and Θ"

**Figure 2: `burst_contour_fcrit.png`**
- Same layout, colour = nominal f_crit (Hz), colourmap = plasma
- Dashed contour lines at f_crit = 10, 15, 20 Hz
- Title: "Design Optimisation: Capillary Burst Valve (Eq. 12)\nNominal Critical Frequency f_crit as function of D and Θ"

**Also save:** `burst_contour_data.csv` with columns: D_um, theta_deg, f_nominal_Hz, delta_omega_Hz

### Expected findings

- Larger D → lower ΔΩ (same relative tolerance has less absolute impact on larger diameter)
- Larger D → lower f_crit (weaker capillary barrier with bigger constriction)
- Θ closer to 90° → dramatically lower ΔΩ (because cos(Θ) varies slowly near 90°)
- Θ closer to 90° → lower f_crit (weaker barrier: cos(90°) = 0)
- Θ = 120° sits in the steep part of the cos curve → explains the high CV = 20.7%
- Trade-off: the most reliable designs (low Θ, large D) have the lowest f_crit

Print the optimal point and its ΔΩ, plus the default point values.

---

## PART B: Capillary Siphon Valve (Eq. 19)

### Physics

```
Ω² = 4σ·cos(Θ) / (ρ · r̄ · Δr · D_h)
f_crit = √(Ω²) / (2π)
```

For Θ < 90° (hydrophilic), cos(Θ) > 0 and the sqrt is valid.

D_h is the hydraulic diameter: `D_h = 2·d·w / (d + w)`

### Fixed parameters (from capillary_siphon_continuous_FINAL.py)

```python
RHO = 1000.0
SIGMA = 0.072
# From Geometry dataclass defaults:
R_default = 0.030     # 30 mm (this gets swept)
Z = 0.010             # 10 mm (fixed)
w = 0.8e-3            # 0.8 mm (fixed, siphon width)
d0 = 1.0e-3           # inlet depth
w0 = 5.0e-3           # inlet width
A0 = d0 * w0          # inlet cross-section
L_iso = 15.0e-3       # isoradial length
theta = 30.0          # contact angle (fixed, hydrophilic)
U0 = 100e-9           # 100 nL

# Derived from Geometry class:
# U_iso = L_iso * d * w  (where d is the swept siphon depth)
# D_h = 2 * d * w / (d + w)
# A1 = d * w (siphon cross-section)
# R_crest = R - Z
```

### Radial positions (volume continuity, from calc_critical_frequency)

```python
A1 = d * w          # siphon cross-section (d is swept)
U_iso = L_iso * d * w
U_inlet = U0 - U_iso
h_inlet = U_inlet / A0
r0 = R - h_inlet     # rear meniscus
r_front = R - Z       # = R_crest (front meniscus at crest)

# Note: delta_r = R - r_front = Z (always 10 mm for the siphon)
# But r_bar depends on r0 which depends on R and d through U_iso
delta_r = R - r_front   # = Z = 10 mm
r_bar = 0.5 * (r0 + r_front)

D_h = 2 * d * w / (d + w)

omega_sq = 4 * SIGMA * np.cos(np.radians(theta)) / (D_h * RHO * r_bar * delta_r)
f_crit = np.sqrt(omega_sq) / (2 * np.pi)
```

### Swept parameters (x and y axes)

- **X-axis:** Radial position R: 20 mm to 45 mm (20 points)
- **Y-axis:** Channel depth d: 0.2 mm to 1.0 mm (20 points)

### Monte Carlo tolerances

| Parameter | Tolerance |
|-----------|-----------|
| R (radial position) | ±2% |
| Z (siphon height) | ±3% |
| d (channel depth) | ±5% |
| w (channel width) | ±5% |
| U₀ (inlet volume) | ±5% |
| σ (surface tension) | ±2% |
| ρ (density) | ±1% |
| Θ (contact angle) | ±5% |

n = 2000 samples per grid point, Latin Hypercube Sampling.

**IMPORTANT:** R and d are the swept grid parameters. Tolerances are applied around the swept value at each grid point. For each MC sample:

```python
# At grid point (R_nom, d_nom):
R_p = R_nom * (1 + 0.02 * normal())
d_p = d_nom * (1 + 0.05 * normal())
Z_p = Z * (1 + 0.03 * normal())
w_p = w * (1 + 0.05 * normal())
U0_p = U0 * (1 + 0.05 * normal())
sigma_p = SIGMA * (1 + 0.02 * normal())
rho_p = RHO * (1 + 0.01 * normal())
theta_p = theta * (1 + 0.05 * normal())

A1_p = d_p * w_p
U_iso_p = L_iso * d_p * w_p
U_inlet_p = U0_p - U_iso_p
h_inlet_p = U_inlet_p / A0  # A0 uses fixed d0, w0 (inlet, not siphon)
r0_p = R_p - h_inlet_p
r_front_p = R_p - Z_p
delta_r_p = R_p - r_front_p  # ≈ Z_p
r_bar_p = 0.5 * (r0_p + r_front_p)
D_h_p = 2 * d_p * w_p / (d_p + w_p)

omega_sq = 4 * sigma_p * np.cos(np.radians(theta_p)) / (D_h_p * rho_p * r_bar_p * delta_r_p)
f_crit = np.sqrt(max(0, omega_sq)) / (2 * np.pi)
```

### Default operating point

R = 30 mm, d = 0.5 mm (mark with red square)

### Output: Two figures

**Figure 1: `siphon_contour_deltaomega.png`**
- Filled contour, x = R (mm), y = d (mm)
- Colour = ΔΩ/2π (Hz), colourmap = RdYlGn_r
- Colourbar, red square at default, gold star at optimal
- Contour lines with labels
- Title: "Design Optimisation: Capillary Siphon Valve (Eq. 19)\nFrequency Tolerance ΔΩ/2π as function of R and d"

**Figure 2: `siphon_contour_fcrit.png`**
- Same layout, colour = f_crit (Hz), colourmap = plasma
- Dashed contour lines at f_crit = 5, 8, 12 Hz
- Title: "Design Optimisation: Capillary Siphon Valve (Eq. 19)\nNominal Critical Frequency f_crit as function of R and d"

**Also save:** `siphon_contour_data.csv` with columns: R_mm, d_mm, f_nominal_Hz, delta_omega_Hz

### Expected findings

- Larger R → lower ΔΩ (same mechanism as CP-DF: larger r̄ reduces relative tolerance impact)
- Larger d → lower f_crit (larger D_h means weaker capillary drive, so siphon primes at lower frequency)
- The siphon should show LOW ΔΩ across most of the design space (confirming its CV = 4.0%)
- The contour map should be mostly green with only the extreme corner (small R, small d) showing elevated ΔΩ
- This visually explains why the siphon enables N_max = 19 — it's robust everywhere

Print the optimal point, default point values, and the range of ΔΩ across the map.

---

## STYLE (match existing CP-DF contour maps exactly)

- White background
- 300 DPI
- figsize=(10, 8)
- bbox_inches='tight'
- RdYlGn_r for ΔΩ plots, plasma for f_crit plots
- Red square = default, Gold star = optimal
- Contour lines with inline labels
- Grid with alpha=0.3
- Clear axis labels with units

---

## OUTPUT SUMMARY

| File | Description |
|------|-------------|
| `burst_contour_deltaomega.png` | Burst valve: ΔΩ vs D and Θ |
| `burst_contour_fcrit.png` | Burst valve: f_crit vs D and Θ |
| `burst_contour_data.csv` | Burst valve raw data |
| `siphon_contour_deltaomega.png` | Siphon valve: ΔΩ vs R and d |
| `siphon_contour_fcrit.png` | Siphon valve: f_crit vs R and d |
| `siphon_contour_data.csv` | Siphon valve raw data |

All figures will be uploaded to Claude (chat) for verification and integration into the paper.
