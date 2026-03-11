# FYP HANDOFF: Claude.ai → Claude Code
# Date: 2026-02-28
# Student: Samuel Richards (A19376533), DCU
# Supervisor: Prof. Jens Ducrée
# Project: "A Digital Twin for Design Optimization of Microfluidic Systems;
#           Maximisation of fluidic integration for multiplexing multi-step,
#           multi-reagent bioassay protocols"

---

## 1. PROJECT OVERVIEW

Sam's FYP develops digital twin simulations of Lab-on-a-Disc (LoaD) centrifugal
microfluidic valve systems based on the Ducrée 2021 papers:
- Review paper: Microsystems & Nanoengineering 7:104 (s41378021003173_2_1.pdf)
- Applied Sciences paper: Appl. Sci. 2021, 11, 5839 (Design_Optimization_of_Centrifugal_Microfluidic_La.pdf)

The project has three phases:
- Phase 1: Individual valve simulations ✅ COMPLETE
- Phase 2: Digital twin tolerance analysis ✅ MOSTLY COMPLETE
- Phase 3: Design optimization & multiplexed protocols ⚠️ GAPS TO CLOSE

---

## 2. WHAT EXISTS (COMPLETED WORK)

### 2.1 Valve Simulations (Phase 1) — ALL COMPLETE
- Centrifugal Pneumatic valve (Centrifugal_Pneumatic_valve_Code.py) — STYLING TEMPLATE
- Capillary Burst Valve (Capillary_Burst_Valve_Code__4_.py) — Eq. 12, HIGH-PASS
- Capillary Burst Valve with metering (capillary_burst_valve_metering__2_.py)
- CP-DF Siphon Valve (cp_df_siphon_valve__17_.py) — Eq. 23, HIGH-PASS
- Isoradial Pneumatic Valve (Isoradial_pneuamtic_valve.py)
- Capillary Siphon Valve (referenced in handoff, LOW-PASS)

### 2.2 Monte Carlo Tolerance Analysis (Phase 2) — COMPLETE
Results from n=10,000 Latin Hypercube Sampling:

| Valve            | Eq. | Behaviour | μ (Hz)  | σ (Hz) | CV (%)  | 90% CI (Hz)    |
|------------------|-----|-----------|---------|--------|---------|----------------|
| Capillary Siphon | 19  | LOW-PASS  | 8.12    | 0.33   | 4.0     | [7.6, 8.7]     |
| Capillary Burst  | 12  | HIGH-PASS | 12.55   | 2.61   | 20.7    | [7.8, 16.3]    |
| CP-DF Siphon     | 23  | HIGH-PASS | 22.45   | 2.17   | 9.7     | [19.4, 26.3]   |

### 2.3 Sensitivity Analysis — COMPLETE
| Valve            | Most Sensitive      | 2nd               | 3rd              |
|------------------|--------------------|--------------------|------------------|
| CP-DF Siphon     | U₀ (r=-0.72)       | Z (r=+0.49)        | V_C (r=-0.42)    |
| Capillary Siphon | θ (r=-0.57)        | R (r=-0.48)        | d (r=-0.40)      |
| Capillary Burst  | θ (r=+0.93)        | D (r=-0.20)        | w (r=+0.11)      |

### 2.4 Existing Figures (in project files)
- capillary_burst_schematic.png/pdf — 3-panel RETAIN→THRESHOLD→BURST
- capillary_siphon_schematic.png/pdf — 3-panel OPEN→THRESHOLD→CLOSED
- cpdf_siphon_schematic.png/pdf — 3-panel RETAIN→DF DISSOLVE→RELEASE
- valve_comparison.png/pdf — All valves + frequency response curves
- physics_equations_summary.png/pdf
- monte_carlo_capillary_burst.png/pdf — Individual histogram
- monte_carlo_capillary_siphon.png/pdf
- monte_carlo_cpdf_siphon.png/pdf
- lod_valve_monte_carlo_20260228_220713.png/pdf — Combined analysis figure

### 2.5 LaTeX Paper — v2 COMPLETE (FYP_Paper_v2.tex)
25-page scaffold with:
- Title page, declaration, nomenclature, all properly formatted
- Theory section with all equations typeset (Eq. 3, 5, 6, 11, 12, 19, 23)
- Methodology section drafted
- Results section populated with all existing data tables and figures
- PGFPlots tolerance window diagram
- TODO stubs for remaining sections (Introduction, Discussion, Conclusions)
- Requires pgfplots package (used for tolerance window figure)

---

## 3. GAPS TO CLOSE (Priority-ranked)

### Assessment against project title:
- "Digital Twin" ✅ — Monte Carlo tolerance analysis demonstrates this
- "Design Optimization" ⚠️ — Tolerance ANALYSIS done, but no OPTIMIZATION yet
- "Maximisation of fluidic integration" ⚠️ — Normalised metrics not computed
- "Multiplexing multi-step, multi-reagent protocols" ⚠️ — No worked protocol example

### Current score vs title: ~60-65%. Target: ~90%.

---

## 4. THREE TASKS TO CLOSE THE GAPS

### TASK 1: Design Optimization Sweep (HIGHEST PRIORITY)
**Goal:** Demonstrate that the digital twin can optimize valve design by sweeping
key parameters and showing how ΔΩ changes.

**What to do:**
For the CP-DF siphon valve, run Monte Carlo at multiple values of:
(a) Compression chamber volume V_C: sweep from 50 nL to 500 nL (paper's Fig. 2a)
(b) Radial position R: sweep from 20 mm to 45 mm (paper's Fig. 2b)

For each sweep point, compute ΔΩ/2π (standard deviation in Hz).

**Expected result:** ΔΩ decreases with increasing V_C and increasing R (as shown
in Figures 2a and 2b of the Applied Sciences paper). This is because larger
structures reduce the relative impact of absolute manufacturing tolerances.

**Physics for CP-DF critical frequency (Eq. 23 from review paper):**
```
Ω² = p₀ · A · Z / (ρ · r̄ · Δr · V_C)
```
where:
- p₀ = 101325 Pa (atmospheric pressure)
- A = d · w (channel cross-section, use d=1mm, w=5mm from Table 2)
- Z = crest offset (default 10 mm)
- ρ = 1000 kg/m³
- r̄ = mean radial position ≈ R - Δr/2
- Δr = radial extent of liquid (computed from U₀, A₀, and geometry)
- V_C = compression chamber volume

For the sweep, at each V_C (or R) value:
1. Compute nominal Ω
2. Run Monte Carlo (n=5000 is fine for sweep, LHS)
3. Record σ(Ω)/2π as ΔΩ/2π in Hz

**Output figures needed:**
- Plot: ΔΩ/2π (Hz) vs V_C,0 (nL) — should look like paper's Figure 2a
- Plot: ΔΩ/2π (Hz) vs R (mm) — should look like paper's Figure 2b
- Mark the default operating point on each curve

**Tolerances to use (percentage of nominal):**
- ΔR: ±2%, Δd: ±5%, Δw: ±5%, ΔZ: ±3%
- ΔU₀: ±5%, ΔV_C: ±8%
- Δσ: ±2%, Δρ: ±1%

### TASK 2: Normalised Performance Metrics Table
**Goal:** Compute the paper's performance metrics for all three valve types.

**Metrics to compute (from the review paper):**

(a) **Normalised bandwidth** (Eq. 29):
```
ΔΩ̄ = ΔΩ / (ω_max - ω_min)
```
Use ω_min/2π = 5 Hz, ω_max/2π = 55 Hz (practical corridor).
So ΔΩ̄ = σ_Hz / (55 - 5) = σ_Hz / 50.

For the existing results:
- Cap. Siphon: 0.33/50 = 0.0066
- Cap. Burst: 2.61/50 = 0.0522
- CP-DF Siphon: 2.17/50 = 0.0434

(b) **Frequency band occupation** (Eq. 30) for M=4 (99.99% reliability):
```
Band = 2·M·ΔΩ/2π
```
- Cap. Siphon: 2×4×0.33 = 2.64 Hz
- Cap. Burst: 2×4×2.61 = 20.88 Hz
- CP-DF Siphon: 2×4×2.17 = 17.36 Hz

(c) **Maximum number of valves** in [5, 55] Hz corridor at M=4:
```
N = 50 / (2·M·ΔΩ/2π)
```
- Using Cap. Siphon: 50/2.64 ≈ 18 valves
- Using Cap. Burst: 50/20.88 ≈ 2 valves
- Using CP-DF Siphon: 50/17.36 ≈ 2-3 valves

**Output:** A formatted table (both as figure and CSV/LaTeX) comparing all three
valve types across these metrics. Similar to Table 1 of the review paper.

### TASK 3: Worked Multiplexed Assay Protocol
**Goal:** Design a concrete 3-step bioassay protocol using the three valve types,
with a spin frequency timeline diagram.

**Example protocol (based on ELISA-type sandwich assay):**

Step 1 — Sample loading & distribution (f = 3 Hz):
  - Capillary siphon OPEN (LOW-PASS, f < 8.1 Hz → releases sample)
  - Capillary burst CLOSED (HIGH-PASS, f < 12.5 Hz → retains reagent A)
  - CP-DF siphon CLOSED (HIGH-PASS, f < 22.4 Hz → retains reagent B)

Step 2 — Reagent A release (f = 15 Hz):
  - Capillary siphon CLOSED (f > 8.1 Hz → stops flow)
  - Capillary burst OPEN (f > 12.5 Hz → releases reagent A)
  - CP-DF siphon CLOSED (f < 22.4 Hz → still retains reagent B)

Step 3 — Reagent B release (f = 28 Hz):
  - Capillary siphon CLOSED
  - Capillary burst already triggered
  - CP-DF siphon OPEN (f > 22.4 Hz → releases reagent B via DF dissolution)

**Output figures needed:**
(a) Spin protocol timeline: ω(t)/2π vs time showing the three frequency plateaus
    with horizontal coloured bands showing which valves are open/closed at each step
(b) Updated tolerance window diagram showing the three operating frequencies
    as vertical lines overlaid on the tolerance bands, demonstrating they fall
    in safe zones

---

## 5. STYLING REQUIREMENTS

ALL outputs must follow the Centrifugal_Pneumatic_valve_Code.py styling template:

```python
COLORS = {
    'bg': '#1a1a2e',           # Dark navy background
    'panel': '#16213e',         # Slightly lighter panel
    'accent1': '#0f3460',       # Deep blue accent
    'accent2': '#e94560',       # Coral/red accent
    'text': '#eee',             # Light text
    'grid': '#ffffff22',        # Subtle grid
    'liquid': '#3498db',        # Water blue
    'gas': '#a8e6cf',           # Mint green
    'wall': '#2c3e50',          # Dark gray
    'highlight': '#f39c12',     # Orange highlight
    'positive': '#2ecc71',      # Green
    'negative': '#e74c3c',      # Red
}
```

For the LaTeX-friendly figures (to go in the paper), use a CLEAN white-background
style matching the existing schematics:
- siphonpurple: #9b59b6 (capillary siphon)
- burstred: #e74c3c (capillary burst)
- cpdfgreen: #27ae60 (CP-DF siphon)

---

## 6. PHYSICS REFERENCE (KEY EQUATIONS)

### Centrifugal pressure (Eq. 3):
p_ω = ρ · r̄ · Δr · ω²

### Pneumatic pressure (Eq. 5):
p_V = p₀ · V₀/V

### Capillary pressure (Eq. 6/28):
p_Θ = 4σ·cos(Θ) / D_h

### Critical frequencies:
- Capillary Burst (Eq. 12):   Ω² = -4σ·cos(Θ) / (ρ·r̄·Δr·D)
- Capillary Siphon (Eq. 19):  Ω² = 4σ·cos(Θ) / (ρ·r̄·Δr·D_h)
- CP-DF Siphon (Eq. 23):      Ω² = p₀·A·Z / (ρ·r̄·Δr·V_C)

### Gaussian error propagation (Eq. 11):
ΔΩ = √( Σ_k (∂Ω/∂γ_k · Δγ_k)² )

### Operational robustness:
P_M = erf(M/√2)
For M=4: P_M ≈ 99.99%
Frequency band per valve: 2·M·ΔΩ

### Normalised bandwidth (Eq. 9/29):
ΔΩ̄ = ΔΩ / (ω_max - ω_min)

---

## 7. DEFAULT PARAMETERS (Table 2 of review paper)

```python
# Common constants
RHO = 1000.0       # kg/m³ water density
P_ATM = 101325.0   # Pa atmospheric pressure
SIGMA = 0.072      # N/m surface tension
ETA = 1.0e-3       # Pa·s dynamic viscosity

# CP-DF Siphon defaults
R = 30e-3           # m, radial position
Z = 10e-3           # m, crest offset
d = 1e-3            # m, channel depth (inlet)
w = 5e-3            # m, channel width
A = d * w           # m², channel cross-section
V_C = 200e-12       # m³ (200 nL), compression chamber
U_0 = 100e-12       # m³ (100 nL), loaded volume

# Capillary Burst defaults
D_constriction = 200e-6  # m, constriction diameter
theta_burst = 120        # degrees (hydrophobic)

# Capillary Siphon defaults
d_siphon = 500e-6   # m, channel depth
w_siphon = 800e-6   # m, channel width
D_h = 2*d_siphon*w_siphon/(d_siphon+w_siphon)  # ~615 µm hydraulic diameter
theta_siphon = 30   # degrees (hydrophilic)

# Tolerances (as fractions)
TOL = {
    'R': 0.02, 'Z': 0.03, 'd': 0.05, 'w': 0.05,
    'D': 0.10, 'theta': 0.05, 'V_C': 0.08,
    'U_0': 0.05, 'sigma': 0.02, 'rho': 0.01
}
```

---

## 8. OUTPUT FILE REQUIREMENTS

All figures should be saved in BOTH PNG (300 DPI) and PDF (vector) formats.

Filename conventions:
- optimization_sweep_VC.png/pdf     — ΔΩ vs V_C sweep
- optimization_sweep_R.png/pdf      — ΔΩ vs R sweep
- performance_metrics_table.png/pdf — Normalised metrics comparison
- assay_protocol_timeline.png/pdf   — ω(t) spin protocol diagram
- tolerance_windows_protocol.png/pdf — Updated tolerance windows with protocol

---

## 9. LATEX INTEGRATION

The paper is FYP_Paper_v2.tex. New results should slot into:
- §4.2 (after existing Monte Carlo results) or new subsections:
  - §4.6 Design Optimization (Task 1 figures)
  - §4.5 Performance Metrics Comparison (Task 2 table)
  - §4.7 Worked Multiplexed Assay Protocol (Task 3 diagram)

The LaTeX already has colour definitions for PGFPlots:
```latex
\definecolor{siphonpurple}{HTML}{9b59b6}
\definecolor{burstred}{HTML}{e74c3c}
\definecolor{cpdfgreen}{HTML}{27ae60}
```

---

## 10. VERIFICATION CHECKLIST

After implementation, verify:
- [ ] ΔΩ/2π decreases with increasing V_C (consistent with paper Fig. 2a)
- [ ] ΔΩ/2π decreases with increasing R (consistent with paper Fig. 2b)
- [ ] Normalised bandwidth ΔΩ̄ values are in range 0.01–0.05
- [ ] For M=4, cap. siphon allows ~18 valves, CP-DF allows ~2-3 valves
- [ ] Assay protocol frequencies fall in safe zones between tolerance windows
- [ ] All figures use consistent colour scheme
- [ ] PNG at 300 DPI, PDF vector versions for all outputs
