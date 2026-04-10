# TASK 2 (REVISED): Hybrid Valve Monte Carlo — Two Models

## Project Context

Samuel Richards (A19376533), DCU FYP, supervised by Prof. Jens Ducrée.
Reference: Ducrée 2021, Microsystems & Nanoengineering 7:104

This is a NOVEL valve concept not present in the literature. We combine CP-DF siphon retention (pneumatic barrier, Eq. 23) with a hydrophobic capillary constriction (Eq. 12) to create a dual-barrier valve. We test TWO combination models to see which genuinely reduces manufacturing tolerance.

---

## Physics

### Barrier 1: Pneumatic (CP-DF, Eq. 23)

```
Ω_pneumatic² = p₀ · A · Z / (ρ · r̄ · Δr · V_C)
```

### Barrier 2: Capillary (Burst, Eq. 12)

```
p_capillary = -4σ·cos(Θ) / D
```

Note: For Θ > 90°, cos(Θ) < 0, so p_capillary is positive (resists outward flow).

### Model A — "Max" model (naive)

The valve opens when BOTH barriers are independently overcome:
```
f_crit = max(f_pneumatic, f_capillary)
```
This assumes the barriers are in series — whichever demands the higher frequency sets the threshold.

### Model B — "Additive" model (physically coupled)

The liquid must overcome BOTH pressures simultaneously. The total counter-pressure is:
```
p_total = p_pneumatic + p_capillary
```

At critical frequency, centrifugal pressure equals the combined counter-pressure:
```
ρ · r̄ · Δr · ω² = (p₀ · A · Z / V_C) + (4σ · |cos(Θ)| / D)
```

Solving for ω:
```
ω² = [p₀ · A · Z / V_C + 4σ · |cos(Θ)| / D] / (ρ · r̄ · Δr)
f_crit = sqrt(ω²) / (2π)
```

This is the more physically realistic model: a hydrophobic constriction placed at the DF location means the liquid must push against compressed gas AND the capillary barrier to reach and dissolve the membrane.

The key insight is that V_C tolerance only perturbs the first term, and Θ/D tolerance only perturbs the second term. Neither parameter controls the full critical frequency, which should reduce CV.

---

## Parameters

### Base geometry (same as existing CP-DF code)

```python
R = 30e-3        # m, radial position
Z = 10e-3        # m, siphon crest height
V_C = 200e-9     # m³, compression chamber (200 nL)
U0 = 100e-9      # m³, inlet volume (100 nL)
d = 0.5e-3       # m, siphon depth
w = 0.8e-3       # m, siphon width
A = d * w        # m², siphon cross-section
d0 = 1.0e-3      # m, inlet depth
w0 = 5.0e-3      # m, inlet width
A0 = d0 * w0     # m², inlet cross-section
L_iso = 15e-3    # m, isoradial length
U_iso = d0 * 1e-3 * L_iso  # m³ (NOTE: use d0 * 1e-3 * L_iso, NOT d*w*L_iso)
P0 = 101325      # Pa
rho = 1000        # kg/m³
sigma = 0.072     # N/m
```

### Capillary constriction parameters (at DF location)

```python
D_constriction = 200e-6   # m, constriction diameter (200 μm)
Theta = 110               # degrees, mildly hydrophobic
```

### Radial positions (computed from volume continuity)

```python
r_front = R - Z                                    # meniscus at crest = 20 mm
r0 = R - (U0 - U_iso - A * Z) / A0                # rear meniscus
r_bar = 0.5 * (r_front + r0)                       # mean position
delta_r = r_front - r0                              # liquid extent
```

IMPORTANT: r̄ and Δr are the SAME for all three cases (CP-DF alone, hybrid max, hybrid additive) because the liquid distribution is determined by the same geometry.

---

## Monte Carlo Setup

n = 10,000 samples, Latin Hypercube Sampling

### Tolerances

| Parameter | Symbol | Tolerance | Affects |
|-----------|--------|-----------|---------|
| R | Radial position | ±2% | Both barriers (via r̄, Δr) |
| Z | Siphon height | ±3% | Both barriers (via r̄, Δr) |
| d | Siphon depth | ±5% | Both barriers (via A, r̄, Δr) |
| w | Siphon width | ±5% | Both barriers (via A, r̄, Δr) |
| V_C | Chamber volume | ±8% | Pneumatic ONLY |
| U₀ | Inlet volume | ±5% | Both barriers (via r̄, Δr) |
| ρ | Density | ±1% | Both barriers |
| σ | Surface tension | ±2% | Capillary ONLY |
| D | Constriction diameter | ±8% | Capillary ONLY |
| Θ | Contact angle | ±5% | Capillary ONLY |

Key point: For each Monte Carlo sample, draw ONE set of shared parameters (R, Z, d, w, U₀, ρ) and apply them to both barriers. Then draw V_C perturbation for pneumatic only, and σ, D, Θ perturbations for capillary only. This correctly models the independent tolerance sources.

---

## What to compute

### Four cases:

1. **CP-DF alone** (Eq. 23 only) — baseline
   ```python
   omega_sq = P0 * A * Z / (rho * r_bar * delta_r * V_C)
   f_crit = sqrt(omega_sq) / (2*pi)
   ```

2. **Capillary alone** (Eq. 12 only, using same r̄ and Δr)
   ```python
   omega_sq = -4 * sigma * cos(Theta) / (rho * r_bar * delta_r * D)
   f_crit = sqrt(omega_sq) / (2*pi)
   ```

3. **Hybrid MAX**: `f_crit = max(f_pneumatic, f_capillary)`

4. **Hybrid ADDITIVE**:
   ```python
   p_pneumatic = P0 * A * Z / V_C
   p_capillary = -4 * sigma * cos(Theta) / D    # positive for Theta > 90°
   p_total = p_pneumatic + p_capillary
   omega_sq = p_total / (rho * r_bar * delta_r)
   f_crit = sqrt(omega_sq) / (2*pi)
   ```

For each case, compute: mean, std dev (σ), CV (%), 90% confidence interval [5th, 95th percentile].

---

## IMPORTANT: Tuning for comparable barriers

Before running the full MC, compute the NOMINAL f_crit for both barriers separately and print them.

If they are very different (e.g., pneumatic = 22 Hz, capillary = 8 Hz), the max() model will just return the pneumatic every time, giving a null result.

For the additive model this matters less (both always contribute), but for comparison purposes it's useful to have them in the same ballpark.

With Θ = 110° and D = 200 μm:
```python
p_cap = -4 * 0.072 * cos(radians(110)) / 200e-6
# cos(110°) = -0.342
# p_cap = -4 * 0.072 * (-0.342) / 200e-6 = 492.5 Pa
```

The pneumatic pressure at critical frequency is:
```python
p_pneu = P0 * A * Z / V_C = 101325 * 4e-7 * 10e-3 / 200e-9 = 2026.5 Pa
```

So the capillary contribution is about 20% of the pneumatic. That's reasonable — it won't dominate but it will contribute meaningfully to the additive model.

If you want them closer in magnitude, increase Θ toward 120° or decrease D toward 100 μm. But 110°/200μm is fine — we WANT the pneumatic to still be the primary barrier, with capillary as a secondary reinforcement.

---

## Output: ONE figure

**`hybrid_valve_monte_carlo.png`**

Layout: 2 rows × 2 columns, figsize=(14, 10)

### Top-left: Overlaid histograms (ALL 4 cases)

- CP-DF alone (blue)
- Capillary alone (red)
- Hybrid MAX (orange)
- Hybrid ADDITIVE (green)
- Vertical dashed lines for means
- Legend with name AND CV for each
- 50 bins, alpha=0.4 transparency
- x-axis: "Critical Frequency (Hz)"

### Top-right: CV comparison bar chart

- 4 bars: CP-DF alone, Cap. alone, Hybrid MAX, Hybrid ADDITIVE
- Colour-matched to histograms
- Annotate percentage change vs CP-DF baseline on each bar
- y-axis: "CV (%)"
- Horizontal dashed line at CP-DF CV for reference

### Bottom-left: Sensitivity tornado for ADDITIVE hybrid

- Pearson correlation between each of the 10 parameters and f_crit
- Sorted by |r|
- Colour: blue for positive correlation, red for negative
- Show r² values
- This should show that NO single parameter dominates (that's the whole point)

### Bottom-right: Tolerance windows comparison

- Horizontal bars showing 90% CI for each of the 4 cases
- Stacked vertically: CP-DF alone, Cap. alone, Hybrid MAX, Hybrid ADDITIVE
- Mark the mean with a vertical line inside each bar
- x-axis: "Critical Frequency (Hz)"
- This visually shows whether the additive hybrid has a tighter window

---

## Also save

- `hybrid_valve_results.csv` with columns: `case, mean_Hz, std_Hz, CV_percent, CI_5th_Hz, CI_95th_Hz`
- Print a clear summary table comparing all 4 cases
- Print the nominal f_crit for each barrier separately (before MC) for verification
- Print: "Additive hybrid CV reduction vs CP-DF alone: X%"

---

## What we expect to find

1. **CP-DF alone**: CV ≈ 9.7%, σ ≈ 2.17 Hz (matches existing results)
2. **Capillary alone**: HIGH CV (contact angle dominates, similar to burst valve)
3. **Hybrid MAX**: CV similar to or slightly worse than CP-DF alone (because max just picks the higher value — if pneumatic dominates, you just get CP-DF noise)
4. **Hybrid ADDITIVE**: LOWER CV than CP-DF alone, because:
   - The pneumatic term contributes ~80% of the total counter-pressure
   - The capillary term contributes ~20%
   - V_C perturbations only affect the 80%
   - Θ/D perturbations only affect the 20%
   - No single parameter controls the full f_crit
   - This is the "portfolio diversification" effect

If the additive model shows reduced CV, that's the headline result: "physically coupling two independent retention mechanisms reduces manufacturing sensitivity."

If it doesn't (e.g., the shared parameters R, Z, d, w dominate everything), report that honestly. It's still a valid engineering finding.

---

## Style

- White background, 300 DPI, figsize=(14, 10)
- Publication quality
- bbox_inches='tight'
- Consistent colours across all 4 subplots
- Title: "Novel Hybrid Valve: CP-DF + Capillary Dual Barrier\nMonte Carlo Comparison of Combination Models (n=10,000, LHS)"
