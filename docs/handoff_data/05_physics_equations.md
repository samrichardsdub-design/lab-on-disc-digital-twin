# Physics Equations Reference

**Source:** Ducree 2021, Microsystems & Nanoengineering 7:104

---

## Fundamental Pressures

### Centrifugal Pressure (Eq. 3)
```
p_ω = ρ · r̄ · Δr · ω²
```
- ρ = liquid density (1000 kg/m³ for water)
- r̄ = mean radial position (m)
- Δr = radial extent of liquid (m)
- ω = angular velocity (rad/s)

### Capillary Pressure (Eq. 6)
```
p_Θ = 4σ·cos(Θ) / D_h
```
- σ = surface tension (0.072 N/m for water-air)
- Θ = contact angle (degrees)
- D_h = hydraulic diameter = 2dw/(d+w)

### Pneumatic Pressure (Eq. 5)
```
p_V = p₀ · V₀/V
```
- p₀ = initial pressure (101325 Pa)
- V₀ = initial gas volume
- V = compressed gas volume

---

## Critical Frequency Equations

### Capillary Siphon (Eq. 19) — LOW-PASS
```
Ω² = 4σ·cos(Θ) / (ρ·r̄·Δr·D_h)
```
- **Sign:** POSITIVE cos(Θ) because Θ < 90° (hydrophilic)
- **Behavior:** Opens when ω < Ω (capillary primes siphon)

**Default parameters:**
- R = 30 mm, Z = 10 mm
- d = 500 μm, w = 800 μm → D_h = 615 μm
- Θ = 30° (hydrophilic)
- **f_crit = 8.1 Hz**

### Capillary Burst (Eq. 12) — HIGH-PASS
```
Ω² = -4σ·cos(Θ) / (ρ·r̄·Δr·D)
```
- **Sign:** NEGATIVE cos(Θ) because Θ > 90° (hydrophobic)
- For Θ = 120°: cos(120°) = -0.5, so -cos(Θ) = +0.5
- **Behavior:** Opens when ω > Ω (centrifugal overcomes barrier)

**Default parameters:**
- R_inlet = 25 mm, R_constriction = 30 mm
- D = 200 μm (constriction diameter)
- Θ = 120° (hydrophobic, e.g., Teflon)
- **f_crit ≈ 12.5 Hz**

### CP-DF Siphon (Eq. 23) — HIGH-PASS
```
Ω² = p₀·A·Z / (ρ·r̄·Δr·V_C)
```
- A = siphon channel cross-section (d × w)
- Z = siphon crest height
- V_C = compression chamber volume
- **Behavior:** Opens when ω > Ω (DF dissolves, gas escapes)

**Default parameters:**
- R = 30 mm, Z = 10 mm
- V_C = 200 nL
- A = 0.5 × 0.8 = 0.4 mm²
- **f_crit = 22 Hz**

---

## Error Propagation (Eq. 11)
```
ΔΩ = √( Σ_k (∂Ω/∂γ_k · Δγ_k)² )
```
Monte Carlo simulation provides ΔΩ directly without analytical derivatives.

---

## Operational Reliability

### Reliability Factor M
```
P_M = erf(M/√2)
```
| M | P_M |
|---|-----|
| 1 | 68.3% |
| 2 | 95.4% |
| 3 | 99.7% |
| 4 | 99.99% |

### Frequency Band per Valve (Eq. 30)
```
Band = 2·M·ΔΩ/2π
```

### Maximum Valves in Corridor
```
N = (f_max - f_min) / Band
```

---

## Physical Constants (Table 2)

| Constant | Symbol | Value | Unit |
|----------|--------|-------|------|
| Water density | ρ | 1000 | kg/m³ |
| Atmospheric pressure | p₀ | 101325 | Pa |
| Surface tension (water-air) | σ | 0.072 | N/m |
| Dynamic viscosity | η | 1.0×10⁻³ | Pa·s |
