# Monte Carlo Simulation Results

**Method:** Latin Hypercube Sampling, n=10,000 iterations
**Source:** cpdf_monte_carlo_validation.py

---

## Summary Table

| Valve | Eq. | Behavior | f_nominal (Hz) | f_mean (Hz) | σ (Hz) | CV (%) | 90% CI (Hz) |
|-------|-----|----------|----------------|-------------|--------|--------|-------------|
| Capillary Siphon | 19 | LOW-PASS | 8.11 | 8.12 | 0.33 | 4.0 | [7.6, 8.7] |
| Capillary Burst | 12 | HIGH-PASS | 12.76 | 12.55 | 2.61 | 20.7 | [7.8, 16.3] |
| CP-DF Siphon | 23 | HIGH-PASS | 22.13 | 22.45 | 2.17 | 9.7 | [19.4, 26.3] |

---

## Paper Validation

| Valve | Calculated | Paper Target | Error |
|-------|------------|--------------|-------|
| Capillary Siphon | 8.11 Hz | 8.1 Hz | 0.15% ✓ |
| CP-DF Siphon | 22.13 Hz | 22 Hz | 0.61% ✓ |

---

## Sensitivity Analysis (Correlation Coefficients)

### CP-DF Siphon
| Rank | Parameter | r | Interpretation |
|------|-----------|---|----------------|
| 1 | U₀ (inlet volume) | -0.716 | More liquid → lower f_crit |
| 2 | Z (siphon height) | +0.490 | Taller siphon → higher f_crit |
| 3 | V_C (chamber) | -0.416 | Larger chamber → lower f_crit |

### Capillary Siphon
| Rank | Parameter | r | Interpretation |
|------|-----------|---|----------------|
| 1 | θ (contact angle) | -0.568 | Higher angle → lower f_crit |
| 2 | R (radial position) | -0.477 | Further out → lower f_crit |
| 3 | d (channel depth) | -0.402 | Deeper → lower f_crit |

### Capillary Burst
| Rank | Parameter | r | Interpretation |
|------|-----------|---|----------------|
| 1 | θ (contact angle) | +0.925 | Higher angle → higher f_crit |
| 2 | D (constriction) | -0.202 | Larger opening → lower f_crit |
| 3 | w (inlet width) | +0.112 | Wider → slightly higher f_crit |

---

## Manufacturing Tolerances Used

| Parameter | Symbol | Tolerance | Notes |
|-----------|--------|-----------|-------|
| Radial position | R | ±2% | Positioning accuracy |
| Siphon height | Z | ±3% | Channel depth variation |
| Channel depth | d | ±5% | Photolithography |
| Channel width | w | ±5% | Photolithography |
| Constriction diameter | D | ±8% | Critical dimension |
| Contact angle | θ | ±5% | Surface treatment |
| Compression chamber | V_C | ±8% | Volume tolerance |
| Inlet volume | U₀ | ±5% | Pipetting accuracy |
| Surface tension | σ | ±2% | Temperature variation |
| Liquid density | ρ | ±1% | Sample variation |
