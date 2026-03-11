# Normalised Performance Metrics

**Based on:** Ducree 2021, Eq. 29-30
**Reliability:** M=4 for 99.99% (P_M = erf(4/√2) ≈ 0.9999)
**Frequency corridor:** [5, 55] Hz (50 Hz bandwidth)

---

## Metrics Definitions

1. **Normalised Bandwidth (Eq. 29):**
   ```
   ΔΩ̄ = σ / (f_max - f_min) = σ / 50
   ```

2. **Frequency Band Occupation (Eq. 30):**
   ```
   Band = 2 × M × σ = 2 × 4 × σ = 8σ
   ```

3. **Maximum Number of Valves:**
   ```
   N_max = 50 / (2 × M × σ) = 50 / (8σ)
   ```

---

## Results Table

| Metric | Cap. Siphon | Cap. Burst | CP-DF | Unit |
|--------|-------------|------------|-------|------|
| **Equation** | 19 | 12 | 23 | — |
| **Behavior** | LOW-PASS | HIGH-PASS | HIGH-PASS | — |
| f_c (mean) | 8.12 | 12.55 | 22.45 | Hz |
| σ (std dev) | 0.33 | 2.61 | 2.17 | Hz |
| CV | 4.0 | 20.7 | 9.7 | % |
| **ΔΩ̄ (normalised)** | 0.0066 | 0.0522 | 0.0434 | — |
| **Band (M=4)** | 2.64 | 20.88 | 17.36 | Hz |
| **Max Valves** | **19** | 2 | 3 | — |

---

## Key Findings

1. **Capillary Siphon is the most precise valve:**
   - Lowest CV (4.0%)
   - Smallest band occupation (2.64 Hz)
   - Allows **19 valves** in the frequency corridor

2. **Capillary Burst has highest variability:**
   - CV = 20.7% (dominated by contact angle sensitivity, r=+0.93)
   - Only allows 2 valves in corridor

3. **For multiplexed protocols:**
   - Use Capillary Siphon for tight sequencing
   - CP-DF Siphon provides intermediate precision (3 valves)
   - Capillary Burst should be used sparingly

---

## Frequency Corridor Allocation

```
[5 Hz]                                                    [55 Hz]
  |                                                          |
  |  Cap.Siphon  |         |   CP-DF   |                    |
  |   (2.64 Hz)  |         | (17.36 Hz)|                    |
  |______________|         |___________|                    |
       8.1 Hz                  22.4 Hz

  With 50 Hz corridor and M=4:
  - Can fit 19 × Capillary Siphon valves
  - Can fit 3 × CP-DF Siphon valves
  - Can fit 2 × Capillary Burst valves
```
