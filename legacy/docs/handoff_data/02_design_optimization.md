# Design Optimization Sweep Data

**Purpose:** Demonstrate digital twin can optimize valve design
**Method:** Monte Carlo (n=5000) at each sweep point

---

## V_C Sweep (Compression Chamber Volume)

Sweeping V_C from 50 nL to 500 nL for CP-DF Siphon valve.

**Key Finding:** ΔΩ DECREASES with increasing V_C (larger structures = lower relative tolerance)

| V_C (nL) | f_nominal (Hz) | ΔΩ/2π (Hz) |
|----------|----------------|------------|
| 50 | 44.27 | 4.28 |
| 74 | 36.47 | 3.53 |
| 97 | 31.72 | 3.14 |
| 121 | 28.45 | 2.80 |
| 145 | 26.02 | 2.52 |
| 168 | 24.12 | 2.40 |
| 192 | 22.58 | 2.18 |
| 216 | 21.31 | 2.07 |
| 240 | 20.23 | 1.99 |
| 263 | 19.30 | 1.89 |
| 287 | 18.48 | 1.82 |
| 311 | 17.76 | 1.76 |
| 334 | 17.12 | 1.69 |
| 358 | 16.55 | 1.59 |
| 382 | 16.02 | 1.54 |
| 405 | 15.55 | 1.54 |
| 429 | 15.11 | 1.46 |
| 453 | 14.71 | 1.45 |
| 476 | 14.34 | 1.41 |
| 500 | 14.00 | 1.36 |

**Default operating point:** V_C = 200 nL, ΔΩ = 2.18 Hz

---

## R Sweep (Radial Position)

Sweeping R from 20 mm to 45 mm for CP-DF Siphon valve.

**Key Finding:** ΔΩ DECREASES with increasing R (larger radius = reduced relative impact)

| R (mm) | f_nominal (Hz) | ΔΩ/2π (Hz) |
|--------|----------------|------------|
| 20.0 | 34.64 | 3.15 |
| 21.3 | 31.74 | 2.91 |
| 22.6 | 29.47 | 2.74 |
| 23.9 | 27.63 | 2.61 |
| 25.3 | 26.09 | 2.49 |
| 26.6 | 24.78 | 2.37 |
| 27.9 | 23.66 | 2.33 |
| 29.2 | 22.67 | 2.23 |
| 30.5 | 21.80 | 2.14 |
| 31.8 | 21.02 | 2.09 |
| 33.2 | 20.32 | 2.01 |
| 34.5 | 19.68 | 1.96 |
| 35.8 | 19.10 | 1.91 |
| 37.1 | 18.57 | 1.86 |
| 38.4 | 18.08 | 1.82 |
| 39.7 | 17.63 | 1.77 |
| 41.1 | 17.21 | 1.73 |
| 42.4 | 16.82 | 1.70 |
| 43.7 | 16.45 | 1.65 |
| 45.0 | 16.11 | 1.66 |

**Default operating point:** R = 30 mm, ΔΩ = 2.14 Hz

---

## Optimization Insights

1. **Increasing V_C from 50→500 nL** reduces ΔΩ by 68% (4.28→1.36 Hz)
2. **Increasing R from 20→45 mm** reduces ΔΩ by 47% (3.15→1.66 Hz)
3. These trends match Figures 2a and 2b in the Applied Sciences paper
