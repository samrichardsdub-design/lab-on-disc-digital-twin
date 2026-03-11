# Multiplexed Bioassay Protocol

**Example:** 3-Step ELISA-type Sandwich Assay
**Demonstrates:** HIGH-PASS and LOW-PASS valve coordination

---

## Protocol Summary

| Step | Name | Freq (Hz) | Duration | Cap. Siphon | Cap. Burst | CP-DF |
|------|------|-----------|----------|-------------|------------|-------|
| 1 | Sample Loading | 3 | 60s | **OPEN** | CLOSED | CLOSED |
| 2 | Reagent A Release | 15 | 45s | CLOSED | **OPEN** | CLOSED |
| 3 | Reagent B Release | 28 | 45s | CLOSED | TRIGGERED | **OPEN** |

---

## Detailed Step Descriptions

### Step 1: Sample Loading (f = 3 Hz, 60 seconds)
- **Capillary Siphon:** OPEN (LOW-PASS: f < 8.1 Hz → capillary primes siphon)
- **Capillary Burst:** CLOSED (HIGH-PASS: f < 12.5 Hz → barrier holds)
- **CP-DF Siphon:** CLOSED (HIGH-PASS: f < 22.4 Hz → DF intact)
- **Action:** Sample is loaded and distributed to detection chambers

### Step 2: Reagent A Release (f = 15 Hz, 45 seconds)
- **Capillary Siphon:** CLOSED (LOW-PASS: f > 8.1 Hz → centrifugal wins)
- **Capillary Burst:** OPEN (HIGH-PASS: f > 12.5 Hz → barrier bursts)
- **CP-DF Siphon:** CLOSED (HIGH-PASS: f < 22.4 Hz → still retained)
- **Action:** Detection antibody released and incubated with sample

### Step 3: Reagent B Release (f = 28 Hz, 45 seconds)
- **Capillary Siphon:** CLOSED
- **Capillary Burst:** TRIGGERED (already opened)
- **CP-DF Siphon:** OPEN (HIGH-PASS: f > 22.4 Hz → DF dissolves)
- **Action:** Substrate released for colorimetric detection

---

## Safety Verification

### Protocol frequencies vs tolerance windows:

| Step | Freq | Cap. Siphon [7.6-8.7] | Cap. Burst [7.8-16.3] | CP-DF [19.4-26.3] |
|------|------|----------------------|----------------------|-------------------|
| 1 | 3 Hz | ✓ Below (OPEN) | ✓ Below (CLOSED) | ✓ Below (CLOSED) |
| 2 | 15 Hz | ✓ Above (CLOSED) | Inside (TRIGGERS) | ✓ Below (CLOSED) |
| 3 | 28 Hz | ✓ Above (CLOSED) | — | ✓ Above (OPEN) |

### Gap Analysis:
- Gap between Step 1 (3 Hz) and Cap. Siphon window (7.6 Hz): **4.6 Hz** ✓
- Gap between Cap. Burst window (16.3 Hz) and CP-DF window (19.4 Hz): **3.1 Hz** ✓
- Step 3 (28 Hz) safely above CP-DF window (26.3 Hz): **1.7 Hz margin** ✓

---

## Spin Protocol Timeline

```
Frequency (Hz)
    ^
 30 |                                    _______________
    |                                   |               |
 25 |                                   |   Step 3     |
    |                                   |   (28 Hz)    |
 20 |           ----------------        |               |
    |          |                |       |               |
 15 |          |   Step 2       |.......|               |
    |          |   (15 Hz)      |       |               |
 10 |----------|                |       |               |
    ||        ||                |       |               |
  5 ||Step 1 ||                 |       |               |
    ||(3 Hz) ||                 |       |               |
  0 +----+----+----+----+----+----+----+----+----+----+--> Time (s)
    0   20   40   60   80  100  120  140  160  180
```
