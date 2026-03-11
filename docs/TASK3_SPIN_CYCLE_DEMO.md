# TASK 3: Multiplexed Spin Cycle Animation — 3-Step ELISA Protocol

## What this is

Build a single Python matplotlib application that shows all three Lab-on-a-Disc valve types operating simultaneously during a 3-step ELISA bioassay protocol. The user watches the disc spin frequency ramp through three stages, and sees each valve respond in real time — capillary siphon priming at low speed, capillary burst firing at medium speed, CP-DF siphon releasing at high speed.

This is Sam's (DCU FYP) presentation demo. It needs to run on his laptop with a single `python3 spin_cycle_demo.py` command.

## CRITICAL: You have three existing valve codes to work from

The three valve codes are attached to this conversation. They contain ALL the physics functions and schematic drawing functions you need. DO NOT rewrite the physics — import or copy the key functions directly.

### File 1: `capillary_siphon_continuous_FINAL.py`
- **Geometry**: `@dataclass class Geometry` with R=30mm, Z=10mm, d=0.5mm, w=0.8mm, d0=1mm, w0=5mm, theta=30°
- **Physics**: `calc_critical_frequency(g, U0)` → returns f_crit in Hz (Eq. 19, ~8.1 Hz)
- **State calc**: `calc_meniscus_positions(g, U0, freq, f_crit)` → returns (r0, r1, h_inlet_frac, meniscus_pos)
- **Schematic**: The `update(self, freq)` method in class `ContinuousSiphonViewer` draws the full siphon schematic on a given axes. The drawing code starts at approximately line 216.
- **Behaviour**: LOW-PASS. OPEN below f_crit (~8.1 Hz), CLOSED above.
- **Key visual**: Liquid fills the siphon channel at low frequency. Above f_crit, meniscus drops back.
- **COLORS**: liquid='#3498db', wall='#2c3e50', headspace='#f8f9fa', gas_light='#a8e6cf', crest='#9b59b6', meniscus='#e74c3c'

### File 2: `capillary_burst_valve_polished.py`
- **Physics**: `critical_frequency(r_mean, delta_r, diameter, contact_angle_deg, rho, sigma)` → Eq. 12
- **Model**: `compute_model(r_inlet, r_constriction, inlet_width, constriction_diameter, contact_angle_deg, liquid_volume, ...)` → returns dict with 'freqs', 'burst_arr', 'p_cf_arr', 'p_cap_arr', 'f_crit', etc.
- **Default params**: r_inlet=0.025, r_constriction=0.03, inlet_width=800e-6, constriction_diameter=200e-6, contact_angle=120°, liquid_volume=10e-9
- **Schematic**: `plot_schematic(ax, model, idx, metering_data=None)` — draws the burst valve with inlet, hydrophobic constriction (red), and outlet chamber
- **Behaviour**: HIGH-PASS. CLOSED below f_crit (~12.6 Hz), BURSTS above. Irreversible once triggered.
- **Key visual**: Liquid sits above red constriction. At burst, liquid flows through to outlet (turns green).
- **COLORS**: liquid='#3498db', wall='#2c3e50', constriction='#e74c3c', outlet='#a8e6cf', metered='#2ecc71'

### File 3: `cp_df_siphon_valve_polished.py`
- **Physics**: `calc_critical_freq(R, Z, V_C, U0)` → Eq. 23, ~22 Hz
- **Model**: `compute_model(R, Z, V_C, U0, f_max=50, n=200)` → returns dict with 'freqs', 'f_crit', 'p_cf', 'p_V', 'r_men', 'r_rear', 'V_ratio', 'state', etc.
- **Default params**: R=30e-3, Z=10e-3, V_C=200e-9, U0=100e-9 (module-level constants)
- **Schematic**: `plot_pneumatic_cell(ax, model, idx, animation_state=None)` — draws the CP-DF siphon with inlet reservoir, isoradial channel, inbound siphon, DF membrane, compression chamber (green gas pocket), and outlet
- **Behaviour**: HIGH-PASS. RETAINS below f_crit (~22 Hz). At f_crit, meniscus reaches crest, DF dissolves, liquid releases.
- **Key visual**: Gas pocket compresses (darkens) as frequency increases. At crest, DF dissolves and liquid flows to outlet.
- **COLORS**: liquid='#3498db', wall='#2c3e50', gas_light='#a8e6cf', gas_dark='#1c5f1c', channel='#fff9c4'

---

## The ELISA Protocol (from the verified paper)

| Step | Action | Frequency | Duration | Cap. Siphon | Cap. Burst | CP-DF |
|------|--------|-----------|----------|-------------|------------|-------|
| 1 | Sample loading | 3 Hz | 60 s | **OPEN** | CLOSED | CLOSED |
| Ramp | — | 3→15 Hz | 5 s | Closing | Opening | CLOSED |
| 2 | Reagent A release | 15 Hz | 45 s | CLOSED | **OPEN** | CLOSED |
| Ramp | — | 15→28 Hz | 5 s | CLOSED | (triggered) | Opening |
| 3 | Reagent B release | 28 Hz | 45 s | CLOSED | (triggered) | **OPEN** |

Total duration: ~160 seconds

---

## Layout

```
┌─────────────────────────────────────────────────────────┐
│                   TITLE BAR                             │
│  "Lab-on-a-Disc: 3-Step ELISA Spin Protocol"           │
│  Current: Step 1 — Sample Loading (3 Hz)      [▶ PLAY] │
├───────────────┬───────────────┬──────────────────────────┤
│               │               │                          │
│  Capillary    │  Capillary    │  CP-DF Siphon           │
│  Siphon       │  Burst        │  Valve                  │
│  (LOW-PASS)   │  (HIGH-PASS)  │  (HIGH-PASS)            │
│               │               │                          │
│  Eq. 19       │  Eq. 12       │  Eq. 23                 │
│  f_c = 8.1 Hz │  f_c = 12.6 Hz│  f_c = 22.4 Hz         │
│               │               │                          │
│  ┌─────────┐  │  ┌─────────┐  │  ┌─────────────────┐   │
│  │schematic│  │  │schematic│  │  │   schematic      │   │
│  │ drawing │  │  │ drawing │  │  │   drawing        │   │
│  └─────────┘  │  └─────────┘  │  └─────────────────┘   │
│               │               │                          │
│  [■ OPEN]     │  [□ CLOSED]   │  [□ CLOSED]             │
│               │               │                          │
├───────────────┴───────────────┴──────────────────────────┤
│                                                          │
│  ┌─ Frequency vs Time ──────────────────────────────┐   │
│  │  30 ┤                               ┌────────    │   │
│  │     │                    ┌──────────┤            │   │
│  │  15 ┤         ┌─────────┤                        │   │
│  │     │         │                                   │   │
│  │   3 ┤─────────┤                                   │   │
│  │     └─────┬─────┬─────┬─────┬─────┬─────┬────── │   │
│  │     0    20    40    60    80   100   120   140   │   │
│  │                  Time (seconds)                    │   │
│  │  ▲ current position indicator (vertical line)     │   │
│  └──────────────────────────────────────────────────┘   │
│                                                          │
│  [══════════ Frequency Slider ════════════] 3.0 Hz      │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

---

## Detailed Specifications

### Window Setup

```python
fig = plt.figure(figsize=(18, 11))
fig.patch.set_facecolor('white')
```

Use `fig.add_axes()` for manual positioning (not GridSpec — it's easier to control):
- Top row: Three valve schematics side by side (equal width, ~60% of figure height)
- Bottom: Frequency vs time plot (~25% of figure height)
- Below that: Frequency slider and Play/Pause button

### Three Valve Panels (top row)

Each panel gets its own axes. For each panel:

1. **Copy the schematic drawing code from the existing valve files.** Don't simplify it — use the exact same drawing logic that produces the schematics shown in the existing codes. The schematics should look identical to what Sam already has.

2. **Above each schematic**: Show valve name, type (HIGH/LOW-PASS), equation number, and f_crit value

3. **Below each schematic**: Show a state indicator box:
   - OPEN: Green background, white text "OPEN"
   - CLOSED: Gray background, white text "CLOSED"
   - TRIGGERED: Orange background (for burst valve after it has fired irreversibly)

4. Each schematic must update dynamically when the frequency changes — liquid levels move, gas compresses, burst valve triggers, etc.

### Frequency vs Time Plot (bottom)

Draw the full protocol timeline as a step function:
```python
times =    [0,   60,  65,  110, 115, 160]
freqs =    [3,   3,   15,  15,  28,  28]
```

- Plot as a thick blue step line
- Add horizontal dashed lines at each critical frequency:
  - f_crit_siphon = 8.1 Hz (purple dashed, label "Cap. Siphon f_c")
  - f_crit_burst = 12.6 Hz (red dashed, label "Cap. Burst f_c")
  - f_crit_cpdf = 22.4 Hz (green dashed, label "CP-DF f_c")
- Add a **vertical red line** at the current time position (moves during animation)
- Add colored background bands for each step:
  - Step 1 (0–60s): Light blue band
  - Step 2 (65–110s): Light orange band
  - Step 3 (115–160s): Light green band
- Label each band with "Step 1: Sample Loading", "Step 2: Reagent A", "Step 3: Reagent B"

### Frequency Slider

```python
ax_slider = fig.add_axes([0.15, 0.02, 0.55, 0.025])
freq_slider = Slider(ax_slider, 'f (Hz)', 0, 35, valinit=3, color='#3498db')
```

When the user drags this slider manually (not during animation), all three schematics update to show their state at that frequency. The timeline vertical marker also moves to show where that frequency occurs in the protocol.

### Play/Pause Button

```python
from matplotlib.widgets import Button
ax_btn = fig.add_axes([0.75, 0.015, 0.08, 0.035])
btn = Button(ax_btn, '▶ PLAY', color='#27ae60', hovercolor='#2ecc71')
```

When clicked:
- Changes to "⏸ PAUSE" (red)
- Starts `FuncAnimation` that steps through the protocol timeline
- Each animation frame:
  1. Calculates current time from frame number
  2. Looks up the frequency at that time from the protocol
  3. Sets the frequency slider to that value
  4. Updates all three valve schematics
  5. Moves the timeline vertical marker

Animation speed: ~30 FPS, with protocol time compressed so the full 160s plays out in about 20 real seconds (8x speed). Add a speed label showing "8x speed".

### Burst Valve: Irreversible Triggering

The capillary burst valve is IRREVERSIBLE. Once it bursts (f > f_crit), it stays burst even if frequency drops again.

Track this with a flag:
```python
burst_triggered = False
```

During the animation:
- When frequency exceeds f_crit_burst for the first time, set `burst_triggered = True`
- From that point on, always draw the burst valve in its "burst" state regardless of current frequency
- The state indicator should show "TRIGGERED" (orange) after first burst

When the user manually drags the slider (not during animation), reset `burst_triggered` so they can explore all states freely.

### Title Bar

At the top of the figure, show:
```
Lab-on-a-Disc: 3-Step ELISA Spin Protocol
Demonstrating HIGH-PASS and LOW-PASS Valve Coordination
Current: Step 1 — Sample Loading | f = 3.0 Hz
```

Update "Current: ..." text on every frame/slider change.

---

## How to Implement the Schematic Drawing

For each valve, you need to extract the drawing function from the existing code and adapt it to work at an arbitrary frequency.

### Capillary Siphon (from capillary_siphon_continuous_FINAL.py)

The drawing code is in the `update(self, freq)` method of `ContinuousSiphonViewer` (line ~216). It:
1. Calls `calc_meniscus_positions(g, U0, freq, f_crit)` to get r0, r1, h_inlet_frac, meniscus_pos
2. Draws the inlet reservoir with liquid level based on h_inlet_frac
3. Draws the isoradial channel
4. Draws the inbound siphon segment with meniscus at position based on meniscus_pos
5. Draws the horizontal channel, downward segment, and outlet
6. Fills liquid regions based on whether the valve is releasing (f < f_crit) or retaining

Extract this into a standalone function:
```python
def draw_capillary_siphon(ax, freq):
    """Draw capillary siphon schematic at given frequency."""
    g = Geometry()  # Default geometry
    U0 = 10e-9      # 10 nL
    f_crit = calc_critical_frequency(g, U0)
    r0, r1, h_inlet_frac, meniscus_pos = calc_meniscus_positions(g, U0, freq, f_crit)
    is_releasing = freq < f_crit
    # ... rest of drawing code from update() method
```

### Capillary Burst (from capillary_burst_valve_polished.py)

Use `compute_model()` to pre-compute the model once, then use `plot_schematic(ax, model, idx, metering_data)` to draw at any frequency index.

```python
# Pre-compute once
burst_model = compute_model(
    r_inlet=0.025, r_constriction=0.03, inlet_width=800e-6,
    constriction_diameter=200e-6, contact_angle_deg=120.0,
    liquid_volume=10e-9, f_max=60.0, n_points=600
)

def draw_capillary_burst(ax, freq, burst_triggered):
    """Draw burst valve schematic at given frequency."""
    idx = np.argmin(np.abs(burst_model['freqs'] - freq))
    # Override burst state if already triggered
    if burst_triggered:
        idx_burst = np.argmin(np.abs(burst_model['freqs'] - 30))  # Use a high-freq index
        plot_schematic(ax, burst_model, idx_burst)
    else:
        plot_schematic(ax, burst_model, idx)
```

### CP-DF Siphon (from cp_df_siphon_valve_polished.py)

Use `compute_model()` to pre-compute, then use `plot_pneumatic_cell(ax, model, idx)` to draw.

```python
# Pre-compute once
cpdf_model = compute_model(R=30e-3, Z=10e-3, V_C=200e-9, U0=100e-9, f_max=50, n=200)

def draw_cpdf_siphon(ax, freq):
    """Draw CP-DF siphon schematic at given frequency."""
    idx = np.argmin(np.abs(cpdf_model['freqs'] - freq))
    plot_pneumatic_cell(ax, cpdf_model, idx)
```

---

## Putting It All Together: The Update Function

```python
def update_all(freq):
    """Update all three valve schematics and the timeline for a given frequency."""
    global burst_triggered

    # Check burst state
    if freq > burst_model['f_crit'] and not burst_triggered:
        if animation_running:  # Only trigger permanently during animation
            burst_triggered = True

    # Draw each valve
    draw_capillary_siphon(ax_siphon, freq)
    draw_capillary_burst(ax_burst, freq, burst_triggered)
    draw_cpdf_siphon(ax_cpdf, freq)

    # Update state indicators
    siphon_open = freq < siphon_f_crit
    burst_open = burst_triggered or (freq > burst_f_crit)
    cpdf_open = freq > cpdf_f_crit

    draw_state_indicator(ax_siphon, "OPEN" if siphon_open else "CLOSED", siphon_open)
    draw_state_indicator(ax_burst, "TRIGGERED" if burst_triggered else ("OPEN" if burst_open else "CLOSED"), burst_open)
    draw_state_indicator(ax_cpdf, "OPEN" if cpdf_open else "CLOSED", cpdf_open)

    # Update timeline marker
    time_marker.set_xdata([current_time, current_time])

    # Update title
    step_name = get_current_step(freq)
    title_text.set_text(f"Current: {step_name} | f = {freq:.1f} Hz")

    fig.canvas.draw_idle()
```

---

## Important Notes

1. **Copy drawing code faithfully.** The schematics must look the same as in Sam's existing codes. Don't simplify them.

2. **Module-level constants.** The CP-DF code uses module-level constants (R, Z, V_C, etc.) and the capillary siphon uses a Geometry dataclass. Make sure these are defined before the drawing functions reference them.

3. **The isoradial channel volume.** For the CP-DF siphon, `U_ISO = d0 * 1e-3 * L_iso` (NOT d_siphon * w_siphon * L_iso). This has been a source of bugs before.

4. **ax.clear() in each drawing function.** Each valve's drawing function should clear its axes before redrawing. This is already done in the existing code.

5. **Don't use plt.show() blocking.** Use `plt.ion()` for interactive mode, or just call `plt.show()` at the end of main.

6. **Test at three frequencies.** Before building the animation, verify the schematics look correct at f = 3 Hz (siphon open, others closed), f = 15 Hz (burst open, others closed/retained), and f = 28 Hz (CP-DF released).

7. **The capillary siphon Geometry class** uses `@dataclass` from `dataclasses` — make sure to import it.

8. **Performance.** Three full schematic redraws per frame at 30 FPS may be slow. If so, reduce to 15 FPS or simplify by reducing the number of plot elements. The schematics are the priority — they must look good even if animation is slightly choppy.

---

## Output

Single file: `spin_cycle_demo.py`

Must run with: `python3 spin_cycle_demo.py`

Dependencies: numpy, matplotlib, scipy (already installed on Sam's machine)

No external files needed — all physics and drawing code self-contained in one file.

---

## Style Consistency

Use the shared COLORS dict across all three valves:
```python
COLORS = {
    'liquid': '#3498db',
    'headspace': '#f8f9fa',
    'wall': '#2c3e50',
    'disc': '#ecf0f1',
    'constriction': '#e74c3c',
    'gas_light': '#a8e6cf',
    'gas_dark': '#1c5f1c',
    'crest': '#9b59b6',
    'meniscus': '#e74c3c',
    'cf_arrow': '#e74c3c',
    'cap_arrow': '#27ae60',
    'metered': '#2ecc71',
    'outlet': '#a8e6cf',
    'channel': '#fff9c4',
    'text': '#2c3e50',
    'r0_color': '#e67e22',
}
```

White background everywhere. Publication-quality text sizing. All axis labels in the same font style.
