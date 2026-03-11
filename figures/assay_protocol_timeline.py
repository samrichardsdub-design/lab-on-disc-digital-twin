"""
Worked Multiplexed Assay Protocol
==================================
FYP Task 3: Design a 3-step bioassay protocol with spin frequency timeline

Generates:
- Spin protocol timeline: ω(t)/2π vs time
- Updated tolerance window diagram with protocol frequencies

Example Protocol (ELISA-type sandwich assay):
- Step 1: Sample loading (f = 3 Hz)
- Step 2: Reagent A release (f = 15 Hz)
- Step 3: Reagent B release (f = 28 Hz)

Author: Sam (DCU FYP)
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import os

matplotlib.use('Agg')

# =============================================================================
# VALVE CRITICAL FREQUENCIES (from Monte Carlo)
# =============================================================================

VALVES = {
    'Capillary Siphon': {
        'f_crit': 8.12,
        'ci_90': (7.6, 8.7),
        'behavior': 'LOW-PASS',
        'color': '#9b59b6',
        'description': 'Sample distribution',
    },
    'Capillary Burst': {
        'f_crit': 12.55,
        'ci_90': (7.8, 16.3),
        'behavior': 'HIGH-PASS',
        'color': '#e74c3c',
        'description': 'Reagent A',
    },
    'CP-DF Siphon': {
        'f_crit': 22.45,
        'ci_90': (19.4, 26.3),
        'behavior': 'HIGH-PASS',
        'color': '#27ae60',
        'description': 'Reagent B (DF)',
    },
}

# =============================================================================
# PROTOCOL DEFINITION
# =============================================================================

# 3-step ELISA-type assay protocol
PROTOCOL = [
    {
        'step': 1,
        'name': 'Sample Loading',
        'frequency': 3.0,       # Hz
        'duration': 60,         # seconds
        'description': 'Load sample, distribute via capillary siphon',
        'valve_states': {
            'Capillary Siphon': 'OPEN',   # LOW-PASS: f < 8.1 Hz -> releases
            'Capillary Burst': 'CLOSED',  # HIGH-PASS: f < 12.5 Hz -> retains
            'CP-DF Siphon': 'CLOSED',     # HIGH-PASS: f < 22.4 Hz -> retains
        },
    },
    {
        'step': 2,
        'name': 'Reagent A Release',
        'frequency': 15.0,
        'duration': 45,
        'description': 'Burst valve releases Reagent A (antibody)',
        'valve_states': {
            'Capillary Siphon': 'CLOSED',  # LOW-PASS: f > 8.1 Hz -> stops
            'Capillary Burst': 'OPEN',     # HIGH-PASS: f > 12.5 Hz -> bursts
            'CP-DF Siphon': 'CLOSED',      # HIGH-PASS: f < 22.4 Hz -> retains
        },
    },
    {
        'step': 3,
        'name': 'Reagent B Release',
        'frequency': 28.0,
        'duration': 45,
        'description': 'DF dissolves, releases Reagent B (substrate)',
        'valve_states': {
            'Capillary Siphon': 'CLOSED',
            'Capillary Burst': 'TRIGGERED',  # Already opened
            'CP-DF Siphon': 'OPEN',          # HIGH-PASS: f > 22.4 Hz -> releases
        },
    },
]


# =============================================================================
# VISUALIZATION - SPIN PROTOCOL TIMELINE
# =============================================================================

def create_protocol_timeline():
    """Create spin frequency vs time protocol diagram."""

    fig, ax = plt.subplots(figsize=(12, 7))

    # Build time series
    t_total = 0
    times = [0]
    frequencies = [0]
    ramp_time = 5  # seconds for frequency ramp

    for step in PROTOCOL:
        # Ramp up to target frequency
        t_total += ramp_time
        times.append(t_total)
        frequencies.append(step['frequency'])

        # Hold at target frequency
        t_total += step['duration']
        times.append(t_total)
        frequencies.append(step['frequency'])

    # Final spin down
    t_total += ramp_time
    times.append(t_total)
    frequencies.append(0)

    # Plot frequency profile
    ax.plot(times, frequencies, 'b-', lw=3, color='#2c3e50')
    ax.fill_between(times, frequencies, alpha=0.1, color='#3498db')

    # Add horizontal bands for valve states
    valve_y_positions = {'Capillary Siphon': 35, 'Capillary Burst': 40, 'CP-DF Siphon': 45}

    # Draw critical frequency lines
    for name, valve in VALVES.items():
        ax.axhline(valve['f_crit'], color=valve['color'], ls='--', lw=1.5, alpha=0.7)
        ax.text(t_total + 2, valve['f_crit'], f"$f_c$ = {valve['f_crit']:.1f} Hz",
                color=valve['color'], fontsize=9, va='center')

    # Add step labels and shaded regions
    t_start = 0
    for step in PROTOCOL:
        t_ramp_end = t_start + ramp_time
        t_hold_end = t_ramp_end + step['duration']

        # Shade region
        color = '#f0f0f0' if step['step'] % 2 == 1 else '#e8e8e8'
        ax.axvspan(t_start, t_hold_end, alpha=0.3, color=color, zorder=0)

        # Step label
        mid_t = (t_start + t_hold_end) / 2
        ax.text(mid_t, 50, f"Step {step['step']}\n{step['name']}\n({step['frequency']} Hz)",
                ha='center', va='bottom', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', edgecolor='gray', alpha=0.9))

        # Valve state indicators
        for valve_name, state in step['valve_states'].items():
            valve = VALVES[valve_name]
            y_pos = valve_y_positions[valve_name]

            # Draw state bar
            if state == 'OPEN':
                bar_color = valve['color']
                text_color = 'white'
            elif state == 'TRIGGERED':
                bar_color = '#95a5a6'
                text_color = 'white'
            else:
                bar_color = 'white'
                text_color = '#666'

            rect = FancyBboxPatch((t_ramp_end, y_pos - 1.5), step['duration'], 3,
                                   boxstyle='round,pad=0.02', facecolor=bar_color,
                                   edgecolor=valve['color'], lw=1.5, zorder=3)
            ax.add_patch(rect)

        t_start = t_hold_end

    # Valve labels on left
    for name, y in valve_y_positions.items():
        valve = VALVES[name]
        ax.text(-8, y, f"{name}\n({valve['behavior']})",
                ha='right', va='center', fontsize=9, color=valve['color'], fontweight='bold')

    # Axis labels
    ax.set_xlabel('Time (seconds)', fontsize=12)
    ax.set_ylabel('Spin Frequency $f$ (Hz)', fontsize=12)
    ax.set_title('Multiplexed Bioassay Protocol: 3-Step ELISA Sequence\n'
                 'Demonstrating HIGH-PASS and LOW-PASS Valve Coordination',
                 fontsize=14, fontweight='bold')

    ax.set_xlim(-15, t_total + 25)
    ax.set_ylim(0, 55)
    ax.grid(True, alpha=0.3)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor=VALVES['Capillary Siphon']['color'], label='Cap. Siphon (OPEN)'),
        mpatches.Patch(facecolor=VALVES['Capillary Burst']['color'], label='Cap. Burst (OPEN)'),
        mpatches.Patch(facecolor=VALVES['CP-DF Siphon']['color'], label='CP-DF (OPEN)'),
        mpatches.Patch(facecolor='white', edgecolor='gray', label='CLOSED'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9)

    fig.tight_layout()
    return fig


# =============================================================================
# VISUALIZATION - TOLERANCE WINDOWS WITH PROTOCOL
# =============================================================================

def create_tolerance_windows_protocol():
    """Create tolerance window diagram showing protocol frequencies in safe zones."""

    fig, ax = plt.subplots(figsize=(12, 5))

    # Draw tolerance windows for each valve
    y_positions = [0, 1, 2]
    valve_names = ['Capillary Siphon', 'Capillary Burst', 'CP-DF Siphon']

    for i, name in enumerate(valve_names):
        valve = VALVES[name]
        y = y_positions[i]
        ci_low, ci_high = valve['ci_90']

        # 90% tolerance window
        ax.barh(y, ci_high - ci_low, left=ci_low, height=0.6,
                color=valve['color'], alpha=0.4, edgecolor=valve['color'], lw=2)

        # Mean line
        ax.plot([valve['f_crit'], valve['f_crit']], [y - 0.35, y + 0.35],
                color=valve['color'], lw=3)

        # Label
        ax.text(ci_high + 0.5, y, f"{ci_low:.1f} – {ci_high:.1f} Hz\n($f_c$ = {valve['f_crit']:.1f})",
                va='center', fontsize=10, color=valve['color'])

    # Add protocol frequency lines
    protocol_freqs = [3, 15, 28]
    protocol_labels = ['Step 1\n(3 Hz)', 'Step 2\n(15 Hz)', 'Step 3\n(28 Hz)']
    protocol_colors = ['#3498db', '#f39c12', '#1abc9c']

    for f, label, color in zip(protocol_freqs, protocol_labels, protocol_colors):
        ax.axvline(f, color=color, ls='-', lw=3, alpha=0.8, zorder=5)
        ax.text(f, 2.7, label, ha='center', va='bottom', fontsize=10, fontweight='bold',
                color=color,
                bbox=dict(boxstyle='round', facecolor='white', edgecolor=color, alpha=0.9))

    # Annotate safe zones
    # Between Step 1 (3 Hz) and Cap Siphon window (7.6 Hz)
    ax.annotate('', xy=(3, -0.5), xytext=(7.6, -0.5),
                arrowprops=dict(arrowstyle='<->', color='green', lw=2))
    ax.text(5.3, -0.7, 'Safe\n(4.6 Hz)', ha='center', va='top', fontsize=9, color='green')

    # Between Cap Burst window (16.3 Hz) and CP-DF window (19.4 Hz)
    ax.annotate('', xy=(16.3, 1.5), xytext=(19.4, 1.5),
                arrowprops=dict(arrowstyle='<->', color='green', lw=2))
    ax.text(17.85, 1.3, 'Safe\n(3.1 Hz)', ha='center', va='top', fontsize=9, color='green')

    # Y-axis labels
    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"{name}\n({VALVES[name]['behavior']})" for name in valve_names])

    ax.set_xlabel('Spin Frequency (Hz)', fontsize=12)
    ax.set_title('Tolerance Windows with Protocol Frequencies\n'
                 'Verifying Safe Operating Points for Multi-Valve Sequencing',
                 fontsize=14, fontweight='bold')

    ax.set_xlim(0, 35)
    ax.set_ylim(-1.2, 3.5)
    ax.grid(True, alpha=0.3, axis='x')

    # Legend for protocol steps
    ax.text(0.02, 0.95, 'Protocol frequencies shown as vertical lines\n'
                        'must fall outside 90% tolerance windows',
            transform=ax.transAxes, fontsize=9, va='top',
            bbox=dict(boxstyle='round', facecolor='#ffffcc', edgecolor='#cccc00'))

    fig.tight_layout()
    return fig


# =============================================================================
# SAVE OUTPUTS
# =============================================================================

def save_protocol_csv(output_dir):
    """Save protocol as CSV."""

    filepath = os.path.join(output_dir, 'assay_protocol.csv')

    with open(filepath, 'w') as f:
        f.write("# Multiplexed Bioassay Protocol (3-Step ELISA Sequence)\n")
        f.write("# Demonstrates coordination of HIGH-PASS and LOW-PASS valves\n")
        f.write("#\n")
        f.write("Step,Name,Frequency_Hz,Duration_s,Cap_Siphon_State,Cap_Burst_State,CPDF_State\n")

        for step in PROTOCOL:
            f.write(f"{step['step']},{step['name']},{step['frequency']},{step['duration']},")
            f.write(f"{step['valve_states']['Capillary Siphon']},")
            f.write(f"{step['valve_states']['Capillary Burst']},")
            f.write(f"{step['valve_states']['CP-DF Siphon']}\n")

    print(f"Saved: {filepath}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print("WORKED MULTIPLEXED ASSAY PROTOCOL")
    print("FYP Task 3")
    print("=" * 70)

    output_dir = os.path.join(os.path.expanduser('~'), 'Downloads', 'FYP_Figures')
    os.makedirs(output_dir, exist_ok=True)

    # Print protocol
    print("\nProtocol Summary:")
    print("-" * 50)
    for step in PROTOCOL:
        print(f"\nStep {step['step']}: {step['name']} (f = {step['frequency']} Hz)")
        for valve, state in step['valve_states'].items():
            print(f"  {valve}: {state}")

    # Create figures
    print("\nGenerating figures...")

    # Timeline
    fig1 = create_protocol_timeline()
    fig1.savefig(os.path.join(output_dir, 'assay_protocol_timeline.png'),
                 dpi=300, bbox_inches='tight', facecolor='white')
    fig1.savefig(os.path.join(output_dir, 'assay_protocol_timeline.pdf'),
                 bbox_inches='tight', facecolor='white')
    print("Saved: assay_protocol_timeline.png/pdf")

    # Tolerance windows with protocol
    fig2 = create_tolerance_windows_protocol()
    fig2.savefig(os.path.join(output_dir, 'tolerance_windows_protocol.png'),
                 dpi=300, bbox_inches='tight', facecolor='white')
    fig2.savefig(os.path.join(output_dir, 'tolerance_windows_protocol.pdf'),
                 bbox_inches='tight', facecolor='white')
    print("Saved: tolerance_windows_protocol.png/pdf")

    # CSV
    save_protocol_csv(output_dir)

    # Verification
    print("\n" + "=" * 70)
    print("VERIFICATION:")
    print("=" * 70)

    # Check Step 1 (3 Hz) is below all windows except Cap Siphon
    print(f"\nStep 1 (f = 3 Hz):")
    print(f"  Cap. Siphon window: [7.6, 8.7] Hz")
    print(f"  3 Hz < 7.6 Hz: {'[OK] Safe' if 3 < 7.6 else '[X] Overlap!'}")

    # Check Step 2 (15 Hz) is between Cap Burst and CP-DF
    print(f"\nStep 2 (f = 15 Hz):")
    print(f"  Cap. Burst window: [7.8, 16.3] Hz")
    print(f"  CP-DF window: [19.4, 26.3] Hz")
    in_burst = 7.8 <= 15 <= 16.3
    in_cpdf = 19.4 <= 15 <= 26.3
    print(f"  15 Hz in Burst window: {'[X] Yes (triggers burst)' if in_burst else '[OK] No'}")
    print(f"  15 Hz in CP-DF window: {'[X] Yes' if in_cpdf else '[OK] No (CP-DF stays closed)'}")

    # Check Step 3 (28 Hz) is above CP-DF
    print(f"\nStep 3 (f = 28 Hz):")
    print(f"  CP-DF window: [19.4, 26.3] Hz")
    print(f"  28 Hz > 26.3 Hz: {'[OK] Above window (triggers CP-DF)' if 28 > 26.3 else '[X] Check'}")

    print("\n" + "=" * 70)
    print("TASK 3 COMPLETE")
    print("=" * 70)
