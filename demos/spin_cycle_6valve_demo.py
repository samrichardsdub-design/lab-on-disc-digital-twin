"""
4-Valve ELISA Protocol Demo with Reversible Siphon
===================================================

Demonstrates the key advantage of capillary siphon valves: REVERSIBILITY.
The frequency oscillates UP and DOWN, reopening the siphon for wash steps.

Protocol:
1. Sample Loading (Siphon OPEN at low freq)
2. Primary Antibody (Burst 1 fires at higher freq, siphon closes)
3. Wash 1 (DROP freq - siphon REOPENS)
4. Secondary Antibody (Burst 2 fires, siphon closes again)
5. Wash 2 (DROP freq - siphon REOPENS again)
6. Substrate (CP-DF fires at highest freq)

This shows why you don't need 6 separate valves - one reversible siphon
handles all the wash steps by cycling the frequency up and down.

Based on Ducree 2021 - Lab-on-a-Disc Centrifugal Microfluidics

Author: Sam (DCU FYP)
"""

import matplotlib
try:
    matplotlib.use('TkAgg')
except:
    try:
        matplotlib.use('Qt5Agg')
    except:
        pass

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button
from matplotlib.patches import Rectangle

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================
RHO = 1000.0
SIGMA = 0.072
P0 = 101325.0

# =============================================================================
# COLOR SCHEMES
# =============================================================================
COLORS_ACTIVE = {
    'liquid': '#3498db',
    'headspace': '#f8f9fa',
    'wall': '#2c3e50',
    'outlet': '#a8e6cf',
    'metered': '#2ecc71',
    'constriction': '#e74c3c',
    'gas': '#a8e6cf',
    'crest': '#9b59b6',
    'channel': '#e8e8e8',
}

COLORS_INACTIVE = {
    'liquid': '#bdc3c7',
    'headspace': '#ecf0f1',
    'wall': '#95a5a6',
    'outlet': '#d5dbdb',
    'metered': '#a6acaf',
    'constriction': '#d5dbdb',
    'gas': '#d5dbdb',
    'crest': '#d5dbdb',
    'channel': '#ecf0f1',
}

COLORS_COMPLETED = {
    'liquid': '#27ae60',
    'headspace': '#f8f9fa',
    'wall': '#2c3e50',
    'outlet': '#a8e6cf',
    'metered': '#27ae60',
    'constriction': '#e74c3c',
    'gas': '#a8e6cf',
    'crest': '#9b59b6',
    'channel': '#e8e8e8',
}

# =============================================================================
# 4-VALVE PROTOCOL (Siphon used 3 times!)
# =============================================================================
VALVE_PROTOCOL = [
    {'name': 'Valve 1', 'type': 'siphon', 'type_name': 'Capillary Siphon',
     'f_crit': 8.0, 'reagent': 'Sample / Wash Buffer', 'behavior': 'LOW-PASS'},
    {'name': 'Valve 2', 'type': 'burst', 'type_name': 'Capillary Burst',
     'f_crit': 14.0, 'reagent': 'Primary Antibody', 'behavior': 'HIGH-PASS'},
    {'name': 'Valve 3', 'type': 'burst', 'type_name': 'Capillary Burst',
     'f_crit': 22.0, 'reagent': 'Secondary Antibody', 'behavior': 'HIGH-PASS'},
    {'name': 'Valve 4', 'type': 'cpdf', 'type_name': 'CP-DF Siphon',
     'f_crit': 30.0, 'reagent': 'Substrate', 'behavior': 'HIGH-PASS'},
]

# Protocol timing
TOTAL_TIME = 60.0

# Oscillating frequency sequence - UP AND DOWN!
FREQ_SEQUENCE = [
    # Step 1: Sample loading (siphon OPEN at low freq)
    (0, 3),        # Start low - siphon opens, loads sample
    (8, 3),        # Hold - sample transfers

    # Ramp up: siphon closes, burst 1 fires
    (10, 16),      # Ramp up past burst 1 f_crit (14 Hz)

    # Step 2: Primary antibody release
    (16, 16),      # Hold - antibody transfers

    # DROP BACK DOWN: siphon reopens for WASH
    (18, 3),       # Ramp down - siphon reopens

    # Step 3: Wash (siphon pushes buffer through)
    (24, 3),       # Hold at low freq - wash buffer flows

    # Ramp up: siphon closes, burst 2 fires
    (26, 24),      # Ramp up past burst 2 f_crit (22 Hz)

    # Step 4: Secondary antibody release
    (32, 24),      # Hold - antibody transfers

    # DROP BACK DOWN AGAIN: second wash
    (34, 3),       # Ramp down - siphon reopens again

    # Step 5: Wash (siphon pushes buffer through again)
    (40, 3),       # Hold - second wash

    # Final ramp: CP-DF fires
    (42, 33),      # Ramp up past CP-DF f_crit (30 Hz)

    # Step 6: Substrate release
    (48, 33),      # Hold - substrate transfers

    # Spin down
    (52, 15),      # Spin down
    (56, 3),       # Back to low
    (60, 3),       # Hold
]

# Step definitions for labels
PROTOCOL_STEPS = [
    (0, 8, 'Step 1: Sample Loading', 'Siphon OPEN', '#d4e6f1'),
    (10, 16, 'Step 2: Primary Ab', 'Burst 1 fires', '#fdebd0'),
    (18, 24, 'Step 3: Wash 1', 'Siphon REOPENS', '#d5f5e3'),
    (26, 32, 'Step 4: Secondary Ab', 'Burst 2 fires', '#fdebd0'),
    (34, 40, 'Step 5: Wash 2', 'Siphon REOPENS', '#d5f5e3'),
    (42, 48, 'Step 6: Substrate', 'CP-DF fires', '#fadbd8'),
]

# Track which HIGH-PASS valves have been triggered (they're irreversible)
triggered_valves = set()


def get_freq_at_time(t):
    """Get frequency at time t based on protocol."""
    for i in range(len(FREQ_SEQUENCE) - 1):
        t1, f1 = FREQ_SEQUENCE[i]
        t2, f2 = FREQ_SEQUENCE[i + 1]
        if t1 <= t <= t2:
            frac = (t - t1) / (t2 - t1) if t2 > t1 else 0
            return f1 + frac * (f2 - f1)
    return FREQ_SEQUENCE[-1][1]


def get_current_step(t):
    """Get current protocol step name."""
    for t_start, t_end, step_name, detail, color in PROTOCOL_STEPS:
        if t_start <= t <= t_end:
            return step_name, detail
    if t > 48:
        return "Protocol Complete", "Spin down"
    return "", ""


def get_valve_state(valve_idx, freq, t):
    """
    Determine valve state: 'inactive', 'active', or 'completed'

    CRITICAL: Siphon is REVERSIBLE - never returns 'completed'!
    It toggles between active/inactive based on current frequency.
    """
    global triggered_valves

    valve = VALVE_PROTOCOL[valve_idx]
    f_crit = valve['f_crit']
    behavior = valve['behavior']

    if behavior == 'LOW-PASS':
        # Siphon is REVERSIBLE - state depends ONLY on current frequency
        # NEVER return 'completed' for siphon
        if freq < f_crit * 0.9:
            return 'active'    # OPEN - liquid flowing
        else:
            return 'inactive'  # CLOSED - but can reopen later!

    else:  # HIGH-PASS (burst and CP-DF are irreversible)
        if freq > f_crit * 1.05:
            # Valve is firing - mark as triggered
            triggered_valves.add(valve_idx)
            return 'active'
        elif valve_idx in triggered_valves:
            # Was triggered earlier - now completed (irreversible)
            return 'completed'
        else:
            return 'inactive'


def get_active_valve_idx(freq, t=0):
    """Get index of currently active valve."""
    # Check siphon first (it's active at low freq)
    if freq < VALVE_PROTOCOL[0]['f_crit'] * 0.9:
        return 0

    # Check HIGH-PASS valves from highest to lowest
    for i in range(len(VALVE_PROTOCOL) - 1, 0, -1):
        valve = VALVE_PROTOCOL[i]
        if valve['behavior'] == 'HIGH-PASS' and freq > valve['f_crit'] * 0.95:
            return i

    return 0


def reset_triggered_valves():
    """Reset triggered valves for new animation cycle."""
    global triggered_valves
    triggered_valves = set()


# =============================================================================
# CAPILLARY SIPHON SCHEMATIC
# =============================================================================

def draw_siphon_valve(ax, state, transfer_progress=0.0, siphon_open_count=1):
    """Draw capillary siphon valve with reversible behavior."""
    ax.clear()

    colors = COLORS_ACTIVE if state == 'active' else COLORS_INACTIVE
    lw = 2.5 if state == 'active' else 1.5

    # Layout dimensions
    left_width = 0.28
    right_width = 0.20
    iso_height = 0.08
    gap = 0.40
    total_height = 1.0
    right_vis_height = total_height * 0.85

    left_x = -gap/2 - left_width
    right_x = gap/2

    # Fill levels based on state
    # Siphon can open multiple times - track cumulative transfer
    base_vout = (siphon_open_count - 1) * 0.25  # Previous transfers

    if state == 'active':
        inlet_fill = 0.6 - transfer_progress * 0.2 - base_vout * 0.3
        meniscus_pos = 0.95
        siphon_releasing = True
        vout_fill = base_vout + transfer_progress * 0.25
    else:  # inactive (closed, but NOT completed)
        inlet_fill = max(0.2, 0.6 - base_vout * 0.3)
        meniscus_pos = 0.3  # Dropped
        siphon_releasing = False
        vout_fill = base_vout

    inlet_fill = max(0.1, min(0.8, inlet_fill))
    vout_fill = min(0.9, vout_fill)

    h_left_liq = total_height * inlet_fill
    meniscus_y = meniscus_pos * right_vis_height

    # ISORADIAL CHANNEL
    iso_left = left_x
    iso_right = right_x + right_width
    iso_bottom = -iso_height
    iso_top = 0

    ax.fill([iso_left, iso_right, iso_right, iso_left],
            [iso_bottom, iso_bottom, iso_top, iso_top],
            color=colors['channel'], zorder=1)
    ax.fill([iso_left, iso_right, iso_right, iso_left],
            [iso_bottom, iso_bottom, iso_top, iso_top],
            color=colors['liquid'], alpha=0.7, zorder=2)

    ax.plot([iso_left, iso_left], [iso_top, iso_bottom], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([iso_left, iso_right], [iso_bottom, iso_bottom], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([iso_right, iso_right], [iso_bottom, iso_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([left_x + left_width, right_x], [iso_top, iso_top], color=colors['wall'], lw=lw, zorder=5)

    # LEFT CHAMBER (INLET)
    left_bottom = 0
    left_top = total_height

    ax.fill([left_x, left_x + left_width, left_x + left_width, left_x],
            [left_bottom, left_bottom, h_left_liq, h_left_liq],
            color=colors['liquid'], alpha=0.85, zorder=2)
    ax.fill([left_x, left_x + left_width, left_x + left_width, left_x],
            [h_left_liq, h_left_liq, left_top, left_top],
            color=colors['headspace'], zorder=2)

    gap_size = 0.08
    gap_start = left_x + left_width/2 - gap_size/2
    gap_end = left_x + left_width/2 + gap_size/2

    ax.plot([left_x, left_x], [left_bottom, left_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([left_x, gap_start], [left_top, left_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([gap_end, left_x + left_width], [left_top, left_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([left_x + left_width, left_x + left_width], [left_top, left_bottom], color=colors['wall'], lw=lw, zorder=5)

    if inlet_fill > 0.15:
        ax.text(left_x + left_width/2, h_left_liq/2, 'Wash\nBuffer',
                ha='center', va='center', color='white', fontsize=8, fontweight='bold')

    # RIGHT CHAMBER
    right_bottom = 0
    right_top = right_vis_height

    if meniscus_y > 0.001:
        ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                [right_bottom, right_bottom, meniscus_y, meniscus_y],
                color=colors['liquid'], alpha=0.85, zorder=2)

    if meniscus_y < right_top - 0.001:
        ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                [meniscus_y, meniscus_y, right_top, right_top],
                color=colors['gas'], alpha=0.7, zorder=2)

    # SIPHON PATH
    ch_w = right_width / 2.2
    h_x1 = right_x + right_width
    h_x2 = h_x1 + 0.25
    h_y_top = right_top
    h_y_bot = right_top - ch_w

    vout_w = left_width * 0.8
    vout_x_center = h_x2 - ch_w / 2
    vout_x_left = vout_x_center - vout_w / 2
    vout_x_right = vout_x_center + vout_w / 2
    vout_y_top = 0.15
    vout_bottom_y = -iso_height

    dn_x_left = h_x2 - ch_w
    dn_x_right = h_x2
    dn_y_top = h_y_bot
    dn_y_bot = vout_y_top

    siphon_color = colors['liquid'] if siphon_releasing else colors['gas']
    siphon_alpha = 0.85 if siphon_releasing else 0.7

    ax.plot([right_x, right_x], [right_bottom, right_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([right_x, right_x + right_width], [right_top, right_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([right_x + right_width, right_x + right_width], [right_bottom, h_y_bot], color=colors['wall'], lw=lw, zorder=5)

    # Crest marker
    ax.plot([right_x - 0.02, right_x + right_width + 0.02], [right_top, right_top],
            color=colors['crest'], lw=3, zorder=9)

    ax.fill([h_x1, h_x2, h_x2, h_x1], [h_y_bot, h_y_bot, h_y_top, h_y_top],
            color=siphon_color, alpha=siphon_alpha, zorder=2)
    ax.fill([dn_x_left, dn_x_right, dn_x_right, dn_x_left],
            [dn_y_bot, dn_y_bot, dn_y_top, dn_y_top],
            color=siphon_color, alpha=siphon_alpha, zorder=2)

    ax.plot([right_x + right_width, h_x2], [h_y_top, h_y_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([h_x2, h_x2], [h_y_top, dn_y_bot], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([h_x1, dn_x_left], [h_y_bot, h_y_bot], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([dn_x_left, dn_x_left], [dn_y_top, dn_y_bot], color=colors['wall'], lw=lw, zorder=5)

    # V_OUT CHAMBER
    vout_liq_level = vout_bottom_y + vout_fill * (vout_y_top - vout_bottom_y)

    ax.fill([vout_x_left, vout_x_right, vout_x_right, vout_x_left],
            [vout_bottom_y, vout_bottom_y, vout_y_top, vout_y_top],
            color=colors['headspace'], alpha=0.5, zorder=1)

    if vout_fill > 0.01:
        ax.fill([vout_x_left, vout_x_right, vout_x_right, vout_x_left],
                [vout_bottom_y, vout_bottom_y, vout_liq_level, vout_liq_level],
                color=colors['metered'], alpha=0.85, zorder=3)

    ax.plot([vout_x_left, vout_x_left], [vout_y_top, vout_bottom_y], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([vout_x_left, vout_x_right], [vout_bottom_y, vout_bottom_y], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([vout_x_right, vout_x_right], [vout_bottom_y, vout_y_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([vout_x_left, dn_x_left], [vout_y_top, vout_y_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([dn_x_right, vout_x_right], [vout_y_top, vout_y_top], color=colors['wall'], lw=lw, zorder=5)

    ax.text((vout_x_left + vout_x_right)/2, (vout_y_top + vout_bottom_y)/2, r'$V_{out}$',
            ha='center', va='center', fontsize=7, fontweight='bold', color='#555')

    # Flow arrows when active
    if state == 'active' and transfer_progress > 0.1:
        ax.annotate('', xy=(h_x2 - 0.02, (h_y_top + h_y_bot)/2),
                    xytext=(h_x1 + 0.02, (h_y_top + h_y_bot)/2),
                    arrowprops=dict(arrowstyle='->', color='white', lw=2.5))

    ax.set_xlim(-0.55, 0.75)
    ax.set_ylim(-0.15, 1.15)
    ax.set_aspect('equal')
    ax.axis('off')


# =============================================================================
# CAPILLARY BURST SCHEMATIC
# =============================================================================

def draw_burst_valve(ax, state, transfer_progress=0.0):
    """Draw capillary burst valve."""
    ax.clear()

    colors = COLORS_ACTIVE if state == 'active' else (COLORS_COMPLETED if state == 'completed' else COLORS_INACTIVE)
    lw = 2.5 if state == 'active' else 1.5

    ch_w = 0.5
    constr_w = 0.14
    x_l, x_r = 0.0, ch_w
    x_c = ch_w / 2
    x_cl, x_cr = x_c - constr_w/2, x_c + constr_w/2

    y_top = 1.3
    y_r0 = 1.15
    y_R = 0.45
    y_constr_bot = 0.30
    y_out_bot = 0.0

    if state == 'inactive':
        inlet_fill = 0.7
        outlet_fill = 0.0
        burst = False
    elif state == 'active':
        inlet_fill = 0.7 * (1 - transfer_progress * 0.6)
        outlet_fill = transfer_progress * 0.6
        burst = True
    else:  # completed
        inlet_fill = 0.15
        outlet_fill = 0.7
        burst = True

    inlet_chamber_height = y_r0 - y_R
    outlet_chamber_height = y_constr_bot - y_out_bot

    h_inlet_vis = inlet_fill * inlet_chamber_height
    h_outlet_vis = outlet_fill * outlet_chamber_height
    y_liq_top = y_R + h_inlet_vis
    pad = 0.02

    # Walls
    gap_size = 0.06
    gap_start = x_c - gap_size/2
    gap_end = x_c + gap_size/2
    ax.plot([x_l, x_l], [y_top, y_R], color=colors['wall'], lw=lw)
    ax.plot([x_l, gap_start], [y_top, y_top], color=colors['wall'], lw=lw)
    ax.plot([gap_end, x_r], [y_top, y_top], color=colors['wall'], lw=lw)
    ax.plot([x_r, x_r], [y_top, y_R], color=colors['wall'], lw=lw)

    ax.plot([x_l, x_cl], [y_R, y_R], color=colors['constriction'], lw=lw+0.5)
    ax.plot([x_r, x_cr], [y_R, y_R], color=colors['constriction'], lw=lw+0.5)
    ax.plot([x_cl, x_cl], [y_R, y_constr_bot], color=colors['constriction'], lw=lw+1)
    ax.plot([x_cr, x_cr], [y_R, y_constr_bot], color=colors['constriction'], lw=lw+1)
    ax.plot([x_cl, x_l], [y_constr_bot, y_constr_bot], color=colors['constriction'], lw=lw+0.5)
    ax.plot([x_cr, x_r], [y_constr_bot, y_constr_bot], color=colors['constriction'], lw=lw+0.5)

    ax.plot([x_l, x_l], [y_constr_bot, y_out_bot], color=colors['wall'], lw=lw)
    ax.plot([x_r, x_r], [y_constr_bot, y_out_bot], color=colors['wall'], lw=lw)
    ax.plot([x_l, x_r], [y_out_bot, y_out_bot], color=colors['wall'], lw=lw)

    # Fill
    if y_r0 - y_liq_top > 0.02:
        ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                [y_liq_top, y_liq_top, y_r0, y_r0],
                color=colors['headspace'], zorder=1)

    if not burst:
        if h_inlet_vis > 0.02:
            ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                    [y_R, y_R, y_liq_top, y_liq_top],
                    color=colors['liquid'], alpha=0.9, zorder=2)
        ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                [y_out_bot+pad, y_out_bot+pad, y_constr_bot-pad, y_constr_bot-pad],
                color=colors['outlet'], alpha=0.5, zorder=1)
    else:
        if h_inlet_vis > 0.02:
            ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                    [y_R, y_R, y_liq_top, y_liq_top],
                    color=colors['liquid'], alpha=0.9, zorder=2)
        ax.fill([x_cl+pad, x_cr-pad, x_cr-pad, x_cl+pad],
                [y_constr_bot, y_constr_bot, y_R, y_R],
                color=colors['metered'], alpha=0.9, zorder=2)
        if h_outlet_vis > 0.02:
            ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                    [y_out_bot+pad, y_out_bot+pad, y_out_bot+h_outlet_vis, y_out_bot+h_outlet_vis],
                    color=colors['metered'], alpha=0.8, zorder=2)

    if state == 'active' and transfer_progress > 0.1 and transfer_progress < 0.9:
        ax.annotate('', xy=(x_c, y_out_bot + h_outlet_vis + 0.03),
                    xytext=(x_c, y_R + h_inlet_vis * 0.5),
                    arrowprops=dict(arrowstyle='->', color='white', lw=2.5))

    ax.set_xlim(-0.15, 0.65)
    ax.set_ylim(-0.1, 1.45)
    ax.set_aspect('equal')
    ax.axis('off')


# =============================================================================
# CP-DF SIPHON SCHEMATIC
# =============================================================================

def draw_cpdf_valve(ax, state, transfer_progress=0.0):
    """Draw CP-DF siphon valve."""
    ax.clear()

    colors = COLORS_ACTIVE if state == 'active' else (COLORS_COMPLETED if state == 'completed' else COLORS_INACTIVE)
    lw = 2.5 if state == 'active' else 1.5

    left_width = 0.28
    right_width = 0.18
    iso_height = 0.08
    gap = 0.45
    total_height = 1.0
    right_vis_height = total_height * 0.80

    left_x = -gap/2 - left_width
    right_x = gap/2

    if state == 'inactive':
        inlet_fill = 0.55
        comp_liq_fill = 0.35
        vout_fill = 0.0
    elif state == 'active':
        inlet_fill = 0.55 * (1 - transfer_progress * 0.6)
        comp_liq_fill = 0.35 + transfer_progress * 0.3
        vout_fill = transfer_progress * 0.5
    else:
        inlet_fill = 0.15
        comp_liq_fill = 0.15
        vout_fill = 0.65

    h_left_liq = total_height * inlet_fill

    if state == 'active':
        comp_frac = min(1.0, transfer_progress * 1.5)
        gas_rgb = np.array([0.66, 0.90, 0.81]) * (1 - comp_frac * 0.6) + np.array([0.1, 0.35, 0.1]) * comp_frac * 0.6
        gas_color = tuple(gas_rgb)
    else:
        gas_color = colors['gas']

    # Isoradial channel
    iso_left = left_x
    iso_right = right_x + right_width
    iso_bottom = -iso_height
    iso_top = 0

    ax.fill([iso_left, iso_right, iso_right, iso_left],
            [iso_bottom, iso_bottom, iso_top, iso_top],
            color=colors['channel'], zorder=1)
    ax.fill([iso_left, iso_right, iso_right, iso_left],
            [iso_bottom, iso_bottom, iso_top, iso_top],
            color=colors['liquid'], alpha=0.7, zorder=2)

    ax.plot([iso_left, iso_left], [iso_top, iso_bottom], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([iso_left, iso_right], [iso_bottom, iso_bottom], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([iso_right, iso_right], [iso_bottom, iso_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([left_x + left_width, right_x], [iso_top, iso_top], color=colors['wall'], lw=lw, zorder=5)

    # Left chamber
    left_bottom = 0
    left_top = total_height

    ax.fill([left_x, left_x + left_width, left_x + left_width, left_x],
            [left_bottom, left_bottom, h_left_liq, h_left_liq],
            color=colors['liquid'], alpha=0.85, zorder=2)
    ax.fill([left_x, left_x + left_width, left_x + left_width, left_x],
            [h_left_liq, h_left_liq, left_top, left_top],
            color=colors['headspace'], zorder=2)

    gap_size = 0.08
    gap_start = left_x + left_width/2 - gap_size/2
    gap_end = left_x + left_width/2 + gap_size/2

    ax.plot([left_x, left_x], [left_bottom, left_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([left_x, gap_start], [left_top, left_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([gap_end, left_x + left_width], [left_top, left_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([left_x + left_width, left_x + left_width], [left_top, left_bottom], color=colors['wall'], lw=lw, zorder=5)

    # Right chamber (compression)
    right_bottom = 0
    right_top = right_vis_height

    comp_height = right_top - right_bottom
    liq_height = comp_liq_fill * comp_height

    ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
            [right_bottom, right_bottom, right_bottom + liq_height, right_bottom + liq_height],
            color=colors['liquid'], alpha=0.85, zorder=2)
    ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
            [right_bottom + liq_height, right_bottom + liq_height, right_top, right_top],
            color=gas_color, alpha=0.9, zorder=2)

    # Siphon path
    ch_w = right_width / 2.2
    h_x1 = right_x + right_width
    h_x2 = h_x1 + 0.30
    h_y_top = right_top
    h_y_bot = right_top - ch_w

    vout_w = left_width * 0.8
    vout_x_center = h_x2 - ch_w / 2
    vout_x_left = vout_x_center - vout_w / 2
    vout_x_right = vout_x_center + vout_w / 2
    vout_y_top = 0.18
    vout_bottom_y = -iso_height

    dn_x_left = h_x2 - ch_w
    dn_x_right = h_x2
    dn_y_top = h_y_bot
    dn_y_bot = vout_y_top

    ax.plot([right_x, right_x], [right_bottom, right_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([right_x, right_x + right_width], [right_top, right_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([right_x + right_width, right_x + right_width], [right_bottom, h_y_bot], color=colors['wall'], lw=lw, zorder=5)

    ax.fill([h_x1, h_x2, h_x2, h_x1], [h_y_bot, h_y_bot, h_y_top, h_y_top],
            color=gas_color, alpha=0.85, zorder=2)
    ax.fill([dn_x_left, dn_x_right, dn_x_right, dn_x_left],
            [dn_y_bot, dn_y_bot, dn_y_top, dn_y_top],
            color=gas_color, alpha=0.85, zorder=2)

    ax.plot([right_x + right_width, h_x2], [h_y_top, h_y_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([h_x2, h_x2], [h_y_top, dn_y_bot], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([h_x1, dn_x_left], [h_y_bot, h_y_bot], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([dn_x_left, dn_x_left], [dn_y_top, dn_y_bot], color=colors['wall'], lw=lw, zorder=5)

    # V_out
    vout_total_height = vout_y_top - vout_bottom_y
    vout_liq_level = vout_bottom_y + vout_fill * vout_total_height

    ax.fill([vout_x_left, vout_x_right, vout_x_right, vout_x_left],
            [vout_bottom_y, vout_bottom_y, vout_y_top, vout_y_top],
            color=colors['headspace'], alpha=0.5, zorder=1)

    if vout_fill > 0.01:
        ax.fill([vout_x_left, vout_x_right, vout_x_right, vout_x_left],
                [vout_bottom_y, vout_bottom_y, vout_liq_level, vout_liq_level],
                color=colors['metered'], alpha=0.85, zorder=3)

    ax.plot([vout_x_left, vout_x_left], [vout_y_top, vout_bottom_y], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([vout_x_left, vout_x_right], [vout_bottom_y, vout_bottom_y], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([vout_x_right, vout_x_right], [vout_bottom_y, vout_y_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([vout_x_left, dn_x_left], [vout_y_top, vout_y_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([dn_x_right, vout_x_right], [vout_y_top, vout_y_top], color=colors['wall'], lw=lw, zorder=5)

    # DF marker
    ax.plot([dn_x_left - 0.01, dn_x_right + 0.01], [vout_y_top, vout_y_top],
            color='#e74c3c', lw=3.5, zorder=6)
    ax.text(dn_x_right + 0.04, vout_y_top, 'DF', fontsize=8, fontweight='bold',
            color='#e74c3c', ha='left', va='center')

    if state == 'active' and transfer_progress > 0.1:
        ax.annotate('', xy=(h_x2 - 0.02, (h_y_top + h_y_bot)/2),
                    xytext=(h_x1 + 0.02, (h_y_top + h_y_bot)/2),
                    arrowprops=dict(arrowstyle='->', color='white', lw=2))

    ax.set_xlim(-0.55, 0.78)
    ax.set_ylim(-0.15, 1.1)
    ax.set_aspect('equal')
    ax.axis('off')


# =============================================================================
# MAIN APPLICATION
# =============================================================================

class FourValveDemo:
    def __init__(self):
        print("=" * 60)
        print("4-VALVE ELISA PROTOCOL WITH REVERSIBLE SIPHON")
        print("=" * 60)
        print("\nKey insight: The siphon REOPENS when frequency drops!")
        print("This allows wash steps without additional valves.\n")

        for i, v in enumerate(VALVE_PROTOCOL):
            print(f"  Valve {i+1}: {v['reagent']:20s} | {v['type_name']:18s} | f_crit = {v['f_crit']:5.1f} Hz")

        print("\n" + "=" * 60)

        self.current_time = 0.0
        self.animation_running = False
        self.siphon_open_count = 0

        # Create figure with 2x2 grid
        self.fig = plt.figure(figsize=(14, 10))
        self.fig.patch.set_facecolor('white')

        # Create 2x2 grid for valve panels (bigger!)
        self.valve_axes = []
        positions = [
            [0.02, 0.45, 0.47, 0.48],   # Valve 1 (top-left) - Siphon
            [0.52, 0.45, 0.47, 0.48],   # Valve 2 (top-right) - Burst 1
            [0.02, 0.05, 0.47, 0.38],   # Valve 3 (bottom-left) - Burst 2
            [0.52, 0.05, 0.47, 0.38],   # Valve 4 (bottom-right) - CP-DF
        ]

        for i, pos in enumerate(positions):
            ax = self.fig.add_axes(pos)
            self.valve_axes.append(ax)

        # Timeline at top
        self.ax_timeline = self.fig.add_axes([0.08, 0.94, 0.84, 0.05])

        # Slider and button
        self.ax_slider = self.fig.add_axes([0.15, 0.005, 0.55, 0.02])
        self.ax_btn = self.fig.add_axes([0.75, 0.001, 0.08, 0.035])

        self.slider = Slider(self.ax_slider, 'Time', 0, TOTAL_TIME, valinit=0, valstep=0.2)
        self.slider.on_changed(self.on_slider_change)

        self.btn = Button(self.ax_btn, 'PLAY', color='#27ae60', hovercolor='#2ecc71')
        self.btn.label.set_fontweight('bold')
        self.btn.label.set_color('white')
        self.btn.on_clicked(self.on_btn_click)

        # Animation
        self.anim = FuncAnimation(self.fig, self.animate_frame,
                                  frames=int(TOTAL_TIME * 10),
                                  interval=100, repeat=True)
        self.anim.pause()

        # Initial draw
        self.update_display(0.0)

        print("\nReady! Click PLAY or drag the slider.")
        print("Watch the siphon REOPEN during wash steps!")

    def on_slider_change(self, val):
        if not self.animation_running:
            self.current_time = val
            self.update_display(val)

    def on_btn_click(self, event):
        if self.animation_running:
            self.animation_running = False
            self.anim.pause()
            self.btn.label.set_text('PLAY')
            self.btn.color = '#27ae60'
        else:
            self.current_time = 0.0
            self.slider.set_val(0.0)
            self.siphon_open_count = 0
            reset_triggered_valves()
            self.anim.frame_seq = self.anim.new_frame_seq()
            self.animation_running = True
            self.anim.resume()
            self.btn.label.set_text('PAUSE')
            self.btn.color = '#e74c3c'
        self.fig.canvas.draw_idle()

    def animate_frame(self, frame):
        if not self.animation_running:
            return

        self.current_time = (frame / 10.0) % TOTAL_TIME
        self.slider.set_val(self.current_time)
        self.update_display(self.current_time)

    def get_siphon_open_count(self, t):
        """Count how many times siphon has opened."""
        count = 0
        if t >= 0: count = 1    # First open: sample loading
        if t >= 18: count = 2   # Second open: wash 1
        if t >= 34: count = 3   # Third open: wash 2
        return count

    def update_display(self, t):
        freq = get_freq_at_time(t)
        step_name, step_detail = get_current_step(t)
        siphon_count = self.get_siphon_open_count(t)

        # Update figure title
        title = f"4-Valve ELISA Protocol with Reversible Siphon"
        if step_name:
            title += f"\n{step_name} ({step_detail})"
        self.fig.suptitle(title, fontsize=13, fontweight='bold', y=0.99)

        # Draw each valve
        for i, ax in enumerate(self.valve_axes):
            valve = VALVE_PROTOCOL[i]
            state = get_valve_state(i, freq, t)

            # Calculate transfer progress
            if state == 'active':
                if valve['type'] == 'siphon':
                    # Siphon opens multiple times
                    if t < 8:
                        transfer_progress = t / 8.0
                    elif 18 <= t < 24:
                        transfer_progress = (t - 18) / 6.0
                    elif 34 <= t < 40:
                        transfer_progress = (t - 34) / 6.0
                    else:
                        transfer_progress = 0.5
                else:
                    # Other valves
                    if valve['f_crit'] == 14.0 and 10 <= t < 16:
                        transfer_progress = (t - 10) / 6.0
                    elif valve['f_crit'] == 22.0 and 26 <= t < 32:
                        transfer_progress = (t - 26) / 6.0
                    elif valve['f_crit'] == 30.0 and 42 <= t < 48:
                        transfer_progress = (t - 42) / 6.0
                    else:
                        transfer_progress = 0.5
            elif state == 'completed':
                transfer_progress = 1.0
            else:
                transfer_progress = 0.0

            # Draw appropriate valve type
            if valve['type'] == 'siphon':
                draw_siphon_valve(ax, state, transfer_progress, siphon_count)
            elif valve['type'] == 'burst':
                draw_burst_valve(ax, state, transfer_progress)
            else:
                draw_cpdf_valve(ax, state, transfer_progress)

            # Title
            status_colors = {'active': '#27ae60', 'inactive': '#7f8c8d', 'completed': '#3498db'}
            title_color = '#2c3e50' if state != 'inactive' else '#95a5a6'
            title_weight = 'bold' if state == 'active' else 'normal'

            # Show state clearly
            if valve['type'] == 'siphon':
                state_label = 'OPEN' if state == 'active' else 'CLOSED'
                opens_text = f" (opened {siphon_count}x)" if siphon_count > 1 else ""
            else:
                state_label = state.upper()
                opens_text = ""

            title_line1 = f"{valve['name']}: {valve['type_name']}"
            title_line2 = f"{valve['reagent']} | $f_c$ = {valve['f_crit']:.0f} Hz"
            ax.set_title(f"{title_line1}\n{title_line2}", fontsize=10, fontweight=title_weight,
                        color=title_color, linespacing=1.2)

            # Status badge
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            badge_x = (xlim[0] + xlim[1]) / 2
            badge_y = ylim[0] - 0.08

            ax.text(badge_x, badge_y, f' {state_label}{opens_text} ', ha='center', va='center',
                    fontsize=10, fontweight='bold', color='white',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor=status_colors[state]),
                    clip_on=False)

        # Draw timeline
        self.draw_timeline(t, freq)

        self.fig.canvas.draw_idle()

    def draw_timeline(self, t, freq):
        ax = self.ax_timeline
        ax.clear()

        ax.set_facecolor('#f8f9fa')

        # Draw step backgrounds
        for t_start, t_end, name, detail, color in PROTOCOL_STEPS:
            ax.axvspan(t_start, t_end, alpha=0.5, color=color)
            ax.text((t_start + t_end)/2, 38, name.replace('Step ', '').split(':')[0],
                    ha='center', va='bottom', fontsize=7, fontweight='bold')

        # Frequency vs time
        times = np.linspace(0, TOTAL_TIME, 200)
        freqs = [get_freq_at_time(tt) for tt in times]
        ax.plot(times, freqs, color='#2c3e50', lw=2.5, zorder=5)

        # Critical frequency lines
        for v in VALVE_PROTOCOL:
            ax.axhline(v['f_crit'], color='#bdc3c7', ls='--', lw=1, alpha=0.7)

        # Current position
        ax.axvline(t, color='#e74c3c', lw=2, zorder=10)
        ax.plot(t, freq, 'ro', ms=8, zorder=11)

        # Siphon reopen annotations
        ax.annotate('Siphon\nREOPENS', xy=(18, 3), xytext=(18, 18),
                    fontsize=7, ha='center', color='#27ae60', fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='#27ae60', lw=1))
        ax.annotate('Siphon\nREOPENS', xy=(34, 3), xytext=(34, 18),
                    fontsize=7, ha='center', color='#27ae60', fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='#27ae60', lw=1))

        ax.set_xlim(0, TOTAL_TIME)
        ax.set_ylim(0, 40)
        ax.set_ylabel('f (Hz)', fontsize=9)
        ax.set_xticks([])
        ax.text(0.02, 0.5, f't={t:.1f}s  f={freq:.1f}Hz', transform=ax.transAxes,
                fontsize=9, fontweight='bold', va='center')

    def show(self):
        plt.show()


def main():
    demo = FourValveDemo()
    demo.show()


if __name__ == '__main__':
    main()
