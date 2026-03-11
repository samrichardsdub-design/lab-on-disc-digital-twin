"""
6-Valve Sequential ELISA Protocol Demo
=======================================

Shows 6 valves in a 2x3 grid, activating ONE AT A TIME as frequency ramps.
Each valve is labeled with its type and reagent.

Valve Types:
- Capillary Siphon (LOW-PASS): Opens at low freq, closes at high freq
- Capillary Burst (HIGH-PASS): Closed at low freq, opens at high freq
- CP-DF Siphon (HIGH-PASS): Closed at low freq, opens when gas compressed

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
# 6-VALVE PROTOCOL DEFINITION
# =============================================================================
VALVE_PROTOCOL = [
    {'name': 'Valve 1', 'type': 'siphon', 'type_name': 'Capillary Siphon',
     'f_crit': 8.0, 'reagent': 'Sample', 'behavior': 'LOW-PASS'},
    {'name': 'Valve 2', 'type': 'burst', 'type_name': 'Capillary Burst',
     'f_crit': 14.0, 'reagent': 'Wash 1', 'behavior': 'HIGH-PASS'},
    {'name': 'Valve 3', 'type': 'burst', 'type_name': 'Capillary Burst',
     'f_crit': 20.0, 'reagent': 'Primary Ab', 'behavior': 'HIGH-PASS'},
    {'name': 'Valve 4', 'type': 'burst', 'type_name': 'Capillary Burst',
     'f_crit': 26.0, 'reagent': 'Wash 2', 'behavior': 'HIGH-PASS'},
    {'name': 'Valve 5', 'type': 'burst', 'type_name': 'Capillary Burst',
     'f_crit': 32.0, 'reagent': 'Secondary Ab', 'behavior': 'HIGH-PASS'},
    {'name': 'Valve 6', 'type': 'cpdf', 'type_name': 'CP-DF Siphon',
     'f_crit': 38.0, 'reagent': 'Substrate', 'behavior': 'HIGH-PASS'},
]

# Protocol timing
TOTAL_TIME = 70.0

# Frequency sequence with spin-down at the end
FREQ_SEQUENCE = [
    (0, 5),      # Start at 5 Hz (Siphon OPEN)
    (6, 5),      # Hold - Sample transfers
    (8, 16),     # Ramp up - Siphon CLOSES, Burst 1 OPENS
    (14, 16),    # Hold - Wash 1 transfers
    (16, 22),    # Ramp up
    (22, 22),    # Hold - Primary Ab transfers
    (24, 28),    # Ramp up
    (30, 28),    # Hold - Wash 2 transfers
    (32, 34),    # Ramp up
    (38, 34),    # Hold - Secondary Ab transfers
    (40, 40),    # Ramp up - CP-DF OPENS
    (46, 40),    # Hold - Substrate transfers
    (48, 40),    # Protocol complete
    (52, 25),    # Spin down phase 1
    (56, 12),    # Spin down phase 2
    (60, 5),     # Back to start
    (70, 5),     # Hold at start
]


def get_freq_at_time(t):
    """Get frequency at time t based on protocol."""
    for i in range(len(FREQ_SEQUENCE) - 1):
        t1, f1 = FREQ_SEQUENCE[i]
        t2, f2 = FREQ_SEQUENCE[i + 1]
        if t1 <= t <= t2:
            frac = (t - t1) / (t2 - t1) if t2 > t1 else 0
            return f1 + frac * (f2 - f1)
    return FREQ_SEQUENCE[-1][1]


def get_valve_state(valve_idx, freq, t):
    """Determine valve state: 'inactive', 'active', or 'completed'"""
    valve = VALVE_PROTOCOL[valve_idx]
    f_crit = valve['f_crit']
    behavior = valve['behavior']

    # During spin-down, all valves completed
    if t > 50:
        return 'completed'

    if behavior == 'LOW-PASS':
        if freq < f_crit * 0.85:
            return 'active'
        elif freq > f_crit * 1.05:
            return 'completed'
        else:
            return 'active'
    else:
        # HIGH-PASS
        if valve_idx > 0:
            prev_valve = VALVE_PROTOCOL[valve_idx - 1]
            prev_f_crit = prev_valve['f_crit']
            if prev_valve['behavior'] == 'HIGH-PASS' and freq < prev_f_crit * 1.05:
                return 'inactive'

        if freq > f_crit * 1.05:
            if valve_idx < len(VALVE_PROTOCOL) - 1:
                next_f_crit = VALVE_PROTOCOL[valve_idx + 1]['f_crit']
                if freq > next_f_crit * 0.95:
                    return 'completed'
            return 'active'
        elif freq > f_crit * 0.85:
            return 'active'
        else:
            return 'inactive'


def get_active_valve_idx(freq, t=0):
    """Get index of currently active valve."""
    if t > 50:
        return 5

    if freq < VALVE_PROTOCOL[0]['f_crit'] * 1.1:
        return 0

    for i in range(len(VALVE_PROTOCOL) - 1, -1, -1):
        valve = VALVE_PROTOCOL[i]
        f_crit = valve['f_crit']
        if valve['behavior'] == 'HIGH-PASS' and freq > f_crit * 0.9:
            return i

    return 0


# =============================================================================
# CAPILLARY SIPHON SCHEMATIC (Based on polished version)
# =============================================================================

def draw_siphon_valve(ax, state, transfer_progress=0.0):
    """Draw capillary siphon valve - matches capillary_siphon_continuous_FINAL.py"""
    ax.clear()

    colors = COLORS_ACTIVE if state == 'active' else (COLORS_COMPLETED if state == 'completed' else COLORS_INACTIVE)
    lw = 2.0 if state == 'active' else 1.5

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
    if state == 'inactive':
        inlet_fill = 0.5
        meniscus_pos = 0.95  # At crest (ready to release)
        siphon_releasing = False
        vout_fill = 0.0
    elif state == 'active':
        inlet_fill = 0.5 - transfer_progress * 0.3
        meniscus_pos = 0.95
        siphon_releasing = True
        vout_fill = transfer_progress * 0.4
    else:  # completed
        inlet_fill = 0.2
        meniscus_pos = 0.3  # Dropped (valve closed)
        siphon_releasing = False
        vout_fill = 0.5

    h_left_liq = total_height * inlet_fill
    meniscus_y = meniscus_pos * right_vis_height

    # ==========================================================================
    # ISORADIAL CHANNEL
    # ==========================================================================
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

    # ==========================================================================
    # LEFT CHAMBER (INLET U_0)
    # ==========================================================================
    left_bottom = 0
    left_top = total_height

    # Liquid
    ax.fill([left_x, left_x + left_width, left_x + left_width, left_x],
            [left_bottom, left_bottom, h_left_liq, h_left_liq],
            color=colors['liquid'], alpha=0.85, zorder=2)
    # Headspace
    ax.fill([left_x, left_x + left_width, left_x + left_width, left_x],
            [h_left_liq, h_left_liq, left_top, left_top],
            color=colors['headspace'], zorder=2)

    # Walls with vent gap
    gap_size = 0.08
    gap_start = left_x + left_width/2 - gap_size/2
    gap_end = left_x + left_width/2 + gap_size/2

    ax.plot([left_x, left_x], [left_bottom, left_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([left_x, gap_start], [left_top, left_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([gap_end, left_x + left_width], [left_top, left_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([left_x + left_width, left_x + left_width], [left_top, left_bottom], color=colors['wall'], lw=lw, zorder=5)

    # U_0 label
    if inlet_fill > 0.15:
        ax.text(left_x + left_width/2, h_left_liq/2, r'$U_0$',
                ha='center', va='center', color='white', fontsize=10, fontweight='bold')

    # A_0 width label
    a0_y = left_top + 0.06
    ax.annotate('', xy=(left_x, a0_y), xytext=(left_x + left_width, a0_y),
                arrowprops=dict(arrowstyle='<->', color=colors['wall'], lw=1.2))
    ax.text(left_x + left_width/2, a0_y + 0.03, r'$A_0$',
            ha='center', va='bottom', fontsize=8, fontweight='bold', color=colors['wall'])

    # ==========================================================================
    # RIGHT CHAMBER (A_1 INBOUND)
    # ==========================================================================
    right_bottom = 0
    right_top = right_vis_height

    # Liquid up to meniscus
    if meniscus_y > 0.001:
        ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                [right_bottom, right_bottom, meniscus_y, meniscus_y],
                color=colors['liquid'], alpha=0.85, zorder=2)

    # Gas above meniscus
    if meniscus_y < right_top - 0.001:
        ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                [meniscus_y, meniscus_y, right_top, right_top],
                color=colors['gas'], alpha=0.7, zorder=2)

    # A_1 label
    a1_y = right_top + 0.06
    ax.annotate('', xy=(right_x, a1_y), xytext=(right_x + right_width, a1_y),
                arrowprops=dict(arrowstyle='<->', color=colors['wall'], lw=1.2))
    ax.text(right_x + right_width/2, a1_y + 0.03, r'$A_1$',
            ha='center', va='bottom', fontsize=8, fontweight='bold', color=colors['wall'])

    # ==========================================================================
    # SIPHON PATH (horizontal + down leg)
    # ==========================================================================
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

    # Chamber walls
    ax.plot([right_x, right_x], [right_bottom, right_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([right_x, right_x + right_width], [right_top, right_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([right_x + right_width, right_x + right_width], [right_bottom, h_y_bot], color=colors['wall'], lw=lw, zorder=5)

    # Crest marker (purple)
    ax.plot([right_x - 0.02, right_x + right_width + 0.02], [right_top, right_top],
            color=colors['crest'], lw=3, zorder=9)

    # Horizontal siphon
    ax.fill([h_x1, h_x2, h_x2, h_x1], [h_y_bot, h_y_bot, h_y_top, h_y_top],
            color=siphon_color, alpha=siphon_alpha, zorder=2)

    # Down leg
    ax.fill([dn_x_left, dn_x_right, dn_x_right, dn_x_left],
            [dn_y_bot, dn_y_bot, dn_y_top, dn_y_top],
            color=siphon_color, alpha=siphon_alpha, zorder=2)

    ax.plot([right_x + right_width, h_x2], [h_y_top, h_y_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([h_x2, h_x2], [h_y_top, dn_y_bot], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([h_x1, dn_x_left], [h_y_bot, h_y_bot], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([dn_x_left, dn_x_left], [dn_y_top, dn_y_bot], color=colors['wall'], lw=lw, zorder=5)

    # ==========================================================================
    # V_OUT CHAMBER
    # ==========================================================================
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
                    arrowprops=dict(arrowstyle='->', color='white', lw=2))

    ax.set_xlim(-0.55, 0.75)
    ax.set_ylim(-0.15, 1.15)
    ax.set_aspect('equal')
    ax.axis('off')


# =============================================================================
# CAPILLARY BURST SCHEMATIC (Based on polished version)
# =============================================================================

def draw_burst_valve(ax, state, transfer_progress=0.0):
    """Draw capillary burst valve - matches capillary_burst_valve_polished.py"""
    ax.clear()

    colors = COLORS_ACTIVE if state == 'active' else (COLORS_COMPLETED if state == 'completed' else COLORS_INACTIVE)
    lw = 2.0 if state == 'active' else 1.5

    # Compact dimensions
    ch_w = 0.5
    constr_w = 0.14
    x_l, x_r = 0.0, ch_w
    x_c = ch_w / 2
    x_cl, x_cr = x_c - constr_w/2, x_c + constr_w/2

    # Y positions
    y_top = 1.3
    y_r0 = 1.15
    y_R = 0.45
    y_constr_bot = 0.30
    y_out_bot = 0.0

    # Fill levels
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

    # ==========================================================================
    # WALLS
    # ==========================================================================
    # Top chamber walls with vent gap
    gap_size = 0.06
    gap_start = x_c - gap_size/2
    gap_end = x_c + gap_size/2
    ax.plot([x_l, x_l], [y_top, y_R], color=colors['wall'], lw=lw)
    ax.plot([x_l, gap_start], [y_top, y_top], color=colors['wall'], lw=lw)
    ax.plot([gap_end, x_r], [y_top, y_top], color=colors['wall'], lw=lw)
    ax.plot([x_r, x_r], [y_top, y_R], color=colors['wall'], lw=lw)

    # Constriction (red - hydrophobic)
    ax.plot([x_l, x_cl], [y_R, y_R], color=colors['constriction'], lw=lw+0.5)
    ax.plot([x_r, x_cr], [y_R, y_R], color=colors['constriction'], lw=lw+0.5)
    ax.plot([x_cl, x_cl], [y_R, y_constr_bot], color=colors['constriction'], lw=lw+1)
    ax.plot([x_cr, x_cr], [y_R, y_constr_bot], color=colors['constriction'], lw=lw+1)
    ax.plot([x_cl, x_l], [y_constr_bot, y_constr_bot], color=colors['constriction'], lw=lw+0.5)
    ax.plot([x_cr, x_r], [y_constr_bot, y_constr_bot], color=colors['constriction'], lw=lw+0.5)

    # Outlet walls
    ax.plot([x_l, x_l], [y_constr_bot, y_out_bot], color=colors['wall'], lw=lw)
    ax.plot([x_r, x_r], [y_constr_bot, y_out_bot], color=colors['wall'], lw=lw)
    ax.plot([x_l, x_r], [y_out_bot, y_out_bot], color=colors['wall'], lw=lw)

    # ==========================================================================
    # FILL REGIONS
    # ==========================================================================
    # Headspace
    if y_r0 - y_liq_top > 0.02:
        ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                [y_liq_top, y_liq_top, y_r0, y_r0],
                color=colors['headspace'], zorder=1)

    if not burst:
        # RETAIN STATE - liquid in inlet only
        if h_inlet_vis > 0.02:
            ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                    [y_R, y_R, y_liq_top, y_liq_top],
                    color=colors['liquid'], alpha=0.9, zorder=2)
        # Outlet empty
        ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                [y_out_bot+pad, y_out_bot+pad, y_constr_bot-pad, y_constr_bot-pad],
                color=colors['outlet'], alpha=0.5, zorder=1)
    else:
        # BURST STATE
        if h_inlet_vis > 0.02:
            ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                    [y_R, y_R, y_liq_top, y_liq_top],
                    color=colors['liquid'], alpha=0.9, zorder=2)
        # Liquid in constriction
        ax.fill([x_cl+pad, x_cr-pad, x_cr-pad, x_cl+pad],
                [y_constr_bot, y_constr_bot, y_R, y_R],
                color=colors['metered'], alpha=0.9, zorder=2)
        # Metered volume in outlet
        if h_outlet_vis > 0.02:
            ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                    [y_out_bot+pad, y_out_bot+pad, y_out_bot+h_outlet_vis, y_out_bot+h_outlet_vis],
                    color=colors['metered'], alpha=0.8, zorder=2)

    # ==========================================================================
    # LABELS
    # ==========================================================================
    if inlet_fill > 0.15:
        ax.text(x_c, y_R + h_inlet_vis/2, r'$U_0$', ha='center', va='center',
                fontsize=9, color='white', fontweight='bold')

    ax.text(x_c, (y_constr_bot+y_out_bot)/2, r'$V_{out}$', ha='center', va='center',
            fontsize=7, color='#555')

    # A_0 width label
    a0_y = y_r0 + 0.08
    ax.annotate('', xy=(x_l, a0_y), xytext=(x_r, a0_y),
                arrowprops=dict(arrowstyle='<->', color=colors['wall'], lw=1.2))
    ax.text(x_c, a0_y + 0.04, r'$A_0$',
            ha='center', va='bottom', fontsize=8, fontweight='bold', color=colors['wall'])

    # D label at constriction
    d_arrow_y = (y_R + y_constr_bot) / 2
    ax.text(x_cr + 0.04, d_arrow_y, r'$D$', ha='left', va='center',
            fontsize=8, color=colors['constriction'], fontweight='bold')

    # Flow arrow when active
    if state == 'active' and transfer_progress > 0.1 and transfer_progress < 0.9:
        ax.annotate('', xy=(x_c, y_out_bot + h_outlet_vis + 0.03),
                    xytext=(x_c, y_R + h_inlet_vis * 0.5),
                    arrowprops=dict(arrowstyle='->', color='white', lw=2))

    ax.set_xlim(-0.15, 0.65)
    ax.set_ylim(-0.1, 1.45)
    ax.set_aspect('equal')
    ax.axis('off')


# =============================================================================
# CP-DF SIPHON SCHEMATIC (Based on polished version)
# =============================================================================

def draw_cpdf_valve(ax, state, transfer_progress=0.0):
    """Draw CP-DF siphon valve - matches cp_df_siphon_valve_polished.py"""
    ax.clear()

    colors = COLORS_ACTIVE if state == 'active' else (COLORS_COMPLETED if state == 'completed' else COLORS_INACTIVE)
    lw = 2.0 if state == 'active' else 1.5

    # Layout
    left_width = 0.28
    right_width = 0.18
    iso_height = 0.08
    gap = 0.45
    total_height = 1.0
    right_vis_height = total_height * 0.80

    left_x = -gap/2 - left_width
    right_x = gap/2

    # Fill levels
    if state == 'inactive':
        inlet_fill = 0.55
        comp_liq_fill = 0.35
        gas_ratio = 0.90
        vout_fill = 0.0
    elif state == 'active':
        inlet_fill = 0.55 * (1 - transfer_progress * 0.6)
        comp_liq_fill = 0.35 + transfer_progress * 0.3
        gas_ratio = 0.90 - transfer_progress * 0.4
        vout_fill = transfer_progress * 0.5
    else:  # completed
        inlet_fill = 0.15
        comp_liq_fill = 0.15
        gas_ratio = 0.50
        vout_fill = 0.65

    h_left_liq = total_height * inlet_fill

    # Gas color (darkens when compressed)
    if state == 'active':
        comp_frac = min(1.0, transfer_progress * 1.5)
        gas_rgb = np.array([0.66, 0.90, 0.81]) * (1 - comp_frac * 0.6) + np.array([0.1, 0.35, 0.1]) * comp_frac * 0.6
        gas_color = tuple(gas_rgb)
    else:
        gas_color = colors['gas']

    # ==========================================================================
    # ISORADIAL CHANNEL
    # ==========================================================================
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

    # ==========================================================================
    # LEFT CHAMBER (INLET U_0)
    # ==========================================================================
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
        ax.text(left_x + left_width/2, h_left_liq/2, r'$U_0$',
                ha='center', va='center', color='white', fontsize=10, fontweight='bold')

    # ==========================================================================
    # RIGHT CHAMBER (COMPRESSION V_C)
    # ==========================================================================
    right_bottom = 0
    right_top = right_vis_height

    comp_height = right_top - right_bottom
    liq_height = comp_liq_fill * comp_height
    gas_height = (1 - comp_liq_fill) * comp_height

    # Liquid at bottom
    ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
            [right_bottom, right_bottom, right_bottom + liq_height, right_bottom + liq_height],
            color=colors['liquid'], alpha=0.85, zorder=2)
    # Gas above
    ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
            [right_bottom + liq_height, right_bottom + liq_height, right_top, right_top],
            color=gas_color, alpha=0.9, zorder=2)

    if comp_liq_fill > 0.15:
        ax.text(right_x + right_width/2, liq_height/2, r'$V_C$',
                ha='center', va='center', color='white', fontsize=9, fontweight='bold')

    # ==========================================================================
    # SIPHON PATH (horizontal + down)
    # ==========================================================================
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

    # V_C walls
    ax.plot([right_x, right_x], [right_bottom, right_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([right_x, right_x + right_width], [right_top, right_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([right_x + right_width, right_x + right_width], [right_bottom, h_y_bot], color=colors['wall'], lw=lw, zorder=5)

    # Crest marker (purple triangles)
    marker_sz = 0.035
    ax.fill([right_x - 0.01, right_x + marker_sz, right_x - 0.01],
            [right_top + marker_sz/2, right_top, right_top - marker_sz/2],
            color=colors['crest'], zorder=6)

    # Horizontal siphon (filled with gas)
    ax.fill([h_x1, h_x2, h_x2, h_x1], [h_y_bot, h_y_bot, h_y_top, h_y_top],
            color=gas_color, alpha=0.85, zorder=2)
    # Down leg
    ax.fill([dn_x_left, dn_x_right, dn_x_right, dn_x_left],
            [dn_y_bot, dn_y_bot, dn_y_top, dn_y_top],
            color=gas_color, alpha=0.85, zorder=2)

    ax.plot([right_x + right_width, h_x2], [h_y_top, h_y_top], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([h_x2, h_x2], [h_y_top, dn_y_bot], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([h_x1, dn_x_left], [h_y_bot, h_y_bot], color=colors['wall'], lw=lw, zorder=5)
    ax.plot([dn_x_left, dn_x_left], [dn_y_top, dn_y_bot], color=colors['wall'], lw=lw, zorder=5)

    # ==========================================================================
    # V_OUT CHAMBER
    # ==========================================================================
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

    # DF marker (red line)
    ax.plot([dn_x_left - 0.01, dn_x_right + 0.01], [vout_y_top, vout_y_top],
            color='#e74c3c', lw=3.5, zorder=6)
    ax.text(dn_x_right + 0.04, vout_y_top, 'DF', fontsize=8, fontweight='bold',
            color='#e74c3c', ha='left', va='center')

    ax.text((vout_x_left + vout_x_right)/2, (vout_y_top + vout_bottom_y)/2, r'$V_{out}$',
            ha='center', va='center', fontsize=7, fontweight='bold', color='#555')

    # Flow arrows when active
    if state == 'active' and transfer_progress > 0.1:
        ax.annotate('', xy=(h_x2 - 0.02, (h_y_top + h_y_bot)/2),
                    xytext=(h_x1 + 0.02, (h_y_top + h_y_bot)/2),
                    arrowprops=dict(arrowstyle='->', color='white', lw=1.5))

    ax.set_xlim(-0.55, 0.78)
    ax.set_ylim(-0.15, 1.1)
    ax.set_aspect('equal')
    ax.axis('off')


# =============================================================================
# MAIN APPLICATION
# =============================================================================

class SixValveDemo:
    def __init__(self):
        print("=" * 60)
        print("6-VALVE SEQUENTIAL ELISA PROTOCOL DEMO")
        print("=" * 60)

        for i, v in enumerate(VALVE_PROTOCOL):
            print(f"  Valve {i+1}: {v['reagent']:15s} | {v['type_name']:18s} | f_crit = {v['f_crit']:5.1f} Hz")

        print("=" * 60)

        self.current_time = 0.0
        self.animation_running = False

        # Create figure
        self.fig = plt.figure(figsize=(16, 10))
        self.fig.patch.set_facecolor('white')
        self.fig.suptitle('6-Valve Sequential ELISA Protocol', fontsize=14, fontweight='bold')

        # Create 2x3 grid for valve panels
        self.valve_axes = []
        positions = [
            [0.02, 0.52, 0.31, 0.42],   # Valve 1
            [0.35, 0.52, 0.31, 0.42],   # Valve 2
            [0.68, 0.52, 0.31, 0.42],   # Valve 3
            [0.02, 0.10, 0.31, 0.40],   # Valve 4
            [0.35, 0.10, 0.31, 0.40],   # Valve 5
            [0.68, 0.10, 0.31, 0.40],   # Valve 6
        ]

        for i, pos in enumerate(positions):
            ax = self.fig.add_axes(pos)
            self.valve_axes.append(ax)

        # Timeline
        self.ax_timeline = self.fig.add_axes([0.08, 0.01, 0.55, 0.07])

        # Slider and button
        self.ax_slider = self.fig.add_axes([0.68, 0.035, 0.20, 0.02])
        self.ax_btn = self.fig.add_axes([0.90, 0.025, 0.07, 0.04])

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
            # Reset to beginning when starting playback
            self.current_time = 0.0
            self.slider.set_val(0.0)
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

    def update_display(self, t):
        freq = get_freq_at_time(t)
        active_idx = get_active_valve_idx(freq, t)

        # Draw each valve
        for i, ax in enumerate(self.valve_axes):
            valve = VALVE_PROTOCOL[i]
            state = get_valve_state(i, freq, t)

            # Calculate transfer progress
            if state == 'active':
                valve_start_times = [0, 8, 16, 24, 32, 40]
                if i < len(valve_start_times):
                    time_in_step = t - valve_start_times[i]
                    transfer_progress = min(1.0, max(0.0, time_in_step / 6.0))
                else:
                    transfer_progress = 0.5
            elif state == 'completed':
                transfer_progress = 1.0
            else:
                transfer_progress = 0.0

            # Draw appropriate valve type
            if valve['type'] == 'siphon':
                draw_siphon_valve(ax, state, transfer_progress)
            elif valve['type'] == 'burst':
                draw_burst_valve(ax, state, transfer_progress)
            else:  # cpdf
                draw_cpdf_valve(ax, state, transfer_progress)

            # Add title with valve type and reagent name
            status_colors = {'active': '#27ae60', 'inactive': '#95a5a6', 'completed': '#3498db'}
            title_color = '#2c3e50' if state != 'inactive' else '#95a5a6'
            title_weight = 'bold' if state == 'active' else 'normal'

            # Multi-line title: Valve name + type, then reagent and f_crit
            title_line1 = f"{valve['name']}: {valve['type_name']}"
            title_line2 = f"{valve['reagent']} | $f_c$ = {valve['f_crit']:.0f} Hz ({valve['behavior']})"
            ax.set_title(f"{title_line1}\n{title_line2}", fontsize=9, fontweight=title_weight,
                        color=title_color, linespacing=1.2)

            # Status badge
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            badge_x = (xlim[0] + xlim[1]) / 2
            badge_y = ylim[0] - 0.05

            status_text = state.upper()
            ax.text(badge_x, badge_y, f' {status_text} ', ha='center', va='center',
                    fontsize=9, fontweight='bold', color='white',
                    bbox=dict(boxstyle='round,pad=0.15', facecolor=status_colors[state]),
                    clip_on=False)

        # Draw timeline
        self.draw_timeline(t, freq, active_idx)

        self.fig.canvas.draw_idle()

    def draw_timeline(self, t, freq, active_idx):
        ax = self.ax_timeline
        ax.clear()

        ax.set_facecolor('#f8f9fa')

        # Frequency vs time
        times = np.linspace(0, TOTAL_TIME, 200)
        freqs = [get_freq_at_time(tt) for tt in times]
        ax.plot(times, freqs, color='#2c3e50', lw=2, zorder=5)

        # Critical frequency lines
        for i, v in enumerate(VALVE_PROTOCOL):
            color = '#27ae60' if i == active_idx else '#bdc3c7'
            ax.axhline(v['f_crit'], color=color, ls='--', lw=1, alpha=0.7)
            ax.text(TOTAL_TIME + 1, v['f_crit'], f"V{i+1}", fontsize=7, va='center', color=color)

        # Current position
        ax.axvline(t, color='#e74c3c', lw=2, zorder=10)
        ax.plot(t, freq, 'ro', ms=8, zorder=11)

        ax.set_xlim(0, TOTAL_TIME + 5)
        ax.set_ylim(0, 45)
        ax.set_xlabel('Time (s)', fontsize=9)
        ax.set_ylabel('f (Hz)', fontsize=9)
        ax.grid(True, alpha=0.3)

        # Current info
        ax.text(0.5, 0.95, f't = {t:.1f}s | f = {freq:.1f} Hz | Active: Valve {active_idx + 1}',
                transform=ax.transAxes, ha='center', va='top', fontsize=9, fontweight='bold')

    def show(self):
        plt.show()


def main():
    demo = SixValveDemo()
    demo.show()


if __name__ == '__main__':
    main()
