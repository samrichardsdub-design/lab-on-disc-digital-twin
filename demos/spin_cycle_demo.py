"""
Multiplexed Spin Cycle Animation - Lab-on-a-Disc ELISA Protocol Demo
=====================================================================

Shows all THREE valves operating simultaneously during a 3-step ELISA bioassay:
1. Capillary Siphon (LOW-PASS) - Eq. 19 - f_crit ~ 8.1 Hz
2. Capillary Burst (HIGH-PASS) - Eq. 12 - f_crit ~ 12.6 Hz
3. CP-DF Siphon (HIGH-PASS) - Eq. 23 - f_crit ~ 22.1 Hz

Based on Ducree 2021: "Systematic review of centrifugal valving..."
Microsystems & Nanoengineering 7:104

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
from dataclasses import dataclass
from scipy.optimize import brentq

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================
RHO = 1000.0          # kg/m^3, water density
SIGMA = 0.072         # N/m, surface tension
P0 = 101325.0         # Pa, atmospheric pressure
VISCOSITY = 0.001     # Pa*s

# =============================================================================
# CP-DF MODULE-LEVEL CONSTANTS (MUST be defined before functions)
# =============================================================================
R_DEFAULT = 30e-3         # m
Z_DEFAULT = 10e-3         # m
V_C_DEFAULT = 200e-9      # m^3
U0_DEFAULT = 100e-9       # m^3
d0 = 1.0e-3               # m - inlet depth
w0 = 5.0e-3               # m - inlet width
A0 = d0 * w0              # m^2 - inlet cross-section
L_ISO = 15e-3             # m - isoradial length
U_ISO = d0 * 1e-3 * L_ISO # m^3 - CRITICAL: NOT d_siphon * w_siphon
d_siphon = 0.5e-3         # m - siphon depth
w_siphon = 0.8e-3         # m - siphon width
A_siphon = d_siphon * w_siphon  # m^2

# Burst valve constants
CHANNEL_DEPTH = 1e-3      # m

# =============================================================================
# MERGED COLORS DICT
# =============================================================================
COLORS = {
    'liquid': '#3498db',
    'headspace': '#f8f9fa',
    'wall': '#2c3e50',
    'disc': '#ecf0f1',
    'channel': '#e8e8e8',
    'gas_light': '#a8e6cf',
    'gas_dark': '#1c5f1c',
    'crest': '#9b59b6',
    'meniscus': '#e74c3c',
    'cap_arrow': '#9b59b6',
    'cf_arrow': '#e74c3c',
    'gas_arrow': '#27ae60',
    'r0_color': '#e67e22',
    'text': '#2c3e50',
    'constriction': '#e74c3c',
    'outlet': '#a8e6cf',
    'metered': '#2ecc71',
    'residual': '#e67e22',
    'dim': '#7f8c8d',
    'arrow_fill': '#5dade2',
}

# =============================================================================
# CAPILLARY SIPHON - Geometry and Physics (from capillary_siphon_continuous_FINAL.py)
# =============================================================================

@dataclass
class Geometry:
    R: float = 0.030          # m, radial position (30 mm)
    Z: float = 0.010          # m, siphon crest height (10 mm)
    d: float = 0.5e-3         # m, channel depth
    w: float = 0.8e-3         # m, channel width
    d0: float = 1.0e-3        # m, inlet depth
    w0: float = 5.0e-3        # m, inlet width
    L_iso: float = 15.0e-3    # m, isoradial length
    theta: float = 30.0       # degrees, contact angle
    R_cham: float = 0.045     # m, receiving chamber

    @property
    def R_crest(self):
        return self.R - self.Z

    @property
    def A0(self):
        return self.d0 * self.w0

    @property
    def A1(self):
        return self.d * self.w

    @property
    def D_h(self):
        return 2 * self.d * self.w / (self.d + self.w)

    @property
    def U_iso(self):
        return self.L_iso * self.d * self.w


def calc_siphon_critical_frequency(g, U0):
    """Calculate critical frequency for capillary siphon (Eq. 19)."""
    U_inlet = U0 - g.U_iso
    h_inlet = U_inlet / g.A0 if U_inlet > 0 else 0
    r0 = g.R - h_inlet
    r_front = g.R_crest

    delta_r = g.R - r_front  # = Z
    r_bar = 0.5 * (r0 + r_front)

    theta_rad = np.radians(g.theta)
    numerator = 4 * SIGMA * np.cos(theta_rad)
    denominator = g.D_h * RHO * r_bar * delta_r

    if denominator <= 0:
        return float('inf')

    omega_sq = numerator / denominator
    return np.sqrt(max(0, omega_sq)) / (2 * np.pi)


def calc_siphon_meniscus_positions(g, U0, freq, f_crit):
    """Calculate meniscus positions with volume conservation."""
    U_iso = g.U_iso
    U_available = U0 - U_iso
    U_A1_full = g.A1 * g.Z

    if freq <= 0.1:
        meniscus_pos = 1.0
    elif freq <= f_crit:
        meniscus_pos = 1.0
    else:
        meniscus_pos = (f_crit / freq) ** 2
        meniscus_pos = max(0.0, min(1.0, meniscus_pos))

    U_in_A1 = meniscus_pos * U_A1_full
    U_in_inlet = U_available - U_in_A1
    U_in_inlet = max(0, U_in_inlet)

    h_inlet = U_in_inlet / g.A0
    h_inlet_max = g.R - g.R_crest
    h_inlet = min(h_inlet, h_inlet_max)

    r0 = g.R - h_inlet
    r1 = g.R - meniscus_pos * g.Z
    h_inlet_frac = h_inlet / h_inlet_max if h_inlet_max > 0 else 0

    return r0, r1, h_inlet_frac, meniscus_pos


def draw_siphon_schematic(ax, freq, g, U0, f_crit):
    """Draw capillary siphon schematic - exact copy from source."""
    ax.clear()

    r0, r1, h_inlet_frac, meniscus_pos = calc_siphon_meniscus_positions(g, U0, freq, f_crit)
    is_releasing = meniscus_pos >= 0.95

    # Layout
    left_width = 0.28
    right_width = 0.20
    iso_height = 0.08
    gap = 0.40
    total_height = 1.0
    right_vis_height = total_height * 0.85

    left_x = -gap/2 - left_width
    right_x = gap/2
    lw = 1.8

    # Isoradial channel
    iso_left = left_x
    iso_right = right_x + right_width
    iso_bottom = -iso_height
    iso_top = 0

    ax.fill([iso_left, iso_right, iso_right, iso_left],
            [iso_bottom, iso_bottom, iso_top, iso_top],
            color=COLORS['channel'], zorder=1)
    ax.fill([iso_left, iso_right, iso_right, iso_left],
            [iso_bottom, iso_bottom, iso_top, iso_top],
            color=COLORS['liquid'], alpha=0.7, zorder=2)

    ax.plot([iso_left, iso_left], [iso_top, iso_bottom], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([iso_left, iso_right], [iso_bottom, iso_bottom], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([iso_right, iso_right], [iso_bottom, iso_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([left_x + left_width, right_x], [iso_top, iso_top], color=COLORS['wall'], lw=lw, zorder=5)

    # Left chamber (inlet U_0)
    left_bottom = 0
    left_top = total_height

    base_inlet_frac = 0.5
    max_inlet_frac = 0.85
    inlet_fill_frac = base_inlet_frac + (1 - meniscus_pos) * (max_inlet_frac - base_inlet_frac)
    h_left_liq = total_height * inlet_fill_frac

    ax.fill([left_x, left_x + left_width, left_x + left_width, left_x],
            [left_bottom, left_bottom, h_left_liq, h_left_liq],
            color=COLORS['liquid'], alpha=0.85, zorder=2)
    ax.fill([left_x, left_x + left_width, left_x + left_width, left_x],
            [h_left_liq, h_left_liq, left_top, left_top],
            color=COLORS['headspace'], zorder=2)

    gap_size = 0.08
    gap_start = left_x + left_width/2 - gap_size/2
    gap_end = left_x + left_width/2 + gap_size/2

    ax.plot([left_x, left_x], [left_bottom, left_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([left_x, gap_start], [left_top, left_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([gap_end, left_x + left_width], [left_top, left_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([left_x + left_width, left_x + left_width], [left_top, left_bottom], color=COLORS['wall'], lw=lw, zorder=5)

    ax.text(left_x + left_width/2, h_left_liq/2, r'$U_0$',
            ha='center', va='center', color='white', fontsize=11, fontweight='bold')

    # Right chamber (A_1 inbound)
    right_bottom = 0
    right_top = right_vis_height
    meniscus_y = meniscus_pos * right_vis_height

    if meniscus_y > 0.001:
        ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                [right_bottom, right_bottom, meniscus_y, meniscus_y],
                color=COLORS['liquid'], alpha=0.85, zorder=2)

    if meniscus_y < right_top - 0.001:
        ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                [meniscus_y, meniscus_y, right_top, right_top],
                color=COLORS['gas_light'], alpha=0.7, zorder=2)

    # Siphon path
    ch_w = right_width / 2.2
    h_x1 = right_x + right_width
    h_x2 = h_x1 + 0.28
    h_y_top = right_top
    h_y_bot = right_top - ch_w

    vout_w = left_width * 0.85
    vout_x_center = h_x2 - ch_w / 2
    vout_x_left = vout_x_center - vout_w / 2
    vout_x_right = vout_x_center + vout_w / 2

    down_leg_length = h_y_bot - (-iso_height)
    vout_y_top = 0 + down_leg_length / 3
    vout_bottom_y = -iso_height

    dn_x_left = h_x2 - ch_w
    dn_x_right = h_x2
    dn_y_top = h_y_bot
    dn_y_bot = vout_y_top

    siphon_color = COLORS['liquid'] if is_releasing else COLORS['gas_light']
    siphon_alpha = 0.85 if is_releasing else 0.7

    ax.plot([right_x, right_x], [right_bottom, right_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([right_x, right_x + right_width], [right_top, right_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([right_x + right_width, right_x + right_width], [right_bottom, h_y_bot], color=COLORS['wall'], lw=lw, zorder=5)

    ax.fill([h_x1, h_x2, h_x2, h_x1], [h_y_bot, h_y_bot, h_y_top, h_y_top],
            color=siphon_color, alpha=siphon_alpha, zorder=2)
    ax.fill([dn_x_left, dn_x_right, dn_x_right, dn_x_left],
            [dn_y_bot, dn_y_bot, dn_y_top, dn_y_top],
            color=siphon_color, alpha=siphon_alpha, zorder=2)

    ax.plot([right_x + right_width, h_x2], [h_y_top, h_y_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([h_x2, h_x2], [h_y_top, dn_y_bot], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([h_x1, dn_x_left], [h_y_bot, h_y_bot], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([dn_x_left, dn_x_left], [dn_y_top, dn_y_bot], color=COLORS['wall'], lw=lw, zorder=5)

    # V_out chamber
    vout_liquid = 0.12 if is_releasing else 0
    ax.fill([vout_x_left, vout_x_right, vout_x_right, vout_x_left],
            [vout_bottom_y, vout_bottom_y, vout_y_top, vout_y_top],
            color=COLORS['headspace'], alpha=0.5, zorder=1)

    if vout_liquid > 0.01:
        ax.fill([vout_x_left, vout_x_right, vout_x_right, vout_x_left],
                [vout_bottom_y, vout_bottom_y, vout_bottom_y + vout_liquid, vout_bottom_y + vout_liquid],
                color=COLORS['liquid'], alpha=0.85, zorder=3)

    ax.plot([vout_x_left, vout_x_left], [vout_y_top, vout_bottom_y], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([vout_x_left, vout_x_right], [vout_bottom_y, vout_bottom_y], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([vout_x_right, vout_x_right], [vout_bottom_y, vout_y_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([vout_x_left, dn_x_left], [vout_y_top, vout_y_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([dn_x_right, vout_x_right], [vout_y_top, vout_y_top], color=COLORS['wall'], lw=lw, zorder=5)

    ax.text((vout_x_left + vout_x_right)/2, (vout_y_top + vout_bottom_y)/2, r'$V_{out}$',
            ha='center', va='center', fontsize=9, fontweight='bold', color='#555')

    # Meniscus line
    ax.plot([right_x - 0.015, right_x + right_width + 0.015],
            [meniscus_y, meniscus_y],
            color=COLORS['meniscus'], lw=3.5, zorder=10, solid_capstyle='round')

    # Crest line
    ax.plot([right_x - 0.02, right_x + right_width + 0.02],
            [right_top, right_top],
            color=COLORS['crest'], lw=3, zorder=9, solid_capstyle='round')
    ax.text(right_x + right_width + 0.04, right_top, 'crest',
            ha='left', va='center', fontsize=9, color=COLORS['crest'], fontweight='bold')

    ax.set_xlim(-0.85, 1.0)
    ax.set_ylim(-0.35, total_height + 0.15)
    ax.set_aspect('equal')
    ax.axis('off')


# =============================================================================
# CAPILLARY BURST - Physics (from capillary_burst_valve_polished.py)
# =============================================================================

def burst_centrifugal_pressure(r_mean, delta_r, rho, omega):
    """Centrifugal pressure (Eq. 3)."""
    return rho * r_mean * delta_r * omega**2


def burst_capillary_pressure(diameter, contact_angle_deg, sigma=SIGMA):
    """Capillary pressure (Eq. 6)."""
    if diameter <= 0:
        return 0.0
    theta = np.deg2rad(contact_angle_deg)
    return (4.0 * sigma / diameter) * np.cos(theta)


def burst_critical_frequency(r_mean, delta_r, diameter, contact_angle_deg, rho=RHO, sigma=SIGMA):
    """Critical burst frequency (Eq. 12)."""
    theta = np.deg2rad(contact_angle_deg)
    cos_theta = np.cos(theta)
    numerator = -4.0 * sigma * cos_theta
    denominator = rho * r_mean * delta_r * diameter

    if denominator <= 0 or numerator < 0:
        return np.nan
    return np.sqrt(numerator / denominator)


def compute_burst_model(r_inlet, r_constriction, inlet_width, constriction_diameter,
                        contact_angle_deg, liquid_volume, depth=CHANNEL_DEPTH,
                        f_min=0.0, f_max=60.0, n_points=200, sigma=SIGMA, rho=RHO):
    """Compute burst valve model."""
    A_inlet = inlet_width * depth
    h_liquid = liquid_volume / A_inlet
    r_front = r_constriction
    r_rear = r_constriction - h_liquid

    if r_rear < r_inlet:
        r_rear = r_inlet
        h_liquid = r_constriction - r_rear
        actual_volume = A_inlet * h_liquid
    else:
        actual_volume = liquid_volume

    r_mean = 0.5 * (r_front + r_rear)
    delta_r = r_front - r_rear

    p_cap = burst_capillary_pressure(constriction_diameter, contact_angle_deg, sigma)
    p_cap_barrier = abs(p_cap)

    omega_crit = burst_critical_frequency(r_mean, delta_r, constriction_diameter,
                                          contact_angle_deg, rho, sigma)
    f_crit = omega_crit / (2 * np.pi) if not np.isnan(omega_crit) else np.nan

    freqs = np.linspace(f_min, f_max, n_points)
    results = {'p_cf': [], 'p_cap': [], 'p_net': [], 'burst': [], 'valid': []}

    for f in freqs:
        omega = 2 * np.pi * f
        p_cf = burst_centrifugal_pressure(r_mean, delta_r, rho, omega)
        results['p_cf'].append(p_cf)
        results['p_cap'].append(p_cap_barrier)
        results['p_net'].append(p_cf - p_cap_barrier)
        results['burst'].append(1.0 if p_cf >= p_cap_barrier else 0.0)
        results['valid'].append(1.0)

    return {
        'freqs': freqs,
        **{f'{k}_arr': np.array(v) for k, v in results.items()},
        'r_inlet': r_inlet, 'r_constriction': r_constriction,
        'inlet_width': inlet_width, 'constriction_diameter': constriction_diameter,
        'contact_angle': contact_angle_deg, 'depth': depth, 'A_inlet': A_inlet,
        'liquid_volume': liquid_volume, 'actual_volume': actual_volume,
        'r_front': r_front, 'r_rear': r_rear,
        'r_mean': r_mean, 'delta_r': delta_r, 'h_liquid': h_liquid,
        'p_cap': p_cap, 'p_cap_barrier': p_cap_barrier,
        'f_crit': f_crit, 'omega_crit': omega_crit, 'sigma': sigma, 'rho': rho,
    }


def draw_burst_schematic(ax, model, idx):
    """Draw capillary burst valve schematic."""
    ax.clear()

    f_sel = model['freqs'][idx]
    f_crit = model['f_crit']
    burst = f_sel > f_crit if not np.isnan(f_crit) else False

    V_total = model['liquid_volume']
    A_inlet = model['A_inlet']
    H_chamber = model['r_constriction'] - model['r_inlet']

    if burst:
        V_inlet = V_total * 0.2
        V_outlet = V_total * 0.8
    else:
        V_inlet = V_total
        V_outlet = 0.0

    h_inlet = V_inlet / A_inlet if A_inlet > 0 else 0
    h_outlet = V_outlet / A_inlet if A_inlet > 0 else 0

    ax.set_xlim(-0.5, 1.2)
    ax.set_ylim(-0.4, 1.5)
    ax.set_aspect('equal')
    ax.axis('off')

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

    inlet_chamber_height = y_r0 - y_R
    outlet_chamber_height = y_constr_bot - y_out_bot

    if H_chamber > 0:
        h_inlet_vis = (h_inlet / H_chamber) * inlet_chamber_height
        h_inlet_vis = min(h_inlet_vis, inlet_chamber_height)
        h_headspace_vis = inlet_chamber_height - h_inlet_vis
    else:
        h_inlet_vis = inlet_chamber_height * 0.7
        h_headspace_vis = inlet_chamber_height * 0.3

    if H_chamber > 0:
        h_outlet_vis = (h_outlet / H_chamber) * outlet_chamber_height
        h_outlet_vis = min(h_outlet_vis, outlet_chamber_height)
    else:
        h_outlet_vis = 0

    y_liq_top = y_r0 - h_headspace_vis
    lw = 1.8
    pad = 0.02

    # Walls
    gap_size = 0.06
    gap_start = x_c - gap_size/2
    gap_end = x_c + gap_size/2
    ax.plot([x_l, x_l], [y_top, y_R], color=COLORS['wall'], lw=lw)
    ax.plot([x_l, gap_start], [y_top, y_top], color=COLORS['wall'], lw=lw)
    ax.plot([gap_end, x_r], [y_top, y_top], color=COLORS['wall'], lw=lw)
    ax.plot([x_r, x_r], [y_top, y_R], color=COLORS['wall'], lw=lw)

    # Constriction
    ax.plot([x_l, x_cl], [y_R, y_R], color=COLORS['constriction'], lw=lw+0.5)
    ax.plot([x_r, x_cr], [y_R, y_R], color=COLORS['constriction'], lw=lw+0.5)
    ax.plot([x_cl, x_cl], [y_R, y_constr_bot], color=COLORS['constriction'], lw=lw+1)
    ax.plot([x_cr, x_cr], [y_R, y_constr_bot], color=COLORS['constriction'], lw=lw+1)
    ax.plot([x_cl, x_l], [y_constr_bot, y_constr_bot], color=COLORS['constriction'], lw=lw+0.5)
    ax.plot([x_cr, x_r], [y_constr_bot, y_constr_bot], color=COLORS['constriction'], lw=lw+0.5)

    # Outlet walls
    ax.plot([x_l, x_l], [y_constr_bot, y_out_bot], color=COLORS['wall'], lw=lw)
    ax.plot([x_r, x_r], [y_constr_bot, y_out_bot], color=COLORS['wall'], lw=lw)
    ax.plot([x_l, x_r], [y_out_bot, y_out_bot], color=COLORS['wall'], lw=lw)

    # Fills
    if h_headspace_vis > 0.02:
        ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                [y_liq_top, y_liq_top, y_r0, y_r0],
                color=COLORS['headspace'], zorder=1)

    if not burst:
        if h_inlet_vis > 0.02:
            ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                    [y_R, y_R, y_R + h_inlet_vis, y_R + h_inlet_vis],
                    color=COLORS['liquid'], alpha=0.9, zorder=2)
        ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                [y_out_bot+pad, y_out_bot+pad, y_constr_bot-pad, y_constr_bot-pad],
                color=COLORS['outlet'], alpha=0.5, zorder=1)
    else:
        if h_inlet_vis > 0.02:
            ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                    [y_R, y_R, y_R + h_inlet_vis, y_R + h_inlet_vis],
                    color=COLORS['residual'], alpha=0.9, zorder=2)
        ax.fill([x_cl+pad, x_cr-pad, x_cr-pad, x_cl+pad],
                [y_constr_bot, y_constr_bot, y_R, y_R],
                color=COLORS['metered'], alpha=0.9, zorder=2)
        if h_outlet_vis > 0.02:
            ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                    [y_out_bot+pad, y_out_bot+pad, y_out_bot+h_outlet_vis, y_out_bot+h_outlet_vis],
                    color=COLORS['metered'], alpha=0.8, zorder=2)

    # Labels
    if not burst and h_inlet_vis > 0.1:
        ax.text(x_c, y_R + h_inlet_vis/2, r'$U_0$', ha='center', va='center',
                fontsize=10, color='white', fontweight='bold')
    ax.text(x_c, (y_constr_bot+y_out_bot)/2, r'$V_{out}$', ha='center', va='center',
            fontsize=8, color='#555')

    # D label
    ax.text(x_cr + 0.05, (y_R + y_constr_bot)/2, r'$D$', ha='left', va='center',
            fontsize=9, color=COLORS['constriction'], fontweight='bold')


# =============================================================================
# CP-DF SIPHON - Physics (from cp_df_siphon_valve_polished.py)
# =============================================================================

def calc_cpdf_critical_freq(R, Z, V_C, U0):
    """Calculate critical frequency for CP-DF siphon (Eq. 23)."""
    r = R - Z
    r0 = R - (U0 - U_ISO - A_siphon * Z) / A0

    r_bar = 0.5 * (r + r0)
    delta_r = r - r0

    if delta_r <= 0:
        return 22.0

    omega_sq = P0 * A_siphon * Z / (RHO * r_bar * delta_r * V_C)
    if omega_sq <= 0:
        return 22.0
    return np.sqrt(omega_sq) / (2 * np.pi)


def calc_cpdf_pressures(f, R, Z, V_C, U0):
    """Calculate pressure balance for CP-DF siphon."""
    omega = 2 * np.pi * f
    f_crit = calc_cpdf_critical_freq(R, Z, V_C, U0)
    V_gas_init = V_C + A_siphon * Z

    def equilibrium_error(r):
        liquid_in_siphon = A_siphon * (R - r)
        r0 = R - (U0 - U_ISO - liquid_in_siphon) / A0
        r_bar = 0.5 * (r + r0)
        delta_r = r - r0
        if delta_r <= 0:
            return -1e6
        p_cf = RHO * r_bar * delta_r * omega**2
        V_gas = V_C + A_siphon * (Z - (R - r))
        if V_gas <= 0:
            return 1e6
        p_V = P0 * V_gas_init / V_gas - P0
        return p_cf - p_V

    if f < 0.5:
        r = R
    elif f >= f_crit:
        r = R - Z
    else:
        try:
            r = brentq(equilibrium_error, R - Z + 1e-6, R - 1e-6)
        except:
            progress = f / f_crit
            r = R - progress * Z * 0.95

    liquid_in_siphon = A_siphon * (R - r)
    r0 = R - (U0 - U_ISO - liquid_in_siphon) / A0
    r_bar = 0.5 * (r + r0)
    delta_r = max(r - r0, 1e-9)
    p_cf = RHO * r_bar * delta_r * omega**2

    V_gas = V_C + A_siphon * (Z - (R - r))
    V_ratio = V_gas / V_gas_init if V_gas_init > 0 else 1.0
    p_V = P0 * V_gas_init / V_gas - P0 if V_gas > 0 else 0

    return p_cf, p_V, r * 1000, r0 * 1000, V_ratio


def compute_cpdf_model(R, Z, V_C, U0, f_max=50, n=200):
    """Compute CP-DF siphon model."""
    f_crit = calc_cpdf_critical_freq(R, Z, V_C, U0)
    freqs = np.linspace(0, f_max, n)

    p_cf = np.zeros(n)
    p_V = np.zeros(n)
    r_men = np.zeros(n)
    r_rear = np.zeros(n)
    V_ratio = np.zeros(n)
    state = np.zeros(n)

    R_CREST = R - Z

    for i, f in enumerate(freqs):
        p_cf[i], p_V[i], r_men[i], r_rear[i], V_ratio[i] = calc_cpdf_pressures(f, R, Z, V_C, U0)

        if r_men[i] > R_CREST * 1000 + 0.5:
            state[i] = 0
        elif r_men[i] > R_CREST * 1000:
            state[i] = 1
        else:
            state[i] = 2

    return {
        'freqs': freqs,
        'f_crit': f_crit,
        'p_cf': p_cf,
        'p_V': p_V,
        'r_men': r_men,
        'r_rear': r_rear,
        'V_ratio': V_ratio,
        'state': state,
        'R': R,
        'Z': Z,
        'R_CREST': R_CREST,
        'V_C': V_C,
        'U0': U0,
    }


def draw_cpdf_schematic(ax, model, idx):
    """Draw CP-DF siphon schematic - from cp_df_siphon_valve_polished.py."""
    ax.clear()

    freqs = model['freqs']
    f_sel = freqs[idx]
    f_crit = model['f_crit']

    r_rear_mm = model['r_rear'][idx]
    r_men_mm = model['r_men'][idx]
    r0 = r_rear_mm / 1000
    r1 = r_men_mm / 1000

    V_ratio = model['V_ratio'][idx]
    R = model['R']
    Z = model['Z']
    r_inlet_top = 0.010
    r_gas_outer = R - Z

    # Visual geometry
    left_width = 0.30
    right_width = 0.22
    iso_height = 0.10
    gap = 0.50

    H_left = R - r_inlet_top
    H_right = R - r_gas_outer

    total_height = 1.2
    scale_factor = total_height / H_left if H_left > 0 else 1.0
    right_vis_height = H_right * scale_factor * 0.9

    left_x = -gap/2 - left_width
    right_x = gap/2

    # Gas height and liquid heights
    h_gas_vis = (r1 - r_gas_outer) / H_right * right_vis_height
    h_gas_vis = max(0.02, min(h_gas_vis, right_vis_height * 0.95))

    h_right_liq_vis = (R - r1) / H_right * right_vis_height
    h_right_liq_vis = max(0, min(h_right_liq_vis, right_vis_height - h_gas_vis))

    h_left_liq_vis = (R - r0) / H_left * total_height
    h_left_liq_vis = min(h_left_liq_vis, total_height * 0.98)
    h_left_head_vis = max(0, total_height - h_left_liq_vis)

    # Gas color based on compression
    compression_amount = 1.0 - V_ratio if V_ratio < 1.0 else 0
    comp_frac = np.clip(compression_amount / 0.06, 0, 1)
    comp_frac = comp_frac ** 0.6
    gas_light = np.array([0.75, 0.95, 0.80])
    gas_dark = np.array([0.02, 0.15, 0.02])
    gas_color = tuple(gas_light + comp_frac * (gas_dark - gas_light))

    lw = 2

    # ==========================================================================
    # ISORADIAL CHANNEL
    # ==========================================================================
    iso_left = left_x
    iso_right = right_x + right_width
    iso_bottom = -iso_height
    iso_top = 0

    ax.fill([iso_left, iso_right, iso_right, iso_left], [iso_bottom, iso_bottom, iso_top, iso_top],
            color='#fff9c4', zorder=1)
    ax.fill([iso_left, iso_right, iso_right, iso_left], [iso_bottom, iso_bottom, iso_top, iso_top],
            color=COLORS['liquid'], alpha=0.7, zorder=2)

    ax.plot([iso_left, iso_left], [iso_top, iso_bottom], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([iso_left, iso_right], [iso_bottom, iso_bottom], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([iso_right, iso_right], [iso_bottom, iso_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([left_x + left_width, right_x], [iso_top, iso_top], color=COLORS['wall'], lw=lw, zorder=5)

    # ==========================================================================
    # LEFT CHAMBER (INLET U_0)
    # ==========================================================================
    left_bottom = 0
    left_top = total_height

    if h_left_liq_vis > 0.001:
        ax.fill([left_x, left_x + left_width, left_x + left_width, left_x],
                [left_bottom, left_bottom, h_left_liq_vis, h_left_liq_vis],
                color=COLORS['liquid'], alpha=0.85, zorder=2)

    if h_left_head_vis > 0.001:
        ax.fill([left_x, left_x + left_width, left_x + left_width, left_x],
                [h_left_liq_vis, h_left_liq_vis, left_top, left_top],
                color=COLORS['headspace'], zorder=2)

    gap_size = 0.08
    gap_start = left_x + left_width/2 - gap_size/2
    gap_end = left_x + left_width/2 + gap_size/2

    ax.plot([left_x, left_x], [left_bottom, left_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([left_x, gap_start], [left_top, left_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([gap_end, left_x + left_width], [left_top, left_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([left_x + left_width, left_x + left_width], [left_top, left_bottom], color=COLORS['wall'], lw=lw, zorder=5)

    # ==========================================================================
    # RIGHT CHAMBER (COMPRESSION V_C)
    # ==========================================================================
    right_bottom = 0
    right_top = right_vis_height

    liq_top = min(h_right_liq_vis, right_top)
    if liq_top > 0.001:
        ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                [right_bottom, right_bottom, liq_top, liq_top],
                color=COLORS['liquid'], alpha=0.85, zorder=2)

    gas_bottom = liq_top
    gas_top = right_top
    if gas_top > gas_bottom + 0.001:
        ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                [gas_bottom, gas_bottom, gas_top, gas_top],
                color=gas_color, alpha=0.9, zorder=2)

    # ==========================================================================
    # SIPHON PATH (Horizontal + Down leg)
    # ==========================================================================
    ch_w = right_width / 2

    h_x1 = right_x + right_width
    h_x2 = h_x1 + 0.35
    h_y_top = right_top
    h_y_bot = right_top - ch_w

    vout_w = left_width
    vout_x_center = h_x2 - ch_w / 2
    vout_x_left = vout_x_center - vout_w / 2
    vout_x_right = vout_x_center + vout_w / 2
    down_leg_length = h_y_bot - 0
    vout_y_top = 0 + down_leg_length / 3
    vout_bottom_y = -iso_height

    dn_x_left = h_x2 - ch_w
    dn_x_right = h_x2
    dn_y_top = h_y_bot
    dn_y_bot = vout_y_top

    # V_C walls
    ax.plot([right_x, right_x], [right_bottom, right_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([right_x, right_x + right_width], [right_top, right_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([right_x + right_width, right_x + right_width], [right_bottom, h_y_bot], color=COLORS['wall'], lw=lw, zorder=5)

    # Crest markers
    crest_marker_size = 0.04
    ax.fill([right_x - 0.01, right_x + crest_marker_size, right_x - 0.01],
            [right_top + crest_marker_size/2, right_top, right_top - crest_marker_size/2],
            color='#9b59b6', zorder=6)

    # Fill siphon with gas color
    ax.fill([h_x1, h_x2, h_x2, h_x1], [h_y_bot, h_y_bot, h_y_top, h_y_top],
            color=gas_color, alpha=0.9, zorder=2)
    ax.fill([dn_x_left, dn_x_right, dn_x_right, dn_x_left],
            [dn_y_bot, dn_y_bot, dn_y_top, dn_y_top],
            color=gas_color, alpha=0.9, zorder=2)

    # Siphon walls
    ax.plot([right_x + right_width, h_x2], [h_y_top, h_y_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([h_x2, h_x2], [h_y_top, dn_y_bot], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([h_x1, dn_x_left], [h_y_bot, h_y_bot], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([dn_x_left, dn_x_left], [dn_y_top, dn_y_bot], color=COLORS['wall'], lw=lw, zorder=5)

    # ==========================================================================
    # V_OUT CHAMBER
    # ==========================================================================
    is_releasing = r_men_mm <= (R - Z) * 1000 + 0.5
    vout_liquid = 0.1 if is_releasing else 0
    vout_total_height = vout_y_top - vout_bottom_y

    ax.fill([vout_x_left, vout_x_right, vout_x_right, vout_x_left],
            [vout_bottom_y, vout_bottom_y, vout_y_top, vout_y_top],
            color=COLORS['headspace'], alpha=0.5, zorder=1)

    if vout_liquid > 0.01:
        ax.fill([vout_x_left, vout_x_right, vout_x_right, vout_x_left],
                [vout_bottom_y, vout_bottom_y, vout_bottom_y + vout_liquid, vout_bottom_y + vout_liquid],
                color=COLORS['liquid'], alpha=0.85, zorder=3)

    ax.plot([vout_x_left, vout_x_left], [vout_y_top, vout_bottom_y], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([vout_x_left, vout_x_right], [vout_bottom_y, vout_bottom_y], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([vout_x_right, vout_x_right], [vout_bottom_y, vout_y_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([vout_x_left, dn_x_left], [vout_y_top, vout_y_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([dn_x_right, vout_x_right], [vout_y_top, vout_y_top], color=COLORS['wall'], lw=lw, zorder=5)

    # DF marker
    ax.plot([dn_x_left - 0.02, dn_x_right + 0.02], [vout_y_top, vout_y_top],
            color='#e74c3c', lw=3.5, zorder=6)
    ax.text(dn_x_right + 0.05, vout_y_top + 0.06, 'DF', fontsize=9, fontweight='bold',
            color='#e74c3c', ha='left', va='center',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#e74c3c', alpha=0.9))

    # ==========================================================================
    # LABELS
    # ==========================================================================
    if h_left_head_vis > 0.08:
        ax.text(left_x + left_width/2, h_left_liq_vis + h_left_head_vis/2,
                r'$p_0$', ha='center', va='center', fontsize=11, fontweight='bold', color='#555')

    if h_left_liq_vis > 0.12:
        ax.text(left_x + left_width/2, h_left_liq_vis/2,
                r'$U_0$', ha='center', va='center', color='white', fontsize=11, fontweight='bold')

    if h_right_liq_vis > 0.12:
        ax.text(right_x + right_width/2, h_right_liq_vis/2,
                r'$V_C$', ha='center', va='center', color='white', fontsize=11, fontweight='bold')

    ax.text((left_x + right_x + right_width)/2, -iso_height/2,
            r'$U_{iso}$', ha='center', va='center', fontsize=10, fontweight='bold', color='white')

    ax.text((vout_x_left + vout_x_right)/2, (vout_y_top + vout_bottom_y)/2, r'$V_{out}$',
            ha='center', va='center', fontsize=9, fontweight='bold', color='#555')

    ax.set_xlim(-1.0, 1.2)
    ax.set_ylim(-0.4, max(total_height, right_top) + 0.15)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')


# =============================================================================
# ANIMATION & TIMELINE
# =============================================================================

TOTAL_TIME = 160.0
SPEED = 8.0
FPS = 20

def get_freq_at_time(t):
    if t <= 60:     return 3.0
    elif t <= 65:   return 3.0 + (15.0 - 3.0) * (t - 60) / 5.0
    elif t <= 110:  return 15.0
    elif t <= 115:  return 15.0 + (28.0 - 15.0) * (t - 110) / 5.0
    else:           return 28.0


def get_step_name(t):
    if t <= 60:     return 'Step 1 - Sample Loading'
    elif t <= 65:   return 'Ramp 1->2'
    elif t <= 110:  return 'Step 2 - Reagent A Release'
    elif t <= 115:  return 'Ramp 2->3'
    else:           return 'Step 3 - Reagent B Release'


def draw_timeline(ax, current_time):
    ax.clear()

    ax.axvspan(0, 60, color='#d4e6f1', alpha=0.4)
    ax.axvspan(65, 110, color='#fdebd0', alpha=0.4)
    ax.axvspan(115, 160, color='#d5f5e3', alpha=0.4)

    ax.text(30, 32, 'Step 1\nSample Loading', ha='center', fontsize=8, color='#2c3e50')
    ax.text(87.5, 32, 'Step 2\nReagent A', ha='center', fontsize=8, color='#2c3e50')
    ax.text(137.5, 32, 'Step 3\nReagent B', ha='center', fontsize=8, color='#2c3e50')

    t_pts = np.array([0, 60, 65, 110, 115, 160])
    f_pts = np.array([3, 3, 15, 15, 28, 28])
    ax.plot(t_pts, f_pts, color='#2c3e50', lw=3, zorder=5)

    ax.axhline(8.1, color='#9b59b6', ls='--', lw=1.5, alpha=0.7)
    ax.axhline(12.6, color='#e74c3c', ls='--', lw=1.5, alpha=0.7)
    ax.axhline(22.1, color='#27ae60', ls='--', lw=1.5, alpha=0.7)

    ax.text(162, 8.1, '$f_c$ siphon', fontsize=7, va='center', color='#9b59b6')
    ax.text(162, 12.6, '$f_c$ burst', fontsize=7, va='center', color='#e74c3c')
    ax.text(162, 22.1, '$f_c$ CP-DF', fontsize=7, va='center', color='#27ae60')

    ax.axvline(current_time, color='red', lw=2, zorder=10)

    ax.set_xlim(0, 165)
    ax.set_ylim(0, 35)
    ax.set_xlabel('Time (seconds)', fontsize=10)
    ax.set_ylabel('Frequency (Hz)', fontsize=10)
    ax.grid(True, alpha=0.3)


def add_valve_overlay(ax, name, eq, fc, state):
    """Add title and state box after schematic is drawn."""
    ax.set_title(f'{name}\n{eq} | $f_c$ = {fc:.1f} Hz', fontsize=10, fontweight='bold', pad=8)

    state_colors = {'OPEN': '#27ae60', 'CLOSED': '#95a5a6', 'TRIGGERED': '#e67e22'}
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x_center = (xlim[0] + xlim[1]) / 2
    y_box = ylim[0] - (ylim[1] - ylim[0]) * 0.08

    ax.text(x_center, y_box, f'  {state}  ', ha='center', va='center',
            fontsize=12, fontweight='bold', color='white',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=state_colors.get(state, '#95a5a6')),
            clip_on=False)


# =============================================================================
# MAIN APPLICATION
# =============================================================================

class SpinCycleDemo:
    def __init__(self):
        # Initialize models
        print("Initializing Spin Cycle Demo...")

        # Capillary Siphon
        self.g_siphon = Geometry()
        self.U0_siphon = 100e-9
        self.f_crit_siphon = calc_siphon_critical_frequency(self.g_siphon, self.U0_siphon)
        print(f"  Capillary Siphon: f_crit = {self.f_crit_siphon:.1f} Hz (LOW-PASS)")

        # Capillary Burst
        r_inlet = 0.025
        r_constriction = 0.030
        inlet_width = 500e-6
        constriction_diameter = 200e-6
        contact_angle = 120.0
        depth = 1e-3
        A_inlet = inlet_width * depth
        H_chamber = r_constriction - r_inlet
        V_max = A_inlet * H_chamber
        liquid_volume = 0.8 * V_max

        self.burst_model = compute_burst_model(
            r_inlet, r_constriction, inlet_width, constriction_diameter,
            contact_angle, liquid_volume, depth,
            f_min=0.0, f_max=60.0, n_points=600
        )
        self.f_crit_burst = self.burst_model['f_crit']
        print(f"  Capillary Burst: f_crit = {self.f_crit_burst:.1f} Hz (HIGH-PASS)")

        # CP-DF Siphon
        self.cpdf_model = compute_cpdf_model(R_DEFAULT, Z_DEFAULT, V_C_DEFAULT, U0_DEFAULT, f_max=50, n=500)
        self.f_crit_cpdf = self.cpdf_model['f_crit']
        print(f"  CP-DF Siphon: f_crit = {self.f_crit_cpdf:.1f} Hz (HIGH-PASS)")

        # Animation state
        self.animation_running = False
        self.burst_triggered = False
        self.current_time = 0.0

        # Create figure
        self.fig = plt.figure(figsize=(18, 11))
        self.fig.patch.set_facecolor('white')
        self.fig.suptitle('Lab-on-a-Disc Multiplexed Spin Cycle - 3-Step ELISA Protocol',
                         fontsize=14, fontweight='bold')

        # Axes
        self.ax_siphon = self.fig.add_axes([0.02, 0.32, 0.30, 0.58])
        self.ax_burst = self.fig.add_axes([0.35, 0.32, 0.30, 0.58])
        self.ax_cpdf = self.fig.add_axes([0.68, 0.32, 0.30, 0.58])
        self.ax_timeline = self.fig.add_axes([0.08, 0.08, 0.60, 0.18])
        self.ax_slider = self.fig.add_axes([0.08, 0.02, 0.60, 0.025])
        self.ax_btn = self.fig.add_axes([0.72, 0.015, 0.08, 0.04])

        # Slider
        self.slider = Slider(self.ax_slider, 'Time', 0, TOTAL_TIME, valinit=0, valstep=0.5)
        self.slider.on_changed(self.on_slider_change)

        # Button
        self.btn = Button(self.ax_btn, 'PLAY', color='#27ae60', hovercolor='#2ecc71')
        self.btn.label.set_fontweight('bold')
        self.btn.label.set_color('white')
        self.btn.on_clicked(self.on_btn_click)

        # Animation
        self.anim = FuncAnimation(self.fig, self.animate_frame,
                                  frames=int(TOTAL_TIME / SPEED * FPS),
                                  interval=1000/FPS, repeat=True)
        self.anim.pause()

        # Initial draw
        self.update_display(0.0)

        print("\nReady! Click PLAY or drag the slider.")

    def on_slider_change(self, val):
        if not self.animation_running:
            self.burst_triggered = False  # Reset burst on manual slider
            self.current_time = val
            self.update_display(val)

    def on_btn_click(self, event):
        if self.animation_running:
            self.animation_running = False
            self.anim.pause()
            self.btn.label.set_text('PLAY')
            self.btn.color = '#27ae60'
        else:
            self.animation_running = True
            self.anim.resume()
            self.btn.label.set_text('PAUSE')
            self.btn.color = '#e74c3c'
        self.fig.canvas.draw_idle()

    def animate_frame(self, frame):
        if not self.animation_running:
            return

        self.current_time = (frame * SPEED / FPS) % TOTAL_TIME
        self.slider.set_val(self.current_time)

        freq = get_freq_at_time(self.current_time)
        if freq > self.f_crit_burst:
            self.burst_triggered = True

        self.update_display(self.current_time)

    def update_display(self, t):
        freq = get_freq_at_time(t)

        # Capillary Siphon (LOW-PASS)
        draw_siphon_schematic(self.ax_siphon, freq, self.g_siphon, self.U0_siphon, self.f_crit_siphon)
        siphon_state = 'OPEN' if freq < self.f_crit_siphon else 'CLOSED'
        add_valve_overlay(self.ax_siphon, 'Capillary Siphon', 'Eq. 19', self.f_crit_siphon, siphon_state)

        # Capillary Burst (HIGH-PASS, irreversible)
        if self.burst_triggered:
            burst_freq = 30.0  # Show burst state
            burst_state = 'TRIGGERED'
        else:
            burst_freq = freq
            burst_state = 'OPEN' if freq > self.f_crit_burst else 'CLOSED'

        idx_burst = int(np.argmin(np.abs(self.burst_model['freqs'] - burst_freq)))
        draw_burst_schematic(self.ax_burst, self.burst_model, idx_burst)
        add_valve_overlay(self.ax_burst, 'Capillary Burst', 'Eq. 12', self.f_crit_burst, burst_state)

        # CP-DF Siphon (HIGH-PASS)
        idx_cpdf = int(np.argmin(np.abs(self.cpdf_model['freqs'] - freq)))
        draw_cpdf_schematic(self.ax_cpdf, self.cpdf_model, idx_cpdf)
        cpdf_state = 'OPEN' if freq >= self.f_crit_cpdf else 'CLOSED'
        add_valve_overlay(self.ax_cpdf, 'CP-DF Siphon', 'Eq. 23', self.f_crit_cpdf, cpdf_state)

        # Timeline
        draw_timeline(self.ax_timeline, t)

        # Step info
        step_name = get_step_name(t)
        self.fig.texts = [t for t in self.fig.texts if 'Step' not in t.get_text()]
        self.fig.text(0.5, 0.95, f'{step_name} | f = {freq:.1f} Hz', ha='center',
                     fontsize=12, fontweight='bold', color='#2c3e50')

        self.fig.canvas.draw_idle()

    def show(self):
        plt.show()


def main():
    print("=" * 70)
    print("MULTIPLEXED SPIN CYCLE DEMO")
    print("3-Step ELISA Protocol with All Three Valve Types")
    print("=" * 70)

    demo = SpinCycleDemo()
    demo.show()


if __name__ == '__main__':
    main()
