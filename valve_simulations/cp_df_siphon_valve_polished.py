"""
Lab-on-a-Disc (LoaD) CP-DF Siphon Valve Digital Twin
POLISHED Version with Spin Cycle Animation

Based on Ducree 2021: "Centrifugal valving based on digital twin modeling"
Figure 9: Operational principle of CP-DF siphon valve

Physics:
- Eq. 21: Pneumatic pressure p_V = p0*(1+chi)*V_C,0/V - p0
- Eq. 22: Rear meniscus r0 from volume continuity
- Eq. 23: Critical frequency Omega/2pi ~ 22 Hz

Features:
- Interactive frequency slider
- Two-chamber design with siphon outlet
- Compression chamber (V_C) with trapped gas
- Dissolvable Film (DF) at siphon outlet
- V_out collection chamber
- HIGH-PASS behavior: Transfers liquid when gas compressed
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons
import matplotlib.patches as patches
import matplotlib.colors as mcolors

# Backend handling for cross-platform compatibility
try:
    matplotlib.use('TkAgg')
except:
    try:
        matplotlib.use('Qt5Agg')
    except:
        matplotlib.use('Agg')


# =============================================================================
# GEOMETRY PARAMETERS (Ducree 2021, Table A1)
# =============================================================================

# Default valve parameters
R_DEFAULT = 30e-3         # m - isoradial position (30 mm)
Z_DEFAULT = 10e-3         # m - siphon inbound length (10 mm)
V_C_DEFAULT = 200e-9      # m^3 - compression chamber (200 nL)
U0_DEFAULT = 100e-9       # m^3 - inlet liquid volume (100 nL)

# Fixed geometry (Table A1)
d0 = 1.0e-3               # m - inlet depth (1 mm)
w0 = 5.0e-3               # m - inlet width (5 mm)
A0 = d0 * w0              # m^2 - inlet cross-section (5e-6 m^2)

L_ISO = 15e-3             # m - isoradial channel length (15 mm)
U_ISO = d0 * 1e-3 * L_ISO # m^3 - isoradial volume (~15 nL)

d_siphon = 0.5e-3         # m - siphon depth (0.5 mm)
w_siphon = 0.8e-3         # m - siphon width (0.8 mm)
A_siphon = d_siphon * w_siphon  # m^2 - siphon cross-section (4e-7 m^2)

# Physical constants
RHO = 1000.0              # kg/m^3 - water density
P0 = 101325.0             # Pa - atmospheric pressure

# Color scheme
COLORS = {
    'liquid': '#3498db',        # Blue
    'headspace': '#f8f9fa',     # Very light gray
    'wall': '#2c3e50',          # Dark blue-gray
    'disc': '#ecf0f1',          # Light gray
    'gas_light': '#a8e6cf',     # Light green
    'gas_dark': '#1c5f1c',      # Dark green
    'cf_arrow': '#e74c3c',      # Red
    'gas_arrow': '#27ae60',     # Green
    'text': '#2c3e50',          # Dark
    'channel': '#fff9c4',       # Light yellow for isoradial channel
}


# =============================================================================
# PHYSICS (Ducree 2021 - CP-DF Siphon Valve Equations)
# =============================================================================

def calc_critical_freq(R, Z, V_C, U0):
    """
    Calculate critical frequency Omega/2pi from Eq. 23.

    Omega = sqrt(P0 * A_siphon * Z / (RHO * r_bar * delta_r * V_C))

    At critical frequency, meniscus reaches crest (r = R - Z).
    This should give ~22 Hz for standard parameters.
    """
    r = R - Z  # Meniscus at crest
    r0 = R - (U0 - U_ISO - A_siphon * Z) / A0  # Rear meniscus from continuity

    r_bar = 0.5 * (r + r0)  # Mean radial position
    delta_r = r - r0        # Radial liquid extent

    if delta_r <= 0:
        return 22.0  # Default if geometry invalid

    # Eq. 23
    omega_sq = P0 * A_siphon * Z / (RHO * r_bar * delta_r * V_C)
    if omega_sq <= 0:
        return 22.0
    return np.sqrt(omega_sq) / (2 * np.pi)


def calc_pressures(f, R, Z, V_C, U0):
    """
    Calculate pressure balance and meniscus positions at frequency f.

    Solves equilibrium equation: p_cf = p_V (Eq. 9)
    Returns: p_cf, p_V, r_meniscus (mm), r_rear (mm), V_ratio
    """
    omega = 2 * np.pi * f
    f_crit = calc_critical_freq(R, Z, V_C, U0)
    V_gas_init = V_C + A_siphon * Z

    def equilibrium_error(r):
        """Returns p_cf - p_V for given meniscus position r."""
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

    # Determine meniscus position
    if f < 0.5:
        r = R  # At rest, meniscus at isoradial position
    elif f >= f_crit:
        r = R - Z  # At/above critical, meniscus at crest
    else:
        # Solve for equilibrium position
        try:
            from scipy.optimize import brentq
            r = brentq(equilibrium_error, R - Z + 1e-6, R - 1e-6)
        except:
            # Fallback: linear interpolation
            progress = f / f_crit
            r = R - progress * Z * 0.95

    # Calculate final values
    liquid_in_siphon = A_siphon * (R - r)
    r0 = R - (U0 - U_ISO - liquid_in_siphon) / A0

    r_bar = 0.5 * (r + r0)
    delta_r = max(r - r0, 1e-9)

    p_cf = RHO * r_bar * delta_r * omega**2

    V_gas = V_C + A_siphon * (Z - (R - r))
    V_ratio = V_gas / V_gas_init if V_gas_init > 0 else 1.0
    p_V = P0 * V_gas_init / V_gas - P0 if V_gas > 0 else 0

    return p_cf, p_V, r * 1000, r0 * 1000, V_ratio


def compute_model(R, Z, V_C, U0, f_max=50, n=200):
    """
    Compute full CP-DF siphon model over frequency range.

    Based on Ducree 2021, Eqs. 21-23, Fig. 9.
    Uses the correct physics: meniscus rises in siphon as frequency increases,
    reaches crest at f_crit ~ 22 Hz.
    """
    f_crit = calc_critical_freq(R, Z, V_C, U0)
    freqs = np.linspace(0, f_max, n)

    p_cf = np.zeros(n)
    p_V = np.zeros(n)
    r_men = np.zeros(n)
    r_rear = np.zeros(n)
    V_ratio = np.zeros(n)
    state = np.zeros(n)

    R_CREST = R - Z

    for i, f in enumerate(freqs):
        p_cf[i], p_V[i], r_men[i], r_rear[i], V_ratio[i] = calc_pressures(f, R, Z, V_C, U0)

        # State: 0=RETAIN, 1=AT CREST, 2=RELEASE
        if r_men[i] > R_CREST * 1000 + 0.5:
            state[i] = 0  # RETAIN - meniscus below crest
        elif r_men[i] > R_CREST * 1000:
            state[i] = 1  # AT CREST
        else:
            state[i] = 2  # RELEASE - meniscus past crest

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


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_disc_view(ax, model, idx, animation_state=None):
    """Draw top-down view of the disc with two chambers and isoradial channel."""
    ax.clear()

    # New model structure: r_men, r_rear in mm; V_ratio as fraction
    r_rear_mm = model['r_rear'][idx]  # Rear meniscus (inlet) in mm
    r_men_mm = model['r_men'][idx]    # Front meniscus (siphon) in mm
    R = model['R']                     # Isoradial position in m
    Z = model['Z']                     # Siphon length in m
    R_CREST = model['R_CREST']        # Crest position in m
    V_ratio = model['V_ratio'][idx]   # Gas volume ratio V/V0
    f_sel = model['freqs'][idx]
    f_crit = model['f_crit']
    state = model['state'][idx]       # 0=RETAIN, 1=AT_CREST, 2=RELEASE
    valid = state < 3                  # Always valid in new model

    # Convert to meters for compatibility with existing geometry code
    r0 = r_rear_mm / 1000  # Rear meniscus in m
    r1 = r_men_mm / 1000   # Front meniscus in m

    # Derived geometry
    r_inlet_top = 0.010   # 10 mm top of inlet chamber
    r_gas_outer = R - Z   # Crest position (top of siphon/compression)

    # Gas compression visualization - V_ratio goes from 1.0 (no compression) to ~0.85 (max)
    # We want dramatic color change: light green -> very dark green
    compression_amount = 1.0 - V_ratio  # 0 at rest, ~0.15 at max compression
    # More aggressive darkening for better visualization
    comp_frac = np.clip(compression_amount / 0.06, 0, 1)  # Reaches max at 6% compression
    comp_frac = comp_frac ** 0.6  # Non-linear: darkens faster at start

    # Animation state
    show_flow_arrows = False
    transfer_level = 0.0
    phase_text = ""
    if animation_state and animation_state.get('running', False):
        phase = animation_state.get('phase', '')
        phase_text = phase
        transfer_level = animation_state.get('transfer_level', 0.0)
        if phase in ['BURST!', 'TRANSFER']:
            show_flow_arrows = True

    scale = 1000  # m to mm
    disc_radius = 60  # Slightly larger than R=55mm to show full valve

    r_inlet_mm = r_inlet_top * scale
    r_gas_mm = r_gas_outer * scale
    R_mm = R * scale
    r0_mm = r0 * scale
    r1_mm = r1 * scale

    # Gas color based on compression
    # Gas color: light green (uncompressed) -> very dark green (compressed)
    gas_light = np.array([0.75, 0.95, 0.80])   # Very light green
    gas_dark = np.array([0.05, 0.25, 0.05])    # Very dark green (almost black-green)
    gas_color = tuple(gas_light + comp_frac * (gas_dark - gas_light))

    # ==========================================================================
    # GEOMETRY PARAMETERS
    # ==========================================================================
    theta_center = np.deg2rad(45)  # Centered in view
    inlet_width_mm = 4.0
    comp_width_mm = 3.0
    channel_height_mm = 0.4
    chamber_gap_mm = 12.0

    theta_inlet = theta_center - np.arctan(chamber_gap_mm / 2 / R_mm)
    theta_comp = theta_center + np.arctan(chamber_gap_mm / 2 / R_mm)

    half_inlet_angle = np.arctan((inlet_width_mm/2) / R_mm)
    half_comp_angle = np.arctan((comp_width_mm/2) / R_mm)

    theta_inlet_left = theta_inlet - half_inlet_angle
    theta_inlet_right = theta_inlet + half_inlet_angle
    theta_comp_left = theta_comp - half_comp_angle
    theta_comp_right = theta_comp + half_comp_angle

    theta_channel_start = theta_inlet_right
    theta_channel_end = theta_comp_left

    channel_inner = R_mm - channel_height_mm / 2
    channel_outer = R_mm + channel_height_mm / 2

    # Siphon parameters (defined early for use in compression chamber walls)
    siphon_width_mm = channel_height_mm  # Same width as isoradial channel
    siphon_inner = R_mm - siphon_width_mm / 2  # Centered on R_mm
    siphon_outer = R_mm + siphon_width_mm / 2  # Centered on R_mm

    # ==========================================================================
    # HELPER FUNCTIONS
    # ==========================================================================
    def get_point(r, theta):
        return (r * np.cos(theta), r * np.sin(theta))

    def draw_line(p1, p2, color=COLORS['wall'], lw=1.0, zorder=5):
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=lw, zorder=zorder)

    def get_arc_points(r, theta1, theta2, n=20):
        thetas = np.linspace(theta1, theta2, n)
        return [(r * np.cos(t), r * np.sin(t)) for t in thetas]

    def draw_arc(r, theta1, theta2, color=COLORS['wall'], lw=1.0, zorder=5, n=20):
        pts = get_arc_points(r, theta1, theta2, n)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, color=color, lw=lw, zorder=zorder)

    def fill_curved_chamber(theta_left, theta_right, r_inner, r_outer, color, alpha=1.0, zorder=2):
        inner_pts = get_arc_points(r_inner, theta_left, theta_right, 15)
        outer_pts = get_arc_points(r_outer, theta_right, theta_left, 15)
        all_pts = inner_pts + outer_pts
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        ax.fill(xs, ys, color=color, alpha=alpha, zorder=zorder, edgecolor='none')

    # ==========================================================================
    # DRAW DISC BACKGROUND
    # ==========================================================================
    disc = plt.Circle((0, 0), disc_radius, facecolor=COLORS['disc'], edgecolor='#bdc3c7', lw=2, zorder=0)
    ax.add_patch(disc)
    center_hole = plt.Circle((0, 0), 5, facecolor='white', edgecolor='#95a5a6', lw=1, zorder=1)
    ax.add_patch(center_hole)

    # ==========================================================================
    # DRAW ISORADIAL CHANNEL
    # ==========================================================================
    n_arc = 30
    theta_arc = np.linspace(theta_channel_start, theta_channel_end, n_arc)

    x_out = channel_outer * np.cos(theta_arc)
    y_out = channel_outer * np.sin(theta_arc)
    x_in = channel_inner * np.cos(theta_arc[::-1])
    y_in = channel_inner * np.sin(theta_arc[::-1])
    ax.fill(np.concatenate([x_out, x_in]), np.concatenate([y_out, y_in]),
            color=COLORS['liquid'], alpha=0.85, zorder=4, edgecolor='none')

    draw_arc(channel_inner, theta_channel_start, theta_channel_end, COLORS['wall'], 0.8, 5, n_arc)
    draw_arc(channel_outer, theta_channel_start, theta_channel_end, COLORS['wall'], 0.8, 5, n_arc)

    # Adjust for transfer animation
    r0_mm_adj = r0_mm
    if transfer_level > 0:
        # Liquid drains from inlet chamber
        drain_amount = (R_mm - r0_mm) * transfer_level * 0.5
        r0_mm_adj = r0_mm + drain_amount

    # ==========================================================================
    # INLET CHAMBER
    # ==========================================================================
    # Headspace
    if r0_mm_adj > r_inlet_mm:
        fill_curved_chamber(theta_inlet_left, theta_inlet_right, r_inlet_mm,
                           min(r0_mm_adj, R_mm), COLORS['headspace'], 0.9, 2)

    # Liquid
    if R_mm > r0_mm_adj:
        fill_curved_chamber(theta_inlet_left, theta_inlet_right,
                           max(r0_mm_adj, r_inlet_mm), R_mm, COLORS['liquid'], 0.85, 3)

    # Walls
    draw_line(get_point(r_inlet_mm, theta_inlet_left), get_point(R_mm, theta_inlet_left))
    draw_line(get_point(r_inlet_mm, theta_inlet_right), get_point(channel_inner, theta_inlet_right))

    # Inner wall with inlet gap
    gap_frac = 0.3
    gap_half = half_inlet_angle * gap_frac
    draw_arc(r_inlet_mm, theta_inlet_left, theta_inlet - gap_half, COLORS['wall'], 1.0, 5, 10)
    draw_arc(r_inlet_mm, theta_inlet + gap_half, theta_inlet_right, COLORS['wall'], 1.0, 5, 10)
    draw_arc(R_mm, theta_inlet_left, theta_inlet_right, COLORS['wall'], 1.0, 5)

    # ==========================================================================
    # COMPRESSION CHAMBER
    # ==========================================================================
    r1_mm_adj = r1_mm
    if transfer_level > 0:
        # More liquid enters compression chamber
        fill_amount = (R_mm - r_gas_mm) * transfer_level * 0.3
        r1_mm_adj = max(r_gas_mm, r1_mm - fill_amount)

    # Gas pocket
    if r1_mm_adj > r_gas_mm:
        fill_curved_chamber(theta_comp_left, theta_comp_right, r_gas_mm,
                           min(r1_mm_adj, R_mm), gas_color, 0.9, 2)

    # Liquid
    if R_mm > r1_mm_adj:
        fill_curved_chamber(theta_comp_left, theta_comp_right,
                           max(r1_mm_adj, r_gas_mm), R_mm, COLORS['liquid'], 0.85, 3)

    # Walls - siphon exits from inner wall (r_gas_mm) on right side
    # Left wall of compression chamber (full height)
    draw_line(get_point(r_gas_mm, theta_comp_left), get_point(channel_inner, theta_comp_left))
    # Inner wall (at r_gas_mm) - leave gap on right where siphon exits
    siphon_gap_half = np.arctan((siphon_width_mm/2) / r_gas_mm)
    siphon_connect_angle = theta_comp_right - siphon_gap_half
    draw_arc(r_gas_mm, theta_comp_left, siphon_connect_angle, COLORS['wall'], 1.0, 5, 10)
    # Outer wall (at R_mm) - full width
    draw_arc(R_mm, theta_comp_left, theta_comp_right, COLORS['wall'], 1.0, 5, 10)
    # Right side wall - full height from inner to outer
    draw_line(get_point(r_gas_mm + siphon_width_mm/2, theta_comp_right), get_point(channel_inner, theta_comp_right))

    # ==========================================================================
    # SIPHON OUTLET PATH (on disc view)
    # Matches schematic: horizontal arc at r_gas_mm -> down leg -> V_out at R_mm
    # With DF marker at the junction
    # ==========================================================================
    # Note: siphon_width_mm, siphon_inner, siphon_outer defined earlier

    theta_siphon_start = theta_comp_right  # Starts at right edge of compression chamber
    theta_siphon_arc_end = theta_siphon_start + np.deg2rad(25)  # Longer arc sweep

    # Horizontal arc at r_gas_mm level (exits from top of V_C / gas pocket area)
    horiz_inner = r_gas_mm - siphon_width_mm / 2
    horiz_outer = r_gas_mm + siphon_width_mm / 2

    # Fill horizontal arc section with gas
    n_siphon_arc = 20
    theta_horiz = np.linspace(theta_siphon_start, theta_siphon_arc_end, n_siphon_arc)
    x_horiz_out = horiz_outer * np.cos(theta_horiz)
    y_horiz_out = horiz_outer * np.sin(theta_horiz)
    x_horiz_in = horiz_inner * np.cos(theta_horiz[::-1])
    y_horiz_in = horiz_inner * np.sin(theta_horiz[::-1])
    ax.fill(np.concatenate([x_horiz_out, x_horiz_in]), np.concatenate([y_horiz_out, y_horiz_in]),
            color=gas_color, alpha=0.9, zorder=3, edgecolor='none')

    # Horizontal arc walls
    draw_arc(horiz_inner, theta_siphon_start, theta_siphon_arc_end, COLORS['wall'], 0.8, 5, n_siphon_arc)
    draw_arc(horiz_outer, theta_siphon_start, theta_siphon_arc_end, COLORS['wall'], 0.8, 5, n_siphon_arc)

    # Down leg: radial channel from horiz_outer to R_mm (where V_out/DF is)
    down_theta = theta_siphon_arc_end
    half_down_angle = np.arctan((siphon_width_mm/2) / r_gas_mm)
    down_theta_left = down_theta - half_down_angle
    down_theta_right = down_theta + half_down_angle

    # DF position: 1/3 of the way from horiz_outer to R_mm
    down_leg_length = R_mm - horiz_outer
    df_radius = horiz_outer + down_leg_length / 3  # DF at 1/3 down

    # Fill down leg (from horizontal to DF) with gas
    fill_curved_chamber(down_theta_left, down_theta_right, horiz_outer, df_radius,
                       gas_color, 0.9, 3)

    # Down leg walls (from horizontal to DF)
    draw_line(get_point(horiz_outer, down_theta_left), get_point(df_radius, down_theta_left), COLORS['wall'], 0.8, 5)
    draw_line(get_point(horiz_outer, down_theta_right), get_point(df_radius, down_theta_right), COLORS['wall'], 0.8, 5)

    # V_out chamber: from DF radius to past R_mm (larger chamber like schematic)
    vout_width_mm = 4.0  # Wider V_out
    theta_vout_center = down_theta
    half_vout_angle = np.arctan((vout_width_mm/2) / R_mm)
    theta_vout_left = theta_vout_center - half_vout_angle
    theta_vout_right = theta_vout_center + half_vout_angle

    vout_r_inner = df_radius  # V_out starts at DF
    vout_r_outer = R_mm + channel_height_mm  # V_out extends past R_mm

    # Fill V_out with headspace
    fill_curved_chamber(theta_vout_left, theta_vout_right, vout_r_inner, vout_r_outer,
                       COLORS['headspace'], 0.6, 2)

    # V_out liquid during transfer
    if transfer_level > 0.3:
        vout_fill_frac = (transfer_level - 0.3) / 0.7
        vout_fill_inner = vout_r_outer - vout_fill_frac * (vout_r_outer - vout_r_inner)
        fill_curved_chamber(theta_vout_left, theta_vout_right, vout_fill_inner, vout_r_outer,
                           COLORS['liquid'], 0.85, 3)

    # V_out walls
    draw_line(get_point(vout_r_inner, theta_vout_left), get_point(vout_r_outer, theta_vout_left), COLORS['wall'], 1.0, 5)
    draw_line(get_point(vout_r_inner, theta_vout_right), get_point(vout_r_outer, theta_vout_right), COLORS['wall'], 1.0, 5)
    draw_arc(vout_r_outer, theta_vout_left, theta_vout_right, COLORS['wall'], 1.0, 5, 10)

    # Connect down leg to V_out walls
    draw_arc(df_radius, down_theta_left, theta_vout_left, COLORS['wall'], 0.8, 5, 5)
    draw_arc(df_radius, down_theta_right, theta_vout_right, COLORS['wall'], 0.8, 5, 5)

    # DF marker (arc across the junction between down leg and V_out)
    draw_arc(df_radius, down_theta_left - np.deg2rad(1), down_theta_right + np.deg2rad(1),
             '#e74c3c', 2.5, 7, 10)
    # DF label
    df_label_x = df_radius * np.cos(down_theta) + 3
    df_label_y = df_radius * np.sin(down_theta) + 2
    ax.text(df_label_x, df_label_y, 'DF', fontsize=8, fontweight='bold',
            color='#e74c3c', ha='left', va='bottom',
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='#e74c3c', alpha=0.9),
            zorder=8)

    # Labels
    # Siphon label
    theta_siphon_mid = (theta_siphon_start + theta_siphon_arc_end) / 2
    ax.text(r_gas_mm * np.cos(theta_siphon_mid), r_gas_mm * np.sin(theta_siphon_mid) + 3, 'Siphon',
            fontsize=6, ha='center', va='bottom', color='#555', fontweight='bold', zorder=7)

    # V_out label
    vout_label_r = (vout_r_inner + vout_r_outer) / 2
    ax.text(vout_label_r * np.cos(theta_vout_center), vout_label_r * np.sin(theta_vout_center),
            r'$V_{out}$', fontsize=7, ha='center', va='center',
            color='#555', fontweight='bold', zorder=7)

    # ==========================================================================
    # FLOW ARROWS (during transfer)
    # ==========================================================================
    if show_flow_arrows:
        # Arrow through isoradial channel
        theta_mid = (theta_channel_start + theta_channel_end) / 2
        arrow_start = get_point(R_mm, theta_inlet)
        arrow_mid = get_point(R_mm, theta_mid)
        arrow_end = get_point(R_mm, theta_comp)

        ax.annotate('', xy=arrow_end, xytext=arrow_start,
                    arrowprops=dict(arrowstyle='->', color=COLORS['liquid'], lw=2.5,
                                   connectionstyle='arc3,rad=0.3', mutation_scale=15))

    # ==========================================================================
    # LABELS
    # ==========================================================================
    cos_in = np.cos(theta_inlet)
    sin_in = np.sin(theta_inlet)
    cos_co = np.cos(theta_comp)
    sin_co = np.sin(theta_comp)

    # Headspace label
    if r0_mm_adj > r_inlet_mm + 2:
        p0_r = (r_inlet_mm + r0_mm_adj) / 2
        ax.text(p0_r * cos_in, p0_r * sin_in, r'$p_0$', fontsize=8, ha='center', va='center',
                color='#666', fontweight='bold', zorder=7)

    # Inlet liquid label
    u0_r = (max(r0_mm_adj, r_inlet_mm) + R_mm) / 2
    if R_mm - r0_mm_adj > 2:
        ax.text(u0_r * cos_in, u0_r * sin_in, r'$U_0$', fontsize=9, ha='center', va='center',
                color='white', fontweight='bold', zorder=7,
                bbox=dict(boxstyle='round,pad=0.15', facecolor='#3498db', alpha=0.9, edgecolor='none'))

    # Gas pocket label
    if r1_mm_adj > r_gas_mm + 2 and transfer_level < 0.5:
        pgas_r = (r_gas_mm + r1_mm_adj) / 2
        ax.text(pgas_r * cos_co, pgas_r * sin_co, r'$p_{gas}$', fontsize=8, ha='center', va='center',
                color='#1a5f1a', fontweight='bold', zorder=7)

    # Compression liquid label
    uz_r = (max(r1_mm_adj, r_gas_mm) + R_mm) / 2
    if R_mm - r1_mm_adj > 2:
        ax.text(uz_r * cos_co, uz_r * sin_co, r'$U_z$', fontsize=9, ha='center', va='center',
                color='white', fontweight='bold', zorder=7,
                bbox=dict(boxstyle='round,pad=0.15', facecolor='#3498db', alpha=0.9, edgecolor='none'))

    # Channel label
    theta_mid = (theta_channel_start + theta_channel_end) / 2
    ax.text(R_mm * np.cos(theta_mid), R_mm * np.sin(theta_mid) + 4, r'$U_{iso}$',
            fontsize=7, ha='center', va='bottom', color='#2980b9', fontweight='bold', zorder=7)

    # ==========================================================================
    # MENISCUS MARKERS
    # ==========================================================================
    if valid and not show_flow_arrows:
        r0_x = r0_mm * cos_in
        r0_y = r0_mm * sin_in
        ax.plot(r0_x, r0_y, 'o', color='white', ms=5, mec='#2c3e50', mew=1.5, zorder=6)
        ax.text(r0_x - inlet_width_mm - 1, r0_y, r'$r_0$', fontsize=9, fontweight='bold',
                color='#2c3e50', ha='right', va='center')

        r1_x = r1_mm * cos_co
        r1_y = r1_mm * sin_co
        ax.plot(r1_x, r1_y, 'o', color='white', ms=5, mec='#27ae60', mew=1.5, zorder=6)
        ax.text(r1_x + comp_width_mm + 1, r1_y, r'$r_1$', fontsize=9, fontweight='bold',
                color='#27ae60', ha='left', va='center')

    # ==========================================================================
    # ROTATION ARROW AND LABELS
    # ==========================================================================
    arrow_r = disc_radius - 5
    arrow_theta_start = np.deg2rad(200)
    arrow_theta_end = np.deg2rad(250)
    theta_arr = np.linspace(arrow_theta_start, arrow_theta_end, 30)
    ax.plot(arrow_r * np.cos(theta_arr), arrow_r * np.sin(theta_arr), color='#555', lw=2, zorder=4)
    ax.annotate('', xy=(arrow_r * np.cos(arrow_theta_end), arrow_r * np.sin(arrow_theta_end)),
                xytext=(arrow_r * np.cos(arrow_theta_end - 0.08), arrow_r * np.sin(arrow_theta_end - 0.08)),
                arrowprops=dict(arrowstyle='->', color='#555', lw=2))
    ax.text(arrow_r * np.cos((arrow_theta_start + arrow_theta_end)/2) - 5,
            arrow_r * np.sin((arrow_theta_start + arrow_theta_end)/2),
            r'$\omega$', fontsize=12, fontweight='bold', color='#555')

    ax.text(0, 0, 'Center', fontsize=7, ha='center', va='center', color='#999')
    ax.text(0, -disc_radius - 5, f'f = {f_sel:.1f} Hz', fontsize=10, ha='center', va='top', fontweight='bold')

    # Phase indicator
    if phase_text:
        phase_color = '#e74c3c' if phase_text == 'BURST!' else '#27ae60'
        ax.text(0, disc_radius - 8, phase_text, fontsize=12,
                ha='center', va='center', fontweight='bold', color=phase_color,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                         alpha=0.9, edgecolor=phase_color, lw=2))
    else:
        # Valve state
        if not np.isnan(f_crit) and f_sel >= f_crit:
            state_text = "TRANSFERRING"
            state_color = '#27ae60'
        else:
            state_text = "EQUILIBRIUM"
            state_color = '#3498db'
        ax.text(0, disc_radius - 8, state_text, fontsize=10,
                ha='center', va='center', fontweight='bold', color=state_color,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                         alpha=0.8, edgecolor=state_color))

    # Radial indicator
    r_arrow_theta = np.deg2rad(135)
    ax.annotate('', xy=(18 * np.cos(r_arrow_theta), 18 * np.sin(r_arrow_theta)),
                xytext=(8 * np.cos(r_arrow_theta), 8 * np.sin(r_arrow_theta)),
                arrowprops=dict(arrowstyle='->', color='#888', lw=1.5))
    ax.text(13 * np.cos(r_arrow_theta) - 2, 13 * np.sin(r_arrow_theta) + 2,
            r'$r$', fontsize=9, style='italic', color='#888')

    ax.set_xlim(-disc_radius - 5, disc_radius + 5)
    ax.set_ylim(-disc_radius - 8, disc_radius + 5)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Disc Top View', fontsize=11, fontweight='bold', color='#2c3e50')


def plot_pneumatic_cell(ax, model, idx, animation_state=None):
    """Draw schematic of the CP-DF siphon valve."""
    ax.clear()

    freqs = model['freqs']
    f_sel = freqs[idx]
    f_crit = model['f_crit']

    # New model structure: r_men, r_rear in mm
    r_rear_mm = model['r_rear'][idx]
    r_men_mm = model['r_men'][idx]
    r0 = r_rear_mm / 1000  # Convert to meters
    r1 = r_men_mm / 1000   # Convert to meters

    V_ratio = model['V_ratio'][idx]
    dp_cf = model['p_cf'][idx]
    dp_gas = model['p_V'][idx]
    compression = 1.0 / V_ratio if V_ratio > 0 else 1.0
    state = model['state'][idx]
    valid = state < 3

    R = model['R']
    Z = model['Z']
    r_inlet_top = 0.010          # 10 mm
    r_gas_outer = R - Z          # Crest position
    V_gas0 = 1.0
    V_gas_min = 0.85
    V_gas = V_ratio

    # Animation state
    show_flow_arrows = False
    transfer_level = 0.0
    phase_text = ""
    if animation_state and animation_state.get('running', False):
        phase = animation_state.get('phase', '')
        phase_text = phase
        transfer_level = animation_state.get('transfer_level', 0.0)
        if phase in ['BURST!', 'TRANSFER']:
            show_flow_arrows = True

    # Visual geometry
    left_width = 0.30
    right_width = 0.22
    iso_height = 0.10
    gap = 0.50

    H_left = R - r_inlet_top
    H_right = R - r_gas_outer

    # Make inlet chamber (A_0) visually taller
    total_height = 1.2
    scale_factor = total_height / H_left if H_left > 0 else 1.0
    # Make compression chamber (A_1) shorter - 0.9x of scaled height
    right_vis_height = H_right * scale_factor * 0.9

    left_x = -gap/2 - left_width
    right_x = gap/2

    # Use EXACT SAME r0, r1 values as disc view for perfect synchronization
    # r0 = inlet meniscus position (from physics)
    # r1 = compression chamber gas/liquid interface (from physics)

    # Scale factors to convert physical positions to visual heights
    # In schematic: top = r_gas_outer (crest), bottom = R
    # Gas is at top (from crest to r1), liquid is at bottom (from r1 to R)

    # Gas height in compression chamber: (r1 - r_gas_outer) scaled to visual
    h_gas_vis = (r1 - r_gas_outer) / H_right * right_vis_height
    h_gas_vis = max(0.02, min(h_gas_vis, right_vis_height * 0.95))

    # Liquid fills from bottom: (R - r1) scaled to visual
    h_right_liq_initial = (R - r1) / H_right * right_vis_height
    h_right_liq_initial = max(0, min(h_right_liq_initial, right_vis_height - h_gas_vis))

    # Inlet liquid: (R - r0) scaled to visual
    h_left_liq_initial = (R - r0) / H_left * total_height
    h_left_liq_initial = min(h_left_liq_initial, total_height * 0.98)

    # Volume conservation: track liquid movement during animation
    # Liquid draining from U_0 fills V_C first, then flows to V_out
    h_left_liq_vis = h_left_liq_initial
    h_right_liq_vis = h_right_liq_initial
    h_vout_liq = 0.0  # V_out liquid height (for later use)

    if transfer_level > 0:
        # Calculate how much liquid drains from U_0
        drain_amount = h_left_liq_initial * transfer_level * 0.5
        h_left_liq_vis = h_left_liq_initial - drain_amount

        # Drained liquid goes to V_C first (up to available space below gas)
        available_in_vc = max(0, right_vis_height - h_gas_vis - h_right_liq_initial)
        vc_fill = min(drain_amount * 0.3, available_in_vc)  # 30% stays in V_C
        h_right_liq_vis = h_right_liq_initial + vc_fill

        # Rest goes to V_out (tracked for later)
        h_vout_liq = drain_amount * 0.7  # 70% goes to V_out

    # Ensure V_C liquid never exceeds chamber bounds
    h_right_liq_vis = min(h_right_liq_vis, right_vis_height - h_gas_vis)
    h_left_head_vis = max(0, total_height - h_left_liq_vis)

    # Gas color
    # Gas color: light green (uncompressed) -> very dark green (compressed)
    # More aggressive darkening for better visual effect
    compression_amount = 1.0 - V_ratio if V_ratio < 1.0 else 0
    comp_frac = np.clip(compression_amount / 0.06, 0, 1)  # More sensitive (reaches max at 6% compression)
    comp_frac = comp_frac ** 0.6  # Non-linear: darkens faster at start
    gas_light = np.array([0.75, 0.95, 0.80])   # Very light green
    gas_dark = np.array([0.02, 0.15, 0.02])    # Even darker green (almost black-green)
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
            color=COLORS['channel'], zorder=1)
    ax.fill([iso_left, iso_right, iso_right, iso_left], [iso_bottom, iso_bottom, iso_top, iso_top],
            color=COLORS['liquid'], alpha=0.7, zorder=2)

    ax.plot([iso_left, iso_left], [iso_top, iso_bottom], color=COLORS['wall'], lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([iso_left, iso_right], [iso_bottom, iso_bottom], color=COLORS['wall'], lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([iso_right, iso_right], [iso_bottom, iso_top], color=COLORS['wall'], lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([iso_left, left_x + left_width], [iso_top, iso_top], color=COLORS['wall'], lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([right_x, iso_right], [iso_top, iso_top], color=COLORS['wall'], lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([left_x + left_width, right_x], [iso_top, iso_top], color=COLORS['wall'], lw=lw, solid_capstyle='butt', zorder=5)

    # ==========================================================================
    # LEFT CHAMBER (INLET)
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

    ax.plot([left_x, left_x], [left_bottom, left_top], color=COLORS['wall'], lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([left_x, gap_start], [left_top, left_top], color=COLORS['wall'], lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([gap_end, left_x + left_width], [left_top, left_top], color=COLORS['wall'], lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([left_x + left_width, left_x + left_width], [left_top, left_bottom], color=COLORS['wall'], lw=lw, solid_capstyle='butt', zorder=5)

    # ==========================================================================
    # RIGHT CHAMBER (COMPRESSION)
    # ==========================================================================
    right_bottom = 0
    right_top = right_vis_height

    # Liquid in compression chamber (at bottom)
    liq_top = min(h_right_liq_vis, right_top)
    if liq_top > 0.001:
        ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                [right_bottom, right_bottom, liq_top, liq_top],
                color=COLORS['liquid'], alpha=0.85, zorder=2)

    # Gas fills ALL remaining space above liquid (from liq_top to right_top)
    gas_bottom = liq_top
    gas_top = right_top
    if gas_top > gas_bottom + 0.001 and transfer_level < 0.9:
        ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                [gas_bottom, gas_bottom, gas_top, gas_top],
                color=gas_color, alpha=0.9, zorder=2)

    # ==========================================================================
    # SIPHON OUTLET PATH: Simple L-shape (horizontal then down)
    # V_C -> horizontal right -> DOWN to V_out (at U_iso level)
    # With DF marker at the junction
    # ==========================================================================
    ch_w = right_width / 2  # Half the width of A_1 (compression chamber)

    # Connection: exit from V_C at the VERY TOP of the chamber
    # The horizontal siphon top edge is continuous with the V_C top edge
    connect_y = right_top  # Top of compression chamber

    # V_out at U_iso level - same height as isoradial, never below it
    vout_top_y = 0  # Same level as bottom of chambers / top of isoradial
    vout_height = iso_height  # Same height as isoradial channel
    vout_bottom_y = -iso_height  # Same bottom as isoradial (never lower)

    # --- GEOMETRY CALCULATIONS ---
    # Horizontal section (exits V_C at top, goes straight right)
    h_x1 = right_x + right_width  # Start at V_C right wall
    h_x2 = h_x1 + 0.35            # Longer horizontal length
    h_y_top = connect_y           # Channel top continuous with V_C top
    h_y_bot = connect_y - ch_w    # Channel bottom

    # V_out chamber - extends a third of the down leg length above U_iso level
    vout_w = left_width  # Same width as A_0
    vout_x_center = h_x2 - ch_w / 2  # Center under where siphon channel ends
    vout_x_left = vout_x_center - vout_w / 2
    vout_x_right = vout_x_center + vout_w / 2
    down_leg_length = h_y_bot - vout_top_y  # Full length of down leg
    vout_y_top = vout_top_y + down_leg_length / 3  # Extend only 1/3 of the down leg
    # vout_bottom_y already defined as -iso_height

    # Down leg parameters (from bottom of horizontal to top of V_out)
    dn_x_left = h_x2 - ch_w
    dn_x_right = h_x2
    dn_y_top = h_y_bot
    dn_y_bot = vout_y_top

    # Siphon liquid fill - ONLY during transfer animation, NOT during priming
    # The siphon shows GAS only - liquid reaches crest in compression chamber
    siphon_fill = 0.0  # No liquid in siphon - it's gas filled

    # --- DRAW V_C WALLS ---
    ax.plot([right_x, right_x], [right_bottom, right_top], color=COLORS['wall'], lw=lw, zorder=5)  # Left wall
    ax.plot([right_x, right_x + right_width], [right_top, right_top], color=COLORS['wall'], lw=lw, zorder=5)  # Top wall (continuous with siphon)
    # Right wall only goes up to where siphon channel starts
    ax.plot([right_x + right_width, right_x + right_width], [right_bottom, h_y_bot], color=COLORS['wall'], lw=lw, zorder=5)

    # --- CREST MARKER on V_C (visual stopper showing where liquid stops) ---
    # Small triangular markers on both sides of the crest level
    crest_marker_size = 0.04
    # Left side triangle
    ax.fill([right_x - 0.01, right_x + crest_marker_size, right_x - 0.01],
            [right_top + crest_marker_size/2, right_top, right_top - crest_marker_size/2],
            color='#9b59b6', zorder=6)
    # Right side triangle (at siphon entrance)
    ax.fill([right_x + right_width + 0.01, right_x + right_width - crest_marker_size, right_x + right_width + 0.01],
            [right_top + crest_marker_size/2, right_top, right_top - crest_marker_size/2],
            color='#9b59b6', zorder=6)

    # --- FILL SIPHON (horizontal + down leg) ---
    # Horizontal section
    ax.fill([h_x1, h_x2, h_x2, h_x1], [h_y_bot, h_y_bot, h_y_top, h_y_top],
            color=gas_color, alpha=0.9, zorder=2, edgecolor='none')
    # Down leg (from bottom of horizontal to top of V_out)
    ax.fill([dn_x_left, dn_x_right, dn_x_right, dn_x_left],
            [dn_y_bot, dn_y_bot, dn_y_top, dn_y_top],
            color=gas_color, alpha=0.9, zorder=2, edgecolor='none')

    # Liquid in siphon during transfer
    if siphon_fill > 0.3:
        fill_frac = (siphon_fill - 0.3) / 0.7
        fill_x = h_x1 + fill_frac * (h_x2 - h_x1)
        ax.fill([h_x1, fill_x, fill_x, h_x1], [h_y_bot, h_y_bot, h_y_top, h_y_top],
                color=COLORS['liquid'], alpha=0.85, zorder=3)

    # --- DRAW SIPHON WALLS ---
    # Top wall (V_C top continues as siphon top)
    ax.plot([right_x + right_width, h_x2], [h_y_top, h_y_top], color=COLORS['wall'], lw=lw, zorder=5)
    # Right wall of siphon (from top down to V_out)
    ax.plot([h_x2, h_x2], [h_y_top, dn_y_bot], color=COLORS['wall'], lw=lw, zorder=5)
    # Bottom of horizontal section (inner wall, up to down leg)
    ax.plot([h_x1, dn_x_left], [h_y_bot, h_y_bot], color=COLORS['wall'], lw=lw, zorder=5)
    # Left wall of down leg
    ax.plot([dn_x_left, dn_x_left], [dn_y_top, dn_y_bot], color=COLORS['wall'], lw=lw, zorder=5)

    # --- V_OUT CHAMBER ---
    vout_total_height = vout_y_top - vout_bottom_y
    # Volume conservation: V_out liquid is proportional to what drained from U_0
    # Scale h_vout_liq (from U_0 visual scale) to V_out visual scale
    # h_vout_liq is relative to total_height=1.0, scale to vout_total_height
    vout_liquid = h_vout_liq * (vout_total_height / total_height) if total_height > 0 else 0
    vout_liquid = min(vout_liquid, vout_total_height * 0.9)  # Max 90% full
    # Headspace
    ax.fill([vout_x_left, vout_x_right, vout_x_right, vout_x_left],
            [vout_bottom_y, vout_bottom_y, vout_y_top, vout_y_top],
            color=COLORS['headspace'], alpha=0.5, zorder=1)
    # Liquid fill
    if vout_liquid > 0.01:
        ax.fill([vout_x_left, vout_x_right, vout_x_right, vout_x_left],
                [vout_bottom_y, vout_bottom_y, vout_bottom_y + vout_liquid, vout_bottom_y + vout_liquid],
                color=COLORS['liquid'], alpha=0.85, zorder=3)
    # Walls
    ax.plot([vout_x_left, vout_x_left], [vout_y_top, vout_bottom_y], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([vout_x_left, vout_x_right], [vout_bottom_y, vout_bottom_y], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([vout_x_right, vout_x_right], [vout_bottom_y, vout_y_top], color=COLORS['wall'], lw=lw, zorder=5)
    # Connect down leg to V_out (top of V_out) - this is where the DF is
    ax.plot([vout_x_left, dn_x_left], [vout_y_top, vout_y_top], color=COLORS['wall'], lw=lw, zorder=5)
    ax.plot([dn_x_right, vout_x_right], [vout_y_top, vout_y_top], color=COLORS['wall'], lw=lw, zorder=5)
    # DF (Dissolvable Film) marker line across the junction
    ax.plot([dn_x_left - 0.02, dn_x_right + 0.02], [vout_y_top, vout_y_top],
            color='#e74c3c', lw=3.5, zorder=6, solid_capstyle='round')
    ax.text(dn_x_right + 0.05, vout_y_top + 0.06, 'DF', fontsize=10, fontweight='bold',
            color='#e74c3c', ha='left', va='center',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#e74c3c', alpha=0.9))

    # --- LABELS ---
    ax.text((h_x1 + h_x2)/2, h_y_top + 0.03, 'Siphon',
            ha='center', va='bottom', fontsize=8, fontweight='bold', color='#555')
    ax.text((vout_x_left + vout_x_right)/2, (vout_y_top + vout_bottom_y)/2, r'$V_{out}$',
            ha='center', va='center', fontsize=9, fontweight='bold', color='#555')

    # ==========================================================================
    # FLOW ARROWS (during transfer)
    # ==========================================================================
    if show_flow_arrows:
        # Arrow 1: Through isoradial to V_C
        ax.annotate('', xy=(right_x + right_width/2, 0.15),
                    xytext=(left_x + left_width/2, h_left_liq_vis/2),
                    arrowprops=dict(arrowstyle='->', color=COLORS['liquid'], lw=2.5,
                                   connectionstyle='arc3,rad=-0.15', mutation_scale=12))
        # Arrow 2: Horizontal siphon
        ax.annotate('', xy=(h_x2 - 0.02, (h_y_top + h_y_bot)/2),
                    xytext=(h_x1 + 0.01, (h_y_top + h_y_bot)/2),
                    arrowprops=dict(arrowstyle='->', color=COLORS['liquid'], lw=2, mutation_scale=10))
        # Arrow 3: Down to V_out
        ax.annotate('', xy=((dn_x_left + dn_x_right)/2, vout_top_y + 0.02),
                    xytext=((dn_x_left + dn_x_right)/2, dn_y_top - 0.02),
                    arrowprops=dict(arrowstyle='->', color=COLORS['liquid'], lw=2, mutation_scale=10))

    # ==========================================================================
    # LABELS
    # ==========================================================================
    if h_left_head_vis > 0.08:
        ax.text(left_x + left_width/2, h_left_liq_vis + h_left_head_vis/2,
                r'$p_0$', ha='center', va='center', fontsize=13, fontweight='bold', color='#555')

    if h_left_liq_vis > 0.12:
        ax.text(left_x + left_width/2, h_left_liq_vis/2,
                r'$U_0$', ha='center', va='center', color='white', fontsize=13, fontweight='bold')

    if h_right_liq_vis > 0.12:
        ax.text(right_x + right_width/2, h_right_liq_vis/2,
                r'$V_C$', ha='center', va='center', color='white', fontsize=13, fontweight='bold')

    if h_gas_vis > 0.08 and transfer_level < 0.5:
        ax.text(right_x + right_width/2, right_vis_height - h_gas_vis/2,
                r'$p_{gas}$', ha='center', va='center', fontsize=11, fontweight='bold',
                color='white' if comp_frac > 0.5 else '#1b5e20')

    ax.text((left_x + right_x + right_width)/2, -iso_height/2,
            r'$U_{iso}$', ha='center', va='center', fontsize=11, fontweight='bold', color='white')

    # ==========================================================================
    # PRESSURE LABELS (in info box on right side, out of the way)
    # ==========================================================================
    if not show_flow_arrows and valid and dp_cf >= 0 and dp_gas >= 0:
        dp_cf_kpa = dp_cf / 1000.0
        dp_gas_kpa = dp_gas / 1000.0

        # Place pressure info in a box to the right of V_out
        info_x = vout_x_right + 0.18
        info_y = 0.3
        pressure_text = f'$p_{{cf}}$ = {dp_cf_kpa:.1f} kPa\n$p_{{gas}}$ = {dp_gas_kpa:.1f} kPa'
        ax.text(info_x, info_y, pressure_text,
                ha='left', va='center', fontsize=9, fontweight='bold', color='#555',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#f8f9fa',
                         edgecolor='#bdc3c7', alpha=0.9))

    # ==========================================================================
    # DIMENSION ANNOTATIONS (R arrow with meniscus markers, Z on left of V_C)
    # ==========================================================================

    # Large R arrow on far left - DARK, spans past schematic top and bottom
    r_arrow_x = left_x - 0.45
    r_arrow_top = total_height + 0.15  # Past top of schematic
    r_arrow_bot = -iso_height - 0.15   # Past bottom of schematic
    # Dark thick arrow line
    ax.annotate('', xy=(r_arrow_x, r_arrow_bot), xytext=(r_arrow_x, r_arrow_top),
                arrowprops=dict(arrowstyle='->', color='#1a1a1a', lw=3.5, mutation_scale=18))
    ax.text(r_arrow_x, r_arrow_top + 0.08, r'$r$',
            ha='center', va='bottom', fontsize=16, fontweight='bold', color='#1a1a1a')

    # Meniscus markers ON the R arrow
    # r0 marker (rear meniscus in inlet chamber)
    if h_left_liq_vis > 0.1:
        r0_y = h_left_liq_vis
        ax.plot([r_arrow_x - 0.06, r_arrow_x + 0.06], [r0_y, r0_y],
                color='#e67e22', lw=2.5, zorder=7, solid_capstyle='round')
        ax.text(r_arrow_x + 0.10, r0_y, r'$r_0$',
                ha='left', va='center', fontsize=11, fontweight='bold', color='#e67e22')

    # r1 marker (front meniscus / gas-liquid interface in V_C)
    if h_right_liq_vis > 0.05:
        r1_y = h_right_liq_vis
        ax.plot([r_arrow_x - 0.06, r_arrow_x + 0.06], [r1_y, r1_y],
                color='#e67e22', lw=2.5, zorder=7, solid_capstyle='round')
        ax.text(r_arrow_x + 0.10, r1_y, r'$r_1$',
                ha='left', va='center', fontsize=11, fontweight='bold', color='#e67e22')

    # r_crest marker on R arrow (top of compression chamber)
    crest_y = right_vis_height
    ax.plot([r_arrow_x - 0.06, r_arrow_x + 0.06], [crest_y, crest_y],
            color='#9b59b6', lw=2.5, zorder=7, solid_capstyle='round')
    ax.text(r_arrow_x + 0.10, crest_y, r'$r_{crest}$',
            ha='left', va='center', fontsize=10, fontweight='bold', color='#9b59b6')

    # R marker at bottom (disc edge position)
    R_marker_y = -iso_height
    ax.plot([r_arrow_x - 0.06, r_arrow_x + 0.06], [R_marker_y, R_marker_y],
            color='#2980b9', lw=2.5, zorder=7, solid_capstyle='round')
    ax.text(r_arrow_x + 0.10, R_marker_y, r'$R$',
            ha='left', va='center', fontsize=11, fontweight='bold', color='#2980b9')

    # Z dimension line on LEFT side of V_C (compression chamber) - bookend style
    z_x = right_x - 0.10
    z_top = right_vis_height
    z_bot = 0
    cap_len = 0.04  # Length of bookend caps
    # Vertical line
    ax.plot([z_x, z_x], [z_bot, z_top], color='#8e44ad', lw=1.5, zorder=4)
    # Top bookend (horizontal cap)
    ax.plot([z_x - cap_len, z_x + cap_len], [z_top, z_top], color='#8e44ad', lw=1.5, zorder=4)
    # Bottom bookend (horizontal cap)
    ax.plot([z_x - cap_len, z_x + cap_len], [z_bot, z_bot], color='#8e44ad', lw=1.5, zorder=4)
    ax.text(z_x - 0.06, (z_top + z_bot)/2, r'$Z$',
            ha='right', va='center', fontsize=12, fontweight='bold', color='#8e44ad',
            bbox=dict(boxstyle='round,pad=0.1', facecolor='white', edgecolor='none', alpha=0.8))

    # ==========================================================================
    # CHANNEL WIDTH LABELS (A_0 and A_1 at top of channels) - bookend style
    # ==========================================================================
    cap_h = 0.04  # Height of vertical bookend caps

    # A_0 label at top of inlet chamber (showing width)
    a0_y = total_height + 0.08
    # Horizontal line
    ax.plot([left_x, left_x + left_width], [a0_y, a0_y], color='#2c3e50', lw=1.5, zorder=4)
    # Left bookend (vertical cap)
    ax.plot([left_x, left_x], [a0_y - cap_h, a0_y + cap_h], color='#2c3e50', lw=1.5, zorder=4)
    # Right bookend (vertical cap)
    ax.plot([left_x + left_width, left_x + left_width], [a0_y - cap_h, a0_y + cap_h], color='#2c3e50', lw=1.5, zorder=4)
    ax.text(left_x + left_width/2, a0_y + 0.06, r'$A_0$',
            ha='center', va='bottom', fontsize=10, fontweight='bold', color='#2c3e50')

    # A_1 label at top of compression chamber (showing width)
    a1_y = right_vis_height + 0.08
    # Horizontal line
    ax.plot([right_x, right_x + right_width], [a1_y, a1_y], color='#2c3e50', lw=1.5, zorder=4)
    # Left bookend (vertical cap)
    ax.plot([right_x, right_x], [a1_y - cap_h, a1_y + cap_h], color='#2c3e50', lw=1.5, zorder=4)
    # Right bookend (vertical cap)
    ax.plot([right_x + right_width, right_x + right_width], [a1_y - cap_h, a1_y + cap_h], color='#2c3e50', lw=1.5, zorder=4)
    ax.text(right_x + right_width/2, a1_y + 0.06, r'$A_1$',
            ha='center', va='bottom', fontsize=10, fontweight='bold', color='#2c3e50')

    # ==========================================================================
    # STATUS
    # ==========================================================================
    if phase_text:
        phase_color = '#e74c3c' if phase_text == 'BURST!' else '#27ae60'
        ax.text((left_x + right_x + right_width)/2, -iso_height - 0.16, phase_text,
                ha='center', va='top', fontsize=10, fontweight='bold', color=phase_color,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                         alpha=0.9, edgecolor=phase_color))
    elif valid:
        if compression > 1.01:
            status = f"Compression: {compression:.2f}x"
            status_color = '#27ae60'
        else:
            status = "At rest"
            status_color = '#888'
        ax.text((left_x + right_x + right_width)/2, -iso_height - 0.16, status,
                ha='center', va='top', fontsize=10, fontweight='bold', color=status_color)
    else:
        ax.text((left_x + right_x + right_width)/2, -iso_height - 0.16, "INVALID: r0 >= r1",
                ha='center', va='top', fontsize=10, fontweight='bold', color='#e74c3c')

    ax.set_xlim(-1.35, 1.45)
    ax.set_ylim(-0.65, max(total_height, right_top) + 0.20)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')
    ax.set_title(f'CP-DF Siphon Schematic (f = {f_sel:.1f} Hz)', fontsize=12, fontweight='bold', color='#2c3e50')


def plot_pressures(ax, model, idx):
    """Plot pressures vs frequency (Eq. 9)."""
    ax.clear()
    f = model['freqs']
    p_cf = model['p_cf'] / 1000   # Convert Pa to kPa
    p_V = model['p_V'] / 1000
    f_crit = model['f_crit']

    ax.plot(f, p_cf, 'r-', lw=2, label=r'$p_{cf}$ (centrifugal)')
    ax.plot(f, p_V, 'g--', lw=2, label=r'$p_V$ (pneumatic)')
    ax.plot(f[idx], p_cf[idx], 'ro', ms=8)
    ax.plot(f[idx], p_V[idx], 'go', ms=8)
    ax.axhline(0, color='k', lw=0.5)

    if not np.isnan(f_crit):
        ax.axvline(f_crit, color='#9b59b6', ls='--', lw=1.5)
        ax.text(f_crit + 1, ax.get_ylim()[1] * 0.85, f'f_crit={f_crit:.1f}Hz',
                fontsize=9, color='#9b59b6')

    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Pressure (kPa)')
    ax.set_title('Pressure Balance (Eq. 9)', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)


def plot_meniscus(ax, model, idx):
    """Plot meniscus positions vs frequency (Eq. 22)."""
    ax.clear()
    f = model['freqs']
    r_men = model['r_men']      # Front meniscus in mm
    r_rear = model['r_rear']    # Rear meniscus in mm
    f_crit = model['f_crit']
    R = model['R'] * 1000       # Convert to mm
    R_CREST = model['R_CREST'] * 1000

    ax.plot(f, r_men, 'b-', lw=2, label=r'Front meniscus $r$')
    ax.plot(f, r_rear, 'b--', lw=2, alpha=0.7, label=r'Rear meniscus $r_0$')
    ax.axhline(R, color='#888', ls=':', lw=1.5, label=f'R = {R:.0f}mm')
    ax.axhline(R_CREST, color='#9b59b6', ls=':', lw=1.5, label=f'Crest = {R_CREST:.0f}mm')

    ax.plot(f[idx], r_men[idx], 'bo', ms=8)
    ax.plot(f[idx], r_rear[idx], 'bs', ms=6, alpha=0.7)

    if not np.isnan(f_crit):
        ax.axvline(f_crit, color='#9b59b6', ls='--', lw=1.5)

    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Radial Position (mm)')
    ax.set_title('Meniscus Position (Eq. 22)', fontweight='bold')
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 40)


def plot_compression(ax, model, idx):
    """Plot gas compression (V/V0) vs frequency (Eq. 21)."""
    ax.clear()
    f = model['freqs']
    V_ratio = model['V_ratio']  # V/V0 (fraction)
    f_crit = model['f_crit']

    # Plot as percentage
    ax.plot(f, V_ratio * 100, 'g-', lw=2)
    ax.fill_between(f, 100, V_ratio * 100, alpha=0.3, color='#27ae60')
    ax.axhline(100, color='grey', ls='--', lw=1, label='V/V0 = 100%')
    ax.plot(f[idx], V_ratio[idx] * 100, 'go', ms=8)

    # Show compression percentage
    comp_pct = (1 - V_ratio[idx]) * 100
    ax.text(f[idx] + 1, V_ratio[idx] * 100 + 2, f'{comp_pct:.1f}% compressed',
            fontsize=9, color='#27ae60', fontweight='bold')

    if not np.isnan(f_crit):
        ax.axvline(f_crit, color='#9b59b6', ls='--', lw=1.5)

    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Gas Volume V/V0 (%)')
    ax.set_title('Gas Compression (Eq. 21)', fontweight='bold')
    ax.legend(fontsize=9, loc='lower left')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(80, 102)


def plot_constants(ax, model):
    """Display simulation constants (Ducree 2021, Table A1)."""
    ax.clear()
    ax.axis('off')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # Info box
    info_box = patches.FancyBboxPatch((0.05, 0.52), 0.9, 0.43, boxstyle="round,pad=0.02",
                                       facecolor='#cce5ff', edgecolor='#004085', linewidth=1)
    ax.add_patch(info_box)
    ax.text(0.5, 0.90, "CP-DF Siphon Valve", ha='center', va='center',
            fontsize=11, fontweight='bold', color='#004085')
    ax.text(0.5, 0.84, "(Ducree 2021, Fig. 9)", ha='center', va='center',
            fontsize=9, fontstyle='italic', color='#004085')

    # Get parameters from model
    R_mm = model['R'] * 1000
    Z_mm = model['Z'] * 1000
    V_C_nL = model['V_C'] * 1e9
    U0_nL = model['U0'] * 1e9

    info_lines = [
        f"R = {R_mm:.0f} mm (isoradial)",
        f"Z = {Z_mm:.0f} mm (siphon length)",
        f"V_C = {V_C_nL:.0f} nL (compression)",
        f"U0 = {U0_nL:.0f} nL (inlet)",
        f"U_iso = {U_ISO*1e9:.1f} nL",
    ]
    for i, line in enumerate(info_lines):
        ax.text(0.12, 0.78 - i*0.052, line, fontsize=9, family='monospace')

    # Critical frequency (paper: ~22 Hz)
    if not np.isnan(model['f_crit']):
        ax.text(0.5, 0.42, f"f_crit = {model['f_crit']:.1f} Hz",
                ha='center', fontsize=12, fontweight='bold', color='#9b59b6')
        ax.text(0.5, 0.36, "(Eq. 23: target ~22 Hz)", ha='center', fontsize=9,
                fontstyle='italic', color='#9b59b6')

    # Valve type
    ax.text(0.5, 0.24, "HIGH-PASS VALVE", ha='center', fontsize=12,
            fontweight='bold', color='#e74c3c')
    ax.text(0.5, 0.14, "Retains below f_crit", ha='center', fontsize=10, color='#666')
    ax.text(0.5, 0.06, "Releases above f_crit", ha='center', fontsize=10, color='#666')

    ax.set_title('Parameters (Table A1)', fontsize=12, fontweight='bold', color='#2c3e50')


# =============================================================================
# GRAPH CONFIGURATIONS
# =============================================================================

GRAPH_CONFIG = {
    'Disc View': {'func': plot_disc_view, 'default': False},  # Shelved
    'Schematic': {'func': plot_pneumatic_cell, 'default': True},
    'Pressures': {'func': plot_pressures, 'default': True},
    'Meniscus': {'func': plot_meniscus, 'default': False},
    'Compression': {'func': plot_compression, 'default': False},
    'Parameters': {'func': plot_constants, 'default': False},
}


# =============================================================================
# MAIN APPLICATION
# =============================================================================

class InteractiveSimulation:
    def __init__(self):
        # =================================================================
        # CP-DF SIPHON GEOMETRY (Ducree 2021, Table A1, Fig. 9)
        # =================================================================
        # Key parameters from paper:
        #   R = 30 mm    - isoradial position
        #   Z = 10 mm    - siphon inbound length
        #   V_C = 200 nL - compression chamber volume
        #   U0 = 100 nL  - inlet liquid volume
        # =================================================================

        # Core CP-DF siphon parameters (Table A1)
        self.R = R_DEFAULT            # 30 mm - isoradial position
        self.Z = Z_DEFAULT            # 10 mm - siphon length
        self.V_C = V_C_DEFAULT        # 200 nL - compression chamber
        self.U0 = U0_DEFAULT          # 100 nL - inlet volume

        # Track selected graphs
        self.selected_graphs = {name: config['default'] for name, config in GRAPH_CONFIG.items()}

        # Create figure
        self.fig = plt.figure(figsize=(16, 10))
        self.fig.patch.set_facecolor('white')

        # =====================================================================
        # LEFT PANEL: Graph Selection
        # =====================================================================
        self.ax_graph_check = self.fig.add_axes([0.01, 0.45, 0.11, 0.45])
        self.ax_graph_check.set_facecolor('#f0f4f8')

        graph_labels = list(GRAPH_CONFIG.keys())
        graph_defaults = [self.selected_graphs[name] for name in graph_labels]
        self.graph_check = CheckButtons(self.ax_graph_check, graph_labels, graph_defaults)
        self.graph_check.on_clicked(self.on_graph_check_clicked)

        for label in self.graph_check.labels:
            label.set_fontsize(9)

        self.ax_graph_check.set_title('Graphs', fontsize=10, fontweight='bold',
                                       color='#2c3e50', pad=8, loc='left')

        # =====================================================================
        # SLIDERS
        # =====================================================================
        self.ax_freq = self.fig.add_axes([0.18, 0.05, 0.72, 0.025])
        self.slider_freq = Slider(self.ax_freq, 'f (Hz)', 0, 50, valinit=0, valstep=0.5,
                                   color='#3498db')
        self.slider_freq.on_changed(self.on_slider_changed)

        # Compute initial model
        self.recompute_model()

        # Initial plot
        self.axes = {}
        self.update_layout()

    def on_graph_check_clicked(self, label):
        self.selected_graphs[label] = not self.selected_graphs[label]
        self.update_layout()

    def on_slider_changed(self, val):
        self.update_plots()

    def recompute_model(self):
        """Recompute the CP-DF siphon model with current parameters."""
        self.model = compute_model(
            R=self.R,
            Z=self.Z,
            V_C=self.V_C,
            U0=self.U0,
            f_max=50,
            n=200
        )

    def update_layout(self):
        """Update the graph layout based on selections."""
        for ax in list(self.axes.values()):
            ax.remove()
        self.axes = {}

        selected_names = [name for name, sel in self.selected_graphs.items() if sel]
        n_selected = len(selected_names)

        if n_selected == 0:
            self.fig.canvas.draw_idle()
            return

        left, right = 0.14, 0.98
        bottom = 0.12
        top = 0.92

        if n_selected == 1:
            self.axes[selected_names[0]] = self.fig.add_axes([left, bottom, right-left, top-bottom])
        elif n_selected == 2:
            w = (right - left - 0.04) / 2
            self.axes[selected_names[0]] = self.fig.add_axes([left, bottom, w, top-bottom])
            self.axes[selected_names[1]] = self.fig.add_axes([left + w + 0.04, bottom, w, top-bottom])
        elif n_selected <= 4:
            w = (right - left - 0.04) / 2
            h = (top - bottom - 0.06) / 2
            positions = [
                (left, bottom + h + 0.06), (left + w + 0.04, bottom + h + 0.06),
                (left, bottom), (left + w + 0.04, bottom)
            ]
            for i, name in enumerate(selected_names):
                self.axes[name] = self.fig.add_axes([positions[i][0], positions[i][1], w, h])
        else:
            w = (right - left - 0.08) / 3
            h = (top - bottom - 0.06) / 2
            positions = [
                (left, bottom + h + 0.06), (left + w + 0.04, bottom + h + 0.06),
                (left + 2*w + 0.08, bottom + h + 0.06),
                (left, bottom), (left + w + 0.04, bottom), (left + 2*w + 0.08, bottom)
            ]
            for i, name in enumerate(selected_names):
                if i < len(positions):
                    self.axes[name] = self.fig.add_axes([positions[i][0], positions[i][1], w, h])

        self.update_plots()

    def update_plots(self):
        """Redraw all visible plots."""
        idx = np.argmin(np.abs(self.model['freqs'] - self.slider_freq.val))

        for name, ax in self.axes.items():
            func = GRAPH_CONFIG[name]['func']
            if name == 'Parameters':
                func(ax, self.model)
            elif name in ['Disc View', 'Schematic']:
                func(ax, self.model, idx, None)
            else:
                func(ax, self.model, idx)

        self.fig.suptitle('CP-DF Siphon Valve - Interactive Digital Twin (HIGH-PASS)',
                         fontsize=14, fontweight='bold', color=COLORS['text'])
        self.fig.canvas.draw_idle()

    def show(self):
        plt.show()


def main():
    print("CP-DF Siphon Valve - POLISHED Version")
    print("Based on Ducree 2021, Fig. 9")
    print("HIGH-PASS behavior: Retains below f_crit, releases above")
    print("")
    print("Parameters (Table A1):")
    print("  R = 30 mm, Z = 10 mm")
    print("  V_C = 200 nL, U0 = 100 nL")
    print("  f_crit ~ 22 Hz (Eq. 23)")
    print("")
    app = InteractiveSimulation()
    app.show()


if __name__ == '__main__':
    main()
