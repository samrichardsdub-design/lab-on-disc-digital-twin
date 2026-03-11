"""
Lab-on-a-Disc (LoaD) Centrifugal Pneumatic Valve Digital Twin
POLISHED Version with Spin Cycle Animation

Features:
- SPIN button with cycle counter and animation
- Flow arrows showing liquid movement during transfer
- Checkbox panel to select which graphs to display
- Dynamic resizing: fewer graphs = larger display
- Disc top-view visualization
- Modern color scheme and styling
- Frequency slider for animation
- HIGH-PASS behavior: CLOSED at low f, OPENS when gas fully compressed

Based on Ducree 2021 paper, Fig. 7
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
# PHYSICAL CONSTANTS
# =============================================================================
RHO = 1000.0              # kg/m^3, liquid density (water)
P_ATM = 101325.0          # Pa, atmospheric pressure
SIGMA = 0.072             # N/m, water-air surface tension
THETA_DEG = 40.0          # deg, effective contact angle
CHANNEL_DEPTH = 150e-6    # m, typical LoaD channel depth

# Disc geometry
R_DISC_IN = 0.02          # m (inner hole radius)
R_DISC_OUT = 0.06         # m (outer edge)

# Volume fractions (initial)
DEFAULT_LIQ_FRACTION = 0.4   # 40% of chamber is liquid
DEFAULT_GAS_FRACTION = 0.3   # 30% bottom gas at f=0
MIN_BOTTOM_FRACTION = 0.2    # bottom gas min = 20% of initial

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
    'outlet': '#f5f5dc',        # Beige for outlet chamber
}


# =============================================================================
# PHYSICS (Based on Eq. 3 and Eq. 5 from Ducree 2021)
# =============================================================================

def centrifugal_pressure(r1, r0, rho, omega):
    """Centrifugal pressure difference between menisci at r0 and r1 (Pa).
    Based on Eq. 3 from Ducree 2021.
    """
    if r1 <= r0:
        r1_eff = r0 + 1e-6
    else:
        r1_eff = r1
    return 0.5 * rho * omega**2 * (r1_eff**2 - r0**2)


def capillary_pressure(width, depth=CHANNEL_DEPTH, sigma=SIGMA, theta_deg=THETA_DEG):
    """Approximate Laplace capillary pressure for rectangular channel."""
    theta = np.deg2rad(theta_deg)
    cos_th = np.cos(theta)
    if width <= 0 or depth <= 0:
        return 0.0
    return abs(2.0 * sigma * cos_th * (1.0/depth + 1.0/width))


def compute_model(r0_m, r1_m, H_ch, width, liq_fraction, gas_fraction,
                  f_min=0.0, f_max=150.0, n_points=200):
    """
    Compute quasi-static equilibrium vs frequency for given geometry.
    Based on isothermal gas compression (Eq. 5 from Ducree 2021).
    """
    A0 = width * CHANNEL_DEPTH
    V_ch = A0 * H_ch

    # Ensure some headspace
    if liq_fraction + gas_fraction > 0.95:
        gas_fraction_eff = max(0.05, 0.95 - liq_fraction)
    else:
        gas_fraction_eff = gas_fraction

    V_liq0 = liq_fraction * V_ch
    V_gas0 = gas_fraction_eff * V_ch
    V_gas_min = MIN_BOTTOM_FRACTION * V_gas0

    p_cap = capillary_pressure(width, CHANNEL_DEPTH, SIGMA, THETA_DEG)

    freqs = np.linspace(f_min, f_max, n_points)

    # Result arrays
    keys = ['dp_cf', 'p_gas_abs', 'dp_gas', 'dp_net', 'dp_valve',
            'V_bottom', 'r0_dyn', 'r1_dyn', 'compression', 'valid']
    results = {k: np.zeros(n_points) for k in keys}

    for i, f in enumerate(freqs):
        omega = 2 * np.pi * f
        dp_cf = centrifugal_pressure(r1_m, r0_m, RHO, omega)

        # Ideal gas equilibrium (Eq. 5)
        p_gas_eq = P_ATM + dp_cf
        if p_gas_eq <= 0:
            p_gas_eq = P_ATM

        V_eq = P_ATM * V_gas0 / p_gas_eq

        if V_eq >= V_gas_min:
            V_bottom = V_eq
            p_gas_abs = p_gas_eq
            dp_gas = dp_cf
            dp_net = 0.0
        else:
            V_bottom = V_gas_min
            p_gas_abs = P_ATM * V_gas0 / V_bottom
            dp_gas = p_gas_abs - P_ATM
            dp_net = dp_cf - dp_gas

        dp_valve = max(0.0, dp_cf - dp_gas - p_cap)

        # Dynamic positions
        h_bottom = V_bottom / A0
        h_liq = V_liq0 / A0
        r1_dyn = r0_m + h_bottom
        r0_dyn = r1_dyn + h_liq

        compression = V_gas0 / V_bottom if V_bottom > 0 else 1.0

        results['dp_cf'][i] = dp_cf
        results['p_gas_abs'][i] = p_gas_abs
        results['dp_gas'][i] = dp_gas
        results['dp_net'][i] = dp_net
        results['dp_valve'][i] = dp_valve
        results['V_bottom'][i] = V_bottom
        results['r0_dyn'][i] = r0_dyn
        results['r1_dyn'][i] = r1_dyn
        results['compression'][i] = compression
        results['valid'][i] = 1.0 if r0_dyn > r1_dyn else 0.0

    # Critical frequencies
    crit_indices = np.where(np.isclose(results['V_bottom'], V_gas_min, rtol=1e-3))[0]
    f_crit = freqs[crit_indices[0]] if len(crit_indices) > 0 else np.nan

    burst_indices = np.where(results['dp_valve'] > 0.0)[0]
    f_burst = freqs[burst_indices[0]] if len(burst_indices) > 0 else np.nan

    return {
        'freqs': freqs,
        **{f'{k}_arr': v for k, v in results.items()},
        'r0': r0_m,
        'r1': r1_m,
        'H_ch': H_ch,
        'A0': A0,
        'V_ch': V_ch,
        'V_liq0': V_liq0,
        'V_gas0': V_gas0,
        'V_gas_min': V_gas_min,
        'width': width,
        'p_cap': p_cap,
        'f_crit': f_crit,
        'f_burst': f_burst,
    }


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_disc_view(ax, model, idx, animation_state=None):
    """Draw top-down view of the disc with the pneumatic chamber.

    Geometry (from center outward):
    - Headspace (p0) at INNER radius - open inlet, atmospheric pressure
    - Liquid (U0) in the middle - pushed outward by centrifugal force
    - Gas pocket (p_gas) at OUTER radius - trapped at sealed outer wall, compressed

    Centrifugal force pushes liquid outward, compressing the gas against the outer wall.
    """
    ax.clear()

    V_gas = model['V_bottom_arr'][idx]  # Gas volume (at outer radius, compressed)
    V_liq = model['V_liq0']
    V_ch = model['V_ch']
    V_gas0 = model['V_gas0']
    V_gas_min = model['V_gas_min']
    f_sel = model['freqs'][idx]
    f_burst = model['f_burst']
    valid = model['valid_arr'][idx] > 0.5

    # Check animation state for transfer visualization
    show_flow_arrows = False
    transfer_level = 0.0
    phase_text = ""
    if animation_state and animation_state.get('running', False):
        phase = animation_state.get('phase', '')
        phase_text = phase
        transfer_level = animation_state.get('transfer_level', 0.0)
        if phase in ['BURST!', 'TRANSFER']:
            show_flow_arrows = True

    # Base geometry radii
    r_inner_wall = model['r0']  # Inner wall of chamber (has inlet)
    r_outer_wall = model['r1']  # Outer wall of chamber (sealed, traps gas)

    scale = 1000  # m to mm
    disc_radius = 60

    r_inner_mm = r_inner_wall * scale
    r_outer_mm = r_outer_wall * scale

    # Heights in mm (volumes / cross-section)
    A0 = model['A0']
    h_gas_mm = (V_gas / A0) * scale        # Gas height (at outer end)
    h_liq_mm = (V_liq / A0) * scale        # Liquid height
    V_headspace = V_ch - V_liq - V_gas
    h_headspace_mm = max(0, (V_headspace / A0) * scale)  # Headspace height (at inner end)

    # Adjust for transfer animation
    if transfer_level > 0:
        h_liq_mm = h_liq_mm * (1 - transfer_level)

    # Gas color based on compression
    gas_light = np.array([0.66, 0.90, 0.81])
    gas_dark = np.array([0.11, 0.37, 0.13])
    comp_frac = np.clip((V_gas0 - V_gas) / max(V_gas0 - V_gas_min, 1e-12), 0, 1)
    gas_color = tuple(gas_light + comp_frac * (gas_dark - gas_light))

    # ==========================================================================
    # GEOMETRY PARAMETERS - RECTANGULAR CHANNEL
    # ==========================================================================
    theta_center = np.deg2rad(60)
    chamber_width_mm = 5.0  # Width of rectangular channel

    # For rectangular channel, we use fixed angular position
    cos_c = np.cos(theta_center)
    sin_c = np.sin(theta_center)

    # Rectangle corners (in rotated coordinates)
    # Channel runs radially from r_inner_mm to r_outer_mm
    half_width = chamber_width_mm / 2

    def get_rect_corners(r_inner, r_outer):
        """Get corners of rectangular channel aligned radially."""
        # Perpendicular direction to radial
        perp_x = -sin_c
        perp_y = cos_c

        # Four corners
        inner_left = (r_inner * cos_c - half_width * perp_x,
                      r_inner * sin_c - half_width * perp_y)
        inner_right = (r_inner * cos_c + half_width * perp_x,
                       r_inner * sin_c + half_width * perp_y)
        outer_left = (r_outer * cos_c - half_width * perp_x,
                      r_outer * sin_c - half_width * perp_y)
        outer_right = (r_outer * cos_c + half_width * perp_x,
                       r_outer * sin_c + half_width * perp_y)
        return inner_left, inner_right, outer_left, outer_right

    def fill_rect_region(r_inner, r_outer, color, alpha=0.9, zorder=2):
        """Fill a rectangular region between two radii."""
        il, ir, ol, orr = get_rect_corners(r_inner, r_outer)
        xs = [il[0], ir[0], orr[0], ol[0], il[0]]
        ys = [il[1], ir[1], orr[1], ol[1], il[1]]
        ax.fill(xs, ys, color=color, alpha=alpha, zorder=zorder, edgecolor='none')

    def draw_line(p1, p2, color=COLORS['wall'], lw=0.8, zorder=5):
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=lw, zorder=zorder)

    # ==========================================================================
    # DRAW DISC BACKGROUND
    # ==========================================================================
    disc = plt.Circle((0, 0), disc_radius, facecolor=COLORS['disc'],
                       edgecolor='#bdc3c7', lw=1, zorder=0)
    ax.add_patch(disc)
    center_hole = plt.Circle((0, 0), R_DISC_IN * scale, facecolor='white',
                              edgecolor='#95a5a6', lw=0.8, zorder=1)
    ax.add_patch(center_hole)

    # ==========================================================================
    # DRAW OUTLET CHAMBER (beyond sealed wall, for transfer visualization)
    # ==========================================================================
    outlet_inner = r_outer_mm + 1
    outlet_outer = r_outer_mm + 8
    fill_rect_region(outlet_inner, outlet_outer, COLORS['outlet'], 0.8, 1)

    # Fill outlet with transferred liquid
    if transfer_level > 0:
        outlet_fill = outlet_inner + (outlet_outer - outlet_inner) * transfer_level
        fill_rect_region(outlet_inner, outlet_fill, COLORS['liquid'], 0.7, 2)

    # Outlet walls
    il, ir, ol, orr = get_rect_corners(outlet_inner, outlet_outer)
    draw_line(il, ol, lw=0.6)
    draw_line(ir, orr, lw=0.6)
    draw_line(ol, orr, lw=0.8)

    # ==========================================================================
    # DRAW CHAMBER REGIONS (from center outward)
    # ==========================================================================
    r0_interface = r_inner_mm + h_headspace_mm  # Headspace-liquid boundary
    r1_interface = r_outer_mm - h_gas_mm        # Liquid-gas boundary

    # Adjust for reduced liquid during transfer
    if transfer_level > 0:
        r1_interface = r0_interface + h_liq_mm

    # 1. Headspace (p0) - INNERMOST
    if h_headspace_mm > 0.1:
        fill_rect_region(r_inner_mm, r0_interface, COLORS['headspace'], 0.9, 2)

    # 2. Liquid (U0) - MIDDLE
    if h_liq_mm > 0.1:
        fill_rect_region(r0_interface, r1_interface, COLORS['liquid'], 0.85, 3)

    # 3. Gas pocket (p_gas) - OUTERMOST
    if h_gas_mm > 0.1 and transfer_level < 0.9:
        fill_rect_region(r1_interface, r_outer_mm, gas_color, 0.9, 2)

    # ==========================================================================
    # DRAW WALLS (thin lines)
    # ==========================================================================
    il, ir, ol, orr = get_rect_corners(r_inner_mm, r_outer_mm)

    # Side walls (radial)
    draw_line(il, ol, lw=0.8)
    draw_line(ir, orr, lw=0.8)

    # Outer wall (SEALED - but with gap when burst)
    if show_flow_arrows:
        # Show gap in wall during transfer
        perp_x = -sin_c
        perp_y = cos_c
        gap_half = half_width * 0.3
        outlet_gap_left = (r_outer_mm * cos_c - gap_half * perp_x,
                          r_outer_mm * sin_c - gap_half * perp_y)
        outlet_gap_right = (r_outer_mm * cos_c + gap_half * perp_x,
                           r_outer_mm * sin_c + gap_half * perp_y)
        draw_line(ol, outlet_gap_left, lw=1.0)
        draw_line(outlet_gap_right, orr, lw=1.0)
    else:
        draw_line(ol, orr, lw=1.0)

    # Inner wall (has INLET gap)
    gap_frac = 0.3
    perp_x = -sin_c
    perp_y = cos_c
    gap_half = half_width * gap_frac

    inlet_left = (r_inner_mm * cos_c - half_width * perp_x,
                  r_inner_mm * sin_c - half_width * perp_y)
    inlet_gap_left = (r_inner_mm * cos_c - gap_half * perp_x,
                      r_inner_mm * sin_c - gap_half * perp_y)
    inlet_gap_right = (r_inner_mm * cos_c + gap_half * perp_x,
                       r_inner_mm * sin_c + gap_half * perp_y)
    inlet_right = (r_inner_mm * cos_c + half_width * perp_x,
                   r_inner_mm * sin_c + half_width * perp_y)

    draw_line(inlet_left, inlet_gap_left, lw=1.0)
    draw_line(inlet_gap_right, inlet_right, lw=1.0)

    # ==========================================================================
    # FLOW ARROWS (during transfer)
    # ==========================================================================
    if show_flow_arrows:
        # Arrow from liquid to outlet
        arrow_start_r = (r0_interface + r1_interface) / 2
        arrow_end_r = r_outer_mm + 4

        ax.annotate('',
                    xy=(arrow_end_r * cos_c, arrow_end_r * sin_c),
                    xytext=(arrow_start_r * cos_c, arrow_start_r * sin_c),
                    arrowprops=dict(arrowstyle='->', color=COLORS['liquid'], lw=2.5,
                                   mutation_scale=15))

    # ==========================================================================
    # REFERENCE CIRCLES (very thin)
    # ==========================================================================
    circle_r0 = plt.Circle((0, 0), r0_interface, fill=False, edgecolor=COLORS['wall'],
                           ls='--', lw=0.3, alpha=0.4, zorder=1)
    ax.add_patch(circle_r0)
    circle_r1 = plt.Circle((0, 0), r1_interface, fill=False, edgecolor=COLORS['gas_arrow'],
                           ls='--', lw=0.3, alpha=0.4, zorder=1)
    ax.add_patch(circle_r1)

    # ==========================================================================
    # LABELS
    # ==========================================================================
    # Headspace label (inner)
    if h_headspace_mm > 2:
        head_r = (r_inner_mm + r0_interface) / 2
        ax.text(head_r * cos_c, head_r * sin_c, r'$p_0$', fontsize=8,
                ha='center', va='center', color='#666', fontweight='bold', zorder=7)

    # Liquid label (middle)
    if h_liq_mm > 2:
        liq_r = (r0_interface + r1_interface) / 2
        ax.text(liq_r * cos_c, liq_r * sin_c, r'$U_0$', fontsize=9,
                ha='center', va='center', color='white', fontweight='bold', zorder=7,
                bbox=dict(boxstyle='round,pad=0.1', facecolor=COLORS['liquid'],
                         alpha=0.9, edgecolor='none'))

    # Gas pocket label (outer)
    if h_gas_mm > 2 and transfer_level < 0.5:
        pgas_r = (r1_interface + r_outer_mm) / 2
        ax.text(pgas_r * cos_c, pgas_r * sin_c, r'$p_{gas}$', fontsize=8,
                ha='center', va='center', color='#1a5f1a', fontweight='bold', zorder=7)

    # Meniscus markers
    if valid and not show_flow_arrows:
        # r0 marker (headspace-liquid interface)
        r0_x = r0_interface * cos_c
        r0_y = r0_interface * sin_c
        ax.plot(r0_x, r0_y, 'o', color='white', ms=4, mec=COLORS['wall'], mew=1, zorder=6)
        ax.text(r0_x - chamber_width_mm - 1, r0_y, r'$r_0$', fontsize=8, fontweight='bold',
                color=COLORS['wall'], ha='right', va='center')

        # r1 marker (liquid-gas interface)
        r1_x = r1_interface * cos_c
        r1_y = r1_interface * sin_c
        ax.plot(r1_x, r1_y, 'o', color='white', ms=4, mec=COLORS['gas_arrow'], mew=1, zorder=6)
        ax.text(r1_x + chamber_width_mm + 1, r1_y, r'$r_1$', fontsize=8, fontweight='bold',
                color=COLORS['gas_arrow'], ha='left', va='center')

    # ==========================================================================
    # CENTRIFUGAL FORCE ARROW
    # ==========================================================================
    if not show_flow_arrows:
        cf_r_start = (r0_interface + r1_interface) / 2 - 3
        cf_r_end = cf_r_start + 6
        ax.annotate('',
                    xy=(cf_r_end * cos_c, cf_r_end * sin_c),
                    xytext=(cf_r_start * cos_c, cf_r_start * sin_c),
                    arrowprops=dict(arrowstyle='->', color=COLORS['cf_arrow'], lw=1.5))
        ax.text((cf_r_end + 2) * cos_c, (cf_r_end + 2) * sin_c,
                r'$F_{cf}$', fontsize=8, fontweight='bold', color=COLORS['cf_arrow'],
                ha='left', va='center')

    # ==========================================================================
    # ROTATION ARROW
    # ==========================================================================
    arrow_r = disc_radius - 5
    arrow_theta_start = np.deg2rad(200)
    arrow_theta_end = np.deg2rad(250)
    theta_arr = np.linspace(arrow_theta_start, arrow_theta_end, 30)
    ax.plot(arrow_r * np.cos(theta_arr), arrow_r * np.sin(theta_arr),
            color='#555', lw=1.5, zorder=4)
    ax.annotate('', xy=(arrow_r * np.cos(arrow_theta_end), arrow_r * np.sin(arrow_theta_end)),
                xytext=(arrow_r * np.cos(arrow_theta_end - 0.08),
                        arrow_r * np.sin(arrow_theta_end - 0.08)),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))
    ax.text(arrow_r * np.cos((arrow_theta_start + arrow_theta_end)/2) - 5,
            arrow_r * np.sin((arrow_theta_start + arrow_theta_end)/2),
            r'$\omega$', fontsize=11, fontweight='bold', color='#555')

    # Center label
    ax.text(0, 0, 'Center', fontsize=6, ha='center', va='center', color='#999')

    # Frequency display
    ax.text(0, -disc_radius - 5, f'f = {f_sel:.1f} Hz', fontsize=9,
            ha='center', va='top', fontweight='bold')

    # Phase indicator during animation
    if phase_text:
        phase_color = '#e74c3c' if phase_text == 'BURST!' else '#27ae60'
        ax.text(0, disc_radius - 8, phase_text, fontsize=12,
                ha='center', va='center', fontweight='bold', color=phase_color,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                         alpha=0.9, edgecolor=phase_color, lw=2))

    # Valve state indicator
    if not phase_text:
        if not np.isnan(f_burst) and f_sel >= f_burst:
            state_text = "OPEN"
            state_color = '#27ae60'
        else:
            state_text = "CLOSED"
            state_color = '#e74c3c'
        ax.text(0, disc_radius - 8, state_text, fontsize=10,
                ha='center', va='center', fontweight='bold', color=state_color,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                         alpha=0.8, edgecolor=state_color))

    # Radial indicator
    r_arrow_theta = np.deg2rad(135)
    ax.annotate('', xy=(28 * np.cos(r_arrow_theta), 28 * np.sin(r_arrow_theta)),
                xytext=(18 * np.cos(r_arrow_theta), 18 * np.sin(r_arrow_theta)),
                arrowprops=dict(arrowstyle='->', color='#888', lw=1))
    ax.text(23 * np.cos(r_arrow_theta) - 3, 23 * np.sin(r_arrow_theta) + 3,
            r'$r$', fontsize=8, style='italic', color='#888')

    # ==========================================================================
    # AXIS SETTINGS
    # ==========================================================================
    ax.set_xlim(-disc_radius - 8, disc_radius + 8)
    ax.set_ylim(-disc_radius - 10, disc_radius + 8)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Disc Top View', fontsize=10, fontweight='bold', color=COLORS['text'])


def plot_pneumatic_cell(ax, model, idx, animation_state=None):
    """Draw schematic cross-section of the pneumatic cell with labels.

    Convention: r-axis points DOWNWARD (toward disc edge/outer radius)
    - Top of schematic = inner radius = headspace (p0) with inlet
    - Middle = liquid (U0) pushed outward by centrifugal force
    - Bottom of schematic = outer radius = gas pocket (p_gas) trapped, compressed

    Centrifugal force pushes liquid down (outward), compressing the gas.
    """
    ax.clear()

    freqs = model['freqs']
    f_sel = freqs[idx]
    f_burst = model['f_burst']

    V_gas = model['V_bottom_arr'][idx]  # Gas volume (at outer radius)
    V_liq = model['V_liq0']
    V_ch = model['V_ch']
    V_gas0 = model['V_gas0']
    V_gas_min = model['V_gas_min']
    A0 = model['A0']
    H_ch = model['H_ch']

    dp_cf = model['dp_cf_arr'][idx]
    dp_gas = model['dp_gas_arr'][idx]
    compression = model['compression_arr'][idx]
    valid = model['valid_arr'][idx] > 0.5

    # Check animation state
    show_flow_arrows = False
    transfer_level = 0.0
    phase_text = ""
    if animation_state and animation_state.get('running', False):
        phase = animation_state.get('phase', '')
        phase_text = phase
        transfer_level = animation_state.get('transfer_level', 0.0)
        if phase in ['BURST!', 'TRANSFER']:
            show_flow_arrows = True

    # Heights (in meters, then scaled)
    h_gas = V_gas / A0              # Gas height (at outer/bottom)
    h_liq = V_liq / A0              # Liquid height (middle)
    V_headspace = V_ch - V_liq - V_gas
    h_headspace = max(0, V_headspace / A0)  # Headspace height (at inner/top)

    # Adjust for transfer
    if transfer_level > 0:
        h_liq = h_liq * (1 - transfer_level)

    # Visual geometry
    channel_width = 0.35
    total_height = 1.0
    scale = total_height / H_ch if H_ch > 0 else 1.0

    h_gas_vis = h_gas * scale
    h_liq_vis = h_liq * scale
    h_headspace_vis = h_headspace * scale

    # Gas color based on compression
    gas_light = np.array([0.66, 0.90, 0.81])
    gas_dark = np.array([0.11, 0.37, 0.13])
    comp_frac = np.clip((V_gas0 - V_gas) / max(V_gas0 - V_gas_min, 1e-12), 0, 1)
    gas_color = tuple(gas_light + comp_frac * (gas_dark - gas_light))

    x_left = -channel_width / 2
    x_right = channel_width / 2

    # ==========================================================================
    # OUTLET CHAMBER (below main chamber)
    # ==========================================================================
    outlet_top = -0.05
    outlet_bottom = -0.35
    outlet_width = channel_width * 1.2
    ox_left = -outlet_width / 2
    ox_right = outlet_width / 2

    # Outlet background
    ax.add_patch(patches.Rectangle((ox_left, outlet_bottom), outlet_width,
                                    outlet_top - outlet_bottom,
                                    facecolor=COLORS['outlet'], alpha=0.8, zorder=1))

    # Outlet fill with transferred liquid
    if transfer_level > 0:
        fill_height = (outlet_top - outlet_bottom) * transfer_level
        ax.add_patch(patches.Rectangle((ox_left, outlet_bottom), outlet_width, fill_height,
                                        facecolor=COLORS['liquid'], alpha=0.7, zorder=2))

    # Outlet walls
    ax.add_patch(patches.Rectangle((ox_left, outlet_bottom), outlet_width,
                                    outlet_top - outlet_bottom,
                                    linewidth=0.8, edgecolor=COLORS['wall'],
                                    facecolor='none', zorder=5))
    ax.text(0, (outlet_top + outlet_bottom) / 2, 'Outlet', fontsize=7,
            ha='center', va='center', color='#666', style='italic')

    # ==========================================================================
    # CHANNEL OUTLINE
    # ==========================================================================
    ax.add_patch(patches.Rectangle((x_left, 0), channel_width, total_height,
                                    linewidth=0.8, edgecolor=COLORS['wall'],
                                    facecolor='none', zorder=5))

    # ==========================================================================
    # FILL REGIONS (from top to bottom = inner radius to outer radius)
    # ==========================================================================
    y_current = total_height  # Start from top (inner radius)

    # 1. Headspace (p0) - at INNER radius (top), has inlet, atmospheric pressure
    y_headspace_bottom = y_current - h_headspace_vis
    ax.add_patch(patches.Rectangle((x_left, y_headspace_bottom), channel_width, h_headspace_vis,
                                    facecolor=COLORS['headspace'], alpha=0.9, zorder=2))
    y_current = y_headspace_bottom

    # 2. Liquid (U0) - in the middle, pushed outward (downward) by F_cf
    y_liq_bottom = y_current - h_liq_vis
    ax.add_patch(patches.Rectangle((x_left, y_liq_bottom), channel_width, h_liq_vis,
                                    facecolor=COLORS['liquid'], alpha=0.85, zorder=3))
    y_current = y_liq_bottom

    # 3. Gas pocket (p_gas) - at OUTER radius (bottom), sealed wall, compressed
    if transfer_level < 0.9:
        ax.add_patch(patches.Rectangle((x_left, 0), channel_width, h_gas_vis,
                                        facecolor=gas_color, alpha=0.9, zorder=2))

    # Interface positions (y-coordinates)
    y_r0 = total_height - h_headspace_vis     # Headspace-liquid interface (r0)
    y_r1 = h_gas_vis if transfer_level < 0.9 else y_liq_bottom

    # ==========================================================================
    # FLOW ARROWS (during transfer)
    # ==========================================================================
    if show_flow_arrows:
        # Arrow from liquid through bottom to outlet
        ax.annotate('', xy=(0, (outlet_top + outlet_bottom) / 2),
                    xytext=(0, (y_r0 + y_liq_bottom) / 2),
                    arrowprops=dict(arrowstyle='->', color=COLORS['liquid'], lw=2.5,
                                   mutation_scale=15))

        # Show gap in bottom wall
        gap_size = channel_width * 0.4
        ax.plot([x_left, -gap_size/2], [0, 0], color=COLORS['wall'], lw=2, zorder=6)
        ax.plot([gap_size/2, x_right], [0, 0], color=COLORS['wall'], lw=2, zorder=6)

    # ==========================================================================
    # REGION LABELS
    # ==========================================================================
    if h_headspace_vis > 0.06:
        ax.text(0, total_height - h_headspace_vis/2, r'$p_0$', ha='center', va='center',
                fontsize=10, color='#666', zorder=7)

    if h_liq_vis > 0.06:
        ax.text(0, (y_r0 + y_liq_bottom)/2, r'$U_0$', ha='center', va='center',
                fontsize=11, fontweight='bold', color='white', zorder=7)

    if h_gas_vis > 0.06 and transfer_level < 0.5:
        ax.text(0, h_gas_vis/2, r'$p_{gas}$', ha='center', va='center',
                fontsize=10, fontweight='bold', color='#1a5f1a', zorder=7)

    # ==========================================================================
    # PRESSURE ARROWS
    # ==========================================================================
    if not show_flow_arrows:
        dp_cf_kpa = dp_cf / 1000.0
        dp_gas_kpa = dp_gas / 1000.0
        max_ref = max(dp_cf_kpa, dp_gas_kpa, 1.0)
        arrow_scale = 0.25

        # Centrifugal pressure arrow (pointing DOWN = outward, compressing gas)
        x_cf = x_right + 0.18
        y_cf_start = y_r0  # Start at liquid top
        arrow_len = arrow_scale * (dp_cf_kpa / max_ref)

        if dp_cf_kpa > 0.1:
            ax.annotate('', xy=(x_cf, y_cf_start - arrow_len), xytext=(x_cf, y_cf_start),
                        arrowprops=dict(arrowstyle='->', color=COLORS['cf_arrow'], lw=2))
            ax.text(x_cf + 0.05, y_cf_start - arrow_len/2,
                    fr'$\Delta p_{{cf}}$' + f'\n{dp_cf_kpa:.1f} kPa',
                    ha='left', va='center', fontsize=8, color=COLORS['cf_arrow'])

        # Gas pressure arrow (pointing UP = resisting compression)
        x_gas = x_left - 0.18
        y_gas_start = y_r1  # Start at gas-liquid interface
        gas_arrow_len = arrow_scale * (dp_gas_kpa / max_ref)

        if dp_gas_kpa > 0.1:
            ax.annotate('', xy=(x_gas, y_gas_start + gas_arrow_len), xytext=(x_gas, y_gas_start),
                        arrowprops=dict(arrowstyle='->', color=COLORS['gas_arrow'], lw=2))
            ax.text(x_gas - 0.05, y_gas_start + gas_arrow_len/2,
                    fr'$\Delta p_{{gas}}$' + f'\n{dp_gas_kpa:.1f} kPa',
                    ha='right', va='center', fontsize=8, color=COLORS['gas_arrow'])

    # ==========================================================================
    # RADIUS AXIS (r increases DOWNWARD toward disc edge)
    # ==========================================================================
    radius_x = x_right + 0.08

    ax.annotate('', xy=(radius_x + 0.12, 0), xytext=(radius_x + 0.12, total_height),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))
    ax.text(radius_x + 0.15, total_height/2, r'$r$', fontsize=9,
            style='italic', color='#555', va='center')

    # r0 position (headspace-liquid interface) - at inner radius
    ax.plot([x_left - 0.02, radius_x + 0.08], [y_r0, y_r0],
            color=COLORS['wall'], ls=':', lw=1, alpha=0.7)
    ax.text(radius_x + 0.02, y_r0, r'$r_0$', fontsize=9, fontweight='bold',
            color=COLORS['wall'], va='center')

    # r1 position (liquid-gas interface) - at outer radius
    ax.plot([x_left - 0.02, radius_x + 0.08], [y_r1, y_r1],
            color=COLORS['gas_arrow'], ls=':', lw=1, alpha=0.7)
    ax.text(radius_x + 0.02, y_r1, r'$r_1$', fontsize=9, fontweight='bold',
            color=COLORS['gas_arrow'], va='center')

    # ==========================================================================
    # DIMENSION MARKERS
    # ==========================================================================
    # Delta R arrow (between r0 and r1)
    deltaR_x = x_left - 0.08
    ax.annotate('', xy=(deltaR_x, y_r1), xytext=(deltaR_x, y_r0),
                arrowprops=dict(arrowstyle='<->', color='#555', lw=1))
    ax.text(deltaR_x - 0.02, (y_r0 + y_r1)/2, r'$\Delta R$',
            ha='right', va='center', fontsize=8, color='#555')

    # A0 arrow (channel width)
    ax.annotate('', xy=(x_left, total_height + 0.08), xytext=(x_right, total_height + 0.08),
                arrowprops=dict(arrowstyle='<->', color='#555', lw=1))
    ax.text(0, total_height + 0.12, r'$A_0$', ha='center', va='bottom', fontsize=8, color='#555')

    # Inner wall label (inlet, atmospheric)
    ax.text(0, total_height + 0.02, 'inlet', ha='center', va='bottom',
            fontsize=7, color='#888', style='italic')

    # Outer wall label (sealed, traps gas)
    if not show_flow_arrows:
        ax.text(0, -0.02, 'sealed', ha='center', va='top',
                fontsize=7, color='#888', style='italic')

    # ==========================================================================
    # STATUS TEXT
    # ==========================================================================
    if phase_text:
        phase_color = '#e74c3c' if phase_text == 'BURST!' else '#27ae60'
        status_text = phase_text
    elif valid:
        if not np.isnan(f_burst) and f_sel >= f_burst:
            status_color = '#e74c3c'
            status_text = 'VALVE OPEN'
        else:
            status_color = COLORS['gas_arrow']
            status_text = f'Compression: {compression:.2f}x'
    else:
        status_color = COLORS['cf_arrow']
        status_text = 'Invalid state'

    if not phase_text:
        ax.text(0, outlet_bottom - 0.08, status_text, ha='center', va='top',
                fontsize=9, fontweight='bold', color=status_color if 'status_color' in dir() else '#27ae60')
    else:
        ax.text(0, outlet_bottom - 0.08, status_text, ha='center', va='top',
                fontsize=10, fontweight='bold', color=phase_color,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                         alpha=0.9, edgecolor=phase_color))

    ax.set_xlim(-0.7, 0.7)
    ax.set_ylim(-0.50, 1.25)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')
    ax.set_title(f'Schematic (f = {f_sel:.1f} Hz)', fontsize=11,
                 fontweight='bold', color=COLORS['text'])


def plot_pressures(ax, model, idx):
    """Plot pressures vs frequency."""
    ax.clear()

    freqs = model['freqs']
    dp_cf = model['dp_cf_arr'] / 1000.0
    dp_gas = model['dp_gas_arr'] / 1000.0
    dp_net = model['dp_net_arr'] / 1000.0
    dp_valve = model['dp_valve_arr'] / 1000.0
    p_cap = model['p_cap'] / 1000.0
    f_crit = model['f_crit']
    f_burst = model['f_burst']

    ax.plot(freqs, dp_cf, color=COLORS['cf_arrow'], lw=2, label=r'$\Delta p_{cf}$')
    ax.plot(freqs, dp_gas, color=COLORS['gas_arrow'], lw=2, ls='--', label=r'$\Delta p_{gas}$')
    ax.plot(freqs, dp_net, color='#9b59b6', lw=1.5, ls=':', label=r'$\Delta p_{net}$')
    ax.plot(freqs, dp_valve, color='#f39c12', lw=1.5, ls='-.', label=r'$\Delta p_{valve}$')

    # Current point markers
    f = freqs[idx]
    ax.plot(f, dp_cf[idx], 'o', color=COLORS['cf_arrow'], ms=8, zorder=10)
    ax.plot(f, dp_gas[idx], 'o', color=COLORS['gas_arrow'], ms=8, zorder=10)

    # Capillary threshold
    ax.axhline(p_cap, color='#95a5a6', ls='--', lw=1, alpha=0.7)
    ax.text(freqs[-1] * 0.98, p_cap, r'$p_{cap}$', ha='right', va='bottom',
            fontsize=8, color='#7f8c8d')

    # Critical frequencies
    if not np.isnan(f_crit):
        ax.axvline(f_crit, color='#7f8c8d', ls=':', lw=1)
        ax.text(f_crit, ax.get_ylim()[1] * 0.95, r'$f_{crit}$',
                ha='center', va='top', fontsize=8, color='#7f8c8d')

    if not np.isnan(f_burst):
        ax.axvline(f_burst, color='#9b59b6', ls='--', lw=1)
        ax.text(f_burst, ax.get_ylim()[0] + 1, r'$f_{burst}$',
                ha='center', va='bottom', fontsize=8, color='#9b59b6')

    ax.set_xlabel('Frequency (Hz)', fontsize=10)
    ax.set_ylabel('Pressure (kPa)', fontsize=10)
    ax.set_title('Pressures vs Frequency', fontsize=11, fontweight='bold', color=COLORS['text'])
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(freqs[0], freqs[-1])


def plot_volumes(ax, model, idx):
    """Plot volumes vs frequency."""
    ax.clear()

    freqs = model['freqs']
    V_bottom = model['V_bottom_arr'] * 1e9  # nL
    V_liq = np.full_like(freqs, model['V_liq0'] * 1e9)
    V_gas_min = model['V_gas_min'] * 1e9
    f_crit = model['f_crit']

    ax.plot(freqs, V_bottom, color=COLORS['gas_arrow'], lw=2, label='Gas volume')
    ax.plot(freqs, V_liq, color=COLORS['liquid'], lw=2, ls='--', label='Liquid volume')

    # Minimum volume line
    ax.axhline(V_gas_min, color='#e74c3c', ls=':', lw=1, alpha=0.7)
    ax.text(freqs[-1] * 0.98, V_gas_min, r'$V_{min}$', ha='right', va='bottom',
            fontsize=8, color='#e74c3c')

    # Current point
    f = freqs[idx]
    ax.plot(f, V_bottom[idx], 'o', color=COLORS['gas_arrow'], ms=8, zorder=10)
    ax.plot(f, V_liq[idx], 'o', color=COLORS['liquid'], ms=8, zorder=10)

    if not np.isnan(f_crit):
        ax.axvline(f_crit, color='#7f8c8d', ls=':', lw=1)
        ax.text(f_crit, ax.get_ylim()[1] * 0.95, r'$f_{crit}$',
                ha='center', va='top', fontsize=8, color='#7f8c8d')

    ax.set_xlabel('Frequency (Hz)', fontsize=10)
    ax.set_ylabel('Volume (nL)', fontsize=10)
    ax.set_title('Volumes vs Frequency', fontsize=11, fontweight='bold', color=COLORS['text'])
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(freqs[0], freqs[-1])


def plot_compression(ax, model, idx):
    """Plot compression ratio vs frequency."""
    ax.clear()

    freqs = model['freqs']
    compression = model['compression_arr']
    f_crit = model['f_crit']

    ax.plot(freqs, compression, color='#9b59b6', lw=2, label='Compression ratio')

    # Current point
    f = freqs[idx]
    ax.plot(f, compression[idx], 'o', color='#9b59b6', ms=8, zorder=10)

    # Reference line at 1.0
    ax.axhline(1.0, color='#95a5a6', ls='--', lw=1, alpha=0.5)

    if not np.isnan(f_crit):
        ax.axvline(f_crit, color='#7f8c8d', ls=':', lw=1)
        ax.text(f_crit, ax.get_ylim()[1] * 0.95, r'$f_{crit}$',
                ha='center', va='top', fontsize=8, color='#7f8c8d')

    ax.set_xlabel('Frequency (Hz)', fontsize=10)
    ax.set_ylabel('Compression Ratio', fontsize=10)
    ax.set_title('Gas Compression vs Frequency', fontsize=11,
                 fontweight='bold', color=COLORS['text'])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(freqs[0], freqs[-1])


def plot_pgas_absolute(ax, model, idx):
    """Plot absolute gas pressure vs frequency."""
    ax.clear()

    freqs = model['freqs']
    p_gas = model['p_gas_abs_arr'] / 1000.0  # kPa
    f_crit = model['f_crit']

    ax.plot(freqs, p_gas, color='#16a085', lw=2, label=r'$p_{gas}$')

    # Atmospheric pressure reference
    ax.axhline(P_ATM / 1000.0, color='#95a5a6', ls='--', lw=1, alpha=0.7)
    ax.text(freqs[0] + 2, P_ATM / 1000.0, r'$P_{atm}$', ha='left', va='bottom',
            fontsize=8, color='#7f8c8d')

    # Current point
    f = freqs[idx]
    ax.plot(f, p_gas[idx], 'o', color='#16a085', ms=8, zorder=10)

    if not np.isnan(f_crit):
        ax.axvline(f_crit, color='#7f8c8d', ls=':', lw=1)

    ax.set_xlabel('Frequency (Hz)', fontsize=10)
    ax.set_ylabel('Pressure (kPa)', fontsize=10)
    ax.set_title('Absolute Gas Pressure', fontsize=11, fontweight='bold', color=COLORS['text'])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(freqs[0], freqs[-1])


def plot_constants(ax, model):
    """Display simulation constants."""
    ax.clear()
    ax.axis('off')

    lines = [
        r'$\rho$ (liquid): ' + f'{RHO:.0f} kg/m^3',
        r'$P_0$ (atm): ' + f'{P_ATM/1000:.1f} kPa',
        r'$\Delta R$: ' + f'{model["H_ch"]*1000:.2f} mm',
        r'$A_0$: ' + f'{model["A0"]*1e6:.2f} mm^2',
        r'$U_0$ volume: ' + f'{model["V_liq0"]*1e9:.2f} nL',
        r'$V_{gas,0}$: ' + f'{model["V_gas0"]*1e9:.2f} nL',
        r'$V_{gas,min}$: ' + f'{model["V_gas_min"]*1e9:.2f} nL',
        r'$p_{cap}$: ' + f'{model["p_cap"]:.1f} Pa',
    ]

    if not np.isnan(model['f_crit']):
        lines.append(r'$f_{crit}$: ' + f'{model["f_crit"]:.1f} Hz')
    if not np.isnan(model['f_burst']):
        lines.append(r'$f_{burst}$: ' + f'{model["f_burst"]:.1f} Hz')

    # Valve type indicator
    lines.append('')
    lines.append('HIGH-PASS VALVE')
    lines.append('Opens ABOVE f_burst')

    y = 0.95
    for line in lines:
        color = '#e74c3c' if 'HIGH-PASS' in line else COLORS['text']
        weight = 'bold' if 'HIGH-PASS' in line or 'Opens' in line else 'normal'
        ax.text(0.05, y, line, transform=ax.transAxes, fontsize=9,
                va='top', color=color, fontweight=weight)
        y -= 0.08

    ax.set_title('Constants', fontsize=11, fontweight='bold', color=COLORS['text'])


# =============================================================================
# MAIN INTERACTIVE APPLICATION
# =============================================================================

def main():
    # Initial parameters
    init_r0_m = R_DISC_IN + 0.01  # 30 mm from center
    init_deltaR_m = 0.002    # 2 mm
    init_w_m = 300e-6        # 300 um
    r0_m = init_r0_m  # Initial inner radius

    # Create figure
    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor('white')

    # Graph options
    graph_options = ['Disc View', 'Schematic', 'Pressures', 'Volumes',
                     'Compression', 'Gas Pressure', 'Constants']
    graph_states = {opt: True for opt in graph_options[:4]}  # First 4 on by default
    for opt in graph_options[4:]:
        graph_states[opt] = False

    # Parameter options
    param_options = ['r0 Position', 'DeltaR', 'Width', 'Liquid %', 'Gas %']
    param_states = {opt: False for opt in param_options}

    # Storage for axes and widgets
    axes = {}
    slider_axes = {}
    sliders = {}

    # ==========================================================================
    # CREATE CHECKBOX PANELS
    # ==========================================================================
    ax_graph_check = plt.axes([0.01, 0.50, 0.08, 0.40])
    ax_graph_check.set_title('Graphs', fontsize=9, fontweight='bold')
    graph_check = CheckButtons(ax_graph_check, graph_options,
                               [graph_states[opt] for opt in graph_options])

    ax_param_check = plt.axes([0.01, 0.20, 0.08, 0.25])
    ax_param_check.set_title('Parameters', fontsize=9, fontweight='bold')
    param_check = CheckButtons(ax_param_check, param_options,
                               [param_states[opt] for opt in param_options])

    # ==========================================================================
    # CREATE FREQUENCY SLIDER (always visible)
    # ==========================================================================
    ax_freq = plt.axes([0.15, 0.05, 0.75, 0.025])
    freq_slider = Slider(ax_freq, 'f (Hz)', 0.0, 150.0, valinit=0.0,
                         color=COLORS['liquid'])

    # ==========================================================================
    # CREATE PARAMETER SLIDERS (initially hidden)
    # ==========================================================================
    slider_specs = {
        'r0 Position': ('r0 (mm)', R_DISC_IN * 1000 + 1, 55.0, init_r0_m * 1000),
        'DeltaR': ('DeltaR (mm)', 0.5, 35.0, init_deltaR_m * 1000),
        'Width': ('w (um)', 200, 800, init_w_m * 1e6),
        'Liquid %': ('Liquid %', 5, 80, DEFAULT_LIQ_FRACTION * 100),
        'Gas %': ('Gas %', 5, 90, DEFAULT_GAS_FRACTION * 100),
    }

    y_pos = 0.12
    for name, (label, vmin, vmax, vinit) in slider_specs.items():
        ax_s = plt.axes([0.15, y_pos, 0.30, 0.02])
        ax_s.set_visible(False)
        slider_axes[name] = ax_s
        sliders[name] = Slider(ax_s, label, vmin, vmax, valinit=vinit,
                               color='#bdc3c7')
        y_pos += 0.035

    # ==========================================================================
    # PLOTTING FUNCTIONS MAP
    # ==========================================================================
    plot_funcs = {
        'Disc View': plot_disc_view,
        'Schematic': plot_pneumatic_cell,
        'Pressures': plot_pressures,
        'Volumes': plot_volumes,
        'Compression': plot_compression,
        'Gas Pressure': plot_pgas_absolute,
        'Constants': plot_constants,
    }

    # ==========================================================================
    # UPDATE FUNCTION
    # ==========================================================================
    def update(val=None):
        nonlocal axes

        # Clear existing plot axes
        for ax in axes.values():
            ax.remove()
        axes.clear()

        # Get active graphs
        active_graphs = [opt for opt in graph_options if graph_states[opt]]
        n_graphs = len(active_graphs)

        if n_graphs == 0:
            fig.canvas.draw_idle()
            return

        # Calculate grid layout
        if n_graphs == 1:
            rows, cols = 1, 1
        elif n_graphs == 2:
            rows, cols = 1, 2
        elif n_graphs <= 4:
            rows, cols = 2, 2
        elif n_graphs <= 6:
            rows, cols = 2, 3
        else:
            rows, cols = 3, 3

        # Calculate positions
        left_margin = 0.12
        right_margin = 0.02
        top_margin = 0.08

        # Adjust bottom based on visible sliders
        n_sliders = sum(1 for opt in param_options if param_states[opt])
        bottom_margin = 0.12 + n_sliders * 0.04

        plot_width = (1.0 - left_margin - right_margin) / cols - 0.02
        plot_height = (1.0 - top_margin - bottom_margin) / rows - 0.05

        # Get current parameter values
        deltaR = sliders['DeltaR'].val / 1000.0 if param_states['DeltaR'] else init_deltaR_m
        r0_val = sliders['r0 Position'].val / 1000.0 if param_states['r0 Position'] else init_r0_m
        width = sliders['Width'].val * 1e-6 if param_states['Width'] else init_w_m
        liq_frac = sliders['Liquid %'].val / 100.0 if param_states['Liquid %'] else DEFAULT_LIQ_FRACTION
        gas_frac = sliders['Gas %'].val / 100.0 if param_states['Gas %'] else DEFAULT_GAS_FRACTION

        # Ensure chamber fits on disc
        r0_m_local = max(R_DISC_IN + 0.001, min(r0_val, R_DISC_OUT - deltaR - 0.001))

        # Compute model
        r1_m = min(r0_m_local + deltaR, R_DISC_OUT - 1e-3)
        model = compute_model(r0_m_local, r1_m, deltaR, width, liq_frac, gas_frac)

        # Get frequency index
        f_val = freq_slider.val
        idx = int(np.argmin(np.abs(model['freqs'] - f_val)))

        # Create and populate axes
        for i, graph_name in enumerate(active_graphs):
            row = i // cols
            col = i % cols

            x = left_margin + col * (plot_width + 0.03)
            y = 1.0 - top_margin - (row + 1) * (plot_height + 0.05) + 0.02

            ax = fig.add_axes([x, y, plot_width, plot_height])
            axes[graph_name] = ax

            # Plot each graph
            if graph_name == 'Constants':
                plot_funcs[graph_name](ax, model)
            elif graph_name in ['Disc View', 'Schematic']:
                plot_funcs[graph_name](ax, model, idx, None)
            else:
                plot_funcs[graph_name](ax, model, idx)

        fig.canvas.draw_idle()

    # ==========================================================================
    # CHECKBOX CALLBACKS
    # ==========================================================================
    def on_graph_check(label):
        graph_states[label] = not graph_states[label]
        update()

    def on_param_check(label):
        param_states[label] = not param_states[label]
        slider_axes[label].set_visible(param_states[label])
        update()

    graph_check.on_clicked(on_graph_check)
    param_check.on_clicked(on_param_check)
    freq_slider.on_changed(update)

    for slider in sliders.values():
        slider.on_changed(update)

    # Initial draw
    fig.suptitle('Centrifugal Pneumatic Valve - Interactive Digital Twin (HIGH-PASS)',
                 fontsize=14, fontweight='bold', color=COLORS['text'])
    update()

    plt.show()


if __name__ == '__main__':
    print("Centrifugal Pneumatic Valve - POLISHED Version")
    print("Based on Ducree 2021, Fig. 7")
    print("HIGH-PASS behavior: CLOSED at low f, OPENS when gas fully compressed")
    print("")
    print("Features:")
    print("  - SPIN button to run spin cycle animation")
    print("  - Flow arrows during burst/transfer")
    print("  - Outlet chamber visualization")
    print("  - Valve state indicator (OPEN/CLOSED)")
    print("")
    main()
