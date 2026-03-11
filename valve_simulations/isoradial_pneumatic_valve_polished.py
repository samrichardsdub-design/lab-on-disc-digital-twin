"""
Lab-on-a-Disc (LoaD) Isoradial Pneumatic Cell Digital Twin
Interactive Version with Graph Selector

Features:
- Checkbox panel to select which graphs to display
- Dynamic resizing: fewer graphs = larger display
- Frequency slider for animation
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons
from matplotlib.gridspec import GridSpec
import matplotlib.patches as patches
import matplotlib.colors as mcolors


# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================
RHO = 1000.0              # kg/mÂ³
P_ATM = 101325.0          # Pa
SIGMA = 0.072             # N/m
THETA_DEG = 40.0          # deg
CHANNEL_DEPTH = 150e-6    # m

MAX_ITERATIONS = 100
CONVERGENCE_TOL = 1e-12
MIN_GAS_FRACTION = 0.5


# =============================================================================
# PHYSICS (same as before)
# =============================================================================

def centrifugal_pressure(r_outer, r_inner, rho, omega):
    if r_outer <= r_inner:
        return 0.0
    return 0.5 * rho * omega**2 * (r_outer**2 - r_inner**2)


def capillary_pressure(width, depth=CHANNEL_DEPTH, sigma=SIGMA, theta_deg=THETA_DEG):
    if width <= 0 or depth <= 0:
        return 0.0
    theta = np.deg2rad(theta_deg)
    cos_th = np.cos(theta)
    return abs(2.0 * sigma * cos_th * (1.0/depth + 1.0/width))


def solve_equilibrium(r_inlet_top, R, r_gas_outer, A0, A1, U_iso, U_total, V_gas0, 
                      V_gas_min, omega, rho=RHO):
    V_gas = V_gas0
    
    for iteration in range(MAX_ITERATIONS):
        h_gas = V_gas / A1
        r1 = r_gas_outer + h_gas
        
        if r1 > R:
            r1 = R
            h_gas = R - r_gas_outer
            V_gas = A1 * h_gas
        
        U_z = A1 * (R - r1)
        U_0 = U_total - U_iso - U_z
        if U_0 < 0:
            U_0 = 0
        
        h_left = U_0 / A0
        r0 = R - h_left
        
        if r0 < r_inlet_top:
            r0 = r_inlet_top
            h_left = R - r0
            U_0 = A0 * h_left
        
        if r0 >= r1:
            break
        
        dp_cf = 0.5 * rho * omega**2 * (r1**2 - r0**2)
        p_gas_eq = P_ATM + dp_cf
        
        if p_gas_eq > 0:
            V_gas_new = P_ATM * V_gas0 / p_gas_eq
        else:
            V_gas_new = V_gas0
        
        V_gas_new = max(V_gas_new, V_gas_min)
        V_gas_new = min(V_gas_new, V_gas0)
        
        if abs(V_gas_new - V_gas) < CONVERGENCE_TOL * V_gas0:
            V_gas = V_gas_new
            break
        
        V_gas = 0.7 * V_gas_new + 0.3 * V_gas
    
    h_gas = V_gas / A1
    r1 = r_gas_outer + h_gas
    if r1 > R:
        r1 = R
    
    U_z = A1 * (R - r1)
    U_0 = U_total - U_iso - U_z
    if U_0 < 0:
        U_0 = 0
    
    h_left = U_0 / A0
    r0 = R - h_left
    if r0 < r_inlet_top:
        r0 = r_inlet_top
    
    dp_cf = 0.5 * rho * omega**2 * (r1**2 - r0**2)
    p_gas = P_ATM * V_gas0 / V_gas
    dp_gas = p_gas - P_ATM
    dp_net = dp_cf - dp_gas
    
    valid = (r0 < r1)
    
    return {
        'r0': r0, 'r1': r1, 'V_gas': V_gas, 'p_gas': p_gas,
        'dp_gas': dp_gas, 'dp_cf': dp_cf, 'dp_net': dp_net,
        'U_0': U_0, 'U_z': U_z, 'compression_ratio': V_gas0 / V_gas, 'valid': valid,
    }


def compute_model(r_inlet_top, R, r_gas_outer, width_inlet, width_comp,
                  L_iso, h_iso, U_total, V_gas0_frac=0.5, depth=CHANNEL_DEPTH,
                  f_min=0.0, f_max=80.0, n_points=200):
    
    A0 = width_inlet * depth
    A1 = width_comp * depth
    U_iso = L_iso * h_iso * depth
    
    V_gas_max = A1 * (R - r_gas_outer)
    V_gas0 = V_gas0_frac * V_gas_max
    
    A_ratio = A1 / A0
    U_0_limit = (U_total - U_iso) / (1 + A_ratio)
    r0_limit = R - U_0_limit / A0
    V_gas_limit = A1 * (r0_limit - r_gas_outer)
    
    V_gas_min_frac = MIN_GAS_FRACTION * V_gas0
    V_gas_min_phys = V_gas_limit * 1.05
    V_gas_min = max(V_gas_min_frac, V_gas_min_phys)
    
    p_cap = capillary_pressure(width_comp, depth, SIGMA, THETA_DEG)
    
    freqs = np.linspace(f_min, f_max, n_points)
    keys = ['r0', 'r1', 'V_gas', 'p_gas', 'dp_gas', 'dp_cf', 'dp_net', 
            'dp_valve', 'compression', 'U_0', 'U_z', 'valid']
    results = {k: np.zeros(n_points) for k in keys}
    
    for i, f in enumerate(freqs):
        omega = 2 * np.pi * f
        eq = solve_equilibrium(
            r_inlet_top, R, r_gas_outer, A0, A1, U_iso, U_total, 
            V_gas0, V_gas_min, omega
        )
        
        results['r0'][i] = eq['r0']
        results['r1'][i] = eq['r1']
        results['V_gas'][i] = eq['V_gas']
        results['p_gas'][i] = eq['p_gas']
        results['dp_gas'][i] = eq['dp_gas']
        results['dp_cf'][i] = eq['dp_cf']
        results['dp_net'][i] = eq['dp_net']
        results['compression'][i] = eq['compression_ratio']
        results['U_0'][i] = eq['U_0']
        results['U_z'][i] = eq['U_z']
        results['valid'][i] = 1.0 if eq['valid'] else 0.0
        
        dp_valve = eq['dp_cf'] - eq['dp_gas'] - p_cap
        results['dp_valve'][i] = max(0.0, dp_valve)
    
    relative_diff = (results['V_gas'] - V_gas_min) / V_gas_min
    at_min = relative_diff <= 0.02
    crit_idx = np.where(at_min)[0]
    f_crit = freqs[crit_idx[0]] if len(crit_idx) > 0 else np.nan
    
    burst_idx = np.where(results['dp_valve'] > 0.0)[0]
    f_burst = freqs[burst_idx[0]] if len(burst_idx) > 0 else np.nan
    
    initial_valid = results['valid'][0] > 0.5
    
    return {
        'freqs': freqs,
        **{f'{k}_arr': v for k, v in results.items()},
        'r_inlet_top': r_inlet_top,
        'R': R,
        'r_gas_outer': r_gas_outer,
        'A0': A0, 'A1': A1,
        'U_iso': U_iso,
        'U_total': U_total,
        'V_gas0': V_gas0,
        'V_gas_min': V_gas_min,
        'p_cap': p_cap,
        'f_crit': f_crit,
        'f_burst': f_burst,
        'initial_valid': initial_valid,
    }


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_disc_view(ax, model, idx):
    """Draw top-down view of the disc with chambers curving into isoradial channel."""
    ax.clear()
    
    r0 = model['r0_arr'][idx]
    r1 = model['r1_arr'][idx]
    r_inlet_top = model['r_inlet_top']
    r_gas_outer = model['r_gas_outer']
    R = model['R']
    V_gas = model['V_gas_arr'][idx]
    V_gas0 = model['V_gas0']
    V_gas_min = model['V_gas_min']
    f_sel = model['freqs'][idx]
    valid = model['valid_arr'][idx] > 0.5
    
    scale = 1000  # m to mm
    disc_radius = 50
    
    r_inlet_mm = r_inlet_top * scale
    r_gas_mm = r_gas_outer * scale
    R_mm = R * scale
    r0_mm = r0 * scale
    r1_mm = r1 * scale
    
    # Colors
    disc_color = '#ecf0f1'
    wall_color = '#2c3e50'
    liquid_color = '#3498db'
    headspace_color = '#f8f9fa'
    
    gas_light = np.array([0.66, 0.90, 0.81])
    gas_dark = np.array([0.11, 0.37, 0.13])
    comp_frac = np.clip((V_gas0 - V_gas) / max(V_gas0 - V_gas_min, 1e-12), 0, 1)
    gas_color = tuple(gas_light + comp_frac * (gas_dark - gas_light))
    
    # ==========================================================================
    # GEOMETRY PARAMETERS
    # ==========================================================================
    theta_center = np.deg2rad(60)
    inlet_width_mm = 4.0
    comp_width_mm = 3.0
    channel_height_mm = 0.4  # Thin channel for negligible volume
    chamber_gap_mm = 12.0    # Gap between chambers for channel
    
    # Chamber center angles
    theta_inlet = theta_center - np.arctan(chamber_gap_mm / 2 / R_mm)
    theta_comp = theta_center + np.arctan(chamber_gap_mm / 2 / R_mm)
    
    # Angular half-widths at radius R
    half_inlet_angle = np.arctan((inlet_width_mm/2) / R_mm)
    half_comp_angle = np.arctan((comp_width_mm/2) / R_mm)
    
    # Chamber angular boundaries
    theta_inlet_left = theta_inlet - half_inlet_angle
    theta_inlet_right = theta_inlet + half_inlet_angle
    theta_comp_left = theta_comp - half_comp_angle
    theta_comp_right = theta_comp + half_comp_angle
    
    # Channel angular extent (between the two chambers)
    theta_channel_start = theta_inlet_right
    theta_channel_end = theta_comp_left
    
    channel_inner = R_mm - channel_height_mm / 2
    channel_outer = R_mm + channel_height_mm / 2
    
    # ==========================================================================
    # HELPER FUNCTIONS
    # ==========================================================================
    def get_point(r, theta):
        return (r * np.cos(theta), r * np.sin(theta))
    
    def draw_line(p1, p2, color=wall_color, lw=1.0, zorder=5):
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=lw, zorder=zorder)
    
    def get_arc_points(r, theta1, theta2, n=20):
        thetas = np.linspace(theta1, theta2, n)
        return [(r * np.cos(t), r * np.sin(t)) for t in thetas]
    
    def draw_arc(r, theta1, theta2, color=wall_color, lw=1.0, zorder=5, n=20):
        pts = get_arc_points(r, theta1, theta2, n)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, color=color, lw=lw, zorder=zorder)
    
    def fill_curved_chamber(theta_left, theta_right, r_inner, r_outer, color, alpha=1.0, zorder=2):
        """Fill a chamber with curved outer edge following an arc."""
        # Inner edge (arc at r_inner)
        inner_pts = get_arc_points(r_inner, theta_left, theta_right, 15)
        # Outer edge (arc at r_outer)
        outer_pts = get_arc_points(r_outer, theta_right, theta_left, 15)  # reversed
        
        all_pts = inner_pts + outer_pts
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        ax.fill(xs, ys, color=color, alpha=alpha, zorder=zorder, edgecolor='none')
    
    # ==========================================================================
    # DRAW DISC BACKGROUND
    # ==========================================================================
    disc = plt.Circle((0, 0), disc_radius, facecolor=disc_color, edgecolor='#bdc3c7', lw=2, zorder=0)
    ax.add_patch(disc)
    center_hole = plt.Circle((0, 0), 5, facecolor='white', edgecolor='#95a5a6', lw=1, zorder=1)
    ax.add_patch(center_hole)
    
    # ==========================================================================
    # DRAW ISORADIAL CHANNEL (thin arc between chambers - negligible volume)
    # ==========================================================================
    n_arc = 30
    theta_arc = np.linspace(theta_channel_start, theta_channel_end, n_arc)
    
    # Channel fill (thin connecting tube)
    x_out = channel_outer * np.cos(theta_arc)
    y_out = channel_outer * np.sin(theta_arc)
    x_in = channel_inner * np.cos(theta_arc[::-1])
    y_in = channel_inner * np.sin(theta_arc[::-1])
    ax.fill(np.concatenate([x_out, x_in]), np.concatenate([y_out, y_in]), 
            color=liquid_color, alpha=0.85, zorder=4, edgecolor='none')
    
    # Channel walls (thin lines for narrow channel)
    draw_arc(channel_inner, theta_channel_start, theta_channel_end, wall_color, 0.8, 5, n_arc)
    draw_arc(channel_outer, theta_channel_start, theta_channel_end, wall_color, 0.8, 5, n_arc)
    
    # ==========================================================================
    # INLET CHAMBER (extends to R_mm, thin channel connects at edge)
    # ==========================================================================
    # Headspace (p₀) - from r_inlet to r0
    if r0_mm > r_inlet_mm:
        fill_curved_chamber(theta_inlet_left, theta_inlet_right, r_inlet_mm, 
                           min(r0_mm, R_mm), headspace_color, 0.9, 2)
    
    # Liquid (U₀) - from r0 to R_mm
    if R_mm > r0_mm:
        fill_curved_chamber(theta_inlet_left, theta_inlet_right, 
                           max(r0_mm, r_inlet_mm), R_mm, liquid_color, 0.85, 3)
    
    # Walls
    # Left wall (radial line from r_inlet to R_mm)
    draw_line(get_point(r_inlet_mm, theta_inlet_left), get_point(R_mm, theta_inlet_left))
    
    # Right wall (radial line from r_inlet to R_mm, with small gap for thin channel)
    draw_line(get_point(r_inlet_mm, theta_inlet_right), get_point(channel_inner, theta_inlet_right))
    
    # Inner wall with inlet gap
    gap_frac = 0.3
    gap_half = half_inlet_angle * gap_frac
    draw_arc(r_inlet_mm, theta_inlet_left, theta_inlet - gap_half, wall_color, 1.0, 5, 10)
    draw_arc(r_inlet_mm, theta_inlet + gap_half, theta_inlet_right, wall_color, 1.0, 5, 10)
    
    # Outer arc wall (from left edge to right edge, with gap for channel)
    draw_arc(R_mm, theta_inlet_left, theta_inlet_right, wall_color, 1.0, 5)
    
    # ==========================================================================
    # COMPRESSION CHAMBER (extends to R_mm, thin channel connects at edge)
    # ==========================================================================
    # Gas pocket (p_gas) - from r_gas to r1
    if r1_mm > r_gas_mm:
        fill_curved_chamber(theta_comp_left, theta_comp_right, r_gas_mm,
                           min(r1_mm, R_mm), gas_color, 0.9, 2)
    
    # Liquid (U_z) - from r1 to R_mm
    if R_mm > r1_mm:
        fill_curved_chamber(theta_comp_left, theta_comp_right,
                           max(r1_mm, r_gas_mm), R_mm, liquid_color, 0.85, 3)
    
    # Walls
    # Right wall (radial line from r_gas to R_mm)
    draw_line(get_point(r_gas_mm, theta_comp_right), get_point(R_mm, theta_comp_right))
    
    # Left wall (radial line from r_gas to channel_inner, with gap for thin channel)
    draw_line(get_point(r_gas_mm, theta_comp_left), get_point(channel_inner, theta_comp_left))
    
    # Inner wall (sealed - complete arc)
    draw_arc(r_gas_mm, theta_comp_left, theta_comp_right, wall_color, 1.0, 5, 10)
    
    # Outer arc wall (from left edge to right edge, with gap for channel)
    draw_arc(R_mm, theta_comp_left, theta_comp_right, wall_color, 1.0, 5)
    
    # ==========================================================================
    # REFERENCE CIRCLE (R only, subtle)
    # ==========================================================================
    circle_R = plt.Circle((0, 0), R_mm, fill=False, edgecolor='#e74c3c', ls='--', lw=0.5, alpha=0.3, zorder=1)
    ax.add_patch(circle_R)
    
    # ==========================================================================
    # VOLUME AND PRESSURE LABELS
    # ==========================================================================
    cos_in = np.cos(theta_inlet)
    sin_in = np.sin(theta_inlet)
    cos_co = np.cos(theta_comp)
    sin_co = np.sin(theta_comp)
    
    # Headspace label: pâ‚€
    if r0_mm > r_inlet_mm + 2:
        p0_r = (r_inlet_mm + r0_mm) / 2
        ax.text(p0_r * cos_in, p0_r * sin_in, r'$p_0$', fontsize=8, ha='center', va='center', 
                color='#666', fontweight='bold', zorder=7)
    
    # Inlet liquid label: Uâ‚€
    u0_r = (max(r0_mm, r_inlet_mm) + R_mm) / 2
    ax.text(u0_r * cos_in, u0_r * sin_in, r'$U_0$', fontsize=9, ha='center', va='center', 
            color='white', fontweight='bold', zorder=7,
            bbox=dict(boxstyle='round,pad=0.15', facecolor='#3498db', alpha=0.9, edgecolor='none'))
    
    # Gas pocket label: p_gas
    if r1_mm > r_gas_mm + 2:
        pgas_r = (r_gas_mm + r1_mm) / 2
        ax.text(pgas_r * cos_co, pgas_r * sin_co, r'$p_{gas}$', fontsize=8, ha='center', va='center', 
                color='#1a5f1a', fontweight='bold', zorder=7)
    
    # Compression liquid label: U_z
    uz_r = (max(r1_mm, r_gas_mm) + R_mm) / 2
    ax.text(uz_r * cos_co, uz_r * sin_co, r'$U_z$', fontsize=9, ha='center', va='center', 
            color='white', fontweight='bold', zorder=7,
            bbox=dict(boxstyle='round,pad=0.15', facecolor='#3498db', alpha=0.9, edgecolor='none'))
    
    # Channel label: U_iso
    theta_mid = (theta_channel_start + theta_channel_end) / 2
    ax.text(R_mm * np.cos(theta_mid), R_mm * np.sin(theta_mid) + 4, r'$U_{iso}$', 
            fontsize=7, ha='center', va='bottom', color='#2980b9', fontweight='bold', zorder=7)
    
    # ==========================================================================
    # MENISCUS MARKERS
    # ==========================================================================
    if valid:
        # r0 marker
        r0_x = r0_mm * cos_in
        r0_y = r0_mm * sin_in
        ax.plot(r0_x, r0_y, 'o', color='white', ms=5, mec='#2c3e50', mew=1.5, zorder=6)
        ax.text(r0_x - inlet_width_mm - 1, r0_y, r'$r_0$', fontsize=9, fontweight='bold', 
                color='#2c3e50', ha='right', va='center')
        
        # r1 marker
        r1_x = r1_mm * cos_co
        r1_y = r1_mm * sin_co
        ax.plot(r1_x, r1_y, 'o', color='white', ms=5, mec='#27ae60', mew=1.5, zorder=6)
        ax.text(r1_x + comp_width_mm + 1, r1_y, r'$r_1$', fontsize=9, fontweight='bold', 
                color='#27ae60', ha='left', va='center')
    
    # R label
    R_label_theta = theta_center
    ax.text((R_mm + 3) * np.cos(R_label_theta), (R_mm + 3) * np.sin(R_label_theta), 
            r'$R$', fontsize=9, fontweight='bold', color='#e74c3c', ha='center', va='bottom')
    
    # ==========================================================================
    # ROTATION ARROW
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
    
    # Center label
    ax.text(0, 0, 'Center', fontsize=7, ha='center', va='center', color='#999')
    
    # Frequency display
    ax.text(0, -disc_radius - 5, f'f = {f_sel:.1f} Hz', fontsize=10, ha='center', va='top', fontweight='bold')
    
    # Radial indicator
    r_arrow_theta = np.deg2rad(135)
    ax.annotate('', xy=(18 * np.cos(r_arrow_theta), 18 * np.sin(r_arrow_theta)),
                xytext=(8 * np.cos(r_arrow_theta), 8 * np.sin(r_arrow_theta)),
                arrowprops=dict(arrowstyle='->', color='#888', lw=1.5))
    ax.text(13 * np.cos(r_arrow_theta) - 2, 13 * np.sin(r_arrow_theta) + 2, 
            r'$r$', fontsize=9, style='italic', color='#888')
    
    # ==========================================================================
    # AXIS SETTINGS
    # ==========================================================================
    ax.set_xlim(-disc_radius - 8, disc_radius + 8)
    ax.set_ylim(-disc_radius - 10, disc_radius + 8)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Disc Top View', fontsize=11, fontweight='bold', color='#2c3e50')


def plot_pneumatic_cell(ax, model, idx):
    """Draw schematic of the pneumatic cell with all labels and annotations."""
    ax.clear()
    
    freqs = model['freqs']
    f_sel = freqs[idx]
    r0 = model['r0_arr'][idx]
    r1 = model['r1_arr'][idx]
    V_gas = model['V_gas_arr'][idx]
    dp_cf = model['dp_cf_arr'][idx]
    dp_gas = model['dp_gas_arr'][idx]
    compression = model['compression_arr'][idx]
    valid = model['valid_arr'][idx] > 0.5
    
    r_inlet_top = model['r_inlet_top']
    R = model['R']
    r_gas_outer = model['r_gas_outer']
    V_gas0 = model['V_gas0']
    V_gas_min = model['V_gas_min']
    
    left_width = 0.30
    right_width = 0.22
    iso_height = 0.10
    gap = 0.50
    
    H_left = R - r_inlet_top
    H_right = R - r_gas_outer
    
    total_height = 1.0
    scale = total_height / H_left if H_left > 0 else 1.0
    right_vis_height = H_right * scale
    
    left_x = -gap/2 - left_width
    right_x = gap/2
    
    h_left_liq_vis = min((R - r0) * scale, total_height)
    h_left_head_vis = max(0, total_height - h_left_liq_vis)
    h_gas_vis = (r1 - r_gas_outer) * scale
    h_right_liq_vis = max(0, (R - r1) * scale)
    
    wall_color = '#2c3e50'
    liquid_color = '#3498db'
    gas_light = np.array(mcolors.to_rgb('#a8e6cf'))
    gas_dark = np.array(mcolors.to_rgb('#1b5e20'))
    channel_color = '#fff9c4'
    
    comp_frac = np.clip((V_gas0 - V_gas) / max(V_gas0 - V_gas_min, 1e-12), 0, 1)
    gas_color = tuple(gas_light + comp_frac * (gas_dark - gas_light))
    
    lw = 2
    
    # ==========================================================================
    # ISORADIAL CHANNEL
    # ==========================================================================
    iso_left = left_x
    iso_right = right_x + right_width
    iso_bottom = -iso_height
    iso_top = 0
    
    ax.fill([iso_left, iso_right, iso_right, iso_left], [iso_bottom, iso_bottom, iso_top, iso_top], color=channel_color, zorder=1)
    ax.fill([iso_left, iso_right, iso_right, iso_left], [iso_bottom, iso_bottom, iso_top, iso_top], color=liquid_color, alpha=0.7, zorder=2)
    
    ax.plot([iso_left, iso_left], [iso_top, iso_bottom], color=wall_color, lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([iso_left, iso_right], [iso_bottom, iso_bottom], color=wall_color, lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([iso_right, iso_right], [iso_bottom, iso_top], color=wall_color, lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([iso_left, left_x + left_width], [iso_top, iso_top], color=wall_color, lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([right_x, iso_right], [iso_top, iso_top], color=wall_color, lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([left_x + left_width, right_x], [iso_top, iso_top], color=wall_color, lw=lw, solid_capstyle='butt', zorder=5)
    
    # ==========================================================================
    # LEFT CHAMBER
    # ==========================================================================
    left_bottom = 0
    left_top = total_height
    
    if h_left_liq_vis > 0.001:
        ax.fill([left_x, left_x + left_width, left_x + left_width, left_x],
                [left_bottom, left_bottom, h_left_liq_vis, h_left_liq_vis], color=liquid_color, alpha=0.85, zorder=2)
    
    if h_left_head_vis > 0.001:
        ax.fill([left_x, left_x + left_width, left_x + left_width, left_x],
                [h_left_liq_vis, h_left_liq_vis, left_top, left_top], color='#f8f9fa', zorder=2)
    
    gap_size = 0.08
    gap_start = left_x + left_width/2 - gap_size/2
    gap_end = left_x + left_width/2 + gap_size/2
    
    ax.plot([left_x, left_x], [left_bottom, left_top], color=wall_color, lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([left_x, gap_start], [left_top, left_top], color=wall_color, lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([gap_end, left_x + left_width], [left_top, left_top], color=wall_color, lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([left_x + left_width, left_x + left_width], [left_top, left_bottom], color=wall_color, lw=lw, solid_capstyle='butt', zorder=5)
    
    # ==========================================================================
    # RIGHT CHAMBER
    # ==========================================================================
    right_bottom = 0
    right_top = right_vis_height
    
    if h_gas_vis > 0.001:
        ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                [right_top - h_gas_vis, right_top - h_gas_vis, right_top, right_top], color=gas_color, alpha=0.9, zorder=2)
    
    if h_right_liq_vis > 0.001:
        ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                [right_bottom, right_bottom, h_right_liq_vis, h_right_liq_vis], color=liquid_color, alpha=0.85, zorder=2)
    
    ax.plot([right_x, right_x], [right_bottom, right_top], color=wall_color, lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([right_x, right_x + right_width], [right_top, right_top], color=wall_color, lw=lw, solid_capstyle='butt', zorder=5)
    ax.plot([right_x + right_width, right_x + right_width], [right_top, right_bottom], color=wall_color, lw=lw, solid_capstyle='butt', zorder=5)
    
    # ==========================================================================
    # MENISCUS LINES
    # ==========================================================================
    if 0 < h_left_liq_vis < total_height:
        ax.plot([left_x, left_x + left_width], [h_left_liq_vis, h_left_liq_vis], 
                color='white', lw=2, ls='-', zorder=3)
    
    if 0 < h_right_liq_vis < right_vis_height:
        ax.plot([right_x, right_x + right_width], [h_right_liq_vis, h_right_liq_vis],
                color='white', lw=2, ls='-', zorder=3)
    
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
                r'$U_z$', ha='center', va='center', color='white', fontsize=13, fontweight='bold')
    
    if h_gas_vis > 0.08:
        ax.text(right_x + right_width/2, right_vis_height - h_gas_vis/2,
                r'$p_{gas}$', ha='center', va='center', fontsize=11, fontweight='bold',
                color='white' if comp_frac > 0.5 else '#1b5e20')
    
    ax.text((left_x + right_x + right_width)/2, -iso_height/2,
            r'$U_{iso}$', ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    
    # ==========================================================================
    # PRESSURE ARROWS
    # ==========================================================================
    if valid and dp_cf >= 0 and dp_gas >= 0:
        dp_cf_kpa = dp_cf / 1000.0
        dp_gas_kpa = dp_gas / 1000.0
        max_ref = max(dp_cf_kpa, dp_gas_kpa, 0.5)
        base_arrow = 0.22
        
        y_left_liq_center = h_left_liq_vis / 2 if h_left_liq_vis > 0.1 else 0.15
        y_gas_interface = right_vis_height - h_gas_vis
        
        # Î”p_cf arrow on LEFT side (RED): points DOWN
        x_cf_left = left_x - 0.10
        arrow_len_cf = np.clip(base_arrow * (dp_cf_kpa / max_ref), 0.06, 0.28)
        
        ax.annotate("", 
                    xy=(x_cf_left, y_left_liq_center - arrow_len_cf/2),
                    xytext=(x_cf_left, y_left_liq_center + arrow_len_cf/2),
                    arrowprops=dict(arrowstyle="-|>", color="#e74c3c", lw=1.8, mutation_scale=10))
        ax.text(x_cf_left - 0.03, y_left_liq_center,
                fr'$\Delta p_{{cf}}$' + f'\n{dp_cf_kpa:.1f} kPa',
                ha='right', va='center', color='#c0392b', fontsize=9, fontweight='bold')
        
        # Î”p_cf arrow on RIGHT side (RED): points UP
        x_cf_right = right_x + right_width + 0.10
        
        ax.annotate("", 
                    xy=(x_cf_right, y_gas_interface + arrow_len_cf/2),
                    xytext=(x_cf_right, y_gas_interface - arrow_len_cf/2),
                    arrowprops=dict(arrowstyle="-|>", color="#e74c3c", lw=1.8, mutation_scale=10))
        ax.text(x_cf_right + 0.03, y_gas_interface,
                fr'$\Delta p_{{cf}}$' + f'\n{dp_cf_kpa:.1f} kPa',
                ha='left', va='center', color='#c0392b', fontsize=9, fontweight='bold')
        
        # Î”p_gas arrow (GREEN): points DOWN
        x_gas = right_x - 0.10
        arrow_len_gas = np.clip(base_arrow * (dp_gas_kpa / max_ref), 0.06, 0.28)
        
        ax.annotate("",
                    xy=(x_gas, y_gas_interface - arrow_len_gas),
                    xytext=(x_gas, y_gas_interface),
                    arrowprops=dict(arrowstyle="-|>", color="#27ae60", lw=1.8, mutation_scale=10))
        ax.text(x_gas - 0.03, y_gas_interface - arrow_len_gas/2,
                fr'$\Delta p_{{gas}}$' + f'\n{dp_gas_kpa:.1f} kPa',
                ha='right', va='center', color='#1e8449', fontsize=9, fontweight='bold')
    
    # ==========================================================================
    # RADIUS AXIS AND MARKERS
    # ==========================================================================
    y_r0 = h_left_liq_vis
    y_r1 = h_right_liq_vis
    
    radius_x = right_x + right_width + 0.42
    top_y = max(total_height, right_vis_height)
    
    # Radius arrow (BLACK)
    ax.annotate("", xy=(radius_x, -iso_height - 0.02), xytext=(radius_x, top_y + 0.08),
                arrowprops=dict(arrowstyle="->", color="#333", lw=1.5))
    ax.text(radius_x + 0.03, -iso_height - 0.06, r'$r$', ha='left', va='center', 
            fontsize=11, style='italic', fontweight='bold', color='#333')
    
    # Dotted guide lines
    ax.plot([left_x - 0.18, radius_x - 0.03], [y_r0, y_r0], color='#888', ls=':', lw=1, zorder=4)
    ax.plot([right_x + right_width + 0.03, radius_x - 0.03], [y_r1, y_r1], color='#3498db', ls=':', lw=1, zorder=4)
    ax.plot([left_x - 0.18, radius_x - 0.03], [0, 0], color='#888', ls=':', lw=1, zorder=4)
    
    # Radius labels
    ax.text(radius_x + 0.02, y_r0, r'$r_0$', ha='left', va='center', fontsize=10, fontweight='bold')
    ax.text(radius_x + 0.02, y_r1, r'$r_1$', ha='left', va='center', fontsize=10, fontweight='bold', color='#3498db')
    ax.text(radius_x + 0.02, 0, r'$R$', ha='left', va='center', fontsize=10, fontweight='bold')
    
    # ==========================================================================
    # DIMENSION ANNOTATIONS
    # ==========================================================================
    dim_color = '#888'
    
    # A0 width
    ax.annotate('', xy=(left_x, total_height + 0.08), 
                xytext=(left_x + left_width, total_height + 0.08),
                arrowprops=dict(arrowstyle='<->', lw=1, color=dim_color))
    ax.text(left_x + left_width/2, total_height + 0.12, r'$A_0$',
            ha='center', va='bottom', fontsize=10, fontweight='bold', color=dim_color)
    
    # A1 width  
    ax.annotate('', xy=(right_x, right_vis_height + 0.08),
                xytext=(right_x + right_width, right_vis_height + 0.08),
                arrowprops=dict(arrowstyle='<->', lw=1, color=dim_color))
    ax.text(right_x + right_width/2, right_vis_height + 0.12, r'$A_1$',
            ha='center', va='bottom', fontsize=10, fontweight='bold', color=dim_color)
    
    # h (channel height)
    ax.annotate('', xy=(left_x - 0.22, 0), xytext=(left_x - 0.22, -iso_height),
                arrowprops=dict(arrowstyle='<->', lw=1, color=dim_color))
    ax.text(left_x - 0.25, -iso_height/2, r'$h$', ha='right', va='center', fontsize=9, color=dim_color)
    
    # L (channel length)
    ax.annotate('', xy=(left_x, -iso_height - 0.04),
                xytext=(right_x + right_width, -iso_height - 0.04),
                arrowprops=dict(arrowstyle='<->', lw=1, color=dim_color))
    ax.text((left_x + right_x + right_width)/2, -iso_height - 0.08, r'$L$',
            ha='center', va='top', fontsize=10, fontweight='bold', color=dim_color)
    
    # ==========================================================================
    # STATUS
    # ==========================================================================
    if valid:
        if compression > 1.01:
            status = f"Compression: {compression:.2f}Ã—"
            status_color = '#27ae60'
        else:
            status = "At rest"
            status_color = '#888'
    else:
        status = "INVALID: râ‚€ â‰¥ râ‚"
        status_color = '#e74c3c'
    
    ax.text((left_x + right_x + right_width)/2, -iso_height - 0.16, status, ha='center', va='top', fontsize=10, fontweight='bold', color=status_color)
    
    ax.set_xlim(-0.95, 1.05)
    ax.set_ylim(-0.30, max(total_height, right_vis_height) + 0.22)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')
    ax.set_title(f'Schematic (f = {f_sel:.1f} Hz)', fontsize=12, fontweight='bold', color='#2c3e50')


def plot_pressures(ax, model, idx):
    ax.clear()
    f = model['freqs']
    dp_cf = model['dp_cf_arr'] / 1000
    dp_gas = model['dp_gas_arr'] / 1000
    
    ax.plot(f, dp_cf, 'r-', lw=2, label=r'$\Delta p_{cf}$')
    ax.plot(f, dp_gas, 'g--', lw=2, label=r'$\Delta p_{gas}$')
    ax.plot(f[idx], dp_cf[idx], 'ro', ms=8)
    ax.plot(f[idx], dp_gas[idx], 'go', ms=8)
    ax.axhline(0, color='k', lw=0.5)
    
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Pressure (kPa)')
    ax.set_title('Pressures vs Frequency', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)


def plot_volumes(ax, model, idx):
    ax.clear()
    f = model['freqs']
    
    ax.plot(f, model['V_gas_arr']*1e9, 'g-', lw=2, label='Gas')
    ax.plot(f, model['U_0_arr']*1e9, 'b-', lw=2, label=r'$U_0$')
    ax.plot(f, model['U_z_arr']*1e9, 'r-', lw=2, label=r'$U_z$')
    ax.axhline(model['U_iso']*1e9, color='orange', ls='--', lw=2, label=r'$U_{iso}$')
    
    ax.plot(f[idx], model['V_gas_arr'][idx]*1e9, 'go', ms=8)
    ax.plot(f[idx], model['U_0_arr'][idx]*1e9, 'bo', ms=8)
    ax.plot(f[idx], model['U_z_arr'][idx]*1e9, 'ro', ms=8)
    
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Volume (nL)')
    ax.set_title('Volumes vs Frequency', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)


def plot_gas_pressure(ax, model, idx):
    ax.clear()
    f = model['freqs']
    p_gas = model['p_gas_arr'] / 1000
    
    ax.plot(f, p_gas, 'g-', lw=2, label=r'$p_{gas}$')
    ax.axhline(P_ATM/1000, color='grey', ls='--', lw=1, label=r'$P_0$')
    ax.plot(f[idx], p_gas[idx], 'go', ms=8)
    
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Pressure (kPa)')
    ax.set_title('Gas Pressure vs Frequency', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)


def plot_radii(ax, model, idx):
    ax.clear()
    f = model['freqs']
    r0 = model['r0_arr'] * 1000
    r1 = model['r1_arr'] * 1000
    
    ax.fill_between(f, r0, r1, alpha=0.3, color='#27ae60', label=r'Valid ($r_0 < r_1$)')
    ax.plot(f, r0, 'b-', lw=2, label=r'$r_0$ (left meniscus)')
    ax.plot(f, r1, 'r-', lw=2, label=r'$r_1$ (right meniscus)')
    ax.plot(f[idx], r0[idx], 'bo', ms=8)
    ax.plot(f[idx], r1[idx], 'ro', ms=8)
    
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Radius (mm)')
    ax.set_title('Meniscus Positions vs Frequency', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)


def plot_compression(ax, model, idx):
    ax.clear()
    f = model['freqs']
    comp = model['compression_arr']
    
    ax.plot(f, comp, 'm-', lw=2, label='Compression ratio')
    ax.axhline(1.0, color='grey', ls='--', lw=1, label='No compression')
    ax.plot(f[idx], comp[idx], 'ro', ms=8)
    
    max_comp = np.max(comp)
    ax.text(f[-1], max_comp, f' {max_comp:.2f}Ã—', va='center', fontsize=10, color='#9b59b6')
    
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Compression ratio')
    ax.set_title('Gas Compression vs Frequency', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.95, max(1.5, max_comp * 1.1))


def plot_constants(ax, model):
    ax.clear()
    ax.axis('off')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    
    # Valid state indicator
    valid_box = patches.FancyBboxPatch((0.05, 0.85), 0.9, 0.12, boxstyle="round,pad=0.02", 
                                        facecolor='#d4edda', edgecolor='#28a745', linewidth=2)
    ax.add_patch(valid_box)
    ax.text(0.5, 0.91, r"âœ“ VALID STATE", ha='center', va='center', fontsize=11, fontweight='bold', color='#155724')
    
    # Geometry
    geo_box = patches.FancyBboxPatch((0.05, 0.55), 0.9, 0.27, boxstyle="round,pad=0.02", 
                                      facecolor='#cce5ff', edgecolor='#004085', linewidth=1)
    ax.add_patch(geo_box)
    ax.text(0.5, 0.78, "Geometry", ha='center', va='center', fontsize=10, fontweight='bold', color='#004085')
    
    geo_data = [(r"$r_{inlet}$", f"{model['r_inlet_top']*1000:.1f} mm"),
                (r"$r_{gas}$", f"{model['r_gas_outer']*1000:.1f} mm"),
                (r"$R$", f"{model['R']*1000:.1f} mm")]
    for i, (label, value) in enumerate(geo_data):
        ax.text(0.15, 0.72 - i*0.055, label, fontsize=9)
        ax.text(0.85, 0.72 - i*0.055, value, ha='right', fontsize=9, family='monospace')
    
    # Volumes
    vol_box = patches.FancyBboxPatch((0.05, 0.25), 0.9, 0.27, boxstyle="round,pad=0.02", 
                                      facecolor='#fff3cd', edgecolor='#856404', linewidth=1)
    ax.add_patch(vol_box)
    ax.text(0.5, 0.48, "Volumes", ha='center', va='center', fontsize=10, fontweight='bold', color='#856404')
    
    vol_data = [(r"$U_{total}$", f"{model['U_total']*1e9:.3f} nL"),
                (r"$U_{iso}$", f"{model['U_iso']*1e9:.3f} nL"),
                (r"$V_{gas,0}$", f"{model['V_gas0']*1e9:.4f} nL")]
    for i, (label, value) in enumerate(vol_data):
        ax.text(0.15, 0.42 - i*0.055, label, fontsize=9)
        ax.text(0.85, 0.42 - i*0.055, value, ha='right', fontsize=9, family='monospace')
    
    ax.set_title('Parameters', fontsize=12, fontweight='bold', color='#2c3e50')


# =============================================================================
# GRAPH CONFIGURATIONS
# =============================================================================

GRAPH_CONFIG = {
    'Disc View': {'func': plot_disc_view, 'default': True},
    'Schematic': {'func': plot_pneumatic_cell, 'default': True},
    'Pressures': {'func': plot_pressures, 'default': False},
    'Volumes': {'func': plot_volumes, 'default': False},
    'Gas Pressure': {'func': plot_gas_pressure, 'default': False},
    'Radii': {'func': plot_radii, 'default': False},
    'Parameters': {'func': plot_constants, 'default': False},
    'Compression': {'func': plot_compression, 'default': False},
}


# =============================================================================
# PARAMETER SLIDER CONFIGURATIONS
# =============================================================================

PARAM_CONFIG = {
    'U_total': {'label': 'U_total (nL)', 'min': 0.5, 'max': 3.0, 'default': None, 'scale': 1e-9},
    'Gas_frac': {'label': 'Gas fraction', 'min': 0.15, 'max': 0.5, 'default': 0.3, 'scale': 1},
    'R': {'label': 'R (mm)', 'min': 30, 'max': 45, 'default': 35, 'scale': 1e-3},
    'r_gas': {'label': 'r_gas (mm)', 'min': 16, 'max': 22, 'default': 18, 'scale': 1e-3},
}


# =============================================================================
# MAIN APPLICATION
# =============================================================================

class InteractiveSimulation:
    def __init__(self):
        # Default geometry
        self.r_inlet_top = 0.015
        self.r_gas_outer = 0.018
        self.R = 0.035
        self.width_inlet = 400e-6
        self.width_comp = 300e-6
        self.L_iso = 5e-3
        self.h_iso = 200e-6
        self.V_gas0_frac = 0.3
        
        # Calculate initial U_total
        A0 = self.width_inlet * CHANNEL_DEPTH
        A1 = self.width_comp * CHANNEL_DEPTH
        U_iso = self.L_iso * self.h_iso * CHANNEL_DEPTH
        V_gas0 = self.V_gas0_frac * A1 * (self.R - self.r_gas_outer)
        r1_init = self.r_gas_outer + V_gas0 / A1
        r0_target = r1_init - 0.005
        U_0_init = A0 * (self.R - r0_target)
        U_z_init = A1 * (self.R - r1_init)
        self.U_total = U_0_init + U_iso + U_z_init
        
        # Set default for U_total in config
        PARAM_CONFIG['U_total']['default'] = self.U_total * 1e9
        
        # Track selected graphs and parameters
        self.selected_graphs = {name: config['default'] for name, config in GRAPH_CONFIG.items()}
        self.selected_params = {name: False for name in PARAM_CONFIG.keys()}  # All off by default
        
        # Create figure
        self.fig = plt.figure(figsize=(18, 10))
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
        # LEFT PANEL: Parameter Selection
        # =====================================================================
        self.ax_param_check = self.fig.add_axes([0.01, 0.18, 0.11, 0.22])
        self.ax_param_check.set_facecolor('#f8f4f0')
        
        param_labels = list(PARAM_CONFIG.keys())
        param_defaults = [self.selected_params[name] for name in param_labels]
        self.param_check = CheckButtons(self.ax_param_check, param_labels, param_defaults)
        self.param_check.on_clicked(self.on_param_check_clicked)
        
        for label in self.param_check.labels:
            label.set_fontsize(9)
        
        self.ax_param_check.set_title('Parameters', fontsize=10, fontweight='bold', 
                                       color='#8b4513', pad=8, loc='left')
        
        # =====================================================================
        # SLIDERS
        # =====================================================================
        self.sliders = {}
        self.slider_axes = {}
        
        # Frequency slider (always visible) - at the top of slider area
        self.ax_freq = self.fig.add_axes([0.18, 0.095, 0.72, 0.020])
        self.slider_freq = Slider(self.ax_freq, 'f (Hz)', 0, 80, valinit=0, valstep=0.5,
                                   color='#3498db')
        self.slider_freq.on_changed(self.on_slider_changed)
        
        # Parameter sliders (initially hidden)
        self.create_param_sliders()
        
        # Compute initial model
        self.recompute_model()
        
        # Initial plot
        self.axes = {}
        self.update_layout()
    
    def create_param_sliders(self):
        """Create parameter sliders (hidden by default)."""
        # Two rows of parameter sliders with proper spacing
        # Row 1: y=0.060, Row 2: y=0.025
        slider_positions = [
            [0.18, 0.058, 0.32, 0.018],  # U_total (left, row 1)
            [0.58, 0.058, 0.32, 0.018],  # Gas_frac (right, row 1)
            [0.18, 0.025, 0.32, 0.018],  # R (left, row 2)
            [0.58, 0.025, 0.32, 0.018],  # r_gas (right, row 2)
        ]
        
        # Use shorter labels to prevent overlap
        short_labels = {
            'U_total': 'U_tot (nL)',
            'Gas_frac': 'Gas frac',
            'R': 'R (mm)',
            'r_gas': 'r_gas (mm)',
        }
        
        for i, (name, config) in enumerate(PARAM_CONFIG.items()):
            ax = self.fig.add_axes(slider_positions[i])
            slider = Slider(ax, short_labels[name], config['min'], config['max'], 
                           valinit=config['default'], color='#e67e22')
            slider.on_changed(self.on_param_slider_changed)
            
            self.slider_axes[name] = ax
            self.sliders[name] = slider
            
            # Initially hide
            ax.set_visible(False)
    
    def on_graph_check_clicked(self, label):
        self.selected_graphs[label] = not self.selected_graphs[label]
        self.update_layout()
    
    def on_param_check_clicked(self, label):
        self.selected_params[label] = not self.selected_params[label]
        self.update_slider_visibility()
        
    def update_slider_visibility(self):
        """Show/hide parameter sliders based on checkbox state."""
        any_visible = False
        for name, visible in self.selected_params.items():
            self.slider_axes[name].set_visible(visible)
            if visible:
                any_visible = True
        
        # Adjust plot area based on whether param sliders are visible
        self.update_layout()
        self.fig.canvas.draw_idle()
    
    def on_slider_changed(self, val):
        self.update_plots()
    
    def on_param_slider_changed(self, val):
        self.recompute_model()
        self.update_plots()
    
    def recompute_model(self):
        """Recompute the model with current parameter values."""
        # Get parameter values
        U_total = self.sliders['U_total'].val * PARAM_CONFIG['U_total']['scale']
        gas_frac = self.sliders['Gas_frac'].val
        R = self.sliders['R'].val * PARAM_CONFIG['R']['scale']
        r_gas = self.sliders['r_gas'].val * PARAM_CONFIG['r_gas']['scale']
        
        # Validate geometry
        r_inlet = self.r_inlet_top
        r_gas = max(r_gas, r_inlet + 0.002)  # At least 2mm from inlet
        r_gas = min(r_gas, R - 0.005)         # At least 5mm from R
        
        # Update slider if clamped
        if r_gas != self.sliders['r_gas'].val * 1e-3:
            self.sliders['r_gas'].set_val(r_gas * 1000)
        
        self.model = compute_model(
            r_inlet, R, r_gas,
            self.width_inlet, self.width_comp,
            self.L_iso, self.h_iso,
            U_total, gas_frac,
            f_min=0, f_max=80, n_points=200
        )
        
    def update_layout(self):
        """Update the graph layout based on selections."""
        # Clear existing plot axes
        for ax in list(self.axes.values()):
            ax.remove()
        self.axes = {}
        
        # Get selected graphs
        selected_names = [name for name, sel in self.selected_graphs.items() if sel]
        n_selected = len(selected_names)
        
        if n_selected == 0:
            self.fig.canvas.draw_idle()
            return
        
        # Calculate plot area bounds
        left, right = 0.14, 0.98
        
        # Adjust bottom based on visible parameter sliders
        any_param_visible = any(self.selected_params.values())
        if any_param_visible:
            bottom = 0.14  # More space for 2 rows of param sliders + freq slider
        else:
            bottom = 0.13  # Just freq slider
        top = 0.95
        
        # Create grid based on number of selected graphs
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
        elif n_selected <= 6:
            w = (right - left - 0.08) / 3
            h = (top - bottom - 0.06) / 2
            positions = [
                (left, bottom + h + 0.06), (left + w + 0.04, bottom + h + 0.06), 
                (left + 2*w + 0.08, bottom + h + 0.06),
                (left, bottom), (left + w + 0.04, bottom), (left + 2*w + 0.08, bottom)
            ]
            for i, name in enumerate(selected_names):
                self.axes[name] = self.fig.add_axes([positions[i][0], positions[i][1], w, h])
        else:
            w = (right - left - 0.12) / 4
            h = (top - bottom - 0.06) / 2
            positions = []
            for row in range(2):
                for col in range(4):
                    positions.append((left + col * (w + 0.04), bottom + (1-row) * (h + 0.06)))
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
            else:
                func(ax, self.model, idx)
        
        self.fig.canvas.draw_idle()
    
    def show(self):
        plt.show()


def main():
    app = InteractiveSimulation()
    app.show()


if __name__ == '__main__':
    main()