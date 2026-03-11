"""
Lab-on-a-Disc (LoaD) Capillary Burst Valve Digital Twin
POLISHED VERSION - Consistent Styling with Pneumatic Cell Template

Based on Ducrée 2021: "Systematic review of centrifugal valving based on
digital twin modeling towards highly integrated lab-on-a-disc systems"
Microsystems & Nanoengineering (2021) 7:104

KEY PHYSICS (from paper):
- Centrifugal pressure (Eq. 3): p_ω = ρ · r̄ · Δr · ω²
- Capillary pressure (Eq. 6): p_Θ = (4σ/D) · cos(Θ)
- Critical frequency (Eq. 12): Ω_Θ = sqrt(-4σ·cos(Θ) / (ρ·r̄·Δr·D))

For hydrophobic surfaces (Θ > 90°), cos(Θ) < 0:
- Capillary pressure p_Θ < 0 → opposes outward flow (barrier)
- Valve RETAINS liquid when p_ω < |p_Θ|
- Valve BURSTS when p_ω ≥ |p_Θ| (f ≥ f_crit)

GEOMETRY (Figure 2-3 from paper):
- Inlet chamber with liquid volume U₀
- Hydrophobic constriction with diameter D at radial position R
- r̄ = mean radial position of liquid = (r_front + r_rear) / 2
- Δr = radial extent = r_front - r_rear = U₀/A₀
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons, Button
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Circle


# =============================================================================
# PHYSICAL CONSTANTS - FROM PAPER TABLE 2
# =============================================================================
RHO = 1000.0              # kg/m³, liquid density (water)
P_ATM = 101325.0          # Pa, atmospheric pressure
SIGMA = 0.072             # N/m, surface tension (paper: 72 mN/m)
THETA_HYDROPHOBIC = 120.0 # deg, contact angle (Teflon, paper default)
CHANNEL_DEPTH = 1e-3      # m, channel depth (1 mm - Table 2: d₀ = 1 mm)
VISCOSITY = 0.001         # Pa·s, dynamic viscosity of water

# Disc geometry - FROM TABLE 2
R_DISC_IN = 0.015         # m (15 mm) - Table 2: R_min = 1.5 cm
R_DISC_OUT = 0.055        # m (55 mm) - Table 2: R_max = 5.5 cm
R_DISC_TOTAL = 0.06       # m (60 mm) - disc outer edge

# Color scheme - MATCHING PNEUMATIC CELL TEMPLATE EXACTLY
COLORS = {
    'liquid': '#3498db',        # Blue - liquid
    'headspace': '#f8f9fa',     # Very light gray - headspace/air
    'wall': '#2c3e50',          # Dark blue-gray - walls
    'disc': '#ecf0f1',          # Light gray - disc background
    'constriction': '#e74c3c',  # Red - hydrophobic constriction
    'cf_arrow': '#e74c3c',      # Red - centrifugal force
    'cap_arrow': '#9b59b6',     # Purple - capillary force
    'text': '#2c3e50',          # Dark text
    'outlet': '#a8e6cf',        # Light green - outlet chamber
    'metered': '#2ecc71',       # Green - metered/transferred volume
    'residual': '#e67e22',      # Orange - residual volume
    'dim': '#7f8c8d',           # Gray - dimension annotations
    'arrow_fill': '#5dade2',    # Light blue - pressure arrows
}


# =============================================================================
# PHYSICS FUNCTIONS - FROM PAPER EQUATIONS
# =============================================================================

def centrifugal_pressure(r_mean, delta_r, rho, omega):
    """
    Centrifugal pressure head (Eq. 3 from paper).
    p_ω = ρ · r̄ · Δr · ω²
    
    Args:
        r_mean: Mean radial position r̄ (m)
        delta_r: Radial extent Δr (m)
        rho: Liquid density (kg/m³)
        omega: Angular velocity (rad/s)
    
    Returns:
        Centrifugal pressure p_ω (Pa)
    """
    return rho * r_mean * delta_r * omega**2


def capillary_pressure(diameter, contact_angle_deg, sigma=SIGMA):
    """
    Capillary pressure for circular channel (Eq. 6 from paper).
    p_Θ = (4σ/D) · cos(Θ)
    
    For hydrophobic surfaces (Θ > 90°), cos(Θ) < 0, so p_Θ < 0
    This creates a barrier opposing outward flow.
    
    Args:
        diameter: Constriction diameter D (m)
        contact_angle_deg: Contact angle Θ (degrees)
        sigma: Surface tension (N/m)
    
    Returns:
        Capillary pressure p_Θ (Pa) - negative for hydrophobic
    """
    if diameter <= 0:
        return 0.0
    theta = np.deg2rad(contact_angle_deg)
    return (4.0 * sigma / diameter) * np.cos(theta)


def critical_frequency(r_mean, delta_r, diameter, contact_angle_deg, 
                       rho=RHO, sigma=SIGMA):
    """
    Critical burst frequency (Eq. 12 from paper).
    
    Ω_Θ = sqrt(-4σ·cos(Θ) / (ρ·r̄·Δr·D))
    
    Note: For Θ > 90°, cos(Θ) < 0, so -cos(Θ) > 0 → valid sqrt.
    
    Args:
        r_mean: Mean radial position r̄ (m)
        delta_r: Radial extent Δr (m)
        diameter: Constriction diameter D (m)
        contact_angle_deg: Contact angle Θ (degrees)
        rho: Liquid density (kg/m³)
        sigma: Surface tension (N/m)
    
    Returns:
        Critical angular velocity Ω_Θ (rad/s)
    """
    theta = np.deg2rad(contact_angle_deg)
    cos_theta = np.cos(theta)
    
    # For hydrophobic (Θ > 90°), cos_theta < 0
    # So numerator = -4σ·cos(Θ) > 0
    numerator = -4.0 * sigma * cos_theta
    denominator = rho * r_mean * delta_r * diameter
    
    if denominator <= 0 or numerator < 0:
        return np.nan
    
    return np.sqrt(numerator / denominator)


def hagen_poiseuille_flow_rate(pressure_drop, diameter, length, viscosity=VISCOSITY):
    """
    Hagen-Poiseuille flow rate for cylindrical channel.
    Q = (π·D⁴·Δp) / (128·η·L)
    
    Args:
        pressure_drop: Driving pressure Δp (Pa)
        diameter: Channel diameter D (m)
        length: Channel length L (m)
        viscosity: Dynamic viscosity η (Pa·s)
    
    Returns:
        Volumetric flow rate Q (m³/s)
    """
    if pressure_drop <= 0 or diameter <= 0 or length <= 0:
        return 0.0
    return (np.pi * diameter**4 * pressure_drop) / (128 * viscosity * length)


# =============================================================================
# METERING DYNAMICS SIMULATION
# =============================================================================

def simulate_metering_dynamics(model, omega, dt=0.001, t_max=2.0, 
                               constriction_length=500e-6, viscosity=VISCOSITY,
                               residual_fraction=0.20):
    """
    Simulate metering dynamics after burst.
    
    The residual volume scales with initial volume U₀ and decreases
    with increasing frequency above critical.
    
    Args:
        model: Model dictionary from compute_model()
        omega: Angular velocity (rad/s)
        dt: Time step (s)
        t_max: Maximum simulation time (s)
        constriction_length: Length of constriction channel (m)
        viscosity: Dynamic viscosity (Pa·s)
        residual_fraction: Base residual fraction at f = f_crit
    
    Returns:
        Dictionary with time series and summary statistics
    """
    f = omega / (2 * np.pi)
    f_crit = model['f_crit']
    
    # Below critical frequency - no transfer
    if np.isnan(f_crit) or f < f_crit:
        n_steps = int(t_max / dt)
        return {
            'time': np.linspace(0, t_max, n_steps),
            'V_inlet': np.full(n_steps, model['liquid_volume']),
            'V_outlet': np.zeros(n_steps),
            'flow_rate': np.zeros(n_steps),
            'transfer_complete': False,
            'transfer_time': np.inf,
            'metered_volume': 0.0,
            'residual_volume': model['liquid_volume'],
            'metering_efficiency': 0.0,
        }
    
    # Initialize
    V_inlet = model['liquid_volume']
    V_outlet = 0.0
    A_inlet = model['A_inlet']
    D = model['constriction_diameter']
    r_constriction = model['r_constriction']
    r_inlet = model['r_inlet']
    rho = model['rho']
    p_cap_barrier = model['p_cap_barrier']
    
    # Calculate frequency-dependent residual fraction
    # Higher frequency → lower residual (better efficiency)
    f_ratio = f / f_crit if f_crit > 0 else 1.0
    
    if f_ratio > 1.0:
        # Residual decreases with increasing frequency above critical
        effective_fraction = residual_fraction / np.sqrt(f_ratio - 1.0 + residual_fraction**2)
        effective_fraction = np.clip(effective_fraction, 0.05, 0.95)
    else:
        effective_fraction = 1.0  # Below critical = no transfer
    
    # Residual volume scales with initial volume
    V_residual_target = effective_fraction * model['liquid_volume']
    
    # Also enforce geometric minimum (thin film)
    delta_r_min_geometric = 0.2e-3  # 0.2 mm minimum liquid height
    V_residual_geometric = A_inlet * delta_r_min_geometric
    
    # Use the larger of the two constraints
    V_residual_min = max(V_residual_target, V_residual_geometric)
    
    # Time-stepping simulation
    time_arr, V_inlet_arr, V_outlet_arr, flow_rate_arr = [0.0], [V_inlet], [V_outlet], [0.0]
    t = 0.0
    transfer_complete = False
    transfer_time = np.inf
    
    while t < t_max and V_inlet > V_residual_min:
        t += dt
        
        # Current liquid geometry
        h_liquid = V_inlet / A_inlet
        r_rear = max(r_constriction - h_liquid, r_inlet)
        delta_r = r_constriction - r_rear
        
        if delta_r <= 0:
            break
            
        r_mean = 0.5 * (r_constriction + r_rear)
        p_cf = centrifugal_pressure(r_mean, delta_r, rho, omega)
        p_net = p_cf - p_cap_barrier
        
        if p_net > 0:
            Q = hagen_poiseuille_flow_rate(p_net, D, constriction_length, viscosity)
            dV = min(Q * dt, V_inlet - V_residual_min)
            V_inlet -= dV
            V_outlet += dV
        else:
            Q = 0.0
        
        time_arr.append(t)
        V_inlet_arr.append(V_inlet)
        V_outlet_arr.append(V_outlet)
        flow_rate_arr.append(Q)
        
        # Check for completion (95% of transferable volume)
        if not transfer_complete and V_outlet >= 0.95 * (model['liquid_volume'] - V_residual_min):
            transfer_complete = True
            transfer_time = t
    
    return {
        'time': np.array(time_arr),
        'V_inlet': np.array(V_inlet_arr),
        'V_outlet': np.array(V_outlet_arr),
        'flow_rate': np.array(flow_rate_arr),
        'transfer_complete': transfer_complete,
        'transfer_time': transfer_time,
        'metered_volume': V_outlet_arr[-1],
        'residual_volume': V_inlet_arr[-1],
        'metering_efficiency': V_outlet_arr[-1] / model['liquid_volume'] if model['liquid_volume'] > 0 else 0,
        'residual_fraction': effective_fraction,
        'V_residual_target': V_residual_min,
    }


# =============================================================================
# MODEL COMPUTATION
# =============================================================================

def compute_model(r_inlet, r_constriction, inlet_width, constriction_diameter,
                  contact_angle_deg, liquid_volume, depth=CHANNEL_DEPTH,
                  f_min=0.0, f_max=60.0, n_points=200, sigma=SIGMA, rho=RHO):
    """
    Compute quasi-static equilibrium vs frequency for capillary burst valve.
    
    Geometry (from paper Figure 2):
    - Chamber inner wall at r_inlet with inlet opening
    - Liquid (U₀) fills inlet reservoir
    - Hydrophobic constriction at r_constriction (diameter D, contact angle Θ)
    - Outlet chamber beyond constriction
    
    Volume geometry:
    - U₀ = A₀ · Δr (liquid volume = cross-section × radial height)
    - Δr = h_liquid = U₀ / A₀
    - r_front = R (at constriction)
    - r_rear = R - Δr (rear meniscus)
    - r̄ = 0.5 × (r_front + r_rear)
    """
    # Cross-sectional area
    A_inlet = inlet_width * depth
    
    # Liquid geometry - KEY VOLUME CALCULATION
    h_liquid = liquid_volume / A_inlet
    r_front = r_constriction  # Front meniscus at constriction
    r_rear = r_constriction - h_liquid  # Rear meniscus
    
    # Ensure valid geometry - liquid must stay within chamber
    if r_rear < r_inlet:
        r_rear = r_inlet
        h_liquid = r_constriction - r_rear
        actual_volume = A_inlet * h_liquid
    else:
        actual_volume = liquid_volume
    
    # Mean radial position and radial extent (Eq. 3)
    r_mean = 0.5 * (r_front + r_rear)
    delta_r = r_front - r_rear  # = h_liquid
    
    # Capillary pressure at constriction (Eq. 6)
    p_cap = capillary_pressure(constriction_diameter, contact_angle_deg, sigma)
    p_cap_barrier = abs(p_cap)  # Magnitude of barrier
    
    # Critical frequency (Eq. 12)
    omega_crit = critical_frequency(r_mean, delta_r, constriction_diameter,
                                    contact_angle_deg, rho, sigma)
    f_crit = omega_crit / (2 * np.pi) if not np.isnan(omega_crit) else np.nan
    
    # Frequency sweep
    freqs = np.linspace(f_min, f_max, n_points)
    results = {'p_cf': [], 'p_cap': [], 'p_net': [], 'burst': [], 'valid': []}
    
    for f in freqs:
        omega = 2 * np.pi * f
        p_cf = centrifugal_pressure(r_mean, delta_r, rho, omega)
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


# =============================================================================
# SCHEMATIC PLOTTING - CLEAN, PUBLICATION-READY STYLE
# =============================================================================

def plot_schematic(ax, model, idx, metering_data=None):
    """
    Draw vertical cross-section schematic - clean, publication-ready style.
    Based on Ducree 2021, Fig. 2-3.
    """
    ax.clear()

    f_sel = model['freqs'][idx]
    f_crit = model['f_crit']
    burst = f_sel > f_crit if not np.isnan(f_crit) else False

    # Get metering data for dynamic volume display
    if metering_data is None:
        omega = 2 * np.pi * f_sel
        metering_data = simulate_metering_dynamics(model, omega)

    # Volume calculations
    V_total = model['liquid_volume']
    A_inlet = model['A_inlet']

    if burst:
        V_inlet = metering_data['residual_volume']
        V_outlet = metering_data['metered_volume']
    else:
        V_inlet = V_total
        V_outlet = 0.0

    h_inlet = V_inlet / A_inlet if A_inlet > 0 else 0
    h_outlet = V_outlet / A_inlet if A_inlet > 0 else 0
    H_chamber = model['r_constriction'] - model['r_inlet']

    # ==========================================================================
    # COMPACT VISUAL GEOMETRY
    # ==========================================================================
    ax.set_xlim(-0.6, 1.4)
    ax.set_ylim(-0.4, 1.6)
    ax.set_aspect('equal')
    ax.axis('off')

    # Compact dimensions
    ch_w = 0.5
    constr_w = 0.14
    x_l, x_r = 0.0, ch_w
    x_c = ch_w / 2
    x_cl, x_cr = x_c - constr_w/2, x_c + constr_w/2

    # Y positions - compact layout
    y_top = 1.4
    y_r0 = 1.25
    y_R = 0.45
    y_constr_bot = 0.30
    y_out_bot = 0.0

    # Dynamic volume scaling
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

    # ==========================================================================
    # WALLS - Clean lines
    # ==========================================================================
    # Left wall with inlet gap
    gap_size = 0.06
    gap_start = x_c - gap_size/2
    gap_end = x_c + gap_size/2
    ax.plot([x_l, x_l], [y_top, y_R], color=COLORS['wall'], lw=lw, solid_capstyle='butt')
    ax.plot([x_l, gap_start], [y_top, y_top], color=COLORS['wall'], lw=lw, solid_capstyle='butt')
    ax.plot([gap_end, x_r], [y_top, y_top], color=COLORS['wall'], lw=lw, solid_capstyle='butt')
    ax.plot([x_r, x_r], [y_top, y_R], color=COLORS['wall'], lw=lw, solid_capstyle='butt')

    # Constriction (red - hydrophobic)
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

    # ==========================================================================
    # FILL REGIONS
    # ==========================================================================
    # Headspace
    if h_headspace_vis > 0.02:
        ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                [y_liq_top, y_liq_top, y_r0, y_r0],
                color=COLORS['headspace'], zorder=1)

    if not burst:
        # RETAIN STATE
        if h_inlet_vis > 0.02:
            ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                    [y_R, y_R, y_R + h_inlet_vis, y_R + h_inlet_vis],
                    color=COLORS['liquid'], alpha=0.9, zorder=2)
        # Outlet (empty)
        ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                [y_out_bot+pad, y_out_bot+pad, y_constr_bot-pad, y_constr_bot-pad],
                color=COLORS['outlet'], alpha=0.5, zorder=1)
    else:
        # BURST STATE
        if h_inlet_vis > 0.02:
            ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                    [y_R, y_R, y_R + h_inlet_vis, y_R + h_inlet_vis],
                    color=COLORS['residual'], alpha=0.9, zorder=2)
        # Liquid in constriction
        ax.fill([x_cl+pad, x_cr-pad, x_cr-pad, x_cl+pad],
                [y_constr_bot, y_constr_bot, y_R, y_R],
                color=COLORS['metered'], alpha=0.9, zorder=2)
        # Metered volume in outlet
        if h_outlet_vis > 0.02:
            ax.fill([x_l+pad, x_r-pad, x_r-pad, x_l+pad],
                    [y_out_bot+pad, y_out_bot+pad, y_out_bot+h_outlet_vis, y_out_bot+h_outlet_vis],
                    color=COLORS['metered'], alpha=0.8, zorder=2)

    # ==========================================================================
    # MINIMAL LABELS
    # ==========================================================================
    # Headspace label
    if h_headspace_vis > 0.08:
        ax.text(x_c, y_r0 - h_headspace_vis/2, r'$p_0$', ha='center', va='center',
                fontsize=10, color='#555', fontweight='bold')

    # Volume labels
    if not burst:
        if h_inlet_vis > 0.15:
            ax.text(x_c, y_R + h_inlet_vis/2, r'$U_0$', ha='center', va='center',
                    fontsize=10, color='white', fontweight='bold')
        ax.text(x_c, (y_constr_bot+y_out_bot)/2, r'$V_{out}$', ha='center', va='center',
                fontsize=8, color='#555', fontstyle='italic')
    else:
        if h_inlet_vis > 0.08:
            ax.text(x_c, y_R + h_inlet_vis/2, r'$U_{res}$', ha='center', va='center',
                    fontsize=8, color='white', fontweight='bold')
        if h_outlet_vis > 0.08:
            ax.text(x_c, y_out_bot + h_outlet_vis/2, r'$V_{out}$', ha='center', va='center',
                    fontsize=9, color='white', fontweight='bold')

    # ==========================================================================
    # DIMENSION ANNOTATIONS - MATCHING CAPILLARY SIPHON STYLE
    # ==========================================================================

    # A_0 width label at top of inlet chamber
    a0_y = y_r0 + 0.12
    ax.annotate('', xy=(x_l, a0_y), xytext=(x_r, a0_y),
                arrowprops=dict(arrowstyle='<->', color='#2c3e50', lw=1.5))
    ax.text(x_c, a0_y + 0.05, r'$A_0$',
            ha='center', va='bottom', fontsize=10, fontweight='bold', color='#2c3e50')

    # r-axis arrow with position markers
    r_arrow_x = x_l - 0.18
    r_arrow_top = y_top + 0.15
    r_arrow_bot = y_out_bot - 0.08

    # Main r arrow
    ax.annotate('', xy=(r_arrow_x, r_arrow_bot), xytext=(r_arrow_x, r_arrow_top),
                arrowprops=dict(arrowstyle='->', color='#555', lw=2))
    ax.text(r_arrow_x, r_arrow_top + 0.03, r'$r$',
            ha='center', va='bottom', fontsize=12, fontweight='bold', color='#555')

    # r_0 marker (at inlet liquid surface - rear meniscus)
    r0_vis_y = y_R + h_inlet_vis  # Top of liquid in inlet
    r0_color = '#e67e22'  # Orange - matching capillary siphon
    ax.plot([r_arrow_x - 0.03, r_arrow_x + 0.03], [r0_vis_y, r0_vis_y],
            color=r0_color, lw=2, zorder=6)
    ax.text(r_arrow_x - 0.05, r0_vis_y, r'$r_0$',
            ha='right', va='center', fontsize=10, fontweight='bold', color=r0_color)
    # Dashed line connecting to meniscus
    ax.plot([r_arrow_x + 0.03, x_l - 0.01], [r0_vis_y, r0_vis_y],
            color=r0_color, lw=1, ls='--', alpha=0.5, zorder=4)
    # Meniscus line on inlet
    ax.plot([x_l - 0.01, x_r + 0.01], [r0_vis_y, r0_vis_y],
            color=r0_color, lw=2.5, zorder=10, solid_capstyle='round')

    # R marker (at constriction position)
    ax.plot([r_arrow_x - 0.02, r_arrow_x + 0.02], [y_R, y_R],
            color='#555', lw=1.5, zorder=6)
    ax.text(r_arrow_x - 0.05, y_R, r'$R$',
            ha='right', va='center', fontsize=9, color='#555')

    # D label at constriction (with double-headed arrow)
    d_arrow_y = (y_R + y_constr_bot) / 2
    ax.annotate('', xy=(x_cl, d_arrow_y), xytext=(x_cr, d_arrow_y),
                arrowprops=dict(arrowstyle='<->', color=COLORS['constriction'], lw=1.2))
    ax.text(x_cr + 0.06, d_arrow_y, r'$D$', ha='left', va='center',
            fontsize=9, color=COLORS['constriction'], fontweight='bold')

    # ==========================================================================
    # FLOW ARROWS (during burst)
    # ==========================================================================
    if burst and metering_data['metering_efficiency'] > 0.05 and metering_data['metering_efficiency'] < 0.95:
        # Single flow arrow through valve
        ax.annotate('', xy=(x_c, y_out_bot + h_outlet_vis + 0.03),
                    xytext=(x_c, y_R + h_inlet_vis * 0.5),
                    arrowprops=dict(arrowstyle='->', color='white', lw=2,
                                   connectionstyle='arc3,rad=0', mutation_scale=12))

    # ==========================================================================
    # PRESSURE INFO BOX (compact, right side)
    # ==========================================================================
    p_cf_kpa = model['p_cf_arr'][idx] / 1000.0
    p_cap_kpa = model['p_cap_barrier'] / 1000.0

    info_x = x_r + 0.12
    info_y = (y_R + y_r0) / 2
    pressure_text = f'$p_\\omega$={p_cf_kpa:.1f}\n$p_\\Theta$={p_cap_kpa:.1f}'
    ax.text(info_x, info_y, pressure_text, ha='left', va='center', fontsize=7, color='#666',
            bbox=dict(boxstyle='round,pad=0.1', facecolor='#f8f9fa', edgecolor='#ddd', alpha=0.9, lw=0.5))

    # ==========================================================================
    # STATUS BADGE (compact)
    # ==========================================================================
    if burst:
        status = "OPEN"
        status_color = '#27ae60'
    else:
        status = "CLOSED"
        status_color = '#9b59b6'

    ax.text(x_c, y_out_bot - 0.08, status, ha='center', va='top', fontsize=10, fontweight='bold',
            color=status_color, bbox=dict(boxstyle='round,pad=0.12', facecolor='white',
                                          alpha=0.95, edgecolor=status_color, lw=1.5))

    ax.set_title(f'Capillary Burst (f = {f_sel:.1f} Hz, f_crit = {f_crit:.1f} Hz)',
                 fontsize=10, fontweight='bold', color=COLORS['text'])


# =============================================================================
# DISC VIEW - MATCHING PNEUMATIC CELL STYLE
# =============================================================================

def plot_disc_view(ax, model, idx, metering_data=None):
    """Draw top-down disc view with capillary burst valve and dynamic volumes."""
    ax.clear()
    
    f_sel = model['freqs'][idx]
    burst = model['burst_arr'][idx] > 0.5
    
    if metering_data is None:
        omega = 2 * np.pi * f_sel
        metering_data = simulate_metering_dynamics(model, omega)
    
    scale = 1000  # m to mm
    disc_radius = R_DISC_TOTAL * scale
    
    r_inlet_mm = model['r_inlet'] * scale
    r_constriction_mm = model['r_constriction'] * scale
    inlet_width_mm = model['inlet_width'] * scale
    r_outlet_mm = r_constriction_mm + 8
    
    # Dynamic volume calculation
    A_inlet = model['A_inlet']
    if burst:
        V_inlet = metering_data['residual_volume']
        V_outlet = metering_data['metered_volume']
    else:
        V_inlet = model['liquid_volume']
        V_outlet = 0.0
    
    h_inlet_mm = (V_inlet / A_inlet) * scale if A_inlet > 0 else 0
    r_rear_mm = r_constriction_mm - h_inlet_mm
    r_rear_mm = max(r_rear_mm, r_inlet_mm)
    
    theta_center = np.deg2rad(60)
    cos_c, sin_c = np.cos(theta_center), np.sin(theta_center)
    half_width = inlet_width_mm / 2
    half_constr = max(model['constriction_diameter'] * scale / 2, 0.8)
    perp_x, perp_y = -sin_c, cos_c
    
    # Disc background
    ax.add_patch(plt.Circle((0, 0), disc_radius, color=COLORS['disc'], zorder=0))
    ax.add_patch(plt.Circle((0, 0), R_DISC_IN * scale, color='white', zorder=1))
    
    def fill_region(r_in, r_out, hw, color, alpha=0.9):
        verts = [(r_in*cos_c - hw*perp_x, r_in*sin_c - hw*perp_y),
                 (r_in*cos_c + hw*perp_x, r_in*sin_c + hw*perp_y),
                 (r_out*cos_c + hw*perp_x, r_out*sin_c + hw*perp_y),
                 (r_out*cos_c - hw*perp_x, r_out*sin_c - hw*perp_y)]
        ax.add_patch(patches.Polygon(verts, facecolor=color, edgecolor='none', alpha=alpha, zorder=2))
    
    # Outlet region
    fill_region(r_constriction_mm, r_outlet_mm, half_width, COLORS['outlet'], 0.5)
    
    if burst and V_outlet > 0:
        h_out_mm = (V_outlet / A_inlet) * scale
        fill_region(r_constriction_mm, min(r_constriction_mm + h_out_mm, r_outlet_mm), 
                   half_width, COLORS['metered'], 0.7)
    
    # Inlet liquid (dynamic)
    if V_inlet > 0:
        fill_region(r_rear_mm, r_constriction_mm, half_width, 
                   COLORS['residual'] if burst else COLORS['liquid'], 0.7)
    
    # Walls
    for p1, p2, col, w in [
        ((r_inlet_mm, -half_width), (r_constriction_mm, -half_width), COLORS['wall'], 1.5),
        ((r_inlet_mm, half_width), (r_constriction_mm, half_width), COLORS['wall'], 1.5),
        ((r_constriction_mm, -half_constr), (r_constriction_mm+2, -half_constr), COLORS['constriction'], 2),
        ((r_constriction_mm, half_constr), (r_constriction_mm+2, half_constr), COLORS['constriction'], 2),
    ]:
        pt1 = (p1[0]*cos_c + p1[1]*perp_x, p1[0]*sin_c + p1[1]*perp_y)
        pt2 = (p2[0]*cos_c + p2[1]*perp_x, p2[0]*sin_c + p2[1]*perp_y)
        ax.plot([pt1[0], pt2[0]], [pt1[1], pt2[1]], color=col, lw=w, zorder=5)
    
    # State label with volume
    vol_str = f'{V_inlet*1e9:.2f} nL'
    if burst:
        ax.text(0, -disc_radius+5, f'BURST\n{vol_str} residual', ha='center', va='bottom',
                fontsize=10, fontweight='bold', color=COLORS['metered'])
    else:
        ax.text(0, -disc_radius+5, f'RETAIN\n{vol_str}', ha='center', va='bottom',
                fontsize=10, fontweight='bold', color=COLORS['liquid'])
    
    # Rotation arrow
    arrow_r = disc_radius - 5
    theta_arr = np.linspace(np.deg2rad(200), np.deg2rad(250), 30)
    ax.plot(arrow_r * np.cos(theta_arr), arrow_r * np.sin(theta_arr), color='#555', lw=1.5)
    ax.text(arrow_r * np.cos(np.deg2rad(225)) - 5, arrow_r * np.sin(np.deg2rad(225)), 
            r'$\omega$', fontsize=11, fontweight='bold', color='#555')
    
    ax.set_xlim(-disc_radius-5, disc_radius+5)
    ax.set_ylim(-disc_radius-8, disc_radius+5)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(f'Disc View  |  f = {f_sel:.1f} Hz', fontsize=11, fontweight='bold', color=COLORS['text'])


# =============================================================================
# PRESSURE PLOT
# =============================================================================

def plot_pressures(ax, model, idx):
    """Plot pressure vs frequency."""
    ax.clear()
    freqs = model['freqs']
    p_cf = model['p_cf_arr'] / 1000
    p_cap = model['p_cap_arr'] / 1000
    f_crit = model['f_crit']
    f_sel = model['freqs'][idx]
    
    ax.fill_between(freqs, 0, p_cf, alpha=0.3, color=COLORS['cf_arrow'], label=r'$p_\omega$')
    ax.fill_between(freqs, 0, p_cap, alpha=0.3, color=COLORS['cap_arrow'], label=r'$p_\Theta$')
    ax.plot(freqs, p_cf, color=COLORS['cf_arrow'], lw=2)
    ax.plot(freqs, p_cap, color=COLORS['cap_arrow'], lw=2, ls='--')
    
    if not np.isnan(f_crit):
        ax.axvline(f_crit, color='#333', ls=':', lw=1.5)
        ax.plot(f_crit, model['p_cap_barrier']/1000, 'ko', ms=8, zorder=5)
        ax.annotate(f'f_crit = {f_crit:.1f} Hz', xy=(f_crit, model['p_cap_barrier']/1000),
                   xytext=(f_crit+5, model['p_cap_barrier']/1000+0.2), fontsize=9,
                   arrowprops=dict(arrowstyle='->', color='#333'))
    
    ax.axvline(f_sel, color=COLORS['liquid'], lw=2, alpha=0.7)
    ax.plot(f_sel, p_cf[idx], 'o', color=COLORS['cf_arrow'], ms=8, zorder=10)
    
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Pressure (kPa)')
    ax.set_title('Pressure Balance', fontsize=11, fontweight='bold', color=COLORS['text'])
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)


# =============================================================================
# METERING PLOT
# =============================================================================

def plot_metering(ax, model, idx, metering_data=None):
    """Plot metering volumes over time."""
    ax.clear()
    f_sel = model['freqs'][idx]
    
    if metering_data is None:
        metering_data = simulate_metering_dynamics(model, 2*np.pi*f_sel)
    
    time = metering_data['time'] * 1000
    V_in = metering_data['V_inlet'] * 1e9
    V_out = metering_data['V_outlet'] * 1e9
    
    ax.fill_between(time, 0, V_in, alpha=0.7, color=COLORS['residual'], label='Inlet')
    ax.fill_between(time, 0, V_out, alpha=0.7, color=COLORS['metered'], label='Outlet')
    ax.plot(time, V_in, color=COLORS['residual'], lw=2)
    ax.plot(time, V_out, color=COLORS['metered'], lw=2)
    
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Volume (nL)')
    ax.set_title('Metering Dynamics', fontsize=11, fontweight='bold', color=COLORS['text'])
    ax.legend(loc='right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    eff = metering_data['metering_efficiency'] * 100
    ax.text(0.98, 0.02, f'Eff: {eff:.1f}%', transform=ax.transAxes, ha='right', va='bottom',
            fontsize=9, fontweight='bold', color=COLORS['metered'] if eff > 90 else COLORS['residual'])


# =============================================================================
# PARAMETERS PANEL
# =============================================================================

def plot_parameters(ax, model):
    """Display parameters panel."""
    ax.clear()
    ax.axis('off')
    
    params = [
        ('DISC GEOMETRY', ''),
        ('  R_min (inner)', f"{R_DISC_IN*1000:.1f} mm"),
        ('  R_max (outer)', f"{R_DISC_OUT*1000:.1f} mm"),
        ('', ''),
        ('VALVE GEOMETRY', ''),
        ('  r₀ (inlet)', f"{model['r_inlet']*1000:.1f} mm"),
        ('  R (constriction)', f"{model['r_constriction']*1000:.1f} mm"),
        ('  A (width)', f"{model['inlet_width']*1e6:.0f} µm"),
        ('  D (diameter)', f"{model['constriction_diameter']*1e6:.0f} µm"),
        ('  Θ (contact angle)', f"{model['contact_angle']:.0f}°"),
        ('', ''),
        ('LIQUID VOLUME', ''),
        ('  U₀ (total)', f"{model['liquid_volume']*1e9:.2f} nL"),
        ('  A₀ (cross-sec)', f"{model['A_inlet']*1e6:.3f} mm²"),
        ('  Δr (= U₀/A₀)', f"{model['delta_r']*1000:.2f} mm"),
        ('  r̄ (mean radius)', f"{model['r_mean']*1000:.2f} mm"),
        ('', ''),
        ('CRITICAL VALUES', ''),
        ('  Ω_Θ/2π (f_crit)', f"{model['f_crit']:.1f} Hz" if not np.isnan(model['f_crit']) else "N/A"),
        ('  p_Θ (barrier)', f"{model['p_cap_barrier']:.0f} Pa"),
    ]
    
    y = 0.98
    for name, val in params:
        if val == '':
            ax.text(0.05, y, name, fontsize=9, fontweight='bold', transform=ax.transAxes, va='top',
                    color=COLORS['text'])
        else:
            ax.text(0.05, y, name, fontsize=8, transform=ax.transAxes, va='top')
            ax.text(0.65, y, val, fontsize=8, transform=ax.transAxes, va='top', fontweight='bold')
        y -= 0.045
    
    ax.set_title('Parameters', fontsize=11, fontweight='bold', color=COLORS['text'])


# =============================================================================
# SEQUENCE VIEW - Shows valve state transitions
# =============================================================================

def plot_sequence(ax, model):
    """
    Draw multi-panel sequence showing valve states at different frequencies.
    Shows the transition from RETAIN (low f) to BURST (high f).
    HIGH-PASS valve: Opens ABOVE f_crit.
    """
    ax.clear()
    ax.axis('off')

    f_crit = model['f_crit']

    # Three clear states: RETAIN, THRESHOLD, BURST
    sequence_data = [
        {'f': 5.0, 'state': 'RETAIN', 'desc': 'Centrifugal <\nCapillary barrier', 'color': '#9b59b6'},
        {'f': f_crit, 'state': 'THRESHOLD', 'desc': f'f = {f_crit:.1f} Hz\nBalance point', 'color': '#f39c12'},
        {'f': f_crit + 10.0, 'state': 'BURST', 'desc': 'Centrifugal >\nCapillary barrier', 'color': '#27ae60'},
    ]

    n_panels = len(sequence_data)

    # Panel dimensions
    panel_width = 0.28
    panel_height = 0.70
    spacing = 0.04
    total_width = n_panels * panel_width + (n_panels - 1) * spacing
    start_x = (1 - total_width) / 2

    for i, data in enumerate(sequence_data):
        f_seq = data['f']
        state = data['state']
        desc = data['desc']
        color = data['color']

        # Panel position
        px = start_x + i * (panel_width + spacing)
        py = 0.18

        # Draw panel background with state color
        rect = patches.FancyBboxPatch((px, py), panel_width, panel_height,
                                       boxstyle="round,pad=0.02",
                                       facecolor='#fafafa', edgecolor=color,
                                       linewidth=3, zorder=1)
        ax.add_patch(rect)

        # State badge at top of panel
        badge_y = py + panel_height - 0.08
        badge = patches.FancyBboxPatch((px + 0.02, badge_y), panel_width - 0.04, 0.06,
                                        boxstyle="round,pad=0.01",
                                        facecolor=color, edgecolor='none', zorder=2)
        ax.add_patch(badge)
        ax.text(px + panel_width/2, badge_y + 0.03, state,
                ha='center', va='center', fontsize=11, fontweight='bold', color='white', zorder=3)

        # Draw mini schematic
        cx = px + panel_width / 2
        cy = py + panel_height / 2 - 0.02
        scale = 0.22

        # Schematic elements
        ch_w = 0.8 * scale
        ch_h = 1.0 * scale
        constr_w = 0.25 * scale
        constr_h = 0.15 * scale
        outlet_h = 0.3 * scale

        # Determine fill levels based on state
        is_burst = (state == 'BURST')
        if is_burst:
            inlet_fill = 0.3  # Mostly drained
            outlet_fill = 0.7  # Filling
        else:
            inlet_fill = 0.8  # Retained
            outlet_fill = 0.0  # Empty

        # Y positions
        inlet_bottom = cy
        inlet_top = cy + ch_h
        constr_y = inlet_bottom
        outlet_bottom = inlet_bottom - constr_h - outlet_h
        outlet_top = constr_y - constr_h

        # Left/right edges
        ch_left = cx - ch_w/2
        ch_right = cx + ch_w/2
        constr_left = cx - constr_w/2
        constr_right = cx + constr_w/2

        # Draw inlet chamber
        inlet_liq_height = ch_h * inlet_fill
        ax.fill([ch_left, ch_right, ch_right, ch_left],
                [inlet_bottom, inlet_bottom, inlet_bottom + inlet_liq_height, inlet_bottom + inlet_liq_height],
                color=COLORS['liquid'], alpha=0.9, zorder=2)
        ax.fill([ch_left, ch_right, ch_right, ch_left],
                [inlet_bottom + inlet_liq_height, inlet_bottom + inlet_liq_height, inlet_top, inlet_top],
                color=COLORS['headspace'], alpha=0.5, zorder=2)
        ax.plot([ch_left, ch_left, ch_right, ch_right],
                [inlet_top, inlet_bottom, inlet_bottom, inlet_top],
                color=COLORS['wall'], lw=1.8, zorder=3)

        # Draw constriction (red - hydrophobic)
        ax.fill([constr_left, constr_right, constr_right, constr_left],
                [constr_y - constr_h, constr_y - constr_h, constr_y, constr_y],
                color=COLORS['constriction'] if is_burst else COLORS['constriction'],
                alpha=0.8 if is_burst else 0.6, zorder=2)
        ax.plot([ch_left, constr_left], [constr_y, constr_y], color=COLORS['constriction'], lw=2, zorder=3)
        ax.plot([ch_right, constr_right], [constr_y, constr_y], color=COLORS['constriction'], lw=2, zorder=3)
        ax.plot([constr_left, constr_left], [constr_y, constr_y - constr_h], color=COLORS['constriction'], lw=2, zorder=3)
        ax.plot([constr_right, constr_right], [constr_y, constr_y - constr_h], color=COLORS['constriction'], lw=2, zorder=3)

        # Draw outlet chamber
        outlet_liq_height = outlet_h * outlet_fill
        ax.fill([ch_left, ch_right, ch_right, ch_left],
                [outlet_bottom, outlet_bottom, outlet_bottom + outlet_liq_height, outlet_bottom + outlet_liq_height],
                color=COLORS['metered'], alpha=0.8, zorder=2)
        ax.fill([ch_left, ch_right, ch_right, ch_left],
                [outlet_bottom + outlet_liq_height, outlet_bottom + outlet_liq_height, outlet_top, outlet_top],
                color=COLORS['outlet'], alpha=0.5, zorder=2)
        ax.plot([ch_left, ch_left, ch_right, ch_right],
                [outlet_top, outlet_bottom, outlet_bottom, outlet_top],
                color=COLORS['wall'], lw=1.8, zorder=3)
        ax.plot([constr_left, ch_left], [constr_y - constr_h, constr_y - constr_h],
                color=COLORS['constriction'], lw=2, zorder=3)
        ax.plot([constr_right, ch_right], [constr_y - constr_h, constr_y - constr_h],
                color=COLORS['constriction'], lw=2, zorder=3)

        # Flow arrow (when bursting)
        if is_burst:
            ax.annotate('', xy=(cx, outlet_top + 0.01),
                        xytext=(cx, inlet_bottom + inlet_liq_height * 0.5),
                        arrowprops=dict(arrowstyle='->', color='white', lw=2,
                                       mutation_scale=12))

        # Description text below schematic
        ax.text(px + panel_width/2, py + 0.06, desc,
                ha='center', va='center', fontsize=9, color='#555',
                linespacing=1.1)

        # Frequency label at very bottom
        ax.text(px + panel_width/2, py + 0.01, f'f = {f_seq:.1f} Hz',
                ha='center', va='bottom', fontsize=10, fontweight='bold', color=color)

        # Arrow between panels
        if i < n_panels - 1:
            arrow_x = px + panel_width + spacing/2
            ax.annotate('', xy=(arrow_x + 0.025, py + panel_height/2),
                        xytext=(arrow_x - 0.025, py + panel_height/2),
                        arrowprops=dict(arrowstyle='->', color='#aaa', lw=2.5,
                                       mutation_scale=15))
            ax.text(arrow_x, py + panel_height/2 + 0.06, 'f +',
                    ha='center', va='bottom', fontsize=8, color='#888', fontweight='bold')

    # Title
    ax.text(0.5, 0.97, 'HIGH-PASS Valve: State Sequence',
            ha='center', va='top', fontsize=13, fontweight='bold', color=COLORS['text'])

    # Explanation bar
    ax.text(0.5, 0.91, 'As spin frequency increases: RETAIN (closed) --> THRESHOLD --> BURST (open)',
            ha='center', va='top', fontsize=10, color='#666',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0f4f8', edgecolor='#ddd', alpha=0.9))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


# =============================================================================
# INTERACTIVE APPLICATION
# =============================================================================

class InteractiveSimulation:
    def __init__(self):
        # Default parameters - based on Table 2 / paper values
        self.r_inlet = 0.025        # 25 mm
        self.r_constriction = 0.030 # 30 mm
        self.inlet_width = 500e-6   # 500 µm
        self.constriction_diameter = 200e-6  # 200 µm
        self.contact_angle = 120.0  # degrees (hydrophobic)

        # Calculate maximum volume that fits in chamber
        # V_max = A₀ × (r_constriction - r_inlet)
        self.A_inlet = self.inlet_width * CHANNEL_DEPTH
        self.H_chamber = self.r_constriction - self.r_inlet  # 5 mm
        self.V_max = self.A_inlet * self.H_chamber  # = 5e-7 * 5e-3 = 2.5e-9 m³ = 2.5 nL
        
        # Default volume: 80% of maximum
        self.liquid_volume = 0.8 * self.V_max  # 2.0 nL
        
        self.graph_options = ['Schematic', 'Sequence', 'Disc View', 'Pressures', 'Metering', 'Parameters']
        self.graph_states = {'Schematic': True, 'Sequence': False, 'Pressures': True, 'Disc View': False,  # Disc View shelved
                             'Metering': False, 'Parameters': False}
        
        self.param_options = ['Θ (Contact)', 'D (Diameter)', 'R (Position)', 'U₀ (Volume)']
        self.param_states = {opt: False for opt in self.param_options}
        
        self.fig = plt.figure(figsize=(14, 9))
        self.fig.patch.set_facecolor('white')
        
        self.axes = {}
        self.slider_axes = {}
        self.sliders = {}
        
        # Graph checkbox panel
        self.ax_graph = plt.axes([0.01, 0.50, 0.09, 0.38])
        self.ax_graph.set_title('Graphs', fontsize=9, fontweight='bold')
        self.graph_check = CheckButtons(self.ax_graph, self.graph_options,
                                        [self.graph_states.get(o, False) for o in self.graph_options])

        # Parameter checkbox panel
        self.ax_param = plt.axes([0.01, 0.28, 0.09, 0.18])
        self.ax_param.set_title('Parameters', fontsize=9, fontweight='bold')
        self.param_check = CheckButtons(self.ax_param, self.param_options,
                                        [self.param_states[o] for o in self.param_options])

        # SPIN button
        self.ax_spin = plt.axes([0.01, 0.20, 0.09, 0.05])
        self.btn_spin = Button(self.ax_spin, 'SPIN', color='#27ae60', hovercolor='#2ecc71')
        self.btn_spin.label.set_fontweight('bold')
        self.btn_spin.label.set_color('white')

        # Cycle counter display
        self.ax_cycle = plt.axes([0.01, 0.14, 0.09, 0.04])
        self.ax_cycle.axis('off')
        self.cycle_text = self.ax_cycle.text(0.5, 0.5, 'Cycle: 0', ha='center', va='center',
                                              fontsize=9, fontweight='bold', color='#2c3e50')

        # Phase display
        self.ax_phase = plt.axes([0.01, 0.09, 0.09, 0.04])
        self.ax_phase.axis('off')
        self.phase_text = self.ax_phase.text(0.5, 0.5, 'IDLE', ha='center', va='center',
                                              fontsize=8, color='#666')

        # Spin state
        self.spin_state = {'running': False, 'cycle': 0, 'phase': 0}

        # Frequency slider (always visible)
        self.ax_freq = plt.axes([0.15, 0.05, 0.75, 0.025])
        self.freq_slider = Slider(self.ax_freq, 'f (Hz)', 0, 60, valinit=12, color=COLORS['liquid'])

        self._create_param_sliders()
        
        self.graph_check.on_clicked(self._on_graph)
        self.param_check.on_clicked(self._on_param)
        self.freq_slider.on_changed(self._update)
        for s in self.sliders.values():
            s.on_changed(self._update)

        # SPIN animation setup (HIGH-PASS: CLOSED at low f, OPEN at high f)
        # Animation shows: Start low (RETAIN) -> Spin up (BURSTING) -> High (BURST) -> Spin down (RETAINING)
        self.spin_phases = [
            {'name': 'RETAIN', 'f_start': 5.0, 'f_end': 5.0, 'steps': 15, 'color': '#9b59b6'},
            {'name': 'BURSTING', 'f_start': 5.0, 'f_end': 35.0, 'steps': 25, 'color': '#f39c12'},
            {'name': 'BURST', 'f_start': 35.0, 'f_end': 35.0, 'steps': 20, 'color': '#27ae60'},
            {'name': 'SLOWING', 'f_start': 35.0, 'f_end': 5.0, 'steps': 25, 'color': '#3498db'},
        ]
        self.total_steps = sum(p['steps'] for p in self.spin_phases)

        # Create animation object (paused initially)
        self.anim = FuncAnimation(self.fig, self._animate_frame, frames=range(self.total_steps * 100),
                                   interval=50, repeat=True, cache_frame_data=False)
        self.anim.pause()

        self.btn_spin.on_clicked(self._on_spin_click)

        self.fig.suptitle('Capillary Burst Valve - Digital Twin (HIGH-PASS)', fontsize=14,
                          fontweight='bold', color=COLORS['text'])
        self._update()
    
    def _create_param_sliders(self):
        """Create parameter sliders with sensible ranges."""
        # Volume range: 0.1 to V_max (in nL)
        V_max_nL = self.V_max * 1e9  # Convert to nL
        V_init_nL = self.liquid_volume * 1e9
        
        specs = {
            'Θ (Contact)': ('Θ (°)', 95, 150, self.contact_angle),
            'D (Diameter)': ('D (µm)', 100, 500, self.constriction_diameter*1e6),
            'R (Position)': ('R (mm)', 20, 50, self.r_constriction*1000),
            # Volume slider with sensible microfluidic range
            'U₀ (Volume)': ('U₀ (nL)', 0.1, max(V_max_nL, 3.0), V_init_nL),
        }
        y = 0.12
        for name, (lbl, vmin, vmax, vinit) in specs.items():
            ax = plt.axes([0.15, y, 0.30, 0.02])
            ax.set_visible(False)
            self.slider_axes[name] = ax
            self.sliders[name] = Slider(ax, lbl, vmin, vmax, valinit=vinit, color='#bdc3c7')
            y += 0.035
    
    def _on_graph(self, label):
        self.graph_states[label] = not self.graph_states.get(label, False)
        self._update()
    
    def _on_param(self, label):
        self.param_states[label] = not self.param_states[label]
        self.slider_axes[label].set_visible(self.param_states[label])
        self._update()
    
    def _update(self, val=None):
        for ax in self.axes.values():
            ax.remove()
        self.axes.clear()
        
        # Get current parameter values
        ca = self.sliders['Θ (Contact)'].val if self.param_states['Θ (Contact)'] else self.contact_angle
        d = self.sliders['D (Diameter)'].val*1e-6 if self.param_states['D (Diameter)'] else self.constriction_diameter
        r = self.sliders['R (Position)'].val*1e-3 if self.param_states['R (Position)'] else self.r_constriction
        v = self.sliders['U₀ (Volume)'].val*1e-9 if self.param_states['U₀ (Volume)'] else self.liquid_volume
        
        # Compute model
        model = compute_model(self.r_inlet, r, self.inlet_width, d, ca, v)
        f = self.freq_slider.val
        mdata = simulate_metering_dynamics(model, 2*np.pi*f)
        
        active = [o for o in self.graph_options if self.graph_states.get(o, False)]
        n = len(active)
        if n == 0:
            self.fig.canvas.draw_idle()
            return
        
        rows, cols = (1, 1) if n == 1 else (1, 2) if n == 2 else (2, 2) if n <= 4 else (2, 3)
        
        left, right, top = 0.12, 0.02, 0.08
        n_sl = sum(self.param_states.values())
        bot = 0.12 + n_sl * 0.04
        pw = (1 - left - right) / cols - 0.02
        ph = (1 - top - bot) / rows - 0.05
        
        idx = int(np.argmin(np.abs(model['freqs'] - f)))
        
        funcs = {
            'Schematic': lambda ax: plot_schematic(ax, model, idx, mdata),
            'Sequence': lambda ax: plot_sequence(ax, model),
            'Disc View': lambda ax: plot_disc_view(ax, model, idx, mdata),
            'Pressures': lambda ax: plot_pressures(ax, model, idx),
            'Metering': lambda ax: plot_metering(ax, model, idx, mdata),
            'Parameters': lambda ax: plot_parameters(ax, model),
        }
        
        for i, name in enumerate(active):
            row, col = i // cols, i % cols
            x = left + col * (pw + 0.03)
            y = 1 - top - (row + 1) * (ph + 0.05) + 0.02
            ax = self.fig.add_axes([x, y, pw, ph])
            self.axes[name] = ax
            funcs[name](ax)
        
        self.fig.canvas.draw_idle()

    def _animate_frame(self, frame_num):
        """Animation function called by FuncAnimation."""
        if not self.spin_state['running']:
            return

        frame = frame_num % self.total_steps

        # Find which phase we're in
        step_count = 0
        current_phase = None
        phase_progress = 0
        for i, phase in enumerate(self.spin_phases):
            if step_count + phase['steps'] > frame:
                current_phase = phase
                phase_progress = (frame - step_count) / phase['steps']
                self.spin_state['phase'] = i
                break
            step_count += phase['steps']

        if current_phase is None:
            current_phase = self.spin_phases[-1]
            phase_progress = 1.0

        # Calculate frequency for this frame
        f = current_phase['f_start'] + phase_progress * (current_phase['f_end'] - current_phase['f_start'])
        self.freq_slider.set_val(f)

        # Update phase display
        self.phase_text.set_text(current_phase['name'])
        self.phase_text.set_color(current_phase['color'])

        # Check if cycle completed
        if frame == self.total_steps - 1:
            self.spin_state['cycle'] += 1
            self.cycle_text.set_text(f"Cycle: {self.spin_state['cycle']}")

    def _on_spin_click(self, event):
        """Handle SPIN button click."""
        if self.spin_state['running']:
            # Stop animation
            self.spin_state['running'] = False
            self.anim.pause()
            self.btn_spin.label.set_text('SPIN')
            self.btn_spin.color = '#27ae60'
            self.phase_text.set_text('IDLE')
            self.phase_text.set_color('#666')
        else:
            # Start animation
            self.spin_state['running'] = True
            self.btn_spin.label.set_text('STOP')
            self.btn_spin.color = '#e74c3c'
            self.anim.resume()
        self.fig.canvas.draw_idle()

    def show(self):
        plt.show()


def main():
    # Physics verification printout
    print("=" * 70)
    print("Capillary Burst Valve - Digital Twin (HIGH-PASS)")
    print("Based on Ducree 2021, Eq. 12")
    print("=" * 70)

    # Default parameters for verification
    r_inlet = 0.025        # 25 mm
    r_constriction = 0.030 # 30 mm
    inlet_width = 500e-6   # 500 um
    constriction_diameter = 200e-6  # 200 um
    contact_angle = 120.0  # degrees (hydrophobic)
    depth = CHANNEL_DEPTH  # 1 mm

    # Calculate geometry
    A_inlet = inlet_width * depth
    H_chamber = r_constriction - r_inlet
    V_max = A_inlet * H_chamber
    liquid_volume = 0.8 * V_max

    h_liquid = liquid_volume / A_inlet
    r_front = r_constriction
    r_rear = r_constriction - h_liquid
    r_mean = 0.5 * (r_front + r_rear)
    delta_r = r_front - r_rear

    # Calculate pressures
    theta_rad = np.deg2rad(contact_angle)
    p_cap = (4.0 * SIGMA / constriction_diameter) * np.cos(theta_rad)
    p_cap_barrier = abs(p_cap)

    # Critical frequency (Eq. 12)
    numerator = -4.0 * SIGMA * np.cos(theta_rad)
    denominator = RHO * r_mean * delta_r * constriction_diameter
    omega_crit = np.sqrt(numerator / denominator)
    f_crit = omega_crit / (2 * np.pi)

    print(f"\nGeometry:")
    print(f"  r_inlet     = {r_inlet*1000:.1f} mm")
    print(f"  R (constr.) = {r_constriction*1000:.1f} mm")
    print(f"  D (diam.)   = {constriction_diameter*1e6:.0f} um")
    print(f"  theta       = {contact_angle:.0f} deg (hydrophobic)")

    print(f"\nLiquid:")
    print(f"  U_0         = {liquid_volume*1e9:.2f} nL")
    print(f"  h_liquid    = {h_liquid*1000:.2f} mm")
    print(f"  r_mean      = {r_mean*1000:.2f} mm")
    print(f"  delta_r     = {delta_r*1000:.2f} mm")

    print(f"\nPhysics (Eq. 12):")
    print(f"  cos(theta)  = {np.cos(theta_rad):.3f}")
    print(f"  p_cap       = {p_cap:.1f} Pa (negative = barrier)")
    print(f"  |p_cap|     = {p_cap_barrier:.1f} Pa")
    print(f"  Omega_crit  = {omega_crit:.2f} rad/s")
    print(f"  f_crit      = {f_crit:.2f} Hz")

    print(f"\nBehavior:")
    print(f"  f < {f_crit:.1f} Hz  -->  RETAIN (closed)")
    print(f"  f > {f_crit:.1f} Hz  -->  BURST (open)")
    print("=" * 70)
    print()

    InteractiveSimulation().show()


if __name__ == '__main__':
    main()
