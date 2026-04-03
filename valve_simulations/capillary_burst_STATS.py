"""
Capillary Burst Valve - Interactive with Spinning Disc + STATS PANEL
=====================================================================
HIGH-PASS BEHAVIOR (Eq. 12):
- LOW frequency -> Capillary barrier holds -> CLOSED
- HIGH frequency -> Centrifugal overcomes barrier -> OPEN (BURST)

Based on Ducree 2021, Eq. 12
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, Rectangle
from matplotlib.animation import FuncAnimation
import time

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================
RHO = 1000.0
SIGMA = 0.072
P_ATM = 101325.0  # Atmospheric pressure (Pa)

COLORS = {
    'liquid': '#3498db',
    'headspace': '#f8f9fa',
    'wall': '#2c3e50',
    'gas_light': '#a8e6cf',
    'gas_dark': '#1e8449',
    'hydrophobic': '#e74c3c',
    'crest': '#9b59b6',
    'r0_color': '#e67e22',
    'metered': '#2ecc71',
    'outlet': '#a8e6cf',
    'cap_arrow': '#9b59b6',
    'cf_arrow': '#e74c3c',
}

# =============================================================================
# GEOMETRY
# =============================================================================
R_INLET = 0.025          # m (25 mm)
R_CONSTRICTION = 0.030   # m (30 mm)
INLET_WIDTH = 500e-6     # m (500 um)
CONSTR_DIAMETER = 200e-6 # m (200 um)
CONTACT_ANGLE = 120.0    # degrees (hydrophobic)
DEPTH = 1e-3             # m (1 mm)

# Disc dimensions (CD-sized LOD)
DISC_OUTER_RADIUS = 60.0    # mm (120mm diameter CD)
DISC_INNER_RADIUS = 8.0     # mm (spindle hole)

A_INLET = INLET_WIDTH * DEPTH
H_CHAMBER = R_CONSTRICTION - R_INLET
V_MAX = A_INLET * H_CHAMBER
LIQUID_VOLUME = 0.8 * V_MAX


def calc_geometry_params():
    """Calculate geometry parameters for equations."""
    h_liquid = LIQUID_VOLUME / A_INLET
    r_front = R_CONSTRICTION
    r_rear = R_CONSTRICTION - h_liquid
    r_mean = 0.5 * (r_front + r_rear)
    delta_r = r_front - r_rear
    return h_liquid, r_front, r_rear, r_mean, delta_r


def calc_critical_frequency():
    """Calculate critical burst frequency (Eq. 12)."""
    h_liquid, r_front, r_rear, r_mean, delta_r = calc_geometry_params()

    theta_rad = np.radians(CONTACT_ANGLE)
    numerator = -4.0 * SIGMA * np.cos(theta_rad)
    denominator = RHO * r_mean * delta_r * CONSTR_DIAMETER

    if denominator <= 0 or numerator < 0:
        return float('inf')

    return np.sqrt(numerator / denominator) / (2 * np.pi)


class BurstValveViewer:
    def __init__(self):
        self.current_R = R_CONSTRICTION * 1000  # mm
        self.f_crit = calc_critical_frequency()

        print("=" * 60)
        print("Capillary Burst Valve - HIGH-PASS (Eq. 12)")
        print("=" * 60)
        print(f"f_crit = {self.f_crit:.2f} Hz")
        print("CLOSED below f_crit, OPEN above f_crit")
        print("=" * 60)

        # Create figure with 4 panels (added stats panel)
        self.fig = plt.figure(figsize=(18, 9))
        gs = GridSpec(2, 3, width_ratios=[1.2, 1, 0.9], height_ratios=[1, 1], wspace=0.22, hspace=0.25)

        self.ax_schem = self.fig.add_subplot(gs[:, 0])
        self.ax_disc = self.fig.add_subplot(gs[0, 1])
        self.ax_press = self.fig.add_subplot(gs[1, 1])
        self.ax_stats = self.fig.add_subplot(gs[:, 2])  # NEW: Stats panel

        plt.subplots_adjust(bottom=0.14, top=0.92, left=0.04, right=0.98)

        # Frequency slider
        ax_freq = plt.axes([0.12, 0.055, 0.50, 0.025])
        self.slider = Slider(ax_freq, 'Frequency (Hz)', 0.0, 40.0, valinit=self.f_crit,
                            valstep=0.1, color='#3498db')
        self.slider.on_changed(self.update_freq)

        # R position slider
        ax_R = plt.axes([0.12, 0.02, 0.50, 0.025])
        self.slider_R = Slider(ax_R, 'R (mm)', 20.0, 50.0, valinit=self.current_R,
                              valstep=1.0, color='#e67e22')
        self.slider_R.on_changed(self.update_R)

        # For animation
        self.disc_angle = 0
        self.current_freq = self.f_crit

        # Precompute pressure curves
        self.freqs = np.linspace(0.1, 40, 200)
        self._compute_pressure_curves()

        # Setup continuous disc animation
        self.anim = FuncAnimation(self.fig, self._animate_disc, interval=50, blit=False, cache_frame_data=False)

        # Initial draw
        self.update(self.f_crit)

    def _compute_pressure_curves(self):
        h_liquid, r_front, r_rear, r_mean, delta_r = calc_geometry_params()

        theta_rad = np.radians(CONTACT_ANGLE)
        self.p_cap = abs((4.0 * SIGMA / CONSTR_DIAMETER) * np.cos(theta_rad))

        omega = 2 * np.pi * self.freqs
        self.p_cf = RHO * omega**2 * r_mean * delta_r

    def update_freq(self, freq):
        self.current_freq = freq
        self._draw_schematic(freq)
        self._draw_pressure_graph(freq)
        self._draw_stats(freq)  # NEW
        self.fig.canvas.draw_idle()

    def update_R(self, R_mm):
        global R_CONSTRICTION, R_INLET
        self.current_R = R_mm
        R_CONSTRICTION = R_mm / 1000.0  # Convert to meters
        R_INLET = R_CONSTRICTION - 0.005  # Keep 5mm offset
        self.f_crit = calc_critical_frequency()
        self._compute_pressure_curves()
        self._draw_schematic(self.current_freq)
        self._draw_pressure_graph(self.current_freq)
        self._draw_stats(self.current_freq)  # NEW
        self.fig.canvas.draw_idle()

    def update(self, freq):
        self.current_freq = freq
        self._draw_schematic(freq)
        self._draw_pressure_graph(freq)
        self._draw_stats(freq)  # NEW
        self.fig.canvas.draw_idle()

    def _animate_disc(self, frame):
        freq = self.current_freq
        rotation_speed = freq * 3
        self.disc_angle = (self.disc_angle + rotation_speed) % 360
        self._draw_disc(freq)
        return []

    def _draw_stats(self, freq):
        """Draw professional physics calculations panel."""
        ax = self.ax_stats
        ax.clear()
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.08, 1)
        ax.axis('off')

        # Get current values
        h_liquid, r_front, r_rear, r_mean, delta_r = calc_geometry_params()
        omega = 2 * np.pi * freq
        theta_rad = np.radians(CONTACT_ANGLE)

        # Calculate pressures
        p_cap = abs((4.0 * SIGMA / CONSTR_DIAMETER) * np.cos(theta_rad))
        p_cf = RHO * omega**2 * r_mean * delta_r

        # Determine state
        is_open = p_cf > p_cap

        # Professional color scheme
        text_dark = '#1a1a2e'
        text_mid = '#4a4a6a'
        line_color = '#c0c0c0'

        # Draw main border - full wrap around all content
        border = Rectangle((0.03, -0.06), 0.94, 1.03, fill=False,
                           edgecolor='#2c3e50', lw=2, zorder=10)
        ax.add_patch(border)

        y = 0.92

        # Title bar
        ax.fill([0.03, 0.97, 0.97, 0.03], [0.92, 0.92, 0.97, 0.97],
                color='#2c3e50', zorder=1)
        ax.text(0.5, 0.945, 'Capillary Burst Physics', ha='center', va='center',
                fontsize=11, fontweight='bold', color='white', zorder=2)

        # Section 1: Capillary Barrier Pressure
        y = 0.86
        ax.text(0.5, y, 'Capillary Barrier Pressure', ha='center', va='top',
                fontsize=10, fontweight='bold', color=text_dark)
        y -= 0.045
        ax.text(0.5, y, '(Hydrophobic Surface)', ha='center', va='top',
                fontsize=8, color=text_mid, fontstyle='italic')
        y -= 0.05
        ax.text(0.5, y, r'$\Delta p_\theta = \frac{4\sigma |\cos\theta|}{D}$',
                ha='center', va='top', fontsize=11, color=text_dark)
        y -= 0.055
        ax.text(0.5, y, f'= {p_cap:.1f} Pa', ha='center', va='top',
                fontsize=12, fontweight='bold', color=text_dark)

        # Divider
        y -= 0.04
        ax.plot([0.1, 0.9], [y, y], color=line_color, lw=1)
        y -= 0.03

        # Section 2: Centrifugal Pressure
        ax.text(0.5, y, 'Centrifugal Pressure', ha='center', va='top',
                fontsize=10, fontweight='bold', color=text_dark)
        y -= 0.05
        ax.text(0.5, y, r'$\Delta p_\omega = \rho \omega^2 \bar{r} \Delta r$',
                ha='center', va='top', fontsize=11, color=text_dark)
        y -= 0.055
        ax.text(0.5, y, f'= {p_cf:.1f} Pa', ha='center', va='top',
                fontsize=12, fontweight='bold', color=text_dark)

        # Divider
        y -= 0.04
        ax.plot([0.1, 0.9], [y, y], color=line_color, lw=1)
        y -= 0.035

        # Section 3: Valve State
        ax.text(0.5, y, 'Valve State', ha='center', va='top',
                fontsize=10, fontweight='bold', color=text_dark)
        y -= 0.045

        if is_open:
            state_text = 'OPEN'
            state_color = '#16653e'
            bg_color = '#e8f5e9'
        else:
            state_text = 'CLOSED'
            state_color = '#922b21'
            bg_color = '#fdecea'

        # Comparison with proper subscripts
        if is_open:
            ax.text(0.5, y, r'$\Delta p_\omega$' + f' ({p_cf:.0f}) > ' + r'$\Delta p_\theta$' + f' ({p_cap:.0f})',
                    ha='center', va='top', fontsize=9, color=text_mid)
        else:
            ax.text(0.5, y, r'$\Delta p_\theta$' + f' ({p_cap:.0f}) > ' + r'$\Delta p_\omega$' + f' ({p_cf:.0f})',
                    ha='center', va='top', fontsize=9, color=text_mid)
        y -= 0.05

        # Status indicator - professional style
        status_box = Rectangle((0.25, y - 0.055), 0.5, 0.055,
                               facecolor=bg_color, edgecolor=state_color, lw=1.5)
        ax.add_patch(status_box)
        ax.text(0.5, y - 0.0275, state_text, ha='center', va='center',
                fontsize=13, fontweight='bold', color=state_color)

        # Divider
        y -= 0.09
        ax.plot([0.1, 0.9], [y, y], color=line_color, lw=1)
        y -= 0.035

        # Section 4: Critical Frequency
        ax.text(0.5, y, 'Critical Frequency', ha='center', va='top',
                fontsize=10, fontweight='bold', color=text_dark)
        y -= 0.05
        ax.text(0.5, y, f'f* = {self.f_crit:.2f} Hz', ha='center', va='top',
                fontsize=12, fontweight='bold', color='#6c3483')

        # Divider
        y -= 0.045
        ax.plot([0.1, 0.9], [y, y], color=line_color, lw=1)
        y -= 0.035

        # Section 5: Geometry Parameters - table style
        ax.text(0.5, y, 'Geometry Parameters', ha='center', va='top',
                fontsize=10, fontweight='bold', color=text_dark)
        y -= 0.05

        # Parameter table - larger font, more spacing, proper subscripts
        params = [
            (r'$R$ = ' + f'{R_CONSTRICTION*1000:.1f} mm', r'$D$ = ' + f'{CONSTR_DIAMETER*1e6:.0f} μm'),
            (r'$\theta$ = ' + f'{CONTACT_ANGLE:.0f}°', r'$\Delta r$ = ' + f'{delta_r*1000:.1f} mm'),
            (r'$\omega$ = ' + f'{omega:.1f} rad/s', r'$f$ = ' + f'{freq:.1f} Hz'),
        ]

        for left, right in params:
            ax.text(0.12, y, left, ha='left', va='top', fontsize=11, color=text_dark)
            ax.text(0.55, y, right, ha='left', va='top', fontsize=11, color=text_dark)
            y -= 0.045

    def _draw_schematic(self, freq):
        ax = self.ax_schem
        ax.clear()

        f_crit = self.f_crit

        # Layout
        ch_w = 0.28
        constr_w = 0.08
        total_height = 1.0

        y_top = total_height
        y_inlet_bot = 0.45
        y_constr_bot = 0.35
        y_outlet_bot = 0.0

        x_left = -ch_w / 2
        x_right = ch_w / 2
        x_constr_left = -constr_w / 2
        x_constr_right = constr_w / 2

        lw = 1.8

        # Fill levels - CONTINUOUS based on frequency
        inlet_chamber_height = y_top - y_inlet_bot
        outlet_chamber_height = y_constr_bot - y_outlet_bot

        # Gradual transition: inlet drops, outlet fills as freq increases past f_crit
        if freq <= f_crit:
            # Below f_crit: inlet full, outlet empty
            burst_progress = 0.0
        else:
            # Above f_crit: gradual transfer
            burst_progress = min((freq - f_crit) / (f_crit * 0.5), 1.0)  # Full transfer at 1.5x f_crit

        inlet_fill_frac = 0.85 - 0.60 * burst_progress  # 0.85 -> 0.25
        outlet_fill_frac = 0.70 * burst_progress  # 0 -> 0.70

        is_burst = burst_progress > 0.1
        is_threshold = (freq >= f_crit * 0.9) and (freq <= f_crit * 1.1)

        h_inlet_liq = inlet_chamber_height * inlet_fill_frac
        h_outlet_liq = outlet_chamber_height * outlet_fill_frac
        y_liq_top = y_inlet_bot + h_inlet_liq

        # Headspace
        if h_inlet_liq < inlet_chamber_height - 0.01:
            ax.fill([x_left, x_right, x_right, x_left],
                    [y_liq_top, y_liq_top, y_top, y_top],
                    color=COLORS['headspace'], zorder=1)

        # Liquid in inlet
        if h_inlet_liq > 0.01:
            liquid_color = COLORS['metered'] if is_burst else COLORS['liquid']
            ax.fill([x_left, x_right, x_right, x_left],
                    [y_inlet_bot, y_inlet_bot, y_liq_top, y_liq_top],
                    color=liquid_color, alpha=0.85, zorder=2)

        # Constriction fill
        if is_burst:
            ax.fill([x_constr_left, x_constr_right, x_constr_right, x_constr_left],
                    [y_constr_bot, y_constr_bot, y_inlet_bot, y_inlet_bot],
                    color=COLORS['metered'], alpha=0.85, zorder=2)
        else:
            ax.fill([x_constr_left, x_constr_right, x_constr_right, x_constr_left],
                    [y_constr_bot, y_constr_bot, y_inlet_bot, y_inlet_bot],
                    color=COLORS['outlet'], alpha=0.5, zorder=1)

        # Outlet
        if h_outlet_liq > 0.01:
            ax.fill([x_left, x_right, x_right, x_left],
                    [y_outlet_bot, y_outlet_bot, y_outlet_bot + h_outlet_liq, y_outlet_bot + h_outlet_liq],
                    color=COLORS['metered'], alpha=0.8, zorder=2)

        if h_outlet_liq < outlet_chamber_height - 0.01:
            ax.fill([x_left, x_right, x_right, x_left],
                    [y_outlet_bot + h_outlet_liq, y_outlet_bot + h_outlet_liq, y_constr_bot, y_constr_bot],
                    color=COLORS['outlet'], alpha=0.5, zorder=1)

        # Walls - inlet
        gap_size = 0.06
        gap_start = -gap_size / 2
        gap_end = gap_size / 2

        ax.plot([x_left, x_left], [y_top, y_inlet_bot], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([x_left, gap_start], [y_top, y_top], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([gap_end, x_right], [y_top, y_top], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([x_right, x_right], [y_top, y_inlet_bot], color=COLORS['wall'], lw=lw, zorder=5)

        # Constriction walls (RED - hydrophobic)
        constr_lw = lw + 1.0
        ax.plot([x_left, x_constr_left], [y_inlet_bot, y_inlet_bot], color=COLORS['hydrophobic'], lw=constr_lw, zorder=5)
        ax.plot([x_right, x_constr_right], [y_inlet_bot, y_inlet_bot], color=COLORS['hydrophobic'], lw=constr_lw, zorder=5)
        ax.plot([x_constr_left, x_constr_left], [y_inlet_bot, y_constr_bot], color=COLORS['hydrophobic'], lw=constr_lw, zorder=5)
        ax.plot([x_constr_right, x_constr_right], [y_inlet_bot, y_constr_bot], color=COLORS['hydrophobic'], lw=constr_lw, zorder=5)
        ax.plot([x_constr_left, x_left], [y_constr_bot, y_constr_bot], color=COLORS['hydrophobic'], lw=constr_lw, zorder=5)
        ax.plot([x_constr_right, x_right], [y_constr_bot, y_constr_bot], color=COLORS['hydrophobic'], lw=constr_lw, zorder=5)

        # Outlet walls
        ax.plot([x_left, x_left], [y_constr_bot, y_outlet_bot], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([x_right, x_right], [y_constr_bot, y_outlet_bot], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([x_left, x_right], [y_outlet_bot, y_outlet_bot], color=COLORS['wall'], lw=lw, zorder=5)

        # Labels
        if h_inlet_liq > 0.15:
            ax.text(0, y_inlet_bot + h_inlet_liq/2, r'$U_0$',
                    ha='center', va='center', fontsize=11, fontweight='bold',
                    color='white' if not is_burst else '#333')

        if is_burst and h_outlet_liq > 0.08:
            ax.text(0, y_outlet_bot + h_outlet_liq/2, r'$V_{out}$',
                    ha='center', va='center', fontsize=10, fontweight='bold', color='white')
        elif not is_burst:
            ax.text(0, (y_outlet_bot + y_constr_bot)/2, r'$V_{out}$',
                    ha='center', va='center', fontsize=9, color='#666', fontstyle='italic')

        if inlet_fill_frac < 0.9:
            ax.text(0, (y_liq_top + y_top)/2, r'$p_0$',
                    ha='center', va='center', fontsize=10, fontweight='bold', color='#555')

        # Hydrophobic label
        ax.text(x_right + 0.08, (y_inlet_bot + y_constr_bot)/2, r'$\theta$=120°',
                ha='left', va='center', fontsize=11, color=COLORS['hydrophobic'],
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                         edgecolor=COLORS['hydrophobic'], alpha=0.95, lw=2))

        # Radial arrow with zigzag
        r_arrow_x = x_left - 0.18
        r_arrow_top = y_top + 0.15
        r_arrow_bot = y_outlet_bot - 0.08

        ax.text(r_arrow_x, r_arrow_top + 0.02, r'$r=0$',
                ha='center', va='bottom', fontsize=12, fontweight='bold', color='#333',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='#333', alpha=0.9, lw=1.5))

        zigzag_top = r_arrow_top - 0.03
        zigzag_bot = r_arrow_top - 0.18
        zw = 0.04

        ax.plot([r_arrow_x, r_arrow_x], [r_arrow_top, zigzag_top], color='#333', lw=2.5)

        zz_step = (zigzag_top - zigzag_bot) / 6
        ax.plot([r_arrow_x, r_arrow_x - zw, r_arrow_x + zw, r_arrow_x - zw, r_arrow_x + zw, r_arrow_x - zw, r_arrow_x],
                [zigzag_top, zigzag_top - zz_step, zigzag_top - 2*zz_step, zigzag_top - 3*zz_step,
                 zigzag_top - 4*zz_step, zigzag_top - 5*zz_step, zigzag_bot],
                color='#333', lw=2.5)

        ax.annotate('', xy=(r_arrow_x, r_arrow_bot), xytext=(r_arrow_x, zigzag_bot),
                    arrowprops=dict(arrowstyle='->', color='#333', lw=2.5, mutation_scale=20))

        ax.text(r_arrow_x, r_arrow_bot - 0.03, r'$r$',
                ha='center', va='top', fontsize=12, fontweight='bold', color='#333')

        # r0 marker
        r0_vis_y = y_liq_top
        ax.plot([r_arrow_x - 0.03, r_arrow_x + 0.03], [r0_vis_y, r0_vis_y],
                color=COLORS['r0_color'], lw=3, zorder=6)
        ax.text(r_arrow_x - 0.06, r0_vis_y, r'$r_0$',
                ha='right', va='center', fontsize=13, fontweight='bold', color=COLORS['r0_color'],
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor=COLORS['r0_color'], alpha=0.9, lw=1.5))

        ax.plot([x_left - 0.01, x_right + 0.01], [r0_vis_y, r0_vis_y],
                color=COLORS['r0_color'], lw=2.5, zorder=10, solid_capstyle='round')

        # R marker
        ax.plot([r_arrow_x - 0.03, r_arrow_x + 0.03], [y_inlet_bot, y_inlet_bot],
                color=COLORS['crest'], lw=3, zorder=6)
        ax.text(r_arrow_x - 0.06, y_inlet_bot, r'$R$',
                ha='right', va='center', fontsize=13, fontweight='bold', color=COLORS['crest'],
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor=COLORS['crest'], alpha=0.9, lw=1.5))

        # Flow arrow
        if is_burst:
            ax.annotate('', xy=(0, y_outlet_bot + h_outlet_liq + 0.03),
                        xytext=(0, y_liq_top - 0.05),
                        arrowprops=dict(arrowstyle='->', color='white', lw=2.5, mutation_scale=15))

        # Status badge
        if is_burst:
            status = "OPEN"
            status_color = '#27ae60'
        elif is_threshold:
            status = "THRESHOLD"
            status_color = '#f39c12'
        else:
            status = "CLOSED"
            status_color = '#e74c3c'

        ax.text(0, y_outlet_bot - 0.12, status,
                ha='center', va='top', fontsize=14, fontweight='bold', color=status_color,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=status_color, lw=2.5))

        ax.set_title(f'Capillary Burst Valve (HIGH-PASS)\nf = {freq:.1f} Hz  |  f_crit = {f_crit:.1f} Hz',
                     fontsize=11, fontweight='bold', color='#2c3e50', pad=10)

        ax.set_xlim(-0.55, 0.55)
        ax.set_ylim(-0.30, y_top + 0.25)
        ax.set_aspect('equal')
        ax.axis('off')

    def _draw_disc(self, freq):
        """Draw spinning disc visualization with accurate dimensions."""
        ax = self.ax_disc
        ax.clear()

        f_crit = self.f_crit
        is_open = freq > f_crit * 1.05

        # Disc parameters - CD-sized LOD
        disc_radius = DISC_OUTER_RADIUS  # 60 mm
        inner_radius = DISC_INNER_RADIUS  # 8 mm

        disc = Circle((0, 0), disc_radius, facecolor='#ecf0f1', edgecolor='#2c3e50', lw=2, zorder=1)
        ax.add_patch(disc)

        center = Circle((0, 0), inner_radius, facecolor='white', edgecolor='#2c3e50', lw=1.5, zorder=2)
        ax.add_patch(center)

        valve_r = self.current_R  # mm (from slider)
        valve_angle_rad = np.radians(self.disc_angle + 90)

        valve_x = valve_r * np.cos(valve_angle_rad)
        valve_y = valve_r * np.sin(valve_angle_rad)

        # Radial line from center to outer edge (thin and crisp)
        line_outer_x = (disc_radius - 2) * np.cos(valve_angle_rad)
        line_outer_y = (disc_radius - 2) * np.sin(valve_angle_rad)
        ax.plot([0, line_outer_x], [0, line_outer_y],
                color='#3498db', lw=1.5, zorder=3, solid_capstyle='butt')

        # Valve marker - SQUARE (moves with R, ~5mm representative size)
        valve_color = '#27ae60' if is_open else '#e74c3c'
        square_size = 6
        square = Rectangle((valve_x - square_size/2, valve_y - square_size/2),
                           square_size, square_size,
                           angle=np.degrees(valve_angle_rad) - 90,
                           facecolor=valve_color, edgecolor='#2c3e50', lw=1,
                           rotation_point='center', zorder=5)
        ax.add_patch(square)

        # R label near valve
        label_offset = 8
        label_x = valve_x + label_offset * np.cos(valve_angle_rad + np.pi/4)
        label_y = valve_y + label_offset * np.sin(valve_angle_rad + np.pi/4)
        ax.text(label_x, label_y, f'R={valve_r:.0f}',
                ha='center', va='center', fontsize=8, color='#2c3e50', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.9, edgecolor='#3498db', lw=0.5))

        if freq > 0.5:
            arrow_r = disc_radius - 8
            start_angle = 200
            arc_span = 50

            theta1 = np.radians(start_angle)
            theta2 = np.radians(start_angle + arc_span)

            arc_angles = np.linspace(theta1, theta2, 20)
            arc_x = arrow_r * np.cos(arc_angles)
            arc_y = arrow_r * np.sin(arc_angles)
            ax.plot(arc_x, arc_y, color='#555', lw=1.5, alpha=0.7, zorder=4)

            ax.annotate('', xy=(arc_x[-1], arc_y[-1]),
                       xytext=(arc_x[-3], arc_y[-3]),
                       arrowprops=dict(arrowstyle='->', color='#555', lw=1.5), zorder=4)

            ax.text(arrow_r * np.cos(np.radians(start_angle + arc_span/2)) - 6,
                   arrow_r * np.sin(np.radians(start_angle + arc_span/2)),
                   r'$\omega$', ha='center', va='center', fontsize=10, fontweight='bold', color='#555')

        # Hz on the side (no number in center)
        ax.text(disc_radius + 5, 0, f'{freq:.1f} Hz', ha='left', va='center',
                fontsize=12, fontweight='bold', color='#2c3e50')

        state_text = 'OPEN' if is_open else ('THRESHOLD' if abs(freq - f_crit) / f_crit < 0.1 else 'CLOSED')
        state_color = '#27ae60' if is_open else ('#f39c12' if state_text == 'THRESHOLD' else '#e74c3c')
        ax.text(0, -disc_radius - 6, state_text, ha='center', va='top',
                fontsize=11, fontweight='bold', color=state_color)

        # Dimension label
        ax.text(disc_radius, -disc_radius - 14, f'{int(disc_radius*2)}mm',
                ha='right', va='top', fontsize=8, color='#999', fontstyle='italic')

        ax.set_xlim(-disc_radius - 8, disc_radius + 22)
        ax.set_ylim(-disc_radius - 18, disc_radius + 8)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title('Disc Top View', fontsize=10, fontweight='bold', color='#2c3e50')

    def _draw_pressure_graph(self, freq):
        ax = self.ax_press
        ax.clear()

        f_crit = self.f_crit
        p0_kpa = P_ATM / 1000  # Atmospheric pressure in kPa

        # Absolute pressures: p = p₀ + Δp
        p_cap_abs_kpa = p0_kpa + self.p_cap / 1000
        p_cf_abs_kpa = p0_kpa + self.p_cf / 1000

        ax.axhline(p_cap_abs_kpa, color=COLORS['cap_arrow'], lw=2.5, label=r'$p_0 + |\Delta p_{\theta}|$ (barrier)')
        ax.plot(self.freqs, p_cf_abs_kpa, color=COLORS['cf_arrow'], lw=2.5, label=r'$p_0 + \Delta p_{\omega}$ (centrifugal)')

        # Atmospheric reference line
        ax.axhline(p0_kpa, color='#888', lw=1, ls='--', alpha=0.5)
        ax.text(0.5, p0_kpa - 0.2, r'$p_0$ = 101.3 kPa', fontsize=8, color='#888')

        ax.axvline(f_crit, color=COLORS['crest'], ls='--', lw=2, alpha=0.8)

        ymin = p0_kpa - 0.5
        ymax = max(p_cap_abs_kpa, p_cf_abs_kpa.max()) + 0.5
        ax.text(f_crit + 0.5, ymax - 0.8, f'$f_{{crit}}$ = {f_crit:.1f} Hz',
                fontsize=10, color=COLORS['crest'], fontweight='bold')

        ax.axvline(freq, color='gray', ls=':', lw=1.5, alpha=0.7)

        ax.plot(freq, p_cap_abs_kpa, 'o', color=COLORS['cap_arrow'], ms=10, zorder=10,
                markeredgecolor='white', markeredgewidth=1.5)

        idx = np.argmin(np.abs(self.freqs - freq))
        p_cf_at_f = p_cf_abs_kpa[idx]
        ax.plot(freq, p_cf_at_f, 'o', color=COLORS['cf_arrow'], ms=10, zorder=10,
                markeredgecolor='white', markeredgewidth=1.5)

        # Region labels - same level, away from line
        label_y = p_cap_abs_kpa + 0.5
        ax.text(f_crit / 2, label_y, 'CLOSED',
                ha='center', va='center', fontsize=12, color=COLORS['cap_arrow'], fontweight='bold')
        ax.text(f_crit + (40 - f_crit) / 2, label_y, 'OPEN',
                ha='center', va='center', fontsize=12, color=COLORS['cf_arrow'], fontweight='bold')

        ax.set_xlabel('Frequency (Hz)', fontsize=11)
        ax.set_ylabel('Absolute Pressure (kPa)', fontsize=11)
        ax.set_title('Pressure Balance (Eq. 12) - HIGH-PASS', fontsize=11, fontweight='bold', color='#2c3e50')
        ax.legend(loc='upper right', fontsize=9)
        ax.set_xlim(0, 40)
        ax.set_ylim(ymin, ymax)

    def show(self):
        plt.show()


def show_with_params(R_inlet=0.025, R_constriction=0.030, w=500e-6,
                     d=1e-3, D=200e-6, theta=120.0, U0=None):
    """Launch viewer with custom parameters (callable from optimizer)."""
    global R_INLET, R_CONSTRICTION, INLET_WIDTH, DEPTH, CONSTR_DIAMETER
    global CONTACT_ANGLE, A_INLET, H_CHAMBER, V_MAX, LIQUID_VOLUME
    R_INLET = R_inlet
    R_CONSTRICTION = R_constriction
    INLET_WIDTH = w
    DEPTH = d
    CONSTR_DIAMETER = D
    CONTACT_ANGLE = theta
    A_INLET = w * d
    H_CHAMBER = R_constriction - R_inlet
    V_MAX = A_INLET * H_CHAMBER
    LIQUID_VOLUME = U0 if U0 is not None else 0.8 * V_MAX
    viewer = BurstValveViewer()
    plt.show()


if __name__ == '__main__':
    viewer = BurstValveViewer()
    viewer.show()
