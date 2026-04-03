"""
Capillary Siphon Valve - Continuous Meniscus with Volume Conservation + STATS PANEL
====================================================================================
Both U_0 level and A_1 meniscus change continuously with frequency.

LOW-PASS BEHAVIOR (Eq. 19):
- LOW frequency -> Capillary dominates -> Meniscus at CREST (valve OPEN)
- HIGH frequency -> Centrifugal dominates -> Meniscus drops (valve CLOSED)

Based on Ducree 2021, Fig. 6b, Eq. 19

Author: Sam (DCU FYP)
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, Wedge, FancyArrowPatch, Rectangle
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
from dataclasses import dataclass
import time

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================
RHO = 1000.0              # kg/m3
SIGMA = 0.072             # N/m
P_ATM = 101325.0          # Atmospheric pressure (Pa)

# =============================================================================
# COLORS
# =============================================================================
COLORS = {
    'liquid': '#3498db',
    'headspace': '#f8f9fa',
    'wall': '#2c3e50',
    'channel': '#e8e8e8',
    'gas_light': '#a8e6cf',
    'gas_dark': '#1e8449',
    'crest': '#9b59b6',
    'meniscus': '#e74c3c',
    'cap_arrow': '#27ae60',
    'cf_arrow': '#e74c3c',
    'r0_color': '#e67e22',
    'hydrophilic': '#00bcd4',
}

# =============================================================================
# GEOMETRY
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


# Disc dimensions (CD-sized LOD)
DISC_OUTER_RADIUS = 60.0    # mm (120mm diameter CD)
DISC_INNER_RADIUS = 8.0     # mm (spindle hole)


# =============================================================================
# PHYSICS
# =============================================================================

def calc_critical_frequency(g, U0):
    """Calculate critical frequency (Eq. 19).

    Physics: Capillary siphon is a LOW-PASS valve.
    - Capillary pressure pulls meniscus UP toward crest (r₁ < r₀)
    - Centrifugal pressure pushes meniscus DOWN to equalize levels
    - At low ω: capillary wins → meniscus at crest → OPEN
    - At high ω: centrifugal wins → meniscus drops → CLOSED

    Δr = r₀ - r₁ (positive when meniscus is raised to crest)
    """
    # r₀ = rear meniscus in inlet, r₁ = front meniscus at crest
    # The key dimension is Z (crest height above channel entrance)
    r0 = g.R                  # Channel entrance (base of siphon)
    r1 = g.R_crest            # Front meniscus at crest (R - Z)

    # Δr = r₀ - r₁ = R - (R - Z) = Z
    delta_r = r0 - r1         # = Z, always positive
    r_bar = 0.5 * (r0 + r1)

    theta_rad = np.radians(g.theta)
    # Capillary pressure = 4σcosθ/D_h (positive for hydrophilic θ < 90°)
    # Centrifugal pressure = ρω²r̄Δr (positive when Δr > 0)
    # At critical: capillary = centrifugal
    numerator = 4 * SIGMA * np.cos(theta_rad)
    denominator = g.D_h * RHO * r_bar * delta_r

    if denominator <= 0:
        return float('inf')

    omega_sq = numerator / denominator
    return np.sqrt(max(0, omega_sq)) / (2 * np.pi)


def calc_meniscus_positions(g, U0, freq, f_crit):
    """
    Calculate both meniscus positions with volume conservation.

    Returns:
        r0: rear meniscus position (in inlet)
        r1: front meniscus position (in A1 channel)
        h_inlet_frac: fractional fill of inlet (0 to 1)
        meniscus_pos: fractional position toward crest (0 to 1)
    """
    # Base calculation (when meniscus at crest)
    U_iso = g.U_iso
    U_available = U0 - U_iso  # Volume available for inlet + A1

    # At low frequency (meniscus at crest), liquid fills:
    # - Inlet partially
    # - A1 channel fully (from R to R_crest)
    U_A1_full = g.A1 * g.Z  # Volume when A1 is full to crest

    # Determine meniscus position based on frequency
    if freq <= 0.1:
        meniscus_pos = 1.0  # At crest
    elif freq <= f_crit:
        meniscus_pos = 1.0  # At crest
    else:
        # Above critical: meniscus drops
        meniscus_pos = (f_crit / freq) ** 2
        meniscus_pos = max(0.0, min(1.0, meniscus_pos))

    # Volume in A1 channel based on meniscus position
    U_in_A1 = meniscus_pos * U_A1_full

    # Remaining volume goes to inlet
    U_in_inlet = U_available - U_in_A1
    U_in_inlet = max(0, U_in_inlet)

    # Calculate inlet height
    h_inlet = U_in_inlet / g.A0
    h_inlet_max = g.R - g.R_crest  # Maximum physical height
    h_inlet = min(h_inlet, h_inlet_max)

    # Calculate radial positions
    r0 = g.R - h_inlet  # Rear meniscus
    r1 = g.R - meniscus_pos * g.Z  # Front meniscus

    # Fractional inlet fill (for visualization)
    h_inlet_frac = h_inlet / h_inlet_max if h_inlet_max > 0 else 0

    return r0, r1, h_inlet_frac, meniscus_pos


# =============================================================================
# VISUALIZATION
# =============================================================================

class ContinuousSiphonViewer:
    def __init__(self, g, U0):
        self.g = g
        self.U0 = U0
        self.f_crit = calc_critical_frequency(g, U0)

        print("=" * 60)
        print("Capillary Siphon - Volume Conservation Model")
        print("=" * 60)
        print(f"f_crit = {self.f_crit:.2f} Hz (Eq. 19)")
        print("Both U_0 and A_1 menisci change with frequency")
        print("=" * 60)

        # Create figure with 4 panels (added stats panel)
        self.fig = plt.figure(figsize=(18, 9))
        gs = GridSpec(2, 3, width_ratios=[1.2, 1, 0.9], height_ratios=[1, 1], wspace=0.22, hspace=0.25)

        self.ax_schem = self.fig.add_subplot(gs[:, 0])  # Schematic takes left column
        self.ax_disc = self.fig.add_subplot(gs[0, 1])   # Disc top right
        self.ax_press = self.fig.add_subplot(gs[1, 1])  # Pressure bottom right
        self.ax_stats = self.fig.add_subplot(gs[:, 2])  # NEW: Stats panel

        # For disc animation
        self.disc_angle = 0
        self.current_freq = self.f_crit
        self.current_R = g.R * 1000  # mm

        # Setup continuous disc animation
        self.anim = FuncAnimation(self.fig, self._animate_disc, interval=50, blit=False, cache_frame_data=False)

        plt.subplots_adjust(bottom=0.14, top=0.92, left=0.04, right=0.98)

        # Frequency slider
        ax_freq = plt.axes([0.12, 0.055, 0.50, 0.025])
        self.slider = Slider(ax_freq, 'Frequency (Hz)', 0.0, 25.0, valinit=self.f_crit,
                            valstep=0.1, color='#3498db')
        self.slider.on_changed(self.update_freq)

        # R position slider
        ax_R = plt.axes([0.12, 0.02, 0.50, 0.025])
        self.slider_R = Slider(ax_R, 'R (mm)', 20.0, 50.0, valinit=self.current_R,
                              valstep=1.0, color='#e67e22')
        self.slider_R.on_changed(self.update_R)

        # Precompute pressure curves
        self.freqs = np.linspace(0.1, 25, 200)
        self._compute_pressure_curves()

        # Initial draw
        self.update(self.f_crit)

    def _compute_pressure_curves(self):
        """Precompute pressure curves for the graph."""
        g = self.g

        # Capillary pressure (constant)
        theta_rad = np.radians(g.theta)
        self.p_cap = 4 * SIGMA * np.cos(theta_rad) / g.D_h

        # Centrifugal pressure vs frequency
        # Use same geometry as critical frequency calculation
        r0 = g.R                  # Channel entrance
        r1 = g.R_crest            # Crest level (R - Z)

        r_bar = 0.5 * (r0 + r1)
        delta_r = r0 - r1         # = Z

        omega = 2 * np.pi * self.freqs
        self.p_cf = RHO * omega**2 * r_bar * delta_r

    def update_freq(self, freq):
        self.current_freq = freq
        self._draw_schematic(freq)
        self._draw_pressure_graph(freq)
        self._draw_stats(freq)  # NEW
        self.fig.canvas.draw_idle()

    def update_R(self, R_mm):
        self.current_R = R_mm
        self.g.R = R_mm / 1000.0  # Convert to meters
        self.f_crit = calc_critical_frequency(self.g, self.U0)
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
        """Animation function for continuous disc rotation."""
        freq = self.current_freq

        # Rotate disc based on frequency (degrees per frame)
        # At 50ms interval, 20 frames per second
        # Scale: freq Hz means freq rotations per second = freq * 360 degrees/sec
        # Per frame: freq * 360 / 20 = freq * 18 degrees
        rotation_speed = freq * 3  # Scale down for visual clarity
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

        g = self.g
        omega = 2 * np.pi * freq
        theta_rad = np.radians(g.theta)

        # Calculate geometry - use same as critical frequency
        r0 = g.R                   # Channel entrance
        r1 = g.R_crest             # Crest level (R - Z)
        r_bar = 0.5 * (r0 + r1)
        delta_r = r0 - r1          # = Z (always positive)

        # Calculate pressures
        # Capillary pulls UP (positive for hydrophilic θ < 90°)
        p_cap = 4 * SIGMA * np.cos(theta_rad) / g.D_h

        # Centrifugal pushes to equalize (opposes capillary when Δr > 0)
        p_cf = RHO * omega**2 * r_bar * delta_r

        # Determine state (LOW-PASS: capillary wins = OPEN)
        is_open = p_cap > p_cf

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
        ax.text(0.5, 0.945, 'Capillary Siphon Physics', ha='center', va='center',
                fontsize=11, fontweight='bold', color='white', zorder=2)

        # Section 1: Capillary Pressure
        y = 0.86
        ax.text(0.5, y, 'Capillary Pressure', ha='center', va='top',
                fontsize=10, fontweight='bold', color=text_dark)
        y -= 0.045
        ax.text(0.5, y, '(Hydrophilic Surface)', ha='center', va='top',
                fontsize=8, color=text_mid, fontstyle='italic')
        y -= 0.05
        ax.text(0.5, y, r'$\Delta p_\theta = \frac{4\sigma \cos\theta}{D_h}$',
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
            ax.text(0.5, y, r'$\Delta p_\theta$' + f' ({p_cap:.0f}) > ' + r'$\Delta p_\omega$' + f' ({p_cf:.0f})',
                    ha='center', va='top', fontsize=9, color=text_mid)
        else:
            ax.text(0.5, y, r'$\Delta p_\omega$' + f' ({p_cf:.0f}) > ' + r'$\Delta p_\theta$' + f' ({p_cap:.0f})',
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
            (r'$R$ = ' + f'{g.R*1000:.1f} mm', r'$Z$ = ' + f'{g.Z*1000:.1f} mm'),
            (r'$\theta$ = ' + f'{g.theta:.0f}°', r'$D_h$ = ' + f'{g.D_h*1e6:.0f} μm'),
            (r'$\omega$ = ' + f'{omega:.1f} rad/s', r'$f$ = ' + f'{freq:.1f} Hz'),
        ]

        for left, right in params:
            ax.text(0.12, y, left, ha='left', va='top', fontsize=11, color=text_dark)
            ax.text(0.55, y, right, ha='left', va='top', fontsize=11, color=text_dark)
            y -= 0.045

    def _draw_schematic(self, freq):
        ax = self.ax_schem
        ax.clear()

        g = self.g
        f_crit = self.f_crit

        # Calculate positions with volume conservation
        r0, r1, h_inlet_frac, meniscus_pos = calc_meniscus_positions(g, self.U0, freq, f_crit)
        is_releasing = (freq < f_crit * 0.95) and (meniscus_pos >= 0.95)

        # =====================================================================
        # LAYOUT
        # =====================================================================
        left_width = 0.28
        right_width = 0.20
        iso_height = 0.08
        gap = 0.40
        total_height = 1.0
        right_vis_height = total_height * 0.85

        left_x = -gap/2 - left_width
        right_x = gap/2

        lw = 1.8

        # =====================================================================
        # ISORADIAL CHANNEL
        # =====================================================================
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

        # =====================================================================
        # LEFT CHAMBER (INLET U_0) - CONTINUOUS LEVEL
        # =====================================================================
        left_bottom = 0
        left_top = total_height

        # === MENISCUS COUPLING ===
        # Smooth: A0 and A1 both sit at equalized level when meniscus_pos=0
        # As meniscus_pos increases (low freq): A1 rises, A0 drops
        # Total liquid volume stays constant

        equalized_y = 0.35 * total_height

        # A0: drops proportionally to how much liquid is in siphon
        inlet_drop = meniscus_pos * 0.10 * total_height
        h_left_liq = equalized_y - inlet_drop
        h_left_liq = max(0.15 * total_height, h_left_liq)

        # Liquid
        ax.fill([left_x, left_x + left_width, left_x + left_width, left_x],
                [left_bottom, left_bottom, h_left_liq, h_left_liq],
                color=COLORS['liquid'], alpha=0.85, zorder=2)

        # Headspace
        ax.fill([left_x, left_x + left_width, left_x + left_width, left_x],
                [h_left_liq, h_left_liq, left_top, left_top],
                color=COLORS['headspace'], zorder=2)

        # Walls with vent gap
        gap_size = 0.08
        gap_start = left_x + left_width/2 - gap_size/2
        gap_end = left_x + left_width/2 + gap_size/2

        ax.plot([left_x, left_x], [left_bottom, left_top], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([left_x, gap_start], [left_top, left_top], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([gap_end, left_x + left_width], [left_top, left_top], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([left_x + left_width, left_x + left_width], [left_top, left_bottom], color=COLORS['wall'], lw=lw, zorder=5)

        # U_0 label
        ax.text(left_x + left_width/2, h_left_liq/2, r'$U_0$',
                ha='center', va='center', color='white', fontsize=12, fontweight='bold')

        # A_0 width label at top
        a0_y = left_top + 0.08
        ax.annotate('', xy=(left_x, a0_y), xytext=(left_x + left_width, a0_y),
                    arrowprops=dict(arrowstyle='<->', color='#2c3e50', lw=1.5))
        ax.text(left_x + left_width/2, a0_y + 0.04, r'$A_0$',
                ha='center', va='bottom', fontsize=10, fontweight='bold', color='#2c3e50')

        # r_0 meniscus line in inlet
        r0_line_y = h_left_liq
        ax.plot([left_x - 0.01, left_x + left_width + 0.01], [r0_line_y, r0_line_y],
                color=COLORS['r0_color'], lw=2.5, zorder=10, solid_capstyle='round')

        # =====================================================================
        # RIGHT CHAMBER (A_1 INBOUND) - CONTINUOUS MENISCUS
        # =====================================================================
        right_bottom = 0
        right_top = right_vis_height

        # A1 meniscus: ranges from equalized level to crest
        # At meniscus_pos=0: at equalized level (same as A0)
        # At meniscus_pos=1: at crest (top of right channel)
        meniscus_y = h_left_liq + meniscus_pos * (right_vis_height - h_left_liq)
        meniscus_y = max(meniscus_y, h_left_liq)  # never below A0

        # Liquid
        if meniscus_y > 0.001:
            ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                    [right_bottom, right_bottom, meniscus_y, meniscus_y],
                    color=COLORS['liquid'], alpha=0.85, zorder=2)

        # Empty space above meniscus (open to atmosphere - no gas compression)
        if meniscus_y < right_top - 0.001:
            ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                    [meniscus_y, meniscus_y, right_top, right_top],
                    color=COLORS['headspace'], zorder=2)

        # A_1 width label at top
        a1_y = right_top + 0.08
        ax.annotate('', xy=(right_x, a1_y), xytext=(right_x + right_width, a1_y),
                    arrowprops=dict(arrowstyle='<->', color='#2c3e50', lw=1.5))
        ax.text(right_x + right_width/2, a1_y + 0.04, r'$A_1$',
                ha='center', va='bottom', fontsize=10, fontweight='bold', color='#2c3e50')

        # =====================================================================
        # SIPHON PATH
        # =====================================================================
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

        # Siphon path color
        siphon_color = COLORS['liquid'] if is_releasing else COLORS['headspace']
        siphon_alpha = 0.85 if is_releasing else 0.5

        # Siphon walls
        ax.plot([right_x, right_x], [right_bottom, right_top], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([right_x, right_x + right_width], [right_top, right_top], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([right_x + right_width, right_x + right_width], [right_bottom, h_y_bot], color=COLORS['wall'], lw=lw, zorder=5)

        # Horizontal siphon
        ax.fill([h_x1, h_x2, h_x2, h_x1], [h_y_bot, h_y_bot, h_y_top, h_y_top],
                color=siphon_color, alpha=siphon_alpha, zorder=2)

        # Down leg
        ax.fill([dn_x_left, dn_x_right, dn_x_right, dn_x_left],
                [dn_y_bot, dn_y_bot, dn_y_top, dn_y_top],
                color=siphon_color, alpha=siphon_alpha, zorder=2)

        ax.plot([right_x + right_width, h_x2], [h_y_top, h_y_top], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([h_x2, h_x2], [h_y_top, dn_y_bot], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([h_x1, dn_x_left], [h_y_bot, h_y_bot], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([dn_x_left, dn_x_left], [dn_y_top, dn_y_bot], color=COLORS['wall'], lw=lw, zorder=5)

        # =====================================================================
        # V_OUT CHAMBER - with UNIFORM gas compression visualization
        # =====================================================================
        vout_height = vout_y_top - vout_bottom_y

        # Volume conservation: fill V_out when releasing
        if is_releasing:
            vout_liquid = vout_height * 0.5  # show liquid in V_out when open
        else:
            vout_liquid = 0

        # Empty headspace in V_out (open to atmosphere)
        gas_bottom = vout_bottom_y + vout_liquid if vout_liquid > 0 else vout_bottom_y
        ax.fill([vout_x_left, vout_x_right, vout_x_right, vout_x_left],
                [gas_bottom, gas_bottom, vout_y_top, vout_y_top],
                color=COLORS['headspace'], alpha=0.5, zorder=1)

        # Liquid fill
        if vout_liquid > 0.01:
            ax.fill([vout_x_left, vout_x_right, vout_x_right, vout_x_left],
                    [vout_bottom_y, vout_bottom_y, vout_bottom_y + vout_liquid, vout_bottom_y + vout_liquid],
                    color=COLORS['liquid'], alpha=0.85, zorder=3)

        ax.plot([vout_x_left, vout_x_left], [vout_y_top, vout_bottom_y], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([vout_x_left, vout_x_right], [vout_bottom_y, vout_bottom_y], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([vout_x_right, vout_x_right], [vout_bottom_y, vout_y_top], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([vout_x_left, dn_x_left], [vout_y_top, vout_y_top], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([dn_x_right, vout_x_right], [vout_y_top, vout_y_top], color=COLORS['wall'], lw=lw, zorder=5)

        # p₀ label in V_out headspace
        ax.text((vout_x_left + vout_x_right)/2, vout_y_top - 0.05, r'$p_0$',
                ha='center', va='center', fontsize=9, fontweight='bold', color='#555')

        ax.text((vout_x_left + vout_x_right)/2, (vout_y_top + vout_bottom_y)/2 - 0.05, r'$V_{out}$',
                ha='center', va='center', fontsize=9, fontweight='bold',
                color='white' if is_releasing else '#555')

        # =====================================================================
        # MENISCUS LINE (r_1 in A_1) - using crest color
        # =====================================================================
        if meniscus_y < right_top - 0.01:  # Only show if not at crest
            ax.plot([right_x - 0.01, right_x + right_width + 0.01],
                    [meniscus_y, meniscus_y],
                    color=COLORS['crest'], lw=2.5, zorder=10, solid_capstyle='round')

        # =====================================================================
        # CREST LINE - dotted across channel
        # =====================================================================
        crest_y = h_y_bot  # Bottom of horizontal siphon
        ax.plot([right_x + right_width - 0.02, h_x2 + 0.02],
                [crest_y, crest_y],
                color=COLORS['crest'], lw=2, ls=':', zorder=9)
        ax.text(h_x2 + 0.04, crest_y, 'crest',
                ha='left', va='center', fontsize=9, color=COLORS['crest'],
                fontweight='bold', fontstyle='italic')

        # Z dimension arrow (from iso_top to crest) - on left side of channel
        z_arrow_x = right_x - 0.06
        z_bottom = iso_top  # Top of isoradial channel (y=0)
        z_top = crest_y     # Crest level

        # Draw double-headed arrow for Z dimension
        ax.annotate('', xy=(z_arrow_x, z_top), xytext=(z_arrow_x, z_bottom),
                    arrowprops=dict(arrowstyle='<->', color='#8e44ad', lw=2, mutation_scale=12))

        # Z label with box - on left side
        z_mid = (z_bottom + z_top) / 2
        ax.text(z_arrow_x - 0.04, z_mid, r'$Z$', ha='right', va='center',
                fontsize=12, fontweight='bold', color='#8e44ad',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                         edgecolor='#8e44ad', alpha=0.95, lw=1.5))

        # =====================================================================
        # HYDROPHILIC SURFACE INDICATORS
        # =====================================================================
        hydro_lw = 3.0

        # Left wall of inbound channel
        ax.plot([right_x + 0.008, right_x + 0.008], [right_bottom, right_top],
                color=COLORS['hydrophilic'], lw=hydro_lw, solid_capstyle='butt', zorder=3, alpha=0.85)

        # Right wall of inbound channel - up to crest level
        ax.plot([right_x + right_width - 0.008, right_x + right_width - 0.008], [right_bottom, h_y_bot],
                color=COLORS['hydrophilic'], lw=hydro_lw, solid_capstyle='butt', zorder=3, alpha=0.85)

        # theta=30 deg label - moved up to avoid Z label
        ax.text(right_x - 0.08, 0.55, r'$\theta$=30°',
                ha='right', va='center', fontsize=11, color=COLORS['hydrophilic'],
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor=COLORS['hydrophilic'],
                         alpha=0.95, lw=2))

        # =====================================================================
        # RADIAL ARROW WITH ZIGZAG AND r0, r1, Z LABELS
        # =====================================================================
        r_arrow_x = left_x - 0.15
        r_arrow_top = total_height + 0.15
        r_arrow_bot = -iso_height - 0.05

        # r=0 at top (disc center)
        ax.text(r_arrow_x, r_arrow_top + 0.02, r'$r=0$',
                ha='center', va='bottom', fontsize=12, fontweight='bold', color='#333',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='#333',
                         alpha=0.9, lw=1.5))

        # Zigzag break
        zigzag_top = r_arrow_top - 0.03
        zigzag_bot = r_arrow_top - 0.20
        zw = 0.04

        ax.plot([r_arrow_x, r_arrow_x], [r_arrow_top, zigzag_top], color='#333', lw=2.5)

        zz_step = (zigzag_top - zigzag_bot) / 6
        ax.plot([r_arrow_x, r_arrow_x - zw, r_arrow_x + zw, r_arrow_x - zw, r_arrow_x + zw, r_arrow_x - zw, r_arrow_x],
                [zigzag_top, zigzag_top - zz_step, zigzag_top - 2*zz_step, zigzag_top - 3*zz_step,
                 zigzag_top - 4*zz_step, zigzag_top - 5*zz_step, zigzag_bot],
                color='#333', lw=2.5)

        # Main arrow below zigzag
        ax.annotate('', xy=(r_arrow_x, r_arrow_bot), xytext=(r_arrow_x, zigzag_bot),
                    arrowprops=dict(arrowstyle='->', color='#333', lw=2.5, mutation_scale=20))

        ax.text(r_arrow_x, r_arrow_bot - 0.03, r'$r$',
                ha='center', va='top', fontsize=12, fontweight='bold', color='#333')

        # r0 marker (at inlet liquid surface) - with background box
        r0_vis_y = h_left_liq
        ax.plot([r_arrow_x - 0.03, r_arrow_x + 0.03], [r0_vis_y, r0_vis_y],
                color=COLORS['r0_color'], lw=3, zorder=6)
        ax.text(r_arrow_x - 0.06, r0_vis_y, r'$r_0$',
                ha='right', va='center', fontsize=13, fontweight='bold', color=COLORS['r0_color'],
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor=COLORS['r0_color'],
                         alpha=0.9, lw=1.5))

        # r1 marker (at A1 meniscus)
        # For siphon: r1 CAN be above r0 (capillary pulls it up)
        # At equalization: r1 = r0. Below f_crit: r1 > r0
        r1_vis_y = meniscus_y  # use the capped value (already >= h_left_liq)
        ax.plot([r_arrow_x - 0.03, r_arrow_x + 0.03], [r1_vis_y, r1_vis_y],
                color=COLORS['crest'], lw=3, zorder=6)
        ax.text(r_arrow_x - 0.06, r1_vis_y, r'$r_1$',
                ha='right', va='center', fontsize=13, fontweight='bold', color=COLORS['crest'],
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor=COLORS['crest'],
                         alpha=0.9, lw=1.5))

        # Crest marker on radial axis
        crest_marker_y = h_y_bot
        ax.plot([r_arrow_x - 0.03, r_arrow_x + 0.03], [crest_marker_y, crest_marker_y],
                color='#8e44ad', lw=3, zorder=6)
        ax.text(r_arrow_x - 0.06, crest_marker_y, 'crest',
                ha='right', va='center', fontsize=11, fontweight='bold', color='#8e44ad',
                fontstyle='italic',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='#8e44ad',
                         alpha=0.9, lw=1.5))

        # =====================================================================
        # Δr BETWEEN MENISCUSES
        # =====================================================================
        if abs(r1_vis_y - r0_vis_y) > 0.02:  # Only show when there's a visible gap
            dr_arrow_x = r_arrow_x + 0.08
            ax.annotate('', xy=(dr_arrow_x, r1_vis_y), xytext=(dr_arrow_x, r0_vis_y),
                        arrowprops=dict(arrowstyle='<->', color='#c0392b', lw=2, mutation_scale=12))
            dr_mid = (r0_vis_y + r1_vis_y) / 2
            ax.text(dr_arrow_x + 0.04, dr_mid, r'$\Delta r$',
                    ha='left', va='center', fontsize=12, fontweight='bold', color='#c0392b',
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='#c0392b',
                             alpha=0.9, lw=1.5))

        # Info box removed

        # =====================================================================
        # STATUS BADGE
        # =====================================================================
        if freq < f_crit * 0.9:
            status = "OPEN"
            status_color = '#27ae60'
        elif freq > f_crit * 1.1:
            status = "CLOSED"
            status_color = '#e74c3c'
        else:
            status = "THRESHOLD"
            status_color = '#9b59b6'

        badge_x = (left_x + right_x + right_width) / 2
        badge_y = -iso_height - 0.12
        ax.text(badge_x, badge_y, status,
                ha='center', va='top', fontsize=12, fontweight='bold', color=status_color,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                         edgecolor=status_color, lw=2, alpha=0.95))


        # =====================================================================
        # TITLE
        # =====================================================================
        ax.set_title(f'Capillary Siphon Schematic\nf = {freq:.1f} Hz  |  f_crit = {f_crit:.1f} Hz',
                     fontsize=11, fontweight='bold', color='#2c3e50', pad=10)

        ax.set_xlim(-0.85, 1.0)
        ax.set_ylim(-0.35, total_height + 0.22)
        ax.set_aspect('equal')
        ax.axis('off')

    def _draw_disc(self, freq):
        """Draw spinning disc visualization with accurate dimensions."""
        ax = self.ax_disc
        ax.clear()

        f_crit = self.f_crit
        is_open = freq < f_crit * 0.9

        # Disc parameters - CD-sized LOD
        disc_radius = DISC_OUTER_RADIUS  # 60 mm
        inner_radius = DISC_INNER_RADIUS  # 8 mm

        # Draw disc background
        disc = Circle((0, 0), disc_radius, facecolor='#ecf0f1', edgecolor='#2c3e50', lw=2, zorder=1)
        ax.add_patch(disc)

        # Center hole (spindle)
        center = Circle((0, 0), inner_radius, facecolor='white', edgecolor='#2c3e50', lw=1.5, zorder=2)
        ax.add_patch(center)

        # Valve position on disc (at current R)
        valve_r = self.current_R  # mm (from slider)
        valve_angle_rad = np.radians(self.disc_angle + 90)  # Start at top

        # Calculate valve position
        valve_x = valve_r * np.cos(valve_angle_rad)
        valve_y = valve_r * np.sin(valve_angle_rad)

        # Draw radial line from center to outer edge (thin and crisp)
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

        # Rotation direction arrow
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
                       arrowprops=dict(arrowstyle='->', color='#555', lw=1.5),
                       zorder=4)

            ax.text(arrow_r * np.cos(np.radians(start_angle + arc_span/2)) - 6,
                   arrow_r * np.sin(np.radians(start_angle + arc_span/2)),
                   r'$\omega$', ha='center', va='center',
                   fontsize=10, fontweight='bold', color='#555')

        # Hz on the side (no number in center)
        ax.text(disc_radius + 5, 0, f'{freq:.1f} Hz', ha='left', va='center',
                fontsize=12, fontweight='bold', color='#2c3e50')

        # State indicator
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

        # Capillary pressure line (constant)
        ax.axhline(p_cap_abs_kpa, color=COLORS['cap_arrow'], lw=2.5,
                   label=r'$p_0 + \Delta p_{\theta}$ (capillary)')

        # Centrifugal pressure curve
        ax.plot(self.freqs, p_cf_abs_kpa, color=COLORS['cf_arrow'], lw=2.5,
                label=r'$p_0 + \Delta p_{\omega}$ (centrifugal)')

        # Atmospheric reference line
        ax.axhline(p0_kpa, color='#888', lw=1, ls='--', alpha=0.5)
        ax.text(0.5, p0_kpa - 0.15, r'$p_0$ = 101.3 kPa', fontsize=8, color='#888')

        # Critical frequency line
        ax.axvline(f_crit, color=COLORS['crest'], ls='--', lw=2, alpha=0.8)

        ymin = p0_kpa - 0.5
        ymax = max(p_cap_abs_kpa, p_cf_abs_kpa.max()) + 0.5
        ax.text(f_crit + 0.3, p0_kpa + 0.1, f'$f_{{crit}}$ = {f_crit:.1f} Hz',
                fontsize=10, color=COLORS['crest'], fontweight='bold')

        # Current frequency marker
        ax.axvline(freq, color='gray', ls=':', lw=1.5, alpha=0.7)

        # Markers at current frequency
        ax.plot(freq, p_cap_abs_kpa, 'o', color=COLORS['cap_arrow'], ms=10, zorder=10,
                markeredgecolor='white', markeredgewidth=1.5)

        idx = np.argmin(np.abs(self.freqs - freq))
        p_cf_at_f = p_cf_abs_kpa[idx]
        ax.plot(freq, p_cf_at_f, 'o', color=COLORS['cf_arrow'], ms=10, zorder=10,
                markeredgecolor='white', markeredgewidth=1.5)

        # Region labels - same level, away from line
        label_y = p_cap_abs_kpa + 0.5
        ax.text(f_crit / 2, label_y, 'OPEN',
                ha='center', va='center', fontsize=12, color=COLORS['cap_arrow'], fontweight='bold')
        ax.text(f_crit + (25 - f_crit) / 2, label_y, 'CLOSED',
                ha='center', va='center', fontsize=12, color=COLORS['cf_arrow'], fontweight='bold')

        ax.set_xlabel('Frequency (Hz)', fontsize=11)
        ax.set_ylabel('Absolute Pressure (kPa)', fontsize=11)
        ax.set_title('Pressure Balance (Eq. 19) - LOW-PASS', fontsize=11, fontweight='bold', color='#2c3e50')
        ax.legend(loc='upper right', fontsize=9)
        ax.set_xlim(0, 25)
        ax.set_ylim(ymin, ymax)

    def show(self):
        plt.show()


# =============================================================================
# MAIN
# =============================================================================

def show_with_params(R=0.030, Z=0.010, d=0.5e-3, w=0.8e-3, theta=30.0, U0=100e-9):
    """Launch viewer with custom parameters (callable from optimizer)."""
    g = Geometry(R=R, Z=Z, d=d, w=w, theta=theta)
    viewer = ContinuousSiphonViewer(g, U0)
    plt.show()


if __name__ == '__main__':
    g = Geometry()
    U0 = 100e-9  # 100 nL

    viewer = ContinuousSiphonViewer(g, U0)
    viewer.show()
