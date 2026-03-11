"""
Capillary Siphon Valve - Continuous Meniscus with Volume Conservation
======================================================================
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
from dataclasses import dataclass

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================
RHO = 1000.0              # kg/m3
SIGMA = 0.072             # N/m

# =============================================================================
# COLORS
# =============================================================================
COLORS = {
    'liquid': '#3498db',
    'headspace': '#f8f9fa',
    'wall': '#2c3e50',
    'channel': '#e8e8e8',
    'gas_light': '#a8e6cf',
    'crest': '#9b59b6',
    'meniscus': '#e74c3c',
    'cap_arrow': '#27ae60',
    'cf_arrow': '#e74c3c',
    'r0_color': '#e67e22',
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


# =============================================================================
# PHYSICS
# =============================================================================

def calc_critical_frequency(g, U0):
    """Calculate critical frequency (Eq. 19)."""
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

        # Create figure with two panels
        self.fig = plt.figure(figsize=(14, 8))
        gs = GridSpec(1, 2, width_ratios=[1.2, 1], wspace=0.25)

        self.ax_schem = self.fig.add_subplot(gs[0])
        self.ax_press = self.fig.add_subplot(gs[1])

        plt.subplots_adjust(bottom=0.12, top=0.92, left=0.06, right=0.96)

        # Slider
        ax_freq = plt.axes([0.15, 0.03, 0.7, 0.025])
        self.slider = Slider(ax_freq, 'Frequency (Hz)', 0.0, 25.0, valinit=self.f_crit,
                            valstep=0.1, color='#3498db')
        self.slider.on_changed(self.update)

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
        U_inlet = self.U0 - g.U_iso
        h_inlet = U_inlet / g.A0 if U_inlet > 0 else 0
        r0 = g.R - h_inlet
        r_crest = g.R_crest

        r_bar = 0.5 * (r0 + r_crest)
        delta_r = g.R - r_crest

        omega = 2 * np.pi * self.freqs
        self.p_cf = RHO * omega**2 * r_bar * delta_r

    def update(self, freq):
        self._draw_schematic(freq)
        self._draw_pressure_graph(freq)
        self.fig.canvas.draw_idle()

    def _draw_schematic(self, freq):
        ax = self.ax_schem
        ax.clear()

        g = self.g
        f_crit = self.f_crit

        # Calculate positions with volume conservation
        r0, r1, h_inlet_frac, meniscus_pos = calc_meniscus_positions(g, self.U0, freq, f_crit)
        is_releasing = meniscus_pos >= 0.95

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

        # Inlet liquid level varies with volume conservation
        # Higher meniscus_pos = more liquid in A1 = lower inlet level
        # Scale: when meniscus at crest (pos=1), inlet is lower
        #        when meniscus drops (pos=0), inlet is higher
        base_inlet_frac = 0.5  # Base fill when meniscus at crest
        max_inlet_frac = 0.85  # Max fill when meniscus fully dropped

        inlet_fill_frac = base_inlet_frac + (1 - meniscus_pos) * (max_inlet_frac - base_inlet_frac)
        h_left_liq = total_height * inlet_fill_frac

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

        meniscus_y = meniscus_pos * right_vis_height

        # Liquid
        if meniscus_y > 0.001:
            ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                    [right_bottom, right_bottom, meniscus_y, meniscus_y],
                    color=COLORS['liquid'], alpha=0.85, zorder=2)

        # Gas above meniscus
        if meniscus_y < right_top - 0.001:
            ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                    [meniscus_y, meniscus_y, right_top, right_top],
                    color=COLORS['gas_light'], alpha=0.7, zorder=2)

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

        siphon_color = COLORS['liquid'] if is_releasing else COLORS['gas_light']
        siphon_alpha = 0.85 if is_releasing else 0.7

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
        # V_OUT CHAMBER
        # =====================================================================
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

        # =====================================================================
        # MENISCUS LINES
        # =====================================================================
        # r_1 meniscus in A_1
        ax.plot([right_x - 0.015, right_x + right_width + 0.015],
                [meniscus_y, meniscus_y],
                color=COLORS['meniscus'], lw=3.5, zorder=10, solid_capstyle='round')

        # =====================================================================
        # CREST LINE
        # =====================================================================
        ax.plot([right_x - 0.02, right_x + right_width + 0.02],
                [right_top, right_top],
                color=COLORS['crest'], lw=3, zorder=9, solid_capstyle='round')
        ax.text(right_x + right_width + 0.04, right_top, 'crest',
                ha='left', va='center', fontsize=10, color=COLORS['crest'],
                fontweight='bold', fontstyle='italic')

        # =====================================================================
        # RADIAL ARROW WITH r0, r1 LABELS
        # =====================================================================
        r_arrow_x = left_x - 0.18
        r_arrow_top = total_height + 0.15
        r_arrow_bot = -iso_height - 0.05

        # Main r arrow
        ax.annotate('', xy=(r_arrow_x, r_arrow_bot), xytext=(r_arrow_x, r_arrow_top),
                    arrowprops=dict(arrowstyle='->', color='#555', lw=2))
        ax.text(r_arrow_x, r_arrow_top + 0.03, r'$r$',
                ha='center', va='bottom', fontsize=12, fontweight='bold', color='#555')

        # r0 marker (at inlet liquid surface)
        r0_vis_y = h_left_liq
        ax.plot([r_arrow_x - 0.03, r_arrow_x + 0.03], [r0_vis_y, r0_vis_y],
                color=COLORS['r0_color'], lw=2, zorder=6)
        ax.text(r_arrow_x - 0.05, r0_vis_y, r'$r_0$',
                ha='right', va='center', fontsize=10, fontweight='bold', color=COLORS['r0_color'])
        ax.plot([r_arrow_x + 0.03, left_x - 0.01], [r0_vis_y, r0_vis_y],
                color=COLORS['r0_color'], lw=1, ls='--', alpha=0.5, zorder=4)

        # r1 marker (at A1 meniscus)
        r1_vis_y = meniscus_y
        ax.plot([r_arrow_x - 0.03, r_arrow_x + 0.03], [r1_vis_y, r1_vis_y],
                color=COLORS['meniscus'], lw=2, zorder=6)
        ax.text(r_arrow_x - 0.05, r1_vis_y, r'$r_1$',
                ha='right', va='center', fontsize=10, fontweight='bold', color=COLORS['meniscus'])
        ax.plot([r_arrow_x + 0.03, right_x - 0.015], [r1_vis_y, r1_vis_y],
                color=COLORS['meniscus'], lw=1, ls='--', alpha=0.5, zorder=4)

        # R position
        R_vis_y = 0
        ax.plot([r_arrow_x - 0.02, r_arrow_x + 0.02], [R_vis_y, R_vis_y],
                color='#555', lw=1.5, zorder=6)
        ax.text(r_arrow_x - 0.05, R_vis_y, r'$R$',
                ha='right', va='center', fontsize=9, color='#555')

        # R_crest position
        R_crest_vis_y = right_vis_height
        ax.plot([r_arrow_x - 0.02, r_arrow_x + 0.02], [R_crest_vis_y, R_crest_vis_y],
                color=COLORS['crest'], lw=1.5, zorder=6)
        ax.text(r_arrow_x - 0.05, R_crest_vis_y, r'$R_{crest}$',
                ha='right', va='center', fontsize=8, color=COLORS['crest'])

        # =====================================================================
        # Z DIMENSION
        # =====================================================================
        z_x = right_x - 0.06
        cap_len = 0.02
        ax.plot([z_x, z_x], [0, right_vis_height], color='#8e44ad', lw=1.5, zorder=4)
        ax.plot([z_x - cap_len, z_x + cap_len], [right_vis_height, right_vis_height], color='#8e44ad', lw=1.5, zorder=4)
        ax.plot([z_x - cap_len, z_x + cap_len], [0, 0], color='#8e44ad', lw=1.5, zorder=4)
        ax.text(z_x - 0.04, right_vis_height/2, r'$Z$',
                ha='right', va='center', fontsize=11, fontweight='bold', color='#8e44ad')

        # =====================================================================
        # INFO BOX
        # =====================================================================
        info_x = vout_x_right + 0.06
        info_y = 0.25
        info_text = (f"$r_0$ = {r0*1000:.1f} mm\n"
                     f"$r_1$ = {r1*1000:.1f} mm\n"
                     f"Meniscus: {meniscus_pos*100:.0f}%")
        ax.text(info_x, info_y, info_text,
                ha='left', va='center', fontsize=9, fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                         edgecolor='#ddd', alpha=0.95))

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
        # FLOW ARROWS
        # =====================================================================
        if is_releasing:
            ax.annotate('', xy=(right_x + right_width/2, right_top - 0.03),
                        xytext=(left_x + left_width/2, h_left_liq * 0.6),
                        arrowprops=dict(arrowstyle='->', color='white', lw=1.8,
                                       connectionstyle='arc3,rad=-0.12', mutation_scale=10, alpha=0.9))

        # =====================================================================
        # TITLE
        # =====================================================================
        ax.set_title(f'Capillary Siphon Schematic\nf = {freq:.1f} Hz  |  f_crit = {f_crit:.1f} Hz',
                     fontsize=11, fontweight='bold', color='#2c3e50', pad=10)

        ax.set_xlim(-0.85, 1.0)
        ax.set_ylim(-0.35, total_height + 0.22)
        ax.set_aspect('equal')
        ax.axis('off')

    def _draw_pressure_graph(self, freq):
        ax = self.ax_press
        ax.clear()

        f_crit = self.f_crit
        p_cap_kpa = self.p_cap / 1000
        p_cf_kpa = self.p_cf / 1000

        # Capillary pressure line (constant)
        ax.axhline(p_cap_kpa, color=COLORS['cap_arrow'], lw=2.5,
                   label=r'$p_{\Theta}$ (capillary)')

        # Centrifugal pressure curve
        ax.plot(self.freqs, p_cf_kpa, color=COLORS['cf_arrow'], lw=2.5,
                label=r'$p_{\omega}$ (centrifugal)')

        # Shade regions
        ax.fill_between(self.freqs, 0, p_cap_kpa, where=p_cap_kpa >= p_cf_kpa,
                        alpha=0.15, color=COLORS['cap_arrow'])
        ax.fill_between(self.freqs, 0, p_cf_kpa, where=p_cf_kpa > p_cap_kpa,
                        alpha=0.15, color=COLORS['cf_arrow'])

        # Critical frequency line
        ax.axvline(f_crit, color=COLORS['crest'], ls='--', lw=2, alpha=0.8)
        ymax = max(p_cap_kpa, p_cf_kpa.max()) * 1.2
        ax.text(f_crit + 0.3, ymax * 0.9, f'$f_{{crit}}$ = {f_crit:.1f} Hz',
                fontsize=10, color=COLORS['crest'], fontweight='bold')

        # Current frequency marker
        ax.axvline(freq, color='gray', ls=':', lw=1.5, alpha=0.7)

        # Markers at current frequency
        ax.plot(freq, p_cap_kpa, 'o', color=COLORS['cap_arrow'], ms=10, zorder=10,
                markeredgecolor='white', markeredgewidth=1.5)

        idx = np.argmin(np.abs(self.freqs - freq))
        p_cf_at_f = p_cf_kpa[idx]
        ax.plot(freq, p_cf_at_f, 'o', color=COLORS['cf_arrow'], ms=10, zorder=10,
                markeredgecolor='white', markeredgewidth=1.5)

        # Region labels
        ax.text(f_crit / 2, ymax * 0.5, 'OPEN\n(capillary wins)',
                ha='center', va='center', fontsize=10, color=COLORS['cap_arrow'], fontweight='bold')
        ax.text(f_crit + (25 - f_crit) / 2, ymax * 0.5, 'CLOSED\n(centrifugal wins)',
                ha='center', va='center', fontsize=10, color=COLORS['cf_arrow'], fontweight='bold')

        ax.set_xlabel('Frequency (Hz)', fontsize=11)
        ax.set_ylabel('Pressure (kPa)', fontsize=11)
        ax.set_title('Pressure Balance (Eq. 19) - LOW-PASS', fontsize=11, fontweight='bold', color='#2c3e50')
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 25)
        ax.set_ylim(0, ymax)

    def show(self):
        plt.show()


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    g = Geometry()
    U0 = 100e-9  # 100 nL

    viewer = ContinuousSiphonViewer(g, U0)
    viewer.show()
