"""
CP-DF Siphon Valve - Interactive with Spinning Disc + STATS PANEL
==================================================================
HIGH-PASS BEHAVIOR (Eq. 23):
- LOW frequency -> Pneumatic back-pressure holds -> CLOSED
- HIGH frequency -> Centrifugal overcomes -> OPEN (after DF dissolves)

Based on Ducree 2021, Eq. 23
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
P0 = 101325.0
SIGMA = 0.072
# P_ATM kept as alias for visualization code
P_ATM = P0

COLORS = {
    'liquid': '#3498db',
    'headspace': '#f8f9fa',
    'wall': '#2c3e50',
    'channel': '#e8e8e8',
    'gas_light': '#a8e6cf',
    'gas_dark': '#1e8449',
    'crest': '#9b59b6',
    'r0_color': '#e67e22',
    'df': '#e74c3c',
    'df_dissolving': '#f39c12',
    'cap_arrow': '#27ae60',
    'cf_arrow': '#e74c3c',
}

# Geometry (Table A1 - Ducree 2021)
R = 30e-3
Z = 10e-3
V_C = 200e-9
U0 = 100e-9

# Disc dimensions (CD-sized LOD)
DISC_OUTER_RADIUS = 60.0    # mm (120mm diameter CD)
DISC_INNER_RADIUS = 8.0     # mm (spindle hole)

d0 = 1.0e-3
w0 = 5.0e-3
A0 = d0 * w0

d_siphon = 0.5e-3
w_siphon = 0.8e-3
A_siphon = d_siphon * w_siphon

L_ISO = 15e-3
U_ISO = d_siphon * w_siphon * L_ISO


def calc_critical_freq():
    """Calculate critical frequency from Eq. 23."""
    R_CREST = R - Z
    r = R - Z
    r0 = R - (U0 - U_ISO - A_siphon * Z) / A0

    r_bar = 0.5 * (r + r0)
    delta_r = r - r0

    if delta_r <= 0:
        return float('inf')

    omega_sq = P0 * A_siphon * Z / (RHO * r_bar * delta_r * V_C)
    if omega_sq <= 0:
        return float('inf')
    return np.sqrt(omega_sq) / (2 * np.pi)


def calc_pneumatic_pressure():
    """Calculate pneumatic back-pressure when gas is fully compressed."""
    V_gas_init = V_C + A_siphon * Z
    V_gas_final = V_C
    p_pneumatic = P0 * (V_gas_init / V_gas_final - 1)
    return p_pneumatic


class CPDFSiphonViewer:
    def __init__(self):
        self.current_R = R * 1000  # mm
        self.f_crit = calc_critical_freq()

        print("=" * 60)
        print("CP-DF Siphon Valve - HIGH-PASS (Eq. 23)")
        print("=" * 60)
        print(f"f_crit = {self.f_crit:.2f} Hz")
        print("CLOSED below f_crit, OPEN above f_crit (after DF dissolves)")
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
        self.slider = Slider(ax_freq, 'Frequency (Hz)', 0.0, 50.0, valinit=self.f_crit,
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
        self.freqs = np.linspace(0.1, 50, 200)
        self._compute_pressure_curves()

        # Setup continuous disc animation
        self.anim = FuncAnimation(self.fig, self._animate_disc, interval=50, blit=False, cache_frame_data=False)

        # Initial draw
        self.update(self.f_crit)

    def _compute_pressure_curves(self):
        R_CREST = R - Z
        r = R - Z
        r0 = R - (U0 - U_ISO - A_siphon * Z) / A0
        r_bar = 0.5 * (r + r0)
        delta_r = r - r0

        # Pneumatic pressure at max compression
        V_gas_init = V_C + A_siphon * Z
        V_gas_compressed = V_C
        self.p_pneumatic = P0 * (V_gas_init / V_gas_compressed - 1)

        omega = 2 * np.pi * self.freqs
        self.p_cf = RHO * omega**2 * r_bar * delta_r

    def update_freq(self, freq):
        self.current_freq = freq
        self._draw_schematic(freq)
        self._draw_pressure_graph(freq)
        self._draw_stats(freq)  # NEW
        self.fig.canvas.draw_idle()

    def update_R(self, R_mm):
        global R
        self.current_R = R_mm
        R = R_mm / 1000.0  # Convert to meters
        self.f_crit = calc_critical_freq()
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

        # Calculate current values
        omega = 2 * np.pi * freq
        r = R - Z
        r0 = R - (U0 - U_ISO - A_siphon * Z) / A0
        r_bar = 0.5 * (r + r0)
        delta_r = r - r0

        # Pressures
        V_gas_init = V_C + A_siphon * Z
        V_gas_final = V_C
        delta_p_V = P0 * (V_gas_init / V_gas_final - 1)
        p_cf = RHO * omega**2 * r_bar * delta_r

        # Determine state
        is_open = p_cf > delta_p_V

        # Professional color scheme
        text_dark = '#1a1a2e'
        text_mid = '#4a4a6a'
        line_color = '#c0c0c0'

        # Draw main border - full wrap around all content
        border = Rectangle((0.03, -0.06), 0.94, 1.03, fill=False,
                           edgecolor='#2c3e50', lw=2, zorder=10)
        ax.add_patch(border)

        # Title bar at top of border
        ax.fill([0.03, 0.97, 0.97, 0.03], [0.92, 0.92, 0.97, 0.97],
                color='#2c3e50', zorder=1)
        ax.text(0.5, 0.945, 'CP-DF Siphon Physics', ha='center', va='center',
                fontsize=11, fontweight='bold', color='white', zorder=2)

        # Section 1: Pneumatic Pressure
        y = 0.86
        ax.text(0.5, y, 'Pneumatic Back-Pressure', ha='center', va='top',
                fontsize=10, fontweight='bold', color=text_dark)
        y -= 0.045
        ax.text(0.5, y, '(Boyle\'s Law)', ha='center', va='top',
                fontsize=8, color=text_mid, fontstyle='italic')
        y -= 0.05
        ax.text(0.5, y, r"$\Delta p_V = \frac{p_0 \cdot A \cdot Z}{V_C}$",
                ha='center', va='top', fontsize=11, color=text_dark)
        y -= 0.055
        ax.text(0.5, y, f'= {delta_p_V:.1f} Pa', ha='center', va='top',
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
            ax.text(0.5, y, r'$\Delta p_\omega$' + f' ({p_cf:.0f}) > ' + r'$\Delta p_V$' + f' ({delta_p_V:.0f})',
                    ha='center', va='top', fontsize=9, color=text_mid)
        else:
            ax.text(0.5, y, r'$\Delta p_V$' + f' ({delta_p_V:.0f}) > ' + r'$\Delta p_\omega$' + f' ({p_cf:.0f})',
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
            (r'$R$ = ' + f'{R*1000:.1f} mm', r'$Z$ = ' + f'{Z*1000:.1f} mm'),
            (r'$V_C$ = ' + f'{V_C*1e9:.0f} nL', r'$U_0$ = ' + f'{U0*1e9:.0f} nL'),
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
        is_releasing = freq > f_crit * 1.05

        # Determine DF state based on frequency
        if freq < f_crit * 0.7:
            df_state = 'intact'
        elif freq < f_crit * 1.05:
            df_state = 'dissolving'
        else:
            df_state = 'dissolved'

        # Layout
        left_width = 0.26
        right_width = 0.18
        iso_height = 0.07
        gap = 0.35
        total_height = 0.95
        right_vis_height = total_height * 0.80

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

        # Left chamber (inlet)
        left_bottom = 0
        left_top = total_height

        # Continuous inlet level based on frequency (more liquid for r0 visibility)
        if is_releasing:
            inlet_fill_frac = 0.35
        else:
            # Gradually decrease inlet as frequency approaches f_crit
            fill_ratio = min(freq / f_crit, 1.0) if f_crit > 0 else 0.5
            inlet_fill_frac = 0.90 - 0.15 * fill_ratio  # 0.90 at f=0, 0.75 at f=f_crit

        h_left_liq = total_height * inlet_fill_frac

        ax.fill([left_x, left_x + left_width, left_x + left_width, left_x],
                [left_bottom, left_bottom, h_left_liq, h_left_liq],
                color=COLORS['liquid'], alpha=0.85, zorder=2)
        ax.fill([left_x, left_x + left_width, left_x + left_width, left_x],
                [h_left_liq, h_left_liq, left_top, left_top],
                color=COLORS['headspace'], zorder=2)

        gap_size = 0.07
        gap_start = left_x + left_width/2 - gap_size/2
        gap_end = left_x + left_width/2 + gap_size/2

        ax.plot([left_x, left_x], [left_bottom, left_top], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([left_x, gap_start], [left_top, left_top], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([gap_end, left_x + left_width], [left_top, left_top], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([left_x + left_width, left_x + left_width], [left_top, left_bottom], color=COLORS['wall'], lw=lw, zorder=5)

        ax.text(left_x + left_width/2, h_left_liq/2, r'$U_0$',
                ha='center', va='center', color='white', fontsize=11, fontweight='bold')

        ax.plot([left_x - 0.01, left_x + left_width + 0.01], [h_left_liq, h_left_liq],
                color=COLORS['r0_color'], lw=2.5, zorder=10, solid_capstyle='round')

        # Right chamber (inbound)
        right_bottom = 0
        right_top = right_vis_height
        crest_y_level = right_top - (right_width / 2.2)

        # Continuous meniscus position - approaches crest gradually
        if is_releasing:
            meniscus_y = right_top
        else:
            # Meniscus rises toward crest as frequency increases
            fill_frac = min(freq / f_crit, 1.0) if f_crit > 0 else 0.5
            meniscus_y = fill_frac * crest_y_level

        # Threshold when meniscus is very close to crest (>95%)
        is_threshold = (meniscus_y >= crest_y_level * 0.95) and not is_releasing

        if meniscus_y > 0.001:
            ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                    [right_bottom, right_bottom, meniscus_y, meniscus_y],
                    color=COLORS['liquid'], alpha=0.85, zorder=2)

        # Gas compression - gradual color change
        compression = meniscus_y / right_top if right_top > 0 else 0
        # RGB interpolation: gas_light (#a8e6cf) to gas_dark (#1e8449)
        r = int(0xa8 + (0x1e - 0xa8) * compression)
        g = int(0xe6 + (0x84 - 0xe6) * compression)
        b = int(0xcf + (0x49 - 0xcf) * compression)
        gas_color = f'#{r:02x}{g:02x}{b:02x}'
        gas_alpha = 0.6 + 0.3 * compression

        if meniscus_y < right_top - 0.001:
            ax.fill([right_x, right_x + right_width, right_x + right_width, right_x],
                    [meniscus_y, meniscus_y, right_top, right_top],
                    color=gas_color, alpha=gas_alpha, zorder=2)

        # Siphon path
        ch_w = right_width / 2.2
        h_x1 = right_x + right_width
        h_x2 = h_x1 + 0.25
        h_y_top = right_top
        h_y_bot = right_top - ch_w

        vout_w = left_width * 0.80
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

        siphon_color = COLORS['liquid'] if is_releasing else gas_color
        siphon_alpha = 0.85 if is_releasing else gas_alpha

        # Inbound walls with gap for V_C
        ax.plot([right_x, right_x], [right_bottom, right_top], color=COLORS['wall'], lw=lw, zorder=5)
        vc_conn_x1 = right_x + (right_width - 0.04) / 2
        vc_conn_x2 = vc_conn_x1 + 0.04
        ax.plot([right_x, vc_conn_x1], [right_top, right_top], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([vc_conn_x2, right_x + right_width], [right_top, right_top], color=COLORS['wall'], lw=lw, zorder=5)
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

        # V_C chamber
        vc_width = 0.20
        vc_height = 0.18
        vc_x = right_x + (right_width - vc_width) / 2
        vc_y_bot = right_top + 0.015

        ax.fill([vc_x, vc_x + vc_width, vc_x + vc_width, vc_x],
                [vc_y_bot, vc_y_bot, vc_y_bot + vc_height, vc_y_bot + vc_height],
                color=gas_color, alpha=gas_alpha, zorder=2)

        conn_w = 0.04
        conn_x = vc_x + vc_width/2 - conn_w/2
        ax.fill([conn_x, conn_x + conn_w, conn_x + conn_w, conn_x],
                [right_top, right_top, vc_y_bot, vc_y_bot],
                color=gas_color, alpha=gas_alpha, zorder=2)

        ax.plot([vc_x, vc_x], [vc_y_bot, vc_y_bot + vc_height], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([vc_x, vc_x + vc_width], [vc_y_bot + vc_height, vc_y_bot + vc_height], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([vc_x + vc_width, vc_x + vc_width], [vc_y_bot + vc_height, vc_y_bot], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([vc_x, conn_x], [vc_y_bot, vc_y_bot], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([conn_x + conn_w, vc_x + vc_width], [vc_y_bot, vc_y_bot], color=COLORS['wall'], lw=lw, zorder=5)

        ax.text(vc_x + vc_width/2, vc_y_bot + vc_height/2, r'$V_C$',
                ha='center', va='center', fontsize=10, fontweight='bold',
                color='white' if compression > 0.5 else '#2c3e50')

        # V_out chamber with DF - uses same gas compression color as rest of valve
        vout_height = vout_y_top - vout_bottom_y

        if is_releasing:
            vout_liquid = 0.50 * vout_height
        else:
            vout_liquid = 0

        # Use same gas_color as rest of valve for uniform compression visualization
        gas_bottom = vout_bottom_y + vout_liquid if vout_liquid > 0 else vout_bottom_y
        ax.fill([vout_x_left, vout_x_right, vout_x_right, vout_x_left],
                [gas_bottom, gas_bottom, vout_y_top, vout_y_top],
                color=gas_color, alpha=gas_alpha, zorder=1)

        if vout_liquid > 0.01:
            ax.fill([vout_x_left, vout_x_right, vout_x_right, vout_x_left],
                    [vout_bottom_y, vout_bottom_y, vout_bottom_y + vout_liquid, vout_bottom_y + vout_liquid],
                    color=COLORS['liquid'], alpha=0.85, zorder=3)

        ax.plot([vout_x_left, vout_x_left], [vout_y_top, vout_bottom_y], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([vout_x_left, vout_x_right], [vout_bottom_y, vout_bottom_y], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([vout_x_right, vout_x_right], [vout_bottom_y, vout_y_top], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([vout_x_left, dn_x_left], [vout_y_top, vout_y_top], color=COLORS['wall'], lw=lw, zorder=5)
        ax.plot([dn_x_right, vout_x_right], [vout_y_top, vout_y_top], color=COLORS['wall'], lw=lw, zorder=5)

        # DF as circle inside V_out chamber
        if df_state == 'intact':
            df_color = COLORS['df']
            df_radius = 0.035
        elif df_state == 'dissolving':
            df_color = COLORS['df_dissolving']
            df_radius = 0.025  # Smaller when dissolving
        else:
            df_color = None

        if df_color:
            df_center_x = (vout_x_left + vout_x_right) / 2
            df_center_y = (vout_y_top + vout_bottom_y) / 2 + 0.02  # Slightly above center
            df_circle = Circle((df_center_x, df_center_y), df_radius,
                               facecolor=df_color, edgecolor='#c0392b', lw=1.5, zorder=7)
            ax.add_patch(df_circle)
            ax.text(df_center_x, df_center_y, 'DF', ha='center', va='center',
                    fontsize=7, fontweight='bold', color='white', zorder=8)

        ax.text((vout_x_left + vout_x_right)/2, vout_bottom_y + 0.03, r'$V_{out}$',
                ha='center', va='bottom', fontsize=9, fontweight='bold',
                color='white' if is_releasing else '#555')

        # Crest line - dotted across channel
        crest_y = h_y_bot
        ax.plot([right_x + right_width - 0.02, h_x2 + 0.02], [crest_y, crest_y],
                color=COLORS['crest'], lw=2, ls=':', zorder=9)
        ax.text(h_x2 + 0.04, crest_y, 'crest', ha='left', va='center', fontsize=9,
                color=COLORS['crest'], fontweight='bold', fontstyle='italic')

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

        # Radial arrow with Z marker
        r_arrow_x = left_x - 0.15
        r_arrow_top = total_height + 0.12
        r_arrow_bot = -iso_height - 0.05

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

        r0_vis_y = h_left_liq
        ax.plot([r_arrow_x - 0.03, r_arrow_x + 0.03], [r0_vis_y, r0_vis_y],
                color=COLORS['r0_color'], lw=3, zorder=6)
        ax.text(r_arrow_x - 0.06, r0_vis_y, r'$r_0$',
                ha='right', va='center', fontsize=13, fontweight='bold', color=COLORS['r0_color'],
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor=COLORS['r0_color'], alpha=0.9, lw=1.5))

        # r1 marker follows meniscus position
        # r1 can never be above r0 (smaller radial position) - constrain to r0 max
        r1_vis_y = meniscus_y if meniscus_y < right_top else crest_y_level
        r1_vis_y = min(r1_vis_y, r0_vis_y)

        ax.plot([r_arrow_x - 0.03, r_arrow_x + 0.03], [r1_vis_y, r1_vis_y],
                color=COLORS['crest'], lw=3, zorder=6)
        ax.text(r_arrow_x - 0.06, r1_vis_y, r'$r_1$',
                ha='right', va='center', fontsize=13, fontweight='bold', color=COLORS['crest'],
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor=COLORS['crest'], alpha=0.9, lw=1.5))

        # Crest marker on radial axis
        crest_marker_y = crest_y
        ax.plot([r_arrow_x - 0.03, r_arrow_x + 0.03], [crest_marker_y, crest_marker_y],
                color='#8e44ad', lw=3, zorder=6)
        ax.text(r_arrow_x - 0.06, crest_marker_y, 'crest',
                ha='right', va='center', fontsize=11, fontweight='bold', color='#8e44ad',
                fontstyle='italic',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='#8e44ad',
                         alpha=0.9, lw=1.5))

        # Flow arrows
        if is_releasing:
            ax.annotate('', xy=(right_x + right_width/2, right_top - 0.08),
                        xytext=(right_x + right_width/2, 0.15),
                        arrowprops=dict(arrowstyle='->', color='white', lw=2, mutation_scale=12))

        # Status badge
        if is_releasing:
            status = "OPEN"
            status_color = '#27ae60'
        elif is_threshold:
            status = "THRESHOLD"
            status_color = '#f39c12'
        else:
            status = "CLOSED"
            status_color = '#e74c3c'

        ax.text(0, -iso_height - 0.12, status,
                ha='center', va='top', fontsize=14, fontweight='bold', color=status_color,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=status_color, lw=2.5))

        ax.set_title(f'CP-DF Siphon Valve (HIGH-PASS)\nf = {freq:.1f} Hz  |  f_crit = {f_crit:.1f} Hz',
                     fontsize=11, fontweight='bold', color='#2c3e50', pad=10)

        ax.set_xlim(-0.72, 0.85)
        ax.set_ylim(-0.32, total_height + 0.26)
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

        state_text = 'OPEN' if is_open else ('THRESHOLD' if abs(freq - f_crit) / f_crit < 0.15 else 'CLOSED')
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
        p0_kpa = P0 / 1000  # Atmospheric pressure in kPa

        # Absolute pressures: p = p₀ + Δp
        p_pneu_abs_kpa = p0_kpa + self.p_pneumatic / 1000
        p_cf_abs_kpa = p0_kpa + self.p_cf / 1000

        ax.axhline(p_pneu_abs_kpa, color=COLORS['cap_arrow'], lw=2.5, label=r'$p_0 + \Delta p_V$ (pneumatic)')
        ax.plot(self.freqs, p_cf_abs_kpa, color=COLORS['cf_arrow'], lw=2.5, label=r'$p_0 + \Delta p_{\omega}$ (centrifugal)')

        # Atmospheric reference line
        ax.axhline(p0_kpa, color='#888', lw=1, ls='--', alpha=0.5)
        ax.text(0.5, p0_kpa - 0.3, r'$p_0$ = 101.3 kPa', fontsize=8, color='#888')

        ax.axvline(f_crit, color=COLORS['crest'], ls='--', lw=2, alpha=0.8)

        ymin = p0_kpa - 0.5
        ymax = max(p_pneu_abs_kpa, p_cf_abs_kpa.max()) + 0.5
        ax.text(f_crit + 0.5, ymax - 0.8, f'$f_{{crit}}$ = {f_crit:.1f} Hz',
                fontsize=10, color=COLORS['crest'], fontweight='bold')

        ax.axvline(freq, color='gray', ls=':', lw=1.5, alpha=0.7)

        ax.plot(freq, p_pneu_abs_kpa, 'o', color=COLORS['cap_arrow'], ms=10, zorder=10,
                markeredgecolor='white', markeredgewidth=1.5)

        idx = np.argmin(np.abs(self.freqs - freq))
        p_cf_at_f = p_cf_abs_kpa[idx]
        ax.plot(freq, p_cf_at_f, 'o', color=COLORS['cf_arrow'], ms=10, zorder=10,
                markeredgecolor='white', markeredgewidth=1.5)

        # Region labels - same level, away from line
        label_y = p_pneu_abs_kpa + 0.5
        ax.text(f_crit / 2, label_y, 'CLOSED',
                ha='center', va='center', fontsize=12, color=COLORS['cap_arrow'], fontweight='bold')
        ax.text(f_crit + (50 - f_crit) / 2, label_y, 'OPEN',
                ha='center', va='center', fontsize=12, color=COLORS['cf_arrow'], fontweight='bold')

        ax.set_xlabel('Frequency (Hz)', fontsize=11)
        ax.set_ylabel('Absolute Pressure (kPa)', fontsize=11)
        ax.set_title('Pressure Balance (Eq. 23) - HIGH-PASS', fontsize=11, fontweight='bold', color='#2c3e50')
        ax.legend(loc='upper right', fontsize=9)
        ax.set_xlim(0, 50)
        ax.set_ylim(ymin, ymax)

    def show(self):
        plt.show()


def show_with_params(R_val=30e-3, Z_val=10e-3, V_C_val=200e-9, U0_val=100e-9):
    """Launch viewer with custom parameters (callable from optimizer)."""
    global R, Z, V_C, U0, U_ISO, A_siphon
    R = R_val
    Z = Z_val
    V_C = V_C_val
    U0 = U0_val
    viewer = CPDFSiphonViewer()
    plt.show()


if __name__ == '__main__':
    viewer = CPDFSiphonViewer()
    viewer.show()
