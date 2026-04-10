"""
Generate All FYP Figures for Lab-on-a-Disc Valve Digital Twins
==============================================================

This script generates publication-ready figures for all valve types:
1. Capillary Burst Valve (HIGH-PASS) - Eq. 12
2. Capillary Siphon Valve (LOW-PASS) - Eq. 19
3. CP-DF Siphon Valve (HIGH-PASS) - Eq. 23

Output: PNG and PDF files saved to ~/Downloads/FYP_Figures/

Author: Sam (DCU FYP)
Based on Ducree 2021, Microsystems & Nanoengineering 7:104
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon
from matplotlib.gridspec import GridSpec
import os
from datetime import datetime

# Create output directory
OUTPUT_DIR = os.path.join(os.path.expanduser('~'), 'Downloads', 'FYP_Figures')
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("GENERATING FYP FIGURES FOR LAB-ON-A-DISC VALVE DIGITAL TWINS")
print(f"Output directory: {OUTPUT_DIR}")
print("=" * 70)

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================
RHO = 1000.0
P_ATM = 101325.0
SIGMA = 0.072

# Color scheme
COLORS = {
    'liquid': '#3498db',
    'headspace': '#f8f9fa',
    'wall': '#2c3e50',
    'disc': '#ecf0f1',
    'constriction': '#e74c3c',
    'cf_arrow': '#e74c3c',
    'cap_arrow': '#9b59b6',
    'gas_light': '#a8e6cf',
    'metered': '#2ecc71',
    'residual': '#e67e22',
    'crest': '#9b59b6',
    'text': '#2c3e50',
}


def save_figure(fig, name):
    """Save figure as PNG and PDF."""
    png_path = os.path.join(OUTPUT_DIR, f'{name}.png')
    pdf_path = os.path.join(OUTPUT_DIR, f'{name}.pdf')

    fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(pdf_path, bbox_inches='tight', facecolor='white')

    print(f"  Saved: {name}.png, {name}.pdf")
    plt.close(fig)


# =============================================================================
# FIGURE 1: CAPILLARY BURST VALVE SCHEMATIC (Eq. 12)
# =============================================================================
def generate_capillary_burst_schematic():
    """Generate clean schematic of Capillary Burst valve."""
    print("\n1. Generating Capillary Burst Valve schematic...")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle('Capillary Burst Valve (HIGH-PASS) - Ducree 2021, Eq. 12',
                 fontsize=14, fontweight='bold')

    states = [
        {'name': 'RETAIN', 'f': 5.0, 'inlet_fill': 0.8, 'outlet_fill': 0.0, 'color': '#9b59b6'},
        {'name': 'THRESHOLD', 'f': 18.0, 'inlet_fill': 0.5, 'outlet_fill': 0.3, 'color': '#f39c12'},
        {'name': 'BURST', 'f': 30.0, 'inlet_fill': 0.2, 'outlet_fill': 0.7, 'color': '#27ae60'},
    ]

    for ax, state in zip(axes, states):
        ax.set_xlim(-0.3, 0.8)
        ax.set_ylim(-0.3, 1.4)
        ax.set_aspect('equal')
        ax.axis('off')

        # Dimensions
        ch_w = 0.4
        constr_w = 0.12
        x_l, x_r = 0.0, ch_w
        x_c = ch_w / 2
        x_cl, x_cr = x_c - constr_w/2, x_c + constr_w/2

        y_top = 1.2
        y_R = 0.5
        y_constr_bot = 0.35
        y_out_bot = 0.0

        inlet_h = (y_top - y_R) * state['inlet_fill']
        outlet_h = (y_constr_bot - y_out_bot) * state['outlet_fill']

        lw = 2

        # Walls
        ax.plot([x_l, x_l], [y_top, y_R], color=COLORS['wall'], lw=lw)
        ax.plot([x_r, x_r], [y_top, y_R], color=COLORS['wall'], lw=lw)
        ax.plot([x_l, x_r], [y_top, y_top], color=COLORS['wall'], lw=lw)

        # Constriction (red)
        ax.plot([x_l, x_cl], [y_R, y_R], color=COLORS['constriction'], lw=lw+1)
        ax.plot([x_r, x_cr], [y_R, y_R], color=COLORS['constriction'], lw=lw+1)
        ax.plot([x_cl, x_cl], [y_R, y_constr_bot], color=COLORS['constriction'], lw=lw+1)
        ax.plot([x_cr, x_cr], [y_R, y_constr_bot], color=COLORS['constriction'], lw=lw+1)
        ax.plot([x_cl, x_l], [y_constr_bot, y_constr_bot], color=COLORS['constriction'], lw=lw+1)
        ax.plot([x_cr, x_r], [y_constr_bot, y_constr_bot], color=COLORS['constriction'], lw=lw+1)

        # Outlet walls
        ax.plot([x_l, x_l], [y_constr_bot, y_out_bot], color=COLORS['wall'], lw=lw)
        ax.plot([x_r, x_r], [y_constr_bot, y_out_bot], color=COLORS['wall'], lw=lw)
        ax.plot([x_l, x_r], [y_out_bot, y_out_bot], color=COLORS['wall'], lw=lw)

        # Fill inlet
        if inlet_h > 0.01:
            color = COLORS['residual'] if state['name'] == 'BURST' else COLORS['liquid']
            ax.fill([x_l+0.02, x_r-0.02, x_r-0.02, x_l+0.02],
                    [y_R, y_R, y_R + inlet_h, y_R + inlet_h],
                    color=color, alpha=0.9)

        # Fill outlet
        if outlet_h > 0.01:
            ax.fill([x_l+0.02, x_r-0.02, x_r-0.02, x_l+0.02],
                    [y_out_bot+0.02, y_out_bot+0.02, y_out_bot + outlet_h, y_out_bot + outlet_h],
                    color=COLORS['metered'], alpha=0.9)

        # Flow arrow
        if state['name'] in ['THRESHOLD', 'BURST']:
            ax.annotate('', xy=(x_c, y_constr_bot + 0.05), xytext=(x_c, y_R + inlet_h * 0.5),
                       arrowprops=dict(arrowstyle='->', color='white', lw=2))

        # Labels
        ax.text(x_c, y_R + (y_top - y_R)/2, r'$U_0$', ha='center', va='center',
                fontsize=12, color='white', fontweight='bold')
        ax.text(x_c, (y_constr_bot + y_out_bot)/2, r'$V_{out}$', ha='center', va='center',
                fontsize=10, color='#555')
        ax.text(x_cr + 0.05, (y_R + y_constr_bot)/2, r'$D$', ha='left', va='center',
                fontsize=10, color=COLORS['constriction'], fontweight='bold')

        # State badge
        ax.text(x_c, y_out_bot - 0.08, state['name'], ha='center', va='top',
                fontsize=12, fontweight='bold', color=state['color'],
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=state['color'], lw=2))

        ax.set_title(f"f = {state['f']:.0f} Hz", fontsize=11, fontweight='bold')

    # Add equation
    fig.text(0.5, 0.02, r'$\Omega_\Theta = \sqrt{\frac{-4\sigma\cos\Theta}{\rho \bar{r} \Delta r D}}$ (Eq. 12) | HIGH-PASS: Bursts ABOVE $f_{crit}$',
             ha='center', fontsize=11, style='italic')

    plt.tight_layout(rect=[0, 0.06, 1, 0.95])
    save_figure(fig, 'capillary_burst_schematic')


# =============================================================================
# FIGURE 2: CAPILLARY SIPHON VALVE SCHEMATIC (Eq. 19)
# =============================================================================
def generate_capillary_siphon_schematic():
    """Generate clean schematic of Capillary Siphon valve."""
    print("\n2. Generating Capillary Siphon Valve schematic...")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle('Capillary Siphon Valve (LOW-PASS) - Ducree 2021, Eq. 19',
                 fontsize=14, fontweight='bold')

    states = [
        {'name': 'OPEN', 'f': 2.0, 'inlet_fill': 0.4, 'siphon_fill': True, 'color': '#27ae60'},
        {'name': 'THRESHOLD', 'f': 8.0, 'inlet_fill': 0.6, 'siphon_fill': True, 'color': '#f39c12'},
        {'name': 'CLOSED', 'f': 15.0, 'inlet_fill': 0.8, 'siphon_fill': False, 'color': '#e74c3c'},
    ]

    for ax, state in zip(axes, states):
        ax.set_xlim(-0.5, 0.9)
        ax.set_ylim(-0.25, 1.1)
        ax.set_aspect('equal')
        ax.axis('off')

        # Dimensions
        left_w = 0.22
        right_w = 0.16
        iso_h = 0.06
        gap = 0.28
        total_h = 0.7

        left_x = -gap/2 - left_w
        right_x = gap/2

        lw = 1.8

        # Isoradial channel
        iso_left = left_x
        iso_right = right_x + right_w
        ax.fill([iso_left, iso_right, iso_right, iso_left], [-iso_h, -iso_h, 0, 0],
                color=COLORS['liquid'], alpha=0.8)
        ax.plot([iso_left, iso_left, iso_right, iso_right], [0, -iso_h, -iso_h, 0],
                color=COLORS['wall'], lw=lw)

        # Left chamber (inlet)
        inlet_h = total_h * state['inlet_fill']
        ax.fill([left_x+0.01, left_x+left_w-0.01, left_x+left_w-0.01, left_x+0.01],
                [0, 0, inlet_h, inlet_h], color=COLORS['liquid'], alpha=0.9)
        ax.fill([left_x+0.01, left_x+left_w-0.01, left_x+left_w-0.01, left_x+0.01],
                [inlet_h, inlet_h, total_h, total_h], color=COLORS['headspace'], alpha=0.6)
        ax.plot([left_x, left_x, left_x+left_w, left_x+left_w],
                [total_h, 0, 0, total_h], color=COLORS['wall'], lw=lw)

        # Right chamber (siphon inbound)
        siphon_h = total_h * 0.85
        if state['siphon_fill']:
            ax.fill([right_x+0.01, right_x+right_w-0.01, right_x+right_w-0.01, right_x+0.01],
                    [0, 0, siphon_h*0.6, siphon_h*0.6], color=COLORS['liquid'], alpha=0.9)
        ax.fill([right_x+0.01, right_x+right_w-0.01, right_x+right_w-0.01, right_x+0.01],
                [siphon_h*0.6 if state['siphon_fill'] else 0, siphon_h*0.6 if state['siphon_fill'] else 0, siphon_h, siphon_h],
                color=COLORS['gas_light'], alpha=0.7)
        ax.plot([right_x, right_x, right_x+right_w, right_x+right_w],
                [siphon_h, 0, 0, siphon_h], color=COLORS['wall'], lw=lw)

        # Crest marker
        ax.plot([right_x-0.02, right_x+right_w+0.02], [siphon_h, siphon_h],
                color=COLORS['crest'], lw=3)
        ax.text(right_x+right_w+0.04, siphon_h, 'crest', fontsize=8, color=COLORS['crest'],
                va='center', fontstyle='italic')

        # Siphon outlet path (simplified)
        ch_w = right_w / 2.5
        h_x1 = right_x + right_w
        h_x2 = h_x1 + 0.18
        h_y_top = siphon_h
        h_y_bot = siphon_h - ch_w

        siphon_color = COLORS['liquid'] if state['siphon_fill'] else COLORS['gas_light']
        ax.fill([h_x1, h_x2, h_x2, h_x1], [h_y_bot, h_y_bot, h_y_top, h_y_top],
                color=siphon_color, alpha=0.8)
        ax.plot([h_x1, h_x2, h_x2], [h_y_top, h_y_top, h_y_bot], color=COLORS['wall'], lw=lw)
        ax.plot([h_x1, h_x2-ch_w], [h_y_bot, h_y_bot], color=COLORS['wall'], lw=lw)

        # V_out chamber
        vout_w = 0.15
        vout_h = 0.12
        vout_x = h_x2 - ch_w/2 - vout_w/2
        vout_y = -0.05
        ax.fill([vout_x, vout_x+vout_w, vout_x+vout_w, vout_x],
                [vout_y, vout_y, vout_y+vout_h, vout_y+vout_h],
                color=COLORS['liquid'] if state['siphon_fill'] else COLORS['headspace'], alpha=0.7)
        ax.plot([vout_x, vout_x, vout_x+vout_w, vout_x+vout_w, vout_x],
                [vout_y+vout_h, vout_y, vout_y, vout_y+vout_h, vout_y+vout_h],
                color=COLORS['wall'], lw=lw)
        ax.text(vout_x+vout_w/2, vout_y+vout_h/2, r'$V_{out}$', ha='center', va='center',
                fontsize=8, color='#555')

        # Labels
        ax.text(left_x+left_w/2, inlet_h/2, r'$U_0$', ha='center', va='center',
                fontsize=11, color='white', fontweight='bold')

        # Flow arrow
        if state['siphon_fill']:
            ax.annotate('', xy=(right_x+right_w/2, siphon_h-0.05),
                        xytext=(left_x+left_w/2, inlet_h*0.6),
                        arrowprops=dict(arrowstyle='->', color='white', lw=1.5,
                                       connectionstyle='arc3,rad=-0.2'))

        # State badge
        ax.text((left_x + right_x + right_w)/2, -iso_h - 0.1, state['name'],
                ha='center', va='top', fontsize=12, fontweight='bold', color=state['color'],
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=state['color'], lw=2))

        ax.set_title(f"f = {state['f']:.0f} Hz", fontsize=11, fontweight='bold')

    # Add equation
    fig.text(0.5, 0.02, r'$\Omega_{cps} = \sqrt{\frac{4\sigma\cos\Theta}{\rho \bar{r} \Delta r D_h}}$ (Eq. 19) | LOW-PASS: Releases BELOW $f_{crit}$',
             ha='center', fontsize=11, style='italic')

    plt.tight_layout(rect=[0, 0.06, 1, 0.95])
    save_figure(fig, 'capillary_siphon_schematic')


# =============================================================================
# FIGURE 3: CP-DF SIPHON VALVE SCHEMATIC (Eq. 23)
# =============================================================================
def generate_cpdf_schematic():
    """Generate clean schematic of CP-DF Siphon valve."""
    print("\n3. Generating CP-DF Siphon Valve schematic...")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle('CP-DF Siphon Valve (HIGH-PASS) - Ducree 2021, Eq. 23',
                 fontsize=14, fontweight='bold')

    states = [
        {'name': 'RETAIN', 'f': 5.0, 'gas_compressed': False, 'releasing': False, 'color': '#9b59b6'},
        {'name': 'DF DISSOLVE', 'f': 22.0, 'gas_compressed': True, 'releasing': False, 'color': '#f39c12'},
        {'name': 'RELEASE', 'f': 30.0, 'gas_compressed': True, 'releasing': True, 'color': '#27ae60'},
    ]

    for ax, state in zip(axes, states):
        ax.set_xlim(-0.5, 0.9)
        ax.set_ylim(-0.3, 1.2)
        ax.set_aspect('equal')
        ax.axis('off')

        # Dimensions
        left_w = 0.22
        right_w = 0.18
        vc_w = 0.20
        iso_h = 0.06
        gap = 0.25
        total_h = 0.75

        left_x = -gap/2 - left_w
        right_x = gap/2
        vc_x = right_x + right_w + 0.08

        lw = 1.8

        # Isoradial channel
        iso_left = left_x
        iso_right = right_x + right_w
        ax.fill([iso_left, iso_right, iso_right, iso_left], [-iso_h, -iso_h, 0, 0],
                color=COLORS['liquid'], alpha=0.8)
        ax.plot([iso_left, iso_left, iso_right, iso_right], [0, -iso_h, -iso_h, 0],
                color=COLORS['wall'], lw=lw)

        # Left chamber (inlet U0)
        inlet_fill = 0.5 if state['releasing'] else 0.75
        inlet_h = total_h * inlet_fill
        ax.fill([left_x+0.01, left_x+left_w-0.01, left_x+left_w-0.01, left_x+0.01],
                [0, 0, inlet_h, inlet_h], color=COLORS['liquid'], alpha=0.9)
        ax.fill([left_x+0.01, left_x+left_w-0.01, left_x+left_w-0.01, left_x+0.01],
                [inlet_h, inlet_h, total_h, total_h], color=COLORS['headspace'], alpha=0.6)
        ax.plot([left_x, left_x, left_x+left_w, left_x+left_w],
                [total_h, 0, 0, total_h], color=COLORS['wall'], lw=lw)
        ax.text(left_x+left_w/2, inlet_h/2, r'$U_0$', ha='center', va='center',
                fontsize=11, color='white', fontweight='bold')

        # Right chamber (siphon inbound)
        siphon_h = total_h * 0.9
        siphon_fill = 0.7 if state['releasing'] else 0.3
        ax.fill([right_x+0.01, right_x+right_w-0.01, right_x+right_w-0.01, right_x+0.01],
                [0, 0, siphon_h*siphon_fill, siphon_h*siphon_fill], color=COLORS['liquid'], alpha=0.9)
        ax.fill([right_x+0.01, right_x+right_w-0.01, right_x+right_w-0.01, right_x+0.01],
                [siphon_h*siphon_fill, siphon_h*siphon_fill, siphon_h, siphon_h],
                color=COLORS['gas_light'], alpha=0.7)
        ax.plot([right_x, right_x, right_x+right_w, right_x+right_w],
                [siphon_h, 0, 0, siphon_h], color=COLORS['wall'], lw=lw)

        # Crest marker
        ax.plot([right_x-0.02, right_x+right_w+0.02], [siphon_h, siphon_h],
                color=COLORS['crest'], lw=3)

        # Compression chamber V_C
        vc_h = 0.35
        vc_fill = 0.4 if state['gas_compressed'] else 0.8
        ax.fill([vc_x+0.01, vc_x+vc_w-0.01, vc_x+vc_w-0.01, vc_x+0.01],
                [0, 0, vc_h*vc_fill, vc_h*vc_fill], color=COLORS['gas_light'], alpha=0.8)
        ax.plot([vc_x, vc_x, vc_x+vc_w, vc_x+vc_w, vc_x],
                [vc_h, 0, 0, vc_h, vc_h], color=COLORS['wall'], lw=lw)
        ax.text(vc_x+vc_w/2, vc_h*vc_fill/2, r'$V_C$', ha='center', va='center',
                fontsize=10, color='#155724', fontweight='bold')

        # DF membrane (dashed if dissolved)
        df_y = siphon_h * 0.5
        if state['name'] == 'RETAIN':
            ax.plot([right_x+right_w, vc_x], [df_y, df_y],
                    color='#e74c3c', lw=3, solid_capstyle='round')
            ax.text((right_x+right_w+vc_x)/2, df_y+0.04, 'DF', ha='center', fontsize=8,
                    color='#e74c3c', fontweight='bold')
        else:
            ax.plot([right_x+right_w, vc_x], [df_y, df_y],
                    color='#e74c3c', lw=2, ls='--', alpha=0.5)

        # Connection to V_C
        ax.plot([right_x+right_w, vc_x], [df_y-0.03, df_y-0.03], color=COLORS['wall'], lw=lw)
        ax.plot([right_x+right_w, vc_x], [df_y+0.03, df_y+0.03], color=COLORS['wall'], lw=lw)

        # V_out chamber
        vout_w = 0.15
        vout_h = 0.12
        vout_x = right_x + right_w/2 - vout_w/2
        vout_y = -0.18
        vout_fill = 0.6 if state['releasing'] else 0.0
        if vout_fill > 0:
            ax.fill([vout_x, vout_x+vout_w, vout_x+vout_w, vout_x],
                    [vout_y, vout_y, vout_y+vout_h*vout_fill, vout_y+vout_h*vout_fill],
                    color=COLORS['metered'], alpha=0.8)
        ax.plot([vout_x, vout_x, vout_x+vout_w, vout_x+vout_w, vout_x],
                [vout_y+vout_h, vout_y, vout_y, vout_y+vout_h, vout_y+vout_h],
                color=COLORS['wall'], lw=lw)
        ax.text(vout_x+vout_w/2, vout_y+vout_h/2, r'$V_{out}$', ha='center', va='center',
                fontsize=8, color='#555')

        # Flow arrow
        if state['releasing']:
            ax.annotate('', xy=(right_x+right_w/2, siphon_h-0.05),
                        xytext=(left_x+left_w/2, inlet_h*0.6),
                        arrowprops=dict(arrowstyle='->', color='white', lw=1.5,
                                       connectionstyle='arc3,rad=-0.2'))

        # State badge
        ax.text((left_x + vc_x + vc_w)/2, vout_y - 0.06, state['name'],
                ha='center', va='top', fontsize=11, fontweight='bold', color=state['color'],
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=state['color'], lw=2))

        ax.set_title(f"f = {state['f']:.0f} Hz", fontsize=11, fontweight='bold')

    # Add equation
    fig.text(0.5, 0.02, r'$\Omega^2 = \frac{P_0 \cdot A \cdot Z}{\rho \cdot \bar{r} \cdot \Delta r \cdot V_C}$ (Eq. 23) | HIGH-PASS: Releases ABOVE $f_{crit}$ (DF dissolves)',
             ha='center', fontsize=11, style='italic')

    plt.tight_layout(rect=[0, 0.06, 1, 0.95])
    save_figure(fig, 'cpdf_siphon_schematic')


# =============================================================================
# FIGURE 4: VALVE COMPARISON (HIGH-PASS vs LOW-PASS)
# =============================================================================
def generate_valve_comparison():
    """Generate comparison figure showing all valve types."""
    print("\n4. Generating Valve Type Comparison figure...")

    fig = plt.figure(figsize=(14, 8))

    gs = GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.3,
                  top=0.90, bottom=0.12, left=0.08, right=0.95)

    # Top row: Schematics
    valve_info = [
        ('Capillary Siphon\n(LOW-PASS)', 'Eq. 19', '#9b59b6', '~8 Hz'),
        ('Capillary Burst\n(HIGH-PASS)', 'Eq. 12', '#e74c3c', '~18 Hz'),
        ('CP-DF Siphon\n(HIGH-PASS)', 'Eq. 23', '#27ae60', '~22 Hz'),
    ]

    for i, (name, eq, color, f_crit) in enumerate(valve_info):
        ax = fig.add_subplot(gs[0, i])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')

        # Valve box
        rect = plt.Rectangle((0.1, 0.2), 0.8, 0.6, fill=True, facecolor='#f8f9fa',
                              edgecolor=color, linewidth=3)
        ax.add_patch(rect)

        ax.text(0.5, 0.65, name, ha='center', va='center', fontsize=12, fontweight='bold')
        ax.text(0.5, 0.45, eq, ha='center', va='center', fontsize=11, color=color)
        ax.text(0.5, 0.30, f'$f_{{crit}}$ {f_crit}', ha='center', va='center', fontsize=10)

        # Behavior indicator
        if 'LOW' in name:
            ax.text(0.5, 0.05, 'Opens BELOW $f_{crit}$', ha='center', fontsize=9, color=color)
        else:
            ax.text(0.5, 0.05, 'Opens ABOVE $f_{crit}$', ha='center', fontsize=9, color=color)

    # Bottom: Frequency response curves
    ax_freq = fig.add_subplot(gs[1, :])

    f = np.linspace(0, 35, 200)

    # Capillary Siphon (LOW-PASS) - open below 8 Hz
    cap_siphon = 1 - 1/(1 + np.exp(-0.8*(f - 8)))
    ax_freq.fill_between(f, 0, cap_siphon, alpha=0.3, color='#9b59b6')
    ax_freq.plot(f, cap_siphon, '-', lw=2.5, color='#9b59b6', label='Capillary Siphon (LOW-PASS)')

    # Capillary Burst (HIGH-PASS) - open above 18 Hz
    cap_burst = 1/(1 + np.exp(-0.8*(f - 18)))
    ax_freq.fill_between(f, 0, cap_burst, alpha=0.3, color='#e74c3c')
    ax_freq.plot(f, cap_burst, '-', lw=2.5, color='#e74c3c', label='Capillary Burst (HIGH-PASS)')

    # CP-DF (HIGH-PASS) - open above 22 Hz
    cpdf = 1/(1 + np.exp(-0.8*(f - 22)))
    ax_freq.fill_between(f, 0, cpdf, alpha=0.3, color='#27ae60')
    ax_freq.plot(f, cpdf, '-', lw=2.5, color='#27ae60', label='CP-DF Siphon (HIGH-PASS)')

    # Critical frequency markers
    ax_freq.axvline(8, color='#9b59b6', ls='--', lw=1.5, alpha=0.7)
    ax_freq.axvline(18, color='#e74c3c', ls='--', lw=1.5, alpha=0.7)
    ax_freq.axvline(22, color='#27ae60', ls='--', lw=1.5, alpha=0.7)

    ax_freq.set_xlabel('Spin Frequency (Hz)', fontsize=11)
    ax_freq.set_ylabel('Valve Open Probability', fontsize=11)
    ax_freq.set_xlim(0, 35)
    ax_freq.set_ylim(0, 1.1)
    ax_freq.legend(loc='upper left', fontsize=9)
    ax_freq.grid(True, alpha=0.3)
    ax_freq.set_title('Valve Response Characteristics', fontsize=12, fontweight='bold')

    fig.suptitle('Lab-on-a-Disc Valve Types Comparison\nDucree 2021, Microsystems & Nanoengineering 7:104',
                 fontsize=14, fontweight='bold')

    save_figure(fig, 'valve_comparison')


# =============================================================================
# FIGURE 5: PHYSICS EQUATIONS SUMMARY
# =============================================================================
def generate_equations_summary():
    """Generate summary figure with all physics equations."""
    print("\n5. Generating Physics Equations Summary...")

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis('off')

    summary_text = """
    ════════════════════════════════════════════════════════════════════════════════════════
                           LAB-ON-A-DISC VALVE PHYSICS SUMMARY
                                    Ducree 2021
    ════════════════════════════════════════════════════════════════════════════════════════

    FUNDAMENTAL PRESSURES
    ─────────────────────────────────────────────────────────────────────────────────────────

    Centrifugal Pressure (Eq. 3):     $p_ω = ρ \\cdot \\bar{r} \\cdot Δr \\cdot ω^2$

    Capillary Pressure (Eq. 6):       $p_Θ = \\frac{4σ \\cos Θ}{D}$


    CRITICAL FREQUENCIES
    ─────────────────────────────────────────────────────────────────────────────────────────

    ┌─────────────────────┬────────────────────────────────────────┬────────────┬───────────┐
    │ Valve Type          │ Critical Frequency Equation            │ Behavior   │ Surface   │
    ├─────────────────────┼────────────────────────────────────────┼────────────┼───────────┤
    │ Capillary Siphon    │ $Ω = \\sqrt{\\frac{4σ\\cos Θ}{ρ \\bar{r} Δr D_h}}$      │ LOW-PASS  │ Hydrophilic │
    │ (Eq. 19)            │                                        │            │ θ < 90°   │
    ├─────────────────────┼────────────────────────────────────────┼────────────┼───────────┤
    │ Capillary Burst     │ $Ω = \\sqrt{\\frac{-4σ\\cos Θ}{ρ \\bar{r} Δr D}}$      │ HIGH-PASS │ Hydrophobic │
    │ (Eq. 12)            │                                        │            │ θ > 90°   │
    ├─────────────────────┼────────────────────────────────────────┼────────────┼───────────┤
    │ CP-DF Siphon        │ $Ω^2 = \\frac{P_0 \\cdot A \\cdot Z}{ρ \\bar{r} Δr V_C}$  │ HIGH-PASS │ Pneumatic   │
    │ (Eq. 23)            │                                        │            │           │
    └─────────────────────┴────────────────────────────────────────┴────────────┴───────────┘


    KEY PARAMETERS (Table 2)
    ─────────────────────────────────────────────────────────────────────────────────────────

    ρ = 1000 kg/m³ (water density)          σ = 0.072 N/m (surface tension)
    P₀ = 101325 Pa (atmospheric)            D_h = 2dw/(d+w) (hydraulic diameter)

    ════════════════════════════════════════════════════════════════════════════════════════
    """

    ax.text(0.5, 0.5, summary_text, ha='center', va='center', fontsize=10,
            fontfamily='monospace', transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='#f8f9fa', edgecolor='#2c3e50', lw=2))

    save_figure(fig, 'physics_equations_summary')


# =============================================================================
# FIGURE 6-8: INDIVIDUAL MONTE CARLO HISTOGRAMS FOR EACH VALVE
# =============================================================================
from scipy import stats
from scipy.stats import qmc

def latin_hypercube_samples(n_samples, param_ranges, seed=42):
    """Generate LHS samples."""
    n_params = len(param_ranges)
    param_names = list(param_ranges.keys())
    sampler = qmc.LatinHypercube(d=n_params, seed=seed)
    samples_unit = sampler.random(n=n_samples)
    samples = {}
    for i, name in enumerate(param_names):
        mean, std = param_ranges[name]
        samples[name] = stats.norm.ppf(samples_unit[:, i], loc=mean, scale=std)
        samples[name] = np.maximum(samples[name], mean * 0.1)
    return samples


def generate_capillary_burst_monte_carlo():
    """Generate Monte Carlo histogram for Capillary Burst valve."""
    print("\n6. Generating Capillary Burst Monte Carlo figure...")

    # Parameters
    R_INLET = 25e-3
    R_CONSTR = 30e-3
    WIDTH = 500e-6
    DEPTH = 1e-3
    D = 200e-6
    THETA = 120.0
    U0 = 2.0e-9

    def calc_f_crit(r_inlet, r_constr, width, depth, d, theta, u0):
        theta_rad = np.deg2rad(theta)
        cos_theta = np.cos(theta_rad)
        if cos_theta >= 0:
            return np.nan
        A = width * depth
        h = u0 / A
        r_rear = r_constr - h
        if r_rear < r_inlet:
            r_rear = r_inlet
        r_mean = 0.5 * (r_constr + r_rear)
        delta_r = r_constr - r_rear
        if delta_r <= 0:
            return np.nan
        num = -4.0 * SIGMA * cos_theta
        den = RHO * r_mean * delta_r * d
        if den <= 0:
            return np.nan
        return np.sqrt(num / den) / (2 * np.pi)

    # Monte Carlo
    n = 10000
    param_ranges = {
        'r_inlet': (R_INLET, R_INLET * 0.02),
        'r_constr': (R_CONSTR, R_CONSTR * 0.02),
        'width': (WIDTH, WIDTH * 0.05),
        'depth': (DEPTH, DEPTH * 0.05),
        'd': (D, D * 0.08),
        'theta': (THETA, THETA * 0.10),
        'u0': (U0, U0 * 0.05),
    }
    samples = latin_hypercube_samples(n, param_ranges)

    f_samples = np.array([
        calc_f_crit(samples['r_inlet'][i], samples['r_constr'][i],
                    samples['width'][i], samples['depth'][i],
                    samples['d'][i], samples['theta'][i], samples['u0'][i])
        for i in range(n)
    ])
    f_valid = f_samples[~np.isnan(f_samples)]

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    n_bins, bins, patches = ax.hist(f_valid, bins=50, density=True, color='#e74c3c',
                                     alpha=0.7, edgecolor='white')

    mu, sigma = np.mean(f_valid), np.std(f_valid)
    x = np.linspace(f_valid.min(), f_valid.max(), 100)
    ax.plot(x, stats.norm.pdf(x, mu, sigma), 'k-', lw=2, label='Normal fit')

    ax.axvline(mu, color='#2c3e50', ls='--', lw=2, label=f'Mean: {mu:.1f} Hz')
    ax.axvspan(np.percentile(f_valid, 5), np.percentile(f_valid, 95),
               alpha=0.2, color='#9b59b6', label='90% CI')

    ax.set_xlabel('Critical Frequency $f_{crit}$ (Hz)', fontsize=12)
    ax.set_ylabel('Probability Density', fontsize=12)
    ax.set_title('Capillary Burst Valve (HIGH-PASS) - Monte Carlo Analysis\n'
                 f'Eq. 12 | n={n:,} | $\\mu$={mu:.1f} Hz, $\\sigma$={sigma:.2f} Hz',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    # Stats box
    stats_text = f'Mean: {mu:.2f} Hz\nStd: {sigma:.2f} Hz\nCV: {sigma/mu*100:.1f}%\n' \
                 f'90% CI: [{np.percentile(f_valid,5):.1f}, {np.percentile(f_valid,95):.1f}] Hz'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
            va='top', ha='left', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

    plt.tight_layout()
    save_figure(fig, 'monte_carlo_capillary_burst')


def generate_capillary_siphon_monte_carlo():
    """Generate Monte Carlo histogram for Capillary Siphon valve."""
    print("\n7. Generating Capillary Siphon Monte Carlo figure...")

    # Parameters (matched to polished valve)
    R = 30e-3
    Z = 10e-3
    D_SIPHON = 0.5e-3
    W_SIPHON = 0.8e-3
    THETA = 30.0
    U0 = 100e-9

    def calc_f_crit(r, z, d, w, theta, u0):
        theta_rad = np.deg2rad(theta)
        D_h = 2 * d * w / (d + w)
        d0, w0 = 1e-3, 5e-3
        A0 = d0 * w0
        L_iso = 15e-3
        U_iso = L_iso * d * w
        U_inlet = u0 - U_iso
        if U_inlet > 0:
            r0 = r - U_inlet / A0
        else:
            r0 = r
        r_front = r - z
        delta_r = r - r_front
        r_bar = 0.5 * (r0 + r_front)
        if delta_r <= 0 or r_bar <= 0:
            return np.nan
        num = 4 * SIGMA * np.cos(theta_rad)
        den = D_h * RHO * r_bar * abs(delta_r)
        if den <= 0 or num <= 0:
            return np.nan
        return np.sqrt(num / den) / (2 * np.pi)

    # Monte Carlo
    n = 10000
    param_ranges = {
        'r': (R, R * 0.02),
        'z': (Z, Z * 0.03),
        'd': (D_SIPHON, D_SIPHON * 0.05),
        'w': (W_SIPHON, W_SIPHON * 0.05),
        'theta': (THETA, THETA * 0.15),
        'u0': (U0, U0 * 0.05),
    }
    samples = latin_hypercube_samples(n, param_ranges)

    f_samples = np.array([
        calc_f_crit(samples['r'][i], samples['z'][i], samples['d'][i],
                    samples['w'][i], samples['theta'][i], samples['u0'][i])
        for i in range(n)
    ])
    f_valid = f_samples[~np.isnan(f_samples)]

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(f_valid, bins=50, density=True, color='#9b59b6', alpha=0.7, edgecolor='white')

    mu, sigma = np.mean(f_valid), np.std(f_valid)
    x = np.linspace(f_valid.min(), f_valid.max(), 100)
    ax.plot(x, stats.norm.pdf(x, mu, sigma), 'k-', lw=2, label='Normal fit')

    ax.axvline(mu, color='#2c3e50', ls='--', lw=2, label=f'Mean: {mu:.1f} Hz')
    ax.axvspan(np.percentile(f_valid, 5), np.percentile(f_valid, 95),
               alpha=0.2, color='#27ae60', label='90% CI')

    ax.set_xlabel('Critical Frequency $f_{crit}$ (Hz)', fontsize=12)
    ax.set_ylabel('Probability Density', fontsize=12)
    ax.set_title('Capillary Siphon Valve (LOW-PASS) - Monte Carlo Analysis\n'
                 f'Eq. 19 | n={n:,} | $\\mu$={mu:.1f} Hz, $\\sigma$={sigma:.2f} Hz',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    stats_text = f'Mean: {mu:.2f} Hz\nStd: {sigma:.2f} Hz\nCV: {sigma/mu*100:.1f}%\n' \
                 f'90% CI: [{np.percentile(f_valid,5):.1f}, {np.percentile(f_valid,95):.1f}] Hz'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
            va='top', ha='left', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

    plt.tight_layout()
    save_figure(fig, 'monte_carlo_capillary_siphon')


def generate_cpdf_monte_carlo():
    """Generate Monte Carlo histogram for CP-DF valve."""
    print("\n8. Generating CP-DF Siphon Monte Carlo figure...")

    # Parameters
    R = 30e-3
    Z = 10e-3
    V_C = 200e-9
    U0 = 100e-9

    d0, w0 = 1e-3, 5e-3
    A0 = d0 * w0
    L_ISO = 15e-3
    d_siphon, w_siphon = 0.5e-3, 0.8e-3
    A_siphon = d_siphon * w_siphon
    U_ISO = d0 * 1e-3 * L_ISO

    def calc_f_crit(r, z, vc, u0, rho):
        r_crest = r - z
        r0 = r - (u0 - U_ISO - A_siphon * z) / A0
        r_bar = 0.5 * (r_crest + r0)
        delta_r = r_crest - r0
        if delta_r <= 0 or r_bar <= 0 or vc <= 0:
            return np.nan
        omega_sq = P_ATM * A_siphon * z / (rho * r_bar * delta_r * vc)
        if omega_sq <= 0:
            return np.nan
        return np.sqrt(omega_sq) / (2 * np.pi)

    # Monte Carlo
    n = 10000
    param_ranges = {
        'r': (R, R * 0.02),
        'z': (Z, Z * 0.03),
        'vc': (V_C, V_C * 0.08),
        'u0': (U0, U0 * 0.05),
        'rho': (RHO, RHO * 0.01),
    }
    samples = latin_hypercube_samples(n, param_ranges)

    f_samples = np.array([
        calc_f_crit(samples['r'][i], samples['z'][i], samples['vc'][i],
                    samples['u0'][i], samples['rho'][i])
        for i in range(n)
    ])
    f_valid = f_samples[~np.isnan(f_samples)]

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(f_valid, bins=50, density=True, color='#27ae60', alpha=0.7, edgecolor='white')

    mu, sigma = np.mean(f_valid), np.std(f_valid)
    x = np.linspace(f_valid.min(), f_valid.max(), 100)
    ax.plot(x, stats.norm.pdf(x, mu, sigma), 'k-', lw=2, label='Normal fit')

    ax.axvline(mu, color='#2c3e50', ls='--', lw=2, label=f'Mean: {mu:.1f} Hz')
    ax.axvline(22.0, color='#e74c3c', ls=':', lw=2, label='Paper: 22 Hz')
    ax.axvspan(np.percentile(f_valid, 5), np.percentile(f_valid, 95),
               alpha=0.2, color='#3498db', label='90% CI')

    ax.set_xlabel('Critical Frequency $f_{crit}$ (Hz)', fontsize=12)
    ax.set_ylabel('Probability Density', fontsize=12)
    ax.set_title('CP-DF Siphon Valve (HIGH-PASS) - Monte Carlo Analysis\n'
                 f'Eq. 23 | n={n:,} | $\\mu$={mu:.1f} Hz, $\\sigma$={sigma:.2f} Hz',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    stats_text = f'Mean: {mu:.2f} Hz\nStd: {sigma:.2f} Hz\nCV: {sigma/mu*100:.1f}%\n' \
                 f'90% CI: [{np.percentile(f_valid,5):.1f}, {np.percentile(f_valid,95):.1f}] Hz'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
            va='top', ha='left', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

    plt.tight_layout()
    save_figure(fig, 'monte_carlo_cpdf_siphon')


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == '__main__':
    # Schematics
    generate_capillary_burst_schematic()
    generate_capillary_siphon_schematic()
    generate_cpdf_schematic()

    # Comparison figures
    generate_valve_comparison()
    generate_equations_summary()

    # Monte Carlo for each valve
    generate_capillary_burst_monte_carlo()
    generate_capillary_siphon_monte_carlo()
    generate_cpdf_monte_carlo()

    print("\n" + "=" * 70)
    print("ALL FIGURES GENERATED SUCCESSFULLY!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 70)

    # List generated files
    print("\nGenerated files:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if f.endswith(('.png', '.pdf')):
            path = os.path.join(OUTPUT_DIR, f)
            size_kb = os.path.getsize(path) / 1024
            print(f"  {f} ({size_kb:.1f} KB)")
