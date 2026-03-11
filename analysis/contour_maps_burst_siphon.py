"""
2D Contour Maps for Capillary Burst and Capillary Siphon Valves (v2)
====================================================================

Improvements over v1:
- Extended design space to show where delta_omega levels off
- Annotations with values at default and optimal points
- Cleaner visualization

Part A: Capillary Burst Valve (Eq. 12) - D vs Theta
Part B: Capillary Siphon Valve (Eq. 19) - R vs d

Author: Sam (DCU FYP)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import qmc, norm
import csv
import os

# Output directory
OUTPUT_DIR = r"C:\Users\samri\Downloads\FYP_Figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================
RHO = 1000.0      # kg/m^3
SIGMA = 0.072     # N/m

# =============================================================================
# PART A: CAPILLARY BURST VALVE (Eq. 12)
# =============================================================================

def calc_burst_fcrit(D, theta, r_constriction, inlet_width, depth, sigma, rho):
    """
    Calculate critical frequency for capillary burst valve (Eq. 12).
    """
    A_inlet = inlet_width * depth
    H_chamber = r_constriction - 0.025  # r_inlet = 25 mm fixed
    V_max = A_inlet * H_chamber
    liquid_volume = 0.8 * V_max

    h_liquid = liquid_volume / A_inlet
    r_front = r_constriction
    r_rear = r_constriction - h_liquid
    r_mean = 0.5 * (r_front + r_rear)
    delta_r = r_front - r_rear

    numerator = -4.0 * sigma * np.cos(np.radians(theta))
    denominator = rho * r_mean * delta_r * D

    if denominator <= 0 or numerator <= 0:
        return np.nan

    omega_sq = numerator / denominator
    f_crit = np.sqrt(omega_sq) / (2 * np.pi)
    return f_crit


def monte_carlo_burst(D_nom, theta_nom, n_samples=2000):
    """Monte Carlo simulation for burst valve."""
    r_constriction_def = 0.030
    inlet_width_def = 500e-6
    depth_def = 1e-3

    sampler = qmc.LatinHypercube(d=7)
    samples = sampler.random(n=n_samples)
    z = norm.ppf(samples)

    r_constriction_p = r_constriction_def * (1 + 0.02 * z[:, 0])
    inlet_width_p = inlet_width_def * (1 + 0.05 * z[:, 1])
    depth_p = depth_def * (1 + 0.05 * z[:, 2])
    D_p = D_nom * (1 + 0.08 * z[:, 3])
    theta_p = theta_nom * (1 + 0.05 * z[:, 4])
    sigma_p = SIGMA * (1 + 0.02 * z[:, 5])
    rho_p = RHO * (1 + 0.01 * z[:, 6])

    f_samples = []
    for i in range(n_samples):
        f = calc_burst_fcrit(D_p[i], theta_p[i], r_constriction_p[i],
                             inlet_width_p[i], depth_p[i], sigma_p[i], rho_p[i])
        if not np.isnan(f):
            f_samples.append(f)

    if len(f_samples) < 10:
        return np.nan, np.nan

    f_samples = np.array(f_samples)
    f_nominal = calc_burst_fcrit(D_nom, theta_nom, r_constriction_def,
                                  inlet_width_def, depth_def, SIGMA, RHO)
    delta_omega = np.std(f_samples)

    return f_nominal, delta_omega


def generate_burst_contours():
    """Generate contour maps for capillary burst valve."""
    print("=" * 60)
    print("PART A: Capillary Burst Valve Contour Maps")
    print("=" * 60)

    # EXTENDED grid parameters
    D_range = np.linspace(50e-6, 800e-6, 25)  # Extended to 800 um
    theta_range = np.linspace(95, 145, 25)     # Extended range

    D_grid, theta_grid = np.meshgrid(D_range, theta_range)
    f_nominal_grid = np.zeros_like(D_grid)
    delta_omega_grid = np.zeros_like(D_grid)

    total = D_grid.size
    count = 0

    for i in range(theta_grid.shape[0]):
        for j in range(theta_grid.shape[1]):
            D = D_grid[i, j]
            theta = theta_grid[i, j]
            f_nom, d_omega = monte_carlo_burst(D, theta, n_samples=1500)
            f_nominal_grid[i, j] = f_nom
            delta_omega_grid[i, j] = d_omega
            count += 1
            if count % 25 == 0:
                print(f"  Progress: {count}/{total} ({100*count/total:.0f}%)")

    # Default and optimal points
    D_default = 200e-6
    theta_default = 120

    # Find optimal (minimum delta_omega) - exclude edges for true minimum
    interior_mask = np.ones_like(delta_omega_grid, dtype=bool)
    interior_mask[0, :] = False
    interior_mask[-1, :] = False
    interior_mask[:, 0] = False
    interior_mask[:, -1] = False

    valid_mask = ~np.isnan(delta_omega_grid) & interior_mask
    if np.any(valid_mask):
        masked_grid = np.where(valid_mask, delta_omega_grid, np.inf)
        min_idx = np.unravel_index(np.argmin(masked_grid), delta_omega_grid.shape)
        D_optimal = D_grid[min_idx]
        theta_optimal = theta_grid[min_idx]
        delta_omega_optimal = delta_omega_grid[min_idx]
        f_optimal = f_nominal_grid[min_idx]
    else:
        # Fall back to global minimum
        min_idx = np.unravel_index(np.nanargmin(delta_omega_grid), delta_omega_grid.shape)
        D_optimal = D_grid[min_idx]
        theta_optimal = theta_grid[min_idx]
        delta_omega_optimal = delta_omega_grid[min_idx]
        f_optimal = f_nominal_grid[min_idx]

    f_default, delta_default = monte_carlo_burst(D_default, theta_default, n_samples=2000)

    print(f"\nDefault point (D={D_default*1e6:.0f} um, theta={theta_default} deg):")
    print(f"  f_crit = {f_default:.2f} Hz, delta_omega = {delta_default:.2f} Hz")
    print(f"\nOptimal point (D={D_optimal*1e6:.0f} um, theta={theta_optimal:.1f} deg):")
    print(f"  f_crit = {f_optimal:.2f} Hz, delta_omega = {delta_omega_optimal:.2f} Hz")
    print(f"\nDelta_omega range: {np.nanmin(delta_omega_grid):.2f} to {np.nanmax(delta_omega_grid):.2f} Hz")

    D_um = D_grid * 1e6
    D_default_um = D_default * 1e6
    D_optimal_um = D_optimal * 1e6

    # =========================================================================
    # Figure 1: Delta Omega contour
    # =========================================================================
    fig1, ax1 = plt.subplots(figsize=(10, 8))

    levels = np.linspace(np.nanmin(delta_omega_grid), np.nanmax(delta_omega_grid), 20)
    cf1 = ax1.contourf(D_um, theta_grid, delta_omega_grid, levels=levels, cmap='RdYlGn_r')
    cs1 = ax1.contour(D_um, theta_grid, delta_omega_grid, levels=levels[::3], colors='k', linewidths=0.5)
    ax1.clabel(cs1, inline=True, fontsize=8, fmt='%.1f')

    cbar1 = plt.colorbar(cf1, ax=ax1, label=r'$\Delta\Omega/2\pi$ (Hz)')

    # Mark default (red square) with annotation
    ax1.plot(D_default_um, theta_default, 's', color='red', markersize=14,
             markeredgecolor='white', markeredgewidth=2, label='Default', zorder=10)
    ax1.annotate(f'Default\nD={D_default_um:.0f}um\n$\\theta$={theta_default}$^\\circ$\n$\\Delta\\Omega$={delta_default:.2f}Hz',
                 xy=(D_default_um, theta_default), xytext=(D_default_um + 80, theta_default - 12),
                 fontsize=9, ha='left', va='top',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='red'),
                 arrowprops=dict(arrowstyle='->', color='red', lw=1.5))

    # Mark optimal (gold star) with annotation
    ax1.plot(D_optimal_um, theta_optimal, '*', color='gold', markersize=20,
             markeredgecolor='black', markeredgewidth=1.5, label='Optimal', zorder=10)
    ax1.annotate(f'Optimal\nD={D_optimal_um:.0f}um\n$\\theta$={theta_optimal:.0f}$^\\circ$\n$\\Delta\\Omega$={delta_omega_optimal:.2f}Hz',
                 xy=(D_optimal_um, theta_optimal), xytext=(D_optimal_um - 150, theta_optimal + 8),
                 fontsize=9, ha='right', va='bottom',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='goldenrod'),
                 arrowprops=dict(arrowstyle='->', color='goldenrod', lw=1.5))

    ax1.set_xlabel('Constriction Diameter D ($\\mu$m)', fontsize=12)
    ax1.set_ylabel('Contact Angle $\\Theta$ (degrees)', fontsize=12)
    ax1.set_title('Design Optimisation: Capillary Burst Valve (Eq. 12)\n'
                  r'Frequency Tolerance $\Delta\Omega/2\pi$ vs D and $\Theta$', fontsize=12)
    ax1.legend(loc='lower left')
    ax1.grid(True, alpha=0.3)

    fig1.savefig(os.path.join(OUTPUT_DIR, 'burst_contour_deltaomega.png'), dpi=300, bbox_inches='tight',
                 facecolor='white')
    fig1.savefig(os.path.join(OUTPUT_DIR, 'burst_contour_deltaomega.pdf'), bbox_inches='tight',
                 facecolor='white')
    plt.close(fig1)
    print("Saved: burst_contour_deltaomega.png/pdf")

    # =========================================================================
    # Figure 2: f_crit contour
    # =========================================================================
    fig2, ax2 = plt.subplots(figsize=(10, 8))

    levels2 = np.linspace(np.nanmin(f_nominal_grid), np.nanmax(f_nominal_grid), 20)
    cf2 = ax2.contourf(D_um, theta_grid, f_nominal_grid, levels=levels2, cmap='plasma')

    target_levels = [8, 12, 16, 20, 25]
    valid_targets = [l for l in target_levels if np.nanmin(f_nominal_grid) < l < np.nanmax(f_nominal_grid)]
    if valid_targets:
        cs2 = ax2.contour(D_um, theta_grid, f_nominal_grid, levels=valid_targets,
                           colors='white', linewidths=2, linestyles='dashed')
        ax2.clabel(cs2, inline=True, fontsize=10, fmt='%.0f Hz')

    cbar2 = plt.colorbar(cf2, ax=ax2, label=r'$f_{crit}$ (Hz)')

    ax2.plot(D_default_um, theta_default, 's', color='red', markersize=14,
             markeredgecolor='white', markeredgewidth=2, label='Default', zorder=10)
    ax2.annotate(f'Default\n$f_c$={f_default:.1f}Hz',
                 xy=(D_default_um, theta_default), xytext=(D_default_um + 80, theta_default - 8),
                 fontsize=9, ha='left',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='red'),
                 arrowprops=dict(arrowstyle='->', color='red', lw=1.5))

    ax2.plot(D_optimal_um, theta_optimal, '*', color='cyan', markersize=20,
             markeredgecolor='black', markeredgewidth=1.5, label='Min $\\Delta\\Omega$', zorder=10)

    ax2.set_xlabel('Constriction Diameter D ($\\mu$m)', fontsize=12)
    ax2.set_ylabel('Contact Angle $\\Theta$ (degrees)', fontsize=12)
    ax2.set_title('Design Optimisation: Capillary Burst Valve (Eq. 12)\n'
                  r'Nominal Critical Frequency $f_{crit}$ vs D and $\Theta$', fontsize=12)
    ax2.legend(loc='lower left')
    ax2.grid(True, alpha=0.3)

    fig2.savefig(os.path.join(OUTPUT_DIR, 'burst_contour_fcrit.png'), dpi=300, bbox_inches='tight',
                 facecolor='white')
    fig2.savefig(os.path.join(OUTPUT_DIR, 'burst_contour_fcrit.pdf'), bbox_inches='tight',
                 facecolor='white')
    plt.close(fig2)
    print("Saved: burst_contour_fcrit.png/pdf")

    # Save CSV
    csv_path = os.path.join(OUTPUT_DIR, 'burst_contour_data.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['D_um', 'theta_deg', 'f_nominal_Hz', 'delta_omega_Hz'])
        for i in range(theta_grid.shape[0]):
            for j in range(theta_grid.shape[1]):
                writer.writerow([f"{D_um[i,j]:.1f}", f"{theta_grid[i,j]:.1f}",
                                f"{f_nominal_grid[i,j]:.3f}", f"{delta_omega_grid[i,j]:.3f}"])
    print(f"Saved: {csv_path}")

    return f_nominal_grid, delta_omega_grid


# =============================================================================
# PART B: CAPILLARY SIPHON VALVE (Eq. 19)
# =============================================================================

def calc_siphon_fcrit(R, d, Z, w, U0, theta, sigma, rho, L_iso, d0, w0):
    """Calculate critical frequency for capillary siphon valve (Eq. 19)."""
    A0 = d0 * w0
    A1 = d * w
    U_iso = L_iso * d * w
    U_inlet = U0 - U_iso

    if U_inlet <= 0:
        return np.nan

    h_inlet = U_inlet / A0
    r0 = R - h_inlet
    r_front = R - Z

    delta_r = R - r_front
    r_bar = 0.5 * (r0 + r_front)

    D_h = 2 * d * w / (d + w)

    numerator = 4 * sigma * np.cos(np.radians(theta))
    denominator = D_h * rho * r_bar * delta_r

    if denominator <= 0 or numerator <= 0:
        return np.nan

    omega_sq = numerator / denominator
    f_crit = np.sqrt(omega_sq) / (2 * np.pi)
    return f_crit


def monte_carlo_siphon(R_nom, d_nom, n_samples=2000):
    """Monte Carlo simulation for siphon valve."""
    Z_def = 0.010
    w_def = 0.8e-3
    U0_def = 100e-9
    theta_def = 30.0
    L_iso = 15.0e-3
    d0 = 1.0e-3
    w0 = 5.0e-3

    sampler = qmc.LatinHypercube(d=8)
    samples = sampler.random(n=n_samples)
    z = norm.ppf(samples)

    R_p = R_nom * (1 + 0.02 * z[:, 0])
    d_p = d_nom * (1 + 0.05 * z[:, 1])
    Z_p = Z_def * (1 + 0.03 * z[:, 2])
    w_p = w_def * (1 + 0.05 * z[:, 3])
    U0_p = U0_def * (1 + 0.05 * z[:, 4])
    sigma_p = SIGMA * (1 + 0.02 * z[:, 5])
    rho_p = RHO * (1 + 0.01 * z[:, 6])
    theta_p = theta_def * (1 + 0.05 * z[:, 7])

    f_samples = []
    for i in range(n_samples):
        f = calc_siphon_fcrit(R_p[i], d_p[i], Z_p[i], w_p[i], U0_p[i],
                              theta_p[i], sigma_p[i], rho_p[i], L_iso, d0, w0)
        if not np.isnan(f) and f > 0:
            f_samples.append(f)

    if len(f_samples) < 10:
        return np.nan, np.nan

    f_samples = np.array(f_samples)
    f_nominal = calc_siphon_fcrit(R_nom, d_nom, Z_def, w_def, U0_def,
                                   theta_def, SIGMA, RHO, L_iso, d0, w0)
    delta_omega = np.std(f_samples)

    return f_nominal, delta_omega


def generate_siphon_contours():
    """Generate contour maps for capillary siphon valve."""
    print("\n" + "=" * 60)
    print("PART B: Capillary Siphon Valve Contour Maps")
    print("=" * 60)

    # EXTENDED grid parameters
    R_range = np.linspace(18e-3, 55e-3, 25)   # Extended to 55 mm
    d_range = np.linspace(0.15e-3, 1.2e-3, 25) # Extended range

    R_grid, d_grid = np.meshgrid(R_range, d_range)
    f_nominal_grid = np.zeros_like(R_grid)
    delta_omega_grid = np.zeros_like(R_grid)

    total = R_grid.size
    count = 0

    for i in range(d_grid.shape[0]):
        for j in range(d_grid.shape[1]):
            R = R_grid[i, j]
            d = d_grid[i, j]
            f_nom, d_omega = monte_carlo_siphon(R, d, n_samples=1500)
            f_nominal_grid[i, j] = f_nom
            delta_omega_grid[i, j] = d_omega
            count += 1
            if count % 25 == 0:
                print(f"  Progress: {count}/{total} ({100*count/total:.0f}%)")

    # Default and optimal points
    R_default = 30e-3
    d_default = 0.5e-3

    # Find optimal excluding edges
    interior_mask = np.ones_like(delta_omega_grid, dtype=bool)
    interior_mask[0, :] = False
    interior_mask[-1, :] = False
    interior_mask[:, 0] = False
    interior_mask[:, -1] = False

    valid_mask = ~np.isnan(delta_omega_grid) & interior_mask
    if np.any(valid_mask):
        masked_grid = np.where(valid_mask, delta_omega_grid, np.inf)
        min_idx = np.unravel_index(np.argmin(masked_grid), delta_omega_grid.shape)
        R_optimal = R_grid[min_idx]
        d_optimal = d_grid[min_idx]
        delta_omega_optimal = delta_omega_grid[min_idx]
        f_optimal = f_nominal_grid[min_idx]
    else:
        min_idx = np.unravel_index(np.nanargmin(delta_omega_grid), delta_omega_grid.shape)
        R_optimal = R_grid[min_idx]
        d_optimal = d_grid[min_idx]
        delta_omega_optimal = delta_omega_grid[min_idx]
        f_optimal = f_nominal_grid[min_idx]

    f_default, delta_default = monte_carlo_siphon(R_default, d_default, n_samples=2000)

    print(f"\nDefault point (R={R_default*1e3:.0f} mm, d={d_default*1e3:.1f} mm):")
    print(f"  f_crit = {f_default:.2f} Hz, delta_omega = {delta_default:.2f} Hz")
    print(f"\nOptimal point (R={R_optimal*1e3:.0f} mm, d={d_optimal*1e3:.2f} mm):")
    print(f"  f_crit = {f_optimal:.2f} Hz, delta_omega = {delta_omega_optimal:.3f} Hz")
    print(f"\nDelta_omega range: {np.nanmin(delta_omega_grid):.3f} to {np.nanmax(delta_omega_grid):.2f} Hz")

    R_mm = R_grid * 1e3
    d_mm = d_grid * 1e3
    R_default_mm = R_default * 1e3
    d_default_mm = d_default * 1e3
    R_optimal_mm = R_optimal * 1e3
    d_optimal_mm = d_optimal * 1e3

    # =========================================================================
    # Figure 1: Delta Omega contour
    # =========================================================================
    fig1, ax1 = plt.subplots(figsize=(10, 8))

    levels = np.linspace(np.nanmin(delta_omega_grid), np.nanmax(delta_omega_grid), 20)
    cf1 = ax1.contourf(R_mm, d_mm, delta_omega_grid, levels=levels, cmap='RdYlGn_r')
    cs1 = ax1.contour(R_mm, d_mm, delta_omega_grid, levels=levels[::3], colors='k', linewidths=0.5)
    ax1.clabel(cs1, inline=True, fontsize=8, fmt='%.2f')

    cbar1 = plt.colorbar(cf1, ax=ax1, label=r'$\Delta\Omega/2\pi$ (Hz)')

    # Mark default with annotation
    ax1.plot(R_default_mm, d_default_mm, 's', color='red', markersize=14,
             markeredgecolor='white', markeredgewidth=2, label='Default', zorder=10)
    ax1.annotate(f'Default\nR={R_default_mm:.0f}mm, d={d_default_mm:.1f}mm\n$\\Delta\\Omega$={delta_default:.2f}Hz',
                 xy=(R_default_mm, d_default_mm), xytext=(R_default_mm + 5, d_default_mm + 0.15),
                 fontsize=9, ha='left',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='red'),
                 arrowprops=dict(arrowstyle='->', color='red', lw=1.5))

    # Mark optimal with annotation
    ax1.plot(R_optimal_mm, d_optimal_mm, '*', color='gold', markersize=20,
             markeredgecolor='black', markeredgewidth=1.5, label='Optimal', zorder=10)
    ax1.annotate(f'Optimal\nR={R_optimal_mm:.0f}mm, d={d_optimal_mm:.2f}mm\n$\\Delta\\Omega$={delta_omega_optimal:.3f}Hz',
                 xy=(R_optimal_mm, d_optimal_mm), xytext=(R_optimal_mm - 8, d_optimal_mm - 0.2),
                 fontsize=9, ha='right',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='goldenrod'),
                 arrowprops=dict(arrowstyle='->', color='goldenrod', lw=1.5))

    ax1.set_xlabel('Radial Position R (mm)', fontsize=12)
    ax1.set_ylabel('Channel Depth d (mm)', fontsize=12)
    ax1.set_title('Design Optimisation: Capillary Siphon Valve (Eq. 19)\n'
                  r'Frequency Tolerance $\Delta\Omega/2\pi$ vs R and d', fontsize=12)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)

    fig1.savefig(os.path.join(OUTPUT_DIR, 'siphon_contour_deltaomega.png'), dpi=300, bbox_inches='tight',
                 facecolor='white')
    fig1.savefig(os.path.join(OUTPUT_DIR, 'siphon_contour_deltaomega.pdf'), bbox_inches='tight',
                 facecolor='white')
    plt.close(fig1)
    print("Saved: siphon_contour_deltaomega.png/pdf")

    # =========================================================================
    # Figure 2: f_crit contour
    # =========================================================================
    fig2, ax2 = plt.subplots(figsize=(10, 8))

    levels2 = np.linspace(np.nanmin(f_nominal_grid), np.nanmax(f_nominal_grid), 20)
    cf2 = ax2.contourf(R_mm, d_mm, f_nominal_grid, levels=levels2, cmap='plasma')

    target_levels = [4, 6, 8, 10, 12, 15]
    valid_targets = [l for l in target_levels if np.nanmin(f_nominal_grid) < l < np.nanmax(f_nominal_grid)]
    if valid_targets:
        cs2 = ax2.contour(R_mm, d_mm, f_nominal_grid, levels=valid_targets,
                           colors='white', linewidths=2, linestyles='dashed')
        ax2.clabel(cs2, inline=True, fontsize=10, fmt='%.0f Hz')

    cbar2 = plt.colorbar(cf2, ax=ax2, label=r'$f_{crit}$ (Hz)')

    ax2.plot(R_default_mm, d_default_mm, 's', color='red', markersize=14,
             markeredgecolor='white', markeredgewidth=2, label='Default', zorder=10)
    ax2.annotate(f'Default\n$f_c$={f_default:.1f}Hz',
                 xy=(R_default_mm, d_default_mm), xytext=(R_default_mm + 5, d_default_mm + 0.12),
                 fontsize=9, ha='left',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='red'),
                 arrowprops=dict(arrowstyle='->', color='red', lw=1.5))

    ax2.plot(R_optimal_mm, d_optimal_mm, '*', color='cyan', markersize=20,
             markeredgecolor='black', markeredgewidth=1.5, label='Min $\\Delta\\Omega$', zorder=10)

    ax2.set_xlabel('Radial Position R (mm)', fontsize=12)
    ax2.set_ylabel('Channel Depth d (mm)', fontsize=12)
    ax2.set_title('Design Optimisation: Capillary Siphon Valve (Eq. 19)\n'
                  r'Nominal Critical Frequency $f_{crit}$ vs R and d', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)

    fig2.savefig(os.path.join(OUTPUT_DIR, 'siphon_contour_fcrit.png'), dpi=300, bbox_inches='tight',
                 facecolor='white')
    fig2.savefig(os.path.join(OUTPUT_DIR, 'siphon_contour_fcrit.pdf'), bbox_inches='tight',
                 facecolor='white')
    plt.close(fig2)
    print("Saved: siphon_contour_fcrit.png/pdf")

    # Save CSV
    csv_path = os.path.join(OUTPUT_DIR, 'siphon_contour_data.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['R_mm', 'd_mm', 'f_nominal_Hz', 'delta_omega_Hz'])
        for i in range(d_grid.shape[0]):
            for j in range(d_grid.shape[1]):
                writer.writerow([f"{R_mm[i,j]:.2f}", f"{d_mm[i,j]:.3f}",
                                f"{f_nominal_grid[i,j]:.3f}", f"{delta_omega_grid[i,j]:.4f}"])
    print(f"Saved: {csv_path}")

    return f_nominal_grid, delta_omega_grid


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("TASK 4 v2: IMPROVED CONTOUR MAPS")
    print("=" * 60)
    print(f"Output directory: {OUTPUT_DIR}")
    print("\nImprovements:")
    print("  - Extended design space")
    print("  - Value annotations at default/optimal points")
    print("  - Optimal found in interior (not edge)")
    print()

    generate_burst_contours()
    generate_siphon_contours()

    print("\n" + "=" * 60)
    print("ALL CONTOUR MAPS COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
