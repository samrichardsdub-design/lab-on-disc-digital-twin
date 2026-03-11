"""
Design Optimization Sweep for CP-DF Siphon Valve
=================================================
FYP Task 1: Demonstrate digital twin can optimize valve design

Generates:
- delta_omega/2π (Hz) vs V_C (nL) sweep - matching paper Figure 2a
- delta_omega/2π (Hz) vs R (mm) sweep - matching paper Figure 2b

Based on Ducree 2021:
- Review paper: Microsystems & Nanoengineering 7:104
- Applied Sciences: Appl. Sci. 2021, 11, 5839

Author: Sam (DCU FYP)
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import qmc
import os
from datetime import datetime

# Backend handling
matplotlib.use('Agg')  # Non-interactive for saving

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================
RHO = 1000.0      # kg/m³, water density
P_ATM = 101325.0  # Pa, atmospheric pressure
SIGMA = 0.072     # N/m, surface tension

# =============================================================================
# CP-DF SIPHON DEFAULT PARAMETERS (Table 2)
# =============================================================================
R_NOM = 30e-3       # m, radial position (30 mm)
Z_NOM = 10e-3       # m, siphon height (10 mm)
V_C_NOM = 200e-9    # m³, compression chamber (200 nL)
U0_NOM = 100e-9     # m³, inlet liquid volume (100 nL)

# Channel geometry
d0 = 1.0e-3         # m, inlet depth (1 mm)
w0 = 5.0e-3         # m, inlet width (5 mm)
A0 = d0 * w0        # m², inlet cross-section
L_ISO = 15e-3       # m, isoradial length
U_ISO = d0 * 1e-3 * L_ISO  # m³, isoradial volume
d_siphon = 0.5e-3   # m, siphon depth
w_siphon = 0.8e-3   # m, siphon width
A_siphon = d_siphon * w_siphon  # m²

# Tolerances (as fractions of nominal)
TOLERANCES = {
    'R': 0.02,      # 2%
    'Z': 0.03,      # 3%
    'd': 0.05,      # 5%
    'w': 0.05,      # 5%
    'V_C': 0.08,    # 8%
    'U0': 0.05,     # 5%
    'rho': 0.01,    # 1%
    'sigma': 0.02,  # 2%
}

# =============================================================================
# PHYSICS MODEL (Eq. 23)
# =============================================================================

def calc_cpdf_critical_freq(R, Z, V_C, U0, rho=RHO, p0=P_ATM):
    """
    Calculate critical frequency for CP-DF siphon valve.

    Based on Ducree 2021, Eq. 23:
    Ω² = p₀ · A · Z / (ρ · r̄ · Δr · V_C)
    """
    # Meniscus at crest position
    r = R - Z

    # Rear meniscus from continuity
    r0 = R - (U0 - U_ISO - A_siphon * Z) / A0

    # Mean radial position and extent
    r_bar = 0.5 * (r + r0)
    delta_r = r - r0

    if delta_r <= 0 or r_bar <= 0 or V_C <= 0:
        return np.nan

    # Eq. 23
    omega_sq = p0 * A_siphon * Z / (rho * r_bar * delta_r * V_C)

    if omega_sq <= 0:
        return np.nan

    return np.sqrt(omega_sq) / (2 * np.pi)


# =============================================================================
# MONTE CARLO WITH LHS
# =============================================================================

def latin_hypercube_samples(n_samples, param_ranges, seed=42):
    """Generate samples using Latin Hypercube Sampling."""
    n_params = len(param_ranges)
    param_names = list(param_ranges.keys())

    sampler = qmc.LatinHypercube(d=n_params, seed=seed)
    samples_unit = sampler.random(n=n_samples)

    samples = {}
    for i, name in enumerate(param_names):
        mean, std = param_ranges[name]
        samples[name] = stats.norm.ppf(samples_unit[:, i], loc=mean, scale=std)
        samples[name] = np.maximum(samples[name], mean * 0.1)  # Ensure positive

    return samples


def run_monte_carlo_cpdf(R_val, Z_val, V_C_val, U0_val, n_iterations=5000, seed=42):
    """
    Run Monte Carlo for CP-DF at specified nominal values.
    Returns standard deviation (delta_omega/2π) in Hz.
    """
    param_ranges = {
        'R': (R_val, R_val * TOLERANCES['R']),
        'Z': (Z_val, Z_val * TOLERANCES['Z']),
        'V_C': (V_C_val, V_C_val * TOLERANCES['V_C']),
        'U0': (U0_val, U0_val * TOLERANCES['U0']),
        'rho': (RHO, RHO * TOLERANCES['rho']),
    }

    samples = latin_hypercube_samples(n_iterations, param_ranges, seed)

    f_crit_samples = np.array([
        calc_cpdf_critical_freq(samples['R'][i], samples['Z'][i],
                                samples['V_C'][i], samples['U0'][i], samples['rho'][i])
        for i in range(n_iterations)
    ])

    valid = f_crit_samples[~np.isnan(f_crit_samples)]

    return {
        'nominal': calc_cpdf_critical_freq(R_val, Z_val, V_C_val, U0_val),
        'mean': np.mean(valid),
        'std': np.std(valid),
        'n_valid': len(valid),
    }


# =============================================================================
# DESIGN OPTIMIZATION SWEEPS
# =============================================================================

def sweep_V_C():
    """
    Sweep compression chamber volume V_C from 50 nL to 500 nL.
    Expected: delta_omega decreases with increasing V_C (larger structures = lower relative tolerance).
    """
    print("Running V_C sweep...")

    V_C_values_nL = np.linspace(50, 500, 20)  # nL
    V_C_values = V_C_values_nL * 1e-9  # Convert to m³

    results = []
    for i, V_C in enumerate(V_C_values):
        mc = run_monte_carlo_cpdf(R_NOM, Z_NOM, V_C, U0_NOM, n_iterations=5000, seed=42+i)
        results.append({
            'V_C_nL': V_C * 1e9,
            'f_nominal': mc['nominal'],
            'f_mean': mc['mean'],
            'delta_omega_Hz': mc['std'],
        })
        print(f"  V_C = {V_C*1e9:.0f} nL: f_nom = {mc['nominal']:.1f} Hz, delta_omega = {mc['std']:.2f} Hz")

    return results


def sweep_R():
    """
    Sweep radial position R from 20 mm to 45 mm.
    Expected: delta_omega decreases with increasing R (larger r reduces relative impact).
    """
    print("\nRunning R sweep...")

    R_values_mm = np.linspace(20, 45, 20)  # mm
    R_values = R_values_mm * 1e-3  # Convert to m

    results = []
    for i, R in enumerate(R_values):
        mc = run_monte_carlo_cpdf(R, Z_NOM, V_C_NOM, U0_NOM, n_iterations=5000, seed=100+i)
        results.append({
            'R_mm': R * 1e3,
            'f_nominal': mc['nominal'],
            'f_mean': mc['mean'],
            'delta_omega_Hz': mc['std'],
        })
        print(f"  R = {R*1e3:.0f} mm: f_nom = {mc['nominal']:.1f} Hz, delta_omega = {mc['std']:.2f} Hz")

    return results


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_optimization_figures(vc_results, r_results):
    """Create publication-ready optimization sweep figures."""

    # Color scheme (white background, matching LaTeX figures)
    cpdf_green = '#27ae60'
    accent_red = '#e74c3c'

    # Figure 1: V_C sweep
    fig1, ax1 = plt.subplots(figsize=(8, 6))

    V_C_vals = [r['V_C_nL'] for r in vc_results]
    delta_omega_vc = [r['delta_omega_Hz'] for r in vc_results]

    ax1.plot(V_C_vals, delta_omega_vc, 'o-', color=cpdf_green, lw=2, ms=8, label='CP-DF Siphon')

    # Mark default operating point
    default_idx = np.argmin(np.abs(np.array(V_C_vals) - 200))
    ax1.axvline(200, color=accent_red, ls='--', lw=2, alpha=0.7, label=f'Default $V_C$ = 200 nL')
    ax1.plot(200, delta_omega_vc[default_idx], 's', color=accent_red, ms=12, zorder=5)

    ax1.set_xlabel('Compression Chamber Volume $V_{C,0}$ (nL)', fontsize=12)
    ax1.set_ylabel('Frequency Tolerance $\\Delta\\Omega/2\\pi$ (Hz)', fontsize=12)
    ax1.set_title('Design Optimization: Effect of Compression Chamber Volume\n(CP-DF Siphon, Eq. 23)', fontsize=13)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(40, 510)
    ax1.set_ylim(0, max(delta_omega_vc) * 1.15)

    # Add annotation
    ax1.annotate('Larger $V_C$ -> Lower $\\Delta\\Omega$\n(reduced relative tolerance)',
                 xy=(350, delta_omega_vc[-5]), fontsize=10,
                 bbox=dict(boxstyle='round', facecolor='white', edgecolor=cpdf_green, alpha=0.8))

    fig1.tight_layout()

    # Figure 2: R sweep
    fig2, ax2 = plt.subplots(figsize=(8, 6))

    R_vals = [r['R_mm'] for r in r_results]
    delta_omega_r = [r['delta_omega_Hz'] for r in r_results]

    ax2.plot(R_vals, delta_omega_r, 'o-', color=cpdf_green, lw=2, ms=8, label='CP-DF Siphon')

    # Mark default operating point
    default_idx = np.argmin(np.abs(np.array(R_vals) - 30))
    ax2.axvline(30, color=accent_red, ls='--', lw=2, alpha=0.7, label='Default $R$ = 30 mm')
    ax2.plot(30, delta_omega_r[default_idx], 's', color=accent_red, ms=12, zorder=5)

    ax2.set_xlabel('Radial Position $R$ (mm)', fontsize=12)
    ax2.set_ylabel('Frequency Tolerance $\\Delta\\Omega/2\\pi$ (Hz)', fontsize=12)
    ax2.set_title('Design Optimization: Effect of Radial Position\n(CP-DF Siphon, Eq. 23)', fontsize=13)
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(18, 47)
    ax2.set_ylim(0, max(delta_omega_r) * 1.15)

    # Add annotation
    ax2.annotate('Larger $R$ -> Lower $\\Delta\\Omega$\n(reduced relative impact)',
                 xy=(38, delta_omega_r[-5]), fontsize=10,
                 bbox=dict(boxstyle='round', facecolor='white', edgecolor=cpdf_green, alpha=0.8))

    fig2.tight_layout()

    return fig1, fig2


def save_figures(fig1, fig2, output_dir):
    """Save figures in PNG and PDF formats."""

    # V_C sweep
    fig1.savefig(os.path.join(output_dir, 'optimization_sweep_VC.png'), dpi=300, bbox_inches='tight', facecolor='white')
    fig1.savefig(os.path.join(output_dir, 'optimization_sweep_VC.pdf'), bbox_inches='tight', facecolor='white')
    print(f"Saved: optimization_sweep_VC.png/pdf")

    # R sweep
    fig2.savefig(os.path.join(output_dir, 'optimization_sweep_R.png'), dpi=300, bbox_inches='tight', facecolor='white')
    fig2.savefig(os.path.join(output_dir, 'optimization_sweep_R.pdf'), bbox_inches='tight', facecolor='white')
    print(f"Saved: optimization_sweep_R.png/pdf")


def save_csv(vc_results, r_results, output_dir):
    """Save sweep results as CSV for LaTeX tables."""

    # V_C sweep CSV
    with open(os.path.join(output_dir, 'optimization_sweep_VC.csv'), 'w') as f:
        f.write("# Design Optimization Sweep: Compression Chamber Volume V_C\n")
        f.write("# CP-DF Siphon Valve (Eq. 23), Monte Carlo n=5000, LHS\n")
        f.write("V_C_nL,f_nominal_Hz,f_mean_Hz,delta_omega_Hz\n")
        for r in vc_results:
            f.write(f"{r['V_C_nL']:.1f},{r['f_nominal']:.2f},{r['f_mean']:.2f},{r['delta_omega_Hz']:.3f}\n")
    print(f"Saved: optimization_sweep_VC.csv")

    # R sweep CSV
    with open(os.path.join(output_dir, 'optimization_sweep_R.csv'), 'w') as f:
        f.write("# Design Optimization Sweep: Radial Position R\n")
        f.write("# CP-DF Siphon Valve (Eq. 23), Monte Carlo n=5000, LHS\n")
        f.write("R_mm,f_nominal_Hz,f_mean_Hz,delta_omega_Hz\n")
        for r in r_results:
            f.write(f"{r['R_mm']:.1f},{r['f_nominal']:.2f},{r['f_mean']:.2f},{r['delta_omega_Hz']:.3f}\n")
    print(f"Saved: optimization_sweep_R.csv")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print("DESIGN OPTIMIZATION SWEEP - CP-DF SIPHON VALVE")
    print("FYP Task 1: Digital Twin Design Optimization")
    print("=" * 70)

    # Output directory
    output_dir = os.path.join(os.path.expanduser('~'), 'Downloads', 'FYP_Figures')
    os.makedirs(output_dir, exist_ok=True)

    # Run sweeps
    vc_results = sweep_V_C()
    r_results = sweep_R()

    # Create figures
    print("\nGenerating figures...")
    fig1, fig2 = create_optimization_figures(vc_results, r_results)

    # Save outputs
    print("\nSaving outputs...")
    save_figures(fig1, fig2, output_dir)
    save_csv(vc_results, r_results, output_dir)

    # Verification
    print("\n" + "=" * 70)
    print("VERIFICATION:")
    print("=" * 70)

    # Check V_C trend
    vc_start = vc_results[0]['delta_omega_Hz']
    vc_end = vc_results[-1]['delta_omega_Hz']
    vc_decreasing = vc_end < vc_start
    print(f"V_C sweep: delta_omega at 50 nL = {vc_start:.2f} Hz, at 500 nL = {vc_end:.2f} Hz")
    print(f"  -> delta_omega {'DECREASES' if vc_decreasing else 'INCREASES'} with V_C: {'[OK] PASS' if vc_decreasing else '[X] CHECK'}")

    # Check R trend
    r_start = r_results[0]['delta_omega_Hz']
    r_end = r_results[-1]['delta_omega_Hz']
    r_decreasing = r_end < r_start
    print(f"R sweep: delta_omega at 20 mm = {r_start:.2f} Hz, at 45 mm = {r_end:.2f} Hz")
    print(f"  -> delta_omega {'DECREASES' if r_decreasing else 'INCREASES'} with R: {'[OK] PASS' if r_decreasing else '[X] CHECK'}")

    print("\n" + "=" * 70)
    print("TASK 1 COMPLETE")
    print("=" * 70)
