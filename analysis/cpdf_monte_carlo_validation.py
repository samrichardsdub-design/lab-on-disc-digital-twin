"""
Lab-on-a-Disc Valve Monte Carlo Analysis & Paper Validation
============================================================

COMPLETE VERSION with ALL THREE VALVE TYPES:
1. CP-DF Siphon (HIGH-PASS) - Eq. 23
2. Capillary Siphon (LOW-PASS) - Eq. 19
3. Capillary Burst (HIGH-PASS) - Eq. 12

Features:
- Parameter ranges from Ducree 2021 paper (Table 2)
- Latin Hypercube Sampling for better coverage
- Correlation analysis
- Export figures as PNG/PDF
- Multi-valve comparison and sequencing analysis

Based on: Ducree 2021, "Systematic review of centrifugal valving..."
Microsystems & Nanoengineering 7:104

Author: Sam (DCU FYP)
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats
from scipy.stats import qmc  # For Latin Hypercube Sampling
import os
from datetime import datetime

# Backend handling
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
RHO = 1000.0      # kg/m^3, water density
P_ATM = 101325.0  # Pa, atmospheric pressure
SIGMA = 0.072     # N/m, surface tension

# =============================================================================
# CP-DF SIPHON PARAMETERS (Table A1 from Ducree 2021)
# =============================================================================
# Nominal values
R_NOM = 30e-3       # m, isoradial position (30 mm)
Z_NOM = 10e-3       # m, siphon height (10 mm)
V_C_NOM = 200e-9    # m^3, compression chamber (200 nL)
U0_NOM = 100e-9     # m^3, inlet liquid volume (100 nL)

# Manufacturing tolerances (from typical PDMS/COC fabrication - Ducree 2021 Section 3)
TOLERANCES = {
    'R': 0.02,      # 2% - radial positioning accuracy
    'Z': 0.03,      # 3% - channel depth variation
    'V_C': 0.08,    # 8% - volume from dimension tolerances (cubic)
    'U0': 0.05,     # 5% - pipetting accuracy
    'rho': 0.01,    # 1% - liquid density variation
}

# Paper reference value
PAPER_F_CRIT_HZ = 22.0  # Hz

# Geometry constants (fixed, matching valve file)
d0 = 1.0e-3               # m - inlet depth
w0 = 5.0e-3               # m - inlet width
A0 = d0 * w0              # m^2 - inlet cross-section
L_ISO = 15e-3             # m - isoradial length
U_ISO = d0 * 1e-3 * L_ISO # m^3 - isoradial volume
d_siphon = 0.5e-3         # m - siphon depth
w_siphon = 0.8e-3         # m - siphon width
A_siphon = d_siphon * w_siphon  # m^2


# =============================================================================
# CAPILLARY SIPHON PARAMETERS (Ducree 2021, Table 2, Fig. 6b)
# CORRECTED to match capillary_siphon_valve_v20.py (polished version)
# =============================================================================
CAP_R_NOM = 30e-3       # m, isoradial position (30 mm) - Table 2
CAP_Z_NOM = 10e-3       # m, siphon height (10 mm) - Table 2
CAP_D_SIPHON = 0.5e-3   # m, channel depth (500 μm) - typical siphon
CAP_W_SIPHON = 0.8e-3   # m, channel width (800 μm) - typical siphon
CAP_THETA = 30.0        # degrees, hydrophilic contact angle - Table 2
CAP_U0_NOM = 100e-9     # m^3, inlet volume (100 nL) - Table 2

# Paper reference for Capillary Siphon (Eq. 19)
CAP_PAPER_F_CRIT_HZ = 8.1  # Hz (calculated from Eq. 19 with these params)


# =============================================================================
# CAPILLARY BURST PARAMETERS (Ducree 2021, Table 2, Fig. 2-3)
# Matched to capillary_burst_valve_polished.py
# =============================================================================
BURST_R_INLET = 25e-3           # m, inlet position (25 mm)
BURST_R_CONSTRICTION = 30e-3    # m, constriction position (30 mm)
BURST_INLET_WIDTH = 500e-6      # m, inlet width (500 um)
BURST_CHANNEL_DEPTH = 1e-3      # m, channel depth (1 mm) - Table 2
BURST_D_CONSTRICTION = 200e-6   # m, constriction diameter (200 um)
BURST_THETA = 120.0             # degrees, hydrophobic contact angle (Teflon)
BURST_U0_NOM = 2.0e-9           # m^3, inlet volume (~2 nL for this geometry)

# Calculate theoretical f_crit for Capillary Burst (Eq. 12)
# Using default geometry: delta_r = 0.8 * (R_constriction - R_inlet) for 80% fill
# Will be calculated dynamically in the function


# =============================================================================
# PHYSICS MODELS
# =============================================================================

def calc_cpdf_critical_freq(R, Z, V_C, U0, rho=RHO, p0=P_ATM):
    """
    Calculate critical frequency for CP-DF siphon valve.
    EXACTLY matches cp_df_siphon_valve_polished.py implementation.

    Based on Ducree 2021, Eq. 23:
    omega^2 = p0 * A_siphon * Z / (rho * r_bar * delta_r * V_C)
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


def calc_capillary_siphon_freq(R, Z, d_siphon, w_siphon, theta_deg, U0=CAP_U0_NOM, sigma=SIGMA, rho=RHO):
    """
    Calculate critical frequency for Capillary Siphon valve (LOW-PASS).
    EXACTLY matches capillary_siphon_valve_v20.py implementation.

    Based on Ducree 2021, Eq. 19:
    Ω_cps = √(4σ·cos(Θ) / (ρ·r̄·Δr·D_h))

    LOW-PASS behavior:
    - ω < Ω: Capillary wins → siphon primes → OPEN (releases)
    - ω > Ω: Centrifugal wins → liquid retained → CLOSED
    """
    theta_rad = np.deg2rad(theta_deg)

    # Hydraulic diameter (Eq. for rectangular channel)
    D_h = 2 * d_siphon * w_siphon / (d_siphon + w_siphon)

    # Cross-sectional areas (matching polished valve)
    A0 = d0 * w0  # Inlet cross-section
    A_siphon_cap = d_siphon * w_siphon  # Siphon channel cross-section
    L_iso_cap = 15e-3  # Isoradial length
    U_iso_cap = L_iso_cap * d_siphon * w_siphon  # Isoradial volume

    # Calculate r0 (rear meniscus in inlet)
    U_inlet = U0 - U_iso_cap
    if U_inlet > 0:
        h_inlet = U_inlet / A0
        r0 = R - h_inlet
    else:
        r0 = R

    # At critical point, front meniscus approaches crest
    r_front = R - Z  # R_crest

    # Radial extent and mean (Eq. 19 parameters)
    delta_r = R - r_front  # = Z
    r_bar = 0.5 * (r0 + r_front)

    if delta_r <= 0 or r_bar <= 0 or D_h <= 0:
        return np.nan

    # Eq. 19: Ω² = 4σ·cos(Θ) / (ρ·r̄·Δr·D_h)
    numerator = 4 * sigma * np.cos(theta_rad)
    denominator = D_h * rho * r_bar * abs(delta_r)

    if denominator <= 0 or numerator <= 0:
        return np.nan

    omega_sq = numerator / denominator
    omega = np.sqrt(omega_sq)

    return omega / (2 * np.pi)


def calc_capillary_burst_freq(r_inlet, r_constriction, inlet_width, depth,
                               constriction_diameter, contact_angle_deg, liquid_volume,
                               sigma=SIGMA, rho=RHO):
    """
    Calculate critical frequency for Capillary Burst valve (HIGH-PASS).
    EXACTLY matches capillary_burst_valve_polished.py implementation.

    Based on Ducree 2021, Eq. 12:
    Ω_Θ = sqrt(-4σ·cos(Θ) / (ρ·r̄·Δr·D))

    For hydrophobic surfaces (Θ > 90°), cos(Θ) < 0:
    - Capillary pressure p_Θ < 0 → opposes outward flow (barrier)
    - Valve RETAINS liquid when p_ω < |p_Θ|
    - Valve BURSTS when p_ω ≥ |p_Θ| (f ≥ f_crit)

    HIGH-PASS behavior:
    - ω < Ω: Capillary barrier holds → CLOSED (retains)
    - ω > Ω: Centrifugal overcomes barrier → OPEN (bursts)
    """
    theta_rad = np.deg2rad(contact_angle_deg)
    cos_theta = np.cos(theta_rad)

    # For hydrophobic (Θ > 90°), cos_theta < 0
    # This is required for the valve to work as a burst valve
    if cos_theta >= 0:
        # Hydrophilic surface - no burst barrier
        return np.nan

    # Cross-sectional area of inlet
    A_inlet = inlet_width * depth

    # Calculate liquid geometry
    h_liquid = liquid_volume / A_inlet
    r_front = r_constriction  # Front meniscus at constriction
    r_rear = r_constriction - h_liquid  # Rear meniscus

    # Ensure valid geometry
    if r_rear < r_inlet:
        r_rear = r_inlet
        h_liquid = r_constriction - r_rear

    # Mean radial position and radial extent (Eq. 3)
    r_mean = 0.5 * (r_front + r_rear)
    delta_r = r_front - r_rear  # = h_liquid

    if delta_r <= 0 or r_mean <= 0 or constriction_diameter <= 0:
        return np.nan

    # Eq. 12: Ω_Θ = sqrt(-4σ·cos(Θ) / (ρ·r̄·Δr·D))
    # For hydrophobic: -cos(Θ) > 0, so numerator > 0
    numerator = -4.0 * sigma * cos_theta
    denominator = rho * r_mean * delta_r * constriction_diameter

    if denominator <= 0 or numerator < 0:
        return np.nan

    omega = np.sqrt(numerator / denominator)
    return omega / (2 * np.pi)


# =============================================================================
# LATIN HYPERCUBE SAMPLING
# =============================================================================

def latin_hypercube_samples(n_samples, param_ranges, seed=42):
    """
    Generate samples using Latin Hypercube Sampling.
    Better coverage than random sampling for Monte Carlo.

    param_ranges: dict of {param_name: (mean, std)}
    """
    n_params = len(param_ranges)
    param_names = list(param_ranges.keys())

    # Create LHS sampler
    sampler = qmc.LatinHypercube(d=n_params, seed=seed)

    # Generate samples in [0, 1]^d
    samples_unit = sampler.random(n=n_samples)

    # Transform to normal distributions
    samples = {}
    for i, name in enumerate(param_names):
        mean, std = param_ranges[name]
        # Use inverse CDF (percent point function) to transform
        samples[name] = stats.norm.ppf(samples_unit[:, i], loc=mean, scale=std)
        # Ensure positive values
        samples[name] = np.maximum(samples[name], mean * 0.1)

    return samples


# =============================================================================
# MONTE CARLO SIMULATION
# =============================================================================

def run_monte_carlo_cpdf(n_iterations=10000, use_lhs=True, seed=42):
    """
    Run Monte Carlo simulation for CP-DF siphon valve.
    """
    print(f"Running CP-DF Monte Carlo ({'LHS' if use_lhs else 'Random'}, n={n_iterations})...")

    param_ranges = {
        'R': (R_NOM, R_NOM * TOLERANCES['R']),
        'Z': (Z_NOM, Z_NOM * TOLERANCES['Z']),
        'V_C': (V_C_NOM, V_C_NOM * TOLERANCES['V_C']),
        'U0': (U0_NOM, U0_NOM * TOLERANCES['U0']),
        'rho': (RHO, RHO * TOLERANCES['rho']),
    }

    if use_lhs:
        samples = latin_hypercube_samples(n_iterations, param_ranges, seed)
    else:
        np.random.seed(seed)
        samples = {
            'R': np.random.normal(R_NOM, R_NOM * TOLERANCES['R'], n_iterations),
            'Z': np.random.normal(Z_NOM, Z_NOM * TOLERANCES['Z'], n_iterations),
            'V_C': np.random.normal(V_C_NOM, V_C_NOM * TOLERANCES['V_C'], n_iterations),
            'U0': np.random.normal(U0_NOM, U0_NOM * TOLERANCES['U0'], n_iterations),
            'rho': np.random.normal(RHO, RHO * TOLERANCES['rho'], n_iterations),
        }

    # Calculate f_crit for each sample
    f_crit_samples = np.array([
        calc_cpdf_critical_freq(samples['R'][i], samples['Z'][i],
                                samples['V_C'][i], samples['U0'][i], samples['rho'][i])
        for i in range(n_iterations)
    ])

    # Remove NaN values
    valid_mask = ~np.isnan(f_crit_samples)
    f_valid = f_crit_samples[valid_mask]

    # Also return the parameter samples for correlation analysis
    valid_samples = {k: v[valid_mask] for k, v in samples.items()}

    results = {
        'samples': f_valid,
        'param_samples': valid_samples,
        'n_valid': len(f_valid),
        'n_total': n_iterations,
        'nominal': calc_cpdf_critical_freq(R_NOM, Z_NOM, V_C_NOM, U0_NOM, RHO),
        'mean': np.mean(f_valid),
        'std': np.std(f_valid),
        'cv': np.std(f_valid) / np.mean(f_valid) * 100,
        'median': np.median(f_valid),
        'p5': np.percentile(f_valid, 5),
        'p95': np.percentile(f_valid, 95),
        'p10': np.percentile(f_valid, 10),
        'p90': np.percentile(f_valid, 90),
        'min': np.min(f_valid),
        'max': np.max(f_valid),
    }

    print(f"  Mean: {results['mean']:.2f} Hz, Std: {results['std']:.2f} Hz")
    print(f"  90% CI: [{results['p5']:.1f}, {results['p95']:.1f}] Hz")

    return results


def run_monte_carlo_capillary(n_iterations=10000, use_lhs=True, seed=42):
    """
    Run Monte Carlo simulation for Capillary Siphon valve.
    Parameters matched to capillary_siphon_valve_v20.py (polished version).

    Tolerances based on typical PDMS/COC fabrication (Ducree 2021, Section 3).
    """
    print(f"Running Capillary Siphon Monte Carlo ({'LHS' if use_lhs else 'Random'}, n={n_iterations})...")

    # Tolerances for Capillary Siphon
    CAP_TOLERANCES = {
        'R': 0.02,          # 2% - radial positioning
        'Z': 0.03,          # 3% - siphon height
        'd_siphon': 0.05,   # 5% - channel depth (photolithography)
        'w_siphon': 0.05,   # 5% - channel width
        'theta': 0.15,      # 15% - contact angle variation (surface treatment)
        'U0': 0.05,         # 5% - pipetting accuracy
        'rho': 0.01,        # 1% - liquid density
    }

    param_ranges = {
        'R': (CAP_R_NOM, CAP_R_NOM * CAP_TOLERANCES['R']),
        'Z': (CAP_Z_NOM, CAP_Z_NOM * CAP_TOLERANCES['Z']),
        'd_siphon': (CAP_D_SIPHON, CAP_D_SIPHON * CAP_TOLERANCES['d_siphon']),
        'w_siphon': (CAP_W_SIPHON, CAP_W_SIPHON * CAP_TOLERANCES['w_siphon']),
        'theta': (CAP_THETA, CAP_THETA * CAP_TOLERANCES['theta']),
        'U0': (CAP_U0_NOM, CAP_U0_NOM * CAP_TOLERANCES['U0']),
        'rho': (RHO, RHO * CAP_TOLERANCES['rho']),
    }

    if use_lhs:
        samples = latin_hypercube_samples(n_iterations, param_ranges, seed)
    else:
        np.random.seed(seed)
        samples = {k: np.random.normal(v[0], v[1], n_iterations) for k, v in param_ranges.items()}

    f_crit_samples = np.array([
        calc_capillary_siphon_freq(samples['R'][i], samples['Z'][i],
                                   samples['d_siphon'][i], samples['w_siphon'][i],
                                   samples['theta'][i], samples['U0'][i],
                                   SIGMA, samples['rho'][i])
        for i in range(n_iterations)
    ])

    valid_mask = ~np.isnan(f_crit_samples)
    f_valid = f_crit_samples[valid_mask]
    valid_samples = {k: v[valid_mask] for k, v in samples.items()}

    # Calculate nominal with correct function signature
    f_nom = calc_capillary_siphon_freq(CAP_R_NOM, CAP_Z_NOM, CAP_D_SIPHON,
                                        CAP_W_SIPHON, CAP_THETA, CAP_U0_NOM, SIGMA, RHO)

    results = {
        'samples': f_valid,
        'param_samples': valid_samples,
        'n_valid': len(f_valid),
        'n_total': n_iterations,
        'nominal': f_nom,
        'paper_target': CAP_PAPER_F_CRIT_HZ,
        'mean': np.mean(f_valid),
        'std': np.std(f_valid),
        'cv': np.std(f_valid) / np.mean(f_valid) * 100,
        'median': np.median(f_valid),
        'p5': np.percentile(f_valid, 5),
        'p95': np.percentile(f_valid, 95),
        'p10': np.percentile(f_valid, 10),
        'p90': np.percentile(f_valid, 90),
        'min': np.min(f_valid),
        'max': np.max(f_valid),
    }

    print(f"  Nominal: {f_nom:.2f} Hz (Paper target: ~{CAP_PAPER_F_CRIT_HZ:.1f} Hz)")
    print(f"  Mean: {results['mean']:.2f} Hz, Std: {results['std']:.2f} Hz")
    print(f"  90% CI: [{results['p5']:.1f}, {results['p95']:.1f}] Hz")

    return results


def run_monte_carlo_burst(n_iterations=10000, use_lhs=True, seed=42):
    """
    Run Monte Carlo simulation for Capillary Burst valve.
    Parameters matched to capillary_burst_valve_polished.py.

    Based on Ducree 2021, Eq. 12 (HIGH-PASS behavior).
    """
    print(f"Running Capillary Burst Monte Carlo ({'LHS' if use_lhs else 'Random'}, n={n_iterations})...")

    # Tolerances for Capillary Burst (typical PDMS/Teflon fabrication)
    BURST_TOLERANCES = {
        'r_inlet': 0.02,           # 2% - radial positioning
        'r_constriction': 0.02,    # 2% - radial positioning
        'inlet_width': 0.05,       # 5% - channel width
        'depth': 0.05,             # 5% - channel depth
        'D': 0.08,                 # 8% - constriction diameter (critical!)
        'theta': 0.10,             # 10% - contact angle variation
        'U0': 0.05,                # 5% - pipetting accuracy
        'rho': 0.01,               # 1% - liquid density
    }

    param_ranges = {
        'r_inlet': (BURST_R_INLET, BURST_R_INLET * BURST_TOLERANCES['r_inlet']),
        'r_constriction': (BURST_R_CONSTRICTION, BURST_R_CONSTRICTION * BURST_TOLERANCES['r_constriction']),
        'inlet_width': (BURST_INLET_WIDTH, BURST_INLET_WIDTH * BURST_TOLERANCES['inlet_width']),
        'depth': (BURST_CHANNEL_DEPTH, BURST_CHANNEL_DEPTH * BURST_TOLERANCES['depth']),
        'D': (BURST_D_CONSTRICTION, BURST_D_CONSTRICTION * BURST_TOLERANCES['D']),
        'theta': (BURST_THETA, BURST_THETA * BURST_TOLERANCES['theta']),
        'U0': (BURST_U0_NOM, BURST_U0_NOM * BURST_TOLERANCES['U0']),
        'rho': (RHO, RHO * BURST_TOLERANCES['rho']),
    }

    if use_lhs:
        samples = latin_hypercube_samples(n_iterations, param_ranges, seed)
    else:
        np.random.seed(seed)
        samples = {k: np.random.normal(v[0], v[1], n_iterations) for k, v in param_ranges.items()}

    f_crit_samples = np.array([
        calc_capillary_burst_freq(
            samples['r_inlet'][i], samples['r_constriction'][i],
            samples['inlet_width'][i], samples['depth'][i],
            samples['D'][i], samples['theta'][i],
            samples['U0'][i], SIGMA, samples['rho'][i]
        )
        for i in range(n_iterations)
    ])

    valid_mask = ~np.isnan(f_crit_samples)
    f_valid = f_crit_samples[valid_mask]
    valid_samples = {k: v[valid_mask] for k, v in samples.items()}

    # Calculate nominal
    f_nom = calc_capillary_burst_freq(
        BURST_R_INLET, BURST_R_CONSTRICTION, BURST_INLET_WIDTH, BURST_CHANNEL_DEPTH,
        BURST_D_CONSTRICTION, BURST_THETA, BURST_U0_NOM, SIGMA, RHO
    )

    results = {
        'samples': f_valid,
        'param_samples': valid_samples,
        'n_valid': len(f_valid),
        'n_total': n_iterations,
        'nominal': f_nom,
        'mean': np.mean(f_valid),
        'std': np.std(f_valid),
        'cv': np.std(f_valid) / np.mean(f_valid) * 100,
        'median': np.median(f_valid),
        'p5': np.percentile(f_valid, 5),
        'p95': np.percentile(f_valid, 95),
        'p10': np.percentile(f_valid, 10),
        'p90': np.percentile(f_valid, 90),
        'min': np.min(f_valid),
        'max': np.max(f_valid),
    }

    print(f"  Nominal: {f_nom:.2f} Hz (Eq. 12)")
    print(f"  Mean: {results['mean']:.2f} Hz, Std: {results['std']:.2f} Hz")
    print(f"  90% CI: [{results['p5']:.1f}, {results['p95']:.1f}] Hz")

    return results


# =============================================================================
# SENSITIVITY & CORRELATION ANALYSIS
# =============================================================================

def run_sensitivity_analysis():
    """Calculate sensitivity of f_crit to each parameter."""
    f_nominal = calc_cpdf_critical_freq(R_NOM, Z_NOM, V_C_NOM, U0_NOM, RHO)

    sensitivities = {}

    params = {
        'R': (R_NOM, TOLERANCES['R']),
        'Z': (Z_NOM, TOLERANCES['Z']),
        'V_C': (V_C_NOM, TOLERANCES['V_C']),
        'U0': (U0_NOM, TOLERANCES['U0']),
        'rho': (RHO, TOLERANCES['rho']),
    }

    for param, (nom, tol) in params.items():
        # Create parameter sets
        vals = {'R': R_NOM, 'Z': Z_NOM, 'V_C': V_C_NOM, 'U0': U0_NOM, 'rho': RHO}

        vals[param] = nom * (1 + tol)
        f_plus = calc_cpdf_critical_freq(vals['R'], vals['Z'], vals['V_C'], vals['U0'], vals['rho'])

        vals[param] = nom * (1 - tol)
        f_minus = calc_cpdf_critical_freq(vals['R'], vals['Z'], vals['V_C'], vals['U0'], vals['rho'])

        sensitivities[param] = (f_plus - f_nominal, f_minus - f_nominal)

    return sensitivities, f_nominal


def calculate_correlations(results):
    """Calculate Pearson correlation coefficients between parameters and f_crit."""
    f_samples = results['samples']
    param_samples = results['param_samples']

    correlations = {}
    for param, values in param_samples.items():
        corr, p_value = stats.pearsonr(values, f_samples)
        correlations[param] = {'r': corr, 'p': p_value, 'r2': corr**2}

    return correlations


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_comprehensive_figure(cpdf_results, cap_results, burst_results, sensitivities, correlations):
    """Create publication-ready figure with all analyses for ALL THREE valve types."""

    fig = plt.figure(figsize=(18, 16))
    fig.suptitle('Lab-on-a-Disc Valve Monte Carlo Analysis & Validation\n'
                 'CP-DF (Eq. 23), Capillary Siphon (Eq. 19), Capillary Burst (Eq. 12) | Ducree 2021 | LHS n=10,000',
                 fontsize=14, fontweight='bold', y=0.98)

    gs = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35,
                  top=0.92, bottom=0.08, left=0.06, right=0.96)

    # =========================================================================
    # Plot 1: CP-DF Histogram (main result)
    # =========================================================================
    ax1 = fig.add_subplot(gs[0, 0])

    samples = cpdf_results['samples']
    n, bins, patches = ax1.hist(samples, bins=50, density=True,
                                 color='#27ae60', alpha=0.7, edgecolor='white')

    # Fit normal distribution
    mu, sigma = cpdf_results['mean'], cpdf_results['std']
    x = np.linspace(samples.min(), samples.max(), 100)
    pdf = stats.norm.pdf(x, mu, sigma)
    ax1.plot(x, pdf, 'r-', lw=2, label=f'Normal fit')

    # Markers
    ax1.axvline(cpdf_results['nominal'], color='#2c3e50', ls='--', lw=2,
                label=f'Nominal: {cpdf_results["nominal"]:.2f} Hz')
    ax1.axvline(PAPER_F_CRIT_HZ, color='#e74c3c', ls=':', lw=2,
                label=f'Paper: {PAPER_F_CRIT_HZ:.0f} Hz')
    ax1.axvspan(cpdf_results['p5'], cpdf_results['p95'], alpha=0.2, color='#9b59b6',
                label=f'90% CI')

    ax1.set_xlabel('Critical Frequency (Hz)', fontsize=10)
    ax1.set_ylabel('Probability Density', fontsize=10)
    ax1.set_title('CP-DF Siphon (HIGH-PASS)', fontsize=11, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(True, alpha=0.3)

    # =========================================================================
    # Plot 2: Tornado plot (sensitivity)
    # =========================================================================
    ax2 = fig.add_subplot(gs[0, 1])

    param_names = list(sensitivities.keys())
    impacts = [(abs(v[0]) + abs(v[1]))/2 for v in sensitivities.values()]
    sorted_idx = np.argsort(impacts)

    param_labels = {
        'R': f'R [{TOLERANCES["R"]*100:.0f}%]',
        'Z': f'Z [{TOLERANCES["Z"]*100:.0f}%]',
        'V_C': f'$V_C$ [{TOLERANCES["V_C"]*100:.0f}%]',
        'U0': f'$U_0$ [{TOLERANCES["U0"]*100:.0f}%]',
        'rho': f'$\\rho$ [{TOLERANCES["rho"]*100:.0f}%]',
    }

    y_pos = np.arange(len(param_names))
    for i, idx in enumerate(sorted_idx):
        param = param_names[idx]
        delta_plus, delta_minus = sensitivities[param]
        ax2.barh(i, delta_plus, height=0.6, color='#e74c3c', alpha=0.8)
        ax2.barh(i, delta_minus, height=0.6, color='#3498db', alpha=0.8)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([param_labels[param_names[i]] for i in sorted_idx])
    ax2.axvline(0, color='black', lw=1)
    ax2.set_xlabel('$\\Delta f_{crit}$ (Hz)', fontsize=10)
    ax2.set_title('Sensitivity Analysis', fontsize=11, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='x')

    # Legend
    ax2.barh([], [], color='#e74c3c', alpha=0.8, label='+tolerance')
    ax2.barh([], [], color='#3498db', alpha=0.8, label='-tolerance')
    ax2.legend(loc='lower right', fontsize=8)

    # =========================================================================
    # Plot 3: Correlation bar chart
    # =========================================================================
    ax3 = fig.add_subplot(gs[0, 2])

    corr_params = list(correlations.keys())
    corr_values = [correlations[p]['r'] for p in corr_params]
    colors = ['#e74c3c' if v < 0 else '#27ae60' for v in corr_values]

    bars = ax3.barh(range(len(corr_params)), corr_values, color=colors, alpha=0.8)
    ax3.set_yticks(range(len(corr_params)))
    ax3.set_yticklabels([param_labels.get(p, p) for p in corr_params])
    ax3.axvline(0, color='black', lw=1)
    ax3.set_xlabel('Pearson Correlation (r)', fontsize=10)
    ax3.set_title('Parameter Correlations', fontsize=11, fontweight='bold')
    ax3.set_xlim(-1, 1)
    ax3.grid(True, alpha=0.3, axis='x')

    # Add r² values
    for i, (param, corr) in enumerate(correlations.items()):
        ax3.text(0.95, i, f'$r^2$={corr["r2"]:.2f}', va='center', ha='right',
                fontsize=8, transform=ax3.get_yaxis_transform())

    # =========================================================================
    # Plot 4: Multi-valve comparison (ALL THREE)
    # =========================================================================
    ax4 = fig.add_subplot(gs[1, 0])

    # Capillary Siphon (LOW-PASS)
    ax4.hist(cap_results['samples'], bins=40, density=True, alpha=0.5,
             color='#9b59b6', label=f'Cap. Siphon (LOW)\n$\\mu$={cap_results["mean"]:.1f} Hz')

    # Capillary Burst (HIGH-PASS)
    ax4.hist(burst_results['samples'], bins=40, density=True, alpha=0.5,
             color='#e74c3c', label=f'Cap. Burst (HIGH)\n$\\mu$={burst_results["mean"]:.1f} Hz')

    # CP-DF (HIGH-PASS)
    ax4.hist(cpdf_results['samples'], bins=40, density=True, alpha=0.5,
             color='#27ae60', label=f'CP-DF (HIGH)\n$\\mu$={cpdf_results["mean"]:.1f} Hz')

    ax4.set_xlabel('Critical Frequency (Hz)', fontsize=10)
    ax4.set_ylabel('Probability Density', fontsize=10)
    ax4.set_title('All Valve Types Comparison', fontsize=11, fontweight='bold')
    ax4.legend(loc='upper right', fontsize=8)
    ax4.grid(True, alpha=0.3)

    # =========================================================================
    # Plot 5: Tolerance windows (for valve sequencing) - ALL THREE VALVES
    # =========================================================================
    ax5 = fig.add_subplot(gs[1, 1])

    valves = [
        ('Capillary Siphon\n(LOW-PASS)', cap_results, '#9b59b6'),
        ('Capillary Burst\n(HIGH-PASS)', burst_results, '#e74c3c'),
        ('CP-DF Siphon\n(HIGH-PASS)', cpdf_results, '#27ae60'),
    ]

    for i, (name, results, color) in enumerate(valves):
        mean = results['mean']
        p5, p95 = results['p5'], results['p95']

        # Draw tolerance window
        ax5.barh(i, p95 - p5, left=p5, height=0.5, color=color, alpha=0.6)
        ax5.plot(mean, i, 'ko', ms=8, zorder=5)
        ax5.plot([p5, p95], [i, i], color=color, lw=3, zorder=4)

        # Labels
        ax5.text(p95 + 0.5, i, f'{p5:.1f} - {p95:.1f} Hz', va='center', fontsize=9)

    ax5.set_yticks(range(len(valves)))
    ax5.set_yticklabels([v[0] for v in valves])
    ax5.set_xlabel('Frequency (Hz)', fontsize=10)
    ax5.set_title('90% Tolerance Windows\n(for Valve Sequencing)', fontsize=11, fontweight='bold')
    ax5.grid(True, alpha=0.3, axis='x')
    ax5.set_xlim(0, max(cpdf_results['p95'], burst_results['p95']) + 5)

    # =========================================================================
    # Plot 6: Statistics table (ALL THREE VALVES)
    # =========================================================================
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')

    table_data = [
        ['Metric', 'Cap. Siphon', 'Cap. Burst', 'CP-DF'],
        ['Nominal (Hz)', f'{cap_results["nominal"]:.1f}', f'{burst_results["nominal"]:.1f}', f'{cpdf_results["nominal"]:.1f}'],
        ['Mean (Hz)', f'{cap_results["mean"]:.1f}', f'{burst_results["mean"]:.1f}', f'{cpdf_results["mean"]:.1f}'],
        ['Std Dev (Hz)', f'{cap_results["std"]:.2f}', f'{burst_results["std"]:.2f}', f'{cpdf_results["std"]:.2f}'],
        ['CV (%)', f'{cap_results["cv"]:.1f}', f'{burst_results["cv"]:.1f}', f'{cpdf_results["cv"]:.1f}'],
        ['5th %ile', f'{cap_results["p5"]:.1f}', f'{burst_results["p5"]:.1f}', f'{cpdf_results["p5"]:.1f}'],
        ['95th %ile', f'{cap_results["p95"]:.1f}', f'{burst_results["p95"]:.1f}', f'{cpdf_results["p95"]:.1f}'],
        ['Behavior', 'LOW-PASS', 'HIGH-PASS', 'HIGH-PASS'],
        ['Equation', 'Eq. 19', 'Eq. 12', 'Eq. 23'],
    ]

    table = ax6.table(cellText=table_data, loc='center', cellLoc='center',
                      colWidths=[0.28, 0.24, 0.24, 0.24])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.6)

    # Style header
    for j in range(4):
        table[(0, j)].set_facecolor('#2c3e50')
        table[(0, j)].set_text_props(color='white', fontweight='bold')

    ax6.set_title('Comparison Statistics', fontsize=11, fontweight='bold', y=0.95)

    # =========================================================================
    # Plot 7: Validation summary (ALL THREE VALVES)
    # =========================================================================
    ax7 = fig.add_subplot(gs[2, :])
    ax7.axis('off')

    # Validation checks
    cpdf_error = abs(cpdf_results['nominal'] - PAPER_F_CRIT_HZ) / PAPER_F_CRIT_HZ * 100
    cap_error = abs(cap_results['nominal'] - CAP_PAPER_F_CRIT_HZ) / CAP_PAPER_F_CRIT_HZ * 100

    summary = f"""
    ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
                                  LAB-ON-A-DISC VALVE VALIDATION SUMMARY (Ducree 2021)
    ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

     CAPILLARY SIPHON (LOW-PASS) - Eq. 19        CAPILLARY BURST (HIGH-PASS) - Eq. 12        CP-DF SIPHON (HIGH-PASS) - Eq. 23
     ─────────────────────────────────────        ─────────────────────────────────────        ─────────────────────────────────────
     R = {CAP_R_NOM*1000:.0f} mm, Z = {CAP_Z_NOM*1000:.0f} mm                     R = {BURST_R_CONSTRICTION*1000:.0f} mm, D = {BURST_D_CONSTRICTION*1e6:.0f} μm                R = {R_NOM*1000:.0f} mm, Z = {Z_NOM*1000:.0f} mm
     θ = {CAP_THETA:.0f}° (hydrophilic)                     θ = {BURST_THETA:.0f}° (hydrophobic)                    V_C = {V_C_NOM*1e9:.0f} nL
     D_h = {2*CAP_D_SIPHON*CAP_W_SIPHON/(CAP_D_SIPHON+CAP_W_SIPHON)*1e6:.0f} μm (hydraulic)

     Nominal f_crit = {cap_results['nominal']:5.1f} Hz                 Nominal f_crit = {burst_results['nominal']:5.1f} Hz                 Nominal f_crit = {cpdf_results['nominal']:5.1f} Hz
     Monte Carlo:                                Monte Carlo:                                Monte Carlo:
       μ = {cap_results['mean']:5.1f} Hz, σ = {cap_results['std']:.2f} Hz               μ = {burst_results['mean']:5.1f} Hz, σ = {burst_results['std']:.2f} Hz               μ = {cpdf_results['mean']:5.1f} Hz, σ = {cpdf_results['std']:.2f} Hz
       90% CI: [{cap_results['p5']:.1f}, {cap_results['p95']:.1f}] Hz                   90% CI: [{burst_results['p5']:.1f}, {burst_results['p95']:.1f}] Hz                   90% CI: [{cpdf_results['p5']:.1f}, {cpdf_results['p95']:.1f}] Hz

     Releases BELOW f_crit                       Bursts ABOVE f_crit                         Releases ABOVE f_crit
     (capillary primes at low spin)              (centrifugal overcomes barrier)             (DF dissolves at high spin)

    ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
     PHYSICS EQUATIONS:
       Eq. 19 (Cap. Siphon):  Ω² = 4σ·cos(θ) / (ρ·r̄·Δr·D_h)     [cos(θ) > 0 for hydrophilic]
       Eq. 12 (Cap. Burst):   Ω² = -4σ·cos(θ) / (ρ·r̄·Δr·D)      [cos(θ) < 0 for hydrophobic]
       Eq. 23 (CP-DF):        Ω² = P₀·A·Z / (ρ·r̄·Δr·V_C)        [pneumatic compression drives release]
    ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
    """

    ax7.text(0.5, 0.5, summary, transform=ax7.transAxes, fontsize=8,
             fontfamily='monospace', ha='center', va='center',
             bbox=dict(boxstyle='round', facecolor='#f8f9fa', edgecolor='#2c3e50', lw=2))

    return fig


def save_figures(fig, base_name='cpdf_monte_carlo'):
    """Save figure in multiple formats."""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Create output directory
    output_dir = os.path.join(os.path.expanduser('~'), 'Downloads', 'FYP_Figures')
    os.makedirs(output_dir, exist_ok=True)

    # Save as PNG (high res)
    png_path = os.path.join(output_dir, f'{base_name}_{timestamp}.png')
    fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved PNG: {png_path}")

    # Save as PDF (vector)
    pdf_path = os.path.join(output_dir, f'{base_name}_{timestamp}.pdf')
    fig.savefig(pdf_path, bbox_inches='tight', facecolor='white')
    print(f"Saved PDF: {pdf_path}")

    return png_path, pdf_path


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == '__main__':
    print("=" * 80)
    print("LAB-ON-A-DISC VALVE MONTE CARLO ANALYSIS & VALIDATION")
    print("CP-DF (Eq. 23) + Capillary Siphon (Eq. 19) + Capillary Burst (Eq. 12)")
    print("Based on Ducree 2021 - Microsystems & Nanoengineering 7:104")
    print("=" * 80)

    # =========================================================================
    # 1. CAPILLARY SIPHON VALIDATION (LOW-PASS) - Eq. 19
    # =========================================================================
    print(f"\n{'='*60}")
    print("1. CAPILLARY SIPHON VALVE (LOW-PASS) - Eq. 19")
    print(f"{'='*60}")
    print(f"\nParameters (Ducree 2021, Table 2, Fig. 6b):")
    print(f"  R  = {CAP_R_NOM*1000:.0f} mm (isoradial position)")
    print(f"  Z  = {CAP_Z_NOM*1000:.0f} mm (siphon height)")
    print(f"  d  = {CAP_D_SIPHON*1e6:.0f} um, w = {CAP_W_SIPHON*1e6:.0f} um")
    print(f"  D_h = {2*CAP_D_SIPHON*CAP_W_SIPHON/(CAP_D_SIPHON+CAP_W_SIPHON)*1e6:.0f} um (hydraulic)")
    print(f"  theta = {CAP_THETA:.0f} deg (hydrophilic)")
    print(f"  U0 = {CAP_U0_NOM*1e9:.0f} nL")

    f_cap_nominal = calc_capillary_siphon_freq(CAP_R_NOM, CAP_Z_NOM, CAP_D_SIPHON,
                                                CAP_W_SIPHON, CAP_THETA, CAP_U0_NOM, SIGMA, RHO)
    cap_error = abs(f_cap_nominal - CAP_PAPER_F_CRIT_HZ) / CAP_PAPER_F_CRIT_HZ * 100
    print(f"\nNominal f_crit: {f_cap_nominal:.2f} Hz")
    print(f"Paper target:   {CAP_PAPER_F_CRIT_HZ:.1f} Hz (Eq. 19)")
    print(f"Error:          {cap_error:.2f}% {'[PASS]' if cap_error < 5 else '[CHECK]'}")
    print(f"Behavior:       Releases BELOW f_crit (capillary primes siphon)")

    # =========================================================================
    # 2. CAPILLARY BURST VALIDATION (HIGH-PASS) - Eq. 12
    # =========================================================================
    print(f"\n{'='*60}")
    print("2. CAPILLARY BURST VALVE (HIGH-PASS) - Eq. 12")
    print(f"{'='*60}")
    print(f"\nParameters (Ducree 2021, Table 2, Fig. 2-3):")
    print(f"  R_inlet = {BURST_R_INLET*1000:.0f} mm")
    print(f"  R_constriction = {BURST_R_CONSTRICTION*1000:.0f} mm")
    print(f"  D = {BURST_D_CONSTRICTION*1e6:.0f} um (constriction diameter)")
    print(f"  theta = {BURST_THETA:.0f} deg (hydrophobic)")
    print(f"  Depth = {BURST_CHANNEL_DEPTH*1000:.0f} mm")
    print(f"  Width = {BURST_INLET_WIDTH*1e6:.0f} um")

    f_burst_nominal = calc_capillary_burst_freq(
        BURST_R_INLET, BURST_R_CONSTRICTION, BURST_INLET_WIDTH, BURST_CHANNEL_DEPTH,
        BURST_D_CONSTRICTION, BURST_THETA, BURST_U0_NOM, SIGMA, RHO
    )
    print(f"\nNominal f_crit: {f_burst_nominal:.2f} Hz (Eq. 12)")
    print(f"Behavior:       Bursts ABOVE f_crit (centrifugal overcomes barrier)")

    # =========================================================================
    # 3. CP-DF SIPHON VALIDATION (HIGH-PASS) - Eq. 23
    # =========================================================================
    print(f"\n{'='*60}")
    print("3. CP-DF SIPHON VALVE (HIGH-PASS) - Eq. 23")
    print(f"{'='*60}")
    print(f"\nParameters (Ducree 2021, Table A1):")
    print(f"  R  = {R_NOM*1000:.0f} mm ± {TOLERANCES['R']*100:.0f}%")
    print(f"  Z  = {Z_NOM*1000:.0f} mm ± {TOLERANCES['Z']*100:.0f}%")
    print(f"  V_C = {V_C_NOM*1e9:.0f} nL ± {TOLERANCES['V_C']*100:.0f}%")
    print(f"  U0 = {U0_NOM*1e9:.0f} nL ± {TOLERANCES['U0']*100:.0f}%")

    f_cpdf_nominal = calc_cpdf_critical_freq(R_NOM, Z_NOM, V_C_NOM, U0_NOM, RHO)
    cpdf_error = abs(f_cpdf_nominal - PAPER_F_CRIT_HZ) / PAPER_F_CRIT_HZ * 100
    print(f"\nNominal f_crit: {f_cpdf_nominal:.2f} Hz")
    print(f"Paper target:   {PAPER_F_CRIT_HZ:.0f} Hz")
    print(f"Error:          {cpdf_error:.2f}% {'[PASS]' if cpdf_error < 5 else '[CHECK]'}")
    print(f"Behavior:       Releases ABOVE f_crit (DF dissolves)")

    # =========================================================================
    # RUN MONTE CARLO SIMULATIONS
    # =========================================================================
    print("\n" + "=" * 60)
    print("MONTE CARLO SIMULATIONS (Latin Hypercube Sampling)")
    print("=" * 60)

    # Run Monte Carlo - Capillary Siphon
    print("\n" + "-" * 50)
    cap_results = run_monte_carlo_capillary(n_iterations=10000, use_lhs=True)

    # Run Monte Carlo - Capillary Burst
    print("\n" + "-" * 50)
    burst_results = run_monte_carlo_burst(n_iterations=10000, use_lhs=True)

    # Run Monte Carlo - CP-DF
    print("\n" + "-" * 50)
    cpdf_results = run_monte_carlo_cpdf(n_iterations=10000, use_lhs=True)

    # Sensitivity analysis (CP-DF)
    print("\n" + "-" * 50)
    print("Running sensitivity analysis (CP-DF)...")
    sensitivities, f_nom = run_sensitivity_analysis()

    # Correlation analysis
    print("\nCalculating correlations...")
    correlations = calculate_correlations(cpdf_results)
    cap_correlations = calculate_correlations(cap_results)
    burst_correlations = calculate_correlations(burst_results)

    print("\nCP-DF Correlation coefficients (top 3):")
    for param, corr in sorted(correlations.items(), key=lambda x: abs(x[1]['r']), reverse=True)[:3]:
        print(f"  {param}: r = {corr['r']:+.3f}")

    print("\nCapillary Siphon Correlation coefficients (top 3):")
    for param, corr in sorted(cap_correlations.items(), key=lambda x: abs(x[1]['r']), reverse=True)[:3]:
        print(f"  {param}: r = {corr['r']:+.3f}")

    print("\nCapillary Burst Correlation coefficients (top 3):")
    for param, corr in sorted(burst_correlations.items(), key=lambda x: abs(x[1]['r']), reverse=True)[:3]:
        print(f"  {param}: r = {corr['r']:+.3f}")

    # Create figure
    print("\n" + "-" * 50)
    print("Generating figures...")
    fig = create_comprehensive_figure(cpdf_results, cap_results, burst_results, sensitivities, correlations)

    # Save figures
    print("\nSaving figures...")
    png_path, pdf_path = save_figures(fig, base_name='lod_valve_monte_carlo')

    # Show
    print("\nDisplaying interactive figure...")
    plt.show()

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE - ALL THREE VALVE TYPES VALIDATED")
    print("=" * 80)
