"""
Lab-on-a-Disc Valve Monte Carlo & Tolerance Analysis
=====================================================

This tool performs Monte Carlo simulations to analyze how manufacturing
tolerances affect critical frequencies and valve performance.

Features:
- Parameter uncertainty modeling (dimensions, fluid properties)
- Monte Carlo sampling with configurable iterations
- Statistical analysis of critical frequency distributions
- Sensitivity analysis (tornado plots)
- Tolerance window visualization
- Sequence analysis: checks if valve tolerance windows are separated for reliable actuation
- Export results to CSV

Based on Ducree 2021 paper parameters and equations.
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons
import matplotlib.patches as patches
from scipy import stats as scipy_stats
import csv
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
# PHYSICAL CONSTANTS (nominal values)
# =============================================================================
RHO_NOM = 1000.0          # kg/m^3, water density
P_ATM = 101325.0          # Pa, atmospheric pressure
SIGMA_NOM = 0.072         # N/m, water-air surface tension
THETA_NOM = 120.0         # deg, contact angle (hydrophobic)
CHANNEL_DEPTH_NOM = 150e-6  # m, channel depth

# Color scheme
COLORS = {
    'primary': '#3498db',
    'secondary': '#27ae60',
    'accent': '#e74c3c',
    'warning': '#f39c12',
    'text': '#2c3e50',
    'background': '#ecf0f1',
}


# =============================================================================
# VALVE PHYSICS MODELS
# =============================================================================

def calc_capillary_burst_frequency(r_crest, r_inner, d_constrict, w_constrict,
                                   theta_deg, sigma, rho, depth):
    """Calculate burst frequency for capillary burst valve (Eq. 12)."""
    theta = np.deg2rad(theta_deg)
    cos_theta = np.cos(theta)

    # Hydraulic diameter
    D_h = 2 * d_constrict * w_constrict / (d_constrict + w_constrict)

    # Capillary pressure
    p_cap = 4 * sigma * abs(cos_theta) / D_h

    # Average radius and radial extent
    r_bar = (r_crest + r_inner) / 2
    delta_r = r_crest - r_inner

    if delta_r <= 0 or r_bar <= 0:
        return np.nan

    # Critical angular velocity squared
    omega_sq = p_cap / (rho * r_bar * delta_r)

    if omega_sq <= 0:
        return np.nan

    omega = np.sqrt(omega_sq)
    f_burst = omega / (2 * np.pi)

    return f_burst


def calc_pneumatic_burst_frequency(r0, r1, V_gas0, V_gas_min, rho):
    """Calculate burst frequency for centrifugal pneumatic valve."""
    r_bar = (r0 + r1) / 2
    delta_r = r1 - r0

    if delta_r <= 0 or r_bar <= 0:
        return np.nan

    # Pressure needed to compress gas to minimum
    dp_required = P_ATM * (V_gas0 / V_gas_min - 1)

    omega_sq = dp_required / (rho * r_bar * delta_r)

    if omega_sq <= 0:
        return np.nan

    omega = np.sqrt(omega_sq)
    f_crit = omega / (2 * np.pi)

    return f_crit


def calc_cpdf_siphon_frequency(R, Z, V_C, U0, rho):
    """
    Calculate critical frequency for CP-DF siphon valve (Eq. 23 from Ducree 2021).

    Uses the full geometry calculation matching the valve file:
    - Accounts for liquid distribution across inlet, isoradial, and siphon
    - r_bar and delta_r calculated from meniscus positions

    omega^2 = p0 * A_siphon * Z / (rho * r_bar * delta_r * V_C)
    """
    # Fixed geometry constants (matching valve file)
    A0 = 1.0e-3 * 5.0e-3          # m^2 - inlet cross-section (1mm x 5mm)
    U_ISO = 1.0e-3 * 1.0e-3 * 15e-3  # m^3 - isoradial volume
    A_siphon = 0.5e-3 * 0.8e-3    # m^2 - siphon cross-section (0.5mm x 0.8mm)

    # Meniscus at crest position
    r = R - Z  # Front meniscus at crest

    # Rear meniscus from volume continuity
    liquid_in_siphon = A_siphon * Z
    r0 = R - (U0 - U_ISO - liquid_in_siphon) / A0

    # Mean radial position and liquid extent
    r_bar = 0.5 * (r + r0)
    delta_r = r - r0

    # Bounds check: delta_r should be reasonable (1-20mm typically)
    if delta_r <= 1e-3 or delta_r > 25e-3:  # Must be between 1mm and 25mm
        return np.nan
    if r_bar <= 5e-3 or r_bar > 50e-3:  # Must be reasonable radial position
        return np.nan
    if V_C <= 0:
        return np.nan

    # Critical angular velocity squared (Eq. 23)
    omega_sq = P_ATM * A_siphon * Z / (rho * r_bar * delta_r * V_C)

    if omega_sq <= 0:
        return np.nan

    omega = np.sqrt(omega_sq)
    f_crit = omega / (2 * np.pi)

    # Bounds check: frequency should be reasonable (5-100 Hz)
    if f_crit < 5 or f_crit > 100:
        return np.nan

    return f_crit


def calc_capillary_siphon_frequency(R_crest, Z, d_siphon, w_siphon, theta_deg, sigma, rho):
    """Calculate critical frequency for capillary siphon valve (Eq. 19)."""
    theta = np.deg2rad(theta_deg)
    cos_theta = np.cos(theta)

    # Hydraulic diameter
    D_h = 2 * d_siphon * w_siphon / (d_siphon + w_siphon)

    # Capillary pressure (negative for hydrophilic)
    p_cap = 4 * sigma * cos_theta / D_h

    # Average radius and height
    r_bar = R_crest + Z/2

    if Z <= 0 or r_bar <= 0:
        return np.nan

    omega_sq = abs(p_cap) / (rho * r_bar * Z)

    if omega_sq <= 0:
        return np.nan

    omega = np.sqrt(omega_sq)
    f_crit = omega / (2 * np.pi)

    return f_crit


def calc_isoradial_pneumatic_frequency(R, Z, V_gas0, V_gas_min, rho):
    """Calculate critical frequency for isoradial pneumatic valve.

    Similar principle to centrifugal pneumatic but with isoradial geometry.
    Uses gas compression to provide counter-pressure.
    """
    r_bar = R
    delta_r = Z  # Liquid column height

    if delta_r <= 0 or r_bar <= 0:
        return np.nan

    # Pressure needed to compress gas
    dp_required = P_ATM * (V_gas0 / V_gas_min - 1)

    omega_sq = dp_required / (rho * r_bar * delta_r)

    if omega_sq <= 0:
        return np.nan

    omega = np.sqrt(omega_sq)
    f_crit = omega / (2 * np.pi)

    return f_crit


# =============================================================================
# PARAMETER DEFINITIONS WITH TOLERANCES
# =============================================================================

# Default parameters with tolerances (value, std_dev_fraction)
# std_dev_fraction = relative standard deviation as fraction of nominal value

CAPILLARY_BURST_PARAMS = {
    'r_crest': {'nominal': 30e-3, 'tol_frac': 0.02, 'unit': 'm', 'desc': 'Crest radius'},
    'r_inner': {'nominal': 25e-3, 'tol_frac': 0.02, 'unit': 'm', 'desc': 'Inner radius'},
    'd_constrict': {'nominal': 150e-6, 'tol_frac': 0.10, 'unit': 'm', 'desc': 'Constriction depth'},
    'w_constrict': {'nominal': 100e-6, 'tol_frac': 0.10, 'unit': 'm', 'desc': 'Constriction width'},
    'theta': {'nominal': 120.0, 'tol_frac': 0.05, 'unit': 'deg', 'desc': 'Contact angle'},
    'sigma': {'nominal': 0.072, 'tol_frac': 0.05, 'unit': 'N/m', 'desc': 'Surface tension'},
    'rho': {'nominal': 1000.0, 'tol_frac': 0.01, 'unit': 'kg/m^3', 'desc': 'Liquid density'},
}

PNEUMATIC_PARAMS = {
    'r0': {'nominal': 25e-3, 'tol_frac': 0.02, 'unit': 'm', 'desc': 'Inner meniscus radius'},
    'r1': {'nominal': 35e-3, 'tol_frac': 0.02, 'unit': 'm', 'desc': 'Outer meniscus radius'},
    'V_gas0': {'nominal': 50e-12, 'tol_frac': 0.15, 'unit': 'm^3', 'desc': 'Initial gas volume'},
    'V_gas_min': {'nominal': 25e-12, 'tol_frac': 0.15, 'unit': 'm^3', 'desc': 'Minimum gas volume'},
    'rho': {'nominal': 1000.0, 'tol_frac': 0.01, 'unit': 'kg/m^3', 'desc': 'Liquid density'},
}

CPDF_SIPHON_PARAMS = {
    'R': {'nominal': 30e-3, 'tol_frac': 0.02, 'unit': 'm', 'desc': 'Siphon crest radius'},
    'Z': {'nominal': 10e-3, 'tol_frac': 0.03, 'unit': 'm', 'desc': 'Siphon height'},
    'V_C': {'nominal': 200e-9, 'tol_frac': 0.05, 'unit': 'm^3', 'desc': 'Compression chamber (200 uL)'},
    'U0': {'nominal': 100e-9, 'tol_frac': 0.05, 'unit': 'm^3', 'desc': 'Inlet volume (100 uL)'},
    'rho': {'nominal': 1000.0, 'tol_frac': 0.01, 'unit': 'kg/m^3', 'desc': 'Liquid density'},
}

CAPILLARY_SIPHON_PARAMS = {
    'R_crest': {'nominal': 22e-3, 'tol_frac': 0.02, 'unit': 'm', 'desc': 'Siphon crest radius'},
    'Z': {'nominal': 8e-3, 'tol_frac': 0.05, 'unit': 'm', 'desc': 'Siphon height'},
    'd_siphon': {'nominal': 150e-6, 'tol_frac': 0.10, 'unit': 'm', 'desc': 'Siphon depth'},
    'w_siphon': {'nominal': 150e-6, 'tol_frac': 0.10, 'unit': 'm', 'desc': 'Siphon width'},
    'theta': {'nominal': 40.0, 'tol_frac': 0.10, 'unit': 'deg', 'desc': 'Contact angle'},
    'sigma': {'nominal': 0.072, 'tol_frac': 0.05, 'unit': 'N/m', 'desc': 'Surface tension'},
    'rho': {'nominal': 1000.0, 'tol_frac': 0.01, 'unit': 'kg/m^3', 'desc': 'Liquid density'},
}

# Isoradial Pneumatic valve (DF-based, similar geometry to CP-DF but different principle)
ISORADIAL_PNEUMATIC_PARAMS = {
    'R': {'nominal': 30e-3, 'tol_frac': 0.02, 'unit': 'm', 'desc': 'Radial position'},
    'Z': {'nominal': 5e-3, 'tol_frac': 0.05, 'unit': 'm', 'desc': 'Channel height'},
    'V_gas0': {'nominal': 60e-12, 'tol_frac': 0.12, 'unit': 'm^3', 'desc': 'Initial gas volume'},
    'V_gas_min': {'nominal': 30e-12, 'tol_frac': 0.12, 'unit': 'm^3', 'desc': 'Compressed gas volume'},
    'rho': {'nominal': 1000.0, 'tol_frac': 0.01, 'unit': 'kg/m^3', 'desc': 'Liquid density'},
}

VALVE_CONFIGS = {
    'Capillary Burst': {
        'params': CAPILLARY_BURST_PARAMS,
        'calc_func': calc_capillary_burst_frequency,
        'type': 'HIGH-PASS',
        'color': '#3498db',
    },
    'CP-DF Siphon': {
        'params': CPDF_SIPHON_PARAMS,
        'calc_func': calc_cpdf_siphon_frequency,
        'type': 'HIGH-PASS',
        'color': '#27ae60',
    },
    'Capillary Siphon': {
        'params': CAPILLARY_SIPHON_PARAMS,
        'calc_func': calc_capillary_siphon_frequency,
        'type': 'LOW-PASS',
        'color': '#9b59b6',
    },
}


# =============================================================================
# MONTE CARLO SIMULATION
# =============================================================================

def run_monte_carlo(valve_name, n_iterations=10000, custom_params=None):
    """Run Monte Carlo simulation for a valve.

    Args:
        valve_name: Name of valve from VALVE_CONFIGS
        n_iterations: Number of Monte Carlo samples
        custom_params: Optional dict to override default parameters

    Returns:
        Dictionary with results including frequencies, statistics, sensitivity
    """
    config = VALVE_CONFIGS[valve_name]
    params = config['params'].copy()

    # Apply custom parameters if provided
    if custom_params:
        for key, value in custom_params.items():
            if key in params:
                params[key]['nominal'] = value

    calc_func = config['calc_func']

    # Sample parameters
    sampled_params = {}
    for name, spec in params.items():
        nominal = spec['nominal']
        std = nominal * spec['tol_frac']
        samples = np.random.normal(nominal, std, n_iterations)

        # Ensure physical constraints (positive values, etc.)
        samples = np.clip(samples, nominal * 0.5, nominal * 1.5)
        sampled_params[name] = samples

    # Calculate frequencies for each sample
    frequencies = np.zeros(n_iterations)

    for i in range(n_iterations):
        sample_dict = {name: samples[i] for name, samples in sampled_params.items()}

        if valve_name == 'Capillary Burst':
            f = calc_func(
                sample_dict['r_crest'], sample_dict['r_inner'],
                sample_dict['d_constrict'], sample_dict['w_constrict'],
                sample_dict['theta'], sample_dict['sigma'], sample_dict['rho'],
                CHANNEL_DEPTH_NOM
            )
        elif valve_name == 'CP-DF Siphon':
            f = calc_func(
                sample_dict['R'], sample_dict['Z'],
                sample_dict['V_C'], sample_dict['U0'],
                sample_dict['rho']
            )
        elif valve_name == 'Capillary Siphon':
            f = calc_func(
                sample_dict['R_crest'], sample_dict['Z'],
                sample_dict['d_siphon'], sample_dict['w_siphon'],
                sample_dict['theta'], sample_dict['sigma'], sample_dict['rho']
            )
        else:
            f = np.nan

        frequencies[i] = f

    # Remove NaN values
    valid_mask = ~np.isnan(frequencies)
    valid_frequencies = frequencies[valid_mask]

    if len(valid_frequencies) == 0:
        return None

    # Calculate statistics
    stats_result = {
        'mean': np.mean(valid_frequencies),
        'std': np.std(valid_frequencies),
        'median': np.median(valid_frequencies),
        'p5': np.percentile(valid_frequencies, 5),
        'p95': np.percentile(valid_frequencies, 95),
        'min': np.min(valid_frequencies),
        'max': np.max(valid_frequencies),
        'cv': np.std(valid_frequencies) / np.mean(valid_frequencies) * 100,  # Coefficient of variation %
        'n_valid': len(valid_frequencies),
        'n_total': n_iterations,
    }

    # Calculate nominal frequency
    nominal_dict = {name: spec['nominal'] for name, spec in params.items()}
    if valve_name == 'Capillary Burst':
        f_nominal = calc_func(
            nominal_dict['r_crest'], nominal_dict['r_inner'],
            nominal_dict['d_constrict'], nominal_dict['w_constrict'],
            nominal_dict['theta'], nominal_dict['sigma'], nominal_dict['rho'],
            CHANNEL_DEPTH_NOM
        )
    elif valve_name == 'CP-DF Siphon':
        f_nominal = calc_func(
            nominal_dict['R'], nominal_dict['Z'],
            nominal_dict['V_C'], nominal_dict['U0'],
            nominal_dict['rho']
        )
    elif valve_name == 'Capillary Siphon':
        f_nominal = calc_func(
            nominal_dict['R_crest'], nominal_dict['Z'],
            nominal_dict['d_siphon'], nominal_dict['w_siphon'],
            nominal_dict['theta'], nominal_dict['sigma'], nominal_dict['rho']
        )
    else:
        f_nominal = np.nan

    stats_result['nominal'] = f_nominal

    # Sensitivity analysis
    sensitivity = {}
    for param_name in params.keys():
        # Vary this parameter by +/- 10% while keeping others at nominal
        delta = 0.10

        test_dict_plus = nominal_dict.copy()
        test_dict_plus[param_name] = nominal_dict[param_name] * (1 + delta)

        test_dict_minus = nominal_dict.copy()
        test_dict_minus[param_name] = nominal_dict[param_name] * (1 - delta)

        if valve_name == 'Capillary Burst':
            f_plus = calc_func(
                test_dict_plus['r_crest'], test_dict_plus['r_inner'],
                test_dict_plus['d_constrict'], test_dict_plus['w_constrict'],
                test_dict_plus['theta'], test_dict_plus['sigma'], test_dict_plus['rho'],
                CHANNEL_DEPTH_NOM
            )
            f_minus = calc_func(
                test_dict_minus['r_crest'], test_dict_minus['r_inner'],
                test_dict_minus['d_constrict'], test_dict_minus['w_constrict'],
                test_dict_minus['theta'], test_dict_minus['sigma'], test_dict_minus['rho'],
                CHANNEL_DEPTH_NOM
            )
        elif valve_name == 'CP-DF Siphon':
            f_plus = calc_func(
                test_dict_plus['R'], test_dict_plus['Z'],
                test_dict_plus['V_C'], test_dict_plus['U0'],
                test_dict_plus['rho']
            )
            f_minus = calc_func(
                test_dict_minus['R'], test_dict_minus['Z'],
                test_dict_minus['V_C'], test_dict_minus['U0'],
                test_dict_minus['rho']
            )
        elif valve_name == 'Capillary Siphon':
            f_plus = calc_func(
                test_dict_plus['R_crest'], test_dict_plus['Z'],
                test_dict_plus['d_siphon'], test_dict_plus['w_siphon'],
                test_dict_plus['theta'], test_dict_plus['sigma'], test_dict_plus['rho']
            )
            f_minus = calc_func(
                test_dict_minus['R_crest'], test_dict_minus['Z'],
                test_dict_minus['d_siphon'], test_dict_minus['w_siphon'],
                test_dict_minus['theta'], test_dict_minus['sigma'], test_dict_minus['rho']
            )
        else:
            f_plus = f_minus = np.nan

        # Sensitivity as % change in f per 10% change in parameter
        if not np.isnan(f_plus) and not np.isnan(f_minus) and f_nominal > 0:
            sens_range = (f_plus - f_minus) / f_nominal * 100 / (2 * delta * 100) * 10
            sensitivity[param_name] = {
                'f_plus': f_plus,
                'f_minus': f_minus,
                'sensitivity': sens_range,  # % change in f per 10% change in param
                'desc': params[param_name]['desc'],
            }

    return {
        'valve_name': valve_name,
        'valve_type': config['type'],
        'frequencies': valid_frequencies,
        'sampled_params': sampled_params,
        'params': params,
        'stats': stats_result,
        'sensitivity': sensitivity,
    }


# =============================================================================
# RELIABILITY & DESIGN MARGIN ANALYSIS
# =============================================================================

def calc_reliability_metrics(results, target_freq=None, margin_hz=2.0):
    """
    Calculate reliability metrics for a valve.

    Args:
        results: Monte Carlo results dict
        target_freq: Target actuation frequency (uses nominal if None)
        margin_hz: Required frequency margin in Hz

    Returns:
        Dictionary with reliability metrics
    """
    stats = results['stats']
    frequencies = results['frequencies']
    valve_type = results['valve_type']

    if target_freq is None:
        target_freq = stats['nominal']

    # For HIGH-PASS valves: want to actuate ABOVE f_crit
    # For LOW-PASS valves: want to actuate BELOW f_crit
    if valve_type == 'HIGH-PASS':
        # Probability that valve opens at target frequency
        # (target must be > f_crit for valve to open)
        prob_open = np.mean(frequencies < target_freq) * 100

        # Probability of success with margin
        # (want f_crit + margin < target)
        prob_with_margin = np.mean(frequencies + margin_hz < target_freq) * 100

        # Design margin: how much above worst-case f_crit?
        design_margin = target_freq - stats['p95']

    else:  # LOW-PASS
        # For low-pass: opens BELOW f_crit
        prob_open = np.mean(frequencies > target_freq) * 100
        prob_with_margin = np.mean(frequencies - margin_hz > target_freq) * 100
        design_margin = stats['p5'] - target_freq

    # Safety factor (ratio of margin to std dev)
    safety_factor = abs(design_margin) / stats['std'] if stats['std'] > 0 else 0

    # Process capability indices (Cp, Cpk)
    # Using +/- 3 sigma as specification limits around nominal
    usl = stats['nominal'] * 1.15  # Upper spec limit (+15%)
    lsl = stats['nominal'] * 0.85  # Lower spec limit (-15%)
    cp = (usl - lsl) / (6 * stats['std']) if stats['std'] > 0 else 0
    cpk_upper = (usl - stats['mean']) / (3 * stats['std']) if stats['std'] > 0 else 0
    cpk_lower = (stats['mean'] - lsl) / (3 * stats['std']) if stats['std'] > 0 else 0
    cpk = min(cpk_upper, cpk_lower)

    return {
        'target_freq': target_freq,
        'prob_open': prob_open,
        'prob_with_margin': prob_with_margin,
        'design_margin': design_margin,
        'safety_factor': safety_factor,
        'cp': cp,
        'cpk': cpk,
        'margin_hz': margin_hz,
    }


def get_manufacturing_recommendations(results):
    """
    Generate manufacturing recommendations based on sensitivity analysis.

    Returns list of recommendations prioritized by impact.
    """
    sensitivity = results['sensitivity']
    params = results['params']

    # Sort by absolute sensitivity
    sorted_sens = sorted(sensitivity.items(),
                        key=lambda x: abs(x[1]['sensitivity']),
                        reverse=True)

    recommendations = []

    for param_name, sens_data in sorted_sens[:3]:  # Top 3 most sensitive
        sens_val = sens_data['sensitivity']
        desc = sens_data['desc']
        param_info = params[param_name]
        tol_pct = param_info['tol_frac'] * 100

        # Recommendation based on sensitivity
        if abs(sens_val) > 5:  # High sensitivity
            priority = "HIGH"
            action = f"Tighten tolerance from +/-{tol_pct:.0f}% to +/-{tol_pct/2:.0f}%"
        elif abs(sens_val) > 2:
            priority = "MEDIUM"
            action = f"Monitor closely during manufacturing"
        else:
            priority = "LOW"
            action = f"Current tolerance acceptable"

        recommendations.append({
            'parameter': desc,
            'sensitivity': sens_val,
            'current_tol': tol_pct,
            'priority': priority,
            'action': action,
        })

    return recommendations


# =============================================================================
# ALL VALVES COMPARISON
# =============================================================================

def run_all_valves_comparison(n_iterations=10000):
    """
    Run Monte Carlo for all valves and create comparison visualization.
    """
    print("\n" + "="*60)
    print("ALL VALVES COMPARISON")
    print("="*60)

    all_results = {}
    for valve_name in VALVE_CONFIGS.keys():
        print(f"  Analyzing {valve_name}...")
        results = run_monte_carlo(valve_name, n_iterations)
        if results:
            # Add reliability metrics
            results['reliability'] = calc_reliability_metrics(results)
            results['recommendations'] = get_manufacturing_recommendations(results)
            all_results[valve_name] = results

    return all_results


def plot_all_valves_comparison(all_results, save_path=None):
    """
    Create comprehensive comparison of all valves.
    """
    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor('white')
    fig.suptitle('Lab-on-a-Disc Valves: Monte Carlo Comparison',
                 fontsize=16, fontweight='bold', y=0.98)

    # =========================================================================
    # 1. Frequency distributions overlay (top left)
    # =========================================================================
    ax1 = fig.add_axes([0.06, 0.55, 0.42, 0.38])

    for valve_name, results in all_results.items():
        color = VALVE_CONFIGS[valve_name]['color']
        freqs = results['frequencies']
        ax1.hist(freqs, bins=40, alpha=0.4, color=color, label=valve_name, density=True)
        ax1.axvline(results['stats']['nominal'], color=color, ls='--', lw=2, alpha=0.8)

    ax1.set_xlabel('Critical Frequency (Hz)', fontsize=11)
    ax1.set_ylabel('Probability Density', fontsize=11)
    ax1.set_title('Frequency Distributions Comparison', fontweight='bold')
    ax1.legend(fontsize=9, loc='upper right')
    ax1.grid(True, alpha=0.3)

    # =========================================================================
    # 2. Box plot comparison (top right)
    # =========================================================================
    ax2 = fig.add_axes([0.55, 0.55, 0.40, 0.38])

    valve_names = list(all_results.keys())
    positions = np.arange(len(valve_names))
    box_data = [all_results[name]['frequencies'] for name in valve_names]
    colors = [VALVE_CONFIGS[name]['color'] for name in valve_names]

    bp = ax2.boxplot(box_data, positions=positions, patch_artist=True, widths=0.6)

    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    # Add nominal markers
    for i, name in enumerate(valve_names):
        nom = all_results[name]['stats']['nominal']
        ax2.plot(i, nom, 'k*', markersize=12, label='Nominal' if i == 0 else '')

    ax2.set_xticks(positions)
    ax2.set_xticklabels([n.replace(' ', '\n') for n in valve_names], fontsize=9)
    ax2.set_ylabel('Critical Frequency (Hz)', fontsize=11)
    ax2.set_title('Frequency Spread Comparison (Box Plot)', fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')

    # =========================================================================
    # 3. Reliability comparison (bottom left)
    # =========================================================================
    ax3 = fig.add_axes([0.06, 0.08, 0.42, 0.38])

    # Bar chart of CV and safety factor
    x = np.arange(len(valve_names))
    width = 0.35

    cvs = [all_results[name]['stats']['cv'] for name in valve_names]
    safety_factors = [all_results[name]['reliability']['safety_factor'] for name in valve_names]

    bars1 = ax3.bar(x - width/2, cvs, width, label='CV (%)', color=COLORS['primary'], alpha=0.8)
    ax3.set_ylabel('Coefficient of Variation (%)', color=COLORS['primary'])
    ax3.tick_params(axis='y', labelcolor=COLORS['primary'])

    ax3_twin = ax3.twinx()
    bars2 = ax3_twin.bar(x + width/2, safety_factors, width, label='Safety Factor',
                         color=COLORS['secondary'], alpha=0.8)
    ax3_twin.set_ylabel('Safety Factor (sigma)', color=COLORS['secondary'])
    ax3_twin.tick_params(axis='y', labelcolor=COLORS['secondary'])

    ax3.set_xticks(x)
    ax3.set_xticklabels([n.replace(' ', '\n') for n in valve_names], fontsize=9)
    ax3.set_title('Variability & Safety Margin Comparison', fontweight='bold')

    # Combined legend
    ax3.legend([bars1, bars2], ['CV (%)', 'Safety Factor'], loc='upper right')

    # =========================================================================
    # 4. Summary table (bottom right)
    # =========================================================================
    ax4 = fig.add_axes([0.55, 0.08, 0.40, 0.38])
    ax4.axis('off')

    # Create summary table
    table_data = []
    headers = ['Valve', 'Type', 'f_nom (Hz)', 'CV (%)', '90% CI', 'Design\nMargin']

    for name in valve_names:
        r = all_results[name]
        s = r['stats']
        rel = r['reliability']
        table_data.append([
            name.replace(' ', '\n'),
            r['valve_type'],
            f"{s['nominal']:.1f}",
            f"{s['cv']:.1f}",
            f"[{s['p5']:.0f}, {s['p95']:.0f}]",
            f"{rel['design_margin']:+.1f} Hz"
        ])

    table = ax4.table(cellText=table_data, colLabels=headers,
                      loc='center', cellLoc='center',
                      colWidths=[0.22, 0.12, 0.12, 0.10, 0.22, 0.14])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.8)

    # Style header
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    # Alternate row colors
    for i in range(1, len(table_data) + 1):
        for j in range(len(headers)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#ecf0f1')

    ax4.set_title('Summary Statistics', fontweight='bold', y=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved comparison to {save_path}")

    return fig


def plot_cumulative_distribution(results, ax=None):
    """
    Plot cumulative distribution function (CDF) for a valve.
    Shows probability of actuation at each frequency.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    frequencies = np.sort(results['frequencies'])
    cdf = np.arange(1, len(frequencies) + 1) / len(frequencies)

    valve_type = results['valve_type']
    color = VALVE_CONFIGS.get(results['valve_name'], {}).get('color', COLORS['primary'])

    ax.plot(frequencies, cdf * 100, color=color, lw=2, label=results['valve_name'])

    # Mark key percentiles
    stats = results['stats']
    ax.axhline(50, color='gray', ls=':', alpha=0.5)
    ax.axvline(stats['median'], color='gray', ls=':', alpha=0.5)
    ax.axvline(stats['p5'], color='orange', ls='--', alpha=0.7, label='5th/95th %ile')
    ax.axvline(stats['p95'], color='orange', ls='--', alpha=0.7)
    ax.axvline(stats['nominal'], color='red', ls='-', alpha=0.7, label='Nominal')

    # Annotation
    if valve_type == 'HIGH-PASS':
        ax.text(0.02, 0.98, 'HIGH-PASS: Opens when f > f_crit',
                transform=ax.transAxes, fontsize=9, va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    else:
        ax.text(0.02, 0.98, 'LOW-PASS: Opens when f < f_crit',
                transform=ax.transAxes, fontsize=9, va='top',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

    ax.set_xlabel('Critical Frequency (Hz)', fontsize=11)
    ax.set_ylabel('Cumulative Probability (%)', fontsize=11)
    ax.set_title(f'{results["valve_name"]} - Cumulative Distribution', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)

    return ax


# =============================================================================
# SEQUENCE ANALYSIS
# =============================================================================

def run_sequence_analysis(n_iterations=10000):
    """
    Run Monte Carlo for all valves and analyze frequency separation.

    For reliable valve sequencing, tolerance windows (90% CI) should not overlap.
    Returns analysis of which valves can be reliably sequenced.
    """
    print("\n" + "="*60)
    print("VALVE SEQUENCE ANALYSIS")
    print("="*60)
    print("\nRunning Monte Carlo for all valves...")

    all_results = {}
    for valve_name in VALVE_CONFIGS.keys():
        results = run_monte_carlo(valve_name, n_iterations)
        if results:
            all_results[valve_name] = results
            print(f"  {valve_name}: {results['stats']['p5']:.1f} - {results['stats']['p95']:.1f} Hz (90% CI)")

    # Sort by nominal frequency (ascending for HIGH-PASS sequencing)
    sorted_valves = sorted(all_results.items(), key=lambda x: x[1]['stats']['nominal'])

    # Analyze separation
    print("\n" + "-"*60)
    print("FREQUENCY SEQUENCE (sorted by nominal f_crit):")
    print("-"*60)

    sequence_info = []
    for i, (name, results) in enumerate(sorted_valves):
        stats = results['stats']
        valve_type = results['valve_type']

        info = {
            'name': name,
            'type': valve_type,
            'nominal': stats['nominal'],
            'p5': stats['p5'],
            'p95': stats['p95'],
            'mean': stats['mean'],
            'std': stats['std'],
        }
        sequence_info.append(info)

        print(f"\n{i+1}. {name} ({valve_type})")
        print(f"   Nominal: {stats['nominal']:.1f} Hz")
        print(f"   90% CI:  [{stats['p5']:.1f}, {stats['p95']:.1f}] Hz")

    # Check for overlaps between adjacent valves
    print("\n" + "-"*60)
    print("SEPARATION ANALYSIS:")
    print("-"*60)

    overlaps = []
    for i in range(len(sequence_info) - 1):
        v1 = sequence_info[i]
        v2 = sequence_info[i+1]

        # Gap between upper bound of v1 and lower bound of v2
        gap = v2['p5'] - v1['p95']

        # Check if tolerance windows overlap
        overlap = v1['p95'] > v2['p5']

        if overlap:
            overlap_amount = v1['p95'] - v2['p5']
            print(f"\n  WARNING: {v1['name']} <-> {v2['name']}")
            print(f"  OVERLAP: {overlap_amount:.1f} Hz")
            print(f"  Risk of mis-actuation during sequencing!")
            overlaps.append((v1['name'], v2['name'], overlap_amount))
        else:
            print(f"\n  OK: {v1['name']} -> {v2['name']}")
            print(f"  Separation gap: {gap:.1f} Hz")
            print(f"  Safe for sequencing")

    # Summary
    print("\n" + "="*60)
    print("SEQUENCE SUMMARY")
    print("="*60)

    if overlaps:
        print(f"\n  Found {len(overlaps)} overlapping valve pair(s):")
        for v1, v2, amt in overlaps:
            print(f"    - {v1} / {v2}: {amt:.1f} Hz overlap")
        print("\n  RECOMMENDATION: Adjust valve geometry to separate frequencies")
    else:
        print("\n  All valves have non-overlapping tolerance windows")
        print("  Safe for frequency-based sequencing!")

    return all_results, sequence_info


def plot_sequence_analysis(all_results, sequence_info, save_path=None):
    """Create visualization of valve sequencing tolerance windows."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.patch.set_facecolor('white')
    fig.suptitle('Valve Sequence Analysis - Tolerance Windows',
                 fontsize=14, fontweight='bold', color=COLORS['text'])

    # =========================================================================
    # Top plot: Frequency spectrum with all valve windows
    # =========================================================================
    ax1 = axes[0]

    # Color map for valves (now uses VALVE_CONFIGS colors)
    valve_colors = {name: config['color'] for name, config in VALVE_CONFIGS.items()}

    y_positions = np.arange(len(sequence_info))

    for i, info in enumerate(sequence_info):
        name = info['name']
        color = valve_colors.get(name, 'gray')

        # 90% confidence interval bar
        ax1.barh(i, info['p95'] - info['p5'], left=info['p5'], height=0.6,
                color=color, alpha=0.4, edgecolor=color, linewidth=2,
                label=f"{name}" if i == 0 else "")

        # 1-sigma bar (darker)
        ax1.barh(i, 2*info['std'], left=info['mean']-info['std'], height=0.3,
                color=color, alpha=0.8)

        # Nominal marker
        ax1.plot(info['nominal'], i, 'k|', markersize=15, markeredgewidth=2)

        # Labels
        label_text = f"{name}\n({info['type']})"
        ax1.text(info['p5'] - 2, i, label_text, ha='right', va='center', fontsize=9)

        # Frequency annotations
        ax1.text(info['p5'], i + 0.35, f"{info['p5']:.0f}", ha='center', va='bottom', fontsize=8, color=color)
        ax1.text(info['p95'], i + 0.35, f"{info['p95']:.0f}", ha='center', va='bottom', fontsize=8, color=color)

    ax1.set_yticks(y_positions)
    ax1.set_yticklabels([''] * len(sequence_info))
    ax1.set_xlabel('Critical Frequency (Hz)', fontsize=11)
    ax1.set_title('Tolerance Windows (90% CI shown, 1σ darker)', fontsize=11, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='x')
    ax1.set_xlim(0, max(info['p95'] for info in sequence_info) * 1.1)

    # Add legend for bar meanings
    ax1.plot([], [], 'k|', markersize=10, markeredgewidth=2, label='Nominal')
    ax1.legend(loc='upper right', fontsize=9)

    # =========================================================================
    # Bottom plot: Separation gaps
    # =========================================================================
    ax2 = axes[1]

    if len(sequence_info) > 1:
        gaps = []
        gap_labels = []
        gap_colors = []

        for i in range(len(sequence_info) - 1):
            v1 = sequence_info[i]
            v2 = sequence_info[i+1]
            gap = v2['p5'] - v1['p95']
            gaps.append(gap)
            gap_labels.append(f"{v1['name']}\n->\n{v2['name']}")
            gap_colors.append(COLORS['secondary'] if gap > 0 else COLORS['accent'])

        x_pos = np.arange(len(gaps))
        bars = ax2.bar(x_pos, gaps, color=gap_colors, alpha=0.8, edgecolor='white', linewidth=2)

        ax2.axhline(0, color='black', linewidth=1, linestyle='--')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(gap_labels, fontsize=9)
        ax2.set_ylabel('Frequency Gap (Hz)', fontsize=11)
        ax2.set_title('Separation Between Adjacent Valves (positive = safe, negative = overlap)',
                      fontsize=11, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')

        # Add value labels on bars
        for i, (gap, bar) in enumerate(zip(gaps, bars)):
            y_offset = 2 if gap >= 0 else -5
            color = 'green' if gap > 0 else 'red'
            ax2.text(i, gap + y_offset, f"{gap:.1f} Hz", ha='center', va='bottom' if gap >= 0 else 'top',
                    fontsize=10, fontweight='bold', color=color)

            # Add status
            status = "SAFE" if gap > 0 else "OVERLAP!"
            ax2.text(i, gap/2, status, ha='center', va='center', fontsize=8,
                    fontweight='bold', color='white' if gap > 0 else 'white',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.8))

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved sequence analysis to {save_path}")

    return fig


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_monte_carlo_results(results, save_path=None):
    """Create visualization of Monte Carlo results."""
    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor('white')

    valve_name = results['valve_name']
    valve_type = results['valve_type']
    frequencies = results['frequencies']
    stats = results['stats']
    sensitivity = results['sensitivity']

    # Title
    fig.suptitle(f'{valve_name} - Monte Carlo Tolerance Analysis',
                fontsize=14, fontweight='bold', color=COLORS['text'])

    # ==========================================================================
    # 1. Histogram of critical frequencies
    # ==========================================================================
    ax1 = fig.add_axes([0.08, 0.55, 0.40, 0.35])

    n, bins, patches_hist = ax1.hist(frequencies, bins=50, color=COLORS['primary'],
                                      alpha=0.7, edgecolor='white', density=True)

    # Fit normal distribution
    mu, sigma = stats['mean'], stats['std']
    x = np.linspace(frequencies.min(), frequencies.max(), 100)
    pdf = scipy_stats.norm.pdf(x, mu, sigma)
    ax1.plot(x, pdf, 'r-', lw=2, label='Normal fit')

    # Mark key values
    ax1.axvline(stats['nominal'], color=COLORS['accent'], ls='--', lw=2, label=f'Nominal: {stats["nominal"]:.1f} Hz')
    ax1.axvline(mu, color=COLORS['secondary'], ls='-', lw=2, label=f'Mean: {mu:.1f} Hz')
    ax1.axvline(stats['p5'], color='orange', ls=':', lw=1.5, label=f'5th %ile: {stats["p5"]:.1f} Hz')
    ax1.axvline(stats['p95'], color='orange', ls=':', lw=1.5, label=f'95th %ile: {stats["p95"]:.1f} Hz')

    ax1.set_xlabel('Critical Frequency (Hz)', fontsize=10)
    ax1.set_ylabel('Probability Density', fontsize=10)
    ax1.set_title('Frequency Distribution', fontsize=11, fontweight='bold')
    ax1.legend(fontsize=8, loc='upper right')
    ax1.grid(True, alpha=0.3)

    # ==========================================================================
    # 2. Statistics summary
    # ==========================================================================
    ax2 = fig.add_axes([0.55, 0.55, 0.40, 0.35])
    ax2.axis('off')

    # Info box
    info_text = f"""
    {valve_name} ({valve_type})

    Monte Carlo Statistics (n = {stats['n_valid']:,}):

    Nominal frequency:    {stats['nominal']:.2f} Hz
    Mean frequency:       {stats['mean']:.2f} Hz
    Std deviation:        {stats['std']:.2f} Hz
    Coeff. of variation:  {stats['cv']:.1f}%

    Median:               {stats['median']:.2f} Hz
    5th percentile:       {stats['p5']:.2f} Hz
    95th percentile:      {stats['p95']:.2f} Hz
    Range:                {stats['min']:.2f} - {stats['max']:.2f} Hz

    90% Confidence Window:
    {stats['p5']:.1f} Hz to {stats['p95']:.1f} Hz
    (width: {stats['p95'] - stats['p5']:.1f} Hz)
    """

    ax2.text(0.05, 0.95, info_text, transform=ax2.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#f8f9fa', edgecolor='#ddd'))

    ax2.set_title('Statistical Summary', fontsize=11, fontweight='bold')

    # ==========================================================================
    # 3. Sensitivity analysis (tornado plot)
    # ==========================================================================
    ax3 = fig.add_axes([0.08, 0.08, 0.40, 0.38])

    # Sort by absolute sensitivity
    sens_items = sorted(sensitivity.items(), key=lambda x: abs(x[1]['sensitivity']), reverse=True)

    param_names = [item[1]['desc'] for item in sens_items]
    sens_values = [item[1]['sensitivity'] for item in sens_items]

    y_pos = np.arange(len(param_names))
    # Red = increasing parameter DECREASES frequency
    # Green = increasing parameter INCREASES frequency
    bar_colors = [COLORS['accent'] if v < 0 else COLORS['secondary'] for v in sens_values]

    bars = ax3.barh(y_pos, sens_values, color=bar_colors, alpha=0.8, edgecolor='white')
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(param_names, fontsize=9)
    ax3.set_xlabel('Effect on Frequency (%)', fontsize=10)
    ax3.set_title('Parameter Sensitivity Analysis\n(How much does each parameter affect the critical frequency?)',
                  fontsize=11, fontweight='bold')
    ax3.axvline(0, color='black', lw=1)
    ax3.grid(True, alpha=0.3, axis='x')

    # Add value annotations on bars
    for i, (bar, val) in enumerate(zip(bars, sens_values)):
        # Position text at end of bar
        x_pos = val + (0.3 if val >= 0 else -0.3)
        ha = 'left' if val >= 0 else 'right'
        effect = "↑" if val > 0 else "↓"
        ax3.text(x_pos, i, f'{abs(val):.1f}% {effect}', va='center', ha=ha,
                fontsize=8, fontweight='bold', color=bar_colors[i])

    # Add legend explanation
    ax3.text(0.02, 0.98, 'Green: ↑ param → ↑ frequency\nRed: ↑ param → ↓ frequency',
             transform=ax3.transAxes, fontsize=8, va='top',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    # ==========================================================================
    # 4. Tolerance window visualization
    # ==========================================================================
    ax4 = fig.add_axes([0.55, 0.08, 0.40, 0.38])

    # Box plot style visualization
    f_nom = stats['nominal']
    f_mean = stats['mean']
    f_std = stats['std']
    f_p5 = stats['p5']
    f_p95 = stats['p95']

    # Draw tolerance window
    ax4.axhspan(f_p5, f_p95, alpha=0.3, color=COLORS['secondary'], label='90% confidence')
    ax4.axhspan(f_mean - f_std, f_mean + f_std, alpha=0.3, color=COLORS['primary'], label='1 std dev')

    ax4.axhline(f_nom, color=COLORS['accent'], ls='--', lw=2, label='Nominal')
    ax4.axhline(f_mean, color=COLORS['primary'], ls='-', lw=2, label='Mean')
    ax4.axhline(f_p5, color='orange', ls=':', lw=1.5)
    ax4.axhline(f_p95, color='orange', ls=':', lw=1.5)

    # Add annotations
    ax4.text(0.5, f_nom, f'  {f_nom:.1f} Hz (nominal)', va='center', fontsize=9, color=COLORS['accent'])
    ax4.text(0.5, f_mean, f'  {f_mean:.1f} Hz (mean)', va='center', fontsize=9, color=COLORS['primary'])
    ax4.text(0.5, f_p95, f'  {f_p95:.1f} Hz (95%)', va='center', fontsize=9, color='orange')
    ax4.text(0.5, f_p5, f'  {f_p5:.1f} Hz (5%)', va='center', fontsize=9, color='orange')

    ax4.set_xlim(0, 1)
    ax4.set_ylim(f_p5 - (f_p95 - f_p5) * 0.3, f_p95 + (f_p95 - f_p5) * 0.3)
    ax4.set_xticks([])
    ax4.set_ylabel('Critical Frequency (Hz)', fontsize=10)
    ax4.set_title('Tolerance Window', fontsize=11, fontweight='bold')
    ax4.legend(fontsize=8, loc='upper right')

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    return fig


def export_results_csv(results, filepath):
    """Export Monte Carlo results to CSV."""
    stats = results['stats']
    sensitivity = results['sensitivity']

    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)

        # Header
        writer.writerow(['Monte Carlo Analysis Results'])
        writer.writerow(['Valve', results['valve_name']])
        writer.writerow(['Type', results['valve_type']])
        writer.writerow(['Generated', datetime.now().strftime('%Y-%m-%d %H:%M:%S')])
        writer.writerow([])

        # Statistics
        writer.writerow(['STATISTICS'])
        writer.writerow(['Metric', 'Value', 'Unit'])
        writer.writerow(['Nominal frequency', f'{stats["nominal"]:.4f}', 'Hz'])
        writer.writerow(['Mean frequency', f'{stats["mean"]:.4f}', 'Hz'])
        writer.writerow(['Std deviation', f'{stats["std"]:.4f}', 'Hz'])
        writer.writerow(['Coeff. of variation', f'{stats["cv"]:.2f}', '%'])
        writer.writerow(['Median', f'{stats["median"]:.4f}', 'Hz'])
        writer.writerow(['5th percentile', f'{stats["p5"]:.4f}', 'Hz'])
        writer.writerow(['95th percentile', f'{stats["p95"]:.4f}', 'Hz'])
        writer.writerow(['Minimum', f'{stats["min"]:.4f}', 'Hz'])
        writer.writerow(['Maximum', f'{stats["max"]:.4f}', 'Hz'])
        writer.writerow(['Valid samples', stats['n_valid'], ''])
        writer.writerow(['Total samples', stats['n_total'], ''])
        writer.writerow([])

        # Sensitivity
        writer.writerow(['SENSITIVITY ANALYSIS'])
        writer.writerow(['Parameter', 'Description', 'Sensitivity (%/10%)', 'f(-10%)', 'f(+10%)'])
        for param_name, sens_data in sensitivity.items():
            writer.writerow([
                param_name,
                sens_data['desc'],
                f'{sens_data["sensitivity"]:.2f}',
                f'{sens_data["f_minus"]:.4f}',
                f'{sens_data["f_plus"]:.4f}',
            ])

    print(f"Exported results to {filepath}")


# =============================================================================
# INTERACTIVE APPLICATION
# =============================================================================

class MonteCarloApp:
    def __init__(self):
        self.fig = plt.figure(figsize=(18, 10))
        self.fig.patch.set_facecolor('white')

        self.current_valve = 'Capillary Burst'
        self.n_iterations = 10000
        self.results = None

        # Valve selector (3 valves)
        self.ax_valve_select = self.fig.add_axes([0.02, 0.78, 0.12, 0.18])
        self.ax_valve_select.set_facecolor('#f0f4f8')
        valve_names = list(VALVE_CONFIGS.keys())
        self.valve_check = CheckButtons(self.ax_valve_select, valve_names,
                                        [name == self.current_valve for name in valve_names])
        self.valve_check.on_clicked(self.on_valve_select)
        for label in self.valve_check.labels:
            label.set_fontsize(9)
        self.ax_valve_select.set_title('Select Valve', fontsize=10, fontweight='bold')

        # Iteration slider
        self.ax_iter = self.fig.add_axes([0.02, 0.67, 0.12, 0.04])
        self.iter_slider = Slider(self.ax_iter, 'Iterations', 1000, 50000,
                                  valinit=self.n_iterations, valstep=1000)
        self.iter_slider.on_changed(self.on_iter_change)

        # Run button
        self.ax_run = self.fig.add_axes([0.02, 0.58, 0.12, 0.06])
        self.run_button = Button(self.ax_run, 'RUN ANALYSIS', color=COLORS['secondary'],
                                 hovercolor='#2ecc71')
        self.run_button.label.set_fontweight('bold')
        self.run_button.label.set_color('white')
        self.run_button.on_clicked(self.run_analysis)

        # Sequence analysis button
        self.ax_sequence = self.fig.add_axes([0.02, 0.50, 0.12, 0.06])
        self.sequence_button = Button(self.ax_sequence, 'SEQUENCE\nANALYSIS', color=COLORS['primary'],
                                      hovercolor='#5dade2')
        self.sequence_button.label.set_fontweight('bold')
        self.sequence_button.label.set_color('white')
        self.sequence_button.label.set_fontsize(9)
        self.sequence_button.on_clicked(self.run_sequence)

        # COMPARE ALL button
        self.ax_compare = self.fig.add_axes([0.02, 0.42, 0.12, 0.06])
        self.compare_button = Button(self.ax_compare, 'COMPARE\nALL VALVES', color='#9b59b6',
                                     hovercolor='#a569bd')
        self.compare_button.label.set_fontweight('bold')
        self.compare_button.label.set_color('white')
        self.compare_button.label.set_fontsize(9)
        self.compare_button.on_clicked(self.run_comparison)

        # CDF Plot button
        self.ax_cdf = self.fig.add_axes([0.02, 0.35, 0.12, 0.05])
        self.cdf_button = Button(self.ax_cdf, 'Show CDF', color='#1abc9c')
        self.cdf_button.label.set_color('white')
        self.cdf_button.on_clicked(self.show_cdf)

        # Export button
        self.ax_export = self.fig.add_axes([0.02, 0.28, 0.12, 0.05])
        self.export_button = Button(self.ax_export, 'Export CSV', color='#95a5a6')
        self.export_button.on_clicked(self.export_csv)

        # Info text area
        self.ax_info = self.fig.add_axes([0.02, 0.02, 0.12, 0.24])
        self.ax_info.axis('off')
        self.info_text = self.ax_info.text(0.05, 0.95,
            "Analysis Tips:\n\n"
            "RUN: Analyze\nselected valve\n\n"
            "SEQUENCE: Check\nvalve separation\nfor sequencing\n\n"
            "COMPARE: All 3\nvalves side-by-side\n\n"
            "CDF: Cumulative\nprobability plot",
            transform=self.ax_info.transAxes, fontsize=8,
            va='top', fontfamily='sans-serif',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0f4f8', alpha=0.9))

        # Results area
        self.results_axes = []

        # Initial run
        self.run_analysis(None)

    def on_valve_select(self, label):
        # Only allow one selection
        for i, name in enumerate(VALVE_CONFIGS.keys()):
            if name != label:
                self.valve_check.set_active(i) if self.valve_check.get_status()[i] else None
        self.current_valve = label

    def on_iter_change(self, val):
        self.n_iterations = int(val)

    def run_sequence(self, event):
        """Run sequence analysis showing all valve tolerance windows."""
        print("\nOpening Sequence Analysis window...")
        all_results, sequence_info = run_sequence_analysis(self.n_iterations)
        plot_sequence_analysis(all_results, sequence_info)
        plt.show()

    def run_comparison(self, event):
        """Run comparison of all valves."""
        print("\nRunning all valves comparison...")
        all_results = run_all_valves_comparison(self.n_iterations)
        plot_all_valves_comparison(all_results)
        plt.show()

    def show_cdf(self, event):
        """Show cumulative distribution function for current valve."""
        if self.results is None:
            print("Run analysis first!")
            return
        fig, ax = plt.subplots(figsize=(10, 6))
        plot_cumulative_distribution(self.results, ax)
        plt.tight_layout()
        plt.show()

    def run_analysis(self, event):
        # Clear previous results
        for ax in self.results_axes:
            ax.remove()
        self.results_axes = []

        print(f"Running Monte Carlo analysis for {self.current_valve}...")
        print(f"  Iterations: {self.n_iterations}")

        self.results = run_monte_carlo(self.current_valve, self.n_iterations)

        if self.results is None:
            print("  ERROR: Analysis failed")
            return

        print(f"  Nominal: {self.results['stats']['nominal']:.2f} Hz")
        print(f"  Mean: {self.results['stats']['mean']:.2f} Hz")
        print(f"  Std: {self.results['stats']['std']:.2f} Hz")
        print(f"  90% CI: [{self.results['stats']['p5']:.2f}, {self.results['stats']['p95']:.2f}] Hz")

        self._plot_results()
        self.fig.canvas.draw_idle()

    def _plot_results(self):
        if self.results is None:
            return

        stats = self.results['stats']
        frequencies = self.results['frequencies']
        sensitivity = self.results['sensitivity']

        # Histogram
        ax1 = self.fig.add_axes([0.20, 0.55, 0.35, 0.38])
        self.results_axes.append(ax1)

        ax1.hist(frequencies, bins=50, color=COLORS['primary'], alpha=0.7,
                edgecolor='white', density=True)
        ax1.axvline(stats['nominal'], color=COLORS['accent'], ls='--', lw=2, label='Nominal')
        ax1.axvline(stats['mean'], color=COLORS['secondary'], ls='-', lw=2, label='Mean')
        ax1.axvline(stats['p5'], color='orange', ls=':', lw=1.5, label='5th/95th %ile')
        ax1.axvline(stats['p95'], color='orange', ls=':', lw=1.5)

        ax1.set_xlabel('Critical Frequency (Hz)')
        ax1.set_ylabel('Probability Density')
        ax1.set_title(f'{self.current_valve} - Frequency Distribution', fontweight='bold')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)

        # Stats summary with reliability metrics
        ax2 = self.fig.add_axes([0.60, 0.55, 0.35, 0.38])
        self.results_axes.append(ax2)
        ax2.axis('off')

        # Calculate reliability metrics
        reliability = calc_reliability_metrics(self.results)
        recommendations = get_manufacturing_recommendations(self.results)

        summary = f"""
{self.current_valve}
({self.results['valve_type']} valve)

Statistics (n = {stats['n_valid']:,}):
  Nominal:     {stats['nominal']:>8.2f} Hz
  Mean:        {stats['mean']:>8.2f} Hz
  Std Dev:     {stats['std']:>8.2f} Hz
  CV:          {stats['cv']:>8.1f} %
  90% Window:  [{stats['p5']:.1f}, {stats['p95']:.1f}] Hz

Reliability Analysis:
  Design Margin:   {reliability['design_margin']:>+6.1f} Hz
  Safety Factor:   {reliability['safety_factor']:>6.2f} sigma
  Cpk Index:       {reliability['cpk']:>6.2f}

Top Manufacturing Priority:
  {recommendations[0]['parameter']}
  Sensitivity: {recommendations[0]['sensitivity']:.1f}%
  Action: {recommendations[0]['action']}
        """
        ax2.text(0.05, 0.95, summary, transform=ax2.transAxes, fontsize=9,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#f8f9fa'))

        # Tornado plot - shows how each parameter affects critical frequency
        ax3 = self.fig.add_axes([0.20, 0.08, 0.75, 0.38])
        self.results_axes.append(ax3)

        sens_items = sorted(sensitivity.items(), key=lambda x: abs(x[1]['sensitivity']), reverse=True)
        param_names = [item[1]['desc'] for item in sens_items]
        sens_values = [item[1]['sensitivity'] for item in sens_items]

        y_pos = np.arange(len(param_names))
        # Red = increasing parameter DECREASES frequency
        # Green = increasing parameter INCREASES frequency
        bar_colors = [COLORS['accent'] if v < 0 else COLORS['secondary'] for v in sens_values]

        bars = ax3.barh(y_pos, sens_values, color=bar_colors, alpha=0.8, edgecolor='white')
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(param_names, fontsize=9)
        ax3.set_xlabel('Effect on Frequency (%)', fontsize=10)
        ax3.set_title('Parameter Sensitivity: Which dimensions matter most?\n'
                      '(Bars show % change in f_crit when parameter increases by 10%)',
                      fontweight='bold', fontsize=10)
        ax3.axvline(0, color='black', lw=1)
        ax3.grid(True, alpha=0.3, axis='x')

        # Add value annotations on bars
        for i, (bar, val) in enumerate(zip(bars, sens_values)):
            x_pos = val + (0.2 if val >= 0 else -0.2)
            ha = 'left' if val >= 0 else 'right'
            effect = "↑f" if val > 0 else "↓f"
            ax3.text(x_pos, i, f'{abs(val):.1f}% {effect}', va='center', ha=ha,
                    fontsize=8, fontweight='bold', color=bar_colors[i])

        # Legend
        ax3.text(0.98, 0.02, 'Green: ↑ param → ↑ frequency\nRed: ↑ param → ↓ frequency',
                 transform=ax3.transAxes, fontsize=8, va='bottom', ha='right',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))

        self.fig.suptitle('Monte Carlo Tolerance Analysis',
                         fontsize=14, fontweight='bold', color=COLORS['text'])

    def export_csv(self, event):
        if self.results is None:
            print("No results to export. Run analysis first.")
            return

        filename = f"monte_carlo_{self.current_valve.replace(' ', '_').lower()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        export_results_csv(self.results, filename)

    def show(self):
        plt.show()


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("Lab-on-a-Disc Valve Monte Carlo & Tolerance Analysis")
    print("=" * 60)
    print("")
    print("This tool analyzes how manufacturing tolerances affect")
    print("critical frequencies for different valve types.")
    print("")
    print("Available valves:")
    for name, config in VALVE_CONFIGS.items():
        print(f"  - {name} ({config['type']})")
    print("")
    print("Starting interactive application...")
    print("")

    app = MonteCarloApp()
    app.show()


if __name__ == '__main__':
    main()
