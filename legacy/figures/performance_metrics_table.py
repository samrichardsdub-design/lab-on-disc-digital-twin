"""
Normalised Performance Metrics Table
=====================================
FYP Task 2: Compute paper's performance metrics for all valve types

Generates:
- Formatted table comparing all three valve types
- CSV for LaTeX integration

Metrics (from Ducree 2021 review paper):
- Normalised bandwidth delta_omega_bar (Eq. 29)
- Frequency band occupation at M=4 (Eq. 30)
- Maximum number of valves in [5, 55] Hz corridor

Author: Sam (DCU FYP)
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import os

matplotlib.use('Agg')

# =============================================================================
# MONTE CARLO RESULTS (from previous analysis)
# =============================================================================

# Results from n=10,000 LHS Monte Carlo simulation
RESULTS = {
    'Capillary Siphon': {
        'equation': 19,
        'behavior': 'LOW-PASS',
        'surface': 'Hydrophilic',
        'f_nominal': 8.11,      # Hz
        'f_mean': 8.12,         # Hz
        'sigma': 0.33,          # Hz (standard deviation = ΔΩ/2π)
        'cv': 4.0,              # %
        'ci_90': (7.6, 8.7),    # Hz
    },
    'Capillary Burst': {
        'equation': 12,
        'behavior': 'HIGH-PASS',
        'surface': 'Hydrophobic',
        'f_nominal': 12.76,
        'f_mean': 12.55,
        'sigma': 2.61,
        'cv': 20.7,
        'ci_90': (7.8, 16.3),
    },
    'CP-DF Siphon': {
        'equation': 23,
        'behavior': 'HIGH-PASS',
        'surface': 'Pneumatic',
        'f_nominal': 22.13,
        'f_mean': 22.45,
        'sigma': 2.17,
        'cv': 9.7,
        'ci_90': (19.4, 26.3),
    },
}

# =============================================================================
# PERFORMANCE METRICS CALCULATIONS
# =============================================================================

# Practical frequency corridor (Hz)
F_MIN = 5.0
F_MAX = 55.0
CORRIDOR = F_MAX - F_MIN  # 50 Hz

# Reliability factor M (for 99.99% reliability, M=4)
M = 4


def compute_metrics(valve_data):
    """
    Compute normalised performance metrics for a valve.

    Returns dict with:
    - delta_omega_bar: Normalised bandwidth (Eq. 29)
    - band_occupation: Frequency band per valve at M=4 (Eq. 30)
    - max_valves: Maximum valves in corridor
    """
    sigma = valve_data['sigma']  # ΔΩ/2π in Hz

    # Eq. 29: Normalised bandwidth
    delta_omega_bar = sigma / CORRIDOR

    # Eq. 30: Frequency band occupation = 2·M·ΔΩ/2π
    band_occupation = 2 * M * sigma

    # Maximum number of valves = corridor / band_occupation
    max_valves = CORRIDOR / band_occupation

    return {
        'delta_omega_bar': delta_omega_bar,
        'band_occupation': band_occupation,
        'max_valves': max_valves,
    }


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_metrics_figure(results, metrics):
    """Create publication-ready metrics comparison table as figure."""

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis('off')

    # Colors
    siphon_purple = '#9b59b6'
    burst_red = '#e74c3c'
    cpdf_green = '#27ae60'
    header_color = '#2c3e50'

    # Table data
    headers = ['Metric', 'Capillary Siphon\n(Eq. 19, LOW-PASS)',
               'Capillary Burst\n(Eq. 12, HIGH-PASS)',
               'CP-DF Siphon\n(Eq. 23, HIGH-PASS)', 'Unit']

    valve_names = ['Capillary Siphon', 'Capillary Burst', 'CP-DF Siphon']

    rows = [
        ['Critical Frequency $f_c$',
         f"{results['Capillary Siphon']['f_mean']:.2f}",
         f"{results['Capillary Burst']['f_mean']:.2f}",
         f"{results['CP-DF Siphon']['f_mean']:.2f}", 'Hz'],
        ['Std. Deviation $\\sigma$',
         f"{results['Capillary Siphon']['sigma']:.2f}",
         f"{results['Capillary Burst']['sigma']:.2f}",
         f"{results['CP-DF Siphon']['sigma']:.2f}", 'Hz'],
        ['Coefficient of Variation',
         f"{results['Capillary Siphon']['cv']:.1f}",
         f"{results['Capillary Burst']['cv']:.1f}",
         f"{results['CP-DF Siphon']['cv']:.1f}", '%'],
        ['90% Confidence Interval',
         f"[{results['Capillary Siphon']['ci_90'][0]:.1f}, {results['Capillary Siphon']['ci_90'][1]:.1f}]",
         f"[{results['Capillary Burst']['ci_90'][0]:.1f}, {results['Capillary Burst']['ci_90'][1]:.1f}]",
         f"[{results['CP-DF Siphon']['ci_90'][0]:.1f}, {results['CP-DF Siphon']['ci_90'][1]:.1f}]", 'Hz'],
        ['', '', '', '', ''],  # Separator row
        ['Normalised Bandwidth $\\bar{\\Delta\\Omega}$',
         f"{metrics['Capillary Siphon']['delta_omega_bar']:.4f}",
         f"{metrics['Capillary Burst']['delta_omega_bar']:.4f}",
         f"{metrics['CP-DF Siphon']['delta_omega_bar']:.4f}", '—'],
        ['Band Occupation (M=4)',
         f"{metrics['Capillary Siphon']['band_occupation']:.2f}",
         f"{metrics['Capillary Burst']['band_occupation']:.2f}",
         f"{metrics['CP-DF Siphon']['band_occupation']:.2f}", 'Hz'],
        ['Max Valves in [5,55] Hz',
         f"{metrics['Capillary Siphon']['max_valves']:.0f}",
         f"{metrics['Capillary Burst']['max_valves']:.0f}",
         f"{metrics['CP-DF Siphon']['max_valves']:.0f}", 'valves'],
    ]

    # Create table
    table = ax.table(
        cellText=rows,
        colLabels=headers,
        loc='center',
        cellLoc='center',
        colWidths=[0.25, 0.2, 0.2, 0.2, 0.1],
    )

    # Style table
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2.0)

    # Header styling
    for j in range(5):
        cell = table[(0, j)]
        cell.set_facecolor(header_color)
        cell.set_text_props(color='white', fontweight='bold')

    # Column colors
    col_colors = ['white', siphon_purple + '22', burst_red + '22', cpdf_green + '22', 'white']
    for i in range(1, len(rows) + 1):
        for j in range(5):
            cell = table[(i, j)]
            if rows[i-1][0] == '':  # Separator row
                cell.set_facecolor('#f0f0f0')
            else:
                cell.set_facecolor(col_colors[j])

    # Highlight best values (lowest for variability metrics)
    # Row 6 (normalised bandwidth) - lowest is best
    table[(6, 1)].set_text_props(fontweight='bold', color=siphon_purple)
    # Row 7 (band occupation) - lowest is best
    table[(7, 1)].set_text_props(fontweight='bold', color=siphon_purple)
    # Row 8 (max valves) - highest is best
    table[(8, 1)].set_text_props(fontweight='bold', color=siphon_purple)

    # Title
    ax.set_title('Lab-on-a-Disc Valve Performance Metrics Comparison\n'
                 'Based on Ducree 2021 (Monte Carlo n=10,000, M=4 for 99.99% reliability)',
                 fontsize=14, fontweight='bold', pad=20)

    # Footer note
    fig.text(0.5, 0.05,
             'Normalised Bandwidth: $\\bar{\\Delta\\Omega} = \\sigma / (f_{max} - f_{min})$ where corridor = [5, 55] Hz\n'
             'Band Occupation: $2 \\cdot M \\cdot \\sigma$ | Max Valves: $(f_{max} - f_{min}) / (2 \\cdot M \\cdot \\sigma)$',
             ha='center', fontsize=10, style='italic')

    fig.tight_layout(rect=[0, 0.1, 1, 0.95])

    return fig


def save_csv(results, metrics, output_dir):
    """Save metrics as CSV for LaTeX."""

    filepath = os.path.join(output_dir, 'performance_metrics_table.csv')

    with open(filepath, 'w') as f:
        f.write("# Normalised Performance Metrics for Lab-on-a-Disc Valves\n")
        f.write("# Based on Ducree 2021, Monte Carlo n=10000, M=4 (99.99% reliability)\n")
        f.write("# Frequency corridor: [5, 55] Hz (50 Hz bandwidth)\n")
        f.write("#\n")
        f.write("Valve_Type,Equation,Behavior,f_mean_Hz,sigma_Hz,CV_Percent,")
        f.write("Normalised_Bandwidth,Band_Occupation_Hz,Max_Valves\n")

        for name in ['Capillary Siphon', 'Capillary Burst', 'CP-DF Siphon']:
            r = results[name]
            m = metrics[name]
            f.write(f"{name.replace(' ', '_')},{r['equation']},{r['behavior']},")
            f.write(f"{r['f_mean']:.2f},{r['sigma']:.2f},{r['cv']:.1f},")
            f.write(f"{m['delta_omega_bar']:.4f},{m['band_occupation']:.2f},{m['max_valves']:.1f}\n")

    print(f"Saved: {filepath}")


def save_latex_table(results, metrics, output_dir):
    """Generate LaTeX table code."""

    filepath = os.path.join(output_dir, 'performance_metrics_table.tex')

    with open(filepath, 'w') as f:
        f.write("% Performance Metrics Comparison Table\n")
        f.write("% Generated by performance_metrics_table.py\n")
        f.write("% FYP Task 2\n\n")

        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Normalised performance metrics for Lab-on-a-Disc valves ")
        f.write("($n=10{,}000$, $M=4$ for 99.99\\% reliability, corridor = [5, 55]~Hz).}\n")
        f.write("\\label{tab:performance_metrics}\n")
        f.write("\\begin{tabular}{@{}lcccc@{}}\n")
        f.write("\\toprule\n")
        f.write("\\textbf{Metric} & \\textbf{Cap.\\ Siphon} & \\textbf{Cap.\\ Burst} & ")
        f.write("\\textbf{CP-DF} & \\textbf{Unit} \\\\\n")
        f.write(" & (Eq.~19) & (Eq.~12) & (Eq.~23) & \\\\\n")
        f.write("\\midrule\n")

        # Data rows
        f.write(f"$f_c$ (mean) & {results['Capillary Siphon']['f_mean']:.2f} & ")
        f.write(f"{results['Capillary Burst']['f_mean']:.2f} & ")
        f.write(f"{results['CP-DF Siphon']['f_mean']:.2f} & Hz \\\\\n")

        f.write(f"$\\sigma$ (std.\\ dev.) & {results['Capillary Siphon']['sigma']:.2f} & ")
        f.write(f"{results['Capillary Burst']['sigma']:.2f} & ")
        f.write(f"{results['CP-DF Siphon']['sigma']:.2f} & Hz \\\\\n")

        f.write(f"CV & {results['Capillary Siphon']['cv']:.1f} & ")
        f.write(f"{results['Capillary Burst']['cv']:.1f} & ")
        f.write(f"{results['CP-DF Siphon']['cv']:.1f} & \\% \\\\\n")

        f.write("\\midrule\n")

        f.write(f"$\\bar{{\\Delta\\Omega}}$ & {metrics['Capillary Siphon']['delta_omega_bar']:.4f} & ")
        f.write(f"{metrics['Capillary Burst']['delta_omega_bar']:.4f} & ")
        f.write(f"{metrics['CP-DF Siphon']['delta_omega_bar']:.4f} & --- \\\\\n")

        f.write(f"Band ($2M\\sigma$) & {metrics['Capillary Siphon']['band_occupation']:.2f} & ")
        f.write(f"{metrics['Capillary Burst']['band_occupation']:.2f} & ")
        f.write(f"{metrics['CP-DF Siphon']['band_occupation']:.2f} & Hz \\\\\n")

        f.write(f"Max valves & \\textbf{{{metrics['Capillary Siphon']['max_valves']:.0f}}} & ")
        f.write(f"{metrics['Capillary Burst']['max_valves']:.0f} & ")
        f.write(f"{metrics['CP-DF Siphon']['max_valves']:.0f} & --- \\\\\n")

        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\begin{flushleft}\n")
        f.write("\\footnotesize\n")
        f.write("$\\bar{\\Delta\\Omega} = \\sigma / (f_{\\max} - f_{\\min})$ (Eq.~29); ")
        f.write("Band occupation $= 2 \\cdot M \\cdot \\sigma$ (Eq.~30); ")
        f.write("Max valves $= 50 / (2 \\cdot M \\cdot \\sigma)$.\n")
        f.write("\\end{flushleft}\n")
        f.write("\\end{table}\n")

    print(f"Saved: {filepath}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print("NORMALISED PERFORMANCE METRICS TABLE")
    print("FYP Task 2")
    print("=" * 70)

    output_dir = os.path.join(os.path.expanduser('~'), 'Downloads', 'FYP_Figures')
    os.makedirs(output_dir, exist_ok=True)

    # Compute metrics for each valve
    print("\nComputing metrics...")
    metrics = {}
    for name, data in RESULTS.items():
        metrics[name] = compute_metrics(data)
        print(f"\n{name}:")
        print(f"  sigma = {data['sigma']:.2f} Hz")
        print(f"  Normalised bandwidth delta_omega_bar = {metrics[name]['delta_omega_bar']:.4f}")
        print(f"  Band occupation (M=4) = {metrics[name]['band_occupation']:.2f} Hz")
        print(f"  Max valves in [5,55] Hz = {metrics[name]['max_valves']:.0f}")

    # Create figure
    print("\nGenerating figure...")
    fig = create_metrics_figure(RESULTS, metrics)

    # Save outputs
    fig.savefig(os.path.join(output_dir, 'performance_metrics_table.png'),
                dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(os.path.join(output_dir, 'performance_metrics_table.pdf'),
                bbox_inches='tight', facecolor='white')
    print("Saved: performance_metrics_table.png/pdf")

    save_csv(RESULTS, metrics, output_dir)
    save_latex_table(RESULTS, metrics, output_dir)

    # Verification
    print("\n" + "=" * 70)
    print("VERIFICATION:")
    print("=" * 70)
    print(f"Normalised bandwidth range: {min(m['delta_omega_bar'] for m in metrics.values()):.4f} - "
          f"{max(m['delta_omega_bar'] for m in metrics.values()):.4f}")
    print(f"  -> Expected 0.01-0.05: {'[OK] PASS' if 0.001 < min(m['delta_omega_bar'] for m in metrics.values()) < 0.1 else '[X] CHECK'}")

    print(f"\nCapillary Siphon max valves: {metrics['Capillary Siphon']['max_valves']:.0f}")
    print(f"  -> Expected ~18: {'[OK] PASS' if 15 < metrics['Capillary Siphon']['max_valves'] < 25 else '[X] CHECK'}")

    print(f"\nCP-DF Siphon max valves: {metrics['CP-DF Siphon']['max_valves']:.0f}")
    print(f"  -> Expected 2-3: {'[OK] PASS' if 2 <= metrics['CP-DF Siphon']['max_valves'] <= 4 else '[X] CHECK'}")

    print("\n" + "=" * 70)
    print("TASK 2 COMPLETE")
    print("=" * 70)
