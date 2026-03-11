================================================================================
LAB-ON-A-DISC VALVE FYP DATA FOR LATEX FORMATTING
================================================================================
Student: Sam, DCU Final Year Project
Source: Ducree 2021, Microsystems & Nanoengineering 7:104
DOI: https://doi.org/10.1038/s41378-021-00317-3
Generated: 2026-02-28

================================================================================
DATA VALIDATION (QUADRUPLE CHECKED)
================================================================================

All values verified against:
1. The Ducree 2021 paper equations (Eq. 12, 19, 23)
2. The cpdf_monte_carlo_validation.py simulation output
3. The individual valve simulation files (polished versions)

CRITICAL PHYSICS NOTES:
- Eq. 19 (Capillary Siphon) uses POSITIVE cosine: +4*sigma*cos(theta)
- Eq. 12 (Capillary Burst) uses NEGATIVE cosine: -4*sigma*cos(theta)
- This sign difference is because:
  * Capillary Siphon: theta = 30 degrees (hydrophilic), cos(30) > 0
  * Capillary Burst: theta = 120 degrees (hydrophobic), cos(120) < 0
- The negative sign in Eq. 12 ensures the square root argument is positive

MONTE CARLO RESULTS (n=10,000, Latin Hypercube Sampling):
                        Nominal    Mean     Std Dev   90% CI           Paper
Capillary Siphon (Eq.19): 8.11 Hz   8.12 Hz  0.33 Hz  [7.6, 8.7] Hz    8.1 Hz
Capillary Burst (Eq.12): 12.76 Hz  12.55 Hz  2.61 Hz  [7.8, 16.3] Hz   ---
CP-DF Siphon (Eq.23):    22.13 Hz  22.45 Hz  2.17 Hz  [19.4, 26.3] Hz  22 Hz

Validation errors vs paper:
- Capillary Siphon: 0.15% (EXCELLENT)
- CP-DF Siphon: 0.61% (EXCELLENT)
- Capillary Burst: No paper target available

================================================================================
FILE DESCRIPTIONS
================================================================================

CSV DATA FILES (for generating tables):

1. monte_carlo_statistics.csv
   - Contains: Mean, Std Dev, CV, 90% CI for each valve
   - Format: Header comments explain each column
   - Special values: "Not_in_paper" and "Not_applicable" used instead of dashes

2. valve_parameters.csv
   - Contains: All physical parameters from Ducree 2021 Table 2
   - Format: Each valve has its own column
   - Special values: "N/A" means parameter not applicable to that valve

3. sensitivity_analysis.csv
   - Contains: Pearson correlation coefficients (r) for each parameter
   - Ranked by |r| (most influential parameter first)
   - Includes interpretation of what each correlation means

LATEX CODE:

4. lod_valve_figures.tex
   - Contains: 4 publication-ready tables + 2 PGFPlots figures
   - Uses exact values from Monte Carlo simulation
   - Includes footnotes explaining all symbols
   - Color definitions match the Python simulation figures
   - Ready to copy-paste into your document

FIGURE FILES:

PNG (300 DPI raster):
- capillary_burst_schematic.png   (3-panel valve states)
- capillary_siphon_schematic.png  (3-panel valve states)
- cpdf_siphon_schematic.png       (3-panel valve states)
- valve_comparison.png            (all valves + response curves)
- physics_equations_summary.png   (all equations)
- monte_carlo_capillary_burst.png (histogram with stats)
- monte_carlo_capillary_siphon.png
- monte_carlo_cpdf_siphon.png
- lod_valve_monte_carlo_*.png     (combined analysis)

PDF (vector graphics - better for printing):
- Same filenames with .pdf extension

================================================================================
HOW TO USE WITH CLAUDE
================================================================================

1. Upload these files to Claude:
   - monte_carlo_statistics.csv
   - valve_parameters.csv
   - sensitivity_analysis.csv
   - lod_valve_figures.tex
   - Your existing LaTeX document (or just the preamble/style)

2. Example prompts for Claude:
   - "Format these tables to match my document style"
   - "Convert the CSV data into booktabs-style LaTeX tables"
   - "Adjust the PGFPlots colors to match my document theme"
   - "Write appropriate figure captions for my FYP"
   - "Create a results section discussing these Monte Carlo findings"

3. For schematics:
   - Use the PNG/PDF files directly with \includegraphics
   - Example: \includegraphics[width=0.8\textwidth]{capillary_burst_schematic.png}

================================================================================
REQUIRED LATEX PACKAGES
================================================================================

Add these to your document preamble:

\usepackage{pgfplots}      % For PGFPlots figures
\usepackage{booktabs}      % For professional tables
\usepackage{siunitx}       % For units (Hz, mm, etc.)
\usepackage{amsmath}       % For equations
\pgfplotsset{compat=1.18}  % PGFPlots compatibility

================================================================================
VALVE BEHAVIOR SUMMARY
================================================================================

LOW-PASS (opens at LOW frequency):
- Capillary Siphon (Eq. 19): f_crit = 8.1 Hz
  * Below f_crit: Capillary force primes siphon -> RELEASES liquid
  * Above f_crit: Centrifugal force overpowers -> RETAINS liquid

HIGH-PASS (opens at HIGH frequency):
- Capillary Burst (Eq. 12): f_crit = 12.6 Hz
  * Below f_crit: Capillary barrier holds -> RETAINS liquid
  * Above f_crit: Centrifugal overcomes barrier -> BURSTS/releases

- CP-DF Siphon (Eq. 23): f_crit = 22.4 Hz
  * Below f_crit: Dissolvable Film intact -> RETAINS liquid
  * Above f_crit: DF dissolves, gas escapes -> RELEASES liquid

================================================================================
END OF README
================================================================================
