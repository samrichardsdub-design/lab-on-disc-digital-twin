"""
Microfluidic Valve Optimizer
============================
Combined tool for:
- Single valve optimization (with parameter control)
- ELISA protocol generation

Author: Sam (DCU FYP)
Date: 2026-03-28
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc, norm
import threading
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import math
import os

# =============================================================================
# CONSTANTS
# =============================================================================
RHO = 1000.0
SIGMA_SURFACE = 0.072
P0 = 101325.0
d0, w0 = 1.0e-3, 5.0e-3
A0 = d0 * w0
d_siphon, w_siphon = 0.5e-3, 0.8e-3
A_siphon = d_siphon * w_siphon
U_ISO = d_siphon * w_siphon * 15e-3
CAP_U0_NOM = 100e-9

TOLERANCES = {'R': 0.02, 'Z': 0.03, 'd': 0.05, 'w': 0.05, 'D': 0.08, 'V_C': 0.08, 'theta': 0.05, 'U0': 0.05}

PARAM_INFO = {
    'Capillary Siphon': {
        'R': {'name': 'Radial position', 'unit': 'mm', 'scale': 1000, 'bounds': (18e-3, 52e-3)},
        'Z': {'name': 'Crest height', 'unit': 'mm', 'scale': 1000, 'bounds': (3e-3, 15e-3)},
        'd': {'name': 'Channel depth', 'unit': 'um', 'scale': 1e6, 'bounds': (0.15e-3, 0.8e-3)},
        'w': {'name': 'Channel width', 'unit': 'um', 'scale': 1e6, 'bounds': (0.2e-3, 1.0e-3)},
        'theta': {'name': 'Contact angle', 'unit': 'deg', 'scale': 1, 'bounds': (15, 60)},
        'U0': {'name': 'Liquid volume', 'unit': '\u03bcL', 'scale': 1e9, 'bounds': (50e-9, 300e-9)},
    },
    'Capillary Burst': {
        'R_inlet': {'name': 'Inlet radius', 'unit': 'mm', 'scale': 1000, 'bounds': (15e-3, 42e-3)},
        'R_constriction': {'name': 'Constriction radius', 'unit': 'mm', 'scale': 1000, 'bounds': (20e-3, 50e-3)},
        'w': {'name': 'Channel width', 'unit': 'um', 'scale': 1e6, 'bounds': (150e-6, 600e-6)},
        'd': {'name': 'Channel depth', 'unit': 'um', 'scale': 1e6, 'bounds': (0.2e-3, 1.0e-3)},
        'D': {'name': 'Constriction diameter', 'unit': 'um', 'scale': 1e6, 'bounds': (50e-6, 400e-6)},
        'theta': {'name': 'Contact angle', 'unit': 'deg', 'scale': 1, 'bounds': (100, 150)},
        'U0': {'name': 'Liquid volume', 'unit': '\u03bcL', 'scale': 1e9, 'bounds': (0.5e-9, 10e-9)},
    },
    'CP-DF Siphon': {
        'R': {'name': 'Radial position', 'unit': 'mm', 'scale': 1000, 'bounds': (18e-3, 52e-3)},
        'Z': {'name': 'Crest height', 'unit': 'mm', 'scale': 1000, 'bounds': (3e-3, 15e-3)},
        'V_C': {'name': 'Chamber volume', 'unit': '\u03bcL', 'scale': 1e9, 'bounds': (50e-9, 400e-9)},
        'U0': {'name': 'Liquid volume', 'unit': '\u03bcL', 'scale': 1e9, 'bounds': (30e-9, 250e-9)},
    }
}

FREQ_RANGES = {
    'Capillary Siphon': (4, 18),   # LOW-PASS, matches thesis Table 4.12
    'Capillary Burst': (5, 35),    # HIGH-PASS, matches thesis Table 4.12
    'CP-DF Siphon': (10, 40),      # HIGH-PASS, matches thesis Table 4.12
}

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
M = 2

BASELINE_SIGMA = {
    'Capillary Siphon': 0.245,
    'Capillary Burst': 1.438,
    'CP-DF Siphon': 2.147,
}

# =============================================================================
# PHYSICS FUNCTIONS
# =============================================================================
def calc_siphon(R, Z, d, w, theta, U0=None):
    if U0 is None:
        U0 = CAP_U0_NOM
    theta_rad = np.radians(theta)
    cos_t = np.cos(theta_rad)
    if cos_t <= 0: return np.nan
    D_h = 2*d*w/(d+w)
    U_iso = 15e-3*d*w
    U_inlet = U0 - U_iso
    r0 = R - (U_inlet/A0 if U_inlet > 0 else 0)
    r_front = R - Z
    dr = Z  # geometric crest height (matches STATS file and Eq. 19)
    r_bar = 0.5*(R + r_front)  # use R not r0 (matches STATS file)
    if dr <= 0 or r_bar <= 0 or D_h <= 0: return np.nan
    omega_sq = (4*SIGMA_SURFACE*cos_t)/(D_h*RHO*r_bar*dr)
    if omega_sq <= 0: return np.nan
    return abs(np.sqrt(omega_sq)/(2*np.pi))

def calc_burst(r_in, r_con, w, d, D, theta, U0):
    cos_t = np.cos(np.radians(theta))
    if cos_t >= 0: return np.nan
    A = w*d
    h = U0/A
    r_rear = max(r_con - h, r_in)
    r_mean = 0.5*(r_con + r_rear)
    dr = r_con - r_rear
    if dr <= 0 or r_mean <= 0 or D <= 0: return np.nan
    omega_sq = (-4*SIGMA_SURFACE*cos_t)/(RHO*r_mean*dr*D)
    if omega_sq <= 0: return np.nan
    return abs(np.sqrt(omega_sq)/(2*np.pi))

def calc_cpdf(R, Z, V_C, U0):
    r = R - Z
    r0 = R - (U0 - U_ISO - A_siphon*Z)/A0
    r_bar = 0.5*(r + r0)
    dr = r - r0
    if dr <= 0 or r_bar <= 0 or V_C <= 0: return np.nan
    omega_sq = P0*A_siphon*Z/(RHO*r_bar*dr*V_C)
    if omega_sq <= 0: return np.nan
    return abs(np.sqrt(omega_sq)/(2*np.pi))

# =============================================================================
# MONTE CARLO (minimum 10,000 samples for validation)
# =============================================================================
MC_SAMPLES_OPTIM = 2000   # During optimization (accuracy vs speed)
MC_SAMPLES_VALID = 20000  # Final validation (high precision)

def mc_siphon(R, Z, d, w, theta, U0=None, n=10000):
    if U0 is None:
        U0 = CAP_U0_NOM
    sampler = qmc.LatinHypercube(d=6)
    z = norm.ppf(sampler.random(n=n))
    samples = []
    for i in range(n):
        f = calc_siphon(R*(1+0.02*z[i,0]), Z*(1+0.03*z[i,1]), d*(1+0.05*z[i,2]),
                       w*(1+0.05*z[i,3]), theta*(1+0.05*z[i,4]), U0*(1+0.05*z[i,5]))
        if not np.isnan(f) and f > 0:
            samples.append(f)
    return np.array(samples) if samples else np.array([])

def mc_burst(r_in, r_con, w, d, D, theta, U0, n=10000):
    sampler = qmc.LatinHypercube(d=7)
    z = norm.ppf(sampler.random(n=n))
    samples = []
    for i in range(n):
        f = calc_burst(r_in*(1+0.02*z[i,0]), r_con*(1+0.02*z[i,1]), w*(1+0.05*z[i,2]),
                      d*(1+0.05*z[i,3]), D*(1+0.08*z[i,4]), theta*(1+0.05*z[i,5]), U0*(1+0.05*z[i,6]))
        if not np.isnan(f) and f > 0:
            samples.append(f)
    return np.array(samples) if samples else np.array([])

def mc_cpdf(R, Z, V_C, U0, n=10000):
    sampler = qmc.LatinHypercube(d=4)
    z = norm.ppf(sampler.random(n=n))
    samples = []
    for i in range(n):
        f = calc_cpdf(R*(1+0.02*z[i,0]), Z*(1+0.03*z[i,1]), V_C*(1+0.08*z[i,2]), U0*(1+0.05*z[i,3]))
        if not np.isnan(f) and f > 0:
            samples.append(f)
    return np.array(samples) if samples else np.array([])

# =============================================================================
# OPTIMIZATION
# =============================================================================
def optimize_valve(valve_type, target_freq=None, fixed_params=None, global_mode=False, min_R=None, custom_bounds=None, freq_tolerance=None):
    """
    Optimize valve with optional target frequency and custom parameter bounds.
    custom_bounds: dict of {param: (lo, hi)} to override default bounds
    """
    if fixed_params is None:
        fixed_params = {}
    if custom_bounds is None:
        custom_bounds = {}

    param_info = PARAM_INFO[valve_type]
    all_params = list(param_info.keys())
    free_params = [p for p in all_params if p not in fixed_params]
    bounds = []
    for p in free_params:
        if p in custom_bounds:
            bounds.append(custom_bounds[p])
        else:
            bounds.append(param_info[p]['bounds'])

    # Apply min_R constraint
    if min_R is not None:
        r_key = 'R' if 'R' in all_params else 'R_inlet'
        if r_key in free_params:
            idx = free_params.index(r_key)
            lo, hi = bounds[idx]
            bounds[idx] = (max(lo, min_R), hi)
        elif r_key in fixed_params:
            # R is fixed but below min_R — override it
            if fixed_params[r_key] < min_R:
                fixed_params[r_key] = min_R

    # Determine if we're doing global optimization (no target frequency)
    is_global = global_mode or target_freq is None

    if not is_global:
        if freq_tolerance is not None:
            freq_tol = freq_tolerance
        else:
            freq_tol = max(0.5, target_freq * 0.1)

    if valve_type == 'Capillary Siphon':
        def objective(x):
            params = dict(fixed_params)
            for i, p in enumerate(free_params):
                params[p] = x[i]
            R, Z, d, w, theta, U0 = [params[k] for k in all_params]
            if R - Z < 8e-3: return 1e10
            f = calc_siphon(R, Z, d, w, theta, U0)
            if np.isnan(f) or f <= 0: return 1e10
            if not is_global and abs(f - target_freq) > freq_tol: return 1e10
            samples = mc_siphon(R, Z, d, w, theta, U0, n=MC_SAMPLES_OPTIM)
            return np.std(samples) if len(samples) > 50 else 1e10

        if not bounds:
            params = {k: fixed_params[k] for k in all_params}
            R, Z, d, w, theta, U0 = [params[k] for k in all_params]
            samples = mc_siphon(R, Z, d, w, theta, U0, n=MC_SAMPLES_VALID)
            if len(samples) < 100: return None
            return {'f': np.mean(samples), 'sigma': np.std(samples), 'params': params, 'samples': samples}

        result = differential_evolution(objective, bounds, maxiter=80, popsize=15, seed=42, polish=True)
        if result.fun >= 1e9: return None

        params = dict(fixed_params)
        for i, p in enumerate(free_params):
            params[p] = result.x[i]
        R, Z, d, w, theta, U0 = [params[k] for k in all_params]
        samples = mc_siphon(R, Z, d, w, theta, U0, n=MC_SAMPLES_VALID)

    elif valve_type == 'Capillary Burst':
        def objective(x):
            params = dict(fixed_params)
            for i, p in enumerate(free_params):
                params[p] = x[i]
            r_in, r_con, w, d, D, theta, U0 = [params[k] for k in all_params]
            if r_con <= r_in + 3e-3: return 1e10
            f = calc_burst(r_in, r_con, w, d, D, theta, U0)
            if np.isnan(f) or f <= 0: return 1e10
            if not is_global and abs(f - target_freq) > freq_tol: return 1e10
            samples = mc_burst(r_in, r_con, w, d, D, theta, U0, n=MC_SAMPLES_OPTIM)
            return np.std(samples) if len(samples) > 50 else 1e10

        if not bounds:
            params = {k: fixed_params[k] for k in all_params}
            vals = [params[k] for k in all_params]
            samples = mc_burst(*vals, n=MC_SAMPLES_VALID)
            if len(samples) < 100: return None
            return {'f': np.mean(samples), 'sigma': np.std(samples), 'params': params, 'samples': samples}

        result = differential_evolution(objective, bounds, maxiter=80, popsize=15, seed=42, polish=True)
        if result.fun >= 1e9: return None

        params = dict(fixed_params)
        for i, p in enumerate(free_params):
            params[p] = result.x[i]
        vals = [params[k] for k in all_params]
        samples = mc_burst(*vals, n=MC_SAMPLES_VALID)

    else:  # CP-DF
        def objective(x):
            params = dict(fixed_params)
            for i, p in enumerate(free_params):
                params[p] = x[i]
            R, Z, V_C, U0 = [params[k] for k in all_params]
            if R - Z < 8e-3: return 1e10
            f = calc_cpdf(R, Z, V_C, U0)
            if np.isnan(f) or f <= 0: return 1e10
            if not is_global and abs(f - target_freq) > freq_tol: return 1e10
            samples = mc_cpdf(R, Z, V_C, U0, n=MC_SAMPLES_OPTIM)
            return np.std(samples) if len(samples) > 50 else 1e10

        if not bounds:
            params = {k: fixed_params[k] for k in all_params}
            R, Z, V_C, U0 = [params[k] for k in all_params]
            samples = mc_cpdf(R, Z, V_C, U0, n=MC_SAMPLES_VALID)
            if len(samples) < 100: return None
            return {'f': np.mean(samples), 'sigma': np.std(samples), 'params': params, 'samples': samples}

        result = differential_evolution(objective, bounds, maxiter=80, popsize=15, seed=42, polish=True)
        if result.fun >= 1e9: return None

        params = dict(fixed_params)
        for i, p in enumerate(free_params):
            params[p] = result.x[i]
        R, Z, V_C, U0 = [params[k] for k in all_params]
        samples = mc_cpdf(R, Z, V_C, U0, n=MC_SAMPLES_VALID)

    if len(samples) < 100: return None
    return {'f': abs(np.mean(samples)), 'sigma': np.std(samples), 'params': params, 'samples': samples}

# =============================================================================
# SPINNING DISC
# =============================================================================
class SpinningDisc(tk.Canvas):
    def __init__(self, parent, size=60):
        super().__init__(parent, width=size, height=size, bg='#f0f0f0', highlightthickness=0)
        self.size, self.center = size, size//2
        self.angle, self.spinning, self.speed = 0, False, 4
        self.draw()

    def draw(self):
        self.delete('all')
        c, r = self.center, self.size//2 - 2
        self.create_oval(c-r, c-r, c+r, c+r, fill='#e3f2fd', outline='#1976D2', width=2)
        sr = r*0.1
        self.create_oval(c-sr, c-sr, c+sr, c+sr, fill='#424242')
        colors = ['#2196F3', '#4CAF50', '#FF9800', '#4CAF50', '#FF9800']
        for i in range(5):
            theta = math.radians(self.angle + i*72)
            x1, y1 = c + r*0.18*math.cos(theta), c + r*0.18*math.sin(theta)
            x2, y2 = c + r*0.6*math.cos(theta), c + r*0.6*math.sin(theta)
            self.create_line(x1, y1, x2, y2, fill='#1976D2', width=2)
            cx, cy = c + r*0.75*math.cos(theta), c + r*0.75*math.sin(theta)
            cs = r*0.12
            self.create_oval(cx-cs, cy-cs, cx+cs, cy+cs, fill=colors[i], outline='#333')

    def start(self): self.spinning = True; self._animate()
    def stop(self): self.spinning = False
    def _animate(self):
        if self.spinning:
            self.angle = (self.angle + self.speed) % 360
            self.draw()
            self.after(25, self._animate)

# =============================================================================
# SINGLE VALVE OPTIMIZER TAB
# =============================================================================
class ValveOptimizerTab(ttk.Frame):
    def __init__(self, parent, disc, multiplex_tab=None):
        super().__init__(parent)
        self.disc = disc
        self.multiplex_tab = multiplex_tab
        self.param_checks = {}
        self.param_entries = {}
        self.create_widgets()

    def create_widgets(self):
        # Valve selection
        top = ttk.Frame(self)
        top.pack(fill=tk.X, pady=5)

        ttk.Label(top, text="Valve Type:").pack(side=tk.LEFT, padx=5)
        self.valve_var = tk.StringVar(value='Capillary Siphon')
        valve_combo = ttk.Combobox(top, textvariable=self.valve_var,
                                   values=list(PARAM_INFO.keys()), state='readonly', width=20)
        valve_combo.pack(side=tk.LEFT, padx=5)
        valve_combo.bind('<<ComboboxSelected>>', lambda e: self.update_params())

        ttk.Label(top, text="Freq (Hz):").pack(side=tk.LEFT, padx=(15,3))
        self.freq_var = tk.StringVar(value='10.0')
        self.freq_entry = ttk.Entry(top, textvariable=self.freq_var, width=6)
        self.freq_entry.pack(side=tk.LEFT)

        # Tolerance mode
        ttk.Label(top, text="\u00b1").pack(side=tk.LEFT, padx=2)
        self.tol_var = tk.StringVar(value='10%')
        tol_combo = ttk.Combobox(top, textvariable=self.tol_var, width=7, state='readonly',
                                  values=['Exact', '2%', '5%', '10%', '20%', 'Range'])
        tol_combo.pack(side=tk.LEFT)
        tol_combo.bind('<<ComboboxSelected>>', self._on_tol_change)

        # Range entries (only visible when "Range" selected)
        self.range_frame = ttk.Frame(top)
        ttk.Label(self.range_frame, text="Min:").pack(side=tk.LEFT, padx=2)
        self.freq_min_var = tk.StringVar(value='')
        self.freq_min_entry = ttk.Entry(self.range_frame, textvariable=self.freq_min_var, width=5)
        self.freq_min_entry.pack(side=tk.LEFT)
        ttk.Label(self.range_frame, text="Max:").pack(side=tk.LEFT, padx=2)
        self.freq_max_var = tk.StringVar(value='')
        self.freq_max_entry = ttk.Entry(self.range_frame, textvariable=self.freq_max_var, width=5)
        self.freq_max_entry.pack(side=tk.LEFT)

        # Global optimization checkbox
        self.global_var = tk.BooleanVar(value=False)
        self.global_check = ttk.Checkbutton(top, text="Global",
                                            variable=self.global_var, command=self.toggle_global)
        self.global_check.pack(side=tk.LEFT, padx=(10,5))

        # Frequency range hint
        self.range_label = ttk.Label(top, text="", foreground='gray')
        self.range_label.pack(side=tk.LEFT, padx=5)

        # Compact top bar: Parameters (left) + Buttons (center) + Results (right)
        top_bar = ttk.Frame(self)
        top_bar.pack(fill=tk.X, pady=(2, 1), padx=3)

        # Parameters (compact)
        self.params_frame = ttk.LabelFrame(top_bar, text="Parameters", padding="2")
        self.params_frame.pack(side=tk.LEFT, fill=tk.Y)
        self.update_params()

        # Buttons
        btn_frame = ttk.Frame(top_bar)
        btn_frame.pack(side=tk.LEFT, padx=8)
        ttk.Button(btn_frame, text="Optimize", command=self.optimize).pack(pady=1)
        ttk.Button(btn_frame, text="Clear Fixed", command=self.clear_fixed).pack(pady=1)
        self.status = ttk.Label(btn_frame, text="Ready", font=('Segoe UI', 9, 'bold'), foreground='#1565C0')
        self.status.pack(pady=2)

        # Results card (compact, scrollable columns)
        self.results_card = tk.Frame(top_bar, bg='#f0f4f8', relief='groove', bd=1)
        self.results_card.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(4, 0))

        card_hdr = tk.Frame(self.results_card, bg='#1565C0', height=20)
        card_hdr.pack(fill=tk.X)
        card_hdr.pack_propagate(False)
        self.results_title = tk.Label(card_hdr, text="  Results",
                                      bg='#1565C0', fg='white',
                                      font=('Segoe UI', 8, 'bold'), anchor='w')
        self.results_title.pack(fill=tk.X, padx=3, pady=1)

        card_body = tk.Frame(self.results_card, bg='#f0f4f8')
        card_body.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

        self.col_perf = tk.Frame(card_body, bg='#f0f4f8')
        self.col_perf.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 2))
        tk.Frame(card_body, bg='#ccc', width=1).pack(side=tk.LEFT, fill=tk.Y)
        self.col_params = tk.Frame(card_body, bg='#f0f4f8')
        self.col_params.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
        tk.Frame(card_body, bg='#ccc', width=1).pack(side=tk.LEFT, fill=tk.Y)
        self.col_physics = tk.Frame(card_body, bg='#f0f4f8')
        self.col_physics.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(2, 0))

        self.metrics_frame = self.col_perf
        self.params_row = self.col_params

        # Plots (fills ALL remaining space — maximized)
        plot_frame = ttk.Frame(self)
        plot_frame.pack(fill=tk.BOTH, expand=True, padx=3, pady=(0, 2))

        self.fig, (self.ax, self.ax_schem) = plt.subplots(
            1, 2, figsize=(10, 4), dpi=90)
        self.ax_press = None  # not used
        self.fig.patch.set_facecolor('#fafafa')
        self.ax.text(0.5, 0.5, 'Run optimization', ha='center', va='center',
                     transform=self.ax.transAxes, color='#bbb', fontsize=10)
        self.ax.set_xticks([]); self.ax.set_yticks([])
        self.ax_schem.axis('off')
        self.fig.tight_layout(pad=1.5)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Frequency slider for schematic
        slider_frame = tk.Frame(plot_frame, bg='#fafafa')
        slider_frame.pack(fill=tk.X, padx=5)
        tk.Label(slider_frame, text='Schematic Frequency:', bg='#fafafa',
                 font=('Segoe UI', 8)).pack(side=tk.LEFT)
        self.schem_slider = tk.Scale(slider_frame, from_=0, to=50, resolution=0.1,
                                     orient='horizontal', length=300, showvalue=True,
                                     command=self._on_schem_freq, bg='#fafafa',
                                     highlightthickness=0, font=('Consolas', 8))
        self.schem_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.schem_slider.config(state='disabled')

        # Schematic state
        self.schem_valve = None
        self.schem_params = None
        self.schem_f_crit = None
        self._loading = False

    def update_params(self):
        """Update parameter list for selected valve."""
        for w in self.params_frame.winfo_children():
            w.destroy()
        self.param_checks = {}
        self.param_entries = {}

        valve = self.valve_var.get()
        param_info = PARAM_INFO[valve]
        freq_range = FREQ_RANGES[valve]
        self.range_label.config(text=f"Range: {freq_range[0]}-{freq_range[1]} Hz")

        # Use grid for perfect column alignment
        grid = ttk.Frame(self.params_frame)
        grid.pack(fill=tk.X)

        # Header row
        ttk.Label(grid, text="\u2714", width=3, font=('Segoe UI', 7, 'bold')).grid(row=0, column=0)
        ttk.Label(grid, text="Param", width=7, font=('Segoe UI', 7, 'bold')).grid(row=0, column=1, sticky='w')
        ttk.Label(grid, text="Description", width=14, font=('Segoe UI', 7, 'bold')).grid(row=0, column=2, sticky='w')
        ttk.Label(grid, text="Min", width=8, font=('Segoe UI', 7, 'bold')).grid(row=0, column=3)
        ttk.Label(grid, text="Max", width=8, font=('Segoe UI', 7, 'bold')).grid(row=0, column=4)
        ttk.Label(grid, text="Default Range", width=16, font=('Segoe UI', 7, 'bold')).grid(row=0, column=5, sticky='w')

        for i, (param, info) in enumerate(param_info.items()):
            r = i + 1

            check_var = tk.BooleanVar(value=False)
            self.param_checks[param] = check_var
            check = ttk.Checkbutton(grid, variable=check_var, command=lambda p=param: self.toggle_param(p))
            check.grid(row=r, column=0)

            ttk.Label(grid, text=param, width=7).grid(row=r, column=1, sticky='w')
            ttk.Label(grid, text=info['name'], width=14, foreground='gray').grid(row=r, column=2, sticky='w')

            min_entry = ttk.Entry(grid, width=8, state='disabled')
            min_entry.grid(row=r, column=3, padx=2)

            max_entry = ttk.Entry(grid, width=8, state='disabled')
            max_entry.grid(row=r, column=4, padx=2)

            self.param_entries[param] = {'min': min_entry, 'max': max_entry}

            bounds = info['bounds']
            scale = info['scale']
            ttk.Label(grid, text=f"[{bounds[0]*scale:.1f} - {bounds[1]*scale:.1f}] {info['unit']}",
                     foreground='gray', font=('Segoe UI', 7)).grid(row=r, column=5, sticky='w', padx=3)

    def _on_tol_change(self, event=None):
        """Show/hide range entries based on tolerance mode."""
        if self.tol_var.get() == 'Range':
            self.range_frame.pack(side=tk.LEFT, padx=5)
            self.freq_entry.config(state='disabled')
        else:
            self.range_frame.pack_forget()
            self.freq_entry.config(state='normal')

    def toggle_param(self, param):
        entries = self.param_entries[param]
        if self.param_checks[param].get():
            entries['min'].config(state='normal')
            entries['max'].config(state='normal')
        else:
            entries['min'].delete(0, tk.END)
            entries['max'].delete(0, tk.END)
            entries['min'].config(state='disabled')
            entries['max'].config(state='disabled')

    def toggle_global(self):
        if self.global_var.get():
            self.freq_entry.config(state='disabled')
            self.range_label.config(text="Finding minimum sigma...")
        else:
            self.freq_entry.config(state='normal')
            self.update_params()

    def clear_fixed(self):
        for param in self.param_checks:
            self.param_checks[param].set(False)
            entries = self.param_entries[param]
            entries['min'].config(state='normal')
            entries['min'].delete(0, tk.END)
            entries['min'].config(state='disabled')
            entries['max'].config(state='normal')
            entries['max'].delete(0, tk.END)
            entries['max'].config(state='disabled')

    def optimize(self):
        valve = self.valve_var.get()
        is_global = self.global_var.get()

        target = None
        if not is_global:
            try:
                target = float(self.freq_var.get())
                if target <= 0:
                    raise ValueError()
            except:
                messagebox.showerror("Error", "Invalid target frequency")
                return

        # Get constrained params — min/max bounds or fixed value
        fixed = {}
        custom_bounds = {}
        param_info = PARAM_INFO[valve]
        for param, check in self.param_checks.items():
            if check.get():
                entries = self.param_entries[param]
                scale = param_info[param]['scale']
                min_str = entries['min'].get().strip()
                max_str = entries['max'].get().strip()
                default_lo, default_hi = param_info[param]['bounds']

                try:
                    lo = float(min_str) / scale if min_str else default_lo
                    hi = float(max_str) / scale if max_str else default_hi

                    if min_str and max_str and abs(lo - hi) < 1e-15:
                        # Both same value = fixed parameter
                        fixed[param] = lo
                    elif min_str and not max_str:
                        # Only min set = "at least this"
                        custom_bounds[param] = (max(lo, default_lo), default_hi)
                    elif max_str and not min_str:
                        # Only max set = "at most this"
                        custom_bounds[param] = (default_lo, min(hi, default_hi))
                    else:
                        # Both set = custom range
                        custom_bounds[param] = (max(lo, default_lo), min(hi, default_hi))
                except ValueError:
                    messagebox.showerror("Error", f"Invalid value for {param}")
                    return

        # Compute frequency tolerance from dropdown
        tol_mode = self.tol_var.get()
        freq_tol = None
        if tol_mode == 'Exact':
            freq_tol = 0.2  # very tight
        elif tol_mode == '2%':
            freq_tol = max(0.2, target * 0.02) if target else 0.5
        elif tol_mode == '5%':
            freq_tol = max(0.3, target * 0.05) if target else 0.5
        elif tol_mode == '10%':
            freq_tol = max(0.5, target * 0.10) if target else 1.0
        elif tol_mode == '20%':
            freq_tol = max(0.5, target * 0.20) if target else 2.0
        elif tol_mode == 'Range':
            # Use min/max as the target is the midpoint
            try:
                f_min = float(self.freq_min_var.get())
                f_max = float(self.freq_max_var.get())
                target = (f_min + f_max) / 2
                freq_tol = (f_max - f_min) / 2
            except:
                messagebox.showerror("Error", "Invalid frequency range")
                return

        mode_text = "Global optimization..." if is_global else "Optimizing..."
        self.status.config(text=mode_text)
        self.disc.start()
        self._start_loading_anim()

        def run():
            result = optimize_valve(valve, target_freq=target, fixed_params=fixed,
                                    global_mode=is_global, custom_bounds=custom_bounds,
                                    freq_tolerance=freq_tol)
            self.after(0, lambda: self.show_result(valve, result, fixed, is_global))

        threading.Thread(target=run, daemon=True).start()

    def _metric_row(self, parent, label, value, color='#1565C0'):
        """Create a metric row: label on left, value on right."""
        row = tk.Frame(parent, bg='#f0f4f8')
        row.pack(fill=tk.X, pady=1)
        tk.Label(row, text=label, font=('Segoe UI', 8), fg='#777',
                 bg='#f0f4f8', anchor='w').pack(side=tk.LEFT)
        tk.Label(row, text=value, font=('Segoe UI', 9, 'bold'), fg=color,
                 bg='#f0f4f8', anchor='e').pack(side=tk.RIGHT)

    def _start_loading_anim(self):
        """Show spinning disc animation in the plot area while optimizing."""
        self._loading = True
        self._load_angle = 0
        self._load_tick = 0
        self._animate_loading()

    def _animate_loading(self):
        if not self._loading:
            return
        self._load_tick += 1
        # Speed ramps up: 2°/frame → 15°/frame over ~10 seconds
        speed = min(15, 2 + self._load_tick * 0.04)
        self._load_angle = (self._load_angle + speed) % 360

        # Single spinning disc centered across the full figure
        self.ax.clear()
        self.ax_schem.clear()
        self.ax.set_visible(False)
        self.ax_schem.set_visible(False)

        # Use the full figure as one canvas
        if not hasattr(self, '_load_ax'):
            self._load_ax = self.fig.add_axes([0.1, 0.1, 0.8, 0.85])
        ax = self._load_ax
        ax.clear()
        ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.3, 1.1)
        ax.set_aspect('equal'); ax.axis('off')

        # Main disc
        ax.add_patch(plt.Circle((0, 0), 0.8, facecolor='#e3f2fd',
                     edgecolor='#1976D2', lw=3))
        ax.add_patch(plt.Circle((0, 0), 0.1, facecolor='#424242'))

        # Spokes + valve dots
        colors = ['#2196F3', '#4CAF50', '#FF9800', '#4CAF50', '#FF9800']
        for i in range(5):
            theta = math.radians(self._load_angle + i * 72)
            x1 = 0.15 * math.cos(theta); y1 = 0.15 * math.sin(theta)
            x2 = 0.50 * math.cos(theta); y2 = 0.50 * math.sin(theta)
            ax.plot([x1, x2], [y1, y2], color='#1976D2', lw=2.5)
            cx = 0.65 * math.cos(theta); cy = 0.65 * math.sin(theta)
            ax.add_patch(plt.Circle((cx, cy), 0.08, facecolor=colors[i],
                         edgecolor='#333', lw=1))

        # Status text
        n_dots = (self._load_tick // 8) % 4
        ax.text(0, -1.1, 'Optimizing' + '.' * n_dots, ha='center', va='center',
                fontsize=13, color='#1976D2', fontweight='bold')

        # Speed indicator
        rpm = int(speed * 25)
        ax.text(0, -1.25, f'{rpm} RPM', ha='center', va='center',
                fontsize=9, color='#999')

        self.canvas.draw_idle()
        self._load_after_id = self.after(40, self._animate_loading)

    def _stop_loading_anim(self):
        self._loading = False
        if hasattr(self, '_load_after_id'):
            self.after_cancel(self._load_after_id)
        # Remove overlay axis and restore subplots
        if hasattr(self, '_load_ax'):
            self._load_ax.remove()
            del self._load_ax
        self.ax.set_visible(True)
        self.ax_schem.set_visible(True)

    def show_result(self, valve, result, fixed, is_global=False):
        self._stop_loading_anim()
        self.disc.stop()

        # Clear previous results
        for col in [self.col_perf, self.col_params, self.col_physics]:
            for w in col.winfo_children():
                w.destroy()

        if result is None:
            self.status.config(text="Failed")
            vtype = "LOW" if valve == "Capillary Siphon" else "HIGH"
            self.results_title.config(text=f"  Optimization Failed — {valve}")
            tk.Label(self.metrics_frame, text="Try a different target frequency or fewer fixed parameters",
                     font=('Segoe UI', 8), fg='#c62828', bg='#f0f4f8').pack(side=tk.LEFT)
        else:
            self.status.config(text="\u2714 Done", foreground='#27ae60')
            param_info = PARAM_INFO[valve]
            f, sigma = result['f'], result['sigma']
            guard = 2 * M * sigma

            vtype = "LOW-PASS" if valve == "Capillary Siphon" else "HIGH-PASS"
            title = f"  {valve}  ({vtype})"
            if is_global:
                title += "  \u2014 GLOBAL"
            self.results_title.config(text=title)

            # === Column 1: Performance ===
            col1 = self.col_perf
            tk.Label(col1, text='Performance', font=('Segoe UI', 8, 'bold'),
                     bg='#f0f4f8', fg='#1565C0').pack(anchor='w')
            self._metric_row(col1, 'f*', f'{f:.2f} Hz')
            self._metric_row(col1, '\u03c3', f'{sigma:.3f} Hz', '#2E7D32')
            self._metric_row(col1, 'Guard (M=2)', f'{guard:.2f} Hz', '#E65100')
            self._metric_row(col1, 'Range', f'{f-guard/2:.1f}\u2013{f+guard/2:.1f} Hz', '#4527A0')
            cv = (sigma / f * 100) if f > 0 else 0
            self._metric_row(col1, 'CV', f'{cv:.2f} %', '#4527A0')

            # Bandwidth metric (Eq. 30): fraction of available freq range used by one valve
            f_lo, f_hi = FREQ_RANGES[valve]
            freq_span = f_hi - f_lo
            bw = (guard / freq_span) if freq_span > 0 else 0
            self._metric_row(col1, '\u0394\u03a9\u0305 (Eq.30)', f'{bw:.4f}', '#4527A0')

            # === Column 2: Optimized Parameters ===
            col2 = self.col_params
            tk.Label(col2, text='Parameters', font=('Segoe UI', 8, 'bold'),
                     bg='#f0f4f8', fg='#1565C0').pack(anchor='w')
            for p_name, info in param_info.items():
                val = result['params'][p_name] * info['scale']
                is_fixed = p_name in fixed
                color = '#E65100' if is_fixed else '#333'
                mark = ' \u25c6' if is_fixed else ''
                self._metric_row(col2, info['name'], f'{val:.2f} {info["unit"]}{mark}', color)

            # === Column 3: Derived Physics ===
            col3 = self.col_physics
            tk.Label(col3, text='Physics', font=('Segoe UI', 8, 'bold'),
                     bg='#f0f4f8', fg='#1565C0').pack(anchor='w')
            p = result['params']
            omega = 2 * np.pi * f

            if valve == 'Capillary Siphon':
                D_h = 2*p['d']*p['w']/(p['d']+p['w'])
                U_iso_s = 15e-3*p['d']*p['w']
                U0_s = p.get('U0', CAP_U0_NOM)
                r_front_s = p['R'] - p['Z']
                dr = p['Z']  # geometric crest height (Eq. 19)
                r_bar = 0.5*(p['R'] + r_front_s)
                theta_rad = np.radians(p['theta'])
                p_cap = 4 * SIGMA_SURFACE * np.cos(theta_rad) / D_h
                p_cf = RHO * omega**2 * r_bar * dr
                self._metric_row(col3, 'D\u2095', f'{D_h*1e6:.1f} \u03bcm', '#555')
                self._metric_row(col3, 'r\u0305', f'{r_bar*1000:.1f} mm', '#555')
                self._metric_row(col3, '\u0394r', f'{dr*1000:.1f} mm', '#555')
                self._metric_row(col3, '\u0394p\u03b8 capillary', f'{p_cap:.1f} Pa', '#27ae60')
                self._metric_row(col3, '\u0394p\u03c9 centrif.', f'{p_cf:.1f} Pa', '#e74c3c')
                # Volume loss (Eq. 25)
                A_s = p['d'] * p['w']
                U_loss = (A0 + A_s) * p['Z'] + U_iso_s
                U_loss_bar = U_loss / U0_s if U0_s > 0 else 0
                self._metric_row(col3, 'U_loss (Eq.25)', f'{U_loss*1e9:.2f} \u03bcL', '#555')
                self._metric_row(col3, '\u016a_loss (Eq.31)', f'{U_loss_bar:.2f}', '#555')
                # Valving time (Eq. 35): T_Q ≈ U₀·8πη·l / (ρ·r̄Δr·Ω²·A²)
                eta = 1e-3  # water viscosity Pa·s
                l_ch = p['Z'] + 15e-3 + p['Z']  # approx total channel length
                if omega > 0 and A_s > 0:
                    T_Q = U0_s * 8 * np.pi * eta * l_ch / (RHO * r_bar * dr * omega**2 * A_s**2)
                    self._metric_row(col3, 'T_Q (Eq.35)', f'{T_Q:.1f} s', '#555')

            elif valve == 'Capillary Burst':
                A = p['w']*p['d']
                h_liq = p['U0']/A
                r_rear = max(p['R_constriction']-h_liq, p['R_inlet'])
                r_mean = 0.5*(p['R_constriction'] + r_rear)
                dr = p['R_constriction'] - r_rear
                theta_rad = np.radians(p['theta'])
                p_cap = abs(4 * SIGMA_SURFACE * np.cos(theta_rad) / p['D'])
                p_cf = RHO * omega**2 * r_mean * dr
                self._metric_row(col3, 'r\u0305', f'{r_mean*1000:.1f} mm', '#555')
                self._metric_row(col3, '\u0394r', f'{dr*1000:.2f} mm', '#555')
                self._metric_row(col3, 'h liquid', f'{h_liq*1e6:.1f} \u03bcm', '#555')
                self._metric_row(col3, '\u0394p\u03b8 barrier', f'{p_cap:.1f} Pa', '#27ae60')
                self._metric_row(col3, '\u0394p\u03c9 centrif.', f'{p_cf:.1f} Pa', '#e74c3c')

            elif valve == 'CP-DF Siphon':
                r = p['R'] - p['Z']
                r0 = p['R'] - (p['U0'] - U_ISO - A_siphon*p['Z'])/A0
                r_bar = 0.5*(r + r0)
                dr = r - r0
                V_init = p['V_C'] + A_siphon*p['Z']
                dp_V = P0*(V_init/p['V_C'] - 1)
                p_cf = RHO * omega**2 * r_bar * dr
                self._metric_row(col3, 'r\u0305', f'{r_bar*1000:.1f} mm', '#555')
                self._metric_row(col3, '\u0394r', f'{dr*1000:.2f} mm', '#555')
                self._metric_row(col3, '\u0394p_V pneum.', f'{dp_V:.1f} Pa', '#27ae60')
                self._metric_row(col3, '\u0394p\u03c9 centrif.', f'{p_cf:.1f} Pa', '#e74c3c')
                # Volume loss (Eq. 25)
                U_loss = (A0 + A_siphon) * p['Z'] + U_ISO
                U_loss_bar = U_loss / p['U0'] if p['U0'] > 0 else 0
                self._metric_row(col3, 'U_loss (Eq.25)', f'{U_loss*1e9:.2f} \u03bcL', '#555')
                self._metric_row(col3, '\u016a_loss (Eq.31)', f'{U_loss_bar:.2f}', '#555')
                # Valving time (Eq. 35)
                eta = 1e-3
                l_ch = p['Z'] + 15e-3 + p['Z']
                if omega > 0 and A_siphon > 0:
                    T_Q = p['U0'] * 8 * np.pi * eta * l_ch / (RHO * r_bar * dr * omega**2 * A_siphon**2)
                    self._metric_row(col3, 'T_Q (Eq.35)', f'{T_Q:.1f} s', '#555')

            # Get target frequency for histogram annotation
            try:
                target_f = float(self.freq_var.get()) if not is_global else None
            except:
                target_f = None

            # Draw histogram + pixel schematic
            self.draw_histogram(result['samples'], result['f'], result['sigma'], target_f)
            self.draw_schematic(valve, result['params'])
            self.schem_slider.set(self.schem_f_crit)

            # Push sigma to multiplexing tab
            if self.multiplex_tab:
                self.multiplex_tab.update_sigma(valve, result['sigma'])

    def draw_histogram(self, samples, f_mean, sigma, target_freq=None):
        self.ax.clear()

        # Histogram
        self.ax.hist(samples, bins=50, density=True, alpha=0.8,
                     color='#42A5F5', edgecolor='white', linewidth=0.5)

        # Target frequency line (if set)
        if target_freq and target_freq > 0:
            self.ax.axvline(target_freq, color='#9C27B0', linewidth=2, linestyle=':',
                           label=f'Target = {target_freq:.1f} Hz')
            deviation = abs(f_mean - target_freq)
            self.ax.text(target_freq, self.ax.get_ylim()[1] * 0.95,
                        f'\u0394={deviation:.2f}Hz', ha='center', va='top',
                        fontsize=7, color='#9C27B0', fontweight='bold')

        # Mean line
        self.ax.axvline(f_mean, color='#D32F2F', linewidth=2.5, label=f'f* = {f_mean:.2f} Hz')

        # Sigma bands
        self.ax.axvline(f_mean - sigma, color='#FF9800', linestyle='--', linewidth=1.5)
        self.ax.axvline(f_mean + sigma, color='#FF9800', linestyle='--', linewidth=1.5,
                       label=f'\u03c3 = {sigma:.3f} Hz')

        # Guard band shading
        guard = 2 * M * sigma
        self.ax.axvspan(f_mean - guard/2, f_mean + guard/2, alpha=0.15, color='#4CAF50',
                       label=f'Guard = {guard:.2f} Hz')

        # Fix x-limits
        pad = max(guard * 2, sigma * 8, 1.0)
        if target_freq:
            pad = max(pad, abs(f_mean - target_freq) * 2)
        self.ax.set_xlim(f_mean - pad, f_mean + pad)

        self.ax.set_xlabel('Frequency (Hz)', fontsize=9)
        self.ax.set_ylabel('Density', fontsize=9)
        self.ax.set_title(f'Monte Carlo (n={MC_SAMPLES_VALID:,})', fontsize=10, fontweight='bold')
        self.ax.legend(fontsize=8, loc='upper right')
        self.ax.tick_params(labelsize=8)
        self.fig.tight_layout(pad=1.5)
        self.canvas.draw()

    def draw_band_stacking(self, valve, opt_sigma):
        """Draw band stacking comparison: baseline vs optimised."""
        ax = self.ax_bands
        ax.clear()

        f_lo, f_hi = FREQ_RANGES[valve]
        span = f_hi - f_lo
        base_sigma = BASELINE_SIGMA[valve]

        G_base = 2 * M * base_sigma
        G_opt = 2 * M * opt_sigma

        N_base = int(span / G_base) if G_base > 0 else 0
        N_opt = int(span / G_opt) if G_opt > 0 else 0

        # Colors
        color_base = '#e74c3c'
        color_opt = '#2ecc71'

        bar_h = 0.32

        # Baseline bands (top row y=1)
        for i in range(N_base):
            left = f_lo + i * G_base
            ax.barh(1, G_base, left=left, height=bar_h,
                    color=color_base, edgecolor='white', lw=0.5, alpha=0.85)

        # Optimised bands (bottom row y=0)
        for i in range(N_opt):
            left = f_lo + i * G_opt
            ax.barh(0, G_opt, left=left, height=bar_h,
                    color=color_opt, edgecolor='white', lw=0.5, alpha=0.85)

        # Range shading
        ax.axvspan(f_lo, f_hi, color='#f5f5f5', zorder=0)
        ax.axvline(f_lo, color='#ccc', lw=1, ls='--', zorder=0)
        ax.axvline(f_hi, color='#ccc', lw=1, ls='--', zorder=0)

        # Labels
        ax.set_yticks([0, 1])
        ax.set_yticklabels([
            f'Optimised  N={N_opt}',
            f'Baseline  N={N_base}',
        ], fontsize=9, fontweight='bold')

        # N count on right
        base_right = f_lo + N_base * G_base
        opt_right = f_lo + N_opt * G_opt
        ax.text(base_right + 0.3, 1, str(N_base), va='center', ha='left',
                fontsize=11, fontweight='bold', color=color_base)
        ax.text(opt_right + 0.3, 0, str(N_opt), va='center', ha='left',
                fontsize=11, fontweight='bold', color=color_opt)

        ax.set_xlim(f_lo - 1, f_hi + 2)
        ax.set_ylim(-0.4, 1.5)
        ax.set_xlabel('Frequency (Hz)', fontsize=9)

        gain = N_opt - N_base
        ax.set_title(f'Band Stacking — {valve}   |   '
                     f'\u03c3: {base_sigma:.3f} \u2192 {opt_sigma:.3f} Hz   |   '
                     f'G: {G_base:.2f} \u2192 {G_opt:.2f} Hz   |   '
                     f'+{gain} valves',
                     fontsize=9, loc='left', color='#333', pad=6)

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(labelsize=8)
        self.fig.tight_layout(pad=1.5)
        self.canvas.draw()

    def draw_pressure_graph(self, valve, params, f_crit):
        """Draw pressure balance graph and store data for dot tracking."""
        # Store pressure data for slider dot updates
        freqs = np.linspace(0.1, 50, 200)
        omega = 2 * np.pi * freqs

        if valve == 'Capillary Siphon':
            D_h = 2*params['d']*params['w']/(params['d']+params['w'])
            theta_rad = np.radians(params['theta'])
            r_bar = 0.5*(params['R'] + (params['R']-params['Z']))
            dr = params['Z']
            self._p_static = 4 * SIGMA_SURFACE * np.cos(theta_rad) / D_h
            self._p_static_label = r'$\Delta p_\theta$'
            self._p_r_bar = r_bar
            self._p_dr = dr

        elif valve == 'Capillary Burst':
            A = params['w']*params['d']
            h = params['U0']/A if A > 0 else 0
            r_rear = max(params['R_constriction']-h, params['R_inlet'])
            r_mean = 0.5*(params['R_constriction'] + r_rear)
            dr = params['R_constriction'] - r_rear
            theta_rad = np.radians(params['theta'])
            self._p_static = abs(4 * SIGMA_SURFACE * np.cos(theta_rad) / params['D'])
            self._p_static_label = r'$|\Delta p_\theta|$'
            self._p_r_bar = r_mean
            self._p_dr = dr

        elif valve == 'CP-DF Siphon':
            r = params['R'] - params['Z']
            r0 = params['R'] - (params['U0'] - U_ISO - A_siphon*params['Z'])/A0
            r_bar = 0.5*(r + r0)
            dr = r - r0
            V_init = params['V_C'] + A_siphon*params['Z']
            self._p_static = P0*(V_init/params['V_C'] - 1)
            self._p_static_label = r'$\Delta p_V$'
            self._p_r_bar = r_bar
            self._p_dr = dr

        self._p_cf_curve = RHO * omega**2 * self._p_r_bar * self._p_dr
        self._p_freqs = freqs
        self._update_pressure_plot(f_crit if f_crit and not np.isnan(f_crit) else 10)

    def _update_pressure_plot(self, freq):
        """Redraw pressure graph with dot at current frequency."""
        ax = self.ax_press
        ax.clear()

        # Curves
        ax.axhline(self._p_static, color='#27ae60', lw=2, label=self._p_static_label)
        ax.plot(self._p_freqs, self._p_cf_curve, color='#e74c3c', lw=2, label=r'$\Delta p_\omega$')

        # f* line
        f_crit = self.schem_f_crit if self.schem_f_crit and not np.isnan(self.schem_f_crit) else 10
        ax.axvline(f_crit, color='#8e44ad', ls='--', lw=1.5, alpha=0.7)

        # Tracking dots at current frequency
        omega_now = 2 * np.pi * freq
        p_cf_now = RHO * omega_now**2 * self._p_r_bar * self._p_dr
        ax.plot(freq, self._p_static, 'o', color='#27ae60', ms=8, zorder=10,
                markeredgecolor='white', markeredgewidth=1.5)
        ax.plot(freq, p_cf_now, 'o', color='#e74c3c', ms=8, zorder=10,
                markeredgecolor='white', markeredgewidth=1.5)

        # Current frequency line
        ax.axvline(freq, color='#333', ls='-', lw=0.8, alpha=0.4)

        ax.set_xlabel('Frequency (Hz)', fontsize=8)
        ax.set_ylabel('Pressure (Pa)', fontsize=8)
        ax.set_title('Pressure Balance', fontsize=9, fontweight='bold')
        ax.legend(fontsize=6, loc='upper left')
        ax.tick_params(labelsize=7)
        ax.set_xlim(0, 50)
        ymax = max(self._p_static * 2, self._p_cf_curve.max() * 0.8, p_cf_now * 1.2)
        ax.set_ylim(0, max(ymax, 100))

    def _on_schem_freq(self, val):
        """Slider callback — redraw schematic."""
        if self.schem_valve and self.schem_params:
            self.draw_schematic(self.schem_valve, self.schem_params, float(val))

    def draw_schematic(self, valve, params, freq=None):
        """Draw pixel-grid schematic. Each pixel = a physical unit."""
        self.schem_valve = valve
        self.schem_params = params

        # Calculate f_crit for this valve
        if valve == 'Capillary Siphon':
            self.schem_f_crit = calc_siphon(params['R'], params['Z'], params['d'],
                                              params['w'], params['theta'], params.get('U0'))
        elif valve == 'Capillary Burst':
            self.schem_f_crit = calc_burst(params['R_inlet'], params['R_constriction'],
                                              params['w'], params['d'], params['D'],
                                              params['theta'], params['U0'])
        elif valve == 'CP-DF Siphon':
            self.schem_f_crit = calc_cpdf(**{k: params[k] for k in ['R','Z','V_C','U0']})
        else:
            self.schem_f_crit = 10

        if freq is None:
            freq = self.schem_f_crit if self.schem_f_crit and not np.isnan(self.schem_f_crit) else 10

        # Enable slider and set range per valve type
        f_lo, f_hi = FREQ_RANGES.get(valve, (0, 50))
        self.schem_slider.config(state='normal', from_=0, to=max(f_hi * 1.5, 50))
        if freq == self.schem_f_crit:
            self.schem_slider.set(freq)

        grid, df_center = self._build_pixel_grid(valve, params, freq)

        ax = self.ax_schem
        ax.clear()

        # 2x upscale for sharper rendering
        grid_2x = np.repeat(np.repeat(grid, 2, axis=0), 2, axis=1)
        H_g, W_g = grid.shape[:2]  # use original dims for labels/arrows
        ax.imshow(grid_2x, origin='lower', interpolation='nearest', aspect='equal',
                  extent=[0, W_g, 0, H_g])
        # Padding proportional to grid size (15% each side)
        pad_x = max(15, int(W_g * 0.15))
        pad_y = max(10, int(H_g * 0.08))
        ax.set_xlim(-pad_x, W_g + pad_x)
        ax.set_ylim(-pad_y, H_g + pad_y)

        # Overlay DF as a proper circle (on top of pixel grid)
        if df_center is not None:
            df_x, df_y, df_r = df_center
            from matplotlib.patches import Circle as MplCircle
            is_open = freq > (self.schem_f_crit or 1) * 1.05
            if freq < (self.schem_f_crit or 1) * 0.7:
                df_col, df_edge = '#e74c3c', '#c0392b'
            elif not is_open:
                df_col, df_edge = '#f39c12', '#e67e22'  # dissolving
            else:
                df_col, df_edge = None, None  # dissolved
            if df_col:
                ax.add_patch(MplCircle((df_x, df_y), df_r,
                             facecolor=df_col, edgecolor=df_edge, lw=1.5, zorder=5))
                ax.text(df_x, df_y, 'DF', ha='center', va='center',
                        fontsize=7, fontweight='bold', color='white', zorder=6)

        # Block labels (clean vector text, no background box)
        if hasattr(self, '_schem_labels'):
            for label, lx, ly, lcolor in self._schem_labels:
                ax.text(lx, ly, label, ha='center', va='center',
                        fontsize=10, fontweight='bold', color=lcolor, zorder=7)
        if hasattr(self, '_schem_dims'):
            for label, (lx, ly) in self._schem_dims.items():
                ax.text(lx, ly, label, ha='center', va='center',
                        fontsize=8, fontweight='bold', color='#6c3483', zorder=7)
        # Crest dotted line
        if hasattr(self, '_schem_crest_line') and self._schem_crest_line:
            cl = self._schem_crest_line
            ax.plot([cl['c1'], cl['c2']], [cl['y'], cl['y']],
                    color='#8e44ad', linestyle=':', linewidth=1.5, zorder=7)

        # Z dimension arrow
        if hasattr(self, '_schem_z_arrow') and self._schem_z_arrow:
            za = self._schem_z_arrow
            ax.annotate('', xy=(za['x'], za['top']), xytext=(za['x'], za['bot']),
                        arrowprops=dict(arrowstyle='<->', color='#8e44ad',
                                       lw=1.5, mutation_scale=10),
                        zorder=7)
            ax.text(za['x'] - 15, (za['top'] + za['bot']) / 2, za['label'],
                    ha='right', va='center', fontsize=9, fontweight='bold',
                    color='#8e44ad', zorder=7)

        # Radial arrow with r=0, zigzag, r₀, r₁, crest markers
        if hasattr(self, '_schem_radial'):
            ra = self._schem_radial
            rx = ra['x']
            r_top = ra['top']
            r_bot = ra['bot']

            # r=0 label at top
            ax.text(rx, r_top + 5, r'$r=0$', ha='center', va='bottom',
                    fontsize=8, fontweight='bold', color='#333')

            # Zigzag break
            zz_top = r_top
            zz_bot = r_top - 25
            zw = 6
            ax.plot([rx, rx], [r_top + 4, zz_top], color='#333', lw=1.5)
            zs = (zz_top - zz_bot) / 6
            ax.plot([rx, rx-zw, rx+zw, rx-zw, rx+zw, rx-zw, rx],
                    [zz_top, zz_top-zs, zz_top-2*zs, zz_top-3*zs,
                     zz_top-4*zs, zz_top-5*zs, zz_bot],
                    color='#333', lw=1.5)

            # Main arrow
            ax.annotate('', xy=(rx, r_bot), xytext=(rx, zz_bot),
                        arrowprops=dict(arrowstyle='->', color='#333',
                                       lw=1.5, mutation_scale=12))
            ax.text(rx, r_bot - 8, r'$r$', ha='center', va='top',
                    fontsize=9, fontweight='bold', color='#333')

            # r₀ marker (inlet liquid level)
            notch = 8
            r0y = ra['r0_y']
            ax.plot([rx-notch, rx+notch], [r0y, r0y], color='#e67e22', lw=2, zorder=8)
            ax.text(rx - notch - 3, r0y, r'$r_0$', ha='right', va='center',
                    fontsize=8, fontweight='bold', color='#e67e22')

            # r₁ marker (siphon meniscus)
            r1y = ra['r1_y']
            ax.plot([rx-notch, rx+notch], [r1y, r1y], color='#9b59b6', lw=2, zorder=8)
            ax.text(rx - notch - 3, r1y, r'$r_1$', ha='right', va='center',
                    fontsize=8, fontweight='bold', color='#9b59b6')

            # R marker (top of U_iso = radial position R)
            Ry = ra['R_y']
            ax.plot([rx-notch, rx+notch], [Ry, Ry], color='#333', lw=2, zorder=8)
            ax.text(rx - notch - 3, Ry, r'$R$', ha='right', va='center',
                    fontsize=9, fontweight='bold', color='#333')

            # Crest marker
            cy = ra['crest_y']
            ax.plot([rx-notch, rx+notch], [cy, cy], color='#8e44ad', lw=2, zorder=8)
            ax.text(rx - notch - 3, cy, 'crest', ha='right', va='center',
                    fontsize=7, fontweight='bold', color='#8e44ad', fontstyle='italic')

        ax.axis('off')
        f_crit = self.schem_f_crit or 0
        # LOW-PASS (siphon): open below f_crit. HIGH-PASS (burst, CP-DF): open above f_crit.
        if valve == 'Capillary Siphon':
            state = 'OPEN' if freq < f_crit * 0.95 else 'CLOSED'
        else:
            state = 'OPEN' if freq > f_crit * 1.05 else 'CLOSED'
        sc = '#27ae60' if state == 'OPEN' else '#e74c3c'
        ax.set_title(f'{valve}  |  f={freq:.1f}  |  f*={f_crit:.1f}  |  {state}',
                     fontsize=8, fontweight='bold', color=sc, pad=4)
        self.fig.tight_layout(pad=1.5)
        self.canvas.draw()

    def _build_pixel_grid(self, valve, params, freq):
        """Build RGB array parametrically. Each pixel = a fixed physical unit.
        Column positions from Excel template (fixed). Heights scale with params."""

        # RGB colors (matching STATS files)
        C_BG   = np.array([1.0, 1.0, 1.0])
        C_WALL = np.array([0.173, 0.243, 0.314])   # #2c3e50
        C_LIQ  = np.array([0.204, 0.596, 0.859])   # #3498db
        C_GAS  = np.array([0.659, 0.902, 0.812])   # #a8e6cf (gas_light)
        C_GASD = np.array([0.118, 0.522, 0.286])   # #1e8449 (gas_dark)
        C_DF   = np.array([0.906, 0.298, 0.235])   # #e74c3c
        C_VENT = np.array([0.973, 0.976, 0.980])   # #f8f9fa (headspace)
        C_EMPTY= np.array([0.973, 0.976, 0.980])   # #f8f9fa

        f_crit = self.schem_f_crit or 1

        WT = 3  # wall thickness (pixels)

        def fill(g, r1, r2, c1, c2, c):
            if r2 > r1 and c2 > c1:
                g[max(0,r1):r2, max(0,c1):c2] = c

        def box(g, r1, r2, c1, c2, interior_c):
            fill(g, r1, r2, c1, c2, interior_c)
            fill(g, r1, r1+WT, c1, c2, C_WALL)
            fill(g, r2-WT, r2, c1, c2, C_WALL)
            fill(g, r1, r2, c1, c1+WT, C_WALL)
            fill(g, r1, r2, c2-WT, c2, C_WALL)

        if valve == 'CP-DF Siphon':
            Z_mm = params['Z'] * 1000
            V_C_uL = params['V_C'] * 1e9
            U0_uL = params['U0'] * 1e9

            # === High resolution: ~40 px/mm, ~1.2 px/uL ===
            PX_MM = 40.0
            PX_UL = 1.2

            # Scaled heights
            siphon_h = max(60, int(Z_mm * PX_MM))
            vc_h = max(40, int(V_C_uL * PX_UL))
            conn_h = 20
            crest_h = 50
            uiso_h = 30
            vent_h = 80

            # U_0 height scales with volume (1.2 px/uL), but at least tall enough
            # to line up with siphon+crest
            u0_h = max(siphon_h + crest_h, int(U0_uL * PX_UL))

            # === Column positions (scaled up proportionally, WT=2) ===
            u0_c1, u0_c2 = 4, 120       # U_0
            si_c1, si_c2 = 280, 350      # siphon
            cn_c1, cn_c2 = 298, 332      # connector
            vc_c1, vc_c2 = 240, 480      # V_C
            cr_c1, cr_c2 = 280, 520      # crest
            dl_c1, dl_c2 = 470, 520      # down leg
            ol_c1, ol_c2 = 430, 550      # outlet
            iso_c1, iso_c2 = 4, 350      # U_iso

            TOTAL_W = 555

            # === Row positions (bottom-up) ===
            y = 0
            iso_r1 = y;         iso_r2 = y + uiso_h;       y = iso_r2
            u0_r1 = y;          u0_r2 = y + u0_h
            si_r1 = y;          si_r2 = y + siphon_h
            crest_r1 = si_r2;   crest_r2 = si_r2 + crest_h
            vent_r1 = u0_r2;    vent_r2 = u0_r2 + vent_h
            conn_r1 = crest_r2; conn_r2 = crest_r2 + conn_h
            vc_r1 = conn_r2;    vc_r2 = conn_r2 + vc_h
            dl_r1 = iso_r2;     dl_r2 = crest_r1
            ol_h = 80
            ol_r1 = 0;          ol_r2 = ol_h
            df_h = 30
            df_r1 = ol_r1 + (ol_h - df_h) // 2
            df_r2 = df_r1 + df_h
            df_c1 = ol_c1 + 20; df_c2 = ol_c2 - 20

            TOTAL_H = max(vent_r2, vc_r2) + 5
            grid = np.ones((TOTAL_H, TOTAL_W, 3))

            # === Frequency state with VOLUME CONSERVATION ===
            # Physical volumes (SI)
            Z_m = params['Z']
            U0_m = params['U0']
            A_s_phys = d_siphon * w_siphon

            # Available liquid for siphon filling (after isoradial takes its share)
            V_available = U0_m - U_ISO
            # Maximum siphon fill fraction limited by available liquid
            max_mfrac = V_available / (A_s_phys * Z_m) if A_s_phys * Z_m > 0 else 0
            max_mfrac = max(0.0, min(1.0, max_mfrac))

            # Frequency-driven fill fraction
            if freq <= 0.1:
                mfrac = 0.05
            elif freq < f_crit:
                mfrac = min(0.95, (freq / f_crit) ** 1.5)
            else:
                mfrac = 1.0
            is_open = freq > f_crit * 1.05

            # Cap by available liquid — can't fill more than U₀ allows
            mfrac = min(mfrac, max_mfrac)

            # Volume conservation
            V_in_siphon = A_s_phys * Z_m * mfrac

            if is_open:
                # OPEN: liquid also fills crest path, down leg, and outlet
                # Approximate these volumes from the physical geometry
                V_crest_path = A_s_phys * 0.010   # ~10mm crest horizontal length
                V_down_leg = A_s_phys * Z_m * 0.6  # down leg ~60% of Z height
                V_outlet = A_s_phys * 0.005        # outlet volume
                V_total_out = V_in_siphon + V_crest_path + V_down_leg + V_outlet
                V_in_inlet = max(0, U0_m - U_ISO - V_total_out)
                gas_c = C_GASD  # fully compressed
            else:
                V_in_inlet = max(0, U0_m - U_ISO - V_in_siphon)
                gas_c = C_GAS * (1 - mfrac * 0.5) + C_GASD * (mfrac * 0.5)

            # Inlet fill fraction from remaining volume
            max_inlet_vol = U0_m - U_ISO  # max liquid the inlet can hold (when siphon empty)
            inlet_fill = (V_in_inlet / max_inlet_vol) if max_inlet_vol > 0 else 0
            inlet_fill = max(0.0, min(1.0, inlet_fill))

            meniscus_row = si_r1 + int((siphon_h - 2*WT) * mfrac) + WT
            meniscus_row = min(meniscus_row, si_r2 - WT)

            u0_liq_top = u0_r1 + int(u0_h * inlet_fill)

            # Hard constraint: r₁ never above r₀ (centrifugal equilibrium)
            meniscus_row = min(meniscus_row, u0_liq_top)

            # === Draw all blocks ===
            box(grid, iso_r1, iso_r2, iso_c1, iso_c2, C_LIQ)

            # U_0 (partial fill)
            box(grid, u0_r1, u0_r2, u0_c1, u0_c2, C_EMPTY)
            fill(grid, u0_r1+WT, u0_liq_top, u0_c1+WT, u0_c2-WT, C_LIQ)

            # P_0 vent
            box(grid, vent_r1, vent_r2, u0_c1, u0_c2, C_VENT)
            vgap = 25
            fill(grid, vent_r2-WT, vent_r2, u0_c1+40, u0_c1+40+vgap, C_VENT)

            # Siphon channel
            if is_open:
                # Fully liquid when open
                box(grid, si_r1, si_r2, si_c1, si_c2, C_LIQ)
            else:
                # Liquid below meniscus, gas above
                box(grid, si_r1, si_r2, si_c1, si_c2, gas_c)
                fill(grid, si_r1+WT, meniscus_row, si_c1+WT, si_c2-WT, C_LIQ)

            # Connector (always gas — never liquid)
            box(grid, conn_r1, conn_r2, cn_c1, cn_c2, gas_c)

            # V_C (always gas — never liquid)
            box(grid, vc_r1, vc_r2, vc_c1, vc_c2, gas_c)

            # Down leg (draw BEFORE crest)
            if dl_r2 > dl_r1 + 2*WT:
                if is_open:
                    # Fully liquid when open (flowing down)
                    box(grid, dl_r1, dl_r2, dl_c1, dl_c2, C_LIQ)
                else:
                    box(grid, dl_r1, dl_r2, dl_c1, dl_c2, gas_c)

            # Outlet
            if is_open:
                # Liquid flowing into V_out
                box(grid, ol_r1, ol_r2, ol_c1, ol_c2, C_LIQ)
            else:
                box(grid, ol_r1, ol_r2, ol_c1, ol_c2, gas_c)

            # Crest (drawn AFTER down leg — overwrites shared walls)
            crest_c = C_LIQ if is_open else gas_c
            box(grid, crest_r1, crest_r2, cr_c1, cr_c2, crest_c)

            # === Remove walls at connections ===
            # Strategy: clear the full shared wall (2*WT) at each junction

            # U_iso ↔ U_0 (horizontal)
            fill(grid, iso_r2-WT, u0_r1+WT, u0_c1+WT, u0_c2-WT, C_LIQ)
            # U_iso ↔ siphon (horizontal)
            siphon_liq_c = C_LIQ if (is_open or meniscus_row > si_r1+WT) else gas_c
            fill(grid, iso_r2-WT, si_r1+WT, si_c1+WT, si_c2-WT, siphon_liq_c)
            # Siphon top ↔ crest bottom (horizontal, in siphon column range)
            fill(grid, si_r2-WT, crest_r1+WT, si_c1+WT, si_c2-WT, crest_c)
            # Crest top ↔ connector bottom (horizontal)
            fill(grid, crest_r2-WT, conn_r1+WT, cn_c1+WT, cn_c2-WT, gas_c)
            # Connector top ↔ V_C bottom (horizontal)
            fill(grid, conn_r2-WT, vc_r1+WT, cn_c1+WT, cn_c2-WT, gas_c)
            # U_0 top ↔ vent bottom (horizontal)
            fill(grid, u0_r2-WT, vent_r1+WT, u0_c1+WT, u0_c2-WT, C_VENT)

            # Crest ↔ down leg (the tricky one)
            # The crest box was drawn last, its bottom wall sits at crest_r1.
            # The down leg top is at dl_r2 = crest_r1. They share this boundary.
            # Clear the crest bottom wall in the down leg column range:
            dl_interior_c = C_LIQ if is_open else gas_c
            fill(grid, crest_r1, crest_r1+WT, dl_c1+WT, dl_c2-WT, crest_c)
            # Also ensure the down leg interior is intact (crest box may have overwritten it)
            if dl_r2 > dl_r1 + 2*WT:
                fill(grid, dl_r1+WT, dl_r2-WT, dl_c1+WT, dl_c2-WT, dl_interior_c)

            # Down leg ↔ outlet (horizontal)
            oi1 = max(dl_c1+WT, ol_c1+WT)
            oi2 = min(dl_c2-WT, ol_c2-WT)
            if oi2 > oi1:
                ol_interior_c = C_LIQ if is_open else gas_c
                fill(grid, ol_r2-WT, ol_r2, oi1, oi2, ol_interior_c)
                fill(grid, dl_r1, dl_r1+WT, oi1, oi2, ol_interior_c)

            # DF circle overlay
            df_cx = (df_c1 + df_c2) / 2
            df_cy = (df_r1 + df_r2) / 2
            df_radius = min(df_c2 - df_c1, df_r2 - df_r1) / 2.2
            df_info = (df_cx, df_cy, df_radius)

            # Label positions: (text, x, y, color)
            R_mm = params['R'] * 1000
            self._schem_labels = [
                (r'$U_0$',    (u0_c1+u0_c2)/2, (u0_r1+u0_r2)/2, 'white'),
                (r'$U_{iso}$', (iso_c1+iso_c2)/2, (iso_r1+iso_r2)/2, 'white'),
                (r'$V_C$',    (vc_c1+vc_c2)/2, (vc_r1+vc_r2)/2, 'white'),
                ('Crest',     cr_c2 + 30, (crest_r1+crest_r2)/2, '#8e44ad'),
                (r'$p_0$',    (u0_c1+u0_c2)/2, (vent_r1+vent_r2)/2, '#333'),
                (f'R={R_mm:.1f}mm', iso_c2 + 40, iso_r2, '#333'),
            ]
            # V_C dimension label (inside the block, not above)
            self._schem_dims = {
                f'{V_C_uL:.0f} \u03bcL': ((vc_c1+vc_c2)/2, (vc_r1+vc_r2)/2 + 20),
            }
            # Crest dotted line
            self._schem_crest_line = {
                'y': crest_r1,
                'c1': si_c1 - 40,
                'c2': cr_c2 + 50,
            }
            # Z dimension arrow
            self._schem_z_arrow = {
                'x': si_c1 - 20,
                'bot': iso_r2,
                'top': crest_r1,
                'label': f'Z = {Z_mm:.1f} mm',
            }
            # Radial arrow with meniscus markers (like STATS files)
            r0_y = u0_r1 + int(u0_h * inlet_fill)  # inlet liquid level
            r1_y = min(meniscus_row, r0_y)           # siphon meniscus
            self._schem_radial = {
                'x': u0_c1 - 30,
                'bot': iso_r1 - 10,
                'top': vent_r2 + 30,
                'r0_y': r0_y,
                'r1_y': r1_y,
                'crest_y': crest_r1,
                'R_y': iso_r2,  # R position = top of U_iso
            }

            return grid, df_info

        # --- Fallback for other valve types (keep old procedural approach) ---
        W2 = 2
        def fill(g, x, y, w, h, c):
            g[y:y+h, x:x+w] = c
        def walled(g, x, y, w, h, ic):
            fill(g, x, y, w, h, C_WALL)
            fill(g, x+W2, y+W2, w-2*W2, h-2*W2, ic)
        def walled_split(g, x, y, w, h, frac, bc, tc):
            fill(g, x, y, w, h, C_WALL)
            ih = h - 2*W2
            lh = max(0, min(ih, int(ih * frac)))
            if lh > 0: fill(g, x+W2, y+W2, w-2*W2, lh, bc)
            if ih-lh > 0: fill(g, x+W2, y+W2+lh, w-2*W2, ih-lh, tc)

        if valve == 'Capillary Burst':
            # Template-based — same approach as CP-DF
            try:
                tpl = np.load(os.path.join(OUTPUT_DIR, 'burst_template.npy'))
            except FileNotFoundError:
                return np.ones((20, 30, 3)), None

            tpl = tpl[::-1].copy()  # flip for origin='lower'
            H, W = tpl.shape

            D_um = params['D'] * 1e6
            theta = params['theta']
            R_con_mm = params['R_constriction'] * 1000
            C_HYDRO = np.array([0.906, 0.298, 0.235])

            # Frequency state (HIGH-PASS: open above f_crit)
            is_open = freq > f_crit * 1.05
            if freq <= f_crit:
                burst_p = 0.0
            else:
                burst_p = min((freq - f_crit) / (f_crit * 0.5), 1.0)

            inlet_fill = 1.0 - 0.6 * burst_p  # fully filled when closed, drains to 0.4 when open
            outlet_fill = 0.6 * burst_p

            # Identify regions from template
            liq_mask = (tpl == 2)
            gas_mask = (tpl == 3)
            liq_coords = np.argwhere(liq_mask)
            gas_coords = np.argwhere(gas_mask)
            red_coords = np.argwhere(tpl == 4)

            # Build RGB — base coloring from template
            rgb = np.ones((H, W, 3))
            rgb[tpl == 1] = C_WALL
            rgb[tpl == 4] = C_HYDRO
            rgb[tpl == 5] = C_VENT

            # Green liquid color when bursting (like STATS 'metered' color)
            C_METERED = np.array([0.180, 0.800, 0.443])  # #2ecc71

            # === Inlet liquid: partial fill, changes color when bursting ===
            if len(liq_coords):
                l_r1, l_r2 = liq_coords[:,0].min(), liq_coords[:,0].max()
                l_h = l_r2 - l_r1 + 1
                l_fill_top = l_r1 + int(l_h * inlet_fill) - 1
                l_fill_top = min(l_fill_top, l_r2)
                liq_color = C_METERED if is_open else C_LIQ
                # Base: color ALL liquid cells from template
                rgb[tpl == 2] = liq_color
                # Then clear the ones above fill level
                if inlet_fill < 0.99:
                    for r in range(l_fill_top + 1, l_r2 + 1):
                        for c in range(W):
                            if tpl[r, c] == 2:
                                rgb[r, c] = C_EMPTY

            # === Constriction: gas/empty cells between red walls fill when open ===
            # Only recolor gas (3) and empty (0) cells — NOT liquid (2) cells
            if len(red_coords):
                red_r1, red_r2 = red_coords[:,0].min(), red_coords[:,0].max()
                for r in range(red_r1, red_r2 + 1):
                    red_in_row = np.where(tpl[r] == 4)[0]
                    if len(red_in_row) >= 2:
                        c_min, c_max = red_in_row.min(), red_in_row.max()
                        for c in range(c_min + 1, c_max):
                            if tpl[r, c] in (0, 3):  # only gas/empty, preserve liquid
                                rgb[r, c] = C_METERED if is_open else C_EMPTY

            # === Outlet (gas): fills from bottom when open ===
            if len(gas_coords):
                # Only gas cells NOT inside the constriction
                g_r1 = gas_coords[:,0].min()
                g_r2 = gas_coords[:,0].max()
                g_h = g_r2 - g_r1
                g_fill_top = g_r1 + int(g_h * outlet_fill)
                for r in range(g_r1, g_r2 + 1):
                    for c in range(W):
                        if tpl[r, c] == 3:
                            # Skip gas cells inside constriction (already handled)
                            if len(red_coords) and red_r1 <= r <= red_r2:
                                continue
                            rgb[r, c] = C_METERED if r <= g_fill_top else C_EMPTY

            # Labels + annotations
            lc = int(np.mean(liq_coords[:,1])) if len(liq_coords) else W//2
            lr = (l_r1 + l_r2) // 2 if len(liq_coords) else H//2
            gr = (g_r1 + g_r2) // 2 if len(gas_coords) else H//4
            rr = int(np.mean(red_coords[:,0])) if len(red_coords) else H//2

            # R_constriction position on radial arrow
            R_vis = rr  # constriction = R position

            # Labels — spread to right side, away from schematic
            right_x = W + 8
            self._schem_labels = [
                (r'$U_0$', right_x, lr, '#1565C0'),
                (r'$V_{out}$', right_x, gr, '#555'),
                (r'$p_0$', right_x, H - 8, '#333'),
                (f'D={D_um:.0f}\u03bcm', right_x, rr + 15, '#e74c3c'),
                (f'\u03b8={theta:.0f}\u00b0', right_x, rr - 15, '#e74c3c'),
            ]
            self._schem_dims = {
                f'R={R_con_mm:.1f}mm': (right_x, rr),
            }

            # Constriction dotted line (like crest line for CP-DF)
            self._schem_crest_line = {
                'y': rr,
                'c1': liq_coords[:,1].min() - 20 if len(liq_coords) else 0,
                'c2': W + 5,
            }

            # ΔR dimension arrow
            R_in_mm = params['R_inlet'] * 1000
            self._schem_z_arrow = {
                'x': liq_coords[:,1].min() - 5 if len(liq_coords) else 10,
                'bot': R_vis,
                'top': l_r2 if len(liq_coords) else H//2,
                'label': f'\u0394R={R_con_mm - R_in_mm:.1f}mm',
            }

            r0_vis = l_fill_top if len(liq_coords) else H//2
            self._schem_radial = {
                'x': liq_coords[:,1].min() - 20 if len(liq_coords) else 5,
                'bot': gas_coords[:,0].min() - 3 if len(gas_coords) else 0,
                'top': H - 2,
                'r0_y': r0_vis,
                'r1_y': R_vis,
                'crest_y': R_vis,
                'R_y': R_vis,
            }
            return rgb, None

        elif valve == 'Capillary Siphon':
            # Template-based — uses your Excel template directly
            try:
                tpl = np.load(os.path.join(OUTPUT_DIR, 'siphon_template.npy'))
            except FileNotFoundError:
                return np.ones((20, 30, 3)), None

            tpl = tpl[::-1].copy()
            H, W = tpl.shape
            Z_mm = params['Z'] * 1000
            theta = params['theta']
            C_HYDROPHILIC = np.array([0.529, 0.808, 0.922])

            # LOW-PASS: smooth meniscus position
            if freq <= 0.1: mfrac = 1.0
            elif freq < f_crit: mfrac = 1.0
            else: mfrac = max(0, (f_crit / freq) ** 2)
            is_open = (freq < f_crit * 0.95) and (mfrac >= 0.95)

            # Build RGB
            rgb = np.ones((H, W, 3))
            rgb[tpl == 1] = C_WALL
            rgb[tpl == 2] = C_LIQ
            rgb[tpl == 5] = C_VENT
            rgb[tpl == 6] = C_HYDROPHILIC

            # Regions
            liq_all = np.argwhere(tpl == 2)
            inlet_liq = liq_all[liq_all[:,1] < 60] if len(liq_all) else np.array([])
            siphon_liq = liq_all[liq_all[:,1] >= 60] if len(liq_all) else np.array([])
            vent_right = np.argwhere((tpl == 5) & (np.arange(W)[None,:] > 60))

            # === SMOOTH MENISCUS COUPLING (matches STATS file) ===
            # mfrac=0 → equalized (both same level)
            # mfrac=1 → primed (A1 at crest, A0 dropped)
            # Total liquid constant throughout
            in_top = H // 2
            si_top = H // 2

            if len(inlet_liq) and len(siphon_liq):
                in_r1, in_r2 = inlet_liq[:,0].min(), inlet_liq[:,0].max()
                si_r1, si_r2 = siphon_liq[:,0].min(), siphon_liq[:,0].max()
                in_h = in_r2 - in_r1 + 1
                si_h = si_r2 - si_r1 + 1

                # Equalized level (35% up both channels)
                equalized_in = in_r1 + int(in_h * 0.35)

                # A0: drops from equalized as mfrac increases
                inlet_drop = mfrac * 0.10 * in_h
                in_top = equalized_in - int(inlet_drop)
                in_top = max(in_r1, in_top)

                # A1: rises from A0 level to crest as mfrac increases
                si_top = in_top + int(mfrac * (si_r2 - in_top))
                si_top = max(si_top, in_top)  # never below A0
                si_top = min(si_top, si_r2)

                # Clear empty above inlet liquid
                rgb[tpl == 2] = C_LIQ
                for r in range(in_top + 1, in_r2 + 1):
                    for c in range(60):
                        if tpl[r, c] == 2:
                            rgb[r, c] = C_EMPTY

                # Clear empty above siphon meniscus
                for r in range(si_top + 1, si_r2 + 1):
                    for c in range(60, W):
                        if tpl[r, c] == 2:
                            rgb[r, c] = C_EMPTY

            # V_out fill when open
            vr_r1 = vent_right[:,0].min() if len(vent_right) else 0
            vr_r2 = vent_right[:,0].max() if len(vent_right) else H
            if len(vent_right) and is_open:
                vr_fill = vr_r1 + int((vr_r2 - vr_r1) * 0.3)
                for r in range(vr_r1, vr_r2 + 1):
                    for c in range(61, W):
                        if tpl[r, c] == 5:
                            rgb[r, c] = C_LIQ if r <= vr_fill else C_VENT

            # Labels — Z arrow close to A₁ channel
            si_cx = int(np.mean(siphon_liq[:,1])) if len(siphon_liq) else 80
            u0_cx = int(np.mean(inlet_liq[:,1])) if len(inlet_liq) else 30
            right_x = W + 10

            self._schem_labels = [
                (r'$U_0$', u0_cx, (in_r1+in_r2)//2 if len(inlet_liq) else H//2, 'white'),
                (r'$A_1$', si_cx, (si_r1+si_r2)//2 if len(siphon_liq) else H//2, 'white'),
                (r'$p_0$', u0_cx, H - 8, '#333'),
                (r'$V_{out}$', right_x, (vr_r1+vr_r2)//2, '#555'),
                ('Crest', right_x, si_r2 if len(siphon_liq) else H//2, '#8e44ad'),
                (f'R={params["R"]*1000:.1f}mm', right_x, si_r1 if len(siphon_liq) else 0, '#333'),
                (f'\u03b8={theta:.0f}\u00b0', -10, (in_r1+in_r2)//2 if len(inlet_liq) else H//2, '#2196F3'),
            ]
            self._schem_dims = {}
            crest_y = si_r2 if len(siphon_liq) else H//2
            iso_y = si_r1 if len(siphon_liq) else 0
            self._schem_crest_line = {
                'y': crest_y, 'c1': si_cx - 15, 'c2': W + 5,
            }
            self._schem_z_arrow = {
                'x': si_cx + 12,  # right next to A₁ channel
                'bot': iso_y, 'top': crest_y,
                'label': f'Z={Z_mm:.1f}mm',
            }
            self._schem_radial = {
                'x': (inlet_liq[:,1].min() - 10) if len(inlet_liq) else 2,
                'bot': 0, 'top': H - 3,
                'r0_y': in_top,
                'r1_y': si_top,
                'crest_y': crest_y,
                'R_y': iso_y,
            }
            return rgb, None

        return np.ones((20, 30, 3)), None

# =============================================================================
# ELISA PROTOCOL TAB
# =============================================================================
class ELISATab(ttk.Frame):
    def __init__(self, parent, disc, multiplex_tab=None):
        super().__init__(parent)
        self.disc = disc
        self.multiplex_tab = multiplex_tab
        self.step_widgets = []
        self.results = []

        # Function → best valve mapping
        # CP-DF used for wash/buffer too (more robust than capillary siphon)
        self.func_valve = {
            'Sample': 'Capillary Burst',
            'Lysis': 'Capillary Burst',
            'Wash': 'CP-DF Siphon',
            'Buffer': 'CP-DF Siphon',
            'Elution': 'CP-DF Siphon',
            'Conjugate': 'CP-DF Siphon',
            'Substrate': 'CP-DF Siphon',
            'Reagent': 'CP-DF Siphon',
            'Detection': 'CP-DF Siphon',
            'Antibody': 'CP-DF Siphon',
        }
        self.all_functions = list(self.func_valve.keys())

        # Auto-assign frequencies with guard band spacing:
        # HIGH-PASS (Burst, CP-DF): spin UP → frequencies increase
        # LOW-PASS (Siphon): spin DOWN → frequencies decrease
        # Guard bands must not overlap within each valve type
        def auto_freq(steps):
            # HIGH-PASS starts at 15 Hz, well above siphon range
            # LOW-PASS starts at 8 Hz, well below burst/CP-DF range
            # Clear separation between HIGH and LOW bands
            high_f = 15
            low_f = 8
            HIGH_STEP = 6   # between consecutive high-pass valves
            LOW_STEP = 2    # between consecutive low-pass valves
            result = []
            for name, valve, _ in steps:
                if valve == 'Capillary Siphon':
                    result.append((name, valve, low_f))
                    low_f = max(3, low_f - LOW_STEP)
                else:
                    result.append((name, valve, high_f))
                    high_f += HIGH_STEP
            return result

        self.protocols = {
            '5-Step ELISA (mixed)': auto_freq([
                ('Sample', 'Capillary Burst', 0),
                ('Wash 1', 'Capillary Siphon', 0),
                ('Conjugate', 'CP-DF Siphon', 0),
                ('Wash 2', 'Capillary Siphon', 0),
                ('Substrate', 'CP-DF Siphon', 0),
            ]),
            '5-Step ELISA (CP-DF)': auto_freq([
                ('Sample', 'Capillary Burst', 0),
                ('Wash 1', 'CP-DF Siphon', 0),
                ('Conjugate', 'CP-DF Siphon', 0),
                ('Wash 2', 'CP-DF Siphon', 0),
                ('Substrate', 'CP-DF Siphon', 0),
            ]),
            '7-Step Sandwich': auto_freq([
                ('Sample', 'Capillary Burst', 0),
                ('Wash 1', 'Capillary Siphon', 0),
                ('Detection Ab', 'CP-DF Siphon', 0),
                ('Wash 2', 'Capillary Siphon', 0),
                ('Conjugate', 'CP-DF Siphon', 0),
                ('Wash 3', 'Capillary Siphon', 0),
                ('Substrate', 'CP-DF Siphon', 0),
            ]),
            'DNA Extraction': auto_freq([
                ('Lysis', 'Capillary Burst', 0),
                ('Wash 1', 'CP-DF Siphon', 0),
                ('Wash 2', 'CP-DF Siphon', 0),
                ('Elution', 'CP-DF Siphon', 0),
            ]),
            '3-Step Colorimetric': auto_freq([
                ('Sample', 'Capillary Burst', 0),
                ('Reagent', 'CP-DF Siphon', 0),
                ('Wash', 'CP-DF Siphon', 0),
            ]),
        }

        self.create_widgets()

    def create_widgets(self):
        # Top: Protocol selector + Run button
        top = ttk.Frame(self)
        top.pack(fill=tk.X, pady=5, padx=5)

        ttk.Label(top, text="Protocol:").pack(side=tk.LEFT, padx=5)
        self.proto_var = tk.StringVar(value='5-Step ELISA (mixed)')
        proto_combo = ttk.Combobox(top, textvariable=self.proto_var,
                                   values=list(self.protocols.keys()), state='readonly', width=18)
        proto_combo.pack(side=tk.LEFT, padx=5)
        proto_combo.bind('<<ComboboxSelected>>', lambda e: self.load_protocol())

        ttk.Button(top, text="\u25b6 Run", command=self.optimize_all).pack(side=tk.LEFT, padx=10)
        ttk.Button(top, text="+ Step", command=self._add_step).pack(side=tk.LEFT, padx=3)
        ttk.Button(top, text="- Step", command=self._remove_step).pack(side=tk.LEFT, padx=3)
        ttk.Button(top, text="Save", command=self.save_plot).pack(side=tk.LEFT, padx=3)
        self.status = ttk.Label(top, text="Select preset or build custom")
        self.status.pack(side=tk.LEFT, padx=10)

        # Steps table using grid for alignment
        self.steps_frame = ttk.LabelFrame(self, text="Steps (click row to view parameters)", padding="4")
        self.steps_frame.pack(fill=tk.X, pady=(2,0), padx=5)

        self.steps_grid = ttk.Frame(self.steps_frame)
        self.steps_grid.pack(fill=tk.X)

        # Header
        for col, (text, w) in enumerate([("#",3), ("Function",11), ("Valve",17),
                                          ("f* (Hz)",8), ("\u03c3 (Hz)",8), ("Guard (Hz)",9), ("Status",10), ("",5)]):
            ttk.Label(self.steps_grid, text=text, width=w,
                      font=('Segoe UI', 8, 'bold')).grid(row=0, column=col, padx=1, sticky='w')

        self.load_protocol()

        # Step details panel (shows when you click View)
        self.details_frame = tk.Frame(self, bg='#f0f4f8', relief='groove', bd=1)
        self.details_frame.pack(fill=tk.X, pady=(3,0), padx=5)

        details_hdr = tk.Frame(self.details_frame, bg='#1565C0', height=20)
        details_hdr.pack(fill=tk.X)
        details_hdr.pack_propagate(False)
        self.details_title = tk.Label(details_hdr, text="  Click \u25b6 to view step details",
                                      bg='#1565C0', fg='white',
                                      font=('Segoe UI', 8, 'bold'), anchor='w')
        self.details_title.pack(fill=tk.X, padx=3, pady=1)

        self.details_body = tk.Frame(self.details_frame, bg='#f0f4f8')
        self.details_body.pack(fill=tk.X, padx=4, pady=3)

        # Three columns like single valve tab
        self.det_col1 = tk.Frame(self.details_body, bg='#f0f4f8')
        self.det_col1.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0,3))
        tk.Frame(self.details_body, bg='#ccc', width=1).pack(side=tk.LEFT, fill=tk.Y)
        self.det_col2 = tk.Frame(self.details_body, bg='#f0f4f8')
        self.det_col2.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3)
        tk.Frame(self.details_body, bg='#ccc', width=1).pack(side=tk.LEFT, fill=tk.Y)
        self.det_col3 = tk.Frame(self.details_body, bg='#f0f4f8')
        self.det_col3.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(3,0))

        # Visualization
        viz_frame = ttk.LabelFrame(self, text="Protocol Visualization", padding="5")
        viz_frame.pack(fill=tk.BOTH, expand=True, pady=5, padx=5)

        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(10, 3.5), dpi=85)
        self.fig.patch.set_facecolor('#f8f8f8')
        for ax in [self.ax1, self.ax2]:
            ax.text(0.5, 0.5, 'Optimize steps first', ha='center', va='center',
                   transform=ax.transAxes, color='gray')
            ax.set_xticks([]); ax.set_yticks([])

        self.canvas = FigureCanvasTkAgg(self.fig, master=viz_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _add_step(self):
        """Add a new step to the protocol."""
        n = len(self.step_widgets)
        r = n + 1
        valves = ['Capillary Siphon', 'Capillary Burst', 'CP-DF Siphon']
        default_valve = 'CP-DF Siphon'
        default_func = 'Reagent'

        ttk.Label(self.steps_grid, text=f"{n+1}", width=3).grid(row=r, column=0, sticky='w')

        name_c = ttk.Combobox(self.steps_grid, values=self.all_functions, width=10)
        name_c.set(default_func)
        name_c.grid(row=r, column=1, padx=1, sticky='w')

        valve_c = ttk.Combobox(self.steps_grid, values=valves, state='readonly', width=16)
        valve_c.set(default_valve)
        valve_c.grid(row=r, column=2, padx=1, sticky='w')

        result_f = ttk.Label(self.steps_grid, text="-", width=8)
        result_f.grid(row=r, column=3, padx=1, sticky='w')
        result_s = ttk.Label(self.steps_grid, text="-", width=8)
        result_s.grid(row=r, column=4, padx=1, sticky='w')
        result_g = ttk.Label(self.steps_grid, text="-", width=9)
        result_g.grid(row=r, column=5, padx=1, sticky='w')
        status_l = ttk.Label(self.steps_grid, text="\u2022", width=10, foreground='gray')
        status_l.grid(row=r, column=6, sticky='w')
        view_btn = ttk.Button(self.steps_grid, text="\u25b6", width=3,
                              command=lambda idx=n: self._show_step_details(idx))
        view_btn.grid(row=r, column=7, padx=1)

        # Auto-assign target freq
        high_f = 15 + n * 6
        low_f = max(3, 8 - n * 2)
        target = low_f if default_valve == 'Capillary Siphon' else high_f

        self.step_widgets.append({
            'name': name_c, 'valve': valve_c,
            'target_freq': target,
            'result_f': result_f, 'result_s': result_s,
            'result_g': result_g, 'status': status_l, 'view_btn': view_btn,
            'grid_widgets': [name_c, valve_c, result_f, result_s, result_g, status_l, view_btn]
        })

        name_c.bind('<<ComboboxSelected>>', lambda e, idx=n: self._on_func_change(idx, e))
        for widget in [result_f, result_s, result_g, status_l]:
            widget.bind('<Button-1>', lambda e, idx=n: self._show_step_details(idx))
            widget.config(cursor='hand2')

    def _remove_step(self):
        """Remove the last step."""
        if len(self.step_widgets) > 1:
            w = self.step_widgets.pop()
            for widget in w.get('grid_widgets', []):
                widget.destroy()
            # Also destroy the row number label
            for widget in self.steps_grid.grid_slaves(row=len(self.step_widgets) + 1):
                widget.destroy()

    def _on_func_change(self, idx, event=None):
        """When function changes, auto-select the best valve type."""
        w = self.step_widgets[idx]
        func = w['name'].get()
        best_valve = self.func_valve.get(func, 'Capillary Burst')
        w['valve'].set(best_valve)
        # Update target freq
        if best_valve == 'Capillary Siphon':
            w['target_freq'] = max(4, 8 - idx)
        else:
            w['target_freq'] = 12 + idx * 6

    def load_protocol(self):
        for w in self.step_widgets:
            for widget in w.get('grid_widgets', []):
                widget.destroy()
        self.step_widgets = []

        # Clear old rows from grid (keep header row 0)
        for widget in self.steps_grid.grid_slaves():
            if int(widget.grid_info()['row']) > 0:
                widget.destroy()

        proto = self.protocols[self.proto_var.get()]
        valves = ['Capillary Siphon', 'Capillary Burst', 'CP-DF Siphon']

        for i, (name, valve, target) in enumerate(proto):
            r = i + 1

            ttk.Label(self.steps_grid, text=f"{i+1}", width=3).grid(row=r, column=0, sticky='w')

            name_c = ttk.Combobox(self.steps_grid, values=self.all_functions, width=10)
            name_c.set(name)
            name_c.grid(row=r, column=1, padx=1, sticky='w')

            valve_c = ttk.Combobox(self.steps_grid, values=valves, state='readonly', width=16)
            valve_c.set(valve)
            valve_c.grid(row=r, column=2, padx=1, sticky='w')

            result_f = ttk.Label(self.steps_grid, text="-", width=8)
            result_f.grid(row=r, column=3, padx=1, sticky='w')
            result_s = ttk.Label(self.steps_grid, text="-", width=8)
            result_s.grid(row=r, column=4, padx=1, sticky='w')
            result_g = ttk.Label(self.steps_grid, text="-", width=9)
            result_g.grid(row=r, column=5, padx=1, sticky='w')
            status_l = ttk.Label(self.steps_grid, text="\u2022", width=10, foreground='gray')
            status_l.grid(row=r, column=6, sticky='w')

            # View button
            view_btn = ttk.Button(self.steps_grid, text="\u25b6", width=3,
                                  command=lambda idx=i: self._show_step_details(idx))
            view_btn.grid(row=r, column=7, padx=1)

            self.step_widgets.append({
                'name': name_c, 'valve': valve_c,
                'target_freq': target,
                'result_f': result_f, 'result_s': result_s,
                'result_g': result_g, 'status': status_l, 'view_btn': view_btn,
                'grid_widgets': [name_c, valve_c, result_f, result_s, result_g, status_l, view_btn]
            })

            name_c.bind('<<ComboboxSelected>>', lambda e, idx=i: self._on_func_change(idx, e))

    def optimize_all(self):
        self.disc.start()
        self.status.config(text="Optimizing...")
        self.results = []
        # Reset status
        for w in self.step_widgets:
            w['result_f'].config(text="-")
            w['result_s'].config(text="-")
            w['result_g'].config(text="-")
            w['status'].config(text="\u23f3", foreground='#FF9800')

        def run():
            current_min_R = 15e-3
            last_high_f = 0     # track last HIGH-PASS f*
            last_high_sigma = 0 # track last HIGH-PASS sigma
            last_low_f = 20     # track last LOW-PASS f*

            for i, w in enumerate(self.step_widgets):
                target = w['target_freq']
                valve = w['valve'].get()
                is_low_pass = (valve == 'Capillary Siphon')
                self.after(0, lambda i=i: self.set_status(i, "\u23f3 ..."))

                # Enforce frequency ordering with guard band separation
                if not is_low_pass and last_high_f > 0:
                    # Next HIGH-PASS must be above previous f* + full guard band + margin
                    min_gap = 2 * M * last_high_sigma + 3  # guard band + 3 Hz safety
                    min_target = last_high_f + max(min_gap, 6)
                    if target < min_target:
                        target = min_target

                result = optimize_valve(valve, target, min_R=current_min_R)
                if result:
                    p = result['params']
                    step_R = p.get('R', p.get('R_inlet', current_min_R))
                    current_min_R = step_R

                    # Update frequency tracking for next step's constraints
                    if not is_low_pass:
                        last_high_f = result['f']
                        last_high_sigma = result['sigma']
                    else:
                        last_low_f = min(last_low_f, result['f'])

                    self.results.append({
                        'step': i+1, 'name': w['name'].get(), 'valve': valve,
                        'f': result['f'], 'sigma': result['sigma'],
                        'params': result['params'],
                        'direction': 'DOWN' if is_low_pass else 'UP'
                    })
                    self.after(0, lambda i=i, r=result: self.set_result(i, r))
                else:
                    self.after(0, lambda i=i: self.set_status(i, "\u2716 Failed"))

            self.after(0, self.finish_and_plot)

        threading.Thread(target=run, daemon=True).start()

    def _det_row(self, parent, label, value, color='#333'):
        """Add a row to the details panel."""
        row = tk.Frame(parent, bg='#f0f4f8')
        row.pack(fill=tk.X, pady=1)
        tk.Label(row, text=label, font=('Segoe UI', 8), fg='#777', bg='#f0f4f8').pack(side=tk.LEFT)
        tk.Label(row, text=value, font=('Segoe UI', 8, 'bold'), fg=color, bg='#f0f4f8').pack(side=tk.RIGHT)

    def _show_step_details(self, idx):
        """Show step details in the panel below the steps table."""
        if idx >= len(self.results):
            return

        # Clear previous
        for col in [self.det_col1, self.det_col2, self.det_col3]:
            for w in col.winfo_children():
                w.destroy()

        r = self.results[idx]
        p = r.get('params', {})
        valve = r['valve']
        info = PARAM_INFO[valve]
        f, sigma = r['f'], r['sigma']
        guard = 2 * M * sigma
        omega = 2 * np.pi * f

        vtype = 'LOW-PASS' if valve == 'Capillary Siphon' else 'HIGH-PASS'
        self.details_title.config(text=f"  Step {r['step']}: {r['name']} — {valve} ({vtype})")

        # Column 1: Performance
        tk.Label(self.det_col1, text='Performance', font=('Segoe UI', 8, 'bold'),
                 bg='#f0f4f8', fg='#1565C0').pack(anchor='w')
        self._det_row(self.det_col1, 'f*', f'{f:.2f} Hz', '#1565C0')
        self._det_row(self.det_col1, '\u03c3', f'{sigma:.3f} Hz', '#2E7D32')
        self._det_row(self.det_col1, 'Guard', f'{guard:.2f} Hz', '#E65100')
        self._det_row(self.det_col1, 'Range', f'{f-guard/2:.1f}\u2013{f+guard/2:.1f} Hz', '#4527A0')
        self._det_row(self.det_col1, 'CV', f'{sigma/f*100:.2f} %' if f > 0 else '-', '#4527A0')

        # Column 2: Parameters
        tk.Label(self.det_col2, text='Parameters', font=('Segoe UI', 8, 'bold'),
                 bg='#f0f4f8', fg='#1565C0').pack(anchor='w')
        for k, v in info.items():
            if k in p:
                self._det_row(self.det_col2, v['name'], f'{p[k]*v["scale"]:.2f} {v["unit"]}')

        # Column 3: Physics
        tk.Label(self.det_col3, text='Physics', font=('Segoe UI', 8, 'bold'),
                 bg='#f0f4f8', fg='#1565C0').pack(anchor='w')
        if valve == 'Capillary Siphon':
            D_h = 2*p['d']*p['w']/(p['d']+p['w'])
            r_bar = 0.5*(p['R'] + (p['R']-p['Z']))
            p_cap = 4*SIGMA_SURFACE*np.cos(np.radians(p['theta']))/D_h
            p_cf = RHO*omega**2*r_bar*p['Z']
            self._det_row(self.det_col3, 'D\u2095', f'{D_h*1e6:.1f} \u03bcm', '#555')
            self._det_row(self.det_col3, '\u0394p\u03b8 cap.', f'{p_cap:.1f} Pa', '#27ae60')
            self._det_row(self.det_col3, '\u0394p\u03c9 cent.', f'{p_cf:.1f} Pa', '#e74c3c')
        elif valve == 'Capillary Burst':
            A = p['w']*p['d']
            h = p['U0']/A if A > 0 else 0
            r_rear = max(p['R_constriction']-h, p['R_inlet'])
            dr = p['R_constriction'] - r_rear
            p_cap = abs(4*SIGMA_SURFACE*np.cos(np.radians(p['theta']))/p['D'])
            p_cf = RHO*omega**2*0.5*(p['R_constriction']+r_rear)*dr
            self._det_row(self.det_col3, '\u0394r', f'{dr*1000:.2f} mm', '#555')
            self._det_row(self.det_col3, '\u0394p\u03b8 barrier', f'{p_cap:.1f} Pa', '#27ae60')
            self._det_row(self.det_col3, '\u0394p\u03c9 cent.', f'{p_cf:.1f} Pa', '#e74c3c')
        elif valve == 'CP-DF Siphon':
            rv = p['R']-p['Z']
            r0v = p['R']-(p['U0']-U_ISO-A_siphon*p['Z'])/A0
            r_bar = 0.5*(rv+r0v); dr = rv-r0v
            V_init = p['V_C']+A_siphon*p['Z']
            dp_V = P0*(V_init/p['V_C']-1)
            p_cf = RHO*omega**2*r_bar*dr
            self._det_row(self.det_col3, '\u0394r', f'{dr*1000:.2f} mm', '#555')
            self._det_row(self.det_col3, '\u0394p_V pneu.', f'{dp_V:.1f} Pa', '#27ae60')
            self._det_row(self.det_col3, '\u0394p\u03c9 cent.', f'{p_cf:.1f} Pa', '#e74c3c')

    def _show_step_params(self, idx):
        """Show full optimized parameters and derived physics for a step."""
        if idx < len(self.results):
            r = self.results[idx]
            p = r.get('params', {})
            valve = r['valve']
            info = PARAM_INFO[valve]
            f, sigma = r['f'], r['sigma']
            guard = 2 * M * sigma
            omega = 2 * np.pi * f

            lines = [
                f"{'='*40}",
                f"Step {r['step']}: {r['name']}",
                f"Valve: {valve} ({'LOW-PASS' if valve == 'Capillary Siphon' else 'HIGH-PASS'})",
                f"{'='*40}",
                "",
                "PERFORMANCE:",
                f"  f* = {f:.2f} Hz",
                f"  \u03c3 = {sigma:.3f} Hz",
                f"  Guard band (M=2) = {guard:.2f} Hz",
                f"  CV = {sigma/f*100:.2f} %",
                f"  Safe range: {f-guard/2:.1f} \u2013 {f+guard/2:.1f} Hz",
                "",
                "OPTIMISED PARAMETERS:",
            ]
            for k, v in info.items():
                if k in p:
                    lines.append(f"  {v['name']}: {p[k]*v['scale']:.2f} {v['unit']}")

            # Derived physics
            lines.append("")
            lines.append("DERIVED PHYSICS:")
            if valve == 'Capillary Siphon':
                D_h = 2*p['d']*p['w']/(p['d']+p['w'])
                r_bar = 0.5*(p['R'] + (p['R']-p['Z']))
                p_cap = 4 * SIGMA_SURFACE * np.cos(np.radians(p['theta'])) / D_h
                p_cf = RHO * omega**2 * r_bar * p['Z']
                lines.append(f"  D_h = {D_h*1e6:.1f} \u03bcm")
                lines.append(f"  r\u0305 = {r_bar*1000:.1f} mm")
                lines.append(f"  \u0394r = {p['Z']*1000:.1f} mm")
                lines.append(f"  \u0394p_\u03b8 (capillary) = {p_cap:.1f} Pa")
                lines.append(f"  \u0394p_\u03c9 (centrifugal) = {p_cf:.1f} Pa")
            elif valve == 'Capillary Burst':
                A = p['w']*p['d']
                h = p['U0']/A if A > 0 else 0
                r_rear = max(p['R_constriction']-h, p['R_inlet'])
                r_mean = 0.5*(p['R_constriction'] + r_rear)
                dr = p['R_constriction'] - r_rear
                p_cap = abs(4*SIGMA_SURFACE*np.cos(np.radians(p['theta']))/p['D'])
                p_cf = RHO * omega**2 * r_mean * dr
                lines.append(f"  r\u0305 = {r_mean*1000:.1f} mm")
                lines.append(f"  \u0394r = {dr*1000:.2f} mm")
                lines.append(f"  \u0394p_\u03b8 (barrier) = {p_cap:.1f} Pa")
                lines.append(f"  \u0394p_\u03c9 (centrifugal) = {p_cf:.1f} Pa")
            elif valve == 'CP-DF Siphon':
                r = p['R'] - p['Z']
                r0 = p['R'] - (p['U0'] - U_ISO - A_siphon*p['Z'])/A0
                r_bar = 0.5*(r + r0)
                dr = r - r0
                V_init = p['V_C'] + A_siphon*p['Z']
                dp_V = P0*(V_init/p['V_C'] - 1)
                p_cf = RHO * omega**2 * r_bar * dr
                lines.append(f"  r\u0305 = {r_bar*1000:.1f} mm")
                lines.append(f"  \u0394r = {dr*1000:.2f} mm")
                lines.append(f"  \u0394p_V (pneumatic) = {dp_V:.1f} Pa")
                lines.append(f"  \u0394p_\u03c9 (centrifugal) = {p_cf:.1f} Pa")

            messagebox.showinfo(f"Step {r['step']} — {r['name']}", "\n".join(lines))

    def set_status(self, idx, text):
        self.step_widgets[idx]['status'].config(text=text)

    def set_result(self, idx, result):
        w = self.step_widgets[idx]
        f, sigma = result['f'], result['sigma']
        guard = 2 * M * sigma
        w['result_f'].config(text=f"{f:.2f}")
        w['result_s'].config(text=f"{sigma:.3f}")
        w['result_g'].config(text=f"{guard:.2f}")
        w['status'].config(text="\u2714 Done", foreground='green')

    def finish_and_plot(self):
        self.disc.stop()
        self.status.config(text=f"\u2714 {len(self.results)} steps optimized")

        # Push best sigma to multiplexing tab
        if self.multiplex_tab and self.results:
            best = {}
            for r in self.results:
                v = r['valve']
                if v not in best or r['sigma'] < best[v]:
                    best[v] = r['sigma']
            for valve, sigma in best.items():
                self.multiplex_tab.update_sigma(valve, sigma)

        # Auto-generate plots
        if self.results:
            self.draw_freq_plot()
            self.draw_timeline()
            self.canvas.draw()

    def draw_freq_plot(self):
        ax = self.ax1
        ax.clear()
        colors = {'Capillary Siphon': '#9b59b6', 'Capillary Burst': '#E74C3C', 'CP-DF Siphon': '#27ae60'}
        n = len(self.results)
        y_pos = list(range(n, 0, -1))

        for i, r in enumerate(self.results):
            y, f, sigma = y_pos[i], r['f'], r['sigma']
            color = colors[r['valve']]
            # Light bar: +/- 3 sigma
            ax.barh(y, 6*sigma, left=f-3*sigma, height=0.5,
                    color=color, alpha=0.3, edgecolor=color, linewidth=0.5)
            # Dark bar: +/- 2 sigma (guard band)
            ax.barh(y, 4*sigma, left=f-2*sigma, height=0.38,
                    color=color, alpha=0.8, edgecolor='white', linewidth=1)
            # White line at f*
            ax.plot([f, f], [y-0.19, y+0.19], color='white', linewidth=2)
            # HIGH/LOW label
            ptype = 'LOW' if r['valve'] == 'Capillary Siphon' else 'HIGH'
            ax.text(f+3.2*sigma+0.3, y, ptype, ha='left', va='center',
                    fontsize=7, color=color, fontweight='bold', fontstyle='italic')

        labels = [f"{r['name']} ({r['valve'].split()[-1]})" for r in reversed(self.results)]
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel('Critical Frequency $f^*$ (Hz)', fontsize=9)
        ax.set_xlim(0, max(r['f']+3*r['sigma'] for r in self.results)+3)
        ax.set_ylim(0, n+1)
        ax.set_title('Frequency Allocation', fontsize=10, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        from matplotlib.patches import Patch
        ax.legend(handles=[
            Patch(facecolor='#E74C3C', alpha=0.6, label='Burst'),
            Patch(facecolor='#27ae60', alpha=0.6, label='CP-DF'),
            Patch(facecolor='#9b59b6', alpha=0.6, label='Siphon'),
            Patch(facecolor='gray', alpha=0.8, label='Guard band (\u00b12\u03c3)'),
            Patch(facecolor='gray', alpha=0.3, label='3\u03c3 envelope'),
        ], loc='upper right', fontsize=6)

    def draw_timeline(self):
        ax = self.ax2
        ax.clear()
        colors = {'Capillary Siphon': '#9b59b6', 'Capillary Burst': '#E74C3C', 'CP-DF Siphon': '#27ae60'}
        RAMP = 2
        t = 0
        times, freqs = [0], [0]

        for r in self.results:
            t += RAMP; times.append(t); freqs.append(r['f'])
            # Siphon (LOW-PASS) gets shorter hold (quick spin-down release)
            hold = 30 if r['valve'] == 'Capillary Siphon' else 300
            t += hold; times.append(t); freqs.append(r['f'])
        t += RAMP; times.append(t); freqs.append(0)

        times_min = [x/60 for x in times]

        # Plot line
        ax.plot(times_min, freqs, color='#2c3e50', linewidth=2, zorder=3)

        # Fill plateaus with valve colors
        t_cur = RAMP
        for r in self.results:
            hold = 300 if r['valve'] != 'Capillary Siphon' else 30
            color = colors[r['valve']]
            sigma = r['sigma']
            t1, t2 = t_cur/60, (t_cur+hold)/60
            f = r['f']
            ax.fill_between([t1, t2], [f-2*sigma]*2, [f+2*sigma]*2,
                           color=color, alpha=0.3, zorder=1)
            ax.plot([t1, t2], [f, f], color=color, linewidth=1.5, zorder=2)
            ax.text((t1+t2)/2, f+2*sigma+0.5, f"V{r['step']}",
                    ha='center', va='bottom', fontsize=8, fontweight='bold', color=color)
            t_cur += hold + RAMP

        ax.set_xlabel('Time (minutes)', fontsize=9)
        ax.set_ylabel('Frequency (Hz)', fontsize=9)
        ax.set_title('Spin Protocol', fontsize=10, fontweight='bold')
        ax.set_xlim(-0.5, times_min[-1]+0.5)
        ax.set_ylim(0, max(freqs)*1.15)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        from matplotlib.patches import Patch
        ax.legend(handles=[
            Patch(facecolor='#E74C3C', alpha=0.5, label='Burst (HIGH)'),
            Patch(facecolor='#27ae60', alpha=0.5, label='CP-DF (HIGH)'),
            Patch(facecolor='#9b59b6', alpha=0.5, label='Siphon (LOW)'),
        ], loc='upper left', fontsize=7)
        self.fig.tight_layout()

    def save_plot(self):
        if not self.results:
            messagebox.showwarning("Warning", "Generate plot first")
            return
        path = os.path.join(OUTPUT_DIR, 'fig_elisa_protocol.png')
        self.fig.savefig(path, dpi=400, bbox_inches='tight', facecolor='white')
        messagebox.showinfo("Saved", f"Saved to:\n{path}")

# =============================================================================
# MULTIPLEXING TAB
# =============================================================================
class MultiplexingTab(ttk.Frame):
    """Visualize multiplexing capacity and frequency band stacking."""

    # Default values from thesis (baseline and optimized)
    VALVE_DATA = {
        'Capillary Siphon': {
            'baseline': {'f': 8.13, 'sigma': 0.247},
            'optimised': {'f': 7.85, 'sigma': 0.211},
            'range': (4, 18),
            'color': '#9b59b6',
            'type': 'LOW-PASS'
        },
        'Capillary Burst': {
            'baseline': {'f': 12.79, 'sigma': 1.445},
            'optimised': {'f': 12.58, 'sigma': 0.781},
            'range': (5, 35),
            'color': '#E74C3C',
            'type': 'HIGH-PASS'
        },
        'CP-DF Siphon': {
            'baseline': {'f': 22.44, 'sigma': 2.158},
            'optimised': {'f': 21.98, 'sigma': 1.187},
            'range': (10, 40),
            'color': '#27ae60',
            'type': 'HIGH-PASS'
        }
    }

    def __init__(self, parent):
        super().__init__(parent)
        self.custom_sigmas = {}  # Store custom optimized sigma values
        self.create_widgets()

    def update_sigma(self, valve_type, sigma):
        """Called by other tabs to push optimized sigma into the multiplexing table."""
        if valve_type in self.sigma_entries:
            self.sigma_entries[valve_type].set(f"{sigma:.3f}")
            self.update_display()

    def create_widgets(self):
        # Top controls
        top = ttk.Frame(self)
        top.pack(fill=tk.X, pady=5, padx=5)

        ttk.Label(top, text="Confidence Factor M:").pack(side=tk.LEFT, padx=5)
        self.m_var = tk.StringVar(value='2')
        m_combo = ttk.Combobox(top, textvariable=self.m_var, values=['2', '3', '4'], width=5, state='readonly')
        m_combo.pack(side=tk.LEFT)
        m_combo.bind('<<ComboboxSelected>>', lambda e: self.update_display())

        ttk.Label(top, text="(M=2: 95%, M=3: 99.7%, M=4: 99.99%)", foreground='gray').pack(side=tk.LEFT, padx=10)

        ttk.Button(top, text="Update", command=self.update_display).pack(side=tk.LEFT, padx=20)
        ttk.Button(top, text="Save Figure", command=self.save_figure).pack(side=tk.LEFT, padx=5)

        # Table on top (compact)
        table_frame = ttk.LabelFrame(self, text="Valve Parameters & Integration Capacity", padding="5")
        table_frame.pack(fill=tk.X, pady=(2,3), padx=5)
        self.create_table(table_frame)

        # Plots below (fill remaining space, side by side)
        plot_frame = ttk.Frame(self)
        plot_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=(0,3))

        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(10, 3.5), dpi=90)
        self.fig.patch.set_facecolor('#fafafa')

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Initial display
        self.update_display()

    def create_table(self, parent):
        # Headers
        headers = ['Valve Type', 'Type', 'Range (Hz)', 'Baseline σ', 'Optimised σ',
                   'Baseline G', 'Optimised G', 'Baseline N', 'Optimised N', 'Gain']

        for col, text in enumerate(headers):
            lbl = ttk.Label(parent, text=text, font=('Helvetica', 9, 'bold'))
            lbl.grid(row=0, column=col, padx=3, pady=2, sticky='w')

        ttk.Separator(parent, orient='horizontal').grid(row=1, column=0, columnspan=len(headers), sticky='ew', pady=2)

        # Data rows
        self.sigma_entries = {}
        row = 2
        for valve, data in self.VALVE_DATA.items():
            col = 0

            # Valve name
            ttk.Label(parent, text=valve, font=('Helvetica', 9)).grid(row=row, column=col, padx=3, sticky='w')
            col += 1

            # Type (HIGH/LOW pass)
            ttk.Label(parent, text=data['type'], foreground=data['color']).grid(row=row, column=col, padx=3, sticky='w')
            col += 1

            # Range
            ttk.Label(parent, text=f"{data['range'][0]}-{data['range'][1]}").grid(row=row, column=col, padx=3, sticky='w')
            col += 1

            # Baseline sigma
            ttk.Label(parent, text=f"{data['baseline']['sigma']:.3f}").grid(row=row, column=col, padx=3, sticky='w')
            col += 1

            # Optimised sigma (editable)
            sigma_var = tk.StringVar(value=f"{data['optimised']['sigma']:.3f}")
            self.sigma_entries[valve] = sigma_var
            entry = ttk.Entry(parent, textvariable=sigma_var, width=8)
            entry.grid(row=row, column=col, padx=3, sticky='w')
            entry.bind('<Return>', lambda e: self.update_display())
            col += 1

            # Placeholders for calculated values (will be filled by update_display)
            for i in range(5):
                lbl = ttk.Label(parent, text="-")
                lbl.grid(row=row, column=col+i, padx=3, sticky='w')

            row += 1

        # Store references for updating
        self.table_parent = parent
        self.table_start_row = 2

        # Summary row
        ttk.Separator(parent, orient='horizontal').grid(row=row, column=0, columnspan=len(headers), sticky='ew', pady=5)
        self.summary_label = ttk.Label(parent, text="", font=('Helvetica', 9, 'italic'))
        self.summary_label.grid(row=row+1, column=0, columnspan=len(headers), sticky='w', padx=3)

    def update_display(self):
        try:
            M = int(self.m_var.get())
        except:
            M = 2

        # Calculate values for each valve
        results = {}
        total_baseline_n = 0
        total_optimised_n = 0

        row = self.table_start_row
        for valve, data in self.VALVE_DATA.items():
            freq_range = data['range'][1] - data['range'][0]

            # Get sigma values
            baseline_sigma = data['baseline']['sigma']
            try:
                optimised_sigma = float(self.sigma_entries[valve].get())
            except:
                optimised_sigma = data['optimised']['sigma']

            # Calculate guard bands
            baseline_g = 2 * M * baseline_sigma
            optimised_g = 2 * M * optimised_sigma

            # Calculate N_max
            baseline_n = int(freq_range / baseline_g) if baseline_g > 0 else 0
            optimised_n = int(freq_range / optimised_g) if optimised_g > 0 else 0
            gain = optimised_n - baseline_n

            results[valve] = {
                'baseline_sigma': baseline_sigma,
                'optimised_sigma': optimised_sigma,
                'baseline_g': baseline_g,
                'optimised_g': optimised_g,
                'baseline_n': baseline_n,
                'optimised_n': optimised_n,
                'gain': gain,
                'range': data['range'],
                'color': data['color']
            }

            total_baseline_n += baseline_n
            total_optimised_n += optimised_n

            # Update table (columns 5-9)
            col = 5
            for widget in self.table_parent.grid_slaves(row=row):
                if int(widget.grid_info()['column']) >= col:
                    widget.destroy()

            ttk.Label(self.table_parent, text=f"{baseline_g:.2f}").grid(row=row, column=col, padx=3, sticky='w')
            ttk.Label(self.table_parent, text=f"{optimised_g:.2f}").grid(row=row, column=col+1, padx=3, sticky='w')
            ttk.Label(self.table_parent, text=f"{baseline_n}").grid(row=row, column=col+2, padx=3, sticky='w')
            ttk.Label(self.table_parent, text=f"{optimised_n}", foreground='#2E7D32', font=('Helvetica', 9, 'bold')).grid(row=row, column=col+3, padx=3, sticky='w')
            gain_color = '#2E7D32' if gain > 0 else '#333'
            ttk.Label(self.table_parent, text=f"+{gain}" if gain > 0 else str(gain), foreground=gain_color).grid(row=row, column=col+4, padx=3, sticky='w')

            row += 1

        # Update summary
        total_gain = total_optimised_n - total_baseline_n
        self.summary_label.config(text=f"Total integration capacity: Baseline = {total_baseline_n} valves, Optimised = {total_optimised_n} valves (+{total_gain} gain)")

        # Update plots (2 side-by-side)
        self.draw_band_comparison(results, M)
        self.draw_nmax_comparison(results)
        self.fig.tight_layout()
        self.canvas.draw()

    def draw_band_comparison(self, results, M):
        ax = self.ax1
        ax.clear()

        y_positions = {'Capillary Siphon': 3, 'Capillary Burst': 2, 'CP-DF Siphon': 1}

        for valve, data in results.items():
            y = y_positions[valve]

            # Baseline guard band (coral)
            baseline_f = self.VALVE_DATA[valve]['baseline']['f']
            ax.barh(y + 0.15, data['baseline_g'], left=baseline_f - data['baseline_g']/2,
                   height=0.25, color='coral', alpha=0.7, edgecolor='darkred', linewidth=1,
                   label='Baseline' if valve == 'Capillary Siphon' else '')
            # f* marker
            ax.plot([baseline_f, baseline_f], [y+0.02, y+0.28], color='darkred', lw=2)

            # Optimised guard band (teal)
            optimised_f = self.VALVE_DATA[valve]['optimised']['f']
            ax.barh(y - 0.15, data['optimised_g'], left=optimised_f - data['optimised_g']/2,
                   height=0.25, color='teal', alpha=0.7, edgecolor='darkgreen', linewidth=1,
                   label='Optimised' if valve == 'Capillary Siphon' else '')
            # f* marker
            ax.plot([optimised_f, optimised_f], [y-0.28, y-0.02], color='darkgreen', lw=2)

        ax.set_yticks([1, 2, 3])
        ax.set_yticklabels(['CP-DF Siphon', 'Capillary Burst', 'Capillary Siphon'])
        ax.set_xlabel('Frequency (Hz)')
        ax.set_title(f'Guard Band Comparison (M={M})', fontweight='bold')
        ax.set_xlim(0, 45)
        ax.legend(loc='upper right', fontsize=8)

    def draw_nmax_comparison(self, results):
        ax = self.ax2
        ax.clear()

        valves = list(results.keys())
        x = np.arange(len(valves))
        width = 0.35

        baseline_n = [results[v]['baseline_n'] for v in valves]
        optimised_n = [results[v]['optimised_n'] for v in valves]

        bars1 = ax.bar(x - width/2, baseline_n, width, label='Baseline', color='coral', edgecolor='darkred')
        bars2 = ax.bar(x + width/2, optimised_n, width, label='Optimised', color='teal', edgecolor='darkgreen')

        # Add value labels on bars
        for bar, val in zip(bars1, baseline_n):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, str(val),
                   ha='center', va='bottom', fontsize=9)
        for bar, val in zip(bars2, optimised_n):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, str(val),
                   ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax.set_ylabel('Max Valves (N_max)')
        ax.set_title('Integration Capacity by Valve Type', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(['Siphon\n(LOW)', 'Burst\n(HIGH)', 'CP-DF\n(HIGH)'])
        ax.legend(loc='upper right', fontsize=8)
        ax.set_ylim(0, max(max(baseline_n), max(optimised_n)) * 1.2)

    def draw_density_stacking(self, results, M):
        """Draw valves stacked within frequency range to visualize integration density."""
        ax = self.ax3
        ax.clear()

        # Show optimised valve stacking for all three types
        y_base = 0
        y_height = 0.8

        for valve, data in results.items():
            color = self.VALVE_DATA[valve]['color']
            f_min, f_max = data['range']
            g = data['optimised_g']
            n_max = data['optimised_n']

            # Draw frequency range background
            ax.axhspan(y_base, y_base + y_height, xmin=0, xmax=1, alpha=0.1, color=color)
            ax.axvline(f_min, color=color, linestyle='--', alpha=0.5, linewidth=1)
            ax.axvline(f_max, color=color, linestyle='--', alpha=0.5, linewidth=1)

            # Stack valves within the range
            f_current = f_min + g/2  # Start with half guard band offset
            valve_count = 0
            while f_current + g/2 <= f_max and valve_count < n_max:
                # Draw valve as rectangle
                rect = plt.Rectangle((f_current - g/2, y_base + 0.1), g, y_height - 0.2,
                                     facecolor=color, alpha=0.6, edgecolor='black', linewidth=0.5)
                ax.add_patch(rect)
                # Draw center line
                ax.axvline(f_current, ymin=(y_base + 0.1)/3, ymax=(y_base + y_height - 0.1)/3,
                          color='black', linewidth=1)
                f_current += g
                valve_count += 1

            # Label
            ax.text(1, y_base + y_height/2, f'{valve}\n(n={valve_count})',
                   ha='left', va='center', fontsize=8, fontweight='bold')

            y_base += 1

        ax.set_xlim(0, 45)
        ax.set_ylim(0, 3)
        ax.set_xlabel('Frequency (Hz)')
        ax.set_yticks([])
        ax.set_title('Integration Density (Optimised Valves Stacked)', fontweight='bold')

    def save_figure(self):
        path = os.path.join(OUTPUT_DIR, 'fig_multiplexing_comparison.png')
        self.fig.savefig(path, dpi=400, bbox_inches='tight', facecolor='white')
        messagebox.showinfo("Saved", f"Saved to:\n{path}")


# =============================================================================
# MAIN APPLICATION
# =============================================================================
class MicrofluidicOptimizer:
    def __init__(self, root):
        self.root = root
        self.root.title("Microfluidic Valve Optimizer")
        self.root.geometry("1150x800")

        # Main frame
        main = ttk.Frame(root, padding="5")
        main.pack(fill=tk.BOTH, expand=True)

        # Header with disc
        header = ttk.Frame(main)
        header.pack(fill=tk.X, pady=(0,5))

        self.disc = SpinningDisc(header, size=50)
        self.disc.pack(side=tk.LEFT, padx=10)

        ttk.Label(header, text="Microfluidic Valve Optimizer", font=('Helvetica', 14, 'bold')).pack(side=tk.LEFT)

        # Notebook (tabs)
        self.notebook = ttk.Notebook(main)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # Tabs (multiplexing created first so other tabs can reference it)
        self.multiplex_tab = MultiplexingTab(self.notebook)
        self.valve_tab = ValveOptimizerTab(self.notebook, self.disc, self.multiplex_tab)
        self.elisa_tab = ELISATab(self.notebook, self.disc, self.multiplex_tab)

        self.notebook.add(self.valve_tab, text="Single Valve Optimizer")
        self.notebook.add(self.elisa_tab, text="Spin Protocol")
        self.notebook.add(self.multiplex_tab, text="Multiplexing")


def main():
    root = tk.Tk()
    app = MicrofluidicOptimizer(root)
    root.mainloop()

if __name__ == '__main__':
    main()
