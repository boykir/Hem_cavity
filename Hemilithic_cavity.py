"""
Hemilithic Cavity Designer — Desktop app (Tkinter + Matplotlib)

New in this revision
- q-parameter fields renamed and expanded:
  • q_after_M1 (outside after outcoupling mirror 1)
  • q_after_M2 (outside after outcoupling mirror 2)
- Integrated interactive SHG conversion-efficiency demo (uses SciPy's fsolve):
  • Extra Analyses → "Show SHG efficiency vs Pin" (opens two plots)
  • Matching "Save" buttons
  • Simple controls for P_min, P_max, #points and nonlinear params (R1, R2, F_NL, E_NL, Γ, γ)
- Minor: Robustness for FSR/Finesse labels; small UI polish

Run:
    python hemilithic_cavity_desktop.py

You may need: pip install numpy matplotlib scipy
"""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from dataclasses import dataclass
from typing import Dict

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Optional interactive hover for curves (safe if not installed)
try:
    import mplcursors  # type: ignore
except Exception:  # pragma: no cover
    mplcursors = None  # noqa: N816

# SciPy for fsolve (only needed for the SHG efficiency demo)
try:
    from scipy.optimize import fsolve  # type: ignore
except Exception:
    fsolve = None

# -----------------------------
# Constants & helpers
# -----------------------------
C0 = 299_792_458.0
PI = math.pi

SI_PREFIX = {
    -24: "y", -21: "z", -18: "a", -15: "f", -12: "p", -9: "n", -6: "µ", -3: "m",
      0: "", 3: "k", 6: "M", 9: "G", 12: "T", 15: "P", 18: "E", 21: "Z", 24: "Y",
}

def si(x: float, unit: str = "", prec: int = 3) -> str:
    if not math.isfinite(x) or x == 0:
        return f"{x:.{prec}g} {unit}".strip()
    exp = int(math.floor(math.log10(abs(x)) // 3 * 3))
    exp = max(-24, min(24, exp))
    return f"{x/10**exp:.{prec}g} {SI_PREFIX[exp]}{unit}".strip()

# -----------------------------
# ABCD helpers
# -----------------------------

def _mirror_matrix(R):
    if R == 0 or math.isinf(R):
        c = 0.0
    else:
        c = 2.0/R
    return np.array([[1.0, 0.0], [c, 1.0]])


def _propagate(L):
    return np.array([[1.0, L], [0.0, 1.0]])


def _ref_index(n):
    return np.array([[1.0, 0.0], [0.0, n]])


# -----------------------------
# Gaussian mode + q at useful planes
# -----------------------------

def q_parameter(lam: float, R1: float, R2: float, d: float, L: float, n: float, n_sub: float) -> Dict[str, complex]:
    """Eigenmode for hemilithic cavity and q-parameters at key planes.
    Layout: [M1]-free(d)-[crystal L, n]-[M2]
    Sign: concave toward cavity is negative radius.

    Returns keys (when stable):
      stable, b,
      q_cav (reference inside near M1),
      q_after_M1 (external, after outcoupling through M1 substrate),
      q_after_M2 (external, after outcoupling through M2 substrate),
      q_waist (waist plane),
      wL, wR, w0, R1_eff, R2_eff
    """
    # Round-trip matrix (reference right next to M1, *inside* cavity)
    M_m1 = _mirror_matrix(R1)
    M_m2 = _mirror_matrix(R2)
    M_free = _propagate(d)
    M_prop = _propagate(L)

    # Index transforms (inside crystal effective 1/n, back to free space n)
    M_in  = np.array([[1.0, 0.0], [0.0, 1.0/n]])
    M_out = np.array([[1.0, 0.0], [0.0, n]])

    # Right and left half-cavity from the inside reference near M1
    Mright = M_m2 @ M_prop @ M_in @ M_free
    Mleft  = M_m1 @ M_free @ M_out @ M_prop
    Mrt = Mleft @ Mright

    A, B, C, D = Mrt[0,0], Mrt[0,1], Mrt[1,0], Mrt[1,1]
    b = 0.5*(A + D)
    if abs(b) >= 1:
        return dict(stable=False, b=b)

    root = math.sqrt(max(0.0, 1 - b*b))
    if B < 0:
        q_cav = 1 / (0.5*(D - A)/B + 1j * root / B)
    else:
        q_cav = 1 / (0.5*(D - A)/B - 1j * root / B)

    # Beam sizes at the mirror surfaces (inside)
    invq = 1.0/q_cav
    wL = math.sqrt(lam/PI / (np.imag(-invq)))
    R1_eff = math.inf if abs(np.real(invq)) < 1e-18 else 1.0/np.real(invq)

    Mr = Mright
    q_at_M2_inside = (Mr[0,0]*q_cav + Mr[0,1])/(Mr[1,0]*q_cav + Mr[1,1])
    invqR = 1.0/q_at_M2_inside
    wR = math.sqrt(lam/(n*PI) / (np.imag(-invqR)))
    R2_eff = math.inf if abs(np.real(invqR)) < 1e-18 else 1.0/np.real(invqR)

    # External q after outcoupling through M1 (include substrate n_sub and curvature at interface)
    Msph_M1 = np.array([[1.0, 0.0], [((1-n_sub)/(n_sub*R1)) if (not math.isinf(R1) and R1 != 0) else 0.0, 1.0/n_sub]])
    M_exit_M1 = _ref_index(n_sub)
    Mpad = _propagate(0.010)  # 10 mm air spacer for a meaningful external plane
    chain_M1 = M_exit_M1 @ Mpad @ Msph_M1 @ M_free @ M_out @ M_prop @ Mright
    q_after_M1 = (chain_M1[0,0]*q_cav + chain_M1[0,1])/(chain_M1[1,0]*q_cav + chain_M1[1,1])

    # External q after outcoupling through M2 (mirror on crystal side)
    # We mirror the construction: go to M2 from ref, then through curvature + substrate, then pad
    # For generality, assume same substrate index on M2 side (n_sub). Adjust as needed.
    Msph_M2 = np.array([[1.0, 0.0], [((1-n_sub)/(n_sub*R2)) if (not math.isinf(R2) and R2 != 0) else 0.0, 1.0/n_sub]])
    chain_to_M2_inside = Mr  # from ref to inside surface of M2
    chain_M2 = _ref_index(n)  # start with crystal index to surface
    chain_M2 = Msph_M2 @ chain_M2  # interface M2 to substrate
    chain_M2 = _ref_index(n_sub) @ chain_M2  # into substrate
    chain_M2 = Mpad @ chain_M2  # pad to external plane
    # Full chain from ref at M1 to external plane after M2:
    chain_M2_full = chain_M2 @ chain_to_M2_inside
    q_after_M2 = (chain_M2_full[0,0]*q_cav + chain_M2_full[0,1])/(chain_M2_full[1,0]*q_cav + chain_M2_full[1,1])

    # Waist plane: shift by -Re(q)
    z_shift = -np.real(q_cav)
    Mshift = _propagate(z_shift)
    q_waist = (Mshift[0,0]*q_cav + Mshift[0,1])/(Mshift[1,0]*q_cav + Mshift[1,1])
    w0 = math.sqrt(lam/PI / (np.imag(-1.0/q_waist)))

    return dict(
        stable=True, b=b,
        q_cav=q_cav,
        q_after_M1=q_after_M1,
        q_after_M2=q_after_M2,
        q_waist=q_waist,
        wL=wL, wR=wR, w0=w0, R1_eff=R1_eff, R2_eff=R2_eff,
    )


# -----------------------------
# Cavity utility functions
# -----------------------------

def finesse_from_r(r1: float, r2: float) -> float:
    reff = abs(r1*r2)
    if reff >= 1:
        return float("inf")
    return PI * math.sqrt(reff) / (1 - reff)


def airy_spectrum(f, r1, r2, FSR, F):
    if F <= 0 or not math.isfinite(F):
        return np.zeros_like(f)
    contrast = (1-r1**2)*(1-r2**2)/((1-r1*r2)**2)
    return 100*contrast / (1 + (2/PI*F*np.sin(PI*f/FSR))**2)


def threshold_mW(ENL, R1p, R2p, R1s, R2s, Lp=0.0, Ls=0.0):
    T_p1 = 1 - R1p; T_p2 = 1 - R2p
    T_s1 = 1 - R1s; T_s2 = 1 - R2s
    return ((T_p1+T_p2+Lp)**2 * (T_s1+T_s2+Ls)**2) / (16*ENL*T_p1) * 1e3


def ENL_nielsen(d_eff, L, lam_s, n_s, n_p, h_val, alpha=0.0):
    EPS0 = 8.854e-12
    return (16 * PI**2 * d_eff**2 * L * h_val * np.exp(-alpha*L)) / (EPS0 * lam_s**3 * C0 * n_s * n_p)


def h_focus_numeric(sigma, xi, alpha, mu, N=20000):
    lower = -xi * (1 - mu)
    upper =  xi * (1 + mu)
    if upper <= lower or xi == 0:
        return 1.0
    tau = np.linspace(lower, upper, N)
    integrand = (np.cos(sigma*tau) + tau*np.sin(sigma*tau))/(1+tau**2)
    val = np.trapz(integrand, tau)
    return np.exp(-mu*alpha*xi) / (4*xi) * (val**2)

# -----------------------------
# GUI
# -----------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Hemilithic Cavity Designer — Desktop")
        self.geometry("1920x1080")
        self._build()
        self._recalc()

    def _build(self):
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        left = ttk.Frame(self, padding=10)
        left.grid(row=0, column=0, sticky="nsw")
        right = ttk.Frame(self, padding=10)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(4, weight=1)
        right.columnconfigure(0, weight=1)

        # ---- Parameters panel ----
        ttk.Label(left, text="Parameters", font=("Segoe UI", 12, "bold")).grid(row=0, column=0, sticky="w", pady=(0,6))
        nb = ttk.Notebook(left)
        nb.grid(row=1, column=0, sticky="nsew")

        self.vars = {}
        def v(name, val):
            var = tk.DoubleVar(value=val); self.vars[name]=var; return var

        # Defaults
        v("lam_p_nm", 775.0); v("lam_s_nm", 1550.0)
        v("n_p", 1.7497); v("n_s", 1.7282)
        v("n_sub_p", 1.4538); v("n_sub_s", 1.4440)
        v("L_mm", 10.0); v("d_mm", 24.5)
        v("R1_mm", -30.0); v("R2_mm", -12.0)
        v("R1p", 0.975); v("R2p", 0.9995); v("R1s", 0.80); v("R2s", 0.9995)
        v("Lp", 0.0); v("Ls", 0.0); v("d_eff_pmV", 9.5)

        # Nonlinear params (for SHG demo)
        v("NL_R1", 0.8); v("NL_R2", 0.999)
        v("NL_F_NL", 0.0022); v("NL_E_NL", 0.0022)
        v("NL_gamma_cap", 0.002)  # small gamma
        v("NL_Gamma", 0.1*0.0022 + 0.0022)  # matches user's Γ = 0.1*E_NL + E_NL
        v("NL_Pmin_mW", 0.1); v("NL_Pmax_mW", 20.0); v("NL_Npts", 100)

        # --- tabs ---
        tabG = ttk.Frame(nb); nb.add(tabG, text="General")
        row=0
        def add_spin(frame, text, key, from_, to, inc, unit=""):
            nonlocal row
            ttk.Label(frame, text=text).grid(row=row, column=0, sticky="w")
            sp = ttk.Spinbox(frame, textvariable=self.vars[key], from_=from_, to=to, increment=inc, width=10)
            sp.grid(row=row, column=1, sticky="w", padx=4)
            if unit: ttk.Label(frame, text=unit).grid(row=row, column=2, sticky="w")
            sp.bind("<Return>", lambda e: self._recalc())
            sp.bind("<FocusOut>", lambda e: self._recalc())
            row += 1
        add_spin(tabG, "Pump wavelength", "lam_p_nm", 300, 3000, 1, "nm")
        add_spin(tabG, "Signal wavelength", "lam_s_nm", 300, 5000, 1, "nm")
        add_spin(tabG, "n (pump)", "n_p", 1.0, 3.0, 0.0001)
        add_spin(tabG, "n (signal)", "n_s", 1.0, 3.0, 0.0001)
        add_spin(tabG, "Substrate n (pump)", "n_sub_p", 1.0, 2.0, 0.0001)
        add_spin(tabG, "Substrate n (signal)", "n_sub_s", 1.0, 2.0, 0.0001)
        add_spin(tabG, "Crystal length L", "L_mm", 0.0, 200.0, 0.01, "mm")
        add_spin(tabG, "Free-space gap d", "d_mm", 0.0, 500.0, 0.01, "mm")
        add_spin(tabG, "ROC left R1 (neg=concave)", "R1_mm", -1e6, 1e6, 0.1, "mm")
        add_spin(tabG, "ROC right R2 (neg=concave)", "R2_mm", -1e6, 1e6, 0.1, "mm")

        tabR = ttk.Frame(nb); nb.add(tabR, text="Reflectivity & Loss")
        row=0
        add_spin(tabR, "R1 pump", "R1p", 0.0, 0.99999, 0.0001)
        add_spin(tabR, "R2 pump", "R2p", 0.0, 0.99999, 0.0001)
        add_spin(tabR, "R1 signal", "R1s", 0.0, 0.99999, 0.0001)
        add_spin(tabR, "R2 signal", "R2s", 0.0, 0.99999, 0.0001)
        add_spin(tabR, "L_p (RT loss)", "Lp", 0.0, 0.1, 0.0001)
        add_spin(tabR, "L_s (RT loss)", "Ls", 0.0, 0.1, 0.0001)
        add_spin(tabR, "d_eff", "d_eff_pmV", 0.0, 40.0, 0.1, "pm/V")

        tabNL = ttk.Frame(nb); nb.add(tabNL, text="Nonlinear (SHG demo)")
        row=0
        add_spin(tabNL, "R1 (NL)", "NL_R1", 0.0, 0.99999, 0.0001)
        add_spin(tabNL, "R2 (NL)", "NL_R2", 0.0, 0.99999, 0.0001)
        add_spin(tabNL, "F_NL", "NL_F_NL", 0.0, 10.0, 1e-4)
        add_spin(tabNL, "E_NL", "NL_E_NL", 0.0, 10.0, 1e-4)
        add_spin(tabNL, "Gamma (Γ)", "NL_Gamma", 0.0, 10.0, 1e-4)
        add_spin(tabNL, "gamma (γ)", "NL_gamma_cap", 0.0, 10.0, 1e-4)
        add_spin(tabNL, "P_min", "NL_Pmin_mW", 0.0, 1e6, 0.1, "mW")
        add_spin(tabNL, "P_max", "NL_Pmax_mW", 0.0, 1e6, 0.1, "mW")
        add_spin(tabNL, "# points", "NL_Npts", 10, 10000, 1)

        ttk.Button(left, text="Update", command=self._recalc).grid(row=2, column=0, pady=8, sticky="ew")

        # ---- Performance panel ----
        header = ttk.Label(right, text="Performance", font=("Segoe UI", 12, "bold"))
        header.grid(row=0, column=0, sticky="w")

        perf = ttk.Frame(right)
        perf.grid(row=1, column=0, sticky="ew", pady=(6,6))
        for i in range(4):
            perf.columnconfigure(i, weight=1)

        self.lbl = {}

        def metric(frame, r, c, title, key):
            box = ttk.LabelFrame(frame, text=title); box.grid(row=r, column=c, padx=4, pady=4, sticky="ew")
            lbl = ttk.Label(box, text="—", font=("Segoe UI", 10, "bold")); lbl.pack(anchor="center", padx=6, pady=6)
            self.lbl[key] = lbl

        # Top line
        metric(perf, 0,0, "FSR (pump)", "FSR_p")
        metric(perf, 0,1, "FSR (signal)", "FSR_s")
        metric(perf, 0,2, "Finesse (pump)", "F_p")
        metric(perf, 0,3, "Finesse (signal)", "F_s")
        # Second line
        metric(perf, 1,0, "Linewidth (pump)", "LW_p")
        metric(perf, 1,1, "Linewidth (signal)", "LW_s")
        metric(perf, 1,2, "Peak Transmission (pump)", "TX_p")
        metric(perf, 1,3, "Peak Transmission (signal)", "TX_s")

        # Mode blocks
        self.mode_frame = ttk.Frame(right)
        self.mode_frame.grid(row=2, column=0, sticky="nsew", pady=(10,4))
        self.mode_frame.columnconfigure(0, weight=1)

        # Plot — transmission spectra + Save button
        plot_box = ttk.LabelFrame(right, text="Transmission spectra")
        plot_box.grid(row=3, column=0, sticky="nsew")
        plot_box.rowconfigure(0, weight=1)
        plot_box.columnconfigure(0, weight=1)

        self.fig, (self.ax1, self.ax2) = plt.subplots(1,2, figsize=(9.8,3.2))
        self.fig.tight_layout(pad=3)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_box)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        btn_row = ttk.Frame(plot_box)
        btn_row.grid(row=1, column=0, sticky="e", pady=4)
        ttk.Button(btn_row, text="Save spectra…", command=lambda: self._save_fig(self.fig, "spectra.png")).pack(side=tk.RIGHT)

        # Extra analyses section (plots appear only after button press)
        extra = ttk.LabelFrame(right, text="Extra analyses")
        extra.grid(row=4, column=0, sticky="ew", pady=(8,0))
        for i in range(8): extra.columnconfigure(i, weight=1)

        # Range controls for d-scan
        self.var_dmin = tk.DoubleVar(value=max(0.0, self.vars['d_mm'].get()-10.0))
        self.var_dmax = tk.DoubleVar(value=self.vars['d_mm'].get()+10.0)
        self.var_Nscan = tk.IntVar(value=500)
        ttk.Label(extra, text="d min (mm)").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(extra, from_=0.0, to=1e6, increment=0.1, textvariable=self.var_dmin, width=8).grid(row=0, column=1, sticky="w")
        ttk.Label(extra, text="d max (mm)").grid(row=0, column=2, sticky="w")
        ttk.Spinbox(extra, from_=0.0, to=1e6, increment=0.1, textvariable=self.var_dmax, width=8).grid(row=0, column=3, sticky="w")
        ttk.Label(extra, text="# points").grid(row=0, column=4, sticky="e")
        ttk.Spinbox(extra, from_=50, to=5000, increment=50, textvariable=self.var_Nscan, width=6).grid(row=0, column=5, sticky="w")

        # Buttons (threshold & stability)
        self.btn_show_thr = ttk.Button(extra, text="Show threshold vs d", command=self._plot_threshold_vs_d)
        self.btn_show_thr.grid(row=1, column=0, columnspan=2, sticky="w", pady=4)
        self.btn_save_thr = ttk.Button(extra, text="Save threshold plot…", command=lambda: self._save_fig(self.fig_thr, "threshold_vs_d.png"))
        self.btn_save_thr.grid(row=1, column=2, sticky="w", pady=4)
        self.btn_save_thr.state(["disabled"])  # disabled until plotted

        self.btn_show_stab = ttk.Button(extra, text="Show stability vs d", command=self._plot_stability_vs_d)
        self.btn_show_stab.grid(row=1, column=3, columnspan=2, sticky="w", pady=4)
        self.btn_save_stab = ttk.Button(extra, text="Save stability plot…", command=lambda: self._save_fig(self.fig_stab, "stability_vs_d.png"))
        self.btn_save_stab.grid(row=1, column=5, sticky="e", pady=4)
        self.btn_save_stab.state(["disabled"])  # disabled until plotted

        # New: SHG efficiency demo buttons
        self.btn_show_shg = ttk.Button(extra, text="Show SHG efficiency vs Pin", command=self._plot_shg_efficiency)
        self.btn_show_shg.grid(row=2, column=0, columnspan=2, sticky="w", pady=4)
        self.btn_save_shg_eff = ttk.Button(extra, text="Save efficiency plot…", command=lambda: self._save_fig(self.fig_shg_eff, "shg_efficiency.png"))
        self.btn_save_shg_eff.grid(row=2, column=2, sticky="w", pady=4)
        self.btn_save_shg_p = ttk.Button(extra, text="Save SH power plot…", command=lambda: self._save_fig(self.fig_shg_p, "shg_power.png"))
        self.btn_save_shg_p.grid(row=2, column=3, sticky="w", pady=4)
        self.btn_save_shg_eff.state(["disabled"]); self.btn_save_shg_p.state(["disabled"])  # enabled after plotting

        # Placeholders for optional canvases (created on demand)
        self.fig_thr = None; self.canvas_thr = None
        self.fig_stab = None; self.canvas_stab = None
        self.fig_shg_eff = None; self.canvas_shg_eff = None
        self.fig_shg_p = None; self.canvas_shg_p = None

        # Status
        self.status = ttk.Label(self, text="Ready", anchor="w")
        self.status.grid(row=5, column=0, columnspan=2, sticky="ew")

    # ------------------------- utils -------------------------
    def _save_fig(self, fig, default_name: str):
        if fig is None:
            messagebox.showwarning("Nothing to save", "You need to generate the plot first.")
            return
        fname = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG","*.png"),("PDF","*.pdf"),("SVG","*.svg")], initialfile=default_name)
        if fname:
            fig.savefig(fname, dpi=200, bbox_inches="tight")
            self.status.config(text=f"Saved: {fname}")

    # ------------------------- mode blocks -------------------
    def _mode_block(self, parent, title, data):
        box = ttk.LabelFrame(parent, text=title)
        box.grid(sticky="ew", padx=4, pady=4)
        if not data.get("stable", False):
            ttk.Label(box, text=f"Unstable (b={data['b']:.3f})", foreground="#b00020").pack(anchor="w", padx=8, pady=6)
            return
        def line(txt): ttk.Label(box, text=txt).pack(anchor="w", padx=8)
        b = data['b']
        wL, wR, w0 = data['wL'], data['wR'], data['w0']
        qM1, qM2 = data['q_after_M1'], data['q_after_M2']
        qW = data['q_waist']
        line(f"b = {b:.3f}")
        line(f"w @ left = {si(wL,'m')}    w @ right = {si(wR,'m')}    w0 = {si(w0,'m')}")
        line(f"q after mirror 1:   Re={si(np.real(qM1),'m')}  Im={si(np.imag(qM1),'m')}")
        line(f"q after mirror 2:   Re={si(np.real(qM2),'m')}  Im={si(np.imag(qM2),'m')}")
        line(f"q @ waist plane:    Re={si(np.real(qW),'m')}  Im={si(np.imag(qW),'m')}")

    # ------------------------- recompute ---------------------
    def _recalc(self):
        try:
            lam_p = self.vars["lam_p_nm"].get()*1e-9
            lam_s = self.vars["lam_s_nm"].get()*1e-9
            n_p   = self.vars["n_p"].get()
            n_s   = self.vars["n_s"].get()
            nsp   = self.vars["n_sub_p"].get()
            nss   = self.vars["n_sub_s"].get()
            L     = self.vars["L_mm"].get()*1e-3
            d     = self.vars["d_mm"].get()*1e-3
            R1    = self.vars["R1_mm"].get()*1e-3
            R2    = self.vars["R2_mm"].get()*1e-3
            R1p   = self.vars["R1p"].get(); R2p = self.vars["R2p"].get()
            R1s   = self.vars["R1s"].get(); R2s = self.vars["R2s"].get()
            Lp    = self.vars["Lp"].get();  Ls  = self.vars["Ls"].get()
            d_eff = self.vars["d_eff_pmV"].get()*1e-12

            r1p, r2p = math.sqrt(max(R1p,0.0)), math.sqrt(max(R2p,0.0))
            r1s, r2s = math.sqrt(max(R1s,0.0)), math.sqrt(max(R2s,0.0))

            # FSRs and finesse
            FSR_p = C0 / (2*(n_p*L + d))
            FSR_s = C0 / (2*(n_s*L + d))
            F_p = finesse_from_r(r1p, r2p)
            F_s = finesse_from_r(r1s, r2s)
            LW_p = (2 * FSR_p / PI) * math.asin(PI / (2*F_p)) if F_p>0 and math.isfinite(F_p) else float('nan')
            LW_s = (2 * FSR_s / PI) * math.asin(PI / (2*F_s)) if F_s>0 and math.isfinite(F_s) else float('nan')

            # Modes
            res_p = q_parameter(lam_p, R1, R2, d, L, n_p, nsp)
            res_s = q_parameter(lam_s, R1, R2, d, L, n_s, nss)

            # Boyd–Kleinman-style focusing & threshold (simple)
            if res_p.get("stable", False):
                zR = np.imag(res_p["q_cav"])  # Rayleigh range of pump inside
                xi = L/(2*abs(zR)) if zR!=0 else 0.0
                mu = 0.0
                h_val = h_focus_numeric(0.0, xi, 0.0, mu)
                ENL = ENL_nielsen(d_eff, L, lam_s, n_s, n_p, h_val)
                Pth = threshold_mW(ENL, R1p, R2p, R1s, R2s, Lp, Ls)
            else:
                ENL = 0.0; Pth = float('nan')

            # Update metrics (robust to missing widgets)
            if "FSR_p" in self.lbl: self.lbl["FSR_p"].config(text=si(FSR_p, "Hz"))
            if "FSR_s" in self.lbl: self.lbl["FSR_s"].config(text=si(FSR_s, "Hz"))
            if "F_p" in self.lbl: self.lbl["F_p"].config(text=f"{F_p:.2f}")
            if "F_s" in self.lbl: self.lbl["F_s"].config(text=f"{F_s:.2f}")
            if "LW_p" in self.lbl: self.lbl["LW_p"].config(text=si(LW_p, "Hz"))
            if "LW_s" in self.lbl: self.lbl["LW_s"].config(text=si(LW_s, "Hz"))
            TXp = 100*(1-r1p**2)*(1-r2p**2)/((1-r1p*r2p)**2)
            TXs = 100*(1-r1s**2)*(1-r2s**2)/((1-r1s*r2s)**2)
            if "TX_p" in self.lbl: self.lbl["TX_p"].config(text=f"{TXp:.2f} %")
            if "TX_s" in self.lbl: self.lbl["TX_s"].config(text=f"{TXs:.2f} %")

            # Mode blocks refresh
            for w in self.mode_frame.winfo_children():
                w.destroy()
            self._mode_block(self.mode_frame, "Pump mode", res_p)
            self._mode_block(self.mode_frame, "Signal mode", res_s)

            # Spectra plots
            self.ax1.clear(); self.ax2.clear()
            npts = 20_000
            f0p, f0s = C0/lam_p, C0/lam_s
            fp = np.linspace(f0p-4*FSR_p, f0p+4*FSR_p, npts)
            fs = np.linspace(f0s-4*FSR_s, f0s+4*FSR_s, npts)
            Ip = airy_spectrum(fp, r1p, r2p, FSR_p, F_p)
            Is = airy_spectrum(fs, r1s, r2s, FSR_s, F_s)
            self.ax1.plot((fp-f0p)*1e-9, Ip)
            self.ax1.set_title("Pump")
            self.ax1.set_xlabel("Δf (GHz)"); self.ax1.set_ylabel("Transmission (%)"); self.ax1.grid(True)
            self.ax2.plot((fs-f0s)*1e-9, Is)
            self.ax2.set_title("Signal")
            self.ax2.set_xlabel("Δf (GHz)"); self.ax2.set_ylabel("Transmission (%)"); self.ax2.grid(True)
            self.fig.tight_layout(pad=3)
            self.canvas.draw_idle()

            self.status.config(text=f"Ready — OPO threshold ≈ {Pth:.2f} mW")
        except Exception as e:
            self.status.config(text=f"Error: {e}")

    # ------------------------- extra plots -------------------
    def _scan_d_values(self):
        dmin = min(self.var_dmin.get(), self.var_dmax.get())*1e-3
        dmax = max(self.var_dmin.get(), self.var_dmax.get())*1e-3
        N = int(self.var_Nscan.get())
        return np.linspace(dmin, dmax, N)

    def _collect_common(self):
        return dict(
            lam_p=self.vars["lam_p_nm"].get()*1e-9,
            lam_s=self.vars["lam_s_nm"].get()*1e-9,
            n_p=self.vars["n_p"].get(), n_s=self.vars["n_s"].get(),
            nsp=self.vars["n_sub_p"].get(), nss=self.vars["n_sub_s"].get(),
            L=self.vars["L_mm"].get()*1e-3,
            R1=self.vars["R1_mm"].get()*1e-3,
            R2=self.vars["R2_mm"].get()*1e-3,
            R1p=self.vars["R1p"].get(), R2p=self.vars["R2p"].get(),
            R1s=self.vars["R1s"].get(), R2s=self.vars["R2s"].get(),
            Lp=self.vars["Lp"].get(), Ls=self.vars["Ls"].get(),
            d_eff=self.vars["d_eff_pmV"].get()*1e-12,
        )

    def _plot_threshold_vs_d(self):
        try:
            k = self._collect_common()
            d_vals = self._scan_d_values()
            P = []
            for d in d_vals:
                res_p = q_parameter(k['lam_p'], k['R1'], k['R2'], d, k['L'], k['n_p'], k['nsp'])
                if res_p.get('stable', False):
                    zR = np.imag(res_p['q_cav'])
                    xi = k['L']/(2*abs(zR)) if zR!=0 else 0.0
                    h_val = h_focus_numeric(0.0, xi, 0.0, 0.0)
                    ENL = ENL_nielsen(k['d_eff'], k['L'], k['lam_s'], k['n_s'], k['n_p'], h_val)
                    Pth = threshold_mW(ENL, k['R1p'], k['R2p'], k['R1s'], k['R2s'], k['Lp'], k['Ls'])
                    P.append(Pth)
                else:
                    P.append(np.nan)

            # Create or update figure
            if self.fig_thr is None:
                self.fig_thr, self.ax_thr = plt.subplots(figsize=(7.5,3.2))
                win = tk.Toplevel(self); win.title("Threshold vs d")
                canvas = FigureCanvasTkAgg(self.fig_thr, master=win)
                canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
                self.canvas_thr = canvas
            else:
                self.ax_thr.clear()

            self.ax_thr.plot(1e3*d_vals, P)
            self.ax_thr.set_xlabel('d (mm)'); self.ax_thr.set_ylabel('Threshold P (mW)')
            self.ax_thr.set_title('OPO threshold vs free-space gap d')
            self.ax_thr.grid(True)
            self.fig_thr.tight_layout(pad=2)
            self.canvas_thr.draw_idle()
            self.btn_save_thr.state(["!disabled"])  # enable save
            if mplcursors:
                mplcursors.cursor(self.ax_thr)
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _plot_stability_vs_d(self):
        try:
            k = self._collect_common()
            d_vals = self._scan_d_values()
            b_p, b_s = [], []
            for d in d_vals:
                rp = q_parameter(k['lam_p'], k['R1'], k['R2'], d, k['L'], k['n_p'], k['nsp'])
                rs = q_parameter(k['lam_s'], k['R1'], k['R2'], d, k['L'], k['n_s'], k['nss'])
                b_p.append(rp.get('b', np.nan))
                b_s.append(rs.get('b', np.nan))

            if self.fig_stab is None:
                self.fig_stab, self.ax_stab = plt.subplots(figsize=(7.5,3.2))
                win = tk.Toplevel(self); win.title("Stability vs d")
                canvas = FigureCanvasTkAgg(self.fig_stab, master=win)
                canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
                self.canvas_stab = canvas
            else:
                self.ax_stab.clear()

            self.ax_stab.plot(1e3*d_vals, b_p, label='pump b(d)')
            self.ax_stab.plot(1e3*d_vals, b_s, label='signal b(d)')
            self.ax_stab.axhline(1, color='r', ls='--'); self.ax_stab.axhline(-1, color='r', ls='--')
            self.ax_stab.set_xlabel('d (mm)'); self.ax_stab.set_ylabel('b')
            self.ax_stab.set_title('Stability parameter vs free-space gap d (|b|<1 stable)')
            self.ax_stab.grid(True); self.ax_stab.legend()
            self.fig_stab.tight_layout(pad=2)
            self.canvas_stab.draw_idle()
            self.btn_save_stab.state(["!disabled"])  # enable save
            if mplcursors:
                mplcursors.cursor(self.ax_stab)
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _plot_shg_efficiency(self):
        if fsolve is None:
            messagebox.showerror("SciPy required", "This feature needs SciPy. Please install it:\n\npip install scipy")
            return
        try:
            R1 = float(self.vars['NL_R1'].get()); R2 = float(self.vars['NL_R2'].get())
            F_NL = float(self.vars['NL_F_NL'].get()); E_NL = float(self.vars['NL_E_NL'].get())
            Gamma = float(self.vars['NL_Gamma'].get()); gamma = float(self.vars['NL_gamma_cap'].get())
            Pmin = float(self.vars['NL_Pmin_mW'].get())*1e-3
            Pmax = float(self.vars['NL_Pmax_mW'].get())*1e-3
            N = int(self.vars['NL_Npts'].get())
            powers = np.linspace(Pmin, Pmax, N)
            solutions=[]; shg_powers=[]
            eta_guess = 0.1
            for P_w_in in powers:
                def equation(eta):
                    term1 = 4 * (1 - R1) * np.sqrt(F_NL * P_w_in)
                    term2 = np.sqrt(eta) * (2 - np.sqrt(R1 * R2) * (2 - Gamma * np.sqrt(eta * P_w_in / E_NL) - gamma))
                    return term1 - term2**2
                eta_solution = fsolve(equation, eta_guess)[0]
                # clamp to [0,1] for sanity
                eta_solution = float(np.clip(eta_solution, 0.0, 1.0))
                shg_p = eta_solution*P_w_in
                shg_powers.append(shg_p)
                solutions.append(eta_solution)

            solutions = np.array(solutions)
            shg_powers = np.array(shg_powers)

            # Efficiency plot
            if self.fig_shg_eff is None:
                self.fig_shg_eff, self.ax_shg_eff = plt.subplots(figsize=(7.5,3.2))
                win1 = tk.Toplevel(self); win1.title("SHG conversion efficiency vs input power")
                canvas1 = FigureCanvasTkAgg(self.fig_shg_eff, master=win1)
                canvas1.get_tk_widget().pack(fill=tk.BOTH, expand=True)
                self.canvas_shg_eff = canvas1
            else:
                self.ax_shg_eff.clear()

            self.ax_shg_eff.plot(powers*1e3, solutions*100.0, 'b-', linewidth=2)
            self.ax_shg_eff.set_xlabel("1550 Power (mW)", fontsize=11)
            self.ax_shg_eff.set_ylabel("Conversion efficiency (%)", fontsize=11)
            self.ax_shg_eff.set_title("Conversion efficiency", fontsize=12)
            self.ax_shg_eff.grid(True)
            self.fig_shg_eff.tight_layout(pad=2)
            self.canvas_shg_eff.draw_idle()
            if mplcursors:
                mplcursors.cursor(self.ax_shg_eff)

            # SH power plot
            if self.fig_shg_p is None:
                self.fig_shg_p, self.ax_shg_p = plt.subplots(figsize=(7.5,3.2))
                win2 = tk.Toplevel(self); win2.title("SHG output power vs input power")
                canvas2 = FigureCanvasTkAgg(self.fig_shg_p, master=win2)
                canvas2.get_tk_widget().pack(fill=tk.BOTH, expand=True)
                self.canvas_shg_p = canvas2
            else:
                self.ax_shg_p.clear()

            self.ax_shg_p.plot(powers*1e3, shg_powers*1e3, 'b-', linewidth=2)
            self.ax_shg_p.set_xlabel("1550 Power (mW)", fontsize=11)
            self.ax_shg_p.set_ylabel("775 Power (mW)", fontsize=11)
            self.ax_shg_p.set_title("SHG output power", fontsize=12)
            self.ax_shg_p.grid(True)
            self.fig_shg_p.tight_layout(pad=2)
            self.canvas_shg_p.draw_idle()
            if mplcursors:
                mplcursors.cursor(self.ax_shg_p)

            # Enable save buttons
            self.btn_save_shg_eff.state(["!disabled"]) 
            self.btn_save_shg_p.state(["!disabled"]) 
        except Exception as e:
            messagebox.showerror("Error", str(e))


if __name__ == "__main__":
    App().mainloop()
