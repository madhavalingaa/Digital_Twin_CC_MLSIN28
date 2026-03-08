"""
CARBONMIND DIGITAL TWIN — Phase 1
==================================
Synthetic DWSIM-style Data Generator
Simulates an MEA-based CO2 absorber/stripper loop under parametric sweeps.
In a real deployment, this is replaced by live DWSIM exports or OPC UA feeds.

Run:  python phase1_generate_data.py
Output: data/plant_simulation.csv
"""

import numpy as np
import pandas as pd
import os

os.makedirs("data", exist_ok=True)

np.random.seed(42)
N = 2000  # number of simulation points

# ── Physical constants for MEA system ──────────────────────────────────────
R         = 8.314        # J/mol·K
MEA_MW    = 61.08        # g/mol
CO2_MW    = 44.01        # g/mol
H_RXN     = 85000        # J/mol  (heat of absorption for CO2-MEA)
CP_SOLVENT = 3800        # J/kg·K (specific heat of 30% MEA)

# ── Input parameter ranges (matches DWSIM parametric sweep) ────────────────
flue_temp_range     = np.random.uniform(40,  80,  N)   # °C  — inlet gas temp
mea_conc_range      = np.random.uniform(25,  40,  N)   # wt% MEA concentration
lg_ratio_range      = np.random.uniform(2.5, 5.5, N)   # L/G liquid-to-gas ratio
flue_co2_range      = np.random.uniform(12,  16,  N)   # mol% CO2 in flue gas
reboiler_T_range    = np.random.uniform(110, 125, N)   # °C  — stripper reboiler temp
solvent_flow_range  = np.random.uniform(12,  25,  N)   # L/s  lean MEA flow

# ── Derived physics-based outputs ──────────────────────────────────────────
def compute_capture_rate(flue_T, mea_c, lg, co2_pct, reb_T):
    """
    Simplified Kremser-equation-based CO2 absorption model.
    Capture efficiency increases with L/G ratio and MEA concentration,
    decreases at higher flue gas temperatures.
    """
    base = 0.88
    effect_mea   = 0.003  * (mea_c - 30)       # +0.3% per wt% above 30
    effect_lg    = 0.025  * (lg - 3.5)          # +2.5% per unit L/G above 3.5
    effect_temp  = -0.002 * (flue_T - 55)       # -0.2% per °C above 55
    effect_co2   = -0.005 * (co2_pct - 14)      # higher CO2 harder to capture
    rate = base + effect_mea + effect_lg + effect_temp + effect_co2
    return np.clip(rate + np.random.normal(0, 0.005, len(flue_T)), 0.80, 0.975)

def compute_reboiler_duty(lg, mea_c, reb_T, capture):
    """
    Simplified reboiler duty model (GJ/tonne CO2).
    Increases with L/G ratio (more solvent to heat),
    decreases with higher MEA concentration (richer loading).
    Minimum at optimal operating point.
    """
    base = 3.6
    lg_penalty     = 0.22  * (lg - 3.5)          # excess solvent costs energy
    mea_benefit    = -0.04 * (mea_c - 30)         # higher MEA = less solvent needed
    temp_penalty   = 0.015 * (reb_T - 118)        # over-stripping wastes energy
    capture_cost   = 1.2   * np.maximum(0, capture - 0.92)  # pushing capture >92% is costly
    duty = base + lg_penalty + mea_benefit + temp_penalty + capture_cost
    return np.clip(duty + np.random.normal(0, 0.05, len(lg)), 3.0, 5.5)

def compute_absorber_temps(flue_T, co2_pct, capture):
    """Temperature bulge profile at absorber bottom (°C)."""
    return flue_T - 5 + co2_pct * 0.8 + capture * 10 + np.random.normal(0, 0.5, len(flue_T))

def compute_pressure_drop(lg, capture):
    """Absorber column pressure drop (kPa). Rises sharply near flooding."""
    dp = 0.5 + 0.12 * lg + 0.3 * np.maximum(0, lg - 4.5)**2
    return np.clip(dp + np.random.normal(0, 0.02, len(lg)), 0.3, 3.5)

def compute_co2_loading(mea_c, capture, lg):
    """Rich solvent CO2 loading (mol CO2/mol MEA)."""
    return np.clip(0.35 + 0.025*(mea_c/30)*capture + 0.01*lg + np.random.normal(0,0.005,len(mea_c)), 0.3, 0.55)

# ── Run all calculations ───────────────────────────────────────────────────
print("Generating synthetic DWSIM plant data...")

capture_rate  = compute_capture_rate(flue_temp_range, mea_conc_range, lg_ratio_range, flue_co2_range, reboiler_T_range)
reboiler_duty = compute_reboiler_duty(lg_ratio_range, mea_conc_range, reboiler_T_range, capture_rate)
abs_temp      = compute_absorber_temps(flue_temp_range, flue_co2_range, capture_rate)
pressure_drop = compute_pressure_drop(lg_ratio_range, capture_rate)
co2_loading   = compute_co2_loading(mea_conc_range, capture_rate, lg_ratio_range)
steam_flow    = reboiler_duty * 3.2 + np.random.normal(0, 0.1, N)     # t/h
mea_degradation = np.clip(0.01 + 0.002*(reboiler_T_range-115) + np.random.normal(0,0.002,N), 0, 0.15)

# ── Build DataFrame ────────────────────────────────────────────────────────
df = pd.DataFrame({
    # INPUTS (features for PINN)
    "flue_gas_temp_C":     flue_temp_range.round(2),
    "mea_concentration_wt": mea_conc_range.round(2),
    "lg_ratio":            lg_ratio_range.round(3),
    "flue_co2_mol_pct":    flue_co2_range.round(2),
    "reboiler_temp_C":     reboiler_T_range.round(2),
    "solvent_flow_Ls":     solvent_flow_range.round(2),
    # OUTPUTS (targets / sensor readings)
    "capture_rate":        capture_rate.round(4),
    "reboiler_duty_GJt":   reboiler_duty.round(4),
    "absorber_temp_C":     abs_temp.round(2),
    "pressure_drop_kPa":   pressure_drop.round(4),
    "co2_loading":         co2_loading.round(4),
    "steam_flow_th":       steam_flow.round(2),
    "mea_degradation":     mea_degradation.round(4),
})

df.to_csv("data/plant_simulation.csv", index=False)
print(f"✓ Saved {N} rows → data/plant_simulation.csv")
print(f"\nDataset summary:")
print(df[["capture_rate","reboiler_duty_GJt","pressure_drop_kPa","co2_loading"]].describe().round(3))

# ── Also create a 200-row "live stream" test file ──────────────────────────
live_df = df.sample(200, random_state=7).reset_index(drop=True)
live_df.to_csv("data/live_stream.csv", index=False)
print(f"\n✓ Saved 200-row live stream → data/live_stream.csv")
