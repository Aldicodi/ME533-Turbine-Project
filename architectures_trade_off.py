import math
import cantera as ct
import numpy as np

# ----------------------------------------------------------------------------
# Inputs & Boundary Conditions
# ----------------------------------------------------------------------------
T01 = 1850.0          # [K] total temperature at turbine inlet
P01 = 20e5            # [Pa] total pressure at turbine inlet
mdot_core = 30.0      # [kg/s] core mass flow rate
alpha1 = 0.0          # [deg] inlet flow angle (axial flow)

P01_P3 = 4.1
P3 = P01 / P01_P3     # [Pa] turbine exit static pressure
u_mean_max = 500.0    # [m/s] maximum allowable mean blade speed
AN2_max = 3.2e7       # [m^2 rpm^2] structural limit constraint

T_cool = 750.0        # [K] coolant supply total temperature
P_cool = 21e5         # [Pa] coolant supply total pressure
T_metal_max = 1250.0  # [K] maximum allowable blade/vane metal temperature

gas = ct.Solution('air.yaml')
R_air = 287.05        # [J/(kg*K)] specific gas constant

# ----------------------------------------------------------------------------
# Helper Functions
# ----------------------------------------------------------------------------
def air_properties(T, P):
    """Evaluate cp, gamma, and R for air at given T [K] and P [Pa] using Cantera."""
    gas.TP = T, P
    cp = gas.cp_mass                   # [J/(kg*K)]
    gamma = gas.cp_mass / gas.cv_mass  # [-]
    return cp, gamma

def cooling_effectiveness(T_gas, T_metal=T_metal_max, T_cool=T_cool):
    """Calculate required cooling effectiveness epsilon [-]."""
    return (T_gas - T_metal) / (T_gas - T_cool)

def estimate_coolant_fraction(epsilon):
    """Estimate coolant mass flow fraction per row based on required effectiveness."""
    if epsilon <= 0.0:
        return 0.0
    return 0.045 * (epsilon / (1.0 - epsilon))

# ----------------------------------------------------------------------------
# Architectural Trade-Off Analysis Solver (Iterative Loop Implementation)
# ----------------------------------------------------------------------------
def analyze_architectures(u_mean=480.0, Mach_axial=0.3):
    """
    Evaluates turbine architectures iteratively via a unified loop.
    """
    cp_inlet, gamma_inlet = air_properties(T01, P01)
    k_inlet = (gamma_inlet - 1.0) / gamma_inlet

    # Overall ideal expansion across turbine total-to-static ratio
    T03_is = T01 * (P3 / P01) ** k_inlet
    dh_ideal_total = cp_inlet * (T01 - T03_is)  # [J/kg]

    V_a1 = Mach_axial * math.sqrt(gamma_inlet * R_air * T01)
    phi_base = V_a1 / u_mean

    # Define architecture configurations for loop execution
    configs = {
        "Single-Stage": {
            "n_stages": 1,
            "n_rows": 2,
            "eta_ts": 0.875,
            "rel_weight": 1.0,
            "rel_length": 1.0,
            "transonic_risk": "High (supersonic vane exit & rotor exit)",
            "mech_complexity": "Low",
            # Inlet temperatures for each consecutive row
            "row_inlet_temps": [T01, T01 - u_mean**2 / (2 * cp_inlet)],
            "phi_multipliers": [1.0]
        },
        "Two-Stage Conventional": {
            "n_stages": 2,
            "n_rows": 4,
            "eta_ts": 0.910,
            "rel_weight": 1.85,
            "rel_length": 1.70,
            "transonic_risk": "Low / Moderate",
            "mech_complexity": "Moderate",
            # Consecutive row inlet temperatures accounting for 2-stage drop (~150 K drops)
            "row_inlet_temps": [1850.0, 1650.0, 1500.0, 1350.0],
            "phi_multipliers": [1.0, 1.05]
        },
        "Two-Stage Counter-Rotating": {
            "n_stages": 2,
            "n_rows": 3,
            "eta_ts": 0.895,
            "rel_weight": 1.50,
            "rel_length": 1.40,
            "transonic_risk": "Moderate / High",
            "mech_complexity": "Extremely High (coaxial differential shafts, high-T seal limits)",
            # 3 rows total (1 stator, 2 counter-rotating rotors)
            "row_inlet_temps": [1850.0, 1650.0, 1400.0],
            "phi_multipliers": [1.0, 1.10]
        }
    }

    results = {}

    # Unified For Loop across all defined architectures
    for name, cfg in configs.items():
        eta_ts = cfg["eta_ts"]
        dh_actual = eta_ts * dh_ideal_total
        dh_stage = dh_actual / cfg["n_stages"]
        
        # Calculate stage metrics
        psi_per_stage = [dh_stage / (u_mean ** 2)] * cfg["n_stages"]
        phi_per_stage = [phi_base * m for m in cfg["phi_multipliers"]]

        # Evaluate cooling across all rows dynamically
        total_coolant = 0.0
        for T_row_gas in cfg["row_inlet_temps"]:
            eps = cooling_effectiveness(T_row_gas)
            total_coolant += estimate_coolant_fraction(eps)
            print(f"{name} - Row Inlet Temp: {T_row_gas:.1f} K, Required Cooling Effectiveness: {eps:.3f}, Estimated Coolant Fraction: {estimate_coolant_fraction(eps)*100:.5f}")

        results[name] = dict(
            n_stages=cfg["n_stages"],
            n_rows=cfg["n_rows"],
            eta_ts=eta_ts,
            dh_total=dh_actual / 1e3,              # [kJ/kg]
            psi_per_stage=psi_per_stage,
            phi_per_stage=phi_per_stage,
            coolant_percent=total_coolant * 100,   # [%]
            rel_weight=cfg["rel_weight"],
            rel_length=cfg["rel_length"],
            transonic_risk=cfg["transonic_risk"],
            mech_complexity=cfg["mech_complexity"]
        )

    return results

# ----------------------------------------------------------------------------
# Output Formatting Table
# ----------------------------------------------------------------------------
def print_tradeoff_table(results):
    w0, w1 = 36, 24
    line = "-" * (w0 + 3 * w1 + 6)
    print(line)
    print(f"{'Metric / Parameter':<{w0}}  {'Single-Stage':^{w1}}  {'2-Stage Conventional':^{w1}}  {'2-Stage Counter-Rotate':^{w1}}")
    print(line)

    rows = [
        ("Number of Blade Rows [-]", lambda d: f"{d['n_rows']}"),
        ("Est. Total-to-Static Efficiency [-]", lambda d: f"{d['eta_ts']:.3f}"),
        ("Total Specific Work Out [kJ/kg]", lambda d: f"{d['dh_total']:.2f}"),
        ("Stage Loading Coeff. psi [-]", lambda d: ", ".join([f"{p:.2f}" for p in d['psi_per_stage']])),
        ("Flow Coefficient phi [-]", lambda d: ", ".join([f"{p:.2f}" for p in d['phi_per_stage']])),
        ("Est. Total Coolant Bleed [% mdot]", lambda d: f"{d['coolant_percent']:.2f}%"),
        ("Relative Module Weight [-]", lambda d: f"{d['rel_weight']:.2f} x"),
        ("Relative Axial Length [-]", lambda d: f"{d['rel_length']:.2f} x"),
        ("Transonic Aerodynamic Risk", lambda d: d['transonic_risk']),
        ("Mechanical & Structural Complexity", lambda d: d['mech_complexity']),
    ]

    for name, extractor in rows:
        keys = ["Single-Stage", "Two-Stage Conventional", "Two-Stage Counter-Rotating"]
        vals = [extractor(results[k]) for k in keys]
        print(f"{name:<{w0}}  {vals[0]:^{w1}}  {vals[1]:^{w1}}  {vals[2]:^{w1}}")
    print(line)


if __name__ == "__main__":
    results = analyze_architectures(u_mean=480.0, Mach_axial=0.35)
    print_tradeoff_table(results)