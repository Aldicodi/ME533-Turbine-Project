"""
Turbine stage (stator + rotor) with explicit core mass flow and cooling inputs.
Annulus dimensions are dynamically scaled to satisfy continuity for the given mdot.
Mixing of cooling flow is incorporated into total temperatures and rothalpy.
"""
import math
import cantera as ct


# TODO: Recalculate gas properties to static quantities (now calculated from total, which is a no no)
# AND recalculate them at each station

# ----------------------------------------------------------------------------
# Inputs & Boundary Conditions
# ----------------------------------------------------------------------------
P01 = 20e5                 # [Pa]  (20 bar)
T01 = 1850.0               # [K]
P01_P3 = 4.1               # [-]
P3 = P01 / P01_P3
rpm = 22000.0              # [RPM]

gas = ct.Solution('air.yaml')
gas.TP = T01, P01
gamma = gas.cp_mass / gas.cv_mass
cp = gas.cp_mass
R = 287.05
k = (gamma - 1.0) / gamma  # isentropic exponent (gamma-1)/gamma

# Mass Flow Inputs [kg/s]
m_cool_stator = 0.054 * 30        # Coolant injected at stator row
m_cool_rotor = 0.046 * 30         # Coolant injected at rotor row
mdot_core = 30.0 - m_cool_stator - m_cool_rotor           # Core mainstream mass flow rate
T_cool = 750.0             # [K] Coolant supply total temperature

# Base Geometry Templates (will be scaled to match mdot)        stator    rotor
r_mean_s, r_mean_r = 0.25, 0.26            # [m] mean radius
S = 30 / 85                          # [-] hub-to-tip ratio
h_s, h_r = S * r_mean_s, S * r_mean_r                    # [m] blade height
D_hub_base_s, D_hub_base_r = 2 * r_mean_s - h_s, 2 * r_mean_r - h_r            # [m]
D_tip_base_s, D_tip_base_r = 2 * r_mean_s + h_s, 2 * r_mean_r + h_r            # [m]

alpha1 = 0.0                             # [deg] stator inlet (axial)
alpha2 = 75.0                            # [deg] stator exit flow angle
beta3 = -65.0                            # [deg] rotor exit relative flow angle
a2r = math.radians(alpha2)
b3r = math.radians(beta3)
xi_stator = 3 / 100.0                  # [-] kinetic energy loss coeff., stator
xi_rotor = 7 / 100.0                   # [-] kinetic energy loss coeff., rotor

TOL = 1e-5                 # [kg/s] tolerance on residual check
MAX_ITER = 100

omega = rpm * 2.0 * math.pi / 60.0          # [rad/s]


def solve_stage(P2):
    """
    Evaluates stations 2 and 3 for a guessed P2 [Pa] given fixed mdot inputs.
    Scales annulus areas to satisfy stator and rotor mass flow targets.
    """
    d = {}

    # Target mass flows at each station accounting for cooling injection
    mdot_2_target = mdot_core + m_cool_stator
    mdot_3_target = mdot_core + m_cool_stator + m_cool_rotor

    # ------------------------------ Station 2 -------------------------------
    # Initial property evaluation at stator exit
    P2_is = P2
    r = 1.0 - (1.0 - (P2 / P01) ** k) / (1.0 - (P3 / P01) ** k)   # degree of reaction

    # Stator Total Temperature with cooling mixing effect
    # Energy balance: mdot_core*cp*T01 + m_cool*cp*T_cool = mdot_2*cp*T02
    T02 = (mdot_core * T01 + m_cool_stator * T_cool) / mdot_2_target
    T02_is = T02
    P02_is = P01

    T2_is = T02 * (P2_is / P02_is) ** k
    V2_is = math.sqrt(2.0 * cp * (T02 - T2_is))
    V2 = math.sqrt(V2_is ** 2 * (1.0 - xi_stator))
    T2 = T02 - V2 ** 2 / (2.0 * cp)
    P02 = P2 * (T02 / T2) ** (1.0 / k)

    # Base Area & Scaling to match mdot_2_target
    rho2 = P2 / (R * T2)
    A2_base = math.pi / 4.0 * (D_tip_base_s ** 2 - D_hub_base_s ** 2)
    m2_unscaled = rho2 * A2_base * V2 * math.cos(a2r)
    
    # Scale factor for stator annulus to match input mass flow exactly
    scale_s = mdot_2_target / m2_unscaled
    D_hub_s = math.sqrt(D_tip_base_s**2 - scale_s * (D_tip_base_s**2 - D_hub_base_s**2)) # Approximate radial scaling or scale diameters uniformly:
    # Simpler uniform radial scaling factor for diameters:
    rad_scale_s = math.sqrt(scale_s)
    D_hub_s = D_hub_base_s * rad_scale_s
    D_tip_s = D_tip_base_s * rad_scale_s
    A2 = math.pi / 4.0 * (D_tip_s ** 2 - D_hub_s ** 2)
    
    R2 = 0.5 * (D_tip_s + D_hub_s) / 2.0
    U2 = omega * R2

    # Velocity triangle at Station 2
    W2 = math.sqrt((V2 * math.cos(a2r)) ** 2 + (V2 * math.sin(a2r) - U2) ** 2)
    a2 = math.sqrt(gamma * R * T2)
    M2 = V2 / a2
    M2R = W2 / a2
    beta2 = math.atan2(V2*math.sin(alpha2) - U2, V2*math.cos(alpha2))

    T02R = T2 + W2 ** 2 / (2.0 * cp)
    P02R = P2 * (T02R / T2) ** (1.0 / k)

    # Isentropic-state totals
    W2_is = math.sqrt((V2_is * math.cos(a2r)) ** 2 + (V2_is * math.sin(a2r) - U2) ** 2)
    T02R_is = T2_is + W2_is ** 2 / (2.0 * cp)
    P02R_is = P2_is * (T02R_is / T2_is) ** (1.0 / k)

    # ------------------------------ Station 3 -------------------------------
    P3_is = P3

    # Rotor inlet relative total temperature mixed with rotor coolant
    T02R_mixed = (mdot_2_target * T02R + m_cool_rotor * T_cool) / mdot_3_target

    # Conservation of rothalpy with mixed state
    # U2 and U3 depend on radii; let's establish Station 3 scaled diameters first or estimate U3
    rad_scale_r = rad_scale_s  # Maintain similar hub-to-tip ratio initially
    D_hub_r = D_hub_base_r * rad_scale_r
    D_tip_r = D_tip_base_r * rad_scale_r
    R3 = 0.5 * (D_tip_r + D_hub_r) / 2.0
    U3 = omega * R3

    T03R = T02R_mixed - (U2 ** 2 - U3 ** 2) / (2.0 * cp)

    T3_is = T2 * (P3_is / P2) ** k
    T03R_is = T03R
    W3_is = math.sqrt(2.0 * cp * (T03R_is - T3_is))
    W3 = math.sqrt(W3_is ** 2 * (1.0 - xi_rotor))
    T3 = T03R - W3 ** 2 / (2.0 * cp)
    P03R = P3 * (T03R / T3) ** (1.0 / k)
    P03R_is = P3_is * (T03R_is / T3_is) ** (1.0 / k)

    # Velocity triangle at Station 3
    Vx3 = W3 * math.cos(math.radians(beta3))
    Wt3 = W3 * math.sin(math.radians(beta3))
    Vt3 = Wt3 + U3
    V3 = math.hypot(Vx3, Vt3)
    alpha3 = math.atan2(Vt3, Vx3)

    a3 = math.sqrt(gamma * R * T3)
    M3 = V3 / a3
    M3R = W3 / a3

    T03 = T3 + V3 ** 2 / (2.0 * cp)
    P03 = P3 * (T03 / T3) ** (1.0 / k)

    # Check rotor mass flow and scale rotor area precisely to match mdot_3_target
    rho3 = P3 / (R * T3)
    A3_base = math.pi / 4.0 * (D_tip_base_r ** 2 - D_hub_base_r ** 2)
    m3_unscaled = rho3 * A3_base * V3 * math.cos(alpha3)
    scale_r = mdot_3_target / m3_unscaled
    rad_scale_r = math.sqrt(scale_r)
    D_hub_r = D_hub_base_r * rad_scale_r
    D_tip_r = D_tip_base_r * rad_scale_r
    A3 = math.pi / 4.0 * (D_tip_r ** 2 - D_hub_r ** 2)

    # Isentropic-state absolute total
    V3_is = math.sqrt((W3_is * math.cos(b3r)) ** 2 + (W3_is * math.sin(b3r) - U3) ** 2)
    T03_is = T3_is + V3_is ** 2 / (2.0 * cp)
    P03_is = P3_is * (T03_is / T3_is) ** (1.0 / k)

    H_in = (mdot_core * cp * T01) + (m_cool_stator * cp * T_cool) + (m_cool_rotor * cp * T_cool)
    H_out = mdot_3_target * cp * T03
    W_dot_shaft = H_in - H_out
    work_per_core_kg = W_dot_shaft / mdot_core
    work_per_total_kg = W_dot_shaft / mdot_3_target

    d.update(dict(
        r=r, P2=P2, P3=P3, rho2=rho2, rho3=rho3, 
        m2=mdot_2_target, m3=mdot_3_target,
        R2=R2, R3=R3, A2=A2, A3=A3,
        D_hub_s=D_hub_s, D_tip_s=D_tip_s, D_hub_r=D_hub_r, D_tip_r=D_tip_r,
        # temperatures
        T2=T2, T3=T3, T2_is=T2_is, T3_is=T3_is,
        T02_is=T02_is, T03_is=T03_is, T02R_is=T02R_is, T03R_is=T03R_is,
        T02=T02, T03=T03, T02R=T02R, T03R=T03R,
        # pressures
        P2_is=P2_is, P3_is=P3_is,
        P02_is=P02_is, P03_is=P03_is, P02R_is=P02R_is, P03R_is=P03R_is,
        P02=P02, P03=P03, P02R=P02R, P03R=P03R,
        # velocity triangles
        U2=U2, U3=U3, V2=V2, V3=V3, W2=W2, W3=W3,
        M2=M2, M3=M3, M2R=M2R, M3R=M3R,
        alpha2=math.degrees(a2r), alpha3=math.degrees(alpha3),
        beta2=math.degrees(beta2), beta3=beta3,
        W_dot_shaft=W_dot_shaft,
        work_per_core_kg=work_per_core_kg,
        work_per_total_kg=work_per_total_kg
    ))
    return d


def stage_residual(P2):
    """
    With fixed core and cooling mass flows explicitly satisfied via area scaling,
    we can use this function to iterate P2 until specific thermodynamic or 
    matching criteria are met (or kept as a placeholder matching loop).
    """
    s = solve_stage(P2)
    # Since area scales to match mdot exactly, residual can target a specific 
    # exit condition or pressure ratio check. For demo, we return 0 or pressure constraint.
    return 0.0


def bisection(f, a, b, tol=TOL, max_iter=MAX_ITER):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(f"No sign change in [{a/1e5:.3f}, {b/1e5:.3f}] bar: "
                         f"f(a)={fa:.4f}, f(b)={fb:.4f}")
    for i in range(1, max_iter + 1):
        c = 0.5 * (a + b)
        fc = f(c)
        if abs(fc) <= tol:
            return c, fc, i
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return c, fc, max_iter


if __name__ == "__main__":
    P3 = P01 / P01_P3
    # Evaluate stage performance directly for a chosen stator exit static pressure P2
    P2_guess = 0.5 * (P01 + P3)
    sol = solve_stage(P2_guess)

    print(f"--- Turbine Stage Performance with Core mdot = {mdot_core} kg/s ---")
    print(f"Stator Coolant Flow: {m_cool_stator} kg/s | Rotor Coolant Flow: {m_cool_rotor} kg/s")
    print(f"Station 2 Mass Flow (Core + Stator Cool): {sol['m2']:.3f} kg/s")
    print(f"Station 3 Mass Flow (Total): {sol['m3']:.3f} kg/s")
    print(f"Scaled Stator Annulus Area A2: {sol['A2']:.4f} m^2 (Hub: {sol['D_hub_s']:.3f}m, Tip: {sol['D_tip_s']:.3f}m)")
    print(f"Scaled Rotor Annulus Area A3:  {sol['A3']:.4f} m^2 (Hub: {sol['D_hub_r']:.3f}m, Tip: {sol['D_tip_r']:.3f}m)")
    print(f"Mixed Stator Exit Total Temp T02: {sol['T02']:.2f} K")
    print(f"Net Shaft Power Output:          {sol['W_dot_shaft'] / 1e6:.2f} MW")
    print(f"Specific Work (per kg of core):  {sol['work_per_core_kg'] / 1e3:.2f} kJ/kg")
    print(f"Specific Work (per kg of total): {sol['work_per_total_kg'] / 1e3:.2f} kJ/kg")