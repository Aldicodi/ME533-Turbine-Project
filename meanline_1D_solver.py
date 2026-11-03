import math
import cantera as ct

# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------
# Working fluid - air
gas = ct.Solution('air.yaml')  # or 'h2air.yaml', etc.
gas.TP = 1850.0, 20e5          # Set temperature [K] and pressure [Pa]

cp = gas.cp                    # Specific heat at constant pressure [J/(kg*K)]
h = gas.enthalpy_mass          # Enthalpy [J/kg]
gamma = gas.cp / gas.cv
R = 287.0

# Inlet
T01 = 1850 # K
P01 = 20e5 # Pa
m_dot = 30 # m/s
alpha1 = 0.0

# Cooling
P_cool = 21e5 # Pa
T_cool = 750 # K

# Turbine
tip_clearance_rotor = 0.01
T_metal_max = 1250 # K
omega_max = 500 # m/s
rpm_max = omega_max * R
AN2 = 3.2e7 # m2 rpm2


TOL = 1e-5                 # [kg/s] tolerance on |m2 - m3|
MAX_ITER = 100

k = (gamma - 1.0) / gamma  # isentropic exponent (gamma-1)/gamma

# ----------------------------------------------------------------------------
# Station 1
# ----------------------------------------------------------------------------
def cooling_effectiveness(T_gas, T_metal, T_cool=T_cool):
    epsilon = (T_gas - T_metal) / (T_gas - T_cool)
    return epsilon

def solve_stage(P2):
    """Evaluate stations 2 and 3 for a guessed P2 [Pa]. Returns dict of results."""
    d = {}
    P3 = P01 / P01_P3
    a2r = math.radians(alpha2)
    b3r = math.radians(beta3)

    # ------------------------------ Station 2 -------------------------------
    R2 = 0.5 * (D_tip_s + D_hub_s) / 2.0
    U2 = omega * R2
    P2_is = P2
    r = 1.0 - (1.0 - (P2 / P01) ** k) / (1.0 - (P3 / P01) ** k)   # degree of reaction

    # No work extraction through stator
    T02 = T02_is = T01
    P02_is = P01

    T2_is = T02 * (P2_is / P02_is) ** k
    V2_is = math.sqrt(2.0 * cp * (T02 - T2_is))
    V2 = math.sqrt(V2_is ** 2 * (1.0 - xi_stator))
    T2 = T02 - V2 ** 2 / (2.0 * cp)
    P02 = P2 * (T02 / T2) ** (1.0 / k)

    # Velocity triangle
    W2 = math.sqrt((V2 * math.cos(a2r)) ** 2 + (V2 * math.sin(a2r) - U2) ** 2)
    a2 = math.sqrt(gamma * R * T2)
    M2 = V2 / a2
    M2R = W2 / a2
    beta2 = math.acos(V2 / W2 * math.cos(a2r))

    T02R = T2 + W2 ** 2 / (2.0 * cp)
    P02R = P2 * (T02R / T2) ** (1.0 / k)

    # Isentropic-state totals (same triangle construction with isentropic speed)
    W2_is = math.sqrt((V2_is * math.cos(a2r)) ** 2 + (V2_is * math.sin(a2r) - U2) ** 2)
    T02R_is = T2_is + W2_is ** 2 / (2.0 * cp)
    P02R_is = P2_is * (T02R_is / T2_is) ** (1.0 / k)

    rho2 = P2 / (R * T2)
    A2 = math.pi / 4.0 * (D_tip_s ** 2 - D_hub_s ** 2)
    m2 = rho2 * A2 * V2 * math.cos(a2r)

    # ------------------------------ Station 3 -------------------------------
    R3 = 0.5 * (D_tip_r + D_hub_r) / 2.0
    U3 = omega * R3
    P3_is = P3

    # Conservation of rothalpy
    T03R = T02R - (U2 ** 2 - U3 ** 2) / (2.0 * cp)

    T3_is = T2 * (P3_is / P2) ** k
    T03R_is = T03R
    W3_is = math.sqrt(2.0 * cp * (T03R_is - T3_is))
    W3 = math.sqrt(W3_is ** 2 * (1.0 - xi_rotor))
    T3 = T03R - W3 ** 2 / (2.0 * cp)
    P03R = P3 * (T03R / T3) ** (1.0 / k)
    P03R_is = P3_is * (T03R_is / T3_is) ** (1.0 / k)

    # Velocity triangle
    V3 = math.sqrt((W3 * math.cos(b3r)) ** 2 + (W3 * math.sin(b3r) - U3) ** 2)
    a3 = math.sqrt(gamma * R * T3)
    M3 = V3 / a3
    M3R = W3 / a3
    alpha3 = math.acos(W3 / V3 * math.cos(b3r))

    T03 = T3 + V3 ** 2 / (2.0 * cp)
    P03 = P3 * (T03 / T3) ** (1.0 / k)

    # Isentropic-state absolute total (triangle with isentropic relative speed)
    V3_is = math.sqrt((W3_is * math.cos(b3r)) ** 2 + (W3_is * math.sin(b3r) - U3) ** 2)
    T03_is = T3_is + V3_is ** 2 / (2.0 * cp)
    P03_is = P3_is * (T03_is / T3_is) ** (1.0 / k)

    rho3 = P3 / (R * T3)
    A3 = math.pi / 4.0 * (D_tip_r ** 2 - D_hub_r ** 2)
    m3 = rho3 * A3 * V3 * math.cos(alpha3)

    d.update(dict(
        r=r, P2=P2, P3=P3,rho2=rho2, rho3=rho3, m2=m2, m3=m3,
        R2=R2, R3=R3, A2=A2, A3=A3,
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
    ))
    return d


def mass_flow_error(P2):
    s = solve_stage(P2)
    return s["m2"] - s["m3"]


# ----------------------------------------------------------------------------
# Bisection on P2  (P3 < P2 < P01)
# ----------------------------------------------------------------------------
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


def print_table(s):
    bar = 1e5
    rows = [
        ("Chosen P2 [bar] / P3 [bar]", s["P2"] / bar, s["P3"] / bar, "{:.4f}"),
        ("Degree of reaction r [-]", s["r"], None, "{:.4f}"),
        None,
        ("T  static [K]", s["T2"], s["T3"], "{:.2f}"),
        ("T  total isentropic, abs [K]", s["T02_is"], s["T03_is"], "{:.2f}"),
        ("T  total isentropic, rel [K]", s["T02R_is"], s["T03R_is"], "{:.2f}"),
        ("T  total, abs [K]", s["T02"], s["T03"], "{:.2f}"),
        ("T  total, rel [K]", s["T02R"], s["T03R"], "{:.2f}"),
        None,
        ("P  static [bar]", s["P2"] / bar, s["P3"] / bar, "{:.4f}"),
        ("P  total isentropic, abs [bar]", s["P02_is"] / bar, s["P03_is"] / bar, "{:.4f}"),
        ("P  total isentropic, rel [bar]", s["P02R_is"] / bar, s["P03R_is"] / bar, "{:.4f}"),
        ("P  total, abs [bar]", s["P02"] / bar, s["P03"] / bar, "{:.4f}"),
        ("P  total, rel [bar]", s["P02R"] / bar, s["P03R"] / bar, "{:.4f}"),
        None,
        ("u [m/s]", s["U2"], s["U3"], "{:.2f}"),
        ("v [m/s]", s["V2"], s["V3"], "{:.2f}"),
        ("w [m/s]", s["W2"], s["W3"], "{:.2f}"),
        ("Mach, abs [-]", s["M2"], s["M3"], "{:.4f}"),
        ("Mach, rel [-]", s["M2R"], s["M3R"], "{:.4f}"),
        ("alpha [deg]", s["alpha2"], s["alpha3"], "{:.2f}"),
        ("beta [deg]", s["beta2"], s["beta3"], "{:.2f}"),
    ]
    w0, w1 = 34, 14
    line = "-" * (w0 + 2 * w1 + 4)
    print(line)
    print(f"{'':<{w0}}  {'Station 2':>{w1}}  {'Station 3':>{w1}}")
    print(line)
    for row in rows:
        if row is None:
            print(line)
            continue
        name, v2, v3, fmt = row
        c2 = fmt.format(v2) if v2 is not None else "-"
        c3 = fmt.format(v3) if v3 is not None else "-"
        print(f"{name:<{w0}}  {c2:>{w1}}  {c3:>{w1}}")
    print(line)


if __name__ == "__main__":
    P3 = P01 / P01_P3
    # Bracket slightly inside (P3, P01) to avoid the degenerate end points
    P2_low, P2_high = P3 * (1 + 1e-6), P01 * (1 - 1e-6)

    P2_sol, err, n_iter = bisection(mass_flow_error, P2_low, P2_high)
    sol = solve_stage(P2_sol)

    print(f"Bisection converged in {n_iter} iterations")
    print(f"m_dot_2 = {sol['m2']:.5f} kg/s, m_dot_3 = {sol['m3']:.5f} kg/s, "
          f"|error| = {abs(err):.2e} kg/s\n")
    print_table(sol)
