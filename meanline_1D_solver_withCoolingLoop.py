import math
import cantera as ct

# ---------------- Gas model (Cantera, air) ----------------
_gas = ct.Solution('air.yaml')
R_AIR = 287.05   # [J/kg/K]


def get_air_props(T, P):
    _gas.TP = T, P
    cp = _gas.cp_mass
    gamma = cp / _gas.cv_mass
    k = (gamma - 1.0) / gamma
    return gamma, cp, k


def mix_total_temperature(m_a, T_a, m_b, T_b, P):
    # Enthalpy-based mixing (handles cp varying with T)
    _gas.TP = T_a, P
    h_a = _gas.enthalpy_mass
    _gas.TP = T_b, P
    h_b = _gas.enthalpy_mass
    _gas.HP = (m_a * h_a + m_b * h_b) / (m_a + m_b), P
    return _gas.T


def stagnation_state(T, P, V, n_iter=5):
    # Total T and P of a static state (T, P) moving at speed V; cp, k at the mean temperature
    T0 = T + V ** 2 / (2.0 * get_air_props(T, P)[1])
    for _ in range(n_iter):
        _, cp_m, k_m = get_air_props(0.5 * (T + T0), P)
        T0 = T + V ** 2 / (2.0 * cp_m)
    return T0, P * (T0 / T) ** (1.0 / k_m)


def bisection(f, a, b, tol=1e-5, max_iter=100):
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


def cooling_fraction(Tg, Tm=1250.0, Tc=750.0, eta=0.7, eps_f=0.4, K=1.0):
    """
    Coolant mass fraction for a blade row = K * W, with
      e0 = (Tg - Tm) / (Tg - Tc)
      W  = (e0 - (1 - eta)*eps_f - e0*eps_f*eta) / (eta*(1 - e0))
    Tg = total temperature of the gas entering the row (relative frame for the rotor).
    K converts W to a mass fraction (K = St_g * A_blade/A_flow * cpg/cpc, ~0.045).
    Returns 0 if the row needs no cooling (Tg <= Tm or W < 0).
    """
    if Tg <= Tm:
        return 0.0
    e0 = (Tg - Tm) / (Tg - Tc)
    W = (e0 - (1.0 - eta) * eps_f - e0 * eps_f * eta) / (eta * (1.0 - e0))
    return K * max(W, 0.0)


def meanline_1D(
    # --- Boundary Conditions ---
    T01 = 1850.0,                  # [K] Turbine inlet total temperature
    P01 = 20e5,                    # [Pa] Turbine inlet total pressure
    P01_P3 = 4.1,                  # [-] Total-to-static pressure ratio
    mdot = 30.0,                   # [kg/s] Main flow at vane inlet (target, checked against result)
    rpm = 18000.0,                 # [RPM] Rotational speed
    V1 = 0,                        # [m/s] Initial velocity assumed coming out of the combustor

    # --- Geometry [m] (stator exit = station 2, rotor exit = station 3) ---
    r_hub_2 = 0.2230,
    r_tip_2 = 0.2823,
    r_hub_3 = None,                # defaults to station 2 values
    r_tip_3 = None,

    # --- Flow angles & losses ---
    alpha2 = 75.0,                 # [deg] Stator exit absolute flow angle
    beta3 = -65.0,                 # [deg] Rotor exit relative flow angle
    xi_stator = 3 / 100.0,         # [-] Kinetic energy loss coefficient, stator
    xi_rotor = 7 / 100.0,          # [-] Kinetic energy loss coefficient, rotor

    # --- Cooling (fractions of mdot, injected in addition to mdot) ---
    cool_frac_stator = 0.0385,
    cool_frac_rotor = 0.046,
    T_cool = 750.0,                # [K] Coolant total temperature
    P_cool = 21e5,                 # [Pa] Coolant total pressure
    m_cool_stator_kg = None,       # [kg/s] If given, overrides cool_frac_stator * mdot
    m_cool_rotor_kg = None,        # [kg/s] If given, overrides cool_frac_rotor * mdot

    # --- Numerics ---
    n_prop_iter = 5,               # [-] Mean-temperature property iterations
    TOL = 1e-5,                    # [kg/s] Tolerance on continuity residual
    MAX_ITER = 100,
    verbose = True
):
    """
    Single-stage meanline analysis (stator + rotor) following the HW1 procedure.
    Geometry is fixed; P2 is found by bisection so that continuity is satisfied
    between station 2 and station 3. The vane-inlet mass flow is a result, not an input.
    """
    if r_hub_3 is None:
        r_hub_3 = r_hub_2
    if r_tip_3 is None:
        r_tip_3 = r_tip_2

    # ---------------- Inputs to derived quantities ----------------
    P3 = P01 / P01_P3
    omega = rpm * 2.0 * math.pi / 60.0
    a2r = math.radians(alpha2)
    b3r = math.radians(beta3)

    m_cool_stator = cool_frac_stator * mdot if m_cool_stator_kg is None else m_cool_stator_kg
    m_cool_rotor = cool_frac_rotor * mdot if m_cool_rotor_kg is None else m_cool_rotor_kg

    A2 = math.pi * (r_tip_2 ** 2 - r_hub_2 ** 2)
    A3 = math.pi * (r_tip_3 ** 2 - r_hub_3 ** 2)
    R2 = 0.5 * (r_tip_2 + r_hub_2)
    R3 = 0.5 * (r_tip_3 + r_hub_3)
    U2 = omega * R2
    U3 = omega * R3

    # ---------------- Station 1 and stator coolant mixing ----------------
    T02 = mix_total_temperature(mdot, T01, m_cool_stator, T_cool, P01)
    T02_is = T02
    P02_is = P01

    def solve_stage(P2):
        d = {}

        # ---------------- Station 2 (stator exit) ----------------
        P2_is = P2
        T2 = T02 * (P2 / P02_is) ** get_air_props(T02, P01)[2]
        for _ in range(n_prop_iter):
            _, cp_m, k_m = get_air_props(0.5 * (T02 + T2), P2)
            T2_is = T02 * (P2_is / P02_is) ** k_m
            V2_is = math.sqrt(2.0 * cp_m * (T02 - T2_is))
            V2 = math.sqrt(V2_is ** 2 * (1.0 - xi_stator))
            T2 = T02 - V2 ** 2 / (2.0 * cp_m)
        P02 = P2 * (T02 / T2) ** (1.0 / k_m)

        # Velocity triangle
        W2 = math.sqrt((V2 * math.cos(a2r)) ** 2 + (V2 * math.sin(a2r) - U2) ** 2)
        gamma2 = get_air_props(T2, P2)[0]
        a2 = math.sqrt(gamma2 * R_AIR * T2)
        M2 = V2 / a2
        M2R = W2 / a2
        beta2 = math.atan2(V2 * math.sin(a2r) - U2, V2 * math.cos(a2r))

        T02R, P02R = stagnation_state(T2, P2, W2, n_prop_iter)

        # Isentropic-state totals
        W2_is = math.sqrt((V2_is * math.cos(a2r)) ** 2 + (V2_is * math.sin(a2r) - U2) ** 2)
        T02R_is, P02R_is = stagnation_state(T2_is, P2_is, W2_is, n_prop_iter)

        rho2 = P2 / (R_AIR * T2)
        m2 = rho2 * A2 * V2 * math.cos(a2r)

        # ---------------- Rotor coolant mixing ----------------
        T02R_mixed = mix_total_temperature(m2, T02R, m_cool_rotor, T_cool, P2)

        # ---------------- Station 3 (rotor exit) ----------------
        P3_is = P3
        T03R = T02R_mixed
        T3_is = T2 * (P3 / P2) ** get_air_props(T2, P2)[2]
        T3 = T3_is
        for _ in range(n_prop_iter):
            # Conservation of rothalpy
            _, cp_r, _ = get_air_props(0.5 * (T02R_mixed + T03R), P3)
            T03R = T02R_mixed - (U2 ** 2 - U3 ** 2) / (2.0 * cp_r)
            # Rotor expansion
            _, cp_e, k_e = get_air_props(0.5 * (T03R + T3), P3)
            _, _, k_is = get_air_props(0.5 * (T2 + T3_is), P3)
            T3_is = T2 * (P3_is / P2) ** k_is
            T03R_is = T03R
            W3_is = math.sqrt(2.0 * cp_e * (T03R_is - T3_is))
            W3 = math.sqrt(W3_is ** 2 * (1.0 - xi_rotor))
            T3 = T03R - W3 ** 2 / (2.0 * cp_e)
        _, P03R = stagnation_state(T3, P3, W3, n_prop_iter)
        _, P03R_is = stagnation_state(T3_is, P3_is, W3_is, n_prop_iter)

        # Velocity triangle
        Vx3 = W3 * math.cos(b3r)
        Wt3 = W3 * math.sin(b3r)
        Vt3 = Wt3 + U3
        V3 = math.hypot(Vx3, Vt3)
        alpha3 = math.atan2(Vt3, Vx3)

        gamma3 = get_air_props(T3, P3)[0]
        a3 = math.sqrt(gamma3 * R_AIR * T3)
        M3 = V3 / a3
        M3R = W3 / a3

        T03, P03 = stagnation_state(T3, P3, V3, n_prop_iter)

        # Isentropic-state absolute total
        V3_is = math.sqrt((W3_is * math.cos(b3r)) ** 2 + (W3_is * math.sin(b3r) - U3) ** 2)
        T03_is, P03_is = stagnation_state(T3_is, P3_is, V3_is, n_prop_iter)

        rho3 = P3 / (R_AIR * T3)
        m3 = rho3 * A3 * Vx3

        d.update(dict(
            P2=P2, P3=P3, rho2=rho2, rho3=rho3, m2=m2, m3=m3,
            # temperatures
            T2=T2, T3=T3, T2_is=T2_is, T3_is=T3_is,
            T02_is=T02_is, T03_is=T03_is, T02R_is=T02R_is, T03R_is=T03R_is,
            T02=T02, T03=T03, T02R=T02R, T03R=T03R, T02R_mixed=T02R_mixed,
            # pressures
            P2_is=P2_is, P3_is=P3_is,
            P02_is=P02_is, P03_is=P03_is, P02R_is=P02R_is, P03R_is=P03R_is,
            P02=P02, P03=P03, P02R=P02R, P03R=P03R,
            # velocity triangles
            V2=V2, V3=V3, W2=W2, W3=W3, Vx3=Vx3, Vt3=Vt3,
            M2=M2, M3=M3, M2R=M2R, M3R=M3R,
            alpha2=alpha2, alpha3=math.degrees(alpha3),
            beta2=math.degrees(beta2), beta3=beta3,
            gamma2=gamma2, gamma3=gamma3
        ))
        return d

    def continuity_residual(P2):
        try:
            s = solve_stage(P2)
        except ValueError:
            return 1e9   # P2 so close to P01 that stator flow vanishes and the rotor cannot expand
        return s["m3"] - s["m2"] - m_cool_rotor

    # ---------------- Bisection on P2 (P3 < P2 < P01) ----------------
    P2_low, P2_high = P3 * (1 + 1e-6), P01 * (1 - 1e-6)
    P2_sol, err, n_iter = bisection(continuity_residual, P2_low, P2_high, TOL, MAX_ITER)
    sol = solve_stage(P2_sol)

    # ---------------- Degree of reaction (one k for the whole stage expansion) ----------------
    k_stage = get_air_props(0.5 * (T01 + sol["T3"]), P3)[2]
    r = 1.0 - (1.0 - (P2_sol / P01) ** k_stage) / (1.0 - (P3 / P01) ** k_stage)

    # ---------------- Mass flow and work ----------------
    mdot_calc = sol["m2"] - m_cool_stator
    m_out = sol["m3"]
    _gas.TP = T01, P01
    h_main = _gas.enthalpy_mass
    _gas.TP = T_cool, P_cool
    h_cool = _gas.enthalpy_mass
    _gas.TP = sol["T03"], P3
    h_out = _gas.enthalpy_mass
    W_dot_shaft = mdot_calc * h_main + (m_cool_stator + m_cool_rotor) * h_cool - m_out * h_out
    w_specific = W_dot_shaft / m_out
    w_euler = U2 * sol["V2"] * math.sin(a2r) - U3 * sol["Vt3"]
    U_mean = 0.5 * (U2 + U3)
    psi = w_specific / U_mean ** 2
    phi = sol["Vx3"] / U3

    # ---------------- Efficiency -------------------
    gamma_avg = (sol["gamma2"] + sol["gamma3"])/2
    gpower = (gamma_avg - 1.0)/ gamma_avg 
    n_t2t = (sol["T02"] - sol["T03"]) / (sol["T02"] * (1.0 - (sol["P03"] / sol["P02"]) ** gpower))
    n_t2s = (sol["T02"] - sol["T03"]) / (sol["T02"] * (1.0 - (sol["P3"] / sol["P02"]) ** gpower))

    # ---------------- Package Critical Outputs ----------------
    sol.update(dict(
        reaction=r, P2_sol=P2_sol, n_iter=n_iter, err=err, k_stage=k_stage,
        U2=U2, U3=U3, A2=A2, A3=A3, R2=R2, R3=R3,
        mdot_calc=mdot_calc, mdot_target=mdot,
        m_cool_stator=m_cool_stator, m_cool_rotor=m_cool_rotor,
        W_dot_shaft=W_dot_shaft, w_specific=w_specific, w_euler=w_euler,
        psi=psi, phi=phi, T01=T01, P01=P01, omega=omega, R2h=r_hub_2, 
        R2t=r_tip_2, R3h=r_hub_3, R3t=r_tip_3, V1=V1
    ))

    # ---------------- Print Summary Report ----------------
    if verbose:
        bar = 1e5
        rows = [
            ("P static [bar]", sol["P2"] / bar, sol["P3"] / bar, "{:.4f}"),
            ("P total, abs [bar]", sol["P02"] / bar, sol["P03"] / bar, "{:.4f}"),
            ("P total, rel [bar]", sol["P02R"] / bar, sol["P03R"] / bar, "{:.4f}"),
            None,
            ("T static [K]", sol["T2"], sol["T3"], "{:.2f}"),
            ("T total, abs [K]", sol["T02"], sol["T03"], "{:.2f}"),
            ("T total, rel [K]", sol["T02R"], sol["T03R"], "{:.2f}"),
            None,
            ("u [m/s]", U2, U3, "{:.2f}"),
            ("v [m/s]", sol["V2"], sol["V3"], "{:.2f}"),
            ("w [m/s]", sol["W2"], sol["W3"], "{:.2f}"),
            ("Mach, abs [-]", sol["M2"], sol["M3"], "{:.4f}"),
            ("Mach, rel [-]", sol["M2R"], sol["M3R"], "{:.4f}"),
            ("alpha [deg]", sol["alpha2"], sol["alpha3"], "{:.2f}"),
            ("beta [deg]", sol["beta2"], sol["beta3"], "{:.2f}"),
            ("gamma (static T) [-]", sol["gamma2"], sol["gamma3"], "{:.4f}"),
            ("Annulus area [m2]", A2, A3, "{:.5f}"),
        ]
        w0, w1 = 34, 14
        line = '-' * (w0 + 2 * w1 + 4)
        print(line)
        print('1D MEANLINE STAGE ANALYSIS'.center(len(line)))
        print(line)
        print(f'{"":<{w0}}  {"Station 2":>{w1}}  {"Station 3":>{w1}}')
        print(line)
        for row in rows:
            if row is None:
                print(line)
                continue
            name, v2, v3, fmt = row
            print(f'{name:<{w0}}  {fmt.format(v2):>{w1}}  {fmt.format(v3):>{w1}}')
        print(line)
        print('Stage')
        print(f'  Rotational speed                    = {rpm:.0f} RPM')
        print(f'  P2 (bisection, {n_iter} iterations) = {P2_sol / bar:.4f} bar')
        print(f'  Degree of reaction r                = {r:.4f}  (k = {k_stage:.4f})')
        print(f'  Loading coefficient psi             = {psi:.3f}')
        print(f'  Flow coefficient phi (Vx3/U3)       = {phi:.3f}')
        print(f'  Specific work (enthalpy balance)    = {w_specific / 1e3:.2f} kJ/kg')
        print(f'  Specific work (Euler, U2Vt2-U3Vt3)  = {w_euler / 1e3:.2f} kJ/kg')
        print(f'  Shaft power                         = {W_dot_shaft / 1e6:.2f} MW')
        print(f'  Exit swirl angle alpha3             = {sol["alpha3"]:.2f} deg')
        print(f'  Efficiency (total-to-total)         = {n_t2t:.4f}')
        print(f'  Efficiency (total-to-static)        = {n_t2s:.4f}')
        print(line)
        print('Mass flow')
        print(f'  Vane inlet flow (calc / target)     = {mdot_calc:.3f} / {mdot:.3f} kg/s ({(mdot_calc / mdot - 1) * 100:+.1f}%)')
        print(f'  Stator / rotor coolant              = {m_cool_stator:.3f} / {m_cool_rotor:.3f} kg/s')
        print(f'  Exit flow                           = {m_out:.3f} kg/s')
        print(f'  Continuity residual                 = {abs(err):.2e} kg/s')
        print(line)

    return sol


def meanline_1D_cooled(
    mdot_total = 30.0,             # [kg/s] mdot_in + m_cool_stator + m_cool_rotor
    T01 = 1850.0,                  # [K]
    T_metal = 1250.0,              # [K] Allowable blade metal temperature (Tm)
    T_cool = 750.0,                # [K] Coolant temperature (Tc)
    eta_cool = 0.7,                # [-] Cooling efficiency (n)
    eps_film = 0.4,                # [-] Film effectiveness (ef)
    K_cool = 0.045,                # [-] Converts W to coolant mass fraction (set 1.0 to use W directly)
    W_rotor_guess = 0.046,         # [-] Starting guess for rotor W
    COOL_TOL = 1e-6,               # [-] Convergence tolerance on W_rotor
    COOL_MAX_ITER = 50,
    verbose = True,
    **stage_kwargs                 # anything else is passed to meanline_1D
):
    """
    Iterates the coolant flows so that
        mdot_total    = mdot_in + m_cool_stator + m_cool_rotor
        m_cool_stator = W_stator * mdot_in
        m_cool_rotor  = W_rotor  * (mdot_in + m_cool_stator)
    W_stator uses Tg = T01 (fixed). W_rotor uses Tg = T02R, the relative total
    temperature entering the rotor, which depends on the stage solution, so it is
    found by fixed-point iteration.
    """
    cf = dict(Tm=T_metal, Tc=T_cool, eta=eta_cool, eps_f=eps_film, K=K_cool)
    W_stator = cooling_fraction(T01, **cf)
    W_rotor = W_rotor_guess

    def split(W_s, W_r):
        m_in = mdot_total / ((1.0 + W_s) * (1.0 + W_r))
        m_cs = W_s * m_in
        m_cr = W_r * (m_in + m_cs)
        return m_in, m_cs, m_cr

    if verbose:
        print(f"W_stator (Tg = T01 = {T01:.1f} K) = {W_stator:.5f}")
        print(f"{'iter':>4}  {'W_rotor':>10}  {'T02R [K]':>10}  {'mdot_in':>9}  {'m_cs':>8}  {'m_cr':>8}  {'|dW|':>10}")

    for it in range(1, COOL_MAX_ITER + 1):
        m_in, m_cs, m_cr = split(W_stator, W_rotor)
        sol = meanline_1D(T01=T01, mdot=m_in, T_cool=T_cool,
                          m_cool_stator_kg=m_cs, m_cool_rotor_kg=m_cr,
                          verbose=False, **stage_kwargs)
        W_rotor_new = cooling_fraction(sol["T02R"], **cf)
        dW = abs(W_rotor_new - W_rotor)
        if verbose:
            print(f"{it:>4}  {W_rotor_new:>10.5f}  {sol['T02R']:>10.2f}  {m_in:>9.4f}  {m_cs:>8.4f}  {m_cr:>8.4f}  {dW:>10.2e}")
        W_rotor = W_rotor_new
        if dW < COOL_TOL:
            break
    else:
        print(f"Warning: cooling loop did not converge in {COOL_MAX_ITER} iterations (|dW| = {dW:.2e})")

    # Final run with the converged coolant flows, with the full report
    m_in, m_cs, m_cr = split(W_stator, W_rotor)
    sol = meanline_1D(T01=T01, mdot=m_in, T_cool=T_cool,
                      m_cool_stator_kg=m_cs, m_cool_rotor_kg=m_cr,
                      verbose=verbose, **stage_kwargs)
    sol.update(dict(W_stator=W_stator, W_rotor=W_rotor, mdot_in=m_in,
                    mdot_total=mdot_total, cool_iter=it))
    if verbose:
        print(f"Cooling: W_stator = {W_stator:.5f}, W_rotor = {W_rotor:.5f}, "
              f"mdot_in = {m_in:.4f} kg/s, total = {m_in + m_cs + m_cr:.4f} kg/s")
    return sol


if __name__ == "__main__":
    meanline_1D_cooled()