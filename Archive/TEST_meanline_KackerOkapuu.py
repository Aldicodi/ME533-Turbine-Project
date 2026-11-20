import math
import cantera as ct

# ---------------- Gas model ----------------
_gas = ct.Solution('air.yaml')
R_AIR = 287.05   # [J/kg/K]


def make_gas(const_props=None):
    """Return (props(T, P) -> (gamma, cp, k), R, mix(m_a, T_a, m_b, T_b, P) -> T)."""
    if const_props is not None:
        cp, g, R = const_props["cp"], const_props["gamma"], const_props["R"]
        k = (g - 1.0) / g
        props = lambda T, P: (g, cp, k)
        mix = lambda m_a, T_a, m_b, T_b, P: (m_a * T_a + m_b * T_b) / (m_a + m_b)
        return props, R, mix

    def props(T, P):
        _gas.TP = T, P
        cp = _gas.cp_mass
        gamma = cp / _gas.cv_mass
        return gamma, cp, (gamma - 1.0) / gamma

    def mix(m_a, T_a, m_b, T_b, P):
        # Enthalpy-based mixing (handles cp varying with T)
        _gas.TP = T_a, P
        h_a = _gas.enthalpy_mass
        _gas.TP = T_b, P
        h_b = _gas.enthalpy_mass
        _gas.HP = (m_a * h_a + m_b * h_b) / (m_a + m_b), P
        return _gas.T

    return props, R_AIR, mix


def stagnation_state(props, T, P, V, n_iter=5):
    # Total T and P of a static state (T, P) moving at speed V; cp, k at the mean temperature
    T0 = T + V ** 2 / (2.0 * props(T, P)[1])
    for _ in range(n_iter):
        _, cp_m, k_m = props(0.5 * (T + T0), P)
        T0 = T + V ** 2 / (2.0 * cp_m)
    return T0, P * (T0 / T) ** (1.0 / k_m)


def static_from_total(props, T0, P0, P, n_iter=5):
    # Static T at pressure P on the isentrope through the total state (T0, P0); k at the mean T
    T = T0 * (P / P0) ** props(T0, P0)[2]
    for _ in range(n_iter):
        _, cp_m, k_m = props(0.5 * (T0 + T), P)
        T = T0 * (P / P0) ** k_m
    return T, cp_m


def ko_total_pressure(P0_in, P_exit, Y):
    """Kacker-Okapuu total-pressure loss  Y = (P0_in - P0_out) / (P0_out - P_exit)  solved for P0_out."""
    return (P0_in + Y * P_exit) / (1.0 + Y)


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


def adjust_r(r_hub_2, r_tip_2, r_hub_3, r_tip_3, mdot_calc, mdot_in):
    """
    One update of the annulus so that the flow it passes moves towards the flow the cooling
    split asks for. Flow is close to proportional to blade height, so every blade height is
    scaled by mdot_in / mdot_calc about its own (fixed) mean radius.
    """
    f = mdot_in / mdot_calc
    out = []
    for r_hub, r_tip in ((r_hub_2, r_tip_2), (r_hub_3, r_tip_3)):
        r_mean, h = 0.5 * (r_hub + r_tip), r_tip - r_hub
        out += [r_mean - 0.5 * f * h, r_mean + 0.5 * f * h]
    return tuple(out)


def meanline_KO_cooled(
    # --- Boundary Conditions ---
    T01 = 1850.0,                  # [K] Turbine inlet total temperature
    P01 = 20e5,                    # [Pa] Turbine inlet total pressure
    P01_P3 = 4.1,                  # [-] Total-to-static pressure ratio
    mdot = 30.0,                   # [kg/s] Total flow target, including coolant
    mdot_total = None,             # [kg/s] Explicit total-flow name (overrides mdot)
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
    Y_stator = 0.05,               # [-] Kacker-Okapuu total-pressure loss coefficient, stator
    Y_rotor = 0.08,                # [-] Kacker-Okapuu total-pressure loss coefficient, rotor

    # --- Cooling ---
    T_metal = 1250.0,              # [K] Allowable blade metal temperature
    T_cool = 750.0,                # [K] Coolant total temperature
    P_cool = 21e5,                 # [Pa] Coolant total pressure
    eta_cool = 0.7,                # [-] Cooling efficiency
    eps_film = 0.4,                # [-] Film effectiveness
    K_cool = 0.045,                # [-] Converts cooling W to coolant mass fraction
    W_rotor_guess = 0.046,         # [-] Starting rotor cooling fraction
    COOL_TOL = 1e-6,               # [-] Rotor cooling convergence tolerance
    COOL_MAX_ITER = 50,
    adjust_radii = True,           # [bool] Adjust blade heights so the annulus passes the cooled mass flow
    flow_tol = 1e-3,               # [kg/s] Tolerance on |mdot_calc - mdot_in| when adjust_radii is True

    # --- Numerics ---
    const_props = None,            # dict(cp=, gamma=, R=) for constant properties; None = Cantera air
    P2_fixed = None,               # [Pa] Skip the continuity bisection and use this P2 (Excel check)
    n_prop_iter = 5,               # [-] Mean-temperature property iterations
    TOL = 1e-5,                    # [kg/s] Tolerance on continuity residual
    MAX_ITER = 100,
    verbose = False,
):
    """
    Single-stage meanline analysis (stator + rotor) using Kacker-Okapuu total-pressure
    loss coefficients (Project Kacker Okapuu sheet, HW4 version: rotor loss in the relative frame), with temperature-based cooling flows. Geometry is fixed; P2 is found by bisection
    so that continuity is satisfied between station 2 and station 3.
    Stator cooling uses T01; rotor cooling uses the solved relative total temperature
    entering the rotor (T02R), iterated until the rotor cooling fraction converges.
    mdot (or mdot_total) is the total flow including coolant.
    If adjust_radii is True, the radii given are only a starting point: blade heights are
    iterated (mean radii fixed, via adjust_r) together with the rotor cooling fraction until the
    annulus passes the vane inlet flow that the cooling split requires.
    """
    total_flow = mdot if mdot_total is None else mdot_total
    if r_hub_3 is None:
        r_hub_3 = r_hub_2
    if r_tip_3 is None:
        r_tip_3 = r_tip_2

    # ---------------- Inputs to derived quantities ----------------
    P3 = P01 / P01_P3
    omega = rpm * 2.0 * math.pi / 60.0
    a2r = math.radians(alpha2)
    b3r = math.radians(beta3)

    props, R_GAS, mix = make_gas(const_props)
    cf = dict(Tm=T_metal, Tc=T_cool, eta=eta_cool, eps_f=eps_film, K=K_cool)

    def run_stage(mdot_in, m_cool_stator, m_cool_rotor, r_hub_2, r_tip_2, r_hub_3, r_tip_3):
        # ---------------- Geometry ----------------
        A2 = math.pi * (r_tip_2 ** 2 - r_hub_2 ** 2)
        A3 = math.pi * (r_tip_3 ** 2 - r_hub_3 ** 2)
        R2 = 0.5 * (r_tip_2 + r_hub_2)
        R3 = 0.5 * (r_tip_3 + r_hub_3)
        U2 = omega * R2
        U3 = omega * R3

        # ---------------- Station 1 and stator coolant mixing ----------------
        T02 = mix(mdot_in, T01, m_cool_stator, T_cool, P01)
        T02_is = T02
        P02_is = P01

        def solve_stage(P2):
            # ================= Station 2 (stator exit) =================
            # Isentropic expansion from (T02, P01) to P2
            P2_is = P2
            T2_is, cp_is = static_from_total(props, T02, P02_is, P2_is, n_prop_iter)
            V2_is = math.sqrt(2.0 * cp_is * (T02 - T2_is))

            # Kacker-Okapuu: real total pressure, then real static state on the same T02
            P02 = ko_total_pressure(P02_is, P2, Y_stator)
            T2, cp_2 = static_from_total(props, T02, P02, P2, n_prop_iter)
            V2 = math.sqrt(2.0 * cp_2 * (T02 - T2))

            # Velocity triangle (V_ax = W_ax, V_t = W_t + U)
            Vx2 = V2 * math.cos(a2r)
            Vt2 = V2 * math.sin(a2r)
            W2 = math.hypot(Vx2, Vt2 - U2)
            beta2 = math.atan2(Vt2 - U2, Vx2)
            gamma2 = props(T2, P2)[0]
            a2 = math.sqrt(gamma2 * R_GAS * T2)
            M2, M2R = V2 / a2, W2 / a2

            T02R, P02R = stagnation_state(props, T2, P2, W2, n_prop_iter)
            W2_is = math.hypot(V2_is * math.cos(a2r), V2_is * math.sin(a2r) - U2)
            T02R_is, P02R_is = stagnation_state(props, T2_is, P2_is, W2_is, n_prop_iter)

            rho2 = P2 / (R_GAS * T2)
            m2 = rho2 * A2 * Vx2

            # ---------------- Rotor coolant mixing ----------------
            T02R_mixed = mix(m2, T02R, m_cool_rotor, T_cool, P2)

            # ================= Station 3 (rotor exit) =================
            # Rothalpy: relative total temperature at rotor exit
            T03R = T02R_mixed
            for _ in range(n_prop_iter):
                _, cp_r, _ = props(0.5 * (T02R_mixed + T03R), P3)
                T03R = T02R_mixed - (U2 ** 2 - U3 ** 2) / (2.0 * cp_r)

            # Isentropic reference: rotor expansion from station 2 static to P3
            P3_is = P3
            T3_is, _ = static_from_total(props, T2, P2, P3_is, n_prop_iter)
            _, cp_w, _ = props(0.5 * (T03R + T3_is), P3)
            W3_is = math.sqrt(2.0 * cp_w * (T03R - T3_is))
            T03R_is = T03R
            _, P03R_is = stagnation_state(props, T3_is, P3_is, W3_is, n_prop_iter)
            V3_is = math.hypot(W3_is * math.cos(b3r), W3_is * math.sin(b3r) + U3)
            T03_is, P03_is = stagnation_state(props, T3_is, P3_is, V3_is, n_prop_iter)

            # Kacker-Okapuu in the relative frame:
            #   Y_rotor = (P02R - P03R) / (P03R - P3)  ->  P03R
            P03R = ko_total_pressure(P02R, P3, Y_rotor)

            # Real exit static state on the relative total state (T03R from rothalpy, P03R)
            T3, cp_3 = static_from_total(props, T03R, P03R, P3, n_prop_iter)
            W3 = math.sqrt(2.0 * cp_3 * (T03R - T3))

            # Velocity triangle: V_ax = W_ax, V_t = W_t + U  (beta3 fixed)
            Vx3 = W3 * math.cos(b3r)
            Wt3 = W3 * math.sin(b3r)
            Vt3 = Wt3 + U3
            V3 = math.hypot(Vx3, Vt3)
            alpha3 = math.atan2(Vt3, Vx3)          # signed exit swirl angle

            # Absolute totals of the real exit state
            T03, P03 = stagnation_state(props, T3, P3, V3, n_prop_iter)
            T03R_real = T03R

            gamma3 = props(T3, P3)[0]
            a3 = math.sqrt(gamma3 * R_GAS * T3)
            M3, M3R = V3 / a3, W3 / a3

            rho3 = P3 / (R_GAS * T3)
            m3 = rho3 * A3 * Vx3

            return dict(
                P2=P2, P3=P3, rho2=rho2, rho3=rho3, m2=m2, m3=m3,
                # temperatures
                T2=T2, T3=T3, T2_is=T2_is, T3_is=T3_is,
                T02_is=T02_is, T03_is=T03_is, T02R_is=T02R_is, T03R_is=T03R_is,
                T02=T02, T03=T03, T02R=T02R, T03R=T03R, T03R_real=T03R_real,
                T02R_mixed=T02R_mixed,
                # pressures
                P2_is=P2_is, P3_is=P3_is,
                P02_is=P02_is, P03_is=P03_is, P02R_is=P02R_is, P03R_is=P03R_is,
                P02=P02, P03=P03, P02R=P02R, P03R=P03R,
                # velocity triangles
                V2=V2, V3=V3, W2=W2, W3=W3, V2_is=V2_is, V3_is=V3_is, W3_is=W3_is,
                Vx2=Vx2, Vt2=Vt2, Vx3=Vx3, Vt3=Vt3,
                M2=M2, M3=M3, M2R=M2R, M3R=M3R,
                alpha2=alpha2, alpha3=math.degrees(alpha3),
                beta2=math.degrees(beta2), beta3=beta3,
                gamma2=gamma2, gamma3=gamma3
            )

        def continuity_residual(P2):
            try:
                s = solve_stage(P2)
            except ValueError:
                return 1e9   # P2 so close to P01 that stator flow vanishes and the rotor cannot expand
            return s["m3"] - s["m2"] - m_cool_rotor

        # ---------------- Bisection on P2 (P3 < P2 < P01) ----------------
        P2_low, P2_high = P3 * (1 + 1e-6), P01 * (1 - 1e-6)
        if P2_fixed is None:
            P2_sol, err, n_iter = bisection(continuity_residual, P2_low, P2_high, TOL, MAX_ITER)
        else:
            P2_sol, n_iter = P2_fixed, 0
            err = continuity_residual(P2_sol)
        sol = solve_stage(P2_sol)

        # ---------------- Degree of reaction (one k for the whole stage expansion) ----------------
        k_stage = props(0.5 * (T01 + sol["T3"]), P3)[2]
        r = 1.0 - (1.0 - (P2_sol / P01) ** k_stage) / (1.0 - (P3 / P01) ** k_stage)

        # ---------------- Mass flow and work ----------------
        mdot_calc = sol["m2"] - m_cool_stator
        m_out = sol["m3"]
        if const_props is None:
            _gas.TP = T01, P01
            h_main = _gas.enthalpy_mass
            _gas.TP = T_cool, P_cool
            h_cool = _gas.enthalpy_mass
            _gas.TP = sol["T03"], P3
            h_out = _gas.enthalpy_mass
        else:
            cpc = const_props["cp"]
            h_main, h_cool, h_out = cpc * T01, cpc * T_cool, cpc * sol["T03"]
        W_dot_shaft = mdot_calc * h_main + (m_cool_stator + m_cool_rotor) * h_cool - m_out * h_out
        w_specific = W_dot_shaft / m_out
        w_euler = U2 * sol["Vt2"] - U3 * sol["Vt3"]
        U_mean = 0.5 * (U2 + U3)
        psi = w_specific / U_mean ** 2
        phi = sol["Vx3"] / U3

        # ---------------- Efficiency ----------------
        gamma_avg = (sol["gamma2"] + sol["gamma3"]) / 2
        gpower = (gamma_avg - 1.0) / gamma_avg
        n_t2t = (sol["T02"] - sol["T03"]) / (sol["T02"] * (1.0 - (sol["P03"] / sol["P02"]) ** gpower))
        n_t2s = (sol["T02"] - sol["T03"]) / (sol["T02"] * (1.0 - (sol["P3"] / sol["P02"]) ** gpower))

        # ---------------- Package Critical Outputs ----------------
        sol.update(dict(
            reaction=r, P2_sol=P2_sol, n_iter=n_iter, err=err, k_stage=k_stage,
            U2=U2, U3=U3, A2=A2, A3=A3, R2=R2, R3=R3,
            mdot_calc=mdot_calc, mdot_target=mdot_in,
            m_cool_stator=m_cool_stator, m_cool_rotor=m_cool_rotor,
            W_dot_shaft=W_dot_shaft, w_specific=w_specific, w_euler=w_euler,
            psi=psi, phi=phi, n_t2t=n_t2t, n_t2s=n_t2s,
            T01=T01, P01=P01, omega=omega, R2h=r_hub_2,
            R2t=r_tip_2, R3h=r_hub_3, R3t=r_tip_3, V1=V1,
            h2=r_tip_2 - r_hub_2, h3=r_tip_3 - r_hub_3,
            S=(r_tip_3 - r_hub_3) / R3, hub_to_tip=r_hub_3 / r_tip_3,
            AN2=A3 * rpm ** 2
        ))
        return sol

    # ---------------- Cooling flows ----------------
    W_stator = cooling_fraction(T01, **cf)
    W_rotor = W_rotor_guess

    def split(W_s, W_r):
        m_in = total_flow / ((1.0 + W_s) * (1.0 + W_r))
        m_cs = W_s * m_in
        m_cr = W_r * (m_in + m_cs)
        return m_in, m_cs, m_cr

    radii = (r_hub_2, r_tip_2, r_hub_3, r_tip_3)

    if verbose:
        print(f"W_stator (Tg = T01 = {T01:.1f} K) = {W_stator:.5f}")
        print(f"{'iter':>4}  {'W_rotor':>10}  {'T02R [K]':>10}  {'mdot_in':>9}  "
              f"{'m_cs':>8}  {'m_cr':>8}  {'h [m]':>8}  {'mdot_calc':>10}  {'|dW|':>10}")

    for iteration in range(1, COOL_MAX_ITER + 1):
        m_in, m_cs, m_cr = split(W_stator, W_rotor)
        sol = run_stage(m_in, m_cs, m_cr, *radii)
        W_rotor_new = cooling_fraction(sol["T02R"], **cf)
        dW = abs(W_rotor_new - W_rotor)
        flow_err = sol["mdot_calc"] - m_in
        if verbose:
            print(f"{iteration:>4}  {W_rotor_new:>10.5f}  {sol['T02R']:>10.2f}  {m_in:>9.4f}  "
                  f"{m_cs:>8.4f}  {m_cr:>8.4f}  {radii[3] - radii[2]:>8.5f}  "
                  f"{sol['mdot_calc']:>10.4f}  {dW:>10.2e}")
        W_rotor = W_rotor_new
        if dW < COOL_TOL and (not adjust_radii or abs(flow_err) < flow_tol):
            break
        if adjust_radii:
            radii = adjust_r(*radii, sol["mdot_calc"], m_in)
    else:
        print(f"Warning: cooling/radius loop did not converge in {COOL_MAX_ITER} "
              f"iterations (|dW| = {dW:.2e}, flow error = {flow_err:.2e} kg/s)")

    m_in, m_cs, m_cr = split(W_stator, W_rotor)
    sol = run_stage(m_in, m_cs, m_cr, *radii)
    sol.update(dict(W_stator=W_stator, W_rotor=W_rotor, mdot_in=m_in,
                    mdot_total=total_flow, cool_iter=iteration))
    U2, U3, A2, A3 = sol["U2"], sol["U3"], sol["A2"], sol["A3"]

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
            ("Mass flow [kg/s]", sol["m2"], sol["m3"], "{:.3f}"),
        ]
        w0, w1 = 34, 14
        line = '-' * (w0 + 2 * w1 + 4)
        print(line)
        print('1D MEANLINE STAGE ANALYSIS (KACKER-OKAPUU LOSSES)'.center(len(line)))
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
        print(f'  Loss coefficient Y (stator/rotor)   = {Y_stator:.3f} / {Y_rotor:.3f}')
        print(f'  Rotational speed                    = {rpm:.0f} RPM')
        print(f'  P2 (bisection, {sol["n_iter"]} iterations)       = {sol["P2_sol"] / bar:.4f} bar')
        print(f'  Degree of reaction r                = {sol["reaction"]:.4f}  (k = {sol["k_stage"]:.4f})')
        print(f'  Loading coefficient psi             = {sol["psi"]:.3f}')
        print(f'  Flow coefficient phi (Vx3/U3)       = {sol["phi"]:.3f}')
        print(f'  Specific work (enthalpy balance)    = {sol["w_specific"] / 1e3:.2f} kJ/kg')
        print(f'  Specific work (Euler)               = {sol["w_euler"] / 1e3:.2f} kJ/kg')
        print(f'  Shaft power                         = {sol["W_dot_shaft"] / 1e6:.2f} MW')
        print(f'  Efficiency (total-to-total)         = {sol["n_t2t"]:.4f}')
        print(f'  Efficiency (total-to-static)        = {sol["n_t2s"]:.4f}')
        print(line)
        print('Annulus' + ('  (adjusted to the cooled mass flow)' if adjust_radii else ''))
        print(f'  Blade height (stator exit / rotor exit) = {sol["h2"]:.4f} / {sol["h3"]:.4f} m')
        print(f'  Hub / tip radius (rotor exit)       = {sol["R3h"]:.4f} / {sol["R3t"]:.4f} m')
        print(f'  Hub-to-tip ratio                    = {sol["hub_to_tip"]:.4f}')
        print(f'  AN2                                 = {sol["AN2"]:.3e} m2 rpm2')
        print(line)
        print('Cooling')
        print(f'  Stator / rotor cooling fraction     = {W_stator:.5f} / {W_rotor:.5f}  ({sol["cool_iter"]} iterations)')
        print(f'  Stator / rotor coolant              = {m_cs:.3f} / {m_cr:.3f} kg/s')
        print(f'  Stage inlet flow                    = {m_in:.3f} kg/s')
        print(f'  Stage outlet flow                   = {total_flow:.3f} kg/s')
        print(line)

    return sol


if __name__ == "__main__":
    meanline_KO_cooled(verbose = True)