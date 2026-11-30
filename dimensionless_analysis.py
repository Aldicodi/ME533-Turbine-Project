import math
import pandas as pd
import cantera as ct

_gas = ct.Solution("air.yaml")
R_AIR = 287.05  # [J/kg/K]


def _gas_props(T, P):
    _gas.TP = T, P
    cp = _gas.cp_mass
    gamma = cp / _gas.cv_mass
    return gamma, cp, _gas.viscosity


def _mfp_from_mach(MR, gamma):
    return math.sqrt(gamma) * MR * (1.0 + 0.5 * (gamma - 1.0) * MR**2) ** (
        -(gamma + 1.0) / (2.0 * (gamma - 1.0))
    )


def _solve_mach_subsonic(mfp_target, gamma, tol=1e-5, max_iter=100):
    mfp_max = _mfp_from_mach(1.0, gamma)
    if mfp_target > mfp_max:
        raise ValueError(f"Choked flow: MFP ({mfp_target:.4f}) > max ({mfp_max:.4f})")
    lo, hi = 0.0, 1.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if _mfp_from_mach(mid, gamma) < mfp_target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def _static_from_mass_flow(mdot, P0, T0, A, swirl_deg, n_prop_iter=5):
    """Solve static state and velocity from total state and mass flow without a rho-Wx loop."""
    cos_a = math.cos(math.radians(swirl_deg))
    gamma, cp, mu = _gas_props(T0, P0)
    for _ in range(n_prop_iter):
        mfp = mdot * math.sqrt(R_AIR * T0) / (P0 * A * cos_a)
        MR = _solve_mach_subsonic(mfp, gamma)
        T = T0 / (1.0 + 0.5 * (gamma - 1.0) * MR**2)
        P = P0 * (T / T0) ** (gamma / (gamma - 1.0))
        gamma_new, cp_new, mu_new = _gas_props(0.5 * (T0 + T), 0.5 * (P0 + P))
        if abs(gamma_new - gamma) < 1e-8 and abs(cp_new - cp) < 1e-4:
            gamma, cp, mu = gamma_new, cp_new, mu_new
            break
        gamma, cp, mu = gamma_new, cp_new, mu_new

    rho = P / (R_AIR * T)
    W = MR * math.sqrt(gamma * R_AIR * T)
    Wx = W * cos_a
    return dict(MR=MR, T=T, P=P, rho=rho, W=W, Wx=Wx, gamma=gamma, cp=cp, mu=mu)


def dimensionless_scaling(
    csv_path="final_design.csv",
    row_index=0,
    mdot_test=4.0,        # [kg/s] Achievable facility mass flow
    T02_test=1090.0,      # [K] Max achievable facility total temperature
    D_test=1.0,           # [m] Test rig reference tip diameter
    P3_limit=1e4,         # [Pa] Test rig minimum back pressure
    n_prop_iter=5,
    priority=None,
    verbose=True,
):
    """
    Computes target dimensionless groups from final_design.csv, solves achievable
    test setpoints for priority groups (mass flow, pressure ratio, Mach, geometry),
    and evaluates static flow properties with converged Cantera gas properties.
    """
    row = pd.read_csv(csv_path).iloc[row_index]

    # ---------------- True Conditions (from final_design.csv) ----------------
    swirl_deg = float(row["beta2"])
    alpha2 = float(row["alpha2"])
    alpha3 = float(row["alpha3"])
    mdot_true = float(row["mdot_in"] + row["m_cool_stator"] + row["m_cool_rotor"])
    P02_true = float(row["P02R"] * 1e5)
    P03_true = float(row["P03R"] * 1e5)
    P3_true = float(row["P3"] * 1e5)
    T02_true = float(row["T02R"])
    rpm_true = float(row["rpm"])
    N_true = rpm_true * 2.0 * math.pi / 60.0
    D_true = float(2.0 * row["r_tip_2"])
    h_true = float(row["h2"])
    c_true = float(row["rotor_chord"])
    phi_true = float(row["phi"])
    psi_true = float(row["psi"])
    gamma_true, mu_true = float(row["gamma2"]), float(row["mu2"])

    # ---------------- Dimensionless Groups (True) ----------------
    pi_mdot = mdot_true * math.sqrt(R_AIR * T02_true) / (P02_true * D_true**2)
    pi_pr = P03_true / P02_true
    pi_mach = N_true * D_true / math.sqrt(gamma_true * R_AIR * T02_true)
    pi_gamma = gamma_true
    pi_h = h_true / D_true
    pi_c = c_true / D_true
    pi_re = N_true * D_true**2 / mu_true

    # ---------------- Testing Conditions (Priority Groups Matched) ----------------
    h_test = pi_h * D_test
    c_test = pi_c * D_test

    r_tip_test = D_test / 2
    r_hub_test = D_test / 2 - h_test
    rm_test = (r_tip_test + r_hub_test) / 2

    A_test = math.pi * (r_tip_test**2 - r_hub_test**2)


    if priority == "Pi mdot":
        P02_test = mdot_test * math.sqrt(R_AIR * T02_test) / (D_test**2 * pi_mdot)
        P03_test = P02_test * pi_pr

        st_test = _static_from_mass_flow(
            mdot_test, P02_test, T02_test, A_test, swirl_deg, n_prop_iter=n_prop_iter
        )

        gamma_test = st_test["gamma"]
        W_test = st_test["W"]
        Wx_test = st_test["Wx"]
        mu_test = st_test["mu"]
        T_test = st_test["T"]
        P_test = st_test["P"] if st_test["P"] >= P3_limit else P3_limit
        rho_test = st_test["rho"]
        MR_test = st_test["MR"]

        N_test = pi_mach * math.sqrt(gamma_test * R_AIR * T02_test) / D_test
        rpm_test = N_test * 60.0 / (2.0 * math.pi)
        U_test = N_test * rm_test
        
        phi_test = Wx_test / U_test
    
    else:
        phi_test = phi_true
        gamma_test = 0
        gamma_new = gamma_true
        while abs(gamma_test - gamma_new) >= 1e-3:
            gamma_test = gamma_new
            N_test = pi_mach * math.sqrt(gamma_test * R_AIR * T02_test) / D_test
            rpm_test = N_test * 60.0 / (2.0 * math.pi)
            U_test = N_test * rm_test
            Wx_test = phi_test * U_test
            W_test = Wx_test / math.cos(math.radians(swirl_deg))
            k = W_test**2 / (gamma_test * R_AIR * T02_test)
            MR_test = math.sqrt(k / (1 - (gamma_test - 1) / 2  * k))
            T_test = T02_test / (1 + (gamma_test - 1) / 2 * MR_test**2)
            rho_test = mdot_test / (Wx_test * A_test)
            P_test = rho_test * R_AIR * T_test if rho_test * R_AIR * T_test >= P3_limit else P3_limit
            gamma_new, _, mu_test = _gas_props(T_test, P_test)
        
        P02_test = P_test * (T02_test / T_test)**(gamma_test / (gamma_test - 1))
        P03_test = P02_test * pi_pr

    pi_mdot_test = mdot_test * math.sqrt(R_AIR * T02_test) / (P02_test * D_test**2)
    pi_pr_test = P03_test / P02_test
    pi_mach_test = N_test * D_test / math.sqrt(gamma_test * R_AIR * T02_test)
    pi_gamma_test = gamma_test
    pi_h_test = h_test / D_test
    pi_c_test = c_test / D_test
    pi_re_test = N_test * D_test**2 / mu_test

    psi_test = U_test * Wx_test * (math.tan(math.radians(alpha2)) - math.tan(math.radians(alpha3))) / U_test**2

    results = dict(
        mdot_true=mdot_true, P02_true=P02_true, P03_true=P03_true, T02_true=T02_true,
        N_true=N_true, rpm_true=rpm_true, D_true=D_true, h_true=h_true, c_true=c_true, phi_true=phi_true, psi_true=psi_true, gamma_true=gamma_true,
        pi_mdot=pi_mdot, pi_pr=pi_pr, pi_mach=pi_mach, pi_gamma=pi_gamma, pi_h=pi_h, pi_c=pi_c, pi_re=pi_re,
        mdot_test=mdot_test, P02_test=P02_test, P03_test=P03_test, T02_test=T02_test,
        T_test=T_test, P_test=P_test, rho_test=rho_test, mu_test=mu_test,
        N_test=N_test, rpm_test=rpm_test, D_test=D_test, h_test=h_test, c_test=c_test,
        A_test=A_test, rm_test=rm_test, U_test=U_test, phi_test=phi_test,
        pi_mdot_test=pi_mdot_test, pi_pr_test=pi_pr_test, pi_mach_test=pi_mach_test,
        pi_gamma_test=pi_gamma_test, pi_h_test=pi_h_test, pi_c_test=pi_c_test, pi_re_test=pi_re_test, psi_test=psi_test,
    )

    if verbose:
        chk = lambda a, b, tol=1e-3: "✓" if abs(b - a) / max(abs(a), 1e-12) <= tol else "✗"
        A_true = float(row["h2"]) * math.pi * (2.0 * float(row["r_tip_2"]) - float(row["h2"]))
        rho_true = float(row["P2_bar"]) * 1e5 / (R_AIR * float(row["T2"]))

        w0, w1, w2 = 30, 14, 14
        line = "-" * (w0 + 2 * w1 + 8)
        print(line)
        print("DIMENSIONLESS SCALING SUMMARY".center(len(line)))
        print(line)
        print(f"{'':<{w0}}  {'True':>{w1}}  {'Test':>{w2}}  {'Match':>5}")
        print(line)
        for label, vt, vs, fmt, flag in [
            ("Pi mdot [-]", pi_mdot, pi_mdot_test, "{:.4f}", chk(pi_mdot, pi_mdot_test)),
            ("Pi PR [-]", pi_pr, pi_pr_test, "{:.4f}", chk(pi_pr, pi_pr_test)),
            ("Pi Mach [-]", pi_mach, pi_mach_test, "{:.3f}", chk(pi_mach, pi_mach_test)),
            ("Pi gamma [-]", pi_gamma, pi_gamma_test, "{:.3f}", chk(pi_gamma, pi_gamma_test)),
            ("Pi h [-]", pi_h, pi_h_test, "{:.5f}", chk(pi_h, pi_h_test)),
            ("Pi c [-]", pi_c, pi_c_test, "{:.5f}", chk(pi_c, pi_c_test)),
            ("Pi Re [-]", pi_re, pi_re_test, "{:.3e}", chk(pi_re, pi_re_test)),
            ("Flow coef. phi [-]", phi_true, phi_test, "{:.4f}", chk(phi_true, phi_test)),
            ("Engine representative loading coef. phi [-]", psi_true, psi_test, "{:.4f}", chk(psi_true, psi_test)),
        ]:
            print(f"{label:<{w0}}  {fmt.format(vt):>{w1}}  {fmt.format(vs):>{w2}}  {flag:>5}")
        print(line)
        print("Tunnel & Geometry")
        for label, vt, vs, fmt in [
            ("P02 [kPa]", P02_true * 1e-4, P02_test * 1e-3, "{:.4f}"),
            ("T02 [K]", T02_true, T02_test, "{:.2f}"),
            ("P03 [kPa]", P03_true * 1e-4, P03_test * 1e-3, "{:.4f}"),
            ("Mass flow [kg/s]", mdot_true, mdot_test, "{:.4f}"),
            ("Outer diameter [m]", D_true, D_test, "{:.4f}"),
            ("Blade height [m]", h_true, h_test, "{:.5f}"),
            ("Chord [m]", c_true, c_test, "{:.5f}"),
            ("Hub-to-tip ratio [-]", float(row["hub_to_tip"]), r_hub_test/r_tip_test, "{:.4f}"),
            ("Tip radius [m]", float(row["r_tip_2"]), r_tip_test, "{:.4f}"),
            ("Mean radius [m]", float(row["r_mean_2"]), rm_test, "{:.4f}"),
            ("Hub radius [m]", float(row["r_hub_2"]), r_hub_test, "{:.4f}"),
            ("Annulus area [m2]", A_true, A_test, "{:.5f}"),
        ]:
            print(f"  {label:<{w0 - 2}}  {fmt.format(vt):>{w1}}  {fmt.format(vs):>{w2}}")
        print(line)
        print("Velocity Triangles & Flow")
        for label, vt, vs, fmt in [
            ("Rotational speed [RPM]", rpm_true, rpm_test, "{:.1f}"),
            ("U [m/s]", float(row["U2"]), U_test, "{:.2f}"),
            ("Vx [m/s]", float(row["Vx2"]), Wx_test, "{:.2f}"),
            ("V [m/s]", float(row["W2"]), W_test, "{:.2f}"),
            ("beta2 [deg]", swirl_deg, swirl_deg, "{:.2f}"),
            ("Static T [K]", float(row["T2"]), T_test, "{:.2f}"),
            ("Static P [kPa]", float(row["P2_bar"]) / 10, P_test * 1e-3, "{:.4f}"),
            ("Static rho [kg/m3]", rho_true, rho_test, "{:.4f}"),
            ("Mach [-]", float(row["M2R"]), MR_test, "{:.4f}"),
        ]:
            print(f"  {label:<{w0 - 2}}  {fmt.format(vt):>{w1}}  {fmt.format(vs):>{w2}}")
        print(line)

    return results

if __name__ == "__main__":
    # Priority: selection to prioritize Pi_mdot dimensionless group (priority="Pi mdot") or the flow coefficient (priority=None DEFAULT)
    dimensionless_scaling(priority="Pi mdot",verbose=True)