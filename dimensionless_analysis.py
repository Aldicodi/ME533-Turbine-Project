import math
import numpy as np
import pandas as pd
import cantera as ct

_gas = ct.Solution("air.yaml")
R_AIR = 287.05  # [J/kg/K]


def _gas_props(T, P):
    _gas.TP = T, P
    gamma = _gas.cp_mass / _gas.cv_mass
    return gamma, _gas.viscosity


def _static_p_profile(P_ref, k, r, M, beta_deg, gamma):
    """Static pressure at the span nodes of a NON-rotating annulus (radial equilibrium,
    dP/dr = rho*W_theta^2/r  ->  dlnP/dlnr = gamma*M^2*sin^2(beta)), anchored at node k."""
    lnr = np.log(r)
    g = gamma * M**2 * np.sin(np.radians(beta_deg)) ** 2
    lnP = np.zeros(len(r))
    lnP[k] = math.log(P_ref)
    for i in range(k + 1, len(r)):
        lnP[i] = lnP[i - 1] + 0.5 * (g[i - 1] + g[i]) * (lnr[i] - lnr[i - 1])
    for i in range(k - 1, -1, -1):
        lnP[i] = lnP[i + 1] - 0.5 * (g[i] + g[i + 1]) * (lnr[i + 1] - lnr[i])
    return np.exp(lnP)


def dimensionless_scaling(
    csv_path="final_design.csv",
    row_index=0,
    T02_test=300.0,       # [K] Rig inlet total temperature
    D_test=1.0,           # [m] Test rig reference tip diameter
    span_path="radial_equilibrium_vals.xlsx",
    ref_station="mean",   # "hub", "mean", or "tip"
    verbose=True,
):
    row = pd.read_csv(csv_path).iloc[row_index]
    span = pd.read_excel(span_path, index_col=0)
    names = ["hub", "mean", "tip"]
    k_ref = names.index(ref_station)
    st2, st3 = span.loc[f"{ref_station}2"], span.loc[f"{ref_station}3"]

    # ---------------- Engine Conditions ----------------
    swirl_deg = float(st2["beta"])
    alpha2 = float(st2["alpha"])
    alpha3 = float(st3["alpha"])
    mdot_true = float(row["mdot_in"] + row["m_cool_stator"] + row["m_cool_rotor"])

    M2R = float(st2["MR"])
    M3R = float(st3["MR"])
    T2_true = float(st2["T"])
    P2_true = float(st2["P"]) * 1e5
    rho2_true = P2_true / (R_AIR * T2_true)
    gamma_true, mu_true = _gas_props(T2_true, P2_true)

    T3_true = float(st3["T"])
    P3_true = float(st3["P"]) * 1e5
    gamma3_true, _ = _gas_props(T3_true, P3_true)

    T02_true = T2_true * (1.0 + 0.5 * (gamma_true - 1.0) * M2R**2)
    P02_true = P2_true * (T02_true / T2_true) ** (gamma_true / (gamma_true - 1.0))
    P03_true = P3_true * (1.0 + 0.5 * (gamma3_true - 1.0) * M3R**2) ** (
        gamma3_true / (gamma3_true - 1.0)
    )

    rpm_true = float(row["rpm"])
    N_true = rpm_true * 2.0 * math.pi / 60.0
    D_true = float(2.0 * row["r_tip_2"])
    h_true = float(row["h2"])
    c_true = float(row["rotor_chord"])
    phi_true = 1.0 / (math.tan(math.radians(alpha2)) - math.tan(math.radians(swirl_deg)))
    psi_true = float(row["psi"])

    # ---------------- Dimensionless Groups (Engine) ----------------
    pi_mdot = mdot_true * math.sqrt(R_AIR * T02_true) / (P02_true * D_true**2)
    pi_pr = P03_true / P02_true
    pi_mach = N_true * D_true / math.sqrt(gamma_true * R_AIR * T02_true)
    pi_gamma = gamma_true
    pi_h = h_true / D_true
    pi_c = c_true / D_true
    pi_re = rho2_true * N_true * D_true**2 / mu_true

    # ---------------- Rig Geometry & Operating Point ----------------
    h_test = pi_h * D_test
    c_test = pi_c * D_test
    r_tip_test = 0.5 * D_test
    r_hub_test = r_tip_test - h_test
    rm_test = 0.5 * (r_tip_test + r_hub_test)
    A_test = math.pi * (r_tip_test**2 - r_hub_test**2)

    cos_b2 = math.cos(math.radians(swirl_deg))
    gamma_test, mu_test = _gas_props(T02_test, 1e5)

    for _ in range(20):
        gamma_prev = gamma_test

        # 1. N from Pi_Mach
        N_test = pi_mach * math.sqrt(gamma_test * R_AIR * T02_test) / D_test
        rpm_test = N_test * 60.0 / (2.0 * math.pi)
        U_test = N_test * rm_test

        # Static state from kinematic similarity (phi_true, beta2) & T02_test
        Wx_test = phi_true * U_test
        W_test = Wx_test / cos_b2
        T_test = T02_test - 0.5 * (gamma_test - 1.0) * W_test**2 / (gamma_test * R_AIR)
        MR_test = W_test / math.sqrt(gamma_test * R_AIR * T_test)

        # 2. rho from Pi_Re
        rho_test = pi_re * mu_test / (N_test * D_test**2)
        P_test = rho_test * R_AIR * T_test
        P02_test = P_test * (T02_test / T_test) ** (gamma_test / (gamma_test - 1.0))

        gamma_test, mu_test = _gas_props(T_test, P_test)
        if abs(gamma_test - gamma_prev) < 1e-8:
            break

    # 3. mdot from Pi_mdot
    mdot_test = pi_mdot * P02_test * D_test**2 / math.sqrt(R_AIR * T02_test)

    # 4. P03 from Pi_PR
    P03_test = pi_pr * P02_test

    # ---------------- Verification of Dimensionless Groups (Rig) ----------------
    pi_mdot_test = mdot_test * math.sqrt(R_AIR * T02_test) / (P02_test * D_test**2)
    pi_pr_test = P03_test / P02_test
    pi_mach_test = N_test * D_test / math.sqrt(gamma_test * R_AIR * T02_test)
    pi_gamma_test = gamma_test
    pi_h_test = h_test / D_test
    pi_c_test = c_test / D_test
    pi_re_test = rho_test * N_test * D_test**2 / mu_test

    phi_test = Wx_test / U_test
    psi_test = (
        U_test * Wx_test * (math.tan(math.radians(alpha2)) - math.tan(math.radians(alpha3))) / U_test**2
    )

    # ---------------- Spanwise gauze targets (rig inlet, hub / mean / tip) ----------------
    rows_s = [f"{n}2" for n in names]
    r_s = span.loc[rows_s, "r"].to_numpy(float)
    beta_s = span.loc[rows_s, "beta"].to_numpy(float)
    MR_x = span.loc[rows_s, "MR"].to_numpy(float)
    MR_s = MR_test * MR_x / MR_x[k_ref]
    T_s = span.loc[rows_s, "T"].to_numpy(float)
    P_s = span.loc[rows_s, "P"].to_numpy(float) * 1e5
    g_s = np.array([_gas_props(T, P)[0] for T, P in zip(T_s, P_s)])
    P02R_true_s = P_s * (1.0 + (g_s - 1.0) / 2.0 * MR_x**2) ** (g_s / (g_s - 1.0))

    gt = gamma_test
    ex = gt / (gt - 1.0)
    T_rig = T02_test / (1.0 + (gt - 1.0) / 2.0 * MR_s**2)
    W_rig = MR_s * np.sqrt(gt * R_AIR * T_rig)

    P_ref = P02_test / (1.0 + (gt - 1.0) / 2.0 * MR_s[k_ref] ** 2) ** ex
    P_rig = _static_p_profile(P_ref, k_ref, r_s, MR_s, beta_s, gt)
    P02R_rig = P_rig * (1.0 + (gt - 1.0) / 2.0 * MR_s**2) ** ex

    P02R_eng = P02_test * P02R_true_s / P02R_true_s[k_ref]
    M_a = MR_s.copy()
    for _ in range(50):
        P_a = _static_p_profile(P_ref, k_ref, r_s, M_a, beta_s, gt)
        M_new = np.sqrt(2.0 / (gt - 1.0) * ((P02R_eng / P_a) ** ((gt - 1.0) / gt) - 1.0))
        M_new[k_ref] = MR_s[k_ref]
        done = np.max(np.abs(M_new - M_a)) < 1e-9
        M_a = M_new
        if done:
            break

    span_out = dict(
        names=names, r=r_s, r_norm=(r_s - r_s[0]) / (r_s[-1] - r_s[0]),
        beta2=beta_s, MR=MR_s, MR_true=MR_x, W2=W_rig, T=T_rig, P02R=P02R_rig,
        P02R_engine_scaled=P02R_eng, MR_engine_scaled=M_a, P02R_true=P02R_true_s,
    )

    results = dict(
        mdot_true=mdot_true, P02_true=P02_true, P03_true=P03_true, T02_true=T02_true,
        N_true=N_true, rpm_true=rpm_true, D_true=D_true, h_true=h_true, c_true=c_true,
        phi_true=phi_true, psi_true=psi_true, gamma_true=gamma_true,
        pi_mdot=pi_mdot, pi_pr=pi_pr, pi_mach=pi_mach, pi_gamma=pi_gamma,
        pi_h=pi_h, pi_c=pi_c, pi_re=pi_re,
        mdot_test=mdot_test, P02_test=P02_test, P03_test=P03_test, T02_test=T02_test,
        T_test=T_test, P_test=P_test, rho_test=rho_test, mu_test=mu_test,
        N_test=N_test, rpm_test=rpm_test, D_test=D_test, h_test=h_test, c_test=c_test,
        A_test=A_test, rm_test=rm_test, U_test=U_test, phi_test=phi_test,
        pi_mdot_test=pi_mdot_test, pi_pr_test=pi_pr_test, pi_mach_test=pi_mach_test,
        pi_gamma_test=pi_gamma_test, pi_h_test=pi_h_test, pi_c_test=pi_c_test,
        pi_re_test=pi_re_test, psi_test=psi_test,
        span=span_out,
    )

    if verbose:
        chk = lambda a, b, tol=1e-3: "✓" if abs(b - a) / max(abs(a), 1e-12) <= tol else "✗"
        A_true = h_true * math.pi * (D_true - h_true)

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
            # ("Flow coef. phi [-]", phi_true, phi_test, "{:.4f}", chk(phi_true, phi_test)),
            # ("Engine representative loading coef. psi [-]", psi_true, psi_test, "{:.4f}", chk(psi_true, psi_test)),
        ]:
            print(f"{label:<{w0}}  {fmt.format(vt):>{w1}}  {fmt.format(vs):>{w2}}  {flag:>5}")
        print(line)
        print("Tunnel & Geometry")
        for label, vt, vs, fmt in [
            ("P02 [kPa]", P02_true * 1e-3, P02_test * 1e-3, "{:.4f}"),
            ("T02 [K]", T02_true, T02_test, "{:.2f}"),
            ("P03 [kPa]", P03_true * 1e-3, P03_test * 1e-3, "{:.4f}"),
            ("Mass flow [kg/s]", mdot_true, mdot_test, "{:.4f}"),
            ("Outer diameter [m]", D_true, D_test, "{:.4f}"),
            ("Blade height [m]", h_true, h_test, "{:.5f}"),
            ("Chord [m]", c_true, c_test, "{:.5f}"),
            ("Hub-to-tip ratio [-]", float(row["hub_to_tip"]), r_hub_test / r_tip_test, "{:.4f}"),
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
            ("W [m/s]", float(row["W2"]), W_test, "{:.2f}"),
            ("beta2 [deg]", swirl_deg, swirl_deg, "{:.2f}"),
            ("Static T [K]", T2_true, T_test, "{:.2f}"),
            ("Static P [kPa]", P2_true * 1e-3, P_test * 1e-3, "{:.4f}"),
            ("Static rho [kg/m3]", rho2_true, rho_test, "{:.4f}"),
            ("Mach [-]", M2R, MR_test, "{:.4f}"),
        ]:
            print(f"  {label:<{w0 - 2}}  {fmt.format(vt):>{w1}}  {fmt.format(vs):>{w2}}")
        print(line)
        print("Gauze targets at rotor inlet (rig)   [reference span: " + ref_station + "]")
        print(f"  {'':<8}{'beta2':>8}{'MR':>8}{'W2':>9}{'P02R':>10}   | engine P02R profile:{'P02R':>9}{'-> MR':>8}")
        print(f"  {'':<8}{'[deg]':>8}{'[-]':>8}{'[m/s]':>9}{'[kPa]':>10}   | {'':<19}{'[kPa]':>9}{'[-]':>8}")
        for i, n in enumerate(names):
            print(f"  {n:<8}{beta_s[i]:>8.2f}{MR_s[i]:>8.3f}{W_rig[i]:>9.2f}{P02R_rig[i] * 1e-3:>10.3f}"
                  f"   | {'':<19}{P02R_eng[i] * 1e-3:>9.3f}{M_a[i]:>8.3f}")
        print(f"  Reference span ({ref_station}) vs meanline test: MR {MR_s[k_ref]:.3f}/{MR_test:.3f}, "
              f"W2 {W_rig[k_ref]:.2f}/{W_test:.2f} m/s, P02R {P02R_rig[k_ref] * 1e-3:.3f}/{P02_test * 1e-3:.3f} kPa")
        print(line)

    return results


if __name__ == "__main__":
    dimensionless_scaling(T02_test=300.0, D_test=1.0, verbose=True)