import numpy as np
import matplotlib.pyplot as plt
import cantera as ct

def initial_design_analysis(
    # --- Boundary Conditions & Operating Inputs ---
    T01 = 1850.0,                  # [K] Turbine inlet total temperature
    P01 = 20e5,                    # [Pa] Turbine inlet total pressure
    mdot = 30.0,                   # [kg/s] Core mass flow rate
    
    # --- Limits & Guessed / Picked Parameters ---
    u_mean_max = 500.0,            # [m/s] Maximum allowable mean blade speed
    AN2_max = 3.2e7,               # [m^2 rpm^2] Structural limit constraint
    RPM_limit = 21000,             # [RPM] Chosen design rotational speed
    safety_factor_u = 1.05,        # [-] Safety factor on blade speed
    safety_factor_AN2 = 1.05,      # [-] Safety factor on AN^2 structural limit
    throat_to_pitch_ratio = 0.75,  # [-] Blade throat-to-pitch ratio assumption
    
    # --- Sweep Ranges for Design Space ---
    N_min = 9000,                  # [RPM] Minimum sweep speed
    N_max = 40000,                 # [RPM] Maximum sweep speed
    blade_scaling_factors = np.array([6/97, 30/85]), # [-] S = h / r_mean range
    S_overlap_U_limit = None,                # [-] Optimal scaling factor (if None, will be calculated)
    plot_space = False,              # [bool] Toggle to display plot
    verbose = False,
):
    """
    Performs HPT initial design space analysis, evaluates constraints, 
    selects the design point based on RPM limit and safety factors, and 
    returns all critical geometric and operational parameters for subsequent steps.
    """
    # ---------------- Adjusted Limits with Safety Factors ----------------
    u_mean_max_sf = u_mean_max / safety_factor_u
    AN2_max_sf = AN2_max / safety_factor_AN2

    # ---------------- Gas Properties via Cantera ----------------
    gas = ct.Solution('air.yaml')
    gas.TP = T01, P01
    gamma = gas.cp_mass / gas.cv_mass
    R = 287.05

    # ---------------- Choking & Area Calculations ----------------
    term = (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
    A_star = mdot * np.sqrt(T01) / (P01 * term * np.sqrt(gamma / R))

    # ---------------- Optimal Scaling Factor ----------------
    if S_overlap_U_limit == None: S_overlap_U_limit = 2 * np.pi / 3600 * (AN2_max_sf / (u_mean_max_sf ** 2))
    S_min = blade_scaling_factors[0]
    S_max = blade_scaling_factors[-1]

    # ---------------- Selected Design Point Calculations ----------------
    omega_limit = RPM_limit * (2.0 * np.pi / 60.0)
    r_m_selected = u_mean_max_sf / omega_limit
    h_selected = S_overlap_U_limit * r_m_selected
    r_hub = r_m_selected - h_selected / 2.0
    r_tip = r_m_selected + h_selected / 2.0
    A_annulus = 2 * np.pi * r_m_selected * h_selected
    AN2_selected = A_annulus * (RPM_limit ** 2)

    # Choke and intersection checks
    r_mean_choke_optimal = np.sqrt(A_star / (2.0 * np.pi * S_overlap_U_limit * throat_to_pitch_ratio))
    N_intersect = np.sqrt((AN2_max * throat_to_pitch_ratio) / A_star)
    N_intersect_sf = np.sqrt((AN2_max_sf * throat_to_pitch_ratio) / A_star)

    # Mach-based inlet limits for reference
    M_range = np.array([0.2, 0.4])
    T1 = T01 / (1 + (gamma - 1) / 2 * M_range**2)
    P1 = P01 * (T1 / T01) ** (gamma / (gamma - 1))
    r_mean_max = np.sqrt(np.sqrt(R * T1 / gamma) * mdot / (P1 * M_range * 2 * np.pi * S_min))
    r_mean_min = np.sqrt(np.sqrt(R * T1 / gamma) * mdot / (P1 * M_range * 2 * np.pi * S_max))
    r_limits = [r_mean_min[-1], r_mean_max[0]]

    # ---------------- Plotting Design Space ----------------
    if plot_space:
        N_range = np.linspace(N_min, N_max, 500)
        omega_range = N_range * (2.0 * np.pi / 60.0)
        S_styles = ['-.', (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]
        choke_styles = [(0, (1, 1)), (0, (1, 3)), (0, (1, 5))]

        plt.figure(figsize=(10, 6.5))

        # Choke limits
        r_mean_choke = np.sqrt(A_star / (2.0 * np.pi * blade_scaling_factors * throat_to_pitch_ratio))
        for i, S in enumerate(blade_scaling_factors):
            HtTR = (1 - S/2) / (1 + S/2)
            plt.axhline(y=r_mean_choke[i], color='black', linestyle=choke_styles[i], linewidth=1.0,
                        label=f'Choke limit (hub-to-tip ratio={HtTR:.2f})')

        # AN2 limits
        for i, S in enumerate(blade_scaling_factors):
            HtTR = (1 - S/2) / (1 + S/2)
            r_mean_AN2 = (1 / N_range) * np.sqrt(AN2_max / (2.0 * np.pi * S))
            plt.plot(N_range, r_mean_AN2, color='black', linestyle=S_styles[i], linewidth=1.0,
                    label=f'$AN^2$ limit (hub-to-tip ratio={HtTR:.2f})')

        # Blade speed limit
        r_mean_u = u_mean_max / omega_range
        plt.plot(N_range, r_mean_u, color='black', linestyle='-', linewidth=1.8,
                label=f'$u_{{mean}}$ = {u_mean_max:.0f} m/s')

        # Mean radius & RPM limits
        plt.axhline(y=r_limits[0], color='black', linestyle=(0, (8, 3, 1, 3)), linewidth=1.2,
                    label='Mean radius limits')
        plt.axhline(y=r_limits[1], color='black', linestyle=(0, (8, 3, 1, 3)), linewidth=1.2)
        plt.axvline(x=RPM_limit, color='black', linestyle=(0, (8, 3, 1, 3, 1, 3)), linewidth=1.2,
                    label='RPM limit')

        # # Optimal limits
        # r_mean_AN2_optimal = (1 / N_range) * np.sqrt(AN2_max_sf / (2.0 * np.pi * S_overlap_U_limit))
        # plt.plot(N_range, r_mean_AN2_optimal, color='blue', linestyle='-', linewidth=1.2,
        #         label=f'Optimal $AN^2$ limit with margin ($S$={S_overlap_U_limit:.3f})')
        # plt.axhline(y=r_mean_choke_optimal, color='blue', linestyle=':', linewidth=1.2,
        #             label='Optimal choke limit')

        # Feasible region boundary
        N_part1 = np.linspace(N_min, N_intersect, 500)
        N_part1_sf = np.linspace(N_min, N_intersect_sf, 500)
        r_part1 = u_mean_max / (N_part1 * (2.0 * np.pi / 60.0))
        r_part1_sf = u_mean_max_sf / (N_part1_sf * (2.0 * np.pi / 60.0))
        r_choke_ref = r_mean_choke[-1]

        plt.plot(N_part1, r_part1, color='red', linestyle='--', linewidth=1.4, label='Feasible boundary')
        plt.plot([N_intersect, N_intersect], [r_choke_ref, u_mean_max / (N_intersect * (2.0 * np.pi / 60.0))], color='red', linestyle='--', linewidth=1.4)
        plt.plot([N_min, N_intersect], [r_choke_ref, r_choke_ref], color='red', linestyle='--', linewidth=1.4)

        plt.plot(N_part1_sf, r_part1_sf, color='red', linestyle='-', linewidth=1.8, label='Feasible boundary with safety margin')
        plt.plot([N_intersect_sf, N_intersect_sf], [r_choke_ref, u_mean_max_sf / (N_intersect_sf * (2.0 * np.pi / 60.0))], color='red', linestyle='-', linewidth=1.8)
        plt.plot([N_min, N_intersect_sf], [r_choke_ref, r_choke_ref], color='red', linestyle='-', linewidth=1.8)

        # Selected design point scatter
        plt.scatter(RPM_limit, r_m_selected, color='black', marker='o', s=60, zorder=5, label='Selected design point')

        plt.xlabel('Rotational Speed $N$ [RPM]', fontsize=12)
        plt.ylabel('Mean Radius $r_{mean}$ [m]', fontsize=12)
        plt.legend(loc='upper right', fontsize=10, framealpha=1.0)
        plt.grid(True, color='lightgrey', linewidth=0.5)
        plt.ylim(0.05, 0.4)
        plt.tight_layout()

    # ---------------- Package Critical Outputs ----------------
    design_outputs = {
        "RPM": RPM_limit,
        "omega": omega_limit,
        "r_mean": r_m_selected,
        "h": h_selected,
        "r_hub": r_hub,
        "r_tip": r_tip,
        "hub_to_tip_ratio": r_hub / r_tip,
        "A_annulus": A_annulus,
        "S_overlap_U_limit": S_overlap_U_limit,
        "u_mean": u_mean_max_sf,
        "AN2": AN2_selected,
        "A_star": A_star,
        "gamma": gamma,
        "R": R,
        "T01": T01,
        "P01": P01,
        "mdot": mdot
    }

    if verbose:
        # ---------------- Print Summary Report ----------------
        line = '-' * 62
        print(line)
        print('HPT DESIGN POINT SELECTION SUMMARY'.center(62))
        print(line)
        print('Inputs & Guessed Parameters')
        print(f'  T01 / P01 / mdot                 = {T01:.0f} K / {P01/1e5:.1f} bar / {mdot:.1f} kg/s')
        print(f'  gamma (at T01, P01)              = {gamma:.4f}')
        print(f'  Max mean blade speed (with SF)   = {u_mean_max:.1f} m/s ({u_mean_max_sf:.1f} m/s)')
        print(f'  Max AN2 (with SF)                = {AN2_max:.3e} ({AN2_max_sf:.3e}) m2 rpm2')
        print(f'  Safety factors (u / AN2)         = {safety_factor_u:.2f} / {safety_factor_AN2:.2f}')
        print(f'  Throat-to-pitch ratio            = {throat_to_pitch_ratio:.2f}')
        print(line)
        print('Limits')
        print(f'  Choke throat area A*             = {A_star:.5f} m2')
        print(f'  Max speed at AN2/choke corner    = {N_intersect:.0f} RPM ({N_intersect_sf:.0f} RPM with SF)')
        print(f'  Mean radius limits (Mach-based)  = {r_limits[0]:.4f} - {r_limits[1]:.4f} m')
        print(line)
        print('Selected Design Point Outputs')
        print(f'  Rotational speed (RPM)           = {RPM_limit:.0f} RPM')
        print(f'  Mean radius                      = {r_m_selected:.4f} m')
        print(f'  Mean blade speed                 = {u_mean_max_sf:.1f} m/s')
        # print(f'  Scaling factor S = h/r_mean      = {S_overlap_U_limit:.4f}')
        print(f'  Blade height (h)                 = {h_selected:.4f} m')
        print(f'  Hub radius                       = {r_hub:.4f} m')
        print(f'  Tip radius                       = {r_tip:.4f} m')
        print(f'  Hub-to-tip ratio                 = {r_hub / r_tip:.4f}')
        print(f'  Annulus area                     = {A_annulus:.5f} m2')
        print(f'  AN2 achieved                     = {AN2_selected:.3e} m2 rpm2 ({AN2_selected / AN2_max * 100:.1f}% of limit)')
        print(line)
        print('Feasibility Checks')
        print(f'  RPM below AN2/choke corner (SF)  : {"OK" if RPM_limit <= N_intersect_sf else "VIOLATED"}')
        print(f'  Radius within Mach-based limits  : {"OK" if r_limits[0] <= r_m_selected <= r_limits[1] else "VIOLATED"}')
        print(f'  Radius above choke radius        : {"OK" if r_m_selected >= r_mean_choke_optimal else "VIOLATED"} (choke r = {r_mean_choke_optimal:.4f} m)')
        print(line)

    if plot_space:
        plt.show()

    return design_outputs


if __name__ == "__main__":
    # Execute analysis and store parameters for your 1D meanline solver workflow
    design_parameters = initial_design_analysis(plot_space=True, verbose=True)