import csv
import numpy as np
from cadquery.vis import show
import cantera as ct

from radial_equilibrium_package import stack_stage_profile

from initial_analysis_V2 import initial_design_analysis
from meanline_1D_solver_Cooling_and_KOconvergence import meanline_KO_converged

from airfoil_generation_package import get_control_points, plot_airfoil

from cfd_analysis_package import make_domain, export_domain, make_blade_3d, export_blade

from CFD_Post import mis_distribution, plot_mis, yplus_distribution, plot_yplus


# Must be identical to the BLADES dict used in the sweep
BLADES = dict(
    stator_N=45, stator_chord=0.050, stator_stagger=45.0, stator_t_max_c=0.20, stator_t_te=1.0e-3,
    rotor_N=62, rotor_chord=0.038, rotor_stagger=40.0, rotor_t_max_c=0.20, rotor_t_te=1.0e-3,
    rotor_tip_clearance=0.01, rotor_shrouded=True,
)
DESIGN_VARS = ("alpha2", "beta3", "rpm", "stator_chord", "rotor_chord")


def load_case_params(path: str, case_id: int) -> dict:
    """Pull the 5 design variables for one case out of the results CSV."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        idx_col = reader.fieldnames[0]              # the unnamed index column
        for row in reader:
            if int(row[idx_col]) == case_id:
                return {k: float(row[k]) for k in DESIGN_VARS}
    raise KeyError(f"case {case_id} not found in {path}")


def rerun_case(params: dict) -> tuple[dict, dict]:
    """Reproduce the sweep's call chain; returns (design, sol)."""
    design = initial_design_analysis(RPM_limit=params["rpm"], plot_space=False)

    args = dict(BLADES)
    args.update(
        T01=design["T01"],
        P01=design["P01"],
        rpm=design["RPM"],
        r_hub_2=design["r_hub"],
        r_tip_2=design["r_tip"],
    )
    args.update(params)                             # sampled values win, same as the sweep

    # No try/except here: if it fails you want to see the traceback
    sol = meanline_KO_converged(verbose=False, **args)
    return design, sol

def relative_total_conditions(gas, T, p, w, tol=1e-6, max_iter=50):
    """
    Relative-frame total pressure and temperature from a static state and relative speed.
    gas: a cantera Solution already holding the right composition. T [K], p [Pa], w [m/s].
    """
    gas.TP = T, p                                    # static state at rotor inlet
    s0 = gas.entropy_mass
    h0_rel = gas.enthalpy_mass + 0.5 * w**2          # relative stagnation enthalpy

    # Isentropic compression to h0_rel: at constant s, dh = dp / rho
    p_guess = p
    for _ in range(max_iter):
        gas.SP = s0, p_guess
        dh = h0_rel - gas.enthalpy_mass
        if abs(dh) < tol:
            break
        p_guess += gas.density * dh
    else:
        raise RuntimeError("Relative total state did not converge")

    return gas.P, gas.T                              # p0_rel [Pa], T0_rel [K]


if __name__ == "__main__":
    # Pull in the final design from the CSV
    params = load_case_params("final_design.csv", 14486)
    design, sol = rerun_case(params)


    # Stack! 
    spanwise = stack_stage_profile(sol, "free", "free", True, verbose=True, plot_name_modifier="finalMeanlineTest")

    # Show relative total pressure to inform the CFD case
    gas = ct.Solution('air.yaml')
    p02_rel, T02_rel = relative_total_conditions(gas, spanwise["station2"]["T"][51], spanwise["station2"]["p"][51], spanwise["station2"]["w"][51])
    print(f"Rotor mean inlet BC: p02_rel = {p02_rel:.0f} Pa, T02_rel = {T02_rel:.1f} K")

    p03_rel, T03_rel = relative_total_conditions(gas, spanwise["station3"]["T"][51], spanwise["station3"]["p"][51], spanwise["station3"]["w"][51])
    print(f"Rotor mean exit prediction: p03_rel = {p03_rel:.0f} Pa, T03_rel = {T03_rel:.1f} K")

    # Expose stag pressure loss
    print(f"p02_abs = {spanwise["station2"]["p0"][51]:.0f} Pa, T02_abs = {spanwise["station2"]["T0"][51]:.1f} K")
    print(f"p03_abs = {spanwise["station3"]["p0"][51]:.0f} Pa, T03_abs = {spanwise["station3"]["T0"][51]:.1f} K")
    p0_ratio_stator = spanwise["station2"]["p0"][51] / 2e6
    p0_ratio_rotor = p03_rel / p02_rel
    print(f"Stator stag ratio: {p0_ratio_stator:.4f}, Rotor stag ratio {p0_ratio_rotor:.4f}")
    

    # Generate all of the airfoils
    # meanline airfoils
    meanline_stator_control_points = get_control_points(
        0, 
        sol["alpha2"], 
        0.002, 
        0.0005, 
        BLADES["stator_N"], 
        sol["R2"], 
        BLADES["stator_stagger"] + 5, 
        1, 
        BLADES["stator_chord"] * np.cos(np.deg2rad(BLADES["stator_stagger"])), 
        40)
    meanline_rotor_control_points = get_control_points(
        sol["beta2"], 
        sol["beta3"], 
        0.001, 
        0.0005, 
        BLADES["rotor_N"], 
        sol["R3"], 
        BLADES["rotor_stagger"] - 1.5, 
        5, 
        0.038 * np.sqrt(2) / 2, 
        40)
    
    # Hub airfoils
    hub_stator_control_points = get_control_points(
        0, 
        spanwise["station2"]["alpha"][0], 
        0.002, 
        0.0005, 
        BLADES["stator_N"], 
        spanwise["station2"]["r"][0], 
        BLADES["stator_stagger"] + 5, 
        1, 
        BLADES["stator_chord"] * np.cos(np.deg2rad(BLADES["stator_stagger"])), 
        40)
    hub_rotor_control_points = get_control_points(
        spanwise["station2"]["beta"][0], 
        spanwise["station3"]["beta"][0], 
        0.001, 
        0.0005, 
        BLADES["rotor_N"], 
        spanwise["station3"]["r"][0], 
        BLADES["rotor_stagger"] - 7, 
        5, 
        0.038 * np.sqrt(2) / 2, 
        25)

    # Tip airfoils
    tip_stator_control_points = get_control_points(
        0, 
        spanwise["station2"]["alpha"][100], 
        0.002, 
        0.0005, 
        BLADES["stator_N"], 
        spanwise["station2"]["r"][100], 
        BLADES["stator_stagger"] + 5, 
        1, 
        BLADES["stator_chord"] * np.cos(np.deg2rad(BLADES["stator_stagger"])), 
        40)
    tip_rotor_control_points = get_control_points(
        spanwise["station2"]["beta"][100], 
        spanwise["station3"]["beta"][100], 
        0.001, 
        0.0005, 
        BLADES["rotor_N"], 
        spanwise["station3"]["r"][100], 
        BLADES["rotor_stagger"], 
        5, 
        0.038 * np.sqrt(2) / 2, 
        40)

    # Plot all (pretty pics)
    plot_airfoil(hub_stator_control_points, "stator_hub")
    plot_airfoil(meanline_stator_control_points, "stator_meanline")
    plot_airfoil(tip_stator_control_points, "stator_tip")
    
    plot_airfoil(hub_rotor_control_points, "rotor_hub")
    plot_airfoil(meanline_rotor_control_points, "rotor_meanline")    
    plot_airfoil(tip_rotor_control_points, "rotor_tip")

    # Some sanity checks
    #print(sol["R2"])
    #print(sol["R3"])
    #print(f"hub2: {spanwise["station2"]["r"][0]: .4f} tip2: {spanwise["station2"]["r"][100]: .4f}")
    #print(f"hub3: {spanwise["station3"]["r"][0]: .4f} tip3: {spanwise["station3"]["r"][100]: .4f}")


    # Now generate the 2D domains (note that CADQuery spits out files in mm)
    face_rotor_hub, edges_meanline, camber_meanline = make_domain(hub_rotor_control_points, 1, 1)
    face_rotor_meanline, edges_meanline, camber_meanline = make_domain(meanline_rotor_control_points, 1, 1)
    face_rotor_tip, edges_meanline, camber_meanline = make_domain(tip_rotor_control_points, 1, 1)
    face_stator_hub, edges_meanline, camber_meanline = make_domain(hub_stator_control_points, 1, 1)
    face_stator_meanline, edges_meanline, camber_meanline = make_domain(meanline_stator_control_points, 1, 1)
    face_stator_tip, edges_meanline, camber_meanline = make_domain(tip_stator_control_points, 1, 1)

    show(face_stator_meanline)
    show(face_rotor_meanline)

    export_domain(face_rotor_hub, "CFD_domains/rotor_hub.step")
    export_domain(face_rotor_meanline, "CFD_domains/rotor_meanline.step")
    export_domain(face_rotor_tip, "CFD_domains/rotor_tip.step")
    export_domain(face_stator_hub, "CFD_domains/stator_hub.step")
    export_domain(face_stator_meanline, "CFD_domains/stator_meanline.step")
    export_domain(face_stator_tip, "CFD_domains/stator_tip.step")

    solid_stator, wires_stator = make_blade_3d([hub_stator_control_points, meanline_stator_control_points, tip_stator_control_points],
                                               [spanwise["station2"]["r"][0], sol["R2"], spanwise["station2"]["r"][100]],
                                               n_blades=BLADES["stator_N"])
    solid_rotor, wires_rotor = make_blade_3d([hub_rotor_control_points, meanline_rotor_control_points, tip_rotor_control_points],
                                               [spanwise["station3"]["r"][0], sol["R3"], spanwise["station3"]["r"][100]],
                                               n_blades=BLADES["rotor_N"])
    
    show(solid_stator)
    show(solid_rotor)
    export_blade(solid_stator, "CFD_domains/stator_vane.step")
    export_blade(solid_rotor, "CFD_domains/rotor_blade.step")


# Scratchpad for generating paper quantities
    gas = ct.Solution("air.yaml")

    p01=2e6
    T01=1850

    res = mis_distribution("C:/Users/aldic/Downloads/fr_pressure_distro_stator", meanline_stator_control_points, 0.002, 0.0005,
                       gas, p0=p01, T0=T01, axial=True)
    plot_mis({"Stator meanline": res}, "cfd_post_outputs/mis_stator.html", axial=True)

    p01=1244176
    T01=1638.2
    
    res = mis_distribution("C:/Users/aldic/Downloads/fr_pressure_distro_rotor", meanline_rotor_control_points, 0.001, 0.0005,
                       gas, p0=p01, T0=T01, axial=True)
    plot_mis({"Rotor meanline": res}, "cfd_post_outputs/mis_rotor.html", axial=True)

    yp = yplus_distribution("C:/Users/aldic/Downloads/rotor_yplus.csv", meanline_rotor_control_points)
    plot_yplus({"rotor mean": yp}, "cfd_post_outputs/yplus_rotor.html")

    yp = yplus_distribution("C:/Users/aldic/Downloads/stator_yplus.csv", meanline_stator_control_points)
    plot_yplus({"stator mean": yp}, "cfd_post_outputs/yplus_stator.html")