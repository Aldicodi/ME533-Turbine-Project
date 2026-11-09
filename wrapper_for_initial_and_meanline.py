import numpy as np
import matplotlib.pyplot as plt
from initial_analysis_V2 import initial_design_analysis
from meanline_1D_solver_V2 import meanline_1D
from radial_equilibrium_package import stack_stage_profile

RPM_range = np.linspace(10000, 25000, 5)
plt.figure()

for RPM in RPM_range:
    # ---------------- Design point selection ----------------
    design = initial_design_analysis(RPM_limit=RPM, plot_space=False)

    # ---------------- Meanline analysis ----------------
    meanline = meanline_1D(
        T01=design["T01"],
        P01=design["P01"],
        mdot=design["mdot"],
        rpm=design["RPM"],
        r_hub_2=design["r_hub"],
        r_tip_2=design["r_tip"],
        r_hub_3=design["r_hub"],
        r_tip_3=design["r_tip"],
        alpha2=75.0,
        beta3=-65.0,
        xi_stator=0.03,
        xi_rotor=0.07,
        cool_frac_stator=0.054,
        cool_frac_rotor=0.046,
    )
    
    # Change plot_results to True if you want the radial eq velocity triangle plt HTMLs. 
    # CAREFUL THO! It's a lotta files that could be gen'd if you have a lot of RPM setpoints
    full_profile = stack_stage_profile(meanline, "free", "free", plot_results=False, plot_name_modifier=f"{RPM}_RPM") 

    plt.scatter(RPM, 1e-6 * meanline["W_dot_shaft"], marker="o")
plt.xlabel("RPM [-]")
plt.ylabel("Work extraction [MW]")
plt.show()