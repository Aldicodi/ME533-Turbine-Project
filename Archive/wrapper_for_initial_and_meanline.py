import numpy as np
import matplotlib.pyplot as plt

from initial_analysis_V2 import initial_design_analysis
from Archive.meanline_1D_solver_withCoolingLoop import meanline_1D_cooled
from radial_equilibrium_package import stack_stage_profile

alpha2_range = np.linspace(70, 75, 20)
beta3_range = np.linspace(-70, -62, 20)
RPM_range = np.linspace(10000, 25000, 20)

A2_grid, B3_grid = np.meshgrid(alpha2_range, beta3_range, indexing='ij')

work_output1 = np.zeros((len(alpha2_range), len(beta3_range)))
work_output2 = np.zeros((len(alpha2_range), len(beta3_range)))
work_output3 = np.zeros((len(RPM_range)))

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(projection='3d')

for RPM_setpoint in np.array([15000, 20000]):
    design = initial_design_analysis(RPM_limit=RPM_setpoint)
    for i, alpha2 in enumerate(alpha2_range):
        for j, beta3 in enumerate(beta3_range):

            # ---------------- Meanline analysis ----------------
            meanline = meanline_1D_cooled(
                T01=design["T01"],
                P01=design["P01"],
                rpm=design["RPM"],
                r_hub_2=design["r_hub"],
                r_tip_2=design["r_tip"],
                alpha2=alpha2,
                beta3=beta3,
            )

            if RPM_setpoint == 15000: work_output1[i, j] = 1e-6 * meanline["W_dot_shaft"]
            else: work_output2[i, j] = 1e-6 * meanline["W_dot_shaft"]

#ax.plot_surface(A2_grid, B3_grid, work_output1, cmap='Blues', alpha=0.7, edgecolor='k', linewidth=0.5, label='15000 RPM')
ax.plot_surface(A2_grid, B3_grid, work_output2, cmap='Oranges', alpha=0.7, edgecolor='k', linewidth=0.5, label='20000 RPM')

ax.set_xlabel(r'Stator Exit Angle $\alpha_2$ [deg]')
ax.set_ylabel(r'Rotor Exit Rel. Angle $\beta_3$ [deg]')
ax.set_zlabel('Work Extraction [MW]')
ax.legend()

# ---------------- Find Maximum Work Conditions ----------------
# 15,000 RPM maximum
max_idx_1 = np.unravel_index(np.argmax(work_output1), work_output1.shape)
max_work_1 = work_output1[max_idx_1]
opt_alpha2_1 = alpha2_range[max_idx_1[0]]
opt_beta3_1 = beta3_range[max_idx_1[1]]

# 20,000 RPM maximum
max_idx_2 = np.unravel_index(np.argmax(work_output2), work_output2.shape)
max_work_2 = work_output2[max_idx_2]
opt_alpha2_2 = alpha2_range[max_idx_2[0]]
opt_beta3_2 = beta3_range[max_idx_2[1]]

# Print summary to console
print("=" * 55)
print(" HPT MAXIMUM WORK EXTRACTION SUMMARY".center(55))
print("=" * 55)
print(f"At 15,000 RPM Setpoint:")
print(f"  Maximum Work Output : {max_work_1:.3f} MW")
print(f"  Optimal Stator Angle (alpha_2) : {opt_alpha2_1:.2f}°")
print(f"  Optimal Rotor Angle  (beta_3)  : {opt_beta3_1:.2f}°")
print("-" * 55)
print(f"At 20,000 RPM Setpoint:")
print(f"  Maximum Work Output : {max_work_2:.3f} MW")
print(f"  Optimal Stator Angle (alpha_2) : {opt_alpha2_2:.2f}°")
print(f"  Optimal Rotor Angle  (beta_3)  : {opt_beta3_2:.2f}°")
print("=" * 55)


plt.figure()
for i, RPM in enumerate(RPM_range):
    # ---------------- Design point selection ----------------
    design = initial_design_analysis(RPM_limit=RPM, plot_space=False)

    # ---------------- Meanline analysis ----------------
    meanline_RPM = meanline_1D_cooled(
        T01=design["T01"],
        P01=design["P01"],
        rpm=design["RPM"],
        r_hub_2=design["r_hub"],
        r_tip_2=design["r_tip"],
    )
    
    # Change plot_results to True if you want the radial eq velocity triangle plt HTMLs. 
    # CAREFUL THO! It's a lotta files that could be gen'd if you have a lot of RPM setpoints
    full_profile = stack_stage_profile(meanline_RPM, "free", "free", plot_results=False, plot_name_modifier=f"{RPM}_RPM")

    work_output3[i] = 1e-6 * meanline_RPM["W_dot_shaft"]

plt.plot(RPM_range,work_output3, color="black")
plt.ylim([13.3, 13.4])
plt.xlabel("RPM [-]")
plt.ylabel("Work extraction [W]")


initial_design_analysis(
    RPM_limit = 18000,             # [RPM] Chosen design rotational speed
    S_overlap_U_limit = meanline["S"],
    plot_space = True,              # [bool] Toggle to display plot
    verbose = True,
)

plt.show()