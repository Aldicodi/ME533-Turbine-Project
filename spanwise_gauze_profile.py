import matplotlib.pyplot as plt
from dimensionless_analysis import dimensionless_scaling

# Rig scaling (meanline) and gauze targets at hub / mean / tip
res = dimensionless_scaling(verbose=False)
s = res["span"]

fig, ax1 = plt.subplots(figsize=(8, 5))
ax2 = ax1.twiny()
ax3 = ax1.twiny()
ax3.spines["top"].set_position(("outward", 45))

(line_p2,) = ax1.plot(s["P02R"] * 1e-3, s["r_norm"], color="black", marker="o",
                      label="$P_{02R}$ (engine Mach matched)")
(line_p2e,) = ax1.plot(s["P02R_engine_scaled"] * 1e-3, s["r_norm"], color="black", marker="o",
                       linestyle="--", fillstyle="none", label="$P_{02R}$ (engine profile scaled)")
(line_beta2,) = ax2.plot(s["beta2"], s["r_norm"], color="red", marker="s")
(line_W2,) = ax3.plot(s["MR"], s["r_norm"], color="blue", marker="v")
# (line_W2e,) = ax3.plot(s["MR_engine_scaled"], s["r_norm"], color="blue", marker="v",
#                        linestyle="--", fillstyle="none", label="$M_{2R}$ (engine profile scaled)")

ax1.set_ylabel("Position from hub along rotor blade [-]")
ax1.set_xlabel("Relative total pressure [kPa]", color="black")
ax2.set_xlabel("Relative inflow angle [deg]", color="red")
ax3.set_xlabel("Relative inflow Mach number [-]", color="blue")

ax1.tick_params(axis="x", colors="black")
ax2.tick_params(axis="x", colors="red")
ax3.tick_params(axis="x", colors="blue")

ax1.legend(handles=[line_p2, line_p2e], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
ax1.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()