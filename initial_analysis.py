import numpy as np
import matplotlib.pyplot as plt
import cantera as ct

T01 = 1850.0
P01 = 20e5
mdot = 30.0
P01_P3 = 4.1

u_mean_max = 500.0
AN2_max = 3.2e7

safety_factor_u = 1.05
safety_factor_AN2 = 1.05
u_mean_max_sf = u_mean_max / safety_factor_u
AN2_max_sf = AN2_max / safety_factor_AN2

gas = ct.Solution('air.yaml')
gas.TP = T01, P01
gamma = gas.cp_mass / gas.cv_mass
R = 287.05

term = (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
A_star = mdot * np.sqrt(T01) / (P01 * term * np.sqrt(gamma / R))
throat_to_pitch_ratio = 0.75

N_range = np.linspace(9000, 40000, 2000)
omega_range = N_range * (2.0 * np.pi / 60.0)
r_mean_c1 = u_mean_max / omega_range
r_mean_c1_sf = u_mean_max_sf / omega_range

blade_scaling_factors = np.linspace(6/97, 30/85, 3)
colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(blade_scaling_factors)))

# Radius limits
M_range = np.array([0.2, 0.4])

T1 = T01 / (1 + (gamma - 1) / 2 * M_range**2)
P1 = P01 * (T1 / T01) ** (gamma / (gamma - 1))
r_mean_max = np.sqrt(np.sqrt(R * T1 / gamma) * mdot / (P1 * M_range * 2 * np.pi * blade_scaling_factors[0]))
r_mean_min = np.sqrt(np.sqrt(R * T1 / gamma) * mdot / (P1 * M_range * 2 * np.pi * blade_scaling_factors[-1]))

r_limits = [r_mean_min[-1], r_mean_max[0]]
RPM_limit = 18000

S_optimal = 2 * np.pi / 3600 * (AN2_max_sf / (u_mean_max_sf ** 2)) # derived from where r from (AN^2)max = r from (u_mean)max


plt.figure(figsize=(9, 6))

plt.plot(N_range, r_mean_c1, label='$u_{mean} = 500$ m/s', color='black')

for i, S in enumerate(blade_scaling_factors):
    col = colors[i]
    r_mean_c2 = (1 / N_range) * np.sqrt(AN2_max / (2.0 * np.pi * S))
    r_mean_c2_sf = (1 / N_range) * np.sqrt(AN2_max_sf / (2.0 * np.pi * S))
    r_mean_choke = np.sqrt(A_star / (2.0 * np.pi * S * throat_to_pitch_ratio))

    plt.plot(N_range, r_mean_c2, color=col, alpha=0.6, label=f'$AN^2$ limit ($S$={S:.4f})' if i in [0, 2] else "")
    plt.axhline(y=r_mean_choke, color=col, linestyle=':', alpha=0.6)


r_mean_c2_optimal = (1 / N_range) * np.sqrt(AN2_max_sf / (2.0 * np.pi * S_optimal))
r_mean_choke_optimal = np.sqrt(A_star / (2.0 * np.pi * S_optimal * throat_to_pitch_ratio))
plt.plot(N_range, r_mean_c2_optimal, color='blue', label=f'Optimal $AN^2$ limit ($S$={S_optimal:.4f})')
plt.axhline(y=r_mean_choke_optimal, color='blue', linestyle=':')

r_choke_ref = np.sqrt(A_star / (2.0 * np.pi * blade_scaling_factors[-1] * throat_to_pitch_ratio))

N_intersect = np.sqrt((AN2_max * throat_to_pitch_ratio) / A_star)
N_intersect_sf = np.sqrt((AN2_max_sf * throat_to_pitch_ratio) / A_star)

N_part1 = np.linspace(9000, N_intersect, 500)
N_part1_sf = np.linspace(9000, N_intersect_sf, 500)
r_part1 = u_mean_max / (N_part1 * (2.0 * np.pi / 60.0))
r_part1_sf = u_mean_max_sf / (N_part1_sf * (2.0 * np.pi / 60.0))

r_m_selected = u_mean_max_sf / (2 * np.pi * RPM_limit / 60)

plt.plot(N_part1, r_part1, color='red', linestyle='--', label='Feasible Boundary')
plt.plot(N_part1_sf, r_part1_sf, color='red', linewidth=2, label='Feasible Boundary with Safety Margin')

r_u_intersect = u_mean_max / (N_intersect * (2.0 * np.pi / 60.0))
r_u_intersect_sf = u_mean_max_sf / (N_intersect * (2.0 * np.pi / 60.0))
plt.plot([N_intersect, N_intersect], [r_choke_ref, r_u_intersect], color='red', linestyle='--')
plt.plot([N_intersect_sf, N_intersect_sf], [r_choke_ref, r_u_intersect_sf], color='red', linewidth=2)

plt.plot([N_range[0], N_intersect],[r_choke_ref, r_choke_ref], color='red', linestyle='--')
plt.plot([N_range[0], N_intersect_sf],[r_choke_ref, r_choke_ref], color='red', linewidth=2)

plt.axhline(y=r_limits[0], color='grey', linestyle='--', label='Mean radius limits')
plt.axhline(y=r_limits[1], color='grey', linestyle='--')
plt.axvline(x=RPM_limit, color='grey', linestyle='--', label='RPM limit')

plt.scatter(RPM_limit, r_m_selected, color='black', marker='o', s=50, label='Selected Design Point')

plt.xlabel('Rotational Speed $N$ [RPM]')
plt.ylabel('Mean Radius $r_{mean}$ [m]')
plt.title('HPT Design Space')
plt.legend(loc='best')
plt.grid(True)
plt.show()

print(f"Rotational speed selected = {RPM_limit:.2f} RPM")
print(f"Mean radius selected = {r_m_selected:.4f} m")
print(f"Scaling factor calculated = {S_optimal:.4f}")
print(f"Blade height selected = {S_optimal * r_m_selected:.4f} m")

print(f"Hub radius = {r_m_selected - S_optimal * r_m_selected / 2:.4f} m")
print(f"Tip radius = {r_m_selected + S_optimal * r_m_selected / 2:.4f} m")
print(f"Hub-to-tip ratio = {(r_m_selected - S_optimal * r_m_selected / 2) / (r_m_selected + S_optimal * r_m_selected / 2):.4f}")