import math
import cantera as ct

gas = ct.Solution("air.yaml")
R = 287.05  # [J/(kg*K)]


def props(T, P):
  gas.TP = T, P
  cp = gas.cp_mass
  gamma = cp / gas.cv_mass
  return gamma, cp, (gamma - 1.0) / gamma, gas.viscosity


def solve_station2_testing(T02, P02, Vx2, alpha2_deg=75.5, n_iter=5):
  V2 = Vx2 / math.cos(math.radians(alpha2_deg))

  # Initial guess at T02 (same as static_from_total / stagnation_state)
  _, cp_m, k_m, _ = props(T02, P02)
  T2 = T02 - V2**2 / (2.0 * cp_m)
  P2 = P02 * (T2 / T02) ** (1.0 / k_m)

  # 5 mean-temperature property iterations matching the meanline solver
  for _ in range(n_iter):
    _, cp_m, k_m, _ = props(0.5 * (T02 + T2), P2)
    T2 = T02 - V2**2 / (2.0 * cp_m)
    P2 = P02 * (T2 / T02) ** (1.0 / k_m)

  gamma2, cp2, _, mu2 = props(T2, P2)
  rho2 = P2 / (R * T2)
  return dict(
      T2=T2,
      P2=P2,
      rho2=rho2,
      gamma2=gamma2,
      cp2=cp2,
      mu2=mu2,
  )


if __name__ == "__main__":
  print(solve_station2_testing(T02=1090, P02=148417.0603, Vx2=359.5968634
))