import numpy as np
import matplotlib.pyplot as plt

from initial_analysis_V2 import initial_design_analysis
from meanline_1D_solver_Cooling_and_KOconvergence import meanline_KO_converged
from radial_equilibrium_package import stack_stage_profile

rng = np.random.default_rng()
# =====================================================================================
# Settings
# =====================================================================================
# Baseline blade geometry (tip clearance is fixed at 1% of span)
BLADES = dict(
    stator_N=45, stator_chord=0.050, stator_stagger=45.0, stator_t_max_c=0.20, stator_t_te=1.0e-3,
    rotor_N=62, rotor_chord=0.038, rotor_stagger=40.0, rotor_t_max_c=0.20, rotor_t_te=1.0e-3,
    rotor_tip_clearance=0.01, rotor_shrouded=True,
)
ALPHA2_BASE, BETA3_BASE = 73.6, -65.2   # [deg] angles used in the rpm / geometry sweeps
RPM_BASE = 24000                        # [RPM] speed used in the geometry sweeps

# Sweep ranges (uniform)
alpha2_range = np.linspace(65, 75, 20)
beta3_range = np.linspace(-70, -62, 20)
RPM_setpoints = [15000, 20000]                     # one alpha2-beta3 surface per speed
RPM_range = np.linspace(10000, 25000, 20)
stator_chord_range = np.linspace(0.035, 0.080, 15)  # [m]
rotor_chord_range = np.linspace(0.025, 0.060, 15)   # [m]
stator_N_range = np.arange(25, 71, 3)
stator_stagger_range = np.linspace(35, 55, 11)     # [deg] from axial
rotor_stagger_range = np.linspace(20, 40, 11)      # [deg] from axial
rotor_N_range = np.arange(35, 96, 4)

# ---- Choose which parts to run (True = run, False = skip) ----
RUN_ANGLE_SWEEP = False        # 1.  alpha2 x beta3 surfaces at each RPM_setpoint      (~800 runs)
RUN_RPM_SWEEP = False          # 2.  rpm line sweep                                     (~20 runs)
RUN_CHORD_SWEEP = False        # 3.  stator x rotor chord contours                      (~225 runs)
RUN_BLADE_COUNT_SWEEP = False  # 4.  stator and rotor blade count lines                 (~30 runs)
RUN_STAGGER_SWEEP = False      # 4b. stagger contours + individual stagger plots        (~140 runs)
RUN_OPTIMIZATION = True      # 5.  full 5-variable grid search + refinement   (7,776+ runs, minutes)

RUN_RADIAL_EQ = False   # True: run stack_stage_profile at every rpm point (slow, writes files if plotting)

# # Combined design search (section 5): coarse grid over all five variables, then local refinement
# OPT_GRID = dict(                         # (min, max, number of grid points); runs = product of the counts
#     alpha2=(70.0, 76.0, 6),              # [deg]
#     beta3=(-70.0, -58.0, 6),             # [deg]
#     rpm=(15000.0, 24000.0, 6),           # [RPM]
#     stator_chord=(0.035, 0.080, 6),      # [m]
#     rotor_chord=(0.025, 0.060, 6),       # [m]
# )
# # Constraints. Without them the best efficiency sits on the highest-rpm / shortest-chord bounds,
# # because the loss model has no stress or cooling limit. Set to None to switch one off.
# MIN_WORK_MW = 6      # [MW] minimum shaft power
# MAX_AN2 = 3.2e7         # [m2 rpm2] blade stress limit, A3 * rpm^2
# REFINE = True           # Nelder-Mead refinement from the best grid point (needs scipy)
# OPT_CSV = "design_search_all_points.csv"   # every evaluated point (grid + refinement) is saved here

# Combined design search (section 5): 5D Latin Hypercube / Random sampling over all five variables
OPT_BOUNDS = dict(  # (min, max) for each variable
    alpha2=(68.0, 78.0),  # [deg]
    beta3=(-72.0, -58.0),  # [deg]
    rpm=(15000.0, 24000.0),  # [RPM]
    stator_chord=(0.030, 0.065),  # [m]
    rotor_chord=(0.020, 0.045),  # [m]
)
N_SAMPLES = (
    30_000  # total joint 5D design combinations to evaluate (try 15,000–30,000)
)
RPM_STEP = 100.0  # [RPM] snap rpm to nearest step so design_cache stays fast (set None for continuous)
ANGLES_STEP = 0.5 # [deg]
CHORD_STEP = 0.001 # [m]
SAMPLE_SEED = 42  # integer seed for reproducibility (or None)

MIN_WORK_MW = 6  # [MW] minimum shaft power
MAX_AN2 = 3.2e7  # [m2 rpm2] blade stress limit, A3 * rpm^2
REFINE = False  # False when building a Pareto surface; True to polish only the single max-eta point
OPT_CSV = "design_search_all_points_3.csv"

def run_meanline(design, **kw):
    """Converged Kacker-Okapuu meanline at one design point; returns None if it has no solution."""
    args = dict(BLADES)
    args.update(T01=design["T01"], P01=design["P01"], rpm=design["RPM"],
                r_hub_2=design["r_hub"], r_tip_2=design["r_tip"],
                alpha2=ALPHA2_BASE, beta3=BETA3_BASE)
    args.update(kw)
    try:
        return meanline_KO_converged(verbose=False, **args)
    except (ValueError, ZeroDivisionError):   # e.g. no P2 bracket for this angle/speed combination
        return None


def outputs(sol):
    """Quantities stored for every sweep point (NaN where the case did not solve)."""
    if sol is None:
        return dict(work=np.nan, eta_tt=np.nan, eta_ts=np.nan, Y_S=np.nan, Y_R=np.nan, M3R=np.nan,
                    Ys_S=np.nan, Ys_R=np.nan, extrap=np.nan)
    # Stage efficiency from the turbine inlet total pressure P01 (includes stator loss)
    g = 0.5 * (sol["gamma2"] + sol["gamma3"])
    gp = (g - 1.0) / g
    d_eta = sol.get("d_eta_tip", 0.0)
    dT0 = sol["T02"] - sol["T03"]
    eta_tt = dT0 / (sol["T02"] * (1.0 - (sol["P03"] / sol["P01"]) ** gp)) * (1.0 - d_eta)
    eta_ts = dT0 / (sol["T02"] * (1.0 - (sol["P3"] / sol["P01"]) ** gp)) * (1.0 - d_eta)
    return dict(work=1e-6 * sol["W_dot_shaft"], eta_tt=eta_tt, eta_ts=eta_ts,
                Y_S=sol["Y_stator"], Y_R=sol["Y_rotor"], M3R=sol["M3R"],
                Ys_S=sol["KO_stator"]["Y_s"], Ys_R=sol["KO_rotor"]["Y_s"],
                extrap=float(not sol.get("KO_valid", True)))  # 1 = rotor outside the reaction-impulse chart range


def best(grid, x, y=None):
    """Location of the maximum of a (possibly NaN-containing) 1D or 2D result."""
    if np.all(np.isnan(grid)):
        return None
    idx = np.unravel_index(np.nanargmax(grid), grid.shape)
    return (grid[idx], x[idx[0]]) if y is None else (grid[idx], x[idx[0]], y[idx[1]])


# =====================================================================================
# 1. Blade angles: alpha2 x beta3 surfaces at each rpm setpoint
# =====================================================================================
if RUN_ANGLE_SWEEP:
    A2_grid, B3_grid = np.meshgrid(alpha2_range, beta3_range, indexing='ij')
    angle_results = {}
    for rpm in RPM_setpoints:
        design = initial_design_analysis(RPM_limit=rpm, plot_space=False)
        res = {k: np.full(A2_grid.shape, np.nan) for k in outputs(None)}
        for i, alpha2 in enumerate(alpha2_range):
            for j, beta3 in enumerate(beta3_range):
                for k, v in outputs(run_meanline(design, alpha2=alpha2, beta3=beta3)).items():
                    res[k][i, j] = v
        angle_results[rpm] = res

    fig = plt.figure(figsize=(15, 6))
    cmaps = ['Blues', 'Oranges', 'Greens', 'Purples']
    for n, (key, label) in enumerate([("work", "Work Extraction [MW]"), ("eta_tt", r"$\eta_{tt}$ [-]")]):
        ax = fig.add_subplot(1, 2, n + 1, projection='3d')
        for c, rpm in enumerate(RPM_setpoints):
            ax.plot_surface(A2_grid, B3_grid, angle_results[rpm][key], cmap=cmaps[c % 4],
                            alpha=0.7, edgecolor='k', linewidth=0.3)
            ax.plot([], [], color=plt.get_cmap(cmaps[c % 4])(0.7), label=f"{rpm:.0f} RPM")  # legend proxy
        ax.set_xlabel(r'Stator Exit Angle $\alpha_2$ [deg]')
        ax.set_ylabel(r'Rotor Exit Rel. Angle $\beta_3$ [deg]')
        ax.set_zlabel(label)
        ax.legend()
    fig.suptitle("Blade angle sweep (Kacker-Okapuu losses converged at every point; blank = no solution)")
    fig.tight_layout()

    print("=" * 62)
    print(" HPT BLADE ANGLE SWEEP SUMMARY".center(62))
    print("=" * 62)
    for rpm in RPM_setpoints:
        r = angle_results[rpm]
        print(f"At {rpm:,.0f} RPM  ({np.isnan(r['work']).sum()} of {r['work'].size} points have no solution; "
              f"{int(np.nansum(r['extrap']))} use extrapolated rotor profile loss)")
        for key, name, unit in [("work", "Maximum work", "MW"), ("eta_tt", "Maximum eta_tt", "")]:
            b = best(r[key], alpha2_range, beta3_range)
            if b is None:
                print(f"  {name}: no solution"); continue
            i, j = np.argwhere(r[key] == b[0])[0]
            print(f"  {name:<15}: {b[0]:.4f} {unit}  at alpha2 = {b[1]:.2f} deg, beta3 = {b[2]:.2f} deg"
                  f"  (work {r['work'][i, j]:.3f} MW, eta_tt {r['eta_tt'][i, j]:.4f})")
        print("-" * 62)

# =====================================================================================
# 2. Rotational speed sweep (initial design re-run at every speed)
# =====================================================================================
if RUN_RPM_SWEEP:
    rpm_res = {k: np.full(len(RPM_range), np.nan) for k in outputs(None)}
    for i, RPM in enumerate(RPM_range):
        design = initial_design_analysis(RPM_limit=RPM, plot_space=False)
        sol = run_meanline(design)
        for k, v in outputs(sol).items():
            rpm_res[k][i] = v
        if RUN_RADIAL_EQ and sol is not None:
            # Change plot_results to True if you want the radial eq velocity triangle plt HTMLs.
            # CAREFUL THO! It's a lotta files that could be gen'd if you have a lot of RPM setpoints
            stack_stage_profile(sol, "free", "free", plot_results=False, plot_name_modifier=f"{RPM:.0f}_RPM")

    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    axs[0, 0].plot(RPM_range, rpm_res["work"], 'k-o', ms=3); axs[0, 0].set_ylabel("Work extraction [MW]")
    axs[0, 1].plot(RPM_range, rpm_res["eta_tt"], 'k-o', ms=3, label=r"$\eta_{tt}$")
    axs[0, 1].plot(RPM_range, rpm_res["eta_ts"], 'k--s', ms=3, label=r"$\eta_{ts}$")
    axs[0, 1].set_ylabel("Efficiency [-]"); axs[0, 1].legend()
    axs[1, 0].plot(RPM_range, rpm_res["Y_S"], 'b-o', ms=3, label="Stator")
    axs[1, 0].plot(RPM_range, rpm_res["Y_R"], 'r-o', ms=3, label="Rotor")
    axs[1, 0].set_ylabel("Kacker-Okapuu Y [-]"); axs[1, 0].legend()
    axs[1, 1].plot(RPM_range, rpm_res["M3R"], 'k-o', ms=3); axs[1, 1].axhline(1.0, color='gray', ls=':')
    axs[1, 1].set_ylabel(r"Rotor exit $M_{3,rel}$ [-]")
    for ax in axs[1]:
        ax.set_xlabel("RPM [-]")
    fig.suptitle(rf"Speed sweep ($\alpha_2$ = {ALPHA2_BASE:.0f}°, $\beta_3$ = {BETA3_BASE:.0f}°)")
    fig.tight_layout()

# Initial design at RPM_BASE, shared by the chord, blade count and stagger sweeps
design = initial_design_analysis(RPM_limit=RPM_BASE, plot_space=False)

# =====================================================================================
# 3. Chord sweep: stator chord x rotor chord at RPM_BASE (blade counts fixed)
# =====================================================================================
if RUN_CHORD_SWEEP:
    CS_grid, CR_grid = np.meshgrid(stator_chord_range, rotor_chord_range, indexing='ij')
    chord_res = {k: np.full(CS_grid.shape, np.nan) for k in outputs(None)}
    for i, cs in enumerate(stator_chord_range):
        for j, cr in enumerate(rotor_chord_range):
            for k, v in outputs(run_meanline(design, stator_chord=cs, rotor_chord=cr)).items():
                chord_res[k][i, j] = v

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (key, label) in zip(axs, [("eta_tt", r"$\eta_{tt}$ [-]"), ("Y_S", r"$Y_{stator}$ [-]"),
                                      ("Y_R", r"$Y_{rotor}$ [-]")]):
        cf = ax.contourf(1e3 * CS_grid, 1e3 * CR_grid, chord_res[key], levels=20, cmap='viridis')
        fig.colorbar(cf, ax=ax, label=label)
        ax.set_xlabel("Stator chord [mm]"); ax.set_ylabel("Rotor chord [mm]")
    fig.suptitle(f"Chord sweep at {RPM_BASE:,.0f} RPM "
                 f"(N = {BLADES['stator_N']}/{BLADES['rotor_N']}, tip clearance 1% span)")
    fig.tight_layout()

# =====================================================================================
# 4. Blade count sweep at RPM_BASE (chords fixed): each row varied on its own
# =====================================================================================
if RUN_BLADE_COUNT_SWEEP:
    Ns_res = {k: np.full(len(stator_N_range), np.nan) for k in outputs(None)}
    Nr_res = {k: np.full(len(rotor_N_range), np.nan) for k in outputs(None)}
    for i, N in enumerate(stator_N_range):
        for k, v in outputs(run_meanline(design, stator_N=int(N))).items():
            Ns_res[k][i] = v
    for i, N in enumerate(rotor_N_range):
        for k, v in outputs(run_meanline(design, rotor_N=int(N))).items():
            Nr_res[k][i] = v

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    axs[0].plot(stator_N_range, Ns_res["Y_S"], 'b-o', ms=3, label=r"$Y_{stator}$ (vary $N_{stator}$)")
    axs[0].plot(rotor_N_range, Nr_res["Y_R"], 'r-o', ms=3, label=r"$Y_{rotor}$ (vary $N_{rotor}$)")
    axs[0].set_xlabel("Number of blades [-]"); axs[0].set_ylabel("Kacker-Okapuu Y [-]"); axs[0].legend()
    axs[1].plot(stator_N_range, Ns_res["eta_tt"], 'b-o', ms=3, label=r"vary $N_{stator}$")
    axs[1].plot(rotor_N_range, Nr_res["eta_tt"], 'r-o', ms=3, label=r"vary $N_{rotor}$")
    axs[1].set_xlabel("Number of blades [-]"); axs[1].set_ylabel(r"$\eta_{tt}$ [-]"); axs[1].legend()
    fig.suptitle(f"Blade count sweep at {RPM_BASE:,.0f} RPM "
                 f"(chords {1e3*BLADES['stator_chord']:.0f}/{1e3*BLADES['rotor_chord']:.0f} mm)")
    fig.tight_layout()

# =====================================================================================
# 4b. Stagger sweep: stator stagger x rotor stagger at RPM_BASE (chords and counts fixed)
# Stagger sets the axial chord b = c*cos(stagger). In Kacker-Okapuu it enters only through
# K3 = (b/H)^2 in the secondary-loss compressibility factor K_s, so expect small changes.
# =====================================================================================
if RUN_STAGGER_SWEEP:
    SS_grid, SR_grid = np.meshgrid(stator_stagger_range, rotor_stagger_range, indexing='ij')
    stag_res = {k: np.full(SS_grid.shape, np.nan) for k in outputs(None)}
    for i, xs in enumerate(stator_stagger_range):
        for j, xr in enumerate(rotor_stagger_range):
            for k, v in outputs(run_meanline(design, stator_stagger=xs, rotor_stagger=xr)).items():
                stag_res[k][i, j] = v

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (key, label) in zip(axs, [("eta_tt", r"$\eta_{tt}$ [-]"), ("Ys_S", r"Stator secondary $Y_s$ [-]"),
                                    ("Ys_R", r"Rotor secondary $Y_s$ [-]")]):
        cf = ax.contourf(SS_grid, SR_grid, stag_res[key], levels=20, cmap='viridis')
        fig.colorbar(cf, ax=ax, label=label)
        ax.set_xlabel("Stator stagger [deg]"); ax.set_ylabel("Rotor stagger [deg]")
    fig.suptitle(f"Stagger sweep at {RPM_BASE:,.0f} RPM "
                f"(chords {1e3*BLADES['stator_chord']:.0f}/{1e3*BLADES['rotor_chord']:.0f} mm, "
                f"N = {BLADES['stator_N']}/{BLADES['rotor_N']})")
    fig.tight_layout()

# =====================================================================================
# Summary of the individual sweeps that were run
# =====================================================================================
if any([RUN_RPM_SWEEP, RUN_CHORD_SWEEP, RUN_BLADE_COUNT_SWEEP, RUN_STAGGER_SWEEP]):
    print(" SPEED / GEOMETRY SWEEP SUMMARY".center(62))
    print("=" * 62)
    lines = []
    if RUN_RPM_SWEEP:
        lines.append((rpm_res["eta_tt"], RPM_range, "RPM"))
    if RUN_BLADE_COUNT_SWEEP:
        lines += [(Ns_res["eta_tt"], stator_N_range, "stator blade count"),
                  (Nr_res["eta_tt"], rotor_N_range, "rotor blade count")]
    for res, x, name in lines:
        b = best(res, x)
        if b is not None:
            print(f"  Best eta_tt over {name:<19}: {b[0]:.4f} at {b[1]:.0f}")
    if RUN_CHORD_SWEEP:
        b = best(chord_res["eta_tt"], stator_chord_range, rotor_chord_range)
        if b is not None:
            print(f"  Best eta_tt over chords             : {b[0]:.4f} at {1e3*b[1]:.1f} / {1e3*b[2]:.1f} mm")
    if RUN_STAGGER_SWEEP:
        b = best(stag_res["eta_tt"], stator_stagger_range, rotor_stagger_range)
        if b is not None:
            print(f"  Best eta_tt over stagger            : {b[0]:.4f} at {b[1]:.1f} / {b[2]:.1f} deg "
                  f"(range {np.nanmin(stag_res['eta_tt']):.4f} - {np.nanmax(stag_res['eta_tt']):.4f})")
    print("  (Kacker-Okapuu has no stress or cooling limit, so short-chord optima need a")
    print("   structural/cooling check before they are used.)")
    print("=" * 62)

# =====================================================================================
# 5. Combined design search: alpha2, beta3, rpm, stator chord, rotor chord
# =====================================================================================
# if RUN_OPTIMIZATION:
#     import itertools, time, csv

#     names = list(OPT_GRID)
#     axes = {k: np.linspace(*OPT_GRID[k]) for k in names}
#     n_total = int(np.prod([len(a) for a in axes.values()]))

#     def feasible(sol):
#         if sol is None or not np.isfinite(sol["n_t2t_stage"]):
#             return False
#         if MIN_WORK_MW is not None and 1e-6 * sol["W_dot_shaft"] < MIN_WORK_MW:
#             return False
#         if MAX_AN2 is not None and sol["AN2"] > MAX_AN2:
#             return False
#         return True

#     def record(x, sol):
#         return dict(zip(names, x), work=1e-6 * sol["W_dot_shaft"], eta_tt=sol["n_t2t_stage"],
#                     eta_ts=sol["n_t2s_stage"], Y_S=sol["Y_stator"], Y_R=sol["Y_rotor"],
#                     Y_sum=sol["Y_stator"] + sol["Y_rotor"], M3R=sol["M3R"], AN2=sol["AN2"],
#                     extrapolated=not sol["KO_valid"])

#     # ---- full record of one evaluated point, written to OPT_CSV ----
#     CSV_FIELDS = (["source", "status"] + names +
#                   ["meets_work", "meets_AN2", "feasible",
#                    # performance
#                    "work_MW", "eta_tt", "eta_ts", "eta_tt_rotor_only", "reaction", "psi", "phi",
#                    # losses
#                    "Y_S", "Y_R", "Y_sum", "Yp_S", "Ys_S", "Yte_S", "Yp_R", "Ys_R", "Ycl_R", "Yte_R",
#                    "Yshock_R", "fMa_S", "fMa_R", "Z_S", "Z_R", "rotor_extrapolated", "KO_iter",
#                    # flow
#                    "P2_bar", "M2", "M2R", "M3", "M3R", "beta2", "alpha3", "V2", "W2", "W3", "Vx2", "Vx3",
#                    "T02", "T02R", "T03",
#                    # geometry
#                    "U2", "U3", "r_hub_2", "r_tip_2", "r_mean_2", "r_hub_3", "r_tip_3", "h2", "h3",
#                    "hub_to_tip", "AN2", "s_c_S", "s_c_R", "H_c_S", "H_c_R",
#                    # cooling and flow
#                    "W_stator_cool", "W_rotor_cool", "m_cool_stator", "m_cool_rotor", "mdot_in"])

#     def full_row(source, x, sol):
#         row = dict.fromkeys(CSV_FIELDS, "")
#         row.update(source=source, **dict(zip(names, x)))
#         if sol is None:
#             row["status"] = "no_solution"
#             row.update(meets_work=False, meets_AN2=False, feasible=False)
#             return row
#         S, R = sol["KO_stator"], sol["KO_rotor"]
#         work = 1e-6 * sol["W_dot_shaft"]
#         mw = MIN_WORK_MW is None or work >= MIN_WORK_MW
#         ma = MAX_AN2 is None or sol["AN2"] <= MAX_AN2
#         row.update(
#             status="ok" if (mw and ma) else "fails_constraint",
#             meets_work=mw, meets_AN2=ma, feasible=mw and ma,
#             work_MW=work, eta_tt=sol["n_t2t_stage"], eta_ts=sol["n_t2s_stage"],
#             eta_tt_rotor_only=sol["n_t2t"], reaction=sol["reaction"], psi=sol["psi"], phi=sol["phi"],
#             Y_S=sol["Y_stator"], Y_R=sol["Y_rotor"], Y_sum=sol["Y_stator"] + sol["Y_rotor"],
#             Yp_S=S["Y_p"], Ys_S=S["Y_s"], Yte_S=S["Y_te"],
#             Yp_R=R["Y_p"], Ys_R=R["Y_s"], Ycl_R=R["Y_cl"], Yte_R=R["Y_te"], Yshock_R=R["Y_shock"],
#             fMa_S=S["f_Ma"], fMa_R=R["f_Ma"], Z_S=S["Z"], Z_R=R["Z"],
#             rotor_extrapolated=not sol["KO_valid"], KO_iter=sol["KO_iter"],
#             P2_bar=sol["P2"] / 1e5, M2=sol["M2"], M2R=sol["M2R"], M3=sol["M3"], M3R=sol["M3R"],
#             beta2=sol["beta2"], alpha3=sol["alpha3"], V2=sol["V2"], W2=sol["W2"], W3=sol["W3"],
#             Vx2=sol["Vx2"], Vx3=sol["Vx3"], T02=sol["T02"], T02R=sol["T02R"], T03=sol["T03"],
#             U2=sol["U2"], U3=sol["U3"], r_hub_2=sol["R2h"], r_tip_2=sol["R2t"], r_mean_2=sol["R2"],
#             r_hub_3=sol["R3h"], r_tip_3=sol["R3t"], h2=sol["h2"], h3=sol["h3"],
#             hub_to_tip=sol["hub_to_tip"], AN2=sol["AN2"],
#             s_c_S=S["s_c"], s_c_R=R["s_c"], H_c_S=S["H_c"], H_c_R=R["H_c"],
#             W_stator_cool=sol["W_stator"], W_rotor_cool=sol["W_rotor"],
#             m_cool_stator=sol["m_cool_stator"], m_cool_rotor=sol["m_cool_rotor"], mdot_in=sol["mdot_in"])
#         return row

#     csv_file = open(OPT_CSV, "w", newline="")
#     csv_writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
#     csv_writer.writeheader()

#     # ---- time a few runs and report the expected duration ----
#     design_cache = {}
#     def design_at(rpm):
#         if rpm not in design_cache:
#             design_cache[rpm] = initial_design_analysis(RPM_limit=rpm, plot_space=False)
#         return design_cache[rpm]

#     t0 = time.time()
#     for x in list(itertools.product(*axes.values()))[:: max(1, n_total // 20)][:20]:
#         run_meanline(design_at(x[2]), **dict(zip(names, x)))
#     per_run = (time.time() - t0) / 20
#     print(f"\nDesign search: {n_total} grid points, ~{per_run*1e3:.0f} ms each "
#           f"-> about {n_total*per_run/60:.1f} min for the grid")

#     # ---- coarse grid ----
#     rows, n_fail, t0 = [], 0, time.time()
#     for n, x in enumerate(itertools.product(*axes.values()), 1):
#         sol = run_meanline(design_at(x[2]), **dict(zip(names, x)))
#         csv_writer.writerow(full_row("grid", x, sol))
#         if feasible(sol):
#             rows.append(record(x, sol))
#         else:
#             n_fail += 1
#         if n % max(1, n_total // 10) == 0:
#             print(f"  {n}/{n_total} points ({100*n/n_total:.0f}%), {time.time()-t0:.0f} s")
#     print(f"  {len(rows)} feasible points, {n_fail} with no solution or failing the constraints")

#     if rows:
#         best_eta = max(rows, key=lambda r: r["eta_tt"])
#         best_loss = min(rows, key=lambda r: r["Y_sum"])

#         # ---- local refinement of the best-efficiency point ----
#         best_ref = None
#         if REFINE:
#             try:
#                 from scipy.optimize import minimize
#                 lo = np.array([OPT_GRID[k][0] for k in names]); hi = np.array([OPT_GRID[k][1] for k in names])

#                 def objective(z):                       # z is scaled to 0..1 on each variable
#                     x = lo + np.clip(z, 0, 1) * (hi - lo)
#                     sol = run_meanline(initial_design_analysis(RPM_limit=x[2], plot_space=False),
#                                        **dict(zip(names, x)))
#                     csv_writer.writerow(full_row("refine", x, sol))
#                     return -sol["n_t2t_stage"] if feasible(sol) else 1.0

#                 z0 = (np.array([best_eta[k] for k in names]) - lo) / (hi - lo)
#                 t0 = time.time()
#                 res = minimize(objective, z0, method="Nelder-Mead", bounds=[(0, 1)] * len(names),
#                                options=dict(xatol=1e-3, fatol=1e-5, maxfev=400))
#                 x = lo + np.clip(res.x, 0, 1) * (hi - lo)
#                 sol = run_meanline(initial_design_analysis(RPM_limit=x[2], plot_space=False),
#                                    **dict(zip(names, x)))
#                 csv_writer.writerow(full_row("refined_best", x, sol))
#                 if feasible(sol):
#                     best_ref = record(x, sol)
#                 print(f"  Refinement: {res.nfev} runs, {time.time()-t0:.0f} s")
#             except ImportError:
#                 print("  scipy not installed: skipping refinement")

#         def show(title, r):
#             print(f"  {title}")
#             print(f"    alpha2 = {r['alpha2']:.2f} deg, beta3 = {r['beta3']:.2f} deg, rpm = {r['rpm']:.0f}, "
#                   f"chords = {1e3*r['stator_chord']:.1f} / {1e3*r['rotor_chord']:.1f} mm")
#             print(f"    eta_tt = {r['eta_tt']:.4f}, eta_ts = {r['eta_ts']:.4f}, work = {r['work']:.3f} MW, "
#                   f"Y_S = {r['Y_S']:.4f}, Y_R = {r['Y_R']:.4f}, M3R = {r['M3R']:.2f}, AN2 = {r['AN2']:.2e}"
#                   + ("  [rotor profile loss extrapolated]" if r["extrapolated"] else ""))
#             at_bound = [k for k in names if np.isclose(r[k], OPT_GRID[k][0]) or np.isclose(r[k], OPT_GRID[k][1])]
#             if at_bound:
#                 print(f"    on a range limit: {', '.join(at_bound)} (widen the range or add a constraint)")

#         print("=" * 62)
#         print(" DESIGN SEARCH RESULT".center(62))
#         print(f" constraints: work >= {MIN_WORK_MW} MW, AN2 <= {MAX_AN2}".center(62))
#         print("=" * 62)
#         show("Best efficiency (grid):", best_eta)
#         if best_ref is not None:
#             show("Best efficiency (refined):", best_ref)
#         show("Lowest Y_stator + Y_rotor (grid):", best_loss)
#         print("  Top 5 grid points by eta_tt:")
#         for r in sorted(rows, key=lambda r: -r["eta_tt"])[:5]:
#             print(f"    a2 {r['alpha2']:5.1f}  b3 {r['beta3']:6.1f}  rpm {r['rpm']:6.0f}  "
#                   f"c {1e3*r['stator_chord']:4.0f}/{1e3*r['rotor_chord']:3.0f} mm  "
#                   f"eta_tt {r['eta_tt']:.4f}  work {r['work']:.2f} MW  Y {r['Y_S']:.3f}/{r['Y_R']:.3f}")
#         print(f"  Every evaluated point (grid + refinement, incl. failed/infeasible) saved to {OPT_CSV}")
#         print("=" * 62)
#     else:
#         print("  No feasible point: relax MIN_WORK_MW / MAX_AN2 or widen the ranges.")
#     csv_file.close()

# =====================================================================================
# 5. Combined design search (5D Latin Hypercube / Random): alpha2, beta3, rpm, chords
# =====================================================================================
if RUN_OPTIMIZATION:
  import csv, time

  names = list(OPT_BOUNDS)
  lo = np.array([OPT_BOUNDS[k][0] for k in names], dtype=float)
  hi = np.array([OPT_BOUNDS[k][1] for k in names], dtype=float)

  # Generate N_SAMPLES joint 5D points in [0, 1]^5 using Latin Hypercube Sampling (with uniform fallback)
  sample_rng = np.random.default_rng(SAMPLE_SEED)
  try:
    from scipy.stats import qmc

    u = qmc.LatinHypercube(d=len(names), seed=sample_rng).random(n=N_SAMPLES)
    sample_source = "lhs"
  except ImportError:
    u = sample_rng.random((N_SAMPLES, len(names)))
    sample_source = "random"

  samples = lo + u * (hi - lo)

  step_groups = [
      ([names.index("alpha2"), names.index("beta3")], ANGLES_STEP),
      ([names.index("rpm")], RPM_STEP),
      ([names.index("stator_chord"), names.index("rotor_chord")], CHORD_STEP),
  ]

  for col_indices, step in step_groups:
    if step is not None and step > 0:
      for idx in col_indices:
        samples[:, idx] = np.clip(
            np.round(samples[:, idx] / step) * step,
            lo[idx],
            hi[idx],
        )

  n_total = len(samples)

  def feasible(sol):
    if sol is None or not np.isfinite(sol["n_t2t_stage"]):
      return False
    if MIN_WORK_MW is not None and 1e-6 * sol["W_dot_shaft"] < MIN_WORK_MW:
      return False
    if MAX_AN2 is not None and sol["AN2"] > MAX_AN2:
      return False
    return True

  def record(x, sol):
    return dict(
        zip(names, x),
        work=1e-6 * sol["W_dot_shaft"],
        eta_tt=sol["n_t2t_stage"],
        eta_ts=sol["n_t2s_stage"],
        Y_S=sol["Y_stator"],
        Y_R=sol["Y_rotor"],
        Y_sum=sol["Y_stator"] + sol["Y_rotor"],
        M3R=sol["M3R"],
        AN2=sol["AN2"],
        extrapolated=not sol["KO_valid"],
    )

  CSV_FIELDS = (
      ["source", "status"]
      + names
      + [
          "meets_work",
          "meets_AN2",
          "feasible",
          "work_MW",
          "eta_tt",
          "eta_ts",
          "eta_tt_rotor_only",
          "reaction",
          "psi",
          "phi",
          "Y_S",
          "Y_R",
          "Y_sum",
          "Yp_S",
          "Ys_S",
          "Yte_S",
          "Yp_R",
          "Ys_R",
          "Ycl_R",
          "Yte_R",
          "Yshock_R",
          "fMa_S",
          "fMa_R",
          "Z_S",
          "Z_R",
          "rotor_extrapolated",
          "KO_iter",
          "P2_bar",
          "M2",
          "M2R",
          "M3",
          "M3R",
          "beta2",
          "alpha3",
          "V2",
          "W2",
          "W3",
          "Vx2",
          "Vx3",
          "T02",
          "T02R",
          "T03",
          "U2",
          "U3",
          "r_hub_2",
          "r_tip_2",
          "r_mean_2",
          "r_hub_3",
          "r_tip_3",
          "h2",
          "h3",
          "hub_to_tip",
          "AN2",
          "s_c_S",
          "s_c_R",
          "H_c_S",
          "H_c_R",
          "W_stator_cool",
          "W_rotor_cool",
          "m_cool_stator",
          "m_cool_rotor",
          "mdot_in",
      ]
  )

  def full_row(source, x, sol):
    row = dict.fromkeys(CSV_FIELDS, "")
    row.update(source=source, **dict(zip(names, x)))
    if sol is None:
      row["status"] = "no_solution"
      row.update(meets_work=False, meets_AN2=False, feasible=False)
      return row
    S, R = sol["KO_stator"], sol["KO_rotor"]
    work = 1e-6 * sol["W_dot_shaft"]
    mw = MIN_WORK_MW is None or work >= MIN_WORK_MW
    ma = MAX_AN2 is None or sol["AN2"] <= MAX_AN2
    row.update(
        status="ok" if (mw and ma) else "fails_constraint",
        meets_work=mw,
        meets_AN2=ma,
        feasible=mw and ma,
        work_MW=work,
        eta_tt=sol["n_t2t_stage"],
        eta_ts=sol["n_t2s_stage"],
        eta_tt_rotor_only=sol["n_t2t"],
        reaction=sol["reaction"],
        psi=sol["psi"],
        phi=sol["phi"],
        Y_S=sol["Y_stator"],
        Y_R=sol["Y_rotor"],
        Y_sum=sol["Y_stator"] + sol["Y_rotor"],
        Yp_S=S["Y_p"],
        Ys_S=S["Y_s"],
        Yte_S=S["Y_te"],
        Yp_R=R["Y_p"],
        Ys_R=R["Y_s"],
        Ycl_R=R["Y_cl"],
        Yte_R=R["Y_te"],
        Yshock_R=R["Y_shock"],
        fMa_S=S["f_Ma"],
        fMa_R=R["f_Ma"],
        Z_S=S["Z"],
        Z_R=R["Z"],
        rotor_extrapolated=not sol["KO_valid"],
        KO_iter=sol["KO_iter"],
        P2_bar=sol["P2"] / 1e5,
        M2=sol["M2"],
        M2R=sol["M2R"],
        M3=sol["M3"],
        M3R=sol["M3R"],
        beta2=sol["beta2"],
        alpha3=sol["alpha3"],
        V2=sol["V2"],
        W2=sol["W2"],
        W3=sol["W3"],
        Vx2=sol["Vx2"],
        Vx3=sol["Vx3"],
        T02=sol["T02"],
        T02R=sol["T02R"],
        T03=sol["T03"],
        U2=sol["U2"],
        U3=sol["U3"],
        r_hub_2=sol["R2h"],
        r_tip_2=sol["R2t"],
        r_mean_2=sol["R2"],
        r_hub_3=sol["R3h"],
        r_tip_3=sol["R3t"],
        h2=sol["h2"],
        h3=sol["h3"],
        hub_to_tip=sol["hub_to_tip"],
        AN2=sol["AN2"],
        s_c_S=S["s_c"],
        s_c_R=R["s_c"],
        H_c_S=S["H_c"],
        H_c_R=R["H_c"],
        W_stator_cool=sol["W_stator"],
        W_rotor_cool=sol["W_rotor"],
        m_cool_stator=sol["m_cool_stator"],
        m_cool_rotor=sol["m_cool_rotor"],
        mdot_in=sol["mdot_in"],
    )
    return row

  design_cache = {}

  def design_at(rpm):
    if rpm not in design_cache:
      design_cache[rpm] = initial_design_analysis(
          RPM_limit=rpm, plot_space=False
      )
    return design_cache[rpm]

  with open(OPT_CSV, "w", newline="") as csv_file:
    csv_writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
    csv_writer.writeheader()

    # Warm-up timing estimate
    probe = samples[:: max(1, n_total // 20)][:20]
    t0 = time.time()
    for x in probe:
      run_meanline(design_at(x[rpm_idx]), **dict(zip(names, x)))
    per_run = (time.time() - t0) / len(probe)
    print(
        f"\nDesign search ({sample_source.upper()}): {n_total:,} joint 5D points, "
        f"~{per_run*1e3:.0f} ms each -> about {n_total*per_run/60:.1f} min"
    )

    rows, n_fail, t0 = [], 0, time.time()
    for n, x in enumerate(samples, 1):
      sol = run_meanline(design_at(x[rpm_idx]), **dict(zip(names, x)))
      csv_writer.writerow(full_row(sample_source, x, sol))
      if feasible(sol):
        rows.append(record(x, sol))
      else:
        n_fail += 1
      if n % max(1, n_total // 10) == 0:
        print(
            f"  {n:,}/{n_total:,} points ({100*n/n_total:.0f}%), "
            f"{time.time()-t0:.0f} s"
        )

    print(
        f"  {len(rows):,} feasible points, {n_fail:,} with no solution or"
        " failing constraints"
    )

    if rows:
      best_eta = max(rows, key=lambda r: r["eta_tt"])
      best_loss = min(rows, key=lambda r: r["Y_sum"])

      best_ref = None
      if REFINE:
        try:
          from scipy.optimize import minimize

          def objective(z):
            x = lo + np.clip(z, 0, 1) * (hi - lo)
            sol = run_meanline(
                initial_design_analysis(RPM_limit=x[rpm_idx], plot_space=False),
                **dict(zip(names, x)),
            )
            csv_writer.writerow(full_row("refine", x, sol))
            return -sol["n_t2t_stage"] if feasible(sol) else 1.0

          z0 = (np.array([best_eta[k] for k in names]) - lo) / (hi - lo)
          t0 = time.time()
          res = minimize(
              objective,
              z0,
              method="Nelder-Mead",
              bounds=[(0, 1)] * len(names),
              options=dict(xatol=1e-3, fatol=1e-5, maxfev=400),
          )
          x = lo + np.clip(res.x, 0, 1) * (hi - lo)
          sol = run_meanline(
              initial_design_analysis(RPM_limit=x[rpm_idx], plot_space=False),
              **dict(zip(names, x)),
          )
          csv_writer.writerow(full_row("refined_best", x, sol))
          if feasible(sol):
            best_ref = record(x, sol)
          print(f"  Refinement: {res.nfev} runs, {time.time()-t0:.0f} s")
        except ImportError:
          print("  scipy not installed: skipping refinement")

      def show(title, r):
        print(f"  {title}")
        print(
            f"    alpha2 = {r['alpha2']:.2f} deg, beta3 = {r['beta3']:.2f} deg,"
            f" rpm = {r['rpm']:.0f}, chords = {1e3*r['stator_chord']:.1f} /"
            f" {1e3*r['rotor_chord']:.1f} mm"
        )
        print(
            f"    eta_tt = {r['eta_tt']:.4f}, eta_ts = {r['eta_ts']:.4f}, work"
            f" = {r['work']:.3f} MW, Y_S = {r['Y_S']:.4f}, Y_R ="
            f" {r['Y_R']:.4f}, M3R = {r['M3R']:.2f}, AN2 = {r['AN2']:.2e}"
            + ("  [rotor profile loss extrapolated]" if r["extrapolated"] else "")
        )

      print("=" * 62)
      print(" DESIGN SEARCH RESULT".center(62))
      print(
          f" constraints: work >= {MIN_WORK_MW} MW, AN2 <= {MAX_AN2}".center(62)
      )
      print("=" * 62)
      show(f"Best efficiency ({sample_source.upper()}):", best_eta)
      if best_ref is not None:
        show("Best efficiency (refined):", best_ref)
      show(f"Lowest Y_stator + Y_rotor ({sample_source.upper()}):", best_loss)
      print(
          f"  Every evaluated point saved to {OPT_CSV}"
      )
      print("=" * 62)
    else:
      print(
          "  No feasible point: relax MIN_WORK_MW / MAX_AN2 or widen OPT_BOUNDS."
      )

# =====================================================================================
# Initial design plot at the chosen design point (same speed, angles and blades as above)
# =====================================================================================
design = initial_design_analysis(RPM_limit=RPM_BASE, plot_space=False)
sol_pick = run_meanline(design)

initial_design_analysis(
    RPM_limit = RPM_BASE,                   # [RPM] Chosen design rotational speed
    S_overlap_U_limit = sol_pick["S"],      # meanline S at the design point
    plot_space = True,                      # [bool] Toggle to display plot
    verbose = True,
)

plt.show()