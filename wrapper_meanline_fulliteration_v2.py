import csv
import time
import numpy as np

from initial_analysis_V2 import initial_design_analysis
from meanline_1D_solver_Cooling_and_KOconvergence import meanline_KO_converged

# =====================================================================================
# Settings
# =====================================================================================
BLADES = dict(
    stator_N=45, stator_chord=0.050, stator_stagger=45.0, stator_t_max_c=0.20, stator_t_te=1.0e-3,
    rotor_N=62, rotor_chord=0.038, rotor_stagger=40.0, rotor_t_max_c=0.20, rotor_t_te=1.0e-3,
    rotor_tip_clearance=0.01, rotor_shrouded=True,
)

OPT_BOUNDS = dict(
    alpha2=(68.0, 78.0),        # [deg]
    beta3=(-72.0, -58.0),       # [deg]
    rpm=(15000.0, 24000.0),     # [RPM]
    stator_chord=(0.030, 0.065), # [m]
    rotor_chord=(0.020, 0.045),  # [m]
)

N_SAMPLES = 30_000
RPM_STEP = 100.0      # [RPM] snap rpm to step for design_cache reuse (None = continuous)
ANGLES_STEP = 0.5     # [deg] snap alpha2 & beta3 to step (None = continuous)
CHORD_STEP = 0.001    # [m] snap chords to step (None = continuous)
SAMPLE_SEED = 42

MIN_WORK_MW = 6       # [MW] minimum shaft power (None = disabled)
MAX_AN2 = 3.2e7       # [m2 rpm2] blade stress limit (None = disabled)
OPT_CSV = "design_search_all_points_3.csv"

CSV_FIELDS = (
    ["source", "status"]
    + list(OPT_BOUNDS)
    + [
        "meets_work", "meets_AN2", "feasible",
        "work_MW", "eta_tt", "eta_ts", "eta_tt_rotor_only", "reaction", "psi", "phi",
        "Y_S", "Y_R", "Y_sum", "Yp_S", "Ys_S", "Yte_S", "Yp_R", "Ys_R", "Ycl_R", "Yte_R",
        "Yshock_R", "fMa_S", "fMa_R", "Z_S", "Z_R", "rotor_extrapolated", "KO_iter",
        "P2_bar", "M2", "M2R", "M3", "M3R", "beta2", "alpha3", "V2", "W2", "W3", "Vx2", "Vx3",
        "T02", "T02R", "T03",
        "U2", "U3", "r_hub_2", "r_tip_2", "r_mean_2", "r_hub_3", "r_tip_3", "h2", "h3",
        "hub_to_tip", "AN2", "s_c_S", "s_c_R", "H_c_S", "H_c_R",
        "W_stator_cool", "W_rotor_cool", "m_cool_stator", "m_cool_rotor", "mdot_in",
    ]
)


def generate_samples(bounds: dict, n_samples: int, seed: int | None) -> tuple[np.ndarray, str]:
    names = list(bounds)
    lo = np.array([bounds[k][0] for k in names], dtype=float)
    hi = np.array([bounds[k][1] for k in names], dtype=float)

    rng = np.random.default_rng(seed)
    try:
        from scipy.stats import qmc
        u = qmc.LatinHypercube(d=len(names), seed=rng).random(n=n_samples)
        source = "lhs"
    except ImportError:
        u = rng.random((n_samples, len(names)))
        source = "random"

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
    return samples, source


def run_meanline(design: dict, params: dict):
    args = dict(BLADES)
    args.update(
        T01=design["T01"],
        P01=design["P01"],
        rpm=design["RPM"],
        r_hub_2=design["r_hub"],
        r_tip_2=design["r_tip"],
    )
    args.update(params)
    try:
        return meanline_KO_converged(verbose=False, **args)
    except (ValueError, ZeroDivisionError):
        return None


def build_row(source: str, names: list[str], x: np.ndarray, sol: dict | None) -> dict:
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
        Yp_S=S["Y_p"], Ys_S=S["Y_s"], Yte_S=S["Y_te"],
        Yp_R=R["Y_p"], Ys_R=R["Y_s"], Ycl_R=R["Y_cl"], Yte_R=R["Y_te"], Yshock_R=R["Y_shock"],
        fMa_S=S["f_Ma"], fMa_R=R["f_Ma"], Z_S=S["Z"], Z_R=R["Z"],
        rotor_extrapolated=not sol["KO_valid"],
        KO_iter=sol["KO_iter"],
        P2_bar=sol["P2"] / 1e5,
        M2=sol["M2"], M2R=sol["M2R"], M3=sol["M3"], M3R=sol["M3R"],
        beta2=sol["beta2"], alpha3=sol["alpha3"],
        V2=sol["V2"], W2=sol["W2"], W3=sol["W3"], Vx2=sol["Vx2"], Vx3=sol["Vx3"],
        T02=sol["T02"], T02R=sol["T02R"], T03=sol["T03"],
        U2=sol["U2"], U3=sol["U3"],
        r_hub_2=sol["R2h"], r_tip_2=sol["R2t"], r_mean_2=sol["R2"],
        r_hub_3=sol["R3h"], r_tip_3=sol["R3t"], h2=sol["h2"], h3=sol["h3"],
        hub_to_tip=sol["hub_to_tip"], AN2=sol["AN2"],
        s_c_S=S["s_c"], s_c_R=R["s_c"], H_c_S=S["H_c"], H_c_R=R["H_c"],
        W_stator_cool=sol["W_stator"], W_rotor_cool=sol["W_rotor"],
        m_cool_stator=sol["m_cool_stator"], m_cool_rotor=sol["m_cool_rotor"],
        mdot_in=sol["mdot_in"],
    )
    return row


def main():
    names = list(OPT_BOUNDS)
    rpm_idx = names.index("rpm")
    samples, sample_source = generate_samples(OPT_BOUNDS, N_SAMPLES, SAMPLE_SEED)
    n_total = len(samples)

    design_cache = {}

    def design_at(rpm_val: float) -> dict:
        if rpm_val not in design_cache:
            design_cache[rpm_val] = initial_design_analysis(RPM_limit=rpm_val, plot_space=False)
        return design_cache[rpm_val]

    with open(OPT_CSV, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()

        probe = samples[:: max(1, n_total // 20)][:20]
        t_probe = time.time()
        for x in probe:
            run_meanline(design_at(x[rpm_idx]), dict(zip(names, x)))
        per_run = (time.time() - t_probe) / len(probe)
        print(
            f"Sampling ({sample_source.upper()}): {n_total:,} points, "
            f"~{per_run * 1e3:.0f} ms/pt (~{n_total * per_run / 60:.1f} min)"
        )

        n_ok = 0
        t_start = time.time()
        for n, x in enumerate(samples, 1):
            sol = run_meanline(design_at(x[rpm_idx]), dict(zip(names, x)))
            row = build_row(sample_source, names, x, sol)
            writer.writerow(row)
            if row["status"] == "ok":
                n_ok += 1
            if n % max(1, n_total // 10) == 0:
                print(f"  {n:,}/{n_total:,} ({100 * n / n_total:.0f}%), {time.time() - t_start:.0f} s")

    print(f"Done: {n_ok:,}/{n_total:,} 'ok' points saved to {OPT_CSV}")


if __name__ == "__main__":
    main()