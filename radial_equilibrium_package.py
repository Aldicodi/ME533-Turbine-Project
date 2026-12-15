import numpy as np
import cantera as ct
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import brentq

###################################################################################################
#                             Awesome radial equilibrium code                                     #
###################################################################################################

 
def trapz(f, r):
    """Trapezoidal integral of f(r) over r (avoids np.trapz/np.trapezoid naming)."""
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(r)))
 
 
def swirl(law, r, r_m, v_theta_m):
    """Swirl distribution anchored to the meanline value at the mean radius.
    free   : v_theta * r = const  ->  v_theta = C / r,  C = v_theta_m * r_m
    forced : v_theta / r = const  ->  v_theta = K * r,  K = v_theta_m / r_m
    """
    if law == "free":
        return v_theta_m * r_m / r
    if law == "forced":
        return v_theta_m * r / r_m
    raise ValueError(f"Unknown swirl law '{law}' (use 'free', 'constant_alpha' (only for station 2), or 'forced')")
 
 
def solve_vx(r, vx_m, dh0_dr, v_theta, im):
    """Integrate the NISRE (uniform entropy) from the mean radius index `im`.
 
        d(vx^2/2)/dr = dh0/dr - (v_theta/r) * d(r*v_theta)/dr  =  g(r)
 
    Cumulative trapezoid gives G(r) = integral of g from r[0] to r. Subtracting
    G at the mean radius makes it an integral FROM the mean radius, so
        vx^2(r) = vx_m^2 + 2 * [G(r) - G(r_m)]
    where vx_m is the meanline axial velocity.
    """
    g = dh0_dr - (v_theta / r) * np.gradient(r * v_theta, r)
    G = np.concatenate(([0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(r))))
    vx2 = vx_m**2 + 2.0 * (G - G[im])
    if np.any(vx2 <= 0):
        print("WARNING: vx^2 <= 0 somewhere on the span (flow reversal) - "
              "the chosen swirl law is not feasible for this stage.")
    return np.sqrt(np.maximum(vx2, 0.0))
 
 
def build_station(r, vx, vt, omega, h0, P_m, im):
    """Velocity triangle + static state at every radius of one station."""
    u  = omega * r                       # blade speed
    v  = np.hypot(vx, vt)                # absolute speed
    wt = vt - u                          # w = v - u  (tangential)
    w  = np.hypot(vx, wt)                # relative speed
    alpha = np.degrees(np.arctan2(vt, vx))
    beta  = np.degrees(np.arctan2(wt, vx))

    gas = ct.Solution('air.yaml')
    gas.HP = (h0[im] - v[im]**2 / 2), P_m
    s_m = gas.entropy_mass

    def state_at(h_target):
        """Return (T, p, rho, a) with enthalpy h_target and entropy s_m."""
        def f(P):
            gas.HP = h_target, P
            return gas.entropy_mass - s_m
        P = brentq(f, 0.05 * P_m, 20 * P_m, xtol=1e-3)
        gas.HP = h_target, P
        return gas.T, gas.P, gas.density, gas.sound_speed

    h = h0 - v**2 / 2
    st = np.array([state_at(hi) for hi in h])      # static states
    T, p, rho, a = st.T                             # columns -> arrays
    so = np.array([state_at(h0i) for h0i in h0])    # stagnation states
    T0, p0 = so[:, 0], so[:, 1]


#    # Build static reference state array
#    gas = ct.Solution('air.yaml')
#    gas.HP = (h0[im] - (v[im]**2) / 2), P_m
#    states = ct.SolutionArray(gas, shape=r.size)
#    s_m = states[im].entropy_mass
#
#    # Some radial equlibirum here to get static state using static h and equal s... anchoring at meanline and assuming ds/dr = 0
#    h = h0 - (v**2) / 2
#    states.HS = h, np.full(r.size, s_m)
#
#    # Now that the state is defined, populate everything else
#    T = states.T.copy()
#    a = states.sound_speed.copy()
#    p = states.P.copy()
#    rho = states.density.copy()
#
#    # Build stagnation states as well for convenience
#    states.HS = h0, np.full(r.size, s_m)
#    p0 = states.P
#    T0 = states.T

    return dict(
        r=r,          # radius [m]
        u=u,          # blade speed, omega*r [m/s]
        vx=vx,        # absolute axial velocity [m/s]
        vt=vt,        # absolute tangential velocity [m/s]
        v=v,          # absolute velocity magnitude [m/s]
        wt=wt,        # relative tangential velocity [m/s]
        w=w,          # relative velocity magnitude [m/s]
        alpha=alpha,  # absolute flow angle from axial [deg]
        beta=beta,    # relative flow angle from axial [deg]
        T=T,          # static temperature [K]
        p=p,          # static pressure [Pa]
        rho=rho,      # static density [kg/m^3]
        M=v / a,      # absolute Mach number [-]
        Mrel=w / a,   # relative Mach number [-]
        T0=T0,        # stagnation temperature [K]
        p0=p0,        # stagnation pressure [Pa]
        h=h,          # static enthalpy [J/kg]
    )

###############################################
# What this function needs from the meanline dict:
#   - V1, abs velocity at station 1
#   - V2, abs velocity at station 2
#   - V3, abs velocity at station 3
#   - alpha2, abs angle at station 2
#   - alpha3, abs angle at station 3
#   - R2h, radius at hub, at station 2
#   - R2t, radius at tip, at station 2
#   - R3h, radius at hub, at station 3
#   - R3t, radius at tip, at station 3
#   - omega, angular speed
#   - mdot_calc, mdot accounting for cooling 
#   - T01
#   - T2
#   - T3
#   - P01
#   - P2
#   - P3
#   - stator_cool_mdot, mdot for stator cooling
#   - rotor_cool_mdot, mdot for rotor cooling 

def stack_stage_profile(meanline, torsion_law_2, torsion_law_3, plot_results=False, verbose=False, plot_name_modifier=""):
    # ---- 0. Set up some constants --------------------------------------------
    N_RADIAL = 101 # radial nodes (must be ODD so the mean radius is a node)

    # ---- 1. Unpack dict ------------------------------------------------------
    v1_m  = meanline["V1"]                          # Station 1, absolute, meanline
    alpha2_m_rad = np.radians(meanline["alpha2"])   # Alpha 2, in rad
    alpha3_m_rad = np.radians(meanline["alpha3"])   # Alpha 3, in rad
    v2x_m = meanline["V2"] * np.cos(alpha2_m_rad)   # Station 2, absolute, axial, meanline
    v2t_m = meanline["V2"] * np.sin(alpha2_m_rad)   # Station 2, absolute, tangential, meanline
    v3x_m = meanline["V3"] * np.cos(alpha3_m_rad)   # Station 3, absolute, axial, meanline
    v3t_m = meanline["V3"] * np.sin(alpha3_m_rad)   # Station 3, absolute, tangential, meanline

    rh2, rt2 = meanline["R2h"], meanline["R2t"]     # Radius at station 2 hub, then tip
    rh3, rt3 = meanline["R3h"], meanline["R3t"]     # Radius at station 3 hub, then tip

    omega = meanline["omega"]
    mdot_meanline = meanline["mdot_calc"]

    T01_m = meanline["T01"]
    T2_m  = meanline["T2"]
    T3_m  = meanline["T3"]
    P01_m = meanline["P01"]
    P2_m_ = meanline["P2_sol"]
    P3_m_ = meanline["P3"]

    stator_cool_mdot = meanline["m_cool_stator"]
    rotor_cool_mdot  = meanline["m_cool_rotor"]

    # Also prep a cantera object for convenience, and use it to set the h1 state
    gas = ct.Solution('air.yaml')

    gas.TP = T01_m, P01_m
    h01 = gas.enthalpy_mass
    
    # ---- 2. Radial grids -----------------------------------------------------
    # Same SPAN FRACTION at both stations (hub radii differ slightly between
    # stations 2 and 3, so the radii differ but the node index is the same).
    assert N_RADIAL % 2 == 1, "N_RADIAL must be odd"
    im = N_RADIAL // 2
    xi = np.linspace(0.0, 1.0, N_RADIAL)
    
    r2 = rh2 + xi * (rt2 - rh2)
    r3 = rh3 + xi * (rt3 - rh3)         # r[im] = (r_hub + r_tip)/2 = mean radius
 
    # ---- 3. Swirl laws, pinned to the meanline v_theta at the mean radius ----
    # Station 2
    if torsion_law_2 == "constant_alpha":
        alpha2_m = np.arctan2(v2t_m, v2x_m)                    # meanline stator exit angle [rad]
        vx2 = v2x_m * (r2 / r2[im]) ** (-np.sin(alpha2_m)**2)  # closed-form NISRE solution
        vt2 = vx2 * np.tan(alpha2_m)                           # v_theta = v_x * tan(alpha)
    else:
        vt2 = swirl(torsion_law_2, r2, r2[im], v2t_m)
        vx2 = solve_vx(r2, v2x_m, np.zeros(N_RADIAL), vt2, im) # Axial velocity from the NISRE
    
    # Station 3
    if torsion_law_3 != "constant_alpha":
        vt3 = swirl(torsion_law_3, r3, r3[im], v3t_m)
    else:
        print("Sorry! Can't use constant alpha in station 3 :(")

    # Station 2: just build from meanline. Assume uniform cooling
    gas.TP = T2_m, P2_m_
    h02 = gas.enthalpy_mass + (v2x_m**2 + v2t_m**2) / 2

    # Station 3: h03(r) = h02 + u3*vt3 - u2*vt2  (Euler, turbine sign: this is
    # negative because work is extracted). Anchored so the mean radius reproduces
    # the meanline total temperature exactly.
    gas.TP  = T3_m, P3_m_                                       # Set helper cantera object to the station 3 static meanline conditions
    h03_m   = gas.enthalpy_mass + (v3x_m**2 + v3t_m**2) / 2     # Compute the stagnation enthalpy
    dh0     = omega * (r3 * vt3 - r2 * vt2)                     # Calculate the delta h in each radial station
    h03     = h03_m + dh0 - dh0[im]                             # Anchor at meanline
    dh0_dr  = np.gradient(h03, r3)                              # Get gradient
    vx3 = solve_vx(r3, v3x_m, dh0_dr, vt3, im)

    # Bad and cringe constant cp approximation, leaving here for future reference tho
        # T03_m = T3_m + (v3x_m**2 + v3t_m**2) / (2 * cp_)        
        # dT0   = omega * (r3 * vt3 - r2 * vt2) / cp_
        # T03   = T03_m + dT0 - dT0[im]
        # dh0_dr = cp_ * np.gradient(T03, r3)
        # vx3 = solve_vx(r3, v3x_m, dh0_dr, vt3, im)
 
    # ---- 4. Velocity triangles + static state at every radius ----------------
    s2 = build_station(r2, vx2, vt2, omega, np.full(N_RADIAL, h02), P2_m_, im)
    s3 = build_station(r3, vx3, vt3, omega, h03,                    P3_m_, im)

    # ---- 5. Checks -----------------------------------------------------------
    mdot2 = 2 * np.pi * trapz(s2["rho"] * s2["vx"] * s2["r"], s2["r"])
    mdot3 = 2 * np.pi * trapz(s3["rho"] * s3["vx"] * s3["r"], s3["r"])
    if verbose:
        print(f"\nRadial equilibrium swirl: stn2={torsion_law_2}, stn3={torsion_law_3}")
        print(f"  S1 Meanline mass flow     : {mdot_meanline:.2f} kg/s")
        print(f"  S2 Meanline mass flow     : {mdot_meanline + stator_cool_mdot:.2f} kg/s")
        print(f"  S3 Meanline mass flow     : {mdot_meanline + stator_cool_mdot + rotor_cool_mdot:.2f} kg/s\n")

        print(f"  Integrated, station 2  : {mdot2:.2f} kg/s  ({100*(mdot2/(mdot_meanline + stator_cool_mdot)-1):+.2f} %)")
        print(f"  Integrated, station 3  : {mdot3:.2f} kg/s  ({100*(mdot3/(mdot_meanline + stator_cool_mdot + rotor_cool_mdot)-1):+.2f} %)")

    # Mass-averaged specific work vs meanline work (Euler)
    w_mean = omega * (r2[im] * vt2[im] - r3[im] * vt3[im])
    dh = omega * (r2 * vt2 - r3 * vt3)
    w_avg = 2 * np.pi * trapz(s3["rho"] * s3["vx"] * s3["r"] * dh, s3["r"]) / mdot3
    if verbose:
        print(f"  Specific work: meanline {w_mean/1e3:.1f} kJ/kg, mass-averaged {w_avg/1e3:.1f} kJ/kg")

    # Specific work extracted, per radial node. The stator is not adiabatic bc cooling.
    # HOWEVER, no work is done up to station 2, enthalpy change is only bc of cooling. 
    # The rotor work extraction is pulled from euler.
    s2["work"] = np.zeros(N_RADIAL)                 # lol
    s3["work"] = omega * (r2 * vt2 - r3 * vt3)      # [J/kg], positive = work out
    
    # Degree of reaction: rotor static enthalpy drop / stage static enthalpy drop
    #     R(r) = (h2 - h3) / (h1 - h3)
    # h1 is the stator inlet static enthalpy (uniform in span).
    # Nodes with the same index in stations 2 and 3 are treated as the same streamline.
    h1 = h01 - 0.5 * v1_m**2
    h2 = s2["h"]
    h3 = s3["h"]
    R_react = (h2 - h3) / (h1 - h3)
    s2["R"] = R_react
    s3["R"] = R_react
 
    sel = [(0, "hub"), (im, "mean"), (N_RADIAL - 1, "tip")]
    if verbose:
        for name, s in (("Station 2", s2), ("Station 3", s3)):
            print(f"\n  {name}")
            print("    pos    r[m]   vx    v_th    v     alpha    w    beta    M    Mrel   "
                "T[K]   p[bar]  rho[kg/m3]  work[kJ/kg]    R")
            for i, lab in sel:
                print(f"    {lab:<4} {s['r'][i]:.3f} {s['vx'][i]:6.1f} {s['vt'][i]:7.1f} "
                    f"{s['v'][i]:6.1f} {s['alpha'][i]:6.1f} {s['w'][i]:6.1f} {s['beta'][i]:7.1f} "
                    f"{s['M'][i]:5.2f} {s['Mrel'][i]:5.2f} {s['T'][i]:7.1f} {s['p'][i]/1e5:6.3f} "
                    f"{s['rho'][i]:9.3f} {s['work'][i]/1e3:11.1f} {s['R'][i]:7.3f}")

    if plot_results == True:
        # ---- 6. Plot: velocity triangles at hub / mean / tip ---------------------
        # Axes: x = axial, y = tangential (positive = direction of blade motion).
        # v and w share a common root; u closes the triangle between their tips:
        #     A = (0, 0)              common origin of v and w
        #     B = (vx, w_theta)       tip of the relative velocity       A -> B  : w
        #     C = (vx, v_theta)       tip of the absolute velocity       A -> C  : v
        # with w_theta = v_theta - u, and the blade speed joins the tips  B -> C  : u
        # so that v = w + u, with u drawn on the right-hand side of the triangle.
        rows = [("Station 2 (rotor inlet)", s2), ("Station 3 (rotor exit)", s3)]
        titles = [f"{nm}, {lab}<br>"
                  f"α={s['alpha'][i]:.1f}°  β={s['beta'][i]:.1f}°  "
                  f"M={s['M'][i]:.2f}  M<sub>rel</sub>={s['Mrel'][i]:.2f}"
                  for nm, s in rows for i, lab in sel]
        fig_tri = make_subplots(rows=2, cols=3, subplot_titles=titles,
                                horizontal_spacing=0.07, vertical_spacing=0.20)

        COL = {"v": "royalblue", "u": "gray", "w": "crimson"}

        def add_arrow(idx, x0, y0, x1, y1, color, label, xshift=0, yshift=10, xanchor="center"):
            """Arrow in DATA coordinates of subplot number `idx` (row-major, 1-based)."""
            ax_id = "" if idx == 1 else str(idx)
            xr, yr = f"x{ax_id}", f"y{ax_id}"
            fig_tri.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref=xr, yref=yr,
                                   axref=xr, ayref=yr, text="", showarrow=True,
                                   arrowhead=2, arrowsize=1.1, arrowwidth=2, arrowcolor=color)
            fig_tri.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2, xref=xr, yref=yr,
                                   text=f"<b>{label}</b>", showarrow=False,
                                   font=dict(color=color, size=13),
                                   xshift=xshift, yshift=yshift, xanchor=xanchor)

        for ri, (nm, s) in enumerate(rows, start=1):
            for ci, (i, lab) in enumerate(sel, start=1):
                idx = (ri - 1) * 3 + ci
                vx_, vt_, u_ = s["vx"][i], s["vt"][i], s["u"][i]
                wt_ = vt_ - u_                                   # relative tangential velocity
                add_arrow(idx, 0, 0, vx_, vt_, COL["v"], f"v = {s['v'][i]:.0f}")
                add_arrow(idx, 0, 0, vx_, wt_, COL["w"], f"w = {s['w'][i]:.0f}")
                # u is vertical at x = vx: put its label to the right of the arrow
                add_arrow(idx, vx_, wt_, vx_, vt_, COL["u"], f"u = {u_:.0f}",
                          xshift=6, yshift=0, xanchor="left")
                # Invisible markers: annotations do not affect autorange, these do.
                fig_tri.add_trace(go.Scatter(x=[0, vx_, vx_], y=[0, wt_, vt_], mode="markers",
                                             marker=dict(size=3, color="black"),
                                             showlegend=False, hoverinfo="skip"),
                                  row=ri, col=ci)
                ax_id = "" if idx == 1 else str(idx)
                fig_tri.update_yaxes(scaleanchor=f"x{ax_id}", scaleratio=1, row=ri, col=ci)
                fig_tri.update_xaxes(title_text="axial [m/s]", row=ri, col=ci)
                if ci == 1:
                    fig_tri.update_yaxes(title_text="tangential [m/s]", row=ri, col=ci)

        fig_tri.update_layout(
            height=850, template="plotly_white", showlegend=False,
            title=(f"Velocity triangles from radial equilibrium - "
                   f"swirl: station 2 = {torsion_law_2}, station 3 = {torsion_law_3}"))
        fig_tri.write_html(f"radial_eq_outputs/velocity_triangles_hub_mean_tip_{torsion_law_2}-{torsion_law_3}_{plot_name_modifier}.html", auto_open=False)

        # ---- 6b. Compact plot: hub / mean / tip overlaid, one tile per station ---
        # Same vertex convention as above:  A=(0,0), B=(vx, w_theta), C=(vx, v_theta)
        #   A -> C : v,   A -> B : w,   B -> C : u   (v = w + u)
        # The meanline is drawn opaque with magnitudes. Hub and tip are drawn
        # semi-transparent and get a small tag at their C vertex.
        RGB = {"v": (65, 105, 225), "u": (128, 128, 128), "w": (220, 20, 60)}
        ALPHA_SPAN = 0.35            # opacity of hub / tip triangles
        mean_k = len(sel) // 2       # middle entry of `sel` is the meanline

        def rgba(key, a=1.0):
            r, g, b = RGB[key]
            return f"rgba({r},{g},{b},{a})"

        def cond_line(s, i, lab):
            return (f"{lab}: α={s['alpha'][i]:.1f}°  β={s['beta'][i]:.1f}°  "
                    f"M={s['M'][i]:.2f}  M<sub>rel</sub>={s['Mrel'][i]:.2f}")

        titles_c = [f"<b>{nm}</b><br>" + "<br>".join(cond_line(s, i, lab) for i, lab in sel)
                    for nm, s in rows]
        fig_cmp = make_subplots(rows=1, cols=2, subplot_titles=titles_c,
                                horizontal_spacing=0.10)
        for ann in fig_cmp.layout.annotations:          # only subplot titles exist here
            ann.font = dict(size=11)

        def add_arrow_c(col, x0, y0, x1, y1, color, width, label=None, label_color=None,
                        xshift=0, yshift=10, xanchor="center"):
            """Arrow in DATA coordinates of tile `col` (1 or 2)."""
            ax_id = "" if col == 1 else str(col)
            xr, yr = f"x{ax_id}", f"y{ax_id}"
            fig_cmp.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref=xr, yref=yr,
                                   axref=xr, ayref=yr, text="", showarrow=True,
                                   arrowhead=2, arrowsize=1.1, arrowwidth=width,
                                   arrowcolor=color)
            if label is not None:
                fig_cmp.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2, xref=xr, yref=yr,
                                       text=f"<b>{label}</b>", showarrow=False,
                                       font=dict(color=label_color or color, size=13),
                                       xshift=xshift, yshift=yshift, xanchor=xanchor)

        for ci, (nm, s) in enumerate(rows, start=1):
            ax_id = "" if ci == 1 else str(ci)
            xr, yr = f"x{ax_id}", f"y{ax_id}"
            # hub/tip first, meanline last so it is drawn on top
            order = [k for k in range(len(sel)) if k != mean_k] + [mean_k]
            for k in order:
                i, lab = sel[k]
                vx_, vt_, u_ = s["vx"][i], s["vt"][i], s["u"][i]
                wt_ = vt_ - u_                               # relative tangential velocity
                is_mean = (k == mean_k)
                a  = 1.0 if is_mean else ALPHA_SPAN
                lw = 2.0 if is_mean else 1.5

                add_arrow_c(ci, 0, 0, vx_, vt_, rgba("v", a), lw,
                            f"v = {s['v'][i]:.0f}" if is_mean else None)
                add_arrow_c(ci, 0, 0, vx_, wt_, rgba("w", a), lw,
                            f"w = {s['w'][i]:.0f}" if is_mean else None)
                add_arrow_c(ci, vx_, wt_, vx_, vt_, rgba("u", a), lw,
                            f"u = {u_:.0f}" if is_mean else None,
                            xshift=6, yshift=0, xanchor="left")

                if not is_mean:
                    # small, unobtrusive hub/tip tag next to the C vertex
                    fig_cmp.add_annotation(x=vx_, y=vt_, xref=xr, yref=yr, text=lab,
                                           showarrow=False, xanchor="left", xshift=6,
                                           font=dict(size=10, color="rgba(90,90,90,0.75)"))
                    # hub/mean/tip tag at the lower corner B = (vx, w_theta), where w meets u
                    fig_cmp.add_annotation(x=vx_, y=wt_, xref=xr, yref=yr, text=lab,
                                           showarrow=False, xanchor="left", yanchor="top",
                                           xshift=6, yshift=-2,
                                           font=dict(size=10, color="rgba(40,40,40,0.95)" if is_mean
                                                     else "rgba(90,90,90,0.75)"))

                # Invisible-ish markers so autorange includes every vertex
                fig_cmp.add_trace(go.Scatter(x=[0, vx_, vx_], y=[0, wt_, vt_], mode="markers",
                                             marker=dict(size=3, color="black", opacity=a),
                                             showlegend=False, hoverinfo="skip"),
                                  row=1, col=ci)

            fig_cmp.update_yaxes(scaleanchor=xr, scaleratio=1, row=1, col=ci)
            fig_cmp.update_xaxes(title_text="axial [m/s]", row=1, col=ci)
            if ci == 1:
                fig_cmp.update_yaxes(title_text="tangential [m/s]", row=1, col=ci)

        fig_cmp.update_layout(
            height=650, template="plotly_white", showlegend=False,
            margin=dict(t=170),
            title="Velocity triangles from radial equilibrium (hub / mean / tip)")
        fig_cmp.write_html(f"radial_eq_outputs/velocity_triangles_compact_{torsion_law_2}-{torsion_law_3}_{plot_name_modifier}.html", auto_open=False)
                                                                                           
    # ---- 7. Package outputs ---------------------------------------------------
    return dict(
        station2        = s2,                                                   # rotor inlet, per radial node
        station3        = s3,                                                   # rotor exit, per radial node
        im              = im,                                                   # index of the mean-radius node [-]
        xi              = xi,                                                   # span fraction, hub = 0, tip = 1 [-]
        mdot2           = mdot2,                                                # integrated mass flow, station 2 [kg/s]
        mdot3           = mdot3,                                                # integrated mass flow, station 3 [kg/s]
        mdot1_meanline  = mdot_meanline,                                        # meanline station 1 mass flow [kg/s]
        mdot2_meanline  = mdot_meanline + stator_cool_mdot,                     # meanline station 2 mass flow [kg/s]
        mdot3_meanline  = mdot_meanline + stator_cool_mdot + rotor_cool_mdot,   # meanline station 3 mass flow [kg/s]
        w_mean          = w_mean,                                               # meanline Euler specific work [J/kg]
        w_avg           = w_avg,                                                # mass-averaged Euler specific work [J/kg]
    )