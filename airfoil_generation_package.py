import numpy as np
import plotly.graph_objects as go


# Only a little bit of AI slop...
def bisect_argumented(f, lo, hi, argument, tol=1e-12):
    """Root of f on [lo, hi], given that f changes sign across the interval."""
    f_lo = f(lo, argument)
    f_hi = f(hi, argument)
    if f_lo * f_hi > 0:
        raise ValueError(f"No sign change on [{lo}, {hi}]: f(lo)={f_lo:.3e}, f(hi)={f_hi:.3e}")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        f_mid = f(mid, argument)
        if f_lo * f_mid <= 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return 0.5 * (lo + hi)


# Beyond this point I'm proud to say there is zero percent AI slop. I needed it for my sanity :)

def get_control_points(inlet_angle, outlet_angle, r_le, r_te, n_blades, radius, stagger, e_unguided, c_ax, inlet_wedge=15):
    # Define basic quantities
    s = 2 * np.pi * radius / n_blades # Pitch
    c_theta = (c_ax - r_le - r_te) * np.tan(-stagger * np.pi / 180) # Axial cord

    # Switching deg to rad for calcs
    inlet_wedge_rad = inlet_wedge * np.pi / 180 
    inlet_angle_rad = inlet_angle * np.pi / 180 
    outlet_angle_rad = outlet_angle * np.pi / 180 
    e_unguided_rad = e_unguided * np.pi / 180 

    # If the outlet angle is > inlet angle (more positive), then we are probably dealing with a stator, 
    # so flip the angles to use the correct pressure surface logic and we'll flip 
    # the control point y-coordinates later to orient the stator properly
    flipped_modifier = np.array([[1],[1]]) # Making it have a y coordinate of 1 or -1 so I can just multiply and not have to add a whole if statement

    if outlet_angle_rad > inlet_angle_rad:
        inlet_angle_rad *= -1
        outlet_angle_rad *= -1
        flipped_modifier = np.array([[1],[-1]]) 

    # Define easy points
    # Centers
    le_center = np.array([
        [0],
        [0]
    ])
    te_center = le_center + np.array([[c_ax], [c_theta]])

    # 4 tangency points
    le_1 = np.array([
        [le_center[0][0] - r_le * np.sin(inlet_angle_rad + inlet_wedge_rad / 2)],
        [le_center[1][0] + r_le * np.cos(inlet_angle_rad + inlet_wedge_rad / 2)]
    ])
    le_2 = np.array([
        [le_center[0][0] + r_le * np.sin(inlet_angle_rad - inlet_wedge_rad / 2)],
        [le_center[1][0] - r_le * np.cos(inlet_angle_rad - inlet_wedge_rad / 2)]
    ])

    te_1 = np.array([
        [te_center[0][0] - r_te * np.sin(outlet_angle_rad - e_unguided_rad)],
        [te_center[1][0] + r_te * np.cos(outlet_angle_rad - e_unguided_rad)]
    ])
    te_2 = np.array([
        [te_center[0][0] + r_te * np.sin(outlet_angle_rad)],
        [te_center[1][0] - r_te * np.cos(outlet_angle_rad)]
    ])

    # Next blade TE
    te_next = te_2 + np.array([[0],[s]])

    # Now for the fun points...
    # First package all to a dict that we can ship to the curvature residual function
    ship = {
        "e_unguided": e_unguided,
        "c_ax": c_ax,
        "s": s,
        "c_theta": c_theta,
        "inlet_wedge_rad": inlet_wedge_rad,
        "inlet_angle_rad": inlet_angle_rad,
        "outlet_angle_rad": outlet_angle_rad,
        "e_unguided_rad": e_unguided_rad,
        "le_1": le_1,
        "le_2": le_2,
        "te_1": te_1,
        "te_2": te_2,
        "te_next": te_next
    }

    # Then run the bisection if we have unguided turning and extract values
    if e_unguided_rad != 0:
        m_a = np.tan(np.pi / 2 + outlet_angle_rad) 
        m_b = np.tan(outlet_angle_rad - e_unguided_rad)
        
        A_matrix = np.array([
            [-m_a, 1],
            [-m_b, 1]
            ])
    
        b = np.array([
            [te_next[1][0] - m_a * te_next[0][0]],
            [te_1[1][0] - m_b * te_1[0][0]]
            ])
    
        A_min = np.linalg.inv(A_matrix) @ b

        T_min = np.linalg.norm(A_min - te_next)
        T = bisect_argumented(upper_surface_residual, T_min + s * 0.0001, s * np.cos(outlet_angle_rad) - 2 * r_te, ship)
    else:
        T = s * np.cos(outlet_angle_rad) - 2 * r_te

    control_points = throat_dependents(T, ship)

    A = control_points["A"]
    B = control_points["B"]
    C = control_points["C"]

    # Finally, get the control point for the pressure surface
    m_a = np.tan(inlet_angle_rad - inlet_wedge_rad / 2) 
    m_b = np.tan(outlet_angle_rad)
    
    A_matrix = np.array([
        [-m_a, 1],
        [-m_b, 1]
        ])

    b = np.array([
        [le_2[1][0] - m_a * le_2[0][0]],
        [te_2[1][0] - m_b * te_2[0][0]]
        ])

    D = np.linalg.inv(A_matrix) @ b

    return {
        "le_1": le_1 * flipped_modifier,
        "le_2": le_2 * flipped_modifier,
        "te_1": te_1 * flipped_modifier,
        "te_2": te_2 * flipped_modifier,
        "te_next": te_next * flipped_modifier,
        "te_center": te_center * flipped_modifier,
        "A": A * flipped_modifier, 
        "B": B * flipped_modifier, 
        "C": C * flipped_modifier,
        "D": D * flipped_modifier,
    }

def upper_surface_residual(T, ship):
    # Calc the throat dependent control points
    control_points = throat_dependents(T, ship)

    # ALRIGHTTTT BEZIERS HERE WE GOOOO

    # Leading curve, @ t=1
    lc_prime = 2 * (control_points["A"] - control_points["C"])
    lc_primeprime = 2 * (control_points["A"] - 2 * control_points["C"] + ship["le_1"])

    leading_curvature = np.linalg.det(np.column_stack((lc_prime, lc_primeprime))) / (np.linalg.norm(lc_prime) ** 3)

    # Trailing curve, @ t=0
    tc_prime = 2 * (control_points["B"] - control_points["A"])
    tc_primeprime = 2 * (ship["te_1"] - 2 * control_points["B"] + control_points["A"])

    trailing_curvature = np.linalg.det(np.column_stack((tc_prime, tc_primeprime))) / (np.linalg.norm(tc_prime) ** 3)

    # Take difference and return as residual
    return leading_curvature - trailing_curvature

def throat_dependents(T, ship):
    # Throat point
    A = ship["te_next"] + np.array([[- T * np.cos(ship["outlet_angle_rad"] + (np.pi / 2))], [- T * np.sin(ship["outlet_angle_rad"] + (np.pi / 2))]])

    # Unguided turning control point
    if ship["e_unguided_rad"] != 0:
        m_a = np.tan(ship["outlet_angle_rad"]) 
        m_b = np.tan(ship["outlet_angle_rad"] - ship["e_unguided_rad"])

        A_matrix = np.array([
            [-m_a, 1],
            [-m_b, 1]
            ])

        b = np.array([
            [A[1][0] - m_a * A[0][0]],
            [ship["te_1"][1][0] - m_b * ship["te_1"][0][0]]
            ])

        B = np.linalg.inv(A_matrix) @ b
    else:
        B = (A + ship["te_1"]) / 2

    # One last point, uppermost control point for the first Bezier
    m_a = np.tan(ship["outlet_angle_rad"]) 
    m_c = np.tan(ship["inlet_angle_rad"] + ship["inlet_wedge_rad"] / 2)
    
    A_matrix = np.array([
        [-m_a, 1],
        [-m_c, 1]
        ])

    b = np.array([
        [A[1][0] - m_a * A[0][0]],
        [ship["le_1"][1][0] - m_c * ship["le_1"][0][0]]
        ])

    C = np.linalg.inv(A_matrix) @ b

    return {"A": A, "B": B, "C": C}

def plot_airfoil(control_points, plot_name_modifier=""):
    # Unpack control points
    le_1 = control_points["le_1"]
    le_2 = control_points["le_2"]
    te_1 = control_points["te_1"]
    te_2 = control_points["te_2"]
    te_next = control_points["te_next"]
    te_center = control_points["te_center"]
    A = control_points["A"]
    B = control_points["B"]
    C = control_points["C"]
    D = control_points["D"]

    # Plot
    fig = go.Figure()

    # Bezier parameter
    t = np.linspace(0, 1, 100)

    # LE Arc
    a_1 = np.atan2(le_1[1][0], le_1[0][0]) % (2*np.pi)
    a_2 = np.atan2(le_2[1][0], le_2[0][0]) % (2*np.pi)

    da = a_2 - a_1
    a_arr = a_1 + da * t
    r_le = np.linalg.norm(le_1)

    le_arc = np.array([r_le * np.cos(a_arr), r_le * np.sin(a_arr)])
    fig.add_trace(go.Scatter(x=le_arc[0], y=le_arc[1], mode="lines", name="LE arc"))

    # TE Arc
    a_1 = np.atan2(te_1[1][0] - te_center[1][0], te_1[0][0] - te_center[0][0]) % (2*np.pi)
    a_2 = np.atan2(te_2[1][0] - te_center[1][0], te_2[0][0] - te_center[0][0]) % (2*np.pi)

    da = a_2 - a_1
    a_arr = a_2 + da * t
    r_te = np.linalg.norm((te_1 - te_center))

    te_arc = np.array([r_te * np.cos(a_arr) + te_center[0][0], r_te * np.sin(a_arr) + te_center[1][0]])
    fig.add_trace(go.Scatter(x=te_arc[0], y=te_arc[1], mode="lines", name="TE arc"))

    # Leading suction surface Bezier
    lssb = C + ((1 - t) ** 2) * (le_1 - C) + (t ** 2) * (A - C)
    fig.add_trace(go.Scatter(x=lssb[0], y=lssb[1], mode="lines", name="Leading suction surface Bezier"))

    # Trailing suction surface Bezier
    tssb = B + ((1 - t) ** 2) * (A - B) + (t ** 2) * (te_1 - B)
    fig.add_trace(go.Scatter(x=tssb[0], y=tssb[1], mode="lines", name="Trailing suction surface Bezier"))

    # Pressure surface Bezier and another pressure surface shifted to the next blade to see passage. Also include LE and TE for extra awesomeness
    s = np.linalg.norm(te_next - te_2)
    psb = D + ((1 - t) ** 2) * (le_2 - D) + (t ** 2) * (te_2 - D)

    flipped_modifier = (te_next[1][0] - te_2[1][0]) / s # Similar thing as done in the control point finder, so we can put the next PS in the right place
    next_psb = np.column_stack((le_arc + np.array([[0],[s * flipped_modifier]]), (D + ((1 - t) ** 2) * (le_2 - D) + (t ** 2) * (te_2 - D)) + np.array([[0],[s * flipped_modifier]]), te_arc + np.array([[0],[s * flipped_modifier]])))

    fig.add_trace(go.Scatter(x=psb[0], y=psb[1], mode="lines", name="Pressure surface Bezier"))
    fig.add_trace(go.Scatter(x=next_psb[0], y=next_psb[1], mode="lines", line=dict(color='rgba(60, 179, 113, 0.75)'), name="Next pressure surface Bezier"))

    # Control points for ref
    fig.add_trace(go.Scatter(x= [A[0][0], B[0][0], C[0][0], D[0][0], te_1[0][0], te_2[0][0], te_next[0][0]], y=[A[1][0], B[1][0], C[1][0], D[1][0], te_1[1][0], te_2[1][0], te_next[1][0]], mode="markers+text", text=["A", "B", "C", "D", "te_1", "te_2", "te_next"], textposition="top right", name="Control points"))

    # Throat line
    fig.add_trace(go.Scatter(x=[A[0][0], te_next[0][0]], y=[A[1][0], te_next[1][0]], mode="lines", line=dict(color='red', dash='dash'), name="Throat line"))
    
    # Keep X and Y axes scaled equally
    fig.update_yaxes(scaleanchor="x", scaleratio=1)

    fig.update_layout(template="plotly_white")
    fig.write_html(f"airfoil_outputs/airfoil_{plot_name_modifier}.html", auto_open=True)


# c = get_control_points(-60, 70, 2, 0.75, 20, 100, 40, 8, 25)
# plot_airfoil(c)