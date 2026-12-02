"""
Isentropic Mach number distributions from Fluent wall pressure exports.

Pipeline:
    1. Fluent: File > Export > Solution Data > ASCII, blade wall zone(s), field
       "Static Pressure", comma delimiter. (Operating pressure 0 Pa -> absolute pressures.)
    2. read_fluent_ascii()  -> x, y [m], p [Pa]
    3. chord_coordinate()   -> x/c along the chord line (stagger accounted for)
    4. split_sides()        -> suction / pressure side, using the control points
    5. isentropic_mach()    -> M_is from the inlet total state with Cantera
    6. plot_mis()           -> plotly figure

All lengths in metres: Fluent exports SI, and the control points are in metres, so the
exported wall points sit directly on the profile built from the same control point dict.
"""

import numpy as np
import cantera as ct
import plotly.graph_objects as go


# ---------------------------------------------------------------------------
# 1. Reading the Fluent export
# ---------------------------------------------------------------------------

def read_fluent_ascii(path, field="pressure"):
    """
    Read a Fluent ASCII surface export. Returns x, y, value arrays.

    Handles comma- or space-delimited files. Column names are matched loosely, so
    'x-coordinate', 'y-coordinate' and 'pressure' / 'absolute-pressure' all work.
    """
    with open(path) as f:
        header = f.readline()
    delim = "," if "," in header else None
    names = [h.strip().lower() for h in (header.split(",") if delim else header.split())]

    data = np.loadtxt(path, delimiter=delim, skiprows=1, ndmin=2)

    def col(key):
        hits = [i for i, n in enumerate(names) if key in n]
        if not hits:
            raise KeyError(f"No column containing '{key}' in {names}")
        return data[:, hits[0]]

    return col("x-coordinate"), col("y-coordinate"), col(field)


# ---------------------------------------------------------------------------
# 2. Geometry from the control points
# ---------------------------------------------------------------------------

def _pt(p):
    return np.asarray(p, dtype=float).ravel()[:2]


def _qbez(P0, P1, P2, n=400):
    t = np.linspace(0, 1, n)[:, None]
    P0, P1, P2 = _pt(P0), _pt(P1), _pt(P2)
    return (1 - t) ** 2 * P0 + 2 * (1 - t) * t * P1 + t ** 2 * P2


def chord_frame(cp, r_le, r_te):
    """
    Chord line of the profile: from the LE circle's extreme point to the TE circle's
    extreme point, along the line joining the two circle centres. Returns (LE, unit, c).
    """
    le_c = _pt(cp.get("le_center", np.zeros((2, 1))))
    te_c = _pt(cp["te_center"])
    e = (te_c - le_c) / np.linalg.norm(te_c - le_c)
    le = le_c - r_le * e
    te = te_c + r_te * e
    return le, e, np.linalg.norm(te - le)


def chord_coordinate(x, y, cp, r_le, r_te, axial=False):
    """
    x/c of each point: projection onto the chord line, so stagger is accounted for.
    With axial=True, returns x/c_ax instead (plain axial position over axial chord).
    """
    P = np.column_stack([x, y])
    if axial:
        x0, x1 = P[:, 0].min(), P[:, 0].max()
        return (P[:, 0] - x0) / (x1 - x0)
    le, e, c = chord_frame(cp, r_le, r_te)
    return (P - le) @ e / c


def split_sides(x, y, cp):
    """
    Boolean mask, True on the suction side. Each point goes to whichever surface curve
    it is nearest (SS = both suction Beziers, PS = pressure Bezier). Points on the LE/TE
    arcs split at the arc midpoints automatically. Works for mirrored (stator) profiles,
    and for pressure sides that cross the chord line.
    """
    ss = np.vstack([_qbez(cp["le_1"], cp["C"], cp["A"]),
                    _qbez(cp["A"], cp["B"], cp["te_1"])])
    ps = _qbez(cp["le_2"], cp["D"], cp["te_2"])
    P = np.column_stack([x, y])
    d_ss = np.min(np.linalg.norm(P[:, None, :] - ss[None, :, :], axis=2), axis=1)
    d_ps = np.min(np.linalg.norm(P[:, None, :] - ps[None, :, :], axis=2), axis=1)
    return d_ss < d_ps


# ---------------------------------------------------------------------------
# 3. Isentropic Mach number
# ---------------------------------------------------------------------------

def isentropic_mach(gas, p0, T0, p_wall):
    """
    M_is at each wall pressure: isentropic expansion from the inlet total state (p0, T0)
    down to p_wall. Uses the gas's real properties (no constant-gamma assumption).

    gas   : cantera Solution with the working fluid's composition (its state is changed)
    p0, T0: inlet total pressure [Pa] and temperature [K]. For a rotor section in a
            stationary cascade, use the RELATIVE total conditions.
    """
    gas.TP = T0, p0
    s0, h0 = gas.entropy_mass, gas.enthalpy_mass

    states = ct.SolutionArray(gas, len(p_wall))
    states.SP = s0, np.asarray(p_wall, dtype=float)
    v = np.sqrt(np.clip(2 * (h0 - states.enthalpy_mass), 0, None))
    return v / states.sound_speed


# ---------------------------------------------------------------------------
# 4. Putting it together
# ---------------------------------------------------------------------------

def mis_distribution(path, cp, r_le, r_te, gas, p0, T0, axial=False):
    """
    Full pipeline for one export file. Returns a dict with sorted SS and PS arrays:
    {"ss": (xc, M_is, p), "ps": (xc, M_is, p)}.
    """
    x, y, p = read_fluent_ascii(path)
    xc = chord_coordinate(x, y, cp, r_le, r_te, axial=axial)
    is_ss = split_sides(x, y, cp)
    M = isentropic_mach(gas, p0, T0, p)

    out = {}
    for name, mask in (("ss", is_ss), ("ps", ~is_ss)):
        order = np.argsort(xc[mask])
        out[name] = (xc[mask][order], M[mask][order], p[mask][order])
    return out


def plot_mis(results, path_html=None, axial=False):
    """
    results: {label: mis_distribution(...)} so several sections (hub/mean/tip) or cases
    overlay on one plot. Suction side solid, pressure side dashed.
    """
    fig = go.Figure()
    for label, r in results.items():
        for side, dash in (("ss", "solid"), ("ps", "dash")):
            xc, M, _ = r[side]
            fig.add_trace(go.Scatter(x=xc, y=M, mode="lines", line=dict(dash=dash),
                                     name=f"{label} {side.upper()}"))
    fig.update_layout(xaxis_title="x/c<sub>ax</sub>" if axial else "x/c",
                      yaxis_title="M<sub>is</sub>", template="plotly_white")
    if path_html:
        fig.write_html(path_html)
    return fig
