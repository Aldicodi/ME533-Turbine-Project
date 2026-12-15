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

def yplus_distribution(path, cp, x_axis="surface", field="y-plus"):
    """
    Wall y+ along each side, ordered LE -> TE. Returns {"ss": (x, yplus), "ps": (x, yplus)}.
    x_axis: "surface" (s/s_side), "chord" (x/c) or "axial" (x/c_ax), as in mis_distribution.
    """
    x, y, yp = read_fluent_ascii(path, field=field)
    is_ss, s_pos, s_tot, _ = locate_on_surface(x, y, cp)

    if x_axis == "surface":
        xv = s_pos / s_tot
    else:
        xv = chord_coordinate(x, y, cp, axial=(x_axis == "axial"))

    out = {}
    for name, mask in (("ss", is_ss), ("ps", ~is_ss)):
        order = np.argsort(s_pos[mask])
        out[name] = (xv[mask][order], yp[mask][order])
    return out


def plot_yplus(results, path_html=None, x_axis="surface", target=1.0):
    """results: {label: yplus_distribution(...)}. Log y axis, dotted line at the target y+."""
    fig = go.Figure()
    for label, r in results.items():
        for side, dash in (("ss", "solid"), ("ps", "dash")):
            xv, yp = r[side]
            fig.add_trace(go.Scatter(x=xv, y=yp, mode="lines", line=dict(dash=dash),
                                     name=f"{label} {side.upper()}"))
    fig.add_hline(y=target, line=dict(dash="dot", color="gray"),
                  annotation_text=f"y+ = {target:g}")
    titles = {"chord": "x/c", "axial": "x/c<sub>ax</sub>", "surface": "s/s<sub>side</sub>"}
    fig.update_layout(xaxis_title=titles[x_axis], yaxis_title="y<sup>+</sup>",
                      yaxis_type="log", template="plotly_white")
    if path_html:
        fig.write_html(path_html)
    return fig


def _surface_paths(cp, n=1500):
    """
    Suction and pressure sides as ordered polylines, LE -> TE, each including its half of
    the LE and TE arcs (split at the arc midpoints). Returns, per side, the points, the
    cumulative arc length at each point, and a mask marking the arc portions.
    """
    le_c = cp.get("le_center", np.zeros((2, 1)))
    le_arc = _arc(le_c, cp["le_2"], cp["le_1"], cp["C"], n)               # le_2 -> nose -> le_1
    te_arc = _arc(cp["te_center"], cp["te_2"], cp["te_1"], cp["B"], n)    # te_2 -> tail -> te_1
    h_le, h_te = len(le_arc) // 2, len(te_arc) // 2

    pieces = {
        "ss": [(le_arc[h_le:], True),                          # nose -> le_1
               (_qbez(cp["le_1"], cp["C"], cp["A"], n), False),
               (_qbez(cp["A"], cp["B"], cp["te_1"], n), False),
               (te_arc[h_te:][::-1], True)],                   # te_1 -> tail
        "ps": [(le_arc[:h_le + 1][::-1], True),                # nose -> le_2
               (_qbez(cp["le_2"], cp["D"], cp["te_2"], n), False),
               (te_arc[:h_te + 1], True)],                     # te_2 -> tail
    }
    paths = {}
    for side, parts in pieces.items():
        pts = np.vstack([p for p, _ in parts])
        arc = np.concatenate([np.full(len(p), is_arc) for p, is_arc in parts])
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        paths[side] = (pts, s, arc)
    return paths


def locate_on_surface(x, y, cp):
    """
    For each wall point: which side it is on (True = suction), its arc length along that
    side from the LE nose, the side's total length, and whether it sits on an LE/TE arc.

    Points go to whichever side's curve they are nearest, so this works for mirrored
    (stator) profiles, for pressure sides that cross the chord line, and for highly
    cambered blades whose suction side runs backwards along the chord near the LE.
    """
    P = np.column_stack([x, y])
    best = {}
    for side, (pts, s, arc) in _surface_paths(cp).items():
        d = np.linalg.norm(P[:, None, :] - pts[None, :, :], axis=2)
        i = np.argmin(d, axis=1)
        best[side] = (d[np.arange(len(P)), i], s[i], s[-1], arc[i])
    is_ss = best["ss"][0] < best["ps"][0]
    pick = lambda k: np.where(is_ss, best["ss"][k], best["ps"][k])
    return is_ss, pick(1), pick(2), pick(3).astype(bool)

def _arc(center, p_from, p_to, p_next, n):
    """
    Points on the circle about `center` from p_from to p_to, going the way that continues
    smoothly into p_next after p_to (same rule as the CAD side, so it is mirror-safe).
    """
    c = _pt(center)
    a, b = _pt(p_from) - c, _pt(p_to) - c
    r = np.linalg.norm(b)
    out = _pt(p_next) - _pt(p_to)
    sense = np.sign(b[0] * out[1] - b[1] * out[0])
    ang_a, ang_b = np.arctan2(a[1], a[0]), np.arctan2(b[1], b[0])
    sweep = (ang_b - ang_a) % (2 * np.pi) if sense > 0 else -((ang_a - ang_b) % (2 * np.pi))
    ang = ang_a + sweep * np.linspace(0, 1, n)
    return c + r * np.column_stack([np.cos(ang), np.sin(ang)])
