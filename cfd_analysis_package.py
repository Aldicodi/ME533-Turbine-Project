import numpy as np
import cadquery as cq

# Lower-level OpenCASCADE pieces, used only to cap the 3D blade
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing
from OCP.Geom import Geom_CylindricalSurface
from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt
from OCP.ShapeFix import ShapeFix_Face, ShapeFix_Solid
from OCP.TopoDS import TopoDS

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _xy(p):
    """(2,1) / (2,) / tuple -> plain (x, y) floats."""
    p = np.asarray(p, dtype=float).ravel()
    return float(p[0]), float(p[1])

def _scaled(cp, scale):
    """Copy of a control point dict with every point multiplied by `scale` (m -> mm)."""
    return {k: np.asarray(v, dtype=float) * scale for k, v in cp.items()}

def _v(p):
    """Point -> cq.Vector in the z = 0 plane."""
    x, y = _xy(p)
    return cq.Vector(x, y, 0.0)


def _arc_midpoint(center, p_from, p_to, p_next):
    """
    Midpoint of the circular arc about `center` that runs p_from -> p_to and then
    continues smoothly (G1) towards control point p_next.

    The direction of travel is taken from the tangent continuity at p_to, so this
    works whether or not the profile has been mirrored (flipped_modifier).
    """
    c = np.array(_xy(center))
    a = np.array(_xy(p_from)) - c
    b = np.array(_xy(p_to)) - c
    r = np.linalg.norm(b)

    # Leaving p_to towards p_next: is that a CCW (+1) or CW (-1) motion about c?
    out = np.array(_xy(p_next)) - np.array(_xy(p_to))
    sense = np.sign(b[0] * out[1] - b[1] * out[0])
    if sense == 0:
        raise ValueError("Arc end tangent is radial; check the control points")

    ang_a = np.arctan2(a[1], a[0])
    ang_b = np.arctan2(b[1], b[0])
    sweep = (ang_b - ang_a) % (2 * np.pi) if sense > 0 else -((ang_a - ang_b) % (2 * np.pi))
    ang_m = ang_a + 0.5 * sweep
    return c + r * np.array([np.cos(ang_m), np.sin(ang_m)])


# ---------------------------------------------------------------------------
# Profile curves, mean line and flow directions
# ---------------------------------------------------------------------------

def _unit(v):
    v = np.asarray(v, dtype=float).ravel()
    return v / np.linalg.norm(v)


def _qbez(P0, P1, P2, t):
    """Quadratic Bezier points at parameters t -> (n, 2)."""
    P0, P1, P2 = (np.array(_xy(p)) for p in (P0, P1, P2))
    t = np.asarray(t)[:, None]
    return (1 - t) ** 2 * P0 + 2 * (1 - t) * t * P1 + t ** 2 * P2


def _qbez_tangent(P0, P1, P2, t):
    """Quadratic Bezier first derivative at parameters t -> (n, 2)."""
    P0, P1, P2 = (np.array(_xy(p)) for p in (P0, P1, P2))
    t = np.asarray(t)[:, None]
    return 2 * (1 - t) * (P1 - P0) + 2 * t * (P2 - P1)


def mean_line(cp, n_stations=40, n_ss=4000):
    """
    Mean (camber) line as the locus of centres of circles inscribed between the pressure
    and suction surfaces, from the LE circle centre to the TE circle centre.

    For each station p on the pressure side, step along the inward normal n and find the
    radius r at which the circle centred at p + r n just touches the suction side.
    Returns an (N, 2) array of points ordered LE -> TE.
    """
    le_center = np.array(_xy(cp.get("le_center", np.zeros((2, 1)))))
    te_center = np.array(_xy(cp["te_center"]))

    # Suction side as a dense polyline (both Beziers, LE -> TE)
    t = np.linspace(0, 1, n_ss // 2)
    ss = np.vstack([_qbez(cp["le_1"], cp["C"], cp["A"], t),
                    _qbez(cp["A"], cp["B"], cp["te_1"], t)])

    def dist_to_ss(c):
        return np.min(np.linalg.norm(ss - c, axis=1))

    ts = np.linspace(0, 1, n_stations + 2)[1:-1]          # skip the arc junctions
    ps_pts = _qbez(cp["le_2"], cp["D"], cp["te_2"], ts)
    ps_tan = _qbez_tangent(cp["le_2"], cp["D"], cp["te_2"], ts)

    centres = []
    for p, d in zip(ps_pts, ps_tan):
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        # point the normal into the blade (towards the suction side); mirror-safe
        q = ss[np.argmin(np.linalg.norm(ss - p, axis=1))]
        if np.dot(n, q - p) < 0:
            n = -n
        # g(r) = distance from centre to SS minus r: positive at r = 0, negative when too big
        lo, hi = 0.0, 2 * dist_to_ss(p)
        for _ in range(60):
            r = 0.5 * (lo + hi)
            if dist_to_ss(p + r * n) - r > 0:
                lo = r
            else:
                hi = r
        centres.append(p + 0.5 * (lo + hi) * n)

    return np.vstack([le_center, np.array(centres), te_center])


def inlet_outlet_directions(cp):
    """
    Unit flow directions for the inlet/outlet blocks, taken from the profile itself:
      inlet : bisector of the SS and PS tangents at the LE  (= inlet angle; the wedge cancels)
      outlet: PS tangent at the TE                          (= outlet angle beta_2)
    Both point downstream and both follow any mirroring of the profile.
    """
    ss_le = _unit(np.array(_xy(cp["C"])) - np.array(_xy(cp["le_1"])))
    ps_le = _unit(np.array(_xy(cp["D"])) - np.array(_xy(cp["le_2"])))
    d_in = _unit(ss_le + ps_le)
    d_out = _unit(np.array(_xy(cp["te_2"])) - np.array(_xy(cp["D"])))
    return d_in, d_out


# ---------------------------------------------------------------------------
# Blade
# ---------------------------------------------------------------------------

def blade_wire(cp):
    """
    Closed wire of the profile, built from exact geometry:
    LE arc -> pressure-side Bezier -> TE arc -> trailing SS Bezier -> leading SS Bezier.
    """
    le_center = cp.get("le_center", np.zeros((2, 1)))
    le_1, le_2 = cp["le_1"], cp["le_2"]
    te_1, te_2 = cp["te_1"], cp["te_2"]
    A, B, C, D = cp["A"], cp["B"], cp["C"], cp["D"]

    # LE arc: traversed le_2 -> le_1 it continues into the suction side towards C
    le_mid = _arc_midpoint(le_center, le_2, le_1, C)
    # TE arc: traversed te_2 -> te_1 it continues into the suction side towards B
    te_mid = _arc_midpoint(cp["te_center"], te_2, te_1, B)

    edges = [
        cq.Edge.makeThreePointArc(_v(le_1), _v(le_mid), _v(le_2)),  # LE nose
        cq.Edge.makeBezier([_v(le_2), _v(D), _v(te_2)]),            # pressure side
        cq.Edge.makeThreePointArc(_v(te_2), _v(te_mid), _v(te_1)),  # TE
        cq.Edge.makeBezier([_v(te_1), _v(B), _v(A)]),               # SS, throat -> TE (reversed)
        cq.Edge.makeBezier([_v(A), _v(C), _v(le_1)]),               # SS, LE -> throat (reversed)
    ]
    return cq.Wire.assembleEdges(edges), edges


# ---------------------------------------------------------------------------
# Domain
# ---------------------------------------------------------------------------

def make_domain(cp, inlet_factor=1.5, outlet_factor=1.5, n_camber=40, scale=1000.0):
    """
    Build the 2D blade-to-blade CFD domain (z = 0 plane) from the control point dict.

    Required keys: le_1, le_2, te_1, te_2, te_next, te_center, A, B, C, D
    Optional key : le_center (defaults to the origin)

    The camber line is computed as the mean line of the profile (see mean_line). The
    periodic boundaries are that line shifted by +/- half the pitch vector (te_next - te_2);
    the upper one is an exact translate of the lower one, so the pair is periodic by
    construction. The inlet/outlet blocks extend along the inlet and outlet flow directions,
    over inlet_factor / outlet_factor times the blade's axial chord (measured axially).

    Returns (face, edges, camber) where `edges` groups the boundary edges by role and
    `camber` is the (N, 2) mean-line point array.
    """

    # IMPORTANT!!! CADQuery likes mm, we don't... so let's make cq happy
    cp = {k: np.asarray(v, dtype=float) * scale for k, v in cp.items()}

    # --- blade -------------------------------------------------------------
    b_wire, b_edges = blade_wire(cp)
    c_ax = cq.Face.makeFromWires(b_wire).BoundingBox().xlen

    # --- camber, pitch, flow directions ----------------------------------
    camber = mean_line(cp, n_stations=n_camber)
    pitch = np.array(_xy(cp["te_next"])) - np.array(_xy(cp["te_2"]))
    half = 0.5 * pitch
    d_in, d_out = inlet_outlet_directions(cp)

    # --- periodic curves ----------------------------------------------------
    # Spline through the offset mean line, with end tangents forced to the inlet/outlet
    # directions so the joins to the straight extensions are smooth (no corner).
    lower_pts = camber - half
    per_lower = cq.Edge.makeSpline(
        [cq.Vector(x, y, 0.0) for x, y in lower_pts],
        tangents=[cq.Vector(*d_in, 0.0), cq.Vector(*d_out, 0.0)],
    )
    # Built as a translate, not from its own points, so the pair matches exactly
    per_upper = per_lower.translate(cq.Vector(pitch[0], pitch[1], 0.0))

    # --- corners -------------------------------------------------------------
    Ls, Le = lower_pts[0], lower_pts[-1]
    Us, Ue = Ls + pitch, Le + pitch
    # step along the flow direction until the axial distance is factor * c_ax
    in_lo = Ls - d_in * (inlet_factor * c_ax / abs(d_in[0]))
    out_lo = Le + d_out * (outlet_factor * c_ax / abs(d_out[0]))
    in_hi = in_lo + pitch
    out_hi = out_lo + pitch

    # --- outer boundary, walked as one loop ------------------------------
    inlet_per_lo = cq.Edge.makeLine(_v(in_lo), _v(Ls))
    outlet_per_lo = cq.Edge.makeLine(_v(Le), _v(out_lo))
    outlet = cq.Edge.makeLine(_v(out_lo), _v(out_hi))
    outlet_per_hi = cq.Edge.makeLine(_v(out_hi), _v(Ue))
    inlet_per_hi = cq.Edge.makeLine(_v(Us), _v(in_hi))
    inlet = cq.Edge.makeLine(_v(in_hi), _v(in_lo))

    outer = cq.Wire.assembleEdges([
        inlet_per_lo, per_lower, outlet_per_lo,
        outlet,
        outlet_per_hi, per_upper, inlet_per_hi,
        inlet,
    ])

    # --- sanity checks -----------------------------------------------------
    for name, edge in (("lower", per_lower), ("upper", per_upper)):
        gap = edge.distance(b_wire)
        if gap < 1e-6 * c_ax:
            raise ValueError(
                f"The {name} periodic curve touches the blade (gap = {gap:.3g}). "
                "The camber line is probably not centred in the profile: "
                "check cp['camber'] against the suction/pressure surfaces."
            )

    face = cq.Face.makeFromWires(outer, [b_wire])
    if not face.isValid():
        raise ValueError("Domain face is invalid (self-intersecting boundary?)")

    edges = {
        "inlet": [inlet],
        "outlet": [outlet],
        "periodic_lower": [inlet_per_lo, per_lower, outlet_per_lo],
        "periodic_upper": [inlet_per_hi, per_upper, outlet_per_hi],
        "blade": b_edges,
    }
    return face, edges, camber


def export_domain(face, path="CFD_domains/test_domain.step"):
    """Write the domain face to STEP (CadQuery writes millimetres)."""
    print("Exporting...")
    cq.exporters.export(cq.Workplane("XY").add(face), path)
    print("Should have exported!")


# ---------------------------------------------------------------------------
# 3D blade: wrap 2D sections onto cylinders and loft
# ---------------------------------------------------------------------------

def _wrap(x, y, r):
    """Blade-to-blade plane (x axial, y = r*theta) -> Cartesian, machine axis along X."""
    theta = y / r
    return x, r * np.cos(theta), r * np.sin(theta)


def _wrap_tangent(tx, ty, y, r):
    """Push a 2D tangent through the wrap (its Jacobian)."""
    theta = y / r
    return tx, -np.sin(theta) * ty, np.cos(theta) * ty


def wrapped_section(cp, radius, n_pts=60, stack=True, scale=1000.0, n_blades=None):
    """
    One blade section wrapped onto the cylinder of the given radius.

    cp and radius are in metres. The section is built in mm (x scale), so the returned
    wire is in mm. Each of the five profile edges (LE arc, PS, TE arc, SS trailing,
    SS leading) is sampled, mapped with x -> x, y -> r*theta, and refitted as a 3D spline
    with its end tangents mapped exactly, so the wrapped section stays tangent-continuous
    at every junction and every section has the same five-edge topology for the loft.

    stack=True moves the section so its area centroid sits at x = 0, theta = 0
    (centroid stacking on a radial line). If n_blades is given, the pitch in cp is checked
    against 2*pi*r/N as a units/consistency check.
    """
    cp = _scaled(cp, scale)
    r = radius * scale

    if n_blades is not None:
        pitch = np.linalg.norm(np.array(_xy(cp["te_next"])) - np.array(_xy(cp["te_2"])))
        expected = 2 * np.pi * r / n_blades
        if abs(pitch - expected) > 1e-3 * expected:
            raise ValueError(
                f"Section pitch {pitch:.4g} mm does not match 2*pi*r/N = {expected:.4g} mm "
                f"at r = {r:.4g} mm: check units or that cp was built at this radius"
            )

    wire2d, edges2d = blade_wire(cp)

    shift = np.zeros(2)
    if stack:
        c = cq.Face.makeFromWires(wire2d).Center()
        shift = -np.array([c.x, c.y])

    ts = np.linspace(0.0, 1.0, n_pts)
    edges3d = []
    for e in edges2d:
        pts = []
        for t in ts:
            p = e.positionAt(t)
            x, y = p.x + shift[0], p.y + shift[1]
            pts.append(cq.Vector(*_wrap(x, y, r)))
        tans = []
        for t in (0.0, 1.0):
            p, d = e.positionAt(t), e.tangentAt(t)
            tans.append(cq.Vector(*_wrap_tangent(d.x, d.y, p.y + shift[1], r)))
        edges3d.append(cq.Edge.makeSpline(pts, tangents=tans))

    return cq.Wire.assembleEdges(edges3d)


def make_blade_3d(sections, radii, n_pts=60, stack=True, scale=1000.0, n_blades=None):
    """
    Loft a 3D blade through wrapped sections, hub -> tip.

    sections : list of control point dicts, hub first (e.g. [cp_hub, cp_mean, cp_tip]),
               each built at its own radius, in metres
    radii    : matching list of radii in metres
    n_blades : optional blade count, used to check each section's pitch against its radius

    Returns (solid, wires). The solid is in mm with the machine axis along X, ready for
    export_blade(). The loft is smooth (not ruled) and passes through every section.
    """
    if len(sections) != len(radii):
        raise ValueError("Need one radius per section")
    if len(sections) < 2:
        raise ValueError("Need at least two sections to loft")
    if any(r2 <= r1 for r1, r2 in zip(radii, radii[1:])):
        raise ValueError("Radii must increase from hub to tip")
    if max(radii) > 10:
        raise ValueError(f"Radii look like they are not in metres: {radii}")

    wires = [wrapped_section(cp, r, n_pts=n_pts, stack=stack, scale=scale, n_blades=n_blades)
             for cp, r in zip(sections, radii)]

    # Side surface through all sections. OpenCASCADE can only cap a loft with planar faces,
    # and the wrapped end sections lie on cylinders, so cap them ourselves with exact
    # cylindrical faces at the hub and tip radii, then sew everything into a solid.
    side = cq.Solid.makeLoft(wires, ruled=False)
    caps = [_cylinder_cap(wires[0], radii[0] * scale),
            _cylinder_cap(wires[-1], radii[-1] * scale)]

    sew = BRepBuilderAPI_Sewing(1e-4)
    for f in side.Faces() + caps:
        sew.Add(f.wrapped)
    sew.Perform()
    solid = cq.Solid.makeSolid(cq.Shell(TopoDS.Shell_s(sew.SewedShape())))
    fix = ShapeFix_Solid(solid.wrapped)
    fix.Perform()
    solid = cq.Solid(fix.Solid())

    if not solid.isValid():
        raise ValueError("Lofted blade is not a valid solid")
    return solid, wires


def _cylinder_cap(wire, r):
    """Face on the cylinder of radius r (mm, axis = X) bounded by a wrapped section wire."""
    surf = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), r)
    face = BRepBuilderAPI_MakeFace(surf, wire.wrapped, True).Face()
    fix = ShapeFix_Face(face)
    fix.Perform()
    return cq.Face(fix.Face())


def export_blade(solid, path="CFD_domains/blade_3d.step"):
    """Write the blade solid to STEP (mm)."""
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cq.exporters.export(cq.Workplane("XY").add(solid), path)
    if not os.path.exists(path):
        raise IOError(f"STEP export failed: {path} was not written")