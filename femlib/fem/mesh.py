# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.mesh -- GEOMETRY REGISTRY, MESH GENERATION, QUALITY, REFINEMENT
================================================================================

WHY SEVERAL GEOMETRIES ARE NECESSARY
------------------------------------
It is tempting to fix a single domain and be done with it, but verification
forbids that.  Each credible check of a solver needs the domain for which its
reference answer exists:

    UNIT_SQUARE       manufactured solutions -- the geometry must contribute
                      NOTHING so that only the discretisation is under test
    PLANE_CHANNEL     plane Poiseuille (exact closed form), and turbulent
                      channel / log-law verification
    LID_CAVITY        Ghia tabulated centreline data  [Ghia82]
    BACKWARD_STEP     reattachment length, and a genuine test of the outflow
                      condition  [Gartling90]
    CYLINDER_CHANNEL  drag / lift / Strouhal reference values  [SchaferTurek96]
    BLOCK_CHANNEL     the earlier solvers' benchmark, kept for continuity
    BUBBLE_CHANNEL    circularity, centre of mass, rise velocity  [Hysing09]

So the domain is a REGISTRY entry, not a hard-coded constant.  Each geometry
declares its extent, its boundary predicates and its characteristic length, and
every mesh generator consumes that description uniformly.

WHY THE CYLINDER IS THE PRIMARY GEOMETRY
----------------------------------------
Two reasons, both of which make the solver's options MATTER rather than being
decorative:

  1.  A CURVED boundary makes the element order consequential.  Because the
      isoparametric map uses the same basis for geometry and solution, a
      straight-sided P1/Q1 element turns the circle into a polygon (geometric
      error O(h^2)), while P2/Q2 curves the edge (O(h^3)).  On a square block
      both represent the geometry exactly, so the choice is invisible.
  2.  Separation is PREDICTED, not pinned.  A sharp corner fixes the separation
      point regardless of the turbulence model, so every model gives nearly the
      same answer.  On a smooth cylinder the separation angle is model-dependent,
      so the models actually differentiate.

MESH INDEPENDENCE IS BUILT IN, NOT BOLTED ON
--------------------------------------------
A finite element result means nothing until it stops changing under refinement.
That requires refinement to be a first-class operation, so every generator takes
a single ``refine`` factor that scales the target element size CONSISTENTLY:

    h_target -> h_target / refine

and ``refinement_sequence()`` produces the nested family with a constant ratio
that Richardson extrapolation requires.  Building this in from the start is
deliberate: retrofitting a refinement parameter onto a generator that hard-codes
its counts is exactly how mesh studies end up not being done.

References
----------
[Delaunay34]      empty-circumcircle property; maximises the minimum angle
[Shewchuk02]      Delaunay refinement, quality guarantees, boundary conformity
[Persson04]       size-function-driven point placement (distmesh)
[Knupp01]         algebraic mesh-quality metrics
[SchaferTurek96]  the cylinder benchmark geometry
[Hysing09]        the rising-bubble benchmark geometry
[Roache98]        Richardson extrapolation and grid-convergence practice

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np
from scipy.spatial import Delaunay

from ..config import Geometry, MeshType
from .elements import ELEMENTS, jacobians


# =============================================================================
#  SECTION 1 -- GEOMETRY REGISTRY
# =============================================================================
#  Each geometry is described by:
#     extent            bounding box (x0, x1, y0, y1)
#     char_length       the length used to define the Reynolds number
#     holes             list of interior obstacles (circles / rectangles)
#     boundary_of(x,y)  classification of a point into a named boundary
#     inlet_profile     prescribed inflow, or None where there is no inflow
#
#  Keeping the boundary CLASSIFICATION with the geometry (rather than in the
#  solver) is what lets one solver handle seven domains without branching.
# -----------------------------------------------------------------------------

class Circle:
    """An interior circular hole (the cylinder, or the initial bubble)."""

    def __init__(self, cx, cy, radius):
        self.cx, self.cy, self.r = cx, cy, radius

    def contains(self, x, y, tol=0.0):
        """True for points strictly inside the circle (within tol)."""
        return (x - self.cx) ** 2 + (y - self.cy) ** 2 < (self.r - tol) ** 2

    def distance(self, x, y):
        """Signed distance: negative inside, positive outside."""
        return np.sqrt((x - self.cx) ** 2 + (y - self.cy) ** 2) - self.r

    def on_boundary(self, x, y, tol=1e-9):
        return np.abs(self.distance(x, y)) < tol

    def project(self, x, y):
        """Project a point radially onto the circle.

        Needed when a mesh vertex or a higher-order mid-side node must lie ON
        the curved boundary rather than on the chord -- this is what makes a P2
        element genuinely curved.
        """
        dx, dy = x - self.cx, y - self.cy
        d = np.sqrt(dx * dx + dy * dy)
        d = np.where(d < 1e-30, 1.0, d)          # avoid 0/0 at the centre
        return self.cx + self.r * dx / d, self.cy + self.r * dy / d


class Rectangle:
    """An interior rectangular hole (the square block)."""

    def __init__(self, x0, x1, y0, y1):
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1

    def contains(self, x, y, tol=0.0):
        return ((x > self.x0 + tol) & (x < self.x1 - tol) &
                (y > self.y0 + tol) & (y < self.y1 - tol))

    def distance(self, x, y):
        """Signed distance to the rectangle (negative inside)."""
        dx = np.maximum.reduce([self.x0 - x, np.zeros_like(x), x - self.x1])
        dy = np.maximum.reduce([self.y0 - y, np.zeros_like(y), y - self.y1])
        outside = np.sqrt(dx * dx + dy * dy)
        #  Inside, the distance is the negative of the smallest gap to a face.
        inside = -np.minimum.reduce([x - self.x0, self.x1 - x,
                                     y - self.y0, self.y1 - y])
        return np.where((dx == 0) & (dy == 0), inside, outside)

    def on_boundary(self, x, y, tol=1e-9):
        return np.abs(self.distance(x, y)) < tol


class GeometryDef:
    """Complete description of one computational domain."""

    def __init__(self, name, extent, char_length, holes=(),
                 inlet_kind="none", u_mean=1.0, description="",
                 inlet_range=None):
        self.name = name
        self.x0, self.x1, self.y0, self.y1 = extent
        self.char_length = char_length
        self.holes = list(holes)
        self.inlet_kind = inlet_kind      # "parabolic" | "uniform" | "lid" | "none"
        self.u_mean = u_mean
        self.description = description
        #  Vertical extent of the inlet, as (y_lo, y_hi).  Normally the full
        #  channel height, but a backward-facing step admits flow over only PART
        #  of the inlet plane -- the remainder is the step face, a solid wall.
        #  Modelling the step this way (rather than as a carved hole) matches
        #  Gartling's configuration exactly and avoids an artificial upstream
        #  channel.  [Gartling90]
        self.inlet_range = inlet_range if inlet_range is not None else \
            (extent[2], extent[3])

    # -- geometric queries ---------------------------------------------------

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0

    def inside(self, x, y, margin=0.0):
        """True for points in the fluid domain (inside the box, outside holes).

        Parameters
        ----------
        margin : float
            A POSITIVE margin means "inside by at least this distance": the box
            is shrunk by ``margin`` and every hole is grown by ``margin``.  This
            single, unambiguous sense is deliberate -- an earlier version took a
            ``tol`` that was added to the box and NEGATED for the holes, so one
            call site meant to exclude points near the block actually admitted
            points 0.35h INSIDE it, leaving stray nodes in the obstacle.  The
            area self-test is what exposed that.
        """
        ok = ((x >= self.x0 + margin) & (x <= self.x1 - margin) &
              (y >= self.y0 + margin) & (y <= self.y1 - margin))
        for h in self.holes:
            #  A point is acceptable only if it is outside the hole grown by
            #  `margin`, i.e. its signed distance exceeds +margin.
            ok &= h.distance(x, y) > margin
        return ok

    def wall_distance(self, x, y):
        """Distance to the nearest solid wall.

        Required by every wall-dependent turbulence model (the SA and SST
        blending functions, the mixing length, the DDES switch).  For these
        geometries it is available in closed form, so no eikonal solve is needed.
        """
        d = np.minimum(y - self.y0, self.y1 - y)         # bottom and top walls
        for h in self.holes:
            d = np.minimum(d, np.abs(h.distance(x, y)))
        return np.maximum(d, 1e-12)

    def classify_boundary(self, coords, tol=1e-9):
        """Classify every node into named boundary sets.

        Returns a dict of boolean masks.  Keys always present:
            inlet, outlet, wall_top, wall_bottom, hole, noslip, lid

        The ``noslip`` set is the union of everything where zero velocity is
        imposed; it is what the Dirichlet routine consumes.
        """
        x, y = coords[:, 0], coords[:, 1]
        on_left = np.abs(x - self.x0) < tol
        on_right = np.abs(x - self.x1) < tol
        on_bot = np.abs(y - self.y0) < tol
        on_top = np.abs(y - self.y1) < tol

        on_hole = np.zeros(coords.shape[0], dtype=bool)
        for h in self.holes:
            on_hole |= h.on_boundary(x, y, tol=1e-7)

        sets = dict(wall_top=on_top, wall_bottom=on_bot, hole=on_hole,
                    lid=np.zeros_like(on_top))

        if self.inlet_kind == "lid":
            #  Lid-driven cavity: all four sides are walls; the top MOVES.
            sets["inlet"] = np.zeros_like(on_left)
            sets["outlet"] = np.zeros_like(on_left)
            sets["lid"] = on_top
            sets["noslip"] = on_left | on_right | on_bot | on_hole
        elif self.inlet_kind == "none":
            #  No inflow or outflow: every side is a wall (used by MMS, where
            #  Dirichlet data comes from the manufactured solution itself).
            sets["inlet"] = np.zeros_like(on_left)
            sets["outlet"] = np.zeros_like(on_left)
            sets["noslip"] = on_left | on_right | on_bot | on_top | on_hole
        else:
            #  Inflow is admitted only over ``inlet_range``; the rest of the
            #  left-hand plane is a solid wall.  For a full-height inlet this
            #  reduces to the usual "the whole left side is the inlet".
            ylo, yhi = self.inlet_range
            in_range = (y >= ylo - tol) & (y <= yhi + tol)
            sets["inlet"] = on_left & in_range
            sets["outlet"] = on_right
            #  Corner convention: where the inlet meets a wall, NO-SLIP WINS.
            #  Two conditions at one node would over-determine the system, and
            #  the wall is the physically correct choice -- the fluid cannot slip
            #  along a solid surface.  This yields the standard "clipped" inlet.
            #  The step face (the part of the left plane outside inlet_range) is
            #  likewise a no-slip wall.
            sets["noslip"] = on_top | on_bot | on_hole | (on_left & ~in_range)

        return sets

    def inlet_velocity(self, y):
        """Prescribed streamwise inlet velocity u(y).

        The parabola spans ``inlet_range`` rather than the full channel height,
        so a partial inlet (the backward-facing step) is handled correctly: the
        profile vanishes at both ends of the OPEN part of the inlet plane, which
        for the step means it vanishes at the step lip.

        The profile is normalised so its MEAN over the open part is ``u_mean``,
        which is the Schafer-Turek convention -- note the PEAK is then
        1.5*u_mean.  Getting this wrong by a factor of 1.5 would silently change
        the effective Reynolds number, so the convention is stated explicitly.
        """
        y = np.asarray(y, dtype=float)
        if self.inlet_kind == "parabolic":
            ylo, yhi = self.inlet_range
            Hin = yhi - ylo
            yy = (y - ylo) / Hin
            u = 6.0 * self.u_mean * yy * (1.0 - yy)
            #  Clamp outside the open part: that region is the step face (wall).
            return np.where((yy >= 0.0) & (yy <= 1.0), u, 0.0)
        if self.inlet_kind == "uniform":
            return np.full_like(y, self.u_mean)
        return np.zeros_like(y)


#  ---------------------------------------------------------------------------
#  The registry itself.
#  ---------------------------------------------------------------------------

def geometry_def(geom):
    """Return the GeometryDef for a Geometry enum member."""

    if geom is Geometry.CYLINDER_CHANNEL:
        #  Schafer-Turek benchmark 2D-1 / 2D-2.  The cylinder centre is at
        #  (0.2, 0.2) in a channel of height 0.41, i.e. deliberately 0.005 BELOW
        #  mid-height.  That asymmetry is essential: a perfectly centred cylinder
        #  has a symmetric steady solution that must be broken by numerical noise
        #  before shedding starts, which makes the onset time mesh-dependent.
        #  Re is based on the cylinder DIAMETER and the MEAN inflow.
        #  u_mean = 0.2 is the BENCHMARK's own value, not an arbitrary choice.
        #  Schafer-Turek specify U_mean = 0.2 with nu = 1e-3, giving Re = 20.
        #  Adopting their scaling exactly means every reported quantity is
        #  directly comparable with no rescaling anywhere.
        #
        #  This matters for the DIMENSIONAL quantities.  C_D and C_L are
        #  dimensionless and so are scaling-independent, but the pressure drop
        #  scales as rho*U^2.  Running at U = 1.0 and comparing dP against their
        #  table gives a discrepancy of exactly (1.0/0.2)^2 = 25 -- which looks
        #  alarmingly like a solver bug and is nothing of the kind.  That
        #  happened during development: dP came out at 2.9031 against a quoted
        #  0.1172, and the ratio to the correctly rescaled value 0.1172*25 = 2.93
        #  was 0.991, i.e. agreement to 0.9%.  Using the benchmark's scaling
        #  removes the whole class of error.
        return GeometryDef(
            "cylinder_channel", (0.0, 2.2, 0.0, 0.41), char_length=0.1,
            holes=[Circle(0.2, 0.2, 0.05)],
            inlet_kind="parabolic", u_mean=0.2,
            description="Schafer-Turek cylinder in channel; Re = u_mean*D/nu, "
                        "u_mean = 0.2 (benchmark scaling)")

    if geom is Geometry.BLOCK_CHANNEL:
        #  The square block of the earlier solvers.  Re based on block height.
        return GeometryDef(
            "block_channel", (0.0, 20.0, 0.0, 2.5), char_length=1.0,
            holes=[Rectangle(3.0, 4.0, 0.0, 1.0)],
            inlet_kind="uniform", u_mean=1.0,
            description="square block on the bottom wall; Re = V*H_b/nu")

    if geom is Geometry.LID_CAVITY:
        #  Unit cavity, lid moving in +x.  No inflow or outflow at all, so this
        #  isolates the convection-diffusion-pressure coupling from any
        #  boundary-condition subtlety.  Re based on the cavity side.
        return GeometryDef(
            "lid_cavity", (0.0, 1.0, 0.0, 1.0), char_length=1.0,
            inlet_kind="lid", u_mean=1.0,
            description="lid-driven cavity; Re = U*L/nu  [Ghia82]")

    if geom is Geometry.BACKWARD_STEP:
        #  Gartling's configuration.  The domain is the channel DOWNSTREAM of the
        #  step, y in [-0.5, 0.5], and the step is represented as a boundary
        #  condition rather than a carved hole: inflow enters over the upper half
        #  y in [0, 0.5] only, and the lower half of the inlet plane is the step
        #  face, a no-slip wall.
        #
        #  Modelling it this way is both simpler and more faithful than carving a
        #  rectangle -- an earlier version of this file placed a hole at
        #  x in [-1, 0], entirely outside the domain, where it carved nothing at
        #  all.  The area self-test caught that, which is precisely why the test
        #  compares against the analytic area.
        #
        #  Reference: Gartling's inflow is the fully-developed parabola over the
        #  upper half, u = 24 y (0.5 - y), whose mean over that half is 1.
        return GeometryDef(
            "backward_step", (0.0, 30.0, -0.5, 0.5), char_length=1.0,
            inlet_kind="parabolic", u_mean=1.0, inlet_range=(0.0, 0.5),
            description="backward-facing step; Re = 800 reference [Gartling90]")

    if geom is Geometry.PLANE_CHANNEL:
        #  Plain channel, no obstacle: the Poiseuille verification domain and the
        #  turbulent-channel domain.
        return GeometryDef(
            "plane_channel", (0.0, 4.0, 0.0, 1.0), char_length=1.0,
            inlet_kind="parabolic", u_mean=1.0,
            description="plane channel for Poiseuille / log-law verification")

    if geom is Geometry.UNIT_SQUARE:
        #  MMS domain.  inlet_kind="none" so all four sides are Dirichlet, taken
        #  from the manufactured solution.  The geometry contributes nothing,
        #  which is exactly what a discretisation test requires.
        return GeometryDef(
            "unit_square", (0.0, 1.0, 0.0, 1.0), char_length=1.0,
            inlet_kind="none", u_mean=1.0,
            description="unit square for manufactured solutions [Roache02]")

    if geom is Geometry.BUBBLE_CHANNEL:
        #  Hysing benchmark: 1 x 2 domain, bubble of radius 0.25 centred at
        #  (0.5, 0.5).  NOTE the bubble is NOT a hole -- it is a second fluid.
        #  It is registered here only so the mesh can be refined around its
        #  initial position; the interface then moves through a fixed mesh.
        return GeometryDef(
            "bubble_channel", (0.0, 1.0, 0.0, 2.0), char_length=0.5,
            inlet_kind="none", u_mean=0.0,
            description="rising-bubble benchmark [Hysing09]")

    raise KeyError(f"no geometry definition registered for {geom}")


# =============================================================================
#  SECTION 2 -- MESH CONTAINER
# =============================================================================

class Mesh:
    """A finite element mesh, plus everything derived from it.

    Attributes
    ----------
    coords : (Nn, 2)          node coordinates
    connect : (Ne, n_nodes)   element connectivity, counter-clockwise
    etype : ElementType       the element family this mesh carries
    geom : GeometryDef        the domain it discretises
    sets : dict               boundary node masks
    h_target : float          the target element size it was built for
    """

    def __init__(self, coords, connect, etype, geom, h_target):
        self.coords = np.ascontiguousarray(coords, dtype=float)
        self.connect = np.ascontiguousarray(connect, dtype=np.int64)
        self.etype = etype
        self.geom = geom
        self.h_target = h_target
        self.sets = geom.classify_boundary(self.coords)
        self._quality = None

    # -- basic counts --------------------------------------------------------

    @property
    def n_nodes(self):
        return self.coords.shape[0]

    @property
    def n_elements(self):
        return self.connect.shape[0]

    @property
    def n_velocity_dofs(self):
        """Velocity unknowns: two components per node."""
        return 2 * self.n_nodes

    def element_coords(self):
        """(Ne, n_nodes, 2) stack of element node coordinates."""
        return self.coords[self.connect]

    # -- quality -------------------------------------------------------------

    def quality(self, recompute=False):
        """Mesh-quality metrics, computed once and cached.

        Metrics  [Knupp01]
        -----------------
        min_detJ      smallest Jacobian determinant over all quadrature points.
                      MUST be positive; a non-positive value means an inverted or
                      degenerate element and the mesh is unusable.
        max_aspect    longest edge / shortest edge, per element.  1 is ideal.
                      Large values are tolerable for STREAMWISE stretching in a
                      smooth region but harm conditioning and distort the
                      stabilisation length scale.
        min_angle     smallest interior angle, in degrees.  The single most
                      informative triangle metric: interpolation error bounds
                      degrade as the minimum angle shrinks.  Delaunay
                      triangulation maximises it, which is why it is used here.
        max_angle     largest interior angle.  Angles near 180 degrees are worse
                      than small angles for the gradient error.
        """
        if self._quality is not None and not recompute:
            return self._quality

        xy = self.element_coords()
        nv = self.etype.n_vertices
        v = xy[:, :nv, :]

        #  --- edge lengths and aspect ratio ---------------------------------
        edges = np.empty((self.n_elements, nv))
        for a in range(nv):
            b = (a + 1) % nv
            edges[:, a] = np.linalg.norm(v[:, b] - v[:, a], axis=1)
        aspect = edges.max(axis=1) / np.maximum(edges.min(axis=1), 1e-300)

        #  --- interior angles -----------------------------------------------
        #  At vertex a, between the edges going to the previous and next vertex.
        angles = np.empty((self.n_elements, nv))
        for a in range(nv):
            prev_v = v[:, (a - 1) % nv] - v[:, a]
            next_v = v[:, (a + 1) % nv] - v[:, a]
            cosang = np.einsum("ij,ij->i", prev_v, next_v) / np.maximum(
                np.linalg.norm(prev_v, axis=1) * np.linalg.norm(next_v, axis=1),
                1e-300)
            angles[:, a] = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))

        #  --- Jacobian determinant at every quadrature point ----------------
        pts, _ = self.etype.default_rule("full")
        min_detJ = np.inf
        for g in range(pts.shape[0]):
            _, detJ = jacobians(xy, self.etype.shape_grad(*pts[g]))
            min_detJ = min(min_detJ, float(detJ.min()))

        self._quality = dict(
            min_detJ=min_detJ,
            max_aspect=float(aspect.max()),
            mean_aspect=float(aspect.mean()),
            min_angle=float(angles.min()),
            max_angle=float(angles.max()),
            worst_aspect_element=int(np.argmax(aspect)),
            worst_angle_element=int(np.argmin(angles.min(axis=1))),
            ok=bool(min_detJ > 0.0),
        )
        return self._quality

    def quality_report(self, aspect_warn=20.0, angle_warn=15.0):
        """Printable quality report with explicit pass/warn/fail verdicts."""
        q = self.quality()
        lines = [
            f"  mesh: {self.n_nodes} nodes, {self.n_elements} "
            f"{self.etype.cell_shape} elements ({self.etype.name}), "
            f"{self.n_velocity_dofs} velocity DOF",
            f"  target h = {self.h_target:.5g}",
            f"  min det(J)   = {q['min_detJ']:.4e}"
            f"   [{'OK' if q['ok'] else 'FAIL -- inverted/degenerate element'}]",
            f"  max aspect   = {q['max_aspect']:.2f}"
            f" (mean {q['mean_aspect']:.2f})"
            + (f"   [WARN > {aspect_warn:g}, element "
               f"{q['worst_aspect_element']}]"
               if q["max_aspect"] > aspect_warn else "   [OK]"),
            f"  angle range  = {q['min_angle']:.1f} to {q['max_angle']:.1f} deg"
            + (f"   [WARN: min angle < {angle_warn:g}, element "
               f"{q['worst_angle_element']}]"
               if q["min_angle"] < angle_warn else "   [OK]"),
        ]
        return "\n".join(lines)


# =============================================================================
#  SECTION 3 -- STRUCTURED MESH GENERATION
# =============================================================================
#  A structured mesh is a tensor product of two 1-D point distributions.  It is
#  the cheapest and highest-quality option per degree of freedom, and it can be
#  GRADED to concentrate resolution where the solution varies rapidly.  Its
#  limitation is geometric: it cannot conform to a curved boundary, which is why
#  the cylinder is restricted to triangles.
# -----------------------------------------------------------------------------

def graded_1d(a, b, n, dense="both", first_frac=0.35, first=None,
              max_stretch=1.20):
    """n+1 points on [a, b], geometrically graded with a BOUNDED stretch ratio.

    Parameters
    ----------
    dense : {"left", "right", "both", "none"}
        Where the small intervals go.  "both" is symmetric about the centre --
        the right choice across a channel, where a boundary layer forms on each
        wall.  "none" gives a uniform distribution.
    first_frac : float
        Thickness of the first (near-wall) interval as a FRACTION of the uniform
        spacing (b-a)/n.  This is the key design decision; see below.
    first : float, optional
        Absolute thickness of the first interval.  Overrides ``first_frac`` when
        given -- used when a specific y+ must be hit.
    max_stretch : float
        Hard cap on the cell-to-cell growth ratio.  Values of 1.1-1.2 are the
        usual recommendation: an abrupt size change means neighbouring elements
        interpolate at very different accuracies, which degrades the solution
        locally and hurts conditioning.  [Knupp01]

    WHY GRADE AT ALL
    ----------------
    Resolving a boundary layer with uniform spacing costs O(Re) intervals across
    the channel; grading costs O(log Re).  Grading is not cosmetic.

    WHY THE FIRST INTERVAL IS SET AS A FRACTION OF h = (b-a)/n
    ----------------------------------------------------------
    This routine previously used a cosine law, s = (1 - cos(pi t))/2, which is a
    fixed shape in normalised coordinates.  Its first interval behaves as

        dy1  ~  (b - a) * pi^2 / (2 n^2)      i.e. O(1/n^2)

    while the streamwise spacing is O(1/n).  The aspect ratio of the near-wall
    cells therefore GROWS LINEARLY with n, and refinement makes them flatter
    rather than merely smaller.  Measured on the block channel: the minimum angle
    fell to 1.8 degrees, and the max/min interval ratio doubled at every
    refinement level (6.3, 12.7, 25.5, 50.9 for n = 10, 20, 40, 80).

    Two consequences, both serious:

      * Conditioning and stabilisation.  A sliver has a badly scaled Jacobian,
        and the SUPG length scale becomes ambiguous on a cell whose two
        directions differ by two orders of magnitude.
      * Mesh-independence studies become invalid.  Richardson extrapolation
        assumes a family of SELF-SIMILAR meshes refined by a constant ratio.  If
        cell SHAPE changes with refinement, the levels differ by more than h and
        the observed order is not an order of accuracy.

    Tying dy1 to a fraction of the uniform spacing makes the family self-similar:
    every interval scales as O(1/n), so shape is preserved under refinement and
    only the size changes.  The growth ratio needed to span [a, b] is then solved
    for by bisection and clamped to ``max_stretch``.
    """
    if n < 1:
        return np.array([a, b], dtype=float)
    if dense == "none":
        return np.linspace(a, b, n + 1)

    L = float(b - a)
    #  Target thickness of the first (near-wall) interval.  Specifying it as a
    #  fraction of the UNIFORM spacing L/n -- rather than as a fixed shape in
    #  normalised coordinates -- is the whole point of this routine; see the
    #  "self-similarity" note in the docstring.
    dy1 = float(first) if first is not None else first_frac * (L / n)

    #  ---- how many intervals in each graded half, and the central one -------
    #  For dense="both" the distribution is symmetric: m intervals grow away
    #  from each wall, plus (for odd n) one central interval that continues the
    #  progression.  For a one-sided law the whole span is a single progression.
    two_sided = (dense == "both")
    m = n // 2 if two_sided else n
    has_mid = two_sided and (n % 2 == 1)

    def total_span(r):
        """Span covered by the progression for a given growth ratio r."""
        if abs(r - 1.0) < 1e-14:
            s_half = dy1 * m
            mid = dy1 if has_mid else 0.0
        else:
            s_half = dy1 * (r ** m - 1.0) / (r - 1.0)
            mid = dy1 * r ** m if has_mid else 0.0
        return (2.0 * s_half + mid) if two_sided else s_half

    #  ---- solve for the growth ratio --------------------------------------
    #  total_span is monotonically increasing in r, so bisection is safe and
    #  needs no derivative.  Three cases:
    if m < 1:
        return np.linspace(a, b, n + 1)
    if total_span(1.0) >= L:
        #  The requested first interval is already too large to grade at all:
        #  fall back to a uniform distribution rather than producing a
        #  distribution that does not fit the span.
        r = 1.0
    elif total_span(max_stretch) < L:
        #  Even the smoothness cap cannot reach the far end.  Honour the cap and
        #  COARSEN the first interval instead: a bounded cell-to-cell growth
        #  ratio matters more for accuracy and conditioning than hitting an
        #  arbitrary near-wall target.  [Knupp01]
        r = max_stretch
        dy1 *= L / total_span(r)
    else:
        lo, hi = 1.0, max_stretch
        for _ in range(200):                     # ~1e-60 bracket; cheap and exact
            r = 0.5 * (lo + hi)
            if total_span(r) < L:
                lo = r
            else:
                hi = r
        r = 0.5 * (lo + hi)

    #  ---- build the interval widths ---------------------------------------
    if abs(r - 1.0) < 1e-14:
        w = np.full(n, L / n)
    else:
        w_half = dy1 * r ** np.arange(m)
        if two_sided:
            parts = [w_half]
            if has_mid:
                parts.append(np.array([dy1 * r ** m]))
            parts.append(w_half[::-1])
            w = np.concatenate(parts)
        else:
            w = w_half if dense == "left" else w_half[::-1]
        #  Renormalise to close the span exactly.  The bisection leaves an error
        #  of order 1e-15 relative; scaling removes it so the last point lands
        #  on `b` to machine precision (boundary classification uses an exact
        #  coordinate comparison, so this matters).
        w *= L / w.sum()

    s = np.concatenate(([0.0], np.cumsum(w)))
    pts = a + s
    pts[-1] = b                                  # exact endpoint
    return pts


def structured_mesh(geom, h_target, cell="quad", grade=True):
    """Structured tensor-product mesh, with holes carved out.

    Cells whose centroid lies inside a hole are discarded, and nodes left unused
    are removed and the connectivity remapped.  This "carve" approach keeps the
    mesh body-fitted for axis-aligned rectangular holes (there are no hanging
    nodes because the hole boundaries are forced to be grid lines), but it CANNOT
    fit a circle -- hence the check below.
    """
    for h in geom.holes:
        if isinstance(h, Circle):
            raise ValueError(
                f"geometry '{geom.name}' has a circular hole, which a structured "
                f"tensor-product mesh cannot conform to. Use an unstructured "
                f"triangular mesh. (This is the same restriction the validity "
                f"oracle enforces in femlib.config.)")

    nx = max(2, int(round(geom.width / h_target)))
    ny = max(2, int(round(geom.height / h_target)))

    if grade:
        #  Cluster across the channel height, where the boundary layers are.
        #  first_frac = 0.35 makes the near-wall cell about 3x wider than tall
        #  (dx ~ h_target, dy1 ~ 0.35 h_target), which is a deliberate trade: a
        #  bounded, refinement-INDEPENDENT aspect ratio in exchange for less
        #  aggressive near-wall clustering.  Pass `first=` explicitly when a
        #  specific y+ is required.
        xs = np.linspace(geom.x0, geom.x1, nx + 1)
        ys = graded_1d(geom.y0, geom.y1, ny, dense="both", first_frac=0.35)
    else:
        xs = np.linspace(geom.x0, geom.x1, nx + 1)
        ys = np.linspace(geom.y0, geom.y1, ny + 1)

    #  ---- make the hole faces exact grid lines ----------------------------
    #  The mesh must be body-fitted: a hole face has to coincide with a grid
    #  line, or the carved boundary is ragged and no node sits on the obstacle.
    #
    #  The obvious implementation -- INSERT the face coordinates into the grid --
    #  is wrong.  If a face at x = 3.0 falls between existing nodes at 2.997 and
    #  3.057, inserting it leaves a column only 0.003 wide next to one 0.057
    #  wide: an aspect ratio of 42 and, after the diagonal split, a 1.4-degree
    #  triangle.  That is what the quality report was showing.
    #
    #  Instead, SNAP the nearest existing grid line onto the face.  The grid
    #  keeps its spacing, the face is represented exactly, and no sliver is
    #  created.  The largest displacement any node suffers is half a cell.
    def _snap_to(vals, targets, lo, hi):
        vals = np.asarray(vals, dtype=float).copy()
        for t in targets:
            if not (lo - 1e-12 <= t <= hi + 1e-12):
                continue                      # face lies outside this direction
            j = int(np.argmin(np.abs(vals - t)))
            #  Never snap an endpoint away from the domain boundary: that would
            #  shrink the domain itself.
            if j == 0 or j == vals.size - 1:
                if abs(vals[j] - t) > 1e-12:
                    vals = np.unique(np.concatenate([vals, [t]]))
                    continue
            vals[j] = t
        return np.unique(vals)

    for h in geom.holes:
        if isinstance(h, Rectangle):
            xs = _snap_to(xs, (h.x0, h.x1), geom.x0, geom.x1)
            ys = _snap_to(ys, (h.y0, h.y1), geom.y0, geom.y1)
    xs = xs[(xs >= geom.x0 - 1e-12) & (xs <= geom.x1 + 1e-12)]
    ys = ys[(ys >= geom.y0 - 1e-12) & (ys <= geom.y1 + 1e-12)]

    XX, YY = np.meshgrid(xs, ys)
    all_coords = np.column_stack([XX.ravel(), YY.ravel()])
    nxp = xs.size
    nid = lambda i, j: j * nxp + i

    #  Build cells, skipping those whose centroid is inside a hole.
    cells = []
    for j in range(ys.size - 1):
        for i in range(nxp - 1):
            xc = 0.5 * (xs[i] + xs[i + 1])
            yc = 0.5 * (ys[j] + ys[j + 1])
            if any(h.contains(np.array([xc]), np.array([yc]))[0]
                   for h in geom.holes):
                continue
            #  Counter-clockwise ordering -> positive Jacobian determinant.
            cells.append([nid(i, j), nid(i + 1, j),
                          nid(i + 1, j + 1), nid(i, j + 1)])
    quads = np.asarray(cells, dtype=np.int64)

    if cell == "tri":
        #  Split each quad along its shorter diagonal.  Choosing the shorter
        #  diagonal maximises the minimum angle of the two resulting triangles,
        #  which is the same criterion Delaunay optimises globally.
        p = all_coords
        d02 = np.linalg.norm(p[quads[:, 0]] - p[quads[:, 2]], axis=1)
        d13 = np.linalg.norm(p[quads[:, 1]] - p[quads[:, 3]], axis=1)
        use02 = d02 <= d13
        tris = np.empty((2 * quads.shape[0], 3), dtype=np.int64)
        q = quads
        tris[0::2] = np.where(use02[:, None],
                              q[:, [0, 1, 2]], q[:, [0, 1, 3]])
        tris[1::2] = np.where(use02[:, None],
                              q[:, [0, 2, 3]], q[:, [1, 2, 3]])
        conn = tris
        etype = ELEMENTS["P1"]
    else:
        conn = quads
        etype = ELEMENTS["Q1"]

    #  Drop unused nodes (those interior to a carved hole) and remap.
    used = np.unique(conn)
    remap = -np.ones(all_coords.shape[0], dtype=np.int64)
    remap[used] = np.arange(used.size)
    coords = all_coords[used]
    conn = remap[conn]

    return Mesh(coords, conn, etype, geom, h_target)


# =============================================================================
#  SECTION 4 -- UNSTRUCTURED TRIANGULAR MESH GENERATION
# =============================================================================
#  Strategy:
#    1. place boundary points at the target spacing, exactly ON the boundary
#       (including curved ones, so the geometry is captured);
#    2. fill the interior with points from a perturbed lattice, rejecting any
#       that fall too close to a boundary point or inside a hole;
#    3. relax the interior points a few times towards their centroids (Lloyd
#       smoothing) to improve angle quality  [Persson04];
#    4. triangulate with Delaunay, which maximises the minimum angle
#       [Delaunay34];
#    5. delete triangles whose centroid lies inside a hole or outside the
#       domain -- Delaunay triangulates the CONVEX HULL, so it happily spans
#       holes and concavities and those cells must be removed.
#
#  Step 5 is the step most easily forgotten, and omitting it silently fills the
#  cylinder with fluid.
# -----------------------------------------------------------------------------

def _boundary_points(geom, h):
    """Points distributed along every boundary at roughly spacing h."""
    pts = []

    #  Outer box: four sides.  endpoint=False on each avoids duplicating corners.
    n_x = max(2, int(round(geom.width / h)))
    n_y = max(2, int(round(geom.height / h)))
    xs = np.linspace(geom.x0, geom.x1, n_x + 1)
    ys = np.linspace(geom.y0, geom.y1, n_y + 1)
    pts.append(np.column_stack([xs, np.full_like(xs, geom.y0)]))
    pts.append(np.column_stack([xs, np.full_like(xs, geom.y1)]))
    pts.append(np.column_stack([np.full_like(ys[1:-1], geom.x0), ys[1:-1]]))
    pts.append(np.column_stack([np.full_like(ys[1:-1], geom.x1), ys[1:-1]]))

    #  Holes.  A circle is resolved with a spacing FINER than the interior
    #  target, because the boundary layer and the geometric error both live here.
    for hole in geom.holes:
        if isinstance(hole, Circle):
            #  Surface spacing must MATCH the boundary-layer size the size
            #  function asks for, or the refinement cannot be realised: the
            #  interior would be fine while the surface itself stayed a coarse
            #  polygon, and the geometric error would not improve.
            #
            #  bl_factor here mirrors the default in _size_function.  Resolving
            #  the circle with this spacing is also what reduces the O(h^2)
            #  polygonal geometric error, which the P1-vs-P2 comparison measured
            #  as roughly 60% of the total drag error.
            h_wall = 0.25 * h
            n = max(24, int(round(2.0 * np.pi * hole.r / h_wall)))
            th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
            pts.append(np.column_stack([hole.cx + hole.r * np.cos(th),
                                        hole.cy + hole.r * np.sin(th)]))
        else:
            #  Rectangular hole: place points along each of the four faces.
            #  endpoint=True on every face, then de-duplicate globally below, so
            #  that the four CORNERS are guaranteed to be present exactly.  An
            #  earlier version used endpoint=False per face, which left the
            #  corners to be supplied by the neighbouring face's first point and
            #  produced coordinates such as x = 3.00012 instead of exactly 3.0;
            #  Lloyd relaxation then pushed those points inside the block. The
            #  area self-test caught the resulting 0.02% deficit.
            for (xa, ya, xb, yb) in ((hole.x0, hole.y0, hole.x1, hole.y0),
                                     (hole.x1, hole.y0, hole.x1, hole.y1),
                                     (hole.x1, hole.y1, hole.x0, hole.y1),
                                     (hole.x0, hole.y1, hole.x0, hole.y0)):
                seg = np.hypot(xb - xa, yb - ya)
                n = max(2, int(round(seg / (0.7 * h))))
                t = np.linspace(0.0, 1.0, n + 1)          # include both ends
                pts.append(np.column_stack([xa + t * (xb - xa),
                                            ya + t * (yb - ya)]))

    allpts = np.vstack(pts)
    #  De-duplicate: faces and box sides share corner points.  Rounding to a
    #  tolerance well below the element size makes coincident points identical so
    #  np.unique can collapse them, without merging genuinely distinct points.
    key = np.round(allpts / (1e-9 + 1e-6 * h)).astype(np.int64)
    _, keep_idx = np.unique(key, axis=0, return_index=True)
    return allpts[np.sort(keep_idx)]


def _size_function(geom, x, y, h_far, h_near, bl_factor=0.25, bl_cells=6.0,
                   bl_thickness=None):
    """Target element size at a point: fine near bodies, coarse away.

    A geometric size function is the cheapest form of adaptivity and captures
    most of the benefit: resolution is spent where gradients are steep rather
    than uniformly.  [Persson04]

    TWO REFINEMENT ZONES.

      * BOUNDARY LAYER, within ``bl_cells`` of the finest element size of an
        immersed body: size ``bl_factor * h_near``.  This is where the viscous
        stress that produces drag actually lives.
      * NEAR-WALL blend, out to a growth length: linear ramp from ``h_near`` to
        ``h_far``.

    WHY THE LAYER THICKNESS IS RELATIVE, NOT ABSOLUTE -- and why it matters for
    verification, not just for cost.

    The obvious choice is to set the layer thickness from the PHYSICS: one body
    radius, say, or the estimated boundary-layer thickness D/sqrt(Re).  That is
    what this routine did first, with a fixed 0.05 for the cylinder.  It resolves
    the layer perfectly well, and it silently destroys the mesh-independence
    study.

    The reason: the zone is a fixed WIDTH while its elements scale with h, so the
    number of cells across it grows as 1/h.  Measured on the cylinder for
    h = 0.020 down to 0.005, cells across the layer went 25, 36, 50, 71, 100 --
    so the layer consumed an ever-larger share of the total element budget.  The
    mesh family was therefore NOT self-similar: ``Ne * h^2``, which must be
    constant for a family refined purely in size, drifted from 2.65 to 2.06 (22%),
    and the minimum angle degraded from 22.6 to 17.8 degrees.

    Richardson extrapolation attributes the change in a quantity between levels
    to the element size h alone.  If cell SHAPE and the DISTRIBUTION of elements
    also change, the fitted exponent is not an order of accuracy.  That is
    exactly what was observed: an order of 0.29 for the drag coefficient against
    a theoretical ~2.

    Tying the layer thickness to ``bl_cells`` element widths makes the zone
    shrink WITH the mesh, so every level is a scaled copy of the last.  The
    physical layer is still resolved -- at the resolutions of interest
    ``bl_cells`` cells of size ``bl_factor*h_near`` spans it -- but now the
    family is self-similar and the observed order is meaningful.

    Pass ``bl_thickness`` explicitly to override with an absolute width; the
    docstring above is the reason not to do that during a convergence study.

    The channel walls get the ordinary blend but not the boundary-layer zone:
    the flow there is nearly parallel and the wall stress is not the quantity
    being reported, so spending elements on it would buy little.
    """
    #  ---- distance to immersed bodies (holes) --------------------------
    d_body = np.full_like(x, np.inf)
    has_body = False
    for hole in geom.holes:
        d_body = np.minimum(d_body, np.abs(hole.distance(x, y)))
        has_body = True

    #  ---- distance to the channel walls --------------------------------
    d_wall = np.minimum(y - geom.y0, geom.y1 - y)

    #  ---- ordinary blend, applied to the nearer of the two -------------
    d = np.minimum(d_body, d_wall)
    growth = 8.0 * h_near
    t = np.clip(d / growth, 0.0, 1.0)
    h = h_near + (h_far - h_near) * t

    #  ---- boundary-layer override around immersed bodies ---------------
    if has_body:
        h_bl = bl_factor * h_near
        #  RELATIVE thickness: a fixed number of boundary-layer cells.  This is
        #  what keeps the mesh family self-similar under refinement.
        thick = bl_thickness if bl_thickness is not None else bl_cells * h_bl
        #  Ramp from h_bl at the surface to the blended size at the edge of the
        #  layer, so there is no abrupt size jump (which would make slivers).
        s = np.clip(d_body / max(thick, 1e-30), 0.0, 1.0)
        h_layer = h_bl + (h - h_bl) * s
        h = np.minimum(h, h_layer)

    return h


def unstructured_tri_mesh(geom, h_target, relax_iters=8, seed=0, uniform=False):
    """Unstructured Delaunay triangular mesh with a geometric size function.

    uniform : bool
        Disable the near-wall size function, giving a uniform target size.
        Required for a convergence study -- see the note in ``generate``.
    """
    rng = np.random.default_rng(seed)
    h_far = h_target
    h_near = h_target if uniform else 0.4 * h_target

    bpts = _boundary_points(geom, h_target)

    #  --- interior candidate points from a jittered lattice ----------------
    #  A pure lattice gives regular but badly aligned triangles; jitter breaks
    #  the alignment, and Delaunay then produces well-shaped cells.
    nx = max(3, int(round(geom.width / h_near)))
    ny = max(3, int(round(geom.height / h_near)))
    gx = np.linspace(geom.x0, geom.x1, nx)
    gy = np.linspace(geom.y0, geom.y1, ny)
    GX, GY = np.meshgrid(gx, gy)
    cand = np.column_stack([GX.ravel(), GY.ravel()])
    cand += rng.uniform(-0.25, 0.25, cand.shape) * h_near

    #  Rejection sampling against the local size function: keep a candidate with
    #  probability (h_near/h_local)^2, so density scales as 1/h^2 -- the correct
    #  2-D scaling for a target element size h.
    hx = _size_function(geom, cand[:, 0], cand[:, 1], h_far, h_near)
    keep = rng.random(cand.shape[0]) < (h_near / hx) ** 2
    cand = cand[keep]

    #  Drop candidates outside the domain, inside a hole, or crowding a boundary
    #  point (which would create slivers).
    #  Require candidates to sit at least ~0.35h clear of every boundary AND of
    #  every hole, so no interior point lands in the obstacle and none crowds the
    #  boundary point layer.
    inside = geom.inside(cand[:, 0], cand[:, 1], margin=0.35 * h_near)
    cand = cand[inside]
    if cand.size:
        from scipy.spatial import cKDTree
        tree = cKDTree(bpts)
        dmin, _ = tree.query(cand)
        hx = _size_function(geom, cand[:, 0], cand[:, 1], h_far, h_near)
        cand = cand[dmin > 0.55 * hx]

    pts = np.vstack([bpts, cand]) if cand.size else bpts
    n_boundary = bpts.shape[0]

    #  --- Lloyd relaxation of the INTERIOR points only ---------------------
    #  Boundary points are pinned: moving them would deform the geometry.
    for _ in range(relax_iters):
        tri = Delaunay(pts)
        centroids = pts[tri.simplices].mean(axis=1)
        acc = np.zeros_like(pts)
        cnt = np.zeros(pts.shape[0])
        for k in range(3):
            np.add.at(acc, tri.simplices[:, k], centroids)
            np.add.at(cnt, tri.simplices[:, k], 1.0)
        moved = pts.copy()
        interior = np.arange(n_boundary, pts.shape[0])
        good = cnt[interior] > 0
        idx = interior[good]
        moved[idx] = acc[idx] / cnt[idx, None]
        #  Reject any move that leaves the domain or enters a hole.  With the
        #  margin convention this is a single positive-margin test: the relaxed
        #  point must stay clear of the box edges and of every obstacle.
        cand_x, cand_y = moved[idx, 0], moved[idx, 1]
        still_in = geom.inside(cand_x, cand_y, margin=0.3 * h_near)
        pts[idx[still_in]] = moved[idx[still_in]]

    #  --- final triangulation and culling ----------------------------------
    tri = Delaunay(pts)
    simplices = tri.simplices
    centroids = pts[simplices].mean(axis=1)

    #  Delaunay triangulates the convex hull, so remove cells that are outside
    #  the domain or inside a hole.  Without this the cylinder would be filled.
    #
    #  The centroid test ALONE is not sufficient for a hole with corners.  A
    #  triangle can span a convex hole's corner with all three vertices outside
    #  the hole and its centroid outside too, yet still overlap the hole -- so it
    #  survives a centroid test and contributes spurious area.  On the square
    #  block that showed up as a 0.005% area excess, which the area self-test
    #  caught.  Sampling the edge midpoints as well detects those corner-spanning
    #  cells: any triangle overlapping a convex hole must have either its
    #  centroid or one of its edge midpoints inside.
    #  Cull with margin=0: a cell is kept when its centroid is in the closed
    #  fluid domain.  No margin here -- cells legitimately touch the boundary.
    keep = geom.inside(centroids[:, 0], centroids[:, 1], margin=0.0)
    v3 = pts[simplices]
    mids = (0.5 * (v3[:, 0] + v3[:, 1]),
            0.5 * (v3[:, 1] + v3[:, 2]),
            0.5 * (v3[:, 2] + v3[:, 0]))
    for hole in geom.holes:
        keep &= ~hole.contains(centroids[:, 0], centroids[:, 1])

        #  The edge-midpoint test applies ONLY to rectangular holes, and only
        #  with a POSITIVE tolerance.  Both restrictions matter:
        #
        #  * Positive tol SHRINKS the test box (contains uses x > x0 + tol), so a
        #    midpoint lying exactly ON a hole face -- the normal situation for a
        #    well-conforming cell -- is not mistaken for an overlap.  A negative
        #    tolerance expands the box and deletes the entire layer of cells
        #    against the block, which showed up as a 0.06% area DEFICIT.
        #  * Circles are excluded because the midpoint of a chord between two
        #    points on a circle lies strictly INSIDE it. Applying the test there
        #    would strip a ring of legitimate cells from around the cylinder.
        #    That slight overlap is not an error: it is the O(h^2) polygonal
        #    representation of a curved boundary, which is exactly the geometric
        #    error a straight-sided element is expected to make (and which P2
        #    elevation reduces by curving the edge).
        if isinstance(hole, Rectangle):
            margin = 1e-6 * h_near
            for m in mids:
                keep &= ~hole.contains(m[:, 0], m[:, 1], tol=margin)
    simplices = simplices[keep]

    #  Drop degenerate slivers (near-zero area), which Delaunay can emit on the
    #  boundary of a non-convex domain.
    v = pts[simplices]
    area2 = ((v[:, 1, 0] - v[:, 0, 0]) * (v[:, 2, 1] - v[:, 0, 1]) -
             (v[:, 2, 0] - v[:, 0, 0]) * (v[:, 1, 1] - v[:, 0, 1]))
    simplices = simplices[np.abs(area2) > 1e-14 * h_near ** 2]

    #  Enforce counter-clockwise ordering (positive signed area) so that
    #  det(J) > 0.  scipy does not guarantee an orientation.
    v = pts[simplices]
    area2 = ((v[:, 1, 0] - v[:, 0, 0]) * (v[:, 2, 1] - v[:, 0, 1]) -
             (v[:, 2, 0] - v[:, 0, 0]) * (v[:, 1, 1] - v[:, 0, 1]))
    flip = area2 < 0.0
    simplices[flip] = simplices[flip][:, [0, 2, 1]]

    #  Remove now-unused points and remap.
    used = np.unique(simplices)
    remap = -np.ones(pts.shape[0], dtype=np.int64)
    remap[used] = np.arange(used.size)
    coords = pts[used]
    conn = remap[simplices]

    return Mesh(coords, conn, ELEMENTS["P1"], geom, h_target)


# =============================================================================
#  SECTION 5 -- ORDER ELEVATION (P1 -> P2, Q1 -> Q2)
# =============================================================================
#  Higher-order elements are built by ELEVATING a first-order mesh: add mid-side
#  nodes (and a centre node for Q2) to the existing vertices.  Two advantages
#  over generating a P2 mesh directly: the vertex mesh is already quality-checked
#  and orientation-corrected, and the elevation is where curved boundaries are
#  introduced.
#
#  The curving step is the whole reason Q2/P2 matter on the cylinder: a mid-side
#  node on a curved boundary is PROJECTED onto the true geometry rather than left
#  on the chord.  That is what turns an O(h^2) polygonal boundary into an O(h^3)
#  curved one.
# -----------------------------------------------------------------------------

#  Medial subdivision of a 6-node P2 triangle into four P1 triangles, as indices
#  into the element's node list [v0, v1, v2, m01, m12, m20].  Identical to
#  ``physics.levelset._P2_SUBTRIS`` and deliberately so: the interface
#  reconstruction and this sub-mesh must partition the parent the SAME way, or a
#  field transported on one would be measured on the other.
P2_MEDIAL_SUBTRIS = ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5))


def iso_p2_submesh(mesh):
    """A P1 mesh on the SAME nodes, with each P2 triangle split into four.

    Returns a ``Mesh`` with ``etype = P1``, ``4 * Ne`` elements and the parent's
    coordinate array UNCHANGED -- so node numbering, and therefore any nodal
    field or Dirichlet set, transfers with no interpolation whatsoever.

    WHY THIS EXISTS: THE P2 LUMPED MASS IS NOT POSITIVE
    ---------------------------------------------------
    Algebraic flux correction divides by the lumped mass, and on a P2 triangle
    ``INT N_vertex = 0`` EXACTLY -- the vertex basis function's positive and
    negative lobes cancel.  MEASURED on the unit square at h = 0.05 (1681 nodes):

        P2 parent   441 of 1681 lumped entries <= 1e-14,  114 NEGATIVE,
                    min = -2.6e-18
        iso-P2      0 of 1681,  min = +1.0e-04

    A positive lumped mass is a genuine precondition of flux correction, not a
    convenience, so FEM-FCT was restricted to P1 and the multiphase path could not
    use the P2 velocity space that inf-sup stability wants.  The medial
    subdivision resolves the conflict rather than trading one requirement for the
    other: velocity stays P2 on the parent, the transported field lives on the
    P1 sub-mesh, and both use the same nodes.

    This is the standard P1-iso-P2 space, and the third appearance of the
    ``INT N_vertex = 0`` identity in this project (after level-set
    reinitialisation and the original FEM-FCT restriction).

    TWO PROPERTIES THAT MAKE THE SUBDIVISION SAFE, both verified in
    ``physics.vof.verify_iso_p2``:

      *  it TILES the parent exactly, so the total mass is unchanged -- measured
         identical to ten digits on the unit square;
      *  the four sub-triangles of a straight-sided P2 triangle are each SIMILAR
         to the parent (the medial triangle construction), so no angle is created
         that the parent did not already have and mesh quality cannot degrade.

    ONE LIMITATION, stated because it is invisible: for a CURVED P2 element --
    mid-side nodes projected onto an arc, as ``elevate_to_p2`` does on the
    cylinder -- the sub-triangles are straight-edged, so the sub-mesh approximates
    the curved geometry to O(h^2) instead of reproducing it.  That is the same
    order as the interface reconstruction it exists to serve, but it means this
    sub-mesh must NOT be used to compute a domain area or a boundary force on a
    curved geometry.  The multiphase domains have straight boundaries.

    The result is cached on the parent, because building it per time step would
    rebuild the boundary sets and the assembly maps on every call.
    """
    cached = getattr(mesh, "_iso_p2", None)
    if cached is not None:
        return cached

    if mesh.etype.name != "P2":
        raise ValueError(
            f"iso_p2_submesh needs a P2 parent; got {mesh.etype.name}. For P1 "
            f"the lumped mass is already positive and no subdivision is "
            f"required -- pass the mesh straight to the limiter.")

    sub = np.concatenate([mesh.connect[:, list(t)] for t in P2_MEDIAL_SUBTRIS],
                         axis=0)
    out = Mesh(mesh.coords, sub, ELEMENTS["P1"], mesh.geom,
               0.5 * mesh.h_target)
    out.parent = mesh
    mesh._iso_p2 = out
    return out


def elevate_to_p2(mesh, curve_boundary=True):
    """Convert a P1 triangular mesh to P2 by adding mid-side nodes."""
    if mesh.etype.name != "P1":
        raise ValueError(f"elevate_to_p2 expects a P1 mesh, got "
                         f"{mesh.etype.name}")

    coords = list(mesh.coords)
    #  Map an undirected edge (sorted node pair) to its new mid-side node index.
    edge_node = {}
    conn = np.empty((mesh.n_elements, 6), dtype=np.int64)
    conn[:, :3] = mesh.connect

    #  P2 local numbering: node 4 on edge 1-2, node 5 on edge 2-3, node 6 on 3-1.
    edge_pairs = ((0, 1), (1, 2), (2, 0))
    for e in range(mesh.n_elements):
        for k, (a, b) in enumerate(edge_pairs):
            na, nb = int(mesh.connect[e, a]), int(mesh.connect[e, b])
            key = (min(na, nb), max(na, nb))
            if key not in edge_node:
                mid = 0.5 * (mesh.coords[na] + mesh.coords[nb])
                #  Curve the element: if BOTH endpoints lie on a curved hole
                #  boundary, the midpoint belongs on the arc, not the chord.
                if curve_boundary:
                    for hole in mesh.geom.holes:
                        if isinstance(hole, Circle):
                            on_a = hole.on_boundary(*mesh.coords[na], tol=1e-7)
                            on_b = hole.on_boundary(*mesh.coords[nb], tol=1e-7)
                            if on_a and on_b:
                                mx, my = hole.project(np.array([mid[0]]),
                                                      np.array([mid[1]]))
                                mid = np.array([mx[0], my[0]])
                                break
                edge_node[key] = len(coords)
                coords.append(mid)
            conn[e, 3 + k] = edge_node[key]

    return Mesh(np.array(coords), conn, ELEMENTS["P2"], mesh.geom,
                mesh.h_target)


def add_bubble_nodes(mesh):
    """Turn a P1 triangular mesh into a MINI (P1b) mesh by adding centroid nodes.

    The MINI element enriches the LINEAR velocity space with one interior
    "bubble" per element,

        b = 27 L1 L2 L3 ,

    which is 1 at the centroid and vanishes on all three edges.  That enrichment
    is the minimum needed to make the P1/P1 pair inf-sup stable, which is why the
    element is called MINI.  [Elman14] [GreshoSani00]

    Two properties follow from the bubble vanishing on the element boundary, and
    both matter downstream:

      * The centroid node belongs to EXACTLY ONE element.  It is never shared, so
        no de-duplication is needed and the new nodes can simply be appended.
      * The bubble degree of freedom couples to nothing outside its own element,
        so it can be eliminated at element level before assembly -- STATIC
        CONDENSATION, implemented in ``assembly.condense_bubble``.  The global
        system is then the same size as plain P1 while retaining P1b stability.

    The centroid nodes are appended AFTER all vertices, which keeps the first
    ``n_vertices`` entries of the coordinate array as the pressure nodes -- the
    ordering the pressure numbering in ``AssemblyMaps`` relies on.
    """
    if mesh.etype.name != "P1":
        raise ValueError(f"add_bubble_nodes expects a P1 mesh, got "
                         f"{mesh.etype.name}")

    ne = mesh.n_elements
    centroids = mesh.coords[mesh.connect].mean(axis=1)      # (Ne, 2)
    coords = np.vstack([mesh.coords, centroids])
    #  Local node 4 of each element is its own centroid; no sharing, so the index
    #  is simply the element number offset past the existing nodes.
    bubble_ids = mesh.n_nodes + np.arange(ne, dtype=np.int64)
    connect = np.column_stack([mesh.connect, bubble_ids])

    return Mesh(coords, connect, ELEMENTS["P1B"], mesh.geom, mesh.h_target)


def elevate_to_q2(mesh):
    """Convert a Q1 quadrilateral mesh to Q2 (mid-sides plus a centre node)."""
    if mesh.etype.name != "Q1":
        raise ValueError(f"elevate_to_q2 expects a Q1 mesh, got "
                         f"{mesh.etype.name}")

    coords = list(mesh.coords)
    edge_node = {}
    conn = np.empty((mesh.n_elements, 9), dtype=np.int64)
    conn[:, :4] = mesh.connect

    #  Q2 local numbering: 1-4 corners, 5-8 mid-sides, 9 centre.
    edge_pairs = ((0, 1), (1, 2), (2, 3), (3, 0))
    for e in range(mesh.n_elements):
        for k, (a, b) in enumerate(edge_pairs):
            na, nb = int(mesh.connect[e, a]), int(mesh.connect[e, b])
            key = (min(na, nb), max(na, nb))
            if key not in edge_node:
                edge_node[key] = len(coords)
                coords.append(0.5 * (mesh.coords[na] + mesh.coords[nb]))
            conn[e, 4 + k] = edge_node[key]
        #  The centre node is interior to one element, so it is never shared.
        conn[e, 8] = len(coords)
        coords.append(mesh.coords[mesh.connect[e, :4]].mean(axis=0))

    return Mesh(np.array(coords), conn, ELEMENTS["Q2"], mesh.geom,
                mesh.h_target)


# =============================================================================
#  SECTION 6 -- THE PUBLIC GENERATOR
# =============================================================================

def generate(geom_enum, mesh_type, element_name="P1", h_target=0.05,
             refine=1.0, grade=True, verbose=False):
    """Build a mesh for a geometry / mesh-type / element combination.

    Parameters
    ----------
    refine : float
        Uniform refinement factor.  The target size becomes h_target/refine, so
        refine = 2 halves the element size and (in 2-D) roughly quadruples the
        element count.  THIS is the handle the mesh-independence study turns; see
        ``refinement_sequence``.
    grade : bool
        Whether to cluster elements near walls.  Default True.

        SET THIS FALSE FOR A CONVERGENCE STUDY.  Grading exists to resolve
        boundary layers, and a manufactured solution on a unit square has none;
        all it contributes there is a mesh whose SHAPE changes between levels.
        Measured over the range an MMS study uses (ny = 5 to 40) the max/min
        interval ratio runs 1.44, 2.07, 5.16, 6.09 -- not yet on its plateau -- so
        an order fit across those levels measures the shape change as well as h,
        and reports a rate below the true one.  ``_check_grading_selfsimilarity``
        tests n = 10..320, where the ratio HAS settled, which is why it passes
        while a coarse study is still contaminated.

    The element name is honoured by elevating a first-order mesh, so the vertex
    mesh is always the quality-checked one and curved boundaries are introduced
    during elevation.
    """
    geom = geometry_def(geom_enum)
    h = h_target / max(refine, 1e-12)

    if mesh_type is MeshType.STRUCTURED_QUAD:
        mesh = structured_mesh(geom, h, cell="quad", grade=grade)
    elif mesh_type is MeshType.STRUCTURED_TRI:
        mesh = structured_mesh(geom, h, cell="tri", grade=grade)
    elif mesh_type is MeshType.UNSTRUCTURED_TRI:
        mesh = unstructured_tri_mesh(geom, h, uniform=not grade)
    elif mesh_type is MeshType.UNSTRUCTURED_QUAD:
        #  Not implemented: quad meshing of a general domain (paving or
        #  quad-dominant conversion) is a substantial algorithm in its own right.
        #  Failing explicitly is better than silently substituting triangles and
        #  reporting a quad mesh.
        raise NotImplementedError(
            "unstructured QUADRILATERAL meshing is not implemented. Generating "
            "well-shaped quads on a general domain requires a paving or "
            "quad-dominant conversion algorithm. Use UNSTRUCTURED_TRI, or "
            "STRUCTURED_QUAD for rectangular geometries.")
    else:
        raise KeyError(f"unknown mesh type {mesh_type}")

    #  Elevate if a higher-order element was requested.
    if element_name in ("P2",):
        mesh = elevate_to_p2(mesh)
    elif element_name in ("Q2",):
        mesh = elevate_to_q2(mesh)
    elif element_name == "P1B":
        #  MINI: append one interior bubble node per element.  It couples to
        #  nothing outside its own element, so assembly condenses it out and the
        #  global system stays P1-sized while gaining inf-sup stability.
        mesh = add_bubble_nodes(mesh)

    if verbose:
        print(mesh.quality_report())
    return mesh


# =============================================================================
#  SECTION 7 -- MESH-INDEPENDENCE SUPPORT
# =============================================================================
#  A result that has not been shown to be mesh-independent is not a result.  This
#  section provides the two pieces that make the study routine rather than a
#  special project: a nested family of meshes with a CONSTANT refinement ratio,
#  and Richardson extrapolation on the quantity of interest.
#
#  Why a constant ratio matters: the observed order
#
#      p = ln|(f1 - f2)/(f2 - f3)| / ln(r)
#
#  is derived assuming a single ratio r between consecutive levels.  Feeding it
#  levels with drifting ratios produces a number that looks like an order of
#  accuracy and is not one.  [Roache98]
# -----------------------------------------------------------------------------

def refinement_sequence(h_base, n_levels=4, ratio=np.sqrt(2.0)):
    """Return refinement factors giving a constant-ratio nested family.

    Using r = sqrt(2) per level means the element COUNT doubles each time in 2-D
    (area scales as h^2), which is the gentlest useful refinement -- a factor of
    2 in h would quadruple the count and quickly become unaffordable.

    The base mesh sits in the MIDDLE of the sequence rather than at the coarse
    end, so the study brackets the production mesh instead of only refining away
    from it.  That is what demonstrates the production mesh is adequate.
    """
    half = (n_levels - 1) // 2
    powers = np.arange(n_levels) - half
    return [float(ratio ** k) for k in powers], float(ratio)


def richardson(values, ratio):
    """Observed order of accuracy and the extrapolated grid-independent value.

    Given three values on consecutively refined meshes with constant ratio r,

        p       = ln|(f1 - f2)/(f2 - f3)| / ln(r)
        f_exact = f3 + (f3 - f2)/(r^p - 1)

    where f1 is the coarsest of the three.  [Roache98]

    Returns
    -------
    dict with keys ``p``, ``f_exact``, ``monotonic``, ``message``.

    A NON-MONOTONIC triple makes the formula meaningless -- the differences
    change sign, the logarithm of a negative ratio is undefined, and any number
    produced would be spurious.  That case is reported rather than papered over,
    because non-monotonicity is itself informative: it usually means the meshes
    are too coarse to be in the asymptotic range.
    """
    if len(values) < 3:
        return dict(p=float("nan"), f_exact=float("nan"), monotonic=False,
                    message="need at least three refinement levels")
    f1, f2, f3 = values[-3], values[-2], values[-1]
    num, den = f1 - f2, f2 - f3
    if abs(den) < 1e-30:
        return dict(p=float("nan"), f_exact=float("nan"), monotonic=False,
                    message="the two finest values are identical; the quantity "
                            "has saturated or the solver tolerance dominates")
    if num * den <= 0.0:
        return dict(p=float("nan"), f_exact=float("nan"), monotonic=False,
                    message="values are NON-MONOTONIC across the three finest "
                            "levels, so the meshes are probably not yet in the "
                            "asymptotic range; the observed order is undefined")
    p = float(np.log(abs(num / den)) / np.log(ratio))
    f_exact = float(f3 + (f3 - f2) / (ratio ** p - 1.0))
    rel = abs((f3 - f_exact) / f_exact) if abs(f_exact) > 1e-30 else float("nan")
    return dict(p=p, f_exact=f_exact, monotonic=True,
                message=f"observed order p = {p:.2f}, extrapolated "
                        f"{f_exact:.6g}, finest mesh within {rel:.2%}")


# -----------------------------------------------------------------------------
#  THE GRID CONVERGENCE INDEX
# -----------------------------------------------------------------------------
#  ``richardson`` above returns an observed order and an extrapolated value.  What
#  it does NOT return is an UNCERTAINTY, and that is the gap this fills.
#
#  The distinction matters for how a result is reported.  Richardson says "the
#  extrapolated drag is 5.5802 and the finest mesh is within 0.3% of it".  That
#  0.3% is a DISCRETISATION ERROR ESTIMATE, and quoting it as an uncertainty is
#  optimistic in a specific way: it assumes the observed order is the true
#  asymptotic order and that the meshes are in the asymptotic range.  Both
#  assumptions fail routinely, and this project has already recorded the symptom
#  three separate times -- a fitted order read as 1.25, 1.55 or 2.00 depending on
#  which window was used, and a non-monotone triple across ny_half = 32/48/72
#  reported honestly as "a passing gate rather than a demonstrated
#  grid-converged limit".
#
#  Roache's Grid Convergence Index multiplies the estimate by a SAFETY FACTOR to
#  turn it into a reportable band:
#
#      GCI_fine = Fs |eps| / (r^p - 1) ,      eps = (f_coarse - f_fine)/f_fine
#
#  with Fs = 1.25 when three or more grids give a reliable observed order, and
#  Fs = 3.0 when the order has to be assumed rather than measured.  [Roache98]
#  ASME V&V 20-2009 adopts the same construction as a standard.
#
#  THE SAFETY FACTOR IS NOT A FUDGE, and it is worth being precise about what it
#  buys.  Roache calibrated 1.25 against several hundred published studies so that
#  the band contains the true value at roughly 95% frequency.  It is an empirical
#  coverage factor, exactly like a coverage factor on an experimental uncertainty,
#  and it is reported as such rather than presented as a bound.
# -----------------------------------------------------------------------------

#  Roache's calibrated factors.  Named rather than inlined because the choice
#  between them is the whole content of the method.
GCI_FS_THREE_GRID = 1.25
GCI_FS_TWO_GRID = 3.0


def grid_convergence_index(values, ratio, p=None, p_theoretical=None):
    """Roache's GCI: a discretisation uncertainty band, not an error estimate.

    Parameters
    ----------
    values : sequence of float
        The quantity on consecutively refined meshes, coarsest first.  Two values
        are enough if ``p`` or ``p_theoretical`` is supplied; three let the order
        be MEASURED, which is what earns the smaller safety factor.
    ratio : float
        Constant refinement ratio r = h_coarse / h_fine.
    p : float, optional
        A previously measured observed order.  Supplying it does NOT earn the
        three-grid factor on its own -- see ``fs_reason`` in the result.
    p_theoretical : float, optional
        The formal order of the scheme, used when the observed order cannot be
        measured or is not trustworthy.

    Returns
    -------
    dict with ``gci`` (fractional), ``gci_percent``, ``p_used``, ``fs``,
    ``fs_reason``, ``f_extrapolated``, ``band`` (the absolute interval) and
    ``reliable``.

    WHY THE ORDER IS SANITY-CHECKED RATHER THAN TRUSTED.  A measured order that
    comes out negative, or wildly above the formal order, means the sequence is
    not in the asymptotic range -- and the GCI formula divides by (r^p - 1), which
    for p near zero explodes and for p negative changes sign.  Producing a
    plausible-looking band from such a sequence would be worse than refusing, so
    an implausible order falls back to the theoretical one WITH the larger safety
    factor, and says so.
    """
    vals = [float(v) for v in values]
    if len(vals) < 2:
        raise ValueError("the GCI needs at least two refinement levels")
    if ratio <= 1.0:
        raise ValueError(
            f"refinement ratio must exceed 1 (got {ratio}); it is "
            f"h_coarse/h_fine, not the reciprocal")

    f_coarse, f_fine = vals[-2], vals[-1]

    #  ---- decide which order to use, and which factor that earns ---------
    measured = None
    if len(vals) >= 3:
        r = richardson(vals, ratio)
        if r["monotonic"]:
            measured = r["p"]

    plausible = (measured is not None and 0.5 <= measured <= 6.0)
    if plausible:
        p_used, fs = measured, GCI_FS_THREE_GRID
        fs_reason = (f"order MEASURED from three grids (p = {measured:.3f}), "
                     f"so Roache's calibrated three-grid factor applies")
    elif p is not None:
        p_used, fs = float(p), GCI_FS_TWO_GRID
        fs_reason = ("order supplied by the caller rather than measured on this "
                     "sequence, so the conservative factor applies")
    elif p_theoretical is not None:
        p_used, fs = float(p_theoretical), GCI_FS_TWO_GRID
        fs_reason = ("order ASSUMED from the formal order of the scheme"
                     + (f" (a measured {measured:.3f} was rejected as outside "
                        f"0.5-6)" if measured is not None else
                        " (not measurable: fewer than three grids, or a "
                        "non-monotone sequence)")
                     + ", so the conservative factor applies")
    else:
        raise ValueError(
            "cannot form a GCI: the observed order was not measurable (fewer "
            "than three grids, or a non-monotone sequence) and neither p nor "
            "p_theoretical was supplied. Refusing rather than inventing an order.")

    if abs(ratio ** p_used - 1.0) < 1e-12:
        raise ValueError(
            f"r^p - 1 vanishes for r = {ratio}, p = {p_used}; the GCI is "
            f"undefined there")

    denom = f_fine if abs(f_fine) > 1e-30 else 1.0
    eps = (f_coarse - f_fine) / denom
    gci = fs * abs(eps) / (ratio ** p_used - 1.0)
    f_ext = f_fine + (f_fine - f_coarse) / (ratio ** p_used - 1.0)

    return dict(gci=float(gci), gci_percent=float(100.0 * gci),
                p_used=float(p_used), p_measured=measured, fs=float(fs),
                fs_reason=fs_reason, f_fine=f_fine,
                f_extrapolated=float(f_ext),
                band=(float(f_fine - abs(gci * denom)),
                      float(f_fine + abs(gci * denom))),
                reliable=bool(plausible))


def gci_report(res, name="quantity", unit=""):
    """One-line reportable statement of a GCI result."""
    u = f" {unit}" if unit else ""
    lo, hi = res["band"]
    return (f"{name} = {res['f_fine']:.6g}{u}  +/- {res['gci_percent']:.2f}% "
            f"(GCI, Fs = {res['fs']:g}, p = {res['p_used']:.2f})  "
            f"band [{lo:.6g}, {hi:.6g}]"
            + ("" if res["reliable"] else "   [order assumed, not measured]"))


def verify_gci(verbose=True):
    """The GCI on a sequence with a KNOWN answer, plus its refusals.

    Constructed so the right answer is known in advance: take
    f(h) = f_exact + C h^p with p = 2 exactly, and the GCI must

      * recover p = 2 to round-off,
      * choose the three-grid safety factor 1.25,
      * extrapolate back to f_exact,
      * and produce a band that CONTAINS f_exact.

    The last is the point of the method and the easiest to get wrong: a band that
    does not contain the value it is estimating is worthless, and an order or
    factor error shows up there first.

    Then three refusals, because a GCI that cannot refuse would put a confident
    band on any sequence at all:
      * a non-monotone triple with no fallback order -- must RAISE rather than
        invent an order;
      * a ratio <= 1, which is the reciprocal mistake;
      * an implausible measured order -- must fall back to the theoretical one AND
        report the conservative factor, not silently use the bad order.
    """
    f_exact, C, p_true, r = 5.5802, 0.37, 2.0, 2.0
    hs = [0.4 / r ** i for i in range(3)]
    vals = [f_exact + C * h ** p_true for h in hs]

    res = grid_convergence_index(vals, r)
    ok_p = abs(res["p_used"] - p_true) < 1e-9
    ok_fs = res["fs"] == GCI_FS_THREE_GRID
    ok_ext = abs(res["f_extrapolated"] - f_exact) / abs(f_exact) < 1e-9
    lo, hi = res["band"]
    ok_band = lo <= f_exact <= hi

    if verbose:
        print("  grid convergence index, on f = f_exact + C h^2:")
        print(f"    order recovered   : {res['p_used']:.9f} vs 2 exactly"
              f"   [{'OK' if ok_p else 'FAIL'}]")
        print(f"    safety factor     : {res['fs']:g}"
              f"   [{'OK' if ok_fs else 'FAIL'}]")
        print(f"    extrapolated back : {res['f_extrapolated']:.9f} vs "
              f"{f_exact}   [{'OK' if ok_ext else 'FAIL'}]")
        print(f"    band contains it  : [{lo:.6f}, {hi:.6f}]"
              f"   [{'OK' if ok_band else 'FAIL'}]")
        print(f"    {gci_report(res, 'C_D')}")

    #  ---- refusals -------------------------------------------------------
    def refuses(fn):
        try:
            fn()
            return False
        except ValueError:
            return True

    ok_nm = refuses(lambda: grid_convergence_index([1.0, 2.0, 1.5], r))
    ok_ratio = refuses(lambda: grid_convergence_index(vals, 0.5))

    #  An implausible order must FALL BACK rather than be used.  p ~ 12 comes
    #  from a sequence whose differences collapse far faster than any real
    #  discretisation.
    wild = [f_exact + C * h ** 12.0 for h in hs]
    rw = grid_convergence_index(wild, r, p_theoretical=2.0)
    ok_fallback = (rw["fs"] == GCI_FS_TWO_GRID and rw["p_used"] == 2.0
                   and not rw["reliable"])

    if verbose:
        print(f"    refuses a non-monotone triple with no fallback   "
              f"[{'OK' if ok_nm else 'FAIL'}]")
        print(f"    refuses a refinement ratio <= 1                  "
              f"[{'OK' if ok_ratio else 'FAIL'}]")
        print(f"    implausible p -> theoretical p + Fs = 3          "
              f"[{'OK' if ok_fallback else 'FAIL'}]")

    return bool(ok_p and ok_fs and ok_ext and ok_band
                and ok_nm and ok_ratio and ok_fallback)


def mesh_independence_study(geom_enum, mesh_type, element_name, quantity_fn,
                            h_base=0.05, n_levels=4, verbose=True):
    """Run a grid-convergence study of one scalar quantity.

    Parameters
    ----------
    quantity_fn : callable(Mesh) -> float
        Computes the quantity of interest on a given mesh.  Passing a callable
        rather than hard-coding a quantity keeps the study reusable: drag,
        reattachment length, a Nusselt number or an MMS error norm all fit.

    Returns
    -------
    dict with the per-level table and the Richardson result.

    Reporting convention: DOF count is reported alongside the quantity, because
    "the answer changed by 0.1%" is only meaningful next to what it cost.
    """
    factors, ratio = refinement_sequence(h_base, n_levels)
    rows = []
    if verbose:
        print("=" * 78)
        print(f"  MESH-INDEPENDENCE STUDY -- {geom_enum.value}, "
              f"{element_name} on {mesh_type.value}")
        print(f"  constant refinement ratio r = {ratio:.4f}, "
              f"{n_levels} levels, base h = {h_base:g}")
        print("-" * 78)
        print(f"  {'refine':>8} | {'h':>9} | {'nodes':>7} | {'elems':>7} | "
              f"{'vel DOF':>8} | {'quantity':>14}")
        print("  " + "-" * 72)

    for f in factors:
        mesh = generate(geom_enum, mesh_type, element_name, h_base, refine=f)
        q = mesh.quality()
        if not q["ok"]:
            raise RuntimeError(
                f"mesh at refine={f:.4f} has a non-positive Jacobian "
                f"(min det J = {q['min_detJ']:.3e}); the study cannot proceed "
                f"on an invalid mesh")
        value = float(quantity_fn(mesh))
        rows.append(dict(refine=f, h=mesh.h_target / f, nodes=mesh.n_nodes,
                         elements=mesh.n_elements,
                         dofs=mesh.n_velocity_dofs, value=value))
        if verbose:
            print(f"  {f:>8.4f} | {mesh.h_target / f:>9.5f} | "
                  f"{mesh.n_nodes:>7d} | {mesh.n_elements:>7d} | "
                  f"{mesh.n_velocity_dofs:>8d} | {value:>14.8g}")

    rich = richardson([r["value"] for r in rows], ratio)
    if verbose:
        print("-" * 78)
        print(f"  {rich['message']}")
        print("=" * 78)
    return dict(rows=rows, ratio=ratio, richardson=rich)


# =============================================================================
#  SECTION 8 -- SELF-TEST
# =============================================================================

def _check_grading_selfsimilarity(n_list=(10, 20, 40, 80, 160, 320),
                                  tol=1.15, verbose=True):
    """Assert the graded distribution is SELF-SIMILAR under refinement.

    WHAT IS BEING TESTED, AND WHY IT IS A CORRECTNESS ISSUE
    ------------------------------------------------------
    A mesh-independence study compares a quantity across a family of meshes and
    attributes the change to the element SIZE h.  Richardson extrapolation,

        p = ln|(f1 - f2)/(f2 - f3)| / ln(r),

    is derived on that assumption.  If the cell SHAPE also changes from level to
    level, the levels differ by more than h, the fitted exponent is not an order
    of accuracy, and the extrapolated value is meaningless.  So self-similarity
    is not a cosmetic property of the mesh generator: it is a precondition for
    the verification machinery to mean anything.

    The test: the ratio (largest interval)/(smallest interval) must PLATEAU as n
    grows, not increase without bound.

    The cosine law that this module previously used fails exactly here.  Its
    first interval is O(1/n^2) while the mean spacing is O(1/n), so the ratio
    grows linearly with n -- measured as 6.3, 12.7, 25.5, 50.9 for
    n = 10, 20, 40, 80.  Refining made the near-wall cells FLATTER, not merely
    smaller, and drove the minimum angle to 1.4 degrees.  This guard exists so
    that regression cannot recur unnoticed.
    """
    ratios = []
    for n in n_list:
        d = np.diff(graded_1d(0.0, 2.5, n, dense="both", first_frac=0.35))
        ratios.append(float(d.max() / d.min()))

    #  Compare the two finest levels: on a self-similar family the ratio has
    #  settled, so their quotient is ~1.  A growing family doubles it.
    growth = ratios[-1] / ratios[-2]
    ok = growth <= tol

    if verbose:
        print("\n  Grading self-similarity under refinement")
        print("  (max/min interval ratio must plateau, not grow)")
        for n, r in zip(n_list, ratios):
            print(f"      n = {n:>4d}   ratio = {r:7.3f}")
        print(f"    growth over the last refinement = {growth:.4f} "
              f"(must be <= {tol:g})   [{'OK' if ok else 'FAIL'}]")
        if not ok:
            print("      the distribution is NOT self-similar: cell shape is")
            print("      changing with refinement, so Richardson extrapolation")
            print("      on this mesh family would be invalid.")
    return ok


def _self_test(verbose=True):
    """Generate every supported geometry/mesh/element combination and check it.

    Three independent checks per mesh:
      * quality: positive Jacobian everywhere, sane angles and aspect ratios;
      * AREA: the total element area must equal the analytic domain area.  This
        is the strongest cheap check available -- it catches holes that were not
        carved, Delaunay cells spanning a concavity, and orientation errors, all
        of which are otherwise easy to miss.
      * MINIMUM ANGLE: no mesh may contain a sliver.  Enforced, not merely
        reported -- see _check_grading_selfsimilarity below for the scaling
        argument, and the graded_1d docstring for the history.

    Returns ``dict(passed=..., report=...)`` and prints only when *verbose*:
    this gate emits ~5,500 characters, which would bury the one-line-per-gate
    summary that :func:`femlib.cli.run_gates` prints.
    """
    from ..config import GEOMETRY_MESH_SUPPORT

    lines = []

    def say(msg=""):
        lines.append(msg)
        if verbose:
            print(msg)

    say("=" * 78)
    say("  MESH MODULE SELF-TEST")
    say("=" * 78)
    all_ok = True

    #  Any triangle below this is a sliver: interpolation error bounds degrade
    #  as the minimum angle shrinks, and the element Jacobian becomes badly
    #  scaled.  10 degrees is lenient -- the generators currently achieve 13-25 --
    #  but it is tight enough to catch a regression in the grading law.
    MIN_ANGLE_FLOOR = 10.0

    for geom_enum in Geometry:
        gd = geometry_def(geom_enum)
        #  Analytic area: bounding box minus holes.
        area_exact = gd.width * gd.height
        for h in gd.holes:
            if isinstance(h, Circle):
                area_exact -= np.pi * h.r ** 2
            else:
                area_exact -= max(0.0, (h.x1 - h.x0)) * max(0.0, (h.y1 - h.y0))

        say(f"\n  {geom_enum.value}  ({gd.description})")
        say(f"    analytic fluid area = {area_exact:.6f}")

        for mt in sorted(GEOMETRY_MESH_SUPPORT[geom_enum], key=lambda m: m.value):
            if mt is MeshType.UNSTRUCTURED_QUAD:
                continue                      # deliberately not implemented
            for ename in ("P1", "P2") if "tri" in mt.value else ("Q1", "Q2"):
                try:
                    m = generate(geom_enum, mt, ename, h_target=0.06)
                    q = m.quality()
                    #  Total area by quadrature over the elements.
                    pts, wts = m.etype.default_rule("full")
                    xy = m.element_coords()
                    area = 0.0
                    for g in range(pts.shape[0]):
                        _, detJ = jacobians(xy, m.etype.shape_grad(*pts[g]))
                        area += wts[g] * detJ.sum()
                    #  A straight-sided mesh cannot represent a circular hole
                    #  exactly, so allow a tolerance that reflects the O(h^2)
                    #  geometric error where a curved boundary is present.
                    curved = any(isinstance(hh, Circle) for hh in gd.holes)
                    tol = 0.02 * area_exact if curved else 1e-8 * max(area_exact, 1.0)
                    area_ok = abs(area - area_exact) <= max(tol, 1e-10)
                    #  Enforce the sliver floor.  Reporting the minimum angle
                    #  without acting on it would let a grading regression pass
                    #  silently, which is exactly how the 1.4-degree cells
                    #  survived until now.
                    angle_ok = q["min_angle"] >= MIN_ANGLE_FLOOR
                    ok = q["ok"] and area_ok and angle_ok
                    all_ok = all_ok and ok
                    say(f"      {mt.value:>18s} {ename:<3s}: "
                        f"{m.n_nodes:>6d} nodes {m.n_elements:>6d} elems "
                        f"area {area:>10.6f} "
                        f"minang {q['min_angle']:>5.1f} "
                        f"detJ {q['min_detJ']:>9.2e}  "
                        f"[{'OK' if ok else 'FAIL'}]")
                    if not area_ok:
                        say(f"          area mismatch: {area:.6f} vs "
                            f"{area_exact:.6f} (tol {tol:.2e})")
                    if not angle_ok:
                        say(f"          SLIVER: min angle "
                            f"{q['min_angle']:.2f} deg < {MIN_ANGLE_FLOOR:g} "
                            f"(element {q['worst_angle_element']})")
                except NotImplementedError as exc:
                    say(f"      {mt.value:>18s} {ename:<3s}: skipped "
                        f"({exc.args[0][:40]}...)")
                except Exception as exc:
                    all_ok = False
                    say(f"      {mt.value:>18s} {ename:<3s}: ERROR {exc}")

    #  Run the grading self-similarity guard.
    ss_ok = _check_grading_selfsimilarity(verbose=verbose)
    all_ok = all_ok and ss_ok

    #  The GCI belongs here rather than in its own gate: it is the uncertainty
    #  half of the Richardson machinery that lives in this module, and it has no
    #  independent subject matter.  Checked on a CONSTRUCTED sequence with a known
    #  answer, so a failure is unambiguous.
    say("")
    gci_ok = verify_gci(verbose=verbose)
    all_ok = all_ok and gci_ok

    say("\n" + "-" * 78)
    say(f"  >>> MESH SELF-TEST {'PASSED' if all_ok else 'FAILED'} <<<")
    say("=" * 78)
    return dict(passed=bool(all_ok), report="\n".join(lines))


if __name__ == "__main__":
    _self_test(verbose=True)

    #  Demonstrate the mesh-independence machinery on a purely geometric
    #  quantity whose exact value is known: the fluid area of the cylinder
    #  channel.  Using a geometric quantity here means the study is testing the
    #  MESH SEQUENCE and the Richardson machinery, with no solver involved.
    print("\n\n  Demonstration: convergence of the discretised fluid area")
    print("  (a geometric quantity, so this validates the study machinery "
          "itself)")

    def fluid_area(mesh):
        pts, wts = mesh.etype.default_rule("full")
        xy = mesh.element_coords()
        a = 0.0
        for g in range(pts.shape[0]):
            _, detJ = jacobians(xy, mesh.etype.shape_grad(*pts[g]))
            a += wts[g] * detJ.sum()
        return a

    mesh_independence_study(Geometry.CYLINDER_CHANNEL,
                            MeshType.UNSTRUCTURED_TRI, "P1",
                            fluid_area, h_base=0.04, n_levels=4)
