# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.fem.csg -- SIGNED-DISTANCE GEOMETRY BY CONSTRUCTIVE SOLID GEOMETRY
================================================================================

WHY THIS REPLACES box-minus-holes
---------------------------------
``GeometryDef`` describes a domain as one axis-aligned box with interior holes
removed.  Three consequences, all of which block the droplet-generator work:

  * ``wall_distance`` reads ``min(y - y0, y1 - y)`` plus the holes -- the TOP AND
    BOTTOM WALLS ONLY.  A T-junction has a side branch whose walls run in the
    other direction, and they would be invisible to every wall-dependent
    turbulence model.
  * there is one inlet (left) and one outlet (right).  A generator needs two
    inlets carrying DIFFERENT PHASES at independent flow rates.
  * the near-wall mesh sizing keys off the same y-only assumption.

A signed-distance description fixes all three in one place, because ``inside``,
``wall_distance``, boundary classification and near-wall sizing are all queries on
the SAME function rather than four separate special cases.

THE SIGN CONVENTION, STATED ONCE
--------------------------------
Every SDF here returns **negative INSIDE the region it describes, positive
outside**, and its magnitude is a distance.  This matches ``Circle.distance`` and
``Rectangle.distance`` already in ``mesh.py``, so those primitives compose with
these operators unchanged.  A domain is therefore the region where
``domain_sdf(x, y) < 0``.

WHY THE WALL SET IS A SEPARATE SDF, NOT DERIVED FROM THE DOMAIN
--------------------------------------------------------------
It is tempting to define ``wall_distance = |domain_sdf|`` -- the distance to the
domain boundary.  That is WRONG for every through-flow case: an inlet and an
outlet are part of the domain boundary but are not walls, and a turbulence model
that treats an inlet plane as a wall will damp the eddy viscosity across it.  The
existing ``GeometryDef.wall_distance`` gets this right for channels precisely
because it hard-codes "walls are the y-faces".

So a ``Domain`` takes TWO signed-distance functions: one for the region, one for
the walls.  The second is not derivable from the first, because which parts of a
boundary are solid is physics, not geometry.

THE min/max CAVEAT, AND WHY IT IS SAFE HERE
-------------------------------------------
``min`` and ``max`` give the exact SDF of a union or intersection only away from
the joins.  For a union, ``min(a, b)`` is exact OUTSIDE but can UNDERESTIMATE the
distance inside, because the union's boundary is a subset of the two boundaries
and distance to a subset is at least the distance to the whole set.

For wall distance that error is in the safe direction -- a model receives a
distance no larger than the truth, so it damps slightly too much near a junction
rather than too little.  Both halves are MEASURED in ``verify_csg`` against a
closed-form reference rather than asserted: the exterior error is exactly 0 (it
is provably tight there -- see ``verify_csg_bounds``, which also records why an
earlier sampled reference reported a spurious 7.1e-07), and the interior
underestimate reaches 6.3e-02 for two disks overlapping by half their radius.

References
----------
[Ricci73]       min/max as the union/intersection of implicit solids
[Persson04]     distmesh -- meshing from a signed distance function
[OsherFedkiw03] level-set methods; the same implicit-geometry idea

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np
import zlib


# =============================================================================
#  SECTION 1 -- THE SDF PROTOCOL AND ITS ALGEBRA
# =============================================================================

class SDF:
    """Base class: a callable signed-distance function with CSG operators.

    Subclasses implement ``_call(x, y)``.  The operators build expression trees
    rather than evaluating eagerly, so a domain is a small object that can be
    queried at any points -- nodes, quadrature points, or a candidate lattice
    during mesh generation.

    Operators, chosen to read like set algebra:

        A | B    union          min(a, b)
        A & B    intersection   max(a, b)
        A - B    difference     max(a, -b)
        ~A       complement     -a

    ``-`` is the one to be careful with: ``A - B`` is "A with B removed", which is
    the box-minus-holes case and therefore the migration path for every existing
    geometry.
    """

    def __call__(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        return self._call(x, y)

    def _call(self, x, y):                      # pragma: no cover - abstract
        raise NotImplementedError

    #  -- CSG algebra ------------------------------------------------------
    def __or__(self, other):
        return Union(self, other)

    def __and__(self, other):
        return Intersection(self, other)

    def __sub__(self, other):
        return Difference(self, other)

    def __invert__(self):
        return Complement(self)

    #  -- queries ----------------------------------------------------------
    def inside(self, x, y, margin=0.0):
        """True where the point is inside by at least ``margin``.

        THE SAME SIGN CONVENTION AS ``GeometryDef.inside``: a POSITIVE margin
        shrinks the region.  That routine's docstring records a real bug from
        getting this backwards -- a ``tol`` added to the box but negated for the
        holes admitted points 0.35h INSIDE an obstacle.  With one signed function
        there is only one sign to get right, which is the point.
        """
        return self(x, y) < -margin

    def normal(self, x, y, eps=None):
        """Outward unit normal, by central differences on the SDF.

        |grad(sdf)| = 1 for a true distance function, so the gradient IS the
        normal.  Near a CSG join where min/max is only a bound the gradient can
        be shorter than 1; it is renormalised here, and the deviation is reported
        by ``verify_csg`` rather than hidden.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if eps is None:
            eps = 1e-6 * max(1.0, float(np.abs(x).max() + np.abs(y).max()))
        gx = (self(x + eps, y) - self(x - eps, y)) / (2.0 * eps)
        gy = (self(x, y + eps) - self(x, y - eps)) / (2.0 * eps)
        n = np.sqrt(gx * gx + gy * gy)
        n = np.where(n < 1e-30, 1.0, n)
        return gx / n, gy / n


class Union(SDF):
    """A | B.  Exact outside; may UNDERESTIMATE the interior distance near joins."""

    def __init__(self, a, b):
        self.a, self.b = a, b

    def _call(self, x, y):
        return np.minimum(self.a(x, y), self.b(x, y))


class Intersection(SDF):
    """A & B.  Exact inside; may underestimate the exterior distance near joins."""

    def __init__(self, a, b):
        self.a, self.b = a, b

    def _call(self, x, y):
        return np.maximum(self.a(x, y), self.b(x, y))


class Difference(SDF):
    """A - B, i.e. A with B removed."""

    def __init__(self, a, b):
        self.a, self.b = a, b

    def _call(self, x, y):
        return np.maximum(self.a(x, y), -self.b(x, y))


class Complement(SDF):
    """~A: everything outside A."""

    def __init__(self, a):
        self.a = a

    def _call(self, x, y):
        return -self.a(x, y)


# =============================================================================
#  SECTION 2 -- PRIMITIVES
# =============================================================================
#  Each is an EXACT signed distance in isolation, which is what makes the
#  composition error attributable to the min/max operators alone.
# -----------------------------------------------------------------------------

class Box(SDF):
    """Axis-aligned rectangle.  Exact signed distance, including the corners."""

    def __init__(self, x0, x1, y0, y1):
        self.x0, self.x1 = float(min(x0, x1)), float(max(x0, x1))
        self.y0, self.y1 = float(min(y0, y1)), float(max(y0, y1))

    def _call(self, x, y):
        #  Distance to an axis-aligned box: outside it is the length of the
        #  positive part of the per-axis gap (so corners are handled exactly by
        #  the hypotenuse); inside it is the negative of the smallest face gap.
        dx = np.maximum(self.x0 - x, x - self.x1)
        dy = np.maximum(self.y0 - y, y - self.y1)
        outside = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
        inside = np.minimum(np.maximum(dx, dy), 0.0)
        return outside + inside


class Disk(SDF):
    """Circle.  Exact signed distance everywhere except the centre (a kink)."""

    def __init__(self, cx, cy, r):
        self.cx, self.cy, self.r = float(cx), float(cy), float(r)

    def _call(self, x, y):
        return np.hypot(x - self.cx, y - self.cy) - self.r


class HalfPlane(SDF):
    """Half-plane  n . (p - p0) <= 0,  with ``n`` normalised.

    Useful for a tapered channel wall or a nozzle face, where a box cannot
    express the boundary but a single plane can.
    """

    def __init__(self, px, py, nx, ny):
        n = float(np.hypot(nx, ny))
        if n < 1e-30:
            raise ValueError("HalfPlane normal must be non-zero")
        self.px, self.py = float(px), float(py)
        self.nx, self.ny = float(nx) / n, float(ny) / n

    def _call(self, x, y):
        return self.nx * (x - self.px) + self.ny * (y - self.py)


class NearestSurface(SDF):
    """Distance to the NEAREST of several surfaces:  min over |sdf_i|, unsigned.

    THIS IS NOT ``Union``, AND CONFLATING THEM IS A REAL ERROR I MADE.  A union
    asks "am I inside A or B"; a wall set asks "how far is the closest solid".
    Inside a channel BOTH bounding half-planes are negative, so ``min(a, b)``
    returns the MORE NEGATIVE one -- the FARTHER wall.  Measured on the cylinder
    channel at a quarter height: ``|Union|`` gave 0.3075 where the true nearest-wall
    distance is 0.1025, i.e. it reported the opposite wall.

    So this class takes the minimum of the MAGNITUDES.  The result is
    non-negative everywhere and its zero set is the union of the surfaces, which
    is exactly what ``Domain.wall_distance`` needs.  It is not a signed distance
    function -- it cannot be, since "inside a wall" is meaningless -- so it is
    kept separate from the CSG algebra and only ever consumed through
    ``Domain.walls``.

    KNOWN LIMITATION, AND IT WILL BITE THE FIRST T-JUNCTION.  Each surface here is
    UNBOUNDED: ``HalfPlane(0, y0, 0, -1)`` has the whole infinite line ``y = y0``
    as its zero set, not just the segment that is really a wall.  For a single
    channel that is harmless, because the bottom wall does span the full width.
    For a branched geometry it is not -- a point in the side branch would measure
    its distance to the main channel's wall line EXTENDED across the junction
    opening, which is not a wall there, and would read too small.  The remedy is
    to clip each piece to the segment it occupies (intersect with a ``Box``)
    before handing it over; that belongs with the generator geometries (#23),
    where the segments are actually known.  Recorded here so the first branched
    domain does not have to rediscover it.
    """

    def __init__(self, *surfaces):
        if not surfaces:
            raise ValueError("NearestSurface needs at least one surface")
        self.surfaces = list(surfaces)

    def _call(self, x, y):
        d = np.abs(self.surfaces[0](x, y))
        for s in self.surfaces[1:]:
            d = np.minimum(d, np.abs(s(x, y)))
        return d


class Adapter(SDF):
    """Wrap a legacy ``Circle``/``Rectangle`` from ``mesh.py`` as an SDF.

    Those classes already return "negative inside", so this is the migration
    bridge: an existing geometry's holes can enter a CSG expression with no
    change to their code, which is what makes the backward-compatibility gate in
    ``verify_csg`` a comparison of the SAME primitives under two different
    compositions rather than of two different primitive implementations.
    """

    def __init__(self, obj):
        self.obj = obj

    def _call(self, x, y):
        return np.asarray(self.obj.distance(x, y), dtype=float)


# =============================================================================
#  SECTION 3 -- A DOMAIN: REGION PLUS WALL SET
# =============================================================================

class Domain:
    """A fluid region, its wall subset, and named boundary predicates.

    ``region``  SDF, negative inside the fluid.
    ``walls``   SDF whose ZERO SET is the solid boundary.  NOT derived from
                ``region``: an inlet plane is part of the region boundary but is
                not a wall, and treating it as one would damp the eddy viscosity
                across the inflow.  See the module docstring.
    ``tags``    dict name -> callable(x, y) -> bool, for the non-wall boundary
                pieces (inlets, outlets, symmetry planes).  Multi-inlet is then
                just more than one entry, which is the whole reason this exists.
    """

    def __init__(self, name, region, walls, tags=None, char_length=1.0,
                 description=""):
        self.name = name
        self.region = region
        self.walls = walls
        self.tags = dict(tags or {})
        self.char_length = float(char_length)
        self.description = description

    def inside(self, x, y, margin=0.0):
        return self.region.inside(x, y, margin=margin)

    def wall_distance(self, x, y, floor=1e-12):
        """Distance to the nearest SOLID wall -- the quantity RANS models need.

        ``|walls(x, y)|`` rather than ``|region(x, y)|``, so an inlet or outlet
        plane contributes nothing.  Floored to keep 1/d finite.
        """
        return np.maximum(np.abs(self.walls(x, y)), floor)

    @classmethod
    def from_geometry_def(cls, g):
        """Build the CSG equivalent of a legacy ``GeometryDef``.

        THE MIGRATION BRIDGE, and the reason the compatibility gate is a fair
        test.  Every existing geometry is box-minus-holes, which is exactly
        ``Box - hole - hole ...``; the wall set is the two y-faces plus every hole
        surface, which is ``NearestSurface`` over the same pieces.  The holes
        enter through ``Adapter``, so they are the SAME primitive objects the old
        path uses -- any difference the gate finds is then attributable to the
        composition rather than to two implementations of a circle.

        WHAT THIS DELIBERATELY REPRODUCES, INCLUDING ONE WART.  For
        ``BACKWARD_STEP`` the step face is modelled as a boundary condition, not a
        carved hole, so ``GeometryDef.wall_distance`` does not see it -- a point
        just downstream of the step measures its distance to the top and bottom
        walls and ignores the face beside it.  That is understated, and a
        wall-dependent closure on that geometry is reading it.  This bridge
        reproduces the behaviour so the gate can be an EXACT comparison; the CSG
        layer can express the face correctly (add the segment to the wall set) and
        that is one of the reasons to switch, but changing it here would mean the
        gate no longer isolates the composition.  Recorded, not silently fixed.

        NOT REPRODUCED: boundary classification.  ``GeometryDef.classify_boundary``
        also encodes ``inlet_range``, the lid, and the hole/top/bottom split; this
        returns a domain with NO tags, so ``classify`` yields only the wall sets.
        Tag parity needs its own comparison and is not claimed here.
        """
        region = Box(g.x0, g.x1, g.y0, g.y1)
        for h in g.holes:
            region = region - Adapter(h)
        walls = NearestSurface(HalfPlane(0.0, g.y0, 0.0, -1.0),
                               HalfPlane(0.0, g.y1, 0.0, 1.0),
                               *[Adapter(h) for h in g.holes])
        return cls(g.name, region, walls, char_length=g.char_length,
                   description=g.description)

    def on_wall(self, x, y, tol=1e-9):
        return np.abs(self.walls(x, y)) < tol

    def classify(self, coords, tol=1e-9):
        """Boundary masks: every tag, plus ``wall`` and ``noslip``.

        ``noslip`` is the union of the walls with any tag whose name starts with
        "wall", so a caller can add extra solid pieces without this routine
        needing to know their names.
        """
        x, y = coords[:, 0], coords[:, 1]
        sets = {}
        for nm, pred in self.tags.items():
            sets[nm] = np.asarray(pred(x, y), dtype=bool)
        sets["wall"] = self.on_wall(x, y, tol=tol)
        noslip = sets["wall"].copy()
        for nm, m in sets.items():
            if nm.startswith("wall") and nm != "wall":
                noslip |= m
        sets["noslip"] = noslip
        return sets


# =============================================================================
#  SECTION 4 -- VERIFICATION
# =============================================================================
#  Each check below is against a property that holds EXACTLY, or against the
#  existing GeometryDef, so a failure is unambiguous.  The min/max composition
#  error is MEASURED rather than asserted to be small.
# -----------------------------------------------------------------------------

def verify_primitive_sdf(verbose=True):
    """|grad(sdf)| = 1 for each primitive -- the defining property of a distance.

    Checked away from kinks (the disk centre, the box's medial axis), because the
    gradient is genuinely undefined there and a test that sampled them would fail
    for a correct implementation.
    """
    rng = np.random.default_rng(0)
    ok = True
    rows = []
    for nm, f, skip in (("Box", Box(0.2, 0.8, 0.3, 0.7), 0.12),
                        ("Disk", Disk(0.5, 0.5, 0.25), 0.12),
                        ("HalfPlane", HalfPlane(0.5, 0.5, 1.0, 1.0), 0.0)):
        p = rng.uniform(-0.5, 1.5, size=(4000, 2))
        d = f(p[:, 0], p[:, 1])
        keep = np.abs(d) > skip                 # away from kinks
        gx, gy = f.normal(p[keep, 0], p[keep, 1])
        #  normal() renormalises, so recompute the RAW gradient magnitude
        eps = 1e-6
        rx = (f(p[keep, 0] + eps, p[keep, 1]) - f(p[keep, 0] - eps, p[keep, 1])) / (2 * eps)
        ry = (f(p[keep, 0], p[keep, 1] + eps) - f(p[keep, 0], p[keep, 1] - eps)) / (2 * eps)
        gmag = np.hypot(rx, ry)
        err = float(np.abs(gmag - 1.0).max())
        rows.append((nm, int(keep.sum()), err))
        ok = ok and err < 1e-6
    if verbose:
        print("  |grad sdf| = 1 for each primitive (away from kinks)")
        for nm, n, err in rows:
            print(f"    {nm:<12} {n:>5d} pts   max |{'|grad|'} - 1| = {err:.3e}")
    return ok


def _circle_intersections(cax, cay, ra, cbx, cby, rb):
    """The two points where circle A meets circle B.  Raises if they do not."""
    dx, dy = cbx - cax, cby - cay
    d = float(np.hypot(dx, dy))
    if d > ra + rb or d < abs(ra - rb) or d < 1e-30:
        raise ValueError("circles do not cross in two points")
    a = (ra * ra - rb * rb + d * d) / (2.0 * d)
    h = float(np.sqrt(max(ra * ra - a * a, 0.0)))
    bx, by = cax + a * dx / d, cay + a * dy / d
    px, py = -dy / d, dx / d                    # unit perpendicular
    return (bx + h * px, by + h * py), (bx - h * px, by - h * py)


def _arc_distance(x, y, C, R, other_C, other_R, ends):
    """Exact distance to "the arc of circle C outside the other disk".

    Project the query point radially onto circle C.  If that projection lies
    outside the other disk it IS the nearest point of the arc, so the distance is
    ``| |p - C| - R |``.  Otherwise the nearest point is one of the arc's two
    endpoints: distance measured along a circle is monotone either side of the
    radial projection, so once the projection is excluded the minimum sits at
    whichever end of the admissible range is closer.
    """
    cx, cy = C
    vx, vy = x - cx, y - cy
    nv = np.hypot(vx, vy)
    safe = np.maximum(nv, 1e-300)
    qx, qy = cx + R * vx / safe, cy + R * vy / safe
    on_arc = np.hypot(qx - other_C[0], qy - other_C[1]) > other_R
    d_radial = np.abs(nv - R)
    d_ends = np.minimum(np.hypot(x - ends[0][0], y - ends[0][1]),
                        np.hypot(x - ends[1][0], y - ends[1][1]))
    d = np.where(on_arc, d_radial, d_ends)
    #  At the centre every point of the circle is equidistant, so the arc (which
    #  is non-empty) is at distance R.  Probability zero for random points, but
    #  the projection is genuinely undefined there.
    return np.where(nv < 1e-14, R, d)


def verify_csg_bounds(verbose=True):
    """Where min/max is EXACT, and by how much it errs where it is not.

    THE THEOREM BEING CHECKED, stated so the pass criterion is not a guess.  The
    union's boundary is a SUBSET of the two circles: the arcs that survive are
    those outside the other disk.  Distance to a subset is >= distance to the
    whole set, so

        |min(a, b)|  <=  true distance to the union boundary,   EVERYWHERE.

    The error is therefore ONE-SIDED by construction, and that one-sidedness --
    not any particular magnitude -- is what makes the wall-distance use safe: a
    turbulence model receives a distance no larger than the truth, so it damps
    slightly too much near a junction rather than too little.

    OUTSIDE BOTH DISKS THE BOUND IS TIGHT, and this is a theorem too, which is
    why the exterior error below is expected to be EXACTLY zero rather than
    merely small.  Suppose the nearer of the two projections is ``q_A`` on ``dA``
    and it lies inside B.  The segment ``p -> q_A`` then runs from outside B to
    inside B, so it crosses ``dB`` at some ``z`` with ``|p - z| < |p - q_A|``,
    giving ``dB < dA`` and contradicting that ``q_A`` was the nearer.  So the
    argmin always lands outside the other disk, i.e. ON the union boundary.  The
    argument needs ``p`` outside both regions, which is exactly why it fails --
    and the bound goes slack -- in the interior.

    THE REFERENCE IS CLOSED-FORM, NOT SAMPLED.  A previous version compared
    against 20000 points per arc and read 7.148e-07 for the exterior error, which
    looked like a real deviation and is not: dropping the arc points that fall
    inside the other disk leaves a gap of one sample spacing at each corner, and
    the corner is exactly where the nearest boundary point often is.  The sampled
    reference was wrong, not the operator -- and with the theorem above stated
    first, a nonzero exterior error is a failure rather than something to absorb
    into a tolerance.

    THE SAMPLE IS AIMED AT THE JOINS.  Uniform points over the unit square almost
    never land in the concave notch at a crossing, which is the one place the
    operator could plausibly err; a test that missed it would pass for the wrong
    reason.  So half the points are drawn from small disks centred on the two
    corners.
    """
    #  two overlapping disks: the union boundary is the two outer arcs
    ca, ra = (0.4, 0.5), 0.22
    cb, rb = (0.6, 0.5), 0.22
    A, B = Disk(ca[0], ca[1], ra), Disk(cb[0], cb[1], rb)
    U = A | B
    P1, P2 = _circle_intersections(ca[0], ca[1], ra, cb[0], cb[1], rb)

    rng = np.random.default_rng(1)
    p_far = rng.uniform(0.0, 1.0, size=(1500, 2))
    #  join-focused: polar around each corner, so both sides of the notch are hit
    near = []
    for (qx, qy) in (P1, P2):
        t = rng.uniform(0.0, 2 * np.pi, 750)
        r = 0.06 * np.sqrt(rng.uniform(0.0, 1.0, 750))
        near.append(np.column_stack([qx + r * np.cos(t), qy + r * np.sin(t)]))
    p = np.vstack([p_far] + near)

    d_csg = np.abs(U(p[:, 0], p[:, 1]))
    d_true = np.minimum(
        _arc_distance(p[:, 0], p[:, 1], ca, ra, cb, rb, (P1, P2)),
        _arc_distance(p[:, 0], p[:, 1], cb, rb, ca, ra, (P1, P2)))

    inside = U(p[:, 0], p[:, 1]) < 0
    err_out = float(np.abs(d_csg - d_true)[~inside].max())
    err_in = float(np.abs(d_csg - d_true)[inside].max())
    #  the theorem: min() never OVERestimates, anywhere
    over = float((d_csg - d_true).max())
    n_out_dev = int((np.abs(d_csg - d_true)[~inside] > 1e-12).sum())
    if verbose:
        print("  union of two overlapping disks, vs CLOSED-FORM true distance")
        print(f"    {len(p)} pts ({len(p_far)} uniform + {len(p) - len(p_far)} at the two joins)")
        print(f"    max error OUTSIDE      {err_out:.3e}   ({n_out_dev} pts deviate)")
        print(f"    max error INSIDE       {err_in:.3e}   (may underestimate)")
        print(f"    max OVERestimate       {over:.3e}   (theorem: <= 0)")
    #  BOTH theorems, not just one-sidedness: exterior exactness is proved above,
    #  so any nonzero err_out is a defect in the operator or in the reference.
    return over < 1e-12 and err_out < 1e-12


def verify_matches_geometrydef(verbose=True):
    """BACKWARD COMPATIBILITY: reproduce EVERY registered GeometryDef exactly.

    This is the gate that matters for a replacement layer, so it runs over the
    whole ``Geometry`` enum rather than one domain.  An earlier version checked
    only ``CYLINDER_CHANNEL``, which exercises a single circular hole and would
    have passed while the rectangular hole of ``BLOCK_CHANNEL`` -- the one that
    sits ON the bottom wall, where the hole surface and the wall coincide -- went
    untested.

    The comparison is at points INSIDE the fluid domain, since that is where
    ``wall_distance`` is ever consumed, and ``inside`` is compared over the full
    bounding box so the two agree about the excluded region too.

    Both must be EXACT (0.0, not merely small): the bridge composes the same
    primitive objects with the same min/max the old code writes out by hand, so
    there is no discretisation anywhere in the comparison and any nonzero
    difference is a real disagreement.
    """
    from . import mesh as meshmod
    from ..config import Geometry

    rows = []
    ok = True
    for geom in Geometry:
        g = meshmod.geometry_def(geom)
        dom = Domain.from_geometry_def(g)

        #  seed per geometry so a failure is reproducible on its own.  crc32, NOT
        #  hash(): Python salts string hashing per process (PYTHONHASHSEED), so
        #  hash(name) would draw DIFFERENT points on every run and a failure here
        #  might not reappear when rerun -- the opposite of what the seed is for.
        rng = np.random.default_rng(zlib.crc32(g.name.encode()))
        x = rng.uniform(g.x0, g.x1, 4000)
        y = rng.uniform(g.y0, g.y1, 4000)

        same_inside = bool(np.array_equal(dom.inside(x, y), g.inside(x, y)))
        m = g.inside(x, y)
        dmax = float(np.abs(dom.wall_distance(x[m], y[m])
                            - g.wall_distance(x[m], y[m])).max()) if m.any() else 0.0
        good = same_inside and dmax == 0.0
        ok = ok and good
        rows.append((g.name, len(g.holes), int(m.sum()), same_inside, dmax, good))

    if verbose:
        print("  vs GeometryDef, every registered geometry, 4000 random pts each")
        print(f"    {'geometry':<18} {'holes':>5} {'in':>5}  {'inside==':>8} "
              f"{'max |dwall|':>12}")
        for nm, nh, nin, si, dm, good in rows:
            print(f"    {nm:<18} {nh:>5d} {nin:>5d}  {str(si):>8} "
                  f"{dm:>12.3e}  {'ok' if good else 'FAIL'}")
    return ok


def verify_csg_algebra(verbose=True):
    """The set identities the operators must satisfy, EXACTLY.

    WHY THIS EXISTS: the other three checks exercise ``Union`` (via the bounds
    test) and ``Difference`` (via the GeometryDef bridge, since box-minus-holes is
    all the legacy geometries need).  ``Intersection`` and ``Complement`` were
    reached by NOTHING -- and they are precisely the two a branched generator
    geometry needs, so #23 would have been the first code to run them.  Untested
    operators under a passing gate is the same defect as an unregistered gate: the
    suite reports coverage it does not have.

    These are algebraic identities on min/max, not approximations, so every
    tolerance here is 0.0 and the checks are independent of the min/max
    tightness caveat -- they hold wherever the operators are evaluated.

        ~(A | B)  ==  (~A) & (~B)         De Morgan: -min(a,b) == max(-a,-b)
        ~(A & B)  ==  (~A) | (~B)
        A - B     ==  A & (~B)            what Difference means, checked
        ~~A       ==  A                   involution
        A | A == A & A == A               idempotence
    """
    A = Box(0.2, 0.8, 0.3, 0.7)
    B = Disk(0.6, 0.5, 0.25)
    rng = np.random.default_rng(7)
    p = rng.uniform(-0.5, 1.5, size=(4000, 2))
    x, y = p[:, 0], p[:, 1]

    def worst(f, g):
        return float(np.abs(f(x, y) - g(x, y)).max())

    checks = [
        ("~(A|B) == (~A)&(~B)", worst(~(A | B), (~A) & (~B))),
        ("~(A&B) == (~A)|(~B)", worst(~(A & B), (~A) | (~B))),
        ("A-B    == A&(~B)", worst(A - B, A & (~B))),
        ("~~A    == A", worst(~~A, A)),
        ("A|A    == A", worst(A | A, A)),
        ("A&A    == A", worst(A & A, A)),
    ]
    #  Not vacuous: the two sides must actually DIFFER somewhere for the identity
    #  to have content.  A | B == A everywhere would pass every line above while
    #  meaning nothing, so confirm the operands are genuinely distinct.
    spread = float(np.abs(A(x, y) - B(x, y)).max())
    ok = all(v == 0.0 for _, v in checks) and spread > 0.1

    if verbose:
        print("  set identities on min/max (exact, so tolerance is 0.0)")
        for nm, v in checks:
            print(f"    {nm:<22} {v:.1e}   {'ok' if v == 0.0 else 'FAIL'}")
        print(f"    operands differ by up to {spread:.3f}  (else the identities "
              f"are vacuous)")
    return ok


def verify_domain_classify(verbose=True):
    """``Domain.classify`` reproduces GeometryDef's solid-wall node set.

    ``classify`` and ``on_wall`` were also unreached.  The comparison is against
    ``GeometryDef.classify_boundary`` on a real mesh, restricted to the SOLID sets
    -- ``wall_top | wall_bottom | hole`` -- because that is what the CSG wall SDF
    claims to describe.  Inlet/outlet/lid tags are NOT compared: the bridge
    deliberately carries no tags (see ``Domain.from_geometry_def``), so claiming
    parity there would be claiming something not built.
    """
    from . import mesh as meshmod
    from ..config import Geometry, MeshType

    rows = []
    ok = True
    #  Mesh type per geometry, not one for all: a structured tensor-product mesh
    #  cannot conform to the cylinder's circular hole, and mesh.py raises rather
    #  than producing a polygonal approximation (the same restriction the oracle
    #  enforces).  The rectangular block IS structured-compatible, and keeping it
    #  so exercises the case where a hole face lies exactly ON a wall.
    for geom, mt in ((Geometry.CYLINDER_CHANNEL, MeshType.UNSTRUCTURED_TRI),
                     (Geometry.BLOCK_CHANNEL, MeshType.STRUCTURED_TRI),
                     (Geometry.PLANE_CHANNEL, MeshType.STRUCTURED_TRI)):
        g = meshmod.geometry_def(geom)
        dom = Domain.from_geometry_def(g)
        m = meshmod.generate(geom, mt, "P1", h_target=0.08)
        old = g.classify_boundary(m.coords)
        old_solid = old["wall_top"] | old["wall_bottom"] | old["hole"]
        new_solid = dom.classify(m.coords)["wall"]
        n_diff = int((old_solid != new_solid).sum())
        rows.append((g.name, len(m.coords), int(old_solid.sum()), n_diff))
        ok = ok and n_diff == 0 and old_solid.sum() > 0

    if verbose:
        print("  Domain.classify vs GeometryDef solid sets (wall_top|bottom|hole)")
        print(f"    {'geometry':<18} {'nodes':>6} {'wall':>6} {'differ':>7}")
        for nm, nn, nw, nd in rows:
            print(f"    {nm:<18} {nn:>6d} {nw:>6d} {nd:>7d}  "
                  f"{'ok' if nd == 0 else 'FAIL'}")
    return ok


def verify_csg(verbose=True):
    """Run every CSG check.  Returns True only if all pass."""
    if verbose:
        print("=" * 78)
        print("  CSG GEOMETRY SELF-TEST")
        print("=" * 78)
    a = verify_primitive_sdf(verbose)
    b = verify_csg_bounds(verbose)
    e = verify_csg_algebra(verbose)
    c = verify_matches_geometrydef(verbose)
    d = verify_domain_classify(verbose)
    ok = a and b and c and d and e
    if verbose:
        print()
        print(f"  primitives {'PASS' if a else 'FAIL'} | "
              f"csg bounds {'PASS' if b else 'FAIL'} | "
              f"algebra {'PASS' if e else 'FAIL'} | "
              f"GeometryDef match {'PASS' if c else 'FAIL'} | "
              f"classify {'PASS' if d else 'FAIL'}")
        print(f"  >>> CSG SELF-TEST {'PASSED' if ok else 'FAILED'} <<<")
    return ok



if __name__ == "__main__":
    import sys
    sys.exit(0 if verify_csg() else 1)
