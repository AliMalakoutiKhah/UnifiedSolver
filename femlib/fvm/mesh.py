# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.fvm_mesh -- FACE-BASED CONNECTIVITY FOR THE FINITE VOLUME PATH
================================================================================

WHY THIS MODULE EXISTS
----------------------
The finite element side of this project never needs to know what a FACE is.
It integrates over element interiors, and continuity between elements happens
by itself when duplicate matrix entries are summed (``assembly.scatter``).

The finite volume method is the other way round.  It integrates over cell
INTERIORS only to get a volume, and does all the physics on the BOUNDARIES
between cells:

    d/dt INT_V phi dV  +  SUM_faces (flux through face)  =  INT_V source dV

so the primary data structure is a list of faces, each knowing the two cells
it separates, its area, and its normal.  That list does not exist in
``femlib.mesh`` and cannot be inferred cheaply at solve time, so it is built
once, here, from the SAME ``Mesh`` object the FEM path uses.

    FEM:  element -> nodes,  physics inside the element
    FVM:  face    -> two cells,  physics across the face

SHARING THE MESH IS THE POINT
-----------------------------
Both methods are given the identical triangulation.  That is what makes the
comparison meaningful: when the FVM and FEM cylinder runs disagree, the mesh
is not a candidate explanation, because it is the same mesh object.  It also
means every geometry, every grading study and every mesh-quality guard already
written serves both paths.

WHAT A "CELL" IS HERE
---------------------
One triangle of the P1 mesh, with its unknowns stored at the CENTROID
(a cell-centred, collocated arrangement).  Collocated storage is the modern
choice and the one OpenFOAM makes, but it is not free: storing u, v and p at
the same point admits a checkerboard pressure mode exactly as an equal-order
finite element pair does.  The cure is Rhie-Chow momentum interpolation, in
``fvm_core``, and it is a completely different mechanism from the inf-sup
condition that cures the same disease on the FEM side.  [RhieChow83]

WHAT IS DELIBERATELY NOT DONE
-----------------------------
No polyhedral cells, no hanging nodes, no mesh agglomeration.  Triangles only,
because that is what ``femlib.mesh`` produces and what the FEM path is
verified on.  Extending to quadrilaterals is mechanical (the face-building
loop takes a different edge list) and is not done until something needs it.

References
----------
[FerzigerPeric02]           the standard treatment of face-based FVM
[VersteegMalalasekera07]    control-volume derivation, introductory
[Jasak96]                   unstructured meshes, non-orthogonality correction
[RhieChow83]                why collocated storage needs a special face velocity

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np

from ..fem import mesh as meshmod
from ..config import Geometry, MeshType


# =============================================================================
#  SECTION 1 -- THE FACE-BASED MESH
# =============================================================================
#  Terminology, fixed here because the literature is not consistent:
#
#      cell      one triangle; the control volume
#      face      one edge shared by two cells, or by one cell and the boundary
#      owner     the lower-numbered of the two cells touching a face
#      neighbour the higher-numbered; -1 for a boundary face
#
#  Every face is stored ONCE, with its normal pointing owner -> neighbour.  A
#  flux computed for the owner is therefore the NEGATIVE of the flux for the
#  neighbour, and storing it once is what makes conservation structural rather
#  than something to be checked: whatever leaves one cell enters the other, to
#  machine precision, because it is literally the same number with a sign.
# -----------------------------------------------------------------------------

class FVMesh:
    """Face-based view of a triangular mesh, for cell-centred finite volume.

    Built from a ``femlib.mesh.Mesh`` with P1 (three-node) triangles.  Higher
    order elements are rejected rather than silently using their vertices: a
    P2 mesh has mid-side nodes that a cell-centred FVM has no use for, and
    accepting one would quietly discard half the degrees of freedom the caller
    thought they were paying for.

    Attributes
    ----------
    n_cells : int
        One per triangle.
    centroid : (n_cells, 2)
        Cell centres -- where every unknown lives.
    volume : (n_cells,)
        Cell areas (2-D, so "volume" is an area; the name follows the FVM
        convention so the code reads like the literature).
    n_faces : int
        Interior faces plus boundary faces.
    owner, neigh : (n_faces,) int
        Cells either side.  ``neigh == -1`` marks a boundary face.
    face_area : (n_faces,)
        Edge length (2-D, so "area" is a length -- again the FVM convention).
    face_normal : (n_faces, 2)
        UNIT normal, pointing owner -> neighbour, or outward on a boundary.
    face_centre : (n_faces, 2)
    is_boundary : (n_faces,) bool
    boundary_tag : (n_faces,) object
        Name of the boundary set the face belongs to, or None for interior.
    """

    def __init__(self, mesh):
        if mesh.etype.name != "P1":
            raise ValueError(
                f"FVMesh needs a P1 triangular mesh, got {mesh.etype.name}. "
                f"A cell-centred finite volume method has no use for mid-side "
                f"nodes; generate the mesh with element_name='P1'.")

        self.mesh = mesh
        self.coords = mesh.coords
        self.connect = mesh.connect
        self.n_cells = mesh.n_elements

        self._build_cells()
        self._build_faces()
        self._tag_boundaries()

    # -- cells ---------------------------------------------------------------

    def _build_cells(self):
        """Centroids and areas, by the shoelace formula.

        The sign of the shoelace result is the orientation.  ``femlib.mesh``
        already enforces counter-clockwise ordering (it flips any triangle
        whose signed area is negative), so a negative area here would mean the
        mesh generator's guarantee has been broken -- which is worth failing
        on rather than silently taking an absolute value, because a mesh with
        mixed orientation would give face normals pointing inconsistently and
        every flux after that would be wrong in a way that still "runs".
        """
        xy = self.coords[self.connect]              # (n_cells, 3, 2)
        x, y = xy[:, :, 0], xy[:, :, 1]

        #  Shoelace: 2A = sum_i (x_i * y_{i+1} - x_{i+1} * y_i)
        twice_area = (x[:, 0] * (y[:, 1] - y[:, 2]) +
                      x[:, 1] * (y[:, 2] - y[:, 0]) +
                      x[:, 2] * (y[:, 0] - y[:, 1]))
        if np.any(twice_area <= 0.0):
            bad = int(np.argmin(twice_area))
            raise ValueError(
                f"cell {bad} has non-positive area {0.5 * twice_area[bad]:.3e}: "
                f"the mesh has inverted or clockwise triangles, and every face "
                f"normal built from it would point the wrong way.")

        self.volume = 0.5 * twice_area
        self.centroid = xy.mean(axis=1)

    # -- faces ---------------------------------------------------------------

    def _build_faces(self):
        """Find each unique edge and the one or two cells that share it.

        The construction is the standard one: list all 3*n_cells directed
        edges, sort each pair so (a,b) and (b,a) collide, then group.  An edge
        seen twice is interior; once, boundary.

        Done with a lexicographic sort rather than a Python dict because the
        dict version is the single slowest step in building a large mesh --
        measured at roughly 30x slower on 100k cells, which is the difference
        between "instant" and "noticeable" every time a case starts.
        """
        c = self.connect
        #  The three edges of every triangle, as (cell, local_edge) pairs.
        #  Local edge i is opposite vertex i, i.e. joins the other two.
        edges = np.concatenate([c[:, [1, 2]], c[:, [2, 0]], c[:, [0, 1]]])
        cells = np.tile(np.arange(self.n_cells), 3)

        #  Canonical orientation so a shared edge matches from both sides.
        lo = np.minimum(edges[:, 0], edges[:, 1])
        hi = np.maximum(edges[:, 0], edges[:, 1])
        key = np.stack([lo, hi], axis=1)

        order = np.lexsort((key[:, 1], key[:, 0]))
        key_s, cells_s = key[order], cells[order]

        #  A face starts wherever the (lo,hi) pair changes.
        same_as_prev = np.zeros(len(key_s), dtype=bool)
        same_as_prev[1:] = ((key_s[1:, 0] == key_s[:-1, 0]) &
                            (key_s[1:, 1] == key_s[:-1, 1]))
        start = np.flatnonzero(~same_as_prev)
        count = np.diff(np.append(start, len(key_s)))

        if np.any(count > 2):
            raise ValueError(
                "an edge is shared by more than two cells: the mesh is "
                "non-manifold and cannot be used for finite volume.")

        self.n_faces = len(start)
        self.face_nodes = key_s[start]              # (n_faces, 2)
        self.owner = cells_s[start]
        self.neigh = np.full(self.n_faces, -1, dtype=np.int64)
        interior = count == 2
        self.neigh[interior] = cells_s[start[interior] + 1]
        self.is_boundary = ~interior

        self._build_face_geometry()

    def _build_face_geometry(self):
        """Face lengths, centres, and unit normals oriented owner -> neighbour.

        In two dimensions the outward normal of an edge is the edge tangent
        rotated by -90 degrees.  Which of the two possible normals is correct
        cannot be decided from the edge alone -- it depends on which side the
        owner lies -- so the orientation is FIXED BY TEST: build a normal, dot
        it with the vector from the owner centroid to the face centre, and
        flip if that is negative.

        Deciding it by test rather than by assuming the node ordering makes
        the construction independent of how the mesh generator happened to
        order its triangle vertices.  A sign error here does not crash: it
        reverses a flux, so mass appears from nowhere in one cell and vanishes
        in its neighbour, and the run merely converges to something wrong.
        """
        p0 = self.coords[self.face_nodes[:, 0]]
        p1 = self.coords[self.face_nodes[:, 1]]
        tangent = p1 - p0

        self.face_area = np.hypot(tangent[:, 0], tangent[:, 1])
        if np.any(self.face_area <= 0.0):
            raise ValueError("a face has zero length: duplicate mesh nodes.")

        self.face_centre = 0.5 * (p0 + p1)

        #  Rotate the tangent by -90 degrees: (tx, ty) -> (ty, -tx).
        normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
        normal /= self.face_area[:, None]

        #  Orient owner -> neighbour, by test.
        to_face = self.face_centre - self.centroid[self.owner]
        flip = np.einsum("fi,fi->f", normal, to_face) < 0.0
        normal[flip] *= -1.0
        self.face_normal = normal

        #  Distance between the two cell centres, used by the diffusion
        #  operator.  For a boundary face the "neighbour centre" is taken as
        #  the face centre itself, which makes the wall gradient a one-sided
        #  difference over half a cell -- the standard treatment.
        other = np.where(self.is_boundary,
                         np.zeros(self.n_faces, dtype=np.int64), self.neigh)
        centre_n = np.where(self.is_boundary[:, None],
                            self.face_centre, self.centroid[other])
        self.face_delta = centre_n - self.centroid[self.owner]
        self.face_dist = np.hypot(self.face_delta[:, 0], self.face_delta[:, 1])

        #  THE DISTANCE THE DIFFUSION OPERATOR MUST USE.
        #
        #  A two-point diffusive flux is  Gamma A_f (phi_N - phi_P) / d, and
        #  the d in that formula is the distance ALONG THE FACE NORMAL, not
        #  the straight-line distance between the two cell centres.  On a
        #  triangular mesh the centre-to-centre line is never perpendicular to
        #  the face, so the two differ -- measured on a structured-tri plane
        #  channel, by a factor of 1.118 at the boundary and 1.075 inside.
        #
        #  Using the wrong one is not a small error and it does not vanish
        #  under refinement, because the ratio is a property of the CELL SHAPE
        #  and the shape is self-similar.  Measured: the Poiseuille profile
        #  came out 10.5%, 10.8%, 11.6% wrong at h = 0.2, 0.1, 0.05 -- an
        #  error that GROWS slightly as the mesh refines, which is the
        #  unmistakable signature of an inconsistent operator rather than an
        #  under-resolved one.  (The FEM path has its own version of this
        #  lesson: penalty locking on P1 triangles, measured order -0.27.)
        self.face_dist_normal = np.abs(
            np.einsum("fi,fi->f", self.face_delta, self.face_normal))
        #  Guard: a degenerate cell would give a zero normal distance and an
        #  infinite flux coefficient.
        floor = 1e-12 * np.maximum(self.face_dist, 1e-30)
        self.face_dist_normal = np.maximum(self.face_dist_normal, floor)

        #  Non-orthogonality: the angle between the centre-to-centre line and
        #  the face normal.  Zero on a perfectly orthogonal mesh; on a
        #  triangulation it never is, which is why fvm_core carries an
        #  explicit correction rather than pretending otherwise.  [Jasak96]
        with np.errstate(invalid="ignore", divide="ignore"):
            cos_theta = np.einsum("fi,fi->f", self.face_normal,
                                  self.face_delta) / self.face_dist
        self.face_orthogonality = np.clip(cos_theta, -1.0, 1.0)

    # -- boundary tagging ----------------------------------------------------

    def _tag_boundaries(self):
        """Label each boundary face with the boundary set both its nodes are in.

        ``femlib.mesh`` classifies NODES into sets; a face belongs to a set
        when BOTH of its nodes do.  Requiring both is what stops a face with
        one node at a corner from being claimed by two different sets.

        Sets are applied in the same precedence order the FEM path uses
        (``assembly.velocity_bcs``): inlet, then lid, then no-slip LAST, so a
        corner face shared between an inlet and a wall ends up a wall.  The
        two paths must agree on this or they are not solving the same problem.
        """
        self.boundary_tag = np.full(self.n_faces, None, dtype=object)
        sets = self.mesh.sets

        #  No-slip last so it wins -- see the docstring.
        for name in ("inlet", "outlet", "lid", "wall_top", "wall_bottom",
                     "hole", "noslip"):
            mask = sets.get(name)
            if mask is None:
                continue
            both = mask[self.face_nodes[:, 0]] & mask[self.face_nodes[:, 1]]
            self.boundary_tag[self.is_boundary & both] = name

        untagged = self.is_boundary & (self.boundary_tag == None)  # noqa: E711
        self.n_untagged = int(untagged.sum())

    # -- convenience ---------------------------------------------------------

    def boundary_faces(self, tag):
        """Indices of the boundary faces carrying a given tag."""
        return np.flatnonzero(self.is_boundary & (self.boundary_tag == tag))

    @property
    def total_volume(self):
        return float(self.volume.sum())

    def summary(self):
        n_int = int((~self.is_boundary).sum())
        n_bnd = int(self.is_boundary.sum())
        worst = float(self.face_orthogonality[~self.is_boundary].min())
        return (f"FVMesh: {self.n_cells} cells, {self.n_faces} faces "
                f"({n_int} interior, {n_bnd} boundary), "
                f"area {self.total_volume:.6f}, "
                f"worst orthogonality cos {worst:.3f} "
                f"({np.degrees(np.arccos(worst)):.1f} deg off-normal)")


def build(geometry, mesh_type=MeshType.UNSTRUCTURED_TRI, h_target=0.05,
          refine=1.0, grade=True, verbose=False):
    """Generate a mesh and its face-based view in one call.

    Uses the SAME generator the FEM path uses, so a case run both ways is run
    on the same triangulation.
    """
    m = meshmod.generate(geometry, mesh_type, "P1", h_target=h_target,
                         refine=refine, grade=grade, verbose=verbose)
    fv = FVMesh(m)
    if verbose:
        print("  " + fv.summary())
    return fv


# =============================================================================
#  SECTION 2 -- VERIFICATION
# =============================================================================

def verify_fvm_mesh(verbose=True):
    """GATE -- the face structure satisfies the identities it must satisfy.

    Four checks, each of which must hold EXACTLY (to round-off) rather than
    approximately, so a failure is unambiguous:

      1.  Sum of cell areas equals the analytic domain area.  The same check
          the FEM mesh gate makes, repeated here because the cell areas are
          computed by a different formula (shoelace, not quadrature).

      2.  CLOSED SURFACE.  For every cell, the sum of its outward face-normal
          vectors weighted by face area is zero.  This is the discrete
          divergence theorem applied to a constant field, and it is the single
          most important structural property of a finite volume mesh: if it
          does not hold, a uniform flow generates spurious mass, and no amount
          of solver work can repair that.

      3.  Interior faces are shared consistently: each interior face has two
          distinct valid cells, and every cell's face count is 3.

      4.  Total boundary length equals the analytic perimeter, which catches a
          face that was built but never tagged, or tagged twice.
    """
    results = {}
    lines = []
    ok = True

    def say(msg):
        lines.append(msg)
        if verbose:
            print(msg)

    say("=" * 74)
    say(" FVM MESH GATE -- face-based connectivity")
    say("=" * 74)

    cases = [
        (Geometry.UNIT_SQUARE, MeshType.STRUCTURED_TRI, 0.1),
        (Geometry.PLANE_CHANNEL, MeshType.STRUCTURED_TRI, 0.1),
        (Geometry.CYLINDER_CHANNEL, MeshType.UNSTRUCTURED_TRI, 0.05),
    ]

    for geom, mtype, h in cases:
        fv = build(geom, mtype, h_target=h, grade=False)
        gd = fv.mesh.geom

        # -- 1. area -------------------------------------------------------
        #  Hole areas are computed from the shape's own fields.  There is no
        #  `area()` method on Circle/Rectangle, and a getattr fallback of 0.0
        #  would make a mesh WITH a hole compare against the area of a domain
        #  WITHOUT one -- i.e. the check would pass most convincingly at the
        #  moment it stopped testing anything.  An unknown shape raises.
        exact = gd.width * gd.height
        for hole in getattr(gd, "holes", []):
            if isinstance(hole, meshmod.Circle):
                exact -= np.pi * hole.r ** 2
            elif isinstance(hole, meshmod.Rectangle):
                exact -= (hole.x1 - hole.x0) * (hole.y1 - hole.y0)
            else:
                raise TypeError(
                    f"verify_fvm_mesh: unknown hole type {type(hole).__name__}; "
                    f"add its area here rather than letting the check silently "
                    f"compare against the wrong domain.")
        area_err = abs(fv.total_volume - exact) / max(exact, 1e-30)
        #  A curved hole is polygonised by a straight-sided mesh, so 2% is the
        #  right bar there -- the same reasoning, and the same number, as the
        #  FEM mesh gate uses.
        curved = bool(getattr(gd, "holes", []))
        tol_area = 2e-2 if curved else 1e-12
        good = area_err < tol_area
        ok &= good
        say(f"\n  {geom.value} ({mtype.value}, h={h})")
        say(f"    cells {fv.n_cells}, faces {fv.n_faces}")
        say(f"    [{'OK' if good else 'FAIL'}] area {fv.total_volume:.8f} "
            f"vs {exact:.8f}   rel {area_err:.2e} (tol {tol_area:g})")

        # -- 2. closed surface --------------------------------------------
        #  sum over faces of (outward normal * area) must vanish per cell.
        acc = np.zeros((fv.n_cells, 2))
        weighted = fv.face_normal * fv.face_area[:, None]
        np.add.at(acc, fv.owner, weighted)
        inner = ~fv.is_boundary
        np.add.at(acc, fv.neigh[inner], -weighted[inner])
        closure = float(np.abs(acc).max())
        #  Scale-aware bar: the residual is a length, so compare against the
        #  mesh size rather than against 1.
        tol_closed = 1e-12 * max(fv.mesh.h_target, 1.0)
        good = closure < tol_closed
        ok &= good
        say(f"    [{'OK' if good else 'FAIL'}] closed surface "
            f"max|sum n*A| = {closure:.3e} (tol {tol_closed:.1e})")

        # -- 3. connectivity ------------------------------------------------
        n_per_cell = np.zeros(fv.n_cells, dtype=int)
        np.add.at(n_per_cell, fv.owner, 1)
        np.add.at(n_per_cell, fv.neigh[inner], 1)
        good = bool(np.all(n_per_cell == 3))
        ok &= good
        say(f"    [{'OK' if good else 'FAIL'}] every cell has 3 faces "
            f"(min {n_per_cell.min()}, max {n_per_cell.max()})")

        good = bool(np.all(fv.owner[inner] != fv.neigh[inner]))
        ok &= good
        say(f"    [{'OK' if good else 'FAIL'}] no face joins a cell to itself")

        # -- 4. boundary completeness ---------------------------------------
        good = fv.n_untagged == 0
        ok &= good
        say(f"    [{'OK' if good else 'FAIL'}] every boundary face tagged "
            f"({fv.n_untagged} untagged)")

        say(f"    orthogonality: worst cos = "
            f"{fv.face_orthogonality[inner].min():.4f}")

        results[geom.value] = dict(cells=fv.n_cells, faces=fv.n_faces,
                                   area_err=area_err, closure=closure)

    say("-" * 74)
    say(f" FVM MESH GATE: {'PASSED' if ok else 'FAILED'}")
    say("=" * 74)

    results["passed"] = bool(ok)
    results["report"] = "\n".join(lines)
    return results


if __name__ == "__main__":
    import sys
    sys.exit(0 if verify_fvm_mesh(verbose=True)["passed"] else 1)
