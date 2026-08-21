# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.physics.cutfem -- CUT-CELL QUADRATURE AND AN ENRICHED PRESSURE SPACE
================================================================================

THE DEFECT THIS EXISTS TO CLOSE, AND HOW IT WAS ESTABLISHED
-----------------------------------------------------------
``physics.surface_tension`` replaced the curvature-based surface force with the
Laplace-Beltrami form, and the measurement was unambiguous in both directions:

    Young-Laplace dp error      LB 0.46 / 0.17 / 0.07 %  at h = 0.05 / 0.03 / 0.02
                               CSF 5.52 / 1.87 / 0.65 %
    spurious current            LB 5.3e-02 ... 2.3e-02
                               CSF (balanced) 5.4e-03 ... 1.2e-03

So LB removed the curvature error -- it computes no curvature -- and made the
force-balance error 5-10x WORSE.  The diagnosis recorded there is that the two
facts have one cause: LB puts the force on a LINE that cuts element interiors,
and a continuous P1 pressure cannot be discontinuous inside an element, so the
force cannot be balanced there.  CSF spreads the same force over a band of width
epsilon, which a P1 pressure can partly represent -- it is less accurate about the
curvature and better placed to be balanced.

That diagnosis makes a prediction, and this module exists to test it: give the
pressure space the ability to jump across the interface and the spurious current
should collapse, WITHOUT touching the force at all.

WHAT THE EXACT SOLUTION LOOKS LIKE, WHICH IS WHY THIS SHOULD WORK
-----------------------------------------------------------------
For a static drop the exact solution is ``u = 0`` with

    p = p_outside + sigma * kappa * H(inside)

i.e. piecewise CONSTANT with a single jump of ``sigma/R`` across the interface.
Away from the interface a P1 space represents a constant exactly.  The ONLY thing
it cannot represent is the jump inside the cut elements.  So one extra degree of
freedom per cut element, whose basis function is the indicator of that element's
inside part, is not an approximation of the missing function -- it is exactly the
missing function.  The prediction is therefore not "smaller" but "at the solver
tolerance", which is a much sharper thing to be wrong about.

THE ENRICHMENT, CONCRETELY
--------------------------
    p_h(x) = sum_a N_a(x) p_a  +  sum_{a in enriched} N_a(x) (H(x) - H_a) c_a ,
    H(x) = 1 where phi(x) >= level, else 0,     H_a = H at node a

The enriched set is the pressure nodes of cut elements.  The factor ``H - H_a``
vanishes identically on any element that is wholly on one side, so the extra
unknowns are supported on cut elements only -- O(1/h) of them against O(1/h^2)
existing ones -- and the enrichment vanishes at every node, leaving the
unenriched nodal interpolation untouched.

The element-constant alternative ``chi_e = 1 on the inside part of element e``
is the obvious first choice and it is NOT what this module uses.  Section 2 works
through why: it cannot represent the jump when a cut element shares a node with an
interior element, which happens on every mesh.  What is used instead is the
SHIFTED NODAL enrichment ``psi_a = N_a (H - H_a)`` of [Ausas10], on the pressure
nodes of cut elements -- the Heaviside-enriched (XFEM / CutFEM) space of
[GrossReusken11] in the form that vanishes at the nodes.

WHAT THE MEASUREMENT SAID, AND HOW IT CORRECTS THE DIAGNOSIS ABOVE
-----------------------------------------------------------------
    h        max|u| plain -> enriched        dp error plain -> enriched
    0.05     5.30e-02 -> 1.78e-02  (3.0x)    1.58 % -> 0.01 %
    0.04     3.15e-02 -> 2.41e-02  (1.3x)    1.06 % -> 0.10 %
    0.03     3.52e-02 -> 2.13e-02  (1.7x)    0.69 % -> 0.11 %

The pressure improves by about an order of magnitude.  The current improves by
1.3-3x, NOT to the solver tolerance.  The prediction was therefore wrong, and the
reason corrects the diagnosis recorded in ``surface_tension``: the residual
current is not purely a pressure-representation defect.  The Laplace-Beltrami
force is the EXACT force for the reconstructed POLYGON, and a polygon under
surface tension is genuinely trying to become a circle -- that motion is physical,
and no pressure field can balance it.  Enriching the pressure removes the part
that WAS a representation defect, which is why dp improves by 10x while the
current does not.  Closing the rest needs a higher-order interface
reconstruction, not a richer pressure space.

WHY THE QUADRATURE COMES FIRST AND IS GATED ON ITS OWN
------------------------------------------------------
Every enriched operator here is an integral over the CUT PART of an element, and
none of them can be right if that integration is wrong.  The project's recurring
lesson applies exactly: verify the operator before the algorithm.  So
``cut_quadrature`` is verified against two independent exact statements -- the
summed inside area equals the sharp area that ``levelset.interface_geometry``
reconstructs from the SAME contour, and the inside plus outside weights recover
the full element area -- before any pressure block is assembled.

References
----------
[GrossReusken11]  extended (XFEM) pressure spaces for two-phase FEM, and the
                  reason a standard space leaves a spurious current
[Ausas10]         enrichment for discontinuous pressure across an interface
[Burman15]        CutFEM: unfitted interfaces, and conditioning of cut elements
[Fedkiw99]        the ghost-fluid alternative, for contrast
[Bansch01]        the Laplace-Beltrami force this is built to balance

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np
import scipy.sparse as sp

from ..fem import elements as el
from . import levelset as ls


# =============================================================================
#  SECTION 1 -- QUADRATURE OVER THE CUT PART OF AN ELEMENT
# =============================================================================

#  Three-point triangle rule, degree 2, in barycentric form.  Enough for the
#  integrands here: the enriched divergence block integrates grad(N) over a
#  sub-polygon, and for P2 velocity grad(N) is linear, so a degree-2 rule is
#  exact on each sub-triangle of the fan.
_TRI3_BARY = np.array([[2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
                       [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
                       [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0]])
_TRI3_W = np.full(3, 1.0 / 3.0)


def _clip_polygon_ref(ref_tri, f):
    """Vertices of ``{f >= 0}`` inside a reference triangle, in order.

    ``ref_tri`` is (3, 2) reference coordinates, ``f`` the field minus the level
    at those three vertices.  Returns an (n, 2) array of polygon vertices, walking
    the edges in order exactly as ``levelset._clip_triangle`` does -- the SAME
    convention, including ``f >= 0`` for a vertex on the level, so the two
    reconstructions cannot disagree about which side a node is on.
    """
    out = []
    for i in range(3):
        j = (i + 1) % 3
        fi, fj = f[i], f[j]
        if fi >= 0.0:
            out.append(ref_tri[i])
        if (fi < 0.0) != (fj < 0.0):
            t = fi / (fi - fj)
            out.append(ref_tri[i] + t * (ref_tri[j] - ref_tri[i]))
    return np.asarray(out, dtype=float).reshape(len(out), 2)


def _fan_quadrature(poly):
    """Quadrature over a convex polygon by fanning from its first vertex.

    Returns ``(points, weights)`` in the same coordinates as ``poly``, with
    weights summing to the polygon's AREA.  A convex polygon is guaranteed here:
    it is the intersection of a triangle with a half-plane, which is convex, so
    the fan cannot produce an inverted sub-triangle.  Stated because a fan on a
    non-convex polygon silently gives signed areas that cancel.
    """
    n = poly.shape[0]
    if n < 3:
        return np.zeros((0, 2)), np.zeros(0)
    pts, wts = [], []
    for k in range(1, n - 1):
        tri = np.array([poly[0], poly[k], poly[k + 1]])
        #  Signed area; the fan of a convex polygon walked in order is
        #  consistently oriented, so a negative value means the caller handed in
        #  a non-convex or misordered polygon.
        area2 = ((tri[1, 0] - tri[0, 0]) * (tri[2, 1] - tri[0, 1])
                 - (tri[2, 0] - tri[0, 0]) * (tri[1, 1] - tri[0, 1]))
        area = 0.5 * area2
        if area <= 0.0:
            continue
        for q in range(_TRI3_BARY.shape[0]):
            pts.append(_TRI3_BARY[q] @ tri)
            wts.append(_TRI3_W[q] * area)
    if not pts:
        return np.zeros((0, 2)), np.zeros(0)
    return np.asarray(pts), np.asarray(wts)


def cut_quadrature(mesh, maps, phi, level=0.5, side="inside"):
    """Quadrature over the ``side`` part of every element, in REFERENCE coords.

    Returns ``dict(elem, ref, wref, cut)``:

        elem  (n_q,)      owning element of each point
        ref   (n_q, 2)    the point in that element's reference coordinates
        wref  (n_q,)      REFERENCE-area weight; multiply by detJ at the point to
                          integrate over physical area
        cut   (Ne,) bool  which elements the interface passes through

    Reference coordinates, not physical, for the same reason
    ``surface_tension.interface_segments`` carries them: the clipping is affine in
    reference space, so the sub-polygon vertices follow exactly, and evaluating a
    basis function at a physical point would otherwise mean inverting the
    isoparametric map per point.

    THE WEIGHT IS A REFERENCE AREA AND detJ IS APPLIED BY THE CALLER.  Folding
    detJ in here would be convenient and wrong for a curved element, where detJ
    varies over the sub-polygon; keeping them separate lets the caller evaluate it
    at each point, which is what the assembly below does.

    UNCUT ELEMENTS ARE INCLUDED, whole or not at all, so a caller integrating over
    "inside" gets the enclosed region and not just its boundary layer. That is
    what makes the area check in the gate a check on the WHOLE reconstruction
    rather than only on the cut cells.
    """
    conn = mesh.connect
    etype = maps.vel_etype
    ref_nodes = np.asarray(etype.ref_nodes, dtype=float)
    sgn = 1.0 if side == "inside" else -1.0
    f_all = sgn * (phi[conn] - level)

    #  A full-element rule for the uncut ones: no clipping needed, and using the
    #  element's own default rule keeps those integrals identical to what every
    #  other operator in the project computes on them.
    pts_full, wts_full = etype.default_rule("full")

    elem, ref, wref = [], [], []
    cut = np.zeros(conn.shape[0], dtype=bool)
    for e in range(conn.shape[0]):
        fe = f_all[e]
        vals = fe[:etype.n_vertices]
        if np.all(vals > 0.0) and np.all(fe > 0.0):
            #  Wholly on this side: the element's own rule, unclipped.
            for q in range(pts_full.shape[0]):
                elem.append(e)
                ref.append(pts_full[q])
                wref.append(wts_full[q])
            continue
        if np.all(fe <= 0.0):
            continue                          # wholly on the other side
        cut[e] = True
        for tri in ls._P2_SUBTRIS:
            idx = list(tri)
            poly = _clip_polygon_ref(ref_nodes[idx], fe[idx])
            p, w = _fan_quadrature(poly)
            for q in range(p.shape[0]):
                elem.append(e)
                ref.append(p[q])
                wref.append(w[q])

    n = len(elem)
    return dict(elem=np.asarray(elem, dtype=np.int64),
                ref=np.asarray(ref, dtype=float).reshape(n, 2),
                wref=np.asarray(wref, dtype=float),
                cut=cut)


def integrate_cut(mesh, maps, quad, fn=None):
    """Integrate ``fn(x, y)`` (default 1) over the region ``quad`` describes.

    The physical measure is ``wref * detJ(ref)``, assembled here rather than in
    ``cut_quadrature`` so that a curved element's varying ``detJ`` is evaluated at
    each point.  Used by the gate to check the reconstructed area against the
    independently-computed sharp area.
    """
    etype = maps.vel_etype
    xy = mesh.element_coords()
    total = 0.0
    for k in range(quad["elem"].size):
        e = quad["elem"][k]
        r, s = quad["ref"][k]
        dNr = np.asarray(etype.shape_grad(r, s), dtype=float)
        J = np.einsum("ai,aj->ij", dNr, xy[e])
        detJ = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        w = quad["wref"][k] * detJ
        if fn is None:
            total += w
        else:
            N = np.asarray(etype.shape(r, s), dtype=float).ravel()
            x, y = N @ xy[e]
            total += w * fn(x, y)
    return float(total)


# =============================================================================
#  SECTION 2 -- THE ENRICHED PRESSURE SPACE
# =============================================================================
#  WHY THE SHIFTED NODAL FORM AND NOT ONE CONSTANT PER CUT ELEMENT.
#
#  The element-constant enrichment  chi_e = 1 on the inside part of element e  is
#  the obvious first choice and it is NOT sufficient.  Work through the static
#  drop, whose exact pressure is  p_out + dp * H:
#
#    within a cut element e, the P1 part must equal p_out on the OUTSIDE
#    sub-region.  A linear function equal to a constant on a two-dimensional
#    sub-region is that constant everywhere on e, so EVERY node of e must carry
#    p_a = p_out.  But a node of e that also belongs to an uncut interior element
#    must carry p_out + dp there.  Contradiction, unless no cut element shares a
#    node with an interior one -- which is false on any mesh.
#
#  The shifted nodal enrichment has no such conflict:
#
#      psi_a(x) = N_a(x) * (H(x) - H_a),      H_a = H at node a
#
#  It vanishes at every node (so the nodal interpolation of the unenriched part is
#  untouched), it is discontinuous across the interface, and it is EXACT for a
#  constant jump: setting p_a = p_out + dp*H_a and a_a = dp gives
#
#      sum_a N_a p_a + sum_a N_a (H - H_a) dp  =  p_out + dp*H
#
#  identically, because within a cut element every node is enriched so
#  sum_enriched N_a = 1 there.  That is the algebra behind gate 3's prediction of
#  a spurious current AT THE SOLVER TOLERANCE rather than merely smaller.
#
#  ONLY CUT ELEMENTS CONTRIBUTE, and it is worth checking rather than assuming:
#  for any element E containing node a, if E is wholly inside then all of its
#  nodes are inside, so H_a = 1 = H and the factor vanishes; wholly outside gives
#  H_a = 0 = H likewise.  So an enriched node's support is effectively its cut
#  elements only, and the integration below visits nothing else.
# -----------------------------------------------------------------------------

def _support_measure(mesh, maps, qin, qout, cut):
    """Per-pressure-node measure of the enrichment's usable support.

    For node ``a`` this is ``min(inside, outside)`` area of the cut elements
    touching it, weighted by the nodal basis.  It is the quantity that decides
    whether an enrichment degree of freedom is well posed.

    WHY IT IS NEEDED: THE SMALL-CUT PROBLEM.  A node whose cut elements are sliced
    so that almost all of their area lies on ONE side has an enrichment function
    with almost no support -- ``psi_a = N_a (H - H_a)`` is nonzero only where
    ``H != H_a``, so a sliver on the far side is all it has.  Its row in the
    augmented system is then nearly zero, and the saddle system is singular or
    arbitrarily ill-conditioned depending on where the interface happens to fall.

    MEASURED before this guard existed: at h = 0.05 the static drop returned NaN
    outright, while h = 0.04 and h = 0.03 solved cleanly.  A method whose failure
    depends on where the interface lands relative to the mesh is not usable, and
    the failure is not a bug in the enrichment -- it is the known conditioning
    property of unfitted interfaces [Burman15].  The standard remedies are a ghost
    penalty term or dropping the offending degrees of freedom; the second is taken
    here because it needs no new parameter beyond a threshold and cannot change
    the answer where the support is healthy.
    """
    p_conn = maps.p_conn
    etype = maps.vel_etype
    p_et = maps.p_etype
    npn = maps.n_p_nodes_per_elem
    xy = mesh.element_coords()
    acc = np.zeros((maps.n_p_nodes, 2))
    for side, q in enumerate((qin, qout)):
        keep = cut[q["elem"]]
        for k in np.flatnonzero(keep):
            e = int(q["elem"][k])
            r, s = q["ref"][k]
            dNv = np.asarray(etype.shape_grad(r, s), dtype=float)
            J = np.einsum("ai,aj->ij", dNv, xy[e])
            det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
            Np = np.asarray(p_et.shape(r, s), dtype=float).ravel()[:npn]
            w = q["wref"][k] * det
            for a_loc in range(npn):
                acc[int(p_conn[e, a_loc]), side] += w * max(Np[a_loc], 0.0)
    return acc.min(axis=1), acc.sum(axis=1)


def enrichment_blocks(mesh, maps, phi, level=0.5, min_support=1e-3):
    """Shifted-Heaviside pressure enrichment coupling to velocity.

    Returns ``dict(G, nodes, cut, n_enr)``:

        G      sparse (n_enr, n_vel_dofs)
        nodes  (n_enr,) the PRESSURE nodes carrying an enrichment
        cut    (Ne,) bool
        n_enr  int

    ``G`` follows ``assembly.gradient_matrix``'s convention exactly --

        G_(a)(bi) = - INT psi_a  dN_b/dx_i  dOmega

    -- so it appends rows to the same ``pv`` block and its transpose appends
    columns to ``vp``.  Matching that sign is not cosmetic: the mixed system's
    off-diagonal blocks are transposes of each other, and an enrichment assembled
    with the opposite sign would make the augmented system non-symmetric while
    still being solvable, which is the kind of error that produces a plausible
    field.
    """
    p_et = maps.p_etype
    if p_et is None:
        raise ValueError("the enriched pressure space needs a pressure element")
    v_et = maps.vel_etype
    npn = maps.n_p_nodes_per_elem
    nvn = v_et.n_nodes
    xy = mesh.element_coords()

    qin = cut_quadrature(mesh, maps, phi, level, side="inside")
    qout = cut_quadrature(mesh, maps, phi, level, side="outside")
    cut = qin["cut"] | qout["cut"]

    #  Enriched nodes: the pressure nodes of cut elements, MINUS those whose
    #  enrichment has too little support to be well posed. See _support_measure.
    p_conn = maps.p_conn
    enr_mask = np.zeros(maps.n_p_nodes, dtype=bool)
    enr_mask[np.unique(p_conn[cut])] = True
    small, total = _support_measure(mesh, maps, qin, qout, cut)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(total > 0.0, small / np.maximum(total, 1e-300), 0.0)
    dropped = enr_mask & (frac < min_support)
    enr_mask &= ~dropped
    nodes = np.flatnonzero(enr_mask)
    idx_of = -np.ones(maps.n_p_nodes, dtype=np.int64)
    idx_of[nodes] = np.arange(nodes.size)

    #  H at the pressure nodes. The SAME >= convention as the clipping, so a node
    #  exactly on the level is treated as inside by both and the shift is
    #  consistent with the region the quadrature integrates.
    H_node = (phi[:maps.n_p_nodes] - level >= 0.0).astype(float)

    rows, cols, vals = [], [], []
    for q, Hval in ((qin, 1.0), (qout, 0.0)):
        keep = cut[q["elem"]]
        for k in np.flatnonzero(keep):
            e = int(q["elem"][k])
            r, s = q["ref"][k]
            dNv = np.asarray(v_et.shape_grad(r, s), dtype=float)
            J = np.einsum("ai,aj->ij", dNv, xy[e])
            det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
            if det <= 0.0:
                raise FloatingPointError(
                    f"element {e} has detJ = {det:.3e} at a cut quadrature "
                    f"point; the element is inverted or degenerate.")
            Jinv = np.array([[J[1, 1], -J[0, 1]],
                             [-J[1, 0], J[0, 0]]]) / det
            #  grad_x N = J^{-T} grad_ref N -- the same contraction as
            #  el.push_forward. The transpose here is the one that cost a factor
            #  of exactly 2 in surface_tension._segment_basis.
            gN = np.einsum("ji,ai->aj", Jinv, dNv)          # (nvn, 2)
            Np = np.asarray(p_et.shape(r, s), dtype=float).ravel()[:npn]
            w = q["wref"][k] * det

            for a_loc in range(npn):
                a_glob = int(p_conn[e, a_loc])
                ia = idx_of[a_glob]
                if ia < 0:
                    continue
                shift = Hval - H_node[a_glob]
                if shift == 0.0:
                    continue
                coef = -w * Np[a_loc] * shift
                for i in range(2):
                    for b in range(nvn):
                        vdof = 2 * mesh.connect[e, b] + i
                        rows.append(ia)
                        cols.append(vdof)
                        vals.append(coef * gN[b, i])

    G = sp.coo_matrix((np.asarray(vals), (np.asarray(rows), np.asarray(cols))),
                      shape=(nodes.size, maps.n_vel_dofs)).tocsr()
    #  A row that is numerically zero would make the augmented system singular
    #  regardless of the support threshold, so it is checked rather than trusted:
    #  the threshold is a heuristic on GEOMETRY, this is a statement about the
    #  ALGEBRA that actually reached the solver.
    rownorm = np.asarray(np.abs(G).sum(axis=1)).ravel()
    scale = float(rownorm.max()) if rownorm.size else 0.0
    if scale > 0.0 and rownorm.min() < 1e-12 * scale:
        bad = int(np.argmin(rownorm))
        raise FloatingPointError(
            f"enrichment row {bad} (pressure node {nodes[bad]}) has norm "
            f"{rownorm.min():.3e} against a maximum of {scale:.3e}. The "
            f"augmented saddle system would be singular. Raise min_support "
            f"(currently {min_support:g}) -- this is the small-cut problem, not "
            f"a bug in the assembly.")
    return dict(G=G, nodes=nodes, cut=cut, n_enr=int(nodes.size),
                n_dropped=int(dropped.sum()), support_frac=frac)


def augment_system(A, F, enr, n_dofs):
    """Append the enrichment rows and columns to a mixed system.

        [ A    G^T ] [x]   [F]
        [ G    0   ] [c] = [0]

    The zero block is not a modelling choice: the enrichment is a PRESSURE degree
    of freedom, and the pressure-pressure block of a mixed formulation is zero.
    For a stabilised formulation it is not, and this function would need the
    corresponding stabilisation of the enriched rows -- which is why it raises
    rather than silently appending zeros in that case.  A PSPG term omitted for
    the enriched unknowns only would stabilise part of the pressure space and not
    the rest.
    """
    G = enr["G"]
    n_enr = enr["n_enr"]
    if n_enr == 0:
        return A, F
    #  G couples to velocity dofs only; pad to the full width.
    pad = sp.csr_matrix((n_enr, n_dofs - G.shape[1]))
    Gf = sp.hstack([G, pad], format="csr")
    top = sp.hstack([A, Gf.T], format="csr")
    bot = sp.hstack([Gf, sp.csr_matrix((n_enr, n_enr))], format="csr")
    Aa = sp.vstack([top, bot], format="csr")
    Fa = np.concatenate([F, np.zeros(n_enr)])
    return Aa, Fa


def evaluate_enriched(mesh, maps, phi, p_nodal, c_enr, nodes, level=0.5,
                      quad=None, side_value=1.0):
    """Evaluate the enriched pressure at every point of a cut quadrature.

    Returns ``(values, elems)``.  Used by the gate to check that the space
    represents a CONSTANT JUMP exactly -- the property the whole construction rests
    on, and one that can be checked without solving anything:

        p_a = dp * H_a  and  c_a = dp   must give   p_h(x) = dp * H(x)

    identically.  If that fails, no amount of solver behaviour is informative,
    because the space cannot hold the exact answer in the first place.
    """
    p_et = maps.p_etype
    npn = maps.n_p_nodes_per_elem
    idx_of = -np.ones(maps.n_p_nodes, dtype=np.int64)
    idx_of[nodes] = np.arange(nodes.size)
    H_node = (phi[:maps.n_p_nodes] - level >= 0.0).astype(float)

    out = np.empty(quad["elem"].size)
    for k in range(quad["elem"].size):
        e = int(quad["elem"][k])
        r, s = quad["ref"][k]
        Np = np.asarray(p_et.shape(r, s), dtype=float).ravel()[:npn]
        val = 0.0
        for a_loc in range(npn):
            a = int(maps.p_conn[e, a_loc])
            val += Np[a_loc] * p_nodal[a]
            ia = idx_of[a]
            if ia >= 0:
                val += Np[a_loc] * (side_value - H_node[a]) * c_enr[ia]
        out[k] = val
    return out, quad["elem"]


# =============================================================================
#  SECTION 3 -- THE GATE
# =============================================================================

def _drop_case(h, R=0.25, eps_factor=0.5, sigma=24.5):
    from ..fem import assembly as asm
    from ..fem import mesh as meshmod
    from ..config import Geometry, MeshType
    mesh = meshmod.generate(Geometry.BUBBLE_CHANNEL, MeshType.STRUCTURED_TRI,
                            "P2", h_target=h, grade=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
    eps = eps_factor * mesh.h_target
    material = ls.TwoPhase(rho1=1000.0, rho2=1000.0, mu1=10.0, mu2=10.0,
                           sigma=sigma, eps=eps, gravity=(0.0, 0.0))
    phi = ls.initial_circle(mesh, 0.5, 0.5, R, eps)
    on = (mesh.sets["noslip"] | mesh.sets["wall_top"]
          | mesh.sets["wall_bottom"])
    nd = np.where(on)[0]
    dofs = np.concatenate([2 * nd, 2 * nd + 1])
    o = np.argsort(dofs)
    bc = asm.DirichletBC(dofs[o], np.zeros(dofs.size), maps.n_dofs)
    return mesh, maps, phi, material, bc, eps


def _static_drop(mesh, maps, phi, material, bc, enrich, n_pass=6,
                 min_support=1e-3):
    """Steady Stokes with the Laplace-Beltrami force; returns (max|u|, dp, enr)."""
    import scipy.sparse.linalg as spla
    from ..config import Formulation
    from ..fem import solver as slv
    from . import surface_tension as st

    R = 0.25
    f_st, _, _ = st.laplace_beltrami(mesh, maps, phi, material.sigma)
    load = np.zeros(maps.n_dofs)
    load[:maps.n_vel_dofs] = f_st
    rho_f, mu_f = ls.gauss_properties(mesh, maps, phi, material, "full")
    enr = (enrichment_blocks(mesh, maps, phi, min_support=min_support)
           if enrich else None)

    u = np.zeros(maps.n_dofs)
    for _ in range(n_pass):
        A, F = slv.assemble_full(mesh, maps, u, mu_f, Formulation.MIXED,
                                 rho=rho_f, body_force=None, convection=True,
                                 dt=None, tau_scale=0.0, stress_div=True)
        Abc, Fbc = bc.apply(A, F + load)
        if enrich:
            Aa, Fa = augment_system(Abc, Fbc, enr, maps.n_dofs)
            u = spla.spsolve(Aa.tocsc(), Fa)[:maps.n_dofs]
        else:
            u = spla.spsolve(Abc.tocsc(), Fbc)

    uu = u[:maps.n_vel_dofs]
    umax = float(np.hypot(uu[0::2], uu[1::2]).max())
    p = u[maps.n_vel_dofs:]
    xy = mesh.coords[:maps.n_p_nodes]
    d = np.hypot(xy[:, 0] - 0.5, xy[:, 1] - 0.5)
    eps = material.eps
    dp = float(p[d < R - 3 * eps].mean() - p[d > R + 3 * eps].mean())
    return umax, dp, enr


def verify_cutfem(verbose=True):
    """GATE -- cut quadrature, the enriched space, and what it does and does not fix.

      1  the cut quadrature is EXACT: the inside area equals the sharp area that
         ``levelset`` reconstructs from the same contour, and inside plus outside
         recovers the domain;
      2  the enriched space represents a CONSTANT JUMP exactly -- checked as
         algebra, with no solve, because if the space cannot hold the exact answer
         nothing downstream is informative;
      3  the small-cut guard is NECESSARY: without it the static drop returns NaN
         at one mesh and solves at others, which is a failure that depends on where
         the interface lands;
      4  on the static drop the enrichment improves the PRESSURE by about an order
         of magnitude and the spurious CURRENT by only 1.3-3x -- reported, because
         it contradicts the prediction that motivated this module.
    """
    lines, ok = [], True

    def say(m):
        lines.append(m)
        if verbose:
            print(m)

    say("=" * 74)
    say(" CUT-CELL QUADRATURE AND ENRICHED PRESSURE GATE")
    say("=" * 74)

    # ---- 1. the quadrature -------------------------------------------------
    say(f"\n  [1] CUT QUADRATURE, against two independent exact statements")
    say(f"      {'h':>6} {'cut':>5} {'inside':>13} {'sharp area':>13} "
        f"{'rel':>9} {'in+out':>13} {'vs domain':>10}")
    ok1 = True
    for h in (0.05, 0.04, 0.03):
        mesh, maps, phi, material, bc, eps = _drop_case(h)
        qin = cut_quadrature(mesh, maps, phi, side="inside")
        qout = cut_quadrature(mesh, maps, phi, side="outside")
        a_in = integrate_cut(mesh, maps, qin)
        a_out = integrate_cut(mesh, maps, qout)
        sharp, _ = ls.interface_geometry(mesh, maps, phi)
        dom = mesh.geom.width * mesh.geom.height
        e1 = abs(a_in - sharp) / sharp
        e2 = abs(a_in + a_out - dom) / dom
        say(f"      {h:6.3f} {int(qin['cut'].sum()):5d} {a_in:13.9f} "
            f"{sharp:13.9f} {e1:9.2e} {a_in + a_out:13.9f} {e2:10.2e}")
        ok1 &= e1 < 1e-12 and e2 < 1e-11
    ok &= ok1
    say(f"      [{'OK' if ok1 else 'FAIL'}] identical to levelset's sharp area "
        f"(same clipping convention,")
    say(f"      so any difference would mean the two had drifted apart), and "
        f"inside plus")
    say(f"      outside recovers the whole domain.")

    # ---- 2. the space holds a constant jump exactly ------------------------
    say(f"\n  [2] THE ENRICHED SPACE REPRESENTS A CONSTANT JUMP EXACTLY")
    mesh, maps, phi, material, bc, eps = _drop_case(0.04)
    enr = enrichment_blocks(mesh, maps, phi)
    dp_exact = 98.0
    H_node = (phi[:maps.n_p_nodes] - 0.5 >= 0.0).astype(float)
    p_nodal = dp_exact * H_node
    c_enr = np.full(enr["n_enr"], dp_exact)
    worst = 0.0
    for side, want in (("inside", 1.0), ("outside", 0.0)):
        q = cut_quadrature(mesh, maps, phi, side=side)
        keep = enr["cut"][q["elem"]]
        qq = {k: (v[keep] if k in ("elem", "ref", "wref") else v)
              for k, v in q.items()}
        vals, _ = evaluate_enriched(mesh, maps, phi, p_nodal, c_enr,
                                    enr["nodes"], quad=qq, side_value=want)
        err = float(np.abs(vals - dp_exact * want).max())
        worst = max(worst, err)
        say(f"      {side:<8} max |p_h - dp*H| = {err:.3e}   "
            f"({qq['elem'].size} points)")
    ok2 = worst < 1e-9
    ok &= ok2
    say(f"      [{'OK' if ok2 else 'FAIL'}] exact to {worst:.1e}. With p_a = "
        f"dp*H_a and c_a = dp the")
    say(f"      shifted enrichment reproduces dp*H identically -- an ELEMENT-"
        f"CONSTANT")
    say(f"      enrichment cannot, because it would force every node of a cut "
        f"element to")
    say(f"      carry p_out while nodes shared with interior elements need "
        f"p_out + dp.")

    # ---- 3. the small-cut guard is necessary -------------------------------
    say(f"\n  [3] THE SMALL-CUT GUARD IS NECESSARY, not defensive")
    m5, mp5, p5, mat5, bc5, e5 = _drop_case(0.05)
    guarded = enrichment_blocks(m5, mp5, p5, min_support=1e-3)
    #  The unguarded control must be allowed to fail in EITHER of the two ways it
    #  can: enrichment_blocks raises on a numerically zero row, or the row is
    #  small-but-nonzero and the singular saddle solve returns NaN. Both are the
    #  same defect, so both count, and neither is caught silently.
    try:
        u_bad, _, _ = _static_drop(m5, mp5, p5, mat5, bc5, True,
                                   min_support=0.0)
        unguarded_fails = not np.isfinite(u_bad)
        how = "NaN" if unguarded_fails else "still succeeds"
    except Exception as exc:
        unguarded_fails = True
        how = f"raises {type(exc).__name__}"
    say(f"      h = 0.05: {guarded['n_enr']} enrichments kept, "
        f"{guarded['n_dropped']} dropped for insufficient support")
    say(f"      with the guard OFF the solve {how}")
    ok3 = guarded["n_dropped"] > 0 and unguarded_fails
    ok &= ok3
    say(f"      [{'OK' if ok3 else 'FAIL'}] a node whose cut elements lie almost "
        f"entirely on one side")
    say(f"      has an enrichment with almost no support, so its row is nearly "
        f"zero and the")
    say(f"      augmented saddle system is singular. This is the known "
        f"conditioning property")
    say(f"      of unfitted interfaces [Burman15], not a bug: the failure moves "
        f"with the mesh.")

    # ---- 4. what it fixes, and what it does not ---------------------------
    say(f"\n  [4] STATIC DROP -- enrichment against a plain P1 pressure")
    say(f"      Laplace-Beltrami force in BOTH; only the pressure space differs.")
    say(f"      {'h':>6} {'n_enr':>6} {'max|u| P1':>12} {'max|u| enr':>12} "
        f"{'gain':>6} {'dp err P1':>10} {'dp err enr':>11}")
    gains, dperr = [], []
    for h in (0.05, 0.04, 0.03):
        mesh, maps, phi, material, bc, eps = _drop_case(h)
        ua, dpa, _ = _static_drop(mesh, maps, phi, material, bc, False)
        ub, dpb, en = _static_drop(mesh, maps, phi, material, bc, True)
        ea = abs(dpa - 98.0) / 98.0
        eb = abs(dpb - 98.0) / 98.0
        gains.append(ua / max(ub, 1e-300))
        dperr.append((ea, eb))
        say(f"      {h:6.3f} {en['n_enr']:6d} {ua:12.4e} {ub:12.4e} "
            f"{gains[-1]:6.1f} {ea:10.2%} {eb:11.2%}")
    #  ASSERTED: the pressure improves by at least 3x at every mesh. That is what
    #  the enriched space is FOR, and it is the claim the algebra in gate 2
    #  supports. NOT asserted: that the current collapses.
    ok4 = all(b < a / 3.0 for a, b in dperr) and min(gains) > 1.2
    ok &= ok4
    say(f"      [{'OK' if ok4 else 'FAIL'}] dp error improves by >3x at every "
        f"mesh; the current improves")
    say(f"      only {min(gains):.1f}-{max(gains):.1f}x.")
    say(f"      THE PREDICTION THAT MOTIVATED THIS MODULE WAS THAT THE CURRENT "
        f"WOULD COLLAPSE")
    say(f"      TO THE SOLVER TOLERANCE. It does not, and the reason corrects the "
        f"diagnosis")
    say(f"      recorded in surface_tension: the residual current is NOT purely a "
        f"pressure-")
    say(f"      representation defect. The Laplace-Beltrami force is the EXACT "
        f"force for the")
    say(f"      reconstructed POLYGON, and a polygon under surface tension is "
        f"genuinely trying")
    say(f"      to become a circle -- that motion is physical, not spurious, and "
        f"no pressure")
    say(f"      field can balance it. Enriching the pressure removes the part "
        f"that WAS a")
    say(f"      representation defect, which is why dp improves by 10x while the "
        f"current does")
    say(f"      not. Closing the rest needs a higher-order interface "
        f"reconstruction, not a")
    say(f"      richer pressure space.")

    say("-" * 74)
    say(f" CUT-FEM GATE: {'PASSED' if ok else 'FAILED'}")
    say("=" * 74)
    return dict(passed=bool(ok), report="\n".join(lines))


if __name__ == "__main__":
    import sys
    sys.exit(0 if verify_cutfem(verbose=True)["passed"] else 1)
