# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.assembly -- ELEMENT MATRICES, GLOBAL ASSEMBLY, BOUNDARY CONDITIONS
================================================================================

WHAT THIS MODULE IS
-------------------
The bridge between the continuous weak form and a sparse linear system.  Given a
mesh, an element pair and a set of physical parameters, it produces the matrices

    M   mass                  INT  N_a N_b
    K   viscous stiffness     INT  mu grad N_a : grad N_b
    C   convection            INT  rho N_a (u* . grad N_b)
    B   pressure gradient     INT  -q_a div(N_b)          [mixed only]
    P   penalty               INT  lambda div(N_a) div(N_b)   [penalty only]
    S   stabilisation         SUPG / PSPG / GLS terms

and scatters them into a global CSR system.  Every formulation in this solver is
some combination of the above, which is why they are built once here rather than
re-derived in each formulation module.

THE THREE IDEAS THAT MAKE THIS FAST
-----------------------------------
A naive assembly loops over elements in Python and is unusably slow.  Three
choices avoid that, and they account for most of the non-obvious code below:

  1.  VECTORISE OVER ELEMENTS, LOOP OVER QUADRATURE POINTS.  There are typically
      thousands of elements and a handful of quadrature points, so the loop runs
      over the small dimension.  Every einsum below carries a leading "e" index
      running over all elements at once.

  2.  PRE-EVALUATE THE REFERENCE BASIS.  Shape functions and their reference
      gradients are identical for every element -- only the Jacobian differs.
      They are evaluated once per rule and reused.

  3.  BUILD THE SPARSITY PATTERN ONCE.  The (row, col) index arrays never change
      during a nonlinear iteration; only the values do.  They are computed once
      and cached on the AssemblyMaps object, so each re-assembly is a pure
      data operation.

A note on the scatter itself: duplicate (row, col) pairs in a COO matrix are
SUMMED when converted to CSR.  That summation IS the finite element assembly --
the superposition of element contributions at shared nodes is exactly what
enforces C0 continuity.  It is worth recognising that the library does the
physics for us here.

References
----------
[Hutton04]        assembly by superposition, elimination of essential BCs
[ZTN14]           penalty and mixed formulations, element matrices
[ReddyGartling10] selective reduced integration; consistent reaction forces
[BrooksHughes82]  SUPG weighting
[HughesFranca86]  PSPG and equal-order interpolation
[Tezduyar92]      the multiscale stabilisation parameter tau

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np
import scipy.sparse as sp

from . import elements as el
from ..config import Formulation


# =============================================================================
#  SECTION 1 -- DOF LAYOUT AND SPARSITY MAPS
# =============================================================================
#  Two layouts are used, and the distinction matters:
#
#    VELOCITY-ONLY (penalty formulation)
#        dof(node n, component i) = 2n + i          -- interleaved
#        Interleaving keeps the two components of a node adjacent in memory,
#        which clusters the matrix bandwidth and helps the direct solver.
#
#    MIXED (velocity + pressure)
#        velocity dofs   0 .. 2*Nv-1      (interleaved as above)
#        pressure dofs   2*Nv .. 2*Nv+Np-1
#        Blocking pressure AFTER velocity keeps the saddle-point structure
#        visible in the matrix, which matters if a block preconditioner is ever
#        added.  [Elman14]
#
#  A subtlety for Taylor-Hood: velocity and pressure live on DIFFERENT node sets.
#  P2 velocity has 6 nodes per triangle, P1 pressure only the 3 vertices.  The
#  pressure nodes are the first Nv_vertices entries of the coordinate array,
#  because ``elevate_to_p2`` appends mid-side nodes AFTER the vertices.  That
#  ordering is relied upon here and is documented at the point of use.
# -----------------------------------------------------------------------------

class AssemblyMaps:
    """Cached index arrays for scattering element matrices into a global system.

    Building these once and reusing them is the single most effective
    optimisation in the assembly path: during a Picard iteration only the VALUES
    change, never the pattern.
    """

    def __init__(self, mesh, pressure_element=None, formulation=None):
        self.mesh = mesh
        self.vel_etype = mesh.etype
        self.p_etype = pressure_element
        self.formulation = formulation

        conn = mesh.connect
        Ne, nvn = conn.shape
        self.Ne = Ne
        self.n_vel_nodes_per_elem = nvn

        #  ---- velocity DOF numbering (interleaved) -------------------------
        #  ---- MINI: is there a bubble to condense? -------------------------
        #  The MINI element carries one interior bubble node per element, which
        #  couples to nothing outside that element.  It is eliminated at element
        #  level (see condense_bubble), so the GLOBAL numbering must cover the
        #  vertices only -- otherwise the system would be sized for unknowns that
        #  were already removed, leaving empty rows.
        #
        #  TWO SEPARATE NUMBERINGS ARE THEREFORE NEEDED, and conflating them is
        #  the easy mistake:
        #
        #    gdof_u/v   GLOBAL, vertices only.  Used to SCATTER the condensed
        #               element blocks into the assembled system.
        #    lgdof_u/v  LOCAL-EVALUATION, all element nodes including the bubble.
        #               Used to gather the element velocity for routines that
        #               evaluate the full MINI basis (convection, SUPG, the
        #               Newton reaction term).
        #
        #  Using the global map for evaluation truncates the element velocity to
        #  3 nodes while the basis still has 4, which is an immediate shape
        #  error; using the evaluation map for scatter would write into dofs that
        #  do not exist in the condensed system.
        #  WHY STATIC CONDENSATION IS *NOT* USED HERE, having been tried.
        #
        #  The textbook treatment of MINI condenses the bubble out per element:
        #      u_b = A_bb^{-1} (f_b - A_bk u_k),
        #  which keeps the global system the size of plain P1/P1.  For a LINEAR
        #  Stokes problem that works cleanly and is what most descriptions assume.
        #
        #  It does not survive contact with a NONLINEAR problem.  Once the bubble
        #  is condensed, its velocity is no longer part of the global solution
        #  vector -- and the convective, SUPG and Newton-reaction terms all need
        #  to EVALUATE the velocity on the full 4-node MINI basis to build the
        #  next iterate's element matrices.  Recovering u_b requires A_bb, which
        #  depends on the very iterate being assembled, so the condensation and
        #  the evaluation are mutually circular.  Breaking that would mean
        #  carrying the recovered bubble values as extra solver state and
        #  back-substituting every iteration.
        #
        #  The bubble is therefore kept as a GLOBAL unknown.  It costs 2 extra
        #  dofs per element (roughly a 40% increase in velocity dofs on a
        #  triangular mesh) and buys correctness and a far simpler code path.
        #  Static condensation remains available as ``condense_bubble`` for the
        #  linear Stokes case, and is worth revisiting only if MINI ever becomes
        #  performance-critical.
        #
        #  NOTE the bubble nodes are interior by construction, so they appear in
        #  no boundary set and are automatically free dofs -- nothing extra is
        #  needed for the boundary conditions.
        self.condense = False
        self.n_keep = nvn
        self.n_vel_nodes = mesh.n_nodes
        self.n_vel_dofs = 2 * mesh.n_nodes
        self.gdof_u = 2 * conn            # (Ne, nvn) global u-dof of each node
        self.gdof_v = 2 * conn + 1

        #  Evaluation map, identical to the global map now that nothing is
        #  condensed.  Kept as a separate name so the element routines read
        #  correctly and so a future condensed path has an obvious hook.
        self.lgdof_u = self.gdof_u
        self.lgdof_v = self.gdof_v
        self.n_eval_dofs = self.n_vel_dofs

        #  Full velocity dof list per element, ordered [u0,v0,u1,v1,...] so it
        #  matches the interleaved global numbering.
        edof = np.empty((Ne, 2 * self.n_keep), dtype=np.int64)
        edof[:, 0::2] = self.gdof_u
        edof[:, 1::2] = self.gdof_v
        self.edof_vel = edof

        #  ---- pressure DOF numbering ---------------------------------------
        if pressure_element is not None:
            #  Pressure lives on the VERTICES only.  For P1/Q1 pressure that is
            #  the first n_pressure_nodes entries of the coordinate array; see
            #  the module note on node ordering.
            npn = pressure_element.n_vertices
            self.p_conn = conn[:, :npn]
            self.n_p_nodes = int(self.p_conn.max()) + 1
            self.n_p_dofs = self.n_p_nodes
            self.p_offset = self.n_vel_dofs
            self.gdof_p = self.p_conn + self.p_offset
            self.n_dofs = self.n_vel_dofs + self.n_p_dofs
            self.n_p_nodes_per_elem = npn
        else:
            self.p_conn = None
            self.n_p_nodes = 0
            self.n_p_dofs = 0
            self.p_offset = None
            self.gdof_p = None
            self.n_dofs = self.n_vel_dofs
            self.n_p_nodes_per_elem = 0

        #  ---- scatter index arrays -----------------------------------------
        #  For a block of shape (Ne, m, n) scattering to rows R (Ne, m) and cols
        #  C (Ne, n), the COO indices are the outer product broadcast.
        self._rows_vv, self._cols_vv = self._pair(edof, edof)
        if pressure_element is not None:
            self._rows_vp, self._cols_vp = self._pair(edof, self.gdof_p)
            self._rows_pv, self._cols_pv = self._pair(self.gdof_p, edof)
            self._rows_pp, self._cols_pp = self._pair(self.gdof_p, self.gdof_p)

        #  Pre-evaluated reference basis data, keyed by (element name, rule).
        self._cache = {}

    @staticmethod
    def _pair(rows, cols):
        """Broadcast per-element row/col lists into COO index arrays."""
        R = np.repeat(rows[:, :, None], cols.shape[1], axis=2)
        C = np.repeat(cols[:, None, :], rows.shape[1], axis=1)
        return R.ravel(), C.ravel()

    def basis(self, etype, purpose="full"):
        """Pre-evaluated (points, weights, N, dN_ref) for one element and rule.

        Cached, because these are identical for every element and every
        nonlinear iteration.
        """
        key = (etype.name, purpose)
        if key not in self._cache:
            pts, wts = etype.default_rule(purpose)
            N, dN = etype.evaluate_at(pts)
            self._cache[key] = (pts, wts, N, dN)
        return self._cache[key]

    def scatter(self, blocks, shape=None):
        """Assemble named element blocks into one global CSR matrix.

        Parameters
        ----------
        blocks : dict
            Any of ``"vv"``, ``"vp"``, ``"pv"``, ``"pp"`` mapping to arrays of
            shape (Ne, m, n).  Omitted blocks contribute nothing.

        The duplicate (row, col) entries produced here are SUMMED by the COO ->
        CSR conversion.  That summation is the finite element superposition.
        """
        n = shape if shape is not None else self.n_dofs
        data, rows, cols = [], [], []
        for name, blk in blocks.items():
            if blk is None:
                continue
            r, c = getattr(self, f"_rows_{name}"), getattr(self, f"_cols_{name}")
            data.append(np.asarray(blk).ravel())
            rows.append(r)
            cols.append(c)
        if not data:
            return sp.csr_matrix((n, n))
        return sp.coo_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n, n)).tocsr()


# =============================================================================
#  SECTION 2 -- ELEMENT MATRICES
# =============================================================================
#  Each routine below returns a per-element block of shape (Ne, m, n).  They are
#  deliberately separate rather than fused into one loop: a formulation composes
#  the ones it needs, and each can be tested against a hand-computable case.
#
#  The mathematical content of each is stated in its docstring, in the same form
#  it appears in the weak form, so the code can be checked against the algebra
#  line by line.
# -----------------------------------------------------------------------------

def mass_matrix(maps, rho=1.0, lumped=False):
    """Consistent mass matrix,  M_ab = rho INT N_a N_b dOmega.

    Returned as a SCALAR block (Ne, nvn, nvn): the same matrix applies to each
    velocity component, so storing it once and expanding at scatter time halves
    the work.

    On lumping.  Row-summing M gives a diagonal matrix that is trivially
    invertible, which is tempting for an explicit scheme.  It also adds
    artificial damping that attenuates exactly the high-frequency content an
    unsteady computation exists to capture -- lumping will damp a vortex street.
    Hence the default is the consistent matrix.  [Gresho90]
    """
    etype = maps.vel_etype
    xy = maps.mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "mass")
    ngp = pts.shape[0]

    M = np.zeros((maps.Ne, etype.n_nodes, etype.n_nodes))
    for g in range(ngp):
        _, detJ = el.jacobian_data(xy, dN[g])
        #  rho may be constant, per-element, or per-quadrature-point.  The last
        #  is what a two-phase interface needs: density varies WITHIN the element
        #  that the interface cuts through, and averaging it to one value per
        #  element makes the jump a staircase at element resolution.
        w = wts[g] * detJ * _as_gp_array(rho, maps.Ne, g, ngp)   # (Ne,)
        #  outer product N_a N_b, identical for every element at this point
        M += w[:, None, None] * np.outer(N[g], N[g])[None, :, :]

    if lumped:
        #  Row-sum lumping preserves the total mass, which is the property that
        #  makes it defensible when it is used at all.
        rowsum = M.sum(axis=2)
        M = np.zeros_like(M)
        idx = np.arange(etype.n_nodes)
        M[:, idx, idx] = rowsum
    return M


def pressure_mass_matrix(maps):
    """Pressure-space mass matrix,  M_ab = INT q_a q_b dOmega.

    Needed by the ARTIFICIAL_COMPRESSIBILITY formulation, where the relaxed
    constraint  (1/beta) dp/dt + div(u) = 0  puts a pressure mass matrix on the
    (2,2) block that a genuinely incompressible formulation leaves at zero.

    WHY THIS IS NOT ``mass_matrix`` WITH A DIFFERENT ELEMENT.  For an equal-order
    pair the two coincide, and it would be tempting to reuse it.  For a
    Taylor-Hood pair they do not: the pressure space is P1 while the velocity is
    P2, so the matrix has a different SIZE (3x3 against 6x6) and a different
    sparsity pattern.  Assembling it against ``maps.p_etype`` keeps the routine
    correct for every pair the library admits rather than for the equal-order
    case that happens to be the default.

    The QUADRATURE is deliberately the velocity rule, not the pressure rule.
    The integrand q_a q_b is of degree 2*p_p, which the pressure rule need not
    integrate exactly -- for P1 pressure it is degree 2 against a rule chosen for
    degree 1.  Under-integrating a mass matrix is not a small error: it is what
    produces a singular or indefinite block, and the block exists here precisely
    to make the system definite.
    """
    if maps.p_etype is None:
        raise ValueError("pressure_mass_matrix requires a pressure element; the "
                         "penalty formulation has no pressure unknowns")
    v_et, p_et = maps.vel_etype, maps.p_etype
    npn = maps.n_p_nodes_per_elem
    xy = maps.mesh.element_coords()

    pts, wts, _, dNv = maps.basis(v_et, "full")
    Np_, _ = p_et.evaluate_at(pts)

    M = np.zeros((maps.Ne, npn, npn))
    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dNv[g])
        w = wts[g] * detJ
        q = Np_[g][:npn]
        M += w[:, None, None] * np.outer(q, q)[None, :, :]
    return M


def viscous_matrix(maps, mu):
    """Viscous stiffness,  K_ab = INT mu grad N_a . grad N_b dOmega.

    This is the LAPLACIAN form, appropriate when viscosity is constant and the
    velocity is divergence-free.  It is symmetric positive semi-definite and is
    the discrete operator that resists velocity gradients.

    Parameters
    ----------
    mu : float or (Ne,) or (Ne, ngp) array
        Dynamic viscosity.  Accepting a per-element or per-quadrature-point
        array is what lets the SAME routine serve a turbulence model (where
        mu_eff = mu + mu_t varies in space) and a non-Newtonian fluid (where it
        depends on the local shear rate).

    NOTE for future variable-viscosity work: with a spatially varying viscosity
    the physically correct operator is the STRESS-DIVERGENCE form,
    INT mu (grad N_a + grad N_a^T) : grad N_b, which retains the cross terms
    that the Laplacian form drops.  Those terms vanish identically only when mu
    is constant.  ``stress_divergence_matrix`` below implements it.
    """
    etype = maps.vel_etype
    xy = maps.mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "full")
    ngp = pts.shape[0]

    K = np.zeros((maps.Ne, etype.n_nodes, etype.n_nodes))
    for g in range(ngp):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])           # (Ne, nvn, 2)
        mu_g = _as_gp_array(mu, maps.Ne, g, ngp)
        w = wts[g] * detJ * mu_g
        #  grad N_a . grad N_b summed over the two spatial directions
        K += w[:, None, None] * np.einsum("eai,ebi->eab", gxy, gxy)
    return K


def stress_divergence_matrix(maps, mu):
    """Full stress-divergence viscous operator, for VARIABLE viscosity.

        K_(ai)(bj) = INT mu ( dN_a/dx_j dN_b/dx_i + delta_ij grad N_a . grad N_b )

    Returned as a COUPLED block (Ne, 2*nvn, 2*nvn) because, unlike the Laplacian
    form, this genuinely couples the velocity components.

    When mu is constant the extra term integrates to zero for a divergence-free
    field and this reduces to ``viscous_matrix``; the self-test at the bottom of
    this module verifies that equivalence numerically, which is a good check on
    both routines at once.
    """
    etype = maps.vel_etype
    nvn = etype.n_nodes
    xy = maps.mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "full")
    ngp = pts.shape[0]

    K = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
    for g in range(ngp):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])
        mu_g = _as_gp_array(mu, maps.Ne, g, ngp)
        w = wts[g] * detJ * mu_g

        lap = np.einsum("eai,ebi->eab", gxy, gxy)    # grad N_a . grad N_b
        for i in range(2):
            for j in range(2):
                #  dN_a/dx_j * dN_b/dx_i  (the transpose part of the strain)
                cross = np.einsum("ea,eb->eab", gxy[:, :, j], gxy[:, :, i])
                blk = cross + (lap if i == j else 0.0)
                K[:, i::2, j::2] += w[:, None, None] * blk
    return K


def convection_matrix(maps, u_nodal, rho=1.0, form="standard"):
    """Convection,  C_ab = rho INT N_a (u* . grad N_b) dOmega.

    Non-symmetric, because convection has a preferred direction.  ``u_nodal`` is
    the ADVECTING velocity, frozen at the previous iterate -- that freezing is
    the Picard linearisation, and it is what makes this term linear in the
    unknown.

    form : {"standard", "skew", "divergence"}
        The skew-symmetric form  1/2 (C - C^T)  suppresses spurious energy
        production by the discrete operator.  It equals the standard form only
        up to a boundary term  1/2 INT_Gamma (u.n) N_a N_b, which is O(1) at a
        do-nothing outlet -- so switching forms subtly changes the outflow
        condition.  Default is "standard" for that reason.

        "divergence" is  -C^T,  which is the weak form of  div(rho u* phi)  after
        integrating by parts and DROPPING the boundary term -- the same
        do-nothing convention.  It is not an alternative discretisation of the
        same equation: for variable rho the convective and divergence forms agree
        only when the density satisfies the discrete mass equation the divergence
        operator implies.  Which invariants each form preserves is measured in
        ``physics.mass_momentum``, and the summary is that "standard" leaks
        momentum (its column sums do not vanish -- a non-monotone defect above 4%
        that refinement does not remove) while "divergence" conserves it exactly
        but needs a matching density.  Use it through
        ``physics.mass_momentum`` or ``physics.twophase_time(transport=...)``
        rather than alone, because supplying it with an independently advected
        density breaks free-stream preservation.
    """
    etype = maps.vel_etype
    xy = maps.mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "full")

    #  Element nodal velocities, (Ne, nvn) per component.
    Ue = u_nodal[maps.lgdof_u]
    Ve = u_nodal[maps.lgdof_v]

    ngp = pts.shape[0]
    C = np.zeros((maps.Ne, etype.n_nodes, etype.n_nodes))
    for g in range(ngp):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])
        #  Per-quadrature-point density, for the same reason as in mass_matrix:
        #  across a two-phase interface rho varies within a single element.
        w = wts[g] * detJ * _as_gp_array(rho, maps.Ne, g, ngp)

        #  Advecting velocity interpolated at this quadrature point.
        ug = Ue @ N[g]                                # (Ne,)
        vg = Ve @ N[g]
        #  u* . grad N_b
        adv = ug[:, None] * gxy[:, :, 0] + vg[:, None] * gxy[:, :, 1]
        C += w[:, None, None] * np.einsum("a,eb->eab", N[g], adv)

    if form == "skew":
        C = 0.5 * (C - np.transpose(C, (0, 2, 1)))
    elif form == "divergence":
        #  Transposing each ELEMENT block gives the global transpose, because the
        #  scatter uses the same index map for rows and columns -- so the sum of
        #  scattered transposes is the transpose of the sum. Cheap, and it reuses
        #  the quadrature loop above rather than duplicating it.
        C = -np.transpose(C, (0, 2, 1))
    elif form != "standard":
        raise ValueError(f"unknown convection form '{form}' "
                         f"(expected 'standard', 'skew' or 'divergence')")
    return C


def gradient_matrix(maps):
    """Pressure-gradient / divergence coupling for a MIXED formulation.

        B_(a)(bi) = - INT q_a  dN_b/dx_i  dOmega

    Returned as (Ne, npn, 2*nvn): rows are pressure test functions, columns are
    velocity dofs.  Its transpose is the pressure-gradient operator in the
    momentum equation, which is what makes the mixed system symmetric in its
    off-diagonal blocks.

    The continuity equation is NOT integrated by parts, following the standard
    convention -- that keeps the pressure space free of derivative continuity
    requirements, which is why a discontinuous pressure is admissible.
    """
    if maps.p_etype is None:
        raise ValueError("gradient_matrix requires a pressure element; the "
                         "penalty formulation has no pressure unknowns")
    v_et, p_et = maps.vel_etype, maps.p_etype
    nvn, npn = v_et.n_nodes, maps.n_p_nodes_per_elem
    xy = maps.mesh.element_coords()

    #  The velocity rule integrates the product q * grad(N) accurately, since
    #  the pressure basis is the lower-order one.
    pts, wts, Nv, dNv = maps.basis(v_et, "full")
    Np_, _ = p_et.evaluate_at(pts)                   # pressure basis, same points

    B = np.zeros((maps.Ne, npn, 2 * nvn))
    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dNv[g])
        gxy = el.push_forward(Jinv, dNv[g])
        w = wts[g] * detJ
        q = Np_[g][:npn]
        for i in range(2):
            B[:, :, i::2] += -w[:, None, None] * np.einsum(
                "a,eb->eab", q, gxy[:, :, i])
    return B


def newton_reaction_matrix(maps, u_nodal, rho=1.0):
    """The term that distinguishes NEWTON from PICARD.

        R_(ai)(bj) = rho INT N_a (du*_i/dx_j) N_b dOmega

    THE DERIVATION, because this is the whole content of the method.
    The convective term is quadratic in the unknown.  Perturbing it about the
    current iterate u*,

        (u* + du) . grad (u* + du)
            = (u* . grad) u*                      the residual
            + (u* . grad) du                      <- Picard keeps ONLY this
            + (du . grad) u*                      <- Newton adds this too
            + O(du^2)

    Picard linearises by freezing the ADVECTING velocity, so it retains the
    second term and discards the third.  That is a legitimate fixed-point map and
    it converges from a wide basin, but it is NOT the derivative of the residual,
    so it converges only LINEARLY.  Newton keeps both, giving the true Jacobian
    and quadratic convergence near the solution.

    WHY THIS BLOCK IS COUPLED, WHEN CONVECTION IS NOT.
    ``convection_matrix`` returns a SCALAR block: the operator (u*.grad) acts on
    each velocity component independently, so the same 4x4 (or 6x6) matrix is
    replicated on the u-u and v-v diagonals.  The reaction term is different: the
    coefficient is the velocity-gradient TENSOR du*_i/dx_j, whose off-diagonal
    entries are generally nonzero, so a perturbation in v feeds the u-equation.
    It therefore has to be assembled as a full (2n x 2n) coupled block, like the
    penalty matrix.  Getting this wrong -- assembling only the diagonal part --
    produces a Jacobian that is close but not exact, and the symptom is
    convergence that is superlinear but not quadratic.

    A NOTE ON CONSISTENCY WITH STABILISATION.  When SUPG is active the residual
    also contains the stabilisation term, which is itself quadratic in u AND
    carries a tau that depends on |u|.  A fully consistent Jacobian would
    differentiate those too.  This routine does not: it returns the Jacobian of
    the GALERKIN part only.  With SUPG on, the result is an approximate Newton
    ("inexact Newton"), which converges superlinearly rather than quadratically.
    With tau = 0 -- the correct setting for the Re = 20 benchmark, where the
    element Peclet number is 0.82 -- the Jacobian is exact and true quadratic
    convergence is recoverable.  The self-test below checks exactly that.
    """
    etype = maps.vel_etype
    nvn = etype.n_nodes
    xy = maps.mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "full")

    Ue = u_nodal[maps.lgdof_u]
    Ve = u_nodal[maps.lgdof_v]

    Rm = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])
        w = wts[g] * detJ * rho

        #  Velocity-gradient tensor of the CURRENT iterate at this point.
        grad = np.empty((maps.Ne, 2, 2))
        grad[:, 0, 0] = np.einsum("ea,ea->e", Ue, gxy[:, :, 0])   # du/dx
        grad[:, 0, 1] = np.einsum("ea,ea->e", Ue, gxy[:, :, 1])   # du/dy
        grad[:, 1, 0] = np.einsum("ea,ea->e", Ve, gxy[:, :, 0])   # dv/dx
        grad[:, 1, 1] = np.einsum("ea,ea->e", Ve, gxy[:, :, 1])   # dv/dy

        NN = np.outer(N[g], N[g])                    # (nvn, nvn), same everywhere
        for i in range(2):
            for j in range(2):
                coef = w * grad[:, i, j]             # (Ne,)
                Rm[:, i::2, j::2] += coef[:, None, None] * NN[None, :, :]
    return Rm


def condense_bubble(A_vv, B=None, F_v=None, n_keep=3):
    """Statically condense the interior bubble degrees of freedom of a MINI element.

    THE IDEA.  Partition each element's velocity block by "kept" (vertex) and
    "bubble" degrees of freedom:

        [ A_kk  A_kb ] [ u_k ]   [ f_k ]
        [ A_bk  A_bb ] [ u_b ] = [ f_b ]

    The bubble function vanishes on the element boundary, so u_b appears in NO
    other element's equations.  The second row can therefore be solved locally,

        u_b = A_bb^{-1} (f_b - A_bk u_k),

    and substituted into the first, giving the CONDENSED system

        (A_kk - A_kb A_bb^{-1} A_bk) u_k = f_k - A_kb A_bb^{-1} f_b.

    WHY BOTHER.  The MINI element exists to make the equal-order P1/P1 pair
    inf-sup stable at the least possible cost -- adding one interior velocity
    bubble per element is the minimal enrichment that achieves it.  If the bubble
    were carried as a global unknown, the system would grow by 2 dofs per element
    (roughly 2x the vertex count on a triangular mesh) and much of that saving
    would be lost.  Condensing recovers it: the assembled system is exactly the
    size of a plain P1/P1 system, while the stabilising effect of the bubble is
    retained inside the modified vertex block.

    The elimination is EXACT, not an approximation -- it is Gaussian elimination
    performed element-wise, in the only place where it is possible because the
    bubble does not couple across elements.

    Parameters
    ----------
    A_vv : (Ne, 2*n, 2*n)   coupled velocity block, interleaved [u0,v0,u1,v1,...]
    B    : (Ne, npn, 2*n)   optional pressure-gradient block, condensed to match
    F_v  : (Ne, 2*n)        optional element load vector
    n_keep : int            number of VERTEX nodes to retain (3 for a triangle)

    Returns (A_cond, B_cond, F_cond), with the bubble rows and columns removed.
    """
    nk = 2 * n_keep                      # kept velocity dofs, interleaved
    Akk = A_vv[:, :nk, :nk]
    Akb = A_vv[:, :nk, nk:]
    Abk = A_vv[:, nk:, :nk]
    Abb = A_vv[:, nk:, nk:]

    #  A_bb is small (2x2 for one bubble node in 2-D) and block-diagonal per
    #  element, so an explicit inverse is both cheap and clear here.  It is
    #  invertible because the bubble contributes a positive-definite diffusion
    #  term on its own support.
    Abb_inv = np.linalg.inv(Abb)
    #  Schur complement: A_kk - A_kb A_bb^{-1} A_bk
    A_cond = Akk - np.einsum("eij,ejk,ekl->eil", Akb, Abb_inv, Abk)

    B_cond = None
    if B is not None:
        Bk = B[:, :, :nk]
        Bb = B[:, :, nk:]
        #  The pressure block must be condensed consistently, or the discrete
        #  divergence would see a velocity field the momentum equation no longer
        #  contains -- the two blocks have to describe the same unknowns.
        B_cond = Bk - np.einsum("eij,ejk,ekl->eil", Bb, Abb_inv, Abk)

    F_cond = None
    if F_v is not None:
        fk = F_v[:, :nk]
        fb = F_v[:, nk:]
        F_cond = fk - np.einsum("eij,ejk,ek->ei", Akb, Abb_inv, fb)

    return A_cond, B_cond, F_cond


def penalty_matrix(maps, lam):
    """Penalty enforcement of incompressibility.

        P_(ai)(bj) = lambda INT (dN_a/dx_i)(dN_b/dx_j) dOmega

    INTEGRATED WITH THE REDUCED RULE.  This is not an optimisation but a
    stability requirement.  Under full integration the large lambda
    over-constrains the velocity field and drives it toward the only exactly
    divergence-free field the space contains -- namely zero.  That is volumetric
    LOCKING.  Under-integrating relaxes the constraint to the minimum number of
    conditions per element and unlocks it.  [ZTN14 Ch.4] [ReddyGartling10]

    The combination (full-integration viscous term, reduced-integration penalty)
    is "selective reduced integration", and it is algebraically equivalent to the
    mixed Q1/P0 pair.
    """
    etype = maps.vel_etype
    nvn = etype.n_nodes
    xy = maps.mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "reduced")

    P = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])
        w = wts[g] * detJ * lam
        for i in range(2):
            for j in range(2):
                P[:, i::2, j::2] += w[:, None, None] * np.einsum(
                    "ea,eb->eab", gxy[:, :, i], gxy[:, :, j])
    return P


def grad_div_matrix(maps, gamma):
    """grad-div stabilisation,  gamma INT (div u)(div v) dOmega.

        G_(ai)(bj) = gamma INT (dN_a/dx_i)(dN_b/dx_j) dOmega

    THE SAME BILINEAR FORM AS ``penalty_matrix``, AND DELIBERATELY NOT THAT
    ROUTINE.  The two differ in quadrature, and the difference is the whole point:

      * ``penalty_matrix`` uses the REDUCED rule, because it is driven by a LARGE
        lambda that replaces the pressure entirely, and full integration there
        over-constrains the velocity into volumetric locking.
      * grad-div uses gamma = O(1) ALONGSIDE the pressure, so there is nothing to
        unlock and under-integrating would simply evaluate the stabilisation
        inconsistently with the operator it stabilises.

    Reusing the reduced-rule routine would therefore have silently
    under-integrated the term.  Same algebra, opposite quadrature requirement.

    WHY IT HELPS, AND WHAT IT DOES NOT DO.  A mixed method controls the divergence
    only as well as the inf-sup constant allows; the velocity error inherits a term
    proportional to the pressure error divided by the viscosity, which is
    catastrophic when mu is small in one phase and the pressure carries a large
    surface-tension jump.  Adding gamma (div u, div v) penalises exactly the
    residual the method leaves behind and improves that constant.
    [OlshanskiiReusken04] [John17]

    It is CONSISTENT: for the exact solution div u = 0, so the added term vanishes
    and the formal order of accuracy is unchanged.  That is the property the
    verification must confirm rather than assume -- a stabilisation that changes an
    observed MMS order is not consistent, whatever the derivation says.

    ``gamma`` may be a scalar, a per-element array, or a per-quadrature-point array
    (Ne, ngp).  The last matters for multiphase: the useful scaling is
    gamma ~ nu, and nu varies by orders of magnitude across an interface, so a
    single scalar would be simultaneously too large in one phase and too small in
    the other.
    """
    etype = maps.vel_etype
    nvn = etype.n_nodes
    xy = maps.mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "full")
    ngp = pts.shape[0]

    G = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
    for g in range(ngp):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])
        gam_g = _as_gp_array(gamma, maps.Ne, g, ngp)
        w = wts[g] * detJ * gam_g
        for i in range(2):
            for j in range(2):
                G[:, i::2, j::2] += w[:, None, None] * np.einsum(
                    "ea,eb->eab", gxy[:, :, i], gxy[:, :, j])
    return G


def body_force_vector(maps, f, rho=1.0):
    """Consistent load vector,  F_(ai) = INT N_a f_i dOmega.

    Parameters
    ----------
    f : callable(x, y) -> (fx, fy), or a 2-sequence of constants
        A callable is required for manufactured solutions, where the source term
        is a known function of position; constants cover gravity and a driving
        pressure gradient.

    "Consistent" means the force is projected onto the basis rather than lumped
    at the nodes, which preserves the order of accuracy.
    """
    etype = maps.vel_etype
    xy = maps.mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "mass")

    F = np.zeros(maps.n_vel_dofs)
    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        w = wts[g] * detJ * rho

        if callable(f):
            #  Physical coordinates of this quadrature point, per element.
            xg = np.einsum("a,ea->e", N[g], xy[:, :, 0])
            yg = np.einsum("a,ea->e", N[g], xy[:, :, 1])
            fx, fy = f(xg, yg)
            fx = np.broadcast_to(np.asarray(fx, dtype=float), (maps.Ne,))
            fy = np.broadcast_to(np.asarray(fy, dtype=float), (maps.Ne,))
        else:
            fx = np.full(maps.Ne, float(f[0]))
            fy = np.full(maps.Ne, float(f[1]))

        contrib_u = np.einsum("e,a->ea", w * fx, N[g])
        contrib_v = np.einsum("e,a->ea", w * fy, N[g])
        np.add.at(F, maps.gdof_u, contrib_u)
        np.add.at(F, maps.gdof_v, contrib_v)
    return F


def _as_gp_array(val, Ne, g, ngp=None):
    """Broadcast a scalar / per-element / per-point coefficient to (Ne,).

    Lets one routine accept a constant viscosity, an eddy viscosity that varies
    per element, or one that varies per quadrature point, without branching at
    the call site.

    THE SHAPE IS CHECKED, NOT ASSUMED.  A per-quadrature-point coefficient is
    (Ne, ngp), and ngp depends on WHICH RULE the calling routine uses -- the
    "mass" rule and the "full" rule generally have different point counts.  An
    array built against one rule and handed to a routine using the other is a
    real hazard: if it is too short the indexing raises, but if it is LONGER the
    silent result is that column g is simply the wrong quadrature point, and the
    assembly is quietly wrong with no error anywhere.

    Callers therefore pass ``ngp`` so the mismatch is caught at the boundary with
    a message naming both counts, rather than surfacing later as an inexplicable
    accuracy loss.  This is the same class of bug as the desynchronised
    Gauss-point counter found in the Spalart-Allmaras closure, which was silent
    because the array shapes still matched.
    """
    a = np.asarray(val, dtype=float)
    if a.ndim == 0:
        return np.full(Ne, float(a))
    if a.ndim == 1:
        if a.shape[0] != Ne:
            raise ValueError(
                f"per-element coefficient has length {a.shape[0]}, expected "
                f"Ne = {Ne}")
        return a
    if a.ndim != 2:
        raise ValueError(f"coefficient must be scalar, (Ne,) or (Ne, ngp); "
                         f"got shape {a.shape}")
    if a.shape[0] != Ne:
        raise ValueError(
            f"per-point coefficient has {a.shape[0]} rows, expected Ne = {Ne}")
    if ngp is not None and a.shape[1] != ngp:
        raise ValueError(
            f"per-point coefficient has {a.shape[1]} quadrature points but this "
            f"routine integrates with {ngp}. The coefficient was probably "
            f"evaluated against a different quadrature rule -- rebuild it with "
            f"the rule this routine uses, or pass a per-element (Ne,) array.")
    return a[:, g]


# =============================================================================
#  SECTION 3 -- STABILISATION
# =============================================================================
#  For convection-dominated flow the standard Galerkin method is equivalent to a
#  CENTRED difference for the convective term, and centred schemes are unstable
#  for advection: they produce node-to-node oscillations.  The cure is an upwind
#  bias applied in a CONSISTENT way -- that is, one that vanishes for the exact
#  solution so accuracy is not degraded.  [BrooksHughes82]
# -----------------------------------------------------------------------------

def tau_supg(maps, u_nodal, mu, rho=1.0, dt=None):
    """Multiscale stabilisation parameter, per element.

        tau = [ (2|u|/h)^2 + (4 nu/h^2)^2 + (2/dt)^2 ]^(-1/2)

    The three terms are the convective, diffusive and transient limits, combined
    as a smooth harmonic minimum: whichever mechanism is fastest locally controls
    tau.  [Tezduyar92]

    The element length h is measured ALONG THE STREAMLINE,

        h = 2 / sum_a | s . grad N_a | ,     s = u/|u|,

    which is the right measure on a stretched cell: a cell that is long in the
    flow direction and thin across it should get the long length, and an
    isotropic measure such as sqrt(area) would not give it.

    The transient term is omitted when ``dt`` is None (a steady computation).
    """
    etype = maps.vel_etype
    xy = maps.mesh.element_coords()
    #  Evaluate at the element centroid: tau is a per-element constant.
    pts, wts, N, dN = maps.basis(etype, "reduced")
    Jinv, detJ = el.jacobian_data(xy, dN[0])
    gxy = el.push_forward(Jinv, dN[0])

    Ue = u_nodal[maps.lgdof_u]
    Ve = u_nodal[maps.lgdof_v]
    ug = Ue @ N[0]
    vg = Ve @ N[0]
    speed = np.sqrt(ug * ug + vg * vg)

    #  Streamline length.  Where the flow is at rest the direction is undefined,
    #  so fall back to an isotropic measure.
    area = wts[0] * detJ
    h_iso = np.sqrt(np.maximum(area, 1e-300))
    with np.errstate(divide="ignore", invalid="ignore"):
        sx = np.where(speed > 1e-12, ug / np.maximum(speed, 1e-300), 0.0)
        sy = np.where(speed > 1e-12, vg / np.maximum(speed, 1e-300), 0.0)
        sgrad = np.abs(sx[:, None] * gxy[:, :, 0]
                       + sy[:, None] * gxy[:, :, 1]).sum(axis=1)
        h_str = np.where(sgrad > 1e-12, 2.0 / np.maximum(sgrad, 1e-300), h_iso)
    h = np.where(speed > 1e-12, h_str, h_iso)

    #  tau is ONE VALUE PER ELEMENT by construction -- it is built from an element
    #  length scale -- so both coefficients are reduced to per-element form here.
    #  Reducing mu but not rho would broadcast a (Ne,) against an (Ne, ngp) array
    #  and either raise or, worse, silently produce a per-point tau that the rest
    #  of this routine is not written for.
    nu = _as_gp_array(mu, maps.Ne, 0) / _as_gp_array(rho, maps.Ne, 0)
    inv2 = (2.0 * speed / h) ** 2 + (4.0 * nu / (h * h)) ** 2
    if dt is not None:
        inv2 = inv2 + (2.0 / dt) ** 2
    return 1.0 / np.sqrt(np.maximum(inv2, 1e-300)), h


def supg_matrix(maps, u_nodal, tau, rho=1.0):
    """SUPG streamline-diffusion contribution.

        S_ab = INT rho tau (u . grad N_a)(u . grad N_b) dOmega

    This is the leading term of the SUPG weighting  W_a = N_a + tau (u.grad N_a)
    applied to the convective operator.  Its effect is diffusion added ONLY along
    the streamline, leaving the crosswind direction untouched -- which is what
    distinguishes it from crude artificial viscosity.
    """
    etype = maps.vel_etype
    xy = maps.mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "full")
    ngp = pts.shape[0]

    Ue = u_nodal[maps.lgdof_u]
    Ve = u_nodal[maps.lgdof_v]

    S = np.zeros((maps.Ne, etype.n_nodes, etype.n_nodes))
    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])
        ug = Ue @ N[g]
        vg = Ve @ N[g]
        adv = ug[:, None] * gxy[:, :, 0] + vg[:, None] * gxy[:, :, 1]
        w = wts[g] * detJ * _as_gp_array(rho, maps.Ne, g, ngp) * tau
        S += w[:, None, None] * np.einsum("ea,eb->eab", adv, adv)
    return S


def tau_pspg_stokes(maps, mu, rho=1.0, alpha=1.0 / 3.0):
    """Pressure-stabilisation parameter in the STOKES limit.

        tau = alpha * h^2 / (4 mu)          [HughesFranca86]

    DIMENSIONS -- the reason this is a separate, documented routine.  For PSPG
    the stabilised continuity equation reads

        INT q div(u)  +  tau INT grad q . (grad p - mu lap u - f)  =  0,

    so tau must carry units that make  tau * grad q . grad p  match  q * div u:

        [tau] = [q][u]/[L] / ([q][p]/[L^2]) = [L^2][u]/[p] = L^2 / (dynamic visc)

    which is  h^2 / mu  -- DYNAMIC viscosity, not kinematic.  Writing
    h^2/(4 nu)/rho instead gives  h^2 rho / (4 mu) / rho = h^2/(4 mu)  only when
    rho = 1, and h^2/(4 nu) alone is wrong by a factor of rho.

    This mattered.  An earlier version used  h^2/(4 nu)/rho  and passed the MMS
    study, because that study runs at mu = rho = 1 where every erroneous factor
    is unity.  On the cylinder benchmark at mu = 5e-3 the same expression is
    200x too large, the pressure stabilisation swamps the continuity equation,
    and the Stokes solve returns div_rms = 11.5 instead of ~1e-6.  A verification
    case that fixes all the parameters at one is blind to a scaling error --
    which is an argument for running MMS at a second, non-unit viscosity.

    alpha is the standard O(1) coefficient; 1/3 is the usual choice for linear
    elements.
    """
    _, h = tau_supg(maps, np.zeros(maps.n_vel_dofs), mu, rho)
    mu_e = _as_gp_array(mu, maps.Ne, 0)
    return alpha * h * h / (4.0 * mu_e)


def pspg_matrices(maps, tau):
    """PSPG blocks that legitimise EQUAL-ORDER velocity/pressure interpolation.

    Returns (G_pv, L_pp):

        G_pv : - tau INT grad q_a . (momentum residual velocity part)
        L_pp :   tau INT grad q_a . grad p_b        -- a pressure Laplacian

    The pressure Laplacian is the essential piece.  An equal-order pair has no
    inf-sup stability, so the pressure block of the saddle-point system is
    exactly zero and the chequerboard mode sits in its null space.  PSPG puts a
    positive-definite operator there, removing the null space and with it the
    chequerboard.  [HughesFranca86]

    Only the Stokes-relevant terms are formed here; the convective part of the
    residual is added by the formulation when it is present.

    SIGN CONVENTION -- the subtle part, and the source of a real bug.
    ``gradient_matrix`` returns B with a built-in MINUS sign, so the continuity
    row of the saddle system reads

        (B u)_a = -INT q_a div(u) = 0.

    The PSPG term is a perturbation OF THAT SAME ROW, so it must enter with the
    same sign, i.e. as  -tau INT grad q . grad p.  The Laplacian L computed below
    is the POSITIVE operator +tau INT grad q . grad p, so the caller must scatter
    -L, not +L.  This function returns the positive operator and the negation is
    applied at the assembly site, where the pairing with B is visible.

    Getting this wrong does not produce an obviously broken matrix: the system
    stays non-singular and the solve succeeds.  It produces a WRONG ANSWER --
    with +L the cylinder Stokes solution gives max|u| = 6.39 and a normalised
    divergence of 3.66; with -L the same solve gives 1.96 and 0.0235, a factor of
    156 better.  The MMS study did not catch it because the manufactured source
    term is strong enough to dominate the stabilisation there.
    """
    if maps.p_etype is None:
        raise ValueError("PSPG requires a pressure element")
    v_et, p_et = maps.vel_etype, maps.p_etype
    npn = maps.n_p_nodes_per_elem
    xy = maps.mesh.element_coords()
    pts, wts, Nv, dNv = maps.basis(v_et, "full")
    Np_, dNp_ = p_et.evaluate_at(pts)

    L = np.zeros((maps.Ne, npn, npn))
    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dNv[g])
        gq = el.push_forward(Jinv, dNp_[g][:npn])    # pressure gradients
        w = wts[g] * detJ * tau
        L += w[:, None, None] * np.einsum("eai,ebi->eab", gq, gq)
    return None, L


# =============================================================================
#  SECTION 4 -- BOUNDARY CONDITIONS
# =============================================================================
#  Essential (Dirichlet) conditions are imposed by ELIMINATION:
#
#     (1) move the known column to the right-hand side:  F -= K[:, p] * g_p
#     (2) zero row p and column p
#     (3) put 1 on the diagonal and g_p on the right-hand side
#
#  This keeps the matrix the same size, preserves symmetry of the symmetric part,
#  and returns u_p = g_p exactly.  [Hutton04]
#
#  Natural (Neumann) conditions need no action at all: dropping the boundary
#  integral from the weak form IS the zero-traction "do-nothing" outflow.  That
#  it requires no code is a common source of confusion, so it is stated here.
# -----------------------------------------------------------------------------

class DirichletBC:
    """A set of prescribed degrees of freedom and their values."""

    def __init__(self, dofs, values, n_dofs):
        order = np.argsort(dofs)
        self.dofs = np.asarray(dofs, dtype=np.int64)[order]
        self.values = np.asarray(values, dtype=float)[order]
        self.n_dofs = n_dofs

        #  Boolean masks are more convenient than index lists for residual work.
        self.mask = np.zeros(n_dofs, dtype=bool)
        self.mask[self.dofs] = True
        self.free = ~self.mask

    def __len__(self):
        return self.dofs.size

    def apply(self, A, b):
        """Return (A_bc, b_bc) with the essential conditions imposed.

        The row/column elimination is done with a sparse masking product rather
        than by index assignment, which would be O(nnz) per constrained dof and
        unusably slow inside a nonlinear loop.
        """
        A = A.tocsr()
        b = np.asarray(b, dtype=float).copy()

        #  (1) move known columns to the RHS
        b = b - A[:, self.dofs].dot(self.values)

        #  (2) zero the constrained rows AND columns in one masking sandwich
        keep = np.ones(self.n_dofs)
        keep[self.dofs] = 0.0
        D = sp.diags(keep)
        A = D @ A @ D

        #  (3) unit diagonal on the constrained dofs, prescribed values on RHS
        diag = np.zeros(self.n_dofs)
        diag[self.dofs] = 1.0
        A = A + sp.diags(diag)
        b[self.dofs] = self.values
        return A.tocsr(), b


def velocity_bcs(mesh, maps, geom=None, u_exact=None):
    """Standard velocity Dirichlet conditions for a geometry.

    Parameters
    ----------
    u_exact : callable(x, y) -> (u, v), optional
        When given, ALL boundary nodes are constrained to this function.  That is
        what a manufactured-solution run needs: the boundary data comes from the
        exact solution, so the only error left is the discretisation.

    Corner convention: where an inlet meets a wall, NO-SLIP WINS.  Two conditions
    at one node would over-determine the system, and the wall is the physically
    correct choice -- fluid cannot slip along a solid surface.  This is achieved
    by assigning the inlet first and the walls second.
    """
    geom = geom if geom is not None else mesh.geom
    coords = mesh.coords
    sets = mesh.sets
    dof_val = {}

    if u_exact is not None:
        #  Manufactured solution: constrain the entire boundary.
        on_bnd = (sets["inlet"] | sets["outlet"] | sets["wall_top"]
                  | sets["wall_bottom"] | sets["hole"] | sets["lid"]
                  | sets["noslip"])
        idx = np.where(on_bnd)[0]
        uu, vv = u_exact(coords[idx, 0], coords[idx, 1])
        uu = np.broadcast_to(np.asarray(uu, dtype=float), idx.shape)
        vv = np.broadcast_to(np.asarray(vv, dtype=float), idx.shape)
        for k, n in enumerate(idx):
            dof_val[2 * int(n)] = float(uu[k])
            dof_val[2 * int(n) + 1] = float(vv[k])
    else:
        #  Inlet first...
        for n in np.where(sets["inlet"])[0]:
            dof_val[2 * int(n)] = float(geom.inlet_velocity(coords[n, 1]))
            dof_val[2 * int(n) + 1] = 0.0
        #  ...then the moving lid, if any...
        for n in np.where(sets["lid"])[0]:
            dof_val[2 * int(n)] = float(geom.u_mean)
            dof_val[2 * int(n) + 1] = 0.0
        #  ...then no-slip walls LAST, so they win at shared corner nodes.
        for n in np.where(sets["noslip"])[0]:
            dof_val[2 * int(n)] = 0.0
            dof_val[2 * int(n) + 1] = 0.0

    dofs = np.array(sorted(dof_val), dtype=np.int64)
    vals = np.array([dof_val[int(d)] for d in dofs], dtype=float)
    return DirichletBC(dofs, vals, maps.n_dofs)


# =============================================================================
#  SECTION 4b -- PERIODIC CONSTRAINTS BY DOF IDENTIFICATION
# =============================================================================
#  WHY THIS EXISTS, AND WHY IT IS NOT A BOUNDARY CONDITION
#  ------------------------------------------------------
#  A fully-developed channel is streamwise-PERIODIC: the flow at the outlet is
#  the flow at the inlet, and there is no boundary there at all.  Modelling it
#  with traction-free ends invents one, and the invention is not harmless.
#  ``verification.operators.verify_natural_bc`` measures the cost: with the
#  physically correct stress-divergence viscous operator, a traction-free x-end
#  imposes
#
#      mu (dv/dx + du/dy) = 0   ->   du/dy = 0 at the end
#
#  i.e. ZERO WALL SHEAR, which is the largest term in the flow.  Measured against
#  the exact parabola on constant-mu Poiseuille: the Laplacian form is exact to
#  4e-14 (its own natural condition happens to be true for this flow), the
#  stress-divergence form is 6.5e-2 and does NOT converge, and prescribing the
#  ends instead drops it to 6.8e-14.  Removing the free boundary removes the
#  entire discrepancy.
#
#  So this is not a refinement of the channel case -- it is the difference
#  between solving the intended problem and solving a different one.
#
#  THE METHOD: MASTER-SLAVE ELIMINATION
#  ------------------------------------
#  Each slave dof s is identified with a master dof m:  u_s = u_m.  The discrete
#  system K u = F is then restricted to the master set by a rectangular
#  PROLONGATION matrix T with T[i, master(i)] = 1:
#
#      u = T u_reduced ,        T^T K T u_reduced = T^T F
#
#  Two properties make this the right construction rather than a penalty or a
#  Lagrange multiplier:
#
#    * T^T K T is EXACTLY the operator obtained by summing the slave row into the
#      master row and the slave column into the master column, which is what
#      periodicity means for a finite element assembly -- the two half-supports
#      of a periodic basis function are added.  Nothing is approximated.
#    * It is symmetric-preserving and introduces no parameter.  A penalty would
#      add one to tune, and a multiplier would enlarge and indefinite-ify a
#      system that is already a saddle point.
#
#  The reduced system is SMALLER, so the solution has to be prolonged back before
#  anything else in the package sees it.  That is the one asymmetry in the
#  interface and it is why ``apply`` and ``prolong`` come as a pair.
#
#  COMPOSITION WITH DIRICHLET IS THE SUBTLE PART
#  --------------------------------------------
#  A node can be both periodic and constrained -- the channel's corner nodes are
#  on a wall AND on the periodic face.  Applying the two eliminations in the
#  wrong order silently loses one of them.  The rule used here: Dirichlet FIRST
#  on the full system, then the periodic reduction.  A dof already pinned to a
#  value must not also be slaved to a master carrying a different value, so
#  ``PeriodicConstraint`` DROPS any pair whose slave is Dirichlet-constrained,
#  and records how many it dropped so the caller can see it happened.
#
#  Reference: [ZTN14] for the constraint-matrix form; the identification form is
#  standard and predates it.
# -----------------------------------------------------------------------------

class PeriodicConstraint:
    """Identification of slave dofs with master dofs,  u_slave = u_master.

    Built by :func:`periodic_pairs_x` for the common streamwise case; the
    constructor takes bare dof arrays so an arbitrary identification (spanwise,
    rotational, a droplet train) needs no new class.

    Attributes
    ----------
    n_dofs : int
        Size of the FULL system.
    master, slave : (n_pairs,) int arrays
        The identification, after chaining has been resolved and
        Dirichlet-constrained slaves have been dropped.
    n_dropped : int
        How many requested pairs were discarded because the slave was already
        Dirichlet-constrained.  Reported rather than silent: a case where every
        pair is dropped would otherwise look like a successful periodic run.
    """

    def __init__(self, master, slave, n_dofs, bc=None):
        master = np.asarray(master, dtype=np.int64).ravel()
        slave = np.asarray(slave, dtype=np.int64).ravel()
        if master.shape != slave.shape:
            raise ValueError(
                f"master and slave must have the same length; got "
                f"{master.size} and {slave.size}")
        if master.size and (master == slave).any():
            raise ValueError(
                "a dof cannot be its own master: the identification would be "
                "vacuous and would hide a mis-built pair list")

        self.n_dofs = int(n_dofs)
        self.n_dropped = 0

        #  ---- drop pairs whose SLAVE is Dirichlet-constrained -------------
        #  Keeping them would give one dof two different prescriptions, and the
        #  loser would depend on the order of elimination.
        if bc is not None and master.size:
            keep = ~bc.mask[slave]
            self.n_dropped = int((~keep).sum())
            master, slave = master[keep], slave[keep]

        if np.unique(slave).size != slave.size:
            raise ValueError(
                "a dof appears as a slave more than once, so it would be given "
                "two masters. Each slave must have exactly one.")

        #  ---- resolve chains  s -> m,  m -> m2  ---------------------------
        #  A slave whose master is itself a slave must be forwarded to the
        #  ultimate master, or T would not be a projection and the elimination
        #  would leave a residual coupling.  Corner nodes make this real rather
        #  than hypothetical: the top-right node is slaved in x, and on a doubly
        #  periodic domain its master is itself slaved in y.
        target = np.arange(self.n_dofs, dtype=np.int64)
        target[slave] = master
        #  Pointer doubling: log2(n) passes suffice and it cannot loop forever.
        for _ in range(int(np.ceil(np.log2(max(self.n_dofs, 2)))) + 1):
            nxt = target[target]
            if np.array_equal(nxt, target):
                break
            target = nxt
        else:
            raise ValueError(
                "the periodic identification contains a cycle: following "
                "masters never reaches a fixed point. Check that the two faces "
                "are not slaved to each other in both directions.")

        self.master = target[slave]
        self.slave = slave

        #  ---- the prolongation matrix T ----------------------------------
        self.is_slave = np.zeros(self.n_dofs, dtype=bool)
        self.is_slave[self.slave] = True
        self.kept = np.where(~self.is_slave)[0]
        self.n_reduced = self.kept.size

        #  Column index in the REDUCED system for every full dof: itself if it
        #  is a master, its master's column if it is a slave.
        col_of = np.full(self.n_dofs, -1, dtype=np.int64)
        col_of[self.kept] = np.arange(self.n_reduced)
        col_of[self.slave] = col_of[self.master]
        if (col_of < 0).any():
            raise ValueError(
                "a dof was left without a reduced column, which means a master "
                "was itself eliminated. Chain resolution should have prevented "
                "this; the pair list is inconsistent.")
        self.col_of = col_of

        self.T = sp.csr_matrix(
            (np.ones(self.n_dofs), (np.arange(self.n_dofs), col_of)),
            shape=(self.n_dofs, self.n_reduced))

    def __len__(self):
        return self.slave.size

    def apply(self, A, b):
        """Return the REDUCED system  (T^T A T, T^T b).

        Note the shape change: the result is ``n_reduced`` square, not
        ``n_dofs``.  :meth:`prolong` maps a reduced solution back, and every
        caller must use it -- a reduced vector handed to a routine expecting the
        full one is a length mismatch, which is the failure mode this shape
        change is deliberately loud about.
        """
        T = self.T
        return (T.T @ sp.csr_matrix(A) @ T).tocsr(), T.T @ np.asarray(b,
                                                                      dtype=float)

    def prolong(self, u_reduced):
        """Expand a reduced solution to the full dof vector,  u = T u_reduced."""
        u_reduced = np.asarray(u_reduced, dtype=float)
        if u_reduced.size != self.n_reduced:
            raise ValueError(
                f"expected a reduced vector of length {self.n_reduced}, got "
                f"{u_reduced.size}. A full-length vector here means prolong was "
                f"called on something that was never reduced.")
        return self.T @ u_reduced

    def periodicity_error(self, u_full):
        """max |u_slave - u_master| on the full vector.

        Zero BY CONSTRUCTION after ``prolong`` -- both entries are read from the
        same reduced column -- which is exactly why it is worth checking: a
        non-zero value means the solution did not come through this constraint,
        and that is a silent way to run a non-periodic case while believing
        otherwise.
        """
        if self.slave.size == 0:
            return 0.0
        u = np.asarray(u_full, dtype=float)
        return float(np.abs(u[self.slave] - u[self.master]).max())


def periodic_node_pairs_x(mesh, tol=1e-9):
    """Match nodes on the max-x face to nodes at the same y on the min-x face.

    Returns (master_nodes, slave_nodes), min-x being the master.  Factored out of
    :func:`periodic_pairs_x` because a SCALAR transport equation needs the same
    identification over a node-sized system -- the turbulence variables k, omega
    and nu_tilde are solved on ``mesh.n_nodes`` dofs, not on ``maps.n_dofs``, so
    they cannot reuse the velocity/pressure constraint.  One matcher, two
    consumers, rather than the same tolerance logic written twice.

    THE MATCH IS BY POSITION AND IS CHECKED, NOT ASSUMED.  A structured mesh with
    the same y-spacing on both faces matches exactly -- measured max |dy| = 0.0 on
    the plane channel -- but an unstructured mesh generally does NOT, and silently
    pairing mismatched nodes would produce a plausible, wrong answer rather than
    an error.  So a face-count mismatch or an unmatched node raises, with the
    worst offset in the message.  Genuinely non-conforming periodicity needs an
    interpolated (mortar) constraint, which this is not.
    """
    x, y = mesh.coords[:, 0], mesh.coords[:, 1]
    left = np.where(np.abs(x - x.min()) < tol)[0]
    right = np.where(np.abs(x - x.max()) < tol)[0]

    if left.size == 0:
        raise ValueError("no nodes found on either x-face; check the mesh")
    if left.size != right.size:
        raise ValueError(
            f"the two x-faces carry different node counts ({left.size} and "
            f"{right.size}), so they cannot be identified pointwise. A periodic "
            f"pair needs matching faces; use a structured mesh in the periodic "
            f"direction.")

    lo = left[np.argsort(y[left])]
    ro = right[np.argsort(y[right])]
    offset = np.abs(y[lo] - y[ro])
    if offset.max() > tol:
        raise ValueError(
            f"the x-faces are not node-conforming: worst y-offset is "
            f"{offset.max():.3e} against a tolerance of {tol:g}. Pairing these "
            f"would identify dofs at different heights, which produces a "
            f"plausible but wrong solution rather than an error later.")
    return lo, ro


def periodic_scalar_x(mesh, bc=None, tol=1e-9):
    """Streamwise-periodic identification for a NODE-sized scalar system.

    For the turbulence transport equations, which are assembled on
    ``mesh.n_nodes`` dofs with the node index serving as the dof index.  Without
    this, a periodic momentum solve would be paired with a non-periodic k/omega
    solve -- the velocity would close on itself and the eddy viscosity would not,
    which is a mismatch no single-field check would reveal.
    """
    lo, ro = periodic_node_pairs_x(mesh, tol=tol)
    return PeriodicConstraint(lo, ro, mesh.n_nodes, bc=bc)


def periodic_two_field_x(mesh, bc1=None, bc2=None, tol=1e-9):
    """Streamwise-periodic identification for a BLOCKED two-field system.

    ``scalar._two_field_system`` stacks the two equations as ``[phi1; phi2]`` with
    each block of length ``mesh.n_nodes``, so the identification is the node
    pairing applied twice: once at offset 0 and once at offset n.

    ``bc1``/``bc2`` are the two fields' Dirichlet masks, given as ``(nodes,
    values)`` pairs in the form ``newton_two_field`` already uses.  They are
    combined into one 2n-sized mask so a pair whose slave is pinned in EITHER
    field is dropped -- and dropped per field, not for both, since a node can be
    constrained in k and free in psi.  On the SST channel k is pinned at the wall
    and psi is pinned to a different wall value, so both are constrained there,
    but the two sets are not identical in general.

    NOT built by concatenating two PeriodicConstraint objects: chain resolution
    and the slave-uniqueness check have to see the whole 2n dof space at once, or
    a pair in one block could silently shadow one in the other.
    """
    lo, ro = periodic_node_pairs_x(mesh, tol=tol)
    n = mesh.n_nodes

    #  One combined Dirichlet mask over the stacked system, so the drop logic in
    #  PeriodicConstraint sees exactly the dofs that are actually pinned.
    combined = None
    if bc1 is not None or bc2 is not None:
        dofs = []
        if bc1 is not None:
            dofs.extend(int(i) for i in np.asarray(bc1[0]))
        if bc2 is not None:
            dofs.extend(n + int(i) for i in np.asarray(bc2[0]))
        dofs = np.unique(np.asarray(dofs, dtype=np.int64))
        combined = DirichletBC(dofs, np.zeros(dofs.size), 2 * n)

    master = np.concatenate([lo, n + lo])
    slave = np.concatenate([ro, n + ro])
    return PeriodicConstraint(master, slave, 2 * n, bc=combined)


def periodic_pairs_x(mesh, maps, bc=None, tol=1e-9):
    """Streamwise-periodic identification for a mesh with flat x-ends.

    Matches every node on the maximum-x face to the node at the same y on the
    minimum-x face, and returns a :class:`PeriodicConstraint` covering both
    velocity components and, where present, the pressure dof.

    MIN-X IS THE MASTER, by convention, so the retained dofs are the ones a
    reader expects to survive.  The matching itself, and its checks, are in
    :func:`periodic_node_pairs_x`.

    THE PRESSURE DOF IS INCLUDED, and that needs a word.  For a body-force-driven
    periodic channel the pressure itself IS periodic -- the driving is the body
    force, not a pressure drop -- so identifying the pressure dofs is correct.
    For a case driven by a mean pressure GRADIENT the pressure is periodic only
    after subtracting a linear part, and the constraint would then have to carry
    that jump. This routine does not, and says so rather than appearing general.
    """
    lo, ro = periodic_node_pairs_x(mesh, tol=tol)

    master, slave = [], []
    #  Velocity: both components, for every matched node.
    master.extend((2 * lo).tolist())
    slave.extend((2 * ro).tolist())
    master.extend((2 * lo + 1).tolist())
    slave.extend((2 * ro + 1).tolist())
    #  Pressure: only those face nodes that carry a pressure dof.  For P2
    #  velocity with P1 pressure the mid-side nodes do not, and indexing them
    #  into gdof_p would reach past the pressure block.
    if maps.p_offset is not None:
        lp = lo[lo < maps.n_p_nodes]
        rp = ro[ro < maps.n_p_nodes]
        if lp.size != rp.size:
            raise ValueError(
                f"the two x-faces carry different numbers of PRESSURE nodes "
                f"({lp.size} and {rp.size}); the velocity faces matched but the "
                f"pressure ones did not, which means the vertex numbering "
                f"differs between the faces")
        master.extend((maps.p_offset + lp).tolist())
        slave.extend((maps.p_offset + rp).tolist())

    return PeriodicConstraint(master, slave, maps.n_dofs, bc=bc)


def pin_pressure(maps, bc, node=0, value=0.0):
    """Pin one pressure dof to remove the hydrostatic null space.

    When no pressure level is set by a boundary condition -- an enclosed domain
    such as the lid-driven cavity, or a manufactured solution with velocity
    prescribed everywhere -- the pressure is determined only up to a constant.
    The matrix is then singular, and a direct solver will either fail or return
    an arbitrary member of the family.

    A do-nothing outflow fixes the level naturally, so this is NOT needed when an
    outlet is present.  Pinning anyway would over-constrain the problem.
    """
    if maps.p_offset is None:
        return bc                     # penalty formulation: no pressure dofs
    p_dof = maps.p_offset + int(node)
    if bc.mask[p_dof]:
        return bc
    dofs = np.append(bc.dofs, p_dof)
    vals = np.append(bc.values, float(value))
    return DirichletBC(dofs, vals, bc.n_dofs)


# =============================================================================
#  SECTION 5 -- SYSTEM ASSEMBLY PER FORMULATION
# =============================================================================

def assemble_stokes(mesh, maps, mu, formulation, lam=None, rho=1.0,
                    body_force=None, tau_scale=1.0, stress_div=False,
                    grad_div=0.0):
    """Assemble the steady STOKES system for the chosen formulation.

    Stokes (no convection) is the right first target: it is linear, so it
    isolates the assembly, the element pair and the boundary conditions from any
    nonlinear-iteration behaviour.  If the code cannot solve Stokes correctly it
    certainly cannot solve Navier-Stokes, and the failure would be far harder to
    localise.

    ``stress_div`` selects the full stress-divergence viscous operator instead of
    the Laplacian form.  It exists here so a VARIABLE-VISCOSITY manufactured
    solution can measure the two against each other in the linear setting, where
    an order loss cannot be blamed on a nonlinear iteration.  The two operators
    differ only when mu varies, so with constant mu this flag changes nothing
    that a divergence-free field can see.

    Returns (A, F) ready for the boundary conditions to be applied.
    """
    nvn = maps.vel_etype.n_nodes

    def _viscous_block():
        """The velocity-velocity viscous block, either form."""
        if stress_div:
            return stress_divergence_matrix(maps, mu)
        Kv = viscous_matrix(maps, mu)                      # (Ne, nvn, nvn)
        #  Expand the scalar block onto the two interleaved components.
        blk = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
        blk[:, 0::2, 0::2] = Kv
        blk[:, 1::2, 1::2] = Kv
        return blk

    #  grad-div, added here as well as in ``solver.assemble_full`` so the LINEAR
    #  verification path can measure it.  That matters: grad-div is consistent, so
    #  it must not change the observed MMS order, and proving that in the Stokes
    #  setting removes any nonlinear-iteration confound from the claim.
    def _grad_div_block():
        if not grad_div:
            return None
        if formulation is Formulation.PENALTY:
            raise ValueError(
                "grad_div is not meaningful with the PENALTY formulation: lam "
                "already multiplies INT (div u)(div v). Use MIXED or SUPG_PSPG.")
        return grad_div_matrix(maps, grad_div)

    if formulation is Formulation.PENALTY:
        #  Velocity only: viscous term (full integration) + penalty (reduced).
        A_vv = _viscous_block()
        A_vv += penalty_matrix(maps, lam)
        A = maps.scatter({"vv": A_vv})

    elif formulation in (Formulation.MIXED, Formulation.SUPG_PSPG):
        A_vv = _viscous_block()
        gd = _grad_div_block()
        if gd is not None:
            A_vv = A_vv + gd

        B = gradient_matrix(maps)                         # (Ne, npn, 2nvn)
        blocks = {"vv": A_vv,
                  "pv": B,                                # continuity rows
                  "vp": np.transpose(B, (0, 2, 1))}       # pressure gradient

        if formulation is Formulation.SUPG_PSPG:
            #  For Stokes the convective part of tau vanishes, leaving the
            #  diffusive limit tau ~ h^2/(4 nu).  This is the standard
            #  Stokes-limit PSPG parameter.
            #  Stokes-limit PSPG parameter.  See tau_pspg_stokes for the
            #  dimensional argument -- it must scale as h^2/mu (DYNAMIC
            #  viscosity), and getting that wrong is invisible at mu = 1.
            tau = tau_scale * tau_pspg_stokes(maps, mu, rho)
            _, L = pspg_matrices(maps, tau)
            #  NEGATED: the PSPG term perturbs the continuity row, and B already
            #  carries a minus sign.  See the sign note in pspg_matrices.
            blocks["pp"] = -L

        A = maps.scatter(blocks)

    else:
        raise NotImplementedError(
            f"formulation {formulation.value} is not yet implemented in "
            f"assemble_stokes; currently available: PENALTY, MIXED, SUPG_PSPG")

    F = np.zeros(maps.n_dofs)
    if body_force is not None:
        F[:maps.n_vel_dofs] += body_force_vector(maps, body_force, rho)
    return A, F


# =============================================================================
#  SECTION 6 -- SELF-TEST
# =============================================================================
#  Each check below targets a property that must hold IDENTICALLY, so a failure
#  is unambiguous rather than a matter of judgement.  This is the same philosophy
#  as the element and mesh self-tests.
# -----------------------------------------------------------------------------

def _self_test(verbose=True):
    """Verify the assembly kernel against exactly-known properties."""
    from ..config import Geometry, MeshType
    from . import mesh as meshmod

    ok = True
    if verbose:
        print("=" * 78)
        print("  ASSEMBLY KERNEL SELF-TEST")
        print("=" * 78)

    #  A small mesh on the unit square; the geometry is irrelevant here, only
    #  the algebra is under test.
    m = meshmod.generate(Geometry.UNIT_SQUARE, MeshType.STRUCTURED_QUAD,
                         "Q1", h_target=0.25)
    maps = AssemblyMaps(m, pressure_element=el.ELEMENTS["Q1"])

    # ---- 1. total mass equals the domain area -------------------------
    #  sum_ab M_ab = INT 1 dOmega, because the basis is a partition of unity.
    M = mass_matrix(maps, rho=1.0)
    total = M.sum()
    exact = 1.0
    err = abs(total - exact)
    ok &= err < 1e-12
    if verbose:
        print(f"  total mass = domain area      : {total:.14f} vs {exact:.14f}"
              f"   [{'OK' if err < 1e-12 else 'FAIL'}]")

    # ---- 2. stiffness annihilates a constant field --------------------
    #  K u = 0 for u = const, because grad(const) = 0.  This is the discrete
    #  statement that a rigid translation stores no viscous energy, and it is a
    #  direct consequence of the partition of unity.
    K = viscous_matrix(maps, mu=1.0)
    rowsum = np.abs(K.sum(axis=2)).max()
    ok &= rowsum < 1e-12
    if verbose:
        print(f"  stiffness kills a constant    : max|row sum| = {rowsum:.3e}"
              f"   [{'OK' if rowsum < 1e-12 else 'FAIL'}]")

    # ---- 3. stiffness is symmetric ------------------------------------
    asym = np.abs(K - np.transpose(K, (0, 2, 1))).max()
    ok &= asym < 1e-14
    if verbose:
        print(f"  stiffness symmetric           : max asymmetry = {asym:.3e}"
              f"   [{'OK' if asym < 1e-14 else 'FAIL'}]")

    # ---- 4. stress-divergence form: two exact properties ---------------
    #  (a) A SOLID-BODY ROTATION produces no viscous stress.  For u = (-y, x)
    #      the strain rate grad u + grad u^T vanishes identically, so the
    #      stress-divergence operator must return exactly zero.  This is a
    #      strong, physically meaningful check that no amount of eyeballing a
    #      contour plot would provide.
    #
    #  (b) The stress-divergence and Laplacian forms agree AT INTERIOR NODES for
    #      a divergence-free field.  They do NOT agree everywhere: the two differ
    #      by  INT dN_a/dx_j du_j/dx_i, which integrates by parts to
    #      -INT N_a d/dx_i(div u) + INT_Gamma N_a (du_j/dx_i) n_j.  The volume
    #      part vanishes when div u = 0, but the BOUNDARY part does not -- and it
    #      is nonzero exactly at nodes whose basis function touches the boundary.
    #      An earlier version of this test compared the two forms over ALL nodes
    #      and failed for that reason; the test was wrong, not the code.
    Ksd = stress_divergence_matrix(maps, mu=1.0)
    nvn = maps.vel_etype.n_nodes
    xy = m.element_coords()
    #  u = (-y, x): divergence-free, linear (so it lies in the Q1 space exactly),
    #  and a pure rotation.
    ue = np.empty((maps.Ne, 2 * nvn))
    ue[:, 0::2] = -xy[:, :, 1]
    ue[:, 1::2] = xy[:, :, 0]

    rot = np.abs(np.einsum("eab,eb->ea", Ksd, ue)).max()
    ok &= rot < 1e-12
    if verbose:
        print(f"  stress-div: no stress in rotation"
              f": max = {rot:.3e}   [{'OK' if rot < 1e-12 else 'FAIL'}]")

    #  Assemble both globally and compare on the free interior dofs only.
    Klap_blk = np.zeros_like(Ksd)
    Klap_blk[:, 0::2, 0::2] = K
    Klap_blk[:, 1::2, 1::2] = K
    A_sd = maps.scatter({"vv": Ksd}, shape=maps.n_vel_dofs)
    A_lap = maps.scatter({"vv": Klap_blk}, shape=maps.n_vel_dofs)

    #  Global nodal values of the same field.
    u_glob = np.empty(maps.n_vel_dofs)
    u_glob[0::2] = -m.coords[:, 1]
    u_glob[1::2] = m.coords[:, 0]

    #  Interior nodes: those on no boundary set.  Their basis functions vanish on
    #  the boundary, so the boundary term that separates the two forms is absent.
    s = m.sets
    on_bnd = (s["inlet"] | s["outlet"] | s["wall_top"] | s["wall_bottom"]
              | s["hole"] | s["lid"] | s["noslip"])
    interior = np.zeros(maps.n_vel_dofs, dtype=bool)
    interior[0::2] = ~on_bnd
    interior[1::2] = ~on_bnd

    d_sd = A_sd.dot(u_glob)[interior]
    d_lap = A_lap.dot(u_glob)[interior]
    agree = float(np.abs(d_sd - d_lap).max()) if interior.any() else 0.0
    ok &= agree < 1e-12
    if verbose:
        print(f"  stress-div == Laplacian (interior, div-free)"
              f": max diff = {agree:.3e}"
              f"   [{'OK' if agree < 1e-12 else 'FAIL'}]")

    # ---- 5. convection annihilates a constant field -------------------
    #  C u = 0 for u = const, for the same reason as the stiffness.
    u_uniform = np.zeros(maps.n_vel_dofs)
    u_uniform[0::2] = 1.0
    C = convection_matrix(maps, u_uniform, rho=1.0)
    crow = np.abs(C.sum(axis=2)).max()
    ok &= crow < 1e-12
    if verbose:
        print(f"  convection kills a constant   : max|row sum| = {crow:.3e}"
              f"   [{'OK' if crow < 1e-12 else 'FAIL'}]")

    # ---- 6. skew form is genuinely skew-symmetric ---------------------
    Cs = convection_matrix(maps, u_uniform, rho=1.0, form="skew")
    sk = np.abs(Cs + np.transpose(Cs, (0, 2, 1))).max()
    ok &= sk < 1e-14
    if verbose:
        print(f"  skew convection is skew       : max|C + C^T| = {sk:.3e}"
              f"   [{'OK' if sk < 1e-14 else 'FAIL'}]")

    # ---- 7. penalty matrix is symmetric positive semi-definite --------
    P = penalty_matrix(maps, lam=1.0)
    pasym = np.abs(P - np.transpose(P, (0, 2, 1))).max()
    eigmin = min(float(np.linalg.eigvalsh(P[e]).min())
                 for e in range(min(maps.Ne, 20)))
    ok &= pasym < 1e-14 and eigmin > -1e-10
    if verbose:
        print(f"  penalty SPSD                  : asym = {pasym:.2e}, "
              f"min eig = {eigmin:.2e}"
              f"   [{'OK' if pasym < 1e-14 and eigmin > -1e-10 else 'FAIL'}]")

    # ---- 8. penalty uses the REDUCED rule -----------------------------
    #  A Q1 penalty block integrated at one point has rank <= 2 (one divergence
    #  constraint x 2 components); full 2x2 integration would give rank 8 and
    #  lock the element.  Checking the rank verifies the reduced rule is
    #  actually in use -- a property no amount of eyeballing the output reveals.
    rank = np.linalg.matrix_rank(P[0], tol=1e-8 * np.abs(P[0]).max())
    ok &= rank <= 2
    if verbose:
        print(f"  penalty is under-integrated   : element rank = {rank} "
              f"(must be <= 2 for Q1)   [{'OK' if rank <= 2 else 'FAIL'}]")

    # ---- 9. body force reproduces an exact integral -------------------
    #  For f = 1 the total load is INT 1 dOmega = area.
    F = body_force_vector(maps, (1.0, 0.0))
    ferr = abs(F[0::2].sum() - 1.0)
    ok &= ferr < 1e-12
    if verbose:
        print(f"  consistent load = area        : {F[0::2].sum():.14f}"
              f"   [{'OK' if ferr < 1e-12 else 'FAIL'}]")

    # ---- 10. Dirichlet elimination returns the prescribed values ------
    A = maps.scatter({"vv": np.zeros((maps.Ne, 2 * nvn, 2 * nvn))})
    A = A + sp.eye(maps.n_dofs, format="csr")
    b = np.zeros(maps.n_dofs)
    bc = DirichletBC(np.array([0, 5]), np.array([2.5, -1.5]), maps.n_dofs)
    Abc, bbc = bc.apply(A, b)
    from scipy.sparse.linalg import spsolve
    sol = spsolve(Abc.tocsc(), bbc)
    bcerr = max(abs(sol[0] - 2.5), abs(sol[5] + 1.5))
    ok &= bcerr < 1e-12
    if verbose:
        print(f"  Dirichlet values imposed      : max error = {bcerr:.3e}"
              f"   [{'OK' if bcerr < 1e-12 else 'FAIL'}]")

    if verbose:
        print("-" * 78)
        print(f"  >>> ASSEMBLY KERNEL {'VERIFIED' if ok else 'FAILED'} <<<")
        print("=" * 78)
    return ok


if __name__ == "__main__":
    _self_test()
