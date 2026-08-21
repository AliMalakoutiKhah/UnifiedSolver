# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.elements -- ELEMENT LIBRARY: SHAPE FUNCTIONS, QUADRATURE, MAPPING
================================================================================

WHY THIS MODULE EXISTS
----------------------
Every finite element computation reduces to the same three questions, asked once
per element and once per quadrature point:

  1.  What are the basis functions here?            -> shape()
  2.  What are their PHYSICAL derivatives here?     -> isoparametric mapping
  3.  How do I integrate over this element?         -> quadrature rule

This module answers all three for five element families, in a way that is
uniform enough that the assembly kernel never needs to know which element it is
using.  That uniformity is the whole point: it is what allows one solver to
offer Q1, Q2, P1, P2 and MINI without five copies of the assembly code.

THE ISOPARAMETRIC IDEA
----------------------
Element integrals are defined over physical elements of arbitrary shape, but the
shape functions are only convenient on a fixed REFERENCE element.  The
isoparametric device is to use the SAME basis to interpolate both the geometry
and the unknown field:

    x(xi) = sum_a N_a(xi) x_a ,      u(xi) = sum_a N_a(xi) u_a

The chain rule then converts reference derivatives to physical ones through the
Jacobian of the map,

    J = dx/dxi ,    grad_x N = J^{-T} grad_xi N ,    dOmega = det(J) dxi

so all integration happens on the reference element.  det(J) > 0 everywhere is
required; a non-positive value means the element is inverted or degenerate and
the computation is meaningless.  [Hutton04 Ch.6] [Bathe96 Ch.5]

A CONSEQUENCE WORTH UNDERSTANDING (this drives the primary geometry choice)
---------------------------------------------------------------------------
Because the geometry is interpolated by the SAME basis as the solution, the
element ORDER determines how well a curved boundary is represented.  A Q1 or P1
element has straight sides, so a circle becomes a polygon; the geometric error
is O(h^2) and it contributes to the drag coefficient just as surely as the
discretisation error does.  A Q2 or P2 element has curved sides and represents
the circle to O(h^3).  On a square block this distinction is invisible -- both
represent straight edges exactly -- which is precisely why the cylinder was
chosen as the primary benchmark geometry.  [SchaferTurek96]

ELEMENT FAMILIES PROVIDED
-------------------------
    Q1      4-node bilinear quadrilateral       velocity (equal-order), pressure
    Q2      9-node biquadratic quadrilateral    velocity (Taylor-Hood)
    P1      3-node linear triangle              velocity (equal-order), pressure
    P2      6-node quadratic triangle           velocity (Taylor-Hood)
    P1B     4-node MINI (P1 + interior bubble)  velocity (cheapest stable pair)

CONVENTIONS
-----------
Reference quadrilateral:  (xi, eta) in [-1, 1] x [-1, 1], nodes counter-clockwise
Reference triangle:       (xi, eta) with xi >= 0, eta >= 0, xi + eta <= 1,
                          area 1/2, vertices (0,0), (1,0), (0,1)

Counter-clockwise ordering is not cosmetic: it is what makes det(J) positive.

References
----------
[Hutton04]        Q1 shape functions, isoparametric mapping, Gauss quadrature
[Bathe96]         isoparametric element theory, integration orders
[ZienkiewiczV1]   element families, completeness and compatibility
[TaylorHood73]    the Q2/Q1 and P2/P1 stable pairs
[Reddy19]         element interpolation theory

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np

from ..config import ElementPair


# =============================================================================
#  SECTION 1 -- QUADRATURE RULES
# =============================================================================
#  A quadrature rule approximates an integral by a weighted sum of point values:
#
#      INT_ref f(xi) dxi  ~=  sum_g w_g f(xi_g)
#
#  A rule is said to have DEGREE d if it integrates every polynomial of total
#  degree <= d exactly.  Choosing the degree is a real decision, not a detail:
#  too low and the element matrices are wrong; too high and effort is wasted; and
#  in one specific case -- the penalty term -- DELIBERATELY choosing too low a
#  degree is what makes the method work at all (selective reduced integration,
#  which relaxes the incompressibility constraint enough to avoid volumetric
#  locking).  [ZTN14 Ch.4] [ReddyGartling10]
# -----------------------------------------------------------------------------

def gauss_legendre_1d(n):
    """Return (points, weights) of the n-point Gauss-Legendre rule on [-1, 1].

    Exact for polynomials of degree <= 2n - 1, which is the defining property of
    Gauss-Legendre: n points buy 2n degrees of freedom (n abscissae + n weights),
    hence 2n exactness conditions.

    NumPy provides these to machine precision, so we do not hand-code the
    tabulated values -- hand-typed abscissae are a classic source of silent
    low-order error.
    """
    pts, wts = np.polynomial.legendre.leggauss(n)
    return pts, wts


def quad_rule(n_per_dim):
    """Tensor-product Gauss rule on the reference quadrilateral [-1,1]^2.

    Parameters
    ----------
    n_per_dim : int
        Points in each direction.  The rule is exact for polynomials of degree
        <= 2*n_per_dim - 1 in EACH variable separately.

    Returns
    -------
    points : (ngp, 2) array
    weights : (ngp,) array   -- these already include the 2-D product, and sum
        to 4, the area of the reference square.

    Common choices in this solver:
        1x1  degree 1  -- the reduced rule for the penalty term
        2x2  degree 3  -- full integration for Q1
        3x3  degree 5  -- full integration for Q2
    """
    p, w = gauss_legendre_1d(n_per_dim)
    #  meshgrid with 'ij' so the point ordering is deterministic and reproducible
    XI, ETA = np.meshgrid(p, p, indexing="ij")
    WX, WE = np.meshgrid(w, w, indexing="ij")
    points = np.column_stack([XI.ravel(), ETA.ravel()])
    weights = (WX * WE).ravel()
    return points, weights


#  ---------------------------------------------------------------------------
#  Symmetric quadrature rules for the reference triangle.
#
#  Triangles have no tensor-product structure, so the rules are tabulated
#  symmetric point sets rather than products of 1-D rules.  Each rule below is
#  stated as (barycentric-style coordinates, weights) with the weights summing
#  to 1/2 -- the AREA of the reference triangle -- so that integrating f = 1
#  returns the area, which is the first thing to check.
#
#  The 4-point degree-3 rule has a NEGATIVE centroid weight.  That is correct and
#  well known, not a typo: negative weights are permitted, though they can
#  produce a negative "mass" for a positive integrand, which is why the 6-point
#  rule is preferred when positivity matters.
#  ---------------------------------------------------------------------------

def tri_rule(degree):
    """Symmetric quadrature on the reference triangle, exact to `degree`.

    Parameters
    ----------
    degree : int in {1, 2, 3, 4, 5}
        Polynomial degree integrated exactly.

    Returns
    -------
    points : (ngp, 2) array of (xi, eta)
    weights : (ngp,) array summing to 1/2

    Guidance on choosing the degree.  For a mass matrix built from degree-p
    shape functions the integrand has degree 2p, so P1 mass needs degree 2 and
    P2 mass needs degree 4.  A stiffness matrix loses one order per derivative,
    so P1 stiffness has a CONSTANT integrand (degree 0) and one point suffices.
    """
    if degree <= 1:
        #  Degree 1: the centroid rule.  Exact for linear integrands, which is
        #  enough for the P1 stiffness matrix (whose integrand is constant).
        pts = np.array([[1.0 / 3.0, 1.0 / 3.0]])
        wts = np.array([0.5])

    elif degree == 2:
        #  Degree 2: three points at the "interior midpoints".  This is the
        #  standard rule for a P1 mass matrix.
        a = 1.0 / 6.0
        b = 2.0 / 3.0
        pts = np.array([[a, a], [b, a], [a, b]])
        wts = np.full(3, 1.0 / 6.0)

    elif degree == 3:
        #  Degree 3: four points, centroid weight NEGATIVE (see note above).
        pts = np.array([[1.0 / 3.0, 1.0 / 3.0],
                        [0.6, 0.2], [0.2, 0.6], [0.2, 0.2]])
        wts = np.array([-27.0 / 96.0, 25.0 / 96.0, 25.0 / 96.0, 25.0 / 96.0])

    elif degree == 4:
        #  Degree 4: six points in two symmetric orbits.  All weights positive,
        #  which is why this is preferred over the 4-point rule.
        a1, w1 = 0.445948490915965, 0.223381589678011
        a2, w2 = 0.091576213509771, 0.109951743655322
        pts = np.array([
            [a1, a1], [1.0 - 2.0 * a1, a1], [a1, 1.0 - 2.0 * a1],
            [a2, a2], [1.0 - 2.0 * a2, a2], [a2, 1.0 - 2.0 * a2],
        ])
        #  Tabulated weights are normalised to sum to 1; scale to the area 1/2.
        wts = 0.5 * np.array([w1, w1, w1, w2, w2, w2])

    elif degree == 5:
        #  Degree 5: seven points -- centroid plus two orbits.  The workhorse
        #  rule for P2 elements (a P2 mass matrix integrand has degree 4, and
        #  curved P2 geometry pushes it higher).
        a1, w1 = 0.470142064105115, 0.132394152788506
        a2, w2 = 0.101286507323456, 0.125939180544827
        pts = np.array([
            [1.0 / 3.0, 1.0 / 3.0],
            [a1, a1], [1.0 - 2.0 * a1, a1], [a1, 1.0 - 2.0 * a1],
            [a2, a2], [1.0 - 2.0 * a2, a2], [a2, 1.0 - 2.0 * a2],
        ])
        wts = 0.5 * np.array([0.225, w1, w1, w1, w2, w2, w2])

    else:
        raise ValueError(
            f"triangle quadrature degree {degree} not tabulated "
            f"(available: 1-5). Higher degrees are rarely needed in 2-D; if you "
            f"need one, add a published symmetric rule rather than improvising."
        )

    return pts, wts


# =============================================================================
#  SECTION 2 -- SHAPE FUNCTIONS
# =============================================================================
#  Each family provides two functions with identical signatures:
#
#      shape(xi, eta)       -> N     of shape (n_nodes,)
#      shape_grad(xi, eta)  -> dN    of shape (n_nodes, 2), columns [d/dxi, d/deta]
#
#  Every family satisfies two properties that the self-test at the bottom of
#  this module checks numerically:
#
#    PARTITION OF UNITY      sum_a N_a = 1
#        Guarantees the element can represent a constant field exactly -- and
#        hence a rigid translation.  This is part of the COMPLETENESS requirement
#        for convergence.  [ZienkiewiczV1]
#
#    CARDINAL (KRONECKER) PROPERTY   N_a(node_b) = delta_ab
#        Makes the coefficients nodal VALUES rather than abstract amplitudes,
#        which is what lets Dirichlet conditions be imposed by simply setting a
#        degree of freedom.
#
#  A corollary of partition of unity, also checked: sum_a grad N_a = 0.
# -----------------------------------------------------------------------------

# ---- Q1: 4-node bilinear quadrilateral --------------------------------------
#
#         eta
#          ^
#     4----|----3          N_a = 1/4 (1 + xi_a xi)(1 + eta_a eta)
#     |    |    |
#    -+----+----+--> xi    with (xi_a, eta_a) the node's own reference position.
#     |    |    |
#     1---------2
#
#  The basis is complete through the linear polynomials and adds the bilinear
#  cross term xi*eta.  It therefore reproduces constant and linear gradients
#  exactly, which is all a viscous velocity field needs at lowest order.

_Q1_NODES = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])


def q1_shape(xi, eta):
    """Q1 bilinear shape functions at a reference point."""
    s, t = _Q1_NODES[:, 0], _Q1_NODES[:, 1]
    return 0.25 * (1.0 + s * xi) * (1.0 + t * eta)


def q1_shape_grad(xi, eta):
    """Q1 reference-coordinate gradients, shape (4, 2)."""
    s, t = _Q1_NODES[:, 0], _Q1_NODES[:, 1]
    dN = np.empty((4, 2))
    dN[:, 0] = 0.25 * s * (1.0 + t * eta)      # d/dxi
    dN[:, 1] = 0.25 * t * (1.0 + s * xi)       # d/deta
    return dN


# ---- Q2: 9-node biquadratic quadrilateral -----------------------------------
#
#     4----7----3       Node order: 4 corners, then 4 mid-sides, then centre.
#     |         |       Built as a tensor product of the 1-D quadratic Lagrange
#     8    9    6       basis on nodes {-1, 0, +1}:
#     |         |
#     1----5----2           L_{-1}(s) = s(s-1)/2
#                           L_{ 0}(s) = 1 - s^2
#                           L_{+1}(s) = s(s+1)/2
#
#  Q2 represents quadratic fields exactly and, crucially for the cylinder,
#  represents CURVED element edges: the mid-side node may be moved off the
#  chord, so the element boundary follows the geometry to O(h^3).

_Q2_NODES = np.array([
    [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0],      # corners 1-4
    [0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0],        # mid-sides 5-8
    [0.0, 0.0],                                              # centre 9
])


def _lag2(s, node):
    """1-D quadratic Lagrange basis value at `s` for a node at -1, 0 or +1."""
    if node == -1.0:
        return 0.5 * s * (s - 1.0)
    if node == 1.0:
        return 0.5 * s * (s + 1.0)
    return 1.0 - s * s                       # node == 0


def _dlag2(s, node):
    """Derivative of the 1-D quadratic Lagrange basis."""
    if node == -1.0:
        return s - 0.5
    if node == 1.0:
        return s + 0.5
    return -2.0 * s                          # node == 0


def q2_shape(xi, eta):
    """Q2 biquadratic shape functions, shape (9,)."""
    N = np.empty(9)
    for a in range(9):
        sa, ta = _Q2_NODES[a]
        N[a] = _lag2(xi, sa) * _lag2(eta, ta)
    return N


def q2_shape_grad(xi, eta):
    """Q2 reference-coordinate gradients, shape (9, 2)."""
    dN = np.empty((9, 2))
    for a in range(9):
        sa, ta = _Q2_NODES[a]
        dN[a, 0] = _dlag2(xi, sa) * _lag2(eta, ta)
        dN[a, 1] = _lag2(xi, sa) * _dlag2(eta, ta)
    return dN


# ---- P1: 3-node linear triangle ---------------------------------------------
#
#     3 (0,1)          Barycentric (area) coordinates:
#     |\                   L1 = 1 - xi - eta,  L2 = xi,  L3 = eta
#     | \              These ARE the shape functions.  Their gradients are
#     |  \             CONSTANT over the element, so a P1 stiffness matrix has a
#     1---2            constant integrand and one quadrature point is exact.
#   (0,0) (1,0)

def p1_shape(xi, eta):
    """P1 linear triangle shape functions (the barycentric coordinates)."""
    return np.array([1.0 - xi - eta, xi, eta])


def p1_shape_grad(xi, eta):
    """P1 gradients, shape (3, 2).  Constant -- independent of (xi, eta)."""
    return np.array([[-1.0, -1.0],
                     [1.0, 0.0],
                     [0.0, 1.0]])


# ---- P2: 6-node quadratic triangle ------------------------------------------
#
#     3                Vertices 1-3, mid-sides 4-6 (4 on edge 1-2, 5 on 2-3,
#     |\               6 on 3-1).  In barycentric coordinates:
#     6 5                  vertex a:    N_a = L_a (2 L_a - 1)
#     |  \                 mid-side ab: N_ab = 4 L_a L_b
#     1-4-2
#
#  Like Q2, P2 admits curved edges by displacing the mid-side nodes.

def p2_shape(xi, eta):
    """P2 quadratic triangle shape functions, shape (6,)."""
    L1 = 1.0 - xi - eta
    L2 = xi
    L3 = eta
    return np.array([
        L1 * (2.0 * L1 - 1.0),      # vertex 1
        L2 * (2.0 * L2 - 1.0),      # vertex 2
        L3 * (2.0 * L3 - 1.0),      # vertex 3
        4.0 * L1 * L2,              # mid-side 1-2
        4.0 * L2 * L3,              # mid-side 2-3
        4.0 * L3 * L1,              # mid-side 3-1
    ])


def p2_shape_grad(xi, eta):
    """P2 reference gradients, shape (6, 2).

    Derived by the chain rule through the barycentric coordinates, whose own
    derivatives are dL1 = (-1,-1), dL2 = (1,0), dL3 = (0,1).
    """
    L1 = 1.0 - xi - eta
    L2 = xi
    L3 = eta
    dL1 = np.array([-1.0, -1.0])
    dL2 = np.array([1.0, 0.0])
    dL3 = np.array([0.0, 1.0])
    dN = np.empty((6, 2))
    dN[0] = (4.0 * L1 - 1.0) * dL1
    dN[1] = (4.0 * L2 - 1.0) * dL2
    dN[2] = (4.0 * L3 - 1.0) * dL3
    dN[3] = 4.0 * (L1 * dL2 + L2 * dL1)
    dN[4] = 4.0 * (L2 * dL3 + L3 * dL2)
    dN[5] = 4.0 * (L3 * dL1 + L1 * dL3)
    return dN


# ---- P1B: MINI element (P1 + interior bubble) -------------------------------
#
#  The MINI element enriches the linear velocity space with a single interior
#  "bubble" that vanishes on the element boundary:
#
#      b = 27 L1 L2 L3        (equals 1 at the centroid, 0 on all three edges)
#
#  Why bother?  P1/P1 is NOT inf-sup stable, so a mixed formulation on it admits
#  chequerboard pressure modes.  Adding the bubble to the VELOCITY space alone is
#  the minimal enrichment that restores inf-sup stability -- hence "MINI".  It is
#  the cheapest stable triangular pair, and the bubble degree of freedom can be
#  condensed out at element level because it couples to nothing outside.
#  [Elman14] [GreshoSani00]
#
#  Nodal basis with the 4th node at the centroid: subtracting b/3 from each
#  vertex function makes it vanish at the centroid while preserving partition of
#  unity, since sum(L_a - b/3) + b = 1 - b + b = 1.

def p1b_shape(xi, eta):
    """MINI (P1 + bubble) shape functions, shape (4,): 3 vertices + centroid."""
    L1 = 1.0 - xi - eta
    L2 = xi
    L3 = eta
    b = 27.0 * L1 * L2 * L3
    return np.array([L1 - b / 3.0, L2 - b / 3.0, L3 - b / 3.0, b])


def p1b_shape_grad(xi, eta):
    """MINI reference gradients, shape (4, 2)."""
    L1 = 1.0 - xi - eta
    L2 = xi
    L3 = eta
    dL1 = np.array([-1.0, -1.0])
    dL2 = np.array([1.0, 0.0])
    dL3 = np.array([0.0, 1.0])
    #  product rule on b = 27 L1 L2 L3
    db = 27.0 * (dL1 * L2 * L3 + L1 * dL2 * L3 + L1 * L2 * dL3)
    dN = np.empty((4, 2))
    dN[0] = dL1 - db / 3.0
    dN[1] = dL2 - db / 3.0
    dN[2] = dL3 - db / 3.0
    dN[3] = db
    return dN


# =============================================================================
#  SECTION 3 -- ELEMENT DESCRIPTORS
# =============================================================================
#  A small record bundling everything the assembly kernel needs to know about an
#  element family.  Assembly then works generically: it asks the descriptor for
#  shape values and a quadrature rule, and never branches on the element type.
# -----------------------------------------------------------------------------

class ElementType:
    """Descriptor for one element family.

    Attributes
    ----------
    name : str            short label, e.g. "Q2"
    cell_shape : str      "quad" or "tri"
    n_nodes : int         nodes (and hence local basis functions) per element
    order : int           polynomial order; 1 = straight sides, 2 = curved
    ref_nodes : (n,2)     reference coordinates of the nodes
    shape, shape_grad     the two basis functions defined above
    """

    def __init__(self, name, cell_shape, n_nodes, order, ref_nodes,
                 shape_fn, grad_fn, n_vertices):
        self.name = name
        self.cell_shape = cell_shape
        self.n_nodes = n_nodes
        self.order = order
        self.ref_nodes = ref_nodes
        self.shape = shape_fn
        self.shape_grad = grad_fn
        #  Number of GEOMETRIC vertices (3 for any triangle, 4 for any quad).
        #  This differs from n_nodes for higher-order elements and is what the
        #  mesh generator and the plotting code care about.
        self.n_vertices = n_vertices

    def __repr__(self):
        return (f"ElementType({self.name}, {self.cell_shape}, "
                f"{self.n_nodes} nodes, order {self.order})")

    # -- quadrature selection ------------------------------------------------

    def default_rule(self, purpose="full"):
        """Return (points, weights) appropriate to this element and purpose.

        purpose
        -------
        "full"     integrate the mass/stiffness integrands accurately
        "reduced"  DELIBERATELY under-integrate -- used only for the penalty
                   term, where full integration would over-constrain the
                   velocity field and lock the element  [ReddyGartling10]
        "mass"     a rule exact for the degree-2p mass integrand

        The distinction between "full" and "reduced" is the selective reduced
        integration that makes the penalty formulation work; see the module
        docstring of femlib.config for why it matters.
        """
        if self.cell_shape == "quad":
            if purpose == "reduced":
                #  One point for Q1, 2x2 for Q2: in each case one order below
                #  full, which is the classical selective-reduced choice.
                return quad_rule(1 if self.order == 1 else 2)
            if purpose == "mass":
                return quad_rule(self.order + 1)
            return quad_rule(2 if self.order == 1 else 3)
        else:
            if purpose == "reduced":
                return tri_rule(1)
            if purpose == "mass":
                return tri_rule(2 if self.order == 1 else 4)
            #  P1 gradients are constant -> degree 1 suffices for stiffness;
            #  P2 needs degree 4 (and 5 is used for safety on curved elements).
            return tri_rule(2 if self.order == 1 else 5)

    def evaluate_at(self, points):
        """Pre-evaluate shape data at a set of reference points.

        Returns
        -------
        N : (ngp, n_nodes)
        dN : (ngp, n_nodes, 2)

        Assembly calls this ONCE per rule and reuses the result for every
        element, because reference-frame values are identical everywhere -- only
        the per-element Jacobian differs.  This is the single most effective
        optimisation in a finite element code.
        """
        ngp = points.shape[0]
        N = np.empty((ngp, self.n_nodes))
        dN = np.empty((ngp, self.n_nodes, 2))
        for g, (xi, eta) in enumerate(points):
            N[g] = self.shape(xi, eta)
            dN[g] = self.shape_grad(xi, eta)
        return N, dN


#  The registry.  Adding an element family means adding one entry here and the
#  two functions above; nothing else in the solver changes.
ELEMENTS = {
    "Q1": ElementType("Q1", "quad", 4, 1, _Q1_NODES, q1_shape, q1_shape_grad, 4),
    "Q2": ElementType("Q2", "quad", 9, 2, _Q2_NODES, q2_shape, q2_shape_grad, 4),
    "P1": ElementType("P1", "tri", 3, 1,
                      np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
                      p1_shape, p1_shape_grad, 3),
    "P2": ElementType("P2", "tri", 6, 2,
                      np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0],
                                [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]),
                      p2_shape, p2_shape_grad, 3),
    "P1B": ElementType("P1B", "tri", 4, 1,
                       np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0],
                                 [1.0 / 3.0, 1.0 / 3.0]]),
                       p1b_shape, p1b_shape_grad, 3),
}


#  Map the user-facing velocity/pressure PAIR onto the two element families it
#  implies.  Keeping this mapping in one place means the rest of the solver
#  never has to parse a pair name.
PAIR_ELEMENTS = {
    ElementPair.Q1_Q0:   ("Q1", None),   # pressure is element-wise constant
    ElementPair.Q1_Q1:   ("Q1", "Q1"),
    ElementPair.Q2_Q1:   ("Q2", "Q1"),
    ElementPair.Q2_P1DC: ("Q2", None),   # discontinuous linear pressure
    ElementPair.P1_P1:   ("P1", "P1"),
    ElementPair.P2_P1:   ("P2", "P1"),
    ElementPair.P1B_P1:  ("P1B", "P1"),
}


def elements_for(pair):
    """Return (velocity_element, pressure_element_or_None) for an ElementPair.

    A ``None`` pressure element means the pressure is either eliminated (the
    penalty formulation) or represented discontinuously per element rather than
    by a nodal basis.
    """
    vname, pname = PAIR_ELEMENTS[pair]
    return ELEMENTS[vname], (ELEMENTS[pname] if pname else None)


# =============================================================================
#  SECTION 4 -- ISOPARAMETRIC MAPPING (VECTORISED OVER ALL ELEMENTS)
# =============================================================================
#  These routines are the computational heart of assembly.  They are written to
#  process EVERY element simultaneously at one quadrature point, because a
#  Python loop over elements would dominate the runtime.  The einsum expressions
#  below are the vectorised form of the textbook per-element formulas.
# -----------------------------------------------------------------------------

def jacobian_data(xy, dN_geo):
    """Inverse Jacobian and its determinant, for all elements at one point.

    Split out from ``jacobians`` because a MIXED formulation needs the SAME
    Jacobian to push forward TWO different bases: the velocity basis and the
    (lower-order) pressure basis.  Recomputing J for each would be wasteful and,
    worse, invites the two from drifting out of step if one call site is edited
    and the other is not.

    Parameters
    ----------
    xy : (Ne, n_geo, 2)   coordinates of the nodes that define the GEOMETRY
    dN_geo : (n_geo, 2)   reference gradients of the geometry basis

    Note on which basis defines the geometry: in an isoparametric formulation it
    is the VELOCITY basis, because that is the higher-order one and it is what
    curves the element.  The pressure basis rides along on the resulting map.
    """
    J = np.einsum("ai,eaj->eij", dN_geo, xy)
    detJ = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]

    #  A non-positive determinant means the element is inverted or degenerate.
    #  Failing loudly here saves hours of debugging a silently wrong solution.
    if np.any(detJ <= 0.0):
        bad = int(np.argmin(detJ))
        raise ValueError(
            f"non-positive Jacobian determinant (min = {detJ.min():.3e}) at "
            f"element {bad}. The element is inverted or degenerate. Check the "
            f"node ordering is counter-clockwise and that the mesh generator "
            f"has not produced a tangled cell."
        )

    invd = 1.0 / detJ
    Jinv = np.empty_like(J)
    Jinv[:, 0, 0] = J[:, 1, 1] * invd
    Jinv[:, 0, 1] = -J[:, 0, 1] * invd
    Jinv[:, 1, 0] = -J[:, 1, 0] * invd
    Jinv[:, 1, 1] = J[:, 0, 0] * invd
    return Jinv, detJ


def push_forward(Jinv, dN_ref):
    """Map reference-coordinate gradients to physical ones.

    Implements the chain rule  grad_x N = J^{-T} grad_xi N  for every element
    simultaneously.  ``dN_ref`` may belong to a DIFFERENT basis than the one that
    produced ``Jinv`` -- that is the point (see ``jacobian_data``).
    """
    return np.einsum("eji,ai->eaj", Jinv, dN_ref)


def jacobians(xy, dN_ref):
    """Jacobian, its determinant and physical gradients, for all elements at one
    quadrature point.

    Parameters
    ----------
    xy : (Ne, n_nodes, 2)
        Physical coordinates of every element's nodes.
    dN_ref : (n_nodes, 2)
        Reference-coordinate shape gradients at this quadrature point (the same
        for every element -- that is the point of the reference element).

    Returns
    -------
    dN_xy : (Ne, n_nodes, 2)   physical gradients [dN/dx, dN/dy]
    detJ  : (Ne,)              Jacobian determinants

    The mathematics, per element:

        J     = sum_a (dN_a/dxi) (x_a)^T          (2x2)
        detJ  = J11 J22 - J12 J21
        grad_x N_a = J^{-T} grad_xi N_a

    The explicit 2x2 inverse is used rather than a general solve because it is
    both faster and clearer at this size.
    """
    #  J[e,i,j] = sum_a dN_ref[a,i] * xy[e,a,j]
    J = np.einsum("ai,eaj->eij", dN_ref, xy)
    detJ = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]

    #  Guard: a non-positive determinant means the element is inverted or
    #  degenerate.  Failing loudly here saves hours of debugging a silently
    #  wrong solution downstream.
    if np.any(detJ <= 0.0):
        bad = int(np.argmin(detJ))
        raise ValueError(
            f"non-positive Jacobian determinant (min = {detJ.min():.3e}) at "
            f"element {bad}. The element is inverted or degenerate. Check the "
            f"node ordering is counter-clockwise and that the mesh generator "
            f"has not produced a tangled cell."
        )

    invd = 1.0 / detJ
    Jinv = np.empty_like(J)
    Jinv[:, 0, 0] = J[:, 1, 1] * invd
    Jinv[:, 0, 1] = -J[:, 0, 1] * invd
    Jinv[:, 1, 0] = -J[:, 1, 0] * invd
    Jinv[:, 1, 1] = J[:, 0, 0] * invd

    #  grad_x N = J^{-T} grad_xi N, written as an einsum over all elements.
    dN_xy = np.einsum("eji,ai->eaj", Jinv, dN_ref)
    return dN_xy, detJ


def element_measures(xy, etype):
    """Area and a representative size h for every element.

    The size h is used by the stabilisation parameter tau and by the mesh
    size function.  Two natural definitions:

        h_area = sqrt(area)      isotropic, cheap, poor for stretched cells
        h_min  = shortest edge   conservative, what CFL-type limits want

    Both are returned so the caller can choose knowingly rather than inheriting
    an undocumented convention.  [Tezduyar92] discusses the streamline-oriented
    alternative used inside the stabilisation itself.
    """
    #  Integrate 1 over each element with a rule exact for the geometry map.
    pts, wts = etype.default_rule("full")
    area = np.zeros(xy.shape[0])
    for g in range(pts.shape[0]):
        _, detJ = jacobians(xy, etype.shape_grad(*pts[g]))
        area += wts[g] * detJ

    #  Shortest edge among the geometric vertices (ignore higher-order nodes,
    #  which lie ON the edges rather than defining new ones).
    nv = etype.n_vertices
    v = xy[:, :nv, :]
    h_min = np.full(xy.shape[0], np.inf)
    for a in range(nv):
        b = (a + 1) % nv
        h_min = np.minimum(h_min, np.linalg.norm(v[:, b] - v[:, a], axis=1))

    return area, np.sqrt(np.maximum(area, 1e-300)), h_min


# =============================================================================
#  SECTION 5 -- SELF-VERIFICATION OF THE ELEMENT LIBRARY
# =============================================================================
#  An element library is exactly the kind of code that can be subtly wrong while
#  producing plausible output: a mistyped shape-function coefficient still gives
#  a converged solve, just to the wrong answer at a slightly wrong rate.  These
#  checks are cheap, exact, and run before anything is trusted.
#
#  This is the same philosophy as the MMS harness: verify the machinery against
#  properties it must satisfy IDENTICALLY, so a failure is unambiguous.
# -----------------------------------------------------------------------------

def verify_element(etype, tol=1e-12, verbose=True):
    """Check the mathematical properties every element family must satisfy.

    Checks performed
    ----------------
    1. Partition of unity          sum_a N_a = 1 at arbitrary points
    2. Cardinal property           N_a(node_b) = delta_ab
    3. Gradient partition          sum_a grad N_a = 0
    4. Linear-field reproduction   sum_a N_a x_a = x  (the isoparametric
                                   identity, and the completeness requirement)

    Returns True when all pass.
    """
    ok = True
    msgs = []

    #  Sample points: interior of the reference element, deliberately irrational
    #  so we never accidentally land on a node or a symmetry axis.
    if etype.cell_shape == "quad":
        samples = np.array([[0.0, 0.0], [0.3137, -0.5921], [-0.7183, 0.4142]])
    else:
        samples = np.array([[1 / 3, 1 / 3], [0.2137, 0.5921], [0.6183, 0.1142]])

    # 1. partition of unity
    for xi, eta in samples:
        s = etype.shape(xi, eta).sum()
        if abs(s - 1.0) > tol:
            ok = False
            msgs.append(f"partition of unity FAILED at ({xi:.4f},{eta:.4f}): "
                        f"sum N = {s:.16f}")

    # 2. cardinal property
    for b, (xi, eta) in enumerate(etype.ref_nodes):
        N = etype.shape(xi, eta)
        expected = np.zeros(etype.n_nodes)
        expected[b] = 1.0
        err = np.abs(N - expected).max()
        if err > tol:
            ok = False
            msgs.append(f"cardinal property FAILED at node {b}: "
                        f"max|N - delta| = {err:.3e}")

    # 3. gradient partition of unity
    for xi, eta in samples:
        g = etype.shape_grad(xi, eta).sum(axis=0)
        if np.abs(g).max() > tol:
            ok = False
            msgs.append(f"gradient partition FAILED at ({xi:.4f},{eta:.4f}): "
                        f"sum dN = {g}")

    # 4. linear reproduction (isoparametric identity on the reference element)
    for xi, eta in samples:
        N = etype.shape(xi, eta)
        x_interp = N @ etype.ref_nodes
        err = np.abs(x_interp - np.array([xi, eta])).max()
        if err > tol:
            ok = False
            msgs.append(f"linear reproduction FAILED at ({xi:.4f},{eta:.4f}): "
                        f"error {err:.3e}")

    if verbose:
        status = "PASS" if ok else "FAIL"
        print(f"  {etype.name:4s} ({etype.n_nodes} nodes, order {etype.order})"
              f" : {status}")
        for m in msgs:
            print(f"         {m}")
    return ok


def verify_quadrature(verbose=True):
    """Check every quadrature rule integrates polynomials to its stated degree.

    The test integrates monomials x^i y^j over the reference element and
    compares against the exact value, computed analytically:

        quad:      INT_{-1}^{1} INT_{-1}^{1} xi^i eta^j
                   = [ (1-(-1)^{i+1})/(i+1) ] * [ same in j ]
        triangle:  INT_ref xi^i eta^j = i! j! / (i+j+2)!

    The triangle formula is the standard Dirichlet integral; it is worth knowing
    because it makes triangle quadrature testable in closed form.
    """
    from math import factorial
    ok = True

    #  --- quadrilateral rules -------------------------------------------
    for n in (1, 2, 3):
        pts, wts = quad_rule(n)
        deg = 2 * n - 1
        for i in range(deg + 1):
            for j in range(deg + 1):
                if i > deg or j > deg:
                    continue
                num = np.sum(wts * pts[:, 0] ** i * pts[:, 1] ** j)
                ex_i = 0.0 if i % 2 else 2.0 / (i + 1)
                ex_j = 0.0 if j % 2 else 2.0 / (j + 1)
                exact = ex_i * ex_j
                if abs(num - exact) > 1e-12:
                    ok = False
                    if verbose:
                        print(f"  quad {n}x{n}: FAILED on xi^{i} eta^{j}: "
                              f"{num:.16f} vs {exact:.16f}")
        if verbose:
            print(f"  quad {n}x{n} rule (degree {deg:>1d}) : PASS")

    #  --- triangle rules ------------------------------------------------
    for deg in (1, 2, 3, 4, 5):
        pts, wts = tri_rule(deg)
        for i in range(deg + 1):
            for j in range(deg + 1 - i):
                num = np.sum(wts * pts[:, 0] ** i * pts[:, 1] ** j)
                exact = factorial(i) * factorial(j) / factorial(i + j + 2)
                if abs(num - exact) > 1e-12:
                    ok = False
                    if verbose:
                        print(f"  tri deg {deg}: FAILED on xi^{i} eta^{j}: "
                              f"{num:.16f} vs {exact:.16f}")
        if verbose:
            print(f"  triangle degree-{deg} rule ({len(wts)} points) : PASS")

    return ok


def verify_all(verbose=True):
    """Run the whole element-library verification suite."""
    if verbose:
        print("=" * 78)
        print("  ELEMENT LIBRARY VERIFICATION")
        print("=" * 78)
        print("\n  Shape-function properties "
              "(partition of unity, cardinality, gradients, linearity):")
    ok = all(verify_element(e, verbose=verbose) for e in ELEMENTS.values())

    if verbose:
        print("\n  Quadrature exactness (monomials up to the stated degree):")
    ok = verify_quadrature(verbose=verbose) and ok

    if verbose:
        print("-" * 78)
        print(f"  >>> ELEMENT LIBRARY {'VERIFIED' if ok else 'FAILED'} <<<")
        print("=" * 78)
    return ok


if __name__ == "__main__":
    verify_all()
