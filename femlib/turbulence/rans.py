# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.turbulence.rans -- RANS CLOSURES: MIXING LENGTH AND SPALART-ALLMARAS
================================================================================

THE LADDER, AND WHY IT IS ORDERED THIS WAY
------------------------------------------
Each closure in this project repairs a specific, identifiable defect of the one
before it.  Presented as a ladder the progression is itself the lesson:

    0 equations   mixing length      the eddy-viscosity idea at its barest
    1 equation    Spalart-Allmaras   transported nu_tilde; aerodynamic pedigree
    2 equations   k-epsilon          good in free shear, POOR at walls
    2 equations   k-omega SST        blends both, plus a stress limiter

This module covers the first two rungs.

THE CLOSURE PROBLEM IN ONE PARAGRAPH
------------------------------------
Averaging the Navier-Stokes equations leaves the Reynolds stress
-rho <u_i' u_j'>, which is unknown, and writing its own transport equation
introduces triple correlations, and so on without end.  Every model here adopts
the Boussinesq hypothesis -- that the Reynolds stress is aligned with the mean
strain rate, exactly as viscous stress is:

    -rho <u_i' u_j'> = 2 mu_t S_ij - (2/3) rho k delta_ij

so the entire modelling task collapses to prescribing ONE scalar field, the eddy
viscosity mu_t.  That is an enormous simplification and also the framework's
known weakness: it presumes the stress responds instantaneously and
isotropically to the local strain, which fails in strongly rotating or rapidly
distorted flow.  [Pope00]

The practical consequence for this solver is small and elegant: the momentum
assembly needs only  mu_eff = mu + mu_t  at each quadrature point.  Nothing else
in the flow solver changes.

HOW THESE MODELS REUSE PHASE 2
------------------------------
Spalart-Allmaras transports one scalar.  Its equation is
advection-diffusion-reaction with a particular source and sink, which is exactly
what ``femlib.physics.scalar`` already assembles and MMS-verifies.  Rather than
writing a second scalar assembler, SA supplies its coefficients to that one.  A
bug in the SUPG treatment is therefore fixed once, for heat, species and
turbulence alike -- and the P2 third-order MMS result already earned confidence
in the machinery this model is about to use.

References
----------
[Prandtl25]           the mixing-length hypothesis
[SpalartAllmaras94]   the SA model: functions, constants, the log-layer identity
[Allmaras12]          SA-neg: robustness when nu_tilde undershoots
[Pope00]              Boussinesq hypothesis, van Driest damping, law of the wall
[Wilcox06]            standard RANS treatment and wall behaviour

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np

from ..fem import elements as el
from ..physics import scalar as sc


# =============================================================================
#  SECTION 1 -- STRAIN AND VORTICITY INVARIANTS
# =============================================================================
#  Every closure needs a scalar measure of the local velocity gradient.  Two are
#  in use and they are NOT interchangeable:
#
#      S = sqrt(2 S_ij S_ij)      strain-rate magnitude
#      Omega = sqrt(2 W_ij W_ij)  vorticity magnitude
#
#  In a simple shear layer they coincide, which is why substituting one for the
#  other often goes unnoticed.  They differ sharply at a stagnation point, where
#  the strain is large and the rotation is not -- and a stagnation point is
#  exactly what a bluff-body flow has on its upstream face.
#
#  The published SA model uses the VORTICITY magnitude in its production term.
#  The companion SST model uses the STRAIN magnitude.  Both are provided, and
#  each model states which it uses and why.
# -----------------------------------------------------------------------------

def velocity_gradients(mesh, maps, u_nodal):
    """Nodal velocity-gradient tensor by area-weighted projection.

    Returns (dudx, dudy, dvdx, dvdy), each of length n_nodes.

    Recovered at element nodes and averaged with area weights -- the standard
    finite-element gradient recovery.  A gradient computed from a C0 basis is
    discontinuous between elements, so some projection is unavoidable; area
    weighting is the choice consistent with the Galerkin discretisation.
    """
    etype = maps.vel_etype
    conn = mesh.connect
    xy = mesh.element_coords()
    Ue = u_nodal[maps.lgdof_u]
    Ve = u_nodal[maps.lgdof_v]

    acc = np.zeros((mesh.n_nodes, 4))
    wsum = np.zeros(mesh.n_nodes)

    #  Evaluate at each node's OWN reference position rather than at a quadrature
    #  point: the wall gradient is the quantity of interest for a turbulence
    #  model, and interpolating it from interior points would smear it.
    for a_loc in range(etype.n_nodes):
        rp = etype.ref_nodes[a_loc]
        dN = etype.shape_grad(*rp)
        Jinv, detJ = el.jacobian_data(xy, dN)
        g = el.push_forward(Jinv, dN)              # (Ne, n_nodes, 2)
        dudx = np.einsum("ea,ea->e", Ue, g[:, :, 0])
        dudy = np.einsum("ea,ea->e", Ue, g[:, :, 1])
        dvdx = np.einsum("ea,ea->e", Ve, g[:, :, 0])
        dvdy = np.einsum("ea,ea->e", Ve, g[:, :, 1])
        nodes = conn[:, a_loc]
        w = detJ
        for k, val in enumerate((dudx, dudy, dvdx, dvdy)):
            np.add.at(acc[:, k], nodes, val * w)
        np.add.at(wsum, nodes, w)

    wsum[wsum == 0.0] = 1.0
    acc /= wsum[:, None]
    return acc[:, 0], acc[:, 1], acc[:, 2], acc[:, 3]


def strain_magnitude(dudx, dudy, dvdx, dvdy):
    """S = sqrt(2 S_ij S_ij), the strain-rate magnitude.

    In 2-D incompressible flow:
        2 S_ij S_ij = 2(du/dx)^2 + 2(dv/dy)^2 + (du/dy + dv/dx)^2
    """
    return np.sqrt(2.0 * dudx ** 2 + 2.0 * dvdy ** 2
                   + (dudy + dvdx) ** 2)


def vorticity_magnitude(dudy, dvdx):
    """Omega = |dv/dx - du/dy|, the vorticity magnitude in 2-D.

    This is what the PUBLISHED Spalart-Allmaras production term uses.  Some 2-D
    implementations substitute the strain magnitude because the two coincide in
    simple shear; that is a real departure from the model and it differs at
    stagnation points.  This module keeps the published form and says so.
    """
    return np.abs(dvdx - dudy)


# -----------------------------------------------------------------------------
#  QUADRATURE-POINT INVARIANTS
# -----------------------------------------------------------------------------
#  ``velocity_gradients`` above recovers a NODAL gradient by area-weighted
#  projection, and every consumer then interpolates that back to a quadrature
#  point.  The routines below instead differentiate the element's own velocity
#  dofs directly AT the quadrature point -- one operation instead of two.
#
#  NEITHER PATH DOMINATES, and the measurement is worth stating because the
#  obvious argument for the gp path is WRONG.  That argument runs: nodal
#  projection averages a quantity that is genuinely discontinuous across an
#  element face, therefore it smooths, therefore it is less accurate.  Measured
#  on a unit square, P2, against sin(3x)e^y with h = 0.2 / 0.1 / 0.05, the nodal
#  path is **3.4x MORE accurate** at every h -- because area-weighted gradient
#  recovery is SUPERCONVERGENT, and the smoothing is the mechanism, not a defect.
#
#  What the gp path does give, measured on the analytic law of the wall on the
#  graded channel mesh (ny_half = 24/48/96):
#
#     region              gp path         nodal-then-interpolate
#     30 < y+ < 0.3 Re    2.1e-3 mean     2.1e-3 mean     identical
#     y+ < 10             1.3e-10 mean    4.4e-3 mean     max 7.7e-2
#
#  In the log band the two agree to three figures.  Below y+ = 10 the gp path is
#  EXACT to round-off, because the sublayer branch u+ = y+ is linear and P2
#  represents it exactly; the nodal path is not, because the projection averages
#  across the y+ = 11 branch kink and spreads it down into the sublayer.  So the
#  real property is not "less smoothing" but EXACTNESS FOR A FIELD THE ELEMENT
#  SPACE CONTAINS, plus no transport of a kink across element boundaries.  That
#  matters here specifically because production is largest at the wall.
#
#  Cost is NOT a reason to prefer either: 28.9 ms against 24.8 ms on the ny = 48
#  channel, so the gp path is 17% SLOWER (7 quadrature points against 6 nodes for
#  a P2 triangle).  An earlier draft of this comment claimed it was cheaper.
#
#  Both paths are therefore kept and the consumer chooses.  A nodal gradient is
#  what an exported field or a wall-shear diagnostic wants; the frozen-velocity
#  gates are calibrated against it.
# -----------------------------------------------------------------------------

def velocity_gradients_gp(mesh, maps, u_nodal, purpose="full"):
    """Velocity-gradient tensor AT THE QUADRATURE POINTS, shape (Ne, ngp) each.

    Returns (dudx, dudy, dvdx, dvdy).

    Exact to round-off for any velocity field the element space represents
    (measured 1.1e-13 on a full quadratic, P2), because no projection or
    interpolation intervenes between the dofs and the evaluation point.

    ``purpose`` selects the quadrature rule and MUST match the routine that will
    consume the result -- "mass" and "full" have different point counts (6 and 7
    for a P2 triangle), and an array built against one rule is meaningless to a
    routine using the other.  ``assembly._as_gp_array`` checks the width and
    raises, but only the caller can ask for the right rule in the first place.
    """
    etype = maps.vel_etype
    xy = mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, purpose)
    ngp = pts.shape[0]

    Ue = u_nodal[maps.lgdof_u]                       # (Ne, nvn)
    Ve = u_nodal[maps.lgdof_v]

    out = np.zeros((4, maps.Ne, ngp))
    for g in range(ngp):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])           # (Ne, nvn, 2)
        out[0, :, g] = np.einsum("ea,ea->e", Ue, gxy[:, :, 0])
        out[1, :, g] = np.einsum("ea,ea->e", Ue, gxy[:, :, 1])
        out[2, :, g] = np.einsum("ea,ea->e", Ve, gxy[:, :, 0])
        out[3, :, g] = np.einsum("ea,ea->e", Ve, gxy[:, :, 1])
    return out[0], out[1], out[2], out[3]


def nodal_to_gauss(mesh, maps, nodal, purpose="full"):
    """Interpolate a nodal field to quadrature points with the ELEMENT BASIS.

    Returns (Ne, ngp).  Exact for a field in the element space (4.0e-15 measured
    on a full quadratic, P2).

    This is the honest interpolation, and it is what makes the distinction
    between it and ``f(interpolate(phi))`` measurable rather than rhetorical.
    Contrast the two alternatives it replaces:

      * nearest-node lookup on a KD-tree (``_nodal_interpolator``), O(h) and
        oblivious to the element;
      * collapsing to one value per element, which is what the turbulent
        momentum assembly did -- see the note in ``run_channel``.

    For a coefficient that varies as kappa*y across the first element, neither
    is acceptable, and this costs one matrix product per quadrature point.
    """
    etype = maps.vel_etype
    pts, wts, N, dN = maps.basis(etype, purpose)
    #  N is (ngp, nvn); nodal[connect] is (Ne, nvn)  ->  (Ne, ngp).
    return np.asarray(nodal, dtype=float)[mesh.connect] @ N.T


def strain_magnitude_gp(mesh, maps, u_nodal, mode="gauss", purpose="full"):
    """Strain-rate magnitude at the quadrature points, by either route.

    ``mode="gauss"``  differentiate the element dofs at the quadrature point;
    ``mode="nodal"``  recover the gradient nodally, then interpolate S there.

    ONE function with a switch rather than two call sites, because the two are
    genuinely competitive and the choice has to be measurable.  Note that the
    nodal branch interpolates S ITSELF, not the four gradient components -- S is
    a square root of squares, so interpolating the components and then forming S
    is a third variant, and mixing the three silently is exactly the kind of
    ambiguity that makes a measurement uninterpretable.  See the section comment
    for what each is good for.
    """
    if mode == "gauss":
        return strain_magnitude(*velocity_gradients_gp(mesh, maps, u_nodal,
                                                       purpose))
    if mode == "nodal":
        S_nodal = strain_magnitude(*velocity_gradients(mesh, maps, u_nodal))
        return nodal_to_gauss(mesh, maps, S_nodal, purpose)
    raise ValueError(f"unknown strain mode '{mode}'; expected "
                     f"'gauss' or 'nodal'")


def vorticity_magnitude_gp(mesh, maps, u_nodal, mode="gauss", purpose="full"):
    """Vorticity magnitude at the quadrature points, by either route.

    Same contract as ``strain_magnitude_gp``.  The published Spalart-Allmaras
    production term uses this, not the strain.
    """
    if mode == "gauss":
        dudx, dudy, dvdx, dvdy = velocity_gradients_gp(mesh, maps, u_nodal,
                                                       purpose)
        return vorticity_magnitude(dudy, dvdx)
    if mode == "nodal":
        dudx, dudy, dvdx, dvdy = velocity_gradients(mesh, maps, u_nodal)
        return nodal_to_gauss(mesh, maps, vorticity_magnitude(dudy, dvdx),
                              purpose)
    raise ValueError(f"unknown vorticity mode '{mode}'; expected "
                     f"'gauss' or 'nodal'")


# =============================================================================
#  SECTION 2 -- RUNG 1: PRANDTL MIXING LENGTH (ZERO EQUATIONS)
# =============================================================================

class MixingLength:
    """Prandtl's algebraic eddy viscosity.  [Prandtl25]

        nu_t = l_m^2 |S| ,        l_m = kappa y  D(y+)

    with van Driest damping  D = 1 - exp(-y+/A+),  A+ = 26, which forces the
    mixing length to zero at the wall faster than linearly.  Without damping the
    model gives a non-zero eddy viscosity right at the surface, which is
    unphysical -- turbulent fluctuations vanish there.

    WHY THIS MODEL IS IN THE PROJECT.
    It has no transport equation, so it is purely LOCAL: the eddy viscosity at a
    point depends only on the mean gradient and the wall distance at that point.
    That makes it about twenty lines of code, and it makes its limitation
    explicit -- turbulence is transported by the flow, and a local model cannot
    represent that.  A wake carries eddy viscosity downstream long after the mean
    shear has decayed; a mixing-length model predicts none there.  Seeing that
    failure is the reason to keep it.  It is also the natural first test of the
    channel gate: in a fully-developed channel the turbulence IS in local
    equilibrium, so the model should recover the log law almost by construction.

    In fact the mixing-length form is REVERSE-ENGINEERED from the log law:
    substituting l_m = kappa y and a constant total stress gives
    du/dy = u_tau/(kappa y), which integrates to exactly u+ = ln(y+)/kappa + B.
    So recovering the log law here verifies the DISCRETISATION and the wall
    distance, not the closure -- a distinction worth being explicit about,
    because a pass here is much weaker evidence than a pass for SA.

    MEASURED on the channel gate at Re_tau = 395, P2 elements, y+ of the first
    off-wall node = 0.50:

        kappa fitted = 0.4049   against the 0.41 built into l_m = kappa y
        B fitted     = 4.724    against 5.2
        nu_t/nu max  = 62.0     (turbulence sustained)
        centreline u+ = 18.2    (the laminar value would be 198)
        force balance error = 1.5e-05

    Reading that honestly: kappa comes back at 1.2% because it was PUT IN.  The
    result confirms the harness, the wall distance, the van Driest damping and
    the coupled solve -- it is a calibration check, not a model validation.  B is
    the more interesting number, since it is NOT an input: it emerges from the
    damping function and the near-wall integration, and 4.72 against 5.2 (9% low)
    is the expected accuracy of a mixing-length model with van Driest damping.

    The same gate applied to Spalart-Allmaras IS a model validation, because
    there kappa is an output of the transport balance rather than a coefficient.
    """

    name = "mixing-length"
    n_equations = 0

    def __init__(self, kappa=0.41, a_plus=26.0, l_max=None):
        self.kappa = float(kappa)
        self.a_plus = float(a_plus)
        #  Optional cap on the mixing length, used in free shear where kappa*y
        #  would grow without bound far from a wall.
        self.l_max = l_max

    def eddy_viscosity(self, mesh, maps, u_nodal, mu, rho=1.0,
                       wall_distance=None, u_tau=None):
        """Return nodal mu_t."""
        d = (wall_distance if wall_distance is not None
             else wall_distance_field(mesh))
        dudx, dudy, dvdx, dvdy = velocity_gradients(mesh, maps, u_nodal)
        S = strain_magnitude(dudx, dudy, dvdx, dvdy)

        nu = mu / rho
        #  van Driest damping needs y+, which needs u_tau -- itself an output.
        #  When it is not supplied, estimate it locally from the strain rate:
        #  u_tau^2 ~ nu*S at the wall.  Crude, but this model is a demonstration
        #  and the estimate is stated rather than hidden.
        if u_tau is None:
            u_tau = np.sqrt(np.maximum(nu * S, 1e-30))
        yp = d * u_tau / nu
        damping = 1.0 - np.exp(-yp / self.a_plus)

        lm = self.kappa * d * damping
        if self.l_max is not None:
            lm = np.minimum(lm, self.l_max)
        return rho * lm ** 2 * S

    def eddy_viscosity_gp(self, mesh, maps, u_nodal, mu, rho=1.0,
                          wall_distance=None, u_tau=None, s_mode="gauss",
                          purpose="full"):
        """mu_t at every QUADRATURE POINT, shape (Ne, ngp), for the assembler.

        Identical algebra to ``eddy_viscosity``; the difference is entirely in
        WHERE it is evaluated.  Both the strain rate and the wall distance reach
        the quadrature point before the damping function and the square are
        applied, so this computes f(y_gp, S_gp) rather than
        interpolate(f(y_node, S_node)).

        THE GAIN HERE IS THE COMPOSITION, NOT THE GRADIENT.  On a smooth field
        the nodal gradient is the more accurate of the two (see the section
        comment -- it is superconvergent, and 3.4x better on a test field), which
        is why ``s_mode`` exists.  What this routine avoids either way is
        averaging a QUARTIC: nu_t = (kappa y D)^2 S is y^2 from the mixing length
        and, for small y+, another y^2 from D ~ y+/A+.  Interpolating a nodal
        nu_t across the first element is therefore a linear average of a quartic
        against its own end values, and that error does not care how good the
        gradient was.
        """
        d_nodal = (wall_distance if wall_distance is not None
                   else wall_distance_field(mesh))
        d = nodal_to_gauss(mesh, maps, d_nodal, purpose)
        S = strain_magnitude_gp(mesh, maps, u_nodal, s_mode, purpose)

        nu = mu / rho
        if u_tau is None:
            u_tau = np.sqrt(np.maximum(nu * S, 1e-30))
        yp = d * u_tau / nu
        damping = 1.0 - np.exp(-yp / self.a_plus)

        lm = self.kappa * d * damping
        if self.l_max is not None:
            lm = np.minimum(lm, self.l_max)
        return rho * lm ** 2 * S


# =============================================================================
#  SECTION 3 -- RUNG 2: SPALART-ALLMARAS (ONE EQUATION)
# =============================================================================

class SpalartAllmaras:
    """One-equation SA model, transporting the modified viscosity nu_tilde.

        D(nu_tilde)/Dt = c_b1 S_tilde nu_tilde                    production
                       - c_w1 f_w (nu_tilde/d)^2                  destruction
                       + (1/sigma) div[(nu + nu_tilde) grad nu_tilde]  diffusion
                       + (c_b2/sigma) |grad nu_tilde|^2           cross term

        mu_t = rho nu_tilde f_v1

    THE LOG-LAYER IDENTITY, which is the sharpest available check on the constants.
    In the log layer the model must be in exact equilibrium.  Substituting
    nu_tilde = kappa u_tau y, d = y, S = u_tau/(kappa y) makes each term O(u_tau^2):

        production  = c_b1
        destruction = c_w1 kappa^2
        diffusion   = (1 + c_b2) kappa^2 / sigma

    and these cancel IDENTICALLY only if

        c_w1 = c_b1/kappa^2 + (1 + c_b2)/sigma

    which is how c_w1 is DEFINED below rather than tabulated.  Hard-coding
    3.239 would let a later edit to kappa or sigma silently break the identity;
    deriving it cannot.  ``verify_constants`` checks the cancellation numerically.

    NOTE THE TWO FIXED POINTS.  nu_tilde = 0 is also an exact solution of this
    equation -- production and destruction both vanish.  A steady solve started
    from rest can therefore converge to the LAMINAR answer and report success.
    That is exactly what happened in the earlier attempt at this verification
    (centreline u+ = 197.5, the laminar Poiseuille value, with a fitted kappa of
    0.019).  The channel gate marches in physical time and seeds a fraction of
    the equilibrium profile for this reason.

    ON THE PRODUCTION TERM.  The published model uses the VORTICITY magnitude.
    Many 2-D implementations substitute the strain magnitude, which agrees in
    simple shear and differs at stagnation points.  This implementation follows
    the published form; ``use_strain=True`` switches it for comparison, and the
    difference is itself worth measuring on a bluff body.
    """

    name = "Spalart-Allmaras"
    n_equations = 1

    #  Closure constants  [SpalartAllmaras94]
    CB1 = 0.1355
    CB2 = 0.622
    SIGMA = 2.0 / 3.0
    KAPPA = 0.41
    CV1 = 7.1
    CW2 = 0.3
    CW3 = 2.0
    #  Cap on r in f_w.  Far from a wall r grows without bound and r^6 overflows;
    #  the function saturates well before the cap, so this is numerical hygiene
    #  rather than a modelling choice.
    R_MAX = 10.0

    def __init__(self, use_strain=False, negative_variant=False,
                 nut_inlet_factor=3.0):
        self.use_strain = bool(use_strain)
        self.negative = bool(negative_variant)
        self.nut_inlet_factor = float(nut_inlet_factor)

    # -- derived constant ---------------------------------------------------

    @property
    def CW1(self):
        """c_w1 DERIVED from the log-layer identity, never tabulated."""
        return self.CB1 / self.KAPPA ** 2 + (1.0 + self.CB2) / self.SIGMA

    # -- auxiliary functions ------------------------------------------------

    def f_v1(self, chi):
        """Near-wall damping of the eddy viscosity:  chi^3/(chi^3 + c_v1^3).

        Drives mu_t -> 0 at the wall (where nu_tilde -> 0) while giving
        nu_t -> nu_tilde in the free stream.  This is what lets SA be integrated
        to the wall without a separate damping function of y+.
        """
        c3 = chi ** 3
        return c3 / (c3 + self.CV1 ** 3)

    def f_v2(self, chi, fv1):
        """1 - chi/(1 + chi f_v1), used in the modified vorticity S_tilde."""
        return 1.0 - chi / (1.0 + chi * fv1)

    def f_w(self, r):
        """Destruction function.  g = r + c_w2(r^6 - r); f_w = g[(1+c_w3^6)/(g^6+c_w3^6)]^(1/6)."""
        g = r + self.CW2 * (r ** 6 - r)
        c6 = self.CW3 ** 6
        return g * ((1.0 + c6) / (g ** 6 + c6)) ** (1.0 / 6.0)

    def s_tilde(self, S_or_omega, nt, d, fv2):
        """Modified vorticity, floored to stay positive.

        S_tilde = Omega + nu_tilde f_v2 / (kappa d)^2.  The floor matters: the
        second term can be negative where f_v2 < 0, and a non-positive S_tilde
        would make r and hence f_w undefined.
        """
        kd2 = (self.KAPPA * np.maximum(d, 1e-30)) ** 2
        return np.maximum(S_or_omega + nt * fv2 / kd2, 1e-12)

    # -- eddy viscosity -----------------------------------------------------

    def eddy_viscosity(self, nt, mu, rho=1.0):
        """mu_t = rho nu_tilde f_v1, with negative nu_tilde clipped."""
        nu = mu / rho
        nt_pos = np.maximum(nt, 0.0)
        chi = nt_pos / nu
        return rho * nt_pos * self.f_v1(chi)

    def eddy_viscosity_gp(self, mesh, maps, nt, mu, rho=1.0, purpose="full"):
        """mu_t at every QUADRATURE POINT, shape (Ne, ngp), from nodal nu_tilde.

        The ordering is the one this module already argues for elsewhere: nu_tilde
        is interpolated to the quadrature point and f_v1 is evaluated THERE, so
        this is f(interpolate(nu_tilde)) and not interpolate(f(nu_tilde)).  f_v1
        is chi^3/(chi^3 + c_v1^3), a sigmoid that turns over at chi = 7.1, and in
        a wall-resolved mesh the first few elements straddle exactly that knee --
        which is where the two orderings differ most.
        """
        nt_gp = nodal_to_gauss(mesh, maps, nt, purpose)
        return self.eddy_viscosity(nt_gp, mu, rho)

    # -- the transport equation, expressed for the Phase 2 scalar interface --

    def transport_field(self, mesh, maps, u_nodal, nt, mu, rho=1.0,
                        wall_distance=None, bc=None):
        """Build the ScalarField describing the SA transport equation.

        The SA equation is assembled by the SAME verified machinery that carries
        heat and species (``femlib.physics.scalar``).  The mapping is:

            Gamma  = (nu + nu_tilde)/sigma          diffusivity
            sigma_r = c_w1 f_w nu_tilde / d^2       IMPLICIT sink
            f      = c_b1 S_tilde nu_tilde
                     + (c_b2/sigma)|grad nu_tilde|^2   EXPLICIT source

        Sink implicit, source explicit -- the Patankar convention verified in
        Phase 2.  The sink contributes positively to the diagonal and so cannot
        drive nu_tilde negative, which matters because negative nu_tilde is
        exactly the failure mode the SA-neg variant exists to handle.

        All coefficients are frozen at the current iterate, i.e. this is a Picard
        linearisation of the closure, consistent with the momentum treatment.
        """
        nu = mu / rho
        d = (wall_distance if wall_distance is not None
             else wall_distance_field(mesh))
        d = np.maximum(d, 1e-30)

        nt_pos = np.maximum(nt, 0.0)
        chi = nt_pos / nu
        fv1 = self.f_v1(chi)
        fv2 = self.f_v2(chi, fv1)

        dudx, dudy, dvdx, dvdy = velocity_gradients(mesh, maps, u_nodal)
        W = (strain_magnitude(dudx, dudy, dvdx, dvdy) if self.use_strain
             else vorticity_magnitude(dudy, dvdx))

        Stil = self.s_tilde(W, nt_pos, d, fv2)
        r = np.minimum(nt_pos / (Stil * (self.KAPPA * d) ** 2), self.R_MAX)
        fw = self.f_w(r)

        #  Nodal gradient of nu_tilde, for the c_b2 cross term.
        gnt = nodal_scalar_gradient(mesh, maps, nt)
        grad_sq = gnt[0] ** 2 + gnt[1] ** 2

        #  Diffusivity and sink are FIELDS, so they are passed as callables that
        #  interpolate the nodal values -- the scalar assembler evaluates them at
        #  quadrature points.
        gamma_nodal = (nu + nt_pos) / self.SIGMA
        sink_nodal = self.CW1 * fw * nt_pos / (d * d)
        src_nodal = (self.CB1 * Stil * nt_pos
                     + (self.CB2 / self.SIGMA) * grad_sq)

        #  Return the NODAL coefficient arrays alongside the field, so the caller
        #  can hand them to assemble_scalar for proper FEM interpolation.
        #
        #  WHY THIS MATTERS, measured.  The callables below use nearest-node
        #  lookup, which is O(h) in the coefficient.  For a coefficient that
        #  varies smoothly that is harmless -- an O(h) error in a coefficient does
        #  not degrade an O(h^2) solution.  But the SA destruction coefficient
        #  c_w1 f_w nu_tilde/d^2 varies as 1/y, so near the wall the nearest-node
        #  error is O(h/y), which is NOT small: at y+ = 30 on a typical mesh it is
        #  tens of per cent.
        #
        #  Measured on the channel, relative residual at the analytic equilibrium:
        #      nearest-node   0.328  0.305  0.303  0.297   (ny = 10, 20, 40, 80)
        #      FEM interp     0.147  0.094  0.100  0.098
        #  a 3x reduction, and the remaining ~10% is EXPECTED rather than an error:
        #  f_w ranges from 1.27 to 0.95 across the fit band, so nu_tilde =
        #  kappa u_tau y is only an ASYMPTOTIC solution and the pointwise
        #  imbalance is genuinely 2-23% there.
        field = sc.ScalarField(
            "nu_tilde",
            diffusivity=_nodal_interpolator(mesh, gamma_nodal),
            reaction=_nodal_interpolator(mesh, sink_nodal),
            source=_nodal_interpolator(mesh, src_nodal),
            bc_dirichlet=bc or {},
        )
        coeffs = dict(gamma_nodal=gamma_nodal, reaction_nodal=sink_nodal,
                      source_nodal=src_nodal)
        return field, coeffs

    # -- verification -------------------------------------------------------

    def coefficient_fn(self, mesh, maps, u_nodal, mu, rho=1.0,
                       wall_distance=None):
        """Return a coefficient callback for ``scalar.assemble_scalar_gp``.

        THE ORDERING THAT MATTERS.  The returned function receives the
        quadrature-point values of nu_tilde and its gradient, and evaluates every
        auxiliary function -- chi, f_v1, f_v2, S_tilde, r, f_w -- THERE.

        The alternative, which this replaces, was to evaluate those functions at
        NODES and let the assembler interpolate them.  That is wrong for a
        nonlinear closure, because

            interpolate( f(nu_tilde) )  !=  f( interpolate(nu_tilde) )

        and the SA functions are strongly nonlinear: f_w contains r^6, and r
        varies as 1/y.  Measured across the log layer, the two orderings differ by
        8.6% in f_w and 2.7-5.1% in S_tilde, which compounds into a ~10%
        consistency error at the analytic equilibrium that mesh refinement does
        NOT remove.

        This is the structure used by the working reference implementation in
        ``TurbulenceModeling/SpalartAllmaras/fem_cfd_block_channel_SA.py``, which
        computes all of these inside its Gauss-point loop.

        The vorticity magnitude is still recovered nodally and interpolated, which
        is legitimate: it is a function of the VELOCITY, not of the transported
        field, so it is given data from this equation's point of view -- exactly
        the case ``assemble_scalar`` handles correctly.
        """
        nu = mu / rho
        d_nodal = (wall_distance if wall_distance is not None
                   else wall_distance_field(mesh))
        d_nodal = np.maximum(d_nodal, 1e-30)

        #  Vorticity (or strain) magnitude from the frozen velocity: given data.
        dudx, dudy, dvdx, dvdy = velocity_gradients(mesh, maps, u_nodal)
        W_nodal = (strain_magnitude(dudx, dudy, dvdx, dvdy) if self.use_strain
                   else vorticity_magnitude(dudy, dvdx))

        conn = mesh.connect
        etype = maps.vel_etype
        pts, wts, N, dN = maps.basis(etype, "full")
        #  Cache per-element nodal values so the callback does no lookup.
        De = d_nodal[conn]
        We = W_nodal[conn]

        def coeff(nt_gp, grad_nt, x_gp, y_gp, gp_index=0):
            #  Interpolate the GIVEN data (wall distance, vorticity) to the SAME
            #  quadrature point the assembler is currently on.
            #
            #  The index is passed EXPLICITLY rather than tracked by a counter
            #  inside this closure.  An earlier version used a counter, which
            #  silently desynchronised: assemble_scalar_gp calls this function
            #  once BEFORE the quadrature loop to estimate tau, so the counter was
            #  already at 1 when the loop began, and every subsequent evaluation
            #  interpolated the wall distance and vorticity with the WRONG shape
            #  functions.  Nothing failed loudly because the array shapes still
            #  matched -- the values were simply taken from the wrong point.
            g = int(gp_index) % pts.shape[0]
            Ng = N[g]
            d_gp = np.maximum(De @ Ng, 1e-9)
            S_gp = We @ Ng

            nt = np.maximum(nt_gp, 0.0)
            chi = nt / nu
            fv1 = self.f_v1(chi)
            fv2 = self.f_v2(chi, fv1)
            kd2 = (self.KAPPA * d_gp) ** 2
            Stil = np.maximum(S_gp + nt * fv2 / kd2, 1e-12)
            r = np.minimum(nt / (Stil * kd2), self.R_MAX)
            fw = self.f_w(r)

            gamma = (nu + nt) / self.SIGMA
            sink = self.CW1 * fw * nt / (d_gp * d_gp)
            source = (self.CB1 * Stil * nt
                      + (self.CB2 / self.SIGMA)
                      * (grad_nt[0] ** 2 + grad_nt[1] ** 2))
            return gamma, sink, source

        return coeff

    def verify_constants(self, verbose=True):
        """Check the log-layer identity holds EXACTLY for these constants.

        This is a closed-form algebraic check, independent of any mesh or solve,
        and it is the first thing to run: if it fails, no amount of numerical
        investigation will produce a log law.
        """
        k2 = self.KAPPA ** 2
        production = self.CB1
        destruction = self.CW1 * k2
        diffusion = (1.0 + self.CB2) * k2 / self.SIGMA
        net = production - destruction + diffusion
        ok = abs(net) < 1e-13
        if verbose:
            print(f"  SA log-layer identity (per u_tau^2):")
            print(f"    production  c_b1                  = {production:+.9f}")
            print(f"    destruction c_w1 kappa^2           = {destruction:+.9f}")
            print(f"    diffusion   (1+c_b2)kappa^2/sigma  = {diffusion:+.9f}")
            print(f"    net                                = {net:+.3e}"
                  f"   [{'OK' if ok else 'FAIL'}]")
            print(f"    c_w1 derived = {self.CW1:.9f}")
        return ok


# =============================================================================
#  SECTION 4 -- SHARED HELPERS
# =============================================================================

#  THE PRESSURE A TURBULENT RUN ACTUALLY SOLVES FOR
#  ------------------------------------------------
#  The Boussinesq Reynolds stress has an isotropic part:
#
#      -rho <u_i' u_j'> = 2 mu_t S_ij - (2/3) rho k delta_ij
#
#  The momentum assembly in this package carries mu_eff = mu + mu_t and OMITS the
#  second term.  That is standard practice and it is not an error -- but it means
#  the unknown being solved for is not p.  Substituting the stress into the
#  momentum equation, the isotropic part is a gradient,
#
#      div( -(2/3) rho k I ) = -grad( (2/3) rho k ) ,
#
#  so it merges with the pressure gradient and what the solver returns is the
#  MODIFIED pressure
#
#      p_star = p + (2/3) rho k .
#
#  WHERE THIS MATTERS AND WHERE IT DOES NOT.  For the channel it is invisible:
#  the reported quantity is a velocity profile and no pressure is quoted.  For
#  PRESSURE DRAG on a bluff body it is not invisible, because k is largest exactly
#  where the pressure contribution is largest -- at the stagnation point.
#
#  A useful exact property, which is what the gate below rests on: for a CONSTANT
#  k the correction contributes ZERO net force on a closed body, because
#  INT_Gamma n ds = 0 over any closed surface.  So the correction can only change
#  a force through the VARIATION of k over the body, and a gate that checked a
#  constant-k case would be measuring nothing.
# -----------------------------------------------------------------------------

def true_pressure(p_star, k, rho=1.0):
    """Recover p from the solver's modified pressure:  p = p_star - (2/3) rho k.

    ``k`` may be a scalar (a one- or zero-equation closure has no k, so pass 0.0
    and this is the identity) or a nodal array matching ``p_star``.

    NOT applied automatically anywhere.  Two reasons.  First, only the
    two-equation models HAVE a k to subtract: for mixing length and
    Spalart-Allmaras the isotropic part is not represented at all, so there is
    nothing to correct and silently subtracting zero would suggest otherwise.
    Second, the pressure on the DIRICHLET side of a level-setting boundary
    condition is whatever that condition prescribed, and shifting it changes the
    datum rather than correcting a physical quantity.  The caller knows which it
    has; this routine does the arithmetic and says what it means.

    THE TWO FIELDS MUST LIVE ON THE SAME SPACE, and for this package that space
    is the FULL velocity space, not the pressure space.  ``solver.recover_pressure``
    deliberately returns an ``n_nodes`` array with the mid-side values interpolated,
    precisely because ``body_force_traction`` indexes a nodal field by the full
    element connectivity -- a vertex-only array would read a hard zero at every
    mid-side node.  k is already carried on the same space, so they align; the
    lengths are checked rather than assumed, because getting this backwards
    produces an IndexError deep inside the traction integral rather than at the
    call site.  (It did, while this routine was being written.)
    """
    p_star = np.asarray(p_star, dtype=float)
    kk = np.asarray(k, dtype=float)
    if kk.ndim > 0 and kk.shape != p_star.shape:
        raise ValueError(
            f"k has shape {kk.shape} but the pressure has {p_star.shape}. Both "
            f"must be on the FULL velocity space -- use "
            f"solver.recover_pressure, which interpolates the pressure onto the "
            f"mid-side nodes for exactly this reason, rather than slicing the raw "
            f"pressure block.")
    return p_star - (2.0 / 3.0) * rho * kk


def verify_isotropic_pressure_correction(verbose=True):
    """The (2/3) rho k correction: zero net force for constant k, non-zero for varying.

    Both halves are needed and the FIRST is the one with an exact answer:

      * CONSTANT k -- the correction is a uniform pressure shift, and
        INT_Gamma n ds = 0 over any closed surface, so the net force change must
        be exactly zero.  This is a discrete identity, so the bar is round-off
        rather than a tolerance, and it simultaneously checks that the surface
        normals of the body actually close.
      * VARYING k -- the change must be NON-zero, otherwise the correction would
        be cosmetic and there would be nothing to report.  Asserted as a lower
        bound so the test cannot pass by doing nothing.

    Run on the cylinder-in-channel body, because that is the geometry where the
    correction matters: k peaks at the stagnation point, which is where the
    pressure contribution to drag is largest.
    """
    from ..fem import assembly as asm
    from ..fem import mesh as meshmod
    from ..fem import solver as slv
    from ..config import Geometry, MeshType

    mesh = meshmod.generate(Geometry.CYLINDER_CHANNEL, MeshType.UNSTRUCTURED_TRI,
                            "P2", h_target=0.05)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
    nn = mesh.n_nodes

    #  A velocity field and a pressure field; their actual values do not matter,
    #  only that the traction integral is evaluated consistently on both.  BOTH
    #  live on the full velocity space -- see ``true_pressure``.
    rng = np.random.default_rng(0)
    u = 0.1 * rng.standard_normal(maps.n_eval_dofs)
    p0 = rng.standard_normal(nn)
    xy = mesh.coords

    def force(p):
        r = slv.body_force_traction(mesh, maps, u, p, mu=1e-3, body_set="hole")
        return np.array([r["Fx"], r["Fy"]])

    F0 = force(p0)

    #  ---- constant k: exactly zero change ------------------------------
    k_const = np.full(nn, 0.37)
    F1 = force(true_pressure(p0, k_const))
    scale = max(float(np.abs(F0).max()), 1e-30)
    d_const = float(np.abs(F1 - F0).max()) / scale
    ok_const = d_const < 1e-11

    #  ---- varying k: must NOT be zero ----------------------------------
    #  Peaked near the upstream face of the cylinder, which is where a real
    #  stagnation-point k peaks.
    r2 = (xy[:, 0] - 0.15) ** 2 + (xy[:, 1] - 0.20) ** 2
    k_var = 0.5 * np.exp(-r2 / 0.002)
    F2 = force(true_pressure(p0, k_var))
    d_var = float(np.abs(F2 - F0).max()) / scale
    ok_var = d_var > 1e-3

    #  ---- the shape mismatch must be REFUSED ---------------------------
    #  A vertex-only k against a full-space pressure is the realistic mistake,
    #  since that is what slicing the raw pressure block would give.
    try:
        true_pressure(p0, np.zeros(maps.n_p_nodes))
        ok_refuse = (maps.n_p_nodes == nn)   # only equal if there is no P2 space
    except ValueError:
        ok_refuse = True

    #  ---- the TWO ROUTES must agree exactly ----------------------------
    #  `body_force_traction(..., k=k)` applies the correction internally so a
    #  caller cannot forget it.  That is a second place the same arithmetic can
    #  happen, so the two are checked to agree BIT FOR BIT rather than closely:
    #  they call the same routine, so anything but 0.0 means the internal path
    #  corrects a different field than the one it integrates.
    r_in = slv.body_force_traction(mesh, maps, u, p0, mu=1e-3, body_set="hole",
                                   k=k_var, rho=1.0)
    F_in = np.array([r_in["Fx"], r_in["Fy"]])
    d_route = float(np.abs(F_in - F2).max())
    ok_route = d_route == 0.0

    #  ---- and the reported convention must say which was used ----------
    #  A force without its pressure convention is not reportable, so the label is
    #  part of the contract, not decoration.
    r_none = slv.body_force_traction(mesh, maps, u, p0, mu=1e-3,
                                     body_set="hole")
    ok_label = ("2/3" in r_in["pressure"]
                and "as supplied" in r_none["pressure"])

    if verbose:
        print("  isotropic (2/3)rho k pressure correction:")
        print(f"    constant k -> force change {d_const:.2e} (must be ~0, "
              f"INT n ds = 0 on a closed body)   [{'OK' if ok_const else 'FAIL'}]")
        print(f"    varying  k -> force change {d_var:.2e} (must be > 1e-3, else "
              f"the correction is cosmetic)   [{'OK' if ok_var else 'FAIL'}]")
        print(f"    vertex-only k against full-space pressure refused   "
              f"[{'OK' if ok_refuse else 'FAIL'}]")
        print(f"    traction(k=k) == traction(true_pressure(p,k)): {d_route:.1e} "
              f"(must be EXACTLY 0)   [{'OK' if ok_route else 'FAIL'}]")
        print(f"    convention reported: {r_in['pressure']!r} / "
              f"{r_none['pressure']!r}   [{'OK' if ok_label else 'FAIL'}]")

    return bool(ok_const and ok_var and ok_refuse and ok_route and ok_label)


def wall_distance_field(mesh):
    """Distance to the nearest solid wall, at every node.

    Taken from the ANALYTIC geometry rather than by solving an eikonal equation,
    which is exact for the geometries in this project and avoids introducing a
    second discretisation error into the model.  Every wall-dependent closure
    (the mixing length, the SA destruction term, the SST blending functions, the
    DDES switch) consumes this.
    """
    return mesh.geom.wall_distance(mesh.coords[:, 0], mesh.coords[:, 1])


def nodal_scalar_gradient(mesh, maps, phi):
    """Area-weighted nodal gradient of a scalar field.  Returns (dphi/dx, dphi/dy)."""
    etype = maps.vel_etype
    conn = mesh.connect
    xy = mesh.element_coords()
    phi_e = phi[conn]

    acc = np.zeros((mesh.n_nodes, 2))
    wsum = np.zeros(mesh.n_nodes)
    for a_loc in range(etype.n_nodes):
        rp = etype.ref_nodes[a_loc]
        dN = etype.shape_grad(*rp)
        Jinv, detJ = el.jacobian_data(xy, dN)
        g = el.push_forward(Jinv, dN)
        dpx = np.einsum("ea,ea->e", phi_e, g[:, :, 0])
        dpy = np.einsum("ea,ea->e", phi_e, g[:, :, 1])
        nodes = conn[:, a_loc]
        np.add.at(acc[:, 0], nodes, dpx * detJ)
        np.add.at(acc[:, 1], nodes, dpy * detJ)
        np.add.at(wsum, nodes, detJ)
    wsum[wsum == 0.0] = 1.0
    acc /= wsum[:, None]
    return acc[:, 0], acc[:, 1]


def _nodal_interpolator(mesh, nodal_values):
    """Wrap a nodal field as a callable(x, y) for the scalar assembler.

    The assembler evaluates coefficients at quadrature points.  Rather than
    interpolate with the element basis -- which would require knowing which
    element each point belongs to -- this uses nearest-node lookup on a KD-tree.
    That is first-order accurate, which is adequate for a COEFFICIENT (the
    coefficient multiplies a term that is itself being approximated) but would
    not be for the solution.  Stated because the distinction matters: an O(h)
    coefficient error does not degrade an O(h^2) solution, whereas an O(h)
    solution error would.
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(mesh.coords)
    vals = np.asarray(nodal_values, dtype=float)

    def f(x, y):
        pts = np.column_stack([np.asarray(x, dtype=float).ravel(),
                               np.asarray(y, dtype=float).ravel()])
        _, idx = tree.query(pts)
        return vals[idx].reshape(np.asarray(x).shape)
    return f


MODELS = {
    "mixing_length": MixingLength,
    "spalart_allmaras": SpalartAllmaras,
}


# =============================================================================
#  SECTION 5 -- VERIFICATION OF THE QUADRATURE-POINT PATH
# =============================================================================

def verify_gp_kernels(verbose=True):
    """Exactness and consistency of the quadrature-point gradient machinery.

    Four checks, each with an EXACT answer rather than a tolerance picked to
    pass:

      1. ``velocity_gradients_gp`` on a full quadratic velocity field.  P2
         contains it, so the recovered gradient must be exact to round-off.
      2. ``nodal_to_gauss`` on a full quadratic scalar.  Same argument.
      3. The two eddy-viscosity orderings must AGREE at the quadrature points
         wherever the composition is linear.  Not asserted as equality in
         general -- for SA they differ, and that difference is the point of the
         gp path -- so this check uses the one case where they must coincide:
         a uniform nu_tilde, where f_v1(chi) is a constant and interpolation
         commutes with it.
      4. Consistency of the SHAPE contract with the assembler.  A (Ne, ngp)
         array built against the "full" rule must be accepted by
         ``viscous_matrix`` and REFUSED by a routine using the "mass" rule.
         This is the check that would have caught the desynchronised Gauss-point
         counter recorded in ``SpalartAllmaras.coefficient_fn``.

    Deliberately NOT asserted: that the gp path is more accurate than the nodal
    one.  It is not, in general -- measured 3.4x worse on a smooth field, because
    area-weighted nodal recovery is superconvergent.  See the section comment.
    """
    from ..fem import assembly as asm
    from ..fem import mesh as meshmod
    from ..config import Geometry, MeshType

    if verbose:
        print("  quadrature-point kernels:")

    mesh = meshmod.generate(Geometry.UNIT_SQUARE, MeshType.STRUCTURED_TRI,
                            "P2", h_target=0.15, grade=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
    x, y = mesh.coords[:, 0], mesh.coords[:, 1]

    pts, wts, N, dN = maps.basis(maps.vel_etype, "full")
    xy = mesh.element_coords()
    xg = xy[:, :, 0] @ N.T
    yg = xy[:, :, 1] @ N.T

    #  ---- 1: gradients of a quadratic, exact ---------------------------
    u = np.zeros(maps.n_dofs)
    u[0:2 * mesh.n_nodes:2] = 1 + 2 * x + 3 * y + 4 * x ** 2 + 5 * x * y + 6 * y ** 2
    u[1:2 * mesh.n_nodes:2] = -1 + x - 2 * y + x ** 2 - 3 * x * y + 2 * y ** 2
    gx = velocity_gradients_gp(mesh, maps, u)
    exact = (2 + 8 * xg + 5 * yg, 3 + 5 * xg + 12 * yg,
             1 + 2 * xg - 3 * yg, -2 - 3 * xg + 4 * yg)
    e_grad = max(float(np.abs(a - b).max()) for a, b in zip(gx, exact))
    ok1 = e_grad < 1e-11
    if verbose:
        print(f"    grad(u) at gp, quadratic field : max err {e_grad:.2e}   "
              f"[{'OK' if ok1 else 'FAIL'}]")

    #  ---- 2: nodal_to_gauss on a quadratic, exact ----------------------
    f = 1 + 2 * x - 3 * y + 4 * x ** 2 + 5 * x * y - 6 * y ** 2
    fg = nodal_to_gauss(mesh, maps, f)
    e_int = float(np.abs(fg - (1 + 2 * xg - 3 * yg + 4 * xg ** 2
                               + 5 * xg * yg - 6 * yg ** 2)).max())
    ok2 = e_int < 1e-11
    if verbose:
        print(f"    nodal->gp interp, quadratic    : max err {e_int:.2e}   "
              f"[{'OK' if ok2 else 'FAIL'}]")

    #  ---- 3: orderings agree where composition is linear ---------------
    #  A CONSTANT nu_tilde makes f_v1(chi) constant, so evaluating f_v1 at the
    #  node and interpolating equals interpolating and then evaluating.  Any
    #  disagreement here is a bug in the plumbing rather than the ordering
    #  effect the gp path exists to capture.
    sa = SpalartAllmaras()
    nt = np.full(mesh.n_nodes, 3.7e-3)
    mu = 1e-4
    mt_gp = sa.eddy_viscosity_gp(mesh, maps, nt, mu)
    mt_nodal_interp = nodal_to_gauss(mesh, maps, sa.eddy_viscosity(nt, mu))
    scale = max(float(np.abs(mt_gp).max()), 1e-30)
    e_ord = float(np.abs(mt_gp - mt_nodal_interp).max()) / scale
    ok3 = e_ord < 1e-12
    if verbose:
        print(f"    SA mu_t orderings, uniform nu~ : rel diff {e_ord:.2e}   "
              f"[{'OK' if ok3 else 'FAIL'}]")

    #  ---- 4: the shape contract is enforced, not assumed ---------------
    #  Accepted by the routine whose rule it was built for ...
    ngp_full = pts.shape[0]
    ngp_mass = maps.basis(maps.vel_etype, "mass")[0].shape[0]
    mu_gp = np.full((maps.Ne, ngp_full), 1e-3)
    try:
        asm.viscous_matrix(maps, mu_gp)
        accepted = True
    except ValueError:
        accepted = False
    #  ... and REFUSED by one using a different rule, provided the two rules
    #  actually differ in point count (they do for P2: 7 and 6).
    refused = None
    if ngp_full != ngp_mass:
        try:
            asm.mass_matrix(maps, mu_gp)
            refused = False
        except ValueError:
            refused = True
    ok4 = accepted and (refused is not False)
    if verbose:
        tag = ("refused" if refused else
               "n/a -- rules share a point count" if refused is None
               else "ACCEPTED, which is the silent-wrong-column bug")
        print(f"    (Ne,ngp) contract: full rule accepted, mass rule {tag}   "
              f"[{'OK' if ok4 else 'FAIL'}]")

    return bool(ok1 and ok2 and ok3 and ok4)


def _self_test(verbose=True):
    """Everything in this module that has a closed-form answer."""
    if verbose:
        print("=" * 78)
        print("  RANS CLOSURE VERIFICATION")
        print("=" * 78)
    ok = SpalartAllmaras().verify_constants(verbose=verbose)
    if verbose:
        print("-" * 78)
    ok &= verify_gp_kernels(verbose=verbose)
    if verbose:
        print("-" * 78)
    ok &= verify_isotropic_pressure_correction(verbose=verbose)
    if verbose:
        print("=" * 78)
    return bool(ok)


if __name__ == "__main__":
    import sys
    ok = _self_test()
    print(f"  >>> RANS {'VERIFIED' if ok else 'FAILED'} <<<")
    sys.exit(0 if ok else 1)
