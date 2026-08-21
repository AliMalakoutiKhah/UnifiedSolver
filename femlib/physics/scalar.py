# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.physics.scalar -- STABILISED ADVECTION-DIFFUSION-REACTION TRANSPORT
================================================================================

WHY ONE MODULE COVERS FOUR "DIFFERENT" PHYSICS
----------------------------------------------
Heat transfer, species transport, chemical reaction and conjugate heat transfer
are usually presented as separate topics.  Discretely they are the SAME equation:

    dphi/dt + u . grad(phi) = div(Gamma grad(phi)) - sigma phi + f

    heat            phi = T,   Gamma = alpha = k/(rho c_p),   sigma = 0
    species         phi = c,   Gamma = D,                     sigma = 0
    reaction        phi = c,   Gamma = D,                     sigma = k_r
    conjugate heat  phi = T,   Gamma = alpha(x)  (jumps across the solid),
                               u = 0 inside the solid

Only three coefficients differ, plus whether the field feeds back into momentum.
Writing one interface and instantiating it four ways is not merely tidier -- it
means a bug found in the SUPG treatment of the species equation is fixed for
heat as well, and the MMS verification of one is evidence for all four.

This is the opposite of the pattern in the older solvers in this project, where
each physics extension was a full clone of the base solver.  Twenty near-copies
of an assembly routine means twenty places for the same bug.

THE DIMENSIONLESS GROUPS, AND WHY THEY ARE THE SAME GROUP
---------------------------------------------------------
    Peclet    Pe = U L / Gamma        convection / diffusion   (both cases)
    Prandtl   Pr = nu / alpha         momentum / thermal diffusivity
    Schmidt   Sc = nu / D             momentum / mass diffusivity
    Damkohler Da = k_r L / U          reaction / convection
    Rayleigh  Ra = g beta dT L^3 / (nu alpha)   buoyancy / diffusion

Pr and Sc are the same quantity with different names, and both give
Pe = Re * Pr (or Re * Sc).  Recognising that is what lets the SUPG parameter be
written once.

THE MISTAKE THIS MODULE IS BUILT TO AVOID
------------------------------------------
The stabilisation parameter tau for the scalar equation MUST be formed from the
SCALAR diffusivity Gamma, not from the momentum viscosity nu.  They can differ by
orders of magnitude -- Pr ~ 0.01 for liquid metal, Sc ~ 1000 for a dissolved
solid, and a turbulent diffusivity larger still.  A tau built from nu would
badly misjudge the local Peclet number and either over-stabilise (smearing the
field) or under-stabilise (oscillations).  Every tau call below therefore passes
Gamma explicitly, and the parameter is recomputed per instantiation rather than
shared.

References
----------
[Patankar80]      convection-diffusion discretisation; implicit sinks, explicit sources
[BrooksHughes82]  SUPG for the scalar transport equation
[Codina93]        crosswind discontinuity capturing for sharp fronts
[Incropera11]     Nusselt correlations for validation
[BirdStewart07]   species transport, Schmidt and Sherwood numbers
[Roache02]        the MMS methodology used to verify all of this

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np
import scipy.sparse as sp

from ..fem import assembly as asm
from ..fem import elements as el


# =============================================================================
#  SECTION 1 -- THE SCALAR FIELD DESCRIPTOR
# =============================================================================

class ScalarField:
    """One transported scalar: its coefficients, boundary data and coupling.

    Instantiating this rather than subclassing keeps the four physics variants
    as DATA rather than as code paths, so they cannot drift apart.

    Parameters
    ----------
    name : str
        Label used in reports, e.g. "temperature".
    diffusivity : float or callable(x, y) -> array
        Gamma.  A callable supports conjugate heat transfer, where the
        diffusivity jumps between fluid and solid.
    reaction : float
        sigma, the linear sink coefficient.  Positive removes the scalar.
    source : float or callable(x, y) -> array
        f, the volumetric source.
    bc_dirichlet : dict {boundary_set_name: value or callable}
        Prescribed values.  A callable receives (x, y) and returns an array,
        which is what a manufactured solution needs.
    buoyancy : float
        Coefficient of the Boussinesq body force this field exerts on the
        momentum equation.  Zero means a PASSIVE scalar -- transported by the
        flow but exerting no force back on it.
    ref_value : float
        Reference value about which buoyancy is measured.
    """

    def __init__(self, name, diffusivity, reaction=0.0, source=0.0,
                 bc_dirichlet=None, buoyancy=0.0, ref_value=0.0):
        self.name = name
        self.diffusivity = diffusivity
        #  reaction may be a CONSTANT or a callable(x, y).  The callable form is
        #  not a convenience: the Spalart-Allmaras destruction coefficient
        #  c_w1 f_w nu_tilde/d^2 varies by three orders of magnitude between the
        #  wall and the channel centre, so a turbulence closure cannot express its
        #  sink as a constant.  Supporting it here means SA is assembled by the
        #  SAME consistent-mass path that MMS verified to third order, rather than
        #  by a hand-rolled lumped diagonal bolted on afterwards.
        self.reaction = reaction
        self.source = source
        self.bc_dirichlet = bc_dirichlet or {}
        self.buoyancy = float(buoyancy)
        self.ref_value = float(ref_value)

    @property
    def is_active(self):
        """True when this field feeds back into the momentum equation.

        A passive scalar is one-way coupled: solve the flow, then transport the
        scalar on the frozen velocity.  An active one requires an outer
        iteration, because momentum and transport each depend on the other.
        """
        return self.buoyancy != 0.0

    def gamma_at(self, x, y):
        """Diffusivity evaluated at points (supports the conjugate-HT jump)."""
        if callable(self.diffusivity):
            return np.asarray(self.diffusivity(x, y), dtype=float)
        return np.full_like(np.asarray(x, dtype=float), float(self.diffusivity))

    def source_at(self, x, y):
        """Volumetric source evaluated at points."""
        if callable(self.source):
            return np.asarray(self.source(x, y), dtype=float)
        return np.full_like(np.asarray(x, dtype=float), float(self.source))

    def __repr__(self):
        kind = "active" if self.is_active else "passive"
        return (f"ScalarField({self.name}, Gamma="
                f"{'f(x,y)' if callable(self.diffusivity) else self.diffusivity:}"
                f", sigma={self.reaction}, {kind})")


# ---------------------------------------------------------------------------
#  The four standard instantiations.  Each is a thin constructor, which is the
#  point: the physics is in the COEFFICIENTS, not in separate code.
# ---------------------------------------------------------------------------

def heat_field(Re, Pr=0.71, source=0.0, bc=None, Ri=0.0, T_ref=0.0):
    """Energy equation as a scalar transport problem.

    Non-dimensionalised on the same scales as momentum, the thermal diffusivity
    is  alpha = nu/Pr = 1/(Re Pr), so the thermal Peclet number is Re*Pr.

    Pr = 0.71 is air; 7 is water; 0.01 or less is a liquid metal, where the
    thermal field diffuses far faster than momentum and the scalar tau differs
    sharply from the momentum one.

    Ri (Richardson number) switches on Boussinesq buoyancy.  Ri = 0 is a passive
    temperature -- forced convection with negligible density variation.
    """
    return ScalarField("temperature", diffusivity=1.0 / (Re * Pr),
                       source=source, bc_dirichlet=bc,
                       buoyancy=Ri, ref_value=T_ref)


def species_field(Re, Sc=1.0, source=0.0, bc=None, reaction=0.0):
    """Species transport, optionally with a first-order reaction.

    Sc = nu/D.  Sc ~ 1 for a gas; ~1000 for a dissolved solid in a liquid, where
    the concentration field develops far thinner layers than the velocity does
    and the mesh requirement is set by the SCALAR, not by the flow.
    """
    return ScalarField("concentration", diffusivity=1.0 / (Re * Sc),
                       reaction=reaction, source=source, bc_dirichlet=bc)


def reacting_species_field(Re, Sc, Da, source=0.0, bc=None):
    """Species with a first-order reaction, parameterised by the Damkohler number.

    Da = k_r L / U compares the reaction rate to the convection rate.  Da >> 1
    means the species is consumed before it is transported anywhere, which
    produces a thin reaction layer -- another case where the scalar sets the mesh
    requirement.
    """
    return ScalarField("concentration", diffusivity=1.0 / (Re * Sc),
                       reaction=Da, source=source, bc_dirichlet=bc)


def conjugate_heat_field(Re, Pr, solid_region, k_ratio, bc=None):
    """Conjugate heat transfer: conduction in a solid coupled to fluid convection.

    Parameters
    ----------
    solid_region : callable(x, y) -> bool array
        True inside the solid.
    k_ratio : float
        Solid-to-fluid conductivity ratio.  Large values (metal in air, ~10^4)
        make the solid nearly isothermal.

    The coupling is handled by making the diffusivity a FUNCTION OF POSITION
    rather than by solving two problems and matching at the interface.  Both
    temperature continuity and heat-flux continuity are then satisfied
    automatically by the weak form -- a single continuous field with a
    discontinuous coefficient.  That is the standard monolithic treatment and it
    avoids the sub-iteration an explicit interface coupling would need.

    NOTE the velocity must be zero inside the solid for this to be physical; that
    is imposed by the momentum boundary conditions, not here.
    """
    alpha_f = 1.0 / (Re * Pr)

    def gamma(x, y):
        g = np.full_like(np.asarray(x, dtype=float), alpha_f)
        return np.where(solid_region(x, y), alpha_f * k_ratio, g)

    return ScalarField("temperature", diffusivity=gamma, bc_dirichlet=bc)


# =============================================================================
#  SECTION 2 -- ELEMENT MATRICES FOR SCALAR TRANSPORT
# =============================================================================

def assemble_scalar_gp(mesh, maps, coeff_fn, u_nodal, phi_nodal,
                       tau_scale=1.0, dt=None, phi_old=None):
    """Assemble a scalar transport system with GAUSS-POINT coefficient evaluation.

    WHY THIS EXISTS ALONGSIDE ``assemble_scalar``
    ---------------------------------------------
    ``assemble_scalar`` takes coefficient FIELDS -- either callables of (x, y) or
    nodal arrays it interpolates.  That is correct and sufficient whenever the
    coefficients are given data: a prescribed diffusivity, a known source, a
    conjugate-heat conductivity that jumps between materials.

    A turbulence closure is different.  Its coefficients are strongly NONLINEAR
    FUNCTIONS of the transported field, and

        interpolate( f(phi_nodal) )   is NOT   f( interpolate(phi_nodal) ).

    Measured for Spalart-Allmaras across the log layer, comparing the two at an
    element midpoint:

        f_w        8.6% different between y+ = 30 and 50
        S_tilde    2.7 - 5.1% different across the fit band

    because f_w contains r^6 and S_tilde varies as 1/y.  Those errors compound
    into a residual floor of roughly 10% at the analytic equilibrium, which no
    amount of mesh refinement removes -- it is a consistency error, not a
    discretisation error.

    So for a closure the auxiliary functions must be evaluated AT the quadrature
    point, from quadrature-point-interpolated inputs.  ``coeff_fn`` receives the
    interpolated primitive fields and returns the coefficients:

        coeff_fn(phi_gp, grad_phi_gp, x_gp, y_gp) -> (Gamma, sigma, source)

    This mirrors the structure of the working reference implementation in
    ``TurbulenceModeling/SpalartAllmaras/fem_cfd_block_channel_SA.py``, which
    computes chi, f_v1, f_v2, S_tilde, r and f_w inside the Gauss-point loop.

    The transient term, the SUPG weighting and the sink/source convention are
    identical to ``assemble_scalar`` -- only where the coefficients are evaluated
    differs.
    """
    etype = maps.vel_etype
    nvn = etype.n_nodes
    xy = mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "full")
    conn = mesh.connect

    Ue = u_nodal[maps.lgdof_u]
    Ve = u_nodal[maps.lgdof_v]
    Pe = phi_nodal[conn]

    #  tau needs a representative diffusivity; take it from the centroid values.
    xc = xy[:, :, 0].mean(axis=1)
    yc = xy[:, :, 1].mean(axis=1)
    #  gp_index=0 is passed explicitly; this pre-loop call must not disturb the
    #  coefficient function's notion of which quadrature point it is on.
    g_c, _, _ = coeff_fn(Pe.mean(axis=1),
                         (np.zeros(maps.Ne), np.zeros(maps.Ne)), xc, yc, 0)
    tau, _, _ = scalar_tau(maps, u_nodal, np.asarray(g_c), dt)
    tau = tau_scale * tau

    A_e = np.zeros((maps.Ne, nvn, nvn))
    b_e = np.zeros((maps.Ne, nvn))
    M_e = np.zeros((maps.Ne, nvn, nvn)) if dt is not None else None

    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])
        w = wts[g] * detJ

        xg = np.einsum("a,ea->e", N[g], xy[:, :, 0])
        yg = np.einsum("a,ea->e", N[g], xy[:, :, 1])
        ug = Ue @ N[g]
        vg = Ve @ N[g]
        adv = ug[:, None] * gxy[:, :, 0] + vg[:, None] * gxy[:, :, 1]

        #  Interpolate the FIELD and its gradient to this quadrature point, then
        #  evaluate the nonlinear coefficients THERE.  This ordering is the whole
        #  point of the routine.
        phi_gp = Pe @ N[g]
        dphi_x = np.einsum("ea,ea->e", Pe, gxy[:, :, 0])
        dphi_y = np.einsum("ea,ea->e", Pe, gxy[:, :, 1])
        gam, sig, src = coeff_fn(phi_gp, (dphi_x, dphi_y), xg, yg, g)

        #  Galerkin: convection + diffusion + implicit sink; explicit source.
        A_e += w[:, None, None] * np.einsum("a,eb->eab", N[g], adv)
        A_e += (w * gam)[:, None, None] * np.einsum("eai,ebi->eab", gxy, gxy)
        A_e += (w * sig)[:, None, None] * np.outer(N[g], N[g])[None, :, :]
        b_e += np.einsum("e,a->ea", w * src, N[g])

        if M_e is not None:
            M_e += w[:, None, None] * np.outer(N[g], N[g])[None, :, :]

        #  SUPG on the FULL residual: convective, reactive and source parts.
        if tau_scale != 0.0:
            wt = w * tau
            A_e += wt[:, None, None] * np.einsum("ea,eb->eab", adv, adv)
            A_e += (wt * sig)[:, None, None] * np.einsum("ea,b->eab", adv, N[g])
            b_e += (wt * src)[:, None] * adv

    n = mesh.n_nodes
    rows = np.repeat(conn[:, :, None], nvn, axis=2).ravel()
    cols = np.repeat(conn[:, None, :], nvn, axis=1).ravel()
    A = sp.coo_matrix((A_e.ravel(), (rows, cols)), shape=(n, n)).tocsr()
    b = np.zeros(n)
    np.add.at(b, conn, b_e)

    if dt is not None:
        Mg = sp.coo_matrix((M_e.ravel(), (rows, cols)), shape=(n, n)).tocsr()
        A = A + Mg / dt
        if phi_old is not None:
            b = b + Mg.dot(np.asarray(phi_old, dtype=float)) / dt
    return A, b


def scalar_tau(maps, u_nodal, gamma, dt=None):
    """SUPG stabilisation parameter for the SCALAR equation.

        tau = [ (2|u|/h)^2 + (4 Gamma/h^2)^2 + (2/dt)^2 ]^(-1/2)

    Structurally identical to the momentum tau, with ONE essential difference:
    the diffusive term uses the scalar diffusivity Gamma, not the kinematic
    viscosity nu.

    That distinction is the single most important line in this module.  With
    Pr = 0.01 (liquid metal) the thermal diffusivity is 100x the momentum one, so
    a tau built from nu would be ~100x too large in the diffusive limit and would
    smear the thermal field badly.  With Sc = 1000 it errs the other way and
    leaves the concentration field oscillating.  [BrooksHughes82]
    """
    etype = maps.vel_etype
    xy = maps.mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "reduced")
    Jinv, detJ = el.jacobian_data(xy, dN[0])
    gxy = el.push_forward(Jinv, dN[0])

    Ue = u_nodal[maps.lgdof_u]
    Ve = u_nodal[maps.lgdof_v]
    ug = Ue @ N[0]
    vg = Ve @ N[0]
    speed = np.sqrt(ug * ug + vg * vg)

    #  Streamline element length, as for momentum: the right measure on a
    #  stretched cell, where an isotropic sqrt(area) would be misleading.
    area = wts[0] * detJ
    h_iso = np.sqrt(np.maximum(area, 1e-300))
    with np.errstate(divide="ignore", invalid="ignore"):
        sx = np.where(speed > 1e-12, ug / np.maximum(speed, 1e-300), 0.0)
        sy = np.where(speed > 1e-12, vg / np.maximum(speed, 1e-300), 0.0)
        sgrad = np.abs(sx[:, None] * gxy[:, :, 0]
                       + sy[:, None] * gxy[:, :, 1]).sum(axis=1)
        h_str = np.where(sgrad > 1e-12, 2.0 / np.maximum(sgrad, 1e-300), h_iso)
    h = np.where(speed > 1e-12, h_str, h_iso)

    #  Element-representative diffusivity, at the centroid.
    xc = np.einsum("a,ea->e", N[0], xy[:, :, 0])
    yc = np.einsum("a,ea->e", N[0], xy[:, :, 1])
    #  gamma may be a callable, a scalar, or a per-element array (the last case
    #  arises for a turbulence closure, whose diffusivity depends on the
    #  transported field and is therefore already known per element).
    if callable(gamma):
        g_e = np.asarray(gamma(xc, yc), dtype=float)
    else:
        g_arr = np.asarray(gamma, dtype=float)
        g_e = (np.full(maps.Ne, float(g_arr)) if g_arr.ndim == 0
               else np.broadcast_to(g_arr, (maps.Ne,)))

    inv2 = (2.0 * speed / h) ** 2 + (4.0 * g_e / (h * h)) ** 2
    if dt is not None:
        inv2 = inv2 + (2.0 / dt) ** 2
    return 1.0 / np.sqrt(np.maximum(inv2, 1e-300)), h, g_e


def _eval_coeff(coeff, x, y):
    """Evaluate a coefficient that may be a constant, a callable, or zero.

    Returns None when the coefficient is identically zero, so the caller can skip
    assembling a block of zeros -- worth doing because the reaction term is absent
    for pure heat and species transport but present for every turbulence closure.
    """
    if callable(coeff):
        return np.asarray(coeff(x, y), dtype=float)
    c = float(coeff)
    return None if c == 0.0 else np.full_like(np.asarray(x, dtype=float), c)


def assemble_scalar(mesh, maps, field, u_nodal, tau_scale=1.0, dt=None,
                    phi_old=None, gamma_nodal=None, reaction_nodal=None,
                    source_nodal=None):
    """Assemble the scalar transport system  A phi = b.

    Terms, and how each is treated:

        convection   INT w (u . grad phi)          implicit, u frozen
        diffusion    INT Gamma grad w . grad phi   implicit, symmetric
        reaction     INT sigma w phi               implicit -- see below
        source       INT w f                       explicit, to the RHS
        SUPG         INT tau (u.grad w) R(phi)     applied to the FULL residual

    WHY THE SINK IS IMPLICIT AND THE SOURCE IS EXPLICIT.
    A reaction sink contributes POSITIVELY to the diagonal, so treating it
    implicitly strengthens diagonal dominance and cannot drive the solution
    negative -- it is self-limiting, exactly as the physics is.  A source treated
    implicitly would contribute negatively and could destabilise the solve.  This
    asymmetry is standard practice and is the discrete counterpart of the
    physical statement that dissipation is self-limiting whereas production is
    not.  [Patankar80]

    WHY SUPG WEIGHTS THE WHOLE RESIDUAL.  The perturbation tau*(u.grad w) must
    multiply every term of the residual, including the source and the reaction.
    Weighting only the convective term is a known error mode that produces
    plainly wrong answers rather than merely a loss of accuracy, because the
    method is then no longer consistent -- the exact solution stops satisfying
    the discrete equations.
    """
    etype = maps.vel_etype
    nvn = etype.n_nodes
    xy = mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "full")

    Ue = u_nodal[maps.lgdof_u]
    Ve = u_nodal[maps.lgdof_v]
    conn = mesh.connect

    tau, _, _ = scalar_tau(maps, u_nodal, field.diffusivity, dt)
    tau = tau_scale * tau

    A_e = np.zeros((maps.Ne, nvn, nvn))
    b_e = np.zeros((maps.Ne, nvn))
    #  Pseudo-transient / transient mass block, assembled only when a time step
    #  is supplied.  See the note at the scatter step for why this matters for a
    #  turbulence closure.
    M_e = np.zeros((maps.Ne, nvn, nvn)) if dt is not None else None

    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])
        w = wts[g] * detJ

        #  Physical coordinates, needed for spatially varying coefficients.
        xg = np.einsum("a,ea->e", N[g], xy[:, :, 0])
        yg = np.einsum("a,ea->e", N[g], xy[:, :, 1])
        #  Prefer FEM interpolation of nodal arrays (exact for the element order)
        #  over nearest-node lookup (first-order, catastrophic for 1/y fields).
        if gamma_nodal is not None:
            gam = gamma_nodal[conn] @ N[g]
        else:
            gam = field.gamma_at(xg, yg)
        if source_nodal is not None:
            src = source_nodal[conn] @ N[g]
        else:
            src = field.source_at(xg, yg)

        ug = Ue @ N[g]
        vg = Ve @ N[g]
        #  u . grad N_b  -- the convective operator acting on each basis function
        adv = ug[:, None] * gxy[:, :, 0] + vg[:, None] * gxy[:, :, 1]

        #  ---- Galerkin terms -------------------------------------------
        #  convection: N_a (u . grad N_b)
        A_e += w[:, None, None] * np.einsum("a,eb->eab", N[g], adv)
        #  diffusion: Gamma grad N_a . grad N_b
        A_e += (w * gam)[:, None, None] * np.einsum("eai,ebi->eab", gxy, gxy)
        #  reaction: sigma N_a N_b   (implicit sink).  sigma may vary in space,
        #  so it is evaluated at the quadrature point like any other coefficient.
        if reaction_nodal is not None:
            sigma = reaction_nodal[conn] @ N[g]
        else:
            sigma = _eval_coeff(field.reaction, xg, yg)
        if sigma is not None:
            A_e += (w * sigma)[:, None, None] * np.outer(N[g], N[g])[None, :, :]
        #  source: N_a f   (explicit, to the RHS)
        b_e += np.einsum("e,a->ea", w * src, N[g])

        #  transient mass: N_a N_b
        if M_e is not None:
            M_e += w[:, None, None] * np.outer(N[g], N[g])[None, :, :]

        #  ---- SUPG, applied to the FULL residual ------------------------
        #  weight perturbation  tau (u . grad N_a)
        if tau_scale != 0.0:
            wt = w * tau
            #  convective part
            A_e += wt[:, None, None] * np.einsum("ea,eb->eab", adv, adv)
            #  reaction part
            if sigma is not None:
                sig_arr = sigma if isinstance(sigma, np.ndarray) else np.full(maps.Ne, float(sigma))
                A_e += (wt * sig_arr)[:, None, None] * np.einsum(
                    "ea,b->eab", adv, N[g])
            #  source part -- omitting this is the classic consistency error
            b_e += (wt * src)[:, None] * adv

    #  ---- scatter to the global scalar system ---------------------------
    #  A scalar field has ONE dof per node, so the maps are the connectivity
    #  itself rather than the interleaved velocity numbering.
    conn = mesh.connect
    n = mesh.n_nodes
    rows = np.repeat(conn[:, :, None], nvn, axis=2).ravel()
    cols = np.repeat(conn[:, None, :], nvn, axis=1).ravel()
    A = sp.coo_matrix((A_e.ravel(), (rows, cols)), shape=(n, n)).tocsr()

    b = np.zeros(n)
    np.add.at(b, conn, b_e)

    #  ---- pseudo-transient continuation ---------------------------------
    #  Adding  M/dt  to the operator and  M phi_old/dt  to the right-hand side
    #  turns the steady problem into a time step toward it.
    #
    #  This is NOT optional for a turbulence closure.  The Spalart-Allmaras sink
    #  coefficient is itself proportional to nu_tilde, so the sink is QUADRATIC in
    #  the unknown, and an undamped fixed-point iteration on it is unstable:
    #  measured on the channel, nu_tilde oscillated between 6e-3 and 9.9 against
    #  an equilibrium of 0.205 -- four orders of magnitude, with no sign of
    #  settling.  The mass term makes each step diagonally dominant and damps
    #  that, and marching dt upward recovers the steady answer.  [KellyKeyes98]
    #
    #  Under-relaxing the UPDATE instead does not fix it: relaxation shrinks the
    #  step but leaves the map itself unstable, which is why the earlier
    #  relax=0.4 attempt still produced a limit cycle.
    if dt is not None:
        Mg = sp.coo_matrix((M_e.ravel(), (rows, cols)), shape=(n, n)).tocsr()
        A = A + Mg / dt
        if phi_old is not None:
            b = b + Mg.dot(np.asarray(phi_old, dtype=float)) / dt
    return A, b


def scalar_dirichlet(mesh, field):
    """Build the Dirichlet constraint set for a scalar field.

    ``field.bc_dirichlet`` maps a boundary-set name to either a constant or a
    callable of (x, y).  The callable form is what a manufactured solution needs,
    since its boundary data is a known function rather than a number.
    """
    dof_val = {}
    for set_name, value in field.bc_dirichlet.items():
        if set_name not in mesh.sets:
            raise KeyError(
                f"boundary set '{set_name}' is not defined for this geometry; "
                f"available: {sorted(mesh.sets)}")
        idx = np.where(mesh.sets[set_name])[0]
        if idx.size == 0:
            continue
        if callable(value):
            vals = np.asarray(value(mesh.coords[idx, 0], mesh.coords[idx, 1]),
                              dtype=float)
            vals = np.broadcast_to(vals, idx.shape)
        else:
            vals = np.full(idx.shape, float(value))
        for k, nd in enumerate(idx):
            dof_val[int(nd)] = float(vals[k])

    dofs = np.array(sorted(dof_val), dtype=np.int64)
    vals = np.array([dof_val[int(d)] for d in dofs], dtype=float)
    return asm.DirichletBC(dofs, vals, mesh.n_nodes)


def solve_scalar(mesh, maps, field, u_nodal, tau_scale=1.0, dt=None,
                 linear_solver=None, linear_tol=1e-12):
    """Solve one scalar transport problem on a frozen velocity field."""
    from ..config import LinearSolver
    from ..fem.solver import solve_linear
    if linear_solver is None:
        linear_solver = LinearSolver.SPSOLVE

    A, b = assemble_scalar(mesh, maps, field, u_nodal, tau_scale, dt)
    bc = scalar_dirichlet(mesh, field)
    Abc, bbc = bc.apply(A, b)
    phi, _ = solve_linear(Abc, bbc, linear_solver, linear_tol)
    return phi


# =============================================================================
#  SECTION 3 -- COUPLING BACK TO MOMENTUM (BOUSSINESQ BUOYANCY)
# =============================================================================

def buoyancy_force(mesh, maps, field, phi, gravity=(0.0, -1.0)):
    """Boussinesq body force from a scalar field.

        f = Ri (phi - phi_ref) g_hat

    THE BOUSSINESQ APPROXIMATION, stated because its limits matter.  Density is
    treated as CONSTANT everywhere except in the body-force term, where it varies
    linearly with the scalar.  That is valid while the relative density change is
    small -- conventionally beta*dT << 1.  Outside that range the full
    variable-density equations are needed, and this term silently under-predicts.

    SIGN CONVENTION.  With gravity pointing in -y and a POSITIVE buoyancy
    coefficient, hot fluid (phi > phi_ref) must rise, so the force is +y.  The
    expression  Ri*(phi - phi_ref)*(0, -1)  would give (0, -Ri*dphi), which is
    DOWNWARD for hot fluid -- wrong.  Hence the explicit negation below: the force
    is  -Ri*dphi*g_hat.  This sign is the single easiest thing to get backwards,
    and the symptom is a plume that sinks, which looks like a physics result
    rather than a bug.

    HOW TO TEST THIS SIGN -- three ways that do NOT work, learned the hard way.
    All three produced a spurious "FAIL" against correct code:

      1. Prescribing the scalar on the whole ``noslip`` set of a closed domain.
         For the unit square that is ALL FOUR walls, so the field is pinned
         everywhere and cannot develop.  The result was phi = 0 in the interior.
      2. Passing per-node values as a dict in ``bc_dirichlet``.  Not supported --
         use a callable of (x, y), which is the documented mechanism.
      3. Checking the DOMAIN MEAN of Fy.  With a linear temperature profile the
         field is antisymmetric about phi_ref, so the buoyancy force is
         antisymmetric too and its mean is machine zero (-9.7e-17 as measured).
         Averaging an antisymmetric field tests nothing.

    The test that DOES work is local: at interior nodes where phi > phi_ref the
    vertical force must be positive, and where phi < phi_ref it must be negative.
    Measured on a channel with a heated lower wall: hot nodes +2.09e-03, cold
    nodes -1.98e-03.  The near-equal magnitudes are themselves correct, being the
    consequence of the antisymmetric temperature field.
    """
    etype = maps.vel_etype
    xy = mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "mass")
    gx, gy = float(gravity[0]), float(gravity[1])

    F = np.zeros(maps.n_vel_dofs)
    phi_e = phi[mesh.connect]

    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dN[g])
        w = wts[g] * detJ
        dphi = (phi_e @ N[g]) - field.ref_value
        #  Negated, per the sign note above: hot fluid rises.
        coef = -field.buoyancy * dphi
        np.add.at(F, maps.gdof_u, np.einsum("e,a->ea", w * coef * gx, N[g]))
        np.add.at(F, maps.gdof_v, np.einsum("e,a->ea", w * coef * gy, N[g]))
    return F


def solve_coupled(mesh, maps, field, momentum_solve, u_init,
                  max_outer=30, tol=1e-8, relax=1.0, verbose=True):
    """Segregated outer iteration for an ACTIVE scalar (two-way coupling).

    Alternates momentum and transport until both stop moving:

        1. solve the scalar on the current velocity
        2. form the buoyancy force from it
        3. re-solve momentum with that force
        4. repeat

    A PASSIVE scalar needs none of this -- one momentum solve followed by one
    transport solve is exact, because the scalar does not affect the flow.  The
    outer loop exists solely for the two-way case, and running it on a passive
    field would waste every iteration after the first.

    ``momentum_solve`` is a callable(body_force) -> velocity, which keeps this
    routine independent of which formulation or nonlinear solver is in use.
    """
    u = np.asarray(u_init, dtype=float).copy()
    phi = None
    hist = []

    for it in range(1, max_outer + 1):
        phi_new = solve_scalar(mesh, maps, field, u)
        if phi is not None and relax != 1.0:
            phi_new = (1.0 - relax) * phi + relax * phi_new
        d_phi = (np.linalg.norm(phi_new - phi) / max(np.linalg.norm(phi_new), 1e-30)
                 if phi is not None else 1.0)
        phi = phi_new

        f_b = buoyancy_force(mesh, maps, field, phi)
        u_new = momentum_solve(f_b)
        d_u = np.linalg.norm(u_new - u) / max(np.linalg.norm(u_new), 1e-30)
        u = u_new

        hist.append(max(d_u, d_phi))
        if verbose:
            print(f"    outer {it:3d} | d_u {d_u:.3e} | d_phi {d_phi:.3e}")
        if max(d_u, d_phi) < tol and it >= 2:
            return u, phi, dict(converged=True, iterations=it, history=hist)

    return u, phi, dict(converged=False, iterations=max_outer, history=hist)


# =============================================================================
#  SECTION 4 -- DERIVED QUANTITIES
# =============================================================================

def nusselt_number(mesh, maps, field, phi, wall_set, L_ref=1.0, dT_ref=1.0):
    """Local and average Nusselt number on a wall.

        Nu = -(L / dT) dphi/dn

    the non-dimensional wall heat flux.  The normal derivative is taken from the
    element gradient at the wall node and projected onto the ANALYTIC wall normal,
    for the same reason the wall shear stress is: on a curved surface a
    coordinate-aligned derivative is wrong almost everywhere.

    The Sherwood number for species transport is the identical calculation with
    the concentration in place of the temperature -- another instance of the four
    physics being one.  [Incropera11] [BirdStewart07]
    """
    from ..fem.solver import _wall_normal

    on_wall = mesh.sets[wall_set]
    nodes = np.where(on_wall)[0]
    if nodes.size == 0:
        return dict(nodes=nodes, Nu_local=np.zeros(0), Nu_avg=float("nan"))

    etype = maps.vel_etype
    conn = mesh.connect
    coords = mesh.coords
    acc = np.zeros(mesh.n_nodes)
    wsum = np.zeros(mesh.n_nodes)

    for e in range(conn.shape[0]):
        nodes_e = conn[e]
        if not on_wall[nodes_e].any():
            continue
        xy_e = coords[nodes_e]
        phi_e = phi[nodes_e]
        for a_loc, n_glob in enumerate(nodes_e):
            if not on_wall[n_glob]:
                continue
            rp = etype.ref_nodes[a_loc]
            dN = etype.shape_grad(*rp)
            Jinv, detJ = el.jacobian_data(xy_e[None, ...], dN)
            gsh = el.push_forward(Jinv, dN)[0]
            dpx = float(gsh[:, 0] @ phi_e)
            dpy = float(gsh[:, 1] @ phi_e)
            nx, ny = _wall_normal(mesh.geom, coords[n_glob])
            #  Negative because heat flows DOWN the gradient: a hot wall losing
            #  heat to cooler fluid has dphi/dn < 0 and Nu > 0.
            dpdn = -(dpx * nx + dpy * ny)
            w = float(detJ[0])
            acc[n_glob] += (L_ref / dT_ref) * dpdn * w
            wsum[n_glob] += w

    wsum[wsum == 0.0] = 1.0
    Nu_all = acc / wsum
    Nu = Nu_all[nodes]
    return dict(nodes=nodes, Nu_local=Nu, Nu_avg=float(Nu.mean()),
                Nu_max=float(Nu.max()), Nu_min=float(Nu.min()))


def scalar_peclet(mesh, maps, field, u_nodal):
    """Element Peclet number for the SCALAR field.

        Pe = |u| h / (2 Gamma)

    Reported for the same reason the momentum Peclet number is: it decides
    whether SUPG is a cure or a consistent perturbation.  And it is a DIFFERENT
    number from the momentum one -- at Sc = 1000 the scalar can be strongly
    convection-dominated while the flow is not, so the two must be judged
    separately.
    """
    tau, h, gam = scalar_tau(maps, u_nodal, field.diffusivity)
    Ue = u_nodal[maps.lgdof_u]
    Ve = u_nodal[maps.lgdof_v]
    pts, wts, N, dN = maps.basis(maps.vel_etype, "reduced")
    speed = np.sqrt((Ue @ N[0]) ** 2 + (Ve @ N[0]) ** 2)
    pe = speed * h / (2.0 * np.maximum(gam, 1e-300))
    return dict(pe_mean=float(pe.mean()), pe_max=float(pe.max()),
                gamma_mean=float(gam.mean()))


# =============================================================================
#  SECTION 9 -- NEWTON SOLUTION OF A NONLINEAR SCALAR TRANSPORT PROBLEM
# =============================================================================
#  Added when the turbulence phase was resumed.  The parked diagnosis had
#  narrowed the closure failure to the NONLINEAR ITERATION -- the assembly passed
#  MMS at third order in the closure regime, the momentum path reproduced the log
#  law when handed an analytic eddy viscosity, and freezing the velocity entirely
#  did not help.  What remained was the sequence of frozen-coefficient solves.
# -----------------------------------------------------------------------------

def newton_scalar(mesh, maps, coeff_fn, u_nodal, phi_init, bc_nodes=None,
                  bc_values=None, tau_scale=0.0, max_iter=40, tol=1e-10,
                  relax=1.0, floor=None, verbose=False,
                  linear_solver=None, dt=None, phi_old=None):
    """Newton's method for the nonlinear scalar transport problem.

    WHY PICARD IS NOT ENOUGH HERE, STATED CONCRETELY
    ------------------------------------------------
    ``assemble_scalar_gp`` freezes the coefficients at the previous iterate: it
    builds sigma(phi_k) and src(phi_k), then solves for phi_{k+1}.  For a sink
    that is LINEAR in phi that is exact.  Turbulence sinks are not:

        Spalart-Allmaras   c_w1 f_w (nu~/d)^2   quadratic in nu~, and f_w itself
                                                depends on nu~
        k-omega            beta* k omega,  beta omega^2

    Freezing sigma means the iteration sees d(sink)/d(phi) = sigma when the true
    derivative of a quadratic sink is 2*sigma.  The iteration is therefore using
    HALF the correct restoring stiffness on its dominant term.  That does not
    merely converge slowly -- it changes which fixed point is stable, which
    matches the recorded symptom exactly: both SA and SST drifted away from an
    equilibrium they were HANDED.

    THE JACOBIAN
    ------------
    The steady weak residual is

        R_a(phi) = INT [ N_a (u.grad phi) + Gamma grad N_a . grad phi
                         + sigma N_a phi - src N_a ] dOmega

    and since Gamma, sigma and src all depend on phi, the Jacobian carries terms
    Picard drops:

        dR_a/dphi_b = INT [ N_a (u.grad N_b)                        convection
                          + Gamma grad N_a . grad N_b               diffusion
                          + (dGamma/dphi) N_b grad N_a . grad phi   <- dropped
                          + sigma N_a N_b                           sink
                          + (dsigma/dphi) N_b N_a phi               <- dropped
                          - (dsrc/dphi) N_a N_b ] dOmega            <- dropped

    Those three marked terms are precisely what Picard omits.  They are obtained
    by CENTRED FINITE DIFFERENCE in phi at each quadrature point, costing two
    extra coefficient evaluations per point and requiring no hand-derived
    formulae for f_w, f_v1, F1, F2 and the rest.  Deriving those by hand -- f_w
    contains a sixth power, S~ has its own nu~ dependence -- is exactly the
    error-prone algebra this project has been bitten by before, so the numerical
    route is the default.  ``verify_jacobian`` checks the result independently.

    ON THE FLOOR
    ------------
    ``floor`` clamps phi from below between iterations, because nu~ and k must
    stay positive.  It is a FLOOR, not a clip to zero: the parked notes record
    that ``np.maximum(nu_t, 0)`` created a RATCHET, since production is linear in
    nu~ so a node at exactly zero has exactly zero production and can never
    recover.  A small positive floor keeps the node alive.

    Returns
    -------
    phi, info  where info carries the residual history, so QUADRATIC convergence
    can be CHECKED rather than assumed -- that is the signature distinguishing a
    correct Jacobian from a merely plausible one.
    """
    from ..config import LinearSolver
    from ..fem.solver import solve_linear

    if linear_solver is None:
        linear_solver = LinearSolver.SPSOLVE

    phi = np.array(phi_init, dtype=float).copy()

    bc_nodes = None if bc_nodes is None else np.asarray(bc_nodes, dtype=np.int64)
    if bc_nodes is not None:
        phi[bc_nodes] = bc_values

    hist = []
    it = 0
    for it in range(1, max_iter + 1):
        J, R = _newton_scalar_system(mesh, maps, coeff_fn, u_nodal, phi,
                                     tau_scale=tau_scale, dt=dt,
                                     phi_old=phi_old)

        #  Dirichlet rows: the increment must vanish where phi is prescribed.
        if bc_nodes is not None:
            R[bc_nodes] = 0.0
            J = J.tolil()
            for nd in bc_nodes:
                J.rows[int(nd)] = [int(nd)]
                J.data[int(nd)] = [1.0]
            J = J.tocsr()

        rnorm = float(np.linalg.norm(R))
        hist.append(rnorm)
        if verbose:
            print(f"      newton {it:2d} | |R| = {rnorm:.6e}")
        if rnorm < tol:
            break

        dphi, _ = solve_linear(J, -R, linear_solver, 1e-13)
        phi = phi + relax * dphi
        if floor is not None:
            phi = np.maximum(phi, floor)
        if bc_nodes is not None:
            phi[bc_nodes] = bc_values

    #  Convergence ORDER, measured from the residual history.  With a correct
    #  Jacobian consecutive residuals satisfy r_{k+1} ~ C r_k^2, so
    #  log(r_{k+1})/log(r_k) tends to 2.  A value near 1 means the Jacobian is
    #  wrong somewhere and Newton has degenerated into a fixed-point iteration --
    #  exactly the failure this routine exists to avoid, so it is measured and
    #  returned rather than trusted.
    order = None
    useful = [r for r in hist if r > 1e-13]
    if len(useful) >= 3:
        r0, r1, r2 = useful[-3:]
        if r0 > r1 > r2 > 0:
            denom = np.log(r1 / r0)
            if abs(denom) > 1e-12:
                order = float(np.log(r2 / r1) / denom)

    return phi, dict(iterations=it, residual=hist[-1] if hist else float("nan"),
                     history=hist, order=order,
                     converged=bool(hist and hist[-1] < tol))


def _newton_scalar_system(mesh, maps, coeff_fn, u_nodal, phi,
                          tau_scale=0.0, dt=None, eps_fd=None, phi_old=None):
    """Assemble the Newton Jacobian and the residual for nonlinear transport.

    ``dt`` AND ``phi_old`` MUST BE PASSED TOGETHER, for the reason recorded at
    length in ``_two_field_system``: with both, the residual carries the
    backward-Euler mass term M(phi - phi_old)/dt and the Jacobian carries its
    derivative M/dt, so the pair is a consistent transient system and marching dt
    upward is pseudo-transient continuation [KellyKeyes98].  ``dt`` ALONE gave the
    Jacobian M/dt while leaving the residual steady, which is Levenberg-Marquardt
    damping toward the STEADY root rather than time marching.

    That distinction is not academic for a turbulence closure.  Spalart-Allmaras has
    production c_b1 S~ nu~ (linear in nu~) and destruction c_w1 f_w (nu~/d)^2
    (quadratic), so BOTH vanish at nu~ = 0 and the trivial laminar root is an exact
    steady solution -- the same trap measured for k-omega, where the trivial root
    turned out to be a global minimum of the merit function and no amount of
    globalisation could avoid it.  So ``dt`` without ``phi_old`` raises here rather
    than quietly solving a different problem.

    Coefficient derivatives are taken by centred finite difference in phi at each
    quadrature point.  The step is SCALED to the local magnitude of phi: a fixed
    absolute step would be far too large where phi ~ 1e-6 (where nu~ starts) and
    lost to round-off where phi is large.
    """
    if dt is not None and phi_old is None:
        raise ValueError(
            "dt was given without phi_old. That combination adds M/dt to the "
            "Jacobian while leaving the residual steady, which is "
            "Levenberg-Marquardt damping toward the steady root rather than "
            "pseudo-transient continuation. Pass phi_old, or dt=None.")

    etype = maps.vel_etype
    conn = mesh.connect
    xy = mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "full")
    nvn = etype.n_nodes

    Pe = phi[conn]
    Ue = u_nodal[maps.lgdof_u]
    Ve = u_nodal[maps.lgdof_v]

    J_e = np.zeros((maps.Ne, nvn, nvn))
    R_e = np.zeros((maps.Ne, nvn))

    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])
        w = wts[g] * detJ

        xg = np.einsum("a,ea->e", N[g], xy[:, :, 0])
        yg = np.einsum("a,ea->e", N[g], xy[:, :, 1])
        ug = Ue @ N[g]
        vg = Ve @ N[g]
        adv = ug[:, None] * gxy[:, :, 0] + vg[:, None] * gxy[:, :, 1]

        phi_gp = Pe @ N[g]
        dphi_x = np.einsum("ea,ea->e", Pe, gxy[:, :, 0])
        dphi_y = np.einsum("ea,ea->e", Pe, gxy[:, :, 1])

        ones = np.ones_like(phi_gp)
        gam, sig, src = coeff_fn(phi_gp, (dphi_x, dphi_y), xg, yg, g)
        gam = np.asarray(gam, dtype=float) * ones
        sig = np.asarray(sig, dtype=float) * ones
        src = np.asarray(src, dtype=float) * ones

        #  Coefficient derivatives d/dphi by centred difference.  The step is
        #  SCALED to the local magnitude of phi: a fixed absolute step would be
        #  far too large where phi ~ 1e-6 (where nu~ starts) and lost to
        #  round-off where phi is large.  This floor is deliberately left
        #  absolute -- see the gradient steps below, where an attempt to make the
        #  equivalent floor relative to a GLOBAL field scale broke k-epsilon.
        step = (eps_fd if eps_fd is not None
                else 1e-6 * np.maximum(np.abs(phi_gp), 1e-8))
        gp_, sp_, cp_ = coeff_fn(phi_gp + step, (dphi_x, dphi_y), xg, yg, g)
        gm_, sm_, cm_ = coeff_fn(phi_gp - step, (dphi_x, dphi_y), xg, yg, g)
        two = 2.0 * step
        dgam = (np.asarray(gp_, dtype=float) * ones
                - np.asarray(gm_, dtype=float) * ones) / two
        dsig = (np.asarray(sp_, dtype=float) * ones
                - np.asarray(sm_, dtype=float) * ones) / two
        dsrc = (np.asarray(cp_, dtype=float) * ones
                - np.asarray(cm_, dtype=float) * ones) / two

        #  ---- DERIVATIVES WITH RESPECT TO grad(phi) ----------------------
        #  A closure coefficient may depend on the GRADIENT of the transported
        #  field, not only on its value.  Spalart-Allmaras does: its source
        #  carries the term c_b2/sigma * |grad nu~|^2.  Measured directly on the
        #  channel configuration, holding nu~ fixed and changing only the
        #  gradient, the SA source moved 0.0867 -> 1.9527 -- a factor of 22.
        #
        #  Omitting these terms is not a small inaccuracy.  Without them the
        #  Jacobian check failed at 3.0e-02 and Newton converged at observed
        #  order 1.10 -- i.e. it had silently degenerated into a fixed-point
        #  iteration, which is exactly the class of method the parked diagnosis
        #  identified as the original defect.  It would have been easy to accept
        #  "it converges now" as success; the order measurement is what exposed
        #  that it was converging for the wrong reason.
        #
        #  The chain rule through the basis functions gives, for a coefficient
        #  C(grad phi),   dC/dphi_b = (dC/d(grad phi)) . grad N_b.
        #
        #  THE FLOOR MATTERS MORE THAN THE 1e-6.  It used to be an absolute
        #  1e-8, which collapses the step to 1e-14 wherever a gradient component
        #  vanishes -- and components vanish EXACTLY, not approximately: a 1-D
        #  channel profile has d/dx == 0 everywhere, and 10.8% of the P1
        #  quadrature-point gradients in this module's gate are exactly 0.0 by
        #  mesh symmetry.
        #
        #  A step that small destroys any coefficient term LINEAR in the
        #  gradient.  The increment 0.05*s then lands at the ulp of a
        #  coefficient whose base is O(1), so the centred difference returns a
        #  quantised 0.022 or 0.044 where the true derivative is 0.05.  A
        #  QUADRATIC term survives untouched -- both perturbed values round to
        #  the same float, the difference is exactly 0, and 0 is the right
        #  answer at g = 0.  That asymmetry is why Spalart-Allmaras, whose only
        #  gradient dependence is |grad nu~|^2, never showed this, while the SST
        #  cross-diffusion term grad k . grad omega is fully exposed to it.
        #
        #  Measured by verify_jacobian: the assembled Jacobian's relative error
        #  against a directional finite difference sat at 8.5e-05 for P1, as a
        #  PLATEAU across six decades of probe step -- the signature of a wrong
        #  Jacobian, not of a noise floor, which is the V-shape P2 showed at
        #  1.2e-08.  With the step scaled by |grad phi| it falls to 7.7e-10.
        #
        #  THE SCALE IS LOCAL, AND THAT IS THE WHOLE POINT.  The first attempt
        #  floored the step at a fraction of the rms gradient over the mesh, which
        #  fixed this test and destroyed k-epsilon: grad(epsilon) in a wall-bounded
        #  channel spans eight orders (~2.4e+08 at the first node off the wall,
        #  ~2.4 at the centreline), so a global floor inflated the step by four
        #  orders in the outer region and the channel gate went from |R| = 9.0e-14
        #  in 4 iterations to 7.0e-02 in 60, non-converged.
        #
        #  So the scale is the magnitude of the gradient VECTOR at this quadrature
        #  point: local, nonzero exactly when one component vanishing is the
        #  problem, and the scale over which the coefficient actually varies.
        #  The |phi|/h term rescues the remaining degenerate case -- a STATIONARY
        #  POINT, where both components vanish together, as they do at the centre
        #  of the gate's state and at the interior extremum of any symmetric
        #  solution.  It is weighted at 1e-3 so it can only win when the gradient
        #  is more than three orders below the value that a smooth field of this
        #  magnitude would imply, i.e. only when the local scale has genuinely
        #  collapsed.  h comes from detJ, which is a length in 2-D up to a factor
        #  the 1e-3 absorbs.
        gmag = np.sqrt(dphi_x ** 2 + dphi_y ** 2)
        hloc = np.sqrt(np.maximum(np.abs(detJ), 1e-300))
        step_gx = 1e-6 * np.maximum(
            np.maximum(gmag, 1e-3 * np.abs(phi_gp) / hloc), 1e-8)
        step_gy = step_gx
        gxp, sxp, cxp = coeff_fn(phi_gp, (dphi_x + step_gx, dphi_y), xg, yg, g)
        gxm, sxm, cxm = coeff_fn(phi_gp, (dphi_x - step_gx, dphi_y), xg, yg, g)
        gyp, syp, cyp = coeff_fn(phi_gp, (dphi_x, dphi_y + step_gy), xg, yg, g)
        gym, sym, cym = coeff_fn(phi_gp, (dphi_x, dphi_y - step_gy), xg, yg, g)
        twx, twy = 2.0 * step_gx, 2.0 * step_gy
        dgam_dgx = (np.asarray(gxp, float) * ones - np.asarray(gxm, float) * ones) / twx
        dgam_dgy = (np.asarray(gyp, float) * ones - np.asarray(gym, float) * ones) / twy
        dsig_dgx = (np.asarray(sxp, float) * ones - np.asarray(sxm, float) * ones) / twx
        dsig_dgy = (np.asarray(syp, float) * ones - np.asarray(sym, float) * ones) / twy
        dsrc_dgx = (np.asarray(cxp, float) * ones - np.asarray(cxm, float) * ones) / twx
        dsrc_dgy = (np.asarray(cyp, float) * ones - np.asarray(cym, float) * ones) / twy

        #  ---- residual --------------------------------------------------
        conv_phi = ug * dphi_x + vg * dphi_y
        R_e += np.einsum("e,a->ea", w * conv_phi, N[g])
        R_e += (w * gam)[:, None] * (gxy[:, :, 0] * dphi_x[:, None]
                                     + gxy[:, :, 1] * dphi_y[:, None])
        R_e += np.einsum("e,a->ea", w * sig * phi_gp, N[g])
        R_e -= np.einsum("e,a->ea", w * src, N[g])
        #  Backward-Euler mass term, paired with the M/dt added to J_e below --
        #  its exact derivative, so residual and Jacobian stay consistent.
        if dt is not None:
            R_e += np.einsum("e,a->ea",
                             w * (phi_gp - (phi_old[conn] @ N[g])) / dt, N[g])

        #  ---- Jacobian: the Picard part ---------------------------------
        J_e += w[:, None, None] * np.einsum("a,eb->eab", N[g], adv)
        J_e += (w * gam)[:, None, None] * np.einsum("eai,ebi->eab", gxy, gxy)
        J_e += (w * sig)[:, None, None] * np.outer(N[g], N[g])[None, :, :]

        #  ---- the three terms Picard DROPS ------------------------------
        gphi = (gxy[:, :, 0] * dphi_x[:, None] + gxy[:, :, 1] * dphi_y[:, None])
        J_e += (w * dgam)[:, None, None] * np.einsum("ea,b->eab", gphi, N[g])
        J_e += (w * dsig * phi_gp)[:, None, None] * np.outer(N[g], N[g])[None, :, :]
        J_e -= (w * dsrc)[:, None, None] * np.outer(N[g], N[g])[None, :, :]

        #  ---- and the grad(phi) dependence ------------------------------
        #  dC/dphi_b = (dC/d(grad phi)) . grad N_b, so each coefficient's
        #  gradient sensitivity contributes a term weighted by grad N_b rather
        #  than by N_b.  gsens_* below IS that contraction, per element and node.
        gsens_gam = (dgam_dgx[:, None] * gxy[:, :, 0]
                     + dgam_dgy[:, None] * gxy[:, :, 1])
        gsens_sig = (dsig_dgx[:, None] * gxy[:, :, 0]
                     + dsig_dgy[:, None] * gxy[:, :, 1])
        gsens_src = (dsrc_dgx[:, None] * gxy[:, :, 0]
                     + dsrc_dgy[:, None] * gxy[:, :, 1])
        #  through Gamma: the diffusive term is Gamma * grad N_a . grad phi
        J_e += w[:, None, None] * np.einsum("ea,eb->eab", gphi, gsens_gam)
        #  through sigma: the reactive term is sigma * N_a * phi
        J_e += (w * phi_gp)[:, None, None] * np.einsum("a,eb->eab", N[g],
                                                      gsens_sig)
        #  through src: enters with a minus sign, as in the residual
        J_e -= w[:, None, None] * np.einsum("a,eb->eab", N[g], gsens_src)

        if dt is not None:
            J_e += (w / dt)[:, None, None] * np.outer(N[g], N[g])[None, :, :]

        if tau_scale != 0.0:
            #  SUPG on the residual.  tau itself is NOT differentiated: it is a
            #  numerical parameter rather than part of the physics, and
            #  differentiating it costs robustness while buying nothing.
            tau, _, _ = scalar_tau(maps, u_nodal, gam, dt)
            wt = w * tau_scale * tau
            R_e += (wt * (conv_phi + sig * phi_gp - src))[:, None] * adv
            J_e += wt[:, None, None] * np.einsum("ea,eb->eab", adv, adv)
            J_e += (wt * sig)[:, None, None] * np.einsum("ea,b->eab", adv, N[g])

    n = mesh.n_nodes
    rows = np.repeat(conn[:, :, None], nvn, axis=2).ravel()
    cols = np.repeat(conn[:, None, :], nvn, axis=1).ravel()
    J = sp.coo_matrix((J_e.ravel(), (rows, cols)), shape=(n, n)).tocsr()
    R = np.zeros(n)
    np.add.at(R, conn, R_e)
    return J, R


def verify_jacobian(mesh, maps, coeff_fn, u_nodal, phi, tau_scale=0.0,
                    n_probe=8, seed=0, verbose=True):
    """Check the assembled Jacobian against a fully numerical directional one.

    THE POINT.  A wrong Jacobian can still converge -- slowly, or to the right
    answer from a good starting guess -- so "it converged" is NOT evidence that
    it is correct.  Directional derivatives of the assembled RESIDUAL are the
    independent check:

        J v  ~=  [ R(phi + h v) - R(phi - h v) ] / (2h)

    where the right-hand side re-assembles only the residual.  RANDOM probe
    directions are used rather than coordinate unit vectors, so a term that is
    wrong in one coupling cannot hide behind an unlucky choice of probe.
    """
    rng = np.random.default_rng(seed)
    J, _ = _newton_scalar_system(mesh, maps, coeff_fn, u_nodal, phi,
                                 tau_scale=tau_scale)
    scale = max(float(np.linalg.norm(phi)) / max(np.sqrt(phi.size), 1.0), 1e-6)
    worst = 0.0
    for _ in range(n_probe):
        v = rng.standard_normal(mesh.n_nodes)
        v /= np.linalg.norm(v)
        h = 1e-6 * scale
        _, Rp = _newton_scalar_system(mesh, maps, coeff_fn, u_nodal,
                                      phi + h * v, tau_scale=tau_scale)
        _, Rm = _newton_scalar_system(mesh, maps, coeff_fn, u_nodal,
                                      phi - h * v, tau_scale=tau_scale)
        fd = (Rp - Rm) / (2.0 * h)
        an = J.dot(v)
        denom = max(float(np.linalg.norm(fd)), 1e-30)
        worst = max(worst, float(np.linalg.norm(an - fd)) / denom)

    ok = worst < 1e-5
    if verbose:
        print(f"    Jacobian vs finite difference: worst relative error "
              f"{worst:.3e}   [{'OK' if ok else 'FAIL'}]")
    return ok, worst


# =============================================================================
#  SECTION 10 -- COUPLED TWO-FIELD NEWTON (k-epsilon, k-omega SST)
# =============================================================================
#  A two-equation closure cannot be solved one field at a time without throwing
#  away the strongest terms in the system.  In k-epsilon the eddy viscosity is
#
#      nu_t = C_mu k^2 / epsilon
#
#  so k appears in the epsilon equation and epsilon appears in the k equation,
#  both nonlinearly.  Freezing one while solving the other is Picard on the
#  DOMINANT coupling -- the same class of linearisation that made the
#  single-field closures look broken until Newton replaced it.
#
#  This section solves both fields simultaneously with the full 2x2 block
#  Jacobian.  Unknowns are ordered BLOCKED, [phi1 ; phi2], rather than
#  interleaved: it keeps the four blocks separately addressable, which matters
#  because the off-diagonal blocks are exactly what a segregated solver drops and
#  therefore what has to be inspectable when something goes wrong.
# -----------------------------------------------------------------------------

def _two_field_system(mesh, maps, coeff_fn, u_nodal, phi1, phi2,
                      tau_scale=0.0, dt=None, phi1_old=None, phi2_old=None):
    """Assemble the 2x2 block Jacobian and the stacked residual.

    ``coeff_fn(p1, p2, grad1, grad2, x, y, gp_index)`` returns

        (Gamma1, sigma1, src1, Gamma2, sigma2, src2)

    every one of which may depend on BOTH fields and BOTH gradients.  All twelve
    partial derivatives are taken by centred finite difference at the quadrature
    point -- six perturbation directions (p1, p2, and the four gradient
    components), each evaluated twice.

    That is 12 extra coefficient evaluations per quadrature point, which is the
    price of not hand-deriving derivatives of F1, F2, the shear-stress limiter
    and the cross-diffusion term.  Those derivatives are genuinely unpleasant --
    F1 contains a fourth power of a ratio of both fields -- and the SA experience
    is the argument: the one term that was hand-omitted there (the grad
    dependence) degraded Newton to first order while still converging, so it
    looked like success.

    ``dt`` AND ``phi1_old``/``phi2_old`` MUST BE PASSED TOGETHER.  With both, the
    residual carries the backward-Euler mass term  M (phi - phi_old)/dt  and the
    Jacobian carries its derivative  M/dt, so the pair is a consistent transient
    system and marching dt upward is pseudo-transient continuation [KellyKeyes98].

    Passing ``dt`` ALONE is a different operator and a trap this signature used to
    contain: the Jacobian got  M/dt  while the residual stayed steady, which is
    Levenberg-Marquardt damping toward the STEADY root, not time marching.  For
    k-omega that distinction is the whole ballgame -- k == 0 is an exact root of
    the steady k equation (measured: ||R_k|| = 4.2e-15, and the k equation is
    exactly homogeneous in k), and it is a GLOBAL MINIMUM of the Newton merit
    function, so a damped steady solve is *attracted* to relaminarisation.  The
    transient residual does not vanish there, which is what selects the physical
    branch.  ``dt`` without the old fields therefore raises rather than silently
    solving a different problem.
    """
    etype = maps.vel_etype
    conn = mesh.connect
    xy = mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "full")
    nvn = etype.n_nodes
    n = mesh.n_nodes

    P1e, P2e = phi1[conn], phi2[conn]
    Ue = u_nodal[maps.lgdof_u]
    Ve = u_nodal[maps.lgdof_v]

    #  Transient state.  Both old fields are required when dt is given -- see the
    #  docstring: dt alone silently changes the operator into a damped steady one.
    if dt is not None:
        if phi1_old is None or phi2_old is None:
            raise ValueError(
                "dt was given without phi1_old/phi2_old. That combination used to "
                "add M/dt to the Jacobian while leaving the residual steady, "
                "which is Levenberg-Marquardt damping toward the steady root "
                "rather than pseudo-transient continuation. Pass both old fields, "
                "or pass dt=None for a steady solve.")
        P1oe, P2oe = np.asarray(phi1_old, dtype=float)[conn], \
            np.asarray(phi2_old, dtype=float)[conn]

    J11 = np.zeros((maps.Ne, nvn, nvn))
    J12 = np.zeros((maps.Ne, nvn, nvn))
    J21 = np.zeros((maps.Ne, nvn, nvn))
    J22 = np.zeros((maps.Ne, nvn, nvn))
    R1e = np.zeros((maps.Ne, nvn))
    R2e = np.zeros((maps.Ne, nvn))

    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])
        w = wts[g] * detJ

        xg = np.einsum("a,ea->e", N[g], xy[:, :, 0])
        yg = np.einsum("a,ea->e", N[g], xy[:, :, 1])
        ug, vg = Ue @ N[g], Ve @ N[g]
        adv = ug[:, None] * gxy[:, :, 0] + vg[:, None] * gxy[:, :, 1]

        p1 = P1e @ N[g]
        p2 = P2e @ N[g]
        d1x = np.einsum("ea,ea->e", P1e, gxy[:, :, 0])
        d1y = np.einsum("ea,ea->e", P1e, gxy[:, :, 1])
        d2x = np.einsum("ea,ea->e", P2e, gxy[:, :, 0])
        d2y = np.einsum("ea,ea->e", P2e, gxy[:, :, 1])
        ones = np.ones_like(p1)

        def C(a, b, gx1, gy1, gx2, gy2):
            out = coeff_fn(a, b, (gx1, gy1), (gx2, gy2), xg, yg, g)
            return [np.asarray(q, dtype=float) * ones for q in out]

        base = C(p1, p2, d1x, d1y, d2x, d2y)
        gam1, sig1, src1, gam2, sig2, src2 = base

        #  Centred differences in each of the six directions.
        #
        #  The GRADIENT steps are scaled by the magnitude of each field's
        #  gradient VECTOR at this quadrature point, not by the component being
        #  perturbed.  The floors were an absolute 1e-10, which drops the step to
        #  1e-16 wherever a component vanishes -- and here that is the normal
        #  case, not an edge case: a 1-D channel has d/dx == 0 at every point.
        #  At that step size any coefficient term LINEAR in the perturbed
        #  component is annihilated, because the increment lands below the ulp of
        #  the coefficient's own magnitude.  The SST cross-diffusion term,
        #  2(1-F1) sigma_w2/omega grad k . grad omega, is exactly that shape in
        #  both gradients, so this block is the most exposed in the solver.
        #
        #  Measured by verify_two_field_jacobian: 2.8e-03 relative error on P1
        #  with the absolute floors, 2.1e-09 with these.  The scale must be
        #  LOCAL -- see _newton_scalar_system, where a global rms floor left this
        #  test happy and took k-epsilon from converged to not.  The two VALUE
        #  steps keep their absolute floors: no failure was ever observed there,
        #  and k and epsilon span orders of magnitude across a channel.
        def deriv(which):
            hl = np.sqrt(np.maximum(np.abs(detJ), 1e-300))
            q1 = np.maximum(np.sqrt(d1x ** 2 + d1y ** 2),
                            1e-3 * np.abs(p1) / hl)
            q2 = np.maximum(np.sqrt(d2x ** 2 + d2y ** 2),
                            1e-3 * np.abs(p2) / hl)
            s1 = 1e-6 * np.maximum(np.abs(p1), 1e-10)
            s2 = 1e-6 * np.maximum(np.abs(p2), 1e-10)
            sg1x = 1e-6 * np.maximum(q1, 1e-10)
            sg1y = sg1x
            sg2x = 1e-6 * np.maximum(q2, 1e-10)
            sg2y = sg2x
            if which == "p1":
                hp = C(p1 + s1, p2, d1x, d1y, d2x, d2y)
                hm = C(p1 - s1, p2, d1x, d1y, d2x, d2y)
                st = s1
            elif which == "p2":
                hp = C(p1, p2 + s2, d1x, d1y, d2x, d2y)
                hm = C(p1, p2 - s2, d1x, d1y, d2x, d2y)
                st = s2
            elif which == "g1x":
                hp = C(p1, p2, d1x + sg1x, d1y, d2x, d2y)
                hm = C(p1, p2, d1x - sg1x, d1y, d2x, d2y)
                st = sg1x
            elif which == "g1y":
                hp = C(p1, p2, d1x, d1y + sg1y, d2x, d2y)
                hm = C(p1, p2, d1x, d1y - sg1y, d2x, d2y)
                st = sg1y
            elif which == "g2x":
                hp = C(p1, p2, d1x, d1y, d2x + sg2x, d2y)
                hm = C(p1, p2, d1x, d1y, d2x - sg2x, d2y)
                st = sg2x
            else:
                hp = C(p1, p2, d1x, d1y, d2x, d2y + sg2y)
                hm = C(p1, p2, d1x, d1y, d2x, d2y - sg2y)
                st = sg2y
            return [(a - b) / (2.0 * st) for a, b in zip(hp, hm)]

        D_p1 = deriv("p1")
        D_p2 = deriv("p2")
        D_g1x, D_g1y = deriv("g1x"), deriv("g1y")
        D_g2x, D_g2y = deriv("g2x"), deriv("g2y")

        #  grad N_a . grad phi_i, per element and local node.
        gp1 = gxy[:, :, 0] * d1x[:, None] + gxy[:, :, 1] * d1y[:, None]
        gp2 = gxy[:, :, 0] * d2x[:, None] + gxy[:, :, 1] * d2y[:, None]
        NN = np.outer(N[g], N[g])[None, :, :]

        #  ---- residuals -------------------------------------------------
        conv1 = ug * d1x + vg * d1y
        conv2 = ug * d2x + vg * d2y
        R1e += np.einsum("e,a->ea", w * conv1, N[g])
        R1e += (w * gam1)[:, None] * gp1
        R1e += np.einsum("e,a->ea", w * (sig1 * p1 - src1), N[g])
        R2e += np.einsum("e,a->ea", w * conv2, N[g])
        R2e += (w * gam2)[:, None] * gp2
        R2e += np.einsum("e,a->ea", w * (sig2 * p2 - src2), N[g])

        #  Backward-Euler mass term,  M (phi - phi_old)/dt.  Its derivative with
        #  respect to phi is exactly the  M/dt  added to J11/J22 below, so the
        #  transient residual and Jacobian are a consistent pair.  Without this
        #  term the steady root is the target and, for k-omega, the trivial root
        #  k == 0 is a global minimum of the merit function.
        if dt is not None:
            R1e += np.einsum("e,a->ea", w * (p1 - P1oe @ N[g]) / dt, N[g])
            R2e += np.einsum("e,a->ea", w * (p2 - P2oe @ N[g]) / dt, N[g])

        #  ---- diagonal blocks: the Picard part --------------------------
        lap = np.einsum("eai,ebi->eab", gxy, gxy)
        J11 += w[:, None, None] * np.einsum("a,eb->eab", N[g], adv)
        J11 += (w * gam1)[:, None, None] * lap
        J11 += (w * sig1)[:, None, None] * NN
        J22 += w[:, None, None] * np.einsum("a,eb->eab", N[g], adv)
        J22 += (w * gam2)[:, None, None] * lap
        J22 += (w * sig2)[:, None, None] * NN
        if dt is not None:
            J11 += (w / dt)[:, None, None] * NN
            J22 += (w / dt)[:, None, None] * NN

        #  ---- coefficient sensitivities, all four blocks ----------------
        #  For equation i and unknown field j, each coefficient contributes
        #  through its value derivative (weighted by N_b) and its gradient
        #  derivative (weighted by grad N_b, via the chain rule).
        def add(block, eq_gphi, eq_p, dval, dgx, dgy, sign_src=False):
            """Accumulate one coefficient's sensitivity into a Jacobian block."""
            dgam, dsig, dsrc = dval
            ggam = dgx[0][:, None] * gxy[:, :, 0] + dgy[0][:, None] * gxy[:, :, 1]
            gsig = dgx[1][:, None] * gxy[:, :, 0] + dgy[1][:, None] * gxy[:, :, 1]
            gsrc = dgx[2][:, None] * gxy[:, :, 0] + dgy[2][:, None] * gxy[:, :, 1]
            block += (w * dgam)[:, None, None] * np.einsum("ea,b->eab",
                                                           eq_gphi, N[g])
            block += w[:, None, None] * np.einsum("ea,eb->eab", eq_gphi, ggam)
            block += (w * dsig * eq_p)[:, None, None] * NN
            block += (w * eq_p)[:, None, None] * np.einsum("a,eb->eab",
                                                           N[g], gsig)
            block -= (w * dsrc)[:, None, None] * NN
            block -= w[:, None, None] * np.einsum("a,eb->eab", N[g], gsrc)

        #  equation 1 (indices 0,1,2 of the coefficient tuple)
        add(J11, gp1, p1, (D_p1[0], D_p1[1], D_p1[2]),
            (D_g1x[0], D_g1x[1], D_g1x[2]), (D_g1y[0], D_g1y[1], D_g1y[2]))
        add(J12, gp1, p1, (D_p2[0], D_p2[1], D_p2[2]),
            (D_g2x[0], D_g2x[1], D_g2x[2]), (D_g2y[0], D_g2y[1], D_g2y[2]))
        #  equation 2 (indices 3,4,5)
        add(J22, gp2, p2, (D_p2[3], D_p2[4], D_p2[5]),
            (D_g2x[3], D_g2x[4], D_g2x[5]), (D_g2y[3], D_g2y[4], D_g2y[5]))
        add(J21, gp2, p2, (D_p1[3], D_p1[4], D_p1[5]),
            (D_g1x[3], D_g1x[4], D_g1x[5]), (D_g1y[3], D_g1y[4], D_g1y[5]))

        if tau_scale != 0.0:
            tau1, _, _ = scalar_tau(maps, u_nodal, gam1, dt)
            tau2, _, _ = scalar_tau(maps, u_nodal, gam2, dt)
            wt1, wt2 = w * tau_scale * tau1, w * tau_scale * tau2
            R1e += (wt1 * (conv1 + sig1 * p1 - src1))[:, None] * adv
            R2e += (wt2 * (conv2 + sig2 * p2 - src2))[:, None] * adv
            J11 += wt1[:, None, None] * np.einsum("ea,eb->eab", adv, adv)
            J11 += (wt1 * sig1)[:, None, None] * np.einsum("ea,b->eab",
                                                          adv, N[g])
            J22 += wt2[:, None, None] * np.einsum("ea,eb->eab", adv, adv)
            J22 += (wt2 * sig2)[:, None, None] * np.einsum("ea,b->eab",
                                                          adv, N[g])

    rows = np.repeat(conn[:, :, None], nvn, axis=2).ravel()
    cols = np.repeat(conn[:, None, :], nvn, axis=1).ravel()

    def blk(arr):
        return sp.coo_matrix((arr.ravel(), (rows, cols)), shape=(n, n)).tocsr()

    J = sp.bmat([[blk(J11), blk(J12)], [blk(J21), blk(J22)]], format="csr")
    R = np.zeros(2 * n)
    np.add.at(R[:n], conn, R1e)
    np.add.at(R[n:], conn, R2e)
    return J, R


def newton_two_field(mesh, maps, coeff_fn, u_nodal, phi1_init, phi2_init,
                     bc1=None, bc2=None, tau_scale=0.0, max_iter=40,
                     tol=1e-10, relax=1.0, floor1=None, floor2=None,
                     verbose=False, linear_solver=None, dt=None,
                     periodic=None, phi1_old=None, phi2_old=None):
    """Coupled Newton for a two-equation closure.

    ``bc1`` and ``bc2`` are ``(nodes, values)`` pairs.  ``floor1``/``floor2``
    keep the fields positive between iterations -- k, epsilon and omega are all
    non-negative quantities and a negative intermediate makes nu_t meaningless.

    PSEUDO-TRANSIENT USE.  Pass ``dt`` together with ``phi1_old``/``phi2_old`` to
    solve one backward-Euler step instead of the steady problem; march dt upward
    to recover the steady answer [KellyKeyes98].  For k-omega this is not an
    optional accelerator but the only way to reach the turbulent branch: the
    steady k equation is exactly homogeneous in k, so k == 0 is an exact root AND
    a global minimum of the merit function this routine minimises, which makes a
    steady solve *attracted* to relaminarisation regardless of the initial guess.
    ``dt`` without the old fields now raises rather than quietly solving a damped
    steady problem.

    ``floor1``/``floor2`` ARE ENFORCED AS AN ACTIVE SET, not by clipping.  A node
    sitting on its bound whose residual pushes it further in is held fixed for that
    iteration (its row becomes the identity), so the computed direction is a Newton
    direction on the free subspace and descends there.  Clipping the trial point
    afterwards instead deletes those components from the step and can turn a descent
    direction into an ascent: measured on the SST channel with 222 nodes at the k
    floor, the descent ratio was -1.000000 for the exact direction and **+1323** for
    the clipped one, so all 25 backtracking halvings were rejected and this routine
    returned its input BIT-FOR-BIT with ``converged=False``.  An exactly-zero
    increment from here means that, not slow convergence.

    TWO CONSEQUENCES OF THE ACTIVE SET, both deliberate.  (1) The reported
    ``residual`` is measured with the active rows zeroed, which is the correct
    convergence measure for a bound-constrained problem -- the KKT condition asks
    for a vanishing residual on the FREE variables and a sign condition on the
    bound ones, not a vanishing residual everywhere.  (2) The ``np.maximum``
    projection is still applied in the line search, because a node strictly inside
    the feasible set can still overshoot past the bound; that case is benign, since
    shortening the step restores feasibility, which is exactly what backtracking
    does.  The pathological case was the one no step length could fix.
    They are FLOORS, not clips to zero, for the reason recorded in
    ``newton_scalar``: production is linear in k, so a node pinned at exactly
    zero can never recover.

    The returned ``order`` is the measured convergence order.  It is the check
    that matters: a two-field Newton that has one off-diagonal block wrong still
    converges, just linearly, and reports success.  That is precisely how the
    missing gradient term hid in the single-field case.

    A KNOWN LIMITATION, MEASURED.  Both the convergence test and the line search
    use the GLOBAL residual norm, and that is inadequate when one equation is far
    more stiffly scaled than the other.  On the k-omega SST channel, integrating
    to the wall gives omega_wall = 60 nu/(beta1 d1^2) = 2.5e6, so the sink
    beta* omega^2 reaches ~5e11 and ||R|| = 2.0e6 is set almost entirely by a
    handful of wall nodes -- even at the analytic equilibrium the k equation
    contributes 1.77 against the omega equation's 762.  A norm dominated by a
    few rows cannot detect progress elsewhere, so the line search accepts or
    rejects on essentially irrelevant information.

    The fix is not a better line search; it is to remove the disparity.  Either
    scale each equation by a per-row reference (row equilibration), or transport
    log(omega) instead of omega -- omega spans 16 to 8e12 across this channel
    while log(omega) spans a factor of three.  Recorded rather than patched,
    because it changes the formulation rather than a parameter.

    ``periodic`` is an ``assembly.PeriodicConstraint`` over the STACKED 2n system
    (build it with ``assembly.periodic_two_field_x``).  When given, each Newton
    solve is performed on the reduced system and the increment is prolonged back.

    THE RESIDUAL NORM IS TAKEN ON THE REDUCED RESIDUAL, and that is not
    optional.  At a slave dof the individual residual does not vanish -- only the
    SUM of the slave row and its master row does, because that sum is the row the
    reduced system solved.  Measured on the momentum path, the unreduced residual
    sat at 8.2e-01 at a solution whose reduced residual was 8.9e-14: a factor of
    9.3e12, and O(1) at the exact answer.  Using it here would make ``tol``
    unreachable and the line search would compare two irrelevant numbers -- which
    is the same class of error as the Dirichlet-row bug recorded below, where a
    residual measured on different row sets made every trial step look worse.
    """
    from ..config import LinearSolver
    from ..fem.solver import solve_linear

    if linear_solver is None:
        linear_solver = LinearSolver.SPSOLVE

    n = mesh.n_nodes
    p1 = np.array(phi1_init, dtype=float).copy()
    p2 = np.array(phi2_init, dtype=float).copy()

    def apply_bc(p, bc):
        if bc is not None:
            p[np.asarray(bc[0], dtype=np.int64)] = bc[1]
        return p

    p1, p2 = apply_bc(p1, bc1), apply_bc(p2, bc2)

    hist = []
    it = 0

    def _norm(R):
        """Residual norm, reduced when a periodic constraint is active.

        See the docstring: at a slave dof only the slave+master row SUM goes to
        zero, and ``T^T`` performs exactly that summation.
        """
        return float(np.linalg.norm(periodic.T.T @ R if periodic is not None
                                    else R))

    for it in range(1, max_iter + 1):
        J, R = _two_field_system(mesh, maps, coeff_fn, u_nodal, p1, p2,
                                 tau_scale=tau_scale, dt=dt,
                                 phi1_old=phi1_old, phi2_old=phi2_old)
        rows_fixed = []
        if bc1 is not None:
            rows_fixed += [int(i) for i in np.asarray(bc1[0])]
        if bc2 is not None:
            rows_fixed += [n + int(i) for i in np.asarray(bc2[0])]

        #  ---- ACTIVE SET FOR THE BOUNDS ---------------------------------
        #  A bound enforced by clipping the trial point AFTERWARDS deletes those
        #  components from the step, and the mutilated direction need not descend
        #  even though the Newton direction does.  Measured on the SST channel with
        #  222 nodes at the k floor and their steps pointing further down, the
        #  descent ratio g.(T^T J q)/||g||^2 was
        #        -1.000000  for the exact direction d
        #     +1323.18      for the floor-projected direction
        #  so every one of the 25 backtracking halvings was rejected and this
        #  routine returned its input BIT-FOR-BIT with converged=False -- an
        #  exactly-zero increment that reads as a converged outer loop.
        #
        #  The fix is to tell the linear solve about the constraint instead of
        #  imposing it afterwards: a node at its bound whose residual pushes it
        #  further in is held FIXED for this iteration (row -> identity, rhs -> 0),
        #  so the direction is a Newton direction on the free subspace and descends
        #  there.  The set is recomputed every iteration, so a node that wants to
        #  come off its bound does so on the next one.
        #
        #  R_i > 0 is the test for "pushing further down": the step solves J d = -R,
        #  so a positive residual drives a negative increment in the diagonally
        #  dominant case that holds here.
        active = []
        if floor1 is not None:
            at1 = (p1 <= floor1 * (1.0 + 1e-12)) & (R[:n] > 0.0)
            active += [int(i) for i in np.where(at1)[0]]
        if floor2 is not None:
            at2 = (p2 <= floor2 * (1.0 + 1e-12)) & (R[n:] > 0.0)
            active += [n + int(i) for i in np.where(at2)[0]]
        n_active = len(active)
        rows_fixed = list(dict.fromkeys(rows_fixed + active))

        if rows_fixed:
            R[rows_fixed] = 0.0
            J = J.tolil()
            for r in rows_fixed:
                J.rows[r] = [r]
                J.data[r] = [1.0]
            J = J.tocsr()

        rn = _norm(R)
        hist.append(rn)
        if verbose:
            print(f"      newton {it:2d} | |R| = {rn:.6e}"
                  + (f" | active bounds {n_active}" if n_active else ""))
        if rn < tol:
            break

        try:
            if periodic is None:
                d, _ = solve_linear(J, -R, linear_solver, 1e-13)
            else:
                #  Dirichlet rows are already eliminated above, so the reduction
                #  is applied second -- the same order the momentum path uses.
                Jr, Rr = periodic.apply(J, -R)
                dr, _ = solve_linear(Jr, Rr, linear_solver, 1e-13)
                d = periodic.prolong(dr)
        except Exception:
            break
        if not np.all(np.isfinite(d)):
            break

        #  BACKTRACKING LINE SEARCH.  A full Newton step is only justified near
        #  the solution; k-omega is stiff enough (omega ~ 1/y^2 near a wall) that
        #  an undamped step from a rough guess drives k negative or omega to its
        #  floor, and the NEXT Jacobian is then singular -- which surfaces as a
        #  factorisation failure rather than as a visible divergence.
        #
        #  The step is halved until the residual actually decreases.  This is a
        #  globalisation only: it changes the PATH, never the fixed point, so a
        #  converged answer is the same answer.
        step = relax
        accepted = False
        for _ in range(25):
            t1 = p1 + step * d[:n]
            t2 = p2 + step * d[n:]
            if floor1 is not None:
                t1 = np.maximum(t1, floor1)
            if floor2 is not None:
                t2 = np.maximum(t2, floor2)
            t1, t2 = apply_bc(t1, bc1), apply_bc(t2, bc2)
            try:
                #  Same operator as the residual `rn` was measured with: if this
                #  trial were assembled steady while rn was transient, the line
                #  search would compare two different functions -- the same class
                #  of error as the Dirichlet-row mismatch recorded below.
                _, Rt = _two_field_system(mesh, maps, coeff_fn, u_nodal, t1, t2,
                                          tau_scale=tau_scale, dt=dt,
                                          phi1_old=phi1_old, phi2_old=phi2_old)
            except Exception:
                step *= 0.5
                continue
            #  ARMIJO-STYLE ACCEPTANCE, not a strict decrease.  Requiring
            #  ||R_new|| < ||R_old|| exactly is too aggressive near the solution:
            #  once Newton is converging quadratically the residual is already at
            #  round-off, a full step cannot improve it measurably, and a strict
            #  test rejects a perfectly good step and aborts the solve.  That is
            #  not hypothetical -- a strict test broke the two-field MMS gate,
            #  stalling it at |R| = 1.9e-04 after 3 iterations where the
            #  undamped iteration had reached 2.6e-15 in 5.
            #
            #  Accepting a small relative INCREASE keeps the globalisation where
            #  it is needed (far from the solution, where steps overshoot) while
            #  letting full Newton steps through near convergence.
            #  Zero the SAME Dirichlet rows before comparing.  rn was measured
            #  after those rows were cleared, while a freshly assembled residual
            #  still carries them -- comparing the two is apples to oranges, and
            #  the constrained rows are large enough that EVERY trial step then
            #  looks worse and is rejected.  That bug made the line search abort
            #  after 2-3 iterations and silently report a non-converged answer.
            if rows_fixed:
                Rt[rows_fixed] = 0.0
            if np.all(np.isfinite(Rt)) and _norm(Rt) <= rn * (1.0 + 1e-8):
                p1, p2, accepted = t1, t2, True
                break
            step *= 0.5
        if not accepted:
            break

    order = None
    useful = [r for r in hist if r > 1e-13]
    if len(useful) >= 3:
        r0, r1, r2 = useful[-3:]
        if r0 > r1 > r2 > 0:
            den = np.log(r1 / r0)
            if abs(den) > 1e-12:
                order = float(np.log(r2 / r1) / den)

    return p1, p2, dict(iterations=it, residual=hist[-1] if hist else float("nan"),
                        history=hist, order=order,
                        converged=bool(hist and hist[-1] < tol))


def verify_two_field_jacobian(mesh, maps, coeff_fn, u_nodal, phi1, phi2,
                              tau_scale=0.0, n_probe=6, seed=0, verbose=True):
    """Directional-derivative check on the full 2x2 block Jacobian.

    The probe vectors span BOTH fields at once, so an error confined to an
    off-diagonal block cannot hide: a probe that perturbs only phi1 would leave
    dR1/dphi2 untested, which is exactly the block a segregated solver omits.
    """
    rng = np.random.default_rng(seed)
    n = mesh.n_nodes
    J, _ = _two_field_system(mesh, maps, coeff_fn, u_nodal, phi1, phi2,
                             tau_scale=tau_scale)
    scale = max(float(np.linalg.norm(np.concatenate([phi1, phi2])))
                / max(np.sqrt(2 * n), 1.0), 1e-8)
    worst = 0.0
    for _ in range(n_probe):
        v = rng.standard_normal(2 * n)
        v /= np.linalg.norm(v)
        h = 1e-6 * scale
        _, Rp = _two_field_system(mesh, maps, coeff_fn, u_nodal,
                                  phi1 + h * v[:n], phi2 + h * v[n:],
                                  tau_scale=tau_scale)
        _, Rm = _two_field_system(mesh, maps, coeff_fn, u_nodal,
                                  phi1 - h * v[:n], phi2 - h * v[n:],
                                  tau_scale=tau_scale)
        fd = (Rp - Rm) / (2.0 * h)
        an = J.dot(v)
        worst = max(worst, float(np.linalg.norm(an - fd))
                    / max(float(np.linalg.norm(fd)), 1e-30))
    ok = worst < 1e-5
    if verbose:
        print(f"    2x2 block Jacobian vs finite difference: worst relative "
              f"error {worst:.3e}   [{'OK' if ok else 'FAIL'}]")
    return ok, worst


# =============================================================================
#  SECTION 11 -- THE MODULE GATE
# =============================================================================
#  The two checks above are the strongest verification this module has, and
#  until this gate was written NOTHING CALLED EITHER OF THEM.  They take a mesh,
#  a maps object, a coefficient callback and a state, so they cannot run without
#  a harness, and no harness existed -- a grep across the tree found the two
#  names only in their own definitions and in one docstring.
#
#  What that meant in practice: the closest thing to a test of this module was
#  the MMS scalar study, whose coefficients depend on POSITION ONLY.  Its own
#  comment says so, and says why -- it isolates the assembly of variable
#  coefficients from the nonlinearity of a real closure.  So the entire
#  coefficient-derivative apparatus below _newton_scalar_system (nine finite
#  differences per quadrature point, three in phi and six in grad phi) was
#  exercised by nothing at all.
#
#  The coefficients here are therefore chosen to be nastier than any real
#  closure: every one of Gamma, sigma and the source depends on the transported
#  field AND on both components of its gradient, so all nine derivative paths
#  carry weight.  A coefficient set that happened to be linear, or independent
#  of the gradient, would pass while leaving most of that code untested -- which
#  is precisely the trap the MMS study fell into.
# -----------------------------------------------------------------------------

def _gate_coeff_single(phi, grad, x, y, gp):
    """A deliberately awkward nonlinear coefficient set for one field.

    Gamma carries |grad phi|^2, the dependence Spalart-Allmaras has and the one
    whose omission degraded Newton to first order while still converging.
    sigma reads ONE gradient component, so a Jacobian that treated the two
    symmetrically could not pass by accident.  The source is cubic in phi and
    quadratic in the other component.  Gamma stays positive for any state, and
    sigma for any state this gate uses.
    """
    gx, gy = grad
    gam = 0.05 + 0.02 * phi ** 2 + 0.01 * (gx * gx + gy * gy)
    sig = 0.80 + 0.30 * np.sin(phi) + 0.05 * gx
    src = (np.cos(np.pi * x) * np.sin(np.pi * y)
           + 0.20 * phi ** 3 + 0.15 * gy * gy)
    return gam, sig, src


def _gate_coeff_two(p1, p2, g1, g2, x, y, gp):
    """A k-epsilon-shaped coupling: every one of the four blocks is populated.

    The shared eddy viscosity is a ratio of the two fields, so it appears in
    both diffusivities and both off-diagonal blocks are dense.  Each source
    reads the OTHER field's gradient -- the term a segregated solver drops
    entirely, and the reason the probe vectors span both fields at once.
    """
    g1x, g1y = g1
    g2x, g2y = g2
    nut = 0.09 * p1 ** 2 / (p2 + 1.0)          # C_mu k^2 / eps, in shape
    gam1 = 0.05 + nut
    gam2 = 0.05 + nut / 1.3                    # sigma_eps = 1.3
    sig1 = 0.40 + 0.20 * p2 / (1.0 + p1 ** 2)
    sig2 = 0.60 + 0.30 * p1
    src1 = (np.sin(np.pi * x) + 0.10 * (g2x * g2x + g2y * g2y)
            + 0.05 * p1 * p2)
    src2 = np.cos(np.pi * y) + 0.10 * g1x * g1y + 0.05 * p2 * p2
    return gam1, sig1, src1, gam2, sig2, src2


def _gate_state(element="P2", h=0.09):
    """Build (mesh, maps, u_nodal, phi, phi1, phi2) on the unit square.

    The velocity is a solid-body-free rotational field, divergence free by
    construction so the convective operator is skew and cannot mask a sign
    error in the reaction term with a spurious dilatation.
    """
    from ..fem import mesh as meshmod
    from ..config import Geometry, MeshType

    mesh = meshmod.generate(Geometry.UNIT_SQUARE, MeshType.UNSTRUCTURED_TRI,
                            element, h_target=h, grade=False, verbose=False)
    maps = asm.AssemblyMaps(mesh)
    x, y = mesh.coords[:, 0], mesh.coords[:, 1]

    #  Interleaved [u0 v0 u1 v1 ...], the layout maps.lgdof_u/_v index into.
    if maps.n_eval_dofs != 2 * mesh.n_nodes:
        raise AssertionError(
            f"gate assumes interleaved velocity dofs: n_eval_dofs="
            f"{maps.n_eval_dofs} but 2*n_nodes={2 * mesh.n_nodes}")
    u_nodal = np.zeros(maps.n_eval_dofs)
    u_nodal[0::2] = np.sin(np.pi * x) * np.cos(np.pi * y)
    u_nodal[1::2] = -np.cos(np.pi * x) * np.sin(np.pi * y)

    phi = np.sin(np.pi * x) * np.sin(np.pi * y) + 0.5
    #  Both two-field states stay comfortably positive: the shared eddy
    #  viscosity divides by (p2 + 1), and a state that strayed near p2 = -1
    #  would be testing the coefficient's pole rather than the Jacobian.
    phi1 = 1.0 + 0.30 * np.sin(np.pi * x) * np.cos(np.pi * y)
    phi2 = 2.0 + 0.40 * np.cos(np.pi * x) * np.sin(np.pi * y)
    return mesh, maps, u_nodal, phi, phi1, phi2


def _self_test(verbose=True):
    """Module gate: the Newton Jacobians for nonlinear scalar transport.

    Runs :func:`verify_jacobian` and :func:`verify_two_field_jacobian` -- which
    had no caller before this gate existed -- on both element orders, and then
    a CONTROL that proves the check can fail.

    THE CONTROL.  A Jacobian check that passes is only evidence if it would
    have failed on a wrong Jacobian, and this project has the wrong Jacobian
    available for free: with SUPG active, ``_newton_scalar_system`` assembles
    the stabilised residual but omits the derivative of the stabilisation, a
    known and deliberate omission (it is why Newton drops to first order with
    tau > 0, and why every gate here runs at ``tau_scale = 0``).  Turning
    stabilisation on therefore MUST make the finite-difference check fail.  If
    it did not, the check would be insensitive to a missing Jacobian term and
    the passing result above would mean nothing.

    This mirrors ``config._self_test``, which tests configurations that must be
    REJECTED as well as accepted: a check that cannot fail is not a check.
    """
    lines = []

    def say(msg=""):
        lines.append(msg)
        if verbose:
            print(msg)

    say("=" * 78)
    say("  SCALAR TRANSPORT -- NEWTON JACOBIAN GATE")
    say("=" * 78)
    ok = True

    for element in ("P1", "P2"):
        mesh, maps, u_nodal, phi, phi1, phi2 = _gate_state(element)
        say(f"\n  {element} on the unit square, {mesh.n_nodes} nodes, "
            f"{mesh.n_elements} elements   (tau_scale = 0)")

        good1, worst1 = verify_jacobian(mesh, maps, _gate_coeff_single,
                                        u_nodal, phi, tau_scale=0.0,
                                        verbose=False)
        say(f"    single field, 8 random probes    {worst1:.3e}   "
            f"[{'OK' if good1 else 'FAIL'}]   (bar 1e-5)")
        ok = ok and good1

        good2, worst2 = verify_two_field_jacobian(mesh, maps, _gate_coeff_two,
                                                  u_nodal, phi1, phi2,
                                                  tau_scale=0.0, verbose=False)
        say(f"    2x2 block, 6 probes spanning both {worst2:.3e}   "
            f"[{'OK' if good2 else 'FAIL'}]   (bar 1e-5)")
        ok = ok and good2

    #  ---- the control: the check must FAIL on a knowingly wrong Jacobian ----
    mesh, maps, u_nodal, phi, phi1, phi2 = _gate_state("P2")
    _, worst_supg = verify_jacobian(mesh, maps, _gate_coeff_single, u_nodal,
                                    phi, tau_scale=1.0, verbose=False)
    #  Two orders of magnitude clear of the 1e-5 bar, so this cannot be read as
    #  the consistent case with a slightly unlucky probe.
    discriminates = worst_supg > 1e-3
    say(f"\n  CONTROL, tau_scale = 1 (SUPG derivative knowingly omitted)")
    say(f"    same check, same state             {worst_supg:.3e}   "
        f"[{'DETECTED' if discriminates else 'MISSED'}]   (needs > 1e-3)")
    if not discriminates:
        say("    -> the check did NOT notice a Jacobian term that is known to")
        say("       be missing, so the passes above are not evidence.")
    ok = ok and discriminates

    say("\n" + "-" * 78)
    say(f"  >>> SCALAR JACOBIAN GATE {'PASSED' if ok else 'FAILED'} <<<")
    say("=" * 78)
    return dict(passed=bool(ok), report="\n".join(lines))


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_test(verbose=True)["passed"] else 1)
