# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.physics.mass_momentum -- CONSISTENT MASS-MOMENTUM TRANSPORT
================================================================================

WHAT WAS AUDITED, AND WHAT THE AUDIT GOT SLIGHTLY WRONG
-------------------------------------------------------
The earlier audit of this item (recorded in ``CleanState_KIRO2.md`` #15) found
that the two-phase driver advances momentum as

    M(rho^n) (u^{n+1} - u^n)/dt + A u^{n+1} = F                          (NC)

rather than the conservative

    (M(rho^{n+1}) u^{n+1} - M(rho^n) u^n)/dt + A u^{n+1} = F             (C)

and quantified the difference as cleanly O(dt) -- rel D/dt constant to three
digits across dt = 5e-3 / 2.5e-3 / 1.25e-3, saturating in the density ratio.
That measurement stands.  Its FRAMING was incomplete: it treated (NC) as simply
an error of size O(dt), which invites the conclusion that (C) is the fix and the
job is to switch forms.

It is not, and switching alone makes things WORSE.  The sharper statement is
which discrete INVARIANT each form breaks, and the answer is a trilemma.

THE THREE INVARIANTS
--------------------
Write the momentum operator's convection as either the convective form already in
the library,

    C_ab      = INT rho N_a (u* . grad N_b)          (assembly.convection_matrix)

or its divergence form, obtained by integrating by parts,

    Cdiv_ab   = - INT rho (u* . grad N_a) N_b  + boundary   =  -(C^T)_ab + bdry

-- an identity, not an approximation, and the reason this module costs almost no
new assembly: the divergence-form operator is the TRANSPOSE of a matrix the
project already has and already gates.  (The same boundary term is what
``convection_matrix``'s docstring already names as the difference between its
"standard" and "skew" forms.)

Three properties matter, and each is exactly checkable at the operator level:

  (A) UNIFORM FLOW is preserved.  A constant velocity field with a density jump
      advecting through it must stay exactly constant, at any density ratio.
      This is the classical high-density-ratio failure when it breaks.

  (B) MOMENTUM is conserved.  The discrete total momentum 1^T M(rho) u changes
      only through the pressure, viscous and boundary terms.

  (C) UNIFORM DENSITY is preserved.  A constant density field stays constant
      under the discrete transport equation.

And here is the arithmetic, all of it exact:

  (A) needs the time term and the convection term to CANCEL on a constant.  With
      c a uniform velocity,

          [(M(rho^{n+1}) - M(rho^n)) c]_a = c INT N_a (rho^{n+1} - rho^n)
          [Cdiv(rho*, u*) c]_a           = c INT N_a div(rho* u*)

      so their sum is c INT N_a [ (rho^{n+1}-rho^n)/dt + div(rho* u*) ], which is
      c times the residual of a DISCRETE MASS-CONSERVATION EQUATION tested
      against the velocity basis.  (A) therefore holds if and only if the density
      used in the momentum mass matrices satisfies that equation -- with the same
      operator, the same quadrature rule, the same advecting velocity.  Taking
      rho^{n+1} from an independently advected level set does NOT satisfy it, and
      the residual scales with the density jump.  That is the naive-conservative
      failure, and it is why "just switch to (C)" is wrong.

      Form (NC) passes (A) TRIVIALLY: its time term vanishes on a constant
      because rho^n appears on both sides, and its convection annihilates
      constants because  sum_b grad N_b = grad(1) = 0.  So the CURRENT scheme is
      not the one that breaks (A).  Worth stating plainly, since "inconsistent"
      suggests otherwise.

  (B) needs the operator's COLUMN sums to vanish.  For the divergence form,

          sum_a Cdiv_ab = - sum_a C_ba = - INT rho N_b (u* . grad(sum_a N_a)) = 0

      exactly, by partition of unity.  For the convective form,

          sum_a C_ab = INT rho (u* . grad N_b)

      which is NOT zero -- so (NC) leaks momentum through its convection term,
      independently of anything about the mass matrix.  This, not the O(dt) term,
      is (NC)'s real defect.

  (C) needs the transport operator to annihilate constants, i.e. row-summing
      against a constant density.  The convective scalar operator does, exactly
      (partition of unity again).  The divergence one gives

          [A_s 1]_a = - INT (u* . grad N_a) = INT N_a div(u*) - bdry

      which vanishes only if the discrete velocity is divergence-free tested
      against the VELOCITY basis.  Taylor-Hood gives div-freeness tested against
      the PRESSURE basis only, so this is small but nonzero, and it is the price
      the consistent scheme pays.

Collecting:

    scheme                          (A) free stream   (B) momentum  (C) uniform rho
    convective, M(rho^n)  = (NC)    exact             VIOLATED      exact
    conservative, rho from level set VIOLATED          exact         exact
    consistent, rho from the mass eq exact            exact         VIOLATED

No form gets all three in this discretisation.  That is a genuine property of
mixed finite elements on this problem, not a defect of the implementation, and
the gate measures all three for all three rather than picking a winner.

WHY "CONSISTENT" IS THE RIGHT DEFAULT -- AND NOT FOR THE REASON EXPECTED
------------------------------------------------------------------------
The obvious argument, and the one the finite-volume literature makes, is that the
inconsistent scheme's error is AMPLIFIED BY THE DENSITY JUMP.  **That argument was
tested here and does not hold on this discretisation.**  Measured, the naive
conservative scheme's free-stream error moves by a factor 1.04 as the density
ratio goes from 1 to 1000 -- essentially not at all.  The reason is exact: the
residual is  c INT N_a rho_h div(u_h), and the velocity error is that residual
acted on by the inverse mass matrix, which carries the SAME factor of rho.  The
two cancel.  The finite-volume mechanism is different -- there the mass and
momentum fluxes are reconstructed on different control volumes, and no such
cancellation occurs -- so the framing does not transfer, and repeating it here
would have been borrowing a conclusion.

The argument that DOES hold is about convergence, and it is the one the gate
makes.  Measured at h = 0.125 / 0.1 / 0.0625 / 0.05:

    convective form, momentum defect (B)   6.7e-2  6.0e-2  4.3e-2  4.6e-2
    consistent form, density defect  (C)   9.0e-5  5.8e-5  2.3e-5  1.5e-5

(C) is a clean O(h^2.00), 6.2x smaller across the range.  (B) is NON-MONOTONE and
never falls below 4% of its own operator's scale -- it does not converge.  No
order is quoted for it, because fitting one to a non-monotone sequence produces a
number that describes nothing; an earlier version of this module quoted O(h^0.41)
from a three-mesh fit before the fourth mesh showed the defect rising again.

So one violation is an approximation that refinement removes and the other is a
property of the operator that refinement does not.  That is the reason to prefer
the consistent form, and it is measured rather than assumed.

THE ONE PIECE OF LUCK THAT MAKES THIS CHEAP
-------------------------------------------
Every identity above needs rho to be a FIELD IN THE VELOCITY SPACE, evaluated at
quadrature points by interpolating its nodal values.  The library's existing
``levelset.gauss_properties`` computes rho directly from phi at the quadrature
points instead, which looks like a different object.  It is not: the blend

    rho(phi) = rho2 + (rho1 - rho2) phi

is AFFINE, and the basis is a partition of unity, so

    sum_a N_a rho(phi_a) = rho2 sum_a N_a + (rho1-rho2) sum_a N_a phi_a
                         = rho2 + (rho1-rho2) phi_h  =  rho(phi_h)

identically.  The existing property path already IS the interpolant of the nodal
density field, so no new property machinery is needed and none of the verified
assembly is bypassed.  Gate 1 checks this equality rather than asserting it,
because if it held only approximately then every identity below would hold only
approximately and the tolerances would be doing the work.

BOUNDARY TERM: OMITTED, AND WHAT THAT MEANS
-------------------------------------------
``Cdiv = -C^T + boundary`` and the boundary term is DROPPED here, following the
same convention by which this project's natural outflow condition is "drop the
boundary integral".  The consequence is exact and worth stating rather than
hiding: with it dropped, ``sum_a Cdiv_ab = 0`` exactly, so the discrete system is
CLOSED -- no mass and no momentum crosses the boundary at all.  On a domain where
u.n = 0 (every wall no-slip, or a closed cavity) that is not an approximation,
because the true flux is zero too.  On a through-flow domain it IS one: the
scheme would conserve mass globally by refusing to let any leave.  A through-flow
droplet generator therefore needs the face integral  INT_Gamma N_a (rho u.n) N_b,
which needs boundary-edge topology that ``fem.mesh`` does not currently build.
Recorded as the limitation it is; the gate runs closed domains only.

References
----------
[Rudman97]        the original demonstration that an inconsistent mass-momentum
                  pair fails at high density ratio
[GhodsHerrmann13] consistent mass and momentum fluxes on a staggered grid
[OwkesDesjardins17] discretely conservative and consistent transport
[Nangia19]         the same consistency argument, and why the mass update must
                  come from the momentum operator rather than the reverse
[Gresho90]        the consistent-mass / lumping trade-off
[TaylorHood73]    why div-freeness here is tested against the pressure space only

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..fem import assembly as asm
from . import levelset as ls


#  The three schemes, named once so a typo is an error rather than a silent
#  fallback to the default.
TRANSPORT_FORMS = ("convective", "conservative", "consistent")

#  Which form each scheme transports the DENSITY with.  Distinct from the form its
#  momentum convection uses, and the distinction matters: "conservative" advects
#  the interface convectively (that is what a level set does) while assembling
#  momentum in divergence form, and it is exactly that pairing which breaks the
#  consistency identity. Keyed here so the gate cannot silently attribute a
#  density property to the wrong operator -- which it did on the first run.
DENSITY_FORM = {"convective": "convective",
                "conservative": "convective",
                "consistent": "divergence"}


# =============================================================================
#  SECTION 1 -- THE DENSITY AS A FIELD IN THE VELOCITY SPACE
# =============================================================================

def nodal_density(phi, material):
    """Density at the velocity nodes.  See the module docstring, gate 1.

    Trivial by itself; it exists as a named function because the whole
    construction rests on rho being a field in the velocity space, and having
    one place that produces it is what lets the gate check that this and
    ``levelset.gauss_properties`` agree.
    """
    return material.density(np.asarray(phi, dtype=float))


def density_at_points(mesh, maps, rho_nodal, purpose):
    """Interpolate a NODAL density to the quadrature points of a given rule.

    ``purpose`` must match the consumer -- "mass" for ``mass_matrix``, "full" for
    ``convection_matrix``.  The two rules have different point counts (6 and 7 on
    a P2 triangle) and crossing them is the failure ``_as_gp_array`` was given a
    shape check to catch.  It is ALSO the crossing that breaks the consistency
    identity, which is why gate 2 uses it as a falsification: the identity is not
    a general fact about the operators, it is a fact about operators built on
    MATCHING rules, term by term.  Note "matching term by term" is not "the same
    rule everywhere": the two time terms share the mass rule, the two convection
    terms share the full rule, and the identity holds with the two pairs
    DIFFERENT from each other.
    """
    _, _, N, _ = maps.basis(maps.vel_etype, purpose)
    return np.asarray(rho_nodal, dtype=float)[mesh.connect] @ N.T


# =============================================================================
#  SECTION 2 -- THE SCALAR OPERATORS THAT TRANSPORT THE DENSITY
# =============================================================================

def _scatter_scalar(maps, blk):
    """Assemble a scalar (Ne, nvn, nvn) block over the VELOCITY node numbering.

    ``AssemblyMaps.scatter`` handles the vector blocks of the mixed system; a
    scalar field on the velocity space needs the plain node-to-node pattern,
    which is what ``vof`` builds inline.  Factored here so the density transport
    and the identity check cannot drift apart in how they assemble.
    """
    conn = maps.mesh.connect
    nvn = conn.shape[1]
    n = maps.mesh.n_nodes
    rows = np.repeat(conn[:, :, None], nvn, axis=2).ravel()
    cols = np.repeat(conn[:, None, :], nvn, axis=1).ravel()
    return sp.coo_matrix((np.asarray(blk).ravel(), (rows, cols)),
                         shape=(n, n)).tocsr()


def scalar_mass(maps):
    """``M_s,ab = INT N_a N_b`` on the velocity space, on the MASS rule.

    The rule is the mass rule because its counterpart in the momentum equation is
    ``assembly.mass_matrix``, which uses that rule.  Using the full rule here
    would give a matrix that is also a perfectly good mass matrix and would break
    the identity in gate 2 -- see ``density_at_points``.
    """
    return _scatter_scalar(maps, asm.mass_matrix(maps, 1.0))


def scalar_advection(maps, u_nodal, rho=1.0, form="divergence"):
    """Scalar advection on the velocity space, in either form.

        "convective"  A_ab = INT rho N_a (u* . grad N_b)
        "divergence"  A_ab = - INT rho (u* . grad N_a) N_b   = -(A_conv^T)_ab

    The divergence form is assembled as the TRANSPOSE of the convective one, which
    is an identity after dropping the boundary term (module docstring), so this
    reuses ``assembly.convection_matrix`` rather than duplicating a quadrature
    loop.  Transposing per ELEMENT block is legitimate because the scatter uses
    the same index map for rows and columns, so the sum of scattered transposes is
    the transpose of the sum.

    ``rho`` here weights the FLUX, not the transported quantity: pass 1.0 to
    transport the density itself, and a density array to build the momentum
    operator.
    """
    C = asm.convection_matrix(maps, u_nodal, rho=rho, form="standard")
    if form == "convective":
        return _scatter_scalar(maps, C)
    if form == "divergence":
        return _scatter_scalar(maps, -np.transpose(C, (0, 2, 1)))
    raise ValueError(f"unknown form '{form}' "
                     f"(expected 'convective' or 'divergence')")


def density_step(mesh, maps, rho_n, u_star, dt, form="divergence", theta=1.0):
    """Advance the nodal density by the DISCRETE MASS EQUATION.

        M_s (rho^{n+1} - rho^n)/dt + A_s(u*) [theta rho^{n+1} + (1-theta) rho^n] = 0

    This is the equation whose residual appears in property (A), so solving it is
    what makes the consistent scheme consistent.  The density that comes out is
    NOT the density of the independently advected level set, and it is not meant
    to be: the point is that the momentum equation's mass matrices are built from
    a field that satisfies the same discrete conservation law the momentum
    operator implies.

    ``theta = 1`` (implicit) by default.  Explicit would make the density lag the
    velocity by a step and reintroduce an O(dt) mismatch of exactly the kind this
    item exists to remove.
    """
    M = scalar_mass(maps)
    A = scalar_advection(maps, u_star, rho=1.0, form=form)
    lhs = M + dt * theta * A
    rhs = M.dot(rho_n) - dt * (1.0 - theta) * A.dot(rho_n)
    return spla.spsolve(lhs.tocsc(), rhs)


# =============================================================================
#  SECTION 3 -- THE MOMENTUM OPERATORS, BUILT ON THE SAME QUADRATURE
# =============================================================================

def _expand_to_velocity(maps, blk):
    """Turn a scalar (Ne, nvn, nvn) block into the interleaved velocity block.

    The same scalar operator acts on each component, so it is stored once and
    expanded at scatter time -- the convention ``mass_matrix`` documents and
    ``twophase_time._mass_operator`` already uses.  The interleaving is
    ``[u0, v0, u1, v1, ...]``, so component i occupies stride-2 slice ``i::2``.
    """
    nvn = maps.vel_etype.n_nodes
    out = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
    out[:, 0::2, 0::2] = blk
    out[:, 1::2, 1::2] = blk
    return out


def momentum_mass(mesh, maps, rho_nodal):
    """``M(rho)`` on the velocity dofs, from a NODAL density.

    Deliberately NOT ``twophase_time._mass_operator``, which takes ``phi`` and
    calls ``gauss_properties``.  The two are equal (gate 1) but this one takes the
    density field explicitly, because the whole point here is to use a density
    that is NOT the one derived from the current phi.
    """
    rho_gp = density_at_points(mesh, maps, rho_nodal, "mass")
    return maps.scatter({"vv": _expand_to_velocity(
        maps, asm.mass_matrix(maps, rho_gp))})


def momentum_convection(mesh, maps, u_nodal, rho_nodal, form="divergence"):
    """The convection block on the velocity dofs, in either form.

    ``u_nodal`` is the full mixed-system vector; only its velocity part advects.
    """
    rho_gp = density_at_points(mesh, maps, rho_nodal, "full")
    C = asm.convection_matrix(maps, u_nodal, rho=rho_gp, form="standard")
    if form == "convective":
        blk = C
    elif form == "divergence":
        blk = -np.transpose(C, (0, 2, 1))
    else:
        raise ValueError(f"unknown form '{form}' "
                         f"(expected 'convective' or 'divergence')")
    return maps.scatter({"vv": _expand_to_velocity(maps, blk)})


def uniform_field(maps, cx, cy):
    """The mixed-system vector holding a UNIFORM velocity ``(cx, cy)``.

    Pressure entries are left at zero: the identities being checked concern the
    velocity rows, and a nonzero pressure would add the gradient block's
    contribution, which is not part of the mass-momentum pair.
    """
    u = np.zeros(maps.n_dofs)
    u[0:maps.n_vel_dofs:2] = cx
    u[1:maps.n_vel_dofs:2] = cy
    return u


def consistency_residual(mesh, maps, rho_n, rho_next, rho_flux, u_star, dt,
                         cx=1.0, cy=0.0, form="divergence",
                         mass_purpose="mass", rho_flux_mom=None):
    """The two sides of the mass-momentum consistency identity.

    Returns ``dict(momentum, mass, gap, rel)`` where

        momentum  the velocity-row residual of
                  [(M(rho_next) - M(rho_n))/dt + Cdiv(rho_flux, u*)] c
        mass      the residual of the discrete mass equation,
                  M_s (rho_next - rho_n)/dt + A_s(u*) rho_flux
        gap       momentum - c (x) mass, which the module docstring argues is
                  identically zero

    NOTHING IS SOLVED HERE.  The identity is algebra about the operators, so it is
    checked as algebra -- the same reason ``cutfem`` checks that its enriched space
    holds a constant jump before it checks what the space does to a solve.  A
    scheme-level measurement that came out right while this was wrong would be
    right by accident.

    Two arguments exist only to be set WRONG by the gate's falsifications.
    ``mass_purpose="full"`` builds the momentum mass matrices on the convection
    rule; ``rho_flux_mom`` lets the momentum convection use a different density
    from the one the mass equation transports, which is precisely the mismatch
    that taking rho from an independently advected interface introduces.
    """
    c = uniform_field(maps, cx, cy)
    nv = maps.n_vel_dofs

    rho_n = np.asarray(rho_n, dtype=float)
    rho_next = np.asarray(rho_next, dtype=float)
    rho_flux = np.asarray(rho_flux, dtype=float)

    #  --- momentum side -----------------------------------------------------
    gp_n = density_at_points(mesh, maps, rho_n, mass_purpose)
    gp_x = density_at_points(mesh, maps, rho_next, mass_purpose)
    Mn = maps.scatter({"vv": _expand_to_velocity(
        maps, asm.mass_matrix(maps, gp_n))})
    Mx = maps.scatter({"vv": _expand_to_velocity(
        maps, asm.mass_matrix(maps, gp_x))})
    rho_mom = rho_flux if rho_flux_mom is None else np.asarray(rho_flux_mom,
                                                               dtype=float)
    Cm = momentum_convection(mesh, maps, u_star, rho_mom, form=form)
    mom = ((Mx - Mn).dot(c) / dt + Cm.dot(c))[:nv]

    #  --- mass side ---------------------------------------------------------
    Ms = scalar_mass(maps)
    As = scalar_advection(maps, u_star, rho=1.0,
                          form=("divergence" if form == "divergence"
                                else "convective"))
    mass = Ms.dot(rho_next - rho_n) / dt + As.dot(rho_flux)

    #  Scatter the scalar mass residual onto velocity dofs the same way the
    #  uniform field is laid out, so the comparison is componentwise.
    pred = np.zeros(nv)
    pred[0::2] = cx * mass
    pred[1::2] = cy * mass

    gap = mom - pred
    scale = max(float(np.abs(mom).max()), float(np.abs(pred).max()), 1e-300)
    return dict(momentum=mom, mass=mass, gap=gap,
                rel=float(np.abs(gap).max() / scale))


# =============================================================================
#  SECTION 4 -- ONE MOMENTUM STEP, IN EACH OF THE THREE FORMS
# =============================================================================

def transport_step(mesh, maps, u_n, rho_n, rho_next_ls, dt,
                   transport="consistent", fixed_dofs=None, u_star=None):
    """One backward-Euler momentum step under a chosen mass-momentum pairing.

    Returns ``(u_next, rho_used, info)``, with ``u_next`` a full mixed-system
    vector whose pressure entries are zero.

    transport : {"convective", "conservative", "consistent"}
        "convective"   M(rho^n) on both time levels, convective convection.
                       What the driver does today.
        "conservative" M(rho_next_ls) and M(rho^n), divergence convection, with
                       ``rho_next_ls`` taken as given -- i.e. from the
                       independently advected interface.  The naive fix.
        "consistent"   as above but ``rho^{n+1}`` is REPLACED by the solution of
                       the discrete mass equation with the same operator.
                       ``rho_next_ls`` is then unused, which is the whole point
                       and is reported in ``info`` so a caller cannot believe it
                       was honoured.

    THE SYSTEM SOLVED HERE IS THE VELOCITY SUBSYSTEM ONLY, with no viscosity, no
    pressure coupling and no body force.  That is not a simplification made for
    convenience, it is the isolation the measurement needs: the three properties
    at issue are statements about the mass-momentum PAIR, and pressure enters
    momentum through a separate gradient term that changes total momentum
    legitimately.  Leaving the pressure block in would also make the matrix
    singular here, since with no viscous or stabilisation term its
    pressure-pressure and pressure-velocity blocks are empty.

    ``fixed_dofs`` are velocity dofs held at their incoming value -- used to
    prescribe the exact uniform field on the boundary, so that any deviation the
    gate measures is interior and cannot be an artefact of the omitted boundary
    flux term (module docstring).

    ``u_star`` is the ADVECTING velocity, defaulting to ``u_n``.  It is separable
    because that is what a Picard-linearised step does anyway, and because the
    free-stream test needs the advected field to be uniform while the advecting
    field is not -- see ``verify_mass_momentum`` gate 3, where a uniform advecting
    field turns out not to discriminate between the schemes at all.
    """
    if transport not in TRANSPORT_FORMS:
        raise ValueError(f"unknown transport '{transport}', expected one of "
                         f"{TRANSPORT_FORMS}")
    nv = maps.n_vel_dofs
    rho_n = np.asarray(rho_n, dtype=float)
    u_adv = u_n if u_star is None else np.asarray(u_star, dtype=float)

    if transport == "convective":
        rho_next, cform = rho_n, "convective"
    elif transport == "conservative":
        rho_next, cform = np.asarray(rho_next_ls, dtype=float), "divergence"
    else:
        rho_next = density_step(mesh, maps, rho_n, u_adv, dt, form="divergence")
        cform = "divergence"

    Mn = momentum_mass(mesh, maps, rho_n)[:nv, :nv]
    Mx = momentum_mass(mesh, maps, rho_next)[:nv, :nv]
    Cm = momentum_convection(mesh, maps, u_adv, rho_next, form=cform)[:nv, :nv]

    S = (Mx + dt * Cm).tolil()
    b = Mn.dot(u_n[:nv])
    if fixed_dofs is not None and len(fixed_dofs):
        fd = np.asarray(fixed_dofs, dtype=np.int64)
        for d in fd:
            S.rows[d] = [int(d)]
            S.data[d] = [1.0]
        b[fd] = u_n[fd]
    u_v = spla.spsolve(S.tocsc(), b)

    u_next = np.zeros(maps.n_dofs)
    u_next[:nv] = u_v
    dev = u_v - u_n[:nv]
    return u_next, rho_next, dict(
        transport=transport, convection_form=cform,
        ls_density_used=(transport == "conservative"),
        max_velocity_change=float(np.abs(dev).max()))


def momentum_column_defect(mesh, maps, u_nodal, rho_nodal, form):
    """Max column sum of the convection block -- the momentum-conservation test.

    ``sum_a C_ab`` is the momentum the operator creates from nothing in column
    ``b``.  Zero exactly for the divergence form, nonzero for the convective one;
    normalised by the operator's largest entry so the number is a defect relative
    to the operator's own scale rather than a dimensional quantity.
    """
    nv = maps.n_vel_dofs
    C = momentum_convection(mesh, maps, u_nodal, rho_nodal, form=form)[:nv, :nv]
    colsum = np.asarray(C.sum(axis=0)).ravel()
    scale = max(float(np.abs(C).max()), 1e-300)
    return float(np.abs(colsum).max() / scale)


# =============================================================================
#  SECTION 5 -- THE GATE
# =============================================================================

def _case(h, ratio=1000.0, R=0.2):
    """Closed-form test case: a density blob in a unit square, P2/P1.

    UNIT_SQUARE rather than BUBBLE_CHANNEL because the uniform-flow test needs a
    uniform velocity to be an ADMISSIBLE field, which it is not against no-slip
    walls.  Here the exact boundary values are prescribed to the uniform field
    itself, so the exact solution is u = c everywhere and every deviation the
    gate reports is interior.
    """
    from ..fem import assembly as asmmod
    from ..fem import elements as el
    from ..fem import mesh as meshmod
    from ..config import Geometry, MeshType
    mesh = meshmod.generate(Geometry.UNIT_SQUARE, MeshType.STRUCTURED_TRI,
                            "P2", h_target=h, grade=False)
    maps = asmmod.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
    eps = 0.5 * mesh.h_target
    material = ls.TwoPhase(rho1=ratio, rho2=1.0, mu1=1.0, mu2=1.0,
                           sigma=0.0, eps=eps, gravity=(0.0, 0.0))
    phi = ls.initial_circle(mesh, 0.5, 0.5, R, eps)
    rho_n = nodal_density(phi, material)

    xy = mesh.coords
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    tol = 1e-9 + 0.0 * h
    on = ((np.abs(xy[:, 0] - lo[0]) < tol) | (np.abs(xy[:, 0] - hi[0]) < tol)
          | (np.abs(xy[:, 1] - lo[1]) < tol) | (np.abs(xy[:, 1] - hi[1]) < tol))
    bnodes = np.flatnonzero(on)
    fixed = np.concatenate([2 * bnodes, 2 * bnodes + 1])
    return mesh, maps, material, phi, rho_n, fixed, ~on


def _ls_density(mesh, maps, rho_n, u_star, dt):
    """The density an INDEPENDENTLY advected interface would give.

    Obtained by solving the CONVECTIVE transport equation for the density, which
    is the equation ``levelset.advect`` solves for phi -- and since rho is affine
    in phi with a partition-of-unity basis, transporting either gives the same
    field.  Used rather than calling ``levelset.advect`` itself so that the only
    difference from the consistent scheme is the FORM of the operator, not also
    reinitialisation and SUPG stabilisation.  Those would move this density
    further from the consistent one, not closer, so the comparison here is the
    charitable one.
    """
    return density_step(mesh, maps, rho_n, u_star, dt, form="convective")


def _free_stream_error(h, ratio, transport, cx=1.0, cy=-0.4, dt=1e-3,
                       advect="taylor_green", case=None):
    """Max interior |u - c| after one step from a uniform field.  Property (A).

    ``advect`` selects the advecting field.  "uniform" is the textbook
    free-stream test and, on this discretisation, does not discriminate -- see the
    finding reported in gate 3.  "taylor_green" is divergence-free pointwise but
    not in the discrete velocity space, which is where the defect actually lives.
    """
    mesh, maps, material, phi, rho_n, fixed, interior = (
        _case(h, ratio) if case is None else case)
    u0 = uniform_field(maps, cx, cy)
    u_star = u0 if advect == "uniform" else _taylor_green(mesh, maps)
    rho_ls = _ls_density(mesh, maps, rho_n, u_star, dt)
    u1, _, info = transport_step(mesh, maps, u0, rho_n, rho_ls, dt,
                                 transport=transport, fixed_dofs=fixed,
                                 u_star=u_star)
    nv = maps.n_vel_dofs
    dev = (u1[:nv] - u0[:nv]).reshape(-1, 2)[interior]
    scale = max(abs(cx), abs(cy))
    return float(np.abs(dev).max() / scale), info


def verify_mass_momentum(verbose=True):
    """GATE -- the mass-momentum pair, its identity, and the trilemma it sits in.

      1  the density IS a field in the velocity space: ``gauss_properties`` equals
         the interpolant of the nodal density exactly, on both quadrature rules.
         Checked first because every identity below assumes it;
      2  the CONSISTENCY IDENTITY holds as algebra, with no solve -- the momentum
         residual on a uniform field equals the discrete mass residual times that
         field, to machine precision -- with two falsifications;
      3  the three schemes against the three invariants, each measured, showing
         that no form satisfies all three;
      4  the density-ratio sweep: the naive conservative scheme's uniform-flow
         error grows with the density jump, the consistent scheme's does not
         exist. This is the reason the item was on the list;
      5  the price: the consistent scheme's uniform-density defect, which is the
         one violation NOT proportional to the density jump, measured against h.
    """
    lines, ok = [], True

    def say(m):
        lines.append(m)
        if verbose:
            print(m)

    say("=" * 74)
    say(" CONSISTENT MASS-MOMENTUM TRANSPORT GATE")
    say("=" * 74)

    # ---- 1. the density is a nodal field ----------------------------------
    say(f"\n  [1] rho IS A FIELD IN THE VELOCITY SPACE (the construction's hinge)")
    mesh, maps, material, phi, rho_n, fixed, interior = _case(0.1)
    ok1 = True
    for purpose in ("mass", "full"):
        direct, _ = ls.gauss_properties(mesh, maps, phi, material, purpose)
        interp = density_at_points(mesh, maps, rho_n, purpose)
        rel = float(np.abs(direct - interp).max() / np.abs(direct).max())
        say(f"      {purpose:>5} rule: |gauss_properties - interp(nodal rho)| "
            f"= {rel:.3e}   ({direct.shape[1]} pts/elem)")
        ok1 &= rel < 1e-14
    ok &= ok1
    say(f"      [{'OK' if ok1 else 'FAIL'}] equal because rho(phi) is AFFINE and "
        f"sum_a N_a = 1, so")
    say(f"      interpolating phi then blending equals blending then "
        f"interpolating. If this")
    say(f"      were only approximate, every identity below would be, and the "
        f"tolerances")
    say(f"      would be doing the work instead of the algebra.")

    # ---- 2. the consistency identity --------------------------------------
    say(f"\n  [2] THE CONSISTENCY IDENTITY, as algebra -- nothing is solved")
    rng = np.random.default_rng(20260819)
    n = mesh.n_nodes
    #  Deliberately ARBITRARY fields: the identity is an operator statement and
    #  must not need the density to solve anything or the velocity to be
    #  divergence-free. A physically-derived pair could hide a dependence.
    rho_a = 1.0 + 999.0 * rng.random(n)
    rho_b = 1.0 + 999.0 * rng.random(n)
    rho_f = 1.0 + 999.0 * rng.random(n)
    u_star = np.zeros(maps.n_dofs)
    u_star[:maps.n_vel_dofs] = rng.normal(size=maps.n_vel_dofs)
    res = consistency_residual(mesh, maps, rho_a, rho_b, rho_f, u_star,
                               dt=1e-3, cx=1.0, cy=-0.4)
    say(f"      divergence form, matching rules : rel gap = {res['rel']:.3e}")
    try:
        consistency_residual(mesh, maps, rho_a, rho_b, rho_f, u_star, dt=1e-3,
                             cx=1.0, cy=-0.4, mass_purpose="full")
        rule_refused = None
    except ValueError as exc:
        rule_refused = type(exc).__name__
    #  A 1% perturbation of the density the MOMENTUM convection sees, leaving the
    #  mass equation's density alone. This is the mismatch an independently
    #  advected interface introduces, in its smallest form.
    bad_rho = consistency_residual(mesh, maps, rho_a, rho_b, rho_f, u_star,
                                   dt=1e-3, cx=1.0, cy=-0.4,
                                   rho_flux_mom=1.01 * rho_f)
    bad_form = consistency_residual(mesh, maps, rho_a, rho_b, rho_f, u_star,
                                    dt=1e-3, cx=1.0, cy=-0.4,
                                    form="convective")
    say(f"      FALSIFY, mass matrix on the convection rule : "
        f"{'REFUSED (' + rule_refused + ')' if rule_refused else 'accepted'}")
    say(f"      FALSIFY, momentum rho perturbed by 1%       : "
        f"rel gap = {bad_rho['rel']:.3e}")
    say(f"      FALSIFY, convective convection instead      : "
        f"rel gap = {bad_form['rel']:.3e}")
    ok2 = (res["rel"] < 1e-12 and rule_refused is not None
           and bad_rho["rel"] > 1e-6 and bad_form["rel"] > 1e-6)
    ok &= ok2
    say(f"      [{'OK' if ok2 else 'FAIL'}] exact, and all three falsifications "
        f"land. The first does not")
    say(f"      even produce a wrong number: ``_as_gp_array``'s shape check "
        f"REFUSES the rule")
    say(f"      crossing at the boundary, which is the failure that check was "
        f"written for and")
    say(f"      the first time anything has exercised it. Note the matching "
        f"pairs use")
    say(f"      DIFFERENT rules from each other -- mass rule for the time terms, "
        f"full rule")
    say(f"      for convection -- so 'consistent' means matching TERM BY TERM, "
        f"not globally.")
    say(f"      The third is subtler: the convective form fails the identity, "
        f"yet still")
    say(f"      preserves a uniform flow -- because there BOTH sides of its "
        f"momentum residual")
    say(f"      vanish separately, not because they cancel. Same outcome, "
        f"different reason,")
    say(f"      and the difference is what shows up in invariant (B) below.")

    # ---- 3. three schemes, three invariants -------------------------------
    say(f"\n  [3] THE TRILEMMA -- every scheme violates exactly one invariant")
    say(f"      {'scheme':<14} {'(A) free stream':>17} {'(B) momentum':>14} "
        f"{'(C) uniform rho':>16}")
    u_tg = _taylor_green(mesh, maps)
    case1000 = _case(0.1, 1000.0)
    inv, unif = {}, {}
    for form in TRANSPORT_FORMS:
        errA, info = _free_stream_error(0.1, 1000.0, form, case=case1000)
        unif[form], _ = _free_stream_error(0.1, 1000.0, form,
                                          advect="uniform", case=case1000)
        cform = info["convection_form"]
        errB = momentum_column_defect(mesh, maps, u_tg, rho_n, cform)
        errC = _uniform_density_defect(mesh, maps, u_tg, DENSITY_FORM[form])
        inv[form] = (errA, errB, errC)
        say(f"      {form:<14} {errA:17.3e} {errB:14.3e} {errC:16.3e}")
    #  ASSERTED: the pattern of the table, not the magnitudes. Each scheme must be
    #  at machine precision on the two it satisfies and clearly away from it on
    #  the one it does not -- that IS the trilemma, and asserting the pattern is
    #  what makes this a gate rather than a printout.
    EXACT, BROKEN = 1e-11, 1e-8
    ok3 = (inv["convective"][0] < EXACT and inv["convective"][1] > BROKEN
           and inv["convective"][2] < EXACT
           and inv["conservative"][0] > BROKEN and inv["conservative"][1] < EXACT
           and inv["conservative"][2] < EXACT
           and inv["consistent"][0] < EXACT and inv["consistent"][1] < EXACT
           and inv["consistent"][2] > BROKEN)
    ok &= ok3
    say(f"      [{'OK' if ok3 else 'FAIL'}] each row is at machine precision on "
        f"two invariants and away")
    say(f"      from it on exactly one. No form gets all three, which is a "
        f"property of mixed")
    say(f"      finite elements on this problem: (C) needs the velocity to be "
        f"div-free tested")
    say(f"      against the VELOCITY basis, and Taylor-Hood delivers that "
        f"against the")
    say(f"      PRESSURE basis only.")
    say(f"      NOTE the current driver is the 'convective' row: it does NOT "
        f"break free-stream")
    say(f"      preservation. The audit's O(dt) framing implied a scheme worse "
        f"than it is --")
    say(f"      its real defect is (B), which is not an O(dt) error but a "
        f"standing one.")
    say(f"")
    say(f"      A PREDICTION OF MINE THAT FAILED, AND WHAT IT TAUGHT. Column (A) "
        f"above uses a")
    say(f"      NON-UNIFORM advecting field. With the textbook choice -- a "
        f"uniform advecting")
    say(f"      field, which is how the free-stream test is normally posed -- all "
        f"three")
    say(f"      schemes are exact:")
    say(f"        convective {unif['convective']:.2e}   conservative "
        f"{unif['conservative']:.2e}   consistent {unif['consistent']:.2e}")
    say(f"      The reason is exact algebra: the two convection forms differ by")
    say(f"      C + C^T, and [(C + C^T) rho]_a = INT u* . grad(N_a rho_h), which "
        f"at an")
    say(f"      INTERIOR node is -INT N_a rho_h div(u*) -- identically zero for a "
        f"uniform u*.")
    say(f"      So the textbook test is DEGENERATE on this discretisation and "
        f"would have")
    say(f"      certified the naive scheme as correct. The discriminating "
        f"quantity is")
    say(f"      rho x (discrete divergence error), which needs a non-uniform "
        f"advecting field")
    say(f"      to be nonzero at all -- and gate 4 shows the rho factor in it "
        f"CANCELS, which")
    say(f"      was the second thing this module expected and did not find.")

    # ---- 4. the density ratio does NOT amplify it -------------------------
    say(f"\n  [4] A SECOND PREDICTION THAT FAILED: THE DENSITY RATIO")
    say(f"      {'ratio':>7} {'conservative':>14} {'consistent':>13} "
        f"{'convective':>13}")
    sweep = []
    for ratio in (1.0, 10.0, 100.0, 1000.0):
        cs = _case(0.1, ratio)
        e_cons, _ = _free_stream_error(0.1, ratio, "conservative", case=cs)
        e_good, _ = _free_stream_error(0.1, ratio, "consistent", case=cs)
        e_conv, _ = _free_stream_error(0.1, ratio, "convective", case=cs)
        sweep.append((ratio, e_cons, e_good, e_conv))
        say(f"      {ratio:7.0f} {e_cons:14.3e} {e_good:13.3e} {e_conv:13.3e}")
    grew = sweep[-1][1] / max(sweep[0][1], 1e-300)
    #  ASSERTED: that the error is ratio-INDEPENDENT, which is the opposite of
    #  what this gate was written to show. Asserting the measured behaviour rather
    #  than the expected one is the point; a bar set at "grows 100x" would have
    #  failed here and the honest response is to record why it should.
    ok4 = (grew < 1.5 and max(s[2] for s in sweep) < EXACT
           and max(s[3] for s in sweep) < EXACT)
    ok &= ok4
    say(f"      [{'OK' if ok4 else 'FAIL'}] the naive conservative scheme's "
        f"free-stream error moves by")
    say(f"      only {grew:.3g}x across a 1000x density ratio. THIS GATE WAS "
        f"WRITTEN EXPECTING")
    say(f"      GROWTH, on the strength of the finite-volume literature's "
        f"high-density-ratio")
    say(f"      argument. The argument does not transfer, and the reason is "
        f"exact: the")
    say(f"      residual is c INT N_a rho_h div(u_h), and the velocity error is "
        f"that residual")
    say(f"      acted on by the INVERSE MASS MATRIX, which carries the same "
        f"factor of rho.")
    say(f"      They cancel. In the finite-volume setting mass and momentum are "
        f"reconstructed")
    say(f"      on different control volumes and no such cancellation exists -- "
        f"so the")
    say(f"      mechanism is genuinely different here, and citing the ratio as "
        f"the motivation")
    say(f"      would have been borrowing a conclusion.")

    # ---- 5. the argument that does hold: convergence ----------------------
    say(f"\n  [5] THE ARGUMENT THAT DOES HOLD -- the two defects against h")
    say(f"      {'h':>7} {'(B) convective':>15} {'order':>7} "
        f"{'(C) consistent':>15} {'order':>7}")
    #  Four meshes, not three: the first reading of (B) drifted 0.51 -> 0.71 and a
    #  two-point order on a drifting sequence is not an order. Extended until the
    #  trend was legible rather than reported from the pair that happened to be
    #  in hand.
    hs = [0.125, 0.1, 0.0625, 0.05]
    bs, cs_ = [], []
    for hh in hs:
        m2, mp2, mat2, p2, r2, f2, i2 = _case(hh)
        utg = _taylor_green(m2, mp2)
        b = momentum_column_defect(m2, mp2, utg, r2, "convective")
        #  Measured at BOTH ends of the density ratio: rho enters the transport
        #  equation linearly, so a relative defect must be identical, and if it
        #  were not the operator would be wrong somewhere.
        c1 = _uniform_density_defect(m2, mp2, utg, "divergence", rho0=1.0)
        c1000 = _uniform_density_defect(m2, mp2, utg, "divergence", rho0=1000.0)
        bs.append(b)
        cs_.append(c1)
        ob = (np.log(bs[-2] / bs[-1]) / np.log(hs[len(bs) - 2] / hh)
              if len(bs) > 1 else np.nan)
        oc = (np.log(cs_[-2] / cs_[-1]) / np.log(hs[len(cs_) - 2] / hh)
              if len(cs_) > 1 else np.nan)
        say(f"      {hh:7.4f} {b:15.3e} {ob:7.2f} {c1:15.3e} {oc:7.2f}")
    same = abs(c1 - c1000) / max(c1, 1e-300)
    order_c = float(np.log(cs_[0] / cs_[-1]) / np.log(hs[0] / hs[-1]))
    shrink_b = bs[0] / bs[-1]
    shrink_c = cs_[0] / cs_[-1]
    monotone_b = all(bs[i + 1] < bs[i] for i in range(len(bs) - 1))
    #  ASSERTED as a FLOOR and a RATIO, not as an order. The (B) sequence is
    #  non-monotone, and fitting a single order to a non-monotone sequence
    #  produces a number that describes nothing -- the first version of this gate
    #  quoted O(h^0.41) from exactly such a fit. What the data supports is that
    #  the defect never gets small and barely shrinks.
    ok5 = (same < 1e-10 and order_c > 1.9 and min(bs) > 1e-2
           and shrink_b < 2.0 and not monotone_b)
    ok &= ok5
    say(f"      [{'OK' if ok5 else 'FAIL'}] NO ORDER IS QUOTED FOR (B), "
        f"deliberately: the sequence is")
    say(f"      NON-MONOTONE ({' > '.join(f'{v:.2e}' for v in bs)}),")
    say(f"      so a fitted order describes nothing. An earlier version of this "
        f"gate quoted")
    say(f"      O(h^0.41) from exactly such a fit, on three meshes, before the "
        f"fourth showed")
    say(f"      the defect going back UP. What the data supports is a floor: it "
        f"never falls")
    say(f"      below {min(bs):.1%} of the operator's own scale and shrinks only "
        f"{shrink_b:.2f}x across a")
    say(f"      2.5x refinement. The convective form's momentum defect does not "
        f"converge.")
    say(f"      The consistent form's density defect is a clean "
        f"O(h^{order_c:.2f}), {shrink_c:.1f}x smaller")
    say(f"      over the same range, and identical at density ratio 1 and 1000 "
        f"(differ by")
    say(f"      {same:.1e}, as it must be, since rho enters that equation "
        f"linearly).")
    say(f"      THAT is the case for making 'consistent' the default: its "
        f"violation is an")
    say(f"      approximation that refinement removes, the convective form's is "
        f"a property of")
    say(f"      the operator that refinement does not. Not the density-ratio "
        f"argument this")
    say(f"      module was started on.")

    # ---- 6. the wired driver path (#15b) ----------------------------------
    say(f"\n  [6] WIRED INTO THE TWO-PHASE DRIVER (#15b)")
    w = _wiring_checks()
    say(f"      momentum_mass vs the driver's old _mass_operator: "
        f"{w['mass_agree']:.3e}")
    say(f"      transport='convective': rho^n+1 is rho^n to "
        f"{w['conv_rho_same']:.3e} (same object: "
        f"{w['conv_same_object']})")
    say(f"      one BE step, convective vs consistent, max |du| = "
        f"{w['step_diff']:.3e}")
    say(f"      assembled convection column defect: convective "
        f"{w['col_conv']:.3e}, "
        f"consistent {w['col_cons']:.3e}")
    say(f"      TR-BDF2 asked for 'consistent': "
        f"{w['trbdf2_refused']}")
    ok6 = (w["mass_agree"] < 1e-14 and w["conv_same_object"]
           and w["col_cons"] < 1e-13 and w["col_conv"] > 1e-8
           and w["trbdf2_refused"].startswith("refused")
           and w["step_diff"] > 0.0)
    ok &= ok6
    say(f"      [{'OK' if ok6 else 'FAIL'}] the DEFAULT PATH IS UNCHANGED: "
        f"'convective' returns the same")
    say(f"      density object for both time levels, so the two mass matrices are "
        f"literally")
    say(f"      identical and the step reduces to M(rho^n)(u^n+1 - u^n)/dt exactly "
        f"as before.")
    say(f"      That is checked by identity, not by comparing numbers, because a "
        f"default")
    say(f"      that changed when an option was added would be the worst kind of "
        f"regression.")
    say(f"      The consistent path's assembled convection has vanishing column "
        f"sums")
    say(f"      ({w['col_cons']:.0e} against the convective form's "
        f"{w['col_conv']:.1e}), which is momentum")
    say(f"      conservation surviving the wiring rather than only holding in the "
        f"standalone")
    say(f"      operator. TR-BDF2 REFUSES the consistent pairing: it makes the "
        f"mass matrix")
    say(f"      time-dependent, and the ESDIRK stage algebra assumes otherwise -- "
        f"both stages")
    say(f"      share one factorisation, and the embedded estimate is formed at a "
        f"single M, so")
    say(f"      a varying M would make the estimate read the DENSITY change as a "
        f"time error.")
    say(f"      That is a derivation, not a substitution, so it raises.")

    say("-" * 74)
    say(f" MASS-MOMENTUM GATE: {'PASSED' if ok else 'FAILED'}")
    say("=" * 74)
    return dict(passed=bool(ok), report="\n".join(lines))


def _wiring_checks():
    """Evidence that #15b's wiring changed the option and not the default."""
    from ..fem import assembly as asm
    from ..fem import elements as elmod
    from ..fem import mesh as meshmod
    from ..config import Geometry, MeshType
    from . import levelset as lsmod
    from . import twophase_time as tp

    mesh = meshmod.generate(Geometry.BUBBLE_CHANNEL, MeshType.STRUCTURED_TRI,
                            "P2", h_target=0.08, grade=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=elmod.ELEMENTS["P1"])
    eps = 0.5 * mesh.h_target
    material = lsmod.TwoPhase(rho1=1000.0, rho2=1.0, mu1=10.0, mu2=0.1,
                              sigma=1.96, eps=eps, gravity=(0.0, -0.98))
    phi = lsmod.initial_circle(mesh, 0.5, 0.5, 0.25, eps)
    on = (mesh.sets["noslip"] | mesh.sets["wall_top"]
          | mesh.sets["wall_bottom"])
    nd = np.where(on)[0]
    dofs = np.sort(np.concatenate([2 * nd, 2 * nd + 1]))
    bc = asm.DirichletBC(dofs, np.zeros(dofs.size), maps.n_dofs)

    #  The driver's old mass operator against the one the wiring now uses.
    M_old = tp._mass_operator(mesh, maps, phi, material)
    M_new = momentum_mass(mesh, maps, nodal_density(phi, material))
    scale = max(float(abs(M_old).max()), 1e-300)
    mass_agree = float(abs(M_old - M_new).max()) / scale

    dt = 2e-3
    u0 = np.zeros(maps.n_dofs)
    rn, rx, _ = tp._density_pair(mesh, maps, phi, material, u0, dt,
                                 "convective")
    conv_same_object = rn is rx
    conv_rho_same = float(np.abs(rn - rx).max())

    u_c, _ = tp.be_twophase_step(mesh, maps, u0, phi, material, bc, dt,
                                 transport="convective")
    u_s, _ = tp.be_twophase_step(mesh, maps, u0, phi, material, bc, dt,
                                 transport="consistent")
    step_diff = float(np.abs(u_c[:maps.n_vel_dofs]
                             - u_s[:maps.n_vel_dofs]).max())

    #  Column defect of the convection block the DRIVER assembles, per pairing.
    rho_n = nodal_density(phi, material)
    col_conv = momentum_column_defect(mesh, maps, u_c, rho_n, "convective")
    rho_next = density_step(mesh, maps, rho_n, u_c, dt, form="divergence")
    col_cons = momentum_column_defect(mesh, maps, u_c, rho_next, "divergence")

    try:
        tp.trbdf2_twophase_step(mesh, maps, u0, phi, material, bc, dt,
                                transport="consistent")
        refused = "ACCEPTED (should not)"
    except NotImplementedError:
        refused = "refused (NotImplementedError)"

    return dict(mass_agree=mass_agree, conv_same_object=conv_same_object,
                conv_rho_same=conv_rho_same, step_diff=step_diff,
                col_conv=col_conv, col_cons=col_cons,
                trbdf2_refused=refused)


def _taylor_green(mesh, maps):
    """An exactly divergence-free analytic velocity, interpolated into P2.

    Divergence-free POINTWISE, so any (C) defect measured with it comes from the
    interpolation into the discrete space rather than from the field -- which is
    the honest way to expose the defect, since a solved velocity would confound it
    with the solver's own continuity residual.
    """
    xy = mesh.coords
    u = np.zeros(maps.n_dofs)
    u[0:maps.n_vel_dofs:2] = np.sin(np.pi * xy[:, 0]) * np.cos(np.pi * xy[:, 1])
    u[1:maps.n_vel_dofs:2] = -np.cos(np.pi * xy[:, 0]) * np.sin(np.pi * xy[:, 1])
    return u


def _uniform_density_defect(mesh, maps, u_star, form, rho0=1.0, dt=1e-3):
    """Relative departure from uniformity after one density step.  Property (C)."""
    rho = np.full(mesh.n_nodes, rho0)
    out = density_step(mesh, maps, rho, u_star, dt, form=form)
    return float(np.abs(out - rho0).max() / rho0)


if __name__ == "__main__":
    import sys
    sys.exit(0 if verify_mass_momentum(verbose=True)["passed"] else 1)
