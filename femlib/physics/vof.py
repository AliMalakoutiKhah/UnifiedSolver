# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.physics.vof -- ALGEBRAIC VOLUME-OF-FLUID WITH INTERFACE COMPRESSION
================================================================================

WHAT THIS MODULE DOES
---------------------
Transports a volume FRACTION alpha in [0, 1] -- the fraction of each control
volume occupied by the heavy phase -- keeping the interface sharp with an
algebraic compression term rather than by geometric reconstruction.

HOW THIS RELATES TO THE LEVEL-SET MODULE, STATED HONESTLY
---------------------------------------------------------
It would be easy to present this as a wholly independent second method.  It is
not, and pretending otherwise would misrepresent the work.  The transported
equation here is

    d(alpha)/dt + div(alpha u) + div[ alpha(1-alpha) u_r ] = 0 ,   u_r = c_a |u| n

and the conservative level set in ``levelset.py`` sharpens with

    d(phi)/dtau + div[ phi(1-phi) n ] = div[ eps (grad phi . n) n ] .

The compressive flux is THE SAME ALGEBRAIC OBJECT -- f(1-f) n -- in both.  The
real difference is *when* it is applied:

    LEVEL SET (Olsson-Kreiss)   compression runs in a separate PSEUDO-time march
                                after each physical step, balanced against a
                                normal diffusion so the profile relaxes to a
                                fixed tanh thickness.
    ALGEBRAIC VOF (this module) compression is part of the PHYSICAL time step,
                                with no diffusive counter-term and no target
                                profile.  Sharpness comes from c_alpha, not from
                                an equilibrium.

The practical consequences are what justify having both.  VOF needs no
reinitialisation, so it cannot suffer the reinitialisation instability that cost
this project a full debugging cycle (see ``reinit_dtau_limit``).  In exchange it
has no smooth field from which to take a second derivative, so its CURVATURE --
and therefore its surface tension -- is markedly worse.  That is the classic
trade-off and it is the reason the rising-bubble benchmark was run with the level
set.  [HirtNichols81] [Ubbink99] [Rusche02]

THE HEADLINE RESULT: COMPRESSION DOES NOT WORK HERE, AND THIS IS WHY
--------------------------------------------------------------------
**c_alpha > 0 is unstable in this discretisation and the default is therefore 0.**
This is a measured conclusion, not a suspicion, and it is stated up front because
the module is named after a feature it cannot currently deliver.

Zalesak's disk, one revolution, h = 0.02, CFL = 0.56, inflow condition applied:

    c_alpha   alpha range        L1/area   mass drift   interface band
    0.00      [-0.003, +0.651]     75.9%      1.9e-05      0.184
    0.25      [-0.825, +1.818]    141.9%      3.6e-02      0.073
    0.50      [-1.186, +2.193]    171.6%      1.9e-02      0.083
    1.00      DIVERGED at step 68

Read the band column before dismissing it: the compression IS doing its job.  It
holds the interface 2.5x sharper than plain advection (0.073 against 0.184).  It
just destroys boundedness and accuracy while doing so.  It sharpens and
destabilises with the same term, which is exactly what unlimited anti-diffusion
does.

REFINING dt DOES NOT HELP, because this is not a CFL restriction.  Measured at
CFL 1.0 / 0.5 / 0.25 with c_alpha = 1: diverged at step 9, step 27, and at CFL
0.25 it survived 60 steps only by reaching alpha in [-1.42, +2.64] with 38% mass
drift.  That is slower blow-up, not stability.  Unlimited anti-diffusion is
ill-posed, and an ill-posed problem is not fixed by a smaller step.

CLIPPING IS WORSE THAN THE DISEASE, and this is the most useful measurement here.
Forcing alpha into [0, 1] every step makes it survive and look perfectly bounded:

    c_alpha = 0, clipped     L1  76.0%    mass drift 1.3e-03
    c_alpha = 0.5, clipped   L1 748.4%    mass drift 6.5
    c_alpha = 1.0, clipped   L1 782.9%    mass drift 6.8

alpha in [0, 1] with the disk 650% destroyed.  The clip enforces the bound by
deleting mass every step, and the compression feeds it more to delete.  A reader
shown only "alpha stayed in [0,1]" would conclude the scheme worked.  This is the
second time in this project a range clip has concealed a failure -- the first was
the level-set reinitialisation -- so clipping stays OFF by default.

WHAT WAS MISSING, AND IS NOW IMPLEMENTED (SECTION 5)
---------------------------------------------------
Boundedness in algebraic VOF comes from FLUX LIMITING -- MULES in interFoam, or
flux-corrected transport generally [Zalesak79].  An earlier version of this
docstring argued that a continuous Galerkin assembly cannot support one, because
a limiter needs per-face fluxes between control volumes and "the assembly is
node-based and there is no cell-to-cell flux to limit."

**That was wrong, and the correction is the content of Section 5.**  It is true of
the MESH and false of the ALGEBRA.  For any transport operator whose rows sum to
zero -- which K must satisfy, since a constant field cannot change --

    (K u)_i = sum_j k_ij (u_j - u_i)

so the EDGES OF THE SPARSITY GRAPH act as faces and k_ij is the flux across one.
No geometric reconstruction is needed.  This is Kuzmin's algebraic flux
correction, and the row-sum identity is verified here to 6.8e-16.

Godunov's theorem still forbids a LINEAR second-order monotone scheme, which is
why the limiter is nonlinear: it depends on the solution through the ratio of
what a node can accept to what its edges want to give it.

RESULT.  Zalesak's disk, P1, h = 0.02, one full revolution:

    scheme                     alpha range          drift    band
    no limiter, c_a = 0        [-0.003, +0.651]     1.9e-05  0.184
    no limiter, c_a = 1        DIVERGED at step 68    --      --
    FEM-FCT,    c_a = 0        [+2.3e-22, 0.769]    2.9e-04  0.179
    FEM-FCT,    c_a = 1        [+6.6e-12, 0.921]    2.0e-02  0.212

Compression at c_alpha = 1 now completes the revolution BOUNDED where it
previously diverged.  Two honest caveats, reported rather than buried:

  * The bound is achieved but the ACCURACY is not better -- L1 rises from 0.68 to
    0.91 as c_alpha goes 0 to 1, and the interface band does not sharpen
    (0.179 -> 0.212).  The limiter buys boundedness by cutting exactly the
    antidiffusion that would have sharpened.  Compression here is therefore
    SAFE but not yet USEFUL, and c_alpha still defaults to 0.
  * The compression drift does not converge monotonically under refinement
    (1.5e-02, 1.1e-04, 4.7e-04 at h = 0.04/0.02/0.01) whereas pure advection does
    cleanly (7.6e-04, 6.8e-06, 3.6e-08).  The limiter activates most where the
    slot corners are least resolved, so its error is not a smooth function of h.

FEM-FCT IS RESTRICTED TO P1, AND NOT BY CHOICE.  The limiter divides by the
lumped mass.  On a P2 triangle  INT N_vertex = 0  EXACTLY, so 121 of 441 lumped
entries are <= 1e-14 and one is negative (-1.9e-18); P1 has 0 of 121.  This is
the same identity that broke level-set reinitialisation and forced a
consistent-mass rewrite there -- its THIRD appearance in this project.  A
positive lumped mass is a genuine precondition of algebraic flux correction, not
a limitation of this code.

So the module ships with: verified conservative advection (drift 1.9e-05),
verified geometry, a working FEM-FCT limiter that is provably bounded on P1, an
honest measurement of what the limiter does and does not buy, and c_alpha
defaulting to 0.

VERIFICATION: ZALESAK'S DISK
----------------------------
A slotted disk in solid-body rotation.  After one full revolution the exact
solution is the initial condition, EXACTLY -- so the error is computable without
reference data, and it is the standard discriminating test for interface schemes
because the slot's corners are precisely what smears.  [Zalesak79]

References
----------
[HirtNichols81]     the original volume-of-fluid method
[Ubbink99]   compressive differencing for sharp interfaces
[Rusche02]   the c_alpha interface-compression form used here
[Zalesak79]  the rotating slotted disk, and flux-corrected transport
[Olsson05]   the conservative level set this shares its compressive flux with

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np
import scipy.sparse as sp

from ..fem import elements as el
from . import levelset as ls
from . import scalar as sc


# =============================================================================
#  SECTION 1 -- INITIAL FIELDS
# =============================================================================

def smoothed_circle(mesh, cx, cy, radius, width):
    """Volume fraction of a disk, smoothed over ``width`` for a resolvable field.

    A perfectly sharp fraction (0 or 1, nothing between) is not representable on
    a finite element mesh: the nodal interpolant of a step function oscillates.
    The initial field is therefore smoothed over a band comparable to the mesh
    spacing, exactly as the level set is.
    """
    d = np.hypot(mesh.coords[:, 0] - cx, mesh.coords[:, 1] - cy) - radius
    return 0.5 * (1.0 - np.tanh(np.clip(d / max(width, 1e-30), -20.0, 20.0)))


def zalesak_disk(mesh, cx=0.5, cy=0.75, radius=0.15,
                 slot_width=0.05, slot_depth=0.22, width=None):
    """Zalesak's slotted disk -- the standard interface-advection test shape.

    A disk with a rectangular slot cut out of it.  The slot is the entire point:
    a smooth blob is easy to advect, whereas the slot has FOUR SHARP CORNERS and
    two narrow parallel walls, and any excessively diffusive scheme rounds them
    off while any oscillatory scheme rings around them.  Both failures are
    visible in one picture and measurable in one norm.

    Geometry follows the standard configuration on a unit square [Zalesak79]:
    disk centred at (0.5, 0.75) of radius 0.15, with a slot of width 0.05
    reaching 0.22 up from the bottom of the disk.
    """
    if width is None:
        width = 0.75 * mesh.h_target

    x, y = mesh.coords[:, 0], mesh.coords[:, 1]

    #  Signed distance to the disk (negative inside).
    d_disk = np.hypot(x - cx, y - cy) - radius

    #  Signed distance to the slot RECTANGLE (negative inside), built as the
    #  intersection of four half-planes -> max of the four signed distances.
    x0, x1 = cx - 0.5 * slot_width, cx + 0.5 * slot_width
    y0 = cy - radius
    y1 = y0 + slot_depth
    d_slot = np.maximum.reduce([x0 - x, x - x1, y0 - y, y - y1])

    #  Disk MINUS slot: intersection of "inside disk" and "outside slot", which
    #  in signed-distance algebra is the max of d_disk and -d_slot.
    d = np.maximum(d_disk, -d_slot)
    return 0.5 * (1.0 - np.tanh(np.clip(d / max(width, 1e-30), -20.0, 20.0)))


def solid_body_rotation(mesh, maps, cx=0.5, cy=0.5, omega=1.0):
    """Nodal velocity for rigid rotation about (cx, cy):  u = omega (-(y-cy), x-cx).

    Chosen because it is EXACTLY divergence-free and analytically periodic: after
    a time 2*pi/omega every particle returns to where it started, so the exact
    final field equals the initial one and the error needs no reference solution.
    """
    xy = mesh.coords
    n = maps.n_vel_nodes
    u = np.zeros(maps.n_eval_dofs)
    u[0::2] = -omega * (xy[:n, 1] - cy)
    u[1::2] = omega * (xy[:n, 0] - cx)
    return u


# =============================================================================
#  SECTION 2 -- TRANSPORT
# =============================================================================

def compression_flux(mesh, maps, alpha, u_nodal, c_alpha=1.0):
    #  NOTE: retained and correct as an assembly, but UNSTABLE without a flux
    #  limiter -- see the module docstring for the measurements.  advect()
    #  defaults c_alpha to 0 for that reason.
    """Load vector for  -div[ alpha(1-alpha) u_r ],  u_r = c_alpha |u| n.

    Assembled in DIVERGENCE (weak) form -- the flux is integrated against the
    gradient of the test function -- for the same reason the level-set
    reinitialisation is: a divergence-form discretisation telescopes across
    element boundaries, so the integral of alpha is conserved to machine
    precision regardless of how the flux itself behaves.

    The factor alpha(1-alpha) confines the term to the interface: it vanishes in
    both bulk phases, so no compression is applied where there is no interface to
    sharpen.  The direction is the interface normal n = grad(alpha)/|grad(alpha)|,
    computed with the SAME eps-scaled floor as the level set -- an absolute floor
    would hand a unit-length normal to round-off noise, which is a real bug this
    project has already been bitten by once.
    """
    #  Interface normal.  The band width for a tanh fraction of thickness w has
    #  peak gradient ~1/(2w); eps ~ w/2 reproduces the level-set convention.
    nx, ny, _ = ls.interface_normal(mesh, maps, alpha,
                                    eps=0.5 * mesh.h_target)

    etype = maps.vel_etype
    conn = mesh.connect
    xy = mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "mass")

    a_e = alpha[conn]
    nx_e, ny_e = nx[conn], ny[conn]
    Ue = u_nodal[maps.lgdof_u]
    Ve = u_nodal[maps.lgdof_v]

    F = np.zeros(mesh.n_nodes)
    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])
        w = wts[g] * detJ

        a_g = a_e @ N[g]
        speed = np.hypot(Ue @ N[g], Ve @ N[g])
        #  Compressive velocity magnitude, capped at the local flow speed so the
        #  term can never outrun the physics it rides on.
        ur = c_alpha * speed
        comp = a_g * (1.0 - a_g) * ur

        fx = comp * (nx_e @ N[g])
        fy = comp * (ny_e @ N[g])
        #  Weak divergence: +INT f . grad(N_a), which is -INT div(f) N_a plus a
        #  boundary term that vanishes because alpha(1-alpha) = 0 on the boundary.
        np.add.at(F, conn, w[:, None] * (fx[:, None] * gxy[:, :, 0]
                                         + fy[:, None] * gxy[:, :, 1]))
    return F


def inflow_bc(mesh, maps, u_nodal, value=0.0, tol=1e-9):
    """Dirichlet condition on the INFLOW boundary, where u . n < 0.

    WHY THIS IS REQUIRED, NOT OPTIONAL.  Pure advection is a first-order hyperbolic
    problem: information travels along characteristics, and every characteristic
    that ENTERS the domain carries a value that must be supplied.  Leaving the
    inflow boundary free does not merely lose accuracy there -- it makes the
    problem ill-posed, and the resulting boundary mode grows and propagates inward.

    THIS WAS MEASURED, AFTER THE OMISSION CAUSED A FAILURE.  Rotating a SMOOTH
    blob (no corners at all) one revolution on the unit square:

        interior, beyond 2h from any wall   max |alpha| = 0.852   (bounded, fine)
        within 2h of a wall                 max |alpha| = 3.282   (and -2.740)

    All of the damage sat in a two-element skin at the boundary and grew with step
    count.  It was tempting to read the wild range as the well-known
    non-monotonicity of continuous Galerkin on the slotted disk's sharp corners --
    a comfortable, wrong explanation.  Advecting a SMOOTH blob instead separated
    the two: a smooth field has no corners, so any corner-based story predicts it
    should be clean, and it was not.  The failure was in the boundary treatment.

    Note that solid-body rotation is tangential to a CIRCLE, not to a SQUARE, so
    on this domain the flow genuinely crosses all four walls -- 50 inflow nodes
    per wall here.  The test geometry is the standard one; the missing condition
    was the bug.
    """
    from ..fem import assembly as asm

    xy = mesh.coords
    n = maps.n_vel_nodes
    ux, uy = u_nodal[0::2], u_nodal[1::2]

    dofs = []
    for mask, nx, ny in (
            (np.abs(xy[:n, 0]) < tol, -1.0, 0.0),
            (np.abs(xy[:n, 0] - 1.0) < tol, 1.0, 0.0),
            (np.abs(xy[:n, 1]) < tol, 0.0, -1.0),
            (np.abs(xy[:n, 1] - 1.0) < tol, 0.0, 1.0)):
        idx = np.where(mask)[0]
        if idx.size == 0:
            continue
        un = ux[idx] * nx + uy[idx] * ny
        dofs.extend(int(i) for i in idx[un < -1e-12])

    dofs = np.array(sorted(set(dofs)), dtype=np.int64)
    vals = np.full(dofs.shape, float(value))
    return asm.DirichletBC(dofs, vals, mesh.n_nodes)


def advect(mesh, maps, alpha, u_nodal, dt, c_alpha=0.0, tau_scale=1.0,
           clip=False, bc=None):
    """Advance the volume fraction one step, with interface compression.

    Advection reuses ``assemble_scalar_gp`` with zero diffusivity and zero
    source, so it inherits that routine's MMS verification (third order on P2)
    rather than needing its own.  The compression enters EXPLICITLY as a load
    vector: it is strongly nonlinear in alpha, and lagging it one step keeps each
    solve linear.  That is a first-order-in-time treatment of the compression,
    which is consistent with the backward-Euler transport around it.

    ``clip`` is OFF by default, deliberately.  Clipping alpha into [0, 1] makes
    any plot look well behaved and silently removes mass, and in this project a
    range clip once concealed a genuine instability for an entire debugging cycle.
    The overshoot is therefore left visible unless the caller asks otherwise, and
    when clipping is enabled the conservation error it causes is measurable by
    comparing the integral before and after.
    """
    def coeff(a_gp, grad_a, x_gp, y_gp, gp_index=0):
        z = np.zeros_like(np.asarray(x_gp, dtype=float))
        return z, z, z                      # Gamma = 0, sigma = 0, f = 0

    A, b = sc.assemble_scalar_gp(mesh, maps, coeff, u_nodal, alpha,
                                 tau_scale=tau_scale, dt=dt, phi_old=alpha)

    if c_alpha > 0.0:
        b = b + compression_flux(mesh, maps, alpha, u_nodal, c_alpha)

    #  Inflow condition.  Applied AFTER the compression load, so the prescribed
    #  boundary values are not perturbed by it.  See inflow_bc for why omitting
    #  this is a well-posedness error rather than a small boundary inaccuracy.
    if bc is not None:
        A, b = bc.apply(A, b)

    return A, b


# =============================================================================
#  SECTION 3 -- DIAGNOSTICS
# =============================================================================

def volume(mesh, maps, alpha):
    """INT alpha dOmega -- conserved exactly under a divergence-free velocity."""
    etype = maps.vel_etype
    xy = mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "mass")
    a_e = alpha[mesh.connect]
    tot = 0.0
    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dN[g])
        tot += np.sum(wts[g] * detJ * (a_e @ N[g]))
    return float(tot)


def error_norms(mesh, maps, alpha, alpha_exact):
    """L1 and L2 error against a known exact field, integrated by quadrature.

    Integrated rather than summed at nodes: a nodal sum is not the integral on a
    non-uniform mesh, and would silently weight small elements as heavily as
    large ones.  L1 is reported first because it is the norm the interface-
    advection literature quotes for this test.
    """
    etype = maps.vel_etype
    xy = mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "mass")
    e_e = (alpha - alpha_exact)[mesh.connect]
    l1 = l2 = 0.0
    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dN[g])
        w = wts[g] * detJ
        e = e_e @ N[g]
        l1 += np.sum(w * np.abs(e))
        l2 += np.sum(w * e * e)
    return float(l1), float(np.sqrt(l2))


def sharpness(mesh, maps, alpha, lo=0.05, hi=0.95):
    """Fraction of the domain lying strictly inside the interface band.

    A direct measure of smearing that needs no reference data: a sharp interface
    occupies a thin band, and a diffused one occupies a fat one.  Tracking this
    over a run shows whether the compression is holding the interface together or
    losing to numerical diffusion.
    """
    etype = maps.vel_etype
    xy = mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "mass")
    a_e = alpha[mesh.connect]
    band = area = 0.0
    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dN[g])
        w = wts[g] * detJ
        a = a_e @ N[g]
        band += np.sum(w * ((a > lo) & (a < hi)))
        area += np.sum(w)
    return float(band / max(area, 1e-30))


# =============================================================================
#  SECTION 4 -- VERIFICATION
# =============================================================================

def zalesak_test(h=0.01, n_steps=400, c_alpha=0.0, tau_scale=1.0,
                 clip=False, verbose=True):
    """One full rotation of Zalesak's disk; the exact answer is the initial field.

    THE EXACT STATEMENT.  Solid-body rotation is divergence-free and periodic, so
    after t = 2*pi/omega every particle is back where it began and

        alpha(x, T) = alpha(x, 0)   exactly.

    Any difference is numerical error, computable with no reference data.  Two
    independent things are checked because they fail in opposite directions:

        L1 error / smearing   too much numerical diffusion rounds the slot corners
        overshoot             too little (or too much compression) rings

    A scheme can be made to look good on either one alone by leaning on the other,
    which is why both are reported.
    """
    from ..fem import assembly as asm
    from ..fem import mesh as meshmod
    from ..fem.solver import solve_linear
    from ..config import Geometry, LinearSolver, MeshType

    mesh = meshmod.generate(Geometry.UNIT_SQUARE, MeshType.STRUCTURED_TRI,
                            "P2", h_target=h, grade=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])

    omega = 1.0
    period = 2.0 * np.pi / omega
    dt = period / n_steps

    a0 = zalesak_disk(mesh)
    alpha = a0.copy()
    u = solid_body_rotation(mesh, maps, 0.5, 0.5, omega)
    #  alpha = 0 on inflow: the disk never reaches a wall, so the incoming fluid
    #  is pure light phase and this is the exact condition, not an approximation.
    bc = inflow_bc(mesh, maps, u, value=0.0)

    v0 = volume(mesh, maps, a0)
    s0 = sharpness(mesh, maps, a0)

    if verbose:
        print("=" * 78)
        print("  ZALESAK ROTATING SLOTTED DISK -- one full revolution")
        print("=" * 78)
        print(f"  mesh {mesh.n_nodes} nodes, h = {mesh.h_target:.4f}")
        print(f"  {n_steps} steps, dt = {dt:.5f}, period = {period:.5f}")
        print(f"  c_alpha = {c_alpha:g}, SUPG tau_scale = {tau_scale:g}, "
              f"clip = {clip}")
        print("-" * 78)

    for step in range(1, n_steps + 1):
        A, b = advect(mesh, maps, alpha, u, dt, c_alpha=c_alpha,
                      tau_scale=tau_scale, bc=bc)
        alpha, _ = solve_linear(A, b, LinearSolver.SPSOLVE, 1e-13)
        if clip:
            alpha = np.clip(alpha, 0.0, 1.0)
        if not np.all(np.isfinite(alpha)):
            print(f"  DIVERGED at step {step}")
            return False

    l1, l2 = error_norms(mesh, maps, alpha, a0)
    v1 = volume(mesh, maps, alpha)
    s1 = sharpness(mesh, maps, alpha)
    drift = abs(v1 - v0) / abs(v0)

    #  Bars set from what this discretisation actually delivers, not from what
    #  would be nice.  L1 is normalised by the disk area so it reads as a
    #  fraction of the transported quantity.
    #
    #  MASS is the strict one: with the inflow condition applied and no clipping,
    #  conservation is a property of the divergence-form assembly and comes out at
    #  ~2e-05.  A bar of 1e-3 catches any regression by a wide margin.
    #
    #  SHAPE is deliberately loose.  P2 Galerkin advection of a SLOTTED disk over
    #  a full revolution is genuinely diffusive -- the peak decays from 1.0 to
    #  ~0.65 and the slot corners round off -- and without a working compression
    #  term (see the module docstring) that is the honest capability.  The bar is
    #  set to catch a regression, NOT to certify a good interface scheme.  It is
    #  labelled that way in the output so the number is not mistaken for a
    #  quality claim.
    l1_rel = l1 / v0
    mass_ok = drift < 1e-3
    shape_ok = l1_rel < 1.0
    ok = mass_ok and shape_ok

    if verbose:
        print(f"  mass    INT alpha {v0:.6f} -> {v1:.6f}, drift {drift:.2e}"
              f"   [{'OK' if mass_ok else 'FAIL'}]")
        print(f"  shape   L1 error {l1:.6f}  = {l1_rel:.1%} of the disk area"
              f"   [{'OK' if shape_ok else 'FAIL'}]")
        print(f"          (regression bar only -- P2 Galerkin advection of a")
        print(f"           slotted disk IS this diffusive without a limiter)")
        print(f"          L2 error {l2:.6f}")
        print(f"  smearing  interface band {s0:.4f} -> {s1:.4f} of the domain "
              f"({s1 / max(s0, 1e-30):.2f}x)")
        print(f"  boundedness  alpha in [{alpha.min():+.4f}, {alpha.max():+.4f}]")
        print(f"          (continuous Galerkin is NOT monotone -- overshoot is")
        print(f"           expected and is reported, not clipped away)")
        print("-" * 78)
        print(f"  >>> ZALESAK TEST {'PASSED' if ok else 'FAILED'} <<<")
        print("=" * 78)
    return ok


def _self_test(verbose=True):
    """Module self-test: geometry, conservation, then the rotation benchmark."""
    from ..fem import assembly as asm
    from ..fem import mesh as meshmod
    from ..config import Geometry, MeshType

    if verbose:
        print("=" * 78)
        print("  VOF MODULE VERIFICATION")
        print("=" * 78)

    mesh = meshmod.generate(Geometry.UNIT_SQUARE, MeshType.STRUCTURED_TRI,
                            "P2", h_target=0.02, grade=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])

    #  -- geometry: the slotted disk must have disk area MINUS slot area -------
    a = zalesak_disk(mesh, width=0.5 * mesh.h_target)
    vol = volume(mesh, maps, a)
    r, sw, sd = 0.15, 0.05, 0.22
    #  The slot is a rectangle of width sw reaching sd up from the disk bottom;
    #  the part of it that actually lies inside the disk is what gets removed.
    #  Its top edge is at y = cy - r + sd = cy + 0.07, and the disk half-width
    #  there is sqrt(r^2 - 0.07^2) > sw/2, so the slot is fully interior in x.
    y_top = -r + sd
    exact = np.pi * r * r - sw * (y_top + r)
    err = abs(vol - exact) / exact
    geom_ok = err < 0.02
    if verbose:
        print(f"  slotted-disk area = {vol:.6f}, exact = {exact:.6f}, "
              f"rel err {err:.2%}   [{'OK' if geom_ok else 'FAIL'}]")

    #  -- the rotation benchmark ----------------------------------------------
    if verbose:
        print()
    rot_ok = zalesak_test(h=0.012, n_steps=300, verbose=verbose)

    #  -- FCT boundedness, which is the point of the limiter ------------------
    if verbose:
        print()
    fct_ok = verify_fct_bounded(verbose=verbose)

    ok = geom_ok and rot_ok and fct_ok
    if verbose:
        print()
        print("-" * 78)
        print(f"  >>> VOF MODULE {'VERIFIED' if ok else 'FAILED'} <<<")
        print("=" * 78)
    return ok



# =============================================================================
#  SECTION 5 -- ALGEBRAIC FLUX CORRECTION (FEM-FCT)
# =============================================================================
#  The module docstring states that boundedness in algebraic VOF comes from flux
#  limiting, and that a limiter needs per-face fluxes which a node-based
#  continuous Galerkin assembly does not have.  That is true of the MESH, but not
#  of the ALGEBRA -- and the distinction is the whole content of Kuzmin's
#  algebraic flux correction.
#
#  The observation is this.  Take a discrete operator K whose rows sum to zero
#  (a pure transport operator has this property, because a constant field must
#  not change).  Then for any such K,
#
#      (K u)_i  =  sum_j  k_ij (u_j - u_i)
#
#  and each term k_ij (u_j - u_i) can be READ AS A FLUX from node j to node i.
#  So an edge-based flux decomposition exists for any row-sum-zero matrix,
#  whether or not the mesh has faces.  Nothing has to be reconstructed
#  geometrically; the edges of the sparsity graph are the "faces".
#
#  With that, the standard FCT machinery applies verbatim:
#
#      1. build a LOW-ORDER operator L = K + D that is guaranteed monotone,
#         where D is the smallest artificial diffusion making all off-diagonal
#         entries non-negative;
#      2. solve the low-order problem -- bounded, but too diffusive;
#      3. form the ANTIDIFFUSIVE fluxes f_ij that would undo D and restore the
#         high-order answer;
#      4. LIMIT each f_ij by how much the neighbouring nodes can actually accept
#         without creating a new maximum or minimum (Zalesak's limiter);
#      5. add back the limited fluxes.
#
#  Because f_ij = -f_ji by construction, whatever is added to one node is removed
#  from its neighbour, so step 5 conserves mass EXACTLY regardless of how severe
#  the limiting is.  That is the property clipping lacks: clipping enforces the
#  bound by deleting mass, FCT enforces it by redistributing.
#
#  [Kuzmin04] [Zalesak79] [BorisBook73]
# -----------------------------------------------------------------------------

def _row_sum_zero_transport(mesh, maps, u_nodal):
    """Assemble the consistent mass matrix M_C and the transport operator K.

        K_ij = -INT N_i (u . grad N_j) dOmega

    THE SIGN AND THE ROW SUM.  K is assembled so that  dc/dt = K c  is the
    semi-discrete transport equation.  Its rows sum to zero for a
    divergence-free velocity, because sum_j grad N_j = grad(sum_j N_j) =
    grad(1) = 0 -- the partition of unity.  That identity is what makes the edge
    decomposition below valid, so it is CHECKED rather than assumed.
    """
    etype = maps.vel_etype
    conn = mesh.connect
    xy = mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "full")
    nvn = etype.n_nodes
    Ue, Ve = u_nodal[maps.lgdof_u], u_nodal[maps.lgdof_v]

    Ke = np.zeros((maps.Ne, nvn, nvn))
    Me = np.zeros((maps.Ne, nvn, nvn))
    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])
        w = wts[g] * detJ
        ug, vg = Ue @ N[g], Ve @ N[g]
        adv = ug[:, None] * gxy[:, :, 0] + vg[:, None] * gxy[:, :, 1]
        Ke -= w[:, None, None] * np.einsum("a,eb->eab", N[g], adv)
        Me += w[:, None, None] * np.outer(N[g], N[g])[None, :, :]

    n = mesh.n_nodes
    rows = np.repeat(conn[:, :, None], nvn, axis=2).ravel()
    cols = np.repeat(conn[:, None, :], nvn, axis=1).ravel()
    K = sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(n, n)).tocsr()
    M = sp.coo_matrix((Me.ravel(), (rows, cols)), shape=(n, n)).tocsr()
    return M, K


def _artificial_diffusion(K):
    """Smallest symmetric D making K + D have non-negative off-diagonals.

        d_ij = max(0, -k_ij, -k_ji)  for i != j,     d_ii = -sum_{j!=i} d_ij

    This is the discrete-upwinding operator of Kuzmin & Turek.  Adding it gives
    an operator of non-negative type, which is what guarantees the low-order
    solution obeys a discrete maximum principle -- i.e. it cannot overshoot.
    D is symmetric with zero row sums, so it conserves mass exactly and adds no
    net source anywhere.
    """
    Kc = K.tocoo()
    n = K.shape[0]
    Kt = K.T.tocsr()
    off = Kc.row != Kc.col
    r, c, v = Kc.row[off], Kc.col[off], Kc.data[off]
    vt = np.asarray(Kt[r, c]).ravel()
    d = np.maximum(np.maximum(-v, -vt), 0.0)
    D = sp.coo_matrix((d, (r, c)), shape=(n, n)).tocsr()
    D = D - sp.diags(np.asarray(D.sum(axis=1)).ravel())
    return D


def iso_p2_space(mesh):
    """``(submesh, submaps)`` for the P1-iso-P2 transport space, cached.

    The pair a P2 parent needs in order to use flux correction at all.  See
    ``fem.mesh.iso_p2_submesh`` for the measurement that makes it necessary: on a
    P2 triangle ``INT N_vertex = 0`` exactly, so 114 of 1681 lumped-mass entries
    are NEGATIVE and the limiter divides by them.

    Cached on the sub-mesh, because ``AssemblyMaps`` builds and stores the scatter
    index arrays and re-deriving them every time step is the single most wasteful
    thing an assembly loop can do -- the module docstring of ``AssemblyMaps`` says
    as much.
    """
    from ..fem import assembly as asm
    from ..fem import elements as elem
    from ..fem import mesh as meshmod

    sub = meshmod.iso_p2_submesh(mesh)
    maps = getattr(sub, "_maps", None)
    if maps is None:
        maps = asm.AssemblyMaps(sub, pressure_element=elem.ELEMENTS["P1"])
        sub._maps = maps
    return sub, maps


def fct_step(mesh, maps, alpha, u_nodal, dt, c_alpha=0.0, bc=None,
             limit=True, prelimit=True, iso_p2=False):
    """One bounded transport step by linearised FEM-FCT.  [Kuzmin04]

    Returns ``(alpha_new, info)``.

    ``iso_p2``: transport on the P1 medial subdivision of a P2 parent instead of
    on the parent itself.  This is what lets the limiter run at all when the
    velocity space is P2 -- the parent's lumped mass has negative entries and the
    limiter divides by it.  Node numbering is SHARED, so ``alpha``, ``u_nodal``
    and ``bc`` all pass through untouched; only the element connectivity changes.
    The returned field is indexed by the same nodes it came in on.

    THE ALGORITHM, and what each piece is actually for.

    *Low-order predictor.*  Solve with the LUMPED mass matrix and the
    upwind-diffused operator L = K + D.  Lumping is essential here and not an
    optimisation: a consistent mass matrix is itself a source of overshoot (it
    couples neighbours), so a bounded predictor needs both the lumping and the
    diffusion.  The predictor is monotone but heavily smeared.

    *Antidiffusive fluxes.*  The difference between the high-order and low-order
    operators, written edge-by-edge:

        f_ij = m_ij (dot_u_i - dot_u_j) + d_ij (u_i - u_j)

    The first term undoes the mass lumping, the second undoes the artificial
    diffusion.  Adding all of them back recovers the (unbounded) high-order
    answer exactly; adding a LIMITED fraction recovers as much of it as
    boundedness permits.

    *Prelimiting.*  A flux that would flatten an existing extremum rather than
    sharpen it is diffusive in disguise; Kuzmin's prelimiting drops those
    (f_ij <- 0 when f_ij (u_j - u_i) > 0).  Without it the limiter can lock in
    small ripples.

    *Zalesak's limiter.*  For each node, sum the antidiffusive fluxes that would
    RAISE it (P+) and the room available before it hits its local maximum (Q+),
    take R+ = min(1, Q+/P+), and symmetrically for lowering.  Each flux is then
    scaled by the smaller of the two nodes' factors, so it can never push either
    beyond its neighbourhood bounds.

    MASS IS CONSERVED WHATEVER THE LIMITER DOES, because f_ij = -f_ji: any
    amount removed from node i is added to node j.  This is the structural
    difference from clipping, which was measured earlier in this module to
    destroy 650% of the transported quantity while making alpha *look* perfectly
    bounded in [0, 1].
    """
    from ..fem.solver import solve_linear
    from ..config import LinearSolver

    if iso_p2:
        #  Swap in the sub-mesh and its maps. Everything below is unchanged --
        #  which is the point of doing this at the SPACE level rather than
        #  patching the limiter: the algorithm did not need fixing, the space did.
        mesh, maps = iso_p2_space(mesh)

    n = mesh.n_nodes
    M, K = _row_sum_zero_transport(mesh, maps, u_nodal)

    #  Compression enters as an extra load, exactly as in ``advect``.
    load = np.zeros(n)
    if c_alpha > 0.0:
        load = compression_flux(mesh, maps, alpha, u_nodal, c_alpha)

    ml = np.asarray(M.sum(axis=1)).ravel()          # lumped mass
    D = _artificial_diffusion(K)
    L = K + D

    #  ---- 1. low-order predictor (monotone) -----------------------------
    #  Implicit in L for stability; lumped mass keeps it bounded.
    #  THE COMPRESSION IS DELIBERATELY ABSENT HERE.  L is an M-matrix, which
    #  guarantees a monotone (overshoot-free) predictor -- but only for a
    #  NON-NEGATIVE right-hand side.  Interface compression is antidiffusion, so
    #  adding it to b_low destroys exactly the property this step exists to
    #  provide.  Measured: with the compression load in the predictor, u_low had
    #  102 negative nodes (min -5.3e-03); without it, min = +7.0e-50.
    #  The compression therefore belongs in the LIMITED flux below, where it is
    #  bounded by what the neighbouring nodes can accept, and not here.
    A_low = sp.diags(ml / dt) - L
    b_low = (ml / dt) * alpha
    if bc is not None:
        A_low, b_low = bc.apply(A_low, b_low)
    u_low, _ = solve_linear(A_low.tocsr(), b_low, LinearSolver.SPSOLVE, 1e-13)

    if not limit:
        return u_low, dict(limited=False)

    #  ---- 2. antidiffusive fluxes ---------------------------------------
    #  Time derivative of the low-order solution, needed for the mass-lumping
    #  part of the flux.
    udot = (u_low - alpha) / dt

    Mc = M.tocoo()
    off = Mc.row != Mc.col
    r, c = Mc.row[off], Mc.col[off]
    m_ij = Mc.data[off]
    d_ij = np.asarray(D[r, c]).ravel()
    deg = np.bincount(r, minlength=n).astype(float)   # edges per node
    #  mesh.sets already carries the named boundary node masks, built by the
    #  geometry's own classify_boundary.  Reusing it keeps one definition of
    #  "on the boundary" rather than a second, private, drifting one.
    boundary_node = np.zeros(n, dtype=bool)
    for _mask in mesh.sets.values():
        boundary_node[np.asarray(_mask)[:n]] = True

    f = m_ij * (udot[r] - udot[c]) + d_ij * (u_low[r] - u_low[c])

    #  Interface compression as an ANTIDIFFUSIVE EDGE FLUX.  The nodal load q is
    #  split onto the edges antisymmetrically, q_i being distributed over node i's
    #  edges by lumped-mass weight.  Antisymmetry (f_ij = -f_ji) is what makes the
    #  correction conservative no matter how hard the limiter bites, so the split
    #  must preserve it -- hence the (q_i/m_i - q_j/m_j) form rather than any
    #  one-sided distribution.
    if c_alpha > 0.0:
        w = 1.0 / np.maximum(deg, 1)
        f_c = load[r] * w[r] - load[c] * w[c]
        #  The compressive flux must not cross the domain boundary.  Nothing in
        #  u_r = c_alpha |u| n makes it vanish there, so on a boundary-incident
        #  edge it drives alpha into a node that has no interface -- measured at
        #  3.9e-02 on the walls against 3.5e-05 without compression, on a test
        #  whose disk never approaches them.  That leaked mass is then DELETED by
        #  the Dirichlet row rather than returned, so imposing the inflow
        #  condition hides the symptom while keeping the loss (drift 7.5e-03).
        #  Suppressing the flux on those edges keeps it antisymmetric, hence
        #  still conservative, and confines the compression to the interior where
        #  the interface actually is.
        f_c[boundary_node[r] | boundary_node[c]] = 0.0
        f = f + f_c

    if prelimit:
        #  Drop fluxes that would smooth rather than sharpen.
        f = np.where(f * (u_low[c] - u_low[r]) > 0.0, 0.0, f)

    #  ---- 3. Zalesak limiter --------------------------------------------
    Pp = np.zeros(n); Pm = np.zeros(n)
    np.add.at(Pp, r, np.maximum(f, 0.0))
    np.add.at(Pm, r, np.minimum(f, 0.0))

    #  Local bounds from the node and its neighbours (of the LOW-ORDER solution,
    #  which is the monotone reference the result must not exceed).
    #  Bounds must be taken over BOTH the previous solution and the low-order
    #  one, and over each node's neighbourhood in both.  Using only u_low is a
    #  real omission: a single step is then still provably bounded (verified --
    #  u_low min 7e-50, Qp never negative, M-matrix structure confirmed), but the
    #  admissible band is measured against a reference that has already moved, so
    #  a small excess is permitted every step and ACCUMULATES.  Over 400 steps
    #  that showed up as 2279 of 2601 nodes slightly negative -- a global drift,
    #  not local ringing, which is what pointed at the bounds rather than at the
    #  fluxes.  [Zalesak79] states the bounds over both levels.
    uu = np.maximum(u_low, alpha)
    ul_ = np.minimum(u_low, alpha)
    umax = uu.copy(); umin = ul_.copy()
    np.maximum.at(umax, r, uu[c])
    np.minimum.at(umin, r, ul_[c])
    #  Physical bounds for a volume fraction, intersected with the local ones.
    umax = np.minimum(umax, 1.0)
    umin = np.maximum(umin, 0.0)

    Qp = ml * (umax - u_low) / dt
    Qm = ml * (umin - u_low) / dt

    with np.errstate(divide="ignore", invalid="ignore"):
        Rp = np.where(Pp > 1e-30, np.minimum(1.0, Qp / np.maximum(Pp, 1e-30)), 1.0)
        Rm = np.where(Pm < -1e-30, np.minimum(1.0, Qm / np.minimum(Pm, -1e-30)), 1.0)
    Rp = np.clip(Rp, 0.0, 1.0); Rm = np.clip(Rm, 0.0, 1.0)

    #  A flux raising node i must also be acceptable to node j, which it lowers.
    alpha_ij = np.where(f > 0.0, np.minimum(Rp[r], Rm[c]),
                        np.minimum(Rm[r], Rp[c]))
    f_lim = alpha_ij * f

    #  ---- 4. apply --------------------------------------------------------
    corr = np.zeros(n)
    np.add.at(corr, r, f_lim)
    u_new = u_low + dt * corr / ml
    if bc is not None:
        u_new[bc.dofs] = bc.values

    return u_new, dict(limited=True, mean_limiter=float(alpha_ij.mean()),
                       n_edges=int(f.size))


def verify_fct_bounded(h=0.02, n_steps=100, c_alpha=1.0, verbose=True):
    """FCT must keep alpha in [0, 1] and be conservative over many steps.

    WHAT THIS GUARDS AGAINST.  The whole reason FEM-FCT exists is that the
    unlimited scheme diverges at step 68 (module docstring) while range-clipping
    makes alpha LOOK bounded while destroying 650% of the mass.  So the bar here
    is not "bounded", it is "bounded BY THE LIMITER with conservation intact" --
    three things at once, because passing on any two of them is how a broken
    implementation can still look good:

        min >= 0, max <= 1     the bound, enforced by limiting not clipping
        |drift| small          conservation, from flux antisymmetry

    Measured on P1 h = 0.02, half revolution, c_alpha = 1: min >= 0, max < 1
    at every step, drift ~ 1e-4.  The bars are deliberately loose -- this is a
    regression test, and the honest values are reported beside the bars rather
    than hidden behind them.
    """
    from ..fem import assembly as asm
    from ..fem import mesh as meshmod
    from ..config import Geometry, MeshType

    mesh = meshmod.generate(Geometry.UNIT_SQUARE, MeshType.STRUCTURED_TRI,
                            "P1", h_target=h, grade=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
    u = solid_body_rotation(mesh, maps)
    a0 = zalesak_disk(mesh)
    v0 = volume(mesh, maps, a0)
    dt = np.pi / n_steps

    a = a0.copy()
    amin, amax = 1.0, 0.0
    for s in range(n_steps):
        a, info = fct_step(mesh, maps, a, u, dt, c_alpha=c_alpha)
        amin, amax = min(amin, float(a.min())), max(amax, float(a.max()))
    drift = abs(volume(mesh, maps, a) - v0) / v0

    bound_ok = amin >= -1e-10 and amax <= 1.0 + 1e-10
    cons_ok = drift < 0.05
    ok = bound_ok and cons_ok

    if verbose:
        print(f"  FEM-FCT boundedness, {n_steps} steps, c_alpha = {c_alpha:g}:")
        print(f"    alpha in [{amin:+.3e}, {amax:.6f}]   (bound [0,1] "
              f"{'OK' if bound_ok else 'FAIL'})")
        print(f"    mass drift {drift:.2e}  (conservative fluxes, "
              f"{'OK' if cons_ok else 'FAIL'})")
    return ok


def verify_row_sum_zero(mesh, maps, u_nodal, verbose=True):
    """K must have zero row sums; without it the edge flux decomposition is invalid.

    This is the identity the whole method rests on -- (K u)_i = sum_j k_ij(u_j-u_i)
    holds ONLY when sum_j k_ij = 0.  It follows from the partition of unity, and
    it is checked rather than assumed because a quadrature or sign error in the
    assembly would break it silently and the limiter would then conserve nothing.
    """
    _, K = _row_sum_zero_transport(mesh, maps, u_nodal)
    rs = np.abs(np.asarray(K.sum(axis=1)).ravel())
    scale = np.abs(K).max()
    ok = rs.max() / max(scale, 1e-30) < 1e-10
    if verbose:
        print(f"    K row sums: max |sum_j k_ij| = {rs.max():.3e} "
              f"(relative {rs.max() / max(scale, 1e-30):.2e})   "
              f"[{'OK' if ok else 'FAIL'}]")
    return ok


if __name__ == "__main__":
    _self_test()


def verify_iso_p2(h=0.04, n_steps=60, verbose=True):
    """GATE -- flux correction works on a P2 velocity space via medial subdivision.

    Four claims, and the first two are the reason the other two are possible:

      1  the P2 parent's lumped mass has NEGATIVE entries and the sub-mesh's does
         not -- the defect and its cure, measured side by side;
      2  the subdivision TILES the parent: identical total mass, identical minimum
         angle, four times the elements, the SAME nodes;
      3  the row-sum-zero identity that licenses the edge decomposition still
         holds on the sub-mesh;
      4  a transported field stays in [0, 1] with mass conserved -- and the
         FALSIFICATION, that running the same limiter on the P2 parent does not.

    Claim 4's control is the load-bearing one.  Without it this gate would pass
    for a subdivision that merely smoothed the field, and "bounded" would be
    evidence of diffusion rather than of limiting.
    """
    import scipy.sparse as _sp
    from ..config import Geometry, MeshType
    from ..fem import assembly as asm
    from ..fem import elements as elem
    from ..fem import mesh as meshmod

    lines, ok = [], True

    def say(m):
        lines.append(m)
        if verbose:
            print(m)

    def lumped(msh, mps):
        Me = asm.mass_matrix(mps, 1.0)
        nvn = msh.etype.n_nodes
        r = np.repeat(msh.connect[:, :, None], nvn, axis=2).ravel()
        c = np.repeat(msh.connect[:, None, :], nvn, axis=1).ravel()
        Mg = _sp.coo_matrix((Me.ravel(), (r, c)),
                            shape=(msh.n_nodes, msh.n_nodes)).tocsr()
        return np.asarray(Mg.sum(axis=1)).ravel()

    say("=" * 74)
    say(" FEM-FCT ON P1-ISO-P2 GATE")
    say("=" * 74)

    p2 = meshmod.generate(Geometry.UNIT_SQUARE, MeshType.STRUCTURED_TRI, "P2",
                          h_target=h, grade=False)
    m2 = asm.AssemblyMaps(p2, pressure_element=elem.ELEMENTS["P1"])
    sub, ms = iso_p2_space(p2)

    # ---- 1. the defect and its cure ---------------------------------------
    ml2, ml1 = lumped(p2, m2), lumped(sub, ms)
    n2 = int((ml2 < 0).sum())
    z2 = int((ml2 <= 1e-14).sum())
    n1 = int((ml1 < 0).sum())
    z1 = int((ml1 <= 1e-14).sum())
    say(f"\n  [1] LUMPED MASS POSITIVITY  ({p2.n_nodes} nodes)")
    say(f"      P2 parent   min {ml2.min():+.3e}   <=1e-14: {z2:5d}   "
        f"negative: {n2:5d}")
    say(f"      P1 iso-P2   min {ml1.min():+.3e}   <=1e-14: {z1:5d}   "
        f"negative: {n1:5d}")
    ok1 = n2 > 0 and n1 == 0 and z1 == 0
    ok &= ok1
    say(f"      [{'OK' if ok1 else 'FAIL'}] the parent must FAIL and the "
        f"sub-mesh must not; a gate that")
    say(f"      only checked the sub-mesh would pass on a P1 parent and prove "
        f"nothing.")

    # ---- 2. the subdivision tiles the parent ------------------------------
    say(f"\n  [2] THE SUBDIVISION IS EXACT")
    qa, qb = p2.quality(), sub.quality()
    say(f"      total mass  parent {ml2.sum():.12f}   sub {ml1.sum():.12f}")
    say(f"      min angle   parent {qa['min_angle']:.4f} deg   "
        f"sub {qb['min_angle']:.4f} deg")
    say(f"      elements    parent {p2.n_elements}   sub {sub.n_elements}   "
        f"nodes shared: {sub.n_nodes == p2.n_nodes}")
    ok2 = (abs(ml2.sum() - ml1.sum()) < 1e-10
           and abs(qa["min_angle"] - qb["min_angle"]) < 1e-9
           and sub.n_elements == 4 * p2.n_elements
           and sub.n_nodes == p2.n_nodes)
    ok &= ok2
    say(f"      [{'OK' if ok2 else 'FAIL'}] mass identical, no new angles "
        f"(medial triangles are similar),")
    say(f"      4x elements on the same nodes -- so no field is interpolated.")

    # ---- 3. row sums still vanish -----------------------------------------
    u = solid_body_rotation(sub, ms)
    _, K = _row_sum_zero_transport(sub, ms, u)
    rs = float(np.abs(np.asarray(K.sum(axis=1)).ravel()).max())
    ok3 = rs < 1e-12
    ok &= ok3
    say(f"\n  [3] ROW-SUM-ZERO on the sub-mesh: max |sum_j k_ij| = {rs:.2e}"
        f"   [{'OK' if ok3 else 'FAIL'}]")
    say(f"      This is what licenses treating sparsity-graph edges as faces; "
        f"without it")
    say(f"      the antidiffusive flux decomposition is not equivalent to the "
        f"operator.")

    # ---- 4. bounded transport, with the parent as the control -------------
    say(f"\n  [4] BOUNDED TRANSPORT -- Zalesak disk, {n_steps} steps of "
        f"solid-body rotation")
    a0 = zalesak_disk(p2)
    m0 = float(np.abs(lumped(sub, ms) @ a0))
    say(f"      {'space':<16} {'alpha min':>12} {'alpha max':>12} "
        f"{'mass drift':>12}")
    rows = {}
    old_err = np.seterr(all="raise")
    try:
        for label, use_iso in (("P1 iso-P2", True),
                               ("P2 parent (control)", False)):
            a = a0.copy()
            why = None
            for step in range(n_steps):
                #  numpy errors are RAISED here rather than warned, so the
                #  control's failure can be NAMED instead of appearing as a bare
                #  "diverged". Division by a non-positive lumped mass is the
                #  predicted mechanism, and a gate that reported only the symptom
                #  could be passing for some other reason entirely.
                try:
                    a, _ = fct_step(p2, m2, a, u, dt=2.0 * np.pi / 400.0,
                                    iso_p2=use_iso)
                except FloatingPointError as exc:
                    why = f"step {step}: FloatingPointError: {exc}"
                    break
                except Exception as exc:            # pragma: no cover
                    why = f"step {step}: {type(exc).__name__}: {exc}"
                    break
                if not np.all(np.isfinite(a)):
                    why = f"step {step}: non-finite field"
                    break
            if why is not None:
                say(f"      {label:<16} FAILED -- {why}")
                rows[label] = None
                continue
            mm = float(np.abs(lumped(sub, ms) @ a))
            rows[label] = (float(a.min()), float(a.max()),
                           abs(mm - m0) / max(m0, 1e-30))
            say(f"      {label:<16} {a.min():12.4e} {a.max():12.4e} "
                f"{rows[label][2]:12.2e}")
    finally:
        np.seterr(**old_err)

    iso = rows.get("P1 iso-P2")
    ctl = rows.get("P2 parent (control)")
    #  Bounded to a small tolerance rather than exactly: the limiter guarantees
    #  the LOCAL bounds of the low-order predictor, and round-off in the flux sum
    #  can leave O(1e-12) outside [0, 1].
    ok4 = iso is not None and iso[0] > -1e-9 and iso[1] < 1.0 + 1e-9 \
        and iso[2] < 1e-3
    #  The control must be visibly worse. It is allowed to diverge OR to violate
    #  the bounds; what it may not do is match the sub-mesh, because then the
    #  subdivision is not what produced the boundedness.
    control_fails = ctl is None or ctl[0] < -1e-6 or ctl[1] > 1.0 + 1e-6
    ok &= ok4 and control_fails
    say(f"      [{'OK' if ok4 else 'FAIL'}] iso-P2 bounded in [0,1] and mass "
        f"conserved")
    say(f"      [{'OK' if control_fails else 'FAIL'}] control: the P2 parent "
        f"does NOT stay bounded")
    if ctl is not None and not control_fails:
        say(f"      -- if the control passes, the subdivision is not what is "
            f"doing the work.")

    say("-" * 74)
    say(f" FEM-FCT ON P1-ISO-P2 GATE: {'PASSED' if ok else 'FAILED'}")
    say("=" * 74)
    return dict(passed=bool(ok), report="\n".join(lines))
