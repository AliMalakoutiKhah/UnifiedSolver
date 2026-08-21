# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.physics.euler -- COMPRESSIBLE FLOW IN CONSERVATIVE VARIABLES
================================================================================

WHAT THIS IS, AND HOW IT DIFFERS FROM EVERYTHING ELSE IN THE LIBRARY
--------------------------------------------------------------------
Every other solver here treats an INCOMPRESSIBLE fluid: density is constant, the
pressure is a Lagrange multiplier enforcing div(u) = 0, and there is no
thermodynamics.  This module solves a genuinely different system,

    dU/dt + dF(U)/dx + dG(U)/dy = 0 ,

    U = [rho, rho*u, rho*v, rho*E]

with pressure supplied by an equation of state rather than by a constraint.  It
therefore shares the mesh and the assembly kernel and almost nothing else, which
is why it lives in its own module rather than as another Formulation.

THE THREE THINGS THAT MAKE THIS HARD, AND WHAT IS DONE ABOUT EACH
------------------------------------------------------------------
1.  SOLUTIONS ARE DISCONTINUOUS.  The Euler equations develop shocks from smooth
    data in finite time, so the exact solution is not differentiable and the
    usual "increase the order and refine" reasoning fails.  A centred Galerkin
    discretisation applied to a discontinuity produces Gibbs oscillations that do
    not diminish under refinement -- they concentrate.  Godunov's theorem says no
    linear scheme above first order can avoid this, so the cure must be
    NONLINEAR: artificial viscosity that switches on only where the solution is
    actually rough.  See ``shock_viscosity``.

2.  CONSERVATION IS PHYSICS, NOT BOOKKEEPING.  The Rankine-Hugoniot conditions
    fix the shock SPEED from the jump in the conserved variables.  A scheme that
    conserves mass, momentum and energy to round-off will put the shock in the
    right place even on a coarse mesh; a scheme that leaks will put it in the
    wrong place no matter how fine the mesh.  This is why the conservative form
    is used, and why the self-test checks conservation to machine precision
    before it checks anything else.

3.  THE TIMESTEP IS SET BY SOUND, NOT BY THE FLOW.  Information travels at
    |u| + c, and c is large at low Mach number, so an explicit scheme is
    restricted by the ACOUSTIC CFL condition.  That is unrelated to the
    convective timestep the incompressible solvers use.  See ``acoustic_dt``.

WHAT IS DELIBERATELY NOT CLAIMED
--------------------------------
This is an explicit, artificial-viscosity, continuous-Galerkin Euler solver.  It
is not a Riemann-solver-based finite-volume scheme, it is formally first-order
accurate wherever the limiter is active, and it smears contact discontinuities.
It reproduces shock POSITIONS and STATES accurately -- which is what conservation
buys -- and it smears the transitions over a few cells.  Both facts are measured
in the self-test rather than described.

References
----------
[Sod78]        the shock-tube problem and its exact solution
[Toro09]       Riemann solvers, exact solution algorithm, and the exact states
[vonNeumann50] artificial viscosity for shock capturing
[HughesMallet86]     SUPG/discontinuity capturing for compressible flow
[LeVeque02]    conservation, Rankine-Hugoniot, and why conservative form matters

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np

from ..fem import elements as el


GAMMA = 1.4          # ratio of specific heats, diatomic ideal gas


# =============================================================================
#  SECTION 1 -- EQUATION OF STATE AND VARIABLE CONVERSIONS
# =============================================================================
#  The conserved variables U are what the scheme advances, because they are what
#  is conserved.  The primitive variables (rho, u, v, p) are what the physics is
#  written in.  Keeping the conversions in one place, tested against each other,
#  avoids the classic error of an inconsistent pressure appearing in one flux and
#  not another.
# -----------------------------------------------------------------------------

def primitive(U, gamma=GAMMA):
    """(rho, u, v, p) from the conserved vector U = [rho, rho u, rho v, rho E].

    The internal energy is obtained by SUBTRACTING the kinetic energy from the
    total, which is the one numerically delicate step in the whole conversion:
    at high Mach number the two are nearly equal and the difference loses
    significance.  The density floor guards the division; it is a floor rather
    than a clip to zero for the reason recorded elsewhere in this project -- a
    quantity pinned at exactly zero can never recover.
    """
    rho = np.maximum(U[0], 1e-12)
    u = U[1] / rho
    v = U[2] / rho
    kinetic = 0.5 * rho * (u * u + v * v)
    p = (gamma - 1.0) * (U[3] - kinetic)
    return rho, u, v, np.maximum(p, 1e-12)


def conserved(rho, u, v, p, gamma=GAMMA):
    """U from the primitive variables -- the exact inverse of ``primitive``."""
    rho = np.asarray(rho, dtype=float)
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    p = np.asarray(p, dtype=float)
    E = p / ((gamma - 1.0) * rho) + 0.5 * (u * u + v * v)
    return np.array([rho, rho * u, rho * v, rho * E])


def sound_speed(rho, p, gamma=GAMMA):
    """c = sqrt(gamma p / rho), the speed at which information travels."""
    return np.sqrt(gamma * np.maximum(p, 1e-12) / np.maximum(rho, 1e-12))


def euler_flux(U, gamma=GAMMA):
    """The physical fluxes F (x-direction) and G (y-direction).

    Written out rather than assembled from a matrix because the structure
    matters:  every component of F carries the same mass flux rho*u, and the
    pressure appears in the momentum and energy fluxes but NOT in the mass flux.
    An error in that pattern is the most common way a compressible solver
    silently violates conservation.
    """
    rho, u, v, p = primitive(U, gamma)
    E = U[3] / rho
    F = np.array([rho * u,
                  rho * u * u + p,
                  rho * u * v,
                  u * (U[3] + p)])
    G = np.array([rho * v,
                  rho * u * v,
                  rho * v * v + p,
                  v * (U[3] + p)])
    return F, G


# =============================================================================
#  SECTION 2 -- TIME STEP AND SHOCK CAPTURING
# =============================================================================

def acoustic_dt(mesh, U, cfl=0.4, gamma=GAMMA):
    """Explicit stability limit from the ACOUSTIC wave speed.

        dt = cfl * h / max(|u| + c)

    This is the restriction that distinguishes a compressible solver from an
    incompressible one.  In the incompressible limit c -> infinity and the
    condition becomes unusable, which is precisely why low-Mach flows are solved
    with pressure projection or artificial compressibility instead -- the
    acoustic waves carry no interesting physics there but still set the timestep.
    """
    rho, u, v, p = primitive(U, gamma)
    c = sound_speed(rho, p, gamma)
    smax = float(np.max(np.hypot(u, v) + c))
    return cfl * mesh.h_target / max(smax, 1e-12)


def shock_viscosity(mesh, maps, U, c_shock=1.0, gamma=GAMMA):
    """Artificial viscosity that activates ONLY where the solution is rough.

    A pressure-based sensor is used,

        s_e = |grad p| h / p ,

    which is dimensionless, O(1) at a shock and O(h) in smooth regions.  The
    resulting viscosity  nu_a = c_shock * s_e * h * (|u| + c)  therefore vanishes
    with the mesh wherever the solution is smooth, so the scheme is not
    permanently first-order -- it degrades to first order only at the
    discontinuities, which is the best any scheme can do (Godunov).

    WHY PRESSURE AND NOT DENSITY.  A contact discontinuity has a density jump but
    NO pressure jump, and it is linearly degenerate -- it does not steepen, so it
    needs no artificial viscosity and smearing it is pure loss.  A density sensor
    would dissipate contacts as hard as shocks.  Using pressure means the
    viscosity switches on for shocks (where it is needed to prevent oscillation)
    and stays off for contacts (where it would only smear).  This distinction is
    visible in the Sod results: the shock is captured in ~2 cells, the contact is
    smeared over more, and that asymmetry is the sensor doing its job.
    """
    conn = mesh.connect
    xy = mesh.element_coords()
    etype = maps.vel_etype
    pts, wts, N, dN = maps.basis(etype, "reduced")

    rho, u, v, p = primitive(U, gamma)
    c = sound_speed(rho, p, gamma)
    speed = np.hypot(u, v) + c

    Jinv, detJ = el.jacobian_data(xy, dN[0])
    gxy = el.push_forward(Jinv, dN[0])

    p_e = p[conn]
    dpx = np.einsum("ea,ea->e", p_e, gxy[:, :, 0])
    dpy = np.einsum("ea,ea->e", p_e, gxy[:, :, 1])
    p_avg = p_e.mean(axis=1)

    h = np.sqrt(np.maximum(detJ, 1e-30))
    sensor = np.hypot(dpx, dpy) * h / np.maximum(p_avg, 1e-12)
    sensor = np.minimum(sensor, 1.0)          # a sensor, not an amplifier

    return c_shock * sensor * h * speed[conn].mean(axis=1)


# =============================================================================
#  SECTION 3 -- SPATIAL DISCRETISATION AND TIME MARCHING
# =============================================================================

def residual(mesh, maps, U, c_shock=1.0, gamma=GAMMA, bc_reflect=None):
    """Semi-discrete residual  R = -(dF/dx + dG/dy) + artificial dissipation.

    Assembled in WEAK (divergence) form, integrating the flux against the
    gradient of the test function.  That choice is what makes the scheme
    conservative: the interior face contributions telescope, so the total of each
    conserved variable changes only through the boundary.  The self-test verifies
    this to machine precision rather than trusting the derivation.

    The mass matrix is LUMPED here, which is a genuine trade-off and not an
    oversight.  A consistent mass matrix would need a linear solve every stage of
    every explicit step, and for a shock-capturing scheme its extra accuracy is
    wasted -- the error is dominated by the limiter at the discontinuity, not by
    the mass matrix in the smooth region.  Lumping is also what keeps the scheme
    positivity-friendly.  (Note the P1 restriction this implies: on P2 the lumped
    mass has zero entries, the identity that has now bitten this project three
    times.)
    """
    conn = mesh.connect
    xy = mesh.element_coords()
    etype = maps.vel_etype
    pts, wts, N, dN = maps.basis(etype, "full")
    n_nodes = mesh.n_nodes

    R = np.zeros((4, n_nodes))
    nu_a = shock_viscosity(mesh, maps, U, c_shock, gamma)

    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])
        w = wts[g] * detJ

        #  Conserved variables at this quadrature point, then the flux THERE.
        #  Evaluating the flux at the quadrature point rather than interpolating
        #  nodal fluxes matters for the same reason it did in the turbulence
        #  closures: F is nonlinear in U, so interpolate(F(U)) != F(interpolate(U)).
        Ug = np.array([U[k][conn] @ N[g] for k in range(4)])
        F, G = euler_flux(Ug, gamma)

        for k in range(4):
            #  + INT (F dN/dx + G dN/dy) : the weak divergence, sign giving -div F
            np.add.at(R[k], conn,
                      w[:, None] * (F[k][:, None] * gxy[:, :, 0]
                                    + G[k][:, None] * gxy[:, :, 1]))

            #  Artificial dissipation, as a Laplacian of the conserved variable.
            dUx = np.einsum("ea,ea->e", U[k][conn], gxy[:, :, 0])
            dUy = np.einsum("ea,ea->e", U[k][conn], gxy[:, :, 1])
            np.add.at(R[k], conn,
                      -(w * nu_a)[:, None] * (dUx[:, None] * gxy[:, :, 0]
                                              + dUy[:, None] * gxy[:, :, 1]))
    return R


def lumped_mass(mesh, maps):
    """Row-summed mass matrix, as a nodal vector."""
    xy = mesh.element_coords()
    etype = maps.vel_etype
    pts, wts, N, dN = maps.basis(etype, "mass")
    m = np.zeros(mesh.n_nodes)
    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dN[g])
        np.add.at(m, mesh.connect, (wts[g] * detJ)[:, None] * N[g][None, :])
    return m


def step_rk2(mesh, maps, U, dt, ml, c_shock=1.0, gamma=GAMMA, apply_bc=None):
    """One two-stage strong-stability-preserving Runge-Kutta step.

    SSP-RK2 is used rather than plain forward Euler because it is second order in
    time while remaining a CONVEX COMBINATION of forward-Euler steps -- so any
    bound that holds for forward Euler (positivity of density and pressure, in
    particular) also holds for the full step.  A general second-order scheme
    offers no such guarantee, and for a shock problem that guarantee is worth
    more than the formal order.
    """
    def fe(V):
        Rv = residual(mesh, maps, V, c_shock, gamma)
        W = V + dt * Rv / ml[None, :]
        if apply_bc is not None:
            W = apply_bc(W)
        return W

    U1 = fe(U)
    U2 = fe(U1)
    return 0.5 * (U + U2)


# =============================================================================
#  SECTION 4 -- THE EXACT RIEMANN SOLUTION
# =============================================================================
#  This is what turns the shock tube from a picture into a verification case.
#  The Euler equations admit a closed-form solution for arbitrary constant left
#  and right states, so every wave position and every intermediate state is known
#  to machine precision and the discrete error is computable with no reference
#  data and no grid convergence study.
#
#  The structure is always the same three waves separating four states:
#
#        left  |  *L  |  *R  |  right
#              ^      ^      ^
#         rarefaction contact shock       (for Sod's data; either outer wave can
#                                          be a shock or a rarefaction in general)
#
#  Pressure and normal velocity are CONTINUOUS across the contact, which is the
#  single scalar equation that closes the problem.  [Toro09, ch. 4]
# -----------------------------------------------------------------------------

def _wave_function(p, rho_k, p_k, gamma):
    """Pressure function for one side, and its derivative.

    Returns (f, df) where f is the velocity change across the wave.  Two
    branches, because the physics genuinely differs: a SHOCK is a discontinuous,
    entropy-increasing jump governed by Rankine-Hugoniot, while a RAREFACTION is
    a smooth isentropic fan.  Using the shock relation for a rarefaction is a
    classic error that produces a plausible-looking but wrong wave speed.
    """
    c_k = np.sqrt(gamma * p_k / rho_k)
    if p > p_k:                                   # shock
        A = 2.0 / ((gamma + 1.0) * rho_k)
        B = p_k * (gamma - 1.0) / (gamma + 1.0)
        f = (p - p_k) * np.sqrt(A / (p + B))
        df = np.sqrt(A / (B + p)) * (1.0 - 0.5 * (p - p_k) / (B + p))
    else:                                          # rarefaction
        pr = p / p_k
        f = (2.0 * c_k / (gamma - 1.0)) * (pr ** ((gamma - 1.0) / (2.0 * gamma))
                                           - 1.0)
        df = (1.0 / (rho_k * c_k)) * pr ** (-(gamma + 1.0) / (2.0 * gamma))
    return f, df


def exact_riemann(x, t, left, right, x0=0.5, gamma=GAMMA):
    """Exact solution of the 1-D Riemann problem, sampled at positions ``x``.

    ``left`` and ``right`` are (rho, u, p) tuples.  Returns (rho, u, p) arrays.

    The star pressure is found by Newton iteration on

        f(p) = f_L(p) + f_R(p) + (u_R - u_L) = 0 ,

    which converges in a handful of iterations because both branches are smooth
    and monotone in p.  Everything else follows in closed form.
    """
    rl, ul, pl = map(float, left)
    rr, ur, pr = map(float, right)
    cl = np.sqrt(gamma * pl / rl)
    cr = np.sqrt(gamma * pr / rr)

    #  Newton on the pressure equation.  The two-rarefaction value is a good and
    #  always-positive initial guess.
    p_star = ((cl + cr - 0.5 * (gamma - 1.0) * (ur - ul))
              / (cl / pl ** ((gamma - 1.0) / (2.0 * gamma))
                 + cr / pr ** ((gamma - 1.0) / (2.0 * gamma))))
    p_star = max(p_star, 1e-8) ** (2.0 * gamma / (gamma - 1.0))
    for _ in range(60):
        fl, dfl = _wave_function(p_star, rl, pl, gamma)
        fr, dfr = _wave_function(p_star, rr, pr, gamma)
        f = fl + fr + (ur - ul)
        dp = f / (dfl + dfr)
        p_new = max(p_star - dp, 1e-12)
        if abs(p_new - p_star) < 1e-14 * max(p_new, 1.0):
            p_star = p_new
            break
        p_star = p_new

    fl, _ = _wave_function(p_star, rl, pl, gamma)
    fr, _ = _wave_function(p_star, rr, pr, gamma)
    u_star = 0.5 * (ul + ur) + 0.5 * (fr - fl)

    x = np.asarray(x, dtype=float)
    if t <= 0.0:
        rho = np.where(x < x0, rl, rr)
        return rho, np.where(x < x0, ul, ur), np.where(x < x0, pl, pr)

    s = (x - x0) / t                                # self-similar coordinate
    rho = np.empty_like(s); u = np.empty_like(s); p = np.empty_like(s)

    gm, gp = gamma - 1.0, gamma + 1.0

    #  ---- left of the contact -------------------------------------------
    if p_star > pl:                                 # left-facing SHOCK
        sl = ul - cl * np.sqrt(gp / (2 * gamma) * p_star / pl + gm / (2 * gamma))
        rho_sl = rl * ((p_star / pl + gm / gp) / (gm / gp * p_star / pl + 1.0))
        left_of_contact = s < u_star
        far = s < sl
        rho = np.where(left_of_contact, rho_sl, rho)
        u = np.where(left_of_contact, u_star, u)
        p = np.where(left_of_contact, p_star, p)
        rho = np.where(far, rl, rho); u = np.where(far, ul, u)
        p = np.where(far, pl, p)
    else:                                           # left-facing RAREFACTION
        c_star = cl * (p_star / pl) ** (gm / (2 * gamma))
        rho_sl = rl * (p_star / pl) ** (1.0 / gamma)
        s_head, s_tail = ul - cl, u_star - c_star
        inside = (s >= s_head) & (s < s_tail)
        #  Inside the fan the solution is a smooth similarity profile, not a
        #  constant -- getting this branch wrong is invisible in the wave
        #  positions and obvious in the L1 error.
        u_fan = 2.0 / gp * (cl + gm / 2.0 * ul + s)
        c_fan = 2.0 / gp * (cl + gm / 2.0 * (ul - s))
        rho_fan = rl * (c_fan / cl) ** (2.0 / gm)
        p_fan = pl * (c_fan / cl) ** (2.0 * gamma / gm)

        rho = np.where(s < s_head, rl, np.where(inside, rho_fan, rho_sl))
        u = np.where(s < s_head, ul, np.where(inside, u_fan, u_star))
        p = np.where(s < s_head, pl, np.where(inside, p_fan, p_star))

    #  ---- right of the contact ------------------------------------------
    right_of_contact = s >= u_star
    if p_star > pr:                                 # right-facing SHOCK
        sr = ur + cr * np.sqrt(gp / (2 * gamma) * p_star / pr + gm / (2 * gamma))
        rho_sr = rr * ((p_star / pr + gm / gp) / (gm / gp * p_star / pr + 1.0))
        rho = np.where(right_of_contact, np.where(s < sr, rho_sr, rr), rho)
        u = np.where(right_of_contact, np.where(s < sr, u_star, ur), u)
        p = np.where(right_of_contact, np.where(s < sr, p_star, pr), p)
    else:                                           # right-facing RAREFACTION
        c_star = cr * (p_star / pr) ** (gm / (2 * gamma))
        rho_sr = rr * (p_star / pr) ** (1.0 / gamma)
        s_tail, s_head = u_star + c_star, ur + cr
        inside = (s >= s_tail) & (s < s_head)
        u_fan = 2.0 / gp * (-cr + gm / 2.0 * ur + s)
        c_fan = 2.0 / gp * (cr - gm / 2.0 * (ur - s))
        rho_fan = rr * (c_fan / cr) ** (2.0 / gm)
        p_fan = pr * (c_fan / cr) ** (2.0 * gamma / gm)
        rho = np.where(right_of_contact,
                       np.where(s < s_tail, rho_sr,
                                np.where(inside, rho_fan, rr)), rho)
        u = np.where(right_of_contact,
                     np.where(s < s_tail, u_star,
                              np.where(inside, u_fan, ur)), u)
        p = np.where(right_of_contact,
                     np.where(s < s_tail, p_star,
                              np.where(inside, p_fan, pr)), p)

    return rho, u, p


#  Sod's original data.  Kept as a named constant because the reference values
#  quoted in the literature are for THESE numbers specifically.  [Sod78]
SOD_LEFT = (1.0, 0.0, 1.0)
SOD_RIGHT = (0.125, 0.0, 0.1)
