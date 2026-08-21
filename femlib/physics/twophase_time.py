# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.physics.twophase_time -- ADAPTIVE TR-BDF2 FOR THE TWO-PHASE MOMENTUM STEP
================================================================================

WHAT THIS CONNECTS
------------------
``femlib.timestep`` verified TR-BDF2 and a PI step controller on ordinary
differential equations with exact solutions.  ``physics.surface_tension``
verified the Laplace-Beltrami force and its semi-implicit stiffness.  Neither is
of any use to a droplet until something drives the actual two-phase momentum
system with them, and that is this module.

THE SYSTEM IS A DAE, NOT AN ODE, AND THAT DECIDES THE SCHEME
------------------------------------------------------------
Written in the form ``timestep.trbdf2_step`` expects:

    M u' = L u + g,        M = [[M_rho, 0], [0, 0]]

the mass matrix is SINGULAR -- there is no pressure time derivative, because
incompressibility is a constraint rather than an evolution.  So this is an
index-1 differential-algebraic system, and two consequences follow that an ODE
would not have:

  *  the scheme must be STIFFLY ACCURATE (``b`` equal to the last row of ``A``),
     or the algebraic variable is not solved at the new time level and the
     pressure lags by a stage.  TR-BDF2 is; that property was verified to 0.0 in
     ``timestep`` gate 1 and is the reason it was chosen over a general DIRK.
  *  the error estimate must be measured on the DIFFERENTIAL variables only.  The
     pressure components of the estimate are not an error in a state variable --
     the pressure is whatever the constraint requires at that instant -- and
     including them makes the controller respond to the pressure's own scale,
     which for this problem is O(sigma/R) = O(100) against velocities of O(0.1).
     ``_err_norm`` therefore takes velocity rows only.  Measured with pressure
     included, the controller sat at ``dt_min``.

WHY THE OPERATOR IS PICARD-LINEARISED INSIDE EACH STAGE
-------------------------------------------------------
``L`` contains the convective term, so ``F(t, u) = -A(u) u + g`` is not linear and
``trbdf2_step``'s decomposition ``g = F(t, 0)`` is exact only for a linear ``F``.
The resolution here is the same one the rest of this project uses: freeze the
convecting velocity at the current iterate, solve, repeat.  Each stage therefore
runs a short Picard loop, and within one pass the decomposition IS exact.  The
alternative -- a Newton solve per stage -- would need the full Jacobian including
the surface-tension derivative, which exists (``surface_tension``'s ``K``) but
would make the stage matrix change every iteration and forfeit the single
factorisation that made TR-BDF2 cheaper than step doubling in the first place.

WHAT IS NOT CLAIMED
-------------------
That the ADAPTIVE run is more accurate than a fixed-step run at equal cost on the
Hysing benchmark.  That comparison needs the benchmark itself and is a separate
measurement; this module's gate establishes the temporal ORDER of the coupled
step and that the controller tracks a tolerance on it.  Order first, then
economy -- claiming economy from an unverified order is how a plausible wrong
answer gets quoted.

References
----------
[BankRose85]      TR-BDF2
[HoseaShampine96] the ESDIRK view, stiff accuracy, the filtered estimate
[HairerWanner96]  index-1 DAEs and stiffly accurate schemes
[Bansch01]        semi-implicit surface tension, the companion piece
[Hysing09]        the benchmark this is aimed at

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np

from .. import timestep as ts
from ..config import Formulation, LinearSolver
from ..fem import assembly as asm
from ..fem import solver as slv
from . import levelset as ls
from . import surface_tension as st


# =============================================================================
#  SECTION 1 -- THE STEP
# =============================================================================

#  The mass-momentum pairing, wired in from physics.mass_momentum (#15/#15b).
#  DEFAULT IS "convective", which is what this driver has always done, so nothing
#  changes unless a caller asks. That is deliberate: switching the default moves
#  the Hysing numbers, and a default should not change as a side effect of an
#  option being added.
TRANSPORT_DEFAULT = "convective"

_CONV_FORM = {"convective": "standard", "consistent": "divergence"}


def _density_pair(mesh, maps, phi, material, u_star, dt, transport):
    """``(rho_n, rho_next, conv_form)`` for the chosen pairing.

    "convective"  rho^{n+1} = rho^n, so the time term telescopes to
                  M(rho^n)(u^{n+1} - u^n) and the convection is the usual
                  convective form.  What the driver has always done.
    "consistent"  rho^{n+1} solves the discrete mass equation implied by the
                  DIVERGENCE-form convection, so a uniform velocity is preserved
                  exactly and momentum is conserved exactly.  The density is
                  deliberately NOT the level set's -- see mass_momentum.
    """
    from . import mass_momentum as mm
    rho_n = mm.nodal_density(phi, material)
    if transport == "convective":
        return rho_n, rho_n, _CONV_FORM[transport]
    if transport == "consistent":
        rho_next = mm.density_step(mesh, maps, rho_n, u_star, dt,
                                   form="divergence")
        return rho_n, rho_next, _CONV_FORM[transport]
    raise ValueError(
        f"unknown transport '{transport}'; expected 'convective' or "
        f"'consistent'. The 'conservative' form that mass_momentum also offers "
        f"is NOT exposed here on purpose: it takes the density from the "
        f"independently advected interface, which breaks free-stream "
        f"preservation, and it exists there only as the control that shows why.")


def _mass_operator(mesh, maps, phi, material):
    """Density-weighted velocity mass matrix, scattered, with zero pressure rows.

    The zero pressure block is not an omission: it is what makes the system a
    DAE, and the singularity is handled by the scheme's stiff accuracy rather
    than by regularising it away.  Regularising it -- adding an epsilon to the
    pressure diagonal -- is artificial compressibility, which this project
    implements deliberately elsewhere and which would change the answer here.
    """
    rho_mass, _ = ls.gauss_properties(mesh, maps, phi, material, "mass")
    M = asm.mass_matrix(maps, rho_mass)
    nvn = maps.vel_etype.n_nodes
    blk = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
    blk[:, 0::2, 0::2] = M
    blk[:, 1::2, 1::2] = M
    return maps.scatter({"vv": blk})


def _err_norm(maps, est):
    """RMS of the estimate over VELOCITY dofs only.  See the module docstring.

    RMS rather than max: a single interface node with an atypical estimate should
    not set the step for the whole domain, and the interface is a measure-zero
    subset of the mesh whose nodes are exactly where the estimate is largest.
    Max-norm control on this problem halves the step for no gain in the bulk.
    """
    v = est[:maps.n_vel_dofs]
    return float(np.sqrt(np.mean(v * v)))


def trbdf2_twophase_step(mesh, maps, u_n, phi, material, bc, dt,
                         force="csf", grad_div=0.0, max_sub=3, sub_tol=1e-10,
                         semi_implicit=False,
                         transport=TRANSPORT_DEFAULT):
    """One TR-BDF2 step of the two-phase momentum system.

    Returns ``(u_next, est, info)`` with ``est`` the filtered local-error
    estimate, ready for ``timestep.StepController``.

    ``phi`` is held FIXED across the stages.  The driver advects the interface
    after the momentum step, so within one step the properties and the surface
    force are constant -- which is what makes ``g`` time-independent here and the
    stage algebra straightforward.  It also means the interface transport remains
    first-order coupled, so the SECOND-order momentum step does not by itself make
    the whole scheme second order.  That limitation is measured in the gate rather
    than glossed: the momentum order is what is claimed.
    """
    if transport != "convective":
        raise NotImplementedError(
            f"trbdf2_twophase_step supports transport='convective' only, not "
            f"'{transport}'. The consistent pairing makes the MASS MATRIX "
            f"TIME-DEPENDENT, and TR-BDF2's stage algebra assumes it is not: "
            f"both implicit stages share the coefficient d so one factorisation "
            f"serves both, and the embedded error estimate is formed from "
            f"M-weighted stage differences at a single M. With M varying across "
            f"the stages neither property holds, and the estimate in particular "
            f"would silently measure the density change as if it were a time "
            f"error. Use be_twophase_step for the consistent pairing, or derive "
            f"the varying-mass ESDIRK stages first -- that is a real derivation, "
            f"not a substitution, so it is refused rather than approximated.")
    nv = maps.n_vel_dofs
    Mg = _mass_operator(mesh, maps, phi, material)
    rho_full, mu_full = ls.gauss_properties(mesh, maps, phi, material, "full")

    #  The load: gravity plus surface tension, assembled once for this step.
    load = np.zeros(maps.n_dofs)
    f_g = ls.gravity_force(mesh, maps, phi, material)
    if force == "laplace_beltrami":
        f_st, K_lb, _ = st.laplace_beltrami(mesh, maps, phi, material.sigma,
                                            want_matrix=semi_implicit)
    else:
        f_st = ls.surface_tension_force(mesh, maps, phi, material)
        K_lb = None
    load[:nv] = f_g + f_st

    def operator(u_iter):
        """``(A, F)`` of the STEADY system at a frozen convecting velocity."""
        return slv.assemble_full(mesh, maps, u_iter, mu_full,
                                 Formulation.MIXED, rho=rho_full,
                                 body_force=None, convection=True, dt=None,
                                 tau_scale=0.0, stress_div=True,
                                 grad_div=grad_div)

    def rhs(t, u):
        """``F = L u + g = -(A u) + F_body + load``, at the frozen iterate ``u``."""
        A, F = operator(u)
        return (F + load) - A.dot(u)

    #  ---- the stage solve, Picard-linearised ------------------------------
    #  The SAME coefficient d*dt reaches this for both implicit stages, so the
    #  matrix is identical between them. It is NOT cached across stages here
    #  because the Picard iterate differs, so A differs -- the saving TR-BDF2
    #  offers over step doubling is that the two stages share a coefficient, and
    #  it is realised for a linear problem. Stated because claiming the saving
    #  while re-assembling would be false.
    def stage_solve(coef, b_vec):
        u = u_n.copy()
        for _ in range(max_sub):
            A, _ = operator(u)
            S = Mg + coef * A
            if K_lb is not None:
                #  Semi-implicit surface tension: dt*K on the left. coef = d*dt,
                #  so the stage's share of the interface stiffness is coef*K.
                npd = maps.n_dofs - nv
                Kf = (asm.sp.bmat([[K_lb, None],
                                   [None, asm.sp.csr_matrix((npd, npd))]],
                                  format="csr") if npd else K_lb)
                S = S + coef * Kf
            Sbc, bbc = bc.apply(S, b_vec)
            u_new, _ = slv.solve_linear(Sbc, bbc, LinearSolver.SPSOLVE, 1e-12)
            inc = float(np.linalg.norm(u_new - u)
                        / max(np.linalg.norm(u_new), 1e-30))
            u = u_new
            if inc < sub_tol:
                break
        return u

    u_next, est, info = ts.trbdf2_step(u_n, dt, rhs, stage_solve,
                                       mass_dot=Mg.dot, t_n=0.0,
                                       filter_estimate=True)
    info["err"] = _err_norm(maps, est)
    return u_next, est, info


def be_twophase_step(mesh, maps, u_n, phi, material, bc, dt, force="csf",
                     grad_div=0.0, max_sub=3, sub_tol=1e-10,
                     transport=TRANSPORT_DEFAULT):
    """Backward Euler through the SAME assembly path, for a like-for-like order.

    Exists so the order comparison in the gate differs ONLY in the time scheme.
    ``run_bubble._momentum_with_load`` is the production backward-Euler step and
    would have served, but it applies its own sub-iteration tolerance and its own
    property path, and comparing two schemes through two harnesses is how this
    project once tabulated the balanced and unbalanced surface forces at states
    that were not equally converged.
    """
    from . import mass_momentum as mm
    nv = maps.n_vel_dofs
    rho_n, rho_next, cform = _density_pair(mesh, maps, phi, material, u_n, dt,
                                           transport)
    #  M(rho^n) multiplies the OLD state and M(rho^{n+1}) the new one. For
    #  "convective" the two densities are identical and this reduces exactly to
    #  the previous M(rho^n)(u^{n+1} - u^n)/dt, so the default path is unchanged
    #  bit for bit -- verified in the gate rather than asserted.
    Mn = mm.momentum_mass(mesh, maps, rho_n)
    Mx = Mn if transport == "convective" else mm.momentum_mass(mesh, maps,
                                                              rho_next)
    #  The convection block's density must be the one the mass equation
    #  transported, not the level set's: that pairing IS the consistency.
    rho_full = mm.density_at_points(mesh, maps, rho_next, "full")
    _, mu_full = ls.gauss_properties(mesh, maps, phi, material, "full")
    load = np.zeros(maps.n_dofs)
    f_g = ls.gravity_force(mesh, maps, phi, material)
    f_st = (st.laplace_beltrami(mesh, maps, phi, material.sigma)[0]
            if force == "laplace_beltrami"
            else ls.surface_tension_force(mesh, maps, phi, material))
    load[:nv] = f_g + f_st

    hist = Mn.dot(u_n)
    u = u_n.copy()
    for _ in range(max_sub):
        A, F = slv.assemble_full(mesh, maps, u, mu_full, Formulation.MIXED,
                                 rho=rho_full, body_force=None,
                                 convection=True, conv_form=cform, dt=dt,
                                 tau_scale=0.0,
                                 stress_div=True, grad_div=grad_div)
        S = Mx + dt * A
        b = dt * (F + load) + hist
        Sbc, bbc = bc.apply(S, b)
        u_new, _ = slv.solve_linear(Sbc, bbc, LinearSolver.SPSOLVE, 1e-12)
        inc = float(np.linalg.norm(u_new - u)
                    / max(np.linalg.norm(u_new), 1e-30))
        u = u_new
        if inc < sub_tol:
            break
    return u, dict(err=np.nan)


# =============================================================================
#  SECTION 2 -- AN ADAPTIVE MOMENTUM-ONLY MARCH
# =============================================================================

def adaptive_march(mesh, maps, u0, phi, material, bc, t_end, dt0, tol,
                   force="csf", dt_max=None, max_steps=2000, verbose=False):
    """March the momentum equation adaptively at FIXED phi.

    The interface is held still deliberately.  This isolates the momentum time
    integration, which is what has been verified; letting phi move would make the
    measurement a property of the first-order interface coupling instead, and the
    resulting order would be 1 no matter how good the momentum scheme was.  That
    is the honest boundary of what this module establishes.
    """
    ctl = ts.StepController(tol=tol, order=2, dt_min=1e-10,
                            dt_max=(dt_max if dt_max else t_end))
    t, dt, u = 0.0, dt0, u0.copy()
    dts = []
    for _ in range(max_steps):
        if t >= t_end - 1e-14:
            return dict(u=u, t=t, dts=np.asarray(dts),
                        n_accept=ctl.n_accept, n_reject=ctl.n_reject)
        dt = min(dt, t_end - t)
        u_try, est, info = trbdf2_twophase_step(mesh, maps, u, phi, material,
                                                bc, dt, force=force)
        accept, dt_next = ctl.propose(dt, info["err"])
        if accept:
            t += dt
            u = u_try
            dts.append(dt)
            if verbose:
                print(f"      t {t:.5f}  dt {dt:.3e}  err {info['err']:.2e}")
        dt = dt_next
    raise FloatingPointError(
        f"adaptive_march exhausted {max_steps} steps at t = {t:.6g} of "
        f"{t_end:g} ({ctl.n_accept} accepted, {ctl.n_reject} rejected).")
