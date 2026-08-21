# -*- coding: utf-8 -*-
"""
================================================================================
 run_bubble.py -- HYSING RISING-BUBBLE BENCHMARK
================================================================================

    python run_bubble.py --laplace        # static-bubble Laplace pressure check
    python run_bubble.py --balanced      # balanced-force check + its control
    python run_bubble.py --tend 0.3       # short run: mass conservation + rise
    python run_bubble.py                  # full benchmark to T = 3

THE BENCHMARK  [Hysing09] test case 1
------------------------------------
    domain        1 x 2, no-slip top and bottom, FREE-SLIP sides
    bubble        radius 0.25 centred at (0.5, 0.5)
    heavy fluid   rho = 1000, mu = 10
    light bubble  rho =  100, mu =  1
    gravity       0.98 downward,  surface tension sigma = 24.5
    groups        Re = 35, Eo = 10   (on the HEAVY fluid, U_g = sqrt(g L), L = 0.5)

Published reference values, which is what makes this a benchmark rather than a
demonstration:

    minimum circularity      0.9012   at t ~ 1.9
    maximum rise velocity    0.2417   at t ~ 0.92
    centre of mass at t = 3  1.081

THE ORDER IN WHICH RESULTS ARE REPORTED, AND WHY
------------------------------------------------
Two checks come BEFORE any comparison with the published numbers, because both
have exact answers and neither needs reference data:

  1.  LAPLACE PRESSURE.  A static bubble in zero gravity must show a pressure
      jump of exactly sigma/R across its interface, and must not move.  This
      isolates the surface-tension implementation -- curvature, the normal, the
      delta function and the sign -- from everything else.  Arguing about the sign
      of kappa = -div(n) on paper is error-prone; measuring sigma/R is not.

  2.  MASS CONSERVATION.  Under a discretely divergence-free velocity the
      enclosed area is constant.  Any drift is numerical error, detectable without
      reference data at every step.

This is the lesson the turbulence phase taught, applied deliberately: a quantity
that merely looks plausible cannot distinguish a correct implementation from a
subtly wrong one, and the exact checks must gate the inexact ones.

SPURIOUS CURRENTS ARE REPORTED, NOT ASSUMED ABSENT
--------------------------------------------------
The continuum surface force model produces a small unphysical flow near the
interface, because the discrete kappa*delta*n is not exactly a pressure gradient
and nothing balances the residual.  It is a documented property of the method
[Brackbill92], scaling as sigma/mu.  The Laplace test measures it directly -- in
that configuration the exact velocity is ZERO, so whatever velocity appears IS
the spurious current.

AND THE ARTEFACT DOES NOT CONVERGE, WHICH IS THE POINT
------------------------------------------------------
Measured on converged static drops at eps = 0.5 h, the pressure jump converges
at about second order (2.78%, 1.61%, 0.96%, 0.51%, 0.31% for h = 0.05 down to
0.02) while the spurious current sits on a PLATEAU near 6e-03 across the same
2.5x refinement -- observed orders -0.44, +0.06, +0.75, -0.51, i.e. zero.  A
quantity that does not respond to refinement is not a resolution error, and no
amount of mesh buys it back; only a balanced-force discretisation does
(``--balanced``, and ``levelset.surface_tension_force(balanced=True)``).

That plateau was invisible until the test was made to run to a STEADY STATE.
With the old fixed five steps the current was still growing from rest, so each
mesh reported a different fraction of an unfinished transient and the refinement
"orders" came out as -2.02, +3.10, +8.91 -- noise from the harness, not the
method.

References
----------
[Hysing09]      the benchmark, its configuration and reference values
[Olsson05]      the conservative level set used for interface transport
[Brackbill92]   continuum surface force and its spurious currents
[Francois06]    the balanced-force algorithm and why the currents persist

Author: Ali Malakouti Khah
================================================================================
"""

import argparse
import sys
import time

import numpy as np

from femlib.fem import assembly as asm
from femlib.fem import elements as el
from femlib.fem import mesh as meshmod
from femlib.fem import solver as slv
from femlib.physics import levelset as ls
from femlib.physics import surface_tension as st
from femlib.config import Formulation, Geometry, LinearSolver, MeshType


#  Published reference values, Hysing test case 1.
BENCHMARK = {
    "circ_min": 0.9012, "circ_min_t": 1.9,
    "vrise_max": 0.2417, "vrise_max_t": 0.9215,
    "ycom_end": 1.081, "t_end": 3.0,
    "source": "Hysing09",
}


def bubble_material(eps):
    """Hysing case-1 properties, with the PHASE CONVENTION stated explicitly.

    ``initial_circle`` sets phi = 1 INSIDE the circle, and ``TwoPhase`` blends as

        rho(phi) = rho2 + (rho1 - rho2) phi        so  rho(1) = rho1

    Therefore phase 1 is the BUBBLE and phase 2 the surrounding fluid, and the
    assignment must be

        rho1 =  100  (bubble, LIGHT)      rho2 = 1000  (surroundings, HEAVY)
        mu1  =    1  (bubble)             mu2  =   10  (surroundings)

    Reversing this makes the bubble heavier than its surroundings, so it SINKS --
    which looks like a plausible physics result rather than a configuration error,
    and would be caught only by noticing the sign of the rise velocity.  The
    convention is therefore pinned here rather than left implicit.

    NOTE the clash with the usual notation: Hysing writes rho1 = 1000 for the
    HEAVY fluid, the opposite of the phi -> 1 convention used here.  The
    dimensionless groups are computed in the driver from the heavy-fluid values
    directly rather than through ``TwoPhase.eotvos``, whose docstring assumes
    rho1 is heavy.
    """
    return ls.TwoPhase(rho1=100.0, rho2=1000.0, mu1=1.0, mu2=10.0,
                       sigma=24.5, eps=eps, gravity=(0.0, -0.98))


def bubble_bcs(mesh, maps):
    """No-slip top and bottom; FREE-SLIP (no-penetration) on the side walls.

    Free-slip means u_normal = 0 with the tangential component FREE, so on a
    vertical wall only the x-velocity is constrained.  Imposing full no-slip on
    the sides instead would add spurious wall drag and retard the rise -- a small
    but systematic error against a benchmark quoted to four figures.
    """
    coords = mesh.coords
    tol = 1e-9
    x, y = coords[:, 0], coords[:, 1]
    g = mesh.geom

    on_bot = np.abs(y - g.y0) < tol
    on_top = np.abs(y - g.y1) < tol
    on_side = (np.abs(x - g.x0) < tol) | (np.abs(x - g.x1) < tol)

    dof_val = {}
    #  Sides first: constrain only u (x-component).
    for n in np.where(on_side)[0]:
        dof_val[2 * int(n)] = 0.0
    #  Top and bottom last, so they win at the corners: full no-slip.
    for n in np.where(on_bot | on_top)[0]:
        dof_val[2 * int(n)] = 0.0
        dof_val[2 * int(n) + 1] = 0.0

    dofs = np.array(sorted(dof_val), dtype=np.int64)
    vals = np.array([dof_val[int(d)] for d in dofs], dtype=float)
    return asm.DirichletBC(dofs, vals, maps.n_dofs)


def _element_fields(mesh, maps, phi, material):
    """Per-element density and viscosity from the level-set field."""
    return ls.element_properties(mesh, maps, phi, material)


# =============================================================================
#  THE LAPLACE PRESSURE TEST -- an exact check on surface tension
# =============================================================================

def laplace_test(h=0.025, radius=0.25, sigma=24.5, eps_factor=1.5,
                 dt=1e-3, tol_resid=1e-6, min_steps=5, max_steps=300,
                 balanced=False, exact_kappa=False, kappa_space="velocity",
                 u_zero=1e-10, march=False, trace=False, grad_div=0.0,
                 rho_ratio=None, force="csf", verbose=True):
    """Static bubble, zero gravity: the pressure jump must be exactly sigma/R.

    THE EXACT STATEMENT.  For a 2-D circular interface the Young-Laplace relation
    is  dp = sigma / R  (in 3-D it is 2 sigma / R; the 2-D form has a single
    principal curvature).  With sigma = 24.5 and R = 0.25 the jump is 98.0.

    WHAT THIS ISOLATES.  Curvature, the interface normal, the delta function and
    every sign in the surface-force assembly -- with no gravity, no buoyancy and
    no interface motion to confound it.  If this is wrong, nothing downstream can
    be trusted; if it is right, a benchmark discrepancy lies elsewhere.

    IT ALSO MEASURES THE SPURIOUS CURRENTS.  The exact velocity here is ZERO, so
    any velocity that appears is entirely numerical.  That makes this the cleanest
    possible measurement of the continuum-surface-force artefact, and it is
    reported rather than assumed small.

    Parameters
    ----------
    march : bool
        Reach the steady state by TIME-MARCHING instead of solving the steady
        equation.  Off by default: the exact answer is u = 0 for all time, so the
        fixed point is the target and marching to it only adds a timescale to get
        wrong -- which happened twice.  Kept because the per-step trace is what
        diagnosed that, and because a steady solve agreeing with a long march is a
        check worth being able to repeat.
    trace : bool
        Print the per-step history of max|u| and the residual.  Only meaningful
        with ``march``; it is how a plateau is told from a still-growing quantity
        without rerunning at several step counts.
    tol_resid : float
        Convergence bar on the steady-momentum residual, RELATIVE TO THE NORM OF
        THE DRIVING FORCE.  Normalising on the force rather than on the velocity
        is the point: the force is common to both discretisations and fixed in
        time, so it is the same physical bar regardless of how large the response
        is.  The old criterion normalised the change in max|u| by max|u| itself,
        which is a different bar per discretisation -- the balanced form's current
        is smaller and decays more slowly, so it demanded a smaller absolute
        change and ran 170/112/84/87 steps against the unbalanced 30/25/35/33.
        The two forms were compared at states that were not equally converged,
        and tabulated side by side as though they were.
    force : {"csf", "laplace_beltrami"}
        Which surface-force discretisation to test.  ``"csf"`` is the continuum
        surface force, with ``balanced``/``exact_kappa``/``kappa_space`` selecting
        among its variants.  ``"laplace_beltrami"`` integrates
        ``-sigma INT_Gamma t_i dN_a/ds`` over the reconstructed contour and
        computes no curvature at all, so those three options do not apply to it
        and are ignored rather than reinterpreted.
    """
    mesh = meshmod.generate(Geometry.BUBBLE_CHANNEL, MeshType.STRUCTURED_TRI,
                            "P2", h_target=h, grade=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
    eps = eps_factor * mesh.h_target

    #  Zero gravity: nothing drives the flow but surface tension, so the exact
    #  velocity is ZERO and anything that appears is entirely numerical.
    #
    #  ``rho_ratio`` makes the density jump configurable while keeping the exact
    #  answer unchanged -- the Young-Laplace jump sigma/R does not depend on the
    #  densities at all, and neither does u = 0.  That is what makes this test
    #  usable for the high-ratio regime: the reference value cannot drift with the
    #  parameter being swept.  Default None keeps the equal-density case
    #  bit-identical to every result already recorded.
    if rho_ratio is None:
        rho_in, rho_out = 1000.0, 1000.0
    else:
        rho_out = 1000.0
        rho_in = rho_out / float(rho_ratio)
    material = ls.TwoPhase(rho1=rho_in, rho2=rho_out, mu1=10.0, mu2=10.0,
                           sigma=sigma, eps=eps, gravity=(0.0, 0.0))

    g = mesh.geom
    cx, cy = 0.5 * (g.x0 + g.x1), 0.5 * (g.y0 + g.y1)
    phi = ls.initial_circle(mesh, cx, cy, radius, eps)
    bc = bubble_bcs(mesh, maps)

    if verbose:
        print("=" * 78)
        print("  LAPLACE PRESSURE TEST -- static bubble, zero gravity")
        print("=" * 78)
        print(f"  mesh {mesh.n_nodes} nodes, h = {mesh.h_target:.4f}, "
              f"eps = {eps:.4f}")
        print(f"  sigma = {sigma:g}, R = {radius:g}  ->  exact dp = sigma/R = "
              f"{sigma / radius:.4f}")
        print("-" * 78)

    u = np.zeros(maps.n_dofs)
    rho_e, mu_e = _element_fields(mesh, maps, phi, material)

    #  Surface tension is a precomputed load VECTOR, and here phi never changes,
    #  so it is assembled ONCE outside the loop rather than rebuilt every step.
    #  kappa = +1/R here, and the sign is worth the comment.  curvature()
    #  computes kappa = -div(n) with n = grad(phi)/|grad(phi)|, and
    #  initial_circle sets phi = 1 INSIDE the drop -- so phi increases inward, n
    #  points INWARD, div(n) = -1/R, and kappa = +1/R.  Assuming the outward
    #  normal instead gives -1/R, which measured dp = -97.89 against an exact
    #  +98.0: the right magnitude with the pressure lower inside the drop, which
    #  is the classic way this sign hides.  The spurious-current result is
    #  unaffected either way -- the balance property is about the force being a
    #  gradient, not about which way it points.
    kap = (1.0 / radius) if exact_kappa else None
    #  LAPLACE-BELTRAMI IS MEASURED THROUGH THIS SAME HARNESS, deliberately.
    #  It could have had its own static-drop solver -- it needs a mesh, a phi and
    #  a steady Stokes solve, all of which are twenty lines. That would have put
    #  the CSF numbers and the Laplace-Beltrami numbers in two places with two
    #  convergence criteria, which is the failure this file already documents: the
    #  balanced and unbalanced forms were once tabulated side by side at states
    #  that were not equally converged. One harness, one criterion, one place for
    #  the number to live.
    #
    #  Note what is NOT shared: `exact_kappa` and `kappa_space` are meaningless
    #  here, because no curvature is computed at all. They are ignored rather than
    #  silently reinterpreted, and `lb_matrix` below is the only extra output.
    lb_info = None
    if force == "laplace_beltrami":
        f_st, _, lb_info = st.laplace_beltrami(mesh, maps, phi, sigma)
    elif force == "csf":
        f_st = ls.surface_tension_force(mesh, maps, phi, material,
                                        balanced=balanced, kappa_field=kap,
                                        kappa_space=kappa_space)
    else:
        raise ValueError(
            f"unknown force {force!r}; expected 'csf' or 'laplace_beltrami'")

    #  SOLVE THE STEADY EQUATION, DO NOT MARCH TO IT.  The exact answer here is
    #  u = 0 for all time, so the target is the fixed point and the transient is
    #  overhead -- overhead that produced two wrong measurements.  See
    #  ``_steady_with_load``: the spurious current relaxes on the DOMAIN viscous
    #  time rho L^2/mu = 16.8 s, not the interface band's rho eps^2/mu = 0.04 s,
    #  and the old 300-step cap at dt = 1e-3 reached 1.8% of it while reporting a
    #  converged "plateau".  The transient path is kept behind ``march`` because
    #  its step-by-step trace is what diagnosed this, and a claim that the steady
    #  solve agrees with a long march is worth being able to re-check.
    f_scale = float(np.linalg.norm(f_st[bc.free[:maps.n_vel_dofs]]))
    f_scale = max(f_scale, 1e-30)

    #  The timescale a marching run has to outrun.  Momentum diffuses at
    #  nu = mu/rho, so a disturbance spanning the domain's short dimension relaxes
    #  in rho L^2/mu.  Reported whenever the march falls short of it.
    L_dom = min(g.x1 - g.x0, g.y1 - g.y0)
    t_visc = material.rho1 * L_dom ** 2 / material.mu1

    hist = []
    if march:
        steps, steady = 0, False
        resid_rel, u_now = np.inf, 0.0
        for steps in range(1, max_steps + 1):
            u, info = _momentum_with_load(mesh, maps, u, mu_e, rho_e, bc, dt,
                                          f_st, phi=phi, material=material,
                                          grad_div=grad_div)
            uu = u[:maps.n_vel_dofs]
            u_now = float(np.hypot(uu[0::2], uu[1::2]).max())
            resid_rel = info["resid"] / f_scale
            hist.append((u_now, resid_rel))
            #  The ABSOLUTE floor stays.  When the force is balanced exactly the
            #  velocity sits at round-off (3.3e-14), where a RELATIVE test on any
            #  quantity is unmeetable because the values jitter: that case ran all
            #  300 steps and reported NOT STEADY while being the most converged
            #  result in the whole study.  A velocity four orders below the linear
            #  solver's tolerance is zero, and saying otherwise inverts the verdict
            #  on the one exact result here.
            if steps >= min_steps and (u_now <= u_zero
                                       or resid_rel <= tol_resid):
                steady = True
                break
        if not steady and verbose:
            #  REPORT WHICH LIMIT STOPPED THE LOOP, IN UNITS OF THE PHYSICS.  A
            #  criterion is only as good as the budget it may run in, and the step
            #  count alone does not reveal that -- "300 steps" sounds generous.
            t_run = steps * dt
            print(f"  NOT STEADY after {steps} steps: the steady-momentum "
                  f"residual was still {resid_rel:.2e} of the driving force "
                  f"(target {tol_resid:.0e}), so the value below is a LOWER "
                  f"BOUND, not the artefact's size.")
            print(f"    ran to t = {t_run:.3g}, which is {t_run / t_visc:.2%} of "
                  f"the domain viscous time rho L^2/mu = {t_visc:.3g}")
            if t_run < t_visc:
                print(f"    the budget, not the criterion, is the binding limit: "
                      f"needs dt ~ {t_visc / max_steps:.3g} at this step cap, "
                      f"or more steps")
    else:
        u, info = _steady_with_load(mesh, maps, mu_e, rho_e, bc, f_st,
                                    phi=phi, material=material,
                                    grad_div=grad_div)
        uu = u[:maps.n_vel_dofs]
        u_now = float(np.hypot(uu[0::2], uu[1::2]).max())
        resid_rel = info["resid"] / f_scale
        steps = int(info["sub"])
        #  A steady solve either converged or it did not; there is no transient
        #  left to be partway through.  The same absolute floor applies for the
        #  exact case, where the residual is round-off and relative tests jitter.
        steady = bool(u_now <= u_zero or resid_rel <= tol_resid)
        if not steady and verbose:
            print(f"  STEADY SOLVE NOT CONVERGED: residual {resid_rel:.2e} of "
                  f"the driving force after {steps} Picard passes (target "
                  f"{tol_resid:.0e})")

    #  Pressure jump: mean pressure well inside the bubble minus well outside.
    p = u[maps.n_vel_dofs:]
    coords = mesh.coords
    r = np.hypot(coords[:, 0] - cx, coords[:, 1] - cy)
    npn = maps.n_p_nodes
    r_p = r[:npn]
    inside = r_p < 0.55 * radius
    outside = (r_p > 1.7 * radius) & (r_p < 3.0 * radius)
    if not inside.any() or not outside.any():
        if verbose:
            print("  mesh too coarse to sample inside and outside")
        return dict(passed=False, reason="mesh too coarse to sample")

    dp = float(p[inside].mean() - p[outside].mean())
    exact = sigma / radius
    rel = abs(dp - exact) / exact

    #  Spurious currents: the exact velocity is zero, so this IS the artefact.
    uu = u[:maps.n_vel_dofs]
    u_mag = np.hypot(uu[0::2], uu[1::2])
    #  Non-dimensionalise on the capillary velocity sigma/mu, the natural scale.
    u_cap = sigma / material.mu1
    #  Steadiness is part of the verdict.  A pressure jump measured mid-transient
    #  can be right by accident, and the spurious current certainly is not.
    ok = rel < 0.10

    if verbose:
        print(f"  measured dp = {dp:.4f}   exact sigma/R = {exact:.4f}   "
              f"rel err {rel:.2%}   [{'OK' if ok else 'FAIL'}]")
        if march:
            print(f"  reached steady state in {steps} steps"
                  if steady else f"  STOPPED at {steps} steps, not steady")
        else:
            print(f"  steady solve, {steps} Picard passes"
                  + ("" if steady else "  (NOT CONVERGED)"))
        print(f"    steady-momentum residual = {resid_rel:.2e} of the driving "
              f"force  (target {tol_resid:.0e})")
        print(f"  spurious current  max |u| = {u_mag.max():.4e}")
        print(f"    as a fraction of the capillary velocity sigma/mu = "
              f"{u_cap:.3g}: {u_mag.max() / u_cap:.2e}")
        print(f"    (exact answer here is u = 0, so this is entirely numerical)")
        if trace:
            #  The per-step history, so a plateau can be told from a still-
            #  developing quantity WITHOUT rerunning at several step counts.
            print("  " + "-" * 60)
            print(f"  {'step':>5}  {'max|u|':>12}  {'resid/force':>12}")
            for i, (um, rr) in enumerate(hist, start=1):
                print(f"  {i:>5}  {um:>12.4e}  {rr:>12.4e}")
        print("-" * 78)
        print(f"  >>> LAPLACE TEST {'PASSED' if ok else 'FAILED'} <<<")
        print("=" * 78)
    #  Returns the MEASUREMENTS, not just a verdict: the spurious current is the
    #  quantity a balanced-force discretisation exists to reduce, so it has to be
    #  comparable across meshes.  A bool cannot support a refinement study.
    return dict(passed=bool(ok and steady), dp=dp, dp_exact=exact, dp_rel=rel,
                u_max=float(u_mag.max()), u_cap=float(u_cap),
                u_rel=float(u_mag.max() / u_cap), h=float(mesh.h_target),
                eps=float(eps), n_nodes=int(mesh.n_nodes),
                steps=int(steps), steady=bool(steady),
                resid=float(resid_rel), history=hist,
                force=force, lb_info=lb_info)


def balanced_force_test(h=0.04, eps_factor=0.5, kappa_space="velocity",
                        verbose=True):
    """The balanced-force property, as an EXACT check with a control.

    WHAT IS BEING CLAIMED.  A static drop has the exact solution u = 0 with
    p = sigma kappa phi, because the pressure gradient IS the surface force.  A
    discretisation reproduces u = 0 exactly only if the assembled force is the
    discrete gradient of a pressure the pressure space can represent.  Taking the
    gradient of phi in the VELOCITY space breaks that for Taylor-Hood -- the
    implied pressure is P2 and the space is P1 -- and the unbalanced remainder is
    what drives spurious currents [Brackbill92, Francois06].

    WHY THE CURVATURE IS SET TO ITS EXACT VALUE.  Two independent errors produce
    a spurious current: the force imbalance and the curvature error.  Fixing
    kappa = 1/R removes the second, so what remains measures the first ALONE.
    That is what makes this an exact test with a round-off answer rather than a
    comparison of two small numbers.

    THE CONTROL IS THE POINT.  The same exact curvature through the unbalanced
    force must still produce a LARGE current.  Without that line, a bug that
    zeroed the force entirely would pass: u = 0 for the wrong reason.  The
    pressure jump is checked in both, which is what rules that out -- a zeroed
    force gives no Laplace jump at all.

    Measured, h = 0.04:  balanced 2.5e-14, unbalanced 2.3e-03, an 11-order
    separation, with dp within 0.11% of sigma/R in BOTH.
    """
    if verbose:
        print("=" * 78)
        print("  BALANCED-FORCE SURFACE TENSION -- exact curvature, static drop")
        print("=" * 78)
        print("  Exact answer: u = 0 identically, dp = sigma/R = 98.0")
        print(f"  {'force':>10} {'steps':>6} {'dp':>9} {'dp err':>8} "
              f"{'max|u|':>11}")

    out = {}
    for bal in (True, False):
        r = laplace_test(h=h, eps_factor=eps_factor, balanced=bal,
                         exact_kappa=True, kappa_space=kappa_space,
                         verbose=False)
        out["balanced" if bal else "unbalanced"] = r
        if verbose:
            print(f"  {'balanced' if bal else 'unbalanced':>10} "
                  f"{r['steps']:6d} {r['dp']:9.4f} {r['dp_rel']:8.2%} "
                  f"{r['u_max']:11.4e}")

    b, u = out["balanced"], out["unbalanced"]
    #  Round-off, not merely "small": four orders below the linear-solver
    #  tolerance.  Anything larger means the force is not a discrete gradient.
    zero_ok = b["u_max"] < 1e-10
    #  The control: the unbalanced form must still be visibly wrong, or this
    #  test cannot tell a balanced force from no force.
    control_ok = u["u_max"] > 1e-4
    #  And both must still produce the Laplace jump, which is what proves the
    #  balanced force is BALANCED rather than absent.
    dp_ok = b["dp_rel"] < 0.02 and u["dp_rel"] < 0.02
    ok = zero_ok and control_ok and dp_ok

    if verbose:
        print("-" * 78)
        print(f"    balanced current at round-off (< 1e-10)      "
              f"{'OK' if zero_ok else 'FAIL'}")
        print(f"    control: unbalanced still large (> 1e-4)     "
              f"{'OK' if control_ok else 'FAIL'}")
        print(f"    both reproduce sigma/R within 2%             "
              f"{'OK' if dp_ok else 'FAIL'}")
        print(f"    separation: {u['u_max'] / max(b['u_max'], 1e-300):.1e}x")
        print("-" * 78)
        print(f"  >>> BALANCED-FORCE TEST {'PASSED' if ok else 'FAILED'} <<<")
        print("=" * 78)
    return dict(passed=bool(ok), balanced=b, unbalanced=u)


def _steady_with_load(mesh, maps, mu_e, rho_e, bc, load, max_sub=12, tol=None,
                      phi=None, material=None, grad_div=0.0):
    """Solve the STEADY momentum equation with a precomputed load vector.

    WHY THIS EXISTS RATHER THAN MARCHING TO IT.  The static-drop test wants the
    fixed point -- the exact answer is u = 0 for all time -- so time accuracy is
    irrelevant and the transient is pure overhead.  Marching there was also
    quietly wrong twice: the spurious current relaxes on the DOMAIN viscous time
    rho L^2/mu = 16.8 s, not the interface band's rho eps^2/mu = 0.04 s, and at
    dt = 1e-3 the 300-step cap reached 1.8% of it.  Even 400 steps at dt = 0.05
    (t = 20 > 16.8) had not converged: residuals 6.1e-05 and 1.0e-05, with the
    currents still climbing past the values previously tabulated as converged
    (1.03e-02 and 1.20e-02 against 6.46e-03 and 9.34e-03).

    Solving the steady system removes the entire question.  There is no timescale
    to outrun, no step budget to get wrong, and no criterion whose normalisation
    differs between the two force discretisations -- the residual of the equation
    being solved is the only thing left to report.

    The iteration is Picard on the convective term, which is nearly linear here:
    the exact velocity is zero and the computed one is O(1e-02), so convection is
    a small correction and this converges in a few passes.  It is kept rather than
    dropped so the operator matches the transient solver's exactly.
    """
    gp = phi is not None and material is not None
    if gp:
        rho_full, mu_full = ls.gauss_properties(mesh, maps, phi, material,
                                                "full")
    else:
        rho_full, mu_full = rho_e, mu_e

    load_full = np.zeros(maps.n_dofs)
    load_full[:maps.n_vel_dofs] = load

    #  THE PICARD TOLERANCE IS DERIVED FROM THE SOLVER'S ROUND-OFF FLOOR, NOT
    #  CHOSEN.  A direct sparse solve cannot resolve an increment below about
    #  cond(A) * machine-eps, and MEASURED on this problem (h = 0.025, balanced,
    #  exact curvature) the increment stops descending after pass 2 and then
    #  jitters between 2.2e-11 and 4.0e-10 with no trend -- that IS the floor.  A
    #  tolerance below it can never be met, so the loop silently runs to max_sub
    #  every time and reports 12 passes for an answer converged at pass 2.
    #
    #  The sqrt(n_dofs) * eps estimate gives 2.3e-12, which is 100x BELOW the
    #  measured floor and therefore still unmeetable -- writing it down and
    #  stopping there would have looked like a derivation while changing nothing.
    #  The gap is the condition number, which the estimate omits: this saddle-point
    #  system is stiff (viscosity 10, a 1e+03 pressure scale, and the
    #  incompressibility constraint), so cond(A) ~ 1e+06 is unremarkable and
    #  1e+06 * 2.2e-16 ~ 2e-10 lands on what is observed.  The coefficient is
    #  therefore fixed to the MEASUREMENT, with sqrt(n_dofs) kept only to track
    #  growth with problem size, and a 10x margin above the observed jitter so a
    #  mesh with a slightly worse condition number still exits.
    if tol is None:
        tol = 1e4 * np.sqrt(maps.n_dofs) * np.finfo(float).eps

    u = np.zeros(maps.n_dofs)
    nv = maps.n_vel_dofs
    inc = np.inf
    for sub in range(1, max_sub + 1):
        #  dt=None and no mass term: this is the steady operator.  tau_scale=0
        #  matches the transient path, which also runs unstabilised here -- the
        #  cell Reynolds number is ~0 when the velocity is a numerical artefact.
        A, F = slv.assemble_full(mesh, maps, u, mu_full, Formulation.MIXED,
                                 rho=rho_full, body_force=None, convection=True,
                                 dt=None, tau_scale=0.0, stress_div=True,
                                 grad_div=grad_div)
        F = F + load_full
        Abc, Fbc = bc.apply(A, F)
        u_new, _ = slv.solve_linear(Abc, Fbc, LinearSolver.SPSOLVE, 1e-12)

        #  THE INCREMENT IS MEASURED WITH THE PRESSURE'S CONSTANT MODE REMOVED,
        #  AND WITHOUT THAT THIS LOOP CANNOT CONVERGE.  There is no pressure
        #  Dirichlet condition anywhere in this test -- the walls constrain
        #  velocity only -- so the pressure is determined just up to an additive
        #  constant, and spsolve pins that constant arbitrarily on each pass.
        #  MEASURED: |p| jumped between 1.0e+03 and 4.4e+04 with p_mean swinging
        #  -1215 to -1.0, so a whole-vector increment read 1.0e+00, 1.0e+01,
        #  1.3e+01, 3.2e+00, ... -- oscillating at O(1) and never converging --
        #  while max|u| was already correct to seven digits by pass 3 and the
        #  velocity increment fell 1.8e-01 to 2.1e-11.  The loop was reporting a
        #  NULL MODE as a convergence failure.  Subtracting the mean makes the
        #  pressure increment fall 9.5e+02 to 6.4e-09 monotonically.
        du = np.linalg.norm(u_new[:nv] - u[:nv])
        dp = np.linalg.norm((u_new[nv:] - u_new[nv:].mean())
                            - (u[nv:] - u[nv:].mean()))
        scale = max(np.linalg.norm(u_new[:nv]),
                    np.linalg.norm(u_new[nv:] - u_new[nv:].mean()), 1e-30)
        inc = float((du + dp) / scale)
        u = u_new
        if inc < tol and sub >= 2:
            break

    #  The residual of the STEADY equation, reported so "converged" is a
    #  measurement rather than a claim about the iteration count.  Momentum rows
    #  only: the continuity rows sit at the linear solver's tolerance regardless.
    #  SAME operator that produced u, grad_div included.  Measuring the residual
    #  of a DIFFERENT equation from the one solved would make "converged" a claim
    #  about the wrong system -- the drift assemble_full's docstring exists to
    #  prevent.
    A, F = slv.assemble_full(mesh, maps, u, mu_full, Formulation.MIXED,
                             rho=rho_full, body_force=None, convection=True,
                             dt=None, tau_scale=0.0, stress_div=True,
                             grad_div=grad_div)
    nv = maps.n_vel_dofs
    r = (A.dot(u) - (F + load_full))[:nv]
    resid = float(np.linalg.norm(r[bc.free[:nv]]))
    return u, dict(sub=sub, inc=inc, resid=resid)


def _momentum_with_load(mesh, maps, u_n, mu_e, rho_e, bc, dt, load,
                        max_sub=4, tol=1e-9, phi=None, material=None,
                        grad_div=0.0, transport="convective"):
    """Backward-Euler momentum step with a precomputed load VECTOR.

    ``transient_momentum_step`` takes a body force as a constant or callable, but
    surface tension and the level-set gravity term are already assembled vectors.
    This wrapper adds them to the right-hand side directly, keeping the history
    term fixed across sub-iterations -- the property that makes this a time
    integrator rather than pseudo-transient continuation.

    PROPERTIES AT QUADRATURE POINTS.  When ``phi`` and ``material`` are supplied,
    density and viscosity are evaluated at every quadrature point instead of being
    averaged to one value per element.  Across a two-phase interface that matters:
    rho and mu jump by 10x inside the elements the interface cuts through, and
    measured on the benchmark mesh the element-averaged operators differ from the
    properly integrated ones by up to 19% (mass) and 21% (stress) in those
    elements.  See ``levelset.gauss_properties`` for why this is a quadrature-
    accuracy gain and NOT the interpolate/evaluate distinction -- the property
    blend is linear, so that argument would be wrong here.

    Note the two DIFFERENT quadrature rules: the mass matrix integrates on the
    "mass" rule and the viscous/convective operators on the "full" rule, which for
    P2 triangles have 6 and 7 points.  The arrays are therefore built separately;
    passing one where the other belongs now raises rather than silently reading
    the wrong column.
    """
    #  THE MASS-MOMENTUM PAIRING (#15 / #15b).  "convective" is the historical
    #  default and reproduces this routine exactly as it was; "consistent" advances
    #  the density by the discrete mass equation the DIVERGENCE-form convection
    #  implies, which makes momentum conservation exact.  On this benchmark the
    #  convective form's convection block has a column-sum defect of 0.596
    #  relative at the 1000:1 density ratio -- it creates 60% of its own scale as
    #  spurious momentum -- so the pairing is a plausible contributor to the
    #  benchmark gaps and is exposed here so that can be measured rather than
    #  argued.
    gp = phi is not None and material is not None
    if gp:
        rho_mass, _ = ls.gauss_properties(mesh, maps, phi, material, "mass")
        rho_full, mu_full = ls.gauss_properties(mesh, maps, phi, material,
                                                "full")
    else:
        rho_mass, rho_full, mu_full = rho_e, rho_e, mu_e

    conv_form = "standard"
    Mg_new = None
    if transport == "consistent":
        if not gp:
            raise ValueError(
                "transport='consistent' needs phi and material: the pairing is "
                "defined by advancing the DENSITY with the momentum operator's "
                "own mass equation, and without phi there is no density field to "
                "advance.")
        from femlib.physics import mass_momentum as mm
        rho_n_nodal = mm.nodal_density(phi, material)
        rho_next = mm.density_step(mesh, maps, rho_n_nodal, u_n, dt,
                                   form="divergence")
        rho_mass = mm.density_at_points(mesh, maps, rho_next, "mass")
        rho_full = mm.density_at_points(mesh, maps, rho_next, "full")
        conv_form = "divergence"
        Mg_new = mm.momentum_mass(mesh, maps, rho_next)
    elif transport != "convective":
        raise ValueError(
            f"unknown transport '{transport}'; expected 'convective' or "
            f"'consistent'")

    nvn = maps.vel_etype.n_nodes
    #  The history mass matrix uses rho^n; for the consistent pairing the LEFT
    #  side uses rho^{n+1}, which is the whole difference between the two forms.
    rho_hist = (ls.gauss_properties(mesh, maps, phi, material, "mass")[0]
                if transport == "consistent" else rho_mass)
    M = asm.mass_matrix(maps, rho_hist)
    M_vv = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
    M_vv[:, 0::2, 0::2] = M
    M_vv[:, 1::2, 1::2] = M
    Mg = maps.scatter({"vv": M_vv})
    Mg_lhs = Mg if Mg_new is None else Mg_new

    rhs_hist = Mg.dot(u_n) / dt
    load_full = np.zeros(maps.n_dofs)
    load_full[:maps.n_vel_dofs] = load

    u = u_n.copy()
    inc = np.inf
    for sub in range(1, max_sub + 1):
        A, F = slv.assemble_full(mesh, maps, u, mu_full, Formulation.MIXED,
                                 rho=rho_full, body_force=None, convection=True,
                                 conv_form=conv_form,
                                 dt=dt, tau_scale=0.0, stress_div=True,
                                 grad_div=grad_div)
        A = A + Mg_lhs / dt
        F = F + rhs_hist + load_full
        Abc, Fbc = bc.apply(A, F)
        u_new, _ = slv.solve_linear(Abc, Fbc, LinearSolver.SPSOLVE, 1e-12)
        inc = float(np.linalg.norm(u_new - u)
                    / max(np.linalg.norm(u_new), 1e-30))
        u = u_new
        if inc < tol and sub >= 2:
            break

    #  THE STEADY-STATE RESIDUAL, AND WHY IT COSTS NO EXTRA ASSEMBLY.
    #  This step solved   (A + M/dt) u = F + M u_n/dt + load,  so rearranging,
    #
    #      A u - (F + load)  =  -M (u - u_n) / dt
    #
    #  and the left-hand side is precisely the residual of the STEADY momentum
    #  equation A u = F + load.  So the mass-weighted velocity change IS the
    #  steady residual; measuring convergence needs no second assembly and no
    #  second solve.  (Exact to the sub-iteration tolerance, which is where the
    #  final u stops satisfying the last-assembled A.)
    #
    #  Only the MOMENTUM rows carry information.  The continuity rows are driven
    #  to the linear-solver tolerance at every step, steady or not, so including
    #  them would add a constant and mix units with it.
    nv = maps.n_vel_dofs
    r_mom = Mg.dot(u - u_n)[:nv] / dt
    resid = float(np.linalg.norm(r_mom[bc.free[:nv]]))
    return u, dict(sub=sub, inc=inc, resid=resid)


# =============================================================================
#  THE BENCHMARK RUN
# =============================================================================

def run_bubble(h=0.025, dt=0.005, t_end=3.0, eps_factor=0.5,
               reinit_every=1, reinit_steps=2, verbose=True,
               report_every=0.25, transport="convective"):
    """March the rising bubble and report the benchmark quantities.

    ONE STEP, in order:
      1.  momentum with the CURRENT phi (properties, gravity, surface tension)
      2.  advect phi with the NEW velocity
      3.  reinitialise to restore the interface profile

    The coupling is first-order, matching the backward-Euler momentum step, so
    nothing is gained by a more elaborate ordering at this time accuracy.

    Mass conservation is accumulated throughout and reported BEFORE the benchmark
    comparison, because it is the exact check and the comparison is not.
    """
    mesh = meshmod.generate(Geometry.BUBBLE_CHANNEL, MeshType.STRUCTURED_TRI,
                            "P2", h_target=h, grade=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
    eps = eps_factor * mesh.h_target
    material = bubble_material(eps)

    radius = 0.25
    phi = ls.initial_circle(mesh, 0.5, 0.5, radius, eps)
    bc = bubble_bcs(mesh, maps)
    u = np.zeros(maps.n_dofs)

    a0 = ls.enclosed_area(mesh, maps, phi)
    dtau = ls.reinit_dtau_limit(mesh, eps)

    #  Dimensionless groups, computed from the HEAVY fluid (rho2 here) because
    #  that is the benchmark's convention -- see bubble_material.
    L = 2.0 * radius
    gmag = float(np.hypot(*material.gravity))
    Ug = np.sqrt(gmag * L)
    Re = material.rho2 * Ug * L / material.mu2
    Eo = material.rho2 * gmag * L * L / material.sigma

    if verbose:
        print("=" * 78)
        print("  HYSING RISING-BUBBLE BENCHMARK (test case 1)")
        print("=" * 78)
        print(f"  mesh {mesh.n_nodes} nodes ({maps.n_dofs} dofs), "
              f"h = {mesh.h_target:.4f}, eps = {eps:.4f} ({eps_factor:g} h)")
        print(f"  dt = {dt:g}, T_end = {t_end:g}  "
              f"({int(round(t_end / dt))} steps)")
        print(material.summary(L=L))
        print(f"    U_g = sqrt(g L) = {Ug:.4f}, Re = {Re:.1f}, Eo = {Eo:.2f}"
              f"   (reference Re = 35, Eo = 10)")
        print(f"  reinit dtau = {dtau:.2e}, {reinit_steps} steps every "
              f"{reinit_every} time step(s)")
        print(f"  initial enclosed area = {a0:.8f}  "
              f"(sharp pi R^2 = {np.pi * radius ** 2:.8f})")
        print("-" * 78)
        print(f"  {'t':>7} | {'y_com':>8} | {'v_rise':>9} | {'circ':>7} | "
              f"{'mass drift':>11} | {'max|u|':>8}")
        print("  " + "-" * 68)

    n_steps = int(round(t_end / dt))
    next_report = 0.0
    hist = []
    t0_wall = time.time()

    for step in range(1, n_steps + 1):
        t = step * dt

        #  ---- 1. momentum ------------------------------------------------
        rho_e, mu_e = _element_fields(mesh, maps, phi, material)
        f_g = ls.gravity_force(mesh, maps, phi, material)
        f_st = ls.surface_tension_force(mesh, maps, phi, material)
        u, _ = _momentum_with_load(mesh, maps, u, mu_e, rho_e, bc, dt,
                                   f_g + f_st, phi=phi,
                                   material=material, transport=transport)

        #  ---- 2. advect the interface ------------------------------------
        A, b = ls.advect(mesh, maps, phi, u[:maps.n_vel_dofs], dt,
                         tau_scale=1.0)
        phi, _ = slv.solve_linear(A, b, LinearSolver.SPSOLVE, 1e-13)

        #  ---- 3. reinitialise --------------------------------------------
        if reinit_every and step % reinit_every == 0:
            phi = ls.reinitialise(mesh, maps, phi, eps, n_steps=reinit_steps)

        #  ---- diagnostics ------------------------------------------------
        area = ls.enclosed_area(mesh, maps, phi)
        drift = abs(area - a0) / a0
        _, ycom = ls.centre_of_mass(mesh, maps, phi)
        vr = ls.rise_velocity(mesh, maps, phi, u)
        circ = ls.circularity(mesh, maps, phi)
        uu = u[:maps.n_vel_dofs]
        umax = float(np.hypot(uu[0::2], uu[1::2]).max())
        hist.append(dict(t=t, ycom=ycom, vrise=vr, circ=circ, drift=drift,
                         umax=umax))

        if verbose and t >= next_report - 1e-12:
            print(f"  {t:>7.3f} | {ycom:>8.4f} | {vr:>9.5f} | {circ:>7.4f} | "
                  f"{drift:>11.2e} | {umax:>8.4f}")
            next_report += report_every

        if not np.all(np.isfinite(u)):
            print(f"  DIVERGED at t = {t:.4f}")
            break

    cpu = time.time() - t0_wall
    return _report(hist, a0, cpu, t_end, verbose)


def _report(hist, a0, cpu, t_end, verbose=True):
    """Print the exact checks first, then the benchmark comparison."""
    if not hist:
        return dict(passed=False)

    b = BENCHMARK
    ts = np.array([r["t"] for r in hist])
    circ = np.array([r["circ"] for r in hist])
    vr = np.array([r["vrise"] for r in hist])
    drift = np.array([r["drift"] for r in hist])

    i_c = int(np.nanargmin(circ))
    i_v = int(np.nanargmax(vr))
    circ_min, circ_t = float(circ[i_c]), float(ts[i_c])
    vr_max, vr_t = float(vr[i_v]), float(ts[i_v])
    ycom_end = float(hist[-1]["ycom"])
    max_drift = float(np.nanmax(drift))

    #  The exact check gates the inexact one.
    mass_ok = max_drift < 0.02

    res = dict(circ_min=circ_min, circ_min_t=circ_t, vrise_max=vr_max,
               vrise_max_t=vr_t, ycom_end=ycom_end, max_drift=max_drift,
               mass_ok=mass_ok, cpu=cpu, t_reached=float(ts[-1]), hist=hist)

    if not verbose:
        return res

    print("-" * 78)
    print("  EXACT CHECK (no reference data needed)")
    print(f"    mass conservation: max drift {max_drift:.3e}"
          f"   [{'OK' if mass_ok else 'FAIL'}]")
    print(f"    -- the enclosed area is exactly constant under a")
    print(f"       divergence-free velocity, so this is pure numerical error")
    print()

    if abs(ts[-1] - t_end) > 1e-9:
        print(f"  NOTE: run reached t = {ts[-1]:.3f} of {t_end:g}, so the")
        print(f"  end-time comparison below is NOT the benchmark quantity.")
        print()

    print("  BENCHMARK COMPARISON  [Hysing09 case 1]")
    print(f"    {'quantity':<26} {'computed':>10} {'reference':>10} "
          f"{'error':>8}")
    print("    " + "-" * 58)
    for label, got, ref in (
            ("minimum circularity", circ_min, b["circ_min"]),
            ("  time of minimum", circ_t, b["circ_min_t"]),
            ("maximum rise velocity", vr_max, b["vrise_max"]),
            ("  time of maximum", vr_t, b["vrise_max_t"]),
            ("centre of mass at end", ycom_end, b["ycom_end"])):
        err = abs(got - ref) / abs(ref) if ref else float("nan")
        print(f"    {label:<26} {got:>10.4f} {ref:>10.4f} {err:>7.1%}")
    print(f"  wall-clock {cpu:.1f} s")
    print("=" * 78)
    return res


def refinement_study(h_list=(0.045, 0.030, 0.020), dt=0.005, t_end=2.0,
                     eps_over_h=0.5, verbose=True):
    """Joint h and eps refinement, with eps/h held FIXED.

    WHY eps/h IS HELD FIXED RATHER THAN eps ALONE.
    Thinning eps at fixed h improved every benchmark quantity (0.730 -> 0.845 in
    circularity), which made it tempting to keep thinning.  That is a trap in two
    directions:

      * eps is not a physical parameter -- it is the numerical thickness of a
        smeared interface.  Driving it to zero at fixed h does not converge to the
        continuous problem, it under-resolves the profile until the tanh is
        carried by two nodes and oscillates.
      * the Laplace test shows the cost directly: eps = 1.5h -> 0.5h improved the
        pressure jump from 3.9% to 0.52% but raised spurious currents from 4.3e-05
        to 2.0e-03 of the capillary velocity.  The interface gets sharper and the
        force balance gets worse.

    Holding eps/h fixed while refining h is the only defensible convergence path:
    the interface thickness shrinks WITH the mesh, so the profile stays resolved
    by the same number of elements at every level, and the sequence genuinely
    approaches the sharp-interface limit.

    WHAT THIS DOES NOT ELIMINATE.  dt is held fixed, so the O(dt) backward-Euler
    error does not refine with h and will eventually dominate.  That is a stated
    limitation of this study rather than a hidden one: the observed order below
    should be read as a spatial order only while the time error is subdominant,
    and a flattening at the finest level is the expected signature of dt taking
    over rather than of the spatial discretisation failing.
    """
    ratio_ok = True
    hs = list(h_list)
    ratios = [hs[i] / hs[i + 1] for i in range(len(hs) - 1)]
    if len(set(round(r, 3) for r in ratios)) > 1:
        ratio_ok = False

    if verbose:
        print("=" * 78)
        print("  RISING BUBBLE -- JOINT h/eps REFINEMENT  (eps/h fixed = "
              f"{eps_over_h:g})")
        print("=" * 78)
        print(f"  t_end = {t_end:g}, dt = {dt:g} (HELD FIXED -- see docstring)")
        if not ratio_ok:
            print(f"  NOTE: mesh ratios {['%.3f' % r for r in ratios]} are not "
                  f"constant, so Richardson")
            print(f"        extrapolation is not applicable and is skipped.")
        print("-" * 78)

    rows = []
    for h in hs:
        res = run_bubble(h=h, dt=dt, t_end=t_end, eps_factor=eps_over_h,
                         verbose=False)
        res["h"] = h
        rows.append(res)
        if verbose:
            print(f"  h = {h:.3f}  ->  v_rise,max = {res['vrise_max']:.4f} "
                  f"@ t = {res['vrise_max_t']:.3f} | circ_min = "
                  f"{res['circ_min']:.4f} @ t = {res['circ_min_t']:.3f} | "
                  f"mass drift {res['max_drift']:.1e} | {res['cpu']:.0f} s",
                  flush=True)

    if not verbose:
        return rows

    b = BENCHMARK
    print()
    print("  CONVERGENCE TOWARD THE PUBLISHED VALUES")
    print(f"    {'h':>7} {'v_rise,max':>11} {'err':>7} {'circ_min':>10} "
          f"{'err':>7}")
    print("    " + "-" * 46)
    for r in rows:
        ev = abs(r["vrise_max"] - b["vrise_max"]) / b["vrise_max"]
        ec = abs(r["circ_min"] - b["circ_min"]) / b["circ_min"]
        print(f"    {r['h']:>7.3f} {r['vrise_max']:>11.4f} {ev:>6.1%} "
              f"{r['circ_min']:>10.4f} {ec:>6.1%}")

    #  Richardson needs three values on a CONSTANT refinement ratio.
    if len(rows) >= 3 and ratio_ok:
        r = ratios[0]
        print()
        print(f"  OBSERVED ORDER (Richardson, ratio {r:.3f})")
        for key, label in (("vrise_max", "rise velocity"),
                           ("circ_min", "min circularity")):
            vals = [row[key] for row in rows[-3:]]
            rich = meshmod.richardson(vals, r)
            if rich.get("monotonic"):
                print(f"    {label:<16} p = {rich['p']:.2f}, "
                      f"extrapolated {rich['f_exact']:.4f}")
            else:
                print(f"    {label:<16} NOT monotonic -- "
                      f"{rich.get('message', 'order undefined')}")
    print("=" * 78)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Hysing rising-bubble benchmark")
    ap.add_argument("--balanced", action="store_true",
                    help="balanced-force surface tension: exact check + control")
    ap.add_argument("--laplace", action="store_true",
                    help="run the static-bubble Laplace pressure check only")
    ap.add_argument("--force", choices=("csf", "laplace_beltrami"),
                    default="csf",
                    help="surface-force discretisation: 'csf' (curvature x "
                         "delta) or 'laplace_beltrami' (no curvature computed). "
                         "With --laplace, selects which one the static-drop "
                         "check measures")
    ap.add_argument("--refine", action="store_true",
                    help="joint h/eps refinement study (eps/h held fixed)")
    ap.add_argument("--h", type=float, default=0.025)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--tend", type=float, default=3.0)
    #  eps = 0.5 h.  The value 1.5 h used earlier was inherited from the module
    #  self-tests (where a thick band is convenient on a coarse mesh) and is far
    #  too thick for the benchmark: at R = 0.25 it makes the interface 18% of the
    #  bubble radius.  Measured at t = 2.0, h = 0.03, circularity went
    #  0.7300 -> 0.7650 -> 0.8449 for eps = 1.5h -> 0.75h -> 0.5h against a
    #  reference minimum of 0.9012.  See RESULTS_bubble.md.
    ap.add_argument("--eps-factor", type=float, default=0.5)
    ap.add_argument("--kappa-space", choices=("velocity", "pressure"),
                    default="velocity",
                    help="space computing the curvature; 'pressure' keeps it "
                         "consistent with the balanced force's gradient")
    ap.add_argument("--reinit-steps", type=int, default=2)
    args = ap.parse_args(argv)

    if args.balanced:
        return 0 if balanced_force_test(
            h=args.h, kappa_space=args.kappa_space)["passed"] else 1
    if args.laplace:
        return 0 if laplace_test(h=args.h,
                                 eps_factor=args.eps_factor,
                                 force=args.force,
                                 kappa_space=args.kappa_space)["passed"] else 1

    if args.refine:
        refinement_study(dt=args.dt, t_end=args.tend,
                         eps_over_h=args.eps_factor)
        return 0

    res = run_bubble(h=args.h, dt=args.dt, t_end=args.tend,
                     eps_factor=args.eps_factor,
                     reinit_steps=args.reinit_steps)
    return 0 if res.get("mass_ok") else 1


if __name__ == "__main__":
    sys.exit(main())
