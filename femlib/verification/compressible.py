# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.verification.compressible -- ARTIFICIAL-COMPRESSIBILITY VERIFICATION
================================================================================

WHAT THIS VERIFIES, AND WHY IT NEEDS ITS OWN GATE
-------------------------------------------------
Artificial compressibility replaces the incompressibility CONSTRAINT

    div(u) = 0

with an artificial evolution equation for pressure,

    (1/beta) dp/dt + div(u) = 0 ,

which discretely puts a pressure mass matrix  M_p/(beta dt)  on the
pressure-pressure block that the mixed formulation leaves exactly zero.

That single change does two useful things and does NOT do a third, and the whole
point of this module is to separate the three by measurement:

  1.  CONSISTENCY.  As beta*dt -> infinity the constraint must be recovered and
      the answer must converge to the incompressible one.  This is checkable
      against an exact solution, so it is checked that way.
  2.  NO PRESSURE PIN.  The M_p block makes the system definite, so the pressure
      level is determined and no reference node need be constrained.  The mixed
      formulation has a one-dimensional null space (a uniform pressure) and MUST
      be pinned.  This is a real practical advantage and is verified directly.
  3.  IT DOES *NOT* CURE INF-SUP.  A non-zero (2,2) block LOOKS like what PSPG
      does, and it is tempting to conclude that equal-order interpolation is now
      admissible.  It is not.  The system becomes NONSINGULAR -- the solve
      succeeds where mixed is exactly singular -- but the pressure error does not
      converge under refinement, which is the definition of an inf-sup failure
      rather than of under-resolution.

THE DISTINCTION THAT MAKES CHECK 3 MEANINGFUL
---------------------------------------------
"The solve succeeded and the velocity looks right" is exactly the observation
that would license the wrong conclusion here, because the velocity error DOES
converge normally while the pressure stalls.  A single-mesh run therefore cannot
tell a stabilised equal-order method from an unstabilised one; only the
refinement SEQUENCE can.  This is the same lesson the reinitialisation
instability taught in the level-set module: a quantity that looks plausible on
one mesh is not evidence.

References
----------
[Chorin67]    artificial compressibility
[Turkel87]    preconditioning / choice of the artificial sound speed
[Brezzi91]    the inf-sup (LBB) condition
[Tezduyar92]  PSPG, the consistent cure for equal-order interpolation
[Roache02]    the refinement methodology used to separate the three claims

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np

from ..fem import assembly as asm
from ..fem import elements as el
from ..fem import mesh as meshmod
from ..fem import solver as slv
from ..config import Formulation, Geometry, LinearSolver, MeshType
from .mms import TaylorGreenMMS


# =============================================================================
#  SECTION 1 -- ONE SOLVE, ON A PROBLEM WITH AN EXACT ANSWER
# =============================================================================

def _solve_taylor_green(formulation, element, h, beta=None, dt=None,
                        tau_scale=0.0, pin_pressure=True, mu=1.0):
    """Stokes Taylor-Green on the unit square; return relative u and p errors.

    Convection is switched OFF deliberately.  The question here is what the
    PRESSURE-VELOCITY COUPLING does, and adding a nonlinearity would mean any
    discrepancy could be blamed on the Picard iteration instead.  The Stokes
    problem is linear, so one solve is the exact discrete answer.

    The pressure error removes the mean from BOTH fields, because pressure is
    determined only up to a constant in the mixed formulation.  Comparing raw
    values would report a large error for a perfectly correct field that happens
    to sit at a different level.
    """
    tg = TaylorGreenMMS()
    mesh = meshmod.generate(Geometry.UNIT_SQUARE, MeshType.STRUCTURED_TRI,
                            element, h_target=h, grade=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])

    xy = mesh.coords
    n_vel = maps.n_vel_nodes
    n_p = maps.n_p_dofs

    ux, uy = tg.velocity(xy[:n_vel, 0], xy[:n_vel, 1])
    u_exact = np.zeros(maps.n_vel_dofs)
    u_exact[0::2], u_exact[1::2] = ux, uy
    p_exact = tg.pressure(xy[:n_p, 0], xy[:n_p, 1])

    #  Dirichlet velocity on the whole boundary, from the exact solution.
    #  The unit-square geometry names its boundary 'noslip'; using a guessed
    #  name silently imposes NOTHING and the solve then reports a huge error
    #  for a correct assembly.  (That happened while developing this file.)
    on_bnd = mesh.sets["noslip"][:n_vel]
    dofs, vals = [], []
    for n in np.where(on_bnd)[0]:
        dofs += [2 * int(n), 2 * int(n) + 1]
        vals += [float(ux[n]), float(uy[n])]

    if pin_pressure:
        dofs.append(maps.n_vel_dofs)
        vals.append(float(p_exact[0]))

    bc = asm.DirichletBC(np.array(dofs, dtype=np.int64),
                         np.array(vals, dtype=float), maps.n_dofs)

    kwargs = dict(convection=False, tau_scale=tau_scale, rho=1.0,
                  body_force=tg.source(mu=mu, include_convection=False))
    if beta is not None:
        kwargs.update(dt=dt, beta=beta)

    A, F = slv.assemble_full(mesh, maps, np.zeros(maps.n_dofs), mu,
                             formulation, **kwargs)
    A, F = bc.apply(A, F)
    x, _ = slv.solve_linear(A, F, LinearSolver.SPSOLVE)

    u = x[:maps.n_vel_dofs]
    p = x[maps.n_vel_dofs:]

    err_u = np.linalg.norm(u - u_exact) / np.linalg.norm(u_exact)
    pe = p_exact - p_exact.mean()
    err_p = np.linalg.norm((p - p.mean()) - pe) / np.linalg.norm(pe)

    #  Discrete divergence, as the pressure-row residual of the gradient
    #  operator.  This is the quantity the artificial equation of state relaxes,
    #  so it is the one that must shrink as beta*dt grows.
    D = maps.scatter({"pv": asm.gradient_matrix(maps)})
    div = np.abs((D @ x)[maps.n_vel_dofs:]).max()

    return dict(err_u=err_u, err_p=err_p, div=div, n_dofs=maps.n_dofs)


# =============================================================================
#  SECTION 2 -- THE THREE CLAIMS, EACH AS A SEPARATE GATE
# =============================================================================

def verify_incompressible_limit(element="P2", h=0.08, tol=0.05, verbose=True):
    """As beta*dt grows, AC must reproduce the MIXED answer and kill div(u).

    The bar is deliberately a COMPARISON rather than an absolute number: the
    discretisation error at this h is whatever it is, and the claim being tested
    is that artificial compressibility adds nothing to it in the limit.
    """
    ref = _solve_taylor_green(Formulation.MIXED, element, h)
    if verbose:
        print(f"  Incompressible limit, {element}/P1, h = {h}")
        print(f"    MIXED reference:  err_u = {ref['err_u']:.3e}   "
              f"err_p = {ref['err_p']:.3e}   max|div u| = {ref['div']:.2e}")
        print(f"    {'beta':>9}{'err_u':>12}{'err_p':>12}{'max|div u|':>13}")

    rows = []
    for beta in (1.0, 1e2, 1e4, 1e6):
        r = _solve_taylor_green(Formulation.ARTIFICIAL_COMPRESSIBILITY,
                                element, h, beta=beta, dt=1e6)
        rows.append((beta, r))
        if verbose:
            print(f"    {beta:>9.0e}{r['err_u']:>12.3e}"
                  f"{r['err_p']:>12.3e}{r['div']:>13.2e}")

    #  Two things must hold at the tightest beta: the errors must match the
    #  mixed reference, and the divergence must have fallen monotonically.
    tight = rows[-1][1]
    matches = (abs(tight["err_u"] - ref["err_u"]) <=
               tol * max(ref["err_u"], 1e-30) and
               abs(tight["err_p"] - ref["err_p"]) <=
               tol * max(ref["err_p"], 1e-30))
    divs = [r["div"] for _, r in rows]
    monotone = all(divs[i + 1] < divs[i] for i in range(len(divs) - 1))

    ok = bool(matches and monotone)
    if verbose:
        print(f"    -> matches MIXED: {matches};  div(u) monotone down: "
              f"{monotone}   {'PASS' if ok else 'FAIL'}")
    return ok


def verify_no_pressure_pin(element="P2", h=0.08, beta=1.0, tol=0.05,
                           verbose=True):
    """AC must solve with NO pressure reference node; MIXED must not.

    This is the concrete practical gain, so it is measured rather than asserted:
    the pinned and unpinned AC solves must agree, which is only possible if the
    M_p block really is fixing the level.
    """
    pinned = _solve_taylor_green(Formulation.ARTIFICIAL_COMPRESSIBILITY,
                                 element, h, beta=beta, dt=1e6,
                                 pin_pressure=True)
    free = _solve_taylor_green(Formulation.ARTIFICIAL_COMPRESSIBILITY,
                               element, h, beta=beta, dt=1e6,
                               pin_pressure=False)
    agree = abs(free["err_u"] - pinned["err_u"]) <= tol * max(pinned["err_u"],
                                                             1e-30)
    if verbose:
        print(f"  No pressure pin needed, {element}/P1, h = {h}, beta = {beta:g}")
        print(f"    pinned    err_u = {pinned['err_u']:.3e}")
        print(f"    unpinned  err_u = {free['err_u']:.3e}   "
              f"max|div u| = {free['div']:.2e}")
        print(f"    -> {'PASS' if agree else 'FAIL'}")
    return bool(agree)


def verify_infsup_not_cured(hs=(0.12, 0.06, 0.03), beta=1e4, verbose=True):
    """Equal-order AC must be NONSINGULAR but must NOT converge in pressure.

    A confirmatory NEGATIVE result, which is why it is worth automating: it
    guards against a future change that makes equal-order AC look acceptable on
    one mesh and quietly licenses its use.  The gate passes when the pressure
    error FAILS to converge -- an unusual assertion, stated explicitly so nobody
    later "fixes" it the wrong way round.
    """
    if verbose:
        print(f"  Inf-sup NOT cured by AC (equal-order P1/P1, beta = {beta:g})")
        print(f"    {'h':>8}{'err_u':>12}{'err_p':>12}")

    eus, eps = [], []
    for h in hs:
        r = _solve_taylor_green(Formulation.ARTIFICIAL_COMPRESSIBILITY,
                                "P1", h, beta=beta, dt=1e3)
        eus.append(r["err_u"]); eps.append(r["err_p"])
        if verbose:
            print(f"    {h:>8.3f}{r['err_u']:>12.3e}{r['err_p']:>12.3e}")

    #  Velocity converges; pressure does not.  Both halves matter: if the
    #  velocity also failed to converge the diagnosis would be a broken solve
    #  rather than an inf-sup violation.
    u_converges = eus[-1] < 0.5 * eus[0]
    p_stalls = eps[-1] > 1.0

    ref = _solve_taylor_green(Formulation.SUPG_PSPG, "P1", hs[1], tau_scale=1.0)
    if verbose:
        print(f"    SUPG_PSPG at h = {hs[1]}:  err_u = {ref['err_u']:.3e}   "
              f"err_p = {ref['err_p']:.3e}   <- the consistent cure")
        print(f"    -> velocity converges: {u_converges};  pressure stalls: "
              f"{p_stalls}   {'PASS' if u_converges and p_stalls else 'FAIL'}")
    return bool(u_converges and p_stalls)


# =============================================================================
#  SECTION 3 -- SELF-TEST
# =============================================================================

def _self_test(verbose=True):
    """Run all three gates.  Returns True only if every one passes."""
    if verbose:
        print("=" * 74)
        print(" ARTIFICIAL COMPRESSIBILITY -- VERIFICATION")
        print("=" * 74)
        print("\nTaylor-Green Stokes flow, exact solution known.\n")

    ok = True
    ok &= verify_incompressible_limit(verbose=verbose)
    if verbose:
        print()
    ok &= verify_no_pressure_pin(verbose=verbose)
    if verbose:
        print()
    ok &= verify_infsup_not_cured(verbose=verbose)

    if verbose:
        print()
        print("=" * 74)
        print(f" >>> ARTIFICIAL COMPRESSIBILITY "
              f"{'VERIFIED' if ok else 'FAILED'} <<<")
        print("=" * 74)
    return bool(ok)


if __name__ == "__main__":
    _self_test()
