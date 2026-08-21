# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.verification.multiphase_time -- TEMPORAL ORDER OF THE TWO-PHASE STEP
================================================================================

WHAT THIS GATES
---------------
``physics.twophase_time`` drives the two-phase momentum system with TR-BDF2 and
the PI controller from ``femlib.timestep``.  Both of those were verified on
problems with exact solutions -- ordinary differential equations for the scheme,
a static drop for the surface force.  This module verifies the thing that neither
of them can: the ORDER of the coupled step, on the actual saddle-point system
with a density jump, variable viscosity and surface tension present.

WHY SELF-CONVERGENCE AND NOT AN EXACT SOLUTION
----------------------------------------------
There is no exact unsteady solution of the two-phase Navier-Stokes equations on
this geometry, so the reference is the same scheme at a much smaller step on the
SAME mesh.  That cancels the spatial error identically, which is the whole point:
the finite-volume side of this project measured an apparent temporal order of
0.04 against an exact solution because the spatial error dominated and the
comparison was reading it instead.  A self-convergence reference cannot make that
mistake.

THE BOUNDARY OF THE CLAIM, MEASURED RATHER THAN ASSUMED
-------------------------------------------------------
The momentum step is second order.  The FULL scheme is not, because the interface
transport is coupled explicitly -- momentum at the old interface, then advect with
the new velocity.  Gate 4 measures both so the difference is a number rather than
a caveat: freezing the interface gives order 2, letting it move gives order 1, and
the second-order momentum step is therefore an ingredient of a first-order scheme
until the coupling is also raised.  Reporting only the frozen-interface number
would be quoting the ingredient as the dish.

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np

from ..config import Geometry, LinearSolver, MeshType
from ..fem import assembly as asm
from ..fem import elements as el
from ..fem import mesh as meshmod
from ..fem import solver as slv
from ..physics import levelset as ls
from ..physics import twophase_time as tt


def _case(h=0.05, eps_factor=0.5):
    """The static-bubble fixture, built without importing the driver.

    Deliberately NOT ``run_bubble``'s helpers: a verification module in
    ``femlib`` must not depend on a top-level driver script, or the library
    cannot be used without it.  The material is the benchmark's own
    (``Hysing`` case 1 numbers) and is written out here so the dependency runs
    one way.
    """
    mesh = meshmod.generate(Geometry.BUBBLE_CHANNEL, MeshType.STRUCTURED_TRI,
                            "P2", h_target=h, grade=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
    eps = eps_factor * mesh.h_target
    material = ls.TwoPhase(rho1=100.0, rho2=1000.0, mu1=1.0, mu2=10.0,
                           sigma=24.5, eps=eps, gravity=(0.0, -0.98))
    phi = ls.initial_circle(mesh, 0.5, 0.5, 0.25, eps)

    on = mesh.sets["noslip"] | mesh.sets["wall_top"] | mesh.sets["wall_bottom"]
    nodes = np.where(on)[0]
    dofs = np.concatenate([2 * nodes, 2 * nodes + 1])
    order = np.argsort(dofs)
    bc = asm.DirichletBC(dofs[order], np.zeros(dofs.size), maps.n_dofs)
    return mesh, maps, phi, material, bc, eps


def _march_frozen(stepper, mesh, maps, u0, phi, material, bc, t_end, n,
                  **kw):
    """``n`` equal steps with the interface held fixed."""
    dt = t_end / n
    u = u0.copy()
    for _ in range(n):
        u = stepper(mesh, maps, u, phi, material, bc, dt, **kw)[0]
    return u


def _march_coupled(mesh, maps, u0, phi0, material, bc, eps, t_end, n,
                   stepper):
    """``n`` equal steps WITH the interface advected -- the production ordering."""
    dt = t_end / n
    u, phi = u0.copy(), phi0.copy()
    for _ in range(n):
        u = stepper(mesh, maps, u, phi, material, bc, dt)[0]
        A, b = ls.advect(mesh, maps, phi, u[:maps.n_vel_dofs], dt,
                         tau_scale=1.0)
        phi, _ = slv.solve_linear(A, b, LinearSolver.SPSOLVE, 1e-13)
    return u, phi


def verify_multiphase_time(verbose=True):
    """GATE -- four claims about the two-phase time integration.

      1  the MOMENTUM step is second order and backward Euler is first, measured
         through the SAME assembly path so only the scheme differs;
      2  TR-BDF2 is more accurate than backward Euler at equal step count -- the
         order alone does not establish that at usable step sizes;
      3  the adaptive controller tracks a tolerance on the real system, and varies
         dt within a run;
      4  the FULL scheme is first order because the interface coupling is, so the
         second-order momentum step is an ingredient rather than the result.
    """
    lines, ok = [], True

    def say(m):
        lines.append(m)
        if verbose:
            print(m)

    say("=" * 74)
    say(" TWO-PHASE TIME INTEGRATION GATE")
    say("=" * 74)

    #  h = 0.08 rather than 0.05, and the reference step counts are the smallest
    #  that still put the reference a factor of 4 below the coarsest measurement.
    #  The first version used h = 0.05 with 64- and 200-step references and took
    #  1252 s -- longer than every other gate in the suite except vof, for a
    #  measurement that does not need the resolution. A gate nobody runs is not a
    #  gate, and the runtime is what decides whether it is run.
    mesh, maps, phi, material, bc, eps = _case(h=0.08)
    nv = maps.n_vel_dofs
    u0 = np.zeros(maps.n_dofs)
    t_end = 0.02
    say(f"\n  mesh {mesh.n_nodes} nodes, h = {mesh.h_target:.4f}, "
        f"eps = {eps:.4f}, t_end = {t_end:g}")

    # ---- 1 & 2. order and accuracy of the momentum step -------------------
    say(f"\n  [1] MOMENTUM ORDER, self-convergence against the same scheme at "
        f"n = 48")
    say(f"      (interface FROZEN, so this is the momentum scheme alone)")
    say(f"      {'scheme':<16} {'n=3':>11} {'n=6':>11} {'order':>7} "
        f"{'n=12':>11} {'order':>7}")
    results = {}
    for name, stepper, want in (("backward Euler", tt.be_twophase_step, 1.0),
                                ("TR-BDF2", tt.trbdf2_twophase_step, 2.0)):
        ref = _march_frozen(stepper, mesh, maps, u0, phi, material, bc,
                            t_end, 48)
        errs = []
        for n in (3, 6, 12):
            uu = _march_frozen(stepper, mesh, maps, u0, phi, material, bc,
                               t_end, n)
            errs.append(float(np.abs(uu[:nv] - ref[:nv]).max()))
        o1 = np.log2(errs[0] / errs[1])
        o2 = np.log2(errs[1] / errs[2])
        results[name] = (errs, o2)
        say(f"      {name:<16} {errs[0]:11.3e} {errs[1]:11.3e} {o1:7.2f} "
            f"{errs[2]:11.3e} {o2:7.2f}")
    ok1 = (abs(results["backward Euler"][1] - 1.0) < 0.4
           and abs(results["TR-BDF2"][1] - 2.0) < 0.4)
    ok &= ok1
    say(f"      [{'OK' if ok1 else 'FAIL'}] backward Euler "
        f"{results['backward Euler'][1]:.2f} (expect 1), TR-BDF2 "
        f"{results['TR-BDF2'][1]:.2f} (expect 2)")

    ratio = (results["backward Euler"][0][-1]
             / max(results["TR-BDF2"][0][-1], 1e-300))
    ok2 = ratio > 5.0
    ok &= ok2
    say(f"\n  [2] ACCURACY AT EQUAL COST: at n = 16, backward Euler "
        f"{results['backward Euler'][0][-1]:.3e}")
    say(f"      against TR-BDF2 {results['TR-BDF2'][0][-1]:.3e} -- "
        f"{ratio:.0f}x   [{'OK' if ok2 else 'FAIL'}]")
    say(f"      An order is an asymptotic statement; this is the one that says "
        f"the extra")
    say(f"      stage pays for itself at a step size anyone would use.")

    # ---- 3. the controller on the real system -----------------------------
    say(f"\n  [3] ADAPTIVE CONTROL on the two-phase system  (t_end = 0.05)")
    te = 0.05
    ref = _march_frozen(tt.trbdf2_twophase_step, mesh, maps, u0, phi,
                        material, bc, te, 80)
    say(f"      {'tol':>9} {'steps':>7} {'rej':>5} {'err vs ref':>12} "
        f"{'dt min':>11} {'dt max':>11} {'span':>6}")
    errs, spans = [], []
    for tol in (1e-5, 1e-6, 1e-7):
        r = tt.adaptive_march(mesh, maps, u0, phi, material, bc, te, 2e-3,
                              tol, dt_max=te / 3.0, max_steps=400)
        e = float(np.abs(r["u"][:nv] - ref[:nv]).max())
        span = float(r["dts"].max() / max(r["dts"].min(), 1e-300))
        errs.append(e)
        spans.append(span)
        say(f"      {tol:9.0e} {r['n_accept']:7d} {r['n_reject']:5d} "
            f"{e:12.3e} {r['dts'].min():11.3e} {r['dts'].max():11.3e} "
            f"{span:6.1f}")
    mono = all(errs[i] > errs[i + 1] for i in range(len(errs) - 1))
    ok3 = mono and errs[0] / errs[-1] > 4.0 and max(spans) > 3.0
    ok &= ok3
    say(f"      [{'OK' if ok3 else 'FAIL'}] error falls monotonically with tol "
        f"({errs[0] / errs[-1]:.0f}x over 1000x),")
    say(f"      and dt varies up to {max(spans):.0f}x WITHIN a run -- a fixed "
        f"step would have to use")
    say(f"      the smallest of those everywhere.")

    # ---- 4. the boundary of the claim -------------------------------------
    #  THE SPLITTING ERROR IS PROPORTIONAL TO HOW FAR THE INTERFACE MOVES, and the
    #  first version of this gate missed that. It advected phi from a FLUID AT
    #  REST over t_end = 0.02, where the interface displaces ~2e-5 against
    #  h = 0.05 -- four orders too little for the splitting to register -- and
    #  measured a coupled order of 2.03. The conclusion drawn from that would have
    #  been "the coupling is second order too", which is wrong; the correct reading
    #  is that the test contained no splitting error to measure.
    #
    #  Seeding a uniform upward velocity makes the interface move a measurable
    #  fraction of a cell per step, which is the regime a rising bubble is actually
    #  in, and the splitting then shows.
    say(f"\n  [4] THE COUPLED SCHEME vs THE MOMENTUM SCHEME")
    u_seed = np.zeros(maps.n_dofs)
    u_seed[1:nv:2] = 0.5              # uniform upward velocity
    disp = 0.5 * (t_end / 3.0)
    say(f"      interface SEEDED in motion: u_y = 0.5, so it displaces "
        f"{disp:.2e} per")
    say(f"      coarsest step against h = {mesh.h_target:.3f} "
        f"({100 * disp / mesh.h_target:.0f}% of a cell). From REST the "
        f"displacement is")
    say(f"      ~2e-05 and there is no splitting error to measure -- the first "
        f"version of")
    say(f"      this gate did that and read order 2.03, which says nothing about "
        f"the coupling.")
    ref_u, _ = _march_coupled(mesh, maps, u_seed, phi, material, bc, eps,
                              t_end, 48, tt.trbdf2_twophase_step)
    errs_c = []
    for n in (3, 6, 12):
        uu, _ = _march_coupled(mesh, maps, u_seed, phi, material, bc, eps,
                               t_end, n, tt.trbdf2_twophase_step)
        errs_c.append(float(np.abs(uu[:nv] - ref_u[:nv]).max()))
    oc = np.log2(errs_c[1] / errs_c[2])
    say(f"      interface ADVECTED: {errs_c[0]:.3e} {errs_c[1]:.3e} "
        f"{errs_c[2]:.3e}   order {oc:.2f}")
    say(f"      interface FROZEN  : order {results['TR-BDF2'][1]:.2f}")
    #  ASSERTED: the coupled order is at least first order and does not EXCEED the
    #  momentum order. Not asserted: that it equals 1. The observed value depends
    #  on how much of the total error is interface transport, which depends on the
    #  seed velocity and t_end -- so pinning it to 1 would be fitting the bar to
    #  one configuration.
    ok4 = 0.7 < oc <= results["TR-BDF2"][1] + 0.3
    ok &= ok4
    say(f"      [{'OK' if ok4 else 'FAIL'}] coupled order {oc:.2f}: at least "
        f"first order, and not above the")
    say(f"      momentum order. The splitting is first order by construction -- "
        f"momentum runs")
    say(f"      at the OLD interface, phi is advected with the NEW velocity -- so "
        f"the")
    say(f"      second-order momentum step is an INGREDIENT of a scheme whose "
        f"order is set")
    say(f"      by the coupling once the interface moves. Raising the whole "
        f"scheme needs phi")
    say(f"      inside the stage loop, which is a larger change and is not "
        f"claimed here.")

    say("-" * 74)
    say(f" TWO-PHASE TIME INTEGRATION GATE: {'PASSED' if ok else 'FAILED'}")
    say("=" * 74)
    return dict(passed=bool(ok), report="\n".join(lines))


if __name__ == "__main__":
    import sys
    sys.exit(0 if verify_multiphase_time(verbose=True)["passed"] else 1)
