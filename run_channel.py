# -*- coding: utf-8 -*-
"""
================================================================================
 run_channel.py -- TURBULENCE-CLOSURE VERIFICATION ON A TURBULENT CHANNEL
================================================================================

Runs a turbulence closure on fully-developed channel flow and reports whether the
computed mean profile recovers the law of the wall.

    python run_channel.py                       # mixing length
    python run_channel.py --model sa            # Spalart-Allmaras
    python run_channel.py --model sa --re-tau 590
    python run_channel.py --all                 # every implemented closure

WHY THIS IS THE GATE, RESTATED
------------------------------
kappa is an OUTPUT of a transported closure, not an input.  For
Spalart-Allmaras it emerges from the balance of production, destruction and
diffusion, so fitting it from a computed profile tests every closure constant at
once.  For the mixing-length model kappa is a COEFFICIENT (l_m = kappa y), so a
pass there confirms the harness and the wall treatment but not the model -- the
difference is stated in each report rather than left for the reader to infer.

THE SOLUTION STRATEGY, AND WHY IT IS NOT A STEADY SOLVE
-------------------------------------------------------
A turbulence closure has TWO fixed points: the turbulent branch and the trivial
laminar one, where the eddy viscosity is identically zero and production and
destruction both vanish.  A steady solve started from rest can converge to the
laminar branch and report success -- which is exactly what happened in the
earlier attempt at this verification, giving a centreline u+ of 197.5 (the
laminar Poiseuille value) and a fitted kappa of 0.019.

So the turbulence field is:

  1.  SEEDED at a fraction of its expected equilibrium, so that a growing
      solution demonstrates the closure sustains turbulence on its own rather
      than merely failing to destroy an answer it was handed;
  2.  advanced by an under-relaxed outer iteration between momentum and
      transport, which follows the transient toward the turbulent branch.

Reference: [SpalartAllmaras94] [Pope00] [MoserKimMansour99]

Author: Ali Malakouti Khah
================================================================================
"""

import argparse
import sys
import time

import numpy as np

from femlib.fem import assembly as asm
from femlib.fem import elements as el
from femlib.fem import solver as slv
from femlib.physics import scalar as sc
from femlib.turbulence import rans
from femlib.turbulence import twoeq
from femlib.verification import channel as ch
from femlib.config import Formulation, LinearSolver


#  Acceptance tolerances.  kappa is the tighter bar because it is the slope of
#  the log law and therefore the more sensitive indicator; B depends on the
#  near-wall integration and is expected to be a few per cent off for any model
#  that does not resolve the buffer layer exactly.
KAPPA_TOL = 0.05
B_TOL = 1.0


# =============================================================================
#  HOW THE EDDY VISCOSITY REACHES THE MOMENTUM EQUATION
# =============================================================================
#  Three settings control the turbulent momentum assembly, and all three were
#  previously fixed at the WRONG value with no way to change them.  They are
#  exposed as arguments so each one's contribution can be measured separately --
#  attributing a coupled-channel failure to any single cause before separating
#  them is how the earlier SUPG diagnosis got ahead of its evidence.
#
#  mu_mode = "gauss"    mu_eff evaluated at each quadrature point, (Ne, ngp)
#            "element"  ONE constant per element, sampled by nearest-node
#                       lookup at the centroid -- what this driver used to do
#
#  The "element" path is O(h) in a coefficient that varies as kappa*y and
#  multiplies the dominant term of the equation.  It is kept ONLY so the
#  difference is a measurement rather than an assertion.
#
#  stress_div = True    INT mu (grad w + grad w^T) : grad u,  the physical operator
#               False   INT mu grad w : grad u,  the Laplacian form
#
#  The dropped transpose terms integrate to zero only for CONSTANT mu.  With
#  nu_t/nu ~ 60 varying across the first few elements they do not, so the
#  Laplacian form is solving a different equation from the one written down.
#  This is a correctness issue, not an accuracy one.  ``picard_solve`` did not
#  expose the flag at all until now.
#
#  s_mode = "gauss"     strain rate differentiated at the quadrature point
#           "nodal"     recovered nodally, then interpolated
#
#  Unlike the other two, this one is NOT a defect being repaired.  Measured, the
#  nodal path is 3.4x MORE accurate on a smooth field because area-weighted
#  gradient recovery is superconvergent; the gp path's advantage is exactness for
#  a field the element space contains and no smearing of a kink across element
#  faces (below y+ = 10 on the analytic profile: 1.3e-10 against 4.4e-3).  Which
#  wins on a COMPUTED field is an open question, so it is a switch, and the
#  answer is reported rather than assumed.
# -----------------------------------------------------------------------------

def _nodal_to_element(mesh, nodal):
    """Sample a nodal field at element centroids, for the assembler.

    RETAINED FOR COMPARISON ONLY -- see the note above.  Nearest-node lookup at
    the centroid, so the result is piecewise constant per element and first-order
    accurate at best.  ``mu_mode="gauss"`` is the path to use.
    """
    xy = mesh.element_coords()
    xc = xy[:, :, 0].mean(axis=1)
    yc = xy[:, :, 1].mean(axis=1)
    from scipy.spatial import cKDTree
    tree = cKDTree(mesh.coords)
    _, idx = tree.query(np.column_stack([xc, yc]))
    return np.asarray(nodal, dtype=float)[idx]


def _turb_viscosity(model, mesh, maps, u, mu, mu_mode, s_mode,
                    d_wall=None, u_tau=None, nt=None, k=None, w=None):
    """mu_t in the representation the momentum assembly will consume.

    Returns (mu_t_assembly, mu_t_nodal).  The first is what goes to
    ``picard_solve`` -- (Ne, ngp) for ``mu_mode="gauss"``, (Ne,) for "element".
    The second is nodal, for the diagnostics and the report, which want a field
    on the mesh regardless of how the assembly saw it.

    The two are computed by DIFFERENT ROUTES rather than one interpolated from
    the other, and that is the whole point: for "gauss" the closure's auxiliary
    functions are evaluated AT the quadrature point, so mu_t_assembly is not
    interpolate(mu_t_nodal).  For SA that is f_v1 across its own knee; for SST it
    is a max() switch and a tanh of a fourth power.
    """
    gp = (mu_mode == "gauss")
    if isinstance(model, rans.MixingLength):
        nodal = model.eddy_viscosity(mesh, maps, u, mu, rho=1.0,
                                     wall_distance=d_wall, u_tau=u_tau)
        asm_mt = (model.eddy_viscosity_gp(mesh, maps, u, mu, rho=1.0,
                                          wall_distance=d_wall, u_tau=u_tau,
                                          s_mode=s_mode) if gp
                  else _nodal_to_element(mesh, nodal))
    elif isinstance(model, rans.SpalartAllmaras):
        #  SA's mu_t depends only on nu_tilde, so s_mode does not enter here.
        nodal = model.eddy_viscosity(nt, mu, rho=1.0)
        asm_mt = (model.eddy_viscosity_gp(mesh, maps, nt, mu, rho=1.0) if gp
                  else _nodal_to_element(mesh, nodal))
    else:                                    # k-omega SST
        nodal_S = rans.strain_magnitude(*rans.velocity_gradients(mesh, maps, u))
        nodal = model.eddy_viscosity(k, w, nodal_S, d_wall, mu, rho=1.0)
        asm_mt = (model.eddy_viscosity_gp(mesh, maps, u, k, w, mu, rho=1.0,
                                          wall_distance=d_wall, s_mode=s_mode)
                  if gp else _nodal_to_element(mesh, nodal))
    return asm_mt, nodal


def _mu_eff(mu, mu_t_assembly):
    """mu + mu_t, broadcasting a scalar molecular viscosity over either shape."""
    return mu + np.asarray(mu_t_assembly, dtype=float)


def _solve_scalar(A, b, bcs, periodic_s):
    """Dirichlet elimination, then the periodic reduction, then prolong back.

    The turbulence variables live on a NODE-sized system, so they need their own
    constraint -- ``assembly.periodic_scalar_x`` -- not the velocity/pressure one.
    Getting this wrong would close the velocity on itself and leave the eddy
    viscosity open, which no single-field check would reveal.
    """
    Abc, bbc = bcs.apply(A, b)
    if periodic_s is None:
        return slv.solve_linear(Abc, bbc, LinearSolver.SPSOLVE, 1e-12)[0]
    Ar, br = periodic_s.apply(Abc, bbc)
    x_red = slv.solve_linear(Ar, br, LinearSolver.SPSOLVE, 1e-12)[0]
    return periodic_s.prolong(x_red)


def solve_mixing_length(mesh, maps, mu, fx, u_tau, d_wall, bc,
                        max_outer=80, relax=0.5, tol=1e-8,
                        mu_mode="gauss", stress_div=True, s_mode="gauss",
                        periodic=None, periodic_s=None, verbose=False):
    """Coupled solve for the algebraic mixing-length closure.

    No transport equation, so the outer loop is only momentum <-> eddy viscosity.
    Under-relaxed on mu_t because the coupling is stiff: mu_t depends on the
    strain rate, which depends on mu_t.

    THE RELAXED STATE IS THE ASSEMBLY-SHAPED ARRAY, not a nodal field that is
    then interpolated.  This model has no transported variable, so mu_t IS the
    state, and relaxing a nodal version before interpolating would put a
    smoothing step inside the fixed-point map -- which changes the fixed point,
    not just the path to it.
    """
    model = rans.MixingLength()
    u = np.zeros(maps.n_dofs)
    mt_asm = None
    mt_nodal = np.zeros(mesh.n_nodes)

    for outer in range(1, max_outer + 1):
        mu_e = mu if mt_asm is None else _mu_eff(mu, mt_asm)
        u_new, _ = slv.picard_solve(
            mesh, maps, mu_e, Formulation.MIXED, bc, rho=1.0,
            body_force=(fx, 0.0), max_iter=3,
            tol_increment=1e-12, tol_residual=1e-11,
            tau_scale=0.0, stress_div=stress_div, periodic=periodic,
            u_init=u, verbose=False)
        new_asm, new_nodal = _turb_viscosity(
            model, mesh, maps, u_new, mu, mu_mode, s_mode,
            d_wall=d_wall, u_tau=u_tau)
        if mt_asm is None:
            mt_asm = np.zeros_like(new_asm)
        d = (np.linalg.norm(new_asm - mt_asm)
             / max(np.linalg.norm(new_asm), 1e-30))
        mt_asm = (1.0 - relax) * mt_asm + relax * new_asm
        mt_nodal = (1.0 - relax) * mt_nodal + relax * new_nodal
        u = u_new
        if verbose and (outer <= 3 or outer % 20 == 0):
            print(f"    outer {outer:3d} | d(mu_t) {d:.3e} | "
                  f"nu_t/nu max {mt_nodal.max() / mu:.2f}")
        if d < tol and outer > 5:
            break
    return u, mt_nodal, dict(outer=outer, converged=d < tol)


def solve_spalart_allmaras(mesh, maps, mu, fx, u_tau, d_wall, bc,
                           seed_frac=0.1, max_outer=300, relax=0.2,
                           tol=1e-8, use_strain=False,
                           mu_mode="gauss", stress_div=True, s_mode="gauss",
                           periodic=None, periodic_s=None, verbose=False):
    """Coupled solve for the one-equation Spalart-Allmaras closure.

    THE SEEDING, which is the crux.  nu_tilde is initialised at ``seed_frac``
    times its analytic log-layer equilibrium  nu_tilde = kappa u_tau d.  Starting
    from zero would sit exactly on the trivial fixed point and stay there;
    starting AT equilibrium would beg the question.  Starting BELOW it means a
    solution that grows toward the log layer has demonstrated the closure
    sustains turbulence through its own production term.

    The SA transport equation is assembled by the Phase 2 scalar machinery -- the
    same routine MMS-verified to third order on P2 elements.  Only the
    coefficients are supplied here.

    The wall boundary condition is nu_tilde = 0, which is exact for SA: the
    modified viscosity vanishes at a solid surface.  No damping function of y+ is
    needed, which is the practical advantage of the model.
    """
    #  relax = 0.2, CHANGED FROM 0.4, and the justification is that the answer does
    #  not depend on it.  At 0.4 this loop settles into a period-2 cycle rather than a
    #  fixed point (see the cycle detection below) and the gate FAILS on the
    #  closure-independent force balance at 3.28e-02.  Swept through this driver at
    #  Re_tau 395, ny 48:
    #
    #     relax  outers  cycling   force balance   kappa       gate
    #      0.05    300      no       7.512e-04     0.3702      PASS
    #      0.10    252      no       1.488e-04     0.3702      PASS
    #      0.15    184      no       1.488e-04     0.3702      PASS
    #      0.20    121      no       1.488e-04     0.3702      PASS
    #      0.25     99      no       1.488e-04     0.3702      PASS
    #      0.35     99     YES       2.292e-02     0.3797      fail
    #      0.40     98     YES       3.280e-02     0.3847      fail
    #
    #  0.10 through 0.25 reach the SAME fixed point to four significant figures, so
    #  this is a broad basin and relax is a convergence aid rather than a parameter
    #  that sets the answer.  0.2 is chosen over the faster 0.25 for margin: the
    #  basin boundary lies between 0.25 and 0.35, and 99 -> 121 outer iterations is a
    #  cheap price for not sitting on the edge of it.
    #
    #  NOT a resolution fix.  ny 48 -> 72 at relax 0.2 moves the force balance only
    #  1.488e-04 -> 5.692e-05, and at relax 0.4 both fail at ~3.27e-02, so the mesh
    #  is not the controlling variable here.
    model = rans.SpalartAllmaras(use_strain=use_strain)
    nu = mu

    #  Seed BELOW the analytic equilibrium; see the docstring.
    nt = seed_frac * model.KAPPA * u_tau * np.maximum(d_wall, 0.0)
    u = np.zeros(maps.n_dofs)

    #  nu_tilde = 0 on both walls, and nowhere else constrained: the x-ends are
    #  free, consistent with the momentum treatment.
    wall = mesh.sets["wall_top"] | mesh.sets["wall_bottom"]
    wall_nodes = np.where(wall)[0]

    floor = 1e-8 * nu
    dt_pseudo = 0.02
    d_hist = []
    cycling = False

    for outer in range(1, max_outer + 1):
        #  ---- momentum with the current eddy viscosity ------------------
        mu_t_asm, mu_t_nodal = _turb_viscosity(
            model, mesh, maps, u, mu, mu_mode, s_mode, nt=nt)
        u_new, _ = slv.picard_solve(
            mesh, maps, _mu_eff(mu, mu_t_asm), Formulation.MIXED, bc, rho=1.0,
            body_force=(fx, 0.0), max_iter=3,
            tol_increment=1e-12, tol_residual=1e-11,
            tau_scale=0.0, stress_div=stress_div, periodic=periodic,
            u_init=u, verbose=False)

        #  ---- SA transport on the updated velocity ----------------------
        field, coeffs = model.transport_field(mesh, maps, u_new, nt, mu, rho=1.0,
                                             wall_distance=d_wall)
        #  PSEUDO-TRANSIENT: the SA sink is quadratic in nu_tilde, so an undamped
        #  Picard map on it is unstable (measured oscillation 6e-3 to 9.9 against
        #  an equilibrium of 0.205).  The mass term damps that; dt is marched up.
        #  The nodal coefficient arrays are passed so the assembler uses FEM
        #  interpolation rather than nearest-node lookup -- a 3x residual
        #  reduction, because the sink varies as 1/y.
        A, b = sc.assemble_scalar(mesh, maps, field, u_new, tau_scale=0.0,
                                  dt=dt_pseudo, phi_old=nt, **coeffs)

        bcs = asm.DirichletBC(wall_nodes, np.zeros(wall_nodes.size),
                              mesh.n_nodes)
        nt_new = _solve_scalar(A, b, bcs, periodic_s)

        #  POSITIVITY FLOOR, not a clip to zero.  Production is LINEAR in
        #  nu_tilde, so a node set to exactly zero has exactly zero production
        #  and can never recover: clipping to 0 turns an unstable fixed point
        #  (growth rate 687x the diffusive decay) into an ABSORBING one, and the
        #  whole field relaminarises.  A small positive floor keeps the
        #  production term alive.  The wall itself stays exactly 0, which is the
        #  correct SA boundary condition.
        nt_new = np.maximum(nt_new, floor)
        nt_new[wall] = 0.0

        d_nt = np.linalg.norm(nt_new - nt) / max(np.linalg.norm(nt_new), 1e-30)
        nt = (1.0 - relax) * nt + relax * nt_new
        u = u_new
        d_hist.append(d_nt)

        #  LIMIT-CYCLE DETECTION.  This loop does not always converge to a fixed
        #  point -- at the default relax = 0.4 it settles into a PERIOD-2 CYCLE,
        #  alternating between two states that each repeat to six significant
        #  figures (measured at outers 190-200: d_nt 4.25851e-02 / 4.10111e-02,
        #  nu_t/nu 39.0891 / 38.8956).  Reporting that as "did not converge" is
        #  true but unhelpful, and it hides a worse trap: the force balance swings
        #  2.447e-02 <-> 8.795e-02 between the two phases, so ANY quantity read
        #  from the final state depends on the PARITY of the last iteration.
        #
        #  Detected rather than tuned away.  Reducing relax to 0.2 does converge
        #  here, but the dependence is not monotone (0.1 and 0.05 cycle again with
        #  larger swings), so a hard-coded value would be a number that happened to
        #  work on one case.  And it would not fix the answer: at the converged
        #  relax = 0.2 state the force balance is still 5.799e-02, because the
        #  converged nu_t is itself wrong -- re-solving momentum on it at 3, 10 and
        #  40 iterations gives tau_w = 0.942011 identically.
        if len(d_hist) >= 8:
            tail = np.asarray(d_hist[-8:])
            even, odd = tail[0::2], tail[1::2]
            spread = tail.max() - tail.min()
            #  Alternating means each parity class is self-consistent while the two
            #  differ: a period-2 cycle, not noise.
            if (spread > 10.0 * tol
                    and np.ptp(even) < 0.05 * spread
                    and np.ptp(odd) < 0.05 * spread
                    and abs(even.mean() - odd.mean()) > 0.5 * spread):
                cycling = True

        if verbose and (outer <= 3 or outer % 25 == 0):
            print(f"    outer {outer:3d} | d(nu_t) {d_nt:.3e} | "
                  f"nu_t/nu max {model.eddy_viscosity(nt, mu).max() / mu:.2f}")
        if d_nt < tol and outer > 10:
            break
        if cycling:
            #  Stop rather than spin out the remaining iterations: the state is
            #  periodic, so further sweeps add nothing and the extra cost is real.
            break
        #  March the pseudo-time step up toward the steady limit.
        dt_pseudo = min(dt_pseudo * 1.10, 200.0)

    mu_t = model.eddy_viscosity(nt, mu, rho=1.0)
    return u, mu_t, dict(outer=outer, converged=bool(d_nt < tol),
                         cycling=cycling, increment=d_nt, nu_tilde=nt)


def solve_sst_logw(mesh, maps, mu, fx, u_tau, d_wall, bc,
                   seed_frac=0.1, max_outer=60, tol=1e-5,
                   mu_mode="gauss", stress_div=True, s_mode="gauss",
                   periodic=None, periodic_s=None, model=None, verbose=False,
                   dt0=1e-2, dt_growth=1.5, dt_min=1e-7, tol_steady=1e-6,
                   dt_steady_check=1e3, tol_force=2e-2):
    """Coupled SST transporting (k, psi) with psi = log(omega), by PSEUDO-TRANSIENT
    NEWTON.

    WHY A TRANSIENT TERM IS NOT OPTIONAL HERE
    -----------------------------------------
    The steady k equation is EXACTLY LINEAR AND HOMOGENEOUS IN k -- production
    a1 k S^2/denom, sink beta* k omega and diffusion are every one proportional to
    k.  Measured: ||R_k||/c is constant at 5.8367 for k = c*k_eq with c from 1 down
    to 1e-12, and ||R_k|| = 1.6e-14 at c = 0.  So k == 0 is an EXACT root for any
    omega field, and "relaminarisation" is not a failure to converge -- it is
    Newton converging to the other legitimate root.

    Worse, that root is a GLOBAL MINIMUM of the merit function a line search
    minimises.  Walking k(s) = (1-s) k_phys with everything else fixed:
    f = 0.5||T^T R||^2 falls monotonically 20.87 -> 14.39 -> 11.95 -> 11.68 as
    s goes 0 -> 1.  A residual-decreasing line search is therefore ATTRACTED to the
    collapse, and no initial guess, floor or ambient bound can redirect it -- three
    such fixes were measured and each made kappa WORSE (0.2630 -> 0.0292).

    Backward Euler breaks the degeneracy because the mass term does not vanish at
    the trivial root: ||R_k|| at k == 0 is 4.2e-15 steady but 1.3e-04 transient at
    dt = 1e3, scaling as 1/dt.  Marching dt upward then recovers the steady answer
    [KellyKeyes98].  MEASURED: warm start (analytic field) and cold start
    (k = 0.01 k_eq, omega = 10 uniform) converge to kappa 0.3223 / B 2.007 /
    nu_t/nu 53.15 -- IDENTICAL to four decimals -- so the march SELECTS the branch
    rather than remembering a good guess.  The inner Newton reaches ~5e-15 in 3-4
    iterations where the steady solve stalled at |R| = 3.5.

    NO FLOOR ON k.  ``floor1=None`` here, deliberately.  Floors are applied by
    ``np.maximum`` after the direction is computed, so an ACTIVE floor deletes
    those components and can turn a descent direction into an ascent (measured:
    -1.000000 exact, +1323 projected), whereupon the line search rejects every step
    and returns the iterate unchanged.  The transient term keeps k off zero without
    needing one, verified at ny = 24 and 48 from both starts.

    CONVERGENCE IS JUDGED ON THE STEADY RESIDUAL, not on dt and not on the
    increment alone.  As dt grows the transient term vanishes and the transient root
    becomes the steady one, so the honest question is whether the STEADY equations
    are satisfied at the end; that is evaluated explicitly once dt exceeds
    ``dt_steady_check``.  ``tol`` is a secondary guard on the outer increment, and
    its default is 1e-5 rather than the 1e-8 used elsewhere in this module for a
    measured reason: the increment is contaminated by the outer momentum Picard
    coupling, so it plateaued at 2.4e-07 and crept down only ~2x per 10 steps long
    after the turbulence solve itself was at round-off (Newton |R| ~1e-12 in 2
    iterations, dt 3.7e8).  Demanding 1e-8 of it would report failure for a march
    that had genuinely arrived.

    WHAT REMAINS WRONG, so this is not read as a clean pass: kappa comes out 0.3213
    against 0.41 and B 2.098 against 5.2, mesh-converged (ny 24 -> 48 moves kappa
    only 0.3223 -> 0.3213).  The solution sits on the shear-stress limiter's
    switching surface, where P/eps = a1^2/beta* = 1.0678 (measured band means
    1.069-1.086); the equilibrium log layer is only a1/sqrt(beta*) = 3.3% clear of
    that switch.  The force balance -- which is closure-independent -- does pass at
    1.8e-03, and turbulence is sustained at nu_t/nu 53.

    WHY THIS EXISTS ALONGSIDE ``solve_sst``, WHICH RELAMINARISES
    -----------------------------------------------------------
    ``solve_sst`` solves k and omega SEGREGATED, each with the other frozen, by
    one linear solve per outer iteration.  Measured, it goes to the trivial
    laminar fixed point: nu_t/nu = 0.00 exactly, centreline u+ = 197.50 against a
    laminar 197.5, with the force balance correct to 7e-07 -- a perfect solution
    to the wrong problem.  The chain, diagnosed rather than guessed:

      * omega_wall = 60 nu/(beta1 d1^2) uses the first GLOBAL y-spacing, which on
        a graded mesh is the smallest anywhere, giving 5.50e5 against a log-law
        5.99e3 one element away -- a factor of 92 across ONE element, and 3.4e5
        across the mesh;
      * |grad omega| then reaches 6.1e8, so grad k . grad omega reaches -2.2e11,
        and cross-diffusion carries that as 1/omega against FLOOR_W = 1e-10;
      * the omega source reaches 3.5e19, omega comes back NEGATIVE at 356-1033
        nodes, the floor clamps them, and the beta* k omega sink then annihilates
        k: 3.98e-01 to 1.18e-14 in four outer iterations.

    Capping the source at 1e12 keeps k alive, which confirms MAGNITUDE rather than
    sign is the mechanism.  Three other explanations were tested and refuted: the
    rest start (a developed velocity seed is WORSE, omega 8.4e16 against 4.8e16),
    a negative explicit source breaking Patankar (the source is non-negative at
    every quadrature point), and P2 losing the discrete maximum principle (real --
    28% positive off-diagonals -- but the steady residual has the same minimum, so
    the mass term is not the source of the magnitude).

    WHAT THIS PATH CHANGES.  Two things, and they are inseparable:

      1. psi = log(omega).  The transported variable spans a factor of ~13 instead
         of 3.4e5, positivity is STRUCTURAL rather than enforced by a floor, and
         the wall singularity becomes logarithmic.  The chain-rule term
         Gamma_w |grad psi|^2 is retained -- it is what the substitution produces
         and dropping it would solve a different equation.
      2. Newton on the COUPLED 2x2 system instead of two segregated solves.  The
         coupling here is not weak: nu_t = a1 k/max(a1 omega, S F2) puts k in the
         psi equation and psi in the k equation, and F1 blends the entire constant
         set through a fourth power of a ratio of both.  Freezing either one is
         what let the segregated path walk to the laminar branch.

    Both already existed and NOTHING CALLED THEM: ``coupled_coefficients_logw``
    carries a recorded measurement of taking SST's residual from 1.97e6 to 27.6,
    and its only reference was ``channel.closure_gate_2eq``, which has no caller
    anywhere in the tree.  This is the third instance in this project of a
    verified routine ageing into decoration.

    THE OUTER LOOP IS STILL PICARD on the momentum coupling -- Newton is on the
    turbulence pair only.  nu_t enters momentum as a frozen coefficient and the
    velocity enters the transport equations as frozen data, so this is not a
    monolithic solve and is not claimed as one.
    """
    #  ``model`` lets the SAME driver run SST or Wilcox k-omega, which is the
    #  point of implementing Wilcox as a subclass: the two runs then differ ONLY
    #  in F1 and the shear-stress limiter, so a difference between them is
    #  attributable.
    model = twoeq.KOmegaSST() if model is None else model
    nu = mu

    wall = mesh.sets["wall_top"] | mesh.sets["wall_bottom"]
    wall_nodes = np.where(wall)[0]

    ys = np.unique(mesh.coords[:, 1])
    d1 = float(ys[1] - ys[0])
    w_wall = model.omega_wall(nu, d1)
    psi_wall = float(np.log(w_wall))

    #  Analytic log-layer seed, scaled down, then transformed.  seed_frac scales
    #  OMEGA and is converted to a psi offset -- scaling psi directly would be a
    #  different (and much larger) perturbation, since psi is a logarithm.
    d_safe = np.maximum(d_wall, d1)
    k_eq = u_tau ** 2 / np.sqrt(model.BETA_STAR)
    w_eq = u_tau / (np.sqrt(model.BETA_STAR) * model.KAPPA * d_safe)
    k = seed_frac * np.full(mesh.n_nodes, k_eq)
    psi = np.log(np.maximum(seed_frac * w_eq, model.FLOOR_W))
    k[wall] = 0.0
    psi[wall] = psi_wall

    #  The two-field Newton needs a constraint over the STACKED system, not the
    #  node-sized one the segregated path uses.
    bc_k = (wall_nodes, np.zeros(wall_nodes.size))
    bc_psi = (wall_nodes, np.full(wall_nodes.size, psi_wall))
    pc2 = (asm.periodic_two_field_x(mesh, bc1=bc_k, bc2=bc_psi)
           if periodic_s is not None else None)

    u = np.zeros(maps.n_dofs)
    info_last = {}
    stalled = 0
    d_k = d_p = float("nan")
    dt = float(dt0)
    r_steady = float("nan")
    #  Initialised because both are assigned only inside conditional branches: a
    #  march that aborts on dt underflow before ever reaching dt_steady_check would
    #  otherwise raise NameError from the return statement, turning a reportable
    #  non-convergence into a crash.
    fb_now = float("nan")
    mom_inc = float("nan")
    converged = False
    outer = 0

    for outer in range(1, max_outer + 1):
        #  ---- momentum with the current eddy viscosity ------------------
        #  DELIBERATELY LOOSE, at 3 sweeps.  Solving momentum to convergence every
        #  step was tried and is WORSE on both counts: the run went 27.7 s -> 315.7 s
        #  and the march destabilised, dt reaching only 2.85 in 60 steps against
        #  1.28e3 in 29, because a fully-consistent (u, nu_t) pair each step lets the
        #  coupled system take larger excursions that the turbulence Newton then
        #  rejects.  The lagged velocity acts as beneficial under-relaxation on the
        #  outer coupling.
        w = np.exp(np.clip(psi, -50.0, 50.0))
        mu_t_asm, mu_t = _turb_viscosity(
            model, mesh, maps, u, mu, mu_mode, s_mode, d_wall=d_wall, k=k, w=w)
        u_new, mom = slv.picard_solve(
            mesh, maps, _mu_eff(mu, mu_t_asm), Formulation.MIXED, bc, rho=1.0,
            body_force=(fx, 0.0), max_iter=3,
            tol_increment=1e-12, tol_residual=1e-11,
            tau_scale=0.0, stress_div=stress_div, periodic=periodic,
            u_init=u, verbose=False)
        #  ``mom["converged"]`` IS NOT USABLE HERE and must not be used as the
        #  momentum criterion.  It requires a small RESIDUAL, and on a periodic mesh
        #  that residual has a floor: measured 1.69e-06 identically at 3, 8 and 40
        #  iterations, with the increment already at 1.2e-13.  The cause is recorded
        #  in ``scalar.newton_two_field`` -- the unreduced residual does not vanish
        #  at a solution whose REDUCED residual does, because at a slave dof only the
        #  slave+master row SUM goes to zero.  Two tolerances were hand-picked
        #  against that floor (1e-9, then 1e-10) and both were unreachable, which is
        #  the trap of choosing a tolerance without naming what sets the floor.
        mom_inc = (mom["increment"][-1] if mom.get("increment") else float("nan"))

        #  ---- one backward-Euler step for (k, psi) on the updated velocity ----
        coeff = model.coupled_coefficients_logw(mesh, maps, u_new, mu, rho=1.0,
                                                wall_distance=d_wall)
        k_new, psi_new, info = sc.newton_two_field(
            mesh, maps, coeff, u_new, k, psi,
            bc1=bc_k, bc2=bc_psi, tau_scale=0.0,
            tol=1e-10, max_iter=20, relax=1.0,
            #  NO floor on either field: positivity of omega is structural under
            #  the logarithm, and k is held off zero by the transient term.  See
            #  the docstring for why an ACTIVE floor is worse than none here.
            floor1=None, floor2=None,
            periodic=pc2, verbose=False,
            dt=dt, phi1_old=k, phi2_old=psi)
        info_last = info

        #  SWITCHED EVOLUTION RELAXATION.  Grow dt when the step succeeded, retreat
        #  when it did not.  A rejected step is DISCARDED rather than accepted with
        #  a smaller dt -- accepting a non-converged backward-Euler step would make
        #  the marched trajectory meaningless as a branch-selection device.
        ok = bool(info.get("converged")) and np.all(np.isfinite(k_new)) \
            and np.all(np.isfinite(psi_new))
        if not ok:
            dt *= 0.5
            stalled += 1
            if verbose:
                print(f"    step {outer:3d} | REJECTED, dt -> {dt:.2e} | "
                      f"newton |R| {info.get('residual', float('nan')):.2e}")
            if dt < dt_min:
                break
            continue
        stalled = 0

        d_k = np.linalg.norm(k_new - k) / max(np.linalg.norm(k_new), 1e-30)
        d_p = np.linalg.norm(psi_new - psi) / max(np.linalg.norm(psi_new), 1e-30)
        k, psi, u = k_new, psi_new, u_new
        dt *= dt_growth

        #  CONVERGENCE IS THE STEADY RESIDUAL OF THE TURBULENCE PAIR.  It is gated
        #  on dt, not on the increment, and that choice is measured: the increment
        #  is contaminated by the outer momentum Picard coupling, so it plateaued at
        #  2.4e-07 and crept down ~2x per 10 steps long after the turbulence solve
        #  itself was at round-off.  Gating on it would have reported "did not
        #  converge" for a march that had genuinely reached a steady root.
        #
        #  Once dt is large the transient term M(phi - phi_old)/dt is negligible
        #  against the steady terms, so the transient root IS the steady root -- but
        #  that is checked here rather than assumed.  Momentum convergence is a
        #  separate question, measured independently by the closure-free force
        #  balance in the report.
        if dt > dt_steady_check:
            _, R_s = sc._two_field_system(mesh, maps, coeff, u, k, psi,
                                          tau_scale=0.0)
            R_s[np.concatenate([wall_nodes,
                                mesh.n_nodes + wall_nodes])] = 0.0
            r_steady = float(np.linalg.norm(pc2.T.T @ R_s if pc2 is not None
                                            else R_s))
            #  MOMENTUM EQUILIBRIUM IS TESTED BY THE FORCE BALANCE, not by a
            #  residual norm.  At equilibrium tau_w = u_tau^2 exactly, for ANY
            #  eddy-viscosity field, so this is closure-independent and it is the
            #  quantity that actually discriminated the two cases: 6.5e-04 at
            #  Re_tau 395 against 1.153e-01 at Re_tau 2000, where the turbulence
            #  residual was 2.28e-12 in BOTH.  It is also cheap -- one profile
            #  extraction and a three-point one-sided difference.
            yq, uq, _ = ch.extract_profile(mesh, maps, u)
            fb_now = ch.force_balance_check(yq, uq, mu, u_tau)["rel_error"]
            if (r_steady < tol_steady and max(d_k, d_p) < tol
                    and fb_now < tol_force):
                converged = True

        if verbose and (outer <= 4 or outer % 10 == 0 or converged):
            print(f"    step {outer:3d} | dt {dt:.2e} | d_k {d_k:.2e} | "
                  f"d_psi {d_p:.2e} | newton |R| {info['residual']:.2e} in "
                  f"{info['iterations']:2d} | mom dU {mom_inc:.1e}"
                  f" | nu_t/nu max {mu_t.max() / mu:.2f}"
                  + (f" | steady |R| {r_steady:.2e}"
                     if np.isfinite(r_steady) else ""))
        if converged:
            break

    w = np.exp(np.clip(psi, -50.0, 50.0))
    _, mu_t = _turb_viscosity(model, mesh, maps, u, mu, mu_mode, s_mode,
                              d_wall=d_wall, k=k, w=w)
    #  ``converged`` is the steady-residual test above AND momentum, never the
    #  increment alone: a stalled or slowed march also produces a small increment,
    #  and a converged turbulence pair says nothing about momentum equilibrium.
    return u, mu_t, dict(outer=outer,
                         converged=converged,
                         stalled=stalled >= 2,
                         dt_final=dt,
                         steady_residual=r_steady,
                         force_balance=fb_now,
                         momentum_increment=mom_inc,
                         k=k, omega=w, psi=psi,
                         newton_residual=info_last.get("residual"),
                         newton_iterations=info_last.get("iterations"),
                         newton_order=info_last.get("order"))


def _solve_wilcox(mesh, maps, mu, fx, u_tau, d_wall, bc, **kw):
    """Wilcox k-omega through ``solve_sst_logw``, differing only in the model.

    A thin adapter rather than a copy: duplicating the driver would let the two
    paths drift, and then a Wilcox-vs-SST comparison would be measuring the
    drivers instead of the models.
    """
    return solve_sst_logw(mesh, maps, mu, fx, u_tau, d_wall, bc,
                          model=twoeq.KOmegaWilcox(), **kw)


def solve_sst(mesh, maps, mu, fx, u_tau, d_wall, bc,
              seed_frac=0.1, max_outer=300, tol=1e-8,
              mu_mode="gauss", stress_div=True, s_mode="gauss",
              periodic=None, periodic_s=None, verbose=False):
    """Coupled solve for k-omega SST: momentum <-> k <-> omega, SEGREGATED.

    RETAINED FOR COMPARISON.  This path RELAMINARISES on the channel -- see
    ``solve_sst_logw`` for the measured diagnosis and the working alternative.
    It is kept because the contrast is the evidence: the same model, the same
    mesh and the same momentum treatment, differing only in the transported
    variable and in whether the two equations are solved together.

    THE SEEDING uses the analytic log-layer values, scaled down by ``seed_frac``:

        k     = u_tau^2 / sqrt(beta*)      (constant across the log layer)
        omega = u_tau / (sqrt(beta*) kappa y)

    Seeding BELOW equilibrium means a solution that grows has demonstrated the
    closure sustains turbulence through its own production, rather than merely
    failing to destroy an answer it was handed.  Seeding AT equilibrium would beg
    the question -- and, as the SA experience showed, a model can be handed the
    right answer and still drift away from it, so both modes are informative.

    PSEUDO-TRANSIENT on both equations, for the reason established with SA: the
    sinks are quadratic in their own variable (beta* k omega and beta omega^2), so
    an undamped fixed-point iteration on them is unstable.

    THE omega WALL CONDITION is Menter's mesh-dependent value 60 nu/(beta1 d1^2),
    applied at the wall nodes.  k = 0 there, which is exact.
    """
    model = twoeq.KOmegaSST()
    nu = mu

    wall = mesh.sets["wall_top"] | mesh.sets["wall_bottom"]
    wall_nodes = np.where(wall)[0]

    #  First off-wall spacing, for the omega wall value.
    ys = np.unique(mesh.coords[:, 1])
    d1 = float(ys[1] - ys[0])
    w_wall = model.omega_wall(nu, d1)

    #  Analytic log-layer seed, scaled down.
    d_safe = np.maximum(d_wall, d1)
    k_eq = u_tau ** 2 / np.sqrt(model.BETA_STAR)
    w_eq = u_tau / (np.sqrt(model.BETA_STAR) * model.KAPPA * d_safe)
    k = seed_frac * np.full(mesh.n_nodes, k_eq)
    w = np.maximum(seed_frac * w_eq, model.FLOOR_W)
    k[wall] = 0.0
    w[wall] = w_wall

    u = np.zeros(maps.n_dofs)
    dt_k = 0.02
    dt_w = 0.02

    for outer in range(1, max_outer + 1):
        #  ---- momentum with the current eddy viscosity ------------------
        mu_t_asm, mu_t = _turb_viscosity(
            model, mesh, maps, u, mu, mu_mode, s_mode, d_wall=d_wall, k=k, w=w)
        u_new, _ = slv.picard_solve(
            mesh, maps, _mu_eff(mu, mu_t_asm), Formulation.MIXED, bc, rho=1.0,
            body_force=(fx, 0.0), max_iter=3,
            tol_increment=1e-12, tol_residual=1e-11,
            tau_scale=0.0, stress_div=stress_div, periodic=periodic,
            u_init=u, verbose=False)

        #  ---- k and omega on the updated velocity -----------------------
        kc, wc = model.coefficient_fns(mesh, maps, u_new, k, w, mu, rho=1.0,
                                       wall_distance=d_wall)
        Ak, bk = sc.assemble_scalar_gp(mesh, maps, kc, u_new, k,
                                       tau_scale=0.0, dt=dt_k, phi_old=k)
        bck = asm.DirichletBC(wall_nodes, np.zeros(wall_nodes.size),
                              mesh.n_nodes)
        k_new = _solve_scalar(Ak, bk, bck, periodic_s)

        Aw, bw = sc.assemble_scalar_gp(mesh, maps, wc, u_new, w,
                                       tau_scale=0.0, dt=dt_w, phi_old=w)
        bcw = asm.DirichletBC(wall_nodes,
                              np.full(wall_nodes.size, w_wall), mesh.n_nodes)
        w_new = _solve_scalar(Aw, bw, bcw, periodic_s)

        #  POSITIVITY FLOORS, not clips to zero.  The SA experience established
        #  why: production is linear in the transported variable, so a node set to
        #  exactly zero has exactly zero production and can never recover -- the
        #  clip turns an unstable fixed point into an absorbing one.
        k_new = np.maximum(k_new, model.FLOOR_K)
        w_new = np.maximum(w_new, model.FLOOR_W)
        k_new[wall] = 0.0
        w_new[wall] = w_wall

        d_k = np.linalg.norm(k_new - k) / max(np.linalg.norm(k_new), 1e-30)
        d_w = np.linalg.norm(w_new - w) / max(np.linalg.norm(w_new), 1e-30)
        k, w, u = k_new, w_new, u_new

        if verbose and (outer <= 3 or outer % 50 == 0):
            print(f"    outer {outer:3d} | d_k {d_k:.2e} | d_w {d_w:.2e} | "
                  f"nu_t/nu max {mu_t.max() / mu:.2f}")
        if max(d_k, d_w) < tol and outer > 10:
            break
        dt_k = min(dt_k * 1.08, 200.0)
        dt_w = min(dt_w * 1.08, 200.0)

    dudx, dudy, dvdx, dvdy = rans.velocity_gradients(mesh, maps, u)
    S = rans.strain_magnitude(dudx, dudy, dvdx, dvdy)
    mu_t = model.eddy_viscosity(k, w, S, d_wall, nu, rho=1.0)
    return u, mu_t, dict(outer=outer, converged=max(d_k, d_w) < tol,
                         k=k, omega=w)


def _nodal_volume(mesh, maps):
    """Area-weighted nodal volume, for turning a nodal sink into a diagonal.

    The lumped mass diagonal:  V_a = INT N_a dOmega.  Using it here keeps the
    sink term dimensionally consistent with the assembled operator, which
    integrates every other term over the element.
    """
    etype = maps.vel_etype
    xy = mesh.element_coords()
    pts, wts = etype.default_rule("mass")
    N, dN = etype.evaluate_at(pts)
    V = np.zeros(mesh.n_nodes)
    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dN[g])
        np.add.at(V, mesh.connect, np.einsum("e,a->ea", wts[g] * detJ, N[g]))
    return V


MODELS = {
    "mixing_length": (solve_mixing_length, "mixing-length (0 equations)", False),
    "sa": (solve_spalart_allmaras, "Spalart-Allmaras (1 equation)", True),
    "sst": (solve_sst_logw, "k-omega SST, log(omega) + Newton (2 eq.)", True),
    #  The segregated omega path, kept so the failure is a measurement rather
    #  than a claim: it relaminarises to nu_t/nu = 0 on this case.
    "sst_segregated": (solve_sst, "k-omega SST, segregated omega (2 eq.)", True),
    #  Wilcox k-omega through the SAME driver, so the only differences from
    #  "sst" are F1 == 1 and the absent shear-stress limiter.
    "k_omega": (_solve_wilcox, "k-omega Wilcox, log(omega) + Newton (2 eq.)",
                True),
}


def run(model_key="mixing_length", re_tau=395.0, ny_half=48, nx=16,
        element="P2", yplus_first=1.0, mu_mode="gauss", stress_div=True,
        s_mode="gauss", ends="periodic", verbose=True):
    """Run one closure through the channel gate and report the verdict.

    ``mu_mode``, ``stress_div``, ``s_mode`` and ``ends`` select how the eddy
    viscosity reaches the momentum equation and how the streamwise ends are
    treated; see the section comment at the top of this file.  The defaults are
    the corrected path.  The previous behaviour is ``mu_mode="element",
    stress_div=False, s_mode="nodal", ends="traction_free"``, retained so the
    change is a measurement rather than an assertion.

    ``ends="periodic"`` IS THE DEFAULT NOW, and it is the substantive change.  A
    fully-developed channel is streamwise-periodic; the traction-free ends this
    driver used invent a boundary in the one direction where the physics has none.
    ``verification.operators`` measures the cost -- with the correct
    stress-divergence viscous operator, a traction-free end imposes zero wall
    shear, giving 6.5e-2 error against the exact parabola and NOT converging,
    versus 2.8e-14 once the ends are identified.
    """
    solve_fn, label, is_transported = MODELS[model_key]
    u_tau = 1.0

    mesh, nu, delta = ch.channel_mesh(re_tau, u_tau=u_tau, ny_half=ny_half,
                                      nx=nx, element=element,
                                      yplus_first=yplus_first)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
    mu = nu
    fx = u_tau ** 2 / delta
    d_wall = rans.wall_distance_field(mesh)
    bc = ch.channel_bcs(mesh, maps)

    #  ---- streamwise end treatment ------------------------------------
    pc = pcs = None
    if ends == "periodic":
        #  THE PRESSURE MUST BE PINNED.  Identifying the x-ends removes the
        #  outflow, so nothing sets the pressure datum and the system acquires the
        #  same hydrostatic null space as an enclosed cavity.  Pinned BEFORE the
        #  reduction, because afterwards the pinned dof may not have its own
        #  column any more.
        bc = asm.pin_pressure(maps, bc, node=0, value=0.0)
        pc = asm.periodic_pairs_x(mesh, maps, bc=bc)
        #  The turbulence variables live on a NODE-sized system and need their
        #  own constraint.  Their wall Dirichlet set is built inside each solver,
        #  so no bc is passed here; the wall nodes are not on the x-faces except
        #  at the four corners, and those are harmless as slaves because both
        #  ends carry the same wall value.
        pcs = asm.periodic_scalar_x(mesh)
    elif ends != "traction_free":
        raise ValueError(f"unknown end treatment '{ends}'; expected "
                         f"'periodic' or 'traction_free'")

    ys = np.unique(mesh.coords[:, 1])
    yplus_actual = (ys[1] - ys[0]) * u_tau / nu

    if verbose:
        print("=" * 78)
        print(f"  TURBULENT CHANNEL VERIFICATION -- {label}")
        print("=" * 78)
        print(f"  Re_tau = {re_tau:g}   u_tau = {u_tau:g}   "
              f"nu = {nu:.4e}   f_x = {fx:.4f}")
        print(f"  mesh: {mesh.n_nodes} nodes, {element} elements, "
              f"{2 * ny_half} cells across the channel")
        print(f"  first off-wall node: y+ = {yplus_actual:.2f}")
        print(f"  mu_t -> assembly: {mu_mode}   viscous operator: "
              f"{'stress-divergence' if stress_div else 'Laplacian'}   "
              f"strain rate: {s_mode}")
        print(f"  x-ends: {ends}"
              + (f"   ({len(pc)} velocity/pressure pairs, {len(pcs)} scalar)"
                 if pc is not None else ""))
        print("-" * 78)
        print("  solving (coupled momentum <-> turbulence) ...")

    t0 = time.time()
    u, mu_t, info = solve_fn(mesh, maps, mu, fx, u_tau, d_wall, bc,
                             mu_mode=mu_mode, stress_div=stress_div,
                             s_mode=s_mode, periodic=pc, periodic_s=pcs,
                             verbose=verbose)
    cpu = time.time() - t0

    #  ---- diagnostics --------------------------------------------------
    y, uu, xmid = ch.extract_profile(mesh, maps, u)
    fb = ch.force_balance_check(y, uu, mu, u_tau)
    yp = y * u_tau / nu
    up = uu / u_tau
    kappa, B, n_fit, mask = ch.fit_log_law(yp, up, re_tau=re_tau)
    dev = (float(np.max(np.abs(up[mask] - ch.log_law(yp[mask]))))
           if mask.any() else float("nan"))

    kappa_ok = np.isfinite(kappa) and abs(kappa - ch.KAPPA) < KAPPA_TOL
    B_ok = np.isfinite(B) and abs(B - ch.B_LOG) < B_TOL
    nut_max = float(mu_t.max() / mu)
    #  IS THE FIELD EVEN x-UNIFORM?  Everything above is read from ONE mid-domain
    #  column, which is only meaningful for a fully-developed field.  At Re_tau 2000
    #  the SST solution had max|v|/max|u| = 1.45e-01 and an x-spread of 1.28 -- while
    #  the periodic constraint was satisfied exactly -- so a column profile there was
    #  meaningless and its force balance was chased as a solver defect through six
    #  refuted hypotheses.  This is a PREREQUISITE for the other checks, not another
    #  one alongside them.
    fd = ch.fully_developed_check(mesh, maps, u)
    #  The aspect ratio is the CAUSE of the x-uniformity failure above, so it is
    #  reported alongside it.  It is not in `passed`: a mesh can be badly shaped and
    #  still produce a usable answer at low Reynolds number, and fd["ok"] already
    #  catches the consequence.  Reporting it turns "not developed" from a symptom
    #  into a diagnosis the reader can act on.
    ar = ch.aspect_ratio_check(mesh)
    passed = bool(kappa_ok and B_ok and fb["rel_error"] < 0.02
                  and nut_max > 1.0 and yplus_actual < 5.0 and fd["ok"])

    res = dict(model=label, re_tau=re_tau, kappa=kappa, B=B, n_fit=n_fit,
               max_dev=dev, force_balance=fb, nut_ratio_max=nut_max,
               fully_developed=fd, aspect=ar,
               u_centre_plus=float(up[-1]), yplus_first=yplus_actual,
               kappa_ok=kappa_ok, B_ok=B_ok, kappa_tol=KAPPA_TOL,
               B_tol=B_TOL, passed=passed, cpu=cpu,
               outer=info["outer"], transported=is_transported,
               mu_mode=mu_mode, stress_div=stress_div, s_mode=s_mode,
               ends=ends)

    if verbose:
        #  REPORT THE SOLVER OUTCOME, DO NOT ASSERT IT.  This line used to print
        #  "converged in N outer iterations" unconditionally, without consulting
        #  info["converged"] -- so a run that exhausted max_outer, or whose march
        #  stalled, announced convergence anyway.  That is the same false-pass
        #  shape as the increment-only test inside the driver, one level up.
        cvg = info.get("converged")
        if cvg is None:
            state = f"finished {info['outer']} outer iterations"
        elif cvg:
            state = f"converged in {info['outer']} outer iterations"
        elif info.get("cycling"):
            #  A detected limit cycle is a DIFFERENT outcome from "ran out of
            #  iterations", and saying so matters: any quantity read from the
            #  final state depends on the parity of the last iteration.
            state = (f"LIMIT CYCLE detected after {info['outer']} outer "
                     f"iterations (increment {info.get('increment', float('nan')):.2e}"
                     " -- the final state is one PHASE of an oscillation)")
        elif info.get("stalled"):
            state = f"STALLED after {info['outer']} outer iterations"
        else:
            state = (f"DID NOT CONVERGE in {info['outer']} outer iterations"
                     " (limit reached)")
        #  Name WHICH loop failed.  "DID NOT CONVERGE" alone sends the reader to
        #  the turbulence solve by default, and at high Reynolds number it was
        #  momentum that had not converged while the turbulence residual sat at
        #  round-off.
        fbv = info.get("force_balance")
        if fbv is not None and np.isfinite(fbv) and fbv >= 2e-2:
            state += f" [momentum out of balance: {fbv:.2e}]"
        extra = ""
        if np.isfinite(info.get("steady_residual", float("nan"))):
            extra = f", steady |R| {info['steady_residual']:.2e}"
        elif info.get("dt_final") is not None:
            #  No steady residual means the increment never fell below tol, so the
            #  test was never reached -- say so rather than leave a blank.
            extra = (f", dt {info['dt_final']:.2e}, steady |R| not evaluated"
                     " (increment never met tol)")
        print(f"  {state} ({cpu:.1f} s){extra}")
        ch.report(res)
        #  State what the result actually verifies.  For a model whose kappa is a
        #  coefficient rather than an output, a matching kappa is a calibration
        #  check and nothing more, and saying so is the difference between a
        #  report and a claim.
        if is_transported:
            print("  INTERPRETATION: kappa is an OUTPUT of the transport")
            print("  balance for this closure, so recovering it tests every")
            print("  model constant jointly. This is a model validation.")
        else:
            print("  INTERPRETATION: kappa is an INPUT to this closure")
            print("  (l_m = kappa*y), so its recovery confirms the harness, the")
            print("  wall distance and the coupled solve -- NOT the model. B is")
            print("  the informative number here, since it is not prescribed.")
        print("=" * 78)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Turbulent channel log-law verification (UnifiedSolver)")
    ap.add_argument("--model", default="mixing_length",
                    choices=sorted(MODELS) + ["all"])
    ap.add_argument("--re-tau", type=float, default=395.0,
                    help="friction Reynolds number (DNS data at 180/395/590)")
    ap.add_argument("--ny", type=int, default=48,
                    help="cells across each half channel")
    ap.add_argument("--nx", type=int, default=16)
    ap.add_argument("--element", default="P2", choices=["P1", "P2"])
    ap.add_argument("--yplus", type=float, default=1.0,
                    help="target y+ of the first off-wall node")
    ap.add_argument("--mu-mode", default="gauss",
                    choices=["gauss", "element"],
                    help="where mu_eff is evaluated for the momentum assembly "
                         "(default gauss; 'element' is the old nearest-node "
                         "centroid path, kept for comparison)")
    ap.add_argument("--laplacian", action="store_true",
                    help="use the Laplacian viscous form instead of the "
                         "stress-divergence one. Wrong for variable mu; kept so "
                         "the difference can be measured")
    ap.add_argument("--s-mode", default="gauss", choices=["gauss", "nodal"],
                    help="strain rate at the quadrature point, or recovered "
                         "nodally and interpolated (default gauss)")
    ap.add_argument("--ends", default="periodic",
                    choices=["periodic", "traction_free"],
                    help="streamwise end treatment. A fully-developed channel "
                         "IS periodic; traction_free invents a boundary there "
                         "and is kept only for comparison")
    ap.add_argument("--legacy", action="store_true",
                    help="shorthand for the pre-fix path: --mu-mode element "
                         "--laplacian --s-mode nodal --ends traction_free")
    args = ap.parse_args(argv)

    if args.legacy:
        args.mu_mode, args.laplacian, args.s_mode = "element", True, "nodal"
        args.ends = "traction_free"

    keys = sorted(MODELS) if args.model == "all" else [args.model]
    results = []
    for k in keys:
        results.append(run(k, re_tau=args.re_tau, ny_half=args.ny, nx=args.nx,
                           element=args.element, yplus_first=args.yplus,
                           mu_mode=args.mu_mode,
                           stress_div=not args.laplacian,
                           s_mode=args.s_mode, ends=args.ends))
        print()

    if len(results) > 1:
        print("=" * 78)
        print("  SUMMARY")
        print("=" * 78)
        print(f"  {'closure':<32} {'kappa':>8} {'B':>8} {'nu_t/nu':>9} {'verdict':>9}")
        print("  " + "-" * 70)
        for r in results:
            print(f"  {r['model']:<32} {r['kappa']:>8.4f} {r['B']:>8.3f} "
                  f"{r['nut_ratio_max']:>9.1f} "
                  f"{'PASS' if r['passed'] else 'FAIL':>9}")
        print(f"  reference: kappa = {ch.KAPPA:g}, B = {ch.B_LOG:g}")
        print("=" * 78)

    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
