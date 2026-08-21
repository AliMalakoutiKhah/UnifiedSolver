# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.solver -- NONLINEAR SOLUTION, LINEAR ALGEBRA, FORCE POST-PROCESSING
================================================================================

WHAT THIS MODULE IS
-------------------
Everything between "the matrices are assembled" and "here are the numbers you
asked for":

    * the linear solve, direct or iterative;
    * Picard fixed-point iteration for the convective nonlinearity;
    * pseudo-transient continuation as a globalisation device;
    * drag and lift on an immersed body, by two independent methods.

THE NONLINEARITY, AND WHY PICARD
--------------------------------
The convective term (u.grad)u is quadratic in the unknown.  Two standard
linearisations:

    PICARD   freeze the ADVECTING velocity at the previous iterate,
             (u*.grad)u.  Each step is linear.  Converges LINEARLY, but from a
             wide basin.
    NEWTON   linearise fully, adding the reaction term (du.grad)u*.  Converges
             QUADRATICALLY, but only near the solution.

Picard is implemented here because robustness matters more than iteration count
for a solver whose configuration space is this wide: a method that converges
slowly from a poor guess is more useful than one that converges fast or not at
all.  The textbook-endorsed pattern is Picard first, Newton for the tail; the
hook for that is noted where it would go.  [Kelley95] [ZTN14]

WHAT PSEUDO-TRANSIENT CONTINUATION ACTUALLY DOES
------------------------------------------------
At higher Reynolds number the steady problem may be hard to reach directly.
Adding a fictitious time derivative,

    (M/dt + K) u = (M/dt) u_old,

makes each system more diagonally dominant, hence better conditioned and always
solvable.  Marching dt upward recovers the true steady problem as dt -> infinity.
It is a globalisation strategy, not a physical model: the intermediate iterates
are not a time history and should never be reported as one.  [KellyKeyes98]

A SUBTLETY THAT BIT THE EARLIER SOLVERS IN THIS PROJECT
-------------------------------------------------------
The residual used to declare convergence must be the STEADY residual, assembled
separately.  Evaluating K.dot(u) with the K from the pseudo-transient system
returns, identically, the increment scaled by M/dt -- so it shrinks as dt grows
for reasons having nothing to do with solution quality, and a convergence gate
built on it can never bind.  ``steady_residual`` below assembles the steady
operator explicitly, at the accepted iterate, for exactly this reason.

References
----------
[Kelley95]        Picard vs Newton, convergence theory
[KellyKeyes98]    pseudo-transient continuation
[Saad03]          GMRES, ILU preconditioning
[Davis06]         sparse LU
[ReddyGartling10] consistent reaction forces for drag/lift
[SchaferTurek96]  the cylinder benchmark and its reference values

Author: Ali Malakouti Khah
================================================================================
"""

import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve, gmres, spilu, LinearOperator

from . import assembly as asm
from . import elements as el
from ..config import Formulation, LinearSolver


# =============================================================================
#  SECTION 1 -- LINEAR SOLVE
# =============================================================================

def solve_linear(A, b, method=LinearSolver.SPSOLVE, tol=1e-10, verbose=False):
    """Solve A x = b by a sparse direct factorisation or preconditioned GMRES.

    SPSOLVE is the default: a sparse LU factorisation, exact to round-off, with
    no parameters to tune.  Its cost grows superlinearly with problem size, so it
    becomes the bottleneck for long transient runs.  [Davis06]

    GMRES_ILU exists for that case.  Two cautions, both encoded below:

      * The system here is non-symmetric (convection) and can be poorly
        conditioned (a large penalty), so an UNPRECONDITIONED Krylov method is a
        poor bet.  ILU is applied always, never optional.
      * An iterative solve introduces a tolerance, which is a new error source.
        If it is not markedly tighter than the nonlinear tolerance, the outer
        iteration stalls on linear-solver error and the reported residual
        measures the preconditioner rather than the physics.  The validity oracle
        enforces that relationship at configuration time.  [Saad03]

    MEASURED BEHAVIOUR, AND WHEN THIS IS ACTUALLY WORTH USING
    ---------------------------------------------------------
    Exercised on the cylinder benchmark, P2/P1, 29,675 dofs, nnz = 515,634:

        spsolve total          0.52 s
        ILU factorisation      0.46 s
        GMRES (3 iterations)   0.05 s
        GMRES total            0.51 s
        agreement with direct  5.7e-11

    So at this size the two are TIED, and the reason is worth stating plainly:
    the ILU factorisation costs almost exactly what the full LU costs, because
    the preconditioner is filling to 10.6x the original sparsity.  Only 3 GMRES
    iterations are then needed, which means the preconditioner is doing nearly
    all the work -- it is very nearly a direct solve wearing a Krylov hat.

    GMRES therefore buys nothing on a problem this size, and the whole 26 s
    benchmark run is dominated by the 19 OUTER Picard iterations, not by the
    linear algebra.  It becomes worthwhile only where the factorisation cost
    genuinely dominates:

      * much larger systems, where direct-solver fill grows superlinearly;
      * transient runs, where thousands of steps each need a solve;
      * cases where a cheaper preconditioner (larger drop_tol) still converges,
        trading GMRES iterations for factorisation time.

    The default therefore remains SPSOLVE.  Choosing the iterative path on a
    small steady problem would be cargo-culting a performance idea into a regime
    where it does not apply.
    """
    A = A.tocsc()

    if method is LinearSolver.SPSOLVE:
        return spsolve(A, b), dict(method="spsolve", iterations=1)

    if method is LinearSolver.GMRES_ILU:
        #  drop_tol / fill_factor trade preconditioner cost against quality.
        #  These values are a common starting point, not a derived optimum.
        ilu = spilu(A, drop_tol=1e-5, fill_factor=12)
        M = LinearOperator(A.shape, ilu.solve)
        it = {"n": 0}

        def count(_):
            it["n"] += 1

        x, info = gmres(A, b, M=M, rtol=tol, restart=200, maxiter=2000,
                        callback=count)
        if info != 0:
            raise RuntimeError(
                f"GMRES failed to converge (info = {info}) after "
                f"{it['n']} iterations. Either tighten the preconditioner "
                f"(smaller drop_tol) or fall back to LinearSolver.SPSOLVE.")
        return x, dict(method="gmres+ilu", iterations=it["n"])

    raise KeyError(f"unknown linear solver {method}")


# =============================================================================
#  SECTION 2 -- STEADY RESIDUAL
# =============================================================================

def steady_residual(mesh, maps, u_sol, mu, formulation, lam=None, rho=1.0,
                    body_force=None, bc=None, convection=True,
                    conv_form="standard", tau_scale=1.0, stress_div=False,
                    periodic=None):
    """Relative norm of the STEADY residual  R(u) = A_steady(u) u - F.

    Assembled independently of any pseudo-transient term, and evaluated at the
    ACCEPTED iterate.  See the module docstring for why that separation is
    essential rather than merely tidy.

    Restricted to the FREE degrees of freedom: rows belonging to constrained dofs
    carry the reaction force needed to hold the boundary condition, which is not
    a residual and does not go to zero.

    ``stress_div`` MUST match the solve, for the same reason ``tau_scale`` must:
    the residual has to measure the operator being solved.  The tau_scale
    mismatch documented in ``picard_solve`` -- increment 6.7e-7 against a
    residual sitting flat at 1.54e-4 -- is exactly what a stress_div mismatch
    would produce, and with a variable viscosity the two operators differ by
    more than stabilisation does.

    ``periodic`` MUST also match, and for a sharper reason than the other two.
    On a periodic mesh the residual at a slave dof does NOT go to zero
    individually -- only the SUM of the slave row and its master row does,
    because that sum is the row the reduced system actually solved.  Measuring
    the unreduced residual would therefore report a permanent floor at the size
    of the individual half-rows and convergence could never be declared, which
    looks exactly like a stalled iteration.  ``T^T r`` performs that summation.
    """
    A, F = assemble_full(mesh, maps, u_sol, mu, formulation, lam=lam, rho=rho,
                         body_force=body_force, convection=convection,
                         conv_form=conv_form, tau_scale=tau_scale,
                         stress_div=stress_div)
    r = A.dot(u_sol) - F
    if periodic is not None:
        #  Reduce BOTH the residual and the scale, so the norm and its
        #  normalisation live in the same space.
        r = periodic.T.T @ r
        F = periodic.T.T @ F
        if bc is not None:
            free = bc.free[periodic.kept]
            r, F = r[free], F[free]
        return float(np.linalg.norm(r)
                     / (np.linalg.norm(F) if np.linalg.norm(F) > 1e-30 else 1.0))
    if bc is not None:
        r = r[bc.free]
        scale = np.linalg.norm(F[bc.free])
    else:
        scale = np.linalg.norm(F)
    return float(np.linalg.norm(r) / (scale if scale > 1e-30 else 1.0))


def assemble_full(mesh, maps, u_sol, mu, formulation, lam=None, rho=1.0,
                  body_force=None, convection=True, conv_form="standard",
                  dt=None, tau_scale=1.0, stress_div=False, beta=1.0,
                  grad_div=0.0):
    """Assemble the full steady (or pseudo-transient) system at an iterate.

    This is the single place where a formulation is turned into a matrix, so the
    Stokes assembly, the Picard iteration and the residual evaluation cannot
    drift apart -- a class of bug that is very hard to see, because each piece
    looks correct in isolation.
    """
    nvn = maps.vel_etype.n_nodes
    Ne = maps.Ne

    #  ---- viscous + convective velocity block --------------------------
    #  STRESS-DIVERGENCE vs LAPLACIAN, and why it is not a free choice.
    #  The Laplacian form  INT mu grad w : grad u  drops the transpose term of the
    #  strain rate.  Those dropped terms integrate to zero ONLY when mu is
    #  constant.  With a spatially varying viscosity -- a two-phase interface
    #  across which mu jumps by a factor of 10, say -- they do not vanish, and the
    #  Laplacian form is then solving a different problem.
    #
    #  The flag defaults False so every previously verified single-phase result is
    #  unchanged; multiphase sets it True.
    if stress_div:
        A_vv = asm.stress_divergence_matrix(maps, mu)
    else:
        Kv = asm.viscous_matrix(maps, mu)
        A_vv = np.zeros((Ne, 2 * nvn, 2 * nvn))
        A_vv[:, 0::2, 0::2] = Kv
        A_vv[:, 1::2, 1::2] = Kv

    if convection:
        C = asm.convection_matrix(maps, u_sol[:maps.n_eval_dofs], rho, conv_form)
        A_vv[:, 0::2, 0::2] += C
        A_vv[:, 1::2, 1::2] += C

        #  SUPG.  The stabilisation parameter needs the current velocity, so it
        #  is recomputed every iteration -- tau is not a constant of the mesh.
        tau, _ = asm.tau_supg(maps, u_sol[:maps.n_eval_dofs], mu, rho, dt)
        S = asm.supg_matrix(maps, u_sol[:maps.n_eval_dofs], tau_scale * tau, rho)
        A_vv[:, 0::2, 0::2] += S
        A_vv[:, 1::2, 1::2] += S

    #  ---- grad-div stabilisation ---------------------------------------
    #  Applied BEFORE the formulation branch so a formulation added later cannot
    #  silently miss it.  Default 0.0 leaves every previously verified result
    #  bit-identical.
    #
    #  REFUSED for PENALTY rather than ignored: there lam already multiplies the
    #  same bilinear form INT (div u)(div v), with a large coefficient and reduced
    #  integration, so a second copy would be meaningless.  A caller who asks for
    #  grad-div and silently gets none would be measuring the wrong thing.
    if grad_div:
        if formulation is Formulation.PENALTY:
            raise ValueError(
                "grad_div is not meaningful with the PENALTY formulation: lam "
                "already multiplies INT (div u)(div v), with a large coefficient "
                "and reduced integration. Use MIXED or SUPG_PSPG, or lam alone.")
        A_vv = A_vv + asm.grad_div_matrix(maps, grad_div)

    blocks = {}

    if formulation is Formulation.PENALTY:
        A_vv = A_vv + asm.penalty_matrix(maps, lam)
        blocks["vv"] = A_vv

    elif formulation in (Formulation.MIXED, Formulation.SUPG_PSPG,
                         Formulation.ARTIFICIAL_COMPRESSIBILITY):
        B = asm.gradient_matrix(maps)
        blocks["vv"] = A_vv
        blocks["pv"] = B
        blocks["vp"] = np.transpose(B, (0, 2, 1))

        if formulation is Formulation.ARTIFICIAL_COMPRESSIBILITY:
            #  Chorin's artificial compressibility [Chorin67]: the incompressibility
            #  constraint div(u) = 0 is relaxed to
            #
            #      (1/beta) dp/dt + div(u) = 0
            #
            #  where beta is an artificial sound speed squared.  Discretised with
            #  backward Euler this puts  (1/beta) INT N_a N_b / dt  on the
            #  pressure-pressure block, which has THREE effects at once:
            #
            #    * the (2,2) block is no longer zero, so the system is a definite
            #      saddle point instead of an indefinite one and the inf-sup
            #      condition no longer binds -- equal-order pairs become legal,
            #      exactly as with PSPG, but from a different mechanism;
            #    * at the steady state the pseudo-time derivative vanishes and
            #      div(u) = 0 is recovered EXACTLY, so the converged answer IS the
            #      incompressible answer, whatever beta was;
            #    * beta sets the pseudo-acoustic speed, and with it the transient
            #      that must be marched out before the steady state appears.
            #
            #  The pressure mass matrix is assembled on the P1 pressure space
            #  here rather than reused from the velocity mass matrix, because the
            #  two spaces need not coincide (Taylor-Hood pairs).
            if dt is None or dt <= 0.0:
                raise ValueError(
                    "ARTIFICIAL_COMPRESSIBILITY is a pseudo-transient "
                    "formulation: it needs a pseudo-timestep dt. The (1/beta) "
                    "dp/dt term vanishes for dt -> infinity, at which point the "
                    "system reverts to the indefinite incompressible one.")
            M_p = asm.pressure_mass_matrix(maps)
            blocks["pp"] = M_p / dt / beta

        if formulation is Formulation.SUPG_PSPG:
            #  PSPG parameter.  With convection present the full multiscale tau
            #  is appropriate; in the Stokes limit it reduces to the diffusive
            #  branch h^2/(4 nu), which is the standard Stokes PSPG parameter.
            if convection:
                tau_p, _ = asm.tau_supg(maps, u_sol[:maps.n_eval_dofs], mu, rho, dt)
            else:
                tau_p = asm.tau_pspg_stokes(maps, mu, rho)
            _, L = asm.pspg_matrices(maps, tau_scale * tau_p)
            #  NEGATED to match the sign B carries; see pspg_matrices.
            blocks["pp"] = -L
    else:
        raise NotImplementedError(
            f"formulation {formulation.value} not yet implemented")

    A = maps.scatter(blocks)

    F = np.zeros(maps.n_dofs)
    if body_force is not None:
        F[:maps.n_vel_dofs] += asm.body_force_vector(maps, body_force, rho)
    return A, F


# =============================================================================
#  SECTION 3 -- PICARD ITERATION WITH PSEUDO-TRANSIENT CONTINUATION
# =============================================================================

def picard_solve(mesh, maps, mu, formulation, bc, lam=None, rho=1.0,
                 body_force=None, conv_form="standard",
                 max_iter=100, tol_increment=1e-6, tol_residual=1e-5,
                 omega0=0.7, omega_min=0.1, omega_max=1.0,
                 ptc=True, dt0=1.0, dt_growth=1.6, dt_max=1e8,
                 linear_solver=LinearSolver.SPSOLVE, linear_tol=1e-10,
                 u_init=None, tau_scale=1.0, stress_div=False, periodic=None,
                 verbose=True):
    """Solve the steady Navier-Stokes system by Picard iteration.

    Returns (solution_vector, history_dict).

    Convergence requires BOTH a small increment AND a small steady residual.
    Requiring only the increment is a known trap: under heavy under-relaxation
    the increment becomes small because the step was damped, not because the
    equations are satisfied.

    The under-relaxation factor is adapted from the residual trend -- damped when
    the residual grows, relaxed back when it falls.  NOTE that this adaptive
    SCHEDULE is an engineering construction: the literature gives the relaxation
    form but no closed-form adaptation law, so it is presented as an
    implementation choice rather than attributed to a source.

    ``stress_div`` SELECTS THE VISCOUS OPERATOR, and for a variable viscosity it
    is not a preference.  The Laplacian form drops the transpose part of the
    strain rate, and those terms integrate to zero only when mu is constant.  A
    turbulent run has nu_t/nu ~ 60 varying as kappa*y across the first few
    elements, so with stress_div=False the solve is answering a different
    question from the one written down.  It was previously unreachable from this
    routine, which meant every turbulence result in the project was obtained
    with the wrong operator; multiphase set it True by calling ``assemble_full``
    directly.  Default stays False so every verified constant-viscosity result
    is bit-for-bit unchanged.

    ``periodic`` is an ``assembly.PeriodicConstraint`` identifying slave dofs
    with masters.  When given, every linear solve is performed on the REDUCED
    system and the solution is prolonged back, so the returned vector is always
    full-length and no caller needs to know.  The residual is reduced too; see
    ``steady_residual`` for why the unreduced one would never converge.

    THE ORDER IS DIRICHLET FIRST, THEN THE PERIODIC REDUCTION, throughout.  The
    reverse order would reduce a system and then try to pin dofs that no longer
    have their own columns.  ``periodic_pairs_x`` is given the same ``bc`` so it
    can drop pairs whose slave is already pinned -- the channel's four corner
    nodes, which sit on a wall and on a periodic face at once.
    """
    t0 = time.time()

    #  ---- the constrained linear solve, in one place --------------------
    #  Dirichlet elimination then (optionally) the periodic reduction, solve,
    #  and prolong back to full length.  Factored out because it happens twice --
    #  the Stokes seed and every Picard step -- and an inconsistency between
    #  those two would present as a bad initial guess rather than as a bug.
    def _solve_constrained(A, F):
        Abc, Fbc = bc.apply(A, F)
        if periodic is None:
            return solve_linear(Abc, Fbc, linear_solver, linear_tol)
        Ar, Fr = periodic.apply(Abc, Fbc)
        x_red, lin = solve_linear(Ar, Fr, linear_solver, linear_tol)
        return periodic.prolong(x_red), lin

    #  ---- initial guess: the Stokes solution ---------------------------
    #  Picard needs a reasonable starting point, and the natural parameter-free
    #  choice is the Stokes problem -- linear, symmetric (with the penalty),
    #  solved in one factorisation, and already satisfying every boundary
    #  condition.  Starting from rest instead can leave derived quantities badly
    #  under-converged even when the velocity increment looks small.
    if u_init is None:
        A0, F0 = assemble_full(mesh, maps, np.zeros(maps.n_dofs), mu,
                               formulation, lam=lam, rho=rho,
                               body_force=body_force, convection=False,
                               stress_div=stress_div)
        u, _ = _solve_constrained(A0, F0)
        if verbose:
            print(f"    Stokes seed computed "
                  f"({time.time() - t0:.2f} s)")
    else:
        u = np.asarray(u_init, dtype=float).copy()

    hist = dict(increment=[], residual=[], omega=[], dt=[])
    omega = omega0
    dt = dt0 if ptc else None
    prev_res = None
    converged = False

    for it in range(1, max_iter + 1):
        u_old = u.copy()

        A, F = assemble_full(mesh, maps, u_old, mu, formulation, lam=lam,
                             rho=rho, body_force=body_force, convection=True,
                             conv_form=conv_form, dt=dt, tau_scale=tau_scale,
                             stress_div=stress_div)

        if ptc:
            #  Add the fictitious time term on the VELOCITY block only: the
            #  continuity equation has no time derivative in an incompressible
            #  formulation, so adding mass there would be wrong.
            M = asm.mass_matrix(maps, rho)
            nvn = maps.vel_etype.n_nodes
            M_vv = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
            M_vv[:, 0::2, 0::2] = M
            M_vv[:, 1::2, 1::2] = M
            Mg = maps.scatter({"vv": M_vv})
            A = A + Mg / dt
            F = F + Mg.dot(u_old) / dt

        u_new, lin = _solve_constrained(A, F)

        #  Under-relaxed update.
        u = (1.0 - omega) * u_old + omega * u_new

        #  Increment norm, measured on the accepted step.
        denom = np.linalg.norm(u)
        inc = float(np.linalg.norm(u - u_old) / (denom if denom > 1e-30 else 1.0))

        #  Steady residual at the ACCEPTED iterate, assembled independently.
        #
        #  tau_scale AND stress_div MUST both be forwarded.  The residual has to
        #  measure the SAME operator that is being solved; if the two disagree,
        #  the residual plateaus at the difference between them and convergence
        #  can never be declared no matter how small the increment becomes.
        #  That happened: with tau_scale = 0 in the solve but the default 1.0
        #  here, the increment fell to 6.7e-7 while the residual sat flat at
        #  1.54e-4 for every iteration -- a signature worth recognising, because
        #  it looks like slow convergence and is actually an inconsistency.
        res = steady_residual(mesh, maps, u, mu, formulation, lam=lam, rho=rho,
                              body_force=body_force, bc=bc, convection=True,
                              conv_form=conv_form, tau_scale=tau_scale,
                              stress_div=stress_div, periodic=periodic)

        hist["increment"].append(inc)
        hist["residual"].append(res)
        hist["omega"].append(omega)
        hist["dt"].append(dt if dt is not None else np.inf)

        if verbose and (it <= 3 or it % 5 == 0):
            dts = f"{dt:.2e}" if dt is not None else "steady"
            print(f"    it {it:3d} | inc {inc:.3e} | res {res:.3e} | "
                  f"omega {omega:.2f} | dt {dts}")

        if not np.isfinite(inc) or not np.isfinite(res):
            raise RuntimeError(
                f"nonlinear iteration produced a non-finite norm at iteration "
                f"{it} (inc = {inc}, res = {res}). The iteration has diverged; "
                f"reduce omega0, enable PTC, or lower the Reynolds number.")

        if inc < tol_increment and res < tol_residual and it >= 2:
            converged = True
            if verbose:
                print(f"    CONVERGED in {it} iterations "
                      f"(inc {inc:.2e}, res {res:.2e})")
            break

        #  ---- adapt omega and dt from the residual trend ---------------
        grew = prev_res is not None and res > prev_res
        if prev_res is not None:
            omega = (max(omega_min, 0.5 * omega) if grew
                     else min(omega_max, 1.1 * omega))
        prev_res = res

        if ptc:
            #  On residual growth HOLD dt rather than shrink it.  tau contains a
            #  (2/dt)^2 term, so shrinking dt REDUCES the SUPG stabilisation at
            #  exactly the moment the iteration is struggling -- the opposite of
            #  the intended damping.
            if not grew:
                dt = min(dt * dt_growth, dt_max)

    hist["converged"] = converged
    hist["iterations"] = len(hist["increment"])
    hist["cpu"] = time.time() - t0
    if not converged and verbose:
        print(f"    NOT CONVERGED after {max_iter} iterations "
              f"(inc {hist['increment'][-1]:.2e}, "
              f"res {hist['residual'][-1]:.2e})")
    return u, hist


# =============================================================================
#  SECTION 4 -- PRESSURE RECOVERY
# =============================================================================

def recover_pressure(mesh, maps, u_sol, mu, formulation, lam=None):
    """Return a nodal pressure field.

    For a MIXED or stabilised formulation the pressure is already an unknown and
    is simply extracted.  For the PENALTY formulation it must be recovered from
    the constitutive relation

        p = -lambda div(u),

    evaluated at the REDUCED quadrature point -- the same point at which the
    penalty term was integrated.  Sampling anywhere else is inconsistent with the
    operator that produced the velocity.

    On the trustworthiness of the penalty pressure: the penalty formulation with
    selective reduced integration is algebraically the equal-order Q1/P0 pair,
    which does NOT satisfy inf-sup.  The recovered pressure can therefore carry
    chequerboard modes that nodal averaging smooths but does not remove.  Velocity
    and integral quantities such as drag are largely unaffected; POINTWISE
    pressure should be read with that caveat.  [GreshoSani00]
    """
    if formulation is not Formulation.PENALTY:
        p = u_sol[maps.p_offset:]
        full = np.zeros(mesh.n_nodes)
        full[:p.size] = p

        #  INTERPOLATE ONTO THE NODES THAT CARRY NO PRESSURE DOF.
        #
        #  For a Taylor-Hood pair the pressure lives on the vertices only, while
        #  the velocity space also has mid-side nodes.  Any consumer that indexes
        #  a nodal field by the FULL element connectivity -- the traction
        #  integral does exactly that -- would otherwise read a hard zero at
        #  every mid-side node.
        #
        #  That was a real bug, and an instructive one: the traction drag came
        #  out at 3.27 against a reaction-method 5.75 (a 76% gap) purely because
        #  half the pressure samples on each curved P2 edge were zero.  It did
        #  not show up on P1, where every node is a pressure node, so it looked
        #  like a P2 problem rather than a pressure-recovery problem.
        #
        #  The mid-side value is the average of its two parent vertices, which is
        #  exactly the P1 pressure interpolant evaluated at the edge midpoint --
        #  consistent with the space the pressure actually lives in, rather than
        #  inventing a higher-order reconstruction the discretisation does not
        #  support.
        if p.size < mesh.n_nodes and maps.n_p_nodes_per_elem:
            npn = maps.n_p_nodes_per_elem
            conn = mesh.connect
            acc = np.zeros(mesh.n_nodes)
            cnt = np.zeros(mesh.n_nodes)
            #  Triangles: mid-side k lies between vertices (k, k+1 mod 3).
            #  Quads: mid-side k lies between vertices (k, k+1 mod 4).
            n_mid = min(npn, conn.shape[1] - npn)
            for k in range(n_mid):
                a, b = k, (k + 1) % npn
                mid = conn[:, npn + k]
                np.add.at(acc, mid, 0.5 * (full[conn[:, a]] + full[conn[:, b]]))
                np.add.at(cnt, mid, 1.0)
            #  A Q2 centre node (index 8) has no single parent edge; use the mean
            #  of all four vertices.
            if conn.shape[1] == 9:
                ctr = conn[:, 8]
                np.add.at(acc, ctr, full[conn[:, :4]].mean(axis=1))
                np.add.at(cnt, ctr, 1.0)
            touched = cnt > 0
            full[touched] = acc[touched] / cnt[touched]
        return full

    etype = maps.vel_etype
    xy = mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "reduced")
    Jinv, detJ = el.jacobian_data(xy, dN[0])
    gxy = el.push_forward(Jinv, dN[0])

    Ue = u_sol[maps.lgdof_u]
    Ve = u_sol[maps.lgdof_v]
    div = (np.einsum("ea,ea->e", Ue, gxy[:, :, 0])
           + np.einsum("ea,ea->e", Ve, gxy[:, :, 1]))
    p_elem = -lam * div

    #  Area-weighted projection of the element-constant pressure onto nodes.
    area = wts[0] * detJ
    acc = np.zeros(mesh.n_nodes)
    wsum = np.zeros(mesh.n_nodes)
    np.add.at(acc, mesh.connect, (p_elem * area)[:, None])
    np.add.at(wsum, mesh.connect, area[:, None])
    wsum[wsum == 0] = 1.0
    p = acc / wsum
    #  The penalty pressure is determined only up to a constant when no outflow
    #  fixes the datum, so the mean is removed for comparability.
    return p - p.mean()


def mass_conservation(mesh, maps, u_sol):
    """Area-weighted RMS and maximum of the discrete divergence.

    Incompressibility is enforced only approximately -- exactly so for the
    penalty method, where the element divergence scales as 1/lambda, and to
    within the stabilisation for PSPG.  Because it is an approximation rather
    than an identity, it must be MEASURED rather than assumed.

    Area normalisation keeps the number comparable between domains of different
    size, which a bare L2 norm would not.
    """
    etype = maps.vel_etype
    xy = mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "reduced")
    Jinv, detJ = el.jacobian_data(xy, dN[0])
    gxy = el.push_forward(Jinv, dN[0])

    Ue = u_sol[maps.lgdof_u]
    Ve = u_sol[maps.lgdof_v]
    div = (np.einsum("ea,ea->e", Ue, gxy[:, :, 0])
           + np.einsum("ea,ea->e", Ve, gxy[:, :, 1]))
    area = wts[0] * detJ
    rms = float(np.sqrt(np.sum(div * div * area) / np.sum(area)))
    return dict(div_rms=rms, div_max=float(np.abs(div).max()))


# =============================================================================
#  SECTION 5 -- FORCES ON AN IMMERSED BODY
# =============================================================================
#  Two independent methods are provided, and that redundancy is the point:
#  agreement between two different discretisations of the same physical force is
#  evidence, whereas a single number is only an assertion.
# -----------------------------------------------------------------------------

def generalized_alpha_coefficients(rho_inf):
    """The four generalised-alpha parameters from one damping dial.

        alpha_m = (3 - rho_inf) / (2 (1 + rho_inf))
        alpha_f = 1 / (1 + rho_inf)
        gamma   = 1/2 + alpha_m - alpha_f

    ``rho_inf`` is the SPECTRAL RADIUS AT INFINITE FREQUENCY -- the factor by
    which the scheme multiplies a mode that the time step cannot resolve at all.
    That is the whole point of the method: it lets the unresolved scales be
    damped at a chosen rate WITHOUT damping the resolved ones, which no member of
    the BDF family can do  [Jansen00].

        rho_inf = 1.0    no high-frequency damping (energy-conserving limit)
        rho_inf = 0.5    a common LES choice: unresolved modes halved per step
        rho_inf = 0.0    asymptotic annihilation -- infinite-frequency content
                         removed in a single step

    The relations above are exactly the conditions for SECOND-ORDER accuracy plus
    unconditional stability; they are not tuning.  ``gamma`` is determined once
    ``alpha_m`` and ``alpha_f`` are chosen, and a scheme that sets it
    independently is second order only by accident.
    """
    rho_inf = float(rho_inf)
    if not 0.0 <= rho_inf <= 1.0:
        raise ValueError(
            f"rho_inf = {rho_inf} outside [0, 1]. It is a spectral radius: "
            f"1 conserves the highest mode, 0 annihilates it, and a value "
            f"above 1 would AMPLIFY unresolved content, which is unstable.")
    alpha_m = (3.0 - rho_inf) / (2.0 * (1.0 + rho_inf))
    alpha_f = 1.0 / (1.0 + rho_inf)
    gamma = 0.5 + alpha_m - alpha_f
    return dict(alpha_m=alpha_m, alpha_f=alpha_f, gamma=gamma, rho_inf=rho_inf)


def consistent_initial_acceleration(mesh, maps, u_0, mu, rho, formulation, bc,
                                    lam=None, body_force=None,
                                    conv_form="standard", tau_scale=0.0,
                                    stress_div=False, probe_dt=1.0e-6,
                                    linear_solver=LinearSolver.SPSOLVE,
                                    linear_tol=1e-13):
    """The acceleration implied by an initial field, for a generalised-alpha start.

    WHY THIS MATTERS, MEASURED.  Generalised-alpha carries the acceleration as
    state.  Starting from ``a = 0`` is an INCONSISTENT initial condition unless
    the flow is genuinely in equilibrium, and the resulting first-step error does
    not shrink with dt -- so it caps the observed convergence order however fine
    the step.  On the impulsively started cylinder this read order 1.18 for a
    scheme whose order is 2; warm-started from a developed state, the identical
    code measured 1.972, 1.989, 1.998.

    The symptom is indistinguishable from a wrong scheme: stable, smooth, and
    plausible.  Only a refinement study that EXCLUDES the start-up reveals it.

    HOW IT IS COMPUTED, AND WHY NOT THE OBVIOUS WAY.  The natural approach is to
    solve ``M a = F - A u_0`` with the assembled operator.  That is wrong here
    and fails quietly: ``assemble_full`` returns the full stabilised
    velocity-pressure system, so ``F - A u_0`` is not the momentum residual --
    it carries the PSPG pressure-continuity rows too, and the velocity mass
    matrix embedded in that system has an exactly singular pressure block.  The
    first version of this routine did that and produced NaN; the second solved on
    the velocity partition and produced a vector 47x too large, which a
    finite-difference cross-check caught.

    So the acceleration is taken from a very short BACKWARD-EULER probe step,
    ``a = (u(dt_p) - u_0)/dt_p``, using the same assembly the run itself uses.
    That is consistent by construction -- whatever the scheme integrates is what
    is differentiated -- and it converges: the probe was verified to change by
    4.3e-04 relative between dt_p = 1e-5 and 1e-6.  It costs one extra linear
    solve, once, at the start of a run.

    IT REFUSES WHEN THE ANSWER DOES NOT EXIST, WHICH IS THE POINT.  For an
    impulsively started flow -- rest inside, full inflow on the boundary -- the
    exact ``du/dt`` at t = 0 is a delta function, so there IS no consistent
    initial acceleration.  Measured on the cylinder, ``|a_0|`` scales exactly as
    ``1/dt_probe``: 6.3230e+04, 6.3232e+05, 6.3233e+06, 6.3233e+07 over four
    decades.  The limit does not exist, and returning the finite number the probe
    happens to produce is worse than useless: fed to the integrator it drove the
    error to 7.9e+01 where ``a_0 = 0`` gave 5.7e-04.

    So the routine probes at two step sizes and compares.  Bounded -> return it.
    Diverging like ``1/dt`` -> raise, because the caller is asking for something
    that does not exist and every alternative to raising is a silent wrong
    answer.  For that case the honest options are to WARM-START from a developed
    field (which restored order 1.972/1.989/1.998), or to keep ``a_0 = 0`` and
    state the reduced order over the start-up window (measured 1.19).
    """
    nvd = maps.n_vel_dofs
    u0a = np.asarray(u_0, float)

    def _probe(h):
        u_p, _ = transient_momentum_step(
            mesh, maps, u_0, mu, rho, formulation, bc, h,
            lam=lam, body_force=body_force, conv_form=conv_form,
            max_sub=6, tol=1e-14, tau_scale=tau_scale, stress_div=stress_div,
            scheme="be", linear_solver=linear_solver, linear_tol=linear_tol)
        return (np.asarray(u_p, float)[:nvd] - u0a[:nvd]) / h

    a_coarse = _probe(probe_dt * 10.0)
    a_fine = _probe(probe_dt)
    n_c = float(np.linalg.norm(a_coarse))
    n_f = float(np.linalg.norm(a_fine))

    #  A bounded derivative gives n_f/n_c -> 1; a delta function gives 10.
    #  The threshold sits at 3, far from both, so the classification is not a
    #  judgement call.
    if n_c > 0.0 and n_f / n_c > 3.0:
        raise ValueError(
            "no consistent initial acceleration exists for this initial field: "
            f"|a_0| grew {n_f / n_c:.2f}x when the probe step shrank 10x "
            "(a bounded du/dt would give ~1.0). This is the signature of an "
            "impulsive start, whose du/dt at t=0 is a delta function. Either "
            "warm-start generalised-alpha from a developed field, or pass "
            "a_n=None (a_0 = 0) and expect ~first-order accuracy over the "
            "start-up window.")

    a0 = np.zeros(maps.n_dofs)
    a0[:nvd] = a_fine
    #  A prescribed dof cannot change, so its acceleration is zero for steady
    #  boundary data.  (The probe already satisfies this to round-off; setting
    #  it exactly avoids feeding round-off noise into the integrator's state.)
    a0[bc.dofs[bc.dofs < nvd]] = 0.0
    #  Pressure has no time derivative in an incompressible formulation, so it
    #  has no acceleration -- those entries stay zero.
    return a0


def transient_momentum_step(mesh, maps, u_n, mu, rho, formulation, bc, dt,
                            lam=None, body_force=None, conv_form="standard",
                            max_sub=8, tol=1e-8, tau_scale=0.0,
                            stress_div=False, u_nm1=None, scheme="be",
                            mesh_velocity=None, a_n=None, rho_inf=0.5,
                            linear_solver=LinearSolver.SPSOLVE,
                            linear_tol=1e-12, verbose=False):
    """One implicit momentum step, with Picard sub-iterations.

    mesh_velocity : (n_nodes, 2), optional
        Nodal mesh velocity ``w`` for an ALE computation on a MOVING mesh.  When
        given, the convective term is linearised about the RELATIVE velocity
        ``u - w`` rather than ``u``  [Donea82]:

            rho du/dt|_mesh + rho ((u - w).grad) u - div(sigma) = f

        This is the ONLY change ALE makes to the momentum equation, and it works
        here without touching the assembly because ``assemble_full`` treats its
        velocity argument purely as the frozen ADVECTING field -- the Picard
        linearisation point.  The unknown is still the absolute velocity, and the
        history term below still uses the absolute ``u_n``, which is what the ALE
        time derivative means: the rate of change seen by a moving node.

        Passing ``u - w`` as the history instead would be wrong and would not
        crash -- it would quietly integrate the wrong equation, which is the
        failure mode this project keeps meeting.

    scheme : {"be", "bdf2", "galpha"}
        ``"be"``   backward Euler, first order:

            rho (u^{n+1} - u^n)/dt + rho (u*.grad) u^{n+1}
                - div[mu (grad u + grad u^T)] + grad p = f

        ``"bdf2"`` second-order backward differentiation, which needs the
        additional level ``u_nm1``:

            rho (3u^{n+1} - 4u^n + u^{n-1})/(2 dt) + ... = f

        BDF2 falls back to backward Euler when ``u_nm1`` is None, which is
        exactly what the FIRST step of a run needs -- there is no u^{n-1} yet.
        The resulting O(dt^2) start-up error is confined to one step and does not
        pollute the second-order rate; this is the standard self-start.

        ``"galpha"`` generalised-alpha, second order with TUNABLE high-frequency
        damping set by ``rho_inf``.  Needs the acceleration ``a_n``; it
        self-starts from a_n = 0, which costs one step of accuracy exactly as the
        BDF2 self-start does.  Returns the updated acceleration in the info dict
        under ``"a"``, which the caller must feed back as ``a_n``.

    WHY BDF2 EXISTS HERE, AND IT IS NOT A REFINEMENT
    ------------------------------------------------
    Backward Euler's amplitude damping is O((omega dt)^2) per step, i.e.
    sigma_num * T = -2 pi^2 / N per oscillation period at N steps per period.
    That is enormous next to a physical growth rate: for the Re = 100 cylinder
    wake, whose unstable mode grows at roughly sigma_phys * T = +0.33 per
    shedding period,

        N        BE damping     net (phys + num)     BDF2 damping    net
        60         -0.327            +0.003            -0.00176      +0.328
        120        -0.164            +0.166            -0.00022      +0.330
        240        -0.082            +0.248            -0.00003      +0.330

    At 60 steps per period backward Euler CANCELS the instability almost exactly,
    and the computation converges to a steady wake that does not shed.  That is
    not a subtle accuracy loss -- it is the wrong answer, and a plausible one:
    the run converges, the forces are smooth, and nothing signals a problem.
    This was observed in exactly that form before it was diagnosed.

    BDF2 damps 186x less at the same cost per step, recovering 99.4% of the
    physical growth rate at N = 60.  So for any run whose PURPOSE is an
    oscillation -- shedding, VIV, any limit cycle -- BDF2 is the minimum
    admissible scheme, not an upgrade.  Backward Euler remains the default
    because it is the more robust choice for a monotone approach to a steady
    state, where its damping is a feature.

    WHY GENERALISED-ALPHA EXISTS ALONGSIDE BDF2
    -------------------------------------------
    BDF2's dissipation is not adjustable: it damps whatever it damps, and the
    amount is fixed by the scheme.  That is fine for a laminar limit cycle, where
    the answer is to damp as little as possible.  It is NOT fine for LES, where
    the mesh cannot represent the smallest scales and the unresolved content must
    be removed -- otherwise it aliases back into the resolved range and pollutes
    the very spectrum the computation exists to produce.

    Generalised-alpha separates the two requirements: second-order accuracy on
    the resolved scales, and a CHOSEN damping factor ``rho_inf`` on the
    infinite-frequency limit.  A single dial spans from energy-conserving
    (rho_inf = 1) to asymptotic annihilation (rho_inf = 0)  [Jansen00].

    ``rho`` and ``mu`` may be per-element arrays, which is the point for
    multiphase: both jump across the interface.

    WHY THIS IS NOT ``picard_solve`` WITH ptc=True.
    That path adds M/dt to the operator and M.u_old/dt to the right-hand side,
    where ``u_old`` is the previous PICARD ITERATE -- refreshed every iteration.
    As dt grows the added term vanishes and the iteration converges to the STEADY
    solution, which is exactly what pseudo-transient continuation is for.  It is
    not a time integrator: the history term must be the previous TIME LEVEL, held
    FIXED across the sub-iterations of a step.  Using PTC as a transient solver
    would silently integrate the wrong equation -- the answer would look plausible
    and be wrong, which is the failure mode this project keeps meeting.
    """
    if scheme not in ("be", "bdf2", "galpha"):
        raise ValueError(f"unknown time scheme '{scheme}'; "
                         f"expected 'be', 'bdf2' or 'galpha'")
    u = np.asarray(u_n, dtype=float).copy()
    u_n_arr = np.asarray(u_n, float)[:maps.n_dofs]

    #  Mass matrix weighted by the (possibly variable) density, scattered once:
    #  it does not change within the step.
    nvn = maps.vel_etype.n_nodes
    M = asm.mass_matrix(maps, rho)
    M_vv = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
    M_vv[:, 0::2, 0::2] = M
    M_vv[:, 1::2, 1::2] = M
    Mg = maps.scatter({"vv": M_vv})

    #  Mass coefficient on the unknown, and the history term -- both FIXED for
    #  the whole step, which is the distinction documented above.
    coef = None
    use_bdf2 = (scheme == "bdf2") and (u_nm1 is not None)
    use_ga = (scheme == "galpha")
    if use_bdf2:
        #  (3u^{n+1} - 4u^n + u^{n-1}) / (2 dt)
        mass_coef = 1.5 / dt
        rhs_hist = Mg.dot(2.0 * u_n_arr
                          - 0.5 * np.asarray(u_nm1, float)[:maps.n_dofs]) / dt
        #  The effective step the stabilisation should see: BDF2's mass
        #  coefficient is 3/(2dt), i.e. an equivalent BE step of (2/3)dt.
        dt_tau = 2.0 * dt / 3.0
    elif use_ga:
        #  GENERALISED-ALPHA, in the velocity-acceleration form  [Jansen00].
        #
        #  THE UNKNOWN IS THE INTERMEDIATE LEVEL  v = u_{n+alpha_f}, not
        #  u^{n+1}.  That choice is what lets this share one code path with BE
        #  and BDF2: the momentum operator is evaluated at the intermediate level
        #  anyway, so making it the unknown means the operator applies directly
        #  with no alpha_f scaling and no extra operator term on the right-hand
        #  side.  Only the mass coefficient and the history vector differ from
        #  the other schemes, exactly as for BDF2.
        #
        #      a_{n+am} + L(u_{n+af}) = 0        equation at intermediate levels
        #      u^{n+1} = u^n + dt[(1-gam) a^n + gam a^{n+1}]     Newmark update
        #
        #  Eliminating a^{n+1} and writing v = u^n + alpha_f (u^{n+1} - u^n):
        #
        #      [am/(af gam dt)] v + L(v) = [am/(af gam dt)] u^n
        #                                  + [(am - gam)/gam] a^n
        #      u^{n+1} = u^n + (v - u^n)/af
        #
        #  THE a^n COEFFICIENT IS (am - gam)/gam, NOT (am - af gam)/(af gam).
        #  The first version of this used the latter and the scheme ran, damped
        #  correctly, and converged at ORDER 1.15 instead of 2 -- a plausible
        #  result that only a convergence-order test distinguishes from correct.
        #  The scalar amplification check passed either way, because it tests the
        #  coefficient relations rather than the history vector.
        coef = generalized_alpha_coefficients(rho_inf)
        am, af, gam = coef["alpha_m"], coef["alpha_f"], coef["gamma"]
        a_prev = (np.zeros(maps.n_dofs) if a_n is None
                  else np.asarray(a_n, float)[:maps.n_dofs])
        mass_coef = am / (af * gam * dt)
        rhs_hist = Mg.dot(mass_coef * u_n_arr + ((am - gam) / gam) * a_prev)
        #  The residual the stabilisation sees corresponds to this effective step.
        dt_tau = af * gam * dt / am
    else:
        mass_coef = 1.0 / dt
        rhs_hist = Mg.dot(u_n_arr) / dt
        dt_tau = dt

    inc = np.inf
    for sub in range(1, max_sub + 1):
        #  ALE: linearise convection about the RELATIVE velocity u - w.  The
        #  unknown, the history term and the boundary conditions all stay in
        #  terms of the ABSOLUTE velocity.
        if mesh_velocity is None:
            u_advect = u
        else:
            w = np.asarray(mesh_velocity, float)
            u_advect = u.copy()
            u_advect[0:maps.n_vel_dofs:2] -= w[:, 0]
            u_advect[1:maps.n_vel_dofs:2] -= w[:, 1]

        A, F = assemble_full(mesh, maps, u_advect, mu, formulation, lam=lam,
                             rho=rho, body_force=body_force, convection=True,
                             conv_form=conv_form, dt=dt_tau, tau_scale=tau_scale,
                             stress_div=stress_div)
        A = A + Mg * mass_coef
        F = F + rhs_hist
        Abc, Fbc = bc.apply(A, F)
        u_new, _ = solve_linear(Abc, Fbc, linear_solver, linear_tol)
        inc = float(np.linalg.norm(u_new - u)
                    / max(np.linalg.norm(u_new), 1e-30))
        u = u_new
        if verbose:
            print(f"      sub {sub:2d} | inc {inc:.3e}")
        if inc < tol and sub >= 2:
            break

    info = dict(sub_iterations=sub, increment=inc,
                scheme=("galpha" if use_ga else ("bdf2" if use_bdf2 else "be")))
    if use_ga:
        #  The solve returned the INTERMEDIATE level v.  Extrapolate to n+1:
        #      u^{n+1} = u^n + (v - u^n)/alpha_f
        #  Returning v itself would be a subtle and plausible error -- v is a
        #  valid velocity field, divergence-free and satisfying the boundary
        #  conditions, just at the wrong instant.  With alpha_f = 2/3 at the
        #  default rho_inf it under-shoots every step by a third.
        af, gam = coef["alpha_f"], coef["gamma"]
        a_prev = (np.zeros(maps.n_dofs) if a_n is None
                  else np.asarray(a_n, float)[:maps.n_dofs])
        v = u[:maps.n_dofs]
        u_np1 = u.copy()
        u_np1[:maps.n_dofs] = u_n_arr + (v - u_n_arr) / af
        #  THE EXTRAPOLATION MUST NOT BE APPLIED TO CONSTRAINED DOFS.
        #  ``bc`` was imposed on v, so v already carries the prescribed value g.
        #  Extrapolating a constrained dof gives u^n + (g - u^n)/af, which equals
        #  g only if u^n = g already.  It does not on the first step of a run
        #  started from rest: measured, the inlet came out at exactly 1/af = 1.5x
        #  the prescribed peak.  The interior then inherits that wrong boundary
        #  data for the rest of the run.
        #
        #  This is why the scheme converged at ORDER 1.27 instead of 2 while
        #  looking entirely healthy -- the error is a fixed multiple of the
        #  boundary data, so it shrinks with dt only through its influence on the
        #  interior, not as a truncation error.  Restoring the prescribed values
        #  is not a patch: for STEADY Dirichlet data g holds at every level, so
        #  u^{n+1} = g on those dofs is the exact statement.
        u_np1[bc.dofs] = bc.values
        #  Recover a^{n+1} from the Newmark update and hand it back: the caller
        #  MUST feed it in as ``a_n`` next step.  Dropping it silently degrades
        #  the scheme to first order -- it still runs and still looks smooth.
        info["a"] = (u_np1[:maps.n_dofs] - u_n_arr) / (gam * dt) \
            - (1.0 - gam) / gam * a_prev
        info["coefficients"] = coef
        info["u_intermediate"] = v
        #  NOTE ON TIME-VARYING BOUNDARY DATA.  The line above assumes the
        #  prescribed values are the same at level n+1 as at n+alpha_f, which is
        #  exact for steady Dirichlet data -- every case in this project.  A
        #  time-dependent inflow would need g(t^{n+1}) here and g(t^{n+alpha_f})
        #  in ``bc.apply``, and would be silently first-order on the boundary
        #  without that distinction.
        return u_np1, info
    return u, info


def wall_shear_stress(mesh, maps, u_sol, mu, wall_set="noslip"):
    """Wall shear stress at every node of a no-slip boundary.

        tau_w = mu * |du_t/dn|

    where u_t is the velocity component TANGENT to the wall and n the wall
    normal.  Computed from the element velocity gradient evaluated AT the wall
    node, projected onto the local tangent/normal frame.

    WHY NOT SIMPLY mu * du/dy
    -------------------------
    That form is correct only for a wall aligned with the x-axis.  On a cylinder
    the wall normal rotates through 360 degrees, so the tangential derivative has
    to be extracted from the full velocity gradient tensor:

        tau_w = mu | (grad u . n) . t |

    Using du/dy on a curved surface would be wrong almost everywhere -- correct
    at the top and bottom of the cylinder, and progressively wrong toward the
    front and rear stagnation points, where the wall is vertical.

    The normal is taken from the geometry where an analytic form exists (radially
    outward on a circle, axis-aligned on a channel wall), rather than
    reconstructed from the mesh.  An analytic normal is exact; a
    reconstructed one inherits the polygonal error of the surface discretisation,
    which is precisely the error a y+ diagnostic is meant to help detect.

    Returns
    -------
    dict with the per-node arrays ``nodes``, ``tau_w``, ``u_tau`` and the
    aggregate ``tau_mean``, ``tau_max``.
    """
    on_wall = mesh.sets[wall_set]
    nodes = np.where(on_wall)[0]
    if nodes.size == 0:
        return dict(nodes=nodes, tau_w=np.zeros(0), u_tau=np.zeros(0),
                    tau_mean=float("nan"), tau_max=float("nan"))

    etype = maps.vel_etype
    conn = mesh.connect
    coords = mesh.coords
    U = u_sol[:maps.n_vel_dofs]
    geom = mesh.geom

    #  Accumulate an area-weighted average per node, because a wall node is
    #  shared by several elements and each gives its own gradient estimate.
    acc = np.zeros(mesh.n_nodes)
    wsum = np.zeros(mesh.n_nodes)

    #  Element-local index of each node, needed to evaluate the gradient AT the
    #  node rather than at a quadrature point -- the wall stress is a boundary
    #  quantity and interpolating it from interior points would smear it.
    for e in range(conn.shape[0]):
        nodes_e = conn[e]
        if not on_wall[nodes_e].any():
            continue
        xy_e = coords[nodes_e]
        ue = U[2 * nodes_e]
        ve = U[2 * nodes_e + 1]

        for a_loc, n_glob in enumerate(nodes_e):
            if not on_wall[n_glob]:
                continue
            #  Evaluate the gradient at this node's own reference position.
            rp = etype.ref_nodes[a_loc]
            dN = etype.shape_grad(*rp)
            Jinv, detJ = el.jacobian_data(xy_e[None, ...], dN)
            g = el.push_forward(Jinv, dN)[0]

            dudx = float(g[:, 0] @ ue)
            dudy = float(g[:, 1] @ ue)
            dvdx = float(g[:, 0] @ ve)
            dvdy = float(g[:, 1] @ ve)

            nx, ny = _wall_normal(geom, coords[n_glob])
            tx, ty = -ny, nx                      # tangent = normal rotated 90 deg

            #  (grad u . n) . t  -- the tangential derivative in the normal
            #  direction, which is what the shear stress measures.
            dut_dn = ((dudx * nx + dudy * ny) * tx
                      + (dvdx * nx + dvdy * ny) * ty)
            w = float(detJ[0])
            acc[n_glob] += abs(mu * dut_dn) * w
            wsum[n_glob] += w

    wsum[wsum == 0.0] = 1.0
    tau_all = acc / wsum
    tau_w = tau_all[nodes]
    #  Friction velocity.  rho = 1 in the non-dimensional setting used here; the
    #  caller passes a dimensional mu if it wants dimensional output.
    u_tau = np.sqrt(np.maximum(tau_w, 0.0))

    return dict(nodes=nodes, tau_w=tau_w, u_tau=u_tau,
                tau_mean=float(tau_w.mean()), tau_max=float(tau_w.max()))


def _wall_normal(geom, xy):
    """Outward wall normal at a boundary point, from the ANALYTIC geometry.

    Returns the unit normal pointing from the wall into the fluid.  Circles give
    a radial normal, channel walls an axis-aligned one.  Using the analytic form
    keeps the y+ diagnostic independent of the surface discretisation error it is
    partly meant to expose.
    """
    x, y = float(xy[0]), float(xy[1])
    tol = 1e-7

    #  Immersed bodies first: a point on a hole boundary is unambiguous.
    for hole in geom.holes:
        if hasattr(hole, "r"):
            d = np.hypot(x - hole.cx, y - hole.cy) - hole.r
            if abs(d) < tol:
                r = np.hypot(x - hole.cx, y - hole.cy)
                if r > 1e-30:
                    return (x - hole.cx) / r, (y - hole.cy) / r
        else:
            #  Rectangle: the normal of the nearest face.
            if abs(x - hole.x0) < tol and hole.y0 - tol <= y <= hole.y1 + tol:
                return -1.0, 0.0
            if abs(x - hole.x1) < tol and hole.y0 - tol <= y <= hole.y1 + tol:
                return 1.0, 0.0
            if abs(y - hole.y0) < tol and hole.x0 - tol <= x <= hole.x1 + tol:
                return 0.0, -1.0
            if abs(y - hole.y1) < tol and hole.x0 - tol <= x <= hole.x1 + tol:
                return 0.0, 1.0

    #  Channel walls.
    if abs(y - geom.y0) < tol:
        return 0.0, 1.0
    if abs(y - geom.y1) < tol:
        return 0.0, -1.0
    if abs(x - geom.x0) < tol:
        return 1.0, 0.0
    if abs(x - geom.x1) < tol:
        return -1.0, 0.0

    #  Not on a recognised boundary: fall back to the direction of steepest
    #  increase in wall distance, which is the generic definition.
    return 0.0, 1.0


def y_plus(mesh, maps, u_sol, mu, rho=1.0, wall_set="noslip"):
    """Non-dimensional wall distance of the first off-wall node.

        y+ = y_1 u_tau / nu ,        u_tau = sqrt(tau_w / rho)

    WHY THIS EXISTS, AND WHY IT IS A PREREQUISITE RATHER THAN A NICETY
    -----------------------------------------------------------------
    y+ is the single number that says whether a mesh can support the turbulence
    model being run on it:

        y+ ~ 1        wall-resolved.  Required by any model integrated to the
                      wall -- Spalart-Allmaras, k-omega SST, or an LES.
        30 < y+ < 300 log layer.  Required by a WALL-FUNCTION treatment, which
                      assumes the first node sits in the logarithmic region.
        5 < y+ < 30   buffer layer.  Neither approach is valid here: too coarse
                      to resolve, too fine for a wall function.

    Every solver in this project so far has run turbulence models without
    computing y+, which means none of their turbulent results could be validated
    -- and the meshes were graded for LAMINAR flow, so the first node almost
    certainly sat in the buffer layer where both treatments fail silently.

    The measurement needs the SOLUTION, not just the mesh: u_tau depends on the
    wall shear stress, which is an output. So y+ can only be reported after a
    solve, and a mesh cannot be pronounced adequate in advance -- only checked
    afterwards and re-graded if wrong.

    Returns
    -------
    dict with per-node ``y_plus``, the aggregates ``y_plus_mean/min/max``, the
    friction velocity, a ``regime`` label and an ``adequate_for`` list naming the
    modelling approaches the mesh can support.
    """
    ws = wall_shear_stress(mesh, maps, u_sol, mu, wall_set)
    if ws["nodes"].size == 0:
        return dict(y_plus=np.zeros(0), y_plus_mean=float("nan"),
                    regime="no wall", adequate_for=[])

    nu = mu / rho
    #  First off-wall distance, per wall node: the shortest edge from that node
    #  to a node NOT on the wall.  This is the length the y+ definition refers
    #  to, and it is a property of the mesh rather than of the geometry.
    y1 = _first_off_wall_distance(mesh, wall_set)
    y1_w = y1[ws["nodes"]]

    yp = y1_w * ws["u_tau"] / nu
    finite = np.isfinite(yp) & (yp > 0)
    yp_f = yp[finite] if finite.any() else np.array([np.nan])

    mean_yp = float(np.nanmean(yp_f))
    #  Classification uses the MEAN rather than the max: an isolated large value
    #  at a stagnation point, where tau_w is small and the estimate is noisy, is
    #  not representative of the mesh as a whole.
    if mean_yp < 5.0:
        regime = "viscous sublayer (wall-resolved)"
        adequate = ["low-Re RANS (SA, k-omega SST)", "LES", "DNS"]
    elif mean_yp < 30.0:
        regime = "buffer layer"
        adequate = []            # deliberately empty: nothing is valid here
    elif mean_yp <= 300.0:
        regime = "logarithmic layer"
        adequate = ["wall-function RANS (k-epsilon + wall functions)"]
    else:
        regime = "beyond the log layer"
        adequate = []

    return dict(y_plus=yp, y_plus_mean=mean_yp,
                y_plus_min=float(np.nanmin(yp_f)),
                y_plus_max=float(np.nanmax(yp_f)),
                u_tau_mean=float(ws["u_tau"].mean()),
                tau_w_mean=ws["tau_mean"], y1_mean=float(y1_w.mean()),
                regime=regime, adequate_for=adequate, nodes=ws["nodes"])


def _first_off_wall_distance(mesh, wall_set="noslip"):
    """Distance from each wall node to its nearest non-wall neighbour.

    This is the ``y_1`` of the y+ definition.  Measured between nodes that share
    an ELEMENT rather than by a global nearest-neighbour search, because y+
    concerns the wall-normal spacing of the DISCRETISATION, and only nodes
    connected through an element represent that spacing.

    ALL element nodes are considered, not only the geometric vertices.  On a P2 or
    Q2 mesh the mid-side nodes are genuine degrees of freedom, and a mid-side node
    on a wall-normal edge sits at HALF the vertex spacing -- so a quadratic mesh
    has finer effective near-wall resolution than a linear one at the same h, and
    y+ must reflect that.

    An earlier version looped over ``connect[:, :n_vertices]`` and so never
    visited mid-side nodes at all: on a P2 cylinder, 63 of the 126 wall nodes
    kept their initial infinity and turned into NaN, which then silently
    contaminated the reported mean.  The y+ VALUES were still right (the NaNs were
    filtered before averaging) but half the wall was simply not measured.
    """
    on_wall = mesh.sets[wall_set]
    coords = mesh.coords
    conn = mesh.connect
    nn = conn.shape[1]                  # every node per element, mid-sides too

    best = np.full(mesh.n_nodes, np.inf)

    #  Vectorised over elements: one pass per ordered pair of LOCAL node indices,
    #  each pass handling all elements at once.  A Python triple loop over
    #  elements x nodes x nodes would be ~1.4M iterations on a P2 cylinder mesh.
    for a in range(nn):
        na = conn[:, a]
        wall_a = on_wall[na]
        if not wall_a.any():
            continue
        for b in range(nn):
            if b == a:
                continue
            nb = conn[:, b]
            sel = wall_a & (~on_wall[nb])
            if not sel.any():
                continue
            d = np.linalg.norm(coords[nb[sel]] - coords[na[sel]], axis=1)
            #  minimum.at accumulates a running minimum at repeated indices,
            #  which is exactly the reduction needed for a shared node.
            np.minimum.at(best, na[sel], d)

    best[~np.isfinite(best)] = np.nan
    return best


def y_plus_report(yp):
    """Printable y+ summary with an explicit adequacy verdict."""
    if yp["y_plus"].size == 0:
        return "  y+ : no wall nodes"
    lines = [
        f"  y+ (first off-wall node): mean {yp['y_plus_mean']:.2f}, "
        f"range {yp['y_plus_min']:.2f} - {yp['y_plus_max']:.2f}",
        f"     u_tau mean = {yp['u_tau_mean']:.4e}, "
        f"tau_w mean = {yp['tau_w_mean']:.4e}, "
        f"y_1 mean = {yp['y1_mean']:.4e}",
        f"     regime: {yp['regime']}",
    ]
    if yp["adequate_for"]:
        lines.append(f"     adequate for: {', '.join(yp['adequate_for'])}")
    else:
        lines.append("     ADEQUATE FOR NOTHING: the first node is in the "
                     "buffer layer (5 < y+ < 30),")
        lines.append("     too coarse to resolve the sublayer and too fine for "
                     "a wall function.")
        lines.append("     Re-grade the near-wall spacing before running a "
                     "turbulence model.")
    return "\n".join(lines)


def newton_jacobian(mesh, maps, u_sol, mu, formulation, lam=None, rho=1.0,
                    conv_form="standard", dt=None, tau_scale=1.0,
                    stress_div=False):
    """Assemble the Newton JACOBIAN at the current iterate.

    The Jacobian is the Picard operator plus the reaction term
    ``rho INT N_a (du*_i/dx_j) N_b``, which is the derivative of the convective
    term with respect to the ADVECTING velocity.  See
    ``assembly.newton_reaction_matrix`` for the derivation and for why that block
    is genuinely coupled between velocity components.

    Everything else -- viscous, pressure coupling, penalty, stabilisation -- is
    linear in u and so contributes to the Jacobian exactly as it does to the
    operator, with one caveat noted in the reaction routine: the SUPG term is
    quadratic in u and its derivative is NOT included, so with stabilisation
    active this is an inexact Newton.

    ``stress_div`` must match the operator the residual is built from, or the
    quadratic rate is lost -- the viscous block is linear in u either way, so a
    mismatch does not diverge, it just silently degrades to a fixed-point rate.
    That is the harder failure to notice.
    """
    A, F = assemble_full(mesh, maps, u_sol, mu, formulation, lam=lam, rho=rho,
                         body_force=None, convection=True,
                         conv_form=conv_form, dt=dt, tau_scale=tau_scale,
                         stress_div=stress_div)
    Rm = asm.newton_reaction_matrix(maps, u_sol[:maps.n_eval_dofs], rho)
    J = A + maps.scatter({"vv": Rm})
    return J


def newton_solve(mesh, maps, mu, formulation, bc, lam=None, rho=1.0,
                 body_force=None, conv_form="standard",
                 max_iter=30, tol_increment=1e-10, tol_residual=1e-9,
                 picard_steps=3, omega0=1.0,
                 linear_solver=LinearSolver.SPSOLVE, linear_tol=1e-12,
                 u_init=None, tau_scale=1.0, stress_div=False, verbose=True):
    """Picard-then-Newton solve of the steady Navier-Stokes system.

    THE STRATEGY, and why it is not simply "use Newton".
    Newton converges quadratically but only from inside the convergence basin;
    started far away it can diverge outright.  Picard converges linearly but from
    a much wider basin.  The textbook pattern is therefore to use Picard to
    GLOBALISE -- a few iterations to get close -- and Newton to FINISH.
    [Kelley95] [ZTN14]

    ``picard_steps`` sets how many Picard iterations run first.  Three is usually
    ample from a Stokes seed; a harder problem may need more, and the switch is
    reported so the choice is visible rather than buried.

    THE NEWTON STEP.  Newton solves for an INCREMENT, not for the solution:

        J(u) du = -R(u) ,      u <- u + du

    Two consequences that are easy to get wrong:

      * The boundary conditions on the increment are HOMOGENEOUS.  u already
        satisfies the Dirichlet data, so du must not perturb it -- the constraint
        is du = 0 there, not du = g.  Applying the inhomogeneous data to the
        increment would re-impose the boundary values on top of themselves and
        destroy the solution.
      * The right-hand side is the NEGATIVE residual, and that residual must be
        assembled with the same operator the Jacobian differentiates, or the two
        disagree and the quadratic rate is lost.

    Returns (solution_vector, history_dict).  ``history["method"]`` records which
    linearisation produced each iteration, so the switch is visible in the log.
    """
    t0 = time.time()

    #  ---- Stokes seed, as for Picard -----------------------------------
    if u_init is None:
        A0, F0 = assemble_full(mesh, maps, np.zeros(maps.n_dofs), mu,
                               formulation, lam=lam, rho=rho,
                               body_force=body_force, convection=False,
                               tau_scale=tau_scale, stress_div=stress_div)
        A0b, F0b = bc.apply(A0, F0)
        u, _ = solve_linear(A0b, F0b, linear_solver, linear_tol)
    else:
        u = np.asarray(u_init, dtype=float).copy()

    #  Homogeneous version of the Dirichlet data, for the Newton increment.
    bc_homog = asm.DirichletBC(bc.dofs, np.zeros_like(bc.values), bc.n_dofs)

    hist = dict(increment=[], residual=[], method=[])
    converged = False

    for it in range(1, max_iter + 1):
        use_newton = it > picard_steps

        if not use_newton:
            #  ---- Picard step: solve for the SOLUTION -------------------
            A, F = assemble_full(mesh, maps, u, mu, formulation, lam=lam,
                                 rho=rho, body_force=body_force,
                                 convection=True, conv_form=conv_form,
                                 tau_scale=tau_scale, stress_div=stress_div)
            Abc, Fbc = bc.apply(A, F)
            u_new, _ = solve_linear(Abc, Fbc, linear_solver, linear_tol)
            du = u_new - u
            u = u + omega0 * du
        else:
            #  ---- Newton step: solve for the INCREMENT ------------------
            A, F = assemble_full(mesh, maps, u, mu, formulation, lam=lam,
                                 rho=rho, body_force=body_force,
                                 convection=True, conv_form=conv_form,
                                 tau_scale=tau_scale, stress_div=stress_div)
            R = A.dot(u) - F                      # residual at the iterate
            J = newton_jacobian(mesh, maps, u, mu, formulation, lam=lam,
                                rho=rho, conv_form=conv_form,
                                tau_scale=tau_scale, stress_div=stress_div)
            Jbc, Rbc = bc_homog.apply(J, -R)
            du, _ = solve_linear(Jbc, Rbc, linear_solver, linear_tol)
            u = u + du

        inc = float(np.linalg.norm(du) / max(np.linalg.norm(u), 1e-30))
        res = steady_residual(mesh, maps, u, mu, formulation, lam=lam, rho=rho,
                              body_force=body_force, bc=bc, convection=True,
                              conv_form=conv_form, tau_scale=tau_scale,
                              stress_div=stress_div)
        hist["increment"].append(inc)
        hist["residual"].append(res)
        hist["method"].append("newton" if use_newton else "picard")

        if verbose:
            tag = "N" if use_newton else "P"
            print(f"    it {it:3d} [{tag}] | inc {inc:.3e} | res {res:.3e}")

        if not np.isfinite(inc) or not np.isfinite(res):
            raise RuntimeError(
                f"nonlinear iteration produced a non-finite norm at iteration "
                f"{it}. Newton has diverged; increase picard_steps to globalise "
                f"further before switching.")

        if inc < tol_increment and res < tol_residual and it >= 2:
            converged = True
            if verbose:
                print(f"    CONVERGED in {it} iterations "
                      f"(inc {inc:.2e}, res {res:.2e})")
            break

    hist["converged"] = converged
    hist["iterations"] = len(hist["increment"])
    hist["cpu"] = time.time() - t0
    hist["picard_steps"] = picard_steps
    return u, hist


def body_force_reaction(mesh, maps, u_sol, mu, formulation, lam=None, rho=1.0,
                        body_set="hole", conv_form="standard"):
    """Force on a body by the CONSISTENT REACTION method.

    The assembled operator applied to the converged solution gives the nodal
    force vector.  At a constrained node that entry is the force the constraint
    applies TO the fluid; by Newton's third law the force the fluid exerts ON the
    body is its negative.  Summing over the body's nodes gives the net force.

    This is variationally consistent and is typically MORE accurate on a coarse
    mesh than quadrature of the surface traction, because it inherits the
    accuracy of the weak form rather than of a boundary-flux reconstruction.
    [ReddyGartling10]

    IMPORTANT: the operator is assembled WITHOUT stabilisation.  SUPG is a
    numerical device, not a physical stress, and its contribution to a boundary
    reaction is an artifact that grows with Reynolds number.  Including it
    silently biases the drag.

    THE SAME ARGUMENT EXCLUDES grad-div, and it is stated because the omission is
    otherwise indistinguishable from an oversight.  gamma INT (div u)(div v) is a
    numerical penalty on a residual that vanishes for the exact solution, so it
    carries no physical stress either; it is deliberately absent here even when
    the momentum solve that produced ``u_sol`` used it.  Note the consequence:
    this operator is then NOT the one whose kernel ``u_sol`` lies in, so the
    reaction is the physical part of the nodal force rather than the exact
    algebraic residual.  That is the intended reading, and it is the same
    compromise already accepted for SUPG.
    """
    nvn = maps.vel_etype.n_nodes
    Kv = asm.viscous_matrix(maps, mu)
    A_vv = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
    A_vv[:, 0::2, 0::2] = Kv
    A_vv[:, 1::2, 1::2] = Kv

    C = asm.convection_matrix(maps, u_sol[:maps.n_eval_dofs], rho, conv_form)
    A_vv[:, 0::2, 0::2] += C
    A_vv[:, 1::2, 1::2] += C

    blocks = {}
    if formulation is Formulation.PENALTY:
        A_vv = A_vv + asm.penalty_matrix(maps, lam)
        blocks["vv"] = A_vv
    else:
        B = asm.gradient_matrix(maps)
        blocks["vv"] = A_vv
        blocks["pv"] = B
        blocks["vp"] = np.transpose(B, (0, 2, 1))
    A = maps.scatter(blocks)

    R = A.dot(u_sol)
    nodes = np.where(mesh.sets[body_set])[0]
    Fx = -float(R[2 * nodes].sum())
    Fy = -float(R[2 * nodes + 1].sum())
    return dict(Fx=Fx, Fy=Fy, method="reaction", n_nodes=nodes.size)


def body_force_traction(mesh, maps, u_sol, p_nodal, mu, body_set="hole",
                        k=None, rho=1.0):
    """Force on a body by the SURFACE-TRACTION INTEGRAL.

        F_i = INT_Gamma sigma_ij n_j ds ,
        sigma_ij = -p delta_ij + mu (du_i/dx_j + du_j/dx_i)

    Integrated with 3-point Gauss quadrature along each body edge, using the
    ISOPARAMETRIC edge map so that a curved (P2/Q2) edge is treated as curved.

    WHICH PRESSURE THIS EXPECTS, AND WHY IT HAS TO BE SAID HERE
    -----------------------------------------------------------
    ``p_nodal`` must be the MEAN pressure p.  A turbulent run does not solve for
    p: with the Boussinesq stress the isotropic part -(2/3) rho k delta_ij is a
    gradient, so it merges with the pressure gradient and the unknown recovered by
    :func:`recover_pressure` is the modified pressure

        p_star = p + (2/3) rho k .

    Handing ``p_star`` straight to this integral therefore adds a spurious
    (2/3) rho k to the normal stress. That is NOT a uniform offset that cancels:
    INT_Gamma n ds = 0 kills any CONSTANT part, so what survives is exactly the
    VARIATION of k over the body -- and k peaks at the stagnation point, which is
    where the pressure contribution to drag is largest. The error would look like
    a plausible drag rather than an obvious one.

    Pass ``k`` (nodal, on the full velocity space) for a two-equation closure and
    the correction is applied here; leave it ``None`` for laminar runs and for the
    one- and zero-equation closures (mixing length, Spalart-Allmaras), which do
    not represent the isotropic part at all and so have nothing to subtract.
    Either way the returned dict records WHICH convention was used in
    ``pressure``, so a reported force carries its own provenance instead of
    relying on the caller having remembered.

    ``rho`` is only used for that correction. It does not enter the traction
    otherwise -- sigma above is the stress, not the stress over density.

    WHY THE ISOPARAMETRIC MAP IS ESSENTIAL HERE
    -------------------------------------------
    An earlier version parameterised each edge by its straight CHORD: it took
    ``edge = p_b - p_a`` for the tangent, ``|edge|`` for the arc length, and
    interpolated the reference coordinate linearly between the two endpoints.
    For a P1 element that is exact, because the edge really is a straight line.

    For a P2 element it is wrong in three separate ways at once -- the tangent
    direction, the arc-length measure ds, and the location of the quadrature
    point in reference coordinates.  The mid-side node sits ON the arc, so the
    true edge is a parabola through three points, not a chord through two.  The
    symptom was a drag of 3.234 against a reaction-method 5.696, a 76%
    disagreement that appeared ONLY on P2 and so looked like a P2 bug rather
    than a traction-integral bug.

    The fix is to do what the finite element method does everywhere else: map
    from the reference element.  Walking the reference edge and letting the
    element's own shape functions carry both the geometry and the fields makes
    the routine exact for any element order, and it needs no special case for
    curved edges -- they are handled by the same code path as straight ones.

        x(s)  = sum_a N_a(xi(s)) x_a           position
        dx/ds = sum_a dN_a/dxi . dxi/ds x_a    tangent
        ds    = |dx/ds| ds_ref                 arc length
        n     = (t_y, -t_x)/|t|                normal, oriented below

    This is also why the quadrature is raised to 3 points: on a curved edge the
    integrand is no longer a low-degree polynomial in the parameter.
    """
    on_body = mesh.sets[body_set]
    #  Resolve the pressure convention BEFORE the early return, so the label is
    #  reported identically whether or not the body has any edges on this mesh.
    if k is None:
        p_used, convention = p_nodal, "as supplied (assumed mean p)"
    else:
        from ..turbulence.rans import true_pressure
        p_used = true_pressure(p_nodal, k, rho=rho)
        convention = "mean p = p_star - (2/3) rho k"
    if not on_body.any():
        return dict(Fx=0.0, Fy=0.0, method="traction", n_edges=0,
                    pressure=convention)

    etype = maps.vel_etype
    nv = etype.n_vertices
    conn = mesh.connect
    coords = mesh.coords
    U = u_sol[:maps.n_vel_dofs]

    #  3-point Gauss on [-1, 1]: exact to degree 5, enough for the curved map.
    gp = np.array([-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0)])
    gw = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])

    #  Reference-space endpoints of each edge, in the element's own numbering.
    ref = etype.ref_nodes

    Fx = Fy = 0.0
    n_edges = 0

    for e in range(conn.shape[0]):
        verts = conn[e, :nv]
        xy_e = coords[conn[e]]                    # ALL nodes, including mid-sides
        ue = U[2 * conn[e]]
        ve = U[2 * conn[e] + 1]
        pe = p_used[conn[e]]

        for a in range(nv):
            b = (a + 1) % nv
            na, nb = int(verts[a]), int(verts[b])
            if not (on_body[na] and on_body[nb]):
                continue
            n_edges += 1

            ra, rb = ref[a], ref[b]
            #  Interior reference point, used once to orient the normal.
            r_in = ref[:nv].mean(axis=0)

            for s, w in zip(gp, gw):
                t = 0.5 * (s + 1.0)               # [-1,1] -> [0,1]
                rp = ra + t * (rb - ra)           # reference point on the edge

                N = etype.shape(*rp)
                dN = etype.shape_grad(*rp)        # (n_nodes, 2) d/dxi, d/deta

                #  Tangent by the chain rule through the reference edge
                #  direction.  This is what makes the routine exact on a curved
                #  edge: the geometry is carried by the SAME basis as the fields.
                dref = 0.5 * (rb - ra)            # dxi/ds on [-1,1]
                dxds = np.einsum("ai,i,aj->j", dN, dref, xy_e)
                Ls = float(np.hypot(*dxds))
                if Ls < 1e-14:
                    continue
                tx, ty = dxds / Ls

                #  Orient the normal so it points from the body surface INTO the
                #  fluid, which is the convention  F = INT sigma.n ds  requires
                #  in order to return the force the fluid exerts ON the body.
                #
                #  The reliable test is against the element's own interior: the
                #  outward normal must point AWAY from it, so the vector from the
                #  edge point to the interior must have a negative component
                #  along n.  Hence flip when that component is POSITIVE.
                #
                #  Verified numerically on the cylinder against the analytic
                #  radial direction: with this orientation  n . r_hat = +1.000
                #  on every body edge, for both P1 and P2.  An earlier version
                #  tested the opposite sense and never fired, leaving the normal
                #  inverted -- the symptom was a drag of the right magnitude with
                #  the wrong sign, which is easy to mistake for a bad
                #  discretisation rather than a one-character orientation error.
                nx, ny = ty, -tx
                xp = N @ xy_e
                x_in = etype.shape(*r_in) @ xy_e
                if (x_in - xp) @ np.array([nx, ny]) < 0.0:
                    nx, ny = -nx, -ny

                #  Physical gradients at this point, via the element Jacobian.
                Jinv, _ = el.jacobian_data(xy_e[None, ...], dN)
                g = el.push_forward(Jinv, dN)[0]

                dudx = float(g[:, 0] @ ue)
                dudy = float(g[:, 1] @ ue)
                dvdx = float(g[:, 0] @ ve)
                dvdy = float(g[:, 1] @ ve)
                pg = float(N @ pe)

                sxx = -pg + 2.0 * mu * dudx
                syy = -pg + 2.0 * mu * dvdy
                sxy = mu * (dudy + dvdx)

                ds = Ls * w                       # |dx/ds| already includes 1/2
                Fx += (sxx * nx + sxy * ny) * ds
                Fy += (sxy * nx + syy * ny) * ds

    return dict(Fx=float(Fx), Fy=float(Fy), method="traction",
                n_edges=n_edges, pressure=convention)


def force_coefficients(Fx, Fy, rho, u_ref, l_ref):
    """Non-dimensionalise a force into drag and lift coefficients.

        C_D = 2 F_x / (rho U^2 L) ,   C_L = 2 F_y / (rho U^2 L)

    The factor of 2 and the choice of reference length are conventions, and they
    must match the source a result is compared against.  For the Schafer-Turek
    cylinder benchmark: U is the MEAN inflow velocity and L the cylinder
    DIAMETER.  Using the peak inflow instead (which is 1.5x the mean for a
    parabolic profile) would misreport C_D by a factor of 2.25.
    """
    q = 0.5 * rho * u_ref * u_ref * l_ref
    return dict(Cd=Fx / q, Cl=Fy / q)
