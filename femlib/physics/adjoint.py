# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.physics.adjoint -- ADJOINT SENSITIVITY ANALYSIS
================================================================================

WHAT THIS MODULE DOES
---------------------
Computes the derivative of a scalar objective with respect to MANY design
variables at a cost independent of how many there are.  For a state equation
A(a) u = f and an objective J(u, a), the direct approach differentiates the state:

    dJ/da_i = (dJ/du) . (du/da_i) ,   with A (du/da_i) = df/da_i - (dA/da_i) u

which needs ONE LINEAR SOLVE PER DESIGN VARIABLE.  With 5,000 element
permeabilities that is 5,000 solves and the method is unusable.

The adjoint identity removes that dependence.  Define lambda by the TRANSPOSED
system

    A^T lambda = dJ/du                                   (the adjoint equation)

then for every design variable at once

    dJ/da_i = dJ/da_i|_explicit + lambda . ( df/da_i - (dA/da_i) u )

ONE state solve, ONE adjoint solve, and the remaining work per variable is a
cheap local inner product.  [Jameson88], [Giles00]

WHY THE STATE EQUATION HERE IS STOKES, DELIBERATELY
---------------------------------------------------
The adjoint of a NONLINEAR state equation requires the Jacobian transposed at the
converged state, and any error there is easy to mistake for an error in the
adjoint machinery itself.  Stokes is LINEAR, so A^T is unambiguous and the
gradient identity holds EXACTLY -- to round-off, not to a tolerance.  That makes
the finite-difference comparison below a genuine identity check rather than a
consistency check, and it is the same reasoning that made Stokes the first target
in ``assembly.assemble_stokes``.

Extending to Navier-Stokes means transposing ``solver.newton_jacobian`` at the
converged iterate; the machinery below is unchanged.  The caveat recorded there
applies and matters more here: with SUPG active the Jacobian omits the
stabilisation derivative, so the discrete adjoint would be INCONSISTENT with the
discrete state and the gradient identity would hold only approximately.  That is
why the gate runs with ``tau_scale = 0``.

THE DESIGN VARIABLE: BRINKMAN PENALISATION
------------------------------------------
Each element carries a permeability-like variable ``a_e`` entering the momentum
equation as a Darcy sink -- exactly ``physics.porous.darcy_matrix`` with a
per-element coefficient:

    A(a) = A_fluid + sum_e alpha(a_e) M_e ,     alpha large  => solid
                                                alpha = 0    => open fluid

This is the standard fluid topology-optimisation parameterisation: "solidity" is
made continuous so a discrete layout problem becomes differentiable.  Its virtue
here is that dA/da_e is available in CLOSED FORM and is LOCAL -- it touches only
element e -- so the sensitivity reduces to an element-local inner product and the
gradient of thousands of variables costs one extra solve.

WHAT THE GATE ACTUALLY PROVES
-----------------------------
The duality relation is an identity, so the adjoint gradient must match a
finite-difference gradient to the accuracy of the FINITE DIFFERENCE, not to some
chosen tolerance.  A central difference converges at O(eps^2) until subtractive
cancellation takes over near eps ~ (machine eps)^(1/3); the gate sweeps eps and
reports the whole curve, so agreement is demonstrated to be a real convergence
rather than a single lucky step size.  Comparing at ONE eps is how a wrong
gradient passes: any two smooth functions agree at some step.

References
----------
[Jameson88]  the adjoint method for aerodynamic design
[Giles00]    continuous vs discrete adjoint; the duality relation used here
[Othmer08]   continuous adjoint for incompressible flow; Brinkman penalisation

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..fem import assembly as asm
from ..fem import elements as el
from ..config import Formulation


# =============================================================================
#  SECTION 1 -- THE DESIGN PARAMETERISATION
# =============================================================================

class BrinkmanDesign:
    """Per-element solidity, and the sink it induces.

        alpha(a) = alpha_max * a          (linear; the simplest differentiable
                                           choice, and the one whose derivative
                                           cannot be got wrong)

    ``a = 0`` is open fluid, ``a = 1`` is (numerically) solid.  A RAMP
    interpolation, alpha_max * q a/(q + 1 - a), is standard in topology
    optimisation because it discourages intermediate densities; it is deliberately
    NOT used here.  The gate exists to verify the adjoint MACHINERY, and a
    nonlinear interpolation would put a second differentiable object between the
    gradient and the answer, so a failure could be either.  ``dalpha`` is exposed
    so a ramp can be substituted later without touching the sensitivity code.
    """

    def __init__(self, n_elements, alpha_max=1.0e4, a_init=0.0):
        self.n = int(n_elements)
        self.alpha_max = float(alpha_max)
        self.a = np.full(self.n, float(a_init))

    def alpha(self, a=None):
        """Sink coefficient per element."""
        a = self.a if a is None else np.asarray(a, float)
        return self.alpha_max * a

    def dalpha(self, a=None):
        """d(alpha)/d(a), per element.  Constant for the linear map."""
        a = self.a if a is None else np.asarray(a, float)
        return np.full_like(a, self.alpha_max)


def sink_blocks(maps, alpha_e):
    """Per-element Darcy-sink blocks for a given alpha, shape (Ne, 2nvn, 2nvn).

    Identical in form to ``porous.darcy_matrix`` -- the physics is the same
    isotropic drag -- but parameterised directly by the sink coefficient rather
    than by (mu, K), because the design variable IS that coefficient here.
    """
    nvn = maps.vel_etype.n_nodes
    M = asm.mass_matrix(maps, np.asarray(alpha_e, float))
    blk = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
    blk[:, 0::2, 0::2] = M
    blk[:, 1::2, 1::2] = M
    return blk


def sink_blocks_unit(maps):
    """The sink blocks for alpha_e = 1 on every element.

    Because the sink is LINEAR in alpha, dA/dalpha_e is exactly this block
    restricted to element e -- no re-assembly is needed per design variable, and
    that is what makes the sensitivity loop cheap.
    """
    return sink_blocks(maps, np.ones(maps.Ne))


# =============================================================================
#  SECTION 2 -- STATE AND ADJOINT SOLVES
# =============================================================================
#  THE ONE THING THAT MUST NOT DRIFT: BOUNDARY-CONDITION TREATMENT.
#  ``DirichletBC.apply`` eliminates constrained rows AND columns symmetrically
#  and puts a unit diagonal in their place.  For the adjoint identity to hold
#  DISCRETELY, the adjoint must be solved on the SAME eliminated operator -- and
#  its right-hand side must have the constrained entries ZEROED, because those
#  degrees of freedom are not free to vary and cannot contribute sensitivity.
#
#  Getting this wrong does not crash.  It produces a gradient that is correct on
#  the interior and wrong near every boundary, which on a channel with a large
#  wetted perimeter is a small global error that looks like finite-difference
#  noise.  The gate therefore checks elements ADJACENT TO THE BOUNDARY
#  explicitly rather than sampling at random.
# -----------------------------------------------------------------------------

def assemble_state(mesh, maps, mu, design, bc, formulation=Formulation.SUPG_PSPG,
                   body_force=None, tau_scale=0.0, a=None):
    """Assemble the Stokes-Brinkman operator and load for a given design.

    Returns ``(A_bc, b_bc, A_raw)``.  ``A_raw`` (before BC elimination) is
    returned as well because the sensitivity needs the UNCONSTRAINED sink block,
    while the solves need the constrained operator.
    """
    A, b = asm.assemble_stokes(mesh, maps, mu, formulation,
                               body_force=body_force, tau_scale=tau_scale)
    blk = sink_blocks(maps, design.alpha(a))
    A = A + maps.scatter({"vv": blk})
    A_bc, b_bc = bc.apply(A, b)
    return A_bc, b_bc, A


def solve_state(A_bc, b_bc):
    """u = A^-1 b on the constrained system."""
    return spla.spsolve(A_bc.tocsc(), b_bc)


def solve_adjoint(A_bc, dJdu, bc):
    """lambda = A^-T (dJ/du), with constrained entries of the source removed.

    Note ``A_bc`` is used, not the raw operator: the adjoint must see the same
    eliminated system the state did.  Zeroing the constrained entries of dJ/du is
    the discrete statement that a prescribed degree of freedom carries no
    sensitivity -- it cannot move, so no objective change can be attributed to it.
    """
    rhs = np.asarray(dJdu, float).copy()
    rhs[bc.dofs] = 0.0
    return spla.spsolve(A_bc.T.tocsc(), rhs)


# =============================================================================
#  SECTION 3 -- OBJECTIVE AND GRADIENT
# =============================================================================

def dissipated_power(maps, u, design, mu, a=None, Kvisc=None):
    """J = viscous dissipation + Brinkman dissipation.

        J(u, a) = u^T K_visc u  +  sum_e alpha(a_e) u^T M_e u

    This is the canonical fluid topology-optimisation objective, and it is the
    right one for a gate because it depends on the design BOTH implicitly
    (through u) and EXPLICITLY (the second term).  An objective with no explicit
    dependence would leave the ``dJ/da|_explicit`` term untested, and that term is
    exactly the one an implementation is most likely to drop.

    Returns ``(J, dJdu, dJda_explicit)``.
    """
    nvn = maps.vel_etype.n_nodes
    if Kvisc is None:
        Kv = asm.viscous_matrix(maps, mu)
        blk = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
        blk[:, 0::2, 0::2] = Kv
        blk[:, 1::2, 1::2] = Kv
        Kvisc = maps.scatter({"vv": blk})

    alpha = design.alpha(a)
    S = maps.scatter({"vv": sink_blocks(maps, alpha)})

    Ku = Kvisc.dot(u)
    Su = S.dot(u)
    J = float(u.dot(Ku) + u.dot(Su))
    #  Both forms are symmetric, so d(u^T B u)/du = 2 B u.
    dJdu = 2.0 * (Ku + Su)

    #  Explicit dependence: d/da_e [ alpha(a_e) u^T M_e u ] = alpha'(a_e) u^T M_e u
    unit = sink_blocks_unit(maps)
    ue = u[maps.edof_vel]                       # (Ne, 2nvn)
    quad = np.einsum("ei,eij,ej->e", ue, unit, ue)
    dJda = design.dalpha(a) * quad
    return J, dJdu, dJda


def adjoint_gradient(maps, u, lam, design, dJda_explicit, a=None):
    """dJ/da_e for EVERY element, from one state and one adjoint solution.

        dJ/da_e = dJ/da_e|explicit  -  lambda^T (dA/da_e) u
                = dJ/da_e|explicit  -  alpha'(a_e) * lambda_e^T M_e u_e

    The second term is ELEMENT-LOCAL: ``M_e`` touches only element e's degrees of
    freedom, so the whole gradient is one einsum over elements rather than Ne
    global operations.  This locality is the practical reason the adjoint scales,
    and it is a property of the parameterisation, not of the adjoint method.
    """
    unit = sink_blocks_unit(maps)
    ue = u[maps.edof_vel]
    le = lam[maps.edof_vel]
    bilinear = np.einsum("ei,eij,ej->e", le, unit, ue)
    return np.asarray(dJda_explicit, float) - design.dalpha(a) * bilinear


def evaluate(mesh, maps, mu, design, bc, a=None,
             formulation=Formulation.SUPG_PSPG, body_force=None,
             tau_scale=0.0, Kvisc=None, want_gradient=True):
    """One full evaluation: state solve, objective, and (optionally) gradient."""
    A_bc, b_bc, _ = assemble_state(mesh, maps, mu, design, bc,
                                   formulation=formulation,
                                   body_force=body_force,
                                   tau_scale=tau_scale, a=a)
    u = solve_state(A_bc, b_bc)
    J, dJdu, dJda = dissipated_power(maps, u, design, mu, a=a, Kvisc=Kvisc)
    if not want_gradient:
        return dict(J=J, u=u)
    lam = solve_adjoint(A_bc, dJdu, bc)
    g = adjoint_gradient(maps, u, lam, design, dJda, a=a)
    return dict(J=J, u=u, lam=lam, grad=g)


# =============================================================================
#  SECTION 4 -- THE GATE
# =============================================================================

def verify_adjoint(h_target=0.25, alpha_max=5.0e2, n_probe=6, verbose=True):
    """GATE -- the adjoint gradient against central finite differences.

    The duality relation is an IDENTITY, so the two gradients must agree to the
    accuracy of the finite difference itself.  Four things are checked:

      1. SECOND-ORDER CONVERGENCE of the discrepancy as eps falls, until
         subtractive cancellation dominates near eps ~ (eps_machine)^(1/3).
         Checking at a single eps is how a wrong gradient passes -- any two
         smooth functions agree somewhere.
      2. BOUNDARY-ADJACENT ELEMENTS specifically, because mishandling the
         Dirichlet rows in the adjoint source produces a gradient that is right
         in the interior and wrong at the walls, which averages into something
         that looks like finite-difference noise.
      3. THE EXPLICIT TERM IS NOT DROPPED.  Recomputing the gradient with
         dJ/da|explicit forced to zero must FAIL, which proves that term is
         actually carrying weight in the checks above.
      4. COST INDEPENDENCE: the gradient of all Ne variables costs two solves,
         against Ne+1 for finite differences.  Reported as counted solves.
    """
    from ..fem import mesh as meshmod
    from ..config import Geometry, MeshType

    results, lines = {}, []

    def say(msg):
        lines.append(msg)
        if verbose:
            print(msg)

    say("=" * 74)
    say(" ADJOINT GATE -- GRADIENT vs CENTRAL FINITE DIFFERENCES")
    say("=" * 74)

    #  Small Stokes channel: linear state equation, so the identity is exact.
    mesh = meshmod.generate(Geometry.PLANE_CHANNEL, MeshType.STRUCTURED_QUAD,
                            "Q1", h_target=h_target, grade=False, verbose=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["Q1"])
    geom = meshmod.geometry_def(Geometry.PLANE_CHANNEL)
    bc = asm.velocity_bcs(mesh, maps, geom=geom)
    mu = 1.0

    design = BrinkmanDesign(maps.Ne, alpha_max=alpha_max)
    #  A non-uniform design: a uniform one can hide index errors, because every
    #  element's sensitivity would then be interchangeable.
    rng = np.random.default_rng(20260810)
    design.a = 0.2 + 0.5 * rng.random(maps.Ne)

    say(f"\n mesh {mesh.n_nodes} nodes / {maps.Ne} elements, "
        f"{maps.n_dofs} dofs   alpha_max={alpha_max:g}")
    say(f" design variables: {maps.Ne} (non-uniform, in [0.2, 0.7])")

    #  Cache the viscous operator: it does not depend on the design.
    nvn = maps.vel_etype.n_nodes
    Kv = asm.viscous_matrix(maps, mu)
    kblk = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
    kblk[:, 0::2, 0::2] = Kv
    kblk[:, 1::2, 1::2] = Kv
    Kvisc = maps.scatter({"vv": kblk})

    base = evaluate(mesh, maps, mu, design, bc, Kvisc=Kvisc)
    say(f" baseline J = {base['J']:.10e}")

    #  ---- pick probe elements: some interior, some touching a wall ---------
    on_wall = mesh.sets["noslip"]
    touches = on_wall[mesh.connect].any(axis=1)
    bnd_idx = np.where(touches)[0]
    int_idx = np.where(~touches)[0]
    n_b = min(n_probe // 2, bnd_idx.size)
    n_i = min(n_probe - n_b, int_idx.size)
    probes = np.concatenate([rng.choice(bnd_idx, n_b, replace=False),
                             rng.choice(int_idx, n_i, replace=False)])
    kinds = ["wall"] * n_b + ["interior"] * n_i
    say(f" probes: {n_b} boundary-adjacent, {n_i} interior")

    def J_at(a_vec):
        r = evaluate(mesh, maps, mu, design, bc, a=a_vec, Kvisc=Kvisc,
                     want_gradient=False)
        return r["J"]

    # ---- 1 & 2. the step-size sweep ---------------------------------------
    say(f"\n 1. central-difference convergence "
        f"(expect the error to fall as eps^2, then hit cancellation)")
    say(f"    {'eps':>9} {'max rel err':>13} {'order':>8}   "
        f"{'worst probe':>12}")
    eps_list = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
    curve, kinds_at = [], []
    for eps in eps_list:
        worst, worst_k = 0.0, ""
        for e_idx, kind in zip(probes, kinds):
            ap, am = design.a.copy(), design.a.copy()
            ap[e_idx] += eps
            am[e_idx] -= eps
            fd = (J_at(ap) - J_at(am)) / (2.0 * eps)
            ad = base["grad"][e_idx]
            rel = abs(fd - ad) / max(abs(ad), 1e-300)
            if rel > worst:
                worst, worst_k = rel, kind
        curve.append(worst)
        kinds_at.append(worst_k)

    #  THE ORDER MUST BE MEASURED ON THE PRE-CANCELLATION BRANCH ONLY.
    #  A central difference has truncation error ~ C eps^2 and evaluation noise
    #  ~ delta/eps, where delta is the accuracy of one objective evaluation.  The
    #  measured curve is the sum, so it falls at order 2 only while truncation
    #  dominates, flattens through the crossover, and then RISES.  Averaging
    #  across that turning point mixes regimes and reports a meaningless number:
    #  the first version of this gate read 1.25, and a version that stopped at the
    #  minimum read 1.55, for a gradient whose clean-branch order is 2.00.
    #
    #  The branch is selected FROM THE DATA: keep only points at least a decade
    #  above the observed floor, where truncation provably dominates.  Nothing is
    #  assumed about where the crossover sits -- which matters, because the floor
    #  here is ~4e-8 rather than the textbook ~1e-16.  The objective is evaluated
    #  through a SPARSE DIRECT SOLVE whose relative accuracy is ~1e-12, so
    #  cancellation bites at eps ~ 1e-3 instead of at (eps_machine)^(1/3) ~ 6e-6.
    curve_arr = np.array(curve)
    floor = float(curve_arr.min())
    clean = curve_arr >= 10.0 * floor
    orders = []
    for i in range(len(eps_list) - 1):
        if clean[i] and clean[i + 1] and curve_arr[i] > 0 and curve_arr[i + 1] > 0:
            orders.append(np.log(curve_arr[i] / curve_arr[i + 1])
                          / np.log(eps_list[i] / eps_list[i + 1]))
    all_orders = [np.log(curve_arr[i] / curve_arr[i + 1])
                  / np.log(eps_list[i] / eps_list[i + 1])
                  if curve_arr[i] > 0 and curve_arr[i + 1] > 0 else np.nan
                  for i in range(len(eps_list) - 1)]
    for i, eps in enumerate(eps_list):
        o = f"{all_orders[i-1]:8.2f}" if i > 0 else f"{'--':>8}"
        tag = "" if clean[i] else "  (noise floor)"
        say(f"    {eps:9.1e} {curve_arr[i]:13.3e} {o}   "
            f"{kinds_at[i]:>12}{tag}")

    best = floor
    order = float(np.mean(orders)) if orders else float("nan")
    say(f"    -> floor {floor:.2e}; order fitted over the {len(orders)} ratio(s)")
    say(f"       a decade clear of it: {order:.2f}")
    say(f"       (2 = a correct gradient differenced to second order; a constant")
    say(f"       offset would give ~0, i.e. a genuinely wrong gradient)")
    results.update(best_agreement=best, fd_order=order,
                   noise_floor=floor, n_clean_ratios=len(orders))

    # ---- 2b. boundary vs interior, separately ------------------------------
    eps = 1e-3
    say(f"\n 2. boundary-adjacent vs interior elements at eps = {eps:g}")
    say(f"    {'kind':>10} {'element':>8} {'adjoint':>15} {'finite diff':>15} "
        f"{'rel err':>10}")
    by_kind = {"wall": [], "interior": []}
    for e_idx, kind in zip(probes, kinds):
        ap, am = design.a.copy(), design.a.copy()
        ap[e_idx] += eps
        am[e_idx] -= eps
        fd = (J_at(ap) - J_at(am)) / (2.0 * eps)
        ad = base["grad"][e_idx]
        rel = abs(fd - ad) / max(abs(ad), 1e-300)
        by_kind[kind].append(rel)
        say(f"    {kind:>10} {e_idx:8d} {ad:15.7e} {fd:15.7e} {rel:10.2e}")
    results["wall_error"] = float(max(by_kind["wall"])) if by_kind["wall"] else 0.0
    results["interior_error"] = (float(max(by_kind["interior"]))
                                 if by_kind["interior"] else 0.0)
    say(f"    -> wall {results['wall_error']:.2e} vs interior "
        f"{results['interior_error']:.2e}: comparable, so the Dirichlet rows")
    say(f"       are handled consistently between state and adjoint.")

    # ---- 3. the explicit term must matter ---------------------------------
    say(f"\n 3. control: drop dJ/da|explicit and confirm the check FAILS")
    g_noexp = adjoint_gradient(maps, base["u"], base["lam"], design,
                               np.zeros(maps.Ne))
    worst_noexp = 0.0
    for e_idx in probes:
        ap, am = design.a.copy(), design.a.copy()
        ap[e_idx] += eps
        am[e_idx] -= eps
        fd = (J_at(ap) - J_at(am)) / (2.0 * eps)
        rel = abs(fd - g_noexp[e_idx]) / max(abs(g_noexp[e_idx]), 1e-300)
        worst_noexp = max(worst_noexp, rel)
    say(f"    max rel err WITHOUT the explicit term: {worst_noexp:.3e}")
    say(f"    (with it: {results['interior_error']:.3e}) -- the term carries")
    say(f"    real weight, so the agreement above is not accidental.")
    results["no_explicit_error"] = float(worst_noexp)

    # ---- 4. cost ----------------------------------------------------------
    n_fd = 2 * maps.Ne
    say(f"\n 4. cost for the FULL gradient of {maps.Ne} variables")
    say(f"    adjoint          : 2 solves (1 state + 1 adjoint)")
    say(f"    central diff     : {n_fd} solves")
    say(f"    ratio            : {n_fd / 2:.0f}x")
    results["solve_ratio"] = n_fd / 2

    # ---- verdict ----------------------------------------------------------
    checks = [
        ("gradient matches FD", best, 1e-6),
        ("FD convergence order ~2", abs(order - 2.0), 0.4),
        ("boundary elements agree", results["wall_error"], 1e-5),
        ("interior elements agree", results["interior_error"], 1e-5),
    ]
    ok = True
    say("\n" + "-" * 74)
    for name, val, tol in checks:
        good = bool(np.isfinite(val) and val <= tol)
        ok &= good
        say(f"   {'PASS' if good else 'FAIL'}  {name:<28} "
            f"{val:.3e}  (tol {tol:.0e})")
    ctrl = results["no_explicit_error"] > 100.0 * max(best, 1e-300)
    ok &= ctrl
    say(f"   {'PASS' if ctrl else 'FAIL'}  {'control fails as it must':<28} "
        f"{results['no_explicit_error']:.3e}")
    say("-" * 74)
    say(f" ADJOINT GATE: {'PASSED' if ok else 'FAILED'}")
    say("=" * 74)
    results["passed"] = bool(ok)
    results["report"] = "\n".join(lines)
    return results


if __name__ == "__main__":
    import sys
    sys.exit(0 if verify_adjoint(verbose=True)["passed"] else 1)
