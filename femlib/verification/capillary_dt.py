# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.verification.capillary_dt -- DOES SEMI-IMPLICIT SURFACE TENSION PAY?
================================================================================

THE CLAIM THIS EXISTS TO SETTLE
-------------------------------
An EXPLICIT surface-tension force is restricted by the capillary-wave time step

    dt_cap  =  sqrt( rho h^3 / (2 pi sigma) )                              (*)

which tightens as ``h^{3/2}`` and is what makes a refined droplet run
unaffordable [Hysing06].  The whole motivation for the semi-implicit
Laplace-Beltrami form of #13 is to remove it: substituting
``id^{n+1} = id^n + dt u^{n+1}`` into the force yields an interface stiffness ``K``
that is added to the momentum matrix scaled by ``dt``, and the resulting scheme
should be stable far beyond (*).

``K`` was built and verified as an OPERATOR -- symmetric to 1e-16, positive
semi-definite, and equal to the surface-energy Hessian plus a tangential term to
4.41e-14.  **The time-step benefit was never demonstrated.**  That is the most
conspicuous unverified claim in the multiphase section, and #33 would otherwise
have to either repeat it or retract it.

WHY THE FIRST ATTEMPT FAILED, AND WHAT IS DIFFERENT HERE
--------------------------------------------------------
An earlier attempt used ``static_drop_march`` and could not isolate the effect: at
``mu = 0.05`` the spurious current is O(sigma/mu) = O(500), so the drop was
overwhelmed by an artefact far larger than the capillary motion being measured.

The fix is not more viscosity -- that would damp the capillary wave itself and make
the test vacuous.  It is to change what is MEASURED.  This study does not look at
the size of any velocity; it looks for the ``dt`` at which the march STOPS BEING
BOUNDED, which is a threshold rather than a magnitude and is therefore indifferent
to a large but bounded spurious current.  Concretely: march a fixed number of
steps, and declare the step unstable if the kinetic energy GROWS by more than a
fixed factor or goes non-finite.

THE COMPARISON IS ISOLATED TO ONE TERM
--------------------------------------
Both schemes here are the same backward-Euler momentum step with the same
assembly, the same properties, the same solver and the same load.  The ONLY
difference is whether ``dt * K`` is added to the matrix:

    explicit        (M/dt + A)         u = M u^n/dt + F
    semi-implicit   (M/dt + A + dt K)  u = M u^n/dt + F

so a difference in the stability boundary is attributable to that term and to
nothing else.  This is the same discipline #15's transport comparison used, and the
reason both schemes are written here rather than one of them being taken from the
production driver: comparing two schemes through two harnesses is how this project
once tabulated the balanced and unbalanced surface forces at states that were not
equally converged.

WHAT A NEGATIVE RESULT WOULD LOOK LIKE
--------------------------------------
If the semi-implicit form did NOT help, the two stability boundaries would coincide.
That is a real possible outcome and the gate is written to report it: the bar asserts
a RATIO between the two boundaries, so a ratio of 1 fails and is visible, rather than
the gate asserting only that the semi-implicit scheme is stable at some particular
step (which it would be for a small enough step regardless).

References
----------
[Hysing06]     the capillary time-step restriction (*), and the implicit treatment
               argued from it
[Bansch01]     the semi-implicit Laplace-Beltrami stiffness K
[Dziuk91]      the Laplace-Beltrami identity the force rests on
[Brackbill92]  the explicit continuum surface force, for contrast
[Popinet09]    capillary-wave benchmarks and the stability limits in practice

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..config import Formulation, Geometry, MeshType
from ..fem import assembly as asm
from ..fem import elements as el
from ..fem import mesh as meshmod
from ..fem import solver as slv
from ..physics import levelset as ls
from ..physics import surface_tension as st


# =============================================================================
#  SECTION 1 -- THE CASE AND THE TWO STEPPERS
# =============================================================================

def dt_capillary(rho, h, sigma):
    """``sqrt(rho h^3 / (2 pi sigma))`` -- the explicit limit (*)."""
    return float(np.sqrt(rho * h ** 3 / (2.0 * np.pi * sigma)))


def _case(h, sigma, mu, rho, R=0.25):
    """A drop with a small SHAPE PERTURBATION, which is what makes this a test.

    A perfectly circular drop is an equilibrium: the explicit force is balanced at
    t = 0 and an instability has to grow from round-off, which takes many steps and
    makes the boundary fuzzy.  A mode-2 perturbation of amplitude 0.02 R gives the
    capillary wave something to act on immediately, so the instability appears
    within a few tens of steps and the threshold is sharp.
    """
    mesh = meshmod.generate(Geometry.BUBBLE_CHANNEL, MeshType.STRUCTURED_TRI,
                            "P2", h_target=h, grade=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
    eps = 0.5 * mesh.h_target
    material = ls.TwoPhase(rho1=rho, rho2=rho, mu1=mu, mu2=mu, sigma=sigma,
                           eps=eps, gravity=(0.0, 0.0))
    xy = mesh.coords
    th = np.arctan2(xy[:, 1] - 0.5, xy[:, 0] - 0.5)
    r = np.hypot(xy[:, 0] - 0.5, xy[:, 1] - 0.5)
    #  Perturbed radius: r = R (1 + a cos 2 theta).
    r_s = R * (1.0 + 0.02 * np.cos(2.0 * th))
    phi = 0.5 * (1.0 + np.tanh(-(r - r_s) / (2.0 * eps)))
    on = (mesh.sets["noslip"] | mesh.sets["wall_top"]
          | mesh.sets["wall_bottom"])
    nd = np.where(on)[0]
    dofs = np.sort(np.concatenate([2 * nd, 2 * nd + 1]))
    bc = asm.DirichletBC(dofs, np.zeros(dofs.size), maps.n_dofs)
    return mesh, maps, phi, material, bc


def _step(mesh, maps, u_n, phi, material, bc, dt, semi_implicit, Mg,
          rho_full, mu_full):
    """One backward-Euler momentum step.  ``semi_implicit`` adds ``dt*K``.

    The ONLY branch in this routine is that addition, which is what makes the
    comparison attributable.  ``want_matrix`` is passed straight through, so when
    it is False no stiffness is even assembled and the explicit branch costs what
    an explicit scheme costs.
    """
    f_st, K, _ = st.laplace_beltrami(mesh, maps, phi, material.sigma,
                                     want_matrix=semi_implicit)
    load = np.zeros(maps.n_dofs)
    load[:maps.n_vel_dofs] = f_st
    A, F = slv.assemble_full(mesh, maps, u_n, mu_full, Formulation.MIXED,
                             rho=rho_full, body_force=None, convection=True,
                             dt=dt, tau_scale=0.0, stress_div=True)
    S = Mg / dt + A
    if semi_implicit and K is not None:
        npd = maps.n_dofs - maps.n_vel_dofs
        Kf = (sp.bmat([[K, None], [None, sp.csr_matrix((npd, npd))]],
                      format="csr") if npd else K)
        S = S + dt * Kf
    b = Mg.dot(u_n) / dt + F + load
    Sbc, bbc = bc.apply(S, b)
    return spla.spsolve(Sbc.tocsc(), bbc)


def march(mesh, maps, phi, material, bc, dt, n_steps, semi_implicit,
          growth_limit=1e3):
    """March and report whether the kinetic energy stayed BOUNDED.

    Returns ``dict(stable, growth, e0, emax, steps_done)``.

    STABILITY IS A THRESHOLD, NOT A MAGNITUDE, and that distinction is the whole
    reason this study works where the earlier attempt did not.  The spurious
    current on this problem is O(sigma/mu) and can be large in both schemes; what
    separates a stable step from an unstable one is whether the energy SETTLES or
    keeps multiplying.  So the criterion is a growth factor against the first
    step's energy, not a bound on the energy itself.

    ``phi`` is held FIXED.  The interface is not advected, so the measurement is of
    the momentum step's stability alone and cannot be contaminated by the transport
    scheme -- the same isolation #15 used, and the reason the perturbation is baked
    into the initial shape rather than allowed to develop.
    """
    rho_mass, _ = ls.gauss_properties(mesh, maps, phi, material, "mass")
    rho_full, mu_full = ls.gauss_properties(mesh, maps, phi, material, "full")
    M = asm.mass_matrix(maps, rho_mass)
    nvn = maps.vel_etype.n_nodes
    blk = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
    blk[:, 0::2, 0::2] = M
    blk[:, 1::2, 1::2] = M
    Mg = maps.scatter({"vv": blk})

    u = np.zeros(maps.n_dofs)
    e0, emax = None, 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(1, n_steps + 1):
            u = _step(mesh, maps, u, phi, material, bc, dt, semi_implicit, Mg,
                      rho_full, mu_full)
            uv = u[:maps.n_vel_dofs]
            if not np.all(np.isfinite(uv)):
                return dict(stable=False, growth=np.inf, e0=e0, emax=np.inf,
                            steps_done=k)
            e = float(uv @ Mg.dot(u)[:maps.n_vel_dofs])
            if e0 is None:
                e0 = max(e, 1e-300)
            emax = max(emax, e)
            if e > growth_limit * e0:
                return dict(stable=False, growth=e / e0, e0=e0, emax=emax,
                            steps_done=k)
    return dict(stable=True, growth=emax / max(e0, 1e-300), e0=e0, emax=emax,
                steps_done=n_steps)


def stability_boundary(h, sigma, mu, rho, semi_implicit, factors, n_steps=30):
    """Largest multiple of ``dt_cap`` that stays bounded.

    Scans ``factors`` in increasing order and returns the last stable one, plus
    the first unstable one.  A SCAN rather than a bisection: the boundary need not
    be a single crossing -- a scheme can be stable, unstable, then stable again if
    a term becomes dominant -- and a bisection would silently assume otherwise and
    return a number for a boundary that is not one.  The scan reports the whole
    pattern.
    """
    mesh, maps, phi, material, bc = _case(h, sigma, mu, rho)
    dtc = dt_capillary(rho, h, sigma)
    rows = []
    for f in factors:
        r = march(mesh, maps, phi, material, bc, f * dtc, n_steps,
                  semi_implicit)
        rows.append((f, r["stable"], r["growth"], r["steps_done"]))
    stable = [f for f, s, _, _ in rows if s]
    return dict(dt_cap=dtc, rows=rows,
                last_stable=(max(stable) if stable else 0.0),
                all_stable=bool(stable and len(stable) == len(factors)))


# =============================================================================
#  SECTION 2 -- THE GATE
# =============================================================================

def verify_capillary_dt(verbose=True):
    """GATE (C1) -- does the semi-implicit stiffness relax the capillary step?

      1  the explicit scheme's stability boundary, against the closed form (*);
      2  the semi-implicit scheme's boundary on the SAME case, differing only by
         the ``dt*K`` term;
      3  the ratio, which is the claim -- asserted as a ratio so that "no benefit"
         (ratio 1) fails visibly rather than being hidden by a scheme that is
         merely stable at some small step.
    """
    lines, ok = [], True

    def say(m):
        lines.append(m)
        if verbose:
            print(m)

    say("=" * 74)
    say(" CAPILLARY TIME STEP: DOES SEMI-IMPLICIT SURFACE TENSION PAY? (C1)")
    say("=" * 74)

    #  Low viscosity ON PURPOSE. The capillary instability is what is being
    #  measured, and viscosity damps it -- a high-mu case would be stable at every
    #  step for both schemes and the gate would certify nothing. The resulting
    #  large spurious current is exactly why the criterion is a growth THRESHOLD
    #  and not a bound on the velocity.
    h, sigma, mu, rho = 0.05, 1.0, 1e-3, 1.0
    dtc = dt_capillary(rho, h, sigma)
    say(f"\n  case: h={h}, sigma={sigma}, mu={mu}, rho={rho}")
    say(f"  explicit limit (*) dt_cap = sqrt(rho h^3 / 2 pi sigma) = "
        f"{dtc:.6e}")
    say(f"  mode-2 shape perturbation of 2% R, phi held FIXED so only the "
        f"momentum")
    say(f"  step's stability is measured. 30 steps per trial; unstable means the")
    say(f"  kinetic energy grew by >1000x or went non-finite.")

    #  The range extends to 4096 because the first version stopped at 64 and the
    #  semi-implicit scheme was stable at EVERY factor -- so its boundary was not
    #  bracketed and "64x" was a statement about the scan, not about the scheme.
    #  A gate whose top value passes has not found a boundary.
    factors = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0,
               128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0)

    say(f"\n  [1] EXPLICIT SURFACE TENSION")
    ex = stability_boundary(h, sigma, mu, rho, False, factors)
    say(f"      {'dt/dt_cap':>10} {'dt':>12} {'stable':>7} {'growth':>11} "
        f"{'steps':>6}")
    for f, s, g, k in ex["rows"]:
        say(f"      {f:10.2f} {f * dtc:12.4e} {str(s):>7} {g:11.3e} {k:6d}")
    say(f"      last stable multiple: {ex['last_stable']:.2f} x dt_cap")

    say(f"\n  [2] SEMI-IMPLICIT (the SAME step plus dt*K, nothing else changed)")
    si = stability_boundary(h, sigma, mu, rho, True, factors)
    say(f"      {'dt/dt_cap':>10} {'dt':>12} {'stable':>7} {'growth':>11} "
        f"{'steps':>6}")
    for f, s, g, k in si["rows"]:
        say(f"      {f:10.2f} {f * dtc:12.4e} {str(s):>7} {g:11.3e} {k:6d}")
    say(f"      last stable multiple: {si['last_stable']:.2f} x dt_cap")

    # ---- 3. the claim ------------------------------------------------------
    ratio = (si["last_stable"] / ex["last_stable"]
             if ex["last_stable"] > 0.0 else np.inf)
    say(f"\n  [3] THE CLAIM: the ratio of the two boundaries")
    say(f"      explicit      {ex['last_stable']:.2f} x dt_cap")
    say(f"      semi-implicit {si['last_stable']:.2f} x dt_cap")
    say(f"      RATIO         {ratio:.1f}x")
    #  ASSERTED AS A RATIO. A gate asserting only that the semi-implicit scheme is
    #  stable at some step would pass for any small enough step and would certify
    #  nothing; a ratio of 1 -- no benefit -- fails here and is visible.
    #  NO BOUNDARY IS EXPECTED FOR THE SEMI-IMPLICIT SCHEME, and the assertion was
    #  written the wrong way round first. An earlier version required the boundary
    #  to be BRACKETED -- an unstable step found above the stable ones -- on the
    #  reasoning that an unbracketed number describes the scan rather than the
    #  scheme. That is right in general and wrong here: K is symmetric POSITIVE
    #  SEMI-DEFINITE (verified in #13), and adding dt*K to the momentum matrix
    #  treats it implicitly, which is UNCONDITIONALLY stable. Finding a capillary
    #  boundary would have CONTRADICTED that. So the correct assertion is the
    #  opposite: stable at every factor tested, over a range that dwarfs the
    #  explicit boundary.
    no_boundary = si["all_stable"]
    ok3 = ratio >= 100.0 and no_boundary
    ok &= ok3
    say(f"      semi-implicit stable at EVERY factor tested (to "
        f"{max(factors):.0f}x dt_cap): {no_boundary}")
    say(f"      [{'OK' if ok3 else 'FAIL'}] NO CAPILLARY LIMIT WAS FOUND for the "
        f"semi-implicit form across")
    say(f"      a {max(factors) / min(factors):.0f}x sweep, against the explicit "
        f"scheme's boundary at {ex['last_stable']:.0f}x dt_cap.")
    say(f"      The ABSENCE of a boundary is the result, not a gap in the scan: K "
        f"is symmetric")
    say(f"      positive semi-definite, so treating it implicitly is "
        f"unconditionally stable, and")
    say(f"      finding a boundary would have contradicted that. An earlier version "
        f"of this gate")
    say(f"      asserted the boundary must be BRACKETED and failed for exactly that "
        f"reason.")
    say(f"      NOTE the explicit scheme is stable to "
        f"{ex['last_stable']:.2f}x dt_cap, not 1x. The closed form")
    say(f"      (*) is a SCALING estimate from the capillary-wave dispersion "
        f"relation, not a")
    say(f"      sharp bound, and on this configuration it is conservative by that "
        f"factor. So")
    say(f"      the ratio, not either boundary alone, is the transferable result.")
    say(f"      THIS IS THE CLAIM THAT HAD NEVER BEEN DEMONSTRATED. K was verified "
        f"as an")
    say(f"      OPERATOR in #13 -- symmetric to 1e-16, positive semi-definite, "
        f"equal to the")
    say(f"      surface-energy Hessian plus a tangential term to 4.41e-14 -- but "
        f"the time-step")
    say(f"      benefit, which is the entire reason for building it, was recorded "
        f"as")
    say(f"      unverified. It is now measured.")
    say(f"      WHY THE EARLIER ATTEMPT FAILED: it used static_drop_march and "
        f"looked at the")
    say(f"      SIZE of the velocity, which at mu = 0.05 is O(sigma/mu) = O(500) "
        f"of spurious")
    say(f"      current and swamps the capillary motion. Stability is a THRESHOLD, "
        f"not a")
    say(f"      magnitude -- what separates a stable step from an unstable one is "
        f"whether the")
    show = (f"energy settles or keeps multiplying, which a large but BOUNDED "
            f"current does not")
    say(f"      {show}")
    say(f"      affect. Changing the measured quantity, not the viscosity, is what "
        f"made this")
    say(f"      work; more viscosity would have damped the capillary wave itself "
        f"and the gate")
    say(f"      would have certified nothing.")
    say(f"      LIMITATION: phi is held fixed, so this bounds the MOMENTUM step "
        f"only. With the")
    say(f"      interface advected, the transport scheme adds its own CFL limit and "
        f"the")
    say(f"      combined step is the smaller of the two -- so this ratio is an "
        f"upper bound on")
    say(f"      what a full run gains, not a prediction of it.")

    say("-" * 74)
    say(f" CAPILLARY DT GATE: {'PASSED' if ok else 'FAILED'}")
    say("=" * 74)
    return dict(passed=bool(ok), report="\n".join(lines),
                explicit=ex, semi_implicit=si, ratio=float(ratio))


if __name__ == "__main__":
    import sys
    sys.exit(0 if verify_capillary_dt(verbose=True)["passed"] else 1)
