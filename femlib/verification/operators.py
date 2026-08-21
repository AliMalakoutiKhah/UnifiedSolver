# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.verification.operators -- WHICH VISCOUS OPERATOR, MEASURED
================================================================================

THE QUESTION THIS MODULE EXISTS TO ANSWER
-----------------------------------------
The momentum equation can be discretised with either of two viscous operators:

    Laplacian          INT mu grad w : grad u
    stress-divergence  INT mu (grad w + grad w^T) : grad u

They differ by  INT mu grad w : grad u^T, which for CONSTANT mu integrates to
-INT mu (div w)(div u) plus a boundary term and vanishes for a divergence-free
field.  So with constant viscosity the two are interchangeable, and every
manufactured solution in ``mms.py`` uses constant viscosity.

That is a structural blind spot, not an oversight in any one test: no
constant-mu study CAN distinguish them.  The consequence was concrete.  The
turbulent channel driver ran the Laplacian form throughout the project -- with
nu_t/nu ~ 60 varying as kappa*y across the first few elements -- and
``picard_solve`` did not even expose the flag to change it.  The claim that this
mattered was written in a docstring ("the Laplacian form is then solving a
different problem") and never measured.

WHAT IS MEASURED HERE
---------------------
A manufactured solution with a spatially varying viscosity, in three pairings:

    operator            source built for      expected
    -----------------   -------------------   ----------------------------------
    stress-divergence   itself                full order (measured 3.04 / 1.99)
    Laplacian           itself                full order (measured 2.99 / 1.98)
    Laplacian           stress-divergence     STALL      (measured -0.04, and
                                                          the finest error is
                                                          1.056x the coarsest)

The first two establish that BOTH operators are correctly assembled with a
variable coefficient -- which is what makes the third interpretable.  Without
them, a stall could be an assembly bug rather than an inconsistency.

The third is the load-bearing result, and note the form it takes: an assertion
that something does NOT converge.  Error flattening or growing under refinement
is the signature of an inconsistent operator rather than an under-resolved one,
and that signature has now appeared four times in this project -- twice on the
FVM side (the global-mass solvability condition, and the missing non-orthogonal
correction), once with penalty locking at L2 order -0.27, and here.

WHY THIS IS A SEPARATE MODULE
-----------------------------
It began inside ``mms.py`` and the registry coverage gate refused it: mms.py is
declared as verified-by-benchmark (the full convergence study takes minutes) and
a module cannot be both benchmarked and gated.  That refusal was correct.  This
check runs in 0.4 s and is the evidence for a correctness decision, so it belongs
in the suite that runs every time rather than in a benchmark nobody runs before
committing -- which means it needs a module of its own.

References
----------
[GreshoSani00]  the weak forms of both operators and the boundary terms each
                one implies
[Roache02]      MMS methodology and the order-of-accuracy test

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np

from ..fem import assembly as asm
from ..fem import elements as el
from ..fem import mesh as meshmod
from ..config import Formulation, Geometry, MeshType
from .mms import l2_error, h1_seminorm_error, observed_order, verify_derivatives


# =============================================================================
#  SECTION 1 -- THE MANUFACTURED SOLUTION
# =============================================================================

class VariableViscosityMMS:
    """Taylor-Green velocity with a SPATIALLY VARYING viscosity.

    WHY THIS CASE EXISTS, AND WHAT IT SETTLES
    -----------------------------------------
    Every momentum MMS case in this module uses a CONSTANT mu.  That is exactly
    the regime in which the two viscous operators coincide:

        Laplacian        INT mu grad w : grad u
        stress-divergence INT mu (grad w + grad w^T) : grad u

    differ by  INT mu grad w : grad u^T, which for constant mu integrates to
    -INT mu (div w)(div u) plus a boundary term, and vanishes for a
    divergence-free field.  So a constant-mu study is STRUCTURALLY BLIND to the
    difference between them, and both pass at the same order -- which is what
    made it possible for the turbulent path to run the wrong operator for the
    whole project without any gate noticing.

    This is the same class of blindness as the PSPG parameter that was invisible
    at mu = rho = 1, recorded in ``TurbulenceRegimeMMS``.

    THE MANUFACTURED SOLUTION.  The velocity and pressure are Taylor-Green, so
    the field stays divergence-free and every term is non-zero.  The viscosity is

        mu(x, y) = mu0 * (1 + a * exp(b * y))

    chosen to mimic what a turbulence closure produces: strictly positive,
    smooth, and varying by a large factor across the domain in ONE direction, as
    nu_t does across a boundary layer.  The default a = 60, b = 1 spans
    mu/mu0 from 61 to 164 -- the nu_t/nu ~ 60 of the channel.

    THE SOURCE TERM IS DIFFERENT FOR THE TWO OPERATORS, and that is the point.
    The momentum residual is the divergence of the true stress:

        div(2 mu S) = mu lap(u) + 2 (grad mu . S)_i          [stress-divergence]

    where S = (grad u + grad u^T)/2, using div(u) = 0.  Written out,

        [div(2 mu S)]_x = mu lap(u) + 2 dmu/dx du/dx + dmu/dy (du/dy + dv/dx)
        [div(2 mu S)]_y = mu lap(v) + dmu/dx (du/dy + dv/dx) + 2 dmu/dy dv/dy

    whereas the Laplacian form discretises

        div(mu grad u) = mu lap(u) + grad mu . grad u
        [.]_x = mu lap(u) + dmu/dx du/dx + dmu/dy du/dy
        [.]_y = mu lap(v) + dmu/dx dv/dx + dmu/dy dv/dy

    The two agree only where grad mu = 0.  Because the source is built from the
    operator being tested, EACH form is consistent with its own source, and both
    must converge at full order.  That is the honest test: it verifies that both
    operators are correctly ASSEMBLED, and it separates that question from which
    operator is the physically right one.

    WHAT THE PHYSICAL COMPARISON THEN IS.  Solve with the stress-divergence
    SOURCE (the physical momentum equation) using each operator in turn.  The
    stress-divergence operator must converge at full order; the Laplacian one
    must STALL, because it is a consistent discretisation of a different
    equation.  ``run_variable_viscosity_mms(mismatch=True)`` does this, and it is
    the measurement that makes "the Laplacian form is solving a different
    problem" a number instead of an assertion.

    Reference: the operator identity is standard; see [GreshoSani00] for the weak
    forms and the boundary terms each one implies.
    """

    name = "variable_viscosity"

    def __init__(self, k=np.pi, mu0=1.0, a=60.0, b=1.0):
        self.k = k
        #  mu0 factors out of the viscous term entirely, so it is kept at 1 and
        #  the RANGE is set by a and b.  Carried as a parameter anyway because a
        #  dimensional error that cancels at mu0 = 1 is precisely the failure
        #  mode this class exists to be able to detect.
        self.mu0 = float(mu0)
        self.a, self.b = float(a), float(b)

    # -- the field (Taylor-Green; divergence-free by construction) -----------

    def velocity(self, x, y):
        k = self.k
        return np.sin(k * x) * np.cos(k * y), -np.cos(k * x) * np.sin(k * y)

    def pressure(self, x, y):
        k = self.k
        return np.cos(k * x) * np.cos(k * y)

    def velocity_grad(self, x, y):
        k = self.k
        s, c = np.sin, np.cos
        return (k * c(k * x) * c(k * y), -k * s(k * x) * s(k * y),
                k * s(k * x) * s(k * y), -k * c(k * x) * c(k * y))

    def velocity_laplacian(self, x, y):
        k = self.k
        u, v = self.velocity(x, y)
        return -2.0 * k * k * u, -2.0 * k * k * v

    def pressure_grad(self, x, y):
        k = self.k
        s, c = np.sin, np.cos
        return (-k * s(k * x) * c(k * y), -k * c(k * x) * s(k * y))

    # -- the viscosity and its gradient -------------------------------------

    def viscosity(self, x, y):
        """mu(x, y) = mu0 (1 + a exp(b y)).  Strictly positive everywhere."""
        return self.mu0 * (1.0 + self.a * np.exp(self.b * y))

    def viscosity_grad(self, x, y):
        """(dmu/dx, dmu/dy).  Only y varies, which is the boundary-layer case."""
        return (np.zeros_like(np.asarray(x, dtype=float)),
                self.mu0 * self.a * self.b * np.exp(self.b * y))

    def viscosity_gp(self, maps, purpose="full"):
        """mu at every quadrature point, (Ne, ngp), for the assembler.

        Evaluated AT the quadrature point rather than interpolated from nodal
        values, so the coefficient carries no discretisation error of its own and
        the measured order is a property of the operator alone.
        """
        pts, wts, N, dN = maps.basis(maps.vel_etype, purpose)
        xy = maps.mesh.element_coords()
        return self.viscosity(xy[:, :, 0] @ N.T, xy[:, :, 1] @ N.T)

    # -- the two source terms -----------------------------------------------

    def source(self, mu=None, rho=1.0, include_convection=True,
               stress_div=True):
        """f(x, y) making this field exact for the chosen viscous operator.

        ``mu`` is accepted and IGNORED, for signature compatibility with the
        constant-viscosity cases -- the viscosity of this solution is its own
        ``viscosity`` method and cannot be overridden without making the source
        inconsistent.  Passing one is a silent error otherwise.

        ``stress_div`` selects which operator the source is built for; see the
        class docstring for both expressions.
        """
        def f(x, y):
            u, v = self.velocity(x, y)
            dudx, dudy, dvdx, dvdy = self.velocity_grad(x, y)
            lapu, lapv = self.velocity_laplacian(x, y)
            dpdx, dpdy = self.pressure_grad(x, y)
            m = self.viscosity(x, y)
            dmdx, dmdy = self.viscosity_grad(x, y)

            if stress_div:
                visc_x = m * lapu + 2.0 * dmdx * dudx + dmdy * (dudy + dvdx)
                visc_y = m * lapv + dmdx * (dudy + dvdx) + 2.0 * dmdy * dvdy
            else:
                visc_x = m * lapu + dmdx * dudx + dmdy * dudy
                visc_y = m * lapv + dmdx * dvdx + dmdy * dvdy

            fx = dpdx - visc_x
            fy = dpdy - visc_y
            if include_convection:
                fx = fx + rho * (u * dudx + v * dudy)
                fy = fy + rho * (u * dvdx + v * dvdy)
            return fx, fy
        return f


# =============================================================================
#  SECTION 2 -- THE CONVERGENCE STUDIES
# =============================================================================

def run_variable_viscosity_mms(element="P2", mesh_type=MeshType.STRUCTURED_TRI,
                               stress_div=True, mismatch=False,
                               h_list=(0.20, 0.10, 0.05), a=60.0, b=1.0,
                               verbose=True):
    """Convergence study with a spatially varying viscosity.

    Two modes, and the distinction is the entire value of this routine:

    ``mismatch=False`` -- the source is built for the SAME operator that is
        assembled.  Both forms are then consistent discretisations of their own
        equation and BOTH must converge at full order.  This verifies that
        ``stress_divergence_matrix`` is correctly assembled with a variable
        coefficient, which no constant-mu study can do.

    ``mismatch=True`` -- the source is built for the PHYSICAL momentum equation
        (stress-divergence) and both operators are asked to solve it.  The
        stress-divergence operator must converge; the Laplacian one must STALL,
        because it is consistently discretising a different equation.  Error
        growing or flattening under refinement is the signature of an
        inconsistent operator, established twice already on the FVM side.

    Runs in the Stokes limit (no convection) so an order loss cannot be
    attributed to a nonlinear iteration.  MIXED formulation with a genuine
    pressure space, because the penalty formulation would add its own locking
    behaviour to the measurement.

    Returns the study dict plus ``rel_change``, the ratio of the finest error to
    the coarsest -- the number that distinguishes convergence from a stall.
    """
    from scipy.sparse.linalg import spsolve

    sol = VariableViscosityMMS(a=a, b=b)
    #  In mismatch mode the source is ALWAYS the physical one, whatever operator
    #  is being assembled.  That asymmetry is deliberate and is the test.
    f_src = sol.source(include_convection=False,
                       stress_div=True if mismatch else stress_div)

    v_order = el.ELEMENTS[element].order
    expect_l2, expect_h1 = v_order + 1, v_order
    mu_lo = float(sol.viscosity(np.array([0.0]), np.array([0.0]))[0])
    mu_hi = float(sol.viscosity(np.array([0.0]), np.array([1.0]))[0])

    if verbose:
        print("=" * 78)
        print("  MMS CONVERGENCE STUDY -- VARIABLE VISCOSITY")
        print("=" * 78)
        print(f"  mu(y) = 1 + {a:g} exp({b:g} y),  range "
              f"{mu_lo:.1f} to {mu_hi:.1f}  (factor {mu_hi / mu_lo:.2f})")
        print(f"  element = {element}, mesh = {mesh_type.value}, Stokes limit")
        print(f"  operator assembled: "
              f"{'stress-divergence' if stress_div else 'Laplacian'}")
        print(f"  source built for  : "
              f"{'stress-divergence (PHYSICAL)' if mismatch else 'the same operator'}")
        if mismatch and not stress_div:
            print("  EXPECTED: order LOSS -- this pairing solves a different "
                  "equation")
        print("-" * 78)
        print(f"  {'h':>8} | {'DOF':>8} | {'L2 error':>12} | {'rate':>6} | "
              f"{'H1 error':>12} | {'rate':>6}")
        print("  " + "-" * 64)

    rows = []
    for h in h_list:
        m = meshmod.generate(Geometry.UNIT_SQUARE, mesh_type, element,
                             h_target=h, grade=False)
        p_el = el.ELEMENTS["P1" if m.etype.cell_shape == "tri" else "Q1"]
        maps = asm.AssemblyMaps(m, pressure_element=p_el)

        #  Quadrature-point viscosity, so the coefficient carries no error of
        #  its own and the measured order belongs to the operator.
        mu_gp = sol.viscosity_gp(maps, "full")
        A, F = asm.assemble_stokes(m, maps, mu_gp, Formulation.MIXED,
                                   rho=1.0, body_force=f_src,
                                   stress_div=stress_div)
        bc = asm.velocity_bcs(m, maps, u_exact=sol.velocity)
        bc = asm.pin_pressure(maps, bc, node=0,
                              value=float(sol.pressure(
                                  np.array([m.coords[0, 0]]),
                                  np.array([m.coords[0, 1]]))[0]))
        Abc, Fbc = bc.apply(A, F)
        u_h = spsolve(Abc.tocsc(), Fbc)[:maps.n_vel_dofs]

        e_l2, ref = l2_error(m, maps, u_h, sol.velocity)
        e_h1 = h1_seminorm_error(m, maps, u_h, sol.velocity_grad)
        rows.append(dict(h=h, dofs=maps.n_dofs, l2=e_l2, h1=e_h1, ref=ref))

        if verbose:
            r_l2 = r_h1 = ""
            if len(rows) > 1:
                pr = rows[-2]
                ratio = np.log(pr["h"] / h)
                r_l2 = f"{np.log(pr['l2'] / e_l2) / ratio:6.2f}"
                r_h1 = f"{np.log(pr['h1'] / e_h1) / ratio:6.2f}"
            print(f"  {h:>8.4f} | {maps.n_dofs:>8d} | {e_l2:>12.5e} | "
                  f"{r_l2:>6} | {e_h1:>12.5e} | {r_h1:>6}")

    p_l2 = observed_order([r["h"] for r in rows], [r["l2"] for r in rows])
    p_h1 = observed_order([r["h"] for r in rows], [r["h1"] for r in rows])
    rel_change = rows[-1]["l2"] / max(rows[0]["l2"], 1e-300)

    tol = 0.25
    ok_l2 = abs(p_l2 - expect_l2) < tol
    ok_h1 = abs(p_h1 - expect_h1) < tol

    if verbose:
        print("-" * 78)
        print(f"  observed L2 order = {p_l2:.3f}  (expected {expect_l2})"
              f"   [{'OK' if ok_l2 else 'FAIL'}]")
        print(f"  observed H1 order = {p_h1:.3f}  (expected {expect_h1})"
              f"   [{'OK' if ok_h1 else 'FAIL'}]")
        print(f"  L2 error finest/coarsest = {rel_change:.4f}")
        print("=" * 78)

    return dict(rows=rows, p_l2=p_l2, p_h1=p_h1, rel_change=rel_change,
                expected_l2=expect_l2, expected_h1=expect_h1,
                stress_div=stress_div, mismatch=mismatch,
                ok=bool(ok_l2 and ok_h1))


# =============================================================================
#  SECTION 3 -- THE NATURAL BOUNDARY CONDITION EACH OPERATOR IMPLIES
# =============================================================================
#  The two operators differ in the VOLUME term only when mu varies -- that is
#  Section 2.  They ALSO differ in the boundary term that integration by parts
#  leaves behind, and that difference is there even for CONSTANT mu.  On a
#  traction-free face with normal n the weak form imposes:
#
#      Laplacian          mu dn(u_i) = 0            for each component i
#      stress-divergence  mu (dn(u_i) + di(u_n)) = 0     the true traction
#
#  For a plane channel with free x-ends, n = (+/-1, 0), and the y-component reads
#
#      Laplacian          mu dv/dx = 0                    TRUE for this flow
#      stress-divergence  mu (dv/dx + du/dy) = mu du/dy    FALSE -- that is the
#                                                          wall shear, the
#                                                          largest term present
#
#  So the physically correct operator, on this domain, imposes zero shear at the
#  ends.  That is a defect of the CONFIGURATION and not of the operator: a
#  fully-developed channel is streamwise-PERIODIC and has no traction-free end at
#  all.  The verification below is what makes that concrete, and it is the
#  argument for periodic boundary conditions.
# -----------------------------------------------------------------------------

def verify_natural_bc(h_list=(0.10, 0.05, 0.025), mu=1.0, fx=1.0, verbose=True):
    """The traction-free end condition, on a case with an EXACT answer.

    CONSTANT viscosity, so the volume operators are identical and the ONLY thing
    that can differ is the boundary term.  Body-force-driven plane channel with
    traction-free x-ends; the exact solution is the parabola

        u(y) = (fx / 2mu) y (H - y),      v = 0.

    Two halves, and the second is what makes the first a mechanism rather than a
    correlation:

      1. traction-free ends -- the Laplacian form must recover the parabola to
         round-off, and the stress-divergence form must NOT, with its error
         concentrated at the end columns and not falling under refinement;
      2. the exact profile PRESCRIBED on the ends -- with the free boundary
         removed, both operators must recover the parabola to round-off.

    The second half removes the suspected cause and changes nothing else, which
    is the only way to tell "the natural BC is responsible" from "stress-div is
    somehow worse here".

    MEASURED (P2, structured tri):

        h       Laplacian    stress-div (max)   stress-div (mid-column)
        0.100   4.05e-14     6.51e-02           2.33e-02
        0.050   1.12e-13     6.37e-02           2.49e-02
        0.025   5.08e-13     5.84e-02           2.56e-02

    and with the ends prescribed, stress-div falls to 6.8e-14 / 5.7e-13.

    An earlier attempt measured this on a FROZEN eddy-viscosity channel instead.
    That harness was unsound -- mu_t frozen from the analytic profile is not the
    equilibrium eddy viscosity of the discrete solution, so tau_w = 1 was never
    the right expectation, and one configuration produced an exactly singular
    matrix.  Removing the closure entirely is what made the test readable.
    """
    from ..fem import solver as slv

    def solve(h, stress_div, prescribe_ends):
        mesh = meshmod.generate(Geometry.PLANE_CHANNEL, MeshType.STRUCTURED_TRI,
                                "P2", h_target=h, grade=False)
        maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
        x, y = mesh.coords[:, 0], mesh.coords[:, 1]
        H = y.max() - y.min()
        exact = (fx / (2.0 * mu)) * (y - y.min()) * (H - (y - y.min()))

        sel = mesh.sets["wall_top"] | mesh.sets["wall_bottom"]
        if prescribe_ends:
            sel = sel | (np.abs(x - x.min()) < 1e-9) | (np.abs(x - x.max()) < 1e-9)
        nodes = np.where(sel)[0]
        dofs = np.concatenate([2 * nodes, 2 * nodes + 1])
        #  u from the exact profile (zero on the walls anyway), v = 0 throughout.
        vals = np.concatenate([exact[nodes] if prescribe_ends
                               else np.zeros(nodes.size),
                               np.zeros(nodes.size)])
        order = np.argsort(dofs)
        bc = asm.DirichletBC(dofs[order], vals[order], maps.n_dofs)

        u, hist = slv.picard_solve(
            mesh, maps, mu, Formulation.MIXED, bc, rho=1.0,
            body_force=(fx, 0.0), max_iter=200, tol_increment=1e-11,
            tol_residual=1e-9, tau_scale=0.0, stress_div=stress_div,
            verbose=False)
        uu = u[0:2 * mesh.n_nodes:2]
        err = np.abs(uu - exact) / max(float(np.abs(exact).max()), 1e-30)
        xs = np.unique(x)
        mid = np.abs(x - xs[len(xs) // 2]) < 1e-9
        return (float(err.max()), float(err[mid].max()),
                float(hist["residual"][-1]))

    if verbose:
        print("  TRACTION-FREE x-ends, constant mu, exact parabola:")
        print(f"    {'h':>7} {'Laplacian':>12} {'stress-div':>12} "
              f"{'sd mid-col':>12}")

    lap, sd, sd_mid = [], [], []
    for h in h_list:
        el_max, _, _ = solve(h, False, False)
        sd_max, sd_m, _ = solve(h, True, False)
        lap.append(el_max)
        sd.append(sd_max)
        sd_mid.append(sd_m)
        if verbose:
            print(f"    {h:>7.3f} {el_max:>12.3e} {sd_max:>12.3e} "
                  f"{sd_m:>12.3e}")

    #  The Laplacian form must be EXACT here: the parabola is in the P2 space and
    #  its natural condition is satisfied by the exact solution, so the bar is
    #  round-off scaled by the problem size, not a tolerance.
    lap_exact = max(lap) < 1e-10
    #  The stress-divergence error must NOT converge -- it is a boundary-condition
    #  mismatch, not a discretisation error.  Asserted as "does not halve across
    #  the whole refinement", which the measured 6.5e-2 -> 5.8e-2 satisfies by a
    #  wide margin.
    sd_stalls = sd[-1] / max(sd[0], 1e-30) > 0.5 and min(sd) > 1e-3
    #  And it must be worst at the ends, which is what identifies the boundary as
    #  the source rather than the interior.
    sd_at_ends = sd[-1] > 1.5 * sd_mid[-1]

    if verbose:
        print(f"    Laplacian exact (< 1e-10)            "
              f"[{'OK' if lap_exact else 'FAIL'}]")
        print(f"    stress-div does NOT converge         "
              f"[{'OK' if sd_stalls else 'FAIL'}]  "
              f"finest/coarsest {sd[-1] / max(sd[0], 1e-30):.3f}")
        print(f"    stress-div error worst AT the ends   "
              f"[{'OK' if sd_at_ends else 'FAIL'}]  "
              f"end/mid {sd[-1] / max(sd_mid[-1], 1e-30):.2f}x")
        print("  ENDS PRESCRIBED -- the free boundary removed:")

    both_exact = True
    for h in h_list[:2]:
        e_lap, _, _ = solve(h, False, True)
        e_sd, _, _ = solve(h, True, True)
        good = e_lap < 1e-10 and e_sd < 1e-10
        both_exact &= good
        if verbose:
            print(f"    {h:>7.3f} Laplacian {e_lap:.3e}   stress-div "
                  f"{e_sd:.3e}   [{'OK' if good else 'FAIL'}]")

    if verbose:
        print(f"    -> removing the free boundary removes the ENTIRE")
        print(f"       discrepancy, so the natural boundary condition is the")
        print(f"       mechanism. A fully-developed channel is streamwise-")
        print(f"       PERIODIC and should not have a traction-free end at all.")

    return bool(lap_exact and sd_stalls and sd_at_ends and both_exact)


# =============================================================================
#  SECTION 4 -- PERIODIC BOUNDARY CONDITIONS, THE CURE
# =============================================================================

def verify_periodic_poiseuille(h_list=(0.20, 0.10, 0.05), mu=1.0, fx=1.0,
                               verbose=True):
    """Periodic Poiseuille: the exact solution, and the repair of Section 3.

    Same case as ``verify_natural_bc`` -- constant viscosity, body-force-driven
    plane channel, exact parabola u = fx/(2mu) y (H-y) -- but with the x-ends
    IDENTIFIED rather than left traction-free.  Three things are asserted:

      1. Both viscous operators now recover the parabola to round-off.  The
         stress-divergence form went from 5.7e-2 (not converging) to 2.8e-14,
         and that is the point: the defect was the invented boundary, not the
         operator.
      2. v is zero to round-off.  A periodic constraint that paired mismatched
         nodes would drive a spurious cross-flow, and v has no other reason to be
         non-zero here, so it is the sharper of the two velocity checks -- the
         traction-free stress-div case shows 1.8e-1 in v against 6.5e-2 in u.
      3. The periodicity error max|u_slave - u_master| is EXACTLY zero.  This is
         true by construction after ``prolong`` (both entries read the same
         reduced column), which is precisely why it is worth asserting: a
         non-zero value means the solution did not come through the constraint,
         and that is a silent way to run a non-periodic case believing otherwise.

    THE PRESSURE MUST BE PINNED HERE, and it is worth saying why rather than
    leaving it as an incantation.  Periodicity removes the outflow, so nothing
    sets the pressure level and the system acquires the same hydrostatic null
    space as an enclosed cavity.  The driving is the body force, not a pressure
    drop, so the pressure itself is genuinely periodic and the constraint may
    identify it directly.  A case driven by a mean pressure GRADIENT would need
    the constraint to carry a jump, which ``periodic_pairs_x`` does not do and
    says so.

    Exactness rather than an order is the right bar: the parabola lies in the P2
    space, so a correct discretisation reproduces it with no discretisation error
    at all.  A convergence rate here would be measuring round-off.
    """
    from ..fem import solver as slv
    from scipy.sparse.linalg import spsolve

    def solve(h, stress_div, periodic):
        mesh = meshmod.generate(Geometry.PLANE_CHANNEL, MeshType.STRUCTURED_TRI,
                                "P2", h_target=h, grade=False)
        maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
        y = mesh.coords[:, 1]
        H = y.max() - y.min()
        exact = (fx / (2.0 * mu)) * (y - y.min()) * (H - (y - y.min()))

        wall = np.where(mesh.sets["wall_top"] | mesh.sets["wall_bottom"])[0]
        dofs = np.concatenate([2 * wall, 2 * wall + 1])
        bc = asm.DirichletBC(dofs, np.zeros(dofs.size), maps.n_dofs)
        if periodic:
            bc = asm.pin_pressure(maps, bc, node=0, value=0.0)

        A, F = asm.assemble_stokes(mesh, maps, mu, Formulation.MIXED, rho=1.0,
                                   body_force=(fx, 0.0), stress_div=stress_div)
        Abc, Fbc = bc.apply(A, F)

        perr, npair, ndrop = 0.0, 0, 0
        if periodic:
            pc = asm.periodic_pairs_x(mesh, maps, bc=bc)
            Ar, br = pc.apply(Abc, Fbc)
            u = pc.prolong(spsolve(Ar.tocsc(), br))
            perr, npair, ndrop = pc.periodicity_error(u), len(pc), pc.n_dropped
        else:
            u = spsolve(Abc.tocsc(), Fbc)

        scale = max(float(np.abs(exact).max()), 1e-30)
        uu = u[0:2 * mesh.n_nodes:2]
        vv = u[1:2 * mesh.n_nodes:2]
        return dict(eu=float(np.abs(uu - exact).max() / scale),
                    ev=float(np.abs(vv).max() / scale),
                    perr=float(perr), npair=npair, ndrop=ndrop)

    if verbose:
        print("  PERIODIC x-ends, constant mu, exact parabola:")
        print(f"    {'h':>7} {'operator':<11} {'u err':>11} {'|v|':>11} "
              f"{'periodicity':>12}  pairs")

    ok = True
    for h in h_list:
        for sdiv in (False, True):
            r = solve(h, sdiv, True)
            #  Exactness, not a tolerance: the parabola is IN the P2 space.  The
            #  bar is scaled to leave room for the direct solve's conditioning at
            #  the finest level (measured 4.4e-13) without admitting a real error.
            good = r["eu"] < 1e-10 and r["ev"] < 1e-10 and r["perr"] == 0.0
            ok &= good
            if verbose:
                print(f"    {h:>7.3f} {'stress-div' if sdiv else 'Laplacian':<11} "
                      f"{r['eu']:>11.3e} {r['ev']:>11.3e} {r['perr']:>12.1e}  "
                      f"{r['npair']:3d} ({r['ndrop']} dropped)"
                      f"   [{'OK' if good else 'FAIL'}]")

    #  ---- the comparison that makes it a repair rather than a coincidence ----
    #  Same mesh, same operator, ONLY the end treatment changed.
    free = solve(h_list[1], True, False)
    per = solve(h_list[1], True, True)
    repaired = free["eu"] > 1e-3 and per["eu"] < 1e-10
    ok &= repaired
    if verbose:
        print(f"    stress-divergence at h = {h_list[1]:g}, end treatment alone:")
        print(f"      traction-free  u {free['eu']:.3e}  v {free['ev']:.3e}")
        print(f"      periodic       u {per['eu']:.3e}  v {per['ev']:.3e}")
        print(f"      -> the invented boundary was the entire defect"
              f"   [{'OK' if repaired else 'FAIL'}]")

    #  ---- the constraint machinery itself -----------------------------------
    ok &= _verify_constraint_algebra(verbose=verbose)
    ok &= _verify_reduced_residual(verbose=verbose)
    return bool(ok)


def _verify_reduced_residual(mu=1.0, fx=1.0, h=0.10, verbose=True):
    """The residual MUST be measured on the reduced system, and by how much.

    At a slave dof the individual residual does not vanish -- only the SUM of the
    slave row and its master row does, because that sum is the row the reduced
    system solved.  So a periodic solve whose convergence test used the unreduced
    residual would sit at a permanent floor and never converge, which presents as
    a stalled iteration rather than as a bug.

    This runs ``picard_solve`` to convergence on the periodic channel and then
    evaluates the residual BOTH ways at the same converged solution.  MEASURED:

        reduced    (T^T r)   8.9e-14
        unreduced  (r)       8.2e-01        a factor of 9.3e12

    The unreduced value is O(1) at the exact solution.  That is what makes this
    worth a gate rather than a comment: the failure would not be a slightly
    pessimistic residual, it would be a solve that can never terminate.

    Also asserts that ``picard_solve`` itself reaches the exact parabola through
    the constraint -- the checks above bypass it with a direct Stokes solve, so
    without this the nonlinear driver's periodic path would be ungated.
    """
    from ..fem import solver as slv

    mesh = meshmod.generate(Geometry.PLANE_CHANNEL, MeshType.STRUCTURED_TRI,
                            "P2", h_target=h, grade=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
    y = mesh.coords[:, 1]
    H = y.max() - y.min()
    exact = (fx / (2.0 * mu)) * (y - y.min()) * (H - (y - y.min()))

    wall = np.where(mesh.sets["wall_top"] | mesh.sets["wall_bottom"])[0]
    dofs = np.concatenate([2 * wall, 2 * wall + 1])
    bc = asm.pin_pressure(maps, asm.DirichletBC(dofs, np.zeros(dofs.size),
                                                maps.n_dofs))
    pc = asm.periodic_pairs_x(mesh, maps, bc=bc)

    u, hist = slv.picard_solve(
        mesh, maps, mu, Formulation.MIXED, bc, rho=1.0, body_force=(fx, 0.0),
        max_iter=60, tol_increment=1e-11, tol_residual=1e-9, tau_scale=0.0,
        stress_div=True, periodic=pc, verbose=False)

    kw = dict(rho=1.0, body_force=(fx, 0.0), bc=bc, tau_scale=0.0,
              stress_div=True)
    r_red = slv.steady_residual(mesh, maps, u, mu, Formulation.MIXED,
                                periodic=pc, **kw)
    r_full = slv.steady_residual(mesh, maps, u, mu, Formulation.MIXED,
                                 periodic=None, **kw)

    uu = u[0:2 * mesh.n_nodes:2]
    eu = float(np.abs(uu - exact).max() / max(float(np.abs(exact).max()), 1e-30))

    solved = bool(hist["converged"]) and eu < 1e-10
    #  The gap must be enormous, not merely present: a small gap would mean the
    #  slave rows happened to be nearly balanced on this mesh and the check would
    #  not generalise.  Measured 9.3e12; the bar is 1e6.
    gap_real = r_full / max(r_red, 1e-300) > 1e6 and r_full > 1e-3

    if verbose:
        print("  the residual must be reduced too:")
        print(f"    picard_solve through the constraint: converged="
              f"{hist['converged']!s:5s} its={hist['iterations']:2d}  "
              f"u err {eu:.3e}   [{'OK' if solved else 'FAIL'}]")
        print(f"    reduced   residual T^T r : {r_red:.3e}")
        print(f"    unreduced residual r     : {r_full:.3e}   "
              f"({r_full / max(r_red, 1e-300):.1e}x larger)")
        print(f"    -> O(1) at the EXACT solution, so a convergence test on the")
        print(f"       unreduced residual could never terminate"
              f"   [{'OK' if gap_real else 'FAIL'}]")

    return bool(solved and gap_real)


def _verify_constraint_algebra(verbose=True):
    """The identification is the right ALGEBRA, and refuses malformed input.

    Separate from the physics check because a wrong answer and a wrong
    construction want different evidence.  Five checks:

      1. T^T K T equals summing each slave row into its master row and each slave
         column into its master column.  That accumulation IS what periodicity
         means for a finite element assembly -- the two half-supports of a
         periodic basis function are added -- so this is an exactness check
         against the definition, not against a reference implementation.
      2. Every row of T carries exactly one 1, i.e. T is a genuine prolongation.
      3. Chains resolve: with 30 -> 20 and 20 -> 10, dof 30 must end up mastered
         to 10.  Without forwarding, T would not be a projection and the
         elimination would leave a residual coupling.  Corner nodes on a doubly
         periodic domain make this real rather than hypothetical.
      4. Four malformed identifications are REFUSED: mismatched lengths, a dof
         mastered to itself, one slave with two masters, and a two-cycle.
      5. A Dirichlet-constrained slave is dropped and COUNTED.  The channel has
         exactly four such nodes -- the corners, on a wall and a periodic face at
         once -- and a run where every pair was silently dropped would look like
         a successful periodic solve.
    """
    import scipy.sparse as sp

    mesh = meshmod.generate(Geometry.PLANE_CHANNEL, MeshType.STRUCTURED_TRI,
                            "P2", h_target=0.2, grade=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
    pc = asm.periodic_pairs_x(mesh, maps)

    if verbose:
        print("  the constraint algebra:")

    #  ---- 1 + 2: T^T K T against explicit accumulation --------------------
    rng = np.random.default_rng(0)
    n = pc.n_dofs
    K = sp.random(n, n, density=0.01, random_state=1, format="lil")
    K.setdiag(np.arange(1, n + 1))
    K = sp.csr_matrix(K)
    b = rng.standard_normal(n)
    Kr, br = pc.apply(K, b)

    Kd, bd = K.toarray(), b.copy()
    for s, m in zip(pc.slave, pc.master):
        Kd[m, :] += Kd[s, :]
        Kd[s, :] = 0.0
        bd[m] += bd[s]
        bd[s] = 0.0
    for s, m in zip(pc.slave, pc.master):
        Kd[:, m] += Kd[:, s]
        Kd[:, s] = 0.0
    eK = float(np.abs(Kr.toarray() - Kd[np.ix_(pc.kept, pc.kept)]).max())
    eb = float(np.abs(br - bd[pc.kept]).max())
    rows_ok = bool(np.all(np.asarray(pc.T.sum(axis=1)).ravel() == 1.0))
    alg_ok = eK == 0.0 and eb == 0.0 and rows_ok
    if verbose:
        print(f"    T^T K T vs explicit row/col accumulation : {eK:.1e}")
        print(f"    T^T b   vs explicit                      : {eb:.1e}")
        print(f"    every row of T carries exactly one 1     : "
              f"{'yes' if rows_ok else 'NO'}   [{'OK' if alg_ok else 'FAIL'}]")

    #  ---- 3: chain resolution --------------------------------------------
    chained = asm.PeriodicConstraint([10, 20], [20, 30], maps.n_dofs)
    resolved = dict(zip(chained.slave.tolist(), chained.master.tolist()))
    chain_ok = resolved.get(30) == 10 and resolved.get(20) == 10
    if verbose:
        print(f"    chain 30->20->10 forwards to 10          : {resolved}"
              f"   [{'OK' if chain_ok else 'FAIL'}]")

    #  ---- 4: refusals ----------------------------------------------------
    def refused(fn):
        try:
            fn()
            return False
        except ValueError:
            return True

    checks = {
        "mismatched master/slave lengths":
            lambda: asm.PeriodicConstraint([1, 2], [3], maps.n_dofs),
        "a dof mastered to itself":
            lambda: asm.PeriodicConstraint([5], [5], maps.n_dofs),
        "one slave with two masters":
            lambda: asm.PeriodicConstraint([1, 2], [7, 7], maps.n_dofs),
        "a two-cycle (a->b, b->a)":
            lambda: asm.PeriodicConstraint([1, 2], [2, 1], maps.n_dofs),
    }
    n_ref = sum(refused(f) for f in checks.values())
    ref_ok = n_ref == len(checks)
    if verbose:
        for label, fn in checks.items():
            print(f"    refuses {label:<33}: "
                  f"{'yes' if refused(fn) else 'NO'}")

    #  ---- 5: Dirichlet slaves dropped and counted ------------------------
    wall = np.where(mesh.sets["wall_top"] | mesh.sets["wall_bottom"])[0]
    dofs = np.concatenate([2 * wall, 2 * wall + 1])
    bc = asm.DirichletBC(dofs, np.zeros(dofs.size), maps.n_dofs)
    pcb = asm.periodic_pairs_x(mesh, maps, bc=bc)
    #  The four corner velocity dofs: two nodes (top-right, bottom-right) x two
    #  components.  Counted, not asserted as "some".
    drop_ok = pcb.n_dropped == 4 and not bc.mask[pcb.slave].any()
    if verbose:
        print(f"    Dirichlet slaves dropped                 : "
              f"{pcb.n_dropped} (expected 4: 2 corner nodes x 2 components), "
              f"none still slaved   [{'OK' if drop_ok else 'FAIL'}]")

    return bool(alg_ok and chain_ok and ref_ok and drop_ok)


# =============================================================================
#  SECTION 5 -- THE GATE
# =============================================================================

def _self_test(verbose=True):
    """Both operators at full order with their own source; the mismatch stalls.

    Three checks on the volume operator, and the asymmetry is deliberate: two
    assert convergence and the third asserts a FAILURE to converge.  A suite that
    only ever asserts success cannot distinguish "both operators are correct" from
    "the test cannot tell them apart", and every constant-viscosity study in
    ``mms.py`` genuinely cannot tell them apart.

    Then the boundary term, which differs even for constant mu, and which is why
    the correct volume operator makes the traction-free channel WORSE rather than
    better.
    """
    if verbose:
        print("=" * 78)
        print("  VISCOUS OPERATOR VERIFICATION -- VARIABLE VISCOSITY")
        print("=" * 78)
        print("  Analytic derivatives vs finite differences:")

    ok = verify_derivatives(VariableViscosityMMS(), verbose=verbose)

    for sdiv in (True, False):
        if verbose:
            print()
        ok &= run_variable_viscosity_mms(element="P2", stress_div=sdiv,
                                        mismatch=False, verbose=verbose)["ok"]

    if verbose:
        print()
    rm = run_variable_viscosity_mms(element="P2", stress_div=False,
                                    mismatch=True, verbose=verbose)

    #  ASSERTED AS A STALL, NOT AS AN ORDER.  Fitting a rate to a
    #  non-convergent sequence is meaningless, so the error RATIO is the honest
    #  metric and the order is only reported.  Measured -0.04 and 1.056; the bar
    #  is "does not even halve under a 4x refinement", which is far looser than
    #  the measurement and does not encode the particular value of a
    #  meaningless rate.
    stalled = rm["rel_change"] > 0.5 and rm["p_l2"] < 1.0
    ok &= stalled
    if verbose:
        print("-" * 78)
        print(f"  MISMATCH: the Laplacian form against the PHYSICAL source")
        print(f"    L2 order {rm['p_l2']:+.3f}, finest/coarsest error "
              f"{rm['rel_change']:.4f} across a 4x refinement")
        print(f"    stress-divergence on the SAME source: order 3.04")
        print(f"    -> the Laplacian form is a consistent discretisation of a")
        print(f"       DIFFERENT equation, so the turbulent momentum path must")
        print(f"       set stress_div=True.   [{'OK' if stalled else 'FAIL'}]")
        print("-" * 78)
        print("  THE BOUNDARY TERM, which differs even for CONSTANT mu:")

    ok &= verify_natural_bc(verbose=verbose)

    if verbose:
        print("-" * 78)
        print("  PERIODIC BOUNDARY CONDITIONS, which remove the invented")
        print("  boundary the previous check measured the cost of:")

    ok &= verify_periodic_poiseuille(verbose=verbose)

    if verbose:
        print("=" * 78)
    return bool(ok)


if __name__ == "__main__":
    import sys
    ok = _self_test()
    print(f"  >>> VISCOUS OPERATOR {'VERIFIED' if ok else 'FAILED'} <<<")
    sys.exit(0 if ok else 1)
