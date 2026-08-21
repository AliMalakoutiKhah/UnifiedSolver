# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.verification.mms -- METHOD OF MANUFACTURED SOLUTIONS
================================================================================

THE PROBLEM MMS SOLVES
----------------------
Verification asks whether the equations are solved CORRECTLY -- a mathematical
question, answered against a known solution.  The difficulty is that closed-form
solutions to the Navier-Stokes equations barely exist: plane Poiseuille, Couette,
a handful of Stokes flows.  None of them exercise a curved boundary, an
unstructured mesh, a turbulence model, or a coupled scalar field.  So the
configurations most in need of verification are exactly the ones with no exact
answer to check against.

The Method of Manufactured Solutions inverts the problem.  Instead of solving a
PDE and hunting for its solution, CHOOSE the solution first and derive the
forcing that makes it true:

    1.  Pick a smooth field  u*, p*  -- it need not be physically realistic,
        only smooth and non-trivial.
    2.  Substitute it into the governing equations.  It will not satisfy them;
        what is left over is a residual  f = L(u*, p*).
    3.  Solve the SAME equations with  f  added as a source term, and with
        boundary data taken from  u*.
    4.  The exact solution of that modified problem is, by construction,  u*.
    5.  Measure  ||u_h - u*||  on a sequence of refined meshes.  The rate at
        which it falls is the OBSERVED ORDER OF ACCURACY.

The observed order is the real output.  A code with a subtly wrong element
matrix still converges -- just at the wrong rate, or to the wrong answer.
Comparing the observed order against the theoretical one is the sharpest
automated check a finite element code can have.  [Roache02] [Salari00]

WHAT MMS DOES AND DOES NOT VERIFY
---------------------------------
It verifies the DISCRETISATION: assembly, quadrature, the isoparametric map,
boundary-condition imposition, the solver.  It does NOT verify the MODEL.  If
the manufactured solution is substituted into the wrong equations, MMS will
happily confirm that those wrong equations are being solved correctly.  Model
validity is a separate question, answered against experiment or a benchmark.

That distinction matters here specifically: passing MMS on the Navier-Stokes
equations says nothing about whether a turbulence closure is right.  Verifying a
turbulence model requires manufacturing its transported fields too, or a
physical test such as log-layer recovery.

DERIVATIVES WITHOUT A SYMBOLIC LIBRARY
--------------------------------------
Step 2 needs exact derivatives of the chosen solution.  SymPy is not among the
permitted dependencies, so each manufactured solution below carries its
derivatives ANALYTICALLY, written out by hand next to the field itself.  Two
consequences worth stating:

  * Hand-derived expressions can be mistyped, which would silently corrupt the
    source term and produce a wrong (usually first-order) observed rate.  So the
    module verifies every derivative against a high-order finite difference
    before it is used -- see ``verify_derivatives``.  A verification tool that is
    itself unverified is worth very little.
  * The trigonometric solutions are chosen so that every term of the equations
    is exercised: none of the convective, viscous or pressure terms drops out.

References
----------
[Roache02]      MMS methodology and the order-of-accuracy test
[Salari00]      practical MMS: choosing solutions that exercise every term
[Oberkampf10]   verification vs validation; solution verification
[Roache98]      Richardson extrapolation, grid-convergence index

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np

from ..fem import assembly as asm
from ..fem import elements as el
from ..fem import mesh as meshmod
from ..config import Formulation, Geometry, MeshType


# =============================================================================
#  SECTION 1 -- MANUFACTURED SOLUTIONS
# =============================================================================
#  Each class supplies the field, its analytic derivatives, and the source term
#  that makes it an exact solution of the target equations.
#
#  DESIGN REQUIREMENT: the velocity field must be DIVERGENCE-FREE.  Otherwise
#  the manufactured solution does not satisfy continuity, and the incompressible
#  solver -- which enforces continuity by construction -- cannot reproduce it no
#  matter how fine the mesh.  The convergence study would then measure the
#  solver's inability to represent a compressible field, not its accuracy.
#
#  The standard device is a STREAM FUNCTION: setting u = dpsi/dy, v = -dpsi/dx
#  makes div(u) = d2psi/dxdy - d2psi/dydx = 0 identically, for any smooth psi.
# -----------------------------------------------------------------------------

class TaylorGreenMMS:
    """Taylor-Green vortex, the standard MMS field for incompressible flow.

        u =  sin(pi x) cos(pi y)
        v = -cos(pi x) sin(pi y)
        p =  cos(pi x) cos(pi y)

    Divergence-free by construction: it derives from the stream function
    psi = -sin(pi x) sin(pi y) / pi.

    Every term of the momentum equation is non-zero for this field, which is the
    property that makes it a useful test -- a solution that annihilated the
    convective term would leave that term unverified.
    """

    name = "taylor_green"

    def __init__(self, k=np.pi):
        #  The wavenumber controls how many oscillations sit in the domain.  One
        #  full period across a unit square (k = pi) is well resolved by modest
        #  meshes while still being far from a polynomial the element space can
        #  represent exactly -- if the exact solution were IN the space, the
        #  error would be at round-off and the measured order meaningless.
        self.k = k

    # -- the field -----------------------------------------------------------

    def velocity(self, x, y):
        k = self.k
        return np.sin(k * x) * np.cos(k * y), -np.cos(k * x) * np.sin(k * y)

    def pressure(self, x, y):
        k = self.k
        return np.cos(k * x) * np.cos(k * y)

    # -- analytic derivatives (hand-derived; checked in verify_derivatives) ---

    def velocity_grad(self, x, y):
        """Return (du/dx, du/dy, dv/dx, dv/dy)."""
        k = self.k
        s, c = np.sin, np.cos
        dudx = k * c(k * x) * c(k * y)
        dudy = -k * s(k * x) * s(k * y)
        dvdx = k * s(k * x) * s(k * y)
        dvdy = -k * c(k * x) * c(k * y)
        return dudx, dudy, dvdx, dvdy

    def velocity_laplacian(self, x, y):
        """Return (lap u, lap v).

        For this field each component is an eigenfunction of the Laplacian with
        eigenvalue -2k^2, so lap(u) = -2k^2 u.  That identity is a useful check
        in itself and is exploited by the finite-difference verification.
        """
        k = self.k
        u, v = self.velocity(x, y)
        return -2.0 * k * k * u, -2.0 * k * k * v

    def pressure_grad(self, x, y):
        k = self.k
        s, c = np.sin, np.cos
        return (-k * s(k * x) * c(k * y), -k * c(k * x) * s(k * y))

    # -- the source term -----------------------------------------------------

    def source(self, mu, rho=1.0, include_convection=True):
        """Return f(x, y) making this field an exact solution.

        Substituting u*, p* into the steady momentum equation

            rho (u.grad)u = -grad p + mu lap(u) + f

        and solving for f gives

            f = rho (u.grad)u + grad p - mu lap(u).

        Continuity needs no source because the field is divergence-free by
        construction -- which is precisely why that property was required.
        """
        def f(x, y):
            u, v = self.velocity(x, y)
            dudx, dudy, dvdx, dvdy = self.velocity_grad(x, y)
            lapu, lapv = self.velocity_laplacian(x, y)
            dpdx, dpdy = self.pressure_grad(x, y)

            fx = dpdx - mu * lapu
            fy = dpdy - mu * lapv
            if include_convection:
                fx = fx + rho * (u * dudx + v * dudy)
                fy = fy + rho * (u * dvdx + v * dvdy)
            return fx, fy
        return f


class PolynomialMMS:
    """A low-degree polynomial manufactured solution.

        u =  x^2 (1-x)^2 (2y - 6y^2 + 4y^3)
        v = -y^2 (1-y)^2 (2x - 6x^2 + 4x^3)
        p =  x^2 - y^2

    Also divergence-free, from the stream function
    psi = x^2 (1-x)^2 y^2 (1-y)^2.

    WHY A SECOND SOLUTION.  A polynomial of degree higher than the element order
    is not representable exactly, so the convergence rate is still meaningful --
    but the field has no oscillation, so it stresses the scheme differently from
    the trigonometric one.  Agreement between the two is evidence that a measured
    rate reflects the DISCRETISATION rather than a peculiarity of one field.

    This solution also vanishes on the whole boundary of the unit square, so it
    tests a homogeneous-Dirichlet configuration -- a different code path from the
    inhomogeneous data of the Taylor-Green field.
    """

    name = "polynomial"

    def velocity(self, x, y):
        u = x ** 2 * (1 - x) ** 2 * (2 * y - 6 * y ** 2 + 4 * y ** 3)
        v = -(y ** 2 * (1 - y) ** 2 * (2 * x - 6 * x ** 2 + 4 * x ** 3))
        return u, v

    def pressure(self, x, y):
        return x ** 2 - y ** 2

    def velocity_grad(self, x, y):
        #  d/dx [x^2 (1-x)^2] = 2x(1-x)^2 - 2x^2(1-x) = 2x(1-x)(1-2x)
        gx = 2 * x * (1 - x) * (1 - 2 * x)
        gy = 2 * y * (1 - y) * (1 - 2 * y)
        hx = x ** 2 * (1 - x) ** 2
        hy = y ** 2 * (1 - y) ** 2
        qx = 2 * x - 6 * x ** 2 + 4 * x ** 3
        qy = 2 * y - 6 * y ** 2 + 4 * y ** 3
        dqx = 2 - 12 * x + 12 * x ** 2
        dqy = 2 - 12 * y + 12 * y ** 2

        dudx = gx * qy
        dudy = hx * dqy
        dvdx = -(hy * dqx)
        dvdy = -(gy * qx)
        return dudx, dudy, dvdx, dvdy

    def velocity_laplacian(self, x, y):
        hx = x ** 2 * (1 - x) ** 2
        hy = y ** 2 * (1 - y) ** 2
        qx = 2 * x - 6 * x ** 2 + 4 * x ** 3
        qy = 2 * y - 6 * y ** 2 + 4 * y ** 3
        #  d2/dx2 [x^2 (1-x)^2] = 12x^2 - 12x + 2
        d2hx = 12 * x ** 2 - 12 * x + 2
        d2hy = 12 * y ** 2 - 12 * y + 2
        #  d2/dy2 [2y - 6y^2 + 4y^3] = -12 + 24y
        d2qx = -12 + 24 * x
        d2qy = -12 + 24 * y

        lapu = d2hx * qy + hx * d2qy
        lapv = -(d2hy * qx + hy * d2qx)
        return lapu, lapv

    def pressure_grad(self, x, y):
        return 2 * x, -2 * y

    def source(self, mu, rho=1.0, include_convection=True):
        def f(x, y):
            u, v = self.velocity(x, y)
            dudx, dudy, dvdx, dvdy = self.velocity_grad(x, y)
            lapu, lapv = self.velocity_laplacian(x, y)
            dpdx, dpdy = self.pressure_grad(x, y)
            fx = dpdx - mu * lapu
            fy = dpdy - mu * lapv
            if include_convection:
                fx = fx + rho * (u * dudx + v * dudy)
                fy = fy + rho * (u * dvdx + v * dvdy)
            return fx, fy
        return f


MMS_SOLUTIONS = {
    "taylor_green": TaylorGreenMMS,
    "polynomial": PolynomialMMS,
}


# =============================================================================
#  SECTION 2 -- VERIFYING THE MANUFACTURED SOLUTION ITSELF
# =============================================================================
#  The derivatives above were derived by hand.  A single mistyped coefficient
#  would corrupt the source term, and the symptom -- a wrong convergence rate --
#  looks identical to a bug in the solver.  Debugging would then start in the
#  wrong place.
#
#  So the derivatives are checked against high-order central differences before
#  any convergence study runs.  A verification tool that is itself unverified
#  offers false assurance, which is worse than none.
# -----------------------------------------------------------------------------

def _central_diff(f, x, y, axis, h=1e-5, order=4):
    """Fourth-order central difference of a scalar function.

    The 4th-order stencil is used rather than the 2nd because the truncation
    error must sit well below the tolerance we intend to test at.  With
    h = 1e-5 the 4th-order error is O(h^4) = 1e-20, so round-off (O(eps/h) =
    1e-11) dominates -- which sets the tolerance below.
    """
    def shift(k):
        if axis == 0:
            return f(x + k * h, y)
        return f(x, y + k * h)

    if order == 2:
        return (shift(1) - shift(-1)) / (2 * h)
    return (-shift(2) + 8 * shift(1) - 8 * shift(-1) + shift(-2)) / (12 * h)


def verify_derivatives(sol, tol=1e-7, n=7, verbose=True):
    """Check every analytic derivative against a finite difference.

    Sampled on an interior grid, avoiding the boundary where a one-sided stencil
    would be needed.  The tolerance reflects finite-difference round-off, not the
    accuracy of the analytic expressions -- those are exact.
    """
    xs = np.linspace(0.15, 0.85, n)
    X, Y = np.meshgrid(xs, xs)
    X, Y = X.ravel(), Y.ravel()

    u_of = lambda a, b: sol.velocity(a, b)[0]
    v_of = lambda a, b: sol.velocity(a, b)[1]
    p_of = lambda a, b: sol.pressure(a, b)

    dudx, dudy, dvdx, dvdy = sol.velocity_grad(X, Y)
    lapu, lapv = sol.velocity_laplacian(X, Y)
    dpdx, dpdy = sol.pressure_grad(X, Y)

    checks = {
        "du/dx": (dudx, _central_diff(u_of, X, Y, 0)),
        "du/dy": (dudy, _central_diff(u_of, X, Y, 1)),
        "dv/dx": (dvdx, _central_diff(v_of, X, Y, 0)),
        "dv/dy": (dvdy, _central_diff(v_of, X, Y, 1)),
        "dp/dx": (dpdx, _central_diff(p_of, X, Y, 0)),
        "dp/dy": (dpdy, _central_diff(p_of, X, Y, 1)),
        #  The Laplacian is checked by differencing the ANALYTIC first
        #  derivatives, so an error in the first derivatives cannot cancel
        #  against a matching error in the second.
        "lap u": (lapu,
                  _central_diff(lambda a, b: sol.velocity_grad(a, b)[0], X, Y, 0)
                  + _central_diff(lambda a, b: sol.velocity_grad(a, b)[1], X, Y, 1)),
        "lap v": (lapv,
                  _central_diff(lambda a, b: sol.velocity_grad(a, b)[2], X, Y, 0)
                  + _central_diff(lambda a, b: sol.velocity_grad(a, b)[3], X, Y, 1)),
    }

    #  Continuity is an identity for these fields, not an approximation: it must
    #  hold to machine precision, and a failure means the stream-function
    #  construction was broken.
    div = np.abs(dudx + dvdy).max()

    #  A solution carrying its own viscosity field must have that gradient
    #  checked too: it enters the source term directly, so a mistyped dmu/dy
    #  would corrupt the source and present as a wrong convergence rate -- the
    #  exact confusion this whole section exists to prevent.
    #
    #  SCALED BY |grad mu| AS A WHOLE, not component by component.  For this
    #  solution dmu/dx is identically zero, and a per-component relative error
    #  would divide by it.  That is the same defect as an absolute finite-
    #  difference floor collapsing where the quantity vanishes: the fix is a
    #  scale taken from the vector, which is what the derivative is a component
    #  of, rather than from the component.
    mu_checks = {}
    if hasattr(sol, "viscosity_grad"):
        dmx, dmy = sol.viscosity_grad(X, Y)
        mu_of = lambda a, b: sol.viscosity(a, b)
        gscale = max(float(np.abs(dmx).max()), float(np.abs(dmy).max()), 1e-30)
        mu_checks["dmu/dx"] = (dmx, _central_diff(mu_of, X, Y, 0), gscale)
        mu_checks["dmu/dy"] = (dmy, _central_diff(mu_of, X, Y, 1), gscale)

    ok = div < 1e-12
    if verbose:
        print(f"    {sol.name}:")
        print(f"      div(u) = 0 identically      : {div:.3e}"
              f"   [{'OK' if div < 1e-12 else 'FAIL'}]")
    for label, (exact, fd) in checks.items():
        err = float(np.abs(exact - fd).max())
        rel = err / max(float(np.abs(exact).max()), 1e-30)
        good = rel < tol
        ok &= good
        if verbose:
            print(f"      {label:<8s} vs finite difference: rel {rel:.2e}"
                  f"   [{'OK' if good else 'FAIL'}]")
    for label, (exact, fd, scale) in mu_checks.items():
        rel = float(np.abs(exact - fd).max()) / scale
        good = rel < tol
        ok &= good
        if verbose:
            print(f"      {label:<8s} vs finite difference: rel {rel:.2e}"
                  f"  (scaled by |grad mu|)   [{'OK' if good else 'FAIL'}]")
    return ok


# =============================================================================
#  SECTION 3 -- ERROR NORMS
# =============================================================================
#  The error is measured by QUADRATURE against the exact field, not by comparing
#  nodal values.  The distinction matters: a nodal comparison measures only the
#  interpolation error at points where the solution may happen to be unusually
#  accurate (finite element solutions are often superconvergent at nodes), and it
#  would report an optimistic and mesh-dependent rate.
#
#      ||e||_L2 = [ INT (u_h - u*)^2 dOmega ]^(1/2)
#
#  Theoretical rates for a degree-k velocity space:
#      ||e||_L2 = O(h^(k+1))        L2 velocity error
#      ||grad e||_L2 = O(h^k)       H1 seminorm (one order lower)
# -----------------------------------------------------------------------------

def l2_error(mesh, maps, u_h, exact_fn, component="velocity"):
    """L2 norm of the error in a finite element field, by quadrature.

    Returns (error_norm, exact_norm) so a relative error can be formed by the
    caller without recomputing the reference.
    """
    etype = maps.vel_etype
    xy = mesh.element_coords()
    #  Integrate with a rule two orders above the element, so the quadrature
    #  error is negligible compared with the discretisation error being measured.
    pts, wts = etype.default_rule("mass")
    N, dN = etype.evaluate_at(pts)

    Ue = u_h[maps.gdof_u]
    Ve = u_h[maps.gdof_v]

    err2 = 0.0
    ref2 = 0.0
    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dN[g])
        w = wts[g] * detJ

        xg = np.einsum("a,ea->e", N[g], xy[:, :, 0])
        yg = np.einsum("a,ea->e", N[g], xy[:, :, 1])
        ue, ve = exact_fn(xg, yg)

        uh = Ue @ N[g]
        vh = Ve @ N[g]
        err2 += np.sum(w * ((uh - ue) ** 2 + (vh - ve) ** 2))
        ref2 += np.sum(w * (ue ** 2 + ve ** 2))
    return float(np.sqrt(err2)), float(np.sqrt(ref2))


def h1_seminorm_error(mesh, maps, u_h, grad_fn):
    """H1 seminorm of the error: the L2 norm of the gradient error.

    Included because it converges one order LOWER than the L2 norm, and checking
    both rates is a much stronger test than checking either alone.  A bug in the
    gradient evaluation can leave the L2 rate intact while destroying this one.
    """
    etype = maps.vel_etype
    xy = mesh.element_coords()
    pts, wts = etype.default_rule("mass")
    N, dN = etype.evaluate_at(pts)

    Ue = u_h[maps.gdof_u]
    Ve = u_h[maps.gdof_v]

    err2 = 0.0
    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])
        w = wts[g] * detJ

        xg = np.einsum("a,ea->e", N[g], xy[:, :, 0])
        yg = np.einsum("a,ea->e", N[g], xy[:, :, 1])
        dudx_e, dudy_e, dvdx_e, dvdy_e = grad_fn(xg, yg)

        dudx_h = np.einsum("ea,ea->e", Ue, gxy[:, :, 0])
        dudy_h = np.einsum("ea,ea->e", Ue, gxy[:, :, 1])
        dvdx_h = np.einsum("ea,ea->e", Ve, gxy[:, :, 0])
        dvdy_h = np.einsum("ea,ea->e", Ve, gxy[:, :, 1])

        err2 += np.sum(w * ((dudx_h - dudx_e) ** 2 + (dudy_h - dudy_e) ** 2
                            + (dvdx_h - dvdx_e) ** 2 + (dvdy_h - dvdy_e) ** 2))
    return float(np.sqrt(err2))


# =============================================================================
#  SECTION 4 -- THE CONVERGENCE STUDY
# =============================================================================

def observed_order(h_list, err_list):
    """Least-squares fit of  log(err) = p log(h) + c,  returning p.

    A least-squares fit over ALL levels is used rather than a pairwise ratio
    between the two finest.  A pairwise estimate is noisier -- it inherits the
    full round-off of two data points -- and it hides non-asymptotic behaviour,
    whereas a poor fit across all levels is visible in the residual.
    """
    h = np.asarray(h_list, dtype=float)
    e = np.asarray(err_list, dtype=float)
    good = e > 0
    if good.sum() < 2:
        return float("nan")
    A = np.column_stack([np.log(h[good]), np.ones(good.sum())])
    p, _ = np.linalg.lstsq(A, np.log(e[good]), rcond=None)[0]
    return float(p)


def run_mms(solution="taylor_green", element="P1",
            mesh_type=MeshType.STRUCTURED_TRI,
            formulation=Formulation.PENALTY,
            mu=1.0, rho=1.0, include_convection=False,
            h_list=(0.20, 0.10, 0.05, 0.025), penalty_C=1.0e7,
            grad_div=0.0, verbose=True):
    """Run a manufactured-solution convergence study.

    Returns a dict with the per-level errors and the observed orders.

    The default is a STOKES study (``include_convection=False``): linear, so it
    isolates the discretisation from any nonlinear-iteration effect.  Adding
    convection is a separate, later test -- if Stokes does not converge at the
    right rate, Navier-Stokes will not either, and the Stokes failure is far
    easier to localise.
    """
    from scipy.sparse.linalg import spsolve

    sol = MMS_SOLUTIONS[solution]()
    f_src = sol.source(mu, rho, include_convection)

    #  The velocity space determines the theoretical rates.
    v_order = el.ELEMENTS[element].order
    expect_l2 = v_order + 1
    expect_h1 = v_order

    if verbose:
        print("=" * 78)
        print(f"  MMS CONVERGENCE STUDY")
        print(f"  solution = {sol.name}, element = {element}, "
              f"formulation = {formulation.value}")
        print(f"  mesh = {mesh_type.value}, mu = {mu:g}, "
              f"convection = {include_convection}")
        print(f"  expected rates: L2 = {expect_l2}, H1 = {expect_h1}")
        print("-" * 78)
        print(f"  {'h':>8} | {'nodes':>7} | {'DOF':>8} | {'L2 error':>12} | "
              f"{'rate':>6} | {'H1 error':>12} | {'rate':>6}")
        print("  " + "-" * 74)

    rows = []
    for h in h_list:
        m = meshmod.generate(Geometry.UNIT_SQUARE, mesh_type, element,
                             h_target=h, grade=False)
        p_el = None
        if formulation is not Formulation.PENALTY:
            p_el = el.ELEMENTS["P1" if m.etype.cell_shape == "tri" else "Q1"]
        maps = asm.AssemblyMaps(m, pressure_element=p_el)

        lam = penalty_C * mu if formulation is Formulation.PENALTY else None
        A, F = asm.assemble_stokes(m, maps, mu, formulation, lam=lam, rho=rho,
                                   grad_div=grad_div,
                                   body_force=f_src)

        #  Boundary data from the exact solution: the whole boundary is
        #  constrained, so the only error remaining is the discretisation.
        bc = asm.velocity_bcs(m, maps, u_exact=sol.velocity)
        #  With velocity prescribed everywhere the pressure has no datum, so it
        #  must be pinned or the matrix is singular.
        if p_el is not None:
            bc = asm.pin_pressure(maps, bc, node=0,
                                  value=float(sol.pressure(
                                      np.array([m.coords[0, 0]]),
                                      np.array([m.coords[0, 1]]))[0]))
        Abc, Fbc = bc.apply(A, F)
        sol_vec = spsolve(Abc.tocsc(), Fbc)
        u_h = sol_vec[:maps.n_vel_dofs]

        e_l2, ref = l2_error(m, maps, u_h, sol.velocity)
        e_h1 = h1_seminorm_error(m, maps, u_h, sol.velocity_grad)
        rows.append(dict(h=h, nodes=m.n_nodes, dofs=maps.n_dofs,
                         l2=e_l2, h1=e_h1, ref=ref))

        if verbose:
            r_l2 = r_h1 = ""
            if len(rows) > 1:
                pr = rows[-2]
                ratio = np.log(pr["h"] / h)
                r_l2 = f"{np.log(pr['l2'] / e_l2) / ratio:6.2f}"
                r_h1 = f"{np.log(pr['h1'] / e_h1) / ratio:6.2f}"
            print(f"  {h:>8.4f} | {m.n_nodes:>7d} | {maps.n_dofs:>8d} | "
                  f"{e_l2:>12.5e} | {r_l2:>6} | {e_h1:>12.5e} | {r_h1:>6}")

    p_l2 = observed_order([r["h"] for r in rows], [r["l2"] for r in rows])
    p_h1 = observed_order([r["h"] for r in rows], [r["h1"] for r in rows])

    #  Tolerance on the fitted rate.  A rate is accepted within 0.25 of theory:
    #  tight enough to catch an order lost to a real bug (which costs a full
    #  order), loose enough to tolerate pre-asymptotic behaviour on the coarsest
    #  level and the least-squares fit's own scatter.
    tol = 0.25
    ok_l2 = abs(p_l2 - expect_l2) < tol
    ok_h1 = abs(p_h1 - expect_h1) < tol

    if verbose:
        print("-" * 78)
        print(f"  observed L2 order = {p_l2:.3f}  (expected {expect_l2})"
              f"   [{'OK' if ok_l2 else 'FAIL'}]")
        print(f"  observed H1 order = {p_h1:.3f}  (expected {expect_h1})"
              f"   [{'OK' if ok_h1 else 'FAIL'}]")
        print("=" * 78)

    return dict(rows=rows, p_l2=p_l2, p_h1=p_h1,
                expected_l2=expect_l2, expected_h1=expect_h1,
                ok=bool(ok_l2 and ok_h1))


# =============================================================================
#  SECTION 5 -- SELF-TEST
# =============================================================================

class ScalarMMS:
    """Manufactured solution for the scalar transport equation.

        phi = sin(k x) sin(k y)

    chosen so that phi vanishes on the whole boundary of the unit square, which
    makes the Dirichlet data homogeneous and removes boundary-data error from the
    measurement.  The field is smooth, non-polynomial and non-separable in the
    convective term, so no term of the equation is annihilated.

    THE SOURCE TERM.  Substituting phi into

        u . grad(phi) = div(Gamma grad phi) - sigma phi + f

    and solving for f gives

        f = u . grad(phi) - Gamma lap(phi) + sigma phi

    with u the ADVECTING velocity.  A constant advecting field is used here
    rather than a solved one: the point is to verify the SCALAR discretisation in
    isolation, and coupling it to a computed velocity would mix the momentum
    discretisation error into the measurement.  Verifying one thing at a time is
    the whole discipline of MMS.  [Roache02] [Salari00]
    """

    name = "scalar_sine"

    def __init__(self, k=np.pi, u_adv=(1.0, 0.5)):
        self.k = k
        self.u_adv = (float(u_adv[0]), float(u_adv[1]))

    def value(self, x, y):
        k = self.k
        return np.sin(k * x) * np.sin(k * y)

    def grad(self, x, y):
        k = self.k
        return (k * np.cos(k * x) * np.sin(k * y),
                k * np.sin(k * x) * np.cos(k * y))

    def laplacian(self, x, y):
        #  Each factor is an eigenfunction, so lap(phi) = -2k^2 phi.
        return -2.0 * self.k ** 2 * self.value(x, y)

    def source(self, gamma, sigma=0.0):
        """Return f(x, y) making this field an exact solution."""
        ux, uy = self.u_adv

        def f(x, y):
            dpx, dpy = self.grad(x, y)
            lap = self.laplacian(x, y)
            g = gamma(x, y) if callable(gamma) else gamma
            return ux * dpx + uy * dpy - g * lap + sigma * self.value(x, y)
        return f


def verify_scalar_derivatives(sol, tol=1e-7, n=7, verbose=True):
    """Check the analytic derivatives of a scalar manufactured solution."""
    xs = np.linspace(0.15, 0.85, n)
    X, Y = np.meshgrid(xs, xs)
    X, Y = X.ravel(), Y.ravel()

    dpx, dpy = sol.grad(X, Y)
    lap = sol.laplacian(X, Y)

    checks = {
        "dphi/dx": (dpx, _central_diff(sol.value, X, Y, 0)),
        "dphi/dy": (dpy, _central_diff(sol.value, X, Y, 1)),
        #  Differencing the ANALYTIC first derivatives, so an error in them
        #  cannot cancel against a matching error in the second.
        "lap phi": (lap,
                    _central_diff(lambda a, b: sol.grad(a, b)[0], X, Y, 0)
                    + _central_diff(lambda a, b: sol.grad(a, b)[1], X, Y, 1)),
    }
    ok = True
    if verbose:
        print(f"    {sol.name}:")
    for label, (exact, fd) in checks.items():
        err = float(np.abs(exact - fd).max())
        rel = err / max(float(np.abs(exact).max()), 1e-30)
        good = rel < tol
        ok &= good
        if verbose:
            print(f"      {label:<9s} vs finite difference: rel {rel:.2e}"
                  f"   [{'OK' if good else 'FAIL'}]")
    return ok


def scalar_l2_error(mesh, maps, phi_h, exact_fn):
    """L2 norm of the error in a scalar finite element field, by quadrature."""
    etype = maps.vel_etype
    xy = mesh.element_coords()
    pts, wts = etype.default_rule("mass")
    N, dN = etype.evaluate_at(pts)
    phi_e = phi_h[mesh.connect]

    err2 = ref2 = 0.0
    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dN[g])
        w = wts[g] * detJ
        xg = np.einsum("a,ea->e", N[g], xy[:, :, 0])
        yg = np.einsum("a,ea->e", N[g], xy[:, :, 1])
        pe = exact_fn(xg, yg)
        ph = phi_e @ N[g]
        err2 += np.sum(w * (ph - pe) ** 2)
        ref2 += np.sum(w * pe ** 2)
    return float(np.sqrt(err2)), float(np.sqrt(ref2))


class TurbulenceRegimeMMS:
    """Manufactured solution in the regime a TURBULENCE CLOSURE actually uses.

    WHY A SECOND SCALAR MMS CASE IS NEEDED
    --------------------------------------
    ``ScalarMMS`` verifies the scalar assembly at Gamma ~ 0.05 with a smooth
    source, and it passes cleanly -- P1 at order 2.05, P2 at order 3.04.  That is
    a genuine result, and it is also not the regime the closures run in.
    Spalart-Allmaras and k-omega SST drive the SAME assembly routine with:

        Gamma   spanning ~1e-3 to ~0.2          (a factor of 200 across y)
        sigma   varying as 1/y                  (three orders of magnitude)

    There is direct precedent in this project for regime mattering.  The PSPG
    parameter had the wrong dimensions and was INVISIBLE at mu = rho = 1, where
    every erroneous factor is unity; at the benchmark's mu = 5e-3 it was 200x too
    large.  A verification that pins its parameters near unity is structurally
    blind to that class of error.

    Both SA and SST fail the turbulent-channel gate identically, while the
    variable-viscosity MOMENTUM path is sound (an analytic eddy viscosity with
    nu_t/nu = 162 gives a force balance of 7.4e-05 and kappa = 0.3958).  So the
    defect is in the transport path they share -- and this case is the test that
    distinguishes an ASSEMBLY defect from a MODELLING one:

        order degrades  ->  the bug is in assemble_scalar_gp, and fixing it fixes
                            both closures
        order holds     ->  the assembly is correct and the failure is in the
                            coupling, not in solving the equations

    THE MANUFACTURED SOLUTION.  phi = sin(k x) sin(k y) again, so it vanishes on
    the whole boundary of the unit square and the Dirichlet data contributes no
    error.  What changes is the COEFFICIENTS, which are given the same structure
    the closures produce:

        Gamma(y) = g0 + g1 * y                  strongly varying, positive
        sigma(y) = s0 / (y + y0)                the 1/y sink, regularised

    y0 keeps sigma finite at y = 0.  It is a property of the TEST, not a model
    parameter: without it the source term would be singular and no smooth exact
    solution could exist.

    The source that makes phi exact then follows from substitution:

        f = u . grad(phi) - div(Gamma grad phi) + sigma phi
          = u . grad(phi) - Gamma lap(phi) - grad(Gamma) . grad(phi) + sigma phi

    Note the  grad(Gamma) . grad(phi)  term.  It is absent when Gamma is constant,
    and it is exactly the term a variable-diffusivity assembly could get wrong --
    which is why this case can detect what the constant-Gamma case cannot.
    """

    name = "turbulence_regime"

    def __init__(self, k=np.pi, u_adv=(1.0, 0.5),
                 g0=1e-3, g1=0.2, s0=0.05, y0=0.05):
        self.k = k
        self.u_adv = (float(u_adv[0]), float(u_adv[1]))
        #  Gamma = g0 + g1*y  ranges over [1e-3, 0.201] on the unit square:
        #  a factor of 200, matching the closure range.
        self.g0, self.g1 = float(g0), float(g1)
        #  sigma = s0/(y + y0) ranges over [0.05/1.05, 0.05/0.05] = [0.048, 1.0]
        #  on the unit square, i.e. a factor of ~21 with 1/y structure.
        self.s0, self.y0 = float(s0), float(y0)

    # -- the field and its exact derivatives --------------------------------

    def value(self, x, y):
        return np.sin(self.k * x) * np.sin(self.k * y)

    def grad(self, x, y):
        k = self.k
        return (k * np.cos(k * x) * np.sin(k * y),
                k * np.sin(k * x) * np.cos(k * y))

    def laplacian(self, x, y):
        return -2.0 * self.k ** 2 * self.value(x, y)

    # -- the coefficients, with their exact derivatives ---------------------

    def gamma(self, x, y):
        return self.g0 + self.g1 * np.asarray(y, dtype=float)

    def grad_gamma(self, x, y):
        """(dGamma/dx, dGamma/dy).  Only the y-component is non-zero."""
        yy = np.asarray(y, dtype=float)
        return np.zeros_like(yy), np.full_like(yy, self.g1)

    def sigma(self, x, y):
        return self.s0 / (np.asarray(y, dtype=float) + self.y0)

    # -- the source term ----------------------------------------------------

    def source(self):
        """f(x, y) making this field an exact solution of the full equation."""
        ux, uy = self.u_adv

        def f(x, y):
            dpx, dpy = self.grad(x, y)
            lap = self.laplacian(x, y)
            g = self.gamma(x, y)
            dgx, dgy = self.grad_gamma(x, y)
            sig = self.sigma(x, y)
            #  div(Gamma grad phi) = Gamma lap(phi) + grad(Gamma) . grad(phi)
            div_flux = g * lap + dgx * dpx + dgy * dpy
            return ux * dpx + uy * dpy - div_flux + sig * self.value(x, y)
        return f

    def coefficient_fn(self, mesh, maps):
        """Return a Gauss-point coefficient callback, matching the closure API.

        This is deliberately routed through ``assemble_scalar_gp`` -- the SAME
        entry point SA and SST use -- rather than through ``assemble_scalar``.
        Testing the path the closures take is the entire point; verifying a
        different path would prove nothing about them.
        """
        src = self.source()

        def coeff(phi_gp, grad_phi, x_gp, y_gp, gp_index=0):
            return (self.gamma(x_gp, y_gp),
                    self.sigma(x_gp, y_gp),
                    src(x_gp, y_gp))
        return coeff

    def report_regime(self):
        """Print the coefficient ranges, to document what is being exercised."""
        y = np.linspace(0.0, 1.0, 5)
        g = self.gamma(np.zeros_like(y), y)
        s = self.sigma(np.zeros_like(y), y)
        return (f"    Gamma ranges {g.min():.4g} to {g.max():.4g} "
                f"(factor {g.max() / g.min():.0f})\n"
                f"    sigma ranges {s.min():.4g} to {s.max():.4g} "
                f"(factor {s.max() / s.min():.0f}), 1/y structure")


def verify_turbulence_regime_derivatives(sol, tol=1e-6, n=7, verbose=True):
    """Check the analytic derivatives of the turbulence-regime solution.

    Includes the COEFFICIENT derivatives, not only the field's.  grad(Gamma) enters
    the source term directly, so an error there would corrupt the manufactured
    solution and produce a spurious order -- the failure would look like an
    assembly bug when it was a test bug.  That distinction has already cost time
    in this project, so it is checked.
    """
    xs = np.linspace(0.15, 0.85, n)
    X, Y = np.meshgrid(xs, xs)
    X, Y = X.ravel(), Y.ravel()

    dpx, dpy = sol.grad(X, Y)
    lap = sol.laplacian(X, Y)
    dgx, dgy = sol.grad_gamma(X, Y)

    checks = {
        "dphi/dx": (dpx, _central_diff(sol.value, X, Y, 0)),
        "dphi/dy": (dpy, _central_diff(sol.value, X, Y, 1)),
        "lap phi": (lap,
                    _central_diff(lambda a, b: sol.grad(a, b)[0], X, Y, 0)
                    + _central_diff(lambda a, b: sol.grad(a, b)[1], X, Y, 1)),
        "dGam/dx": (dgx, _central_diff(sol.gamma, X, Y, 0)),
        "dGam/dy": (dgy, _central_diff(sol.gamma, X, Y, 1)),
    }
    ok = True
    if verbose:
        print(f"    {sol.name}:")
        print(sol.report_regime())
    for label, (exact, fd) in checks.items():
        scale = max(float(np.abs(exact).max()), float(np.abs(fd).max()), 1e-30)
        rel = float(np.abs(exact - fd).max()) / scale
        good = rel < tol
        ok &= good
        if verbose:
            print(f"      {label:<9s} vs finite difference: rel {rel:.2e}"
                  f"   [{'OK' if good else 'FAIL'}]")
    return ok


def run_turbulence_regime_mms(element="P1", mesh_type=MeshType.STRUCTURED_TRI,
                              h_list=(0.20, 0.10, 0.05, 0.025),
                              tau_scale=0.0, verbose=True, **sol_kwargs):
    """MMS convergence study through ``assemble_scalar_gp``, closure regime.

    Uses the Gauss-point assembler that SA and SST use, with strongly varying
    diffusivity and a 1/y sink.  See ``TurbulenceRegimeMMS`` for why this case
    exists alongside the constant-coefficient one.
    """
    from ..physics import scalar as sc

    sol = TurbulenceRegimeMMS(**sol_kwargs)
    v_order = el.ELEMENTS[element].order
    expect = v_order + 1

    if verbose:
        print("=" * 78)
        print("  TURBULENCE-REGIME SCALAR MMS  (via assemble_scalar_gp)")
        print(f"  element = {element}, expected L2 order = {expect}")
        print(sol.report_regime())
        print("-" * 78)
        print(f"  {'h':>8} | {'nodes':>7} | {'L2 error':>12} | {'rate':>6}")
        print("  " + "-" * 46)

    rows = []
    for h in h_list:
        m = meshmod.generate(Geometry.UNIT_SQUARE, mesh_type, element,
                             h_target=h, grade=False)
        maps = asm.AssemblyMaps(m)

        u_nodal = np.zeros(maps.n_eval_dofs)
        u_nodal[0::2] = sol.u_adv[0]
        u_nodal[1::2] = sol.u_adv[1]

        coeff = sol.coefficient_fn(m, maps)
        #  phi_nodal is only used for the coefficient callback's phi argument,
        #  which this test's coefficients ignore -- they depend on position only.
        #  That is deliberate: it isolates the ASSEMBLY of variable coefficients
        #  from the nonlinearity of a real closure.
        phi_dummy = np.zeros(m.n_nodes)
        A, b = sc.assemble_scalar_gp(m, maps, coeff, u_nodal, phi_dummy,
                                     tau_scale=tau_scale)

        #  Homogeneous Dirichlet on the whole boundary: phi vanishes there.
        s = m.sets
        on_bnd = (s["noslip"] | s["inlet"] | s["outlet"]
                  | s["wall_top"] | s["wall_bottom"])
        nodes = np.where(on_bnd)[0]
        bc = asm.DirichletBC(nodes, np.zeros(nodes.size), m.n_nodes)
        from ..fem.solver import solve_linear
        from ..config import LinearSolver
        phi, _ = solve_linear(*bc.apply(A, b), LinearSolver.SPSOLVE, 1e-13)

        e, ref = scalar_l2_error(m, maps, phi, sol.value)
        rows.append(dict(h=h, nodes=m.n_nodes, l2=e))
        if verbose:
            r = ""
            if len(rows) > 1:
                pr = rows[-2]
                r = f"{np.log(pr['l2'] / e) / np.log(pr['h'] / h):6.2f}"
            print(f"  {h:>8.4f} | {m.n_nodes:>7d} | {e:>12.5e} | {r:>6}")

    p = observed_order([r["h"] for r in rows], [r["l2"] for r in rows])
    ok = abs(p - expect) < 0.3
    if verbose:
        print("-" * 78)
        print(f"  observed L2 order = {p:.3f}  (expected {expect})"
              f"   [{'OK' if ok else 'FAIL'}]")
        if not ok:
            print("  => the defect is in assemble_scalar_gp; fixing it fixes")
            print("     BOTH SA and SST, which share this path.")
        else:
            print("  => the Gauss-point assembly is correct in the closure")
            print("     regime, so the turbulence failure is in the COUPLING,")
            print("     not in solving the transport equations.")
        print("=" * 78)
    return dict(rows=rows, p_l2=p, expected=expect, ok=bool(ok))


def run_scalar_mms(element="P1", mesh_type=MeshType.STRUCTURED_TRI,
                   gamma=0.05, sigma=0.0, u_adv=(1.0, 0.5),
                   h_list=(0.20, 0.10, 0.05, 0.025), tau_scale=0.0,
                   verbose=True):
    """MMS convergence study for the scalar transport equation.

    Returns the observed order alongside the theoretical one.

    Note the default ``tau_scale = 0``.  SUPG is a CONSISTENT perturbation whose
    contribution decays as O(h), so with it active the observed order is capped
    at 1 regardless of element order -- exactly the effect that put a floor under
    the cylinder drag until it was diagnosed.  The clean discretisation order is
    therefore measured with stabilisation off, and the stabilised case is
    reported separately for comparison rather than conflated with it.
    """
    from scipy.sparse.linalg import spsolve
    from ..physics import scalar as sc

    sol = ScalarMMS(u_adv=u_adv)
    v_order = el.ELEMENTS[element].order
    expect = v_order + 1

    if verbose:
        print("=" * 78)
        print(f"  SCALAR MMS CONVERGENCE STUDY")
        print(f"  element = {element}, Gamma = {gamma:g}, sigma = {sigma:g}, "
              f"u_adv = {u_adv}")
        print(f"  tau_scale = {tau_scale:g}, expected L2 order = {expect}")
        print("-" * 78)
        print(f"  {'h':>8} | {'nodes':>7} | {'L2 error':>12} | {'rate':>6} | "
              f"{'Pe':>7}")
        print("  " + "-" * 56)

    rows = []
    for h in h_list:
        m = meshmod.generate(Geometry.UNIT_SQUARE, mesh_type, element,
                             h_target=h, grade=False)
        maps = asm.AssemblyMaps(m)

        #  Uniform advecting field, imposed rather than solved -- see the
        #  ScalarMMS docstring for why.
        u_nodal = np.zeros(maps.n_eval_dofs)
        u_nodal[0::2] = u_adv[0]
        u_nodal[1::2] = u_adv[1]

        field = sc.ScalarField("mms", diffusivity=gamma, reaction=sigma,
                               source=sol.source(gamma, sigma),
                               bc_dirichlet={"noslip": sol.value})
        phi = sc.solve_scalar(m, maps, field, u_nodal, tau_scale=tau_scale)

        e, ref = scalar_l2_error(m, maps, phi, sol.value)
        pe = sc.scalar_peclet(m, maps, field, u_nodal)
        rows.append(dict(h=h, nodes=m.n_nodes, l2=e, ref=ref,
                         pe=pe["pe_mean"]))

        if verbose:
            r = ""
            if len(rows) > 1:
                pr = rows[-2]
                r = f"{np.log(pr['l2'] / e) / np.log(pr['h'] / h):6.2f}"
            print(f"  {h:>8.4f} | {m.n_nodes:>7d} | {e:>12.5e} | {r:>6} | "
                  f"{pe['pe_mean']:>7.2f}")

    p = observed_order([r["h"] for r in rows], [r["l2"] for r in rows])
    ok = abs(p - expect) < 0.25
    if verbose:
        print("-" * 78)
        print(f"  observed L2 order = {p:.3f}  (expected {expect})"
              f"   [{'OK' if ok else 'FAIL'}]")
        print("=" * 78)
    return dict(rows=rows, p_l2=p, expected=expect, ok=bool(ok))


def _self_test(verbose=True):
    """Verify the manufactured solutions, then run a convergence study."""
    ok = True
    if verbose:
        print("=" * 78)
        print("  MMS HARNESS SELF-TEST")
        print("=" * 78)
        print("\n  Analytic derivatives vs finite differences:")

    for name in MMS_SOLUTIONS:
        ok &= verify_derivatives(MMS_SOLUTIONS[name](), verbose=verbose)

    #  Two studies, on deliberately different formulations.  Agreement between
    #  them is evidence that a measured rate reflects the DISCRETISATION rather
    #  than a peculiarity of one formulation.
    #
    #  Note the element/formulation pairing.  PENALTY is run on Q1 QUADS, not on
    #  P1 triangles: P1 gradients are constant, so the "reduced" rule is not
    #  reduced at all and the element locks.  That combination is refused by the
    #  validity oracle (rule penalty/locking), and this harness is what
    #  established it -- P1 + penalty gives an L2 order of -0.27.
    cases = (
        dict(element="Q1", mesh_type=MeshType.STRUCTURED_QUAD,
             formulation=Formulation.PENALTY),
        dict(element="P1", mesh_type=MeshType.STRUCTURED_TRI,
             formulation=Formulation.SUPG_PSPG),
    )
    for case in cases:
        if verbose:
            print()
        res = run_mms(solution="taylor_green", verbose=verbose, **case)
        ok &= res["ok"]

    #  ---- scalar transport --------------------------------------------
    #  Verified at TWO element orders, because a subtle assembly error often
    #  leaves the low order intact while capping the high one.  P2 reaching third
    #  order is much stronger evidence than P1 reaching second.
    if verbose:
        print("\n  Scalar transport (advection-diffusion-reaction):")
        print("\n  Analytic derivatives vs finite differences:")
    ok &= verify_scalar_derivatives(ScalarMMS(), verbose=verbose)

    for el_name in ("P1", "P2"):
        if verbose:
            print()
        rs = run_scalar_mms(element=el_name, mesh_type=MeshType.STRUCTURED_TRI,
                            tau_scale=0.0, verbose=verbose)
        ok &= rs["ok"]

    #  Reaction term: the implicit-sink treatment must not degrade the order.
    if verbose:
        print()
    rr = run_scalar_mms(element="P1", sigma=5.0, tau_scale=0.0, verbose=verbose)
    ok &= rr["ok"]

    #  NOTE: the VARIABLE-viscosity momentum study lives in
    #  ``femlib.verification.operators``, not here.  Every case above uses a
    #  CONSTANT mu, which is exactly the regime in which the Laplacian and
    #  stress-divergence viscous operators are algebraically identical for a
    #  divergence-free field -- so this harness is structurally unable to tell
    #  them apart, and that module exists to do it.

    if verbose:
        print(f"\n  >>> MMS HARNESS {'VERIFIED' if ok else 'FAILED'} <<<")
    return ok


if __name__ == "__main__":
    _self_test()
