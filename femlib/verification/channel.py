# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.verification.channel -- TURBULENT CHANNEL / LOG-LAW VERIFICATION GATE
================================================================================

WHAT THIS IS FOR
----------------
The gate every turbulence closure must pass before its output is quoted.  It
solves fully-developed turbulent channel flow and measures whether the computed
mean profile collapses onto the law of the wall,

    u+ = (1/kappa) ln(y+) + B ,      kappa ~ 0.41 ,  B ~ 5.2

WHY THIS IS THE RIGHT TEST, AND NOT MERELY *A* TEST
---------------------------------------------------
kappa is NOT an input to any closure implemented here.  It emerges from the
balance of production, dissipation and diffusion in the constant-stress layer.
Fitting kappa from a computed profile therefore tests every closure constant
JOINTLY, and a single mistyped coefficient shows up as a wrong slope.  Contrast a
contour plot of eddy viscosity, which looks plausible for a model with a wrong
constant and tells you nothing.

For Spalart-Allmaras the connection is explicit: the log layer is an exact
equilibrium of the model only if

    c_w1 = c_b1/kappa^2 + (1 + c_b2)/sigma

holds identically.  That identity is checkable in closed form (and is checked in
the SA module), but it guarantees only that the CONSTANTS are consistent -- not
that the discretisation, the wall treatment, or the coupling are right.  This
gate tests the whole chain.

WHAT WENT WRONG LAST TIME, AND WHY THE SETUP BELOW LOOKS THE WAY IT DOES
-----------------------------------------------------------------------
An earlier attempt at this verification (in the older SpalartAllmaras solver
directory) FAILED with a fitted kappa of 0.019 against 0.41, and the flow
relaminarised entirely -- eddy viscosity to zero, centreline u+ = 197.5, which is
exactly the LAMINAR Poiseuille answer.  Diagnosis established that the model was
not at fault:

  1.  The closure constants satisfied the log-layer identity to 0.000e+00.
  2.  In this flow  u . grad(nu_tilde) = 0  IDENTICALLY (v = 0 and the field has
      no x-variation), so every velocity-dependent residual contribution is pure
      SUPG stabilisation, not physics.
  3.  Splitting the equilibrium residual by location showed it was confined to
      the FREE x-boundary nodes: x-interior residual flat at 0.149 -> 0.106 across
      NX = 2,4,8,16, while the free-end residual stayed 0.749 -> 0.507.  The SUPG
      source weighting tau*(u.grad N_a)*s carries the sign of dN_a/dx, so it
      cancels between the two elements sharing an interior node but NOT where an
      element face is a free boundary.  Its size relative to the Galerkin source
      is ~1/2 and INDEPENDENT of dx, so refinement cannot remove it.

The driver, not the model, was at fault.  Four consequences are built into the
setup below:

  * NX is generous (default 16, not 2) and the profile is sampled on a MID-DOMAIN
    column, so no free-boundary node lies in the fit band.
  * The flow is driven by a constant BODY FORCE with both x-ends traction-free,
    so the profile EMERGES from the balance instead of being prescribed at an
    inlet.  Prescribing it would make the test circular.
  * The equations are marched in PHYSICAL TIME rather than solved steady.  A
    turbulence model has two fixed points -- the turbulent branch and the trivial
    laminar one -- and a steady jump can land on the wrong one.  Marching follows
    the transient to the intended branch.
  * The turbulence field is seeded at a FRACTION of its equilibrium value, so a
    growing solution demonstrates the closure sustains turbulence on its own
    rather than merely failing to destroy an answer it was handed.

THE INDEPENDENT PRE-CHECK
-------------------------
Global force balance fixes the driving force exactly.  Integrating the streamwise
momentum equation across the full channel height H (half-height delta = H/2):

    2 tau_w = (-dp/dx) H     =>     f_x = u_tau^2 / delta      (rho = 1)

so the computed wall shear MUST come back as tau_w = u_tau^2.  That is checked
BEFORE the log law is consulted: it validates the body force, the boundary
conditions and the solve, independently of any turbulence modelling.  If it
fails, the log-law result is meaningless and the failure is in the harness.

References
----------
[Pope00]                law of the wall, kappa ~ 0.41, B ~ 5.2
[Wilcox06]              wall treatment, log-layer behaviour of RANS closures
[MoserKimMansour99]     DNS channel data at Re_tau = 180, 395, 590
[SpalartAllmaras94]     the log-layer equilibrium identity
[Kraichnan67]           2-D inverse cascade -- why LES results here are demos

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np

from ..fem import assembly as asm
from ..fem import elements as el
from ..fem import mesh as meshmod
from ..fem import solver as slv
from ..config import Formulation, Geometry, LinearSolver, MeshType


# =============================================================================
#  SECTION 1 -- LAW OF THE WALL
# =============================================================================

KAPPA = 0.41          # von Karman constant  [Pope00]
B_LOG = 5.2           # smooth-wall intercept

#  Fit window in wall units.  Below y+ ~ 30 the buffer layer has not yet reached
#  logarithmic behaviour; above ~0.3 Re_tau the wake region departs from it.
#  Fitting outside this band measures the departure, not the law.
YP_FIT_LO = 30.0
YP_FIT_HI_FRAC = 0.30


def log_law(yp, kappa=KAPPA, B=B_LOG):
    """u+ from the law of the wall."""
    return np.log(np.maximum(yp, 1e-30)) / kappa + B


def fit_log_law(yp, up, lo=YP_FIT_LO, hi=None, re_tau=None):
    """Least-squares fit of  u+ = (1/kappa) ln(y+) + B  over the log window.

    BOTH constants are fitted, rather than assuming kappa and checking only the
    offset.  That is the whole point: kappa is an OUTPUT of the closure, so
    fitting it is what turns this into a test of the model rather than of the
    plotting.

    Returns (kappa_fit, B_fit, n_points, mask).
    """
    if hi is None:
        hi = YP_FIT_HI_FRAC * (re_tau if re_tau else np.nanmax(yp))
    m = np.isfinite(yp) & np.isfinite(up) & (yp >= lo) & (yp <= hi)
    if m.sum() < 3:
        return float("nan"), float("nan"), int(m.sum()), m
    A = np.column_stack([np.log(yp[m]), np.ones(int(m.sum()))])
    slope, B = np.linalg.lstsq(A, up[m], rcond=None)[0]
    return 1.0 / slope, B, int(m.sum()), m


# =============================================================================
#  SECTION 2 -- WALL-RESOLVED CHANNEL MESH
# =============================================================================

def channel_mesh(re_tau, u_tau=1.0, ny_half=48, nx=16, Lx=1.0,
                 yplus_first=1.0, element="P2", max_stretch=1.15):
    """Wall-resolved channel mesh, graded from BOTH walls.

    The first off-wall cell is placed at a prescribed y+ so the near-wall layer
    is genuinely resolved:  dy1 = yplus_first * nu / u_tau.

    NX MATTERS, and not for accuracy.  The flow is x-uniform, so a wide mesh buys
    no resolution -- but with both x-ends traction-free, the SUPG source
    perturbation does not cancel at boundary-adjacent nodes (see the module
    docstring).  A generous NX keeps those nodes a small fraction of the domain
    and lets the profile be sampled far from them.  NX = 2, used in the earlier
    failed attempt, put free-boundary nodes throughout the fit band.
    """
    geom = meshmod.geometry_def(Geometry.PLANE_CHANNEL)
    H = geom.height
    delta = 0.5 * H
    nu = u_tau * delta / re_tau
    dy1 = yplus_first * nu / u_tau

    #  Symmetric geometric grading from each wall, with a bounded stretch ratio
    #  so the family stays self-similar (the Phase 1.5 lesson).
    ys = meshmod.graded_1d(0.0, H, 2 * ny_half, dense="both", first=dy1,
                           max_stretch=max_stretch)
    xs = np.linspace(0.0, Lx, nx + 1)

    XX, YY = np.meshgrid(xs, ys)
    coords = np.column_stack([XX.ravel(), YY.ravel()])
    nxp = xs.size
    nid = lambda i, j: j * nxp + i
    cells = [[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
             for j in range(ys.size - 1) for i in range(nxp - 1)]
    quads = np.asarray(cells, dtype=np.int64)

    #  Split each quad on its shorter diagonal, which maximises the minimum angle
    #  of the two triangles -- the same criterion Delaunay optimises globally.
    p = coords
    d02 = np.linalg.norm(p[quads[:, 0]] - p[quads[:, 2]], axis=1)
    d13 = np.linalg.norm(p[quads[:, 1]] - p[quads[:, 3]], axis=1)
    use02 = d02 <= d13
    tris = np.empty((2 * quads.shape[0], 3), dtype=np.int64)
    tris[0::2] = np.where(use02[:, None], quads[:, [0, 1, 2]], quads[:, [0, 1, 3]])
    tris[1::2] = np.where(use02[:, None], quads[:, [0, 2, 3]], quads[:, [1, 2, 3]])

    mesh = meshmod.Mesh(coords, tris, el.ELEMENTS["P1"], geom, H / (2 * ny_half))
    if element == "P2":
        mesh = meshmod.elevate_to_p2(mesh)
    elif element == "P1B":
        mesh = meshmod.add_bubble_nodes(mesh)
    return mesh, nu, delta


def channel_bcs(mesh, maps):
    """No-slip on both walls; both x-ends FREE.

    Leaving the streamwise ends traction-free is what allows the x-uniform
    profile to emerge from the momentum balance rather than being imposed.  A
    prescribed inlet profile would make the verification circular -- it would
    measure how well the solver preserves an answer it was given.
    """
    on_wall = mesh.sets["wall_top"] | mesh.sets["wall_bottom"]
    nodes = np.where(on_wall)[0]
    dofs = np.concatenate([2 * nodes, 2 * nodes + 1])
    vals = np.zeros(dofs.size)
    order = np.argsort(dofs)
    return asm.DirichletBC(dofs[order], vals[order], maps.n_dofs)


# =============================================================================
#  SECTION 3 -- PROFILE EXTRACTION AND DIAGNOSTICS
# =============================================================================

def extract_profile(mesh, maps, u_sol, Lx=1.0):
    """Mean streamwise profile on a MID-DOMAIN column, lower half only.

    Sampling mid-domain keeps the free x-boundaries out of the measurement; the
    lower half suffices because the profile is symmetric, and averaging the two
    halves would hide any asymmetry that indicates a problem.
    """
    xs = np.unique(mesh.coords[:, 0])
    xmid = xs[len(xs) // 2]
    col = np.where(np.abs(mesh.coords[:, 0] - xmid) < 1e-9)[0]
    order = np.argsort(mesh.coords[col, 1])
    col = col[order]
    y = mesh.coords[col, 1]
    u = u_sol[0::2][col]
    H = mesh.geom.height
    half = y <= 0.5 * H + 1e-12
    return y[half], u[half], xmid


def aspect_ratio_check(mesh):
    """First-element aspect ratio dx/dy_1, and whether it is safe.

    WHY IT IS A GATE.  A periodic channel loses x-uniformity once this exceeds
    roughly 111, for EVERY closure -- mixing length (algebraic, no transport) fails
    identically to k-omega SST, so it is the momentum/mesh path and not the model.
    Measured at fixed node count by shortening Lx, which changes dx and nothing else:

        aspect 444.8 -> max|v|/max|u| 1.027e-01, x-spread 8.562e-01   NOT developed
        aspect 111.2 -> max|v|/max|u| 9.885e-03, x-spread 7.413e-02   ok
        aspect  27.8 -> max|v|/max|u| 4.961e-06, x-spread 9.103e-04   ok

    THE RESPONSE IS A THRESHOLD, not gradual: halving 444.8 to 222.4 improved the
    spurious velocity by only ~12%, because 222 is still on the wrong side.  So a
    partial reduction buys almost nothing and this must be checked against the
    threshold rather than merely reported as "large".

    THE TRAP THIS CATCHES.  Holding y+_1 ~ 1 shrinks dy_1 as 1/Re_tau while nx stays
    fixed, so the aspect ratio degrades by the SAME factor as the Reynolds number --
    46 at Re_tau 395 becomes 445 at Re_tau 2000 with no change to the input deck.
    Since a RANS channel solution is x-invariant, the cure is free: shorten Lx, or
    raise nx.
    """
    xs = np.unique(mesh.coords[:, 0])
    ys = np.unique(mesh.coords[:, 1])
    dx = float(xs[1] - xs[0]) if xs.size > 1 else float("nan")
    dy1 = float(ys[1] - ys[0]) if ys.size > 1 else float("nan")
    ar = dx / max(dy1, 1e-30)
    return dict(aspect=ar, dx=dx, dy1=dy1, ok=bool(ar < 100.0))


def fully_developed_check(mesh, maps, u_sol):
    """Is the solution x-uniform with v ~ 0, as a fully-developed channel must be?

    WHY THIS EXISTS.  ``extract_profile`` samples ONE mid-domain column, and every
    diagnostic downstream of it -- the profile, the log-law fit, the wall shear --
    is only meaningful if the field is x-uniform.  That routine cannot know whether
    it is, and nothing checked.

    MEASURED, and this is why it is now a gate rather than an assumption: at
    Re_tau 395 the SST solution has max|v|/max|u| = 5.8e-05 and an x-spread of
    1.3e-02, but at Re_tau 2000 the SAME code gives **1.45e-01 and 1.28** -- a 14.5%
    spurious wall-normal velocity and a streamwise velocity varying across x by more
    than its own maximum magnitude.  The periodic constraint was satisfied EXACTLY
    (0.000e+00) in both cases, so periodicity is necessary and nowhere near
    sufficient: the two x-ends agreed while the interior did not.

    Every quantity read from a column of that Re_tau 2000 field was void, including a
    force balance that looked like a solver convergence defect and survived six
    refuted hypotheses before this was checked.  The cost here is one pass over the
    nodes, against two tasks spent chasing the consequences.

    Returns v_ratio, x_spread and an ``ok`` flag; the thresholds are deliberately
    loose (an order of magnitude above the observed Re_tau 395 values) so this
    catches structural failure rather than flagging ordinary discretisation error.
    """
    n = mesh.n_nodes
    un = np.zeros(n)
    vn = np.zeros(n)
    un[mesh.connect.ravel()] = u_sol[maps.lgdof_u].ravel()
    vn[mesh.connect.ravel()] = u_sol[maps.lgdof_v].ravel()
    umax = max(abs(un).max(), 1e-30)
    v_ratio = float(abs(vn).max() / umax)
    spread = 0.0
    for yv in np.unique(np.round(mesh.coords[:, 1], 12)):
        m = np.abs(mesh.coords[:, 1] - yv) < 1e-12
        if m.sum() > 2:
            local = max(abs(un[m]).max(), 1e-30)
            spread = max(spread, float((un[m].max() - un[m].min()) / local))
    return dict(v_ratio=v_ratio, x_spread=spread,
                ok=bool(v_ratio < 1e-2 and spread < 1e-1))


def force_balance_check(y, u, mu, u_tau):
    """Independent pre-check: does the wall shear match the driving force?

    At equilibrium  tau_w = u_tau^2  (rho = 1).  Computed here from a 2nd-order
    one-sided difference of the velocity at the wall, which is exact enough on a
    wall-resolved mesh and does not depend on any turbulence quantity.

    NOTE mu_t vanishes at the wall for every closure implemented here (the eddy
    viscosity is proportional to a quantity that is zero there), so the wall
    stress is purely molecular and this comparison is clean.
    """
    y0, y1, y2 = y[0], y[1], y[2]
    h1, h2 = y1 - y0, y2 - y0
    c0 = -(h1 + h2) / (h1 * h2)
    c1 = h2 / (h1 * (h2 - h1))
    c2 = -h1 / (h2 * (h2 - h1))
    tau_w = mu * (c0 * u[0] + c1 * u[1] + c2 * u[2])
    expected = u_tau ** 2
    return dict(tau_w=float(tau_w), expected=float(expected),
                rel_error=float(abs(tau_w - expected) / expected),
                u_tau_implied=float(np.sqrt(abs(tau_w))))


def report(res, verbose=True):
    """Printable verdict for one channel run."""
    lines = ["-" * 78]
    fb = res["force_balance"]
    lines.append(f"  GLOBAL FORCE BALANCE (independent of the closure)")
    lines.append(f"    tau_w computed = {fb['tau_w']:.6f}   expected = "
                 f"{fb['expected']:.6f}   rel err = {fb['rel_error']:.3e}"
                 f"   [{'OK' if fb['rel_error'] < 0.02 else 'FAIL'}]")
    fd = res.get("fully_developed")
    if fd is not None:
        lines.append(f"  FULLY DEVELOPED (prerequisite: the profile is ONE column)")
        lines.append(f"    max|v|/max|u| = {fd['v_ratio']:.3e}   "
                     f"u spread across x = {fd['x_spread']:.3e}"
                     f"   [{'OK' if fd['ok'] else 'FAIL -- column profile is not meaningful'}]")
        ar = res.get("aspect")
        if ar is not None:
            lines.append(f"    first-element aspect dx/dy_1 = {ar['aspect']:.1f}"
                         f"   [{'OK' if ar['ok'] else 'HIGH -- shorten Lx or raise nx'}]"
                         f"   (x-uniformity is lost above ~111)")
    lines.append(f"  TURBULENCE SUSTAINED")
    lines.append(f"    nu_t/nu max = {res['nut_ratio_max']:.2f}"
                 f"   [{'OK' if res['nut_ratio_max'] > 1.0 else 'FAIL -- relaminarised'}]")
    lines.append(f"    centreline u+ = {res['u_centre_plus']:.2f}   "
                 f"(laminar would be {0.5 * res['re_tau']:.1f})")
    lines.append(f"  LOG-LAW FIT over y+ in [{YP_FIT_LO:g}, "
                 f"{YP_FIT_HI_FRAC * res['re_tau']:.0f}]  "
                 f"({res['n_fit']} nodes)")
    lines.append(f"    kappa = {res['kappa']:.4f}   (reference {KAPPA:g}, "
                 f"tol +/-{res['kappa_tol']:g})"
                 f"   [{'OK' if res['kappa_ok'] else 'FAIL'}]")
    lines.append(f"    B     = {res['B']:.3f}    (reference {B_LOG:g}, "
                 f"tol +/-{res['B_tol']:g})"
                 f"   [{'OK' if res['B_ok'] else 'FAIL'}]")
    lines.append(f"    max |u+ - log law| in window = {res['max_dev']:.3f}")
    lines.append(f"  y+ of first off-wall node = {res['yplus_first']:.2f}"
                 f"   [{'OK' if res['yplus_first'] < 5.0 else 'FAIL -- not wall-resolved'}]")
    lines.append("-" * 78)
    lines.append(f"  >>> {res['model']} CHANNEL VERIFICATION "
                 f"{'PASSED' if res['passed'] else 'FAILED'} <<<")
    out = "\n".join(lines)
    if verbose:
        print(out)
    return out


# =============================================================================
#  SECTION 5 -- THE FROZEN-VELOCITY CLOSURE GATE
# =============================================================================
#  Added when the turbulence phase was resumed and SA finally passed.  This is a
#  gate on the CLOSURE ALONE: the velocity is frozen at the analytic log law, so
#  the momentum equation is not solved at all and any failure is the transport
#  model's.  It is the cheapest test that can distinguish a broken closure from a
#  broken coupling, and it runs in seconds.
# -----------------------------------------------------------------------------

def frozen_log_law_velocity(mesh, maps, nu, u_tau=1.0, kappa=KAPPA, B=B_LOG,
                            yp_match=11.0):
    """Nodal velocity frozen at the analytic law of the wall.

    Viscous sublayer u+ = y+ below ``yp_match``, log law above.  The two branches
    are matched by VALUE, not by slope -- at y+ = 11 the gradients differ by
    roughly a factor of 4.5, so there is a kink there.

    That kink was a suspect when SA appeared to fail, since Omega = du/dy feeds
    production linearly.  It was RULED OUT by measurement: the term-by-term
    balance is identical whether Omega comes from the blended profile or from the
    pure log law, because the kink sits at y+ = 11, below the y+ > 30 fitting
    band.  The suspicion is recorded because it was reasonable and checking it was
    cheap; the conclusion is that it does not matter here.
    """
    xy = mesh.coords
    delta = 0.5 * (xy[:, 1].max() - xy[:, 1].min())
    y = np.maximum(np.minimum(xy[:, 1], 2.0 * delta - xy[:, 1]), 1e-12)
    yp = y * u_tau / nu
    up = np.where(yp < yp_match, yp,
                  np.log(np.maximum(yp, 1e-12)) / kappa + B)
    u = np.zeros(maps.n_eval_dofs)
    u[0::2] = up * u_tau
    return u, y, yp, delta


def closure_gate(model, re_tau=395.0, u_tau=1.0, ny_half=64, nx=8,
                 kappa=KAPPA, tol_kappa=0.05, verbose=True):
    """Solve a RANS closure on a frozen log-law velocity and recover kappa.

    WHAT THIS TESTS, AND WHY THE BOUNDARY CONDITION IS THE WHOLE POINT
    ------------------------------------------------------------------
    In the log layer the eddy viscosity must satisfy  nu_t = kappa u_tau y.  That
    is a closure-independent statement, so recovering kappa from a converged
    closure solution is a real check.

    THE TRAP THIS FUNCTION EXISTS TO AVOID.  An earlier version of this test
    froze the velocity at the log law across the WHOLE channel while leaving the
    turbulence variable with a SYMMETRY condition at the centreline.  Those two
    conditions are mutually inconsistent: the log law does not hold at the
    centreline of a real channel, so imposing it for the velocity while imposing
    symmetry for nu~ asks the closure to satisfy two incompatible requirements.

    The consequence was not subtle, and it looked exactly like a model failure:

        nu~ symmetry at centre     nu~/(kappa u_tau y) = 0.776,  kappa = 0.295
        nu~ = kappa u_tau y there  nu~/(kappa u_tau y) = 1.011,  kappa = 0.407

    Same code, same mesh, same Newton solve converging to |R| ~ 1e-15 in both
    cases.  The 28% "error" was entirely the boundary condition.

    WHY IT PROPAGATES SO FAR.  Diffusion is not a small correction in the SA log
    layer -- it supplies most of what sustains the profile.  Solving the LOCAL
    balance with the diffusion term gives a/kappa = 1.01; solving it with
    diffusion removed gives a/kappa = 0.59, which is very close to the slope the
    inconsistent run actually produced.  A boundary condition that distorts the
    profile shape therefore distorts the diffusion, and the error reaches deep
    into the log layer rather than staying near the boundary.

    This was confirmed independently with ``scipy.integrate.solve_bvp`` on the
    same 1-D equation, no finite elements involved: symmetry gives 0.624, a
    log-law outer condition gives 1.011, and moving that outer boundary from
    y+ = 198 to 3160 changes the answer by 0.3%.  Two unrelated discretisations
    agreeing to four digits is what established that the FEM was never wrong.

    Returns a dict with the recovered kappa and the profile ratio.
    """
    from ..fem import assembly as asm
    from ..fem import elements as el
    from ..physics import scalar as sc

    mesh, nu, delta = channel_mesh(re_tau, u_tau=u_tau, ny_half=ny_half, nx=nx)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
    u, y, yp, delta = frozen_log_law_velocity(mesh, maps, nu, u_tau, kappa)

    from ..turbulence import rans
    d = rans.wall_distance_field(mesh)
    coeff = model.coefficient_fn(mesh, maps, u, nu, rho=1.0, wall_distance=d)

    xy = mesh.coords
    wall = np.where((np.abs(xy[:, 1]) < 1e-9)
                    | (np.abs(xy[:, 1] - 2.0 * delta) < 1e-9))[0]
    centre = np.where(np.abs(xy[:, 1] - delta) < 1e-9)[0]

    #  The CONSISTENT condition: where the velocity is pinned to the log law, the
    #  closure variable is pinned to its log-law value too.  See the docstring.
    nodes = np.concatenate([wall, centre])
    values = np.concatenate([np.zeros(len(wall)), kappa * u_tau * y[centre]])

    phi, info = sc.newton_scalar(mesh, maps, coeff, u, kappa * u_tau * y,
                                 bc_nodes=nodes, bc_values=values,
                                 tol=1e-12, max_iter=40, floor=1e-14)

    nu_t = model.eddy_viscosity(phi, nu)
    band = (yp > YP_FIT_LO) & (yp < 0.3 * re_tau)
    kappa_eff = float(np.median(nu_t[band] / (u_tau * y[band])))
    ratio = float(np.median(phi[band] / (kappa * u_tau * y[band])))
    err = abs(kappa_eff - kappa) / kappa
    ok = err < tol_kappa and info["converged"]

    if verbose:
        print(f"  {model.name} on frozen log-law velocity "
              f"(Re_tau = {re_tau:g}, {mesh.n_nodes} nodes)")
        print(f"    Newton: |R| = {info['residual']:.2e} in "
              f"{info['iterations']} iterations")
        print(f"    phi / (kappa u_tau y)   = {ratio:.4f}   (1 = exact log layer)")
        print(f"    recovered kappa          = {kappa_eff:.4f} vs {kappa:g}"
              f"   ({err:.1%})   [{'OK' if ok else 'FAIL'}]")

    return dict(kappa=kappa_eff, ratio=ratio, error=err, ok=ok,
                residual=info["residual"], iterations=info["iterations"])


def closure_gate_2eq(model, re_tau=395.0, u_tau=1.0, ny_half=48, nx=6,
                     kappa_target=None, yplus_cut=50.0, tol_kappa=0.05,
                     log_form=True, verbose=True):
    """Log-layer gate for a TWO-EQUATION closure (k-epsilon, k-omega SST).

    THE SUBLAYER MUST BE EXCLUDED, AND THIS IS THE WHOLE POINT
    ----------------------------------------------------------
    Every node with y+ < ``yplus_cut`` is pinned to its log-law value, so the
    closure is solved only where the log law is actually valid.  That is not a
    convenience -- without it neither model converges at all, and the reason is
    that the analytic log-layer state is SINGULAR at the wall:

        epsilon = u_tau^3/(kappa y)  and  omega = u_tau/(sqrt(beta*) kappa y)

    both diverge as y -> 0.  Measured residual at the analytic equilibrium as a
    function of how much sublayer is excluded (k-epsilon, ny_half = 48):

        exclude nothing   ||R|| = 3.2e+26      <- the starting state is infinite
        y+ < 5            ||R|| = 3.0e+02
        y+ < 15           ||R|| = 1.0e+00
        y+ < 30           ||R|| = 2.2e-01
        y+ < 50           ||R|| = 7.2e-02

    Asking a Newton solver to start from a state whose residual is 1e26 and
    blaming the MODEL when it fails is a category error, and it is one this
    project made twice: the Spalart-Allmaras "28% error" was the same class of
    mistake (an inconsistent centreline condition), and the two-equation models
    were pursued through a log(omega) reformulation, smoothed limiters and a line
    search before the harness itself was checked.

    Note also that requesting a first NODE at y+ = 30 does not exclude the
    sublayer -- the mesh still carries nodes below it (a P2 mesh nominally
    starting at y+ = 30 had its worst residual node at y+ = 4.9).  The exclusion
    has to be applied to every node below the cut, which is what this does.

    WHAT MAKES THIS A TEST RATHER THAN A FIT
    ----------------------------------------
    The two models have DIFFERENT correct answers, and each must hit its own:

        k-omega SST   kappa = 0.41    (the constants are derived to satisfy it)
        k-epsilon     kappa = 0.4327  (what the standard constant set IMPLIES;
                                       returning 0.41 would signal a
                                       compensating error, not success)

    A single tuned parameter could hit one of those; hitting both, from models
    with different constants, different sinks and different variables, is
    evidence the implementations are right.

    Measured (converged to |R| ~ 1e-13, quadratic order ~2.1, 4-5 iterations):

        ny_half         32       48       72     target
        k-epsilon    0.4105   0.4275   0.4227    0.4327
        SST          0.3946   0.4084   0.3984    0.41

    The 1-3% scatter across meshes is real and is not smoothed over: these are
    converged solutions of the discrete system, but the sequence is not
    monotone, so this is a passing gate rather than a demonstrated grid-converged
    limit.
    """
    from ..fem import assembly as asm
    from ..fem import elements as el
    from ..physics import scalar as sc
    from ..turbulence import rans as _rans

    is_sst = hasattr(model, "BETA_STAR")
    if kappa_target is None:
        kappa_target = 0.41 if is_sst else model.implied_kappa()

    mesh, nu, delta = channel_mesh(re_tau, u_tau=u_tau, ny_half=ny_half, nx=nx,
                                   yplus_first=1.0)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
    u, y, yp, delta = frozen_log_law_velocity(mesh, maps, nu, u_tau,
                                              kappa_target)
    n = mesh.n_nodes
    d = _rans.wall_distance_field(mesh)

    #  Everything below the cut, plus the centreline, is prescribed.
    fixed = np.where((yp < yplus_cut) | (np.abs(y - delta) < 1e-9))[0]
    yy = np.maximum(y, 1e-30)

    if is_sst:
        bs = model.BETA_STAR
        kc = u_tau ** 2 / np.sqrt(bs)
        w_ll = u_tau / (np.sqrt(bs) * kappa_target * yy)
        coeff = (model.coupled_coefficients_logw if log_form
                 else model.coupled_coefficients)(mesh, maps, u, nu, rho=1.0,
                                                  wall_distance=d)
        f2 = np.log(w_ll) if log_form else w_ll
        p1, p2, info = sc.newton_two_field(
            mesh, maps, coeff, u, np.full(n, kc), f2.copy(),
            bc1=(fixed, np.full(len(fixed), kc)), bc2=(fixed, f2[fixed]),
            tol=1e-9, max_iter=60, relax=1.0, floor1=model.FLOOR_K, floor2=None)
        w = np.exp(np.clip(p2, -50.0, 50.0)) if log_form else p2
        S = _rans.strain_magnitude(*_rans.velocity_gradients(mesh, maps, u))
        nu_t = model.eddy_viscosity(np.maximum(p1, model.FLOOR_K), w, S,
                                    np.maximum(d, 1e-30), nu)
    else:
        kc = u_tau ** 2 / np.sqrt(model.C_MU)
        e_ll = u_tau ** 3 / (kappa_target * yy)
        coeff = model.coupled_coefficients(mesh, maps, u, nu, rho=1.0)
        p1, p2, info = sc.newton_two_field(
            mesh, maps, coeff, u, np.full(n, kc), e_ll.copy(),
            bc1=(fixed, np.full(len(fixed), kc)), bc2=(fixed, e_ll[fixed]),
            tol=1e-9, max_iter=60, relax=1.0,
            floor1=model.FLOOR_K, floor2=model.FLOOR_EPS)
        nu_t = (model.C_MU * np.maximum(p1, model.FLOOR_K) ** 2
                / np.maximum(p2, model.FLOOR_EPS))

    band = (yp > yplus_cut * 1.4) & (yp < 0.3 * re_tau)
    kappa_eff = float(np.median(nu_t[band] / (u_tau * y[band])))
    err = abs(kappa_eff - kappa_target) / kappa_target
    ok = err < tol_kappa and info["converged"]

    if verbose:
        name = getattr(model, "name", type(model).__name__)
        print(f"  {name} on frozen log-law velocity, sublayer y+ < "
              f"{yplus_cut:g} excluded")
        print(f"    Newton: |R| = {info['residual']:.2e} in "
              f"{info['iterations']} iterations, order "
              f"{info['order'] if info['order'] is None else round(info['order'], 2)}")
        print(f"    recovered kappa = {kappa_eff:.4f} vs {kappa_target:.4f}"
              f"   ({err:.1%})   [{'OK' if ok else 'FAIL'}]")

    return dict(kappa=kappa_eff, target=kappa_target, error=err, ok=ok,
                residual=info["residual"], iterations=info["iterations"],
                order=info["order"], converged=info["converged"])


# =============================================================================
#  SECTION 5 -- THE GATE
# =============================================================================

def _self_test(verbose=True):
    """Gate: the frozen-velocity closure checks, which had NO CALLER.

    ``closure_gate`` and ``closure_gate_2eq`` produce every kappa quoted in
    ROADMAP.md, and a grep for their names across the whole tree found only their
    own definitions plus one ROADMAP mention.  They had never run as part of any
    suite -- the third instance in this project of a verified routine ageing into
    decoration, after ``scalar.verify_jacobian`` and
    ``twoeq.coupled_coefficients_logw``.  Wiring them up is what this is.

    WHAT THESE GATES DO AND DO NOT ESTABLISH, stated because the distinction was
    invisible while nothing ran them.  The velocity is frozen at the analytic law
    of the wall AND everything below y+ = 50 is prescribed as Dirichlet data:
    measured at ny_half = 48, that is **1157 of 2509 nodes (46%)** handed to the
    solver rather than solved for.  The excluded region is the sublayer and buffer
    layer, which is exactly where omega ~ 1/y^2 and all of the stiffness lives.

    So a pass here says the transport model admits the log layer as an
    equilibrium on its easy half.  It does NOT say the closure can be solved on
    the near-wall region, and the coupled driver -- which prescribes only the wall
    itself, about 1% of nodes -- is a genuinely harder problem rather than the
    same one with a worse solver.  ``run_channel`` carries that result.

    Both omega formulations are run for SST, because the comparison is the
    evidence that the log form earns its extra machinery.
    """
    from ..turbulence.rans import SpalartAllmaras
    from ..turbulence.twoeq import KEpsilon, KOmegaSST

    if verbose:
        print("=" * 78)
        print("  FROZEN-VELOCITY CLOSURE GATES")
        print("=" * 78)
        print("  Velocity frozen at the analytic log law, and every node below")
        print("  y+ = 50 PRESCRIBED -- 46% of them at ny_half = 48.  The excluded")
        print("  band is where omega ~ 1/y^2, so this tests the transport model")
        print("  on its easy half.  The coupled result is in run_channel.")
        print("-" * 78)

    ok = bool(closure_gate(SpalartAllmaras(), ny_half=48, verbose=verbose)["ok"])
    #  k-epsilon targets its OWN implied kappa of 0.4327, not 0.41 -- see
    #  closure_gate_2eq for why that is the honest target.
    ok &= bool(closure_gate_2eq(KEpsilon(), ny_half=48, verbose=verbose)["ok"])

    if verbose:
        print("  SST, both omega formulations (the comparison IS the evidence):")
    r_log = closure_gate_2eq(KOmegaSST(), ny_half=48, log_form=True,
                             verbose=verbose)
    r_raw = closure_gate_2eq(KOmegaSST(), ny_half=48, log_form=False,
                             verbose=verbose)
    ok &= bool(r_log["ok"]) and bool(r_raw["ok"])

    #  The log form must be no WORSE than the raw one.  Asserted as an INEQUALITY
    #  rather than against a fixed number: the point is that the change of
    #  variable costs no accuracy, and pinning either value here would create a
    #  second place for a measured number to live.
    log_no_worse = r_log["error"] <= r_raw["error"] + 1e-3
    ok &= log_no_worse
    if verbose:
        print(f"    log(omega) no worse than omega: {r_log['error']:.2%} vs "
              f"{r_raw['error']:.2%}   [{'OK' if log_no_worse else 'FAIL'}]")
        print("=" * 78)
    return bool(ok)


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_test() else 1)
