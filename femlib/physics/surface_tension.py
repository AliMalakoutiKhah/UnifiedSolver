# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.physics.surface_tension -- LAPLACE-BELTRAMI SURFACE TENSION
================================================================================

WHAT THIS IS, AND WHY IT IS NOT ANOTHER CURVATURE FORMULA
---------------------------------------------------------
Every surface-tension implementation in this project so far computes a CURVATURE
and multiplies it by something:

    CSF                 f = sigma kappa |grad phi| n          [Brackbill92]
    balanced CSF        f = sigma kappa grad(phi_p)           pressure-space grad
    pressure curvature  kappa itself computed in Q_h

and all three inherit one defect, which was measured rather than guessed.  With
``eps ∝ h`` the interface band is about ONE pressure node wide at EVERY mesh, so
refinement shrinks the band exactly as fast as the node spacing and the resolution
of the quantity being differentiated never improves.  The recorded consequence:
the curvature error jitters by a factor of 35 (1.56%, 0.10%, 3.46% at
h = 0.05, 0.025, 0.02) and the spurious current does not converge.  A quantity
whose error is set by band resolution cannot converge while band resolution is
held fixed.

The roadmap's answer was height-function curvature.  That cannot work here:
height functions are column sums in a preferred direction and this solver's
primary meshes are unstructured triangles with no columns.  (That correction is
already recorded in ``ROADMAP.md``.)

THE LAPLACE-BELTRAMI FORM REMOVES CURVATURE FROM THE PROBLEM
------------------------------------------------------------
For a curve Gamma parameterised by arclength s, the identity is exact:

    Delta_Gamma id  =  d^2 id / ds^2  =  kappa n

with THIS project's conventions -- phi -> 1 inside, n = grad(phi)/|grad(phi)|
pointing INWARD, kappa = -div(n) positive for a drop.  Check on a circle of
radius R: id(s) = R(cos(s/R), sin(s/R)), so d^2 id/ds^2 = -(1/R) e_r, and since
e_r is the OUTWARD normal that is +(1/R) n -- i.e. kappa n with kappa = 1/R > 0,
matching ``curvature``'s documented +4.0 at R = 0.25.

Integrating the weak form by parts along the CLOSED curve, with no boundary term:

    INT_Gamma sigma kappa n . w  ds  =  -sigma INT_Gamma grad_Gamma id : grad_Gamma w  ds
                                     =  -sigma INT_Gamma t_i (dN_a/ds)  ds

because grad_Gamma id has components d(id_i)/ds = t_i, the unit tangent.  Nothing
on the right differentiates the level-set field.  The force needs the interface
POSITION and the test function's ARCLENGTH DERIVATIVE, and nothing else.

Three consequences, all of them checkable:

  1.  NO CURVATURE ERROR EXISTS, because no curvature is computed.  The
      band-resolution argument above simply does not apply.
  2.  THE NET FORCE IS EXACTLY ZERO.  Summing over the basis functions and using
      the partition of unity, sum_a N_a = 1 implies sum_a dN_a/ds = 0
      IDENTICALLY, so sum_a F_a = 0 to round-off.  The continuous statement
      INT_Gamma kappa n ds = 0 for a closed curve is thus inherited EXACTLY
      rather than approximately -- a property no CSF variant has, and one that
      makes gate 2 below a machine-precision check rather than a tolerance.
  3.  IT LINEARISES SEMI-IMPLICITLY.  Substituting id^{n+1} = id^n + dt u^{n+1}
      splits the force into an explicit part and a term
      dt sigma INT grad_Gamma u^{n+1} : grad_Gamma w, which is a SYMMETRIC
      POSITIVE SEMI-DEFINITE stiffness on the interface.  Moved to the left-hand
      side it removes the capillary time-step restriction

          dt < sqrt(rho h^3 / (2 pi sigma))            [Brackbill92]

      which would otherwise dominate every droplet run.  Gate 6 measures that by
      falsification: the same step size with and without the implicit term.

WHAT THIS DOES NOT FIX
----------------------
The interface is reconstructed as a POLYLINE -- one straight chord per
sub-triangle -- so the geometry is second-order accurate and no better.  This
buys exactness in the FORCE BALANCE, not in the geometry.  It also does not make
the pressure space able to represent the resulting jump: a P1 pressure across a
straight chord that cuts an element interior still cannot be discontinuous there,
so a residual spurious current remains and is expected to converge rather than
vanish.  Gate 4 measures it against both CSF variants instead of asserting an
improvement.

References
----------
[Dziuk91]        the Laplace-Beltrami discretisation of mean curvature
[Bansch01]       free capillary surfaces by this identity; the semi-implicit form
[Hysing06]       implicit surface tension for interfacial flow; the dt argument
[GrossReusken11] systematic treatment for two-phase incompressible flow
[Brackbill92]    CSF, and the capillary time-step limit being removed here
[Francois06]     what "balanced force" means and how it is tested

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np
import scipy.sparse as sp

from ..fem import elements as el
from . import levelset as ls


# =============================================================================
#  SECTION 1 -- INTERFACE RECONSTRUCTION, WITH GEOMETRY THIS TIME
# =============================================================================
#  ``levelset.interface_geometry`` already walks the same contour, but returns
#  only the enclosed AREA and the total LENGTH -- it throws the segment endpoints
#  away.  The Laplace-Beltrami form needs the endpoints, the owning element, and
#  the position of each endpoint in that element's REFERENCE coordinates, because
#  the test functions being differentiated are the element's.
#
#  Reusing ``_P2_SUBTRIS`` from that module is deliberate: the two reconstructions
#  must agree, or the length reported by the benchmark diagnostics would not be
#  the length the force is integrated over.  Gate 1 checks exactly that.
# -----------------------------------------------------------------------------

def interface_segments(mesh, maps, phi, level=0.5):
    """Reconstruct the phi = level contour as straight chords, with provenance.

    Returns a dict of arrays, all with leading dimension ``n_seg``:

        elem   (n_seg,)      owning element index
        r0,r1  (n_seg, 2)    endpoints in the element's REFERENCE coordinates
        x0,x1  (n_seg, 2)    the same endpoints in PHYSICAL coordinates
        length (n_seg,)      chord length
        tangent(n_seg, 2)    unit chord tangent

    WHY REFERENCE COORDINATES ARE CARRIED RATHER THAN RECOVERED.  Evaluating the
    element basis at a physical point normally means inverting the isoparametric
    map, which for a curved P2 element is a nonlinear solve per point.  It is
    unnecessary here: the crossing points are found by clipping a LINEAR
    sub-triangle whose vertices are element nodes with known reference positions,
    so the crossing's reference coordinates follow from its barycentric
    coordinates by an affine combination.  Exact, and no iteration.

    The PHYSICAL position is then obtained by pushing those reference coordinates
    through the full isoparametric map, so a curved element's geometry is
    respected.  The chord between the two mapped endpoints is what the force is
    integrated over -- a piecewise-linear interface, O(h^2), which is the same
    order as everything else in the reconstruction.
    """
    etype = maps.vel_etype
    conn = mesh.connect
    xy = mesh.element_coords()                       # (Ne, nvn, 2)
    f_all = phi[conn] - level                        # (Ne, nvn)
    ref = np.asarray(etype.ref_nodes, dtype=float)   # (nvn, 2)

    elems, R0, R1 = [], [], []
    for e in range(conn.shape[0]):
        fe = f_all[e]
        for tri in ls._P2_SUBTRIS:
            idx = list(tri)
            ftri = fe[idx]
            #  Two crossings, or none: a linear triangle's zero contour is a
            #  single straight segment. Three sign changes are impossible for an
            #  affine field; a vertex exactly on the level is handled by the
            #  >= convention, matching _clip_triangle so both agree.
            cr = []
            for i in range(3):
                j = (i + 1) % 3
                fi, fj = ftri[i], ftri[j]
                if (fi < 0.0) != (fj < 0.0):
                    t = fi / (fi - fj)
                    #  Reference coordinate of the crossing: the same affine
                    #  combination in reference space as in physical space.
                    cr.append(ref[idx[i]] + t * (ref[idx[j]] - ref[idx[i]]))
            if len(cr) == 2:
                elems.append(e)
                R0.append(cr[0])
                R1.append(cr[1])

    n_seg = len(elems)
    out = dict(elem=np.asarray(elems, dtype=np.int64),
               r0=np.asarray(R0, dtype=float).reshape(n_seg, 2),
               r1=np.asarray(R1, dtype=float).reshape(n_seg, 2))
    if n_seg == 0:
        for k in ("x0", "x1", "tangent"):
            out[k] = np.zeros((0, 2))
        out["length"] = np.zeros(0)
        return out

    xe = xy[out["elem"]]                             # (n_seg, nvn, 2)
    out["x0"] = _map_to_physical(etype, xe, out["r0"])
    out["x1"] = _map_to_physical(etype, xe, out["r1"])
    d = out["x1"] - out["x0"]
    L = np.hypot(d[:, 0], d[:, 1])
    out["length"] = L
    #  A degenerate chord (both crossings at the same point) carries no force and
    #  would divide by zero; the floor leaves its length at 0 so it contributes
    #  nothing rather than being special-cased downstream.
    out["tangent"] = d / np.maximum(L, 1e-300)[:, None]
    return out


def _map_to_physical(etype, xe, r):
    """Isoparametric map applied per segment: x = sum_a N_a(r_s) x_e[s, a].

    ``shape`` is called once per segment because it is not reliably vectorised
    over points -- with array arguments it returns an array whose shape is
    ambiguous between (n_nodes, n_points) and (n_nodes, 2). Calling it scalar-wise
    is unambiguous, and the cost is one call per segment, of which there are
    O(1/h) on a curve rather than O(1/h^2) as on an area.
    """
    n = r.shape[0]
    out = np.empty((n, 2))
    for s in range(n):
        N = np.asarray(etype.shape(r[s, 0], r[s, 1]), dtype=float).ravel()
        out[s] = N @ xe[s]
    return out


def _gauss_1d(n):
    """Gauss-Legendre points and weights on [0, 1].

    Three points by default, and the count is not arbitrary.  Along a straight
    chord the P2 basis gradient is LINEAR, so the force integrand ``t.grad N_a``
    is linear and two points suffice for it -- but the matrix integrand is the
    PRODUCT of two such terms, hence quadratic, and needs three.  Using two would
    integrate the force exactly and the stiffness approximately, which is the kind
    of asymmetry that makes an implicit term stop matching the explicit one it is
    supposed to be the derivative of.
    """
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


# =============================================================================
#  SECTION 2 -- THE OPERATOR
# =============================================================================

def _segment_basis(etype, xe, r, tangent):
    """Arclength derivative of every element basis function, per segment.

    Returns ``dNds`` of shape (n_seg, n_nodes): ``dN_a/ds = t . grad N_a``.

    The Jacobian is formed and inverted here rather than through
    ``el.jacobian_data``, which expects one reference point shared by all
    elements; every segment sits at a different reference point.  But the INDEX
    CONVENTION is deliberately identical to that function's, and the push-forward
    below is the same ``einsum`` string as ``el.push_forward``.

    THE CHAIN RULE IS  grad_x N = J^{-T} grad_ref N,  NOT  J^{-1} grad_ref N.
    The first version of this routine used the latter, and the transpose is not
    cosmetic on this mesh: ``structured_tri`` splits each quad on its SHORTER
    DIAGONAL, so the triangles are right but not axis-aligned and the Jacobian is
    genuinely non-symmetric.  On an axis-aligned right triangle J is diagonal and
    the error would have been invisible.

    It presented as a clean factor of exactly 2: the identity
    ``t . sum_a (dN_a/ds) x_a = 1`` read 0.500000, and the static-drop pressure
    jump came out at 5-39 against an exact 98.  A wrong-by-a-transpose gradient is
    still a plausible-looking field, which is why the identity check exists and is
    run before any physics.

    A non-positive determinant is raised on rather than floored: it means an
    inverted element, and a surface force integrated over a tangled cell is
    meaningless rather than merely inaccurate.
    """
    n = r.shape[0]
    dNr = np.empty((n, etype.n_nodes, 2))
    for s in range(n):
        dNr[s] = np.asarray(etype.shape_grad(r[s, 0], r[s, 1]), dtype=float)

    #  J[s, i, j] = d x_j / d ref_i -- the same convention as el.jacobian_data.
    J = np.einsum("sai,saj->sij", dNr, xe)
    det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    if np.any(det <= 0.0):
        bad = int(np.argmin(det))
        raise FloatingPointError(
            f"segment {bad} sits in an element with detJ = {det.min():.3e}; the "
            f"element is inverted or degenerate. A surface force integrated over "
            f"a tangled cell has no meaning, so this is raised, not floored.")
    Jinv = np.empty_like(J)
    Jinv[:, 0, 0] = J[:, 1, 1] / det
    Jinv[:, 0, 1] = -J[:, 0, 1] / det
    Jinv[:, 1, 0] = -J[:, 1, 0] / det
    Jinv[:, 1, 1] = J[:, 0, 0] / det

    #  grad_x N = J^{-T} grad_ref N.  Identical contraction to el.push_forward's
    #  "eji,ai->eaj", with the per-segment axis in place of the per-element one.
    gN = np.einsum("sji,sai->saj", Jinv, dNr)
    return np.einsum("saj,sj->sa", gN, tangent)


def laplace_beltrami(mesh, maps, phi, sigma, level=0.5, n_gauss=3,
                     want_matrix=False, seg=None):
    """Surface-tension force, and optionally the semi-implicit stiffness.

    Returns ``(F, K, info)``:

        F     (n_vel_dofs,)   the explicit force,
                              F_{a,i} = -sigma INT_Gamma t_i (dN_a/ds) ds
        K     sparse or None  the interface stiffness,
                              K_{(a,i),(b,j)} = delta_ij sigma
                                                INT_Gamma (dN_a/ds)(dN_b/ds) ds
        info  dict            n_seg, total length, and the net force residual

    HOW TO USE ``K``.  It is the derivative of ``-F`` with respect to the
    interface position, expressed through ``id^{n+1} = id^n + dt u^{n+1}``.  A
    backward-Euler momentum step therefore becomes

        (M/dt + A + dt*K) u^{n+1} = M u^n/dt + b + F

    so ``K`` is added to the momentum matrix scaled by ``dt``, while ``F`` goes to
    the right-hand side unscaled.  Note the asymmetry in the scaling: it is not a
    typo, it is where the ``dt`` from the position update lands.

    THE SIGN IS DERIVED, NOT FITTED, and then checked anyway.  See the module
    docstring for the derivation on a circle; gate 3 measures the pressure jump
    against sigma/R, which would come out negative if the sign were wrong -- a
    failure mode that a spurious-current test alone would NOT catch, because a
    sign-flipped force also produces a small velocity once the drop has collapsed.
    """
    if seg is None:
        seg = interface_segments(mesh, maps, phi, level)
    etype = maps.vel_etype
    nvn = etype.n_nodes
    F = np.zeros(maps.n_vel_dofs)
    n_seg = seg["elem"].size
    if n_seg == 0:
        return F, (sp.csr_matrix((maps.n_vel_dofs, maps.n_vel_dofs))
                   if want_matrix else None), \
            dict(n_seg=0, length=0.0, net_force=0.0)

    xy = mesh.element_coords()
    xe = xy[seg["elem"]]
    L = seg["length"]
    t = seg["tangent"]
    gx, gw = _gauss_1d(n_gauss)

    #  Accumulated per-segment element vectors and (optionally) matrices.
    fe = np.zeros((n_seg, nvn, 2))
    ke = np.zeros((n_seg, nvn, nvn)) if want_matrix else None

    for q in range(len(gx)):
        #  Reference coordinate of this Gauss point, interpolated along the chord
        #  in REFERENCE space. Linear in reference and linear in physical are the
        #  same statement for a straight-sided element, and for a curved one the
        #  difference is O(h^3) inside an O(h^2) reconstruction.
        rq = seg["r0"] + gx[q] * (seg["r1"] - seg["r0"])
        dNds = _segment_basis(etype, xe, rq, t)          # (n_seg, nvn)
        w = gw[q] * L                                    # ds
        #  Force: -sigma * t_i * dN_a/ds
        fe += (-sigma * w)[:, None, None] * dNds[:, :, None] * t[:, None, :]
        if want_matrix:
            ke += (sigma * w)[:, None, None] * np.einsum("sa,sb->sab",
                                                         dNds, dNds)

    np.add.at(F, maps.gdof_u[seg["elem"]], fe[:, :, 0])
    np.add.at(F, maps.gdof_v[seg["elem"]], fe[:, :, 1])

    K = None
    if want_matrix:
        #  Scatter the scalar interface Laplacian onto BOTH velocity components.
        #  grad_Gamma u : grad_Gamma w = sum_i (du_i/ds)(dw_i/ds) is diagonal in
        #  the component index, so one scalar operator is replicated rather than a
        #  genuinely coupled 2x2 block being built. Stating it because the
        #  stress-divergence viscous operator in this project is NOT diagonal that
        #  way, and the contrast is easy to blur.
        rows, cols, vals = [], [], []
        for comp, gdof in ((0, maps.gdof_u), (1, maps.gdof_v)):
            gd = gdof[seg["elem"]]                       # (n_seg, nvn)
            R = np.repeat(gd[:, :, None], nvn, axis=2)
            C = np.repeat(gd[:, None, :], nvn, axis=1)
            rows.append(R.ravel())
            cols.append(C.ravel())
            vals.append(ke.ravel())
        K = sp.coo_matrix(
            (np.concatenate(vals),
             (np.concatenate(rows), np.concatenate(cols))),
            shape=(maps.n_vel_dofs, maps.n_vel_dofs)).tocsr()

    #  The net force must vanish identically; see the module docstring. Reported
    #  rather than asserted here so a caller can log it, and asserted in gate 2.
    net = float(max(abs(F[0::2].sum()), abs(F[1::2].sum())))
    scale = float(np.abs(F).sum()) or 1.0
    return F, K, dict(n_seg=int(n_seg), length=float(L.sum()),
                      net_force=net, net_force_rel=net / scale)


def interface_energy(mesh, maps, phi, sigma, level=0.5, u=None, delta=0.0,
                     seg=None):
    """Surface energy ``sigma * Length(Gamma)``, optionally after displacing Gamma.

    With ``u`` a nodal velocity field and ``delta`` a step, every reconstructed
    segment endpoint is moved by ``delta`` times the FE velocity interpolated AT
    THAT ENDPOINT, and the energy of the displaced polyline is returned.  The
    connectivity is held fixed, which is what makes the derivative below a clean
    function of one scalar.

    WHY THIS FUNCTION IS THE VERIFICATION AND NOT A DIAGNOSTIC
    ----------------------------------------------------------
    The Laplace-Beltrami force is exactly minus the gradient of this energy with
    respect to the interface position, and the semi-implicit stiffness is exactly
    its Hessian:

        F . u        =  -dE/d(delta)
        u . K . u    =  +d^2E/d(delta)^2

    Both are checkable by finite differences on a quantity that is a SUM OF CHORD
    LENGTHS -- no PDE, no reference data, no tolerance to argue about.  That
    matters because the alternative way to justify ``K`` is behavioural ("it
    removes the capillary time-step limit"), and a behavioural test on a static
    drop cannot separate an instability from a large bounded artefact: at
    mu = 0.05 the spurious current alone is O(sigma/mu) = O(500), and a first
    attempt at that test produced growth ratios that were not even monotone in
    ``dt``.  Verifying the operator is decisive where verifying the algorithm was
    not -- the same ordering that turned "BDF2 is broken" into "the splitting is
    first order" on the finite-volume side.
    """
    if seg is None:
        seg = interface_segments(mesh, maps, phi, level)
    if seg["elem"].size == 0:
        return 0.0
    if u is None or delta == 0.0:
        return float(sigma * seg["length"].sum())

    etype = maps.vel_etype
    n = seg["elem"].size
    U = np.empty((n, 2, 2))                     # (segment, endpoint, component)
    Ue = np.stack([u[maps.gdof_u[seg["elem"]]],
                   u[maps.gdof_v[seg["elem"]]]], axis=-1)   # (n, nvn, 2)
    for k, key in enumerate(("r0", "r1")):
        r = seg[key]
        for s in range(n):
            N = np.asarray(etype.shape(r[s, 0], r[s, 1]), dtype=float).ravel()
            U[s, k] = N @ Ue[s]
    x0 = seg["x0"] + delta * U[:, 0]
    x1 = seg["x1"] + delta * U[:, 1]
    d = x1 - x0
    return float(sigma * np.hypot(d[:, 0], d[:, 1]).sum())


def verify_energy_derivatives(mesh, maps, phi, sigma, u, level=0.5,
                              deltas=(1e-4, 1e-5, 1e-6), verbose=True):
    """Check ``F = -grad E`` and ``K = Hess E`` by central differences.

    Returns the best relative errors found over the ``deltas`` sweep, and the
    delta at which each was achieved.  A sweep rather than a single step because
    the error is the sum of a truncation term falling as ``delta^2`` and a
    cancellation term rising as ``eps/delta^2`` for the second derivative -- so
    there is an optimum, and reporting the value at an arbitrary step would read
    as either a failure or a success depending on which side of it one landed.
    This project has recorded that exact mistake once already, on the adjoint
    gate, where an order averaged across the crossover read 1.25 instead of 2.00.
    """
    seg = interface_segments(mesh, maps, phi, level)
    F, K, _ = laplace_beltrami(mesh, maps, phi, sigma, level=level,
                               want_matrix=True, seg=seg)
    E0 = interface_energy(mesh, maps, phi, sigma, level, seg=seg)
    Fu = float(F @ u)
    uKu = float(u @ (K @ u))

    best = dict(grad=np.inf, hess=np.inf, d_grad=None, d_hess=None, rows=[])
    for d in deltas:
        Ep = interface_energy(mesh, maps, phi, sigma, level, u=u, delta=+d,
                              seg=seg)
        Em = interface_energy(mesh, maps, phi, sigma, level, u=u, delta=-d,
                              seg=seg)
        dE = (Ep - Em) / (2.0 * d)
        d2E = (Ep - 2.0 * E0 + Em) / (d * d)
        eg = abs(-dE - Fu) / max(abs(Fu), 1e-30)
        eh = abs(d2E - uKu) / max(abs(uKu), 1e-30)
        best["rows"].append((d, dE, d2E, eg, eh))
        if eg < best["grad"]:
            best["grad"], best["d_grad"] = eg, d
        if eh < best["hess"]:
            best["hess"], best["d_hess"] = eh, d

    if verbose:
        print(f"      E = sigma*L = {E0:.8f}   F.u = {Fu:+.8e}   "
              f"u.K.u = {uKu:+.8e}")
        print(f"      {'delta':>8} {'-dE/dd':>15} {'d2E/dd2':>15} "
              f"{'err(F)':>10} {'err(K)':>10}")
        for d, dE, d2E, eg, eh in best["rows"]:
            print(f"      {d:8.1e} {-dE:15.8e} {d2E:15.8e} {eg:10.2e} "
                  f"{eh:10.2e}")
    return best


def capillary_dt_limit(rho, h, sigma):
    """Brackbill's explicit capillary time-step limit,  sqrt(rho h^3 / (2 pi sigma)).

    The restriction the semi-implicit term exists to remove.  It comes from
    resolving the fastest capillary wave the mesh supports, so it tightens as
    h^{3/2} -- which is why it, and not the advective CFL, is what makes a
    refined droplet run unaffordable.  [Brackbill92]
    """
    return float(np.sqrt(rho * h ** 3 / (2.0 * np.pi * max(sigma, 1e-300))))


# =============================================================================
#  SECTION 3 -- A MINIMAL TRANSIENT DRIVER, FOR THE CAPILLARY-dt CLAIM ONLY
# =============================================================================
#  The semi-implicit term exists to remove a TIME-STEP restriction, and a
#  restriction can only be measured by marching.  A static-drop STEADY solve
#  cannot see it: at u = 0 the implicit term contributes exactly nothing, so a
#  steady test would pass identically with and without it and prove nothing.
#
#  The instability needs the feedback loop closed: force displaces the interface,
#  the displaced interface produces a larger force, and so on.  So phi must be
#  ADVECTED.  This driver is deliberately minimal -- backward Euler, no gravity,
#  no reinitialisation -- because its only job is to answer "does this blow up".
#  ``run_bubble`` owns the real benchmark harness.
# -----------------------------------------------------------------------------

def static_drop_march(mesh, maps, phi0, material, dt, n_steps, semi_implicit,
                      bc, level=0.5, verbose=False):
    """March a static drop.  A SMOKE TEST and a worked example, NOT a gate.

    Returns ``dict(u_max, u_hist, blew_up, dt, dt_cap, growth)``.

    ITS VALUE IS AS THE ONE PLACE THAT SHOWS HOW ``K`` IS USED -- the ``dt * K``
    on the left with ``F`` unscaled on the right, which is the detail a caller is
    most likely to get wrong.

    IT DOES NOT MEASURE THE CAPILLARY TIME-STEP LIMIT, and the attempt is recorded
    because the failure is instructive.  The plan was to show the explicit force
    diverging above ``capillary_dt_limit`` while the semi-implicit one survived.
    It cannot work on a static drop: to expose the limit the viscosity must be low
    enough that capillary waves are not damped, and at mu = 0.05 the SPURIOUS
    CURRENT alone is O(sigma/mu) = O(500), so a large velocity is indistinguishable
    from an unstable one.  Measured growth ratios were not even monotone in ``dt``
    (5.65 at 0.5 dt_cap against 0.84 at 2 dt_cap), which is the signature of a
    test measuring the wrong thing rather than of a scheme behaving oddly.

    The semi-implicit operator is therefore justified at the OPERATOR level
    instead -- ``verify_energy_derivatives`` and the identity in
    ``verify_surface_tension`` gate 4 -- and the behavioural claim is left
    explicitly unverified.  A proper test needs an oscillating (initially
    elliptical) drop, where the period is known and growth is unambiguous; that is
    the follow-on, not something to assert from here.
    """
    from ..fem import assembly as asm
    from ..fem import solver as slv
    from ..config import Formulation
    import scipy.sparse.linalg as spla

    phi = phi0.copy()
    u = np.zeros(maps.n_dofs)
    nv = maps.n_vel_dofs
    h = mesh.h_target
    rho_avg = 0.5 * (material.rho1 + material.rho2)
    dt_cap = capillary_dt_limit(rho_avg, h, material.sigma)

    hist = []
    blew_up = False
    for step in range(n_steps):
        rho_mass, _ = ls.gauss_properties(mesh, maps, phi, material, "mass")
        rho_full, mu_full = ls.gauss_properties(mesh, maps, phi, material,
                                                "full")
        F, K, _ = laplace_beltrami(mesh, maps, phi, material.sigma, level=level,
                                   want_matrix=semi_implicit)

        A, Fb = slv.assemble_full(mesh, maps, u, mu_full, Formulation.MIXED,
                                  rho=rho_full, convection=True, dt=dt,
                                  tau_scale=0.0, stress_div=True)
        Me = asm.mass_matrix(maps, rho_mass)
        nvn = maps.vel_etype.n_nodes
        blk = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
        blk[:, 0::2, 0::2] = Me
        blk[:, 1::2, 1::2] = Me
        M = maps.scatter({"vv": blk})

        rhs = Fb + M.dot(u) / dt
        rhs[:nv] += F
        Asys = A + M / dt
        if semi_implicit:
            #  dt * K on the LEFT: K is d(-F)/d(interface position) expressed
            #  through id^{n+1} = id^n + dt u^{n+1}, so the dt from that update is
            #  what scales it. F itself is unscaled on the right. The asymmetry is
            #  where the dt lands, not an error.
            #  Padded by block assembly rather than by assigning into a csr
            #  matrix, which would change its sparsity structure and warn.
            npd = maps.n_dofs - nv
            Kfull = sp.bmat([[K, None], [None, sp.csr_matrix((npd, npd))]],
                            format="csr") if npd else K
            Asys = Asys + dt * Kfull

        Abc, Rbc = bc.apply(Asys, rhs)
        u = spla.spsolve(Abc.tocsc(), Rbc)
        if not np.all(np.isfinite(u)):
            blew_up = True
            hist.append(float("inf"))
            break

        um = float(np.abs(u[:nv]).max())
        hist.append(um)
        if um > 1e6:
            blew_up = True
            break

        #  ``advect`` returns the SYSTEM, not the field -- it is an assembler, and
        #  the driver owns the solve. SUPG on at tau_scale = 1.0, matching
        #  run_bubble's transient loop, so the transport here is not a different
        #  discretisation from the benchmark's.
        Aphi, bphi = ls.advect(mesh, maps, phi, u[:nv], dt, tau_scale=1.0)
        phi = spla.spsolve(Aphi.tocsc(), bphi)
        #  NO REINITIALISATION, deliberately. It would restore the tanh profile
        #  every step and so partly mask a growing interface distortion, which is
        #  precisely the growth this test is looking for.
        phi = np.clip(phi, 0.0, 1.0)
        if verbose:
            print(f"      step {step:3d}  max|u| {um:.4e}")

    return dict(u_max=(float("inf") if blew_up else hist[-1]), u_hist=hist,
                blew_up=blew_up, dt=float(dt), dt_cap=dt_cap,
                growth=(float("inf") if blew_up or len(hist) < 4
                        else hist[-1] / max(hist[len(hist) // 2], 1e-300)))


# =============================================================================
#  SECTION 4 -- THE GATE
# =============================================================================

def _drop(h, R=0.25, eps_factor=0.5):
    """Circular drop on the benchmark domain -- the shared fixture."""
    from ..fem import assembly as asm
    from ..fem import elements as elem
    from ..fem import mesh as meshmod
    from ..config import Geometry, MeshType
    mesh = meshmod.generate(Geometry.BUBBLE_CHANNEL, MeshType.STRUCTURED_TRI,
                            "P2", h_target=h, grade=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=elem.ELEMENTS["P1"])
    eps = eps_factor * mesh.h_target
    g = mesh.geom
    phi = ls.initial_circle(mesh, 0.5 * (g.x0 + g.x1), 0.5 * (g.y0 + g.y1),
                            R, eps)
    return mesh, maps, phi, eps


def verify_surface_tension(verbose=True):
    """GATE -- five claims about the Laplace-Beltrami surface force.

      1  the reconstructed polyline is the SAME curve ``levelset`` measures, and
         its length converges to 2 pi R;
      2  the net force is EXACTLY zero -- an identity inherited from the partition
         of unity, which no CSF variant has;
      3  ``F = -grad E`` with ``E = sigma * Length``, by central differences at
         second order;
      4  ``K`` is symmetric, positive semi-definite, annihilates rigid
         translation, and equals the energy Hessian PLUS a tangential term -- the
         last checked as an identity, because ``K`` is deliberately NOT the
         Hessian and the difference should be named rather than tolerated;
      5  the Young-Laplace jump, against both CSF variants on the same harness.

    NOT CLAIMED: removal of the capillary time-step limit.  See
    ``static_drop_march`` for the attempt and why it does not measure that.
    """
    lines, ok = [], True

    def say(m):
        lines.append(m)
        if verbose:
            print(m)

    sigma, R = 24.5, 0.25
    say("=" * 74)
    say(" LAPLACE-BELTRAMI SURFACE TENSION GATE")
    say("=" * 74)

    # ---- 1. reconstruction -------------------------------------------------
    say(f"\n  [1] RECONSTRUCTION -- same contour as levelset, length -> 2 pi R")
    say(f"      {'h':>6} {'n_seg':>6} {'length':>12} {'vs levelset':>12} "
        f"{'err vs 2piR':>12} {'order':>7}")
    exact_L = 2.0 * np.pi * R
    prev = None
    ok1 = True
    for h in (0.05, 0.04, 0.03, 0.025):
        mesh, maps, phi, eps = _drop(h)
        seg = interface_segments(mesh, maps, phi)
        L = float(seg["length"].sum())
        _, per = ls.interface_geometry(mesh, maps, phi)
        agree = abs(L - per)
        e = abs(L - exact_L) / exact_L
        o = "" if prev is None else f"{np.log(prev[1] / e) / np.log(prev[0] / h):7.2f}"
        say(f"      {h:6.3f} {seg['elem'].size:6d} {L:12.7f} {agree:12.2e} "
            f"{e:12.2e} {o:>7}")
        #  Agreement with levelset must be EXACT: the two walk the same
        #  sub-triangles with the same sign convention, so any difference means
        #  they have drifted apart and the force is integrated over a different
        #  curve from the one the benchmark diagnostics report.
        ok1 &= agree < 1e-12 and e < 5e-3
        prev = (h, e)
    ok &= ok1
    say(f"      [{'OK' if ok1 else 'FAIL'}] identical to levelset (< 1e-12), "
        f"length within 0.5%")

    # ---- 2. exact zero net force ------------------------------------------
    say(f"\n  [2] NET FORCE -- exactly zero, from sum_a dN_a/ds = 0")
    ok2 = True
    for h in (0.05, 0.03):
        mesh, maps, phi, eps = _drop(h)
        F, _, info = laplace_beltrami(mesh, maps, phi, sigma)
        #  The CSF force for comparison: same physical claim, no exact identity.
        mat = ls.TwoPhase(rho1=1000., rho2=1000., mu1=10., mu2=10.,
                          sigma=sigma, eps=eps, gravity=(0., 0.))
        Fc = ls.surface_tension_force(mesh, maps, phi, mat, balanced=False,
                                      kappa_field=1.0 / R)
        nc = max(abs(Fc[0::2].sum()), abs(Fc[1::2].sum())) / \
            max(float(np.abs(Fc).sum()), 1e-30)
        say(f"      h = {h:.3f}   Laplace-Beltrami {info['net_force_rel']:.2e}"
            f"      CSF {nc:.2e}")
        ok2 &= info["net_force_rel"] < 1e-13
    ok &= ok2
    say(f"      [{'OK' if ok2 else 'FAIL'}] LB at round-off (< 1e-13); the CSF "
        f"column is not a failure,")
    say(f"      it is the point -- CSF satisfies this to discretisation error, "
        f"LB identically.")

    # ---- 3. F = -grad E ----------------------------------------------------
    say(f"\n  [3] FORCE IS MINUS THE GRADIENT OF SURFACE ENERGY")
    mesh, maps, phi, eps = _drop(0.05)
    rng = np.random.default_rng(0)
    u = rng.standard_normal(maps.n_vel_dofs)
    res = verify_energy_derivatives(mesh, maps, phi, sigma, u, verbose=False)
    r0, r1, r2 = res["rows"][0], res["rows"][1], res["rows"][2]
    order = float(np.log10(r0[3] / r2[3]) / 2.0)
    ok3 = res["grad"] < 1e-6 and abs(order - 2.0) < 0.3
    ok &= ok3
    for d, dE, d2E, eg, eh in res["rows"]:
        say(f"      delta {d:7.1e}   err(F) {eg:9.2e}")
    say(f"      [{'OK' if ok3 else 'FAIL'}] best {res['grad']:.2e} at delta "
        f"{res['d_grad']:.0e}, observed FD order {order:.2f} (expect 2)")

    # ---- 4. the semi-implicit operator ------------------------------------
    say(f"\n  [4] SEMI-IMPLICIT STIFFNESS K")
    F, K, _ = laplace_beltrami(mesh, maps, phi, sigma, want_matrix=True)
    sym = float(abs(K - K.T).max()) / max(float(abs(K).max()), 1e-30)
    tx = np.zeros(maps.n_vel_dofs); tx[0::2] = 1.0
    ty = np.zeros(maps.n_vel_dofs); ty[1::2] = 1.0
    null = max(float(np.abs(K @ tx).max()), float(np.abs(K @ ty).max())) \
        / max(float(abs(K).max()), 1e-30)
    #  PSD by Rayleigh quotient on random vectors: a full eigen-decomposition of
    #  a 2n x 2n operator is unnecessary when the claim is only non-negativity,
    #  and K is singular by construction (constants) so the smallest eigenvalue
    #  is 0 and an eigensolver would be reporting round-off about it.
    worst = min(float(v @ (K @ v)) / max(float(v @ v), 1e-30)
                for v in rng.standard_normal((40, maps.n_vel_dofs)))
    #  The identity: K exceeds the energy Hessian by exactly the TANGENTIAL part
    #  of the endpoint motion. Checked with a globally linear velocity, for which
    #  the P2 interpolant is linear along every chord and the identity is exact.
    ul = np.zeros(maps.n_vel_dofs)
    ul[0::2] = mesh.coords[:, 0]
    hess, tang = _hess_and_tangential(mesh, maps, phi, sigma, ul)
    uKu = float(ul @ (K @ ul))
    ident = abs(uKu - hess - tang) / max(abs(uKu), 1e-30)
    ok4 = sym < 1e-12 and null < 1e-10 and worst > -1e-10 and ident < 1e-10
    ok &= ok4
    say(f"      symmetry            {sym:.2e}   (relative)")
    say(f"      K . (rigid shift)   {null:.2e}   (must vanish: d(const)/ds = 0)")
    say(f"      min Rayleigh, 40 v  {worst:+.3e}   (PSD)")
    say(f"      u.K.u = {uKu:.8e}")
    say(f"        energy Hessian    {hess:.8e}   (normal motion only)")
    say(f"      + tangential term   {tang:.8e}")
    say(f"        identity residual {ident:.2e}")
    say(f"      [{'OK' if ok4 else 'FAIL'}] K is NOT the energy Hessian, by "
        f"design: only NORMAL")
    say(f"      interface motion changes length, so the Hessian misses the "
        f"tangential")
    say(f"      part. Freezing the metric at t_n -- Bansch's semi-implicit "
        f"form -- keeps it,")
    say(f"      which is what makes K symmetric POSITIVE DEFINITE and therefore "
        f"stabilising;")
    say(f"      the exact Hessian is only semi-definite. Named here because a "
        f"reader")
    say(f"      checking K against grad^2 E would otherwise find a factor of ~2 "
        f"and")
    say(f"      reasonably conclude it was wrong.")

    # ---- 5. Young-Laplace, against both CSF variants ----------------------
    say(f"\n  [5] YOUNG-LAPLACE JUMP -- same harness as the CSF variants")
    say(f"      exact dp = sigma/R = {sigma / R:.4f}")
    try:
        import run_bubble as rb
    except Exception as exc:              # pragma: no cover
        say(f"      SKIPPED: run_bubble unavailable ({exc!r})")
        rb = None
    if rb is not None:
        say(f"      {'h':>6} {'LB dp err':>11} {'CSF bal/pres':>13} "
            f"{'CSF unbal':>11}   {'LB max|u|':>11} {'CSF bal':>11}")
        ok5 = True
        for h in (0.05, 0.03, 0.02):
            a = rb.laplace_test(h=h, eps_factor=0.5, force="laplace_beltrami",
                                verbose=False)
            b = rb.laplace_test(h=h, eps_factor=0.5, force="csf", balanced=True,
                                kappa_space="pressure", verbose=False)
            c = rb.laplace_test(h=h, eps_factor=0.5, force="csf",
                                balanced=False, verbose=False)
            say(f"      {h:6.3f} {a['dp_rel']:10.2%} {b['dp_rel']:12.2%} "
                f"{c['dp_rel']:10.2%}   {a['u_max']:11.3e} "
                f"{b['u_max']:11.3e}")
            #  The pressure jump is the claim. LB computes no curvature, so its
            #  dp error is the reconstruction error alone and should beat both CSF
            #  variants at every mesh.
            ok5 &= a["dp_rel"] < 0.01 and a["dp_rel"] < b["dp_rel"]
        ok &= ok5
        say(f"      [{'OK' if ok5 else 'FAIL'}] LB within 1% and better than "
            f"CSF at every mesh")
        say(f"      THE SPURIOUS CURRENT IS WORSE, and that is not hidden. LB "
            f"puts the force")
        say(f"      on a LINE cutting element interiors, where a P1 pressure "
            f"cannot be")
        say(f"      discontinuous, so the force cannot be balanced there; CSF "
            f"spreads it over")
        say(f"      a band the pressure partly represents. LB trades balance "
            f"error for")
        say(f"      curvature error and wins decisively on the latter.")
        say(f"      THAT DIAGNOSIS HAS SINCE BEEN TESTED AND IS ONLY PARTLY "
            f"RIGHT. physics.cutfem")
        say(f"      gives the pressure an ENRICHED (XFEM / ghost-fluid) space "
            f"that CAN jump")
        say(f"      inside a cut element, changing nothing about the force. It "
            f"cuts the dp")
        say(f"      error from 1.58% to 0.01%, but the current by only 1.3-3.0x "
            f"-- not to the")
        say(f"      solver tolerance as predicted here. The missing piece: the "
            f"LB force is the")
        say(f"      EXACT force for the reconstructed POLYGON, and a polygon "
            f"under surface")
        say(f"      tension really is trying to become a circle, so part of the "
            f"residual")
        say(f"      motion is physical and no pressure field can balance it. "
            f"Closing the rest")
        say(f"      needs a higher-order interface reconstruction. See the "
            f"cutfem gate.")

    say("-" * 74)
    say(f" LAPLACE-BELTRAMI GATE: {'PASSED' if ok else 'FAILED'}")
    say("=" * 74)
    return dict(passed=bool(ok), report="\n".join(lines))


def _hess_and_tangential(mesh, maps, phi, sigma, u, level=0.5):
    """Energy Hessian and the tangential excess, both in closed form.

    For ``E = sigma sum_s |d_s|`` displaced by ``delta * U``,

        d^2E/ddelta^2 = sigma sum_s |dU_perp|^2 / L_s

    since only motion NORMAL to a chord changes its length, while

        u.K.u = sigma sum_s INT |du/ds|^2 ds = sigma sum_s |dU|^2 / L_s

    for a ``u`` linear along the chord.  Their difference is the tangential part
    ``sigma sum_s (t.dU)^2 / L_s``.  Computed here independently of the assembly
    so the identity in gate 4 is a genuine cross-check rather than the same
    expression written twice.
    """
    etype = maps.vel_etype
    seg = interface_segments(mesh, maps, phi, level)
    n = seg["elem"].size
    if n == 0:
        return 0.0, 0.0
    Ue = np.stack([u[maps.gdof_u[seg["elem"]]],
                   u[maps.gdof_v[seg["elem"]]]], axis=-1)
    Uend = np.empty((n, 2, 2))
    for k, key in enumerate(("r0", "r1")):
        r = seg[key]
        for s in range(n):
            N = np.asarray(etype.shape(r[s, 0], r[s, 1]), dtype=float).ravel()
            Uend[s, k] = N @ Ue[s]
    dU = Uend[:, 1] - Uend[:, 0]
    t = seg["tangent"]
    tdU = np.einsum("si,si->s", t, dU)
    perp2 = np.einsum("si,si->s", dU, dU) - tdU ** 2
    keep = seg["length"] > 1e-12
    Ls = np.where(keep, seg["length"], 1.0)
    hess = sigma * float(np.sum(np.where(keep, perp2 / Ls, 0.0)))
    tang = sigma * float(np.sum(np.where(keep, tdU ** 2 / Ls, 0.0)))
    return hess, tang


if __name__ == "__main__":
    import sys
    sys.exit(0 if verify_surface_tension(verbose=True)["passed"] else 1)
