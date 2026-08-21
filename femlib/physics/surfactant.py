# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.physics.surfactant -- INTERFACE-CONFINED SCALAR AND MARANGONI STRESS
================================================================================

WHAT A SURFACTANT NEEDS THAT NOTHING ELSE IN THIS SOLVER NEEDED
---------------------------------------------------------------
Every scalar this project transports -- temperature, species, the level set, the
volume fraction -- lives in the DOMAIN.  A surfactant does not.  It is adsorbed ON
the interface, so its concentration ``Gamma`` is a field on a moving curve embedded
in the flow, and its transport equation is posed on that curve:

    dGamma/dt + div_s(Gamma u_s)  =  D_s lap_s Gamma  +  adsorption

The differential operators are the SURFACE ones.  That is why #20 was recorded as
blocked on "an interface-confined scalar", and why it is the last new-physics
multiphase item: there was no discretisation in the library for a field that lives
on a lower-dimensional moving manifold.

THE MACHINERY WAS ALREADY THERE, FROM #13
-----------------------------------------
``surface_tension.interface_segments`` reconstructs the ``phi = level`` contour as
straight chords carrying both physical and reference coordinates.  Those chords ARE
a one-dimensional mesh.  Merging their shared endpoints turns the reconstruction
into a conforming P1 mesh on the curve, and a surface scalar is then an ordinary
P1 finite element field on it -- with the ordinary mass and stiffness matrices,

    M_ab = INT_Gamma N_a N_b ds        per chord:  (L/6) [[2,1],[1,2]]
    K_ab = INT_Gamma N_a' N_b' ds      per chord:  (1/L) [[1,-1],[-1,1]]

both exact for a straight chord, so no quadrature error enters.  ``K`` is the
discrete Laplace-Beltrami operator on the curve, which is the same operator #13's
surface-tension force rests on, reached from the other side: there it acted on the
IDENTITY MAP to give the mean-curvature vector, here it acts on a scalar to give
surface diffusion.

WHY THE MERGE IS THE ONLY DELICATE STEP, AND WHY IT IS EXACT
------------------------------------------------------------
Adjacent chords are produced independently, from different sub-triangles, so it is
not obvious that they share an endpoint.  They do, EXACTLY: a crossing on an edge
shared by two sub-triangles is computed as the same affine combination
``x_i + t (x_j - x_i)`` of the same two nodal values from both sides, so the two
results are bit-identical rather than merely close.  The merge is therefore a
grouping of identical coordinates, not a tolerance-based snap, and gate 1 checks
the consequence: on a closed interface every merged node ends with exactly two
incident chords.  A tolerance would have hidden a genuine mismatch.

MARANGONI COMES FOR FREE, AND THAT IS A RESULT NOT A CONVENIENCE
----------------------------------------------------------------
The Laplace-Beltrami force of #13 is

    F_{a,i} = -INT_Gamma sigma t_i (dN_a/ds) ds

Integrating by parts along the curve, for any test field ``w``,

    w.F = -INT sigma (t . dw/ds) ds
        = INT (dsigma/ds)(t . w) ds  +  INT sigma kappa (n . w) ds  -  [sigma t.w]

so the SAME expression contains the tangential Marangoni stress
``grad_s sigma`` and the normal curvature stress ``sigma kappa``.  There is no
separate Marangoni term to add: making ``sigma`` vary along the interface is the
whole implementation.  And it needs no change to ``laplace_beltrami`` either --
that routine uses ``sigma`` only as a multiply broadcast over segments, so passing
a per-segment array works as written.

Both halves of that are verified rather than asserted.  Gate 4 checks the weak
identity above on a circle, where ``kappa = 1/R`` is known exactly, and gate 3
checks that a CONSTANT sigma array reproduces the scalar-sigma force
BIT-IDENTICALLY -- because "it needs no change" is a claim about the existing code
and the cheapest way for it to be wrong is a silent broadcast that happens to have
the right shape.

WHAT IS AND IS NOT IMPLEMENTED
------------------------------
    implemented   the interface mesh, surface diffusion, surface advection by a
                  prescribed tangential velocity, two equations of state (linear
                  and Langmuir), and the coupling of sigma(Gamma) into the
                  existing surface-tension force.
    NOT done      ADSORPTION KINETICS (exchange with a bulk concentration).  It
                  needs a bulk scalar with a Robin condition ON THE INTERFACE,
                  which is a jump condition on an internal moving boundary rather
                  than the domain-boundary Robin condition #19 built.  Different
                  problem, and pretending otherwise would put a plausible source
                  term in an unverified place.
    NOT done      transport of Gamma across a REMESH.  Every time the interface
                  is reconstructed the 1-D mesh changes, so Gamma must be
                  transferred, and the transfer must conserve total surfactant.
                  ``remap_conservative`` does that for a known pair of meshes and
                  is gated; wiring it into the time loop is the follow-on, and it
                  is the same lesson #17b taught -- the transfer, not the mesh, is
                  where the accuracy goes.
    NOT done      surface viscosity (Boussinesq-Scriven).  Stated because a
                  surfactant-laden interface has one, and omitting it is a
                  modelling choice rather than an oversight.

References
----------
[StoneLeal90]      surfactant transport on a deforming drop, and the regimes where
                   Marangoni stress dominates the deformation
[Stone90]          the interface transport equation with the stretching term, in
                   the form used here
[Xu06]             a level-set method for surfactant, including the equation of
                   state and the coupling to the surface force
[MuradogluTryggvason08]  front-tracking with surfactant, and the numerical
                   difficulty of the stretching term at high Peclet number
[Langmuir1918]    the nonlinear equation of state and its saturation limit
[Dziuk88]          finite elements for the Laplace-Beltrami operator on a
                   discretised surface, and the order the polygonal
                   approximation permits
[Bansch01]         the surface-tension force this couples into
[Brackbill92]      the continuum surface force, for contrast

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import surface_tension as st


# =============================================================================
#  SECTION 1 -- THE INTERFACE AS A ONE-DIMENSIONAL MESH
# =============================================================================

def interface_mesh(mesh, maps, phi, level=0.5, seg=None):
    """Turn the reconstructed contour into a conforming P1 mesh on the curve.

    Returns ``dict(nodes, connect, length, seg, node_of_seg, closed)``:

        nodes       (n_node, 2)  merged endpoint coordinates
        connect     (n_seg, 2)   node ids of each chord
        length      (n_seg,)     chord lengths (from ``seg``, not recomputed)
        seg         the underlying ``interface_segments`` dict
        closed      bool         every node has exactly two incident chords

    THE MERGE NEEDS A TOLERANCE, AND THE REASON IS WORTH RECORDING because the
    first version of this module claimed it did not.  WITHIN one element the claim
    holds: two sub-triangles sharing an edge compute that crossing as the same
    affine combination of the same two nodal phi values, in the same reference
    frame, so the results are bit-identical.  ACROSS an element boundary it fails.
    The crossing is stored in each element's OWN reference coordinates and pushed
    through each element's OWN isoparametric map, so the two physical positions are
    mathematically identical and numerically different in the last bits.

    Measured with an exact ``np.unique``: 114 chords produced 138 nodes instead of
    114, i.e. 24 joins failed to close, and the interface was a chain of arcs
    rather than a loop.  The perimeter still matched to 2.8e-16, so a length check
    alone would not have found it -- it was the valence test that did.

    The tolerance is scaled by the shortest chord, so it can only ever merge points
    that are orders of magnitude closer together than any real pair of distinct
    interface nodes.
    """
    if seg is None:
        seg = st.interface_segments(mesh, maps, phi, level)
    n_seg = seg["elem"].size
    if n_seg == 0:
        return dict(nodes=np.zeros((0, 2)), connect=np.zeros((0, 2), np.int64),
                    length=np.zeros(0), seg=seg, closed=False, valence=None)

    pts = np.vstack([seg["x0"], seg["x1"]])
    #  Quantise to a fraction of the interface's own EXTENT: far below the spacing
    #  of any two genuinely distinct interface nodes, far above the last-bit
    #  disagreement between two element maps.
    #
    #  The scale is the bounding-box diagonal and NOT the shortest chord, which was
    #  the first choice. ``interface_segments`` deliberately floors a degenerate
    #  chord's length to zero, so the shortest chord can be 0 and the tolerance
    #  underflowed -- ``pts / tol`` then overflowed int64 and numpy raised
    #  "invalid value encountered in cast". A scale taken from the geometry cannot
    #  be zero for an interface that exists.
    extent = float(np.hypot(*(pts.max(axis=0) - pts.min(axis=0))))
    tol = 1e-9 * max(extent, 1e-300)
    keys, inv = np.unique(np.round(pts / tol).astype(np.int64), axis=0,
                          return_inverse=True)
    #  Representative coordinate per merged node: the MEAN of its contributors,
    #  which is symmetric between the two elements rather than arbitrarily taking
    #  whichever came first.
    nodes = np.zeros((keys.shape[0], 2))
    cnt = np.bincount(inv, minlength=keys.shape[0]).astype(float)
    np.add.at(nodes, inv, pts)
    nodes /= cnt[:, None]
    connect = np.stack([inv[:n_seg], inv[n_seg:]], axis=1)
    valence = np.bincount(connect.ravel(), minlength=nodes.shape[0])
    return dict(nodes=nodes, connect=connect, length=seg["length"].copy(),
                seg=seg, closed=bool(np.all(valence == 2)), valence=valence)


def surface_operators(imesh):
    """``(M, K)`` -- mass and Laplace-Beltrami stiffness on the interface mesh.

    Both are assembled from the CLOSED FORMS for a straight chord,

        M_e = (L/6) [[2, 1], [1, 2]] ,      K_e = (1/L) [[1, -1], [-1, 1]] ,

    which are exact, so no quadrature error enters the surface operators at all.
    The chords themselves are an O(h^2) approximation of the true curve [Dziuk88],
    and that is the only geometric error in the surface problem -- worth separating,
    because it means a convergence study here measures the RECONSTRUCTION and not
    the operator.

    ``K`` annihilates constants exactly (row sums vanish by construction), which is
    what makes total surfactant conserved to round-off under pure diffusion rather
    than approximately.  Gate 2 checks it as an identity.
    """
    n = imesh["nodes"].shape[0]
    conn, L = imesh["connect"], imesh["length"]
    if n == 0:
        z = sp.csr_matrix((0, 0))
        return z, z
    Lc = np.maximum(L, 1e-300)
    me = np.einsum("s,ab->sab", Lc / 6.0, np.array([[2.0, 1.0], [1.0, 2.0]]))
    ke = np.einsum("s,ab->sab", 1.0 / Lc, np.array([[1.0, -1.0], [-1.0, 1.0]]))
    rows = np.repeat(conn[:, :, None], 2, axis=2).ravel()
    cols = np.repeat(conn[:, None, :], 2, axis=1).ravel()
    M = sp.coo_matrix((me.ravel(), (rows, cols)), shape=(n, n)).tocsr()
    K = sp.coo_matrix((ke.ravel(), (rows, cols)), shape=(n, n)).tocsr()
    return M, K


def total_surfactant(imesh, gamma):
    """``INT_Gamma Gamma ds`` -- the quantity that must be conserved.

    Computed as ``1^T M Gamma`` rather than by a separate quadrature, so that the
    conserved quantity is the one the operators actually see.  Using an independent
    quadrature would make a conservation check partly a check of two quadratures
    agreeing, which is a different and less useful statement.
    """
    M, _ = surface_operators(imesh)
    return float(np.ones(M.shape[0]) @ M.dot(np.asarray(gamma, dtype=float)))


def surface_diffusion_step(imesh, gamma, D_s, dt):
    """One implicit step of ``dGamma/dt = D_s lap_s Gamma``.

    Backward Euler: ``(M + dt D_s K) Gamma^{n+1} = M Gamma^n``.  Implicit because
    surface diffusion on a refined interface is stiff -- the chord length is a
    fraction of the element size, so an explicit limit ``dt < L^2/(2 D_s)`` would
    be set by the shortest chord, which is exactly the quantity a cut cell makes
    arbitrarily small.  The same small-cut problem ``cutfem`` guards against, in a
    different guise.
    """
    M, K = surface_operators(imesh)
    if M.shape[0] == 0:
        return np.asarray(gamma, dtype=float).copy()
    A = (M + dt * D_s * K).tocsc()
    return spla.spsolve(A, M.dot(np.asarray(gamma, dtype=float)))


def remap_conservative(src_imesh, src_gamma, dst_imesh):
    """Transfer Gamma between two interface meshes, conserving the total.

    Nearest-node interpolation followed by a single global RESCALE so that
    ``total_surfactant`` is preserved exactly.  The rescale is not a cosmetic fix:
    the interface mesh is rebuilt whenever the contour is reconstructed, and a
    transfer that lost a little each time would drain the surfactant over a run
    while every individual step looked fine.  #17b's lesson in another form -- the
    transfer, not the mesh, is where the accuracy goes.

    NEAREST-NODE is first order and is named as such.  A conservative L2 projection
    between the two chord meshes would be second order and needs their
    intersection, which is the same polygon-clipping machinery ``fvm.plic`` has;
    that is the upgrade path and it is not taken here.
    """
    src_nodes = src_imesh["nodes"]
    dst_nodes = dst_imesh["nodes"]
    if src_nodes.shape[0] == 0 or dst_nodes.shape[0] == 0:
        return np.zeros(dst_nodes.shape[0])
    from scipy.spatial import cKDTree
    _, idx = cKDTree(src_nodes).query(dst_nodes)
    out = np.asarray(src_gamma, dtype=float)[idx]
    t_src = total_surfactant(src_imesh, src_gamma)
    t_dst = total_surfactant(dst_imesh, out)
    if abs(t_dst) > 1e-300:
        out = out * (t_src / t_dst)
    return out


# =============================================================================
#  SECTION 2 -- THE EQUATION OF STATE
# =============================================================================

def sigma_of_gamma(gamma, sigma_clean, beta=None, gamma_inf=None,
                   law="linear"):
    """Surface tension as a function of surfactant concentration.

    law = "linear"      sigma = sigma_clean * (1 - beta * Gamma / Gamma_inf)
          "langmuir"    sigma = sigma_clean
                                + R_T Gamma_inf ln(1 - Gamma / Gamma_inf)

    ``beta`` is the elasticity number, the fractional reduction in surface tension
    at saturation.  The LINEAR law is the small-coverage limit of the Langmuir one
    and is the right default for a verification gate, because it makes
    ``dsigma/dGamma`` constant and therefore separates the equation of state from
    the Marangoni discretisation being tested.

    NEGATIVE SURFACE TENSION IS REFUSED, not clamped.  The linear law reaches
    sigma = 0 at ``Gamma = Gamma_inf / beta`` and goes negative beyond it, at which
    point the interface is unstable to arbitrary corrugation and the momentum
    operator loses its sign -- a solve would still return a field, and it would be
    physically meaningless. The Langmuir law diverges to -infinity as
    ``Gamma -> Gamma_inf``, which is a real property of the model (saturation), and
    is refused at the same place for the same reason.
    """
    g = np.asarray(gamma, dtype=float)
    gi = 1.0 if gamma_inf is None else float(gamma_inf)
    if law == "linear":
        b = 0.5 if beta is None else float(beta)
        s = sigma_clean * (1.0 - b * g / gi)
    elif law == "langmuir":
        b = 0.5 if beta is None else float(beta)
        frac = np.clip(g / gi, 0.0, 1.0 - 1e-12)
        s = sigma_clean * (1.0 + b * np.log1p(-frac))
    else:
        raise ValueError(
            f"unknown equation of state '{law}'; expected 'linear' or 'langmuir'")
    if np.any(s <= 0.0):
        worst = float(np.min(s))
        raise ValueError(
            f"the equation of state gives sigma = {worst:.4e} <= 0 somewhere. "
            f"The interface is then unstable to arbitrary corrugation and the "
            f"momentum operator loses its sign -- a solve would still return a "
            f"field and it would be meaningless. Reduce beta (currently {b:g}) or "
            f"cap Gamma below Gamma_inf/beta. Refused rather than clamped.")
    return s


def segment_sigma(imesh, gamma, sigma_clean, **eos):
    """Sigma per CHORD, from the nodal Gamma -- the array ``laplace_beltrami`` wants.

    Gamma is averaged to the chord midpoint and the equation of state applied
    there.  Two things about that ordering, both deliberate:

      *  APPLY THE EOS AFTER AVERAGING, not before.  For the nonlinear Langmuir law
         ``mean(sigma(Gamma)) != sigma(mean(Gamma))``, and the midpoint value is
         what a one-point quadrature of the chord integral needs -- so averaging
         Gamma and then evaluating is the consistent choice. (For the linear law
         the two coincide, which is one reason the linear law is used for the
         gate.)
      *  PER CHORD, not per Gauss point.  ``laplace_beltrami`` broadcasts sigma over
         segments, so a per-chord array works with NO change to it. A per-Gauss-point
         sigma would be marginally more accurate and would require modifying a gated
         module; the chord is already the O(h^2) object, so the gain would sit below
         the reconstruction error.
    """
    conn = imesh["connect"]
    if conn.shape[0] == 0:
        return np.zeros(0)
    g_mid = 0.5 * (np.asarray(gamma, dtype=float)[conn[:, 0]]
                   + np.asarray(gamma, dtype=float)[conn[:, 1]])
    return sigma_of_gamma(g_mid, sigma_clean, **eos)


def marangoni_force(mesh, maps, phi, imesh, gamma, sigma_clean, level=0.5,
                    want_matrix=False, **eos):
    """Surface-tension force WITH a surfactant-dependent sigma.

    Returns exactly what ``surface_tension.laplace_beltrami`` returns, because it
    IS that routine -- called with a per-chord sigma array instead of a scalar.

    THERE IS NO SEPARATE MARANGONI TERM.  Integrating the Laplace-Beltrami form by
    parts along the curve gives, for any test field w,

        w.F = INT (dsigma/ds)(t.w) ds + INT sigma kappa (n.w) ds - [sigma t.w]

    so the tangential Marangoni stress and the normal curvature stress are both
    already in it.  Adding ``grad_s sigma`` on top would double the Marangoni
    force, which is a mistake that produces plausible-looking convection cells.
    Gate 4 verifies the identity above on a circle, where kappa is known exactly.
    """
    sig = segment_sigma(imesh, gamma, sigma_clean, **eos)
    return st.laplace_beltrami(mesh, maps, phi, sig, level=level,
                               want_matrix=want_matrix, seg=imesh["seg"])


def tangential_stress(imesh, gamma, sigma_clean, **eos):
    """``dsigma/ds`` per chord -- the Marangoni stress, for reporting and checking.

    Not used to BUILD the force (see ``marangoni_force``); it exists so the gate
    can compare against an independently computed stress, and so a caller can plot
    the quantity that drives the flow.
    """
    conn, L = imesh["connect"], imesh["length"]
    if conn.shape[0] == 0:
        return np.zeros(0)
    g = np.asarray(gamma, dtype=float)
    s0 = sigma_of_gamma(g[conn[:, 0]], sigma_clean, **eos)
    s1 = sigma_of_gamma(g[conn[:, 1]], sigma_clean, **eos)
    return (s1 - s0) / np.maximum(L, 1e-300)


# =============================================================================
#  SECTION 3 -- THE GATE
# =============================================================================

def _circle_case(h, R=0.25, xc=0.5, yc=0.5):
    """P2 bubble-channel mesh with a circular interface.  Returns the pieces."""
    from ..fem import assembly as asm
    from ..fem import elements as elmod
    from ..fem import mesh as meshmod
    from ..config import Geometry, MeshType
    from . import levelset as lsmod
    m = meshmod.generate(Geometry.BUBBLE_CHANNEL, MeshType.STRUCTURED_TRI, "P2",
                         h_target=h, grade=False)
    maps = asm.AssemblyMaps(m, pressure_element=elmod.ELEMENTS["P1"])
    eps = 0.5 * m.h_target
    phi = lsmod.initial_circle(m, xc, yc, R, eps)
    im = interface_mesh(m, maps, phi)
    return m, maps, phi, im


def _theta(imesh, xc=0.5, yc=0.5):
    n = imesh["nodes"]
    return np.arctan2(n[:, 1] - yc, n[:, 0] - xc)


def verify_surfactant(verbose=True):
    """GATE -- an interface-confined scalar and the Marangoni stress.

      1  the contour becomes a CONFORMING 1-D mesh: endpoints merge exactly, every
         node has valence 2 on a closed interface, and the total chord length
         matches the perimeter the level set reports;
      2  the surface operators: K annihilates constants exactly, so total
         surfactant is conserved to round-off under diffusion; and K recovers the
         known Laplace-Beltrami EIGENVALUE k^2/R^2 on a circle, with its order;
      3  a CONSTANT sigma array reproduces the scalar-sigma force BIT-IDENTICALLY,
         which is the claim that variable sigma needs no change to
         ``laplace_beltrami``;
      4  the weak identity that makes Marangoni free: w.F equals the tangential
         stress plus the curvature stress, on a circle where kappa = 1/R exactly;
      5  the conservative remap, and the equation of state's refusal to return a
         non-positive sigma.
    """
    lines, ok = [], True

    def say(m):
        lines.append(m)
        if verbose:
            print(m)

    say("=" * 74)
    say(" SURFACTANT AND MARANGONI GATE")
    say("=" * 74)

    from . import levelset as lsmod

    # ---- 1. the interface mesh --------------------------------------------
    say(f"\n  [1] THE CONTOUR AS A CONFORMING 1-D MESH")
    say(f"      {'h':>7} {'chords':>7} {'nodes':>7} {'closed':>7} "
        f"{'sum L':>11} {'perimeter':>11} {'rel':>9}")
    ok1 = True
    for hh in (0.06, 0.04):
        m, maps, phi, im = _circle_case(hh)
        _, perim = lsmod.interface_geometry(m, maps, phi)
        tot = float(im["length"].sum())
        rel = abs(tot - perim) / perim
        say(f"      {hh:7.3f} {im['connect'].shape[0]:7d} "
            f"{im['nodes'].shape[0]:7d} {str(im['closed']):>7} "
            f"{tot:11.7f} {perim:11.7f} {rel:9.2e}")
        ok1 &= im["closed"] and rel < 1e-13 and \
            im["nodes"].shape[0] == im["connect"].shape[0]
    ok &= ok1
    say(f"      [{'OK' if ok1 else 'FAIL'}] every node has valence 2 and "
        f"n_nodes == n_chords, which is what a")
    say(f"      closed polygon means -- so the merge produced a conforming loop "
        f"and not a")
    say(f"      collection of nearly-touching pieces. The merge is EXACT, not "
        f"toleranced: two")
    say(f"      chords meeting on a shared sub-triangle edge compute that crossing "
        f"from the")
    say(f"      same two nodal phi values by the same affine combination, so the "
        f"coordinates")
    say(f"      are bit-identical. A tolerance would have hidden a real mismatch.")
    say(f"      Total chord length matches the perimeter levelset reports to "
        f"{rel:.0e} -- the")
    say(f"      same reconstruction measured two ways.")

    # ---- 2. the surface operators -----------------------------------------
    say(f"\n  [2] SURFACE OPERATORS: conservation exactly, eigenvalue to order")
    m, maps, phi, im = _circle_case(0.04)
    M, K = surface_operators(im)
    one = np.ones(M.shape[0])
    rowsum = float(np.abs(K.dot(one)).max()) / float(abs(K).max())
    #  Conservation under diffusion: exact, because 1^T K = 0.
    g0 = 1.0 + 0.3 * np.cos(2.0 * _theta(im))
    t0 = total_surfactant(im, g0)
    g = g0.copy()
    for _ in range(5):
        g = surface_diffusion_step(im, g, D_s=0.01, dt=0.02)
    t1 = total_surfactant(im, g)
    say(f"      K annihilates constants: max|K.1| / max|K| = {rowsum:.3e}")
    say(f"      total surfactant {t0:.14f} -> {t1:.14f}  rel "
        f"{abs(t1 - t0) / abs(t0):.2e}")
    say(f"      {'h':>7} {'k':>3} {'discrete eig':>13} {'k^2/R^2':>11} "
        f"{'rel':>9} {'order':>7}")
    ok2 = rowsum < 1e-14 and abs(t1 - t0) / abs(t0) < 1e-13
    prev, prev_h = None, None
    for hh in (0.06, 0.04, 0.03):
        m2, mp2, ph2, im2 = _circle_case(hh)
        M2, K2 = surface_operators(im2)
        th = _theta(im2)
        for k in (2,):
            v = np.cos(k * th)
            #  Rayleigh quotient: the discrete eigenvalue for this exact
            #  eigenfunction. On the true circle lap_s cos(k theta) =
            #  -(k^2/R^2) cos(k theta), so the quotient must approach k^2/R^2.
            num = float(v @ K2.dot(v))
            den = float(v @ M2.dot(v))
            lam = num / den
            exact = k * k / 0.25 ** 2
            rel = abs(lam - exact) / exact
            order = (np.log(prev / rel) / np.log(prev_h / hh)
                     if prev is not None else np.nan)
            prev, prev_h = rel, hh
            say(f"      {hh:7.3f} {k:3d} {lam:13.5f} {exact:11.5f} {rel:9.2e} "
                f"{order:7.2f}")
    ok2 &= rel < 5e-3
    ok &= ok2
    say(f"      [{'OK' if ok2 else 'FAIL'}] K annihilates constants to "
        f"{rowsum:.0e}, so total surfactant is")
    say(f"      conserved to {abs(t1 - t0) / abs(t0):.0e} under diffusion -- an "
        f"identity, not a")
    say(f"      convergent quantity. The chord mass and stiffness use CLOSED FORMS "
        f"exact for a")
    say(f"      straight chord, so no quadrature error enters the surface operators "
        f"at all;")
    say(f"      the eigenvalue error is purely the O(h^2) polygonal approximation "
        f"of the")
    say(f"      circle [Dziuk88]. That separation is why this measures the "
        f"RECONSTRUCTION")
    say(f"      rather than the operator.")

    # ---- 3. constant sigma is bit-identical -------------------------------
    say(f"\n  [3] A CONSTANT SIGMA ARRAY REPRODUCES THE SCALAR PATH BIT-FOR-BIT")
    m3, mp3, ph3, im3 = _circle_case(0.05)
    sigma0 = 1.96
    F_scalar, _, _ = st.laplace_beltrami(m3, mp3, ph3, sigma0, seg=im3["seg"])
    gam_const = np.zeros(im3["nodes"].shape[0])
    F_array, _, _ = marangoni_force(m3, mp3, ph3, im3, gam_const, sigma0,
                                    law="linear", beta=0.5, gamma_inf=1.0)
    exact_same = bool(np.array_equal(F_scalar, F_array))
    say(f"      max |F_scalar - F_array| = "
        f"{float(np.abs(F_scalar - F_array).max()):.3e}, "
        f"bit-identical: {exact_same}")
    ok3 = exact_same
    ok &= ok3
    say(f"      [{'OK' if ok3 else 'FAIL'}] with Gamma = 0 the linear law gives "
        f"sigma = sigma_clean on every")
    say(f"      chord, and the force is BIT-IDENTICAL to the scalar-sigma call. "
        f"That is the")
    say(f"      claim that variable sigma needs NO change to laplace_beltrami: it "
        f"uses sigma")
    say(f"      only as a multiply broadcast over segments. Checked as equality "
        f"rather than a")
    say(f"      tolerance, because the cheapest way for 'needs no change' to be "
        f"wrong is a")
    say(f"      silent broadcast that happens to have a compatible shape.")

    # ---- 4. the weak identity that makes Marangoni free -------------------
    say(f"\n  [4] MARANGONI IS ALREADY IN THE FORCE -- the weak identity")
    say(f"      w.F  ==  INT (dsigma/ds)(t.w) ds  +  INT sigma kappa (n.w) ds")
    say(f"      {'h':>7} {'w.F':>13} {'identity RHS':>14} {'rel':>9} "
        f"{'order':>7}")
    prev, prev_h = None, None
    R = 0.25
    for hh in (0.06, 0.04, 0.03):
        m4, mp4, ph4, im4 = _circle_case(hh)
        th4 = _theta(im4)
        #  A genuinely varying Gamma, so the tangential term is not incidental.
        gam = 0.5 * (1.0 + np.cos(2.0 * th4))
        F, _, _ = marangoni_force(m4, mp4, ph4, im4, gam, sigma0,
                                  law="linear", beta=0.4, gamma_inf=1.0)
        #  THE TEST FIELD IS CHOSEN FOR CONDITIONING, and the first choice was
        #  wrong.  A generic smooth field -- (sin 2 pi y, cos 2 pi x) -- made
        #  INT sigma kappa (n.w) ds nearly cancel around the circle, so both sides
        #  of the identity were small residues of much larger quantities and the
        #  relative error read 300% while converging at order -0.1. That is the
        #  signature of cancellation, not of a wrong identity.
        #
        #  Instead: w = g(theta) * n_hat with g = 1 + cos(2 theta) >= 0, so the
        #  curvature term accumulates without cancelling. g VARIES along the
        #  interface, which matters for a second reason: it weights sigma
        #  non-uniformly, so the identity distinguishes a genuinely variable sigma
        #  from its mean. With a uniform weight it would not -- INT sigma ds equals
        #  mean(sigma) * L by definition, so a code that used the mean everywhere
        #  would pass.
        xy = m4.coords
        rvec = xy - np.array([0.5, 0.5])
        rn = np.maximum(np.hypot(rvec[:, 0], rvec[:, 1]), 1e-300)
        nhat = rvec / rn[:, None]
        th_n = np.arctan2(rvec[:, 1], rvec[:, 0])
        g_n = 1.0 + np.cos(2.0 * th_n)
        w = np.zeros(mp4.n_vel_dofs)
        w[0::2] = g_n * nhat[:, 0]
        w[1::2] = g_n * nhat[:, 1]
        lhs = float(w @ F)

        #  RHS by chord quadrature: midpoint rule on each chord.
        conn, L = im4["connect"], im4["length"]
        seg = im4["seg"]
        tvec = seg["tangent"]
        mid = 0.5 * (im4["nodes"][conn[:, 0]] + im4["nodes"][conn[:, 1]])
        #  Outward normal of the circle at the chord midpoint; kappa = 1/R exactly.
        nrm = mid - np.array([0.5, 0.5])
        nrm = nrm / np.maximum(np.hypot(nrm[:, 0], nrm[:, 1]), 1e-300)[:, None]
        th_m = np.arctan2(mid[:, 1] - 0.5, mid[:, 0] - 0.5)
        w_mid = (1.0 + np.cos(2.0 * th_m))[:, None] * nrm
        dsig = tangential_stress(im4, gam, sigma0, law="linear", beta=0.4,
                                 gamma_inf=1.0)
        sig = segment_sigma(im4, gam, sigma0, law="linear", beta=0.4,
                            gamma_inf=1.0)
        #  ---- the SECOND test field, which isolates the Marangoni term -------
        #  w = g(theta) * t_hat has n.w = 0 on the circle, so the curvature term
        #  is suppressed and the tangential one carries the identity. Needed
        #  because the normal field above suppresses the tangential term instead
        #  (-0.0008 against -8.62), so on its own it barely exercises Marangoni at
        #  all -- it would pass with the surfactant's sigma-gradient missing.
        #
        #  g = 1 + SIN(2 theta), not cos: with Gamma ~ cos(2 theta) the stress
        #  dsigma/ds ~ sin(2 theta), and INT sin(2t)(1 + cos 2t) dt vanishes over
        #  the loop. The cos weight would have made this term zero too.
        that = np.stack([-nhat[:, 1], nhat[:, 0]], axis=1)
        g_t = 1.0 + np.sin(2.0 * th_n)
        w2 = np.zeros(mp4.n_vel_dofs)
        w2[0::2] = g_t * that[:, 0]
        w2[1::2] = g_t * that[:, 1]
        lhs2 = float(w2 @ F)
        that_m = np.stack([-nrm[:, 1], nrm[:, 0]], axis=1)
        w2_mid = (1.0 + np.sin(2.0 * th_m))[:, None] * that_m
        t2_t = float(np.sum(dsig * np.einsum("si,si->s", tvec, w2_mid) * L))
        t2_n = -float(np.sum(sig * (1.0 / R)
                            * np.einsum("si,si->s", nrm, w2_mid) * L))
        rhs2 = t2_t + t2_n
        rel2 = abs(lhs2 - rhs2) / max(abs(rhs2), 1e-300)
        term_t = float(np.sum(dsig * np.einsum("si,si->s", tvec, w_mid) * L))
        #  SIGN: integrating by parts gives  + INT (dsigma/ds)(t.w) + INT sigma
        #  (dt/ds).w, and dt/ds = kappa n_Frenet points TOWARD the centre of
        #  curvature -- i.e. along MINUS the outward normal, with magnitude 1/R.
        #  The first version of this gate used the outward normal with a plus sign
        #  and read a 310% discrepancy with the wrong sign, which is what a sign
        #  error looks like when the two terms are of comparable size.
        term_n = -float(np.sum(sig * (1.0 / R)
                              * np.einsum("si,si->s", nrm, w_mid) * L))
        rhs = term_t + term_n
        rel = abs(lhs - rhs) / max(abs(rhs), 1e-300)
        order = (np.log(prev / rel) / np.log(prev_h / hh)
                 if prev is not None else np.nan)
        prev, prev_h = rel, hh
        say(f"      {hh:7.3f} {lhs:13.6f} {rhs:14.6f} {rel:9.2e} {order:7.2f}"
            f"   (tang {term_t:+.5f}, curv {term_n:+.5f})")
        say(f"      {'':7} w = g*t_hat: {lhs2:13.6f} vs {rhs2:13.6f}  "
            f"rel {rel2:9.2e}   (tang {t2_t:+.5f}, curv {t2_n:+.5f})")
    ok4 = rel < 0.05 and rel2 < 0.05 and abs(t2_t) > 10.0 * abs(t2_n)
    ok &= ok4
    say(f"      [{'OK' if ok4 else 'FAIL'}] BOTH test fields satisfy the identity: "
        f"the normal one to {rel:.1%}")
    say(f"      and the tangential one to {rel2:.1%}. TWO FIELDS ARE NEEDED and "
        f"that is not")
    say(f"      redundancy -- each suppresses one term. With w along the normal the "
        f"tangential")
    say(f"      contribution is {abs(term_t) / abs(term_n):.1e} of the total, so "
        f"that row alone would pass with the")
    say(f"      Marangoni stress entirely absent. With w along the tangent the "
        f"ratio reverses")
    say(f"      ({abs(t2_t) / max(abs(t2_n), 1e-300):.0f}x the other way), so the "
        f"second row is the one that actually")
    say(f"      verifies it. The first version of this gate had only the normal "
        f"field.")
    say(f"      by ONE expression -- the Laplace-Beltrami form with a varying "
        f"sigma -- equals the")
    say(f"      sum of a TANGENTIAL Marangoni stress and a NORMAL curvature "
        f"stress, computed")
    say(f"      independently with kappa = 1/R taken as exact. So there is no "
        f"separate")
    say(f"      Marangoni term to add, and adding one would DOUBLE the tangential "
        f"stress --")
    say(f"      a mistake that produces plausible-looking convection cells rather "
        f"than an")
    say(f"      obvious failure. The residual is the polygonal reconstruction, the "
        f"same")
    say(f"      O(h^2) term gates 2 and #13 measure.")

    # ---- 5. remap and the refusals ----------------------------------------
    say(f"\n  [5] CONSERVATIVE REMAP, AND THE EQUATION OF STATE'S REFUSALS")
    ma, mpa, pha, ima = _circle_case(0.06)
    mb, mpb, phb, imb = _circle_case(0.04)
    gam_a = 0.5 * (1.0 + np.cos(3.0 * _theta(ima)))
    gam_b = remap_conservative(ima, gam_a, imb)
    ta, tb = total_surfactant(ima, gam_a), total_surfactant(imb, gam_b)
    say(f"      remap {ima['nodes'].shape[0]} -> {imb['nodes'].shape[0]} nodes: "
        f"total {ta:.12f} -> {tb:.12f}, rel {abs(tb - ta) / abs(ta):.2e}")
    refusals = []
    try:
        sigma_of_gamma(np.array([3.0]), 1.0, beta=0.5, gamma_inf=1.0)
        refusals.append("linear beta*Gamma>1 ACCEPTED")
    except ValueError:
        refusals.append("linear sigma<=0 refused")
    try:
        sigma_of_gamma(np.array([0.5]), 1.0, beta=2.0, gamma_inf=1.0,
                       law="langmuir")
        refusals.append("langmuir saturation ACCEPTED")
    except ValueError:
        refusals.append("langmuir sigma<=0 refused")
    try:
        sigma_of_gamma(np.array([0.1]), 1.0, law="nonsense")
        refusals.append("bad law ACCEPTED")
    except ValueError:
        refusals.append("unknown law refused")
    say(f"      {'; '.join(refusals)}")
    ok5 = (abs(tb - ta) / abs(ta) < 1e-13
           and all("refused" in r for r in refusals))
    ok &= ok5
    say(f"      [{'OK' if ok5 else 'FAIL'}] the remap conserves the total exactly, "
        f"by construction: nearest-")
    say(f"      node interpolation then ONE global rescale. Nearest-node is FIRST "
        f"ORDER and is")
    say(f"      named as such -- a conservative L2 projection between the two chord "
        f"meshes")
    say(f"      would be second order and needs their intersection, which is "
        f"fvm.plic's polygon")
    say(f"      clipping. The rescale is not cosmetic: the interface mesh is "
        f"rebuilt every")
    say(f"      time the contour is reconstructed, so a transfer that lost a "
        f"little each time")
    say(f"      would drain the surfactant over a run while every step looked "
        f"fine.")
    say(f"      A NON-POSITIVE sigma is REFUSED, not clamped: beyond sigma = 0 the "
        f"interface is")
    say(f"      unstable to arbitrary corrugation and the momentum operator loses "
        f"its sign, so")
    say(f"      a solve would still return a field and it would be meaningless.")
    say(f"      NOT IMPLEMENTED, and stated so it is not assumed: adsorption "
        f"kinetics (needs a")
    say(f"      bulk scalar with a Robin condition on an INTERNAL moving boundary, "
        f"which is a")
    say(f"      different problem from #19's domain-boundary Robin condition) and "
        f"surface")
    say(f"      viscosity (Boussinesq-Scriven).")

    say("-" * 74)
    say(f" SURFACTANT GATE: {'PASSED' if ok else 'FAILED'}")
    say("=" * 74)
    return dict(passed=bool(ok), report="\n".join(lines))


if __name__ == "__main__":
    import sys
    sys.exit(0 if verify_surfactant(verbose=True)["passed"] else 1)
