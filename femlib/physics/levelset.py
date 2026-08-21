# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.physics.levelset -- CONSERVATIVE LEVEL-SET TWO-PHASE FLOW
================================================================================

WHAT THIS MODULE DOES
---------------------
Tracks a moving interface between two immiscible fluids of different density and
viscosity, and couples it back to the momentum equation through surface tension
and variable properties.  The target validation is the Hysing rising-bubble
benchmark, which publishes reference values for circularity, centre of mass and
rise velocity -- quantitative agreement rather than a plausible picture.

WHY LEVEL-SET RATHER THAN VOLUME-OF-FLUID
-----------------------------------------
Two standard choices, with a real trade-off:

    LEVEL SET   the interface is the zero contour of a SMOOTH function.  Curvature
                is a second derivative of that function, so it is easy and
                accurate to compute -- which matters because surface tension IS
                curvature.  The classical form's weakness is mass conservation:
                the field is advected, and nothing enforces that the enclosed area
                stays fixed.
    VOF         the interface is reconstructed from a volume FRACTION.  Mass is
                conserved by construction, but the fraction is discontinuous, so
                curvature must be extracted from a step function -- which is
                exactly where VOF surface tension goes wrong (spurious currents).

This module implements the CONSERVATIVE level set of Olsson & Kreiss, which keeps
the smooth-curvature advantage and repairs the mass loss.  Instead of a signed
distance it transports a regularised Heaviside,

    phi = 1/(1 + exp(-psi/epsilon))      i.e. a hyperbolic-tangent profile,

which goes 0 -> 1 across a band of thickness ~epsilon.  Reinitialisation is then a
COMPRESSIVE flux that restores the tanh shape while conserving the integral,
rather than a redistancing that does not.

    d(phi)/dtau + div[ phi(1-phi) n ] = div[ eps (grad phi . n) n ]

The left term sharpens the profile; the right term diffuses it along the normal.
Their balance IS the tanh profile, and both are in divergence form, so the
integral of phi is conserved to machine precision.  [Olsson05]

THE INDEPENDENT CHECK, BUILT IN FROM THE START
----------------------------------------------
The turbulence phase established a lesson worth carrying: verifying the ASSEMBLY
is not the same as verifying the ITERATION.  The scalar transport assembly passed
MMS at third order in the closure regime and the closures still failed, because
the defect was in the nonlinear iteration around it.

For multiphase the analogous exact statement is MASS CONSERVATION: under a
divergence-free velocity, the area enclosed by the interface is EXACTLY constant.
That is an identity, not an approximation, so any drift is error -- and it is
checkable at every step without reference data.  ``enclosed_area`` and
``mass_error`` exist for that, and the benchmark driver reports the drift before
it reports any comparison with published values.

SURFACE TENSION AS A BODY FORCE
-------------------------------
The physical condition is a stress jump across a surface of zero thickness.  The
continuum surface force model replaces it with a volumetric force concentrated in
the interface band  [Brackbill92]:

    f_st = sigma kappa delta(phi) n ,     kappa = -div(n) ,   n = grad(phi)/|grad(phi)|

The sign convention is the one that trips people up and is stated at the point of
use.  Note the well-known failure mode: because kappa and delta are computed from
a numerically smeared field, the discrete force is not exactly balanced by the
pressure gradient, and the residual drives SPURIOUS CURRENTS around the interface.
Their magnitude scales as sigma/mu and is a property of the method, not a bug; the
benchmark driver reports them so they are visible rather than assumed absent.

References
----------
[OsherSethian88]  the level-set method
[Sussman94]       level set for two-phase flow; reinitialisation
[Olsson05]        the CONSERVATIVE level set implemented here
[Brackbill92]     continuum surface force model for surface tension
[Hysing09]        the rising-bubble benchmark and its reference values

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np
import scipy.sparse as sp

from ..fem import assembly as asm
from ..fem import elements as el
from . import scalar as sc


# =============================================================================
#  SECTION 1 -- THE TWO-PHASE MATERIAL DESCRIPTION
# =============================================================================

class TwoPhase:
    """Material properties of a two-fluid system, and the interface smoothing.

    Parameters
    ----------
    rho1, rho2 : float
        Densities of phase 1 (phi -> 1) and phase 2 (phi -> 0).
    mu1, mu2 : float
        Dynamic viscosities, same convention.
    sigma : float
        Surface-tension coefficient.
    eps : float
        Interface half-thickness in the level-set profile.  Set from the mesh:
        the interface must be resolved by a few elements, so eps ~ h/2 is the
        usual choice.  Too small and the profile is under-resolved and oscillates;
        too large and the interface is physically thick.
    gravity : (float, float)
        Body acceleration.

    ON THE PROPERTY BLEND.  Density and viscosity are interpolated LINEARLY in
    phi:

        rho(phi) = rho2 + (rho1 - rho2) phi

    Linear blending of DENSITY is the standard choice and is what the benchmark
    assumes.  Viscosity is sometimes blended harmonically instead, on the argument
    that a series arrangement of two viscous layers adds resistances rather than
    conductances.  Both appear in the literature; linear is used here to match
    Hysing, and the alternative is noted because it changes the answer at high
    viscosity ratio.
    """

    def __init__(self, rho1=1000.0, rho2=100.0, mu1=10.0, mu2=1.0,
                 sigma=24.5, eps=None, gravity=(0.0, -0.98)):
        self.rho1, self.rho2 = float(rho1), float(rho2)
        self.mu1, self.mu2 = float(mu1), float(mu2)
        self.sigma = float(sigma)
        self.eps = eps
        self.gravity = (float(gravity[0]), float(gravity[1]))

    def density(self, phi):
        """rho(phi), linear blend."""
        p = np.clip(phi, 0.0, 1.0)
        return self.rho2 + (self.rho1 - self.rho2) * p

    def viscosity(self, phi):
        """mu(phi), linear blend."""
        p = np.clip(phi, 0.0, 1.0)
        return self.mu2 + (self.mu1 - self.mu2) * p

    # -- dimensionless groups, which are how the benchmark is specified ------

    def reynolds(self, U, L):
        """Re = rho1 U L / mu1, on the DENSER phase."""
        return self.rho1 * U * L / self.mu1

    def eotvos(self, L):
        """Eo = rho1 |g| L^2 / sigma -- buoyancy against surface tension.

        Eo << 1 keeps a bubble spherical; Eo >> 1 lets it deform strongly.  The
        Hysing case 1 has Eo = 10, which deforms it into an ellipse without
        breaking it up -- deliberately chosen so the benchmark has a single
        well-defined answer.
        """
        g = float(np.hypot(*self.gravity))
        return self.rho1 * g * L * L / self.sigma

    def atwood(self):
        """At = (rho1 - rho2)/(rho1 + rho2), the density contrast."""
        return (self.rho1 - self.rho2) / (self.rho1 + self.rho2)

    def summary(self, L=0.5, U=1.0):
        return (f"    rho1/rho2 = {self.rho1 / self.rho2:.1f}, "
                f"mu1/mu2 = {self.mu1 / self.mu2:.1f}, "
                f"At = {self.atwood():.4f}\n"
                f"    Eo = {self.eotvos(L):.3f}, "
                f"sigma = {self.sigma:g}, eps = {self.eps}")


# =============================================================================
#  SECTION 2 -- INTERFACE INITIALISATION AND GEOMETRY
# =============================================================================

def initial_circle(mesh, cx, cy, radius, eps, inside_value=1.0):
    """Level-set field for a circular interface, as a smoothed Heaviside.

        phi = 1/(1 + exp(d/eps))       d = signed distance, positive OUTSIDE

    so phi -> 1 inside the circle and 0 outside, transitioning over ~4*eps.

    The tanh/logistic form is not decorative: the conservative reinitialisation
    below has exactly this profile as its equilibrium, so initialising with it
    means the field starts in balance and reinitialisation has nothing to correct
    at t = 0.  Starting from a sharp step would require the first reinitialisation
    to do a large amount of work, which shows up as an immediate mass error.
    """
    x, y = mesh.coords[:, 0], mesh.coords[:, 1]
    d = np.hypot(x - cx, y - cy) - radius
    #  Clip the exponent to avoid overflow far from the interface, where the
    #  answer saturates at 0 or 1 anyway.
    z = np.clip(d / eps, -40.0, 40.0)
    return inside_value / (1.0 + np.exp(z))


def interface_normal(mesh, maps, phi, eps=None, rel_floor=1e-3):
    """Unit normal n = grad(phi)/|grad(phi)|, at nodes.

    Undefined where the gradient vanishes -- which is most of the domain, since
    phi is constant away from the interface.  There the normal is set to zero
    rather than to an arbitrary direction, so that any quantity built from it
    (curvature, the compressive flux, the surface force) is also zero there.
    That is the physically right answer: there is no interface, so there is no
    normal and no surface force.

    THE THRESHOLD MUST BE SCALED TO THE PHYSICS, NOT TO MACHINE EPSILON.
    This function previously used an absolute floor of 1e-12, and that single
    constant caused the reinitialisation to destroy the interface.  For a tanh
    profile of half-thickness eps the peak gradient is

        max |grad phi| = 1/(4 eps)          (5.56 for eps = 0.045; measured 5.69)

    so a gradient of 1e-12 is not a small gradient -- it is ROUND-OFF NOISE in a
    region where phi is flat.  Measured on the benchmark mesh, 2423 of 9045 nodes
    (27%) had |grad phi| < 1e-6, ranging down to 2.9e-12 -- and every one of them
    passed the 1e-12 test and was handed a normal of length EXACTLY 1, pointing in
    whatever direction the round-off happened to lie.

    That is what made the reinitialisation unstable.  The compressive flux
    phi(1-phi)n is tiny in the flat region, but it is not zero, and it was being
    advected in a random direction with no tangential dissipation to damp it --
    the diffusive flux eps(grad phi . n)n damps only ALONG the normal by
    construction.  So grid-scale wiggles grew freely: the interface perimeter went
    1.571 -> 2.12 over 50 reinitialisation steps while the enclosed mass stayed
    constant to 1.3e-16.  A mass-conserving instability, which is exactly why the
    mass-conservation check could not see it.

    The floor is therefore RELATIVE to 1/(4 eps).  At rel_floor = 1e-3 a node must
    carry at least a thousandth of the peak interface gradient before it is treated
    as having a normal at all.  When eps is not supplied it is inferred from the
    observed peak gradient, so existing callers keep working.

    (A tempting alternative -- replacing the normal-projected diffusion with
    isotropic eps*grad(phi) to gain tangential damping -- was tested and is much
    WORSE: perimeter 177 and mass drift 2.6 after 100 steps.  Isotropic diffusion
    also acts along the normal, where it fights the compressive flux that is
    supposed to balance it, so it destroys the tanh equilibrium itself.  The
    normal projection is correct and is kept.)
    """
    from ..turbulence.rans import nodal_scalar_gradient
    gx, gy = nodal_scalar_gradient(mesh, maps, phi)
    mag = np.sqrt(gx * gx + gy * gy)

    #  Physical scale of a resolved interface gradient.
    if eps is not None and eps > 0.0:
        g_peak = 1.0 / (4.0 * eps)
    else:
        g_peak = float(mag.max()) if mag.size else 0.0
    floor = max(rel_floor * g_peak, 1e-30)

    active = mag > floor
    nx = np.where(active, gx / np.maximum(mag, floor), 0.0)
    ny = np.where(active, gy / np.maximum(mag, floor), 0.0)
    return nx, ny, mag


def curvature(mesh, maps, phi, eps=None, rel_floor=1e-3):
    """kappa = -div(n), the interface curvature.

    SIGN CONVENTION, stated because it determines whether a drop is squeezed or
    inflated, and MEASURED rather than argued.  With phi = 1 inside, n points up
    the gradient, i.e. INWARD: measured on a circle, n . r_hat = -1.000.  For an
    inward normal, n = -r_hat and div(r_hat) = 1/r in 2-D, so

        div(n) = -1/R    and    kappa = -div(n) = +1/R.

    Measured on a circle of R = 0.25: median kappa in the band = +3.8797 against
    an exact +4.000.  So kappa is POSITIVE for a drop with phi = 1 inside, and
    the exact value to pass to ``surface_tension_force(kappa_field=...)`` is
    +1/R.  An earlier version of this docstring asserted div(n) = +1/R and hence
    kappa = -1/R, which is the sign of div for the OUTWARD normal; the code was
    always right.  Using -1/R gives a Laplace jump of -97.89 against an exact
    +98.0 -- the correct magnitude with the pressure low inside the drop, which
    is how this sign hides.

    ``verify_curvature`` checks the sign as well as the magnitude, because a test
    on |kappa| passes either way and therefore cannot catch exactly the error
    this docstring made.
    """
    from ..turbulence.rans import nodal_scalar_gradient
    nx, ny, mag = interface_normal(mesh, maps, phi, eps=eps,
                                   rel_floor=rel_floor)
    dnx_dx, _ = nodal_scalar_gradient(mesh, maps, nx)
    _, dny_dy = nodal_scalar_gradient(mesh, maps, ny)
    return -(dnx_dx + dny_dy)


def _pressure_nodal_gradient(mesh, maps, phi_p):
    """Area-weighted nodal gradient of a P1 (pressure-space) field.

    The velocity-space version lives in ``turbulence.rans`` and is hard-wired to
    ``maps.vel_etype`` and ``mesh.connect``.  This is the same algorithm on the
    pressure element and ``maps.p_conn``, needed because a P1 field differentiated
    with the P2 basis is not the gradient of the P1 interpolant -- it reads the
    midside values, which the P1 field does not have.

    Returned on the PRESSURE nodes only (the first ``maps.n_p_nodes`` entries of
    the coordinate array, since pressure lives on the vertices).
    """
    p_et = maps.p_etype
    v_et = maps.vel_etype
    conn = maps.p_conn
    xy = mesh.element_coords()
    phi_e = phi_p[conn]

    npn = maps.n_p_nodes
    acc = np.zeros((npn, 2))
    wsum = np.zeros(npn)
    for a_loc in range(p_et.n_nodes):
        rp = p_et.ref_nodes[a_loc]
        dNp = p_et.shape_grad(*rp)
        #  THE JACOBIAN IS STILL THE VELOCITY ELEMENT'S.  Geometry is carried by
        #  the full element -- curved P2 edges included -- and only the FIELD is
        #  P1.  Taking the P1 element's own Jacobian would silently straighten the
        #  geometry, a different approximation from the one intended.  The P1
        #  reference nodes are the velocity element's first n_vertices entries, so
        #  the two are evaluated at the same physical points.
        Jinv, detJ = el.jacobian_data(xy, v_et.shape_grad(*rp))
        g = el.push_forward(Jinv, dNp)
        dpx = np.einsum("ea,ea->e", phi_e, g[:, :, 0])
        dpy = np.einsum("ea,ea->e", phi_e, g[:, :, 1])
        nodes = conn[:, a_loc]
        np.add.at(acc[:, 0], nodes, dpx * detJ)
        np.add.at(acc[:, 1], nodes, dpy * detJ)
        np.add.at(wsum, nodes, detJ)
    wsum[wsum == 0.0] = 1.0
    acc /= wsum[:, None]
    return acc[:, 0], acc[:, 1]


def curvature_pressure_space(mesh, maps, phi, eps=None, rel_floor=1e-3):
    """kappa = -div(n) computed ENTIRELY in the pressure space.  P1 field.

    WHY A SECOND CURVATURE ROUTINE EXISTS.  The balanced force (see
    ``surface_tension_force``) assembles  sigma kappa grad(phi_p)  with grad(phi_p)
    taken in the PRESSURE space, because that is what lets the pressure cancel it.
    But the curvature multiplying it was still computed from the velocity-space
    gradient of phi, so the two factors came from different discrete operators.
    For the exact-cancellation argument to extend beyond a constant curvature, the
    product must be as close as the discretisation allows to the gradient of a
    single field in Q_h -- which means kappa has to live in Q_h too.

    Returned on the pressure nodes.  ``surface_tension_force`` evaluates it with
    the P1 basis when given a P1-length array, so the delta function and the
    curvature are then consistent by construction.

    The same relative floor as ``interface_normal`` applies, and for the same
    reason: |grad phi| is round-off noise away from the band, and normalising by
    it hands those nodes a unit normal in a random direction.  See that function
    for the measurement that established the 1/(4 eps) scale.
    """
    phi_p = phi[:maps.n_p_nodes]
    gx, gy = _pressure_nodal_gradient(mesh, maps, phi_p)
    mag = np.sqrt(gx * gx + gy * gy)

    if eps is not None and eps > 0.0:
        g_peak = 1.0 / (4.0 * eps)
    else:
        g_peak = float(mag.max()) if mag.size else 0.0
    floor = max(rel_floor * g_peak, 1e-30)

    active = mag > floor
    nx = np.where(active, gx / np.maximum(mag, floor), 0.0)
    ny = np.where(active, gy / np.maximum(mag, floor), 0.0)

    dnx_dx, _ = _pressure_nodal_gradient(mesh, maps, nx)
    _, dny_dy = _pressure_nodal_gradient(mesh, maps, ny)
    return -(dnx_dx + dny_dy)


def enclosed_area(mesh, maps, phi):
    """INT phi dOmega -- the area enclosed by the interface.

    THE conservation check.  Under a divergence-free velocity this is EXACTLY
    constant in time, so any drift is numerical error and needs no reference data
    to detect.  Integrated by quadrature rather than summed at nodes, because the
    nodal sum is not the integral on a non-uniform mesh.
    """
    etype = maps.vel_etype
    xy = mesh.element_coords()
    pts, wts = etype.default_rule("mass")
    N, dN = etype.evaluate_at(pts)
    phi_e = phi[mesh.connect]
    area = 0.0
    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dN[g])
        area += np.sum(wts[g] * detJ * (phi_e @ N[g]))
    return float(area)


def centre_of_mass(mesh, maps, phi):
    """Centroid of the enclosed region: INT phi x dOmega / INT phi dOmega.

    One of the three quantities the Hysing benchmark publishes.
    """
    etype = maps.vel_etype
    xy = mesh.element_coords()
    pts, wts = etype.default_rule("mass")
    N, dN = etype.evaluate_at(pts)
    phi_e = phi[mesh.connect]
    num_x = num_y = den = 0.0
    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dN[g])
        w = wts[g] * detJ
        p = phi_e @ N[g]
        num_x += np.sum(w * p * (xy[:, :, 0] @ N[g]))
        num_y += np.sum(w * p * (xy[:, :, 1] @ N[g]))
        den += np.sum(w * p)
    den = den if abs(den) > 1e-30 else 1.0
    return float(num_x / den), float(num_y / den)


#  P2 (6-node) triangle -> 4 linear sub-triangles, indices into the element's
#  node list [v0, v1, v2, m01, m12, m20].  Each sub-triangle is a linear P1
#  triangle on which the phi = level contour is a straight segment, so the
#  marching-triangles reconstruction below is exact per sub-triangle.
_P2_SUBTRIS = ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5))


def _clip_triangle(P, f):
    """Sharp area of {f >= 0} and length of the {f = 0} segment in one triangle.

    P is (3, 2) vertex coordinates, f is (3,) the field MINUS the contour level.
    Walking the three edges in order, a vertex enters the positive polygon when
    f >= 0, and each sign-changing edge contributes its zero-crossing point.  The
    polygon so built is the part of the triangle above the level (shoelace area);
    the two crossing points, when present, are the endpoints of the contour
    segment inside this triangle (their distance is its length).

    This is the standard marching-triangles primitive.  On a linear triangle the
    field is affine, so both the clipped area and the segment are EXACT -- the
    only error is the P2 field being approximated by its 4-way linear
    subdivision, which is O(h^2) and vanishes under refinement.  Pairing an area
    and a perimeter that come from the SAME contour is what makes the circularity
    equal 1 for a circle; the earlier co-area/smoothed-area mix could not.
    """
    poly = []
    cross = []
    for i in range(3):
        j = (i + 1) % 3
        fi, fj = f[i], f[j]
        if fi >= 0.0:
            poly.append(P[i])
        if (fi < 0.0) != (fj < 0.0):          # strict sign change on this edge
            t = fi / (fi - fj)
            pt = P[i] + t * (P[j] - P[i])
            poly.append(pt)
            cross.append(pt)

    area = 0.0
    if len(poly) >= 3:
        q = np.asarray(poly)
        area = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1))
                         - np.dot(q[:, 1], np.roll(q[:, 0], -1)))
    seg = 0.0
    if len(cross) == 2:
        seg = float(np.hypot(*(cross[0] - cross[1])))
    return area, seg


def interface_geometry(mesh, maps, phi, level=0.5):
    """SHARP area enclosed by, and length of, the phi = level contour.

    Reconstructs the contour by marching triangles over the 4-way linear
    subdivision of each P2 element and integrates on the SAME curve for both
    quantities.  This is how the Hysing benchmark itself defines them -- sharp
    interface, not smoothed band -- so the returned numbers are directly
    comparable with the published reference, and a circle yields circularity = 1
    to O(h^2) rather than the eps-dependent value the smoothed co-area measure
    gave.
    """
    conn = mesh.connect
    xy = mesh.element_coords()                 # (Ne, nvn, 2)
    f = phi[conn] - level                      # (Ne, nvn)
    area = 0.0
    perim = 0.0
    for e in range(conn.shape[0]):
        for tri in _P2_SUBTRIS:
            idx = list(tri)
            a, s = _clip_triangle(xy[e, idx, :], f[e, idx])
            area += a
            perim += s
    return float(area), float(perim)


def circularity(mesh, maps, phi, level=0.5):
    """Circularity: perimeter of the area-equivalent circle / actual perimeter.

        Ca = 2 sqrt(pi A) / P ,      A and P from the SAME sharp contour.

    Equal to 1 for a circle and less for any other shape, so it measures how far
    the bubble has deformed.  The published Hysing value for case 1 is 0.9013.

    WHY THE SHARP CONTOUR, NOT THE CO-AREA IDENTITY.  An earlier version took the
    perimeter as INT |grad phi| (co-area, accurate to 0.2%) but the area as
    INT phi (the smoothed indicator, biased HIGH by the O(eps^2) band term
    pi^3 eps^2/3).  Mixing a sharp perimeter with a smoothed area gave circularity
    1.05 for a perfect circle -- above the theoretical maximum of 1, which is how
    the inconsistency announced itself.  Measuring BOTH from the reconstructed
    phi = 0.5 contour removes the mismatch by construction and matches the
    benchmark's own definition.  ``enclosed_area`` keeps using the smoothed
    integral because THAT is the exactly-conserved quantity for the mass check;
    the two serve different purposes and are deliberately not merged.
    """
    area, perim = interface_geometry(mesh, maps, phi, level)
    if perim < 1e-30 or area <= 0.0:
        return float("nan")
    return float(2.0 * np.sqrt(np.pi * area) / perim)


def rise_velocity(mesh, maps, phi, u_sol):
    """Mean vertical velocity of the enclosed fluid: INT phi v / INT phi.

    The third published benchmark quantity.  Weighted by phi so it is the
    velocity of the BUBBLE, not of the domain.
    """
    etype = maps.vel_etype
    xy = mesh.element_coords()
    pts, wts = etype.default_rule("mass")
    N, dN = etype.evaluate_at(pts)
    phi_e = phi[mesh.connect]
    Ve = u_sol[maps.lgdof_v]
    num = den = 0.0
    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dN[g])
        w = wts[g] * detJ
        p = phi_e @ N[g]
        num += np.sum(w * p * (Ve @ N[g]))
        den += np.sum(w * p)
    den = den if abs(den) > 1e-30 else 1.0
    return float(num / den)


# =============================================================================
#  SECTION 3 -- INTERFACE TRANSPORT
# =============================================================================

def advect(mesh, maps, phi, u_nodal, dt, tau_scale=0.0, bc=None):
    """Advance the level-set field one step:  dphi/dt + u . grad(phi) = 0.

    Pure advection -- no diffusion, no source -- so this reuses the scalar
    transport assembly with Gamma = 0 and sigma = 0.  That reuse is deliberate
    and is worth stating: the same routine is MMS-verified to third order on P2
    elements, including in the strongly-varying-coefficient regime, so the
    interface transport inherits that verification rather than needing its own.

    A NOTE ON STABILISATION.  Pure advection with a centred Galerkin
    discretisation is the textbook unstable case, so SUPG is genuinely wanted
    here -- unlike the diffusion-dominated cases elsewhere in this project where
    it was a consistent perturbation and was switched off.  The caller sets
    tau_scale; the benchmark driver reports the element Peclet number so the
    choice is made on evidence.
    """
    def coeff(phi_gp, grad_phi, x_gp, y_gp, gp_index=0):
        z = np.zeros_like(np.asarray(x_gp, dtype=float))
        return z, z, z          # Gamma = 0, sigma = 0, f = 0

    A, b = sc.assemble_scalar_gp(mesh, maps, coeff, u_nodal, phi,
                                 tau_scale=tau_scale, dt=dt, phi_old=phi)
    if bc is not None:
        A, b = bc.apply(A, b)
    return A, b


#  Largest eigenvalue of the discrete diffusion operator M^-1 K, in the form
#      lam_max = C_ELEM / h^2 ,
#  measured by power iteration on the actual assembled matrices.  For P2
#  triangles lam_max * h^2 came out 128.96, 135.59, 134.21, 133.55 at
#  h = 0.08, 0.06, 0.04, 0.03 -- constant to a few percent, as it must be, since
#  the mesh is self-similar under refinement.
_LAM_H2_P2 = 134.0


def reinit_dtau_limit(mesh, eps, safety=0.4):
    """Stable pseudo-timestep for the explicit reinitialisation march.

    THE LIMIT IS DERIVED, NOT GUESSED.  An explicit (forward-Euler) march of a
    diffusion operator with coefficient eps is stable only for

        dtau < 2 / (eps * lam_max(M^-1 K)) ,     lam_max = C / h^2

    so with the measured C = 134 for P2 triangles,

        dtau < 2 h^2 / (134 eps) = 0.0149 h^2 / eps .

    A ``safety`` fraction of that is returned.

    WHY THIS REPLACED AN EARLIER, WRONG CONSTANT -- AND HOW IT HID.
    The first version of this function used  dtau = 0.02 h^2/eps,  a factor
    calibrated by trial on a DIFFERENT mesh (unit square, other h and eps) and
    then assumed to transfer.  It does not: 0.02 is ABOVE the true coefficient
    0.0149, so the march was mildly unstable -- measured ratio dtau/limit = 1.36
    on the benchmark mesh.

    The failure was invisible for a long time, for three compounding reasons,
    and the way it hid is the useful part:

      * The unstable mode GREW EXPONENTIALLY FROM ROUND-OFF, roughly x3 every 5
        steps.  Deviation from the exact profile went 1.7e-4, 2.5e-4, 3.2e-4,
        1.1e-3, 4.7e-3, 1.9e-2, 6.3e-2, 1.5e-1 over 40 steps.  For the first ~30
        steps every reported diagnostic looked perfect.
      * IT CONSERVED MASS EXACTLY -- drift 1.3e-16 throughout, because both fluxes
        remain in divergence form no matter how oscillatory the field is.  The
        mass-conservation check, the one exact check available, is structurally
        blind to it.
      * The module self-test reinitialised a PERFECT tanh circle, which is the
        fixed point of the iteration, and only for 20 steps -- below the ~30 needed
        for the mode to become visible.  It verified the fixed point, not the
        approach to it: the same mistake as the turbulence phase, where the
        assembly passed MMS while the nonlinear iteration around it was wrong.

    What finally localised it was measuring WHERE the growth lived: in the
    interface band, concentrated on P2 MID-SIDE nodes (28 of the 40 worst) -- the
    signature of a grid-scale mode, not a physical one.

    Two plausible-sounding alternatives were tested and REJECTED on measurement:
      * freezing the normal across the pseudo-steps: no better (worse, in fact);
      * isotropic eps*grad(phi) diffusion instead of the normal projection, for
        tangential damping: far worse (perimeter 177, mass drift 2.6 after 100
        steps), because isotropic diffusion also acts along the normal, where it
        fights the compressive flux it is supposed to balance.
    Neither was the cause; the timestep was.
    """
    h = mesh.h_target
    lam_max = _LAM_H2_P2 / (h * h)
    return float(safety * 2.0 / (eps * lam_max))


_MASS_CACHE = {}


def _mass_factorisation(mesh, maps):
    """Factorised consistent mass matrix for the scalar field, cached per mesh.

    Keyed on the mesh identity and node count.  The matrix is symmetric positive
    definite and independent of phi, eps and time, so one factorisation serves the
    whole run.  See ``reinitialise`` for why the LUMPED mass cannot be used here
    (for P2, INT N_vertex = 0 exactly).
    """
    from scipy.sparse.linalg import factorized

    key = (id(mesh), mesh.n_nodes, maps.vel_etype.name)
    hit = _MASS_CACHE.get(key)
    if hit is not None:
        return hit

    etype = maps.vel_etype
    conn = mesh.connect
    xy = mesh.element_coords()
    pts, wts = etype.default_rule("mass")
    N, dN = etype.evaluate_at(pts)
    nvn = etype.n_nodes

    M_e = np.zeros((maps.Ne, nvn, nvn))
    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dN[g])
        M_e += (wts[g] * detJ)[:, None, None] * np.outer(N[g], N[g])[None, :, :]
    rows = np.repeat(conn[:, :, None], nvn, axis=2).ravel()
    cols = np.repeat(conn[:, None, :], nvn, axis=1).ravel()
    M = sp.coo_matrix((M_e.ravel(), (rows, cols)),
                      shape=(mesh.n_nodes, mesh.n_nodes)).tocsc()

    solve = factorized(M)
    _MASS_CACHE[key] = solve
    return solve


def reinitialise(mesh, maps, phi, eps, dtau=None, n_steps=2, tau_scale=0.0,
                 enforce_limit=True):
    """Conservative reinitialisation: restore the tanh profile, conserve the integral.

        d(phi)/dtau + div[ phi(1-phi) n ] = div[ eps (grad(phi).n) n ]

    THE POINT OF THE CONSERVATIVE FORM.  Both terms are divergence of a flux, so
    integrating over a domain with no flux through its boundary gives

        d/dtau INT phi dOmega = 0

    exactly, at the continuous level -- and to machine precision discretely,
    because the finite element assembly of a divergence term telescopes across
    element faces.  The classical redistancing alternative solves an eikonal
    equation, which has no such conservation property and is the reason classical
    level set loses mass.

    The two fluxes balance at the tanh profile: the compressive term
    phi(1-phi)n sharpens (it vanishes at phi = 0 and 1, so it only acts in the
    band), and the diffusive term eps(grad phi . n)n spreads along the normal.
    Their equilibrium has thickness ~eps, which is why eps sets the interface
    width.

    Implemented as an explicit pseudo-time march, which is standard: only a few
    steps are needed per physical step because the profile starts close to
    equilibrium, and the stability limit dtau ~ h^2/eps is not restrictive at
    that count.

    WHY THE MASS MATRIX IS SOLVED RATHER THAN LUMPED.
    The obvious explicit update divides the residual by a LUMPED mass, and for P1
    that is fine.  For P2 it is catastrophic: the lumped entry is
    INT N_a dOmega, and for a quadratic triangle

        INT N_vertex  = 0   EXACTLY,        INT N_midside = A/3.

    Measured on a P2 unit-square mesh: 121 of 441 lumped entries were <= 1e-14,
    the vertex entries ranging over +-8e-18.  Dividing by those produced an
    immediate overflow, which is why reinitialisation diverged at EVERY timestep
    tried -- it was not a stability limit at all.

    The consistent mass matrix is therefore factorised once and reused for every
    pseudo-step.  It is symmetric positive definite and the same for all steps, so
    a single sparse factorisation costs little and removes the whole failure mode.
    """
    #  Enforce the stability limit.  See reinit_dtau_limit for the measurements
    #  and for why exceeding it fails SILENTLY rather than loudly.
    dtau_max = reinit_dtau_limit(mesh, eps)
    if dtau is None:
        dtau = dtau_max
    elif enforce_limit and dtau > dtau_max:
        dtau = dtau_max

    etype = maps.vel_etype
    conn = mesh.connect
    xy = mesh.element_coords()
    pts, wts = etype.default_rule("mass")
    N, dN = etype.evaluate_at(pts)
    nvn = etype.n_nodes

    #  Consistent mass: depends ONLY on the mesh, so it is assembled and
    #  factorised once and cached.  A transient run calls this function every
    #  timestep (600 times for the benchmark), and re-factorising a 9045-square
    #  matrix each time is pure waste.
    M_solve = _mass_factorisation(mesh, maps)

    p = phi.copy()
    for _ in range(int(n_steps)):
        #  eps passed explicitly: the floor that keeps round-off from being
        #  read as a normal must be scaled to 1/(4 eps).  See interface_normal.
        nx, ny, _ = interface_normal(mesh, maps, p, eps=eps)
        nxe, nye = nx[conn], ny[conn]
        pe = p[conn]

        rhs = np.zeros(mesh.n_nodes)
        for g in range(pts.shape[0]):
            Jinv, detJ = el.jacobian_data(xy, dN[g])
            gxy = el.push_forward(Jinv, dN[g])
            w = wts[g] * detJ

            p_gp = pe @ N[g]
            nx_gp = nxe @ N[g]
            ny_gp = nye @ N[g]
            dpx = np.einsum("ea,ea->e", pe, gxy[:, :, 0])
            dpy = np.einsum("ea,ea->e", pe, gxy[:, :, 1])

            #  Compressive flux  phi(1-phi) n  minus diffusive flux
            #  eps (grad phi . n) n, both projected on the test-function gradient
            #  (the weak form of the divergence).
            gdotn = dpx * nx_gp + dpy * ny_gp
            fx = p_gp * (1.0 - p_gp) * nx_gp - eps * gdotn * nx_gp
            fy = p_gp * (1.0 - p_gp) * ny_gp - eps * gdotn * ny_gp

            contrib = (w[:, None] * (fx[:, None] * gxy[:, :, 0]
                                     + fy[:, None] * gxy[:, :, 1]))
            np.add.at(rhs, conn, contrib)

        p = p + dtau * M_solve(rhs)
        #  Clip to the physical range.  Unlike the turbulence floors, this cannot
        #  create a ratchet: phi = 0 and phi = 1 are the intended saturation
        #  values of the profile, not states the dynamics must escape from.
        #
        #  NOTE the clip DOES break exact conservation, by however much it
        #  removes.  With the consistent-mass update the overshoot is tiny, so the
        #  cost is small -- but it is a real cost, and the conservation check
        #  measures what remains rather than assuming the clip is free.
        p = np.clip(p, 0.0, 1.0)
    return p


# =============================================================================
#  SECTION 4 -- COUPLING BACK TO MOMENTUM
# =============================================================================

def surface_tension_force(mesh, maps, phi, material, balanced=False,
                          kappa_field=None, kappa_space="velocity"):
    """Continuum surface force:  f = sigma kappa delta(phi) n.  [Brackbill92]

    The interface delta function is |grad(phi)|, which for the smoothed Heaviside
    is concentrated in the band and integrates to 1 across it -- so the volumetric
    force integrates to the correct surface force.

    THE BALANCED-FORCE OPTION, AND WHY IT IS A DIFFERENT ALGORITHM
    -------------------------------------------------------------
    Note first the identity that makes the two forms comparable at all:

        kappa |grad phi| n  ==  kappa grad phi        since  n = grad phi / |grad phi|

    So both forms discretise the same continuous force, and differ only in WHICH
    discrete gradient of phi they use.  That choice decides whether the force can
    be balanced.

    For a static drop the exact solution is u = 0 with p = sigma kappa0 phi, since
    then grad p is exactly the force.  The discrete velocity is zero only if the
    assembled force is the discrete gradient of some pressure IN THE PRESSURE
    SPACE:

        exists p_h in Q_h  such that  integral p_h div(v) = -integral f . v  for all v in V_h

    With ``balanced=False`` the force is built from the VELOCITY-space gradient of
    phi, so for Taylor-Hood the implied pressure sigma kappa0 phi_h is P2 while
    Q_h is P1.  No p_h can match it, nothing balances the remainder, and the
    residual drives the spurious currents [Brackbill92, Francois06].

    With ``balanced=True`` the gradient is taken of phi INTERPOLATED INTO THE
    PRESSURE SPACE.  A constant curvature then makes the force exactly
    grad(sigma kappa0 phi_p) with sigma kappa0 phi_p in Q_h, so the pressure can
    cancel it to round-off and the drop stays still.  Measured on the static drop:
    with the curvature set to its exact value the spurious current falls from
    5.9e-03 to the solver tolerance, and with a computed curvature it becomes
    limited by the curvature error, which converges, instead of sitting on a
    plateau that refinement cannot move.

    A second, smaller benefit: ``interface_normal`` needs a floor to avoid
    dividing by |grad phi| ~ 0 away from the band, and reconstructing grad phi as
    |grad phi| n reintroduces that floor's error.  The balanced form differentiates
    phi directly and needs no floor.

    Parameters
    ----------
    balanced : bool
        Take the gradient of phi in the PRESSURE space, so a constant curvature
        gives a force the pressure can balance exactly.
    kappa_field : float or array, optional
        Override the computed curvature.  A scalar is the exact constant
        curvature of a circle, which is what turns this into an EXACT test:
        with the curvature error removed, any residual velocity is the
        force-balance error alone.
    kappa_space : {"velocity", "pressure"}
        Which discrete space computes the curvature.  ``"velocity"`` is the
        original: kappa from the P2 gradient of phi, evaluated with the P2 basis.
        ``"pressure"`` computes it entirely in Q_h (see
        ``curvature_pressure_space``) and evaluates it with the P1 basis, so that
        under ``balanced=True`` BOTH factors of the product kappa * grad(phi) come
        from the same operator.  That consistency is what the exact-cancellation
        argument needs in order to extend past a constant curvature.

        MEASURED, median kappa in the band against an exact +4.0 (R = 0.25):
        the P1 curvature is 3-4x more accurate at every mesh tested --
        1.56 / 1.05 / 1.15 / 0.10 / 3.46 % error at h = 0.05 / 0.04 / 0.03 /
        0.025 / 0.02, against 4.84 / 4.79 / 4.38 / 1.71 / 4.55 % for P2.  Neither
        converges cleanly, which is the reason height-function curvature is the
        next item and not a refinement of this one.
    """
    eps = getattr(material, "eps", None)
    p_space = (kappa_space == "pressure")
    if p_space and maps.p_conn is None:
        raise ValueError("kappa_space='pressure' needs a pressure space; "
                         "this maps object has none")
    #  A curvature array is sized by the space it lives in, and the two are
    #  different lengths -- which is also how the force below knows which basis to
    #  evaluate it with.
    n_kap = maps.n_p_nodes if p_space else mesh.n_nodes
    if kappa_field is None:
        kap = (curvature_pressure_space(mesh, maps, phi, eps=eps) if p_space
               else curvature(mesh, maps, phi, eps=eps))
    else:
        kap = np.broadcast_to(np.asarray(kappa_field, dtype=float),
                              (n_kap,)).copy()

    etype = maps.vel_etype
    conn = mesh.connect
    xy = mesh.element_coords()
    pts, wts = etype.default_rule("mass")
    N, dN = etype.evaluate_at(pts)
    #  The P1 basis at the VELOCITY rule's points is needed by the balanced force,
    #  by a pressure-space curvature, or by both.
    Np, dNp = maps.p_etype.evaluate_at(pts) if maps.p_conn is not None \
        else (None, None)

    if balanced:
        if maps.p_conn is None:
            raise ValueError("balanced surface tension needs a pressure space; "
                             "this maps object has none")
        #  The P1 (pressure-space) basis evaluated at the VELOCITY rule's points,
        #  not at its own default rule -- the two forces must be integrated with
        #  the same quadrature or the comparison means nothing.
        phi_p = phi[maps.p_conn]              # nodal interpolant into Q_h
    else:
        nx, ny, mag = interface_normal(mesh, maps, phi, eps=eps)
        nx_e, ny_e, mag_e = nx[conn], ny[conn], mag[conn]

    F = np.zeros(maps.n_vel_dofs)
    kap_e = kap[maps.p_conn] if p_space else kap[conn]
    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        w = wts[g] * detJ
        #  Evaluate the curvature with ITS OWN basis.  Using the P2 basis on a P1
        #  field would read midside values the field does not have.
        k_gp = kap_e @ (Np[g] if p_space else N[g])
        if balanced:
            gxy_p = el.push_forward(Jinv, dNp[g])
            fx = np.einsum("ea,ea->e", phi_p, gxy_p[:, :, 0])
            fy = np.einsum("ea,ea->e", phi_p, gxy_p[:, :, 1])
        else:
            d_gp = mag_e @ N[g]          # |grad phi| plays the role of delta
            fx = d_gp * (nx_e @ N[g])
            fy = d_gp * (ny_e @ N[g])
        coef = material.sigma * k_gp
        np.add.at(F, maps.gdof_u, np.einsum("e,a->ea", w * coef * fx, N[g]))
        np.add.at(F, maps.gdof_v, np.einsum("e,a->ea", w * coef * fy, N[g]))
    return F


def gravity_force(mesh, maps, phi, material):
    """Body force rho(phi) g, with the density blended across the interface.

    Written as the FULL rho*g rather than as a reduced (rho - rho_ref)*g.  The
    reduced form is common and removes a hydrostatic component that the pressure
    would otherwise carry, which improves conditioning -- but it changes the
    pressure datum, and the benchmark's reported quantities are velocities and
    shapes, which are unaffected either way.  The full form is used because it is
    the one that matches the stated problem.
    """
    etype = maps.vel_etype
    conn = mesh.connect
    xy = mesh.element_coords()
    pts, wts = etype.default_rule("mass")
    N, dN = etype.evaluate_at(pts)
    gx, gy = material.gravity

    F = np.zeros(maps.n_vel_dofs)
    phi_e = phi[conn]
    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dN[g])
        w = wts[g] * detJ
        rho = material.density(phi_e @ N[g])
        np.add.at(F, maps.gdof_u, np.einsum("e,a->ea", w * rho * gx, N[g]))
        np.add.at(F, maps.gdof_v, np.einsum("e,a->ea", w * rho * gy, N[g]))
    return F


def gauss_properties(mesh, maps, phi, material, purpose="full"):
    """Density and viscosity at every QUADRATURE POINT, shape (Ne, ngp).

    Returns the arrays that ``mass_matrix``, ``convection_matrix``,
    ``viscous_matrix`` and ``stress_divergence_matrix`` accept directly.

    WHY THIS IS BETTER THAN ONE VALUE PER ELEMENT, STATED PRECISELY.
    It is tempting to justify this by the interpolate/evaluate distinction that
    motivated ``assemble_scalar_gp`` -- that interpolate(f(phi)) != f(interpolate
    (phi)) for a nonlinear f.  **That argument does not apply here.**  The
    property blend is LINEAR in phi,

        rho(phi) = rho2 + (rho1 - rho2) phi ,

    so interpolating rho and interpolating phi then blending give exactly the same
    thing.  Claiming the nonlinearity argument here would be wrong.

    The real gain is QUADRATURE ACCURACY of a variable-coefficient integral.  The
    element mass matrix is

        M_ab = INT rho(x) N_a N_b dOmega .

    Using one density per element factors it out, INT rho ~ rho_e INT N_a N_b,
    which is exact only if rho is constant over the element.  Across a two-phase
    interface it is not -- rho jumps by a factor of 10 inside the very elements
    the interface cuts through.  Evaluating rho at each quadrature point instead
    integrates the product properly, so the interface is resolved to the accuracy
    of the quadrature rather than collapsed to an element-wise staircase.

    ``purpose`` SELECTS THE QUADRATURE RULE AND MUST MATCH THE CONSUMER.
    "mass" and "full" have different point counts (6 and 7 for P2 triangles), and
    an array built for one rule is meaningless to a routine using the other.
    ``_as_gp_array`` now validates this and raises rather than silently reading
    the wrong column, but the caller still has to ask for the right one:

        mass_matrix              -> purpose="mass"
        convection_matrix        -> purpose="full"
        viscous / stress_div     -> purpose="full"
    """
    etype = maps.vel_etype
    pts, wts, N, dN = maps.basis(etype, purpose)
    #  N is (ngp, nvn); phi_e is (Ne, nvn)  ->  phi at points is (Ne, ngp).
    phi_gp = phi[mesh.connect] @ N.T
    return material.density(phi_gp), material.viscosity(phi_gp)


def element_properties(mesh, maps, phi, material):
    """Element-averaged density and viscosity, for the momentum assembly.

    THE AVERAGE IS THE ELEMENT-INTEGRAL AVERAGE, WHICH FOR P2 IS NOT THE NODAL
    MEAN.  On a quadratic triangle

        INT N_vertex = 0   exactly,        INT N_midside = A/3,

    so the mean value of a P2 field over the element is the mean of its THREE
    MID-SIDE values, with the vertices carrying zero weight.  (The same identity
    makes the lumped mass matrix singular -- see ``reinitialise``.)  A plain mean
    over all six nodes is therefore not the element average.

    HOW BIG IS THE DIFFERENCE, measured rather than assumed: on the benchmark
    mesh the six-node mean gave INT rho dOmega to 0.000% and the net buoyancy to
    0.00%, with a worst per-element density error of 2.7 of 900 (0.3% of the
    jump).  So the six-node mean was NOT a significant error and is not the cause
    of any benchmark discrepancy -- this change is made because the mid-side mean
    is exactly right at identical cost, not because it fixes anything.

    A REAL LIMITATION THAT REMAINS.  Whatever the averaging rule, this returns ONE
    density and viscosity per element, so the interface jump is represented as a
    staircase at element resolution while the velocity is quadratic.  That is a
    genuine first-order restriction on the interface coupling.  The scalar
    transport path already solved the analogous problem with
    ``assemble_scalar_gp`` -- evaluating nonlinear coefficients at Gauss points
    because interpolate(f(phi)) != f(interpolate(phi)) -- and the momentum path
    has not yet been given the same treatment.  It is the leading candidate for
    improving the benchmark agreement and is recorded as such.
    """
    p_e = phi[mesh.connect]
    if p_e.shape[1] >= 6:
        phi_e = p_e[:, 3:6].mean(axis=1)      # P2: mid-side nodes only
    else:
        phi_e = p_e.mean(axis=1)              # P1 / Q1: nodal mean is correct
    return material.density(phi_e), material.viscosity(phi_e)


# =============================================================================
#  SECTION 5 -- VERIFICATION
# =============================================================================
#  Each check below targets a property with an EXACT answer, for the reason the
#  turbulence phase made vivid: a quantity that merely looks plausible cannot
#  distinguish a correct implementation from a subtly wrong one.
# -----------------------------------------------------------------------------

def verify_curvature(mesh, maps, cx, cy, radius, eps, verbose=True):
    """A circle of radius R must have kappa = +1/R -- sign included.

    Measured in the interface BAND only.  Away from it the level-set field is
    flat, the normal is undefined, and the curvature is meaningless -- including
    those nodes would average the real answer against noise.

    THE SIGN IS CHECKED, not just the magnitude.  This test used to average
    |kappa|, which passes for either sign and so could not detect the one error
    the module docstring warns about; a wrong sign inflates a drop instead of
    squeezing it and inverts the Laplace jump.  It went undetected in this
    module's own docstring, which asserted kappa = -1/R.  With phi = 1 inside the
    normal points inward and kappa is POSITIVE.
    """
    phi = initial_circle(mesh, cx, cy, radius, eps)
    kap = curvature(mesh, maps, phi, eps=eps)
    _, _, mag = interface_normal(mesh, maps, phi, eps=eps)

    #  The band: where the smoothed delta is appreciable.
    band = mag > 0.2 * mag.max()
    if not band.any():
        return False
    #  SIGNED mean, so a sign error cannot average away.  The median is quoted
    #  too because a few band nodes at the edge of the support are noisy.
    k_signed = float(kap[band].mean())
    k_median = float(np.median(kap[band]))
    exact = 1.0 / radius
    rel = abs(k_signed - exact) / exact
    sign_ok = k_median > 0.0
    ok = rel < 0.15 and sign_ok
    if verbose:
        print(f"    circle R = {radius:g}: kappa = {k_signed:+.4f} "
              f"(median {k_median:+.4f}), exact +1/R = {exact:+.4f}, "
              f"rel err {rel:.2%}   [{'OK' if ok else 'FAIL'}]")
        if not sign_ok:
            print(f"      SIGN IS WRONG: kappa must be POSITIVE for phi = 1 "
                  f"inside; this would invert the Laplace jump.")
    return ok


def verify_area(mesh, maps, cx, cy, radius, eps, verbose=True):
    """The enclosed area of a smoothed circle must match the ANALYTIC smoothed value.

    THE EXPECTED VALUE IS NOT pi R^2, and getting that wrong cost time here.
    ``enclosed_area`` integrates the smoothed indicator, not a sharp one.  For the
    logistic profile phi = 1/(1 + exp(d/eps)) around a circle of radius R,

        INT phi dOmega = pi R^2 + pi^3 eps^2 / 3 + O(eps^4)

    The correction is positive because the profile is symmetric in the signed
    distance but the AREA element is not: an annulus just outside the circle is
    larger than the matching annulus just inside, so the outward tail contributes
    more than the inward tail removes.  The term scales as eps^2, so it is small
    but entirely systematic -- it does not vanish under mesh refinement, only
    under reducing eps.

    Measured against this expression: 0.00%, 0.01% and 0.16% for
    eps = 0.020, 0.030, 0.045.  Comparing against pi R^2 instead showed a 7.4%
    "error" that was really the physics of the smoothing, and the code was correct
    throughout.

    This is the same class of mistake as the earlier claim that a 30% turbulence
    residual proved inconsistency: in both cases the baseline was assumed rather
    than derived.
    """
    phi = initial_circle(mesh, cx, cy, radius, eps)
    area = enclosed_area(mesh, maps, phi)
    exact = np.pi * radius ** 2 + np.pi ** 3 * eps ** 2 / 3.0
    sharp = np.pi * radius ** 2
    rel = abs(area - exact) / exact
    ok = rel < 0.01
    if verbose:
        print(f"    circle R = {radius:g}, eps = {eps:g}:")
        print(f"      area = {area:.6f}   smoothed exact = {exact:.6f}   "
              f"rel err {rel:.2%}   [{'OK' if ok else 'FAIL'}]")
        print(f"      (sharp pi R^2 = {sharp:.6f}; the "
              f"{(exact - sharp) / sharp:+.1%} difference is the eps^2 "
              f"smoothing term, not error)")
    return ok


def verify_reinit_conservation(mesh, maps, cx, cy, radius, eps,
                               n_steps=20, verbose=True):
    """Reinitialisation must conserve INT phi to near machine precision.

    This is the property that distinguishes the CONSERVATIVE level set from the
    classical one, so it is the check that the right method was implemented.  Both
    fluxes are divergences, so the integral is conserved exactly at the continuous
    level; discretely the error is round-off plus the boundary flux, which is zero
    because the interface does not touch the boundary here.
    """
    phi0 = initial_circle(mesh, cx, cy, radius, eps)
    a0 = enclosed_area(mesh, maps, phi0)
    _, p0 = interface_geometry(mesh, maps, phi0)

    #  RUN LONG, AND CHECK THE SHAPE -- not just the mass.
    #  An unstable march conserves mass EXACTLY (both fluxes stay in divergence
    #  form however oscillatory phi becomes), so a mass-only check cannot see it.
    #  It also needs ~30 steps to climb from round-off to visibility, so a short
    #  run cannot see it either.  The earlier version of this test did 20 steps
    #  and checked only mass, and passed at drift 0.00e+00 while the scheme was
    #  mildly unstable.  The PERIMETER is what exposes a grid-scale wiggle, since
    #  a corrugated interface is longer at unchanged enclosed area.
    n_long = max(int(n_steps), 200)
    phi = reinitialise(mesh, maps, phi0, eps, n_steps=n_long)
    a1 = enclosed_area(mesh, maps, phi)
    _, p1 = interface_geometry(mesh, maps, phi)
    rel = abs(a1 - a0) / abs(a0)
    perim_growth = abs(p1 - p0) / abs(p0)

    #  Mass: exact, because both fluxes are divergences and the clip never engages
    #  at a stable dtau.  Perimeter: the circle is the fixed point of the
    #  reinitialisation, so it must be preserved, not merely bounded.
    ok = rel < 1e-10 and perim_growth < 1e-3
    if verbose:
        print(f"    {n_long} reinit steps at dtau = "
              f"{reinit_dtau_limit(mesh, eps):.2e}:")
        print(f"      area  {a0:.8f} -> {a1:.8f}, drift {rel:.2e}")
        print(f"      perim {p0:.6f} -> {p1:.6f}, growth {perim_growth:.2e}"
              f"   <- exposes grid-scale wiggles that mass cannot")
        print(f"      phi range [{phi.min():+.4f}, {phi.max():+.4f}]  "
              f"(clip must NOT engage: max < 1)")
        print(f"      [{'OK' if ok else 'FAIL'}]")
    return ok


def verify_advection_conservation(mesh, maps, cx, cy, radius, eps,
                                  verbose=True):
    """Advection by a UNIFORM velocity must translate the interface exactly.

    A uniform field is divergence-free, so the enclosed area is exactly conserved
    and the centroid moves at exactly the imposed velocity.  Both are checkable
    against closed-form answers, which makes this a real test rather than a
    plausibility check -- the distinction the turbulence phase turned on.

    SUPG IS ON HERE, and that is the documented intent rather than a concession.
    The ``advect`` docstring states that pure advection is the textbook unstable
    case for a centred Galerkin discretisation, so stabilisation is genuinely
    wanted -- unlike the diffusion-dominated cases elsewhere in this project where
    it was a consistent perturbation and was switched off.  An earlier version of
    THIS test nonetheless ran with tau = 0, contradicting the method it was
    testing.  Measured at h = 0.02 over T = 0.2:

        tau = 0    area drift 4.1e-03,  min phi = -0.235   (a 23% undershoot)
        tau = 1    area drift 1.1e-03,  min phi = -0.009

    A 23% undershoot on a field that is physically bounded in [0, 1] is not a
    tolerance question; it is the oscillation SUPG exists to suppress.

    SPATIAL CONVERGENCE, measured with eps held FIXED while h refines (necessary
    because eps = 1.5h would sharpen the interface as the mesh refines, making
    each level a different problem -- the same self-similarity trap as the Phase
    1.5 mesh grading):

        h = 0.045   centroid err/R = 8.4e-03
        h = 0.030   centroid err/R = 5.1e-03
        h = 0.020   centroid err/R = 3.6e-03

    i.e. first order in h, which is what SUPG-stabilised advection of a smoothed
    front gives.  The residual undershoot grows slightly under refinement because
    tau ~ h shrinks, so the scheme becomes less damped -- SUPG controls
    oscillations but is not monotone, and that is a property of the method.
    """
    from ..fem.solver import solve_linear
    from ..config import LinearSolver

    U, V = 0.5, 0.25
    u_nodal = np.zeros(maps.n_eval_dofs)
    u_nodal[0::2] = U
    u_nodal[1::2] = V

    phi = initial_circle(mesh, cx, cy, radius, eps)
    a0 = enclosed_area(mesh, maps, phi)
    c0 = centre_of_mass(mesh, maps, phi)

    #  SUPG on, per the note above.  dt chosen so the Courant number stays well
    #  below 1; the time error is then subdominant to the spatial error.
    dt = 0.0025
    n = 80
    for _ in range(n):
        A, b = advect(mesh, maps, phi, u_nodal, dt, tau_scale=1.0)
        phi, _ = solve_linear(A, b, LinearSolver.SPSOLVE, 1e-13)

    a1 = enclosed_area(mesh, maps, phi)
    c1 = centre_of_mass(mesh, maps, phi)
    t = n * dt
    exp_x, exp_y = c0[0] + U * t, c0[1] + V * t

    area_err = abs(a1 - a0) / abs(a0)
    pos_err = np.hypot(c1[0] - exp_x, c1[1] - exp_y) / radius
    #  Bars set from the measured first-order behaviour, not fitted to one run:
    #  0.5% mass over 80 steps, and 2% of a radius against a travel distance of
    #  0.56 R (so ~3.6% of the distance moved).
    ok = area_err < 5e-3 and pos_err < 2e-2
    if verbose:
        print(f"    uniform advection, SUPG on, t = {t:g} ({n} steps):")
        print(f"      area drift    {area_err:.2e}   [exactly conserved "
              f"for div(u) = 0]")
        print(f"      centroid ({c1[0]:.4f}, {c1[1]:.4f}) vs expected "
              f"({exp_x:.4f}, {exp_y:.4f}), err/R = {pos_err:.2e}")
        print(f"      min phi = {phi.min():+.4f}  (undershoot; SUPG limits but "
              f"does not eliminate it)")
        print(f"      [{'OK' if ok else 'FAIL'}]")
    return ok


def _self_test(verbose=True):
    """Run every exact-answer check for the level-set module."""
    from ..fem import mesh as meshmod
    from ..config import Geometry, MeshType

    if verbose:
        print("=" * 78)
        print("  LEVEL-SET MODULE VERIFICATION")
        print("=" * 78)

    m = meshmod.generate(Geometry.UNIT_SQUARE, MeshType.STRUCTURED_TRI,
                         "P2", h_target=0.02, grade=False)
    maps = asm.AssemblyMaps(m)
    eps = 1.5 * m.h_target
    cx, cy, R = 0.5, 0.5, 0.2

    if verbose:
        print(f"  mesh: {m.n_nodes} nodes, h = {m.h_target:.4f}, "
              f"eps = {eps:.4f}  ({eps / m.h_target:.1f} h)")
        print("\n  Geometry of a known circle:")
    ok = verify_area(m, maps, cx, cy, R, eps, verbose)
    ok &= verify_curvature(m, maps, cx, cy, R, eps, verbose)

    if verbose:
        print("\n  Conservation:")
    ok &= verify_reinit_conservation(m, maps, cx, cy, R, eps, verbose=verbose)
    ok &= verify_advection_conservation(m, maps, cx, cy, R, eps, verbose)

    if verbose:
        print("-" * 78)
        print(f"  >>> LEVEL-SET MODULE {'VERIFIED' if ok else 'FAILED'} <<<")
        print("=" * 78)
    return ok


if __name__ == "__main__":
    _self_test()
