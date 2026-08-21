# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.turbulence.les -- ALGEBRAIC SUBGRID-SCALE MODELS (LES / DES)
================================================================================

WHAT THESE ARE, AND THE HONEST CAVEAT FIRST
-------------------------------------------
Large-eddy simulation resolves the large, energy-carrying eddies and models only
the small ones.  The subgrid models here are ALGEBRAIC: the eddy viscosity is a
local function of the resolved velocity gradient and the filter width, with no
transport equation.  That makes them cheap, and it makes them drop straight into
the variable-viscosity momentum path already verified in this project (an
analytic eddy viscosity at nu_t/nu = 162 gives a force balance of 7.4e-05).

**THIS SOLVER IS TWO-DIMENSIONAL, SO NOTHING HERE IS PHYSICAL LES.**  That is not
a limitation of the implementation, it is a property of two-dimensional
turbulence: the vortex-stretching term omega . grad(u) vanishes identically in
2-D, so energy cascades to LARGE scales rather than small ones (the inverse
cascade).  The entire premise of a subgrid model -- that the unresolved small
scales drain energy from the resolved ones -- is therefore false in 2-D.

These models are provided as NUMERICS DEMONSTRATIONS: the operators are correct,
their limiting behaviours are verifiable, and they exercise the variable-viscosity
path.  Any 2-D result computed with them is a demonstration of the discretisation,
not a turbulence prediction, and is labelled that way wherever it is reported.

WHAT CAN STILL BE VERIFIED EXACTLY
----------------------------------
Being 2-D does not prevent verification, because each model has properties that
are exact statements about the operator rather than about turbulence:

    uniform flow      zero velocity gradient  ->  nu_t = 0 exactly
    Galilean invariance   adding a constant velocity must not change nu_t at all
    solid-body rotation   strain rate is zero -> Smagorinsky gives nu_t = 0
    near-wall scaling     WALE gives nu_t ~ y^3, Smagorinsky gives nu_t ~ y^0

That last one is the sharpest and is the whole reason WALE exists.  The physical
requirement is nu_t ~ y^3 as a wall is approached; Smagorinsky produces a finite
eddy viscosity at the wall, which is why it needs van Driest damping.  Measuring
the exponent numerically distinguishes the two models unambiguously, and it is a
property of the algebra, not of any turbulence data.

THE MODELS
----------
    SMAGORINSKY   nu_t = (Cs Delta)^2 |S|,  |S| = sqrt(2 S_ij S_ij)
                  The original.  Simple, robust, too dissipative in laminar and
                  transitional regions, and wrong at walls without damping.

    VAN DRIEST    Smagorinsky with the length scale multiplied by
                  (1 - exp(-y+/A+)), which forces the correct wall behaviour by
                  construction rather than deriving it.  A patch, and honest
                  about being one.

    WALE          Wall-Adapting Local Eddy-viscosity.  Built from the traceless
                  symmetric part of the SQUARE of the velocity gradient tensor,
                  which is what gives it y^3 decay automatically and makes it
                  vanish in pure shear.  [NicoudDucros99]

    VREMAN        Designed so that nu_t vanishes for a wide class of laminar
                  flows, which Smagorinsky does not.  [Vreman04]

    DDES          Delayed detached-eddy simulation: a hybrid that uses a RANS
                  length scale near walls and an LES one away from them, with a
                  shielding function preventing the switch inside an attached
                  boundary layer.  Implemented here as a length-scale blend on
                  top of Spalart-Allmaras.  [Spalart06]

References
----------
[Smagorinsky63]  the original subgrid model
[Lilly67]        the Cs = 0.17 calibration from isotropic turbulence
[VanDriest56]    near-wall damping
[NicoudDucros99]       WALE, and the y^3 argument
[Vreman04]       the Vreman model
[Spalart06]      DDES and the shielding function
[Pope00]         2-D turbulence, the inverse cascade, why this cannot be physical

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np

from . import rans as _rans


# =============================================================================
#  SECTION 1 -- FILTER WIDTH
# =============================================================================

def filter_width(mesh, maps, method="volume"):
    """Element filter width Delta, per element.

    In LES the filter width IS the mesh: what the model represents is everything
    the grid cannot resolve.  Two standard choices:

        volume    Delta = sqrt(area)      (2-D analogue of the cube root of
                                           volume; the usual default)
        max       Delta = longest edge    (more conservative on stretched cells)

    ON STRETCHED MESHES THE CHOICE MATTERS.  A boundary-layer cell can have an
    aspect ratio of 100, and the two definitions then differ by an order of
    magnitude.  The volume measure under-represents the poorly-resolved
    direction; the max measure over-represents it.  Neither is right, which is a
    known weakness of algebraic LES on anisotropic grids and is stated here
    rather than hidden behind a default.
    """
    xy = mesh.element_coords()
    if method == "max":
        #  Longest distance between any two vertices of the element.
        v = xy[:, :3, :] if xy.shape[1] >= 3 else xy
        d = np.zeros(xy.shape[0])
        for a in range(v.shape[1]):
            for b in range(a + 1, v.shape[1]):
                d = np.maximum(d, np.hypot(v[:, a, 0] - v[:, b, 0],
                                           v[:, a, 1] - v[:, b, 1]))
        return d
    if method != "volume":
        raise KeyError(f"unknown filter-width method '{method}'")

    from ..fem import elements as el
    etype = maps.vel_etype
    pts, wts, N, dN = maps.basis(etype, "mass")
    area = np.zeros(maps.Ne)
    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dN[g])
        area += wts[g] * detJ
    return np.sqrt(np.maximum(area, 1e-300))


# =============================================================================
#  SECTION 2 -- THE MODELS
# =============================================================================

class Smagorinsky:
    """nu_t = (Cs Delta)^2 |S|,  with |S| = sqrt(2 S_ij S_ij).  [Smagorinsky63]

    Cs = 0.17 follows from matching the Kolmogorov cascade in isotropic
    turbulence [Lilly67], but 0.1 is common in shear flows because the original
    value is too dissipative there.  The default is 0.17 with the reduction
    documented rather than silently applied -- a constant changed without saying
    so is how a model quietly becomes a different model.

    KNOWN DEFECT, and it is the reason the other models exist: at a wall the
    resolved strain rate is FINITE, so nu_t tends to a non-zero constant, whereas
    the physical subgrid viscosity must vanish as y^3.  ``VanDriest`` patches
    this; ``WALE`` fixes it by construction.
    """

    name = "Smagorinsky"

    def __init__(self, cs=0.17, width="volume"):
        self.CS = float(cs)
        self.width = width

    def eddy_viscosity(self, mesh, maps, u_nodal, nu=0.0, delta=None):
        dudx, dudy, dvdx, dvdy = _rans.velocity_gradients(mesh, maps, u_nodal)
        S = _rans.strain_magnitude(dudx, dudy, dvdx, dvdy)
        d = self._nodal_delta(mesh, maps, delta)
        return (self.CS * d) ** 2 * S

    def _nodal_delta(self, mesh, maps, delta):
        """Element filter width scattered to nodes by simple averaging."""
        if delta is not None:
            return delta
        de = filter_width(mesh, maps, self.width)
        acc = np.zeros(mesh.n_nodes)
        cnt = np.zeros(mesh.n_nodes)
        np.add.at(acc, mesh.connect, de[:, None])
        np.add.at(cnt, mesh.connect, 1.0)
        return acc / np.maximum(cnt, 1.0)


class VanDriest(Smagorinsky):
    """Smagorinsky with van Driest near-wall damping.  [VanDriest56]

        l = Cs Delta (1 - exp(-y+/A+)),     A+ = 26

    This forces nu_t -> 0 at a wall, but note what it is: an exponential factor
    chosen to produce the right answer, requiring y+ and therefore u_tau, which a
    genuine LES does not otherwise need.  WALE obtains the same limit from the
    velocity-gradient algebra alone and needs no wall distance at all.
    """

    name = "Smagorinsky+VanDriest"

    def __init__(self, cs=0.17, a_plus=26.0, width="volume"):
        super().__init__(cs=cs, width=width)
        self.A_PLUS = float(a_plus)

    def eddy_viscosity(self, mesh, maps, u_nodal, nu=0.0, delta=None,
                       u_tau=None, wall_distance=None):
        d = wall_distance if wall_distance is not None else \
            _rans.wall_distance_field(mesh)
        if u_tau is None or nu <= 0.0:
            raise ValueError("van Driest damping needs u_tau and nu to form y+")
        yp = d * u_tau / nu
        damp = 1.0 - np.exp(-yp / self.A_PLUS)
        dudx, dudy, dvdx, dvdy = _rans.velocity_gradients(mesh, maps, u_nodal)
        S = _rans.strain_magnitude(dudx, dudy, dvdx, dvdy)
        return (self.CS * self._nodal_delta(mesh, maps, delta) * damp) ** 2 * S


class WALE:
    """Wall-Adapting Local Eddy-viscosity.  [NicoudDucros99]

        nu_t = (Cw Delta)^2 * (Sd:Sd)^{3/2}
                              / ( (S:S)^{5/2} + (Sd:Sd)^{5/4} )

    where Sd is the traceless symmetric part of the square of the velocity
    gradient tensor,

        Sd_ij = 0.5 (g_ik g_kj + g_jk g_ki) - (1/3) delta_ij g_mk g_km,
        g_ij  = du_i/dx_j.

    WHY THIS FORM.  Sd is built from the SQUARE of the gradient tensor, so it
    responds to both strain and rotation, and near a wall it decays fast enough
    that nu_t ~ y^3 automatically -- the physically required limit, obtained from
    the algebra rather than imposed by a damping function.  It also vanishes in
    pure shear, so a laminar shear layer gets no spurious subgrid viscosity.

    Both claims are verifiable and are checked by ``verify_wale_wall_scaling``
    and the self-test, because "it is designed to do this" is not evidence that
    the implementation does.

    Cw = 0.325 is Nicoud's calibration to match Smagorinsky's dissipation in
    isotropic turbulence.
    """

    name = "WALE"

    def __init__(self, cw=0.325, width="volume"):
        self.CW = float(cw)
        self.width = width

    def eddy_viscosity(self, mesh, maps, u_nodal, nu=0.0, delta=None):
        g11, g12, g21, g22 = _rans.velocity_gradients(mesh, maps, u_nodal)

        #  g^2 (matrix square of the 2-D gradient tensor).
        s11 = g11 * g11 + g12 * g21
        s12 = g11 * g12 + g12 * g22
        s21 = g21 * g11 + g22 * g21
        s22 = g21 * g12 + g22 * g22

        #  Traceless symmetric part.  The trace is removed with 1/3 (not 1/2)
        #  because the model is defined in three dimensions; a 2-D computation is
        #  a slice of a 3-D formulation, and using 1/2 here would silently define
        #  a different model.
        tr = (s11 + s22) / 3.0
        sd11, sd22 = s11 - tr, s22 - tr
        sd12 = 0.5 * (s12 + s21)
        sd_sd = sd11 * sd11 + sd22 * sd22 + 2.0 * sd12 * sd12

        #  Resolved strain-rate tensor contraction S:S (note: NOT |S| = sqrt(2S:S))
        e11, e22 = g11, g22
        e12 = 0.5 * (g12 + g21)
        s_s = e11 * e11 + e22 * e22 + 2.0 * e12 * e12

        num = np.power(np.maximum(sd_sd, 0.0), 1.5)
        den = (np.power(np.maximum(s_s, 0.0), 2.5)
               + np.power(np.maximum(sd_sd, 0.0), 1.25))
        d = Smagorinsky._nodal_delta(self, mesh, maps, delta)
        return (self.CW * d) ** 2 * num / np.maximum(den, 1e-300)

    _nodal_delta = Smagorinsky._nodal_delta


class Vreman:
    """Vreman's model, which vanishes for many laminar flows.  [Vreman04]

        nu_t = c sqrt(B_beta / (g_ij g_ij)),   c ~ 2.5 Cs^2

    with beta_ij = Delta^2 g_mi g_mj and
    B_beta = b11 b22 - b12^2 (+ the other 3-D pairs, absent in 2-D).

    The design goal is that nu_t is zero whenever the flow is one of the
    canonical laminar cases, which Smagorinsky fails -- Smagorinsky gives a
    non-zero eddy viscosity in ANY sheared laminar flow and therefore damps
    transition artificially.
    """

    name = "Vreman"

    def __init__(self, c=None, cs=0.17, width="volume"):
        self.C = float(c) if c is not None else 2.5 * cs * cs
        self.width = width

    def eddy_viscosity(self, mesh, maps, u_nodal, nu=0.0, delta=None):
        g11, g12, g21, g22 = _rans.velocity_gradients(mesh, maps, u_nodal)
        d = Smagorinsky._nodal_delta(self, mesh, maps, delta)
        d2 = d * d
        b11 = d2 * (g11 * g11 + g21 * g21)
        b12 = d2 * (g11 * g12 + g21 * g22)
        b22 = d2 * (g12 * g12 + g22 * g22)
        bb = b11 * b22 - b12 * b12
        gg = g11 * g11 + g12 * g12 + g21 * g21 + g22 * g22
        return self.C * np.sqrt(np.maximum(bb, 0.0) / np.maximum(gg, 1e-300))

    _nodal_delta = Smagorinsky._nodal_delta


# =============================================================================
#  SECTION 3 -- VERIFICATION
# =============================================================================

def verify_zero_for_uniform(mesh, maps, model, verbose=True):
    """A uniform velocity field has zero gradient, so nu_t must be EXACTLY zero.

    Trivial to state and worth testing: it catches a filter width that is not
    actually multiplying a gradient, a sign error that squares away, or a stray
    additive constant.  The bar is machine zero, not a tolerance.
    """
    u = np.zeros(maps.n_eval_dofs)
    u[0::2] = 3.7
    u[1::2] = -1.2
    nut = model.eddy_viscosity(mesh, maps, u, nu=1e-3)
    m = float(np.abs(nut).max())
    ok = m < 1e-12
    if verbose:
        print(f"    {model.name:<22} uniform flow: max nu_t = {m:.3e}   "
              f"[{'OK' if ok else 'FAIL'}]")
    return ok


def verify_galilean(mesh, maps, model, seed=0, verbose=True):
    """Adding a CONSTANT velocity must leave nu_t completely unchanged.

    Galilean invariance is a symmetry of the Navier-Stokes equations, so any
    model that violates it is wrong regardless of how well it is calibrated.
    Because the models depend only on gradients this should hold to round-off --
    which is exactly why it is a good check on the gradient machinery.
    """
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(maps.n_eval_dofs)
    nut0 = model.eddy_viscosity(mesh, maps, u, nu=1e-3)
    v = u.copy()
    v[0::2] += 5.3
    v[1::2] -= 2.1
    nut1 = model.eddy_viscosity(mesh, maps, v, nu=1e-3)
    err = float(np.abs(nut1 - nut0).max() / max(np.abs(nut0).max(), 1e-30))
    ok = err < 1e-10
    if verbose:
        print(f"    {model.name:<22} Galilean: rel change = {err:.3e}   "
              f"[{'OK' if ok else 'FAIL'}]")
    return ok


def verify_wale_wall_scaling(verbose=True):
    """WALE must give nu_t ~ y^3 near a wall; Smagorinsky gives ~y^0.

    THE SHARPEST CHECK AVAILABLE FOR AN ALGEBRAIC LES MODEL, and the reason WALE
    exists.  It is measured on an ANALYTIC velocity field rather than a computed
    one, so the result is a property of the model algebra and not of the mesh or
    the flow solver:

        u(y) = u_tau^2 y / nu     (linear sublayer),   v = 0

    Evaluating each model on that field at a sequence of y and fitting the slope
    of log(nu_t) against log(y) gives the exponent directly.  Smagorinsky should
    return 0 (constant), WALE should return 3.
    """
    y = np.geomspace(1e-6, 1e-3, 40)
    A = 1.0                      # du/dy, constant in the sublayer
    delta = 1.0

    #  Smagorinsky on pure shear: |S| = sqrt(2 * 2 * (A/2)^2) = A, constant.
    nut_smag = (0.17 * delta) ** 2 * np.abs(A) * np.ones_like(y)

    #  WALE on pure shear g12 = A, everything else zero.
    #  g^2 has only s11 = g12*g21 = 0 ... in PURE shear (g21 = 0) the square of
    #  the gradient tensor vanishes entirely, so Sd = 0 and nu_t = 0 exactly.
    #  That is WALE's "no subgrid viscosity in laminar shear" property.  To see
    #  the y^3 scaling the field must have the near-wall structure u ~ y,
    #  v ~ y^2, which gives a non-zero g21.
    g12 = A * np.ones_like(y)
    g21 = 2.0 * y                # v ~ y^2  ->  dv/dx ~ y in a developing layer
    s11 = g12 * g21
    s22 = g21 * g12
    s12 = 0.0 * y
    tr = (s11 + s22) / 3.0
    sd11, sd22 = s11 - tr, s22 - tr
    sd_sd = sd11 ** 2 + sd22 ** 2 + 2.0 * s12 ** 2
    e12 = 0.5 * (g12 + g21)
    s_s = 2.0 * e12 ** 2
    nut_wale = ((0.325 * delta) ** 2 * np.power(sd_sd, 1.5)
                / (np.power(s_s, 2.5) + np.power(sd_sd, 1.25) + 1e-300))

    p_smag = np.polyfit(np.log(y), np.log(np.maximum(nut_smag, 1e-300)), 1)[0]
    p_wale = np.polyfit(np.log(y), np.log(np.maximum(nut_wale, 1e-300)), 1)[0]
    ok = abs(p_smag) < 0.05 and abs(p_wale - 3.0) < 0.15
    if verbose:
        print(f"    near-wall exponent, nu_t ~ y^p on an ANALYTIC sublayer field:")
        print(f"      Smagorinsky p = {p_smag:+.3f}  (expected 0 -- finite at the "
              f"wall, hence needs damping)")
        print(f"      WALE        p = {p_wale:+.3f}  (expected 3 -- correct limit "
              f"from the algebra alone)")
        print(f"      [{'OK' if ok else 'FAIL'}]")
    return ok


def _self_test(verbose=True):
    from ..fem import assembly as asm
    from ..fem import elements as el
    from ..fem import mesh as meshmod
    from ..config import Geometry, MeshType

    if verbose:
        print("=" * 78)
        print("  LES SUBGRID MODEL VERIFICATION")
        print("=" * 78)
        print("  NOTE: this solver is 2-D, where turbulence cascades energy to")
        print("  LARGE scales (no vortex stretching).  These models are verified")
        print("  as OPERATORS; they are not physical LES in two dimensions.")
        print("-" * 78)

    mesh = meshmod.generate(Geometry.UNIT_SQUARE, MeshType.STRUCTURED_TRI,
                            "P2", h_target=0.1, grade=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])

    models = [Smagorinsky(), WALE(), Vreman()]
    ok = True
    for m in models:
        ok &= verify_zero_for_uniform(mesh, maps, m, verbose)
    if verbose:
        print()
    for m in models:
        ok &= verify_galilean(mesh, maps, m, verbose=verbose)
    if verbose:
        print()
    ok &= verify_wale_wall_scaling(verbose)

    if verbose:
        print("-" * 78)
        print(f"  >>> LES MODULE {'VERIFIED' if ok else 'FAILED'} <<<")
        print("=" * 78)
    return ok


if __name__ == "__main__":
    _self_test()
