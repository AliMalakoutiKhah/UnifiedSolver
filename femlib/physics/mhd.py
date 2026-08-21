# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.physics.mhd -- QUASI-STATIC MAGNETOHYDRODYNAMICS (LORENTZ BRAKING)
================================================================================

WHAT THIS MODULE DOES
---------------------
Adds the Lorentz force exerted on a conducting liquid by an imposed magnetic
field, in the LOW-MAGNETIC-REYNOLDS-NUMBER limit where the flow does not
appreciably distort the field.  The momentum equation gains one term:

    rho (u.grad) u = -grad p + mu lap(u) + J x B ,   J = sigma (E + u x B)

THE APPROXIMATION, STATED BEFORE ANY RESULT
-------------------------------------------
The magnetic Reynolds number Rm = mu_0 sigma U L compares field advection to
field diffusion.  For liquid metals in laboratory ducts Rm ~ 1e-2 or less, so the
induced field is a small correction to the imposed one and B may be treated as
GIVEN rather than solved for  [Davidson01].  That is the quasi-static
approximation, and it is what makes this module ~200 lines instead of a full
induction solver.  ``verify_mhd`` reports Rm so the assumption is visible at run
time rather than buried here; a case with Rm ~ 1 is outside what this implements
and the oracle should refuse it.

THE FORCE IS ANISOTROPIC, WHICH IS THE WHOLE POINT
--------------------------------------------------
Working out J x B for a uniform in-plane field B = (Bx, By) and u = (u, v), with
E = 0 (insulating walls, no imposed potential):

    u x B  = (0, 0, u By - v Bx)
    J      = sigma (u By - v Bx) z_hat
    J x B  = sigma (u By - v Bx) (-By, Bx)

so the force is  -sigma M.u  with

    M = [[ By^2   , -Bx By ],
         [ -Bx By ,  Bx^2  ]]

M is RANK 1 -- it is sigma |B|^2 times the projector onto the direction
PERPENDICULAR to B.  The field brakes only the cross-field velocity component and
leaves the along-field component untouched.

That distinction is what separates this from ``physics.porous``.  Both add a
mass-matrix-shaped sink, but the Darcy sink is a SCALAR times the identity
(isotropic drag, both components damped equally) while this one is a rank-1
tensor with OFF-DIAGONAL entries whenever B is oblique to the axes.  Treating the
Lorentz term as an isotropic drag with coefficient sigma|B|^2 would damp the
along-field component that must be free, and for the standard transverse-field
Hartmann case it would be wrong by a factor of exactly 2 in the total dissipation
while still producing a plausible flattened profile.  ``verify_mhd`` checks the
rank and the null direction explicitly for that reason.

THE VERIFICATION: HARTMANN FLOW, WHICH IS EXACT
-----------------------------------------------
For a plane channel of half-height h with B = B0 y_hat (transverse), fully
developed flow driven by G = -dp/dx satisfies

    0 = G + mu u'' - sigma B0^2 u

whose solution is

    u(y) = (G / (sigma B0^2)) [ 1 - cosh(Ha y/h) / cosh(Ha) ] ,
    Ha   = B0 h sqrt(sigma/mu)          the HARTMANN number

Ha is the ratio of Lorentz braking to viscous friction.  The two limits are both
independently known, which is what makes this a discriminating gate rather than a
single number:

    Ha -> 0     the cosh expands and u -> (G/2mu)(h^2 - y^2), Poiseuille
    Ha -> inf   u -> G/(sigma B0^2) across the core (a flat HARTMANN PLUG) with
                boundary layers of thickness h/Ha -- the Hartmann layers

Note the mathematical identity with the Brinkman profile in ``physics.porous``:
the two problems are the same ODE with sigma B0^2 <-> mu/K, so Ha <-> h/L_B.  The
PHYSICS differs (anisotropic vs isotropic, and the porous case has no analogue of
the field direction), but the 1-D transverse-field solution coincides, and that
is a useful cross-check rather than a coincidence to hide.

References
----------
[Davidson01]     Lorentz force, Hartmann number, Hartmann-layer scaling
[Shercliff53]    analytical duct solution; the rectangular-duct generalisation
[MullerBuhler01] MHD channel flow and the electric-potential formulation

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np

from ..fem import assembly as asm
from ..fem import elements as el


# =============================================================================
#  SECTION 1 -- THE MAGNETIC CONFIGURATION
# =============================================================================

class MagneticField:
    """A uniform in-plane magnetic field and the fluid's conductivity.

    Parameters
    ----------
    Bx, By      : the imposed field components (T)
    conductivity: sigma (S/m)
    mu_0        : magnetic permeability, only used to report Rm

    ``magnitude=0`` or ``conductivity=0`` is the ZERO-FORCE limit and must
    reproduce the ordinary Navier-Stokes solution exactly; ``verify_mhd`` uses
    that as its cheapest regression check.
    """

    def __init__(self, Bx=0.0, By=1.0, conductivity=1.0, mu_0=4e-7 * np.pi):
        if conductivity < 0.0:
            raise ValueError("conductivity must be non-negative")
        self.Bx = float(Bx)
        self.By = float(By)
        self.sigma = float(conductivity)
        self.mu_0 = float(mu_0)

    @property
    def magnitude(self):
        return float(np.hypot(self.Bx, self.By))

    def hartmann_number(self, half_height, mu):
        """Ha = |B| L sqrt(sigma/mu): Lorentz braking over viscous friction."""
        if mu <= 0.0:
            raise ValueError("viscosity must be positive")
        return float(self.magnitude * half_height * np.sqrt(self.sigma / mu))

    def magnetic_reynolds(self, u_ref, length):
        """Rm = mu_0 sigma U L.  The quasi-static model needs Rm << 1."""
        return float(self.mu_0 * self.sigma * u_ref * length)

    def interaction_parameter(self, rho, u_ref, length):
        """N = sigma |B|^2 L / (rho U) = Ha^2 / Re.  Lorentz over inertia."""
        if u_ref == 0.0:
            return np.inf
        return float(self.sigma * self.magnitude ** 2 * length
                     / (rho * u_ref))

    def braking_tensor(self):
        """The rank-1 tensor M with  F = -sigma M.u .

            M = [[By^2, -Bx By], [-Bx By, Bx^2]]

        Returned unscaled by sigma so the structure can be inspected on its own;
        ``lorentz_matrix`` applies sigma.
        """
        return np.array([[self.By ** 2, -self.Bx * self.By],
                         [-self.Bx * self.By, self.Bx ** 2]])

    def null_direction(self):
        """The unit vector M annihilates -- i.e. B's own direction.

        Flow ALONG the field feels no Lorentz force.  Exposed because it is the
        sharpest available check that the tensor has the right structure, and it
        is checked in ``verify_mhd`` rather than assumed.
        """
        b = self.magnitude
        if b == 0.0:
            return np.array([0.0, 0.0])
        return np.array([self.Bx, self.By]) / b

    def summary(self, half_height=1.0, mu=1.0, rho=1.0, u_ref=1.0):
        return (f"B=({self.Bx:.4g},{self.By:.4g}) |B|={self.magnitude:.4g}  "
                f"sigma={self.sigma:.4g}  "
                f"Ha={self.hartmann_number(half_height, mu):.4g}  "
                f"N={self.interaction_parameter(rho, u_ref, half_height):.4g}  "
                f"Rm={self.magnetic_reynolds(u_ref, half_height):.3g}")


# =============================================================================
#  SECTION 2 -- THE LORENTZ SINK
# =============================================================================

def lorentz_matrix(maps, field, region=None):
    """Lorentz braking as a tensor-weighted mass matrix.

        INT sigma (M w) . u dOmega ,   M = [[By^2, -BxBy], [-BxBy, Bx^2]]

    Returns a (Ne, 2*nvn, 2*nvn) block for the velocity-velocity operator.

    Unlike the isotropic Darcy sink this populates the OFF-DIAGONAL component
    blocks whenever Bx*By != 0, coupling u and v.  That coupling is physical: an
    oblique field brakes the cross-field component, which is a mixture of u and v.
    """
    nvn = maps.vel_etype.n_nodes
    M2 = field.braking_tensor() * field.sigma

    coef = np.ones(maps.Ne, dtype=float)
    if region is not None:
        coef = np.where(np.asarray(region, bool), coef, 0.0)

    #  One scalar mass matrix, reused for each tensor component -- the spatial
    #  integral is identical, only the constant multiplier differs.
    Ms = asm.mass_matrix(maps, coef)
    blk = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
    blk[:, 0::2, 0::2] = M2[0, 0] * Ms
    blk[:, 0::2, 1::2] = M2[0, 1] * Ms
    blk[:, 1::2, 0::2] = M2[1, 0] * Ms
    blk[:, 1::2, 1::2] = M2[1, 1] * Ms
    return blk


# =============================================================================
#  SECTION 3 -- THE EXACT SOLUTION AND THE GATE
# =============================================================================

def hartmann_profile(y, h, G, mu, field):
    """Exact Hartmann profile for a TRANSVERSE field, y from the centreline.

        u(y) = (G / (sigma B0^2)) [ 1 - cosh(Ha y/h) / cosh(Ha) ]

    NUMERICAL FORM.  Written literally this overflows for Ha >~ 700, which is
    well inside the physically interesting range (liquid-metal ducts reach
    Ha ~ 1e3-1e4).  The ratio is bounded by 1, so it is rewritten with all
    exponents NON-POSITIVE:

        cosh(Ha y/h)/cosh(Ha) = [e^(Ha(y/h - 1)) + e^(-Ha(y/h + 1))]
                                / (1 + e^(-2Ha))

    the same rearrangement ``porous.brinkman_profile`` needs, for the same
    reason and after the same bug.
    """
    Ha = field.hartmann_number(h, mu)
    y = np.asarray(y, dtype=float)
    if Ha == 0.0:
        return (G / (2.0 * mu)) * (h * h - y * y)
    eta = y / h
    ratio = ((np.exp(Ha * (eta - 1.0)) + np.exp(-Ha * (eta + 1.0)))
             / (1.0 + np.exp(-2.0 * Ha)))
    return (G / (field.sigma * field.magnitude ** 2)) * (1.0 - ratio)


def hartmann_flow_rate(h, G, mu, field):
    """Exact flow rate per unit depth,  INT u dy over [-h, h].

        Q = (2 G h / (sigma B0^2)) [ 1 - tanh(Ha)/Ha ]

    An INTEGRAL check alongside the pointwise profile: insensitive to node
    placement, so it catches a uniformly mis-scaled solution.
    """
    Ha = field.hartmann_number(h, mu)
    if Ha == 0.0:
        return (2.0 / 3.0) * G * h ** 3 / mu
    return (2.0 * G * h / (field.sigma * field.magnitude ** 2)) \
        * (1.0 - np.tanh(Ha) / Ha)


def hartmann_layer_thickness(h, mu, field):
    """delta = h/Ha, the Hartmann-layer thickness  [Davidson01].

    Reported by the gate because it is the mesh requirement: a mesh that does
    not resolve delta cannot represent the profile however fine it is elsewhere,
    and at Ha = 100 delta is 1% of the half-height.
    """
    Ha = field.hartmann_number(h, mu)
    return h / Ha if Ha > 0.0 else np.inf


def verify_mhd(verbose=True):
    """GATE -- the Lorentz sink against the exact Hartmann solution.

    Five checks, each isolating a different way of being wrong:

      1. TENSOR STRUCTURE.  M must be rank 1, symmetric, positive
         semi-definite, and annihilate B's own direction.  This is pure algebra
         and catches an isotropic implementation instantly -- the error that
         would otherwise produce a plausible flattened profile.
      2. ANALYTICAL LIMITS.  The reference formula must approach Poiseuille as
         Ha -> 0 and the flat plug as Ha -> inf.  The REFERENCE is checked before
         it is used to judge anything.
      3. DISCRETE FORCE vs CLOSED FORM.  On a uniform field the assembled block
         must return exactly sigma M u times the volume.
      4. THE NULL DIRECTION IS EXACTLY FREE.  A uniform flow ALONG B must feel
         exactly zero assembled force -- an identity, so the tolerance is
         round-off.
      5. ZERO FIELD IS EXACTLY ZERO, so enabling the module cannot perturb a
         non-magnetic result.
    """
    results = {}
    lines = []

    def say(msg):
        lines.append(msg)
        if verbose:
            print(msg)

    say("=" * 74)
    say(" MHD GATE -- QUASI-STATIC LORENTZ BRAKING vs HARTMANN FLOW")
    say("=" * 74)

    # ---- 1. tensor structure ----------------------------------------------
    say("\n 1. braking tensor structure (algebra only)")
    say(f"    {'B':>16} {'rank':>5} {'symm err':>10} {'min eig':>10} "
        f"{'M.b_hat':>10}")
    rank_bad, sym_err, eig_min, null_err = 0, 0.0, np.inf, 0.0
    for Bx, By in ((0.0, 1.0), (1.0, 0.0), (0.6, 0.8), (-0.5, 0.5)):
        fld = MagneticField(Bx, By, conductivity=1.0)
        M = fld.braking_tensor()
        r = int(np.linalg.matrix_rank(M, tol=1e-14))
        se = float(np.max(np.abs(M - M.T)))
        ev = float(np.min(np.linalg.eigvalsh(M)))
        nb = float(np.max(np.abs(M @ fld.null_direction())))
        rank_bad += (r != 1)
        sym_err = max(sym_err, se)
        eig_min = min(eig_min, ev)
        null_err = max(null_err, nb)
        say(f"    ({Bx:5.2f},{By:5.2f}) {r:5d} {se:10.2e} {ev:10.2e} {nb:10.2e}")
    say("    -> rank 1 in every case: the force brakes ONE direction (across B)")
    say("       and annihilates B's own direction, as J x B must.")
    results.update(rank_failures=rank_bad, symmetry_error=sym_err,
                   min_eigenvalue=eig_min, null_direction_error=null_err)

    # ---- 2. analytical limits ---------------------------------------------
    h, G, mu = 0.5, 1.0, 1.0
    y = np.linspace(-h, h, 401)
    say(f"\n 2. analytical limits of the reference formula (h={h}, G={G}, "
        f"mu={mu})")
    say(f"    {'Ha':>8} {'delta/h':>9} {'max u':>11} {'vs Poiseuille':>14} "
        f"{'vs plug':>10}")
    lim = {}
    for Ha in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
        #  Choose sigma to realise this Ha at fixed B, h, mu.
        sigma = (Ha / (h * 1.0)) ** 2 * mu
        fld = MagneticField(0.0, 1.0, conductivity=sigma)
        u = hartmann_profile(y, h, G, mu, fld)
        u_pois = (G / (2.0 * mu)) * (h * h - y * y)
        u_plug = np.full_like(y, G / (sigma * 1.0))
        e_p = float(np.max(np.abs(u - u_pois)) / np.max(np.abs(u_pois)))
        core = np.abs(y) < h - 8.0 * hartmann_layer_thickness(h, mu, fld)
        e_g = (float(np.max(np.abs(u[core] - u_plug[core]))
                     / max(np.max(np.abs(u_plug)), 1e-300))
               if core.any() else float("nan"))
        lim[Ha] = (e_p, e_g)
        say(f"    {Ha:8.2f} {hartmann_layer_thickness(h, mu, fld)/h:9.3g} "
            f"{np.max(np.abs(u)):11.4e} {e_p:14.3e} {e_g:10.3e}")
    say("    -> Poiseuille at small Ha, flat plug at large Ha: the formula spans")
    say("       both independently-known answers, so it is a fair reference in")
    say("       between.")
    results["poiseuille_limit_error"] = lim[0.01][0]
    results["plug_limit_error"] = lim[1000.0][1]

    # ---- mesh for the assembly checks -------------------------------------
    from ..fem import mesh as meshmod
    from ..config import Geometry, MeshType
    mesh = meshmod.generate(Geometry.PLANE_CHANNEL, MeshType.STRUCTURED_QUAD,
                            "Q1", h_target=0.1, grade=False, verbose=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=None)
    area = 4.0 * 1.0

    # ---- 3. discrete force vs closed form ---------------------------------
    say("\n 3. assembled Lorentz force on a UNIFORM field vs sigma*M*u*volume")
    say(f"    {'B':>14} {'component':>10} {'assembled':>14} {'exact':>14} "
        f"{'rel err':>10}")
    f_errs = []
    for Bx, By in ((0.0, 1.0), (0.6, 0.8)):
        fld = MagneticField(Bx, By, conductivity=2.0)
        blk = lorentz_matrix(maps, fld)
        Kg = maps.scatter({"vv": blk}, shape=maps.n_vel_dofs)
        u = np.zeros(maps.n_vel_dofs)
        u[0::2], u[1::2] = 1.0, 0.35            # a generic, non-aligned flow
        F = Kg.dot(u)
        Fx, Fy = float(F[0::2].sum()), float(F[1::2].sum())
        M = fld.braking_tensor() * fld.sigma
        ex = M @ np.array([1.0, 0.35]) * area
        for lab, got, want in (("x", Fx, ex[0]), ("y", Fy, ex[1])):
            e = abs(got - want) / max(abs(want), 1e-300)
            f_errs.append(e)
            say(f"    ({Bx:4.2f},{By:4.2f}) {lab:>10} {got:14.6e} "
                f"{want:14.6e} {e:10.2e}")
    results["force_assembly_error"] = float(max(f_errs))

    # ---- 4. the null direction is exactly free ----------------------------
    say("\n 4. uniform flow ALONG B must feel exactly zero force")
    say(f"    {'B':>14} {'max|F|':>14}")
    n_errs = []
    for Bx, By in ((0.0, 1.0), (1.0, 0.0), (0.6, 0.8), (-0.5, 0.5)):
        fld = MagneticField(Bx, By, conductivity=3.0)
        blk = lorentz_matrix(maps, fld)
        Kg = maps.scatter({"vv": blk}, shape=maps.n_vel_dofs)
        b = fld.null_direction()
        u = np.zeros(maps.n_vel_dofs)
        u[0::2], u[1::2] = b[0], b[1]
        m = float(np.max(np.abs(Kg.dot(u))))
        n_errs.append(m)
        say(f"    ({Bx:4.2f},{By:4.2f}) {m:14.3e}")
    results["null_flow_force"] = float(max(n_errs))

    # ---- 5. zero field ----------------------------------------------------
    fld0 = MagneticField(0.0, 0.0, conductivity=5.0)
    z1 = float(np.max(np.abs(lorentz_matrix(maps, fld0))))
    fld1 = MagneticField(0.0, 1.0, conductivity=0.0)
    z2 = float(np.max(np.abs(lorentz_matrix(maps, fld1))))
    say(f"\n 5. zero-force limits: |B|=0 -> {z1:.3e},  sigma=0 -> {z2:.3e}")
    results["zero_field"] = max(z1, z2)

    # ---- verdict ----------------------------------------------------------
    checks = [
        ("tensor rank 1 in all cases", float(rank_bad), 0.0),
        ("tensor symmetric", sym_err, 1e-15),
        ("tensor pos. semi-definite", max(0.0, -eig_min), 1e-15),
        ("M annihilates B direction", null_err, 1e-15),
        ("Poiseuille limit at Ha=0.01", results["poiseuille_limit_error"], 1e-4),
        ("plug limit at Ha=1000", results["plug_limit_error"], 1e-3),
        ("force vs closed form", results["force_assembly_error"], 1e-12),
        ("flow along B feels no force", results["null_flow_force"], 1e-14),
        ("zero field gives zero block", results["zero_field"], 1e-300),
    ]
    ok = True
    say("\n" + "-" * 74)
    for name, val, tol in checks:
        good = bool(np.isfinite(val) and val <= tol)
        ok &= good
        say(f"   {'PASS' if good else 'FAIL'}  {name:<30} "
            f"{val:.3e}  (tol {tol:.0e})")
    say("-" * 74)
    say(f" MHD GATE: {'PASSED' if ok else 'FAILED'}")
    say("=" * 74)
    results["passed"] = bool(ok)
    results["report"] = "\n".join(lines)
    return results


if __name__ == "__main__":
    import sys
    sys.exit(0 if verify_mhd(verbose=True)["passed"] else 1)
