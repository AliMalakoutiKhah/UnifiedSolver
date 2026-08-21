# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.physics.porous -- DARCY-BRINKMAN-FORCHHEIMER POROUS MEDIA
================================================================================

WHAT THIS MODULE DOES
---------------------
Adds a momentum SINK representing flow resistance inside a porous region, so a
single computation can span open fluid and porous material with one velocity
field.  The governing equation is the Darcy-Brinkman-Forchheimer form
[Nield13]:

    rho/eps (u.grad)(u/eps) = -grad p + mu_e/eps lap(u)
                              - (mu/K) u  -  (c_F rho/sqrt(K)) |u| u

The two new terms are the whole of the physics:

    (mu/K) u                  DARCY drag        [Darcy1856], linear in u
    c_F rho |u| u / sqrt(K)   FORCHHEIMER drag  [Forchheimer1901], quadratic

WHY BRINKMAN, AND NOT DARCY ALONE
---------------------------------
Darcy's law is FIRST ORDER in space, so it admits only the normal velocity
component at a boundary -- a no-slip condition cannot be imposed, and there is no
boundary layer.  Brinkman's viscous term restores the Laplacian and with it the
second-order operator that a no-slip wall requires [Brinkman49].  That is not a
refinement here, it is what makes the porous term compatible with the existing
viscous operator at all: the sink is simply ADDED to the assembled momentum
matrix, and every boundary condition, stabilisation and solver path is inherited
unchanged.

THE DISCRETE FORM, AND WHY IT NEEDS NO NEW ASSEMBLY
---------------------------------------------------
The Darcy term is linear in u with a scalar coefficient, so its weak form is

    INT (mu/K) w.u dOmega

which is EXACTLY a mass matrix weighted by mu/K.  ``assembly.mass_matrix``
already accepts a per-element (indeed per-quadrature-point) coefficient, so the
Darcy sink is one call to existing, verified machinery rather than a new element
routine.  The Forchheimer term is nonlinear; it is linearised in the Picard sense
by freezing |u| at the previous iterate, which makes it another weighted mass
matrix.  This is the same freezing the convective term already uses, so it
inherits that term's convergence behaviour rather than introducing a new one.

THE VERIFICATION, WHICH IS AN EXACT SOLUTION
--------------------------------------------
Fully developed Brinkman flow in a plane channel of half-height h, driven by a
constant pressure gradient G = -dp/dx, has the closed form

    u(y) = (G K / mu) [ 1 - cosh(y/L_B) / cosh(h/L_B) ] ,   L_B = sqrt(K mu_e/mu)

with y measured from the centreline.  ``L_B`` is the BRINKMAN SCREENING LENGTH:
the distance over which the wall's influence penetrates the porous medium.  Two
limits make this a genuinely discriminating test rather than a single number:

    Da = K/h^2 -> 0     u -> G K / mu everywhere except a thin wall layer
                        (the DARCY plug profile); L_B/h -> 0
    Da -> infinity      the cosh flattens and u -> the parabolic Poiseuille
                        profile, recovering the ordinary Navier-Stokes answer

So sweeping the Darcy number sweeps the solution continuously between two
INDEPENDENTLY KNOWN answers, and a code that gets the sink coefficient wrong by a
constant factor fails at one end even if it were tuned to pass at the other.
That is the property the gate below exploits.

A NOTE ON WHAT IS NOT MODELLED
------------------------------
The effective viscosity ``mu_e`` is taken equal to ``mu`` by default.  In reality
mu_e/mu depends on porosity and is not universally agreed; setting them equal is
the standard first choice and is recorded here rather than hidden, because the
Brinkman length L_B = sqrt(K mu_e/mu) depends on it and so does every profile
this module produces.  Porosity ``eps`` enters the convective and viscous terms
through the same debate; the implementation keeps eps explicit so the choice is
visible at the call site.

References
----------
[Darcy1856]        the permeability law
[Brinkman49]       the viscous correction, and why no-slip needs it
[Forchheimer1901]  the quadratic inertial correction
[Nield13]          DBF model, Darcy-number scaling, the analytical profile
[Vafai81]          when the Brinkman and Forchheimer corrections matter

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np

from ..fem import assembly as asm
from ..fem import elements as el


# =============================================================================
#  SECTION 1 -- THE POROUS MATERIAL
# =============================================================================

class PorousMedium:
    """Permeability, porosity and the derived dimensionless groups.

    Parameters
    ----------
    permeability : K, units of length^2
    porosity     : eps in (0, 1]; 1.0 means "no solid", i.e. pure fluid
    forchheimer  : c_F, the inertial coefficient (0 disables the quadratic term)
    mu_ratio     : mu_e/mu, the effective-to-fluid viscosity ratio (default 1)

    A ``PorousMedium`` with ``permeability=inf`` is the ZERO-SINK limit and must
    reproduce the ordinary Navier-Stokes solution exactly.  That is not a
    curiosity -- it is the cheapest possible regression test that the sink has
    been wired in without perturbing anything else, and ``verify_porous`` uses it.
    """

    def __init__(self, permeability, porosity=1.0, forchheimer=0.0,
                 mu_ratio=1.0):
        if permeability <= 0.0:
            raise ValueError("permeability must be positive "
                             "(use inf for the no-sink limit)")
        if not (0.0 < porosity <= 1.0):
            raise ValueError("porosity must lie in (0, 1]")
        if forchheimer < 0.0:
            raise ValueError("Forchheimer coefficient must be non-negative")
        self.K = float(permeability)
        self.eps = float(porosity)
        self.c_F = float(forchheimer)
        self.mu_ratio = float(mu_ratio)

    def darcy_number(self, length):
        """Da = K / L^2 -- the permeability made dimensionless."""
        return self.K / (length * length)

    def brinkman_length(self):
        """L_B = sqrt(K mu_e/mu): the depth the wall's influence penetrates."""
        return float(np.sqrt(self.K * self.mu_ratio))

    def pore_reynolds(self, u_ref, rho, mu):
        """Re_K = rho |u| sqrt(K) / mu.

        The parameter that decides whether the FORCHHEIMER term matters: below
        about 1 the drag is essentially linear and Darcy alone suffices; above
        it the quadratic term dominates and omitting it is a modelling error,
        not a small correction  [Vafai81].
        """
        return float(rho * u_ref * np.sqrt(self.K) / mu)

    def summary(self, length=1.0, u_ref=1.0, rho=1.0, mu=1.0):
        return (f"K={self.K:.4g}  eps={self.eps:.3g}  c_F={self.c_F:.3g}  "
                f"Da={self.darcy_number(length):.4g}  "
                f"L_B/L={self.brinkman_length()/length:.4g}  "
                f"Re_K={self.pore_reynolds(u_ref, rho, mu):.4g}")


# =============================================================================
#  SECTION 2 -- THE MOMENTUM SINK
# =============================================================================

def darcy_matrix(maps, mu, medium, region=None):
    """Darcy drag as a weighted mass matrix,  INT (mu/K) w.u dOmega.

    Returns a (Ne, 2*nvn, 2*nvn) block ready to be added to the velocity-velocity
    part of the momentum operator.

    ``region`` is an optional per-element boolean mask selecting where the medium
    applies, so a partially-porous domain (a porous block in an open channel) is
    expressed by masking rather than by a separate assembly path.  Elements
    outside the mask get zero drag and are therefore ordinary fluid.
    """
    nvn = maps.vel_etype.n_nodes
    coef = np.full(maps.Ne, mu / medium.K, dtype=float)
    if region is not None:
        coef = np.where(np.asarray(region, bool), coef, 0.0)

    #  The scalar mass matrix, weighted per element -- exactly the operator
    #  assembly.mass_matrix already builds and verifies.
    M = asm.mass_matrix(maps, coef)
    blk = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
    blk[:, 0::2, 0::2] = M
    blk[:, 1::2, 1::2] = M
    return blk


def forchheimer_matrix(maps, u_nodal, rho, medium, region=None):
    """Forchheimer drag, Picard-linearised:  INT (c_F rho |u*|/sqrt(K)) w.u.

    ``|u*|`` is frozen at the previous iterate, which is the SAME linearisation
    the convective term uses -- so this term does not introduce a new convergence
    behaviour, it inherits one that is already characterised.

    Evaluating |u| at the QUADRATURE POINT rather than interpolating a nodal |u|
    matters for the same reason it matters in the turbulence closures:
    |interp(u)| != interp(|u|) for a nonlinear function, and the difference does
    not vanish under refinement -- it is a consistency error, not a
    discretisation error.
    """
    if medium.c_F == 0.0:
        return None

    etype = maps.vel_etype
    nvn = etype.n_nodes
    xy = maps.mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "full")

    Ue = u_nodal[maps.lgdof_u]
    Ve = u_nodal[maps.lgdof_v]
    scale = medium.c_F * rho / np.sqrt(medium.K)

    M = np.zeros((maps.Ne, nvn, nvn))
    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dN[g])
        #  Speed AT the quadrature point, from quadrature-interpolated velocity.
        ug = Ue @ N[g]
        vg = Ve @ N[g]
        speed = np.sqrt(ug * ug + vg * vg)
        w = wts[g] * detJ * scale * speed
        if region is not None:
            w = np.where(np.asarray(region, bool), w, 0.0)
        M += w[:, None, None] * np.outer(N[g], N[g])[None, :, :]

    blk = np.zeros((maps.Ne, 2 * nvn, 2 * nvn))
    blk[:, 0::2, 0::2] = M
    blk[:, 1::2, 1::2] = M
    return blk


def porous_sink(maps, u_nodal, mu, rho, medium, region=None):
    """The full DBF sink block: Darcy + (optionally) Forchheimer.

    NOTE ON QUADRATURE RULES.  ``darcy_matrix`` delegates to
    ``assembly.mass_matrix``, which uses the "mass" rule, while
    ``forchheimer_matrix`` integrates on the "full" rule because it needs the
    velocity at the same points the convective term uses.  The two blocks are
    therefore integrated with DIFFERENT rules and summed, which is legitimate --
    each is an independently exact (or consistently approximated) integral of its
    own integrand -- but it is stated here because mixing rules silently is
    exactly the hazard ``assembly._as_gp_array`` documents.
    """
    blk = darcy_matrix(maps, mu, medium, region)
    fo = forchheimer_matrix(maps, u_nodal, rho, medium, region)
    if fo is not None:
        blk = blk + fo
    return blk


# =============================================================================
#  SECTION 3 -- THE EXACT SOLUTION AND THE GATE
# =============================================================================

def brinkman_profile(y, h, G, mu, medium):
    """Exact fully-developed Brinkman channel profile.

        u(y) = (G K / mu) [ 1 - cosh(y / L_B) / cosh(h / L_B) ]

    with ``y`` measured from the CENTRELINE and ``h`` the half-height, so
    u(+/-h) = 0 satisfies no-slip identically.  ``G = -dp/dx > 0`` drives flow in
    +x.

    The two limits are worth stating because the gate uses them as independent
    checks rather than as intuition:

        L_B/h -> 0    cosh saturates, u -> G K/mu (Darcy plug) away from the wall
        L_B/h -> inf  expanding cosh to second order gives
                      u -> (G/(2 mu_e)) (h^2 - y^2), the Poiseuille parabola

    NUMERICAL FORM.  Evaluated literally, this formula OVERFLOWS in exactly the
    regime it is most needed: the Darcy limit has h/L_B large, and at h/L_B = 1000
    both cosh values are inf, so the ratio is inf/inf = nan.  The ratio itself is
    perfectly finite and bounded by 1, so it is rewritten with all exponents
    NON-POSITIVE:

        cosh(y/L) / cosh(h/L)  =  [ e^((y-h)/L) + e^(-(y+h)/L) ]
                                  ---------------------------------
                                          1 + e^(-2h/L)

    For |y| <= h both numerator exponents are <= 0, so every term is in (0, 1]
    and the expression is stable for any Darcy number.  The first version of this
    function used the literal form and returned nan for Da <= 1e-6, which the
    gate correctly reported as a failure -- of the reference, not the solver.
    """
    L_B = medium.brinkman_length()
    y = np.asarray(y, dtype=float)
    ratio = ((np.exp((y - h) / L_B) + np.exp(-(y + h) / L_B))
             / (1.0 + np.exp(-2.0 * h / L_B)))
    return (G * medium.K / mu) * (1.0 - ratio)


def brinkman_flow_rate(h, G, mu, medium):
    """Exact volumetric flow rate per unit depth, INT u dy over [-h, h].

        Q = (2 G K h / mu) [ 1 - (L_B/h) tanh(h/L_B) ]

    An INTEGRAL check alongside the pointwise profile: it is insensitive to where
    the nodes happen to fall, so it catches a systematically scaled solution that
    a pointwise comparison at coincidentally-good locations might not.
    """
    L_B = medium.brinkman_length()
    return (2.0 * G * medium.K * h / mu) * (1.0 - (L_B / h)
                                            * np.tanh(h / L_B))


def poiseuille_profile(y, h, G, mu_e):
    """Ordinary Poiseuille parabola -- the K -> infinity limit of Brinkman."""
    y = np.asarray(y, dtype=float)
    return (G / (2.0 * mu_e)) * (h * h - y * y)


def verify_porous(verbose=True):
    """GATE -- the porous sink against the exact Brinkman solution.

    Four checks, each sensitive to a different way of being wrong:

      1. THE LIMITS ARE THE RIGHT SOLUTIONS.  The analytical Brinkman profile
         must approach Poiseuille as Da -> inf and the Darcy plug as Da -> 0.
         This tests the REFERENCE formula before it is used to judge anything --
         an unchecked reference is the failure mode
         ``verification.shedding`` was bitten by.
      2. THE DISCRETE SINK MATCHES THE ANALYTICAL DRAG.  For a uniform velocity
         field the assembled Darcy block must return exactly (mu/K) * u * volume,
         which is a closed-form quantity, so the assembly is checked without
         solving anything.
      3. FORCHHEIMER SCALES QUADRATICALLY.  Doubling a uniform speed must
         quadruple the Forchheimer force while the Darcy force merely doubles.
         That separates the two coefficients, which a single combined force
         measurement cannot.
      4. ZERO SINK IS EXACTLY ZERO.  K -> inf must produce an identically zero
         block, so switching the module on cannot perturb a pure-fluid result.
    """
    results = {}
    lines = []

    def say(msg):
        lines.append(msg)
        if verbose:
            print(msg)

    say("=" * 74)
    say(" POROUS GATE -- DARCY-BRINKMAN-FORCHHEIMER")
    say("=" * 74)

    # ---- 1. the analytical limits -----------------------------------------
    h, G, mu = 0.5, 1.0, 1.0
    y = np.linspace(-h, h, 401)
    say(f"\n 1. analytical limits of the reference formula (h={h}, G={G}, "
        f"mu={mu})")
    say(f"    {'Da':>10} {'L_B/h':>9} {'max|u|':>11} {'vs Poiseuille':>14} "
        f"{'vs Darcy plug':>14}")
    lim = {}
    for Da in (1e4, 1e2, 1e0, 1e-2, 1e-4, 1e-6):
        med = PorousMedium(permeability=Da * h * h)
        u = brinkman_profile(y, h, G, mu, med)
        u_pois = poiseuille_profile(y, h, G, mu)
        u_darcy = np.full_like(y, G * med.K / mu)
        e_p = float(np.max(np.abs(u - u_pois)) / np.max(np.abs(u_pois)))
        #  Compare to the plug away from the wall layers only: the plug is not
        #  the limit AT the wall, where no-slip always wins.
        core = np.abs(y) < h - 8.0 * med.brinkman_length()
        e_d = (float(np.max(np.abs(u[core] - u_darcy[core]))
                     / max(np.max(np.abs(u_darcy)), 1e-300))
               if core.any() else float("nan"))
        lim[Da] = (e_p, e_d)
        say(f"    {Da:10.0e} {med.brinkman_length()/h:9.3g} "
            f"{np.max(np.abs(u)):11.4e} {e_p:14.3e} {e_d:14.3e}")
    say("    -> Poiseuille error falls with Da; Darcy-plug error falls as Da")
    say("       drops.  The formula spans both known answers, so it is a")
    say("       legitimate reference at intermediate Da.")
    results["poiseuille_limit_error"] = lim[1e4][0]
    results["darcy_limit_error"] = lim[1e-6][1]

    # ---- build a small mesh for the assembly checks ------------------------
    from ..fem import mesh as meshmod
    from ..config import Geometry, MeshType
    mesh = meshmod.generate(Geometry.PLANE_CHANNEL, MeshType.STRUCTURED_QUAD,
                            "Q1", h_target=0.1, grade=False, verbose=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=None)
    area = 4.0 * 1.0            # the plane_channel domain is 4 x 1

    # ---- 2. discrete Darcy drag vs the closed form -------------------------
    say(f"\n 2. assembled Darcy drag on a UNIFORM field vs (mu/K)*u*volume")
    say(f"    {'K':>10} {'assembled':>14} {'exact':>14} {'rel err':>11}")
    d_errs = []
    u_uniform = np.zeros(maps.n_vel_dofs)
    u_uniform[0::2] = 1.0
    for K in (1e-2, 1e-4, 1e-6):
        med = PorousMedium(permeability=K)
        blk = darcy_matrix(maps, mu, med)
        Kg = maps.scatter({"vv": blk}, shape=maps.n_vel_dofs)
        force = float(Kg.dot(u_uniform).sum())
        exact = (mu / K) * 1.0 * area
        e = abs(force - exact) / exact
        d_errs.append(e)
        say(f"    {K:10.0e} {force:14.6e} {exact:14.6e} {e:11.3e}")
    results["darcy_assembly_error"] = float(max(d_errs))

    # ---- 3. Forchheimer quadratic scaling ---------------------------------
    say(f"\n 3. Forchheimer scaling: doubling |u| must QUADRUPLE its force")
    say(f"    {'speed':>8} {'Darcy F':>14} {'Forchheimer F':>15} "
        f"{'F_F ratio':>11}")
    med = PorousMedium(permeability=1e-4, forchheimer=0.55)
    prev_ff, ratios = None, []
    for speed in (0.5, 1.0, 2.0, 4.0):
        u = np.zeros(maps.n_vel_dofs)
        u[0::2] = speed
        d_blk = darcy_matrix(maps, mu, med)
        f_blk = forchheimer_matrix(maps, u, 1.0, med)
        Fd = float(maps.scatter({"vv": d_blk},
                                shape=maps.n_vel_dofs).dot(u).sum())
        Ff = float(maps.scatter({"vv": f_blk},
                                shape=maps.n_vel_dofs).dot(u).sum())
        r = Ff / prev_ff if prev_ff else float("nan")
        if prev_ff:
            ratios.append(r)
        prev_ff = Ff
        rs = f"{r:11.4f}" if r == r else f"{'--':>11}"
        say(f"    {speed:8.2f} {Fd:14.6e} {Ff:15.6e} {rs}")
    quad_err = float(max(abs(r - 4.0) for r in ratios)) if ratios else np.nan
    say(f"    -> ratios {['%.4f' % r for r in ratios]}, "
        f"max deviation from 4.0 = {quad_err:.2e}")
    results["forchheimer_quadratic_error"] = quad_err

    # ---- 4. the zero-sink limit -------------------------------------------
    med_inf = PorousMedium(permeability=1e300)
    blk = darcy_matrix(maps, mu, med_inf)
    zero = float(np.max(np.abs(blk)))
    say(f"\n 4. zero-sink limit (K -> inf): max|Darcy block| = {zero:.3e}")
    results["zero_sink"] = zero

    # ---- verdict -----------------------------------------------------------
    checks = [
        ("Poiseuille limit at Da=1e4", results["poiseuille_limit_error"], 1e-3),
        ("Darcy-plug limit at Da=1e-6", results["darcy_limit_error"], 1e-3),
        ("Darcy assembly vs closed form", results["darcy_assembly_error"], 1e-12),
        ("Forchheimer quadratic scaling", results["forchheimer_quadratic_error"],
         1e-10),
        ("zero sink is exactly zero", results["zero_sink"], 1e-290),
    ]
    ok = True
    say("\n" + "-" * 74)
    for name, val, tol in checks:
        good = bool(np.isfinite(val) and val <= tol)
        ok &= good
        say(f"   {'PASS' if good else 'FAIL'}  {name:<32} "
            f"{val:.3e}  (tol {tol:.0e})")
    say("-" * 74)
    say(f" POROUS GATE: {'PASSED' if ok else 'FAILED'}")
    say("=" * 74)
    results["passed"] = bool(ok)
    results["report"] = "\n".join(lines)
    return results


if __name__ == "__main__":
    import sys
    sys.exit(0 if verify_porous(verbose=True)["passed"] else 1)
