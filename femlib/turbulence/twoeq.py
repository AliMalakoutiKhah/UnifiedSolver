# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.turbulence.twoeq -- TWO-EQUATION CLOSURES: k-epsilon AND k-omega SST
================================================================================

RUNGS 3 AND 4 OF THE LADDER
---------------------------
A one-equation model transports a single quantity and must therefore infer the
turbulence LENGTH scale from the geometry -- Spalart-Allmaras uses the wall
distance explicitly.  Two-equation models transport two quantities and so carry
both a velocity scale and a length scale, which frees them from needing a wall
distance for the scales themselves:

    k-epsilon      k (energy) and epsilon (dissipation rate)
    k-omega        k and omega = epsilon/(beta* k)  (specific dissipation rate)
    k-omega SST    k-omega at walls, k-epsilon outside, plus a stress limiter

WHY BOTH, WHEN SST IS STRICTLY BETTER
-------------------------------------
k-epsilon is included because its FAILURE is the reason k-omega exists, and that
failure is specific and measurable rather than a matter of taste.  The epsilon
equation misbehaves as a wall is approached: epsilon does not tend to zero there,
its near-wall balance is dominated by terms the model represents poorly, and
integrating it to the wall requires damping functions that are essentially
curve fits.  Standard practice is therefore to NOT integrate to the wall at all
but to apply a wall function, which assumes the first node sits in the
logarithmic layer (30 < y+ < 300).

That constraint is checkable with the y+ diagnostic built in Phase 1.5, and the
validity oracle can refuse a wall-function model on a wall-resolved mesh.  Seeing
k-epsilon require a different mesh from SA or SST is the lesson.

    epsilon = beta* k omega,   so the two forms carry the same information;
    the difference is entirely in how the second equation BEHAVES near a wall.

WHAT SST ACTUALLY BLENDS, AND WHY IT IS NOT COSMETIC
----------------------------------------------------
Menter's model is often described as "k-omega near walls, k-epsilon far away",
which understates it.  Three distinct devices are at work:

  1.  A BLENDING FUNCTION F1 that switches the constant set, so the near-wall
      accuracy of k-omega and the free-shear accuracy of k-epsilon are both
      available.
  2.  A CROSS-DIFFUSION term in the omega equation, which appears when the
      epsilon equation is transformed to omega form.  Its factor (1 - F1) makes it
      vanish at walls, where pure k-omega is wanted, and switch on outside.  This
      term is what makes SST more than a weighted average of two models: without
      it the blend is inconsistent with the equation it claims to reproduce.
  3.  A SHEAR-STRESS LIMITER on the eddy viscosity, from Bradshaw's observation
      that shear stress is proportional to k in a boundary layer.  This is what
      lets SST predict SEPARATION, where simpler two-equation models generate
      excessive eddy viscosity and keep the flow attached.

THE STATE OF SPALART-ALLMARAS IN THIS PROJECT, STATED HERE BECAUSE IT MATTERS
----------------------------------------------------------------------------
SA is implemented and its constants are verified exactly (the log-layer identity
holds to 5.6e-17, with c_w1 DERIVED rather than tabulated).  It does not yet pass
the coupled turbulent-channel gate, but the reason is now known and it is not the
one recorded below for most of this project's life.

WHAT WAS BELIEVED.  Two independent implementations -- the one in this package and
the older reference solver in ``TurbulenceModeling/SpalartAllmaras/`` -- failed
the same way.  The reference was run in "persist" mode, seeded with the ANALYTIC
equilibrium and marched 2000 steps to a perfectly steady state (nu_t/nu fixed at
42.81 to four significant figures, 12 sub-iterations per step), and it still
drifted to kappa = 0.0815 against 0.41.  Handed the right answer, it moved away
from it.  That ruled out a convergence failure and pointed at something the two
shared.  The prime suspect was the SUPG treatment: in fully-developed channel flow
u.grad(nu_tilde) = 0 IDENTICALLY, so every velocity-dependent term is pure
stabilisation rather than physics, and the SUPG source weighting was measured at
~50% of the Galerkin source, MESH-INDEPENDENTLY.

WHAT IT ACTUALLY WAS.  The measurement was right and the inference was one step
short.  The residual really did concentrate at the free x-boundary nodes -- but
the cure was not a better tau, it was that a fully-developed channel HAS NO free
x-boundary.  Both implementations modelled a streamwise-periodic flow with
traction-free ends, inventing a boundary in the one direction the physics has
none, and then discovered that stabilisation does not cancel there.

Identifying the two ends (``assembly.periodic_pairs_x``, selected by
``run_channel --ends periodic``, now the default) moves SA to

    kappa = 0.3847   (6.2% low)      B = 4.975      nu_t/nu max 36.3

with both inside their tolerances, from 0.0815.  ``verification.operators``
measures the mechanism independently on constant-viscosity Poiseuille: with the
physically correct stress-divergence viscous operator a traction-free x-end
imposes mu(dv/dx + du/dy) = 0, i.e. ZERO WALL SHEAR, giving 6.5e-2 error against
the exact parabola and NOT converging under refinement -- against 2.8e-14 once
the ends are identified.

WHAT REMAINS OPEN.  The outer iteration does not converge (200 iterations, a
period-2 cycle in the residual at ny_half = 48) and the global force balance is
3.3% against a 2% bar, so a coupled SA channel result is still not quotable.  Two
hypotheses have been tested and refuted: reducing the relaxation from 0.4 to 0.05
does not help, and kappa comes back identical to four figures across that range
-- which is itself evidence of a fixed point rather than a cycle -- and the
positivity floor is not responsible, since the nodes sitting below it are exactly
the wall nodes, which are legitimately zero.  This is a nonlinear-iteration
problem, not a boundary-condition one.

SST is built with the original suspicion in mind, and the channel gate is run
with stabilisation off for the same reason it is off for the Taylor-Hood cylinder:
at these Peclet numbers SUPG is a consistent perturbation, not a cure.  If SST
passes where SA fails, the difference localises the defect further.

References
----------
[LaunderSpalding74]  standard k-epsilon and its constants; wall functions
[Wilcox88]           the k-omega model
[Menter94]           k-omega SST: F1 blending, F2, the shear-stress limiter
[Menter03]           revised SST, the production limiter, implementation notes
[Pope00]             near-wall behaviour of epsilon; why it is the hard one
[Wilcox06]           comparative assessment of two-equation closures

Author: Ali Malakouti Khah
================================================================================
"""

import numpy as np

from ..fem import elements as el
from . import rans


# =============================================================================
#  SECTION 1 -- RUNG 3: STANDARD k-EPSILON
# =============================================================================

class KEpsilon:
    """Standard k-epsilon with wall functions.  [LaunderSpalding74]

        Dk/Dt       = P_k - epsilon + div[(nu + nu_t/sigma_k) grad k]
        Deps/Dt     = C1 P_k eps/k - C2 eps^2/k
                      + div[(nu + nu_t/sigma_eps) grad eps]

        nu_t = C_mu k^2 / epsilon

    THE LOG-LAYER CONSTRAINT, which fixes one of the constants.
    In the log layer, production balances dissipation and the model must reproduce
    u+ = ln(y+)/kappa + B.  That requirement ties the constants together:

        kappa^2 = (C2 - C1) sigma_eps sqrt(C_mu)

    With the standard C_mu = 0.09, C1 = 1.44, C2 = 1.92, sigma_eps = 1.3 this
    gives kappa = 0.433, not 0.41 -- the standard constant set is calibrated to a
    slightly different kappa than the value usually quoted.  That is a real and
    well-known inconsistency in the model, not an implementation error, and
    ``verify_constants`` reports it rather than hiding it.

    WHY THIS MODEL NEEDS A WALL FUNCTION.
    As y -> 0, k -> 0 like y^2 but epsilon tends to a FINITE positive value, so
    nu_t = C_mu k^2/epsilon -> 0 correctly but the epsilon equation itself has a
    near-wall balance the model does not represent.  Integrating to the wall
    requires low-Reynolds damping functions which are curve fits with no
    derivation.  The standard alternative is to place the first node in the log
    layer (30 < y+ < 300) and impose the analytic log-layer values there:

        k_wall_node   = u_tau^2 / sqrt(C_mu)
        eps_wall_node = u_tau^3 / (kappa y_1)

    This is a genuinely different MESH REQUIREMENT from SA or SST, and it is why
    the y+ diagnostic exists.  A wall-resolved mesh (y+ ~ 1) is WRONG for this
    model, and a log-layer mesh (y+ ~ 30-300) is wrong for the others.
    """

    name = "k-epsilon"
    n_equations = 2
    needs_wall_function = True

    C_MU = 0.09
    C1 = 1.44
    C2 = 1.92
    SIGMA_K = 1.0
    SIGMA_EPS = 1.3
    KAPPA = 0.41

    #  Positivity floors.  k and epsilon are both non-negative by definition, and
    #  nu_t = C_mu k^2/eps is singular as eps -> 0, so eps carries the larger
    #  floor.  These are numerical safeguards, not modelling parameters.
    FLOOR_K = 1e-14
    FLOOR_EPS = 1e-12

    def eddy_viscosity(self, k, eps, rho=1.0):
        """nu_t = C_mu k^2 / epsilon, with both fields floored."""
        kk = np.maximum(k, self.FLOOR_K)
        ee = np.maximum(eps, self.FLOOR_EPS)
        return rho * self.C_MU * kk * kk / ee

    def implied_kappa(self):
        """The von Karman constant IMPLIED by this constant set.

        From the log-layer balance:  kappa = sqrt((C2 - C1) sigma_eps sqrt(C_mu)).
        Reporting this makes explicit that the standard constants are calibrated
        to kappa = 0.433, not the 0.41 usually quoted -- so a channel run with
        these constants should be expected to return ~0.433, and returning 0.41
        would actually indicate a compensating error somewhere.
        """
        return float(np.sqrt((self.C2 - self.C1) * self.SIGMA_EPS
                             * np.sqrt(self.C_MU)))

    def wall_function_values(self, u_tau, y1):
        """Log-layer k and epsilon to impose at the first off-wall node.

            k   = u_tau^2 / sqrt(C_mu)
            eps = u_tau^3 / (kappa y_1)

        These are the analytic log-layer values, so they are only correct if the
        node really is in the log layer.  The caller must check y+ first; that is
        what the Phase 1.5 diagnostic is for.
        """
        k = u_tau ** 2 / np.sqrt(self.C_MU)
        eps = u_tau ** 3 / (self.KAPPA * np.maximum(y1, 1e-30))
        return k, eps

    def coefficient_fns(self, mesh, maps, u_nodal, k_nodal, eps_nodal, mu,
                        rho=1.0):
        """Return (k_coeff, eps_coeff) callbacks for ``assemble_scalar_gp``.

        Both evaluate their nonlinear coefficients AT the quadrature point, for
        the reason established while debugging SA: for a nonlinear closure,
        interpolate(f(phi)) != f(interpolate(phi)), and the error is not small.
        """
        nu = mu / rho
        dudx, dudy, dvdx, dvdy = rans.velocity_gradients(mesh, maps, u_nodal)
        S_nodal = rans.strain_magnitude(dudx, dudy, dvdx, dvdy)

        conn = mesh.connect
        etype = maps.vel_etype
        pts, wts, N, dN = maps.basis(etype, "full")
        Se = S_nodal[conn]
        Ke = k_nodal[conn]
        Ee = eps_nodal[conn]

        def k_coeff(k_gp, grad_k, x_gp, y_gp, gp_index=0):
            g = int(gp_index) % pts.shape[0]
            Ng = N[g]
            S = Se @ Ng
            eps = np.maximum(Ee @ Ng, self.FLOOR_EPS)
            kk = np.maximum(k_gp, self.FLOOR_K)
            nu_t = self.C_MU * kk * kk / eps
            #  Production P_k = nu_t S^2.  Explicit source.
            #  Dissipation appears as an IMPLICIT sink by writing
            #  epsilon = (eps/k) * k, so the coefficient is eps/k -- a standard
            #  linearisation that keeps the sink on the diagonal and so cannot
            #  drive k negative.  [Patankar80]
            gamma = nu + nu_t / self.SIGMA_K
            sink = eps / kk
            source = nu_t * S * S
            return gamma, sink, source

        def eps_coeff(eps_gp, grad_eps, x_gp, y_gp, gp_index=0):
            g = int(gp_index) % pts.shape[0]
            Ng = N[g]
            S = Se @ Ng
            kk = np.maximum(Ke @ Ng, self.FLOOR_K)
            ee = np.maximum(eps_gp, self.FLOOR_EPS)
            nu_t = self.C_MU * kk * kk / ee
            gamma = nu + nu_t / self.SIGMA_EPS
            #  Destruction  C2 eps^2/k  linearised as (C2 eps/k) * eps.
            sink = self.C2 * ee / kk
            #  Production  C1 P_k eps/k, explicit.
            source = self.C1 * nu_t * S * S * ee / kk
            return gamma, sink, source

        return k_coeff, eps_coeff

    def coupled_coefficients(self, mesh, maps, u_nodal, mu, rho=1.0,
                             wall_distance=None):
        """Single pointwise callback for the COUPLED (k, epsilon) Newton solve.

        Returns ``f(k, eps, grad_k, grad_eps, x, y, gp_index)`` ->
        ``(Gam_k, sig_k, src_k, Gam_e, sig_e, src_e)`` for
        ``scalar.newton_two_field``.

        WHY k-epsilon IS THE RIGHT MODEL TO PROVE THE COUPLED SOLVER ON.
        The coupling is just as strong as in SST -- nu_t = C_mu k^2/epsilon puts
        each field in the other's equation, and both sinks (epsilon/k and
        C2 epsilon/k) are singular as k -> 0 -- but the model contains NO
        blending functions and NO limiters.  Its only non-smooth operations are
        the two positivity floors.

        That matters because Newton needs a DIFFERENTIABLE residual.  SST's
        F1 = tanh(min(max(a1,a2), a3)^4), its F2, and its shear-stress limiter
        max(a1 omega, S F2) are all kinks, and at the stalled SST state 713 of
        2509 nodes sat within 5% of the limiter switch -- the Jacobian check
        failed at 5.3e+07 there and the Newton direction had no descent at all.
        k-epsilon isolates the coupled-solver machinery from that difficulty:
        if it converges, the two-field Newton is sound and SST's problem is
        specifically its non-smooth closure functions.

        THE PREDICTION THAT MAKES THIS A TEST RATHER THAN A FITTING EXERCISE.
        The standard constant set does NOT satisfy the log layer at kappa = 0.41;
        it implies kappa = sqrt((C2-C1) sigma_eps sqrt(C_mu)) = 0.4327.  A
        converged channel solve should therefore return ~0.433, and returning
        0.41 would mean a compensating error somewhere.  See ``verify_constants``.
        """
        from . import rans as _rans

        nu = mu / rho
        conn = mesh.connect
        dudx, dudy, dvdx, dvdy = _rans.velocity_gradients(mesh, maps, u_nodal)
        S_nodal = _rans.strain_magnitude(dudx, dudy, dvdx, dvdy)
        etype = maps.vel_etype
        pts, wts, N, dN = maps.basis(etype, "full")
        Se = S_nodal[conn]

        def coeff(k_gp, e_gp, grad_k, grad_e, x_gp, y_gp, gp_index=0):
            g = int(gp_index) % pts.shape[0]
            S = Se @ N[g]
            kk = np.maximum(k_gp, self.FLOOR_K)
            ee = np.maximum(e_gp, self.FLOOR_EPS)

            nu_t = self.C_MU * kk * kk / ee

            #  k equation:  production nu_t S^2, sink epsilon (written as
            #  (epsilon/k) * k so it enters the implicit sigma slot).
            Gam_k = nu + nu_t / self.SIGMA_K
            sig_k = ee / kk
            src_k = nu_t * S * S

            #  epsilon equation: both terms carry the epsilon/k timescale.
            Gam_e = nu + nu_t / self.SIGMA_EPS
            sig_e = self.C2 * ee / kk
            src_e = self.C1 * nu_t * S * S * ee / kk

            return Gam_k, sig_k, src_k, Gam_e, sig_e, src_e

        return coeff

    def verify_constants(self, verbose=True):
        """Report the kappa implied by the constant set.

        Unlike the SA identity, this is NOT a cancellation that must hold to
        machine precision -- it is a calibration relation, and the standard
        constants satisfy it for kappa = 0.433.  The check is therefore that the
        implied value is close to the accepted range, and the DISCREPANCY with
        0.41 is reported as a property of the model.
        """
        k_impl = self.implied_kappa()
        ok = 0.40 < k_impl < 0.45
        if verbose:
            print(f"  k-epsilon log-layer calibration:")
            print(f"    kappa^2 = (C2-C1) sigma_eps sqrt(C_mu)")
            print(f"    implied kappa = {k_impl:.4f}")
            print(f"    vs the usually-quoted 0.41: "
                  f"{abs(k_impl - 0.41) / 0.41:.1%} discrepancy")
            print(f"    -> a channel run with these constants should return "
                  f"~{k_impl:.3f}, NOT 0.41   "
                  f"[{'OK' if ok else 'FAIL'}]")
        return ok


# =============================================================================
#  SECTION 2 -- RUNG 4: k-OMEGA SST
# =============================================================================

class KOmegaSST:
    """Menter's shear-stress-transport model.  [Menter94] [Menter03]

        Dk/Dt     = P_k - beta* k omega + div[(nu + sigma_k nu_t) grad k]
        Domega/Dt = gamma S^2 - beta omega^2
                    + div[(nu + sigma_w nu_t) grad omega]
                    + 2(1 - F1) sigma_w2 (1/omega) grad k . grad omega

        nu_t = a1 k / max(a1 omega, S F2)

    THE PRODUCTION COEFFICIENTS ARE DERIVED, NOT TABULATED.
    As with SA's c_w1, gamma_i follows from requiring the log layer:

        gamma_i = beta_i/beta* - sigma_wi kappa^2 / sqrt(beta*)

    Hard-coding 0.5532 and 0.4403 would let a later edit to kappa or beta*
    silently break the log-layer behaviour; deriving them cannot.

    THE THREE DEVICES, and what each is for:

      F1 (blending)        tanh(arg1^4), one at walls and zero in the free
                           stream.  Switches the entire constant set.  The fourth
                           power makes the transition sharp, so little of the
                           domain sits in an ambiguous intermediate state.
      Cross-diffusion      the last term of the omega equation, carrying (1-F1).
                           It is what the epsilon-to-omega transformation
                           produces, and omitting it makes the blend inconsistent
                           with the equation it claims to reproduce.
      F2 (stress limiter)  caps nu_t where the strain rate is large, enforcing
                           Bradshaw's shear-stress relation.  This is what lets
                           SST predict separation.

    THE omega WALL CONDITION IS MESH-DEPENDENT BY DESIGN.

        omega_wall = 60 nu / (beta1 d1^2)

    omega is formally SINGULAR at a wall (it behaves as 6nu/(beta1 y^2)), so no
    finite wall value exists.  Menter's prescription instead reproduces the
    correct near-wall asymptotics ON THE GIVEN MESH, where d1 is the spacing of
    the first node off the wall.  A consequence worth stating: refining the mesh
    CHANGES this boundary condition, so a grid-convergence study of a turbulent
    case is not the straightforward exercise it is for a laminar one.
    """

    name = "k-omega SST"
    n_equations = 2
    needs_wall_function = False

    BETA_STAR = 0.09
    A1 = 0.31
    KAPPA = 0.41
    #  Inner (k-omega) constant set
    SIGMA_K1 = 0.85
    SIGMA_W1 = 0.50
    BETA1 = 0.075
    #  Outer (k-epsilon) constant set
    SIGMA_K2 = 1.00
    SIGMA_W2 = 0.856
    BETA2 = 0.0828
    #  Production limiter  P_k <= LIM * beta* k omega   [Menter03]
    PROD_LIM = 10.0

    FLOOR_K = 1e-14
    FLOOR_W = 1e-10

    @property
    def GAMMA1(self):
        """Inner production coefficient, DERIVED from the log-layer requirement."""
        return (self.BETA1 / self.BETA_STAR
                - self.SIGMA_W1 * self.KAPPA ** 2 / np.sqrt(self.BETA_STAR))

    @property
    def GAMMA2(self):
        """Outer production coefficient, likewise derived."""
        return (self.BETA2 / self.BETA_STAR
                - self.SIGMA_W2 * self.KAPPA ** 2 / np.sqrt(self.BETA_STAR))

    # -- blending and limiter functions -------------------------------------

    def F1(self, k, omega, d, nu, grad_k_dot_grad_w):
        """Blending function: 1 near walls (use k-omega), 0 far (use k-epsilon).

        Three arguments, each a different way of asking "am I near a wall?":
          sqrt(k)/(beta* omega d)  turbulent length scale against wall distance
          500 nu/(d^2 omega)       viscous sublayer measure, dominant very close in
          4 sigma_w2 k/(CD d^2)    bounds the result where cross-diffusion is small

        The floor on CD_kw prevents division by zero where grad k and grad omega
        are orthogonal.  It is a numerical safeguard, not part of the model.
        """
        kk = np.maximum(k, self.FLOOR_K)
        ww = np.maximum(omega, self.FLOOR_W)
        dd = np.maximum(d, 1e-30)
        CD = np.maximum(2.0 * self.SIGMA_W2 / ww * grad_k_dot_grad_w, 1e-10)
        a1 = np.sqrt(kk) / (self.BETA_STAR * ww * dd)
        a2 = 500.0 * nu / (dd * dd * ww)
        a3 = 4.0 * self.SIGMA_W2 * kk / (CD * dd * dd)
        arg = np.minimum(np.maximum(a1, a2), a3)
        return np.tanh(np.minimum(arg, 20.0) ** 4)

    def F2(self, k, omega, d, nu):
        """Limiter blending function for the eddy viscosity."""
        kk = np.maximum(k, self.FLOOR_K)
        ww = np.maximum(omega, self.FLOOR_W)
        dd = np.maximum(d, 1e-30)
        arg = np.maximum(2.0 * np.sqrt(kk) / (self.BETA_STAR * ww * dd),
                         500.0 * nu / (dd * dd * ww))
        return np.tanh(np.minimum(arg, 20.0) ** 2)

    def eddy_viscosity(self, k, omega, S, d, nu, rho=1.0):
        """nu_t = a1 k / max(a1 omega, S F2) -- the shear-stress limiter.

        Where the strain rate is small the denominator is a1*omega and this
        reduces to the standard k/omega.  Where the strain rate is large the
        second branch caps nu_t, which is the mechanism that lets SST predict
        separation instead of diffusing it away.
        """
        kk = np.maximum(k, self.FLOOR_K)
        ww = np.maximum(omega, self.FLOOR_W)
        f2 = self.F2(kk, ww, d, nu)
        return rho * self.A1 * kk / np.maximum(self.A1 * ww, S * f2)

    def omega_wall(self, nu, d1):
        """Menter's mesh-dependent wall value:  60 nu / (beta1 d1^2)."""
        return 60.0 * nu / (self.BETA1 * np.maximum(d1, 1e-30) ** 2)

    def eddy_viscosity_gp(self, mesh, maps, u_nodal, k_nodal, w_nodal, mu,
                          rho=1.0, wall_distance=None, s_mode="gauss",
                          purpose="full"):
        """mu_t at every QUADRATURE POINT, shape (Ne, ngp), for the assembler.

        Every input -- k, omega, the wall distance and the strain rate -- reaches
        the quadrature point before F2 and the limiter are applied.  ``s_mode``
        selects how the strain rate gets there; see
        ``rans.strain_magnitude_gp``.

        WHY THIS ORDERING IS NOT COSMETIC HERE.  The limiter is
        max(a1*omega, S*F2) -- a MAX, so it is not merely nonlinear, it is
        non-smooth, and interpolating a nodal mu_t across the switch averages two
        different branches of the model.  F2 itself is a tanh of a fourth power.
        Averaging either of those and then applying the other is not the model.

        WHY omega IS INTERPOLATED IN LOG SPACE, AND k IS NOT
        ----------------------------------------------------
        P2 shape functions are NOT non-negative, so a P2 interpolant can undershoot
        below every nodal value of the field.  Interpolating omega directly does
        exactly that here: measured on the converged channel, the minimum nodal
        omega is +1.4663e+01 while the minimum at a quadrature point is
        **-4.0429e+04**, with 80 of 5376 quadrature points carrying a NEGATIVE
        omega.  Clamped to FLOOR_W = 1e-10 those points give
        nu_t = k/omega ~ k*1e10, and the measured Wilcox eddy viscosity reached
        4.5e11 * nu in the wall element -- enough to clamp the velocity across it
        and drive the wall shear to exactly zero.

        Interpolating psi = log(omega) and exponentiating is unconditionally
        positive, and it is also the CONSISTENT choice: the transport equation
        solves for psi precisely because omega spans ~12 orders of magnitude, so
        interpolating omega linearly discards the property the change of variable
        was introduced to obtain.  Same measurement, log route: min omega at a
        quadrature point +1.4667e+01, max nu_t/nu 53.11 against 4.5e11.

        SST MASKED THIS.  Its denominator is max(a1*omega, S*F2) and S ~ 1800 at the
        wall, so the S*F2 branch stays finite where a1*omega collapses -- the same
        80 negative points are present but harmless, and nu_t reads 53.15 either
        way.  The bug was only visible through Wilcox, whose denominator is a1*omega
        alone.  A safeguard hiding a discretisation error is worse than no
        safeguard, because it defers the diagnosis to whichever caller lacks it.

        k IS DELIBERATELY LEFT LINEAR.  It undershoots too, but k appears in the
        NUMERATOR, so a clamped negative value yields nu_t ~ 0 rather than an
        explosion.  More importantly k is exactly 0 at a wall -- that is its
        boundary condition, not a floor -- so log(k) has no finite value there and
        the same transformation is unavailable.  The asymmetry follows from where
        each field sits in the quotient, not from taste.
        """
        nu = mu / rho
        d_nodal = (wall_distance if wall_distance is not None
                   else rans.wall_distance_field(mesh))
        d = rans.nodal_to_gauss(mesh, maps, d_nodal, purpose)
        k = rans.nodal_to_gauss(mesh, maps, k_nodal, purpose)
        psi_nodal = np.log(np.maximum(np.asarray(w_nodal, dtype=float),
                                      self.FLOOR_W))
        w = np.exp(np.clip(rans.nodal_to_gauss(mesh, maps, psi_nodal, purpose),
                           -50.0, 50.0))
        S = rans.strain_magnitude_gp(mesh, maps, u_nodal, s_mode, purpose)
        return self.eddy_viscosity(k, w, S, d, nu, rho)

    # -- coefficient callbacks ---------------------------------------------

    def coefficient_fns(self, mesh, maps, u_nodal, k_nodal, w_nodal, mu,
                        rho=1.0, wall_distance=None):
        """Return (k_coeff, omega_coeff) for ``assemble_scalar_gp``.

        Every blending function, the limiter and the cross-diffusion term are
        evaluated AT the quadrature point from quadrature-point-interpolated
        inputs.  This is not stylistic: F1 contains a fourth power of a ratio of
        interpolated fields, so evaluating it at nodes and interpolating the
        RESULT is a different (and wrong) operation.  The same error in SA was
        measured at 8.6% in f_w.
        """
        nu = mu / rho
        d_nodal = (wall_distance if wall_distance is not None
                   else rans.wall_distance_field(mesh))
        dudx, dudy, dvdx, dvdy = rans.velocity_gradients(mesh, maps, u_nodal)
        S_nodal = rans.strain_magnitude(dudx, dudy, dvdx, dvdy)

        #  Gradients of k and omega, needed for the cross-diffusion term and for
        #  F1.  These are functions of the transported fields, so they are
        #  recovered nodally and interpolated -- acceptable because they enter
        #  only through a product that F1 then bounds.
        gk = rans.nodal_scalar_gradient(mesh, maps, k_nodal)
        gw = rans.nodal_scalar_gradient(mesh, maps, w_nodal)
        gkw_nodal = gk[0] * gw[0] + gk[1] * gw[1]

        conn = mesh.connect
        etype = maps.vel_etype
        pts, wts, N, dN = maps.basis(etype, "full")
        Se, De = S_nodal[conn], d_nodal[conn]
        Ke, We = k_nodal[conn], w_nodal[conn]
        GKWe = gkw_nodal[conn]

        def k_coeff(k_gp, grad_k, x_gp, y_gp, gp_index=0):
            g = int(gp_index) % pts.shape[0]
            Ng = N[g]
            S = Se @ Ng
            d = np.maximum(De @ Ng, 1e-30)
            w = np.maximum(We @ Ng, self.FLOOR_W)
            gkw = GKWe @ Ng
            kk = np.maximum(k_gp, self.FLOOR_K)

            f1 = self.F1(kk, w, d, nu, gkw)
            sig_k = f1 * self.SIGMA_K1 + (1.0 - f1) * self.SIGMA_K2
            nu_t = self.eddy_viscosity(kk, w, S, d, nu, rho=1.0)

            #  Production, with the Menter limiter that removes the
            #  stagnation-point anomaly: at a stagnation point the strain rate is
            #  large while the turbulence is weak, and unlimited production would
            #  grow without physical justification.  This geometry HAS a
            #  stagnation point, so the limiter is not optional here.
            Pk = np.minimum(nu_t * S * S,
                            self.PROD_LIM * self.BETA_STAR * kk * w)
            gamma = nu + sig_k * nu_t
            sink = self.BETA_STAR * w          # implicit: beta* omega k
            return gamma, sink, Pk

        def omega_coeff(w_gp, grad_w, x_gp, y_gp, gp_index=0):
            g = int(gp_index) % pts.shape[0]
            Ng = N[g]
            S = Se @ Ng
            d = np.maximum(De @ Ng, 1e-30)
            kk = np.maximum(Ke @ Ng, self.FLOOR_K)
            gkw = GKWe @ Ng
            ww = np.maximum(w_gp, self.FLOOR_W)

            f1 = self.F1(kk, ww, d, nu, gkw)
            sig_w = f1 * self.SIGMA_W1 + (1.0 - f1) * self.SIGMA_W2
            beta = f1 * self.BETA1 + (1.0 - f1) * self.BETA2
            gam = f1 * self.GAMMA1 + (1.0 - f1) * self.GAMMA2
            nu_t = self.eddy_viscosity(kk, ww, S, d, nu, rho=1.0)

            #  Cross-diffusion, the term that makes SST more than a blend.
            cross = 2.0 * (1.0 - f1) * self.SIGMA_W2 / ww * gkw
            gamma = nu + sig_w * nu_t
            sink = beta * ww                   # implicit: beta omega^2
            source = gam * S * S + cross
            return gamma, sink, source

        return k_coeff, omega_coeff

    def coupled_coefficients(self, mesh, maps, u_nodal, mu, rho=1.0,
                             wall_distance=None):
        """Single pointwise callback giving BOTH equations' coefficients.

        Returns ``f(k, w, grad_k, grad_w, x, y, gp_index)`` ->
        ``(Gam_k, sig_k, src_k, Gam_w, sig_w, src_w)``, for
        ``scalar.newton_two_field``.

        WHY THIS EXISTS ALONGSIDE ``coefficient_fns``.
        ``coefficient_fns`` returns two callbacks, each with the OTHER field
        frozen as a nodal array.  That is Picard on the coupling, and the
        coupling here is not weak: nu_t = a1 k / max(a1 omega, S F2) puts k in the
        omega equation and omega in the k equation, both nonlinearly, and F1
        blends the entire constant set using a fourth power of a ratio of the two.
        A segregated solve discards exactly those cross terms.

        Everything is evaluated from the ARGUMENTS rather than from frozen nodal
        data, which has a second benefit: grad(k).grad(omega), needed by F1 and by
        the cross-diffusion term, is formed from the passed gradients instead of a
        pre-computed nodal field.  The Jacobian therefore sees that dependence
        too, and the finite-difference derivatives with respect to the gradient
        components pick it up automatically.
        """
        from . import rans as _rans

        nu = mu / rho
        conn = mesh.connect
        dudx, dudy, dvdx, dvdy = _rans.velocity_gradients(mesh, maps, u_nodal)
        S_nodal = _rans.strain_magnitude(dudx, dudy, dvdx, dvdy)
        d_nodal = (wall_distance if wall_distance is not None
                   else _rans.wall_distance_field(mesh))
        etype = maps.vel_etype
        pts, wts, N, dN = maps.basis(etype, "full")
        Se, De = S_nodal[conn], d_nodal[conn]

        def coeff(k_gp, w_gp, grad_k, grad_w, x_gp, y_gp, gp_index=0):
            g = int(gp_index) % pts.shape[0]
            Ng = N[g]
            S = Se @ Ng
            d = np.maximum(De @ Ng, 1e-30)
            kk = np.maximum(k_gp, self.FLOOR_K)
            ww = np.maximum(w_gp, self.FLOOR_W)

            #  grad(k) . grad(omega), from the passed gradients.
            gkw = grad_k[0] * grad_w[0] + grad_k[1] * grad_w[1]

            f1 = self.F1(kk, ww, d, nu, gkw)
            sig_k = f1 * self.SIGMA_K1 + (1.0 - f1) * self.SIGMA_K2
            sig_w = f1 * self.SIGMA_W1 + (1.0 - f1) * self.SIGMA_W2
            beta = f1 * self.BETA1 + (1.0 - f1) * self.BETA2
            gam = f1 * self.GAMMA1 + (1.0 - f1) * self.GAMMA2
            nu_t = self.eddy_viscosity(kk, ww, S, d, nu, rho=1.0)

            Pk = np.minimum(nu_t * S * S,
                            self.PROD_LIM * self.BETA_STAR * kk * ww)

            #  CROSS-DIFFUSION, GUARDED.  F1 saturates to EXACTLY 1.0 wherever the
            #  wall distance is small (measured: f1 = 1.0000 for every d <= 1e-3
            #  on this configuration), while grad(k).grad(omega) grows without
            #  bound there because omega ~ 1/y^2.  The product then evaluates as
            #  0 * inf = NaN, which poisons the residual on the very first
            #  assembly -- not during the iteration, so it presents as an
            #  immediately singular Jacobian rather than as a divergence.
            #
            #  The term is multiplied by (1 - F1) precisely because it is meant to
            #  be OFF near walls, so returning exactly zero where F1 has saturated
            #  is the intended behaviour rather than a numerical fudge.
            one_m_f1 = 1.0 - f1
            cross = np.where(one_m_f1 > 1e-12,
                             2.0 * one_m_f1 * self.SIGMA_W2 / ww
                             * np.clip(gkw, -1e30, 1e30),
                             0.0)

            return (nu + sig_k * nu_t, self.BETA_STAR * ww, Pk,
                    nu + sig_w * nu_t, beta * ww, gam * S * S + cross)

        return coeff

    #  Relative smoothing width for the min/max limiters in the Newton path.
    #  1e-3 keeps the perturbation to nu_t below 0.1% while making the residual
    #  differentiable; the hard limiter is recovered exactly as this -> 0.
    SMOOTH_FRAC = 1e-3

    def coupled_coefficients_logw(self, mesh, maps, u_nodal, mu, rho=1.0,
                                  wall_distance=None):
        """Coefficients for transporting (k, psi) with psi = log(omega).

        WHY THE CHANGE OF VARIABLE IS NECESSARY, NOT COSMETIC
        -----------------------------------------------------
        Integrated to the wall, omega spans roughly 16 to 8e12 across this
        channel -- twelve orders of magnitude -- because omega ~ 6 nu/(beta1 y^2)
        as y -> 0.  Two consequences, both measured:

          * the sink beta omega^2 reaches ~5e11 at the wall, so the global
            residual norm ||R|| = 2.0e6 is set almost entirely by a handful of
            wall nodes.  At the analytic equilibrium the k equation contributes
            1.77 against the omega equation's 762.  A convergence test or line
            search built on that norm is deciding on irrelevant information.
          * Newton steps that are reasonable for the interior are catastrophic at
            the wall, so damping strong enough to survive the wall makes no
            progress anywhere else.

        With psi = log(omega) the transported variable spans a factor of about
        three instead of 1e12, and the wall singularity becomes a mild
        logarithmic one.  This is standard practice for k-omega.

        THE TRANSFORMED EQUATION.  Substituting omega = e^psi and dividing
        through by e^psi:

            dpsi/dt + u.grad psi = gamma S^2 e^-psi - beta e^psi
                                   + div(Gamma_w grad psi)
                                   + Gamma_w |grad psi|^2
                                   + 2(1-F1) sigma_w2 e^-psi (grad k . grad psi)

        using  div(Gamma e^psi grad psi) = e^psi [div(Gamma grad psi)
                                                  + Gamma |grad psi|^2].

        The extra  Gamma_w |grad psi|^2  term is not optional -- it is exactly
        what the chain rule produces, and dropping it would solve a different
        equation.  Note it depends on the GRADIENT of the unknown, which is
        precisely the class of term whose omission degraded the Spalart-Allmaras
        Newton to first order while still appearing to converge.  The Jacobian
        picks it up automatically because the two-field assembler differentiates
        with respect to the gradient components as well as the values.

        The whole right-hand side is returned as ``src`` with ``sigma = 0``: the
        sink beta e^psi is not linear in psi, so there is no honest way to split
        it into an implicit sigma*psi part, and Newton does not need one -- it
        differentiates the source and recovers the stabilising +beta e^psi on the
        diagonal by itself.
        """
        from . import rans as _rans

        nu = mu / rho
        conn = mesh.connect
        dudx, dudy, dvdx, dvdy = _rans.velocity_gradients(mesh, maps, u_nodal)
        S_nodal = _rans.strain_magnitude(dudx, dudy, dvdx, dvdy)
        d_nodal = (wall_distance if wall_distance is not None
                   else _rans.wall_distance_field(mesh))
        etype = maps.vel_etype
        pts, wts, N, dN = maps.basis(etype, "full")
        Se, De = S_nodal[conn], d_nodal[conn]

        #  psi is clipped only to keep exp() finite; the bounds correspond to
        #  omega from ~2e-22 to ~5e21, far outside any physical range, so the
        #  clip never binds on a converged solution and cannot mask a result.
        PSI_LO, PSI_HI = -50.0, 50.0

        def coeff(k_gp, psi_gp, grad_k, grad_psi, x_gp, y_gp, gp_index=0):
            g = int(gp_index) % pts.shape[0]
            Ng = N[g]
            S = Se @ Ng
            d = np.maximum(De @ Ng, 1e-30)

            psi = np.clip(psi_gp, PSI_LO, PSI_HI)
            w = np.exp(psi)
            kk = np.maximum(k_gp, self.FLOOR_K)

            #  grad(omega) = omega grad(psi), so
            #  grad(k).grad(omega) = omega * (grad k . grad psi).
            gk_gpsi = grad_k[0] * grad_psi[0] + grad_k[1] * grad_psi[1]
            gkw = w * gk_gpsi
            gpsi2 = grad_psi[0] ** 2 + grad_psi[1] ** 2

            f1 = self.F1(kk, w, d, nu, gkw)
            sig_k = f1 * self.SIGMA_K1 + (1.0 - f1) * self.SIGMA_K2
            sig_w = f1 * self.SIGMA_W1 + (1.0 - f1) * self.SIGMA_W2
            beta = f1 * self.BETA1 + (1.0 - f1) * self.BETA2
            gam = f1 * self.GAMMA1 + (1.0 - f1) * self.GAMMA2
            #  SMOOTHED SHEAR-STRESS LIMITER.  nu_t = a1 k / max(a1 omega, S F2)
            #  has a KINK where the two branches cross, and Newton requires a
            #  differentiable residual.  Measured at the stalled state: 713 of
            #  2509 nodes sat within 5% of that switch, the Jacobian check failed
            #  at 5.3e+07 (against 3.3e-08 at a smooth state), and the Newton
            #  direction consequently had NO descent -- ||R|| = 0.1545 was a local
            #  minimum of the residual norm rather than a root.
            #
            #  The smooth maximum
            #      max(a,b) ~= 0.5 (a + b + sqrt((a-b)^2 + eps^2))
            #  is exact as eps -> 0 and differentiable everywhere for eps > 0.
            #  eps is set RELATIVE to the local branch magnitudes, so the
            #  smoothing is a fixed small fraction of the quantity being limited
            #  rather than an absolute number that would mean different things in
            #  different parts of the flow.
            aw = self.A1 * w
            sf2 = S * self.F2(kk, w, d, nu)
            eps_s = self.SMOOTH_FRAC * np.maximum(np.maximum(aw, sf2), 1e-30)
            denom = 0.5 * (aw + sf2 + np.sqrt((aw - sf2) ** 2 + eps_s ** 2))
            nu_t = self.A1 * kk / np.maximum(denom, 1e-30)

            #  --- k equation --------------------------------------------------
            #  Production limiter, smoothed the same way.  (Measured inactive on
            #  this configuration -- 0 of 2509 nodes clipped -- but smoothing it
            #  costs nothing and removes a latent kink for flows where it does
            #  engage, such as the stagnation point on the cylinder.)
            pk_raw = nu_t * S * S
            plim = self.PROD_LIM * self.BETA_STAR * kk * w
            eps_p = self.SMOOTH_FRAC * np.maximum(np.maximum(pk_raw, plim), 1e-30)
            Pk = 0.5 * (pk_raw + plim - np.sqrt((pk_raw - plim) ** 2 + eps_p ** 2))
            Gam_k = nu + sig_k * nu_t
            sink_k = self.BETA_STAR * w

            #  --- psi equation ------------------------------------------------
            Gam_w = nu + sig_w * nu_t
            one_m_f1 = 1.0 - f1
            cross = np.where(one_m_f1 > 1e-12,
                             2.0 * one_m_f1 * self.SIGMA_W2
                             * np.clip(gk_gpsi, -1e30, 1e30) / w,
                             0.0)
            src_psi = (gam * S * S / w - beta * w
                       + Gam_w * gpsi2 + cross)

            return Gam_k, sink_k, Pk, Gam_w, np.zeros_like(psi), src_psi

        return coeff

    def verify_constants(self, verbose=True):
        """Check the derived production coefficients against published values.

        Menter quotes gamma1 = 0.5532 and gamma2 = 0.4403.  Deriving them from
        the log-layer relation and comparing is a genuine check on both the
        relation and the constant set -- if the derivation disagreed with the
        published numbers, one of the two would be wrong.
        """
        g1, g2 = self.GAMMA1, self.GAMMA2
        ref1, ref2 = 0.5532, 0.4403
        e1, e2 = abs(g1 - ref1), abs(g2 - ref2)
        ok = e1 < 5e-4 and e2 < 5e-4
        if verbose:
            print(f"  SST production coefficients (derived, not tabulated):")
            print(f"    gamma_i = beta_i/beta* - sigma_wi kappa^2/sqrt(beta*)")
            print(f"    gamma1 = {g1:.6f}   published {ref1}   "
                  f"diff {e1:.2e}")
            print(f"    gamma2 = {g2:.6f}   published {ref2}   "
                  f"diff {e2:.2e}")
            print(f"    [{'OK' if ok else 'FAIL'}]")
        return ok

    def log_layer_check(self, verbose=True):
        """Verify the log layer is an equilibrium of the INNER constant set.

        In the log layer with F1 = 1 the balance requires

            gamma1 = beta1/beta* - sigma_w1 kappa^2/sqrt(beta*)

        which is how gamma1 is defined, so this is a tautology BY CONSTRUCTION --
        and that is the point.  Stating it explicitly records that the constants
        cannot silently drift out of consistency the way a tabulated value could.

        The genuinely checkable statement is the resulting kappa: inverting the
        relation must return the kappa the model was built with.
        """
        k_impl = float(np.sqrt((self.BETA1 / self.BETA_STAR - self.GAMMA1)
                               * np.sqrt(self.BETA_STAR) / self.SIGMA_W1))
        err = abs(k_impl - self.KAPPA)
        ok = err < 1e-12
        if verbose:
            print(f"  SST log-layer consistency:")
            print(f"    kappa recovered from the constants = {k_impl:.12f}")
            print(f"    kappa the model was built with     = {self.KAPPA:.12f}")
            print(f"    difference = {err:.3e}   [{'OK' if ok else 'FAIL'}]")
        return ok


class KOmegaWilcox(KOmegaSST):
    """Wilcox's original k-omega, as SST with the blending switched off.  [Wilcox88]

    WHY IT IS A SUBCLASS AND NOT A SEPARATE MODEL
    ---------------------------------------------
    SST *is* k-omega plus three additions, and expressing that as inheritance
    makes the additions the visible content rather than something a reader has to
    diff two files to find.  Wilcox k-omega is recovered by:

        F1 == 1          always the inner (k-omega) constant set, never blending
                         to the k-epsilon one
        no cross-diffusion   the  2(1-F1) sigma_w2 (grad k . grad omega)/omega
                             term vanishes identically when F1 = 1, so nothing
                             needs removing -- it removes itself
        no stress limiter    nu_t = k/omega instead of a1 k/max(a1 omega, S F2)

    Only the third is an actual code change.  The first two follow from F1.

    WHAT IT IS FOR, and it is not accuracy.  This model exists in the ladder to
    make a specific defect MEASURABLE rather than asserted: Wilcox k-omega is
    strongly sensitive to the FREE-STREAM value of omega, and SST's blending to
    k-epsilon in the outer region is precisely the repair.  A claim that SST fixes
    something is worth much less than two runs differing only in F1.

    THE CONSTANTS ARE THE INNER SET, unchanged from SST: beta1 = 0.075,
    sigma_k1 = 0.85, sigma_w1 = 0.50, and gamma1 derived from the log-layer
    identity exactly as the parent derives it.  Published Wilcox-88 values differ
    slightly (sigma_k = sigma_w = 0.5, beta = 0.075, gamma = 0.5532); the inner
    SST set is used instead so that the ONLY difference from the parent is the
    blending and the limiter.  That is the honest way to isolate their effect, and
    it is stated because it means this is "SST's inner branch", not a bit-exact
    reproduction of the 1988 paper.

    The wall condition, the floors and every auxiliary function are inherited.
    """

    name = "k-omega (Wilcox)"

    def F1(self, k, omega, d, nu, grad_k_dot_grad_w):
        """Identically one: always the inner constant set.

        Returned as an ARRAY matching the input shape rather than the scalar 1.0,
        because every caller does arithmetic like ``f1 * A + (1 - f1) * B`` and
        then indexes or reduces the result.  A scalar would broadcast correctly
        here and fail somewhere further away.
        """
        return np.ones_like(np.asarray(k, dtype=float))

    def eddy_viscosity(self, k, omega, S, d, nu, rho=1.0):
        """nu_t = k / omega -- the ORIGINAL form, with no shear-stress limiter.

        The limiter is what lets SST predict separation instead of diffusing it
        away, so omitting it is the point of this model rather than a
        simplification of it.  ``S`` and ``d`` are accepted and unused, so the
        signature matches the parent and the two are interchangeable at every
        call site.
        """
        kk = np.maximum(k, self.FLOOR_K)
        ww = np.maximum(omega, self.FLOOR_W)
        return rho * kk / ww

    def log_layer_check(self, verbose=True):
        """The log-layer identity, on the inner constant set alone.

        The parent checks its derived gammas against Menter's published 0.5532 and
        0.4403 and then inverts the log layer.  Here only gamma1 is in play, since
        F1 == 1, so the check is the same identity with the blend removed:

            gamma1 = beta1/beta* - sigma_w1 kappa^2 / sqrt(beta*)

        which must reproduce kappa when inverted.  Verifying this separately
        matters because it is possible to write F1 == 1 and still pick up an outer
        constant somewhere by accident; if that happened, kappa would come back
        wrong here while the parent's own check still passed.
        """
        bs = self.BETA_STAR
        kappa_sq = ((self.BETA1 / bs - self.GAMMA1) * np.sqrt(bs)
                    / self.SIGMA_W1)
        kappa = float(np.sqrt(kappa_sq))
        err = abs(kappa - self.KAPPA)
        ok = err < 1e-12
        if verbose:
            print(f"  k-omega (Wilcox) log-layer consistency, inner set only:")
            print(f"    gamma1 = {self.GAMMA1:.9f}   (derived, not tabulated)")
            print(f"    kappa recovered = {kappa:.12f}")
            print(f"    kappa built in  = {self.KAPPA:.12f}")
            print(f"    difference = {err:.3e}   [{'OK' if ok else 'FAIL'}]")
        return ok

    def verify_reduction(self, verbose=True):
        """This model must BE the parent with F1 = 1 and no limiter, exactly.

        Two identities, both with exact answers, and they are what make the
        subclass trustworthy rather than merely short:

          1. Where SST's limiter is INACTIVE -- a1 omega > S F2, i.e. weak strain
             -- SST's eddy viscosity is a1 k/(a1 omega) = k/omega, which is
             exactly this model's.  So the two must AGREE to round-off there.
          2. Where the limiter IS active, they must DIFFER, and this model must
             give the LARGER nu_t (the limiter can only reduce it).  Asserted as
             an inequality: if they agreed everywhere the limiter would be doing
             nothing and there would be no model here.

        Checked on constructed states rather than a solve, so the result is a
        property of the algebra.
        """
        sst, wil = KOmegaSST(), KOmegaWilcox()
        nu, d = 1e-5, np.full(6, 0.01)

        #  Weak strain: a1*omega dominates, so the limiter is off.
        k1 = np.full(6, 0.1)
        w1 = np.full(6, 1000.0)
        S1 = np.full(6, 1.0)
        f2 = sst.F2(k1, w1, d, nu)
        limiter_off = bool(np.all(sst.A1 * w1 > S1 * f2))
        a = sst.eddy_viscosity(k1, w1, S1, d, nu)
        b = wil.eddy_viscosity(k1, w1, S1, d, nu)
        agree = float(np.abs(a - b).max() / max(float(np.abs(b).max()), 1e-30))
        ok1 = limiter_off and agree < 1e-14

        #  Strong strain: S*F2 dominates, so the limiter engages and caps nu_t.
        k2 = np.full(6, 1.0)
        w2 = np.full(6, 1.0)
        S2 = np.full(6, 5000.0)
        f2b = sst.F2(k2, w2, d, nu)
        limiter_on = bool(np.all(S2 * f2b > sst.A1 * w2))
        c = sst.eddy_viscosity(k2, w2, S2, d, nu)
        e = wil.eddy_viscosity(k2, w2, S2, d, nu)
        ok2 = limiter_on and bool(np.all(e > c * (1.0 + 1e-9)))

        #  F1 must be exactly 1, and therefore 1-F1 exactly 0, so the
        #  cross-diffusion term cannot contribute at all.
        f1 = wil.F1(k1, w1, d, nu, np.full(6, -1e6))
        ok3 = bool(np.all(f1 == 1.0))

        if verbose:
            print(f"  k-omega (Wilcox) as SST's inner branch:")
            print(f"    limiter INACTIVE (weak strain): nu_t agrees to "
                  f"{agree:.2e}   [{'OK' if ok1 else 'FAIL'}]")
            print(f"    limiter ACTIVE (strong strain): SST {c[0]:.4e} < "
                  f"Wilcox {e[0]:.4e}   [{'OK' if ok2 else 'FAIL'}]")
            print(f"    F1 identically 1, so cross-diffusion vanishes   "
                  f"[{'OK' if ok3 else 'FAIL'}]")
        return bool(ok1 and ok2 and ok3)


MODELS = {
    "k_epsilon": KEpsilon,
    "k_omega": KOmegaWilcox,
    "k_omega_sst": KOmegaSST,
}


if __name__ == "__main__":
    print("=" * 78)
    print("  TWO-EQUATION CLOSURE CONSTANT VERIFICATION")
    print("=" * 78)
    ok = True
    ke = KEpsilon()
    ok &= ke.verify_constants()
    print()
    sst = KOmegaSST()
    ok &= sst.verify_constants()
    print()
    ok &= sst.log_layer_check()
    print("-" * 78)
    print(f"  >>> TWO-EQUATION CONSTANTS {'VERIFIED' if ok else 'FAILED'} <<<")
    print("=" * 78)
