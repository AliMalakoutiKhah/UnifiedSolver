# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.physics.fsi -- FLUID-STRUCTURE INTERACTION / VORTEX-INDUCED VIBRATION
================================================================================

WHAT THIS MODULE DOES
---------------------
Lets the cylinder MOVE.  A rigid circular cylinder is mounted on a linear spring
and damper, the flow exerts a force on it, the cylinder responds, and its motion
changes the flow.  When the shedding frequency approaches the structural natural
frequency the two synchronise -- LOCK-IN -- and the amplitude grows far beyond
what the same forcing would produce on a fixed structure  [Williamson04].

Three pieces are needed and are verified SEPARATELY before being connected:

    1. STRUCTURE   a two-degree-of-freedom oscillator, integrated in time.
                   Verified against the exact damped-oscillator solution.
    2. MESH MOTION the fluid mesh must follow the moving boundary (ALE).
                   Verified against the geometric conservation law.
    3. COUPLING    the two solvers must agree at each time step.
                   Verified by the added-mass stability threshold.

WHY THE ORDER MATTERS MORE HERE THAN ANYWHERE ELSE IN THIS PROJECT
------------------------------------------------------------------
An FSI computation has three places to be wrong and they produce the SAME
symptom: an amplitude that is plausible and incorrect.  A too-soft spring, a mesh
that absorbs part of the motion, and a coupling that lags by one step all shift
the response curve.  This project has already been taught three times that a
harness error masquerades as a physics failure, so each of the three pieces gets
a gate that does not involve the other two:

    structure     exact closed-form solution, no fluid at all
    mesh motion   an IDENTITY (uniform flow preserved exactly), no structure
    coupling      a THEOREM (a critical mass ratio exists), no reference data

Only after all three pass is a lock-in amplitude quoted.

THE STRUCTURAL EQUATION AND ITS VIV PARAMETERISATION
----------------------------------------------------
Per unit span, for displacement ``s`` of the cylinder centre,

    m s'' + c s' + k s = F(t)

The literature does not report m, c, k.  It reports three dimensionless groups,
and the module converts:

    m*  = m / (rho_f * pi D^2 / 4)      mass ratio: structure mass over the mass
                                        of the fluid it DISPLACES.  This is the
                                        parameter that decides whether a
                                        partitioned scheme can work at all.
    zeta = c / (2 sqrt(k m))            damping ratio
    U_r  = U / (f_n D),  f_n = (1/2pi) sqrt(k/m)
                                        reduced velocity.  Lock-in occurs near
                                        U_r ~ 5-6 because that is where f_n meets
                                        the Strouhal frequency: St ~ 0.2 means
                                        the shedding period is ~5 D/U.

Note what U_r does: holding U, D and m* fixed and sweeping U_r sweeps the SPRING
STIFFNESS.  The sweep is a structural sweep at fixed flow conditions, which is
why one converged flow field can seed the whole curve.

THE ADDED-MASS EFFECT, WHICH IS THE REAL DIFFICULTY
---------------------------------------------------
Accelerating a body through an incompressible fluid accelerates fluid with it, so
the fluid contributes an inertia proportional to the DISPLACED MASS.  In an
incompressible flow that reaction is instantaneous -- the pressure field is
elliptic, with no time lag to exploit.

A loosely-coupled scheme evaluates the fluid force at the OLD structural position
and so treats that instantaneous inertia explicitly.  Causin, Gerbeau & Nobile
proved the consequence: below a critical mass ratio such a scheme is
UNCONDITIONALLY unstable -- no admissible time step rescues it  [Causin05].  For
a circular cylinder the added mass equals the displaced mass, so the threshold is
exactly m* = 1, and GATE 3 measures the per-step amplification against its closed
form m_a/lhs to 2e-16.

A caveat on a claim that is often repeated and is NOT what this module measures:
"refining dt makes it worse".  A spring does contribute a stabilising O(dt^2)
term to the effective mass, so in principle a coarse step is more stable and
refining could flip the verdict.  In practice it cannot: the flip requires
beta dt^2 k > m_a(1-m*) while resolving the structure requires
dt^2 k < (2 pi/N)^2 m, and at N = 20 steps per period those are compatible only
for m* > 0.998 -- outside the unstable regime.  So the honest statement is that
refining dt does not HELP, not that it hurts.  GATE 3 records both.

The cure is to iterate the fluid and structure to a fixed point within each step,
with Aitken dynamic relaxation to make the iteration contract  [Kuttler08].
The plain fixed point has contraction factor m_a/m and so diverges in the very
regime that needs it, which is why relaxation is a requirement, not a tuning.

References
----------
[Newmark59]        the Newmark-beta integrator used for the structure
[ChungHulbert93]   generalised-alpha for structures (dissipation control)
[Donea82]          the ALE formulation
[Lesoinne96]       the geometric conservation law -- the mesh-motion gate
[Causin05]         added-mass instability of loosely-coupled partitioning
[Kuttler08]        Aitken dynamic relaxation for the FSI fixed point
[Williamson04]     VIV: lock-in, response branches, reduced velocity
[Khalak99]         amplitude-response branches at low mass-damping
[Anagnostopoulos92] laminar VIV at Re ~ 90-150 -- the 2-D-legitimate regime
[Placzek09]        published 2-D laminar VIV at Re = 100 for comparison

Author: Ali Malakouti Khah
================================================================================
"""

import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..fem import assembly as asm
from ..fem import elements as el
from ..fem import mesh as meshmod
from ..fem import solver as slv
from ..config import Formulation, Geometry, MeshType


# =============================================================================
#  SECTION 1 -- THE STRUCTURAL PARAMETERS
# =============================================================================
#  A translation layer, and nothing more.  It exists because every published VIV
#  result is quoted in (m*, zeta, U_r) while the integrator needs (m, c, k), and
#  doing that conversion inline at the call site is how a factor of 2pi gets lost.
#  Each formula is written once, here, with its definition beside it.
# -----------------------------------------------------------------------------

class Oscillator:
    """A linear spring-mass-damper, parameterised the way VIV papers are.

    Physical parameters (per unit span)
    -----------------------------------
    mass, damping, stiffness : m, c, k in  m s'' + c s' + k s = F

    Dimensionless groups  [Williamson04]
    ------------------------------------
        m*   = m / (rho_f pi D^2 / 4)        mass ratio (displaced-fluid mass)
        zeta = c / (2 sqrt(k m))             damping ratio
        omega_n = sqrt(k/m),  f_n = omega_n/(2 pi)
        U_r  = U / (f_n D)                   reduced velocity

    The two constructors are inverses of each other, and ``_self_test`` checks
    that round-trip explicitly -- a conversion used in both directions is worth
    testing in both directions.
    """

    def __init__(self, mass, damping, stiffness, diameter=1.0, rho_f=1.0):
        if mass <= 0.0:
            raise ValueError("mass must be positive")
        if stiffness < 0.0:
            raise ValueError("stiffness must be non-negative")
        if damping < 0.0:
            raise ValueError("damping must be non-negative")
        self.m = float(mass)
        self.c = float(damping)
        self.k = float(stiffness)
        self.D = float(diameter)
        self.rho_f = float(rho_f)

    # -- derived quantities --------------------------------------------------

    @property
    def omega_n(self):
        """Undamped natural angular frequency sqrt(k/m)."""
        return float(np.sqrt(self.k / self.m))

    @property
    def f_n(self):
        """Undamped natural frequency in cycles per unit time."""
        return self.omega_n / (2.0 * np.pi)

    @property
    def zeta(self):
        """Damping ratio c / (2 sqrt(km)).  Zero stiffness gives zero."""
        denom = 2.0 * np.sqrt(self.k * self.m)
        return float(self.c / denom) if denom > 0.0 else 0.0

    @property
    def omega_d(self):
        """DAMPED angular frequency omega_n sqrt(1 - zeta^2).

        This -- not omega_n -- is the frequency actually observed in a free
        decay, and confusing the two is a standard way to mis-read a verification
        result.  For the light damping used in VIV the difference is small
        (zeta = 0.01 shifts it by 0.005%), which is precisely why the error would
        survive a loose tolerance.
        """
        z = self.zeta
        if z >= 1.0:
            return 0.0
        return self.omega_n * float(np.sqrt(1.0 - z * z))

    @property
    def mass_ratio(self):
        """m* = m / (rho_f pi D^2 / 4), the DISPLACED-fluid mass ratio."""
        return self.m / (self.rho_f * np.pi * self.D ** 2 / 4.0)

    @property
    def displaced_mass(self):
        """rho_f pi D^2 / 4 -- also the potential-flow added mass of a cylinder.

        For a circular cylinder the added-mass coefficient is exactly 1, so the
        added mass EQUALS the displaced mass.  That coincidence is why m* alone
        (rather than m* and a separate C_A) sets the added-mass stability limit
        in SECTION 5.
        """
        return self.rho_f * np.pi * self.D ** 2 / 4.0

    def reduced_velocity(self, u_ref):
        """U_r = U / (f_n D).  Infinite for a free (zero-stiffness) body."""
        fn = self.f_n
        return float(u_ref / (fn * self.D)) if fn > 0.0 else np.inf

    # -- the constructor the literature actually implies ---------------------

    @classmethod
    def from_viv_parameters(cls, mass_ratio, zeta, u_r, diameter=1.0,
                            u_ref=1.0, rho_f=1.0):
        """Build from (m*, zeta, U_r) at given D, U and rho_f.

            m       = m* rho_f pi D^2 / 4
            f_n     = U / (U_r D)          <- the DEFINITION of U_r, inverted
            k       = m (2 pi f_n)^2
            c       = 2 zeta sqrt(k m) = 2 zeta m omega_n

        Sweeping U_r therefore varies the STIFFNESS at fixed flow conditions, as
        SECTION 0 of the module docstring notes.
        """
        if u_r <= 0.0:
            raise ValueError("reduced velocity must be positive")
        if mass_ratio <= 0.0:
            raise ValueError("mass ratio must be positive")
        m = mass_ratio * rho_f * np.pi * diameter ** 2 / 4.0
        f_n = u_ref / (u_r * diameter)
        omega_n = 2.0 * np.pi * f_n
        k = m * omega_n ** 2
        c = 2.0 * zeta * m * omega_n
        return cls(m, c, k, diameter=diameter, rho_f=rho_f)

    def summary(self, u_ref=1.0):
        """One-line description, for the run log."""
        return (f"m={self.m:.5g} c={self.c:.5g} k={self.k:.5g} | "
                f"m*={self.mass_ratio:.4g} zeta={self.zeta:.4g} "
                f"f_n={self.f_n:.5g} U_r={self.reduced_velocity(u_ref):.4g}")


# =============================================================================
#  SECTION 2 -- TIME INTEGRATION OF THE STRUCTURE
# =============================================================================
#  THE SCHEME.  Newmark-beta  [Newmark59] advances (s, v, a) by assuming a
#  weighted acceleration over the step:
#
#      s^{n+1} = s^n + dt v^n + dt^2 [ (1/2 - beta) a^n + beta a^{n+1} ]
#      v^{n+1} = v^n + dt      [ (1 -   gamma) a^n + gamma a^{n+1} ]
#
#  Substituting both into  m a^{n+1} + c v^{n+1} + k s^{n+1} = F^{n+1}  gives one
#  scalar equation for a^{n+1}, because the scheme is LINEAR in the unknown
#  acceleration.  No iteration is needed: the structure is linear, and the only
#  nonlinearity in the coupled problem lives in the fluid.
#
#  WHICH MEMBER, AND WHY IT MATTERS FOR VIV.
#      beta=1/4, gamma=1/2   average acceleration.  Second-order, unconditionally
#                            stable, and -- the property that decides it here --
#                            EXACTLY energy-conserving for an undamped free
#                            oscillator.  Any amplitude decay in a VIV run is
#                            then physical or fluid-induced, never the
#                            integrator quietly bleeding energy out of the
#                            response curve being measured.
#      gamma > 1/2           adds numerical damping AND drops the scheme to
#                            first order.  Offered, but never the default: a
#                            damped integrator would corrupt the exact quantity
#                            this module exists to report.
#
#  A period-elongation error remains, O((omega dt)^2) even for the conservative
#  member, so the step is set from the STRUCTURAL period as well as the flow --
#  ``recommended_dt`` does that, and the dt-refinement gate quantifies it rather
#  than assuming it small.
# -----------------------------------------------------------------------------

class NewmarkIntegrator:
    """Newmark-beta integrator for  m s'' + c s' + k s = F(t).

    Operates component-wise on an ``n_dof``-vector, so the same object drives a
    1-DOF transverse oscillator and a 2-DOF (streamwise + transverse) one with no
    change; ``mass``, ``damping`` and ``stiffness`` broadcast.

    State
    -----
    s, v, a : (n_dof,)   displacement, velocity, acceleration at the current time
    t       : float      current time

    Notes
    -----
    The initial acceleration is NOT zero in general.  It is fixed by the
    equation of motion at t=0,  a0 = (F0 - c v0 - k s0)/m, and setting it to
    zero instead is a classic start-up error that injects a spurious transient
    -- one which, in a VIV run, would be indistinguishable from an early
    build-up towards lock-in.  ``reset`` computes it properly.
    """

    def __init__(self, mass, damping, stiffness, n_dof=1,
                 beta=0.25, gamma=0.5):
        self.n_dof = int(n_dof)
        self.m = np.broadcast_to(np.asarray(mass, float), (self.n_dof,)).copy()
        self.c = np.broadcast_to(np.asarray(damping, float), (self.n_dof,)).copy()
        self.k = np.broadcast_to(np.asarray(stiffness, float), (self.n_dof,)).copy()

        if np.any(self.m <= 0.0):
            raise ValueError("mass must be positive in every degree of freedom")
        #  Unconditional stability of Newmark requires 2 beta >= gamma >= 1/2.
        #  Violating it does not fail loudly -- it produces a run that grows
        #  slowly -- so it is checked at construction.
        if gamma < 0.5:
            raise ValueError(f"gamma={gamma} < 1/2 is unstable [Newmark59]")
        if 2.0 * beta < gamma:
            raise ValueError(
                f"2*beta={2*beta} < gamma={gamma}: only CONDITIONALLY stable; "
                "use beta >= gamma/2 (e.g. beta=1/4, gamma=1/2)")
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.reset()

    @property
    def conservative(self):
        """True for the exactly energy-conserving member (1/4, 1/2)."""
        return abs(self.beta - 0.25) < 1e-14 and abs(self.gamma - 0.5) < 1e-14

    def reset(self, s0=0.0, v0=0.0, f0=0.0, t0=0.0):
        """Set the initial state, deriving a0 from the equation of motion."""
        self.s = np.broadcast_to(np.asarray(s0, float), (self.n_dof,)).copy()
        self.v = np.broadcast_to(np.asarray(v0, float), (self.n_dof,)).copy()
        f0 = np.broadcast_to(np.asarray(f0, float), (self.n_dof,)).copy()
        #  a0 from  m a = F - c v - k s  at t = 0, NOT a0 = 0.
        self.a = (f0 - self.c * self.v - self.k * self.s) / self.m
        self.t = float(t0)
        return self

    # -- the step ------------------------------------------------------------

    def predict(self, dt):
        """The part of (s, v) at t+dt that does NOT depend on a^{n+1}.

        Split out because the coupled solver needs it: during the sub-iterations
        of one time step the predictor is FIXED (it is built from the converged
        old state) while only the force changes.  Recomputing it from a partially
        updated state would silently make the history term move within the step
        -- exactly the error ``solver.transient_momentum_step`` warns about on
        the fluid side.
        """
        s_pred = self.s + dt * self.v + dt * dt * (0.5 - self.beta) * self.a
        v_pred = self.v + dt * (1.0 - self.gamma) * self.a
        return s_pred, v_pred

    def step(self, force, dt, commit=True):
        """Advance one step under ``force`` = F at the NEW time level.

        Returns (s, v, a) at t+dt.  With ``commit=False`` the state is left
        untouched and the result is returned as a trial -- which is what the
        strongly-coupled iteration needs, since it evaluates the same step
        repeatedly with different forces before accepting one.
        """
        f = np.broadcast_to(np.asarray(force, float), (self.n_dof,))
        s_pred, v_pred = self.predict(dt)

        #  Solve  m a + c (v_pred + gamma dt a) + k (s_pred + beta dt^2 a) = F
        #  for the single unknown a = a^{n+1}.
        lhs = self.m + self.gamma * dt * self.c + self.beta * dt * dt * self.k
        rhs = f - self.c * v_pred - self.k * s_pred
        a_new = rhs / lhs

        s_new = s_pred + self.beta * dt * dt * a_new
        v_new = v_pred + self.gamma * dt * a_new

        if commit:
            self.s, self.v, self.a = s_new, v_new, a_new
            self.t += dt
        return s_new, v_new, a_new

    def energy(self, s=None, v=None):
        """Mechanical energy  1/2 m v^2 + 1/2 k s^2, summed over the dofs.

        For the undamped conservative member this is constant to round-off,
        which is a check requiring no reference solution at all.
        """
        s = self.s if s is None else s
        v = self.v if v is None else v
        return float(0.5 * np.sum(self.m * v * v) + 0.5 * np.sum(self.k * s * s))


def recommended_dt(osc, u_ref=1.0, steps_per_period=64, strouhal=0.2):
    """A time step resolving BOTH the structural and the shedding period.

    Two clocks run in an FSI computation and the faster governs.  Near lock-in
    they nearly coincide, but away from it -- which is most of a U_r sweep --
    they do not, and sizing dt from the structure alone under-resolves the
    shedding at low U_r while sizing it from the shedding alone under-resolves
    a stiff spring at high U_r.
    """
    periods = []
    if osc.f_n > 0.0:
        periods.append(1.0 / osc.f_n)
    if strouhal > 0.0 and u_ref > 0.0:
        periods.append(osc.D / (strouhal * u_ref))       # T_shed = D/(St U)
    if not periods:
        raise ValueError("no finite period: zero stiffness and zero flow speed")
    return float(min(periods) / steps_per_period)


# =============================================================================
#  SECTION 3 -- EXACT SOLUTIONS, AND THE STRUCTURAL GATE
# =============================================================================
#  The linear oscillator is one of the few things in this project with a genuine
#  CLOSED FORM, so the structural integrator can be verified absolutely rather
#  than by comparison with another computation.  That is worth exploiting fully:
#  three independent checks are made, each sensitive to a different defect.
#
#      free decay        catches a wrong damped frequency and a wrong decay rate
#      forced harmonic   catches a wrong phase -- the one that matters for VIV,
#                        because the fluid does net work on the structure only
#                        through the component of force IN PHASE WITH VELOCITY
#      convergence order catches a scheme that is merely close, rather than right
#
#  The third is the one that has repeatedly earned its place in this project.  A
#  first-order error can hide under a loose tolerance at one step size and look
#  like agreement; only the ORDER distinguishes a correct scheme from a nearly
#  correct one.  This is how the SA Jacobian bug was caught in Phase 3.
# -----------------------------------------------------------------------------

def exact_free_decay(t, osc, s0=1.0, v0=0.0):
    """Exact solution of  m s'' + c s' + k s = 0  (under-damped).

        s(t) = exp(-zeta omega_n t) [ s0 cos(omega_d t)
                                      + ((v0 + zeta omega_n s0)/omega_d)
                                        sin(omega_d t) ]

    Note the envelope decays at zeta*omega_n while the oscillation runs at
    omega_d.  A scheme with the right decay and the wrong frequency, or the
    reverse, is a different bug, and testing both separates them.
    """
    t = np.asarray(t, dtype=float)
    z, wn, wd = osc.zeta, osc.omega_n, osc.omega_d
    if z >= 1.0:
        raise ValueError("exact_free_decay covers the under-damped case only")
    amp = (v0 + z * wn * s0) / wd if wd > 0.0 else 0.0
    return np.exp(-z * wn * t) * (s0 * np.cos(wd * t) + amp * np.sin(wd * t))


def exact_harmonic_response(osc, omega, f_amp=1.0):
    """Steady-state amplitude and phase lag under  F(t) = f_amp cos(omega t).

        s(t) = A cos(omega t - phi)
        A    = (f_amp/k) / sqrt[ (1 - r^2)^2 + (2 zeta r)^2 ] ,   r = omega/omega_n
        phi  = atan2( 2 zeta r , 1 - r^2 )

    THE PHASE IS THE POINT.  At resonance (r=1) the response lags the force by
    exactly 90 degrees regardless of damping, which puts the force in phase with
    the VELOCITY -- the condition for maximum work input per cycle.  VIV lock-in
    is precisely this mechanism with the fluid supplying the forcing, so an
    integrator that gets amplitude right and phase wrong would produce a
    response curve that is subtly and unfixably incorrect.
    """
    r = omega / osc.omega_n
    z = osc.zeta
    denom = np.sqrt((1.0 - r * r) ** 2 + (2.0 * z * r) ** 2)
    amplitude = (f_amp / osc.k) / denom
    phase = np.arctan2(2.0 * z * r, 1.0 - r * r)
    return float(amplitude), float(phase)


def newmark_discrete_frequency(omega, dt):
    """The frequency the CONSERVATIVE Newmark member actually reproduces.

        Omega = (2/dt) * arctan(omega dt / 2)

    This is EXACT, not asymptotic, for (beta, gamma) = (1/4, 1/2) applied to the
    undamped oscillator: that member is the trapezoidal rule on the first-order
    system, whose amplification factor has unit modulus and argument
    2 arctan(omega dt/2).  Expanding gives the familiar period elongation

        Omega/omega = 1 - (omega dt)^2 / 12 + O(dt^4)

    WHY THIS IS USED INSTEAD OF A TOLERANCE.  Comparing a measured frequency
    against the CONTINUOUS omega and demanding closeness only tests that dt was
    small.  Comparing it against this expression tests that the scheme is the
    specific member intended -- a mis-set beta or gamma changes the dispersion
    relation and is caught even at coarse dt, where a loose tolerance on the
    continuous frequency would pass.  Every other Newmark member also damps the
    amplitude, so unit modulus is itself a discriminator.
    """
    return float(2.0 / dt * np.arctan(omega * dt / 2.0))


def integrate_free_decay(osc, t_end, dt, s0=1.0, v0=0.0, beta=0.25, gamma=0.5):
    """Integrate an unforced oscillator; return (t, s, v, energy) histories."""
    integ = NewmarkIntegrator(osc.m, osc.c, osc.k, n_dof=1,
                              beta=beta, gamma=gamma)
    integ.reset(s0=s0, v0=v0, f0=0.0)

    n_steps = int(round(t_end / dt))
    t = np.empty(n_steps + 1)
    s = np.empty(n_steps + 1)
    v = np.empty(n_steps + 1)
    e = np.empty(n_steps + 1)
    t[0], s[0], v[0], e[0] = 0.0, integ.s[0], integ.v[0], integ.energy()

    for n in range(1, n_steps + 1):
        integ.step(0.0, dt)
        t[n], s[n], v[n], e[n] = integ.t, integ.s[0], integ.v[0], integ.energy()
    return t, s, v, e


def integrate_harmonic(osc, omega, f_amp, t_end, dt, beta=0.25, gamma=0.5):
    """Integrate under F = f_amp cos(omega t) from rest; return (t, s)."""
    integ = NewmarkIntegrator(osc.m, osc.c, osc.k, n_dof=1,
                              beta=beta, gamma=gamma)
    #  Start from rest, with a0 consistent with F(0) = f_amp.
    integ.reset(s0=0.0, v0=0.0, f0=f_amp)

    n_steps = int(round(t_end / dt))
    t = np.empty(n_steps + 1)
    s = np.empty(n_steps + 1)
    t[0], s[0] = 0.0, integ.s[0]
    for n in range(1, n_steps + 1):
        t_new = (n) * dt
        #  Force evaluated at the NEW time level: the scheme is implicit in F.
        integ.step(f_amp * np.cos(omega * t_new), dt)
        t[n], s[n] = integ.t, integ.s[0]
    return t, s


def _fit_amplitude_phase(t, s, omega):
    """Least-squares fit of  s ~ A cos(omega t - phi)  over the samples given.

    Fitting  s = P cos(wt) + Q sin(wt)  is linear in (P, Q), so this is an exact
    two-column least-squares problem rather than a nonlinear search -- with
    A = hypot(P, Q) and phi = atan2(Q, P).  Using a fit rather than reading the
    peak makes the measurement insensitive to where the samples happen to fall
    relative to the crest, which at 64 steps per period would otherwise cost
    ~0.1% of the amplitude and confound a real error of the same size.
    """
    M = np.column_stack([np.cos(omega * t), np.sin(omega * t)])
    coef, *_ = np.linalg.lstsq(M, s, rcond=None)
    P, Q = coef
    return float(np.hypot(P, Q)), float(np.arctan2(Q, P))


def verify_structure(verbose=True):
    """GATE 1 -- the structural integrator against exact solutions.

    No fluid, no mesh, no coupling.  If this fails, nothing downstream of it can
    be believed; if it passes, a later discrepancy is not the integrator.
    """
    results = {}
    lines = []

    def say(msg):
        lines.append(msg)
        if verbose:
            print(msg)

    say("=" * 74)
    say(" GATE 1 -- STRUCTURAL INTEGRATOR vs EXACT SOLUTION")
    say("=" * 74)

    # ---- 1. free decay: damped frequency and logarithmic decrement ---------
    #  zeta = 0.05 is light enough to be VIV-realistic but heavy enough that a
    #  wrong decay rate is unmistakable over 10 periods.
    osc = Oscillator(mass=2.0, damping=0.0, stiffness=8.0)
    osc.c = 2.0 * 0.05 * np.sqrt(osc.k * osc.m)          # zeta = 0.05 exactly
    T_n = 1.0 / osc.f_n
    dt = T_n / 200.0
    t, s, v, e = integrate_free_decay(osc, 10.0 * T_n, dt, s0=1.0, v0=0.0)
    s_ex = exact_free_decay(t, osc, s0=1.0, v0=0.0)

    err_decay = float(np.max(np.abs(s - s_ex)) / np.max(np.abs(s_ex)))
    say(f"\n free decay (zeta={osc.zeta:.4f}, 200 steps/period, 10 periods)")
    say(f"   max |s - s_exact| / max|s_exact|      : {err_decay:.3e}")

    #  The logarithmic decrement is an INDEPENDENT reading of the damping: it
    #  uses successive peak heights, not the pointwise error above, so it cannot
    #  agree by accident with a solution that merely tracks the exact curve.
    #      delta = ln(s_i / s_{i+1}) = 2 pi zeta / sqrt(1 - zeta^2)
    peaks = _peak_indices(s)
    if len(peaks) >= 3:
        ratios = s[peaks[:-1]] / s[peaks[1:]]
        delta_meas = float(np.mean(np.log(ratios)))
        delta_exact = 2.0 * np.pi * osc.zeta / np.sqrt(1.0 - osc.zeta ** 2)
        err_delta = abs(delta_meas - delta_exact) / delta_exact
        say(f"   log decrement  measured / exact       : "
            f"{delta_meas:.6f} / {delta_exact:.6f}  ({err_delta:.2e})")
        results["log_decrement_error"] = err_delta
    else:
        err_delta = np.nan
        say("   log decrement: too few peaks to measure")

    #  Damped frequency, compared against what the SCHEME predicts rather than
    #  against the continuous value.  The gap between the two IS the period
    #  elongation, and predicting it is a sharper test than bounding it.
    f_meas = _frequency_from_crossings(t, s)
    f_cont = osc.omega_d / (2 * np.pi)
    #  Dispersion applies to the oscillation frequency; with light damping the
    #  damped frequency inherits the same (omega dt)^2/12 elongation.
    f_disc = newmark_discrete_frequency(osc.omega_d, dt) / (2 * np.pi)
    err_freq_cont = abs(f_meas - f_cont) / f_cont
    err_freq_disc = abs(f_meas - f_disc) / f_disc
    say(f"   damped freq    measured / continuous   : "
        f"{f_meas:.8f} / {f_cont:.8f}  ({err_freq_cont:.2e})")
    say(f"   damped freq    measured / DISCRETE     : "
        f"{f_meas:.8f} / {f_disc:.8f}  ({err_freq_disc:.2e})")
    say(f"     -> the gap to the continuous value is the predicted period "
        f"elongation (omega dt)^2/12 = {(osc.omega_d*dt)**2/12:.2e}")

    results.update(free_decay_error=err_decay,
                   damped_freq_error_continuous=err_freq_cont,
                   damped_freq_error_discrete=err_freq_disc)

    # ---- 2. energy conservation of the undamped conservative member --------
    #  An identity: with c=0 and (beta,gamma)=(1/4,1/2), the discrete energy is
    #  constant.  No reference solution is involved, so this is the cheapest
    #  possible check that the scheme is the one intended.
    osc_u = Oscillator(mass=2.0, damping=0.0, stiffness=8.0)
    _, _, _, e_u = integrate_free_decay(osc_u, 100.0 / osc_u.f_n,
                                        (1.0 / osc_u.f_n) / 64.0)
    drift = float(np.max(np.abs(e_u - e_u[0])) / e_u[0])
    say(f"\n energy drift, undamped, 100 periods     : {drift:.3e}")
    results["energy_drift"] = drift

    # ---- 3. forced harmonic: amplitude AND phase at resonance --------------
    say(f"\n forced harmonic response (steady state, fitted)")
    say(f"   {'omega/omega_n':>13} | {'A meas':>10} {'A exact':>10} {'err':>9}"
        f" | {'phi meas':>9} {'phi exact':>9} {'err':>9}")
    amp_errs, phase_errs = [], []
    spp_f = 256
    osc_f = Oscillator(mass=1.0, damping=0.0, stiffness=(2 * np.pi) ** 2)
    osc_f.c = 2.0 * 0.10 * np.sqrt(osc_f.k * osc_f.m)     # zeta = 0.10
    phi_at_resonance = None
    for ratio in (0.5, 1.0, 1.5):
        omega = ratio * osc_f.omega_n
        #  Run long enough for the homogeneous transient to die: it decays as
        #  exp(-zeta omega_n t), so 40 periods leaves ~1e-11 of it.
        n_per = 40
        T_f = 2.0 * np.pi / omega
        t, s = integrate_harmonic(osc_f, omega, 1.0, n_per * T_f, T_f / spp_f)
        #  Fit over the LAST 10 periods only -- the early part is transient.
        keep = t >= (n_per - 10) * T_f
        A_meas, phi_meas = _fit_amplitude_phase(t[keep], s[keep], omega)
        A_ex, phi_ex = exact_harmonic_response(osc_f, omega, 1.0)
        #  Both conventions are  s = A cos(omega t - phi)  with phi a LAG, so the
        #  fitted phase is compared directly.  (An earlier version negated it
        #  here and reported a 3.14 error at resonance -- the harness, not the
        #  integrator, which is the failure mode this project keeps meeting.)
        dphi = abs(_wrap_pi(phi_meas - phi_ex))
        eA = abs(A_meas - A_ex) / A_ex
        amp_errs.append(eA)
        phase_errs.append(dphi)
        if abs(ratio - 1.0) < 1e-14:
            phi_at_resonance = phi_meas
        say(f"   {ratio:13.2f} | {A_meas:10.6f} {A_ex:10.6f} {eA:9.2e}"
            f" | {phi_meas:9.5f} {phi_ex:9.5f} {dphi:9.2e}")
    results["amplitude_error"] = float(max(amp_errs))
    results["phase_error"] = float(max(phase_errs))

    #  The resonance phase is pi/2 for EVERY damping ratio -- an exact property,
    #  and the one that carries the physics: a force lagging the displacement by
    #  90 degrees is IN PHASE WITH THE VELOCITY, which is the condition for
    #  maximum work input per cycle and therefore the mechanism of VIV lock-in.
    err_res_phase = abs(_wrap_pi(phi_at_resonance - np.pi / 2.0))
    say(f"   resonance phase lag  {phi_at_resonance:.6f} vs pi/2 = "
        f"{np.pi/2:.6f}   ({err_res_phase:.2e})")
    results["resonance_phase_error"] = float(err_res_phase)

    # ---- 4. convergence ORDER, the check that cannot be faked --------------
    #  Halving dt must quarter the error for a second-order scheme.  A first-
    #  order defect (a mis-set gamma, a force sampled at the wrong level) shows
    #  here as order ~1 even while the errors above look acceptable.
    say(f"\n dt-refinement, free decay  (expect order 2)")
    say(f"   {'steps/period':>13} | {'L-inf error':>12} | {'order':>7}")
    osc_o = Oscillator(mass=1.0, damping=0.0, stiffness=(2 * np.pi) ** 2)
    osc_o.c = 2.0 * 0.02 * np.sqrt(osc_o.k * osc_o.m)
    T_o = 1.0 / osc_o.f_n
    errs, spp_list = [], (8, 16, 32, 64, 128)
    for spp in spp_list:
        dt_o = T_o / spp
        t, s, _, _ = integrate_free_decay(osc_o, 5.0 * T_o, dt_o, s0=1.0)
        s_ex = exact_free_decay(t, osc_o, s0=1.0)
        errs.append(float(np.max(np.abs(s - s_ex))))
    orders = [np.log2(errs[i] / errs[i + 1]) for i in range(len(errs) - 1)]
    for i, spp in enumerate(spp_list):
        o = f"{orders[i-1]:7.3f}" if i > 0 else f"{'--':>7}"
        say(f"   {spp:13d} | {errs[i]:12.4e} | {o}")
    order_final = float(orders[-1])
    results["observed_order"] = order_final
    results["orders"] = [float(o) for o in orders]

    # ---- verdict -----------------------------------------------------------
    #  THE TOLERANCES ARE DERIVED, NOT CHOSEN.  A second-order scheme has a real
    #  O(dt^2) error, and a tolerance tighter than it fails a correct code while
    #  one much looser than it passes a first-order one.  Both were observed
    #  while writing this gate.  So each bound below is computed from the
    #  discretisation actually used:
    #
    #    period elongation per period : eps = (omega dt)^2 / 12
    #    phase drift over N periods   : 2 pi N eps      <- free-decay waveform
    #    response amplitude error     : O(eps)          <- forced case
    #
    #  The identities (energy drift, discrete dispersion, resonance phase) get
    #  tolerances near round-off instead, because they are exact statements.
    eps_decay = (osc.omega_d * dt) ** 2 / 12.0
    tol_decay = 2.0 * np.pi * 10.0 * eps_decay          # 10 periods of drift
    eps_forced = (2.0 * np.pi / spp_f) ** 2 / 12.0
    tol_forced_amp = 10.0 * eps_forced
    say(f"\n derived error bounds: free-decay eps={eps_decay:.2e} -> "
        f"tol {tol_decay:.2e} | forced eps={eps_forced:.2e} -> "
        f"tol {tol_forced_amp:.2e}")

    checks = [
        ("free-decay waveform", err_decay, tol_decay),
        ("damped freq vs DISCRETE", err_freq_disc, 1e-6),
        ("log decrement", err_delta, 1e-3),
        ("energy drift (identity)", drift, 1e-12),
        ("forced amplitude", results["amplitude_error"], tol_forced_amp),
        ("forced phase", results["phase_error"], 1e-3),
        ("resonance phase = pi/2", err_res_phase, 1e-3),
    ]
    ok = True
    say("\n" + "-" * 74)
    for name, val, tol in checks:
        good = bool(np.isfinite(val) and val <= tol)
        ok &= good
        say(f"   {'PASS' if good else 'FAIL'}  {name:<26} "
            f"{val:.3e}  (tol {tol:.0e})")
    order_ok = 1.85 <= order_final <= 2.15
    ok &= order_ok
    say(f"   {'PASS' if order_ok else 'FAIL'}  {'observed order':<26} "
        f"{order_final:.3f}      (expect 2.00)")
    say("-" * 74)
    say(f" GATE 1: {'PASSED' if ok else 'FAILED'}")
    say("=" * 74)

    results["passed"] = bool(ok)
    results["report"] = "\n".join(lines)
    return results


def verify_gate_discriminates(verbose=True):
    """Confirm GATE 1 REJECTS a deliberately wrong integrator.

    A gate that passes the correct code proves very little on its own -- a gate
    with a loose enough tolerance passes everything.  What establishes that it
    has teeth is showing it fails a scheme that is wrong in a specific, known
    way.  The control here is Newmark with gamma = 0.6 (with beta = (gamma+1/2)^2/4
    to keep it unconditionally stable), which is a legitimate member of the same
    family, differing only in that it adds numerical dissipation -- and therefore
    drops to FIRST order.

    Two of GATE 1's checks must catch it:
        observed order    2 for the correct member, ~1 for the damped one
        energy identity   round-off for the correct member, catastrophic for it

    The energy check is the more striking: the dissipative member loses ~100% of
    the oscillator's energy over 100 periods.  In a VIV run that would appear as
    a response amplitude that is stable, plausible, and far too small.
    """
    lines = []

    def say(msg):
        lines.append(msg)
        if verbose:
            print(msg)

    say("=" * 74)
    say(" GATE 1 FALSIFICATION -- does the gate reject a WRONG integrator?")
    say("=" * 74)

    osc = Oscillator(mass=1.0, damping=0.0, stiffness=(2 * np.pi) ** 2)
    osc.c = 2.0 * 0.02 * np.sqrt(osc.k * osc.m)
    T = 1.0 / osc.f_n

    #  gamma = 0.6 with beta = (gamma + 1/2)^2 / 4 -- stable, dissipative, O(dt).
    gamma_bad = 0.6
    beta_bad = (gamma_bad + 0.5) ** 2 / 4.0
    variants = [("correct  (1/4, 1/2)", 0.25, 0.5),
                (f"damped   ({beta_bad:.4f}, {gamma_bad})", beta_bad, gamma_bad)]

    say(f"\n {'variant':<22} | {'order':>7} | {'energy drift/100 periods':>24}")
    say(" " + "-" * 62)
    measured = {}
    for label, beta, gamma in variants:
        errs = []
        for spp in (32, 64, 128):
            t, s, _, _ = integrate_free_decay(osc, 5 * T, T / spp, s0=1.0,
                                              beta=beta, gamma=gamma)
            errs.append(float(np.max(np.abs(s - exact_free_decay(t, osc, s0=1.0)))))
        order = float(np.log2(errs[-2] / errs[-1]))

        osc_u = Oscillator(mass=2.0, damping=0.0, stiffness=8.0)
        _, _, _, e = integrate_free_decay(osc_u, 100.0 / osc_u.f_n,
                                          (1.0 / osc_u.f_n) / 64.0,
                                          beta=beta, gamma=gamma)
        drift = float(np.max(np.abs(e - e[0])) / e[0])
        measured[label] = (order, drift)
        say(f" {label:<22} | {order:7.3f} | {drift:24.3e}")

    good_order, good_drift = measured[variants[0][0]]
    bad_order, bad_drift = measured[variants[1][0]]

    #  The gate must ACCEPT the first and REJECT the second, on both counts.
    accepts_good = (1.85 <= good_order <= 2.15) and good_drift <= 1e-12
    rejects_bad = not ((1.85 <= bad_order <= 2.15) and bad_drift <= 1e-12)
    ok = accepts_good and rejects_bad

    say("")
    say(f"   {'PASS' if accepts_good else 'FAIL'}  gate ACCEPTS the correct member")
    say(f"   {'PASS' if rejects_bad else 'FAIL'}  gate REJECTS the dissipative member "
        f"(order {bad_order:.2f}, drift {bad_drift:.1%})")
    say(f" FALSIFICATION: {'PASSED' if ok else 'FAILED'}")
    say("=" * 74)
    return dict(passed=bool(ok), good=measured[variants[0][0]],
                bad=measured[variants[1][0]], report="\n".join(lines))


def _peak_indices(s):
    """Indices of interior local maxima of a sampled signal."""
    s = np.asarray(s, float)
    return np.where((s[1:-1] > s[:-2]) & (s[1:-1] > s[2:]))[0] + 1


def _wrap_pi(angle):
    """Wrap an angle to (-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _frequency_from_crossings(t, s):
    """Frequency from mean spacing of upward zero crossings.

    Linear interpolation locates each crossing to sub-sample accuracy; using the
    raw sample index instead would quantise the period to dt and cap the
    measurable accuracy at ~1/(2*steps_per_period), which is far coarser than
    the error being measured.
    """
    s = np.asarray(s, float)
    idx = np.where((s[:-1] <= 0.0) & (s[1:] > 0.0))[0]
    if idx.size < 2:
        return np.nan
    frac = -s[idx] / (s[idx + 1] - s[idx])
    t_cross = t[idx] + frac * (t[idx + 1] - t[idx])
    return float(1.0 / np.mean(np.diff(t_cross)))


# =============================================================================
#  SECTION 4 -- ALE MESH MOTION
# =============================================================================
#  THE PROBLEM.  The cylinder moves, so the mesh must move with it.  Only the
#  boundary displacement is known; the interior node positions are a choice, and
#  the requirement on that choice is simply that no element inverts and that
#  quality degrades as slowly as possible.
#
#  THE METHOD.  Harmonic extension: solve a Laplace problem for the displacement
#  field with the known boundary motion as Dirichlet data,
#
#      -div( kappa_e grad d ) = 0 ,    d = d_body on the body, d = 0 far away
#
#  each component independently.  Laplace is used because its solution is the
#  smoothest interpolation of the boundary data, and because the operator is the
#  one already assembled elsewhere in this project.
#
#  THE STIFFENING, kappa_e, AND WHY IT IS NOT OPTIONAL.  Plain harmonic extension
#  spreads distortion uniformly in the SOLVED variable, which means it spreads it
#  uniformly in absolute terms -- and an absolute distortion that a large far-field
#  element shrugs off will inverta thin boundary-layer element next to the wall.
#  The cure is to make small elements stiffer, so they translate rigidly and the
#  distortion is pushed out into the large elements that can absorb it:
#
#      kappa_e = (V_max / V_e)^chi ,   chi ~ 1
#
#  This is the standard Jacobian-based stiffening; chi = 0 recovers plain
#  harmonic extension, which is retained so the difference can be MEASURED rather
#  than asserted (``compare_stiffening`` below does that).
#
#  THE MESH VELOCITY, w, WHICH IS WHERE THE SUBTLETY LIVES.  The fluid equations
#  on a moving mesh replace the convective velocity u by the RELATIVE velocity
#  u - w  [Donea82].  So w must be consistent with the mesh positions the same
#  scheme uses, i.e. obtained by differencing the coordinates with the SAME time
#  discretisation, not by interpolating the structural velocity:
#
#      w^{n+1} = (x^{n+1} - x^n) / dt        for a first-order step
#
#  Deriving w any other way breaks the geometric conservation law even when every
#  individual piece looks right -- and a broken GCL shows up as a slow spurious
#  drift, not as a crash.
#
#  THE GATE  [Lesoinne96].  A moving-mesh scheme must preserve a uniform flow
#  EXACTLY.  This is an identity, not a benchmark, so the tolerance is round-off
#  and any deviation is unambiguously an error.  Two forms are checked:
#
#      volume GCL          d|Omega|/dt  ==  INT div(w)  ==  INT_boundary w.n
#      free-stream         u = const stays exactly const while the mesh moves
# -----------------------------------------------------------------------------

def mesh_motion_stiffness(mesh, maps, chi=1.0):
    """Scalar stiffness matrix for harmonic mesh motion, with stiffening.

        K_ab = INT kappa_e grad N_a . grad N_b dOmega ,
        kappa_e = (V_max / V_e)^chi

    Assembled on the VELOCITY mesh (the geometry basis), and returned as a
    scalar operator of size ``mesh.n_nodes``: the two displacement components
    share the same matrix and differ only in their boundary data, so one
    factorisation serves both.
    """
    etype = maps.vel_etype
    xy = mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "full")

    #  Element volumes, for the stiffening weight.
    vol = np.zeros(maps.Ne)
    for g in range(pts.shape[0]):
        _, detJ = el.jacobian_data(xy, dN[g])
        vol += wts[g] * detJ
    if np.any(vol <= 0.0):
        raise ValueError("mesh_motion_stiffness: non-positive element volume; "
                         "the mesh is already inverted")
    kappa = (vol.max() / vol) ** chi

    K = np.zeros((maps.Ne, etype.n_nodes, etype.n_nodes))
    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])
        w = wts[g] * detJ * kappa
        K += w[:, None, None] * np.einsum("eai,ebi->eab", gxy, gxy)
    return K, kappa


def _scatter_scalar(mesh, maps, blocks):
    """Assemble a per-element scalar block into a global (n_nodes, n_nodes) CSR."""
    conn = mesh.connect
    n = mesh.coords.shape[0]
    R = np.repeat(conn[:, :, None], conn.shape[1], axis=2).ravel()
    C = np.repeat(conn[:, None, :], conn.shape[1], axis=1).ravel()
    return sp.coo_matrix((np.asarray(blocks).ravel(), (R, C)),
                         shape=(n, n)).tocsr()


def solve_mesh_displacement(mesh, maps, fixed_nodes, fixed_values, chi=1.0):
    """Harmonic extension of a prescribed boundary displacement.

    Parameters
    ----------
    fixed_nodes  : (nf,) int    nodes with prescribed displacement
    fixed_values : (nf, 2)      their (dx, dy)
    chi          : float        stiffening exponent; 0 = plain harmonic

    Returns
    -------
    (n_nodes, 2) displacement field.

    Both components are solved with ONE factorisation of the same matrix, which
    is not merely an optimisation -- it guarantees the two components see
    identical stiffening, and asymmetric stiffening between x and y would rotate
    the mesh spuriously.
    """
    K, _ = mesh_motion_stiffness(mesh, maps, chi=chi)
    A = _scatter_scalar(mesh, maps, K).tolil()

    n = mesh.coords.shape[0]
    fixed = np.asarray(fixed_nodes, dtype=np.int64)
    vals = np.asarray(fixed_values, dtype=float).reshape(-1, 2)

    free_mask = np.ones(n, dtype=bool)
    free_mask[fixed] = False

    #  Row-elimination Dirichlet: identity on constrained rows, and the known
    #  values carried to the right-hand side of the free rows.  Done by slicing
    #  rather than by zeroing rows, so the reduced system stays symmetric and
    #  positive definite and a Cholesky-grade solver remains valid.
    A = A.tocsr()
    A_ff = A[free_mask][:, free_mask]
    A_fc = A[free_mask][:, fixed]

    d = np.zeros((n, 2))
    d[fixed] = vals
    rhs = -(A_fc @ vals)
    if A_ff.shape[0] > 0:
        sol = spla.spsolve(A_ff.tocsc(), rhs)
        d[free_mask] = sol.reshape(-1, 2) if sol.ndim == 1 else sol
    return d


class MovingMesh:
    """A mesh that can be displaced, with a consistent mesh velocity.

    Holds the REFERENCE coordinates and applies displacement relative to them,
    rather than accumulating increments onto the current position.  Accumulating
    would let round-off and any solver tolerance drift into a permanent shape
    error over the tens of thousands of steps a VIV run takes; referencing makes
    the mesh a pure function of the current boundary displacement.

    ``mesh.sets`` (the boundary node classification) is NOT recomputed when the
    mesh moves.  It is built by geometric predicates on the original coordinates,
    and re-running them on a displaced mesh would silently reclassify nodes near
    a moved boundary -- turning a wall into an interior node mid-run.  Topology is
    fixed; only positions change.
    """

    def __init__(self, mesh, maps, chi=1.0):
        self.mesh = mesh
        self.maps = maps
        self.chi = float(chi)
        self.x_ref = mesh.coords.copy()
        self.d = np.zeros_like(self.x_ref)          # current displacement
        self.d_old = np.zeros_like(self.x_ref)      # previous time level
        self.w = np.zeros_like(self.x_ref)          # mesh velocity

    # -- geometry ------------------------------------------------------------

    def set_displacement(self, fixed_nodes, fixed_values):
        """Solve the harmonic extension and move the mesh to it."""
        self.d = solve_mesh_displacement(self.mesh, self.maps,
                                         fixed_nodes, fixed_values, chi=self.chi)
        self.mesh.coords = self.x_ref + self.d
        self.mesh.quality(recompute=True)
        return self.d

    def set_rigid_displacement(self, fixed_nodes, offset):
        """Displace ``fixed_nodes`` by a single rigid offset (the cylinder case)."""
        offset = np.asarray(offset, float).reshape(1, 2)
        vals = np.repeat(offset, len(fixed_nodes), axis=0)
        return self.set_displacement(fixed_nodes, vals)

    def advance(self, dt):
        """Freeze the current position as 'old' and set the mesh velocity.

            w = (d - d_old) / dt

        Differencing the DISPLACEMENTS is identical to differencing the
        coordinates, since the reference position cancels -- and it is the form
        the geometric conservation law is stated in.
        """
        self.w = (self.d - self.d_old) / dt
        self.d_old = self.d.copy()
        return self.w

    def restore(self):
        """Return the mesh to its reference configuration."""
        self.mesh.coords = self.x_ref.copy()
        self.d[:] = 0.0
        self.d_old[:] = 0.0
        self.w[:] = 0.0
        self.mesh.quality(recompute=True)

    # -- diagnostics ---------------------------------------------------------

    def volume(self, coords=None):
        """Total domain volume by quadrature, on ``coords`` (default: current)."""
        etype = self.maps.vel_etype
        xy = (self.mesh.element_coords() if coords is None
              else coords[self.mesh.connect])
        pts, wts, N, dN = self.maps.basis(etype, "full")
        vol = 0.0
        for g in range(pts.shape[0]):
            _, detJ = el.jacobian_data(xy, dN[g])
            vol += float(np.sum(wts[g] * detJ))
        return vol

    def integral_div_w(self, coords=None, w=None):
        """INT div(w) dOmega, evaluated on a CHOSEN configuration.

        The right-hand side of the geometric conservation law.  Computed from the
        nodal mesh velocity through the same basis the flow solver uses, because
        the GCL is a statement about the DISCRETE operators, and evaluating it
        with an exact divergence instead would test nothing.

        WHY ``coords`` IS AN ARGUMENT RATHER THAN "the current mesh".  div(w) is
        integrated over a domain that is itself moving, so the answer depends on
        WHICH configuration the integral is taken over, and the discrete GCL is
        the statement that one particular choice makes it exact  [Lesoinne96]:

            (|Omega^{n+1}| - |Omega^n|)/dt  ==  INT_{Omega^{n+1/2}} div(w)

        For straight-sided triangles moving linearly in time, each element area
        is a QUADRATIC function of t, and the mean value of a quadratic's
        derivative over an interval is its derivative at the MIDPOINT -- so the
        mid-configuration evaluation is exact, while the endpoint ones carry an
        O(dt) error.  ``verify_mesh_motion`` measures all three rather than
        asserting this.
        """
        etype = self.maps.vel_etype
        xy = (self.mesh.element_coords() if coords is None
              else coords[self.mesh.connect])
        w = self.w if w is None else w
        pts, wts, N, dN = self.maps.basis(etype, "full")
        We = w[self.mesh.connect]                   # (Ne, nvn, 2)
        total = 0.0
        for g in range(pts.shape[0]):
            Jinv, detJ = el.jacobian_data(xy, dN[g])
            gxy = el.push_forward(Jinv, dN[g])      # (Ne, nvn, 2)
            div_w = np.einsum("eai,eai->e", We, gxy)
            total += float(np.sum(wts[g] * detJ * div_w))
        return total

    def min_quality(self):
        """Smallest Jacobian determinant -- negative means an inverted element."""
        q = self.mesh.quality(recompute=True)
        return float(q["min_detJ"])


def ale_convective_velocity(u_nodal, w_nodal):
    """The ALE relative velocity  c = u - w, laid out as the solver expects.

        ``u_nodal``  (2*n_nodes,) interleaved [u0, v0, u1, v1, ...]
        ``w_nodal``  (n_nodes, 2) mesh velocity

    Trivial arithmetic, given its own function for one reason: this subtraction
    is the ENTIRE difference between a Eulerian and an ALE convective term
    [Donea82], and leaving it inline at each call site is how one of several
    call sites ends up missing it.  A missing  -w  does not crash; it produces a
    body that sheds vortices while the flow behaves as though it were still.
    """
    c = np.asarray(u_nodal, float).copy()
    w = np.asarray(w_nodal, float)
    c[0::2] -= w[:, 0]
    c[1::2] -= w[:, 1]
    return c


# =============================================================================
#  SECTION 6 -- PARTITIONED COUPLING
# =============================================================================
#  Ordering note: the mesh-motion GATE (``verify_mesh_motion``) follows this
#  section rather than sitting with SECTION 4, because the two gates read best
#  together at the end of the module.  The dependency runs the other way -- the
#  coupling uses SECTION 4's ``MovingMesh``, not the gate.
#  THE PARTITIONED IDEA.  Keep the flow solver and the structural solver
#  separate, and exchange only forces and displacements at the interface.  This
#  is what lets a verified Navier-Stokes kernel and a verified structural
#  integrator be reused unchanged, which is the whole reason GATES 1 and 2 were
#  worth building separately.  The alternative -- a monolithic system with both
#  physics in one matrix -- is more robust and far more invasive.
#
#  THE PRICE, AND IT IS NOT SMALL.  Accelerating a body through an incompressible
#  fluid accelerates fluid with it.  The reaction is proportional to the body's
#  ACCELERATION and, because the pressure field of an incompressible flow is
#  elliptic, it is INSTANTANEOUS -- there is no time lag to exploit.  For a
#  circular cylinder the added mass is exactly the displaced mass,
#
#      m_a = rho_f pi D^2 / 4 ,        so     m / m_a = m*  exactly.
#
#  A loosely-coupled (explicit) scheme evaluates the fluid force at the OLD
#  structural state, which treats that instantaneous inertia EXPLICITLY.  Doing
#  so amplifies the acceleration by m_a/m = 1/m* each step, so
#
#      m* > 1   stable        m* < 1   DIVERGENT, and unconditionally so: the
#                                      amplification tends to m_a/m as dt -> 0,
#                                      so no admissible step rescues it
#                                      [Causin05].  See GATE 3 (1b) for why the
#                                      stronger folk claim -- that refining dt
#                                      makes it WORSE -- is not reproducible:
#                                      the spring's stabilising O(dt^2) term is
#                                      only decisive when dt is too coarse to
#                                      resolve the structure at all.
#
#  THE CURE.  Iterate the fluid and structure to a fixed point WITHIN the step
#  (strong coupling).  The plain fixed-point iteration has the same contraction
#  factor 1/m* and so diverges in the same regime, which is why relaxation is
#  not a refinement but a requirement.  Aitken's method chooses the relaxation
#  factor from the two most recent residuals  [Kuttler08]:
#
#      omega^k = -omega^{k-1} (r^{k-1} . (r^k - r^{k-1})) / |r^k - r^{k-1}|^2
#
#  and for a scalar linear fixed point it is exact -- it lands on the solution in
#  one corrected step, whatever the mass ratio.  The demonstration below measures
#  that rather than asserting it.
# -----------------------------------------------------------------------------

class Coupling:
    """Coupling scheme selector.  Plain strings, kept in one place."""
    EXPLICIT = "explicit"                 # loose: force at the old state
    IMPLICIT = "implicit"                 # strong: fixed point, no relaxation
    IMPLICIT_FIXED = "implicit_fixed"     # strong: constant relaxation factor
    IMPLICIT_AITKEN = "implicit_aitken"   # strong: Aitken dynamic relaxation

    ALL = (EXPLICIT, IMPLICIT, IMPLICIT_FIXED, IMPLICIT_AITKEN)


def aitken_factor(omega_prev, r_prev, r_curr, omega_max=2.0, omega_min=1e-3):
    """Aitken relaxation factor from two successive residuals  [Kuttler08].

        omega^k = -omega^{k-1} (r^{k-1}.(r^k - r^{k-1})) / |r^k - r^{k-1}|^2

    Note the SIGN.  The formula is often quoted without it, and with the wrong
    sign the iteration relaxes away from the solution while still producing a
    decreasing-looking factor -- so it fails slowly rather than obviously.

    Falls back to the previous factor when the residual difference underflows,
    which happens exactly when the iteration has already converged and the
    quotient becomes 0/0.
    """
    dr = np.asarray(r_curr, float) - np.asarray(r_prev, float)
    denom = float(np.dot(dr, dr))
    if denom <= 1e-300:
        return omega_prev
    omega = -omega_prev * float(np.dot(np.asarray(r_prev, float), dr)) / denom
    #  Clamp: Aitken can overshoot on a strongly nonlinear step, and an
    #  unbounded factor turns a slow iteration into a divergent one.
    if not np.isfinite(omega):
        return omega_prev
    return float(np.clip(omega, omega_min, omega_max))


def couple_step(integrator, fluid_force, dt, scheme=Coupling.IMPLICIT_AITKEN,
                max_iter=50, tol=1e-10, omega0=0.5, history=None):
    """Advance ONE time step of the coupled fluid-structure problem.

    Parameters
    ----------
    integrator : NewmarkIntegrator      the structure, at time level n
    fluid_force : callable(s, v, a) -> array
        The fluid's force on the body given a trial structural state.  This is
        the ONLY thing that differs between the model problem used for the
        stability demonstration and a real Navier-Stokes evaluation, which is
        the point: the coupling algorithm under test is the same in both.
    scheme : one of ``Coupling.*``
    history : list, optional            appended with per-iteration residuals

    Returns
    -------
    dict with the accepted state, the iteration count and the convergence flag.

    THE STRUCTURE OF THE ITERATION.  The predictor is computed ONCE, outside the
    loop, from the converged old state -- see ``NewmarkIntegrator.predict``.  A
    predictor refreshed inside the loop would make the history term move within
    the step, integrating a different equation from the one intended, which is
    the same trap ``solver.transient_momentum_step`` documents on the fluid side.
    """
    if scheme not in Coupling.ALL:
        raise ValueError(f"unknown coupling scheme '{scheme}'; "
                         f"expected one of {Coupling.ALL}")

    #  --- loose coupling: one force evaluation at the OLD state -------------
    if scheme == Coupling.EXPLICIT:
        f = fluid_force(integrator.s, integrator.v, integrator.a)
        s, v, a = integrator.step(f, dt, commit=True)
        return dict(s=s, v=v, a=a, iterations=1, converged=True,
                    residual=np.nan, omega=np.nan)

    #  --- strong coupling: iterate to a fixed point within the step ---------
    #  The iterate is the DISPLACEMENT: it is what the fluid mesh consumes, and
    #  relaxing the displacement (rather than the force) is what [Kuttler08]
    #  analyses.
    s_k = integrator.s.copy()
    omega = float(omega0)
    r_prev = None
    converged = False
    res = np.inf

    for k in range(1, max_iter + 1):
        #  Structure's response to the force the fluid exerts at the current
        #  iterate.  ``commit=False``: this is a trial, not an accepted state.
        v_k, a_k = _state_from_displacement(integrator, s_k, dt)
        f_k = fluid_force(s_k, v_k, a_k)
        s_new, v_new, a_new = integrator.step(f_k, dt, commit=False)

        #  Interface residual: how far the structure's answer is from the
        #  displacement the fluid was evaluated at.  A fixed point has r = 0.
        r_k = s_new - s_k
        res = float(np.linalg.norm(r_k) /
                    max(np.linalg.norm(s_new), 1e-30)) if np.any(s_new) \
            else float(np.linalg.norm(r_k))
        if history is not None:
            history.append(dict(iteration=k, residual=res, omega=omega))

        if res < tol:
            converged = True
            break

        #  Relaxation factor for this iteration.
        if scheme == Coupling.IMPLICIT:
            omega = 1.0                       # no relaxation: pure fixed point
        elif scheme == Coupling.IMPLICIT_FIXED:
            omega = float(omega0)
        else:                                  # Aitken
            if r_prev is not None:
                omega = aitken_factor(omega, r_prev, r_k)
        r_prev = r_k.copy()

        s_k = s_k + omega * r_k

        #  Bail out on a diverging iteration rather than running to max_iter
        #  producing inf: the demonstration below needs the FACT of divergence,
        #  and an overflow warning is a worse record of it than a flag.
        if not np.all(np.isfinite(s_k)) or res > 1e12:
            return dict(s=s_k, v=integrator.v, a=integrator.a, iterations=k,
                        converged=False, residual=res, omega=omega,
                        diverged=True)

    #  Accept the converged state.
    f_final = fluid_force(s_k, *_state_from_displacement(integrator, s_k, dt))
    s, v, a = integrator.step(f_final, dt, commit=True)
    return dict(s=s, v=v, a=a, iterations=k, converged=converged,
                residual=res, omega=omega, diverged=False)


def _state_from_displacement(integrator, s_trial, dt):
    """Velocity and acceleration implied by a trial displacement, via Newmark.

    Inverting the displacement update for the acceleration,

        a = (s - s_pred) / (beta dt^2) ,     v = v_pred + gamma dt a

    keeps the trial state CONSISTENT with the integrator: the fluid must be
    evaluated at a (s, v, a) triple the structural scheme could actually produce.
    Feeding it, say, a finite-difference velocity instead would make the fluid
    and structure disagree about what "the interface state" means, and the fixed
    point would converge to something that satisfies neither.
    """
    s_pred, v_pred = integrator.predict(dt)
    a = (np.asarray(s_trial, float) - s_pred) / (integrator.beta * dt * dt)
    v = v_pred + integrator.gamma * dt * a
    return v, a



def added_mass_fluid(m_added, c_fluid=0.0):
    """A MODEL fluid: pure added-mass reaction, optionally with linear damping.

        F = -m_a a  -  c_f v

    WHAT THIS IS AND IS NOT.  It is not a flow solver and makes no claim to be.
    It is the exact linear reaction of an incompressible fluid to a body
    accelerating through it, which is the single term responsible for the
    partitioned-coupling instability.  Using it here means the stability
    demonstration has a CLOSED-FORM answer to be checked against, instead of a
    Navier-Stokes result that would itself need validating first.

    The coupling algorithm exercised against this model is the same
    ``couple_step`` a real flow solver would drive -- only ``fluid_force``
    changes.  So a pass here is evidence about the coupling, not about the model.
    """
    def force(s, v, a):
        return -m_added * np.asarray(a, float) - c_fluid * np.asarray(v, float)
    return force


def verify_added_mass(verbose=True):
    """GATE 3 -- the added-mass instability, against its closed-form growth rate.

    Four things are established, in order of how much they matter:

      1. The explicit scheme's per-step amplification is exactly  m_a / lhs,
         where lhs = m + gamma dt c + beta dt^2 k  is the integrator's effective
         mass.  Measured against the closed form.
      2. Its stability threshold is m* = 1, and refining dt DOES NOT HELP -- the
         growth rate is essentially dt-independent.  This is the claim worth
         demonstrating, because it contradicts the habit every other instability
         in this project has taught.
      3. The plain fixed-point iteration diverges in the SAME regime, so
         relaxation is required rather than merely helpful.
      4. Aitken relaxation converges there, and for this scalar linear fixed
         point it does so in a bounded, mass-ratio-independent iteration count.
    """
    results = {}
    lines = []

    def say(msg):
        lines.append(msg)
        if verbose:
            print(msg)

    say("=" * 74)
    say(" GATE 3 -- ADDED-MASS INSTABILITY vs CLOSED-FORM GROWTH RATE")
    say("=" * 74)

    #  A cylinder in water-like fluid.  m_a = rho_f pi D^2/4 = displaced mass,
    #  so m* = m/m_a exactly -- the mass ratio IS the stability parameter.
    rho_f, D = 1.0, 1.0
    m_a = rho_f * np.pi * D * D / 4.0
    say(f"\n cylinder: added mass m_a = rho_f pi D^2/4 = {m_a:.10f}")
    say(f" so the reduced mass m* = m/m_a exactly; m* = 1 is the threshold.")

    # ---- 1 & 2. explicit amplification vs the closed form, across dt --------
    say(f"\n 1. EXPLICIT (loose) coupling: measured amplification per step")
    say(f"    {'m*':>6} {'dt':>8} {'measured':>12} {'m_a/lhs':>12} "
        f"{'ratio':>9}  verdict")
    amp_err = 0.0
    dt_spread = {}
    for m_star in (2.0, 1.5, 1.01, 0.99, 0.5):
        m = m_star * m_a
        row = []
        for dt in (1e-2, 1e-3, 1e-4):
            #  Undamped, unsprung body: isolates the inertial coupling.  Any
            #  stiffness would add its own dt-dependence and muddy the claim.
            integ = NewmarkIntegrator(mass=m, damping=0.0, stiffness=0.0)
            integ.reset(s0=0.0, v0=0.0, f0=0.0)
            #  Seed a small acceleration, then let the coupling act on it.
            integ.a = np.array([1e-8])
            fluid = added_mass_fluid(m_a)
            a_hist = [abs(float(integ.a[0]))]
            for _ in range(12):
                couple_step(integ, fluid, dt, scheme=Coupling.EXPLICIT)
                a_hist.append(abs(float(integ.a[0])))
            #  Geometric growth rate from the last few steps.
            ratios = [a_hist[i + 1] / a_hist[i] for i in range(len(a_hist) - 1)
                      if a_hist[i] > 0.0]
            meas = float(np.median(ratios[-5:])) if ratios else np.nan
            lhs = m                              # c = k = 0
            pred = m_a / lhs
            row.append(meas)
            amp_err = max(amp_err, abs(meas / pred - 1.0))
            if dt == 1e-3:
                verdict = "GROWS" if meas > 1.0 else "decays"
                say(f"    {m_star:6.2f} {dt:8.0e} {meas:12.6f} {pred:12.6f} "
                    f"{meas / pred:9.6f}  {verdict}")
        dt_spread[m_star] = max(row) - min(row)

    say(f"\n    amplification matches m_a/lhs to {amp_err:.2e} relative "
        f"over all m* and dt")
    say(f"    spread across dt = 1e-2 .. 1e-4, per m*:")
    for m_star, sp in dt_spread.items():
        say(f"      m* = {m_star:5.2f}   max-min over 3 decades of dt = {sp:.3e}")
    max_spread = max(dt_spread.values())
    say(f"    -> the growth rate is dt-INDEPENDENT to {max_spread:.1e}.")
    say(f"    HONEST CAVEAT: with c = k = 0 the effective mass is ALGEBRAICALLY")
    say(f"       lhs = m, so dt cannot appear and the spread above is exactly")
    say(f"       zero by construction, not by measurement.  That isolates the")
    say(f"       inertial coupling cleanly, but it proves dt-independence only")
    say(f"       in the case where it is trivial.  The stronger claim -- that")
    say(f"       refining dt makes matters WORSE -- needs a real spring, below.")
    results.update(explicit_amp_error=amp_err, explicit_dt_spread=max_spread)

    # ---- 1b. why a spring does not rescue the explicit scheme --------------
    #  With a real spring  lhs = m + gamma dt c + beta dt^2 k  does depend on dt,
    #  and it EXCEEDS m -- so a coarse step really is more stable.  The tempting
    #  next sentence is "so refining dt destabilises it", and writing that was
    #  the first version of this check.  The measurement refused to produce the
    #  flip, and the algebra says why: the two requirements are incompatible.
    #
    #      coarse step stable   needs   beta dt^2 k > m_a (1 - m*)
    #      structure resolved   needs   dt^2 k < (2 pi / N)^2 m   for N steps
    #                                            per structural period
    #
    #  Dividing, a flip requires  (2 pi/N)^2 m* > 4 (1 - m*), i.e. at N = 20
    #  steps per period  m* > 0.998 -- outside the unstable regime entirely.
    #  So the stabilising term is only big enough to matter when dt is so large
    #  the structural dynamics are not resolved at all.
    #
    #  The correct statement is therefore the one [Causin05] actually makes:
    #  the scheme is UNCONDITIONALLY unstable for m* < 1 -- no admissible dt
    #  rescues it -- rather than the folk version "refining dt makes it worse".
    say(f"\n 1b. does a SPRING rescue the explicit scheme? (m* = 0.9, k = 200)")
    m_star_s, k_s = 0.9, 200.0
    m_s = m_star_s * m_a
    T_s = 2.0 * np.pi * np.sqrt(m_s / k_s)
    say(f"     structural period T = {T_s:.5f}")
    say(f"     {'dt':>9} {'steps/T':>9} {'lhs':>10} {'m_a/lhs':>10} "
        f"{'measured':>11} {'ratio':>8}  verdict")
    amp_err_s, resolved_amps = 0.0, []
    for dt in (1e-1, 3e-2, 1e-2, 1e-3):
        integ = NewmarkIntegrator(mass=m_s, damping=0.0, stiffness=k_s)
        integ.reset(s0=0.0, v0=0.0, f0=0.0)
        integ.a = np.array([1e-10])
        fluid = added_mass_fluid(m_a)
        lhs = m_s + integ.beta * dt * dt * k_s
        pred = m_a / lhs
        nstep, norms = 60, []
        for _ in range(nstep):
            couple_step(integ, fluid, dt, scheme=Coupling.EXPLICIT)
            norms.append(max(np.sqrt(m_s * float(integ.v[0]) ** 2
                                     + k_s * float(integ.s[0]) ** 2), 1e-300))
        half = np.arange(nstep // 2, nstep)
        meas = float(np.exp(np.polyfit(half, np.log(np.array(norms)[half]),
                                       1)[0]))
        spp = T_s / dt
        #  Only steps that RESOLVE the structure are held to the closed form:
        #  at 2.7 steps per period the amplification analysis does not apply,
        #  and quoting a "measured growth rate" there would be meaningless.
        if spp >= 10.0:
            amp_err_s = max(amp_err_s, abs(meas / pred - 1.0))
            resolved_amps.append(meas)
        say(f"     {dt:9.0e} {spp:9.1f} {lhs:10.6f} {pred:10.6f} "
            f"{meas:11.6f} {meas / pred:8.4f}  "
            f"{'GROWS' if meas > 1.0 else 'decays'}"
            f"{'' if spp >= 10.0 else '  (UNRESOLVED)'}")

    say(f"     -> every ADEQUATELY RESOLVED step grows: "
        f"{', '.join(f'{a:.4f}' for a in resolved_amps)}")
    say(f"        The spring's stabilising term is O(dt^2); making it large")
    say(f"        enough to overcome the O(1) added-mass amplification requires")
    say(f"        beta dt^2 k > m_a(1-m*), while resolving the structure requires")
    say(f"        dt^2 k < (2pi/N)^2 m.  At N = 20 those are compatible only for")
    say(f"        m* > 0.998 -- outside the unstable regime.  So NO admissible")
    say(f"        time step rescues the loose scheme: it is UNCONDITIONALLY")
    say(f"        unstable for m* < 1, which is the [Causin05] statement.")
    say(f"        (The often-repeated 'refining dt makes it worse' is stronger")
    say(f"        than what is true here; the measurement would not produce it.)")

    #  m_a/lhs is the dt -> 0 LIMIT of the amplification, not its value at
    #  finite dt: the Newmark update contributes its own O(dt^2) term.  So the
    #  meaningful check is the ORDER at which the measurement approaches the
    #  closed form -- the same reasoning as GATE 1's derived tolerances, and the
    #  same reason a flat tolerance here first failed a correct implementation.
    say(f"\n 1c. does the measured amplification CONVERGE to m_a/lhs? "
        f"(expect order 2)")
    say(f"     {'dt':>9} {'|meas/pred - 1|':>16} {'order':>8}")
    prev_err, orders_amp = None, []
    for dt in (4e-2, 2e-2, 1e-2, 5e-3, 2.5e-3):
        integ = NewmarkIntegrator(mass=m_s, damping=0.0, stiffness=k_s)
        integ.reset(s0=0.0, v0=0.0, f0=0.0)
        integ.a = np.array([1e-10])
        fluid = added_mass_fluid(m_a)
        pred = m_a / (m_s + integ.beta * dt * dt * k_s)
        nstep, norms = 80, []
        for _ in range(nstep):
            couple_step(integ, fluid, dt, scheme=Coupling.EXPLICIT)
            norms.append(max(np.sqrt(m_s * float(integ.v[0]) ** 2
                                     + k_s * float(integ.s[0]) ** 2), 1e-300))
        half = np.arange(nstep // 2, nstep)
        meas = float(np.exp(np.polyfit(half, np.log(np.array(norms)[half]),
                                       1)[0]))
        err = abs(meas / pred - 1.0)
        if prev_err is None:
            say(f"     {dt:9.1e} {err:16.3e} {'--':>8}")
        else:
            o = float(np.log(prev_err / err) / np.log(2.0))
            orders_amp.append(o)
            say(f"     {dt:9.1e} {err:16.3e} {o:8.2f}")
        prev_err = err
    order_amp = float(np.mean(orders_amp))
    say(f"     -> mean observed order {order_amp:.3f}: the closed form is the")
    say(f"        dt -> 0 limit, approached at second order.  A flat tolerance")
    say(f"        here would either fail a correct scheme or pass a wrong one.")

    results.update(explicit_sprung_amp_error=amp_err_s,
                   explicit_sprung_order=order_amp,
                   explicit_resolved_all_grow=bool(
                       resolved_amps and all(a > 1.0 for a in resolved_amps)))

    # ---- 3 & 4. what the iteration does in the unstable regime -------------
    say(f"\n 2. STRONG coupling in the unstable regime (m* = 0.5, dt = 1e-3)")
    say(f"    {'scheme':<18} {'iters':>6} {'converged':>10} {'residual':>12}")
    m_star_bad = 0.5
    m = m_star_bad * m_a
    outcome = {}
    for scheme, label in ((Coupling.IMPLICIT, "no relaxation"),
                          (Coupling.IMPLICIT_FIXED, "fixed omega=0.4"),
                          (Coupling.IMPLICIT_AITKEN, "Aitken")):
        integ = NewmarkIntegrator(mass=m, damping=0.0, stiffness=0.0)
        integ.reset(s0=0.0, v0=0.0, f0=0.0)
        integ.a = np.array([1e-8])
        hist = []
        out = couple_step(integ, added_mass_fluid(m_a), 1e-3, scheme=scheme,
                          omega0=0.4, max_iter=60, tol=1e-12, history=hist)
        outcome[scheme] = out
        say(f"    {label:<18} {out['iterations']:6d} "
            f"{str(bool(out['converged'])):>10} {out['residual']:12.3e}")

    say(f"    -> the plain fixed point has contraction factor m_a/m = "
        f"{m_a / m:.3f} > 1,")
    say(f"       so strong coupling ALONE is not the fix; relaxation is required.")
    results.update(
        implicit_plain_converged=bool(outcome[Coupling.IMPLICIT]["converged"]),
        aitken_converged=bool(outcome[Coupling.IMPLICIT_AITKEN]["converged"]),
        aitken_iters=int(outcome[Coupling.IMPLICIT_AITKEN]["iterations"]))

    # ---- Aitken across the mass ratios, including the severe ones ----------
    say(f"\n 3. AITKEN across mass ratios (dt = 1e-3, tol = 1e-12)")
    say(f"    {'m*':>7} {'iters':>6} {'converged':>10} {'final residual':>15}")
    aitken_ok = True
    aitken_max_it = 0
    for m_star in (2.0, 1.0, 0.5, 0.2, 0.1):
        integ = NewmarkIntegrator(mass=m_star * m_a, damping=0.0, stiffness=0.0)
        integ.reset(s0=0.0, v0=0.0, f0=0.0)
        integ.a = np.array([1e-8])
        out = couple_step(integ, added_mass_fluid(m_a), 1e-3,
                          scheme=Coupling.IMPLICIT_AITKEN, omega0=0.4,
                          max_iter=60, tol=1e-12)
        aitken_ok &= bool(out["converged"])
        aitken_max_it = max(aitken_max_it, int(out["iterations"]))
        say(f"    {m_star:7.2f} {out['iterations']:6d} "
            f"{str(bool(out['converged'])):>10} {out['residual']:15.3e}")
    say(f"    -> Aitken converges at every mass ratio tested, including")
    say(f"       m* = 0.1 where the loose scheme amplifies 10x per step.")
    results.update(aitken_all_converged=aitken_ok,
                   aitken_max_iterations=aitken_max_it)

    # ---- verdict -----------------------------------------------------------
    checks = [
        ("explicit amp = m_a/lhs", amp_err, 1e-6, "rel"),
        ("amp -> m_a/lhs at order 2", abs(order_amp - 2.0), 0.15, "abs"),
        ("all resolved dt unstable at m*<1",
         0.0 if results["explicit_resolved_all_grow"] else 1.0, 0.5, "flag"),
        ("Aitken converges, all m*", 0.0 if aitken_ok else 1.0, 0.5, "flag"),
        ("Aitken iterations bounded", aitken_max_it, 30, "count"),
    ]
    say("-" * 74)
    passed = True
    for name, val, tol, kind in checks:
        ok = val <= tol
        passed &= ok
        if kind == "flag":
            say(f"   {'PASS' if ok else 'FAIL'}  {name:<34} "
                f"{'yes' if val == 0.0 else 'NO'}")
        elif kind == "count":
            say(f"   {'PASS' if ok else 'FAIL'}  {name:<34} "
                f"{int(val):d}  (limit {int(tol)})")
        else:
            say(f"   {'PASS' if ok else 'FAIL'}  {name:<34} "
                f"{val:.3e}  (tol {tol:g})")
    #  Reported, not gated: that the plain iteration FAILS is the finding, but
    #  it is a property of the model problem, not of this code being correct.
    say(f"   NOTE  plain fixed point at m* = 0.5 diverged as predicted "
        f"({not results['implicit_plain_converged']})")
    say("-" * 74)
    say(f" GATE 3: {'PASSED' if passed else 'FAILED'}")
    say("=" * 74)
    results["passed"] = bool(passed)
    results["report"] = "\n".join(lines)
    return results


def verify_mesh_motion(mesh, maps, body_set="hole", verbose=True):
    """GATE 2 -- the ALE mesh motion against the geometric conservation law.
    No structure, no coupled iteration: a prescribed boundary motion, and the
    identities a correct moving-mesh scheme satisfies exactly  [Lesoinne96].

    Four checks, in increasing strength:

      1. RIGID TRANSLATION of the whole boundary must translate the whole mesh
         and leave every element unchanged.  The harmonic extension of a
         constant IS that constant -- so this tests the extension solver against
         an exact solution, and any deviation is a solver bug, not a modelling
         choice.
      2. VOLUME CONSERVATION under a body-only motion: moving an interior body
         inside a fixed outer boundary cannot change the domain volume.
      3. THE GCL PROPER:  d|Omega|/dt == INT div(w), evaluated with the same
         discrete operators the flow solver uses.
      4. FREE-STREAM PRESERVATION: with u uniform, the ALE convective term
         (u - w).grad(u) must vanish identically -- and, more sharply, the
         relative velocity must reproduce  u - w  node for node.
    """
    results = {}
    lines = []

    def say(msg):
        lines.append(msg)
        if verbose:
            print(msg)

    say("=" * 74)
    say(" GATE 2 -- ALE MESH MOTION vs THE GEOMETRIC CONSERVATION LAW")
    say("=" * 74)

    mm = MovingMesh(mesh, maps, chi=1.0)
    vol0 = mm.volume()
    all_bnd = np.where(
        mesh.sets["inlet"] | mesh.sets["outlet"] | mesh.sets["wall_top"]
        | mesh.sets["wall_bottom"] | mesh.sets["hole"] | mesh.sets["lid"]
        | mesh.sets["noslip"])[0]
    body = np.where(mesh.sets[body_set])[0]
    say(f"\n mesh: {mesh.n_nodes} nodes, {mesh.n_elements} elements, "
        f"{len(body)} on '{body_set}'")
    say(f" reference volume: {vol0:.12f}")

    # ---- 1. rigid translation of EVERY boundary node -----------------------
    offset = np.array([0.037, -0.021])
    mm.set_rigid_displacement(all_bnd, offset)
    #  Exact answer: the harmonic extension of a constant is that constant.
    err_rigid = float(np.max(np.abs(mm.d - offset[None, :])))
    vol_rigid = mm.volume()
    err_vol_rigid = abs(vol_rigid - vol0) / vol0
    say(f"\n 1. rigid translation of the whole boundary by {offset}")
    say(f"    max |d - offset| (exact: 0)          : {err_rigid:.3e}")
    say(f"    relative volume change (exact: 0)    : {err_vol_rigid:.3e}")
    results.update(rigid_translation_error=err_rigid,
                   rigid_volume_error=err_vol_rigid)
    mm.restore()

    # ---- 2. body motion inside a fixed outer boundary ----------------------
    outer = np.setdiff1d(all_bnd, body)
    amp = 0.05 * mesh.geom.char_length
    fixed = np.concatenate([body, outer])
    vals = np.vstack([np.repeat(np.array([[0.0, amp]]), len(body), axis=0),
                      np.zeros((len(outer), 2))])
    mm.set_displacement(fixed, vals)
    vol_body = mm.volume()
    err_vol_body = abs(vol_body - vol0) / vol0
    q_body = mm.min_quality()
    say(f"\n 2. body displaced {amp:.4f} transversely, outer boundary fixed")
    say(f"    relative volume change (exact: 0)    : {err_vol_body:.3e}")
    say(f"    min detJ (must stay > 0)             : {q_body:.6e}")
    results.update(body_volume_error=err_vol_body, body_min_detJ=q_body)

    # ---- 3. the GCL proper, on a domain whose volume ACTUALLY CHANGES ------
    #  The earlier version of this check moved the body inside a fixed outer
    #  boundary, where both sides of the GCL are zero -- so a stub returning 0.0
    #  would have passed it.  A test both sides of which vanish identically tests
    #  nothing.  Here the TOP WALL is lifted, so the volume genuinely changes and
    #  the two sides have to agree on a non-zero number.
    dt = 1.0e-3
    lift = 0.02 * mesh.geom.height
    top = np.where(mesh.sets["wall_top"])[0]
    others = np.setdiff1d(all_bnd, top)
    fixed3 = np.concatenate([top, others])
    vals3 = np.vstack([np.repeat(np.array([[0.0, lift]]), len(top), axis=0),
                       np.zeros((len(others), 2))])

    def gcl_step(fixed_nodes, values, dt):
        """One prescribed step; return the rate and INT div w at 3 configurations."""
        mm.restore()
        x_old = mm.mesh.coords.copy()
        v_n = mm.volume()
        mm.set_displacement(fixed_nodes, values)
        x_new = mm.mesh.coords.copy()
        v_np1 = mm.volume()
        mm.advance(dt)                              # w = (d - d_old)/dt
        rate = (v_np1 - v_n) / dt
        return (rate, v_n, v_np1,
                mm.integral_div_w(coords=x_old),
                mm.integral_div_w(coords=x_new),
                mm.integral_div_w(coords=0.5 * (x_old + x_new)))

    say(f"\n 3a. GCL under a wall lift of {lift:.4f}  (dt = {dt:g})")
    rate, v_n, v_np1, d_old, d_new, d_mid = gcl_step(fixed3, vals3, dt)
    say(f"     volume {v_n:.10f} -> {v_np1:.10f}  (change {v_np1 - v_n:+.3e})")
    say(f"     d|Omega|/dt = {rate:.10e}   (non-zero, so this is not vacuous)")
    e_old = abs(d_old - rate) / abs(rate)
    e_new = abs(d_new - rate) / abs(rate)
    e_mid = abs(d_mid - rate) / abs(rate)
    say(f"     rel. error   old {e_old:.3e}   new {e_new:.3e}   mid {e_mid:.3e}")
    say(f"     all three agree -- and that is a RESULT, not luck.  By the")
    say(f"     divergence theorem INT div w = CONTOUR w.n ds, and for a purely")
    say(f"     VERTICAL motion of a graph-like boundary y = f(x) one has")
    say(f"     n ds = (-f', 1) dx, so w.n ds = w_y dx is independent of f.  The")
    say(f"     flux cannot see the interior configuration, so this motion does")
    say(f"     NOT discriminate between them.  Hence 3b.")
    results.update(gcl_lift_mid=e_mid, gcl_lift_old=e_old,
                   gcl_lift_rate=rate)

    # ---- 3b. a motion that DOES discriminate: a breathing body -------------
    #  Expanding the cylinder radially changes the moving boundary's PERIMETER,
    #  so the flux depends on which configuration it is evaluated over.  The
    #  endpoint error then has a closed form: with radial growth g and radius R,
    #
    #     rate_true  = -pi*g*(2R + g)/dt        (annulus swept)
    #     flux(s)    = -(g/dt) * 2*pi*(R + s)   (perimeter at offset s)
    #
    #  so the endpoint (s = 0) relative error is exactly  g/(2R + g), and s = g/2
    #  reproduces rate_true identically.  That gives an ANALYTIC target for the
    #  error rather than a hand-set tolerance, which is the whole point.
    circle = mesh.geom.holes[0]
    R, cx, cy = circle.r, circle.cx, circle.cy
    rad = np.column_stack([mesh.coords[body, 0] - cx,
                           mesh.coords[body, 1] - cy])
    rad /= np.linalg.norm(rad, axis=1)[:, None]
    say(f"\n 3b. GCL under a breathing body (radius R = {R:.4f})")
    say(f"     {'growth g':>9} {'endpoint err':>13} {'g/(2R+g)':>11} "
        f"{'ratio':>8} {'MIDPOINT err':>13}")
    breathe = []
    for g in (0.20 * R, 0.10 * R, 0.05 * R):
        vals_b = np.vstack([rad * g, np.zeros((len(outer), 2))])
        rate, _, _, d_old, d_new, d_mid = gcl_step(
            np.concatenate([body, outer]), vals_b, dt)
        e_end = abs(d_old - rate) / abs(rate)
        e_mid_b = abs(d_mid - rate) / abs(rate)
        pred = g / (2.0 * R + g)
        say(f"     {g:9.5f} {e_end:13.3e} {pred:11.3e} "
            f"{e_end / pred:8.5f} {e_mid_b:13.3e}")
        breathe.append((e_end, pred, e_mid_b))
    gcl_gap = max(b[2] for b in breathe)
    gcl_pred = max(abs(b[0] / b[1] - 1.0) for b in breathe)
    say(f"     -> endpoint error matches the closed form to "
        f"{gcl_pred:.1e} relative;")
    say(f"        the MIDPOINT configuration is exact to round-off.  This is the")
    say(f"        discrete GCL [Lesoinne96], and it fixes which configuration the")
    say(f"        coupled solver must evaluate the mesh velocity over.")
    say(f"     NOTE for the VIV case: a RIGID translation has CONTOUR n ds = 0")
    say(f"        around a closed body, so its GCL holds at every configuration.")
    say(f"        The cylinder this module drives is rigid, so the subtlety above")
    say(f"        does not bite -- but it is measured, not assumed.")
    results.update(gcl_mid=gcl_gap, gcl_endpoint_vs_closed_form=gcl_pred)

    # ---- 4. free-stream preservation ---------------------------------------
    #  u uniform => grad(u) = 0 => the ALE convective term vanishes whatever w
    #  is.  The check that carries content is that the relative velocity is
    #  formed correctly node by node: a sign error there is invisible in a
    #  uniform field's gradient but ruins a real computation.
    u_uniform = np.zeros(2 * mesh.n_nodes)
    u_uniform[0::2] = 1.0
    c = ale_convective_velocity(u_uniform, mm.w)
    expect = u_uniform.copy()
    expect[0::2] -= mm.w[:, 0]
    expect[1::2] -= mm.w[:, 1]
    err_rel = float(np.max(np.abs(c - expect)))

    #  And the gradient of the uniform field really is zero in the discrete
    #  operators -- computed on the MOVED mesh, not asserted.
    etype = maps.vel_etype
    xy = mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "full")
    Ue = u_uniform[maps.lgdof_u]
    max_grad = 0.0
    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])
        grad_u = np.einsum("ea,eai->ei", Ue, gxy)
        max_grad = max(max_grad, float(np.max(np.abs(grad_u))))
    say(f"\n 4. free-stream preservation (u = 1, v = 0)")
    say(f"    max |(u-w) - expected|               : {err_rel:.3e}")
    say(f"    max |grad u| on the MOVED mesh       : {max_grad:.3e}")
    results.update(relative_velocity_error=err_rel, uniform_gradient=max_grad)
    mm.restore()

    # ---- verdict -----------------------------------------------------------
    #  Every check here is an IDENTITY, so the tolerances are round-off rather
    #  than the derived O(dt^2) bounds GATE 1 needed.  The volume checks get a
    #  slightly looser bound than the pointwise ones because a volume is a sum of
    #  ~Ne quadrature contributions, so its round-off accumulates with mesh size.
    tol_vol = 1e-12
    checks = [
        ("rigid translation exactness", err_rigid, 1e-12),
        ("rigid volume conservation", err_vol_rigid, tol_vol),
        ("body-motion volume conservation", err_vol_body, tol_vol),
        ("DGCL at mid-configuration", gcl_gap, 1e-11),
        ("relative velocity u - w", err_rel, 1e-15),
        ("uniform field has zero gradient", max_grad, 1e-12),
    ]
    ok = True
    good_q = q_body > 0.0
    say("\n" + "-" * 74)
    for name, val, tol in checks:
        good = bool(np.isfinite(val) and val <= tol)
        ok &= good
        say(f"   {'PASS' if good else 'FAIL'}  {name:<33} "
            f"{val:.3e}  (tol {tol:.0e})")
    ok &= good_q
    say(f"   {'PASS' if good_q else 'FAIL'}  {'no inverted elements':<33} "
        f"min detJ = {q_body:.3e}")
    say("-" * 74)
    say(f" GATE 2: {'PASSED' if ok else 'FAILED'}")
    say("=" * 74)

    results["passed"] = bool(ok)
    results["report"] = "\n".join(lines)
    return results


# =============================================================================
#  SECTION 7 -- THE COUPLED VIV DRIVER
# =============================================================================
#  Everything above is verified in isolation.  This is where the three verified
#  pieces are connected, and the ONLY new physics is the exchange itself:
#
#      fluid  ->  structure    the traction integral over the cylinder
#      structure -> fluid      the cylinder displacement, which moves the mesh,
#                              and its velocity, which becomes a no-slip BC on
#                              the moving surface AND enters the ALE convection
#
#  THE BOUNDARY CONDITION IS THE PART THAT IS EASY TO GET WRONG.  On a moving
#  no-slip surface the fluid velocity equals the BODY velocity, not zero:
#
#      u = s_dot   on the cylinder,   NOT   u = 0
#
#  Leaving it at zero is the single most common FSI error.  It does not crash and
#  it does not look wrong: the cylinder moves, the mesh follows, vortices shed.
#  It simply solves a different problem -- a moving hole through which fluid
#  slips -- and the resulting amplitude is wrong by a factor that depends on the
#  amplitude itself, so it cannot be calibrated away.  ``_moving_body_bcs``
#  exists solely to make this explicit.
#
#  ONE DEGREE OF FREEDOM, DELIBERATELY.  The transverse (cross-flow) response is
#  what the VIV literature reports and what lock-in is defined by.  Streamwise
#  motion is an order of magnitude smaller and oscillates at 2f, so including it
#  would double the cost to change the headline number very little.  The
#  structural integrator is already n_dof-agnostic, so 2-DOF is a parameter
#  change rather than a rewrite.
# -----------------------------------------------------------------------------

def _moving_body_bcs(mesh, maps, geom, body_set, body_velocity):
    """Velocity BCs with the body surface moving at ``body_velocity``.

    Built by taking the standard set and OVERWRITING the body nodes, rather than
    by assembling a new set: that way the inlet profile, the channel walls and
    the corner convention are inherited unchanged from the verified path, and
    the only difference is the one this function exists to make.
    """
    bc = asm.velocity_bcs(mesh, maps, geom=geom)
    vx, vy = float(body_velocity[0]), float(body_velocity[1])

    body = np.where(mesh.sets[body_set])[0]
    dof_x = 2 * body
    dof_y = 2 * body + 1

    vals = bc.values.copy()
    #  bc.dofs is sorted; locate the body dofs within it.
    idx_x = np.searchsorted(bc.dofs, dof_x)
    idx_y = np.searchsorted(bc.dofs, dof_y)
    ok_x = (idx_x < bc.dofs.size) & (bc.dofs[np.minimum(idx_x, bc.dofs.size - 1)] == dof_x)
    ok_y = (idx_y < bc.dofs.size) & (bc.dofs[np.minimum(idx_y, bc.dofs.size - 1)] == dof_y)
    vals[idx_x[ok_x]] = vx
    vals[idx_y[ok_y]] = vy
    return asm.DirichletBC(bc.dofs, vals, bc.n_dofs)


class VIVCase:
    """One spring-mounted-cylinder configuration, held together in one object.

    Bundles the mesh, the moving-mesh manager, the oscillator and the fluid
    parameters so a sweep over reduced velocity does not have to rebuild (or,
    worse, partially rebuild) the fluid side for every point.  The mesh and its
    factorisable operators depend only on geometry, and U_r changes only the
    SPRING -- see the module docstring.
    """

    def __init__(self, oscillator, h_target=0.02, re=100.0, element="P2",
                 body_set="hole", chi=1.0, tau_scale=0.0, verbose=True):
        self.geom = meshmod.geometry_def(Geometry.CYLINDER_CHANNEL)
        self.mesh = meshmod.generate(Geometry.CYLINDER_CHANNEL,
                                     MeshType.UNSTRUCTURED_TRI, element,
                                     h_target=h_target, verbose=False)
        self.maps = asm.AssemblyMaps(self.mesh,
                                     pressure_element=el.ELEMENTS["P1"])
        self.body_set = body_set
        self.body = np.where(self.mesh.sets[body_set])[0]
        self.mm = MovingMesh(self.mesh, self.maps, chi=chi)

        self.rho = 1.0
        self.U = self.geom.u_mean
        self.D = self.geom.char_length
        self.re = float(re)
        self.mu = self.rho * self.U * self.D / self.re
        self.tau_scale = tau_scale
        self.osc = oscillator
        self.verbose = verbose

        #  Structure: 1 DOF, transverse.  beta/gamma default to the exactly
        #  energy-conserving Newmark member -- see SECTION 2.
        self.integ = NewmarkIntegrator(oscillator.m, oscillator.c, oscillator.k,
                                       n_dof=1)

    def fluid_force_factory(self, u_n, u_nm1, dt, scheme="bdf2"):
        """Return a ``fluid_force(s, v, a)`` closure for ``couple_step``.

        Each call MOVES THE MESH to the trial displacement, solves one fluid
        step there, and integrates the traction.  That is what makes the
        coupling strong: the fluid is re-solved at every structural iterate
        rather than once per time step.

        The closure caches its last fluid solution so the accepted state can be
        recovered after the iteration converges, without a redundant solve.
        """
        cache = {}

        def fluid_force(s, v, a):
            sy = float(np.asarray(s).ravel()[0])
            vy = float(np.asarray(v).ravel()[0])

            #  1. move the mesh to the trial position ...
            self.mm.set_rigid_displacement(self.body, (0.0, sy))
            #  ... and derive the mesh velocity CONSISTENTLY with the step.
            w = (self.mm.d - self.mm.d_old) / dt

            #  2. no-slip on a MOVING wall: u = body velocity, not zero.
            bc = _moving_body_bcs(self.mesh, self.maps, self.geom,
                                  self.body_set, (0.0, vy))

            #  3. one fluid step on the moved mesh, with ALE convection.
            u_new, info = slv.transient_momentum_step(
                self.mesh, self.maps, u_n, self.mu, self.rho,
                Formulation.SUPG_PSPG, bc, dt, max_sub=3, tol=1e-9,
                tau_scale=self.tau_scale, u_nm1=u_nm1, scheme=scheme,
                mesh_velocity=w)

            #  4. traction integral -> transverse force per unit span.
            p = slv.recover_pressure(self.mesh, self.maps, u_new, self.mu,
                                     Formulation.SUPG_PSPG)
            f = slv.body_force_traction(self.mesh, self.maps, u_new, p,
                                        self.mu, body_set=self.body_set)
            cache["u"] = u_new
            cache["Fy"] = f["Fy"]
            cache["Fx"] = f["Fx"]
            return np.array([f["Fy"]])

        fluid_force.cache = cache
        return fluid_force

    def coefficients(self, Fx, Fy):
        return slv.force_coefficients(Fx, Fy, self.rho, self.U, self.D)


def run_viv(case, n_step_per_period=60, n_periods=30, st_est=0.30,
            coupling=Coupling.IMPLICIT_AITKEN, omega0=0.5,
            max_coupling_iter=25, coupling_tol=1e-7,
            u_init=None, u_init_prev=None, scheme="bdf2", verbose=True):
    """March the coupled fluid-structure problem and return its history.

    Reports the cylinder displacement envelope EVERY period, for the same reason
    ``verification.shedding`` does: with a single end-of-run number, "locked in
    and saturated" and "still growing" are indistinguishable, and they call for
    opposite responses.

    WARM-START FROM A DEVELOPED WAKE, DO NOT START FROM REST.  ``u_init`` should
    be a saturated fixed-cylinder limit cycle (``developed_wake`` below).  A VIV
    run started from rest spends its first ~15 periods growing the wake
    instability out of the seed before any fluid-structure interaction worth
    measuring occurs -- and if it is stopped before that, the lift amplitude is
    seen DECAYING (the start-up transient dying) and the case looks stable when
    it has simply not begun.  A three-period smoke test showed exactly that:
    C_L peak-to-peak 0.44 -> 0.26 -> 0.05, which is not a damped structure but
    an undeveloped wake.  This is the same failure that made the fixed-cylinder
    gate report a steady wake for hours; see ``verification.shedding``.
    """
    D, U = case.D, case.U
    T_shed = D / (st_est * U)
    dt = T_shed / n_step_per_period

    u_n = np.zeros(case.maps.n_dofs) if u_init is None else np.array(u_init, float)
    u_nm1 = None if u_init_prev is None else np.array(u_init_prev, float)
    case.integ.reset(s0=0.0, v0=0.0, f0=0.0)
    case.mm.restore()

    hist = dict(t=[], s=[], v=[], Cl=[], Cd=[], iters=[])
    prev_pp, t0 = None, time.time()

    if verbose:
        print(f"  {'period':>7} {'A/D':>9} {'ratio':>8} {'Cl_pp':>9} "
              f"{'iters':>6}", flush=True)

    for per in range(1, n_periods + 1):
        s_per = []
        for _ in range(n_step_per_period):
            ff = case.fluid_force_factory(u_n, u_nm1, dt, scheme=scheme)
            out = couple_step(case.integ, ff, dt, scheme=coupling,
                              omega0=omega0, max_iter=max_coupling_iter,
                              tol=coupling_tol)
            #  Accept the fluid state that belongs to the converged structure.
            u_nm1, u_n = u_n, ff.cache["u"]
            #  Freeze the mesh position as 'old' for the next step's velocity.
            case.mm.d_old = case.mm.d.copy()

            c = case.coefficients(ff.cache["Fx"], ff.cache["Fy"])
            hist["t"].append(case.integ.t)
            hist["s"].append(float(case.integ.s[0]))
            hist["v"].append(float(case.integ.v[0]))
            hist["Cl"].append(c["Cl"])
            hist["Cd"].append(c["Cd"])
            hist["iters"].append(int(out["iterations"]))
            s_per.append(float(case.integ.s[0]))

        pp = (max(s_per) - min(s_per)) / D
        ratio = pp / prev_pp if prev_pp else float("nan")
        prev_pp = max(pp, 1e-300)
        if verbose:
            r = f"{ratio:8.3f}" if ratio == ratio else f"{'--':>8}"
            cl_p = hist["Cl"][-n_step_per_period:]
            print(f"  {per:7d} {pp/2:9.5f} {r} "
                  f"{max(cl_p)-min(cl_p):9.4f} "
                  f"{np.mean(hist['iters'][-n_step_per_period:]):6.1f}",
                  flush=True)

    for k in hist:
        hist[k] = np.array(hist[k])
    hist["dt"] = dt
    hist["n_step_per_period"] = n_step_per_period
    hist["wall_time"] = time.time() - t0
    return hist


def developed_wake(case, n_step_per_period=60, st_est=0.30, max_periods=26,
                   seed_amplitude=0.05, cache_path=None, verbose=True):
    """A saturated FIXED-cylinder limit cycle, to warm-start VIV runs from.

    Computed once and reused across an entire reduced-velocity sweep: the fluid
    initial condition does not depend on the spring, because U_r changes only the
    STRUCTURE (see the module docstring).  That turns ~15 wasted periods per
    sweep point into ~15 periods once.

    Delegates to ``verification.shedding.run_to_saturation`` rather than
    reimplementing the march, so the warm start is literally the state the
    shedding gate verified -- if that gate passes, this is the field it passed on.
    """
    from ..verification import shedding as shed

    if cache_path is not None and os.path.exists(cache_path):
        z = np.load(cache_path)
        if verbose:
            print(f"  warm start loaded from {cache_path}", flush=True)
        return z["u"], z["u_prev"]

    bc = asm.velocity_bcs(case.mesh, case.maps, geom=case.geom)
    dt = (case.D / (st_est * case.U)) / n_step_per_period
    res = shed.run_to_saturation(
        case.mesh, case.maps, bc, case.mu, case.rho, case.U, case.D, dt,
        n_step_per_period, max_periods=max_periods,
        seed_amplitude=seed_amplitude, tau_scale=case.tau_scale,
        verbose=verbose)
    if not res["saturated"] and verbose:
        print(f"  WARNING: wake not saturated after {res['periods_run']} "
              f"periods -- the warm start is still growing", flush=True)
    if cache_path is not None:
        np.savez(cache_path, u=res["u"], u_prev=res["u_prev"])
    return res["u"], res["u_prev"]


def _self_test(verbose=True):
    """Run every gate this module currently owns."""
    ok = True

    #  --- the parameter conversion, in both directions ----------------------
    #  Used one way to build a case and the other way to report it, so a sign or
    #  2pi slip would cancel itself in a one-way test.
    osc = Oscillator.from_viv_parameters(mass_ratio=10.0, zeta=0.01, u_r=5.0,
                                         diameter=1.0, u_ref=1.0, rho_f=1.0)
    round_trip = [
        ("m*", osc.mass_ratio, 10.0),
        ("zeta", osc.zeta, 0.01),
        ("U_r", osc.reduced_velocity(1.0), 5.0),
    ]
    if verbose:
        print("=" * 74)
        print(" OSCILLATOR PARAMETER ROUND-TRIP")
        print("=" * 74)
    for name, got, want in round_trip:
        err = abs(got - want) / abs(want)
        good = err < 1e-12
        ok &= good
        if verbose:
            print(f"   {'PASS' if good else 'FAIL'}  {name:<6} "
                  f"{got:.12g} (want {want:g})  err {err:.2e}")

    #  For a circular cylinder the added mass equals the displaced mass, so m*
    #  is also the ratio the added-mass stability limit is expressed in.
    disp = osc.displaced_mass
    good = abs(disp - np.pi / 4.0) < 1e-14
    ok &= good
    if verbose:
        print(f"   {'PASS' if good else 'FAIL'}  displaced mass "
              f"{disp:.12g} (want pi/4 = {np.pi/4:.12g})")
        print()

    res = verify_structure(verbose=verbose)
    ok &= res["passed"]

    if verbose:
        print()
    disc = verify_gate_discriminates(verbose=verbose)
    ok &= disc["passed"]

    #  GATE 2 needs a real mesh, so it is imported lazily: the structural gate
    #  above must remain runnable even if the mesh generator is mid-edit.
    if verbose:
        print()
    from ..fem import mesh as meshmod
    from ..fem import assembly as asm
    from ..config import Geometry, MeshType
    mesh = meshmod.generate(Geometry.CYLINDER_CHANNEL,
                            MeshType.UNSTRUCTURED_TRI, "P2",
                            h_target=0.06, verbose=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
    res2 = verify_mesh_motion(mesh, maps, body_set="hole", verbose=verbose)
    ok &= res2["passed"]

    if verbose:
        print()
    res3 = verify_added_mass(verbose=verbose)
    ok &= res3["passed"]
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_test(verbose=True) else 1)




